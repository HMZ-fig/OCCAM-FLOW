"""OCCAM-FLOW v5.43-Turbo Runner: Parallel Envs + Zero-Sync GPU + Latent Replay.

Combines:
  - N parallel CPU dm_control env workers (hides llvmpipe 3 ms render!)
  - Batched act_batch() across all N envs & batched parallel evaluation
  - Chunked bs=512 updates (0 per-step host syncs!)
  - Optional --freeze-enc-at STEP (T-B two-phase: freezes encoder to int4+H64
    OrganBank with 0.0 drift and migrates replay into VRAM GpuLatentRingBuffer ->
    zero Conv2d / zero RandomShiftAug / ~10-20x faster learner!)
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

_HERE = Path(__file__).resolve().parent
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
for _p in (str(_HERE), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from occam_v543_turbo import GpuLatentRingBuffer, OccamV543TurboAgent  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator, FrameStacker, Uint8ReplayBuffer  # noqa: E402


def _env_worker(conn, domain, task, seed, action_repeat, distractor):
    os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
    env = rh53.PixelDMControlEnv(
        domain, task, seed=seed, action_repeat=action_repeat, distractor_mode=distractor, shadow_size=0
    )
    conn.send(env.act_dim)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            fn, r, done = env.step(data)
            if done:
                f_next = env.reset()
                conn.send((fn, r, True, f_next))
            else:
                conn.send((fn, r, False, None))
        elif cmd == "close":
            conn.close()
            break


class ParallelEnvPool:
    """N parallel dm_control render workers over multiprocessing Pipes."""

    def __init__(self, n_envs, domain, task, base_seed, action_repeat, distractor):
        self.n_envs = int(n_envs)
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(self.n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_env_worker,
                args=(child, domain, task, base_seed + i * 97, action_repeat, distractor),
                daemon=True,
            )
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.act_dim = [int(c.recv()) for c in self.conns][0]

    def reset_all(self):
        for c in self.conns:
            c.send(("reset", None))
        return [c.recv() for c in self.conns]

    def step_all(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        return [c.recv() for c in self.conns]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)


def eval_parallel(agent, eval_pool, max_ctrl_steps=500):
    t0 = time.perf_counter()
    n = eval_pool.n_envs
    stackers = [FrameStacker(k=agent.frame_stack) for _ in range(n)]
    frames = eval_pool.reset_all()
    obs_list = [s.reset(f) for s, f in zip(stackers, frames)]
    ep_rets = np.zeros(n, dtype=np.float64)
    finished = np.zeros(n, dtype=np.bool_)
    for _ in range(int(max_ctrl_steps)):
        if np.all(finished):
            break
        obs_batch = np.stack(obs_list, axis=0)
        acts = agent.act_batch(obs_batch, explore=False)
        outs = eval_pool.step_all(acts)
        for i, (fn, r, done, f_next) in enumerate(outs):
            if not finished[i]:
                ep_rets[i] += float(r)
                obs_list[i] = stackers[i].append(fn)
                if done:
                    finished[i] = True
    return {
        "mean": float(ep_rets.mean()),
        "std": float(ep_rets.std()),
        "returns": [round(float(x), 2) for x in ep_rets],
        "eval_sec": round(time.perf_counter() - t0, 2),
    }


def _fill_latent_replay_from_rgb(agent, rgb_replay, lat_replay, batch_size=256):
    """Pre-encode existing raw RGB buffer once after encoder freeze into VRAM latents."""
    n = rgb_replay.size
    k = rgb_replay.frame_stack
    cap = rgb_replay.capacity
    # Process chronologically from oldest to newest
    start = 0 if n < cap else rgb_replay.idx
    order = (np.arange(n) + start) % cap
    for i in range(0, n, batch_size):
        chunk = order[i : i + batch_size]
        # Build frame stacks safely respecting ep_ids
        ep_c = rgb_replay.ep_ids[chunk]
        stacks = []
        for c_idx, ep_id in zip(chunk, ep_c):
            idx_list = []
            last_valid = int(c_idx)
            for j in range(k):
                pos = (int(c_idx) - j) % cap
                if int(rgb_replay.ep_ids[pos]) == int(ep_id):
                    last_valid = pos
                idx_list.append(last_valid)
            idx_list.reverse()
            if rgb_replay.use_torch_buf:
                stacks.append(torch.cat([rgb_replay.frames[p] for p in idx_list], dim=0))
            else:
                stacks.append(torch.from_numpy(np.concatenate([rgb_replay.frames[p] for p in idx_list], axis=0)))
        obs_b = torch.stack(stacks, dim=0)
        z_b = agent.encode_u8_to_z(obs_b)
        for m, c_idx in enumerate(chunk):
            lat_replay.z_buf[m + i if lat_replay.size == 0 else (i + m) % lat_replay.capacity].copy_(z_b[m].to(dtype=torch.float16))
            if rgb_replay.use_torch_buf:
                lat_replay.actions[i + m].copy_(rgb_replay.actions[c_idx])
                lat_replay.rewards[i + m] = rgb_replay.rewards[c_idx]
                lat_replay.ep_ids[i + m] = rgb_replay.ep_ids[c_idx]
                lat_replay.dones[i + m] = rgb_replay.dones[c_idx]
            else:
                lat_replay.actions[i + m].copy_(torch.from_numpy(rgb_replay.actions[c_idx]))
                lat_replay.rewards[i + m] = float(rgb_replay.rewards[c_idx])
                lat_replay.ep_ids[i + m] = int(rgb_replay.ep_ids[c_idx])
                lat_replay.dones[i + m] = bool(rgb_replay.dones[c_idx])
    lat_replay.size = n
    lat_replay.idx = n % lat_replay.capacity
    lat_replay.cur_ep = int(rgb_replay.cur_ep)


def main():
    p = argparse.ArgumentParser(description="OCCAM-FLOW v5.43-Turbo")
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--env-steps", type=int, default=100_000)
    p.add_argument("--seed-steps", type=int, default=2_500)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--action-repeat", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--utd", type=float, default=0.25)
    p.add_argument("--freeze-enc-at", type=int, default=0)
    p.add_argument("--distractor", default="Clean", choices=["Clean", "NoisyTV_SwitchMirror", "FullFrameRandomNoise"])
    p.add_argument("--b-core", type=int, default=16_000_000)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-int4", action="store_true")
    p.add_argument("--adaptive-ripr", action="store_true")
    p.add_argument("--no-duals", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=str(_HERE / "results"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    domain, task = args.task.split("/")
    device = rh53.resolve_device(args.device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"v543_turbo_{domain}_{task}_frz{args.freeze_enc_at}_s{args.seed}"
    metrics_path = out_dir / f"metrics_{tag}.jsonl"

    # Zero-GT check
    for fpath in (_HERE / "v54_common.py", _HERE / "occam_v543_minconstraint.py", _HERE / "occam_v543_turbo.py"):
        aud = rh53.audit_zero_physics_leak(fpath)
        assert aud["passed"], f"Zero-GT failed on {fpath}: {aud}"

    # Firewall calibration on single temp env
    cal_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    agent = OccamV543TurboAgent(act_dim=cal_env.act_dim, device=device, b_core_bits=args.b_core, seed=args.seed, use_duals=not args.no_duals)
    if args.adaptive_ripr:
        cal_fn = lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(cal_env, seed=seed, n_bursts=n_bursts, burst_len=burst_len)
        fw_rep = AdaptiveRIPrCalibrator(chunk_bursts=6, burst_len=36, max_bursts=18).run(cal_fn, agent.firewall, seed=args.seed)
        agent.mask_8x8_t = torch.tensor(agent.firewall.mask_8x8, device=agent.device, dtype=torch.float32) if fw_rep["n_kept_total"] > 0 else torch.zeros((8, 8), device=agent.device, dtype=torch.float32)
        agent.firewall_report = fw_rep
    else:
        fw_rep = agent.calibrate_firewall(*rh53.collect_firewall_calibration(cal_env, seed=args.seed, n_bursts=16, burst_len=40))
    del cal_env

    if fw_rep["n_kept_total"] == 0:
        print(json.dumps({"tag": tag, "status": "REFUSED_ZERO_CAUSAL", "firewall": fw_rep}))
        return

    train_pool = ParallelEnvPool(args.n_envs, domain, task, args.seed, args.action_repeat, args.distractor)
    eval_pool = ParallelEnvPool(args.eval_episodes, domain, task, args.seed + 10000, args.action_repeat, args.distractor)

    # Note: interleave N envs into N small episode-isolated lanes or use per-env sequential buffers?
    # Cleanest bug-free approach: N dedicated per-env episode-safe ring buffers for raw RGB phase,
    # OR simply write each env's steps via a tiny lane-indexed add (here we share 1 buffer ONLY when n_envs==1,
    # else use MultiLaneReplay that samples evenly across N independent Uint8ReplayBuffers!).
    n_e = args.n_envs
    per_cap = max(2048, args.buffer_size // n_e)
    rgb_bufs = [Uint8ReplayBuffer(capacity=per_cap, frame_stack=agent.frame_stack, act_dim=train_pool.act_dim, buffer_device="auto") for _ in range(n_e)]
    lat_bufs = None
    latent_mode = False

    class MultiLaneWrapper:
        def __init__(self, bufs, lat=False):
            self.bufs = bufs
            self.lat = lat
        def sample_sequences(self, b, h, dev=None):
            per_b = max(1, b // len(self.bufs))
            parts = [buf.sample_sequences(per_b, h) if self.lat else buf.sample_sequences(per_b, h, dev) for buf in self.bufs if buf.size >= h + 3]
            return tuple(torch.cat([p[k] for p in parts], dim=0) for k in range(3))

    stackers = [FrameStacker(k=agent.frame_stack) for _ in range(n_e)]
    init_frames = train_pool.reset_all()
    obs_list = []
    for i in range(n_e):
        obs_list.append(stackers[i].reset(init_frames[i]))
        rgb_bufs[i].add_episode_start(init_frames[i])

    rng = np.random.default_rng(args.seed + 2025)
    total_env = int(args.env_steps)
    seed_env = int(args.seed_steps)
    eval_every = int(args.eval_every)
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))
    stage2_env = int(0.25 * total_env)
    stage3_env = int(0.55 * total_env)

    t0 = time.perf_counter()
    env_step = 0
    next_eval = eval_every
    ep_rets_cur = np.zeros(n_e, dtype=np.float64)
    done_rets = []
    eval_history = []
    utd_acc = 0.0
    last_loss = None
    freeze_done = False

    try:
        with metrics_path.open("w", encoding="utf-8") as mf:
            while env_step < total_env:
                if env_step >= seed_env and agent.stage == 0:
                    agent.sprout_stage(1)
                elif env_step >= stage2_env and agent.stage == 1 and not agent.has_frozen_source:
                    agent.sprout_stage(2)
                elif env_step >= stage3_env and agent.stage == 2 and not agent.has_frozen_source:
                    agent.sprout_stage(3)

                if args.freeze_enc_at > 0 and (not freeze_done) and env_step >= args.freeze_enc_at and agent.stage >= 1:
                    agent.freeze_encoder_to_bank_()
                    lat_bufs = [GpuLatentRingBuffer(capacity=per_cap, z_dim=agent.z_dim, act_dim=train_pool.act_dim, device=device) for _ in range(n_e)]
                    for i in range(n_e):
                        _fill_latent_replay_from_rgb(agent, rgb_bufs[i], lat_bufs[i], batch_size=256)
                        # Sync current episode obs latent start
                    latent_mode = True
                    freeze_done = True
                    del rgb_bufs
                    rgb_bufs = None
                    torch.cuda.empty_cache()

                obs_batch = np.stack(obs_list, axis=0)
                if env_step < seed_env:
                    acts = rng.uniform(-1.0, 1.0, size=(n_e, train_pool.act_dim)).astype(np.float32)
                    z_batch = None
                else:
                    acts, z_batch = agent.act_batch(obs_batch, explore=True, return_z=latent_mode)

                outs = train_pool.step_all(acts)
                env_step += n_e * args.action_repeat
                for i, (fn, r, done, f_next) in enumerate(outs):
                    ep_rets_cur[i] += float(r)
                    if latent_mode:
                        next_obs = stackers[i].append(fn)
                        z_next = agent.encode_u8_to_z(torch.from_numpy(next_obs).unsqueeze(0)).squeeze(0)
                        lat_bufs[i].add(z_next, acts[i], r, done=done)
                        if done:
                            done_rets.append(float(ep_rets_cur[i]))
                            ep_rets_cur[i] = 0.0
                            obs_list[i] = stackers[i].reset(f_next)
                            z0 = agent.encode_u8_to_z(torch.from_numpy(obs_list[i]).unsqueeze(0)).squeeze(0)
                            lat_bufs[i].add_episode_start(z0)
                        else:
                            obs_list[i] = next_obs
                    else:
                        rgb_bufs[i].add(fn, acts[i], r, done=done)
                        if done:
                            done_rets.append(float(ep_rets_cur[i]))
                            ep_rets_cur[i] = 0.0
                            obs_list[i] = stackers[i].reset(f_next)
                            rgb_bufs[i].add_episode_start(f_next)
                        else:
                            obs_list[i] = stackers[i].append(fn)

                if env_step >= seed_env and agent.stage >= 1:
                    utd_acc += float(args.utd) * n_e
                    wrap = MultiLaneWrapper(lat_bufs if latent_mode else rgb_bufs, lat=latent_mode)
                    while utd_acc >= 1.0:
                        last_loss = agent.update(wrap, batch_size=args.batch_size, latent_only=latent_mode)
                        utd_acc -= 1.0

                if env_step >= next_eval or env_step >= total_env:
                    next_eval += eval_every
                    ev = eval_parallel(agent, eval_pool, max_ctrl_steps=max_ep_ctrl)
                    elapsed = time.perf_counter() - t0
                    lat_bits = sum(b.billed_bits_uint4() for b in lat_bufs) if latent_mode else 0
                    rec = {
                        "env_step": env_step,
                        "elapsed_sec": round(elapsed, 2),
                        "env_steps_per_sec": round(env_step / max(1e-6, elapsed), 1),
                        "stage": agent.stage,
                        "latent_mode": latent_mode,
                        "eval_mean": round(ev["mean"], 2),
                        "eval_std": round(ev["std"], 2),
                        "eval_sec": ev["eval_sec"],
                        "train_ep_recent": round(float(np.mean(done_rets[-5:])), 2) if done_rets else 0.0,
                        "model_bits": int(agent.pool.used_bits),
                        "latent_replay_bits_u4": int(lat_bits),
                        "frozen_drift": float(agent.frozen_source_drift()),
                        "duals": agent.duals.snapshot() if agent.use_duals else None,
                        "loss": last_loss,
                    }
                    eval_history.append(rec)
                    mf.write(json.dumps(rec) + "\n")
                    mf.flush()
                    print(json.dumps(rec), flush=True)

        int4_res = None
        if args.eval_int4:
            i4_ag = agent.make_int4_eval_copy()
            int4_res = eval_parallel(i4_ag, eval_pool, max_ctrl_steps=max_ep_ctrl)

        summary = {
            "tag": tag,
            "task": args.task,
            "distractor": args.distractor,
            "freeze_enc_at": args.freeze_enc_at,
            "n_envs": args.n_envs,
            "batch_size": args.batch_size,
            "utd": args.utd,
            "total_sec": round(time.perf_counter() - t0, 2),
            "env_steps_per_sec": round(total_env / max(1e-6, time.perf_counter() - t0), 1),
            "firewall": fw_rep,
            "budget": agent.get_budget_stats(),
            "frozen_source_drift": float(agent.frozen_source_drift()),
            "final_eval": eval_history[-1] if eval_history else None,
            "eval_history": eval_history,
            "int4_eval": int4_res,
        }
        sp = out_dir / f"summary_{tag}.json"
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"DONE tag={tag} summary={sp} total_sec={summary['total_sec']} eps={summary['env_steps_per_sec']}")
    finally:
        train_pool.close()
        eval_pool.close()


if __name__ == "__main__":
    main()
