"""OCCAM-FLOW v5.5 Unified Fast Runner (T-E Bound-Exact + Habitability Check).

Supports:
  --smoke               Local CPU verification (Zero-GT, F1=0b, NoisyTV 100%,
                        V1/V2/V4/V5/V6/V9 invariants, bootstrap inv_dyn
                        apoptosis bit reclamation, Net2Wider, transfer 0.0 drift,
                        shift 0.0 drift, int4 eval).
  Full mode             Fast single-process Colab T4 GPU runner with optional
                        --freeze-enc-at, --adaptive-ripr, --endogenous-growth,
                        --auto-shift, --eval-int4, --test-shift, multi-bank
                        --load-organ-bank & --save-organ-bank.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

_HERE = Path(__file__).resolve().parent
_V54_DIR = _HERE.parent / "latent_wm_6dof_v54"
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
for _p in (str(_HERE), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from occam_v543_turbo import GpuLatentRingBuffer  # noqa: E402
from occam_v55_meta import OccamV55MetaAgent  # noqa: E402
from occam_v55_unified import OccamV55Agent, physical_invariant_gamma  # noqa: E402
from run_v54_fast import eval_fast  # noqa: E402
from run_v54_turbo import _fill_latent_replay_from_rgb  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator, FrameStacker, Uint8ReplayBuffer  # noqa: E402


def assess_habitability(fw_rep, act_dim, action_repeat, env_step_obs_r=None):
    """Classify world port into Axiom I-III Habitability Zone."""
    if fw_rep["n_kept_total"] == 0:
        return {"status": "REFUSED_ZERO_CAUSAL", "habitable": False}
    nz_frac = float(np.mean(np.asarray(env_step_obs_r) > 0.0)) if env_step_obs_r else -1.0
    warn = (nz_frac == 0.0)
    return {
        "status": "HABITABLE_SPARSE_VOID_WARNING" if warn else "HABITABLE",
        "habitable": True,
        "act_dim": int(act_dim),
        "action_repeat": int(action_repeat),
        "gamma_phys": round(physical_invariant_gamma(action_repeat), 5),
        "b_lambda_certified": round(float(fw_rep["b_lambda_certified"]), 4),
        "n_kept": int(fw_rep["n_kept_total"]),
        "early_reward_nz_frac": round(nz_frac, 4),
    }


def run_smoke(args):
    domain, task = args.task.split("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    aud = rh53.audit_zero_physics_leak(_HERE / "occam_v55_unified.py")
    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, shadow_size=0)
    env_f1 = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 11, action_repeat=args.action_repeat, distractor_mode="FullFrameRandomNoise", shadow_size=0)
    ag_p = OccamV55Agent(env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed)
    f1_rep = ag_p.calibrate_firewall(*rh53.collect_firewall_calibration(env_f1, seed=args.seed + 11, n_bursts=12, burst_len=36))
    g_f1 = (f1_rep["n_kept_total"] == 0) and (ag_p.stage == 0) and (ag_p.pool.used_bits == 0)

    env_ntv = rh53.PixelDMControlEnv("cartpole", "swingup", seed=args.seed + 23, action_repeat=args.action_repeat, distractor_mode="NoisyTV_SwitchMirror", shadow_size=0)
    ag_ntv = OccamV55Agent(env_ntv.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed)
    ntv_rep = AdaptiveRIPrCalibrator(6, 36, 18).run(
        lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env_ntv, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
        ag_ntv.firewall, seed=args.seed + 23
    )
    drej = len(set(ag_ntv.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))

    ag = OccamV55Agent(env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed)
    cal = rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
    ag.calibrate_firewall(*cal)
    buf = Uint8ReplayBuffer(2048, 3, env.act_dim, buffer_device="cpu")
    rh53._collect_transitions(buf, env, n_ctrl_steps=260, seed=args.seed)
    ag.sprout_stage(1)
    assert ag.pi.log_std_max == -0.13
    assert ag.vmax_rew < ag.vmax_q
    for _ in range(10):
        ls = ag.update(buf, batch_size=32)
    d12 = rh53._stage_widen_diff(ag, 2)
    d23 = rh53._stage_widen_diff(ag, 3)
    bits_before_frz = ag.pool.used_bits
    ag.freeze_encoder_to_bank_()
    reclaimed = ag.apop_reclaimed_bits
    assert ag.inv_dyn is None and reclaimed > 0 and ag.pool.used_bits < bits_before_frz

    # Transfer check (0.0 drift)
    bp = out_dir / "smoke_v55_bank.pt"
    ag.save_organ_bank(bp)
    ag_tx = OccamV55Agent(env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed + 5)
    ag_tx.calibrate_firewall(*cal)
    ag_tx.load_organ_bank(bp)
    _ = ag_tx.update(buf, batch_size=32)
    fd = float(ag_tx.frozen_source_drift())

    # Shift check (0.0 base drift)
    env_sh = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 37, action_repeat=args.action_repeat, friction_scale=0.25, gravity_scale=1.40, shadow_size=0)
    r_sh = Uint8ReplayBuffer(1024, 3, env.act_dim, buffer_device="cpu")
    rh53._collect_transitions(r_sh, env_sh, n_ctrl_steps=160, seed=args.seed + 37)
    sh = ag.adapt_dynamics_shift(r_sh, steps=4, batch_size=32)
    bd = float(ag.base_dynamics_drift())

    i4 = ag.make_int4_eval_copy()
    _ = eval_fast(i4, env, n_episodes=1, max_ctrl_steps=20)

    ok = all([aud["passed"], g_f1, drej == 1.0, d12 < 1e-4, d23 < 1e-4, ls["z_std"] > 0.01, ls["a_std"] > 0.05, fd == 0.0, bd == 0.0, reclaimed > 0])
    rep = {
        "all_pass": ok, "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_gt": aud["passed"], "f1_refused": g_f1, "drej": drej,
        "gamma": round(ag.gamma, 5), "vmax_q": round(ag.vmax_q, 3), "vmax_rew": round(ag.vmax_rew, 3),
        "d12": d12, "d23": d23, "z_std": ls["z_std"], "a_std": ls["a_std"],
        "rew_kl": ls["rew_kl"], "jepa_n": ls["jepa_n"], "inv_n": ls["inv_n"],
        "reclaimed_inv_dyn_bits": reclaimed, "used_bits_after_apop": ag.pool.used_bits,
        "frozen_drift": fd, "base_drift": bd, "shift": sh,
    }
    (out_dir / "smoke_v55.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep))
    if not ok:
        raise SystemExit(1)
    print("SMOKE_PASS variant=v55")


def run_full(args):
    domain, task = args.task.split("/")
    device = rh53.resolve_device(args.device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"v55_{domain}_{task}_{args.distractor}_ar{args.action_repeat}_frz{args.freeze_enc_at}_s{args.seed}"
    metrics_path = out_dir / f"metrics_{tag}.jsonl"

    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    eval_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 10000, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    agent_cls = OccamV55MetaAgent if args.meta else OccamV55Agent
    agent = agent_cls(
        act_dim=env.act_dim, action_repeat=args.action_repeat, r_max=args.r_max, device=device,
        b_core_bits=args.b_core, seed=args.seed, use_duals=not args.no_duals,
        gamma=(args.gamma if args.gamma > 0 else None),
    )
    assert rh53.audit_zero_physics_leak(_HERE / "occam_v55_unified.py")["passed"]

    if args.adaptive_ripr:
        fw_rep = AdaptiveRIPrCalibrator(6, 36, 18).run(
            lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
            agent.firewall, seed=args.seed
        )
        agent.mask_8x8_t = torch.tensor(agent.firewall.mask_8x8, device=agent.device, dtype=torch.float32) if fw_rep["n_kept_total"] > 0 else torch.zeros((8, 8), device=agent.device, dtype=torch.float32)
        agent.firewall_report = fw_rep
    else:
        fw_rep = agent.calibrate_firewall(*rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40))

    if fw_rep["n_kept_total"] == 0:
        summary = {"tag": tag, "habitability": assess_habitability(fw_rep, env.act_dim, args.action_repeat), "firewall": fw_rep, "budget": agent.get_budget_stats()}
        (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return

    for bp in (args.load_organ_bank or []):
        agent.load_organ_bank(bp)

    total_ctrl = max(1, int(args.env_steps) // int(args.action_repeat))
    seed_ctrl = max(100, int(args.seed_steps) // int(args.action_repeat))
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    stage2_ctrl = int(0.25 * total_ctrl)
    stage3_ctrl = int(0.55 * total_ctrl)
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))

    rgb_buf = Uint8ReplayBuffer(args.buffer_size, agent.frame_stack, env.act_dim, buffer_device="auto")
    lat_buf = None
    latent_mode = False
    freeze_done = False

    stacker = FrameStacker(k=agent.frame_stack)
    rng = np.random.default_rng(args.seed + 2025)
    t0 = time.perf_counter()
    f = env.reset()
    obs = stacker.reset(f)
    rgb_buf.add_episode_start(f)
    ep_ret, ep_returns, eval_history, early_rewards = 0.0, [], [], []
    utd_acc, last_loss, prev_val_nll, shift_cal_done, hab = 0.0, None, None, False, None

    with metrics_path.open("w", encoding="utf-8") as mf:
        for ctrl_step in range(1, total_ctrl + 1):
            env_step = ctrl_step * args.action_repeat
            if ctrl_step == seed_ctrl and agent.stage == 0:
                agent.sprout_stage(1)
                hab = assess_habitability(fw_rep, env.act_dim, args.action_repeat, early_rewards)
                print("HABITABILITY:", json.dumps(hab), flush=True)
            elif (not args.endogenous_growth) and (not agent.has_frozen_source):
                if ctrl_step == stage2_ctrl and agent.stage == 1:
                    agent.sprout_stage(2)
                elif ctrl_step == stage3_ctrl and agent.stage == 2:
                    agent.sprout_stage(3)

            if args.freeze_enc_at > 0 and (not freeze_done) and env_step >= args.freeze_enc_at and agent.stage >= 1:
                agent.freeze_encoder_to_bank_()
                lat_buf = GpuLatentRingBuffer(args.buffer_size, agent.z_dim, env.act_dim, device=device)
                _fill_latent_replay_from_rgb(agent, rgb_buf, lat_buf, batch_size=256)
                latent_mode, freeze_done = True, True
                del rgb_buf
                rgb_buf = None
                torch.cuda.empty_cache()

            a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32) if ctrl_step <= seed_ctrl else agent.act_batch(obs[None], explore=True)[0]
            fn, r, done = env.step(a)
            if ctrl_step <= seed_ctrl:
                early_rewards.append(r)
            ep_ret += r
            next_obs = stacker.append(fn)
            if latent_mode:
                z_next = agent.encode_u8_to_z(torch.from_numpy(next_obs).unsqueeze(0)).squeeze(0)
                lat_buf.add(z_next, a, r, done=done)
            else:
                rgb_buf.add(fn, a, r, done=done)

            if ctrl_step >= seed_ctrl and agent.stage >= 1:
                utd_acc += float(args.utd)
                while utd_acc >= 1.0:
                    last_loss = agent.update(lat_buf if latent_mode else rgb_buf, batch_size=args.batch_size, latent_only=latent_mode)
                    utd_acc -= 1.0

            if done:
                ep_returns.append(float(ep_ret))
                ep_ret = 0.0
                f = env.reset()
                obs = stacker.reset(f)
                if latent_mode:
                    lat_buf.add_episode_start(agent.encode_u8_to_z(torch.from_numpy(obs).unsqueeze(0)).squeeze(0))
                else:
                    rgb_buf.add_episode_start(f)
            else:
                obs = next_obs

            if (ctrl_step % eval_every_ctrl == 0) or (ctrl_step == total_ctrl):
                if args.endogenous_growth and (not latent_mode) and (not agent.has_frozen_source) and 1 <= agent.stage < 3:
                    cur_nll = agent.eval_val_nll(rgb_buf, batch_size=128)
                    gain = (prev_val_nll - cur_nll) if prev_val_nll is not None else 0.0
                    prev_val_nll = cur_nll
                    nb = agent.estimate_next_stage_bits(agent.stage + 1)
                    if agent.growth_gate.should_widen(agent.firewall.b_lambda_certified, cur_nll, max(0.0, gain), agent.pool.used_bits, nb, agent.pool.capacity_bits):
                        agent.sprout_stage(agent.stage + 1)

                if args.auto_shift and (not latent_mode) and agent.stage >= 1:
                    if not shift_cal_done:
                        agent.shift_detector.calibrate([agent.eval_1step_dyn_mse(rgb_buf, 64) for _ in range(16)])
                        shift_cal_done = True
                    elif agent.shift_detector.observe(agent.eval_1step_dyn_mse(rgb_buf, 64)):
                        agent.adapt_dynamics_shift(rgb_buf, steps=80, batch_size=128)
                        agent.shift_detector.mark_adapted([agent.eval_1step_dyn_mse(rgb_buf, 64) for _ in range(12)])

                n_ep = args.final_eval_episodes if (ctrl_step == total_ctrl) else args.eval_episodes
                ev = eval_fast(agent, eval_env, n_episodes=n_ep, max_ctrl_steps=max_ep_ctrl)
                elapsed = time.perf_counter() - t0
                rec = {
                    "env_step": env_step, "elapsed_sec": round(elapsed, 2),
                    "env_steps_per_sec": round(env_step / max(1e-6, elapsed), 1),
                    "stage": agent.stage, "latent_mode": latent_mode,
                    "eval_mean": round(ev["mean"], 2), "eval_std": round(ev["std"], 2),
                    "train_ep_recent": round(float(np.mean(ep_returns[-5:])), 2) if ep_returns else 0.0,
                    "model_bits": int(agent.pool.used_bits),
                    "apop_reclaimed_bits": int(agent.apop_reclaimed_bits),
                    "latent_replay_bits_u4": int(lat_buf.billed_bits_uint4()) if latent_mode else 0,
                    "frozen_drift": float(agent.frozen_source_drift()),
                    "shift_triggers": int(agent.shift_detector.triggers),
                    "duals": agent.duals.snapshot() if agent.use_duals else None,
                    "loss": last_loss,
                }
                eval_history.append(rec)
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                print(json.dumps(rec), flush=True)

    int4_res = eval_fast(agent.make_int4_eval_copy(), eval_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl) if args.eval_int4 else None
    shift_res = None
    if args.test_shift:
        sh_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 20000, action_repeat=args.action_repeat, distractor_mode=args.distractor, friction_scale=0.25, gravity_scale=1.40, shadow_size=0)
        b_sh = eval_fast(agent, sh_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl)
        r_sh = Uint8ReplayBuffer(8192, agent.frame_stack, env.act_dim, buffer_device="auto")
        rh53._collect_transitions(r_sh, sh_env, n_ctrl_steps=1600, seed=args.seed + 20000)
        a_info = agent.adapt_dynamics_shift(r_sh, steps=120, batch_size=128)
        a_sh = eval_fast(agent, sh_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl)
        shift_res = {"before_mean": round(b_sh["mean"], 2), "after_mean": round(a_sh["mean"], 2), "base_dynamics_drift": float(agent.base_dynamics_drift()), "adapt_info": a_info}

    if args.save_organ_bank:
        agent.save_organ_bank(args.save_organ_bank)

    summary = {
        "tag": tag, "task": args.task, "distractor": args.distractor, "action_repeat": args.action_repeat,
        "gamma": agent.gamma, "vmax_q": agent.vmax_q, "vmax_rew": agent.vmax_rew,
        "freeze_enc_at": args.freeze_enc_at, "apop_reclaimed_bits": agent.apop_reclaimed_bits,
        "env_steps": args.env_steps, "total_sec": round(time.perf_counter() - t0, 2),
        "env_steps_per_sec": round(args.env_steps / max(1e-6, time.perf_counter() - t0), 1),
        "habitability": hab, "firewall": fw_rep, "budget": agent.get_budget_stats(),
        "frozen_source_drift": float(agent.frozen_source_drift()),
        "final_eval": eval_history[-1] if eval_history else None,
        "eval_history": eval_history, "int4_eval": int4_res, "shift_eval": shift_res,
    }
    sp = out_dir / f"summary_{tag}.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE tag={tag} total_sec={summary['total_sec']} eps={summary['env_steps_per_sec']} final={summary['final_eval']['eval_mean']} int4={int4_res['mean'] if int4_res else None}", flush=True)


def main():
    p = argparse.ArgumentParser(description="OCCAM-FLOW v5.5 Unified Fast Runner")
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--env-steps", type=int, default=200_000)
    p.add_argument("--seed-steps", type=int, default=4_000)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--final-eval-episodes", type=int, default=10)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--r-max", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=-1.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--utd", type=float, default=0.25)
    p.add_argument("--freeze-enc-at", type=int, default=0)
    p.add_argument("--distractor", default="Clean", choices=["Clean", "NoisyTV_SwitchMirror", "FullFrameRandomNoise"])
    p.add_argument("--b-core", type=int, default=16_000_000)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-int4", action="store_true")
    p.add_argument("--test-shift", action="store_true")
    p.add_argument("--adaptive-ripr", action="store_true")
    p.add_argument("--endogenous-growth", action="store_true")
    p.add_argument("--auto-shift", action="store_true")
    p.add_argument("--no-duals", action="store_true")
    p.add_argument("--meta", action="store_true")
    p.add_argument("--load-organ-bank", action="append", default=[])
    p.add_argument("--save-organ-bank", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=str(_HERE / "results"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run_smoke(a) if a.smoke else run_full(a)


if __name__ == "__main__":
    main()
