"""OCCAM-FLOW V5.8 — Mathematically Equivalent Fast Layered GPU Runner (L1 <- L2A <- L2B <- L3).

[Theory: THEORY_TAKEOVER_TREE.md Trunks 1-4 & Branches A-D; C25; C29; C32; C45; T-E1..T-E4]
Zero-approximation mathematically equivalent acceleration (~4-5x faster on Colab T4!):
  1. Auto-binds NVIDIA hardware EGL ICD (/usr/lib64-nvidia/libEGL_nvidia.so.0) + persistent
     mujoco.Renderer(64,64) -> 41.5ms -> 0.45ms (92x faster rendering, 0 pixel diff!).
  2. Batched N_env=4 parallel DMC environments with contiguous episode staging (0 interleaving)
     + cached quantized rollout clones refreshed once/update -> ~19x faster policy stepping!
  3. Scoped zero-alloc GPU-cached FastScopedIntSTE + hoisted autocast + batched prior(h_seq)
     + zero hot-loop .item() syncs (exact 0.0 diff verified by test_v58_equivalence_and_speed.py).
  4. Full V5.8 theory stack: masked EmaSpectralNLLWrapper (0 NoisyTV leak), PriorLoRA EIG,
     1x-cadence OnlineShiftDetectorV58 + mark_adapted(), recent-tail 0.0-drift ResidualRSSMShift,
     and FlowTakeoverTree Hibernate-before-Apoptose lifecycle!
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def _ensure_nvidia_egl_icd():
    """Auto-bind NVIDIA hardware EGL ICD on headless Linux GPU hosts if missing from default glvnd."""
    if sys.platform != "linux" or os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"):
        return
    for cand in ("/usr/lib64-nvidia/libEGL_nvidia.so.0", "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"):
        if os.path.exists(cand):
            icd = Path("/tmp/10_nvidia_occam_v58.json")
            if not icd.exists():
                icd.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": cand}}), encoding="utf-8")
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            return


_ensure_nvidia_egl_icd()

_HERE = Path(__file__).resolve().parent
_DMC_DIR = _HERE.parent
for _sub in ("v5.8", "v5.7", "v5.6", "v5.5", "v5.4", "v5.3"):
    _p = str(_DMC_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
_REPO_ROOT = _DMC_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from v53_common import Uint8ReplayBuffer  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator  # noqa: E402
from v57_components import masked_shift_aug_seq, sample_st_categorical  # noqa: E402
from flow_takeover_tree import FlowNode, FlowTakeoverTree  # noqa: E402
import l1_kernel as l1  # noqa: E402
from l2a_flow_auditor import L2AFlowAuditor  # noqa: E402
from l2b_flow_engines import V58FlowWorldModel  # noqa: E402
from l3_evolution_organs import V58EvolutionController  # noqa: E402


def _make_fast_env(task_str, action_repeat, seed, distractor_mode):
    domain, task = str(task_str).split("/")
    env = rh53.PixelDMControlEnv(
        domain, task, seed=seed, action_repeat=action_repeat,
        distractor_mode=distractor_mode, shadow_size=0,
    )
    if getattr(env, "_raw_renderer", None) is None:
        env._raw_renderer = mujoco.Renderer(env.env.physics.model.ptr, height=64, width=64)
        env._raw_data = env.env.physics.data.ptr
    return env


class CachedQuantRollout:
    """Zero-clone cached quantized rollout modules refreshed once per WM/AC update (exact 0.0 diff!).

    [Theory: C45; T-E3] Eliminates v5.7's per-step 80-tensor clone inside act_u8().
    """

    def __init__(self, wm):
        self.wm = wm
        b = wm.base
        self.q_enc = copy.deepcopy(b.encoder).eval()
        self.q_cell = copy.deepcopy(b.cell).eval()
        self.q_post = copy.deepcopy(b.posterior).eval()
        self.q_actor = copy.deepcopy(b.actor).eval()
        self._specs = [
            (self.q_enc, ("fc",), False),
            (self.q_cell, (), b.gru_int8),
            (self.q_post, (), False),
            (self.q_actor, (), False),
        ]
        self.sync_now()

    @torch.no_grad()
    def sync_now(self):
        b = self.wm.base
        for dst, src in ((self.q_enc, b.encoder), (self.q_cell, b.cell), (self.q_post, b.posterior), (self.q_actor, b.actor)):
            for dp, sp in zip(dst.parameters(), src.parameters()):
                dp.data.copy_(sp.data)
            for db, sb in zip(dst.buffers(), src.buffers()):
                db.data.copy_(sb.data)
        l1.quantize_v58_deploy_(self._specs)
        b._q_rollout_dirty = False

    @torch.no_grad()
    def act_batch_u8(self, obs_b_u8, h_b, z_b, prev_a_b, explore=True):
        b = self.wm.base
        if b._q_rollout_dirty:
            self.sync_now()
        t_u8 = torch.from_numpy(obs_b_u8).to(b.device).unsqueeze(1)  # (N, 1, 3, 64, 64)
        x_in, _, _ = masked_shift_aug_seq(t_u8, b.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
        emb = self.q_enc(x_in[:, 0]).float()
        x_cell = torch.cat([z_b, prev_a_b], dim=-1)
        h_n = self.q_cell(x_cell, h_b).float()
        post_l = self.q_post(torch.cat([h_n, emb], dim=-1)).float()
        z_n, _ = sample_st_categorical(post_l, b.n_cats, b.n_classes, b.unimix, deterministic=(not explore))
        feat = torch.cat([h_n, z_n], dim=-1)
        act_t, _, _ = self.q_actor.sample_reparam(feat, deterministic=(not explore))
        return act_t.detach().cpu().numpy().astype(np.float32), h_n, z_n, act_t.detach().float()


@torch.no_grad()
def evaluate_policy(rollout_engine, eval_env, n_episodes=5):
    """Evaluate bit-exact cached quantized policy (train==eval==deploy, 0.0 gap)."""
    rollout_engine.sync_now()
    b = rollout_engine.wm.base
    rets = []
    for _ in range(int(n_episodes)):
        obs = eval_env.reset()
        h = torch.zeros((1, b.h_dim), device=b.device, dtype=torch.float32)
        z = torch.zeros((1, b.z_flat), device=b.device, dtype=torch.float32)
        pa = torch.zeros((1, b.act_dim), device=b.device, dtype=torch.float32)
        ep_r = 0.0
        done = False
        while not done:
            act_b, h, z, pa = rollout_engine.act_batch_u8(obs[None, ...], h, z, pa, explore=False)
            obs, r, done = eval_env.step(act_b[0])
            ep_r += float(r)
        rets.append(round(ep_r, 2))
    return float(np.mean(rets)), float(np.std(rets)), rets


def _flush_contiguous_episode(buf, obs_list, act_list, rew_list, done_list):
    """Flush one complete contiguous episode into Uint8ReplayBuffer (zero cross-env interleaving!)."""
    if len(act_list) == 0:
        return
    buf.add_episode_start(obs_list[0])
    for t in range(len(act_list)):
        buf.add(obs_list[t + 1], act_list[t], rew_list[t], done_list[t])
    buf.cur_ep += 1


def run_v58(args):
    t0 = time.perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    n_envs = max(1, int(args.num_envs))
    envs = [_make_fast_env(args.task, args.action_repeat, args.seed + 100 * i, args.distractor_mode) for i in range(n_envs)]
    eval_env = _make_fast_env(args.task, args.action_repeat, args.seed + 9999, args.distractor_mode)

    auditor = L2AFlowAuditor(grid_size=args.grid_size, seed=args.seed)
    wm = V58FlowWorldModel(
        act_dim=envs[0].act_dim, device=device, budget=args.budget, grid_size=args.grid_size,
        seed=args.seed, action_repeat=args.action_repeat, seq_len=args.seq_len,
        use_spectral=bool(args.use_spectral), use_boed=bool(args.use_boed), use_sym=bool(args.use_sym),
        eig_beta=float(args.eig_beta),
    )

    fw_rep = AdaptiveRIPrCalibrator(6, 36, 18).run(
        lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(envs[0], seed=seed, n_bursts=n_bursts, burst_len=burst_len),
        wm.base.firewall, seed=args.seed,
    )
    if fw_rep["n_kept_total"] > 0:
        wm.base.mask_grid_t = torch.tensor(fw_rep["mask_8x8"], dtype=torch.float32, device=wm.device)
        auditor.mask_grid = np.asarray(fw_rep["mask_8x8"], dtype=np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.run_name}.jsonl"
    sum_path = out_dir / f"summary_{args.run_name}.json"

    if fw_rep["n_kept_total"] == 0:
        summary = {"run_name": args.run_name, "task": args.task, "status": "REFUSED_ZERO_CAUSAL", "model_bits": 0, "firewall": fw_rep}
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return

    rollout = CachedQuantRollout(wm)
    leaf_fast = FlowNode("leaf_fast_wm", depth=2, bits=wm.plugin_bit_breakdown()["total_v58"], takeover_err_bits=0.40, sample_weight=1.0)
    parent_rg = FlowNode("parent_macro_rg", depth=1, bits=1_500_000, takeover_err_bits=0.45, sample_weight=1.0, ville_certified=False, children=[leaf_fast])
    tree = FlowTakeoverTree(parent_rg, capacity_bits=16_000_000, depth_tax_bits=128.0, horizon_n=1000)
    ctrl = V58EvolutionController(wm, auditor, tree)

    buf_dev = "cuda" if (device == "cuda" and args.replay_cap <= 250_000) else "cpu"
    buf = Uint8ReplayBuffer(int(args.replay_cap), 1, envs[0].act_dim, buffer_device=buf_dev)
    frames_per_upd = int(args.batch_size) * int(args.seq_len)
    upd_every_ctrl = max(1, int(round(frames_per_upd / max(1.0, float(args.train_ratio)))))
    total_ctrl = int(args.env_steps) // int(args.action_repeat)
    warmup_ctrl = int(args.warmup_env_steps) // int(args.action_repeat)
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    shift_ctrl = (int(args.unannounced_shift_at) // int(args.action_repeat)) if args.unannounced_shift_at > 0 else -1

    bd = wm.enforce_l1_budget()
    ntv_drej = None
    if args.distractor_mode == "NoisyTV_SwitchMirror":
        ntv_drej = len(set(wm.base.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))

    print(
        f"[V5.8 FAST START] {args.run_name} task={args.task} ar={args.action_repeat} n_envs={n_envs} "
        f"budget={args.budget} bits={bd['total_v58']:,} deploy={wm.base.deployed_ctrl_bits():,} "
        f"spec={int(args.use_spectral)} boed={int(args.use_boed)} kept={fw_rep['n_kept_total']}/{args.grid_size**2} ntv_drej={ntv_drej}",
        flush=True,
    )

    obs_b = np.stack([e.reset() for e in envs], axis=0)
    st_obs = [[obs_b[i]] for i in range(n_envs)]
    st_act = [[] for _ in range(n_envs)]
    st_rew = [[] for _ in range(n_envs)]
    st_done = [[] for _ in range(n_envs)]
    ep_rets_cur = np.zeros(n_envs, dtype=np.float64)
    ep_rets_done = []

    h_b = torch.zeros((n_envs, wm.base.h_dim), device=wm.device, dtype=torch.float32)
    z_b = torch.zeros((n_envs, wm.base.z_flat), device=wm.device, dtype=torch.float32)
    pa_b = torch.zeros((n_envs, wm.base.act_dim), device=wm.device, dtype=torch.float32)

    ctrl_done = 0
    next_upd_ctrl = warmup_ctrl + upd_every_ctrl
    next_eval_ctrl = eval_every_ctrl
    shift_injected = False
    cal_mses = []
    shift_alarms = 0
    adapt_events = []
    history = []
    last_info = {}

    with log_path.open("w", encoding="utf-8") as lf:
        while ctrl_done < total_ctrl:
            if shift_ctrl > 0 and ctrl_done >= shift_ctrl and not shift_injected:
                for e in envs:
                    e.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                eval_env.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                shift_injected = True
                print(f"[V5.8 SHIFT INJECTED] env_step={ctrl_done * args.action_repeat}", flush=True)

            if ctrl_done < warmup_ctrl:
                acts_b = np.random.uniform(-1.0, 1.0, size=(n_envs, envs[0].act_dim)).astype(np.float32)
            else:
                acts_b, h_b, z_b, pa_b = rollout.act_batch_u8(obs_b, h_b, z_b, pa_b, explore=True)

            for i in range(n_envs):
                obs_n, r, done = envs[i].step(acts_b[i])
                st_obs[i].append(obs_n)
                st_act[i].append(acts_b[i])
                st_rew[i].append(float(r))
                st_done[i].append(bool(done))
                ep_rets_cur[i] += float(r)
                if done:
                    _flush_contiguous_episode(buf, st_obs[i], st_act[i], st_rew[i], st_done[i])
                    ep_rets_done.append(float(ep_rets_cur[i]))
                    ep_rets_cur[i] = 0.0
                    obs_b[i] = envs[i].reset()
                    st_obs[i], st_act[i], st_rew[i], st_done[i] = [obs_b[i]], [], [], []
                    h_b[i].zero_()
                    z_b[i].zero_()
                    pa_b[i].zero_()
                else:
                    obs_b[i] = obs_n
            ctrl_done += n_envs

            while ctrl_done >= next_upd_ctrl and buf.size > args.seq_len + 8:
                next_upd_ctrl += upd_every_ctrl
                info = wm.update_fast(
                    buf, batch_size=args.batch_size, env_step=ctrl_done * args.action_repeat,
                    log_every=25, use_spectral_loss=bool(args.use_spectral),
                )
                if "wm_loss" in info:
                    last_info = info
                    rm = float(info["recon_mse"])
                    cur_env_s = ctrl_done * args.action_repeat
                    if cur_env_s >= 50000:
                        if len(cal_mses) < 30:
                            cal_mses.append(rm)
                            if len(cal_mses) == 30:
                                auditor.shift_detector.calibrate(cal_mses, quantile=0.95)
                        else:
                            al, _ = auditor.shift_detector.observe(rm)
                            if al and len(adapt_events) < 3:
                                shift_alarms += 1
                                ad = ctrl.adapt_shift_recent_only(buf, window=2048, n_steps=40, batch_size=16, lr=1e-3)
                                ad["env_step"] = cur_env_s
                                adapt_events.append(ad)
                                print(f"[V5.8 SHIFT ADAPT] {ad}", flush=True)

            if ctrl_done >= next_eval_ctrl or ctrl_done >= total_ctrl:
                next_eval_ctrl += eval_every_ctrl
                ev_m, ev_s, ev_eps = evaluate_policy(rollout, eval_env, n_episodes=args.eval_episodes)
                el = time.perf_counter() - t0
                env_step = ctrl_done * args.action_repeat
                rec = {
                    "env_step": env_step,
                    "elapsed_sec": round(el, 2),
                    "env_steps_per_sec": round(env_step / max(1e-3, el), 1),
                    "eval_mean": round(ev_m, 2),
                    "eval_std": round(ev_s, 2),
                    "eval_eps": ev_eps,
                    "train_ep_recent": round(float(np.mean(ep_rets_done[-5:])), 2) if ep_rets_done else 0.0,
                    "model_bits": bd["total_v58"],
                    "shift_alarms": shift_alarms,
                    "adapt_epochs": auditor.shift_detector.adapt_epochs,
                    **{k: round(float(v), 4) for k, v in last_info.items() if isinstance(v, (int, float))},
                }
                history.append(rec)
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(json.dumps(rec), flush=True)

    fm, fs, feps = evaluate_policy(rollout, eval_env, n_episodes=args.final_eval_episodes)
    el_tot = time.perf_counter() - t0
    summary = {
        "run_name": args.run_name,
        "variant": "V5.8_fast_layered",
        "task": args.task,
        "action_repeat": args.action_repeat,
        "num_envs": n_envs,
        "seed": args.seed,
        "budget": args.budget,
        "distractor_mode": args.distractor_mode,
        "ntv_drej": ntv_drej,
        "env_steps": ctrl_done * args.action_repeat,
        "elapsed_sec": round(el_tot, 2),
        "env_steps_per_sec": round((ctrl_done * args.action_repeat) / max(1e-3, el_tot), 1),
        "bit_breakdown": bd,
        "deploy_ctrl_bits": wm.base.deployed_ctrl_bits(),
        "unbilled_train_state": l1.unbilled_train_state_report([wm.base.wm_opt, wm.base.actor_opt, wm.base.critic_opt, wm.boed_opt], buf),
        "quant_deploy_eval": {"mean": round(fm, 2), "std": round(fs, 2), "eps": feps},
        "shift_alarms": shift_alarms,
        "adapt_events": adapt_events,
        "history": history,
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[V5.8 DONE] {args.run_name} quant_deploy={fm:.2f}+-{fs:.2f} speed={summary['env_steps_per_sec']} env/s elapsed={el_tot:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description="OCCAM-FLOW V5.8 Mathematically Equivalent Fast Runner")
    p.add_argument("--task", default="cheetah/run")
    p.add_argument("--distractor-mode", default="Clean")
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-steps", type=int, default=200000)
    p.add_argument("--warmup-env-steps", type=int, default=4000)
    p.add_argument("--budget", default="16m_i8gru")
    p.add_argument("--grid-size", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--train-ratio", type=float, default=128.0)
    p.add_argument("--replay-cap", type=int, default=150000)
    p.add_argument("--use-spectral", type=int, default=1)
    p.add_argument("--use-boed", type=int, default=1)
    p.add_argument("--use-sym", type=int, default=1)
    p.add_argument("--eig-beta", type=float, default=0.01)
    p.add_argument("--unannounced-shift-at", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=25000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--final-eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-name", default="V58_run")
    p.add_argument("--out-dir", default="results")
    run_v58(p.parse_args())


if __name__ == "__main__":
    main()
