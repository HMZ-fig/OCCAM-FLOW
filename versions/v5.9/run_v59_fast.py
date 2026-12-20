"""OCCAM-FLOW v5.9 — Zero-Lag Multi-Lane, Live L2A Branch-Gated & 3-Move Tree GPU Runner.

[Theory: theory_tree/00_root_axioms/THEORY_TAKEOVER_TREE.md Trunks 1-4 & Sec 5;
 PROTOTYPE_FACTOR_MERGE_THEOREM.md; C25; C29; C32; C38; C45; T-E1..T-E4]
Incremental upgrade strictly layered atop frozen v5.8 (L1 <- L2A <- L2B <- L3):
  1. Zero-Lag MultiLaneUint8ReplayBuffer (N_env=4 independent contiguous lanes): every transition
     is pushed and sampleable on the VERY NEXT update (eliminates v5.8's 250-step episode-flush lag!).
  2. Live L2A Diagnostic Branch Routing (FlowDiagnosticProbe): periodically diagnoses observable
     masked streams F(X) to auto-gate Branch A spectral_weight_cap (1.5 smooth vs 16.0 sharp sparse)
     and Branch C eig_beta (0.005 dense vs 0.05 sparse) — cures v5.8's smooth-task KL bloat!
  3. C25 early trust-horizon ramp (4 -> 15 over first 2000 updates) + Pure-Integer UNIT_64 shift
     detector (Zero-Float supermartingale, C38 Hoeffding p0 bound, 0% stationary false alarms).
  4. Full 3-Move Flow-Tree Evolver (SPLIT + COLLAPSE + FACTOR/MERGE + CoW) + NVIDIA GPU EGL ICD.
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
            icd = Path("/tmp/10_nvidia_occam_v59.json")
            if not icd.exists():
                icd.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": cand}}), encoding="utf-8")
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            return


_ensure_nvidia_egl_icd()

_HERE = Path(__file__).resolve().parent
_VERSIONS = _HERE.parent
for _sub in ("v5.9", "v5.8", "v5.7", "v5.6", "v5.5", "v5.4", "v5.3"):
    _p = str(_VERSIONS / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(_VERSIONS) not in sys.path:
    sys.path.insert(0, str(_VERSIONS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator  # noqa: E402
from v57_components import masked_shift_aug_seq, sample_st_categorical  # noqa: E402
from flow_takeover_tree import FlowNode, FlowTakeoverTree  # noqa: E402
from run_v58_fast import CachedQuantRollout, _make_fast_env, evaluate_policy  # noqa: E402

import l1_multilane_kernel as l1  # noqa: E402
from l2a_diagnostic_router import L2ADiagnosticRouter  # noqa: E402
from l2b_adaptive_wm import V59AdaptiveWorldModel  # noqa: E402
from l3_tree_evolver import V59ThreeMoveEvolver  # noqa: E402


class V59CachedQuantRollout(CachedQuantRollout):
    """Bit-exact cached quantized rollout supporting LIVE attached shift_organ (train == eval == deploy).

    [Theory: C45; C29; T-E2] Executes quantized q_shift_organ whenever wm.shift_organ is attached!
    """

    def __init__(self, wm):
        self.q_shift = None
        super().__init__(wm)

    @torch.no_grad()
    def sync_now(self):
        if self.wm.shift_organ is not None:
            if self.q_shift is None:
                self.q_shift = copy.deepcopy(self.wm.shift_organ).eval()
                self._specs = list(self._specs) + [(self.q_shift, (), False)]
            for dp, sp in zip(self.q_shift.parameters(), self.wm.shift_organ.parameters()):
                dp.data.copy_(sp.data)
            for db, sb in zip(self.q_shift.buffers(), self.wm.shift_organ.buffers()):
                db.data.copy_(sb.data)
        super().sync_now()

    @torch.no_grad()
    def act_batch_u8(self, obs_b_u8, h_b, z_b, prev_a_b, explore=True):
        b = self.wm.base
        if b._q_rollout_dirty or (self.wm.shift_organ is not None and self.q_shift is None):
            self.sync_now()
        t_u8 = torch.from_numpy(obs_b_u8).to(b.device).unsqueeze(1)
        x_in, _, _ = masked_shift_aug_seq(t_u8, b.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
        emb = self.q_enc(x_in[:, 0]).float()
        x_cell = torch.cat([z_b, prev_a_b], dim=-1)
        h_n = self.q_cell(x_cell, h_b).float()
        if self.q_shift is not None:
            h_n = h_n + self.q_shift(torch.cat([h_n, z_b], dim=-1), prev_a_b).float()
        post_l = self.q_post(torch.cat([h_n, emb], dim=-1)).float()
        z_n, _ = sample_st_categorical(post_l, b.n_cats, b.n_classes, b.unimix, deterministic=(not explore))
        feat = torch.cat([h_n, z_n], dim=-1)
        act_t, _, _ = self.q_actor.sample_reparam(feat, deterministic=(not explore))
        return act_t.detach().cpu().numpy().astype(np.float32), h_n, z_n, act_t.detach().float()


@torch.no_grad()
def _build_l2a_diagnostic_probe_inputs(multi_buf, rollout, mask_grid_t, horizon=64):
    """Extract compact causal encoder latent stream (T, 16), actions (T, A), and kept patches (N, P, P)."""
    b = rollout.wm.base
    obs_u8, acts, rews, _ = multi_buf.sample_recent_rgb(
        window=max(256, horizon * 8), batch_size=1, horizon=horizon, device=b.device,
    )
    # Encode masked frames in causal encoder latent space (avoids nonlinear pixel-brightness Ridge blindness!)
    x_in, _, _ = masked_shift_aug_seq(obs_u8[:, :-1], mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
    emb = rollout.q_enc(x_in[0]).float()  # (T, 256)
    # Deterministic block-mean pooling 256 -> 16 (well-conditioned: T/2=32 > 16+A)
    x_seq = emb.reshape(emb.shape[0], 16, -1).mean(dim=-1).cpu().numpy()
    a_seq = acts[0].float().cpu().numpy()

    # Kept spatial patches on grayscale frames for Branch A high-frequency acuity
    x_f = obs_u8[0, -8:].float().cpu() / 255.0
    g = int(mask_grid_t.shape[0])
    m_up = F.interpolate(mask_grid_t.detach().cpu().float()[None, None, :, :], size=(64, 64), mode="nearest")[0, 0]
    gray = x_f.mean(dim=1) * m_up[None, :, :]
    p_sz = 64 // g
    blocks = gray.unfold(1, p_sz, p_sz).unfold(2, p_sz, p_sz)
    kept_mask = (mask_grid_t.detach().cpu().float() > 0.5)
    kept_blocks = blocks[:, kept_mask]
    patch_blocks = kept_blocks.reshape(-1, p_sz, p_sz).numpy() if kept_blocks.numel() > 0 else None
    nz_rew = float((rews.abs() > 1e-4).float().mean().item())
    return x_seq, a_seq, patch_blocks, nz_rew


def run_v59(args):
    """Execute OCCAM-FLOW v5.9 zero-lag multi-lane, L2A-gated, pure-int audited training loop.

    [Theory: THEORY_TAKEOVER_TREE.md Trunks 1-4 & Sec 5; PROTOTYPE_FACTOR_MERGE_THEOREM.md]
    """
    t0 = time.perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    n_envs = max(1, int(args.num_envs))
    envs = [_make_fast_env(args.task, args.action_repeat, args.seed + 100 * i, args.distractor_mode) for i in range(n_envs)]
    eval_env = _make_fast_env(args.task, args.action_repeat, args.seed + 9999, args.distractor_mode)

    router = L2ADiagnosticRouter(grid_size=args.grid_size, seed=args.seed)
    wm = V59AdaptiveWorldModel(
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
        router.base_auditor.mask_grid = np.asarray(fw_rep["mask_8x8"], dtype=np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.run_name}.jsonl"
    sum_path = out_dir / f"summary_{args.run_name}.json"

    if fw_rep["n_kept_total"] == 0:
        summary = {"run_name": args.run_name, "variant": "V5.9_multilane_adaptive", "task": args.task,
                   "status": "REFUSED_ZERO_CAUSAL", "model_bits": 0, "firewall": fw_rep}
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return

    rollout = V59CachedQuantRollout(wm)
    leaf_fast = FlowNode("leaf_fast_wm", depth=2, bits=wm.plugin_bit_breakdown()["total_v58"], takeover_err_bits=0.40, sample_weight=1.0)
    parent_rg = FlowNode("parent_macro_rg", depth=1, bits=1_500_000, takeover_err_bits=0.45, sample_weight=1.0, ville_certified=False, children=[leaf_fast])
    tree = FlowTakeoverTree(parent_rg, capacity_bits=16_000_000, depth_tax_bits=128.0, horizon_n=1000)
    evolver = V59ThreeMoveEvolver(wm, router, tree)

    buf_dev = "cuda" if (device == "cuda" and args.replay_cap <= 250_000) else "cpu"
    multi_buf = l1.MultiLaneUint8ReplayBuffer(
        capacity=int(args.replay_cap), n_lanes=n_envs, frame_stack=1,
        act_dim=envs[0].act_dim, buffer_device=buf_dev,
    )
    frames_per_upd = int(args.batch_size) * int(args.seq_len)
    upd_every_ctrl = max(1, int(round(frames_per_upd / max(1.0, float(args.train_ratio)))))
    total_ctrl = int(args.env_steps) // int(args.action_repeat)
    warmup_ctrl = int(args.warmup_env_steps) // int(args.action_repeat)
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    diag_every_ctrl = max(1, int(args.diag_every) // int(args.action_repeat))
    shift_ctrl = (int(args.unannounced_shift_at) // int(args.action_repeat)) if args.unannounced_shift_at > 0 else -1

    bd = wm.enforce_l1_budget()
    ntv_drej = None
    if args.distractor_mode == "NoisyTV_SwitchMirror":
        ntv_drej = len(set(wm.base.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))

    print(
        f"[V5.9 START] {args.run_name} task={args.task} ar={args.action_repeat} n_lanes={n_envs} "
        f"budget={args.budget} bits={bd['total_v58']:,} deploy={wm.base.deployed_ctrl_bits():,} "
        f"spec={int(args.use_spectral)} boed={int(args.use_boed)} kept={fw_rep['n_kept_total']}/{args.grid_size**2} ntv_drej={ntv_drej}",
        flush=True,
    )

    obs_b = np.stack([e.reset() for e in envs], axis=0)
    for i in range(n_envs):
        multi_buf.add_episode_start(i, obs_b[i])
    ep_rets_cur = np.zeros(n_envs, dtype=np.float64)
    ep_rets_done = []

    h_b = torch.zeros((n_envs, wm.base.h_dim), device=wm.device, dtype=torch.float32)
    z_b = torch.zeros((n_envs, wm.base.z_flat), device=wm.device, dtype=torch.float32)
    pa_b = torch.zeros((n_envs, wm.base.act_dim), device=wm.device, dtype=torch.float32)

    ctrl_done = 0
    next_upd_ctrl = warmup_ctrl + upd_every_ctrl
    next_eval_ctrl = eval_every_ctrl
    next_diag_ctrl = max(warmup_ctrl, diag_every_ctrl)
    shift_injected = False
    cal_mses = []
    shift_alarms = 0
    adapt_events = []
    gate_history = []
    history = []
    last_info = {}
    last_gate = {"route": "INIT", "spectral_weight_cap": 1.0, "eig_beta": float(args.eig_beta)}
    if wm.spectral is not None:
        wm.spectral.max_weight_ratio = 1.0  # Parseval-exact isotropic baseline before first L2A diagnostic tick!

    with log_path.open("w", encoding="utf-8") as lf:
        while ctrl_done < total_ctrl:
            if shift_ctrl > 0 and ctrl_done >= shift_ctrl and not shift_injected:
                for e in envs:
                    e.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                eval_env.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                shift_injected = True
                print(f"[V5.9 SHIFT INJECTED] env_step={ctrl_done * args.action_repeat}", flush=True)

            if ctrl_done < warmup_ctrl:
                acts_b = np.random.uniform(-1.0, 1.0, size=(n_envs, envs[0].act_dim)).astype(np.float32)
            else:
                acts_b, h_b, z_b, pa_b = rollout.act_batch_u8(obs_b, h_b, z_b, pa_b, explore=True)

            # ZERO-LAG multi-lane push: immediately sampleable on the very next update!
            for i in range(n_envs):
                obs_n, r, done = envs[i].step(acts_b[i])
                multi_buf.add(i, obs_n, acts_b[i], float(r), bool(done))
                ep_rets_cur[i] += float(r)
                if done:
                    ep_rets_done.append(float(ep_rets_cur[i]))
                    ep_rets_cur[i] = 0.0
                    obs_b[i] = envs[i].reset()
                    multi_buf.add_episode_start(i, obs_b[i])
                    h_b[i].zero_()
                    z_b[i].zero_()
                    pa_b[i].zero_()
                else:
                    obs_b[i] = obs_n
            ctrl_done += n_envs

            # Periodic live L2A diagnostic branch gating (Zero-GT, @no_grad, latent space!)
            if ctrl_done >= next_diag_ctrl and all(ln.size >= 70 for ln in multi_buf.lanes):
                next_diag_ctrl += diag_every_ctrl
                x_seq, a_seq, p_blk, nz_rew = _build_l2a_diagnostic_probe_inputs(
                    multi_buf, rollout, wm.base.mask_grid_t, horizon=64,
                )
                gate, applied = evolver.step_diagnostic_routing(x_seq, a_seq, patch_blocks=p_blk, ema_nz_reward=nz_rew)
                last_gate = dict(applied)
                gate_history.append({
                    "env_step": ctrl_done * args.action_repeat,
                    **applied,
                    "ac_ratio": gate.diagnostic.spatial_ac_ratio,
                    "jump_rate": gate.diagnostic.jump_rate,
                    "tau_relax": gate.diagnostic.tau_relax_steps,
                    "nz_rew": round(nz_rew, 4),
                })

            while ctrl_done >= next_upd_ctrl and any(ln.size >= args.seq_len + 2 for ln in multi_buf.lanes):
                next_upd_ctrl += upd_every_ctrl
                info = wm.update_v59(
                    multi_buf, batch_size=args.batch_size, env_step=ctrl_done * args.action_repeat, log_every=25,
                )
                if "wm_loss" in info:
                    last_info = info
                    cur_env_s = ctrl_done * args.action_repeat
                    if cur_env_s >= 50000:
                        # Measure covariate-shift-invariant dynamics surprise ratio KL_recent / max(KL_replay, 0.5)!
                        kl_rec, kl_rep, r_dyn = wm.measure_dynamics_surprise_ratio(multi_buf, window=256, batch_size=8, horizon=8)
                        last_info["kl_recent"] = kl_rec
                        last_info["kl_replay"] = kl_rep
                        last_info["r_dyn"] = r_dyn
                        if len(cal_mses) < 30:
                            cal_mses.append(r_dyn)
                            if len(cal_mses) == 30:
                                router.int_shift.calibrate(cal_mses, quantile=0.95)
                        else:
                            al, _ = router.int_shift.observe(r_dyn)
                            if al and len(adapt_events) < 3:
                                shift_alarms += 1
                                ad = evolver.adapt_shift_multilane_recent(
                                    multi_buf, window=2048, n_steps=40, batch_size=16, lr=1e-3,
                                )
                                # Re-calibrate pure-int detector on post-adapt surprise ratio!
                                post_rs = [wm.measure_dynamics_surprise_ratio(multi_buf, window=256, batch_size=8, horizon=8)[2] for _ in range(12)]
                                router.int_shift.on_adaptation_committed(post_rs, quantile=0.95)
                                ad["env_step"] = cur_env_s
                                ad["trigger_r_dyn"] = round(r_dyn, 4)
                                adapt_events.append(ad)
                                print(f"[V5.9 PURE-INT SHIFT ADAPT] {ad}", flush=True)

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
                    "l2a_route": last_gate.get("route", "INIT"),
                    "spec_cap": last_gate.get("spectral_weight_cap", 2.0),
                    "eig_beta": last_gate.get("eig_beta", float(args.eig_beta)),
                    "shift_alarms": shift_alarms,
                    "adapt_epochs": router.int_shift.adapt_epochs,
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
        "variant": "V5.9_multilane_adaptive",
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
        "unbilled_train_state": l1.unbilled_train_state_report(
            [wm.base.wm_opt, wm.base.actor_opt, wm.base.critic_opt, wm.boed_opt], multi_buf,
        ),
        "quant_deploy_eval": {"mean": round(fm, 2), "std": round(fs, 2), "eps": feps},
        "shift_alarms": shift_alarms,
        "adapt_events": adapt_events,
        "gate_history": gate_history,
        "history": history,
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[V5.9 DONE] {args.run_name} quant_deploy={fm:.2f}+-{fs:.2f} "
        f"speed={summary['env_steps_per_sec']} env/s elapsed={el_tot:.1f}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="OCCAM-FLOW V5.9 Zero-Lag Multi-Lane Adaptive Runner")
    p.add_argument("--task", default="cheetah/run")
    p.add_argument("--distractor-mode", default="Clean")
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--env-steps", type=int, default=300000)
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
    p.add_argument("--eig-beta", type=float, default=0.005)
    p.add_argument("--unannounced-shift-at", type=int, default=0)
    p.add_argument("--diag-every", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=25000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--final-eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-name", default="V59_run")
    p.add_argument("--out-dir", default="results")
    run_v59(p.parse_args())


if __name__ == "__main__":
    main()
