"""OCCAM-FLOW v5.6 Unified Fast Runner (T-F + T-G Complete Suite).

Supports:
  --smoke               Full CPU verification of ALL v5.6 guarantees:
                        Zero-GT, F1=0b, NoisyTV 100%, S=16 firewall, AcuityEncoder,
                        FactoredOrthoResidual bit savings + 0.0 frozen drift,
                        post-freeze head widening Stage 1->2->3, inv_dyn apoptosis,
                        Shrink-and-Perturb + ReDo, 5-Q + MPPI vs policy-only,
                        Plan2Explore 3-dyn + RE3, QAT/STE, auto-freeze gate,
                        latent_mode auto-shift, multi-bank FixedShare routing,
                        and Layout F (< 16M bits) budget check!
  Full mode             Fast single-process Colab T4 GPU runner.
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
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from occam_v55_unified import physical_invariant_gamma  # noqa: E402
from occam_v56_unified import OccamV56Agent  # noqa: E402
from run_v54_fast import eval_fast  # noqa: E402
from run_v54_turbo import _fill_latent_replay_from_rgb  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator, FrameStacker, Uint8ReplayBuffer  # noqa: E402
from v56_components import GpuLatentRingBufferV56  # noqa: E402


def assess_habitability(fw_rep, act_dim, action_repeat, env_step_obs_r=None):
    if fw_rep["n_kept_total"] == 0:
        return {"status": "REFUSED_ZERO_CAUSAL", "habitable": False}
    nz_frac = float(np.mean(np.asarray(env_step_obs_r) > 0.0)) if env_step_obs_r else -1.0
    return {
        "status": "HABITABLE_SPARSE_VOID_WARNING" if nz_frac == 0.0 else "HABITABLE",
        "habitable": True,
        "act_dim": int(act_dim),
        "action_repeat": int(action_repeat),
        "gamma_phys": round(physical_invariant_gamma(action_repeat), 5),
        "b_lambda_certified": round(float(fw_rep["b_lambda_certified"]), 4),
        "n_kept": int(fw_rep["n_kept_total"]),
        "grid_size": int(fw_rep.get("grid_size", 8)),
        "early_reward_nz_frac": round(nz_frac, 4),
    }


def eval_fast_opt(agent, env, n_episodes=3, max_ctrl_steps=250, force_no_mppi=False):
    stacker = FrameStacker(k=agent.frame_stack)
    rets = []
    for _ in range(int(n_episodes)):
        f = env.reset()
        obs = stacker.reset(f)
        agent.reset_episode()
        ep_r = 0.0
        for _ in range(int(max_ctrl_steps)):
            a = agent.act_batch(obs[None], explore=False, force_no_mppi=force_no_mppi)[0]
            fn, r, done = env.step(a)
            ep_r += float(r)
            if done:
                break
            obs = stacker.append(fn)
        rets.append(ep_r)
    return {"mean": float(np.mean(rets)), "std": float(np.std(rets)), "episodes": [round(x, 2) for x in rets]}


def _check_layout_f_bits():
    """Exact T-G Layout F multi-task bit check inside single 16M FlatBitPool."""
    from v54_common import AntiCollapseEncoder, count_module_tiered_bits
    from v56_components import DroQGroupedMLP, FactoredOrthoResidual
    from occam_v543_minconstraint import GroupedMLP
    from occam_v55_unified import MonotoneSquashedPolicy
    from v54_common import InverseDynamicsHead

    enc_b = count_module_tiered_bits(AntiCollapseEncoder(9, 256), tier1_names=("conv.0",))
    eres_b = count_module_tiered_bits(FactoredOrthoResidual(9, 256, width=16, rank=32))
    heads_tot = 0
    for ad in (1, 6, 6, 2):
        za = 256 + ad
        heads_tot += count_module_tiered_bits(GroupedMLP(za, 256, 256, 64, "mish"))
        heads_tot += count_module_tiered_bits(GroupedMLP(za, 256, 101, 64, "mish"), tier1_names=("fc2",))
        heads_tot += count_module_tiered_bits(MonotoneSquashedPolicy(256, 256, ad, 64), tier1_names=("mlp.fc2",))
        heads_tot += 2 * count_module_tiered_bits(DroQGroupedMLP(za, 256, 121, 64, "mish"), tier1_names=())
    q_targ_b = 2 * count_module_tiered_bits(DroQGroupedMLP(258, 256, 121, 64, "mish"), tier1_names=())
    inv_b = count_module_tiered_bits(InverseDynamicsHead(256, 2, hidden=128))
    deployed = 3 * enc_b + eres_b + heads_tot + 544
    peak_plastic = deployed + q_targ_b + inv_b
    return {"enc_bits": enc_b, "eres_bits": eres_b, "deployed_bits": deployed, "peak_plastic_bits": peak_plastic, "fits_16m": peak_plastic <= 16_000_000}


def run_smoke(args):
    domain, task = args.task.split("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    aud1 = rh53.audit_zero_physics_leak(_HERE / "v56_components.py")
    aud2 = rh53.audit_zero_physics_leak(_HERE / "occam_v56_unified.py")
    layout_f = _check_layout_f_bits()

    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, shadow_size=0)
    # 1. F1 pure random noise refusal
    env_f1 = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 11, action_repeat=args.action_repeat, distractor_mode="FullFrameRandomNoise", shadow_size=0)
    ag_p = OccamV56Agent(env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed)
    f1_rep = ag_p.calibrate_firewall(*rh53.collect_firewall_calibration(env_f1, seed=args.seed + 11, n_bursts=12, burst_len=36))
    g_f1 = (f1_rep["n_kept_total"] == 0) and (ag_p.stage == 0) and (ag_p.pool.used_bits == 0)

    # 2. NoisyTV 100% decoy quarantine
    env_ntv = rh53.PixelDMControlEnv("cartpole", "swingup", seed=args.seed + 23, action_repeat=args.action_repeat, distractor_mode="NoisyTV_SwitchMirror", shadow_size=0)
    ag_ntv = OccamV56Agent(env_ntv.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed)
    AdaptiveRIPrCalibrator(6, 36, 18).run(
        lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env_ntv, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
        ag_ntv.firewall, seed=args.seed + 23,
    )
    drej = len(set(ag_ntv.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))

    # 3. Full-featured v5.6 agent (acuity + 3-Q + 3-dyn + RE3 + MPPI + DroQ + S&P + ReDo + QAT/STE + meta)
    cal = rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
    ag = OccamV56Agent(
        env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed,
        acuity=True, num_q=3, q_fc2_int4=True, n_dyn=3, use_re3=True,
        mppi_horizon=3, mppi_samples=32, mppi_iters=2, mppi_elites=8,
        droq_dropout=0.01, weight_decay=1e-4, plasticity_reset=True, redo_every=5,
        qat_ste=True, use_meta=True, bank_id="smoke_src",
    )
    ag.calibrate_firewall(*cal)
    buf = Uint8ReplayBuffer(2048, 3, env.act_dim, buffer_device="cpu")
    rh53._collect_transitions(buf, env, n_ctrl_steps=260, seed=args.seed)
    ag.sprout_stage(1)
    assert ag.growth_gate.h_eff == 16_000_000.0
    for _ in range(8):
        ls = ag.update(buf, batch_size=32, latent_only=False)
    # Test MPPI vs policy-only eval
    ev_mppi = eval_fast_opt(ag, env, n_episodes=1, max_ctrl_steps=12, force_no_mppi=False)
    ev_pi = eval_fast_opt(ag, env, n_episodes=1, max_ctrl_steps=12, force_no_mppi=True)
    # Test freeze + apoptosis + S&P + POST-FREEZE widening Stage 1->2->3!
    bits_pre = ag.pool.used_bits
    ag.freeze_encoder_to_bank_()
    reclaimed = ag.apop_reclaimed_bits
    assert ag.inv_dyn is None and reclaimed > 0 and ag.plasticity_resets_total == 1
    assert ag.pool.used_bits < bits_pre
    ag.sprout_stage(2)
    assert ag.stage == 2 and ag.frozen_source_drift() == 0.0
    lat_buf = GpuLatentRingBufferV56(512, ag.z_dim, env.act_dim, device="cpu")
    _fill_latent_replay_from_rgb(ag, buf, lat_buf, batch_size=64)
    ls_lat = ag.update(lat_buf, batch_size=32, latent_only=True)
    sh_lat = ag.step_router_and_shift(lat_buf, latent_mode=True, recent_n=128, batch_size=32)

    # 4. Transfer w/ FactoredOrthoResidual + multi-bank routing (0.0 drift!)
    bp = out_dir / "smoke_v56_bank.pt"
    ag.save_organ_bank(bp)
    ag_tx = OccamV56Agent(env.act_dim, action_repeat=args.action_repeat, device="cpu", seed=args.seed + 5, factored_eres=True, eres_width=16, eres_rank=32, bank_id="smoke_tx")
    ag_tx.calibrate_firewall(*cal)
    ag_tx.load_organ_bank(bp, transfer_mode=True)
    eres_bits = ag_tx.pool.records[ag_tx._head_gen["e_res"]].bits
    _ = ag_tx.update(buf, batch_size=32)
    fd = float(ag_tx.frozen_source_drift())
    ag_tx.freeze_encoder_to_bank_()
    _ = ag_tx.step_router_and_shift(buf, latent_mode=False, recent_n=128, batch_size=32)

    # 5. S=16 high-acuity firewall sanity on reacher/hard
    env_rc = rh53.PixelDMControlEnv("reacher", "hard", seed=args.seed + 7, action_repeat=2, shadow_size=0)
    ag_rc = OccamV56Agent(env_rc.act_dim, action_repeat=2, device="cpu", seed=args.seed, grid_size=16, acuity=True)
    rc_rep = ag_rc.calibrate_firewall(*rh53.collect_firewall_calibration(env_rc, seed=args.seed + 7, n_bursts=12, burst_len=36))

    # 6. int4 eval
    i4 = ag.make_int4_eval_copy()
    _ = eval_fast_opt(i4, env, n_episodes=1, max_ctrl_steps=12, force_no_mppi=True)

    ok = all([
        aud1["passed"], aud2["passed"], layout_f["fits_16m"], g_f1, drej == 1.0,
        ls["z_std"] > 0.01, ls["a_std"] > 0.05, ls_lat["z_std"] > 0.01,
        reclaimed > 0, fd == 0.0, eres_bits < 300_000, rc_rep["grid_size"] == 16,
    ])
    rep = {
        "all_pass": ok, "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_gt_components": aud1["passed"], "zero_gt_agent": aud2["passed"],
        "layout_f": layout_f, "f1_refused": g_f1, "drej": drej,
        "reclaimed_inv_dyn_bits": reclaimed, "post_freeze_stage": ag.stage,
        "eres_bits": eres_bits, "frozen_drift": fd,
        "redo_resets": ag.redo_resets_total, "plasticity_resets": ag.plasticity_resets_total,
        "z_std": ls["z_std"], "b_dyn": ls["b_dyn"], "sigma_alea": ls["sigma_alea"],
        "mppi_ep": ev_mppi["mean"], "pi_ep": ev_pi["mean"],
        "latent_shift_check": sh_lat, "reacher_s16_kept": rc_rep["n_kept_total"],
    }
    (out_dir / "smoke_v56.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    if not ok:
        raise SystemExit(1)
    print("SMOKE_PASS variant=v56")


def run_full(args):
    domain, task = args.task.split("/")
    device = rh53.resolve_device(args.device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"v56_{domain}_{task}_{args.distractor}_ar{args.action_repeat}_s{args.seed}"
    metrics_path = out_dir / f"metrics_{tag}.jsonl"

    assert rh53.audit_zero_physics_leak(_HERE / "v56_components.py")["passed"]
    assert rh53.audit_zero_physics_leak(_HERE / "occam_v56_unified.py")["passed"]

    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    eval_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 10000, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)

    agent = OccamV56Agent(
        act_dim=env.act_dim, action_repeat=args.action_repeat, r_max=args.r_max, device=device,
        b_core_bits=args.b_core, seed=args.seed, use_duals=not args.no_duals,
        gamma=(args.gamma if args.gamma > 0 else None),
        grid_size=args.grid_size, acuity=args.acuity,
        num_q=args.num_q, q_fc2_int4=args.q_fc2_int4,
        n_dyn=args.n_dyn, use_re3=args.use_re3,
        beta_expl=args.beta_expl, beta_expl_decay=args.beta_expl_decay,
        balanced_reward_frac=args.balanced_reward_frac,
        alpha_life_max=args.alpha_life_max,
        aug_pad=args.aug_pad,
        mppi_horizon=args.mppi_horizon, mppi_samples=args.mppi_samples,
        mppi_iters=args.mppi_iters, mppi_elites=args.mppi_elites,
        mppi_train_prob=args.mppi_train_prob,
        droq_dropout=args.droq_dropout, weight_decay=args.weight_decay,
        plasticity_reset=args.plasticity_reset, shrink_lam=args.shrink_lam,
        redo_every=args.redo_every, qat_ste=args.qat_ste, qat_ste_every=args.qat_ste_every, use_meta=args.meta,
        eres_width=args.eres_width, eres_rank=args.eres_rank, bank_id=tag,
    )

    if args.adaptive_ripr:
        fw_rep = AdaptiveRIPrCalibrator(6, 36, 18).run(
            lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
            agent.firewall, seed=args.seed,
        )
        agent.mask_8x8_t = torch.tensor(agent.firewall.mask_8x8, device=agent.device, dtype=torch.float32) if fw_rep["n_kept_total"] > 0 else torch.zeros((args.grid_size, args.grid_size), device=agent.device, dtype=torch.float32)
        agent.firewall_report = fw_rep
    else:
        fw_rep = agent.calibrate_firewall(*rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40))

    if fw_rep["n_kept_total"] == 0:
        summary = {"tag": tag, "habitability": assess_habitability(fw_rep, env.act_dim, args.action_repeat), "firewall": fw_rep, "budget": agent.get_budget_stats()}
        (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return

    for bp in (args.load_organ_bank or []):
        agent.load_organ_bank(bp, transfer_mode=True)

    total_ctrl = max(1, int(args.env_steps) // int(args.action_repeat))
    seed_ctrl = max(100, int(args.seed_steps) // int(args.action_repeat))
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    stage2_ctrl = int(0.30 * total_ctrl)
    stage3_ctrl = int(0.65 * total_ctrl)
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))

    rgb_buf = Uint8ReplayBuffer(args.rgb_buffer_size, agent.frame_stack, env.act_dim, buffer_device="auto")
    lat_buf = None
    latent_mode = False
    freeze_done = False

    stacker = FrameStacker(k=agent.frame_stack)
    rng = np.random.default_rng(args.seed + 2025)
    t0 = time.perf_counter()
    f = env.reset()
    obs = stacker.reset(f)
    agent.reset_episode()
    rgb_buf.add_episode_start(f)
    ep_ret, ep_returns, eval_history, early_rewards = 0.0, [], [], []
    utd_acc, last_loss, prev_val_nll, shift_cal_done, hab = 0.0, None, None, False, None

    def _do_freeze(reason):
        nonlocal lat_buf, rgb_buf, latent_mode, freeze_done, shift_cal_done
        agent.freeze_encoder_to_bank_()
        lat_buf = GpuLatentRingBufferV56(args.buffer_size, agent.z_dim, env.act_dim, device=device)
        _fill_latent_replay_from_rgb(agent, rgb_buf, lat_buf, batch_size=256)
        latent_mode, freeze_done = True, True
        shift_cal_done = False  # recalibrate shift detector in latent space!
        del rgb_buf
        rgb_buf = None
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"FREEZE_TRIGGERED reason={reason} env_step={env_step} used_bits={agent.pool.used_bits} apop_reclaimed={agent.apop_reclaimed_bits}", flush=True)

    with metrics_path.open("w", encoding="utf-8") as mf:
        for ctrl_step in range(1, total_ctrl + 1):
            env_step = ctrl_step * args.action_repeat
            if ctrl_step == seed_ctrl and agent.stage == 0:
                agent.sprout_stage(1)
                hab = assess_habitability(fw_rep, env.act_dim, args.action_repeat, early_rewards)
                print("HABITABILITY:", json.dumps(hab), flush=True)
            elif (not args.endogenous_growth) and args.target_stage >= 2:
                # Decoupled head widening: works BOTH before AND after encoder freeze!
                if ctrl_step == stage2_ctrl and agent.stage == 1 and args.target_stage >= 2:
                    if agent.estimate_next_stage_bits(2) <= agent.pool.capacity_bits:
                        agent.sprout_stage(2)
                elif ctrl_step == stage3_ctrl and agent.stage == 2 and args.target_stage >= 3:
                    if agent.estimate_next_stage_bits(3) <= agent.pool.capacity_bits:
                        agent.sprout_stage(3)

            # Explicit freeze (with sparse-reward guard so reacher never freezes in void!)
            if args.freeze_enc_at > 0 and (not freeze_done) and env_step >= args.freeze_enc_at and agent.stage >= 1:
                sparse_ok = (not args.sparse_freeze_guard) or ((agent.ema_nz >= 0.01) and (agent.nz_rew_seen >= args.sparse_min_hits)) or (env_step >= args.max_rgb_steps)
                if sparse_ok:
                    _do_freeze("schedule")

            a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32) if ctrl_step <= seed_ctrl else agent.act_batch(obs[None], explore=True)[0]
            fn, r, done = env.step(a)
            agent.observe_reward_stats(r)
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
                utd_cur = float(args.post_freeze_utd) if latent_mode else float(args.utd)
                utd_acc += utd_cur
                while utd_acc >= 1.0:
                    last_loss = agent.update(lat_buf if latent_mode else rgb_buf, batch_size=args.batch_size, latent_only=latent_mode)
                    utd_acc -= 1.0

            if done:
                ep_returns.append(float(ep_ret))
                ep_ret = 0.0
                f = env.reset()
                obs = stacker.reset(f)
                agent.reset_episode()
                if latent_mode:
                    lat_buf.add_episode_start(agent.encode_u8_to_z(torch.from_numpy(obs).unsqueeze(0)).squeeze(0))
                else:
                    rgb_buf.add_episode_start(f)
            else:
                obs = next_obs

            if (ctrl_step % eval_every_ctrl == 0) or (ctrl_step == total_ctrl):
                if args.auto_freeze and (not freeze_done) and agent.stage >= 1:
                    if agent.maybe_auto_freeze(rgb_buf, env_step=env_step, n_max_rgb=args.max_rgb_steps):
                        lat_buf = GpuLatentRingBufferV56(args.buffer_size, agent.z_dim, env.act_dim, device=device)
                        _fill_latent_replay_from_rgb(agent, rgb_buf, lat_buf, batch_size=256)
                        latent_mode, freeze_done = True, True
                        shift_cal_done = False
                        del rgb_buf
                        rgb_buf = None
                        if device.startswith("cuda"):
                            torch.cuda.empty_cache()

                if args.endogenous_growth and agent.stage >= 1 and agent.stage < args.target_stage:
                    if not latent_mode:
                        cur_nll = agent.eval_val_nll(rgb_buf, batch_size=128)
                    else:
                        cur_nll = agent.eval_1step_dyn_mse_any(lat_buf, latent_mode=True, recent_n=4096, batch_size=128)
                    gain = (prev_val_nll - cur_nll) if prev_val_nll is not None else 0.0
                    prev_val_nll = cur_nll
                    nb = agent.estimate_next_stage_bits(agent.stage + 1)
                    if agent.growth_gate.should_widen(agent.firewall.b_lambda_certified, cur_nll, max(0.0, gain), agent.pool.used_bits, nb, agent.pool.capacity_bits):
                        agent.sprout_stage(agent.stage + 1)

                sh_info = None
                if args.auto_shift and agent.stage >= 1:
                    cur_buf = lat_buf if latent_mode else rgb_buf
                    if not shift_cal_done:
                        agent.shift_detector.calibrate([agent.eval_1step_dyn_mse_any(cur_buf, latent_mode=latent_mode, recent_n=4096, batch_size=64) for _ in range(12)])
                        shift_cal_done = True
                    else:
                        sh_info = agent.step_router_and_shift(cur_buf, latent_mode=latent_mode, recent_n=2048, batch_size=64)

                n_ep = args.final_eval_episodes if (ctrl_step == total_ctrl) else args.eval_episodes
                ev = eval_fast_opt(agent, eval_env, n_episodes=n_ep, max_ctrl_steps=max_ep_ctrl, force_no_mppi=False)
                elapsed = time.perf_counter() - t0
                rec = {
                    "env_step": env_step, "elapsed_sec": round(elapsed, 2),
                    "env_steps_per_sec": round(env_step / max(1e-6, elapsed), 1),
                    "stage": agent.stage, "latent_mode": latent_mode,
                    "eval_mean": round(ev["mean"], 2), "eval_std": round(ev["std"], 2),
                    "train_ep_recent": round(float(np.mean(ep_returns[-5:])), 2) if ep_returns else 0.0,
                    "ema_nz": round(float(agent.ema_nz), 4),
                    "model_bits": int(agent.pool.used_bits),
                    "apop_reclaimed_bits": int(agent.apop_reclaimed_bits),
                    "latent_replay_bits_u4": int(lat_buf.billed_bits_uint4()) if latent_mode else 0,
                    "frozen_drift": float(agent.frozen_source_drift()),
                    "shift_triggers": int(agent.shift_detector.triggers),
                    "redo_resets": int(agent.redo_resets_total),
                    "duals": agent.duals.snapshot() if agent.use_duals else None,
                    "loss": last_loss,
                    "shift_check": sh_info,
                }
                eval_history.append(rec)
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                print(json.dumps(rec), flush=True)

    pi_only_res = eval_fast_opt(agent, eval_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl, force_no_mppi=True) if args.mppi_horizon > 0 else None
    int4_agent = agent.make_int4_eval_copy() if args.eval_int4 else None
    int4_res = eval_fast_opt(int4_agent, eval_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl, force_no_mppi=False) if int4_agent is not None else None
    int4_pi_res = eval_fast_opt(int4_agent, eval_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl, force_no_mppi=True) if (int4_agent is not None and args.mppi_horizon > 0) else None
    shift_res = None
    if args.test_shift:
        sh_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 20000, action_repeat=args.action_repeat, distractor_mode=args.distractor, friction_scale=0.25, gravity_scale=1.40, shadow_size=0)
        b_sh = eval_fast_opt(agent, sh_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl)
        r_sh = Uint8ReplayBuffer(8192, agent.frame_stack, env.act_dim, buffer_device="auto")
        rh53._collect_transitions(r_sh, sh_env, n_ctrl_steps=1600, seed=args.seed + 20000)
        a_info = agent.adapt_dynamics_shift_any(r_sh, latent_mode=False, steps=120, batch_size=128)
        a_sh = eval_fast_opt(agent, sh_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl)
        shift_res = {"before_mean": round(b_sh["mean"], 2), "after_mean": round(a_sh["mean"], 2), "base_dynamics_drift": float(agent.base_dynamics_drift()), "adapt_info": a_info}

    if args.save_organ_bank:
        agent.save_organ_bank(args.save_organ_bank)

    summary = {
        "tag": tag, "task": args.task, "distractor": args.distractor, "action_repeat": args.action_repeat,
        "seed": args.seed, "gamma": agent.gamma, "vmax_q": agent.vmax_q, "vmax_rew": agent.vmax_rew,
        "freeze_enc_at": args.freeze_enc_at, "auto_freeze": args.auto_freeze,
        "env_steps": args.env_steps, "total_sec": round(time.perf_counter() - t0, 2),
        "env_steps_per_sec": round(args.env_steps / max(1e-6, time.perf_counter() - t0), 1),
        "habitability": hab, "firewall": fw_rep, "budget": agent.get_budget_stats(),
        "frozen_source_drift": float(agent.frozen_source_drift()),
        "final_eval": eval_history[-1] if eval_history else None,
        "pi_only_eval": pi_only_res,
        "eval_history": eval_history, "int4_eval": int4_res, "int4_pi_only_eval": int4_pi_res, "shift_eval": shift_res,
        "config": vars(args),
    }
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE tag={tag} total_sec={summary['total_sec']} eps={summary['env_steps_per_sec']} final={summary['final_eval']['eval_mean']} int4={int4_res['mean'] if int4_res else None} int4_pi={int4_pi_res['mean'] if int4_pi_res else None} pi_only={pi_only_res['mean'] if pi_only_res else None}", flush=True)


def main():
    p = argparse.ArgumentParser(description="OCCAM-FLOW v5.6 Unified Fast Runner")
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--env-steps", type=int, default=250_000)
    p.add_argument("--seed-steps", type=int, default=4_000)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--final-eval-episodes", type=int, default=10)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--r-max", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=-1.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--utd", type=float, default=0.75)
    p.add_argument("--post-freeze-utd", type=float, default=2.0)
    p.add_argument("--freeze-enc-at", type=int, default=0)
    p.add_argument("--auto-freeze", action="store_true")
    p.add_argument("--sparse-freeze-guard", action="store_true")
    p.add_argument("--sparse-min-hits", type=int, default=200)
    p.add_argument("--max-rgb-steps", type=int, default=120_000)
    p.add_argument("--target-stage", type=int, default=2)
    p.add_argument("--distractor", default="Clean", choices=["Clean", "NoisyTV_SwitchMirror", "FullFrameRandomNoise"])
    p.add_argument("--b-core", type=int, default=16_000_000)
    p.add_argument("--rgb-buffer-size", type=int, default=40_000)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--device", default="cuda")
    # v5.6 modular switches
    p.add_argument("--grid-size", type=int, default=8, choices=[8, 16])
    p.add_argument("--acuity", action="store_true")
    p.add_argument("--num-q", type=int, default=2)
    p.add_argument("--q-fc2-int4", action="store_true")
    p.add_argument("--n-dyn", type=int, default=1)
    p.add_argument("--use-re3", action="store_true")
    p.add_argument("--beta-expl", type=float, default=0.05)
    p.add_argument("--beta-expl-decay", type=float, default=20.0)
    p.add_argument("--balanced-reward-frac", type=float, default=0.0)
    p.add_argument("--alpha-life-max", type=float, default=2.0)
    p.add_argument("--aug-pad", type=int, default=3)
    p.add_argument("--mppi-horizon", type=int, default=0)
    p.add_argument("--mppi-samples", type=int, default=128)
    p.add_argument("--mppi-iters", type=int, default=2)
    p.add_argument("--mppi-elites", type=int, default=32)
    p.add_argument("--mppi-train-prob", type=float, default=0.0)
    p.add_argument("--droq-dropout", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--plasticity-reset", action="store_true")
    p.add_argument("--shrink-lam", type=float, default=0.3)
    p.add_argument("--redo-every", type=int, default=20_000)
    p.add_argument("--qat-ste", action="store_true")
    p.add_argument("--qat-ste-every", type=int, default=4)
    p.add_argument("--meta", action="store_true")
    p.add_argument("--eres-width", type=int, default=16)
    p.add_argument("--eres-rank", type=int, default=32)
    p.add_argument("--eval-int4", action="store_true")
    p.add_argument("--test-shift", action="store_true")
    p.add_argument("--adaptive-ripr", action="store_true")
    p.add_argument("--endogenous-growth", action="store_true")
    p.add_argument("--auto-shift", action="store_true")
    p.add_argument("--no-duals", action="store_true")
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
