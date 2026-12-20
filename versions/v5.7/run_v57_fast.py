"""OCCAM-FLOW v5.7 Fast Runner (Pure-Nat Masked-RSSM + H=15 Imag + L2 Self-Monitor).

Supports:
  --smoke       Full CPU verification of ALL v5.7 guarantees:
                Zero-GT AST+text audit, F1=0b refusal, NoisyTV 100% quarantine +
                exact 0.0 decoy pixel decoder gradient, exact FlatBitPool bit
                budgets across {16m_i8gru, 16m, 16m_ssm, 32m}, SelfMonitorOrgan
                < 200K b peak plastic billing, RssmLatentRingBuffer (257 b/tr),
                Option-A case-control reward pass, bank save/evict/transfer with
                0.0 frozen drift, ResidualRSSMShift adaptation (0.0 base drift),
                and QuaRot H_64 tiered deployment clone.
  Full mode     Single-process Colab T4 GPU runner with unannounced shift test,
                AUROC telemetry for L2 SelfMonitorOrgan, dual fp32 + quantized
                evaluation, and full JSON/JSONL + .pt OrganBank logging.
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
_V56_DIR = _HERE.parent / "v5.6"
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V56_DIR), str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from occam_v57_rssm import BUDGET_PRESETS, OccamV57RSSMAgent  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator, Uint8ReplayBuffer  # noqa: E402
from v57_components import (  # noqa: E402
    RssmLatentRingBuffer,
    masked_pixel_sum_nll,
    masked_shift_aug_seq,
)


def _binary_auroc(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact rank-based Mann-Whitney AUROC (no sklearn dependency)
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Tie handling
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(cnt > 1):
        sum_r = np.bincount(inv, weights=ranks)
        ranks = (sum_r / cnt)[inv]
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def eval_v57(agent, env, n_episodes=5, max_ctrl_steps=500):
    rets = []
    # [Theory: C45] Run eval on canonical integer grid when unified_int_forward=True
    with agent.int_forward_ctx():
        for _ in range(int(n_episodes)):
            obs = env.reset()
            agent.reset_episode()
            ep_r = 0.0
            for _ in range(int(max_ctrl_steps)):
                a = agent.act_u8(obs, explore=False)
                obs, r, done = env.step(a)
                ep_r += float(r)
                if done:
                    break
            rets.append(ep_r)
    return {
        "mean": float(np.mean(rets)),
        "std": float(np.std(rets)),
        "episodes": [round(float(x), 2) for x in rets],
    }


def run_smoke(args):
    t0 = time.perf_counter()
    domain, task = args.task.split("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-GT static audit
    aud1 = rh53.audit_zero_physics_leak(_HERE / "v57_components.py")
    aud2 = rh53.audit_zero_physics_leak(_HERE / "occam_v57_rssm.py")
    assert aud1["passed"], f"Zero-GT leak in v57_components.py: {aud1}"
    assert aud2["passed"], f"Zero-GT leak in occam_v57_rssm.py: {aud2}"

    # 2. Exact FlatBitPool budgets across presets (worst-case act_dim=6)
    budget_table = {}
    for bname in BUDGET_PRESETS:
        ag_b = OccamV57RSSMAgent(act_dim=6, action_repeat=4, device="cpu", budget=bname, seed=0)
        ag_b.mask_grid_t = torch.ones((8, 8), dtype=torch.float32)
        ag_b.firewall.mask_8x8 = np.ones((8, 8), dtype=np.float32)
        assert ag_b.sprout_stage(1), f"sprout failed for {bname}"
        bd = ag_b.module_bit_breakdown()
        train_tot = ag_b.pool.used_bits
        ctrl_tot = ag_b.deployed_ctrl_bits()
        sm_peak = ag_b.self_monitor.peak_plastic_bits()
        assert sm_peak < 200_000, f"SelfMonitorOrgan peak {sm_peak} >= 200K"
        recl = ag_b.evict_train_only_()
        post_tot = ag_b.pool.used_bits
        budget_table[bname] = {
            "cap": ag_b.b_core_bits,
            "train_total": train_tot,
            "evicted_bits": recl,
            "post_evict_full": post_tot,
            "deployed_ctrl": ctrl_tot,
            "sm_frozen_int4": ag_b.self_monitor.frozen_int4_bits(),
            "sm_peak_plastic": sm_peak,
            "fits_cap": train_tot <= ag_b.b_core_bits,
        }
        assert train_tot <= ag_b.b_core_bits, f"Overflow {bname}: {train_tot} > {ag_b.b_core_bits}"

    # 3. Exact RssmLatentRingBuffer check (h=256, A=6 -> exact 257 b/tr!)
    lrb = RssmLatentRingBuffer(capacity=128, n_cats=32, h_dim=256, act_dim=6, ckpt_every=64)
    btr_256 = lrb.bits_per_transition()
    assert abs(btr_256 - 257.0) < 1e-6, f"Expected 257 b/tr, got {btr_256}"
    lrb.add(np.arange(32) % 16, np.zeros(256, dtype=np.float32), np.zeros(6), 1.0, False, 1)
    assert np.array_equal(lrb.unpack_z([0])[0], np.arange(32) % 16)

    # 4. Exact 0.0 decoy gradient proof in masked_pixel_sum_nll + shift-first mask
    pred = torch.randn((2, 3, 3, 64, 64), requires_grad=True)
    obs = torch.randint(0, 256, (2, 3, 3, 64, 64), dtype=torch.uint8)
    mask8 = torch.ones((8, 8), dtype=torch.float32)
    mask8[0:3, 0:3] = 0.0  # decoy corner
    _, y_tgt, m_aug = masked_shift_aug_seq(obs, mask8, aug_pad=0, use_symlog_obs=True)
    loss_nll, _ = masked_pixel_sum_nll(pred, y_tgt, m_aug, sigma_x=1.0)
    loss_nll.backward()
    decoy_grad = float(pred.grad[:, :, :, 0:24, 0:24].abs().max().item())
    active_grad = float(pred.grad[:, :, :, 32:64, 32:64].abs().max().item())
    assert decoy_grad == 0.0, f"Decoy gradient leak: {decoy_grad}"
    assert active_grad > 0.0, "Active region gradient vanished"
    # Verify aug_pad=3 keeps shift-first mask exact binary
    x_sh, y_sh, m_sh = masked_shift_aug_seq(obs, mask8, aug_pad=3, use_symlog_obs=True)
    assert set(torch.unique(m_sh).tolist()).issubset({0.0, 1.0})
    assert float((x_sh * (1.0 - m_sh)).abs().max().item()) == 0.0

    # 5. Live DMC smoke: F1 refusal, NoisyTV 100%, training + bank + transfer + shift + int4
    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, shadow_size=0)
    env_f1 = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 11, action_repeat=args.action_repeat, distractor_mode="FullFrameRandomNoise", shadow_size=0)
    ag_f1 = OccamV57RSSMAgent(env.act_dim, action_repeat=args.action_repeat, device="cpu", budget="16m_i8gru", seed=args.seed)
    f1_rep = ag_f1.calibrate_firewall(*rh53.collect_firewall_calibration(env_f1, seed=args.seed + 11, n_bursts=12, burst_len=36))
    assert f1_rep["n_kept_total"] == 0 and ag_f1.stage == 0 and ag_f1.pool.used_bits == 0

    env_ntv = rh53.PixelDMControlEnv("cartpole", "swingup", seed=args.seed + 23, action_repeat=args.action_repeat, distractor_mode="NoisyTV_SwitchMirror", shadow_size=0)
    ag_ntv = OccamV57RSSMAgent(env_ntv.act_dim, action_repeat=args.action_repeat, device="cpu", budget="16m_i8gru", seed=args.seed)
    AdaptiveRIPrCalibrator(6, 36, 18).run(
        lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env_ntv, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
        ag_ntv.firewall, seed=args.seed + 23,
    )
    drej = len(set(ag_ntv.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))
    assert drej >= 1.0, f"NoisyTV decoy rejection {drej} < 1.0"

    # Full training + Option-A cc + bank transfer + shift + quantized clone
    cal = rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
    ag = OccamV57RSSMAgent(
        env.act_dim, action_repeat=args.action_repeat, device="cpu",
        budget=args.budget, seed=args.seed, seq_len=10, burn_in=2,
        imag_horizon=6, imag_batch=16, rew_cc_rho=0.25,
        self_monitor_mode="full", bank_id="smoke_v57_src",
        unified_int_forward=bool(args.unified_int_forward),
    )
    ag.calibrate_firewall(*cal)
    assert ag.sprout_stage(1)
    buf = Uint8ReplayBuffer(512, 1, env.act_dim, buffer_device="cpu")
    obs = env.reset()
    ag.reset_episode()
    buf.add_episode_start(obs)
    for t in range(180):
        a = ag.act_u8(obs, explore=True)
        obs_n, r, done = env.step(a)
        buf.add(obs_n, a, r, done)
        if done or (t % 90 == 89):
            obs = env.reset()
            ag.reset_episode()
            buf.add_episode_start(obs)
        else:
            obs = obs_n
    last_stat = {}
    for s in range(4):
        st = ag.update(buf, batch_size=8, env_step=(s + 1) * 40, recent_ep_ret=10.0 * s)
        if st:
            last_stat = st
    assert last_stat and np.isfinite(last_stat["wm_loss"]) and np.isfinite(last_stat["actor_loss"])

    # Verify save_bank + transfer (0.0 frozen drift!) + shift residual (0.0 base drift!)
    bank_p = out_dir / "smoke_v57_bank.pt"
    ag.save_bank(bank_p)
    ag_tx = OccamV57RSSMAgent(env.act_dim, action_repeat=args.action_repeat, device="cpu", budget=args.budget, seed=args.seed + 1, seq_len=10, burn_in=2, imag_horizon=6, imag_batch=16)
    ag_tx.calibrate_firewall(*cal)
    assert ag_tx.load_bank_transfer(bank_p)
    tx_stat = ag_tx.update(buf, batch_size=8, env_step=100, recent_ep_ret=5.0)
    tx_drift = ag_tx.frozen_source_drift()
    assert tx_drift == 0.0, f"Frozen transfer drift != 0: {tx_drift}"
    sh_rep = ag_tx.adapt_shift_residual(buf, n_steps=3, batch_size=8, lr=1e-3)
    assert sh_rep["base_drift"] == 0.0, f"Base shift drift != 0: {sh_rep['base_drift']}"
    tx_bits = ag_tx.pool.used_bits

    ev_fp = eval_v57(ag, env, n_episodes=1, max_ctrl_steps=10)
    ag_q = ag.clone_quantized_deploy()
    ev_q = eval_v57(ag_q, env, n_episodes=1, max_ctrl_steps=10)
    assert ag_q.decoder_evicted and ag_q.critic_targ_evicted
    if args.unified_int_forward:
        x_probe = env.reset()
        ag.reset_episode()
        ag_q.reset_episode()
        with ag.int_forward_ctx():
            a_int = ag.act_u8(x_probe, explore=False)
        a_dep = ag_q.act_u8(x_probe, explore=False)
        act_gap = float(np.max(np.abs(a_int - a_dep)))
        assert act_gap < 1e-6, f"Unified int action gap {act_gap} >= 1e-6"

    rep = {
        "status": "SMOKE_PASS_V57",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_gt": {"components": aud1["passed"], "agent": aud2["passed"]},
        "f1_bits": ag_f1.pool.used_bits,
        "ntv_drej": drej,
        "decoy_grad": decoy_grad,
        "active_grad": round(active_grad, 6),
        "lrb_bits_per_tr_h256_a6": btr_256,
        "budgets": budget_table,
        "tx_bits_used": tx_bits,
        "tx_frozen_drift": tx_drift,
        "shift_base_drift": sh_rep["base_drift"],
        "last_train_stat": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in last_stat.items()},
        "ev_fp32": ev_fp["mean"],
        "ev_quant": ev_q["mean"],
    }
    print(json.dumps(rep, indent=2))
    print(f"SMOKE_PASS variant=v57 budget={args.budget} tx_bits={tx_bits} tx_drift={tx_drift}")


def run_train(args):
    domain, task = args.task.split("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = args.run_name or f"v57_{domain}_{task}_{args.budget}_{args.env_steps // 1000}k_s{args.seed}"
    log_path = out_dir / f"{run_name}.jsonl"
    sum_path = out_dir / f"summary_{run_name}.json"

    env = rh53.PixelDMControlEnv(
        domain, task, seed=args.seed, action_repeat=args.action_repeat,
        distractor_mode=args.distractor_mode, shadow_size=0,
    )
    eval_env = rh53.PixelDMControlEnv(
        domain, task, seed=args.seed + 1000, action_repeat=args.action_repeat,
        distractor_mode=args.distractor_mode, shadow_size=0,
    )

    ag = OccamV57RSSMAgent(
        env.act_dim, action_repeat=args.action_repeat, device=device,
        budget=args.budget, seed=args.seed, seq_len=args.seq_len,
        burn_in=args.burn_in, imag_horizon=args.imag_horizon,
        imag_batch=args.imag_batch, sigma_x=args.sigma_x,
        use_symlog_obs=bool(args.use_symlog_obs), aug_pad=args.aug_pad,
        beta_dyn=args.beta_dyn, beta_rep=args.beta_rep, free_nats=args.free_nats,
        rew_cc_rho=args.rew_cc_rho, self_monitor_mode=args.self_monitor_mode,
        bank_id=run_name, cell_type=args.cell_type,
        spatial_saliency_kappa=args.spatial_saliency_kappa,
        grid_size=args.grid_size, use_amp=(device == "cuda"),
        unified_int_forward=bool(args.unified_int_forward),
        use_cont_head=bool(args.use_cont_head),
        learnable_sigma_x=bool(args.learnable_sigma_x),
        fwer_firewall=bool(args.fwer_firewall),
    )

    # Layer 2A Firewall Calibration (adaptive Ville stopping, Zero-GT)
    t_start = time.perf_counter()
    fw_rep = AdaptiveRIPrCalibrator(6, 36, 18).run(
        lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env, seed=seed, n_bursts=n_bursts, burst_len=burst_len),
        ag.firewall, seed=args.seed,
    )
    if fw_rep["n_kept_total"] > 0:
        ag.mask_grid_t = torch.tensor(fw_rep["mask_8x8"], dtype=torch.float32, device=ag.device)
    ntv_drej = None
    if args.distractor_mode == "NoisyTV_SwitchMirror":
        ntv_drej = len(set(ag.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))
    if fw_rep["n_kept_total"] == 0:
        summary = {
            "run_name": run_name, "task": args.task, "status": "REFUSED_ZERO_CAUSAL",
            "stage": 0, "model_bits": 0, "firewall": fw_rep,
        }
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return

    if args.load_bank:
        assert ag.load_bank_transfer(args.load_bank), "load_bank_transfer failed"
    else:
        assert ag.sprout_stage(1), "sprout_stage failed"

    # Compute update cadence: B*T frames/update, target train_ratio frames/ctrl
    frames_per_upd = int(args.batch_size) * int(args.seq_len)
    upd_every_ctrl = max(1, int(round(frames_per_upd / max(1.0, float(args.train_ratio)))))
    total_ctrl = int(args.env_steps) // int(args.action_repeat)
    warmup_ctrl = int(args.warmup_env_steps) // int(args.action_repeat)
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    shift_ctrl = (int(args.unannounced_shift_at) // int(args.action_repeat)) if args.unannounced_shift_at > 0 else -1
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))
    latent_after_ctrl = (int(args.latent_after_step) // int(args.action_repeat)) if args.latent_after_step > 0 else -1
    lrb = None

    # Replay buffer on GPU if CUDA (150K x 12.3KB = 1.85 GB on 15.6 GB T4 -> zero H2D!)
    buf_dev = "cuda" if (device == "cuda" and args.replay_cap <= 250_000) else "cpu"
    buf = Uint8ReplayBuffer(int(args.replay_cap), 1, env.act_dim, buffer_device=buf_dev)

    print(
        f"[v5.7 START] {run_name} task={args.task} ar={args.action_repeat} budget={args.budget} "
        f"device={device} buf_dev={buf_dev} bits={ag.pool.used_bits:,} deploy_ctrl={ag.deployed_ctrl_bits():,} "
        f"B={args.batch_size} T={args.seq_len} upd_every={upd_every_ctrl}ctrl sm={args.self_monitor_mode} "
        f"kept={fw_rep['n_kept_total']}/{args.grid_size**2} ntv_drej={ntv_drej}",
        flush=True,
    )

    obs = env.reset()
    ag.reset_episode()
    buf.add_episode_start(obs)
    ep_ret = 0.0
    ep_rets = []
    shift_injected = False
    sm_shift_scores = []
    sm_shift_labels = []
    sm_dres_adapted = False
    history = []
    post_shift_evals = []
    last_stat = {}
    t_log = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as lf:
        for c_step in range(1, total_ctrl + 1):
            env_step = c_step * int(args.action_repeat)
            if shift_ctrl > 0 and c_step == shift_ctrl and not shift_injected:
                env.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                eval_env.set_physics_shift(friction_scale=0.25, gravity_scale=1.40)
                shift_injected = True
                print(f"[v5.7 SHIFT INJECTED] env_step={env_step} friction=0.25x gravity=1.40x", flush=True)

            if c_step <= warmup_ctrl:
                act = np.random.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
            else:
                act = ag.act_u8(obs, explore=True)
            obs_n, r, done = env.step(act)
            if ag.latent_mode and lrb is not None:
                # Store directly into 257 b/tr compressed latent ring (zero raw RGB retained!)
                z_cur = torch.argmax(ag._live_z.reshape(ag.n_cats, ag.n_classes), dim=-1).cpu().numpy()
                lrb.add(z_cur, ag._live_h[0].cpu().numpy(), act, r, done, ep_id=int(buf.cur_ep))
            else:
                buf.add(obs_n, act, r, done)
            ep_ret += float(r)
            if done:
                ep_rets.append(ep_ret)
                ep_ret = 0.0
                obs = env.reset()
                ag.reset_episode()
                buf.cur_ep += 1
                if not ag.latent_mode:
                    buf.add_episode_start(obs)
            else:
                obs = obs_n

            if latent_after_ctrl > 0 and c_step == latent_after_ctrl and not ag.latent_mode:
                lrb = RssmLatentRingBuffer(capacity=int(args.replay_cap), n_cats=ag.n_cats, h_dim=ag.h_dim, act_dim=env.act_dim, ckpt_every=64)
                n_comp = ag.fill_latent_replay_from_rgb(buf, lrb)
                print(f"[v5.7 LATENT MODE] env_step={env_step} compressed={n_comp} b_per_tr={lrb.bits_per_transition():.1f} lrb_bits={lrb.total_bits():,} dec_evicted={ag.decoder_evicted} enc_drift={ag.frozen_source_drift()}", flush=True)

            if c_step > warmup_ctrl and (c_step % upd_every_ctrl == 0):
                rec_r = float(np.mean(ep_rets[-5:])) if ep_rets else ep_ret
                if ag.latent_mode and lrb is not None and lrb.size > args.seq_len + 8:
                    st = ag.update_latent_only(lrb, batch_size=args.batch_size, env_step=env_step, recent_ep_ret=rec_r)
                elif (not ag.latent_mode) and buf.size > args.seq_len + 8:
                    st = ag.update(buf, batch_size=args.batch_size, env_step=env_step, recent_ep_ret=rec_r)
                else:
                    st = {}
                if st:
                    last_stat = st
                    sm_shift_scores.append(float(st.get("sm_shift_p10", 0.0)))
                    sm_shift_labels.append(1 if shift_injected else 0)
                    # BLIND trigger: ZERO access to shift_injected harness flag!
                    # [Theory: C29/T-H7 Ville 2^-6 false-alarm bound OR L2 full-mode consensus]
                    sh_e = float(st.get("shift_e_val", 0.0))
                    sm_p = float(ag._last_sm_gates["dres_trigger_p"])
                    if (not sm_dres_adapted) and (
                        sh_e >= 6.0 or (ag.self_monitor_mode == "full" and sm_p > 0.7 and sh_e >= 3.32)
                    ):
                        sh_r = ag.adapt_shift_residual(buf, n_steps=40, batch_size=min(32, args.batch_size))
                        sm_dres_adapted = True
                        print(f"[v5.7 BLIND D_RES ADAPT] env_step={env_step} sh_e={sh_e:.2f} {sh_r}", flush=True)

            if (c_step % eval_every_ctrl == 0) or (c_step == total_ctrl):
                n_ep = args.final_eval_episodes if c_step == total_ctrl else args.eval_episodes
                ev = eval_v57(ag, eval_env, n_episodes=n_ep, max_ctrl_steps=max_ep_ctrl)
                elapsed = time.perf_counter() - t_start
                rec = {
                    "env_step": env_step,
                    "ctrl_step": c_step,
                    "elapsed_sec": round(elapsed, 2),
                    "env_steps_per_sec": round(env_step / max(1e-3, elapsed), 1),
                    "eval_mean": round(ev["mean"], 2),
                    "eval_std": round(ev["std"], 2),
                    "eval_eps": ev["episodes"],
                    "train_ep_recent": round(float(np.mean(ep_rets[-5:])), 2) if ep_rets else 0.0,
                    "model_bits": int(ag.pool.used_bits),
                    "deploy_ctrl_bits": int(ag.deployed_ctrl_bits()),
                    "frozen_drift": float(ag.frozen_source_drift()),
                    "shift_injected": bool(shift_injected),
                }
                rec.update({k: round(float(v), 4) if isinstance(v, float) else v for k, v in last_stat.items()})
                history.append(rec)
                if shift_injected:
                    post_shift_evals.append(ev["mean"])
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(json.dumps(rec), flush=True)
                t_log = time.perf_counter()

    # Save immutable bank (decoder & critic_targ evicted inside clone/save!)
    bank_path = None
    if args.save_bank:
        bank_path = ag.save_bank(args.save_bank)

    # Quantized deployment evaluation (evicts decoder & critic_targ + QuaRot H_64 int4/int8)
    ag_q = ag.clone_quantized_deploy()
    ev_q = eval_v57(ag_q, eval_env, n_episodes=args.final_eval_episodes, max_ctrl_steps=max_ep_ctrl)
    # Horizon-aligned k-ahead AUROC: p10[i] forecasts whether shift occurs in (i, i+10]
    if shift_ctrl > 0 and len(sm_shift_scores) > 2:
        aligned_lbls = [
            1 if any(sm_shift_labels[j] == 1 for j in range(i + 1, min(len(sm_shift_labels), i + 11))) else 0
            for i in range(len(sm_shift_scores) - 1)
        ]
        auroc_sh = _binary_auroc(sm_shift_scores[:-1], aligned_lbls)
    else:
        auroc_sh = None

    summary = {
        "run_name": run_name,
        "variant": "v57",
        "task": args.task,
        "action_repeat": int(args.action_repeat),
        "seed": int(args.seed),
        "budget": args.budget,
        "cell_type": ag.cell_type,
        "gru_int8": ag.gru_int8,
        "distractor_mode": args.distractor_mode,
        "ntv_drej": ntv_drej,
        "self_monitor_mode": args.self_monitor_mode,
        "rew_cc_rho": float(args.rew_cc_rho),
        "sigma_x": float(args.sigma_x),
        "aug_pad": int(args.aug_pad),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "train_ratio": float(args.train_ratio),
        "replay_cap": int(args.replay_cap),
        "replay_mode": "rssm_latent_compressed" if ag.latent_mode else "raw_rgb_u8",
        "latent_replay_bits": int(lrb.total_bits()) if lrb is not None else 0,
        "replay_bits_raw_u8": 0 if ag.latent_mode else int(buf.size * (64 * 64 * 3 * 8 + env.act_dim * 32 + 33)),
        "joint_total_bits": int(ag.pool.used_bits + (lrb.total_bits() if lrb is not None else buf.size * (64 * 64 * 3 * 8 + env.act_dim * 32 + 33))),
        "learnable_sigma_x": bool(args.learnable_sigma_x),
        "final_sigma_x": round(float(ag.log_sigma_x.detach().exp().clamp(min=ag.sigma_x_min).item()), 4) if ag.log_sigma_x is not None else float(args.sigma_x),
        "fwer_firewall": bool(args.fwer_firewall),
        "kernel_attestations": int(ag.kernel_attestations),
        "kernel_violations": list(ag.kernel_violations),
        "env_steps": int(args.env_steps),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "final_fp32": history[-1]["eval_mean"],
        "eval_weight_mode": "unified_int_ste" if args.unified_int_forward else "fp32_master",
        "optimizer_master_state_bits_unbilled_train_only": int(
            sum(p.numel() for m in (ag.encoder, ag.cell, ag.prior, ag.posterior, ag.actor, ag.rew, ag.critic, ag.cont, ag.decoder) if m is not None for p in m.parameters()) * 96
        ),
        "use_cont_head": bool(args.use_cont_head),
        "final_fp32_std": history[-1]["eval_std"],
        "final_fp32_eps": history[-1]["eval_eps"],
        "final_quant": round(ev_q["mean"], 2),
        "final_quant_std": round(ev_q["std"], 2),
        "final_quant_eps": ev_q["episodes"],
        "train_model_bits": int(ag.pool.used_bits),
        "post_evict_full_bits": int(ag_q.pool.used_bits),
        "deploy_ctrl_bits": int(ag_q.deployed_ctrl_bits()),
        "sm_frozen_int4_bits": ag.self_monitor.frozen_int4_bits() if ag.self_monitor else 0,
        "sm_peak_plastic_bits": ag.self_monitor.peak_plastic_bits() if ag.self_monitor else 0,
        "bit_breakdown_train": ag.module_bit_breakdown(),
        "frozen_source_drift": float(ag.frozen_source_drift()),
        "parent_bank": args.load_bank or None,
        "saved_bank": bank_path,
        "shift_injected_at": int(args.unannounced_shift_at),
        "shift_dres_adapted": bool(sm_dres_adapted),
        "shift_sm_auroc_k10": round(auroc_sh, 4) if auroc_sh is not None else None,
        "post_shift_recovery_auc": round(float(np.mean(post_shift_evals)), 2) if post_shift_evals else None,
        "firewall": {k: v for k, v in fw_rep.items() if k != "mask_8x8"},
        "history": history,
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v5.7 DONE] {run_name} fp32={summary['final_fp32']}±{summary['final_fp32_std']} quant={summary['final_quant']}±{summary['final_quant_std']} elapsed={summary['elapsed_sec']}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--env-steps", type=int, default=300_000)
    p.add_argument("--warmup-env-steps", type=int, default=4_000)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--final-eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--budget", default="16m_i8gru", choices=list(BUDGET_PRESETS.keys()))
    p.add_argument("--cell-type", default=None, choices=[None, "gru", "diag_ssm"])
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--burn-in", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-ratio", type=float, default=128.0)
    p.add_argument("--imag-horizon", type=int, default=15)
    p.add_argument("--imag-batch", type=int, default=256)
    p.add_argument("--sigma-x", type=float, default=1.0)
    p.add_argument("--use-symlog-obs", type=int, default=1)
    p.add_argument("--aug-pad", type=int, default=0)
    p.add_argument("--beta-dyn", type=float, default=0.5)
    p.add_argument("--beta-rep", type=float, default=0.1)
    p.add_argument("--free-nats", type=float, default=1.0)
    p.add_argument("--rew-cc-rho", type=float, default=0.0)
    p.add_argument("--spatial-saliency-kappa", type=float, default=0.0)
    p.add_argument("--grid-size", type=int, default=8)
    p.add_argument("--self-monitor-mode", default="full", choices=["full", "reactive", "off"])
    p.add_argument("--unified-int-forward", type=int, default=1)
    p.add_argument("--use-cont-head", type=int, default=1)
    p.add_argument("--learnable-sigma-x", type=int, default=0)
    p.add_argument("--fwer-firewall", type=int, default=0)
    p.add_argument("--latent-after-step", type=int, default=0)
    p.add_argument("--distractor-mode", default="Clean")
    p.add_argument("--replay-cap", type=int, default=150_000)
    p.add_argument("--load-bank", default="")
    p.add_argument("--save-bank", default="")
    p.add_argument("--unannounced-shift-at", type=int, default=0)
    p.add_argument("--out-dir", default="results_v57")
    p.add_argument("--run-name", default="")
    args = p.parse_args()
    if args.smoke:
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
