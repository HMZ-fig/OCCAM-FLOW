"""OCCAM-FLOW v5.4 Unified Benchmark Harness (Closed-Loop Theory + Ablations).

Supports:
  - Fixed vs minimal-constraint duals (--no-duals)
  - Adaptive Ville-safe RIPr stopping (--adaptive-ripr)
  - Endogenous LedgerJ + PrimalDualAccuracyPressure Net2Wider (--endogenous-growth)
  - Online RestartSupermartingaleR shift auto-detection (--auto-shift)
  - Live health diagnostics (z_std, a_std, q_std, ent, duals) on every checkpoint
  - Frozen non-null loss logging (fixes v5.3 odd-step loss=null bug)
  - Multiple --load-organ-bank entries for FixedShareOrganRouter transfer
"""
import argparse
import importlib
import json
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
from v54_common import AdaptiveRIPrCalibrator, FrameStacker, Uint8ReplayBuffer  # noqa: E402


VARIANT_REGISTRY = {
    "v543": ("occam_v543_minconstraint", "OccamV543Agent"),
}


def load_v54_agent(variant, act_dim, device, b_core_bits, seed, use_duals=True):
    mod_name, cls_name = VARIANT_REGISTRY[variant]
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    agent = cls(act_dim=act_dim, device=device, b_core_bits=b_core_bits, seed=seed, use_duals=use_duals)
    return agent, Path(mod.__file__)


def run_smoke(args):
    domain, task = args.task.split("/")
    device = rh53.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Gate (a): AST + text Zero-GT audit
    c_aud = rh53.audit_zero_physics_leak(_HERE / "v54_common.py")
    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, shadow_size=0)
    ag_p, mod_path = load_v54_agent(args.variant, env.act_dim, device, args.b_core, args.seed, use_duals=not args.no_duals)
    v_aud = rh53.audit_zero_physics_leak(mod_path)
    gate_a = bool(c_aud["passed"] and v_aud["passed"])

    # Gate (b): F1 FullFrameRandomNoise refusal
    env_f1 = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 11, action_repeat=args.action_repeat, distractor_mode="FullFrameRandomNoise", shadow_size=0)
    f1_cal = rh53.collect_firewall_calibration(env_f1, seed=args.seed + 11, n_bursts=12, burst_len=36)
    f1_rep = ag_p.calibrate_firewall(*f1_cal)
    gate_b = (f1_rep["n_kept_total"] == 0) and (ag_p.stage == 0) and (ag_p.pool.used_bits == 0)

    # Gate (c): Adaptive RIPr NoisyTV 100% decoy rejection
    env_ntv = rh53.PixelDMControlEnv("cartpole", "swingup", seed=args.seed + 23, action_repeat=args.action_repeat, distractor_mode="NoisyTV_SwitchMirror", shadow_size=0)
    ag_ntv, _ = load_v54_agent(args.variant, env_ntv.act_dim, device, args.b_core, args.seed)
    cal_fn = lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env_ntv, seed=seed, n_bursts=n_bursts, burst_len=burst_len)
    ntv_rep = AdaptiveRIPrCalibrator(chunk_bursts=6, burst_len=36, max_bursts=18).run(cal_fn, ag_ntv.firewall, seed=args.seed + 23)
    drej = len(set(ag_ntv.firewall.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))
    gate_c = (drej == 1.0) and (ntv_rep["n_kept_total"] > 0)

    # Gate (d): Anti-collapse health + lossless Net2Wider + QuaRot H_64 int4
    ag, _ = load_v54_agent(args.variant, env.act_dim, device, args.b_core, args.seed, use_duals=not args.no_duals)
    clean_cal = rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
    ag.calibrate_firewall(*clean_cal)
    replay = Uint8ReplayBuffer(capacity=4096, frame_stack=ag.frame_stack, act_dim=env.act_dim, buffer_device="cpu")
    rh53._collect_transitions(replay, env, n_ctrl_steps=260, seed=args.seed)
    ag.sprout_stage(1)
    for _ in range(15):
        ls = ag.update(replay, batch_size=32)
    diff12 = rh53._stage_widen_diff(ag, 2)
    _ = ag.update(replay, batch_size=32)
    diff23 = rh53._stage_widen_diff(ag, 3)
    _ = ag.update(replay, batch_size=32)
    bud = ag.get_budget_stats()
    gate_d = (
        ls["z_std"] > 0.01
        and ls["a_std"] > 0.05
        and diff12 < 1e-4
        and diff23 < 1e-4
        and bud["overflow_events"] == 0
        and bud["used_bits"] <= bud["capacity_bits"]
    )
    i4_ag = ag.make_int4_eval_copy()
    _ = rh53.evaluate_agent(i4_ag, env, n_episodes=1, max_ctrl_steps=20)

    # Gate (e): Continual transfer int4 frozen bank + E_res (0.0 drift)
    bp = out_dir / f"smoke_{args.variant}_bank.pt"
    ag.save_organ_bank(bp)
    ag_tx, _ = load_v54_agent(args.variant, env.act_dim, device, args.b_core, args.seed + 5)
    ag_tx.calibrate_firewall(*clean_cal)
    ag_tx.load_organ_bank(bp)
    _ = ag_tx.update(replay, batch_size=32)
    f_drift = float(ag_tx.frozen_source_drift())
    gate_e = (f_drift == 0.0) and bool(ag_tx.has_frozen_source)

    # Gate (f): Online shift detector + D_res (0.0 base drift)
    base_mses = [ag.eval_1step_dyn_mse(replay, batch_size=64) for _ in range(20)]
    ag.shift_detector.calibrate(base_mses)
    env_sh = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 37, action_repeat=args.action_repeat, friction_scale=0.25, gravity_scale=1.40, shadow_size=0)
    r_sh = Uint8ReplayBuffer(capacity=1024, frame_stack=ag.frame_stack, act_dim=env_sh.act_dim, buffer_device="cpu")
    rh53._collect_transitions(r_sh, env_sh, n_ctrl_steps=160, seed=args.seed + 37)
    sh_info = ag.adapt_dynamics_shift(r_sh, steps=4, batch_size=32)
    b_drift = float(ag.base_dynamics_drift())
    gate_f = b_drift == 0.0

    # Gate (g): Endogenous growth decoy immunity (forced w=64 -> 0% widen)
    eg_decoy = ag.growth_gate.should_widen(0.0, 1.0, 5.0, 1000, 2000, 16_000_000)
    gate_g = (eg_decoy is False)

    all_pass = all([gate_a, gate_b, gate_c, gate_d, gate_e, gate_f, gate_g])
    rep = {
        "variant": args.variant,
        "all_pass": all_pass,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gates": {
            "a_zero_gt": {"pass": gate_a, "common": c_aud, "variant": v_aud},
            "b_f1_refusal": {"pass": gate_b, "n_kept": f1_rep["n_kept_total"]},
            "c_adaptive_ripr_noisytv": {"pass": gate_c, "decoy_rej": drej, "adaptive_bursts": ntv_rep.get("adaptive_bursts"), "adaptive_transitions": ntv_rep.get("adaptive_transitions")},
            "d_anticollapse_widen_int4": {"pass": gate_d, "z_std": ls["z_std"], "a_std": ls["a_std"], "q_std": ls["q_std"], "ent": ls["ent"], "diff_1_to_2": diff12, "diff_2_to_3": diff23, "budget": bud},
            "e_transfer_int4_bank": {"pass": gate_e, "frozen_drift": f_drift, "budget": ag_tx.get_budget_stats()},
            "f_shift_d_res": {"pass": gate_f, "base_drift": b_drift, "shift_info": sh_info},
            "g_endogenous_decoy_block": {"pass": gate_g, "decision": ag.growth_gate.last_decision},
        },
    }
    (out_dir / f"smoke_{args.variant}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({"variant": args.variant, "all_pass": all_pass, "elapsed_sec": rep["elapsed_sec"], "z_std": ls["z_std"], "a_std": ls["a_std"], "drej": drej, "ad_trans": ntv_rep.get("adaptive_transitions"), "used_bits": bud["used_bits"]}))
    if not all_pass:
        raise SystemExit(1)
    print(f"SMOKE_PASS variant={args.variant}")


def run_full(args):
    domain, task = args.task.split("/")
    device = rh53.resolve_device(args.device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.variant}_{domain}_{task}_{args.distractor}_s{args.seed}"
    metrics_path = out_dir / f"metrics_{tag}.jsonl"

    env = rh53.PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    eval_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 10000, action_repeat=args.action_repeat, distractor_mode=args.distractor, shadow_size=0)
    agent, mod_path = load_v54_agent(args.variant, env.act_dim, device, args.b_core, args.seed, use_duals=not args.no_duals)

    if not (rh53.audit_zero_physics_leak(_HERE / "v54_common.py")["passed"] and rh53.audit_zero_physics_leak(mod_path)["passed"]):
        raise RuntimeError("Zero-GT audit failed!")

    if args.adaptive_ripr:
        cal_fn = lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(env, seed=seed, n_bursts=n_bursts, burst_len=burst_len)
        fw_rep = AdaptiveRIPrCalibrator(chunk_bursts=6, burst_len=36, max_bursts=18).run(cal_fn, agent.firewall, seed=args.seed)
        if fw_rep["n_kept_total"] > 0:
            agent.mask_8x8_t = torch.tensor(agent.firewall.mask_8x8, device=agent.device, dtype=torch.float32)
        else:
            agent.mask_8x8_t = torch.zeros((8, 8), device=agent.device, dtype=torch.float32)
        agent.firewall_report = fw_rep
    else:
        cal_data = rh53.collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
        fw_rep = agent.calibrate_firewall(*cal_data)

    if fw_rep["n_kept_total"] == 0:
        summary = {"tag": tag, "status": "REFUSED_ZERO_CAUSAL", "firewall": fw_rep, "budget": agent.get_budget_stats()}
        (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary))
        return

    for bp in (args.load_organ_bank or []):
        agent.load_organ_bank(bp)

    total_ctrl = max(1, int(args.env_steps) // int(args.action_repeat))
    seed_ctrl = max(100, int(args.seed_steps) // int(args.action_repeat))
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    stage2_step = int(0.25 * total_ctrl)
    stage3_step = int(0.55 * total_ctrl)
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))

    replay = Uint8ReplayBuffer(capacity=args.buffer_size, frame_stack=agent.frame_stack, act_dim=env.act_dim, buffer_device="auto")
    stacker = FrameStacker(k=agent.frame_stack)
    rng = np.random.default_rng(args.seed + 2025)

    t0 = time.perf_counter()
    f = env.reset()
    obs = stacker.reset(f)
    replay.add_episode_start(f)
    ep_ret = 0.0
    ep_returns = []
    eval_history = []
    utd_acc = 0.0
    last_loss = None
    prev_val_nll = None
    shift_cal_done = False

    with metrics_path.open("w", encoding="utf-8") as mf:
        for ctrl_step in range(1, total_ctrl + 1):
            env_step = ctrl_step * args.action_repeat
            if ctrl_step == seed_ctrl and agent.stage == 0:
                agent.sprout_stage(1)
            elif (not args.endogenous_growth) and (not agent.has_frozen_source):
                if ctrl_step == stage2_step and agent.stage == 1:
                    agent.sprout_stage(2)
                elif ctrl_step == stage3_step and agent.stage == 2:
                    agent.sprout_stage(3)

            if ctrl_step <= seed_ctrl:
                a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
            else:
                a = agent.act(obs, step=ctrl_step, total_steps=total_ctrl, explore=True)

            fn, r, done = env.step(a)
            ep_ret += r
            replay.add(fn, a, r, done=done)
            obs = stacker.append(fn)

            if ctrl_step >= seed_ctrl and agent.stage >= 1:
                utd_acc += float(args.utd)
                while utd_acc >= 1.0:
                    last_loss = agent.update(replay, batch_size=args.batch_size)
                    utd_acc -= 1.0

            if done:
                ep_returns.append(float(ep_ret))
                ep_ret = 0.0
                f = env.reset()
                obs = stacker.reset(f)
                replay.add_episode_start(f)

            if (ctrl_step % eval_every_ctrl == 0) or (ctrl_step == total_ctrl):
                # Optional endogenous growth check (LedgerJ + PrimalDual)
                if args.endogenous_growth and (not agent.has_frozen_source) and agent.stage >= 1 and agent.stage < 3:
                    cur_nll = agent.eval_val_nll(replay, batch_size=128)
                    gain = (prev_val_nll - cur_nll) if prev_val_nll is not None else 0.0
                    prev_val_nll = cur_nll
                    next_bits = agent.estimate_next_stage_bits(agent.stage + 1)
                    if agent.growth_gate.should_widen(
                        agent.firewall.b_lambda_certified,
                        val_error=cur_nll,
                        delta_nll_gain=max(0.0, gain),
                        cur_bits=agent.pool.used_bits,
                        next_bits=next_bits,
                        cap_bits=agent.pool.capacity_bits,
                    ):
                        agent.sprout_stage(agent.stage + 1)

                # Optional online RestartSupermartingaleR auto-shift trigger
                if args.auto_shift and agent.stage >= 1:
                    if not shift_cal_done:
                        bmses = [agent.eval_1step_dyn_mse(replay, batch_size=64) for _ in range(20)]
                        agent.shift_detector.calibrate(bmses)
                        shift_cal_done = True
                    else:
                        cur_mse = agent.eval_1step_dyn_mse(replay, batch_size=64)
                        if agent.shift_detector.observe(cur_mse):
                            agent.adapt_dynamics_shift(replay, steps=80, batch_size=128)
                            new_mses = [agent.eval_1step_dyn_mse(replay, batch_size=64) for _ in range(16)]
                            agent.shift_detector.mark_adapted(new_mses)

                ev = rh53.evaluate_agent(agent, eval_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl)
                elapsed = time.perf_counter() - t0
                rec = {
                    "env_step": env_step,
                    "elapsed_sec": round(elapsed, 2),
                    "env_steps_per_sec": round(env_step / max(1e-6, elapsed), 1),
                    "stage": agent.stage,
                    "eval_mean": round(ev["mean"], 2),
                    "eval_std": round(ev["std"], 2),
                    "train_ep_recent": round(float(np.mean(ep_returns[-5:])), 2) if ep_returns else 0.0,
                    "used_bits": int(agent.pool.used_bits),
                    "frozen_drift": float(agent.frozen_source_drift()),
                    "shift_triggers": int(agent.shift_detector.triggers),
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
        int4_res = rh53.evaluate_agent(i4_ag, eval_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl)

    shift_res = None
    if args.test_shift:
        sh_env = rh53.PixelDMControlEnv(domain, task, seed=args.seed + 20000, action_repeat=args.action_repeat, distractor_mode=args.distractor, friction_scale=0.25, gravity_scale=1.40, shadow_size=0)
        b_sh = rh53.evaluate_agent(agent, sh_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl)
        r_sh = Uint8ReplayBuffer(capacity=8192, frame_stack=agent.frame_stack, act_dim=env.act_dim, buffer_device="auto")
        rh53._collect_transitions(r_sh, sh_env, n_ctrl_steps=2000, seed=args.seed + 20000)
        a_info = agent.adapt_dynamics_shift(r_sh, steps=120, batch_size=128)
        a_sh = rh53.evaluate_agent(agent, sh_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl)
        shift_res = {"before_mean": round(b_sh["mean"], 2), "after_mean": round(a_sh["mean"], 2), "base_dynamics_drift": float(agent.base_dynamics_drift()), "adapt_info": a_info}

    if args.save_organ_bank:
        agent.save_organ_bank(args.save_organ_bank)

    summary = {
        "tag": tag,
        "variant": args.variant,
        "task": args.task,
        "distractor": args.distractor,
        "seed": args.seed,
        "use_duals": not args.no_duals,
        "adaptive_ripr": bool(args.adaptive_ripr),
        "endogenous_growth": bool(args.endogenous_growth),
        "auto_shift": bool(args.auto_shift),
        "env_steps": args.env_steps,
        "total_sec": round(time.perf_counter() - t0, 2),
        "firewall": fw_rep,
        "budget": agent.get_budget_stats(),
        "frozen_source_drift": float(agent.frozen_source_drift()),
        "final_eval": eval_history[-1] if eval_history else None,
        "eval_history": eval_history,
        "int4_eval": int4_res,
        "shift_eval": shift_res,
    }
    sp = out_dir / f"summary_{tag}.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE tag={tag} summary={sp}")


def parse_args():
    p = argparse.ArgumentParser(description="OCCAM-FLOW v5.4 Harness")
    p.add_argument("--variant", default="v543", choices=sorted(VARIANT_REGISTRY.keys()))
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--env-steps", type=int, default=100_000)
    p.add_argument("--seed-steps", type=int, default=2_500)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--action-repeat", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--distractor", default="Clean", choices=["Clean", "NoisyTV_SwitchMirror", "FullFrameRandomNoise"])
    p.add_argument("--b-core", type=int, default=16_000_000)
    p.add_argument("--buffer-size", type=int, default=150_000)
    p.add_argument("--utd", type=float, default=0.5)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-int4", action="store_true")
    p.add_argument("--test-shift", action="store_true")
    p.add_argument("--no-duals", action="store_true")
    p.add_argument("--adaptive-ripr", action="store_true")
    p.add_argument("--endogenous-growth", action="store_true")
    p.add_argument("--auto-shift", action="store_true")
    p.add_argument("--load-organ-bank", action="append", default=[])
    p.add_argument("--save-organ-bank", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=str(_HERE / "results"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_smoke(a) if a.smoke else run_full(a)
