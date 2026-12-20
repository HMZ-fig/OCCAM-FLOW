"""OCCAM-FLOW v5.3 Unified Multi-Track Benchmark Harness (v5.31 / v5.32 / v5.33).

Runs raw-pixel 64x64x3 RGB DeepMind Control Suite benchmarks under identical
Layer 1 FlatBitPool, Layer 2A PatchRIPrFirewall, action_repeat=2, 10-episode
deterministic evaluation, int4 freeze verification, continual transfer with
frozen OrganBank + orthogonal E_res, and online dynamics-shift D_res checks.
"""
import argparse
import ast
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from dm_control import suite  # noqa: E402

from v53_common import FrameStacker, Uint8ReplayBuffer  # noqa: E402


# =============================================================================
# 1. STRICT AST + TEXT ZERO-GT AUDIT
# =============================================================================


FORBIDDEN_SYMBOLS = frozenset(
    {"qpos", "qvel", "physics", "mujoco", "dm_control", "mjData", "mjModel", "xpos", "xmat"}
)

DECOY_PATCH_IDS_DEFAULT = frozenset(
    [r * 8 + c for r in range(3) for c in (0, 1, 2, 5, 6, 7)]
)

VARIANT_REGISTRY = {
    "v531": ("occam_v531_simnorm_tdmpc", "OccamV531Agent"),
    "v532": ("occam_v532_dreamer_rssm", "OccamV532Agent"),
    "v533": ("occam_v533_drq_jepa_hybrid", "OccamV533Agent"),
}


def audit_zero_physics_leak(module_path):
    """AST + raw-text verification that an agent module has 0 privileged leaks."""
    src = Path(module_path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    ast_hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_SYMBOLS:
            ast_hits.append(("Name", node.id, node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYMBOLS:
            ast_hits.append(("Attribute", node.attr, node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(f in alias.name for f in FORBIDDEN_SYMBOLS):
                    ast_hits.append(("Import", alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(f in node.module for f in FORBIDDEN_SYMBOLS):
                ast_hits.append(("ImportFrom", node.module, node.lineno))
    text_hits = [tok for tok in sorted(FORBIDDEN_SYMBOLS) if tok in src]
    return {
        "module": str(Path(module_path).name),
        "passed": (len(ast_hits) == 0) and (len(text_hits) == 0),
        "ast_hits": ast_hits,
        "text_hits": text_hits,
    }


# =============================================================================
# 2. FAST RAW-PIXEL DM_CONTROL ENVIRONMENT
# =============================================================================


class PixelDMControlEnv:
    """Pixel-only dm_control wrapper using persistent raw mujoco.Renderer."""

    def __init__(
        self,
        domain,
        task,
        seed=0,
        action_repeat=2,
        distractor_mode="Clean",
        friction_scale=1.0,
        gravity_scale=1.0,
        shadow_size=0,
    ):
        self.domain = str(domain)
        self.task = str(task)
        self.seed = int(seed)
        self.action_repeat = int(action_repeat)
        self.distractor_mode = str(distractor_mode)
        self.shadow_size = int(shadow_size)
        self.env = suite.load(self.domain, self.task, task_kwargs={"random": self.seed})
        self.act_dim = int(self.env.action_spec().shape[0])
        self._base_friction = self.env.physics.model.geom_friction.copy()
        self._base_gravity = self.env.physics.model.opt.gravity.copy()
        self.set_physics_shift(friction_scale=friction_scale, gravity_scale=gravity_scale)
        self.drng = np.random.default_rng(self.seed + 7919)
        self._last_action = np.zeros(self.act_dim, dtype=np.float32)
        self._raw_renderer = None
        self._raw_model = None
        self._raw_data = None
        self._init_fast_renderer()

    def _init_fast_renderer(self):
        try:
            import mujoco as _mujoco

            phys = self.env.physics
            raw_model = getattr(phys.model, "ptr", None)
            if raw_model is None:
                raw_model = getattr(phys.model, "_model", None)
            raw_data = getattr(phys.data, "ptr", None)
            if raw_data is None:
                raw_data = getattr(phys.data, "_data", None)
            if raw_model is None or raw_data is None:
                return
            if self.shadow_size >= 0:
                raw_model.vis.quality.shadowsize = int(self.shadow_size)
            if self.shadow_size == 0:
                raw_model.vis.quality.offsamples = 0
            self._raw_model = raw_model
            self._raw_data = raw_data
            self._raw_renderer = _mujoco.Renderer(raw_model, 64, 64)
        except Exception:
            self._raw_renderer = None
            self._raw_model = None
            self._raw_data = None

    def set_physics_shift(self, friction_scale=1.0, gravity_scale=1.0):
        self.env.physics.model.geom_friction[:] = self._base_friction * float(friction_scale)
        self.env.physics.model.opt.gravity[:] = self._base_gravity * float(gravity_scale)

    def _apply_overlay_u8(self, img_u8):
        if self.distractor_mode == "FullFrameRandomNoise":
            return self.drng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        if self.distractor_mode != "NoisyTV_SwitchMirror":
            return img_u8
        out = img_u8.copy()
        ntv = (self.drng.integers(0, 2, size=(6, 6, 3), dtype=np.uint8) * np.uint8(255))
        out[0:24, 0:24, :] = np.repeat(np.repeat(ntv, 4, axis=0), 4, axis=1)
        if self.drng.random() < 0.7:
            tiles = np.zeros((6, 6, 3), dtype=np.uint8)
            for r in range(6):
                for c in range(6):
                    idx = (r * 6 + c) % self.act_dim
                    v = 0.5 + 0.5 * math.tanh(float(self._last_action[idx]) * 2.5)
                    vu = np.uint8(np.clip(round(v * 255.0), 0, 255))
                    iv = np.uint8(255 - int(vu))
                    tiles[r, c, (r + c) % 3] = vu
                    tiles[r, c, (r + c + 1) % 3] = iv
                    tiles[r, c, (r + c + 2) % 3] = np.uint8(128) if ((r ^ c) & 1) else vu
            out[0:24, 40:64, :] = np.repeat(np.repeat(tiles, 4, axis=0), 4, axis=1)
        else:
            rnd = (self.drng.integers(0, 2, size=(6, 6, 3), dtype=np.uint8) * np.uint8(255))
            out[0:24, 40:64, :] = np.repeat(np.repeat(rnd, 4, axis=0), 4, axis=1)
        return out

    def _render_raw_u8(self):
        if self._raw_renderer is not None:
            self._raw_renderer.update_scene(self._raw_data, camera=0)
            raw = self._raw_renderer.render()
            return self._apply_overlay_u8(np.asarray(raw, dtype=np.uint8))
        raw = self.env.physics.render(height=64, width=64, camera_id=0)
        return self._apply_overlay_u8(np.asarray(raw, dtype=np.uint8))

    def render_rgb_hwc_f32(self):
        return self._render_raw_u8().astype(np.float32) * np.float32(1.0 / 255.0)

    def render_rgb_chw_u8(self):
        return np.ascontiguousarray(self._render_raw_u8().transpose(2, 0, 1))

    def reset(self):
        self.env.reset()
        self._last_action = np.zeros(self.act_dim, dtype=np.float32)
        return self.render_rgb_chw_u8()

    def reset_hwc_f32(self):
        self.env.reset()
        self._last_action = np.zeros(self.act_dim, dtype=np.float32)
        return self.render_rgb_hwc_f32()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._last_action = a.copy()
        r_sum = 0.0
        done = False
        for _ in range(self.action_repeat):
            ts = self.env.step(a)
            r_sum += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return self.render_rgb_chw_u8(), r_sum, done

    def step_hwc_f32(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._last_action = a.copy()
        r_sum = 0.0
        for _ in range(self.action_repeat):
            ts = self.env.step(a)
            r_sum += float(ts.reward or 0.0)
        return self.render_rgb_hwc_f32(), r_sum


def collect_firewall_calibration(env, seed=0, n_bursts=12, burst_len=22):
    """Collect alternating HOLD vs CTRL raw-pixel bursts for PatchRIPrFirewall."""
    rng = np.random.default_rng(seed + 4099)
    xs, ys, acts, modes, sws = [], [], [], [], []
    cur_f = env.reset_hwc_f32()
    for b in range(int(n_bursts)):
        is_ctrl = (b % 2) == 1
        if b > 0 and (b % 4) == 0:
            cur_f = env.reset_hwc_f32()
        for k in range(int(burst_len)):
            sw = 0
            if is_ctrl:
                a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
                sw = 1
            else:
                a = np.zeros(env.act_dim, dtype=np.float32)
            nxt_f, _ = env.step_hwc_f32(a)
            if is_ctrl or (k >= 5):
                xs.append(cur_f)
                ys.append(nxt_f)
                acts.append(a.copy())
                modes.append(1 if is_ctrl else 0)
                sws.append(sw)
            cur_f = nxt_f
    return (
        np.stack(xs),
        np.stack(ys),
        np.stack(acts),
        np.array(modes, dtype=np.int64),
        np.array(sws, dtype=np.int64),
    )


# =============================================================================
# 3. VARIANT LOADER, DEVICE SELECTION & EVALUATION
# =============================================================================


def resolve_device(device_arg):
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device_arg)


def load_variant_agent(variant, act_dim, device, b_core_bits, seed):
    mod_name, cls_name = VARIANT_REGISTRY[variant]
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    agent = cls(act_dim=act_dim, device=device, b_core_bits=b_core_bits, seed=seed)
    return agent, Path(mod.__file__)


def evaluate_agent(agent, env, n_episodes=10, max_ctrl_steps=500):
    t0 = time.perf_counter()
    stacker = FrameStacker(k=agent.frame_stack)
    rets = []
    for _ in range(int(n_episodes)):
        f0 = env.reset()
        obs = stacker.reset(f0)
        if hasattr(agent, "reset_episode"):
            agent.reset_episode()
        ep_ret = 0.0
        for _ in range(int(max_ctrl_steps)):
            a = agent.act(obs, explore=False)
            fn, r, done = env.step(a)
            ep_ret += r
            obs = stacker.append(fn)
            if done:
                break
        rets.append(float(ep_ret))
    dt = time.perf_counter() - t0
    return {
        "mean": float(np.mean(rets)),
        "std": float(np.std(rets)),
        "returns": [round(x, 2) for x in rets],
        "eval_sec": round(dt, 3),
    }


def _collect_transitions(replay, env, n_ctrl_steps, seed=0):
    rng = np.random.default_rng(seed + 1337)
    f = env.reset()
    replay.add_episode_start(f)
    for _ in range(int(n_ctrl_steps)):
        a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
        fn, r, done = env.step(a)
        replay.add(fn, a, r, done=done)
        if done:
            f = env.reset()
            replay.add_episode_start(f)


def _stage_widen_diff(agent, target_stage):
    """Measure max abs output diff across a Net2Wider transition."""
    dummy = np.random.default_rng(0).integers(0, 256, size=(agent.in_ch, 64, 64), dtype=np.uint8)
    before = np.asarray(agent.act(dummy, explore=False), dtype=np.float32)
    agent.sprout_stage(target_stage)
    after = np.asarray(agent.act(dummy, explore=False), dtype=np.float32)
    return float(np.max(np.abs(before - after)))


# =============================================================================
# 4. SMOKE VERIFICATION (6 GATES)
# =============================================================================


def run_smoke(args):
    domain, task = args.task.split("/")
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Gate (a): AST + text zero-GT audit on v53_common.py and variant module
    common_audit = audit_zero_physics_leak(_HERE / "v53_common.py")
    env_clean = PixelDMControlEnv(domain, task, seed=args.seed, action_repeat=args.action_repeat)
    agent_probe, mod_path = load_variant_agent(args.variant, env_clean.act_dim, device, args.b_core, args.seed)
    var_audit = audit_zero_physics_leak(mod_path)
    gate_a = bool(common_audit["passed"] and var_audit["passed"])

    # Gate (b): FullFrameRandomNoise F1 refusal (0 neurons / 0 bits)
    env_f1 = PixelDMControlEnv(
        domain, task, seed=args.seed + 11, action_repeat=args.action_repeat, distractor_mode="FullFrameRandomNoise"
    )
    f1_cal = collect_firewall_calibration(env_f1, seed=args.seed + 11, n_bursts=10, burst_len=18)
    f1_rep = agent_probe.calibrate_firewall(*f1_cal)
    f1_refused = (f1_rep["n_kept_total"] == 0) and (agent_probe.stage == 0) and (agent_probe.pool.used_bits == 0)

    # Gate (c): NoisyTV_SwitchMirror 100% decoy rejection on cartpole/swingup
    env_ntv = PixelDMControlEnv(
        "cartpole", "swingup", seed=args.seed + 23, action_repeat=args.action_repeat, distractor_mode="NoisyTV_SwitchMirror"
    )
    agent_ntv, _ = load_variant_agent(args.variant, env_ntv.act_dim, device, args.b_core, args.seed)
    ntv_cal = collect_firewall_calibration(env_ntv, seed=args.seed + 23, n_bursts=12, burst_len=22)
    ntv_rep = agent_ntv.calibrate_firewall(*ntv_cal)
    quar = set(agent_ntv.firewall.quarantined_patches)
    decoy_rej = len(quar & DECOY_PATCH_IDS_DEFAULT) / float(len(DECOY_PATCH_IDS_DEFAULT))
    gate_c = (decoy_rej == 1.0) and (ntv_rep["n_kept_total"] > 0)

    # Gate (d): Online loop + lossless Net2Wider Stage 1->2->3 + int4 eval
    agent, _ = load_variant_agent(args.variant, env_clean.act_dim, device, args.b_core, args.seed)
    clean_cal = collect_firewall_calibration(env_clean, seed=args.seed, n_bursts=10, burst_len=18)
    clean_rep = agent.calibrate_firewall(*clean_cal)
    replay = Uint8ReplayBuffer(capacity=4096, frame_stack=agent.frame_stack, act_dim=env_clean.act_dim)
    _collect_transitions(replay, env_clean, n_ctrl_steps=260, seed=args.seed)

    agent.sprout_stage(1)
    assert agent.stage == 1
    up1 = agent.update(replay, batch_size=32)
    diff_1_to_2 = _stage_widen_diff(agent, 2)
    up2 = agent.update(replay, batch_size=32)
    diff_2_to_3 = _stage_widen_diff(agent, 3)
    up3 = agent.update(replay, batch_size=32)

    fp32_eval = evaluate_agent(agent, env_clean, n_episodes=1, max_ctrl_steps=40)
    int4_agent = agent.make_int4_eval_copy()
    int4_eval = evaluate_agent(int4_agent, env_clean, n_episodes=1, max_ctrl_steps=40)
    budget = agent.get_budget_stats()
    gate_d = (
        (diff_1_to_2 < 1e-4)
        and (diff_2_to_3 < 1e-4)
        and (budget["overflow_events"] == 0)
        and (budget["used_bits"] > 0)
        and (budget["used_bits"] <= budget["capacity_bits"])
    )

    # Gate (e): Continual transfer save_organ_bank -> load_organ_bank (0.0 drift)
    bank_path = out_dir / f"smoke_{args.variant}_bank.pt"
    agent.save_organ_bank(bank_path)
    agent_tx, _ = load_variant_agent(args.variant, env_clean.act_dim, device, args.b_core, args.seed + 5)
    agent_tx.calibrate_firewall(*clean_cal)
    agent_tx.load_organ_bank(bank_path)
    _ = agent_tx.update(replay, batch_size=32)
    _ = agent_tx.update(replay, batch_size=32)
    frozen_drift = float(agent_tx.frozen_source_drift())
    gate_e = (frozen_drift == 0.0) and bool(agent_tx.has_frozen_source)

    # Gate (f): Dynamics-shift D_res adaptation (0.0 base drift)
    env_shift = PixelDMControlEnv(
        domain, task, seed=args.seed + 37, action_repeat=args.action_repeat, friction_scale=0.25, gravity_scale=1.40
    )
    replay_shift = Uint8ReplayBuffer(capacity=1024, frame_stack=agent.frame_stack, act_dim=env_shift.act_dim)
    _collect_transitions(replay_shift, env_shift, n_ctrl_steps=160, seed=args.seed + 37)
    shift_info = agent.adapt_dynamics_shift(replay_shift, steps=4, batch_size=32)
    base_drift = float(agent.base_dynamics_drift())
    gate_f = base_drift == 0.0

    all_pass = all([gate_a, f1_refused, gate_c, gate_d, gate_e, gate_f])
    report = {
        "variant": args.variant,
        "device": device,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "all_pass": all_pass,
        "gates": {
            "a_zero_gt_audit": {"pass": gate_a, "common": common_audit, "variant": var_audit},
            "b_f1_refusal": {"pass": f1_refused, "n_kept": f1_rep["n_kept_total"], "stage": agent_probe.stage, "bits": agent_probe.pool.used_bits},
            "c_noisytv_decoy": {"pass": gate_c, "decoy_rej": decoy_rej, "n_kept": ntv_rep["n_kept_total"]},
            "d_net2wider_int4": {
                "pass": gate_d,
                "diff_1_to_2": diff_1_to_2,
                "diff_2_to_3": diff_2_to_3,
                "fp32_mean": fp32_eval["mean"],
                "int4_mean": int4_eval["mean"],
                "budget": budget,
                "last_losses": [up1, up2, up3],
                "clean_kept": clean_rep["n_kept_total"],
            },
            "e_continual_transfer": {"pass": gate_e, "frozen_drift": frozen_drift, "budget": agent_tx.get_budget_stats()},
            "f_shift_d_res": {"pass": gate_f, "base_drift": base_drift, "shift_info": shift_info},
        },
    }
    out_file = out_dir / f"smoke_{args.variant}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"variant": args.variant, "all_pass": all_pass, "elapsed_sec": report["elapsed_sec"], "gates": {k: v["pass"] for k, v in report["gates"].items()}}))
    if not all_pass:
        raise SystemExit(1)
    print(f"SMOKE_PASS variant={args.variant} file={out_file}")


# =============================================================================
# 5. FULL ONLINE BENCHMARK RUNNER
# =============================================================================


def run_full(args):
    domain, task = args.task.split("/")
    device = resolve_device(args.device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_{args.variant}_{domain}_{task}_s{args.seed}.jsonl"

    env = PixelDMControlEnv(
        domain,
        task,
        seed=args.seed,
        action_repeat=args.action_repeat,
        distractor_mode=args.distractor,
    )
    eval_env = PixelDMControlEnv(
        domain,
        task,
        seed=args.seed + 10000,
        action_repeat=args.action_repeat,
        distractor_mode=args.distractor,
    )
    agent, mod_path = load_variant_agent(args.variant, env.act_dim, device, args.b_core, args.seed)
    z_common = audit_zero_physics_leak(_HERE / "v53_common.py")
    z_var = audit_zero_physics_leak(mod_path)
    if not (z_common["passed"] and z_var["passed"]):
        raise RuntimeError(f"Zero-GT audit failed: common={z_common} variant={z_var}")

    cal_data = collect_firewall_calibration(env, seed=args.seed, n_bursts=16, burst_len=40)
    fw_rep = agent.calibrate_firewall(*cal_data)
    if fw_rep["n_kept_total"] == 0:
        summary = {
            "variant": args.variant,
            "task": args.task,
            "distractor": args.distractor,
            "seed": args.seed,
            "status": "REFUSED_ZERO_CAUSAL",
            "firewall": fw_rep,
            "budget": agent.get_budget_stats(),
        }
        (out_dir / f"summary_{args.variant}_{domain}_{task}_s{args.seed}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary))
        return

    if args.load_organ_bank:
        agent.load_organ_bank(args.load_organ_bank)

    total_ctrl_steps = max(1, int(args.env_steps) // int(args.action_repeat))
    seed_ctrl_steps = max(100, int(args.seed_steps) // int(args.action_repeat))
    eval_every_ctrl = max(1, int(args.eval_every) // int(args.action_repeat))
    stage2_step = int(0.25 * total_ctrl_steps)
    stage3_step = int(0.55 * total_ctrl_steps)
    max_ep_ctrl = max(1, 1000 // int(args.action_repeat))

    replay = Uint8ReplayBuffer(
        capacity=args.buffer_size, frame_stack=agent.frame_stack, act_dim=env.act_dim
    )
    stacker = FrameStacker(k=agent.frame_stack)
    rng = np.random.default_rng(args.seed + 2025)

    t0 = time.perf_counter()
    f = env.reset()
    obs = stacker.reset(f)
    replay.add_episode_start(f)
    if hasattr(agent, "reset_episode"):
        agent.reset_episode()
    ep_ret = 0.0
    ep_returns = []
    eval_history = []
    utd_acc = 0.0

    with metrics_path.open("w", encoding="utf-8") as mf:
        for ctrl_step in range(1, total_ctrl_steps + 1):
            env_step = ctrl_step * args.action_repeat
            if ctrl_step == seed_ctrl_steps and agent.stage == 0:
                agent.sprout_stage(1)
            elif (not agent.has_frozen_source) and ctrl_step == stage2_step and agent.stage == 1:
                agent.sprout_stage(2)
            elif (not agent.has_frozen_source) and ctrl_step == stage3_step and agent.stage == 2:
                agent.sprout_stage(3)

            if ctrl_step <= seed_ctrl_steps:
                a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
            else:
                a = agent.act(obs, step=ctrl_step, total_steps=total_ctrl_steps, explore=True)

            fn, r, done = env.step(a)
            ep_ret += r
            replay.add(fn, a, r, done=done)
            obs = stacker.append(fn)

            last_loss = None
            if ctrl_step >= seed_ctrl_steps and agent.stage >= 1:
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
                if hasattr(agent, "reset_episode"):
                    agent.reset_episode()

            if (ctrl_step % eval_every_ctrl == 0) or (ctrl_step == total_ctrl_steps):
                ev = evaluate_agent(
                    agent, eval_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl
                )
                elapsed = time.perf_counter() - t0
                rec = {
                    "env_step": env_step,
                    "ctrl_step": ctrl_step,
                    "elapsed_sec": round(elapsed, 2),
                    "env_steps_per_sec": round(env_step / max(1e-6, elapsed), 1),
                    "stage": agent.stage,
                    "eval_mean": round(ev["mean"], 2),
                    "eval_std": round(ev["std"], 2),
                    "train_ep_recent": round(float(np.mean(ep_returns[-5:])), 2) if ep_returns else 0.0,
                    "used_bits": int(agent.pool.used_bits),
                    "frozen_drift": float(agent.frozen_source_drift()),
                    "loss": last_loss,
                }
                eval_history.append(rec)
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                print(json.dumps(rec), flush=True)

    int4_res = None
    if args.eval_int4:
        int4_agent = agent.make_int4_eval_copy()
        int4_res = evaluate_agent(
            int4_agent, eval_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl
        )

    shift_res = None
    if args.test_shift:
        shift_env = PixelDMControlEnv(
            domain,
            task,
            seed=args.seed + 20000,
            action_repeat=args.action_repeat,
            distractor_mode=args.distractor,
            friction_scale=0.25,
            gravity_scale=1.40,
        )
        before_shift = evaluate_agent(
            agent, shift_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl
        )
        replay_shift = Uint8ReplayBuffer(capacity=8192, frame_stack=agent.frame_stack, act_dim=env.act_dim)
        _collect_transitions(replay_shift, shift_env, n_ctrl_steps=2000, seed=args.seed + 20000)
        adapt_info = agent.adapt_dynamics_shift(replay_shift, steps=120, batch_size=128)
        after_shift = evaluate_agent(
            agent, shift_env, n_episodes=args.eval_episodes, max_ctrl_steps=max_ep_ctrl
        )
        shift_res = {
            "before_mean": round(before_shift["mean"], 2),
            "after_mean": round(after_shift["mean"], 2),
            "base_dynamics_drift": float(agent.base_dynamics_drift()),
            "adapt_info": adapt_info,
        }

    if args.save_organ_bank:
        agent.save_organ_bank(args.save_organ_bank)

    summary = {
        "variant": args.variant,
        "task": args.task,
        "distractor": args.distractor,
        "seed": args.seed,
        "device": device,
        "env_steps": args.env_steps,
        "action_repeat": args.action_repeat,
        "utd": args.utd,
        "total_sec": round(time.perf_counter() - t0, 2),
        "firewall": fw_rep,
        "budget": agent.get_budget_stats(),
        "frozen_source_drift": float(agent.frozen_source_drift()),
        "final_eval": eval_history[-1] if eval_history else None,
        "eval_history": eval_history,
        "int4_eval": int4_res,
        "shift_eval": shift_res,
    }
    sum_path = out_dir / f"summary_{args.variant}_{domain}_{task}_s{args.seed}.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE variant={args.variant} task={args.task} summary={sum_path}")


def parse_args():
    p = argparse.ArgumentParser(description="OCCAM-FLOW v5.3 Multi-Track Harness")
    p.add_argument("--variant", required=True, choices=sorted(VARIANT_REGISTRY.keys()))
    p.add_argument("--task", default="cartpole/swingup")
    p.add_argument("--env-steps", type=int, default=100_000)
    p.add_argument("--seed-steps", type=int, default=2_500)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--action-repeat", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--distractor", default="Clean", choices=["Clean", "NoisyTV_SwitchMirror", "FullFrameRandomNoise"])
    p.add_argument("--b-core", type=int, default=16_000_000)
    p.add_argument("--buffer-size", type=int, default=150_000)
    p.add_argument("--utd", type=float, default=1.0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-int4", action="store_true")
    p.add_argument("--test-shift", action="store_true")
    p.add_argument("--load-organ-bank", default="")
    p.add_argument("--save-organ-bank", default="")
    p.add_argument("--out-dir", default=str(_HERE / "results"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        run_smoke(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
