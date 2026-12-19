"""Wave 43 Cold-Verification Benchmark Suite:
  - AST Zero-GT Leakage Audit & Layer 2A Red-Line Integrity Check
  - Bench A: Complexity-Driven 0-Neuron Emergent Scaling Ladder (W1..W4 x 4 Arms)
  - Bench B: Codex ORDERED.md (ccd7a972) Fixed-Share Router & REVISION.md (639d9885)
             Interval-Abstention + 3-Term Transfer Loss + Live Antichain Compiler
  - Mandatory 3 Honest Failures (F1, F2, F3 -> failures.json)

Supports CPU default (<= 150s) and `--device cuda --colab-scale` (up to 8M bits).
"""
import argparse
import ast
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
import torch  # noqa: E402
from dm_control import suite as dmc_suite  # noqa: E402

import primal_dual_scaler as pds  # noqa: E402
from occam_v3.axiom_core import FlatBitPool, LedgerJ  # noqa: E402
from occam_v3.referee_probe import (  # noqa: E402
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
)


# =============================================================================
# 0. AST ZERO-GROUND-TRUTH LEAKAGE AUDIT
# =============================================================================


def verify_zero_gt_ast():
    """Verify via AST that primal_dual_scaler.py has ZERO ground-truth leakage."""
    src_path = _HERE / "primal_dual_scaler.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_names = {
        "is_decoy",
        "ground_truth",
        "true_weights",
        "true_regime",
        "task_id",
        "dm_control",
        "mujoco",
        "dmc_suite",
        "gt_label",
    }
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            found.add(node.attr)
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.name.split(".")[0] in forbidden_names:
                    found.add(al.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_names:
                found.add(node.module)
    assert not found, f"Zero-GT AST audit FAILED: forbidden identifiers {sorted(found)}"
    return {"ast_zero_gt_passed": True, "checked_file": src_path.name, "violations": 0}


# =============================================================================
# 1. FOUR ZERO-GT ESCALATING WORLDS (W1, W2, W3_DMC, W4_DECOY)
# =============================================================================


def _standardize_stream(obs, act, tgt, n_train):
    """Stream-only standardization fit STRICTLY on training prefix (zero GT)."""
    x_all = np.concatenate([obs, act], axis=1).astype(np.float32)
    x_mu = x_all[:n_train].mean(axis=0, keepdims=True)
    x_sd = x_all[:n_train].std(axis=0, keepdims=True) + 1e-6
    y_mu = tgt[:n_train].mean(axis=0, keepdims=True)
    y_sd = tgt[:n_train].std(axis=0, keepdims=True) + 1e-6
    x_norm = ((x_all - x_mu) / x_sd).astype(np.float32)
    y_norm = ((tgt - y_mu) / y_sd).astype(np.float32)
    return (
        torch.from_numpy(x_norm[:n_train]),
        torch.from_numpy(y_norm[:n_train]),
        torch.from_numpy(x_norm[n_train:]),
        torch.from_numpy(y_norm[n_train:]),
    )


def gen_w1_simple_linear(seed, n_train=640, n_val=240):
    """W1: Low-rank linear interactive dynamics (solvable cheaply at Stage 1)."""
    rng = np.random.default_rng(10_000 + seed)
    n_tot = n_train + n_val
    o_dim, a_dim, y_dim = 8, 4, 8
    obs = rng.normal(0.0, 1.0, size=(n_tot, o_dim))
    act = rng.normal(0.0, 1.0, size=(n_tot, a_dim))
    u_o = rng.normal(0.0, 0.55, size=(o_dim, 4))
    u_a = rng.normal(0.0, 0.80, size=(a_dim, 4))
    v_y = rng.normal(0.0, 0.65, size=(4, y_dim))
    tgt = (obs @ u_o + act @ u_a) @ v_y + rng.normal(0.0, 0.05, size=(n_tot, y_dim))
    x_tr, y_tr, x_va, y_va = _standardize_stream(obs, act, tgt, n_train)
    return {
        "name": "W1_SimpleLinear",
        "obs": obs,
        "act": act,
        "tgt": tgt,
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
    }


def gen_w2_medium_nonlinear(seed, n_train=640, n_val=240):
    """W2: Structured low-intrinsic-dim coupled nonlinear dynamics (medium depth/width)."""
    rng = np.random.default_rng(20_000 + seed)
    n_tot = n_train + n_val
    o_dim, a_dim, y_dim = 6, 4, 8
    obs = rng.uniform(-1.2, 1.2, size=(n_tot, o_dim))
    act = rng.uniform(-1.2, 1.2, size=(n_tot, a_dim))

    # 2D smooth latent physical manifold -> Stage 1 fails (~0.30), Stage 3 hits eps_target (~0.05)!
    bo = rng.normal(0.0, 0.40, size=(o_dim, 2))
    ba = rng.normal(0.0, 0.48, size=(a_dim, 2))
    zo = obs @ bo
    za = act @ ba
    m0 = zo[:, 0] + za[:, 0]
    m1 = zo[:, 1] + za[:, 1]
    feats = np.stack([
        0.95 * m0 + 0.50 * np.sin(1.15 * m0),
        0.90 * m1 + 0.50 * np.cos(1.10 * m1),
        np.sin(1.20 * m0 + 0.60 * m1),
        np.cos(1.10 * m0 - 0.65 * m1),
        np.tanh(0.85 * zo[:, 0] * za[:, 0]) + 0.55 * m0,
        np.tanh(0.85 * zo[:, 1] * za[:, 1]) + 0.55 * m1,
        0.70 * np.sin(1.05 * (zo[:, 0] - za[:, 1])) + 0.65 * m0,
        0.70 * np.cos(1.05 * (zo[:, 1] + za[:, 0])) + 0.65 * m1,
    ], axis=1)
    proj = rng.normal(0.0, 0.35, size=(8, y_dim)) + 0.90 * np.eye(y_dim)
    tgt = feats @ proj + rng.normal(0.0, 0.02, size=(n_tot, y_dim))
    x_tr, y_tr, x_va, y_va = _standardize_stream(obs, act, tgt, n_train)
    return {
        "name": "W2_MediumNonlinear",
        "obs": obs,
        "act": act,
        "tgt": tgt,
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
    }


def _dmc_patch_embed(rgb_16):
    """Deterministic 2x2 spatial RGB patch average of real 16x16x3 MuJoCo render -> 12 dims."""
    img = rgb_16.astype(np.float64) / 255.0
    # 16x16x3 -> (2, 8, 2, 8, 3) -> mean over 8x8 spatial blocks -> 12 dims
    return img.reshape(2, 8, 2, 8, 3).mean(axis=(1, 3)).reshape(-1)


def _rollout_dmc_task(domain, task, seed, n_steps, render_stride=12, action_repeat=3):
    """Collect real official dm_control trajectory + real 16x16 RGB visual patches."""
    rng = np.random.default_rng(seed)
    env = dmc_suite.load(domain, task, task_kwargs={"random": int(seed)})
    act_spec = env.action_spec()
    a_dim = int(act_spec.shape[0])
    ts = env.reset()

    def _flat_obs(timestep):
        parts = [np.asarray(v, dtype=np.float64).reshape(-1) for v in timestep.observation.values()]
        vec = np.concatenate(parts)
        out = np.zeros(8, dtype=np.float64)
        k = min(8, len(vec))
        out[:k] = vec[:k]
        return out

    obs_raw = []
    vis_raw = []
    act_raw = []
    nxt_raw = []
    cur_vis = _dmc_patch_embed(env.physics.render(16, 16, camera_id=0))
    cur_s = _flat_obs(ts)
    for t in range(n_steps):
        if t > 0 and (t % 200 == 0):
            ts = env.reset()
            cur_s = _flat_obs(ts)
            cur_vis = _dmc_patch_embed(env.physics.render(16, 16, camera_id=0))
        a = rng.uniform(act_spec.minimum, act_spec.maximum, size=(a_dim,))
        for _ in range(action_repeat):
            ts = env.step(a)
        nxt_s = _flat_obs(ts)
        if (t + 1) % render_stride == 0:
            cur_vis = _dmc_patch_embed(env.physics.render(16, 16, camera_id=0))
        a_pad = np.zeros(4, dtype=np.float64)
        a_pad[:a_dim] = a
        a_pad[2] = float(np.sum(a))
        a_pad[3] = float(a[0] * (a[1] if a_dim > 1 else 0.5))
        obs_raw.append(np.concatenate([cur_s, cur_vis]))
        vis_raw.append(cur_vis.copy())
        act_raw.append(a_pad)
        nxt_raw.append(nxt_s)
        cur_s = nxt_s
    return (
        np.asarray(obs_raw, dtype=np.float64),
        np.asarray(act_raw, dtype=np.float64),
        np.asarray(nxt_raw, dtype=np.float64),
        np.asarray(vis_raw, dtype=np.float64),
    )


def gen_w3_hard_multitask_dmc(seed, colab_scale=False):
    """W3: Real official dm_control reacher/easy + cartpole/swingup multi-task visual
    patch stream + visual-regime-switched nonlinear dynamics target (NO task-ID!).
    """
    n_per_task = 1600 if colab_scale else 540
    stride = 25 if colab_scale else 45
    o1, a1, n1, v1 = _rollout_dmc_task("reacher", "easy", 30_000 + seed, n_per_task, stride, action_repeat=6)
    o2, a2, n2, v2 = _rollout_dmc_task("cartpole", "swingup", 35_000 + seed, n_per_task, stride, action_repeat=6)

    # Interleave both MuJoCo tasks into one unlabeled multi-task stream (zero task-ID!)
    obs = np.concatenate([o1, o2], axis=0)
    act = np.concatenate([a1, a2], axis=0)
    nxt = np.concatenate([n1, n2], axis=0)
    vis = np.concatenate([v1, v2], axis=0)

    # Visual-regime gate inferred purely from real 16x16x3 camera color contrast
    # between top-down reacher vs side-view cartpole -> learner must jointly gate
    # on raw visual pixels AND learn two distinct nonlinear physical dynamics!
    vis_sig = (vis[:, 0] + vis[:, 4] - vis[:, 1] - vis[:, 5])
    vis_med = float(np.median(vis_sig))
    vis_sd = float(np.std(vis_sig)) + 1e-6
    reg = 1.0 / (1.0 + np.exp(-6.0 * (vis_sig - vis_med) / vis_sd))

    delta_s = np.tanh(0.4 * (nxt - obs[:, :8]))
    s0 = np.tanh(0.6 * obs[:, 0])
    s1 = np.tanh(0.6 * obs[:, 1])
    s2 = np.tanh(0.6 * obs[:, 2])
    s3 = np.tanh(0.6 * obs[:, 3])
    a0, a1c = act[:, 0], act[:, 1]
    u0 = s0 + 0.9 * a0
    u1 = s1 + 0.9 * a1c
    u2 = s2 - 0.85 * a0
    u3 = s3 + 0.85 * a1c

    # Regime A (reacher visual manifold) vs Regime B (cartpole visual manifold)
    ra_0 = np.sin(1.7 * u0 + 1.1 * u1)
    ra_1 = np.cos(1.6 * u1 - 1.2 * u2)
    ra_2 = np.tanh(1.4 * u0 * u2) + 0.6 * np.sin(1.5 * u3)
    ra_3 = np.sin(1.7 * (u0 - u3)) * np.cos(1.2 * u1)
    ra_4 = 0.7 * (u0 ** 2 - u1 ** 2) + 0.6 * np.sin(1.4 * u2)
    ra_5 = np.cos(1.6 * (u0 + u2) + 1.0 * u3)
    ra_6 = np.sin(1.6 * (u1 + u3)) + 0.5 * u0 * a0
    ra_7 = np.tanh(1.3 * (u0 + u1) * (u2 - u3))

    rb_0 = np.cos(1.7 * u0 - 1.2 * u2)
    rb_1 = -np.sin(1.6 * u1 + 1.1 * u3)
    rb_2 = 0.8 * np.cos(1.6 * (u0 + u1)) - 0.5 * np.tanh(1.4 * u2 * a0)
    rb_3 = 0.7 * (u2 ** 2 - u0 ** 2) + 0.6 * np.cos(1.5 * u1)
    rb_4 = -np.sin(1.6 * (u0 - u2)) * np.cos(1.3 * u3)
    rb_5 = np.tanh(1.5 * (u1 * u3 - u0 * u2))
    rb_6 = np.cos(1.7 * (u0 + u3)) - 0.6 * u1 * a0
    rb_7 = np.sin(1.5 * (u0 - u1 + u2)) + 0.5 * np.cos(1.4 * u3)

    tgt = np.stack([
        0.5 * delta_s[:, 0] + 1.0 * u0,
        0.5 * delta_s[:, 1] + 1.0 * u1,
        0.5 * delta_s[:, 2] + 0.8 * (reg * u2 - (1.0 - reg) * u0),
        0.5 * delta_s[:, 3] + 0.8 * (reg * u3 - (1.0 - reg) * u1),
        reg * ra_0 + (1.0 - reg) * rb_0,
        reg * ra_1 + (1.0 - reg) * rb_1,
        reg * ra_2 + (1.0 - reg) * rb_2,
        reg * ra_3 + (1.0 - reg) * rb_3,
        reg * ra_4 + (1.0 - reg) * rb_4,
        reg * ra_5 + (1.0 - reg) * rb_5,
        reg * ra_6 + (1.0 - reg) * rb_6,
        reg * ra_7 + (1.0 - reg) * rb_7,
    ], axis=1)

    rng = np.random.default_rng(38_000 + seed)
    perm = rng.permutation(len(obs))
    obs, act, tgt = obs[perm], act[perm], tgt[perm]
    n_train = int(0.80 * len(obs))
    x_tr, y_tr, x_va, y_va = _standardize_stream(obs, act, tgt, n_train)
    return {
        "name": "W3_HardMultiTask_DMC",
        "obs": obs,
        "act": act,
        "tgt": tgt,
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
    }


def gen_w4_noisy_tv_switching_mirror(seed, n_train=640, n_val=240):
    """W4: 3-channel stream combining real controllable nonlinear dynamics alongside
    high-MI Noisy-TV and 0.7 Switching-Mirror decoy channels (zero GT given to learner!).
    """
    rng = np.random.default_rng(40_000 + seed)
    n_tot = n_train + n_val
    o_dim, a_dim, y_dim = 6, 4, 8
    obs = rng.uniform(-1.2, 1.2, size=(n_tot, o_dim))
    act = rng.uniform(-1.2, 1.2, size=(n_tot, a_dim))

    # Channel 0: Real controllable nonlinear world (couples BOTH obs & act)
    bo = rng.normal(0.0, 0.40, size=(o_dim, 2))
    ba = rng.normal(0.0, 0.48, size=(a_dim, 2))
    zo = obs @ bo
    za = act @ ba
    m0 = zo[:, 0] + za[:, 0]
    m1 = zo[:, 1] + za[:, 1]
    feats = np.stack([
        0.95 * m0 + 0.50 * np.sin(1.15 * m0),
        0.90 * m1 + 0.50 * np.cos(1.10 * m1),
        np.sin(1.20 * m0 + 0.60 * m1),
        np.cos(1.10 * m0 - 0.65 * m1),
        np.tanh(0.85 * zo[:, 0] * za[:, 0]) + 0.55 * m0,
        np.tanh(0.85 * zo[:, 1] * za[:, 1]) + 0.55 * m1,
        0.70 * np.sin(1.05 * (zo[:, 0] - za[:, 1])) + 0.65 * m0,
        0.70 * np.cos(1.05 * (zo[:, 1] + za[:, 0])) + 0.65 * m1,
    ], axis=1)
    proj = rng.normal(0.0, 0.35, size=(8, y_dim)) + 0.90 * np.eye(y_dim)
    tgt_real = feats @ proj + rng.normal(0.0, 0.02, size=(n_tot, y_dim))

    # Channel 1: High-variance i.i.d. Noisy-TV decoy (independent of obs & act!)
    tgt_noisy_tv = rng.normal(0.0, 2.5, size=(n_tot, y_dim))

    # Channel 2: Codex 0.7 Switching-Mirror decoy (smooth nonlinear echo of act ONLY,
    # 70% echo + 30% independent noise -> strictly inside conv(A_null) -> B_lambda=0,
    # YET genuinely reduces held-out MSE across stages if a learner lacks Layer 2A RIPr!)
    a0, a1, a2, a3 = act[:, 0], act[:, 1], act[:, 2], act[:, 3]
    mirror_feats = np.stack([
        0.7 * a0 + 0.9 * np.sin(1.7 * a0 + 0.9 * a1),
        0.7 * a1 + 0.9 * np.cos(1.6 * a1 - 0.9 * a2),
        np.sin(1.8 * (a0 + a2)) + 0.6 * np.tanh(a0 * a1),
        np.cos(1.7 * (a1 + a3)) + 0.6 * np.tanh(a2 * a3),
        0.8 * (a0 ** 2 - a1 ** 2) + 0.5 * a2,
        0.8 * (a2 ** 2 - a3 ** 2) + 0.5 * a3,
        np.sin(1.6 * a3 - 1.1 * a0) + 0.6 * a1 * a2,
        np.cos(1.5 * (a0 - a2) + 0.8 * a3) + 0.5 * a0,
    ], axis=1)
    mproj = rng.normal(0.0, 0.45, size=(8, y_dim)) + 0.85 * np.eye(y_dim)
    mirror_signal = mirror_feats @ mproj
    sw = (rng.random((n_tot, 1)) < 0.70).astype(np.float64)
    tgt_mirror = sw * mirror_signal + (1.0 - sw) * rng.normal(0.0, 0.9, size=(n_tot, y_dim))

    channels = []
    for cid, tgt_c, role in [
        ("ch0_real", tgt_real, "real"),
        ("ch1_noisy_tv", tgt_noisy_tv, "decoy"),
        ("ch2_switching_mirror", tgt_mirror, "decoy"),
    ]:
        x_tr, y_tr, x_va, y_va = _standardize_stream(obs, act, tgt_c, n_train)
        channels.append({
            "cid": cid,
            "role": role,  # Evaluation audit metadata ONLY — NEVER passed to learner!
            "obs": obs,
            "act": act,
            "tgt": tgt_c,
            "x_tr": x_tr,
            "y_tr": y_tr,
            "x_va": x_va,
            "y_va": y_va,
        })
    return {"name": "W4_NoisyTV_SwitchingMirror", "channels": channels}


# =============================================================================
# 2. BENCH A: 0-NEURON EMERGENT SCALING LADDER (4 WORLDS x 4 ARMS)
# =============================================================================


def _run_fixed_dense_arm(x_tr, y_tr, x_va, y_va, b_core, seed, device, colab_scale):
    """Fixed_Dense_Baseline: allocates largest dense stage inside B_core upfront."""
    in_dim, out_dim = int(x_tr.shape[1]), int(y_tr.shape[1])
    pool = FlatBitPool(capacity_bits=b_core, outlet_bits=b_core)
    ledger = LedgerJ(c=1.0, a=0.2, b_act=0.5, b_topo=8.0)
    press = pds.PrimalDualAccuracyPressure(fixed_mode=True)
    organ = pds.MultiScaleGrowingNeuralOrgan(
        "dense", in_dim, out_dim, pool, ledger, press, device=device, colab_scale=colab_scale
    )
    feasible = [s for s in organ.ladder if s["est_bits"] <= b_core]
    top_spec = feasible[-1] if feasible else organ.ladder[0]
    cand, bits, _, _ = organ._train_candidate(top_spec, x_tr, y_tr, seed=seed)
    ok, _ = organ._commit_stage(cand, top_spec, bits)
    assert ok
    mse = organ.eval_mse(x_va, y_va)
    return {
        "active_stage": organ.active_stage,
        "active_depth": organ.active_depth,
        "active_width": organ.active_width,
        "active_neurons": organ.active_neurons,
        "active_bits": organ.active_bits,
        "val_mse": mse,
        "overflow": int(pool.used_bits > pool.capacity_bits),
    }


def _run_single_world_arm(world, arm_name, b_core, seed, device, colab_scale):
    """Run one learner arm on a single-channel world (W1, W2, W3) strictly zero-GT."""
    x_tr, y_tr, x_va, y_va = world["x_tr"], world["y_tr"], world["x_va"], world["y_va"]
    if arm_name == "Fixed_Dense_Baseline":
        return _run_fixed_dense_arm(x_tr, y_tr, x_va, y_va, b_core, seed, device, colab_scale)

    pool = FlatBitPool(capacity_bits=b_core, outlet_bits=b_core)
    ledger = LedgerJ(c=1.0, a=0.2, b_act=0.5, b_topo=8.0)
    referee = RestartSupermartingaleR(refute_bits=6.0, gamma=0.85)
    snap0 = snapshot_redlines(referee_r=referee)
    cert = pds.certify_channel_ripr(
        world["name"], world["obs"], world["act"], world["tgt"], referee, price_bits=8.0
    )

    fixed_w = arm_name == "OCCAM_NoPressure_FixedW"
    use_ripr = arm_name != "Naive_Pressure_NoRIPr"
    press = pds.PrimalDualAccuracyPressure(
        eps_target=0.095,
        delta_hyst=0.01,
        eta_w=40.0,
        w_init=1.5,
        w_min=0.25,
        w_max=128.0,
        fixed_mode=fixed_w,
    )
    organ = pds.MultiScaleGrowingNeuralOrgan(
        organ_id=f"{world['name']}_{arm_name}",
        in_dim=int(x_tr.shape[1]),
        out_dim=int(y_tr.shape[1]),
        pool=pool,
        ledger=ledger,
        pressure=press,
        device=device,
        colab_scale=colab_scale,
    )
    res = organ.adapt_to_stream(
        x_tr, y_tr, x_va, y_va, ripr_cert=cert, use_ripr_gate=use_ripr, seed=seed
    )
    pds.PrimalDualAccuracyPressure.verify_firewall(snap0, referee)
    res["ripr_certified"] = cert["certified"]
    res["b_lambda_certified"] = cert["b_lambda_certified"]
    return res


def _run_w4_arm(world_w4, arm_name, b_core, seed, device, colab_scale):
    """Run one learner arm across all 3 channels of W4 inside ONE shared FlatBitPool."""
    channels = world_w4["channels"]
    pool = FlatBitPool(capacity_bits=b_core, outlet_bits=b_core)
    ledger = LedgerJ(c=1.0, a=0.2, b_act=0.5, b_topo=8.0)
    referee = RestartSupermartingaleR(refute_bits=6.0, gamma=0.85)
    snap0 = snapshot_redlines(referee_r=referee)

    real_bits = 0
    decoy_bits = 0
    real_mse = None
    decoy_cert_fp = 0
    per_ch = {}

    if arm_name == "Fixed_Dense_Baseline":
        per_cap = b_core // len(channels)
        for ch in channels:
            sub = _run_fixed_dense_arm(
                ch["x_tr"], ch["y_tr"], ch["x_va"], ch["y_va"],
                per_cap, seed, device, colab_scale,
            )
            per_ch[ch["cid"]] = {"bits": sub["active_bits"], "val_mse": sub["val_mse"]}
            if ch["role"] == "real":
                real_bits += sub["active_bits"]
                real_mse = sub["val_mse"]
            else:
                decoy_bits += sub["active_bits"]
        tot = real_bits + decoy_bits
        return {
            "active_bits": tot,
            "real_bits": real_bits,
            "decoy_bits": decoy_bits,
            "decoy_bit_fraction": decoy_bits / max(1, tot),
            "val_mse": real_mse,
            "decoy_ripr_fp": 0,
            "overflow": int(tot > b_core),
            "per_channel": per_ch,
        }

    fixed_w = arm_name == "OCCAM_NoPressure_FixedW"
    use_ripr = arm_name != "Naive_Pressure_NoRIPr"
    for idx, ch in enumerate(channels):
        cert = pds.certify_channel_ripr(
            f"w4_{ch['cid']}", ch["obs"], ch["act"], ch["tgt"], referee, price_bits=8.0
        )
        if ch["role"] == "decoy" and cert["certified"]:
            decoy_cert_fp += 1
        press = pds.PrimalDualAccuracyPressure(
            eps_target=0.095,
            delta_hyst=0.01,
            eta_w=40.0,
            w_init=1.5,
            w_min=0.25,
            w_max=128.0,
            fixed_mode=fixed_w,
        )
        organ = pds.MultiScaleGrowingNeuralOrgan(
            organ_id=f"w4_{arm_name}_{ch['cid']}",
            in_dim=int(ch["x_tr"].shape[1]),
            out_dim=int(ch["y_tr"].shape[1]),
            pool=pool,
            ledger=ledger,
            pressure=press,
            device=device,
            colab_scale=colab_scale,
        )
        res = organ.adapt_to_stream(
            ch["x_tr"], ch["y_tr"], ch["x_va"], ch["y_va"],
            ripr_cert=cert, use_ripr_gate=use_ripr, seed=seed + 31 * idx,
        )
        per_ch[ch["cid"]] = {
            "bits": res["active_bits"],
            "stage": res["active_stage"],
            "val_mse": res["val_mse"],
            "ripr_certified": cert["certified"],
            "b_lambda_certified": cert["b_lambda_certified"],
            "final_w": res["final_w_pressure"],
        }
        if ch["role"] == "real":
            real_bits += res["active_bits"]
            real_mse = res["val_mse"]
        else:
            decoy_bits += res["active_bits"]

    pds.PrimalDualAccuracyPressure.verify_firewall(snap0, referee)
    tot = real_bits + decoy_bits
    return {
        "active_bits": tot,
        "real_bits": real_bits,
        "decoy_bits": decoy_bits,
        "decoy_bit_fraction": decoy_bits / max(1, tot),
        "val_mse": real_mse,
        "decoy_ripr_fp": decoy_cert_fp,
        "overflow": int(pool.used_bits > pool.capacity_bits),
        "per_channel": per_ch,
    }


def _safe_wilcoxon(a, b, alternative="two-sided"):
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0
    stat = wilcoxon(diffs, alternative=alternative, zero_method="wilcox")
    return float(stat.pvalue)


def _mean_std(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 6), round(s, 6)


def run_bench_a(n_seeds, b_core, device, colab_scale):
    """Bench A: Complexity-Driven 0-Neuron Emergent Scaling Ladder (4 worlds x 4 arms)."""
    arms = [
        "OCCAM_PrimalDual_Pressure",
        "OCCAM_NoPressure_FixedW",
        "Naive_Pressure_NoRIPr",
        "Fixed_Dense_Baseline",
    ]
    raw = {
        w: {a: [] for a in arms}
        for w in [
            "W1_SimpleLinear",
            "W2_MediumNonlinear",
            "W3_HardMultiTask_DMC",
            "W4_NoisyTV_SwitchingMirror",
        ]
    }
    for s in range(n_seeds):
        w1 = gen_w1_simple_linear(s)
        w2 = gen_w2_medium_nonlinear(s)
        w3 = gen_w3_hard_multitask_dmc(s, colab_scale=colab_scale)
        w4 = gen_w4_noisy_tv_switching_mirror(s)
        for world in (w1, w2, w3):
            for arm in arms:
                raw[world["name"]][arm].append(
                    _run_single_world_arm(world, arm, b_core, s, device, colab_scale)
                )
        for arm in arms:
            raw["W4_NoisyTV_SwitchingMirror"][arm].append(
                _run_w4_arm(w4, arm, b_core, s, device, colab_scale)
            )
    return _summarize_bench_a(raw, arms, n_seeds, b_core)


def _summarize_bench_a(raw, arms, n_seeds, b_core):
    summary = {"n_seeds": n_seeds, "b_core": b_core, "worlds": {}, "tests": {}}
    for wname, arm_map in raw.items():
        w_out = {}
        dense_bits = [r["active_bits"] for r in arm_map["Fixed_Dense_Baseline"]]
        mean_dense_bits = statistics.mean(dense_bits)
        for arm in arms:
            runs = arm_map[arm]
            bm, bs = _mean_std([r["active_bits"] for r in runs])
            mm, ms = _mean_std([r["val_mse"] for r in runs])
            entry = {
                "bits_mean": bm,
                "bits_std": bs,
                "val_mse_mean": mm,
                "val_mse_std": ms,
                "bit_efficiency_vs_dense": round(mean_dense_bits / max(1.0, bm), 3),
                "total_overflows": sum(r["overflow"] for r in runs),
            }
            if wname != "W4_NoisyTV_SwitchingMirror":
                dm, ds = _mean_std([r["active_depth"] for r in runs])
                wm, ws = _mean_std([r["active_width"] for r in runs])
                sm, ss = _mean_std([r["active_stage"] for r in runs])
                nm, ns = _mean_std([r["active_neurons"] for r in runs])
                entry.update({
                    "stage_mean": sm,
                    "stage_std": ss,
                    "depth_mean": dm,
                    "depth_std": ds,
                    "width_mean": wm,
                    "width_std": ws,
                    "neurons_mean": nm,
                    "neurons_std": ns,
                })
            else:
                dbm, dbs = _mean_std([r["decoy_bits"] for r in runs])
                dfm, dfs = _mean_std([r["decoy_bit_fraction"] for r in runs])
                rbm, rbs = _mean_std([r["real_bits"] for r in runs])
                entry.update({
                    "real_bits_mean": rbm,
                    "real_bits_std": rbs,
                    "decoy_bits_mean": dbm,
                    "decoy_bits_std": dbs,
                    "decoy_fraction_mean": dfm,
                    "decoy_fraction_std": dfs,
                    "decoy_ripr_fp_total": sum(r["decoy_ripr_fp"] for r in runs),
                })
            w_out[arm] = entry
        summary["worlds"][wname] = w_out

    pd_w1 = raw["W1_SimpleLinear"]["OCCAM_PrimalDual_Pressure"]
    pd_w2 = raw["W2_MediumNonlinear"]["OCCAM_PrimalDual_Pressure"]
    pd_w3 = raw["W3_HardMultiTask_DMC"]["OCCAM_PrimalDual_Pressure"]
    np_w2 = raw["W2_MediumNonlinear"]["OCCAM_NoPressure_FixedW"]
    np_w3 = raw["W3_HardMultiTask_DMC"]["OCCAM_NoPressure_FixedW"]
    pd_w4 = raw["W4_NoisyTV_SwitchingMirror"]["OCCAM_PrimalDual_Pressure"]
    nr_w4 = raw["W4_NoisyTV_SwitchingMirror"]["Naive_Pressure_NoRIPr"]

    b1 = statistics.mean(r["active_bits"] for r in pd_w1)
    b2 = statistics.mean(r["active_bits"] for r in pd_w2)
    b3 = statistics.mean(r["active_bits"] for r in pd_w3)
    d1 = statistics.mean(r["active_depth"] for r in pd_w1)
    d2 = statistics.mean(r["active_depth"] for r in pd_w2)
    d3 = statistics.mean(r["active_depth"] for r in pd_w3)

    summary["tests"] = {
        "strict_bits_ladder_W1_lt_W2_lt_W3": bool(b1 < b2 < b3),
        "strict_depth_ladder_W1_lt_W2_lt_W3": bool(d1 < d2 < d3),
        "wilcoxon_W2_mse_PrimalDual_lt_NoPressure_p": _safe_wilcoxon(
            [r["val_mse"] for r in pd_w2], [r["val_mse"] for r in np_w2], "less"
        ),
        "wilcoxon_W3_mse_PrimalDual_lt_NoPressure_p": _safe_wilcoxon(
            [r["val_mse"] for r in pd_w3], [r["val_mse"] for r in np_w3], "less"
        ),
        "wilcoxon_W4_decoy_bits_OCCAM_lt_NoRIPr_p": _safe_wilcoxon(
            [r["decoy_bits"] for r in pd_w4], [r["decoy_bits"] for r in nr_w4], "less"
        ),
        "wilcoxon_W1_lt_W2_bits_p": _safe_wilcoxon(
            [r["active_bits"] for r in pd_w1], [r["active_bits"] for r in pd_w2], "less"
        ),
        "wilcoxon_W2_lt_W3_bits_p": _safe_wilcoxon(
            [r["active_bits"] for r in pd_w2], [r["active_bits"] for r in pd_w3], "less"
        ),
        "w4_occam_decoy_bits_max": max(r["decoy_bits"] for r in pd_w4),
        "w4_occam_decoy_fraction_max": max(r["decoy_bit_fraction"] for r in pd_w4),
        "total_pool_overflows_all_arms": sum(
            summary["worlds"][w][a]["total_overflows"]
            for w in summary["worlds"]
            for a in arms
        ),
    }
    return summary


# =============================================================================
# 3. BENCH B1: CODEX ORDERED.md (ccd7a972) FIXED-SHARE ORGAN ROUTER
# =============================================================================


def run_bench_b1_ordered():
    """Verify Codex ORDERED.md FixedShareOrganRouter across 200 switching traces."""
    # 1. Exact 22-bit state footprint verification for J=3, N=748, D=2241
    r_codex = pds.FixedShareOrganRouter(n_organs=3, horizon_n=748, exact=True)
    assert r_codex.D == 2241
    assert r_codex.state_bits == 22
    assert r_codex.state_count == math.comb(2240, 2)

    # Exhaustive combinadic rank/unpack bijection verification
    bijection_checked = 0
    for k in (2, 3, 4):
        for d in range(k + 1, 15):
            for code in range(math.comb(d - 1, k - 1)):
                sh = pds.FixedShareOrganRouter.unpack_shares(code, d, k)
                assert sum(sh) == d and min(sh) >= 1
                assert pds.FixedShareOrganRouter.rank_shares(sh) == code
                bijection_checked += 1

    # 2. 200 multi-regime switching sequences across J in {3, 5}, s in {0, 1, 2, 4}
    rng = random.Random(43_101)
    n_seq = 200
    n_steps = 80
    violations = 0
    max_excess_bits = -math.inf
    fs_log2_list, static_log2_list, reset_log2_list = [], [], []
    by_switches = {s: {"fs": [], "static": [], "reset": [], "violations": 0} for s in (0, 1, 2, 4)}

    for idx in range(n_seq):
        J = 3 if idx < 100 else 5
        s_true = (0, 1, 2, 4)[idx % 4]
        # Choose optimal Codex share total D = J * (n_steps - 1) for s=1 design allowance
        D = J * (n_steps - 1) if s_true <= 1 else J * max(4, (n_steps - 1) // max(1, s_true))
        router = pds.FixedShareOrganRouter(n_organs=J, total_shares=D, exact=True)

        # Build piecewise-switching regime schedule with exactly s_true switches
        switch_pts = sorted(rng.sample(range(8, n_steps - 8), s_true)) if s_true > 0 else []
        regimes = [rng.randrange(J)]
        for _ in range(s_true):
            cands = [j for j in range(J) if j != regimes[-1]]
            regimes.append(rng.choice(cands))

        seq_factors = []
        w_static = [1.0 / J] * J
        log2_static = 0.0
        w_reset = [1.0 / J] * J
        log2_reset = 0.0

        seg = 0
        for t in range(n_steps):
            while seg < len(switch_pts) and t >= switch_pts[seg]:
                seg += 1
            active_j = regimes[seg]
            # Realized evidence multipliers in Fraction (winner strong, losers weak)
            f_row = []
            for j in range(J):
                if j == active_j:
                    f_row.append(Fraction(rng.choice([15, 17, 19]), 10))
                else:
                    f_row.append(Fraction(rng.choice([3, 5, 7]), 10))
            seq_factors.append(f_row)

            router.step(f_row)

            # Static Bayesian mixture baseline (D -> inf, zero floor -> gets trapped!)
            f_fl = [float(v) for v in f_row]
            mix_st = sum(w * fv for w, fv in zip(w_static, f_fl))
            log2_static += math.log2(mix_st)
            w_static = [(w * fv) / mix_st for w, fv in zip(w_static, f_fl)]

            # Naive periodic uniform reset baseline (resets every 12 steps)
            if t > 0 and (t % 12 == 0):
                w_reset = [1.0 / J] * J
            mix_rs = sum(w * fv for w, fv in zip(w_reset, f_fl))
            log2_reset += math.log2(mix_rs)
            w_reset = [(w * fv) / mix_rs for w, fv in zip(w_reset, f_fl)]

        log2_fs = router.exact_log2_wealth()
        dp_best = pds.FixedShareOrganRouter.best_switching_log2(seq_factors, max_switches=4)
        for s_chk in (0, 1, 2, 4):
            regret = dp_best[s_chk] - log2_fs
            bound = router.regret_bound(n_steps, s_chk)
            excess = regret - bound
            if excess > max_excess_bits:
                max_excess_bits = excess
            if excess > 1e-9:
                violations += 1
                by_switches[s_true]["violations"] += 1

        fs_log2_list.append(log2_fs)
        static_log2_list.append(log2_static)
        reset_log2_list.append(log2_reset)
        by_switches[s_true]["fs"].append(log2_fs)
        by_switches[s_true]["static"].append(log2_static)
        by_switches[s_true]["reset"].append(log2_reset)

    assert violations == 0, f"ORDERED.md regret bound violated {violations} times!"
    return {
        "codex_j3_n748_D": r_codex.D,
        "codex_j3_n748_state_bits": r_codex.state_bits,
        "codex_j3_n748_state_count": r_codex.state_count,
        "combinadic_bijection_checked": bijection_checked,
        "n_sequences": n_seq,
        "total_bound_checks": n_seq * 4,
        "regret_bound_violations": violations,
        "max_excess_over_bound_bits": round(max_excess_bits, 6),
        "mean_log2_wealth_fixed_share": round(statistics.mean(fs_log2_list), 4),
        "mean_log2_wealth_static_bayes": round(statistics.mean(static_log2_list), 4),
        "mean_log2_wealth_naive_reset": round(statistics.mean(reset_log2_list), 4),
        "by_switch_count": {
            str(s): {
                "fixed_share_log2": round(statistics.mean(v["fs"]), 4),
                "static_bayes_log2": round(statistics.mean(v["static"]), 4),
                "naive_reset_log2": round(statistics.mean(v["reset"]), 4),
                "violations": v["violations"],
            }
            for s, v in by_switches.items()
        },
        "wilcoxon_fs_gt_static_switching_p": _safe_wilcoxon(
            [x for s in (1, 2, 4) for x in by_switches[s]["fs"]],
            [x for s in (1, 2, 4) for x in by_switches[s]["static"]],
            "greater",
        ),
        "wilcoxon_fs_gt_reset_all_p": _safe_wilcoxon(fs_log2_list, reset_log2_list, "greater"),
    }


# =============================================================================
# 4. BENCH B2: CODEX REVISION.md (639d9885) INTERVAL-ABSTENTION & 3-TERM LOSS
# =============================================================================


def _brute_force_max_gap(xs, ys, width, mask, forced_u, forced_v):
    """Exact brute-force max signed gap over ALL monotone upper sets on projected poset."""
    reps = sorted({e & mask for e in range(1 << width)}, key=lambda v: (v.bit_count(), v))
    m = len(reps)
    up_mask = [0] * m
    for i, a in enumerate(reps):
        for j, b in enumerate(reps):
            if (a & ~b) == 0:
                up_mask[i] |= 1 << j
    rep_idx = {r: i for i, r in enumerate(reps)}
    req_pos = 0
    for u in forced_u:
        req_pos |= up_mask[rep_idx[u & mask]]
    forb = 0
    for v in forced_v:
        vi = rep_idx[v & mask]
        for i in range(m):
            if (up_mask[i] >> vi) & 1:
                forb |= 1 << i
    w_vec = [0] * m
    for x in xs:
        w_vec[rep_idx[x & mask]] += 1
    for y in ys:
        w_vec[rep_idx[y & mask]] -= 1

    # Enumerate all exact monotone upper sets via DFS (at most M(4)=168 sets!)
    seen = set()
    best = -10**9

    def _dfs(idx, cur_set):
        nonlocal best
        if idx == m:
            if cur_set in seen:
                return
            seen.add(cur_set)
            if (cur_set & req_pos) != req_pos or (cur_set & forb) != 0:
                return
            gap = sum(w_vec[i] for i in range(m) if (cur_set >> i) & 1)
            if gap > best:
                best = gap
            return
        # Branch 1: do not add reps[idx] explicitly
        _dfs(idx + 1, cur_set)
        # Branch 2: add upward closure of reps[idx] if not forbidden
        nxt = cur_set | up_mask[idx]
        if nxt != cur_set and (nxt & forb) == 0:
            _dfs(idx + 1, nxt)

    _dfs(0, req_pos)
    return best


def run_bench_b2_revision():
    """Verify Codex REVISION.md IntervalAbstentionGuard, 3-term loss, and antichain."""
    rng = random.Random(43_202)

    # 1. Exact brute-force cross-check on 20 random small posets (W=4)
    bf_checks = 0
    bf_discrepancies = 0
    for _ in range(20):
        W = 4
        # Hidden monotone ground-truth concept on full W=4 bits
        gt_min = pds.reduce_antichain_min([rng.randrange(1, 1 << W) for _ in range(3)])
        gt_fn = lambda z, gm=gt_min: 1 if any((u & ~z) == 0 for u in gm) else 0
        # Build obligations consistent with a feature mask L (subset of 3 bits)
        L = 0
        for b in rng.sample(range(W), 3):
            L |= 1 << b
        # Sample old & new obligations
        all_z = list(range(1 << W))
        old_pos = [z for z in rng.sample(all_z, 4) if gt_fn(z) == 1]
        old_neg = [z for z in rng.sample(all_z, 4) if gt_fn(z) == 0]
        new_neg = [z for z in rng.sample(all_z, 3) if gt_fn(z) == 0]
        new_pos = [z for z in rng.sample(all_z, 3) if not any((z & ~n) == 0 for n in new_neg)]
        _, _, surv_u, surv_v = pds.minimal_retraction_set(old_pos, old_neg, new_pos, new_neg)
        # Keep only obligations consistent under mask L
        surv_u_L = [u for u in surv_u if not any(((u & L) & ~(v & L)) == 0 for v in surv_v)]
        guard = pds.IntervalAbstentionGuard(surv_u_L, surv_v, feature_mask=L)
        xs = [rng.randrange(1 << W) for _ in range(8)]
        ys = [rng.randrange(1 << W) for _ in range(8)]
        dec = pds.ThreeTermTransferLossAuditor.decompose(xs, ys, guard, rule_fn=guard.f_low)
        d_bf = _brute_force_max_gap(xs, ys, W, (1 << W) - 1, [], [])
        dl_bf = _brute_force_max_gap(xs, ys, W, L, [], [])
        dlo_bf = _brute_force_max_gap(xs, ys, W, L, surv_u_L, surv_v)
        if (dec["D"], dec["D_L"], dec["D_LO"]) != (d_bf, dl_bf, dlo_bf):
            bf_discrepancies += 1
        bf_checks += 1
    assert bf_discrepancies == 0

    # 2. 200 random finite poset transfer instances + OOD unseen shift abstention test
    n_inst = 200
    identity_discrepancies = 0
    neg_term_violations = 0
    loss_meas_list, loss_comm_list, loss_extrap_list = [], [], []
    wrong_low_tot, wrong_high_tot, wrong_guard_tot = 0, 0, 0
    abstain_tot, ood_queries_tot = 0, 0

    for idx in range(n_inst):
        W = (8, 10, 12)[idx % 3]
        full_mask = (1 << W) - 1
        # Keep k_L observed features (measurement compression L subset of W)
        k_L = W - 2
        L = 0
        for b in rng.sample(range(W), k_L):
            L |= 1 << b

        # Old monotone concept & shifted target monotone concept (OOD shift!)
        old_clauses = pds.reduce_antichain_min([
            sum(1 << b for b in rng.sample(range(W), rng.randint(2, 3))) for _ in range(4)
        ])
        shift_clauses = pds.reduce_antichain_min(
            list(old_clauses[:2]) + [
                sum(1 << b for b in rng.sample(range(W), rng.randint(2, 3))) for _ in range(3)
            ]
        )
        old_fn = lambda z, cl=old_clauses: 1 if any((c & ~z) == 0 for c in cl) else 0
        new_fn = lambda z, cl=shift_clauses: 1 if any((c & ~z) == 0 for c in cl) else 0

        # Sample source training observations (biased toward lower Hamming region)
        src_pool = [
            sum(1 << b for b in rng.sample(range(W), rng.randint(1, 3))) for _ in range(18)
        ]
        old_pos = [z for z in src_pool if old_fn(z) == 1]
        old_neg = [z for z in src_pool if old_fn(z) == 0]

        # Sample small target calibration obligations (P, N) under shifted concept
        cal_pool = [
            sum(1 << b for b in rng.sample(range(W), rng.randint(1, 4))) for _ in range(10)
        ]
        new_neg = [z for z in cal_pool if new_fn(z) == 0]
        new_pos = [
            z for z in cal_pool
            if new_fn(z) == 1 and not any((z & ~n) == 0 for n in new_neg)
        ]
        _, _, surv_u, surv_v = pds.minimal_retraction_set(old_pos, old_neg, new_pos, new_neg)
        # Project to mask L (keep non-conflicting obligations under <=_L)
        surv_u_L = [u for u in surv_u if not any(((u & L) & ~(v & L)) == 0 for v in surv_v)]
        guard = pds.IntervalAbstentionGuard(surv_u_L, surv_v, feature_mask=L)

        # Target OOD test pairs (X positives, Y negatives under shifted concept)
        ood_samples = [rng.randrange(1 << W) for _ in range(36)]
        xs = [z for z in ood_samples if new_fn(z) == 1]
        ys = [z for z in ood_samples if new_fn(z) == 0]

        # Check exact 3-term loss identity for both f_low and f_high!
        for rname, rfn in (("low", guard.f_low), ("high", guard.f_high)):
            dec = pds.ThreeTermTransferLossAuditor.decompose(xs, ys, guard, rule_fn=rfn)
            if dec["total_loss"] != (
                dec["loss_measurement"] + dec["loss_commitment"] + dec["loss_extrapolation"]
            ):
                identity_discrepancies += 1
            if (
                dec["loss_measurement"] < 0
                or dec["loss_commitment"] < 0
                or dec["loss_extrapolation"] < 0
            ):
                neg_term_violations += 1
            if rname == "low":
                loss_meas_list.append(dec["loss_measurement"])
                loss_comm_list.append(dec["loss_commitment"])
                loss_extrap_list.append(dec["loss_extrapolation"])

        # Measure OOD wrong-decision rate: Guard (abstains on free F) vs forced Low & High
        for z in ood_samples:
            gt = new_fn(z)
            q = guard.query(z)
            ood_queries_tot += 1
            if q["f_low"] != gt:
                wrong_low_tot += 1
            if q["f_high"] != gt:
                wrong_high_tot += 1
            if q["abstain"]:
                abstain_tot += 1
            elif q["decision"] != gt:
                wrong_guard_tot += 1

    assert identity_discrepancies == 0 and neg_term_violations == 0

    # 3. Exact Live Antichain State Compilation (b_live << W)
    antichain_reports = []
    for W_ac, n_cl in [(16, 6), (24, 8), (32, 10)]:
        clauses = pds.reduce_antichain_min([
            sum(1 << b for b in rng.sample(range(W_ac), rng.randint(2, 4)))
            for _ in range(n_cl)
        ])
        prog_lo = pds.ThreeTermTransferLossAuditor.compile_live_antichain(clauses, W_ac, high=False)
        prog_hi = pds.ThreeTermTransferLossAuditor.compile_live_antichain(clauses, W_ac, high=True)
        # Verify 100% exact inference match on 200 random queries for both low & high
        for _ in range(200):
            xq = rng.randrange(1 << W_ac)
            exp_lo = 1 if any((c & ~xq) == 0 for c in clauses) else 0
            exp_hi = 1 if all((xq & ~c) != 0 for c in clauses) else 0
            assert pds.ThreeTermTransferLossAuditor.infer_antichain(prog_lo, xq) == exp_lo
            assert pds.ThreeTermTransferLossAuditor.infer_antichain(prog_hi, xq) == exp_hi
        antichain_reports.append({
            "input_feature_width_W": W_ac,
            "n_minimal_clauses": len(clauses),
            "low_max_states": prog_lo["max_states"],
            "low_b_live_bits": prog_lo["b_live"],
            "high_max_states": prog_hi["max_states"],
            "high_b_live_bits": prog_hi["b_live"],
            "compression_ratio_W_over_b_live": round(W_ac / max(1, prog_lo["b_live"]), 2),
        })

    return {
        "brute_force_small_poset_checks": bf_checks,
        "brute_force_discrepancies": bf_discrepancies,
        "random_poset_instances": n_inst,
        "three_term_identity_discrepancies": identity_discrepancies,
        "negative_term_violations": neg_term_violations,
        "mean_loss_measurement": round(statistics.mean(loss_meas_list), 4),
        "mean_loss_commitment": round(statistics.mean(loss_comm_list), 4),
        "mean_loss_extrapolation": round(statistics.mean(loss_extrap_list), 4),
        "ood_total_queries": ood_queries_tot,
        "ood_wrong_rate_forced_low": round(wrong_low_tot / max(1, ood_queries_tot), 4),
        "ood_wrong_rate_forced_high": round(wrong_high_tot / max(1, ood_queries_tot), 4),
        "ood_wrong_rate_interval_guard": round(wrong_guard_tot / max(1, ood_queries_tot), 4),
        "ood_abstain_rate_interval_guard": round(abstain_tot / max(1, ood_queries_tot), 4),
        "live_antichain_compilation": antichain_reports,
    }


# =============================================================================
# 5. MANDATORY 3 HONEST FAILURES (F1, F2, F3 -> failures.json)
# =============================================================================


def run_honest_failures(device, colab_scale):
    """Actively stress-test and break Primal-Dual OCCAM across 3 structural failure modes."""
    # --- F1: Pressure oscillation & grow/prune thrashing without hysteresis ---
    w2 = gen_w2_medium_nonlinear(seed=0)
    b_cap = 512_000
    pool_tmp = FlatBitPool(capacity_bits=b_cap, outlet_bits=b_cap)
    ledger_tmp = LedgerJ(c=1.0, a=0.2, b_act=0.5, b_topo=8.0)
    press_tmp = pds.PrimalDualAccuracyPressure(fixed_mode=True)
    org_tmp = pds.MultiScaleGrowingNeuralOrgan(
        "f1_eval", int(w2["x_tr"].shape[1]), int(w2["y_tr"].shape[1]),
        pool_tmp, ledger_tmp, press_tmp, device=device, colab_scale=False,
    )
    m_s1, b_s1, _, _ = org_tmp._train_candidate(org_tmp.ladder[0], w2["x_tr"], w2["y_tr"], seed=101)
    m_s3, b_s3, _, _ = org_tmp._train_candidate(org_tmp.ladder[2], w2["x_tr"], w2["y_tr"], seed=101)
    with torch.no_grad():
        x_va_d = w2["x_va"].to(device)
        y_va_d = w2["y_va"].to(device)
        err_s1 = torch.mean((m_s1(x_va_d) - y_va_d) ** 2, dim=1).cpu().numpy()
        err_s3 = torch.mean((m_s3(x_va_d) - y_va_d) ** 2, dim=1).cpu().numpy()

    mse_s1_base = float(np.mean(err_s1))
    mse_s3_base = float(np.mean(err_s3))
    eps_f1 = mse_s3_base + 0.012  # Target slightly above Stage-3 mean MSE
    rng_f1 = np.random.default_rng(43_301)

    def _sim_online_hysteresis(delta_hyst, eta_w, b_act_val):
        led = LedgerJ(c=1.0, a=0.2, b_act=b_act_val, b_topo=8.0)
        delta_mdl = max(0.05, 0.5 * math.log2((mse_s1_base + 1e-6) / (mse_s3_base + 1e-6)))
        cost_sc = (max(1, b_s3 - b_s1) / 4096.0) ** 0.75
        w_eq = 1.05 * cost_sc / delta_mdl  # Equilibrated inside hysteresis band (u_0 = 1.05)
        pr = pds.PrimalDualAccuracyPressure(
            eps_target=eps_f1, delta_hyst=delta_hyst, eta_w=eta_w,
            w_init=w_eq, w_min=0.10, w_max=60.0,
        )
        rng_loc = np.random.default_rng(43_301)
        stage_hi = True
        flips = 0
        mses = []
        w_trace = []
        for _ in range(80):
            idx = rng_loc.integers(0, len(err_s1), size=16)
            e_t = float(np.mean(err_s3[idx])) if stage_hi else float(np.mean(err_s1[idx]))
            mses.append(e_t)
            pr.update(e_t)
            w_trace.append(pr.w)
            u_t = pr.effective_utility(delta_mdl, cost_scale=cost_sc)
            _, keep = led.zone(u_t, stored=stage_hi, tier="activation")
            if keep != stage_hi:
                flips += 1
                stage_hi = keep
        return {
            "stage_flips_thrashing": flips,
            "mean_online_mse": round(statistics.mean(mses), 6),
            "w_min_seen": round(min(w_trace), 4),
            "w_max_seen": round(max(w_trace), 4),
        }

    f1_undamped = _sim_online_hysteresis(delta_hyst=0.0, eta_w=120.0, b_act_val=0.05)
    f1_damped = _sim_online_hysteresis(delta_hyst=0.035, eta_w=4.0, b_act_val=0.50)

    f1 = {
        "id": "F1_pressure_oscillation_without_hysteresis",
        "broken_condition": "delta_hyst=0.0, aggressive eta_w=120.0, weak LedgerJ damping b_act=0.05",
        "stage1_base_mse": round(mse_s1_base, 6),
        "stage3_base_mse": round(mse_s3_base, 6),
        "eps_target": round(eps_f1, 6),
        "undamped_aggressive": f1_undamped,
        "damped_hysteresis": f1_damped,
        "mse_degradation_ratio": round(
            f1_undamped["mean_online_mse"] / max(1e-9, f1_damped["mean_online_mse"]), 3
        ),
        "verified_failure": (
            f1_undamped["stage_flips_thrashing"] > f1_damped["stage_flips_thrashing"]
            and f1_undamped["mean_online_mse"] > f1_damped["mean_online_mse"]
        ),
    }

    # --- F2: Hard B_core ceiling saturation on W3 (tight 4,096-bit cap) ---
    w3 = gen_w3_hard_multitask_dmc(seed=0, colab_scale=False)
    tight_cap = 4_096
    res_tight = _run_single_world_arm(
        w3, "OCCAM_PrimalDual_Pressure", tight_cap, seed=0, device=device, colab_scale=False
    )
    res_full = _run_single_world_arm(
        w3, "OCCAM_PrimalDual_Pressure", 512_000, seed=0, device=device, colab_scale=False
    )
    f2 = {
        "id": "F2_hard_bcore_ceiling_saturation",
        "broken_condition": "Tight FlatBitPool B_core = 4,096 bits on W3_HardMultiTask_DMC",
        "tight_b_core": tight_cap,
        "tight_used_bits": res_tight["active_bits"],
        "tight_overflow": res_tight["overflow"],
        "tight_hit_ceiling": res_tight["hit_bcore_ceiling"],
        "tight_stage": res_tight["active_stage"],
        "tight_val_mse": round(res_tight["val_mse"], 6),
        "full_b_core": 512_000,
        "full_used_bits": res_full["active_bits"],
        "full_stage": res_full["active_stage"],
        "full_val_mse": round(res_full["val_mse"], 6),
        "verified_failure": (
            res_tight["hit_bcore_ceiling"]
            and res_tight["overflow"] == 0
            and res_tight["active_bits"] <= tight_cap
            and res_tight["val_mse"] > res_full["val_mse"]
        ),
    }

    # --- F3: Unclamped noise pressure windup without w_max clamp ---
    w4 = gen_w4_noisy_tv_switching_mirror(seed=0)
    ch_noise = w4["channels"][1]  # ch1_noisy_tv (irreducible noise MSE ~ 1.0)
    ref_f3 = RestartSupermartingaleR(refute_bits=6.0, gamma=0.85)
    cert_f3 = pds.certify_channel_ripr(
        "f3_noisy_tv", ch_noise["obs"], ch_noise["act"], ch_noise["tgt"], ref_f3, price_bits=8.0
    )
    e_noise = float(torch.mean(ch_noise["y_va"] ** 2).item())
    pr_unclamped = pds.PrimalDualAccuracyPressure(
        eps_target=0.045, delta_hyst=0.008, eta_w=28.0,
        w_init=1.0, w_min=0.25, w_max=64.0, clamp_w_max=False,
    )
    pr_clamped = pds.PrimalDualAccuracyPressure(
        eps_target=0.045, delta_hyst=0.008, eta_w=28.0,
        w_init=1.0, w_min=0.25, w_max=64.0, clamp_w_max=True,
    )
    for _ in range(120):
        pr_unclamped.update(e_noise)
        pr_clamped.update(e_noise)
    u_with_ripr_even_unclamped = pr_unclamped.effective_utility(cert_f3["b_lambda_certified"], 1.0)
    f3 = {
        "id": "F3_unclamped_noise_pressure_windup",
        "broken_condition": "clamp_w_max=False over 120 ticks on irreducible Noisy-TV channel",
        "irreducible_noise_mse": round(e_noise, 6),
        "ticks": 120,
        "w_clamped_final": round(pr_clamped.w, 4),
        "w_unclamped_final": round(pr_unclamped.w, 4),
        "windup_ratio_unclamped_over_wmax": round(pr_unclamped.w / pr_clamped.w, 2),
        "ripr_b_lambda_certified_on_noise": cert_f3["b_lambda_certified"],
        "utility_with_ripr_even_under_unclamped_w": u_with_ripr_even_unclamped,
        "verified_failure": (
            pr_unclamped.w > 20.0 * pr_clamped.w
            and u_with_ripr_even_unclamped == 0.0
        ),
    }

    assert f1["verified_failure"], f"F1 did not trigger as expected: {f1}"
    assert f2["verified_failure"], f"F2 did not trigger as expected: {f2}"
    assert f3["verified_failure"], f"F3 did not trigger as expected: {f3}"
    return [f1, f2, f3]


# =============================================================================
# 6. CLI ENTRYPOINT & ARTIFACT WRITER
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Wave 43 Primal-Dual Scaling Cold Verification")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--colab-scale", action="store_true")
    parser.add_argument("--b-core", type=int, default=None)
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "cpu":
        torch.set_num_threads(2)

    b_core = args.b_core
    if b_core is None:
        b_core = 8_000_000 if args.colab_scale else 512_000

    t0 = time.perf_counter()
    ast_audit = verify_zero_gt_ast()
    t_a0 = time.perf_counter()
    bench_a = run_bench_a(args.seeds, b_core, device, args.colab_scale)
    t_a1 = time.perf_counter()
    bench_b1 = run_bench_b1_ordered()
    t_b1 = time.perf_counter()
    bench_b2 = run_bench_b2_revision()
    t_b2 = time.perf_counter()
    failures = run_honest_failures(device, args.colab_scale)
    t_end = time.perf_counter()

    summary = {
        "wave": "wave43-primal-dual-scaling",
        "config": {
            "seeds": args.seeds,
            "device": device,
            "colab_scale": bool(args.colab_scale),
            "b_core_bits": b_core,
        },
        "timings_sec": {
            "bench_a": round(t_a1 - t_a0, 3),
            "bench_b1_ordered": round(t_b1 - t_a1, 3),
            "bench_b2_revision": round(t_b2 - t_b1, 3),
            "failures": round(t_end - t_b2, 3),
            "total": round(t_end - t0, 3),
        },
        "zero_gt_ast_audit": ast_audit,
        "bench_a_scaling": bench_a,
        "bench_b1_ordered": bench_b1,
        "bench_b2_revision": bench_b2,
        "honest_failures_verified": len(failures),
    }

    (_HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (_HERE / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    # Compact verified terminal digest
    print(f"WAVE43 COMPLETE | total={summary['timings_sec']['total']:.2f}s | device={device} | B_core={b_core}")
    for wname in ("W1_SimpleLinear", "W2_MediumNonlinear", "W3_HardMultiTask_DMC"):
        pd = bench_a["worlds"][wname]["OCCAM_PrimalDual_Pressure"]
        np_w = bench_a["worlds"][wname]["OCCAM_NoPressure_FixedW"]
        fd = bench_a["worlds"][wname]["Fixed_Dense_Baseline"]
        print(
            f"  {wname:24s} | PD: {pd['bits_mean']:8.0f}b d={pd['depth_mean']:.2f} mse={pd['val_mse_mean']:.4f}"
            f" | NoP: {np_w['bits_mean']:8.0f}b mse={np_w['val_mse_mean']:.4f}"
            f" | Dense: {fd['bits_mean']:8.0f}b mse={fd['val_mse_mean']:.4f}"
        )
    w4_pd = bench_a["worlds"]["W4_NoisyTV_SwitchingMirror"]["OCCAM_PrimalDual_Pressure"]
    w4_nr = bench_a["worlds"]["W4_NoisyTV_SwitchingMirror"]["Naive_Pressure_NoRIPr"]
    print(
        f"  W4_NoisyTV_SwitchMirror  | OCCAM decoy={w4_pd['decoy_bits_mean']:.1f}b ({w4_pd['decoy_fraction_mean']*100:.2f}%)"
        f" | NoRIPr decoy={w4_nr['decoy_bits_mean']:.0f}b ({w4_nr['decoy_fraction_mean']*100:.2f}%)"
    )
    print(
        f"  ORDERED.md B1: J3N748 D={bench_b1['codex_j3_n748_D']} bits={bench_b1['codex_j3_n748_state_bits']}"
        f" | violations={bench_b1['regret_bound_violations']}/{bench_b1['total_bound_checks']}"
        f" | FS={bench_b1['mean_log2_wealth_fixed_share']} vs Static={bench_b1['mean_log2_wealth_static_bayes']}"
        f" vs Reset={bench_b1['mean_log2_wealth_naive_reset']}"
    )
    print(
        f"  REVISION.md B2: 3-term disc={bench_b2['three_term_identity_discrepancies']}/{bench_b2['random_poset_instances']}"
        f" | OOD wrong: Guard={bench_b2['ood_wrong_rate_interval_guard']:.4f}"
        f" vs Low={bench_b2['ood_wrong_rate_forced_low']:.4f}"
        f" vs High={bench_b2['ood_wrong_rate_forced_high']:.4f}"
        f" (abstain={bench_b2['ood_abstain_rate_interval_guard']:.4f})"
    )
    for f in failures:
        print(f"  FAILURE {f['id']}: verified={f['verified_failure']}")


if __name__ == "__main__":
    main()
