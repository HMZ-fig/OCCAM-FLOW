"""Track T-A Falsifying Experiment: Action-Conditioned Greedy Layerwise JEPA.

Tests empirically on raw 64x64x3 dm_control cartpole/swingup pixels whether:
  Arm B (local_act_jepa): strict .detach() (sg) between every Conv stage
      (0 cross-stage .grad_fn edges) + local depth-1 action-conditioned
      predictor (k=1 & k=4) + SimNorm(8) + VICReg var hinge + cov penalty
beats:
  Arm C (local_gim_uncond): same .detach() split, NO action conditioning (k=1 only)
  Arm D (dfa_rank1): Direct Feedback Alignment broadcasting scalar TD residual
and approaches:
  Arm A (bp_e2e): full end-to-end reverse-mode BP (+ cue aux on regime iii).

Also evaluates on Arm B:
  - Programmatic 0 cross-stage .grad_fn assertion (with Arm A positive control)
  - Peak single-stage vs full-network activation bytes via saved_tensors_hooks
  - Group-64 int4 quantization R^2 drop
  - Block-8 e-prop (int8 vs fp32 eligibility traces) 1-step reward readout

Strict zero-GT: privileged cartpole state (x, x_dot, cos_theta, sin_theta,
theta_dot) is recorded solely inside the harness for linear ridge-probe R^2
evaluation and is never passed to any model. (Regime iii binary y_cue is
passed only to Arm A's explicit cue aux head per protocol.)
"""

import copy
import json
import math
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")

_HERE = Path(__file__).resolve().parent
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
for _p in (str(_HERE), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from run_v53_harness import PixelDMControlEnv  # noqa: E402
from v53_common import SimNorm, quantize_module_group_int4_  # noqa: E402
from v54_common import vicreg_var_loss  # noqa: E402


# =============================================================================
# 1. CONSTANTS & CONFIGURATION
# =============================================================================

SEED_DATA = 0
N_EPISODES = 40
EP_LEN = 100  # 40 * 100 = 4,000 total transitions
N_TRAIN_EPS = 20  # 2,000 train transitions (10 y_cue=+1, 10 y_cue=-1)
N_VAL_EPS = 10  # 1,000 val transitions (5 y_cue=+1, 5 y_cue=-1)
# Episodes 30..39 (1,000 transitions) held out unused; primary split matches 2000/1000.

TRAIN_STEPS = 400
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EMA_TAU = 0.05
Z_DIM = 64
SIMNORM_DIM = 8
LOGIT_SCALE = 2.0
VICREG_VAR_W = 2.0
VICREG_COV_W = 0.04
RIDGE_ALPHA = 1.0
SEEDS = (0, 1)
REGIMES = ("clean", "distractor", "static_cue")
ARMS = ("bp_e2e", "local_act_jepa", "local_gim_uncond", "dfa_rank1")
STATE_NAMES = ("x", "x_dot", "cos_theta", "sin_theta", "theta_dot")
POS_IDXS = (0, 2, 3)  # Directly observable from a single RGB frame
VEL_IDXS = (1, 4)  # Partially observable from a single RGB frame
OUT_JSON = _HERE / "results" / "ta_local_credit_results.json"
_INIT_LOCK = threading.Lock()


# =============================================================================
# 2. DATASET COLLECTION & THREE VISUAL REGIMES
# =============================================================================


def collect_cartpole_dataset():
    """Collect 4,000 transitions (40 eps x 100 steps) across diverse excitation."""
    env = PixelDMControlEnv("cartpole", "swingup", seed=SEED_DATA, action_repeat=2, shadow_size=0)
    rng = np.random.default_rng(SEED_DATA + 1337)
    act_dim = env.act_dim

    # Frames stored as (E, T+1, 3, 64, 64) uint8 so k=1 and k=4 never cross episodes.
    frames_clean = np.zeros((N_EPISODES, EP_LEN + 1, 3, 64, 64), dtype=np.uint8)
    actions = np.zeros((N_EPISODES, EP_LEN, act_dim), dtype=np.float32)
    rewards = np.zeros((N_EPISODES, EP_LEN), dtype=np.float32)
    # Privileged ground-truth state: harness-only for ridge-probe evaluation!
    states = np.zeros((N_EPISODES, EP_LEN, 5), dtype=np.float32)
    y_cue = np.array([1.0 if (ep % 2 == 0) else -1.0 for ep in range(N_EPISODES)], dtype=np.float32)

    for ep in range(N_EPISODES):
        obs = env.reset()
        frames_clean[ep, 0] = obs
        mode = ep % 3  # gcd(2, 3) = 1 => y_cue balanced across all 3 policies
        freq = float(rng.uniform(0.03, 0.14))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        u = 0.0
        for t in range(EP_LEN):
            if mode == 0:
                a_val = math.sin(2.0 * math.pi * freq * t + phase)
                if t >= 50:
                    a_val = -math.sin(2.0 * math.pi * (freq * 1.65) * t + 0.5 * phase)
            elif mode == 1:
                u = 0.72 * u + 0.58 * float(rng.normal())
                a_val = float(np.clip(u, -1.0, 1.0))
            else:
                if t % 12 == 0:
                    u = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.0))
                a_val = float(np.clip(u + 0.25 * float(rng.normal()), -1.0, 1.0))
            a = np.array([a_val], dtype=np.float32)

            # Harness-only ground truth before step(a)
            d = env.env.physics.data
            x = float(d.qpos[0])
            th = float(d.qpos[1])
            xd = float(d.qvel[0])
            thd = float(d.qvel[1])
            states[ep, t] = (x, xd, math.cos(th), math.sin(th), thd)
            actions[ep, t] = a

            nxt_obs, r, done = env.step(a)
            rewards[ep, t] = float(r)
            frames_clean[ep, t + 1] = nxt_obs
            if done:
                raise RuntimeError(f"Unexpected early termination at ep={ep}, t={t}")

    # Build regime (ii): Distractor (top-left 24x24 Noisy-TV + top-right 24x24 scrolling stripes)
    frames_dist = frames_clean.copy()
    drng = np.random.default_rng(SEED_DATA + 9991)
    # Precompute scrolling stripe x-coordinates (24x24)
    yy, xx = np.meshgrid(np.arange(24, dtype=np.float32), np.arange(24, dtype=np.float32), indexing="ij")
    for ep in range(N_EPISODES):
        ep_phase = float(drng.uniform(0.0, 2.0 * math.pi))
        speed = float(drng.uniform(0.45, 0.85))
        for t in range(EP_LEN + 1):
            # Top-left 24x24: 4x4 crisp binary RGB Noisy-TV
            ntv = (drng.integers(0, 2, size=(3, 6, 6), dtype=np.uint8) * np.uint8(255))
            frames_dist[ep, t, :, 0:24, 0:24] = np.repeat(np.repeat(ntv, 4, axis=1), 4, axis=2)
            # Top-right 24x24: scrolling color stripe bar (independent of actions)
            ph = ep_phase + speed * t + 0.45 * xx + 0.08 * yy
            r_ch = (0.5 + 0.5 * np.sin(ph)) * 255.0
            g_ch = (0.5 + 0.5 * np.sin(ph + 2.0 * math.pi / 3.0)) * 255.0
            b_ch = (0.5 + 0.5 * np.sin(ph + 4.0 * math.pi / 3.0)) * 255.0
            stripes = np.stack([r_ch, g_ch, b_ch], axis=0).astype(np.uint8)
            frames_dist[ep, t, :, 0:24, 40:64] = stripes

    # Build regime (iii): StaticCue (top-left 16x16 pure-sky static color patch encoding y_cue)
    # Verified cartpole sky rows 0..16 have pixel std=0.00 across trajectories (zero occlusion).
    frames_cue = frames_clean.copy()
    patch_pos = np.array([255, 40, 40], dtype=np.uint8)[:, None, None]  # Red for y_cue=+1
    patch_neg = np.array([40, 220, 255], dtype=np.uint8)[:, None, None]  # Cyan for y_cue=-1
    for ep in range(N_EPISODES):
        frames_cue[ep, :, :, 0:16, 0:16] = patch_pos if y_cue[ep] > 0 else patch_neg

    # Rewards per regime: regime (iii) flips reward sign by hidden y_cue
    rewards_cue = rewards * y_cue[:, None]

    # Verify non-occlusion in top-left 16x16 of clean frames (temporal std across all frames)
    sky_std = float(frames_clean[:, :, :, 0:16, 0:16].astype(np.float32).std(axis=(0, 1)).mean())
    state_stats = {}
    for i, nm in enumerate(STATE_NAMES):
        col = states[:, :, i]
        state_stats[nm] = {
            "min": float(col.min()),
            "max": float(col.max()),
            "std": float(col.std()),
        }

    return {
        "frames": {
            "clean": frames_clean,
            "distractor": frames_dist,
            "static_cue": frames_cue,
        },
        "rewards": {
            "clean": rewards,
            "distractor": rewards,
            "static_cue": rewards_cue,
        },
        "actions": actions,
        "states": states,
        "y_cue": y_cue,
        "act_dim": act_dim,
        "state_stats": state_stats,
        "sky_patch_std": sky_std,
    }


def _u8_to_centered_f32(t_u8):
    return t_u8.to(dtype=torch.float32) * (2.0 / 255.0) - 1.0


# =============================================================================
# 3. COMPACT 3-STAGE ARCHITECTURE & LOCAL PREDICTORS
# =============================================================================


def _ortho_init(mod):
    if isinstance(mod, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)


def make_stage(in_ch, out_ch, groups):
    s = nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
    )
    s.apply(_ortho_init)
    return s


class LocalSimNormHead(nn.Module):
    """Spatially preserving 4x4 pool -> Linear -> LayerNorm -> SimNorm(8)."""

    def __init__(self, in_ch, z_dim=Z_DIM, simnorm_dim=SIMNORM_DIM, logit_scale=LOGIT_SCALE):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(int(in_ch) * 16, int(z_dim))
        self.ln = nn.LayerNorm(int(z_dim))
        self.logit_scale = float(logit_scale)
        self.simnorm = SimNorm(int(simnorm_dim))
        self.apply(_ortho_init)

    def forward(self, h):
        f = self.pool(h).flatten(1)
        logits = self.ln(self.fc(f)) * self.logit_scale
        z = self.simnorm(logits)
        return logits, z


class ActionCondPredictor(nn.Module):
    """Depth-1 hidden-layer action-conditioned SimNorm(8) dynamics predictor."""

    def __init__(self, z_dim=Z_DIM, act_dim=1, hidden=128, simnorm_dim=SIMNORM_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(z_dim) + int(act_dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(z_dim)),
        )
        self.simnorm = SimNorm(int(simnorm_dim))
        self.apply(_ortho_init)

    def forward(self, z, a):
        return self.simnorm(self.net(torch.cat([z, a], dim=-1)) * LOGIT_SCALE)


class UncondPredictor(nn.Module):
    """Depth-1 hidden-layer state-only (no action) SimNorm(8) predictor for GIM."""

    def __init__(self, z_dim=Z_DIM, hidden=128, simnorm_dim=SIMNORM_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(z_dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(z_dim)),
        )
        self.simnorm = SimNorm(int(simnorm_dim))
        self.apply(_ortho_init)

    def forward(self, z):
        return self.simnorm(self.net(z) * LOGIT_SCALE)


class CompactEncoder3Stage(nn.Module):
    """Compact 3-stage Conv (3 -> 16 -> 32 -> 64, k=4, s=2, p=1) + SimNorm(8) head."""

    def __init__(self, z_dim=Z_DIM, simnorm_dim=SIMNORM_DIM):
        super().__init__()
        self.s1 = make_stage(3, 16, 4)
        self.s2 = make_stage(16, 32, 4)
        self.s3 = make_stage(32, 64, 8)
        self.head = LocalSimNormHead(64, z_dim=z_dim, simnorm_dim=simnorm_dim)

    def forward(self, x):
        h1 = self.s1(x)
        h2 = self.s2(h1)
        h3 = self.s3(h2)
        logits, z = self.head(h3)
        return logits, z


def simnorm_ce_loss(pred_probs, tgt_probs, simnorm_dim=SIMNORM_DIM):
    """Mean per-simplex cross-entropy on SimNorm(8) product simplex (Δ^7)^8."""
    n_groups = pred_probs.shape[-1] // simnorm_dim
    log_p = torch.log(pred_probs.clamp(min=1e-7))
    return -(tgt_probs * log_p).sum(dim=-1).mean() / float(n_groups)


def vicreg_cov_loss(logits):
    """Off-diagonal covariance penalty discouraging rank-1 logit collapse."""
    lf = logits.float()
    lc = lf - lf.mean(dim=0, keepdim=True)
    denom = max(1, lf.shape[0] - 1)
    cov = (lc.T @ lc) / float(denom)
    off = cov - torch.diag(torch.diag(cov))
    return (off * off).sum() / float(cov.shape[0])


def ema_update_(tgt_mod, src_mod, tau=EMA_TAU):
    with torch.no_grad():
        for pt, ps in zip(tgt_mod.parameters(), src_mod.parameters()):
            pt.data.mul_(1.0 - tau).add_(ps.data, alpha=tau)


# =============================================================================
# 4. AUTOGRAD GRAPH & PEAK ACTIVATION MEMORY AUDITOR
# =============================================================================


def collect_grad_fn_variables(root_tensor):
    """Traverse .grad_fn -> .next_functions and collect reachable AccumulateGrad data_ptrs."""
    reached = set()
    if root_tensor.grad_fn is None:
        return reached
    stack = [root_tensor.grad_fn]
    visited = {}  # Retain wrapper refs so CPython cannot recycle id(fn) mid-traversal.
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in visited:
            continue
        visited[id(fn)] = fn
        var = getattr(fn, "variable", None)
        if var is not None:
            reached.add(var.data_ptr())
        next_fns = getattr(fn, "next_functions", ())
        for nf, _ in next_fns:
            if nf is not None and id(nf) not in visited:
                stack.append(nf)
    return reached


def _tensor_nbytes(t):
    return int(t.numel() * t.element_size())


def run_saved_tensor_audit(batch_size=BATCH_SIZE):
    """Measure exact PyTorch saved-for-backward activation bytes AND cross-stage grad edges."""
    torch.manual_seed(1234)
    x_t = torch.randn(batch_size, 3, 64, 64)
    x_1 = torch.randn(batch_size, 3, 64, 64)
    x_4 = torch.randn(batch_size, 3, 64, 64)
    a_seq = torch.randn(batch_size, 4, 1)

    def _measure_fn(fn, param_objs):
        param_ptrs = {p.data_ptr() for p in param_objs}
        seen_slots = {}
        total_raw = 0

        def pack_hook(t):
            nonlocal total_raw
            if t.data_ptr() in param_ptrs:
                return t
            nb = _tensor_nbytes(t)
            total_raw += nb
            key = (t.untyped_storage().data_ptr(), t.storage_offset(), nb)
            if key not in seen_slots:
                seen_slots[key] = nb
            return t

        def unpack_hook(t):
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            out = fn()
        unique_bytes = sum(seen_slots.values())
        return unique_bytes, total_raw, out

    # --- Positive control: Arm A (E2E BP) ---
    enc_a = CompactEncoder3Stage()
    dyn_a = ActionCondPredictor(Z_DIM, 1)
    enc_a_ema = copy.deepcopy(enc_a)
    params_a = list(enc_a.parameters()) + list(dyn_a.parameters())
    s_ids_a = {
        1: {p.data_ptr() for p in enc_a.s1.parameters()},
        2: {p.data_ptr() for p in enc_a.s2.parameters()},
        3: {p.data_ptr() for p in list(enc_a.s3.parameters()) + list(enc_a.head.parameters())},
    }

    def _e2e_step():
        logits, z = enc_a(x_t)
        with torch.no_grad():
            _, z_tgt = enc_a_ema(torch.cat([x_1, x_4], dim=0))
            z1_tgt, z4_tgt = z_tgt[:batch_size], z_tgt[batch_size:]
        l1 = simnorm_ce_loss(dyn_a(z, a_seq[:, 0]), z1_tgt)
        zr = z
        for j in range(4):
            zr = dyn_a(zr, a_seq[:, j])
        l4 = simnorm_ce_loss(zr, z4_tgt)
        loss = l1 + l4 + VICREG_VAR_W * vicreg_var_loss(logits) + VICREG_COV_W * vicreg_cov_loss(logits)
        reached = collect_grad_fn_variables(loss)
        loss.backward()
        return reached

    e2e_unique, e2e_raw, reached_a = _measure_fn(_e2e_step, params_a)
    e2e_stages_hit = sorted([k for k, ids in s_ids_a.items() if len(reached_a & ids) > 0])

    # --- Arm B (Strict .detach() greedy layerwise local JEPA) ---
    s1, s2, s3 = make_stage(3, 16, 4), make_stage(16, 32, 4), make_stage(32, 64, 8)
    p1, p2, p3 = LocalSimNormHead(16), LocalSimNormHead(32), LocalSimNormHead(64)
    d1, d2, d3 = ActionCondPredictor(Z_DIM, 1), ActionCondPredictor(Z_DIM, 1), ActionCondPredictor(Z_DIM, 1)
    s_mods = [s1, s2, s3]
    p_mods = [p1, p2, p3]
    d_mods = [d1, d2, d3]
    s_ema = [copy.deepcopy(m) for m in s_mods]
    p_ema = [copy.deepcopy(m) for m in p_mods]
    stage_param_ids = [
        {p.data_ptr() for p in list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters())}
        for i in range(3)
    ]

    cur_in = x_t
    cur_tgt = torch.cat([x_1, x_4], dim=0)
    per_stage_unique = []
    per_stage_raw = []
    cross_stage_edges = 0
    own_stage_hits = []
    detached_input_ok = []
    stage_out_bytes = []

    for i in range(3):
        stage_params = list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters())
        detached_input_ok.append(cur_in.grad_fn is None)

        def _local_step(idx=i, u=cur_in, u_tgt=cur_tgt):
            h = s_mods[idx](u)
            logits, z = p_mods[idx](h)
            with torch.no_grad():
                ht = s_ema[idx](u_tgt)
                _, zt = p_ema[idx](ht)
                z1_t, z4_t = zt[:batch_size], zt[batch_size:]
            l1 = simnorm_ce_loss(d_mods[idx](z, a_seq[:, 0]), z1_t)
            zr = z
            for j in range(4):
                zr = d_mods[idx](zr, a_seq[:, j])
            l4 = simnorm_ce_loss(zr, z4_t)
            loss = l1 + l4 + VICREG_VAR_W * vicreg_var_loss(logits) + VICREG_COV_W * vicreg_cov_loss(logits)
            reached = collect_grad_fn_variables(loss)
            loss.backward()
            return reached, h.detach(), ht.detach(), _tensor_nbytes(h)

        u_bytes, r_bytes, (reached, next_in, next_tgt, h_bytes) = _measure_fn(_local_step, stage_params)
        per_stage_unique.append(u_bytes)
        per_stage_raw.append(r_bytes)
        stage_out_bytes.append(h_bytes)

        own_hit = len(reached & stage_param_ids[i])
        own_stage_hits.append(own_hit)
        for j in range(3):
            if j != i:
                cross_stage_edges += len(reached & stage_param_ids[j])
                for prm in list(s_mods[j].parameters()) + list(p_mods[j].parameters()) + list(d_mods[j].parameters()):
                    if prm.grad is not None:
                        cross_stage_edges += 1
        # Zero current stage grads so next stage's leak check is exact
        for prm in stage_params:
            prm.grad = None
        cur_in = next_in
        cur_tgt = next_tgt

    # Assertions required by protocol
    assert len(e2e_stages_hit) == 3, f"Positive control failed: Arm A hit stages {e2e_stages_hit}"
    assert all(h > 0 for h in own_stage_hits), f"Degenerate stage graph: own_stage_hits={own_stage_hits}"
    assert all(detached_input_ok), f"Input not detached between stages: {detached_input_ok}"
    assert cross_stage_edges == 0, f"Cross-stage gradient leak detected: {cross_stage_edges}"

    local_peak_unique = max(per_stage_unique)
    local_peak_raw = max(per_stage_raw)
    head_out_bytes = batch_size * Z_DIM * 4
    total_feat_bytes = sum(stage_out_bytes) + head_out_bytes
    max_feat_bytes = max(stage_out_bytes)

    # Also measure Conv-only activation bytes (excluding predictor/EMA/head) for architectural context
    conv_only_bytes = []
    cx = x_t
    for i in range(3):
        c_mod = make_stage(cx.shape[1], [16, 32, 64][i], [4, 4, 8][i])
        ub, _, ch = _measure_fn(lambda m=c_mod, inp=cx: (lambda h: (h.sum().backward(), h.detach())[1])(m(inp)), list(c_mod.parameters()))
        conv_only_bytes.append(ub)
        cx = ch
    c_all = CompactEncoder3Stage()
    e2e_conv_ub, _, _ = _measure_fn(lambda: c_all.s3(c_all.s2(c_all.s1(x_t))).sum().backward(), list(c_all.parameters()))

    return {
        "e2e_positive_control_stages_hit": e2e_stages_hit,
        "local_own_stage_grad_hits": own_stage_hits,
        "local_inputs_detached": detached_input_ok,
        "local_cross_stage_grad_fn_edges": int(cross_stage_edges),
        "e2e_peak_saved_unique_bytes": int(e2e_unique),
        "local_per_stage_saved_unique_bytes": [int(v) for v in per_stage_unique],
        "local_peak_saved_unique_bytes": int(local_peak_unique),
        "ratio_saved_unique_e2e_over_local_peak": float(e2e_unique / max(1, local_peak_unique)),
        "e2e_peak_saved_raw_bytes": int(e2e_raw),
        "local_per_stage_saved_raw_bytes": [int(v) for v in per_stage_raw],
        "local_peak_saved_raw_bytes": int(local_peak_raw),
        "ratio_saved_raw_e2e_over_local_peak": float(e2e_raw / max(1, local_peak_raw)),
        "stage_out_feature_bytes": [int(v) for v in stage_out_bytes],
        "total_feature_bytes_incl_head": int(total_feat_bytes),
        "ratio_feature_sum_over_max": float(total_feat_bytes / max(1, max_feat_bytes)),
        "conv_only_e2e_saved_unique_bytes": int(e2e_conv_ub),
        "conv_only_per_stage_saved_unique_bytes": [int(v) for v in conv_only_bytes],
        "ratio_conv_only_e2e_over_local_peak": float(e2e_conv_ub / max(1, max(conv_only_bytes))),
    }


# =============================================================================
# 5. RIDGE PROBE & BLOCK-8 E-PROP (INT8 TRACE) READOUT
# =============================================================================


def fit_eval_ridge(z_train, y_train, z_val, y_val, alpha=RIDGE_ALPHA):
    """Exact closed-form ridge regression (alpha=1.0) with intercept, train -> val."""
    zt = np.asarray(z_train, dtype=np.float64)
    zv = np.asarray(z_val, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)
    squeeze_out = yt.ndim == 1
    if squeeze_out:
        yt = yt[:, None]
        yv = yv[:, None]

    z_mean = zt.mean(axis=0, keepdims=True)
    y_mean = yt.mean(axis=0, keepdims=True)
    zt_c = zt - z_mean
    zv_c = zv - z_mean
    yt_c = yt - y_mean

    d = zt_c.shape[1]
    A = zt_c.T @ zt_c + float(alpha) * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, zt_c.T @ yt_c)
    pred = zv_c @ W + y_mean

    ss_res = ((yv - pred) ** 2).sum(axis=0)
    ss_tot = ((yv - yv.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2 = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)
    if squeeze_out:
        acc = float(((pred[:, 0] >= 0.0) == (yv[:, 0] >= 0.0)).mean())
        return float(r2[0]), acc
    return r2.tolist(), pred


def eval_block8_eprop_reward_readout(
    z_train_ep, a_train_ep, r_train_ep, z_val_ep, a_val_ep, r_val_ep, lam=0.7, epochs=8, lr=0.008, wd=1e-3
):
    """Block-8 e-prop online three-factor reward readout with fp32 vs int8 traces.

    SimNorm(8) latent z_dim=64 naturally factors into 8 independent 8-dim blocks
    on (Δ^7)^8. Eligibility trace e_t^(b) = lam * e_{t-1}^(b) + (1-lam) * z_t^(b)
    resets at every episode boundary and is quantized to signed int8 per block
    with one fp16 scale per block in the int8 mode.
    """
    n_blocks = Z_DIM // SIMNORM_DIM  # 8 blocks of 8 dims
    bs_dim = SIMNORM_DIM

    def _quant_trace_int8(e_vec):
        eb = e_vec.reshape(n_blocks, bs_dim)
        sc = np.maximum(np.abs(eb).max(axis=1, keepdims=True) / 127.0, 1e-8)
        q = np.clip(np.round(eb / sc), -127.0, 127.0).astype(np.int8)
        deq = (q.astype(np.float32) * sc).reshape(-1)
        return deq

    def _run_mode(use_int8):
        ep_rng = np.random.default_rng(77)
        w = np.zeros((n_blocks, bs_dim), dtype=np.float32)
        wa = np.float32(0.0)
        b0 = np.float32(0.0)
        # Shuffled-episode online three-factor NLMS update (strictly causal, zero BPTT)
        n_tr_ep = z_train_ep.shape[0]
        for _ in range(epochs):
            order = ep_rng.permutation(n_tr_ep)
            for ep in order:
                e = np.zeros(Z_DIM, dtype=np.float32)
                for t in range(z_train_ep.shape[1]):
                    z_t = z_train_ep[ep, t]
                    a_t = float(a_train_ep[ep, t, 0])
                    r_t = float(r_train_ep[ep, t])
                    e = lam * e + (1.0 - lam) * z_t
                    ef = _quant_trace_int8(e) if use_int8 else e
                    eb = ef.reshape(n_blocks, bs_dim)
                    pred = float((w * eb).sum() + wa * a_t + b0)
                    err = pred - r_t
                    denom = float((ef * ef).sum() + a_t * a_t + 1.0)
                    step = (lr / denom) * err
                    w = (1.0 - lr * wd) * w - step * eb
                    wa = np.float32((1.0 - lr * wd) * wa - step * a_t)
                    b0 = np.float32(b0 - step)

        preds = np.zeros_like(r_val_ep, dtype=np.float32)
        for ep in range(z_val_ep.shape[0]):
            e = np.zeros(Z_DIM, dtype=np.float32)
            for t in range(z_val_ep.shape[1]):
                z_t = z_val_ep[ep, t]
                a_t = float(a_val_ep[ep, t, 0])
                e = lam * e + (1.0 - lam) * z_t
                ef = _quant_trace_int8(e) if use_int8 else e
                eb = ef.reshape(n_blocks, bs_dim)
                preds[ep, t] = float((w * eb).sum() + wa * a_t + b0)

        yt = r_val_ep.reshape(-1).astype(np.float64)
        yp = preds.reshape(-1).astype(np.float64)
        mse = float(((yt - yp) ** 2).mean())
        ss_tot = float(((yt - yt.mean()) ** 2).sum())
        r2 = float(1.0 - ((yt - yp) ** 2).sum() / max(ss_tot, 1e-12)) if ss_tot > 1e-12 else 0.0
        return r2, mse

    r2_fp32, mse_fp32 = _run_mode(use_int8=False)
    r2_int8, mse_int8 = _run_mode(use_int8=True)

    # Offline ridge reference on (z_t, a_t) -> r_t
    x_tr = np.concatenate([z_train_ep.reshape(-1, Z_DIM), a_train_ep.reshape(-1, 1)], axis=-1)
    x_va = np.concatenate([z_val_ep.reshape(-1, Z_DIM), a_val_ep.reshape(-1, 1)], axis=-1)
    r2_ridge, _ = fit_eval_ridge(x_tr, r_train_ep.reshape(-1), x_va, r_val_ep.reshape(-1), alpha=RIDGE_ALPHA)

    fp32_trace_bytes = Z_DIM * 4  # 256 bytes
    int8_trace_raw_bytes = Z_DIM * 1  # 64 bytes
    int8_trace_with_scales_bytes = Z_DIM * 1 + n_blocks * 2  # 64 + 16 (fp16 scales) = 80 bytes
    return {
        "r2_fp32_trace": r2_fp32,
        "mse_fp32_trace": mse_fp32,
        "r2_int8_trace": r2_int8,
        "mse_int8_trace": mse_int8,
        "r2_drop_fp32_to_int8": float(r2_fp32 - r2_int8),
        "r2_offline_ridge_ref": float(r2_ridge),
        "trace_bytes_fp32": int(fp32_trace_bytes),
        "trace_bytes_int8_raw": int(int8_trace_raw_bytes),
        "trace_bytes_int8_with_fp16_scales": int(int8_trace_with_scales_bytes),
        "trace_compression_raw": float(fp32_trace_bytes / int8_trace_raw_bytes),
        "trace_compression_with_scales": float(fp32_trace_bytes / int8_trace_with_scales_bytes),
    }


# =============================================================================
# 6. TRAINING & EVALUATION FOR ALL 4 ARMS
# =============================================================================


def _sample_batch(frames_tr_t, actions_tr_t, rewards_tr_t, y_cue_tr_t, rng, k4=True):
    max_t = EP_LEN - 4 if k4 else EP_LEN - 1
    ep_idx = rng.integers(0, N_TRAIN_EPS, size=BATCH_SIZE)
    t_idx = rng.integers(0, max_t, size=BATCH_SIZE)
    x_t = _u8_to_centered_f32(frames_tr_t[ep_idx, t_idx])
    x_1 = _u8_to_centered_f32(frames_tr_t[ep_idx, t_idx + 1])
    x_4 = _u8_to_centered_f32(frames_tr_t[ep_idx, t_idx + 4]) if k4 else None
    a_seq = torch.stack([actions_tr_t[ep_idx, t_idx + j] for j in range(4)], dim=1) if k4 else actions_tr_t[ep_idx, t_idx].unsqueeze(1)
    r_t = rewards_tr_t[ep_idx, t_idx].unsqueeze(1)
    yc = y_cue_tr_t[ep_idx].unsqueeze(1)
    return x_t, x_1, x_4, a_seq, r_t, yc


@torch.no_grad()
def _extract_latents(forward_fn, frames_ep_u8_t):
    """Extract z for all (E, EP_LEN) frames in mini-batches."""
    E = frames_ep_u8_t.shape[0]
    flat = frames_ep_u8_t[:, :EP_LEN].reshape(E * EP_LEN, 3, 64, 64)
    outs = []
    for s in range(0, flat.shape[0], 128):
        xb = _u8_to_centered_f32(flat[s : s + 128])
        _, z = forward_fn(xb)
        outs.append(z.numpy())
    return np.concatenate(outs, axis=0).reshape(E, EP_LEN, Z_DIM)


def run_single_experiment(dataset, regime, arm, seed):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 2027 + ARMS.index(arm) * 53 + REGIMES.index(regime) * 11)
    init_seed = seed * 1009 + ARMS.index(arm) * 37 + REGIMES.index(regime) * 7

    frames_np = dataset["frames"][regime]
    rewards_np = dataset["rewards"][regime]
    actions_np = dataset["actions"]
    states_np = dataset["states"]
    y_cue_np = dataset["y_cue"]

    frames_tr_t = torch.from_numpy(frames_np[:N_TRAIN_EPS])
    frames_va_t = torch.from_numpy(frames_np[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS])
    actions_tr_t = torch.from_numpy(actions_np[:N_TRAIN_EPS])
    rewards_tr_t = torch.from_numpy(rewards_np[:N_TRAIN_EPS])
    y_cue_tr_t = torch.from_numpy(y_cue_np[:N_TRAIN_EPS])

    last_loss = 0.0
    cross_stage_grads_runtime = 0

    if arm == "bp_e2e":
        with _INIT_LOCK:
            torch.manual_seed(init_seed)
            enc = CompactEncoder3Stage()
            dyn = ActionCondPredictor(Z_DIM, dataset["act_dim"])
            enc_ema = copy.deepcopy(enc)
            params = list(enc.parameters()) + list(dyn.parameters())
            cue_head = None
            if regime == "static_cue":
                cue_head = nn.Linear(Z_DIM, 1)
                params = params + list(cue_head.parameters())
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

        for _ in range(TRAIN_STEPS):
            x_t, x_1, x_4, a_seq, _, yc = _sample_batch(frames_tr_t, actions_tr_t, rewards_tr_t, y_cue_tr_t, rng, k4=True)
            logits, z = enc(x_t)
            with torch.no_grad():
                _, z_tgt = enc_ema(torch.cat([x_1, x_4], dim=0))
                z1_tgt, z4_tgt = z_tgt[:BATCH_SIZE], z_tgt[BATCH_SIZE:]
            l1 = simnorm_ce_loss(dyn(z, a_seq[:, 0]), z1_tgt)
            zr = z
            for j in range(4):
                zr = dyn(zr, a_seq[:, j])
            l4 = simnorm_ce_loss(zr, z4_tgt)
            loss = l1 + l4 + VICREG_VAR_W * vicreg_var_loss(logits) + VICREG_COV_W * vicreg_cov_loss(logits)
            if cue_head is not None:
                # y_cue in {-1, +1} -> target {0, 1}
                cue_tgt = (yc + 1.0) * 0.5
                loss = loss + F.binary_cross_entropy_with_logits(cue_head(z), cue_tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            ema_update_(enc_ema, enc)
            last_loss = float(loss.item())

        enc.eval()
        fwd_fn = enc

    elif arm == "local_act_jepa":
        with _INIT_LOCK:
            torch.manual_seed(init_seed)
            s_mods = [make_stage(3, 16, 4), make_stage(16, 32, 4), make_stage(32, 64, 8)]
            p_mods = [LocalSimNormHead(16), LocalSimNormHead(32), LocalSimNormHead(64)]
            d_mods = [ActionCondPredictor(Z_DIM, dataset["act_dim"]) for _ in range(3)]
            s_ema = [copy.deepcopy(m) for m in s_mods]
            p_ema = [copy.deepcopy(m) for m in p_mods]
        opts = [
            torch.optim.AdamW(
                list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters()),
                lr=LR,
                weight_decay=WEIGHT_DECAY,
            )
            for i in range(3)
        ]

        for step in range(TRAIN_STEPS):
            x_t, x_1, x_4, a_seq, _, _ = _sample_batch(frames_tr_t, actions_tr_t, rewards_tr_t, y_cue_tr_t, rng, k4=True)
            u_in = x_t
            u_tgt = torch.cat([x_1, x_4], dim=0)
            step_losses = []
            for i in range(3):
                h = s_mods[i](u_in)
                logits, z = p_mods[i](h)
                with torch.no_grad():
                    ht = s_ema[i](u_tgt)
                    _, zt = p_ema[i](ht)
                    z1_t, z4_t = zt[:BATCH_SIZE], zt[BATCH_SIZE:]
                l1 = simnorm_ce_loss(d_mods[i](z, a_seq[:, 0]), z1_t)
                zr = z
                for j in range(4):
                    zr = d_mods[i](zr, a_seq[:, j])
                l4 = simnorm_ce_loss(zr, z4_t)
                loss_i = l1 + l4 + VICREG_VAR_W * vicreg_var_loss(logits) + VICREG_COV_W * vicreg_cov_loss(logits)
                if step == 0:
                    # Runtime check: input strictly detached, zero grad bleed into prior stages
                    if u_in.grad_fn is not None:
                        cross_stage_grads_runtime += 1
                next_in = h.detach()
                next_tgt = ht.detach()
                opts[i].zero_grad(set_to_none=True)
                loss_i.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters()), 5.0
                )
                opts[i].step()
                ema_update_(s_ema[i], s_mods[i])
                ema_update_(p_ema[i], p_mods[i])
                step_losses.append(float(loss_i.item()))
                u_in = next_in
                u_tgt = next_tgt
            last_loss = step_losses[-1]

        enc = CompactEncoder3Stage()
        enc.s1.load_state_dict(s_mods[0].state_dict())
        enc.s2.load_state_dict(s_mods[1].state_dict())
        enc.s3.load_state_dict(s_mods[2].state_dict())
        enc.head.load_state_dict(p_mods[2].state_dict())
        enc.eval()
        fwd_fn = enc

    elif arm == "local_gim_uncond":
        with _INIT_LOCK:
            torch.manual_seed(init_seed)
            s_mods = [make_stage(3, 16, 4), make_stage(16, 32, 4), make_stage(32, 64, 8)]
            p_mods = [LocalSimNormHead(16), LocalSimNormHead(32), LocalSimNormHead(64)]
            d_mods = [UncondPredictor(Z_DIM) for _ in range(3)]
            s_ema = [copy.deepcopy(m) for m in s_mods]
            p_ema = [copy.deepcopy(m) for m in p_mods]
        opts = [
            torch.optim.AdamW(
                list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters()),
                lr=LR,
                weight_decay=WEIGHT_DECAY,
            )
            for i in range(3)
        ]

        for step in range(TRAIN_STEPS):
            x_t, x_1, _, _, _, _ = _sample_batch(frames_tr_t, actions_tr_t, rewards_tr_t, y_cue_tr_t, rng, k4=False)
            u_in = x_t
            u_tgt = x_1
            step_losses = []
            for i in range(3):
                h = s_mods[i](u_in)
                logits, z = p_mods[i](h)
                with torch.no_grad():
                    ht = s_ema[i](u_tgt)
                    _, z1_t = p_ema[i](ht)
                l1 = simnorm_ce_loss(d_mods[i](z), z1_t)
                loss_i = l1 + VICREG_VAR_W * vicreg_var_loss(logits) + VICREG_COV_W * vicreg_cov_loss(logits)
                if step == 0 and u_in.grad_fn is not None:
                    cross_stage_grads_runtime += 1
                next_in = h.detach()
                next_tgt = ht.detach()
                opts[i].zero_grad(set_to_none=True)
                loss_i.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(s_mods[i].parameters()) + list(p_mods[i].parameters()) + list(d_mods[i].parameters()), 5.0
                )
                opts[i].step()
                ema_update_(s_ema[i], s_mods[i])
                ema_update_(p_ema[i], p_mods[i])
                step_losses.append(float(loss_i.item()))
                u_in = next_in
                u_tgt = next_tgt
            last_loss = step_losses[-1]

        enc = CompactEncoder3Stage()
        enc.s1.load_state_dict(s_mods[0].state_dict())
        enc.s2.load_state_dict(s_mods[1].state_dict())
        enc.s3.load_state_dict(s_mods[2].state_dict())
        enc.head.load_state_dict(p_mods[2].state_dict())
        enc.eval()
        fwd_fn = enc

    elif arm == "dfa_rank1":
        with _INIT_LOCK:
            torch.manual_seed(init_seed)
            s_mods = [make_stage(3, 16, 4), make_stage(16, 32, 4), make_stage(32, 64, 8)]
            head = LocalSimNormHead(64)
            v_head = nn.Linear(Z_DIM, 1)
            v_tgt_head = copy.deepcopy(v_head)
            enc_ema_s = [copy.deepcopy(m) for m in s_mods]
            enc_ema_h = copy.deepcopy(head)
            # Fixed random rank-1 feedback matrices B_i mapping scalar TD residual (B, 1) -> tensor shape
            fb_shapes = [(16, 32, 32), (32, 16, 16), (64, 8, 8)]
            B_stages = []
            for shp in fb_shapes:
                nel = int(np.prod(shp))
                B_stages.append(torch.randn(nel, 1) / math.sqrt(float(nel)))
            B_logits = torch.randn(Z_DIM, 1) / math.sqrt(float(Z_DIM))
        opts = [torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY) for m in s_mods]
        opt_h = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        opt_v = torch.optim.AdamW(v_head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        gamma = 0.95

        for step in range(TRAIN_STEPS):
            x_t, x_1, _, _, r_t, _ = _sample_batch(frames_tr_t, actions_tr_t, rewards_tr_t, y_cue_tr_t, rng, k4=False)
            # Stage-by-stage detached forward (strict 0 cross-stage BP)
            h_list = []
            u_in = x_t
            for i in range(3):
                h_i = s_mods[i](u_in)
                if step == 0 and u_in.grad_fn is not None:
                    cross_stage_grads_runtime += 1
                h_list.append(h_i)
                u_in = h_i.detach()
            logits, z = head(u_in)
            with torch.no_grad():
                ht = enc_ema_s[2](enc_ema_s[1](enc_ema_s[0](x_1)))
                _, z1_t = enc_ema_h(ht)
                td_tgt = r_t + gamma * v_tgt_head(z1_t)
            v_pred = v_head(z.detach())
            # Scalar TD residual (rank-1 broadcast signal)
            delta = (v_pred.detach() - td_tgt).clamp(-5.0, 5.0)
            v_loss = 0.5 * ((v_pred - td_tgt) ** 2).mean()

            # Exact update on value head only
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(v_head.parameters(), 5.0)
            opt_v.step()

            # Rank-1 DFA broadcast to head and each detached Conv stage
            opt_h.zero_grad(set_to_none=True)
            g_logits = (delta @ B_logits.T) / float(BATCH_SIZE)
            logits.backward(g_logits)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt_h.step()

            for i in range(3):
                opts[i].zero_grad(set_to_none=True)
                g_i = (delta @ B_stages[i].T).reshape(h_list[i].shape) / float(BATCH_SIZE)
                h_list[i].backward(g_i)
                torch.nn.utils.clip_grad_norm_(s_mods[i].parameters(), 5.0)
                opts[i].step()
                ema_update_(enc_ema_s[i], s_mods[i])
            ema_update_(enc_ema_h, head)
            ema_update_(v_tgt_head, v_head)
            last_loss = float(v_loss.item())

        enc = CompactEncoder3Stage()
        enc.s1.load_state_dict(s_mods[0].state_dict())
        enc.s2.load_state_dict(s_mods[1].state_dict())
        enc.s3.load_state_dict(s_mods[2].state_dict())
        enc.head.load_state_dict(head.state_dict())
        enc.eval()
        fwd_fn = enc
    else:
        raise ValueError(f"Unknown arm: {arm}")

    # Evaluate frozen latent z via linear ridge probe (alpha=1.0, train -> val)
    z_tr_ep = _extract_latents(fwd_fn, frames_tr_t)
    z_va_ep = _extract_latents(fwd_fn, frames_va_t)
    z_tr = z_tr_ep.reshape(-1, Z_DIM)
    z_va = z_va_ep.reshape(-1, Z_DIM)
    s_tr = states_np[:N_TRAIN_EPS].reshape(-1, 5)
    s_va = states_np[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS].reshape(-1, 5)

    r2_per_dim, _ = fit_eval_ridge(z_tr, s_tr, z_va, s_va, alpha=RIDGE_ALPHA)
    r2_mean_all5 = float(np.mean(r2_per_dim))
    r2_mean_pos3 = float(np.mean([r2_per_dim[i] for i in POS_IDXS]))
    r2_mean_vel2 = float(np.mean([r2_per_dim[i] for i in VEL_IDXS]))
    z_std = float(z_va.std(axis=0).mean())

    out = {
        "regime": regime,
        "arm": arm,
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "last_loss": last_loss,
        "z_std": z_std,
        "cross_stage_grads_runtime": int(cross_stage_grads_runtime),
        "r2_per_dim": {STATE_NAMES[i]: float(r2_per_dim[i]) for i in range(5)},
        "r2_mean_all5": r2_mean_all5,
        "r2_mean_pos3": r2_mean_pos3,
        "r2_mean_vel2": r2_mean_vel2,
    }

    if regime == "static_cue":
        yc_tr = np.repeat(y_cue_np[:N_TRAIN_EPS], EP_LEN)
        yc_va = np.repeat(y_cue_np[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS], EP_LEN)
        cue_r2, cue_acc = fit_eval_ridge(z_tr, yc_tr, z_va, yc_va, alpha=RIDGE_ALPHA)
        out["cue_r2"] = float(cue_r2)
        out["cue_acc"] = float(cue_acc)

    # Arm B extra audits: int4 group-64 quantization drop + Block-8 e-prop (int8 trace) readout
    if arm == "local_act_jepa":
        enc_q4 = copy.deepcopy(enc)
        q4_bits, q4_weights, q4_scales = quantize_module_group_int4_(enc_q4, group_size=64)
        enc_q4.eval()
        zq_tr = _extract_latents(enc_q4, frames_tr_t).reshape(-1, Z_DIM)
        zq_va = _extract_latents(enc_q4, frames_va_t).reshape(-1, Z_DIM)
        r2_q4_per_dim, _ = fit_eval_ridge(zq_tr, s_tr, zq_va, s_va, alpha=RIDGE_ALPHA)
        r2_q4_all5 = float(np.mean(r2_q4_per_dim))
        r2_q4_pos3 = float(np.mean([r2_q4_per_dim[i] for i in POS_IDXS]))
        q4_info = {
            "r2_int4_all5": r2_q4_all5,
            "r2_int4_pos3": r2_q4_pos3,
            "r2_drop_all5": float(r2_mean_all5 - r2_q4_all5),
            "r2_drop_pos3": float(r2_mean_pos3 - r2_q4_pos3),
            "packed_bits": int(q4_bits),
            "num_weights": int(q4_weights),
            "num_scales": int(q4_scales),
        }
        if regime == "static_cue":
            cue_r2_q4, cue_acc_q4 = fit_eval_ridge(zq_tr, yc_tr, zq_va, yc_va, alpha=RIDGE_ALPHA)
            q4_info["cue_r2_int4"] = float(cue_r2_q4)
            q4_info["cue_r2_drop"] = float(out["cue_r2"] - cue_r2_q4)
            q4_info["cue_acc_int4"] = float(cue_acc_q4)
        out["int4_group64"] = q4_info

        out["block8_eprop_reward"] = eval_block8_eprop_reward_readout(
            z_tr_ep,
            actions_np[:N_TRAIN_EPS],
            rewards_np[:N_TRAIN_EPS],
            z_va_ep,
            actions_np[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS],
            rewards_np[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS],
        )

    return out


# =============================================================================
# 7. AGGREGATION, REPORTING & MAIN
# =============================================================================


def aggregate_runs(runs):
    summary = {}
    for reg in REGIMES:
        summary[reg] = {}
        for arm in ARMS:
            sub = [r for r in runs if r["regime"] == reg and r["arm"] == arm]
            entry = {
                "r2_mean_all5": float(np.mean([r["r2_mean_all5"] for r in sub])),
                "r2_std_all5": float(np.std([r["r2_mean_all5"] for r in sub])),
                "r2_mean_pos3": float(np.mean([r["r2_mean_pos3"] for r in sub])),
                "r2_mean_vel2": float(np.mean([r["r2_mean_vel2"] for r in sub])),
                "z_std": float(np.mean([r["z_std"] for r in sub])),
                "wall_sec_mean": float(np.mean([r["wall_sec"] for r in sub])),
                "cross_stage_grads_runtime": int(sum(r["cross_stage_grads_runtime"] for r in sub)),
                "r2_per_dim": {
                    nm: float(np.mean([r["r2_per_dim"][nm] for r in sub])) for nm in STATE_NAMES
                },
            }
            if reg == "static_cue":
                entry["cue_r2"] = float(np.mean([r["cue_r2"] for r in sub]))
                entry["cue_acc"] = float(np.mean([r["cue_acc"] for r in sub]))
            if arm == "local_act_jepa":
                entry["int4_group64"] = {
                    k: float(np.mean([r["int4_group64"][k] for r in sub]))
                    for k in sub[0]["int4_group64"]
                }
                entry["block8_eprop_reward"] = {
                    k: float(np.mean([r["block8_eprop_reward"][k] for r in sub]))
                    for k in sub[0]["block8_eprop_reward"]
                }
            summary[reg][arm] = entry
    return summary


def run_null_controls(dataset):
    """Evaluate frozen random-init encoder (2 seeds) and raw 4x4/16x16 pixel ridge baselines."""
    controls = {}
    s_tr = dataset["states"][:N_TRAIN_EPS].reshape(-1, 5)
    s_va = dataset["states"][N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS].reshape(-1, 5)
    yc_tr = np.repeat(dataset["y_cue"][:N_TRAIN_EPS], EP_LEN)
    yc_va = np.repeat(dataset["y_cue"][N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS], EP_LEN)

    for reg in REGIMES:
        fr = torch.from_numpy(dataset["frames"][reg])
        rnd_all5, rnd_pos3, rnd_vel2, rnd_zstd, rnd_cue = [], [], [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed * 1009 + 999)
            enc = CompactEncoder3Stage().eval()
            z_tr = _extract_latents(enc, fr[:N_TRAIN_EPS]).reshape(-1, Z_DIM)
            z_va = _extract_latents(enc, fr[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS]).reshape(-1, Z_DIM)
            r2_d, _ = fit_eval_ridge(z_tr, s_tr, z_va, s_va, alpha=RIDGE_ALPHA)
            rnd_all5.append(float(np.mean(r2_d)))
            rnd_pos3.append(float(np.mean([r2_d[i] for i in POS_IDXS])))
            rnd_vel2.append(float(np.mean([r2_d[i] for i in VEL_IDXS])))
            rnd_zstd.append(float(z_va.std(axis=0).mean()))
            if reg == "static_cue":
                cr2, _ = fit_eval_ridge(z_tr, yc_tr, z_va, yc_va, alpha=RIDGE_ALPHA)
                rnd_cue.append(float(cr2))

        entry = {
            "random_init": {
                "r2_mean_all5": float(np.mean(rnd_all5)),
                "r2_mean_pos3": float(np.mean(rnd_pos3)),
                "r2_mean_vel2": float(np.mean(rnd_vel2)),
                "z_std": float(np.mean(rnd_zstd)),
            }
        }
        if reg == "static_cue":
            entry["random_init"]["cue_r2"] = float(np.mean(rnd_cue))

        for g, alpha in ((4, 1.0), (16, 10.0)):
            p_tr = F.adaptive_avg_pool2d(
                _u8_to_centered_f32(fr[:N_TRAIN_EPS, :EP_LEN].reshape(-1, 3, 64, 64)), (g, g)
            ).reshape(N_TRAIN_EPS * EP_LEN, -1).numpy()
            p_va = F.adaptive_avg_pool2d(
                _u8_to_centered_f32(fr[N_TRAIN_EPS : N_TRAIN_EPS + N_VAL_EPS, :EP_LEN].reshape(-1, 3, 64, 64)), (g, g)
            ).reshape(N_VAL_EPS * EP_LEN, -1).numpy()
            r2_p, _ = fit_eval_ridge(p_tr, s_tr, p_va, s_va, alpha=alpha)
            pe = {
                "r2_mean_all5": float(np.mean(r2_p)),
                "r2_mean_pos3": float(np.mean([r2_p[i] for i in POS_IDXS])),
                "alpha": float(alpha),
            }
            if reg == "static_cue":
                pe["cue_r2"] = float(fit_eval_ridge(p_tr, yc_tr, p_va, yc_va, alpha=alpha)[0])
            entry[f"raw_px_{g}x{g}"] = pe
        controls[reg] = entry
    return controls


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(2)

    print("[T-A] Collecting 4,000 raw-pixel cartpole/swingup transitions (40 eps x 100 steps)...")
    t_data = time.perf_counter()
    dataset = collect_cartpole_dataset()
    data_sec = time.perf_counter() - t_data
    print(f"[T-A] Collected in {data_sec:.2f}s | sky_patch_std={dataset['sky_patch_std']:.4f}")
    for nm, st in dataset["state_stats"].items():
        print(f"      {nm:9s}: min={st['min']:7.3f} max={st['max']:7.3f} std={st['std']:6.3f}")

    print("[T-A] Running saved_tensors_hooks memory & cross-stage .grad_fn audit...")
    mem_audit = run_saved_tensor_audit(batch_size=BATCH_SIZE)
    print(
        f"      cross_stage_edges={mem_audit['local_cross_stage_grad_fn_edges']} "
        f"| e2e_pos_ctrl={mem_audit['e2e_positive_control_stages_hit']} "
        f"| e2e_saved={mem_audit['e2e_peak_saved_unique_bytes']/1e6:.2f}MB "
        f"| local_peak_saved={mem_audit['local_peak_saved_unique_bytes']/1e6:.2f}MB "
        f"| ratio={mem_audit['ratio_saved_unique_e2e_over_local_peak']:.2f}x"
    )
    print(
        f"      per_stage_saved_MB={[round(v/1e6, 2) for v in mem_audit['local_per_stage_saved_unique_bytes']]} "
        f"| conv_only_ratio={mem_audit['ratio_conv_only_e2e_over_local_peak']:.2f}x "
        f"| feat_sum/max={mem_audit['ratio_feature_sum_over_max']:.2f}x"
    )

    print("[T-A] Running null controls (random-init 2 seeds + raw 4x4/16x16 pixels)...")
    null_controls = run_null_controls(dataset)

    jobs = [(reg, arm, seed) for reg in REGIMES for arm in ARMS for seed in SEEDS]
    print(f"[T-A] Running {len(jobs)} jobs (3 regimes x 4 arms x 2 seeds, {TRAIN_STEPS} steps, bs={BATCH_SIZE})...")
    t_train = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        runs = list(ex.map(lambda j: run_single_experiment(dataset, *j), jobs))
    train_sec = time.perf_counter() - t_train
    total_sec = time.perf_counter() - t_start

    summary = aggregate_runs(runs)

    # Compute explicit checks against prompt criteria (no fabricated external thresholds)
    checks = {
        "zero_cross_stage_grad_edges": mem_audit["local_cross_stage_grad_fn_edges"] == 0
        and all(r["cross_stage_grads_runtime"] == 0 for r in runs if r["arm"] in ("local_act_jepa", "local_gim_uncond", "dfa_rank1")),
        "peak_act_ratio_ge_2x_saved_unique": mem_audit["ratio_saved_unique_e2e_over_local_peak"] >= 2.0,
        "peak_act_ratio_value": mem_audit["ratio_saved_unique_e2e_over_local_peak"],
        "beats_gim_clean_all5": summary["clean"]["local_act_jepa"]["r2_mean_all5"] > summary["clean"]["local_gim_uncond"]["r2_mean_all5"],
        "beats_gim_distractor_all5": summary["distractor"]["local_act_jepa"]["r2_mean_all5"] > summary["distractor"]["local_gim_uncond"]["r2_mean_all5"],
        "beats_dfa_clean_all5": summary["clean"]["local_act_jepa"]["r2_mean_all5"] > summary["clean"]["dfa_rank1"]["r2_mean_all5"],
        "beats_dfa_distractor_all5": summary["distractor"]["local_act_jepa"]["r2_mean_all5"] > summary["distractor"]["dfa_rank1"]["r2_mean_all5"],
        "delta_vs_bp_clean_all5": float(summary["clean"]["local_act_jepa"]["r2_mean_all5"] - summary["clean"]["bp_e2e"]["r2_mean_all5"]),
        "delta_vs_bp_distractor_all5": float(summary["distractor"]["local_act_jepa"]["r2_mean_all5"] - summary["distractor"]["bp_e2e"]["r2_mean_all5"]),
        "delta_vs_bp_static_cue_all5": float(summary["static_cue"]["local_act_jepa"]["r2_mean_all5"] - summary["static_cue"]["bp_e2e"]["r2_mean_all5"]),
        "delta_vs_bp_clean_pos3": float(summary["clean"]["local_act_jepa"]["r2_mean_pos3"] - summary["clean"]["bp_e2e"]["r2_mean_pos3"]),
        "delta_vs_bp_distractor_pos3": float(summary["distractor"]["local_act_jepa"]["r2_mean_pos3"] - summary["distractor"]["bp_e2e"]["r2_mean_pos3"]),
        "delta_vs_bp_static_cue_pos3": float(summary["static_cue"]["local_act_jepa"]["r2_mean_pos3"] - summary["static_cue"]["bp_e2e"]["r2_mean_pos3"]),
        "static_cue_r2_local_act_jepa": summary["static_cue"]["local_act_jepa"]["cue_r2"],
        "static_cue_r2_bp_e2e": summary["static_cue"]["bp_e2e"]["cue_r2"],
        "runtime_under_180s": total_sec <= 180.0,
    }

    report = {
        "config": {
            "env": "cartpole/swingup",
            "action_repeat": 2,
            "shadow_size": 0,
            "n_episodes": N_EPISODES,
            "ep_len": EP_LEN,
            "n_total_transitions": N_EPISODES * EP_LEN,
            "n_train_transitions": N_TRAIN_EPS * EP_LEN,
            "n_val_transitions": N_VAL_EPS * EP_LEN,
            "n_unused_extra_transitions": (N_EPISODES - N_TRAIN_EPS - N_VAL_EPS) * EP_LEN,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "ema_tau": EMA_TAU,
            "z_dim": Z_DIM,
            "simnorm_dim": SIMNORM_DIM,
            "vicreg_var_w": VICREG_VAR_W,
            "vicreg_cov_w": VICREG_COV_W,
            "ridge_alpha": RIDGE_ALPHA,
            "seeds": list(SEEDS),
            "regimes": list(REGIMES),
            "arms": list(ARMS),
            "data_sec": float(data_sec),
            "train_sec": float(train_sec),
            "total_sec": float(total_sec),
            "state_stats": dataset["state_stats"],
            "sky_patch_std_clean": dataset["sky_patch_std"],
        },
        "autograd_and_memory_audit": mem_audit,
        "null_controls": null_controls,
        "summary": summary,
        "checks": checks,
        "raw_runs": runs,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RESULTS (mean across 2 seeds, val R^2, ridge alpha=1.0) ===")
    header = f"{'Regime':11s} {'Arm':18s} {'R2_5':>7s} {'Pos3':>7s} {'Vel2':>7s} {'z_std':>6s} {'cueR2':>7s} {'q4drop':>7s} {'ep_fp32':>7s} {'ep_i8':>7s} {'r_ridge':>7s}"
    print(header)
    print("-" * len(header))
    for reg in REGIMES:
        nc = null_controls[reg]["random_init"]
        nc_cue = f"{nc['cue_r2']:7.4f}" if reg == "static_cue" else "    n/a"
        print(
            f"{reg:11s} {'[rnd_init_ctrl]':18s} {nc['r2_mean_all5']:7.4f} {nc['r2_mean_pos3']:7.4f} "
            f"{nc['r2_mean_vel2']:7.4f} {nc['z_std']:6.3f} {nc_cue}     n/a     n/a     n/a     n/a"
        )
        for arm in ARMS:
            e = summary[reg][arm]
            cue_s = f"{e['cue_r2']:7.4f}" if reg == "static_cue" else "    n/a"
            if arm == "local_act_jepa":
                q4_s = f"{e['int4_group64']['r2_drop_all5']:7.4f}"
                epf_s = f"{e['block8_eprop_reward']['r2_fp32_trace']:7.4f}"
                epi_s = f"{e['block8_eprop_reward']['r2_int8_trace']:7.4f}"
                rr_s = f"{e['block8_eprop_reward']['r2_offline_ridge_ref']:7.4f}"
            else:
                q4_s = "    n/a"
                epf_s = "    n/a"
                epi_s = "    n/a"
                rr_s = "    n/a"
            print(
                f"{reg:11s} {arm:18s} {e['r2_mean_all5']:7.4f} {e['r2_mean_pos3']:7.4f} "
                f"{e['r2_mean_vel2']:7.4f} {e['z_std']:6.3f} {cue_s} {q4_s} {epf_s} {epi_s} {rr_s}"
            )

    print("\n=== CHECKS ===")
    for k, v in checks.items():
        print(f"  {k:36s}: {v}")
    print(f"\n[T-A] Done in {total_sec:.2f}s (data={data_sec:.2f}s, train={train_sec:.2f}s). Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
