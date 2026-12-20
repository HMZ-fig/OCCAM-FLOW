"""Wave 43 Core Architecture: Primal-Dual Accuracy Pressure + 0-Neuron Multi-Scale
PyTorch Growth + Codex ORDERED.md (ccd7a972) & REVISION.md (639d9885) Gates.

Strict Architectural Rules:
  - Imports Layer 1 (FlatBitPool, LedgerJ, int4_packed_bits, FlowRecord) and
    Layer 2A (solve_ripr, RestartSupermartingaleR, snapshot_redlines,
    assert_redlines_intact) READ-ONLY from wave40 occam_v3.
  - Layer 2B PrimalDualAccuracyPressure scales ONLY Layer 3 LedgerJ utility
    u = w_i * Delta B_lambda and NEVER mutates Layer 2A RIPr / R red-lines.
  - Zero ground-truth physics or label access: all modules read raw streams only.
"""
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_WAVE40_ROOT = str(
    Path(__file__).resolve().parent.parent / "wave40-modular-occam-v3"
)
if _WAVE40_ROOT not in sys.path:
    sys.path.insert(0, _WAVE40_ROOT)

from occam_v3.axiom_core import (  # noqa: E402
    FlatBitPool,
    FlowRecord,
    LedgerJ,
    int4_packed_bits,
)
from occam_v3.referee_probe import (  # noqa: E402
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
    solve_ripr,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


# =============================================================================
# 1. LAYER 2B: PRIMAL-DUAL ACCURACY PRESSURE (STRICT LAYER 2A FIREWALL)
# =============================================================================


def deadband(diff, delta_hyst):
    """Symmetric deadband hysteresis operator on (e_t - eps_target)."""
    d = float(diff)
    h = max(0.0, float(delta_hyst))
    if d > h:
        return d - h
    if d < -h:
        return d + h
    return 0.0


class PrimalDualAccuracyPressure:
    """Layer 2B Dual Lagrangian demand multiplier w_i with hysteresis deadband.

    Update law:
        w_i^(t+1) = clip(w_i^(t) + eta_w * deadband(e_t - eps_target, delta_hyst),
                         w_min, w_max)

    Strict Firewall Invariant:
      w_i ONLY scales Layer 3 LedgerJ utility u = w_i * delta_b_lambda / cost_scale.
      It NEVER accesses or mutates Layer 2A solve_ripr or RestartSupermartingaleR.
      When Layer 2A certifies B_lambda = 0 on a decoy channel, even at w_max we have
      u = w_max * 0 = 0 < c + a -> strictly 0.0% decoy bloat.
    """

    def __init__(
        self,
        eps_target=0.025,
        delta_hyst=0.004,
        eta_w=18.0,
        w_init=1.0,
        w_min=0.25,
        w_max=64.0,
        clamp_w_max=True,
        fixed_mode=False,
    ):
        self.eps_target = float(eps_target)
        self.delta_hyst = max(0.0, float(delta_hyst))
        self.eta_w = float(eta_w)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.clamp_w_max = bool(clamp_w_max)
        self.fixed_mode = bool(fixed_mode)
        self.w = float(w_init)
        self.history = [self.w]

    def update(self, error_t):
        """Advance dual multiplier w_i from verified held-out/online error e_t."""
        e_val = float(error_t)
        if not self.fixed_mode:
            step = self.eta_w * deadband(e_val - self.eps_target, self.delta_hyst)
            nxt = self.w + step
            if nxt < self.w_min:
                nxt = self.w_min
            if self.clamp_w_max and nxt > self.w_max:
                nxt = self.w_max
            self.w = nxt
        self.history.append(self.w)
        return self.w

    def target_satisfied(self, error_t):
        """True iff verified error clears accuracy target (within deadband)."""
        return float(error_t) <= self.eps_target + self.delta_hyst

    def effective_utility(self, delta_b_lambda, cost_scale=1.0):
        """Firewall-preserving Layer 3 utility u = w_i * Delta B_lambda / cost_scale."""
        db = max(0.0, float(delta_b_lambda))
        if db <= 0.0:
            return 0.0
        return self.w * db / max(1e-12, float(cost_scale))

    @staticmethod
    def verify_firewall(before_snap, referee_r):
        """Verify zero mutation of Layer 2A immutable red-lines."""
        return assert_redlines_intact(before_snap, referee_r=referee_r)


# =============================================================================
# 2. LAYER 2A ZERO-GT STREAM RIPr CERTIFICATION & LAYER 3 MULTI-SCALE PYTORCH
# =============================================================================


def _build_null_rivals_m4_y3():
    """Universal zero-GT null convex-hull rivals over M=4 (s, a) modes and Y=3 bins.

    Kills:
      - All i.i.d. Noisy-TV channels (via include_indep=True)
      - All pure action-echo / motor-mirror channels P(y | a)
      - All uncontrollable autonomous drift channels P(y | s)
      - ALL convex switching-mixtures thereof (e.g. 0.7 switching mirror!)
    Modes ordered as: 0=(s=0,a=0), 1=(s=0,a=1), 2=(s=1,a=0), 3=(s=1,a=1).
    """
    rivals = []
    for y0 in range(3):
        for y1 in range(3):
            if y0 == y1:
                continue
            # Pure action-only deterministic map: depends ONLY on a = m & 1
            r_act = [
                [1.0 if y == (y0 if (m & 1) == 0 else y1) else 0.0 for y in range(3)]
                for m in range(4)
            ]
            rivals.append(r_act)
            # Pure state-only deterministic map: depends ONLY on s = m >> 1
            r_st = [
                [1.0 if y == (y0 if (m >> 1) == 0 else y1) else 0.0 for y in range(3)]
                for m in range(4)
            ]
            rivals.append(r_st)
    return rivals


_NULL_RIVALS_M4_Y3 = _build_null_rivals_m4_y3()


def _extract_stream_candidates(obs_cal, act_cal, tgt_cal):
    """Build zero-GT projection candidates strictly on calibration prefix ONLY:
      (A) Balanced standardized obs & act covariance directions (top 3 target axes)
      (B) Bilinear state*action top-PC interaction direction (catches visual/pendulum)
    """
    oc = (obs_cal - obs_cal.mean(axis=0, keepdims=True)) / (obs_cal.std(axis=0, keepdims=True) + 1e-6)
    ac = (act_cal - act_cal.mean(axis=0, keepdims=True)) / (act_cal.std(axis=0, keepdims=True) + 1e-6)
    tc = (tgt_cal - tgt_cal.mean(axis=0, keepdims=True)) / (tgt_cal.std(axis=0, keepdims=True) + 1e-6)

    cands = []
    # Candidate A: top 3 target axes maximizing min(||cov_ot||, ||cov_at||) (balanced coupling!)
    cov_ot = (oc.T @ tc) / max(1, len(oc))
    cov_at = (ac.T @ tc) / max(1, len(ac))
    o_norms = np.linalg.norm(cov_ot, axis=0)
    a_norms = np.linalg.norm(cov_at, axis=0)
    bal_scores = np.minimum(o_norms, a_norms) * np.sqrt(o_norms * a_norms + 1e-12)
    top_js = np.argsort(bal_scores)[::-1][: min(3, tc.shape[1])]
    for j in top_js:
        j_i = int(j)
        vt = np.zeros(tc.shape[1], dtype=np.float64)
        vt[j_i] = 1.0
        vo = cov_ot[:, j_i].copy()
        va = cov_at[:, j_i].copy()
        vo = vo / float(np.linalg.norm(vo)) if np.linalg.norm(vo) > 1e-12 else np.eye(oc.shape[1])[0]
        va = va / float(np.linalg.norm(va)) if np.linalg.norm(va) > 1e-12 else np.eye(ac.shape[1])[0]
        cands.append((vo, va, vt))

    # Candidate B: top SVD obs & act PCs paired with strongest bilinear target axis
    _, _, vh_o = np.linalg.svd(oc, full_matrices=False)
    _, _, vh_a = np.linalg.svd(ac, full_matrices=False)
    vo_b = vh_o[0]
    va_b = vh_a[0]
    s_b = oc @ vo_b
    a_b = ac @ va_b
    inter = (s_b * a_b) - np.mean(s_b * a_b)
    add_v = s_b + a_b
    c_int = np.abs((inter[:, None] * tc).mean(axis=0)) / (np.std(inter) + 1e-9)
    c_add = np.abs((add_v[:, None] * tc).mean(axis=0)) / (np.std(add_v) + 1e-9)
    best_b = int(np.argmax(c_int + 0.5 * c_add))
    vt_b = np.zeros(tc.shape[1], dtype=np.float64)
    vt_b[best_b] = 1.0
    cands.append((vo_b, va_b, vt_b))
    return cands, obs_cal.mean(axis=0), obs_cal.std(axis=0) + 1e-6, act_cal.mean(axis=0), act_cal.std(axis=0) + 1e-6, tgt_cal.mean(axis=0), tgt_cal.std(axis=0) + 1e-6


def certify_channel_ripr(
    rid,
    obs_stream,
    act_stream,
    tgt_stream,
    referee_r,
    price_bits=8.0,
    cal_frac=0.45,
):
    """Zero-GT Layer 2A RIPr + RestartSupermartingaleR channel certification.

    Strictly separates calibration prefix (fits empirical bins & q) from held-out
    certification suffix (fed sequentially into Layer 2A RestartSupermartingaleR)
    so Noisy-TV and switching-mirror decoys satisfy E[e] <= 1 -> 0% FP!
    """
    n = len(obs_stream)
    n_cal = max(40, int(n * cal_frac))
    obs_c, act_c, tgt_c = obs_stream[:n_cal], act_stream[:n_cal], tgt_stream[:n_cal]
    obs_e, act_e, tgt_e = obs_stream[n_cal:], act_stream[n_cal:], tgt_stream[n_cal:]

    cands, o_mu, o_sd, a_mu, a_sd, t_mu, t_sd = _extract_stream_candidates(obs_c, act_c, tgt_c)
    oc_n = (obs_c - o_mu) / o_sd
    ac_n = (act_c - a_mu) / a_sd
    tc_n = (tgt_c - t_mu) / t_sd
    oe_n = (obs_e - o_mu) / o_sd
    ae_n = (act_e - a_mu) / a_sd
    te_n = (tgt_e - t_mu) / t_sd

    def _fit_table(vo, va, vt):
        sc = oc_n @ vo
        ac = ac_n @ va
        yc = tc_n @ vt
        sm = float(np.median(sc))
        am = float(np.median(ac))
        q1, q2 = np.quantile(yc, [1.0 / 3.0, 2.0 / 3.0])
        modes = ((sc > sm).astype(np.int64) << 1) | (ac > am).astype(np.int64)
        yb = np.where(yc <= q1, 0, np.where(yc <= q2, 1, 2))
        counts = np.full((4, 3), 0.25, dtype=np.float64)
        mc = np.zeros(4, dtype=np.float64)
        for m, y in zip(modes, yb):
            counts[m, y] += 1.0
            mc[m] += 1.0
        qm = (counts / counts.sum(axis=1, keepdims=True)).tolist()
        lm = ((mc + 1.0) / (mc.sum() + 4.0)).tolist()
        res_c = solve_ripr(qm, lm, rivals=_NULL_RIVALS_M4_Y3, include_indep=True)
        return res_c.dual_bits, qm, lm, sm, am, q1, q2, vo, va, vt

    fitted = [_fit_table(vo, va, vt) for vo, va, vt in cands]
    _, q_mat, lam, s_med, a_med, q1, q2, v_o, v_a, v_t = max(fitted, key=lambda t: t[0])

    snap = snapshot_redlines(referee_r=referee_r)
    res = referee_r.register_channel(
        rid, q_mat, price_bits=price_bits, lam=lam,
        rivals=_NULL_RIVALS_M4_Y3, include_indep=True,
    )
    se = oe_n @ v_o
    ae = ae_n @ v_a
    ye = te_n @ v_t
    m_e = ((se > s_med).astype(np.int64) << 1) | (ae > a_med).astype(np.int64)
    y_eb = np.where(ye <= q1, 0, np.where(ye <= q2, 1, 2))
    for m, y in zip(m_e, y_eb):
        referee_r.observe_channel(rid, int(m), int(y), active=False)
    assert_redlines_intact(snap, referee_r=referee_r)

    certified = bool(referee_r.is_certified(rid)) and (res.dual_bits > 1e-4)
    b_cert = float(res.dual_bits) if certified else 0.0
    return {
        "rid": rid,
        "certified": certified,
        "b_lambda_raw": float(res.dual_bits),
        "b_lambda_certified": b_cert,
        "wealth_bits": float(referee_r.wealth_bits(rid)),
        "price_bits": float(price_bits),
    }


def quantize_module_int4_inplace(module):
    """Symmetric signed int4 quantization (q in [-7, +7], per-row 8-bit scale).

    Returns exact Layer 1 int4_packed_bits(n_weights, n_scales, scale_bits=8, header_bits=64).
    """
    n_weights = 0
    n_scales = 0
    with torch.no_grad():
        for p in module.parameters():
            w = p.data
            n_weights += int(w.numel())
            if w.ndim >= 2:
                flat = w.view(w.shape[0], -1)
                n_scales += int(flat.shape[0])
                max_abs = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
                # Quantize scale itself to 8-bit dynamic log-grid precision
                scale = max_abs / 7.0
                log_s = torch.round(torch.log2(scale) * 8.0) / 8.0
                scale_q = torch.pow(2.0, log_s.clamp(-24.0, 12.0))
                q = torch.round(flat / scale_q).clamp(-7.0, 7.0)
                w.copy_((q * scale_q).view_as(w))
            else:
                n_scales += 1
                max_abs = w.abs().max().clamp(min=1e-7)
                scale = max_abs / 7.0
                log_s = torch.round(torch.log2(scale) * 8.0) / 8.0
                scale_q = torch.pow(2.0, log_s.clamp(-24.0, 12.0))
                q = torch.round(w / scale_q).clamp(-7.0, 7.0)
                w.copy_(q * scale_q)
    bits = int4_packed_bits(n_weights, n_scales=n_scales, scale_bits=8, header_bits=64)
    return bits, n_weights, n_scales


class _ResidualMLPBlock(nn.Module):
    """Residual gated/GELU MLP block for progressive depth scaling."""

    def __init__(self, width, gated=False):
        super().__init__()
        self.gated = bool(gated)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.gate = nn.Linear(width, width) if self.gated else None

    def forward(self, h):
        u = torch.nn.functional.relu(self.fc1(h))
        if self.gate is not None:
            u = u * torch.sigmoid(self.gate(h))
        return h + 0.5 * self.fc2(u)


class MultiScaleStageNet(nn.Module):
    """Real PyTorch neural organ at a given (depth, width) capacity stage.

    depth == 1, width == 0: compact linear organ (~1K-4K bits in int4).
    depth == 2, width > 0:  linear skip + 1-hidden-layer residual MLP.
    depth >= 3, width > 0:  input proj + nn.ModuleList of (depth-2) residual
                            blocks + linear skip + output head.
    """

    def __init__(self, in_dim, out_dim, depth, width, gated=False):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.depth = int(depth)
        self.width = int(width)
        self.gated = bool(gated)

        self.skip = nn.Linear(self.in_dim, self.out_dim)
        if self.depth <= 1 or self.width <= 0:
            self.in_proj = None
            self.blocks = nn.ModuleList()
            self.head = None
        else:
            self.in_proj = nn.Linear(self.in_dim, self.width)
            self.blocks = nn.ModuleList(
                [_ResidualMLPBlock(self.width, gated=self.gated) for _ in range(self.depth - 2)]
            )
            self.head = nn.Linear(self.width, self.out_dim)
            # Zero-init residual head so deeper stages start near linear/skip
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        out = self.skip(x)
        if self.in_proj is not None:
            h = torch.nn.functional.relu(self.in_proj(x))
            for blk in self.blocks:
                h = blk(h)
            out = out + self.head(h)
        return out

    def count_neurons(self):
        if self.depth <= 1 or self.width <= 0:
            return self.out_dim
        return self.width * (self.depth - 1) + self.out_dim

    def estimated_int4_bits(self):
        nw = sum(int(p.numel()) for p in self.parameters())
        ns = sum(int(p.shape[0]) if p.ndim >= 2 else 1 for p in self.parameters())
        return int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=64)


def build_stage_ladder(in_dim, out_dim, b_core, colab_scale=False):
    """Construct escalating (stage_id, depth, width, gated) ladder within B_core.

    Stage 0 is always 0 neurons / 0 bits (handled outside nn.Module).
    """
    raw_specs = [
        (1, 1, 0, False),    # ~0.5K-2K b (compact linear)
        (2, 2, 24, False),   # ~2.5K-6K b (shallow residual MLP)
        (3, 3, 48, False),   # ~20K-35K b (medium residual MLP)
        (4, 4, 72, False),   # ~75K-105K b (deep-wide residual MLP)
        (5, 5, 96, False),   # ~180K-245K b (large deep ResMLP inside 512K B_core)
    ]
    if colab_scale or int(b_core) >= 1_000_000:
        raw_specs.extend([
            (6, 6, 224, True),   # ~2.4M b (gated deep residual)
            (7, 7, 320, True),   # ~6.0M b (multi-million-bit Colab L4/A100 scale)
        ])
    ladder = []
    for sid, depth, width, gated in raw_specs:
        probe = MultiScaleStageNet(in_dim, out_dim, depth, width, gated=gated)
        est_b = probe.estimated_int4_bits()
        ladder.append({
            "stage": sid,
            "depth": depth,
            "width": width,
            "gated": gated,
            "est_bits": est_b,
            "neurons": probe.count_neurons(),
        })
    return ladder


class MultiScaleGrowingNeuralOrgan:
    """Layer 3: True 0-Neuron Multi-Depth / Multi-Width PyTorch Organ inside FlatBitPool.

    Lifecycle:
      1. Initializes at Stage 0: 0 neurons, 0 payload bits in FlatBitPool.
      2. Under Layer 2A RIPr certification + Layer 2B PrimalDualAccuracyPressure w_i
         + Layer 1 LedgerJ admission (u = w_i * Delta B_lambda / cost_scale > c + a),
         progressively widens & deepens PyTorch residual blocks (local-only BP).
      3. Quantizes each admitted stage to symmetric int4 (int4_packed_bits), commits
         into FlatBitPool(B_core) with 0 overflow, and freezes (requires_grad_(False)).
      4. Supports LedgerJ Apoptosis shrink when pressure drops below c - b_act
         (used to verify hysteresis vs oscillation in Failure F1).
    """

    def __init__(
        self,
        organ_id,
        in_dim,
        out_dim,
        pool,
        ledger,
        pressure,
        device="cpu",
        colab_scale=False,
        cost_unit_bits=4096.0,
        cost_exponent=0.60,
        b_ref=0.03,
    ):
        self.organ_id = str(organ_id)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.pool = pool
        self.ledger = ledger
        self.pressure = pressure
        self.device = torch.device(device)
        self.colab_scale = bool(colab_scale)
        self.cost_unit_bits = float(cost_unit_bits)
        self.cost_exponent = float(cost_exponent)
        self.b_ref = float(b_ref)

        # Strict 0-neuron initialization
        self.active_stage = 0
        self.active_depth = 0
        self.active_width = 0
        self.active_neurons = 0
        self.active_bits = 0
        self.active_rid = None
        self.model = None
        self.frozen = True
        self.bp_active = False
        self.overflow_events = 0
        self.hit_bcore_ceiling = False
        self.stage_history = []
        self.ladder = build_stage_ladder(
            self.in_dim, self.out_dim, self.pool.capacity_bits, colab_scale=self.colab_scale
        )

    @torch.no_grad()
    def predict(self, x_tensor):
        if self.model is None:
            return torch.zeros((x_tensor.shape[0], self.out_dim), device=self.device)
        self.model.eval()
        return self.model(x_tensor.to(self.device))

    @torch.no_grad()
    def eval_mse(self, x_tensor, y_tensor):
        pred = self.predict(x_tensor)
        y_dev = y_tensor.to(self.device)
        return float(torch.mean((pred - y_dev) ** 2).item())

    def _train_candidate(self, spec, x_tr, y_tr, seed=0, epochs=None, lr=None):
        """Local-only BP strictly inside the plastic growth window of one candidate."""
        torch.manual_seed(int(seed) + 1009 * spec["stage"])
        cand = MultiScaleStageNet(
            self.in_dim, self.out_dim, spec["depth"], spec["width"], gated=spec["gated"]
        ).to(self.device)
        self.bp_active = True
        n_samples = x_tr.shape[0]
        if epochs is None:
            ep_map = {1: 24, 2: 32, 3: 40, 4: 42, 5: 42, 6: 75, 7: 90}
            epochs = ep_map.get(spec["stage"], 42)
        if lr is None:
            lr_map = {1: 5.5e-2, 2: 3.0e-2, 3: 2.0e-2, 4: 1.4e-2, 5: 1.1e-2, 6: 4.5e-3, 7: 3.5e-3}
            lr = lr_map.get(spec["stage"], 1.4e-2)
        batch_sz = n_samples if n_samples <= 1600 else 512
        opt = torch.optim.AdamW(cand.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        x_dev = x_tr.to(self.device)
        y_dev = y_tr.to(self.device)
        cand.train()
        for _ in range(epochs):
            if batch_sz >= n_samples:
                opt.zero_grad(set_to_none=True)
                loss = torch.mean((cand(x_dev) - y_dev) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
                opt.step()
            else:
                perm = torch.randperm(n_samples, device=self.device)
                for i in range(0, n_samples, batch_sz):
                    idx = perm[i : i + batch_sz]
                    opt.zero_grad(set_to_none=True)
                    loss = torch.mean((cand(x_dev[idx]) - y_dev[idx]) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
                    opt.step()
            sched.step()
        # Quantize to symmetric int4 and freeze (BP OFF!)
        bits, nw, ns = quantize_module_int4_inplace(cand)
        for p in cand.parameters():
            p.requires_grad_(False)
        cand.eval()
        self.bp_active = False
        return cand, bits, nw, ns

    @torch.no_grad()
    def _eval_module_mse(self, mod, x_tensor, y_tensor):
        mod.eval()
        pred = mod(x_tensor.to(self.device))
        return float(torch.mean((pred - y_tensor.to(self.device)) ** 2).item())

    def _commit_stage(self, cand, spec, bits):
        new_rid = f"{self.organ_id}_s{spec['stage']}_{len(self.stage_history)}"
        rec = FlowRecord(
            rid=new_rid,
            bits=int(bits),
            tier="topology",
            active=True,
            frozen=True,
            payload={"stage": spec["stage"], "depth": spec["depth"], "width": spec["width"]},
        )
        evict = (self.active_rid,) if self.active_rid is not None else ()
        ok, why = self.pool.commit([rec], evict_ids=evict)
        if not ok:
            if why == "capacity_exceeded":
                self.hit_bcore_ceiling = True
            return False, why
        self.pool.assert_invariants()
        self.model = cand
        self.active_stage = int(spec["stage"])
        self.active_depth = int(spec["depth"])
        self.active_width = int(spec["width"])
        self.active_neurons = int(cand.count_neurons())
        self.active_bits = int(bits)
        self.active_rid = new_rid
        self.frozen = True
        self.bp_active = False
        return True, "ok"

    def shrink_to_zero(self):
        """Apoptosis release back to 0-neuron state (reclaiming FlatBitPool bits)."""
        if self.active_rid is not None:
            self.pool.commit([], evict_ids=(self.active_rid,))
            self.pool.assert_invariants()
        self.model = None
        self.active_stage = 0
        self.active_depth = 0
        self.active_width = 0
        self.active_neurons = 0
        self.active_bits = 0
        self.active_rid = None
        self.frozen = True
        self.bp_active = False

    def adapt_to_stream(
        self,
        x_tr,
        y_tr,
        x_val,
        y_val,
        ripr_cert,
        use_ripr_gate=True,
        seed=0,
        pressure_ticks_per_stage=3,
        epochs_override=None,
    ):
        """Progressive 0-neuron multi-stage growth governed by Primal-Dual w_i & LedgerJ.

        Strict Firewall:
          - If use_ripr_gate=True and ripr_cert['b_lambda_certified'] == 0.0,
            even at w_max we have u = w_max * 0 = 0 < c + a -> 0 bits grown!
          - If held-out error e_t <= eps_target + delta_hyst, pressure relaxes
            and the mature organ stays frozen in compact int4 (BP OFF).
        """
        cur_mse = self.eval_mse(x_val, y_val)
        b_cert = float(ripr_cert["b_lambda_certified"]) if use_ripr_gate else 1.0
        b_scale = min(1.0, b_cert / self.b_ref) if use_ripr_gate else 1.0

        self.stage_history.append({
            "stage": 0,
            "val_mse": cur_mse,
            "w_pressure": self.pressure.w,
            "bits": 0,
            "decision": "INIT_0_NEURON",
        })

        for spec in self.ladder:
            if spec["stage"] <= self.active_stage:
                continue

            # Advance dual pressure from current verified held-out error e_t
            for _ in range(int(pressure_ticks_per_stage)):
                self.pressure.update(cur_mse)

            # Stop early when accuracy target is already met!
            if self.pressure.target_satisfied(cur_mse) and self.active_stage >= 1:
                self.pressure.update(cur_mse)
                self.stage_history.append({
                    "stage": spec["stage"],
                    "val_mse": cur_mse,
                    "w_pressure": self.pressure.w,
                    "bits": self.active_bits,
                    "decision": "FROZEN_TARGET_MET",
                })
                break

            # Strict Layer 2A Firewall check BEFORE burning any growth compute!
            if use_ripr_gate and b_cert <= 0.0:
                u_zero = self.pressure.effective_utility(0.0, 1.0)
                zname, keep = self.ledger.zone(u_zero, stored=False, tier="activation")
                assert (not keep) and (u_zero == 0.0), "Layer 2A firewall violated!"
                self.stage_history.append({
                    "stage": spec["stage"],
                    "val_mse": cur_mse,
                    "w_pressure": self.pressure.w,
                    "bits": self.active_bits,
                    "utility_u": 0.0,
                    "ledger_zone": zname,
                    "decision": "BLOCKED_RIPR_B_LAMBDA_ZERO",
                })
                break

            # Check FlatBitPool headroom BEFORE training candidate
            evict_bits = self.active_bits if self.active_rid is not None else 0
            if self.pool.used_bits - evict_bits + spec["est_bits"] > self.pool.capacity_bits:
                self.hit_bcore_ceiling = True
                self.stage_history.append({
                    "stage": spec["stage"],
                    "val_mse": cur_mse,
                    "w_pressure": self.pressure.w,
                    "bits": self.active_bits,
                    "decision": "BLOCKED_BCORE_CEILING",
                })
                break

            # Local-only plastic growth window -> symmetric int4 -> frozen
            cand, cand_bits, _, _ = self._train_candidate(
                spec, x_tr, y_tr, seed=seed, epochs=epochs_override
            )
            cand_mse = self._eval_module_mse(cand, x_val, y_val)
            delta_mdl = max(
                0.0, 0.5 * math.log2((cur_mse + 1e-6) / (cand_mse + 1e-6))
            )
            delta_b_eff = delta_mdl * b_scale
            delta_bits = max(1, cand_bits - self.active_bits)
            cost_scale = (delta_bits / self.cost_unit_bits) ** self.cost_exponent
            util_u = self.pressure.effective_utility(delta_b_eff, cost_scale=cost_scale)
            zname, grow_ok = self.ledger.zone(util_u, stored=False, tier="activation")

            if grow_ok and cand_mse < cur_mse:
                ok, why = self._commit_stage(cand, spec, cand_bits)
                if not ok:
                    self.stage_history.append({
                        "stage": spec["stage"],
                        "val_mse": cur_mse,
                        "cand_mse": cand_mse,
                        "w_pressure": self.pressure.w,
                        "utility_u": util_u,
                        "bits": self.active_bits,
                        "decision": f"POOL_REJECT_{why}",
                    })
                    break
                cur_mse = cand_mse
                self.pressure.update(cur_mse)
                self.stage_history.append({
                    "stage": spec["stage"],
                    "val_mse": cur_mse,
                    "w_pressure": self.pressure.w,
                    "delta_mdl": delta_mdl,
                    "utility_u": util_u,
                    "bits": self.active_bits,
                    "decision": "GROWN_AND_FROZEN_INT4",
                })
            else:
                self.stage_history.append({
                    "stage": spec["stage"],
                    "val_mse": cur_mse,
                    "cand_mse": cand_mse,
                    "w_pressure": self.pressure.w,
                    "delta_mdl": delta_mdl,
                    "utility_u": util_u,
                    "ledger_zone": zname,
                    "bits": self.active_bits,
                    "decision": "REJECTED_LEDGER_J",
                })
                # If fixed low w_0 cannot clear this stage, or candidate failed to beat
                # current held-out MSE at all, stop scanning even heavier stages.
                if self.pressure.fixed_mode or (cand_mse >= cur_mse * 0.995):
                    break

        return {
            "organ_id": self.organ_id,
            "active_stage": self.active_stage,
            "active_depth": self.active_depth,
            "active_width": self.active_width,
            "active_neurons": self.active_neurons,
            "active_bits": self.active_bits,
            "val_mse": cur_mse,
            "final_w_pressure": self.pressure.w,
            "frozen": self.frozen,
            "bp_active": self.bp_active,
            "hit_bcore_ceiling": self.hit_bcore_ceiling,
            "pool_used_bits": self.pool.used_bits,
            "pool_capacity_bits": self.pool.capacity_bits,
            "overflow": int(self.pool.used_bits > self.pool.capacity_bits),
            "stage_history": list(self.stage_history),
        }


# =============================================================================
# 3. CODEX ORDERED.md (ccd7a972): FINITE-STATE FIXED-SHARE ORGAN ROUTER
# =============================================================================


class FixedShareOrganRouter:
    """Exact finite-state positive integer share mixture (Codex ORDERED.md ccd7a972).

    Maintains positive integer shares summing to D > J (multiple of J, default
    D = J * (N - 1)) in exact combinadic state footprint ceil(log2(comb(D-1, J-1)))
    bits (e.g. exactly 22 bits for J=3, N=748, D=2241).

    Update invariants verified at every step:
      w'_j >= (1 - J/D) * q_j   AND   w'_j >= 1/D

    Deterministic pathwise switching regret bound for EVERY sequence (j_1..j_n)
    with s switches:
      sum_t log2(f_{j_t, t}) - log2(W_n)
          <= log2(J) + s*log2(D) + (n - 1 - s)*log2(D / (D - J))
    """

    def __init__(self, n_organs, total_shares=None, horizon_n=None, exact=True):
        self.J = int(n_organs)
        if self.J < 2:
            raise ValueError("n_organs J must be >= 2")
        if total_shares is None:
            if horizon_n is None or int(horizon_n) < 3:
                raise ValueError("Specify total_shares D or horizon_n >= 3")
            self.D = self.J * (int(horizon_n) - 1)
        else:
            self.D = int(total_shares)
        if self.D <= self.J or (self.D % self.J) != 0:
            raise ValueError("total_shares D must satisfy D > J and D % J == 0")
        self.exact = bool(exact)
        self.reset()

    def reset(self):
        self.shares = (self.D // self.J,) * self.J
        self.code = self.rank_shares(self.shares)
        self.wealth = Fraction(1) if self.exact else 1.0
        self.log2_wealth = 0.0
        self.steps = 0

    @property
    def state_count(self):
        return math.comb(self.D - 1, self.J - 1)

    @property
    def state_bits(self):
        return (self.state_count - 1).bit_length() if self.state_count > 1 else 0

    @property
    def weights(self):
        if self.exact:
            return tuple(Fraction(s, self.D) for s in self.shares)
        return tuple(s / self.D for s in self.shares)

    def exact_log2_wealth(self):
        """Overflow-safe log2(W_n) for exact Fraction wealth."""
        if not self.exact:
            return self.log2_wealth
        return math.log2(self.wealth.numerator) - math.log2(self.wealth.denominator)

    @staticmethod
    def rank_shares(shares):
        """Bijective combinadic index of positive integer composition in [0, comb(D-1,J-1))."""
        code = 0
        acc = 0
        for j, n in enumerate(shares[:-1], 1):
            if int(n) < 1:
                raise ValueError("All shares must be positive integers >= 1")
            acc += int(n)
            code += math.comb(acc - 1, j)
        return code

    @staticmethod
    def unpack_shares(code, total_shares, n_organs):
        """Exact inverse of rank_shares."""
        rem = int(code)
        bars = [int(total_shares)]
        for j in range(int(n_organs) - 1, 0, -1):
            lo, hi = j - 1, bars[-1] - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if math.comb(mid, j) <= rem:
                    lo = mid
                else:
                    hi = mid
            rem -= math.comb(lo, j)
            bars.append(lo + 1)
        if rem != 0:
            raise ValueError("Invalid combinadic share code")
        bars.append(0)
        bars.reverse()
        return tuple(v - u for u, v in zip(bars, bars[1:]))

    def step(self, factors):
        """Observe positive evidence multipliers f_1..f_J and update integer shares."""
        if len(factors) != self.J:
            raise ValueError(f"Expected {self.J} factors, got {len(factors)}")
        cur_shares = self.unpack_shares(self.code, self.D, self.J)
        if self.exact:
            f_vals = [Fraction(x) for x in factors]
            if any(v <= 0 for v in f_vals):
                raise ValueError("All evidence factors must be strictly positive")
            v = [s * f for s, f in zip(cur_shares, f_vals)]
            sv = sum(v, Fraction(0))
            mix_f = sv / self.D
            q = [z / sv for z in v]
            scaled = [(self.D - self.J) * qj for qj in q]
            ints = [1 + int(x) for x in scaled]
            extra = self.D - sum(ints)
            order = sorted(
                range(self.J),
                key=lambda j: (scaled[j] - int(scaled[j]), -j),
                reverse=True,
            )
            for idx in order[:extra]:
                ints[idx] += 1
            keep_factor = Fraction(self.D - self.J, self.D)
            assert sum(ints) == self.D
            for c, qj in zip(ints, q):
                assert c >= 1 and Fraction(c, self.D) >= keep_factor * qj
            self.wealth *= mix_f
            self.log2_wealth += math.log2(float(mix_f))
        else:
            f_vals = [max(1e-300, float(x)) for x in factors]
            v = [s * f for s, f in zip(cur_shares, f_vals)]
            sv = sum(v)
            mix_f = sv / self.D
            q = [z / sv for z in v]
            scaled = [(self.D - self.J) * qj for qj in q]
            ints = [1 + int(math.floor(x)) for x in scaled]
            extra = self.D - sum(ints)
            order = sorted(
                range(self.J),
                key=lambda j: (scaled[j] - math.floor(scaled[j]), -j),
                reverse=True,
            )
            for idx in order[:extra]:
                ints[idx] += 1
            assert sum(ints) == self.D and min(ints) >= 1
            self.log2_wealth += math.log2(mix_f)

        self.shares = tuple(ints)
        self.code = self.rank_shares(self.shares)
        assert 0 <= self.code < self.state_count
        self.steps += 1
        return mix_f, self.shares

    def regret_bound(self, n_steps, n_switches):
        """Exact deterministic Codex ORDERED.md switching regret upper bound (bits)."""
        n = int(n_steps)
        s = int(n_switches)
        if n <= 0:
            return 0.0
        return (
            math.log2(self.J)
            + s * math.log2(self.D)
            + max(0, n - 1 - s) * math.log2(self.D / (self.D - self.J))
        )

    @staticmethod
    def best_switching_log2(factors_seq, max_switches):
        """Exact DP for max_{j_1..j_n, switches<=s} sum_t log2(f_{j_t, t}) for s=0..S."""
        if not factors_seq:
            return [0.0] * (int(max_switches) + 1)
        J = len(factors_seq[0])
        S = int(max_switches)
        neg_inf = -math.inf
        dp = [[neg_inf] * J for _ in range(S + 1)]
        for j in range(J):
            dp[0][j] = math.log2(float(factors_seq[0][j]))
        for row in factors_seq[1:]:
            logs = [math.log2(float(x)) for x in row]
            nxt = [[neg_inf] * J for _ in range(S + 1)]
            for s in range(S + 1):
                for j in range(J):
                    best = dp[s][j]
                    if s > 0:
                        prev_other = max(dp[s - 1][k] for k in range(J) if k != j)
                        if prev_other > best:
                            best = prev_other
                    nxt[s][j] = best + logs[j]
            dp = nxt
        # Enforce monotone max over <= s switches
        out = []
        running = neg_inf
        for s in range(S + 1):
            cur = max(dp[s])
            if cur > running:
                running = cur
            out.append(running)
        return out


# =============================================================================
# 4. CODEX REVISION.md (639d9885): INTERVAL ABSTENTION, 3-TERM LOSS & ANTICHAIN
# =============================================================================


def _leq_mask(x, y, mask=None, coords_fn=None):
    """Partial order x <=_L y: T(x) <= T(y) (if provided) and (x & L) subset (y & L)."""
    if coords_fn is not None:
        tx = coords_fn(x)
        ty = coords_fn(y)
        if any(a > b for a, b in zip(tx, ty)):
            return False
    xm = x if mask is None else (x & mask)
    ym = y if mask is None else (y & mask)
    return (xm & ~ym) == 0


def reduce_antichain_min(records):
    """Reduce integer bitmask family to canonical minimal-element antichain."""
    uniq = sorted(set(int(r) for r in records), key=lambda v: (v.bit_count(), v))
    kept = []
    for v in uniq:
        if not any((u & ~v) == 0 for u in kept):
            kept.append(v)
    return tuple(sorted(kept))


def minimal_retraction_set(old_pos, old_neg, new_pos, new_neg):
    """Exact Codex REVISION.md minimal retraction E = (O+ cap down N) uplus (O- cap up P).

    Returns (retracted_pos, retracted_neg, surviving_U, surviving_V).
    Requires new_pos cap down(new_neg) == empty under inclusion.
    """
    for p in new_pos:
        for n in new_neg:
            if (p & ~n) == 0:
                raise ValueError("Incompatible new obligations: P intersects down(N)")
    ret_pos = [x for x in old_pos if any((x & ~n) == 0 for n in new_neg)]
    ret_neg = [y for y in old_neg if any((p & ~y) == 0 for p in new_pos)]
    surv_u = [x for x in old_pos if not any((x & ~n) == 0 for n in new_neg)] + list(new_pos)
    surv_v = [y for y in old_neg if not any((p & ~y) == 0 for p in new_pos)] + list(new_neg)
    return ret_pos, ret_neg, surv_u, surv_v


class IntervalAbstentionGuard:
    """Codex REVISION.md (639d9885) Lower/Upper Legal Boundary & OOD Abstention Guard.

    Separates stored frozen obligations (U, V) from blind OOD extrapolation:
      f_-(z) = 1{ exists x in U : x <=_L z }
      f_+(z) = 1{ not exists y in V : z <=_L y }

    Every query z maps to:
      (1, 1) -> FORCED_POS (1)
      (0, 0) -> FORCED_NEG (0)
      (0, 1) -> ABSTAIN / PROBE (unseen free region F: do NOT blindly extrapolate!)
    """

    def __init__(self, positives_u, negatives_v, feature_mask=None, coords_fn=None):
        self.U = tuple(int(x) for x in positives_u)
        self.V = tuple(int(y) for y in negatives_v)
        self.mask = None if feature_mask is None else int(feature_mask)
        self.coords_fn = coords_fn
        # Verify consistency of obligations under projected order <=_L
        for x in self.U:
            for y in self.V:
                if _leq_mask(x, y, self.mask, self.coords_fn):
                    raise ValueError(
                        "Obligations (U, V) are inconsistent under projected order <=_L"
                    )

    def f_low(self, z):
        z_i = int(z)
        return 1 if any(_leq_mask(x, z_i, self.mask, self.coords_fn) for x in self.U) else 0

    def f_high(self, z):
        z_i = int(z)
        return 0 if any(_leq_mask(z_i, y, self.mask, self.coords_fn) for y in self.V) else 1

    def query(self, z):
        lo = self.f_low(z)
        hi = self.f_high(z)
        assert lo <= hi, f"Legal interval inverted: f_-={lo} > f_+={hi}"
        if lo == 1 and hi == 1:
            return {"f_low": 1, "f_high": 1, "decision": 1, "status": "FORCED_POS", "abstain": False}
        if lo == 0 and hi == 0:
            return {"f_low": 0, "f_high": 0, "decision": 0, "status": "FORCED_NEG", "abstain": False}
        return {"f_low": 0, "f_high": 1, "decision": None, "status": "ABSTAIN_PROBE", "abstain": True}

    def can_separate_pair(self, x, y):
        """REVISION.md l. 42: (x, y) separable iff not(x <=_L y), f_+(x)=1, f_-(y)=0."""
        return (
            (not _leq_mask(int(x), int(y), self.mask, self.coords_fn))
            and (self.f_high(x) == 1)
            and (self.f_low(y) == 0)
        )


class ThreeTermTransferLossAuditor:
    """Codex REVISION.md exact 3-term transfer loss decomposition + antichain compiler.

    Exact identity for every feasible monotone rule f respecting (U, V) under <=_L:
      D - Delta(f) = (D - D_L) + (D_L - D_{L,O}) + (D_{L,O} - Delta(f))
      with all 3 terms >= 0 and D_{L,O} = Delta(f_-) + D_*(X cap F, Y cap F).
    """

    @staticmethod
    def max_unmatched_left(x_list, y_list, mask=None, coords_fn=None):
        """Exact D_*(X, Y) = |X| - max bipartite matching along x_i <=_L y_j."""
        nx = len(x_list)
        ny = len(y_list)
        if nx == 0:
            return 0
        if ny == 0:
            return nx
        adj = [
            [j for j, y in enumerate(y_list) if _leq_mask(x, y, mask, coords_fn)]
            for x in x_list
        ]
        match_r = [-1] * ny

        def _dfs(u, seen):
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_r[v] == -1 or _dfs(match_r[v], seen):
                        match_r[v] = u
                        return True
            return False

        matched = 0
        for u in range(nx):
            if _dfs(u, [False] * ny):
                matched += 1
        return nx - matched

    @classmethod
    def decompose(cls, x_list, y_list, guard, rule_fn=None):
        """Compute exact D, D_L, D_{L,O}, Delta(f), and all 3 nonnegative loss terms."""
        xs = [int(x) for x in x_list]
        ys = [int(y) for y in y_list]
        f_fn = guard.f_low if rule_fn is None else rule_fn

        D_raw = cls.max_unmatched_left(xs, ys, mask=None, coords_fn=None)
        D_L = cls.max_unmatched_left(xs, ys, mask=guard.mask, coords_fn=guard.coords_fn)

        delta_low = sum(guard.f_low(x) for x in xs) - sum(guard.f_low(y) for y in ys)
        x_free = [x for x in xs if guard.f_low(x) == 0 and guard.f_high(x) == 1]
        y_free = [y for y in ys if guard.f_low(y) == 0 and guard.f_high(y) == 1]
        D_LO = delta_low + cls.max_unmatched_left(
            x_free, y_free, mask=guard.mask, coords_fn=guard.coords_fn
        )

        delta_f = sum(int(f_fn(x)) for x in xs) - sum(int(f_fn(y)) for y in ys)

        term_meas = D_raw - D_L
        term_commit = D_L - D_LO
        term_extrap = D_LO - delta_f
        total_loss = D_raw - delta_f
        assert total_loss == term_meas + term_commit + term_extrap
        assert term_meas >= 0 and term_commit >= 0 and term_extrap >= 0
        return {
            "D": D_raw,
            "D_L": D_L,
            "D_LO": D_LO,
            "Delta_f": delta_f,
            "total_loss": total_loss,
            "loss_measurement": term_meas,
            "loss_commitment": term_commit,
            "loss_extrapolation": term_extrap,
            "free_x_count": len(x_free),
            "free_y_count": len(y_free),
        }

    @staticmethod
    def compile_live_antichain(records, width, high=False):
        """Exact REVISION.md canonical residual antichain compiler & live bit counter.

        Returns exact b_live = ceil(log2(max_t s_t)), layer sizes s_t, automaton
        transitions (edges, terminal), and verifies backward Myhill-Nerode minimality.
        """
        w = int(width)
        flip = ((1 << w) - 1) if high else 0
        first = reduce_antichain_min((int(r) & ((1 << w) - 1)) ^ flip for r in records)
        layers = [[first]]
        edges = []
        for bit_idx in range(w):
            b = 1 << bit_idx

            def _step(antichain, obs_bit):
                match = obs_bit ^ (1 if high else 0)
                return reduce_antichain_min(
                    t & ~b for t in antichain if match or not (t & b)
                )

            rows = [(_step(q, 0), _step(q, 1)) for q in layers[-1]]
            children = sorted({t for line in rows for t in line})
            lookup = {v: i for i, v in enumerate(children)}
            edges.append([(lookup[c0], lookup[c1]) for c0, c1 in rows])
            layers.append(children)

        terminal = [int(bool(t)) ^ (1 if high else 0) for t in layers[-1]]
        assert len(terminal) == len(set(terminal))
        # Backward Myhill-Nerode minimality check (exact match to revision_memory.py)
        sigs = list(terminal)
        for row in reversed(edges):
            states = [(sigs[c0], sigs[c1]) for c0, c1 in row]
            assert len(set(states)) == len(states), "Non-minimal residual state detected!"
            sigs = list(range(len(row)))

        layer_sizes = [len(r) for r in edges] + [len(terminal)]
        max_states = max(layer_sizes)
        b_live = (max_states - 1).bit_length() if max_states > 1 else 0
        table_bits = sum(
            2 * u * ((v - 1).bit_length() if v > 1 else 0)
            for u, v in zip(layer_sizes, layer_sizes[1:])
        ) + len(terminal)
        return {
            "width": w,
            "high": bool(high),
            "layer_sizes": layer_sizes,
            "max_states": max_states,
            "b_live": b_live,
            "table_bits": table_bits,
            "edges": edges,
            "terminal": terminal,
        }

    @staticmethod
    def infer_antichain(program, x):
        """Execute compiled live antichain automaton on bitmask x."""
        state = 0
        for bit_idx, row in enumerate(program["edges"]):
            state = row[state][(int(x) >> bit_idx) & 1]
        return program["terminal"][state]
