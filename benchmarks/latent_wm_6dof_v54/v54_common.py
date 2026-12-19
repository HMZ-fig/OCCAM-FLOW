"""OCCAM-FLOW v5.4 Theory-Derived Core (T-A + T-B + T-C + T-D, Strict Zero-GT).

Upgrades over v5.3 (preserving v5.3 untouched for flywheel A/B proof):
  1. Anti-collapse visual encoding: centered (x - 0.5) * 2 * m64 + GroupNorm/SiLU
     + orthogonal init + LayerNorm pre-SimNorm(8) logits + VICReg variance hinge
     + InverseDynamicsHead anchor (eliminates v5.3 z_std=2e-5 collapse).
  2. T-C Continuous-to-int4 contraction: TwoHotSymLog(101, -5, 5) (2x resolution
     at 0 extra bits), fixed block-diagonal Walsh-Hadamard H_64 rotation (QuaRot:
     0 extra bits, ~3x lower heavy-tail MSE, exact lossless Net2Wider), and
     mixed-bit quantization int4/int8/int2 via free AdamW exp_avg_sq Fisher.
  3. T-D Minimal-constraint self-iteration: AdaptiveRIPrCalibrator (UNIT_64 Ville
     stopping), DualMirrorController (exponentiated-gradient deadbanded duals),
     EndogenousGrowthGate (LedgerJ.zone + PrimalDualAccuracyPressure), and
     OnlineShiftDetector (RestartSupermartingaleR Bernoulli e-variable + epoch).
  4. T-B Compact frozen-encoder SimNorm(8) int4 latent replay helper (109.7x vs
     raw RGB when encoder is frozen in OrganBank with 0.0 drift).
"""
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
if str(_V53_DIR) not in sys.path:
    sys.path.insert(0, str(_V53_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from v53_common import (  # noqa: E402
    AtomicEdits,
    BaseV53Agent,
    FixedShareOrganRouter,
    FlatBitPool,
    FlowRecord,
    FrameStacker,
    GroupedNormAct,
    LedgerJ,
    OrthogonalVisualResidual,
    PatchRIPrFirewall,
    PrimalDualAccuracyPressure,
    RandomShiftAug,
    ResidualShiftDynamics,
    RestartSupermartingaleR,
    RunningScale,
    SimNorm,
    TwoHotSymLog,
    Uint8ReplayBuffer,
    _RIVALS_ACTION_ONLY_M4_Y3,
    assert_redlines_intact,
    count_module_int4_bits,
    get_amp_dtype,
    int4_packed_bits,
    mask_frames_gpu,
    max_param_drift,
    quantize_module_group_int4_,
    snapshot_params,
    solve_ripr,
    widen_grouped_norm,
    widen_linear_in,
    widen_linear_out,
)


# =============================================================================
# 1. ANTI-COLLAPSE ENCODER, INVERSE DYNAMICS & VICREG ANCHORS
# =============================================================================


def mask_and_center_gpu(frames, mask_8x8_t, dtype=None):
    """Scale uint8 to [-1, 1] and apply certified 8x8 causal mask (decoys -> 0.0)."""
    out_dt = dtype if dtype is not None else torch.float32
    if frames.dtype == torch.uint8:
        x = frames.to(dtype=out_dt) * (2.0 / 255.0) - 1.0
    else:
        x = frames.to(dtype=out_dt) * 2.0 - 1.0
    if mask_8x8_t is None:
        return x
    m = mask_8x8_t.to(device=x.device, dtype=x.dtype)
    m64 = m.repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
    while m64.ndim < x.ndim:
        m64 = m64.unsqueeze(0)
    return x * m64


class AntiCollapseEncoder(nn.Module):
    """64x64 4-layer strided Conv2d + GroupNorm + SiLU + orthogonal init + LayerNorm.

    Emits well-conditioned pre-SimNorm(8) logits so z_std starts healthy and
    cannot shrink to 2e-5 on mostly-uniform backgrounds.
    """

    def __init__(self, in_ch=9, z_dim=256, logit_scale=2.0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.z_dim = int(z_dim)
        self.logit_scale = float(logit_scale)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_ch, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.fc = nn.Linear(64 * 4 * 4, self.z_dim)
        self.ln = nn.LayerNorm(self.z_dim)
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            f = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            out = self.ln(self.fc(f)) * self.logit_scale
            return out.reshape(b, t, self.z_dim)
        f = self.conv(x).reshape(x.shape[0], -1)
        return self.ln(self.fc(f)) * self.logit_scale


class InverseDynamicsHead(nn.Module):
    """Anti-collapse anchor predicting action a_t from (z_t, z_{t+1})."""

    def __init__(self, z_dim, act_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(z_dim) * 2, int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.Mish(),
            nn.Linear(int(hidden), int(act_dim)),
        )

    def forward(self, z_cur, z_nxt):
        return torch.tanh(self.net(torch.cat([z_cur, z_nxt], dim=-1)))


def vicreg_var_loss(logits, target_std=1.0, eps=1e-4):
    """VICReg variance hinge preventing latent logit collapse under dualized dyn loss."""
    lf = logits.float()
    if lf.ndim > 2:
        lf = lf.reshape(-1, lf.shape[-1])
    std = torch.sqrt(lf.var(dim=0, unbiased=False) + eps)
    return F.relu(float(target_std) - std).mean()


# =============================================================================
# 2. T-C: QUAROT BLOCK-DIAGONAL HADAMARD H_64 & MIXED-BIT QUANTIZATION
# =============================================================================


def _build_hadamard_64():
    """Normalized 64x64 Walsh-Hadamard matrix (exact orthogonal, H^T = H)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(64.0)


_H64_NP = _build_hadamard_64()


def block_hadamard_rotate(x, h64_t, signs_t=None):
    """Apply fixed block-diagonal H_64 (optional Rademacher signs) along last dim.

    Costs 0 billed bits; preserves GroupNorm(64) and lossless Net2Wider (H_64@0 = 0).
    """
    d = x.shape[-1]
    if d < 64 or (d % 64) != 0:
        return x
    if signs_t is not None:
        x = x * signs_t.to(device=x.device, dtype=x.dtype)
    orig = x.shape
    xr = x.reshape(*orig[:-1], d // 64, 64)
    yr = torch.matmul(xr, h64_t.to(device=x.device, dtype=x.dtype))
    return yr.reshape(orig)


def quantize_weight_tensor_bits_(w_tensor, n_bits=4, group_size=64, use_h64=True, h64_t=None):
    """In-place symmetric group-64 quantization (optional H_64 rotation in W-space)."""
    b = int(n_bits)
    gs = int(group_size)
    qmax = float((1 << (b - 1)) - 1)
    with torch.no_grad():
        orig_shape = w_tensor.shape
        if use_h64 and w_tensor.ndim == 2 and (orig_shape[1] >= 64) and (orig_shape[1] % 64 == 0):
            ht = h64_t if h64_t is not None else torch.from_numpy(_H64_NP).to(w_tensor.device)
            wf = w_tensor.float()
            in_d = orig_shape[1]
            wr = torch.matmul(wf.reshape(orig_shape[0], in_d // 64, 64), ht.to(dtype=torch.float32)).reshape(-1)
            nw = int(wr.numel())
            pad = (gs - (nw % gs)) % gs
            wp = F.pad(wr, (0, pad)) if pad > 0 else wr
            grp = wp.reshape(-1, gs)
            sc = (grp.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
            q = torch.round(grp / sc).clamp(-qmax, qmax)
            deq_r = (q * sc).reshape(-1)[:nw].reshape(orig_shape[0], in_d // 64, 64)
            deq = torch.matmul(deq_r, ht.to(dtype=torch.float32)).reshape(orig_shape)
            w_tensor.copy_(deq.to(dtype=w_tensor.dtype))
            ns = int(grp.shape[0])
            return nw, ns
        flat = w_tensor.reshape(-1).float()
        nw = int(flat.numel())
        pad = (gs - (nw % gs)) % gs
        wp = F.pad(flat, (0, pad)) if pad > 0 else flat
        grp = wp.reshape(-1, gs)
        sc = (grp.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
        q = torch.round(grp / sc).clamp(-qmax, qmax)
        deq = (q * sc).reshape(-1)[:nw].reshape(orig_shape)
        w_tensor.copy_(deq.to(dtype=w_tensor.dtype))
        return nw, int(grp.shape[0])


def packed_bits_nbit(n_weights, n_bits, n_scales, scale_bits=8, header_bits=16):
    nw, nb, ns = int(n_weights), int(n_bits), int(n_scales)
    return nw * nb + ns * int(scale_bits) + int(header_bits)


def count_module_tiered_bits(module, tier1_names=(), bit_map=None, group_size=64):
    """Exact bit count supporting mixed {2, 4, 8} per-layer widths + biases."""
    gs = int(group_size)
    t1 = set(tier1_names)
    total_bits = 0
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nw = int(mod.weight.numel())
            ns = max(1, (nw + gs - 1) // gs)
            nb_bias = int(mod.bias.numel()) if mod.bias is not None else 0
            if bit_map is not None and name in bit_map:
                nb = int(bit_map[name])
            elif name in t1:
                nb = 8
            else:
                nb = 4
            total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
        elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and mod.weight is not None:
            total_bits += int(mod.weight.numel()) * 16 + (int(mod.bias.numel()) * 16 if mod.bias is not None else 0)
    return total_bits


def quantize_module_tiered_(module, tier1_names=(), bit_map=None, group_size=64, use_h64=True):
    """Quantize Conv2d/Linear weights with QuaRot H_64 + Tier-1 int8 / mixed {2,4,8}."""
    t1 = set(tier1_names)
    total_bits = 0
    h64_cache = {}
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if bit_map is not None and name in bit_map:
                nb = int(bit_map[name])
            elif name in t1:
                nb = 8
            else:
                nb = 4
            dev = mod.weight.device
            if dev not in h64_cache:
                h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
            nw, ns = quantize_weight_tensor_bits_(
                mod.weight.data, n_bits=nb, group_size=group_size, use_h64=use_h64, h64_t=h64_cache[dev]
            )
            nb_bias = int(mod.bias.numel()) if mod.bias is not None else 0
            total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
        elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and mod.weight is not None:
            total_bits += int(mod.weight.numel()) * 16 + (int(mod.bias.numel()) * 16 if mod.bias is not None else 0)
    return total_bits


def fisher_mixed_bit_select(module, optimizer, lam_bits=0.0, c_base=1.0, group_size=64, min_bits=2, max_bits=8):
    """T-D zero-extra-backward mixed-bitwidth selector reusing AdamW exp_avg_sq."""
    gs = int(group_size)
    c_eff = float(c_base) + max(0.0, float(lam_bits))
    # Normalize bit price to loss units via lightweight constant scale
    price_per_bit = 1e-7 * c_eff
    bit_map = {}
    choices = [b for b in (2, 4, 8) if min_bits <= b <= max_bits]
    for name, mod in module.named_modules():
        if not isinstance(mod, (nn.Conv2d, nn.Linear)):
            continue
        p = mod.weight
        st = optimizer.state.get(p, {}) if optimizer is not None else {}
        v = st.get("exp_avg_sq")
        if v is None:
            bit_map[name] = 4
            continue
        with torch.no_grad():
            flat_w = p.detach().float().reshape(-1)
            flat_f = v.detach().float().reshape(-1).clamp(min=0.0)
            nw = int(flat_w.numel())
            pad = (gs - (nw % gs)) % gs
            if pad > 0:
                flat_w = F.pad(flat_w, (0, pad))
                flat_f = F.pad(flat_f, (0, pad))
            grp_w = flat_w.reshape(-1, gs)
            grp_f = flat_f.reshape(-1, gs)
            max_abs = grp_w.abs().amax(dim=1)
            f_sum = grp_f.sum(dim=1)
            ns = int(grp_w.shape[0])
            best_b, best_obj = 4, float("inf")
            for b in choices:
                qmax = float((1 << (b - 1)) - 1)
                step = (2.0 * max_abs) / (2.0 * qmax)
                dist = float(((step * step) / 12.0 * f_sum).sum().item())
                bits = float(nw * b + ns * 8)
                obj = dist + price_per_bit * bits
                if obj < best_obj:
                    best_obj = obj
                    best_b = b
            bit_map[name] = best_b
    return bit_map


# =============================================================================
# 3. T-D: MINIMAL-CONSTRAINT SELF-ITERATING CONTROLLERS
# =============================================================================


class DualMirrorController:
    """Two-timescale exponentiated-gradient dual mirror descent with deadband.

    Adjusts (lam_dyn, lam_rew, lam_inv, alpha_ent, lam_bits) around irreducible
    constraint tolerances; never mutates Layer 2A red-lines.
    """

    def __init__(self, specs=None):
        default = {
            "lam_dyn": (1.0, 0.5, 3.0, 0.03, 0.05, 0.15, 0.02),
            "lam_rew": (1.0, 0.5, 2.0, 0.03, 0.05, 0.15, 0.35),
            "lam_inv": (1.0, 0.5, 2.0, 0.03, 0.05, 0.15, 0.15),
            "alpha_ent": (0.02, 5e-4, 0.5, 0.04, 0.05, 0.20, 0.5),
            "lam_bits": (0.0, 0.0, 10.0, 0.05, 0.02, 0.20, 0.90),
        }
        self.cfg = {}
        self.vals = {}
        self.history = {}
        src = default if specs is None else specs
        for k, (init, lo, hi, eta, hyst, dmax, tgt) in src.items():
            self.cfg[k] = {
                "lo": float(lo),
                "hi": float(hi),
                "eta": float(eta),
                "hyst": float(hyst),
                "dmax": float(dmax),
                "tgt": float(tgt),
            }
            self.vals[k] = float(init)
            self.history[k] = [float(init)]

    def get(self, name):
        return float(self.vals[name])

    def update_one(self, name, measured, is_lower_bound=False):
        c = self.cfg[name]
        tgt = c["tgt"]
        if is_lower_bound:
            rel_g = (tgt - float(measured)) / max(abs(tgt), 1e-4)
        else:
            rel_g = (float(measured) - tgt) / max(abs(tgt), 1e-4)
        h = c["hyst"]
        if rel_g > h:
            dg = rel_g - h
        elif rel_g < -h:
            dg = rel_g + h
        else:
            dg = 0.0
        dg = max(-c["dmax"], min(c["dmax"], dg))
        cur = max(c["lo"], 1e-8) if self.vals[name] <= 0.0 else self.vals[name]
        if c["lo"] == 0.0 and name == "lam_bits":
            # Additive mirror safeguard when lo == 0
            nxt = max(c["lo"], min(c["hi"], self.vals[name] + c["eta"] * dg))
        else:
            nxt = max(c["lo"], min(c["hi"], cur * math.exp(c["eta"] * dg)))
        self.vals[name] = float(nxt)
        self.history[name].append(float(nxt))
        return float(nxt)

    def snapshot(self):
        return {k: round(v, 5) for k, v in self.vals.items()}


class EndogenousGrowthGate:
    """T-C Loop A: LedgerJ.zone + PrimalDualAccuracyPressure Net2Wider trigger."""

    def __init__(self, ledger, pressure, h_eff=200_000.0):
        self.ledger = ledger
        self.pressure = pressure
        self.h_eff = float(h_eff)
        self.last_decision = {}

    def should_widen(self, b_lambda_certified, val_error, delta_nll_gain, cur_bits, next_bits, cap_bits):
        if b_lambda_certified <= 0.0:
            self.last_decision = {"grow": False, "zone": "DECOY_BLOCKED", "u_eff": 0.0}
            return False
        w_i = self.pressure.update(float(val_error))
        d_b_lam = max(0.0, float(delta_nll_gain) / math.log(2.0))
        edit_tax = max(0.0, float(next_bits) - float(cur_bits)) / max(1.0, self.h_eff)
        u_eff = self.pressure.effective_utility(d_b_lam, cost_scale=1.0) - edit_tax
        zone, grow = self.ledger.zone(u_eff, stored=False, tier="topology")
        fits = int(next_bits) <= int(cap_bits)
        ok = bool(grow and fits)
        self.last_decision = {
            "grow": ok,
            "zone": zone,
            "w_i": round(w_i, 4),
            "d_b_lam": round(d_b_lam, 5),
            "edit_tax": round(edit_tax, 5),
            "u_eff": round(u_eff, 5),
            "fits": fits,
        }
        return ok


class OnlineShiftDetector:
    """T-C Loop B: RestartSupermartingaleR Bernoulli e-variable shift detector."""

    def __init__(self, refute_bits=6.0, gamma=0.85, p_alt=0.50):
        self.r_det = RestartSupermartingaleR(refute_bits=float(refute_bits), gamma=float(gamma))
        self.r_det.register_stream("dyn_shift", price_bits=4.0)
        self.p_alt = float(p_alt)
        self.tau_z = None
        self.p0 = 0.05
        self.triggers = 0
        self.checks = 0

    def calibrate(self, baseline_mses, quantile=0.95):
        arr = np.asarray(baseline_mses, dtype=np.float64)
        self.tau_z = float(np.quantile(arr, quantile))
        k_exc = int(np.sum(arr > self.tau_z))
        self.p0 = float(np.clip((k_exc + 1.0) / (len(arr) + 2.0), 0.05, 0.25))
        return self.tau_z, self.p0

    def observe(self, current_mse):
        if self.tau_z is None:
            return False
        self.checks += 1
        exc = float(current_mse) > self.tau_z
        p_pred = self.p0 if exc else (1.0 - self.p0)
        p_alt = self.p_alt if exc else (1.0 - self.p_alt)
        self.r_det.observe_refute("dyn_shift", p_pred=p_pred, p_alt=p_alt)
        if bool(self.r_det.is_refuted("dyn_shift")):
            self.triggers += 1
            return True
        return False

    def mark_adapted(self, new_baseline_mses):
        self.r_det.mark_evicted("dyn_shift")
        return self.calibrate(new_baseline_mses)


class AdaptiveRIPrCalibrator:
    """T-D C1: Adaptive-length calibration stopping early once RIPr certifies or hits cap."""

    def __init__(self, chunk_bursts=6, burst_len=36, max_bursts=18):
        self.chunk_bursts = int(chunk_bursts)
        self.burst_len = int(burst_len)
        self.max_bursts = int(max_bursts)

    def run(self, collect_fn, firewall, seed=0):
        xs_all, ys_all, a_all, m_all, s_all = [], [], [], [], []
        done_bursts = 0
        last_rep = None
        while done_bursts < self.max_bursts:
            nb = min(self.chunk_bursts, self.max_bursts - done_bursts)
            xc, yc, ac, mc, sc = collect_fn(seed=seed + done_bursts * 17, n_bursts=nb, burst_len=self.burst_len)
            xs_all.append(xc)
            ys_all.append(yc)
            a_all.append(ac)
            m_all.append(mc)
            s_all.append(sc)
            done_bursts += nb
            last_rep = firewall.calibrate(
                np.concatenate(xs_all, axis=0),
                np.concatenate(ys_all, axis=0),
                np.concatenate(a_all, axis=0),
                np.concatenate(m_all, axis=0),
                np.concatenate(s_all, axis=0),
            )
            last_rep["adaptive_bursts"] = done_bursts
            last_rep["adaptive_transitions"] = int(sum(len(x) for x in xs_all))
            # Stop early as soon as active causal patch is certified
            if last_rep["n_certified_active"] >= 1:
                break
        return last_rep


# =============================================================================
# 4. T-B: FROZEN-ENCODER SIMNORM(8) INT4 LATENT REPLAY (109.7x COMPRESSION)
# =============================================================================


class FrozenSimNormLatentBuffer:
    """Compact uint4-packed SimNorm(8) simplex replay (zero scales, 0.0 drift).

    For z_dim=256 (32 groups of 8 on delta^7), stores 7 coords/group in [0, 15]
    (reconstructing 8th coord = 1 - sum), = 896 bits/frame vs 98,304 raw RGB (109.7x).
    """

    def __init__(self, capacity=150_000, z_dim=256, act_dim=1, simnorm_dim=8):
        self.capacity = int(capacity)
        self.z_dim = int(z_dim)
        self.simnorm_dim = int(simnorm_dim)
        self.n_groups = self.z_dim // self.simnorm_dim
        self.act_dim = int(act_dim)
        self.n_keep = self.n_groups * (self.simnorm_dim - 1)
        self.n_bytes = (self.n_keep + 1) // 2
        self.z_packed = np.zeros((self.capacity, self.n_bytes), dtype=np.uint8)
        self.actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.size = 0
        self.idx = 0

    def billed_bits(self):
        return self.size * (self.n_keep * 4 + self.act_dim * 32 + 32)

    @staticmethod
    def pack_simnorm(z_np, simnorm_dim=8):
        zf = np.asarray(z_np, dtype=np.float32).reshape(-1, simnorm_dim)
        q = np.clip(np.round(zf[:, :-1] * 15.0), 0, 15).astype(np.uint8).reshape(-1)
        if len(q) % 2 == 1:
            q = np.concatenate([q, np.zeros(1, dtype=np.uint8)])
        return (q[0::2] << 4) | q[1::2]

    @staticmethod
    def unpack_simnorm(packed_np, z_dim=256, simnorm_dim=8):
        n_groups = z_dim // simnorm_dim
        n_keep = n_groups * (simnorm_dim - 1)
        hi = (packed_np >> 4) & 0x0F
        lo = packed_np & 0x0F
        q = np.stack([hi, lo], axis=-1).reshape(*packed_np.shape[:-1], -1)[..., :n_keep]
        vals = q.astype(np.float32).reshape(*packed_np.shape[:-1], n_groups, simnorm_dim - 1) / 15.0
        last = np.clip(1.0 - vals.sum(axis=-1, keepdims=True), 0.0, 1.0)
        full = np.concatenate([vals, last], axis=-1)
        full /= np.maximum(full.sum(axis=-1, keepdims=True), 1e-8)
        return full.reshape(*packed_np.shape[:-1], z_dim)

    def add(self, z_vec, action, reward):
        self.z_packed[self.idx] = self.pack_simnorm(z_vec, self.simnorm_dim)
        self.actions[self.idx] = action
        self.rewards[self.idx] = float(reward)
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)


# =============================================================================
# 5. UNIFIED V5.4 BASE AGENT
# =============================================================================


class BaseV54Agent(BaseV53Agent):
    """Base shell for v5.4 tracks adding T-C / T-D controllers."""

    variant_name = "v54_base"

    def __init__(self, act_dim, device="cpu", b_core_bits=16_000_000, frame_stack=3, seed=0, group_size=64, use_duals=True):
        super().__init__(act_dim=act_dim, device=device, b_core_bits=b_core_bits, frame_stack=frame_stack, seed=seed, group_size=group_size)
        self.use_duals = bool(use_duals)
        self.duals = DualMirrorController()
        self.growth_gate = EndogenousGrowthGate(self.ledger, self.pressure)
        self.shift_detector = OnlineShiftDetector()
        self.step_count = 0
        self.last_z_std = 0.0
        self.last_act_std = 0.0
        self.last_q_std = 0.0
        self.frozen_banks = []
        self.frozen_bank_snaps = []
