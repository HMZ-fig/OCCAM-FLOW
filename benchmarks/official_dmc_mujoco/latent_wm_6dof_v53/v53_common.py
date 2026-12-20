"""OCCAM-FLOW v5.3 Shared Base Module (Strict Zero-GT, Layer 1/2A Read-Only).

Shared prefix for parallel exploration tracks v5.31 / v5.32 / v5.33.
Consumes ONLY raw 64x64x3 RGB frames, own actions a_t, and scalar rewards r_t.
"""
from collections import deque
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [str(_HERE)]
for _anc in _HERE.parents:
    if (_anc / "occam_flow").is_dir():
        _CANDIDATES.append(str(_anc))
    if (_anc / "occam_v3").is_dir():
        _CANDIDATES.append(str(_anc))
for _p in _CANDIDATES:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from occam_flow.layer1_axiom.axiom_core import (  # noqa: E402
        AtomicEdits,
        FlatBitPool,
        FlowRecord,
        LedgerJ,
        int4_packed_bits,
    )
    from occam_flow.layer2a_firewall.referee_probe import (  # noqa: E402
        RestartSupermartingaleR,
        assert_redlines_intact,
        snapshot_redlines,
        solve_ripr,
    )
except ImportError:
    try:
        from occam_v3.axiom_core import (  # noqa: E402
            AtomicEdits,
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
    except ImportError:
        from axiom_core import (  # noqa: E402
            AtomicEdits,
            FlatBitPool,
            FlowRecord,
            LedgerJ,
            int4_packed_bits,
        )
        from referee_probe import (  # noqa: E402
            RestartSupermartingaleR,
            assert_redlines_intact,
            snapshot_redlines,
            solve_ripr,
        )

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# =============================================================================
# 1. LAYER 2A / 2B SELF-CONTAINED UTILITIES
# =============================================================================


def _build_null_rivals_m4_y3():
    """Universal zero-GT null convex-hull rivals over M=4 (s, a) modes and Y=3 bins.

    Kills i.i.d. Noisy-TV, pure action-echo P(y|a), autonomous drift P(y|s),
    and all convex switching mixtures thereof.
    """
    rivals = []
    for y0 in range(3):
        for y1 in range(3):
            if y0 == y1:
                continue
            r_act = [
                [1.0 if y == (y0 if (m & 1) == 0 else y1) else 0.0 for y in range(3)]
                for m in range(4)
            ]
            rivals.append(r_act)
            r_st = [
                [1.0 if y == (y0 if (m >> 1) == 0 else y1) else 0.0 for y in range(3)]
                for m in range(4)
            ]
            rivals.append(r_st)
    return rivals


_NULL_RIVALS_M4_Y3 = _build_null_rivals_m4_y3()
_RIVALS_ACTION_ONLY_M4_Y3 = [
    r for i, r in enumerate(_NULL_RIVALS_M4_Y3) if (i % 2) == 0
]


def _deadband(diff, delta_hyst):
    d = float(diff)
    h = max(0.0, float(delta_hyst))
    if d > h:
        return d - h
    if d < -h:
        return d + h
    return 0.0


class PrimalDualAccuracyPressure:
    """Layer 2B dual demand multiplier w_i with deadband hysteresis.

    Strictly decoupled from Layer 2A: scales Layer 3 LedgerJ utility only and
    never touches solve_ripr or RestartSupermartingaleR red-lines.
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
        if not self.fixed_mode:
            nxt = self.w + self.eta_w * _deadband(float(error_t) - self.eps_target, self.delta_hyst)
            if nxt < self.w_min:
                nxt = self.w_min
            if self.clamp_w_max and nxt > self.w_max:
                nxt = self.w_max
            self.w = nxt
        self.history.append(self.w)
        return self.w

    def target_satisfied(self, error_t):
        return float(error_t) <= self.eps_target + self.delta_hyst

    def effective_utility(self, delta_b_lambda, cost_scale=1.0):
        db = max(0.0, float(delta_b_lambda))
        if db <= 0.0:
            return 0.0
        return self.w * db / max(1e-12, float(cost_scale))


class FixedShareOrganRouter:
    """Herbster-Warmuth fixed-share hedge over candidate organs."""

    def __init__(self, n_organs, eta=2.0, alpha=0.05):
        n = int(n_organs)
        if n < 1:
            raise ValueError("n_organs must be >= 1")
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.log_w = np.full(n, -math.log(n), dtype=np.float64)

    def weights(self):
        lw = self.log_w - np.max(self.log_w)
        w = np.exp(lw)
        return w / np.sum(w)

    def update(self, losses):
        loss_arr = np.asarray(losses, dtype=np.float64)
        if loss_arr.shape != self.log_w.shape:
            raise ValueError(f"Expected {self.log_w.shape} losses, got {loss_arr.shape}")
        n = len(self.log_w)
        if n == 1:
            self.log_w[:] = 0.0
            return self.weights()
        lw = self.log_w - self.eta * loss_arr
        lw = lw - np.max(lw)
        v = np.exp(lw)
        v = v / np.sum(v)
        pool = self.alpha / n
        w_next = (1.0 - self.alpha) * v + pool
        w_next = np.maximum(w_next, 1e-15)
        self.log_w = np.log(w_next)
        return self.weights()

    def add_organ(self):
        cur = self.weights()
        n_new = len(cur) + 1
        share = 1.0 / n_new
        w_new = np.concatenate([(1.0 - share) * cur, np.array([share], dtype=np.float64)])
        self.log_w = np.log(np.maximum(w_new, 1e-15))
        return self.weights()


class PatchRIPrFirewall:
    """Layer 2A zero-GT 8x8 patch causal firewall built on solve_ripr & R."""

    def __init__(
        self,
        grid_size=8,
        static_p75_thresh=0.008,
        gate1_price_bits=4.5,
        gate2_price_bits=3.5,
        refute_bits=6.0,
        gamma=0.85,
    ):
        self.grid_size = int(grid_size)
        self.n_patches = self.grid_size * self.grid_size
        self.static_p75_thresh = float(static_p75_thresh)
        self.gate1_price_bits = float(gate1_price_bits)
        self.gate2_price_bits = float(gate2_price_bits)
        self.refute_bits = float(refute_bits)
        self.gamma = float(gamma)
        self.mask_8x8 = np.ones((self.grid_size, self.grid_size), dtype=np.float32)
        self.b_lambda_certified = 0.0
        self.certified_active_patches = []
        self.static_landmark_patches = []
        self.quarantined_patches = []
        self.patch_stats = []
        self.redlines_verified = False

    @staticmethod
    def _to_patches(frames):
        n = frames.shape[0]
        return (
            frames.reshape(n, 8, 8, 8, 8, 3)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(n, 64, 192)
        )

    def calibrate(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        """Certify causal 8x8 patch mask strictly from raw transition streams."""
        xs = np.asarray(frames_cur, dtype=np.float32)
        ys = np.asarray(frames_next, dtype=np.float32)
        acts = np.asarray(actions, dtype=np.float32)
        modes = np.asarray(ctrl_modes, dtype=np.int64)
        sw = np.asarray(switch_flags, dtype=np.int64)
        n = len(xs)
        px = self._to_patches(xs)
        py = self._to_patches(ys)
        sw_idx = np.where(sw == 1)[0]
        if len(sw_idx) < 20:
            sw_idx = np.where(modes == 1)[0]

        mask = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        cert_active, stat_land, quar = [], [], []
        stats, b_vals = [], []

        ref_master = RestartSupermartingaleR(
            refute_bits=self.refute_bits, gamma=self.gamma
        )
        snap = snapshot_redlines(referee_r=ref_master)

        for pid in range(self.n_patches):
            r_idx, c_idx = divmod(pid, self.grid_size)
            dp = py[:, pid, :] - px[:, pid, :]
            eng = np.sqrt(np.mean(dp * dp, axis=1))
            p75_e = float(np.percentile(eng, 75))
            if p75_e < self.static_p75_thresh:
                stat_land.append(pid)
                stats.append(
                    {"pid": pid, "status": "STATIC_LANDMARK", "b1": 0.0, "b2": 0.0, "p75": p75_e}
                )
                continue

            # Gate 1: State-continuity RIPr vs action-only + i.i.d. null hull
            xp_c = px[sw_idx, pid, :]
            yp_c = py[sw_idx, pid, :]
            ac_c = acts[sw_idx]
            nc1 = max(10, len(sw_idx) // 2)
            xc, yc, ac = xp_c[:nc1], yp_c[:nc1], ac_c[:nc1]
            xe, ye, ae = xp_c[nc1:], yp_c[nc1:], ac_c[nc1:]

            ym, ys_sd = yc.mean(0), yc.std(0) + 1e-4
            am, as_sd = ac.mean(0), ac.std(0) + 1e-4
            ycn, xcn, acn = (yc - ym) / ys_sd, (xc - ym) / ys_sd, (ac - am) / as_sd
            _, _, vt = np.linalg.svd(ycn, full_matrices=False)
            vy = vt[0]
            sc1, yc1 = xcn @ vy, ycn @ vy
            va = (acn.T @ yc1) / max(1, len(acn))
            va_norm = float(np.linalg.norm(va))
            va = va / va_norm if va_norm > 1e-9 else np.ones(acn.shape[1], dtype=np.float32) / math.sqrt(acn.shape[1])
            ac1 = acn @ va

            sm, amed = float(np.median(sc1)), float(np.median(ac1))
            q1, q2 = np.quantile(yc1, [1.0 / 3.0, 2.0 / 3.0])
            mc1 = ((sc1 > sm).astype(np.int64) << 1) | (ac1 > amed).astype(np.int64)
            yb1 = np.where(yc1 <= q1, 0, np.where(yc1 <= q2, 1, 2))
            cnt1 = np.full((4, 3), 0.25, dtype=np.float64)
            mcnt1 = np.zeros(4, dtype=np.float64)
            for m_v, y_v in zip(mc1, yb1):
                cnt1[m_v, y_v] += 1.0
                mcnt1[m_v] += 1.0
            q1m = (cnt1 / cnt1.sum(axis=1, keepdims=True)).tolist()
            l1m = ((mcnt1 + 1.0) / (mcnt1.sum() + 4.0)).tolist()

            rid1 = f"p{pid}_g1"
            res1 = ref_master.register_channel(
                rid1,
                q1m,
                price_bits=self.gate1_price_bits,
                lam=l1m,
                rivals=_RIVALS_ACTION_ONLY_M4_Y3,
                include_indep=True,
            )
            se1 = ((xe - ym) / ys_sd) @ vy
            ye1 = ((ye - ym) / ys_sd) @ vy
            ae1 = ((ae - am) / as_sd) @ va
            me1 = ((se1 > sm).astype(np.int64) << 1) | (ae1 > amed).astype(np.int64)
            ybe1 = np.where(ye1 <= q1, 0, np.where(ye1 <= q2, 1, 2))
            for m_v, y_v in zip(me1, ybe1):
                ref_master.observe_channel(rid1, int(m_v), int(y_v), active=False)
            ok1 = bool(ref_master.is_certified(rid1)) and (res1.dual_bits > 1e-4)

            # Gate 2: Controlled-vs-hold motion energy RIPr
            nc2 = max(12, n // 2)
            ec, mc2 = eng[:nc2], modes[:nc2]
            ee, me2 = eng[nc2:], modes[nc2:]
            t1, t2 = np.quantile(ec, [1.0 / 3.0, 2.0 / 3.0])
            ctrl_m = float(ec[mc2 == 1].mean()) if np.any(mc2 == 1) else 0.0
            hold_m = float(ec[mc2 == 0].mean()) if np.any(mc2 == 0) else 0.0
            yb2c = np.where(ec <= t1, 0, np.where(ec <= t2, 1, 2))
            cnt2 = np.full((2, 3), 0.25, dtype=np.float64)
            mcnt2 = np.zeros(2, dtype=np.float64)
            for m_v, y_v in zip(mc2, yb2c):
                cnt2[m_v, y_v] += 1.0
                mcnt2[m_v] += 1.0
            q2m = (cnt2 / cnt2.sum(axis=1, keepdims=True)).tolist()
            l2m = ((mcnt2 + 1.0) / (mcnt2.sum() + 2.0)).tolist()

            rid2 = f"p{pid}_g2"
            res2 = ref_master.register_channel(
                rid2,
                q2m,
                price_bits=self.gate2_price_bits,
                lam=l2m,
                include_indep=True,
            )
            yb2e = np.where(ee <= t1, 0, np.where(ee <= t2, 1, 2))
            for m_v, y_v in zip(me2, yb2e):
                ref_master.observe_channel(rid2, int(m_v), int(y_v), active=False)
            ok2 = (
                bool(ref_master.is_certified(rid2))
                and (res2.dual_bits > 1e-4)
                and (ctrl_m > hold_m * 1.1)
            )
            if ok1 and ok2:
                mask[r_idx, c_idx] = 1.0
                cert_active.append(pid)
                b_vals.append(min(float(res1.dual_bits), float(res2.dual_bits)))
                stats.append(
                    {"pid": pid, "status": "CERTIFIED_ACTIVE", "b1": float(res1.dual_bits), "b2": float(res2.dual_bits), "p75": p75_e}
                )
            else:
                quar.append(pid)
                stats.append(
                    {"pid": pid, "status": "QUARANTINED", "b1": float(res1.dual_bits), "b2": float(res2.dual_bits), "ok1": ok1, "ok2": ok2, "p75": p75_e}
                )

        # Sparse-scene fallback: handles thin arms while refusing full-frame noise
        scene_b = 0.0
        if len(cert_active) == 0 and len(stat_land) > 0:
            dp_s = py[:, stat_land, :] - px[:, stat_land, :]
            eng_s = np.sqrt(np.mean(dp_s * dp_s, axis=(1, 2)))
            if float(np.max(eng_s)) >= 0.002:
                nc_s = max(12, n // 2)
                ec_s, mc_s = eng_s[:nc_s], modes[:nc_s]
                ee_s, me_s = eng_s[nc_s:], modes[nc_s:]
                cm_s = float(ec_s[mc_s == 1].mean()) if np.any(mc_s == 1) else 0.0
                hm_s = float(ec_s[mc_s == 0].mean()) if np.any(mc_s == 0) else 0.0
                t1_s, t2_s = np.quantile(ec_s, [1.0 / 3.0, 2.0 / 3.0])
                yc_s = np.where(ec_s <= t1_s, 0, np.where(ec_s <= t2_s, 1, 2))
                cnt_s = np.full((2, 3), 0.25, dtype=np.float64)
                mcnt_s = np.zeros(2, dtype=np.float64)
                for m_v, y_v in zip(mc_s, yc_s):
                    cnt_s[m_v, y_v] += 1.0
                    mcnt_s[m_v] += 1.0
                qs_m = (cnt_s / cnt_s.sum(axis=1, keepdims=True)).tolist()
                ls_m = ((mcnt_s + 1.0) / (mcnt_s.sum() + 2.0)).tolist()
                res_s = ref_master.register_channel(
                    "scene_sparse", qs_m, price_bits=self.gate2_price_bits, lam=ls_m, include_indep=True
                )
                ye_s = np.where(ee_s <= t1_s, 0, np.where(ee_s <= t2_s, 1, 2))
                for m_v, y_v in zip(me_s, ye_s):
                    ref_master.observe_channel("scene_sparse", int(m_v), int(y_v), active=False)
                if bool(ref_master.is_certified("scene_sparse")) and (res_s.dual_bits > 1e-4) and (cm_s > hm_s * 1.15):
                    scene_b = float(res_s.dual_bits)

        assert_redlines_intact(snap, referee_r=ref_master)
        self.redlines_verified = True

        if len(cert_active) >= 1 or scene_b > 0.0:
            for pid in stat_land:
                r_idx, c_idx = divmod(pid, self.grid_size)
                mask[r_idx, c_idx] = 1.0
            self.b_lambda_certified = float(np.mean(b_vals)) if b_vals else scene_b
        else:
            mask.fill(0.0)
            self.b_lambda_certified = 0.0
            quar = list(range(self.n_patches))
            stat_land = []

        self.mask_8x8 = mask
        self.certified_active_patches = cert_active
        self.static_landmark_patches = stat_land
        self.quarantined_patches = quar
        self.patch_stats = stats
        return {
            "n_certified_active": len(cert_active),
            "n_static_landmark": len(stat_land),
            "n_kept_total": int(mask.sum()),
            "n_quarantined": len(quar),
            "b_lambda_certified": self.b_lambda_certified,
            "redlines_verified": self.redlines_verified,
            "mask_8x8": mask.tolist(),
        }


# =============================================================================
# 2. GPU-NATIVE AXIOM-COMPLIANT NEURAL PRIMITIVES
# =============================================================================


def mask_frames_gpu(frames, mask_8x8_t, dtype=None):
    """Apply certified 8x8 causal mask on GPU and scale uint8 frames to [0, 1]."""
    out_dt = dtype if dtype is not None else torch.float32
    x = frames.to(dtype=out_dt) * (1.0 / 255.0) if frames.dtype == torch.uint8 else frames.to(dtype=out_dt)
    if mask_8x8_t is None:
        return x
    m = mask_8x8_t.to(device=x.device, dtype=x.dtype)
    m64 = m.repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
    while m64.ndim < x.ndim:
        m64 = m64.unsqueeze(0)
    return x * m64


class RandomShiftAug(nn.Module):
    """GPU replicate-pad + random +-pad pixel shift augmentation."""

    def __init__(self, pad=4):
        super().__init__()
        self.pad = int(pad)

    def _sample_grid(self, batch_size, h, w, device, dtype):
        pad = self.pad
        h_pad, w_pad = h + 2 * pad, w + 2 * pad
        eps_x = 1.0 / w_pad
        eps_y = 1.0 / h_pad
        arange_y = torch.linspace(-1.0 + eps_y, 1.0 - eps_y, h_pad, device=device, dtype=dtype)[:h]
        arange_x = torch.linspace(-1.0 + eps_x, 1.0 - eps_x, w_pad, device=device, dtype=dtype)[:w]
        gy, gx = torch.meshgrid(arange_y, arange_x, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(batch_size, -1, -1, -1)
        shift_x = torch.randint(0, 2 * pad + 1, (batch_size, 1, 1, 1), device=device, dtype=dtype) * (2.0 / w_pad)
        shift_y = torch.randint(0, 2 * pad + 1, (batch_size, 1, 1, 1), device=device, dtype=dtype) * (2.0 / h_pad)
        shift = torch.cat([shift_x, shift_y], dim=-1)
        return base_grid + shift

    def forward(self, x):
        if self.pad <= 0:
            return x
        n, _, h, w = x.shape
        x_pad = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        grid = self._sample_grid(n, h, w, x.device, x.dtype)
        return F.grid_sample(x_pad, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def shift_seq(self, x_seq):
        """Apply one consistent spatial shift per trajectory in (B, T, C, H, W)."""
        if self.pad <= 0:
            return x_seq
        b, t, c, h, w = x_seq.shape
        flat = x_seq.reshape(b * t, c, h, w)
        flat_pad = F.pad(flat, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        grid = self._sample_grid(b, h, w, x_seq.device, x_seq.dtype)
        grid = grid.unsqueeze(1).expand(b, t, h, w, 2).reshape(b * t, h, w, 2)
        out = F.grid_sample(flat_pad, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return out.reshape(b, t, c, h, w)


class SimNorm(nn.Module):
    """Independent-group simplicial normalization (lossless under Net2Wider)."""

    def __init__(self, simnorm_dim=8):
        super().__init__()
        self.dim = int(simnorm_dim)

    def forward(self, x):
        shp = x.shape
        if shp[-1] % self.dim != 0:
            raise ValueError(f"Last dim {shp[-1]} not divisible by simnorm_dim={self.dim}")
        return F.softmax(x.reshape(*shp[:-1], -1, self.dim), dim=-1).reshape(*shp)


class GroupedNormAct(nn.Module):
    """GroupNorm (fixed group size) + Mish/SiLU for exact lossless Net2Wider."""

    def __init__(self, dim, group_size=64, act="mish"):
        super().__init__()
        self.dim = int(dim)
        self.group_size = int(group_size)
        if self.dim % self.group_size != 0:
            n_groups = 1
        else:
            n_groups = max(1, self.dim // self.group_size)
        self.norm = nn.GroupNorm(n_groups, self.dim)
        self.act_name = str(act).lower()
        self.act = nn.Mish() if self.act_name == "mish" else nn.SiLU()

    def forward(self, x):
        if x.ndim == 2:
            return self.act(self.norm(x))
        orig = x.shape
        y = self.norm(x.reshape(-1, orig[-1])).reshape(orig)
        return self.act(y)


class TwoHotSymLog(nn.Module):
    """Distributional two-hot encoding in symlog space."""

    def __init__(self, num_bins=101, vmin=-10.0, vmax=10.0):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.delta = (self.vmax - self.vmin) / float(self.num_bins - 1)
        self.register_buffer("bins", torch.linspace(self.vmin, self.vmax, self.num_bins))

    @staticmethod
    def symlog(x):
        return torch.sign(x) * torch.log1p(torch.abs(x))

    @staticmethod
    def symexp(x):
        return torch.sign(x) * torch.expm1(torch.abs(x))

    def encode_two_hot(self, target):
        y = self.symlog(target).clamp(self.vmin, self.vmax)
        pos = (y - self.vmin) / self.delta
        lo = pos.floor().long().clamp(0, self.num_bins - 1)
        hi = (lo + 1).clamp(0, self.num_bins - 1)
        w_hi = (pos - lo.to(pos.dtype)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        out = torch.zeros(*target.shape, self.num_bins, device=target.device, dtype=pos.dtype)
        out.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return out

    def decode(self, logits):
        probs = F.softmax(logits.float(), dim=-1)
        val = torch.sum(probs * self.bins.to(device=logits.device, dtype=torch.float32), dim=-1)
        return self.symexp(val)

    def soft_ce(self, logits, target):
        tgt_p = self.encode_two_hot(target.float().detach())
        log_p = F.log_softmax(logits.float(), dim=-1)
        return -torch.sum(tgt_p * log_p, dim=-1)


class RunningScale:
    """EMA P95-P5 return/value scale normalizer for policy gradients."""

    def __init__(self, tau=0.01, min_scale=1.0):
        self.tau = float(tau)
        self.min_scale = float(min_scale)
        self.value = float(min_scale)
        self._initialized = False

    def update(self, x):
        with torch.no_grad():
            xf = x.detach().float().reshape(-1)
            if xf.numel() < 2:
                return self.value
            q = torch.quantile(xf, torch.tensor([0.05, 0.95], device=xf.device, dtype=torch.float32))
            span = float((q[1] - q[0]).clamp(min=self.min_scale).item())
            if not self._initialized:
                self.value = span
                self._initialized = True
            else:
                self.value = (1.0 - self.tau) * self.value + self.tau * span
            self.value = max(self.min_scale, self.value)
        return self.value

    def __call__(self, x):
        return x / max(self.min_scale, self.value)


class OrthogonalVisualResidual(nn.Module):
    """Compact zero-init residual visual encoder branch E_res(x) for transfer."""

    def __init__(self, in_ch=9, out_dim=256, width=32):
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_dim = int(out_dim)
        self.width = int(width)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_ch, self.width, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.width, self.width, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.width, self.width * 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.width * 2, self.width * 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Linear(self.width * 2 * 16, self.out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            f = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            return self.head(f).reshape(b, t, self.out_dim)
        f = self.conv(x).reshape(x.shape[0], -1)
        return self.head(f)


class ResidualShiftDynamics(nn.Module):
    """Zero-init 2-layer Mish MLP residual dynamics corrector D_res."""

    def __init__(self, in_dim, out_dim, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden))
        self.act1 = nn.Mish()
        self.fc2 = nn.Linear(int(hidden), int(hidden))
        self.act2 = nn.Mish()
        self.head = nn.Linear(int(hidden), int(out_dim))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.act2(self.fc2(self.act1(self.fc1(x)))))


# =============================================================================
# 3. EXACT LOSSLESS NET2WIDER HELPERS
# =============================================================================


def widen_linear_out(old_lin, new_out, zero_init=False):
    """Expand nn.Linear out_features preserving old_out rows identically."""
    old_out, in_f = old_lin.out_features, old_lin.in_features
    if new_out < old_out:
        raise ValueError(f"new_out={new_out} < old_out={old_out}")
    has_bias = old_lin.bias is not None
    new_lin = nn.Linear(in_f, int(new_out), bias=has_bias).to(
        device=old_lin.weight.device, dtype=old_lin.weight.dtype
    )
    with torch.no_grad():
        if new_out > old_out:
            if zero_init:
                nn.init.zeros_(new_lin.weight[old_out:])
            else:
                nn.init.kaiming_uniform_(new_lin.weight[old_out:], a=math.sqrt(5))
                new_lin.weight[old_out:].mul_(0.1)
            if has_bias:
                nn.init.zeros_(new_lin.bias[old_out:])
        new_lin.weight[:old_out].copy_(old_lin.weight)
        if has_bias:
            new_lin.bias[:old_out].copy_(old_lin.bias)
    return new_lin


def widen_linear_in(old_lin, new_in, zero_init=True):
    """Expand nn.Linear in_features with zero outgoing columns on new slice."""
    out_f, old_in = old_lin.out_features, old_lin.in_features
    if new_in < old_in:
        raise ValueError(f"new_in={new_in} < old_in={old_in}")
    has_bias = old_lin.bias is not None
    new_lin = nn.Linear(int(new_in), out_f, bias=has_bias).to(
        device=old_lin.weight.device, dtype=old_lin.weight.dtype
    )
    with torch.no_grad():
        if new_in > old_in:
            if zero_init:
                nn.init.zeros_(new_lin.weight[:, old_in:])
            else:
                nn.init.kaiming_uniform_(new_lin.weight[:, old_in:], a=math.sqrt(5))
                new_lin.weight[:, old_in:].mul_(0.1)
        new_lin.weight[:, :old_in].copy_(old_lin.weight)
        if has_bias:
            new_lin.bias.copy_(old_lin.bias)
    return new_lin


def widen_grouped_norm(old_gn, new_dim):
    """Expand GroupedNormAct keeping existing group statistics identical."""
    old_dim = old_gn.dim
    gs = old_gn.group_size
    if new_dim < old_dim:
        raise ValueError(f"new_dim={new_dim} < old_dim={old_dim}")
    if (old_dim % gs != 0) or (new_dim % gs != 0):
        raise ValueError(f"Lossless GroupNorm widen requires multiples of group_size={gs}")
    new_gn = GroupedNormAct(int(new_dim), group_size=gs, act=old_gn.act_name).to(
        device=old_gn.norm.weight.device, dtype=old_gn.norm.weight.dtype
    )
    with torch.no_grad():
        new_gn.norm.weight[:old_dim].copy_(old_gn.norm.weight)
        new_gn.norm.bias[:old_dim].copy_(old_gn.norm.bias)
        if new_dim > old_dim:
            new_gn.norm.weight[old_dim:].fill_(1.0)
            new_gn.norm.bias[old_dim:].zero_()
    return new_gn


# =============================================================================
# 4. HIGH-THROUGHPUT UINT8 REPLAY BUFFER & FRAME STACKER
# =============================================================================


class FrameStacker:
    """Rolling k-frame (3*k, 64, 64) uint8 stacker."""

    def __init__(self, k=3):
        self.k = int(k)
        self._frames = deque(maxlen=self.k)

    def reset(self, frame_u8):
        self._frames.clear()
        for _ in range(self.k):
            self._frames.append(frame_u8)
        return np.concatenate(list(self._frames), axis=0)

    def append(self, frame_u8):
        self._frames.append(frame_u8)
        return np.concatenate(list(self._frames), axis=0)


class Uint8ReplayBuffer:
    """Contiguous uint8 ring buffer (VRAM-resident on CUDA) with episode-safe sampling."""

    def __init__(self, capacity=150_000, frame_stack=3, act_dim=1, buffer_device="auto"):
        self.capacity = int(capacity)
        self.frame_stack = int(frame_stack)
        self.act_dim = int(act_dim)
        if buffer_device == "auto":
            use_cuda = False
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = self.capacity * 3 * 64 * 64
                use_cuda = need_b <= int(free_b * 0.45)
            self.buf_dev = torch.device("cuda" if use_cuda else "cpu")
        else:
            self.buf_dev = torch.device(buffer_device)
        self.use_torch_buf = self.buf_dev.type == "cuda"

        if self.use_torch_buf:
            self.frames = torch.empty((self.capacity, 3, 64, 64), dtype=torch.uint8, device=self.buf_dev)
            self.actions = torch.zeros((self.capacity, self.act_dim), dtype=torch.float32, device=self.buf_dev)
            self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=self.buf_dev)
            self.ep_ids = torch.full((self.capacity,), -1, dtype=torch.int32, device=self.buf_dev)
            self.dones = torch.zeros((self.capacity,), dtype=torch.bool, device=self.buf_dev)
        else:
            self.frames = np.empty((self.capacity, 3, 64, 64), dtype=np.uint8)
            self.actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
            self.rewards = np.zeros((self.capacity,), dtype=np.float32)
            self.ep_ids = np.full((self.capacity,), -1, dtype=np.int32)
            self.dones = np.zeros((self.capacity,), dtype=np.bool_)
        self.idx = 0
        self.size = 0
        self.cur_ep = 0
        self.total_transitions = 0

    def __len__(self):
        return self.total_transitions

    def add_episode_start(self, frame_u8):
        self.cur_ep += 1
        if self.use_torch_buf:
            self.frames[self.idx].copy_(torch.from_numpy(frame_u8), non_blocking=True)
            self.actions[self.idx].zero_()
            self.rewards[self.idx] = 0.0
            self.ep_ids[self.idx] = self.cur_ep
            self.dones[self.idx] = False
        else:
            self.frames[self.idx] = frame_u8
            self.actions[self.idx] = 0.0
            self.rewards[self.idx] = 0.0
            self.ep_ids[self.idx] = self.cur_ep
            self.dones[self.idx] = False
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(self, next_frame_u8, action, reward, done=False):
        prev_idx = (self.idx - 1) % self.capacity
        if self.use_torch_buf:
            self.actions[prev_idx].copy_(torch.as_tensor(action, dtype=torch.float32), non_blocking=True)
            self.rewards[prev_idx] = float(reward)
            self.dones[prev_idx] = bool(done)

            self.frames[self.idx].copy_(torch.from_numpy(next_frame_u8), non_blocking=True)
            self.actions[self.idx].zero_()
            self.rewards[self.idx] = 0.0
            self.ep_ids[self.idx] = self.cur_ep
            self.dones[self.idx] = False
        else:
            self.actions[prev_idx] = action
            self.rewards[prev_idx] = float(reward)
            self.dones[prev_idx] = bool(done)

            self.frames[self.idx] = next_frame_u8
            self.actions[self.idx] = 0.0
            self.rewards[self.idx] = 0.0
            self.ep_ids[self.idx] = self.cur_ep
            self.dones[self.idx] = False
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total_transitions += 1

    def _sample_sequences_cuda(self, b, h, dev):
        bd = self.buf_dev
        cap = self.capacity
        full = self.size == cap
        write_ptr = self.idx
        k_back = self.frame_stack - 1
        max_hi = self.size - (h + 1)
        if max_hi < 1:
            raise RuntimeError("Insufficient frames for requested horizon")

        starts = torch.empty(b, dtype=torch.long, device=bd)
        filled = 0
        d_offsets = torch.arange(h, dtype=torch.long, device=bd).unsqueeze(0)
        attempts = 0
        while filled < b and attempts < 200:
            attempts += 1
            need = b - filled
            draw = need * 4 + 16
            if full:
                cand = torch.randint(0, cap, (draw,), dtype=torch.long, device=bd)
                end_pos = (cand + h) % cap
                if write_ptr == 0:
                    ok_ring = (cand + h) < cap
                else:
                    ok_ring = ((write_ptr - cand) % cap) > h
                ok_lookback = ((cand - write_ptr) % cap) >= k_back
                ok = ok_ring & ok_lookback
            else:
                cand = torch.randint(0, max_hi, (draw,), dtype=torch.long, device=bd)
                end_pos = cand + h
                ok = torch.ones(draw, dtype=torch.bool, device=bd)

            ep_start = self.ep_ids[cand]
            ep_end = self.ep_ids[end_pos]
            ok &= (ep_start > 0) & (ep_start == ep_end)
            if ok.any():
                c_ok = cand[ok]
                seq_idx = (c_ok.unsqueeze(1) + d_offsets) % cap
                no_done = ~self.dones[seq_idx].any(dim=1)
                valid = c_ok[no_done]
                take = min(need, int(valid.numel()))
                if take > 0:
                    starts[filled : filled + take] = valid[:take]
                    filled += take

        if filled < b:
            if filled == 0:
                raise RuntimeError("No valid episode sequences found in replay buffer")
            idx_rep = torch.arange(b, device=bd) % filled
            starts = starts[idx_rep]

        # Unique frame indices (B, H + K): 2x less gather traffic than stacked copies
        u_off = torch.arange(-k_back, h + 1, dtype=torch.long, device=bd).unsqueeze(0)
        u_idx = (starts.unsqueeze(1) + u_off) % cap  # (B, H + K)
        ep_ref = self.ep_ids[starts].unsqueeze(1)
        same_ep = self.ep_ids[u_idx] == ep_ref
        if full:
            dist_from_ptr = (starts.unsqueeze(1) + u_off - write_ptr) % cap
            # Check valid relative to write_ptr for lookback slots
            look_mask = torch.arange(h + k_back + 1, dtype=torch.long, device=bd).unsqueeze(0)
            same_ep &= ((starts.unsqueeze(1) - write_ptr) % cap) >= (k_back - look_mask).clamp(min=0)
        else:
            same_ep &= (starts.unsqueeze(1) + u_off) >= 0

        # Clamp out-of-episode lookback slots forward to episode start frame
        base_start = starts.unsqueeze(1).expand_as(u_idx)
        clamped_idx = torch.where(same_ep, u_idx, base_start)
        for j in range(k_back - 1, -1, -1):
            clamped_idx[:, j] = torch.where(same_ep[:, j], u_idx[:, j], clamped_idx[:, j + 1])

        u_frames = self.frames[clamped_idx]  # (B, H + K, 3, 64, 64) uint8 directly in VRAM
        # Build (B, H + 1, 3 * K, 64, 64) stack views without redundant PCIe copy
        obs_t = torch.cat([u_frames[:, j : j + h + 1] for j in range(self.frame_stack)], dim=2)
        act_idx = (starts.unsqueeze(1) + d_offsets) % cap
        act_t = self.actions[act_idx]
        rew_t = self.rewards[act_idx]
        if dev != bd:
            return obs_t.to(dev), act_t.to(dev), rew_t.to(dev)
        return obs_t, act_t, rew_t

    def sample_sequences(self, batch_size, horizon, device):
        """Return (obs_u8 [B,H+1,3*K,64,64], acts [B,H,A], rews [B,H]) on device."""
        b = int(batch_size)
        h = int(horizon)
        if self.size < h + 2:
            raise RuntimeError(f"Buffer too small: size={self.size}, horizon={h}")
        dev = torch.device(device)
        if self.use_torch_buf:
            return self._sample_sequences_cuda(b, h, dev)

        starts = np.empty(b, dtype=np.int64)
        filled = 0
        cap = self.capacity
        full = self.size == cap
        write_ptr = self.idx
        k_back = self.frame_stack - 1

        max_hi = self.size - (h + 1)
        if max_hi < 1:
            raise RuntimeError("Insufficient frames for requested horizon")

        attempts = 0
        while filled < b and attempts < 200:
            attempts += 1
            need = b - filled
            draw = need * 4 + 16
            if full:
                cand = np.random.randint(0, cap, size=draw, dtype=np.int64)
                end_pos = (cand + h) % cap
                if write_ptr == 0:
                    ok_ring = (cand + h) < cap
                else:
                    dist_to_ptr = (write_ptr - cand) % cap
                    ok_ring = dist_to_ptr > h
                dist_from_ptr = (cand - write_ptr) % cap
                ok_lookback = dist_from_ptr >= k_back
                ok = ok_ring & ok_lookback
            else:
                cand = np.random.randint(0, max_hi, size=draw, dtype=np.int64)
                end_pos = cand + h
                ok = np.ones(draw, dtype=np.bool_)

            ep_start = self.ep_ids[cand]
            ep_end = self.ep_ids[end_pos]
            ok &= (ep_start > 0) & (ep_start == ep_end)
            if np.any(ok):
                d_offsets = np.arange(h, dtype=np.int64)[None, :]
                seq_idx = (cand[ok, None] + d_offsets) % cap
                no_done = ~np.any(self.dones[seq_idx], axis=1)
                valid = cand[ok][no_done]
                take = min(need, len(valid))
                if take > 0:
                    starts[filled : filled + take] = valid[:take]
                    filled += take

        if filled < b:
            if filled == 0:
                raise RuntimeError("No valid episode sequences found in replay buffer")
            reps = np.resize(starts[:filled], b)
            starts[:] = reps

        # Gather ONLY unique frames (B, H + K, 3, 64, 64) and stack on target device!
        u_off = np.arange(-k_back, h + 1, dtype=np.int64)[None, :]
        u_idx = (starts[:, None] + u_off) % cap
        ep_ref = self.ep_ids[starts][:, None]
        same_ep = self.ep_ids[u_idx] == ep_ref
        if full:
            look_mask = np.arange(h + k_back + 1, dtype=np.int64)[None, :]
            same_ep &= ((starts[:, None] - write_ptr) % cap) >= np.maximum(0, k_back - look_mask)
        else:
            same_ep &= (starts[:, None] + u_off) >= 0

        base_start = np.broadcast_to(starts[:, None], u_idx.shape)
        clamped_idx = np.where(same_ep, u_idx, base_start).copy()
        for j in range(k_back - 1, -1, -1):
            clamped_idx[:, j] = np.where(same_ep[:, j], u_idx[:, j], clamped_idx[:, j + 1])

        u_frames_np = self.frames[clamped_idx]  # (B, H + K, 3, 64, 64)
        act_idx = (starts[:, None] + np.arange(h, dtype=np.int64)[None, :]) % cap
        act_np = self.actions[act_idx]
        rew_np = self.rewards[act_idx]

        nb = dev.type == "cuda"
        u_frames_t = torch.from_numpy(u_frames_np).to(device=dev, non_blocking=nb)
        obs_t = torch.cat([u_frames_t[:, j : j + h + 1] for j in range(self.frame_stack)], dim=2)
        act_t = torch.from_numpy(act_np).to(device=dev, non_blocking=nb)
        rew_t = torch.from_numpy(rew_np).to(device=dev, non_blocking=nb)
        return obs_t, act_t, rew_t


def get_amp_dtype(device):
    """Select native Tensor Core dtype: bf16 on Ampere+, fp16 on Turing/T4."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability(dev)
    return torch.bfloat16 if major >= 8 else torch.float16


# =============================================================================
# 5. EXACT INT4 GROUP-64 QUANTIZATION, DRIFT CHECK & BASE AGENT
# =============================================================================


def count_module_int4_bits(module, group_size=64):
    """Non-mutating exact Layer 1 int4_packed_bits estimate for Conv2d/Linear."""
    gs = int(group_size)
    total_bits = 0
    total_weights = 0
    total_scales = 0
    for mod in module.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nw = int(mod.weight.numel())
            ns = max(1, (nw + gs - 1) // gs)
            nb = int(mod.bias.numel()) if mod.bias is not None else 0
            total_bits += int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=16 + 16 * nb)
            total_weights += nw
            total_scales += ns
    return total_bits, total_weights, total_scales


def quantize_module_group_int4_(module, group_size=64):
    """In-place symmetric signed int4 ([-7, 7]) per-group-64 quantization."""
    gs = int(group_size)
    total_bits = 0
    total_weights = 0
    total_scales = 0
    with torch.no_grad():
        for mod in module.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                w = mod.weight.data
                orig_shape = w.shape
                flat = w.reshape(-1).float()
                nw = int(flat.numel())
                pad = (gs - (nw % gs)) % gs
                if pad > 0:
                    flat_p = F.pad(flat, (0, pad))
                else:
                    flat_p = flat
                groups = flat_p.reshape(-1, gs)
                max_abs = groups.abs().amax(dim=1, keepdim=True)
                scales = (max_abs / 7.0).clamp(min=1e-8)
                q = torch.round(groups / scales).clamp(-7.0, 7.0)
                deq = (q * scales).reshape(-1)[:nw].reshape(orig_shape)
                w.copy_(deq.to(dtype=w.dtype))
                ns = int(groups.shape[0])
                nb = int(mod.bias.numel()) if mod.bias is not None else 0
                total_bits += int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=16 + 16 * nb)
                total_weights += nw
                total_scales += ns
    return total_bits, total_weights, total_scales


def snapshot_params(module):
    """Clone detached parameter snapshot for exact drift verification."""
    return {k: v.detach().clone().cpu() for k, v in module.named_parameters()}


def max_param_drift(module, snap):
    """Maximum absolute parameter drift relative to snapshot."""
    if not snap:
        return 0.0
    max_d = 0.0
    cur = dict(module.named_parameters())
    for k, old_v in snap.items():
        if k not in cur:
            raise KeyError(f"Missing parameter {k} during drift check")
        d = float((cur[k].detach().cpu() - old_v).abs().max().item())
        if d > max_d:
            max_d = d
    return max_d


class BaseV53Agent:
    """Common Axiom I-III shell for v5.31 / v5.32 / v5.33 exploration tracks."""

    variant_name = "v53_base"

    def __init__(
        self,
        act_dim,
        device="cpu",
        b_core_bits=16_000_000,
        frame_stack=3,
        seed=0,
        group_size=64,
    ):
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        self.b_core_bits = int(b_core_bits)
        self.frame_stack = int(frame_stack)
        self.in_ch = 3 * self.frame_stack
        self.seed = int(seed)
        self.group_size = int(group_size)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.pool = FlatBitPool(capacity_bits=self.b_core_bits, outlet_bits=self.b_core_bits)
        self.ledger = LedgerJ(c=1.0, a=0.0, b_act=0.5, b_topo=8.0)
        self.pressure = PrimalDualAccuracyPressure()
        self.router = FixedShareOrganRouter(n_organs=1)
        self.firewall = PatchRIPrFirewall()
        self.aug = RandomShiftAug(pad=4).to(self.device)
        self.mask_8x8_t = None
        self.firewall_report = None
        self.stage = 0
        self.overflow_events = 0
        self.frozen_encoder_snap = None
        self.organ_bank_meta = {}
        self.has_frozen_source = False
        self.shift_d_res = None
        self.base_dyn_snap = None

    def calibrate_firewall(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        """Run Layer 2A PatchRIPrFirewall strictly before any neuron grows."""
        rep = self.firewall.calibrate(frames_cur, frames_next, actions, ctrl_modes, switch_flags)
        self.firewall_report = rep
        if rep["n_kept_total"] > 0:
            self.mask_8x8_t = torch.tensor(self.firewall.mask_8x8, device=self.device, dtype=torch.float32)
        else:
            self.mask_8x8_t = torch.zeros((8, 8), device=self.device, dtype=torch.float32)
        return rep

    def bill_module(self, rid, module, replace_rid=None, tier="topology", frozen=False):
        """Bill exact int4 packed bits inside Layer 1 FlatBitPool."""
        bits, nw, ns = count_module_int4_bits(module, group_size=self.group_size)
        rec = FlowRecord(
            rid=str(rid),
            bits=int(bits),
            tier=str(tier),
            active=True,
            frozen=bool(frozen),
            payload={"n_weights": nw, "n_scales": ns, "stage": self.stage},
        )
        evict = (replace_rid,) if (replace_rid is not None and replace_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            return False, why, bits
        return True, "ok", bits

    def get_budget_stats(self):
        return {
            "variant": self.variant_name,
            "stage": int(self.stage),
            "used_bits": int(self.pool.used_bits),
            "capacity_bits": int(self.pool.capacity_bits),
            "utilization": float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits)),
            "overflow_events": int(self.overflow_events),
            "n_records": len(self.pool.records),
            "has_frozen_source": bool(self.has_frozen_source),
        }

    def frozen_source_drift(self):
        """Return max abs drift on frozen source encoder (0.0 when intact)."""
        return 0.0

    def base_dynamics_drift(self):
        """Return max abs drift on base dynamics module during shift adaptation."""
        return 0.0

    def make_int4_eval_copy(self):
        """Deep-copy agent and apply group-64 int4 quantization to live modules."""
        clone = copy.deepcopy(self)
        clone.quantize_inplace_()
        return clone

    # Subclass interface
    def sprout_stage(self, target_stage):
        raise NotImplementedError

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        raise NotImplementedError

    def update(self, replay, batch_size=256):
        raise NotImplementedError

    def quantize_inplace_(self):
        raise NotImplementedError

    def save_organ_bank(self, path):
        raise NotImplementedError

    def load_organ_bank(self, path):
        raise NotImplementedError

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        raise NotImplementedError
