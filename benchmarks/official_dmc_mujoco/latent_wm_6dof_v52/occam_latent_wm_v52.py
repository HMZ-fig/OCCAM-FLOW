"""OCCAM-FLOW v5.2: v5.1 + Reward-Scale / Clamp-Ceiling Fix (r_scale>=1, non-binding clamps).

Inherits v5.1: Speed-Optimized 0-Neuron-Start Growing Recurrent Latent World Model.

Functionally equivalent to ``latent_wm_6dof/occam_latent_wm.py`` (v5.0) with identical
public API, identical Layer 1/2A/2B contracts (FlatBitPool int4 billing, PatchRIPrFirewall,
PrimalDualAccuracyPressure, RestartSupermartingaleR, FixedShareOrganRouter), and the
same training / MPPI planning / growth / shift-adaptation semantics.

v5.1 speed rewrite points (numerics preserved to fp32 rounding):
  - ``apply_causal_mask_and_featurize``: vectorized NumPy (integral-image 5x5 box filter,
    reshape max/avg pools) instead of per-call tiny PyTorch tensor graph (~1.4-2x faster,
    max |diff| < 4e-7 vs v5.0).
  - ``LatentRSSMStageNet.step_latent``: raw fused ops with lazily cached parameter refs
    (in-place optimizer/int4 updates stay valid) + reward-free dynamics step for the
    policy-prior rollout where reward is discarded (~1.15-1.25x faster, max |diff| = 0).
  - ``plan_action``: removes per-iteration ``.item()`` GPU syncs, replaces AR(1) Python
    loops by precomputed lower-triangular filters, uses the reward-free policy rollout.
  - ``train_steps``: batches reward-head and inverse-dynamics calls across the rollout
    horizon, fuses the two decoder passes, defers host ``.item()`` syncs to loop end.
  - ``eval_multistep_rollout_error``: batches all evaluation windows into one rollout
    (120+ single-sample calls / host syncs -> h_tr batched calls, one final sync).
  - ``rebuild_latent_memory``: vectorized reward-to-go window scores + single stack.

Strict Architectural Guarantees:
  - Imports Layer 1 (FlatBitPool, FlowRecord, LedgerJ, AtomicEdits, int4_packed_bits)
    and Layer 2A (solve_ripr, RestartSupermartingaleR, snapshot_redlines,
    assert_redlines_intact) READ-ONLY from wave40 occam_v3.
  - Imports Layer 2B (PrimalDualAccuracyPressure, FixedShareOrganRouter,
    quantize_module_int4_inplace) READ-ONLY from wave43 primal_dual_scaler.
  - ZERO environment simulator imports, ZERO privileged state access, ZERO
    task-specific centroids, color masks, or 2D geometric templates.
  - Consumes ONLY raw 64x64x3 RGB frames, own actions a_t, and scalar rewards r_t.
  - Fully CPU and CUDA (--device cuda) compatible.
"""
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_CANDIDATE_PATHS = [str(_HERE)]
for _anc in _HERE.parents:
    if (_anc / "occam_v3").is_dir():
        _CANDIDATE_PATHS.append(str(_anc))
    if (_anc / "benchmarks" / "primal_dual_scaling").is_dir():
        _CANDIDATE_PATHS.append(str(_anc / "benchmarks" / "primal_dual_scaling"))
    if (_anc / "wave40-modular-occam-v3").is_dir():
        _CANDIDATE_PATHS.append(str(_anc / "wave40-modular-occam-v3"))
    if (_anc / "wave43-primal-dual-scaling").is_dir():
        _CANDIDATE_PATHS.append(str(_anc / "wave43-primal-dual-scaling"))
for _p in _CANDIDATE_PATHS:
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
from primal_dual_scaler import (  # noqa: E402
    FixedShareOrganRouter,
    PrimalDualAccuracyPressure,
    _NULL_RIVALS_M4_Y3,
    quantize_module_int4_inplace,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# Pure action-only deterministic rivals (subset of wave43 M=4, Y=3 null hull)
_RIVALS_ACTION_ONLY_M4_Y3 = [
    r for i, r in enumerate(_NULL_RIVALS_M4_Y3) if (i % 2) == 0
]


# =============================================================================
# 1. LAYER 2A PIXEL/PATCH CAUSAL FIREWALL (PatchRIPrFirewall)
# =============================================================================


class PatchRIPrFirewall:
    """Layer 2A zero-GT 8x8 patch causal firewall built on solve_ripr & R.

    Evaluates each 8x8 pixel patch (64 patches on 64x64x3 RGB) via two orthogonal
    Ville-safe Layer 2A tests strictly before pixels enter any neural encoder:
      - Gate 1 (State-Continuity RIPr vs Action-Only + i.i.d. Null Hull on fresh
        action-switch steps where a_t is independent of a_{t-1}): quarantines
        100% of Noisy-TV and 100% of deterministic/stochastic Switching-Mirrors.
      - Gate 2 (Controlled-vs-Hold Action-Causal RIPr on phase-invariant patch
        motion energy): quarantines 100% of Noisy-TV and autonomous scrolling
        video while certifying moving-camera scrolling floors and articulated
        limbs without any task-specific geometry.
      - Static landmark patches (static >= 85% of frames) are retained iff at
        least one active causal patch is certified (safely refusing growth on
        FullFrameRandomNoise or dead blank cameras).
    """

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
        # frames: (N, 64, 64, 3) -> (N, 64, 192)
        n = frames.shape[0]
        return (
            frames.reshape(n, 8, 8, 8, 8, 3)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(n, 64, 192)
        )

    def calibrate(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        """Certify causal 8x8 patch mask M_causal strictly from raw transition streams.

        Args:
            frames_cur:   (N, 64, 64, 3) float32 in [0, 1]
            frames_next:  (N, 64, 64, 3) float32 in [0, 1]
            actions:      (N, act_dim) float32
            ctrl_modes:   (N,) int in {0=HOLD, 1=CTRL}
            switch_flags: (N,) int in {0, 1} marking fresh independent action switches
        """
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
        stats = []
        b_vals = []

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

            # --- GATE 1: State-Continuity RIPr vs Action-Only + i.i.d. Null Hull ---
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

            # --- GATE 2: Controlled-vs-Hold Phase-Invariant Motion Energy RIPr ---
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
                b_pair = min(float(res1.dual_bits), float(res2.dual_bits))
                b_vals.append(b_pair)
                stats.append(
                    {"pid": pid, "status": "CERTIFIED_ACTIVE", "b1": float(res1.dual_bits), "b2": float(res2.dual_bits), "p75": p75_e}
                )
            else:
                quar.append(pid)
                stats.append(
                    {"pid": pid, "status": "QUARANTINED", "b1": float(res1.dual_bits), "b2": float(res2.dual_bits), "ok1": ok1, "ok2": ok2, "p75": p75_e}
                )

        # Retain static/sparse landmark patches if >= 1 active causal patch exists,
        # OR if sparse non-quarantined patches collectively pass scene-level CTRL vs HOLD RIPr
        # (handles sparse thin-arm tasks like reacher while refusing FullNoise & dead cameras!)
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


def _box_blur5_np(x):
    """Exact 5x5 stride-1 pad-2 box filter via integral image (float32 output)."""
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2)))
    cs = xp.cumsum(axis=1, dtype=np.float64).cumsum(axis=2, dtype=np.float64)
    cs = np.pad(cs, ((0, 0), (1, 0), (1, 0)))
    hh, ww = x.shape[1], x.shape[2]
    s = cs[:, 5 : 5 + hh, 5 : 5 + ww] - cs[:, :hh, 5 : 5 + ww] - cs[:, 5 : 5 + hh, :ww] + cs[:, :hh, :ww]
    return (s / 25.0).astype(np.float32)


def _maxpool4_np(x):
    return x.reshape(x.shape[0], 16, 4, 16, 4).max(axis=(2, 4))


def _avgpool4_np(x):
    return x.reshape(x.shape[0], 16, 4, 16, 4).mean(axis=(2, 4), dtype=np.float32)


def apply_causal_mask_and_featurize(frame_prev, frame_cur, mask_8x8):
    """Apply Layer 2A M_causal BEFORE pixel correlation / neural encoding.

    Quarantined patches (mask == 0) are median-filled from certified patches (zero
    artificial step-edge) and receive exact 0.0 temporal diff & 0.0 2D flow.
    Universal domain-agnostic 10-channel (16x16) visual motion-appearance tensor:
      - 3ch downsampled masked RGB
      - 3ch signed max-pooled temporal diff (preserves thin articulated limbs)
      - 4ch 2D Reichardt local spatiotemporal cross-correlation (d=1, 3)

    v5.1: vectorized NumPy implementation (same math as v5.0 PyTorch path, |diff| < 4e-7).
    """
    fp32 = np.asarray(frame_prev, dtype=np.float32)
    fc32 = np.asarray(frame_cur, dtype=np.float32)
    m64 = np.repeat(np.repeat(np.asarray(mask_8x8, dtype=np.float32), 8, axis=0), 8, axis=1)
    keep = m64 > 0.5
    if keep.any():
        med_p = np.median(fp32[keep], axis=0).astype(np.float32)
        med_c = np.median(fc32[keep], axis=0).astype(np.float32)
    else:
        med_p = np.zeros(3, dtype=np.float32)
        med_c = np.zeros(3, dtype=np.float32)
    m3 = m64[:, :, None]
    fp = fp32 * m3 + med_p[None, None, :] * (1.0 - m3)
    fc = fc32 * m3 + med_c[None, None, :] * (1.0 - m3)

    p = np.ascontiguousarray(fp.transpose(2, 0, 1))
    c = np.ascontiguousarray(fc.transpose(2, 0, 1))
    diff = (c - p) * np.float32(5.0) * m64
    d_16 = np.clip(
        _maxpool4_np(np.maximum(diff, 0.0)) - _maxpool4_np(np.maximum(-diff, 0.0)),
        -2.5,
        2.5,
    )
    rgb_16 = _avgpool4_np(c)

    p0 = (p - _box_blur5_np(p)) * m64
    c0 = (c - _box_blur5_np(c)) * m64
    outs = [rgb_16, d_16]
    for d in (1, 3):
        cl = (p0[:, :, d:] * c0[:, :, :-d]).mean(axis=0, keepdims=True)
        cr = (p0[:, :, :-d] * c0[:, :, d:]).mean(axis=0, keepdims=True)
        fx = np.pad(cl - cr, ((0, 0), (0, 0), (d // 2, d - d // 2))) * m64
        cu = (p0[:, d:, :] * c0[:, :-d, :]).mean(axis=0, keepdims=True)
        cd = (p0[:, :-d, :] * c0[:, d:, :]).mean(axis=0, keepdims=True)
        fy = np.pad(cu - cd, ((0, 0), (d // 2, d - d // 2), (0, 0))) * m64
        outs.append(_avgpool4_np(np.clip(fx * 25.0, -3.0, 3.0)))
        outs.append(_avgpool4_np(np.clip(fy * 25.0, -3.0, 3.0)))
    return np.ascontiguousarray(np.concatenate(outs, axis=0), dtype=np.float32)


# =============================================================================
# 2. 0-NEURON-START GROWING RECURRENT LATENT RSSM (GrowingLatentRSSM)
# =============================================================================


class _ResDynBlock(nn.Module):
    """Residual LayerNorm-ELU block inside latent dynamics for deeper stages."""

    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.ln1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + 0.5 * self.fc2(F.elu(self.ln1(self.fc1(x))))


class ResidualShiftOrgan(nn.Module):
    """Compact warm post-shift residual dynamics + reward adapter organ.

    Sprouted when Layer 2A RestartSupermartingaleR detects an online shift:
    keeps frozen visual encoder + frozen pre-shift dynamics organ_0 intact in
    FlatBitPool while adapting smoothly to post-shift environment dynamics!
    """

    def __init__(self, dz, dh, act_dim, width=48):
        super().__init__()
        self.dz = int(dz)
        self.dh = int(dh)
        self.act_dim = int(act_dim)
        self.width = int(width)
        self.delta_dyn = nn.Sequential(
            nn.Linear(self.dh + self.dz + self.act_dim, self.width),
            nn.LayerNorm(self.width),
            nn.ELU(),
            nn.Linear(self.width, self.dz),
        )
        self.delta_rew = nn.Sequential(
            nn.Linear(self.dh + self.dz, self.width // 2),
            nn.ELU(),
            nn.Linear(self.width // 2, 1),
        )
        # Zero-init output layers so organ_1 starts smoothly aligned with organ_0
        nn.init.zeros_(self.delta_dyn[-1].weight)
        nn.init.zeros_(self.delta_dyn[-1].bias)
        nn.init.zeros_(self.delta_rew[-1].weight)
        nn.init.zeros_(self.delta_rew[-1].bias)

    def step_residual(self, base_model, z, h, a):
        ae = base_model.act_emb(a)
        h_n = base_model.gru(torch.cat([z, ae], dim=-1), h)
        sf = base_model.s_enc(torch.cat([h_n, z], dim=-1))
        af = base_model.a_proj(a) * (1.0 + torch.tanh(base_model.film_g(sf)))
        hd = sf + af
        for blk in base_model.dyn_res:
            hd = blk(hd)
        base_dz = base_model.dyn_out(hd)
        res_dz = self.delta_dyn(torch.cat([h_n, z, a], dim=-1))
        z_n = torch.tanh(z + 0.5 * (base_dz + 0.35 * res_dz))
        hz_n = torch.cat([h_n, z_n], dim=-1)
        r_n = (base_model.rew(hz_n) + 0.35 * self.delta_rew(hz_n)).squeeze(-1)
        return z_n, h_n, r_n

    def estimated_int4_bits(self):
        nw = sum(int(p.numel()) for p in self.parameters())
        ns = sum(int(p.shape[0]) if p.ndim >= 2 else 1 for p in self.parameters())
        return int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=64)


class LatentRSSMStageNet(nn.Module):
    """Recurrent Control-Affine Latent Imagination World Model at capacity Stage s.

    Architecture:
      - Masked CNN Visual Encoder: (10, 16, 16) -> z_t in [-1, 1]^{d_z}
      - Masked Patch Decoder: z_t -> (10, 8, 8) (anti-collapse visual grounding)
      - Balanced Action Embedding + GRUCell recurrent latent memory h_t in R^{d_h}
      - Control-Affine FiLM Latent Dynamics + optional residual blocks
      - Inverse Dynamics Head inv_dyn(z_t, z_{t+1}, h_t) -> a_t (prevents action collapse)
      - State-Only Latent Reward Head r_hat(h_{t+1}, z_{t+1}) + Value Head V_hat(h_t, z_t)
      - Imagined Policy Prior Head pi(h_t, z_t) -> a_t in [-1, 1]^{act_dim}
    """

    def __init__(self, act_dim, ch=16, dz=32, dh=48, dw=64, n_res=0):
        super().__init__()
        self.act_dim = int(act_dim)
        self.ch = int(ch)
        self.dz = int(dz)
        self.dh = int(dh)
        self.dw = int(dw)
        self.n_res = int(n_res)

        self.enc = nn.Sequential(
            nn.Conv2d(10, self.ch, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(self.ch, self.ch * 2, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(self.ch * 2 * 4 * 4, self.dz),
            nn.LayerNorm(self.dz),
            nn.Tanh(),
        )
        dec_hid = min(64, max(16, self.dz))
        self.dec = nn.Sequential(
            nn.Linear(self.dz, dec_hid),
            nn.ELU(),
            nn.Linear(dec_hid, 10 * 8 * 8),
        )
        self.act_emb = nn.Sequential(
            nn.Linear(self.act_dim, self.dz),
            nn.LayerNorm(self.dz),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(self.dz + self.dz, self.dh)
        self.s_enc = nn.Sequential(
            nn.Linear(self.dh + self.dz, self.dw),
            nn.LayerNorm(self.dw),
            nn.ELU(),
        )
        self.a_proj = nn.Linear(self.act_dim, self.dw)
        self.film_g = nn.Linear(self.dw, self.dw)
        self.dyn_res = nn.ModuleList([_ResDynBlock(self.dw) for _ in range(self.n_res)])
        self.dyn_out = nn.Sequential(nn.ELU(), nn.Linear(self.dw, self.dz))

        hd_w = max(24, self.dw // 2)
        self.inv_dyn = nn.Sequential(
            nn.Linear(2 * self.dz + self.dh, hd_w),
            nn.ELU(),
            nn.Linear(hd_w, self.act_dim),
            nn.Tanh(),
        )
        self.rew = nn.Sequential(
            nn.Linear(self.dh + self.dz, hd_w),
            nn.LayerNorm(hd_w),
            nn.ELU(),
            nn.Linear(hd_w, 1),
        )
        self.val = nn.Sequential(
            nn.Linear(self.dh + self.dz, hd_w),
            nn.LayerNorm(hd_w),
            nn.ELU(),
            nn.Linear(hd_w, 1),
        )
        self.pi = nn.Sequential(
            nn.Linear(self.dh + self.dz, self.dw),
            nn.LayerNorm(self.dw),
            nn.ELU(),
            nn.Linear(self.dw, self.act_dim),
            nn.Tanh(),
        )

    def encode(self, x):
        return self.enc(x)

    def update_h(self, z, a, h):
        return self.gru(torch.cat([z, self.act_emb(a)], dim=-1), h)

    def _fused_step_params(self):
        """Cache direct parameter tensor references (stay valid across in-place updates)."""
        P = getattr(self, "_fused_step_cache", None)
        if P is not None:
            return P
        P = {
            "act_w": self.act_emb[0].weight,
            "act_b": self.act_emb[0].bias,
            "act_lnw": self.act_emb[1].weight,
            "act_lnb": self.act_emb[1].bias,
            "act_eps": float(self.act_emb[1].eps),
            "s_w": self.s_enc[0].weight,
            "s_b": self.s_enc[0].bias,
            "s_lnw": self.s_enc[1].weight,
            "s_lnb": self.s_enc[1].bias,
            "s_eps": float(self.s_enc[1].eps),
            "a_w": self.a_proj.weight,
            "a_b": self.a_proj.bias,
            "f_w": self.film_g.weight,
            "f_b": self.film_g.bias,
            "do_w": self.dyn_out[1].weight,
            "do_b": self.dyn_out[1].bias,
            "rw0_w": self.rew[0].weight,
            "rw0_b": self.rew[0].bias,
            "rw_lnw": self.rew[1].weight,
            "rw_lnb": self.rew[1].bias,
            "rw_eps": float(self.rew[1].eps),
            "rw3_w": self.rew[3].weight,
            "rw3_b": self.rew[3].bias,
            "res": [
                (
                    b.fc1.weight,
                    b.fc1.bias,
                    b.ln1.weight,
                    b.ln1.bias,
                    float(b.ln1.eps),
                    b.fc2.weight,
                    b.fc2.bias,
                )
                for b in self.dyn_res
            ],
        }
        self._fused_step_cache = P
        return P

    def step_latent_dynamics(self, z, h, a):
        """Reward-free latent dynamics step (identical z_n, h_n to step_latent)."""
        P = self._fused_step_params()
        dz = P["act_w"].shape[0]
        dw = P["s_w"].shape[0]
        ae = F.elu(
            F.layer_norm(
                F.linear(a, P["act_w"], P["act_b"]),
                (dz,),
                P["act_lnw"],
                P["act_lnb"],
                P["act_eps"],
            )
        )
        h_n = self.gru(torch.cat([z, ae], dim=-1), h)
        sf = F.elu(
            F.layer_norm(
                F.linear(torch.cat([h_n, z], dim=-1), P["s_w"], P["s_b"]),
                (dw,),
                P["s_lnw"],
                P["s_lnb"],
                P["s_eps"],
            )
        )
        af = F.linear(a, P["a_w"], P["a_b"]) * (
            1.0 + torch.tanh(F.linear(sf, P["f_w"], P["f_b"]))
        )
        hd = sf + af
        for w1, b1, lw, lb, eps, w2, b2 in P["res"]:
            y = F.elu(F.layer_norm(F.linear(hd, w1, b1), (lw.shape[0],), lw, lb, eps))
            hd = hd + 0.5 * F.linear(y, w2, b2)
        z_n = torch.tanh(z + 0.5 * F.linear(F.elu(hd), P["do_w"], P["do_b"]))
        return z_n, h_n

    def step_latent(self, z, h, a):
        z_n, h_n = self.step_latent_dynamics(z, h, a)
        P = self._fused_step_params()
        hz = torch.cat([h_n, z_n], dim=-1)
        rw = F.elu(
            F.layer_norm(
                F.linear(hz, P["rw0_w"], P["rw0_b"]),
                (P["rw_lnw"].shape[0],),
                P["rw_lnw"],
                P["rw_lnb"],
                P["rw_eps"],
            )
        )
        r_n = F.linear(rw, P["rw3_w"], P["rw3_b"]).squeeze(-1)
        return z_n, h_n, r_n

    def value(self, z, h):
        return self.val(torch.cat([h, z], dim=-1)).squeeze(-1)

    def policy(self, z, h):
        return self.pi(torch.cat([h, z], dim=-1))

    def count_neurons(self):
        return (
            self.ch * 3
            + self.dz
            + self.dh
            + self.dw * (2 + self.n_res)
            + self.act_dim
        )

    def estimated_int4_bits(self):
        nw = sum(int(p.numel()) for p in self.parameters())
        ns = sum(int(p.shape[0]) if p.ndim >= 2 else 1 for p in self.parameters())
        return int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=64)


def build_wm_stage_ladder(act_dim, b_core, colab_gpu=False):
    """Build escalating capacity stages strictly inside FlatBitPool(B_core).

    Stage 0 is strictly 0 neurons / 0 bits (managed outside nn.Module).
    Stages 1..4 fit within B_core = 512K bits; Stages 5..6 scale to 4M-8M bits
    under --colab-gpu.
    """
    specs = [
        (1, 6, 16, 24, 32, 0),    # ~90K b  (compact 1-DoF stage)
        (2, 10, 24, 36, 48, 0),   # ~180K b (medium stage)
        (3, 12, 28, 44, 56, 1),   # ~310K b (6-DoF residual dynamics stage)
        (4, 15, 34, 52, 68, 1),   # ~445K b (full local 512K b + 65K shift headroom)
    ]
    if colab_gpu or int(b_core) >= 1_000_000:
        specs.extend(
            [
                (5, 32, 56, 96, 136, 2),   # ~1.45M b (Colab L4 GPU stage)
                (6, 48, 76, 136, 208, 3),  # ~3.45M b (multi-million-bit L4 + shift headroom)
            ]
        )
    ladder = []
    for sid, ch, dz, dh, dw, n_res in specs:
        probe = LatentRSSMStageNet(act_dim, ch=ch, dz=dz, dh=dh, dw=dw, n_res=n_res)
        ladder.append(
            {
                "stage": sid,
                "ch": ch,
                "dz": dz,
                "dh": dh,
                "dw": dw,
                "n_res": n_res,
                "est_bits": probe.estimated_int4_bits(),
                "neurons": probe.count_neurons(),
            }
        )
    return ladder


def _copy_linear_aligned(src_lin, dst_lin, in_segments=None, zero_new_in=True):
    """Exact segment-aligned Net2Wider copy for nn.Linear (handles cat([h, z]) safely!)."""
    with torch.no_grad():
        wo = min(src_lin.out_features, dst_lin.out_features)
        dst_lin.weight[:wo].mul_(0.0 if zero_new_in else 0.05)
        dst_lin.weight[wo:].mul_(0.1)
        if in_segments is None:
            wi = min(src_lin.in_features, dst_lin.in_features)
            dst_lin.weight[:wo, :wi].copy_(src_lin.weight[:wo, :wi])
        else:
            for s_off, d_off, length in in_segments:
                dst_lin.weight[:wo, d_off : d_off + length].copy_(
                    src_lin.weight[:wo, s_off : s_off + length]
                )
        if src_lin.bias is not None and dst_lin.bias is not None:
            dst_lin.bias[:wo].copy_(src_lin.bias[:wo])
            dst_lin.bias[wo:].zero_()


def _copy_ln_aligned(src_ln, dst_ln):
    with torch.no_grad():
        n = min(src_ln.normalized_shape[0], dst_ln.normalized_shape[0])
        dst_ln.weight[:n].copy_(src_ln.weight[:n])
        dst_ln.bias[:n].copy_(src_ln.bias[:n])


def _copy_encoder_aligned(src_enc, dst_enc):
    """Spatial-channel-aligned Net2Wider copy for Masked CNN enc Sequential."""
    with torch.no_grad():
        # Conv 0: (ch, 10, 4, 4)
        c0 = min(src_enc[0].out_channels, dst_enc[0].out_channels)
        dst_enc[0].weight[c0:].mul_(0.1)
        dst_enc[0].weight[:c0].copy_(src_enc[0].weight[:c0])
        dst_enc[0].bias[:c0].copy_(src_enc[0].bias[:c0])
        dst_enc[0].bias[c0:].zero_()
        # Conv 2: (2*ch, ch, 4, 4)
        c2o = min(src_enc[2].out_channels, dst_enc[2].out_channels)
        dst_enc[2].weight[:c2o].zero_()
        dst_enc[2].weight[c2o:].mul_(0.1)
        dst_enc[2].weight[:c2o, :c0].copy_(src_enc[2].weight[:c2o, :c0])
        dst_enc[2].bias[:c2o].copy_(src_enc[2].bias[:c2o])
        dst_enc[2].bias[c2o:].zero_()
        # Flatten -> Linear(2*ch*16, dz): reshape as (dz, 2*ch, 4, 4)!
        dz0 = min(src_enc[5].out_features, dst_enc[5].out_features)
        w_src = src_enc[5].weight.view(src_enc[5].out_features, src_enc[2].out_channels, 4, 4)
        w_dst = dst_enc[5].weight.view(dst_enc[5].out_features, dst_enc[2].out_channels, 4, 4)
        w_dst[:dz0].zero_()
        w_dst[dz0:].mul_(0.1)
        w_dst[:dz0, :c2o].copy_(w_src[:dz0, :c2o])
        dst_enc[5].bias[:dz0].copy_(src_enc[5].bias[:dz0])
        dst_enc[5].bias[dz0:].zero_()
        _copy_ln_aligned(src_enc[6], dst_enc[6])


def _copy_overlap_weights(src_mod, dst_mod):
    """Exact Gate-Aware + Segment-Aligned Net2Wider transfer between capacity stages."""
    if isinstance(src_mod, nn.Sequential) and isinstance(dst_mod, nn.Sequential):
        _copy_encoder_aligned(src_mod, dst_mod)
        return
    with torch.no_grad():
        _copy_encoder_aligned(src_mod.enc, dst_mod.enc)
        _copy_linear_aligned(src_mod.dec[0], dst_mod.dec[0])
        _copy_linear_aligned(src_mod.dec[2], dst_mod.dec[2])
        _copy_linear_aligned(src_mod.act_emb[0], dst_mod.act_emb[0])
        _copy_ln_aligned(src_mod.act_emb[1], dst_mod.act_emb[1])

        # Exact 3-gate block-aligned GRUCell expansion: weight_ih (3, dh, 2, dz) & weight_hh (3, dh, dh)
        dz_s, dh_s = src_mod.dz, src_mod.dh
        dz_d, dh_d = dst_mod.dz, dst_mod.dh
        dz_m, dh_m = min(dz_s, dz_d), min(dh_s, dh_d)
        wih_s = src_mod.gru.weight_ih.view(3, dh_s, 2, dz_s)
        wih_d = dst_mod.gru.weight_ih.view(3, dh_d, 2, dz_d)
        wih_d[:, :dh_m].zero_()
        wih_d[:, dh_m:].mul_(0.1)
        wih_d[:, :dh_m, :, :dz_m].copy_(wih_s[:, :dh_m, :, :dz_m])

        whh_s = src_mod.gru.weight_hh.view(3, dh_s, dh_s)
        whh_d = dst_mod.gru.weight_hh.view(3, dh_d, dh_d)
        whh_d[:, :dh_m].zero_()
        whh_d[:, dh_m:].mul_(0.1)
        whh_d[:, :dh_m, :dh_m].copy_(whh_s[:, :dh_m, :dh_m])

        bih_s = src_mod.gru.bias_ih.view(3, dh_s)
        bih_d = dst_mod.gru.bias_ih.view(3, dh_d)
        bih_d[:, :dh_m].copy_(bih_s[:, :dh_m])
        bih_d[:, dh_m:].zero_()

        bhh_s = src_mod.gru.bias_hh.view(3, dh_s)
        bhh_d = dst_mod.gru.bias_hh.view(3, dh_d)
        bhh_d[:, :dh_m].copy_(bhh_s[:, :dh_m])
        bhh_d[:, dh_m:].zero_()

        # cat([h, z]) segment offsets
        hz_segs = [(0, 0, dh_m), (dh_s, dh_d, dz_m)]
        _copy_linear_aligned(src_mod.s_enc[0], dst_mod.s_enc[0], in_segments=hz_segs)
        _copy_ln_aligned(src_mod.s_enc[1], dst_mod.s_enc[1])
        _copy_linear_aligned(src_mod.a_proj, dst_mod.a_proj)
        _copy_linear_aligned(src_mod.film_g, dst_mod.film_g)
        for sb, db in zip(src_mod.dyn_res, dst_mod.dyn_res):
            _copy_linear_aligned(sb.fc1, db.fc1)
            _copy_ln_aligned(sb.ln1, db.ln1)
            _copy_linear_aligned(sb.fc2, db.fc2)
        _copy_linear_aligned(src_mod.dyn_out[1], dst_mod.dyn_out[1])

        inv_segs = [(0, 0, dz_m), (dz_s, dz_d, dz_m), (2 * dz_s, 2 * dz_d, dh_m)]
        _copy_linear_aligned(src_mod.inv_dyn[0], dst_mod.inv_dyn[0], in_segments=inv_segs)
        _copy_linear_aligned(src_mod.inv_dyn[2], dst_mod.inv_dyn[2])
        _copy_linear_aligned(src_mod.rew[0], dst_mod.rew[0], in_segments=hz_segs)
        _copy_ln_aligned(src_mod.rew[1], dst_mod.rew[1])
        _copy_linear_aligned(src_mod.rew[3], dst_mod.rew[3])
        _copy_linear_aligned(src_mod.val[0], dst_mod.val[0], in_segments=hz_segs)
        _copy_ln_aligned(src_mod.val[1], dst_mod.val[1])
        _copy_linear_aligned(src_mod.val[3], dst_mod.val[3])
        _copy_linear_aligned(src_mod.pi[0], dst_mod.pi[0], in_segments=hz_segs)
        _copy_ln_aligned(src_mod.pi[1], dst_mod.pi[1])
        _copy_linear_aligned(src_mod.pi[3], dst_mod.pi[3])


# =============================================================================
# 3. FULL 0-NEURON GROWING LATENT IMAGINATION WORLD MODEL + ORGAN BANK
# =============================================================================


def compute_discounted_returns(rews, gamma=0.96):
    g = np.zeros_like(rews, dtype=np.float32)
    acc = 0.0
    for t in range(len(rews) - 1, -1, -1):
        acc = float(rews[t]) + gamma * acc
        g[t] = acc
    return g


class GrowingLatentWorldModel:
    """0-Neuron-Start Growing Recurrent Latent Imagination World Model.

    Lifecycle:
      1. Strictly initializes at Stage 0 (0 neurons, 0 payload bits in FlatBitPool).
      2. Runs Layer 2A PatchRIPrFirewall on raw calibration frames (when enabled)
         to obtain causal mask M_causal in {0, 1}^{8x8} and certified gain B_lambda.
      3. Driven by Layer 2B PrimalDualAccuracyPressure w_i on held-out multi-step
         (H_roll = 5 >= 4) latent + reward rollout error, progressively grows
         LatentRSSMStageNet through Layer 1 AtomicEdits inside FlatBitPool(B_core)
         with exact int4_packed_bits accounting and 0 overflows.
      4. Plans closed-loop actions purely in learned latent space via vectorized
         MPPI + imagined policy prior + latent elite proposals (H_plan = 8..10).
      5. Supports int4 freezing into OrganBank, Layer 2A RestartSupermartingaleR
         online shift detection, and soft residual organ sprouting routed through
         FixedShareOrganRouter (zero destructive wipe!).
    """

    def __init__(
        self,
        act_dim,
        b_core=512_000,
        device="cpu",
        colab_gpu=False,
        use_firewall=True,
        eps_target=0.055,
        delta_hyst=0.008,
        eta_w=24.0,
        h_train=5,
        h_plan=8,
        seed=0,
    ):
        self.act_dim = int(act_dim)
        self.b_core = int(b_core)
        self.device = torch.device(device)
        self.colab_gpu = bool(colab_gpu)
        self.use_firewall = bool(use_firewall)
        self.h_train = max(4, int(h_train))  # Strictly H >= 4!
        self.h_plan = max(6, int(h_plan))
        # Precomputed AR(1) noise filters (exact unroll of v5.0 Python recurrences)
        hp_ = self.h_plan
        L_ = torch.zeros((hp_, hp_), dtype=torch.float32)
        Lw_ = torch.zeros((hp_, hp_), dtype=torch.float32)
        for k_ in range(hp_):
            L_[k_, 0] = 0.55 ** k_
            Lw_[k_, 0] = 1.5 * (0.70 ** k_)
            for j_ in range(1, k_ + 1):
                L_[k_, j_] = 0.835 * (0.55 ** (k_ - j_))
                Lw_[k_, j_] = 1.5 * 0.714 * (0.70 ** (k_ - j_))
        self._ar1_L = L_.to(self.device)
        self._ar1_Lw = Lw_.to(self.device)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 17)

        # Layer 1 Frozen Axiom Kernel
        self.pool = FlatBitPool(capacity_bits=self.b_core, outlet_bits=self.b_core)
        self.ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
        self.edits = AtomicEdits(self.pool, self.ledger)

        # Layer 2A Causal Firewall & Online Shift Detector
        self.firewall = PatchRIPrFirewall()
        self.shift_referee = RestartSupermartingaleR(refute_bits=5.5, gamma=0.85)
        self.shift_referee.register_stream("dynamics_shift", price_bits=5.5)
        self.mask_8x8 = np.ones((8, 8), dtype=np.float32)
        self.mask8_t = torch.ones((1, 1, 8, 8), dtype=torch.float32, device=self.device)
        self.b_lambda_certified = 1.0 if not self.use_firewall else 0.0
        self.firewall_report = None

        # Layer 2B Primal-Dual Accuracy Pressure (strict Layer 2A firewall!)
        self.pressure = PrimalDualAccuracyPressure(
            eps_target=eps_target,
            delta_hyst=delta_hyst,
            eta_w=eta_w,
            w_init=1.5,
            w_min=0.25,
            w_max=64.0,
            clamp_w_max=True,
        )

        # Strict 0-neuron initialization
        self.active_stage = 0
        self.active_neurons = 0
        self.active_bits = 0
        self.active_rid = None
        self.model = None
        self.enc_ema = None
        self.trainable_wm_params = []
        self.opt_wm = None
        self.opt_pi = None
        self.ladder = build_wm_stage_ladder(
            self.act_dim, self.b_core, colab_gpu=self.colab_gpu
        )
        self.growth_history = []
        self.overflow_events = 0

        # Replay & latent elite memory
        self.episodes = []
        self.r_scale = 1.0  # v5.2: dm_control per-agent-step rewards are already in [0,1]
        self.mem_z = None
        self.mem_chunks = None

        # OrganBank & Soft-Shift Router (Organ 0 = frozen pre-shift, Organ 1 = warm residual)
        self.organ_bank = {}
        self.shift_organ = None
        self.shift_opt = None
        self.shift_router = None
        self.shift_detected = False
        self.shift_detect_step = None
        self.pre_shift_err_mu = None
        self.pre_shift_err_sd = None
        self.shift_router_history = []
        self.frozen_int4_bits = 0

    def featurize(self, frame_prev, frame_cur):
        return apply_causal_mask_and_featurize(frame_prev, frame_cur, self.mask_8x8)

    def calibrate_firewall(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        """Run Layer 2A PatchRIPrFirewall (or bypass when use_firewall=False)."""
        if self.use_firewall:
            rep = self.firewall.calibrate(
                frames_cur, frames_next, actions, ctrl_modes, switch_flags
            )
            self.mask_8x8 = self.firewall.mask_8x8.copy()
            self.b_lambda_certified = float(self.firewall.b_lambda_certified)
            self.firewall_report = rep
        else:
            self.mask_8x8 = np.ones((8, 8), dtype=np.float32)
            self.b_lambda_certified = 1.0
            self.firewall_report = {
                "n_certified_active": 64,
                "n_static_landmark": 0,
                "n_kept_total": 64,
                "n_quarantined": 0,
                "b_lambda_certified": 1.0,
                "redlines_verified": True,
                "firewall_bypassed": True,
                "mask_8x8": self.mask_8x8.tolist(),
            }
        self.mask8_t = torch.from_numpy(self.mask_8x8).to(self.device).unsqueeze(0).unsqueeze(0)
        return self.firewall_report

    def add_episode(self, obs_feats, actions, rewards):
        obs_arr = np.asarray(obs_feats, dtype=np.float32)
        act_arr = np.asarray(actions, dtype=np.float32)
        rew_arr = np.asarray(rewards, dtype=np.float32)
        g_arr = compute_discounted_returns(rew_arr, gamma=0.96)
        self.episodes.append((obs_arr, act_arr, rew_arr, g_arr))
        all_r = np.concatenate([e[2] for e in self.episodes])
        self.r_scale = max(1.0, float(np.std(all_r) + np.mean(all_r)))

    @torch.no_grad()
    def eval_multistep_rollout_error(self, max_eval_seqs=24):
        """Measure held-out H-step (H >= 4) open-loop latent + reward rollout error e_t.

        v5.1: selects the identical window set but rolls all windows in one batch
        (single batched encode per episode + h_tr batched dynamics calls + 1 sync).
        """
        if not self.episodes:
            return 1.0
        if self.model is None:
            # Stage 0 baseline: zero-predictor normalized reward + feature variance
            return 0.50
        self.model.eval()
        h_tr = self.h_train
        eval_eps = self.episodes[-min(3, len(self.episodes)) :]
        count = 0
        z_ws, ac_ws, rw_ws = [], [], []
        for eo, ea, er, _ in eval_eps:
            t_len = len(ea)
            if t_len <= h_tr + 2:
                continue
            z_ep_all = self.model.encode(torch.from_numpy(eo).to(self.device))
            step_stride = max(1, (t_len - h_tr - 2) // max(1, max_eval_seqs // len(eval_eps)))
            for s in range(0, t_len - h_tr - 1, step_stride):
                z_ws.append(z_ep_all[s : s + h_tr + 2])
                ac_ws.append(torch.from_numpy(ea[s : s + h_tr + 1]).to(self.device))
                rw_ws.append(torch.from_numpy(er[s : s + h_tr + 1] / self.r_scale).to(self.device))
                count += 1
                if count >= max_eval_seqs:
                    break
            if count >= max_eval_seqs:
                break
        if not z_ws:
            return 0.50
        z_all = torch.stack(z_ws, dim=0)
        ac_b = torch.stack(ac_ws, dim=0)
        rw_b = torch.stack(rw_ws, dim=0)
        bb = z_all.shape[0]
        h = self.model.update_h(
            z_all[:, 0], ac_b[:, 0], torch.zeros((bb, self.model.dh), device=self.device)
        )
        zc = z_all[:, 1]
        z_errs = torch.zeros(bb, device=self.device)
        r_errs = torch.zeros(bb, device=self.device)
        for k in range(h_tr):
            zc, h, rp = self.model.step_latent(zc, h, ac_b[:, 1 + k])
            z_errs = z_errs + ((zc - z_all[:, 2 + k]) ** 2).mean(dim=-1)
            r_errs = r_errs + F.smooth_l1_loss(rp, rw_b[:, 1 + k], reduction="none")
        z_mean = float((z_errs / h_tr).mean().item())
        r_mean = float((r_errs / h_tr).mean().item())
        return z_mean + 0.08 * r_mean

    def _init_stage_model(self, spec):
        torch.manual_seed(self.seed + 101 * spec["stage"])
        new_mod = LatentRSSMStageNet(
            self.act_dim,
            ch=spec["ch"],
            dz=spec["dz"],
            dh=spec["dh"],
            dw=spec["dw"],
            n_res=spec["n_res"],
        ).to(self.device)
        if self.model is not None:
            _copy_overlap_weights(self.model, new_mod)
        ema_enc = copy.deepcopy(new_mod.enc).to(self.device)
        for p in ema_enc.parameters():
            p.requires_grad_(False)
        wm_p = [p for n, p in new_mod.named_parameters() if not n.startswith("pi.")]
        opt_wm = torch.optim.AdamW(wm_p, lr=3e-3, weight_decay=2e-4)
        opt_pi = torch.optim.AdamW(new_mod.pi.parameters(), lr=2.5e-3, weight_decay=2e-4)
        return new_mod, ema_enc, wm_p, opt_wm, opt_pi

    def maybe_grow_stage(self, pressure_ticks=2):
        """Primal-Dual Accuracy Pressure 0-neuron progressive growth step inside FlatBitPool."""
        cur_err = self.eval_multistep_rollout_error()
        for _ in range(int(pressure_ticks)):
            self.pressure.update(cur_err)

        # Strict Layer 2A Firewall Check: if B_lambda == 0, u = w_i * 0 = 0 -> 0 bits grown!
        if self.use_firewall and self.b_lambda_certified <= 0.0:
            u_zero = self.pressure.effective_utility(0.0, 1.0)
            zname, keep = self.ledger.zone(u_zero, stored=False, tier="activation")
            assert (not keep) and (u_zero == 0.0), "Layer 2A firewall violated!"
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "utility_u": 0.0,
                "used_bits": self.pool.used_bits,
                "decision": "BLOCKED_RIPR_B_LAMBDA_ZERO",
                "ledger_zone": zname,
            }
            self.growth_history.append(ev)
            return ev

        # Stop growing if multi-step rollout error clears target (after >= Stage 1)
        if self.active_stage >= 1 and self.pressure.target_satisfied(cur_err):
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "used_bits": self.pool.used_bits,
                "decision": "TARGET_MET_HOLD_CAPACITY",
            }
            self.growth_history.append(ev)
            return ev

        # Locate next stage on ladder
        next_spec = None
        for sp in self.ladder:
            if sp["stage"] == self.active_stage + 1:
                next_spec = sp
                break
        if next_spec is None:
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "used_bits": self.pool.used_bits,
                "decision": "MAX_STAGE_REACHED",
            }
            self.growth_history.append(ev)
            return ev

        # Check FlatBitPool headroom BEFORE allocating!
        evict_bits = self.active_bits if self.active_rid is not None else 0
        if self.pool.used_bits - evict_bits + next_spec["est_bits"] > self.pool.capacity_bits:
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "used_bits": self.pool.used_bits,
                "decision": "BLOCKED_BCORE_CEILING",
            }
            self.growth_history.append(ev)
            return ev

        # Evaluate Layer 3 utility u = w_i * Delta B_eff / cost_scale via LedgerJ
        b_scale = min(1.0, self.b_lambda_certified / 0.04) if self.use_firewall else 1.0
        delta_bits = max(1, next_spec["est_bits"] - self.active_bits)
        cost_scale = (delta_bits / 48_000.0) ** 0.45
        delta_b_eff = max(0.05, cur_err * 8.0) * b_scale
        util_u = self.pressure.effective_utility(delta_b_eff, cost_scale=cost_scale)
        zname, grow_ok = self.ledger.zone(util_u, stored=False, tier="activation")
        if not grow_ok:
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "utility_u": util_u,
                "used_bits": self.pool.used_bits,
                "decision": "REJECTED_LEDGER_J",
                "ledger_zone": zname,
            }
            self.growth_history.append(ev)
            return ev

        # Commit growth stage into Layer 1 FlatBitPool via AtomicEdits!
        new_mod, ema_enc, wm_p, opt_wm, opt_pi = self._init_stage_model(next_spec)
        exact_bits = new_mod.estimated_int4_bits()
        new_rid = f"latent_wm_stage_{next_spec['stage']}"
        rec = FlowRecord(
            rid=new_rid,
            bits=int(exact_bits),
            tier="topology",
            active=True,
            frozen=False,
            payload={"stage": next_spec["stage"], "neurons": next_spec["neurons"]},
        )
        if self.active_rid is None:
            res = self.edits.refine(rec, ledger_saving=max(1.0, util_u), referee_ok=True)
        else:
            res = self.edits.takeover_swap(
                add_records=[rec],
                evict_ids=[self.active_rid],
                ledger_saving=max(1.0, util_u),
                referee_ok=True,
            )
        if not res.ok:
            if res.reason == "capacity_exceeded":
                self.overflow_events += 1
            ev = {
                "stage": self.active_stage,
                "rollout_err": cur_err,
                "w_pressure": self.pressure.w,
                "used_bits": self.pool.used_bits,
                "decision": f"POOL_REJECT_{res.reason}",
            }
            self.growth_history.append(ev)
            return ev

        self.pool.assert_invariants()
        self.model = new_mod
        self.enc_ema = ema_enc
        self.trainable_wm_params = wm_p
        self.opt_wm = opt_wm
        self.opt_pi = opt_pi
        self.active_stage = int(next_spec["stage"])
        self.active_neurons = int(next_spec["neurons"])
        self.active_bits = int(exact_bits)
        self.active_rid = new_rid
        ev = {
            "stage": self.active_stage,
            "neurons": self.active_neurons,
            "bits": self.active_bits,
            "used_bits": self.pool.used_bits,
            "rollout_err": cur_err,
            "w_pressure": self.pressure.w,
            "utility_u": util_u,
            "decision": "GROWN_STAGE",
        }
        self.growth_history.append(ev)
        return ev

    @torch.no_grad()
    def rebuild_latent_memory(self):
        """Index high-return latent trajectories purely in learned cosine z-space.

        v5.1: vectorized sliding-window reward scores and single concatenation.
        """
        if self.model is None or not self.episodes:
            self.mem_z = None
            self.mem_chunks = None
            return
        self.model.eval()
        zs_l, ch_l, sc_l = [], [], []
        h_p = self.h_plan
        w64 = 0.96 ** np.arange(h_p, dtype=np.float64)
        for eo, ea, er, eg in self.episodes:
            t_len = len(ea)
            if t_len <= h_p:
                continue
            n_win = t_len - h_p
            x_t = torch.from_numpy(eo[:n_win]).to(self.device)
            z_ep = F.normalize(self.model.encode(x_t), dim=-1)
            wins = np.lib.stride_tricks.sliding_window_view(er, h_p)[:n_win]
            rh = (wins.astype(np.float64) * w64[None, :]).sum(axis=1) + 0.35 * eg[:n_win].astype(np.float64)
            chunks = np.lib.stride_tricks.sliding_window_view(ea, h_p, axis=0)[:n_win].transpose(0, 2, 1)
            zs_l.append(z_ep)
            ch_l.append(torch.from_numpy(np.ascontiguousarray(chunks, dtype=np.float32)).to(self.device))
            sc_l.append(torch.from_numpy(rh.astype(np.float32)).to(self.device))
        if zs_l:
            all_z = torch.cat(zs_l, dim=0)
            all_c = torch.cat(ch_l, dim=0)
            sc_t = torch.cat(sc_l, dim=0)
            k_keep = min(sc_t.shape[0], max(24, sc_t.shape[0] // 4))
            topi = torch.topk(sc_t, k=k_keep).indices
            self.mem_z = all_z[topi]
            self.mem_chunks = all_c[topi]

    def train_steps(self, n_grad=35, batch_size=24):
        """Train GrowingLatentRSSM on multi-step H_train >= 4 latent + reward rollouts.

        v5.1: fuses reward-head / inverse-dynamics / decoder calls across the rollout
        horizon and defers host ``.item()`` syncs to the end of the loop.
        """
        if self.model is None or not self.episodes:
            return {"trained": False}
        self.model.train()
        h_tr = self.h_train
        wm_p = self.trainable_wm_params
        if not wm_p:
            wm_p = [p for n, p in self.model.named_parameters() if (not n.startswith("pi.")) and p.requires_grad]
        all_g = np.concatenate([e[3] for e in self.episodes])
        g_mu, g_sd = float(all_g.mean()), max(1e-3, float(all_g.std()))
        last_loss_t = None
        valid_eps = [e for e in self.episodes if len(e[1]) > h_tr + 2]
        if not valid_eps:
            return {"trained": False}

        for _ in range(int(n_grad)):
            ob_s, ac_s, rw_s, gs = [], [], [], []
            for _ in range(int(batch_size)):
                eo, ea, er, eg = valid_eps[int(self.rng.integers(0, len(valid_eps)))]
                s = int(self.rng.integers(0, len(ea) - h_tr - 1))
                ob_s.append(eo[s : s + h_tr + 2])
                ac_s.append(ea[s : s + h_tr + 1])
                rw_s.append(er[s : s + h_tr + 1] / self.r_scale)
                gs.append(eg[s : s + h_tr + 1])
            ob_t = torch.from_numpy(np.stack(ob_s)).to(self.device)
            ac_t = torch.from_numpy(np.stack(ac_s)).to(self.device)
            rw_t = torch.from_numpy(np.stack(rw_s)).to(self.device)
            g_t = torch.from_numpy(np.stack(gs)).to(self.device)
            bb = ob_t.shape[0]

            ob_flat = ob_t.reshape(bb * (h_tr + 2), 10, 16, 16)
            z_all = self.model.encode(ob_flat).reshape(bb, h_tr + 2, self.model.dz)
            with torch.no_grad():
                z_ema = self.enc_ema(ob_flat).reshape(bb, h_tr + 2, self.model.dz)

            # 1-step burn-in GRU -> H_train >= 4 open-loop imagined rollout
            h = self.model.update_h(
                z_all[:, 0], ac_t[:, 0], torch.zeros((bb, self.model.dh), device=self.device)
            )
            zc, hc = z_all[:, 1], h
            z_start, h_start = zc.detach(), hc.detach()
            ld = torch.zeros((), device=self.device)
            lr_ = torch.zeros((), device=self.device)
            linv = torch.zeros((), device=self.device)
            rp_list, rew_in, inv_in, zc_list = [], [], [], []
            for k in range(h_tr):
                ak = ac_t[:, 1 + k]
                zp, hp = zc, hc
                zc, hc, rp = self.model.step_latent(zc, hc, ak)
                ld = ld + F.mse_loss(zc, z_ema[:, 2 + k])
                rp_list.append(rp)
                rew_in.append(torch.cat([hc.detach(), z_all[:, 2 + k]], dim=-1))
                inv_in.append(torch.cat([z_all[:, 1 + k], z_all[:, 2 + k], hp.detach()], dim=-1))
                inv_in.append(torch.cat([zp.detach(), zc, hp.detach()], dim=-1))
                zc_list.append(zc)

            # Fused masked visual patch reconstruction (rec0 = z_all[:,1], rec1 = first-step zc)
            rec_both = self.model.dec(torch.cat([z_all[:, 1], zc_list[0]], dim=0)).reshape(2 * bb, 10, 8, 8)
            rec0, rec1 = rec_both[:bb], rec_both[bb:]
            loss_rec = ((rec0 - F.avg_pool2d(ob_t[:, 1], 2)) ** 2 * self.mask8_t).mean()
            loss_rec = loss_rec + 0.5 * (
                (rec1 - F.avg_pool2d(ob_t[:, 2], 2)) ** 2 * self.mask8_t
            ).mean()

            # Fused reward-head pass over rollout horizon
            ro_all = self.model.rew(torch.cat(rew_in, dim=0)).squeeze(-1).view(h_tr, bb)
            for k in range(h_tr):
                lr_ = lr_ + F.smooth_l1_loss(rp_list[k], rw_t[:, 1 + k]) + 0.5 * F.smooth_l1_loss(
                    ro_all[k], rw_t[:, 1 + k]
                )

            # Fused inverse-dynamics pass (2 calls per step -> 1 call over 2*h_tr*bb rows)
            inv_all = self.model.inv_dyn(torch.cat(inv_in, dim=0)).view(2 * h_tr, bb, self.act_dim)
            for k in range(h_tr):
                linv = linv + F.mse_loss(inv_all[2 * k], ac_t[:, 1 + k]) + 0.5 * F.mse_loss(
                    inv_all[2 * k + 1], ac_t[:, 1 + k]
                )

            vp = self.model.value(z_all[:, 1], h)
            loss_v = F.smooth_l1_loss(vp, g_t[:, 1] / self.r_scale)
            loss = 6.0 * loss_rec + 3.5 * ld + 3.0 * lr_ + 2.5 * linv + 1.5 * loss_v
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(wm_p, 5.0)
            self.opt_wm.step()

            # Policy prior update: AWR + 4-step imagined rollout gradient
            with torch.no_grad():
                adv = (g_t[:, 1] - g_mu) / g_sd
                awr_w = torch.exp((adv * 2.5).clamp(-3.0, 4.5))
                awr_w = awr_w / (awr_w.mean() + 1e-6)
            for p in wm_p:
                p.requires_grad_(False)
            a_pi0 = self.model.policy(z_start, h_start)
            loss_awr = (awr_w * ((a_pi0 - ac_t[:, 1]) ** 2).mean(dim=-1)).mean()
            zi, hi = z_start, h_start
            imag_j = torch.zeros(bb, device=self.device)
            dc = 1.0
            for _ in range(4):
                ai = self.model.policy(zi, hi)
                zi, hi, ri = self.model.step_latent(zi, hi, ai)
                imag_j = imag_j + dc * ri.clamp(-1.0, 10.0)
                dc *= 0.96
            imag_j = imag_j + dc * self.model.value(zi, hi).clamp(-2.0, 60.0)
            loss_pi = loss_awr - 0.12 * imag_j.mean()
            self.opt_pi.zero_grad(set_to_none=True)
            loss_pi.backward()
            nn.utils.clip_grad_norm_(self.model.pi.parameters(), 3.0)
            self.opt_pi.step()
            for p in wm_p:
                p.requires_grad_(True)

            with torch.no_grad():
                for p, pe in zip(self.model.enc.parameters(), self.enc_ema.parameters()):
                    pe.data.mul_(0.95).add_(p.data, alpha=0.05)

            last_loss_t = (
                loss_rec.detach(),
                (ld / h_tr).detach(),
                (lr_ / h_tr).detach(),
                (linv / h_tr).detach(),
                loss_v.detach(),
            )
        self.model.eval()
        self.rebuild_latent_memory()
        if last_loss_t is None:
            return {"trained": True}
        loss_rec_t, ld_t, lr_t, linv_t, loss_v_t = last_loss_t
        return {
            "trained": True,
            "loss_rec": float(loss_rec_t.item()),
            "loss_dyn": float(ld_t.item()),
            "loss_rew": float(lr_t.item()),
            "loss_inv": float(linv_t.item()),
            "loss_val": float(loss_v_t.item()),
        }

    def _imagine_step_routed(self, z, h, a):
        """Step latent dynamics using Organ 0 or FixedShareOrganRouter blend [Organ 0, Organ 1]."""
        if self.shift_organ is None or self.shift_router is None:
            return self.model.step_latent(z, h, a)
        w0, w1 = self.shift_router.weights
        w0_f, w1_f = float(w0), float(w1)
        z0, h0, r0 = self.model.step_latent(z, h, a)
        z1, h1, r1 = self.shift_organ.step_residual(self.model, z, h, a)
        return w0_f * z0 + w1_f * z1, w0_f * h0 + w1_f * h1, w0_f * r0 + w1_f * r1

    def init_episode_state(self):
        dh = self.model.dh if self.model is not None else 1
        return {
            "h": torch.zeros((1, dh), device=self.device),
            "mppi_mu": torch.zeros((self.h_plan, self.act_dim), device=self.device),
        }

    @torch.no_grad()
    def plan_action(
        self,
        obs_feat,
        ep_state,
        explore=False,
        n_pop=40,
        n_iters=2,
        noise_std=0.12,
    ):
        """Vectorized Latent Imagination MPPI purely inside learned (z_t, h_t) space.

        v5.1: raw fused dynamics path, zero host syncs inside MPPI, precomputed AR(1)
        filters. Numerically equivalent to v5.0 within fp32 rounding (~1e-6).
        """
        if self.model is None:
            a = self.rng.uniform(-1.0, 1.0, size=self.act_dim).astype(np.float32)
            return a, ep_state
        self.model.eval()
        if self.shift_organ is not None:
            self.shift_organ.eval()

        has_shift = (self.shift_organ is not None) and (self.shift_router is not None)
        dyn_step_r = self._imagine_step_routed if has_shift else self.model.step_latent

        x_t = torch.from_numpy(obs_feat).to(self.device).unsqueeze(0)
        z0 = self.model.encode(x_t)
        h_cur = ep_state["h"]
        if h_cur.shape[-1] != self.model.dh:
            h_cur = torch.zeros((1, self.model.dh), device=self.device)
        mppi_mu = ep_state["mppi_mu"]
        h_p = self.h_plan

        # Roll out imagined policy prior inside learned dynamics (reward discarded)
        zp, hp = z0, h_cur
        pis = []
        if has_shift:
            for _ in range(h_p):
                ap = self.model.policy(zp, hp)
                pis.append(ap[0])
                zp, hp, _ = dyn_step_r(zp, hp, ap)
        else:
            step_nr = self.model.step_latent_dynamics
            for _ in range(h_p):
                ap = self.model.policy(zp, hp)
                pis.append(ap[0])
                zp, hp = step_nr(zp, hp, ap)
        pi_seq = torch.stack(pis, dim=0)

        # Latent-space kNN elite proposals (purely in learned cosine z-space!)
        knn_props = None
        if self.mem_z is not None and len(self.mem_z) > 0:
            z0n = F.normalize(z0, dim=-1)
            sims = (self.mem_z @ z0n.T).squeeze(-1)
            k_n = min(10, len(sims))
            knn_idx = torch.topk(sims, k=k_n).indices
            knn_props = self.mem_chunks[knn_idx]

        mu = 0.5 * torch.cat([mppi_mu[1:], pi_seq[-1:]], dim=0) + 0.5 * pi_seq
        std = torch.full((h_p, self.act_dim), 0.45, device=self.device)
        n_rand = max(12, int(n_pop) - 18)
        n_pi = 8
        L = self._ar1_L
        Lw = self._ar1_Lw

        for it in range(int(n_iters)):
            raw = torch.randn((n_rand, h_p, self.act_dim), device=self.device)
            eps = torch.einsum("akd,jk->ajd", raw, L)
            c1 = torch.clamp(mu.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)
            c2 = torch.clamp(
                pi_seq.unsqueeze(0)
                + 0.15 * torch.randn((n_pi, h_p, self.act_dim), device=self.device),
                -1.0,
                1.0,
            )
            c2[0] = pi_seq
            parts = [c1, c2]
            if knn_props is not None:
                c3 = torch.clamp(
                    knn_props
                    + (0.0 if it == 0 else 0.10) * torch.randn_like(knn_props),
                    -1.0,
                    1.0,
                )
                parts.append(c3)
            if explore and it == 0:
                ew_raw = torch.randn((8, h_p, self.act_dim), device=self.device)
                ew = torch.einsum("akd,jk->ajd", ew_raw, Lw)
                parts.append(torch.tanh(ew))
            acts_c = torch.cat(parts, dim=0)
            acts_c[0] = mu

            ntot = acts_c.shape[0]
            z = z0.expand(ntot, -1)
            h = h_cur.expand(ntot, -1)
            tot_r = torch.zeros(ntot, device=self.device)
            dc = 1.0
            for k in range(h_p):
                z, h, rp = dyn_step_r(z, h, acts_c[:, k])
                tot_r = tot_r + dc * rp.clamp(-1.0, 10.0)
                dc *= 0.90
            tot_r = tot_r + dc * self.model.value(z, h).clamp(-2.0, 60.0)

            k_el = min(8, ntot)
            topv, topi = torch.topk(tot_r, k=k_el)
            sc = torch.clamp(topv.std() + 1e-4, min=0.02)
            w = torch.softmax((topv - topv.max()) / sc * 2.5, dim=0)
            elites = acts_c[topi]
            mu = (w[:, None, None] * elites).sum(dim=0)
            std = torch.sqrt(
                (w[:, None, None] * (elites - mu.unsqueeze(0)) ** 2).sum(dim=0) + 1e-3
            ).clamp(0.08, 0.55)

        a_np = mu[0].detach().cpu().numpy().astype(np.float32)
        if explore:
            a_np = np.clip(
                a_np + self.rng.normal(0.0, noise_std, size=self.act_dim).astype(np.float32),
                -1.0,
                1.0,
            )
        a_t = torch.from_numpy(a_np).to(self.device).unsqueeze(0)
        h_next = self.model.update_h(z0, a_t, h_cur)
        return a_np, {"h": h_next, "mppi_mu": mu}

    # -------------------------------------------------------------------------
    # OrganBank int4 Freezing, Layer 2A Shift Detection & FixedShare Soft Adapt
    # -------------------------------------------------------------------------

    def freeze_to_organ_bank(self, organ_key="organ_0_frozen_int4"):
        """Quantize active world model to symmetric signed int4 & freeze in OrganBank."""
        if self.model is None or self.active_rid is None:
            return {"frozen": False, "reason": "zero_neuron_model"}
        bits, nw, ns = quantize_module_int4_inplace(self.model)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        frozen_rec = FlowRecord(
            rid=organ_key,
            bits=int(bits),
            tier="topology",
            active=True,
            frozen=True,
            payload={"stage": self.active_stage, "n_weights": nw, "n_scales": ns},
        )
        res = self.edits.freeze_or_retire(
            rid=self.active_rid,
            frozen_record=frozen_rec,
            referee_refuted=False,
        )
        if res.ok:
            self.active_rid = organ_key
            self.active_bits = int(bits)
            self.frozen_int4_bits = int(bits)
            self.organ_bank[organ_key] = {
                "bits": int(bits),
                "stage": self.active_stage,
                "frozen": True,
            }
            self.pool.assert_invariants()
        return {
            "frozen": bool(res.ok),
            "reason": res.reason,
            "bits": int(bits),
            "pool_used_bits": self.pool.used_bits,
            "pool_free_bits": self.pool.free_bits,
        }

    @torch.no_grad()
    def _chunk_pred_error(self, obs_seq, act_seq, rew_seq, use_shift_organ=False):
        """Multi-step (H >= 4) prediction error on one observed trajectory chunk."""
        h_k = min(self.h_train, len(act_seq) - 1)
        ob_t = torch.from_numpy(obs_seq[: h_k + 2]).to(self.device)
        ac_t = torch.from_numpy(act_seq[: h_k + 1]).to(self.device)
        rw_t = torch.from_numpy(rew_seq[: h_k + 1] / self.r_scale).to(self.device)
        z_all = self.model.encode(ob_t)
        h = self.model.update_h(
            z_all[0:1], ac_t[0:1], torch.zeros((1, self.model.dh), device=self.device)
        )
        zc = z_all[1:2]
        err_z, err_r = 0.0, 0.0
        for k in range(h_k):
            ak = ac_t[1 + k : 2 + k]
            if use_shift_organ and self.shift_organ is not None:
                zc, h, rp = self.shift_organ.step_residual(self.model, zc, h, ak)
            else:
                zc, h, rp = self.model.step_latent(zc, h, ak)
            err_z += float(F.mse_loss(zc, z_all[2 + k : 3 + k]).item())
            err_r += float(F.mse_loss(rp, rw_t[1 + k : 2 + k]).item())
        return (err_z / max(1, h_k)) + 0.25 * (err_r / max(1, h_k))

    def calibrate_shift_baseline(self):
        """Record pre-shift multi-step error distribution for Layer 2A R monitoring."""
        errs = []
        h_k = self.h_train
        for eo, ea, er, _ in self.episodes[-min(3, len(self.episodes)) :]:
            for s in range(0, max(0, len(ea) - h_k - 1), 6):
                errs.append(self._chunk_pred_error(eo[s:], ea[s:], er[s:], False))
        if not errs:
            self.pre_shift_err_mu, self.pre_shift_err_sd = 0.1, 0.05
        else:
            self.pre_shift_err_mu = float(np.mean(errs))
            self.pre_shift_err_sd = max(0.015, float(np.std(errs)))
        self.shift_referee.reset_refute("dynamics_shift")
        self.shift_detected = False
        self.shift_detect_step = None
        return {"mu": self.pre_shift_err_mu, "sd": self.pre_shift_err_sd}

    def observe_online_shift_chunk(self, obs_seq, act_seq, rew_seq, step_idx=0):
        """Feed multi-step error into Layer 2A RestartSupermartingaleR & FixedShareOrganRouter."""
        e0 = self._chunk_pred_error(obs_seq, act_seq, rew_seq, use_shift_organ=False)
        mu = self.pre_shift_err_mu if self.pre_shift_err_mu is not None else 0.1
        sd = self.pre_shift_err_sd if self.pre_shift_err_sd is not None else 0.05
        z_score = max(0.0, (e0 - mu) / sd)
        # Null predictive density drops smoothly when z_score > 1.5; alt density stays moderate
        p_pred = max(0.02, math.exp(-0.5 * z_score * z_score))
        p_alt = 0.35
        self.shift_referee.observe_refute("dynamics_shift", p_pred=p_pred, p_alt=p_alt)
        refuted = bool(self.shift_referee.is_refuted("dynamics_shift"))
        if refuted and not self.shift_detected:
            self.shift_detected = True
            self.shift_detect_step = int(step_idx)

        router_w = (1.0, 0.0)
        if self.shift_organ is not None and self.shift_router is not None:
            e1 = self._chunk_pred_error(obs_seq, act_seq, rew_seq, use_shift_organ=True)
            scale = max(0.02, sd)
            f0 = math.exp(-min(12.0, e0 / scale))
            f1 = math.exp(-min(12.0, e1 / scale))
            self.shift_router.step([max(1e-6, f0), max(1e-6, f1)])
            router_w = tuple(float(w) for w in self.shift_router.weights)
            self.shift_router_history.append(
                {"step": int(step_idx), "e0": e0, "e1": e1, "w0": router_w[0], "w1": router_w[1]}
            )
        return {
            "e0": e0,
            "z_score": z_score,
            "refute_log2": float(self.shift_referee.refute_log2("dynamics_shift")),
            "refuted": refuted,
            "router_weights": router_w,
        }

    def sprout_shift_organ(self, width=40):
        """Sprout warm ResidualShiftOrgan into FlatBitPool + FixedShareOrganRouter (no wipe!)."""
        if self.model is None:
            return {"sprouted": False, "reason": "no_base_model"}
        organ1 = ResidualShiftOrgan(
            self.model.dz, self.model.dh, self.act_dim, width=width
        ).to(self.device)
        bits1 = organ1.estimated_int4_bits()
        rec1 = FlowRecord(
            rid="organ_1_shift_residual",
            bits=int(bits1),
            tier="activation",
            active=True,
            frozen=False,
            payload={"width": width},
        )
        res = self.edits.refine(rec1, ledger_saving=5.0, referee_ok=True)
        if not res.ok:
            return {"sprouted": False, "reason": res.reason, "needed_bits": bits1, "free_bits": self.pool.free_bits}
        self.pool.assert_invariants()
        self.shift_organ = organ1
        self.shift_opt = torch.optim.AdamW(self.shift_organ.parameters(), lr=1.5e-3, weight_decay=1e-3)
        self.shift_router = FixedShareOrganRouter(n_organs=2, horizon_n=120, exact=False)
        self.organ_bank["organ_1_shift_residual"] = {"bits": int(bits1), "frozen": False}
        return {
            "sprouted": True,
            "organ1_bits": int(bits1),
            "router_state_bits": self.shift_router.state_bits,
            "pool_used_bits": self.pool.used_bits,
            "pool_capacity_bits": self.pool.capacity_bits,
        }

    def train_shift_organ(self, post_shift_episodes, n_grad=45, batch_size=20):
        """Adapt ONLY ResidualShiftOrgan on post-shift data (frozen encoder & organ_0 untouched!)."""
        if self.shift_organ is None or not post_shift_episodes:
            return {"trained": False}
        self.model.eval()
        self.shift_organ.train()
        h_tr = self.h_train
        valid_eps = [e for e in post_shift_episodes if len(e[1]) > h_tr + 2]
        if not valid_eps:
            return {"trained": False}
        last_l = 0.0
        for _ in range(int(n_grad)):
            ob_s, ac_s, rw_s = [], [], []
            for _ in range(int(batch_size)):
                eo, ea, er, _ = valid_eps[int(self.rng.integers(0, len(valid_eps)))]
                s = int(self.rng.integers(0, len(ea) - h_tr - 1))
                ob_s.append(eo[s : s + h_tr + 2])
                ac_s.append(ea[s : s + h_tr + 1])
                rw_s.append(er[s : s + h_tr + 1] / self.r_scale)
            ob_t = torch.from_numpy(np.stack(ob_s)).to(self.device)
            ac_t = torch.from_numpy(np.stack(ac_s)).to(self.device)
            rw_t = torch.from_numpy(np.stack(rw_s)).to(self.device)
            bb = ob_t.shape[0]
            with torch.no_grad():
                z_all = self.model.encode(
                    ob_t.reshape(bb * (h_tr + 2), 10, 16, 16)
                ).reshape(bb, h_tr + 2, self.model.dz)
                h0 = self.model.update_h(
                    z_all[:, 0], ac_t[:, 0], torch.zeros((bb, self.model.dh), device=self.device)
                )
            zc, hc = z_all[:, 1], h0
            ld, lr_ = 0.0, 0.0
            for k in range(h_tr):
                zc, hc, rp = self.shift_organ.step_residual(self.model, zc, hc, ac_t[:, 1 + k])
                ld = ld + F.mse_loss(zc, z_all[:, 2 + k])
                lr_ = lr_ + F.smooth_l1_loss(rp, rw_t[:, 1 + k])
            loss = 2.5 * ld + 4.0 * lr_
            self.shift_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.shift_organ.parameters(), 4.0)
            self.shift_opt.step()
            last_l = float(loss.item())
        self.shift_organ.eval()
        # Append post-shift episodes (preserving pre-shift latent elites — zero wipe!)
        self.episodes.extend(post_shift_episodes)
        self.rebuild_latent_memory()
        return {"trained": True, "shift_loss": last_l}

    def clone_with_frozen_encoder(self, new_act_dim, new_seed=0):
        """Cross-task transfer: reuse frozen int4 visual CNN encoder in a new task organ."""
        if self.model is None:
            raise RuntimeError("Cannot transfer from 0-neuron model")
        dst = GrowingLatentWorldModel(
            act_dim=new_act_dim,
            b_core=self.b_core,
            device=str(self.device),
            colab_gpu=self.colab_gpu,
            use_firewall=self.use_firewall,
            eps_target=self.pressure.eps_target,
            delta_hyst=self.pressure.delta_hyst,
            h_train=self.h_train,
            h_plan=self.h_plan,
            seed=new_seed,
        )
        # Grow immediately to matching stage & copy frozen visual encoder weights!
        dst.b_lambda_certified = max(0.25, self.b_lambda_certified)
        target_stage = max(1, min(self.active_stage, len(dst.ladder)))
        spec = dst.ladder[target_stage - 1]
        mod, ema, _, _, _ = dst._init_stage_model(spec)
        _copy_overlap_weights(self.model.enc, mod.enc)
        for p in mod.enc.parameters():
            p.requires_grad_(False)
        ema = copy.deepcopy(mod.enc).to(dst.device)
        for p in ema.parameters():
            p.requires_grad_(False)
        # Train ONLY dynamics/reward/value/policy on the new task!
        wm_p = [
            p for n, p in mod.named_parameters()
            if (not n.startswith("pi.")) and (not n.startswith("enc."))
        ]
        rec = FlowRecord(
            rid=f"transfer_frozen_enc_s{target_stage}",
            bits=int(mod.estimated_int4_bits()),
            tier="topology",
            active=True,
            frozen=False,
            payload={"transferred_from_stage": self.active_stage},
        )
        ok, _ = dst.pool.commit([rec])
        assert ok, "FlatBitPool capacity exceeded during encoder transfer"
        dst.model = mod
        dst.enc_ema = ema
        dst.trainable_wm_params = wm_p
        dst.opt_wm = torch.optim.AdamW(wm_p, lr=3e-3, weight_decay=2e-4)
        dst.opt_pi = torch.optim.AdamW(mod.pi.parameters(), lr=2.5e-3, weight_decay=2e-4)
        dst.active_stage = target_stage
        dst.active_neurons = spec["neurons"]
        dst.active_bits = int(rec.bits)
        dst.active_rid = rec.rid
        return dst
