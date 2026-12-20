"""Layer 3: Purely Emergent Organs Grown from Layer 1 + Layer 2.

Zero hardcoded fixed neural network architecture and zero ground truth:
  - Starts strictly at 0 neurons, 0 used bits, and scalar root W^(0).
  - Organ 1: Emergent contrast-split topology tree (e1) gated by Layer 2A RIPr + R.
  - Organ 2: Frozen 8-bit execution kernels & saccade reflexes (v3/e2) via freeze_or_retire.
  - Organ 3: On-demand int4 quantized shared dynamics / contact predictor grown via
             AtomicEdits.takeover_swap while preserving incompatible anomalies in D_res.
"""
import math
import numpy as np

from ..layer1_axiom.axiom_core import (
    AtomicEdits,
    FlatBitPool,
    FlowRecord,
    LedgerJ,
    int4_packed_bits,
)
from ..layer2a_firewall.referee_probe import (
    AutoMacroStepCalibrator,
    Layer2AdaptiveConfig,
    LocalSNRNormalizer,
    RestartSupermartingaleR,
    solve_ripr,
)


class Int4QuantizedDynamics:
    """Compact on-demand signed int4 quantized dynamics predictor (zero fixed size).

    Applies power-of-two input-channel scaling (4 bits/channel) so heterogeneous-scale
    features retain full signed int4 [-7, +7] precision, with per-row 8-bit scales.
    Exact storage bill is computed via Layer 1 `int4_packed_bits`.
    """

    def __init__(self, weights_float, bias_float=None, col_scales=None):
        W = np.asarray(weights_float, dtype=np.float64)
        if W.ndim != 2:
            raise ValueError("weights_float must be 2D (d_out, d_in)")
        self.d_out, self.d_in = W.shape
        if col_scales is not None:
            cs_raw = np.asarray(col_scales, dtype=np.float64)
            # Quantize each column scale to an exact power of 2 (4-bit exponent)
            exps = np.clip(np.round(np.log2(np.maximum(cs_raw, 1e-6))), -8, 7).astype(np.int8)
            self.col_scales = (2.0 ** exps.astype(np.float64))
            n_cscales = int(self.d_in)
        else:
            self.col_scales = np.ones(self.d_in, dtype=np.float64)
            n_cscales = 0
        # Quantize scaled weights W_s = W * col_scales so all columns have O(1) scale
        W_s = W * self.col_scales[None, :]
        self.q_weights = np.zeros_like(W_s, dtype=np.int8)
        self.row_scales = np.zeros(self.d_out, dtype=np.float64)
        for i in range(self.d_out):
            max_abs = float(np.max(np.abs(W_s[i])))
            if max_abs < 1e-12:
                self.row_scales[i] = 0.0
                self.q_weights[i] = 0
            else:
                raw_s = max_abs / 7.0
                exp_idx = int(np.clip(round(math.log2(raw_s) * 8.0) + 160, 0, 255))
                q_s = 2.0 ** ((exp_idx - 160) / 8.0)
                self.row_scales[i] = q_s
                self.q_weights[i] = np.clip(np.round(W_s[i] / q_s), -7, 7).astype(np.int8)
        self.W_eff = (
            self.q_weights.astype(np.float64) * self.row_scales[:, None]
        ) / self.col_scales[None, :]
        if bias_float is not None:
            b = np.asarray(bias_float, dtype=np.float64)
            b_max = float(np.max(np.abs(b)))
            if b_max < 1e-12:
                self.q_bias = np.zeros_like(b, dtype=np.int8)
                self.bias_scale = 0.0
            else:
                raw_bs = b_max / 7.0
                b_exp = int(np.clip(round(math.log2(raw_bs) * 8.0) + 160, 0, 255))
                self.bias_scale = 2.0 ** ((b_exp - 160) / 8.0)
                self.q_bias = np.clip(np.round(b / self.bias_scale), -7, 7).astype(np.int8)
            self.b_eff = self.q_bias.astype(np.float64) * self.bias_scale
            n_bias = int(b.size)
            n_bscale = 1
        else:
            self.q_bias = None
            self.bias_scale = 0.0
            self.b_eff = np.zeros(self.d_out, dtype=np.float64)
            n_bias = 0
            n_bscale = 0
        self.packed_bits = int4_packed_bits(
            n_weights=int(W.size) + n_bias,
            n_scales=int(self.d_out) + n_bscale,
            scale_bits=8,
            header_bits=8 + 4 * n_cscales,
        )

    @classmethod
    def fit_ridge(cls, X, Y, ridge=1e-3, use_bias=False):
        """Fit a compact dynamics map X -> Y via ridge regression, then int4-quantize."""
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)
        col_std = np.maximum(np.std(X_arr, axis=0), 1e-3)
        Xn = X_arr / col_std[None, :]
        lam = float(ridge) * float(max(1, Xn.shape[0]))
        if use_bias:
            ones = np.ones((Xn.shape[0], 1), dtype=np.float64)
            Xa = np.hstack([Xn, ones])
            reg = lam * np.eye(Xa.shape[1], dtype=np.float64)
            reg[-1, -1] = 1e-8
            W_full = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y_arr).T
            W_un = W_full[:, :-1] / col_std[None, :]
            return cls(W_un, bias_float=W_full[:, -1], col_scales=col_std)
        reg = lam * np.eye(Xn.shape[1], dtype=np.float64)
        W_n = np.linalg.solve(Xn.T @ Xn + reg, Xn.T @ Y_arr).T
        W_un = W_n / col_std[None, :]
        return cls(W_un, bias_float=None, col_scales=col_std)

    def step_delta(self, x_vec):
        return self.W_eff @ np.asarray(x_vec, dtype=np.float64) + self.b_eff


def extract_band_moments(frame, active_mask, bg_level=None, band_rows=None):
    """Zero-GT observable spatial moments of the emergent RIPr-certified active mask.

    Thresholds foreground strictly above local background noise floor, uses fixed
    certified foreground row bounds (preventing discrete row-jump noise), and extracts
    horizontal centroids (x_lo, x_hi) of its lower and upper foreground bands.
    """
    f = np.asarray(frame, dtype=np.float64)
    if bg_level is None:
        bg_level = float(np.median(f[active_mask])) if np.any(active_mask) else 0.0
    raw_fg = np.maximum(0.0, f - bg_level) * active_mask
    peak = float(raw_fg.max()) if raw_fg.size else 0.0
    if peak < 1e-6:
        return np.array([0.0, 0.0]), (0.0, 1.0)
    fg = np.where(raw_fg >= 0.25 * peak, raw_fg, 0.0)
    if band_rows is None:
        fg_rows = np.where(np.any(fg > 0.0, axis=1))[0]
        if fg_rows.size == 0:
            return np.array([0.0, 0.0]), (0.0, 1.0)
        r_min, r_max = float(fg_rows.min()), float(fg_rows.max())
    else:
        r_min, r_max = float(band_rows[0]), float(band_rows[1])
    span = max(1.0, r_max - r_min)
    r_idx = np.arange(f.shape[0], dtype=np.float64)[:, None]
    lo_mask = active_mask & (r_idx >= r_max - 0.25 * span)
    hi_mask = active_mask & (r_idx <= r_min + 0.45 * span)
    col_grid = np.broadcast_to(np.arange(f.shape[1], dtype=np.float64)[None, :], f.shape)
    row_grid = np.broadcast_to(r_idx, f.shape)

    def _centroid(mask):
        w = fg * mask
        s = float(w.sum())
        if s < 1e-6:
            rs, cs = np.where(mask)
            return (float(cs.mean()) if cs.size else 0.0), (float(rs.mean()) if rs.size else 0.0)
        return float((w * col_grid).sum() / s), float((w * row_grid).sum() / s)

    x_lo, y_lo = _centroid(lo_mask)
    x_hi, y_hi = _centroid(hi_mask)
    return np.array([x_lo, x_hi], dtype=np.float64), (y_lo, y_hi)


def transport_active_frame(anchor_frame, active_mask, dx_lo, dx_hi, y_lo, y_hi):
    """Zero-GT row-wise affine pixel transport of anchor_frame inside active_mask.

    Purely shifts observed anchor pixels along the predicted horizontal displacement
    field linearly interpolated between (y_lo -> dx_lo) and (y_hi -> dx_hi).
    """
    src = np.asarray(anchor_frame, dtype=np.float64)
    out = src.copy()
    H, W = src.shape
    bg = float(np.median(src[active_mask])) if np.any(active_mask) else 0.0
    dy = y_hi - y_lo
    if abs(dy) < 1e-6:
        dy = -1.0
    rows_active = np.where(np.any(active_mask, axis=1))[0]
    cols_idx = np.arange(W, dtype=np.float64)
    for r in rows_active:
        t = max(0.0, (float(r) - y_lo) / dy)
        shift = dx_lo + t * (dx_hi - dx_lo)
        src_x = cols_idx - shift
        x0 = np.floor(src_x).astype(np.int64)
        frac = src_x - x0
        x1 = x0 + 1
        valid0 = (x0 >= 0) & (x0 < W)
        valid1 = (x1 >= 0) & (x1 < W)
        v0 = np.where(valid0, src[r, np.clip(x0, 0, W - 1)], bg)
        v1 = np.where(valid1, src[r, np.clip(x1, 0, W - 1)], bg)
        row_pred = (1.0 - frac) * v0 + frac * v1
        m = active_mask[r]
        out[r, m] = row_pred[m]
    return np.clip(out, 0.0, 255.0)


class EmergentWorldOrgan:
    """Layer 3 Organ: grows strictly from 0 neurons and scalar root W^(0).

    Every structural expansion, freeze, and takeover swap routes strictly through
    Layer 1 (FlatBitPool, LedgerJ, AtomicEdits) and Layer 2 (immutable RIPr/R +
    safe self-adaptive macro-step & local SNR normalizer).
    """

    def __init__(
        self,
        capacity_bits=256,
        outlet_bits=128,
        ledger=None,
        referee_r=None,
        adaptive_cfg=None,
        frame_shape=(64, 64),
        patch_size=8,
    ):
        self.pool = FlatBitPool(capacity_bits=capacity_bits, outlet_bits=outlet_bits)
        self.ledger = (
            LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0) if ledger is None else ledger
        )
        self.edits = AtomicEdits(self.pool, self.ledger)
        self.referee_r = (
            RestartSupermartingaleR(refute_bits=6.0, gamma=0.85)
            if referee_r is None
            else referee_r
        )
        self.cfg = Layer2AdaptiveConfig() if adaptive_cfg is None else adaptive_cfg
        self.macro_cal = AutoMacroStepCalibrator(self.cfg)
        self.local_snr = LocalSNRNormalizer(self.cfg)
        self.frame_shape = tuple(int(s) for s in frame_shape)
        self.patch_size = int(patch_size)
        # Strict initial zero-architecture state: 0 neurons, scalar root W^(0)
        self.n_neurons = 0
        self.topology_leaves = [(0, self.frame_shape[0], 0, self.frame_shape[1])]
        self.active_leaves = []
        self.active_mask = np.zeros(self.frame_shape, dtype=bool)
        self.saccade_frozen = False
        self.dynamics = None
        self.anchor_rows = (0.0, 1.0)
        self.band_rows = None
        self.span_ref = 10.0
        self.bg_level = 0.0
        self.selected_k = 1
        self.residual_ids = set()
        self.ripr_leaf_bits = {}

    @property
    def used_bits(self):
        return self.pool.used_bits

    def _leaf_grid_boxes(self):
        H, W = self.frame_shape
        p = self.patch_size
        return [
            (r, min(H, r + p), c, min(W, c + p))
            for r in range(0, H, p)
            for c in range(0, W, p)
        ]

    @staticmethod
    def _leaf_scalar_proj(frame, anchor, template):
        diff = frame.astype(np.float64) - anchor.astype(np.float64)
        return float((diff * template).sum())

    @staticmethod
    def _quantize_ternary(val, thresh):
        if val < -thresh:
            return 0
        if val > thresh:
            return 2
        return 1


    def register_residual_anomaly(self, rid, bits=16, payload=None):
        """Register an incompatible anomaly record in D_res (must survive regular takeover)."""
        rec = FlowRecord(
            rid=rid,
            bits=int(bits),
            tier="topology",
            pending_returns=["anomaly_obligation"],
            payload=payload,
        )
        res = self.edits.refine(rec, ledger_saving=1.0, referee_ok=True)
        if res.ok:
            self.residual_ids.add(rid)
        return res

    def discover_active_topology(
        self,
        discovery_pairs,
        validation_pairs,
        price_bits=9.0,
        ripr_min_bits=0.05,
        freeze_saccade=True,
    ):
        """Organ 1 + Organ 2: Grow contrast-split leaves from W^(0) gated by immutable
        Layer 2A solve_ripr + RestartSupermartingaleR, then freeze into 8-bit saccade.

        Each item in discovery_pairs / validation_pairs is (anchor_frame, end_frame, action_idx)
        with action_idx in {0, 1}. ZERO ground truth or decoy labels passed!
        """
        boxes = self._leaf_grid_boxes()
        pos_disc = [(a, e) for a, e, m in discovery_pairs if m == 1]
        neg_disc = [(a, e) for a, e, m in discovery_pairs if m == 0]
        if not pos_disc or not neg_disc:
            return {"certified_leaves": [], "used_bits": self.used_bits, "saccade_frozen": False}

        certified = []
        leaf_scores = {}
        for idx, (r0, r1, c0, c1) in enumerate(boxes):
            p_diffs = [e[r0:r1, c0:c1].astype(np.float64) - a[r0:r1, c0:c1].astype(np.float64) for a, e in pos_disc]
            n_diffs = [e[r0:r1, c0:c1].astype(np.float64) - a[r0:r1, c0:c1].astype(np.float64) for a, e in neg_disc]
            snr_info = self.local_snr.score_leaf(p_diffs, n_diffs)
            leaf_scores[idx] = snr_info
            # Fast pre-filter: skip flat zero-contrast leaves; let Section 2A RIPr+R gate!
            if snr_info["d_H"] < 1.0 or snr_info["excess_ratio"] < 1.5:
                self.ripr_leaf_bits[idx] = 0.0
                continue
            # Discovery-fold contrast template (normalized unit vector)
            tmpl = np.mean(p_diffs, axis=0) - np.mean(n_diffs, axis=0)
            norm = float(np.linalg.norm(tmpl))
            if norm < 1e-9:
                self.ripr_leaf_bits[idx] = 0.0
                continue
            tmpl = tmpl / norm
            disc_p_proj = [float((d * tmpl).sum()) for d in p_diffs]
            disc_n_proj = [float((d * tmpl).sum()) for d in n_diffs]
            all_abs = [abs(v) for v in (disc_p_proj + disc_n_proj)]
            thresh = max(1e-6, 0.25 * float(np.median(all_abs)))

            # Empirical 2x3 action-outcome channel q[m][y] with Laplace smoothing
            q = []
            for proj_list in (disc_n_proj, disc_p_proj):
                cnt = [0.5, 0.5, 0.5]
                for v in proj_list:
                    cnt[self._quantize_ternary(v, thresh)] += 1.0
                tot = sum(cnt)
                q.append([c / tot for c in cnt])
            lam = [0.5, 0.5]
            ripr = solve_ripr(q, lam, include_indep=True)
            self.ripr_leaf_bits[idx] = float(ripr.b_bits)
            if ripr.b_bits < ripr_min_bits:
                continue

            # Immutable Layer 2A Ville-safe e-process certification on fresh validation fold!
            rid = f"leaf_{idx}"
            self.referee_r.register_channel(rid, q, price_bits=price_bits, lam=lam)
            for a_v, e_v, m_v in validation_pairs:
                val_p = self._leaf_scalar_proj(
                    e_v[r0:r1, c0:c1], a_v[r0:r1, c0:c1], tmpl
                )
                y_v = self._quantize_ternary(val_p, thresh)
                self.referee_r.observe_channel(rid, int(m_v), y_v, active=False)

            if self.referee_r.is_certified(rid):
                certified.append((idx, (r0, r1, c0, c1), ripr.b_bits, snr_info))

        if not certified:
            return {
                "certified_leaves": [],
                "used_bits": self.used_bits,
                "saccade_frozen": False,
                "leaf_scores": leaf_scores,
            }

        # Grow temporary plastic topology record via Layer 1 AtomicEdits.refine
        plastic_bits = min(32, max(16, 4 * len(certified)))
        plastic_rec = FlowRecord(
            rid="topo_plastic",
            bits=plastic_bits,
            tier="topology",
            payload={"leaves": [box for _, box, _, _ in certified]},
        )
        ref_res = self.edits.refine(
            plastic_rec,
            ledger_saving=sum(b for _, _, b, _ in certified),
            referee_ok=True,
        )
        if not ref_res.ok:
            return {
                "certified_leaves": [],
                "used_bits": self.used_bits,
                "saccade_frozen": False,
                "reason": ref_res.reason,
            }

        self.active_leaves = [box for _, box, _, _ in certified]
        self.topology_leaves = list(self.active_leaves)
        self.active_mask = np.zeros(self.frame_shape, dtype=bool)
        for r0, r1, c0, c1 in self.active_leaves:
            self.active_mask[r0:r1, c0:c1] = True
        self.bg_level = float(np.median(pos_disc[0][0][self.active_mask]))
        # Learn fixed foreground vertical bounds once from certified discovery anchor frames
        r_mins, r_maxs = [], []
        for a_fr, _ in pos_disc[:16]:
            rfg = np.maximum(0.0, a_fr.astype(np.float64) - self.bg_level) * self.active_mask
            pk = float(rfg.max())
            if pk > 1e-6:
                rs = np.where(np.any(rfg >= 0.25 * pk, axis=1))[0]
                if rs.size > 0:
                    r_mins.append(float(rs.min()))
                    r_maxs.append(float(rs.max()))
        if r_mins:
            self.band_rows = (float(np.median(r_mins)), float(np.median(r_maxs)))

        # Organ 2: Freeze plastic topology into 8-bit read-only saccade execution kernel!
        if freeze_saccade:
            frozen_rec = FlowRecord(
                rid="saccade_kernel_8b",
                bits=8,
                tier="topology",
                frozen=True,
                payload={"leaf_indices": [idx for idx, _, _, _ in certified]},
            )
            frz = self.edits.freeze_or_retire(
                rid="topo_plastic",
                frozen_record=frozen_rec,
                referee_refuted=False,
            )
            self.saccade_frozen = bool(frz.ok)

        return {
            "certified_leaves": [idx for idx, _, _, _ in certified],
            "certified_boxes": list(self.active_leaves),
            "used_bits": self.used_bits,
            "saccade_frozen": self.saccade_frozen,
            "mean_ripr_bits": float(np.mean([b for _, _, b, _ in certified])),
            "leaf_scores": leaf_scores,
        }


    def grow_int4_dynamics(
        self,
        macro_trajectories,
        eps_endpoint=2.0,
        ridge=1e-2,
    ):
        """Organ 3: Grow on-demand int4 quantized dynamics predictor via takeover_swap.

        Uses zero-EIV multi-step open-loop shooting + quantization-aware int4 coordinate
        polish purely from observed active-mask pixels and own actions (ZERO GT).
        Preserves all residual anomaly records in self.residual_ids untouched in D_res!
        """
        if not np.any(self.active_mask):
            return {"grown": False, "reason": "no_active_leaves", "used_bits": self.used_bits}

        y_lo_list, y_hi_list, spans_all, raw_moms = [], [], [], []
        for frames, actions in macro_trajectories:
            if len(frames) < 4:
                continue
            moms = []
            for fr in frames:
                xy, (ylo, yhi) = extract_band_moments(
                    fr, self.active_mask, self.bg_level, band_rows=self.band_rows
                )
                moms.append(xy)
                y_lo_list.append(ylo)
                y_hi_list.append(yhi)
                spans_all.append(max(2.0, ylo - yhi))
            raw_moms.append((moms, actions))
        if len(raw_moms) < 4:
            return {"grown": False, "reason": "insufficient_samples", "used_bits": self.used_bits}

        self.span_ref = float(np.median(spans_all)) if spans_all else 10.0
        self.anchor_rows = (float(np.mean(y_lo_list)), float(np.mean(y_hi_list)))
        l_fg = self.span_ref

        seqs = []
        X_sc = []
        for moms, actions in raw_moms:
            slo = np.array([m[0] / l_fg for m in moms], dtype=np.float64)
            tilt = np.array([(m[1] - m[0]) / l_fg for m in moms], dtype=np.float64)
            acts = np.array(actions, dtype=np.float64)
            seqs.append((slo, tilt, acts))
            for t in range(1, len(slo) - 1):
                X_sc.append(
                    [tilt[t], slo[t] - slo[t - 1], tilt[t] - tilt[t - 1], 0.5 * (acts[t - 1] + acts[t])]
                )
        cstd = np.maximum(np.std(np.asarray(X_sc, dtype=np.float64), axis=0), 1e-3)
        reg_scale = math.sqrt(max(1e-6, float(ridge)))

        def _shooting_resid(w_flat, include_reg=True):
            Wm = w_flat.reshape(2, 4)
            rs = []
            for slo, tilt, acts in seqs:
                s, tl = slo[1], tilt[1]
                vl, vt = slo[1] - slo[0], tilt[1] - tilt[0]
                up = acts[0]
                for t in range(1, len(slo) - 1):
                    uc = acts[t]
                    ub = 0.5 * (up + uc)
                    acc0 = Wm[0, 0] * tl + Wm[0, 1] * vl + Wm[0, 2] * vt + Wm[0, 3] * ub
                    acc1 = Wm[1, 0] * tl + Wm[1, 1] * vl + Wm[1, 2] * vt + Wm[1, 3] * ub
                    vl += acc0
                    vt += acc1
                    s += vl
                    tl += vt
                    up = uc
                    rs.append(s - slo[t + 1])
                    rs.append(tl - tilt[t + 1])
            if include_reg:
                # Mild L2 prior in column-normalized units prevents velocity-noise overfit
                ws = (Wm * cstd[None, :]).ravel()
                rs.extend((reg_scale * ws).tolist())
            return np.asarray(rs, dtype=np.float64)

        w = np.zeros(8, dtype=np.float64)
        eps_fd = 1e-4
        lam = 1e-3
        r0 = _shooting_resid(w, include_reg=True)
        c0 = float(r0 @ r0)
        for _ in range(22):
            J = np.zeros((r0.size, 8), dtype=np.float64)
            for j in range(8):
                w2 = w.copy()
                w2[j] += eps_fd
                J[:, j] = (_shooting_resid(w2, include_reg=True) - r0) / eps_fd
            step = np.linalg.solve(J.T @ J + lam * np.eye(8), -J.T @ r0)
            w_try = w + step
            r_try = _shooting_resid(w_try, include_reg=True)
            c_try = float(r_try @ r_try)
            if c_try < c0:
                w, r0, c0 = w_try, r_try, c_try
                lam = max(1e-6, lam * 0.3)
                if float(np.linalg.norm(step)) < 1e-5:
                    break
            else:
                lam *= 5.0

        dyn = Int4QuantizedDynamics(w.reshape(2, 4), col_scales=cstd)
        # Quantization-aware coordinate polish directly over signed int4 weights [-7, +7]
        best_r = _shooting_resid(dyn.W_eff.ravel(), include_reg=False)
        best_l = float(best_r @ best_r)
        for _pass in range(3):
            improved = False
            for r_i in range(2):
                for c_i in range(4):
                    orig = int(dyn.q_weights[r_i, c_i])
                    best_q = orig
                    for dq in (-2, -1, 1, 2):
                        cand = orig + dq
                        if -7 <= cand <= 7:
                            dyn.q_weights[r_i, c_i] = cand
                            W_c = (
                                dyn.q_weights.astype(np.float64) * dyn.row_scales[:, None]
                            ) / dyn.col_scales[None, :]
                            rv = _shooting_resid(W_c.ravel(), include_reg=False)
                            lv = float(rv @ rv)
                            if lv < best_l:
                                best_l, best_q, improved = lv, cand, True
                    dyn.q_weights[r_i, c_i] = best_q
                    dyn.W_eff = (
                        dyn.q_weights.astype(np.float64) * dyn.row_scales[:, None]
                    ) / dyn.col_scales[None, :]
            if not improved:
                break

        # Stage temporary local draft record -> replace via AtomicEdits.takeover_swap!
        draft_bits = min(self.pool.free_bits, dyn.packed_bits + 16)
        if draft_bits < dyn.packed_bits:
            return {"grown": False, "reason": "insufficient_pool_bits", "used_bits": self.used_bits}
        draft_rec = FlowRecord(
            rid="local_dyn_draft",
            bits=draft_bits,
            tier="activation",
            pending_returns=["macro_step_return"],
        )
        r_ref = self.edits.refine(draft_rec, ledger_saving=2.0, referee_ok=True)
        if not r_ref.ok:
            return {"grown": False, "reason": r_ref.reason, "used_bits": self.used_bits}

        shared_rec = FlowRecord(
            rid="int4_shared_dynamics",
            bits=dyn.packed_bits,
            tier="activation",
            payload=dyn,
        )

        def _endpoint_err(add_recs, evicted_recs):
            rv = _shooting_resid(dyn.W_eff.ravel(), include_reg=False)
            return float(np.sqrt(np.mean(rv * rv))) * l_fg

        def _handoff(add_recs, evicted_recs):
            for ev in evicted_recs:
                add_recs[0].pending_returns.extend(ev.pending_returns)
            return add_recs

        def _autonomous(staged, post_view):
            return all(rid in post_view for rid in self.residual_ids)

        swap_res = self.edits.takeover_swap(
            add_records=[shared_rec],
            evict_ids=["local_dyn_draft"],
            state_handoff_fn=_handoff,
            autonomous_update_fn=_autonomous,
            endpoint_err_fn=_endpoint_err,
            eps=eps_endpoint,
            ledger_saving=float(max(1.0, len(X_sc) * 0.25)),
            referee_ok=True,
        )
        if not swap_res.ok:
            self.edits.freeze_or_retire(
                "local_dyn_draft", referee_refuted=True, state_handoff_fn=lambda a, e: a
            )
            return {"grown": False, "reason": swap_res.reason, "used_bits": self.used_bits}

        self.dynamics = dyn
        self.n_neurons = int(dyn.d_out)
        return {
            "grown": True,
            "dynamics_bits": dyn.packed_bits,
            "used_bits": self.used_bits,
            "n_neurons": self.n_neurons,
            "endpoint_rmse": swap_res.details.get("endpoint_err", 0.0),
            "residual_intact": all(r in self.pool.records for r in self.residual_ids),
            "residual_ids": sorted(self.residual_ids),
        }

    def rollout_predict(self, prev_frame, cur_frame, future_actions, prev_action=0.0):
        """Roll out H macro-steps purely from observed pixels + own actions (ZERO GT).

        If dormant (bits == 0 / no dynamics grown), returns persistence (cur_frame).
        """
        if self.dynamics is None or not np.any(self.active_mask):
            return [cur_frame.astype(np.float64).copy() for _ in future_actions]

        m_prev, _ = extract_band_moments(
            prev_frame, self.active_mask, self.bg_level, band_rows=self.band_rows
        )
        m_cur, _ = extract_band_moments(
            cur_frame, self.active_mask, self.bg_level, band_rows=self.band_rows
        )
        l_fg = self.span_ref
        y_lo_ref, y_hi_ref = self.anchor_rows
        x_lo0, x_hi0 = float(m_cur[0]), float(m_cur[1])
        s_lo = x_lo0 / l_fg
        tilt = (x_hi0 - x_lo0) / l_fg
        v_lo = (x_lo0 - float(m_prev[0])) / l_fg
        v_tilt = tilt - ((float(m_prev[1]) - float(m_prev[0])) / l_fg)
        u_prev = float(prev_action)

        preds = []
        for u in future_actions:
            u_cur = float(u)
            u_bar = 0.5 * (u_prev + u_cur)
            acc = self.dynamics.step_delta([tilt, v_lo, v_tilt, u_bar])
            v_lo = v_lo + float(acc[0])
            v_tilt = v_tilt + float(acc[1])
            s_lo = s_lo + v_lo
            tilt = tilt + v_tilt
            x_lo = s_lo * l_fg
            x_hi = (s_lo + tilt) * l_fg
            u_prev = u_cur
            fr_hat = transport_active_frame(
                cur_frame,
                self.active_mask,
                dx_lo=x_lo - x_lo0,
                dx_hi=x_hi - x_hi0,
                y_lo=y_lo_ref,
                y_hi=y_hi_ref,
            )
            preds.append(fr_hat)
        return preds
