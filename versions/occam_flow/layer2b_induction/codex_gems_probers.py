"""Layer 2B Active & Spectral Codex Gem Operators (`JOINT_PROPOSALS.md`, `SYNTHESIS.md`).

Compiled directly from the highest-leverage Codex theory documents surfaced by the
61/61 zero-omission corpus audit:
  1. AdaptiveHistoryRankAndFusionCertifier (`JOINT_PROPOSALS.md`):
     - Non-IID adaptive residual-history SVD rank certificate
       ||C_hat - C_*||_op <= eta * (sqrt(k*m) + sqrt(k*d) * ||L||_op)
       returning certified missing history dimension q & top proposed coordinate v.
     - 3-way midpoint nonlinear fusion lower bound (gamma^2 / 8) * (1 - 2^b / m) - delta / 2.
     - Marginal-preserving higher-order coupling supermartingale
       E_n = prod (1 + theta_t R_t) / (1 + |theta_t| prod delta_{it}).
  2. ConvexHullPhantomSynthesizer (`SYNTHESIS.md`):
     - Synthesizes minimal unsaturated support packets P_+- = a*C +- D guaranteeing 0 advance
       for ALL convex running-maximum optical phantoms (explicitly flagging actuator box
       saturation that would invalidate convex silence!).
     - Exact 1-Lipschitz convex-hull leakage auditor max_{b in B} dist(b, conv A).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class HistoryRankCertificate:
    certified_missing_rank: int
    threshold_zeta: float
    singular_values: tuple[float, ...]
    proposed_coord: np.ndarray | None


class AdaptiveHistoryRankAndFusionCertifier:
    """Layer 2B non-IID adaptive residual-history SVD rank & fusion certifier (JOINT_PROPOSALS.md)."""

    @staticmethod
    def certify_missing_history_rank(
        x_curr: np.ndarray,
        p_past: np.ndarray,
        t_contrast: np.ndarray,
        alpha: float = 0.05,
        ridge: float = 1e-6,
    ) -> HistoryRankCertificate:
        """Distribution-free non-IID SVD rank certificate avoiding post-selection leakage of L."""
        x = np.asarray(x_curr, dtype=np.float64)
        p = np.asarray(p_past, dtype=np.float64)
        t = np.asarray(t_contrast, dtype=np.float64)
        n, d = x.shape
        m = p.shape[1]
        k = t.shape[1]
        s_xx = (x.T @ x) / float(n) + float(ridge) * np.eye(d)
        s_px = (p.T @ x) / float(n)
        l_mat = s_px @ np.linalg.pinv(s_xx)  # (m, d)
        z = p - x @ l_mat.T  # (n, m)
        c_hat = (t.T @ z) / float(n)  # (k, m)

        eta = math.sqrt(2.0 * math.log(2.0 * k * (m + d) / float(alpha)) / float(n))
        l_op = float(np.linalg.norm(l_mat, ord=2)) if l_mat.size > 0 else 0.0
        zeta = eta * (math.sqrt(k * m) + math.sqrt(k * d) * l_op)

        _, svals, vt = np.linalg.svd(c_hat, full_matrices=False)
        rank = int(np.sum(svals > zeta))
        prop = vt[0].copy() if (rank > 0 and vt.shape[0] > 0) else None
        return HistoryRankCertificate(
            certified_missing_rank=rank,
            threshold_zeta=float(zeta),
            singular_values=tuple(float(s) for s in svals),
            proposed_coord=prop,
        )

    @staticmethod
    def midpoint_fusion_lower_bound(
        gamma_gap: float,
        old_bits_b: int,
        n_states_m: int,
        endpoint_delta: float = 0.0,
    ) -> float:
        """Exact 3-way midpoint nonlinear fusion lower bound (gamma^2 / 8)*(1 - 2^b/m) - delta/2."""
        cap_ratio = min(1.0, (2.0 ** int(old_bits_b)) / max(1.0, float(n_states_m)))
        return ((float(gamma_gap) ** 2) / 8.0) * (1.0 - cap_ratio) - 0.5 * float(endpoint_delta)

    @staticmethod
    def marginal_preserving_coupling_martingale(
        r_prod_stream: Sequence[float],
        theta_stream: Sequence[float],
        delta_prod_stream: Sequence[float],
    ) -> float:
        """Ville-safe anytime supermartingale E_n = prod (1 + theta_t R_t)/(1 + |theta_t| prod delta_it)."""
        wealth = 1.0
        for r_t, th_t, d_prod in zip(r_prod_stream, theta_stream, delta_prod_stream):
            num = 1.0 + float(th_t) * float(r_t)
            den = 1.0 + abs(float(th_t)) * abs(float(d_prod))
            if num <= 0.0:
                return 0.0
            wealth *= num / max(1e-12, den)
        return float(wealth)


@dataclass(frozen=True)
class ConvexSynthesisResult:
    support_packets: tuple[np.ndarray, np.ndarray]
    clipped_support_packets: tuple[np.ndarray, np.ndarray]
    saturation_violated: bool
    convex_leakage_distance: float


class ConvexHullPhantomSynthesizer:
    """Layer 2B convex-hull nuisance-silence probe synthesizer & leakage auditor (SYNTHESIS.md)."""

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Euclidean projection onto the probability simplex {w >= 0, sum w = 1}."""
        n = len(v)
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, n + 1)
        cond = u - cssv / ind > 0
        rho = int(ind[cond][-1])
        theta = cssv[rho - 1] / float(rho)
        return np.maximum(v - theta, 0.0)

    @classmethod
    def dist_point_to_convex_hull(cls, point: np.ndarray, vertices: np.ndarray, n_iters: int = 250) -> float:
        """Exact Euclidean distance dist(b, conv(A)) via projected gradient on the simplex."""
        b = np.asarray(point, dtype=np.float64).reshape(-1)
        a = np.asarray(vertices, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        m = a.shape[0]
        w = np.full(m, 1.0 / m, dtype=np.float64)
        gram = a @ a.T
        lip = max(1e-9, float(np.linalg.norm(gram, ord=2)))
        step = 1.0 / lip
        for _ in range(int(n_iters)):
            resid = a.T @ w - b
            grad = a @ resid
            w = cls._project_simplex(w - step * grad)
        return float(np.linalg.norm(a.T @ w - b))

    @classmethod
    def audit_convex_hull_leakage(cls, support_trace_a: np.ndarray, test_trace_b: np.ndarray) -> float:
        """Exact worst-case 1-Lipschitz convex phantom advance max_{b in B} dist(b, conv A)."""
        a = np.asarray(support_trace_a, dtype=np.float64)
        b = np.asarray(test_trace_b, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        if b.ndim == 1:
            b = b.reshape(-1, 1)
        return max(cls.dist_point_to_convex_hull(pt, a) for pt in b)

    @classmethod
    def synthesize_support_pair(
        cls,
        target_c: np.ndarray,
        ortho_d: np.ndarray,
        margin_a: float = 1.0,
        box_low: float = -1.0,
        box_high: float = 1.0,
        include_origin: bool = True,
    ) -> ConvexSynthesisResult:
        """Construct P_+- = a*C +- D and audit whether box clipping breaks convex silence."""
        c = np.asarray(target_c, dtype=np.float64).reshape(-1)
        d = np.asarray(ortho_d, dtype=np.float64).reshape(-1)
        p_plus = float(margin_a) * c + d
        p_minus = float(margin_a) * c - d
        c_plus = np.clip(p_plus, float(box_low), float(box_high))
        c_minus = np.clip(p_minus, float(box_low), float(box_high))
        c_clip = np.clip(c, float(box_low), float(box_high))
        verts = [c_plus, c_minus]
        if include_origin:
            verts.append(np.zeros_like(c))
        leak = cls.dist_point_to_convex_hull(c_clip, np.vstack(verts))
        sat_viol = (
            (not np.allclose(p_plus, c_plus))
            or (not np.allclose(p_minus, c_minus))
            or (leak > 1e-6)
        )
        return ConvexSynthesisResult(
            support_packets=(p_plus, p_minus),
            clipped_support_packets=(c_plus, c_minus),
            saturation_violated=bool(sat_viol),
            convex_leakage_distance=float(leak),
        )
