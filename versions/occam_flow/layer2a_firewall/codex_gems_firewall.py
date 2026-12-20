"""Layer 2A Write-Locked Codex Gem Firewalls — Pure Python Stdlib ONLY.

Compiled directly from the highest-leverage Codex theory documents surfaced by the
61/61 zero-omission corpus audit:
  1. SinglePathSelfEditFirewall (`INTERVENTION.md`):
     Single-path off-policy (Z +- B) bracket + Hoeffding h_n; consistent 2^J - 2 = 6-symbol
     Founder/Parent/Child lottery coder enforcing exact additivity Z_01 + Z_12 = Z_02;
     founder-anchored multi-edit drift telescope defeating 3-program edit cycles.
  2. LawPersistenceAndResidualFloorGuard (`LAW_PERSISTENCE.md`):
     1-transient-bit old-law-persistence vs new-law supermartingale test (with calibration
     drift safety beta and abstention when p_0 >= 1/2); challenger-free self-exposed
     remaining-error floor s_* from first moment u and adjacent-pair product c.
  3. SharedTrajectoryPartitionPricer (`SHARED_TRAJECTORY.md`):
     Simultaneous K-policy single-trajectory partition-cell estimator d_hat_{ij},
     exact Rao-Blackwell pooled-ticket variance saving, sqrt(m(K-m)) minimax split
     weights, and common-uncertainty lower bound.
  4. CutMemoryAndChannelMergeGate (`PROBE.md`):
     Cross-cut memory necessity impossibility bound (sup v_pi <= min(1, 3/2 - r) and
     I(H; V | C, X) >= 1 - h_2(1/2 + Delta) + anytime Delta_low) & exact channel-merge
     empowerment loss E J(W_H) - E J(E[W_H | M]) = I(B; H | Y, M) >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence


def _to_frac(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


@dataclass(frozen=True)
class OffPolicyBracket:
    z_point: float
    bias_radius: float
    lower: float
    upper: float


class SinglePathSelfEditFirewall:
    """Layer 2A single-path off-policy bracket, 6-symbol consistent coder & founder telescope."""

    @staticmethod
    def local_offpolicy_bracket(
        q_prob: float,
        p_prob: float,
        m_sampler: float,
        outcome_y: float,
        clip_r: float,
    ) -> OffPolicyBracket:
        if m_sampler <= 0.0:
            raise ValueError("Sampler probability m_sampler must be strictly positive")
        w = (float(q_prob) - float(p_prob)) / float(m_sampler)
        w_clip = max(-float(clip_r), min(float(clip_r), w))
        z = w_clip * (float(outcome_y) - 0.5)
        b = max(0.0, -w) - 0.5 * min(abs(w), float(clip_r))
        # Ensure non-negative symmetric radius for conservative bracketing when w > R
        b_abs = abs(b) if abs(w) > float(clip_r) else max(0.0, b)
        return OffPolicyBracket(z_point=z, bias_radius=b_abs, lower=z - b_abs, upper=z + b_abs)

    @staticmethod
    def hoeffding_halfwidth(clip_r: float, support_floor_r: float, n_samples: int, alpha: float = 0.05) -> float:
        return (float(clip_r) + 1.0 / float(support_floor_r)) * math.sqrt(
            math.log(2.0 / float(alpha)) / (2.0 * max(1, int(n_samples)))
        )

    @staticmethod
    def consistent_lottery_code(
        potentials: Sequence[float],
        u_draw: float,
        range_r: float,
    ) -> tuple[tuple[int, ...], dict[tuple[int, int], float]]:
        """Consistent 2^J - 2 lottery coder enforcing exact additivity Z_01 + Z_12 = Z_02."""
        j = len(potentials)
        if j < 2:
            raise ValueError("Need at least 2 programs for consistent lottery coder")
        p_min = min(potentials)
        active = tuple(i for i, val in enumerate(potentials) if (val - p_min) > float(u_draw))
        # Exact unbiased pairwise estimates scaling indicator difference by range_r / 2
        scale = float(range_r) / 2.0
        pairwise: dict[tuple[int, int], float] = {}
        active_set = set(active)
        for a in range(j):
            for b in range(j):
                if a != b:
                    pairwise[(a, b)] = scale * ((1.0 if a in active_set else 0.0) - (1.0 if b in active_set else 0.0))
        return active, pairwise

    @staticmethod
    def founder_drift_lower_bound(
        block_lower_bounds: Sequence[float],
        founder_drifts: Sequence[float],
    ) -> float:
        """Founder-anchored multi-edit drift telescope G_{N-1}(P_N) >= sum l_k - sum drift_k."""
        return float(sum(block_lower_bounds) - sum(founder_drifts))


@dataclass(frozen=True)
class LawPersistenceResult:
    p_old_null: Fraction
    p_alt: Fraction
    abstain: bool
    e_factor: Fraction


class LawPersistenceAndResidualFloorGuard:
    """Layer 2A 1-bit law-persistence test & challenger-free self-exposed residual floor."""

    @staticmethod
    def persistence_step(
        disagreed: bool,
        b1: int | float | Fraction,
        b2: int | float | Fraction,
        delta1: int | float | Fraction = 0,
        delta2: int | float | Fraction = 0,
        rho_switch: int | float | Fraction = 0,
        theta_alt: int | float | Fraction = 0,
    ) -> LawPersistenceResult:
        b1f, b2f = _to_frac(b1), _to_frac(b2)
        k_prod = b1f * b2f
        beta = _to_frac(delta1) + b1f * _to_frac(delta2) + 2 * b1f * _to_frac(rho_switch)
        p0 = min(Fraction(1), (Fraction(1) - (Fraction(1) - beta) / k_prod) / 2)
        th = _to_frac(theta_alt)
        p1 = (Fraction(1) - (th * th) / k_prod) / 2
        if p0 >= Fraction(1, 2) or p1 <= p0:
            return LawPersistenceResult(p0, p1, abstain=True, e_factor=Fraction(1))
        e_val = (p1 / p0) if disagreed else ((Fraction(1) - p1) / (Fraction(1) - p0))
        return LawPersistenceResult(p0, p1, abstain=False, e_factor=e_val)

    @staticmethod
    def self_exposed_residual_floor(mean_abs_u: float, pair_product_c: float) -> dict[str, float]:
        """Challenger-free minimum compatible reliability s_* & excess recoverable error."""
        u = abs(float(mean_abs_u))
        c = float(pair_product_c)
        u2 = u * u
        if abs(c - u2) <= 1e-15:
            s_star = u
        elif c > u2:
            s_star = math.sqrt(max(0.0, c))
        else:
            s_star = u + math.sqrt(max(0.0, u2 - c))
        s_star = min(1.0, s_star)
        excess_error = max(0.0, 0.5 * (s_star - u))
        return {"s_star": s_star, "excess_recoverable_error": excess_error}


class SharedTrajectoryPartitionPricer:
    """Layer 2A simultaneous K-policy single-trajectory partition-cell pricer (SHARED_TRAJECTORY.md)."""

    @staticmethod
    def minimax_split_probabilities(cell_sizes: Sequence[int], k_total: int) -> list[float]:
        """Minimax split q_S proportional to sqrt(m_S * (K - m_S))."""
        weights = [math.sqrt(max(0, int(m) * (int(k_total) - int(m)))) for m in cell_sizes]
        total = sum(weights)
        if total <= 0.0:
            return [1.0 / len(cell_sizes) for _ in cell_sizes]
        return [w / total for w in weights]

    @staticmethod
    def pairwise_estimate(
        surviving_cell: Sequence[int],
        cell_prob_q: float,
        terminal_score_y: float,
        k_total: int,
    ) -> dict[tuple[int, int], float]:
        if cell_prob_q <= 0.0:
            raise ValueError("Cell probability q_S must be strictly positive")
        s_set = set(int(i) for i in surviving_cell)
        scale = float(terminal_score_y) / float(cell_prob_q)
        out: dict[tuple[int, int], float] = {}
        for i in range(int(k_total)):
            for j in range(i + 1, int(k_total)):
                out[(i, j)] = scale * ((1.0 if i in s_set else 0.0) - (1.0 if j in s_set else 0.0))
        return out

    @staticmethod
    def rao_blackwell_pooling_saving(
        cell_sizes: Sequence[int],
        cell_scores: Sequence[float],
        k_total: int,
    ) -> float:
        """Exact Rao-Blackwell variance saving K^2 * sum_S (m_S - 1) * y_S^2 over unpooled tickets."""
        k2 = float(int(k_total) ** 2)
        return k2 * sum(max(0, int(m) - 1) * (float(y) ** 2) for m, y in zip(cell_sizes, cell_scores))

    @staticmethod
    def common_uncertainty_floor(
        cond_var_z: float,
        cell_sizes: Sequence[int],
        k_total: int,
    ) -> float:
        s_root = sum(math.sqrt(max(0, int(m) * (int(k_total) - int(m)))) for m in cell_sizes)
        return float(cond_var_z) * (s_root ** 2)


class CutMemoryAndChannelMergeGate:
    """Layer 2A cross-cut memory necessity bound & channel-merge empowerment loss (PROBE.md)."""

    @staticmethod
    def certify_memory_necessity(
        service_rate_v: float,
        orientation_rate_r: float,
        n_trials: int = 0,
        alpha: float = 0.05,
        lam: float = 0.5,
    ) -> dict[str, float | bool]:
        v, r = float(service_rate_v), float(orientation_rate_r)
        stateless_ceiling = min(1.0, 1.5 - r)
        delta = v + r - 1.5
        mi_lower_bits = max(0.0, 1.0 - _binary_entropy(0.5 + min(0.5, delta))) if delta > 0.0 else 0.0
        delta_low = 0.0
        if n_trials > 0:
            z_bar = 0.5 * (v + r)
            expo = math.exp(float(lam) * z_bar + math.log(float(alpha)) / float(n_trials))
            delta_low = 2.0 * max(0.0, (expo - 1.0) / (math.exp(float(lam)) - 1.0)) - 1.5
        return {
            "stateless_ceiling": stateless_ceiling,
            "delta_excess": delta,
            "memory_required": delta > 0.0,
            "mi_lower_bits": mi_lower_bits,
            "anytime_delta_low": delta_low,
        }

    @staticmethod
    def channel_merge_empowerment_loss(
        channel_matrices: Sequence[Sequence[Sequence[float]]],
        weights: Sequence[float] | None = None,
    ) -> dict[str, float]:
        """Exact channel-merge empowerment loss E J(W_H) - J(E[W_H | M]) = I(B; H | Y, M)."""
        k_h = len(channel_matrices)
        if k_h == 0:
            raise ValueError("Need at least one history channel matrix")
        ws = [1.0 / k_h] * k_h if weights is None else [float(w) for w in weights]
        w_sum = sum(ws)
        ws = [w / w_sum for w in ws]

        def _mi_uniform_input(mat: Sequence[Sequence[float]]) -> float:
            m_act = len(mat)
            n_out = len(mat[0])
            p_y = [sum(mat[a][y] for a in range(m_act)) / m_act for y in range(n_out)]
            mi = 0.0
            for a in range(m_act):
                for y in range(n_out):
                    p_ay = mat[a][y] / m_act
                    if p_ay > 0.0 and p_y[y] > 0.0:
                        mi += p_ay * math.log2(mat[a][y] / p_y[y])
            return max(0.0, mi)

        e_j = sum(w * _mi_uniform_input(mat) for w, mat in zip(ws, channel_matrices))
        m_act = len(channel_matrices[0])
        n_out = len(channel_matrices[0][0])
        merged = [
            [sum(w * mat[a][y] for w, mat in zip(ws, channel_matrices)) for y in range(n_out)]
            for a in range(m_act)
        ]
        j_merged = _mi_uniform_input(merged)
        loss = max(0.0, e_j - j_merged)
        return {"mean_empowerment_before": e_j, "merged_empowerment": j_merged, "merge_loss_bits": loss}
