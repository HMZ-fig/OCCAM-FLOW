"""Layer 2A Write-Locked Theorem Gates from Codex CARRIAGE.md & DEFERRAL.md.

Pure Python stdlib ONLY (dataclasses, fractions, itertools, math).
Implements exact theorem operators:
  1. MemoryValueRegretGate (`CARRIAGE.md`, commit 74b27a69):
     - Non-regression action-set intersection A_h and exact memory-value bound V(h,b) - V(h)
     - Exact rational minimax regret certificate (primal p, dual q, exact L*)
     - Pure information-probe total variation lower bound L_probe >= ab/(a+b) * (1 - TV)
  2. TwoDeadlineDeferralGate (`DEFERRAL.md`, commits 160f12cc..2ad6572b):
     - Exact two-deadline contingent deferral minimax deficit rho
     - Deadline obstruction law E_w(a) + max_b L_w(a,b) < B_w
     - Raw-pair vs ratio-collapse loss diagnostic (separating 00 from 11)
  3. ExpiredCalibrationTicket (`DEFERRAL.md`, commit 8c985751):
     - Premise-preserving 1-use non-renewable post-refutation calibration ticket
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from typing import Callable, Iterable, Mapping, Sequence


def _to_frac(x: int | float | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


def _solve_linear_fraction(
    matrix: list[list[Fraction]], rhs: list[Fraction]
) -> list[Fraction] | None:
    """Exact Gaussian elimination over Q (Fraction). Returns None if singular."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for c in range(col, n + 1):
            aug[col][c] /= piv_val
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] for i in range(n)]


@dataclass(frozen=True)
class MinimaxRegretCertificate:
    loss: Fraction
    primal_action_probs: tuple[Fraction, ...]
    dual_row_weights: tuple[Fraction, ...]
    support_rows: tuple[int, ...]
    support_actions: tuple[int, ...]


class MemoryValueRegretGate:
    """Exact CARRIAGE.md separation of missing past memory vs irreducible future regret."""

    @staticmethod
    def gains_to_regrets(gain_matrix: Sequence[Sequence[int | float | Fraction]]) -> list[list[Fraction]]:
        regrets: list[list[Fraction]] = []
        for row in gain_matrix:
            f_row = [_to_frac(v) for v in row]
            best = max(f_row)
            regrets.append([best - v for v in f_row])
        return regrets

    @staticmethod
    def memory_value_bound(
        history_schedules: Mapping[str, Mapping[int, Sequence[tuple[int | float | Fraction, ...]]]],
        groups: Mapping[str, tuple],
        actions: Sequence[int],
        default_actions: Mapping[str, int],
        require_nonregression: bool = True,
    ) -> dict:
        """Compute exact A_i, A_h, and V(h) = sum_z max_{d in A_z} sum_{i: h_i=z} mean_k v_{ikd}.

        history_schedules[hid][action] = sequence over schedules k of score-change tuples x_{ikd},
        where x_{ikd}[-1] is the priced score change v_{ikd}.
        """
        a_by_hist: dict[str, set[int]] = {}
        for hid, act_map in history_schedules.items():
            if not require_nonregression:
                a_by_hist[hid] = set(actions)
            else:
                allowed = set()
                for act in actions:
                    scheds = act_map[act]
                    if all(all(_to_frac(comp) >= 0 for comp in tup) for tup in scheds):
                        allowed.add(act)
                allowed.add(default_actions[hid])
                a_by_hist[hid] = allowed

        cells: dict[tuple, list[str]] = {}
        for hid in history_schedules:
            cells.setdefault(groups[hid], []).append(hid)

        total_v = Fraction(0)
        cell_details: dict[tuple, dict] = {}
        for cell_key, hids in cells.items():
            common_a = set(actions)
            for hid in hids:
                common_a &= a_by_hist[hid]
            best_act = None
            best_val = None
            for act in sorted(common_a):
                val = Fraction(0)
                for hid in hids:
                    scheds = history_schedules[hid][act]
                    val += sum(_to_frac(t[-1]) for t in scheds) / Fraction(len(scheds))
                if best_val is None or val > best_val:
                    best_val = val
                    best_act = act
            assert best_val is not None
            total_v += best_val
            cell_details[cell_key] = {
                "histories": tuple(sorted(hids)),
                "feasible_actions": tuple(sorted(common_a)),
                "best_action": best_act,
                "cell_value": best_val,
            }
        return {"V": total_v, "cells": cell_details, "A_i": a_by_hist}

    @staticmethod
    def exact_minimax_regret(
        regret_matrix: Sequence[Sequence[int | float | Fraction]],
    ) -> MinimaxRegretCertificate:
        """Solve min_{p in Delta} max_w sum_d p_d R_{wd} over exact Fractions with primal/dual certificate."""
        R = [[_to_frac(v) for v in row] for row in regret_matrix]
        m = len(R)
        k = len(R[0])
        if m == 0 or k == 0:
            raise ValueError("regret_matrix must be non-empty")

        for s in range(1, min(m, k) + 1):
            for w_sub in combinations(range(m), s):
                for d_sub in combinations(range(k), s):
                    # Primal: sum_{j} R[w_i][d_j] p_j - L = 0; sum_j p_j = 1
                    p_mat = [[R[w][d] for d in d_sub] + [Fraction(-1)] for w in w_sub]
                    p_mat.append([Fraction(1)] * s + [Fraction(0)])
                    p_sol = _solve_linear_fraction(p_mat, [Fraction(0)] * s + [Fraction(1)])
                    if p_sol is None:
                        continue
                    p_sub, L_val = p_sol[:-1], p_sol[-1]
                    if any(v < 0 for v in p_sub):
                        continue
                    p_full = [Fraction(0)] * k
                    for idx, d in enumerate(d_sub):
                        p_full[d] = p_sub[idx]
                    max_row = max(sum(p_full[d] * R[w][d] for d in range(k)) for w in range(m))
                    if max_row != L_val:
                        continue

                    # Dual: sum_{i} R[w_i][d_j] q_i - L = 0; sum_i q_i = 1
                    q_mat = [[R[w][d] for w in w_sub] + [Fraction(-1)] for d in d_sub]
                    q_mat.append([Fraction(1)] * s + [Fraction(0)])
                    q_sol = _solve_linear_fraction(q_mat, [Fraction(0)] * s + [Fraction(1)])
                    if q_sol is None:
                        continue
                    q_sub, L_dual = q_sol[:-1], q_sol[-1]
                    if L_dual != L_val or any(v < 0 for v in q_sub):
                        continue
                    q_full = [Fraction(0)] * m
                    for idx, w in enumerate(w_sub):
                        q_full[w] = q_sub[idx]
                    min_act = min(sum(q_full[w] * R[w][d] for w in range(m)) for d in range(k))
                    if min_act == L_val:
                        return MinimaxRegretCertificate(
                            loss=L_val,
                            primal_action_probs=tuple(p_full),
                            dual_row_weights=tuple(q_full),
                            support_rows=tuple(w_sub),
                            support_actions=tuple(d_sub),
                        )
        raise RuntimeError("No exact rational minimax saddle support found")

    @staticmethod
    def probe_tv_lower_bound(
        a: int | Fraction, b: int | Fraction, tv: int | float | Fraction
    ) -> Fraction:
        """Exact CARRIAGE.md information-probe lower bound: L_probe >= ab/(a+b) * (1 - TV(P,Q))."""
        fa, fb, ftv = _to_frac(a), _to_frac(b), _to_frac(tv)
        if fa <= 0 or fb <= 0:
            raise ValueError("a and b must be strictly positive")
        if not (0 <= ftv <= 1):
            raise ValueError("tv must lie in [0, 1]")
        return (fa * fb / (fa + fb)) * (Fraction(1) - ftv)

    @staticmethod
    def required_tv_for_target(
        a: int | Fraction, b: int | Fraction, target_regret: int | float | Fraction
    ) -> Fraction:
        """Minimum TV(P,Q) required for a pure information probe to attain worst regret <= target_regret."""
        fa, fb, ft = _to_frac(a), _to_frac(b), _to_frac(target_regret)
        if fa <= 0 or fb <= 0:
            raise ValueError("a and b must be strictly positive")
        req = Fraction(1) - ft * (fa + fb) / (fa * fb)
        return max(Fraction(0), req)


class TwoDeadlineDeferralGate:
    """Exact DEFERRAL.md two-deadline contingent minimax, deadline obstruction & ratio-collapse audit."""

    @staticmethod
    def minimax_deferral_deficit(
        rows: Iterable[dict],
        first_actions: Sequence,
        second_actions: Sequence,
        positive_part: bool = False,
    ) -> dict:
        """Compute exact rho = min_a max_{z reached under a} min_b max_{w: Z(a,w)=z} (B_w - J_w(a,b)).

        Each row dict supplies:
          - 'target': B_w
          - 'obs_by_a': dict[a -> z]
          - 'service': dict[(a, b) -> J_w(a, b)]
        """
        row_list = list(rows)
        best_rho: Fraction | None = None
        best_a = None
        best_policy: dict = {}

        for a in first_actions:
            by_z: dict = {}
            for r in row_list:
                z = r["obs_by_a"][a]
                by_z.setdefault(z, []).append(r)
            worst_over_z: Fraction | None = None
            policy_for_a: dict = {}
            for z, z_rows in by_z.items():
                best_b_def: Fraction | None = None
                best_b = None
                for b in second_actions:
                    d_max = max(_to_frac(r["target"]) - _to_frac(r["service"][(a, b)]) for r in z_rows)
                    if positive_part and d_max < 0:
                        d_max = Fraction(0)
                    if best_b_def is None or d_max < best_b_def:
                        best_b_def = d_max
                        best_b = b
                assert best_b_def is not None
                policy_for_a[z] = best_b
                if worst_over_z is None or best_b_def > worst_over_z:
                    worst_over_z = best_b_def
            assert worst_over_z is not None
            if best_rho is None or worst_over_z < best_rho:
                best_rho = worst_over_z
                best_a = a
                best_policy = policy_for_a
        return {"rho": best_rho, "best_first_action": best_a, "second_policy": best_policy}

    @staticmethod
    def check_deadline_obstruction(
        early_passes: Sequence[int | Fraction],
        remaining_max_passes: Sequence[int | Fraction],
        target_passes: Sequence[int | Fraction],
    ) -> dict:
        """DEFERRAL.md deadline obstruction law: obstructed iff exists w with E_w(a) + max_b L_w(a,b) < B_w."""
        obstructed_indices: list[int] = []
        worst_shortfall = Fraction(0)
        for idx, (e_w, l_max, b_w) in enumerate(zip(early_passes, remaining_max_passes, target_passes)):
            gap = _to_frac(b_w) - (_to_frac(e_w) + _to_frac(l_max))
            if gap > 0:
                obstructed_indices.append(idx)
                if gap > worst_shortfall:
                    worst_shortfall = gap
        return {
            "obstructed": len(obstructed_indices) > 0,
            "obstructed_indices": tuple(obstructed_indices),
            "worst_irrecoverable_shortfall": worst_shortfall,
        }

    @staticmethod
    def ratio_collapse_loss(
        outcomes_by_pair: Mapping[tuple[int, int], Mapping[int, int | float | Fraction]],
        actions: Sequence[int],
    ) -> dict:
        """Compare optimal total score using raw (i,j) pairs vs collapsed duration ratio (1+i)/(1+j)."""
        raw_total = Fraction(0)
        raw_best: dict[tuple[int, int], int] = {}
        for pair, scores in outcomes_by_pair.items():
            best_act = max(actions, key=lambda act: _to_frac(scores[act]))
            raw_best[pair] = best_act
            raw_total += _to_frac(scores[best_act])

        by_ratio: dict[Fraction, list[tuple[int, int]]] = {}
        for pair in outcomes_by_pair:
            i, j = pair
            ratio = Fraction(1 + i, 1 + j)
            by_ratio.setdefault(ratio, []).append(pair)

        collapsed_total = Fraction(0)
        ratio_best: dict[Fraction, int] = {}
        for ratio, pairs in by_ratio.items():
            best_act = max(
                actions,
                key=lambda act: sum(_to_frac(outcomes_by_pair[p][act]) for p in pairs),
            )
            ratio_best[ratio] = best_act
            collapsed_total += sum(_to_frac(outcomes_by_pair[p][best_act]) for p in pairs)

        return {
            "raw_total": raw_total,
            "collapsed_total": collapsed_total,
            "ratio_collapse_loss": raw_total - collapsed_total,
            "raw_best_actions": raw_best,
            "ratio_best_actions": ratio_best,
        }


class ExpiredCalibrationTicket:
    """Exact DEFERRAL.md (commit 8c985751) premise-preserving 1-use non-renewable calibration ticket.

    When a joint prediction fails, instead of permanently discarding a valid scale premise OR
    keeping an unrefuted stale model, arm a 1-use ticket. On the very next read, unconditionally
    consume (expire) the ticket with ZERO self-renewal; permit the retired scalar ONLY when its
    implied duration ratio matches the fresh reading: (1+i)*(1+v) == (1+j)*(1+u).
    """

    def __init__(self) -> None:
        self.expired_scalar: float | int | Fraction | None = None
        self.uses_remaining: int = 0

    def retire(self, scalar: float | int | Fraction | None) -> None:
        """Retire a previously valid scalar into a single-use non-renewable ticket."""
        if scalar is None:
            self.expired_scalar = None
            self.uses_remaining = 0
        else:
            self.expired_scalar = scalar
            self.uses_remaining = 1

    def consume_if_ratio_agrees(
        self,
        fresh_mode: tuple[int, int],
        distances: Sequence[float | int | Fraction],
        ratio_fn: Callable[[tuple[int, int], tuple[int, int]], bool] | None = None,
    ) -> tuple[tuple[int, int], bool]:
        """Consume the 1-use ticket unconditionally; return (effective_mode, used_ticket).

        NEVER renews itself on use (DEFERRAL.md §'When to retire a calibration').
        """
        cut = self.expired_scalar if self.uses_remaining > 0 else None
        # Unconditional single-use expiry — zero self-renewal!
        self.expired_scalar = None
        self.uses_remaining = 0

        if cut is None:
            return fresh_mode, False

        i, j = fresh_mode
        u = int(distances[0] > cut)
        v = int(distances[2] > cut)
        candidate = (u, v)
        if ratio_fn is None:
            agrees = (1 + i) * (1 + v) == (1 + j) * (1 + u)
        else:
            agrees = bool(ratio_fn(fresh_mode, candidate))

        if agrees and candidate != fresh_mode:
            return candidate, True
        return fresh_mode, False


class FactoredRefutationTicketGate:
    """Layer 2A [Theorem-Exact] Factored-Premise Partial Refutation Guard (INDUCTION_AND_PARTIAL_REFUTE.md Thm B).

    Enforces exact rational thresholds characterizing when preserving a verified structural premise
    (via 1-use ExpiredCalibrationTicket) strictly dominates both HardFlush and NoRefute:
      - Unconditional / check-rate beta threshold: q_flip*(beta) = k_s / (2 * (k_s + beta*(T - k_s)))
      - Consistency-checked ticket threshold: q_ticket* = LR_C / (1 + LR_C), where LR_C = p_agree_keep / p_agree_flip
    """

    def __init__(self) -> None:
        self.ticket = ExpiredCalibrationTicket()

    @staticmethod
    def threshold_q_flip(
        k_s: int | Fraction, horizon_t: int | Fraction, beta: int | float | Fraction
    ) -> Fraction:
        fk, ft, fb = _to_frac(k_s), _to_frac(horizon_t), _to_frac(beta)
        if fk <= 0 or ft < fk or not (0 <= fb <= 1):
            raise ValueError("Require k_s > 0, horizon_t >= k_s, beta in [0, 1]")
        denom = 2 * (fk + fb * (ft - fk))
        return fk / denom

    @staticmethod
    def ticket_threshold(
        p_agree_keep: int | float | Fraction, p_agree_flip: int | float | Fraction
    ) -> Fraction:
        pk, pf = _to_frac(p_agree_keep), _to_frac(p_agree_flip)
        if pk < 0 or pf < 0 or pk + pf == 0:
            raise ValueError("Require non-negative agreement probabilities with positive sum")
        if pf == 0:
            return Fraction(1)
        lr = pk / pf
        return lr / (Fraction(1) + lr)

    def arm_retired_scalar(self, retired_scalar: float | int | Fraction | None) -> None:
        self.ticket.retire(retired_scalar)

    def adjudicate_shift(
        self,
        q_flip_est: int | float | Fraction,
        p_agree_keep: int | float | Fraction,
        p_agree_flip: int | float | Fraction,
        fresh_mode: tuple[int, int],
        distances: Sequence[float | int | Fraction],
        retired_scalar: float | int | Fraction | None = None,
    ) -> dict:
        """Adjudicate whether retired premise may assist the next reading or must hard-flush/route."""
        if retired_scalar is not None:
            self.ticket.retire(retired_scalar)
        qf = _to_frac(q_flip_est)
        q_star = self.ticket_threshold(p_agree_keep, p_agree_flip)
        if qf >= q_star:
            # Unsafe correlated sign-flip regime: expire unconditionally and reject partial retention
            self.ticket.retire(None)
            return {
                "action": "hard_flush_or_fixed_share",
                "mode": fresh_mode,
                "used_ticket": False,
                "q_flip_est": qf,
                "q_ticket_star": q_star,
                "safe_for_partial": False,
            }
        eff_mode, used = self.ticket.consume_if_ratio_agrees(fresh_mode, distances)
        return {
            "action": "partial_ticket_used" if used else "fresh_retained",
            "mode": eff_mode,
            "used_ticket": used,
            "q_flip_est": qf,
            "q_ticket_star": q_star,
            "safe_for_partial": True,
        }


class ClosedLoopTelescopingGuard:
    """Layer 2A [Theorem-Exact] Closed-Loop k-Step TV Telescoping & Permission-Cliff Guard.

    Implements FLOW_EQUIVALENCE_AND_DECOMPOSITION.md Theorem 1:
      TV(P^(k)_{W >< F1}, P^(k)_{W >< F2}) <= sum_{t=1}^k E[TV(F1_t, F2_t)]
    Blocks organ replacement whenever the telescoping TV bound exceeds budget_eps OR any
    nonzero off-cone trigger/permission-cliff mass could shift reachable histories.
    """

    @staticmethod
    def telescoping_tv_bound(step_tvs: Sequence[int | float | Fraction]) -> Fraction:
        total = Fraction(0)
        for v in step_tvs:
            fv = _to_frac(v)
            if fv < 0:
                raise ValueError("Per-step TV values must be non-negative")
            total += fv
        return min(Fraction(1), total)

    @classmethod
    def is_replacement_safe(
        cls,
        step_tvs: Sequence[int | float | Fraction],
        budget_eps: int | float | Fraction,
        off_cone_trigger_mass: int | float | Fraction = 0,
    ) -> dict:
        bound = cls.telescoping_tv_bound(step_tvs)
        eps = _to_frac(budget_eps)
        off_mass = _to_frac(off_cone_trigger_mass)
        safe = (bound <= eps) and (off_mass == 0)
        reason = "ok"
        if off_mass > 0:
            reason = "off_cone_permission_cliff_risk"
        elif bound > eps:
            reason = "closed_loop_tv_budget_exceeded"
        return {
            "safe": safe,
            "reason": reason,
            "telescoping_tv_bound": bound,
            "budget_eps": eps,
            "off_cone_trigger_mass": off_mass,
        }


class ThreeConditionCutAuditor:
    """Layer 2A [Theorem-Exact] 3-Term Factorization Excess Log-Loss & Minimum Cut Bandwidth Auditor.

    Implements FLOW_EQUIVALENCE_AND_DECOMPOSITION.md Theorem 2 purely from port counts over
    (u1, u2, y1, y2) with ZERO oracle access to world G:
      E[D_KL(W || W1_marg x W2_marg)] = I(U1;Y2|U2) + I(U2;Y1|U1) + I(Y1;Y2|U1,U2)
    """

    @staticmethod
    def _cond_mi_bits(counts: Mapping[tuple, float | int], x_idx: int, y_idx: int, z_indices: tuple[int, ...]) -> float:
        total = float(sum(counts.values()))
        if total <= 0.0:
            return 0.0
        pz: dict[tuple, float] = {}
        pxz: dict[tuple, float] = {}
        pyz: dict[tuple, float] = {}
        pxyz: dict[tuple, float] = {}
        for key, c in counts.items():
            fc = float(c)
            if fc <= 0.0:
                continue
            z = tuple(key[i] for i in z_indices)
            x, y = key[x_idx], key[y_idx]
            pz[z] = pz.get(z, 0.0) + fc
            pxz[(x, z)] = pxz.get((x, z), 0.0) + fc
            pyz[(y, z)] = pyz.get((y, z), 0.0) + fc
            pxyz[(x, y, z)] = pxyz.get((x, y, z), 0.0) + fc
        mi = 0.0
        for (x, y, z), c_xyz in pxyz.items():
            num = c_xyz * pz[z]
            den = pxz[(x, z)] * pyz[(y, z)]
            if num > 0.0 and den > 0.0:
                mi += (c_xyz / total) * math.log2(num / den)
        return max(0.0, mi)

    @classmethod
    def factorization_excess_kl(
        cls,
        joint_counts: Mapping[tuple, float | int],
        tol_bits: float = 1e-6,
    ) -> dict:
        """Compute exact 3-term cut decomposition from joint port counts over (u1, u2, y1, y2)."""
        i_u1_y2_g_u2 = cls._cond_mi_bits(joint_counts, x_idx=0, y_idx=3, z_indices=(1,))
        i_u2_y1_g_u1 = cls._cond_mi_bits(joint_counts, x_idx=1, y_idx=2, z_indices=(0,))
        i_y1_y2_g_u12 = cls._cond_mi_bits(joint_counts, x_idx=2, y_idx=3, z_indices=(0, 1))
        total_excess = i_u1_y2_g_u2 + i_u2_y1_g_u1 + i_y1_y2_g_u12
        # Minimum one-way cut bandwidth B_12 >= I(Y2; (U1, Y1) | U2) = I(U1;Y2|U2) + I(Y1;Y2|U1,U2)
        min_cut_bw = i_u1_y2_g_u2 + i_y1_y2_g_u12
        return {
            "i_u1_y2_given_u2": i_u1_y2_g_u2,
            "i_u2_y1_given_u1": i_u2_y1_g_u1,
            "i_y1_y2_given_u1_u2": i_y1_y2_g_u12,
            "total_excess_kl_bits": total_excess,
            "min_cut_bandwidth_bits": min_cut_bw,
            "can_factor_losslessly": bool(total_excess <= tol_bits),
        }
