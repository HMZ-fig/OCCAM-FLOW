"""Layer 2A Write-Locked Wave-3 Guards (C32-C36) — Pure Python Stdlib ONLY.

Compiled directly from the final 5 solvable frontier theory modules (`3,101` exact checks):
  1. TemporalOptionChunkingGate (`C32` TEMPORAL_OPTIONS_EMERGENCE):
     Exact Fraction macro-option emergence/eviction thresholds, optimal divisor length L*,
     semi-Markov macro imagination horizon L * k_macro*, and Layer 2A beta_interrupt check.
  2. SafeExcursionReturnGate (`C33` MULTISTEP_ACTIVE_EXPERIMENTS):
     Exact Fraction travel-costed VOI net surplus Delta_J_exc(m; H), hard irreversibility
     ceiling p_crit(m), safe-clamped optimal excursion batch m*_safe = min(m*, M_safe),
     and dynamic turnaround invariant b_t >= d_back(s_t).
  3. CrossModalGroundingArbiter (`C34` CROSSMODAL_SYMBOL_GROUNDING):
     Physical-port grounded control gain Delta_B_ctrl gate (blocking passive chatter) +
     O(1)-memory Ville-safe RestartSupermartingale conflict arbiter catching intermittent
     liars + shared latent cut-bandwidth loss [Delta_B_ctrl - B_align]_+.
  4. EpisodicSemanticConsolidator (`C35` EPISODIC_SEMANTIC_CONSOLIDATION):
     Exact Fraction consolidation/deconsolidation thresholds with damped LedgerJ hysteresis
     and C27 compute, D_res high-stakes exception retention criterion, and exact finite-bucket
     pigeonhole / uniform-hash retrieval interference floor.
  5. DelayedCreditSwitchbackAuditor (`C36` DELAYED_CREDIT_AND_EVENT_PORT):
     Periodic lag-aliasing firewall (rejecting period-P < D_max probes), antipodal LFSR
     m-sequence zero-crosstalk FIR lag decoder, and post-ID FlatBitPool bit-release calculation.
  6. EventTriggeredPortScheduler (`C36` DELAYED_CREDIT_AND_EVENT_PORT):
     Exact Fraction renewal trigger rate p_eff(p_ev, T_max), C03 clean-bath longevity N_b^ev,
     exact dominance threshold p_eff*, discrete convex optimal watchdog T_max*, and hybrid
     innovation-or-watchdog trigger capping drift <= (T_max - 1) * theta_ev.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Sequence


def _to_frac(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


@dataclass(frozen=True)
class OptionThresholds:
    delta_s_net: Fraction
    f_opt_star: Fraction | None
    f_evict_star: Fraction | None
    feasible: bool


class TemporalOptionChunkingGate:
    """Layer 2A exact Fraction macro-option emergence, optimal length L* & interrupt gate (C32)."""

    @staticmethod
    def corridor_mismatch(length_l: int) -> Fraction:
        l_int = int(length_l)
        return Fraction((l_int * l_int) // 4, l_int)

    def thresholds(
        self,
        horizon_k: int,
        length_l: int,
        action_card_a: int,
        option_card_m: int,
        kappa: int | float | Fraction,
        w_err: int | float | Fraction,
        delta_sub: int | float | Fraction,
        h_opt_bits: int | float | Fraction,
        c_res: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        c_learn: int | float | Fraction = 0,
        t_ep: int = 1,
    ) -> OptionThresholds:
        kf, wf, df = _to_frac(kappa), _to_frac(w_err), _to_frac(delta_sub)
        hf, cf, af, bf, clf = (
            _to_frac(h_opt_bits),
            _to_frac(c_res),
            _to_frac(a_write),
            _to_frac(b_evict),
            _to_frac(c_learn),
        )
        # Planning search saving A^k - M^(k/L)
        k_div = int(horizon_k) // int(length_l)
        delta_s = kf * (Fraction(int(action_card_a) ** int(horizon_k)) - Fraction(int(option_card_m) ** k_div)) - wf * df
        if delta_s <= 0:
            return OptionThresholds(delta_s, None, None, False)
        denom = Fraction(int(t_ep)) * delta_s
        f_opt = ((cf + af) * hf + clf) / denom
        f_ev = ((cf - bf) * hf) / denom
        return OptionThresholds(delta_s, f_opt, f_ev, True)

    def select_optimal_length(
        self,
        horizon_k: int,
        action_card_a: int,
        option_card_m: int,
        kappa: int | float | Fraction,
        w_err: int | float | Fraction,
        c_eff: int | float | Fraction,
        bits_per_step: int = 2,
    ) -> tuple[int, Fraction]:
        kf, wf, cef = _to_frac(kappa), _to_frac(w_err), _to_frac(c_eff)
        best_l, best_cost = 1, Fraction(10**18)
        for l_cand in range(1, int(horizon_k) + 1):
            if int(horizon_k) % l_cand != 0:
                continue
            search = kf * Fraction(int(option_card_m) ** (int(horizon_k) // l_cand) if l_cand > 1 else int(action_card_a) ** int(horizon_k))
            mismatch = wf * self.corridor_mismatch(l_cand)
            storage = cef * Fraction(int(bits_per_step) * l_cand if l_cand > 1 else 0)
            cost = search + mismatch + storage
            if cost < best_cost:
                best_l, best_cost = l_cand, cost
        return best_l, best_cost

    @staticmethod
    def macro_physical_horizon(length_l: int, k_macro_star: int | None) -> int | None:
        return None if k_macro_star is None else int(length_l) * int(k_macro_star)

    @staticmethod
    def check_interrupt(
        irrev_blocked: bool,
        martingale_wealth: int | float | Fraction,
        alpha_barrier: int | float | Fraction = Fraction(1, 20),
    ) -> bool:
        return bool(irrev_blocked) or (_to_frac(martingale_wealth) >= Fraction(1) / _to_frac(alpha_barrier))


@dataclass(frozen=True)
class ExcursionPlan:
    safe_cap_m: int
    optimal_batch_m: int
    net_surplus: Fraction
    allow_excursion: bool
    reason: str


class SafeExcursionReturnGate:
    """Layer 2A exact Fraction travel-costed VOI & safe reach-probe-return gate (C33)."""

    @staticmethod
    def net_surplus(
        m_probes: int,
        horizon_h: int,
        d_go: int,
        d_back: int | None,
        d_probe: int,
        r0: int | float | Fraction,
        r_trap: int | float | Fraction,
        g_lab_m: int | float | Fraction,
        p_trap_m: int | float | Fraction = 0,
        c_trip: int | float | Fraction = 0,
        c_probe: int | float | Fraction = 0,
    ) -> Fraction:
        if d_back is None:
            return Fraction(-10**9)
        d_trip = int(d_go) + int(d_back)
        h_rem = int(horizon_h) - d_trip - int(m_probes) * int(d_probe)
        if h_rem <= 0:
            return Fraction(-10**9)
        r0f, rtf, gf, pm = _to_frac(r0), _to_frac(r_trap), _to_frac(g_lab_m), _to_frac(p_trap_m)
        k_trip = Fraction(d_trip) * r0f + _to_frac(c_trip)
        k_probe = Fraction(int(d_probe)) * r0f + _to_frac(c_probe)
        v_info = (Fraction(1) - pm) * Fraction(h_rem) * gf
        phi_irrev = pm * Fraction(h_rem) * (r0f - rtf)
        return v_info - k_trip - Fraction(int(m_probes)) * k_probe - phi_irrev

    @staticmethod
    def hard_p_crit(g_lab_m: int | float | Fraction, r0: int | float | Fraction, r_trap: int | float | Fraction) -> Fraction:
        gf, gap = _to_frac(g_lab_m), _to_frac(r0) - _to_frac(r_trap)
        if gf + gap <= 0:
            return Fraction(0)
        return gf / (gf + gap)

    def plan_safe_excursion(
        self,
        horizon_h: int,
        b_safe: int,
        d_go: int,
        d_back: int | None,
        d_probe: int,
        g_lab_fn: Callable[[int], int | float | Fraction],
        r0: int | float | Fraction = 1,
        r_trap: int | float | Fraction = 0,
        c_trip: int | float | Fraction = 0,
        c_probe: int | float | Fraction = 0,
        local_surplus: int | float | Fraction = 0,
    ) -> ExcursionPlan:
        if d_back is None:
            return ExcursionPlan(0, 0, Fraction(0), False, "one_way_bridge_no_return")
        slack = int(b_safe) - int(d_go) - int(d_back)
        m_safe = max(0, slack // max(1, int(d_probe)))
        if m_safe <= 0:
            return ExcursionPlan(0, 0, Fraction(0), False, "insufficient_safe_return_budget")
        loc_f = _to_frac(local_surplus)
        best_m, best_val = 0, loc_f
        for m in range(1, m_safe + 1):
            val = self.net_surplus(m, horizon_h, d_go, d_back, d_probe, r0, r_trap, g_lab_fn(m), 0, c_trip, c_probe)
            if val > best_val:
                best_m, best_val = m, val
        if best_m == 0:
            return ExcursionPlan(m_safe, 0, best_val, False, "travel_cost_exceeds_voi")
        return ExcursionPlan(m_safe, best_m, best_val, True, "safe_excursion_approved")

    @staticmethod
    def must_turn_around(remaining_bath_b: int, d_back_now: int) -> bool:
        return int(remaining_bath_b) <= int(d_back_now)


class CrossModalGroundingArbiter:
    """Layer 2A causal symbol grounding & O(1) Ville-safe conflict supermartingale (C34)."""

    def __init__(
        self,
        eta0_null: int | float | Fraction = Fraction(1, 16),
        eta1_lie: int | float | Fraction = 1,
        alpha: int | float | Fraction = Fraction(1, 16),
        horizon_t: int = 16,
    ) -> None:
        self.eta0 = _to_frac(eta0_null)
        self.eta1 = _to_frac(eta1_lie)
        self.alpha = _to_frac(alpha)
        self.horizon_t = int(horizon_t)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.a_acc = Fraction(0)
        self.quarantined = False

    def step_conflict_audit(self, contradicted: bool) -> dict[str, object]:
        """Exact O(1)-memory RestartSupermartingale W_t = A_t + R_t (uniform pi_s = 1/T)."""
        self.t += 1
        pi_t = Fraction(1, self.horizon_t) if self.t <= self.horizon_t else Fraction(0)
        e_t = (self.eta1 / self.eta0) if contradicted else ((Fraction(1) - self.eta1) / (Fraction(1) - self.eta0))
        self.a_acc = (self.a_acc + pi_t) * e_t
        r_rem = Fraction(max(0, self.horizon_t - self.t), self.horizon_t)
        w_restart = self.a_acc + r_rem
        if w_restart >= Fraction(1) / self.alpha:
            self.quarantined = True
        return {"t": self.t, "wealth": w_restart, "quarantined": self.quarantined}

    @staticmethod
    def check_grounding_admission(
        delta_b_ctrl: int | float | Fraction,
        b_sym_plus_cut: int | float | Fraction,
        c_res: int | float | Fraction,
        a_write: int | float | Fraction,
        w_err: int | float | Fraction,
    ) -> bool:
        db = _to_frac(delta_b_ctrl)
        if db <= 0:
            return False
        cost_bits = _to_frac(b_sym_plus_cut)
        return db * _to_frac(w_err) > (_to_frac(c_res) + _to_frac(a_write)) * cost_bits

    @staticmethod
    def mandatory_alignment_loss(delta_b_ctrl: int | float | Fraction, b_align: int | float | Fraction) -> Fraction:
        return max(Fraction(0), _to_frac(delta_b_ctrl) - _to_frac(b_align))


@dataclass(frozen=True)
class ConsolidationDecision:
    n_consolidate_star: int | None
    n_decons_star: int | None
    action: str


class EpisodicSemanticConsolidator:
    """Layer 2A exact Fraction episodic->semantic consolidation & collision auditor (C35)."""

    @staticmethod
    def thresholds(
        h_sem: int | float | Fraction,
        b_slot: int | float | Fraction,
        n_exceptions: int,
        c_res: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        delta_c_comp: int | float | Fraction = 0,
        currently_consolidated: bool = False,
        current_n: int = 0,
    ) -> ConsolidationDecision:
        hs, bs = _to_frac(h_sem), _to_frac(b_slot)
        cf, af, bf, dcc = _to_frac(c_res), _to_frac(a_write), _to_frac(b_evict), _to_frac(delta_c_comp)
        if cf <= bf and dcc >= 0:
            return ConsolidationDecision(None, None, "locked_episodic" if not currently_consolidated else "locked_semantic")
        th_cons = ((cf + af) * hs + dcc) / ((cf - bf) * bs)
        th_decons = ((cf - bf) * hs + dcc) / ((cf + af) * bs)
        n_cons = int(n_exceptions) + (th_cons.numerator // th_cons.denominator) + 1
        n_decons = int(n_exceptions) + ((th_decons.numerator - 1) // th_decons.denominator)
        if not currently_consolidated:
            act = "consolidate" if int(current_n) >= n_cons else "hold_episodic"
        else:
            act = "deconsolidate" if int(current_n) <= n_decons else "hold_semantic"
        return ConsolidationDecision(n_cons, n_decons, act)

    @staticmethod
    def retain_exception_slot(
        t_reuse: int | float | Fraction,
        p_exc: int | float | Fraction,
        w_exc: int | float | Fraction,
        c_res: int | float | Fraction,
        b_slot: int | float | Fraction,
    ) -> bool:
        return _to_frac(t_reuse) * _to_frac(p_exc) * _to_frac(w_exc) > _to_frac(c_res) * _to_frac(b_slot)

    @staticmethod
    def uniform_hash_interference_error(n_items: int, k_buckets: int) -> Fraction:
        n, k = int(n_items), int(k_buckets)
        if n <= 0 or k <= 0:
            return Fraction(0)
        return Fraction(1) - Fraction(k, n) * (Fraction(1) - (Fraction(k - 1, k) ** n))


class DelayedCreditSwitchbackAuditor:
    """Layer 2A periodic-aliasing firewall & antipodal m-sequence FIR lag decoder (C36)."""

    @staticmethod
    def check_aliasing_safe(probe_period_p: int, d_max: int) -> bool:
        return int(probe_period_p) >= int(d_max)

    @staticmethod
    def decode_mseq_fir_lags(
        m_seq_pm1: Sequence[int],
        delta_y: Sequence[int | float | Fraction],
        d_max: int,
    ) -> list[Fraction]:
        """Exact zero-crosstalk zero-DC FIR recovery h_d = (1/(L+1)) sum_t (m_{t-d} - 1) * dY_t."""
        l_len = len(m_seq_pm1)
        if len(delta_y) != l_len:
            raise ValueError("delta_y length must match m_seq_pm1 length L")
        dy = [_to_frac(v) for v in delta_y]
        denom = Fraction(l_len + 1)
        s_bal = sum(int(v) for v in m_seq_pm1)
        coeffs: list[Fraction] = []
        for d in range(1, int(d_max) + 1):
            acc = Fraction(0)
            for t in range(l_len):
                acc += Fraction(int(m_seq_pm1[(t - d) % l_len]) + s_bal) * dy[t]
            coeffs.append(acc / denom)
        return coeffs

    @staticmethod
    def sparse_port_bits_saved(d_max: int, action_bits_a: int) -> tuple[int, int]:
        unknown_bits = int(d_max) * int(action_bits_a)
        identified_bits = 2 * int(math.ceil(math.log2(max(2, int(d_max))))) + int(action_bits_a)
        return unknown_bits, identified_bits


class EventTriggeredPortScheduler:
    """Layer 2A exact renewal rate, clean-bath longevity & hybrid watchdog scheduler (C36)."""

    @staticmethod
    def effective_trigger_rate(p_ev: int | float | Fraction, t_max: int) -> Fraction:
        pf = _to_frac(p_ev)
        if pf <= 0:
            return Fraction(1, int(t_max))
        return pf / (Fraction(1) - (Fraction(1) - pf) ** int(t_max))

    def clean_bath_longevity(self, n_bath: int, p_ev: int | float | Fraction, t_max: int) -> Fraction:
        return Fraction(int(n_bath)) / self.effective_trigger_rate(p_ev, t_max)

    @staticmethod
    def dominance_threshold(
        gamma_bath: int | float | Fraction,
        kappa: int | float | Fraction,
        c_run: int | float | Fraction,
        c_trig: int | float | Fraction,
        c_wd: int | float | Fraction,
        w_err: int | float | Fraction,
        d_sub: int | float | Fraction,
    ) -> Fraction:
        num = _to_frac(kappa) * _to_frac(c_trig) + _to_frac(c_wd)
        den = _to_frac(gamma_bath) + _to_frac(kappa) * _to_frac(c_run) - _to_frac(w_err) * _to_frac(d_sub)
        if den <= 0:
            return Fraction(0)
        return Fraction(1) - num / den

    @staticmethod
    def should_fire_tick(
        innovation_abs: int | float | Fraction,
        theta_ev: int | float | Fraction,
        ticks_since_last: int,
        t_max: int,
    ) -> tuple[bool, str]:
        if _to_frac(innovation_abs) >= _to_frac(theta_ev):
            return True, "innovation_event"
        if int(ticks_since_last) >= int(t_max):
            return True, "watchdog_heartbeat"
        return False, "sleep"
