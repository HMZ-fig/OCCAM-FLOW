"""OCCAM-FLOW v5 — Primitive 4: CertifiedImaginationPlanner & FourWayTickArbiter (C44).

Pure Python stdlib ONLY (`dataclasses`, `fractions`, `math`).
Unifies Master Law 3 (C44): homogeneous H-tick arbitration across ACT (C25/C26),
PROBE (C05/C33), GROW (C14/C30/C38), and CONSOLIDATE_SLEEP (C35/C36/C37), plus the
exact Ville-safe RestartSupermartingaleR Shift-Interrupt Theorem invalidating SLEEP/ACT/
shared-GROW on distribution shift and routing to frozen OrganBank + safe PROBE + D_res.

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def _F(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _dobrushin_k_star(eps: Fraction, eta: Fraction, delta_tilde: Fraction, max_k: int = 10000) -> int | None:
    if eps <= 0:
        return None
    if eps > delta_tilde:
        return 0
    if eta < 1 and eps <= (1 - eta) * delta_tilde:
        return None
    phi = Fraction(0)
    eta_pow = Fraction(1)
    k_ok = 0
    for k in range(1, max_k + 1):
        phi += eta_pow
        if eps * phi <= delta_tilde:
            k_ok = k
        else:
            break
        eta_pow *= eta
    return k_ok


@dataclass(frozen=True)
class SchedulerState:
    """Complete Layer 2A tick state for C44 4-way arbitration."""

    h_rem: int
    n_min: int
    n_min_cert: int
    u_used: Fraction
    delta_h_grow: Fraction
    b_core: Fraction
    g_grown: int = 0
    # ACT terms (C25/C26/C38)
    k_safe: int | None = 1
    v_act: Fraction = Fraction(0)
    phi_irrev: Fraction = Fraction(0)
    # PROBE terms (C05/C33)
    d_back: int | None = 1
    b_safe: int = 10
    m_safe: int = 1
    p_trap: Fraction = Fraction(0)
    p_crit: Fraction = Fraction(1)
    delta_j_probe: Fraction = Fraction(0)
    # GROW terms (C14/C30/C37/C38)
    delta_j_grow: Fraction = Fraction(0)
    # CONSOLIDATE / SLEEP terms (C35/C36/C37)
    delta_j_consolidate: Fraction = Fraction(0)
    delta_j_sleep: Fraction = Fraction(0)
    t_max: int = 1
    theta_ev: Fraction = Fraction(0)
    eps_safe: Fraction = Fraction(1, 20)
    eta_safe: Fraction = Fraction(1, 2)
    delta_tilde: Fraction = Fraction(1, 4)
    p_rand: Fraction = Fraction(0)
    # Shift-Interrupt martingale state (C34/C44)
    martingale_wealth: Fraction = Fraction(1)
    alarm_threshold: Fraction = Fraction(20)

    def __post_init__(self) -> None:
        for attr in (
            "u_used", "delta_h_grow", "b_core", "v_act", "phi_irrev", "p_trap", "p_crit",
            "delta_j_probe", "delta_j_grow", "delta_j_consolidate", "delta_j_sleep",
            "theta_ev", "eps_safe", "eta_safe", "delta_tilde", "p_rand",
            "martingale_wealth", "alarm_threshold",
        ):
            object.__setattr__(self, attr, _F(getattr(self, attr)))


class FourWayTickArbiter:
    """Stateless exact Fraction arbiter unifying ACT / PROBE / GROW / CONSOLIDATE_SLEEP (C44)."""

    @staticmethod
    def coupled_wake_rate(
        p_ev: int | float | Fraction,
        p_rand: int | float | Fraction,
        t_max: int,
    ) -> Fraction:
        """Exact C44 coupled renewal wake rate p_wake(p_ev, p_rand, T_max)."""
        pe, pr = _F(p_ev), _F(p_rand)
        tm = int(t_max)
        if tm <= 1:
            return Fraction(1)
        p_tot = Fraction(1) - (Fraction(1) - pe) * (Fraction(1) - pr)
        if p_tot <= 0:
            return Fraction(1, tm)
        return p_tot / (Fraction(1) - (Fraction(1) - p_tot) ** tm)

    @staticmethod
    def evaluate_modes(st: SchedulerState) -> dict:
        """Arbitrates ACT / PROBE / GROW / CONSOLIDATE_SLEEP with exact Shift-Interrupt."""
        # 1. Exact Shift-Interrupt Theorem (C44 Thm 1C)
        if st.martingale_wealth >= st.alarm_threshold:
            probe_safe = (st.d_back is not None) and (st.b_safe >= st.d_back) and (st.p_trap < st.p_crit)
            return {
                "mode": "PROBE_DRES_INTERRUPT" if probe_safe else "SAFE_HALT_FALLBACK",
                "shift_interrupt": True,
                "k_safe_effective": 0,
                "admissible": ["PROBE_DRES_INTERRUPT"] if probe_safe else [],
                "surpluses": {},
                "reason": "martingale_alarm_invalidated_sleep_act_shared_grow",
            }

        admissible: dict[str, Fraction] = {}
        rejected: dict[str, str] = {}

        # 2. ACT admissibility (C25/C26/C38)
        act_surplus = Fraction(st.h_rem) * st.v_act - st.phi_irrev
        if st.k_safe is not None and st.k_safe < 1:
            rejected["ACT"] = "horizon_k_safe_zero"
        elif act_surplus < 0:
            rejected["ACT"] = "irreversibility_barrier_exceeds_act_value"
        else:
            admissible["ACT"] = act_surplus

        # 3. PROBE admissibility (C05/C33)
        if st.d_back is None or st.b_safe < st.d_back:
            rejected["PROBE"] = "unsafe_turnaround_no_return"
        elif st.m_safe < 1 or st.p_trap >= st.p_crit:
            rejected["PROBE"] = "excursion_trap_ceiling_exceeded"
        else:
            admissible["PROBE"] = st.delta_j_probe

        # 4. GROW admissibility (C14/C30/C37/C38)
        if st.g_grown != 0:
            rejected["GROW"] = "already_grown_in_current_stage"
        elif st.n_min < st.n_min_cert:
            rejected["GROW"] = "c38_undersampled_refuse_premature_growth"
        elif st.u_used + st.delta_h_grow > st.b_core:
            rejected["GROW"] = "c37_flat_bit_pool_cap_exceeded"
        elif st.delta_j_grow <= 0:
            rejected["GROW"] = "non_positive_grow_surplus"
        else:
            admissible["GROW"] = st.delta_j_grow

        # 5. CONSOLIDATE_SLEEP admissibility (C35/C36/C37)
        sleep_drift_ok = (
            st.t_max <= 1
            or (
                Fraction(st.t_max - 1) * st.theta_ev <= (Fraction(1) - st.eta_safe) * st.delta_tilde - st.eps_safe
                and st.p_rand > 0
            )
        )
        cons_sleep_surplus = max(st.delta_j_consolidate, st.delta_j_sleep if sleep_drift_ok else Fraction(-1))
        if st.delta_j_consolidate > 0 or (sleep_drift_ok and st.delta_j_sleep > 0):
            admissible["CONSOLIDATE_SLEEP"] = cons_sleep_surplus
        else:
            rejected["CONSOLIDATE_SLEEP"] = "sleep_conservation_or_private_coin_failed" if not sleep_drift_ok else "no_sleep_surplus"

        # 6. Axiom-III tie-break order: ACT > CONSOLIDATE_SLEEP > PROBE > GROW
        tie_rank = {"ACT": 0, "CONSOLIDATE_SLEEP": 1, "PROBE": 2, "GROW": 3}
        if not admissible:
            chosen = "SAFE_HALT_FALLBACK"
        else:
            chosen = max(admissible.keys(), key=lambda m: (admissible[m], -tie_rank[m]))

        return {
            "mode": chosen,
            "shift_interrupt": False,
            "k_safe_effective": st.k_safe,
            "admissible": sorted(admissible.keys()),
            "surpluses": admissible,
            "rejected": rejected,
            "reason": "max_admissible_surplus",
        }


class CertifiedImaginationPlanner:
    """Master Law 3 (C44) stateful planner binding O(1)-memory RestartSupermartingale + Arbiter."""

    def __init__(
        self,
        eta0_null: int | float | Fraction = Fraction(1, 40),
        eta1_shift: int | float | Fraction = Fraction(39, 40),
        alpha: int | float | Fraction = Fraction(1, 20),
        horizon_t: int = 40,
    ) -> None:
        self.eta0 = _F(eta0_null)
        self.eta1 = _F(eta1_shift)
        self.alpha = _F(alpha)
        self.alarm_threshold = Fraction(1) / self.alpha
        self.horizon_t = int(horizon_t)
        self.pi_step = Fraction(1, max(1, self.horizon_t))
        self.active_mass = Fraction(0)
        self.reserve_mass = Fraction(1)
        self.wealth = Fraction(1)
        self.alarm_triggered = False

    def observe_receipt(self, contradiction: int, awake: bool = True) -> tuple[Fraction, bool]:
        """Exact O(1)-memory Ville-safe RestartSupermartingale update (C34/C44 Thm 1C)."""
        if not awake:
            return self.wealth, self.alarm_triggered
        c = 1 if int(contradiction) else 0
        e_t = (self.eta1 / self.eta0) if c else ((Fraction(1) - self.eta1) / (Fraction(1) - self.eta0))
        alloc = min(self.pi_step, self.reserve_mass)
        self.reserve_mass -= alloc
        self.active_mass = (self.active_mass + alloc) * e_t
        self.wealth = self.active_mass + self.reserve_mass
        if self.wealth >= self.alarm_threshold:
            self.alarm_triggered = True
        return self.wealth, self.alarm_triggered

    def certify_act_plan(
        self,
        eps_safe: int | float | Fraction,
        eta_safe: int | float | Fraction,
        delta_tilde: int | float | Fraction,
        delta_g1: int | float | Fraction,
        phi_irrev: int | float | Fraction,
        sleep_t_max: int = 1,
        theta_ev: int | float | Fraction = 0,
    ) -> dict:
        """Couples C36/C37 sleep drift + C25 Dobrushin horizon + C26 irreversibility barrier."""
        if self.alarm_triggered:
            return {"allow_act": False, "k_safe": 0, "eps_eff": Fraction(1), "reason": "shift_alarm_active"}
        es, et, dt = _F(eps_safe), _F(eta_safe), _F(delta_tilde)
        dg1, pir = _F(delta_g1), _F(phi_irrev)
        eps_eff = min(Fraction(1), es + Fraction(max(0, int(sleep_t_max) - 1)) * _F(theta_ev))
        k_safe = _dobrushin_k_star(eps_eff, et, dt)
        irrev_ok = dg1 >= pir
        allow = (k_safe is None or k_safe >= 1) and irrev_ok
        return {
            "allow_act": allow,
            "k_safe": k_safe,
            "eps_eff": eps_eff,
            "net_step_advantage": dg1 - pir,
            "reason": "certified" if allow else ("irreversibility_blocked" if not irrev_ok else "horizon_zero"),
        }

    def arbitrate_tick(self, st: SchedulerState) -> dict:
        st_live = SchedulerState(
            **{
                **st.__dict__,
                "martingale_wealth": self.wealth,
                "alarm_threshold": self.alarm_threshold,
            }
        )
        return FourWayTickArbiter.evaluate_modes(st_live)

    def reset_after_dres_adapt(self) -> None:
        """Resets supermartingale cleanly ONLY after frozen OrganBank + orthogonal D_res commit."""
        self.active_mass = Fraction(0)
        self.reserve_mass = Fraction(1)
        self.wealth = Fraction(1)
        self.alarm_triggered = False


__all__ = [
    "CertifiedImaginationPlanner",
    "FourWayTickArbiter",
    "SchedulerState",
]
