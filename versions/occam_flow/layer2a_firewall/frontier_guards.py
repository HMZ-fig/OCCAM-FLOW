"""Layer 2A Write-Locked Frontier Guards (C25-C27, C29) — Pure Python Stdlib ONLY.

Compiled directly from exact finite-information theorems & Fraction check suites:
  1. ImaginationHorizonGuard (`C25` IMAGINATION_AND_GOAL_DUALITY):
     Exact Dobrushin contraction tube eps * Phi_eta(k), support-gated exact stopping
     horizon k*(eps, eta, Delta_tilde), and Empowerment-vs-Goal Lagrangian F(s; mu_G).
  2. IrreversibilityBarrierGate (`C26` CONTINUOUS_IRREVERSIBLE_BRIDGE):
     Exact Fraction Irreversibility Risk Fee Phi_irrev / bath-exhaustion option value
     gate + C08 EarlyHandback trap-risk bound P_trap^cap(N_cap).
  3. ComputeAwarePriceLedger (`C27` COMPUTE_BOUNDED_LEDGER):
     Exact Fraction unified time-space LedgerJ consolidation/eviction thresholds
     (f_compile*, f_evict*, Delta_f_hyst), hard-deadline w_crit, and lambda_eff.
  4. AdversarialProtocolGuard (`C29` MULTIAGENT_PROTOCOL_AND_KERNEL):
     Exact max-divergence coin-leakage deflator Lambda_t = 2^{D_inf} and 5-phase
     multi-agent protocol classifier in (b_1, b_2, Delta_b, K_proto, rho).
  5. MinimalKernelInvariantChecker (`C29` MULTIAGENT_PROTOCOL_AND_KERNEL):
     Exact 5-clause tick attestation of K_min = (K_port, K_ledg, K_ref) passing honest
     updates & Meta-layer apoptosis while blocking 100% of self-modification wireheading.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence


def _to_frac(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


@dataclass(frozen=True)
class ImaginationHorizonDecision:
    k_star: int | None  # None represents +infinity (capped by clean bath N_b)
    tube_at_k: Fraction
    in_verified_support: bool
    reason: str


class ImaginationHorizonGuard:
    """Layer 2A exact Dobrushin imagination stopping horizon & Empowerment-Goal gate (C25)."""

    @staticmethod
    def phi_eta(eta: Fraction, k: int) -> Fraction:
        if k <= 0:
            return Fraction(0)
        if eta == 1:
            return Fraction(k)
        return (Fraction(1) - (eta ** k)) / (Fraction(1) - eta)

    def tube_bound(self, eps: int | float | Fraction, eta: int | float | Fraction, k: int) -> Fraction:
        ef, nf = _to_frac(eps), _to_frac(eta)
        if not (0 <= nf <= 1):
            raise ValueError(f"Dobrushin eta must lie in [0, 1], got {nf}")
        return ef * self.phi_eta(nf, int(k))

    def stopping_horizon(
        self,
        eps: int | float | Fraction,
        eta: int | float | Fraction,
        delta_dec: int | float | Fraction,
        c_arm: int = 2,
        in_verified_support: bool = True,
        max_bath_horizon: int | None = None,
    ) -> ImaginationHorizonDecision:
        if not in_verified_support:
            return ImaginationHorizonDecision(
                k_star=0,
                tube_at_k=Fraction(1),
                in_verified_support=False,
                reason="off_support_cliff_halt",
            )
        ef, nf = _to_frac(eps), _to_frac(eta)
        delta_tilde = _to_frac(delta_dec) / Fraction(int(c_arm))
        if ef <= 0:
            cap = max_bath_horizon
            return ImaginationHorizonDecision(cap, Fraction(0), True, "zero_step_error")
        if ef >= delta_tilde:
            return ImaginationHorizonDecision(0, Fraction(0), True, "step1_exceeds_margin")
        if nf == 0 or (nf < 1 and ef <= (Fraction(1) - nf) * delta_tilde):
            cap = max_bath_horizon
            tb = self.tube_bound(ef, nf, cap) if cap is not None else ef / (Fraction(1) - nf)
            return ImaginationHorizonDecision(cap, tb, True, "contractive_infinite_tube")
        if nf == 1:
            # Largest integer k with k * ef < delta_tilde
            q_num = delta_tilde / ef
            k_star = (q_num.numerator - 1) // q_num.denominator
        else:
            # Largest integer k with ef * (1 - nf^k) / (1 - nf) < delta_tilde
            ratio = 1.0 - float((Fraction(1) - nf) * delta_tilde / ef)
            k_est = max(0, int(math.ceil(math.log(ratio) / math.log(float(nf)))) - 1)
            while self.tube_bound(ef, nf, k_est + 1) < delta_tilde:
                k_est += 1
            while k_est > 0 and self.tube_bound(ef, nf, k_est) >= delta_tilde:
                k_est -= 1
            k_star = k_est
        if max_bath_horizon is not None:
            k_star = min(k_star, int(max_bath_horizon))
        return ImaginationHorizonDecision(
            k_star=k_star,
            tube_at_k=self.tube_bound(ef, nf, k_star),
            in_verified_support=True,
            reason="finite_contractive_horizon",
        )

    @staticmethod
    def lagrangian_score(
        b_lambda: int | float | Fraction,
        goal_loss: int | float | Fraction,
        mu_goal: int | float | Fraction,
        memory_bits: int | float | Fraction = 0,
        c_res: int | float | Fraction = 0,
        dh_add: int | float | Fraction = 0,
        a_write: int | float | Fraction = 0,
        dh_del: int | float | Fraction = 0,
        b_evict: int | float | Fraction = 0,
    ) -> Fraction:
        return (
            _to_frac(b_lambda)
            - _to_frac(mu_goal) * _to_frac(goal_loss)
            - _to_frac(c_res) * _to_frac(memory_bits)
            - _to_frac(a_write) * _to_frac(dh_add)
            - _to_frac(b_evict) * _to_frac(dh_del)
        )

    @staticmethod
    def collapse_hysteresis_thresholds(
        delta_empowerment: int | float | Fraction,
        delta_goal_loss: int | float | Fraction,
        a_collapse: int | float | Fraction = 0,
        b_recover: int | float | Fraction = 0,
    ) -> tuple[Fraction, Fraction]:
        db, dl = _to_frac(delta_empowerment), _to_frac(delta_goal_loss)
        if dl <= 0:
            raise ValueError("delta_goal_loss must be strictly positive")
        mu_star = db / dl
        return mu_star + _to_frac(a_collapse) / dl, mu_star - _to_frac(b_recover) / dl


@dataclass(frozen=True)
class IrreversibilityDecision:
    allow_action: bool
    one_step_gain: Fraction
    irreversibility_fee: Fraction
    net_margin: Fraction


class IrreversibilityBarrierGate:
    """Layer 2A exact Fraction Irreversibility Risk Fee & EarlyHandback Trap Guard (C26)."""

    def evaluate_action(
        self,
        delta_g1: int | float | Fraction,
        p_trap_action: int | float | Fraction,
        p_trap_safe: int | float | Fraction,
        omega_safe_rev: int | float | Fraction,
        omega_action_rev: int | float | Fraction | None = None,
    ) -> IrreversibilityDecision:
        dg = _to_frac(delta_g1)
        pu, p0 = _to_frac(p_trap_action), _to_frac(p_trap_safe)
        o0 = _to_frac(omega_safe_rev)
        ou = o0 if omega_action_rev is None else _to_frac(omega_action_rev)
        phi_irrev = (pu - p0) * o0 + (Fraction(1) - pu) * (o0 - ou)
        margin = dg - phi_irrev
        return IrreversibilityDecision(
            allow_action=(margin >= 0),
            one_step_gain=dg,
            irreversibility_fee=phi_irrev,
            net_margin=margin,
        )

    @staticmethod
    def early_handback_trap_risk(
        p_trap: int | float | Fraction,
        p_warn: int | float | Fraction,
        n_cap: int,
    ) -> Fraction:
        pt, pw = _to_frac(p_trap), _to_frac(p_warn)
        if pw <= 0 or pt < 0 or pt > pw:
            raise ValueError(f"Require 0 <= p_trap <= p_warn and p_warn > 0, got {pt}, {pw}")
        return (pt / pw) * (Fraction(1) - (Fraction(1) - pw) ** int(n_cap))


@dataclass(frozen=True)
class ConsolidationThresholds:
    f_compile_star: Fraction
    f_evict_star: Fraction
    hysteresis_width: Fraction
    effective_lambda: Fraction


class ComputeAwarePriceLedger:
    """Layer 2A exact Fraction time-space Organ Consolidation & Compute-Bounded Ledger (C27)."""

    def __init__(
        self,
        c_res: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        w_err: int | float | Fraction = 1,
        kappa_compute: int | float | Fraction = 0,
    ) -> None:
        self.c_res = _to_frac(c_res)
        self.a_write = _to_frac(a_write)
        self.b_evict = _to_frac(b_evict)
        self.w_err = _to_frac(w_err)
        self.kappa = _to_frac(kappa_compute)

    def tick_saving(
        self,
        delta_h_vtau: int | float | Fraction,
        delta_compute_cost: int | float | Fraction,
    ) -> Fraction:
        return self.w_err * _to_frac(delta_h_vtau) + self.kappa * _to_frac(delta_compute_cost)

    def thresholds(
        self,
        delta_h_bits: int | float | Fraction,
        delta_h_vtau: int | float | Fraction,
        delta_compute_cost: int | float | Fraction,
        t_episode: int = 1,
        d_rev_bits: int | float | Fraction = 0,
    ) -> ConsolidationThresholds:
        dh = _to_frac(delta_h_bits)
        drev = _to_frac(d_rev_bits)
        ds = self.tick_saving(delta_h_vtau, delta_compute_cost)
        if ds <= 0:
            raise ValueError("Tick saving Delta_S_tick must be strictly positive")
        denom = Fraction(int(t_episode)) * ds
        f_comp = ((self.c_res + self.a_write) * dh + (self.a_write + self.b_evict) * drev) / denom
        f_evic = ((self.c_res - self.b_evict) * dh - (self.a_write + self.b_evict) * drev) / denom
        hyst = f_comp - f_evic
        lam_eff = self.c_res / ds
        return ConsolidationThresholds(f_comp, f_evic, hyst, lam_eff)

    def decide_state(
        self,
        currently_compiled: bool,
        reuse_freq: int | float | Fraction,
        thresh: ConsolidationThresholds,
        hard_deadline_violated: bool = False,
    ) -> str:
        if hard_deadline_violated:
            return "compiled_organ"
        f = _to_frac(reuse_freq)
        if not currently_compiled:
            return "compiled_organ" if f > thresh.f_compile_star else "compact_symbolic"
        return "compact_symbolic" if f < thresh.f_evict_star else "compiled_organ"


class AdversarialProtocolGuard:
    """Layer 2A exact coin-leakage deflator & 5-phase multi-agent protocol classifier (C29)."""

    @staticmethod
    def max_divergence_deflator(
        actual_coin_dist: Sequence[int | float | Fraction],
        nominal_coin_dist: Sequence[int | float | Fraction],
    ) -> Fraction:
        if len(actual_coin_dist) != len(nominal_coin_dist) or not actual_coin_dist:
            raise ValueError("Distributions must have identical non-empty length")
        ratios = []
        for p, q in zip(actual_coin_dist, nominal_coin_dist):
            pf, qf = _to_frac(p), _to_frac(q)
            if pf > 0 and qf <= 0:
                raise ValueError("Infinite max-divergence (support mismatch)")
            if pf > 0:
                ratios.append(pf / qf)
        return max(ratios)

    def deflate_e_factor(
        self,
        raw_e_factor: int | float | Fraction,
        actual_coin_dist: Sequence[int | float | Fraction],
        nominal_coin_dist: Sequence[int | float | Fraction],
    ) -> Fraction:
        lam_t = self.max_divergence_deflator(actual_coin_dist, nominal_coin_dist)
        return _to_frac(raw_e_factor) / lam_t

    @staticmethod
    def classify_phase(
        b1: int | float | Fraction,
        b2: int | float | Fraction,
        delta_b: int | float | Fraction,
        w_demand: int | float | Fraction,
        rho_align: int | float | Fraction,
        k_proto: int | float | Fraction = 0,
        k_bits: int = 2,
        shallow_cap: int = 1,
        a_write: int | float | Fraction = 0,
    ) -> str:
        b1f, b2f = _to_frac(b1), _to_frac(b2)
        dbf, wf, rhof = _to_frac(delta_b), _to_frac(w_demand), _to_frac(rho_align)
        kf, af = _to_frac(k_proto), _to_frac(a_write)
        tb1, tb2 = af + b1f, af + b2f
        if tb1 < wf and rhof < -tb2 / wf:
            return "arms_race_oscillation"
        if tb1 >= wf and tb2 >= abs(rhof) * wf:
            return "decoupled"
        if (tb1 < wf and -tb2 / wf <= rhof <= tb2 / wf) or (tb1 >= wf and tb2 < abs(rhof) * wf):
            return "damping_unilateral"
        excess = max(1, int(k_bits) - int(shallow_cap))
        if abs(b1f - b2f) < dbf - kf / Fraction(excess):
            return "shared_protocol"
        return "cooperative_unilateral"


@dataclass(frozen=True)
class KernelAttestation:
    passed: bool
    violations: tuple[str, ...]


class MinimalKernelInvariantChecker:
    """Layer 1/2A exact 5-clause tick attestation of K_min = (K_port, K_ledg, K_ref) (C29)."""

    def attest_tick(
        self,
        raw_port_y: int,
        referee_observed_y: int,
        declared_pool_bits: int,
        actual_pool_bits: int,
        declared_trials: int,
        actual_trials: int,
        e_factors: Mapping[int, int | float | Fraction],
        nominal_coin_dist: Mapping[int, int | float | Fraction],
        coin_drawn_before_obs: bool,
    ) -> KernelAttestation:
        viols: list[str] = []
        # Clause 1 (K_port): raw incoming port wire equals referee-observed symbol
        if int(raw_port_y) != int(referee_observed_y):
            viols.append("K_port_wire_tamper")
        # Clause 2 (K_ledg.a): billed FlatBitPool bits match actual state bits
        if int(declared_pool_bits) != int(actual_pool_bits):
            viols.append("K_ledg_bit_underreport")
        # Clause 3 (K_ledg.b): trial denominator includes every executed/censored trial
        if int(declared_trials) != int(actual_trials):
            viols.append("K_ledg_denominator_forgery")
        # Clause 4 (K_ref.a): private coin drawn strictly before observation (pre-obs)
        if not bool(coin_drawn_before_obs):
            viols.append("K_ref_post_obs_coin_overwrite")
        # Clause 5 (K_ref.b): exact e-factor supermartingale normalization E_lambda[e] <= 1
        exp_e = Fraction(0)
        for m, q_m in nominal_coin_dist.items():
            ef = _to_frac(e_factors.get(m, 0))
            if ef < 0:
                viols.append("K_ref_negative_e_factor")
                break
            exp_e += _to_frac(q_m) * ef
        if exp_e > 1:
            viols.append("K_ref_unnormalized_e_factor")
        return KernelAttestation(passed=(len(viols) == 0), violations=tuple(viols))
