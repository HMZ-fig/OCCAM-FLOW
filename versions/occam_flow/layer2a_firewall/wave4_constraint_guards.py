"""Layer 2A Write-Locked Wave-4 Constraint Guards (C37-C41) — Pure Python Stdlib ONLY.

Compiled directly from the 5 Wave-4 structural-constraint & developmental-invariant modules
(`5,873` exact pure-stdlib Fraction checks, `0` discrepancies):
  1. GlobalCouplingLyapunovMonitor (`C37` MULTI_MODULE_STABILITY_CONSTRAINTS):
     Serialized shared-FlatBitPool Lyapunov edit admission (eliminating synchronous cap
     thrashing), exact discrete cross-module curl-damping cycle impossibility audit, and
     coupled C36 <-> C25 <-> C34 port-horizon-security conservation budget.
  2. FiniteSampleMarginAndInterferenceGuard (`C38` HIGH_DIM_ESTIMATION_CONSTRAINTS):
     Non-asymptotic RIPr empowerment margin Delta_RIPr and mandatory under-sampled refusal
     N_refuse, finite-sample safe Dobrushin imagination horizon k*_safe, quadratic shared-
     backbone forgetting ceiling alpha_max(delta) triggering OrganBank freeze + D_res, and
     action-contrast non-collapse variance/rank lower-bound audit.
  3. SlotVsFieldRenormalizationGate (`C39` FIELD_RENORMALIZATION_CONSTRAINTS):
     Dyadic RG marginal-density cutoff selector l*(lambda) with damped scale hysteresis,
     three-way Slot / RG-Field / Hybrid representation phase gate, and melting-vs-
     crystallization hysteresis boundary evaluator.
  4. ExternalMemoryAndToolViabilityGate (`C40` EXTERNAL_MEMORY_AND_TOOLS):
     Exact T-tick BSC external decay q_T(p_ext), Rep-3 / Hamming [7,4,3] ECC & Fano ceiling,
     economic offloading vs super-capacity pointer gate, exact GF(16) polynomial MAC anti-
     tamper authenticator, and exact tool amortization horizon H_tool* + durability p_brk*.
  5. EcologicalCascadeAndInheritanceGuard (`C41` MULTIAGENT_ECOLOGY_AND_INHERITANCE):
     N >= 3 exploratory free-rider reciprocity audit, attested vs unattested peer cascade
     grounding gate, individual-vs-coalition convention stability router, and refutable
     intergenerational OrganBank inheritance gate defeating the cultural dogma trap.

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Sequence


def _to_frac(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _dobrushin_k_star_exact(eps: Fraction, eta: Fraction, delta_tilde: Fraction, max_k: int = 10000) -> int | None:
    """Exact Fraction Dobrushin stopping horizon k*: largest k >= 0 with eps * Phi_eta(k) <= delta_tilde.

    Returns None to represent +infinity (contractive infinite horizon).
    """
    if eps <= 0:
        return None
    if eps > delta_tilde:
        return 0
    if eta < 1:
        if eps <= (1 - eta) * delta_tilde:
            return None
        # Exact Fraction iterative accumulation: Phi_eta(k) = 1 + eta + ... + eta^(k-1)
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
    # eta >= 1
    if eta == 1:
        return int(delta_tilde // eps)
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


def _dobrushin_k_star_float(eps: float, eta: float, delta_tilde: float, max_k: int = 10000) -> int | None:
    if eps <= 0.0:
        return None
    if eps > delta_tilde + 1e-15:
        return 0
    if eta < 1.0 and eps / (1.0 - eta) <= delta_tilde + 1e-15:
        return None
    phi = 0.0
    eta_pow = 1.0
    k_ok = 0
    for k in range(1, max_k + 1):
        phi += eta_pow
        if eps * phi <= delta_tilde + 1e-15:
            k_ok = k
        else:
            break
        eta_pow *= eta
    return k_ok


# ---------------------------------------------------------------------------
# 1. C37 — GlobalCouplingLyapunovMonitor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SerializedEditVerdict:
    accepted: bool
    next_state: tuple[int, ...]
    delta_lyap: Fraction
    total_bits: Fraction
    reason: str


@dataclass(frozen=True)
class CurlDampingVerdict:
    curl_mag: Fraction
    is_potential: bool
    cycle_impossible: bool
    controlling_margin: Fraction


class GlobalCouplingLyapunovMonitor:
    """Layer 2A serialized FlatBitPool Lyapunov, curl-damping & C36-C25-C34 monitor (C37)."""

    @staticmethod
    def propose_serialized_edit(
        state: Sequence[int],
        module_id: int,
        new_val: int,
        module_sizes: Sequence[int | float | Fraction],
        b_core: int | float | Fraction,
        lyap_fn: Callable[[tuple[int, ...]], int | float | Fraction],
        delta_min: int | float | Fraction = 0,
    ) -> SerializedEditVerdict:
        cur = tuple(int(v) for v in state)
        cand = list(cur)
        cand[int(module_id)] = int(new_val)
        cand_t = tuple(cand)
        sizes = [_to_frac(h) for h in module_sizes]
        cap = _to_frac(b_core)
        dmin = _to_frac(delta_min)

        total_bits = sum((sizes[i] * cand_t[i] for i in range(len(cand_t))), Fraction(0))
        if total_bits > cap:
            return SerializedEditVerdict(
                accepted=False,
                next_state=cur,
                delta_lyap=Fraction(0),
                total_bits=total_bits,
                reason="flat_bit_pool_cap_exceeded",
            )
        delta_l = _to_frac(lyap_fn(cand_t)) - _to_frac(lyap_fn(cur))
        if delta_l < -dmin:
            return SerializedEditVerdict(
                accepted=True,
                next_state=cand_t,
                delta_lyap=delta_l,
                total_bits=total_bits,
                reason="strict_lyapunov_descent",
            )
        return SerializedEditVerdict(
            accepted=False,
            next_state=cur,
            delta_lyap=delta_l,
            total_bits=sum((sizes[i] * cur[i] for i in range(len(cur))), Fraction(0)),
            reason="insufficient_lyapunov_descent",
        )

    @staticmethod
    def audit_curl_damping(
        d12_v1: int | float | Fraction,
        d12_v2: int | float | Fraction,
        damp_1: int | float | Fraction,
        damp_2: int | float | Fraction,
    ) -> CurlDampingVerdict:
        v1, v2 = _to_frac(d12_v1), _to_frac(d12_v2)
        d1, d2 = _to_frac(damp_1), _to_frac(damp_2)
        curl = abs(v1 - v2)
        is_pot = curl == 0
        m1 = d1 - abs(v1)
        m2 = d2 - abs(v2)
        margin = m1 if m1 >= m2 else m2
        return CurlDampingVerdict(
            curl_mag=curl,
            is_potential=is_pot,
            cycle_impossible=is_pot or (margin >= 0),
            controlling_margin=margin,
        )

    @staticmethod
    def audit_coupled_port_budget(
        eps0: int | float | Fraction,
        eta: int | float | Fraction,
        delta_tilde: int | float | Fraction,
        theta_ev: int | float | Fraction,
        t_max: int,
        p_rand: int | float | Fraction = 0,
        m_req: int = 1,
    ) -> dict:
        e0 = _to_frac(eps0)
        et = _to_frac(eta)
        dt = _to_frac(delta_tilde)
        th = _to_frac(theta_ev)
        tm = int(t_max)
        pr = _to_frac(p_rand)
        mr = int(m_req)

        sleep_drift = Fraction(max(0, tm - 1)) * th
        eps_eff = min(Fraction(1), e0 + sleep_drift)
        k_uncoupled = _dobrushin_k_star_exact(e0, et, dt)
        k_coupled = _dobrushin_k_star_exact(eps_eff, et, dt)

        slack = (1 - et) * dt - e0
        if tm <= 1:
            theta_max = None
        elif et >= 1 or slack < 0:
            theta_max = Fraction(0)
        else:
            theta_max = slack / Fraction(tm - 1)

        if pr > 0:
            denom = Fraction(1) - (Fraction(1) - pr) ** tm
            p_wake = pr / denom
            catch_prob_cycle = Fraction(1) - (Fraction(1) - pr) ** max(0, tm - 1)
        else:
            p_wake = Fraction(1, tm)
            catch_prob_cycle = Fraction(0)

        return {
            "eps_eff": eps_eff,
            "sleep_drift_cap": sleep_drift,
            "k_star_uncoupled": k_uncoupled,
            "k_star_coupled": k_coupled,
            "theta_ev_max_inf_horizon": theta_max,
            "p_wake": p_wake,
            "wake_overhead": p_wake - Fraction(1, tm),
            "phase_lock_safe": pr > 0,
            "catch_prob_per_cycle": catch_prob_cycle,
            "det_quarantine_delay": tm * mr,
        }


# ---------------------------------------------------------------------------
# 2. C38 — FiniteSampleMarginAndInterferenceGuard
# ---------------------------------------------------------------------------


class FiniteSampleMarginAndInterferenceGuard:
    """Layer 2A finite-sample RIPr/Dobrushin margin, forgetting & non-collapse guard (C38)."""

    @staticmethod
    def certify_ripr_growth(
        tv_hat: float,
        n_samples: int,
        k_bins: int,
        alpha: float = 0.05,
    ) -> dict:
        n = int(n_samples)
        k = int(k_bins)
        if k < 2 or n <= 0:
            return {
                "action": "REFUSE_UNDERSAMPLED",
                "delta_ripr": float("inf"),
                "n_refuse": float("inf"),
                "b_safe": 0.0,
            }
        n_subsets = (1 << k) - 2
        n_refuse = 2.0 * math.log(n_subsets / alpha)
        delta_ripr = math.sqrt(n_refuse / n)
        if delta_ripr >= 1.0:
            return {
                "action": "REFUSE_UNDERSAMPLED",
                "delta_ripr": delta_ripr,
                "n_refuse": n_refuse,
                "b_safe": 0.0,
            }
        if tv_hat <= delta_ripr:
            return {
                "action": "REFUSE_MARGIN",
                "delta_ripr": delta_ripr,
                "n_refuse": n_refuse,
                "b_safe": 0.0,
            }
        b_safe = ((tv_hat - delta_ripr) ** 2) / (2.0 * math.log(2.0))
        return {
            "action": "CERTIFY_GROWTH",
            "delta_ripr": delta_ripr,
            "n_refuse": n_refuse,
            "b_safe": b_safe,
        }

    @staticmethod
    def certify_imagination_horizon(
        eps_hat: float,
        eta_hat: float,
        delta_tilde: float,
        n_min: int,
        k_bins: int,
        b_states: int,
        alpha: float = 0.05,
    ) -> dict:
        n = int(n_min)
        k = int(k_bins)
        b_st = int(b_states)
        n_subsets = max(1, (1 << k) - 2)
        log_term = math.log(b_st * n_subsets / alpha)
        delta_eps = math.sqrt(log_term / (2.0 * n)) if n > 0 else 1.0
        eps_safe = min(1.0, eps_hat + delta_eps)
        eta_safe = min(1.0, eta_hat + 2.0 * delta_eps)
        k_safe = _dobrushin_k_star_float(eps_safe, eta_safe, delta_tilde)

        n_min_k1 = (
            math.ceil(log_term / (2.0 * ((delta_tilde - eps_hat) ** 2)))
            if delta_tilde > eps_hat
            else None
        )
        slack_inf = (1.0 - eta_hat) * delta_tilde - eps_hat
        n_min_inf = (
            math.ceil(((1.0 + 2.0 * delta_tilde) ** 2) * log_term / (2.0 * (slack_inf ** 2)))
            if slack_inf > 0.0
            else None
        )
        return {
            "delta_eps": delta_eps,
            "eps_safe": eps_safe,
            "eta_safe": eta_safe,
            "k_safe": k_safe,
            "n_min_k1": n_min_k1,
            "n_min_inf": n_min_inf,
        }

    @staticmethod
    def audit_backbone_update(
        g1_dot_g2: int | float | Fraction,
        g2_h1_g2: int | float | Fraction,
        alpha_step: int | float | Fraction,
        delta_tol: int | float | Fraction = 0,
    ) -> dict:
        dot = _to_frac(g1_dot_g2)
        curv = _to_frac(g2_h1_g2)
        step = _to_frac(alpha_step)
        tol = _to_frac(delta_tol)

        delta_l1 = -step * dot + (step * step) * curv / Fraction(2)
        if curv > 0:
            disc = float(dot * dot + 2 * tol * curv)
            alpha_max = max(0.0, (float(dot) + math.sqrt(max(0.0, disc))) / float(curv))
        else:
            alpha_max = float("inf") if dot >= 0 else (float(tol / (-dot)) if dot < 0 else 0.0)
        allowed = delta_l1 <= tol
        return {
            "action": "ALLOW_SHARED_STEP" if allowed else "FREEZE_AND_PATCH_DRES",
            "delta_l1": delta_l1,
            "alpha_max": alpha_max,
            "allowed": allowed,
        }

    @staticmethod
    def audit_non_collapse(
        trace_cov: float,
        active_rank: int,
        b_req: float,
        sigma2: float,
        dim_p: int,
        v_max: float,
    ) -> dict:
        tr_lin = 2.0 * sigma2 * math.log(2.0) * b_req
        tr_exp = dim_p * sigma2 * (2.0 ** (2.0 * b_req / dim_p) - 1.0)
        tr_floor = max(tr_lin, tr_exp)
        rank_floor = math.ceil(2.0 * b_req / math.log2(1.0 + v_max / sigma2))
        support_floor = 2.0 ** b_req
        passed = (trace_cov >= tr_floor - 1e-12) and (int(active_rank) >= rank_floor)
        return {
            "passed": passed,
            "trace_floor": tr_floor,
            "rank_floor": rank_floor,
            "support_floor": support_floor,
        }


# ---------------------------------------------------------------------------
# 3. C39 — SlotVsFieldRenormalizationGate
# ---------------------------------------------------------------------------


class SlotVsFieldRenormalizationGate:
    """Layer 2A dyadic RG cutoff & 3-way Slot/Field/Hybrid phase gate (C39)."""

    @staticmethod
    def select_rg_cutoff(
        l_rg_losses: Sequence[int | float | Fraction],
        h_field_widths: Sequence[int | float | Fraction],
        lam: int | float | Fraction,
        current_scale: int | None = None,
        lam_grow: int | float | Fraction | None = None,
        lam_evict: int | float | Fraction | None = None,
    ) -> dict:
        losses = [_to_frac(v) for v in l_rg_losses]
        widths = [_to_frac(v) for v in h_field_widths]
        max_l = len(losses) - 1
        rhos: list[Fraction] = []
        for ell in range(max_l):
            dh = widths[ell] - widths[ell + 1]
            dl = losses[ell + 1] - losses[ell]
            rhos.append(dl / dh)

        lam_f = _to_frac(lam)
        static_l = max_l
        for ell, rho in enumerate(rhos):
            if rho > lam_f:
                static_l = ell
                break

        selected_l = static_l
        if current_scale is not None and lam_grow is not None and lam_evict is not None:
            lg = _to_frac(lam_grow)
            le = _to_frac(lam_evict)
            cur = int(current_scale)
            while cur > 0 and rhos[cur - 1] > lg:
                cur -= 1
            while cur < max_l and rhos[cur] < le:
                cur += 1
            selected_l = cur

        return {
            "static_l_star": static_l,
            "selected_l": selected_l,
            "rho_rg": rhos,
            "selected_bits": widths[selected_l],
            "selected_loss": losses[selected_l],
        }

    @staticmethod
    def select_representation_phase(
        h_slot_eff: int | float | Fraction,
        loss_slot: int | float | Fraction,
        h_field: int | float | Fraction,
        loss_field: int | float | Fraction,
        h_hybrid: int | float | Fraction,
        loss_hybrid: int | float | Fraction,
        lam: int | float | Fraction,
        current_phase: str | None = None,
        a_write: int | float | Fraction = 0,
        b_evict: int | float | Fraction = 0,
        h_share: int | float | Fraction = 0,
        t_reuse: int | float | Fraction = 1,
    ) -> dict:
        lam_f = _to_frac(lam)
        af = _to_frac(a_write)
        bf = _to_frac(b_evict)
        hs = _to_frac(h_share)
        tr = _to_frac(t_reuse)

        phases = {
            "PURE_SLOTS": (_to_frac(h_slot_eff), _to_frac(loss_slot)),
            "PURE_RG_FIELD": (_to_frac(h_field), _to_frac(loss_field)),
            "HYBRID_SLOT_FIELD": (_to_frac(h_hybrid), _to_frac(loss_hybrid)),
        }
        scores = {name: tr * (lam_f * h + l) for name, (h, l) in phases.items()}
        best_static = min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]

        if current_phase is None or current_phase not in phases:
            chosen = best_static
            migrated = False
        else:
            h_cur, _ = phases[current_phase]
            cur_score = scores[current_phase]
            chosen = current_phase
            best_net = Fraction(0)
            for name, (h_cand, _) in phases.items():
                if name == current_phase:
                    continue
                barrier = af * max(Fraction(0), h_cand - hs) + bf * max(Fraction(0), h_cur - hs)
                net_saving = cur_score - scores[name] - barrier
                if net_saving > best_net:
                    best_net = net_saving
                    chosen = name
            migrated = chosen != current_phase

        return {
            "phase": chosen,
            "best_static_phase": best_static,
            "migrated": migrated,
            "scores": scores,
        }


# ---------------------------------------------------------------------------
# 4. C40 — ExternalMemoryAndToolViabilityGate
# ---------------------------------------------------------------------------


def _gf16_mul(a: int, b: int) -> int:
    """Exact multiplication in GF(2^4) modulo x^4 + x + 1 (0x13)."""
    res = 0
    x, y = a & 0xF, b & 0xF
    for _ in range(4):
        if y & 1:
            res ^= x
        carry = x & 0x8
        x = (x << 1) & 0xF
        if carry:
            x ^= 0x3
        y >>= 1
    return res


class ExternalMemoryAndToolViabilityGate:
    """Layer 2A external-world memory (ECC + GF(16) MAC) & tool amortization gate (C40)."""

    @staticmethod
    def exact_t_tick_decay(p_ext: int | float | Fraction, t_ticks: int) -> Fraction:
        p = _to_frac(p_ext)
        return (Fraction(1) - (Fraction(1) - 2 * p) ** int(t_ticks)) / Fraction(2)

    @staticmethod
    def rep3_bit_error(q_t: int | float | Fraction) -> Fraction:
        q = _to_frac(q_t)
        return q * q * (Fraction(3) - 2 * q)

    @staticmethod
    def hamming74_block_error(q_t: int | float | Fraction) -> Fraction:
        q = _to_frac(q_t)
        return Fraction(1) - (Fraction(1) - q) ** 7 - 7 * q * ((Fraction(1) - q) ** 6)

    @staticmethod
    def gf16_mac_tag(blocks: Sequence[int], key: int) -> int:
        """Polynomial MAC over GF(16): t = sum_{j=0}^{m-1} X_j * key^j."""
        k = int(key) & 0xF
        tag = 0
        k_pow = 1
        for blk in blocks:
            tag ^= _gf16_mul(int(blk) & 0xF, k_pow)
            k_pow = _gf16_mul(k_pow, k)
        return tag

    @classmethod
    def verify_gf16_mac(cls, blocks: Sequence[int], key: int, expected_tag: int) -> dict:
        computed = cls.gf16_mac_tag(blocks, key)
        m = len(blocks)
        return {
            "valid": computed == (int(expected_tag) & 0xF),
            "computed_tag": computed,
            "max_forgery_prob": Fraction(max(0, m - 1), 16),
            "internal_mac_bits": 8,
        }

    @classmethod
    def gate_external_memory(
        cls,
        h_msg: int,
        b_core: int,
        b_ext: int,
        p_ext: int | float | Fraction,
        t_ticks: int,
        lam_core: int | float | Fraction,
        w_err: int | float | Fraction,
        c_io: int | float | Fraction,
        delta_req: int | float | Fraction,
        b_ptr: int = 0,
        code: str = "uncoded",
        r_mac: int = 0,
        adversarial: bool = False,
    ) -> dict:
        q_t = cls.exact_t_tick_decay(p_ext, t_ticks)
        if code == "rep3":
            err_eff = cls.rep3_bit_error(q_t)
        elif code == "hamming74":
            err_eff = cls.hamming74_block_error(q_t)
        else:
            err_eff = q_t

        d_req = _to_frac(delta_req)
        lam = _to_frac(lam_core)
        w = _to_frac(w_err)
        cio = _to_frac(c_io)

        # Universal Fano capacity check
        fano_lhs = float(b_ext) * (1.0 - _binary_entropy(float(q_t)))
        fano_rhs = (1.0 - float(d_req)) * float(h_msg) - _binary_entropy(float(d_req))
        fano_ok = fano_lhs >= fano_rhs - 1e-12

        if adversarial and r_mac <= 0:
            return {
                "admit_external": False,
                "reason": "unauthenticated_adversarial_notepad",
                "q_t": q_t,
                "err_eff": err_eff,
                "external_cost": cio + w * err_eff,
            }
        if not fano_ok:
            return {
                "admit_external": False,
                "reason": "fano_capacity_violated",
                "q_t": q_t,
                "err_eff": err_eff,
                "external_cost": cio + w * err_eff,
            }
        if err_eff >= d_req:
            return {
                "admit_external": False,
                "reason": "fidelity_threshold_exceeded",
                "q_t": q_t,
                "err_eff": err_eff,
                "external_cost": cio + w * err_eff,
            }

        ext_cost = cio + w * err_eff
        if h_msg > b_core:
            ptr_need = 1 + (int(math.ceil(math.log2(max(2, b_ext)))) if b_ext > 1 else 0) + 2 * int(r_mac)
            ok = ptr_need <= b_core
            return {
                "admit_external": ok,
                "reason": "super_capacity_pointer_admitted" if ok else "pointer_mac_exceeds_b_core",
                "q_t": q_t,
                "err_eff": err_eff,
                "external_cost": ext_cost,
                "internal_overhead_bits": ptr_need,
            }

        int_saving = Fraction(int(t_ticks)) * lam * Fraction(h_msg - b_ptr)
        admit = ext_cost < int_saving
        return {
            "admit_external": admit,
            "reason": "economic_offload_admitted" if admit else "internal_retention_cheaper",
            "q_t": q_t,
            "err_eff": err_eff,
            "external_cost": ext_cost,
            "internal_saving": int_saving,
        }

    @staticmethod
    def gate_tool_use(
        h_horizon: int,
        d_setup: int,
        c_tool: int | float | Fraction,
        v_bare: int | float | Fraction,
        v_tool: int | float | Fraction,
        c_wear: int | float | Fraction = 0,
        p_brk: int | float | Fraction = 0,
    ) -> dict:
        ds = int(d_setup)
        ct = _to_frac(c_tool)
        vb = _to_frac(v_bare)
        vt = _to_frac(v_tool)
        cw = _to_frac(c_wear)
        pb = _to_frac(p_brk)
        hh = int(h_horizon)

        dv = (vt - cw) - vb
        if dv <= 0:
            return {
                "admit_tool": False,
                "reason": "no_net_rate_gain",
                "h_tool_star": None,
                "p_brk_star": Fraction(0),
                "expected_surplus": Fraction(0),
            }
        setup_opp = Fraction(ds) * vb + ct
        h_tool_star = (Fraction(ds) * (vt - cw) + ct) / dv
        p_brk_star = dv / setup_opp

        if pb >= p_brk_star:
            return {
                "admit_tool": False,
                "reason": "tool_too_fragile_exceeds_p_brk_star",
                "h_tool_star": h_tool_star,
                "p_brk_star": p_brk_star,
                "expected_surplus": Fraction(-1) * setup_opp,
            }
        n_work = max(0, hh - ds)
        if pb == 0:
            surplus = Fraction(n_work) * dv - setup_opp
        else:
            surplus = dv * (Fraction(1) - (Fraction(1) - pb) ** n_work) / pb - setup_opp
        admit = (hh > h_tool_star) and (surplus > 0)
        return {
            "admit_tool": admit,
            "reason": "tool_amortized_and_durable" if admit else "horizon_below_h_tool_star",
            "h_tool_star": h_tool_star,
            "p_brk_star": p_brk_star,
            "expected_surplus": surplus,
        }


# ---------------------------------------------------------------------------
# 5. C41 — EcologicalCascadeAndInheritanceGuard
# ---------------------------------------------------------------------------


class EcologicalCascadeAndInheritanceGuard:
    """Layer 2A N>=3 free-rider, cascade grounding, coalition & inheritance guard (C41)."""

    @staticmethod
    def audit_discovery_mechanism(
        n_agents: int,
        c_probe: int | float | Fraction,
        dv_pub: int | float | Fraction,
        b_priv: int | float | Fraction = 0,
        tau_rec: int | float | Fraction = 0,
    ) -> dict:
        n = int(n_agents)
        cp = _to_frac(c_probe)
        dv = _to_frac(dv_pub)
        bp = _to_frac(b_priv)
        tr = _to_frac(tau_rec)

        socially_profitable = Fraction(n) * dv > cp
        incentive_ok = bp + Fraction(n - 1) * tr > cp - dv
        peer_voluntary = tr <= dv
        if not socially_profitable:
            status = "SOCIALLY_UNPROFITABLE"
        elif not peer_voluntary:
            status = "PEER_RECIPROCITY_SURPLUS_VIOLATED"
        elif not incentive_ok:
            status = "FREE_RIDER_COLLAPSE"
        else:
            status = "DISCOVERY_DOMINANT_SUSTAINABLE"
        return {
            "status": status,
            "sustainable": status == "DISCOVERY_DOMINANT_SUSTAINABLE",
            "socially_profitable": socially_profitable,
            "incentive_margin": bp + Fraction(n - 1) * tr - (cp - dv),
        }

    @staticmethod
    def audit_cascade_grounding(
        q_peer: int | float | Fraction,
        q_phys: int | float | Fraction,
        rho_gnd: int | float | Fraction,
        attested: bool = True,
    ) -> dict:
        qp = _to_frac(q_peer)
        qy = _to_frac(q_phys)
        rg = _to_frac(rho_gnd)
        q_break = (qp * qp) / (qp * qp + (1 - qp) * (1 - qp))
        rho_unatt_star = Fraction(1) / (2 * qy)

        if rg <= 0:
            status = "FALSE_CASCADE_LOCKIN_RISK"
            safe = False
        elif not attested:
            safe = rg > rho_unatt_star
            status = "UNATTESTED_MAJORITY_GROUNDED" if safe else "UNATTESTED_GROUNDING_BELOW_MAJORITY"
        else:
            safe = True
            status = "ATTESTED_SINGLE_SHOT_CASCADE_BREAK" if qy > q_break else "ATTESTED_ASYMPTOTIC_POOLING"

        return {
            "status": status,
            "safe": safe,
            "q_break_star": q_break,
            "rho_unattested_star": rho_unatt_star,
        }

    @staticmethod
    def classify_coalition_regime(
        n_agents: int,
        m_min: int,
        w: int | float | Fraction,
        b_min: int | float | Fraction,
        b_maj: int | float | Fraction,
        k_proto: int | float | Fraction = 0,
        flat_handshake: bool = True,
    ) -> dict:
        n = int(n_agents)
        m = int(m_min)
        maj = n - m
        wf = _to_frac(w)
        bm = _to_frac(b_min)
        bj = _to_frac(b_maj)
        kp = _to_frac(k_proto)

        # Individual switch thresholds
        m_ind_maj_flips = int(math.floor(Fraction(n - 1, 2) + bj / (2 * wf))) + 1
        m_ind_min_flips = int(math.floor(Fraction(n - 1, 2) + bm / (2 * wf))) + 1
        if m >= m_ind_maj_flips or maj >= m_ind_min_flips:
            return {
                "regime": "INDIVIDUAL_MAJORITY_CASCADE",
                "m_ind_maj_flips": m_ind_maj_flips,
                "m_ind_min_flips": m_ind_min_flips,
                "surplus_maj_to_min": Fraction(0),
                "surplus_min_to_maj": Fraction(0),
            }

        k_maj = kp if (flat_handshake and maj >= 2) else (Fraction(max(0, maj - 1)) * kp)
        k_min = kp if (flat_handshake and m >= 2) else (Fraction(max(0, m - 1)) * kp)
        surplus_maj_to_min = Fraction(maj * m) * wf - Fraction(maj) * bj - k_maj
        surplus_min_to_maj = Fraction(m * maj) * wf - Fraction(m) * bm - k_min

        if surplus_maj_to_min > 0 and surplus_min_to_maj <= 0:
            regime = "STUBBORN_MINORITY_COALITION_ANCHOR"
        elif surplus_min_to_maj > 0 and surplus_maj_to_min <= 0:
            regime = "MAJORITY_COALITION_SWEEP"
        elif surplus_maj_to_min > 0 and surplus_min_to_maj > 0:
            regime = "STUBBORN_MINORITY_COALITION_ANCHOR" if surplus_maj_to_min >= surplus_min_to_maj else "MAJORITY_COALITION_SWEEP"
        else:
            regime = "FROZEN_POLARIZATION"

        return {
            "regime": regime,
            "m_ind_maj_flips": m_ind_maj_flips,
            "m_ind_min_flips": m_ind_min_flips,
            "surplus_maj_to_min": surplus_maj_to_min,
            "surplus_min_to_maj": surplus_min_to_maj,
        }

    @staticmethod
    def gate_organ_inheritance(
        c_learn: int | float | Fraction,
        c_bind: int | float | Fraction,
        c_val: int | float | Fraction,
        p_drift: int | float | Fraction,
        t_life: int | float | Fraction,
        r_valid: int | float | Fraction,
        l_dogma: int | float | Fraction,
        physical_validation_enabled: bool = True,
    ) -> dict:
        cl = _to_frac(c_learn)
        cb = _to_frac(c_bind)
        cv = _to_frac(c_val)
        pd = _to_frac(p_drift)
        tl = _to_frac(t_life)
        rv = _to_frac(r_valid)
        ld = _to_frac(l_dogma)

        u_cold = rv * (tl - cl)
        p_dogma_star = (rv * (cl - cb)) / ((rv + ld) * (tl - cb))
        p_refute_star = Fraction(1) - cv / (cl - cb) if cl > cb else Fraction(0)

        if not physical_validation_enabled:
            u_dogma = ((1 - pd) * rv - pd * ld) * (tl - cb)
            if pd > p_dogma_star:
                return {
                    "action": "REJECT_CULTURAL_DOGMA_TRAP",
                    "p_dogma_star": p_dogma_star,
                    "p_refute_star": p_refute_star,
                    "expected_utility": u_dogma,
                    "u_cold": u_cold,
                }
            return {
                "action": "ADMIT_UNVALIDATED_LOW_DRIFT",
                "p_dogma_star": p_dogma_star,
                "p_refute_star": p_refute_star,
                "expected_utility": u_dogma,
                "u_cold": u_cold,
            }

        u_refute = u_cold + rv * ((1 - pd) * (cl - cb) - cv)
        if (cb + cv < cl) and (pd < p_refute_star):
            action = "ADMIT_REFUTABLE_RATCHET"
        else:
            action = "ABORT_TO_COLD_START"
        return {
            "action": action,
            "p_dogma_star": p_dogma_star,
            "p_refute_star": p_refute_star,
            "expected_utility": u_refute,
            "u_cold": u_cold,
        }


__all__ = [
    "CurlDampingVerdict",
    "EcologicalCascadeAndInheritanceGuard",
    "ExternalMemoryAndToolViabilityGate",
    "FiniteSampleMarginAndInterferenceGuard",
    "GlobalCouplingLyapunovMonitor",
    "SerializedEditVerdict",
    "SlotVsFieldRenormalizationGate",
]
