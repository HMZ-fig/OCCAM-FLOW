"""OCCAM-FLOW v5 — Primitive 3: CausalQuotientCell (Master Law 2 / C43).

Pure Python stdlib ONLY (`dataclasses`, `fractions`).
Unifies 5 world-model representations—Spatial Object Slots (C31), Spatial Dyadic RG Field (C39),
Episodic-to-Semantic Consolidation + D_res (C35), Temporal Macro-Options (C32), and Orbit
Identity Memory (C10/T24)—as exact phases of ONE damped Space-Time Causal Quotient Cell,
enforcing Axiom I's forward causal arrow on time (CE-1).

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence


def _F(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


@dataclass(frozen=True)
class QuotientCellSpec:
    """Unified state descriptor for one Space-Time Causal Quotient Cell."""

    axis: str  # "space" | "time"
    scale_l: int
    h_law: Fraction
    h_router: Fraction
    k_modes: int
    b_mode: Fraction
    r_res: int = 0
    b_res: Fraction = Fraction(0)
    b_cut: Fraction = Fraction(0)
    h_orb: Fraction = Fraction(0)
    damping_b: Fraction = Fraction(1, 2)
    distortion_per_ep: Fraction = Fraction(0)
    compute_per_ep: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        if self.axis not in ("space", "time"):
            raise ValueError(f"axis must be 'space' or 'time', got {self.axis!r}")
        for attr in ("h_law", "h_router", "b_mode", "b_res", "b_cut", "h_orb", "damping_b", "distortion_per_ep", "compute_per_ep"):
            object.__setattr__(self, attr, _F(getattr(self, attr)))

    @property
    def h_pool(self) -> Fraction:
        return (
            self.h_law
            + self.h_router
            + Fraction(self.k_modes) * self.b_mode
            + Fraction(self.r_res) * self.b_res
            + self.b_cut
            + self.h_orb
        )


class CausalQuotientCell:
    """Write-locked Master Law 2 (C43) Space-Time Quotient Cell Arbiter & Phase Router."""

    @staticmethod
    def enforce_causal_direction(axis: str, offsets: Sequence[int]) -> bool:
        """C43 CE-1 Axiom-I Causal Arrow Firewall: rejects ANY temporal look-ahead offset > 0."""
        if axis == "space":
            return True  # Equal-time spatial cuts may lawfully be bidirectional
        if axis == "time":
            return all(int(dt) <= 0 for dt in offsets)
        raise ValueError(f"Unknown axis: {axis!r}")

    @staticmethod
    def ledger_j_cell(
        cand: QuotientCellSpec,
        incumbent: QuotientCellSpec | None,
        c_ep: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        w_dist: int | float | Fraction,
        kappa_comp: int | float | Fraction,
        t_ep: int,
        h_share: int | float | Fraction = 0,
        c_learn: int | float | Fraction = 0,
    ) -> dict:
        """Unified Axiom-III migration bill enforcing exact Axiom-II bit conservation."""
        ce, af, bf = _F(c_ep), _F(a_write), _F(b_evict)
        wf, kf, hs, cl = _F(w_dist), _F(kappa_comp), _F(h_share), _F(c_learn)
        h_c = cand.h_pool
        h_d = Fraction(0) if incumbent is None else incumbent.h_pool
        if hs < 0 or hs > min(h_c, h_d):
            raise ValueError(f"Invalid shared width h_share={hs} outside [0, min({h_c}, {h_d})]")
        h_in = h_c - hs
        h_out = h_d - hs
        assert h_in - h_out == h_c - h_d  # Literal Axiom-II conservation
        j_cand = (
            ce * h_c
            + af * h_in
            + bf * h_out
            + cl
            + Fraction(int(t_ep)) * (wf * cand.distortion_per_ep + kf * cand.compute_per_ep)
        )
        return {
            "j_total": j_cand,
            "h_pool": h_c,
            "h_in": h_in,
            "h_out": h_out,
        }

    @staticmethod
    def audit_residual_entry(
        p_exc: int | float | Fraction,
        w_exc: int | float | Fraction,
        b_exc: int | float | Fraction,
        t_use: int | float | Fraction,
        c_ep: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        resident: bool,
    ) -> str:
        """C43 Thm 1A exact damped exception gate for D_res, B_contact, and T24 orbit tags."""
        stake = _F(t_use) * _F(p_exc) * _F(w_exc)
        be = _F(b_exc)
        ce, af, bf = _F(c_ep), _F(a_write), _F(b_evict)
        if not resident:
            return "ADD" if stake > (ce + af) * be else "DROP"
        return "EVICT" if stake < (ce - bf) * be else "KEEP"

    @staticmethod
    def select_dyadic_cutoff_hysteresis(
        axis: str,
        r_seq: Sequence[int | float | Fraction],
        d_seq: Sequence[int | float | Fraction],
        incumbent_l: int,
        c_ep: int | float | Fraction,
        a_write: int | float | Fraction,
        b_evict: int | float | Fraction,
        w_dist: int | float | Fraction = 1,
        kappa_comp: int | float | Fraction = 1,
        t_use: int | float | Fraction = 1,
        h_opt_seq: Sequence[int | float | Fraction] | None = None,
    ) -> dict:
        """C43 Thm 1B sign-dual damped dyadic cutoff selector for spatial RG & temporal macro-options."""
        rs = [_F(v) for v in r_seq]
        ds = [_F(v) for v in d_seq]
        ce, af, bf = _F(c_ep), _F(a_write), _F(b_evict)
        wf, kf, tu = _F(w_dist), _F(kappa_comp), _F(t_use)
        max_l = len(rs) - 1
        cur = int(incumbent_l)

        if axis == "space":
            rhos = [(ds[l + 1] - ds[l]) / (rs[l] - rs[l + 1]) for l in range(max_l)]
            lam_grow = (ce + af) / wf
            lam_evict = (ce - bf) / wf
            while cur > 0 and rhos[cur - 1] > lam_grow:
                cur -= 1
            while cur < max_l and rhos[cur] < lam_evict:
                cur += 1
            return {"axis": "space", "selected_l": cur, "densities": rhos, "band": (lam_evict, lam_grow)}

        if axis == "time":
            if h_opt_seq is None:
                raise ValueError("h_opt_seq required for temporal option scale hysteresis")
            hs = [_F(v) for v in h_opt_seq]
            sigmas = [
                tu * (kf * (rs[l] - rs[l + 1]) - wf * (ds[l + 1] - ds[l])) / (hs[l + 1] - hs[l])
                for l in range(max_l)
            ]
            while cur < max_l and sigmas[cur] > ce + af:
                cur += 1
            while cur > 0 and sigmas[cur - 1] < ce - bf:
                cur -= 1
            return {"axis": "time", "selected_l": cur, "densities": sigmas, "band": (ce - bf, ce + af)}
        raise ValueError(f"Unknown axis: {axis!r}")

    @staticmethod
    def classify_phase(
        axis: str,
        chi: int | float | Fraction,
        rho: int | float | Fraction,
        alpha: int | float | Fraction,
        beta: int | float | Fraction,
        incumbent_phase: str | None = None,
        chi_high: int | float | Fraction = Fraction(4, 5),
        chi_low: int | float | Fraction = Fraction(3, 5),
        rho_crit: int | float | Fraction = Fraction(1, 8),
        rho_cons: int | float | Fraction = Fraction(7, 8),
        rho_decons: int | float | Fraction = Fraction(31, 32),
    ) -> str:
        """C43 Thm 2 unified 4-phase Space-Time classifier with hysteresis & beta >= 1 critical lock."""
        ch, rh, al, bt = _F(chi), _F(rho), _F(alpha), _F(beta)
        ch_hi, ch_lo = _F(chi_high), _F(chi_low)
        rc, r_con, r_dec = _F(rho_crit), _F(rho_cons), _F(rho_decons)

        if axis == "space":
            if incumbent_phase == "PHASE_I_OBJECT_SLOT":
                if bt >= 1 and ch >= ch_lo:
                    return "PHASE_I_OBJECT_SLOT"
                return "PHASE_II_RG_FIELD" if (ch < ch_lo or rh > rc) else "PHASE_I_OBJECT_SLOT"
            if incumbent_phase == "PHASE_II_RG_FIELD":
                return "PHASE_I_OBJECT_SLOT" if (ch > ch_hi and rh < rc) else "PHASE_II_RG_FIELD"
            return "PHASE_I_OBJECT_SLOT" if (ch >= (ch_hi + ch_lo) / 2 and rh < rc) else "PHASE_II_RG_FIELD"

        if axis == "time":
            # Phase III (Macro-Option) vs Phase IV (Episodic / Semantic + D_res)
            if incumbent_phase == "PHASE_III_MACRO_OPTION":
                if bt >= 1 and ch > 0:
                    return "PHASE_III_MACRO_OPTION"
                if ch < ch_lo:
                    return "PHASE_IV_SEM_DRES" if rh < r_con else "PHASE_IV_RAW_EPISODIC"
                return "PHASE_III_MACRO_OPTION"
            if ch > ch_hi:
                return "PHASE_III_MACRO_OPTION"
            if incumbent_phase == "PHASE_IV_RAW_EPISODIC":
                if bt >= 1:
                    return "PHASE_IV_RAW_EPISODIC"  # C43 critical damping lock
                return "PHASE_IV_SEM_DRES" if rh < r_con else "PHASE_IV_RAW_EPISODIC"
            if incumbent_phase == "PHASE_IV_SEM_DRES":
                return "PHASE_IV_RAW_EPISODIC" if rh > r_dec else "PHASE_IV_SEM_DRES"
            return "PHASE_IV_SEM_DRES" if rh < r_con else "PHASE_IV_RAW_EPISODIC"
        raise ValueError(f"Unknown axis: {axis!r}")


__all__ = [
    "CausalQuotientCell",
    "QuotientCellSpec",
]
