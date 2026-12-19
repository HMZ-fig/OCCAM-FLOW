"""OCCAM-FLOW v5 — Primitive 5: PortBridge & NeuralInt4ContractAuditor (C45 + C47).

Pure Python stdlib ONLY (`dataclasses`, `fractions`, `math`).
Unifies Master Law 4 (C45: Continuous-Neural to Discrete-int4 Axiom Contract, Zero-Bit-
Smuggling Scratchpad Billing & Progressive Frozen-int4 Stacking) and Master Law 6
(C47: Physical-World 4-Prior Discoverability Specification + W1-W5 Engineering Contracts),
plus GF(16) external-memory MAC verification (C40).

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Sequence

from .immutable_kernel import FlowRecord, ImmutableKernel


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


def _gf16_mul(a: int, b: int) -> int:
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


@dataclass(frozen=True)
class PhysicsPriorSpec:
    """Explicit, Layer-2A-refutable physical-world inductive priors (C47 Thm 2 + Walls W1/W5)."""

    p_loc_radius: int = 2
    p_loc_degree: int = 3
    p_sym_group: str = "S_M_x_Z_P"
    p_hier_staircase_depth: int = 3
    p_sparse_group_test: bool = True
    cfl_max_speed: Fraction = Fraction(1)
    lipschitz_cap: Fraction = Fraction(1)


class NeuralInt4ContractAuditor:
    """Write-locked Master Law 4 (C45) 4-Invariant Layer-3 Neural Contract Auditor."""

    @staticmethod
    def audit_i1_lse_and_ripr(
        lse_bits: float,
        h_w_bits: float,
        tv_hat: float,
        n_samples: int,
        k_bins: int,
        alpha: float = 0.05,
        b_req: float = 0.05,
    ) -> dict:
        """Invariant I1 (C26 + C38): DPI-safe LSE ceiling & finite-sample RIPr empowerment floor."""
        if lse_bits > h_w_bits + 1e-9 or lse_bits < -1e-9:
            return {"passed": False, "reason": "c26_dpi_ceiling_violated", "b_safe": 0.0}
        if n_samples <= 0 or k_bins < 2:
            return {"passed": False, "reason": "c38_undersampled", "b_safe": 0.0}
        n_refuse = 2.0 * math.log(((1 << k_bins) - 2) / alpha)
        delta_ripr = math.sqrt(n_refuse / n_samples)
        if delta_ripr >= 1.0 or tv_hat <= delta_ripr:
            return {"passed": False, "reason": "c38_ripr_margin_refused", "delta_ripr": delta_ripr, "b_safe": 0.0}
        b_safe = ((tv_hat - delta_ripr) ** 2) / (2.0 * math.log(2.0))
        ok = b_safe >= b_req
        return {
            "passed": ok,
            "reason": "i1_passed" if ok else "b_safe_below_b_req",
            "delta_ripr": delta_ripr,
            "b_safe": b_safe,
        }

    @staticmethod
    def audit_i2_non_collapse(
        trace_cov: float,
        rank_cov: int,
        sigma_sq: float,
        v_max: float,
        dim_p: int,
        b_req: float,
    ) -> dict:
        """Invariant I2 (C05 + C09 + C38): Paired action-contrast variance & effective-rank floor."""
        tr_floor = max(
            2.0 * sigma_sq * math.log(2.0) * b_req,
            dim_p * sigma_sq * (2.0 ** (2.0 * b_req / max(1, dim_p)) - 1.0),
        )
        rank_floor = math.ceil(2.0 * b_req / math.log2(1.0 + v_max / max(1e-12, sigma_sq)))
        ok = (trace_cov >= tr_floor - 1e-12) and (int(rank_cov) >= rank_floor)
        return {
            "passed": ok,
            "reason": "i2_passed" if ok else "latent_collapse_detected",
            "trace_floor": tr_floor,
            "rank_floor": rank_floor,
        }

    @staticmethod
    def quant_perturbation_bound(
        l_w: int | float | Fraction,
        w_max_avg: int | float | Fraction,
        bits_b: int = 4,
    ) -> Fraction:
        """Exact symmetric b-bit worst-case perturbation L_w * W_max / (2 * (2^(b-1) - 1))."""
        q_b = (1 << (int(bits_b) - 1)) - 1
        return _F(l_w) * _F(w_max_avg) / Fraction(2 * q_b)

    @staticmethod
    def audit_i3_quantization_horizon(
        eps_0: int | float | Fraction,
        eta: int | float | Fraction,
        delta_tilde: int | float | Fraction,
        eps_q: int | float | Fraction,
        k_req: int | None = None,
    ) -> dict:
        """Invariant I3 (C45 Thm 1 + C25): Certifies post-int4 Dobrushin horizon k*_int4 >= k_req."""
        e0, et, dt, eq = _F(eps_0), _F(eta), _F(delta_tilde), _F(eps_q)
        eps_int4 = min(Fraction(1), e0 + eq)
        k_int4 = _dobrushin_k_star(eps_int4, et, dt)
        slack_inf = (Fraction(1) - et) * dt - e0
        if k_req is None:
            ok = k_int4 is None
        else:
            ok = (k_int4 is None) or (k_int4 >= int(k_req))
        return {
            "passed": ok,
            "eps_int4": eps_int4,
            "k_int4": k_int4,
            "slack_inf": slack_inf,
            "reason": "i3_passed" if ok else "post_quant_horizon_collapsed",
        }

    @classmethod
    def select_min_bit_scheme(
        cls,
        n_params: int,
        l_w: int | float | Fraction,
        w_small: int | float | Fraction,
        outlier_ratio: int | float | Fraction,
        eps_0: int | float | Fraction,
        eta: int | float | Fraction,
        delta_tilde: int | float | Fraction,
        scale_bits: int = 8,
        group_candidates: Sequence[int] = (64, 32, 16, 8, 4, 2),
        k_req: int | None = None,
    ) -> dict:
        """Selects minimum FlatBitPool-cost scheme across {per_tensor_int4, group_int4(G*), int8}."""
        p = int(n_params)
        ws, kap = _F(w_small), _F(outlier_ratio)
        options: list[tuple[int, str, int, Fraction]] = []

        # Per-tensor int4 and group-wise int4 candidates
        for g in sorted({min(p, int(g0)) for g0 in group_candidates if int(g0) > 0}, reverse=True):
            n_g = math.ceil(p / g)
            w_avg = (Fraction(1) + Fraction(g, p) * (kap - 1)) * ws
            eq = cls.quant_perturbation_bound(l_w, w_avg, bits_b=4)
            ver = cls.audit_i3_quantization_horizon(eps_0, eta, delta_tilde, eq, k_req=k_req)
            if ver["passed"]:
                bits = ImmutableKernel.packed_int4_bits(p, n_scales=n_g, scale_bits=scale_bits)
                name = "per_tensor_int4" if n_g == 1 else f"group_int4_G{g}"
                options.append((bits, name, g, eq))

        # Per-tensor int8 fallback
        eq_8 = cls.quant_perturbation_bound(l_w, kap * ws, bits_b=8)
        ver_8 = cls.audit_i3_quantization_horizon(eps_0, eta, delta_tilde, eq_8, k_req=k_req)
        if ver_8["passed"]:
            bits_8 = 8 * p + scale_bits
            options.append((bits_8, "per_tensor_int8", p, eq_8))

        if not options:
            return {"feasible": False, "scheme": "clamp_lipschitz_required", "bits": None, "eps_q": None}
        best_bits, best_name, best_g, best_eq = min(options, key=lambda x: x[0])
        return {"feasible": True, "scheme": best_name, "group_size": best_g, "bits": best_bits, "eps_q": best_eq}

    @staticmethod
    def audit_i4_scratchpad_and_freeze(
        used_bits: int,
        capacity_bits: int,
        outlet_bits: int,
        delta_p: int,
        m_opt_bits: int,
        frozen_bits: int,
        act_bits: int = 0,
        frozen_bank_immutable: bool = True,
    ) -> dict:
        """Invariant I4 (C45 Thm 2 + C38): Zero-Bit-Smuggling & Synchronous Outlet Flush."""
        plastic_bits = int(delta_p) * int(m_opt_bits) + int(act_bits)
        if not frozen_bank_immutable:
            return {"passed": False, "reason": "frozen_organ_bank_mutated"}
        if int(frozen_bits) > plastic_bits:
            return {"passed": False, "reason": "freeze_must_not_expand_bits"}
        if int(used_bits) + plastic_bits > int(capacity_bits):
            return {"passed": False, "reason": "scratchpad_exceeds_b_core_bit_smuggling"}
        flush_bits = plastic_bits - int(frozen_bits)
        t_flush = 0 if flush_bits == 0 else math.ceil(flush_bits / max(1, int(outlet_bits)))
        return {
            "passed": True,
            "reason": "i4_passed",
            "plastic_bits": plastic_bits,
            "frozen_bits": int(frozen_bits),
            "flush_bits": flush_bits,
            "t_flush_ticks": t_flush,
        }

    @staticmethod
    def header_aware_optimal_chunk(
        b_eff: int, m_opt: int, m_frz: int, h_hdr: int
    ) -> tuple[float, float]:
        """Exact C45 Thm 2B Corollary: header-aware optimal stacking chunk size Delta_P*."""
        dm = m_opt - m_frz
        rad = 1.0 + (b_eff * m_frz) / (dm * h_hdr)
        dp_star = (h_hdr / m_frz) * (math.sqrt(rad) - 1.0)
        p_stack_star = (b_eff - 2.0 * dm * dp_star) / m_frz
        return dp_star, p_stack_star


class PortBridge:
    """Master Law 4 + 6 (C45 + C47) Fail-Closed Continuous-to-Discrete Lifecycle Manager."""

    def __init__(
        self,
        kernel: ImmutableKernel,
        priors: PhysicsPriorSpec | None = None,
    ) -> None:
        self.kernel = kernel
        self.priors = PhysicsPriorSpec() if priors is None else priors
        self.frozen_organs: dict[str, dict] = {}
        self._active_scratchpads: dict[str, dict] = {}

    def reserve_plastic_scratchpad(
        self,
        organ_id: str,
        delta_p: int,
        m_opt_bits: int = 96,
        n_scales: int = 1,
        scale_bits: int = 8,
        header_bits: int = 0,
        act_bits: int = 0,
    ) -> tuple[bool, str, dict]:
        """Step 2 of C45 Protocol: Reserve full fp32+optimizer scratchpad BEFORE training."""
        frz_bits = self.kernel.packed_int4_bits(delta_p, n_scales=n_scales, scale_bits=scale_bits, header_bits=header_bits)
        audit = NeuralInt4ContractAuditor.audit_i4_scratchpad_and_freeze(
            used_bits=self.kernel.used_bits,
            capacity_bits=self.kernel.capacity_bits,
            outlet_bits=self.kernel.outlet_bits,
            delta_p=delta_p,
            m_opt_bits=m_opt_bits,
            frozen_bits=frz_bits,
            act_bits=act_bits,
            frozen_bank_immutable=True,
        )
        if not audit["passed"]:
            return False, audit["reason"], audit

        base_rid = f"{organ_id}::base"
        flush_bits = audit["flush_bits"]
        d_out = max(1, self.kernel.outlet_bits)
        # Split scratchpad delta into <= D_out chunks for synchronous Axiom-II flushing (C03/C45)
        recs = [FlowRecord(rid=base_rid, bits=frz_bits, tier="topology", frozen=False)]
        chunk_ids: list[str] = []
        rem = flush_bits
        c_idx = 0
        while rem > 0:
            cb = min(rem, d_out)
            cid = f"{organ_id}::scr_{c_idx}"
            recs.append(FlowRecord(rid=cid, bits=cb, tier="activation", frozen=False))
            chunk_ids.append(cid)
            rem -= cb
            c_idx += 1

        ok, why = self.kernel.commit_records(add_records=recs)
        if not ok:
            return False, why, audit
        self._active_scratchpads[organ_id] = {
            "base_rid": base_rid,
            "chunk_ids": chunk_ids,
            "frozen_bits": frz_bits,
            "delta_p": int(delta_p),
            "t_flush": len(chunk_ids),
        }
        return True, "reserved", audit

    def commit_and_freeze_int4(
        self,
        organ_id: str,
        i1_ok: bool,
        i2_ok: bool,
        i3_ok: bool,
        metadata: dict | None = None,
    ) -> tuple[bool, str, int]:
        """Step 3-4 of C45 Protocol: Fail-closed I1-I4 audit, freeze int4, synchronously flush scratchpad."""
        if organ_id not in self._active_scratchpads:
            return False, "no_reserved_scratchpad", 0
        info = self._active_scratchpads.pop(organ_id)
        chunks = list(info["chunk_ids"])
        if not (i1_ok and i2_ok and i3_ok):
            # Fail-closed abort: evict scratchpad chunks + base synchronously across ticks
            ticks = 0
            for cid in chunks:
                ok, why = self.kernel.commit_records(evict_ids=[cid])
                assert ok, f"Abort flush failed: {why}"
                ticks += 1
            # Base may need chunked flush only if <= D_out (guaranteed for valid chunks)
            if self.kernel.pool.records[info["base_rid"]].bits <= self.kernel.outlet_bits:
                ok, why = self.kernel.commit_records(evict_ids=[info["base_rid"]])
                assert ok, f"Abort base evict failed: {why}"
                ticks += 1
            return False, "fail_closed_invariant_rejected", ticks

        # Mark immutable frozen int4 organ and flush scratchpad chunks synchronously (1 chunk/tick <= D_out)
        self.kernel.pool.records[info["base_rid"]].frozen = True
        ticks = 0
        for cid in chunks:
            ok, why = self.kernel.commit_records(evict_ids=[cid])
            assert ok, f"Synchronous scratchpad flush failed: {why}"
            ticks += 1
        self.frozen_organs[organ_id] = {
            "base_rid": info["base_rid"],
            "frozen_bits": info["frozen_bits"],
            "delta_p": info["delta_p"],
            "metadata": {} if metadata is None else dict(metadata),
        }
        return True, "frozen_int4_committed", ticks

    @staticmethod
    def gf16_mac_tag(blocks: Sequence[int], key: int) -> int:
        """C40 external-memory anti-tamper polynomial MAC over GF(16)."""
        k = int(key) & 0xF
        tag = 0
        k_pow = 1
        for blk in blocks:
            tag ^= _gf16_mul(int(blk) & 0xF, k_pow)
            k_pow = _gf16_mul(k_pow, k)
        return tag

    @classmethod
    def verify_gf16_mac(cls, blocks: Sequence[int], key: int, expected_tag: int) -> bool:
        return cls.gf16_mac_tag(blocks, key) == (int(expected_tag) & 0xF)


__all__ = [
    "NeuralInt4ContractAuditor",
    "PhysicsPriorSpec",
    "PortBridge",
]
