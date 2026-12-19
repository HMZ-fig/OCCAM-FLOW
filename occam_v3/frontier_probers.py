"""Layer 2B Frontier Probers & Multimodal Bridge Operators (C26, C28).

Compiled directly from exact finite-information theorems & Fraction check suites:
  1. MixtureBitGainMeter (`C26` CONTINUOUS_IRREVERSIBLE_BRIDGE):
     Differentiable PyTorch M-component Gaussian Mixture NLL with DPI-safe self-consistent
     Log-Sum-Exp bit-gain estimator L_LSE <= I(Y; W) <= H(W) (curing single-Gaussian 0-bit
     under-count AND >3x DPI over-count on bimodal contact dynamics) + prospective Bayes-MAP
     finite port symbolizer preserving C05 certified empowerment.
  2. SparseGroupInteractionProber (`C28` SPARSE_HIGHER_ORDER_AND_BINDING):
     Complement-clamped Hwang Generalized Binary Splitting (O(u log2 D) probes) + exact
     non-adaptive BCH [15, 5, 7] 10-probe GF(2^4) syndrome decoder recovering all 576
     weight-<=3 XOR supports on D=15 + randomized antipodal switchback against cancellation.
  3. ActiveCarrierBinder (`C28` SPARSE_HIGHER_ORDER_AND_BINDING):
     Active bit-plane switchback identifying signed channel permutations in B_d in
     1 + ceil(log2 d) ticks + Stage-0/Stage-1 Paid Abort-to-Cold-Start Gate capping
     negative transfer deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)


class MixtureBitGainMeter(nn.Module):
    """Differentiable Gaussian-Mixture LSE bit-gain meter & prospective MAP symbolizer (C26)."""

    def __init__(
        self,
        n_modes: int,
        n_components: int = 3,
        min_log_std: float = -3.5,
        max_log_std: float = 4.0,
    ) -> None:
        super().__init__()
        self.n_modes = int(n_modes)
        self.n_components = int(n_components)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.mix_logits = nn.Parameter(torch.zeros(self.n_modes, self.n_components))
        self.means = nn.Parameter(torch.zeros(self.n_modes, self.n_components))
        self.log_stds = nn.Parameter(torch.zeros(self.n_modes, self.n_components))

    @torch.no_grad()
    def init_from_quantiles(self, y: torch.Tensor, w: torch.Tensor) -> None:
        """Spread mixture component centers across per-mode empirical quantiles."""
        qs = np.linspace(0.15, 0.85, self.n_components) if self.n_components > 1 else np.array([0.5])
        y_np = y.detach().cpu().numpy().reshape(-1)
        w_np = w.detach().cpu().numpy().reshape(-1)
        for m in range(self.n_modes):
            ym = y_np[w_np == m]
            if len(ym) == 0:
                continue
            centers = np.quantile(ym, qs).astype(np.float32)
            spread = max(0.15, float(np.std(ym)) / max(1.0, float(self.n_components)))
            self.means.data[m] = torch.tensor(centers, dtype=torch.float32)
            self.log_stds.data[m].fill_(math.log(spread))
            self.mix_logits.data[m].zero_()

    def log_prob_all_modes(self, y: torch.Tensor) -> torch.Tensor:
        """Returns (N, n_modes) log q_theta(y | w) in nats."""
        y_col = y.reshape(-1, 1, 1)  # (N, 1, 1)
        log_pi = F.log_softmax(self.mix_logits, dim=-1).unsqueeze(0)  # (1, K, M)
        log_sd = torch.clamp(self.log_stds, self.min_log_std, self.max_log_std).unsqueeze(0)
        sd = torch.exp(log_sd)
        mu = self.means.unsqueeze(0)
        log_gauss = -0.5 * math.log(2.0 * math.pi) - log_sd - 0.5 * (((y_col - mu) / sd) ** 2)
        return torch.logsumexp(log_pi + log_gauss, dim=-1)

    def fit_nll(
        self,
        y_train: torch.Tensor,
        w_train: torch.Tensor,
        steps: int = 250,
        lr: float = 0.08,
    ) -> float:
        self.init_from_quantiles(y_train, w_train)
        opt = torch.optim.Adam(self.parameters(), lr=float(lr))
        w_idx = w_train.long().reshape(-1)
        last_loss = 0.0
        for _ in range(int(steps)):
            opt.zero_grad()
            lp = self.log_prob_all_modes(y_train)
            nll = -torch.mean(lp[torch.arange(len(w_idx)), w_idx])
            nll.backward()
            opt.step()
            last_loss = float(nll.item())
        return last_loss

    @torch.no_grad()
    def lse_bit_gain(
        self,
        y_eval: torch.Tensor,
        w_eval: torch.Tensor,
        prior: Sequence[float] | None = None,
    ) -> float:
        """DPI-safe self-consistent Log-Sum-Exp bit-gain L_LSE <= I(Y; W) <= H(W)."""
        lp = self.log_prob_all_modes(y_eval)  # (N, K)
        if prior is None:
            log_p = torch.full((1, self.n_modes), -math.log(self.n_modes), dtype=lp.dtype)
        else:
            p_t = torch.tensor(list(prior), dtype=lp.dtype).clamp_min(1e-12)
            p_t = p_t / p_t.sum()
            log_p = torch.log(p_t).unsqueeze(0)
        log_joint = lp + log_p
        log_marg = torch.logsumexp(log_joint, dim=-1)  # log sum_{w'} p(w') q(y|w')
        w_idx = w_eval.long().reshape(-1)
        log_cond = lp[torch.arange(len(w_idx)), w_idx]
        return float(torch.mean((log_cond - log_marg) / LN2).item())

    @torch.no_grad()
    def symbolize_and_certify(
        self,
        y_eval: torch.Tensor,
        w_eval: torch.Tensor,
        prior: Sequence[float] | None = None,
    ) -> dict[str, float]:
        """Prospective Bayes-MAP port symbolizer returning C05 column-max sum S(phi*)."""
        lp = self.log_prob_all_modes(y_eval)
        if prior is not None:
            p_t = torch.tensor(list(prior), dtype=lp.dtype).clamp_min(1e-12)
            lp = lp + torch.log(p_t / p_t.sum()).unsqueeze(0)
        syms = torch.argmax(lp, dim=-1).cpu().numpy()
        w_np = w_eval.long().reshape(-1).cpu().numpy()
        table = np.zeros((self.n_modes, self.n_modes), dtype=np.float64)
        for m in range(self.n_modes):
            sel = syms[w_np == m]
            if len(sel) > 0:
                for k in range(self.n_modes):
                    table[m, k] = float(np.mean(sel == k))
        col_max_sum = float(np.sum(np.max(table, axis=0)))
        return {"col_max_sum": col_max_sum, "certified_positive": float(col_max_sum > 1.05)}


class SparseGroupInteractionProber:
    """Sparse k>=3 interaction discovery via Hwang GBS & exact BCH [15, 5, 7] (C28)."""

    def __init__(self) -> None:
        self._bch_h, self._bch_table = self._build_bch_15_5_7()

    @staticmethod
    def _gf16_mul(a: int, b: int) -> int:
        res = 0
        for _ in range(4):
            if b & 1:
                res ^= a
            hi = a & 8
            a = (a << 1) & 15
            if hi:
                a ^= 0b0011  # x^4 + x + 1
            b >>= 1
        return res

    @classmethod
    def _gf16_pow(cls, base: int, exp: int) -> int:
        res = 1
        b = base
        e = exp
        while e > 0:
            if e & 1:
                res = cls._gf16_mul(res, b)
            b = cls._gf16_mul(b, b)
            e >>= 1
        return res

    @classmethod
    def _build_bch_15_5_7(cls) -> tuple[list[list[int]], dict[int, tuple[int, ...]]]:
        """Construct exact 10x15 binary parity-check matrix H for BCH [15,5,7] over GF(2^4)."""
        # Roots alpha (4 bits), alpha^3 (4 bits), alpha^5 (2 bits in GF(2^2) subfield {0,1,w,w^2})
        alpha = 2
        # Map GF(2^2) elements {0, 1, alpha^5=6, alpha^10=7} to 2-bit vectors
        a5 = cls._gf16_pow(alpha, 5)
        a10 = cls._gf16_pow(alpha, 10)
        gf4_map = {0: (0, 0), 1: (1, 0), a5: (0, 1), a10: (1, 1)}
        cols = []
        for j in range(15):
            v1 = cls._gf16_pow(alpha, j)
            v3 = cls._gf16_pow(alpha, (3 * j) % 15)
            v5 = cls._gf16_pow(alpha, (5 * j) % 15)
            b5_0, b5_1 = gf4_map[v5]
            col = [
                (v1 >> 0) & 1, (v1 >> 1) & 1, (v1 >> 2) & 1, (v1 >> 3) & 1,
                (v3 >> 0) & 1, (v3 >> 1) & 1, (v3 >> 2) & 1, (v3 >> 3) & 1,
                b5_0, b5_1,
            ]
            cols.append(col)
        h_rows = [[cols[j][r] for j in range(15)] for r in range(10)]
        # Precompute unique syndrome -> support lookup for all sum_{w=0}^3 C(15,w) = 576 supports
        col_masks = [sum(cols[j][r] << r for r in range(10)) for j in range(15)]
        table: dict[int, tuple[int, ...]] = {0: ()}
        for w in (1, 2, 3):
            for supp in combinations(range(15), w):
                syn = 0
                for j in supp:
                    syn ^= col_masks[j]
                if syn in table:
                    raise RuntimeError("BCH [15,5,7] syndrome collision!")
                table[syn] = supp
        return h_rows, table

    def bch15_discover_xor(self, binary_xor_oracle: Callable[[Sequence[int]], int]) -> tuple[tuple[int, ...], int]:
        """Recover any hidden XOR support of weight <= 3 on D=15 in exact 10 active probes."""
        syn = 0
        for r, probe in enumerate(self._bch_h):
            bit = int(binary_xor_oracle(probe)) & 1
            syn |= bit << r
        return self._bch_table[syn], len(self._bch_h)

    @staticmethod
    def hwang_gbs_discover(
        group_active_oracle: Callable[[Sequence[int]], bool],
        d_dim: int,
        u_bound: int,
    ) -> tuple[tuple[int, ...], int]:
        """Hwang Generalized Binary Splitting recovering <= u_bound active channels."""
        remaining = list(range(int(d_dim)))
        found: list[int] = []
        probes = 0
        u_rem = int(u_bound)

        while remaining and u_rem > 0:
            n = len(remaining)
            if n <= 2 * u_rem - 2:
                # Test remaining items individually
                cand = remaining.pop(0)
                probes += 1
                if group_active_oracle([cand]):
                    found.append(cand)
                    u_rem -= 1
                continue
            alpha = int(math.floor(math.log2((n - u_rem + 1) / float(u_rem))))
            g_size = min(n, 1 << alpha)
            group = remaining[:g_size]
            probes += 1
            if not group_active_oracle(group):
                remaining = remaining[g_size:]
                continue
            # Binary split inside positive group to find first active element
            lo, hi = 0, len(group)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                probes += 1
                if group_active_oracle(group[lo:mid]):
                    hi = mid
                else:
                    lo = mid
            active_elem = group[lo]
            found.append(active_elem)
            u_rem -= 1
            # Discard negative prefix group[:lo] and isolated active_elem
            remaining = group[lo + 1 :] + remaining[g_size:]
        return tuple(sorted(found)), probes

    @staticmethod
    def antipodal_switchback_detect(
        antipodal_oracle: Callable[[np.ndarray], float],
        subset_indices: Sequence[int],
        d_dim: int,
        n_trials: int = 8,
        seed: int = 0,
        tol: float = 1e-6,
    ) -> bool:
        """Defeat signed cancellation via randomized antipodal flips inside subset_indices."""
        rng = np.random.default_rng(int(seed))
        base = np.ones(int(d_dim), dtype=np.float32)
        y0 = float(antipodal_oracle(base))
        sub = list(subset_indices)
        for _ in range(int(n_trials)):
            u = base.copy()
            mask = rng.integers(0, 2, size=len(sub))
            for idx, flip in zip(sub, mask):
                if flip:
                    u[idx] = -1.0
            if abs(float(antipodal_oracle(u)) - y0) > tol:
                return True
        return False


@dataclass(frozen=True)
class CarrierBindingResult:
    valid_bijection: bool
    perm_src_of_dst: tuple[int, ...]
    signs: tuple[int, ...]
    ticks_used: int
    abort_reason: str | None


class ActiveCarrierBinder:
    """Active bit-plane switchback carrier binder + Paid Abort-to-Cold-Start Gate (C28)."""

    def bind_signed_permutation(
        self,
        channel_oracle: Callable[[np.ndarray], np.ndarray],
        d_dim: int,
        tol: float = 0.25,
    ) -> CarrierBindingResult:
        """Identify exact signed permutation alpha_M in B_d in 1 + ceil(log2 d) ticks."""
        d = int(d_dim)
        n_bits = int(math.ceil(math.log2(max(2, d))))
        # Tick 0: all +1 reference probe recovers signs & detects dead channels
        u0 = np.ones(d, dtype=np.float32)
        y0 = np.asarray(channel_oracle(u0), dtype=np.float32).reshape(d)
        ticks = 1
        if np.any(np.abs(y0) < tol):
            return CarrierBindingResult(False, (), (), ticks, "dead_channel_detected")
        signs = tuple(1 if float(v) >= 0.0 else -1 for v in y0)
        decoded_src = [0] * d
        for b in range(n_bits):
            ub = np.array([-1.0 if ((j >> b) & 1) else 1.0 for j in range(d)], dtype=np.float32)
            yb = np.asarray(channel_oracle(ub), dtype=np.float32).reshape(d)
            ticks += 1
            for i in range(d):
                if float(yb[i]) * float(y0[i]) < 0.0:
                    decoded_src[i] |= 1 << b
        # Verify exact bijection over 0..d-1
        if len(set(decoded_src)) != d or any(s < 0 or s >= d for s in decoded_src):
            return CarrierBindingResult(False, tuple(decoded_src), signs, ticks, "bijection_collision")
        return CarrierBindingResult(True, tuple(decoded_src), signs, ticks, None)

    @staticmethod
    def paid_abort_decision(
        b_bind_probe: float,
        b_bind_exec: float,
        delta_mismatch: float,
        b_scratch: float,
        stage: int = 1,
        valid_bijection: bool = True,
    ) -> dict[str, object]:
        """Exact Paid Abort-to-Cold-Start Gate preventing negative transfer (C28 Theorem 2C)."""
        bp, be, dm, bs = float(b_bind_probe), float(b_bind_exec), float(delta_mismatch), float(b_scratch)
        if stage == 0:
            if bp + be >= bs:
                return {"action": "cold_start", "total_cost": bs, "reason": "stage0_bind_exceeds_scratch"}
            return {"action": "probe_bind", "total_cost": bp, "reason": "stage0_pass"}
        if (not valid_bijection) or (be + dm > bs):
            return {
                "action": "abort_to_cold_start",
                "prospective_cost": bs,
                "sunk_total_cost": bp + bs,
                "reason": "invalid_bijection" if not valid_bijection else "mismatch_exceeds_scratch",
            }
        return {
            "action": "reuse_bound_organ",
            "prospective_cost": be + dm,
            "sunk_total_cost": bp + be + dm,
            "reason": "verified_saving",
        }
