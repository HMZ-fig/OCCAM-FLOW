"""Layer 2: Immutable Axiom Red-Lines (2A) + Safe Self-Adaptive Calibration (2B).

Strict Architectural Boundary:
  - Imports ONLY Python stdlib + Layer 1 (occam_v3.axiom_core). ZERO Layer 3 imports.
  - Section 2A (Immutable Axiom Red-Lines) is structurally locked via MappingProxyType
    and __setattr__ guards: NO Section 2B adaptive parameter can relax RIPr convexity,
    Ville safety (RestartSupermartingaleR), outward-rounded DyadicSwitchbackPaidReferee
    Kraft bounds, or EightPriceWidthTracker invariants.
  - Section 2B (Safe Self-Adaptive Tunables) lives cleanly inside Layer2AdaptiveConfig
    and calibrator classes affecting ONLY sensing scale, normalization, premise noise
    adaptation, polarity/momentum guards, and noise-floor UCB estimation.
"""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import math
import statistics
from types import MappingProxyType

from ..layer1_axiom.axiom_core import (
    LN2,
    UNIT_64,
    bits_to_wealth,
    gf2_insert,
    wealth_to_bits,
)

# =============================================================================
# SECTION 2A: IMMUTABLE AXIOM RED-LINES (NON-EDITABLE BY ANY ADAPTIVE LAYER)
# =============================================================================

SCALE_20 = 1 << 20
PAID_BITS = 12
PAID_UNIT = 1 << PAID_BITS      # 4096 ticks per bit
PAID_FIX = 1 << 48              # 48-bit fixed-point mantissa
PAID_GRID = 16
PAID_LEVEL_DEFAULT = 120
PAID_ACTIVE_NUM = 5
PAID_ACTIVE_DEN = 8
PAID_P_PRICE = 48
PAID_Q_DEN = 659294
DYADIC_SCALES_DEFAULT = (1, 2, 4, 8, 16)
PRICE_MENU_8 = (1, 2, 4, 8, 16, 32, 64, 128)


def _build_exp_table(up):
    """Exact 4096-entry conservative table for 2^(j/4096) via 12 integer isqrt steps."""
    root = 2 * PAID_FIX
    for _ in range(PAID_BITS):
        v = root * PAID_FIX
        root = math.isqrt(v - 1) + 1 if up else math.isqrt(v)
    table = [PAID_FIX]
    for _ in range(PAID_UNIT - 1):
        table.append((table[-1] * root + (PAID_FIX - 1 if up else 0)) // PAID_FIX)
    return tuple(table)


PAID_UP = _build_exp_table(True)
PAID_DOWN = _build_exp_table(False)

AXIOM_REDLINE_SPEC = MappingProxyType(
    {
        "unit_64": UNIT_64,
        "scale_20": SCALE_20,
        "paid_bits": PAID_BITS,
        "paid_unit": PAID_UNIT,
        "paid_fix": PAID_FIX,
        "paid_grid": PAID_GRID,
        "paid_level_default": PAID_LEVEL_DEFAULT,
        "dyadic_scales_default": DYADIC_SCALES_DEFAULT,
        "price_menu_8": PRICE_MENU_8,
        "first_loss_p_ref_num": 7,
        "first_loss_p_ref_den": 32,
        "first_loss_r_declare": 2,
        "first_loss_n_cap": 24,
        "first_loss_k_allowed": (1, 2, 3),
        "first_loss_error_bound": Fraction(49, 1024),
        "up_1": PAID_UP[1],
        "down_1": PAID_DOWN[1],
    }
)


class _ImmutableRedLineBase:
    """Mixin blocking any post-init mutation of Axiom Red-Line safety constants."""

    _IMMUTABLE_ATTRS = frozenset({"_locked"})

    def _lock_redlines(self):
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False) and name in self._IMMUTABLE_ATTRS:
            raise AttributeError(
                f"Immutable Axiom Red-Line attribute '{name}' cannot be modified"
            )
        object.__setattr__(self, name, value)


def _waterfill(q_row, a_row):
    if 1.0 - sum(q_row) <= 1e-15:
        cs = [q / a for q, a in zip(q_row, a_row) if a > 0.0]
        return list(q_row), (min(cs) if cs else 0.0)
    pos = sorted((q / a, q, a) for q, a in zip(q_row, a_row) if a > 0.0)
    if not pos:
        return list(q_row), 0.0
    rem_q, acc_a, c = sum(q_row), 0.0, 0.0
    for idx, (_, q, a) in enumerate(pos):
        acc_a += a
        rem_q -= q
        nxt = pos[idx + 1][0] if idx + 1 < len(pos) else math.inf
        if acc_a * nxt + rem_q >= 1.0 - 1e-15:
            c = max(0.0, (1.0 - rem_q) / acc_a)
            break
    return [max(q, c * a) for q, a in zip(q_row, a_row)], c


def _solve_lin(mat, rhs):
    n = len(rhs)
    M = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        if abs(piv) < 1e-18:
            return None
        M[i] = [v / piv for v in M[i]]
        for r in range(n):
            if r != i:
                f = M[r][i]
                M[r] = [M[r][j] - f * M[i][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


@dataclass(frozen=True)
class RIPrResult:
    b_bits: float
    dual_bits: float
    e_mat: tuple
    e_bot: tuple
    gap_bits: float
    theta: tuple


def solve_ripr(q, lam, rivals=(), include_indep=True, tol=1e-9, max_iter=150):
    """Immutable Red-Line 1: Exact Waterfill-Newton convex-hull RIPr B_lambda(q; conv(A))."""
    M, Y = len(q), len(q[0])
    f = [max(0.0, 1.0 - sum(row)) for row in q]
    ext = (
        [[[1.0 if y == y0 else 0.0 for y in range(Y)] for _ in range(M)] for y0 in range(Y)]
        if include_indep
        else []
    ) + list(rivals)
    K = len(ext)
    th = [1.0 / K] * K

    def _dual(em):
        eb, val = [min(r) for r in em], 0.0
        for m, lm in enumerate(lam):
            if any(qmy > 0.0 and em[m][y] <= 0.0 for y, qmy in enumerate(q[m])) or (
                f[m] > 1e-15 and eb[m] <= 0.0
            ):
                return -math.inf, eb
            s = sum(qmy * math.log2(em[m][y]) for y, qmy in enumerate(q[m]) if qmy > 0.0)
            val += lm * (s + (f[m] * math.log2(eb[m]) if f[m] > 1e-15 else 0.0))
        return val, eb

    def _eval(t):
        A = [[sum(t[k] * ext[k][m][y] for k in range(K)) for y in range(Y)] for m in range(M)]
        W, cs = zip(*[_waterfill(q[m], A[m]) for m in range(M)])
        if any(w > 0.0 and a <= 0.0 for m in range(M) for w, a in zip(W[m], A[m])):
            pr = math.inf
        else:
            pr = max(
                0.0,
                sum(
                    lam[m] * w * math.log2(w / a)
                    for m in range(M)
                    for w, a in zip(W[m], A[m])
                    if w > 0.0
                ),
            )
        er = [
            [
                (W[m][y] / A[m][y])
                if A[m][y] > 0.0
                else (cs[m] if f[m] > 1e-15 else 0.0)
                for y in range(Y)
            ]
            for m in range(M)
        ]
        g = [
            sum(lam[m] * ext[k][m][y] * er[m][y] for m in range(M) for y in range(Y))
            for k in range(K)
        ]
        return pr, A, list(W), list(cs), er, g

    pr, A, W, cs, er, g = _eval(th)
    if math.isinf(pr):
        ei = tuple(tuple(1e6 if q[m][y] > 0.0 else 0.0 for y in range(Y)) for m in range(M))
        return RIPrResult(math.inf, math.inf, ei, tuple(min(r) for r in ei), 0.0, tuple(th))
    best_d, best_e, best_eb = 0.0, [[1.0] * Y for _ in range(M)], [1.0] * M
    for _ in range(max_iter):
        z = max(1.0, max(g))
        en = [[v / z for v in row] for row in er]
        dv_v, eb = _dual(en)
        if dv_v > best_d:
            best_d, best_e, best_eb = dv_v, en, eb
        if pr <= 1e-12 or (pr - best_d) <= tol:
            break
        gbar = sum(th[k] * g[k] for k in range(K))
        act = [k for k in range(K) if th[k] > 1e-13 or g[k] > gbar + 1e-12]
        r = len(act)
        H = [[(1e-9 if i == j else 0.0) for j in range(r)] for i in range(r)]
        for m, lm in enumerate(lam):
            pa, pv = 0.0, [0.0] * r
            for y in range(Y):
                if W[m][y] > q[m][y] + 1e-14 and A[m][y] > 0.0:
                    pa += A[m][y]
                    for i, ki in enumerate(act):
                        pv[i] += ext[ki][m][y]
                elif q[m][y] > 0.0 and A[m][y] > 0.0:
                    wgt = lm * q[m][y] / (A[m][y] * A[m][y])
                    for i, ki in enumerate(act):
                        vi = ext[ki][m][y]
                        if vi:
                            for j in range(i, r):
                                H[i][j] += wgt * vi * ext[act[j]][m][y]
            if pa > 1e-15 and cs[m] > 0.0:
                wgt = lm * cs[m] / pa
                for i in range(r):
                    for j in range(i, r):
                        H[i][j] += wgt * pv[i] * pv[j]
        for i in range(r):
            for j in range(i):
                H[i][j] = H[j][i]
        sol = _solve_lin(
            [H[i] + [1.0] for i in range(r)] + [[1.0] * r + [0.0]],
            [g[ki] for ki in act] + [0.0],
        )
        dv = [0.0] * K
        if sol is not None:
            for i, ki in enumerate(act):
                dv[ki] = 0.0 if (th[ki] <= 1e-13 and sol[i] < 0.0) else sol[i]
        dg, ok = sum(-g[k] * dv[k] for k in range(K)), False
        if dg < -1e-15:
            alp = min([1.0] + [-th[k] / dv[k] for k in range(K) if dv[k] < -1e-15])
            for _ in range(24):
                t2 = [max(0.0, th[k] + alp * dv[k]) for k in range(K)]
                s = sum(t2)
                if s > 0.0:
                    t2 = [x / s for x in t2]
                    pr2, A2, W2, cs2, er2, g2 = _eval(t2)
                    if pr2 <= pr + 1e-4 * alp * dg / LN2:
                        th, pr, A, W, cs, er, g, ok = t2, pr2, A2, W2, cs2, er2, g2, True
                        break
                alp *= 0.5
        if not ok:
            t2 = [th[k] * max(0.0, g[k]) for k in range(K)]
            s = sum(t2)
            th = [x / s for x in t2] if s > 0.0 else list(th)
            pr, A, W, cs, er, g = _eval(th)
    if pr <= 1e-11 or best_d <= 0.0:
        ones = tuple(tuple(1.0 for _ in range(Y)) for _ in range(M))
        return RIPrResult(0.0, 0.0, ones, tuple(1.0 for _ in range(M)), 0.0, tuple(th))
    zc = max(
        sum(lam[m] * ext[k][m][y] * best_e[m][y] for m in range(M) for y in range(Y))
        for k in range(K)
    )
    if zc > 1.0:
        best_e = [[v / (zc * (1.0 + 1e-13)) for v in row] for row in best_e]
        best_d, best_eb = _dual(best_e)
    return RIPrResult(
        pr,
        max(0.0, best_d),
        tuple(tuple(row) for row in best_e),
        tuple(best_eb),
        max(0.0, pr - best_d),
        tuple(th),
    )


class RestartSupermartingaleR(_ImmutableRedLineBase):
    """Immutable Red-Line 2: Exact-integer Ville-safe RIPr W + Restart Supermartingale R."""

    _IMMUTABLE_ATTRS = frozenset({"refute_bits", "gamma", "_locked"})

    def __init__(self, refute_bits=6.0, gamma=0.85):
        if not (0.0 < float(gamma) <= 1.0) or float(refute_bits) <= 0.0:
            raise ValueError("refute_bits must be > 0 and gamma in (0, 1]")
        self.refute_bits = float(refute_bits)
        self.gamma = float(gamma)
        self.models = {}
        self.prices = {}
        self.W = {}
        self.KW = {}
        self.R = {}
        self.KR = {}
        self.epochs = {}
        self.rg = {}
        self._lock_redlines()

    def _q(self, v):
        return max(1, math.floor(((1.0 - self.gamma) + self.gamma * float(v)) * SCALE_20))

    def register_channel(self, rid, q, price_bits, lam, rivals=(), include_indep=True):
        res = solve_ripr(q, lam, rivals, include_indep)
        u = 1.0 / (len(q[0]) + 1)
        ei = [[self._q(v) for v in row] for row in res.e_mat]
        ri = [[self._q(min(16.0, u / max(1e-9, v))) for v in row] for row in q]
        rb = [self._q(min(16.0, u / max(1e-9, 1.0 - sum(row)))) for row in q]
        self.models[rid] = (res, ei, [min(row) for row in ei], ri, rb)
        self.register_stream(rid, price_bits)
        return res

    def register_stream(self, rid, price_bits):
        self.prices[rid] = float(price_bits)
        self.epochs.setdefault(rid, 0)

    def _upd(self, store, cnt, rid, mult_int):
        k = cnt.get(rid, 0) + 1
        cnt[rid] = k
        store[rid] = ((store.get(rid, 0) + UNIT_64 // (k * (k + 1))) * mult_int) // SCALE_20
        return store[rid]

    def observe_channel(self, rid, m, y, active=False):
        _, ei, ebi, ri, rb = self.models[rid]
        self._upd(self.W, self.KW, rid, ebi[m] if y is None else ei[m][y])
        if active:
            self._upd(self.R, self.KR, rid, rb[m] if y is None else ri[m][y])

    def observe_evidence(self, rid, mult_e):
        return self._upd(self.W, self.KW, rid, self._q(mult_e))

    def observe_refute(self, rid, p_pred, p_alt=0.5):
        return self._upd(
            self.R,
            self.KR,
            rid,
            self._q(min(16.0, float(p_alt) / max(1e-9, float(p_pred)))),
        )

    def price_wealth(self, rid):
        return bits_to_wealth(self.prices[rid]) * ((self.epochs.get(rid, 0) + 1) ** 2)

    def refute_wealth(self, rid):
        return bits_to_wealth(self.refute_bits) * ((self.epochs.get(rid, 0) + 1) ** 2)

    def is_certified(self, rid):
        return self.W.get(rid, 0) > self.price_wealth(rid)

    def is_refuted(self, rid):
        return self.R.get(rid, 0) >= self.refute_wealth(rid)

    def wealth_bits(self, rid):
        return wealth_to_bits(self.W.get(rid, 0))

    def refute_log2(self, rid):
        return wealth_to_bits(self.R.get(rid, 0))

    def reset_refute(self, rid):
        self.R[rid] = 0
        self.KR[rid] = 0

    def mark_evicted(self, rid):
        self.epochs[rid] = self.epochs.get(rid, 0) + 1
        self.W[rid] = self.KW[rid] = self.R[rid] = self.KR[rid] = 0

    @staticmethod
    def rank_gap_bound(L, h=0):
        return Fraction(1, (1 << (h * L)) * ((1 << L) - 1))

    def rank_gap_observe(self, sid, vec, L=7, h=0):
        basis, consec = self.rg.get(sid, ({}, 0))
        consec = 0 if gf2_insert(basis, vec) else consec + 1
        self.rg[sid] = (basis, consec)
        return (
            (consec >= L),
            len(basis),
            consec,
            (self.rank_gap_bound(L, h) if consec >= L else Fraction(1)),
        )


def lower_log(n, d):
    """Conservative downward log2(n / d) in integer units of 1/4096 bit (ZERO float)."""
    if n <= 0 or d <= 0:
        raise ValueError("lower_log requires positive integers")
    k = n.bit_length() - d.bit_length()
    v = (n << max(0, -k)) * PAID_FIX // (d << max(0, k))
    if v < PAID_FIX:
        k -= 1
        v = (n << max(0, -k)) * PAID_FIX // (d << max(0, k))
    return k * PAID_UNIT + bisect_right(PAID_UP, v) - 1


def upper_antilog(m):
    """Conservative upward bound on PAID_FIX * 2^(-m / PAID_UNIT) for integer m >= 0."""
    if m < 0:
        raise ValueError("upper_antilog requires m >= 0")
    k, j = divmod(-m, PAID_UNIT)
    return min(PAID_FIX, ((PAID_UP[j] - 1) >> (-k)) + 1)


def log_mixture(logs):
    """Conservative downward log2 of arithmetic mean of 2^(x/PAID_UNIT)."""
    alive = [x for x in logs if x is not None]
    if not alive:
        return None
    top = max(alive)
    mass = 0
    for x in alive:
        k, j = divmod(x - top, PAID_UNIT)
        mass += PAID_DOWN[j] >> (-k)
    if mass <= 0:
        return None
    return top + lower_log(mass, PAID_FIX * len(logs))


class IntegerMixture:
    """16-expert outward-rounded integer martingale for played gain lower floor."""

    def __init__(
        self,
        h,
        active_num=PAID_ACTIVE_NUM,
        active_den=PAID_ACTIVE_DEN,
        level=PAID_LEVEL_DEFAULT,
        q_den=PAID_Q_DEN,
    ):
        h_f = Fraction(h)
        if h_f <= 0:
            raise ValueError("h must be positive")
        self.h = h_f
        self.h_num = h_f.numerator
        self.h_den = h_f.denominator
        self.active_num = int(active_num)
        self.active_den = int(active_den)
        self.level = int(level)
        self.q_den = int(q_den)
        self.logs = [0] * PAID_GRID
        self.observed_active = 0
        self._active_deltas = tuple(
            lower_log(j * self.active_den, PAID_GRID * self.active_num)
            for j in range(1, PAID_GRID + 1)
        )
        self._passive_den = PAID_GRID * PAID_FIX * (self.active_den - self.active_num)
        self._passive_cache = {}
        self._log_inv_level = lower_log(1, self.level)

    def add(self, active, charge_num):
        if charge_num < 0:
            raise ValueError("charge_num must be non-negative")
        logs = self.logs
        if active:
            self.observed_active += charge_num
            deltas = self._active_deltas
            for idx in range(PAID_GRID):
                cur = logs[idx]
                if cur is not None:
                    logs[idx] = cur + deltas[idx]
        else:
            z = upper_antilog(
                (charge_num * self.h_den * PAID_UNIT) // (self.q_den * self.h_num)
            )
            deltas = self._passive_cache.get(z)
            if deltas is None:
                act_den = self.active_den
                p_den = self._passive_den
                gf = PAID_GRID * PAID_FIX
                deltas = tuple(
                    lower_log((gf - j * z) * act_den, p_den) if (gf - j * z) > 0 else None
                    for j in range(1, PAID_GRID + 1)
                )
                self._passive_cache[z] = deltas
            for idx in range(PAID_GRID):
                cur = logs[idx]
                if cur is not None:
                    d_val = deltas[idx]
                    logs[idx] = (cur + d_val) if d_val is not None else None

    def floor_ticks(self):
        lm = log_mixture(self.logs)
        if lm is None:
            return 0
        bits = lm + self._log_inv_level
        return bits if bits > 0 else 0

    def floor(self):
        return Fraction(self.floor_ticks() * self.h_num, PAID_UNIT * self.h_den)


class BlockSwitchbackPaidReferee(_ImmutableRedLineBase):
    """Single-scale Block-Switchback PaidReferee(L, w) scoring max(Y^steady, Y^full)."""

    _IMMUTABLE_ATTRS = frozenset(
        {"L", "w", "m", "h_block", "active_num", "active_den", "level", "q_den", "_locked"}
    )

    def __init__(
        self,
        block_len,
        washout=None,
        h_per_layout=Fraction(13, 2),
        active_num=PAID_ACTIVE_NUM,
        active_den=PAID_ACTIVE_DEN,
        level=PAID_LEVEL_DEFAULT,
        q_den=PAID_Q_DEN,
    ):
        self.L = int(block_len)
        self.w = (self.L // 2) if washout is None else int(washout)
        if not (0 <= self.w < self.L):
            raise ValueError("washout must satisfy 0 <= w < L")
        self.m = self.L - self.w
        self.h_block = Fraction(h_per_layout) * self.L
        self.active_num = int(active_num)
        self.active_den = int(active_den)
        self.level = int(level)
        self.q_den = int(q_den)
        self.q_eff = self.q_den * self.m
        self.mix = IntegerMixture(self.h_block, active_num, active_den, level, self.q_eff)
        self.blocks_seen = 0
        self.active_blocks = 0
        self.observed_active_full = 0
        self.observed_active_steady_scaled = 0
        self._lock_redlines()

    def observe_block(self, active, block_costs_num):
        if len(block_costs_num) != self.L:
            raise ValueError(f"Expected block length {self.L}, got {len(block_costs_num)}")
        self.blocks_seen += 1
        if self.L == 1:
            c0 = int(block_costs_num[0])
            if active:
                self.active_blocks += 1
                self.observed_active_full += c0
                self.observed_active_steady_scaled += c0
                self.mix.add(True, c0)
            else:
                self.mix.add(False, c0)
            return
        steady_sum = sum(int(x) for x in block_costs_num[self.w :])
        scaled_steady = steady_sum * self.L
        if active:
            self.active_blocks += 1
            self.observed_active_full += sum(int(x) for x in block_costs_num)
            self.observed_active_steady_scaled += scaled_steady
            self.mix.add(True, scaled_steady)
        else:
            self.mix.add(False, scaled_steady)

    def accountable_active_spend(self):
        full_f = Fraction(self.observed_active_full, self.q_den)
        steady_f = Fraction(self.observed_active_steady_scaled, self.q_eff)
        return full_f if full_f >= steady_f else steady_f

    def lower_bound(self):
        return self.mix.floor() - self.accountable_active_spend()

    def is_certified(self):
        return self.lower_bound() > 0


class DyadicSwitchbackPaidReferee(_ImmutableRedLineBase):
    """Immutable Red-Line 3: Unknown-tau_mix Dyadic Switchback Tower with Kraft delta_k."""

    _IMMUTABLE_ATTRS = frozenset(
        {"scales", "h_per_layout", "active_num", "active_den", "level", "q_den", "_locked"}
    )

    def __init__(
        self,
        scales=DYADIC_SCALES_DEFAULT,
        h_per_layout=Fraction(13, 2),
        active_num=PAID_ACTIVE_NUM,
        active_den=PAID_ACTIVE_DEN,
        level=PAID_LEVEL_DEFAULT,
        q_den=PAID_Q_DEN,
    ):
        self.scales = tuple(int(s) for s in scales)
        self.h_per_layout = Fraction(h_per_layout)
        self.active_num = int(active_num)
        self.active_den = int(active_den)
        self.level = int(level)
        self.q_den = int(q_den)
        self.refs = {
            L: BlockSwitchbackPaidReferee(
                block_len=L,
                washout=L // 2,
                h_per_layout=self.h_per_layout,
                active_num=self.active_num,
                active_den=self.active_den,
                level=self.level * (1 << (idx + 1)),
                q_den=self.q_den,
            )
            for idx, L in enumerate(self.scales)
        }
        self._lock_redlines()

    def kraft_delta_sum(self):
        return sum(Fraction(1, ref.level) for ref in self.refs.values())

    def observe_block(self, scale_L, active, block_costs_num):
        self.refs[scale_L].observe_block(active, block_costs_num)

    def lower_bound(self, scale_L):
        return self.refs[scale_L].lower_bound()

    def tower_certified(self):
        return all(ref.is_certified() for ref in self.refs.values())

    def carryover_trap_flagged(self):
        lo = self.refs[self.scales[0]].is_certified()
        hi = self.refs[self.scales[-1]].is_certified()
        return lo and (not hi)


class SinglePriceMeter:
    """Single fixed-price lag meter (baseline comparator for EightPriceWidthTracker)."""

    def __init__(self, q):
        self.q = int(q)
        self.paid = 0
        self.excess = None
        self.best = 0

    def end_layout(self):
        self.paid += self.best
        self.excess = None
        self.best = 0

    def read(self, opens, miss):
        if opens:
            self.end_layout()
            self.excess = 0
        elif self.excess is None:
            return
        else:
            self.excess -= 1
        self.excess += self.q * int(miss)
        if self.excess > self.best:
            self.best = self.excess

    def lower(self, k):
        return max(0, self.q * int(k) - self.paid)


class EightPriceWidthTracker(_ImmutableRedLineBase):
    """Immutable Red-Line 4: Codex LOCAL_PRICE.md <= 32-byte 8-price width tracker.

    Stores 8 simultaneous price bounds q in {1, 2, 4, 8, 16, 32, 64, 128} in one
    packed little-endian bytes object: 31 bytes at n=24,576 (192 layouts) and
    32 bytes at n=49,152 (384 layouts).
    """

    _IMMUTABLE_ATTRS = frozenset(
        {"n_slots", "price_menu", "p_price", "q_den", "fee_quantum", "max_fee_units", "_locked"}
    )

    def __init__(
        self,
        n_slots=24576,
        price_menu=PRICE_MENU_8,
        p_price=PAID_P_PRICE,
        q_den=PAID_Q_DEN,
        max_fee_units=461,
    ):
        self.n_slots = int(n_slots)
        self.price_menu = tuple(int(q) for q in price_menu)
        if len(self.price_menu) != 8 or self.price_menu != PRICE_MENU_8:
            raise ValueError("EightPriceWidthTracker requires exact dyadic menu 2^0..2^7")
        self.p_price = int(p_price)
        self.q_den = int(q_den)
        self.fee_quantum = 4 * self.p_price
        self.max_fee_units = int(max_fee_units)
        self.count_bits = self.n_slots.bit_length()
        self.money_bits = (self.max_fee_units * self.n_slots).bit_length()
        self.total_bits = (
            1
            + self.count_bits
            + self.money_bits
            + sum(7 + self.count_bits + j for j in range(8))
        )
        self.state_bytes = (self.total_bits + 7) // 8
        self._lock_redlines()

    def initial_state(self):
        return bytes(self.state_bytes)

    def update(self, state, opens, miss, fee, is_first_in_layout):
        if len(state) != self.state_bytes:
            raise ValueError(f"Expected {self.state_bytes}-byte state, got {len(state)}")
        miss_i = int(miss)
        if miss_i not in (0, 1):
            raise ValueError("miss must be 0 or 1")
        if fee % self.fee_quantum != 0:
            raise ValueError("fee must be an integer multiple of 4 * p_price")
        x = int.from_bytes(state, "little")
        active = bool(opens) or ((not is_first_in_layout) and bool(x & 1))
        x >>= 1
        eligible = (x & ((1 << self.count_bits) - 1)) + int(active) * miss_i
        x >>= self.count_bits
        premium = (x & ((1 << self.money_bits) - 1)) + fee // self.fee_quantum
        x >>= self.money_bits
        y = int(active) + (eligible << 1) + (premium << (1 + self.count_bits))
        offset = 1 + self.count_bits + self.money_bits
        for j, q in enumerate(self.price_menu):
            lag = x & 127
            x >>= 7
            width = self.count_bits + j
            due = x & ((1 << width) - 1)
            x >>= width
            delta = (q * miss_i - (0 if opens else lag + 1)) if active else 0
            due += max(0, delta)
            gap = min(127, max(0, -delta))
            y |= (gap + (due << 7)) << offset
            offset += width + 7
        return y.to_bytes(self.state_bytes, "little")

    def read(self, state):
        x = int.from_bytes(state, "little") >> 1
        eligible = x & ((1 << self.count_bits) - 1)
        x >>= self.count_bits
        fee = self.fee_quantum * (x & ((1 << self.money_bits) - 1))
        x >>= self.money_bits
        paid = []
        for j in range(8):
            x >>= 7
            paid.append(x & ((1 << (self.count_bits + j)) - 1))
            x >>= self.count_bits + j
        k_needed = (fee + self.q_den - 1) // self.q_den
        if k_needed > eligible:
            return fee, eligible, paid, math.inf, None, [0] * 8
        per_price = [max(0, q * k_needed - c) for q, c in zip(self.price_menu, paid)]
        best_val, neg_q = max((v, -q) for v, q in zip(per_price, self.price_menu))
        return fee, eligible, paid, best_val, -neg_q, per_price

    @staticmethod
    def exact_min_length(groups, k):
        """Offline audit DP: exact integer least total delay for >= k recoveries."""
        a = [0] + [math.inf] * k
        for block in groups:
            if len(block) <= 1:
                continue
            a = [
                min(a[j - h] + block[h] for h in range(min(j + 1, len(block))))
                for j in range(k + 1)
            ]
        return a[-1]

    @staticmethod
    def fractional_envelope(groups, k):
        """Offline audit: convex-hull fractional relaxation lower bound."""
        slopes = []
        span = 0
        for g in groups:
            hull = []
            for j, y in enumerate(g):
                while len(hull) > 1:
                    a, b = hull[-2:]
                    if (g[b] - g[a]) * (j - b) < (y - g[b]) * (b - a):
                        break
                    hull.pop()
                hull.append(j)
            for a, b in zip(hull, hull[1:]):
                slopes.extend([Fraction(g[b] - g[a], b - a)] * (b - a))
                span = max(span, g[b] - g[a])
        if k > len(slopes):
            return math.inf, None, span
        slopes.sort()
        return sum(slopes[:k], Fraction(0)), (slopes[k - 1] if k else Fraction(0)), span


class MemoryEditVsPolicyEvaluator:
    """Codex QUIET_GRID.md: strict separation between policy estimation & memory-edit savings."""

    @staticmethod
    def evaluate_one_path(records):
        """Given list of (sign in {-1,+1}, y_obs, f_base, g_split), compute:
        - policy difference estimates (frozen vs split),
        - one-path memory-edit variance-reduction savings estimate & admission decision.
        """
        pol_frozen = 0.0
        pol_split = 0.0
        edit_gains = []
        for sign, y_obs, f_base, g_split in records:
            pol_frozen += 2.0 * sign * (y_obs - f_base)
            pol_split += 2.0 * sign * (y_obs - g_split)
            edit_gains.append(4.0 * ((y_obs - f_base) ** 2 - (y_obs - g_split) ** 2))
        tot_gain = sum(edit_gains)
        drop_max_gain = tot_gain - (max(edit_gains) if edit_gains else 0.0)
        return {
            "policy_est_frozen": pol_frozen,
            "policy_est_split": pol_split,
            "memory_edit_est_savings": tot_gain,
            "memory_edit_drop_max_savings": drop_max_gain,
            "memory_edit_admitted": (tot_gain > 0.0) and (drop_max_gain > 0.0),
        }


class EarlyHandbackExposureCap(_ImmutableRedLineBase):
    """Immutable Red-Line 5: Codex FIRST_LOSS.md One-Sided Early-Handback Exposure Cap.

    Uses a private 5-bit ticket (p_ref = 7/32) on open disagreements. On reference trials,
    hands control back to the protected policy immediately after the k-th late physical
    miss (k in {1, 2, 3}, default 3) on the same continuous path; never censors protected
    trails. Closes immediately upon 1st protected flag, 2nd reference flag, or N_cap=24
    reference trials. Enforces exact non-i.i.d. false-declaration bound <= (7/32)^2 = 49/1024
    and hard constant exposure ceiling <= N_cap * k (72 at k=3).
    """

    _IMMUTABLE_ATTRS = frozenset(
        {
            "p_ref_num",
            "p_ref_den",
            "k_handback",
            "r_declare",
            "n_cap",
            "error_bound_frac",
            "exposure_cap",
            "_locked",
        }
    )

    def __init__(self, k_handback=3, p_ref_num=7, p_ref_den=32, r_declare=2, n_cap=24):
        k_i = int(k_handback)
        if k_i not in (1, 2, 3):
            raise ValueError("k_handback must be in {1, 2, 3}")
        if int(p_ref_num) <= 0 or int(p_ref_num) >= int(p_ref_den):
            raise ValueError("Require 0 < p_ref_num < p_ref_den")
        if int(r_declare) < 1 or int(n_cap) < int(r_declare):
            raise ValueError("Require 1 <= r_declare <= n_cap")
        self.p_ref_num = int(p_ref_num)
        self.p_ref_den = int(p_ref_den)
        self.k_handback = k_i
        self.r_declare = int(r_declare)
        self.n_cap = int(n_cap)
        self.error_bound_frac = Fraction(self.p_ref_num, self.p_ref_den) ** self.r_declare
        self.exposure_cap = self.n_cap * self.k_handback
        self.reset()
        self._lock_redlines()

    def reset(self):
        self.closed = False
        self.declared_save = False
        self.close_reason = "open"
        self.ref_trials = 0
        self.prot_trials = 0
        self.ref_positives = 0
        self.prot_positives = 0
        self.total_ref_late_misses = 0
        self.total_post_close_protected = 0

    def assign(self, ticket_5bit):
        """Return 'reference' or 'protected' from a private 5-bit ticket (0..31)."""
        if self.closed:
            return "protected"
        t = int(ticket_5bit)
        if not (0 <= t < self.p_ref_den):
            raise ValueError(f"Ticket {t} out of [0, {self.p_ref_den})")
        return "reference" if t < self.p_ref_num else "protected"

    def observe_layout(self, arm, late_miss_lags, flag_fn):
        """Execute one disagreement layout with one-sided early handback on reference only.

        late_miss_lags: chronological iterable of lags strictly after 1st disagreement
                        where physical misses occur under the assigned arm.
        flag_fn: upward-monotone binary detector f(observed_lags) -> bool.
        """
        lags = tuple(late_miss_lags)
        if self.closed:
            self.total_post_close_protected += 1
            return {
                "arm": "protected",
                "observed_lags": lags,
                "handed_back_early": False,
                "flag_hit": False,
                "closed": True,
                "declared_save": self.declared_save,
            }
        if arm == "reference":
            # Immediate handback to protected policy after k-th late miss!
            obs_prefix = lags[: self.k_handback]
            handed_back = len(lags) > self.k_handback
            self.ref_trials += 1
            self.total_ref_late_misses += len(obs_prefix)
            assert self.total_ref_late_misses <= self.exposure_cap
            hit = bool(flag_fn(obs_prefix))
            if hit:
                self.ref_positives += 1
            if self.ref_positives >= self.r_declare:
                self.declared_save = True
                self.closed = True
                self.close_reason = "declared_save"
            elif self.ref_trials >= self.n_cap:
                self.closed = True
                self.close_reason = "n_cap_reached"
            return {
                "arm": "reference",
                "observed_lags": obs_prefix,
                "handed_back_early": handed_back,
                "flag_hit": hit,
                "closed": self.closed,
                "declared_save": self.declared_save,
            }
        # Protected arm is NEVER censored (FIRST_LOSS.md §2 one-sided cut!)
        self.prot_trials += 1
        hit = bool(flag_fn(lags))
        if hit:
            self.prot_positives += 1
            self.closed = True
            self.declared_save = False
            self.close_reason = "protected_flag_closed"
        return {
            "arm": "protected",
            "observed_lags": lags,
            "handed_back_early": False,
            "flag_hit": hit,
            "closed": self.closed,
            "declared_save": self.declared_save,
        }


def snapshot_redlines(referee_r=None, paid_ref=None, width_tracker=None, handback_cap=None):
    """Capture immutable snapshot of all Section 2A Axiom Red-Line invariants."""
    snap = {"spec": dict(AXIOM_REDLINE_SPEC)}
    if referee_r is not None:
        snap["referee_r"] = (referee_r.refute_bits, referee_r.gamma)
    if paid_ref is not None:
        snap["paid_ref"] = (
            paid_ref.scales,
            paid_ref.h_per_layout,
            paid_ref.active_num,
            paid_ref.active_den,
            paid_ref.level,
            paid_ref.q_den,
            paid_ref.kraft_delta_sum(),
        )
    if width_tracker is not None:
        snap["width_tracker"] = (
            width_tracker.n_slots,
            width_tracker.price_menu,
            width_tracker.state_bytes,
        )
    if handback_cap is not None:
        snap["handback_cap"] = (
            handback_cap.p_ref_num,
            handback_cap.p_ref_den,
            handback_cap.k_handback,
            handback_cap.r_declare,
            handback_cap.n_cap,
            handback_cap.error_bound_frac,
            handback_cap.exposure_cap,
        )
    return snap


def assert_redlines_intact(
    before_snap, referee_r=None, paid_ref=None, width_tracker=None, handback_cap=None
):
    after = snapshot_redlines(referee_r, paid_ref, width_tracker, handback_cap)
    if before_snap != after:
        raise AssertionError(f"Axiom Red-Line mutation detected: {before_snap} != {after}")
    return True


# =============================================================================
# SECTION 2B: SAFE SELF-ADAPTIVE CALIBRATION LAYER (NEVER TOUCHES 2A REDLINES)
# =============================================================================


@dataclass
class Layer2AdaptiveConfig:
    """Cleanly isolated safe operational tunables (zero Section 2A red-line knobs)."""
    macro_candidates: tuple = (1, 2, 4, 8)
    quant_floor_l1: float = 1.25
    min_macro_snr: float = 3.0
    rollout_horizon_H: int = 8
    local_snr_threshold: float = 2.5
    local_noise_eps: float = 1.0
    mad_window: int = 32
    mad_z: float = 4.5
    mad_min_sigma: float = 20.0
    reentry_passes: int = 8
    mad_warmup: int = 8
    polar_cusum_threshold: int = 2
    momentum_pixel_tol: int = 0
    noise_ucb_delta: float = 0.005


class AutoMacroStepCalibrator:
    """Dynamically selects macro-step k in {1, 2, 4, 8} when 1-step active
    displacement falls below the pixel quantization floor (h2/F2 & cartpole wake).
    """

    def __init__(self, config=None):
        cfg = Layer2AdaptiveConfig() if config is None else config
        self.candidates = tuple(int(k) for k in cfg.macro_candidates)
        self.quant_floor_l1 = float(cfg.quant_floor_l1)
        self.min_macro_snr = float(cfg.min_macro_snr)
        self.selected_k = None
        self.controllable = False
        self.trace = []

    def calibrate(self, probe_fn):
        """Call probe_fn(k) -> dict(active_disp, noise_floor, local_snr) for each k.

        Selects the SMALLEST k clearing both quantization floor and min SNR so fast
        systems stay at k=1 while micro-displacement scenes wake cleanly at k=2/4/8.
        Returns controllable=False (selected_k=None) on uncontrollable worlds!
        """
        self.trace = []
        self.selected_k = None
        self.controllable = False
        for k in self.candidates:
            m = probe_fn(k)
            disp = float(m["active_disp"])
            nfloor = float(m.get("noise_floor", 0.0))
            snr = float(m["local_snr"])
            clears = (disp >= max(self.quant_floor_l1, 1.5 * nfloor)) and (
                snr >= self.min_macro_snr
            )
            self.trace.append(
                {
                    "k": k,
                    "active_disp": disp,
                    "noise_floor": nfloor,
                    "local_snr": snr,
                    "clears_floor": clears,
                }
            )
            if clears and self.selected_k is None:
                self.selected_k = k
                self.controllable = True
                break
        return {
            "controllable": self.controllable,
            "selected_k": self.selected_k,
            "trace": list(self.trace),
        }


class LocalSNRNormalizer:
    """Evaluates active-leaf local normalized SNR + H-step rollout action-divergence
    d_H(Y) rather than diluted 1-step full-frame MSE.
    """

    def __init__(self, config=None):
        cfg = Layer2AdaptiveConfig() if config is None else config
        self.horizon_H = int(cfg.rollout_horizon_H)
        self.snr_threshold = float(cfg.local_snr_threshold)
        self.noise_eps = float(cfg.local_noise_eps)

    @staticmethod
    def _mean_and_var(samples):
        """Duck-typed mean & mean-pixel-variance for list of scalars, lists, or ndarrays."""
        n = len(samples)
        if n == 0:
            raise ValueError("samples must be non-empty")
        first = samples[0]
        if hasattr(first, "astype"):
            acc = first.astype(float) * 0.0
            for s in samples:
                acc = acc + s
            mu = acc / float(n)
            var_acc = 0.0
            for s in samples:
                d = s - mu
                var_acc += float((d * d).mean())
            return mu, var_acc / float(n)
        if isinstance(first, (list, tuple)):
            m = len(first)
            mu = [sum(float(s[i]) for s in samples) / n for i in range(m)]
            v = sum(
                sum((float(s[i]) - mu[i]) ** 2 for i in range(m)) / m for s in samples
            ) / n
            return mu, v
        mu = sum(float(s) for s in samples) / n
        v = sum((float(s) - mu) ** 2 for s in samples) / n
        return mu, v

    @staticmethod
    def _mse(a, b):
        if hasattr(a, "astype"):
            d = a - b
            return float((d * d).mean())
        if isinstance(a, (list, tuple)):
            return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) / max(1, len(a))
        return (float(a) - float(b)) ** 2

    def score_leaf(self, pos_samples, neg_samples):
        """Compute action-conditioned H-step divergence d_H and local normalized SNR."""
        mu_p, var_p = self._mean_and_var(pos_samples)
        mu_n, var_n = self._mean_and_var(neg_samples)
        d_h = self._mse(mu_p, mu_n)
        within_var = 0.5 * (var_p + var_n)
        # Finite-sample noise floor of difference of two sample means: (var_p/np + var_n/nn)
        se_floor = (var_p / max(1, len(pos_samples))) + (var_n / max(1, len(neg_samples)))
        denom = within_var + se_floor + self.noise_eps
        local_snr = d_h / denom
        # Excess signal over sampling variance floor (decoy-safe statistic)
        excess_ratio = d_h / (se_floor + self.noise_eps)
        return {
            "d_H": d_h,
            "within_var": within_var,
            "local_snr": local_snr,
            "excess_ratio": excess_ratio,
            "active": (local_snr >= self.snr_threshold) and (excess_ratio >= 2.0),
        }


class OnlineMADPremiseGate:
    """Replaces h1/F3's brittle fixed tau_close=300 with online Median-Absolute-Deviation
    self-calibration + Codex reentry.py 8-pass reopening.
    """

    def __init__(self, config=None):
        cfg = Layer2AdaptiveConfig() if config is None else config
        self.window = int(cfg.mad_window)
        self.z_mad = float(cfg.mad_z)
        self.min_sigma = float(cfg.mad_min_sigma)
        self.reentry_passes = int(cfg.reentry_passes)
        self.warmup = int(cfg.mad_warmup)
        self.reset()

    def reset(self):
        self.buf = deque(maxlen=self.window)
        self.phys_run = 0
        self.homog_run = 0
        self.steps = 0
        self.reopen_count = 0
        self._was_open = False

    def stats(self):
        if not self.buf:
            return 0.0, self.min_sigma, self.z_mad * self.min_sigma
        vals = list(self.buf)
        med = float(statistics.median(vals))
        mad = float(statistics.median([abs(x - med) for x in vals]))
        sigma = max(self.min_sigma, 1.4826 * mad)
        tau = med + self.z_mad * sigma
        return med, sigma, tau

    def threshold(self):
        return self.stats()[2]

    def is_permitted(self):
        return (
            self.steps >= self.warmup
            and self.phys_run >= self.reentry_passes
            and self.homog_run >= self.reentry_passes
        )

    def update(self, end_l1, phys_ok=True):
        """Observe one ordinary closure L1 residual & physical return outcome."""
        r = float(end_l1)
        self.steps += 1
        med, sigma, tau = self.stats()

        if not phys_ok:
            self.phys_run = 0
            self.homog_run = 0
            accepted = False
        elif len(self.buf) < self.warmup:
            # Warmup phase: robustly populate baseline window (50% breakdown point)
            self.buf.append(r)
            self.phys_run = min(self.reentry_passes, self.phys_run + 1)
            self.homog_run = min(self.reentry_passes, self.homog_run + 1)
            accepted = True
        else:
            self.phys_run = min(self.reentry_passes, self.phys_run + 1)
            if r <= tau:
                self.homog_run = min(self.reentry_passes, self.homog_run + 1)
                self.buf.append(r)
                accepted = True
            else:
                self.homog_run = 0
                accepted = False

        now_open = self.is_permitted()
        if now_open and not self._was_open:
            self.reopen_count += 1
        self._was_open = now_open
        return {
            "accepted": accepted,
            "permitted": now_open,
            "tau": tau,
            "median": med,
            "sigma_rob": sigma,
            "phys_run": self.phys_run,
            "homog_run": self.homog_run,
        }


class PolarMomentumGuard:
    """h2's 1-bit signed projection Page-CUSUM (S_t >= 2) + 2-frame zero-momentum check."""

    def __init__(self, config=None):
        cfg = Layer2AdaptiveConfig() if config is None else config
        self.cusum_threshold = int(cfg.polar_cusum_threshold)
        self.momentum_pixel_tol = int(cfg.momentum_pixel_tol)
        self.cusum_s = 0
        self.polarity_armed = False

    def reset_polarity(self):
        self.cusum_s = 0
        self.polarity_armed = False

    def update_polarity(self, sigma_t, registered_ok=True):
        """sigma_t = sgn(u_t) * sgn(<p_ref, r_t>) in {-1, +1}."""
        if sigma_t not in (-1, 1):
            raise ValueError("sigma_t must be -1 or +1")
        if registered_ok:
            self.cusum_s = max(0, self.cusum_s - int(sigma_t))
            self.polarity_armed = self.cusum_s >= self.cusum_threshold
        return self.polarity_armed, self.cusum_s

    def check_zero_momentum(self, frame_a, frame_b):
        """2-frame / 1-tick null-hold zero-momentum check on raw pixel observations."""
        if hasattr(frame_a, "astype"):
            diff = frame_a.astype(int) - frame_b.astype(int)
            l1 = int(abs(diff).sum())
        else:
            l1 = int(sum(abs(int(a) - int(b)) for a, b in zip(frame_a, frame_b)))
        return (l1 <= self.momentum_pixel_tol), l1


class NoiseFloorUCB:
    """f3's F(0)=0 exact Clopper-Pearson binomial UCB noise-floor self-calibration."""

    def __init__(self, config=None):
        cfg = Layer2AdaptiveConfig() if config is None else config
        self.delta_cal = float(cfg.noise_ucb_delta)
        self._cache = {}

    def clopper_pearson_ucb(self, flips, total_bits, delta_cal=None):
        d_cal = self.delta_cal if delta_cal is None else float(delta_cal)
        k, n = int(flips), int(total_bits)
        if n <= 0:
            raise ValueError("total_bits must be positive")
        if k >= n:
            return 0.49
        key = (k, n, d_cal)
        if key in self._cache:
            return self._cache[key]
        lo, hi = k / n, 0.499
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            prob = 0.0
            for s in range(k + 1):
                prob += math.comb(n, s) * (mid ** s) * ((1.0 - mid) ** (n - s))
            if prob > d_cal:
                lo = mid
            else:
                hi = mid
        val = min(0.49, hi)
        self._cache[key] = val
        return val

    def calibrate_zero_input(self, zero_outputs, n_bits_per_probe):
        """Given observed integer bitmasks under F(0)=0, return exact eta_ucb."""
        flips = sum(int(y).bit_count() for y in zero_outputs)
        total = len(zero_outputs) * int(n_bits_per_probe)
        eta_ucb = self.clopper_pearson_ucb(flips, total)
        return {
            "flips": flips,
            "total_bits": total,
            "empirical_rate": flips / max(1, total),
            "eta_ucb": eta_ucb,
        }


class PowerOptimalFlagSelector:
    """Section 2B Safe Self-Adaptive Selector (Codex AVERTED.md).

    Selects upward-monotone binary temporal flags by maximizing exact finite-population
    hypergeometric power (penalizing common positives on protected starts rather than
    naively maximizing raw separation), and preserves temporal-bin and cohort context
    identifiers rather than pooling distinctions away.
    """

    def __init__(self, alpha=Fraction(1, 80)):
        self.alpha = Fraction(alpha)
        self._tail_cache = {}

    def hypergeom_tail(self, u, v, N, m):
        """Exact Fraction one-sided hypergeometric upper tail at K = u + v."""
        key = (int(u), int(v), int(N), int(m))
        cached = self._tail_cache.get(key)
        if cached is not None:
            return cached
        u_i, v_i, n_i, m_i = key
        K = u_i + v_i
        den = math.comb(n_i, m_i)
        lo = max(u_i, m_i - (n_i - K))
        hi = min(m_i, K)
        num = sum(math.comb(K, j) * math.comb(n_i - K, m_i - j) for j in range(lo, hi + 1))
        val = Fraction(num, den)
        self._tail_cache[key] = val
        return val

    def exact_fixed_power(self, separated_s, common_c, N, m, alpha=None):
        """Exact probability of positive lower bound under uniform m-of-N reference subset."""
        alp = self.alpha if alpha is None else Fraction(alpha)
        s, c, n_i, m_i = int(separated_s), int(common_c), int(N), int(m)
        n0 = n_i - s - c
        if n0 < 0 or m_i <= 0 or m_i >= n_i:
            return Fraction(0)
        den = math.comb(n_i, m_i)
        num = 0
        for j1 in range(min(s, m_i) + 1):
            w1 = math.comb(s, j1)
            for j2 in range(min(c, m_i - j1) + 1):
                r0 = m_i - j1 - j2
                if 0 <= r0 <= n0:
                    u = j1 + j2
                    v = c - j2
                    if u > 0 and self.hypergeom_tail(u, v, n_i, m_i) <= alp:
                        num += w1 * math.comb(c, j2) * math.comb(n0, r0)
        return Fraction(num, den)

    def optimal_fixed_power(self, separated_s, common_c, N, alpha=None):
        """Return (best_power_frac, best_m) optimizing reference budget m in 1..N-1."""
        alp = self.alpha if alpha is None else Fraction(alpha)
        best_p = Fraction(-1)
        best_m = 1
        for m in range(1, int(N)):
            p = self.exact_fixed_power(separated_s, common_c, N, m, alp)
            if p > best_p:
                best_p = p
                best_m = m
        return best_p, best_m

    def select_flag(self, candidates, N, alpha=None):
        """Choose candidate flag maximizing exact fixed-reference statistical power.

        Each candidate is a dict with keys: 'name', 'separated_s', 'common_c'.
        Also returns naive max-separation pick for direct comparison.
        """
        alp = self.alpha if alpha is None else Fraction(alpha)
        scored = []
        for cand in candidates:
            pwr, best_m = self.optimal_fixed_power(
                cand["separated_s"], cand["common_c"], N, alp
            )
            scored.append(
                {
                    "name": cand["name"],
                    "separated_s": int(cand["separated_s"]),
                    "common_c": int(cand["common_c"]),
                    "best_m": best_m,
                    "best_power": float(pwr),
                    "best_power_pct": round(float(pwr) * 100.0, 4),
                }
            )
        opt = max(scored, key=lambda d: (d["best_power"], -d["common_c"], d["separated_s"]))
        naive = max(scored, key=lambda d: (d["separated_s"], -d["common_c"]))
        return {"power_optimal": opt, "max_separation": naive, "all_candidates": scored}

    def min_informative_for_power(self, N, alpha=None, target_power=0.80):
        """Exact oracle power sweep (common_c=0) finding min informative starts s*."""
        alp = self.alpha if alpha is None else Fraction(alpha)
        target_f = Fraction(target_power).limit_denominator(10**6)
        sweep = []
        s_star = None
        for s in range(1, int(N) + 1):
            pwr, best_m = self.optimal_fixed_power(s, 0, N, alp)
            sweep.append(
                {
                    "informative_starts_s": s,
                    "oracle_best_m": best_m,
                    "oracle_power_pct": round(float(pwr) * 100.0, 4),
                    "meets_target": pwr >= target_f,
                }
            )
            if s_star is None and pwr >= target_f:
                s_star = s
        return {"min_informative_s_star": s_star, "sweep": sweep}

    @staticmethod
    def bin_lags(lags, bin_width, horizon=128):
        """Compress late-miss lag set into temporal bin counts of given width."""
        bw = int(bin_width)
        nb = (int(horizon) + bw - 1) // bw
        hist = [0] * nb
        for lag in lags:
            idx = int(lag) // bw
            if 0 <= idx < nb:
                hist[idx] += 1
        return tuple(hist)

    @staticmethod
    def min_forced_saves_bipartite(ref_hists, prot_hists):
        """Exact pairing-blind minimum saves via max bipartite matching along x_i <= y_j."""
        n_r = len(ref_hists)
        n_p = len(prot_hists)
        adj = []
        for x in ref_hists:
            adj.append(
                [j for j, y in enumerate(prot_hists) if all(a <= b for a, b in zip(x, y))]
            )
        match_p = [-1] * n_p

        def _dfs(u, seen):
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_p[v] == -1 or _dfs(match_p[v], seen):
                        match_p[v] = u
                        return True
            return False

        matched = 0
        for u in range(n_r):
            if _dfs(u, [False] * n_p):
                matched += 1
        return n_r - matched

    def evaluate_context_preservation(self, cohorts_dict, bin_width=1, horizon=128):
        """Compare stratified (context-preserving) vs pooled pairing-blind forced saves."""
        strat_by_cohort = {}
        all_ref = []
        all_prot = []
        for cname, (ref_list, prot_list) in cohorts_dict.items():
            rh = [self.bin_lags(x, bin_width, horizon) for x in ref_list]
            ph = [self.bin_lags(y, bin_width, horizon) for y in prot_list]
            strat_by_cohort[cname] = self.min_forced_saves_bipartite(rh, ph)
            all_ref.extend(rh)
            all_prot.extend(ph)
        strat_sum = sum(strat_by_cohort.values())
        pooled = self.min_forced_saves_bipartite(all_ref, all_prot)
        return {
            "bin_width": int(bin_width),
            "by_cohort": strat_by_cohort,
            "stratified_forced_saves": strat_sum,
            "pooled_forced_saves": pooled,
            "context_loss_from_pooling": strat_sum - pooled,
        }
