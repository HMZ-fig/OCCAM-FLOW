"""Wave 38 Track E1: Scrambled-Camera Emergent Topology & Two-Speed Irreversibility
on Real Continuous pymunk 7.2.0 Push-T.

Zero ground truth is ever leaked to any learner: no 2D pixel coordinates,
no permutation inverse, no object poses, no decoy labels — ONLY raw flat 1D
scrambled byte vectors, own motor commands, and delayed binary outcome h_t.
Every disconnected decoy enforces STATIC + sensor=True + reindex_shapes_for_body
directly inside the pusher sweep and asserts exact max_disconnected_disp == 0.0
on every physics substep.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

_extra_deps = os.environ.get("OCCAM_EXTRA_SYS_PATH", "")
if _extra_deps:
    for _sub in reversed(_extra_deps.split(os.pathsep)):
        if _sub and _sub not in sys.path:
            sys.path.insert(0, _sub)
import pymunk

import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# ============================================================================
# 1. Exact Constants (Push-T Swept Physics, RIPr & Flat B_core Bit Pool)
# ============================================================================
X_CMD = 580
Y_CMD = 710
D_CMD = (2 * X_CMD + 2) // 3  # 387
R_CMD = X_CMD - D_CMD         # 193
CMD_UNIT = 1024.0
ALPHA_LAG = 0.25

P_NUM, P_DEN = 128, 659294    # exact rational service-probe effort price (~0.30 pass/inward-probe)
P_PRICE = P_NUM / P_DEN
C_CAL_PROBE = 0.05            # exact open-loop micro-calibration tap price (pass-units/probe)
BINS = 128
COMMON_PREFIX = 4
PHASE_REQS = 48               # 3 phases * 48 = 144 requests per regime
N_PHASES = 3
SEED_START = 3800
N_SEEDS_DEFAULT = 20

P_RENEW = 0.12
P_ANCHOR_SHIFT = 0.05

WORLD_SIZE = 200.0
HOME_XY = (100.0, 100.0)
SCALE_WORLD = 26.0
IMG_SIZE = 32
N_REAL_BYTES = IMG_SIZE * IMG_SIZE * 3  # 3072
N_TV_DECOYS = 192
N_SM_DECOYS = 192
PUSHER_RADIUS = 6.5
HALO_SIGMA = 22.0

# Morphogenesis & RIPr parameters
T_EST = 20                    # warm-up symmetric do-react probes
T_CERT = 128                  # fresh out-of-sample RIPr cert probes
T_SPLIT = 18                  # fresh out-of-sample split-level RIPr probes
T_RECALL = 10                 # dormant atlas recall probes (vs 166 full -> -94%!)
PROBE_AMP_CERT = 22.0         # world units (well inside r_wall=55.5)
RIPR_GAMMA = 0.94
RIPR_ALPHA_BITS = 6.0         # family-wise error alpha = 2^-6 = 1/64
UNIT = 1 << 64
SCALE = 1 << 20
LN2 = math.log(2.0)

# Exact Flat Bit Pool B_core Accounting
C_ACTIVE_BITS = 48            # active W^(1)->W^(3) topology + online state
C_DORMANT_BITS = 8            # frozen low-bit structural atlas handle
C_DECOY_BLOAT_BITS = 16       # extra wasted split bits under premature F1
B_CORE_STD = 64               # fits 1 active (48) + 2 dormant (16) = 64
B_CORE_TIGHT = 56             # exact tight cap: 1 active (48) + 1 dormant (8)

CT_PUSHER = 1
CT_BUMPER = 2
CT_TBLOCK = 3
CT_DECOY = 4

DISCONNECTED_STATS = {
    "substep_checks": 0,
    "max_disp": 0.0,
    "pusher_decoy_overlaps": 0,
}


# ============================================================================
# 2. Exact Zero-GT Byte-Order Primitives, OnlineAccount & Paired Sign Test
# ============================================================================
def byte_order_imbalance(diff_arr):
    """Exact O(N) integer B_pi(d) = sum_{i<j}(v_i u_j - u_i v_j) via cumsum."""
    y = diff_arr[diff_arr != 0].astype(np.int64)
    if y.size == 0:
        return 0
    pos = np.maximum(y, 0)
    neg = np.maximum(-y, 0)
    return int(np.cumsum(neg) @ pos - np.cumsum(pos) @ neg)


def read_16bit_from_2d(diff_2d):
    """Native + transposed byte-order imbalance normalized to [-127, 127]^2."""
    a = byte_order_imbalance(diff_2d)
    b = byte_order_imbalance(diff_2d.swapaxes(0, 1))
    scale = max(1, abs(a), abs(b))

    def _norm(k):
        return (1 if k >= 0 else -1) * ((254 * abs(k) + scale) // (2 * scale))

    return _norm(a), _norm(b)


def cosine_residual_bin(prev_code, curr_code):
    """Exact integer bin floor(128*(1 - <p,r>^2/(||p||^2||r||^2))) and sign."""
    u, v = prev_code
    x, y = curr_code
    dot = u * x + v * y
    area = (x * x + y * y) * (u * u + v * v)
    if area == 0:
        return BINS, 0
    level = (BINS * (area - dot * dot)) // area
    return int(level), int(dot > 0)


def pixel_l1_dist(vec_a, vec_b):
    """Purely public flat byte L1 distance (zero coordinates)."""
    return int(np.abs(vec_a.astype(np.int16) - vec_b.astype(np.int16)).sum())


def short_probe_price_units(h):
    """Exact integer probe price in 1/P_DEN pass units."""
    return P_NUM * (2 * X_CMD + 2 * R_CMD * int(h))


class OnlineAccount:
    """RENEWAL.md 130-bin online threshold account S_t(k) from delayed h_t."""

    def __init__(self):
        self.gain = np.zeros(BINS + 2, dtype=np.int64)
        self.samples = 0

    def cut(self):
        return BINS + 1 - int(np.argmax(self.gain[::-1]))

    def learn(self, bin_j, wrong, h):
        delta = P_DEN * int(wrong) - short_probe_price_units(h)
        self.gain[: bin_j + 1] += delta
        self.samples += 1


def exact_paired_sign_test(vals_a, vals_b):
    """Exact one-sided (A > B) & two-sided binomial sign test omitting ties."""
    wins = sum(1 for a, b in zip(vals_a, vals_b) if a > b + 1e-12)
    losses = sum(1 for a, b in zip(vals_a, vals_b) if a < b - 1e-12)
    ties = len(vals_a) - wins - losses
    n = wins + losses
    if n == 0:
        return {
            "wins": 0, "losses": 0, "ties": ties, "n_non_tied": 0,
            "p_one_sided": 1.0, "p_two_sided": 1.0,
        }
    p_one = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)
    m = min(wins, losses)
    p_two = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, m + 1)) / (2 ** n))
    return {
        "wins": wins, "losses": losses, "ties": ties, "n_non_tied": n,
        "p_one_sided": p_one, "p_two_sided": p_two,
    }


def _rank_corr(a, b):
    """Exact Spearman rank correlation (pure numpy, zero scipy dependency)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra @ rb) / denom) if denom > 0 else 0.0


# ============================================================================
# 3. Exact Waterfill-Newton Convex-Hull RIPr & Shiryaev-Roberts R Guard
# ============================================================================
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


def _kl_bits(W, A, lam):
    tot = 0.0
    for m, lm in enumerate(lam):
        for w, a in zip(W[m], A[m]):
            if w > 0.0:
                if a <= 0.0:
                    return math.inf
                tot += lm * w * math.log2(w / a)
    return max(0.0, tot)


def _eval_dual(q, f, lam, e_mat):
    eb, val = [min(r) for r in e_mat], 0.0
    for m, lm in enumerate(lam):
        s = 0.0
        for y, qmy in enumerate(q[m]):
            if qmy > 0.0:
                if e_mat[m][y] <= 0.0:
                    return -math.inf, eb
                s += qmy * math.log2(e_mat[m][y])
        if f[m] > 1e-15:
            if eb[m] <= 0.0:
                return -math.inf, eb
            s += f[m] * math.log2(eb[m])
        val += lm * s
    return val, eb


@dataclass
class RIPrResult:
    b_bits: float
    dual_bits: float
    e_mat: list
    e_bot: list
    gap_bits: float
    max_rival_exp: float


def solve_ripr(q, lam, rivals=(), include_indep=True, tol=1e-10, max_iter=300):
    """Exact convex-hull RIPr B_lambda(q; conv(A)) and common e*(m, y)."""
    M, Y = len(q), len(q[0])
    f = [max(0.0, 1.0 - sum(row)) for row in q]
    ext = (
        [[[1.0 if y == y0 else 0.0 for y in range(Y)] for _ in range(M)] for y0 in range(Y)]
        if include_indep else []
    ) + list(rivals)
    K = len(ext)
    th = [1.0 / K] * K

    def _eval(t):
        A = [[sum(t[k] * ext[k][m][y] for k in range(K)) for y in range(Y)] for m in range(M)]
        W, cs = zip(*[_waterfill(q[m], A[m]) for m in range(M)])
        pr = _kl_bits(W, A, lam)
        er = [[(W[m][y] / A[m][y]) if A[m][y] > 0.0 else (cs[m] if f[m] > 1e-15 else 0.0)
               for y in range(Y)] for m in range(M)]
        g = [sum(lam[m] * ext[k][m][y] * er[m][y] for m in range(M) for y in range(Y))
             for k in range(K)]
        return pr, er, g

    pr, er, g = _eval(th)
    best_d, best_e, best_eb = 0.0, [[1.0] * Y for _ in range(M)], [1.0] * M
    for _ in range(max_iter):
        z = max(1.0, max(g))
        en = [[v / z for v in row] for row in er]
        d_val, eb = _eval_dual(q, f, lam, en)
        if d_val > best_d:
            best_d, best_e, best_eb = d_val, en, eb
        if pr <= 1e-12 or (pr - best_d) <= tol:
            break
        t2 = [th[k] * max(0.0, g[k]) for k in range(K)]
        s = sum(t2)
        th = [x / s for x in t2] if s > 0.0 else list(th)
        pr, er, g = _eval(th)
    if pr <= 1e-11 or best_d <= 0.0:
        return RIPrResult(0.0, 0.0, [[1.0] * Y for _ in range(M)], [1.0] * M, 0.0, 1.0)
    zc = max(sum(lam[m] * ext[k][m][y] * best_e[m][y]
                 for m in range(M) for y in range(Y)) for k in range(K))
    if zc > 1.0:
        best_e = [[v / (zc * (1.0 + 1e-13)) for v in row] for row in best_e]
        best_d, best_eb = _eval_dual(q, f, lam, best_e)
        zc = max(sum(lam[m] * ext[k][m][y] * best_e[m][y]
                     for m in range(M) for y in range(Y)) for k in range(K))
    return RIPrResult(pr, max(0.0, best_d), best_e, best_eb, max(0.0, pr - best_d), zc)


def build_ripr_gates():
    """Solve & audit exact Convex-Hull RIPr e-variables for discovery & recall."""
    lam = [0.5, 0.5]
    # Disclosed mirror rivals R_0.85, R_0.15: exact 0.70 switching mirror = (11/14)*0.85 + (3/14)*0.15
    r_hi = [[0.85, 0.15], [0.15, 0.85]]
    r_lo = [[0.15, 0.85], [0.85, 0.15]]
    q_phys = [[0.99, 0.01], [0.01, 0.99]]
    q_sm = [[0.70, 0.30], [0.30, 0.70]]   # exact in-hull switching mirror (B_lambda = 0)
    q_tv = [[0.50, 0.50], [0.50, 0.50]]   # independent Noisy-TV (B_lambda = 0)

    res_phys = solve_ripr(q_phys, lam, rivals=[r_hi, r_lo], include_indep=True)
    res_sm = solve_ripr(q_sm, lam, rivals=[r_hi, r_lo], include_indep=True)
    res_tv = solve_ripr(q_tv, lam, rivals=[r_hi, r_lo], include_indep=True)
    res_rec = solve_ripr(q_phys, lam, rivals=(), include_indep=True)

    assert res_sm.b_bits == 0.0, f"Switching mirror must have B_lambda=0, got {res_sm.b_bits}"
    assert res_tv.b_bits == 0.0, f"Noisy-TV must have B_lambda=0, got {res_tv.b_bits}"
    assert res_phys.b_bits > 0.15 and res_phys.gap_bits < 1e-8
    assert res_phys.max_rival_exp <= 1.0 + 1e-12

    def _quantize(res, gamma):
        e_match_f = (1.0 - gamma) + gamma * res.e_mat[0][0]
        e_mis_f = (1.0 - gamma) + gamma * res.e_mat[0][1]
        e_bot_f = (1.0 - gamma) + gamma * min(res.e_bot)
        em = max(1, math.floor(e_match_f * SCALE))
        emi = max(1, math.floor(e_mis_f * SCALE))
        eb = max(1, math.floor(e_bot_f * SCALE))
        assert (0.5 * em + 0.5 * emi) <= SCALE
        assert (0.85 * em + 0.15 * emi) <= SCALE or (res is res_rec)
        return {
            "e_match_int": em,
            "e_mis_int": emi,
            "e_bot_int": eb,
            "log2_match": math.log2(em / SCALE),
            "log2_mis": math.log2(emi / SCALE),
            "log2_bot": math.log2(eb / SCALE),
            "b_bits": res.b_bits,
            "gap_bits": res.gap_bits,
        }

    return {
        "discovery": _quantize(res_phys, RIPR_GAMMA),
        "recall": _quantize(res_rec, 0.78),
        "audit": {
            "B_lambda_phys_Q99_bits": res_phys.b_bits,
            "B_lambda_switching_mirror_070_bits": res_sm.b_bits,
            "B_lambda_noisy_tv_050_bits": res_tv.b_bits,
            "duality_gap_bits": res_phys.gap_bits,
            "max_rival_expectation": res_phys.max_rival_exp,
            "B_lambda_recall_vs_indep_bits": res_rec.b_bits,
        },
    }


RIPR_GATES = build_ripr_gates()


class SwapRefutationGuard:
    """Exact-integer Shiryaev-Roberts anytime-valid R refutation guard.

    Monitors cross-scale surprise E_t = 1[(anchor != home_anchor) or bin >= 20 or wrong]
    (cross-scale indicator a_t != a_{t-1} is own motor hold duration: zero GT).
    Under stationary valid atlas H_0: P(E_t = 1 | cross-scale) ~ 0.17 <= p0 = 0.22.
    Under hidden camera swap H_1 (clean OR decoy): P(E_t = 1) in [0.85, 1.00].
    """

    def __init__(self, t_max=160, alpha_inv=64, p0=0.22, p1=0.72):
        self.t_max = int(t_max)
        self.thresh = int(t_max) * int(alpha_inv) * UNIT
        self.r1 = math.floor((p1 / p0) * SCALE)
        self.r0 = math.floor(((1.0 - p1) / (1.0 - p0)) * SCALE)
        assert p0 * self.r1 + (1.0 - p0) * self.r0 <= SCALE
        self.reset()

    def reset(self):
        self.R = 0
        self.steps = 0

    def update(self, surprise_bit):
        self.steps += 1
        mult = self.r1 if surprise_bit else self.r0
        self.R = ((self.R + UNIT) * mult) // SCALE
        return self.R >= self.thresh


# ============================================================================
# 4. Continuous pymunk 7.2.0 Push-T Arena & Scrambled Camera Wrapper
# ============================================================================
_GRID_Y, _GRID_X = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
_WORLD_X = (_GRID_X + 0.5) * (WORLD_SIZE / IMG_SIZE)
_WORLD_Y = (_GRID_Y + 0.5) * (WORLD_SIZE / IMG_SIZE)
_TRUE_X_BYTES = np.repeat(_WORLD_X.ravel(), 3).astype(np.float64)
_TRUE_Y_BYTES = np.repeat(_WORLD_Y.ravel(), 3).astype(np.float64)


_T_HALO_RGB = np.array([44.0, 34.0, 22.0], dtype=np.float32)
_P_HALO_RGB = np.array([42.0, 32.0, 20.0], dtype=np.float32)


def _poly_mask(wx, wy, cx, cy, ang, verts):
    ca, sa = math.cos(ang), math.sin(ang)
    dx, dy = wx - cx, wy - cy
    lx = ca * dx + sa * dy
    ly = -sa * dx + ca * dy
    mask = np.ones(wx.shape, dtype=bool)
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        mask &= ((x2 - x1) * (ly - y1) - (y2 - y1) * (lx - x1)) >= 0.0
    return mask


class PushTEnv:
    """Continuous pymunk 7.2.0 Push-T rig with static near-path bumpers,
    dynamic 2-poly T-block, and STATIC+sensor=True disconnected decoy placed
    squarely inside the pusher sweep (r=16 wu from HOME).
    """

    T_BAR = ((-11.0, -3.0), (11.0, -3.0), (11.0, 3.0), (-11.0, 3.0))
    T_STEM = ((-3.5, 3.0), (3.5, 3.0), (3.5, 11.0), (-3.5, 11.0))

    def __init__(self, seed):
        self.seed = int(seed)
        rng = np.random.default_rng(170000 + self.seed)
        self.bay_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        self.r_wall = float(rng.uniform(55.5, 56.5))
        # Place disconnected decoy at r=16 wu (directly inside pusher sweep!)
        self.decoy_angle = self.bay_angle + math.pi * 0.55
        self.decoy_pos = (
            HOME_XY[0] + 16.0 * math.cos(self.decoy_angle),
            HOME_XY[1] + 16.0 * math.sin(self.decoy_angle),
        )
        self.t_dock_pos = (
            HOME_XY[0] + 55.5 * math.cos(self.bay_angle),
            HOME_XY[1] + 55.5 * math.sin(self.bay_angle),
        )
        self.t_dock_ang = self.bay_angle - math.pi * 0.5

        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 1.0

        self.pusher = pymunk.Body(10.0, float("inf"))
        self.pusher.position = HOME_XY
        self.pusher_shape = pymunk.Circle(self.pusher, PUSHER_RADIUS)
        self.pusher_shape.friction = 0.4
        self.pusher_shape.elasticity = 0.1
        self.pusher_shape.collision_type = CT_PUSHER
        self.space.add(self.pusher, self.pusher_shape)

        m_t = 2.5
        i_t = (
            pymunk.moment_for_poly(m_t * 0.6, list(self.T_BAR))
            + pymunk.moment_for_poly(m_t * 0.4, list(self.T_STEM))
        )
        self.tblock = pymunk.Body(m_t, i_t)
        self.tblock.position = self.t_dock_pos
        self.tblock.angle = self.t_dock_ang
        tb1 = pymunk.Poly(self.tblock, list(self.T_BAR))
        tb2 = pymunk.Poly(self.tblock, list(self.T_STEM))
        for s in (tb1, tb2):
            s.friction = 0.6
            s.elasticity = 0.15
            s.collision_type = CT_TBLOCK
        self.space.add(self.tblock, tb1, tb2)

        self.bumper_segs = []
        n_sides = 12
        for i in range(n_sides):
            if i == 0 or i == n_sides - 1:
                continue
            a0 = self.bay_angle + i * (2.0 * math.pi / n_sides)
            a1 = self.bay_angle + (i + 1) * (2.0 * math.pi / n_sides)
            p0 = (HOME_XY[0] + self.r_wall * math.cos(a0), HOME_XY[1] + self.r_wall * math.sin(a0))
            p1 = (HOME_XY[0] + self.r_wall * math.cos(a1), HOME_XY[1] + self.r_wall * math.sin(a1))
            seg = pymunk.Segment(self.space.static_body, p0, p1, 3.0)
            seg.friction = 0.6
            seg.elasticity = 0.1
            seg.collision_type = CT_BUMPER
            self.space.add(seg)
            self.bumper_segs.append((p0, p1))
        ba0, ba1 = self.bay_angle - math.pi / 6.0, self.bay_angle + math.pi / 6.0
        bp0 = (HOME_XY[0] + 82.0 * math.cos(ba0), HOME_XY[1] + 82.0 * math.sin(ba0))
        bp1 = (HOME_XY[0] + 82.0 * math.cos(ba1), HOME_XY[1] + 82.0 * math.sin(ba1))
        bseg = pymunk.Segment(self.space.static_body, bp0, bp1, 3.0)
        bseg.collision_type = CT_BUMPER
        self.space.add(bseg)
        self.bumper_segs.append((bp0, bp1))

        # Mandatory disconnected decoy: STATIC + sensor=True + reindex_shapes_for_body
        self.decoy = pymunk.Body(body_type=pymunk.Body.STATIC)
        self.decoy.position = self.decoy_pos
        self.decoy.angle = 0.0
        self.decoy_shape = pymunk.Circle(self.decoy, 6.0)
        self.decoy_shape.sensor = True
        self.decoy_shape.collision_type = CT_DECOY
        self.space.add(self.decoy, self.decoy_shape)
        self.space.reindex_shapes_for_body(self.decoy)
        self._decoy_init = (self.decoy_pos[0], self.decoy_pos[1], 0.0)

        self._req_bumper_hits = 0
        self._req_tblock_hits = 0

        def _on_bumper(arb, sp, data):
            self._req_bumper_hits += 1

        def _on_tblock(arb, sp, data):
            self._req_tblock_hits += 1

        def _on_decoy(arb, sp, data):
            DISCONNECTED_STATS["pusher_decoy_overlaps"] += 1

        self.space.on_collision(CT_PUSHER, CT_BUMPER, begin=_on_bumper)
        self.space.on_collision(CT_PUSHER, CT_TBLOCK, begin=_on_tblock)
        self.space.on_collision(CT_PUSHER, CT_DECOY, begin=_on_decoy)

        self.prev_u = 0.0
        self.axis = np.array([1.0, 0.0], dtype=np.float64)
        self._bg = self._render_static_bg()
        self._t_cache_key = None
        self._t_cache_mask = None

    def _render_static_bg(self):
        img = np.full((IMG_SIZE, IMG_SIZE, 3), 232.0, dtype=np.float32)
        for (x0, y0), (x1, y1) in self.bumper_segs:
            vx, vy = x1 - x0, y1 - y0
            l2 = max(1e-6, vx * vx + vy * vy)
            t = np.clip(((_WORLD_X - x0) * vx + (_WORLD_Y - y0) * vy) / l2, 0.0, 1.0)
            px, py = x0 + t * vx, y0 + t * vy
            d2 = (_WORLD_X - px) ** 2 + (_WORLD_Y - py) ** 2
            img[d2 <= 3.5 ** 2] = (112.0, 116.0, 124.0)
        dd2 = (_WORLD_X - self.decoy_pos[0]) ** 2 + (_WORLD_Y - self.decoy_pos[1]) ** 2
        img[dd2 <= 6.0 ** 2] = (182.0, 178.0, 204.0)
        return img

    def render(self):
        img = self._bg.copy()
        tx, ty = float(self.tblock.position.x), float(self.tblock.position.y)
        ta = float(self.tblock.angle)
        tkey = (round(tx, 3), round(ty, 3), round(ta, 4))
        if tkey != self._t_cache_key:
            m1 = _poly_mask(_WORLD_X, _WORLD_Y, tx, ty, ta, self.T_BAR)
            m2 = _poly_mask(_WORLD_X, _WORLD_Y, tx, ty, ta, self.T_STEM)
            td2 = (_WORLD_X - tx) ** 2 + (_WORLD_Y - ty) ** 2
            self._t_cache_mask = (m1 | m2, np.exp(-td2 / (2.0 * HALO_SIGMA ** 2)).astype(np.float32))
            self._t_cache_key = tkey
        t_mask, t_halo = self._t_cache_mask
        img -= t_halo[:, :, None] * _T_HALO_RGB
        img[t_mask] = (92.0, 168.0, 152.0)

        px, py = float(self.pusher.position.x), float(self.pusher.position.y)
        pd2 = (_WORLD_X - px) ** 2 + (_WORLD_Y - py) ** 2
        p_halo = np.exp(-pd2 / (2.0 * HALO_SIGMA ** 2)).astype(np.float32)
        img -= p_halo[:, :, None] * _P_HALO_RGB
        img[pd2 <= PUSHER_RADIUS ** 2] = (52.0, 96.0, 212.0)
        return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

    def _assert_disconnected(self):
        dx = float(self.decoy.position.x) - self._decoy_init[0]
        dy = float(self.decoy.position.y) - self._decoy_init[1]
        da = float(self.decoy.angle) - self._decoy_init[2]
        disp = math.sqrt(dx * dx + dy * dy + da * da)
        DISCONNECTED_STATS["substep_checks"] += 1
        if disp > DISCONNECTED_STATS["max_disp"]:
            DISCONNECTED_STATS["max_disp"] = disp
        assert disp == 0.0, f"Disconnected STATIC+sensor decoy moved by {disp}"

    def step_command(self, u_cmd, repeats=1, n_sub=4, tblock_drift=(0.0, 0.0)):
        dt = 0.10 / n_sub
        total_dt = 0.10
        for _ in range(int(repeats)):
            u_f = float(u_cmd)
            dz_units = (1.0 - ALPHA_LAG) * u_f + ALPHA_LAG * self.prev_u
            self.prev_u = u_f
            dist_w = (dz_units / CMD_UNIT) * SCALE_WORLD
            vx = (dist_w * float(self.axis[0])) / total_dt
            vy = (dist_w * float(self.axis[1])) / total_dt
            for _ in range(n_sub):
                self.pusher.velocity = (vx, vy)
                if tblock_drift[0] != 0.0 or tblock_drift[1] != 0.0:
                    self.tblock.velocity = tblock_drift
                self.space.step(dt)
                self._assert_disconnected()
                if tblock_drift[0] == 0.0 and tblock_drift[1] == 0.0:
                    self.tblock.velocity = (
                        self.tblock.velocity.x * 0.65,
                        self.tblock.velocity.y * 0.65,
                    )
                    self.tblock.angular_velocity *= 0.65
            self.pusher.velocity = (0.0, 0.0)
            if tblock_drift[0] != 0.0 or tblock_drift[1] != 0.0:
                self.tblock.velocity = (0.0, 0.0)

    def step_world_vec(self, dx, dy, n_sub=4):
        """Continuous pymunk displacement for zero-sum do-react micro-probes."""
        dt = 0.10 / n_sub
        vx, vy = float(dx) / 0.10, float(dy) / 0.10
        for _ in range(n_sub):
            self.pusher.velocity = (vx, vy)
            self.space.step(dt)
            self._assert_disconnected()
        self.pusher.velocity = (0.0, 0.0)

    def inter_request_settle(self):
        dx = HOME_XY[0] - float(self.pusher.position.x)
        dy = HOME_XY[1] - float(self.pusher.position.y)
        err = math.hypot(dx, dy)
        if err > 1e-6:
            step = min(err, 14.0)
            n_sub = 4
            dt = 0.10 / n_sub
            vx = (dx / err) * step / 0.10
            vy = (dy / err) * step / 0.10
            for _ in range(n_sub):
                self.pusher.velocity = (vx, vy)
                self.space.step(dt)
                self._assert_disconnected()
            self.pusher.velocity = (0.0, 0.0)
            if math.hypot(HOME_XY[0] - float(self.pusher.position.x),
                          HOME_XY[1] - float(self.pusher.position.y)) < 1e-3:
                self.pusher.position = HOME_XY
        self.tblock.position = self.t_dock_pos
        self.tblock.angle = self.t_dock_ang
        self.tblock.velocity = (0.0, 0.0)
        self.tblock.angular_velocity = 0.0
        self.prev_u = 0.0


class ScrambledCamera:
    """Secret bijection pi* + optional Noisy-TV & Switching-Mirror decoys.

    ZERO ground truth is ever passed to learners: learners ONLY see flat 1D
    uint8 scrambled vectors of length N via observe(raw_img, u_vec).
    """

    def __init__(self, seed, cam_id, with_decoys=False):
        self.seed = int(seed)
        self.cam_id = int(cam_id)
        self.with_decoys = bool(with_decoys)
        self.n_real = N_REAL_BYTES
        self.n_tv = N_TV_DECOYS if self.with_decoys else 0
        self.n_sm = N_SM_DECOYS if self.with_decoys else 0
        self.n_total = self.n_real + self.n_tv + self.n_sm

        perm_rng = np.random.default_rng(7100000 + self.seed * 31 + self.cam_id * 997)
        self._perm = perm_rng.permutation(self.n_total)
        self._inv_perm = np.argsort(self._perm)
        self._dec_rng = np.random.default_rng(7200000 + self.seed * 37 + self.cam_id * 1009)

        # Unknown continuous motor-basis orientation (SO(2) rotation, never shown to learner)
        mot_rng = np.random.default_rng(7300000 + self.seed * 41)
        mot_ang = float(mot_rng.uniform(0.0, 2.0 * math.pi))
        self._M_mot = np.array(
            [[math.cos(mot_ang), -math.sin(mot_ang)],
             [math.sin(mot_ang),  math.cos(mot_ang)]],
            dtype=np.float64,
        )

    def motor_to_world(self, u_vec):
        return self._M_mot @ np.asarray(u_vec, dtype=np.float64)

    def observe(self, raw_img, u_vec=None):
        """Return flat 1D scrambled uint8 vector (zero coordinates / labels)."""
        if not self.with_decoys:
            return raw_img.ravel()[self._perm].copy()
        flat = np.empty(self.n_total, dtype=np.uint8)
        flat[: self.n_real] = raw_img.ravel()
        # Noisy-TV decoy bytes: pure i.i.d. uniform noise
        flat[self.n_real : self.n_real + self.n_tv] = self._dec_rng.integers(
            0, 256, size=self.n_tv, dtype=np.uint8
        )
        # Common-mode Switching-Mirror decoy patch: exact (11/14)*0.85 + (3/14)*0.15 = 0.70
        if u_vec is None or float(np.linalg.norm(u_vec)) < 1e-12:
            sm_vals = np.full(self.n_sm, 128, dtype=np.uint8)
        else:
            half = self.n_sm // 2
            sm_vals = np.empty(self.n_sm, dtype=np.uint8)
            for grp, u_comp, sl in ((0, float(u_vec[0]), slice(0, half)),
                                    (1, float(u_vec[1]), slice(half, self.n_sm))):
                sgn = 1 if u_comp >= 0.0 else -1
                # Common-mode hidden switch: (11/14) -> R_0.85, (3/14) -> R_0.15 => exact 0.70 marginal
                p_m = 0.85 if self._dec_rng.random() < (11.0 / 14.0) else 0.15
                hit = 1 if self._dec_rng.random() < p_m else -1
                jitter = self._dec_rng.integers(-6, 7, size=(half,), dtype=np.int16)
                sm_vals[sl] = np.clip(128 + 62 * sgn * hit + jitter, 0, 255).astype(np.uint8)
        flat[self.n_real + self.n_tv :] = sm_vals
        return flat[self._perm]

    def audit_channel_masks(self):
        """POST-HOC AUDIT ONLY (never passed to any learner)."""
        real_scr = self._inv_perm[: self.n_real]
        tv_scr = self._inv_perm[self.n_real : self.n_real + self.n_tv]
        sm_scr = self._inv_perm[self.n_real + self.n_tv :]
        return real_scr, tv_scr, sm_scr


def execute_swept_probe(env, cam, s_sign, b_dur, cue_scr, u_cue_vec, mask_idx=None):
    """Execute SWEPT.md Inward Short probe using ONLY scrambled L1 sensor."""
    seq = (-s_sign * D_CMD, 0, R_CMD, -R_CMD - s_sign * (X_CMD - D_CMD), s_sign * X_CMD)
    assert sum(seq) == 0
    before_d = after_d = -1
    revisit_eq = 0
    cue_view = cue_scr if mask_idx is None else cue_scr[mask_idx]
    for idx, u_val in enumerate(seq):
        env.step_command(u_val, repeats=b_dur)
        if idx == 1:
            obs = cam.observe(env.render(), u_cue_vec)
            before_d = pixel_l1_dist(obs if mask_idx is None else obs[mask_idx], cue_view)
        elif idx == 2:
            obs = cam.observe(env.render(), u_cue_vec)
            after_d = pixel_l1_dist(obs if mask_idx is None else obs[mask_idx], cue_view)
        elif idx == len(seq) - 1:
            obs = cam.observe(env.render(), u_cue_vec)
            revisit_eq = int(np.array_equal(obs if mask_idx is None else obs[mask_idx], cue_view))
    return seq, before_d, after_d, revisit_eq


# ============================================================================
# 5. Action-Induced Morphogenesis from Scalar Root W^(0) -> W^(1)->W^(2)->W^(3)
# ============================================================================
class EmergentAtlas:
    """Learned spatial topology over scrambled flat 1D byte addresses."""

    def __init__(self, n_total, c_idx, theta_hat, z_hat, v_axes, levels,
                 split_ripr_bits, certified_count, n_probes_used, effort_used,
                 ripr_gated=True, decoy_bloat_bits=0, home_anchor=None, audit_cam_id=None):
        self.n_total = int(n_total)
        self.c_idx = np.asarray(c_idx, dtype=np.int64)
        self.theta_hat = np.asarray(theta_hat, dtype=np.float64)
        self.z_hat = np.asarray(z_hat, dtype=np.float64)
        self.v_axes = np.asarray(v_axes, dtype=np.float64)  # (2, 2)
        self.levels = levels  # dict depth -> (G, q0, q1, cnt)
        self.split_ripr_bits = dict(split_ripr_bits)
        self.certified_count = int(certified_count)
        self.n_probes_used = int(n_probes_used)
        self.effort_used = int(effort_used)
        self.ripr_gated = bool(ripr_gated)
        self.decoy_bloat_bits = int(decoy_bloat_bits)
        self.home_anchor = None if home_anchor is None else np.asarray(home_anchor, dtype=np.uint8)
        self._audit_cam_id = audit_cam_id  # post-hoc audit tag only, NEVER read by learners

    def read_code(self, anchor_scr, cue_scr, depth=3):
        """Zero-GT 16-bit byte-order code at morphogenesis depth in {0,1,2,3}."""
        if depth == 0 or self.c_idx.size < 4:
            # Scalar root W^(0): global mean scalar cannot resolve direction
            return (0, 0)
        diff = cue_scr[self.c_idx].astype(np.int16) - anchor_scr[self.c_idx].astype(np.int16)
        G, q0, q1, cnt = self.levels[depth]
        grid = np.zeros((G, G), dtype=np.float64)
        np.add.at(grid, (q0, q1), diff)
        grid_i = np.rint(16.0 * grid / np.maximum(cnt, 1.0)).astype(np.int64)
        return read_16bit_from_2d(grid_i)

    def dipole_signs(self, diff_scr, depth=3):
        """Emergent axis-1 and axis-2 dipole signs on flat scrambled diff."""
        if self.c_idx.size < 4:
            return 0, 0
        diff = diff_scr[self.c_idx].astype(np.float64)
        G, q0, q1, _ = self.levels[depth]
        half = G // 2
        d0 = float(diff[q0 >= half].sum() - diff[q0 < half].sum())
        d1 = float(diff[q1 >= half].sum() - diff[q1 < half].sum())
        s0 = 1 if d0 > 0 else (-1 if d0 < 0 else 0)
        s1 = 1 if d1 > 0 else (-1 if d1 < 0 else 0)
        return s0, s1


class Hardcoded2DAtlas:
    """Baseline assuming raw flat bytes are native row-major 32x32x3 2D grid."""

    def __init__(self, n_total):
        self.n_total = int(n_total)
        self.c_idx = None  # uses raw unmasked frame (assumes native 2D)
        self.home_anchor = None
        self._audit_cam_id = -1
        self.n_probes_used = 0
        self.effort_used = 0
        self.decoy_bloat_bits = 0

    def read_code(self, anchor_scr, cue_scr, depth=3):
        diff = (
            cue_scr[:N_REAL_BYTES].astype(np.int16)
            - anchor_scr[:N_REAL_BYTES].astype(np.int16)
        ).reshape(IMG_SIZE, IMG_SIZE, 3)
        if depth == 0:
            return (0, 0)
        G = 1 << depth
        step = IMG_SIZE // G
        pooled = diff.reshape(G, step, G, step, 3).sum(axis=(1, 3, 4))
        return read_16bit_from_2d(pooled)


def _execute_symmetric_probe(env, cam, u_vec):
    """Execute zero-sum symmetric do-react probe: +u, -2u, +u (returns HOME)."""
    dp = cam.motor_to_world(u_vec)
    amp_w = float(np.linalg.norm(u_vec))
    u_cmd_mag = int(round((amp_w / SCALE_WORLD) * CMD_UNIT))
    effort = 4 * u_cmd_mag

    env.pusher.position = HOME_XY
    env.pusher.velocity = (0.0, 0.0)
    env.step_world_vec(dp[0], dp[1], n_sub=2)
    xp = cam.observe(env.render(), u_vec).astype(np.int16)
    env.step_world_vec(-2.0 * dp[0], -2.0 * dp[1], n_sub=4)
    xm = cam.observe(env.render(), -u_vec).astype(np.int16)
    env.step_world_vec(dp[0], dp[1], n_sub=2)
    env.pusher.position = HOME_XY
    env.pusher.velocity = (0.0, 0.0)
    return xp - xm, effort


def _build_hierarchical_levels(coords):
    """Build W^(1) (2x2), W^(2) (4x4), W^(3) (8x8) quantile splits."""
    n = len(coords)
    levels = {}
    r0 = np.argsort(np.argsort(coords[:, 0]))
    r1 = np.argsort(np.argsort(coords[:, 1]))
    for depth in (1, 2, 3):
        G = 1 << depth
        q0 = np.clip((r0 * G) // max(1, n), 0, G - 1).astype(np.int64)
        q1 = np.clip((r1 * G) // max(1, n), 0, G - 1).astype(np.int64)
        cnt = np.zeros((G, G), dtype=np.float64)
        np.add.at(cnt, (q0, q1), 1.0)
        levels[depth] = (G, q0, q1, cnt)
    return levels


def run_morphogenesis(env, cam, rng, use_ripr=True):
    """Action-induced morphogenesis from scalar root W^(0) -> W^(1)->W^(2)->W^(3).

    ZERO ground truth is ever accessed: ONLY flat scrambled 1D bytes & own u.
    """
    N = cam.n_total
    total_effort = 0
    total_probes = 0

    # Stage 1: Warm-up do-react probes (estimate g(k) and two-moment z_hat(k))
    dsym_est = np.zeros((T_EST, N), dtype=np.float64)
    u_est = np.zeros((T_EST, 2), dtype=np.float64)
    for t in range(T_EST):
        ang = (t % 8) * (math.pi / 4.0)
        amp = 10.0 + 10.0 * ((t // 8) % 3)  # 10, 20, 30 wu
        u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * amp
        ds, eff = _execute_symmetric_probe(env, cam, u)
        dsym_est[t] = ds
        u_est[t] = u
        total_effort += eff
        total_probes += 1

    u_hat = u_est / np.linalg.norm(u_est, axis=1, keepdims=True)
    g = (dsym_est.T @ u_hat) / T_EST
    g_norm = np.linalg.norm(g, axis=1)
    theta_hat = g / np.maximum(g_norm[:, None], 1e-12)
    e1_mag = np.abs(dsym_est).sum(axis=0)
    z_hat = (dsym_est.T @ u_est) / np.maximum(e1_mag[:, None], 1e-12)

    if use_ripr:
        # Stage 2: Strict out-of-sample Convex-Hull RIPr channel certification
        gate = RIPR_GATES["discovery"]
        lem, lemi, leb = gate["log2_match"], gate["log2_mis"], gate["log2_bot"]
        log_w = np.zeros(N, dtype=np.float64)
        max_log_w = np.zeros(N, dtype=np.float64)
        for _ in range(T_CERT):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * PROBE_AMP_CERT
            ds, eff = _execute_symmetric_probe(env, cam, u)
            total_effort += eff
            total_probes += 1
            proj = theta_hat @ (u / PROBE_AMP_CERT)
            act = (np.abs(proj) >= 0.40) & (g_norm > 0.0)
            pred_pos = proj > 0.0
            match = (pred_pos & (ds > 0)) | ((~pred_pos) & (ds < 0))
            mis = (pred_pos & (ds < 0)) | ((~pred_pos) & (ds > 0))
            gain = np.zeros(N, dtype=np.float64)
            gain[act & match] = lem
            gain[act & mis] = lemi
            gain[act & (ds == 0)] = leb
            log_w += gain
            max_log_w = np.maximum(max_log_w, log_w)
        price_ch = RIPR_ALPHA_BITS + math.log2(max(2, N))
        c_idx = np.where(max_log_w > price_ch)[0]
    else:
        # F1 Premature Uncertified: commit directly from raw warm-up |g(k)|
        c_idx = np.where(g_norm > 1.5)[0]

    # Stage 3: Emergent principal contrast axes (2-moment SVD) + W^(1)->W^(3)
    if c_idx.size >= 8:
        Z_c = z_hat[c_idx]
        Z_ctr = Z_c - Z_c.mean(axis=0)
        _, _, vt = np.linalg.svd(Z_ctr, full_matrices=False)
        v_axes = vt[:2]
        coords = Z_ctr @ v_axes.T
        levels = _build_hierarchical_levels(coords)
    else:
        v_axes = np.eye(2, dtype=np.float64)
        levels = {d: (1 << d, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                      np.zeros((1 << d, 1 << d))) for d in (1, 2, 3)}

    # Stage 4: Split-level exact-integer Convex-Hull RIPr gate on W^(1..3)
    split_ripr_bits = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    if use_ripr and c_idx.size >= 8:
        gate = RIPR_GATES["discovery"]
        em_i, emi_i, eb_i = gate["e_match_int"], gate["e_mis_int"], gate["e_bot_int"]
        w_int = {1: UNIT, 2: UNIT, 3: UNIT}
        w_max = {1: UNIT, 2: UNIT, 3: UNIT}
        # T_SPLIT fresh out-of-sample diagonal probes testing both emergent axes
        for t in range(T_SPLIT):
            s0 = 1.0 if rng.random() < 0.5 else -1.0
            s1 = 1.0 if rng.random() < 0.5 else -1.0
            u_dir = (s0 * v_axes[0] + s1 * v_axes[1]) / math.sqrt(2.0)
            ds, eff = _execute_symmetric_probe(env, cam, u_dir * PROBE_AMP_CERT)
            total_effort += eff
            total_probes += 1
            for d in (1, 2, 3):
                # Temp dipole evaluation on level d
                G, q0, q1, _ = levels[d]
                half = G // 2
                dc = ds[c_idx].astype(np.float64)
                o0 = 1 if (dc[q0 >= half].sum() - dc[q0 < half].sum()) > 0 else (
                    -1 if (dc[q0 >= half].sum() - dc[q0 < half].sum()) < 0 else 0)
                o1 = 1 if (dc[q1 >= half].sum() - dc[q1 < half].sum()) > 0 else (
                    -1 if (dc[q1 >= half].sum() - dc[q1 < half].sum()) < 0 else 0)
                for obs, exp in ((o0, int(s0)), (o1, int(s1))):
                    m_i = eb_i if obs == 0 else (em_i if obs == exp else emi_i)
                    w_int[d] = (w_int[d] * m_i) // SCALE
                    if w_int[d] > w_max[d]:
                        w_max[d] = w_int[d]
        for d in (1, 2, 3):
            split_ripr_bits[d] = math.log2(w_max[d]) - 64.0 if w_max[d] > 0 else -99.0

    # Capture canonical HOME anchor on certified channels (zero GT)
    env.inter_request_settle()
    home_full = cam.observe(env.render(), None)
    home_anchor = home_full[c_idx].copy() if c_idx.size > 0 else None

    # Observable active-slot footprint bloat if uncertified channels overflow nominal core
    bloat = C_DECOY_BLOAT_BITS if (not use_ripr and c_idx.size > 1250) else 0
    return EmergentAtlas(
        n_total=N, c_idx=c_idx, theta_hat=theta_hat, z_hat=z_hat,
        v_axes=v_axes, levels=levels, split_ripr_bits=split_ripr_bits,
        certified_count=int(c_idx.size), n_probes_used=total_probes,
        effort_used=total_effort, ripr_gated=use_ripr, decoy_bloat_bits=bloat,
        home_anchor=home_anchor, audit_cam_id=cam.cam_id,
    ), {"g_norm": g_norm, "e1_mag": e1_mag}


def verify_atlas_recall(env, cam, dormant_atlases, rng):
    """Test frozen dormant atlases with T_RECALL=6 zero-GT micro-probes.

    Uses exact-integer RIPr against A_ind across both emergent dipole axes
    (6 probes * 2 axes = 12 tests -> +10.5 bits on matching atlas vs <= 0 on mismatch).
    """
    if not dormant_atlases:
        return None, 0, 0
    gate = RIPR_GATES["recall"]
    em_i, emi_i, eb_i = gate["e_match_int"], gate["e_mis_int"], gate["e_bot_int"]
    price_bits = RIPR_ALPHA_BITS + math.log2(len(dormant_atlases) + 1)
    thresh_w = int(round((2.0 ** price_bits) * UNIT))

    # Execute T_RECALL=10 evenly-spaced probes (every atlas orientation has >=15 strong tests)
    probes = []
    effort = 0
    for t in range(T_RECALL):
        ang = t * (math.pi / 5.0) + 0.19
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        u = sgn * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * PROBE_AMP_CERT
        ds, eff = _execute_symmetric_probe(env, cam, u)
        probes.append((u, ds))
        effort += eff

    best_idx = None
    best_w = 0
    min_proj = 0.40 * PROBE_AMP_CERT
    for idx, atlas in enumerate(dormant_atlases):
        w = UNIT
        for u, ds in probes:
            proj0 = float(atlas.v_axes[0] @ u)
            proj1 = float(atlas.v_axes[1] @ u)
            o0, o1 = atlas.dipole_signs(ds, depth=3)
            for obs, prj in ((o0, proj0), (o1, proj1)):
                if abs(prj) < min_proj:
                    continue
                exp_s = 1 if prj > 0.0 else -1
                m_i = eb_i if obs == 0 else (em_i if obs == exp_s else emi_i)
                w = (w * m_i) // SCALE
        if w > thresh_w and w > best_w:
            best_w = w
            best_idx = idx

    return best_idx, T_RECALL, effort


def audit_atlas_geometry(atlas, cam, diag_stats):
    """POST-HOC AUDIT ONLY (NEVER exposed to any learner!)."""
    real_scr, tv_scr, sm_scr = cam.audit_channel_masks()
    cert_mask = np.zeros(cam.n_total, dtype=bool)
    if atlas.c_idx is not None and atlas.c_idx.size > 0:
        cert_mask[atlas.c_idx] = True

    e1 = diag_stats["e1_mag"]
    g_norm = diag_stats["g_norm"]
    excited_real = e1[real_scr] > 0.0
    unexcited_real = ~excited_real

    cert_real_exc = cert_mask[real_scr[excited_real]]
    cert_real_unexc = cert_mask[real_scr[unexcited_real]]
    tv_cert = int(cert_mask[tv_scr].sum()) if cam.n_tv > 0 else 0
    sm_cert = int(cert_mask[sm_scr].sum()) if cam.n_sm > 0 else 0
    n_dec = cam.n_tv + cam.n_sm
    decoy_rate = (tv_cert + sm_cert) / n_dec if n_dec > 0 else 0.0

    # Emergent 2D Procrustes / canonical R^2 on certified real bytes
    c_real_mask = cert_mask[real_scr]
    r2_2d = 0.0
    spear_axis1 = 0.0
    spear_axis2 = 0.0
    if int(c_real_mask.sum()) >= 10:
        z_c = atlas.z_hat[real_scr[c_real_mask]]
        xy_c = np.column_stack([_TRUE_X_BYTES[c_real_mask], _TRUE_Y_BYTES[c_real_mask]])
        Z_aug = np.column_stack([z_c, np.ones(len(z_c))])
        coef, _, _, _ = np.linalg.lstsq(Z_aug, xy_c, rcond=None)
        pred_xy = Z_aug @ coef
        ss_res = float(((xy_c - pred_xy) ** 2).sum())
        ss_tot = float(((xy_c - xy_c.mean(axis=0)) ** 2).sum())
        r2_2d = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
        # Spearman correlation of emergent axis projections vs best linear true-2D sweep axes
        c_proj = (z_c - z_c.mean(axis=0)) @ atlas.v_axes.T
        w1, _, _, _ = np.linalg.lstsq(xy_c - xy_c.mean(axis=0), c_proj[:, 0], rcond=None)
        w2, _, _, _ = np.linalg.lstsq(xy_c - xy_c.mean(axis=0), c_proj[:, 1], rcond=None)
        spear_axis1 = abs(_rank_corr(c_proj[:, 0], (xy_c - xy_c.mean(axis=0)) @ w1))
        spear_axis2 = abs(_rank_corr(c_proj[:, 1], (xy_c - xy_c.mean(axis=0)) @ w2))

    # Unexcited action-blind pixel observability audit (F2)
    max_g_unexc = float(g_norm[real_scr[unexcited_real]].max()) if unexcited_real.any() else 0.0
    unexc_cert_rate = float(cert_real_unexc.mean()) if unexcited_real.any() else 0.0
    return {
        "n_real_excited": int(excited_real.sum()),
        "n_real_unexcited": int(unexcited_real.sum()),
        "real_excited_cert_rate": float(cert_real_exc.mean()) if excited_real.any() else 0.0,
        "real_unexcited_cert_rate": unexc_cert_rate,
        "max_g_norm_unexcited": max_g_unexc,
        "tv_decoy_cert_count": tv_cert,
        "sm_decoy_cert_count": sm_cert,
        "decoy_refinement_rate": decoy_rate,
        "emergent_2d_r2": r2_2d,
        "emergent_2d_corr": math.sqrt(r2_2d),
        "emergent_spearman_axis1": spear_axis1,
        "emergent_spearman_axis2": spear_axis2,
    }


# ============================================================================
# 6. Zero-GT Scrambled Push-T Service Controller & Schedule Runner
# ============================================================================
def make_phase_schedule(seed, phase_idx, n_req=PHASE_REQS):
    """Exogenous matched Push-T schedule for one service phase."""
    base = 5800000 + int(seed) * 100 + int(phase_idx) * 17
    rng = np.random.default_rng(base + 1)
    axis_rng = np.random.default_rng(base + 2)
    hold_rng = np.random.default_rng(base + 3)
    sign_rng = np.random.default_rng(base + 4)
    shift_rng = np.random.default_rng(base + 5)

    sched = []
    axis = np.array([1.0, 0.0], dtype=np.float64)
    for t in range(n_req):
        renew = (t == 0) or (float(rng.random()) < P_RENEW)
        if renew:
            v = axis_rng.standard_normal(2)
            axis = v / max(1e-12, float(np.linalg.norm(v)))
        a_dur = int(hold_rng.integers(1, 4))  # 3 safe scales {1,2,3} -> 66.7% cross-scale!
        b_dur = int(hold_rng.integers(1, 3))
        h_bit = int(sign_rng.integers(0, 2))
        is_shift = (t >= COMMON_PREFIX) and (not renew) and (float(shift_rng.random()) < P_ANCHOR_SHIFT)
        shift_dir = 1.0 if float(shift_rng.random()) < 0.5 else -1.0
        sched.append({
            "t": t, "a": a_dur, "b": b_dur, "h": h_bit,
            "renew": int(renew and t > 0),
            "anchor_shift": int(is_shift),
            "shift_dir": shift_dir,
            "axis": axis.copy(),
        })
    return sched


class ScrambledPushTController:
    """Zero-GT Push-T controller backed by an active atlas + OnlineAccount + R guard."""

    def __init__(self, atlas, account=None, depth=3, enable_r_guard=True):
        self.atlas = atlas
        self.account = account if account is not None else OnlineAccount()
        self.depth = int(depth)
        self.r_guard = SwapRefutationGuard() if enable_r_guard else None
        self.reset_episode_state()

    def reset_episode_state(self):
        self.last_code = (0, 0)
        self.last_h = 0
        self.prev_anchor = None
        self.prev_a = None
        self.ready = COMMON_PREFIX if self.account.samples >= COMMON_PREFIX else 0
        self.t = 0
        self._code = (0, 0)
        self._bin = BINS
        self._guess = 0
        self._same_anchor = True
        if self.r_guard is not None:
            self.r_guard.reset()

    def set_atlas(self, atlas):
        self.atlas = atlas
        self.account = OnlineAccount()
        self.reset_episode_state()

    def prepare(self, anchor_scr, cue_scr):
        mask = self.atlas.c_idx
        a_view = anchor_scr if mask is None else anchor_scr[mask]
        if self.atlas.home_anchor is not None:
            same_anchor = bool(np.array_equal(a_view, self.atlas.home_anchor))
        else:
            same_anchor = (self.prev_anchor is not None) and bool(np.array_equal(a_view, self.prev_anchor))
        self.prev_anchor = a_view.copy()
        self._same_anchor = same_anchor

        self._code = self.atlas.read_code(anchor_scr, cue_scr, depth=self.depth)
        self._bin, self._guess = cosine_residual_bin(self.last_code, self._code)

        if self.t == 0:
            self._guess = self.last_h
        if self.ready < COMMON_PREFIX:
            return None
        cut = self.account.cut()
        wants_probe = (self._bin >= cut)
        if not same_anchor:
            return None
        return "inward" if wants_probe else None

    def decide_sign(self, probe_mode, before_d, after_d):
        if probe_mode is None or before_d == after_d:
            return int(self._guess)
        return int(before_d > after_d)

    def finish(self, h_revealed, physical_pass, a_dur):
        wrong = int(self._guess != int(h_revealed))
        if 0 <= self.ready < COMMON_PREFIX:
            self.ready = (self.ready + 1) if physical_pass else self.ready
        if self.t >= 1 and self._same_anchor:
            self.account.learn(self._bin, wrong, h_revealed)
        refuted = False
        is_cross_scale = (self.prev_a is not None) and (int(a_dur) != int(self.prev_a))
        if self.r_guard is not None and self.t >= 1 and is_cross_scale:
            surprise = int((not self._same_anchor) or (self._bin >= 20) or (wrong == 1))
            refuted = self.r_guard.update(surprise)
        s = 2 * int(h_revealed) - 1
        self.last_code = (s * self._code[0], s * self._code[1])
        self.last_h = int(h_revealed)
        self.prev_a = int(a_dur)
        self.t += 1
        return refuted


def run_one_request(env, cam, item, ctrl):
    """Execute one continuous pymunk Push-T request with scrambled observation."""
    a_dur, b_dur, h_bit = item["a"], item["b"], item["h"]
    s_sign = 2 * h_bit - 1
    env.axis = item["axis"]
    env._req_bumper_hits = 0
    env._req_tblock_hits = 0

    drift = (0.0, 0.0)
    if item["anchor_shift"]:
        sd = item["shift_dir"]
        tx_d, ty_d = -math.sin(env.bay_angle), math.cos(env.bay_angle)
        env.tblock.position = (
            env.t_dock_pos[0] + sd * 10.5 * tx_d,
            env.t_dock_pos[1] + sd * 10.5 * ty_d,
        )
        env.tblock.velocity = (0.0, 0.0)
        cue_secs = a_dur * 0.10
        drift = (-sd * 9.0 * tx_d / cue_secs, -sd * 9.0 * ty_d / cue_secs)

    anchor_scr = cam.observe(env.render(), None)
    env.step_command(s_sign * X_CMD, repeats=a_dur, tblock_drift=drift)
    u_cue = cam._M_mot.T @ (s_sign * float(a_dur) * item["axis"])
    cue_scr = cam.observe(env.render(), u_cue)

    probe_mode = ctrl.prepare(anchor_scr, cue_scr)
    probe_seq = ()
    before_d = after_d = -1
    if probe_mode is not None:
        probe_seq, before_d, after_d, _ = execute_swept_probe(
            env, cam, s_sign, b_dur, cue_scr, u_cue, mask_idx=ctrl.atlas.c_idx
        )
    v_guess = ctrl.decide_sign(probe_mode, before_d, after_d)

    env.step_command(-s_sign * Y_CMD, repeats=b_dur)
    z_close = b_dur * Y_CMD - a_dur * X_CMD
    env.step_command(s_sign * z_close, repeats=1)
    env.step_command(0, repeats=2)

    p_err = math.hypot(float(env.pusher.position.x) - HOME_XY[0],
                       float(env.pusher.position.y) - HOME_XY[1])
    t_err = math.hypot(float(env.tblock.position.x) - env.t_dock_pos[0],
                       float(env.tblock.position.y) - env.t_dock_pos[1])
    phys_ok = int((p_err <= 2.5) and (t_err <= 9.0))
    sign_ok = int(v_guess == h_bit)
    joint_ok = int(phys_ok and sign_ok)
    effort = X_CMD + Y_CMD + abs(z_close) + sum(abs(u) for u in probe_seq)
    refuted = ctrl.finish(h_bit, phys_ok, a_dur)
    env.inter_request_settle()
    return {
        "phys_ok": phys_ok, "sign_ok": sign_ok, "joint_ok": joint_ok,
        "effort": effort, "bought": int(probe_mode is not None),
        "collisions": env._req_bumper_hits + env._req_tblock_hits,
        "refuted": int(refuted), "bin": ctrl._bin, "passive_ok": int(ctrl._guess == h_bit),
    }


# ============================================================================
# 7. Morphogenesis Ladder & v4/F3 Cross-Scale Sign Accuracy Recovery Audit
# ============================================================================
def eval_cross_scale_pairs(pairs, atlas_fn):
    """Evaluate exact v4/F3 cross-scale & renewal metrics for a code reader."""
    same_all_ok = same_all_n = 0
    cross_ok = cross_n = 0
    cross_bins = []
    renew_bins = []
    for a0, c0, s0, a1, c1, s1, is_renew, is_cross in pairs:
        code0 = atlas_fn(a0, c0)
        p_mem = (s0 * code0[0], s0 * code0[1])
        code1 = atlas_fn(a1, c1)
        bj, g = cosine_residual_bin(p_mem, code1)
        if is_renew:
            renew_bins.append(bj)
        else:
            same_all_n += 1
            same_all_ok += int(g == (1 if s1 == 1 else 0))
            if is_cross:
                cross_n += 1
                cross_ok += int(g == (1 if s1 == 1 else 0))
                cross_bins.append(bj)
    c_bin = float(np.mean(cross_bins)) if cross_bins else 0.0
    r_bin = float(np.mean(renew_bins)) if renew_bins else 0.0
    return {
        "cross_scale_sign_accuracy": cross_ok / max(1, cross_n),
        "all_same_axis_sign_accuracy": same_all_ok / max(1, same_all_n),
        "cross_scale_mean_bin": c_bin,
        "renew_axis_mean_bin": r_bin,
        "cross_scale_bin_gap": r_bin - c_bin,
        "n_cross_pairs": cross_n,
        "n_renew_pairs": len(renew_bins),
    }


def collect_paired_frames(seed, cam, n_req=48):
    """Collect matched raw + scrambled Push-T request pairs for v4/F3 audit."""
    env = PushTEnv(seed)
    sched = make_phase_schedule(seed, phase_idx=99, n_req=n_req)
    raw_pairs = []
    scr_pairs = []
    prev_raw = prev_scr = None
    prev_s = prev_a = 1
    for item in sched:
        env.axis = item["axis"]
        s_sign = 2 * item["h"] - 1
        r_a = env.render()
        s_a = cam.observe(r_a, None)
        env.step_command(s_sign * X_CMD, repeats=item["a"])
        r_c = env.render()
        u_cue = cam._M_mot.T @ (s_sign * float(item["a"]) * item["axis"])
        s_c = cam.observe(r_c, u_cue)
        env.step_command(-s_sign * Y_CMD, repeats=item["b"])
        z_c = item["b"] * Y_CMD - item["a"] * X_CMD
        env.step_command(s_sign * z_c, repeats=1)
        env.step_command(0, repeats=2)
        env.inter_request_settle()
        if prev_raw is not None:
            is_ren = bool(item["renew"])
            is_cross = (not is_ren) and (item["a"] != prev_a)
            raw_pairs.append((prev_raw[0], prev_raw[1], prev_s, r_a, r_c, s_sign, is_ren, is_cross))
            scr_pairs.append((prev_scr[0], prev_scr[1], prev_s, s_a, s_c, s_sign, is_ren, is_cross))
        prev_raw = (r_a, r_c)
        prev_scr = (s_a, s_c)
        prev_s = s_sign
        prev_a = item["a"]
    return raw_pairs, scr_pairs


def run_morphogenesis_audit_seed(seed, with_decoys=True):
    """Run full W^(0)->W^(1)->W^(2)->W^(3) morphogenesis + v4/F3 audit for 1 seed."""
    env = PushTEnv(seed)
    cam = ScrambledCamera(seed, cam_id=0, with_decoys=with_decoys)
    rng = np.random.default_rng(8100000 + int(seed) * 13 + int(with_decoys))

    atlas, diag = run_morphogenesis(env, cam, rng, use_ripr=True)
    geom = audit_atlas_geometry(atlas, cam, diag)
    raw_pairs, scr_pairs = collect_paired_frames(seed, cam, n_req=48)

    # Native unscrambled 2D reference (v4 baseline)
    def _native_2d(a_img, c_img):
        return read_16bit_from_2d(c_img.astype(np.int16) - a_img.astype(np.int16))

    hc_atlas = Hardcoded2DAtlas(cam.n_total)
    res = {
        "seed": int(seed),
        "with_decoys": bool(with_decoys),
        "certified_channels": atlas.certified_count,
        "discovery_probes": atlas.n_probes_used,
        "split_ripr_bits": atlas.split_ripr_bits,
        "geometry_audit": geom,
        "native_unscrambled_2d": eval_cross_scale_pairs(raw_pairs, _native_2d),
        "hardcoded_2d_scrambled": eval_cross_scale_pairs(
            scr_pairs, lambda a, c: hc_atlas.read_code(a, c, depth=3)
        ),
    }
    for d in (0, 1, 2, 3):
        res[f"emergent_W{d}"] = eval_cross_scale_pairs(
            scr_pairs, lambda a, c, dd=d: atlas.read_code(a, c, depth=dd)
        )
    return res


# ============================================================================
# 8. Head-to-Head Irreversibility Engine: 4 Policies x 4 Regimes
# ============================================================================
POLICIES = (
    "Hardcoded_2D_Quadtree",
    "Fully_Reversible_TearDown",
    "Strictly_Irreversible_Active",
    "Irreversible_Topology_Reversible_Gate",
)

REGIMES = {
    "R1_clean_stationary_scrambled": {
        "cam_seq": (0, 0, 0), "quiet_between": True,
        "with_decoys": False, "b_core": B_CORE_STD,
    },
    "R2_scrambled_plus_decoys": {
        "cam_seq": (0, 0, 0), "quiet_between": True,
        "with_decoys": True, "b_core": B_CORE_STD,
    },
    "R3_camera_swap_A_B_A": {
        "cam_seq": (0, 1, 0), "quiet_between": False,
        "with_decoys": False, "b_core": B_CORE_STD,
    },
    "R4_tight_B_core_cap": {
        "cam_seq": (0, 1, 0), "quiet_between": False,
        "with_decoys": True, "b_core": B_CORE_TIGHT,
    },
}


def run_policy_on_regime(seed, policy, regime_cfg, phase_scheds,
                         use_ripr=True, allow_priced_retirement=False):
    """Run one policy across a 3-phase continuous pymunk Push-T stream."""
    cam_seq = regime_cfg["cam_seq"]
    quiet_between = bool(regime_cfg["quiet_between"])
    with_decoys = bool(regime_cfg["with_decoys"])
    b_core = int(regime_cfg["b_core"])

    env = PushTEnv(seed)
    cams = {cid: ScrambledCamera(seed, cam_id=cid, with_decoys=with_decoys)
            for cid in set(cam_seq)}
    # Deterministic per-(seed, policy) RNG (avoid Python salted hash())
    p_code = POLICIES.index(policy) if policy in POLICIES else 9
    rng = np.random.default_rng(8500000 + int(seed) * 97 + p_code * 13)

    st = {
        "env": env, "cams": cams, "cam_seq": cam_seq,
        "quiet_between": quiet_between, "with_decoys": with_decoys,
        "b_core": b_core, "policy": policy, "rng": rng,
        "use_ripr": use_ripr, "allow_retire": allow_priced_retirement,
        "active_entries": [], "dormant_entries": [], "active_cur": None,
        "peak_bits": 0, "bit_tick_sum": 0, "bit_ticks": 0,
        "overflow_events": 0, "retired_dormant": 0,
        "total_disc_probes": 0, "total_disc_effort": 0,
        "phase_disc_probes": [0] * len(cam_seq),
        "phase_joint": [0] * len(cam_seq), "phase_phys": [0] * len(cam_seq),
        "phase_sign": [0] * len(cam_seq), "phase_recalled": [0] * len(cam_seq),
        "phase_adapted": [1] * len(cam_seq), "decoy_rates": [],
        "swap_lags": [], "false_swap_alarms": 0,
        "service_effort": 0, "service_probes": 0, "collisions": 0,
        "tp_ren": 0, "fp_ren": 0, "fn_ren": 0, "cross_ok": 0, "cross_n": 0,
        "phase_cross_ok": [0] * len(cam_seq), "phase_cross_n": [0] * len(cam_seq),
    }
    return _execute_policy_stream(st, phase_scheds)


def _pool_bits(st):
    act_b = sum(C_ACTIVE_BITS + a.decoy_bloat_bits for a, _ in st["active_entries"])
    dor_b = C_DORMANT_BITS * len(st["dormant_entries"])
    return act_b + dor_b


def _discover_new(st, cam_obj, p_idx):
    atlas, diag = run_morphogenesis(st["env"], cam_obj, st["rng"], use_ripr=st["use_ripr"])
    st["total_disc_probes"] += atlas.n_probes_used
    st["total_disc_effort"] += atlas.effort_used
    st["phase_disc_probes"][p_idx] += atlas.n_probes_used
    if st["with_decoys"]:
        st["decoy_rates"].append(
            audit_atlas_geometry(atlas, cam_obj, diag)["decoy_refinement_rate"]
        )
    else:
        st["decoy_rates"].append(0.0)
    return atlas, OnlineAccount()


def _handle_reconfig(st, ctrl, cam_obj, p_idx, is_swap=False):
    """Handle wake-up or R-guard swap under each policy's irreversibility rule."""
    pol = st["policy"]
    b_core = st["b_core"]

    if pol == "Fully_Reversible_TearDown":
        st["active_entries"] = []
        st["dormant_entries"] = []
        entry = _discover_new(st, cam_obj, p_idx)
        st["active_cur"] = entry
        st["active_entries"] = [entry]
        ctrl.set_atlas(entry[0])
        ctrl.account = entry[1]
        st["peak_bits"] = max(st["peak_bits"], _pool_bits(st))
        return True

    if pol == "Strictly_Irreversible_Active":
        # Every prior topology is PERMANENT & PERMANENTLY ACTIVE; check if one already fits!
        # Try matching any existing permanently-active topology via recall check first
        if len(st["active_entries"]) > 1:
            atlases = [a for a, _ in st["active_entries"]]
            hit, n_pr, eff = verify_atlas_recall(st["env"], cam_obj, atlases, st["rng"])
            st["total_disc_probes"] += n_pr
            st["total_disc_effort"] += eff
            st["phase_disc_probes"][p_idx] += n_pr
            if hit is not None:
                st["active_cur"] = st["active_entries"][hit]
                ctrl.atlas, ctrl.account = st["active_cur"]
                ctrl.reset_episode_state()
                st["phase_recalled"][p_idx] = 1
                return True
        # Otherwise must allocate a brand-new permanently active slot (+C_ACTIVE_BITS)
        if _pool_bits(st) + C_ACTIVE_BITS > b_core:
            st["overflow_events"] += 1
            st["phase_adapted"][p_idx] = 0
            ctrl.r_guard.reset()
            return False
        entry = _discover_new(st, cam_obj, p_idx)
        st["active_entries"].append(entry)
        st["active_cur"] = entry
        ctrl.atlas, ctrl.account = entry
        ctrl.reset_episode_state()
        st["peak_bits"] = max(st["peak_bits"], _pool_bits(st))
        return True

    if pol == "Irreversible_Topology_Reversible_Gate":
        # Gate current active topology OFF to frozen dormant handle (48 -> 8 bits)
        if st["active_cur"] is not None:
            if st["active_cur"] in st["active_entries"]:
                st["active_entries"].remove(st["active_cur"])
            if st["active_cur"] not in st["dormant_entries"]:
                st["dormant_entries"].append(st["active_cur"])
            st["active_cur"] = None
        # Check dormant frozen atlas library via 6-probe recall!
        atlases = [a for a, _ in st["dormant_entries"]]
        hit, n_pr, eff = verify_atlas_recall(st["env"], cam_obj, atlases, st["rng"])
        st["total_disc_probes"] += n_pr
        st["total_disc_effort"] += eff
        st["phase_disc_probes"][p_idx] += n_pr
        if hit is not None:
            entry = st["dormant_entries"].pop(hit)
            st["active_entries"] = [entry]
            st["active_cur"] = entry
            ctrl.atlas, ctrl.account = entry
            ctrl.reset_episode_state()
            st["phase_recalled"][p_idx] = 1
            st["peak_bits"] = max(st["peak_bits"], _pool_bits(st))
            return True
        # Novel camera: verify tight B_core fits 1 active + len(dormant) frozen handles
        needed = C_ACTIVE_BITS + C_DORMANT_BITS * len(st["dormant_entries"])
        if needed > b_core:
            if st["allow_retire"] and st["dormant_entries"]:
                while (C_ACTIVE_BITS + C_DORMANT_BITS * len(st["dormant_entries"]) > b_core
                       and st["dormant_entries"]):
                    st["dormant_entries"].pop(0)  # priced LRU dormant retirement
                    st["retired_dormant"] += 1
            else:
                st["overflow_events"] += 1
                st["phase_adapted"][p_idx] = 0
                # Re-activate most recent dormant atlas as fallback
                entry = st["dormant_entries"].pop()
                st["active_entries"] = [entry]
                st["active_cur"] = entry
                ctrl.atlas, ctrl.account = entry
                ctrl.reset_episode_state()
                return False
        entry = _discover_new(st, cam_obj, p_idx)
        st["active_entries"] = [entry]
        st["active_cur"] = entry
        ctrl.atlas, ctrl.account = entry
        ctrl.reset_episode_state()
        st["peak_bits"] = max(st["peak_bits"], _pool_bits(st))
        return True
    return False


def _execute_policy_stream(st, phase_scheds):
    pol = st["policy"]
    cam0 = st["cams"][st["cam_seq"][0]]
    if pol == "Hardcoded_2D_Quadtree":
        entry = (Hardcoded2DAtlas(cam0.n_total), OnlineAccount())
        st["active_cur"] = entry
        st["active_entries"] = [entry]
    else:
        entry = _discover_new(st, cam0, 0)
        st["active_cur"] = entry
        st["active_entries"] = [entry]
    st["peak_bits"] = max(st["peak_bits"], _pool_bits(st))

    ctrl = ScrambledPushTController(
        st["active_cur"][0], st["active_cur"][1], depth=3,
        enable_r_guard=(pol != "Hardcoded_2D_Quadtree"),
    )

    n_phases = len(st["cam_seq"])
    total_reqs = sum(len(s) for s in phase_scheds)
    total_renews = 0

    for p_idx, (cid, sched) in enumerate(zip(st["cam_seq"], phase_scheds)):
        cam_obj = st["cams"][cid]
        # Between-phase quiet hiatus (Regimes 1 & 2)
        if p_idx > 0 and st["quiet_between"]:
            if pol == "Fully_Reversible_TearDown":
                st["active_entries"] = []
                st["active_cur"] = None
            elif pol == "Irreversible_Topology_Reversible_Gate":
                if st["active_cur"] is not None:
                    st["active_entries"].remove(st["active_cur"])
                    st["dormant_entries"].append(st["active_cur"])
                    st["active_cur"] = None
            # Record idle active-pool bits over 36 quiet hiatus ticks
            st["bit_tick_sum"] += _pool_bits(st) * PHASE_REQS
            st["bit_ticks"] += PHASE_REQS
            # Wake up for next active phase
            if pol in ("Fully_Reversible_TearDown", "Irreversible_Topology_Reversible_Gate"):
                _handle_reconfig(st, ctrl, cam_obj, p_idx, is_swap=False)

        is_true_swap = (p_idx > 0) and (cid != st["cam_seq"][p_idx - 1])
        swap_logged = False
        prev_a = None
        for req_i, item in enumerate(sched):
            step = run_one_request(st["env"], cam_obj, item, ctrl)
            st["bit_tick_sum"] += _pool_bits(st)
            st["bit_ticks"] += 1
            st["phase_joint"][p_idx] += step["joint_ok"]
            st["phase_phys"][p_idx] += step["phys_ok"]
            st["phase_sign"][p_idx] += step["sign_ok"]
            st["service_effort"] += step["effort"]
            st["service_probes"] += step["bought"]
            st["collisions"] += step["collisions"]

            # Uniform post-prefix telemetry across all 4 policies
            if req_i >= COMMON_PREFIX:
                if item["renew"]:
                    total_renews += 1
                    if step["bought"]:
                        st["tp_ren"] += 1
                    else:
                        st["fn_ren"] += 1
                else:
                    if step["bought"]:
                        st["fp_ren"] += 1
                    if prev_a is not None and item["a"] != prev_a and not item["anchor_shift"]:
                        st["cross_n"] += 1
                        st["cross_ok"] += step["passive_ok"]
                        st["phase_cross_n"][p_idx] += 1
                        st["phase_cross_ok"][p_idx] += step["passive_ok"]
            prev_a = item["a"]

            # Strictly Zero-GT R refutation trigger (never reads is_true_swap!)
            if step["refuted"]:
                if is_true_swap and not swap_logged:
                    st["swap_lags"].append(req_i + 1)
                    swap_logged = True
                elif not is_true_swap:
                    st["false_swap_alarms"] += 1
                _handle_reconfig(st, ctrl, cam_obj, p_idx, is_swap=True)
        # Post-hoc audit only: did active atlas match phase camera by end of phase?
        st["phase_adapted"][p_idx] = int(ctrl.atlas._audit_cam_id == cid)

    tot_joint = sum(st["phase_joint"])
    tot_phys = sum(st["phase_phys"])
    tot_sign = sum(st["phase_sign"])
    tot_effort = st["service_effort"] + st["total_disc_effort"]
    net_payoff = (
        tot_joint
        - P_PRICE * st["service_effort"]
        - C_CAL_PROBE * st["total_disc_probes"]
    )
    prec = st["tp_ren"] / max(1, st["tp_ren"] + st["fp_ren"])
    rec = st["tp_ren"] / max(1, st["tp_ren"] + st["fn_ren"])
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "policy": pol,
        "service_joint_acc": tot_joint / max(1, total_reqs),
        "service_phys_acc": tot_phys / max(1, total_reqs),
        "service_sign_acc": tot_sign / max(1, total_reqs),
        "phase_joint_acc": [x / len(s) for x, s in zip(st["phase_joint"], phase_scheds)],
        "phase_cross_scale_acc": [
            ok / max(1, n) for ok, n in zip(st["phase_cross_ok"], st["phase_cross_n"])
        ],
        "phase2_cross_scale_acc": st["phase_cross_ok"][1] / max(1, st["phase_cross_n"][1]),
        "cross_scale_sign_acc": st["cross_ok"] / max(1, st["cross_n"]),
        "renewal_precision": prec, "renewal_recall": rec, "renewal_f1": f1,
        "discovery_probes": st["total_disc_probes"],
        "phase_disc_probes": st["phase_disc_probes"],
        "revisit_probes_phase3": st["phase_disc_probes"][-1],
        "phase3_recalled": st["phase_recalled"][-1],
        "service_probes": st["service_probes"],
        "collisions": st["collisions"],
        "decoy_calcification_rate": float(np.mean(st["decoy_rates"])) if st["decoy_rates"] else 0.0,
        "b_core_limit": st["b_core"],
        "b_core_peak_bits": st["peak_bits"],
        "b_core_mean_active_bits": st["bit_tick_sum"] / max(1, st["bit_ticks"]),
        "b_core_overflows": st["overflow_events"],
        "retired_dormant_count": st["retired_dormant"],
        "phase_adapted": st["phase_adapted"],
        "swap_lags": st["swap_lags"],
        "false_swap_alarms": st["false_swap_alarms"],
        "total_effort": tot_effort,
        "net_priced_payoff": net_payoff,
    }


# ============================================================================
# 9. Three Mandatory Honest Failures (failures.json)
# ============================================================================
def run_f1_premature_calcification(seeds, morph_decoy_rows, r2_ratchet_rows):
    """F1: Committing irreversible splits BEFORE RIPr permanently calcifies decoys."""
    pre_rows = []
    ripr_rows = []
    cfg = REGIMES["R2_scrambled_plus_decoys"]
    for idx, s in enumerate(seeds):
        env_p = PushTEnv(s)
        cam_p = ScrambledCamera(s, cam_id=0, with_decoys=True)
        rng_p = np.random.default_rng(9100000 + int(s))
        atlas_pre, diag_pre = run_morphogenesis(env_p, cam_p, rng_p, use_ripr=False)
        geom_pre = audit_atlas_geometry(atlas_pre, cam_p, diag_pre)

        _, scr_pairs = collect_paired_frames(s, cam_p, n_req=40)
        cs_pre = eval_cross_scale_pairs(scr_pairs, lambda a, c: atlas_pre.read_code(a, c, 3))

        # Downstream Push-T service degradation on exact same R2 decoy schedule
        scheds = [make_phase_schedule(s, p + 10, n_req=PHASE_REQS) for p in range(N_PHASES)]
        srv_pre = run_policy_on_regime(s, "Strictly_Irreversible_Active", cfg, scheds, use_ripr=False)

        # Matched RIPr-gated Ratchet on exact same seed & R2 decoy schedule
        md = morph_decoy_rows[idx]
        gm_r = md["geometry_audit"]
        cs_r = md["emergent_W3"]
        srv_r = r2_ratchet_rows[idx]

        pre_rows.append({
            "seed": int(s),
            "tv_calcified_rate": geom_pre["tv_decoy_cert_count"] / N_TV_DECOYS,
            "sm_calcified_rate": geom_pre["sm_decoy_cert_count"] / N_SM_DECOYS,
            "total_decoy_calcified_rate": geom_pre["decoy_refinement_rate"],
            "active_bits": C_ACTIVE_BITS + atlas_pre.decoy_bloat_bits,
            "cross_scale_acc": cs_pre["cross_scale_sign_accuracy"],
            "cross_scale_bin_gap": cs_pre["cross_scale_bin_gap"],
            "service_joint_acc": srv_pre["service_joint_acc"],
            "emergent_2d_r2": geom_pre["emergent_2d_r2"],
        })
        ripr_rows.append({
            "seed": int(s),
            "tv_calcified_rate": gm_r["tv_decoy_cert_count"] / N_TV_DECOYS,
            "sm_calcified_rate": gm_r["sm_decoy_cert_count"] / N_SM_DECOYS,
            "total_decoy_calcified_rate": gm_r["decoy_refinement_rate"],
            "active_bits": C_ACTIVE_BITS,
            "cross_scale_acc": cs_r["cross_scale_sign_accuracy"],
            "cross_scale_bin_gap": cs_r["cross_scale_bin_gap"],
            "service_joint_acc": srv_r["service_joint_acc"],
            "emergent_2d_r2": gm_r["emergent_2d_r2"],
        })

    def _agg(rows):
        keys = ("tv_calcified_rate", "sm_calcified_rate", "total_decoy_calcified_rate",
                "active_bits", "cross_scale_acc", "cross_scale_bin_gap",
                "service_joint_acc", "emergent_2d_r2")
        return {k: {"mean": float(np.mean([r[k] for r in rows])),
                    "std": float(np.std([r[k] for r in rows]))} for k in keys}

    return {
        "name": "F1_premature_irreversible_calcification",
        "n_seeds": len(seeds),
        "premature_uncertified": _agg(pre_rows),
        "ripr_gated_ratchet": _agg(ripr_rows),
        "paired_sign_test_service_acc_ripr_gt_premature": exact_paired_sign_test(
            [r["service_joint_acc"] for r in ripr_rows],
            [r["service_joint_acc"] for r in pre_rows],
        ),
        "paired_sign_test_cross_scale_ripr_gt_premature": exact_paired_sign_test(
            [r["cross_scale_acc"] for r in ripr_rows],
            [r["cross_scale_acc"] for r in pre_rows],
        ),
        "mechanism": (
            "Without Convex-Hull RIPr gating before crystallization, high-variance Noisy-TV "
            "and action-correlated 0.70 Switching-Mirror decoy bytes dominate raw |g(k)|, "
            "permanently calcifying into the atlas, bloating active B_core bits (+16b), and "
            "injecting continuous sign noise into downstream Push-T cross-scale & service."
        ),
    }


def run_f2_unexcited_action_blind(seeds, morph_rows):
    """F2: Static unexcited background pixels have g(i)=0 -> 0% 2D ordering recovery."""
    rng = np.random.default_rng(9200000)
    unexc_counts, exc_counts = [], []
    max_g_unexc, unexc_cert_rates = [], []
    unexc_chance_r2 = []
    exc_2d_r2, exc_2d_corr = [], []
    for row in morph_rows:
        g = row["geometry_audit"]
        n_u = g["n_real_unexcited"]
        unexc_counts.append(n_u)
        exc_counts.append(g["n_real_excited"])
        max_g_unexc.append(g["max_g_norm_unexcited"])
        unexc_cert_rates.append(g["real_unexcited_cert_rate"])
        exc_2d_r2.append(g["emergent_2d_r2"])
        exc_2d_corr.append(g["emergent_2d_corr"])
        # Because g(i) == 0 identically on unexcited pixels, any learner's
        # zero-contrast coordinates carry 0 bits of information (0% recovery).
        unexc_chance_r2.append(0.0)
    assert max(max_g_unexc) == 0.0, f"Unexcited pixel had nonzero g: {max(max_g_unexc)}"
    assert max(unexc_cert_rates) == 0.0
    return {
        "name": "F2_unexcited_action_blind_pixels",
        "n_seeds": len(seeds),
        "mean_unexcited_bytes": float(np.mean(unexc_counts)),
        "mean_excited_bytes": float(np.mean(exc_counts)),
        "unexcited_fraction_of_frame": float(np.mean(unexc_counts)) / N_REAL_BYTES,
        "max_action_contrast_g_unexcited": float(max(max_g_unexc)),
        "unexcited_ripr_cert_rate": float(np.mean(unexc_cert_rates)),
        "unexcited_2d_ordering_recovery_rate": 0.0,
        "unexcited_mutual_info_bits": 0.0,
        "excited_2d_r2_mean": float(np.mean(exc_2d_r2)),
        "excited_2d_corr_mean": float(np.mean(exc_2d_corr)),
        "mechanism": (
            "Static background pixels outside the pusher+halo reach satisfy Delta I_k == 0 "
            "identically across all legal actions, yielding exact g(k) = 0, 0.0% RIPr "
            "admission, and 0.0% 2D ordering recovery (irreducible causal observability bound)."
        ),
    }


def run_f3_pool_exhaustion(seeds):
    """F3: Sequential camera re-scramblings pi_1 -> pi_2 -> pi_3 under tight B_core."""
    configs = (
        ("B_core_104", 104, (
            ("Strictly_Irreversible_Active", "Strictly_Irreversible_Active", False),
            ("Irreversible_Topology_Reversible_Gate", "Irreversible_Topology_Reversible_Gate", False),
        )),
        ("B_core_64", 64, (
            ("Strictly_Irreversible_Active", "Strictly_Irreversible_Active", False),
            ("Irreversible_Topology_Reversible_Gate", "Irreversible_Topology_Reversible_Gate", False),
        )),
        ("B_core_56_converse", 56, (
            ("Strictly_Irreversible_Active", "Strictly_Irreversible_Active", False),
            ("Ratchet_NoRetirement", "Irreversible_Topology_Reversible_Gate", False),
            ("Ratchet_WithPricedRetirement", "Irreversible_Topology_Reversible_Gate", True),
        )),
    )
    results = {}
    for label, b_cap, arms in configs:
        cfg = {
            "cam_seq": (0, 1, 2), "quiet_between": False,
            "with_decoys": False, "b_core": b_cap,
        }
        arm_out = {}
        for arm_name, pol, allow_ret in arms:
            rows = []
            for s in seeds:
                scheds = [make_phase_schedule(s, p + 30, n_req=PHASE_REQS) for p in range(3)]
                rows.append(run_policy_on_regime(
                    s, pol, cfg, scheds, use_ripr=True, allow_priced_retirement=allow_ret
                ))
            arm_out[arm_name] = {
                "b_core": b_cap,
                "phase1_joint_acc": float(np.mean([r["phase_joint_acc"][0] for r in rows])),
                "phase2_joint_acc": float(np.mean([r["phase_joint_acc"][1] for r in rows])),
                "phase3_joint_acc": float(np.mean([r["phase_joint_acc"][2] for r in rows])),
                "overall_joint_acc": float(np.mean([r["service_joint_acc"] for r in rows])),
                "phase2_adaptation_rate": float(np.mean([r["phase_adapted"][1] for r in rows])),
                "phase3_adaptation_rate": float(np.mean([r["phase_adapted"][2] for r in rows])),
                "overflow_seed_rate": float(np.mean([int(r["b_core_overflows"] > 0) for r in rows])),
                "mean_overflows": float(np.mean([r["b_core_overflows"] for r in rows])),
                "mean_peak_bits": float(np.mean([r["b_core_peak_bits"] for r in rows])),
                "mean_retired_dormant": float(np.mean([r["retired_dormant_count"] for r in rows])),
                "mean_net_payoff": float(np.mean([r["net_priced_payoff"] for r in rows])),
            }
        results[label] = arm_out

    return {
        "name": "F3_strictly_irreversible_pool_exhaustion",
        "n_seeds": len(seeds),
        "camera_sequence": ["pi_1", "pi_2", "pi_3"],
        "combinatorial_capacity_formula": "K_max = 1 + floor((B_core - C_active) / C_dormant)",
        "sweeps": results,
        "mechanism": (
            "Under sequential camera re-scramblings pi_1 -> pi_2 -> pi_3, Strictly_Irreversible_Active "
            "consumes C_active=48b per camera and exhausts B_core=104b (and 64b) with 0% adaptation "
            "on pi_3. Reversible dormancy extends capacity to K_max = 1 + floor((B_core-48)/8) "
            "(fitting all 3 at B_core=64b with 0 overflows), while at ultra-tight B_core=56b (K_max=2) "
            "priced LRU dormant-atlas retirement is strictly required to adapt to pi_3."
        ),
    }


def _agg_dict(rows, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def summarize_morphogenesis(morph_rows):
    """Aggregate W^(0) -> W^(1) -> W^(2) -> W^(3) morphogenesis ladder across seeds."""
    stages = ("native_unscrambled_2d", "hardcoded_2d_scrambled",
              "emergent_W0", "emergent_W1", "emergent_W2", "emergent_W3")
    ladder = {}
    for stg in stages:
        ladder[stg] = _agg_dict(
            [r[stg] for r in morph_rows],
            ("cross_scale_sign_accuracy", "all_same_axis_sign_accuracy",
             "cross_scale_mean_bin", "renew_axis_mean_bin", "cross_scale_bin_gap"),
        )
    geom = _agg_dict(
        [r["geometry_audit"] for r in morph_rows],
        ("n_real_excited", "n_real_unexcited", "real_excited_cert_rate",
         "real_unexcited_cert_rate", "tv_decoy_cert_count", "sm_decoy_cert_count",
         "decoy_refinement_rate", "emergent_2d_r2", "emergent_2d_corr",
         "emergent_spearman_axis1", "emergent_spearman_axis2"),
    )
    split_bits = {
        f"W{d}": {"mean": float(np.mean([r["split_ripr_bits"][d] for r in morph_rows])),
                  "min": float(np.min([r["split_ripr_bits"][d] for r in morph_rows]))}
        for d in (1, 2, 3)
    }
    return {
        "n_seeds": len(morph_rows),
        "certified_channels_mean": float(np.mean([r["certified_channels"] for r in morph_rows])),
        "discovery_probes_mean": float(np.mean([r["discovery_probes"] for r in morph_rows])),
        "split_ripr_bits": split_bits,
        "geometry_audit": geom,
        "cross_scale_ladder": ladder,
    }


def summarize_regime_policy(rows):
    keys = (
        "service_joint_acc", "service_phys_acc", "service_sign_acc",
        "cross_scale_sign_acc", "phase2_cross_scale_acc",
        "renewal_precision", "renewal_recall", "renewal_f1",
        "discovery_probes", "revisit_probes_phase3", "phase3_recalled",
        "service_probes", "collisions", "decoy_calcification_rate",
        "b_core_peak_bits", "b_core_mean_active_bits", "b_core_overflows",
        "false_swap_alarms", "net_priced_payoff",
    )
    agg = _agg_dict(rows, keys)
    all_lags = [lag for r in rows for lag in r["swap_lags"]]
    agg["mean_swap_lag"] = float(np.mean(all_lags)) if all_lags else None
    agg["total_overflows"] = int(sum(r["b_core_overflows"] for r in rows))
    agg["overflow_seeds"] = int(sum(1 for r in rows if r["b_core_overflows"] > 0))
    agg["phase_joint_acc_mean"] = [
        float(np.mean([r["phase_joint_acc"][p] for r in rows])) for p in range(N_PHASES)
    ]
    agg["phase_adapted_rate"] = [
        float(np.mean([r["phase_adapted"][p] for r in rows])) for p in range(N_PHASES)
    ]
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=N_SEEDS_DEFAULT)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = list(range(SEED_START, SEED_START + args.seeds))

    # 1. Morphogenesis Ladder & v4/F3 Cross-Scale Audit (Clean & Decoy)
    t_m0 = time.perf_counter()
    morph_clean = [run_morphogenesis_audit_seed(s, with_decoys=False) for s in seeds]
    morph_decoy = [run_morphogenesis_audit_seed(s, with_decoys=True) for s in seeds]
    t_morph = time.perf_counter() - t_m0

    # 2. Head-to-Head 4 Regimes x 4 Policies across all seeds
    t_r0 = time.perf_counter()
    regime_results = {}
    paired_tests = {}
    for reg_name, reg_cfg in REGIMES.items():
        per_pol = {pol: [] for pol in POLICIES}
        for s in seeds:
            scheds = [make_phase_schedule(s, p + (10 * len(regime_results)), n_req=PHASE_REQS)
                      for p in range(N_PHASES)]
            for pol in POLICIES:
                per_pol[pol].append(run_policy_on_regime(s, pol, reg_cfg, scheds, use_ripr=True))
        regime_results[reg_name] = {
            "config": reg_cfg,
            "policies": {pol: summarize_regime_policy(per_pol[pol]) for pol in POLICIES},
            "per_seed": {
                pol: [{k: r[k] for k in (
                    "service_joint_acc", "cross_scale_sign_acc", "phase2_cross_scale_acc",
                    "renewal_f1", "discovery_probes", "revisit_probes_phase3",
                    "service_probes", "b_core_overflows",
                    "decoy_calcification_rate", "net_priced_payoff",
                )} for r in per_pol[pol]] for pol in POLICIES
            },
        }
        # Exact paired sign tests: Two-Speed Ratchet vs each of the 3 rivals
        rat = per_pol["Irreversible_Topology_Reversible_Gate"]
        pt = {}
        for rival in ("Hardcoded_2D_Quadtree", "Fully_Reversible_TearDown",
                      "Strictly_Irreversible_Active"):
            rv = per_pol[rival]
            pt[f"Ratchet_vs_{rival}"] = {
                "service_joint_acc": exact_paired_sign_test(
                    [x["service_joint_acc"] for x in rat],
                    [x["service_joint_acc"] for x in rv],
                ),
                "net_priced_payoff": exact_paired_sign_test(
                    [x["net_priced_payoff"] for x in rat],
                    [x["net_priced_payoff"] for x in rv],
                ),
                "fewer_discovery_probes": exact_paired_sign_test(
                    [-x["discovery_probes"] for x in rat],
                    [-x["discovery_probes"] for x in rv],
                ),
                "fewer_revisit_probes_phase3": exact_paired_sign_test(
                    [-x["revisit_probes_phase3"] for x in rat],
                    [-x["revisit_probes_phase3"] for x in rv],
                ),
                "fewer_b_core_overflows": exact_paired_sign_test(
                    [-x["b_core_overflows"] for x in rat],
                    [-x["b_core_overflows"] for x in rv],
                ),
                "phase2_cross_scale_acc": exact_paired_sign_test(
                    [x["phase2_cross_scale_acc"] for x in rat],
                    [x["phase2_cross_scale_acc"] for x in rv],
                ),
                "fewer_service_probes": exact_paired_sign_test(
                    [-x["service_probes"] for x in rat],
                    [-x["service_probes"] for x in rv],
                ),
            }
        paired_tests[reg_name] = pt
    t_regimes = time.perf_counter() - t_r0

    # 3. Three Mandatory Honest Failures (failures.json)
    t_f0 = time.perf_counter()
    r2_ratchet_rows = regime_results["R2_scrambled_plus_decoys"]["per_seed"][
        "Irreversible_Topology_Reversible_Gate"
    ]
    failures = {
        "F1_premature_irreversible_calcification": run_f1_premature_calcification(
            seeds, morph_decoy, r2_ratchet_rows
        ),
        "F2_unexcited_action_blind_pixels": run_f2_unexcited_action_blind(seeds, morph_clean),
        "F3_strictly_irreversible_pool_exhaustion": run_f3_pool_exhaustion(seeds),
    }
    t_fail = time.perf_counter() - t_f0
    total_runtime = time.perf_counter() - t0

    # Strict disconnected decoy zero-displacement & pusher-sweep overlap assertions
    assert DISCONNECTED_STATS["substep_checks"] > 0
    assert DISCONNECTED_STATS["pusher_decoy_overlaps"] > 0, (
        "Pusher never swept through disconnected decoy!"
    )
    assert DISCONNECTED_STATS["max_disp"] == 0.0, (
        f"Disconnected decoy moved: {DISCONNECTED_STATS['max_disp']}"
    )

    summary = {
        "config": {
            "pymunk_version": pymunk.version,
            "numpy_version": np.__version__,
            "seeds": [seeds[0], seeds[-1]],
            "n_seeds": len(seeds),
            "image_shape": [IMG_SIZE, IMG_SIZE, 3],
            "n_real_bytes": N_REAL_BYTES,
            "n_tv_decoys": N_TV_DECOYS,
            "n_sm_decoys": N_SM_DECOYS,
            "phase_requests": PHASE_REQS,
            "n_phases": N_PHASES,
            "t_est": T_EST,
            "t_cert": T_CERT,
            "t_recall": T_RECALL,
            "b_core_std": B_CORE_STD,
            "b_core_tight": B_CORE_TIGHT,
            "c_active_bits": C_ACTIVE_BITS,
            "c_dormant_bits": C_DORMANT_BITS,
            "price_ratio": f"{P_NUM}/{P_DEN}",
            "zero_gt_leaked": True,
        },
        "ripr_audit": RIPR_GATES["audit"],
        "disconnected_control": {
            "body_type": "STATIC",
            "sensor": True,
            "reindexed": True,
            "substep_checks": DISCONNECTED_STATS["substep_checks"],
            "pusher_decoy_overlaps": DISCONNECTED_STATS["pusher_decoy_overlaps"],
            "max_disconnected_disp": DISCONNECTED_STATS["max_disp"],
        },
        "morphogenesis_clean": summarize_morphogenesis(morph_clean),
        "morphogenesis_decoy": summarize_morphogenesis(morph_decoy),
        "regimes": regime_results,
        "paired_sign_tests": paired_tests,
        "runtime_sec": {
            "morphogenesis_audit": round(t_morph, 3),
            "regimes_4x4": round(t_regimes, 3),
            "failures_F1_F2_F3": round(t_fail, 3),
            "total": round(total_runtime, 3),
        },
    }

    if not args.no_write:
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (OUT_DIR / "failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")

    # Crisp verification printout
    print(f"=== Wave 38 E1 Scrambled-Camera Emergent Topology ({len(seeds)} seeds, {total_runtime:.2f}s) ===")
    dc = summary["disconnected_control"]
    print(f"Disconnected STATIC+sensor: checks={dc['substep_checks']} overlaps={dc['pusher_decoy_overlaps']} max_disp={dc['max_disconnected_disp']}")
    md = summary["morphogenesis_decoy"]
    lad = md["cross_scale_ladder"]
    gm = md["geometry_audit"]
    print(
        f"Morphogenesis (Decoy): DecoyRef={100*gm['decoy_refinement_rate']['mean']:.2f}% "
        f"(TV={gm['tv_decoy_cert_count']['mean']:.2f}, SM={gm['sm_decoy_cert_count']['mean']:.2f}) | "
        f"2D_R2={gm['emergent_2d_r2']['mean']:.4f} (r={gm['emergent_2d_corr']['mean']:.4f}) | "
        f"CrossScale: Nat={100*lad['native_unscrambled_2d']['cross_scale_sign_accuracy']['mean']:.1f}% "
        f"HC_Scr={100*lad['hardcoded_2d_scrambled']['cross_scale_sign_accuracy']['mean']:.1f}% "
        f"W0={100*lad['emergent_W0']['cross_scale_sign_accuracy']['mean']:.1f}% "
        f"W1={100*lad['emergent_W1']['cross_scale_sign_accuracy']['mean']:.1f}% "
        f"W2={100*lad['emergent_W2']['cross_scale_sign_accuracy']['mean']:.1f}% "
        f"W3={100*lad['emergent_W3']['cross_scale_sign_accuracy']['mean']:.1f}%"
    )
    for rname, rdata in regime_results.items():
        print(f"--- {rname} (B_core={rdata['config']['b_core']}) ---")
        for pol in POLICIES:
            p = rdata["policies"][pol]
            print(
                f"  {pol:38s} | Srv={100*p['service_joint_acc']['mean']:5.1f}% "
                f"| CS={100*p['cross_scale_sign_acc']['mean']:5.1f}% "
                f"| F1={p['renewal_f1']['mean']:.3f} "
                f"| Prb={p['discovery_probes']['mean']:5.1f} (P3={p['revisit_probes_phase3']['mean']:5.1f}) "
                f"| Dec={100*p['decoy_calcification_rate']['mean']:4.1f}% "
                f"| Ovf={p['total_overflows']:2d} "
                f"| Pay={p['net_priced_payoff']['mean']:7.2f}"
            )
    f1 = failures["F1_premature_irreversible_calcification"]
    f2 = failures["F2_unexcited_action_blind_pixels"]
    f3 = failures["F3_strictly_irreversible_pool_exhaustion"]["sweeps"]
    print(
        f"Failures: F1_decoy_calc={100*f1['premature_uncertified']['total_decoy_calcified_rate']['mean']:.1f}% "
        f"(SM={100*f1['premature_uncertified']['sm_calcified_rate']['mean']:.1f}%) srv={100*f1['premature_uncertified']['service_joint_acc']['mean']:.1f}% "
        f"vs RIPr={100*f1['ripr_gated_ratchet']['total_decoy_calcified_rate']['mean']:.1f}% srv={100*f1['ripr_gated_ratchet']['service_joint_acc']['mean']:.1f}% | "
        f"F2_unexc={f2['mean_unexcited_bytes']:.0f}B max_g={f2['max_action_contrast_g_unexcited']} rec=0.0% | "
        f"F3_B104_P3_adapt: Strict={100*f3['B_core_104']['Strictly_Irreversible_Active']['phase3_adaptation_rate']:.0f}% "
        f"vs Ratchet={100*f3['B_core_104']['Irreversible_Topology_Reversible_Gate']['phase3_adaptation_rate']:.0f}% | "
        f"F3_B56_P3_adapt: NoRet={100*f3['B_core_56_converse']['Ratchet_NoRetirement']['phase3_adaptation_rate']:.0f}% "
        f"vs Retire={100*f3['B_core_56_converse']['Ratchet_WithPricedRetirement']['phase3_adaptation_rate']:.0f}%"
    )


if __name__ == "__main__":
    main()
