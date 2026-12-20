"""OCCAM v3 Meta-Maintained Theory Tower Kernel (pure Python stdlib, <= 320 lines).
Unifies: FlatBitPool(B_core, D_out) for object tower (L0..L3, D_res) + 5 Meta policies;
hierarchical finite damping (b_topo >> b_act > 0) + v1 priced handover C_join;
Axiom-locked Convex-Hull RIPr + exact-int R-guard + outward-rounded integer PaidReferee;
Meta-Self-Freezing (48b -> 8b reflex + 16b R-guard) and atomic R-peel-back.
"""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import math
UNIT, SCALE, LN2 = 1 << 64, 1 << 20, math.log(2.0)
P_BITS, P_UNIT, P_FIX, P_GRID = 12, 1 << 12, 1 << 48, 16
META_POLICIES = ("LEVEL_DISPATCH", "PROMOTE_TAKEOVER", "FREEZE_THAW", "DAMPED_RETIRE", "DPI_AUDIT")
def _exp_table(up):
    root = 2 * P_FIX
    for _ in range(P_BITS): v = root * P_FIX; root = (math.isqrt(v - 1) + 1) if up else math.isqrt(v)
    tbl = [P_FIX]
    for _ in range(P_UNIT - 1): tbl.append((tbl[-1] * root + (P_FIX - 1 if up else 0)) // P_FIX)
    return tuple(tbl)
UP, DOWN = _exp_table(True), _exp_table(False)
def lower_log(n, d):
    if n <= 0 or d <= 0: raise ValueError("positive_int_required")
    k = n.bit_length() - d.bit_length(); v = (n << max(0, -k)) * P_FIX // (d << max(0, k))
    if v < P_FIX: k -= 1; v = (n << max(0, -k)) * P_FIX // (d << max(0, k))
    return k * P_UNIT + bisect_right(UP, v) - 1
def upper_antilog(m):
    if m < 0: raise ValueError("nonneg_m_required")
    k, j = divmod(-m, P_UNIT); return min(P_FIX, ((UP[j] - 1) >> (-k)) + 1)
def log_mixture(logs):
    alive = [x for x in logs if x is not None]
    if not alive: return None
    top, mass = max(alive), 0
    for x in alive: k, j = divmod(x - top, P_UNIT); mass += DOWN[j] >> (-k)
    return None if mass <= 0 else top + lower_log(mass, P_FIX * len(logs))
class PaidReferee:
    """Outward-rounded integer single-path martingale (2^(1/4096) via 12 isqrt, zero float)."""
    def __init__(self, h_played=5, active_num=5, active_den=8, level=512, q_den=1):
        self.h, self.a_num, self.a_den, self.level, self.q_den = int(h_played), int(active_num), int(active_den), int(level), int(q_den)
        self.logs, self.observed_active, self.eligible, self.activated = [0] * P_GRID, 0, 0, 0
    def observe(self, active, charge_num):
        assert isinstance(charge_num, int) and charge_num >= 0
        self.eligible += 1
        if active: self.activated += 1; self.observed_active += charge_num
        else: z = upper_antilog((charge_num * P_UNIT) // (self.q_den * self.h))
        for j, cur in enumerate(self.logs, 1):
            if cur is None: continue
            n, d = (j * self.a_den, P_GRID * self.a_num) if active else ((P_GRID * P_FIX - j * z) * self.a_den, P_GRID * P_FIX * (self.a_den - self.a_num))
            self.logs[j - 1] = (cur + lower_log(n, d)) if n > 0 else None
    def floor(self):
        lm = log_mixture(self.logs)
        return Fraction(0) if lm is None else Fraction(max(0, lm + lower_log(1, self.level)) * self.h, P_UNIT)
    def played_lower_bound(self): return self.floor() - Fraction(self.observed_active, self.q_den)
    def is_certified(self, extra_cost=Fraction(0)): return self.played_lower_bound() > Fraction(extra_cost)

def bits_to_wealth(bits):
    if bits <= 0.0: return UNIT
    lo = math.floor(bits); frac = bits - lo
    return (UNIT << lo) if frac == 0.0 else (math.ceil(math.nextafter(2.0 ** frac, math.inf) * UNIT) << lo)
def _waterfill(q_row, a_row):
    if 1.0 - sum(q_row) <= 1e-15:
        cs = [q / a for q, a in zip(q_row, a_row) if a > 0.0]; return list(q_row), (min(cs) if cs else 0.0)
    pos = sorted((q / a, q, a) for q, a in zip(q_row, a_row) if a > 0.0)
    if not pos: return list(q_row), 0.0
    rem_q, acc_a, c = sum(q_row), 0.0, 0.0
    for idx, (_, q, a) in enumerate(pos):
        acc_a += a; rem_q -= q; nxt = pos[idx + 1][0] if idx + 1 < len(pos) else math.inf
        if acc_a * nxt + rem_q >= 1.0 - 1e-15: c = max(0.0, (1.0 - rem_q) / acc_a); break
    return [max(q, c * a) for q, a in zip(q_row, a_row)], c
def _solve_lin(mat, rhs):
    n = len(rhs); M = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; piv = M[i][i]
        if abs(piv) < 1e-18: return None
        M[i] = [v / piv for v in M[i]]
        for r in range(n):
            if r != i: f = M[r][i]; M[r] = [M[r][j] - f * M[i][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]
@dataclass
class RIPrResult:
    b_bits: float; dual_bits: float; e_mat: list; e_bot: list; gap_bits: float; theta: list
def coarsen_channel(mat, pi, n_coarse):
    out = [[0.0] * n_coarse for _ in range(len(mat))]
    for m, row in enumerate(mat):
        for y, val in enumerate(row): out[m][pi[y]] += val
    return out
def solve_ripr(q, lam, rivals=(), include_indep=True, tol=1e-10, max_iter=180):
    """Exact Waterfill-Newton Convex-Hull RIPr B_lambda(q; conv(A)) + floor e_bot."""
    M, Y = len(q), len(q[0]); f = [max(0.0, 1.0 - sum(row)) for row in q]
    ext = ([[[1.0 if y == y0 else 0.0 for y in range(Y)] for _ in range(M)] for y0 in range(Y)] if include_indep else []) + list(rivals)
    K = len(ext); th = [1.0 / K] * K
    def _dual(em):
        eb, val = [min(r) for r in em], 0.0
        for m, lm in enumerate(lam):
            if any(qmy > 0.0 and em[m][y] <= 0.0 for y, qmy in enumerate(q[m])) or (f[m] > 1e-15 and eb[m] <= 0.0): return -math.inf, eb
            val += lm * (sum(qmy * math.log2(em[m][y]) for y, qmy in enumerate(q[m]) if qmy > 0.0) + (f[m] * math.log2(eb[m]) if f[m] > 1e-15 else 0.0))
        return val, eb
    def _eval(t):
        A = [[sum(t[k] * ext[k][m][y] for k in range(K)) for y in range(Y)] for m in range(M)]
        W, cs = zip(*[_waterfill(q[m], A[m]) for m in range(M)])
        pr = math.inf if any(w > 0.0 and a <= 0.0 for m in range(M) for w, a in zip(W[m], A[m])) else max(0.0, sum(lam[m] * w * math.log2(w / a) for m in range(M) for w, a in zip(W[m], A[m]) if w > 0.0))
        er = [[(W[m][y] / A[m][y]) if A[m][y] > 0.0 else (cs[m] if f[m] > 1e-15 else 0.0) for y in range(Y)] for m in range(M)]
        return pr, A, list(W), list(cs), er, [sum(lam[m] * ext[k][m][y] * er[m][y] for m in range(M) for y in range(Y)) for k in range(K)]
    pr, A, W, cs, er, g = _eval(th)
    if math.isinf(pr): ei = [[1e6 if q[m][y] > 0.0 else 0.0 for y in range(Y)] for m in range(M)]; return RIPrResult(math.inf, math.inf, ei, [min(r) for r in ei], 0.0, th)
    best_d, best_e, best_eb = 0.0, [[1.0] * Y for _ in range(M)], [1.0] * M
    for _ in range(max_iter):
        z = max(1.0, max(g)); en = [[v / z for v in row] for row in er]; dv_v, eb = _dual(en)
        if dv_v > best_d: best_d, best_e, best_eb = dv_v, en, eb
        if pr <= 1e-12 or (pr - best_d) <= tol: break
        gbar = sum(th[k] * g[k] for k in range(K))
        act = [k for k in range(K) if th[k] > 1e-13 or g[k] > gbar + 1e-12]; r = len(act)
        H = [[(1e-9 if i == j else 0.0) for j in range(r)] for i in range(r)]
        for m, lm in enumerate(lam):
            pa, pv = 0.0, [0.0] * r
            for y in range(Y):
                if W[m][y] > q[m][y] + 1e-14 and A[m][y] > 0.0:
                    pa += A[m][y]
                    for i, ki in enumerate(act): pv[i] += ext[ki][m][y]
                elif q[m][y] > 0.0 and A[m][y] > 0.0:
                    wgt = lm * q[m][y] / (A[m][y] * A[m][y])
                    for i, ki in enumerate(act):
                        if (vi := ext[ki][m][y]):
                            for j in range(i, r): H[i][j] += wgt * vi * ext[act[j]][m][y]
            if pa > 1e-15 and cs[m] > 0.0:
                wgt = lm * cs[m] / pa
                for i in range(r):
                    for j in range(i, r): H[i][j] += wgt * pv[i] * pv[j]
        for i in range(r):
            for j in range(i): H[i][j] = H[j][i]
        sol = _solve_lin([H[i] + [1.0] for i in range(r)] + [[1.0] * r + [0.0]], [g[ki] for ki in act] + [0.0])
        dv = [0.0] * K
        if sol is not None:
            for i, ki in enumerate(act): dv[ki] = 0.0 if (th[ki] <= 1e-13 and sol[i] < 0.0) else sol[i]
        dg, ok = sum(-g[k] * dv[k] for k in range(K)), False
        if dg < -1e-15:
            alp = min([1.0] + [-th[k] / dv[k] for k in range(K) if dv[k] < -1e-15])
            for _ in range(24):
                t2 = [max(0.0, th[k] + alp * dv[k]) for k in range(K)]; s = sum(t2)
                if s > 0.0:
                    t2 = [x / s for x in t2]; pr2, A2, W2, cs2, er2, g2 = _eval(t2)
                    if pr2 <= pr + 1e-4 * alp * dg / LN2: th, pr, A, W, cs, er, g, ok = t2, pr2, A2, W2, cs2, er2, g2, True; break
                alp *= 0.5
        if not ok:
            t2 = [th[k] * max(0.0, g[k]) for k in range(K)]; s = sum(t2); th = [x / s for x in t2] if s > 0.0 else list(th); pr, A, W, cs, er, g = _eval(th)
    if pr <= 1e-11 or best_d <= 0.0: return RIPrResult(0.0, 0.0, [[1.0] * Y for _ in range(M)], [1.0] * M, 0.0, th)
    zc = max(sum(lam[m] * ext[k][m][y] * best_e[m][y] for m in range(M) for y in range(Y)) for k in range(K))
    if zc > 1.0: best_e = [[v / (zc * (1.0 + 1e-13)) for v in row] for row in best_e]; best_d, best_eb = _dual(best_e)
    return RIPrResult(pr, max(0.0, best_d), best_e, best_eb, max(0.0, pr - best_d), th)
def dpi_chain_audit(q_fine, lam, pi, n_coarse, rivals_fine=(), include_indep=True):
    """Verify cross-level DPI monotonicity B_lam(fine) >= B_lam(coarse) & KL chain rule."""
    rf = solve_ripr(q_fine, lam, rivals_fine, include_indep=include_indep, tol=1e-11, max_iter=240)
    rc = solve_ripr(coarsen_channel(q_fine, pi, n_coarse), lam, [coarsen_channel(r, pi, n_coarse) for r in rivals_fine], include_indep=include_indep, tol=1e-11, max_iter=240)
    M, Y = len(q_fine), len(q_fine[0])
    ext = ([[[1.0 if y == y0 else 0.0 for y in range(Y)] for _ in range(M)] for y0 in range(Y)] if include_indep else []) + list(rivals_fine)
    Af = [[sum(rf.theta[k] * ext[k][m][y] for k in range(len(ext))) for y in range(Y)] for m in range(M)]
    Wf = [_waterfill(q_fine[m], Af[m])[0] for m in range(M)]
    Wb, Ab = coarsen_channel(Wf, pi, n_coarse), coarsen_channel(Af, pi, n_coarse)
    kl_bar = max(0.0, sum(lam[m] * w * math.log2(w / a) for m in range(M) for w, a in zip(Wb[m], Ab[m]) if w > 1e-15))
    d_split = sum(lam[m] * w * math.log2((w / Wb[m][pi[y]]) / (Af[m][y] / Ab[m][pi[y]])) for m in range(M) for y, w in enumerate(Wf[m]) if w > 1e-15)
    d_proj, d_b = kl_bar - rc.b_bits, rf.b_bits - rc.b_bits
    return {"ok": (d_b >= -1e-9) and (abs(d_b - (d_split + d_proj)) <= 1e-6), "b_coarse": rc.b_bits, "b_fine": rf.b_bits, "delta_b": d_b, "delta_split": max(0.0, d_split), "delta_proj": max(0.0, d_proj), "chain_err": abs(d_b - (d_split + d_proj))}
class AxiomReferee:
    """Immutable Axiom-locked Referee: Convex-Hull RIPr + exact-int R-guard + direct endpoint audit."""
    def __init__(self, refute_bits=6.0, gamma=0.85, eps_endpoint=0.10):
        self._refute_bits, self._gamma, self._eps = float(refute_bits), float(gamma), float(eps_endpoint)
        self._models, self._prices, self._W, self._KW, self._R, self._KR, self._epochs = {}, {}, {}, {}, {}, {}, {}
    @property
    def eps_endpoint(self): return self._eps
    def attempt_meta_edit(self, **kwargs): raise PermissionError("AxiomReferee is immutable by Meta")
    def _q(self, v): return max(1, math.floor(((1.0 - self._gamma) + self._gamma * float(v)) * SCALE))
    def register_channel(self, rid, q, price_bits, lam, rivals=()):
        res = solve_ripr(q, lam, rivals, True); ei = [[self._q(v) for v in row] for row in res.e_mat]
        self._models[rid] = (res, ei, [min(row) for row in ei]); self._prices[rid] = float(price_bits); self._epochs.setdefault(rid, 0); return res
    def _upd(self, st, cnt, rid, mult):
        k = cnt.get(rid, 0) + 1; cnt[rid] = k; st[rid] = ((st.get(rid, 0) + UNIT // (k * (k + 1))) * mult) // SCALE; return st[rid]
    def observe_channel(self, rid, m, y):
        _, ei, ebi = self._models[rid]; return self._upd(self._W, self._KW, rid, ebi[m] if y is None else ei[m][y])
    def observe_refute(self, rid, p_pred, p_alt=0.5):
        return self._upd(self._R, self._KR, rid, self._q(min(16.0, float(p_alt) / max(1e-9, float(p_pred)))))
    def is_certified(self, rid): return self._W.get(rid, 0) > bits_to_wealth(self._prices[rid]) * ((self._epochs.get(rid, 0) + 1) ** 2)
    def is_refuted(self, rid): return self._R.get(rid, 0) >= bits_to_wealth(self._refute_bits) * ((self._epochs.get(rid, 0) + 1) ** 2)
    def reset_channel(self, rid): self._W[rid] = self._KW[rid] = 0
    def reset_refute(self, rid): self._R[rid] = self._KR[rid] = 0
    def mark_evicted(self, rid): self._epochs[rid] = self._epochs.get(rid, 0) + 1; self._W[rid] = self._KW[rid] = self._R[rid] = self._KR[rid] = 0
    def audit_endpoint_chain(self, leaf_root_errs, promoted_root_err):
        worst = max([float(promoted_root_err)] + [float(e) for e in leaf_root_errs]); return (worst <= self._eps + 1e-12), worst
def _reachable(roots, adv):
    seen, q, arcs = set(roots), list(roots), []
    while q:
        u = q.pop()
        for x, v, w in adv(u):
            arcs.append((u, x, v, w))
            if v not in seen: seen.add(v); q.append(v)
    return seen, arcs
def compile_handover(initial, edges, cut=None, fee=None, extra_rate=Fraction(0)):
    """Exact Fraction v1 priced handover: Karp r*, suffix D_r, C_join & clipped observer."""
    cut, fee, out = cut or {p: (Fraction(0), Fraction(0)) for p in initial}, fee or {}, defaultdict(list)
    for u, x, v, w in edges: out[u].append((x, v, Fraction(w)))
    p_nodes, p_edges = _reachable([(p, q) for p in initial for q in initial],
        lambda pq: ((x, (a, b), w1 - w2 + 2 * Fraction(fee.get(x, 0))) for x, a, w1 in out[pq[0]] for y, b, w2 in out[pq[1]] if x == y))
    n = len(p_nodes); dp = [{v: Fraction(0) for v in p_nodes}]
    for _ in range(n):
        cur = {}
        for u, _, v, w in p_edges:
            if u in dp[-1] and (v not in cur or dp[-1][u] + w > cur[v]): cur[v] = dp[-1][u] + w
        dp.append(cur)
    lam = Fraction(0) if not dp[n] else max(Fraction(0), max(min((fn - dp[k][v]) / (n - k) for k in range(n) if v in dp[k]) for v, fn in dp[n].items()))
    r_use, d = lam / 2 + Fraction(extra_rate), {u: Fraction(0) for u in p_nodes}
    for _ in range(n + 1):
        nxt, chg = dict(d), False
        for u, _, v, a in p_edges:
            if (cand := a - 2 * r_use + d[v]) > nxt[u]: nxt[u] = cand; chg = True
        d = nxt
        if not chg: break
    else: raise ValueError("positive_paired_cycle")
    c_join = max(Fraction(0), max(cut[p][0] - cut[q][1] + d[(p, q)] for p in initial for q in initial) / 2)
    d_max = max(d.values()) if d else Fraction(0)
    origin = tuple(sorted((p, max(-d_max, Fraction(cut[p][0]) - c_join)) for p in initial))
    def _adv(st):
        by_x = defaultdict(dict)
        for p, ell in st:
            for x, q, w in out[p]:
                cand = ell + w + Fraction(fee.get(x, 0)) - r_use
                if q not in by_x[x] or cand > by_x[x][q]: by_x[x][q] = cand
        for x, vals in by_x.items():
            y = max(vals.values()); yield x, tuple(sorted((q, max(v - y, -d_max)) for q, v in vals.items())), y
    modes, trans = _reachable([origin], _adv)
    return {"r_star": lam / 2, "rate": r_use, "c_join": c_join, "d_max": d_max, "origin": origin, "machine": {(m, x): (nm, y) for m, x, nm, y in trans}, "n_modes": len(modes)}
@dataclass
class PoolRecord:
    rid: str; bits: int; kind: str = "object"; level: int = 0; mode: str = "active"
    reuse_u: float = 0.0; pending: list = field(default_factory=list); payload: object = None
@dataclass
class EditResult:
    ok: bool; op: str; reason: str; details: dict = field(default_factory=dict)
class FlatBitPool:
    """Unified untyped bit pool for object tower nodes + meta policies with sync outlet D_out."""
    def __init__(self, b_core, d_out):
        self.b_core, self.d_out, self.records, self.tick = int(b_core), int(d_out), {}, 0
        self.peak_bits, self.overflows, self.total_evicted_bits, self.audit_ok = 0, 0, 0, True
    @property
    def used_bits(self): return sum(r.bits for r in self.records.values())
    @property
    def free_bits(self): return self.b_core - self.used_bits
    def can_commit(self, add_recs=(), evict_ids=(), deferred_evict_ids=()):
        if deferred_evict_ids: return False, "deferred_deletion_rejected"
        ev = set(evict_ids)
        if any(e not in self.records for e in ev): return False, "missing_evict_id"
        aids = [r.rid for r in add_recs]
        if len(aids) != len(set(aids)) or any(rid in self.records and rid not in ev for rid in aids): return False, "duplicate_rid"
        ev_b, add_b = sum(self.records[e].bits for e in ev), sum(r.bits for r in add_recs)
        if ev_b > self.d_out: return False, "outlet_exceeded"
        return (True, "ok") if (self.used_bits - ev_b + add_b <= self.b_core) else (False, "capacity_exceeded")
    def commit(self, add_recs=(), evict_ids=(), deferred_evict_ids=()):
        ok, why = self.can_commit(add_recs, evict_ids, deferred_evict_ids)
        if not ok:
            if why == "capacity_exceeded": self.overflows += 1
            return False, why
        before, ev = self.used_bits, set(evict_ids); ev_b, add_b = sum(self.records[e].bits for e in ev), sum(r.bits for r in add_recs)
        for e in ev: del self.records[e]
        for r in add_recs: self.records[r.rid] = r
        self.tick += 1; self.total_evicted_bits += ev_b; self.peak_bits = max(self.peak_bits, self.used_bits)
        self.audit_ok = self.audit_ok and (self.used_bits == before - ev_b + add_b) and (self.used_bits <= self.b_core)
        return True, "ok"
class LedgerJ:
    """Unified Ledger J(C; D) with hierarchical finite damping b_topo >> b_act > 0."""
    def __init__(self, c=0.5, a=1.0, b_act=0.25, b_topo=6.0): self.c, self.a, self.b_act, self.b_topo = float(c), float(a), float(b_act), float(b_topo)
    def zone_act(self, reuse_u, active=False): return ("ACTIVATE", True) if reuse_u > self.c + self.a else (("PARK", False) if reuse_u < self.c - self.b_act else ("HYSTERESIS", bool(active)))
    def zone_topo(self, reuse_u, stored=False, shadow_price=0.0):
        c_eff = self.c + float(shadow_price)
        if reuse_u > c_eff + self.a: return "BUILD", True
        if math.isinf(self.b_topo): return ("HYSTERESIS" if stored else "ABSENT"), bool(stored)
        return ("RETIRE", False) if (reuse_u + self.b_topo < c_eff) else ("HYSTERESIS", bool(stored))
class MetaTowerKernel:
    """Object Theory Tower + 5 Meta Policies competing in ONE FlatBitPool under AxiomReferee."""
    def __init__(self, pool, ledger, referee, dispatch_bits=48, aux_meta_bits=2, base_l0_bits=6, dres_bits=6):
        self.pool, self.ledger, self.referee = pool, ledger, referee
        init = [PoolRecord("obj:L0", base_l0_bits, "object", 0, "active", 99.0), PoolRecord("obj:D_res", dres_bits, "object", 0, "active", 99.0, payload=[]),
                PoolRecord("meta:LEVEL_DISPATCH", dispatch_bits, "meta", 0, "plastic", 0.0)] + [PoolRecord(f"meta:{p}", aux_meta_bits, "meta", 0, "active", 99.0) for p in META_POLICIES[1:]]
        ok, why = self.pool.commit(init)
        if not ok: raise RuntimeError(f"kernel_init_failed:{why}")
    def freeze_meta(self, rid, reflex_payload, reuse_u, paid_ref, reflex_bits=8, rguard_bits=16):
        if rid not in self.pool.records or self.pool.records[rid].mode != "plastic": return EditResult(False, "FREEZE_THAW", "not_plastic")
        if reuse_u <= self.ledger.c + self.ledger.a: return EditResult(False, "FREEZE_THAW", "ledger_rejected")
        if not paid_ref.is_certified(): return EditResult(False, "FREEZE_THAW", "paid_referee_uncertified")
        ok, why = self.pool.commit([PoolRecord(rid, reflex_bits, "meta", 0, "frozen", reuse_u, payload=reflex_payload), PoolRecord(f"{rid}:RGUARD", rguard_bits, "meta", 0, "guard", reuse_u)], [rid])
        if ok: self.referee.reset_refute(rid)
        return EditResult(ok, "FREEZE_THAW", why, {"used_bits": self.pool.used_bits, "paid_lb": float(paid_ref.played_lower_bound())})
    def thaw_meta(self, rid, plastic_bits=48, payload=None):
        if rid not in self.pool.records or self.pool.records[rid].mode != "frozen": return EditResult(False, "FREEZE_THAW", "not_frozen")
        if not self.referee.is_refuted(rid): return EditResult(False, "FREEZE_THAW", "not_refuted")
        ok, why = self.pool.commit([PoolRecord(rid, plastic_bits, "meta", 0, "plastic", 0.0, payload=payload)], [rid, f"{rid}:RGUARD"])
        if ok: self.referee.mark_evicted(rid)
        return EditResult(ok, "FREEZE_THAW", why, {"used_bits": self.pool.used_bits})
    def promote_takeover(self, new_rec, evict_ids, leaf_root_errs, promoted_root_err, dpi_ok=True):
        if not dpi_ok: return EditResult(False, "DPI_AUDIT", "dpi_violation")
        ep_ok, worst = self.referee.audit_endpoint_chain(leaf_root_errs, promoted_root_err)
        if not ep_ok: return EditResult(False, "DPI_AUDIT", "endpoint_nontransitivity_blocked", {"worst_err": worst, "eps": self.referee.eps_endpoint})
        pend = [x for eid in evict_ids if eid in self.pool.records for x in self.pool.records[eid].pending]; new_rec.pending = list(new_rec.pending) + pend
        ok, why = self.pool.commit([new_rec], evict_ids)
        return EditResult(ok, "PROMOTE_TAKEOVER", why, {"handed_pending": len(pend), "used_bits": self.pool.used_bits})
    def peel_back_upper(self, upper_rid, fallback_recs=(), extra_evict=()):
        if upper_rid not in self.pool.records or not self.referee.is_refuted(upper_rid): return EditResult(False, "FREEZE_THAW", "upper_not_refuted")
        ev = [upper_rid] + [e for e in extra_evict if e in self.pool.records and e != upper_rid]
        pend = [x for eid in ev for x in self.pool.records[eid].pending]
        if fallback_recs: fallback_recs[0].pending = list(fallback_recs[0].pending) + pend
        else: self.pool.records["obj:D_res"].pending.extend(pend)
        ok, why = self.pool.commit(list(fallback_recs), ev)
        if ok: self.referee.mark_evicted(upper_rid)
        return EditResult(ok, "FREEZE_THAW", why, {"preserved_pending": len(pend), "used_bits": self.pool.used_bits})
    def damped_retire(self, rid, shadow_price, handover_price=Fraction(0)):
        if rid not in self.pool.records: return EditResult(False, "DAMPED_RETIRE", "missing_rid")
        rec = self.pool.records[rid]
        z, keep = self.ledger.zone_topo(rec.reuse_u, stored=True, shadow_price=shadow_price - float(handover_price))
        if keep: return EditResult(False, "DAMPED_RETIRE", f"damped_blocked:{z}", {"b_topo": self.ledger.b_topo, "reuse_u": rec.reuse_u})
        ok, why = self.pool.commit([], [rid])
        return EditResult(ok, "DAMPED_RETIRE", why, {"retired": rid, "c_join": str(handover_price), "used_bits": self.pool.used_bits})
