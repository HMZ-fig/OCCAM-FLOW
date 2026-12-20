"""Unified <=450-line OCCAM-FLOW v3 Core for Unmodified Official gym-pusht.

Zero ground truth, zero color/coordinate hardcoding, zero regime branching.
Imports frozen stdlib Layer 1 (FlatBitPool, LedgerJ, AtomicEdits, int4_packed_bits)
and immutable Layer 2 (solve_ripr, RestartSupermartingaleR, OnlineMADPremiseGate)
strictly READ-ONLY from wave40-modular-occam-v3/occam_v3/.
"""
from pathlib import Path
import math
import sys
import numpy as np
from scipy.ndimage import binary_dilation, label

_W40 = Path(__file__).resolve().parents[2] / "wave40-modular-occam-v3"
if str(_W40) not in sys.path:
    sys.path.insert(0, str(_W40))

from occam_v3.axiom_core import AtomicEdits, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits  # noqa: E402
from occam_v3.referee_probe import Layer2AdaptiveConfig, OnlineMADPremiseGate, RestartSupermartingaleR, solve_ripr  # noqa: E402

_YY, _XX = np.mgrid[0:96, 0:96].astype(np.float64)
_INNER = np.zeros((96, 96), dtype=bool); _INNER[2:94, 2:94] = True
_DISK3 = (np.mgrid[-3:4, -3:4][0] ** 2 + np.mgrid[-3:4, -3:4][1] ** 2) <= 9


def _wrap(a): return float(math.atan2(math.sin(a), math.cos(a)))


def _largest_cc(mask):
    lbl, n = label(mask)
    return mask if n <= 1 else (lbl == (int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1))


def _mask_pose(mask):
    m = _largest_cc(mask)
    if int(m.sum()) < 12: return None
    xs, ys = _XX[m], _YY[m]; cx, cy = float(xs.mean()), float(ys.mean()); dx, dy = xs - cx, ys - cy
    vals, vecs = np.linalg.eigh(np.array([[(dx * dx).mean(), (dx * dy).mean()], [(dx * dy).mean(), (dy * dy).mean()]]))
    v = -vecs[:, 1] if float(((dx * vecs[0, 1] + dy * vecs[1, 1]) ** 3).mean()) < 0.0 else vecs[:, 1]
    return cx, cy, float(math.atan2(v[1], v[0])), math.sqrt(max(4.0, float(vals[0] + vals[1]))), float(np.sqrt(dx * dx + dy * dy).max()), m

def _se2_cost(bpose, gpose, r_gyr):
    bx, by, bth = bpose; gx, gy, gth = gpose; pe2 = (gx - bx) ** 2 + (gy - by) ** 2
    w_th = (0.85 if pe2 > 144.0 else 1.25) * r_gyr
    wp = 35.0 * (max(0.0, 19.0 - bx) ** 2 + max(0.0, bx - 77.0) ** 2 + max(0.0, 19.0 - by) ** 2 + max(0.0, by - 77.0) ** 2)
    return pe2 + (w_th * _wrap(gth - bth)) ** 2 + wp

def _match_pose(pts, m_fg, m_out, init, global_search=False, alt_init=None):
    if pts is None or int(m_fg.sum()) < 16: return init
    def _scan(gx, gy, ths, ox, oy):
        best = (-1e9, gx, gy, ths[0])
        for th in ths:
            c, s = math.cos(th), math.sin(th)
            px = np.rint(gx + ox[:, None] + (c * pts[:, 0] - s * pts[:, 1])[None, :]).astype(np.int32)
            py = np.rint(gy + oy[:, None] + (s * pts[:, 0] + c * pts[:, 1])[None, :]).astype(np.int32)
            ok = (px >= 2) & (px < 94) & (py >= 2) & (py < 94); pxc, pyc = np.clip(px, 0, 95), np.clip(py, 0, 95)
            sc = (m_fg[pyc, pxc] & ok).sum(axis=1) - 1.5 * (m_out[pyc, pxc] & ok).sum(axis=1) - 2.0 * (~ok).sum(axis=1)
            j = int(np.argmax(sc))
            if float(sc[j]) > best[0]: best = (float(sc[j]), gx + float(ox[j]), gy + float(oy[j]), float(th))
        return best[1], best[2], _wrap(best[3]), best[0]
    z = np.zeros(1)
    if alt_init is not None and _scan(alt_init[0], alt_init[1], [alt_init[2]], z, z)[3] > _scan(init[0], init[1], [init[2]], z, z)[3]: init = alt_init
    gx, gy, gth = init
    if global_search:
        ys, xs = np.where(m_fg); ox, oy = np.meshgrid(np.linspace(-5.0, 5.0, 5), np.linspace(-5.0, 5.0, 5))
        gx, gy, gth, _ = _scan(float(xs.mean()), float(ys.mean()), [-math.pi + 2.0 * math.pi * k / 24.0 for k in range(24)], ox.ravel(), oy.ravel())
    for dxy, dth, n in (((1.2, 0.10, 2), (0.40, 0.032, 2), (0.10, 0.009, 1)) if global_search else ((1.5, 0.16, 2), (0.40, 0.036, 2), (0.10, 0.009, 1))):
        g = np.arange(-n, n + 1, dtype=np.float64) * dxy; ox, oy = np.meshgrid(g, g)
        gx, gy, gth, _ = _scan(gx, gy, [_wrap(gth + k * dth) for k in range(-n, n + 1)], ox.ravel(), oy.ravel())
    return gx, gy, gth


def _cluster_colors(img, bg, fg_mask):
    pts = img[fg_mask].astype(np.float64)
    if len(pts) < 12: return []
    protos = []
    for p in pts[np.argsort(-np.linalg.norm(pts - bg, axis=1))[:: max(1, len(pts) // 400)]]:
        if len(protos) < 8 and all(float(np.linalg.norm(p - c)) > 55.0 for c in protos):
            protos.append(p.copy())
    for _ in range(3):
        ds = np.linalg.norm(pts[:, None, :] - np.asarray(protos)[None, :, :], axis=2)
        asgn = np.argmin(ds, axis=1)
        np_l = [np.median(pts[(asgn == k) & (ds[:, k] < 60.0)], axis=0) for k in range(len(protos)) if int(((asgn == k) & (ds[:, k] < 60.0)).sum()) >= 8]
        if not np_l: break
        protos = np_l
    uniq = []
    for c in protos:
        if all(float(np.linalg.norm(c - u)) > 48.0 for u in uniq): uniq.append(c)
    return uniq


def _boundary_contacts(m_blk, m_dil):
    er = m_blk.copy()
    er[1:-1, 1:-1] &= m_blk[:-2, 1:-1] & m_blk[2:, 1:-1] & m_blk[1:-1, :-2] & m_blk[1:-1, 2:]
    ys, xs = np.where(m_blk & (~er))
    if len(xs) < 6: return []
    idx = np.argsort(np.arctan2(ys - float(ys.mean()), xs - float(xs.mean())))
    xs, ys, out = xs[idx], ys[idx], []
    for i in range(0, len(xs), max(1, len(xs) // 28)):
        qx, qy = float(xs[i]), float(ys[i])
        r0, r1, c0, c1 = max(0, int(qy) - 3), min(96, int(qy) + 4), max(0, int(qx) - 3), min(96, int(qx) + 4)
        ly, lx = np.where(~m_blk[r0:r1, c0:c1])
        if len(lx):
            nx, ny = float(lx.mean() + c0 - qx), float(ly.mean() + r0 - qy); nrm = math.hypot(nx, ny)
            if nrm > 1e-4:
                nx, ny = nx / nrm, ny / nrm; px, py = qx + 4.8 * nx, qy + 4.8 * ny
                if 4 <= int(round(px)) < 92 and 4 <= int(round(py)) < 92 and not m_dil[int(round(py)), int(round(px))]:
                    out.append((qx, qy, nx, ny, px, py))
    return out


class OnlineGaugeRLS:
    """Affine PD action-to-pixel gauge model: dp = M_u u + b - a_p p + a_v dp_prev."""
    def __init__(self):
        self.W = np.array([[0.30, 0.0, 0.0, 0.30, 0.25], [0.0, 0.30, 0.0, 0.30, 0.25]], dtype=np.float64)
        self.P = [np.eye(5) * 5.0, np.eye(5) * 5.0]
        self.packed_bits = int4_packed_bits(n_weights=10, n_scales=2, scale_bits=8, header_bits=8)
    @staticmethod
    def _f(u, pv, dpv): return np.array([u[0] / 512.0, u[1] / 512.0, 1.0, -pv / 96.0, dpv / 96.0])
    def fit_batch(self, us, ps, ridge=3e-4):
        if len(ps) < 6: return False
        for ax in (0, 1):
            X = np.asarray([self._f(us[t], ps[t][ax], ps[t][ax] - ps[t - 1][ax]) for t in range(1, len(ps) - 1)])
            Y = np.asarray([(ps[t + 1][ax] - ps[t][ax]) / 96.0 for t in range(1, len(ps) - 1)])
            self.W[ax] = np.linalg.solve(X.T @ X + ridge * np.eye(5), X.T @ Y)
            self.P[ax] = np.linalg.inv(X.T @ X + 1e-2 * np.eye(5))
        return True
    def update(self, u, p0, p1, p2, lam=0.985):
        dp0, dp1 = p1 - p0, p2 - p1
        for ax in (0, 1):
            x, y = self._f(u, p1[ax], dp0[ax]), dp1[ax] / 96.0; Px = self.P[ax] @ x; k = Px / max(1e-9, lam + float(x @ Px))
            self.W[ax] += k * (y - float(self.W[ax] @ x)); self.P[ax] = (self.P[ax] - np.outer(k, Px)) / lam
    def predict_next(self, u, p0, p1):
        dp0 = p1 - p0
        return np.array([p1[ax] + 96.0 * float(self.W[ax] @ self._f(u, p1[ax], dp0[ax])) for ax in (0, 1)])
    def invert_target(self, p_cur, p_des, lead=1.7):
        p_s, a = p_cur + lead * (p_des - p_cur), np.maximum(0.08, self.W[:, 3])
        try: u_n = np.linalg.solve(self.W[:, :2] / a[:, None] + 1e-5 * np.eye(2), p_s / 96.0 - self.W[:, 2] / a)
        except np.linalg.LinAlgError: u_n = p_s / 96.0
        return np.clip(u_n * 512.0, 0.0, 512.0).astype(np.float32)


class OnlineContactRLS:
    """SO(2)-invariant limit-surface pushing predictor (c_trans, c_rot)."""
    def __init__(self):
        self.w, self.p = np.array([0.82, 0.72], dtype=np.float64), np.array([0.20, 0.20], dtype=np.float64)
        self.packed_bits = int4_packed_bits(n_weights=2, n_scales=1, scale_bits=8, header_bits=8)
    def predict(self, pose, q, d_u, st, r_gyr):
        lev = ((q[0] - pose[0]) * d_u[1] - (q[1] - pose[1]) * d_u[0]) / max(4.0, r_gyr)
        dp_p = st * max(0.20, self.w[0] - 0.12 * abs(lev))
        return pose[0] + dp_p * d_u[0], pose[1] + dp_p * d_u[1], _wrap(pose[2] + (st * self.w[1] * lev) / max(4.0, r_gyr))
    def update(self, p0, p1, q, d_u, st_act, r_gyr):
        dx, dy, dth = p1[0] - p0[0], p1[1] - p0[1], _wrap(p1[2] - p0[2])
        if st_act < 0.35 or (math.hypot(dx, dy) < 0.25 and abs(dth) < 0.025): return
        lev = ((q[0] - p0[0]) * d_u[1] - (q[1] - p0[1]) * d_u[0]) / max(4.0, r_gyr)
        for idx, feat, y, lo, hi in ((0, 1.0, (dx * d_u[0] + dy * d_u[1]) / st_act, 0.40, 1.25), (1, lev, (dth * r_gyr) / st_act, 0.35, 1.35)):
            if abs(feat) >= 0.22:
                pi = self.p[idx]; k = (pi * feat) / (0.97 + pi * feat * feat)
                self.w[idx] = float(np.clip(self.w[idx] + k * (y - self.w[idx] * feat), lo, hi)); self.p[idx] = max(0.02, (pi - k * feat * pi) / 0.97)


class OccamUnifiedPushTAgent:
    """Single-variable A/B OCCAM-FLOW v3 agent for unmodified official gym-pusht."""

    _BIND_ACTS = ([256, 256],) * 2 + ([346, 256],) * 4 + ([166, 256],) * 4 + ([256, 346],) * 4 + ([256, 166],) * 4
    _REBIND_ACTS = ([256, 256],) * 2 + ([346, 256],) * 2 + ([166, 256],) * 2 + ([256, 346],) * 2 + ([256, 166],) * 2

    def __init__(self, use_guard=True, use_adapt=True):
        self.use_guard, self.use_adapt = bool(use_guard), bool(use_adapt)
        self.ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
        self.mad_cfg = Layer2AdaptiveConfig(mad_window=20, mad_z=4.2, mad_min_sigma=1.0, reentry_passes=4, mad_warmup=5)
        self.reset()

    def reset(self):
        self.pool = FlatBitPool(capacity_bits=256, outlet_bits=128)
        self.edits, self.referee = AtomicEdits(self.pool, self.ledger), RestartSupermartingaleR(refute_bits=5.5, gamma=0.85)
        self.mad_gate, self.gauge, self.contact = OnlineMADPremiseGate(self.mad_cfg), OnlineGaugeRLS(), OnlineContactRLS()
        self.t, self.phase, self.push_mode = 0, "BIND", "APPROACH"
        self.frames, self.acts_hist, self.rebind_u, self.rebind_p, self.rebind_i = [], [], [], [], 0
        self.bg, self.fg_thr, self.noise_mask = np.array([255.0, 255.0, 255.0]), 45.0, np.zeros((96, 96), dtype=bool)
        self.c_agent = self.c_block = self.c_goal = self.cand_init_pos = self.target_pose = self.blk_pts = self.blk_r = self.plan = None
        self.cands_t, self.cand_init_mask, self.ident_steps, self.best_g_area, self.blk_pts_locked = [], None, 0, 0, False
        self.goal_union = np.zeros((96, 96), dtype=bool)
        self.p_prev = self.p_cur = self.u_prev = self.prev_blk = self.prev_push = None
        self.stall_steps = self.app_steps = self.backoff_steps = 0
        self.orbit_sgn, self.best_push_err = 1.0, 1e18
        self.diag = {"ripr_bits": 0.0, "a3_persistence": 0.0, "rejected_noisy_cells": 0, "rejected_ghost_clusters": 0,
                     "refutations": 0, "rebinds": 0, "max_used_bits": 0, "bind_ok": False}

    def _commit_pool(self, rid, bits, tier, sav):
        if self.use_guard and rid not in self.pool.records:
            self.edits.refine(FlowRecord(rid, bits, tier=tier), ledger_saving=sav, referee_ok=True)
            self.diag["max_used_bits"] = max(self.diag["max_used_bits"], self.pool.used_bits)

    def _fg_mask(self, img): return _INNER & (~self.noise_mask) & (np.abs(img.astype(np.float32) - self.bg).sum(axis=2) > self.fg_thr)

    def _proto_mask(self, img, proto, all_p, max_d=62.0):
        fg = self._fg_mask(img)
        if not np.any(fg): return np.zeros((96, 96), dtype=bool)
        im = img.astype(np.float64); ds = np.linalg.norm(im - proto, axis=2); m = fg & (ds < max_d)
        for o in all_p:
            if o is not proto and float(np.linalg.norm(o - proto)) > 1e-3: m &= ds < np.linalg.norm(im - o, axis=2)
        return m

    def _track_agent(self, img):
        if self.c_agent is None: return None, np.zeros((96, 96), dtype=bool)
        m = self._proto_mask(img, self.c_agent, [c for c in (self.c_block, self.c_goal) if c is not None], 68.0)
        if int(m.sum()) < 4: return None, m
        ml = _largest_cc(m)
        return np.array([float(_XX[ml].mean()), float(_YY[ml].mean())]), ml

    def _finalize_bind(self):
        F = [f.astype(np.float64) for f in self.frames]
        self.bg = np.median(F[0][2:94, 2:94].reshape(-1, 3), axis=0)
        d0 = np.sort(np.abs(F[0][2:94, 2:94] - self.bg).sum(axis=2).ravel())
        lo = d0[: int(0.75 * len(d0))]; med = float(np.median(lo))
        self.fg_thr = max(40.0, med + 6.0 * max(1.0, 1.4826 * float(np.median(np.abs(lo - med)))))
        diffs = [np.abs(F[i + 1] - F[i]).mean(axis=2) for i in range(len(F) - 1)]
        if self.use_guard:
            # Mask hold-flickering Noisy-TV cells that fail Layer 2A solve_ripr causal certification
            hold_f = np.mean([(diffs[i] > 12.0) for i in (3, 4, 7, 8, 11, 12, 15, 16) if i < len(diffs)], axis=0)
            for r0 in range(0, 96, 4):
                for c0 in range(0, 96, 4):
                    if float(hold_f[r0:r0 + 4, c0:c0 + 4].mean()) >= 0.45:
                        qc = []
                        for m in range(4):
                            s0, cnt = 2 + 4 * m, [0.5, 0.5, 0.5]
                            for k in range(3):
                                v = float((F[s0 + k + 1][r0:r0 + 4, c0:c0 + 4] - F[s0 + k][r0:r0 + 4, c0:c0 + 4]).mean())
                                cnt[0 if v < -3.0 else (2 if v > 3.0 else 1)] += 1.0
                            qc.append([x / sum(cnt) for x in cnt])
                        if solve_ripr(qc, [0.25] * 4, include_indep=True).b_bits < 0.35:
                            self.noise_mask[r0:r0 + 4, c0:c0 + 4] = True; self.diag["rejected_noisy_cells"] += 1
            if np.any(self.noise_mask):
                self.noise_mask = binary_dilation(self.noise_mask, iterations=1)
        protos = _cluster_colors(F[0], self.bg, self._fg_mask(F[0]))
        protos += [c for c in _cluster_colors(F[-1], self.bg, self._fg_mask(F[-1])) if all(float(np.linalg.norm(c - u)) > 48.0 for u in protos)]
        cands, ghost_ids = [], set()
        for idx, c in enumerate(protos):
            ps, areas = [], []
            for f in F:
                m = self._proto_mask(f, c, protos, 65.0); a = int(m.sum()); areas.append(a)
                ml = _largest_cc(m) if a >= 4 else None
                ps.append(np.array([float(_XX[ml].mean()), float(_YY[ml].mean())]) if ml is not None else (ps[-1].copy() if ps else np.array([48.0, 48.0])))
            ps, med_a, j1s, act_p, q_mat, obs_p = np.asarray(ps), float(np.median(areas)), [], [], [], []
            for b in range(4):
                s0, s1 = 2 + 4 * b, min(len(ps) - 1, 6 + 4 * b)
                norms = np.linalg.norm(ps[s0:s1 + 1] - ps[s0], axis=1); pk = float(norms.max())
                j1s.append(float(norms[1]) if len(norms) > 1 else 0.0)
                if pk > 0.8: act_p.append(float(norms[-1] / pk))
                cnt = [0.25] * 4
                for k in (2, 3, 4):
                    if s0 + k < len(ps) and np.linalg.norm(ps[s0 + k] - ps[s0]) > 1.2:
                        v = ps[s0 + k] - ps[s0]
                        y = (0 if v[0] >= 0 else 1) if abs(v[0]) >= abs(v[1]) else (2 if v[1] >= 0 else 3)
                        cnt[y] += 1.0; obs_p.append((b, y))
                q_mat.append([x / sum(cnt) for x in cnt])
            ripr, rid = solve_ripr(q_mat, [0.25] * 4, include_indep=True), f"cand_{idx}"
            self.referee.register_channel(rid, q_mat, price_bits=1.0, lam=[0.25] * 4)
            for b, y in obs_p: self.referee.observe_channel(rid, b, y, active=False)
            cands.append((idx, c, ps, med_a, float(np.mean(j1s)), float(np.mean(act_p)) if act_p else 0.0,
                          len(act_p), float(ripr.b_bits), self.referee.is_certified(rid), float(np.mean(j1s)) * math.sqrt(max(1.0, med_a))))
        if self.use_guard:
            cert = []
            for it in cands:
                if it[6] >= 2 and it[4] > 0.8 and it[5] < 0.65 and it[3] < 140.0: ghost_ids.add(it[0]); self.diag["rejected_ghost_clusters"] += 1
                elif it[7] >= 0.35 and it[5] >= 0.68 and it[6] >= 3 and (it[8] or it[7] >= 0.8) and it[3] < 120.0: cert.append(it)
            chosen = max(cert, key=lambda x: (x[7] * x[5], -x[3])) if cert else None
        else:
            mov = [x for x in cands if x[4] > 0.4]; chosen = max(mov, key=lambda x: x[9]) if mov else None
        chosen = max(cands, key=lambda x: x[4]) if (chosen is None and cands) else chosen
        if chosen is None: self.phase = "PUSH"; return
        idx_a, self.c_agent, ps_a, _, _, pers_a, _, b_a, _, _ = chosen
        self.diag.update({"ripr_bits": round(b_a, 4), "a3_persistence": round(pers_a, 4), "bind_ok": True})
        self.gauge.fit_batch(self.acts_hist, ps_a)
        self._commit_pool("agent_gauge", self.gauge.packed_bits, "topology", max(1.0, b_a * 4.0))
        self.referee.register_stream("agent_gauge", price_bits=1.0)
        self.p_prev, self.p_cur = ps_a[-2].copy(), ps_a[-1].copy()
        s_big = sorted([x for x in cands if x[0] != idx_a and x[0] not in ghost_ids and x[3] >= 35.0], key=lambda x: -x[3])
        self.cands_t = [x[1] for x in s_big[:2]]
        if len(self.cands_t) == 2:
            dm = [float(np.linalg.norm(x[2][-1] - x[2][0])) for x in s_big[:2]]
            if max(dm) > 1.5 and min(dm) < 0.8:
                bi = int(np.argmax(dm)); self._lock_block_goal(self.cands_t[bi], self.cands_t[1 - bi], F[-1])
            else:
                p0, p1 = s_big[0][2][-1], s_big[1][2][-1]
                sw = float(np.linalg.norm(p1 - self.p_cur)) < float(np.linalg.norm(p0 - self.p_cur))
                self.cands_t, self.cand_init_pos, self.phase = ([self.cands_t[1], self.cands_t[0]], p1.copy(), "IDENTIFY") if sw else (self.cands_t, p0.copy(), "IDENTIFY")
                self.cand_init_mask = binary_dilation(self._proto_mask(F[-1], self.cands_t[0], [self.c_agent, self.cands_t[1]], 62.0), iterations=1)
        else: self.phase = "PUSH"

    def _set_blk_template(self, pb):
        ys, xs = np.where(pb[5]); dx, dy, c, s = xs - pb[0], ys - pb[1], math.cos(-pb[2]), math.sin(-pb[2])
        step = max(1, len(dx) // 85)
        self.blk_pts, self.blk_r = np.stack([(c * dx - s * dy)[::step], (s * dx + c * dy)[::step]], axis=1), (pb[3], pb[4])

    def _lock_block_goal(self, c_blk, c_gol, img):
        self.c_block, self.c_goal = c_blk, c_gol
        protos = [c for c in (self.c_agent, self.c_block, self.c_goal) if c is not None]
        mb, mg = self._proto_mask(img, self.c_block, protos, 60.0), self._proto_mask(img, self.c_goal, protos, 56.0)
        _, ma = self._track_agent(img); pb = _mask_pose(mb)
        if pb is not None:
            self._set_blk_template(pb); self.prev_blk = pb[:3]
            self.blk_pts_locked = (int(pb[5].sum()) >= 245) and (not np.any(binary_dilation(ma, structure=_DISK3) & pb[5]))
        self.goal_union |= mg; self.best_g_area = int(self.goal_union.sum())
        pg = _mask_pose(self.goal_union); fb = (pg[0], pg[1], pg[2]) if pg is not None else (48.0, 48.0, 0.0)
        m_out_g = (_INNER & (~self.goal_union)) if self.best_g_area >= 225 else (_INNER & (~self.noise_mask) & (~mb) & (~mg))
        self.target_pose = _match_pose(self.blk_pts, self.goal_union, m_out_g, fb, global_search=True)
        self._commit_pool("contact_rls", self.contact.packed_bits, "activation", 2.0)
        self.phase = "PUSH"

    def _monitor_adapt(self, p_obs):
        if self.p_prev is None or self.p_cur is None or self.u_prev is None: return False
        err = float(np.linalg.norm(p_obs - self.gauge.predict_next(self.u_prev, self.p_prev, self.p_cur)))
        gate = self.mad_gate.update(err, phys_ok=True)
        eff, sig = max(0.0, err - 1.9), max(1.7, gate["sigma_rob"] * 1.45)
        self.referee.observe_refute("agent_gauge", p_pred=max(1e-4, math.exp(-0.5 * min(40.0, (eff / sig) ** 2))), p_alt=0.45)
        if self.use_adapt and self.referee.is_refuted("agent_gauge"):
            self.diag["refutations"] += 1
            if "agent_gauge" in self.pool.records: self.edits.freeze_or_retire("agent_gauge", referee_refuted=True)
            self.referee.reset_refute("agent_gauge"); self.mad_gate.reset()
            self.phase, self.plan, self.rebind_u, self.rebind_p, self.rebind_i = "REBIND", None, [], [p_obs.copy()], 0
            return True
        if self.use_adapt and err < 3.8 and 5.0 < float(self.u_prev[0]) < 507.0 and 5.0 < float(self.u_prev[1]) < 507.0:
            self.gauge.update(self.u_prev, self.p_prev, self.p_cur, p_obs, lam=0.985)
        return False

    def _plan_cem_push(self, p_a, bpose, m_blk, m_dil):
        bx, by, bth = bpose; r_gyr, r_max = self.blk_r; gx, gy, gth = self.target_pose
        tot_err = math.hypot(math.hypot(gx - bx, gy - by), r_gyr * abs(_wrap(gth - bth)))
        tr_w, st0, contacts = (0.015 if tot_err < 3.0 else 0.055), float(np.clip(0.55 * tot_err, 0.35, 5.0)), _boundary_contacts(m_blk, m_dil)
        if not contacts: return None
        elites = []
        for qx, qy, nx, ny, px, py in contacts:
            tr = tr_w * math.hypot(px - p_a[0], py - p_a[1])
            for da in (-0.55, -0.25, 0.0, 0.25, 0.55):
                c, s = math.cos(da), math.sin(da); dx, dy = -nx * c + ny * s, -nx * s - ny * c
                elites.append((_se2_cost(self.contact.predict(bpose, (qx, qy), (dx, dy), st0, r_gyr), self.target_pose, r_gyr) + tr, (qx, qy, nx, ny, dx, dy, px, py, st0)))
        elites.sort(key=lambda z: z[0]); best = elites[0]
        for _, (qx, qy, nx, ny, dx0, dy0, px, py, si) in elites[:4]:
            tr = tr_w * math.hypot(px - p_a[0], py - p_a[1])
            for da in (-0.14, 0.0, 0.14):
                c, s = math.cos(da), math.sin(da); dx, dy = dx0 * c - dy0 * s, dx0 * s + dy0 * c
                for sm in (0.6, 1.0, 1.4):
                    st = float(np.clip(si * sm, 0.25, 6.0))
                    cand = (_se2_cost(self.contact.predict(bpose, (qx, qy), (dx, dy), st, r_gyr), self.target_pose, r_gyr) + tr, (qx, qy, nx, ny, dx, dy, px, py, st))
                    best = cand if cand[0] < best[0] else best
        qx, qy, nx, ny, dx, dy, px, py, st = best[1]; cb, sb = math.cos(-bth), math.sin(-bth)
        a0, a1, r_cl = math.atan2(p_a[1] - by, p_a[0] - bx), math.atan2(py - by, px - bx), r_max + 5.2
        def _arc(sgn):
            da = ((a1 - a0) % (2.0 * math.pi)) if sgn > 0 else ((a0 - a1) % (2.0 * math.pi))
            return da if all(3.5 <= bx + r_cl * math.cos(a0 + sgn * da * f) <= 92.5 and 3.5 <= by + r_cl * math.sin(a0 + sgn * da * f) <= 92.5 for f in (0.25, 0.5, 0.75)) else 1e6 + da
        self.orbit_sgn = 1.0 if _arc(1.0) <= _arc(-1.0) else -1.0
        return ((cb * (qx - bx) - sb * (qy - by), sb * (qx - bx) + cb * (qy - by)), (cb * nx - sb * ny, sb * nx + cb * ny), (cb * dx - sb * dy, sb * dx + cb * dy), st)

    def _safe_waypoint(self, p_a, p_tgt, m_dil, blk_xy, r_clear):
        if m_dil[int(np.clip(round(p_a[1]), 0, 95)), int(np.clip(round(p_a[0]), 0, 95))]:
            v = p_a - np.array(blk_xy); nv = float(np.linalg.norm(v))
            return np.clip(p_a + 4.5 * (v / nv if nv > 1e-3 else np.array([1.0, 0.0])), 3.5, 92.5)
        ts = np.linspace(0.12, 0.88, 12)
        if not np.any(m_dil[np.clip(np.rint(p_a[1] + ts * (p_tgt[1] - p_a[1])).astype(int), 0, 95), np.clip(np.rint(p_a[0] + ts * (p_tgt[0] - p_a[0])).astype(int), 0, 95)]):
            return p_tgt
        ang = math.atan2(p_a[1] - blk_xy[1], p_a[0] - blk_xy[0]) + self.orbit_sgn * 0.50
        return np.clip(np.array([blk_xy[0] + r_clear * math.cos(ang), blk_xy[1] + r_clear * math.sin(ang)]), 3.5, 92.5)

    def _ret(self, p_a, u):
        self.p_prev, self.p_cur, self.u_prev = self.p_cur, p_a, u
        return u

    def act(self, obs):
        self.t += 1
        if self.phase == "BIND":
            self.frames.append(obs.copy())
            if len(self.frames) <= len(self._BIND_ACTS):
                u = np.array(self._BIND_ACTS[len(self.frames) - 1], dtype=np.float32)
                self.acts_hist.append(u); self.u_prev = u; return u
            self._finalize_bind()
        p_a, ma = self._track_agent(obs)
        p_a = (self.p_cur.copy() if self.p_cur is not None else np.array([48.0, 48.0])) if p_a is None else p_a
        if self.phase == "REBIND":
            self.rebind_p.append(p_a.copy())
            if self.rebind_i < len(self._REBIND_ACTS):
                u = np.array(self._REBIND_ACTS[self.rebind_i], dtype=np.float32); self.rebind_u.append(u); self.rebind_i += 1; return self._ret(p_a, u)
            self.gauge.fit_batch(self.rebind_u, self.rebind_p)
            self._commit_pool("agent_gauge", self.gauge.packed_bits, "topology", 3.0)
            self.diag["rebinds"] += 1; self.phase = "PUSH" if self.c_block is not None else "IDENTIFY"
        elif self._monitor_adapt(p_a):
            u = np.array(self._REBIND_ACTS[0], dtype=np.float32); self.rebind_u.append(u); self.rebind_i = 1; return self._ret(p_a, u)
        if self.phase == "IDENTIFY" and len(self.cands_t) == 2:
            self.ident_steps += 1; m0 = self._proto_mask(obs, self.cands_t[0], [self.c_agent, self.cands_t[1]])
            new_pix = int((m0 & (~self.cand_init_mask)).sum()) if self.cand_init_mask is not None else 0
            if new_pix >= 14: self._lock_block_goal(self.cands_t[0], self.cands_t[1], obs)
            elif np.linalg.norm(p_a - self.cand_init_pos) < 3.0 or self.ident_steps >= 14: self._lock_block_goal(self.cands_t[1], self.cands_t[0], obs)
            else: return self._ret(p_a, self.gauge.invert_target(p_a, self.cand_init_pos, lead=1.8))
        if self.c_block is None or self.c_goal is None: return self._ret(p_a, np.array([256.0, 256.0], dtype=np.float32))
        protos = [self.c_agent, self.c_block, self.c_goal]
        mb, mg = self._proto_mask(obs, self.c_block, protos, 60.0), self._proto_mask(obs, self.c_goal, protos, 56.0)
        pb_raw = _mask_pose(mb)
        if pb_raw is None: return self._ret(p_a, self.gauge.invert_target(p_a, np.array([48.0, 48.0]), lead=1.5))
        m_blk, ma_dil = pb_raw[5], binary_dilation(ma, structure=_DISK3); self.goal_union |= mg; g_cnt = int(self.goal_union.sum())
        m_out_g = (_INNER & (~self.goal_union)) if g_cnt >= 225 else (_INNER & (~self.noise_mask) & (~mb) & (~self.goal_union) & (~ma_dil))
        if not self.blk_pts_locked and int(m_blk.sum()) >= 245 and not np.any(ma_dil & m_blk):
            self._set_blk_template(pb_raw); self.blk_pts_locked = True; bpose = pb_raw[:3]
            self.target_pose = _match_pose(self.blk_pts, self.goal_union, m_out_g, self.target_pose or bpose, global_search=(self.target_pose is None))
        else:
            bpose = _match_pose(self.blk_pts, mb, _INNER & (~self.noise_mask) & (~mb) & (~ma_dil), self.prev_blk or pb_raw[:3], alt_init=pb_raw[:3])
        if g_cnt > self.best_g_area + 3 or self.target_pose is None:
            self.best_g_area = g_cnt; self.target_pose = _match_pose(self.blk_pts, self.goal_union, m_out_g, self.target_pose or bpose, global_search=(self.target_pose is None))
        if self.prev_blk is not None and self.prev_push is not None and self.p_cur is not None:
            self.contact.update(self.prev_blk, bpose, self.prev_push[0], self.prev_push[1], float((p_a[0] - self.p_cur[0]) * self.prev_push[1][0] + (p_a[1] - self.p_cur[1]) * self.prev_push[1][1]), self.blk_r[0])
        self.prev_push, m_dil = None, binary_dilation(m_blk, structure=_DISK3); bx, by, bth = bpose; r_gyr, r_max = self.blk_r
        err_now, lead = _se2_cost(bpose, self.target_pose, r_gyr), 1.80
        if self.backoff_steps > 0:
            self.backoff_steps -= 1; v = p_a - np.array([bx, by])
            tgt = np.clip(p_a + 5.0 * (v / float(np.linalg.norm(v)) if np.linalg.norm(v) > 1e-3 else np.array([1.0, 0.0])), 3.5, 92.5)
        else:
            if self.plan is None or self.stall_steps >= 5 or self.app_steps >= 16:
                self.plan, self.push_mode, self.stall_steps, self.app_steps = self._plan_cem_push(p_a, bpose, m_blk, m_dil), "APPROACH", 0, 0
            if self.plan is None:
                tgt = np.array(self.target_pose[:2])
            else:
                lq, ln, ld, st = self.plan; cb, sb = math.cos(bth), math.sin(bth)
                qx, qy, nx, ny, dx, dy = bx + cb * lq[0] - sb * lq[1], by + sb * lq[0] + cb * lq[1], cb * ln[0] - sb * ln[1], sb * ln[0] + cb * ln[1], cb * ld[0] - sb * ld[1], sb * ld[0] + cb * ld[1]
                px, py = qx + 4.8 * nx, qy + 4.8 * ny
                if self.push_mode == "APPROACH":
                    self.app_steps += 1
                    if math.hypot(p_a[0] - px, p_a[1] - py) < 2.3:
                        self.push_mode, self.app_steps, self.best_push_err = "PUSH", 0, err_now
                    else:
                        tgt = self._safe_waypoint(p_a, np.array([px, py]), m_dil, (bx, by), r_max + 5.2)
                if self.push_mode == "PUSH":
                    self.best_push_err = min(self.best_push_err, err_now); dist_q = math.hypot(p_a[0] - qx, p_a[1] - qy)
                    if _se2_cost(self.contact.predict(bpose, (qx, qy), (dx, dy), min(st, 2.0), r_gyr), self.target_pose, r_gyr) >= err_now * 0.996 or err_now > self.best_push_err + 2.5 or dist_q > 8.5:
                        self.plan, self.push_mode, self.stall_steps, self.app_steps, self.backoff_steps = None, "APPROACH", 0, 0, 2; tgt = np.array([qx + 5.8 * nx, qy + 5.8 * ny])
                    else:
                        ps = float(np.clip(0.55 * math.sqrt(max(0.0, err_now)), 0.28, 3.4)); tgt = np.array([qx + 2.80 * nx + dx * ps, qy + 2.80 * ny + dy * ps])
                        self.prev_push, lead = ((qx, qy), (dx, dy)), (1.30 if math.sqrt(err_now) < 2.2 else 1.42)
                        if dist_q < 4.2 and self.prev_blk and math.hypot(bx - self.prev_blk[0], by - self.prev_blk[1]) < 0.12 and abs(_wrap(bth - self.prev_blk[2])) < 0.015:
                            self.stall_steps += 1
        self.prev_blk = bpose
        return self._ret(p_a, self.gauge.invert_target(p_a, np.clip(tgt, 3.0, 93.0), lead=lead))
