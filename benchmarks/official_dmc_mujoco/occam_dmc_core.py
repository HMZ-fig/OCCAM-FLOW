"""OCCAM-FLOW v3 Unified Pixel-Only World Model & Closed-Loop MPC Core (Wave 42 P2).

Strict Architectural Invariants (AST-Audited):
  - ZERO simulator/physics imports or state access (NO dm_control, mujoco, qpos, qvel).
  - Receives ONLY raw 64x64x3 RGB pixels, own actions, and observed scalar rewards.
  - Directly wires frozen Layer 1 (FlatBitPool, LedgerJ, AtomicEdits, int4_packed_bits)
    and Layer 2 (solve_ripr, RestartSupermartingaleR, AutoMacroStepCalibrator,
    LocalSNRNormalizer) from `wave40-modular-occam-v3/occam_v3/` READ-ONLY.
"""
import math, sys
from pathlib import Path
import numpy as np

_W40_ROOT = str(Path(__file__).resolve().parents[2] / "wave40-modular-occam-v3")
if _W40_ROOT not in sys.path:
    sys.path.insert(0, _W40_ROOT)

from occam_v3.axiom_core import AtomicEdits, FlatBitPool, FlowRecord, LedgerJ, int4_packed_bits  # noqa: E402
from occam_v3.referee_probe import (  # noqa: E402
    AutoMacroStepCalibrator, Layer2AdaptiveConfig, LocalSNRNormalizer,
    RestartSupermartingaleR, assert_redlines_intact, snapshot_redlines, solve_ripr,
)
from occam_v3.emergent_organs import Int4QuantizedDynamics  # noqa: E402

R_GRID, C_GRID = np.mgrid[0:64, 0:64].astype(np.float64) / 63.0 - 0.5
PATCH_BOXES = [(r, r + 8, c, c + 8) for r in range(0, 64, 8) for c in range(0, 64, 8)]


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _centroid(w):
    s = float(w.sum()) + 1e-6
    return float((w * C_GRID).sum() / s), float((w * R_GRID).sum() / s)


def _patches_to_mask(indices, dtype=bool, fill=0, val=1):
    m = np.full((64, 64), fill, dtype=dtype)
    for idx in indices:
        r0, r1, c0, c1 = PATCH_BOXES[idx]
        m[r0:r1, c0:c1] = val
    return m


class OccamVisualFirewall:
    """Layer 1+2 Causal Visual Firewall & Awakening Organ (Proof A + Proof B)."""

    def __init__(self, capacity_bits=2048, outlet_bits=1024, refute_bits=5.5, cfg=None):
        self.pool = FlatBitPool(capacity_bits=capacity_bits, outlet_bits=outlet_bits)
        self.ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
        self.edits = AtomicEdits(self.pool, self.ledger)
        self.referee_r = RestartSupermartingaleR(refute_bits=refute_bits, gamma=0.85)
        self.cfg = Layer2AdaptiveConfig() if cfg is None else cfg
        self.macro_cal, self.snr_norm = AutoMacroStepCalibrator(self.cfg), LocalSNRNormalizer(self.cfg)
        self._redline_snap = snapshot_redlines(referee_r=self.referee_r)
        self.selected_k, self.controllable, self.active_patches, self.decoy_patches = 1, False, [], []
        self.active_mask, self.clean_mask = np.zeros((64, 64), dtype=bool), np.ones((64, 64), dtype=np.float64)
        self.residual_ids, self.saccade_frozen, self.rgb_dyn, self._rgb_dec = set(), False, None, None

    def verify_redlines(self):
        return assert_redlines_intact(self._redline_snap, referee_r=self.referee_r)

    def register_residual_anomaly(self, rid="d_res_anomaly", bits=16):
        rec = FlowRecord(rid=rid, bits=int(bits), tier="topology", pending_returns=["anomaly_keep"])
        res = self.edits.refine(rec, ledger_saving=1.0, referee_ok=True)
        if res.ok:
            self.residual_ids.add(rid)
        return res

    def calibrate_macro_step(self, paired_probe_fn):
        def _probe(k):
            pos_p, neg_p = paired_probe_fn(k)
            best_d, best_s, best_nf = 0.0, 0.0, 0.0
            for r0, r1, c0, c1 in PATCH_BOXES:
                pd = [e[r0:r1, c0:c1] - a[r0:r1, c0:c1] for a, e in pos_p]
                nd = [e[r0:r1, c0:c1] - a[r0:r1, c0:c1] for a, e in neg_p]
                info = self.snr_norm.score_leaf(pd, nd)
                if info["local_snr"] > best_s:
                    best_s = info["local_snr"]
                    best_d = float(np.mean(np.abs(np.mean(pd, axis=0) - np.mean(nd, axis=0))))
                    best_nf = float(np.sqrt(info["within_var"] / max(1, len(pd))))
            return {"active_disp": best_d, "noise_floor": best_nf, "local_snr": best_s}

        out = self.macro_cal.calibrate(_probe)
        self.controllable = bool(out["controllable"])
        self.selected_k = int(out["selected_k"]) if out["selected_k"] is not None else 1
        self.verify_redlines()
        return out

    def discover_firewall(self, disc_pairs, val_pairs, price_bits=7.5, decoy_var_thresh=800.0):
        pos_d = [(a, e) for a, e, m in disc_pairs if m == 1]
        neg_d = [(a, e) for a, e, m in disc_pairs if m == 0]
        cert, decoys, var_scores = [], [], []
        for idx, (r0, r1, c0, c1) in enumerate(PATCH_BOXES):
            pd = [e[r0:r1, c0:c1] - a[r0:r1, c0:c1] for a, e in pos_d]
            nd = [e[r0:r1, c0:c1] - a[r0:r1, c0:c1] for a, e in neg_d]
            info = self.snr_norm.score_leaf(pd, nd)
            var_scores.append((info["within_var"] + info["d_H"], idx))
            is_cert = False
            if info["d_H"] >= 1.0 and info["excess_ratio"] >= 1.5:
                tmpl = np.mean(pd, axis=0) - np.mean(nd, axis=0)
                nrm = float(np.linalg.norm(tmpl))
                if nrm >= 1e-9:
                    tmpl = tmpl / nrm
                    dp = [float((d * tmpl).sum()) for d in pd]
                    dn = [float((d * tmpl).sum()) for d in nd]
                    thr = max(1e-6, 0.25 * float(np.median([abs(v) for v in dp + dn])))
                    q3 = lambda v: 0 if v < -thr else (2 if v > thr else 1)
                    q = [[(0.5 + sum(q3(v) == y for v in lst)) / (len(lst) + 1.5) for y in range(3)] for lst in (dn, dp)]
                    ripr = solve_ripr(q, [0.5, 0.5], include_indep=True)
                    if ripr.b_bits >= 0.05:
                        rid = f"p_{idx}"
                        self.referee_r.register_channel(rid, q, price_bits=price_bits, lam=[0.5, 0.5])
                        for av, ev, mv in val_pairs:
                            self.referee_r.observe_channel(rid, int(mv), q3(float(((ev[r0:r1, c0:c1] - av[r0:r1, c0:c1]) * tmpl).sum())))
                        if self.referee_r.is_certified(rid):
                            is_cert = True
                            cert.append((idx, float(ripr.b_bits)))
            if (not is_cert) and info["within_var"] >= float(decoy_var_thresh) and info["local_snr"] < 0.5:
                decoys.append(idx)
        self.active_patches, self.decoy_patches = [i for i, _ in cert], list(decoys)
        self.active_mask = _patches_to_mask(self.active_patches, dtype=bool, fill=False, val=True)
        self.clean_mask = _patches_to_mask(self.decoy_patches, dtype=np.float64, fill=1.0, val=0.0)
        if cert and "saccade_8b" not in self.pool.records:
            p_rec = FlowRecord(rid="topo_plastic", bits=min(32, max(16, 4 * len(cert))), tier="topology")
            if self.edits.refine(p_rec, ledger_saving=sum(b for _, b in cert), referee_ok=True).ok:
                f_rec = FlowRecord(rid="saccade_8b", bits=8, tier="topology", frozen=True)
                self.saccade_frozen = self.edits.freeze_or_retire("topo_plastic", frozen_record=f_rec).ok
        self.verify_redlines()
        var_scores.sort(reverse=True)
        return {"active_patches": list(self.active_patches), "decoy_patches": list(self.decoy_patches),
                "naive_top4_patches": [i for _, i in var_scores[:4]], "used_bits": self.pool.used_bits,
                "saccade_frozen": self.saccade_frozen}

    def grow_active_rgb_rollout(self, train_trajs, mask_override=None, k_pca=8):
        mask = self.active_mask if mask_override is None else np.asarray(mask_override, dtype=bool)
        if not np.any(mask):
            return {"grown": False, "used_bits": self.pool.used_bits}
        bg = np.median(np.stack([fs[t] for fs, _ in train_trajs for t in range(len(fs) // 2, len(fs))]), axis=0)
        Y_tr = np.stack([(f - bg)[mask].ravel() for fs, _ in train_trajs for f in fs])
        mu_y = Y_tr.mean(axis=0)
        _, _, Vt = np.linalg.svd(Y_tr - mu_y, full_matrices=False)
        V = Vt[: min(int(k_pca), Vt.shape[0])].T
        enc = lambda f: ((f - bg)[mask].ravel() - mu_y) @ V
        Xd, Yd = [], []
        for fs, acts in train_trajs:
            zs = [enc(f) for f in fs]
            for t in range(1, len(zs) - 1):
                Xd.append(np.concatenate([zs[t], zs[t] - zs[t - 1], [acts[t], acts[t - 1]]]))
                Yd.append(zs[t + 1] - zs[t])
        dyn = Int4QuantizedDynamics.fit_ridge(Xd, Yd, ridge=0.05, use_bias=True)
        draft = FlowRecord(rid="rgb_dyn_draft", bits=dyn.packed_bits + 16, tier="activation", pending_returns=["h8"])
        if not self.edits.refine(draft, ledger_saving=2.0, referee_ok=True).ok:
            return {"grown": False, "used_bits": self.pool.used_bits}
        shared = FlowRecord(rid="rgb_dyn_int4", bits=dyn.packed_bits, tier="activation", payload=dyn)
        swap = self.edits.takeover_swap(
            [shared], ["rgb_dyn_draft"],
            state_handoff_fn=lambda a, e: [setattr(a[0], "pending_returns", e[0].pending_returns) or a[0]],
            autonomous_update_fn=lambda s, pv: all(r in pv for r in self.residual_ids),
            ledger_saving=float(max(1.0, len(Xd) * 0.2)), referee_ok=True,
        )
        if not swap.ok:
            return {"grown": False, "used_bits": self.pool.used_bits}
        self.rgb_dyn, self._rgb_dec = dyn, (bg, mu_y, V, mask)
        return {"grown": True, "dyn_bits": dyn.packed_bits, "used_bits": self.pool.used_bits,
                "residual_intact": all(r in self.pool.records for r in self.residual_ids)}

    def rollout_rgb_H(self, f_prev, f_cur, future_actions, prev_action=0.0):
        if self.rgb_dyn is None or self._rgb_dec is None:
            return [f_cur.copy() for _ in future_actions]
        bg, mu_y, V, mask = self._rgb_dec
        zp, zc, up = ((f_prev - bg)[mask].ravel() - mu_y) @ V, ((f_cur - bg)[mask].ravel() - mu_y) @ V, float(prev_action)
        preds = []
        for u in future_actions:
            uc = float(u)
            zn = zc + self.rgb_dyn.step_delta(np.concatenate([zc, zc - zp, [uc, up]]))
            out = f_cur.copy()
            out[mask] = np.clip(bg[mask].ravel() + mu_y + zn @ V.T, 0.0, 255.0).reshape(out[mask].shape)
            preds.append(out)
            zp, zc, up = zc, zn, uc
        return preds


class OccamDMCAgent:
    """Unified Pixel-Only World Model + Online Pixel-Reward Head + CEM MPC (Proof B)."""

    def __init__(self, act_dim, occam_on=True, seed=0, capacity_bits=2048):
        self.act_dim, self.occam_on = int(act_dim), bool(occam_on)
        self.rng = np.random.default_rng(int(seed))
        self.fw = OccamVisualFirewall(capacity_bits=capacity_bits, outlet_bits=1024, refute_bits=6.5)
        self.clean_mask, self.bg_empty, self.mode, self.geom = np.ones((64, 64), dtype=np.float64), None, None, {}
        self.W_dyn, self.W_rew, self.sig_3 = None, None, np.array([0.05, 0.15], dtype=np.float64)
        self.dyn_buf, self.rew_buf, self.n_refutes, self.refute_steps, self.model_bits = [], [], 0, [], 0
        self.fw.referee_r.register_stream("dyn_model", price_bits=6.5)

    def set_firewall_mask(self, clean_mask):
        self.clean_mask = np.asarray(clean_mask, dtype=np.float64) if self.occam_on else np.ones((64, 64))

    def _goal_from_mindiff(self, md, ep_med, std_ep=None):
        mdm = md * self.clean_mask * (1.0 if std_ep is None else (std_ep < 6.0))
        sm = mdm >= max(25.0, 0.60 * float(mdm.max()))
        w = np.where(sm, mdm, 0.0)
        ep_bg = self.bg_empty.copy()
        if float(w.sum()) < 5.0:
            return np.array([0.0, 0.0]), ep_bg, False
        ep_bg[sm] = ep_med[sm]
        return np.array(_centroid(w)), ep_bg, True

    def _encode(self, img, ep_bg=None):
        cm = self.clean_mask
        if self.mode == "rotary_goal":
            eb = self.bg_empty if ep_bg is None else ep_bg
            ax, ay, L1, L2, rg = (self.geom[k] for k in ("ax", "ay", "L1", "L2", "rg"))
            w = np.maximum(0.0, (img - eb).mean(axis=2) - 25.0) * cm
            wi = w * ((rg >= 0.025) & (rg <= 0.95 * L1))
            ix, iy = _centroid(wi if float(wi.sum()) >= 1e-3 else w)
            th1 = math.atan2(iy - ay, ix - ax)
            ex, ey = ax + L1 * math.cos(th1), ay + L1 * math.sin(th1)
            ux, uy = ex - ax, ey - ay
            tp = np.clip(((C_GRID - ax) * ux + (R_GRID - ay) * uy) / max(1e-6, L1 * L1), 0.0, 1.0)
            wd = w * (np.hypot(C_GRID - (ax + tp * ux), R_GRID - (ay + tp * uy)) > 0.028)
            if float(wd.sum()) < 5.0:
                wd = w * (rg > L1)
            if float(wd.sum()) < 5.0:
                th2 = th1 + math.pi
            else:
                fx, fy = _centroid(wd)
                th2 = math.atan2(fy - ey, fx - ex)
            return np.array([th1, th2, ex + L2 * math.cos(th2), ey + L2 * math.sin(th2)], dtype=np.float64)
        w_rgb, y_rail, band_c = self.geom["w_rgb"], self.geom["y_rail"], self.geom["band_c"]
        w = np.maximum(0.0, np.tensordot(img - self.bg_empty, w_rgb, axes=([2], [0])) - 18.0) * cm
        wc = (w * band_c) ** 2
        xc = _centroid(wc if float(wc.sum()) >= 5.0 else w)[0]
        dp = np.hypot(C_GRID - xc, R_GRID - y_rail)
        wp = w * (dp > (4.0 / 63.0)) * (dp < 0.45)
        px, py = _centroid(wp * dp if float(wp.sum()) >= 2.0 else w)
        return np.array([xc, math.atan2(px - xc, -(py - y_rail)), px, py], dtype=np.float64)

    def _diff2(self, a, b):
        return np.array([_wrap(a[0] - b[0]) if self.mode == "rotary_goal" else (a[0] - b[0]), _wrap(a[1] - b[1])])

    def _rollout_single(self, z_prev, z_cur, act_seq):
        c0, c1 = z_cur[0], z_cur[1]
        v0, v1 = self._diff2(z_cur, z_prev)
        if self.mode == "rotary_goal":
            W = self.W_dyn
            for a in act_seq:
                psi = _wrap(c1 - c0)
                acc = np.array([v0, v1, math.sin(psi), math.cos(psi), float(a[0]), float(a[1]), 1.0]) @ W
                v0, v1 = float(np.clip(v0 + acc[0], -0.8, 0.8)), float(np.clip(v1 + acc[1], -0.8, 0.8))
                c0, c1 = c0 + v0, c1 + v1
            return np.array([c0, c1])
        p = self.W_dyn
        for a in act_seq:
            u, st, co = float(a[0]), math.sin(c1), math.cos(c1)
            v0 = float(np.clip(v0 + p[0] * v0 + p[1] * st + p[2] * u + p[3], -0.22, 0.22))
            v1 = float(np.clip(v1 + p[4] * v1 + p[5] * st + p[6] * (co * u) + p[7], -0.85, 0.85))
            c0, c1 = float(np.clip(c0 + v0, -0.45, 0.45)), c1 + v1
        return np.array([c0, c1])

    def _commit_model_bits(self, n_weights, n_out):
        self.model_bits = int4_packed_bits(n_weights, n_scales=n_out, scale_bits=8, header_bits=16)
        if self.occam_on:
            rec = FlowRecord(rid="dyn_model", bits=self.model_bits, tier="activation")
            if "dyn_model" in self.fw.pool.records:
                self.fw.edits.takeover_swap([rec], ["dyn_model"], ledger_saving=2.0, referee_ok=True)
            else:
                self.fw.edits.refine(rec, ledger_saving=2.0, referee_ok=True)

    def _calibrate_sig3(self, seqs_za):
        errs = [np.abs(self._diff2(Z[i + 3], self._rollout_single(Z[i - 1], Z[i], A[i : i + 3])))
                for Z, A in seqs_za for i in range(1, len(Z) - 4, 2)
                if not (self.mode == "slide_pendulum" and max(abs(Z[i + h][0]) for h in range(4)) > 0.42)]
        if len(errs) >= 6:
            fl = [0.06, 0.14] if self.mode == "rotary_goal" else [0.025, 0.14]
            self.sig_3 = np.maximum(np.percentile(np.array(errs), 85, axis=0), fl)

    def _fit_dynamics(self, seqs_za):
        if self.mode == "rotary_goal":
            X, Y = [], []
            for Z, A in seqs_za:
                for i in range(1, len(Z) - 1):
                    v1, v2 = _wrap(Z[i][0] - Z[i - 1][0]), _wrap(Z[i][1] - Z[i - 1][1])
                    n1, n2 = _wrap(Z[i + 1][0] - Z[i][0]), _wrap(Z[i + 1][1] - Z[i][1])
                    if max(abs(v1), abs(v2), abs(n1), abs(n2)) > 1.2:
                        continue
                    psi = _wrap(Z[i][1] - Z[i][0])
                    X.append([v1, v2, math.sin(psi), math.cos(psi), float(A[i][0]), float(A[i][1]), 1.0])
                    Y.append([n1 - v1, n2 - v2])
            if len(X) < 10:
                return
            Xa, Ya = np.array(X), np.array(Y)
            self.W_dyn = np.linalg.solve(Xa.T @ Xa + 0.05 * np.eye(7), Xa.T @ Ya)
            self._calibrate_sig3(seqs_za)
            self._commit_model_bits(self.W_dyn.size, 2)
            return
        H_sh, wins = 6, []
        for Z, A in seqs_za:
            stride = 1 if len(Z) < 60 else 2
            for i in range(1, len(Z) - H_sh - 1, stride):
                if max(abs(Z[i + h][0]) for h in range(-1, H_sh + 1)) > 0.44:
                    continue
                wins.append((
                    Z[i][0], Z[i][0] - Z[i - 1][0], Z[i][1], _wrap(Z[i][1] - Z[i - 1][1]),
                    np.array([float(A[i + h][0]) for h in range(H_sh)]),
                    np.array([Z[i + 1 + h][0] for h in range(H_sh)]), np.array([Z[i + 1 + h][1] for h in range(H_sh)]),
                ))
        if len(wins) < 5:
            return
        x0, vx0, t0, wt0 = (np.array([w[j] for w in wins]) for j in range(4))
        U, Xt, Tt = (np.stack([w[j] for w in wins]) for j in (4, 5, 6))
        def _res(p):
            cx, cvx, ct, cwt, rs = x0.copy(), vx0.copy(), t0.copy(), wt0.copy(), []
            for h in range(H_sh):
                st, co, u = np.sin(ct), np.cos(ct), U[:, h]
                cvx = np.clip(cvx + p[0] * cvx + p[1] * st + p[2] * u + p[3], -0.25, 0.25)
                cwt = np.clip(cwt + p[4] * cwt + p[5] * st + p[6] * (co * u) + p[7], -0.9, 0.9)
                cx, ct = cx + cvx, ct + cwt
                rs.extend([(cx - Xt[:, h]) * 6.0, np.sin(ct - Tt[:, h])])
            rs.append(0.05 * p)
            return np.concatenate(rs)
        p = np.zeros(8) if self.W_dyn is None else self.W_dyn.copy()
        lam, r0 = 1e-2, _res(p)
        c0 = float(r0 @ r0)
        for _ in range(16):
            J = np.column_stack([(_res(p + 1e-4 * np.eye(8)[j]) - r0) / 1e-4 for j in range(8)])
            st = np.linalg.solve(J.T @ J + lam * np.eye(8), -J.T @ r0)
            rt = _res(p + st)
            if float(rt @ rt) < c0:
                p, r0, c0, lam = p + st, rt, float(rt @ rt), max(1e-5, lam * 0.3)
                if np.linalg.norm(st) < 1e-5:
                    break
            else:
                lam *= 5.0
        self.W_dyn = p
        self._calibrate_sig3(seqs_za)
        self._commit_model_bits(8, 2)

    def fit_from_warmup(self, ep_data):
        all_im = np.concatenate([x[0] for x in ep_data], axis=0)
        self.bg_empty, cm = np.median(all_im, axis=0), self.clean_mask
        goals, ep_bgs = [], []
        for imgs, _, _ in ep_data:
            std_e = np.std(imgs, axis=0).mean(axis=2)
            g, eb, _ = self._goal_from_mindiff(np.min(np.linalg.norm(imgs - self.bg_empty[None], axis=3), axis=0), np.median(imgs, axis=0), std_e)
            goals.append(g); ep_bgs.append(eb)
        self.mode = "rotary_goal" if (self.act_dim >= 2 and float(np.std(np.array(goals), axis=0).max()) > 0.02) else "slide_pendulum"
        if self.mode == "rotary_goal":
            ex_max = np.max((all_im - self.bg_empty[None]).mean(axis=3), axis=0) * cm
            pts = ex_max > (35.0 if np.any(ex_max > 35.0) else max(5.0, 0.5 * float(ex_max.max())))
            ax, ay = 0.5 * (float(C_GRID[pts].min()) + float(C_GRID[pts].max())), 0.5 * (float(R_GRID[pts].min()) + float(R_GRID[pts].max()))
            rg = np.hypot(C_GRID - ax, R_GRID - ay)
            rmax = max(0.15, float(np.percentile(rg[pts], 98)))
            self.geom = {"ax": ax, "ay": ay, "L1": 0.50 * rmax, "L2": 0.48 * rmax, "rg": rg}
        else:
            diff = np.linalg.norm(all_im - self.bg_empty[None], axis=3) * cm[None]
            std_m = np.std(all_im, axis=0).mean(axis=2) * cm
            bm = (diff > 22.0) & (((all_im - self.bg_empty[None]).mean(axis=3) * cm[None]) > 5.0)
            bpx = (std_m < 2.0) & (cm > 0.5)
            bg_rgb = self.bg_empty[bpx].mean(axis=0) if bpx.any() else np.median(self.bg_empty[cm > 0.5], axis=0)
            fg_rgb = all_im[bm].mean(axis=0) if bm.sum() > 10 else np.array([150.0, 120.0, 80.0])
            w_rgb = (fg_rgb - bg_rgb) / (np.linalg.norm(fg_rgb - bg_rgb) + 1e-6)
            proj = np.maximum(0.0, np.tensordot(all_im - self.bg_empty[None], w_rgb, axes=([3], [0])) - 18.0) * cm[None]
            y_rail = float(R_GRID[int(np.argmax(proj.mean(axis=(0, 2)))), 0])
            self.geom = {"w_rgb": w_rgb, "y_rail": y_rail, "band_c": np.abs(R_GRID - y_rail) <= (2.5 / 63.0)}
        self.dyn_buf, self.rew_buf = [], []
        for (imgs, acts, rews), g, eb in zip(ep_data, goals, ep_bgs):
            Z = [self._encode(im, eb) for im in imgs]
            self.dyn_buf.append((Z, list(acts)))
            for i, rv in enumerate(rews):
                z = Z[i + 1]
                feat = ([math.exp(-10.0 * ((z[2] - g[0]) ** 2 + (z[3] - g[1]) ** 2)), 1.0] if self.mode == "rotary_goal"
                        else [0.5 * (1.0 + math.cos(z[1])) * math.exp(-6.0 * z[0] ** 2), 1.0])
                self.rew_buf.append((feat, float(rv)))
        self._fit_dynamics(self.dyn_buf)
        Xr, Yr = np.array([x[0] for x in self.rew_buf]), np.array([x[1] for x in self.rew_buf])
        self.W_rew = np.linalg.solve(Xr.T @ Xr + 0.02 * np.eye(Xr.shape[1]), Xr.T @ Yr)

    def plan_action(self, z_prev, z_cur, goal_xy, mu_prev, H=14, Np=80):
        if self.W_dyn is None or self.W_rew is None:
            return self.rng.uniform(-1.0, 1.0, size=self.act_dim), np.zeros((H, self.act_dim))
        mu_a, sd_a, Wr = np.vstack([mu_prev[1:], np.zeros((1, self.act_dim))]), np.ones((H, self.act_dim)) * 0.80, self.W_rew
        if self.mode == "rotary_goal":
            t1, t2, v1, v2 = z_cur[0], z_cur[1], _wrap(z_cur[0] - z_prev[0]), _wrap(z_cur[1] - z_prev[1])
            ax, ay, L1, L2, W = self.geom["ax"], self.geom["ay"], self.geom["L1"], self.geom["L2"], self.W_dyn
            for _ in range(2):
                U = np.clip(mu_a[None] + sd_a[None] * self.rng.standard_normal((Np, H, self.act_dim)), -1.0, 1.0)
                c1, c2, w1, w2, sc = np.full(Np, t1), np.full(Np, t2), np.full(Np, v1), np.full(Np, v2), np.zeros(Np)
                for h in range(H):
                    psi = c2 - c1
                    acc = np.column_stack([w1, w2, np.sin(psi), np.cos(psi), U[:, h, 0], U[:, h, 1], np.ones(Np)]) @ W
                    w1, w2 = np.clip(w1 + acc[:, 0], -0.8, 0.8), np.clip(w2 + acc[:, 1], -0.8, 0.8)
                    c1, c2 = c1 + w1, c2 + w2
                    d2 = (ax + L1 * np.cos(c1) + L2 * np.cos(c2) - goal_xy[0]) ** 2 + (ay + L1 * np.sin(c1) + L2 * np.sin(c2) - goal_xy[1]) ** 2
                    sc += Wr[0] * np.exp(-10.0 * d2) + Wr[1]
                el = U[np.argsort(sc)[-10:]]
                mu_a, sd_a = el.mean(axis=0), np.maximum(el.std(axis=0), 0.12)
            return mu_a[0].copy(), mu_a
        xc, th, vx, wt, p = z_cur[0], z_cur[1], z_cur[0] - z_prev[0], _wrap(z_cur[1] - z_prev[1]), self.W_dyn
        for _ in range(2):
            U = np.clip(mu_a[None] + sd_a[None] * self.rng.standard_normal((Np, H, self.act_dim)), -1.0, 1.0)
            cx, ct, cvx, cwt, sc = np.full(Np, xc), np.full(Np, th), np.full(Np, vx), np.full(Np, wt), np.zeros(Np)
            for h in range(H):
                u, st, co = U[:, h, 0], np.sin(ct), np.cos(ct)
                cvx = np.clip(cvx + p[0] * cvx + p[1] * st + p[2] * u + p[3], -0.22, 0.22)
                cwt = np.clip(cwt + p[4] * cwt + p[5] * st + p[6] * (co * u) + p[7], -0.85, 0.85)
                cx, ct = np.clip(cx + cvx, -0.45, 0.45), ct + cwt
                sc += Wr[0] * (0.5 * (1.0 + np.cos(ct)) * np.exp(-6.0 * cx * cx)) + Wr[1]
            el = U[np.argsort(sc)[-12:]]
            mu_a, sd_a = el.mean(axis=0), np.maximum(el.std(axis=0), 0.14)
        return mu_a[0].copy(), mu_a

    def check_shift_and_retire(self, step_t, Z_hist, A_hist):
        """Layer 2A immutable RestartSupermartingaleR H=3 shift guard -> (refuted, sign_flip)."""
        if (not self.occam_on) or self.W_dyn is None or len(Z_hist) < 5 or len(A_hist) < 3:
            return False, False
        z0, z1, zt, a_seq = Z_hist[-5], Z_hist[-4], Z_hist[-1], A_hist[-3:]
        if self.mode == "slide_pendulum" and max(abs(Z_hist[-k][0]) for k in range(1, 5)) > 0.42:
            return False, False
        zh = self._rollout_single(z0, z1, a_seq)
        z_zero = self._rollout_single(z0, z1, [np.zeros(self.act_dim)] * 3)
        dp, do = self._diff2(zh, z_zero) / self.sig_3, self._diff2(zt, z_zero) / self.sig_3
        err_n = float(np.sqrt(np.mean((self._diff2(zt, zh) / self.sig_3) ** 2)))
        dp_n, alpha = float(np.dot(dp, dp)), 1.0
        if dp_n > 0.12:
            alpha = float(np.dot(do, dp)) / dp_n
            p_pred = 0.85 if (alpha >= 0.35 and err_n < 2.8) else (0.25 if alpha >= 0.0 else 0.10)
        elif err_n > 2.8:
            p_pred = 0.22
        else:
            return False, False
        self.fw.referee_r.observe_refute("dyn_model", p_pred=p_pred, p_alt=0.42)
        if self.fw.referee_r.is_refuted("dyn_model"):
            self.n_refutes += 1
            self.refute_steps.append(int(step_t))
            if "dyn_model" in self.fw.pool.records:
                self.fw.edits.freeze_or_retire("dyn_model", referee_refuted=True)
            self.fw.referee_r.mark_evicted("dyn_model")
            self.dyn_buf = []
            if alpha < 0.05:
                self.W_dyn = None
            self.fw.verify_redlines()
            return True, (alpha < 0.05)
        return False, False
