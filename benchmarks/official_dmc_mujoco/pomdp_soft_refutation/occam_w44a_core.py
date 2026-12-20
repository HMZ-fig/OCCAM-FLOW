"""OCCAM-FLOW v4 Core: Soft Refutation (Fixed-Share + L2-Shrunk Prior) &
True POMDP Recurrent Latent Memory (RecurrentLatentOrgan) (Wave 44 Track w44a).

Strict Architectural Invariants (AST-Audited):
  - ZERO simulator imports or state access (no banned simulator symbols).
  - Receives ONLY raw 64x64x3 RGB pixels, own actions, and scalar rewards.
  - Imports frozen Layer 1/2 (wave40), ContinuationAgeGate (wave41), and
    FixedShareOrganRouter / IntervalAbstentionGuard (wave43) READ-ONLY.
"""
from fractions import Fraction
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(_REPO_ROOT),
    str(_REPO_ROOT / "occam_flow" / "layer3_organs"),
    str(_REPO_ROOT / "benchmarks" / "primal_dual_scaling"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from occam_v3.axiom_core import (  # noqa: E402
    AtomicEdits,
    FlatBitPool,
    FlowRecord,
    LedgerJ,
    int4_packed_bits,
)
from occam_v3.referee_probe import (  # noqa: E402
    AutoMacroStepCalibrator,
    Layer2AdaptiveConfig,
    LocalSNRNormalizer,
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
    solve_ripr,
)
from organ_sdk.burst_gates import ContinuationAgeGate  # noqa: E402
from primal_dual_scaler import (  # noqa: E402
    FixedShareOrganRouter,
    IntervalAbstentionGuard,
    quantize_module_int4_inplace,
)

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


def _to_dyadic_fraction(val, denom=1024):
    k = max(1, min(int(denom), int(round(float(val) * denom))))
    return Fraction(k, denom)


class OccamVisualFirewall:
    """Layer 1+2 Causal Visual Firewall (frozen wave40 solve_ripr + R)."""

    def __init__(self, capacity_bits=4096, outlet_bits=2048, refute_bits=6.5, cfg=None):
        self.pool = FlatBitPool(capacity_bits=capacity_bits, outlet_bits=outlet_bits)
        self.ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
        self.edits = AtomicEdits(self.pool, self.ledger)
        self.referee_r = RestartSupermartingaleR(refute_bits=refute_bits, gamma=0.85)
        self.cfg = Layer2AdaptiveConfig() if cfg is None else cfg
        self.macro_cal = AutoMacroStepCalibrator(self.cfg)
        self.snr_norm = LocalSNRNormalizer(self.cfg)
        self._redline_snap = snapshot_redlines(referee_r=self.referee_r)
        self.active_patches, self.decoy_patches = [], []
        self.active_mask = np.zeros((64, 64), dtype=bool)
        self.clean_mask = np.ones((64, 64), dtype=np.float64)
        self.saccade_frozen = False
        self.region_certified = False

    def verify_redlines(self):
        return assert_redlines_intact(self._redline_snap, referee_r=self.referee_r)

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
                            v_obs = float(((ev[r0:r1, c0:c1] - av[r0:r1, c0:c1]) * tmpl).sum())
                            self.referee_r.observe_channel(rid, int(mv), q3(v_obs))
                        if self.referee_r.is_certified(rid):
                            is_cert = True
                            cert.append((idx, float(ripr.b_bits)))
            if (not is_cert) and info["within_var"] >= float(decoy_var_thresh) and info["local_snr"] < 0.5:
                decoys.append(idx)
        self.active_patches = [i for i, _ in cert]
        self.decoy_patches = list(decoys)
        self.active_mask = _patches_to_mask(self.active_patches, dtype=bool, fill=False, val=True)
        self.clean_mask = _patches_to_mask(self.decoy_patches, dtype=np.float64, fill=1.0, val=0.0)
        # Rotation-invariant clean-region Layer 2A solve_ripr + R check (strictly inside clean_mask!)
        cm = self.clean_mask

        def _clean_observables(a_im, e_im):
            # Signed frame difference cancels all static landmarks (e.g. reacher target!)
            diff = (e_im - a_im).mean(axis=2) * cm
            w_to = np.maximum(0.0, diff - 2.0)
            w_fr = np.maximum(0.0, -diff - 2.0)
            if float(w_to.sum()) < 1.0 or float(w_fr.sum()) < 1.0:
                return (0.0, 0.0)
            xf, yf = _centroid(w_fr)
            xt, yt = _centroid(w_to)
            return (xt - xf, xf * yt - yf * xt)

        self.region_certified = len(cert) > 0
        if not self.region_certified:
            obs_pos = [_clean_observables(a, e) for a, e in pos_d]
            obs_neg = [_clean_observables(a, e) for a, e in neg_d]
            for ax_i, name in enumerate(("clean_dx", "clean_dth")):
                vp = [o[ax_i] for o in obs_pos]
                vn = [o[ax_i] for o in obs_neg]
                sgn = 1.0 if (np.mean(vp) >= np.mean(vn)) else -1.0
                dp_s = [sgn * v for v in vp]
                dn_s = [sgn * v for v in vn]
                thr = max(1e-4, 0.25 * float(np.median([abs(v) for v in dp_s + dn_s])))
                q3 = lambda v: 0 if v < -thr else (2 if v > thr else 1)
                q = [[(0.5 + sum(q3(v) == y for v in lst)) / (len(lst) + 1.5) for y in range(3)] for lst in (dn_s, dp_s)]
                ripr = solve_ripr(q, [0.5, 0.5], include_indep=True)
                if ripr.b_bits >= 0.05:
                    self.referee_r.register_channel(name, q, price_bits=min(price_bits, 6.0), lam=[0.5, 0.5])
                    for av, ev, mv in val_pairs:
                        ov = sgn * _clean_observables(av, ev)[ax_i]
                        self.referee_r.observe_channel(name, int(mv), q3(ov))
                    if self.referee_r.is_certified(name):
                        self.region_certified = True
                        break
        if (cert or self.region_certified) and "saccade_8b" not in self.pool.records:
            p_rec = FlowRecord(rid="topo_plastic", bits=min(32, max(16, 4 * max(1, len(cert)))), tier="topology")
            sav = sum(b for _, b in cert) if cert else 2.0
            if self.edits.refine(p_rec, ledger_saving=sav, referee_ok=True).ok:
                f_rec = FlowRecord(rid="saccade_8b", bits=8, tier="topology", frozen=True)
                self.saccade_frozen = self.edits.freeze_or_retire("topo_plastic", frozen_record=f_rec).ok
        self.verify_redlines()
        var_scores.sort(reverse=True)
        return {
            "active_patches": list(self.active_patches),
            "decoy_patches": list(self.decoy_patches),
            "region_certified": bool(self.region_certified),
            "naive_top4_patches": [i for _, i in var_scores[:4]],
            "used_bits": self.pool.used_bits,
            "saccade_frozen": self.saccade_frozen,
        }


class SoftRefutationBank:
    """Part 1 (Gap 3 Fix): Soft Refutation via ORDERED.md FixedShareOrganRouter
    + Adaptive L2-Shrunk Warm Prior.

    Candidate 0: Frozen pre-shift organ (low-variance Jacobian preserved).
    Candidate 1: L2-shrunk warm-prior post-shift organ (prior weight kappa(alpha)
                 shrinks to 0 immediately on sign-flip R3, anchors control gains
                 while freeing gravity/drift/bias on sign-preserving R4).
    Candidate 2: Unregularized fast post-shift organ (rapid polarity-flip tracker).
    """

    def __init__(self, w_pre, horizon_n=300, alpha_init=1.0, fisher_pre=None):
        self.candidates = [w_pre.copy(), w_pre.copy(), w_pre.copy()]
        self.fisher_pre = None if fisher_pre is None else fisher_pre.copy()
        self.fitted_post = False
        self.alpha_ema = float(alpha_init)
        self.router = FixedShareOrganRouter(n_organs=3, horizon_n=max(20, int(horizon_n)), exact=True)
        self.factors_log = []
        self.last_weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    @staticmethod
    def prior_kappa(alpha_val):
        """Smooth sign-agreement gate: 0.0 for alpha <= 0.05 (R3), -> 1.0 for R4."""
        u = max(0.0, min(1.0, (float(alpha_val) - 0.05) / 0.55))
        return u * u

    def update_alpha(self, alpha_obs):
        self.alpha_ema = 0.65 * self.alpha_ema + 0.35 * float(alpha_obs)
        return self.alpha_ema

    def set_post_candidates(self, w_shrunk, w_fast):
        if w_shrunk is not None:
            self.candidates[1] = w_shrunk.copy()
        if w_fast is not None:
            self.candidates[2] = w_fast.copy()
        self.fitted_post = True

    def observe_transition(self, one_step_errs):
        """Update FixedShareOrganRouter from strictly observed one-step residuals."""
        if not self.fitted_post:
            return self.last_weights
        facs = [_to_dyadic_fraction(math.exp(-0.5 * min(float(e2), 12.0)), denom=1024) for e2 in one_step_errs]
        self.router.step(facs)
        self.factors_log.append(tuple(float(f) for f in facs))
        self.last_weights = tuple(float(w) for w in self.router.weights)
        return self.last_weights

    def replay_history(self, err_rows):
        """Reset router and replay post-shift one-step residuals cleanly after first refit."""
        self.router.reset()
        self.factors_log = []
        for row in err_rows:
            self.observe_transition(row)
        return self.last_weights

    def routed_weights_param(self):
        """Linear-in-weights Fixed-Share predictive mean parameter (1x MPC compute)."""
        if not self.fitted_post:
            return self.candidates[0]
        w0, w1, w2 = self.last_weights
        return w0 * self.candidates[0] + w1 * self.candidates[1] + w2 * self.candidates[2]

    def verify_regret_bound(self, max_switches=2):
        """Verify exact deterministic Codex ORDERED.md switching regret inequality."""
        n = len(self.factors_log)
        if n == 0:
            return {"steps": 0, "bound_ok": True, "max_violation_bits": 0.0, "state_bits": self.router.state_bits}
        best_s = FixedShareOrganRouter.best_switching_log2(self.factors_log, max_switches=max_switches)
        mix_l2 = self.router.exact_log2_wealth()
        max_viol = -math.inf
        for s in range(max_switches + 1):
            regret = best_s[s] - mix_l2
            bound = self.router.regret_bound(n, s)
            max_viol = max(max_viol, regret - bound)
        return {
            "steps": n,
            "bound_ok": bool(max_viol <= 1e-7),
            "max_violation_bits": round(float(max_viol), 6),
            "state_bits": int(self.router.state_bits),
            "final_shares": tuple(int(x) for x in self.router.shares),
            "final_weights": [round(float(x), 4) for x in self.last_weights],
        }


class LatentBeliefGRU(nn.Module):
    """Compact PyTorch GRUCell residual latent belief filter (int4-quantizable)."""

    def __init__(self, in_dim=11, hidden_dim=6):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru = nn.GRUCell(self.in_dim, self.hidden_dim)
        self.pred_head = nn.Linear(self.hidden_dim, 2, bias=False)
        self.reanchor_head = nn.Linear(self.hidden_dim, 2, bias=False)
        nn.init.zeros_(self.pred_head.weight)
        nn.init.zeros_(self.reanchor_head.weight)

    def forward_step(self, x_in, h_prev):
        h_next = self.gru(x_in, h_prev)
        dv_pred = 0.20 * torch.tanh(self.pred_head(h_next))
        dv_reanch = 0.45 * torch.tanh(self.reanchor_head(h_next))
        return h_next, dv_pred, dv_reanch


class RecurrentLatentOrgan:
    """Part 2 (Gap 2 Fix): Layer-3 POMDP Recurrent Latent Memory inside FlatBitPool.

    - Strictly gated by Layer 2A solve_ripr certification (never absorbs decoys).
    - Strictly accounted in Layer 1 FlatBitPool via int4_packed_bits (frozen int4).
    - Tracks blackout age via BURST.md ContinuationAgeGate (immediate discharge
      past max_age_horizon) and flags unobservable drift via REVISION.md
      IntervalAbstentionGuard with zero hallucinated certainty.
    """

    def __init__(
        self,
        mode,
        act_dim,
        ripr_certified=True,
        hidden_dim=6,
        max_age_horizon=12,
        short_horizon=6,
    ):
        self.mode = str(mode)
        self.act_dim = int(act_dim)
        self.ripr_certified = bool(ripr_certified)
        self.hidden_dim = int(hidden_dim)
        self.max_age_horizon = int(max_age_horizon)
        self.short_horizon = int(short_horizon)
        self.net = None
        self.admitted = False
        self.packed_bits = 0
        # Monotone reliability poset guard (U=certified+fresh, V=discharged/blind)
        self.abstention_guard = IntervalAbstentionGuard(
            positives_u=(0b0111,),
            negatives_v=(0b0001, 0b0000),
        )
        self.reset_belief(np.zeros(2), np.zeros(2))

    def reset_belief(self, pos0, vel0):
        self.pos = np.asarray(pos0[:2], dtype=np.float64).copy()
        self.vel = np.asarray(vel0[:2], dtype=np.float64).copy()
        self.last_vis_pos = self.pos.copy()
        self.h = torch.zeros((1, self.hidden_dim), dtype=torch.float32)
        self.age = 0
        self.consec_black = 0
        self.n_discharged = 0
        self.first_discharge_step = None
        self.guard_counts = {"FORCED_POS": 0, "ABSTAIN_PROBE": 0, "FORCED_NEG": 0}
        self.blind_guard_counts = {"FORCED_POS": 0, "ABSTAIN_PROBE": 0, "FORCED_NEG": 0}

    def _feat_vec(self, pos, vel, act, vis_flag, innov):
        a0 = float(act[0]) if len(act) > 0 else 0.0
        a1 = float(act[1]) if len(act) > 1 else 0.0
        if self.mode == "rotary_goal":
            p4 = [math.sin(pos[0]), math.cos(pos[0]), math.sin(pos[1]), math.cos(pos[1])]
        else:
            p4 = [float(pos[0]), math.sin(pos[1]), math.cos(pos[1]), 0.0]
        return np.array(
            p4 + [float(vel[0]), float(vel[1]), a0, a1, float(vis_flag), float(innov[0]), float(innov[1])],
            dtype=np.float32,
        )

    def _clip_vel(self, vel):
        if self.mode == "rotary_goal":
            return np.clip(vel, -0.8, 0.8)
        return np.array([float(np.clip(vel[0], -0.22, 0.22)), float(np.clip(vel[1], -0.85, 0.85))], dtype=np.float64)

    def _advance_pos(self, pos, vel):
        if self.mode == "rotary_goal":
            return np.array([_wrap(pos[0] + vel[0]), _wrap(pos[1] + vel[1])], dtype=np.float64)
        return np.array([float(np.clip(pos[0] + vel[0], -0.45, 0.45)), _wrap(pos[1] + vel[1])], dtype=np.float64)

    def _diff2(self, a, b):
        return np.array(
            [_wrap(a[0] - b[0]) if self.mode == "rotary_goal" else (a[0] - b[0]), _wrap(a[1] - b[1])],
            dtype=np.float64,
        )

    def _dyn_acc_torch(self, pos, vel, act, w_t):
        if self.mode == "rotary_goal":
            psi = pos[:, 1] - pos[:, 0]
            feat = torch.stack(
                [vel[:, 0], vel[:, 1], torch.sin(psi), torch.cos(psi), act[:, 0], act[:, 1], torch.ones_like(psi)],
                dim=1,
            )
            return feat @ w_t
        st, co, u = torch.sin(pos[:, 1]), torch.cos(pos[:, 1]), act[:, 0]
        dv0 = w_t[0] * vel[:, 0] + w_t[1] * st + w_t[2] * u + w_t[3]
        dv1 = w_t[4] * vel[:, 1] + w_t[5] * st + w_t[6] * (co * u) + w_t[7]
        return torch.stack([dv0, dv1], dim=1)

    def _feat_batch_torch(self, pos, vel, act, vis_val, innov):
        if self.mode == "rotary_goal":
            p4 = [torch.sin(pos[:, 0]), torch.cos(pos[:, 0]), torch.sin(pos[:, 1]), torch.cos(pos[:, 1])]
            a0, a1 = act[:, 0], act[:, 1]
        else:
            p4 = [pos[:, 0], torch.sin(pos[:, 1]), torch.cos(pos[:, 1]), torch.zeros_like(pos[:, 0])]
            a0, a1 = act[:, 0], torch.zeros_like(act[:, 0])
        vf = torch.full_like(a0, float(vis_val))
        return torch.stack(p4 + [vel[:, 0], vel[:, 1], a0, a1, vf, innov[:, 0], innov[:, 1]], dim=1)

    def fit_and_commit(self, seqs_za, w_dyn, fw, ripr_gate=True, seed=0):
        """Self-supervised masked-blackout GRU fit -> int4 quantize -> FlatBitPool."""
        if ripr_gate and not self.ripr_certified:
            self.admitted = False
            self.packed_bits = 0
            return {"admitted": False, "bits": 0, "reason": "blocked_ripr_uncertified"}
        if w_dyn is None:
            return {"admitted": False, "bits": 0, "reason": "no_base_dynamics"}
        L = 14
        Z_win, V_win, A_win = [], [], []
        for Z, A in seqs_za:
            for i in range(1, len(Z) - L - 1, 4):
                zs = np.array([Z[i + t][:2] for t in range(L + 1)], dtype=np.float32)
                vs = np.array([self._diff2(Z[i + t], Z[i + t - 1]) for t in range(L + 1)], dtype=np.float32)
                ac = np.array([A[i + t] for t in range(L)], dtype=np.float32)
                if np.max(np.abs(vs)) > 1.2:
                    continue
                Z_win.append(zs); V_win.append(vs); A_win.append(ac)
        if len(Z_win) < 4:
            return {"admitted": False, "bits": 0, "reason": "insufficient_windows"}
        if len(Z_win) > 52:
            idx_sub = np.linspace(0, len(Z_win) - 1, 52, dtype=int)
            Z_win = [Z_win[k] for k in idx_sub]
            V_win = [V_win[k] for k in idx_sub]
            A_win = [A_win[k] for k in idx_sub]
        Zt = torch.tensor(np.stack(Z_win), dtype=torch.float32)
        Vt = torch.tensor(np.stack(V_win), dtype=torch.float32)
        At = torch.tensor(np.stack(A_win), dtype=torch.float32)
        wt = torch.tensor(np.asarray(w_dyn, dtype=np.float32))
        torch.manual_seed(int(seed) + 4401)
        net = LatentBeliefGRU(in_dim=11, hidden_dim=self.hidden_dim)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-2, weight_decay=1e-3)
        B = Zt.shape[0]
        v_lim = (0.8, 0.8) if self.mode == "rotary_goal" else (0.22, 0.85)
        for _ in range(22):
            opt.zero_grad(set_to_none=True)
            h = torch.zeros((B, self.hidden_dim), dtype=torch.float32)
            pos, vel = Zt[:, 0, :], Vt[:, 0, :]
            loss = torch.tensor(0.0)
            for t in range(L):
                vis_next = (t < 3) or (t >= 8)
                acc = self._dyn_acc_torch(pos, vel, At[:, t, :], wt)
                v_pr = torch.stack(
                    [torch.clamp(vel[:, 0] + acc[:, 0], -v_lim[0], v_lim[0]),
                     torch.clamp(vel[:, 1] + acc[:, 1], -v_lim[1], v_lim[1])],
                    dim=1,
                )
                p_pr = pos + v_pr
                x_pr = self._feat_batch_torch(p_pr, v_pr, At[:, t, :], 0.0, torch.zeros_like(pos))
                h_pr, dv_pr, _ = net.forward_step(x_pr, h)
                v_bar = torch.stack(
                    [torch.clamp(v_pr[:, 0] + dv_pr[:, 0], -v_lim[0], v_lim[0]),
                     torch.clamp(v_pr[:, 1] + dv_pr[:, 1], -v_lim[1], v_lim[1])],
                    dim=1,
                )
                p_bar = pos + v_bar
                dp = p_bar - Zt[:, t + 1, :]
                if self.mode == "rotary_goal":
                    dp_err = torch.stack([2.0 * torch.sin(0.5 * dp[:, 0]), 2.0 * torch.sin(0.5 * dp[:, 1])], dim=1)
                else:
                    dp_err = torch.stack([dp[:, 0] * 4.0, 2.0 * torch.sin(0.5 * dp[:, 1])], dim=1)
                dv_err = v_bar - Vt[:, t + 1, :]
                w_loss = 2.0 if (not vis_next) else 0.5
                loss = loss + w_loss * (torch.mean(dp_err ** 2) + 0.5 * torch.mean(dv_err ** 2))
                if vis_next:
                    innov = torch.stack(
                        [torch.sin(Zt[:, t + 1, 0] - p_bar[:, 0]) if self.mode == "rotary_goal" else (Zt[:, t + 1, 0] - p_bar[:, 0]),
                         torch.sin(Zt[:, t + 1, 1] - p_bar[:, 1])],
                        dim=1,
                    )
                    x_ob = self._feat_batch_torch(Zt[:, t + 1, :], v_bar, At[:, t, :], 1.0, innov)
                    h, _, dv_ra = net.forward_step(x_ob, h)
                    if t == 8:
                        v_rec = v_bar + dv_ra + 0.30 * innov / 6.0
                        loss = loss + 3.0 * torch.mean((v_rec - Vt[:, t + 1, :]) ** 2)
                    pos, vel = Zt[:, t + 1, :], Vt[:, t + 1, :]
                else:
                    h, pos, vel = h_pr, p_bar, v_bar
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        bits, nw, ns = quantize_module_int4_inplace(net)
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        self.net = net
        self.packed_bits = int(bits)
        self.admitted = True
        if ripr_gate and fw is not None:
            rec = FlowRecord(rid="recurrent_latent_gru", bits=self.packed_bits, tier="activation", frozen=True)
            if "recurrent_latent_gru" in fw.pool.records:
                fw.edits.takeover_swap([rec], ["recurrent_latent_gru"], ledger_saving=3.0, referee_ok=True)
            else:
                fw.edits.refine(rec, ledger_saving=3.0, referee_ok=True)
            fw.pool.assert_invariants()
        return {"admitted": True, "bits": self.packed_bits, "n_weights": int(nw), "n_scales": int(ns)}

    @torch.no_grad()
    def step(self, step_t, act_prev, dyn_step_fn, obs_z=None, visible=True):
        """Advance recurrent latent belief (pos, vel, h) with ContinuationAgeGate
        and IntervalAbstentionGuard monitoring."""
        prev_age = self.age
        prev_consec = self.consec_black
        pos_pr, vel_pr = dyn_step_fn(self.pos, self.vel, act_prev)
        if self.net is not None:
            x_pr = torch.from_numpy(self._feat_vec(pos_pr, vel_pr, act_prev, 0.0, np.zeros(2))).unsqueeze(0)
            h_pr, dv_pr_t, _ = self.net.forward_step(x_pr, self.h)
            dv_pr = dv_pr_t.squeeze(0).numpy().astype(np.float64)
        else:
            h_pr, dv_pr = self.h, np.zeros(2, dtype=np.float64)
        vel_bar = self._clip_vel(vel_pr + dv_pr)
        pos_bar = self._advance_pos(self.pos, vel_bar)

        # BURST.md ContinuationAgeGate: retains iff age + 1 < max_age_horizon + 1
        self.age = ContinuationAgeGate.update_age(
            i=int(step_t),
            prev_age=self.age,
            event_hit=bool(visible),
            J=(int(step_t) + 1,),
            b_map={int(step_t) + 1: self.max_age_horizon + 1},
            r=self.max_age_horizon,
        )
        self.consec_black = 0 if visible else (prev_consec + 1)
        if (not visible) and (self.age is None):
            self.n_discharged += 1
            if self.first_discharge_step is None:
                self.first_discharge_step = int(step_t)

        # REVISION.md IntervalAbstentionGuard over 4-bit monotone reliability poset
        z_rel = (
            (1 if self.ripr_certified else 0)
            | (2 if self.age is not None else 0)
            | (4 if (self.age is not None and self.age <= self.short_horizon) else 0)
            | (8 if visible else 0)
        )
        gq = self.abstention_guard.query(z_rel)
        self.guard_counts[gq["status"]] += 1
        if not visible:
            self.blind_guard_counts[gq["status"]] += 1

        if visible and obs_z is not None:
            z2 = np.asarray(obs_z[:2], dtype=np.float64)
            innov = self._diff2(z2, pos_bar)
            if self.net is not None:
                x_ob = torch.from_numpy(self._feat_vec(z2, vel_bar, act_prev, 1.0, innov)).unsqueeze(0)
                h_ob, _, dv_ra_t = self.net.forward_step(x_ob, self.h)
                dv_ra = dv_ra_t.squeeze(0).numpy().astype(np.float64)
            else:
                h_ob, dv_ra = self.h, np.zeros(2, dtype=np.float64)
            self.h = h_ob
            if prev_consec == 0:
                # Kalman-smoothed visible velocity (denoises 1-px quantization; zero untrained dv_ra!)
                v_meas = self._diff2(z2, self.last_vis_pos)
                self.vel = self._clip_vel(0.85 * v_meas + 0.15 * vel_bar)
            else:
                # Reappearance after blackout: recurrent GRU velocity + innovation re-anchoring
                self.vel = self._clip_vel(vel_bar + dv_ra + 0.30 * innov / float(prev_consec + 1))
            self.pos = z2.copy()
            self.last_vis_pos = z2.copy()
        else:
            self.h = h_pr
            self.pos = pos_bar
            self.vel = vel_bar

        if self.mode == "rotary_goal":
            z_prev_virt = np.array([_wrap(self.pos[0] - self.vel[0]), _wrap(self.pos[1] - self.vel[1])], dtype=np.float64)
        else:
            z_prev_virt = np.array([self.pos[0] - self.vel[0], _wrap(self.pos[1] - self.vel[1])], dtype=np.float64)
        return self.pos.copy(), self.vel.copy(), z_prev_virt, gq


class OccamW44Agent:
    """Unified Pixel-Only World Model + Soft Refutation + POMDP Recurrent Memory."""

    def __init__(
        self,
        act_dim,
        occam_on=True,
        soft_refute=True,
        use_recurrent=False,
        seed=0,
        capacity_bits=4096,
        max_age_horizon=12,
    ):
        self.act_dim = int(act_dim)
        self.occam_on = bool(occam_on)
        self.soft_refute = bool(soft_refute)
        self.use_recurrent = bool(use_recurrent)
        self.max_age_horizon = int(max_age_horizon)
        self.rng = np.random.default_rng(int(seed))
        self.seed = int(seed)
        self.fw = OccamVisualFirewall(capacity_bits=capacity_bits, outlet_bits=2048, refute_bits=6.5)
        self.clean_mask = np.ones((64, 64), dtype=np.float64)
        self.bg_empty, self.mode, self.geom = None, None, {}
        self.W_dyn, self.W_rew, self.fisher_pre = None, None, None
        self.sig_3 = np.array([0.05, 0.15], dtype=np.float64)
        self.dyn_buf, self.rew_buf = [], []
        self.n_refutes, self.refute_steps, self.model_bits = 0, [], 0
        self.soft_bank = None
        self.recurrent_organ = None
        self.alpha_hist = []
        self.dp_do_hist = []
        self.fw.referee_r.register_stream("dyn_model", price_bits=6.5)

    def set_firewall_mask(self, clean_mask):
        self.clean_mask = np.asarray(clean_mask, dtype=np.float64) if self.occam_on else np.ones((64, 64))

    @staticmethod
    def is_frame_visible(img):
        """100% raw-pixel blackout detector (zero GT flag)."""
        return float(np.max(img)) > 5.0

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

    def _dyn_step_with(self, w_param, pos, vel, act):
        c0, c1, v0, v1 = float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1])
        if self.mode == "rotary_goal":
            psi = _wrap(c1 - c0)
            acc = np.array([v0, v1, math.sin(psi), math.cos(psi), float(act[0]), float(act[1]), 1.0]) @ w_param
            v0 = float(np.clip(v0 + acc[0], -0.8, 0.8))
            v1 = float(np.clip(v1 + acc[1], -0.8, 0.8))
            return np.array([_wrap(c0 + v0), _wrap(c1 + v1)]), np.array([v0, v1])
        p = w_param
        u, st, co = float(act[0]), math.sin(c1), math.cos(c1)
        v0 = float(np.clip(v0 + p[0] * v0 + p[1] * st + p[2] * u + p[3], -0.22, 0.22))
        v1 = float(np.clip(v1 + p[4] * v1 + p[5] * st + p[6] * (co * u) + p[7], -0.85, 0.85))
        return np.array([float(np.clip(c0 + v0, -0.45, 0.45)), _wrap(c1 + v1)]), np.array([v0, v1])

    def _rollout_single(self, z_prev, z_cur, act_seq, w_override=None):
        w_use = self.W_dyn if w_override is None else w_override
        pos = np.array([float(z_cur[0]), float(z_cur[1])], dtype=np.float64)
        vel = self._diff2(z_cur, z_prev)
        for a in act_seq:
            pos, vel = self._dyn_step_with(w_use, pos, vel, a)
        return pos

    def _commit_model_bits(self, n_weights, n_out, rid="dyn_model"):
        bits = int4_packed_bits(n_weights, n_scales=n_out, scale_bits=8, header_bits=16)
        if rid == "dyn_model":
            self.model_bits = bits
        if self.occam_on:
            rec = FlowRecord(rid=rid, bits=bits, tier="activation")
            if rid in self.fw.pool.records:
                self.fw.edits.takeover_swap([rec], [rid], ledger_saving=2.0, referee_ok=True)
            else:
                self.fw.edits.refine(rec, ledger_saving=2.0, referee_ok=True)
            self.fw.pool.assert_invariants()
        return bits

    def _calibrate_sig3(self, seqs_za):
        errs = [
            np.abs(self._diff2(Z[i + 3], self._rollout_single(Z[i - 1], Z[i], A[i : i + 3])))
            for Z, A in seqs_za for i in range(1, len(Z) - 4, 2)
            if not (self.mode == "slide_pendulum" and max(abs(Z[i + h][0]) for h in range(4)) > 0.42)
        ]
        if len(errs) >= 6:
            fl = [0.06, 0.14] if self.mode == "rotary_goal" else [0.025, 0.14]
            self.sig_3 = np.maximum(np.percentile(np.array(errs), 85, axis=0), fl)

    def _fit_dynamics_params(self, seqs_za, w_prior=None, kappa=0.0, p_init=None, fisher_pre=None, return_fisher=False):
        use_pr = (w_prior is not None) and (float(kappa) > 1e-9)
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
            if len(X) < 8:
                return (None, None) if return_fisher else None
            Xa, Ya = np.array(X), np.array(Y)
            if use_pr:
                s_vec = np.array([1.0, 1.0, 0.35, 0.35, 1.5, 1.5, 0.20])
                if fisher_pre is not None:
                    S = np.diag(s_vec)
                    P = (40.0 * float(kappa)) * (S @ fisher_pre @ S)
                else:
                    P = np.diag(float(kappa) * np.array([12.0, 12.0, 4.0, 4.0, 24.0, 24.0, 1.5]))
                W_out = np.linalg.solve(Xa.T @ Xa + P + 0.05 * np.eye(7), Xa.T @ Ya + P @ w_prior)
            else:
                W_out = np.linalg.solve(Xa.T @ Xa + 0.05 * np.eye(7), Xa.T @ Ya)
            if return_fisher:
                return W_out, (Xa.T @ Xa) / float(len(Xa))
            return W_out

        H_sh, wins = 6, []
        for Z, A in seqs_za:
            stride = 1 if len(Z) < 60 else 2
            for i in range(1, len(Z) - H_sh - 1, stride):
                if max(abs(Z[i + h][0]) for h in range(-1, H_sh + 1)) > 0.44:
                    continue
                wins.append((
                    Z[i][0], Z[i][0] - Z[i - 1][0], Z[i][1], _wrap(Z[i][1] - Z[i - 1][1]),
                    np.array([float(A[i + h][0]) for h in range(H_sh)]),
                    np.array([Z[i + 1 + h][0] for h in range(H_sh)]),
                    np.array([Z[i + 1 + h][1] for h in range(H_sh)]),
                ))
        if len(wins) < 4:
            return (None, None) if return_fisher else None
        x0, vx0, t0, wt0 = (np.array([w[j] for w in wins]) for j in range(4))
        U, Xt, Tt = (np.stack([w[j] for w in wins]) for j in (4, 5, 6))
        s_col = np.array([1.0, 0.55, 1.5, 0.85, 1.0, 0.55, 1.5, 0.85])
        L_lap = None
        if use_pr and fisher_pre is not None:
            eigv, eigvec = np.linalg.eigh(0.5 * (fisher_pre + fisher_pre.T))
            L_lap = math.sqrt(45.0 * float(kappa)) * (np.sqrt(np.maximum(eigv, 0.0))[:, None] * eigvec.T)
        gamma_fb = (math.sqrt(float(kappa)) * np.array([10.0, 2.5, 18.0, 4.0, 10.0, 2.5, 18.0, 4.0])) if use_pr else None

        def _data_res(p):
            cx, cvx, ct, cwt, rs = x0.copy(), vx0.copy(), t0.copy(), wt0.copy(), []
            for h in range(H_sh):
                st, co, u = np.sin(ct), np.cos(ct), U[:, h]
                cvx = np.clip(cvx + p[0] * cvx + p[1] * st + p[2] * u + p[3], -0.25, 0.25)
                cwt = np.clip(cwt + p[4] * cwt + p[5] * st + p[6] * (co * u) + p[7], -0.9, 0.9)
                cx, ct = cx + cvx, ct + cwt
                rs.extend([(cx - Xt[:, h]) * 6.0, np.sin(ct - Tt[:, h])])
            return np.concatenate(rs)

        def _res(p):
            rs = [_data_res(p), 0.05 * p]
            if use_pr:
                if L_lap is not None:
                    rs.append(L_lap @ (s_col * (p - w_prior)))
                else:
                    rs.append(gamma_fb * (p - w_prior))
            return np.concatenate(rs)

        p = (w_prior.copy() if use_pr else (np.zeros(8) if p_init is None else p_init.copy()))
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
        if return_fisher:
            rd0 = _data_res(p)
            Jd = np.column_stack([(_data_res(p + 1e-4 * np.eye(8)[j]) - rd0) / 1e-4 for j in range(8)])
            return p, (Jd.T @ Jd) / float(len(wins))
        return p

    def _fit_dynamics(self, seqs_za):
        w_new, h_new = self._fit_dynamics_params(seqs_za, w_prior=None, kappa=0.0, p_init=self.W_dyn, return_fisher=True)
        if w_new is None:
            return
        self.W_dyn = w_new
        if self.fisher_pre is None:
            self.fisher_pre = h_new
        self._calibrate_sig3(seqs_za)
        self._commit_model_bits(self.W_dyn.size, 2, rid="dyn_model")

    def fit_from_warmup(self, ep_data):
        all_im = np.concatenate([x[0] for x in ep_data], axis=0)
        self.bg_empty, cm = np.median(all_im, axis=0), self.clean_mask
        goals, ep_bgs = [], []
        for imgs, _, _ in ep_data:
            std_e = np.std(imgs, axis=0).mean(axis=2)
            g, eb, _ = self._goal_from_mindiff(
                np.min(np.linalg.norm(imgs - self.bg_empty[None], axis=3), axis=0),
                np.median(imgs, axis=0), std_e,
            )
            goals.append(g); ep_bgs.append(eb)
        self.mode = "rotary_goal" if (self.act_dim >= 2 and float(np.std(np.array(goals), axis=0).max()) > 0.02) else "slide_pendulum"
        if self.mode == "rotary_goal":
            ex_max = np.max((all_im - self.bg_empty[None]).mean(axis=3), axis=0) * cm
            pts = ex_max > (35.0 if np.any(ex_max > 35.0) else max(5.0, 0.5 * float(ex_max.max())))
            ax = 0.5 * (float(C_GRID[pts].min()) + float(C_GRID[pts].max()))
            ay = 0.5 * (float(R_GRID[pts].min()) + float(R_GRID[pts].max()))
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
        if self.use_recurrent:
            ripr_ok = bool(self.fw.region_certified) if self.occam_on else False
            self.recurrent_organ = RecurrentLatentOrgan(
                mode=self.mode, act_dim=self.act_dim, ripr_certified=ripr_ok,
                hidden_dim=6, max_age_horizon=self.max_age_horizon, short_horizon=6,
            )
            self.recurrent_organ.fit_and_commit(
                self.dyn_buf, self.W_dyn, self.fw, ripr_gate=self.occam_on, seed=self.seed,
            )

    def plan_action(self, z_prev, z_cur, goal_xy, mu_prev, H=14, Np=80, vel_override=None):
        if self.W_dyn is None or self.W_rew is None:
            return self.rng.uniform(-1.0, 1.0, size=self.act_dim), np.zeros((H, self.act_dim))
        mu_a = np.vstack([mu_prev[1:], np.zeros((1, self.act_dim))])
        sd_a = np.ones((H, self.act_dim)) * 0.80
        Wr = self.W_rew
        if self.mode == "rotary_goal":
            t1, t2 = z_cur[0], z_cur[1]
            v1, v2 = (vel_override[0], vel_override[1]) if vel_override is not None else (_wrap(z_cur[0] - z_prev[0]), _wrap(z_cur[1] - z_prev[1]))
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
        xc, th, p = z_cur[0], z_cur[1], self.W_dyn
        vx, wt = (vel_override[0], vel_override[1]) if vel_override is not None else (z_cur[0] - z_prev[0], _wrap(z_cur[1] - z_prev[1]))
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

    def _h3_err2(self, w_param, z0, z1, act_seq, z_tgt):
        z_hat = self._rollout_single(z0, z1, act_seq, w_override=w_param)
        d = self._diff2(z_tgt, z_hat) / self.sig_3
        return 0.5 * float(np.dot(d, d))

    def _partial_control_sign_align(self, w_pre, Z_win, A_win):
        """Frisch-Waugh-Lovell partial control-Jacobian sign check (immune to gravity/bias shifts)."""
        n = min(len(Z_win) - 1, len(A_win))
        if n < 10:
            return None
        X_rows, Y_rows = [], []
        for i in range(max(1, n - 24), n):
            v0 = self._diff2(Z_win[i], Z_win[i - 1])
            v1 = self._diff2(Z_win[i + 1], Z_win[i])
            if self.mode == "rotary_goal":
                psi = _wrap(Z_win[i][1] - Z_win[i][0])
                X_rows.append([float(A_win[i][0]), float(A_win[i][1]), v0[0], v0[1], math.sin(psi), math.cos(psi), 1.0])
            else:
                st, co = math.sin(Z_win[i][1]), math.cos(Z_win[i][1])
                X_rows.append([float(A_win[i][0]), float(co * A_win[i][0]), v0[0], v0[1], st, co, 1.0])
            Y_rows.append(v1 - v0)
        if len(X_rows) < 8:
            return None
        Xa, Ya = np.array(X_rows), np.array(Y_rows)
        B = np.linalg.solve(Xa.T @ Xa + 0.15 * np.eye(Xa.shape[1]), Xa.T @ Ya)
        if self.mode == "rotary_goal":
            u_new = B[0:2, :].ravel()
            u_pre = w_pre[4:6, :].ravel()
        else:
            u_new = np.array([B[0, 0], B[1, 1]], dtype=np.float64)
            u_pre = np.array([w_pre[2], w_pre[6]], dtype=np.float64)
        den = float(np.dot(u_pre, u_pre))
        return float(np.dot(u_new, u_pre) / den) if den > 1e-10 else None

    def refit_soft_candidates(self, post_Z, post_A):
        """Fit Candidate 1 (Laplace Fisher L2-shrunk warm prior) + Candidate 2 (fast unregularized)
        and update FixedShareOrganRouter inside FlatBitPool."""
        if self.soft_bank is None:
            return
        w_pre = self.soft_bank.candidates[0]
        a_fwl = self._partial_control_sign_align(w_pre, post_Z, post_A)
        if a_fwl is not None:
            self.soft_bank.update_alpha(a_fwl)
        # Candidate 1 = Laplace Fisher L2-shrunk warm prior (shrinks -> 0 only on true polarity flip;
        # stays distinct from Candidate 2 whenever sign-preserving shift holds!)
        kappa = self.soft_bank.prior_kappa(self.soft_bank.alpha_ema)
        w_shrunk = self._fit_dynamics_params(
            [(post_Z, post_A)], w_prior=w_pre, kappa=kappa, fisher_pre=self.soft_bank.fisher_pre,
        )
        w_fast = self._fit_dynamics_params([(post_Z, post_A)], w_prior=None, kappa=0.0, p_init=None)
        if w_shrunk is None and w_fast is None:
            return
        first_fit = not self.soft_bank.fitted_post
        self.soft_bank.set_post_candidates(w_shrunk, w_fast)
        if first_fit:
            err_rows = []
            n_t = min(len(post_Z) - 3, len(post_A) - 2)
            for i in range(max(1, n_t - 18), n_t):
                a3 = post_A[i : i + 3]
                if len(a3) < 3 or (i + 3) >= len(post_Z):
                    continue
                row = [self._h3_err2(wc, post_Z[i - 1], post_Z[i], a3, post_Z[i + 3]) for wc in self.soft_bank.candidates]
                err_rows.append(row)
            self.soft_bank.replay_history(err_rows)
            self._commit_model_bits(w_pre.size, 2, rid="cand1_shrunk")
            self._commit_model_bits(w_pre.size, 2, rid="cand2_fast")
        self.W_dyn = self.soft_bank.routed_weights_param()

    def step_soft_router(self, Z_hist, A_hist):
        """Online Fixed-Share update strictly from observed H=3 residual."""
        if self.soft_bank is None or (not self.soft_bank.fitted_post):
            return
        if len(Z_hist) < 5 or len(A_hist) < 3:
            return
        z0, z1, zt, a3 = Z_hist[-5], Z_hist[-4], Z_hist[-1], A_hist[-3:]
        errs = [self._h3_err2(wc, z0, z1, a3, zt) for wc in self.soft_bank.candidates]
        self.soft_bank.observe_transition(errs)
        self.W_dyn = self.soft_bank.routed_weights_param()

    def check_shift_and_retire(self, step_t, Z_hist, A_hist, horizon_n=300):
        """Layer 2A immutable RestartSupermartingaleR H=3 shift guard -> (refuted, sign_flip)."""
        if (not self.occam_on) or self.W_dyn is None or len(Z_hist) < 5 or len(A_hist) < 3:
            return False, False
        z0, z1, zt, a_seq = Z_hist[-5], Z_hist[-4], Z_hist[-1], A_hist[-3:]
        if self.mode == "slide_pendulum" and max(abs(Z_hist[-k][0]) for k in range(1, 5)) > 0.42:
            return False, False
        w_chk = self.W_dyn
        zh = self._rollout_single(z0, z1, a_seq, w_override=w_chk)
        z_zero = self._rollout_single(z0, z1, [np.zeros(self.act_dim)] * 3, w_override=w_chk)
        dp, do = self._diff2(zh, z_zero) / self.sig_3, self._diff2(zt, z_zero) / self.sig_3
        err_n = float(np.sqrt(np.mean((self._diff2(zt, zh) / self.sig_3) ** 2)))
        dp_n, alpha = float(np.dot(dp, dp)), 1.0
        if dp_n > 0.12:
            alpha = float(np.dot(do, dp)) / dp_n
            self.alpha_hist.append(alpha)
            self.dp_do_hist.append((dp.copy(), do.copy()))
            if len(self.alpha_hist) > 10:
                self.alpha_hist.pop(0)
                self.dp_do_hist.pop(0)
            p_pred = 0.85 if (alpha >= 0.35 and err_n < 2.8) else (0.25 if alpha >= 0.0 else 0.10)
        elif err_n > 2.8:
            p_pred = 0.22
        else:
            return False, False
        self.fw.referee_r.observe_refute("dyn_model", p_pred=p_pred, p_alt=0.42)
        if self.fw.referee_r.is_refuted("dyn_model"):
            self.n_refutes += 1
            self.refute_steps.append(int(step_t))
            if self.soft_refute:
                # Frisch-Waugh-Lovell partial control-Jacobian sign check separates R3 flip from R4 gravity shift
                w_pre = self.W_dyn.copy()
                a_fwl = self._partial_control_sign_align(w_pre, Z_hist, A_hist)
                is_sign = bool((alpha < 0.05) and (a_fwl is None or a_fwl < 0.05))
                a_init = (float(a_fwl) if a_fwl is not None else alpha)
                self.soft_bank = SoftRefutationBank(
                    w_pre=w_pre, horizon_n=horizon_n,
                    alpha_init=max(0.65, a_init) if not is_sign else min(-0.2, a_init),
                    fisher_pre=self.fisher_pre,
                )
                self.fw.referee_r.mark_evicted("dyn_model")
                # Commit frozen pre-shift organ + FixedShareOrganRouter combinadic state bits!
                r_rec = FlowRecord(rid="fixed_share_router", bits=self.soft_bank.router.state_bits, tier="topology", frozen=False)
                if "fixed_share_router" in self.fw.pool.records:
                    self.fw.edits.takeover_swap([r_rec], ["fixed_share_router"], ledger_saving=2.0, referee_ok=True)
                else:
                    self.fw.edits.refine(r_rec, ledger_saving=2.0, referee_ok=True)
                self.fw.pool.assert_invariants()
                self.fw.verify_redlines()
                return True, is_sign
            is_sign = bool(alpha < 0.05)
            if "dyn_model" in self.fw.pool.records:
                self.fw.edits.freeze_or_retire("dyn_model", referee_refuted=True)
            self.fw.referee_r.mark_evicted("dyn_model")
            self.dyn_buf = []
            if is_sign:
                self.W_dyn = None
            self.fw.verify_redlines()
            return True, is_sign
        return False, False

    def step_recurrent_belief(self, step_t, act_prev, img, ep_bg=None):
        """Step RecurrentLatentOrgan from raw 64x64x3 RGB pixels (zero GT)."""
        vis = self.is_frame_visible(img)
        obs_z = self._encode(img, ep_bg) if vis else None
        pos, vel, z_prev_v, gq = self.recurrent_organ.step(
            step_t=step_t,
            act_prev=act_prev,
            dyn_step_fn=lambda p, v, a: self._dyn_step_with(self.W_dyn, p, v, a),
            obs_z=obs_z,
            visible=vis,
        )
        return pos, vel, z_prev_v, vis, gq
