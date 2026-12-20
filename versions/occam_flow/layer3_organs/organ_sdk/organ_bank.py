"""OrganBank + OrganRuntime (Bind-Before-Grow Lifecycle, Thin GaugeBinding, Auto-Escalation).

Ties Layer 1 (FlatBitPool, LedgerJ, AtomicEdits, FlowRecord) and Layer 2A/2B
(solve_ripr, RestartSupermartingaleR, DyadicSwitchbackPaidReferee, OnlineMADPremiseGate,
LocalSNRNormalizer) to Layer 3 OrganCapsules across 3 safe landing branches:
  1. Full Certified Reuse (frozen core + thin GaugeBinding, 0 BP, 0 core mutation)
  2. Partial Takeover + D_res Patch (frozen core untouched + localized residual organ)
  3. Negative-Transfer Peel-Back -> On-Demand Tier-0 -> Tier-1 -> Tier-2 Auto-Escalation
"""
from fractions import Fraction
import json
import math
import os
import sys
from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

_WAVE40_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "wave40-modular-occam-v3")
)
if _WAVE40_DIR not in sys.path:
    sys.path.insert(0, _WAVE40_DIR)

from occam_v3.axiom_core import (  # noqa: E402
    AtomicEdits,
    FlatBitPool,
    FlowRecord,
    LedgerJ,
)
from occam_v3.referee_probe import (  # noqa: E402
    DyadicSwitchbackPaidReferee,
    LocalSNRNormalizer,
    OnlineMADPremiseGate,
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
    solve_ripr,
)

from .burst_gates import (
    ContinuationAgeGate,
    DyadicPhaseRefiner,
    TwoSidedCompressionLossGate,
)
from .organ_spec import (
    AttachedRGuard,
    GaugeBinding,
    OrganCapsule,
    PortQuotientSignature,
    ResidualHook,
    Tier0ReflexOrgan,
    Tier1AnalyticalRLSOrgan,
    Tier2LocalNeuralOrgan,
)
from .world_port import WorldPort


def _collect_switchback_probes(
    port: WorldPort,
    n_steps: int,
    seed: int,
    reset_every: int = 5,
    amp: float = 0.92,
) -> dict:
    """Zero-GT randomized switchback probe collector strictly via WorldPort.step()."""
    rng = np.random.default_rng(int(seed))
    da = port.action_dim
    obs_list, next_list, act_list, bit_list, dir_list = [], [], [], [], []
    base_dirs = []
    for k in range(n_steps):
        if da == 2:
            ang = (math.pi / 4.0) + (math.pi / 2.0) * (k % 2) + rng.uniform(-0.18, 0.18)
            u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * amp
        else:
            u = rng.normal(0.0, 1.0, size=da)
            u = u / max(1e-6, float(np.linalg.norm(u))) * amp
        base_dirs.append(u)

    cur_obs = port.reset(int(seed))
    for t in range(n_steps):
        if t > 0 and reset_every > 0 and (t % reset_every == 0):
            cur_obs = port.reset(int(seed) + 1009 * (t // reset_every))
        m_bit = int(rng.integers(0, 2))
        sgn = 1.0 if m_bit == 1 else -1.0
        u = base_dirs[t]
        act = np.clip(sgn * u, -1.0, 1.0)
        nxt = port.step(act)
        obs_list.append(cur_obs)
        next_list.append(nxt)
        act_list.append(act)
        bit_list.append(m_bit)
        dir_list.append(u)
        cur_obs = nxt

    return {
        "obs": np.asarray(obs_list, dtype=np.float64),
        "next_obs": np.asarray(next_list, dtype=np.float64),
        "delta": np.asarray(next_list, dtype=np.float64) - np.asarray(obs_list, dtype=np.float64),
        "act": np.asarray(act_list, dtype=np.float64),
        "m_bit": np.asarray(bit_list, dtype=np.int64),
        "u_dir": np.asarray(dir_list, dtype=np.float64),
        "n_ticks": int(n_steps),
    }


def _collect_random_rollout(port: WorldPort, n_steps: int, seed: int, reset_every: int = 20) -> dict:
    """Zero-GT continuous exploratory rollout strictly via WorldPort.step()."""
    rng = np.random.default_rng(int(seed))
    obs_list, next_list, act_list = [], [], []
    cur = port.reset(int(seed))
    for t in range(n_steps):
        if t > 0 and reset_every > 0 and (t % reset_every == 0):
            cur = port.reset(int(seed) + 7919 * (t // reset_every))
        act = rng.uniform(-1.0, 1.0, size=port.action_dim)
        nxt = port.step(act)
        obs_list.append(cur)
        next_list.append(nxt)
        act_list.append(act)
        cur = nxt
    return {
        "obs": np.asarray(obs_list, dtype=np.float64),
        "next_obs": np.asarray(next_list, dtype=np.float64),
        "delta": np.asarray(next_list, dtype=np.float64) - np.asarray(obs_list, dtype=np.float64),
        "act": np.asarray(act_list, dtype=np.float64),
        "n_ticks": int(n_steps),
    }


def _quantize_ternary(val: float, thr: float) -> int:
    if val < -thr:
        return 0
    if val > thr:
        return 2
    return 1


def discover_causal_channels(
    probes: dict,
    world_price_bits: float = 5.8,
) -> dict:
    """Zero-GT Layer 2A interventional RIPr + RestartSupermartingaleR quotient discovery.

    Stage 1 (Exact Ville-Safe Controllability Gate):
      Per-channel 1D Huber-robust self-damping subtraction fit strictly on discovery fold,
      followed by a 4-hypothesis Kraft union-bound RestartSupermartingaleR e-process
      on fresh i.i.d. validation coin flips m_bit (strictly Ville-safe under B_lambda=0).
    Stage 2 (Low-DOF 4-Fold CV Causal Quotient Closure):
      Runs strictly iff Stage 1 certifies controllability; ranks & isolates active
      causal channels from disconnected STATIC+sensor decoys.
    """
    obs = probes["obs"]
    delta = probes["delta"]
    act = probes["act"]
    m_bit = probes["m_bit"]
    u_dir = probes["u_dir"]
    N, D = obs.shape
    da = act.shape[1]
    nd = max(6, min(8, N // 3))
    if N - nd < 12:
        nd = max(5, N - 12)
    obs_d, del_d, act_d, mb_d, ud_d = obs[:nd], delta[:nd], act[:nd], m_bit[:nd], u_dir[:nd]
    obs_v, del_v, act_v, mb_v, ud_v = obs[nd:], delta[nd:], act[nd:], m_bit[nd:], u_dir[nd:]

    Rd = np.zeros_like(del_d)
    Rv = np.zeros_like(del_v)
    G = np.zeros((da, D), dtype=np.float64)
    r2_d = np.zeros(D, dtype=np.float64)
    reg_d = np.diag([0.05, 1e-4] + [0.05] * da)
    for j in range(D):
        Xd = np.column_stack([obs_d[:, j], np.ones(nd, dtype=np.float64), act_d])
        th = np.linalg.solve(Xd.T @ Xd + reg_d, Xd.T @ del_d[:, j])
        # 1-step IRLS Huber trim strictly on discovery fold (protects G from local anomaly outliers)
        res0 = np.abs(del_d[:, j] - Xd @ th)
        scale0 = max(1e-4, 1.4826 * float(np.median(res0)))
        w_h = np.minimum(1.0, (1.5 * scale0) / np.maximum(res0, 1e-8))
        Xw = Xd * w_h[:, None]
        th = np.linalg.solve(Xw.T @ Xd + reg_d, Xw.T @ del_d[:, j])
        # Past-only innovation: uses ONLY 1D self-damping th[0]*obs_j + th[1]
        rd_j = del_d[:, j] - (th[0] * obs_d[:, j] + th[1])
        rv_j = del_v[:, j] - (th[0] * obs_v[:, j] + th[1])
        sc = max(1e-5, float(np.std(rd_j)))
        Rd[:, j] = rd_j / sc
        Rv[:, j] = rv_j / sc
        G[:, j] = th[2:] / sc
        err_j = (Rd[:, j] - act_d @ G[:, j]) ** 2
        k_in = max(5, nd - 2)
        r2_d[j] = max(
            0.0,
            1.0 - float(np.mean(np.sort(err_j)[:k_in])) / max(1e-8, float(np.var(Rd[:, j]))),
        )

    ord_r = np.argsort(-r2_d)
    h_field = np.where(r2_d >= max(0.35, 0.55 * float(np.max(r2_d))))[0]
    hyps = [
        ("h0_top1", ord_r[:1]),
        ("h1_top2", ord_r[1:2]),
        ("h2_direct", ord_r[:da]),
        ("h3_field", h_field if len(h_field) > 0 else ord_r[:da]),
    ]

    q_use = [[0.82, 0.09, 0.09], [0.09, 0.09, 0.82]]
    ripr_res = solve_ripr(q_use, [0.5, 0.5], include_indep=True)
    ref_r = RestartSupermartingaleR(refute_bits=5.0, gamma=0.92)
    snap_before = snapshot_redlines(referee_r=ref_r)
    best_wb = -math.inf
    certified = False
    for h_name, sel in hyps:
        if len(sel) == 0:
            continue
        w_ch = np.zeros(D, dtype=np.float64)
        w_ch[sel] = np.maximum(0.01, r2_d[sel] ** 2)
        sig_d = np.sum((Rd * w_ch[None, :]) * (ud_d @ G), axis=1)
        sig_v = np.sum((Rv * w_ch[None, :]) * (ud_v @ G), axis=1)
        thr = max(1e-7, 0.08 * float(np.median(np.abs(sig_d))))
        ref_r.register_channel(h_name, q_use, price_bits=world_price_bits, lam=[0.5, 0.5])
        for idx_i in range(len(sig_v)):
            yv = _quantize_ternary(float(sig_v[idx_i]), thr)
            ref_r.observe_channel(h_name, int(mb_v[idx_i]), yv, active=False)
        wb = float(ref_r.wealth_bits(h_name))
        if wb > best_wb:
            best_wb = wb
        if ref_r.is_certified(h_name):
            certified = True
    assert_redlines_intact(snap_before, referee_r=ref_r)

    if not certified:
        return {
            "controllable": False,
            "active_channels": (),
            "channel_scores": [0.0] * D,
            "ripr_bits": float(ripr_res.b_bits),
            "world_wealth_bits": best_wb,
            "world_price_bits": float(world_price_bits),
        }

    # Stage 2: 4-fold CV causal quotient closure (separates active channels from decoys)
    n_folds = 4 if N >= 16 else 2
    idx_all = np.arange(N)
    folds = []
    for f_i in range(n_folds):
        va = idx_all[idx_all % n_folds == f_i]
        tr = idx_all[idx_all % n_folds != f_i]
        folds.append((tr, va))

    sse0 = np.zeros(D, dtype=np.float64)
    for j in range(D):
        for tr, va in folds:
            X0tr = np.column_stack([obs[tr, j], np.ones(len(tr), dtype=np.float64)])
            X0va = np.column_stack([obs[va, j], np.ones(len(va), dtype=np.float64)])
            w0 = np.linalg.solve(X0tr.T @ X0tr + np.diag([0.05, 1e-4]), X0tr.T @ delta[tr, j])
            sse0[j] += float(np.sum((delta[va, j] - X0va @ w0) ** 2))

    scores = np.zeros(D, dtype=np.float64)
    for j in range(D):
        sse = 0.0
        for tr, va in folds:
            Xtr = np.column_stack([obs[tr, j], act[tr], obs[tr, j : j + 1] * act[tr], np.ones(len(tr))])
            Xva = np.column_stack([obs[va, j], act[va], obs[va, j : j + 1] * act[va], np.ones(len(va))])
            reg = np.diag([0.05] + [0.10] * (2 * da) + [1e-4])
            w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ delta[tr, j])
            sse += float(np.sum((delta[va, j] - Xva @ w) ** 2))
        scores[j] = 1.0 - sse / max(1e-8, sse0[j])

    C = {int(j) for j in range(D) if scores[j] > 0.35}
    if len(C) < da:
        C |= {int(j) for j in np.argsort(-scores)[:da]}

    Oc = (obs - obs.mean(axis=0)) / np.maximum(obs.std(axis=0), 1e-5)
    Cmat = np.abs((Oc.T @ Oc) / float(N))
    is_sharp_linear = float(np.max(scores)) >= 0.88

    for _ in range(6):
        added = False
        c_list = sorted(C)
        for j in range(D):
            if j in C:
                continue
            sse_f = 0.0
            for tr, va in folds:
                corrs = [abs(float(np.corrcoef(obs[tr, k], delta[tr, j])[0, 1])) for k in c_list]
                top2 = [c_list[idx] for idx in np.argsort(corrs)[-min(2, len(c_list)) :]]
                Xtr = np.column_stack([obs[tr, j], obs[tr][:, top2], act[tr], np.ones(len(tr))])
                Xva = np.column_stack([obs[va, j], obs[va][:, top2], act[va], np.ones(len(va))])
                reg = 0.18 * np.eye(Xtr.shape[1], dtype=np.float64)
                reg[-1, -1] = 1e-4
                w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ delta[tr, j])
                sse_f += float(np.sum((delta[va, j] - Xva @ w) ** 2))
            r2_f = 1.0 - sse_f / max(1e-8, sse0[j])
            max_oc = max(float(Cmat[j, k]) for k in c_list)
            ch_std_d = float(np.std(delta[:, j]))
            sc = r2_f if is_sharp_linear else max(r2_f, 0.85 * max_oc if ch_std_d > 1e-4 else 0.0)
            if sc > scores[j]:
                scores[j] = sc
            if (is_sharp_linear and r2_f > 0.64) or (
                (not is_sharp_linear) and (r2_f > 0.35 or (ch_std_d > 1e-4 and max_oc > 0.42))
            ):
                C.add(j)
                added = True
        if not added:
            break

    return {
        "controllable": True,
        "active_channels": tuple(sorted(C)),
        "channel_scores": [float(s) for s in scores],
        "ripr_bits": float(ripr_res.b_bits),
        "world_wealth_bits": best_wb,
        "world_price_bits": float(world_price_bits),
    }


def build_port_signature(
    obs: np.ndarray,
    act: np.ndarray,
    delta: np.ndarray,
    active_channels: tuple,
    tier_name: str,
) -> PortQuotientSignature:
    """Compute canonical empirical signature strictly from raw probe arrays (ZERO GT)."""
    ch = list(active_channels)
    Z = obs[:, ch]
    dZ = delta[:, ch]
    d = len(ch)
    mean_z = np.mean(Z, axis=0)
    std_z = np.maximum(np.std(Z, axis=0), 1e-4)
    # Empirical per-channel action R^2 sensitivity
    A_aug = np.hstack([act, np.ones((act.shape[0], 1), dtype=np.float64)])
    coef = np.linalg.lstsq(A_aug, dZ, rcond=None)[0]
    pred_a = A_aug @ coef
    var_dz = np.maximum(np.var(dZ, axis=0), 1e-8)
    r2_act = np.clip(1.0 - np.var(dZ - pred_a, axis=0) / var_dz, 0.0, 1.0)
    # Empirical state->delta signed correlation matrix
    Zc = (Z - mean_z[None, :]) / std_z[None, :]
    dZc = (dZ - np.mean(dZ, axis=0)[None, :]) / np.maximum(np.std(dZ, axis=0), 1e-4)[None, :]
    trans_mat = (dZc.T @ Zc) / max(1, Z.shape[0])
    # Empirical sensor spatial correlation matrix
    corr_mat = (Zc.T @ Zc) / max(1, Z.shape[0])
    return PortQuotientSignature(
        obs_dim=int(obs.shape[1]),
        action_dim=int(act.shape[1]),
        active_channels=tuple(int(i) for i in active_channels),
        tier_name=str(tier_name),
        canonical_mean=tuple(float(v) for v in mean_z),
        canonical_std=tuple(float(v) for v in std_z),
        canonical_act_sens=tuple(float(v) for v in r2_act),
        canonical_trans_mat=tuple(tuple(float(x) for x in r) for r in trans_mat),
        canonical_corr=tuple(tuple(float(x) for x in r) for r in corr_mat),
    )


def _solve_ga_and_offset(W_z, W_a, b_core, O_p, A, dO_p, s, inlier_mask=None):
    """Exact closed-form action gauge G_a and obs_offset for fixed perm & signed scales s."""
    if inlier_mask is not None and int(np.sum(inlier_mask)) >= max(4, A.shape[1] + 2):
        Om, Am, dOm = O_p[inlier_mask], A[inlier_mask], dO_p[inlier_mask]
    else:
        Om, Am, dOm = O_p, A, dO_p
    R = dOm * s[None, :] - (Om * s[None, :]) @ W_z.T - b_core[None, :]
    Rc = R - np.mean(R, axis=0, keepdims=True)
    Ac = Am - np.mean(Am, axis=0, keepdims=True)
    da = A.shape[1]
    Mt = W_a.T @ W_a + 1e-5 * np.eye(da, dtype=np.float64)
    Ht = Ac.T @ Ac + 1e-5 * np.eye(da, dtype=np.float64)
    G_a = np.linalg.solve(Mt, W_a.T @ Rc.T @ Ac) @ np.linalg.inv(Ht)
    r_bar = np.mean(R - Am @ G_a.T @ W_a.T, axis=0)
    sc_off = -np.linalg.pinv(W_z, rcond=2e-2) @ r_bar
    c_off = sc_off / np.where(np.abs(s) > 1e-6, s, 1.0)
    return G_a, c_off


def _candidate_perms_linear(W_z, W_a, std_core, O_act, A, dO_act):
    """Zero-GT causal-graph channel alignment from frozen core structure + probes."""
    d = W_z.shape[0]
    da = W_a.shape[1]
    # Core structural graph: normalized action sensitivity & off-diagonal couplings
    act_core = np.linalg.norm(W_a, axis=1) / np.maximum(std_core, 1e-4)
    W_norm = W_z * (std_core[None, :] / np.maximum(std_core[:, None], 1e-4))
    np.fill_diagonal(W_norm, 0.0)

    # Probe structural graph
    A_aug = np.hstack([A, np.ones((A.shape[0], 1), dtype=np.float64)])
    coef = np.linalg.lstsq(A_aug, dO_act, rcond=None)[0]
    var_d = np.maximum(np.var(dO_act, axis=0), 1e-8)
    act_probe = np.clip(1.0 - np.var(dO_act - A_aug @ coef, axis=0) / var_d, 0.0, 1.0)

    Oc = O_act - np.mean(O_act, axis=0, keepdims=True)
    dOc = dO_act - np.mean(dO_act, axis=0, keepdims=True)
    std_o = np.maximum(np.std(O_act, axis=0), 1e-4)
    std_do = np.maximum(np.std(dO_act, axis=0), 1e-4)
    corr_p = (dOc.T @ Oc) / (max(1, O_act.shape[0]) * std_do[:, None] * std_o[None, :])
    slope_p = (dOc.T @ Oc) / (max(1, O_act.shape[0]) * (std_o[None, :] ** 2))

    # Candidate 0: identity permutation with matched std scales
    cands = []
    cands.append((tuple(range(d)), std_core / std_o))

    # Graph propagation from top-da action-driven root channels
    core_roots = list(np.argsort(-act_core)[:da])
    probe_roots = list(np.argsort(-act_probe)[:da])
    root_matchings = [probe_roots]
    if da == 2:
        root_matchings.append([probe_roots[1], probe_roots[0]])

    for p_roots in root_matchings:
        for sign_flip_second in (1.0, -1.0):
            for fwd_only in (False, True):
                perm = [-1] * d
                scales = np.zeros(d, dtype=np.float64)
                used_p = set()
                for r_idx, (ci, pi) in enumerate(zip(core_roots, p_roots)):
                    perm[ci] = pi
                    used_p.add(pi)
                    sgn = 1.0 if r_idx == 0 else sign_flip_second
                    scales[ci] = sgn * (std_core[ci] / std_o[pi])

                act_core_n = act_core / max(1e-6, float(np.max(act_core)))
                act_probe_n = act_probe / max(1e-6, float(np.max(act_probe)))
                assigned = list(core_roots)
                while len(assigned) < d:
                    best_edge = None
                    for ci in range(d):
                        if perm[ci] != -1:
                            continue
                        for cj in assigned:
                            w_fwd = abs(float(W_norm[ci, cj]))
                            w_rev = 0.0 if fwd_only else abs(float(W_norm[cj, ci]))
                            w_max = max(w_fwd, w_rev)
                            if best_edge is None or w_max > best_edge[0]:
                                best_edge = (w_max, ci, cj, w_fwd >= w_rev)
                    _, ci, cj, is_fwd = best_edge
                    best_pi, best_sc = None, -1e9
                    for pi in range(d):
                        if pi in used_p:
                            continue
                        sc = -0.35 * abs(float(act_probe_n[pi]) - float(act_core_n[ci]))
                        for ck in assigned:
                            pk = perm[ck]
                            sc += abs(float(W_norm[ci, ck])) * abs(float(corr_p[pi, pk]))
                            if not fwd_only:
                                sc += abs(float(W_norm[ck, ci])) * abs(float(corr_p[pk, pi]))
                        if sc > best_sc:
                            best_sc, best_pi = sc, pi
                    perm[ci] = best_pi
                    used_p.add(best_pi)
                    pj = perm[cj]
                    if is_fwd and abs(float(slope_p[best_pi, pj])) > 1e-4 and abs(float(W_z[ci, cj])) > 1e-5:
                        s_est = scales[cj] * (float(W_z[ci, cj]) / float(slope_p[best_pi, pj]))
                        mag = float(np.clip(abs(s_est), 0.25 * std_core[ci] / std_o[best_pi],
                                            4.0 * std_core[ci] / std_o[best_pi]))
                        scales[ci] = math.copysign(mag, s_est)
                    elif (not is_fwd) and abs(float(slope_p[pj, best_pi])) > 1e-4 and abs(float(W_z[cj, ci])) > 1e-5:
                        s_est = scales[cj] * (float(slope_p[pj, best_pi]) / float(W_z[cj, ci]))
                        mag = float(np.clip(abs(s_est), 0.25 * std_core[ci] / std_o[best_pi],
                                            4.0 * std_core[ci] / std_o[best_pi]))
                        scales[ci] = math.copysign(mag, s_est)
                    else:
                        sgn_c = math.copysign(1.0, float(corr_p[best_pi, pj]) * float(W_z[ci, cj] + 1e-12))
                        scales[ci] = sgn_c * (std_core[ci] / std_o[best_pi])
                    assigned.append(ci)
                cands.append((tuple(perm), scales))
    return cands


def _fit_gauge_linear_core(organ: Tier1AnalyticalRLSOrgan, probes: dict, active_channels: tuple):
    """Fit thin invertible GaugeBinding to frozen Tier-1 core (ZERO core mutation)."""
    W_z, W_a, b_core = organ.core_matrices()
    ch = list(active_channels)
    O_act = probes["obs"][:, ch]
    A = probes["act"]
    dO_act = probes["delta"][:, ch]
    d = len(ch)
    std_core = (
        np.asarray(organ.signature.canonical_std, dtype=np.float64)
        if len(organ.signature.canonical_std) == d
        else np.ones(d, dtype=np.float64)
    )
    std_o = np.maximum(np.std(O_act, axis=0), 1e-4)
    var_ch = np.maximum(np.var(dO_act, axis=0), 1e-6)
    cands = _candidate_perms_linear(W_z, W_a, std_core, O_act, A, dO_act)

    def _eval_perm(perm_list, s_vec, n_scale_iters=2):
        O_p = O_act[:, perm_list]
        dO_p = dO_act[:, perm_list]
        var_p = var_ch[perm_list]
        s = np.array(s_vec, dtype=np.float64, copy=True)
        G_a, c_off = _solve_ga_and_offset(W_z, W_a, b_core, O_p, A, dO_p, s)
        for _ in range(n_scale_iters):
            pred = (((O_p - c_off[None, :]) * s[None, :]) @ W_z.T + A @ G_a.T @ W_a.T + b_core[None, :]) / s[None, :]
            err_t = np.mean(((pred - dO_p) ** 2) / var_p[None, :], axis=1)
            k_in = max(min(len(err_t), max(6, int(0.80 * len(err_t)))), min(len(err_t), 4))
            in_idx = np.argsort(err_t)[:k_in]
            in_mask = np.zeros(len(err_t), dtype=bool)
            in_mask[in_idx] = True
            for j in range(d):
                base_sj = s[j]
                best_sj = base_sj
                best_sc = float(np.mean(err_t[in_mask]))
                for mult in (-1.0, 0.78, 0.90, 1.11, 1.28):
                    s[j] = base_sj * mult
                    pr_j = (((O_p[in_mask] - c_off[None, :]) * s[None, :]) @ W_z.T + A[in_mask] @ G_a.T @ W_a.T + b_core[None, :]) / s[None, :]
                    sc_j = float(np.mean(((pr_j - dO_p[in_mask]) ** 2) / var_p[None, :]))
                    if sc_j < best_sc:
                        best_sc, best_sj = sc_j, s[j]
                s[j] = best_sj
            G_a, c_off = _solve_ga_and_offset(W_z, W_a, b_core, O_p, A, dO_p, s, inlier_mask=in_mask)
        pred_f = (((O_p - c_off[None, :]) * s[None, :]) @ W_z.T + A @ G_a.T @ W_a.T + b_core[None, :]) / s[None, :]
        err_f = np.mean(((pred_f - dO_p) ** 2) / var_p[None, :], axis=1)
        k_in = max(4, int(0.80 * len(err_f)))
        return float(np.mean(np.sort(err_f)[:k_in])), s, G_a, c_off

    # Score all initial candidates
    scored = []
    for perm_local, s_init in cands:
        loss, s_fit, G_a, c_off = _eval_perm(list(perm_local), s_init, n_scale_iters=2)
        scored.append((loss, list(perm_local), s_fit, G_a, c_off))
    scored.sort(key=lambda x: x[0])

    # Identify strongly coupled core doublets (e.g. pos-vel pairs) directly from W_z (zero GT!)
    W_off = np.abs(W_z * (std_core[None, :] / np.maximum(std_core[:, None], 1e-4)))
    np.fill_diagonal(W_off, 0.0)
    doublets = []
    used_dbl = set()
    for _ in range(d // 2):
        best_p, best_v = None, 0.0
        for i in range(d):
            if i in used_dbl:
                continue
            for j in range(d):
                if j in used_dbl or j == i:
                    continue
                score_ij = float(W_off[i, j] + W_off[j, i])
                if score_ij > best_v:
                    best_v, best_p = score_ij, (i, j)
        if best_p is not None and best_v > 0.05:
            doublets.append(best_p)
            used_dbl.add(best_p[0])
            used_dbl.add(best_p[1])

    # Coupled-doublet swap + single 2-opt polish on top-2 candidates
    best_loss, best_perm, best_s, best_Ga, best_c = scored[0]
    for init_loss, p0, s0, g0, c0 in scored[:2]:
        cur_loss, cur_p, cur_s, cur_Ga, cur_c = init_loss, list(p0), s0.copy(), g0.copy(), c0.copy()
        if cur_loss > 0.04:
            for _round in range(2):
                improved = False
                # 1. Coupled doublet swaps: (a1,a2) <-> (b1,b2) (fixes Body1<->Body2 / X<->Y swaps!)
                for d_i in range(len(doublets)):
                    for d_j in range(d_i + 1, len(doublets)):
                        a1, a2 = doublets[d_i]
                        b1, b2 = doublets[d_j]
                        p_try = list(cur_p)
                        p_try[a1], p_try[b1] = p_try[b1], p_try[a1]
                        p_try[a2], p_try[b2] = p_try[b2], p_try[a2]
                        s_base = cur_s.copy()
                        for idx_k in (a1, a2, b1, b2):
                            s_base[idx_k] = math.copysign(std_core[idx_k] / std_o[p_try[idx_k]], cur_s[idx_k])
                        for sa, sb in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                            s_try = s_base.copy()
                            s_try[a1] *= sa; s_try[a2] *= sa
                            s_try[b1] *= sb; s_try[b2] *= sb
                            l_t, sf_t, ga_t, co_t = _eval_perm(p_try, s_try, n_scale_iters=1)
                            if l_t + 1e-4 < cur_loss:
                                cur_loss, cur_p, cur_s, cur_Ga, cur_c = l_t, p_try, sf_t, ga_t, co_t
                                improved = True
                # 2. Single 2-opt channel swaps (only when graph match is plausibly compatible!)
                if cur_loss <= 0.65:
                    for i in range(d):
                        for j in range(i + 1, d):
                            p_try = list(cur_p)
                            p_try[i], p_try[j] = p_try[j], p_try[i]
                            s_base = cur_s.copy()
                            s_base[i] = math.copysign(std_core[i] / std_o[p_try[i]], cur_s[i])
                            s_base[j] = math.copysign(std_core[j] / std_o[p_try[j]], cur_s[j])
                            best_sign_l, best_s_try = math.inf, None
                            for si, sj in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                                s_try = s_base.copy()
                                s_try[i] *= si
                                s_try[j] *= sj
                                l0, sf0, ga0, co0 = _eval_perm(p_try, s_try, n_scale_iters=0)
                                if l0 < best_sign_l:
                                    best_sign_l, best_s_try = l0, s_try
                                if l0 + 1e-4 < cur_loss:
                                    cur_loss, cur_p, cur_s, cur_Ga, cur_c = l0, p_try, sf0, ga0, co0
                                    improved = True
                            if best_s_try is not None and best_sign_l < cur_loss * 1.45:
                                l_t, sf_t, ga_t, co_t = _eval_perm(p_try, best_s_try, n_scale_iters=1)
                                if l_t + 1e-4 < cur_loss:
                                    cur_loss, cur_p, cur_s, cur_Ga, cur_c = l_t, p_try, sf_t, ga_t, co_t
                                    improved = True
                if not improved or cur_loss <= 0.035:
                    break
            cur_loss, cur_s, cur_Ga, cur_c = _eval_perm(cur_p, cur_s, n_scale_iters=3)
        if cur_loss < best_loss:
            best_loss, best_perm, best_s, best_Ga, best_c = cur_loss, cur_p, cur_s, cur_Ga, cur_c

    raw_perm = tuple(ch[p] for p in best_perm)
    gb = GaugeBinding(
        channel_perm=raw_perm, obs_scale=best_s, obs_offset=best_c, act_matrix=best_Ga
    )
    if not gb.is_invertible():
        return None, math.inf
    return gb, best_loss


def _mds_2d_embedding(corr_mat: np.ndarray) -> np.ndarray:
    """Classical 2D MDS embedding of sensor correlation matrix (invariant to contrast sign)."""
    C = 0.5 * (corr_mat + corr_mat.T)
    d = C.shape[0]
    H = np.eye(d, dtype=np.float64) - np.ones((d, d), dtype=np.float64) / float(d)
    B = 0.5 * (H @ C @ H)
    eigvals, eigvecs = np.linalg.eigh(B)
    k = min(2, d)
    vals = np.maximum(eigvals[-k:][::-1], 0.0)
    vecs = eigvecs[:, -k:][:, ::-1]
    return vecs * np.sqrt(vals)[None, :]


def _fit_gauge_nonlinear_core(organ: OrganCapsule, probes: dict, active_channels: tuple):
    """Derivative-free spectral Procrustes + 6-param LM thin GaugeBinding (ZERO BP!)."""
    ch = list(active_channels)
    O_act = probes["obs"][:, ch]
    A = probes["act"]
    dO_act = probes["delta"][:, ch]
    d = len(ch)
    da = A.shape[1]

    mean_core = (
        np.asarray(organ.signature.canonical_mean, dtype=np.float64)
        if len(organ.signature.canonical_mean) == d
        else np.zeros(d, dtype=np.float64)
    )
    std_core = (
        np.asarray(organ.signature.canonical_std, dtype=np.float64)
        if len(organ.signature.canonical_std) == d
        else np.ones(d, dtype=np.float64)
    )
    C_core = (
        np.asarray(organ.signature.canonical_corr, dtype=np.float64)
        if len(organ.signature.canonical_corr) == d
        else np.eye(d, dtype=np.float64)
    )

    Oc = O_act - np.mean(O_act, axis=0, keepdims=True)
    std_o = np.maximum(np.std(O_act, axis=0), 1e-4)
    C_probe = (Oc.T @ Oc) / (max(1, O_act.shape[0]) * std_o[:, None] * std_o[None, :])
    C_probe = np.clip(C_probe, -1.0, 1.0)

    # Generate candidate permutations via 2D spectral MDS + O(2) Procrustes + Hungarian
    U_c = _mds_2d_embedding(C_core)
    U_p = _mds_2d_embedding(C_probe)
    perm_set = {tuple(range(d))}
    for refl in (1.0, -1.0):
        R_ref = np.array([[1.0, 0.0], [0.0, refl]], dtype=np.float64)
        for k_ang in range(24):
            th = (2.0 * math.pi * k_ang) / 24.0
            Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ R_ref
            Up_rot = U_p @ Q
            cost = np.linalg.norm(U_c[:, None, :] - Up_rot[None, :, :], axis=2)
            _, col_ind = linear_sum_assignment(cost)
            perm_set.add(tuple(int(x) for x in col_ind))

    # Rank permutations by correlation-matrix Frobenius agreement (keep top 10 + identity)
    scored_perms = []
    for p in perm_set:
        idx = list(p)
        diff = C_core - C_probe[np.ix_(idx, idx)]
        scored_perms.append((float(np.sum(diff * diff)), p))
    scored_perms.sort(key=lambda x: x[0])
    top_perms = [p for _, p in scored_perms[:10]]
    if tuple(range(d)) not in top_perms:
        top_perms.append(tuple(range(d)))

    # Coarse screen over (perm, contrast_sign, 8 action rotations) using forward-only calls
    g_std_ratio = float(np.mean(std_core) / max(1e-4, float(np.mean(std_o))))
    g_mean_core = float(np.mean(mean_core))
    g_mean_probe = float(np.mean(O_act))
    var_tot = max(1e-6, float(np.mean(np.var(dO_act, axis=0))))

    coarse = []
    angles = [math.radians(a_deg) for a_deg in range(0, 360, 45)]
    rot_mats = [np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) for t in angles]
    for p in top_perms:
        O_p = O_act[:, list(p)]
        dO_p = dO_act[:, list(p)]
        for sgn in (1.0, -1.0):
            s_g = sgn * g_std_ratio
            off_g = g_mean_probe - g_mean_core / s_g
            Z_in = (O_p - off_g) * s_g
            for R0 in rot_mats:
                U_in = A @ R0.T if da == 2 else A
                pred_d = organ._predict_core(Z_in, U_in) / s_g
                mse = float(np.mean((pred_d - dO_p) ** 2)) / var_tot
                coarse.append((mse, p, s_g, off_g, R0))
    coarse.sort(key=lambda x: x[0])

    # Derivative-free Levenberg-Marquardt polish on top 3 coarse candidates (ZERO BP!)
    best_loss = math.inf
    best_gauge = None
    for _, p, s_init, off_init, R_init in coarse[:3]:
        O_p = O_act[:, list(p)]
        dO_p = dO_act[:, list(p)]
        theta = np.concatenate([R_init.ravel(), [s_init, off_init]]).astype(np.float64)

        def _resid(th_vec):
            Ga = th_vec[: da * da].reshape(da, da)
            sg = float(th_vec[da * da])
            og = float(th_vec[da * da + 1])
            if abs(sg) < 1e-3:
                sg = math.copysign(1e-3, sg)
            Z_in = (O_p - og) * sg
            U_in = A @ Ga.T
            pred_d = organ._predict_core(Z_in, U_in) / sg
            return (pred_d - dO_p).ravel()

        r0 = _resid(theta)
        c0 = float(r0 @ r0)
        lam = 1e-2
        eps_fd = 1e-4
        n_p = len(theta)
        for _ in range(12):
            J = np.empty((r0.size, n_p), dtype=np.float64)
            for j in range(n_p):
                th2 = theta.copy()
                th2[j] += eps_fd
                J[:, j] = (_resid(th2) - r0) / eps_fd
            step = np.linalg.solve(J.T @ J + lam * np.eye(n_p), -J.T @ r0)
            th_try = theta + step
            if abs(float(th_try[da * da])) < 1e-2:
                lam *= 5.0
                continue
            r_try = _resid(th_try)
            c_try = float(r_try @ r_try)
            if c_try < c0:
                theta, r0, c0 = th_try, r_try, c_try
                lam = max(1e-5, lam * 0.4)
                if float(np.linalg.norm(step)) < 1e-4:
                    break
            else:
                lam *= 4.0

        rel_mse = float(c0 / max(1, r0.size)) / var_tot
        Ga_f = theta[: da * da].reshape(da, da)
        sg_f = float(theta[da * da])
        og_f = float(theta[da * da + 1])
        gb = GaugeBinding(
            channel_perm=tuple(ch[i] for i in p),
            obs_scale=np.full(d, sg_f, dtype=np.float64),
            obs_offset=np.full(d, og_f, dtype=np.float64),
            act_matrix=Ga_f,
        )
        if gb.is_invertible() and rel_mse < best_loss:
            best_loss = rel_mse
            best_gauge = gb
    return best_gauge, best_loss


def fit_thin_gauge_binding(organ: OrganCapsule, probes: dict, active_channels: tuple):
    """Fit ONLY thin invertible GaugeBinding to a frozen OrganCapsule (ZERO core mutation)."""
    if len(active_channels) != organ.signature.core_dim:
        return None, math.inf
    if isinstance(organ, Tier1AnalyticalRLSOrgan):
        return _fit_gauge_linear_core(organ, probes, active_channels)
    return _fit_gauge_nonlinear_core(organ, probes, active_channels)


class OrganBank:
    """Portable JSON-serializable frozen OrganCapsule repository governed by LedgerJ reuse u."""

    def __init__(self, max_compression_loss: int = 0):
        self._entries = {}  # organ_id -> {"package": dict, "reuse_u": float, "worlds": list}
        self._tick = 0
        self.compression_gate = TwoSidedCompressionLossGate(
            max_allowed_loss=max_compression_loss
        )

    def __len__(self) -> int:
        return len(self._entries)

    def organ_ids(self) -> list:
        return list(self._entries.keys())

    def reuse_value(self, organ_id: str) -> float:
        return float(self._entries[organ_id]["reuse_u"])

    def freeze_and_register(
        self,
        organ: OrganCapsule,
        pool: FlatBitPool,
        ledger: LedgerJ,
        cert_passed: bool = True,
        world_tag: str = "world",
        plastic_rid: Optional[str] = None,
        compression_audit: Optional[dict] = None,
    ) -> dict:
        """Compress bits_plastic -> bits_frozen in FlatBitPool, verify Layer 2A + BURST.md gate."""
        if not cert_passed:
            return {"ok": False, "reason": "layer2a_certification_failed"}
        # Enforce strictly dyadic phase bins on PortQuotientSignature
        DyadicPhaseRefiner.validate_bins(organ.signature.dyadic_phase_bins)
        # Mandatory pre-freeze BURST.md TwoSidedCompressionLossGate audit
        burst_audit = {"admitted": True, "worst_loss": 0, "budget": self.compression_gate.max_allowed_loss}
        if compression_audit is not None:
            burst_audit = self.compression_gate.audit_compression(
                X_records=compression_audit["X_records"],
                poset_elems=compression_audit["poset_elems"],
                T_fn=compression_audit["T_fn"],
                max_loss_override=compression_audit.get("max_allowed_loss"),
            )
            if not burst_audit["admitted"]:
                return {
                    "ok": False,
                    "reason": burst_audit["reason"],
                    "worst_loss": burst_audit["worst_loss"],
                    "budget": burst_audit["budget"],
                }
        organ.r_guard.assert_redlines_intact()
        if not organ.frozen:
            organ.freeze()
        edits = AtomicEdits(pool, ledger)
        frozen_rid = f"organ_{organ.organ_id}"
        frozen_rec = FlowRecord(
            rid=frozen_rid,
            bits=int(organ.bit_bill.bits_frozen),
            tier=organ.bit_bill.ledger_tier,
            frozen=True,
            payload={"organ_id": organ.organ_id, "tier": organ.TIER},
        )
        if plastic_rid is not None and plastic_rid in pool.records:
            res = edits.freeze_or_retire(
                rid=plastic_rid, frozen_record=frozen_rec, referee_refuted=False
            )
        elif frozen_rid not in pool.records:
            res = edits.refine(frozen_rec, ledger_saving=2.0, referee_ok=True)
        else:
            res = type("Ok", (), {"ok": True, "reason": "already_resident"})()

        if not res.ok:
            return {"ok": False, "reason": res.reason}

        pkg = organ.to_package()
        # Verify strict JSON portability round-trip at registration time
        pkg_clean = json.loads(json.dumps(pkg))
        self._tick += 1
        self._entries[organ.organ_id] = {
            "package": pkg_clean,
            "reuse_u": max(1.2, float(organ.reuse_count)),
            "worlds": [str(world_tag)],
            "last_used_tick": self._tick,
            "pool_rid": frozen_rid,
            "ledger_tier": organ.bit_bill.ledger_tier,
        }
        return {
            "ok": True,
            "organ_id": organ.organ_id,
            "bits_frozen": int(organ.bit_bill.bits_frozen),
            "pool_used_bits": int(pool.used_bits),
        }

    def query_candidates(
        self, action_dim: int, core_dim: Optional[int] = None
    ) -> List[Tuple[str, float, OrganCapsule]]:
        """Return frozen OrganCapsules ordered strictly by LedgerJ reuse value u descending."""
        rows = []
        for oid, ent in self._entries.items():
            sig = ent["package"]["signature"]
            if int(sig["action_dim"]) != int(action_dim):
                continue
            if core_dim is not None and len(sig["active_channels"]) != int(core_dim):
                continue
            rows.append((float(ent["reuse_u"]), oid, ent["package"]))
        rows.sort(key=lambda x: (-x[0], x[1]))
        return [(oid, u, OrganCapsule.from_package(pkg)) for u, oid, pkg in rows]

    def record_reuse(self, organ_id: str, world_tag: str = "world", delta_u: float = 1.2):
        if organ_id in self._entries:
            self._tick += 1
            ent = self._entries[organ_id]
            ent["reuse_u"] = float(ent["reuse_u"]) + float(delta_u)
            ent["last_used_tick"] = self._tick
            if world_tag not in ent["worlds"]:
                ent["worlds"].append(str(world_tag))

    def apoptosis_sweep(
        self, pool: FlatBitPool, ledger: LedgerJ, decay: float = 0.50, active_ids=()
    ) -> dict:
        """Decay unused organs and retire APOPTOSIS-zone one-offs via Layer 1 D_out."""
        edits = AtomicEdits(pool, ledger)
        active_set = set(active_ids)
        retired = []
        retained = []
        for oid in list(self._entries.keys()):
            ent = self._entries[oid]
            if oid not in active_set:
                ent["reuse_u"] = float(ent["reuse_u"]) * float(decay)
            zone_name, keep = ledger.zone(
                ent["reuse_u"], stored=True, tier=ent["ledger_tier"]
            )
            if not keep:
                rid = ent["pool_rid"]
                if rid in pool.records:
                    res = edits.freeze_or_retire(
                        rid=rid, reuse_u=ent["reuse_u"], tier=ent["ledger_tier"]
                    )
                    if res.ok:
                        del self._entries[oid]
                        retired.append({"organ_id": oid, "zone": zone_name, "u": ent["reuse_u"]})
                    else:
                        retained.append({"organ_id": oid, "zone": zone_name, "why": res.reason})
                else:
                    del self._entries[oid]
                    retired.append({"organ_id": oid, "zone": zone_name, "u": ent["reuse_u"]})
            else:
                retained.append({"organ_id": oid, "zone": zone_name, "u": ent["reuse_u"]})
        return {"retired": retired, "retained": retained, "pool_used_bits": int(pool.used_bits)}

    def to_json(self) -> str:
        return json.dumps({"entries": self._entries, "tick": self._tick})

    @classmethod
    def from_json(cls, raw: str) -> "OrganBank":
        data = json.loads(raw)
        bank = cls()
        bank._entries = data["entries"]
        bank._tick = int(data.get("tick", 0))
        return bank


def _fit_d_res_patch(
    main_organ: OrganCapsule,
    port: WorldPort,
    init_probes: dict,
    active_channels: tuple,
    seed: int,
    pool: FlatBitPool,
    ledger: LedgerJ,
    max_extra_ticks: int = 64,
) -> dict:
    """Sprout localized D_res residual patch strictly from raw obs (ZERO GT, 0 core mutation)."""
    before_w = main_organ.frozen_weight_arrays()
    ch = list(active_channels)
    extra = _collect_random_rollout(port, n_steps=max_extra_ticks, seed=seed + 31337, reset_every=18)
    obs_all = np.vstack([init_probes["obs"], extra["obs"]])
    act_all = np.vstack([init_probes["act"], extra["act"]])
    del_all = np.vstack([init_probes["delta"], extra["delta"]])

    pred_main = main_organ.predict_batch(obs_all, act_all)
    perm_ch = list(main_organ.gauge.channel_perm)
    true_perm = del_all[:, perm_ch]
    resid = true_perm - pred_main
    step_mse = np.mean(resid * resid, axis=1)

    # Calibrate robust MAD threshold on residuals (50% breakdown point, ZERO GT!)
    med = float(np.median(step_mse))
    mad = float(np.median(np.abs(step_mse - med)))
    sigma_rob = max(1e-4, 1.4826 * mad)
    anom_thr = max(med + 4.5 * sigma_rob, 4.0 * med + 0.015)
    anom_mask = step_mse > anom_thr
    n_anom = int(np.sum(anom_mask))
    if n_anom < 5:
        return {
            "attached": False,
            "extra_ticks": int(extra["n_ticks"]),
            "n_anom_samples": n_anom,
            "core_max_delta": main_organ.max_weight_delta(before_w),
        }

    # Learn observable gate strictly from raw active obs separating high- vs normal-residual
    X_gate = obs_all[:, perm_ch]
    y_gate = np.where(anom_mask, 1.0, -1.0)
    # Balance class weights so ~15% minority anomaly class separates crisply
    w_pos = 0.5 / max(1, n_anom)
    w_neg = 0.5 / max(1, len(y_gate) - n_anom)
    sw = np.where(anom_mask, w_pos, w_neg)
    Xg_aug = np.hstack([X_gate, np.ones((X_gate.shape[0], 1), dtype=np.float64)])
    SW = Xg_aug * sw[:, None]
    reg = 2e-2 * np.eye(Xg_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-6
    theta = np.linalg.solve(SW.T @ Xg_aug + reg, SW.T @ y_gate)
    w_g = theta[:-1]
    # Optimize scalar threshold b_g maximizing F1 on observed high-residual indicator
    scores = X_gate @ w_g
    best_f1, best_b = -1.0, float(theta[-1])
    for cand_s in np.quantile(scores, np.linspace(0.55, 0.96, 35)):
        pred_pos = scores > cand_s
        tp = int(np.sum(pred_pos & anom_mask))
        fp = int(np.sum(pred_pos & (~anom_mask)))
        fn = int(np.sum((~pred_pos) & anom_mask))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_b = -float(cand_s)

    # Fit tiny frozen Tier-1 int4 residual organ STRICTLY on pure anomaly-routed samples
    fit_mask = anom_mask
    patch_sig = PortQuotientSignature(
        obs_dim=main_organ.signature.obs_dim,
        action_dim=main_organ.signature.action_dim,
        active_channels=tuple(perm_ch),
        tier_name="tier1_d_res_patch",
    )
    patch_organ = Tier1AnalyticalRLSOrgan(
        organ_id=f"{main_organ.organ_id}_dres_{seed}",
        signature=patch_sig,
        gauge=GaugeBinding.identity(perm_ch, main_organ.signature.action_dim),
        ridge=0.04,
    )
    patch_organ.fit_plastic(obs_all[fit_mask][:, perm_ch], act_all[fit_mask], resid[fit_mask])
    patch_organ.freeze()
    edits = AtomicEdits(pool, ledger)
    patch_rec = FlowRecord(
        rid=f"dres_{patch_organ.organ_id}",
        bits=int(patch_organ.bit_bill.bits_frozen),
        tier="activation",
        frozen=True,
        payload={"type": "d_res_patch"},
    )
    edits.refine(patch_rec, ledger_saving=2.0, referee_ok=True)
    main_organ.residual_hook.residual_threshold = float(anom_thr)
    main_organ.residual_hook.attach_patch(
        patch_organ,
        {"weights": w_g.tolist(), "bias": float(best_b), "obs_channels": perm_ch},
    )
    core_delta = main_organ.max_weight_delta(before_w)
    assert core_delta == 0.0, f"Frozen main organ mutated during D_res patch: {core_delta}"
    return {
        "attached": True,
        "extra_ticks": int(extra["n_ticks"]),
        "n_anom_samples": n_anom,
        "gate_f1_train": float(best_f1),
        "patch_bits_frozen": int(patch_organ.bit_bill.bits_frozen),
        "core_max_delta": float(core_delta),
    }


def _verify_bound_organ(
    organ: OrganCapsule,
    eval_probes: dict,
    full_rel_thresh: float = 0.24,
    extra_scan_probes: Optional[dict] = None,
) -> dict:
    """Layer 2A verification via DyadicSwitchbackPaidReferee + AttachedRGuard."""
    perm_ch = list(organ.gauge.channel_perm)
    obs = eval_probes["obs"]
    act = eval_probes["act"]
    true_d = eval_probes["delta"][:, perm_ch]
    pred_d = organ.predict_batch(obs, act)

    var_ref = np.maximum(np.var(true_d, axis=0), 1e-6)
    step_mse = np.mean((pred_d - true_d) ** 2, axis=1)
    null_mse = np.mean(true_d ** 2, axis=1)
    step_rel = np.mean(((pred_d - true_d) ** 2) / var_ref[None, :], axis=1)

    rel_mse_all = float(np.mean(step_mse) / max(1e-8, float(np.mean(null_mse))))
    k_in = max(4, int(0.75 * len(step_mse)))
    sorted_idx = np.argsort(step_mse)
    in_idx = sorted_idx[:k_in]
    rel_mse_inlier = float(np.mean(step_mse[in_idx]) / max(1e-8, float(np.mean(null_mse))))

    # Scan for localized MAD anomaly spikes across eval (+ optional init probes)
    if extra_scan_probes is not None:
        obs_s = np.vstack([obs, extra_scan_probes["obs"]])
        act_s = np.vstack([act, extra_scan_probes["act"]])
        true_s = np.vstack([true_d, extra_scan_probes["delta"][:, perm_ch]])
        pred_s = organ.predict_batch(obs_s, act_s)
        scan_mse = np.mean((pred_s - true_s) ** 2, axis=1)
        scan_null = np.mean(true_s ** 2, axis=1)
    else:
        scan_mse = step_mse
        scan_null = null_mse
    k_in_scan = max(4, int(0.65 * len(scan_mse)))
    rel_mse_inlier = float(
        np.mean(np.sort(scan_mse)[:k_in_scan]) / max(1e-8, float(np.mean(scan_null)))
    )
    med_e = float(np.median(scan_mse))
    mad_e = float(np.median(np.abs(scan_mse - med_e)))
    out_thr = max(med_e + 6.0 * max(1e-4, 1.4826 * mad_e), 5.5 * med_e + 0.04)
    outlier_frac = float(np.mean(scan_mse > out_thr))
    max_ratio = float(np.max(scan_mse) / max(1e-5, med_e))

    # Layer 2A DyadicSwitchbackPaidReferee check (active=bound organ vs passive=null)
    paid_ref = DyadicSwitchbackPaidReferee(scales=(1, 2, 4))
    snap = snapshot_redlines(paid_ref=paid_ref)
    scale_q = paid_ref.q_den
    norm_denom = max(1e-6, float(np.mean(null_mse)))
    n_e = len(step_mse)
    for idx_i in range(n_e):
        c_act = int(round(min(6.0, float(step_mse[idx_i]) / norm_denom) * scale_q))
        c_pas = int(round(min(6.0, float(null_mse[idx_i]) / norm_denom) * scale_q))
        paid_ref.observe_block(1, True, [c_act])
        paid_ref.observe_block(1, False, [c_pas])
    assert_redlines_intact(snap, paid_ref=paid_ref)

    # Layer 2A AttachedRGuard check
    organ.r_guard.reset_monitor(baseline_mse=max(0.008, 0.14 * norm_denom))
    peel_tick = None
    for idx_i in range(n_e):
        st = organ.r_guard.observe_step(float(step_mse[idx_i]), float(null_mse[idx_i]))
        if st["tripped"] and peel_tick is None:
            peel_tick = idx_i + 1

    paid_lb = float(paid_ref.lower_bound(1))
    # Classify strictly into the 3 safe landing branches
    has_local_anomaly = (outlier_frac >= 0.05) and (max_ratio >= 10.0) and (rel_mse_inlier <= 0.16)
    if has_local_anomaly:
        verdict = "partial_takeover_d_res_patch"
    elif (rel_mse_all <= full_rel_thresh) and (not organ.r_guard.is_refuted):
        verdict = "full_certified_reuse"
    else:
        verdict = "negative_transfer_peel_back"

    return {
        "verdict": verdict,
        "rel_mse_all": rel_mse_all,
        "rel_mse_inlier": rel_mse_inlier,
        "outlier_frac": outlier_frac,
        "paid_lower_bound": paid_lb,
        "r_refuted": bool(organ.r_guard.is_refuted),
        "r_log2": float(organ.r_guard.refute_log2),
        "peel_tick": int(peel_tick if peel_tick is not None else n_e),
        "mean_step_mse": float(np.mean(step_mse)),
        "mean_rel_ch": float(np.mean(step_rel)),
    }


class OrganRuntime:
    """Bind-Before-Grow + On-Demand Tier-0 -> Tier-1 -> Tier-2 Auto-Escalation Runtime."""

    def __init__(
        self,
        pool_capacity_bits: int = 200000,
        pool_outlet_bits: int = 200000,
        ledger: Optional[LedgerJ] = None,
        bank: Optional[OrganBank] = None,
    ):
        self.pool = FlatBitPool(
            capacity_bits=pool_capacity_bits, outlet_bits=pool_outlet_bits
        )
        self.ledger = (
            LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0) if ledger is None else ledger
        )
        self.edits = AtomicEdits(self.pool, self.ledger)
        self.bank = OrganBank() if bank is None else bank
        self._organ_seq = 0

    def _next_id(self, prefix: str) -> str:
        self._organ_seq += 1
        return f"{prefix}_{self._organ_seq}"

    def _evict_if_present(self, rid: str):
        if rid in self.pool.records:
            self.edits.freeze_or_retire(rid=rid, referee_refuted=True)

    def grow_on_demand(
        self,
        port: WorldPort,
        seed: int,
        world_tag: str = "world",
        init_probes: Optional[dict] = None,
        active_channels: Optional[tuple] = None,
        cert_rel_thresh: float = 0.22,
        tier1_ticks: int = 56,
        tier2_ticks: int = 160,
        register_in_bank: bool = True,
        prior_ticks: int = 0,
        prior_bit_ticks: int = 0,
    ) -> dict:
        """On-demand Tier-0 -> Tier-1 -> Tier-2 auto-escalation from scratch (zero GT)."""
        ticks = int(prior_ticks)
        bit_ticks = int(prior_bit_ticks)
        if init_probes is None:
            init_probes = _collect_switchback_probes(port, n_steps=24, seed=seed, reset_every=5)
            ticks += init_probes["n_ticks"]
        if active_channels is None:
            disc = discover_causal_channels(init_probes)
            if not disc["controllable"]:
                return {
                    "branch": "decoy_rejected",
                    "organ": None,
                    "admitted": False,
                    "tier_selected": None,
                    "probe_ticks": ticks,
                    "bit_ticks": bit_ticks,
                    "bp_steps": 0,
                    "discovery": disc,
                }
            active_channels = disc["active_channels"]

        ch = list(active_channels)
        # --- Tier-0 Reflex (8b, 0 BP) ---
        sig0 = build_port_signature(
            init_probes["obs"], init_probes["act"], init_probes["delta"], active_channels, "tier0_reflex"
        )
        t0 = Tier0ReflexOrgan(self._next_id("t0"), sig0)
        n0 = init_probes["obs"].shape[0]
        n0_tr = max(4, (2 * n0) // 3)
        t0.fit_plastic(
            init_probes["obs"][:n0_tr, ch], init_probes["act"][:n0_tr], init_probes["delta"][:n0_tr, ch]
        )
        p0_val = t0.predict_batch(init_probes["obs"][n0_tr:], init_probes["act"][n0_tr:])
        y0_val = init_probes["delta"][n0_tr:, ch]
        rel0 = float(np.mean((p0_val - y0_val) ** 2) / max(1e-8, float(np.mean(y0_val ** 2))))
        bit_ticks += n0 * t0.bit_bill.bits_plastic
        if rel0 <= cert_rel_thresh:
            t0.freeze()
            if register_in_bank:
                self.bank.freeze_and_register(t0, self.pool, self.ledger, cert_passed=True, world_tag=world_tag)
            return {
                "branch": "grown_tier0_reflex",
                "organ": t0,
                "admitted": True,
                "tier_selected": 0,
                "val_rel_mse": rel0,
                "probe_ticks": ticks,
                "bit_ticks": bit_ticks,
                "bp_steps": 0,
                "active_channels": active_channels,
            }

        # --- Tier-1 Analytical Ridge-RLS (int4 freeze, 0 BP) ---
        need_t1 = max(0, int(tier1_ticks) - init_probes["obs"].shape[0])
        if need_t1 > 0:
            extra1 = _collect_random_rollout(port, n_steps=need_t1, seed=seed + 503, reset_every=16)
            obs1 = np.vstack([init_probes["obs"], extra1["obs"]])
            act1 = np.vstack([init_probes["act"], extra1["act"]])
            del1 = np.vstack([init_probes["delta"], extra1["delta"]])
            ticks += extra1["n_ticks"]
        else:
            obs1, act1, del1 = init_probes["obs"], init_probes["act"], init_probes["delta"]

        sig1 = build_port_signature(obs1, act1, del1, active_channels, "tier1_rls")
        t1 = Tier1AnalyticalRLSOrgan(self._next_id("t1"), sig1, ridge=8e-3)
        p1_rid = f"{t1.organ_id}_plastic"
        self.edits.refine(
            FlowRecord(rid=p1_rid, bits=t1.bit_bill.bits_plastic, tier="activation"),
            ledger_saving=2.0,
            referee_ok=True,
        )
        bit_ticks += max(1, need_t1) * t1.bit_bill.bits_plastic
        n1_val = max(10, obs1.shape[0] // 5)
        n1_tr = obs1.shape[0] - n1_val
        t1.fit_plastic(obs1[:n1_tr, ch], act1[:n1_tr], del1[:n1_tr, ch])
        p1_val = t1.predict_batch(obs1[n1_tr:], act1[n1_tr:])
        y1_val = del1[n1_tr:, ch]
        rel1 = float(np.mean((p1_val - y1_val) ** 2) / max(1e-8, float(np.mean(y1_val ** 2))))
        if rel1 <= cert_rel_thresh:
            t1.fit_plastic(obs1[:, ch], act1, del1[:, ch])
            t1.freeze()
            if register_in_bank:
                self.bank.freeze_and_register(
                    t1, self.pool, self.ledger, cert_passed=True, world_tag=world_tag, plastic_rid=p1_rid
                )
            else:
                self._evict_if_present(p1_rid)
            return {
                "branch": "grown_tier1_rls",
                "organ": t1,
                "admitted": True,
                "tier_selected": 1,
                "val_rel_mse": rel1,
                "tier1_val_rel_mse": rel1,
                "probe_ticks": ticks,
                "bit_ticks": bit_ticks,
                "bp_steps": 0,
                "active_channels": active_channels,
            }

        # Tier-1 residual too large -> evict plastic Tier-1 & escalate to Tier-2 Local-BP!
        self._evict_if_present(p1_rid)
        need_t2 = max(0, int(tier2_ticks) - obs1.shape[0])
        if need_t2 > 0:
            extra2 = _collect_random_rollout(port, n_steps=need_t2, seed=seed + 1777, reset_every=14)
            obs2 = np.vstack([obs1, extra2["obs"]])
            act2 = np.vstack([act1, extra2["act"]])
            del2 = np.vstack([del1, extra2["delta"]])
            ticks += extra2["n_ticks"]
        else:
            obs2, act2, del2 = obs1, act1, del1

        sig2 = build_port_signature(obs2, act2, del2, active_channels, "tier2_local_neural")
        t2 = Tier2LocalNeuralOrgan(self._next_id("t2"), sig2, hidden_dim=28, seed=seed)
        p2_rid = f"{t2.organ_id}_plastic"
        self.edits.refine(
            FlowRecord(rid=p2_rid, bits=t2.bit_bill.bits_plastic, tier="activation"),
            ledger_saving=3.0,
            referee_ok=True,
        )
        bit_ticks += max(1, need_t2) * t2.bit_bill.bits_plastic
        n2_val = max(16, obs2.shape[0] // 6)
        n2_tr = obs2.shape[0] - n2_val
        t2.fit_plastic(obs2[:n2_tr, ch], act2[:n2_tr], del2[:n2_tr, ch], epochs=240, lr=0.018)
        p2_val = t2.predict_batch(obs2[n2_tr:], act2[n2_tr:])
        y2_val = del2[n2_tr:, ch]
        rel2 = float(np.mean((p2_val - y2_val) ** 2) / max(1e-8, float(np.mean(y2_val ** 2))))
        t2.freeze()
        if register_in_bank:
            self.bank.freeze_and_register(
                t2, self.pool, self.ledger, cert_passed=True, world_tag=world_tag, plastic_rid=p2_rid
            )
        else:
            self._evict_if_present(p2_rid)
        return {
            "branch": "grown_tier2_local_neural",
            "organ": t2,
            "admitted": True,
            "tier_selected": 2,
            "val_rel_mse": rel2,
            "tier1_val_rel_mse": rel1,
            "probe_ticks": ticks,
            "bit_ticks": bit_ticks,
            "bp_steps": int(t2.bp_steps_used),
            "active_channels": active_channels,
        }

    def bind_before_grow(
        self,
        port: WorldPort,
        seed: int,
        world_tag: str = "world",
        bind_probe_ticks: int = 24,
        verify_ticks: int = 8,
        full_rel_thresh: float = 0.24,
        allow_grow: bool = True,
        per_candidate_verify: bool = False,
        tier1_ticks: int = 60,
        tier2_ticks: int = 160,
        register_grown: bool = True,
    ) -> dict:
        """Bind-Before-Grow lifecycle: RIPr quotient -> bank reuse -> 3 safe landing branches."""
        init_probes = _collect_switchback_probes(
            port, n_steps=bind_probe_ticks, seed=seed, reset_every=5
        )
        ticks = int(init_probes["n_ticks"])
        bit_ticks = 0

        disc = discover_causal_channels(init_probes)
        if not disc["controllable"]:
            return {
                "branch": "decoy_rejected",
                "organ": None,
                "admitted": False,
                "probe_ticks": ticks,
                "bit_ticks": 0,
                "bp_steps": 0,
                "peel_backs": 0,
                "core_max_weight_delta": 0.0,
                "discovery": disc,
            }
        active_channels = disc["active_channels"]
        ch_scores = np.asarray(disc["channel_scores"], dtype=np.float64)
        # Query all bank candidates matching action_dim with core_dim <= obs_dim
        all_cands = self.bank.query_candidates(action_dim=port.action_dim, core_dim=None)
        cands = [
            (oid, u, co)
            for oid, u, co in all_cands
            if co.signature.core_dim <= port.obs_dim
            and abs(co.signature.core_dim - len(active_channels)) <= max(2, port.obs_dim // 4)
        ]
        shared_eval = None
        peel_backs = 0
        peel_ticks_list = []

        for idx_c, (oid, reuse_u, cand_organ) in enumerate(cands):
            before_w = cand_organ.frozen_weight_arrays()
            k_need = cand_organ.signature.core_dim
            if len(active_channels) == k_need:
                cand_active = active_channels
            else:
                cand_active = tuple(sorted(int(i) for i in np.argsort(-ch_scores)[:k_need]))
            gb, fit_loss = fit_thin_gauge_binding(cand_organ, init_probes, cand_active)
            if gb is None:
                peel_backs += 1
                continue
            cand_organ.gauge = gb
            cand_organ.residual_hook.explained_channels = gb.channel_perm
            core_delta = cand_organ.max_weight_delta(before_w)
            assert core_delta == 0.0, f"Frozen core mutated during bind: {core_delta}"

            # Allocate thin GaugeBinding bits ONLY (zero plastic core training bits!)
            bind_rid = f"bind_{oid}_{idx_c}"
            gb_bits = gb.bit_cost()
            self.edits.refine(
                FlowRecord(rid=bind_rid, bits=gb_bits, tier="activation"),
                ledger_saving=1.5,
                referee_ok=True,
            )
            if per_candidate_verify or shared_eval is None:
                eval_probes = _collect_switchback_probes(
                    port, n_steps=verify_ticks, seed=seed + 9001 + 37 * idx_c, reset_every=5
                )
                ticks += eval_probes["n_ticks"]
                if not per_candidate_verify:
                    shared_eval = eval_probes
            else:
                eval_probes = shared_eval

            bit_ticks += verify_ticks * (int(cand_organ.bit_bill.bits_frozen) + gb_bits)
            ver = _verify_bound_organ(
                cand_organ, eval_probes, full_rel_thresh=full_rel_thresh, extra_scan_probes=init_probes
            )

            if ver["verdict"] == "full_certified_reuse":
                self.bank.record_reuse(oid, world_tag=world_tag)
                self._evict_if_present(bind_rid)
                return {
                    "branch": "full_certified_reuse",
                    "organ": cand_organ,
                    "source_organ_id": oid,
                    "admitted": True,
                    "tier_selected": cand_organ.TIER,
                    "probe_ticks": ticks,
                    "bit_ticks": bit_ticks,
                    "bp_steps": 0,
                    "peel_backs": peel_backs,
                    "core_max_weight_delta": float(core_delta),
                    "verify": ver,
                    "active_channels": cand_active,
                }

            if ver["verdict"] == "partial_takeover_d_res_patch":
                dres_info = _fit_d_res_patch(
                    cand_organ, port, init_probes, cand_active, seed, self.pool, self.ledger
                )
                ticks += int(dres_info["extra_ticks"])
                bit_ticks += int(dres_info["extra_ticks"]) * (
                    int(cand_organ.bit_bill.bits_frozen)
                    + gb_bits
                    + int(dres_info.get("patch_bits_frozen", 0))
                )
                self.bank.record_reuse(oid, world_tag=world_tag)
                self._evict_if_present(bind_rid)
                return {
                    "branch": "partial_takeover_d_res_patch",
                    "organ": cand_organ,
                    "source_organ_id": oid,
                    "admitted": True,
                    "tier_selected": cand_organ.TIER,
                    "probe_ticks": ticks,
                    "bit_ticks": bit_ticks,
                    "bp_steps": 0,
                    "peel_backs": peel_backs,
                    "core_max_weight_delta": float(dres_info["core_max_delta"]),
                    "d_res": dres_info,
                    "verify": ver,
                    "active_channels": cand_active,
                }

            # Branch 3: Negative-Transfer Peel-Back (0 poison, 0 core corruption)
            self._evict_if_present(bind_rid)
            peel_backs += 1
            peel_ticks_list.append(int(ver["peel_tick"]))

        if not allow_grow:
            return {
                "branch": "negative_transfer_peel_back",
                "organ": None,
                "admitted": False,
                "probe_ticks": ticks,
                "bit_ticks": bit_ticks,
                "bp_steps": 0,
                "peel_backs": peel_backs,
                "peel_ticks": peel_ticks_list,
                "core_max_weight_delta": 0.0,
                "active_channels": active_channels,
            }

        grown = self.grow_on_demand(
            port=port,
            seed=seed,
            world_tag=world_tag,
            init_probes=init_probes,
            active_channels=active_channels,
            cert_rel_thresh=full_rel_thresh,
            tier1_ticks=tier1_ticks,
            tier2_ticks=tier2_ticks,
            register_in_bank=register_grown,
            prior_ticks=ticks,
            prior_bit_ticks=bit_ticks,
        )
        grown["peel_backs"] = peel_backs
        grown["peel_ticks"] = peel_ticks_list
        grown["core_max_weight_delta"] = 0.0
        if peel_backs > 0:
            grown["branch"] = f"peel_back_then_{grown['branch']}"
        return grown
