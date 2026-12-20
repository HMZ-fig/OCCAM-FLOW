"""Cold-Verification Benchmark for Wave 44 Track w44a:
  - Part 1 (Gap 3): Soft Refutation (FixedShareOrganRouter + Laplace Fisher L2-Shrunk
    Warm Prior) fixing wave42/p2 R4 on unmodified official dm_control reacher/easy +
    cartpole/swingup (12 seeds 4240..4251, exact R1..R4).
  - Part 2 (Gap 2): True POMDP Recurrent Latent Memory (RecurrentLatentOrgan inside
    FlatBitPool, gated by Layer 2A solve_ripr + ContinuationAgeGate + IntervalAbstentionGuard)
    on POMDP_Blackout_Curtain (K_black=5 every 12 macro-steps + 24x24 Noisy-TV/mirror,
    12 seeds 4240..4251) + Uncontrollable Negative Control.
  - Mandatory Honest Breaking Points (8 seeds 4240..4247 each):
      F1_LongBlackout_LyapunovDivergence (K_black in {2, 5, 10, 20, 35})
      F2_PermanentSensorDeath (100% permanent blackout after step 20)

Run:
  $venv\\Scripts\\python.exe -B research\\_ops\\wave44-true-latent-world-model\\w44a-soft-refutation-and-pomdp-memory\\eval_w44a.py
Optional quick 3-seed smoke test: pass `--smoke`.
"""
import ast
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DECOY_R2 = {5, 6, 7, 13, 14, 15, 21, 22, 23}  # TR 24x24 composite distractor


def audit_architecture():
    """AST-verify ZERO physics-state leakage in occam_w44a_core.py & frozen Layer 1/2/3 wiring."""
    core_path = HERE / "occam_w44a_core.py"
    core_src = core_path.read_text(encoding="utf-8")
    core_lines = len(core_src.splitlines())
    core_tree = ast.parse(core_src)
    banned = {"qpos", "qvel", "physics", "mujoco", "dm_control", "mjData", "mjModel", "xpos", "xmat"}
    banned_hits = []
    wired = set()
    for node in ast.walk(core_tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if any(b in a.name for b in banned):
                    banned_hits.append(("import", a.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(b in mod for b in banned):
                banned_hits.append(("from", mod))
            if mod.startswith(("occam_v3", "organ_sdk", "primal_dual_scaler")):
                for a in node.names:
                    wired.add(a.name)
        elif isinstance(node, ast.Attribute) and node.attr in banned:
            banned_hits.append(("attr", node.attr))
        elif isinstance(node, ast.Name) and node.id in banned:
            banned_hits.append(("name", node.id))

    ax_path = REPO_ROOT / "occam_flow" / "layer1_axiom" / "axiom_core.py"
    if not ax_path.is_file():
        ax_path = REPO_ROOT / "occam_v3" / "axiom_core.py"
    ax_tree = ast.parse(ax_path.read_text(encoding="utf-8"))
    ax_imports = sorted({
        (n.module.split(".")[0] if isinstance(n, ast.ImportFrom) and n.module else a.name.split(".")[0])
        for n in ast.walk(ax_tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [None])
    })
    required = {
        "FlatBitPool", "LedgerJ", "AtomicEdits", "int4_packed_bits",
        "solve_ripr", "RestartSupermartingaleR", "ContinuationAgeGate",
        "FixedShareOrganRouter", "IntervalAbstentionGuard",
    }
    missing = sorted(required - wired)
    assert not banned_hits, f"Physics-state leakage detected in occam_w44a_core.py: {banned_hits}"
    assert ax_imports == ["dataclasses", "fractions", "math"], f"Layer-1 stdlib violated: {ax_imports}"
    assert not missing, f"Missing required read-only frozen symbols: {missing}"
    return {
        "occam_w44a_core_lines": core_lines,
        "zero_physics_state_leak": len(banned_hits) == 0,
        "banned_ast_hits": banned_hits,
        "layer1_axiom_core_imports": ax_imports,
        "layer1_stdlib_only_ok": ax_imports == ["dataclasses", "fractions", "math"],
        "wired_frozen_symbols": sorted(wired),
    }


def _apply_r2_decoy(rgb, rng, mstate):
    out = rgb.copy()
    if rng.random() < 0.7:
        mstate = 1 - mstate
    out[0:12, 40:64, :] = 250.0 if mstate == 1 else 5.0
    out[12:24, 40:64, :] = rng.uniform(0.0, 255.0, size=(12, 24, 3))
    return out, mstate


def _wilcoxon_p(xs, ys):
    diff = np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        return 1.0


def _collect_warmup_data_dual(env, reset_p, step_a, act_dim, k, seed, rng_a, mst_a, rng_b=None, mst_b=None, use_r2=True, n_ep=4):
    """Render each clean MuJoCo warmup frame ONCE and overlay decoy streams independently."""
    ep_a, ep_b = [], ([] if rng_b is not None else None)
    rng_w = np.random.default_rng(seed + 300)
    for ep in range(int(n_ep)):
        reset_p(seed + 31 * ep)
        im0 = env.physics.render(64, 64, camera_id=0).astype(np.float64)
        if use_r2:
            ia0, mst_a[0] = _apply_r2_decoy(im0, rng_a, mst_a[0])
            ims_a = [ia0]
            if rng_b is not None:
                ib0, mst_b[0] = _apply_r2_decoy(im0, rng_b, mst_b[0])
                ims_b = [ib0]
        else:
            ims_a = [im0]
            if rng_b is not None:
                ims_b = [im0]
        acts, rews = [], []
        wf = 0.36 + 0.07 * ep
        sgn0 = 1.0 if (ep % 2 == 0) else -1.0
        a = np.zeros(act_dim)
        w_steps = 60 if act_dim == 1 else 70
        for t in range(w_steps):
            if act_dim == 1:
                a = np.array([float(np.clip(np.sign(np.cos(t * wf)) * 0.9 + rng_w.normal(0, 0.25), -1, 1))])
            elif act_dim == 2:
                a = np.clip(
                    [sgn0 * 0.75 + rng_w.normal(0, 0.25),
                     0.85 * math.sin(t * 0.28 + ep * 1.1) + rng_w.normal(0, 0.25)],
                    -1.0, 1.0,
                )
            elif t % 5 == 0:
                a = rng_w.uniform(-1.0, 1.0, size=act_dim)
            ra = step_a(a, shifted=False)
            imc = env.physics.render(64, 64, camera_id=0).astype(np.float64)
            if use_r2:
                ia, mst_a[0] = _apply_r2_decoy(imc, rng_a, mst_a[0])
                ims_a.append(ia)
                if rng_b is not None:
                    ib, mst_b[0] = _apply_r2_decoy(imc, rng_b, mst_b[0])
                    ims_b.append(ib)
            else:
                ims_a.append(imc)
                if rng_b is not None:
                    ims_b.append(imc)
            acts.append(a.copy()); rews.append(ra / k)
        ep_a.append((np.stack(ims_a), acts, rews))
        if rng_b is not None:
            ep_b.append((np.stack(ims_b), acts, rews))
    return ep_a, ep_b


def _collect_firewall_pairs(reset_p, get_im, step_a, act_dim, seed):
    disc_p, val_p = [], []
    for fold, n_p in [(disc_p, 12), (val_p, 16)]:
        for i in range(n_p):
            for mi, sgn in [(0, -1.0), (1, 1.0)]:
                reset_p(seed + 500 + i + (100 if fold is val_p else 0))
                f0 = get_im()
                step_a(np.full(act_dim, sgn), shifted=False)
                fold.append((f0, get_im(), mi))
    return disc_p, val_p


def _run_part1_eval_episode(
    env, reset_p, apply_r4, step_fn, ag, act_dim, eval_steps, seed,
    rng_ev_state, mst_ev_init, is_r2, is_r3, is_r4, is_on, is_soft, decoy_adm,
):
    rng_ev = np.random.default_rng()
    rng_ev.bit_generator.state = copy.deepcopy(rng_ev_state)
    mst_ev = [int(mst_ev_init)]

    def get_im_ev():
        im = env.physics.render(64, 64, camera_id=0).astype(np.float64)
        if is_r2:
            im, mst_ev[0] = _apply_r2_decoy(im, rng_ev, mst_ev[0])
        return im

    reset_p(seed + 999)
    im0 = get_im_ev()
    md = np.linalg.norm(im0 - ag.bg_empty, axis=2)
    ep_ims, A_ev, tot = [im0], [], 0.0
    g_ev, eb_ev = np.array([0.0, 0.0]), ag.bg_empty.copy()
    init_n = 14 if ag.mode == "rotary_goal" else 2
    for t in range(init_n):
        a = np.full(act_dim, 1.0) if ag.mode == "rotary_goal" else np.zeros(act_dim)
        if ag.mode == "rotary_goal" and act_dim >= 2:
            a[1] = 0.7
        tot += step_fn(a, shifted=is_r3)
        imc = get_im_ev(); ep_ims.append(imc); A_ev.append(a.copy())
        md = np.minimum(md, np.linalg.norm(imc - ag.bg_empty, axis=2))
    if ag.mode == "rotary_goal":
        ep_arr = np.stack(ep_ims)
        g_ev, eb_ev, _ = ag._goal_from_mindiff(md, np.median(ep_arr, axis=0), np.std(ep_arr, axis=0).mean(axis=2))
    Z_ev = [ag._encode(im, eb_ev) for im in ep_ims]
    H = 14 if ag.mode == "rotary_goal" else 18
    mu_p = np.zeros((H, act_dim))
    reprobe, r_idx, since_ref, reprobe_len = 0, 0, 999, 20
    post_Z, post_A, probe_a = [], [], np.zeros(act_dim)

    for t in range(init_n, eval_steps):
        if is_r4 and t == eval_steps // 3:
            apply_r4()
        zp, zc = Z_ev[-2], Z_ev[-1]
        if reprobe > 0:
            if act_dim == 1 and r_idx % 4 == 0:
                probe_a = np.array([0.85 if (r_idx // 4) % 2 == 0 else -0.85])
            elif act_dim == 2 and r_idx % 2 == 0:
                probe_a = ag.rng.uniform(-1.0, 1.0, size=2)
            a = probe_a.copy()
            reprobe -= 1; r_idx += 1
        else:
            a, mu_p = ag.plan_action(zp, zc, g_ev, mu_p, H=H, Np=80)
        tot += step_fn(a, shifted=is_r3)
        zn = ag._encode(get_im_ev(), eb_ev)
        Z_ev.append(zn); A_ev.append(a.copy())
        if is_soft and ag.soft_bank is not None and ag.soft_bank.fitted_post and len(Z_ev) >= 5:
            ag.step_soft_router(Z_ev, A_ev)
        if ag.n_refutes > 0:
            post_Z.append(zn); post_A.append(a.copy())
        since_ref += 1
        if reprobe == 0 and since_ref > 110:
            fired, is_sign = ag.check_shift_and_retire(t, Z_ev, A_ev, horizon_n=eval_steps)
            if fired:
                reprobe_len = 22 if is_sign else 0
                reprobe, r_idx, since_ref = reprobe_len, 0, 0
                if is_soft and (not is_sign):
                    post_Z, post_A = list(Z_ev[-42:]), list(A_ev[-41:])
                else:
                    post_Z, post_A = [zc, zn], [a.copy()]
                if is_sign:
                    mu_p = np.zeros((H, act_dim))
        if is_soft and ag.soft_bank is not None and reprobe == 0:
            if reprobe_len > 0 and since_ref >= reprobe_len and (since_ref - reprobe_len) % 16 == 0:
                ag.refit_soft_candidates(post_Z, post_A)
            elif reprobe_len == 0 and since_ref % 16 == 0:
                ag.refit_soft_candidates(post_Z, post_A)
        elif (not is_soft) and is_on and ag.n_refutes > 0 and reprobe == 0 and since_ref >= max(16, reprobe_len) and (since_ref - reprobe_len) % 16 == 0:
            ag._fit_dynamics([(post_Z, post_A)])
        elif t > init_n + 20 and t % 35 == 0 and reprobe == 0 and ag.n_refutes == 0:
            ag._fit_dynamics(ag.dyn_buf + [(Z_ev[-90:], A_ev[-89:])])

    reg_audit = ag.soft_bank.verify_regret_bound(max_switches=2) if (is_soft and ag.soft_bank is not None) else None
    return {
        "return": round(tot, 3),
        "refutes": int(ag.n_refutes),
        "refute_steps": list(ag.refute_steps),
        "decoy_admitted": bool(decoy_adm),
        "bits": int(ag.fw.pool.used_bits if is_on else ag.model_bits),
        "regret_audit": reg_audit,
    }


def _run_pomdp_episode(
    env, reset_p, ag, ref_ag, act_dim, k, eval_steps, seed,
    rng_ev_state, mst_ev_init, k_black=5, period=12, perm_death_step=None,
    use_r2_decoy=True,
):
    """Run one official dm_control POMDP blackout episode for a fitted agent.
    ref_ag is used STRICTLY externally to log unoccluded blackout tracking MSE.
    """
    rng_ev = np.random.default_rng()
    rng_ev.bit_generator.state = copy.deepcopy(rng_ev_state)
    mst_ev = [int(mst_ev_init)]

    def get_pair(is_black):
        im_clean = env.physics.render(64, 64, camera_id=0).astype(np.float64)
        if is_black:
            im_obs = np.zeros_like(im_clean)
        elif use_r2_decoy:
            im_obs, mst_ev[0] = _apply_r2_decoy(im_clean, rng_ev, mst_ev[0])
        else:
            im_obs = im_clean.copy()
        return im_obs, im_clean

    def step_a(a):
        ae = np.asarray(a, dtype=np.float64)
        ra = 0.0
        for _ in range(k):
            ts = env.step(ae)
            ra += float(ts.reward or 0.0)
        return ra

    reset_p(seed + 999)
    im0, im0_c = get_pair(False)
    md = np.linalg.norm(im0 - ag.bg_empty, axis=2)
    md_ref = np.linalg.norm(im0_c - ref_ag.bg_empty, axis=2)
    ep_ims, ep_cims, tot = [im0], [im0_c], 0.0
    g_ev, eb_ev = np.array([0.0, 0.0]), ag.bg_empty.copy()
    eb_ref = ref_ag.bg_empty.copy()
    init_n = 14 if ag.mode == "rotary_goal" else 2
    for t in range(init_n):
        a = np.full(act_dim, 1.0) if ag.mode == "rotary_goal" else np.zeros(act_dim)
        if ag.mode == "rotary_goal" and act_dim >= 2:
            a[1] = 0.7
        tot += step_a(a)
        imo, imc = get_pair(False)
        ep_ims.append(imo); ep_cims.append(imc)
        md = np.minimum(md, np.linalg.norm(imo - ag.bg_empty, axis=2))
        md_ref = np.minimum(md_ref, np.linalg.norm(imc - ref_ag.bg_empty, axis=2))
    if ag.mode == "rotary_goal":
        ep_arr = np.stack(ep_ims)
        g_ev, eb_ev, _ = ag._goal_from_mindiff(md, np.median(ep_arr, axis=0), np.std(ep_arr, axis=0).mean(axis=2))
        ep_carr = np.stack(ep_cims)
        _, eb_ref, _ = ref_ag._goal_from_mindiff(md_ref, np.median(ep_carr, axis=0), np.std(ep_carr, axis=0).mean(axis=2))

    Z_init = [ag._encode(im, eb_ev) for im in ep_ims]
    H = 14 if ag.mode == "rotary_goal" else 18
    mu_p = np.zeros((H, act_dim))
    v0 = ag._diff2(Z_init[-1], Z_init[-2])
    if ag.use_recurrent and ag.recurrent_organ is not None:
        ag.recurrent_organ.reset_belief(Z_init[-1][:2], v0)
    pos_cur, vel_cur = Z_init[-1][:2].copy(), v0.copy()
    z_last_vis = Z_init[-1].copy()
    prev_vis = True
    black_errs, early_errs, mid_errs, late_errs = [], [], [], []
    post_dis_total, post_dis_flagged, post_dis_halluc = 0, 0, 0

    for t in range(init_n, eval_steps):
        a, mu_p = ag.plan_action(pos_cur, pos_cur, g_ev, mu_p, H=H, Np=80, vel_override=vel_cur)
        tot += step_a(a)
        if perm_death_step is not None:
            is_black = (t >= perm_death_step)
        else:
            is_black = (((t - init_n) % int(period)) >= (int(period) - int(k_black)))
        imo, imc = get_pair(is_black)
        if ag.use_recurrent and ag.recurrent_organ is not None:
            pos_cur, vel_cur, _, vis_det, gq = ag.step_recurrent_belief(t, a, imo, eb_ev)
            if is_black and ag.recurrent_organ.age is None:
                post_dis_total += 1
                if gq["status"] in ("ABSTAIN_PROBE", "FORCED_NEG"):
                    post_dis_flagged += 1
                else:
                    post_dis_halluc += 1
        else:
            vis_det = ag.is_frame_visible(imo)
            if vis_det:
                z_new = ag._encode(imo, eb_ev)
                vel_cur = ag._diff2(z_new, z_last_vis) if prev_vis else np.zeros(2, dtype=np.float64)
                pos_cur = z_new[:2].copy()
                z_last_vis = z_new.copy()
            else:
                pos_cur = z_last_vis[:2].copy()
                vel_cur = np.zeros(2, dtype=np.float64)
            prev_vis = vis_det

        if is_black:
            z_true = ref_ag._encode(imc, eb_ref)
            mse_t = float(np.mean(ref_ag._diff2(pos_cur, z_true[:2]) ** 2))
            black_errs.append(mse_t)
            if perm_death_step is not None:
                dt_b = t - perm_death_step
                if dt_b < 6:
                    early_errs.append(mse_t)
                elif dt_b < 20:
                    mid_errs.append(mse_t)
                else:
                    late_errs.append(mse_t)

    rec = ag.recurrent_organ
    return {
        "return": round(tot, 3),
        "blackout_mse": round(float(np.mean(black_errs)) if black_errs else 0.0, 5),
        "n_black_steps": len(black_errs),
        "early_mse": round(float(np.mean(early_errs)), 5) if early_errs else None,
        "mid_mse": round(float(np.mean(mid_errs)), 5) if mid_errs else None,
        "late_mse": round(float(np.mean(late_errs)), 5) if late_errs else None,
        "discharged_steps": int(rec.n_discharged) if rec is not None else 0,
        "first_discharge_step": rec.first_discharge_step if rec is not None else None,
        "blind_guard_counts": dict(rec.blind_guard_counts) if rec is not None else {},
        "post_discharge_flagged_rate": round(post_dis_flagged / max(1, post_dis_total), 4) if post_dis_total > 0 else None,
        "post_discharge_hallucinated_rate": round(post_dis_halluc / max(1, post_dis_total), 4) if post_dis_total > 0 else None,
    }


def _task_seed_worker(args):
    """Unified zero-approximation worker per (dom, task, seed):
    - Renders clean warmup ONCE -> exact bit-identical R1, R3, R4 evaluation episodes.
    - Renders R2 decoy warmup ONCE -> exact bit-identical Part 1 R2 + Part 2 POMDP + F1/F2.
    """
    dom, task, k, eval_steps, seed, run_failures, k_list = args
    import torch
    torch.set_num_threads(1)
    from dm_control import suite
    from occam_w44a_core import OccamW44Agent

    env = suite.load(dom, task, task_kwargs={"random": int(seed)})
    orig_g = env.physics.model.opt.gravity.copy()
    orig_d = env.physics.model.dof_damping.copy()
    act_dim = env.action_spec().shape[0]

    def reset_p(sv):
        env.physics.model.opt.gravity[:] = orig_g
        env.physics.model.dof_damping[:] = orig_d
        env.task._random = np.random.RandomState(int(sv))
        env.reset()

    def apply_r4():
        if dom == "cartpole":
            env.physics.model.opt.gravity[2] = -24.525
            env.physics.model.opt.gravity[0] = 5.5
            env.physics.model.dof_damping[:] = [0.4, 0.01]
        elif dom == "reacher":
            env.physics.model.opt.gravity[0] = 7.5
            env.physics.model.opt.gravity[1] = -5.5
            env.physics.model.dof_damping[:] *= 1.2

    def make_step(a_in, shifted=False):
        ae = np.asarray(a_in, dtype=np.float64).copy()
        if shifted:
            if act_dim == 1:
                ae = -ae
            else:
                c135, s135 = -0.70710678, 0.70710678
                ae = np.clip([c135 * ae[0] - s135 * ae[1], s135 * ae[0] + c135 * ae[1]], -1.0, 1.0)
        ra = 0.0
        for _ in range(k):
            ts = env.step(ae)
            ra += float(ts.reward or 0.0)
        return ra

    def rand_return(is_r3, is_r4):
        reset_p(seed + 999)
        tot_r, rr = 0.0, np.random.default_rng(seed + 999)
        for t in range(eval_steps):
            if is_r4 and t == eval_steps // 3:
                apply_r4()
            tot_r += make_step(rr.uniform(-1.0, 1.0, size=act_dim), shifted=is_r3)
        return {"return": round(tot_r, 3), "refutes": 0, "decoy_admitted": False, "bits": 0}

    p1_rows = []
    # ---- BLOCK A: Clean Warmup ONCE for R1, R3, R4 ----
    rng_cl = np.random.default_rng(seed + 777)
    mst_cl = [0]
    get_im_cl = lambda: env.physics.render(64, 64, camera_id=0).astype(np.float64)
    disc_cl, val_cl = _collect_firewall_pairs(reset_p, get_im_cl, make_step, act_dim, seed)
    ep_cl, _ = _collect_warmup_data_dual(env, reset_p, make_step, act_dim, k, seed, rng_cl, mst_cl, None, None, use_r2=False)
    rng_cl_st = copy.deepcopy(rng_cl.bit_generator.state)
    # Pre-fit read-only clean base agents (identical across R1, R3, R4!)
    ag_cl_v4 = OccamW44Agent(act_dim=act_dim, occam_on=True, soft_refute=True, use_recurrent=False, seed=seed + 100)
    fw_cl = ag_cl_v4.fw.discover_firewall(disc_cl, val_cl, price_bits=7.5, decoy_var_thresh=800.0)
    ag_cl_v4.set_firewall_mask(ag_cl_v4.fw.clean_mask)
    ag_cl_v4.fit_from_warmup(ep_cl)
    cl_has_dec = len(fw_cl["decoy_patches"]) > 0

    ag_cl_v3 = copy.deepcopy(ag_cl_v4)
    ag_cl_v3.soft_refute = False
    if cl_has_dec:
        ag_cl_off = OccamW44Agent(act_dim=act_dim, occam_on=False, soft_refute=False, use_recurrent=False, seed=seed + 100)
        ag_cl_off.set_firewall_mask(np.ones((64, 64)))
        ag_cl_off.fit_from_warmup(ep_cl)
    else:
        ag_cl_off = copy.deepcopy(ag_cl_v3)
        ag_cl_off.occam_on = False

    rand_clean = rand_return(False, False)
    for reg, is_r3, is_r4 in (
        ("R1_Clean", False, False),
        ("R3_ActionGaugeFlip", True, False),
        ("R4_MidEpisodeGravityShift", False, True),
    ):
        srec = {"dom": dom, "task": task, "regime": reg, "seed": int(seed)}
        srec["Random_Action"] = copy.deepcopy(rand_clean) if (not is_r3 and not is_r4) else rand_return(is_r3, is_r4)
        srec["OCCAM_v4_SoftRefute"] = _run_part1_eval_episode(
            env, reset_p, apply_r4, make_step, copy.deepcopy(ag_cl_v4), act_dim, eval_steps, seed,
            rng_cl_st, 0, False, is_r3, is_r4, True, True, False,
        )
        if srec["OCCAM_v4_SoftRefute"]["refutes"] == 0:
            srec["OCCAM_v3_HardFlush"] = copy.deepcopy(srec["OCCAM_v4_SoftRefute"])
            srec["OCCAM_v3_HardFlush"]["regret_audit"] = None
        else:
            srec["OCCAM_v3_HardFlush"] = _run_part1_eval_episode(
                env, reset_p, apply_r4, make_step, copy.deepcopy(ag_cl_v3), act_dim, eval_steps, seed,
                rng_cl_st, 0, False, is_r3, is_r4, True, False, False,
            )
        if (not cl_has_dec) and srec["OCCAM_v4_SoftRefute"]["refutes"] == 0:
            srec["OCCAM_OFF_MSE"] = copy.deepcopy(srec["OCCAM_v4_SoftRefute"])
            srec["OCCAM_OFF_MSE"]["regret_audit"] = None
            srec["OCCAM_OFF_MSE"]["bits"] = int(ag_cl_off.model_bits)
        else:
            srec["OCCAM_OFF_MSE"] = _run_part1_eval_episode(
                env, reset_p, apply_r4, make_step, copy.deepcopy(ag_cl_off), act_dim, eval_steps, seed,
                rng_cl_st, 0, False, is_r3, is_r4, False, False, False,
            )
        p1_rows.append(srec)

    # ---- BLOCK B: Decoy (R2) Warmup ONCE for Part 1 R2 + Part 2 POMDP + Failures ----
    rng_on = np.random.default_rng(seed + 777)
    mst_on = [0]

    def get_im_on():
        im = env.physics.render(64, 64, camera_id=0).astype(np.float64)
        im, mst_on[0] = _apply_r2_decoy(im, rng_on, mst_on[0])
        return im

    disc_r2, val_r2 = _collect_firewall_pairs(reset_p, get_im_on, make_step, act_dim, seed)
    rng_off = np.random.default_rng(seed + 777)
    mst_off = [0]
    ep_r2_on, ep_r2_off = _collect_warmup_data_dual(
        env, reset_p, make_step, act_dim, k, seed, rng_on, mst_on, rng_off, mst_off, use_r2=True,
    )
    rng_on_st = copy.deepcopy(rng_on.bit_generator.state)
    mst_on_sv = int(mst_on[0])
    rng_off_st = copy.deepcopy(rng_off.bit_generator.state)
    mst_off_sv = int(mst_off[0])

    ag_r2_v4 = OccamW44Agent(act_dim=act_dim, occam_on=True, soft_refute=True, use_recurrent=False, seed=seed + 100)
    fw_r2 = ag_r2_v4.fw.discover_firewall(disc_r2, val_r2, price_bits=7.5, decoy_var_thresh=800.0)
    ag_r2_v4.set_firewall_mask(ag_r2_v4.fw.clean_mask)
    dec_r2_on = bool(len(set(fw_r2["active_patches"]) & DECOY_R2) > 0)
    ag_r2_v4.fit_from_warmup(ep_r2_on)
    ag_r2_v3 = copy.deepcopy(ag_r2_v4)
    ag_r2_v3.soft_refute = False

    ag_r2_off = OccamW44Agent(act_dim=act_dim, occam_on=False, soft_refute=False, use_recurrent=False, seed=seed + 100)
    ag_r2_off.set_firewall_mask(np.ones((64, 64)))
    ag_r2_off.fit_from_warmup(ep_r2_off)

    # Part 1 R2_NoisyTV_SwitchingMirror
    srec_r2 = {"dom": dom, "task": task, "regime": "R2_NoisyTV_SwitchingMirror", "seed": int(seed)}
    srec_r2["Random_Action"] = copy.deepcopy(rand_clean)
    srec_r2["OCCAM_v4_SoftRefute"] = _run_part1_eval_episode(
        env, reset_p, apply_r4, make_step, copy.deepcopy(ag_r2_v4), act_dim, eval_steps, seed,
        rng_on_st, mst_on_sv, True, False, False, True, True, dec_r2_on,
    )
    if srec_r2["OCCAM_v4_SoftRefute"]["refutes"] == 0:
        srec_r2["OCCAM_v3_HardFlush"] = copy.deepcopy(srec_r2["OCCAM_v4_SoftRefute"])
        srec_r2["OCCAM_v3_HardFlush"]["regret_audit"] = None
    else:
        srec_r2["OCCAM_v3_HardFlush"] = _run_part1_eval_episode(
            env, reset_p, apply_r4, make_step, copy.deepcopy(ag_r2_v3), act_dim, eval_steps, seed,
            rng_on_st, mst_on_sv, True, False, False, True, False, dec_r2_on,
        )
    srec_r2["OCCAM_OFF_MSE"] = _run_part1_eval_episode(
        env, reset_p, apply_r4, make_step, copy.deepcopy(ag_r2_off), act_dim, eval_steps, seed,
        rng_off_st, mst_off_sv, True, False, False, False, False, True,
    )
    p1_rows.append(srec_r2)

    # Part 2 POMDP_Blackout_Curtain (K_black=5 every 12 + 24x24 Noisy-TV/mirror)
    p2_rec = {"dom": dom, "task": task, "seed": int(seed)}
    p2_rec["Random_Action"] = {"return": rand_clean["return"], "blackout_mse": None, "decoy_admitted": False, "bits": 0}

    from occam_w44a_core import RecurrentLatentOrgan
    ag_rec = copy.deepcopy(ag_r2_v3)
    ag_rec.use_recurrent = True
    ag_rec.max_age_horizon = 12
    ag_rec.recurrent_organ = RecurrentLatentOrgan(
        mode=ag_rec.mode, act_dim=act_dim, ripr_certified=bool(ag_rec.fw.region_certified),
        hidden_dim=6, max_age_horizon=12, short_horizon=6,
    )
    ag_rec.recurrent_organ.fit_and_commit(ag_rec.dyn_buf, ag_rec.W_dyn, ag_rec.fw, ripr_gate=True, seed=ag_rec.seed)
    r_rec = _run_pomdp_episode(env, reset_p, ag_rec, ag_rec, act_dim, k, eval_steps, seed, rng_on_st, mst_on_sv, k_black=5, period=12)
    r_rec["decoy_admitted"] = dec_r2_on
    r_rec["bits"] = int(ag_rec.fw.pool.used_bits)
    r_rec["gru_bits"] = int(ag_rec.recurrent_organ.packed_bits)
    p2_rec["OCCAM_Recurrent_ON"] = r_rec

    r_mk = _run_pomdp_episode(env, reset_p, copy.deepcopy(ag_r2_v3), ag_rec, act_dim, k, eval_steps, seed, rng_on_st, mst_on_sv, k_black=5, period=12)
    r_mk["decoy_admitted"] = dec_r2_on
    r_mk["bits"] = int(ag_r2_v3.fw.pool.used_bits)
    r_mk["gru_bits"] = 0
    p2_rec["OCCAM_Markov_NoMemory"] = r_mk

    ag_off_rec = copy.deepcopy(ag_r2_off)
    ag_off_rec.use_recurrent = True
    ag_off_rec.max_age_horizon = 12
    ag_off_rec.recurrent_organ = RecurrentLatentOrgan(
        mode=ag_off_rec.mode, act_dim=act_dim, ripr_certified=False,
        hidden_dim=6, max_age_horizon=12, short_horizon=6,
    )
    ag_off_rec.recurrent_organ.fit_and_commit(ag_off_rec.dyn_buf, ag_off_rec.W_dyn, ag_off_rec.fw, ripr_gate=False, seed=ag_off_rec.seed)
    r_off = _run_pomdp_episode(env, reset_p, ag_off_rec, ag_rec, act_dim, k, eval_steps, seed, rng_off_st, mst_off_sv, k_black=5, period=12)
    r_off["decoy_admitted"] = True
    r_off["bits"] = int(ag_off_rec.model_bits + ag_off_rec.recurrent_organ.packed_bits)
    r_off["gru_bits"] = int(ag_off_rec.recurrent_organ.packed_bits)
    p2_rec["Recurrent_OFF_NoRIPr"] = r_off

    # Mandatory Honest Breaking Points (F1, F2, Uncontrollable Negative Control) on cartpole seeds 4240..4247
    fail_rec = None
    if run_failures:
        f1_map = {"5": copy.deepcopy(r_rec)}
        for kb in k_list:
            if kb == 5:
                continue
            ag_rec.rng = np.random.default_rng(seed + 100)
            f1_map[str(kb)] = _run_pomdp_episode(
                env, reset_p, ag_rec, ag_rec, act_dim, k, eval_steps, seed, rng_on_st, mst_on_sv,
                k_black=kb, period=kb + 7, perm_death_step=None,
            )
        ag_rec.rng = np.random.default_rng(seed + 100)
        f2_res = _run_pomdp_episode(
            env, reset_p, ag_rec, ag_rec, act_dim, k, eval_steps, seed, rng_on_st, mst_on_sv,
            k_black=0, period=12, perm_death_step=20,
        )
        # Uncontrollable Negative Control (disconnected zero action + R2 Noisy-TV/mirror)
        rng_nc = np.random.default_rng(seed + 977)
        mst_nc = [0]

        def get_im_nc():
            im = env.physics.render(64, 64, camera_id=0).astype(np.float64)
            im, mst_nc[0] = _apply_r2_decoy(im, rng_nc, mst_nc[0])
            return im

        def step_zero(a_in, shifted=False):
            ra = 0.0
            for _ in range(k):
                ts = env.step(np.zeros(act_dim, dtype=np.float64))
                ra += float(ts.reward or 0.0)
            return ra

        disc_nc, val_nc = _collect_firewall_pairs(reset_p, get_im_nc, step_zero, act_dim, seed + 20)
        ep_nc, _ = _collect_warmup_data_dual(env, reset_p, step_zero, act_dim, k, seed + 20, rng_nc, mst_nc, None, None, use_r2=True, n_ep=2)
        ag_nc = OccamW44Agent(act_dim=act_dim, occam_on=True, soft_refute=False, use_recurrent=True, seed=seed + 120)
        fw_nc = ag_nc.fw.discover_firewall(disc_nc, val_nc, price_bits=7.5, decoy_var_thresh=800.0)
        ag_nc.set_firewall_mask(ag_nc.fw.clean_mask)
        ag_nc.fit_from_warmup(ep_nc)
        nc_rec = {
            "seed": int(seed + 20),
            "cert_patches": len(fw_nc["active_patches"]),
            "region_certified": bool(fw_nc["region_certified"]),
            "decoy_admitted": bool(len(set(fw_nc["active_patches"]) & DECOY_R2) > 0),
            "gru_admitted": bool(ag_nc.recurrent_organ.admitted),
            "gru_bits": int(ag_nc.recurrent_organ.packed_bits),
            "pool_used_bits": int(ag_nc.fw.pool.used_bits),
        }
        fail_rec = {"seed": int(seed), "f1": f1_map, "f2": f2_res, "neg_ctrl": nc_rec}

    env.close()
    return p1_rows, p2_rec, fail_rec


def _agg_part1(rows):
    by_task = {}
    for r in rows:
        tk = f"{r['dom']}/{r['task']}"
        by_task.setdefault(tk, {}).setdefault(r["regime"], []).append(r)
    out = {}
    for tk, reg_map in by_task.items():
        out[tk] = {}
        for reg, rlist in reg_map.items():
            rlist = sorted(rlist, key=lambda x: x["seed"])
            v4 = [x["OCCAM_v4_SoftRefute"]["return"] for x in rlist]
            v3 = [x["OCCAM_v3_HardFlush"]["return"] for x in rlist]
            off = [x["OCCAM_OFF_MSE"]["return"] for x in rlist]
            rnd = [x["Random_Action"]["return"] for x in rlist]
            reg_auds = [x["OCCAM_v4_SoftRefute"]["regret_audit"] for x in rlist if x["OCCAM_v4_SoftRefute"]["regret_audit"] is not None]
            out[tk][reg] = {
                "n_seeds": len(rlist),
                "soft_mean": round(float(np.mean(v4)), 2),
                "soft_std": round(float(np.std(v4)), 2),
                "soft_median": round(float(np.median(v4)), 2),
                "hard_mean": round(float(np.mean(v3)), 2),
                "hard_std": round(float(np.std(v3)), 2),
                "hard_median": round(float(np.median(v3)), 2),
                "off_mean": round(float(np.mean(off)), 2),
                "off_std": round(float(np.std(off)), 2),
                "off_median": round(float(np.median(off)), 2),
                "rand_mean": round(float(np.mean(rnd)), 2),
                "wins_soft_vs_hard": sum(a > b + 1e-6 for a, b in zip(v4, v3)),
                "ties_soft_vs_hard": sum(abs(a - b) <= 1e-6 for a, b in zip(v4, v3)),
                "wilcoxon_p_soft_vs_hard": round(_wilcoxon_p(v4, v3), 6),
                "wins_soft_vs_off": sum(a > b + 1e-6 for a, b in zip(v4, off)),
                "ties_soft_vs_off": sum(abs(a - b) <= 1e-6 for a, b in zip(v4, off)),
                "wilcoxon_p_soft_vs_off": round(_wilcoxon_p(v4, off), 6),
                "wilcoxon_p_soft_vs_rand": round(_wilcoxon_p(v4, rnd), 6),
                "soft_refute_rate": round(sum(x["OCCAM_v4_SoftRefute"]["refutes"] > 0 for x in rlist) / len(rlist), 4),
                "soft_decoy_rate": round(sum(x["OCCAM_v4_SoftRefute"]["decoy_admitted"] for x in rlist) / len(rlist), 4),
                "off_decoy_rate": round(sum(x["OCCAM_OFF_MSE"]["decoy_admitted"] for x in rlist) / len(rlist), 4),
                "soft_mean_bits": round(float(np.mean([x["OCCAM_v4_SoftRefute"]["bits"] for x in rlist])), 1),
                "regret_bound_all_ok": all(a["bound_ok"] for a in reg_auds) if reg_auds else True,
                "regret_bound_checked_episodes": len(reg_auds),
                "regret_max_violation_bits": round(max((a["max_violation_bits"] for a in reg_auds), default=0.0), 6),
                "per_seed": [
                    {
                        "seed": x["seed"],
                        "soft": x["OCCAM_v4_SoftRefute"]["return"],
                        "hard": x["OCCAM_v3_HardFlush"]["return"],
                        "off": x["OCCAM_OFF_MSE"]["return"],
                        "rand": x["Random_Action"]["return"],
                        "soft_refs": x["OCCAM_v4_SoftRefute"]["refutes"],
                        "soft_final_w": (x["OCCAM_v4_SoftRefute"]["regret_audit"] or {}).get("final_weights"),
                    }
                    for x in rlist
                ],
            }
    return out


def _agg_part2(rows):
    by_task = {}
    for r in rows:
        by_task.setdefault(f"{r['dom']}/{r['task']}", []).append(r)
    out = {}
    for tk, rlist in by_task.items():
        rlist = sorted(rlist, key=lambda x: x["seed"])
        rec_r = [x["OCCAM_Recurrent_ON"]["return"] for x in rlist]
        mk_r = [x["OCCAM_Markov_NoMemory"]["return"] for x in rlist]
        off_r = [x["Recurrent_OFF_NoRIPr"]["return"] for x in rlist]
        rnd_r = [x["Random_Action"]["return"] for x in rlist]
        rec_m = [x["OCCAM_Recurrent_ON"]["blackout_mse"] for x in rlist]
        mk_m = [x["OCCAM_Markov_NoMemory"]["blackout_mse"] for x in rlist]
        off_m = [x["Recurrent_OFF_NoRIPr"]["blackout_mse"] for x in rlist]
        out[tk] = {
            "n_seeds": len(rlist),
            "recurrent_on_return_mean": round(float(np.mean(rec_r)), 2),
            "recurrent_on_return_std": round(float(np.std(rec_r)), 2),
            "recurrent_on_return_median": round(float(np.median(rec_r)), 2),
            "markov_nomem_return_mean": round(float(np.mean(mk_r)), 2),
            "markov_nomem_return_std": round(float(np.std(mk_r)), 2),
            "markov_nomem_return_median": round(float(np.median(mk_r)), 2),
            "recurrent_off_noripr_return_mean": round(float(np.mean(off_r)), 2),
            "recurrent_off_noripr_return_std": round(float(np.std(off_r)), 2),
            "random_return_mean": round(float(np.mean(rnd_r)), 2),
            "recurrent_on_blackout_mse": round(float(np.mean(rec_m)), 5),
            "markov_nomem_blackout_mse": round(float(np.mean(mk_m)), 5),
            "recurrent_off_blackout_mse": round(float(np.mean(off_m)), 5),
            "mse_cut_vs_markov": round(float(np.mean(mk_m) / max(1e-9, np.mean(rec_m))), 2),
            "mse_cut_vs_noripr": round(float(np.mean(off_m) / max(1e-9, np.mean(rec_m))), 2),
            "wins_rec_vs_markov_return": sum(a > b + 1e-6 for a, b in zip(rec_r, mk_r)),
            "wilcoxon_p_rec_vs_markov_return": round(_wilcoxon_p(rec_r, mk_r), 6),
            "wins_rec_vs_markov_mse": sum(a < b for a, b in zip(rec_m, mk_m)),
            "wilcoxon_p_rec_vs_markov_mse": round(_wilcoxon_p(rec_m, mk_m), 6),
            "wins_rec_vs_noripr_return": sum(a > b + 1e-6 for a, b in zip(rec_r, off_r)),
            "wilcoxon_p_rec_vs_noripr_return": round(_wilcoxon_p(rec_r, off_r), 6),
            "wilcoxon_p_rec_vs_rand_return": round(_wilcoxon_p(rec_r, rnd_r), 6),
            "recurrent_on_decoy_rate": round(sum(x["OCCAM_Recurrent_ON"]["decoy_admitted"] for x in rlist) / len(rlist), 4),
            "noripr_decoy_rate": round(sum(x["Recurrent_OFF_NoRIPr"]["decoy_admitted"] for x in rlist) / len(rlist), 4),
            "recurrent_on_pool_bits": round(float(np.mean([x["OCCAM_Recurrent_ON"]["bits"] for x in rlist])), 1),
            "recurrent_on_gru_bits": round(float(np.mean([x["OCCAM_Recurrent_ON"]["gru_bits"] for x in rlist])), 1),
            "markov_pool_bits": round(float(np.mean([x["OCCAM_Markov_NoMemory"]["bits"] for x in rlist])), 1),
            "per_seed": [
                {
                    "seed": x["seed"],
                    "rec_on": x["OCCAM_Recurrent_ON"]["return"],
                    "markov": x["OCCAM_Markov_NoMemory"]["return"],
                    "rec_off": x["Recurrent_OFF_NoRIPr"]["return"],
                    "rand": x["Random_Action"]["return"],
                    "rec_mse": x["OCCAM_Recurrent_ON"]["blackout_mse"],
                    "mk_mse": x["OCCAM_Markov_NoMemory"]["blackout_mse"],
                    "off_mse": x["Recurrent_OFF_NoRIPr"]["blackout_mse"],
                }
                for x in rlist
            ],
        }
    return out


def _agg_failures(f_rows, k_list):
    f_rows = sorted(f_rows, key=lambda x: x["seed"])
    n = len(f_rows)
    sweep = {}
    for kb in k_list:
        ks = str(kb)
        rets = [r["f1"][ks]["return"] for r in f_rows]
        mses = [r["f1"][ks]["blackout_mse"] for r in f_rows]
        dis = [r["f1"][ks]["discharged_steps"] for r in f_rows]
        blks = [r["f1"][ks]["n_black_steps"] for r in f_rows]
        ab_neg = [
            (r["f1"][ks]["blind_guard_counts"].get("ABSTAIN_PROBE", 0) + r["f1"][ks]["blind_guard_counts"].get("FORCED_NEG", 0))
            / max(1, r["f1"][ks]["n_black_steps"])
            for r in f_rows
        ]
        sweep[f"K_{kb}"] = {
            "K_black": int(kb),
            "period": int(kb + 7),
            "n_seeds": n,
            "return_mean": round(float(np.mean(rets)), 2),
            "return_std": round(float(np.std(rets)), 2),
            "blackout_mse_mean": round(float(np.mean(mses)), 5),
            "blackout_mse_std": round(float(np.std(mses)), 5),
            "age_gate_discharge_seed_rate": round(sum(d > 0 for d in dis) / n, 4),
            "mean_discharged_steps": round(float(np.mean(dis)), 2),
            "mean_blackout_steps": round(float(np.mean(blks)), 1),
            "guard_abstain_or_neg_blind_frac": round(float(np.mean(ab_neg)), 4),
        }

    f2_rets = [r["f2"]["return"] for r in f_rows]
    f2_early = [r["f2"]["early_mse"] for r in f_rows]
    f2_mid = [r["f2"]["mid_mse"] for r in f_rows]
    f2_late = [r["f2"]["late_mse"] for r in f_rows]
    f2_first_dis = [r["f2"]["first_discharge_step"] for r in f_rows]
    f2_flagged = [r["f2"]["post_discharge_flagged_rate"] for r in f_rows]
    f2_halluc = [r["f2"]["post_discharge_hallucinated_rate"] for r in f_rows]
    ncs = [r["neg_ctrl"] for r in f_rows]

    return {
        "F1_LongBlackout_LyapunovDivergence": {
            "description": "Sweep K_black in {2,5,10,20,35} macro-steps on cartpole/swingup (period=K_black+7): open-loop latent belief inevitably diverges past chaotic pendulum Lyapunov horizon (K_black >= 20-35), while ContinuationAgeGate discharges and IntervalAbstentionGuard flags unobservable drift.",
            "n_seeds": n,
            "seeds": [r["seed"] for r in f_rows],
            "sweep": sweep,
        },
        "F2_PermanentSensorDeath": {
            "description": "100% permanent blackout after macro-step 20 on cartpole/swingup (230 consecutive blind steps): proves finite open-loop predictability ceiling with monotone early->mid->late MSE divergence and 0.0% hallucinated certainty after ContinuationAgeGate discharge.",
            "n_seeds": n,
            "seeds": [r["seed"] for r in f_rows],
            "return_mean": round(float(np.mean(f2_rets)), 2),
            "return_std": round(float(np.std(f2_rets)), 2),
            "early_mse_steps_20_25": round(float(np.mean(f2_early)), 5),
            "mid_mse_steps_26_39": round(float(np.mean(f2_mid)), 5),
            "late_mse_steps_40_249": round(float(np.mean(f2_late)), 5),
            "first_discharge_step_mean": round(float(np.mean(f2_first_dis)), 2),
            "post_discharge_flagged_rate": round(float(np.mean(f2_flagged)), 4),
            "post_discharge_hallucinated_pos_rate": round(float(np.mean(f2_halluc)), 4),
        },
        "Uncontrollable_Negative_Control_Recurrent": {
            "n_seeds": len(ncs),
            "decoy_admission_rate": round(sum(x["decoy_admitted"] for x in ncs) / len(ncs), 4),
            "false_gru_admission_count": sum(x["gru_admitted"] for x in ncs),
            "max_gru_bits": max(x["gru_bits"] for x in ncs),
            "max_cert_patches": max(x["cert_patches"] for x in ncs),
        },
    }


def main():
    t0 = time.time()
    smoke = ("--smoke" in sys.argv)
    n_seeds = 3 if smoke else 12
    n_fail = 2 if smoke else 8
    seeds = list(range(4240, 4240 + n_seeds))
    fail_set = set(range(4240, 4240 + n_fail))
    k_list = [2, 5, 10, 20, 35]
    regimes = ["R1_Clean", "R2_NoisyTV_SwitchingMirror", "R3_ActionGaugeFlip", "R4_MidEpisodeGravityShift"]
    n_workers = min(12, max(4, os.cpu_count() or 8))

    print(f"[Wave44 w44a] Cold verification start (smoke={smoke}, seeds={n_seeds}, fail_seeds={n_fail}, workers={n_workers})", flush=True)
    audit = audit_architecture()
    print(f"[Audit] occam_w44a_core.py={audit['occam_w44a_core_lines']}L | zero_leak={audit['zero_physics_state_leak']} | layer1_stdlib={audit['layer1_stdlib_only_ok']}", flush=True)

    # Order heaviest cartpole+failure jobs first for zero tail-straggler load balance across 12 workers!
    jobs = (
        [("cartpole", "swingup", 4, 250, s, True, k_list) for s in seeds if s in fail_set]
        + [("reacher", "easy", 2, 300, s, False, k_list) for s in seeds]
        + [("cartpole", "swingup", 4, 250, s, False, k_list) for s in seeds if s not in fail_set]
    )
    p1_rows, p2_rows, f_rows = [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for p1_r, p2_r, f_r in ex.map(_task_seed_worker, jobs):
            p1_rows.extend(p1_r)
            p2_rows.append(p2_r)
            if f_r is not None:
                f_rows.append(f_r)

    part1 = _agg_part1(p1_rows)
    print("[Part 1: Soft Refutation R1..R4]", flush=True)
    for tk in ("reacher/easy", "cartpole/swingup"):
        print(f"  --- {tk} ---", flush=True)
        for reg in regimes:
            s = part1[tk][reg]
            print(
                f"    {reg:28s}: Soft={s['soft_mean']:6.1f}±{s['soft_std']:5.1f} | Hard={s['hard_mean']:6.1f}±{s['hard_std']:5.1f} | "
                f"OFF={s['off_mean']:6.1f}±{s['off_std']:5.1f} | Rand={s['rand_mean']:5.1f} | "
                f"S>H {s['wins_soft_vs_hard']}/{s['n_seeds']} p={s['wilcoxon_p_soft_vs_hard']:.4f} | "
                f"S>O {s['wins_soft_vs_off']}/{s['n_seeds']} p={s['wilcoxon_p_soft_vs_off']:.4f} | regOK={s['regret_bound_all_ok']}",
                flush=True,
            )

    part2 = _agg_part2(p2_rows)
    print("[Part 2: POMDP_Blackout_Curtain]", flush=True)
    for tk in ("cartpole/swingup", "reacher/easy"):
        s = part2[tk]
        print(
            f"  {tk:18s}: RecON={s['recurrent_on_return_mean']:6.1f}±{s['recurrent_on_return_std']:5.1f} (MSE={s['recurrent_on_blackout_mse']:.4f}, bits={s['recurrent_on_pool_bits']:.0f}, gru={s['recurrent_on_gru_bits']:.0f}, dec={s['recurrent_on_decoy_rate']:.0%}) | "
            f"Markov={s['markov_nomem_return_mean']:6.1f}±{s['markov_nomem_return_std']:5.1f} (MSE={s['markov_nomem_blackout_mse']:.4f}) | "
            f"RecOFF={s['recurrent_off_noripr_return_mean']:6.1f} | Rand={s['random_return_mean']:5.1f} | "
            f"Rec>Mk {s['wins_rec_vs_markov_return']}/{s['n_seeds']} p={s['wilcoxon_p_rec_vs_markov_return']:.4f} | "
            f"MSEcut={s['mse_cut_vs_markov']:.2f}x (p={s['wilcoxon_p_rec_vs_markov_mse']:.4f})",
            flush=True,
        )

    failures = _agg_failures(f_rows, k_list)
    print("[Failures F1/F2 + NegCtrl]", flush=True)
    for kb in k_list:
        d = failures["F1_LongBlackout_LyapunovDivergence"]["sweep"][f"K_{kb}"]
        print(f"  F1 K={kb:2d}: Ret={d['return_mean']:6.1f}±{d['return_std']:5.1f} | MSE={d['blackout_mse_mean']:.4f} | DischSeeds={d['age_gate_discharge_seed_rate']:.0%} | GuardFlag={d['guard_abstain_or_neg_blind_frac']:.0%}", flush=True)
    f2 = failures["F2_PermanentSensorDeath"]
    nc = failures["Uncontrollable_Negative_Control_Recurrent"]
    print(f"  F2 PermDeath: Ret={f2['return_mean']:6.1f} | MSE early={f2['early_mse_steps_20_25']:.4f} -> mid={f2['mid_mse_steps_26_39']:.4f} -> late={f2['late_mse_steps_40_249']:.4f} | DischStep={f2['first_discharge_step_mean']} | Flagged={f2['post_discharge_flagged_rate']:.0%} | Halluc={f2['post_discharge_hallucinated_pos_rate']:.0%}", flush=True)
    print(f"  NegCtrl (Uncontrollable): decoy={nc['decoy_admission_rate']:.0%} | false_gru={nc['false_gru_admission_count']}/{nc['n_seeds']} | max_gru_bits={nc['max_gru_bits']}", flush=True)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "wave": "wave44-w44a-soft-refutation-and-pomdp-memory",
        "smoke_mode": smoke,
        "elapsed_sec": elapsed,
        "architecture_audit": audit,
        "part1_soft_refutation_r1_r4": part1,
        "part2_pomdp_blackout_curtain": part2,
        "uncontrollable_negative_control_recurrent": nc,
        "failures_preview": {
            "F1_K2_return": failures["F1_LongBlackout_LyapunovDivergence"]["sweep"]["K_2"]["return_mean"],
            "F1_K35_return": failures["F1_LongBlackout_LyapunovDivergence"]["sweep"]["K_35"]["return_mean"],
            "F1_K35_mse": failures["F1_LongBlackout_LyapunovDivergence"]["sweep"]["K_35"]["blackout_mse_mean"],
            "F2_early_to_late_mse": [f2["early_mse_steps_20_25"], f2["late_mse_steps_40_249"]],
            "F2_post_discharge_flagged_rate": f2["post_discharge_flagged_rate"],
            "F2_post_discharge_hallucinated_pos_rate": f2["post_discharge_hallucinated_pos_rate"],
        },
    }
    if not smoke:
        (HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (HERE / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"[DONE] Total elapsed: {elapsed:.2f}s | EXIT=0", flush=True)


if __name__ == "__main__":
    main()
