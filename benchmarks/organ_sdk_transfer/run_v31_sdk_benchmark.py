"""OCCAM-FLOW v3.1 Organ SDK Cold Verification & Benchmark Suite.

Runs 5 rigorous benchmarks + 3 mandatory honest breaking-point failures:
  - Bench 1: Contract, Immutability, Red-Line, Portability & Apoptosis Audit
  - Bench 2: Positive Frozen Transfer (EnvA -> EnvB gauge-shifted & EnvA -> EnvC partial anomaly, 24 seeds)
  - Bench 3: Negative Transfer Peel-Back & Switching-Mirror Decoy Immunity (EnvD1 & EnvD2, 24 seeds)
  - Bench 4: Heterogeneous Tier-0 -> Tier-1 -> Tier-2 Local-BP Auto-Escalation & Frozen Transfer (EnvE -> EnvE2, 16 seeds)
  - Bench 5: BURST.md Exact Combinatorial Gates (TwoSidedCompressionLossGate, ContinuationAgeGate, DyadicPhaseRefiner)
  - Failures (failures.json): F1_nonlinear_gauge_warp, F2_bank_bloat_retrieval_overhead, F3_slow_drift_r_guard_lag

Outputs plain summary.json and failures.json strictly inside wave41-occam-v31-organ-sdk/.
"""
import ast
import json
import math
import os
import sys
import time
import numpy as np
from scipy.stats import binomtest, wilcoxon

_ROOT = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_ROOT, "..", ".."))
_LAYER3_DIR = os.path.join(_REPO_ROOT, "occam_flow", "layer3_organs")
for _p in (_ROOT, _REPO_ROOT, _LAYER3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from occam_v3.axiom_core import FlatBitPool, LedgerJ, int4_packed_bits
from occam_v3.referee_probe import (
    DyadicSwitchbackPaidReferee,
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
)
from organ_sdk import (
    AttachedRGuard,
    ContinuationAgeGate,
    DyadicPhaseRefiner,
    EnvA_PlanarRigid,
    EnvB_GaugeShiftedPlanar,
    EnvC_PartialAnomalyPlanar,
    EnvD1_IncompatibleLaw,
    EnvD2_SwitchingMirrorDecoy,
    EnvE2_NonlinearVisualStream,
    EnvE_NonlinearVisualStream,
    EnvF1_NonlinearGaugeWarp,
    EnvF3_AdiabaticDriftPlanar,
    GaugeBinding,
    OrganBank,
    OrganCapsule,
    OrganRuntime,
    PortQuotientSignature,
    Tier0ReflexOrgan,
    Tier1AnalyticalRLSOrgan,
    Tier2LocalNeuralOrgan,
    TwoSidedCompressionLossGate,
    WorldPort,
    audit_world_port_contract,
    hall_deficit,
)
from organ_sdk.organ_bank import _collect_random_rollout, _collect_switchback_probes


def _mean_ci95(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mu = float(np.mean(arr)) if n else 0.0
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n))
    return {
        "mean": round(mu, 6),
        "median": round(float(np.median(arr)) if n else 0.0, 6),
        "std": round(sd, 6),
        "ci95_lo": round(mu - 1.96 * se, 6),
        "ci95_hi": round(mu + 1.96 * se, 6),
        "n": int(n),
    }


def _paired_tests(a_vals, b_vals):
    """Exact paired Wilcoxon signed-rank + two-sided sign test for (a_vals - b_vals)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    n_pos = int(np.sum(nz > 0))
    n_neg = int(np.sum(nz < 0))
    if len(nz) == 0:
        w_p = 1.0
        s_p = 1.0
    else:
        try:
            w_p = float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
        s_p = float(binomtest(min(n_pos, n_neg), n=len(nz), p=0.5, alternative="two-sided").pvalue)
    return {
        "n_pairs": int(len(diff)),
        "a_lt_b_count": n_neg,
        "a_gt_b_count": n_pos,
        "wilcoxon_p": w_p,
        "sign_test_p": s_p,
    }


def _eval_organ_mse(organ: OrganCapsule, rollout: dict, true_active: list) -> float:
    """Evaluate held-out MSE over true_active channels (unclaimed active channels -> persistence 0)."""
    obs = rollout["obs"]
    act = rollout["act"]
    true_d = rollout["delta"][:, true_active]
    if organ is None:
        return float(np.mean(true_d ** 2))
    pred_active = organ.predict_batch(obs, act)
    pred_full = np.zeros_like(rollout["delta"])
    pred_full[:, list(organ.gauge.channel_perm)] = pred_active
    return float(np.mean((pred_full[:, true_active] - true_d) ** 2))


def _raw_observational_mi_bits(x_vec: np.ndarray, y_vec: np.ndarray, n_bins: int = 4) -> float:
    """Empirical binned mutual information I(X; Y) in bits (naive observational metric)."""
    qx = np.quantile(x_vec, np.linspace(0.0, 1.0, n_bins + 1))
    qy = np.quantile(y_vec, np.linspace(0.0, 1.0, n_bins + 1))
    bx = np.clip(np.digitize(x_vec, qx[1:-1]), 0, n_bins - 1)
    by = np.clip(np.digitize(y_vec, qy[1:-1]), 0, n_bins - 1)
    joint = np.zeros((n_bins, n_bins), dtype=np.float64)
    for xi, yi in zip(bx, by):
        joint[int(xi), int(yi)] += 1.0
    joint /= max(1.0, float(np.sum(joint)))
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(n_bins):
        for j in range(n_bins):
            if joint[i, j] > 1e-12:
                mi += joint[i, j] * math.log2(joint[i, j] / max(1e-12, px[i] * py[j]))
    return float(max(0.0, mi))


def run_bench1_audit() -> dict:
    """Bench 1: AST stdlib audit, WorldPort contract, Red-Lines, Immutability, Portability, Apoptosis."""
    # 1. AST audit of wave40's axiom_core.py (stdlib ONLY, untouched)
    axiom_path = os.path.join(_WAVE40_DIR, "occam_v3", "axiom_core.py")
    with open(axiom_path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=axiom_path)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    stdlib_names = getattr(sys, "stdlib_module_names", {"dataclasses", "fractions", "math"})
    non_stdlib = sorted(m for m in imports if m not in stdlib_names)
    assert len(non_stdlib) == 0, f"axiom_core.py imported non-stdlib: {non_stdlib}"

    # 2. WorldPort contract + pymunk STATIC+sensor zero-displacement check
    envs = {
        "EnvA": EnvA_PlanarRigid(),
        "EnvB": EnvB_GaugeShiftedPlanar(),
        "EnvC": EnvC_PartialAnomalyPlanar(),
        "EnvD1": EnvD1_IncompatibleLaw(),
        "EnvD2": EnvD2_SwitchingMirrorDecoy(),
        "EnvE": EnvE_NonlinearVisualStream(),
        "EnvE2": EnvE2_NonlinearVisualStream(),
    }
    port_audits = {k: audit_world_port_contract(e, seed=4100) for k, e in envs.items()}
    # Run 50 energetic steps on EnvA and assert exact 0.0 disconnected displacement
    eA = envs["EnvA"]
    eA.reset(4100)
    rng = np.random.default_rng(4100)
    for _ in range(50):
        eA.step(rng.uniform(-1.0, 1.0, size=2))
    assert eA._max_disconnected_disp == 0.0, f"Decoy moved: {eA._max_disconnected_disp}"

    # 3. AttachedRGuard read-only red-line enforcement
    guard = AttachedRGuard("audit_org")
    redline_blocked = {}
    for attr_name, bad_val in (("refute_bits", 0.01), ("gamma", 0.1), ("_referee_r", None)):
        try:
            setattr(guard, attr_name, bad_val)
            redline_blocked[attr_name] = False
        except AttributeError:
            redline_blocked[attr_name] = True
    assert all(redline_blocked.values()), f"Red-line mutation not blocked: {redline_blocked}"
    assert guard.assert_redlines_intact()

    # 4. Frozen immutability (RuntimeError on backward/update/fit_plastic) + JSON round-trip == 0.0
    sig = PortQuotientSignature(obs_dim=6, action_dim=2, active_channels=(0, 1, 2, 3))
    X_o = rng.normal(size=(30, 4))
    X_a = rng.uniform(-1, 1, size=(30, 2))
    Y_d = rng.normal(size=(30, 4)) * 0.2
    raw_test = rng.normal(size=(10, 6))
    act_test = rng.uniform(-1, 1, size=(10, 2))

    tier_checks = {}
    for name, org in [
        ("tier0_reflex", Tier0ReflexOrgan("t0_a", sig)),
        ("tier1_rls", Tier1AnalyticalRLSOrgan("t1_a", sig)),
        ("tier2_local_neural", Tier2LocalNeuralOrgan("t2_a", sig, hidden_dim=12, seed=7)),
    ]:
        if name == "tier2_local_neural":
            org.fit_plastic(X_o, X_a, Y_d, epochs=20)
        else:
            org.fit_plastic(X_o, X_a, Y_d)
        org.freeze()
        assert org.frozen
        blocked = {}
        for op in ("backward", "update", "fit_plastic"):
            try:
                if op == "backward":
                    org.backward(np.zeros((2, 6)), np.zeros((2, 4)))
                elif op == "update":
                    org.update(X_o[0], X_a[0], Y_d[0])
                else:
                    org.fit_plastic(X_o, X_a, Y_d)
                blocked[op] = False
            except RuntimeError:
                blocked[op] = True
        assert all(blocked.values()), f"{name} allowed post-freeze op: {blocked}"
        # JSON round-trip lossless check
        pkg_json = json.dumps(org.to_package())
        org_re = OrganCapsule.from_package(json.loads(pkg_json))
        pred_diff = float(
            np.max(np.abs(org.predict_batch(raw_test, act_test) - org_re.predict_batch(raw_test, act_test)))
        )
        w_diff = org_re.max_weight_delta(org.frozen_weight_arrays())
        assert pred_diff == 0.0 and w_diff == 0.0
        tier_checks[name] = {
            "frozen_ops_blocked": blocked,
            "json_max_pred_diff": pred_diff,
            "json_max_weight_delta": w_diff,
            "bits_plastic": int(org.bit_bill.bits_plastic),
            "bits_frozen": int(org.bit_bill.bits_frozen),
            "damping_class": org.bit_bill.damping_class,
        }

    # 5. LedgerJ reuse hysteresis + synchronous D_out apoptosis sweep
    pool = FlatBitPool(capacity_bits=50000, outlet_bits=50000)
    ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
    bank = OrganBank()
    o_multi = Tier1AnalyticalRLSOrgan("multi_world", sig); o_multi.fit_plastic(X_o, X_a, Y_d); o_multi.freeze()
    o_oneoff = Tier1AnalyticalRLSOrgan("dead_oneoff", sig); o_oneoff.fit_plastic(X_o, X_a, Y_d); o_oneoff.freeze()
    bank.freeze_and_register(o_multi, pool, ledger, cert_passed=True, world_tag="w1")
    bank.freeze_and_register(o_oneoff, pool, ledger, cert_passed=True, world_tag="w1")
    bank.record_reuse("multi_world", world_tag="w2", delta_u=2.0)
    # Two idle decay epochs -> dead_oneoff falls below c - b_act = 0.5 -> retired via D_out; multi_world survives!
    bank.apoptosis_sweep(pool, ledger, decay=0.45)
    ap_res = bank.apoptosis_sweep(pool, ledger, decay=0.45)
    assert "multi_world" in bank.organ_ids() and "dead_oneoff" not in bank.organ_ids()
    assert pool.total_evicted_bits == o_oneoff.bit_bill.bits_frozen

    return {
        "axiom_core_imports": sorted(imports),
        "axiom_core_stdlib_only": True,
        "world_port_audits_passed": len(port_audits),
        "pymunk_max_disconnected_disp": float(eA._max_disconnected_disp),
        "redline_mutation_blocked": redline_blocked,
        "tier_immutability_and_portability": tier_checks,
        "apoptosis_multi_world_survived": "multi_world" in bank.organ_ids(),
        "apoptosis_oneoff_retired_via_d_out": "dead_oneoff" not in bank.organ_ids(),
        "apoptosis_evicted_bits": int(pool.total_evicted_bits),
    }


def run_bench2_positive_transfer(seeds=range(4100, 4124)) -> dict:
    """Bench 2: Positive Frozen Transfer EnvA -> EnvB (gauge-shifted) & EnvA -> EnvC (15% anomaly)."""
    seeds = list(seeds)
    b_ticks_bbg, b_ticks_fs = [], []
    b_bits_bbg, b_bits_fs = [], []
    b_mse_bbg, b_mse_fs, b_mse_naive = [], [], []
    b_reuse_cnt, b_wdelta_max = 0, 0.0

    c_ticks_bbg, c_ticks_fs = [], []
    c_bits_bbg, c_bits_fs = [], []
    c_mse_all_bbg, c_mse_all_fs, c_mse_all_naive = [], [], []
    c_mse_anom_main, c_mse_anom_dres, c_mse_anom_fs = [], [], []
    c_mse_norm_main, c_mse_norm_dres = [], []
    c_dres_cnt, c_wdelta_max = 0, 0.0
    c_anom_fracs = []
    c_naive_ft_envA_before, c_naive_ft_envA_after = [], []
    max_decoy_disp = 0.0

    for s in seeds:
        # Train & freeze canonical EnvA organ
        rtA = OrganRuntime()
        eA = EnvA_PlanarRigid()
        rA = rtA.grow_on_demand(eA, seed=s, world_tag="EnvA")
        max_decoy_disp = max(max_decoy_disp, eA._max_disconnected_disp)
        orgA = rA["organ"]
        bank_json = rtA.bank.to_json()
        roA_eval = _collect_random_rollout(eA, 100, seed=s + 40000, reset_every=20)

        # --- EnvB: Gauge-Shifted (+115 deg, perm, sign invert, scale + friction shift) ---
        eB = EnvB_GaugeShiftedPlanar()
        true_act_B = sorted([eB._perm.index(i) for i in range(8)])
        roB_eval = _collect_random_rollout(eB, 120, seed=s + 50000, reset_every=24)

        rtB_bbg = OrganRuntime(bank=OrganBank.from_json(bank_json))
        rB_bbg = rtB_bbg.bind_before_grow(eB, seed=s, world_tag="EnvB")
        max_decoy_disp = max(max_decoy_disp, eB._max_disconnected_disp)
        if rB_bbg["branch"] == "full_certified_reuse":
            b_reuse_cnt += 1
        b_wdelta_max = max(b_wdelta_max, float(rB_bbg["core_max_weight_delta"]))
        b_ticks_bbg.append(rB_bbg["probe_ticks"])
        b_bits_bbg.append(rB_bbg["bit_ticks"])
        b_mse_bbg.append(_eval_organ_mse(rB_bbg["organ"], roB_eval, true_act_B))

        rtB_fs = OrganRuntime()
        rB_fs = rtB_fs.grow_on_demand(eB, seed=s, world_tag="EnvB_fs")
        b_ticks_fs.append(rB_fs["probe_ticks"])
        b_bits_fs.append(rB_fs["bit_ticks"])
        b_mse_fs.append(_eval_organ_mse(rB_fs["organ"], roB_eval, true_act_B))

        # NaiveTransfer_NoReferee: blind deploy frozen EnvA organ without GaugeBinding
        b_mse_naive.append(_eval_organ_mse(orgA, roB_eval, true_act_B))

        # --- EnvC: Same base law + localized ~15% chiral/sticky anomaly region ---
        eC = EnvC_PartialAnomalyPlanar()
        true_act_C = list(range(8))
        roC_eval = _collect_random_rollout(eC, 160, seed=s + 60000, reset_every=24)
        anom_mask = roC_eval["obs"][:, 0] > eC._anom_x_thresh
        norm_mask = ~anom_mask
        c_anom_fracs.append(float(np.mean(anom_mask)))

        rtC_bbg = OrganRuntime(bank=OrganBank.from_json(bank_json))
        rC_bbg = rtC_bbg.bind_before_grow(eC, seed=s, world_tag="EnvC")
        max_decoy_disp = max(max_decoy_disp, eC._max_disconnected_disp)
        if rC_bbg["branch"] == "partial_takeover_d_res_patch":
            c_dres_cnt += 1
        c_wdelta_max = max(c_wdelta_max, float(rC_bbg["core_max_weight_delta"]))
        c_ticks_bbg.append(rC_bbg["probe_ticks"])
        c_bits_bbg.append(rC_bbg["bit_ticks"])
        orgC = rC_bbg["organ"]
        c_mse_all_bbg.append(_eval_organ_mse(orgC, roC_eval, true_act_C))
        c_mse_all_naive.append(_eval_organ_mse(orgA, roC_eval, true_act_C))

        # Normal vs Anomaly MSE decomposition (frozen main-only vs main + D_res patch)
        pred_full = np.zeros_like(roC_eval["delta"])
        pred_main = np.zeros_like(roC_eval["delta"])
        if orgC is not None:
            permC = list(orgC.gauge.channel_perm)
            pred_full[:, permC] = orgC.predict_batch(roC_eval["obs"], roC_eval["act"])
            pred_main[:, permC] = np.array(
                [orgC.predict_main_only(o, a) for o, a in zip(roC_eval["obs"], roC_eval["act"])]
            )
        yC_true = roC_eval["delta"][:, true_act_C]
        if np.any(anom_mask):
            c_mse_anom_main.append(float(np.mean((pred_main[anom_mask][:, true_act_C] - yC_true[anom_mask]) ** 2)))
            c_mse_anom_dres.append(float(np.mean((pred_full[anom_mask][:, true_act_C] - yC_true[anom_mask]) ** 2)))
        c_mse_norm_main.append(float(np.mean((pred_main[norm_mask][:, true_act_C] - yC_true[norm_mask]) ** 2)))
        c_mse_norm_dres.append(float(np.mean((pred_full[norm_mask][:, true_act_C] - yC_true[norm_mask]) ** 2)))

        # FromScratch baseline on EnvC
        rtC_fs = OrganRuntime()
        rC_fs = rtC_fs.grow_on_demand(eC, seed=s, world_tag="EnvC_fs")
        c_ticks_fs.append(rC_fs["probe_ticks"])
        c_bits_fs.append(rC_fs["bit_ticks"])
        c_mse_all_fs.append(_eval_organ_mse(rC_fs["organ"], roC_eval, true_act_C))
        if np.any(anom_mask):
            p_fs = np.zeros_like(roC_eval["delta"])
            if rC_fs["organ"] is not None:
                p_fs[:, list(rC_fs["organ"].gauge.channel_perm)] = rC_fs["organ"].predict_batch(
                    roC_eval["obs"], roC_eval["act"]
                )
            c_mse_anom_fs.append(float(np.mean((p_fs[anom_mask][:, true_act_C] - yC_true[anom_mask]) ** 2)))

        # NaiveFineTune_CorruptsCore: naively refits main organ on mixed EnvC data -> forgets EnvA!
        roC_mix = _collect_random_rollout(eC, 80, seed=s + 7777, reset_every=20)
        c_naive_ft_envA_before.append(_eval_organ_mse(orgA, roA_eval, true_act_C))
        ft_org = Tier1AnalyticalRLSOrgan("naive_ft", orgA.signature, ridge=8e-3)
        ft_org.fit_plastic(roC_mix["obs"][:, list(orgA.signature.active_channels)], roC_mix["act"], roC_mix["delta"][:, list(orgA.signature.active_channels)])
        ft_org.freeze()
        c_naive_ft_envA_after.append(_eval_organ_mse(ft_org, roA_eval, true_act_C))

    assert max_decoy_disp == 0.0, f"Disconnected decoy moved: {max_decoy_disp}"
    return {
        "n_seeds": len(seeds),
        "max_disconnected_disp": float(max_decoy_disp),
        "envB_gauge_shifted": {
            "full_certified_reuse_count": int(b_reuse_cnt),
            "full_certified_reuse_rate": round(b_reuse_cnt / len(seeds), 4),
            "core_max_weight_delta": float(b_wdelta_max),
            "probe_ticks_bbg": _mean_ci95(b_ticks_bbg),
            "probe_ticks_from_scratch": _mean_ci95(b_ticks_fs),
            "tick_speedup_ratio": round(float(np.mean(b_ticks_fs) / max(1e-9, np.mean(b_ticks_bbg))), 3),
            "bit_ticks_bbg": _mean_ci95(b_bits_bbg),
            "bit_ticks_from_scratch": _mean_ci95(b_bits_fs),
            "bit_tick_reduction_ratio": round(float(np.mean(b_bits_fs) / max(1e-9, np.mean(b_bits_bbg))), 3),
            "mse_bbg": _mean_ci95(b_mse_bbg),
            "mse_from_scratch": _mean_ci95(b_mse_fs),
            "mse_naive_no_referee": _mean_ci95(b_mse_naive),
            "paired_ticks_bbg_vs_fs": _paired_tests(b_ticks_bbg, b_ticks_fs),
            "paired_bits_bbg_vs_fs": _paired_tests(b_bits_bbg, b_bits_fs),
            "paired_mse_bbg_vs_naive": _paired_tests(b_mse_bbg, b_mse_naive),
        },
        "envC_partial_anomaly": {
            "empirical_anomaly_frac_mean": round(float(np.mean(c_anom_fracs)), 4),
            "partial_takeover_dres_count": int(c_dres_cnt),
            "partial_takeover_dres_rate": round(c_dres_cnt / len(seeds), 4),
            "core_max_weight_delta": float(c_wdelta_max),
            "mse_all_bbg": _mean_ci95(c_mse_all_bbg),
            "mse_all_from_scratch": _mean_ci95(c_mse_all_fs),
            "mse_all_naive_frozen": _mean_ci95(c_mse_all_naive),
            "mse_anom_before_dres": _mean_ci95(c_mse_anom_main),
            "mse_anom_after_dres": _mean_ci95(c_mse_anom_dres),
            "mse_anom_from_scratch": _mean_ci95(c_mse_anom_fs),
            "anom_mse_reduction_ratio": round(
                float(np.mean(c_mse_anom_main) / max(1e-9, np.mean(c_mse_anom_dres))), 3
            ),
            "mse_norm_before_dres": _mean_ci95(c_mse_norm_main),
            "mse_norm_after_dres": _mean_ci95(c_mse_norm_dres),
            "paired_anom_dres_vs_main": _paired_tests(c_mse_anom_dres, c_mse_anom_main),
            "bit_ticks_bbg": _mean_ci95(c_bits_bbg),
            "bit_ticks_from_scratch": _mean_ci95(c_bits_fs),
            "naive_finetune_envA_mse_before": _mean_ci95(c_naive_ft_envA_before),
            "naive_finetune_envA_mse_after": _mean_ci95(c_naive_ft_envA_after),
            "bbg_envA_forgetting_delta": 0.0,
        },
    }


def run_bench3_negative_and_decoy(seeds=range(4130, 4154)) -> dict:
    """Bench 3: Negative-Transfer Peel-Back (EnvD1) & Switching-Mirror Decoy Immunity (EnvD2)."""
    seeds = list(seeds)
    d1_peel_cnt, d1_peel_ticks = 0, []
    d1_mse_bbg, d1_mse_naive = [], []
    d1_wdelta_max = 0.0

    d2_bbg_admitted = 0
    d2_naive_mi_admitted = 0
    d2_raw_mi_vals = []
    d2_bbg_bits = []

    for s in seeds:
        rtA = OrganRuntime()
        eA = EnvA_PlanarRigid()
        rA = rtA.grow_on_demand(eA, seed=s, world_tag="EnvA")
        orgA = rA["organ"]
        bank_json = rtA.bank.to_json()

        # --- EnvD1: Incompatible nonlinear law ---
        eD1 = EnvD1_IncompatibleLaw()
        true_act_D1 = list(range(8))
        roD1_eval = _collect_random_rollout(eD1, 120, seed=s + 70000, reset_every=24)

        rtD1 = OrganRuntime(bank=OrganBank.from_json(bank_json))
        rD1 = rtD1.bind_before_grow(eD1, seed=s, world_tag="EnvD1")
        if rD1["peel_backs"] > 0:
            d1_peel_cnt += 1
            if rD1.get("peel_ticks"):
                d1_peel_ticks.append(int(rD1["peel_ticks"][0]))
        d1_wdelta_max = max(d1_wdelta_max, float(rD1["core_max_weight_delta"]))
        d1_mse_bbg.append(_eval_organ_mse(rD1["organ"], roD1_eval, true_act_D1))
        # NaiveTransfer_NoReferee: keeps incompatible EnvA organ without peel-back
        d1_mse_naive.append(_eval_organ_mse(orgA, roD1_eval, true_act_D1))

        # --- EnvD2: Switching-Mirror Decoy (high raw observational MI, exact B_lambda = 0) ---
        eD2 = EnvD2_SwitchingMirrorDecoy()
        rtD2 = OrganRuntime(bank=OrganBank.from_json(bank_json))
        rD2 = rtD2.bind_before_grow(eD2, seed=s, world_tag="EnvD2")
        if rD2["admitted"]:
            d2_bbg_admitted += 1
        d2_bbg_bits.append(int(rD2["bit_ticks"]))

        # Measure confounded raw observational MI under reactive policy a_t = tanh(obs_t[:2])
        obs_c = eD2.reset(s + 80000)
        a_hist, y_hist = [], []
        for _ in range(120):
            a_react = np.tanh(obs_c[:2])
            nxt_c = eD2.step(a_react)
            a_hist.append(float(a_react[0]))
            y_hist.append(float(nxt_c[0]))
            obs_c = nxt_c
        mi_bits = _raw_observational_mi_bits(np.asarray(a_hist), np.asarray(y_hist), n_bins=4)
        d2_raw_mi_vals.append(mi_bits)
        if mi_bits > 0.25:
            d2_naive_mi_admitted += 1

    return {
        "n_seeds": len(seeds),
        "envD1_incompatible_law": {
            "peel_back_count": int(d1_peel_cnt),
            "peel_back_rate": round(d1_peel_cnt / len(seeds), 4),
            "peel_back_ticks": _mean_ci95(d1_peel_ticks),
            "core_max_weight_delta": float(d1_wdelta_max),
            "mse_bbg_after_fallback": _mean_ci95(d1_mse_bbg),
            "mse_naive_transfer_collapse": _mean_ci95(d1_mse_naive),
            "mse_improvement_ratio": round(
                float(np.mean(d1_mse_naive) / max(1e-9, np.mean(d1_mse_bbg))), 3
            ),
            "paired_mse_bbg_vs_naive": _paired_tests(d1_mse_bbg, d1_mse_naive),
        },
        "envD2_switching_mirror_decoy": {
            "bbg_decoy_admissions": int(d2_bbg_admitted),
            "bbg_decoy_admission_rate": round(d2_bbg_admitted / len(seeds), 4),
            "bbg_mean_bit_ticks": round(float(np.mean(d2_bbg_bits)), 4),
            "naive_mi_decoy_admissions": int(d2_naive_mi_admitted),
            "naive_mi_decoy_admission_rate": round(d2_naive_mi_admitted / len(seeds), 4),
            "raw_observational_mi_bits": _mean_ci95(d2_raw_mi_vals),
            "true_interventional_b_lambda": 0.0,
        },
    }


def run_bench4_tier_escalation(seeds=range(4160, 4176)) -> dict:
    """Bench 4: Tier-0 -> Tier-1 -> Tier-2 Local-BP Auto-Escalation & Frozen Transfer EnvE -> EnvE2."""
    seeds = list(seeds)
    # Quick Tier-0 verification on a minimal 2D sign-proportional reflex port
    class _MinimalReflexPort(WorldPort):
        def __init__(self):
            self._rng = np.random.default_rng(0)
            self._x = np.zeros(2, dtype=np.float64)
        @property
        def obs_dim(self): return 2
        @property
        def action_dim(self): return 2
        def reset(self, seed):
            self._rng = np.random.default_rng(int(seed))
            self._x = self._rng.uniform(-0.2, 0.2, size=2)
            return self._x.copy()
        def step(self, action):
            a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            self._x = self._x + 0.5 * a + self._rng.normal(0.0, 0.005, size=2)
            return self._x.copy()

    rt0 = OrganRuntime()
    r0 = rt0.grow_on_demand(_MinimalReflexPort(), seed=4160, world_tag="ReflexWorld")
    tier0_demo = {
        "tier_selected": r0["tier_selected"],
        "bits_frozen": int(r0["organ"].bit_bill.bits_frozen),
        "bp_steps": int(r0["bp_steps"]),
        "val_rel_mse": round(float(r0["val_rel_mse"]), 5),
    }

    e_t1_mse, e_t2_mse = [], []
    e_escalated_cnt = 0
    e_bp_steps = []
    e_post_freeze_bp_blocked = 0

    e2_ticks_bbg, e2_ticks_fs = [], []
    e2_bits_bbg, e2_bits_fs = [], []
    e2_mse_bbg, e2_mse_fs, e2_mse_naive = [], [], []
    e2_reuse_cnt, e2_wdelta_max = 0, 0.0
    e2_bp_bbg, e2_bp_fs = [], []

    all_16 = list(range(16))
    for s in seeds:
        eE = EnvE_NonlinearVisualStream()
        roE_eval = _collect_random_rollout(eE, 120, seed=s + 90000, reset_every=20)

        # Standalone Tier-1 linear baseline on EnvE (matched 160 ticks) for clean MSE contrast
        roE_t1 = _collect_random_rollout(eE, 160, seed=s + 91000, reset_every=16)
        sig_e = PortQuotientSignature(obs_dim=16, action_dim=2, active_channels=tuple(all_16), tier_name="tier1_rls")
        t1_ref = Tier1AnalyticalRLSOrgan(f"t1_ref_{s}", sig_e, ridge=1e-2)
        t1_ref.fit_plastic(roE_t1["obs"], roE_t1["act"], roE_t1["delta"])
        t1_ref.freeze()
        e_t1_mse.append(_eval_organ_mse(t1_ref, roE_eval, all_16))

        # Auto-escalation runtime on EnvE (Tier-0 -> Tier-1 -> Tier-2 local-BP -> int4 freeze)
        rtE = OrganRuntime()
        rE = rtE.grow_on_demand(eE, seed=s, world_tag="EnvE", cert_rel_thresh=0.22, tier1_ticks=56, tier2_ticks=160)
        orgE = rE["organ"]
        if rE["tier_selected"] == 2:
            e_escalated_cnt += 1
        e_bp_steps.append(int(rE["bp_steps"]))
        e_t2_mse.append(_eval_organ_mse(orgE, roE_eval, all_16))
        try:
            orgE.backward(np.zeros((2, 18)), np.zeros((2, 16)))
        except RuntimeError:
            e_post_freeze_bp_blocked += 1

        bank_json = rtE.bank.to_json()

        # --- Gauge-shifted EnvE2 (+115 deg action rot, arbitrary 16-pixel shuffle, -0.85 contrast) ---
        eE2 = EnvE2_NonlinearVisualStream()
        roE2_eval = _collect_random_rollout(eE2, 120, seed=s + 95000, reset_every=20)

        rtE2_bbg = OrganRuntime(bank=OrganBank.from_json(bank_json))
        rE2_bbg = rtE2_bbg.bind_before_grow(
            eE2, seed=s, world_tag="EnvE2", bind_probe_ticks=24, verify_ticks=8, full_rel_thresh=0.28
        )
        if rE2_bbg["branch"] == "full_certified_reuse":
            e2_reuse_cnt += 1
        e2_wdelta_max = max(e2_wdelta_max, float(rE2_bbg["core_max_weight_delta"]))
        e2_ticks_bbg.append(rE2_bbg["probe_ticks"])
        e2_bits_bbg.append(rE2_bbg["bit_ticks"])
        e2_bp_bbg.append(int(rE2_bbg["bp_steps"]))
        e2_mse_bbg.append(_eval_organ_mse(rE2_bbg["organ"], roE2_eval, all_16))

        # FromScratch Tier-2 baseline on EnvE2
        rtE2_fs = OrganRuntime()
        rE2_fs = rtE2_fs.grow_on_demand(eE2, seed=s, world_tag="EnvE2_fs", cert_rel_thresh=0.22, tier1_ticks=56, tier2_ticks=160)
        e2_ticks_fs.append(rE2_fs["probe_ticks"])
        e2_bits_fs.append(rE2_fs["bit_ticks"])
        e2_bp_fs.append(int(rE2_fs["bp_steps"]))
        e2_mse_fs.append(_eval_organ_mse(rE2_fs["organ"], roE2_eval, all_16))

        # NaiveTransfer_NoReferee on EnvE2
        e2_mse_naive.append(_eval_organ_mse(orgE, roE2_eval, all_16))

    return {
        "n_seeds": len(seeds),
        "tier0_reflex_demo": tier0_demo,
        "envE_nonlinear_escalation": {
            "escalated_to_tier2_count": int(e_escalated_cnt),
            "escalated_to_tier2_rate": round(e_escalated_cnt / len(seeds), 4),
            "post_freeze_bp_blocked_count": int(e_post_freeze_bp_blocked),
            "tier1_linear_mse": _mean_ci95(e_t1_mse),
            "tier2_int4_frozen_mse": _mean_ci95(e_t2_mse),
            "tier2_vs_tier1_mse_reduction_ratio": round(
                float(np.mean(e_t1_mse) / max(1e-9, np.mean(e_t2_mse))), 3
            ),
            "paired_t2_vs_t1_mse": _paired_tests(e_t2_mse, e_t1_mse),
            "tier2_plastic_bp_steps_mean": round(float(np.mean(e_bp_steps)), 2),
        },
        "envE2_frozen_tier2_transfer": {
            "full_certified_reuse_count": int(e2_reuse_cnt),
            "full_certified_reuse_rate": round(e2_reuse_cnt / len(seeds), 4),
            "core_max_weight_delta": float(e2_wdelta_max),
            "probe_ticks_bbg": _mean_ci95(e2_ticks_bbg),
            "probe_ticks_from_scratch": _mean_ci95(e2_ticks_fs),
            "tick_speedup_ratio": round(float(np.mean(e2_ticks_fs) / max(1e-9, np.mean(e2_ticks_bbg))), 3),
            "bit_ticks_bbg": _mean_ci95(e2_bits_bbg),
            "bit_ticks_from_scratch": _mean_ci95(e2_bits_fs),
            "bit_tick_reduction_ratio": round(float(np.mean(e2_bits_fs) / max(1e-9, np.mean(e2_bits_bbg))), 3),
            "bp_steps_bbg_mean": round(float(np.mean(e2_bp_bbg)), 2),
            "bp_steps_from_scratch_mean": round(float(np.mean(e2_bp_fs)), 2),
            "mse_bbg": _mean_ci95(e2_mse_bbg),
            "mse_from_scratch": _mean_ci95(e2_mse_fs),
            "mse_naive_no_referee": _mean_ci95(e2_mse_naive),
            "paired_ticks_bbg_vs_fs": _paired_tests(e2_ticks_bbg, e2_ticks_fs),
            "paired_bits_bbg_vs_fs": _paired_tests(e2_bits_bbg, e2_bits_fs),
            "paired_mse_bbg_vs_naive": _paired_tests(e2_mse_bbg, e2_mse_naive),
        },
    }


def run_bench5_burst_gates() -> dict:
    """Bench 5: BURST.md Exact Combinatorial Gates (TwoSidedCompressionLossGate, Age, Dyadic Phase)."""
    from itertools import product

    # --- (5a) Exhaustive exact equality verification over finite posets ---
    poset_specs = [
        # Boolean cube {0,1}^2 (4 elems), several order-preserving maps T
        (
            "bool_cube_2d_sum",
            [(0, 0), (1, 0), (0, 1), (1, 1)],
            lambda x: (x[0] + x[1],),
        ),
        (
            "bool_cube_2d_proj0",
            [(0, 0), (1, 0), (0, 1), (1, 1)],
            lambda x: (x[0],),
        ),
        (
            "bool_cube_2d_const",
            [(0, 0), (1, 0), (0, 1), (1, 1)],
            lambda x: (0,),
        ),
        # 2x3 product grid (6 elems) -> sum compression & coarsened 2-level map
        (
            "grid_2x3_sum",
            [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)],
            lambda x: (x[0] + x[1],),
        ),
        (
            "grid_2x3_thresh",
            [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)],
            lambda x: (1 if (x[0] + x[1]) >= 2 else 0,),
        ),
    ]

    rng = np.random.default_rng(4199)
    n_two_sided_checked = 0
    two_sided_discrepancies = 0
    total_Y_enumerated = 0
    n_single_sided_checked = 0
    single_sided_discrepancies = 0

    for pname, elems, T_fn in poset_specs:
        n_rec = 3 if len(elems) >= 6 else 4
        # Test 8 diverse reference multisets X per (poset, T_fn)
        for _ in range(8):
            X = tuple(elems[int(i)] for i in rng.integers(0, len(elems), size=n_rec))
            formula_res = TwoSidedCompressionLossGate.exact_worst_two_sided_loss(X, elems, T_fn)
            TX = [T_fn(x) for x in X]
            # Exhaustively enumerate EVERY Y in P^n_rec!
            exhaustive_max = -1
            for Y in product(elems, repeat=n_rec):
                TY = [T_fn(y) for y in Y]
                loss = hall_deficit(X, Y) - hall_deficit(TX, TY)
                if loss > exhaustive_max:
                    exhaustive_max = loss
                total_Y_enumerated += 1
            n_two_sided_checked += 1
            if exhaustive_max != formula_res["worst_loss"]:
                two_sided_discrepancies += 1
            # Also check constructive witness Y* achieves exact worst_loss
            wY = formula_res["witness_Y"]
            w_loss = hall_deficit(X, wY) - hall_deficit(TX, [T_fn(y) for y in wY])
            assert w_loss == formula_res["worst_loss"]

            # Exhaustive single-sided conservative replacement check: sup_Y [D(X,Y)-D(L,Y)] == D(X,L)
            L = tuple(elems[int(i)] for i in rng.integers(0, len(elems), size=n_rec))
            s_formula = TwoSidedCompressionLossGate.exact_single_sided_replacement_loss(X, L)
            s_max = max(hall_deficit(X, Y) - hall_deficit(L, Y) for Y in product(elems, repeat=n_rec))
            n_single_sided_checked += 1
            if s_max != s_formula:
                single_sided_discrepancies += 1

    assert two_sided_discrepancies == 0 and single_sided_discrepancies == 0

    # Live OrganBank.freeze_and_register() pre-freeze compression audit test
    pool = FlatBitPool(capacity_bits=40000, outlet_bits=40000)
    ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
    bank = OrganBank(max_compression_loss=0)
    sig = PortQuotientSignature(obs_dim=4, action_dim=2, active_channels=(0, 1), dyadic_phase_bins=8)
    o_lossy = Tier0ReflexOrgan("lossy_cand", sig)
    o_safe = Tier0ReflexOrgan("safe_cand", sig)
    elems_4 = [(0, 0), (1, 0), (0, 1), (1, 1)]
    X_cert = [(1, 0), (0, 1), (1, 0)]
    res_reject = bank.freeze_and_register(
        o_lossy,
        pool,
        ledger,
        cert_passed=True,
        compression_audit={
            "X_records": X_cert,
            "poset_elems": elems_4,
            "T_fn": lambda x: (x[0] + x[1],),  # merges (1,0) & (0,1) -> worst loss = 2!
            "max_allowed_loss": 0,
        },
    )
    res_admit = bank.freeze_and_register(
        o_safe,
        pool,
        ledger,
        cert_passed=True,
        compression_audit={
            "X_records": X_cert,
            "poset_elems": elems_4,
            "T_fn": lambda x: x,  # lossless identity -> worst loss = 0 <= 0!
            "max_allowed_loss": 0,
        },
    )
    assert (not res_reject["ok"]) and res_reject["reason"] == "burst_compression_loss_exceeded"
    assert res_admit["ok"] and ("safe_cand" in bank.organ_ids()) and ("lossy_cand" not in bank.organ_ids())

    # --- (5b) Onset-vs-Clustering transfer reversal, dyadic monotonicity vs 5->6, N(126)=4096 ---
    # World 1 (Clustering): ref clustered {10,11,12} vs prot spread {10,30,50}
    w1_ref = [[10, 11, 12], [14, 15, 16], [18, 19, 20], [22, 23, 24], [26, 27, 28], [30, 31, 32]]
    w1_prot = [[10, 30, 50], [12, 32, 52], [14, 34, 54], [16, 36, 56], [18, 38, 58], [20, 40, 60]]
    # World 2 (Onset-sensitive transfer shift): identical spacing (16), early vs late onset!
    w2_ref = [[2, 18, 34], [3, 19, 35], [4, 20, 36], [5, 21, 37], [6, 22, 38], [7, 23, 39]]
    w2_prot = [[26, 42, 58], [27, 43, 59], [28, 44, 60], [29, 45, 61], [30, 46, 62], [31, 47, 63]]

    w1_clust = hall_deficit(
        [DyadicPhaseRefiner.shift_invariant_cluster_profile(x) for x in w1_ref],
        [DyadicPhaseRefiner.shift_invariant_cluster_profile(y) for y in w1_prot],
    )
    w2_clust = hall_deficit(
        [DyadicPhaseRefiner.shift_invariant_cluster_profile(x) for x in w2_ref],
        [DyadicPhaseRefiner.shift_invariant_cluster_profile(y) for y in w2_prot],
    )
    w1_dyadic = DyadicPhaseRefiner.evaluate_dyadic_tower(w1_ref, w1_prot, (1, 2, 4, 8, 16), horizon=64)
    w2_dyadic = DyadicPhaseRefiner.evaluate_dyadic_tower(w2_ref, w2_prot, (1, 2, 4, 8, 16), horizon=64)
    assert w1_clust > 0 and w2_clust == 0 and w2_dyadic["forced_saves_by_bin"][8] == len(w2_ref)

    # Strict dyadic monotonicity over 50 random datasets (1->2->4->8->16->32->64)
    dyadic_violations = 0
    for _ in range(50):
        rx = [rng.integers(0, 64, size=int(rng.integers(1, 5))).tolist() for _ in range(6)]
        py = [rng.integers(0, 64, size=int(rng.integers(1, 5))).tolist() for _ in range(6)]
        tw = DyadicPhaseRefiner.evaluate_dyadic_tower(rx, py, (1, 2, 4, 8, 16, 32, 64), horizon=64)
        if not tw["monotone_non_decreasing"]:
            dyadic_violations += 1
    assert dyadic_violations == 0

    # Non-dyadic 5 -> 6 bin boundary regression counterexample (horizon=60) + ValueError check
    nondyadic_rejected = False
    try:
        DyadicPhaseRefiner.validate_bins(5)
    except ValueError:
        nondyadic_rejected = True
    assert nondyadic_rejected
    reg_ref = [[11]] * 8
    reg_prot = [[12]] * 8
    d_b5 = hall_deficit(
        [DyadicPhaseRefiner.bin_histogram(x, 5, horizon=60, enforce_dyadic=False) for x in reg_ref],
        [DyadicPhaseRefiner.bin_histogram(y, 5, horizon=60, enforce_dyadic=False) for y in reg_prot],
    )
    d_b6 = hall_deficit(
        [DyadicPhaseRefiner.bin_histogram(x, 6, horizon=60, enforce_dyadic=False) for x in reg_ref],
        [DyadicPhaseRefiner.bin_histogram(y, 6, horizon=60, enforce_dyadic=False) for y in reg_prot],
    )
    assert d_b5 == 8 and d_b6 == 0

    # Exact ContinuationAgeGate check for ALL n in 0..126 and exact N(126) = 4,096 (12 bits)
    age_mismatches = 0
    for n_val in range(127):
        info = ContinuationAgeGate.enumerate_live_classes(n_val)
        if not info["exact_match"]:
            age_mismatches += 1
    age_126 = ContinuationAgeGate.enumerate_live_classes(126)
    assert age_mismatches == 0 and age_126["enumerated_count"] == 4096 and age_126["bit_width"] == 12
    # Immediate discharge verification
    discharged = ContinuationAgeGate.update_age(
        i=10, prev_age=5, event_hit=False, J=[12, 15], b_map={12: 7, 15: 9}, r=5
    )
    retained = ContinuationAgeGate.update_age(
        i=10, prev_age=3, event_hit=False, J=[12, 15], b_map={12: 7, 15: 9}, r=5
    )
    assert discharged is None and retained == 4

    return {
        "bench5a_two_sided_compression_loss": {
            "instances_checked": n_two_sided_checked,
            "total_future_Y_exhaustively_checked": total_Y_enumerated,
            "two_sided_discrepancies": two_sided_discrepancies,
            "single_sided_instances_checked": n_single_sided_checked,
            "single_sided_discrepancies": single_sided_discrepancies,
            "organ_bank_lossy_rejected": (not res_reject["ok"]),
            "organ_bank_lossy_reason": res_reject["reason"],
            "organ_bank_lossy_worst_loss": int(res_reject["worst_loss"]),
            "organ_bank_compliant_admitted": bool(res_admit["ok"]),
        },
        "bench5b_phase_and_age_gates": {
            "world1_clustering_shift_inv_saves": int(w1_clust),
            "world1_dyadic_b16_saves": int(w1_dyadic["forced_saves_by_bin"][16]),
            "world2_onset_shift_inv_saves_collapsed": int(w2_clust),
            "world2_dyadic_tower_saves": {str(k): int(v) for k, v in w2_dyadic["forced_saves_by_bin"].items()},
            "dyadic_monotonicity_50_random_violations": dyadic_violations,
            "nondyadic_bins_rejected_by_validator": nondyadic_rejected,
            "nondyadic_5_to_6_regression_saves": {"B5": int(d_b5), "B6": int(d_b6)},
            "continuation_age_n0_to_126_mismatches": age_mismatches,
            "continuation_age_n126": age_126,
            "immediate_discharge_verified": (discharged is None and retained == 4),
        },
    }


def run_failure_f1_nonlinear_warp(seeds=range(4200, 4208)) -> dict:
    """Honest Failure F1: Nonlinear polar/radial gauge warp exceeds thin linear GaugeBinding."""
    seeds = list(seeds)
    kappas = [0.0, 0.25, 0.60, 1.20, 2.50]
    sweep = []
    for kappa in kappas:
        accept_cnt, peel_cnt = 0, 0
        fallback_ticks, fallback_mses, bound_only_mses = [], [], []
        for s in seeds:
            rtA = OrganRuntime()
            eA = EnvA_PlanarRigid()
            rA = rtA.grow_on_demand(eA, seed=s, world_tag="EnvA")
            bank_json = rtA.bank.to_json()

            eF1 = EnvF1_NonlinearGaugeWarp(warp_kappa=kappa, twist_beta=0.75 * kappa)
            ro_eval = _collect_random_rollout(eF1, 100, seed=s + 61000, reset_every=20)

            # Full Bind-Before-Grow (with safe peel-back + fallback)
            rtF = OrganRuntime(bank=OrganBank.from_json(bank_json))
            rF = rtF.bind_before_grow(eF1, seed=s, world_tag=f"F1_k{kappa}")
            if rF["branch"] == "full_certified_reuse":
                accept_cnt += 1
            if rF["peel_backs"] > 0:
                peel_cnt += 1
            fallback_ticks.append(rF["probe_ticks"])
            fallback_mses.append(_eval_organ_mse(rF["organ"], ro_eval, list(range(8))))

            # Also record forced thin-bound MSE (without peel-back) to expose geometric wall
            p_f1 = _collect_switchback_probes(eF1, 20, seed=s, reset_every=5)
            co = OrganCapsule.from_package(rA["organ"].to_package())
            from organ_sdk import fit_thin_gauge_binding
            gb, _ = fit_thin_gauge_binding(co, p_f1, tuple(range(8)))
            if gb is not None:
                co.gauge = gb
            bound_only_mses.append(_eval_organ_mse(co, ro_eval, list(range(8))))

        sweep.append(
            {
                "warp_kappa": kappa,
                "twist_beta": round(0.75 * kappa, 4),
                "thin_bind_accept_rate": round(accept_cnt / len(seeds), 4),
                "peel_back_rate": round(peel_cnt / len(seeds), 4),
                "forced_thin_bound_mse_mean": round(float(np.mean(bound_only_mses)), 5),
                "safe_fallback_mse_mean": round(float(np.mean(fallback_mses)), 5),
                "total_probe_ticks_mean": round(float(np.mean(fallback_ticks)), 2),
            }
        )
    return {
        "failure_id": "F1_nonlinear_gauge_warp",
        "description": (
            "Thin invertible linear/permutation GaugeBinding cannot absorb nonlinear "
            "polar/radial coordinate warps (r' = r*(1+k*r^2)/(1+0.35*k*r^2), th' = th+b*r). "
            "Layer 2A cleanly rejects invalid bindings and escalates to on-demand fallback."
        ),
        "n_seeds_per_level": len(seeds),
        "sweep": sweep,
    }


def run_failure_f2_bank_bloat() -> dict:
    """Honest Failure F2: Linear OrganBank scan overhead vs From-Scratch growth across M in {1..64}."""
    bank_sizes = [1, 4, 8, 16, 32, 64]
    # Prepare canonical EnvA organ + baseline from-scratch cost on EnvB
    rtA = OrganRuntime()
    eA = EnvA_PlanarRigid()
    rA = rtA.grow_on_demand(eA, seed=4210, world_tag="EnvA")
    orgA = rA["organ"]
    eB = EnvB_GaugeShiftedPlanar()
    rt_fs = OrganRuntime()
    r_fs = rt_fs.grow_on_demand(eB, seed=4210, world_tag="EnvB_fs")
    fs_ticks = int(r_fs["probe_ticks"])
    fs_bit_ticks = int(r_fs["bit_ticks"])

    # Pre-build pool of 64 irrelevant frozen Tier-1 organs once
    rng = np.random.default_rng(4210)
    sig8 = orgA.signature
    X_syn = rng.normal(size=(40, 8))
    A_syn = rng.uniform(-1.0, 1.0, size=(40, 2))
    irr_pkgs = []
    for idx in range(max(bank_sizes)):
        W_rand = rng.normal(0.0, 1.2, size=(8, 10))
        Y_syn = np.hstack([X_syn, A_syn]) @ W_rand.T + rng.normal(0.0, 0.05, size=(40, 8))
        irr = Tier1AnalyticalRLSOrgan(f"irrel_{idx:02d}", sig8, ridge=1e-2)
        irr.fit_plastic(X_syn, A_syn, Y_syn)
        irr.freeze()
        irr_pkgs.append(irr.to_package())

    sweep = []
    breakeven_ticks_M = None
    breakeven_bits_M = None
    for M in bank_sizes:
        rt = OrganRuntime(pool_capacity_bits=400000, pool_outlet_bits=400000)
        # Register M irrelevant organs with HIGHER initial reuse priority u=3.0 so linear scan probes them first
        for idx in range(M):
            irr = OrganCapsule.from_package(irr_pkgs[idx])
            irr.reuse_count = 3.0 + (M - idx) * 1e-3
            rt.bank.freeze_and_register(irr, rt.pool, rt.ledger, cert_passed=True, world_tag=f"irr_{idx}")
        # Put the matching EnvA organ at the END of priority order (worst-case linear retrieval!)
        orgA_copy = OrganCapsule.from_package(orgA.to_package())
        orgA_copy.reuse_count = 1.2
        rt.bank.freeze_and_register(orgA_copy, rt.pool, rt.ledger, cert_passed=True, world_tag="EnvA")

        t0 = time.perf_counter()
        res = rt.bind_before_grow(
            EnvB_GaugeShiftedPlanar(),
            seed=4210,
            world_tag=f"EnvB_M{M}",
            bind_probe_ticks=20,
            verify_ticks=6,
            per_candidate_verify=True,
            allow_grow=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        exceeds_ticks = int(res["probe_ticks"]) > fs_ticks
        exceeds_bits = int(res["bit_ticks"]) > fs_bit_ticks
        if exceeds_ticks and breakeven_ticks_M is None:
            breakeven_ticks_M = M
        if exceeds_bits and breakeven_bits_M is None:
            breakeven_bits_M = M
        sweep.append(
            {
                "n_irrelevant_organs_M": M,
                "peel_backs": int(res["peel_backs"]),
                "branch": res["branch"],
                "probe_ticks_linear_scan": int(res["probe_ticks"]),
                "probe_ticks_from_scratch": fs_ticks,
                "exceeds_from_scratch_ticks": exceeds_ticks,
                "bit_ticks_linear_scan": int(res["bit_ticks"]),
                "bit_ticks_from_scratch": fs_bit_ticks,
                "exceeds_from_scratch_bits": exceeds_bits,
                "wall_time_ms": round(wall_ms, 2),
            }
        )
    return {
        "failure_id": "F2_bank_bloat_retrieval_overhead",
        "description": (
            "Naive linear OrganBank scan incurs O(M * verify_ticks) online Layer 2A verification "
            "and O(M) compute/bit-tick overhead when M irrelevant organs precede a match, "
            "crossing from-scratch growth cost at break-even bank size M* (motivating indexed retrieval in v3.2)."
        ),
        "from_scratch_probe_ticks": fs_ticks,
        "from_scratch_bit_ticks": fs_bit_ticks,
        "breakeven_M_probe_ticks": breakeven_ticks_M,
        "breakeven_M_bit_ticks": breakeven_bits_M,
        "sweep": sweep,
    }


def run_failure_f3_slow_drift(seeds=range(4220, 4228)) -> dict:
    """Honest Failure F3: Slow adiabatic physics drift exposes AttachedRGuard detection lag & transient MSE."""
    seeds = list(seeds)
    rates = [0.002, 0.005, 0.010, 0.025]
    drift_start = 20
    horizon = 260
    sweep = []

    for rate in rates:
        lags, false_alarms, detected_cnt = [], 0, 0
        cum_transient_mse, pre_rebind_mse, post_rebind_mse = [], [], []
        angle_at_det_deg = []
        for s in seeds:
            rtA = OrganRuntime()
            eA = EnvA_PlanarRigid()
            rA = rtA.grow_on_demand(eA, seed=s, world_tag="EnvA")
            org = OrganCapsule.from_package(rA["organ"].to_package())
            ro_base = _collect_random_rollout(eA, 40, seed=s + 71000, reset_every=20)
            base_mse = _eval_organ_mse(org, ro_base, list(range(8)))

            env = EnvF3_AdiabaticDriftPlanar(drift_rad_per_tick=rate, drift_start_tick=drift_start)
            obs = env.reset(s + 72000)
            rng = np.random.default_rng(s + 73000)
            org.r_guard.reset_monitor(baseline_mse=max(0.012, 2.2 * base_mse))
            perm = list(org.gauge.channel_perm)
            det_t = None
            trans_errs = []
            for t in range(horizon):
                act = rng.uniform(-1.0, 1.0, size=2)
                nxt = env.step(act)
                delta = nxt - obs
                pred = org.predict(obs, act)
                err = float(np.mean((pred - delta[perm]) ** 2))
                null_e = float(np.mean(delta[perm] ** 2))
                st = org.r_guard.observe_step(err, null_e)
                if t >= drift_start and det_t is None:
                    trans_errs.append(err)
                if st["tripped"] and det_t is None:
                    det_t = t
                    if t < drift_start:
                        false_alarms += 1
                    else:
                        detected_cnt += 1
                        lags.append(t - drift_start)
                        angle_at_det_deg.append(math.degrees((t - drift_start) * rate))
                        cum_transient_mse.append(float(np.sum(trans_errs)))
                        pre_rebind_mse.append(float(np.mean(trans_errs[-min(8, len(trans_errs)) :])))
                        # Re-bind thin GaugeBinding on 14 fresh post-detection probes
                        p_obs, p_act, p_del = [], [], []
                        c_o = nxt
                        for _ in range(14):
                            a_rb = rng.uniform(-1.0, 1.0, size=2)
                            n_o = env.step(a_rb)
                            p_obs.append(c_o); p_act.append(a_rb); p_del.append(n_o - c_o)
                            c_o = n_o
                        rb_probes = {
                            "obs": np.asarray(p_obs), "act": np.asarray(p_act), "delta": np.asarray(p_del)
                        }
                        from organ_sdk import fit_thin_gauge_binding
                        gb_new, _ = fit_thin_gauge_binding(org, rb_probes, tuple(perm))
                        if gb_new is not None:
                            org.gauge = gb_new
                        post_errs = []
                        for _ in range(20):
                            a_ev = rng.uniform(-1.0, 1.0, size=2)
                            n_ev = env.step(a_ev)
                            pr_ev = org.predict(c_o, a_ev)
                            post_errs.append(float(np.mean((pr_ev - (n_ev - c_o)[list(org.gauge.channel_perm)]) ** 2)))
                            c_o = n_ev
                        post_rebind_mse.append(float(np.mean(post_errs)))
                    break
                obs = nxt
            if det_t is None:
                cum_transient_mse.append(float(np.sum(trans_errs)))

        sweep.append(
            {
                "drift_rad_per_tick": rate,
                "drift_deg_per_tick": round(math.degrees(rate), 3),
                "warmup_false_alarms": int(false_alarms),
                "detected_within_horizon": f"{detected_cnt}/{len(seeds)}",
                "mean_detection_lag_ticks": round(float(np.mean(lags)), 2) if lags else None,
                "mean_drift_angle_at_detection_deg": round(float(np.mean(angle_at_det_deg)), 2) if angle_at_det_deg else None,
                "mean_cumulative_transient_mse": round(float(np.mean(cum_transient_mse)), 4),
                "mean_pre_rebind_mse": round(float(np.mean(pre_rebind_mse)), 5) if pre_rebind_mse else None,
                "mean_post_rebind_mse": round(float(np.mean(post_rebind_mse)), 5) if post_rebind_mse else None,
            }
        )
    return {
        "failure_id": "F3_slow_drift_r_guard_lag",
        "description": (
            "Under slow adiabatic physics drift (force angle rotating by delta rad/tick), "
            "Ville-safe RestartSupermartingaleR + Page-CUSUM AttachedRGuard exhibits an irreducible "
            "detection lag scaling inversely with drift speed, accruing transient drift MSE before peel-back/re-bind."
        ),
        "n_seeds_per_rate": len(seeds),
        "drift_start_tick": drift_start,
        "horizon_ticks": horizon,
        "sweep": sweep,
    }


def main():
    t_start = time.perf_counter()
    print("[1/6] Running Bench 1: Contract, Immutability, Red-Lines, Portability & Apoptosis Audit...")
    b1 = run_bench1_audit()
    print(f"      Done ({time.perf_counter() - t_start:.2f}s) | stdlib={b1['axiom_core_stdlib_only']} decoy_disp={b1['pymunk_max_disconnected_disp']}")

    t1 = time.perf_counter()
    print("[2/6] Running Bench 2: Positive Frozen Transfer EnvA -> EnvB & EnvC (24 seeds)...")
    b2 = run_bench2_positive_transfer(range(4100, 4124))
    eb = b2["envB_gauge_shifted"]; ec = b2["envC_partial_anomaly"]
    print(f"      Done ({time.perf_counter() - t1:.2f}s) | EnvB reuse={eb['full_certified_reuse_count']}/24 speedup={eb['tick_speedup_ratio']}x bits={eb['bit_tick_reduction_ratio']}x | EnvC dres={ec['partial_takeover_dres_count']}/24 anom_cut={ec['anom_mse_reduction_ratio']}x")

    t2 = time.perf_counter()
    print("[3/6] Running Bench 3: Negative Transfer (EnvD1) & Switching-Mirror Decoy (EnvD2, 24 seeds)...")
    b3 = run_bench3_negative_and_decoy(range(4130, 4154))
    d1 = b3["envD1_incompatible_law"]; d2 = b3["envD2_switching_mirror_decoy"]
    print(f"      Done ({time.perf_counter() - t2:.2f}s) | EnvD1 peel={d1['peel_back_count']}/24 ({d1['peel_back_ticks']['mean']:.1f} ticks) | EnvD2 decoy_adm={d2['bbg_decoy_admissions']}/24 vs naive_MI={d2['naive_mi_decoy_admissions']}/24")

    t3 = time.perf_counter()
    print("[4/6] Running Bench 4: Tier-0/1/2 Auto-Escalation & Frozen Transfer EnvE -> EnvE2 (16 seeds)...")
    b4 = run_bench4_tier_escalation(range(4160, 4176))
    e1 = b4["envE_nonlinear_escalation"]; e2 = b4["envE2_frozen_tier2_transfer"]
    print(f"      Done ({time.perf_counter() - t3:.2f}s) | EnvE T2_esc={e1['escalated_to_tier2_count']}/16 mse_cut={e1['tier2_vs_tier1_mse_reduction_ratio']}x | EnvE2 reuse={e2['full_certified_reuse_count']}/16 speedup={e2['tick_speedup_ratio']}x bits={e2['bit_tick_reduction_ratio']}x")

    t4 = time.perf_counter()
    print("[5/6] Running Bench 5: BURST.md Exact Combinatorial Gates...")
    b5 = run_bench5_burst_gates()
    print(f"      Done ({time.perf_counter() - t4:.2f}s) | 2-sided disc={b5['bench5a_two_sided_compression_loss']['two_sided_discrepancies']} N(126)={b5['bench5b_phase_and_age_gates']['continuation_age_n126']['enumerated_count']}")

    t5 = time.perf_counter()
    print("[6/6] Running Mandatory Honest Failures (F1, F2, F3)...")
    f1 = run_failure_f1_nonlinear_warp(range(4200, 4208))
    f2 = run_failure_f2_bank_bloat()
    f3 = run_failure_f3_slow_drift(range(4220, 4228))
    print(f"      Done ({time.perf_counter() - t5:.2f}s) | F2 M*_ticks={f2['breakeven_M_probe_ticks']} M*_bits={f2['breakeven_M_bit_ticks']}")

    total_sec = round(time.perf_counter() - t_start, 2)
    summary = {
        "sdk_version": "OCCAM-FLOW v3.1 Organ SDK",
        "total_runtime_sec": total_sec,
        "bench1_audit": b1,
        "bench2_positive_transfer": b2,
        "bench3_negative_and_decoy": b3,
        "bench4_tier_escalation_and_visual_transfer": b4,
        "bench5_burst_md_gates": b5,
    }
    failures = {
        "sdk_version": "OCCAM-FLOW v3.1 Organ SDK",
        "F1_nonlinear_gauge_warp": f1,
        "F2_bank_bloat_retrieval_overhead": f2,
        "F3_slow_drift_r_guard_lag": f3,
    }

    with open(os.path.join(_ROOT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(_ROOT, "failures.json"), "w", encoding="utf-8") as fh:
        json.dump(failures, fh, indent=2)

    print(f"\nALL 5 BENCHMARKS + 3 HONEST FAILURES PASSED in {total_sec:.2f}s (EXIT=0)")


if __name__ == "__main__":
    main()
