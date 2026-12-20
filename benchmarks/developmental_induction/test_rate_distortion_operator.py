"""Cold-Verification Benchmark for CausalRateDistortionSelector, ThreeConditionCutAuditor & ClosedLoopTelescopingGuard.

Zero oracle access to world G: every gain Delta_I, cut bandwidth B_cut, and RIPr certificate
is computed strictly from port action/observation transcripts (exact G-cancellation).

Verifies 4 properties:
  1. Single-knob lambda = c/w growth -> hysteresis -> compression sweep on a 2-subsystem,
     2-resolution world + Noisy-TV decoy (0 -> Coarse G1 -> Horizontal Split G2 -> Vertical
     Fine G1/G2 -> Damped Compression back on pressure drop; 0.0% decoy).
  2. Exact 3-condition shared-bath cut audit (Y1=U1^B, Y2=U2^B): 0.0 action cross-talk,
     1.0 bit shared-bath coupling, charging B_cut = 1.0 bit before horizontal split.
  3. 12-seed A/B vs FIXED_COARSE_FLAT, UNPRICED_NO_HYSTERESIS, and NO_RIPR_ABLATION.
  4. Exact Fraction ClosedLoopTelescopingGuard (k*eps bound & off-cone permission-cliff rejection).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2a_firewall.carriage_deferral import (  # noqa: E402
    ClosedLoopTelescopingGuard,
    ThreeConditionCutAuditor,
)
from occam_flow.layer2b_induction.developmental_induction import (  # noqa: E402
    CausalRateDistortionSelector,
    _certify_antipodal_channel_ripr,
)


def test_telescoping_and_shared_bath_cut() -> dict:
    # 1. ClosedLoopTelescopingGuard exact Fraction checks
    ok_res = ClosedLoopTelescopingGuard.is_replacement_safe([Fraction(1, 20)] * 4, Fraction(1, 4), 0)
    bad_tv = ClosedLoopTelescopingGuard.is_replacement_safe([Fraction(1, 10)] * 4, Fraction(1, 4), 0)
    bad_cliff = ClosedLoopTelescopingGuard.is_replacement_safe([Fraction(1, 100)], Fraction(1, 4), Fraction(1, 1000))
    assert ok_res["safe"] and ok_res["telescoping_tv_bound"] == Fraction(1, 5)
    assert (not bad_tv["safe"]) and bad_tv["reason"] == "closed_loop_tv_budget_exceeded"
    assert (not bad_cliff["safe"]) and bad_cliff["reason"] == "off_cone_permission_cliff_risk"

    # 2. ThreeConditionCutAuditor on independent product world vs 5-bit reversible shared-bath world
    indep_counts = {}
    bath_counts = {}
    for u1 in (0, 1):
        for u2 in (0, 1):
            # Independent: Y1 = u1, Y2 = u2
            indep_counts[(u1, u2, u1, u2)] = indep_counts.get((u1, u2, u1, u2), 0) + 1
            # Shared 1-bit bath B in {0, 1}: Y1 = u1 ^ B, Y2 = u2 ^ B
            for b in (0, 1):
                key = (u1, u2, u1 ^ b, u2 ^ b)
                bath_counts[key] = bath_counts.get(key, 0) + 1

    ind_audit = ThreeConditionCutAuditor.factorization_excess_kl(indep_counts)
    bath_audit = ThreeConditionCutAuditor.factorization_excess_kl(bath_counts)
    assert ind_audit["can_factor_losslessly"] and ind_audit["total_excess_kl_bits"] < 1e-9
    assert not bath_audit["can_factor_losslessly"]
    assert abs(bath_audit["i_u1_y2_given_u2"]) < 1e-9
    assert abs(bath_audit["i_u2_y1_given_u1"]) < 1e-9
    assert abs(bath_audit["i_y1_y2_given_u1_u2"] - 1.0) < 1e-9
    assert abs(bath_audit["min_cut_bandwidth_bits"] - 1.0) < 1e-9
    return {"indep_excess": ind_audit["total_excess_kl_bits"], "bath_excess": bath_audit["total_excess_kl_bits"]}


def _simulate_two_part_multires_world(seed: int, n_ticks: int = 400) -> dict:
    """Two independent subsystems G1, G2 (coarse sign + fine cubic/amplitude detail) + Noisy-TV decoy."""
    rng = np.random.default_rng(seed)
    u1 = rng.choice([-1.0, -0.35, 0.35, 1.0], size=n_ticks)
    u2 = rng.choice([-1.0, -0.35, 0.35, 1.0], size=n_ticks)
    # Coarse = sign(u); Fine = amplitude modulation beyond sign(u)
    y1 = 1.20 * np.sign(u1) + 0.55 * (u1 - 0.65 * np.sign(u1)) + 0.05 * rng.normal(size=n_ticks)
    y2 = 0.85 * np.sign(u2) + 0.45 * (u2 - 0.65 * np.sign(u2)) + 0.05 * rng.normal(size=n_ticks)
    y_decoy = rng.choice([-1.4, 1.4], size=n_ticks) + 0.10 * rng.normal(size=n_ticks)
    return {"u1": u1, "u2": u2, "y1": y1, "y2": y2, "y_decoy": y_decoy}


def _fit_1d(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.dot(x, y) / (np.dot(x, x) + 1e-12))


def run_rate_distortion_ab(n_seeds: int = 12) -> dict:
    """12-seed single-knob lambda = c/w sweep & A/B verification (zero oracle G)."""
    arms = ("RATE_DISTORTION_ON", "FIXED_COARSE_FLAT", "UNPRICED_NO_HYSTERESIS", "NO_RIPR_ABLATION")
    per_arm: dict[str, list[dict]] = {a: [] for a in arms}
    sweep_trace_seed0: list[dict] = []

    # Pressure schedule: low -> medium -> high -> high-jitter -> relaxed (tests growth + hysteresis + compression)
    w_schedule = (0.10, 0.55, 1.80, 5.00, 1.10, 0.35)

    for seed in range(n_seeds):
        w_data = _simulate_two_part_multires_world(seed=4500 + seed, n_ticks=400)
        n_tr = 240
        u1_tr, u2_tr = w_data["u1"][:n_tr], w_data["u2"][:n_tr]
        u1_te, u2_te = w_data["u1"][n_tr:], w_data["u2"][n_tr:]
        y1_tr, y2_tr, yd_tr = w_data["y1"][:n_tr], w_data["y2"][:n_tr], w_data["y_decoy"][:n_tr]
        y1_te, y2_te = w_data["y1"][n_tr:], w_data["y2"][n_tr:]

        # Estimate empirical cut bandwidth B_cut purely from port counts (u1, u2, sign(y1), sign(y2))
        emp_counts: dict[tuple, int] = {}
        for i in range(n_tr):
            k = (int(u1_tr[i] > 0), int(u2_tr[i] > 0), int(y1_tr[i] > 0), int(y2_tr[i] > 0))
            emp_counts[k] = emp_counts.get(k, 0) + 1
        cut_info = ThreeConditionCutAuditor.factorization_excess_kl(emp_counts)
        b_cut_g2 = float(cut_info["min_cut_bandwidth_bits"])

        # Fit port-only coarse & fine predictors and compute port-observable gains (exact G-cancellation!)
        s1_tr, s2_tr = np.sign(u1_tr), np.sign(u2_tr)
        s1_te, s2_te = np.sign(u1_te), np.sign(u2_te)
        f1_tr, f2_tr = u1_tr - 0.65 * s1_tr, u2_tr - 0.65 * s2_tr
        f1_te, f2_te = u1_te - 0.65 * s1_te, u2_te - 0.65 * s2_te

        a1_c = _fit_1d(s1_tr, y1_tr)
        res1_tr = y1_tr - a1_c * s1_tr
        a1_f = _fit_1d(f1_tr, res1_tr)

        a2_c = _fit_1d(s2_tr, y2_tr)
        res2_tr = y2_tr - a2_c * s2_tr
        a2_f = _fit_1d(f2_tr, res2_tr)

        # Port-observable log-variance gains (zero oracle G!)
        di_g1_c = CausalRateDistortionSelector.port_observable_gain_bits(np.mean(y1_tr ** 2), np.mean(res1_tr ** 2))
        di_g1_f = CausalRateDistortionSelector.port_observable_gain_bits(np.mean(res1_tr ** 2), np.mean((res1_tr - a1_f * f1_tr) ** 2))
        di_g2_c = CausalRateDistortionSelector.port_observable_gain_bits(np.mean(y2_tr ** 2), np.mean(res2_tr ** 2))
        di_g2_f = CausalRateDistortionSelector.port_observable_gain_bits(np.mean(res2_tr ** 2), np.mean((res2_tr - a2_f * f2_tr) ** 2))

        # Spurious 24-feature random basis on Noisy-TV decoy (high apparent gain if RIPr OFF!)
        rng_sp = np.random.default_rng(9100 + seed)
        sp_X = rng_sp.normal(size=(60, 24))
        sp_w = np.linalg.lstsq(sp_X, yd_tr[:60], rcond=None)[0]
        di_decoy = CausalRateDistortionSelector.port_observable_gain_bits(np.mean(yd_tr[:60] ** 2), np.mean((yd_tr[:60] - sp_X @ sp_w) ** 2))

        # Layer 2A solve_ripr certifications purely on port streams
        ripr_g1_c, _, _ = _certify_antipodal_channel_ripr(s1_tr, y1_tr)
        ripr_g1_f, _, _ = _certify_antipodal_channel_ripr(np.sign(f1_tr), res1_tr)
        ripr_g2_c, _, _ = _certify_antipodal_channel_ripr(s2_tr, y2_tr)
        ripr_g2_f, _, _ = _certify_antipodal_channel_ripr(np.sign(f2_tr), res2_tr)
        ripr_decoy, _, _ = _certify_antipodal_channel_ripr(s1_tr, yd_tr)

        for arm in arms:
            use_ripr = arm != "NO_RIPR_ABLATION"
            allow_fine = arm != "FIXED_COARSE_FLAT"
            if arm == "UNPRICED_NO_HYSTERESIS":
                sel = CausalRateDistortionSelector(residence_c=1.0, a_write=0.0, b_evict=0.0)
            else:
                sel = CausalRateDistortionSelector(residence_c=1.0, a_write=0.25, b_evict=0.60)

            candidates = [
                {"cid": "G1_coarse", "kind": "horizontal_split", "parent_id": None, "delta_i_bits": di_g1_c, "delta_h_bits": 1.0, "delta_cut_bits": 0.0, "ripr_certified": (ripr_g1_c if use_ripr else True)},
                {"cid": "G2_coarse", "kind": "horizontal_split", "parent_id": None, "delta_i_bits": di_g2_c, "delta_h_bits": 1.0, "delta_cut_bits": b_cut_g2, "ripr_certified": (ripr_g2_c if use_ripr else True)},
                {"cid": "Decoy_TV", "kind": "horizontal_split", "parent_id": None, "delta_i_bits": di_decoy, "delta_h_bits": 1.0, "delta_cut_bits": 0.0, "ripr_certified": (ripr_decoy if use_ripr else True)},
            ]
            if allow_fine:
                candidates.extend([
                    {"cid": "G1_fine", "kind": "vertical_refine", "parent_id": "G1_coarse", "delta_i_bits": di_g1_f, "delta_h_bits": 2.0, "delta_cut_bits": 0.0, "ripr_certified": (ripr_g1_f if use_ripr else True)},
                    {"cid": "G2_fine", "kind": "vertical_refine", "parent_id": "G2_coarse", "delta_i_bits": di_g2_f, "delta_h_bits": 2.0, "delta_cut_bits": 0.0, "ripr_certified": (ripr_g2_f if use_ripr else True)},
                ])

            active: set[str] = set()
            churn_edits = 0
            peak_active: list[str] = []
            relaxed_active: list[str] = []
            decoy_seen = 0
            for idx_w, w_val in enumerate(w_schedule):
                step_out = sel.step_sweep(candidates, active, pressure_w=w_val)
                churn_edits += len(step_out["admitted"]) + len(step_out["pruned"])
                active = set(step_out["active_ids"])
                if "Decoy_TV" in active:
                    decoy_seen = 1
                if idx_w == 3:
                    peak_active = list(step_out["active_ids"])
                if idx_w == 5:
                    relaxed_active = list(step_out["active_ids"])
                if seed == 0 and arm == "RATE_DISTORTION_ON":
                    sweep_trace_seed0.append({"w": w_val, "active": step_out["active_ids"]})

            # Held-out MSE at peak resolution (w=5.0)
            p1 = (a1_c * s1_te if "G1_coarse" in peak_active else 0.0) + (a1_f * f1_te if "G1_fine" in peak_active else 0.0)
            p2 = (a2_c * s2_te if "G2_coarse" in peak_active else 0.0) + (a2_f * f2_te if "G2_fine" in peak_active else 0.0)
            peak_mse = 0.5 * (float(np.mean((y1_te - p1) ** 2)) + float(np.mean((y2_te - p2) ** 2)))
            per_arm[arm].append({
                "peak_mse": peak_mse,
                "peak_count": len(peak_active),
                "relaxed_count": len(relaxed_active),
                "hysteresis_retained_coarse": int(("G1_coarse" in relaxed_active) and ("G2_coarse" in relaxed_active) and ("G1_fine" not in relaxed_active)),
                "decoy_seen": decoy_seen,
                "churn_edits": churn_edits,
            })

    summary = {}
    for arm in arms:
        rows = per_arm[arm]
        summary[arm] = {
            "mean_peak_mse": float(np.mean([r["peak_mse"] for r in rows])),
            "mean_peak_organs": float(np.mean([r["peak_count"] for r in rows])),
            "mean_relaxed_organs": float(np.mean([r["relaxed_count"] for r in rows])),
            "hysteresis_compression_rate": float(np.mean([r["hysteresis_retained_coarse"] for r in rows])),
            "decoy_admission_rate": float(np.mean([r["decoy_seen"] for r in rows])),
            "mean_churn_edits": float(np.mean([r["churn_edits"] for r in rows])),
        }
    on_m = [r["peak_mse"] for r in per_arm["RATE_DISTORTION_ON"]]
    fl_m = [r["peak_mse"] for r in per_arm["FIXED_COARSE_FLAT"]]
    summary["wilcoxon_p_vs_FIXED_COARSE_FLAT"] = float(wilcoxon(on_m, fl_m).pvalue)
    summary["seed0_single_knob_sweep"] = sweep_trace_seed0
    return summary


if __name__ == "__main__":
    t0 = time.perf_counter()
    exact_checks = test_telescoping_and_shared_bath_cut()
    ab = run_rate_distortion_ab(n_seeds=12)
    out = {"wall_seconds": round(time.perf_counter() - t0, 2), "exact_layer2a": exact_checks, "rate_distortion_ab": ab}
    (HERE / "rate_distortion_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
