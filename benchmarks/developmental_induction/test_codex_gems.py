"""Cold-Verification Benchmark for the Top 6 Compiled Codex Gem Operators (`v3.9`).

Tests all 6 operators from `INTERVENTION.md`, `LAW_PERSISTENCE.md`, `SHARED_TRAJECTORY.md`,
`PROBE.md`, `JOINT_PROPOSALS.md`, and `SYNTHESIS.md` against both exact identities and
sharp doc counterexamples (< 5s):
  1. Pure-stdlib AST audit on `layer2a_firewall/codex_gems_firewall.py`
  2. `SinglePathSelfEditFirewall`: consistent 6-symbol additivity & 3-program edit cycle catch
  3. `LawPersistenceAndResidualFloorGuard`: 1-bit persistence martingale & `(0.2,0.36)` 20pp floor
  4. `SharedTrajectoryPartitionPricer`: unbiased pairwise estimator & Rao-Blackwell pooling saving
  5. `CutMemoryAndChannelMergeGate`: `3/2 - r` memory necessity & opposite-channel `1 -> 0`b collapse
  6. `AdaptiveHistoryRankAndFusionCertifier`: non-IID rank-1 certified, rank-0 on white noise, coupling E_n
  7. `ConvexHullPhantomSynthesizer`: 0 leakage on unsaturated hull vs unit-square saturation caught
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2a_firewall.codex_gems_firewall import (  # noqa: E402
    CutMemoryAndChannelMergeGate,
    LawPersistenceAndResidualFloorGuard,
    SharedTrajectoryPartitionPricer,
    SinglePathSelfEditFirewall,
)
from occam_flow.layer2b_induction.codex_gems_probers import (  # noqa: E402
    AdaptiveHistoryRankAndFusionCertifier,
    ConvexHullPhantomSynthesizer,
)


def audit_stdlib_only(py_path: Path) -> list[str]:
    allowed = {"__future__", "dataclasses", "fractions", "math", "typing"}
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    extra = sorted(mods - allowed)
    assert not extra, f"Non-stdlib imports in {py_path}: {extra}"
    return sorted(mods)


def run_suite() -> dict:
    # 1. Pure-stdlib AST audit
    cg_path = REPO_ROOT / "occam_flow" / "layer2a_firewall" / "codex_gems_firewall.py"
    if not cg_path.exists():
        cg_path = REPO_ROOT / "occam_v3" / "codex_gems_firewall.py"
    l2a_imports = audit_stdlib_only(cg_path)

    # 2. SinglePathSelfEditFirewall (INTERVENTION.md)
    sf = SinglePathSelfEditFirewall()
    brk = sf.local_offpolicy_bracket(q_prob=0.8, p_prob=0.2, m_sampler=0.5, outcome_y=1.0, clip_r=2.0)
    assert brk.lower <= brk.z_point <= brk.upper
    h_w = sf.hoeffding_halfwidth(clip_r=2.0, support_floor_r=0.5, n_samples=400, alpha=0.05)
    assert h_w > 0.0
    # Consistent 6-symbol additivity over 20 random draws
    rng = np.random.default_rng(8100)
    add_err_max = 0.0
    for _ in range(20):
        u_draw = float(rng.uniform(0.0, 1.0))
        _, pw = sf.consistent_lottery_code([0.1, 0.45, 0.9], u_draw=u_draw, range_r=2.0)
        add_err_max = max(add_err_max, abs(pw[(0, 1)] + pw[(1, 2)] - pw[(0, 2)]))
    assert add_err_max < 1e-12
    # 3-program edit cycle: each local step claims +1, founder drift = +1 per step => net lb = 0!
    cycle_lb = sf.founder_drift_lower_bound([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert abs(cycle_lb) < 1e-12

    # 3. LawPersistenceAndResidualFloorGuard (LAW_PERSISTENCE.md)
    lp = LawPersistenceAndResidualFloorGuard()
    step_old = lp.persistence_step(disagreed=True, b1=2, b2=2, theta_alt=0)
    assert step_old.p_old_null == Fraction(3, 8) and step_old.p_alt == Fraction(1, 2)
    assert (not step_old.abstain) and step_old.e_factor == Fraction(4, 3)
    step_abs = lp.persistence_step(disagreed=True, b1=2, b2=2, delta1=1, theta_alt=0)
    assert step_abs.abstain and step_abs.e_factor == 1
    f_high = lp.self_exposed_residual_floor(mean_abs_u=0.2, pair_product_c=0.36)
    f_zero = lp.self_exposed_residual_floor(mean_abs_u=0.2, pair_product_c=0.04)
    assert abs(f_high["excess_recoverable_error"] - 0.20) < 1e-9
    assert abs(f_zero["excess_recoverable_error"]) < 1e-9

    # 4. SharedTrajectoryPartitionPricer (SHARED_TRAJECTORY.md)
    st = SharedTrajectoryPartitionPricer()
    qs = st.minimax_split_probabilities([2, 1, 1], k_total=4)
    assert abs(sum(qs) - 1.0) < 1e-12
    # Verify exact unbiasedness across cells S0={0,1} (y=3), S1={2} (y=1), S2={3} (y=-1)
    cells = ([0, 1], [2], [3])
    ys = (3.0, 1.0, -1.0)
    exp_d02 = sum(q * st.pairwise_estimate(c, q, y, 4)[(0, 2)] for c, q, y in zip(cells, qs, ys))
    assert abs(exp_d02 - (3.0 - 1.0)) < 1e-12
    rb_save = st.rao_blackwell_pooling_saving([2, 1, 1], [3.0, 1.0, -1.0], k_total=4)
    assert abs(rb_save - 144.0) < 1e-9  # 4^2 * (2-1) * 3^2 = 144

    # 5. CutMemoryAndChannelMergeGate (PROBE.md)
    cm = CutMemoryAndChannelMergeGate()
    mem_req = cm.certify_memory_necessity(service_rate_v=0.95, orientation_rate_r=0.95, n_trials=400)
    assert mem_req["memory_required"] and mem_req["mi_lower_bits"] > 0.45 and mem_req["anytime_delta_low"] > 0.0
    mem_no = cm.certify_memory_necessity(service_rate_v=0.6, orientation_rate_r=0.8)
    assert not mem_no["memory_required"]
    # Opposite 1-bit binary channels: each carries 1.0 bit, merging destroys 1.0 -> 0.0 bits!
    w_id = [[1.0, 0.0], [0.0, 1.0]]
    w_flip = [[0.0, 1.0], [1.0, 0.0]]
    merge_res = cm.channel_merge_empowerment_loss([w_id, w_flip])
    assert abs(merge_res["mean_empowerment_before"] - 1.0) < 1e-9
    assert abs(merge_res["merged_empowerment"]) < 1e-9
    assert abs(merge_res["merge_loss_bits"] - 1.0) < 1e-9

    # 6. AdaptiveHistoryRankAndFusionCertifier (JOINT_PROPOSALS.md)
    ah = AdaptiveHistoryRankAndFusionCertifier()
    n_pts = 1500
    x_c = rng.choice([-1.0, 1.0], size=(n_pts, 2))
    hidden = rng.choice([-1.0, 1.0], size=(n_pts, 1))
    p_past = np.hstack([hidden, rng.choice([-1.0, 1.0], size=(n_pts, 2))])
    b_coin = rng.choice([-1.0, 1.0], size=(n_pts, 1))
    t_sig = b_coin * (0.9 * b_coin * hidden)  # E[T | p_past] = 0.9 * hidden (rank 1!)
    cert_sig = ah.certify_missing_history_rank(x_c, p_past, t_sig, alpha=0.05)
    t_null = b_coin * rng.choice([-1.0, 1.0], size=(n_pts, 1))
    cert_null = ah.certify_missing_history_rank(x_c, p_past, t_null, alpha=0.05)
    assert cert_sig.certified_missing_rank == 1 and cert_null.certified_missing_rank == 0
    mid_lb = ah.midpoint_fusion_lower_bound(gamma_gap=1.0, old_bits_b=1, n_states_m=4, endpoint_delta=0.0)
    assert abs(mid_lb - 0.0625) < 1e-9
    e_coup = ah.marginal_preserving_coupling_martingale([1.0] * 10, [0.5] * 10, [0.0] * 10)
    assert e_coup > 50.0

    # 7. ConvexHullPhantomSynthesizer (SYNTHESIS.md)
    ch = ConvexHullPhantomSynthesizer()
    # Unsaturated packet C=(0.4, 0.4), D=(0.4, -0.4) -> P+=(0.8, 0.0), P-=(0.0, 0.8) inside [-1, 1]^2
    unsat = ch.synthesize_support_pair(np.array([0.4, 0.4]), np.array([0.4, -0.4]), margin_a=1.0, box_low=-1.0, box_high=1.0)
    assert (not unsat.saturation_violated) and unsat.convex_leakage_distance < 1e-6
    # Unit-square saturation trap from doc: C=(1,1), D=(1,-1) -> P+=(2,0), P-=(0,2) clip to (1,0),(0,1)!
    sat = ch.synthesize_support_pair(np.array([1.0, 1.0]), np.array([1.0, -1.0]), margin_a=1.0, box_low=0.0, box_high=1.0)
    assert sat.saturation_violated and abs(sat.convex_leakage_distance - (2.0 ** -0.5)) < 1e-3

    return {
        "l2a_codex_gems_imports": l2a_imports,
        "intervention_6sym_add_err": add_err_max,
        "intervention_cycle_net_lb": cycle_lb,
        "law_persistence_excess_floor_high_vs_zero": [
            round(f_high["excess_recoverable_error"], 4),
            round(f_zero["excess_recoverable_error"], 4),
        ],
        "shared_traj_rb_pooling_saving": rb_save,
        "probe_opposite_merge_loss_bits": round(merge_res["merge_loss_bits"], 4),
        "probe_memory_mi_lower_bits": round(float(mem_req["mi_lower_bits"]), 4),
        "joint_rank_sig_vs_null": [cert_sig.certified_missing_rank, cert_null.certified_missing_rank],
        "synthesis_unsat_vs_sat_leakage": [
            round(unsat.convex_leakage_distance, 6),
            round(sat.convex_leakage_distance, 4),
        ],
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_suite()
    out = {"wall_seconds": round(time.perf_counter() - t0, 2), "results": res}
    (HERE / "codex_gems_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("CODEX_GEMS_SUITE=PASS")
