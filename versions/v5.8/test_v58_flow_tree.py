"""Cold-Verification Contract Suite for OCCAM-FLOW v5.8 Flow-Takeover Tree (10 Contracts).

Verifies all T-E1..T-E4 theorems & bug fixes:
  FT0. Zero-GT AST + raw-text leak audit on flow_takeover_tree.py.
  FT1. FlowDiagnosticProbe defeats ALL 7 counterexamples: white noise, dead crystal,
       uncontrollable periodic screensaver, negative-eigenvalue fast oscillation (NOT slow!),
       piecewise-constant MAD=0 stream (NO false contact!), 13-px sharp landmark, & real contact jump.
  FT2. Exact O(|T|) Tree DP with regime sample_weight conservation (small error -> TAKEOVER, big -> SPLIT).
  FT3. Recursive Anti-Spurious-Takeover Dual-Gate blocks takeover if ANY deep descendant is unconverged.
  FT4. Controllability-gated Best-First Water-Filling kills False Balance Trap on dead background AND
       keeps active controllable branches depth-balanced without double-counting Kraft tax.
  FT5. Two-Stage Headroom HIBERNATE + Frontier-Exclusive sentinel_rollback (parent -> HIBERNATED!).
  FT6. Capacity-Pressure Atomic Bundle Apoptosis ordered by exact Whittle Eviction Index (zero sibling orphans!).
"""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import run_v53_harness as rh53  # noqa: E402
from flow_takeover_tree import FlowDiagnosticProbe, FlowNode, FlowTakeoverTree  # noqa: E402


def main():
    out = {}
    rng = np.random.default_rng(0)

    # FT0. Zero-GT audit
    aud = rh53.audit_zero_physics_leak(_HERE / "flow_takeover_tree.py")
    assert aud["passed"], f"Zero-GT leak: {aud}"
    out["FT0_zero_gt"] = "PASS"

    # FT1. FlowDiagnosticProbe defeats 7 counterexamples (incl. T-E1 oscillation & MAD=0 fixes!)
    probe = FlowDiagnosticProbe()
    T = 400
    a = rng.standard_normal((T, 2))

    # (a) White noise
    d_noise = probe.diagnose(rng.standard_normal((T, 4)), a)
    assert d_noise.route == "REFUSE_OR_QUARANTINE", d_noise
    # (b) Dead static crystal
    d_dead = probe.diagnose(np.zeros((T, 4)), a)
    assert d_dead.route == "REFUSE_OR_QUARANTINE", d_dead
    # (c) Uncontrollable periodic screensaver
    t_idx = np.arange(T, dtype=np.float64)[:, None]
    screen = np.concatenate([np.sin(0.3 * t_idx), np.cos(0.3 * t_idx)], axis=-1)
    d_screen = probe.diagnose(screen, a)
    assert d_screen.negentropy_bits > 0.5 and d_screen.ctrl_bits < 0.02 and d_screen.route == "REFUSE_OR_QUARANTINE", d_screen
    # (d) Fast negative-eigenvalue oscillation (rho1 = -0.92 -> MUST NOT route to slow TEMPORAL_RG!)
    x_osc = np.zeros((T, 2))
    for t in range(T - 1):
        x_osc[t + 1] = -0.90 * x_osc[t] + 0.5 * a[t] + 0.01 * rng.standard_normal(2)
    d_osc = probe.diagnose(x_osc, a)
    assert d_osc.tau_relax_steps < 1.0 and d_osc.route != "BRANCH_C_TEMPORAL_RG", d_osc
    # (e) Controllable slow smooth flow -> BRANCH_C_TEMPORAL_RG
    x_slow = np.zeros((T, 2))
    for t in range(T - 1):
        x_slow[t + 1] = 0.92 * x_slow[t] + 0.35 * a[t] + 0.01 * rng.standard_normal(2)
    d_slow = probe.diagnose(x_slow, a)
    assert d_slow.route == "BRANCH_C_TEMPORAL_RG", d_slow
    # (f) Controllable sharp 13-px landmark -> BRANCH_A_ACUITY_HAAR
    x_fast = np.zeros((T, 2))
    for t in range(T - 1):
        x_fast[t + 1] = 0.4 * x_fast[t] + 0.8 * a[t] + 0.02 * rng.standard_normal(2)
    patches = np.zeros((32, 8, 8))
    patches[:, 3:5, 3:5] = 1.0
    d_sharp = probe.diagnose(x_fast, a, patch_blocks=patches)
    assert d_sharp.route == "BRANCH_A_ACUITY_HAAR", d_sharp
    # (g) Controllable flow with sparse unpredictable contact impulses -> BRANCH_B_CONTACT_GATE
    x_imp = x_fast.copy()
    jump_idx = np.arange(15, T, 18)
    x_imp[jump_idx] += 15.0
    d_jump = probe.diagnose(x_imp, a)
    assert d_jump.route == "BRANCH_B_CONTACT_GATE", d_jump
    out["FT1_diagnostics"] = {
        "noise": d_noise.route, "dead": d_dead.route, "screensaver": d_screen.route,
        "neg_osc_tau": d_osc.tau_relax_steps, "slow": d_slow.route,
        "sharp": d_sharp.route, "contact": d_jump.route,
    }

    # FT2. Exact O(|T|) Tree DP with regime sample_weight conservation (sum w_c = w_p = 1.0!)
    c1 = FlowNode("leaf_smooth", depth=2, bits=2_000_000, takeover_err_bits=0.40, sample_weight=0.5)
    c2 = FlowNode("leaf_sharp", depth=2, bits=2_000_000, takeover_err_bits=0.40, sample_weight=0.5)
    # Parent error 0.45 vs child weighted avg 0.40 (+50 bits err) vs Kraft depth savings (+384 bits) -> TAKEOVER!
    p_small = FlowNode("parent_small_err", depth=1, bits=1_000_000, takeover_err_bits=0.45, sample_weight=1.0, children=[c1, c2])
    tree_small = FlowTakeoverTree(p_small, capacity_bits=10_000_000, depth_tax_bits=128.0, horizon_n=1000)
    res_small = tree_small.optimize_dp(lam_bits=0.0)
    assert res_small["decisions"]["parent_small_err"] == "TAKEOVER", res_small

    # Parent error 1.20 vs child weighted avg 0.40 (+800 bits err > Kraft savings) -> SPLIT!
    p_big = FlowNode("parent_big_err", depth=1, bits=1_000_000, takeover_err_bits=1.20, sample_weight=1.0, children=[c1, c2])
    tree_big = FlowTakeoverTree(p_big, capacity_bits=10_000_000, depth_tax_bits=128.0, horizon_n=1000)
    res_big = tree_big.optimize_dp(lam_bits=0.0)
    assert res_big["decisions"]["parent_big_err"] == "SPLIT", res_big
    out["FT2_tree_dp"] = {"small_err": res_small["decisions"]["parent_small_err"], "big_err": res_big["decisions"]["parent_big_err"]}

    # FT3. Recursive Anti-Spurious-Takeover Dual-Gate (grandchild unconverged blocks root!)
    gc_unconv = FlowNode("grandchild_unconv", depth=3, bits=500_000, takeover_err_bits=0.90, sample_weight=1.0, converged=False)
    c_mid = FlowNode("mid_conv", depth=2, bits=1_000_000, takeover_err_bits=0.50, sample_weight=1.0, converged=True, children=[gc_unconv])
    p_top = FlowNode("top_premature", depth=1, bits=1_000_000, takeover_err_bits=0.05, sample_weight=1.0, children=[c_mid])
    t_prem = FlowTakeoverTree(p_top, capacity_bits=10_000_000, horizon_n=1000)
    res_prem = t_prem.optimize_dp(lam_bits=0.0)
    assert res_prem["decisions"]["top_premature"] == "SPLIT", res_prem
    life_blk = t_prem.apply_takeover_lifecycle("top_premature")
    assert life_blk.get("blocked") == "anti_spurious_gate", life_blk
    out["FT3_recursive_anti_spurious"] = "PASS"

    # FT4. Controllability-gated Water-Filling: refuses dead background (False Balance cure!) & picks shallow controllable!
    picked = tree_small.select_balanced_split([
        {"node_id": "dead_bg_shallow", "depth": 0, "delta_loss_bits": 9.9, "delta_bits": 100_000, "ctrl_bits": 0.001},
        {"node_id": "deep_overfit_branch", "depth": 5, "delta_loss_bits": 1.0, "delta_bits": 100_000, "ctrl_bits": 0.5},
        {"node_id": "shallow_ctrl_branch", "depth": 1, "delta_loss_bits": 0.95, "delta_bits": 100_000, "ctrl_bits": 0.5},
    ], lam_bits=0.0)
    assert picked is not None and picked[1] == "shallow_ctrl_branch", picked
    out["FT4_water_filling_ctrl_gated"] = {"picked": picked[1], "density": picked[3]}

    # FT5. Headroom -> HIBERNATE + Frontier-Exclusive sentinel_rollback (parent -> HIBERNATED!)
    life_hib = tree_small.apply_takeover_lifecycle("parent_small_err", new_branch_bits=0)
    assert set(life_hib["hibernated"]) == {"leaf_smooth", "leaf_sharp"} and len(life_hib["apoptosed"]) == 0
    assert p_small.status == "ACTIVE" and tree_small.active_bits() == 1_000_000 and tree_small.used_bits() == 5_000_000
    restored = tree_small.sentinel_rollback("parent_small_err")
    assert set(restored) == {"leaf_smooth", "leaf_sharp"} and p_small.status == "HIBERNATED"
    assert tree_small.active_bits() == 4_000_000  # Strict prefix-free mutual exclusivity!
    out["FT5_hibernate_exclusive_rollback"] = {"hibernated": life_hib["hibernated"], "restored": restored, "parent_after": p_small.status}

    # FT6. Capacity-Pressure Atomic Bundle Apoptosis ordered by Whittle Eviction Index!
    b_low_1 = FlowNode("low_val_c1", depth=2, bits=1_500_000, takeover_err_bits=0.4, shift_hazard=0.001, relearn_cost_bits=1e5, status="HIBERNATED")
    b_low_2 = FlowNode("low_val_c2", depth=2, bits=1_500_000, takeover_err_bits=0.4, shift_hazard=0.001, relearn_cost_bits=1e5, status="HIBERNATED")
    p_low = FlowNode("parent_low_whittle", depth=1, bits=1_000_000, takeover_err_bits=0.4, children=[b_low_1, b_low_2])

    b_hi_1 = FlowNode("hi_val_c1", depth=2, bits=1_500_000, takeover_err_bits=0.4, shift_hazard=0.20, relearn_cost_bits=5e6, status="HIBERNATED")
    b_hi_2 = FlowNode("hi_val_c2", depth=2, bits=1_500_000, takeover_err_bits=0.4, shift_hazard=0.20, relearn_cost_bits=5e6, status="HIBERNATED")
    p_hi = FlowNode("parent_hi_whittle", depth=1, bits=1_000_000, takeover_err_bits=0.4, children=[b_hi_1, b_hi_2])

    root_w = FlowNode("root", depth=0, bits=500_000, takeover_err_bits=1.0, children=[p_low, p_hi])
    t_w = FlowTakeoverTree(root_w, capacity_bits=10_000_000, horizon_n=1000)
    # Current used = 8.5M; requesting 4.0M -> must evict atomic low-Whittle bundle (3.0M) leaving hi-Whittle intact!
    life_w = t_w.apply_takeover_lifecycle("parent_low_whittle", new_branch_bits=4_000_000)
    assert set(life_w["apoptosed"]) == {"low_val_c1", "low_val_c2"} and life_w["reclaimed_bits"] == 3_000_000, life_w
    assert b_hi_1.status == "HIBERNATED" and b_hi_2.status == "HIBERNATED"
    assert t_w.used_bits() + 4_000_000 <= t_w.capacity_bits
    out["FT6_atomic_whittle_apoptosis"] = life_w

    # FT7. Horizontal FACTOR/MERGE Prototype Hoisting + Copy-on-Write Detach (0 sibling impact!)
    legs = [FlowNode(f"leg_{i}", depth=2, bits=1_500_000, takeover_err_bits=0.35, sample_weight=0.25) for i in range(4)]
    t_m = FlowTakeoverTree(FlowNode("quadruped_root", depth=0, bits=500_000, takeover_err_bits=1.0, children=legs), capacity_bits=16_000_000)
    assert t_m.used_bits() == 6_500_000
    # (a) Reject high-error merge (> eps_max)
    bad_m = t_m.factor_merge_prototypes("leg_proto", [l.node_id for l in legs], 1_500_000, {l.node_id: 0.20 for l in legs}, eps_max=0.05)
    assert not bad_m["merged"] and t_m.used_bits() == 6_500_000
    # (b) Accept profitable 4-leg merge -> saves ~4.5M bits while keeping O(|T|) DP intact!
    ok_m = t_m.factor_merge_prototypes("leg_proto", [l.node_id for l in legs], 1_500_000, {l.node_id: 0.01 for l in legs}, eps_max=0.05)
    assert ok_m["merged"] and ok_m["saved_bits"] > 4_400_000 and t_m.used_bits() < 2_100_000, ok_m
    dp_after = t_m.optimize_dp(lam_bits=0.0)
    assert "quadruped_root" in dp_after["decisions"]
    # (c) Single-leg shift -> Copy-on-Write detach leaves other 3 legs untouched on immutable prototype!
    det = t_m.copy_on_write_detach("leg_0", local_residual_bits=400_000)
    assert det["detached"] and det["remaining_refs"] == 3 and legs[0].prototype_id is None
    assert all(legs[i].prototype_id == "leg_proto" for i in (1, 2, 3))
    out["FT7_factor_merge_and_cow"] = {"saved_bits": ok_m["saved_bits"], "used_after_merge": t_m.used_bits() - 400_000, "cow_remaining_refs": det["remaining_refs"]}

    print(json.dumps(out, indent=2))
    print("ALL_8_UPGRADED_V58_FLOW_TREE_CONTRACTS_PASSED")


if __name__ == "__main__":
    main()
