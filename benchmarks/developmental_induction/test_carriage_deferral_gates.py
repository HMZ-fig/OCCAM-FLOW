"""Cold-verification test suite for Layer 2A Codex CARRIAGE.md & DEFERRAL.md gates."""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2a_firewall.carriage_deferral import (  # noqa: E402
    ExpiredCalibrationTicket,
    MemoryValueRegretGate,
    TwoDeadlineDeferralGate,
)


def test_stdlib_only() -> None:
    allowed = {"__future__", "dataclasses", "fractions", "itertools", "typing", "math"}
    tree = ast.parse((REPO_ROOT / "occam_flow" / "layer2a_firewall" / "carriage_deferral.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert mods <= allowed, f"Non-stdlib import detected: {mods - allowed}"


def test_carriage_minimax_and_tv_bound() -> None:
    # 1. Codex CARRIAGE.md shared cell: 52030@130M (4,0,25) & 50052@180M (19,0,15)
    reg_shared = MemoryValueRegretGate.gains_to_regrets([(4, 0, 25), (19, 0, 15)])
    cert_shared = MemoryValueRegretGate.exact_minimax_regret(reg_shared)
    assert cert_shared.loss == Fraction(84, 25)  # 3.36 exactly
    assert cert_shared.primal_action_probs == (Fraction(4, 25), Fraction(0), Fraction(21, 25))
    assert cert_shared.dual_row_weights == (Fraction(4, 25), Fraction(21, 25))

    # 2. Split 50052 within-past cell: 50052@110M (3,0,4) & 50052@180M (19,0,15)
    reg_split = MemoryValueRegretGate.gains_to_regrets([(3, 0, 4), (19, 0, 15)])
    cert_split = MemoryValueRegretGate.exact_minimax_regret(reg_split)
    assert cert_split.loss == Fraction(4, 5)  # 0.80 exactly
    assert cert_split.primal_action_probs == (Fraction(4, 5), Fraction(0), Fraction(1, 5))
    assert cert_split.dual_row_weights == (Fraction(4, 5), Fraction(1, 5))

    # 3. Non-regression intersection A_h and exact memory-distinction value V(h,b) - V(h)
    hist_sched = {
        "52030": {-718: [(-1, -1, -1), (4, 4, 4)], 204: [(0, 0, 0), (0, 0, 0)], 665: [(10, 10, 10), (24, 24, 24)]},
        "50052": {-718: [(1, 1, 1), (13, 13, 13)], 204: [(0, 0, 0), (0, 0, 0)], 665: [(-2, -1, -1), (10, 10, 10)]},
    }
    res_pooled = MemoryValueRegretGate.memory_value_bound(
        hist_sched, {"52030": ("shared",), "50052": ("shared",)}, [-718, 204, 665], {"52030": 204, "50052": 204}
    )
    res_split = MemoryValueRegretGate.memory_value_bound(
        hist_sched, {"52030": ("shared", 0), "50052": ("shared", 1)}, [-718, 204, 665], {"52030": 204, "50052": 204}
    )
    assert res_pooled["V"] == Fraction(0)
    assert res_pooled["cells"][("shared",)]["feasible_actions"] == (204,)
    assert res_split["V"] - res_pooled["V"] == Fraction(24)

    # 4. Exact TV probe bound (a=1, b=4 -> target 1/5 requires TV >= 3/4) + all 289 binary channels
    req_tv = MemoryValueRegretGate.required_tv_for_target(1, 4, Fraction(1, 5))
    assert req_tv == Fraction(3, 4)
    a, b = Fraction(1), Fraction(4)
    grid = [Fraction(k, 16) for k in range(17)]
    eq_count = 0
    for p0 in grid:
        for q0 in grid:
            tv = abs(p0 - q0)
            lb = MemoryValueRegretGate.probe_tv_lower_bound(a, b, tv)
            # Optimal randomized policy x0, x1 in [0,1] on binary output {0,1}:
            # Minimize max(a*(1 - (p0*x0 + (1-p0)*x1)), b*(q0*x0 + (1-q0)*x1))
            # Extreme strategies over 4 deterministic mappings (x0,x1) in {0,1}^2
            det_rows = []
            for x0 in (0, 1):
                for x1 in (0, 1):
                    ep = p0 * x0 + (1 - p0) * x1
                    eq = q0 * x0 + (1 - q0) * x1
                    det_rows.append((a * (1 - ep), b * eq))
            # Transpose: rows are futures {A,B}, actions are 4 deterministic policies
            reg_mat = [[r[0] for r in det_rows], [r[1] for r in det_rows]]
            cert = MemoryValueRegretGate.exact_minimax_regret(reg_mat)
            assert cert.loss >= lb, f"TV bound violated at p0={p0}, q0={q0}: {cert.loss} < {lb}"
            if cert.loss == lb:
                eq_count += 1
    assert eq_count >= 17  # Includes all boundary/exact channels

    # Erasure channel attains exact equality for all 17 values of delta in {0/16 .. 16/16}
    for delta in grid:
        lb = MemoryValueRegretGate.probe_tv_lower_bound(a, b, delta)
        # On blank output (prob 1-delta), use equalizing mixture x = a/(a+b)
        x_eq = a / (a + b)
        loss_a = a * (1 - delta) * (1 - x_eq)
        loss_b = b * (1 - delta) * x_eq
        assert max(loss_a, loss_b) == lb


def test_deferral_and_expiry_ticket() -> None:
    # 1. Two-deadline contingent deferral strictly removes conflict (rho = 0 vs early-only = 1)
    rows = [
        {"target": 10, "obs_by_a": {0: "z0", 1: "z0"}, "service": {(0, 0): 10, (0, 1): 9, (1, 0): 10, (1, 1): 8}},
        {"target": 10, "obs_by_a": {0: "z1", 1: "z0"}, "service": {(0, 0): 9, (0, 1): 10, (1, 0): 8, (1, 1): 10}},
    ]
    res = TwoDeadlineDeferralGate.minimax_deferral_deficit(rows, first_actions=[0, 1], second_actions=[0, 1])
    assert res["rho"] == Fraction(0) and res["best_first_action"] == 0
    assert res["second_policy"] == {"z0": 0, "z1": 1}

    # 2. Deadline obstruction (Codex 50052@280M: early miss cannot be recovered even with perfect future)
    obs_ok = TwoDeadlineDeferralGate.check_deadline_obstruction([1, 1], [89, 89], [90, 90])
    obs_bad = TwoDeadlineDeferralGate.check_deadline_obstruction([1, 0], [89, 89], [90, 90])
    assert not obs_ok["obstructed"]
    assert obs_bad["obstructed"] and obs_bad["obstructed_indices"] == (1,)
    assert obs_bad["worst_irrecoverable_shortfall"] == Fraction(1)

    # 3. Ratio collapse loss (separating 00 vs 11, both having ratio (1+i)/(1+j) == 1)
    outcomes = {
        (0, 0): {-718: 10, 204: 5, 665: 2},
        (1, 1): {-718: 2, 204: 5, 665: 10},
        (0, 1): {-718: 4, 204: 8, 665: 6},
        (1, 0): {-718: 4, 204: 8, 665: 6},
    }
    rc = TwoDeadlineDeferralGate.ratio_collapse_loss(outcomes, [-718, 204, 665])
    assert rc["raw_total"] == Fraction(36)
    assert rc["collapsed_total"] == Fraction(28)
    assert rc["ratio_collapse_loss"] == Fraction(8)

    # 4. ExpiredCalibrationTicket exact Codex 50052@280M trace (cut=502, d=(587,142,580))
    t = ExpiredCalibrationTicket()
    t.retire(502)
    assert t.uses_remaining == 1
    mode1, used1 = t.consume_if_ratio_agrees((0, 0), (587, 142, 580))
    assert mode1 == (1, 1) and used1 is True
    assert t.uses_remaining == 0 and t.expired_scalar is None  # Zero self-renewal!
    mode2, used2 = t.consume_if_ratio_agrees((0, 0), (587, 142, 580))
    assert mode2 == (0, 0) and used2 is False

    # Ratio-violating case (0,1) vs (1,0) MUST reject and still expire unconditionally
    t.retire(502)
    mode3, used3 = t.consume_if_ratio_agrees((0, 1), (587, 142, 100))
    assert mode3 == (0, 1) and used3 is False and t.uses_remaining == 0


if __name__ == "__main__":
    test_stdlib_only()
    test_carriage_minimax_and_tv_bound()
    test_deferral_and_expiry_ticket()
    print("CARRIAGE_DEFERRAL_GATES_TEST=PASS (289 binary channels + 17 erasure channels + exact Q saddle + expiry ticket)")
