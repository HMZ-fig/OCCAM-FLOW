"""Cold-Verification End-to-End Suite for the 6 Wave-3 Layer 2A Guards (C32-C36).

Tests all 6 pure-stdlib Layer 2A operators compiled from `C32`-`C36` (< 2s):
  1. Pure-stdlib AST audit on `layer2a_firewall/wave3_temporal_modal_guards.py`
  2. `TemporalOptionChunkingGate` (C32): L*=3 (28.71x cheaper than primitive), interrupt gate
  3. `SafeExcursionReturnGate` (C33): m=1 (-5) vs m*=5 (+5) amortization, one-way bridge block
  4. `CrossModalGroundingArbiter` (C34): passive chatter rejected (0b), intermittent liar caught k=2
  5. `EpisodicSemanticConsolidator` (C35): N*=11 hysteresis, D_res retention, K=N=32 36.21% hash
  6. `DelayedCreditSwitchbackAuditor` (C36): P=2 aliasing blocked, LFSR L=7 exact FIR, 16x bit cut
  7. `EventTriggeredPortScheduler` (C36): N_b^ev=651.3 > 400 longevity, watchdog caps drift 990 -> 3.96
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2a_firewall.wave3_temporal_modal_guards import (  # noqa: E402
    CrossModalGroundingArbiter,
    DelayedCreditSwitchbackAuditor,
    EpisodicSemanticConsolidator,
    EventTriggeredPortScheduler,
    SafeExcursionReturnGate,
    TemporalOptionChunkingGate,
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
    w3_path = REPO_ROOT / "occam_flow" / "layer2a_firewall" / "wave3_temporal_modal_guards.py"
    if not w3_path.exists():
        w3_path = REPO_ROOT / "occam_v3" / "wave3_temporal_modal_guards.py"
    l2a_imports = audit_stdlib_only(w3_path)

    # 2. C32 TemporalOptionChunkingGate
    toc = TemporalOptionChunkingGate()
    l_star, cost_star = toc.select_optimal_length(12, 2, 2, Fraction(1, 100), 1, Fraction(1, 10), bits_per_step=2)
    prim_cost = Fraction(1, 100) * (2 ** 12)
    assert l_star == 3 and cost_star == Fraction(107, 75)
    assert toc.macro_physical_horizon(3, 4) == 12
    assert toc.check_interrupt(irrev_blocked=False, martingale_wealth=Fraction(10019, 80), alpha_barrier=Fraction(1, 20))
    assert not toc.check_interrupt(irrev_blocked=False, martingale_wealth=1, alpha_barrier=Fraction(1, 20))

    # 3. C33 SafeExcursionReturnGate
    ser = SafeExcursionReturnGate()
    g_lin = lambda m: Fraction(1, 2) * min(m, 5)
    s_m1 = ser.net_surplus(1, 24, 5, 5, 1, 1, 0, g_lin(1), 0, 0, Fraction(1, 2))
    s_m5 = ser.net_surplus(5, 24, 5, 5, 1, 1, 0, g_lin(5), 0, 0, Fraction(1, 2))
    assert s_m1 == Fraction(-5, 1) and s_m5 == Fraction(5, 1)
    plan_ok = ser.plan_safe_excursion(24, 15, 5, 5, 1, g_lin, c_probe=Fraction(1, 2))
    assert plan_ok.allow_excursion and plan_ok.optimal_batch_m == 5
    plan_bridge = ser.plan_safe_excursion(20, 20, 1, None, 1, g_lin)
    assert (not plan_bridge.allow_excursion) and plan_bridge.reason == "one_way_bridge_no_return"

    # 4. C34 CrossModalGroundingArbiter
    cga = CrossModalGroundingArbiter(eta0_null=Fraction(1, 16), eta1_lie=1, alpha=Fraction(1, 16), horizon_t=16)
    assert not cga.check_grounding_admission(0, 1, 1, 1, 100)
    assert cga.check_grounding_admission(1, 2, Fraction(1, 10), Fraction(1, 10), 1)
    q_tick = None
    for t in range(1, 17):
        res = cga.step_conflict_audit(contradicted=(t >= 13))
        if res["quarantined"] and q_tick is None:
            q_tick = t
    assert q_tick == 14
    assert cga.mandatory_alignment_loss(2, 1) == 1

    # 5. C35 EpisodicSemanticConsolidator
    esc = EpisodicSemanticConsolidator()
    d_cons = esc.thresholds(40, 10, 2, 3, 1, 1, 0, currently_consolidated=False, current_n=11)
    assert d_cons.n_consolidate_star == 11 and d_cons.n_decons_star == 3 and d_cons.action == "consolidate"
    assert esc.retain_exception_slot(128, Fraction(1, 32), 100, 1, 8)
    hash_err_32 = float(esc.uniform_hash_interference_error(32, 32))
    assert abs(hash_err_32 - 0.362055) < 1e-4

    # 6. C36 DelayedCreditSwitchbackAuditor
    dca = DelayedCreditSwitchbackAuditor()
    assert not dca.check_aliasing_safe(probe_period_p=2, d_max=8)
    assert dca.check_aliasing_safe(probe_period_p=8, d_max=8)
    m7 = [1, 1, 1, -1, 1, -1, -1]
    true_h = [Fraction(0), Fraction(3), Fraction(0), Fraction(-2), Fraction(0)]
    dy = []
    for t in range(7):
        y_pos = sum(true_h[d - 1] * m7[(t - d) % 7] for d in range(1, 6)) + Fraction(7)
        y_neg = sum(true_h[d - 1] * (-m7[(t - d) % 7]) for d in range(1, 6)) + Fraction(7)
        dy.append((y_pos - y_neg) / 2)
    rec_h = dca.decode_mseq_fir_lags(m7, dy, d_max=5)
    assert rec_h == true_h, (rec_h, true_h)
    u_bits, id_bits = dca.sparse_port_bits_saved(64, 4)
    assert u_bits == 256 and id_bits == 16

    # 7. C36 EventTriggeredPortScheduler
    etp = EventTriggeredPortScheduler()
    longevity = float(etp.clean_bath_longevity(100, Fraction(1, 10), 10))
    assert longevity > 650.0
    drift, max_drift, ticks_since = Fraction(0), Fraction(0), 0
    for _ in range(1000):
        ticks_since += 1
        drift += Fraction(99, 100)
        fired, _ = etp.should_fire_tick(Fraction(99, 100), Fraction(1), ticks_since, t_max=5)
        if fired:
            drift = Fraction(0)
            ticks_since = 0
        else:
            if drift > max_drift:
                max_drift = drift
    assert max_drift == Fraction(99, 25)

    return {
        "l2a_wave3_imports": l2a_imports,
        "c32_optimal_l_and_speedup": [l_star, round(float(prim_cost / cost_star), 2)],
        "c33_batch_m1_vs_m5": [int(s_m1), int(s_m5)],
        "c34_intermittent_liar_quarantine_tick": q_tick,
        "c35_consolidation_n_star_and_hash32_err": [d_cons.n_consolidate_star, round(hash_err_32, 4)],
        "c36_mseq_fir_exact_recovery": [str(x) for x in rec_h],
        "c36_sparse_bit_compression": round(u_bits / id_bits, 1),
        "c36_bath_longevity_and_max_drift": [round(longevity, 2), float(max_drift)],
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_suite()
    out = {"wall_seconds": round(time.perf_counter() - t0, 3), "results": res}
    (HERE / "wave3_guards_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("WAVE3_GUARDS_SUITE=PASS")
