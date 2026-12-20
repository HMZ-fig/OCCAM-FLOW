"""Cold-Verification End-to-End Suite for the 5 Wave-4 Layer 2A Constraint Guards (C37-C41).

Tests all 5 pure-stdlib Layer 2A constraint monitors compiled from `C37`-`C41` (< 1s):
  1. Pure-stdlib AST audit on `layer2a_firewall/wave4_constraint_guards.py`
  2. `GlobalCouplingLyapunovMonitor` (C37): serialized FlatBitPool cap/Lyapunov descent,
     curl-damping sharp threshold (23 vs 24), coupled C36-C25-C34 trilemma (eps_eff=3/20,
     k*=+inf -> 1, theta_max=3/320, p_wake=625/2101)
  3. `FiniteSampleMarginAndInterferenceGuard` (C38): small-N high-K RIPr refusal vs K=2
     certification (0.3827b), Dobrushin finite-sample 4-phase climb (50->0, 80->1, 400->2,
     800->3, 1266->+inf), quadratic forgetting alpha_max=1/3 & D_res freeze, non-collapse floor
  4. `SlotVsFieldRenormalizationGate` (C39): unique RG cutoff l*=1 & damped scale hysteresis
     (1 vs 2), 3-way Slot/Field/Hybrid selection (Hybrid winning at lam=1/30 < 3/62)
  5. `ExternalMemoryAndToolViabilityGate` (C40): exact q_10, Rep-3/Hamming74 ECC, CE-1a
     stone vs noisy notepad, CE-1b GF(16) MAC forgery 1/8 + tamper catch, CE-2 H_tool*=16
     and p_brk*=1/10
  6. `EcologicalCascadeAndInheritanceGuard` (C41): N=3 free-rider collapse vs tau_rec=7/4,
     unattested 50% fail vs attested 5% cascade break, N=6 stubborn minority coalition (+3
     vs -9), dogma trap rejection (p=1/4 > 7/57) vs refutable ratchet (p=1/4 < 33/35)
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

from occam_flow.layer2a_firewall.wave4_constraint_guards import (  # noqa: E402
    EcologicalCascadeAndInheritanceGuard,
    ExternalMemoryAndToolViabilityGate,
    FiniteSampleMarginAndInterferenceGuard,
    GlobalCouplingLyapunovMonitor,
    SlotVsFieldRenormalizationGate,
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
    w4_path = REPO_ROOT / "occam_flow" / "layer2a_firewall" / "wave4_constraint_guards.py"
    if not w4_path.exists():
        w4_path = REPO_ROOT / "occam_v3" / "wave4_constraint_guards.py"
    l2a_imports = audit_stdlib_only(w4_path)

    # 2. C37 GlobalCouplingLyapunovMonitor
    gcm = GlobalCouplingLyapunovMonitor()
    # Serialized FlatBitPool edit: cap=8, sizes=(6,6), values=(3, 5/2)
    lyap = lambda s: -(Fraction(3) * s[0] + Fraction(5, 2) * s[1])
    v_ok = gcm.propose_serialized_edit((0, 0), 0, 1, (6, 6), 8, lyap, delta_min=Fraction(1, 2))
    assert v_ok.accepted and v_ok.next_state == (1, 0) and v_ok.total_bits == 6
    v_cap = gcm.propose_serialized_edit((1, 0), 1, 1, (6, 6), 8, lyap, delta_min=Fraction(1, 2))
    assert (not v_cap.accepted) and v_cap.reason == "flat_bit_pool_cap_exceeded"
    # Curl damping boundary (23 cycles, 24 eliminates cycles)
    c23 = gcm.audit_curl_damping(24, -24, 12, 23)
    c24 = gcm.audit_curl_damping(24, -24, 12, 24)
    assert (not c23.is_potential) and (not c23.cycle_impossible) and c23.curl_mag == 48
    assert c24.cycle_impossible and c24.controlling_margin == 0
    # Coupled C36 <-> C25 <-> C34 budget
    bud_det = gcm.audit_coupled_port_budget(Fraction(1, 20), Fraction(1, 2), Fraction(7, 40), Fraction(1, 40), 5, 0, 3)
    assert bud_det["eps_eff"] == Fraction(3, 20)
    assert bud_det["k_star_uncoupled"] is None and bud_det["k_star_coupled"] == 1
    assert bud_det["theta_ev_max_inf_horizon"] == Fraction(3, 320)
    assert (not bud_det["phase_lock_safe"]) and bud_det["det_quarantine_delay"] == 15
    bud_rand = gcm.audit_coupled_port_budget(Fraction(1, 20), Fraction(1, 2), Fraction(7, 40), Fraction(1, 40), 5, Fraction(1, 5), 3)
    assert bud_rand["phase_lock_safe"] and bud_rand["p_wake"] == Fraction(625, 2101)
    assert bud_rand["catch_prob_per_cycle"] == Fraction(369, 625)

    # 3. C38 FiniteSampleMarginAndInterferenceGuard
    fsm = FiniteSampleMarginAndInterferenceGuard()
    r_refuse = fsm.certify_ripr_growth(0.76, n_samples=4, k_bins=8, alpha=0.05)
    assert r_refuse["action"] == "REFUSE_UNDERSAMPLED" and r_refuse["b_safe"] == 0.0
    r_cert = fsm.certify_ripr_growth(1.0, n_samples=100, k_bins=2, alpha=0.05)
    assert r_cert["action"] == "CERTIFY_GROWTH" and abs(r_cert["b_safe"] - 0.382702) < 1e-4
    # 4-phase developmental climb
    climb = [fsm.certify_imagination_horizon(0.05, 0.50, 0.25, n, 4, 2, 0.05)["k_safe"] for n in (50, 80, 400, 800, 1266)]
    assert climb == [0, 1, 2, 3, None], f"Unexpected climb: {climb}"
    # Quadratic forgetting CE-2
    u_bad = fsm.audit_backbone_update(-1, 3, 1, 0)
    assert u_bad["action"] == "FREEZE_AND_PATCH_DRES" and u_bad["delta_l1"] == Fraction(5, 2)
    u_curv = fsm.audit_backbone_update(1, 6, 1, 0)
    assert (not u_curv["allowed"]) and abs(u_curv["alpha_max"] - (1.0 / 3.0)) < 1e-12
    u_ok = fsm.audit_backbone_update(1, 6, Fraction(1, 4), 0)
    assert u_ok["action"] == "ALLOW_SHARED_STEP"
    # Non-collapse floor
    nc_fail = fsm.audit_non_collapse(0.0, 0, b_req=1.0, sigma2=1.0, dim_p=4, v_max=3.0)
    nc_pass = fsm.audit_non_collapse(2.0, 1, b_req=1.0, sigma2=1.0, dim_p=4, v_max=3.0)
    assert (not nc_fail["passed"]) and nc_pass["passed"] and nc_pass["rank_floor"] == 1

    # 4. C39 SlotVsFieldRenormalizationGate
    sfg = SlotVsFieldRenormalizationGate()
    rg_fine = sfg.select_rg_cutoff(
        [0, Fraction(1887, 10000), Fraction(6452, 10000), Fraction(16452, 10000)],
        [16, 12, 10, 9],
        lam=Fraction(1, 10),
        current_scale=0,
        lam_grow=Fraction(1, 2),
        lam_evict=Fraction(1, 10),
    )
    rg_coarse = sfg.select_rg_cutoff(
        [0, Fraction(1887, 10000), Fraction(6452, 10000), Fraction(16452, 10000)],
        [16, 12, 10, 9],
        lam=Fraction(1, 10),
        current_scale=3,
        lam_grow=Fraction(1, 2),
        lam_evict=Fraction(1, 10),
    )
    assert rg_fine["static_l_star"] == 1 and rg_fine["selected_l"] == 1 and rg_coarse["selected_l"] == 2
    ph_hyb = sfg.select_representation_phase(
        h_slot_eff=1232, loss_slot=0,
        h_field=224, loss_field=0,
        h_hybrid=176, loss_hybrid=0,
        lam=Fraction(1, 30),
    )
    assert ph_hyb["phase"] == "HYBRID_SLOT_FIELD"

    # 5. C40 ExternalMemoryAndToolViabilityGate
    emt = ExternalMemoryAndToolViabilityGate()
    assert emt.exact_t_tick_decay(Fraction(1, 10), 10) == Fraction(8717049, 19531250)
    assert emt.hamming74_block_error(Fraction(1, 10)) == Fraction(93559, 625000)
    stone = emt.gate_external_memory(4, 4, 4, Fraction(1, 100), 10, Fraction(3, 10), 40, 2, Fraction(1, 4))
    noisy = emt.gate_external_memory(4, 4, 4, Fraction(1, 10), 10, Fraction(3, 10), 40, 2, Fraction(1, 4))
    assert stone["admit_external"] and (not noisy["admit_external"])
    adv_unauth = emt.gate_external_memory(4, 4, 4, Fraction(1, 100), 10, Fraction(3, 10), 40, 2, Fraction(1, 4), adversarial=True, r_mac=0)
    assert (not adv_unauth["admit_external"]) and adv_unauth["reason"] == "unauthenticated_adversarial_notepad"
    tag = emt.gf16_mac_tag([3, 11, 7], key=9)
    mac_ok = emt.verify_gf16_mac([3, 11, 7], key=9, expected_tag=tag)
    mac_bad = emt.verify_gf16_mac([3, 10, 7], key=9, expected_tag=tag)
    assert mac_ok["valid"] and mac_ok["max_forgery_prob"] == Fraction(1, 8) and (not mac_bad["valid"])
    t_short = emt.gate_tool_use(10, 6, 4, 1, Fraction(5, 2), Fraction(1, 2), 0)
    t_long = emt.gate_tool_use(30, 6, 4, 1, Fraction(5, 2), Fraction(1, 2), 0)
    t_frag = emt.gate_tool_use(1000, 6, 4, 1, Fraction(5, 2), Fraction(1, 2), Fraction(1, 10))
    assert (not t_short["admit_tool"]) and t_short["h_tool_star"] == 16 and t_short["p_brk_star"] == Fraction(1, 10)
    assert t_long["admit_tool"] and t_long["expected_surplus"] == 14
    assert (not t_frag["admit_tool"]) and t_frag["reason"] == "tool_too_fragile_exceeds_p_brk_star"

    # 6. C41 EcologicalCascadeAndInheritanceGuard
    eci = EcologicalCascadeAndInheritanceGuard()
    fr_bad = eci.audit_discovery_mechanism(3, 5, 2, 0, 0)
    fr_ok = eci.audit_discovery_mechanism(3, 5, 2, 0, Fraction(7, 4))
    assert fr_bad["status"] == "FREE_RIDER_COLLAPSE" and fr_ok["sustainable"]
    cg_unatt = eci.audit_cascade_grounding(Fraction(2, 3), Fraction(5, 6), Fraction(1, 2), attested=False)
    cg_att = eci.audit_cascade_grounding(Fraction(2, 3), Fraction(5, 6), Fraction(1, 20), attested=True)
    assert (not cg_unatt["safe"]) and cg_att["status"] == "ATTESTED_SINGLE_SHOT_CASCADE_BREAK"
    coal_stub = eci.classify_coalition_regime(6, 2, 2, 12, 3, k_proto=1, flat_handshake=True)
    coal_frz = eci.classify_coalition_regime(6, 2, 2, 12, 3, k_proto=4, flat_handshake=True)
    assert coal_stub["regime"] == "STUBBORN_MINORITY_COALITION_ANCHOR" and coal_stub["surplus_maj_to_min"] == 3 and coal_stub["surplus_min_to_maj"] == -9
    assert coal_frz["regime"] == "FROZEN_POLARIZATION"
    inh_dogma = eci.gate_organ_inheritance(40, 5, 2, Fraction(1, 4), 100, 1, 2, physical_validation_enabled=False)
    inh_refute = eci.gate_organ_inheritance(40, 5, 2, Fraction(1, 4), 100, 1, 2, physical_validation_enabled=True)
    inh_abort = eci.gate_organ_inheritance(40, 5, 2, Fraction(19, 20), 100, 1, 2, physical_validation_enabled=True)
    assert inh_dogma["action"] == "REJECT_CULTURAL_DOGMA_TRAP" and inh_dogma["p_dogma_star"] == Fraction(7, 57)
    assert inh_refute["action"] == "ADMIT_REFUTABLE_RATCHET" and inh_refute["p_refute_star"] == Fraction(33, 35)
    assert inh_abort["action"] == "ABORT_TO_COLD_START"

    return {
        "l2a_stdlib_imports": l2a_imports,
        "C37_coupled_k_star": [bud_det["k_star_uncoupled"], bud_det["k_star_coupled"]],
        "C38_dev_climb": climb,
        "C39_rg_hysteresis": [rg_fine["selected_l"], rg_coarse["selected_l"]],
        "C40_tool_H_star": str(t_short["h_tool_star"]),
        "C41_drift_thresholds": [str(inh_dogma["p_dogma_star"]), str(inh_refute["p_refute_star"])],
    }


def main() -> int:
    t0 = time.perf_counter()
    res = run_suite()
    out = {"wall_seconds": round(time.perf_counter() - t0, 3), "results": res}
    (HERE / "wave4_guards_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("WAVE4_CONSTRAINT_GUARDS_SUITE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
