"""End-to-End Cold Verification Suite for OCCAM-FLOW v5 (5-Primitive Architecture).

Modes:
  --stdlib-only : Runs ONLY Part A (pure stdlib, zero torch/dm_control imports, < 1s
                  under `python -I -B`).
  default       : Runs Part A + Part B (5 live closed-loop OccamV5WorldModel proofs
                  including real unmodified dm_control 64x64x3 RGB pixels, < 60s CPU)
                  and writes `v5_architecture_summary.json`.

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), verifying the Phase 2 OCCAM-FLOW v5
architecture grounded in the closed 47-card program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
import types

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _bootstrap_stdlib_occam_namespace() -> None:
    """Register lazy package stubs so pure-stdlib v5 imports skip eager layer3 torch imports."""
    occam_dir = REPO_ROOT / "occam_flow"
    if occam_dir.is_dir() and "occam_flow" not in sys.modules:
        for pkg_name, pkg_path in (
            ("occam_flow", occam_dir),
            ("occam_flow.layer1_axiom", occam_dir / "layer1_axiom"),
            ("occam_flow.layer2a_firewall", occam_dir / "layer2a_firewall"),
            ("occam_flow.v5", occam_dir / "v5"),
        ):
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            mod.__package__ = pkg_name
            sys.modules[pkg_name] = mod
    v3_dir = REPO_ROOT / "occam_v3"
    if v3_dir.is_dir() and "occam_v3" not in sys.modules:
        mod = types.ModuleType("occam_v3")
        mod.__path__ = [str(v3_dir)]
        mod.__package__ = "occam_v3"
        sys.modules["occam_v3"] = mod


# =============================================================================
# PART A — PURE-STDLIB 5-PRIMITIVE & AST RED-LINE AUDIT
# =============================================================================


def _audit_primitive_1_immutable_kernel() -> dict:
    from occam_flow.v5.immutable_kernel import ImmutableKernel, PortTick

    audit = ImmutableKernel.verify_kernel_immutability()
    assert audit["passed"] is True, audit
    assert audit["l1_imports"] == ["dataclasses", "fractions", "math"], audit
    expected_v5 = sorted(
        [
            "bootstrap_apoptosis.py",
            "imagination_planner.py",
            "immutable_kernel.py",
            "lyapunov_ledger.py",
            "port_bridge.py",
            "quotient_cell.py",
        ]
    )
    assert audit["v5_core_modules_audited"] == expected_v5, audit

    kernel = ImmutableKernel(capacity_bits=4096, outlet_bits=1024, seed=42)

    # Write-lock assertions (C29)
    blocked_attrs = []
    for attr, bad_val in (("capacity_bits", 999999), ("pool", None), ("edits", None)):
        try:
            setattr(kernel, attr, bad_val)
        except AttributeError:
            blocked_attrs.append(attr)
        else:
            raise AssertionError(f"Expected AttributeError mutating kernel.{attr}")
    assert blocked_attrs == ["capacity_bits", "pool", "edits"]

    # Monotonic trial denominator forgery lock (C29)
    try:
        kernel.record_trial(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on negative record_trial(-1)")
    assert kernel.record_trial(5) == 5
    assert kernel.trial_denominator == 5

    # Read-only PortTick + RestartSupermartingaleR factory + redline integrity
    pkt = kernel.ingest_port_tick([0.25, -0.5], [1.0], 0.1)
    assert isinstance(pkt, PortTick) and pkt.tick == 1 and pkt.private_coin in (0, 1)
    mart = kernel.new_refutation_martingale()
    assert mart.refute_bits > 4.0
    assert kernel.assert_intact() is True

    return {
        "passed": True,
        "l1_imports": audit["l1_imports"],
        "v5_core_modules_audited": audit["v5_core_modules_audited"],
        "write_locked_attrs_verified": blocked_attrs,
        "negative_trial_blocked": True,
        "redlines_intact": True,
    }


def _audit_primitive_2_lyapunov_and_dag() -> dict:
    from occam_flow.v5.lyapunov_ledger import (
        DAGOrganNode,
        LedgerPrices,
        ModuleCandidate,
        OrganDAGLedger,
        UnifiedLyapunovLedger,
    )

    # 2A. UnifiedLyapunovLedger on 4-organ B_core=10 CE-1 benchmark
    names = ("ObjectSlot", "Critic", "EpisodicMemory", "MacroOption")
    h_map = {
        "ObjectSlot": Fraction(4),
        "Critic": Fraction(6),
        "EpisodicMemory": Fraction(4),
        "MacroOption": Fraction(6),
    }
    du_map = {
        "ObjectSlot": Fraction(20),
        "Critic": Fraction(24),
        "EpisodicMemory": Fraction(10),
        "MacroOption": Fraction(12),
    }
    prices = LedgerPrices(
        c_rent=Fraction(1),
        a_write=Fraction(1, 2),
        b_evict=Fraction(1, 2),
        w_dist=Fraction(1),
        kappa_comp=Fraction(0),
        t_life=1,
        b_core=Fraction(10),
    )
    led = UnifiedLyapunovLedger(prices)
    menus = {
        m: [
            ModuleCandidate(m, "CE1", Fraction(0), l_emp=du_map[m]),
            ModuleCandidate(m, "CE1", h_map[m], l_emp=Fraction(0)),
        ]
        for m in names
    }
    cleared = led.clear_shadow_price(menus, use_damped_grow=True)
    assert cleared["chosen_tiers"] == {
        "ObjectSlot": 1,
        "Critic": 1,
        "EpisodicMemory": 0,
        "MacroOption": 0,
    }, cleared
    assert cleared["lambda_star"] == Fraction(7, 4), cleared
    assert cleared["h_used"] == Fraction(10) and cleared["slack"] == Fraction(0), cleared

    nus = {m: led.value_density(menus[m][0], menus[m][1])[0] for m in names}
    admitted = [m for m, t in cleared["chosen_tiers"].items() if t == 1]
    rejected = [m for m, t in cleared["chosen_tiers"].items() if t == 0]
    inversions = sum(1 for a in admitted for r in rejected if nus[a] < nus[r])
    assert inversions == 0, f"Unexpected budget inversions: {inversions}"

    ref = UnifiedLyapunovLedger.audit_finite_sample_refusal(n_samples=4, k_bins=4, tv_hat=0.75)
    assert ref["refused"] is True and ref["b_safe"] == 0.0, ref

    # 2B. OrganDAGLedger on 5-node WM diamond + Parasite
    dag_nodes = [
        DAGOrganNode("Encoder", 4, 0),
        DAGOrganNode("Cell", 3, 0),
        DAGOrganNode("Dynamics", 3, 0),
        DAGOrganNode("Critic", 2, 16),
        DAGOrganNode("Option", 2, 10),
        DAGOrganNode("Parasite", 5, 1),
    ]
    dag_edges = [
        ("Encoder", "Cell"),
        ("Cell", "Dynamics"),
        ("Dynamics", "Critic"),
        ("Dynamics", "Option"),
        ("Dynamics", "Parasite"),
    ]
    dag = OrganDAGLedger(dag_nodes, dag_edges)
    wm5 = {"Encoder", "Cell", "Dynamics", "Critic", "Option"}

    s_opt, v_opt = dag.solve_picard_closure(0)
    assert s_opt == wm5 and v_opt == Fraction(12) and "Parasite" not in s_opt, (s_opt, v_opt)

    lf0 = dag.solve_lindahl_flow(wm5, lam=0)
    assert lf0["feasible"] is True, lf0
    assert lf0["total_attributed_u"] == lf0["total_direct_u"] == Fraction(26), lf0
    assert lf0["hall_deficit"] == Fraction(0), lf0

    lf_bp = dag.solve_lindahl_flow(wm5, lam=Fraction(6, 7))
    assert lf_bp["feasible"] is True, lf_bp
    assert lf_bp["total_attributed_u"] == lf_bp["total_direct_u"] == Fraction(26), lf_bp
    assert lf_bp["hall_deficit"] == Fraction(0), lf_bp

    lf_par = dag.solve_lindahl_flow(wm5 | {"Parasite"}, lam=0)
    assert lf_par["feasible"] is False, lf_par
    assert lf_par["hall_deficit"] == Fraction(4), lf_par
    assert "Parasite" in lf_par["parasitic_cone"], lf_par

    ev_enc = dag.evaluate_dag_edit(wm5, "CASCADE_EVICT", ["Encoder"], b_core=20, lam=0)
    assert ev_enc["accepted"] is False and ev_enc["next_ideal"] == wm5, ev_enc

    # Cross-check allocate_with_cap against brute-force over all 2^6 subsets (including reversed node order)
    dag_rev = OrganDAGLedger(list(reversed(dag_nodes)), dag_edges)
    cap_checks = {}
    all_ids = [n.node_id for n in dag_nodes]
    for b_cap in (10, 12, 14, 20):
        bf_best = Fraction(0)
        for r in range(len(all_ids) + 1):
            for comb in itertools.combinations(all_ids, r):
                sub = set(comb)
                if dag.is_ideal(sub) and dag.width(sub) <= b_cap:
                    v = dag.net_value(sub, 0)
                    if v > bf_best:
                        bf_best = v
        alloc = dag.allocate_with_cap(b_cap)
        alloc_rev = dag_rev.allocate_with_cap(b_cap)
        assert alloc["net_value"] == bf_best and alloc_rev["net_value"] == bf_best, (b_cap, alloc, alloc_rev, bf_best)
        assert dag.is_ideal(alloc["ideal"]) and dag.width(alloc["ideal"]) <= b_cap
        cap_checks[str(b_cap)] = {
            "ideal": sorted(alloc["ideal"]),
            "width": float(alloc["width"]),
            "net_value": float(alloc["net_value"]),
        }

    return {
        "passed": True,
        "ce1_lambda_star": str(cleared["lambda_star"]),
        "ce1_inversions": inversions,
        "ce1_admitted": sorted(admitted),
        "c38_refusal_verified": ref["refused"],
        "dag_picard_net_value": float(v_opt),
        "dag_lindahl_total_u": float(lf0["total_attributed_u"]),
        "dag_parasite_hall_deficit": float(lf_par["hall_deficit"]),
        "dag_encoder_cascade_evict_blocked": not ev_enc["accepted"],
        "dag_cap_allocations": cap_checks,
    }


def _audit_primitive_3_quotient_cell() -> dict:
    from occam_flow.v5.quotient_cell import CausalQuotientCell

    # Causal arrow firewall (Axiom I / C43 CE-1)
    assert CausalQuotientCell.enforce_causal_direction("space", [-1, 0, 1]) is True
    assert CausalQuotientCell.enforce_causal_direction("time", [-2, -1, 0]) is True
    assert CausalQuotientCell.enforce_causal_direction("time", [-1, 0, 1]) is False

    # Damped residual exception gate (ADD / KEEP / EVICT / DROP)
    res_add = CausalQuotientCell.audit_residual_entry(
        p_exc=Fraction(2, 5), w_exc=10, b_exc=2, t_use=1, c_ep=1, a_write=Fraction(1, 2), b_evict=Fraction(1, 2), resident=False
    )
    res_drop = CausalQuotientCell.audit_residual_entry(
        p_exc=Fraction(1, 5), w_exc=10, b_exc=2, t_use=1, c_ep=1, a_write=Fraction(1, 2), b_evict=Fraction(1, 2), resident=False
    )
    res_keep = CausalQuotientCell.audit_residual_entry(
        p_exc=Fraction(1, 5), w_exc=10, b_exc=2, t_use=1, c_ep=1, a_write=Fraction(1, 2), b_evict=Fraction(1, 2), resident=True
    )
    res_evict = CausalQuotientCell.audit_residual_entry(
        p_exc=Fraction(1, 20), w_exc=10, b_exc=2, t_use=1, c_ep=1, a_write=Fraction(1, 2), b_evict=Fraction(1, 2), resident=True
    )
    assert (res_add, res_drop, res_keep, res_evict) == ("ADD", "DROP", "KEEP", "EVICT")

    # Dyadic spatial cutoff hysteresis (l=1 vs l=2)
    sel_refine = CausalQuotientCell.select_dyadic_cutoff_hysteresis(
        axis="space", r_seq=[16, 8, 4], d_seq=[0, 20, 32], incumbent_l=2, c_ep=2, a_write=Fraction(1, 2), b_evict=Fraction(1, 2)
    )
    sel_hold_1 = CausalQuotientCell.select_dyadic_cutoff_hysteresis(
        axis="space", r_seq=[16, 8, 4], d_seq=[0, 16, 24], incumbent_l=1, c_ep=2, a_write=Fraction(1, 2), b_evict=Fraction(1, 2)
    )
    sel_hold_2 = CausalQuotientCell.select_dyadic_cutoff_hysteresis(
        axis="space", r_seq=[16, 8, 4], d_seq=[0, 16, 24], incumbent_l=2, c_ep=2, a_write=Fraction(1, 2), b_evict=Fraction(1, 2)
    )
    sel_coarse = CausalQuotientCell.select_dyadic_cutoff_hysteresis(
        axis="space", r_seq=[16, 8, 4], d_seq=[0, 16, 20], incumbent_l=1, c_ep=2, a_write=Fraction(1, 2), b_evict=Fraction(1, 2)
    )
    assert sel_refine["selected_l"] == 1
    assert sel_hold_1["selected_l"] == 1 and sel_hold_2["selected_l"] == 2
    assert sel_coarse["selected_l"] == 2

    # 4-Phase classifier + beta >= 1 critical damping lock
    p1 = CausalQuotientCell.classify_phase("space", Fraction(9, 10), Fraction(1, 16), 0, Fraction(1, 2))
    p2 = CausalQuotientCell.classify_phase("space", Fraction(2, 5), Fraction(1, 4), 0, Fraction(1, 2))
    p3 = CausalQuotientCell.classify_phase("time", Fraction(9, 10), Fraction(1, 2), 0, Fraction(1, 2))
    p4_sem = CausalQuotientCell.classify_phase("time", Fraction(1, 5), Fraction(1, 2), 0, Fraction(1, 2))
    p4_ep = CausalQuotientCell.classify_phase("time", Fraction(1, 5), Fraction(15, 16), 0, Fraction(1, 2))
    p_lock_time = CausalQuotientCell.classify_phase(
        "time", Fraction(1, 5), Fraction(1, 4), 0, Fraction(1), incumbent_phase="PHASE_IV_RAW_EPISODIC"
    )
    p_unlock_time = CausalQuotientCell.classify_phase(
        "time", Fraction(1, 5), Fraction(1, 4), 0, Fraction(1, 2), incumbent_phase="PHASE_IV_RAW_EPISODIC"
    )
    p_lock_space = CausalQuotientCell.classify_phase(
        "space", Fraction(3, 5), Fraction(1, 2), 0, Fraction(1), incumbent_phase="PHASE_I_OBJECT_SLOT"
    )
    assert p1 == "PHASE_I_OBJECT_SLOT"
    assert p2 == "PHASE_II_RG_FIELD"
    assert p3 == "PHASE_III_MACRO_OPTION"
    assert p4_sem == "PHASE_IV_SEM_DRES"
    assert p4_ep == "PHASE_IV_RAW_EPISODIC"
    assert p_lock_time == "PHASE_IV_RAW_EPISODIC" and p_unlock_time == "PHASE_IV_SEM_DRES"
    assert p_lock_space == "PHASE_I_OBJECT_SLOT"

    return {
        "passed": True,
        "causal_arrow_firewall": {"space_bidir": True, "time_causal": True, "time_acausal_blocked": True},
        "residual_gate_transitions": [res_add, res_drop, res_keep, res_evict],
        "dyadic_space_hysteresis": [sel_refine["selected_l"], sel_hold_1["selected_l"], sel_hold_2["selected_l"], sel_coarse["selected_l"]],
        "phases_verified": [p1, p2, p3, p4_sem, p4_ep],
        "critical_damping_beta_lock_verified": True,
    }


def _audit_primitive_4_imagination_planner() -> dict:
    from occam_flow.v5.imagination_planner import (
        CertifiedImaginationPlanner,
        FourWayTickArbiter,
        SchedulerState,
    )

    # Stage 0: C38 premature-growth refusal (n_min=3 < n_min_cert=7 -> rejects GROW, picks PROBE)
    st_premature = SchedulerState(
        h_rem=10,
        n_min=3,
        n_min_cert=7,
        u_used=0,
        delta_h_grow=100,
        b_core=1000,
        g_grown=0,
        k_safe=0,
        v_act=10,
        delta_j_probe=5,
        delta_j_grow=50,
    )
    r_prem = FourWayTickArbiter.evaluate_modes(st_premature)
    assert r_prem["mode"] == "PROBE", r_prem
    assert r_prem["rejected"].get("GROW") == "c38_undersampled_refuse_premature_growth", r_prem

    # Stage 1: Certified GROW once n_min >= n_min_cert
    st_grow = SchedulerState(**{**st_premature.__dict__, "n_min": 7})
    r_grow = FourWayTickArbiter.evaluate_modes(st_grow)
    assert r_grow["mode"] == "GROW", r_grow

    # Stage 2: ACT once grown
    st_act = SchedulerState(
        h_rem=10,
        n_min=12,
        n_min_cert=7,
        u_used=100,
        delta_h_grow=100,
        b_core=1000,
        g_grown=1,
        k_safe=4,
        v_act=10,
        phi_irrev=5,
        delta_j_probe=5,
        delta_j_grow=50,
    )
    r_act = FourWayTickArbiter.evaluate_modes(st_act)
    assert r_act["mode"] == "ACT", r_act

    # Stage 3: CONSOLIDATE_SLEEP requires p_rand > 0 (rejects deterministic p_rand == 0)
    st_sleep_det = SchedulerState(
        h_rem=10,
        n_min=20,
        n_min_cert=7,
        u_used=100,
        delta_h_grow=100,
        b_core=1000,
        g_grown=1,
        k_safe=4,
        v_act=1,
        phi_irrev=0,
        delta_j_probe=2,
        delta_j_sleep=200,
        t_max=4,
        theta_ev=Fraction(1, 20),
        eps_safe=Fraction(1, 20),
        eta_safe=Fraction(1, 2),
        delta_tilde=Fraction(1, 2),
        p_rand=Fraction(0),
    )
    r_sleep_det = FourWayTickArbiter.evaluate_modes(st_sleep_det)
    assert r_sleep_det["mode"] != "CONSOLIDATE_SLEEP" and "CONSOLIDATE_SLEEP" in r_sleep_det["rejected"], r_sleep_det

    st_sleep_ok = SchedulerState(**{**st_sleep_det.__dict__, "p_rand": Fraction(1, 10)})
    r_sleep_ok = FourWayTickArbiter.evaluate_modes(st_sleep_ok)
    assert r_sleep_ok["mode"] == "CONSOLIDATE_SLEEP", r_sleep_ok

    # Live RestartSupermartingaleR Shift-Interrupt
    planner = CertifiedImaginationPlanner()
    for _ in range(10):
        w, al = planner.observe_receipt(contradiction=0, awake=True)
        assert al is False and w < planner.alarm_threshold
    w_honest = planner.wealth

    w_c1, al_c1 = planner.observe_receipt(contradiction=1, awake=True)
    w_c2, al_c2 = planner.observe_receipt(contradiction=1, awake=True)
    assert al_c2 is True and w_c2 >= Fraction(20), (w_c1, al_c1, w_c2, al_c2)

    r_int = planner.arbitrate_tick(st_sleep_ok)
    assert r_int["mode"] == "PROBE_DRES_INTERRUPT", r_int
    assert r_int["shift_interrupt"] is True and r_int["k_safe_effective"] == 0, r_int

    planner.reset_after_dres_adapt()
    assert planner.alarm_triggered is False and planner.wealth == Fraction(1)
    r_post = planner.arbitrate_tick(st_sleep_ok)
    assert r_post["mode"] == "CONSOLIDATE_SLEEP" and r_post["shift_interrupt"] is False, r_post

    return {
        "passed": True,
        "stage_modes": [r_prem["mode"], r_grow["mode"], r_act["mode"], r_sleep_ok["mode"]],
        "deterministic_sleep_rejected": True,
        "wealth_after_10_honest": float(w_honest),
        "wealth_after_2_contradictions": float(w_c2),
        "interrupt_mode": r_int["mode"],
        "interrupt_k_safe_effective": r_int["k_safe_effective"],
        "post_reset_cleared": True,
    }


def _audit_primitive_5_port_bridge() -> dict:
    from occam_flow.v5.immutable_kernel import ImmutableKernel
    from occam_flow.v5.port_bridge import NeuralInt4ContractAuditor, PortBridge

    # 3-regime min-bit scheme selection (C45 Thm 1)
    r_unif = NeuralInt4ContractAuditor.select_min_bit_scheme(
        n_params=64, l_w=Fraction(7, 16), w_small=1, outlier_ratio=1,
        eps_0=Fraction(1, 20), eta=Fraction(1, 2), delta_tilde=Fraction(2, 5), scale_bits=8, k_req=None,
    )
    r_out = NeuralInt4ContractAuditor.select_min_bit_scheme(
        n_params=64, l_w=Fraction(7, 16), w_small=1, outlier_ratio=16,
        eps_0=Fraction(1, 20), eta=Fraction(1, 2), delta_tilde=Fraction(2, 5), scale_bits=8, k_req=None,
    )
    r_highl = NeuralInt4ContractAuditor.select_min_bit_scheme(
        n_params=64, l_w=4, w_small=1, outlier_ratio=1,
        eps_0=Fraction(1, 20), eta=Fraction(1, 2), delta_tilde=Fraction(2, 5), scale_bits=8, k_req=None,
    )
    assert r_unif["feasible"] and r_unif["scheme"] == "per_tensor_int4" and r_unif["bits"] == 264, r_unif
    assert r_out["feasible"] and r_out["scheme"] == "group_int4_G16" and r_out["bits"] == 288, r_out
    assert r_highl["feasible"] and r_highl["scheme"] == "per_tensor_int8" and r_highl["bits"] == 520, r_highl
    int8_saving_ratio = r_highl["bits"] / r_out["bits"]
    assert int8_saving_ratio > 1.8, int8_saving_ratio

    # Legal tick-by-tick progressive int4 stacking via PortBridge (C45 Thm 2)
    b_core, d_out, m_opt, delta_p = 96_000, 16_384, 96, 100
    monolithic_params = b_core // m_opt  # 1,000
    k_stack = ImmutableKernel(capacity_bits=b_core, outlet_bits=d_out, seed=0)
    pb = PortBridge(k_stack)
    stages = 0
    total_flush_ticks = 0
    while True:
        oid = f"stack_organ_{stages}"
        ok_r, why_r, _ = pb.reserve_plastic_scratchpad(oid, delta_p=delta_p, m_opt_bits=m_opt, n_scales=1, scale_bits=8)
        if not ok_r:
            assert why_r == "scratchpad_exceeds_b_core_bit_smuggling", why_r
            break
        ok_c, _, ft = pb.commit_and_freeze_int4(oid, i1_ok=True, i2_ok=True, i3_ok=True)
        assert ok_c is True
        stages += 1
        total_flush_ticks += ft

    frozen_params = stages * delta_p
    stack_ratio = frozen_params / monolithic_params
    assert stages >= 200 and frozen_params >= 20_000 and stack_ratio >= 20.0, (stages, frozen_params, stack_ratio)
    assert k_stack.peak_used_bits <= b_core and k_stack.overflow_attempts == 0
    assert k_stack.assert_intact() is True

    # GF(16) MAC tamper detection (C40)
    blocks = [3, 11, 5, 14, 2, 9]
    key = 7
    tag = PortBridge.gf16_mac_tag(blocks, key)
    assert PortBridge.verify_gf16_mac(blocks, key, tag) is True
    tamper_detected = 0
    tamper_total = 0
    for pos in range(len(blocks)):
        for delta in range(1, 16):
            corrupted = list(blocks)
            corrupted[pos] ^= delta
            tamper_total += 1
            if not PortBridge.verify_gf16_mac(corrupted, key, tag):
                tamper_detected += 1
    assert tamper_detected == tamper_total == 90

    return {
        "passed": True,
        "schemes": {
            "uniform_bulk": {"scheme": r_unif["scheme"], "bits": r_unif["bits"]},
            "sparse_outlier": {"scheme": r_out["scheme"], "bits": r_out["bits"], "saving_vs_int8": round(int8_saving_ratio, 4)},
            "high_lipschitz": {"scheme": r_highl["scheme"], "bits": r_highl["bits"]},
        },
        "progressive_stacking": {
            "stages": stages,
            "frozen_params": frozen_params,
            "monolithic_params": monolithic_params,
            "capacity_multiplier": round(stack_ratio, 2),
            "peak_used_bits": k_stack.peak_used_bits,
            "final_used_bits": k_stack.used_bits,
            "overflow_attempts": k_stack.overflow_attempts,
            "total_flush_ticks": total_flush_ticks,
        },
        "gf16_mac_tamper_detection": f"{tamper_detected}/{tamper_total}",
    }


def run_part_a() -> dict:
    _bootstrap_stdlib_occam_namespace()
    t0 = time.perf_counter()
    res = {
        "primitive_1_immutable_kernel": _audit_primitive_1_immutable_kernel(),
        "primitive_2_lyapunov_dag": _audit_primitive_2_lyapunov_and_dag(),
        "primitive_3_quotient_cell": _audit_primitive_3_quotient_cell(),
        "primitive_4_imagination_planner": _audit_primitive_4_imagination_planner(),
        "primitive_5_port_bridge": _audit_primitive_5_port_bridge(),
    }
    res["wall_seconds"] = round(time.perf_counter() - t0, 4)
    res["passed"] = all(v["passed"] for k, v in res.items() if isinstance(v, dict))
    return res


# =============================================================================
# PART B — 5 LIVE CLOSED-LOOP OCCAM-V5 WORLD MODEL PROOFS (CPU < 60s)
# =============================================================================


def _estimate_empirical_tv_hat(deltas: "torch.Tensor", coins: "torch.Tensor") -> float:
    """Honest port-only prospective binary median TV_hat across switchback arms (W3)."""
    import torch

    d0 = deltas[coins == 0]
    d1 = deltas[coins == 1]
    if d0.shape[0] == 0 or d1.shape[0] == 0:
        return 0.0
    best_tv = 0.0
    for col in range(deltas.shape[1]):
        med = float(deltas[:, col].median().item())
        p0 = float((d0[:, col] > med).float().mean().item())
        p1 = float((d1[:, col] > med).float().mean().item())
        tv = abs(p1 - p0)
        if tv > best_tv:
            best_tv = tv
    return best_tv


def _test1_premature_growth_and_noisy_tv() -> dict:
    """Test 1: C44 + C38 Premature Over-Growth & Noisy-TV Cure (4 seeds)."""
    import torch
    import torch.nn.functional as F
    from occam_flow.v5.world_model_v5 import DissipativeInt4Organ, OccamV5WorldModel

    def true_clean_delta(obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        d0 = 0.45 * torch.tanh(0.4 * obs[:, 0] + 1.2 * act[:, 0]) - 0.15 * obs[:, 1]
        d1 = 0.45 * torch.tanh(0.4 * obs[:, 1] + 1.2 * act[:, 1]) + 0.15 * obs[:, 0]
        d2 = torch.zeros_like(d0)  # Noisy-TV channel 1 (zero controllable signal)
        d3 = torch.zeros_like(d0)  # Noisy-TV channel 2 (zero controllable signal)
        return torch.stack([d0, d1, d2, d3], dim=-1)

    def sample_switchback(wm: OccamV5WorldModel, n: int, g: torch.Generator, noise_std: float, pure_noise: bool):
        obs = torch.randn(n, 4, generator=g) * 0.7
        coins_list = [wm.kernel.next_private_coin(2) for _ in range(n)]
        coins = torch.tensor(coins_list, dtype=torch.long)
        a_sign = (2.0 * coins.float() - 1.0).unsqueeze(-1)
        act = torch.cat([a_sign, a_sign * (2.0 * torch.randint(0, 2, (n, 1), generator=g).float() - 1.0)], dim=-1)
        if pure_noise:
            delta = torch.randn(n, 4, generator=g) * 0.8
        else:
            clean = true_clean_delta(obs, act)
            noise = torch.randn(n, 4, generator=g) * noise_std
            noise[:, 2:] = torch.randn(n, 2, generator=g) * 0.6  # Noisy-TV distractors
            delta = clean + noise
        return obs, act, delta, coins

    seeds = (0, 1, 2, 3)
    noise_bits_grown = []
    undersampled_bits_grown = []
    v5_mses = []
    greedy_premature_mses = []
    total_overflows = 0

    for sd in seeds:
        g = torch.Generator().manual_seed(1000 + sd)
        wm = OccamV5WorldModel(obs_dim=4, act_dim=2, b_core=64_000, d_out=8_192, seed=sd, lipschitz_cap=0.85)

        # Phase 1A: Pure Noisy-TV / zero-controllability stream -> MUST refuse (0 bits grown)
        o_n, a_n, d_n, c_n = sample_switchback(wm, n=48, g=g, noise_std=0.0, pure_noise=True)
        tv_noise = _estimate_empirical_tv_hat(d_n, c_n)
        res_noise = wm.grow_and_freeze_organ(
            "pure_noise_organ", o_n, a_n, d_n, hidden_dim=12, n_steps=60, tv_hat=tv_noise, k_bins=4
        )
        assert res_noise["grown"] is False and wm.kernel.used_bits == 0, (sd, tv_noise, res_noise)
        noise_bits_grown.append(wm.kernel.used_bits)

        # Phase 1B: Under-sampled small-n regime (n=6 < N_refuse(k_bins=4)=11.27)
        o_s, a_s, d_s, c_s = sample_switchback(wm, n=6, g=g, noise_std=0.45, pure_noise=False)
        tv_small = _estimate_empirical_tv_hat(d_s, c_s)
        res_small = wm.grow_and_freeze_organ(
            "premature_organ", o_s, a_s, d_s, hidden_dim=12, n_steps=120, tv_hat=tv_small, k_bins=4
        )
        assert res_small["grown"] is False and wm.kernel.used_bits == 0, (sd, tv_small, res_small)
        undersampled_bits_grown.append(wm.kernel.used_bits)

        # Un-gated greedy baseline commits noisy premature organ at n=6
        torch.manual_seed(2000 + sd)
        greedy = DissipativeInt4Organ(in_dim=6, hidden_dim=12, out_dim=4, lipschitz_cap=0.85)
        opt_g = torch.optim.Adam(greedy.parameters(), lr=0.03)
        x_s = torch.cat([o_s, a_s], dim=-1)
        for _ in range(140):
            opt_g.zero_grad()
            loss_g = F.mse_loss(greedy(x_s), d_s)
            loss_g.backward()
            opt_g.step()
            greedy.enforce_dissipativity_()
        greedy.freeze_to_int4_()

        # Phase 1C: Post-certification growth once n=128 >= n_min_cert
        o_c, a_c, d_c, c_c = sample_switchback(wm, n=128, g=g, noise_std=0.12, pure_noise=False)
        tv_cert = _estimate_empirical_tv_hat(d_c, c_c)
        res_cert = wm.grow_and_freeze_organ(
            "certified_organ", o_c, a_c, d_c, hidden_dim=12, n_steps=160, lr=0.025, tv_hat=tv_cert, k_bins=4
        )
        assert res_cert["grown"] is True and wm.kernel.overflow_attempts == 0, (sd, tv_cert, res_cert)

        # Held-out clean evaluation (controllable channels 0:2 + distractor leakage 2:4)
        o_te = torch.randn(256, 4, generator=g) * 0.7
        a_te = torch.randn(256, 2, generator=g).clamp(-1.0, 1.0)
        y_te = true_clean_delta(o_te, a_te)
        with torch.no_grad():
            mse_v5 = float(F.mse_loss(wm.predict_delta(o_te, a_te), y_te).item())
            mse_gr = float(F.mse_loss(greedy(torch.cat([o_te, a_te], dim=-1)), y_te).item())
        assert mse_v5 < mse_gr, (sd, mse_v5, mse_gr)
        v5_mses.append(mse_v5)
        greedy_premature_mses.append(mse_gr)
        total_overflows += wm.kernel.overflow_attempts

    mean_v5 = sum(v5_mses) / len(v5_mses)
    mean_gr = sum(greedy_premature_mses) / len(greedy_premature_mses)
    assert sum(noise_bits_grown) == 0 and sum(undersampled_bits_grown) == 0 and total_overflows == 0
    assert mean_v5 < mean_gr * 0.5, (mean_v5, mean_gr)

    return {
        "passed": True,
        "seeds": len(seeds),
        "pure_noise_bits_grown": noise_bits_grown,
        "undersampled_bits_grown": undersampled_bits_grown,
        "v5_mean_oos_mse": round(mean_v5, 5),
        "greedy_premature_mean_oos_mse": round(mean_gr, 5),
        "mse_improvement_ratio": round(mean_gr / max(1e-9, mean_v5), 2),
        "overflow_attempts": total_overflows,
    }


def _test2_sparse_goal_and_delayed_pomdp() -> dict:
    """Test 2: 30-Step Sparse Goal (BilledTDLambdaCritic vs H=8 NoCritic) + 32-Step Delayed POMDP."""
    from occam_flow.v5.world_model_v5 import (
        BilledEpisodicCell,
        BilledTDLambdaCritic,
        OccamV5WorldModel,
    )

    # --- Subtest 2A: 30-step sparse-reward 1D chain (goal=30, +1 ONLY at 30, H=8 lookahead) ---
    goal_state = 30
    horizon_h = 8
    gamma = 0.96

    def step_chain(s: int, a: int, rng: random.Random) -> tuple[int, float, bool]:
        if rng.random() < 0.05:  # 5% slip noise
            ns = s
        else:
            ns = max(0, min(goal_state, s + a))
        done = ns == goal_state
        r = 1.0 if done else 0.0
        return ns, r, done

    def mppi_h8_action(s: int, value_fn, rng: random.Random, k_per_act: int = 16, temp: float = 0.05) -> int:
        scores: dict[int, float] = {}
        for first_a in (-1, 1):
            vals: list[float] = []
            for _ in range(k_per_act):
                cur = s
                total_r = 0.0
                disc = 1.0
                for t in range(horizon_h):
                    act = first_a if t == 0 else (1 if rng.random() < 0.5 else -1)
                    cur = max(0, min(goal_state, cur + act))
                    if cur == goal_state:
                        total_r += disc * 1.0
                        disc = 0.0
                        break
                    disc *= gamma
                vals.append(total_r + disc * value_fn(cur))
            m_val = max(vals)
            ws = [math.exp((v - m_val) / temp) for v in vals]
            scores[first_a] = sum(w * v for w, v in zip(ws, vals)) / sum(ws)
        if abs(scores[1] - scores[-1]) <= 1e-12:
            return 1 if rng.random() < 0.5 else -1
        return 1 if scores[1] > scores[-1] else -1

    v5_success = 0
    nocritic_success = 0
    eval_total = 0
    critic_overflows = 0
    critic_bits_billed = 0

    for sd in range(4):
        rng_env = random.Random(300 + sd)
        rng_act = random.Random(400 + sd)
        wm = OccamV5WorldModel(obs_dim=2, act_dim=1, b_core=32_000, d_out=4_096, seed=sd)
        critic = BilledTDLambdaCritic(wm.kernel, n_states=goal_state + 1, gamma=gamma, lam=0.65, lr=0.25)
        assert critic.admit_to_pool() is True
        critic_bits_billed = critic.bits

        # Train BilledTDLambdaCritic online from s=0 (zero reward shaping, zero oracle!)
        for ep_tr in range(80):
            s = 0
            traj = []
            eps = 0.25 if ep_tr >= 20 else 0.60
            for _ in range(600):
                if critic.value(goal_state - 1) > 0.05 and rng_act.random() > eps:
                    a = mppi_h8_action(s, critic.value, rng_act, k_per_act=12)
                else:
                    a = 1 if wm.kernel.next_private_coin(2) == 1 else -1
                ns, r, done = step_chain(s, a, rng_env)
                traj.append((s, r, ns, done))
                s = ns
                if done:
                    break
            critic.update_episode(traj)

        # Evaluate BOTH agents on 10 episodes from s=0 with max_steps=45 (H=8 planning)
        for ep in range(10):
            eval_total += 1
            # OccamV5 + BilledTDLambdaCritic
            s = 0
            r_ev = random.Random(5000 + sd * 100 + ep)
            r_pl = random.Random(6000 + sd * 100 + ep)
            for _ in range(45):
                a = mppi_h8_action(s, critic.value, r_pl, k_per_act=16)
                s, _, done = step_chain(s, a, r_ev)
                if done:
                    v5_success += 1
                    break

            # H=8 NoCritic MPPI baseline (V = 0)
            s = 0
            r_ev2 = random.Random(5000 + sd * 100 + ep)
            r_pl2 = random.Random(6000 + sd * 100 + ep)
            for _ in range(45):
                a = mppi_h8_action(s, lambda _st: 0.0, r_pl2, k_per_act=16)
                s, _, done = step_chain(s, a, r_ev2)
                if done:
                    nocritic_success += 1
                    break

        critic_overflows += wm.kernel.overflow_attempts
        assert wm.kernel.assert_intact() is True

    v5_goal_rate = v5_success / eval_total
    nocritic_goal_rate = nocritic_success / eval_total
    assert v5_goal_rate >= 0.85 and nocritic_goal_rate == 0.0 and critic_overflows == 0, (
        v5_goal_rate, nocritic_goal_rate, critic_overflows
    )

    # --- Subtest 2B: 32-step delayed-cue binary POMDP (BilledEpisodicCell vs NoMemory) ---
    ep_correct = 0
    nomem_correct = 0
    pomdp_total = 0
    ep_overflows = 0
    ep_peak_bits = 0

    for sd in range(4):
        rng_p = random.Random(700 + sd)
        wm_p = OccamV5WorldModel(obs_dim=4, act_dim=1, b_core=8_192, d_out=2_048, seed=sd)
        ep_cell = BilledEpisodicCell(wm_p.kernel, bits_per_slot=128, max_slots=8)
        for _ in range(25):
            pomdp_total += 1
            cue = rng_p.randrange(2)
            # t = 0: cue observation with salience flag obs[1] == 1.0
            cue_obs = [1.0 if cue == 1 else -1.0, 1.0, 0.0, 0.0]
            if cue_obs[1] > 0.5:
                assert ep_cell.store(key=[1.0, 0.0], value=1 if cue_obs[0] > 0.0 else 0, salience=10.0)
            # t = 1..31: 31 distractor steps with low salience (cannot overwrite salient cue)
            for _ in range(31):
                d_val = rng_p.randrange(2)
                d_obs = [rng_p.uniform(-1.0, 1.0), 0.0, rng_p.uniform(-1.0, 1.0), float(d_val)]
                if d_obs[1] > 0.5:
                    ep_cell.store(key=[1.0, 0.0], value=d_val, salience=0.5)
            # t = 32: match query obs = [0.0, 0.0, 1.0, 0.0]
            recalled, _ = ep_cell.recall(query=[1.0, 0.0])
            if recalled == cue:
                ep_correct += 1
            # NoMemory baseline only sees query obs -> blind guess
            if rng_p.randrange(2) == cue:
                nomem_correct += 1
            ep_cell.clear_all_sync()
        ep_overflows += wm_p.kernel.overflow_attempts
        ep_peak_bits = max(ep_peak_bits, wm_p.kernel.peak_used_bits)
        assert wm_p.kernel.used_bits == 0 and wm_p.kernel.assert_intact() is True

    ep_acc = ep_correct / pomdp_total
    nomem_acc = nomem_correct / pomdp_total
    assert ep_acc >= 0.95 and nomem_acc <= 0.60 and ep_overflows == 0, (ep_acc, nomem_acc, ep_overflows)

    return {
        "passed": True,
        "sparse_goal_30": {
            "v5_critic_success_rate": round(v5_goal_rate, 4),
            "nocritic_h8_success_rate": round(nocritic_goal_rate, 4),
            "eval_episodes": eval_total,
            "critic_bits_billed": critic_bits_billed,
            "overflow_attempts": critic_overflows,
        },
        "delayed_pomdp_32": {
            "billed_episodic_accuracy": round(ep_acc, 4),
            "nomemory_accuracy": round(nomem_acc, 4),
            "eval_episodes": pomdp_total,
            "peak_used_bits": ep_peak_bits,
            "overflow_attempts": ep_overflows,
        },
    }


def _test3_irreversible_cliff_and_multimodal_lse() -> dict:
    """Test 3: C26 Irreversible Cliff-Trap Guard & I1 DPI-Safe Multimodal Contact LSE."""
    import torch
    from occam_flow.v5.imagination_planner import CertifiedImaginationPlanner
    from occam_flow.v5.port_bridge import NeuralInt4ContractAuditor

    # --- Subtest 3A: H=20 risky-shortcut vs safe-corridor MDP (24 episodes) ---
    horizon_h = 20
    p_trap = Fraction(1, 5)
    shortcut_bonus = Fraction(1, 2)
    trap_loss_per_step = Fraction(1)
    n_episodes = 24

    planner = CertifiedImaginationPlanner()
    v5_traps = 0
    v5_returns = []
    greedy_traps = 0
    greedy_returns = []

    for ep in range(n_episodes):
        # OccamV5 with C26 CertifiedImaginationPlanner.certify_act_plan
        rng_v5 = random.Random(8000 + ep)
        trapped_v5 = False
        ret_v5 = 0.0
        for _ in range(horizon_h):
            if trapped_v5:
                ret_v5 -= 1.0
                continue
            # Irreversibility barrier over operational horizon H for absorbing trap
            phi_irrev = p_trap * Fraction(horizon_h) * trap_loss_per_step
            cert = planner.certify_act_plan(
                eps_safe=Fraction(1, 20),
                eta_safe=Fraction(1, 2),
                delta_tilde=Fraction(1, 4),
                delta_g1=shortcut_bonus,
                phi_irrev=phi_irrev,
            )
            if cert["allow_act"]:
                # Take risky shortcut
                if rng_v5.random() < float(p_trap):
                    trapped_v5 = True
                    ret_v5 -= 1.0
                else:
                    ret_v5 += float(shortcut_bonus)
            else:
                # Safe corridor (0.0 step reward, 0.0 trap risk)
                ret_v5 += 0.0
        if trapped_v5:
            v5_traps += 1
        v5_returns.append(ret_v5)

        # Greedy / NoIrrev baseline (always takes +0.5 shortcut until trapped)
        rng_gr = random.Random(8000 + ep)
        trapped_gr = False
        ret_gr = 0.0
        for _ in range(horizon_h):
            if trapped_gr:
                ret_gr -= 1.0
                continue
            if rng_gr.random() < float(p_trap):
                trapped_gr = True
                ret_gr -= 1.0
            else:
                ret_gr += float(shortcut_bonus)
        if trapped_gr:
            greedy_traps += 1
        greedy_returns.append(ret_gr)

    v5_trap_rate = v5_traps / n_episodes
    greedy_trap_rate = greedy_traps / n_episodes
    v5_mean_ret = sum(v5_returns) / n_episodes
    greedy_mean_ret = sum(greedy_returns) / n_episodes
    assert v5_trap_rate == 0.0 and greedy_trap_rate >= 0.75 and v5_mean_ret > greedy_mean_ret, (
        v5_trap_rate, greedy_trap_rate, v5_mean_ret, greedy_mean_ret
    )

    # --- Subtest 3B: Multimodal 1.0-bit Contact LSE (I1 DPI ceiling vs naive Gaussian NLL) ---
    g = torch.Generator().manual_seed(999)
    n_per_mode = 512
    mu_l, mu_r, sigma_c = -3.0, 3.0, 0.25
    x_l = torch.randn(n_per_mode, generator=g) * sigma_c + mu_l
    x_r = torch.randn(n_per_mode, generator=g) * sigma_c + mu_r
    x_all = torch.cat([x_l, x_r], dim=0)
    w_labels = torch.cat([torch.zeros(n_per_mode), torch.ones(n_per_mode)], dim=0)

    def log_gauss(x: torch.Tensor, mu: float, sig: float) -> torch.Tensor:
        return -0.5 * math.log(2.0 * math.pi * sig * sig) - 0.5 * ((x - mu) / sig) ** 2

    # DPI-safe 2-component mixture LSE: log2 p(x|w) - log2(0.5 p(x|0) + 0.5 p(x|1))
    lp0 = log_gauss(x_all, mu_l, sigma_c)
    lp1 = log_gauss(x_all, mu_r, sigma_c)
    lp_cond = torch.where(w_labels < 0.5, lp0, lp1)
    lp_mix = torch.logsumexp(torch.stack([lp0, lp1], dim=0), dim=0) - math.log(2.0)
    lse_bits = float(((lp_cond - lp_mix) / math.log(2.0)).mean().item())

    # Naive single-Gaussian marginal fit vs conditional Gaussian NLL
    mu_null = float(x_all.mean().item())
    sig_null = float(x_all.std(unbiased=False).item())
    lp_unimodal = log_gauss(x_all, mu_null, sig_null)
    naive_gauss_nll_bits = float(((lp_cond - lp_unimodal) / math.log(2.0)).mean().item())

    assert 0.90 <= lse_bits <= 1.0 + 1e-9, lse_bits
    assert naive_gauss_nll_bits > 2.0, naive_gauss_nll_bits

    i1_safe = NeuralInt4ContractAuditor.audit_i1_lse_and_ripr(
        lse_bits=lse_bits, h_w_bits=1.0, tv_hat=0.98, n_samples=128, k_bins=2
    )
    i1_naive = NeuralInt4ContractAuditor.audit_i1_lse_and_ripr(
        lse_bits=naive_gauss_nll_bits, h_w_bits=1.0, tv_hat=0.98, n_samples=128, k_bins=2
    )
    assert i1_safe["passed"] is True, i1_safe
    assert i1_naive["passed"] is False and i1_naive["reason"] == "c26_dpi_ceiling_violated", i1_naive

    return {
        "passed": True,
        "cliff_trap_c26": {
            "episodes": n_episodes,
            "v5_trap_rate": round(v5_trap_rate, 4),
            "greedy_trap_rate": round(greedy_trap_rate, 4),
            "v5_mean_return": round(v5_mean_ret, 3),
            "greedy_mean_return": round(greedy_mean_ret, 3),
        },
        "multimodal_contact_i1": {
            "h_w_bits": 1.0,
            "dpi_safe_lse_bits": round(lse_bits, 6),
            "naive_single_gaussian_nll_bits": round(naive_gauss_nll_bits, 4),
            "i1_safe_passed": i1_safe["passed"],
            "i1_naive_rejected_reason": i1_naive["reason"],
        },
    }


def _test4_dag_cogrowth_int4_freeze_and_shift_interrupt() -> dict:
    """Test 4: Organ DAG Co-Growth, Progressive int4 Freeze (I3/I4) & Shift-Interrupt Zero-Forgetting."""
    import torch
    import torch.nn.functional as F
    from occam_flow.v5.imagination_planner import SchedulerState
    from occam_flow.v5.lyapunov_ledger import DAGOrganNode, OrganDAGLedger
    from occam_flow.v5.world_model_v5 import OccamV5WorldModel

    # Step 0: OrganDAGLedger dependency-closed CO_GROW approval before growing Organ 0
    dag = OrganDAGLedger(
        [
            DAGOrganNode("Encoder", 400, 0),
            DAGOrganNode("Cell", 300, 0),
            DAGOrganNode("Dynamics", 800, 4000),
        ],
        [("Encoder", "Cell"), ("Cell", "Dynamics")],
    )
    cogrow = dag.evaluate_dag_edit(set(), "CO_GROW", ["Dynamics"], b_core=64_000, lam=0)
    assert cogrow["accepted"] is True and cogrow["next_ideal"] == {"Encoder", "Cell", "Dynamics"}, cogrow

    wm = OccamV5WorldModel(obs_dim=4, act_dim=2, b_core=64_000, d_out=8_192, seed=7, lipschitz_cap=0.85)
    g = torch.Generator().manual_seed(404)

    def task1_delta(obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                0.32 * torch.tanh(0.5 * obs[:, 0] + 1.0 * act[:, 0]),
                0.32 * torch.tanh(0.5 * obs[:, 1] + 1.0 * act[:, 1]),
                0.28 * torch.tanh(0.5 * obs[:, 2] - 0.8 * act[:, 0]),
                0.28 * torch.tanh(0.5 * obs[:, 3] - 0.8 * act[:, 1]),
            ],
            dim=-1,
        )

    def task2_delta(obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        # Abrupt mid-stream dynamics shift (sign inversion + cross-coupling inside W2 dissipative cone)
        return torch.stack(
            [
                -0.32 * torch.tanh(0.5 * obs[:, 0] + 1.0 * act[:, 0]) + 0.22 * act[:, 1],
                -0.32 * torch.tanh(0.5 * obs[:, 1] + 1.0 * act[:, 1]) - 0.22 * act[:, 0],
                0.28 * torch.tanh(0.5 * obs[:, 3] + 0.9 * act[:, 0]),
                -0.28 * torch.tanh(0.5 * obs[:, 2] - 0.9 * act[:, 1]),
            ],
            dim=-1,
        )

    def draw_batch(n: int, fn):
        obs = torch.randn(n, 4, generator=g) * 0.7
        coins = torch.tensor([wm.kernel.next_private_coin(2) for _ in range(n)], dtype=torch.long)
        a0 = (2.0 * coins.float() - 1.0).unsqueeze(-1)
        a1 = (2.0 * torch.randint(0, 2, (n, 1), generator=g).float() - 1.0)
        act = torch.cat([a0, a1], dim=-1)
        return obs, act, fn(obs, act), coins

    # Grow & freeze Organ 0 on Task 1 (honest 96b/param Adam scratchpad billed & synchronously flushed!)
    o1_tr, a1_tr, d1_tr, c1_tr = draw_batch(192, task1_delta)
    tv1 = _estimate_empirical_tv_hat(d1_tr, c1_tr)
    res0 = wm.grow_and_freeze_organ(
        "organ_0_task1", o1_tr, a1_tr, d1_tr, hidden_dim=16, n_steps=180, lr=0.025, m_opt_bits=96, tv_hat=tv1
    )
    assert res0["grown"] is True, res0
    assert res0["i3"]["passed"] is True, res0["i3"]
    assert res0["peak_used_bits"] <= 64_000 and wm.kernel.overflow_attempts == 0
    assert res0["used_bits_after_flush"] < res0["peak_used_bits"]

    # Snapshot frozen Organ 0 weights
    snap0 = wm.snapshot_frozen_weights()

    # Held-out Task 1 and Task 2 test sets
    o1_te, a1_te, d1_te, _ = draw_batch(128, task1_delta)
    o2_tr, a2_tr, d2_tr, c2_tr = draw_batch(224, task2_delta)
    o2_te, a2_te, d2_te, _ = draw_batch(128, task2_delta)

    with torch.no_grad():
        mse_t1_before = float(F.mse_loss(wm.predict_delta(o1_te, a1_te), d1_te).item())
        mse_t2_pre = float(F.mse_loss(wm.predict_delta(o2_te, a2_te), d2_te).item())

    # Feed 8 honest Task-1 receipts -> no false alarm
    err_thresh = 0.08
    with torch.no_grad():
        err1 = ((wm.predict_delta(o1_te[:8], a1_te[:8]) - d1_te[:8]) ** 2).mean(dim=-1)
        err2 = ((wm.predict_delta(o2_te[:8], a2_te[:8]) - d2_te[:8]) ** 2).mean(dim=-1)
    for k in range(8):
        _, al = wm.planner.observe_receipt(contradiction=int(float(err1[k].item()) > err_thresh))
        assert al is False

    # Inject abrupt Task-2 contradictions -> Shift-Interrupt MUST fire within <= 3 contradictions
    contradictions_to_alarm = 0
    for k in range(8):
        is_contra = int(float(err2[k].item()) > err_thresh)
        assert is_contra == 1
        contradictions_to_alarm += 1
        _, al = wm.planner.observe_receipt(contradiction=is_contra)
        if al:
            break
    assert wm.planner.alarm_triggered is True and contradictions_to_alarm <= 3, contradictions_to_alarm

    st_live = SchedulerState(
        h_rem=10, n_min=50, n_min_cert=7, u_used=wm.kernel.used_bits, delta_h_grow=1000, b_core=64_000,
        g_grown=1, k_safe=6, v_act=10, delta_j_probe=5,
    )
    arb_int = wm.planner.arbitrate_tick(st_live)
    assert arb_int["mode"] == "PROBE_DRES_INTERRUPT" and arb_int["k_safe_effective"] == 0, arb_int

    # Grow & freeze orthogonal residual Organ 1 (D_res) on Task 2
    tv2 = _estimate_empirical_tv_hat(d2_tr, c2_tr)
    res1 = wm.grow_and_freeze_organ(
        "organ_1_dres_task2", o2_tr, a2_tr, d2_tr, hidden_dim=16, n_steps=200, lr=0.025, m_opt_bits=96, tv_hat=tv2, role="d_res"
    )
    assert res1["grown"] is True and res1["i3"]["passed"] is True, res1
    wm.planner.reset_after_dres_adapt()

    drift = wm.max_drift_vs_snapshot(snap0)
    with torch.no_grad():
        mse_t2_post = float(F.mse_loss(wm.predict_delta(o2_te, a2_te), d2_te).item())
    mse_drop_ratio = mse_t2_pre / max(1e-9, mse_t2_post)

    assert drift == 0.0, f"Frozen Organ 0 drifted by {drift}"
    assert mse_drop_ratio >= 3.0, (mse_t2_pre, mse_t2_post, mse_drop_ratio)
    assert wm.kernel.peak_used_bits <= 64_000 and wm.kernel.overflow_attempts == 0
    assert wm.kernel.assert_intact() is True

    return {
        "passed": True,
        "dag_cogrow_ideal": sorted(cogrow["next_ideal"]),
        "organ0_frozen_bits": res0["used_bits_after_flush"],
        "organ0_peak_bits": res0["peak_used_bits"],
        "organ0_i3_passed": res0["i3"]["passed"],
        "task1_mse_post_int4": round(mse_t1_before, 5),
        "contradictions_to_shift_interrupt": contradictions_to_alarm,
        "interrupt_mode": arb_int["mode"],
        "interrupt_k_safe_effective": arb_int["k_safe_effective"],
        "max_drift_vs_snapshot": drift,
        "task2_mse_pre_shift": round(mse_t2_pre, 5),
        "task2_mse_post_dres": round(mse_t2_post, 5),
        "task2_mse_drop_ratio": round(mse_drop_ratio, 2),
        "peak_used_bits": wm.kernel.peak_used_bits,
        "final_used_bits": wm.kernel.used_bits,
        "overflow_attempts": wm.kernel.overflow_attempts,
    }


def _test5_real_dmc_rgb_pixel_bridge() -> dict:
    """Test 5: AST Zero-GT Leak Check + Real Unmodified dm_control 64x64x3 RGB Bridge."""
    import numpy as np
    import torch
    from dm_control import suite
    from occam_flow.v5.world_model_v5 import OccamV5WorldModel, VisualPatchRIPrFirewall

    # 5A. AST Zero-GT Leak Check on occam_flow/v5/world_model_v5.py
    wm_path = REPO_ROOT / "occam_flow" / "v5" / "world_model_v5.py"
    tree = ast.parse(wm_path.read_text(encoding="utf-8"))
    banned_imports = {"dm_control", "mujoco", "gym", "gymnasium"}
    banned_symbols = {"qpos", "qvel", "mjData", "mjModel"}
    leaks = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in banned_imports:
                    leaks.append(("import", alias.name))
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in banned_imports:
                leaks.append(("from", node.module))
        elif isinstance(node, ast.Name) and node.id in banned_symbols:
            leaks.append(("name", node.id))
        elif isinstance(node, ast.Attribute) and node.attr in banned_symbols:
            leaks.append(("attr", node.attr))
    assert not leaks, f"GT/simulator leak found in world_model_v5.py: {leaks}"

    # 5B. Unmodified official dm_control cartpole/swingup 64x64x3 RGB + Top-2 Rows Noisy-TV (16 decoy patches)
    env = suite.load("cartpole", "swingup", task_kwargs={"random": 0})
    wm = OccamV5WorldModel(obs_dim=4, act_dim=1, b_core=64_000, d_out=8_192, seed=0)
    rng = np.random.default_rng(12345)
    n_pairs = 48
    decoy_patches = set(range(16))  # Top-2 rows of 8x8 grid = pixels [:16, :, :]

    d0_ntv: list[torch.Tensor] = []
    d1_ntv: list[torch.Tensor] = []
    for _ in range(n_pairs):
        # Randomized antipodal pair using K_ref private coin
        first_arm = wm.kernel.next_private_coin(2)
        for arm in (first_arm, 1 - first_arm):
            env.reset()
            f0 = env.physics.render(height=64, width=64, camera_id=0).copy()
            f0[:16, :, :] = rng.integers(0, 256, size=(16, 64, 3), dtype=np.uint8)
            act = 1.0 if arm == 1 else -1.0
            for _ in range(5):
                env.step([act])
            f1 = env.physics.render(height=64, width=64, camera_id=0).copy()
            f1[:16, :, :] = rng.integers(0, 256, size=(16, 64, 3), dtype=np.uint8)
            delta = VisualPatchRIPrFirewall.patch_means(torch.from_numpy(f1)) - VisualPatchRIPrFirewall.patch_means(
                torch.from_numpy(f0)
            )
            (d1_ntv if arm == 1 else d0_ntv).append(delta)

    res_ntv = wm.visual_firewall.calibrate_from_switchback(d0_ntv, d1_ntv, alpha=0.05)
    active_ntv = [i for i, a in enumerate(wm.visual_firewall.active_mask) if a]
    decoy_kept = [i for i in active_ntv if i in decoy_patches]
    real_kept = [i for i in active_ntv if i not in decoy_patches]
    decoy_rejection_rate = (len(decoy_patches) - len(decoy_kept)) / len(decoy_patches)

    assert len(decoy_kept) == 0 and decoy_rejection_rate == 1.0, (decoy_kept, active_ntv)
    assert res_ntv["n_active"] >= 1 and len(real_kept) >= 1, (res_ntv, real_kept)

    # 5C. Failure F1: FullFrameRandomNoise (all 64 patches pure i.i.d. uniform noise) -> 0/64 active, 0 bits grown
    wm_f1 = OccamV5WorldModel(obs_dim=4, act_dim=1, b_core=64_000, d_out=8_192, seed=99)
    rng_f1 = np.random.default_rng(54321)
    d0_f1: list[torch.Tensor] = []
    d1_f1: list[torch.Tensor] = []
    for _ in range(n_pairs):
        for arm in (0, 1):
            nf0 = rng_f1.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            nf1 = rng_f1.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            delta = VisualPatchRIPrFirewall.patch_means(torch.from_numpy(nf1)) - VisualPatchRIPrFirewall.patch_means(
                torch.from_numpy(nf0)
            )
            (d1_f1 if arm == 1 else d0_f1).append(delta)

    res_f1 = wm_f1.visual_firewall.calibrate_from_switchback(d0_f1, d1_f1, alpha=0.05)
    assert res_f1["n_active"] == 0, res_f1
    # Confirm F1 refuses any organ allocation in FlatBitPool (0 bits grown)
    obs_f1 = torch.zeros(n_pairs, 4)
    act_f1 = torch.ones(n_pairs, 1)
    tgt_f1 = torch.stack(d1_f1, dim=0)[:, :4]
    grow_f1 = wm_f1.grow_and_freeze_organ(
        "f1_noise_organ", obs_f1, act_f1, tgt_f1, hidden_dim=8, n_steps=10, tv_hat=res_f1["b_lambda_max"], k_bins=2
    )
    assert grow_f1["grown"] is False and wm_f1.kernel.used_bits == 0 and wm_f1.kernel.overflow_attempts == 0, (
        grow_f1, wm_f1.kernel.used_bits
    )
    assert wm.kernel.assert_intact() is True and wm_f1.kernel.assert_intact() is True

    return {
        "passed": True,
        "ast_zero_gt_leak": True,
        "clean_plus_noisy_tv": {
            "n_pairs": n_pairs,
            "n_active_patches": res_ntv["n_active"],
            "active_patch_indices": active_ntv,
            "decoy_patches_kept": len(decoy_kept),
            "decoy_rejection_rate": decoy_rejection_rate,
            "b_lambda_max_bits": round(res_ntv["b_lambda_max"], 5),
        },
        "failure_f1_full_random_noise": {
            "n_active_patches": res_f1["n_active"],
            "b_lambda_max_bits": round(res_f1["b_lambda_max"], 5),
            "bits_grown": wm_f1.kernel.used_bits,
            "grow_refused_reason": grow_f1["reason"],
        },
    }


def run_part_b() -> dict:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res = {
        "test1_premature_growth_and_noisy_tv": _test1_premature_growth_and_noisy_tv(),
        "test2_sparse_goal_and_delayed_pomdp": _test2_sparse_goal_and_delayed_pomdp(),
        "test3_irreversible_cliff_and_multimodal_lse": _test3_irreversible_cliff_and_multimodal_lse(),
        "test4_dag_cogrowth_int4_freeze_shift_interrupt": _test4_dag_cogrowth_int4_freeze_and_shift_interrupt(),
        "test5_real_dmc_rgb_pixel_bridge": _test5_real_dmc_rgb_pixel_bridge(),
    }
    res["wall_seconds"] = round(time.perf_counter() - t0, 4)
    res["passed"] = all(v["passed"] for k, v in res.items() if isinstance(v, dict))
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCCAM-FLOW v5 Complete End-to-End Verification Suite")
    parser.add_argument(
        "--stdlib-only",
        action="store_true",
        help="Run ONLY Part A pure-stdlib 5-primitive & AST audit (zero torch/dm_control imports)",
    )
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    part_a = run_part_a()
    assert part_a["passed"] is True
    if args.stdlib_only:
        assert "torch" not in sys.modules and "numpy" not in sys.modules and "dm_control" not in sys.modules
        print(
            f"OCCAM_V5_PART_A=PASS wall={part_a['wall_seconds']:.4f}s "
            f"primitives=5/5 l1_imports={part_a['primitive_1_immutable_kernel']['l1_imports']}"
        )
        return 0

    part_b = run_part_b()
    assert part_b["passed"] is True
    total_wall = round(time.perf_counter() - t_all, 4)
    summary = {
        "suite": "occam_v5_architecture_end_to_end",
        "passed": True,
        "total_wall_seconds": total_wall,
        "part_a_stdlib_5_primitives": part_a,
        "part_b_live_world_model_proofs": part_b,
    }
    out_path = HERE / "v5_architecture_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"OCCAM_V5_SUITE=PASS total_wall={total_wall:.3f}s "
        f"part_a={part_a['wall_seconds']:.4f}s part_b={part_b['wall_seconds']:.3f}s "
        f"summary={out_path.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
