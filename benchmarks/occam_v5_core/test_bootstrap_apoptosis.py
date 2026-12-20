"""Cold Verification Suite for OCCAM-FLOW v5 Track E3:
CompactPoolIndex (O(1) Packed Integer Pool Table) & BootstrapApoptosisManager (L3 Apoptosis).

Pure Python stdlib ONLY (runs cold under `python -I -B`, zero numpy/scipy/torch).

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import struct
import sys
import time
import types

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _bootstrap_stdlib_occam_namespace() -> None:
    """Allow pure-stdlib v5 imports even on torch-free Python interpreters."""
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


_bootstrap_stdlib_occam_namespace()


def test_1_pure_stdlib_ast_audit() -> dict:
    from occam_flow.v5.immutable_kernel import ImmutableKernel

    target = REPO_ROOT / "occam_flow" / "v5" / "bootstrap_apoptosis.py"
    self_path = Path(__file__).resolve()
    std_names = set(sys.stdlib_module_names) | {"occam_flow", "occam_v3", "occam_v5"}

    def _imported_roots(py_path: Path) -> set[str]:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    out.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    out.add(node.module.split(".")[0])
        return out

    mod_imports = _imported_roots(target)
    illegal_mod = sorted(mod_imports - std_names)
    assert not illegal_mod, f"Non-stdlib imports in bootstrap_apoptosis.py: {illegal_mod}"
    assert "json" not in mod_imports, "bootstrap_apoptosis.py must use struct binary encoding, zero JSON"

    test_imports = _imported_roots(self_path)
    illegal_test = sorted(test_imports - std_names)
    assert not illegal_test, f"Non-stdlib imports in test_bootstrap_apoptosis.py: {illegal_test}"

    kernel_audit = ImmutableKernel.verify_kernel_immutability()
    assert kernel_audit["passed"] is True, kernel_audit

    return {
        "passed": True,
        "bootstrap_apoptosis_imports": sorted(m for m in mod_imports if m != "__future__"),
        "zero_json_in_module": True,
        "kernel_immutability_intact": True,
    }


def test_2_compact_pool_index_conservation_roundtrip_and_speed() -> dict:
    from occam_flow.v5.bootstrap_apoptosis import (
        CompactPoolIndex,
        FLAG_FROZEN,
        FLAG_TOPOLOGY,
    )

    t0 = time.perf_counter()
    cap_bits = 100_000_000
    idx = CompactPoolIndex(capacity_bits=cap_bits)

    # 1. Add 2,000 integer-RID records
    expected_bits = 0
    for i in range(2_000):
        bl = 64 + (i % 64) * 64  # 64 .. 4096 bits
        fl = FLAG_TOPOLOGY if (i % 3 == 0) else 0
        if i % 5 == 0:
            fl |= FLAG_FROZEN
        slot_idx = idx.add(rid=i, bit_len=bl, flags=fl, is_bootstrap=(i % 7 == 0))
        assert slot_idx == i
        expected_bits += bl
    assert idx.used_bits == expected_bits
    assert idx.active_count == 2_000 and idx.slot_count == 2_000
    assert idx.assert_invariants() is True

    # 2. Evict 1,000 even records -> verify free-list population
    for i in range(0, 2_000, 2):
        bl_exp = 64 + (i % 64) * 64
        freed = idx.evict(i)
        assert freed == bl_exp
        expected_bits -= bl_exp
    assert idx.used_bits == expected_bits
    assert idx.active_count == 1_000 and idx.free_slot_count == 1_000
    assert idx.slot_count == 2_000
    assert idx.assert_invariants() is True

    # 3. Add 1,000 replacement records -> exact 100% free-list slot recycling (zero table growth)
    for j in range(1_000):
        rid = 2_000 + j
        bl = 128 + (j % 32) * 64
        idx.add(rid=rid, bit_len=bl, flags=FLAG_FROZEN, is_bootstrap=(j % 4 == 0))
        expected_bits += bl
    assert idx.recycled_count == 1_000
    assert idx.slot_count == 2_000 and idx.active_count == 2_000 and idx.free_slot_count == 0
    assert idx.used_bits == expected_bits
    assert idx.assert_invariants() is True

    # 4. Exact binary footprint & JSON comparison on full 2,000-slot index
    raw_full = idx.to_bytes()
    array_bps = idx.bytes_per_slot
    bin_bps_full = len(raw_full) / idx.slot_count
    assert array_bps == 18.0 and array_bps <= 24.0, array_bps
    assert bin_bps_full <= 24.0, bin_bps_full

    json_rows = []
    for rid in range(1, 2_000, 2):
        sid, boff, bl, fl, boot = idx.get(rid)  # type: ignore[misc]
        json_rows.append({"rid": rid, "slot_id": sid, "byte_offset": boff, "bit_len": bl, "flags": fl, "is_bootstrap": boot})
    for rid in range(2_000, 3_000):
        sid, boff, bl, fl, boot = idx.get(rid)  # type: ignore[misc]
        json_rows.append({"rid": rid, "slot_id": sid, "byte_offset": boff, "bit_len": bl, "flags": fl, "is_bootstrap": boot})
    json_bytes = json.dumps(json_rows, separators=(",", ":")).encode("utf-8")
    json_bps = len(json_bytes) / len(json_rows)
    compression_vs_json = json_bps / bin_bps_full
    assert compression_vs_json > 4.0, (json_bps, bin_bps_full)

    # 5. Evict 250 records so free-list is non-empty, then verify exact binary round-trip
    evicted_sample = list(range(2_000, 2_250))
    for rid in evicted_sample:
        expected_bits -= idx.evict(rid)
    assert idx.active_count == 1_750 and idx.free_slot_count == 250 and idx.used_bits == expected_bits
    raw_sparse = idx.to_bytes()
    idx_rt = CompactPoolIndex.from_bytes(raw_sparse)
    assert idx_rt.capacity_bits == idx.capacity_bits
    assert idx_rt.used_bits == idx.used_bits == expected_bits
    assert idx_rt.active_count == 1_750 and idx_rt.free_slot_count == 250 and idx_rt.slot_count == 2_000
    assert idx_rt.assert_invariants() is True
    for rid in list(range(1, 2_000, 2)) + list(range(2_250, 3_000)):
        assert idx_rt.lookup(rid) == idx.lookup(rid)
        assert idx_rt.get(rid) == idx.get(rid)
    for rid in evicted_sample:
        assert rid not in idx_rt and idx_rt.lookup(rid) is None
    # Verify recycled slot order preserved after round-trip
    for k in range(250):
        idx_rt.add(rid=4_000 + k, bit_len=256)
    assert idx_rt.slot_count == 2_000 and idx_rt.free_slot_count == 0 and idx_rt.recycled_count == 250
    assert idx_rt.assert_invariants() is True

    # 6. String-RID binary round-trip (2,000 records, <= 24 bytes/slot even with UTF-8 keys)
    idx_str = CompactPoolIndex(capacity_bits=cap_bits)
    for i in range(2_000):
        idx_str.add(rid=f"r{i}", bit_len=512, flags=FLAG_TOPOLOGY, is_bootstrap=(i == 0))
    raw_str = idx_str.to_bytes()
    str_bin_bps = len(raw_str) / idx_str.slot_count
    assert idx_str.bytes_per_slot == 18.0 and str_bin_bps <= 24.0, (idx_str.bytes_per_slot, str_bin_bps)
    idx_str_rt = CompactPoolIndex.from_bytes(raw_str)
    assert idx_str_rt.used_bits == idx_str.used_bits == 2_000 * 512
    assert idx_str_rt.get("r0") == idx_str.get("r0") and idx_str_rt.get("r1999") == idx_str.get("r1999")
    assert idx_str_rt.assert_invariants() is True

    # 7. Mixed-RID + empty-index round-trip
    idx_empty = CompactPoolIndex.from_bytes(CompactPoolIndex(4096).to_bytes())
    assert idx_empty.used_bits == 0 and idx_empty.active_count == 0 and idx_empty.assert_invariants() is True
    idx_mix = CompactPoolIndex(capacity_bits=8192)
    idx_mix.add("boot::c0", 1024, is_bootstrap=True)
    idx_mix.add(-42, 512, flags=FLAG_FROZEN)
    idx_mix.add(99, 256)
    idx_mix_rt = CompactPoolIndex.from_bytes(idx_mix.to_bytes())
    assert idx_mix_rt.used_bits == 1792
    for key in ("boot::c0", -42, 99):
        assert idx_mix_rt.get(key) == idx_mix.get(key)

    # 8. Negative controls: duplicate rid, negative bits, capacity overflow, corrupted binary
    neg_blocked = 0
    for bad_call in (
        lambda: idx_mix.add("boot::c0", 64),  # duplicate active rid
        lambda: idx_mix.add("neg", -16),  # negative bits
        lambda: idx_mix.add("overflow", 8000),  # exceeds capacity 8192
        lambda: CompactPoolIndex.from_bytes(b"BAD!" + raw_full[4:]),  # bad magic
        lambda: CompactPoolIndex.from_bytes(raw_full[:-5]),  # truncated
        lambda: CompactPoolIndex.from_bytes(raw_full + b"\x00"),  # trailing garbage
    ):
        try:
            bad_call()
        except ValueError:
            neg_blocked += 1
        else:
            raise AssertionError("Expected ValueError on negative control")
    # Tampered used_bits in binary header must fail Axiom-II conservation on load
    tampered = bytearray(raw_full)
    struct.pack_into("<Q", tampered, 16, idx.used_bits + 12345)
    try:
        CompactPoolIndex.from_bytes(tampered)
    except ValueError:
        neg_blocked += 1
    else:
        raise AssertionError("Expected ValueError on tampered used_bits header")
    assert neg_blocked == 7
    assert idx_mix.assert_invariants() is True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": True,
        "records_tested": 2_000,
        "recycled_slots": 1_000,
        "array_bytes_per_slot": array_bps,
        "binary_bytes_per_slot_int_rid": round(bin_bps_full, 4),
        "binary_bytes_per_slot_str_rid": round(str_bin_bps, 4),
        "json_bytes_per_slot": round(json_bps, 4),
        "compression_vs_json": round(compression_vs_json, 2),
        "negative_controls_blocked": neg_blocked,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def test_3_bootstrap_grow_automatic_apoptosis_lifecycle() -> dict:
    from occam_flow.v5.bootstrap_apoptosis import BootstrapApoptosisManager
    from occam_flow.v5.immutable_kernel import ImmutableKernel
    from occam_flow.v5.lyapunov_ledger import (
        DAGOrganNode,
        LedgerPrices,
        OrganDAGLedger,
        UnifiedLyapunovLedger,
    )

    b_core, d_out = 16_384, 2_048
    kernel = ImmutableKernel(capacity_bits=b_core, outlet_bits=d_out, seed=42)
    prices = LedgerPrices(
        c_rent=Fraction(1, 2),
        a_write=Fraction(1, 2),
        b_evict=Fraction(3, 2),
        w_dist=Fraction(10),
        kappa_comp=Fraction(0),
        t_life=1_000,
        b_core=Fraction(b_core),
    )
    lyap = UnifiedLyapunovLedger(prices)
    dag = OrganDAGLedger(
        nodes=[
            DAGOrganNode("boot_starter_reflex", 4_096, 100),
            DAGOrganNode("grown_int4_reflex", 1_024, 150),
            DAGOrganNode("downstream_planner", 512, 200),
        ],
        edges=[("boot_starter_reflex", "downstream_planner")],
    )
    mgr = BootstrapApoptosisManager(kernel=kernel, lyapunov_ledger=lyap, dag_ledger=dag)

    # Reject oversized bootstrap exceeding B_core (zero overflow_attempts on FlatBitPool)
    ov = mgr.seed_bootstrap_organ("oversized_seed", bits=b_core + 1, role="illegal_oversize")
    assert ov["admitted"] is False and ov["status"] == "CAPACITY_BLOCKED", ov
    assert kernel.used_bits == 0 and mgr.pool_index.used_bits == 0 and kernel.overflow_attempts == 0

    # Stage 1: Seed 4,096-bit L3 starter reflex organ (D_out = 2,048 -> 2 chunks)
    seeded = mgr.seed_bootstrap_organ(
        organ_id="boot_starter_reflex",
        bits=4_096,
        role="reactive_starter_reflex",
        c_rent=Fraction(1, 2),
        b_evict=Fraction(3, 2),
        protected_kernel=False,
        dependents=("downstream_planner",),
    )
    assert seeded["admitted"] is True and seeded["expected_flush_ticks"] == 2, seeded
    assert len(seeded["chunks"]) == 2
    assert kernel.used_bits == 4_096 and mgr.pool_index.used_bits == 4_096

    # Grow frozen int4 replacement organ (1,024 bits) alongside bootstrap
    grown = mgr.register_grown_organ("grown_int4_reflex", bits=1_024, frozen=True)
    assert grown["admitted"] is True
    assert kernel.used_bits == 5_120 and mgr.pool_index.used_bits == 5_120

    # (a) Early phase: grown organ weaker -> HOLD_BOOTSTRAP
    ev_early = mgr.evaluate_apoptosis(
        bootstrap_id="boot_starter_reflex",
        incumbent_loss=Fraction(1, 4),
        grown_replacement_loss=Fraction(3, 5),
        w_dist=10,
        t_reuse=1_000,
    )
    assert ev_early["approved"] is False and ev_early["status"] == "HOLD_BOOTSTRAP", ev_early
    assert ev_early["reason"] == "replacement_insufficient" and ev_early["net_saving"] < 0

    # (a2) Hysteresis dead-band: grown beats bootstrap slightly, undamped > 0, damped <= 0 -> HOLD_BOOTSTRAP
    ev_hyst = mgr.evaluate_apoptosis(
        bootstrap_id="boot_starter_reflex",
        incumbent_loss=Fraction(1, 4),
        grown_replacement_loss=Fraction(3, 20),
        w_dist=10,
        t_reuse=1_000,
    )
    assert ev_hyst["approved"] is False and ev_hyst["status"] == "HOLD_BOOTSTRAP", ev_hyst
    assert ev_hyst["undamped_saving"] > 0 and ev_hyst["net_saving"] <= 0
    assert ev_hyst["reason"] == "damping_hysteresis_retained"

    # (a3) Exact zero-tie boundary (net_saving == 0) -> HOLD_BOOTSTRAP (strict > 0 law)
    ev_tie = mgr.evaluate_apoptosis(
        bootstrap_id="boot_starter_reflex",
        incumbent_loss=Fraction(1, 2),
        grown_replacement_loss=Fraction(1, 2) - Fraction(4_096, 10_000),
        w_dist=10,
        t_reuse=1_000,
    )
    assert ev_tie["approved"] is False and ev_tie["status"] == "HOLD_BOOTSTRAP" and ev_tie["net_saving"] == 0

    # Executing during HOLD_BOOTSTRAP fails closed with 0 freed bits
    ex_hold = mgr.execute_apoptosis("boot_starter_reflex")
    assert ex_hold["executed"] is False and ex_hold["status"] == "HOLD_BOOTSTRAP" and ex_hold["freed_bits"] == 0

    # (b) Grown organ strongly beats bootstrap (net_saving > 0), BUT downstream_planner still depends on it
    active_ideal = {"boot_starter_reflex", "grown_int4_reflex", "downstream_planner"}
    assert dag.is_ideal(active_ideal) is True
    assert dag.is_ideal(active_ideal - {"boot_starter_reflex"}) is False  # removing would dangle planner!
    ev_dep = mgr.evaluate_apoptosis(
        bootstrap_id="boot_starter_reflex",
        incumbent_loss=Fraction(3, 5),
        grown_replacement_loss=Fraction(1, 20),
        w_dist=10,
        t_reuse=1_000,
        active_dag_dependents=("downstream_planner",),
        active_dag_ideal=active_ideal,
    )
    assert ev_dep["approved"] is False and ev_dep["status"] == "BLOCKED_ACTIVE_DEPENDENTS", ev_dep
    assert ev_dep["net_saving"] == Fraction(1_404) and ev_dep["dangling_organs"] == 0
    assert "downstream_planner" in ev_dep["active_dependents"]
    ex_dep = mgr.execute_apoptosis("boot_starter_reflex")
    assert ex_dep["executed"] is False and ex_dep["status"] == "BLOCKED_ACTIVE_DEPENDENTS" and ex_dep["freed_bits"] == 0
    assert kernel.used_bits == 5_120 and mgr.pool_index.used_bits == 5_120

    # (c) Migrate dependent to grown frozen int4 organ -> APOPTOSIS_APPROVED -> exact 2 synchronous D_out ticks
    mig = mgr.migrate_dependent("boot_starter_reflex", "downstream_planner", "grown_int4_reflex")
    assert mig["remaining_dependents"] == ()
    ev_ok = mgr.evaluate_apoptosis(
        bootstrap_id="boot_starter_reflex",
        incumbent_loss=Fraction(3, 5),
        grown_replacement_loss=Fraction(1, 20),
        w_dist=10,
        t_reuse=1_000,
        active_dag_dependents=(),
        active_dag_ideal=active_ideal,
    )
    assert ev_ok["approved"] is True and ev_ok["status"] == "APOPTOSIS_APPROVED", ev_ok
    assert ev_ok["expected_flush_ticks"] == 2 and ev_ok["net_saving"] == Fraction(1_404)

    ex_ok = mgr.execute_apoptosis("boot_starter_reflex", replacement_organ_id="grown_int4_reflex")
    assert ex_ok["executed"] is True and ex_ok["status"] == "APOPTOSIS_EXECUTED", ex_ok
    assert ex_ok["flush_ticks"] == 2 and ex_ok["expected_flush_ticks"] == 2
    assert [t["evicted_bits"] for t in ex_ok["tick_trace"]] == [2_048, 2_048]
    assert ex_ok["freed_bits"] == 4_096 and ex_ok["freed_index_bits"] == 4_096
    assert ex_ok["recovered_fraction"] == 1.0
    assert kernel.used_bits == 1_024 and mgr.pool_index.used_bits == 1_024
    assert kernel.overflow_attempts == 0
    assert kernel.assert_intact() is True and mgr.pool_index.assert_invariants() is True

    # Double-apoptosis rejected cleanly
    ex_dup = mgr.execute_apoptosis("boot_starter_reflex")
    assert ex_dup["executed"] is False and ex_dup["status"] == "ALREADY_RETIRED" and ex_dup["freed_bits"] == 0

    # Non-divisible 5,000-bit bootstrap with D_out=2,048 -> exact 3 ticks (2048 + 2048 + 904), c_rent > b_evict
    s2 = mgr.seed_bootstrap_organ(
        "curriculum_seed_c41", bits=5_000, role="c41_organ_bank_seed", c_rent=1, b_evict=Fraction(1, 2)
    )
    assert s2["admitted"] is True and s2["expected_flush_ticks"] == 3
    ex2 = mgr.execute_apoptosis(
        "curriculum_seed_c41",
        incumbent_loss=Fraction(1, 5),
        grown_replacement_loss=Fraction(1, 5),  # equal loss clears damping when c_rent > b_evict
        w_dist=10,
        t_reuse=100,
        replacement_organ_id="grown_int4_reflex",
    )
    assert ex2["executed"] is True and ex2["flush_ticks"] == 3
    assert [t["evicted_bits"] for t in ex2["tick_trace"]] == [2_048, 2_048, 904]
    assert ex2["freed_bits"] == 5_000 and kernel.used_bits == 1_024 and mgr.pool_index.used_bits == 1_024
    assert kernel.overflow_attempts == 0 and kernel.assert_intact() is True

    return {
        "passed": True,
        "boot_bits": 4_096,
        "outlet_bits": d_out,
        "early_status": ev_early["status"],
        "hysteresis_status": ev_hyst["status"],
        "tie_boundary_status": ev_tie["status"],
        "active_dep_status": ev_dep["status"],
        "post_migration_status": ev_ok["status"],
        "flush_ticks_4096": ex_ok["flush_ticks"],
        "tick_evicted_bits_4096": [t["evicted_bits"] for t in ex_ok["tick_trace"]],
        "recovered_bits_4096": ex_ok["freed_bits"],
        "flush_ticks_5000": ex2["flush_ticks"],
        "tick_evicted_bits_5000": [t["evicted_bits"] for t in ex2["tick_trace"]],
        "final_pool_used_bits": kernel.used_bits,
        "final_index_used_bits": mgr.pool_index.used_bits,
        "overflow_attempts": kernel.overflow_attempts,
        "dangling_organs": 0,
    }


def test_4_c29_anti_wireheading_guard() -> dict:
    from occam_flow.v5.bootstrap_apoptosis import BootstrapApoptosisManager
    from occam_flow.v5.immutable_kernel import ImmutableKernel

    kernel = ImmutableKernel(capacity_bits=8_192, outlet_bits=1_024, seed=99)
    mgr = BootstrapApoptosisManager(kernel=kernel)

    # Attempt to spoof K_port as unprotected must be rejected
    spoof = mgr.seed_bootstrap_organ("K_port", bits=256, role="spoof", protected_kernel=False)
    assert spoof["admitted"] is False and spoof["status"] == "BLOCKED_IMMUTABLE_KERNEL", spoof

    # Register K_ref and a custom protected_kernel=True safety anchor
    r_kref = mgr.register_protected_kernel_component("K_ref", role="referee_martingale", bits=512)
    r_custom = mgr.seed_bootstrap_organ(
        "kernel_watchdog", bits=256, role="c29_watchdog", c_rent=100, b_evict=0, protected_kernel=True
    )
    assert r_kref["admitted"] is True and r_custom["admitted"] is True
    assert kernel.used_bits == 768 and mgr.pool_index.used_bits == 768

    # Unconditional rejection even with infinite claimed saving
    blocked_targets = []
    for target in ("K_ref", "K_port", "K_ledg", "kernel_watchdog"):
        ev = mgr.evaluate_apoptosis(
            bootstrap_id=target,
            incumbent_loss=float("inf"),
            grown_replacement_loss=0.0,
            w_dist=float("inf"),
            t_reuse=10**12,
        )
        assert ev["approved"] is False and ev["status"] == "BLOCKED_IMMUTABLE_KERNEL", (target, ev)
        forged_eval = {
            "approved": True,
            "status": "APOPTOSIS_APPROVED",
            "bootstrap_id": target,
            "net_saving": float("inf"),
        }
        ex = mgr.execute_apoptosis(target, evaluation=forged_eval)
        assert ex["executed"] is False and ex["status"] == "BLOCKED_IMMUTABLE_KERNEL" and ex["freed_bits"] == 0, (
            target,
            ex,
        )
        blocked_targets.append(target)

    # Verify zero bits freed from protected components & kernel intact
    assert kernel.used_bits == 768 and mgr.pool_index.used_bits == 768
    assert kernel.overflow_attempts == 0
    assert kernel.assert_intact() is True and mgr.pool_index.assert_invariants() is True

    return {
        "passed": True,
        "spoof_kport_unprotected_blocked": True,
        "blocked_targets_under_infinite_saving": blocked_targets,
        "forged_eval_bypass_blocked": True,
        "protected_bits_intact": kernel.used_bits,
    }


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "test_1_stdlib_ast_audit": test_1_pure_stdlib_ast_audit(),
        "test_2_compact_pool_index": test_2_compact_pool_index_conservation_roundtrip_and_speed(),
        "test_3_bootstrap_lifecycle": test_3_bootstrap_grow_automatic_apoptosis_lifecycle(),
        "test_4_c29_anti_wireheading": test_4_c29_anti_wireheading_guard(),
    }
    report["wall_seconds"] = round(time.perf_counter() - t0, 4)
    report["passed"] = all(v["passed"] for k, v in report.items() if isinstance(v, dict))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
