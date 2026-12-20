"""Unified Cold-Verification Harness for AI-exploration / OCCAM-FLOW (`main`).

Modes:
  --fast (default, ~40s):
    1. Pure-stdlib AST + Codex theory-link Registry audit (`operator_registry.py --check`)
    2. Layer 2A Codex CARRIAGE + DEFERRAL exact rational/TV/expiry suite
    3. Layer 1-3 isolation, small-scene awakening & Codex guards (`test_modular_and_small_scene.py`)
    4. 318-line pure-stdlib Meta-Tower 64-seed suite (`check_meta_tower.py`)
    5. Codex JEPA spot checks (`shared_memory.py`, `carriage_regret.py`, `carriage_signal.py`)
  --full:
    Also runs v3.1 Organ SDK (`run_v31_sdk_benchmark.py`), Primal-Dual scaling (`run_wave43_benchmark.py`),
    Developmental Induction (`eval_w44c_induction.py`), and Official Gym-PushT / DM-Control A/B suites.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(label: str, cmd: list[str], cwd: Path = REPO_ROOT) -> float:
    t0 = time.perf_counter()
    print(f"[RUN ] {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd))
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"FAILED ({proc.returncode}) {label} after {dt:.2f}s")
    print(f"[PASS] {label} ({dt:.2f}s)", flush=True)
    return dt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified OCCAM-FLOW Cold-Verification Suite")
    parser.add_argument("--full", action="store_true", help="Run full benchmark suite (requires gym-pusht/dm_control/torch)")
    args = parser.parse_args(argv)
    py = sys.executable

    t_all = time.perf_counter()
    _run("Registry AST & Codex Theory-Link Audit", [py, "-I", "-B", str(REPO_ROOT / "operator_registry.py"), "--check"])
    _run("Integer execution of axioms I-III", [py, "-I", "-B", str(REPO_ROOT / "versions" / "checks" / "check_axioms.py")])
    _run("OCCAM-FLOW v6.0", [py, "-B", str(REPO_ROOT / "versions" / "v6.0" / "test_v60.py")])
    _run("Frozen DMC ledger", [py, "-X", "utf8", "-B", str(REPO_ROOT / "benchmarks" / "v6_dmc" / "summarize.py")])
    closure = REPO_ROOT / "research" / "jepa" / "checks" / "grand_closure_audit.py"
    if closure.is_file():
        _run("Grand Theory Closure Audit (C01-C47)", [py, "-I", "-B", str(closure)])
    else:
        print("[OUT OF SCOPE] Historical C01-C47 and JEPA research scripts are absent from this public checkout.")
    _run("OCCAM-FLOW v5 Pure-Stdlib 6-Module Gate", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "occam_v5_core" / "test_v5_architecture.py"), "--stdlib-only"])
    _run("OCCAM-FLOW v5 CompactPoolIndex & L3 Apoptosis", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "occam_v5_core" / "test_bootstrap_apoptosis.py")])
    _run("Layer 2A CARRIAGE+DEFERRAL Exact Gates", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "developmental_induction" / "test_carriage_deferral_gates.py")])
    _run("Layer 2A Wave-3 Temporal/Modal Guards (C32-C36)", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "developmental_induction" / "test_wave3_guards.py")])
    _run("Layer 2A Wave-4 Constraint Guards (C37-C41)", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "developmental_induction" / "test_wave4_guards.py")])
    _run("3-Layer Isolation & Small-Scene Tests A-F", [py, "-B", str(REPO_ROOT / "benchmarks" / "pusht_pymunk" / "test_modular_and_small_scene.py")])
    _run("318-Line Meta-Tower 64-Seed Pure-Stdlib", [py, "-I", "-B", str(REPO_ROOT / "benchmarks" / "pusht_pymunk" / "check_meta_tower.py")])

    # Codex JEPA regression spot checks (read-only verification of preserved theory checks)
    jepa_dir = REPO_ROOT / "research" / "jepa"
    for chk in ("checks/shared_memory.py", "checks/carriage_regret.py", "checks/carriage_signal.py"):
        if (jepa_dir / chk).is_file():
            _run(f"Codex JEPA {chk}", [py, "-I", "-B", chk], cwd=jepa_dir)

    if args.full:
        _run("OCCAM-FLOW v5 End-to-End Neural & DMC Suite", [py, "-B", str(REPO_ROOT / "benchmarks" / "occam_v5_core" / "test_v5_architecture.py")])
        _run("OCCAM-FLOW v5 Packed uint8 int4 Arena Suite", [py, "-B", str(REPO_ROOT / "benchmarks" / "occam_v5_core" / "test_packed_int4_arena.py")])
        _run("OCCAM-FLOW v5 Vectorized Memory & Critic Suite", [py, "-B", str(REPO_ROOT / "benchmarks" / "occam_v5_core" / "test_vectorized_memory_critic.py")])
        _run("v3.1 Organ SDK + BURST.md Suite", [py, "-B", str(REPO_ROOT / "benchmarks" / "organ_sdk_transfer" / "run_v31_sdk_benchmark.py")])
        _run("Primal-Dual 0-Neuron Scaling + ORDERED/REVISION", [py, "-B", str(REPO_ROOT / "benchmarks" / "primal_dual_scaling" / "run_wave43_benchmark.py")])
        _run("Layer 2B Developmental Induction (w44c)", [py, "-B", str(REPO_ROOT / "benchmarks" / "developmental_induction" / "eval_w44c_induction.py")])
        _run("Official Gym-PushT Single-Variable A/B", [py, "-B", str(REPO_ROOT / "benchmarks" / "official_gym_pusht" / "eval_official_gym_pusht.py")])
        _run("Official DM-Control Closed-Loop A/B", [py, "-B", str(REPO_ROOT / "benchmarks" / "official_dmc_mujoco" / "eval_official_dmc.py")])

    print(f"PUBLIC_SUITE=PASS mode={'full' if args.full else 'fast'} wall={time.perf_counter() - t_all:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
