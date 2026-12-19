"""Cold-verification entry point for the OCCAM-FLOW v3 Zenodo v1 repro_bundle.

Default fast mode (< 40s):
  1. Executes test_modular_and_small_scene.py (Layer 1-3 AST isolation, Tests A-F, F1-F4).
  2. Executes check_meta_tower.py in isolated pure-stdlib mode (-I -B) on 318-line meta_tower.py.
  3. Runs AST syntax, zero-local-path, and dependency-containment audits on
     pusht_g1/run_exp.py, pusht_g2/run_exp.py, and scrambled_e1/run_exp.py.

Full mode (--full):
  Also runs the full pymunk 7.2.0 suites (pusht_g1, pusht_g2, scrambled_e1).
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent
ALLOWED_THIRD_PARTY = {"numpy", "pymunk"}
LOCAL_MODULES = {"occam_v3", "meta_tower"}
STDLIB_NAMES = set(getattr(sys, "stdlib_module_names", ())) | {
    "argparse", "ast", "bisect", "collections", "concurrent", "dataclasses",
    "fractions", "inspect", "json", "math", "os", "pathlib", "random",
    "re", "statistics", "subprocess", "sys", "time", "types",
}
LEAK_REGEX = re.compile(r"[A-Za-z]:" + r"\\" + r"|Users" + r"\\|AI-" + r"exploration")


def _run_step(label, cmd, cwd):
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print(f"[FAIL] {label} (rc={res.returncode}, {dt:.2f}s)")
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        sys.exit(res.returncode)
    print(f"[PASS] {label} ({dt:.2f}s)")
    return dt, res.stdout


def audit_script(rel_path):
    p = BUNDLE_DIR / rel_path
    assert p.exists(), f"Missing file: {p}"
    txt = p.read_text(encoding="utf-8")
    tree = ast.parse(txt, filename=str(p))
    bad_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY and top not in LOCAL_MODULES:
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY and top not in LOCAL_MODULES:
                    bad_imports.append(node.module)
    leaks = [i + 1 for i, ln in enumerate(txt.splitlines()) if LEAK_REGEX.search(ln)]
    assert not bad_imports, f"External imports in {rel_path}: {bad_imports}"
    assert not leaks, f"Local path leaks in {rel_path}: lines {leaks}"
    return len(txt.splitlines())


def main():
    ap = argparse.ArgumentParser(description="Verify OCCAM-FLOW v3 repro_bundle")
    ap.add_argument("--full", action="store_true", help="Also run full 60-seed pymunk suites")
    ap.add_argument("--keep-json", action="store_true", help="Keep transient summary/failures JSONs")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=== OCCAM-FLOW v3 Cold Verification ===")

    # 1. Audit all Python files in repro_bundle
    all_py = sorted(p.relative_to(BUNDLE_DIR).as_posix() for p in BUNDLE_DIR.rglob("*.py"))
    for rel in all_py:
        nlines = audit_script(rel)
        print(f"  [AST OK] {rel} ({nlines} lines, 0 leaks, 0 external imports)")

    # Verify Layer 1 strict stdlib-only isolation independently
    l1_tree = ast.parse((BUNDLE_DIR / "occam_v3" / "axiom_core.py").read_text(encoding="utf-8"))
    l1_imps = sorted({
        a.name for n in ast.walk(l1_tree) if isinstance(n, ast.Import) for a in n.names
    } | {
        n.module for n in ast.walk(l1_tree) if isinstance(n, ast.ImportFrom) and n.module
    })
    assert l1_imps == ["dataclasses", "fractions", "math"], f"Layer 1 polluted: {l1_imps}"
    print(f"  [LAYER 1 FROZEN] occam_v3/axiom_core.py imports strictly {l1_imps}")

    # 2. Run wave40 modular 3-layer suite (Tests A-F + F1-F4)
    _run_step(
        "occam_v3 3-layer modular + small-scene + Codex guards (Tests A-F, F1-F4)",
        [sys.executable, "-B", str(BUNDLE_DIR / "test_modular_and_small_scene.py")],
        BUNDLE_DIR,
    )
    s_path = BUNDLE_DIR / "summary.json"
    f_path = BUNDLE_DIR / "failures.json"
    if s_path.exists():
        w40 = json.loads(s_path.read_text(encoding="utf-8"))
        tb = w40.get("test_b_small_scene_awakening", {})
        print(f"    -> Small-scene H=8 MSE ratio: {tb.get('H8_mse_reduction_factor'):.2f}x (wins={tb.get('H8_seed_wins')}, decoys={tb.get('occam_v3_decoy_admission_rate')*100:.1f}%)")
    if not args.keep_json:
        for p in (s_path, f_path):
            if p.exists():
                p.unlink()

    # 3. Run standalone 318-line meta_tower.py suite in isolated stdlib mode (-I -B)
    _run_step(
        "meta_tower.py 318-line pure-stdlib kernel (64 seeds x 6 phases, 12/12 paired tests)",
        [sys.executable, "-I", "-B", str(BUNDLE_DIR / "check_meta_tower.py")],
        BUNDLE_DIR,
    )
    if s_path.exists():
        g3 = json.loads(s_path.read_text(encoding="utf-8"))
        mt = g3["part_b_64seed_6phase_benchmark"]["architectures"]["OCCAM_v3_Meta_Maintained_Tower"]
        print(f"    -> MetaTower payoff={mt['net_payoff']['mean']:.2f}, acc={mt['service_accuracy']['mean']*100:.2f}%, ovf={mt['overflows_total']}, decoys={mt['decoy_admission_total']}")
    if not args.keep_json:
        for p in (s_path, f_path):
            if p.exists():
                p.unlink()

    # 4. Optional full pymunk 7.2.0 physics benchmarks
    if args.full:
        env = os.environ.copy()
        env["SDL_VIDEODRIVER"] = "dummy"
        env["SDL_AUDIODRIVER"] = "dummy"
        for label, rel in [
            ("scrambled_e1 emergent topology (20 seeds)", "scrambled_e1/run_exp.py"),
            ("pusht_g1 standard 60-seed + stress Push-T (450 eps)", "pusht_g1/run_exp.py"),
            ("pusht_g2 adversarial 4-regime Push-T (180 eps)", "pusht_g2/run_exp.py"),
        ]:
            _run_step(label, [sys.executable, "-B", str(BUNDLE_DIR / rel)], (BUNDLE_DIR / rel).parent)

    print(f"=== ALL CHECKS PASSED (EXIT=0, total {time.perf_counter() - t_start:.2f}s) ===")


if __name__ == "__main__":
    main()
