# OCCAM-FLOW v3 Standalone Reproducibility Bundle (v1.0.0-restricted)

This self-contained directory reproduces the three-layer modular architecture, AST isolation audits, Layer-2 red-line proofs, standalone 318-line Meta-Maintained Theory Tower kernel, and 2D planar `pymunk 7.2.0` benchmarks reported in `OCCAM_FLOW_v3_Preprint.pdf`.

## Directory Layout

- `occam_v3/` — Strictly layered modular architecture:
  - `axiom_core.py` (Layer 1, permanently frozen, pure stdlib ONLY: `dataclasses`, `fractions`, `math`)
  - `referee_probe.py` (Layer 2A immutable axiom red-lines + Layer 2B self-adaptive probes; stdlib + Layer 1 ONLY)
  - `emergent_organs.py` (Layer 3 purely emergent organs from `0` neurons and scalar root `W^(0)`)
- `test_modular_and_small_scene.py` — Full cold verification of `occam_v3/` (Tests A–F + honest failure boundaries F1–F4).
- `meta_tower.py` + `check_meta_tower.py` — Standalone 318-line pure-stdlib Meta-Maintained Theory Tower kernel and 64-seed × 6-phase benchmark (`12/12` paired comparator wins, `0/6,622` prefix violations).
- `pusht_g1/run_exp.py` — Standard 60-seed + stress RGB Push-T (`59/60 = 98.33%` @ `IoU >= 0.85`).
- `pusht_g2/run_exp.py` — Fresh 4-regime adversarial RGB Push-T (`58/60 = 96.7%`, `0/15` hijacks).
- `scrambled_e1/run_exp.py` — Scrambled-camera emergent topology from scalar `W^(0)` (`100.0%` recovery, 2D `R^2 = 0.9130`).
- `verify_all.py` — One-command cold verifier (`< 40s` default; `--full` runs all `pymunk` suites).

## Quick Cold Verification

```bash
pip install -r repro_bundle/requirements.txt
python -B repro_bundle/verify_all.py
```

To run the full multi-hundred-episode `pymunk 7.2.0` RGB physics suites (~10 min on a multi-core CPU):

```bash
python -B repro_bundle/verify_all.py --full
```

If `pymunk` is installed in a custom directory, pass it via `OCCAM_EXTRA_SYS_PATH`.
