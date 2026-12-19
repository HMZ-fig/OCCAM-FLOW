# OCCAM-FLOW v3

**A Strictly Layered, Self-Refuting World Model Architecture from Zero Neurons and Zero Priors**

**Author:** `XiaontOVO`  
**Zenodo Preprint (v1.0.0-restricted):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403994.svg)](https://doi.org/10.5281/zenodo.25403994) · https://zenodo.org/records/25403994  
**Preprint Files:** [`paper/OCCAM_FLOW_v3_Preprint.pdf`](paper/OCCAM_FLOW_v3_Preprint.pdf) · [`paper/OCCAM_FLOW_v3_Preprint.md`](paper/OCCAM_FLOW_v3_Preprint.md) · 3-Engine LaTeX (`paper/tex-source/`)  
**License:** MIT ([`LICENSE`](LICENSE))

---

## Overview

`OCCAM-FLOW v3` is a strictly three-layer modular architecture that grows sensory topology, frozen 8-bit execution reflexes, on-demand `int4` quantized neural dynamics preserving discontinuous residuals ($D_{\mathrm{res}}$), and closed-loop control skills online from **0 neurons**, **0 payload bits**, and a single scalar root $W^{(0)}$ — observing only raw port bytes, own actions $u_t$, and delayed binary outcomes (zero pretraining, zero ground-truth poses, zero rewards, zero hardcoded 2D grids).

### Three-Layer Modular Split (`occam_v3/`)

1. **Layer 1 — `occam_v3/axiom_core.py` (Permanently Frozen, Pure Python stdlib ONLY: `dataclasses`, `fractions`, `math`):**
   - Axiom I zero-prior causal port & scalar root $W^{(0)}$;
   - Axiom II single untyped `FlatBitPool(B_core, D_out)` with synchronous eviction, symmetric `int4` accounting, and hierarchical finite damping ($0 < b_{\mathrm{act}} \ll b_{\mathrm{topo}} < \infty$);
   - Axiom III unified evolution ledger $J(C;D) = c H(C) + \sum_i w_i H(Y_i \mid C) + a H(C \mid D) + b H(D \mid C)$ with `CoFundEscrow` and four `AtomicEdits`.
2. **Layer 2 — `occam_v3/referee_probe.py` (Sole Iteration Surface, Strictly Bifurcated):**
   - **Layer 2A (Immutable Axiom Red-Lines):** Convex-hull RIPr (`solve_ripr`, gap $< 10^{-9}$ bits, exact $0$ on switching-mirror/Noisy-TV decoys), exact-integer Ville-safe active refutation `RestartSupermartingaleR` ($\mathrm{UNIT}=2^{64}$), outward-rounded integer `DyadicSwitchbackPaidReferee` ($2^{1/4096}$ via 12 `isqrt` steps), `31–32 B` `EightPriceWidthTracker`, `MemoryEditVsPolicyEvaluator`, and non-i.i.d. `EarlyHandbackExposureCap` ($\le 49/1024$).
   - **Layer 2B (Safe Self-Adaptive Probes):** `AutoMacroStepCalibrator` + `LocalSNRNormalizer`, `OnlineMADPremiseGate`, `PolarMomentumGuard`, and `PowerOptimalFlagSelector`.
3. **Layer 3 — `occam_v3/emergent_organs.py` & `repro_bundle/` (Purely Emergent Organs):**
   - Emergent sensory topology from scrambled pixels ($R^2 = 0.9130$, `0%` decoy refinement);
   - Frozen `8b` execution reflexes (`623b -> 8b`, `77.9×` compression) & `meta_tower.py` (`318`-line stdlib kernel);
   - On-demand `int4` quantized predictors + preserved $D_{\mathrm{res}}$;
   - Closed-loop visual Push-T control (`pusht_g1/`, `pusht_g2/`).

---

## Cold-Verified Headline Results (Zero Pretraining, Zero Ground Truth)

| Benchmark | Metric | OCCAM-FLOW v3 | Strongest Comparator | Audit / Safeguards |
| :--- | :--- | :---: | :---: | :--- |
| **Standard 60-seed RGB Push-T (`g1`)** | Strict `IoU >= 0.85` (mean IoU) | **`59/60 (98.33%)`** (`0.9009`) | Fixed nominal oracle-pose `54/60 (90.0%)`; flat/ablation `0/60` | AST zero-GT `32/32`; `450` eps `max_disp == 0.0`; Stress `S1 85% / S2 90% (0/20 hijack) / S3 95%` |
| **Adversarial 4-Regime Push-T (`g2`)** | `IoU >= 0.70 / 0.80` (`>= 0.85`) | **`58/60 (96.7%)`** (`91.7%`) | `P1_t4` `61.7% / 41.7%` (`21.7%`), McNemar $p=5.72\times 10^{-6}$ | AST zero-leakage `28/28`; `0/15` ghost hijacks; `180` eps `max_disp == 0.0` |
| **Meta-Maintained Theory Tower (`g3`)** | 64-seed × 6-phase payoff / acc | **`392.10` / `87.52%`** (`318` lines stdlib) | Beats all 4 comparators **`12/12`** ($p \le 1.13\times 10^{-16}$) | `0/6,622` `PaidReferee` viol; `0` overflows; `0%` decoys |
| **Scrambled-Camera Topology (`e1`)** | Cross-scale sign acc / 2D $R^2$ | **`100.0%` / `0.9130`** | Unlearned scrambled `50.8%–59.7%` | `0/7,680` decoy bytes refined; `3.11M` substeps `max_disp == 0.0` |
| **Modular 3-Layer & Small-Scene (`wave40`)** | `H=8` rollout MSE / Null FP | **`6.51×` cut (`24/24`)** / **`4.54% <= 49/1024`** | 1-step MSE dormancy (`0%` growth); max-sep flag `41.38%` vs `47.51%` | AST Layer-1 stdlib-only; `0%` decoys; `0/24` uncontrollable false growth |
| **v3.1 Organ SDK + `BURST.md` Gates (`organ_sdk/`)** | Frozen reuse (`EnvB`/`EnvE2`) & Decoy FP | **`95.8%` / `87.5%`** reuse (**`14.2×` / `8.1×`** bit-tick cut), **`0/24`** decoy | Naive transfer `12.6×`–`39.2×` worse MSE; `NaiveMI` `24/24` decoy | `0.0` core weight delta; `0` forgetting on `EnvC` `D_res`; `0/9,600` `BURST` disc; `N(126)=4,096` |

---

## Honest Limitations & Breaking-Point Atlas

Our headline closed-loop control results (`98.3%` / `96.7%`) are validated on **2D planar rigid-body continuous `pymunk 7.2.0` RGB Push-T** with zero pretraining and zero ground truth — they are **not** yet validated on 3D high-DoF visual manipulation, deformable objects, or physical robot hardware. All proven failure modes are preserved verbatim in our benchmarks and preprint Section 4 (including `300`-tick causal identification floor, near-zero-friction ice glide, opaque corner curtains, $\sigma = 24$ SNR cliff, narrow `80`-u SE(2) keyhole slits, `97.64%` self-deception when removing Referee write-protection, exact finite-horizon break-even $T^* = 56$, flicker threshold $P^* = 36$, and exact oracle $s^* = 14$ cohort power wall).

---

## Quickstart & Cold Reproduction

```bash
pip install -r repro_bundle/requirements.txt

# Fast cold verification (~25s): AST Layer-1 check + occam_v3 Tests A-F + 318-line meta_tower 64-seed suite
python -B repro_bundle/verify_all.py

# v3.1 Organ SDK benchmark (~49s): WorldPort, 5-layer OrganCapsule, OrganBank bind-before-grow & BURST.md gates
python -B run_v31_sdk_benchmark.py

# Full continuous pymunk 7.2.0 reproduction (60-seed g1 + 60-seed g2 + scrambled-camera e1)
python -B repro_bundle/verify_all.py --full
```

---

## Repository Structure

```text
OCCAM-FLOW/
├── occam_v3/                        # Canonical 3-layer package (axiom_core, referee_probe, emergent_organs)
├── organ_sdk/                       # v3.1 Organ SDK: WorldPort, OrganCapsule, OrganBank, BURST.md gates
├── test_modular_and_small_scene.py  # Layer-isolation, small-scene awakening & Codex guard suite (Tests A-F)
├── run_v31_sdk_benchmark.py         # Cold-verified v3.1 Organ SDK + BURST.md 5-benchmark & 3-failure suite
├── repro_bundle/                    # Standalone cold-verification harness (g1, g2, g3, e1, verify_all.py)
├── paper/                           # Preprint PDF, Markdown, and 3-engine LaTeX source + 300-DPI figures
├── LICENSE                          # MIT License
└── README.md
```

---

## AI-Assistance Disclosure

`GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations, finite mathematical proofs, and `META_THEORY.md` / `pb_gcfa` verification checks; `Gemini 4 Neon (via Antigravity)` assisted in architectural implementation, experimental prototyping, automated code verification, figure generation, and manuscript drafting. Human author (`XiaontOVO`) retains full attribution, verification ownership, and scientific responsibility.
