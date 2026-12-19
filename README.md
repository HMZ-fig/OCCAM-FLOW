# OCCAM-FLOW v4.0

**A Strictly Layered, Self-Refuting World Model Architecture from Zero Neurons and Zero Priors**

**Author:** `XiaontOVO`  
**Zenodo Preprint (v1.0.0-restricted):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403994.svg)](https://doi.org/10.5281/zenodo.25403994) · https://zenodo.org/records/25403994  
**Theory-to-Operator Provenance Map (`75` Operators · `87` AST-Verified Symbols):** [`THEORY_TO_OPERATOR_MAP.md`](THEORY_TO_OPERATOR_MAP.md) · [`operator_registry.json`](operator_registry.json)  
**Preprint Files:** [`paper/OCCAM_FLOW_v3_Preprint.pdf`](paper/OCCAM_FLOW_v3_Preprint.pdf) · [`paper/OCCAM_FLOW_v3_Preprint.md`](paper/OCCAM_FLOW_v3_Preprint.md) · 3-Engine LaTeX (`paper/tex-source/`)  
**License:** MIT ([`LICENSE`](LICENSE))

---

## Overview

`OCCAM-FLOW v4.0` is a strictly three-layer modular architecture grounded in **Axioms I–III** (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) and backed by a **41-card finite-information theory canon (`C01`–`C41`)** verified by **`23,547`** pure-stdlib `Fraction` checks (`C25`–`C41`, `0` discrepancies) plus **`264`** core Codex checks. It grows sensory topology, frozen 8-bit execution reflexes, `int4` quantized neural dynamics preserving discontinuous residuals ($D_{\mathrm{res}}$), episodic memory, and closed-loop control skills online from **0 neurons**, **0 payload bits**, and a single scalar root $W^{(0)}$ — observing only raw port bytes / RGB pixels, own actions $u_t$, and outcomes.

### Three-Layer Modular Split (`occam_v3/`)

1. **Layer 1 — `occam_v3/axiom_core.py` (Permanently Frozen, Pure Python stdlib ONLY: `dataclasses`, `fractions`, `math`):**
   - Axiom I zero-prior causal port & scalar root $W^{(0)}$;
   - Axiom II single untyped `FlatBitPool(B_core, D_out)` with synchronous eviction, symmetric `int4` accounting, and hierarchical finite damping ($0 < b_{\mathrm{act}} \ll b_{\mathrm{topo}} < \infty$);
   - Axiom III unified evolution ledger $J(C;D) = c H(C) + \sum_i w_i H(Y_i \mid C) + a H(C \mid D) + b H(D \mid C)$ with `CoFundEscrow` and four `AtomicEdits`.
2. **Layer 2A — Write-Locked Theorem Firewalls (`referee_probe.py`, `carriage_deferral_gates.py`, `codex_gems_firewall.py`, `frontier_guards.py`, `wave3_temporal_modal_guards.py`, `wave4_constraint_guards.py`):**
   - Pure-stdlib exact guards (`mutable_online = False`): convex-hull RIPr (`solve_ripr`), exact-integer `RestartSupermartingaleR` ($\mathrm{UNIT}=2^{64}$), `DyadicSwitchbackPaidReferee`, `CARRIAGE`/`DEFERRAL` cut & regret gates, `ImaginationHorizonGuard` (`C25`), `IrreversibilityBarrierGate` (`C26`), `ComputeAwarePriceLedger` (`C27`), `AdversarialProtocolGuard` + `MinimalKernelInvariantChecker` (`C29`), Wave-3 temporal/modal/consolidation/event-port guards (`C32`–`C36`), and **Wave-4 structural-constraint monitors (`C37`–`C41`)**: `GlobalCouplingLyapunovMonitor`, `FiniteSampleMarginAndInterferenceGuard`, `SlotVsFieldRenormalizationGate`, `ExternalMemoryAndToolViabilityGate`, and `EcologicalCascadeAndInheritanceGuard`.
3. **Layer 2B — Adaptive Probes & Developmental Induction (`developmental_induction.py`, `learnable_bridge.py`, `frontier_probers.py`, `codex_gems_probers.py`):**
   - 4 pure information-theoretic Morphogen Induction Fields (`HorizonDemandSpectrum`, `DampingSpectrumPool`, `ResidualNicheExcluder`, `ActionGroupSwitchbackInducer`), `LearnableBridge` (`100.0%` binary cut recovery across 8 seeds), `MixtureBitGainMeter` (`C26`), BCH `[15,5,7]` sparse interaction prober & $B_d$ `ActiveCarrierBinder` (`C28`), and `PatchRIPrFirewall` (`w44b`).
4. **Layer 3 — Purely Emergent Organs & Benchmarks (`emergent_organs.py`, `organ_sdk/`, `benchmarks/`):**
   - Emergent sensory topology, v3.1 `OrganBank`, `PersistentOrganCurriculumBank`, `SoftRefutationBank` + `RecurrentLatentOrgan` (`w44a`), `GrowingLatentWorldModel` (`w44b`, `4.0M`b CUDA), and integrated `OccamWorldModelV5` (`WM v5` with `TDLambdaValueCritic` + `BilledEpisodicMemory`).

---

## Cold-Verified Headline Results (`v4.0`, Zero Pretraining, Zero Ground Truth)

| Benchmark | Metric | OCCAM-FLOW (`v4.0`) | Strongest Comparator | Audit / Safeguards |
| :--- | :--- | :---: | :---: | :--- |
| **Integrated `WM v5` (`wm_v5_integrated/`)** | Sparse 30-step goal / 40-step POMDP / Cliff-trap / $B_8$ bind | **`87.5%`** / **`100.0%` (`144/144`)** / **`0.0%` trap** / **`33.3×` (`650×` wall)** | `0.0%` NoCritic / `52.8%` NoMemory / `83.3%–100%` Greedy & NoIrrev | Welds `7/7` live operators; `0` overflows; `8/8` broken-carrier Paid Abort (`0` neg transfer) |
| **6-DoF Latent Imagination WM on GPU (`w44b`, `4.0M`b)** | L4 `15.84K` `cheetah/run` / T4 `cartpole` / Cross-Shift / Cross-Task | **`108.34 ± 22.39`** (peak **`165.07`**, `7.34×` Rand) / **`189.52`** (`5.59×`) / **`43.83`** (`16.5×` vs wipe) / **`57.02`** (`+20.1%`) | `Random 14.77` / `ScratchWipe 2.65` / `Walker Scratch 47.48` *(see candid 4K `NoisyTV` note below)* | AST zero-`qpos/qvel`; **`100%`** decoy rej (`0` leaked across 4 tasks); `F1` **`0`b** noise refusal; `0` overflows (`28` runs) |
| **Wave 3 & Wave 4 Pure-Stdlib Guards (`C32`–`C41`)** | Exact `Fraction` constraint & counterexample checks | **`8,974`** checks (`3,101` W3 + `5,873` W4; **`23,547`** total `C25`–`C41`) | `0` discrepancies (`EXIT=0`, pure stdlib AST verified) | Covers options, excursions, grounding, consolidation, Lyapunov/curl, finite-sample RIPr, RG fields, tools & ecology |
| **Standard & Adversarial Push-T (`g1`, `g2`) + `gym-pusht`** | Strict `IoU >= 0.85` / official `>= 0.85` (`> 0.95`) | **`98.3%`** (`g1`), **`96.7%`** (`g2`); official **`82.3%`** (**`53.1%`**) | Nominal oracle `90.0%`; `NO_GUARD` `5.2%` (`R2` `24-0-0`) | AST zero-GT `PASS`; `0/35` distractor hijacks |
| **Official `dm_control` (`w42`, `w44a`, `w44c`)** | Real wake / Shift `R4` / Blackout / 6-DoF induction | `12/12` wake (`4.74×`); `R4` **`242.1 vs 222.1`**; **`1.90×`** blackout MSE; **`3/3` niches (`17.5×`)** & **`3.84×`** Ep `1..4` | `Legacy 0/12`; `NoRIPr` `117.9×` worse on `reacher` & `83.3%` decoy leak | AST zero-`qpos/qvel`; `0%` decoy leakage; `0.0` frozen core drift |
| **Meta-Tower (`g3`) & Primal-Dual Scaling + Organ SDK** | 64-seed payoff / Emergent bits / Frozen reuse | **`392.10` (`87.52%`)** / `552b -> 171.9Kb` (`0%` decoy) / **`95.8%`** reuse (`14.2×–364×` cut) | Beats all 4 comparators `12/12`; beats `Fixed_Dense` on `W3` (`1.42×`) | `318`-line stdlib Meta-Tower; `0/6,622` `PaidReferee` viol; `0` overflows |

---

## Honest Limitations & Breaking-Point Atlas

- **4K-Step `w44b` GPU Variance & `500K`-Step SOTA Gap:** In the 4,000-step T4 sweep ([`benchmarks/latent_wm_6dof/COLAB_GPU_WM_REPORT.md`](benchmarks/latent_wm_6dof/COLAB_GPU_WM_REPORT.md)), `OCCAM_LatentWM` grew aggressively to `3.44M` `int4` bits (`1,402` neurons) in only `4,000` frames and used short `H=8` MPPI without a terminal Critic, allowing `OFF_NoRIPr` (despite `0%` decoy rejection) to match/exceed 2-seed `NoisyTV` eval return on `cheetah`/`walker`/`cartpole` while sparse `reacher/hard` stalled at `4.5–7.0`. This exact failure directly motivates fusing `WM v5`'s `TDLambdaValueCritic` + Wave 4 `C38`'s `FiniteSampleMarginAndInterferenceGuard` into `w44b`'s CUDA backbone and scaling from `16K` (`108.34` mean / `165.07` peak) toward `500K`-step DreamerV3/TD-MPC2 (`~780–820`).
- **Scope:** Headline control benchmarks cover 2D Push-T, official `gym-pusht`, official `dm_control` MuJoCo (`cartpole`, `reacher`, `cheetah`, `walker`), and controlled POMDP/cliff/carrier-binding tasks; real-world 3D physical robot hardware remains open future work. All negative findings and failure modes are documented verbatim.

---

## Quickstart & Cold Reproduction

```bash
pip install -r repro_bundle/requirements.txt

# 1. Zero-dependency AST Theory-to-Operator Registry audit (verifies Layer 1 stdlib-only & 75 registered operators)
python -I -B operator_registry.py --check

# 2. Pure-stdlib Wave 3 & Wave 4 Layer 2A constraint guard suites (< 1s total)
python -I -B benchmarks/developmental_induction/test_wave3_guards.py
python -I -B benchmarks/developmental_induction/test_wave4_guards.py

# 3. Integrated WM v5 closed-loop prototype (welds 7/7 live occam_v3 operators + TDLambdaValueCritic + BilledEpisodicMemory)
python -B benchmarks/wm_v5_integrated/test_wm_v5_integrated.py

# 4. Fast core verification (~25s): AST Layer-1 check + occam_v3 Tests A-F + 318-line meta_tower 64-seed suite
python -B repro_bundle/verify_all.py

# 5. Official third-party & GPU suites (requires: gymnasium gym-pusht mujoco dm-control torch)
python -B benchmarks/official_gym_pusht/eval_official_gym_pusht.py
python -B benchmarks/official_dmc_closed_loop/eval_official_dmc.py
python -B benchmarks/latent_wm_6dof/run_w44b_wm.py --smoke
```

---

## AI-Assistance Disclosure

`GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations, finite mathematical proofs, and `META_THEORY.md` / `pb_gcfa` verification checks; `Gemini 4 Neon (via Antigravity)` assisted in Waves 1–4 constraint extensions (`C25`–`C41`), architectural implementation, GPU/CPU verification, figure generation, and manuscript drafting. Human author (`XiaontOVO`) retains full attribution, verification ownership, and scientific responsibility.
