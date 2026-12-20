# OCCAM-FLOW

[Theory tree](theory_tree/README.md) · [Three-layer contract](versions/README.md) · [Integer algorithm](versions/REFERENCE_ALGORITHM.md) · [v6.0](versions/v6.0/README.md) · [Pixel benchmark](benchmarks/v6_dmc/README.md) · [Run ledger](benchmarks/v6_dmc/RESULTS.md)

OCCAM-FLOW studies how a finite agent can learn which parts of its observations matter for the effects of its actions. The [v6.0 reference implementation](versions/v6.0/) learns delayed binary responses and audits a proposed update on fresh trials. It uses integer arithmetic and the Python standard library.

Run the reference checks from the repository root with Python 3.10 or later.

```sh
python -I -B versions/checks/check_axioms.py
python -B versions/v6.0/test_v60.py
python -B versions/v6.0/run_v60.py --scene joint --seeds 42
```

The separate [Cartpole swing-up experiment](benchmarks/v6_dmc/README.md) uses the v6.0 evidence arithmetic with a task-specific visual reader and a local feedback controller. Training uses environment rewards. The [results](benchmarks/v6_dmc/RESULTS.md) include failed trials, paired reruns, fresh seeds and replayable policies. The experiment tests one task and does not establish a cross-task ranking.

The public benchmark runner covers checks available in this checkout. Historical research-only checks and local archives are outside this release. The earlier v5 overview and reproduction instructions follow below.

---

## OCCAM-FLOW v5.0

**A Strictly Layered, Self-Refuting World Model Architecture from Zero Neurons and Zero Priors — Grand Theory Closure (`C01`–`C47`) & 5-Primitive Vectorized `v5` Architecture**

**Author:** `XiaontOVO`  
**Zenodo Preprint (v1.0.0-restricted):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403994.svg)](https://doi.org/10.5281/zenodo.25403994) · https://zenodo.org/records/25403994  
**`OCCAM-FLOW v5` Architecture Spec:** [`occam_v5/ARCHITECTURE_V5.md`](occam_v5/ARCHITECTURE_V5.md)  
**Theory-to-Operator Provenance Map (`84` Operators · `110` AST-Verified Symbols):** [`THEORY_TO_OPERATOR_MAP.md`](THEORY_TO_OPERATOR_MAP.md) · [`operator_registry.json`](operator_registry.json)  
**Preprint Files:** [`paper/OCCAM_FLOW_v3_Preprint.pdf`](paper/OCCAM_FLOW_v3_Preprint.pdf) · [`paper/OCCAM_FLOW_v3_Preprint.md`](paper/OCCAM_FLOW_v3_Preprint.md) · 3-Engine LaTeX (`paper/tex-source/`)  
**License:** MIT ([`LICENSE`](LICENSE))

---

## Overview

`OCCAM-FLOW v5.0` is a strictly three-layer modular architecture grounded in **Axioms I–III** (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) and backed by the **47-card Grand Theory Closure (`C01`–`C47`, `6` Master Laws, `5` Physics-Grounded Engineering Contracts `W1`–`W5`)** verified by **`27,681`** pure-stdlib `Fraction` checks (`C25`–`C47`, `0` discrepancies) plus **`264`** core Codex checks. In `v5.0`, the entire core kernel collapses cleanly into **5 irreducible pure-stdlib primitives + 3 zero-JSON vectorized/apoptosis systems engines** (`occam_v5/`) without altering a single byte of Layer 1 (`occam_v3/axiom_core.py`).

### Clean-Slate `occam_v5/` Engine (Strictly Respecting Layers 1–3)

- **Pure-Stdlib Write-Locked Core (`6` AST-Audited Modules, Zero `numpy`/`torch`/`json`):**
  1. `occam_v5/immutable_kernel.py` — `ImmutableKernel` (`C29` write-locked $\mathcal{K}_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ + boot-time AST audit)
  2. `occam_v5/lyapunov_ledger.py` — `UnifiedLyapunovLedger` (`C42`) + `OrganDAGLedger` (`C46` Picard Min-Cut, Conservative Lindahl Flow, Cascade-Safe Edits)
  3. `occam_v5/quotient_cell.py` — `CausalQuotientCell` (`C43` unified Space–Time 4-phase cell + Axiom-I causal arrow firewall)
  4. `occam_v5/imagination_planner.py` — `CertifiedImaginationPlanner` + `FourWayTickArbiter` (`C44` `ACT/PROBE/GROW/SLEEP` + `R`-Interrupt)
  5. `occam_v5/port_bridge.py` — `PortBridge` + `NeuralInt4ContractAuditor` (`C45` `I1`–`I4` + `C47` `PhysicsPriorSpec` `W1`–`W5` + `GF(16)` MAC)
  6. `occam_v5/bootstrap_apoptosis.py` — `CompactPoolIndex` (`18.0` B/slot, `4.99×` smaller than JSON) + `BootstrapApoptosisManager` (`100%` multi-tick `D_out` L3 scaffold apoptosis, `C29`-immune)
- **Layer 3 PyTorch/CUDA Physics-Grounded Realization & Vectorized Systems Arenas:**
  - `occam_v5/world_model_v5.py` — `OccamV5WorldModel`, `DissipativeInt4Organ`, `VisualPatchRIPrFirewall`
  - `occam_v5/packed_int4_arena.py` — True physical `2×int4 → 1×uint8` `PackedOrganArena` (**`7.97×`** RAM compression, **`4.89×`–`5.99×`** batched CPU speedup, zero-JSON `OCV5ARNA` binary **`37.62×`** smaller than float32 JSON, `0.0` exact reload diff)
  - `occam_v5/vectorized_memory_critic.py` — GPU-ready `VectorizedEpisodicArena` (**`202×`–`251×`** CPU recall speedup) + dual-mode `VectorizedTDLambdaCritic` (`100% vs 0%` sparse goal; **`52.72×`** post-`int4` neural MSE cut, **`21.36×`** honest scratchpad compression)

---

## Cold-Verified Headline Results (`v5.0`, Zero Pretraining, Zero Ground Truth)

| Benchmark | Metric | OCCAM-FLOW (`v5.0`) | Strongest Comparator | Audit / Safeguards |
| :--- | :--- | :---: | :---: | :--- |
| **`OCCAM-FLOW v5` Core (`benchmarks/occam_v5_core/`)** | Premature growth MSE / Sparse goal / 32-step POMDP / Cliff / `R`-Interrupt / `dm_control` `64×64×3` RGB | **`13.61×` lower MSE** / **`95.0%`** / **`100.0%`** / **`0.0%` trap** / **`2`-tick (`0.0` drift, `82.97×`)** / **`100%` (`16/16`) decoy rej** | Greedy growth / `0.0%` NoCritic / `48.0%` NoMem / `100%` Greedy cliff | `6/6` pure-stdlib AST audit; `0` GT leaks; `F1 = 0`b pure noise refusal; `0` overflows |
| **`v5` Systems & Apoptosis (`E1`–`E3`)** | Physical `uint8` `int4` compression & speedup / Episodic speedup / Pool slot size & apoptosis | **`7.97×` RAM (`37.62×` vs fp32 JSON), `4.89×`–`5.99×`** / **`202×`–`251×` (`100%` POMDP, `52.72×` int4 critic)** / **`18.0` B/slot (`100%` bit recovery)** | Python-loop / float32 JSON / unvectorized list | AST zero-loop & zero-JSON checks; `6/6` binary + `7/7` index + `C29` tamper blocked |
| **6-DoF Latent Imagination WM on GPU (`w44b`, `4.0M`b)** | L4 `15.84K` `cheetah/run` / T4 `cartpole` / Cross-Shift / Cross-Task | **`108.34 ± 22.39`** (peak **`165.07`**, `7.34×` Rand) / **`189.52`** (`5.59×`) / **`43.83`** (`16.5×` vs wipe) / **`57.02`** (`+20.1%`) | `Random 14.77` / `ScratchWipe 2.65` / `Walker Scratch 47.48` | AST zero-`qpos/qvel`; **`100%`** decoy rej (`0` leaked across 4 tasks); `F1` **`0`b** noise refusal; `0` overflows (`28` runs) |
| **Standard & Adversarial Push-T (`g1`, `g2`) + `gym-pusht`** | Strict `IoU >= 0.85` / official `>= 0.85` (`> 0.95`) | **`98.3%`** (`g1`), **`96.7%`** (`g2`); official **`82.3%`** (**`53.1%`**) | Nominal oracle `90.0%`; `NO_GUARD` `5.2%` (`R2` `24-0-0`) | AST zero-GT `PASS`; `0/35` distractor hijacks |
| **Official `dm_control` (`w42`, `w44a`, `w44c`)** | Real wake / Shift `R4` / Blackout / 6-DoF induction | `12/12` wake (`4.74×`); `R4` **`242.1 vs 222.1`**; **`1.90×`** blackout MSE; **`3/3` niches (`17.5×`)** & **`3.84×`** Ep `1..4` | `Legacy 0/12`; `NoRIPr` `117.9×` worse on `reacher` & `83.3%` decoy leak | AST zero-`qpos/qvel`; `0%` decoy leakage; `0.0` frozen core drift |

---

## Quickstart & Cold Reproduction

```bash
pip install -r repro_bundle/requirements.txt

# 1. Zero-dependency AST Theory-to-Operator Registry audit (84 operators / 110 symbols)
python -I -B operator_registry.py --check

# 2. Pure-stdlib OCCAM-FLOW v5 core & L3 Bootstrap Apoptosis (< 1s, zero torch)
python -I -B benchmarks/occam_v5_core/test_v5_architecture.py --stdlib-only
python -I -B benchmarks/occam_v5_core/test_bootstrap_apoptosis.py

# 3. Full OCCAM-FLOW v5 Neural, Packed uint8 int4 Arena & Vectorized Memory/Critic Suites (~30s CPU)
python -B benchmarks/occam_v5_core/test_v5_architecture.py
python -B benchmarks/occam_v5_core/test_packed_int4_arena.py
python -B benchmarks/occam_v5_core/test_vectorized_memory_critic.py

# 4. Core v3/v4 verification (~25s): AST Layer-1 check + occam_v3 Tests A-F + 318-line meta_tower
python -B repro_bundle/verify_all.py
```

---

## AI-Assistance Disclosure

`GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations, finite mathematical proofs, and `META_THEORY.md` / `pb_gcfa` verification checks; `Gemini 4 Neon (via Antigravity)` assisted in Waves 1–4 & Phase-1 Grand Theory Closure (`C25`–`C47`), the `OCCAM-FLOW v5` 5-primitive & systems architecture, GPU/CPU verification, figure generation, and manuscript drafting. Human author (`XiaontOVO`) retains full attribution, verification ownership, and scientific responsibility.
