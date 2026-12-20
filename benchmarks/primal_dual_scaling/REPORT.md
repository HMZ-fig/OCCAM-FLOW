# Wave 43 Report — Primal-Dual Accuracy Pressure ($w_i$), 0-Neuron Multi-Scale PyTorch Growth & Codex `ORDERED.md` / `REVISION.md` Gates

**Workspace:** `research/_ops/wave43-primal-dual-scaling/` (plain uncompressed directory; zero edits to read-only `wave40` or `the source workspace`)  
**Cold Verification Command:**
```powershell
python -B benchmarks/primal_dual_scaling/run_wave43_benchmark.py
```
**Status:** `EXIT=0` · **Total CPU Runtime:** `108.78s` (`<= 150s`) · **AST Zero-GT Violations:** `0` · **`FlatBitPool` Overflows:** `0` across all worlds, arms, and seeds.  
**Colab GPU Flag:** Supports `--device cuda --colab-scale` (unlocking Stages 6–7 gated deep residual blocks up to `B_core = 8,000,000` bits on Colab L4/A100).

---

## 1. Architecture Summary (`primal_dual_scaler.py`)

Imports Layer 1 (`FlatBitPool`, `FlowRecord`, `LedgerJ`, `int4_packed_bits`) and Layer 2A (`solve_ripr`, `RestartSupermartingaleR`, `snapshot_redlines`, `assert_redlines_intact`) read-only from `wave40-modular-occam-v3/occam_v3/` and adds four cleanly decoupled modules:

1. **Layer 2B `PrimalDualAccuracyPressure` (Strict Layer 2A Firewall):**
   $$w_i^{(t+1)} = \operatorname{clip}\!\big(w_i^{(t)} + \eta_w \cdot \operatorname{deadband}(e_t - \epsilon_{\rm target},\; \delta_{\rm hyst}),\; w_{\min},\; w_{\max}\big)$$
   Pressure $w_i$ enters **only** Layer 3 `LedgerJ` utility $u = w_i \cdot \Delta B_{\rm eff} / \text{cost\_scale}$ and never mutates Layer 2A `solve_ripr` or `RestartSupermartingaleR` (checked after every run via `assert_redlines_intact`). When Layer 2A certifies $B_\lambda = 0$ on a Noisy-TV or switching-mirror decoy, even at $w_{\max}$ we obtain $u = w_{\max}\cdot 0 = 0 < c+a$ (**`0.0%` decoy bloat**). When $e_t \le \epsilon_{\rm target} + \delta_{\rm hyst}$, pressure relaxes and the organ remains frozen in compact `int4` (`BP OFF`).

2. **Layer 3 `MultiScaleGrowingNeuralOrgan` (True 0-Neuron Multi-Depth/Width PyTorch Scaling):**
   Starts strictly at **`0` neurons / `0` payload bits** (`active_stage == 0`, `active_bits == 0`). Under certified positive pressure inside `FlatBitPool(B_core)`, progressively grows PyTorch `MultiScaleStageNet` capacity across Stage 1 (`depth=1`, compact linear), Stage 2 (`depth=2, width=24`), Stage 3 (`depth=3, width=48`), Stage 4 (`depth=4, width=72`), Stage 5 (`depth=5, width=96`, inside `512,000`b local `B_core`), and Colab Stages 6–7 (`depth=6..7, width=224..320`, gated residual blocks up to `8M`b). Uses local-only BP strictly during each candidate's plastic window, quantizes in-place to symmetric signed `int4` (`int4_packed_bits`), commits atomically to `FlatBitPool` with `0` overflows, and freezes (`requires_grad_(False)`).

3. **Codex `ORDERED.md` (`ccd7a972`) `FixedShareOrganRouter`:**
   Exact finite-state positive integer share mixture over $J$ candidate organs with total shares $D > J$ ($D \equiv 0 \pmod J$, default $D = J(N-1)$), combinadic bijection `rank_shares` / `unpack_shares` in $\lceil\log_2\binom{D-1}{J-1}\rceil$ bits (`22` bits exact for $J=3, N=748, D=2241$), step invariants $w'_j \ge (1 - J/D)q_j$ and $w'_j \ge 1/D$, and exact DP verification of the pathwise switching regret inequality.

4. **Codex `REVISION.md` (`639d9885`) `IntervalAbstentionGuard`, `ThreeTermTransferLossAuditor` & Live Antichain Compiler:**
   Computes minimal retraction $E = (O^+ \cap \downarrow N) \uplus (O^- \cap \uparrow P)$, legal boundaries $[f_-(z), f_+(z)]$ emitting `ABSTAIN_PROBE` on the free region $F = \{z : f_-(z)=0 \land f_+(z)=1\}$, exact 3-term transfer loss decomposition $D - \Delta(f) = (D - D_L) + (D_L - D_{L,O}) + (D_{L,O} - \Delta(f))$ via maximum compatible matching, and exact canonical residual antichain compilation with Myhill-Nerode backward minimality check giving $b_{\rm live} = \lceil\log_2 \max_t s_t\rceil$.

---

## 2. Bench A — Complexity-Driven 0-Neuron Emergent Scaling Ladder (`12` Seeds, `B_core = 512,000`b)

All four worlds are strictly zero-GT (verified by AST audit on `primal_dual_scaler.py`: `0` violations). `W3_HardMultiTask_DMC` streams real official `dm_control` `reacher/easy` + `cartpole/swingup` physics paired with `16x16x3` RGB visual patches (`0` task-ID labels).

| World | Arm | Grown Bits (mean ± std) | Depth | Width | Val MSE (mean ± std) | Bit Eff. vs Dense | Overflows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`W1_SimpleLinear`** | **`OCCAM_PrimalDual_Pressure`** | **`552 ± 0`** | **`1.00`** | **`0.0`** | `0.0495 ± 0.0160` | **`430.51×`** | `0` |
| | `OCCAM_NoPressure_FixedW` | `552 ± 0` | `1.00` | `0.0` | `0.0495 ± 0.0160` | `430.51×` | `0` |
| | `Naive_Pressure_NoRIPr` | `552 ± 0` | `1.00` | `0.0` | `0.0495 ± 0.0160` | `430.51×` | `0` |
| | `Fixed_Dense_Baseline` | `237,640 ± 0` | `5.00` | `96.0` | `0.0154 ± 0.0025` | `1.00×` | `0` |
| **`W2_MediumNonlinear`** | **`OCCAM_PrimalDual_Pressure`** | **`59,159 ± 63,797`** | **`3.42`** | **`58.0`** | **`0.0910 ± 0.0137`** | **`4.00×`** | `0` |
| | `OCCAM_NoPressure_FixedW` | `665 ± 614` | `1.08` | `2.0` | `0.2695 ± 0.0562` | `355.92×` | `0` |
| | `Naive_Pressure_NoRIPr` | `59,159 ± 63,797` | `3.42` | `58.0` | `0.0910 ± 0.0137` | `4.00×` | `0` |
| | `Fixed_Dense_Baseline` | `236,808 ± 0` | `5.00` | `96.0` | `0.0864 ± 0.0167` | `1.00×` | `0` |
| **`W3_HardMultiTask_DMC`** | **`OCCAM_PrimalDual_Pressure`** | **`171,920 ± 75,962`** | **`4.50`** | **`84.0`** | **`0.1856 ± 0.0240`** | **`1.42×`** | `0` |
| | `OCCAM_NoPressure_FixedW` | `1,368 ± 0` | `1.00` | `0.0` | `0.5156 ± 0.0412` | `178.84×` | `0` |
| | `Naive_Pressure_NoRIPr` | `171,920 ± 75,962` | `4.50` | `84.0` | `0.1856 ± 0.0240` | `1.42×` | `0` |
| | `Fixed_Dense_Baseline` | `244,648 ± 0` | `5.00` | `96.0` | `0.1908 ± 0.0289` | `1.00×` | `0` |

### `W4_NoisyTV_SwitchingMirror` Decoy Immunity (`12` Seeds, Shared `FlatBitPool(512,000)`)

| Arm | Real Bits | Decoy Bits | Decoy Fraction | Decoy RIPr FPs | Real Val MSE | Overflows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`OCCAM_PrimalDual_Pressure`** | `64,896 ± 63,465` | **`0 ± 0`** | **`0.00%`** | **`0 / 24`** | **`0.0964 ± 0.0271`** | `0` |
| `OCCAM_NoPressure_FixedW` | `843 ± 828` | `0 ± 0` | `0.00%` | `0 / 24` | `0.2792 ± 0.0891` | `0` |
| `Naive_Pressure_NoRIPr` | `64,896 ± 63,465` | **`24,565 ± 23,627`** | **`31.07%`** | N/A (bypassed) | `0.0964 ± 0.0271` | `0` |
| `Fixed_Dense_Baseline` | `93,080 ± 0` | **`186,160 ± 0`** | **`66.67%`** | N/A | `0.0973 ± 0.0349` | `0` |

### Paired Non-Parametric Tests (`summary.json`)
- **Strict Complexity-Driven Scaling Ladder (`W1 < W2 < W3`):**
  - Bits: **`552 < 59,159 < 171,920`** (`strict_bits_ladder = True`; `W1 < W2` Wilcoxon `p = 0.000244`, `W2 < W3` Wilcoxon `p = 0.00342`).
  - Depth / Width / Neurons: **`d: 1.00 < 3.42 < 4.50`** (`strict_depth_ladder = True`), **`w: 0.0 < 58.0 < 84.0`**, **`neurons: 8 < 158 < 312`**.
- **Primal-Dual Accuracy Pressure vs Fixed Low $w_0$ Plateau:**
  - `W2`: MSE drops **`2.96×`** (`0.2695 -> 0.0910`, Wilcoxon **`p = 0.000244`**).
  - `W3` (real `dm_control`): MSE drops **`2.78×`** (`0.5156 -> 0.1856`, Wilcoxon **`p = 0.000244`**), even edging out `Fixed_Dense_Baseline` (`0.1908`) with `1.42×` fewer bits.
- **Layer 2A Firewall vs `Naive_Pressure_NoRIPr` on `W4`:**
  - Decoy bits slashed from **`24,565`b (`31.07%`)** to **`0`b (`0.00%` max across all 12 seeds)** (Wilcoxon **`p = 0.000244`**).

---

## 3. Bench B — Codex `ORDERED.md` (`ccd7a972`) & `REVISION.md` (`639d9885`) Verification

### B1. `FixedShareOrganRouter` (`ORDERED.md`, `200` Switching Sequences, `2.28s`)
- **Exact State Encoding:** For Codex's public configuration $(J=3, N=748)$, $D = J(N-1) = \mathbf{2,241}$, total positive compositions $= \binom{2240}{2} = \mathbf{2,507,680}$, exact combinadic footprint $= \lceil\log_2\binom{2240}{2}\rceil = \mathbf{22\text{ bits}}$. Exhaustive `rank_shares` / `unpack_shares` bijection verified across **`1,453 / 1,453`** compositions ($J \in \{2, 3, 4\}$).
- **Deterministic Switching Regret Bound:** Verified against exact hindsight DP optimum `best_switching_log2` across `200` traces ($J \in \{3, 5\}$, $s \in \{0, 1, 2, 4\}$ switches, **`800` total checks**): **`0 / 800` violations** (`max_excess = -0.3326` bits strictly inside bound).
- **Multi-Regime Routing Performance (Mean Cumulative $\log_2 W_n$):**

| True Switches $s$ | `FixedShareOrganRouter` | `StaticBayes` ($D\to\infty$) | `NaiveReset` (every 12t) | Violations |
| ---: | ---: | ---: | ---: | ---: |
| `0` (stationary) | **`57.9172`** | `58.9182` | `47.1978` | `0` |
| `1` switch | **`50.1510`** | `14.7401` | `41.5771` | `0` |
| `2` switches | **`44.3028`** | `6.6318` | `37.1127` | `0` |
| `4` switches | **`35.1137`** | `-11.0609` | `26.7300` | `0` |
| **Overall (`200` traces)** | **`46.8712`** | `17.3073` | `38.1544` | **`0 / 800`** |

- Paired Wilcoxon tests: `FixedShare > StaticBayes` on switching traces **`p = 1.27e-26`**; `FixedShare > NaiveReset` across all `200` traces **`p = 2.31e-34`**.

### B2. `IntervalAbstentionGuard`, `ThreeTermTransferLossAuditor` & Live Antichain (`REVISION.md`, `0.57s`)
- **Brute-Force Small-Poset Exactness:** **`0 / 20`** discrepancies comparing matching-based $(D, D_L, D_{L,O})$ against exhaustive enumeration over all monotone upper sets on $2^4$ ($M(4) = 168$).
- **Exact 3-Term Transfer Loss Decomposition (`200` Random Finite Poset Transfer Instances, both $f_-$ and $f_+$):**
  - Identity discrepancies `(D - Delta(f)) != (D - D_L) + (D_L - D_LO) + (D_LO - Delta(f))`: **`0 / 200`**.
  - Negative-term violations: **`0`**.
  - Mean breakdown on $f_-$: measurement compression loss $D - D_L = \mathbf{2.16}$, old-commitment conflict loss $D_L - D_{L,O} = \mathbf{1.34}$, unseen-region extrapolation loss $D_{L,O} - \Delta(f_-) = \mathbf{11.19}$.
- **OOD Unseen Shift Wrong-Decision Reduction (`7,200` OOD Queries):**
  - Forced `Low` ($f_-$) wrong-decision rate: **`40.81%`**
  - Forced `High` ($f_+$) wrong-decision rate: **`33.19%`**
  - **`IntervalAbstentionGuard`** wrong-decision rate: **`6.49%`** (**`6.29×`** lower than `Low`, **`5.11×`** lower than `High`), routing **`61.03%`** of unseen free-interval queries ($f_-=0, f_+=1$) to `ABSTAIN_PROBE` instead of blind extrapolation.
- **Exact Live Antichain Compilation ($b_{\rm live} = \lceil\log_2\max_t s_t\rceil \ll W$, Myhill-Nerode minimality + `100%` inference equivalence verified):**
  - `W = 16` (`5` clauses): `low max_states = 10` -> **`b_live = 4`b** (`4.00×` compression); `high max_states = 6` -> **`b_live = 3`b**.
  - `W = 24` (`7` clauses): `low max_states = 24` -> **`b_live = 5`b** (`4.80×` compression); `high max_states = 8` -> **`b_live = 3`b**.
  - `W = 32` (`10` clauses): `low max_states = 121` -> **`b_live = 7`b** (`4.57×` compression); `high max_states = 13` -> **`b_live = 4`b**.

---

## 4. Mandatory Honest Failures (`failures.json`, `3 / 3` Verified)

1. **`F1_pressure_oscillation_without_hysteresis` (Hysteresis Necessity):**
   Removing the deadband (`delta_hyst = 0.0`) with aggressive step size (`eta_w = 120.0`) and weak `LedgerJ` damping (`b_act = 0.05`) on noisy online validation windows (`eps_target = 0.1201`) triggers **`12` grow/prune stage flips** (`w_i` swings `[0.4722, 33.9650]`) and degrades mean online MSE to **`0.1224`** (`1.079×` worse) vs damped hysteresis (`delta_hyst = 0.035, eta_w = 4.0, b_act = 0.50`), which achieves **`0` thrashing flips** (`w_i in [6.2896, 7.0755]`) and **`0.1134`** online MSE.

2. **`F2_hard_bcore_ceiling_saturation` (Capacity Ceiling Saturation):**
   Running `OCCAM_PrimalDual_Pressure` on `W3_HardMultiTask_DMC` under a tight `FlatBitPool` cap `B_core = 4,096` bits cleanly triggers the capacity wall (`hit_bcore_ceiling = True`, **`overflow = 0`**, `used_bits = 1,368 <= 4,096`) and saturates at Stage 1 with **`val_mse = 0.5020`** vs unconstrained `B_core = 512,000` bits reaching Stage 4 (`99,192` bits, **`val_mse = 0.1882`**).

3. **`F3_unclamped_noise_pressure_windup` (Dual Clamp + RIPr Co-Necessity):**
   Removing the `w_max` clamp (`clamp_w_max = False`) over `120` ticks on an irreducible `W4` Noisy-TV channel (`e_t = 1.0013`) causes unbounded linear dual windup to **`w_unclamped = 3,187.22`** (**`49.8×`** above `w_max = 64.0`). Even under this extreme windup, Layer 2A RIPr (`B_lambda = 0.0`) still enforces exact `u = 3,187.22 * 0.0 = 0.0`, proving that **both** `w_max` clamping (to prevent dual-variable windup) **and** Layer 2A RIPr $B_\lambda = 0$ (to prevent decoy bloat) are structurally mandatory.

---

## 5. Produced Artifacts & Hygiene Audit

| File | Purpose |
| --- | --- |
| `research/_ops/wave43-primal-dual-scaling/primal_dual_scaler.py` | Reusable PyTorch CPU/GPU Primal-Dual scaler, 0-neuron multi-depth/width organ, `ORDERED.md` fixed-share router, `REVISION.md` interval-abstention guard, 3-term auditor, and antichain compiler. |
| `research/_ops/wave43-primal-dual-scaling/run_wave43_benchmark.py` | Full cold-verification suite (`--seeds`, `--device cuda`, `--colab-scale`, `--b-core`), AST zero-GT check, Bench A, Bench B1/B2, and Failures F1–F3. |
| `research/_ops/wave43-primal-dual-scaling/summary.json` | Machine-readable verified benchmark output (`108.78s`, `EXIT=0`). |
| `research/_ops/wave43-primal-dual-scaling/failures.json` | Machine-readable honest failure verification records (`F1`, `F2`, `F3`). |
| `research/_ops/wave43-primal-dual-scaling/REPORT.md` | Grounded technical report of all verified findings and honest failure modes. |
