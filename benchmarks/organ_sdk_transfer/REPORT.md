# OCCAM-FLOW v3.1 Organ SDK — Architecture, Cold Verification & Honest Breaking Points

**Workspace:** `research/_ops/wave41-occam-v31-organ-sdk/`  
**Cold-Verification Command:** `python -B research\_ops\wave41-occam-v31-organ-sdk\run_v31_sdk_benchmark.py`  
**Status:** `EXIT=0` | Total Runtime: **`55.43s`** (`<= 120s` budget) | Zero edits outside `wave41-occam-v31-organ-sdk/` | Plain directory (zero archives / zero SHA-256 hashes).

---

## 1. Architecture Overview (5 Clean SDK Modules, Zero Layer-1/2 Mutation)

`organ_sdk/` imports Layer 1 (`occam_v3.axiom_core`: `FlatBitPool`, `LedgerJ`, `AtomicEdits`, `FlowRecord`, `int4_packed_bits`) and Layer 2 (`occam_v3.referee_probe`: `solve_ripr`, `RestartSupermartingaleR`, `DyadicSwitchbackPaidReferee`, `OnlineMADPremiseGate`, `snapshot_redlines`, `assert_redlines_intact`) strictly **read-only** from `wave40-modular-occam-v3` without modifying a single byte of Layer 1 or Layer 2:

1. **`organ_sdk/world_port.py`** — Axiom-I Universal Environment Port (`WorldPort`: `obs_dim`, `action_dim`, `reset(seed) -> obs_stream`, `step(action) -> obs_stream`; strictly zero GT, zero reward, zero regime/anomaly labels) + heterogeneous benchmarks:
   - `EnvA_PlanarRigid`: real `pymunk 7.2.0` coupled 2-body planar rigid dynamics (`8` active channels) + disconnected `STATIC + sensor` decoy (`2` non-causal channels, exact `0.0` physical displacement).
   - `EnvB_GaugeShiftedPlanar`: identical physics under unknown `+115 deg` action rotation, `1.22x` force / shifted damping `0.70`, and interleaved observation permutation + sign inversion + per-channel scaling/offset.
   - `EnvC_PartialAnomalyPlanar`: identical base law + localized `~13.5%` empirical chiral/sticky anomaly region.
   - `EnvD1_IncompatibleLaw` & `EnvD2_SwitchingMirrorDecoy`: orthogonal/reversed nonlinear law (`EnvD1`) and high-raw-MI (`0.785 bits`) zero-causal ($B_\lambda = 0$) switching-mirror decoy (`EnvD2`).
   - `EnvE_NonlinearVisualStream` & `EnvE2_NonlinearVisualStream`: 16D (`4x4` grid) nonlinear Gaussian visual blob dynamics and gauge-shifted twin (`+115 deg` action rotation, arbitrary 16-pixel shuffle, `-0.85` contrast inversion).
   - Breaking-point worlds `EnvF1_NonlinearGaugeWarp` & `EnvF3_AdiabaticDriftPlanar`.
2. **`organ_sdk/organ_spec.py`** — The exact **5-Layer Standard Organ Contour (`OrganCapsule`)**:
   - `PortQuotientSignature` (causal channel mask $W^{(k)}$, empirical signature, strictly dyadic `dyadic_phase_bins`),
   - `GaugeBinding` (thin invertible obs/action adapter updated online with **0.0 core weight mutation**),
   - `BitBill` (`bits_plastic`, `bits_frozen`, `damping_class in {"b_act", "b_topo"}`, `d_out_cost`, `int4_packed_bits`),
   - `AttachedRGuard` (Layer 2A `RestartSupermartingaleR` + Page-CUSUM witness structurally locked read-only to organs),
   - `ResidualHook` (`D_res` routing + localized residual patch attachment with zero parent mutation),
   - Implementing 3 heterogeneous backends (`Tier0ReflexOrgan` 8b 0-BP, `Tier1AnalyticalRLSOrgan` Ridge-RLS -> `int4` 0-BP, `Tier2LocalNeuralOrgan` local-only NumPy BP strictly during plastic phase -> `int4` quantized freeze -> BP strictly OFF) with lossless JSON `to_package()` / `from_package()`.
3. **`organ_sdk/burst_gates.py`** — Exact Codex `BURST.md` (`f546c757`) combinatorial gates:
   - `TwoSidedCompressionLossGate` (exact zero-future-sample worst comparison loss $\max_Y [D(X,Y) - D_T(X,Y)] = \max_{U\ \text{upward}} \#\{i : X_i \in B_T(U)\}$ and single-sided $\sup_Y [D(X,Y) - D(L,Y)] = D(X,L)$), wired directly as a mandatory pre-freeze audit in `OrganBank.freeze_and_register()`;
   - `ContinuationAgeGate` (zero-prior retention/immediate discharge; exact $N(n) = n + 1 + \lfloor n^2/4 \rfloor$, $N(126) = 4,096 = 12$ bits);
   - `DyadicPhaseRefiner` (strictly dyadic occupancy bins $B \in \{1, 2, 4, 8, 16, 32, 64\}$ preserving onset/phase timing and monotone forced saves).
4. **`organ_sdk/organ_bank.py`** — `OrganBank` (JSON-portable, `LedgerJ` reuse-$u$ priority ordering, synchronous `D_out` apoptosis sweep) + `OrganRuntime` (Bind-Before-Grow with causal-graph doublet-swap linear `GaugeBinding`, spectral MDS Procrustes + derivative-free LM nonlinear `GaugeBinding`, 3 safe landing branches, and Tier-0 -> Tier-1 -> Tier-2 auto-escalation).
5. **`organ_sdk/__init__.py`** — Public SDK exports.

---

## 2. Verified Benchmark Results (`summary.json`)

### Bench 1 — Contract, Immutability, Red-Lines, Portability & Apoptosis Audit (`0.02s`)

| Audit Check | Verified Result |
| --- | --- |
| `wave40` `axiom_core.py` AST imports | `["dataclasses", "fractions", "math"]` (`stdlib_only = True`) |
| `WorldPort` zero-GT contract across all 7 envs | **`7/7` PASS** (zero GT/reward/regime leakage) |
| `pymunk 7.2.0` `STATIC + sensor` decoy displacement | **`0.0` exact** (Bench 1 + all 24 seeds of Bench 2) |
| `AttachedRGuard` read-only red-line lock | Mutating `refute_bits`, `gamma`, `_referee_r` raises `AttributeError` (`3/3`) |
| Post-freeze `backward/update/fit_plastic` blocked | Raises `RuntimeError` across Tier-0, Tier-1, Tier-2 (`9/9`) |
| JSON round-trip (`to_package -> json -> from_package`) | `max_pred_diff == 0.0`, `max_weight_delta == 0.0` across all 3 tiers |
| Bit compression (`bits_plastic -> bits_frozen`) | Tier-0: `32 -> 8b` (`b_topo`); Tier-1: `2,464 -> 184b` (`b_act`); Tier-2: `17,408 -> 776b` (`b_act`) |
| `LedgerJ` hysteresis + synchronous `D_out` apoptosis | Multi-world organ survived (`True`); one-off retired via `D_out` (`184b` evicted) |

### Bench 2 — Positive Frozen Transfer (`EnvA -> EnvB` & `EnvC`, `24` seeds `4100..4123`, `9.26s`)

| Metric | `OrganBank_BindBeforeGrow` | `FromScratch_Growth` | `NaiveTransfer_NoReferee` | Paired Test (`OrganBank` vs Comparator) |
| --- | --- | --- | --- | --- |
| **EnvB** Certified Reuse Rate | **`23/24 (95.8%)`** (`w_delta=0.0`) | N/A | N/A | — |
| **EnvB** Probe Ticks (mean / med) | **`33.5` / `32.0`** `[30.56, 36.44]` | `56.0` / `56.0` | — | **`1.672x` speedup**, Wilcoxon $p = 1.76 \times 10^{-6}$ (`23/24`) |
| **EnvB** `FlatBitPool` Bit-Ticks | **`14,872`** (med **`4,864`**) | `211,456` (med `214,784`) | — | **`14.22x` mean (`44.2x` med)**, $p = 8.73 \times 10^{-6}$ |
| **EnvB** Held-Out MSE (med / mean) | **`0.00913`** / `0.06703` | `0.01189` / `0.01743` | `2.11817` / `2.15505` | vs Naive: `24/24` wins, $p = 1.19 \times 10^{-7}$ |
| **EnvC** Partial `D_res` Rate (`13.5%` anom) | **`16/24 (66.7%)`** (`w_delta=0.0`) | N/A | N/A | — |
| **EnvC** Anomaly-Region MSE | **`0.09665`** (med `0.08701`) | `0.10061` (med `0.09033`) | `0.14533` (main-only) | **`1.504x` cut vs main-only**, $p = 9.16 \times 10^{-5}$ (`15/16` non-tied) |
| **EnvC** Overall MSE | **`0.04790`** `[0.0397, 0.0561]` | `0.05991` `[0.0502, 0.0696]` | `0.05737` (frozen-only) | Lower overall MSE + **`2.58x`** lower mean bit-ticks |
| **EnvC** Catastrophic Forgetting on `EnvA` | **`0.0` exact** (`core_delta=0.0`) | N/A | `NaiveFineTune`: `0.0120 -> 0.0377` (`3.15x` worse) | Zero core corruption |

*Honest note on EnvB mean MSE (`0.0670` vs median `0.0091`):* 2 of 24 seeds landed on a suboptimal local permutation inside thin `GaugeBinding` that still cleared the `0.24` relative verification gate, raising mean MSE while median MSE (`0.00913`) beat `FromScratch` (`0.01189`).

### Bench 3 — Negative Transfer Peel-Back & Switching-Mirror Decoy Immunity (`24` seeds `4130..4153`, `6.60s`)

- **`EnvA -> EnvD1_IncompatibleLaw`:** `OrganBank_BindBeforeGrow` peeled back incompatible frozen `EnvA` organs on **`21/24 (87.5%)`** seeds in **`3.43` mean ticks** (median `3.0`, 95% CI `[2.74, 4.11]`, `core_max_weight_delta == 0.0`; remaining 3 seeds skipped binding directly when causal channel count diverged). After safe fallback, held-out MSE dropped **`12.603x`**: **`0.08340`** (median `0.05443`) vs `NaiveTransfer_NoReferee` collapse **`1.05105`** (`24/24` wins, Wilcoxon $p = 1.19 \times 10^{-7}$).
- **`EnvD2_SwitchingMirrorDecoy`:** Under reactive policy $a_t = \tanh(O_{t,:2})$, raw observational MI is high (**`0.785` bits**, 95% CI `[0.725, 0.844]`), causing `NaiveMI_NoReferee` to admit **`24/24 (100.0%)`** decoys. Under Layer 2A interventional RIPr + `RestartSupermartingaleR` ($B_\lambda = 0$), `OrganBank_BindBeforeGrow` admitted **`0/24 (0.0%)`** decoys with **`0.0` bit-ticks** allocated.

### Bench 4 — Heterogeneous Tier-0 -> Tier-1 -> Tier-2 Local-BP Auto-Escalation & Frozen Visual Transfer (`16` seeds `4160..4175`, `3.85s`)

- **Tier-0 Reflex Demo (minimal 2D reflex port):** Certified at **Tier 0** (`8` frozen bits, `0` BP, `val_rel_mse = 0.00027`).
- **`EnvE` 16D Nonlinear Visual Stream Auto-Escalation:**
  - Escalated automatically to `Tier2LocalNeuralOrgan`: **`16/16 (100.0%)`** (`240.0` local-only NumPy BP steps strictly during plastic phase, `assert_redlines_intact` verified, quantized to `int4` and frozen -> **`16/16` post-freeze `backward()` calls blocked with `RuntimeError`**).
  - Held-out MSE: Tier-2 `int4` frozen **`0.00527`** `[0.00482, 0.00572]` vs Tier-1 linear **`0.01237`** `[0.01178, 0.01296]` -> **`2.346x` MSE reduction** (`16/16` wins, Wilcoxon $p = 3.05 \times 10^{-5}$).
- **`EnvE -> EnvE2` Frozen Tier-2 Transfer (`+115 deg` action rot + arbitrary 16-pixel shuffle + `-0.85` contrast inversion):**

| Metric (`EnvE2`, `16` seeds) | `OrganBank_BindBeforeGrow` | `FromScratch_Tier2` | `NaiveTransfer_NoReferee` | Paired Test |
| --- | --- | --- | --- | --- |
| Full Certified Reuse | **`14/16 (87.5%)`** (`w_delta=0.0`) | N/A | N/A | — |
| Probe Ticks (mean / med) | **`49.0` / `32.0`** `[26.2, 71.8]` | `160.0` / `160.0` | — | **`3.265x` mean (`5.0x` med)**, $p = 2.61 \times 10^{-4}$ |
| `FlatBitPool` Bit-Ticks (mean / med) | **`1,727,728` / `38,272`** | `13,940,480` / `13,940,480` | — | **`8.069x` mean (`364.2x` med)**, `16/16` wins, $p = 1.34 \times 10^{-4}$ |
| Local BP Steps (mean / med) | **`30.0` / `0.0`** (`0` BP on `14/16`) | `240.0` / `240.0` | `0.0` | **`8.0x` mean BP reduction** |
| Held-Out MSE (mean / med) | **`0.00465` / `0.00457`** | `0.00505` / `0.00510` | `0.18246` / `0.15586` | vs Naive: `39.2x` better, `16/16` wins, $p = 3.05 \times 10^{-5}$ |

### Bench 5 — Codex `BURST.md` Exact Combinatorial Gate Verification (`0.98s`)

- **(5a) `TwoSidedCompressionLossGate` + Pre-Freeze `OrganBank` Audit:**
  - Exhaustively verified **`40`** finite-poset `(P, T, X)` instances across **`9,600`** exhaustively enumerated future samples $Y \in P^n$: **`0` two-sided discrepancies** against $\max_U \#\{i : X_i \in B_T(U)\}$ and **`0` single-sided discrepancies** across `40` instances against $D(X, L)$.
  - Wired into `OrganBank.freeze_and_register()`: overly lossy compression ($T(x_0, x_1) = x_0 + x_1$ yielding `worst_loss = 2 > budget = 0`) is **rejected** (`ok = False, reason = "burst_compression_loss_exceeded"`), while compliant compression (`worst_loss = 0 <= 0`) is **admitted** (`ok = True`).
- **(5b) `DyadicPhaseRefiner` & `ContinuationAgeGate`:**
  - **Onset-vs-Clustering transfer reversal:** World 1 (clustering) gives `shift-invariant = 6`, `dyadic B=16 = 6`; transferring to World 2 (onset-sensitive phase shift with identical inter-event spacing `16`) collapses shift-invariant clustering to **`0` forced saves**, while `DyadicPhaseRefiner` retains **`6/6` forced saves** across `B in {2, 4, 8, 16}` (`{1:0, 2:6, 4:6, 8:6, 16:6}`).
  - **Strict dyadic monotonicity vs non-dyadic `5 -> 6` regression:** **`0/50`** violations across random lag datasets over `1->2->4->8->16->32->64`; `DyadicPhaseRefiner.validate_bins(5)` raises `ValueError`; exact non-dyadic `5 -> 6` bin-boundary counterexample drops forced saves from **`8` (`B=5`) to `0` (`B=6`)**.
  - **Exact `ContinuationAgeGate`:** **`0/127`** mismatches for all $n \in \{0, \dots, 126\}$ against $N(n) = n + 1 + \lfloor n^2/4 \rfloor$; exact **`N(126) = 4,096` live classes = exact `12` bits**; immediate discharge verified (`update_age -> None` when no future $k \in J$ satisfies $a_i + (k - i) < b_k$).

---

## 3. Mandatory Honest Breaking Points (`failures.json`)

### `F1_nonlinear_gauge_warp` — Expressivity Wall of Thin Linear `GaugeBinding` (`8` seeds/level)

| Warp $\kappa$ ($\beta = 0.75\kappa$) | Thin Bind Accept Rate | Peel-Back Rate | Forced Thin-Bound MSE | Safe Fallback MSE | Mean Total Probe Ticks |
| --- | --- | --- | --- | --- | --- |
| `0.00` (identity) | **`100.0%`** | `0.0%` | `0.01451` | `0.01279` | `32.0` |
| `0.25` | `87.5%` | `0.0%` | `0.10580` | `0.09544` | `40.0` |
| `0.60` | `37.5%` | `25.0%` | `0.44922` | `0.67368` | `60.5` |
| `1.20` | `12.5%` | `37.5%` | `1.91295` | `1.41854` | `139.0` |
| `2.50` | **`0.0%`** | `25.0%` | `8.96914` | `5.29079` | `77.0` |

**Diagnosis:** Thin invertible linear/permutation `GaugeBinding` breaks smoothly between $\kappa = 0.25$ and $\kappa = 1.2$ under nonlinear polar/radial warps; at $\kappa = 2.5$, `0%` of thin bindings pass Layer 2A, forcing expensive fallback (`139` ticks at $\kappa = 1.2$). Notice also at $\kappa = 2.5$, severe radial fold distortion causes even Stage-2 channel discovery to drop warped channels (`peel_back_rate = 0.25`, fallback MSE `5.29`), exposing the need for optional nonlinear homeomorphism bindings or higher-capacity Tier-2 fallback in v3.2.

### `F2_bank_bloat_retrieval_overhead` — Linear `OrganBank` Scan Break-Even $M^*$

Baseline `FromScratch_Growth` on `EnvB`: **`56` probe ticks**, **`214,784` bit-ticks**.

| Irrelevant Organs $M$ | Peel-Backs | Linear Scan Ticks | Exceeds `FromScratch` Ticks? | Linear Scan Bit-Ticks | Exceeds `FromScratch` Bits? | Wall Time (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | `1` | `32` | No | `7,296` | No | `255.6` |
| **`4`** (`M*_ticks`) | `4` | **`114`** | **YES** | `57,152` | No | `592.4` |
| `8` | `8` | `74` | **YES** | `32,832` | No | `1,065.3` |
| `16` | `16` | `186` | **YES** | `100,928` | No | `1,780.1` |
| `32` | `32` | `282` | **YES** | `159,296` | No | `4,222.6` |
| **`64`** (`M*_bits`) | `64` | **`410`** | **YES** | **`237,120`** | **YES** | **`9,520.6`** |

**Diagnosis:** Under strict per-candidate online Layer 2A verification, naive linear scanning crosses from-scratch probe-tick cost at **`M*_ticks = 4`** (`114 > 56` ticks; note `M=4, 16, 32` also hit a conservative `D_res` branch on the final match) and crosses from-scratch bit-tick cost at **`M*_bits = 64`** (`237,120 > 214,784`, `9.52s`). Sublinear spectral/hash indexing over `PortQuotientSignature` invariants is required for v3.2.

### `F3_slow_drift_r_guard_lag` — `AttachedRGuard` Detection Lag Under Adiabatic Drift (`8` seeds/rate, onset `t=20`, horizon `260`)

| Drift Rate (`rad/tick` / `deg/tick`) | Warmup False Alarms | Detected (`<=260`) | Mean Lag (ticks) | Angle at Det (`deg`) | Cum. Transient MSE | Pre -> Post Re-Bind MSE |
| --- | --- | --- | --- | --- | --- | --- |
| `0.002` (`0.115 deg/t`) | `1/8` | `6/8` | **`130.0`** | `14.90 deg` | `3.388` | `0.0381 -> 0.0162` |
| `0.005` (`0.286 deg/t`) | `1/8` | `7/8` | **`83.71`** | `23.98 deg` | `5.318` | `0.0944 -> 0.0215` |
| `0.010` (`0.573 deg/t`) | `1/8` | `7/8` | **`49.00`** | `28.07 deg` | `3.135` | `0.0906 -> 0.0303` |
| `0.025` (`1.432 deg/t`) | `1/8` | `7/8` | **`19.86`** | `28.44 deg` | `1.450` | `0.0986 -> 0.0632` |

**Diagnosis:** `AttachedRGuard` exhibits an exact inverse-speed detection lag (`130 -> 83.7 -> 49.0 -> 19.9` ticks, firing around `15–28 deg` cumulative drift), accruing `1.45–5.32` transient MSE before re-binding restores accuracy (`0.094 -> 0.022` at `0.005` rad/tick). One stationary seed (`1/8`) triggered a warmup false alarm before `t=20`, exposing the fundamental Ville-safe sensitivity vs false-alarm trade-off under non-stationary drift.

---

## 4. Produced Files (Plain Uncompressed Directory)

- `research/_ops/wave41-occam-v31-organ-sdk/organ_sdk/__init__.py`
- `research/_ops/wave41-occam-v31-organ-sdk/organ_sdk/world_port.py`
- `research/_ops/wave41-occam-v31-organ-sdk/organ_sdk/organ_spec.py`
- `research/_ops/wave41-occam-v31-organ-sdk/organ_sdk/burst_gates.py`
- `research/_ops/wave41-occam-v31-organ-sdk/organ_sdk/organ_bank.py`
- `research/_ops/wave41-occam-v31-organ-sdk/run_v31_sdk_benchmark.py`
- `research/_ops/wave41-occam-v31-organ-sdk/summary.json`
- `research/_ops/wave41-occam-v31-organ-sdk/failures.json`
- `research/_ops/wave41-occam-v31-organ-sdk/REPORT.md`
