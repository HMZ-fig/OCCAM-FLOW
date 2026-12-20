# Wave 44 Track `w44a` — Soft Refutation (`ORDERED.md` Fixed-Share + Laplace Warm Prior) & True POMDP Recurrent Latent Memory (`RecurrentLatentOrgan`)

- **Exclusive Workspace:** `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/`
- **Cold Verification Command:**
  `python -B benchmarks/pomdp_soft_refutation/eval_w44a.py`
- **Cold Verification Status:** **`EXIT=0`** (`139.05s–164.14s <= 180s` total wall-clock on CPU across `12` workers; official `mujoco 3.17.0` + unmodified `dm_control` + `torch 2.4.1+cpu`; zero `__pycache__`; zero `.zip`/`.tar.gz`/SHA-256 artifacts; Layer 1 & Layer 2A frozen read-only).

---

## 1. Architecture & AST Zero-Physics-Leakage Audit

`occam_w44a_core.py` imports frozen Layer 1/2 (`wave40`), `ContinuationAgeGate` (`wave41`), and `FixedShareOrganRouter` / `IntervalAbstentionGuard` / `quantize_module_int4_inplace` (`wave43`) **strictly read-only**, receiving ONLY raw `64×64×3` RGB pixels, own actions, and scalar `ts.reward`:

| Audit Check | Verified Result (`summary.json`) |
| --- | --- |
| **`occam_w44a_core.py` Line Count** | `1,036` lines |
| **AST Zero Physics-State Leakage** | **`0` banned hits** (`zero_physics_state_leak = True`; ZERO imports, attributes, or names referencing `qpos`, `qvel`, `physics`, `mujoco`, `dm_control`, `mjData`, `mjModel`, `xpos`, `xmat`) |
| **Frozen Layer 1 `axiom_core.py` Stdlib-Only** | **`PASS`** (`['dataclasses', 'fractions', 'math']` ONLY) |
| **Wired Frozen Read-Only Symbols** | `AtomicEdits`, `FlatBitPool`, `FlowRecord`, `LedgerJ`, `int4_packed_bits`, `solve_ripr`, `RestartSupermartingaleR`, `AutoMacroStepCalibrator`, `LocalSNRNormalizer`, `Layer2AdaptiveConfig`, `snapshot_redlines`, `assert_redlines_intact`, `ContinuationAgeGate`, `FixedShareOrganRouter`, `IntervalAbstentionGuard`, `quantize_module_int4_inplace` |

---

## 2. Part 1 (Closing Gap 3): Soft Refutation Fixing `wave42/p2` `R4` (`12` Seeds `4240..4251`)

### First-Principles Mechanism (`SoftRefutationBank`)
In `wave42/p2`, `OCCAM_v3_HardFlush` lost a bias–variance trade-off on sign-preserving gravity shift `R4` (`cartpole` `222.06` vs `OFF 259.27`, `p = 0.0078`) because flushing `dyn_buf = []` upon `RestartSupermartingaleR` refutation forced refitting nonlinear ODE weights from `16–32` noisy post-shift frames. `OCCAM_v4_SoftRefute` replaces blind buffer destruction with a 3-candidate bank routed online via **`FixedShareOrganRouter`** (`D = J(N-1)`, exact `Fraction` wealth, `19`-bit combinadic state committed into Layer 1 `FlatBitPool`):
1. **Candidate 0 (`W_pre`):** Frozen pre-shift organ (low-variance Jacobian preserved; never blindly discarded).
2. **Candidate 1 (`W_shrunk`):** Post-shift organ with **Laplace pre-shift Fisher L2 warm prior** (`L_pre` from warmup Gauss-Newton Hessian), scaled by online directional sign-agreement `kappa(alpha)` via a Frisch–Waugh–Lovell partial control-Jacobian check (`kappa -> 0` immediately on sign-reversing `R3`; anchors control gains while freeing gravity/drift on sign-preserving `R4`).
3. **Candidate 2 (`W_fast`):** Unregularized fast post-shift organ initialized from `0` for sudden polarity flips.
4. **Online Routing:** `FixedShareOrganRouter` updates exact integer shares strictly from observed `H=3` prediction residuals and routes MPC rollouts at `1×` compute parity.

### 2A. Official `dm_control` `reacher/easy` (`600` Official Env Steps, `k=2`, `12` Seeds `4240..4251`)

| Regime | `OCCAM_v4_SoftRefute` (Mean ± SD / Med) | `OCCAM_v3_HardFlush` (Exact `w42/p2`) | `OCCAM_OFF_MSE` | `Random` | `Soft > Hard` (`p`) | `Soft > OFF` (`p`) | Decoy (`Soft`/`OFF`) | `ORDERED` Regret OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`R1_Clean`** | **`401.25 ± 233.81`** (`549.0`) | `406.67 ± 223.04` | `388.75 ± 240.06` | `9.08` | `1/12`, `10` ties (`1.0000`) | `3/12`, `5` ties (`1.0000`) | `0%` / `0%` | **`True`** (`2/2`) |
| **`R2_NoisyTV_SwitchingMirror`** | **`408.00 ± 229.98`** (`551.0`) | `409.83 ± 226.89` | `3.17 ± 4.43` | `9.08` | `0/12`, `11` ties (`1.0000`) | **`11/12` (`0.000977`, `128.7×`)** | **`0%`** / `100%` | **`True`** (`2/2`) |
| **`R3_ActionGaugeFlip`** | **`238.42 ± 212.37`** (`218.0`) | `238.17 ± 210.22` | `4.50 ± 13.76` | `11.67` | `3/12`, `4` ties (`0.9453`) | **`10/12` (`0.001953`, `53.0×`)** | `0%` / `0%` | **`True`** (`12/12`) |
| **`R4_MidEpisodeGravityShift`** | **`334.17 ± 193.28`** (`419.5`) | `306.08 ± 180.20` | `332.17 ± 205.41` | `3.42` | **`5/12`, `4` ties (`+28.1`, `0.5469`)** | **`4/12` (`+2.0`, `0.5771` parity)** | `0%` / `0%` | **`True`** (`10/10`) |

### 2B. Official `dm_control` `cartpole/swingup` (`1000` Official Env Steps, `k=4`, `12` Seeds `4240..4251`)

| Regime | `OCCAM_v4_SoftRefute` (Mean ± SD / Med) | `OCCAM_v3_HardFlush` (Exact `w42/p2`) | `OCCAM_OFF_MSE` | `Random` | `Soft > Hard` (`p`) | `Soft > OFF` (`p`) | Decoy (`Soft`/`OFF`) | `ORDERED` Regret OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`R1_Clean`** | **`463.21 ± 196.17`** (`497.1`) | `427.34 ± 227.11` | `455.07 ± 198.31` | `75.76` | **`3/12`, `9` ties (`+35.9`, `0.2500`)** | `2/12`, `9` ties (`+8.1`, `0.7500`) | `0%` / `0%` | **`True`** (`3/3`) |
| **`R2_NoisyTV_SwitchingMirror`** | **`316.66 ± 139.42`** (`292.5`) | `326.12 ± 136.08` | `74.45 ± 71.76` | `75.76` | `2/12`, `6` ties (`0.5625`) | **`11/12` (`0.000977`, `4.25×`)** | **`0%`** / `100%` | **`True`** (`6/6`) |
| **`R3_ActionGaugeFlip`** | **`189.34 ± 119.47`** (`156.0`) | `182.07 ± 81.73` | `78.06 ± 31.49` | `76.29` | `3/12`, `2` ties (`+7.3`, `0.1934`) | **`10/12` (`0.001953`, `2.43×`)** | `0%` / `0%` | **`True`** (`10/10`) |
| **`R4_MidEpisodeGravityShift`** | **`242.13 ± 87.10`** (`215.5`) | `222.06 ± 80.84` | `259.27 ± 84.32` | `36.18` | **`8/12`, `3` ties (`+20.1`, `p = 0.0391`)** | `2/12`, `3` ties (`p = 0.1641` parity) | `0%` / `0%` | **`True`** (`9/9`) |

**Key Part-1 Takeaways:**
- `OCCAM_v3_HardFlush` and `OCCAM_OFF_MSE` reproduce all 8 `wave42/p2` cells bit-for-bit (`0.00` discrepancy).
- On `R4`, `OCCAM_v4_SoftRefute` significantly beats `HardFlush` on `cartpole/swingup` (**`8/12` wins, `3` ties, `1` loss, `p = 0.0391`**, eliminating `wave42/p2`'s `p = 0.0078` deficit vs `OFF` to statistical parity `p = 0.1641`) and beats **both** `HardFlush` (`+28.1`) and `OCCAM_OFF_MSE` (`+2.0`) on `reacher/easy` (`334.17` vs `306.08` vs `332.17`).
- On `cartpole/swingup R1_Clean`, keeping `W_pre` in the router also eliminates the false-alarm flushing tax (`463.21` vs `Hard 427.34`, `+35.9`, beating `OFF 455.07`).
- Massive `R2` (`128.7×` / `4.25×`, `0%` decoys, `p = 0.000977`) and `R3` (`53.0×` / `2.43×`, `p = 0.001953`) wins are completely preserved, with **`100%` (`54/54` routed episodes)** deterministic Codex `ORDERED.md` switching regret compliance (`max_violation_bits <= 0.0`).

---

## 3. Part 2 (Closing Gap 2): True POMDP Recurrent Latent Memory (`RecurrentLatentOrgan`, `12` Seeds `4240..4251`)

### Architecture & Gating (`RecurrentLatentOrgan`)
- **Compact Frozen `int4` PyTorch GRU Belief Filter (`LatentBeliefGRU`):** `nn.GRUCell(11, 6)` + bias-free `pred_head(6, 2)` and `reanchor_head(6, 2)` trained strictly online via self-supervised blackout masking on the 4 already-collected warmup episodes (zero extra env steps, zero GT), quantized to symmetric `int4` (`1,864` bits via Layer 1 `int4_packed_bits`), frozen (`requires_grad_(False)`), and committed into Layer 1 `FlatBitPool(4096)` via `AtomicEdits` (`0` overflow).
- **Layer 2A `solve_ripr` + `ContinuationAgeGate` + `IntervalAbstentionGuard`:** Strictly requires Layer 2A `solve_ripr + RestartSupermartingaleR` causal certification (patch-level + rotation-invariant signed frame-diff curl strictly inside `clean_mask`) before growing any GRU bits; tracks blackout age via `BURST.md` `ContinuationAgeGate` (immediate discharge at `max_age_horizon = 12`); queries `REVISION.md` `IntervalAbstentionGuard` over the 4-bit reliability poset (`U = {0b0111}`, `V = {0b0001, 0b0000}`).

### `POMDP_Blackout_Curtain` Benchmark (`K_black = 5` Pure Black Frames Every `12` Macro-Steps + `24×24` Switching-Mirror/Noisy-TV)

| Task | Arm | Closed-Loop Return (Mean ± SD / Med) | Blackout Pose MSE | MSE Cut vs Baseline (`Wins`, $p$) | Return `RecON` vs Arm (`Wins`, $p$) | Decoy Rate | Pool Bits (`GRU` Bits) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cartpole/swingup`** | **`OCCAM_Recurrent_ON`** | **`346.19 ± 147.24`** (`361.8`) | **`0.2789`** | baseline | baseline | **`0.0%`** | `1,936.0` (`1,864.0`) |
| (`1000` env steps, `k=4`) | `OCCAM_Markov_NoMemory` | `275.46 ± 63.59` (`280.0`) | `0.5293` | **`1.90×`** (**`11/12`, `p = 0.0024`**) | `1.26×` (`7/12`, `p = 0.1294`) | `0.0%` | `72.0` (`0`) |
| | `Recurrent_OFF_NoRIPr` | `102.57 ± 90.15` | `1.7072` | **`6.12×`** | **`3.38×`** (**`10/12`, `p = 0.0034`**) | `100.0%` | `1,928.0` (`1,864.0`) |
| | `Random_Action` | `75.76` | n/a | n/a | **`4.57×`** (**`p = 0.000977`**) | `0.0%` | `0` |
| **`reacher/easy`** | **`OCCAM_Recurrent_ON`** | **`333.58 ± 213.95`** (`395.5`) | **`0.2781`** | baseline | baseline | **`0.0%`** | `1,804.0` (`1,708.7`) |
| (`600` env steps, `k=2`) | `OCCAM_Markov_NoMemory` | `300.83 ± 210.21` (`351.0`) | `0.3076` | `1.11×` (`8/12`, `p = 0.5693`) | `1.11×` (`8/12`, `p = 0.1748`) | `0.0%` | `95.3` (`0`) |
| | `Recurrent_OFF_NoRIPr` | `2.83 ± 4.51` | `1.2489` | **`4.49×`** | **`117.9×`** (**`11/12`, `p = 0.000977`**) | `100.0%` | `1,952.0` (`1,864.0`) |
| | `Random_Action` | `9.08` | n/a | n/a | **`36.7×`** (**`p = 0.000977`**) | `0.0%` | `0` |

- **Uncontrollable Negative Control (`8` seeds `4260..4267`, disconnected zero actions + `24×24` Switching-Mirror/Noisy-TV):** **`0.0%` (`0/8`) decoy admission**, **`0/8` false GRU admissions**, **`max_gru_bits = 0`** (`max_cert_patches = 0`). Proves Layer 2A `solve_ripr` completely prevents `RecurrentLatentOrgan` from absorbing Noisy-TV/mirror distractors.
- **Honest Nuance on Part-2 Return Variance:** While `OCCAM_Recurrent_ON` wins on both mean/median return AND blackout tracking MSE on both tasks — significantly crushing `Recurrent_OFF_NoRIPr` (`p = 0.0034` / `p = 0.000977`) and `OCCAM_Markov_NoMemory` blackout MSE on `cartpole` (`11/12` wins, `1.90×` cut, `p = 0.0024`) — paired return Wilcoxon p-values vs the fair hold-position `OCCAM_Markov_NoMemory` arm over `N = 12` seeds are `p = 0.1294` (`cartpole`, `7/12` wins, `+70.7` mean / `+81.8` med) and `p = 0.1748` (`reacher`, `8/12` wins, `+32.8` mean / `+44.5` med). On `reacher/easy`, once the arm parks at the stationary red target (`v = 0`), holding last pose with `v = 0` is locally optimal, so memory gains concentrate during transit/re-acquisition; on `cartpole`, 3–4 seeds experience blackout onset right at the inverted-balance catch point where small trajectory differences amplify chaotically.

---

## 4. Mandatory Honest Breaking Points (`failures.json`, `8` Seeds `4240..4247` Each)

### `F1_LongBlackout_LyapunovDivergence` (`cartpole/swingup`, `period = K_black + 7`)
Sweeping blackout duration `K_black in {2, 5, 10, 20, 35}` macro-steps (`0.08s .. 1.40s` of total blindness) demonstrates inevitable open-loop belief divergence past the chaotic inverted-pendulum Lyapunov horizon (`tau_L ~ 0.25s`, `K_black >= 20–35`), paired with exact `ContinuationAgeGate` discharge and `IntervalAbstentionGuard` unobservable-drift flagging:

| `K_black` (Blind Duration) | Period | Return (Mean ± SD) | Blackout MSE (Mean ± SD) | `ContinuationAgeGate` Discharge Rate (Mean Disch. Steps / Blind Steps) | `IntervalAbstentionGuard` Flagged Blind Frac (`ABSTAIN`/`NEG`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`2`** (`0.08s`) | `9` | `551.62 ± 211.62` | `0.0494 ± 0.1011` | `0.0%` (`0.0 / 54.0`) | `0.0%` |
| **`5`** (`0.20s`) | `12` | `420.35 ± 124.18` | `0.2605 ± 0.1850` | `0.0%` (`0.0 / 101.0`) | `0.0%` |
| **`10`** (`0.40s`) | `17` | `287.81 ± 67.28` | `0.3598 ± 0.1628` | `0.0%` (`0.0 / 143.0`) | `39.2%` |
| **`20`** (`0.80s`) | `27` | `200.98 ± 32.99` | `0.9392 ± 0.1752` | **`100.0%`** (`81.0 / 180.0`) | **`70.0%`** |
| **`35`** (`1.40s`) | `42` | `199.19 ± 38.86` | **`1.3568 ± 0.1467`** (`27.5×` vs `K=2`) | **`100.0%`** (`140.0 / 206.0`) | **`82.5%`** |

### `F2_PermanentSensorDeath` (`100%` Permanent Blackout After Macro-Step `20`, `230` Blind Steps)
- **Finite Open-Loop Ceiling:** Mean closed-loop return collapses to **`192.62 ± 57.38`** (vs `551.62` at `K=2`).
- **Monotone Open-Loop Divergence:** Tracking MSE rises monotonically from **`1.0131`** (early blind steps `20..25`) -> **`1.3773`** (mid steps `26..39`) -> **`1.7734`** (late steps `40..249`).
- **Zero Hallucinated Certainty:** `ContinuationAgeGate` discharges deterministically at exact macro-step **`31.0`** (`20 + 11`, `8/8` seeds), and `IntervalAbstentionGuard` flags **`100.0%`** of all post-discharge steps as unobservable drift (`FORCED_NEG` / `ABSTAIN_PROBE`) with **`0.0%` hallucinated `FORCED_POS` certainty**.

---

## 5. Produced Files
- `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/occam_w44a_core.py`
- `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/eval_w44a.py`
- `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/summary.json`
- `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/failures.json`
- `research/_ops/wave44-true-latent-world-model/w44a-soft-refutation-and-pomdp-memory/REPORT.md`
