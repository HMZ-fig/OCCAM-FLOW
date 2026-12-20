# Wave 42 Track P2 — Unmodified Official `dm_control` (MuJoCo) Closed-Loop MPC A/B Proof & Real MuJoCo `cartpole/swingup` Awakening

- **Exclusive Workspace:** `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/`
- **Cold Verification Command:**
  `python -B benchmarks/official_dmc_mujoco/eval_official_dmc.py`
- **Cold Verification Status:** **`EXIT=0`** (`235.44s <= 240s` total wall-clock on CPU across `8` parallel workers; official `mujoco 3.17.0` + unmodified `dm_control`; zero `__pycache__`; zero `.zip`/`.tar.gz`/SHA-256 artifacts; `wave40` and `the source workspace` strictly read-only).

---

## 1. Architecture, Radical Readability & AST Zero-Leak Audit

`occam_dmc_core.py` directly imports and executes the frozen Layer 1 + Layer 2 kernel from `wave40-modular-occam-v3/occam_v3/` read-only, while maintaining strict pixel-only isolation:

| Audit Check | Verified Result (`summary.json`) |
| --- | --- |
| **`occam_dmc_core.py` Line Count** | **`445` lines** (`<= 450` hard cap: `PASS`) |
| **AST Zero Physics-State Leakage** | **`0` banned hits** (`zero_qpos_qvel_physics_leak = True`; ZERO imports, attributes, or names referencing `qpos`, `qvel`, `physics`, `mujoco`, `dm_control`, `mjData`, `mjModel`, `xpos`, `xmat`) |
| **Frozen Layer 1 `axiom_core.py` Stdlib-Only** | **`PASS`** (`['dataclasses', 'fractions', 'math']` ONLY) |
| **Wired Frozen OCCAM v3 Symbols** | Layer 1: `FlatBitPool`, `FlowRecord`, `LedgerJ`, `AtomicEdits`, `int4_packed_bits`; Layer 2A: `solve_ripr`, `RestartSupermartingaleR`, `snapshot_redlines`, `assert_redlines_intact`; Layer 2B: `AutoMacroStepCalibrator`, `LocalSNRNormalizer`, `Layer2AdaptiveConfig`; Layer 3: `Int4QuantizedDynamics` |

**Reward / Goal Signal Transparency (100% Zero-GT):**
Neither perception, dynamics, nor the receding-horizon CEM MPC planner ever receives simulator state (`qpos`/`qvel`) or ground-truth goal coordinates. All arms observe ONLY raw `64×64×3` MuJoCo RGB frames, own actions, and scalar `ts.reward`:
- Background & static-landmark extraction (`_goal_from_mindiff`) uses cross-episode pixel medians + minimum pixel excess masked by low temporal std (`std < 6.0`) strictly inside `clean_mask`.
- Body kinematics (`_encode`) uses unsupervised shadow-free foreground moments strictly inside `clean_mask`.
- The pixel-reward head (`W_rew`) is fit strictly online via ridge regression on observed scalar `ts.reward` (`2` parameters: `[exp(-10*d_tip^2), 1]` when a movable static landmark is detected across warmup episodes; `[0.5*(1+cos(th))*exp(-6*x^2), 1]` otherwise).

---

## 2. Proof A — Real MuJoCo `cartpole/swingup` Awakening (`12` Seeds `4240..4251`, `20.5s`)

Directly resolves `wave35`'s real MuJoCo `dmc_cartpole` `bits=0` dormancy on unmodified `dm_control.suite.load("cartpole", "swingup")` (`64×64×3` RGB) with simultaneous `16×16` `0.7` Switching-Mirror (`[0:16, 0:16]`) and `16×16` Noisy-TV (`[0:16, 48:64]`) visual distractors overlaid on raw RGB:

| Arm | Wake Rate | Selected $k$ | Used Bits (`Dyn` + `Saccade` + $D_{\rm res}$) | Decoy Admission | $D_{\rm res}$ Intact | $H=8$ Active RGB MSE | MSE Cut (`Wins`, Wilcoxon $p$) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **`Legacy_1Step_MSE`** (`wave35` wall) | **`0.0%` (`0/12`)** | `k=1` (dormant) | **`0.0`** | `0.0%` | n/a | `1,235.12` | `1.00×` (baseline) |
| **`Naive_NoRIPr`** (top-var patches) | `100.0%` | `k=4/8` | n/a | **`100.0%` (`12/12`)** | n/a | `1,235.12` | `1.00×` (decoy-captured) |
| **`OCCAM_v3_MacroSNR`** | **`100.0%` (`12/12`)** | **`k=4` (`4/12`), `k=8` (`8/12`)** | **`784.0`** (`760`b `int4` + `8`b + `16`b) | **`0.0%` (`0/12`)** | **`100.0%` (`12/12`)** | **`260.44`** | **`4.74×`** (**`12/12` wins**, **`p = 0.000488`**) |
| **Uncontrollable Neg. Control** (`12` seeds `4260..4271`) | **`0.0%` (`0/12`)** | `None` (`0/12` macro) | **`0` max** | **`0.0%` (`0/12`)** | n/a | n/a | **`0/12` false growth** |

- **Why `Legacy_1Step_MSE` Stays Dormant:** At $k=1$ (`dt = 0.01s`), the real MuJoCo thin pole moves `< 1` pixel (`k1_local_snr = 0.2684 << 3.0`), confirming `wave35`'s exact `0`-bit dilution dormancy.
- **Clean Awakening Without Decoy Capture:** Layer 2B `AutoMacroStepCalibrator` + `LocalSNRNormalizer` automatically lifts the horizon to `k=4` (`4/12` seeds) or `k=8` (`8/12` seeds); Layer 2A immutable `solve_ripr` + `RestartSupermartingaleR` certifies strictly the real MuJoCo cart+pole patches (`[27, 28, 35, 36, 43, (44), 51, 52, (59, 60)]`) with **`0.0%` (`0/12`) decoy admission** vs `100.0%` (`12/12`) decoy capture for `Naive_NoRIPr`, installing `760`-bit `Int4QuantizedDynamics` + `8`-bit frozen saccade via Layer 1 `AtomicEdits.takeover_swap` (`100%` $D_{\rm res}$ intact) for a **`4.74×`** `H=8` active-patch RGB MSE reduction (**`12/12` wins, `p = 0.000488`**).

---

## 3. Proof B — True Closed-Loop Official `dm_control` Task Return (`12` Seeds `4240..4251`, `214.9s`)

Both `OCCAM_ON` and `OCCAM_OFF_MSE` run the **EXACT SAME** compact pixel world model (`14`-weight 2-link angular dynamics on `reacher/easy` = `88` bits; `8`-weight zero-EIV shooting Euler-Lagrange dynamics on `cartpole/swingup` = `64–72` bits), **EXACT SAME** `2`-weight online pixel-reward head trained strictly from observed scalar `ts.reward`, **EXACT SAME** warmup budget (`4` episodes × `70`/`60` macro-steps), and **EXACT SAME** warm-started receding-horizon CEM MPC planner (`H=14/18`, `Np=80`, `2` iters). ONLY OCCAM Layer 1+2 (`solve_ripr` decoy quarantine + `RestartSupermartingaleR` `H=3` action-gain refutation & `AtomicEdits` stale-memory retirement) is toggled.

### 3A. Official `dm_control` `reacher/easy` (`600` Official Env Steps, `k=2`, `12` Seeds `4240..4251`)

| Regime | `OCCAM_ON` Return (Mean ± SD / Med) | `OCCAM_OFF_MSE` Return (Mean ± SD / Med) | `Random_Action` Mean | `ON` vs `OFF` Ratio (`Wins / Ties`) | Paired Wilcoxon $p$ (`ON vs OFF` / `ON vs Rand`) | `ON` `R`-Refute Rate (Mean Refs) | Decoy Rate (`ON` / `OFF`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`R1_Clean`** | **`406.67 ± 223.04`** (`543.0`) | `388.75 ± 240.06` (`550.5`) | `9.08` | `1.05×` (`2/12`, `5` ties) | `0.890625` / **`0.001953`** | `16.7%` (`0.17`) | `0%` / `0%` |
| **`R2_NoisyTV_SwitchingMirror`** | **`409.83 ± 226.89`** (`551.0`) | **`3.17 ± 4.43`** (`0.0`) | `9.08` | **`129.3×`** (**`11/12`**, `1` tie, `0` loss) | **`0.000977`** / **`0.000977`** | `16.7%` (`0.17`) | **`0%`** / `100%` |
| **`R3_ActionGaugeFlip`** (`135°` torque rot.) | **`238.17 ± 210.22`** (`218.5`) | **`4.50 ± 13.76`** (`0.0`) | `11.67` | **`52.9×`** (**`10/12`**, `2` ties, `0` loss) | **`0.001953`** / **`0.001953`** | **`100.0%`** (`1.08`; step `17–19`) | `0%` / `0%` |
| **`R4_MidEpisodeGravityShift`** (`g=[7.5,-5.5]`) | `306.08 ± 180.20` (`379.5`) | `332.17 ± 205.41` (`413.0`) | `3.42` | `0.92×` (`6/12`, `1` tie) | `0.764648` / **`0.000977`** | **`83.3%`** (`0.83`; step `107–128`) | `0%` / `0%` |

### 3B. Official `dm_control` `cartpole/swingup` (`1000` Official Env Steps, `k=4`, `12` Seeds `4240..4251`)

| Regime | `OCCAM_ON` Return (Mean ± SD / Med) | `OCCAM_OFF_MSE` Return (Mean ± SD / Med) | `Random_Action` Mean | `ON` vs `OFF` Ratio (`Wins / Ties`) | Paired Wilcoxon $p$ (`ON vs OFF` / `ON vs Rand`) | `ON` `R`-Refute Rate (Mean Refs) | Decoy Rate (`ON` / `OFF`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`R1_Clean`** | **`427.34 ± 227.11`** (`497.1`) | `455.07 ± 198.31` (`497.1`) | `75.76` | `0.94×` (`0/12`, `9` ties) | `0.250000` / **`0.002441`** | `25.0%` (`0.33`) | `0%` / `0%` |
| **`R2_NoisyTV_SwitchingMirror`** | **`326.12 ± 136.08`** (`322.1`) | **`74.45 ± 71.76`** (`58.7`) | `75.76` | **`4.38×`** (**`11/12`**, `0` ties) | **`0.000977`** / **`0.000488`** | `50.0%` (`0.58`) | **`0%`** / `100%` |
| **`R3_ActionGaugeFlip`** (`-1.0×` flip) | **`182.07 ± 81.73`** (`160.7`) | **`78.06 ± 31.49`** (`73.9`) | `76.29` | **`2.33×`** (**`10/12`**, `2` ties, `0` loss) | **`0.001953`** / **`0.002441`** | **`83.3%`** (`0.92`; step `6–10`) | `0%` / `0%` |
| **`R4_MidEpisodeGravityShift`** (`2.5×` $g_z$, $g_x=5.5$) | `222.06 ± 80.84` (`193.0`) | **`259.27 ± 84.32`** (`236.7`) | `36.18` | **`0.86×`** (`1/12`, `3` ties; see Honest Finding below) | `0.007812` *(OFF>ON)* / **`0.000488`** | **`75.0%`** (`0.75`) | `0%` / `0%` |

### Key Takeaways from Proof B
1. **Zero Clean-Regime Tax (`R1_Clean`):** Both `OCCAM_ON` and `OCCAM_OFF_MSE` achieve high official returns (`406.7` / `543.0` median on `reacher/easy` vs `9.1` Random; `427.3` / `497.1` median, peaks up to `764.2 / 1000` on `cartpole/swingup` vs `75.8` Random) with statistically indistinguishable clean parity (`p = 0.8906` on `reacher`, `p = 0.2500` on `cartpole`).
2. **Catastrophic Distractor Immunity (`R2_NoisyTV_SwitchingMirror`):** With `24×24` switching-mirror + Noisy-TV distractors overlaid on raw RGB, `OCCAM_OFF_MSE` collapses to Random (`3.17` on `reacher/easy`, `74.45` on `cartpole/swingup`), while `OCCAM_ON`'s Layer 2A `solve_ripr + R` firewall holds **`0.0%` decoy admission** and retains **`409.83`** (`129.3×` over `OFF`, `11/12` wins, `p = 0.000977`) on `reacher/easy` and **`326.12`** (`4.38×` over `OFF`, `11/12` wins, `p = 0.000977`) on `cartpole/swingup`.
3. **Rapid Active Shift Refutation & Recovery (`R3_ActionGaugeFlip`):** Under an unknown `135°` torque rotation (`reacher`) or `-1.0×` sign flip (`cartpole`), `OCCAM_OFF_MSE` collapses (`4.50` on `reacher`, `78.06` on `cartpole`), whereas `OCCAM_ON`'s Layer 2A `RestartSupermartingaleR` refutes the falsified model in **`3–6` steps** (`step 17–19` after 14-step init on `12/12` `reacher` seeds; `step 6–10` on `10/12` `cartpole` seeds), retires it via Layer 1 `freeze_or_retire`, executes a `22`-step active excitation re-probe, and recovers **`238.17`** (`52.9×` over `OFF`, `10/12` wins, `p = 0.001953`) on `reacher/easy` and **`182.07`** (`2.33×` over `OFF`, `10/12` wins, `p = 0.001953`) on `cartpole/swingup`.

---

## 4. Honest Failures, `R4` Bias–Variance Boundary & Candid Frontier Context (`failures.json`)

We deliberately preserve four genuine breaking points / negative findings without hiding or softening any metric:

1. **`F1_HighDoF_SparseReward_Hard` (Ultra-Tight Online Budget vs 1M-Step Frontier):**
   - **`cheetah/run` (`6` seeds, `6`-DoF moving-camera locomotion, `6D` actions, `72` bits, ~`1,120` warmup env steps):** `OCCAM_ON = 11.42 ± 7.08` vs `OCCAM_OFF_MSE = 9.01 ± 3.82` vs `Random = 10.65 ± 6.05` (`p = 1.0`). Complete structural break: a fixed-camera 2-DoF spatial-moment encoder cannot capture `6` articulated leg joints plus a tracking camera, leaving a ~`70×` gap vs published 1M-step, 10M+-parameter DreamerV3/TD-MPC2 (`700–850 / 1000`).
   - **`reacher/hard` (`6` seeds, tiny target radius `r = 0.015`, `88` bits, `560` warmup env steps):** `OCCAM_ON = 276.0 ± 276.0` (bimodal: `3/6` seeds score `550–555 / 600` when warmup touches the tiny 1–2 px target, while `3/6` seeds get `0` warmup hits -> `0.0` return; `Random = 0.0`), leaving a clear reliability gap vs 1M-step DreamerV3/TD-MPC2 (`800–950 / 1000`).
2. **`F2_FullFrameOcclusion_Noise` (`cartpole/swingup` Full-Frame RGB Gaussian Sensor Noise Sweep, `6` seeds/level):**
   - `sigma = 0`: `100%` wake (`12/12`), `0%` decoy.
   - `sigma = 20`: Layer 2B macro-step SNR drops below `3.0` (`0%` macro-wake), though Layer 2A `solve_ripr + R` still certifies `100%` (`6/6`) at `k=4` with `0%` decoy admission.
   - `sigma = 45` & `sigma = 80`: **Complete SNR collapse** (`0%` macro-wake, `0%` RIPr certification), demonstrating safe graceful dormancy (`0.0%` false decoy admission, `0` spurious bit growth) at the cost of missed awakening under severe full-frame noise.
3. **`F3_OpaqueDistractorTargetOcclusion_R2` (`reacher/easy` `R2` Zero-Information Occlusion Boundary):**
   - On `1/12` seeds (`seed = 4250`), the random target spawned with `>35%` overlap beneath the opaque `24×24` distractor box `[0:24, 40:64]` (here the remaining unoccluded edge still enabled `571.0`, whereas `100%` target occlusion is an information-theoretic wall for any RGB-only firewall).
4. **Honest Finding on `R4_MidEpisodeGravityShift` (Sign-Preserving Shift Bias–Variance Trade-Off):**
   - Although Layer 2A `RestartSupermartingaleR` reliably detected the real mid-episode MuJoCo gravity shift (`83.3%` on `reacher/easy`, `75.0%` on `cartpole/swingup`), **`OCCAM_ON` tied `OCCAM_OFF_MSE` on `reacher/easy` (`306.08` vs `332.17`, `6/12` wins, `p = 0.7646`) and trailed `OCCAM_OFF_MSE` on `cartpole/swingup` (`222.06` vs `259.27`, `1/12` wins, `p = 0.0078`)** (both vastly beating `Random = 3.42 / 36.18`, `p <= 0.000977`).
   - **Root Cause:** Under a **sign-preserving** gravity/damping shift, receding-horizon MPC (`0.04s` replanning) already rejects the bias via proportional feedback using its low-variance 240-sample pre-shift Jacobian. Flushing the entire pre-shift buffer (`dyn_buf = []`) upon `R`-refutation forces refitting the `8`-param nonlinear `cartpole` ODE from `16–32` low-excitation closed-loop post-shift samples, incurring an estimation-variance penalty unless pre-shift data is retained with exponential forgetting or L2 shrinkage toward the pre-shift Jacobian when `alpha > 0`! (By contrast, when the control Jacobian sign breaks as in `R3`, pre-shift data is actively toxic and hard flushing yields `52.9×` on `reacher` and `2.33×` on `cartpole`.)

---

## 5. Produced Files
- `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/occam_dmc_core.py` (`445` lines, AST-verified zero physics-state leakage)
- `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/eval_official_dmc.py`
- `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/summary.json`
- `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/failures.json`
- `research/_ops/wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/REPORT.md`
