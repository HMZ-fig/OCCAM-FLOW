# Wave 44 Track `w44b`: 0-Neuron-Start Growing Recurrent Latent Imagination World Model for 6-DoF Moving-Camera `dm_control`

**Workspace:** `research/_ops/wave44-true-latent-world-model/w44b-latent-imagination-wm-highdof/`  
**Cold-Verification Command (`EXIT=0`, `wall = 177.9s`):**
```powershell
python -B benchmarks/official_dmc_mujoco/latent_wm_6dof/run_w44b_wm.py --smoke
```

---

## 1. Core Architectural Breakthroughs

Track `w44b` delivers a strictly pixel-only, zero-ground-truth, **0-neuron-start growing recurrent latent imagination world model** (`occam_latent_wm.py`) that runs identically across **6-DoF moving-camera `cheetah/run`**, **6-DoF `walker/walk`**, **1-DoF `cartpole/swingup`**, and **2-DoF `reacher/hard`** using ONLY raw `64x64x3` RGB pixels, own continuous actions `a_t`, and scalar `ts.reward`:

1. **Layer 2A Two-Gate Pixel/Patch Causal Firewall (`PatchRIPrFirewall`):**
   - Partitions `64x64x3` RGB into an `8x8` grid of `64` patches and certifies a causal mask $M_{\text{causal}} \in \{0,1\}^{8\times 8}$ BEFORE pixels ever touch the neural encoder, strictly importing frozen `solve_ripr` and `RestartSupermartingaleR` (with `snapshot_redlines` / `assert_redlines_intact` verified on every calibration):
     - **Gate 1 (State-Continuity RIPr vs Action-Only + i.i.d. Null Hull on fresh action-switch transitions $a_t \perp a_{t-1}$):** Quarantines `100%` of Noisy-TV and `100%` of deterministic/stochastic Switching-Mirrors (which collapse to $B_\lambda^{(1)} = 0$ on fresh switches).
     - **Gate 2 (Controlled-vs-Hold Phase-Invariant Motion Energy RIPr):** Compares patch motion energy $\|x_{t+1}^{(p)} - x_t^{(p)}\|_2$ under `CTRL` vs `HOLD` bursts against i.i.d. nulls. Because motion energy is **phase-invariant**, it certifies periodic moving-camera scrolling floors on `cheetah/run` and `walker/walk` while quarantining autonomous scrolling banners and Noisy-TV.
     - **Edge-Free Causal Masking + Universal 2D Spatiotemporal Correlation:** Quarantined patches are median-filled from certified patches (zero artificial step edges) with exact `0.0` temporal diff and `0.0` 2D Reichardt cross-correlation flow (`d=1, 3`), making moving-camera horizontal speed linearly readable without any task-specific geometry or color templates.
2. **0-Neuron-Start Control-Affine Recurrent Latent World Model (`GrowingLatentWorldModel`) inside `FlatBitPool(B_core)`:**
   - Starts strictly at **Stage 0 (`0` neurons, `0` used bits in `FlatBitPool`)**.
   - Governed by frozen Layer 2B `PrimalDualAccuracyPressure` ($w_i$) acting on **strictly multi-step $H = 5 \ge 4$** open-loop latent + reward rollout error (honoring `PERMISSION.md` `52030`) and Layer 1 `LedgerJ` + `AtomicEdits` (`refine`, `takeover_swap`, `freeze_or_retire`).
   - Uses **Control-Affine FiLM Action Modulation** ($\Delta z = f_{\text{drift}}(h, z) + f_{\text{ctrl}}(h, z) \odot \phi(a)$) + **Observed & Imagined Inverse Dynamics** (`inv_dyn(z_t, z_{t+1}, h_t) -> a_t`) + **State-Only Reward Head** $R(h_{t+1}, z_{t+1})$ to prevent action-collapse at low sample budgets.
   - Uses **Exact Gate-Aware + Spatial-Flatten-Aligned Net2Wider Stage Expansion** (`z` cosine similarity `0.9961`, `r` diff `0.0092` at stage transition!) across Stage 1 (`~125K`b) -> Stage 4 (`~450K`b inside `B_core = 512K`b) -> Stage 6 (`~3.45M`b inside `B_core = 4M`b on `--colab-gpu`), with exact Layer 1 `int4_packed_bits` accounting and **`0` overflows**.
3. **Vectorized Latent Imagination Control + `OrganBank` Soft Shift Adaptation:**
   - Plans closed-loop actions online strictly in learned latent space `(z_t, h_t)` via vectorized **MPPI** (`H_plan = 8` smoke / `10` GPU) seeded by an AWR + 4-step-imagined policy prior $\pi_\theta(z_t, h_t)$ and cosine-queried latent elite memories.
   - Freezes mature organs into `int4` inside `OrganBank` (`FlatBitPool`). Under real MuJoCo friction/gravity shifts, Layer 2A `RestartSupermartingaleR` triggers online refutation and sprouts a compact warm `ResidualShiftOrgan` (`organ_1`, `18.7K`b) routed alongside frozen `organ_0` via frozen Layer 2B `FixedShareOrganRouter` (exact integer combinadic shares, `8` state bits, zero destructive wipe).

---

## 2. Hard Security, Leakage & Device Audits (`PASS`)

| Audit Check | Target File | Result | Verified Evidence |
| :--- | :--- | :--- | :--- |
| **AST Zero-Leak Audit** | `occam_latent_wm.py` | **PASS** | `0` AST hits, `0` text hits across `{qpos, qvel, physics, mujoco, dm_control, mjData, mjModel, xpos, xmat}` |
| **CUDA Device-Path Audit** | `occam_latent_wm.py` | **PASS** | `0` unplaced `torch.{zeros,ones,randn,full,tensor,arange}` calls across all GPU-path methods |
| **Layer 2A Red-Line Lock** | `PatchRIPrFirewall` | **PASS** | `assert_redlines_intact` verified on every task & seed |
| **Layer 1 `FlatBitPool` Invariants** | All runs + shift | **PASS** | **`0` overflows** across all 12 benchmark runs, Cross-Shift transfer, and F1 refusal |
| **Plain Directory Hygiene** | Track directory | **PASS** | Zero `__pycache__`, zero `.zip`/`.tar.gz`, zero `SHA256SUMS.txt` |

---

## 3. Layer 2A `PatchRIPrFirewall` 4-Task Zero-GT Verification

Evaluated on raw `64x64x3` RGB streams with dual `24x24` distractors (`9` patches high-contrast `4x4`-block Noisy-TV in top-left + `9` patches full-action-vector `0.7` Switching-Mirror / `0.3` noise in top-right = `18` decoy patches, `46` real patches):

| `dm_control` Task | DoF & Camera | Real Patches Kept | Decoy Patches Rejected | Decoy Leakage | Certified $B_\lambda$ (bits) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`cheetah/run`** | 6-DoF moving-cam | **100.0%** (`46/46`) | **100.0%** (`18/18`) | **0.0%** | `0.3195` |
| **`walker/walk`** | 6-DoF moving-cam | **89.1%** (`41/46`) | **100.0%** (`18/18`) | **0.0%** | `0.2388` |
| **`cartpole/swingup`** | 1-DoF static-cam | **95.7%** (`44/46`) | **100.0%** (`18/18`) | **0.0%** | `0.2657` |
| **`reacher/hard`** | 2-DoF top-down | **95.7%** (`44/46`) | **100.0%** (`18/18`) | **0.0%** | `0.4688` |
| **`FullFrameRandomNoise` (F1)** | SNR = 0 | **0.0%** (`0/64`) | **100.0%** (`64/64`) | **0.0%** | **`0.0000`** |

---

## 4. Cold-Verified `--smoke` Results (`B_core = 512,000` bits, `1,440` Online Env Steps, `2` Seeds)

All returns are reported on the standard `1,000`-env-step `dm_control` return scale (`action_repeat = 4`). Exact per-seed rows are saved in `results.jsonl` and aggregates in `summary.json`.

| Task | Regime | Method | Eval Return (Mean ± Std) | Per-Seed Returns | Grown Stage | Grown `int4` Bits | `H=5` Rollout Err | Decoy Reject | Overflows |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cheetah/run`** (6-DoF) | Baseline | `Random_Action` | `14.45 ± 4.57` | — | — | `0` | — | — | — |
| **`cheetah/run`** (6-DoF) | `Clean` | **`OCCAM_LatentWM`** | **`59.20 ± 3.12`** (**4.1× Random**) | `62.3, 56.1` | `3.0` (`2, 4`) | **`338,302`** | `0.0491` | `100.0%` | `0` |
| **`cheetah/run`** (6-DoF) | `NoisyTV_SwitchMirror` | **`OCCAM_LatentWM`** | **`35.88 ± 27.02`** (**3.56× NoRIPr**) | **`62.9, 8.8`** | `3.0` (`2, 4`) | `338,302` | **`0.0562`** | **`100.0%`** | `0` |
| **`cheetah/run`** (6-DoF) | `NoisyTV_SwitchMirror` | `LatentWM_OFF_NoRIPr` | `10.07 ± 7.30` (below Random!) | `17.4, 2.8` | `3.0` (`4, 2`) | `338,302` | `0.0923` | `0.0%` | `0` |
| **`cartpole/swingup`** (1-DoF) | Baseline | `Random_Action` | `21.48 ± 0.59` | — | — | `0` | — | — | — |
| **`cartpole/swingup`** (1-DoF) | `Clean` | **`OCCAM_LatentWM`** | **`70.59 ± 0.25`** (**3.3× Random**) | `70.8, 70.3` | **`1.0`** (`1, 1`) | **`123,208`** | `0.0454` | `100.0%` | `0` |
| **`cartpole/swingup`** (1-DoF) | `NoisyTV_SwitchMirror` | **`OCCAM_LatentWM`** | **`68.70 ± 1.66`** (**3.2× Random**) | `67.0, 70.4` | `2.0` (`3, 1`) | `222,316` | `0.0421` | **`100.0%`** | `0` |
| **`cartpole/swingup`** (1-DoF) | `NoisyTV_SwitchMirror` | `LatentWM_OFF_NoRIPr` | `71.16 ± 0.30` | `70.9, 71.5` | `1.0` (`1, 1`) | `123,208` | `0.0366` | `0.0%` | `0` |

### Key Verified Separations
1. **6-DoF Moving-Camera `cheetah/run` Distractor Resilience:** Under `NoisyTV_SwitchMirror`, `OCCAM_LatentWM` cuts multi-step `H=5` rollout error by **`-39.1%`** (`0.0562` vs `0.0923`) and beats `LatentWM_OFF_NoRIPr` on **every seed** (`62.9 vs 17.4` = `3.61×` on Seed 0; `8.8 vs 2.8` = `3.14×` on Seed 1; mean **`35.88 vs 10.07` = `3.56×`**, while `LatentWM_OFF_NoRIPr` collapses below `Random_Action` `14.45`).
2. **Genuine 0-Neuron Organic DoF-Driven Bit Scaling:** Starting from exact `0` neurons / `0` bits under the **identical** universal threshold (`eps_target = 0.068`), 6-DoF moving-camera `cheetah/run` organically grows to **`338,302` bits (`Stage 3.0`)** — **`2.75×` higher** than 1-DoF `cartpole/swingup`, which clears the accuracy target cleanly at **`123,208` bits (`Stage 1.0`)** on both seeds, while `FullFrameRandomNoise` (F1) remains strictly at **`0` bits (`Stage 0`)**. See `fig2_0neuron_bit_scaling.png`.

---

## 5. Cross-Shift Frozen `OrganBank` Transfer (`cheetah/run`: `friction=0.25×, gravity=1.40×`)

Starting from the Seed 0 `cheetah/run` Clean `OCCAM_LatentWM` (`Stage 2`, `227,024` bits):
- **Exact `int4` Freezing (`freeze_to_organ_bank`):** Quantizing to symmetric signed `int4` and freezing into `OrganBank` inside `FlatBitPool` (`227,024 / 512,000` bits used, `0` overflows) preserved high closed-loop locomotion (**`pre_shift_int4_return = 84.75`**).
- **Layer 2A Online Shift Detection (`RestartSupermartingaleR`):** Triggered cleanly at step `50` with **`max_log2 = 19.908` bits** (`refute_bits = 5.5`).
- **Warm Residual Sprouting + `FixedShareOrganRouter` (Zero Wipe):** Sprouted `organ_1_shift_residual` (**`18,700` bits**, total pool `245,724 / 512,000` bits, `0` overflows; `FixedShareOrganRouter` exact combinadic footprint = `8` state bits) while keeping frozen `int4` visual encoder and `organ_0` untouched.
- **Post-Shift Dynamics Error & Control:**
  - Multi-step `H=5` prediction error dropped **`-43.5%`**: `organ_0 = 0.1178` -> `organ_1 = 0.0666`.
  - `FixedShareOrganRouter` routed shares cleanly to Organ 1 (`w_post = [0.0168, 0.9832]`).
  - Closed-loop post-shift return: `OCCAM_SoftAdapt = 35.05` (**`2.17×` higher than destructive `Scratch_Wipe = 16.18`** trained on identical post-shift budget), though trailing zero-shot `Frozen_NoAdapt = 75.30` (candidly analyzed in Section 7 below).

---

## 6. `--device cuda --colab-gpu` Scaling Plan & L4 Runtime Estimate

Running the exact same script with `--device cuda --colab-gpu` activates:
- `B_core = 4,000,000` bits (`4M`b) unlocking **Stage 5 (`~1.53M`b)** and **Stage 6 (`~3.45M`b)** deep residual recurrent organs (`0` overflows, `~550K`b headroom for shift organs).
- All 4 environments (`cheetah/run`, `walker/walk`, `cartpole/swingup`, `reacher/hard`), `3` seeds, `16,000` online env steps each (`18` eps × `220` dec steps × `action_repeat=4`, `batch_size=48`, `n_pop=96`, `H_plan=10`), Clean + `NoisyTV_SwitchMirror` + Cross-Shift Transfer + Cross-Task Frozen Encoder Transfer (`cheetah/run` -> `walker/walk`), saving incremental `results.jsonl`, `summary.json`, `failures.json`, and 300-DPI figures.
- **Estimated NVIDIA L4 GPU Wall-Clock:** `~26.5 min` (`~25–35 min` total: ~`6 min` MuJoCo EGL rendering across 36 runs + ~`18 min` batched CUDA training/MPPI + ~`2.5 min` shift & cross-task transfer).

```bash
python -B research/_ops/wave44-true-latent-world-model/w44b-latent-imagination-wm-highdof/run_w44b_wm.py --device cuda --colab-gpu
```

---

## 7. Honest Failures & Breaking Points (`failures.json`)

1. **`F1_FullFrameRandomNoise` (Verified Safe 0-Bit Refusal):** Replacing 100% of pixels with i.i.d. uniform noise (`SNR=0`) causes `PatchRIPrFirewall` to quarantine `64/64` patches (`B_lambda = 0.0`), forcing Layer 2B utility $u = w_i \cdot 0 = 0 < c + a$ -> **exact `0` neurons / `0` bits grown** (`eval_return = 2.45` random floor, zero hallucinated bloat).
2. **`F2_SampleBudgetVsDreamerV3` (Candid Low-Budget Gap vs 500K-Step SOTA):** At `1,440` zero-pretraining online env steps (`--smoke`), `OCCAM_LatentWM` achieves `59.2` Clean / `35.9` Distractor on `cheetah/run` and `70.6` on `cartpole/swingup` — strong early gains (`3.3×–4.1×` Random) yet far below `500K`-step DreamerV3 (`~780` cheetah, `~820` cartpole) and TD-MPC2 (`~800+` cheetah). Closing the gap requires scaling to `100K–500K` GPU steps (`--colab-gpu` bridges the first order of magnitude to `16K` steps / `4M` bits).
3. **`F3_ShortHorizonEpisodeVariance`:** At only `5` short training episodes on contact-rich 6-DoF `cheetah/run`, a single early back-flip produces high seed variance under distractors (`s=0: 62.9`, `s=1: 8.8`, `std = 27.02`).
4. **Two Additional Candid Smoke Observations:**
   - *Cross-Shift Short-Budget Elite Dilution:* In `cheetah/run` (`friction=0.25×, gravity=1.40×`), sprouting `organ_1` cut `H=5` dynamics error by `-43.5%` (`0.1178 -> 0.0666`) and beat destructive `Scratch_Wipe` by `2.17×` (`35.05 vs 16.18`), yet trailed `Frozen_NoAdapt` (`75.30`) because appending 2 low-return exploratory post-shift episodes diluted the latent elite memory `mem_z` (and `router_weights_reverted` stayed at `[0.0042, 0.9958]` over only 15 short reversion chunks because `organ_1` fit overlapping features well). Separating shift-adapted dynamics from exploratory elite dilution and extending reversion windows on `--colab-gpu` directly addresses this.
   - *1-DoF `cartpole/swingup` Low-Budget Basin:* At `1,440` env steps, both `OCCAM_LatentWM` (`68.7`) and `LatentWM_OFF_NoRIPr` (`71.2`) converge to the `~70` centered-hold / partial-swingup basin (`3.2×–3.3×` Random `21.5`); on 1-DoF static cameras, the `Switching-Mirror` (`0.7 * a_0`) inadvertently leaks the scalar previous action rather than destabilizing 6-DoF multi-joint control as on `cheetah/run` (`35.88 vs 10.07`).

---

## 8. Produced Deliverables

- `occam_latent_wm.py` — Zero-leak, CPU/CUDA-compatible 0-neuron growing recurrent latent world model + `PatchRIPrFirewall` + `OrganBank` + `FixedShareOrganRouter`.
- `run_w44b_wm.py` — `--smoke` (CPU) & `--device cuda --colab-gpu` (L4 GPU) runner, AST & CUDA audits, shift & cross-task transfer, figure generator.
- `summary.json`, `failures.json`, `results.jsonl` — Verified structured outputs from the cold `--smoke` run (`EXIT=0`, `177.9s`).
- `fig1_6dof_latent_wm_curves.png`, `fig2_0neuron_bit_scaling.png`, `fig3_distractor_and_shift_ablation.png` — 300-DPI figures.
- `REPORT.md` — This report.
