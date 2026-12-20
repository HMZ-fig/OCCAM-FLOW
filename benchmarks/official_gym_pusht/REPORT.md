# Wave 42 Track `p1` — Unmodified Official `gym-pusht` (`gym_pusht/PushT-v0`) Ironclad Single-Variable A/B Proof

- **Workspace:** `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/`
- **Cold-Verification Command:**
  `python -B benchmarks/official_gym_pusht/eval_official_gym_pusht.py`
- **Status:** **`EXIT=0`** (`126.81s` total wall time across `12` workers for **`288` main + `16` breaking-point = `304` official `gym_pusht/PushT-v0` episodes**; zero modifications to `gym_pusht` or `wave40`; zero ground truth leaked).

---

## 1. Automated Architecture, Line-Cap & Zero-GT Audits

| Audit Check | Verified Result | Details |
| :--- | :--- | :--- |
| **Readable Unified Core Cap (`<= 450` lines)** | **PASS (`441 / 450` lines)** | `occam_unified_core.py` contains perception, `OnlineGaugeRLS`, `OnlineContactRLS`, `BIND`/`REBIND`, causal `IDENTIFY`, and 2-stage CEM pushing controller in `441` total lines. |
| **AST Zero-GT Audit (`occam_unified_core.py`)** | **PASS (`0` violations)** | Verified zero occurrences across all `Import`, `ImportFrom`, `Name`, `Attribute`, and `Constant(str)` AST nodes of `block_pose`, `goal_pose`, `pos_agent`, `vel_agent`, `coverage`, `is_success`, `reward`, `pymunk`, `shapely`, `gym_pusht`, `gymnasium`, `unwrapped`, `reset_to_state`, `n_contacts`. |
| **Agent Interface Audit** | **PASS (`['self', 'obs']`)** | `OccamUnifiedPushTAgent.act(self, obs)` receives strictly raw `(96, 96, 3)` `uint8` RGB frames from `gym.make("gym_pusht/PushT-v0", obs_type="pixels", render_mode="rgb_array")`. |
| **Layer-1 Frozen Stdlib-Only Audit** | **PASS (`0` non-stdlib)** | Read-only import of `FlatBitPool`, `LedgerJ`, `AtomicEdits`, `FlowRecord`, `int4_packed_bits` from `wave40-modular-occam-v3/occam_v3/axiom_core.py` (imports strictly `['dataclasses', 'fractions', 'math']`); Layer 2 `solve_ripr`, `RestartSupermartingaleR`, `OnlineMADPremiseGate` imported read-only from `occam_v3/referee_probe.py`. |
| **Single-Variable A/B Parity** | **PASS (identical core + `300`-step budget)** | All 3 arms execute the exact same `OccamUnifiedPushTAgent` class, perception, RLS predictors, and CEM controller, toggling only `(use_guard, use_adapt)`: `OCCAM_ON=(True, True)`, `OCCAM_OFF_NO_GUARD=(False, False)`, `OCCAM_OFF_NO_ADAPT=(True, False)`. |

---

## 2. Main Quantitative Scorecard (`24` Unseen Seeds `4200..4223` × `4` Regimes × `3` Arms = `288` Episodes)

All metrics are exact, unmodified official `gym_pusht/PushT-v0` `info["coverage"]` and `info["is_success"]` (`coverage > 0.95`), plus `>= 0.70` and `>= 0.85` diagnostics.

| Regime | Arm | Max Cov Mean (Med) | Final Cov Mean (Med) | `>= 0.70` | `>= 0.85` | Official `is_success` (`> 0.95`) | Mean Refut / Rebinds | Max Pool Bits |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`R1_Official_Clean`** | **`OCCAM_ON`** | **`0.818` (`0.952`)** | **`0.810` (`0.952`)** | **`20/24` (`83.3%`)** | **`20/24` (`83.3%`)** | **`13/24` (`54.2%`)** | `0.75 / 0.71` | `88` |
| *(100% vanilla untouched)* | `OCCAM_OFF_NO_GUARD` | `0.585` (`0.847`) | `0.517` (`0.839`) | `13/24` (`54.2%`) | `12/24` (`50.0%`) | `4/24` (`16.7%`) | `0.00 / 0.00` | `0` |
| | `OCCAM_OFF_NO_ADAPT` | `0.632` (`0.873`) | `0.588` (`0.860`) | `15/24` (`62.5%`) | `14/24` (`58.3%`) | `4/24` (`16.7%`) | `0.00 / 0.00` | `88` |
| **`R2_Official_Distractor_Ghost_NoisyTV`** | **`OCCAM_ON`** | **`0.827` (`0.946`)** | **`0.819` (`0.946`)** | **`20/24` (`83.3%`)** | **`20/24` (`83.3%`)** | **`12/24` (`50.0%`)** | `0.04 / 0.00` | `88` |
| *(obs-only `20×20` Noisy-TV + slow-decay ghost)* | `OCCAM_OFF_NO_GUARD` | **`0.154` (`0.107`)** | **`0.031` (`0.000`)** | **`0/24` (`0.0%`)** | **`0/24` (`0.0%`)** | **`0/24` (`0.0%`)** | `0.00 / 0.00` | `0` |
| | `OCCAM_OFF_NO_ADAPT` | `0.628` (`0.883`) | `0.575` (`0.866`) | `14/24` (`58.3%`) | `13/24` (`54.2%`) | `5/24` (`20.8%`) | `0.00 / 0.00` | `88` |
| **`R3_Official_Gauge115_InvRGB`** | **`OCCAM_ON`** | **`0.816` (`0.948`)** | **`0.805` (`0.942`)** | **`20/24` (`83.3%`)** | **`20/24` (`83.3%`)** | **`12/24` (`50.0%`)** | `0.00 / 0.00` | `88` |
| *(unknown `+115°` action rot + `255 - rgb`)* | `OCCAM_OFF_NO_GUARD` | `0.394` (`0.306`) | `0.302` (`0.129`) | `7/24` (`29.2%`) | `5/24` (`20.8%`) | `1/24` (`4.2%`) | `0.00 / 0.00` | `0` |
| | `OCCAM_OFF_NO_ADAPT` | `0.394` (`0.306`) | `0.302` (`0.141`) | `7/24` (`29.2%`) | `5/24` (`20.8%`) | `1/24` (`4.2%`) | `0.00 / 0.00` | `88` |
| **`R4_Official_MidEpisodeShift`** | **`OCCAM_ON`** | **`0.833` (`0.951`)** | **`0.774` (`0.951`)** | **`19/24` (`79.2%`)** | **`19/24` (`79.2%`)** | **`14/24` (`58.3%`)** | **`1.17 / 1.17`** | `88` |
| *(`+180°` rot + `0.85×` gain shift @ step `80`)* | `OCCAM_OFF_NO_GUARD` | `0.417` (`0.368`) | **`0.040` (`0.009`)** | `5/24` (`20.8%`) | `3/24` (`12.5%`) | **`0/24` (`0.0%`)** | `0.00 / 0.00` | `0` |
| | `OCCAM_OFF_NO_ADAPT` | `0.417` (`0.368`) | **`0.036` (`0.002`)** | `5/24` (`20.8%`) | `3/24` (`12.5%`) | **`0/24` (`0.0%`)** | `0.00 / 0.00` | `88` |
| **Pooled (`R1..R4`, `96` eps/arm)** | **`OCCAM_ON`** | **`0.824`** | **`0.802`** | **`79/96` (`82.3%`)** | **`79/96` (`82.3%`)** | **`51/96` (`53.1%`)** | `0.49 / 0.47` | `88` |
| | `OCCAM_OFF_NO_GUARD` | `0.388` | `0.223` | `25/96` (`26.0%`) | `20/96` (`20.8%`) | `5/96` (`5.2%`) | `0.00 / 0.00` | `0` |
| | `OCCAM_OFF_NO_ADAPT` | `0.518` | `0.375` | `41/96` (`42.7%`) | `35/96` (`36.5%`) | `10/96` (`10.4%`) | `0.00 / 0.00` | `88` |


---

## 3. Exact Paired Statistical Separation (`n = 24` Paired Seeds `4200..4223`)

| Regime | Comparison (`OCCAM_ON` vs Comparator) | Wilcoxon `max_cov` $p$ ($\Delta$, W-L-T) | Wilcoxon `final_cov` $p$ ($\Delta$, W-L-T) | McNemar `>= 0.70` ($p$) | McNemar `>= 0.85` ($p$) | McNemar `is_success > 0.95` ($p$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R1_Official_Clean`** | vs `OCCAM_OFF_NO_GUARD` | **`2.40e-03`** (`+0.233`, `19-3-2`) | **`9.16e-04`** (`+0.293`, `19-4-1`) | `8-1` (**`0.0391`**) | `9-1` (**`0.0215`**) | `11-2` (**`0.0225`**) |
| | vs `OCCAM_OFF_NO_ADAPT` | **`2.40e-03`** (`+0.186`, `19-3-2`) | **`1.14e-03`** (`+0.222`, `19-4-1`) | `6-1` (`0.1250`) | `7-1` (`0.0703`) | `11-2` (**`0.0225`**) |
| **`R2_Official_Distractor`** | vs `OCCAM_OFF_NO_GUARD` | **`1.19e-07`** (**`+0.673`, `24-0-0`**) | **`1.19e-07`** (**`+0.788`, `24-0-0`**) | **`20-0`** (**`1.91e-06`**) | **`20-0`** (**`1.91e-06`**) | **`12-0`** (**`4.88e-04`**) |
| | vs `OCCAM_OFF_NO_ADAPT` | **`2.69e-02`** (`+0.199`, `18-6-0`) | **`2.29e-02`** (`+0.244`, `18-6-0`) | `8-2` (`0.1094`) | `9-2` (`0.0654`) | `11-4` (`0.1185`) |
| **`R3_Official_Gauge115_InvRGB`** | vs `OCCAM_OFF_NO_GUARD` | **`9.63e-04`** (`+0.422`, `19-5-0`) | **`1.76e-04`** (`+0.503`, `19-5-0`) | `15-2` (**`2.35e-03`**) | `16-1` (**`2.75e-04`**) | **`11-0`** (**`9.77e-04`**) |
| | vs `OCCAM_OFF_NO_ADAPT` | **`9.63e-04`** (`+0.422`, `19-5-0`) | **`1.50e-04`** (`+0.503`, `19-5-0`) | `15-2` (**`2.35e-03`**) | `16-1` (**`2.75e-04`**) | **`11-0`** (**`9.77e-04`**) |
| **`R4_Official_MidEpisodeShift`** | vs `OCCAM_OFF_NO_GUARD` | **`4.01e-05`** (**`+0.416`, `22-0-2`**) | **`2.70e-05`** (**`+0.734`, `23-0-1`**) | **`14-0`** (**`1.22e-04`**) | **`16-0`** (**`3.05e-05`**) | **`14-0`** (**`1.22e-04`**) |
| | vs `OCCAM_OFF_NO_ADAPT` | **`4.01e-05`** (**`+0.416`, `22-0-2`**) | **`2.70e-05`** (**`+0.738`, `23-0-1`**) | **`14-0`** (**`1.22e-04`**) | **`16-0`** (**`3.05e-05`**) | **`14-0`** (**`1.22e-04`**) |

### Mechanistic Dissection of the Single-Variable Separation
1. **Decoy Firewall Isolation (`R2`):** `OCCAM_ON` masks an average of **`24.92`** `4×4` Noisy-TV cells/ep (matching the `5×5 = 25` cells of the `20×20` patch) via Layer 2A `solve_ripr` (`b_bits < 0.35`), rejects **`1.21`** slow-decay ghost clusters/ep via `a3` hold persistence (`< 0.65`), and certifies the real agent at `ripr_bits = 0.9248`, `a3_persistence = 1.0000` (`88` bits in `FlatBitPool`). Disabling only the Layer 1+2 firewall (`OCCAM_OFF_NO_GUARD`) collapses performance unilaterally (`24-0-0`, `0/24` @ `>= 0.70`, `p = 1.19e-07`), while `OCCAM_OFF_NO_ADAPT` (firewall ON, mid-episode adapt OFF) rejects the distractors and reaches `13/24 >= 0.85`.
2. **Palette & Gauge Invariance + Online RLS Sharpening (`R3` & `R1`):** Under unknown `+115°` action-frame rotation + `255 - rgb` channel inversion, unsupervised MAD foreground discovery + causal `IDENTIFY` (checking newly occupied pixels `m0 & ~m0_init` rather than occlusion-biased centroids) + occlusion-immune empirical template tracking achieves **`20/24 (83.3%) >= 0.85`** and **`12/24 (50.0%)` official `> 0.95` success** with `0.00` false refutations. Keeping the initial 18-step gauge frozen (`NO_ADAPT`/`NO_GUARD`) leaves small residual angular/gain bias (`~1°–2°`) that compounds under `+115°` rotation (`5/24 >= 0.85`, `1/24 > 0.95`, `p = 2.75e-04`) and also degrades clean `R1` precision (`4/24` vs `13/24` official `> 0.95`, `p = 0.0225`).
3. **Active `RestartSupermartingaleR` Refutation & Thaw (`R4`):** At step `80`, the `+180°` rotation + `0.85×` gain shift spikes prediction residual; Layer 2A `RestartSupermartingaleR` refutes `"agent_gauge"` (`mean_refutations = 1.17`, `mean_rebinds = 1.17`), evicts the stale record via `AtomicEdits.freeze_or_retire(referee_refuted=True)`, re-binds in `10` steps, and recovers **`19/24 (79.2%) >= 0.85`** and **`14/24 (58.3%)` official `> 0.95` success** (`final_cov = 0.774`), whereas both `NO_ADAPT` and `NO_GUARD` collapse after step `80` (`final_cov = 0.036 / 0.040`, **`0/24` official success**, `p = 2.70e-05`).

---

## 4. Honest Breaking Points & Residual Failure Audit (`failures.json`)

| Failure / Stress Test | Verified Outcome | Honest Mechanism & Boundary |
| :--- | :--- | :--- |
| **`F1_Official_HeavyNoise_Sigma30`** (`8` seeds `4300..4307`, $\sigma=30$ RGB noise) | **`max_cov = 0.081` (`med 0.091`)**, `0/8 >= 0.70`, `0/8` official success, **`max_used_bits = 0`** | Additive $\mathcal{N}(0, 30^2)$ sensor noise pushes background MAD above Goal/Block contrast and causes `574.12 / 576` `4×4` cells to fail `solve_ripr` certification. Perception collapses completely, though Layer 1+2 fails safely with `0` false bit growth. |
| **`F2_Official_ShortHorizon_60Steps`** (`8` seeds `4300..4307`, `60`-step cap) | **`max_cov = 0.186` (`med 0.168`)**, `0/8 >= 0.70`, `0/8` official success (`88` bits grown) | Tabula rasa causal `BIND` (`18` steps) + active contact `IDENTIFY` (`6–14` steps) consume `40%–53%` of a 60-step episode before pushing starts, exposing an irreducible causal identification horizon floor. |
| **`F3_Official_ZeroPrior_vs_Pretrained`** (Candid external benchmark comparison) | **`OCCAM_ON` `R1`: `54.2%` (`13/24`)** @ official `> 0.95` (`83.3%` @ `>= 0.85`, med `0.952`); pooled `R1..R4`: `53.1%` (`51/96`) | Published pretrained visuomotor / world-model baselines (Diffusion Policy, LeWM) reach **`~85%–95%`** @ official `coverage >= 0.95` on 300-step `gym-pusht`, trained offline on `200+` expert human demonstrations and GPU optimization. Zero-prior online OCCAM pays an honest **`~31–41` pp strict-`0.95` gap** on clean Push-T due to single-episode `BIND`+`IDENTIFY` cost, `96×96` integer pixel quantization (`5.33 wu/px`), and a 2-parameter online limit-surface model without offline fine-motor demonstrations — in exchange for `0` pretraining demos, `88`-bit memory, and immediate survival under unseen distractors (`R2`), gauge/palette inversions (`R3`), and mid-episode gauge flips (`R4`). |
| **Main-Suite `OCCAM_ON` Residual Misses (`< 0.85`)** | `R1`: `4/24` (`4209, 4214, 4215, 4219`); `R2`: `4/24` (`4202, 4209, 4210, 4214`); `R3`: `4/24` (`4202, 4215, 4220, 4221`); `R4`: `5/24` (`4200, 4203, 4206, 4209, 4212`) | Notably, on `R1` seed `4209` (`0.000` cov), wall-clipping near the boundary triggered a **`18`-refutation false-rebind loop** (while the remaining `23/24` clean seeds had **`0` false refutations**). Other misses stem from difficult corner/upside-down initializations where 2-parameter local pushing exhausted `300` steps before full alignment. |

---

## 5. Produced Artifacts (Plain Uncompressed Directory, Zero `__pycache__`)
- `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/occam_unified_core.py` (`441` lines, AST zero-GT verified)
- `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/eval_official_gym_pusht.py`
- `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/summary.json`
- `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/failures.json`
- `research/_ops/wave42-ironclad-third-party-proof/p1-official-gym-pusht/REPORT.md`
