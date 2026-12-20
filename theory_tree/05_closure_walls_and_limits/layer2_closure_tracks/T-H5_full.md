# Track T-H5: `OCCAM-FLOW v5.7` Engineering Blueprint (`v5.42` Audit + Exact T4 Bits/Speed)

> **Grounded facts checked on disk (no files edited):** `occam_v542_rssm.py` (1157 lines), `run_v54_harness.py`, `occam_v56_unified.py`, `run_v56_fast.py`, `v54_common.py`, `v53_common.py`, `v56_components.py`, and `latent_wm_6dof_v56/results/summary_*.json` + `stdout_D2*.log` / `stdout_D1*.log`.

---

## 1. Audit of `occam_v542_rssm.py` — Why It Was Sidelined in `v5.4`

`v542` is **not even registered** in `run_v54_harness.py:36-38` (`VARIANT_REGISTRY = {"v543": ...}`) and has zero saved runs under `latent_wm_6dof_v54/results/`. Exact bugs/hazards found in code:

1. **No `GradScaler` under `fp16` on T4 (`:378-382, :702, :768, :830, :839`):** `get_amp_dtype()` returns `torch.float16` on Turing (`major < 8`, `v53_common.py:1002`), yet all 3 `.backward()` calls run unscaled. Small `actor`/`critic`/`decoder` grads underflow to `0`; `softmax`/`softplus`/`GroupNorm` overflow to `NaN`. (`gru` is forced to `fp32` at `:563`, killing Tensor Cores.)
2. **Decoder / Mask / `symlog` Flaws (`:207-230, :703-705, :740-741`):**
   - **Mask-then-shift leak:** `mask_and_center_gpu` zeroes decoys *before* `aug.shift_seq` (`:703-704`), smearing zero borders across causal pixels (later fixed as T-E V9 in `v5.6`).
   - **Unmasked MSE (breaks NoisyTV & `reacher`):** `F.mse_loss(recon_pred.float(), target_img)` (`:741`) trains over all `3×64×64 = 12,288` pixels, so quarantined decoys force the decoder to paint shifted black boxes while a 13-px red target dot (`~0.3%` area) gets diluted `~300:1` by `mean()` (only `25.0/12288 = 0.002`/px). Missing `symlog` target compression and missing `GroupNorm`/`LayerNorm` in `_CompactConvDecoder` (bottlenecked to `(8, 4, 4)` = 128 scalars, `533,472 b`).
3. **KL Balancing Coupled to Dualized `lam_dyn` (`:748-752, :762, :887`):** `free_nats=1.0` & `0.5/0.1` split exist, **but** `:762` multiplies `kl_loss` by `lam_dyn` (driven by `recon_v` target `0.04`, `hi=10.0` at `:324-325`). When `recon` spikes, `lam_dyn` inflates KL up to `10×` -> **posterior collapse**. Also missing `continue` head (assumes infinite horizon inside `no_done` sequences, `:816`).
4. **Broken `perc_norm` (`:321, :820-828`) & Actor/Critic Setup:**
   - `ret_scale` (`P95–P5`, `tau=0.01`) updates only every `dual_cadence=50` steps (`:820`) -> effective EMA half-life **`~3,465` updates** (100× too sluggish; stays stuck near `1.0` with `grad_clip=100.0`). Also normalizes `adv` rather than `ret`, and `RunningScale.update()` calls `torch.quantile(...).item()` (host sync, `v53_common.py:589-590`).
   - Uses `critic_targ` instead of live `critic` in `λ`-return (`:810`), lacks DreamerV3 **zero-init** on `rew`/`critic` `fc2` (`:499-505`), and initializes `v542` `TwoHotSymLog` at `[-6, 6]` / `101` bins (comment at `:319` falsely says `[-5, 5]`; coarse `Δ=0.12` vs `255` bins).
   - `alpha_ent` dual target (`+0.2 * act_dim = +1.2`, `:326`) pushes `log_std -> 1.5` where `tanh` saturates and `softplus(-2u)` (`:586`) risks `fp16` instability.
5. **Short BPTT + Zero Burn-In + Huge Batch (`:314, :709-710, :774-775`):** `seq_len=12` (`B=256` = `3,328` frames/update!) vs DreamerV3 `T=64` (`1,024` frames/update). Every imagination start includes unburned `t=0` (`h=0, z=0`). `eval_1step_dyn_mse` / `eval_val_nll` (`:910, :935`) also evaluate from `h=0, z=0` at `horizon=1`.
6. **Broken `OrganBank` Transfer & Quantization (`:430-438, :553, :953-1037`):**
   - `save_organ_bank` saves **only `encoder_state_dict`** (no `gru`/`prior`/`posterior`/`actor`/`critic`, no `z_var_ema`/`bank_id`/`act_dim`/`acuity`).
   - `load_organ_bank` sums **unaligned raw embeddings** across frozen banks (`:553`, T-G Bug 1), attaches heavy unfactored `OrthogonalVisualResidual(w=32)` (`1.58M b` vs `FactoredOrthoResidual` `205K b`), **never evicts training-only `decoder`/`inv_dyn`**, and quantizes `gru` to **`int4`** (`tier1_names=()`, `:960`) without QAT/STE — causing heavy multi-step rollout drift.

---

## 2. Exact `OCCAM-FLOW v5.7` Blueprint (`Masked-RSSM + H=15 Imagination`)

### 2.1 Encoder: `k=1` (Single-Frame) vs `k=3`
- **Choice: `k=1` (`in_ch=3`), `AcuityEncoder(in_ch=3, z_dim=256)`** (`stride=[2,2,2,1] + 1×1 64→16`, `8×8` grid preserves 13-px red target dots at **`1,475,232 b`** vs `11.55M b` for DreamerV3 `d=32→1024`).
- **Important correction on replay RAM:** `Uint8ReplayBuffer` (`v53_common.py:764,770,878-898`) **already stores single `3×64×64` uint8 frames** (`12,288 B/frame`). Switching `k=3 → k=1` saves **0× replay RAM**, **but DOES save `3×` sampled batch VRAM / H2D PCIe / `RandomShiftAug` `grid_sample` cost**, `3×` `conv.0` MACs, and `24,960` bits (`1,475,232` vs `1,500,192 b`).
- **Velocity trade-off:** `k=1` relies on `GRU h_t` for velocity -> **MUST burn in `K_burn=4` steps** at chunk start (`t=0..3` excluded from imagination starts; `t=0..3` WM loss still masked-on or half-weighted) and keep `h_t` live across episode steps in `act()` (`reset_episode()` only on env reset).

### 2.2 Exact RSSM Bit Budgets (`FlatBitPool`, group_size=64, QuaRot `H_64`)

All numbers below are exact `packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16+16*nbias)` + `fp16` Norms + `fp32` `two_hot.bins`, `act_dim=6` (`cheetah`/`walker` worst case). `SelfMonitorOrgan` = `146,672 b` (`64→128→64→8`, `int8`; optional micro `24→64→16→4` = `25,272 b`).

| Module | Precision | **16M-Strict (`2 MB`, Train≤16M)** | **32M-Strict (`4 MB`, Train≤32M)** | Evicted on Deploy/Tx? |
|---|---|---:|---:|:---:|
| Config `(h, n_c×n_k, mlp_h, bins)` | — | `(384, 32×16=512, 256, 121)` | `(512, 32×16=512, 384, 255)`* | — |
| `AcuityEncoder(in_ch=3→256)` | `conv.0=i8`, rest `i4+H64` | `1,475,232` | `1,475,232` | Keep |
| `GRUCell(512+6 → h)` | **`i4+H64` (16M) / `i8+H64` (32M)** | `4,323,200` (`i4`) | `12,903,584` (`i8`) | Keep |
| `prior(h → 512)` | `i4+H64` | `966,688` | `1,375,264` | Keep |
| `posterior(h+256 → 512)` | `i4+H64` | `1,237,024` | `1,713,184` | Keep |
| `actor(feat → 2A)` | `fc2=i8`, rest `i4+H64` | `983,648` | `1,398,464` | Keep |
| `SelfMonitorOrgan` (L2, `64→128→64→8`) | `i8` | `146,672` | `146,672` | Keep |
| **DEPLOYED_CTRL Subtotal** | — | **`9,132,464 b` (`1.14 MB`)** | **`19,012,400 b` (`2.38 MB`)** | — |
| `rew(feat → bins)` | `fc2=i8`, rest `i4+H64` | `1,212,112` | `2,034,152` | Keep (eval/L2) |
| `critic(feat → bins)` | `fc2=i8`, rest `i4+H64` | `1,212,112` | `2,034,152` | Keep (eval/L2) |
| `cont(feat → 1)` (`mlp_h=128`) | `fc2=i8`, rest `i4+H64` | `480,320` | `547,904` | Keep |
| `two_hot.bins` | `fp32` | `3,872` | `8,160` | Keep |
| **DEPLOYED_FULL Subtotal** | — | **`12,040,880 b` (`1.51 MB`)** | **`23,636,768 b` (`2.95 MB`)** | — |
| `critic_targ(feat → bins)` | `fc2=i8`, rest `i4+H64` | `1,212,112` | `2,034,152` | **EVICT** |
| `MaskedConvDecoder(feat→(c0,4,4)→3×64×64)` | `deconv.last=i8`, rest `i4` | `2,149,088` `(32,48,32,16)` | `3,641,312` `(48,64,32,16)` | **EVICT** |
| **TRAIN_ONLY Subtotal** | — | **`3,361,200 b` (`0.42 MB`)** | **`5,675,464 b` (`0.71 MB`)** | **Evicted** |
| **TRAIN_TOTAL (all-billed)** | — | **`15,402,080 b` (`1.93 MB` ≤16M!)** | **`29,312,232 b` (`3.66 MB` ≤32M!)** | — |

*\*32M row uses `mlp_h=320` (`255` bins) to stay strictly `< 32M`. Alternative **16M-Strict w/ `i8` GRU**: `(h=256, 32×16, mlp=256, dec=(32,48,32,16), bins=121)` -> `DEPLOYED_CTRL=9.26M`, `TRAIN_TOTAL=14.78M` (`1.85 MB`).*
- **`int4` vs `int8` GRU recommendation:** Prefer **`i8+H64` on `GRUCell`** (`weight_ih`, `weight_hh`) whenever budget permits (`16M` w/ `h=256`, or `32M` w/ `h=512`), because recurrent quantization error compounds over `H=15` imagination and `500`-step episodes. Use `i4+H64` only with live QAT/STE on `GRUCell` (`h=384` in `16M` gives `+50%` state dim). All `Linear`/`Conv` hidden layers use **`i4+H64`**, output heads (`conv.0`, `deconv.last`, `rew/critic/cont/actor.fc2`) use **`i8`**.

### 2.3 Masked Pixel Decoder (Axiom-I `reacher` Dot Solver + `100% NoisyTV` Immunity + `F1=0 b`)
1. **Shift-FIRST, mask-SECOND (T-E V9 exact):** Apply `RandomShiftAug(pad=3)` identically to `obs_centered` (`[-1, 1]`) and `m64` (bilinear -> `nearest` grid_sample -> `m_aug ∈ {0, 1}`):
   - Encoder input: `x_in = obs_aug * m_aug` (`(B, T, 3, 64, 64)`).
   - Decoder target: `y_tgt = symlog(obs_aug)` in `[-log(2), +log(2)]` (or `obs_aug` in `[-1, 1]` directly; `symlog` gently compresses high-contrast edges while staying near-linear on `[-1, 1]`).
2. **Decoder architecture:** `Linear(feat_dim, c0*16) -> (c0,4,4) -> 4× [ConvT2d(k=4,s=2,p=1) + GroupNorm(4) + SiLU] -> ConvT2d(16→3, k=4,s=2,p=1)` (no final activation).
3. **Strictly Masked Pixel-Sum Loss (DreamerV3 NLL scale):**
   ```python
   err2 = (pred_img.float() - y_tgt.float()).pow(2)         # (B, T, 3, 64, 64)
   m_t  = m_aug.float().expand_as(err2)                     # 0 on decoys, 1 on active+static
   # Pixel-sum (NOT mean!) so a 13-px red dot (~39 scalars) is NEVER diluted 1/12288!
   recon_loss = (err2 * m_t).sum(dim=(-3, -2, -1)).mean()   # wait: scale by 1/(3*4096) ONLY if too big?
   # Recommended DreamerV3 Gaussian std=1 scale: (err2 * m_t).sum((-3,-2,-1)) * 0.5 -> check ratio vs KL!
   # (On [-1,1] RGB, err2 ~ 0.02 -> sum ~ 120 nats; scale alpha_rec=0.05..0.2 or use pixel-sum * 0.01 = ~1-3 nats? No:
   #  keep exact DreamerV3 NLL: 0.5 * sum(err2 * m_t) / 1.0, OR mean over valid * (valid_px / 4096) * 50.0!)
   ```
   - **`NoisyTV` immunity:** `∂L/∂pred = 0` identically on every quarantined pixel (`m_t = 0`).
   - **`reacher/hard` 13-px red target dot:** Classified `STATIC_LANDMARK` by `PatchRIPrFirewall16` (`p75_e < 0.008`, `v53_common.py:276,409-412`), so `m_t = 1.0`. Under **pixel-sum** loss (no `1/12288` dilution), the dot keeps full gradient (~`39 × Δ²` vs `KL ≈ 1..10`).
   - **`F1` (`FullFrameRandomNoise`):** Firewall returns `n_kept_total == 0` -> `stage == 0`, **`0` neurons / `0` bits allocated**; even defensively, `m_t ≡ 0` yields `recon_loss = 0.0`.
   - **Drop `inv_dyn`?** Optional! Keep lightweight `inv_dyn` (`279K b`) only during Stage 1 warm-up (evict after decoder MSE plateaus, freeing `279K b`), since masked pixel reconstruction already anchors `embed` against collapse — removing `inv_dyn` eliminates `Reacher` velocity-blindness conflict.

### 2.4 World Model + `H=15` Imagination Actor-Critic (Shapes & T4 `fp16` Guards)
- **Chunking:** **`(B=32, T=32)`** (`1,024` frames/update — **preferred on T4**: halves sequential Python `GRUCell` loop vs `(B=16, T=64)` while doubling Tensor Core batch occupancy; `K_burn=4`, `28` effective BPTT steps!). Alt: `(B=16, T=64)` if task needs `>1.2s` memory at `ar=2`.
- **Tensor Shapes (with `B=32, T=32, h=384, z=32×16=512, feat=896, A=6, bins=121`):**
  - `obs_u8: (32, 32, 3, 64, 64)` uint8 -> `x_in, m_aug: (32, 32, 3, 64, 64)` `fp16`
  - `embeds: (32, 32, 256)` `fp16` -> loop `t=0..31`: `h: (32, 384)`, `z: (32, 512)` ST-cat `(32, 32, 16)` `fp32` logits, `feat_seq: (32, 32, 896)`
  - `dec_pred: (32, 32, 3, 64, 64)` `fp16`, `rew_logits: (32, 31, 121)`, `cont_logits: (32, 31, 1)`
  - **Imagination** (`H=15`, starts from detached `t >= K_burn` -> subsample **`N=256`** or all **`N=896`** states; `N=256` cuts imag compute `3.5×` with minimal variance loss!):
    - `imag_feats: (16, N, 896)`, `imag_acts: (15, N, A)`, `imag_rew, imag_cont, imag_v: (15, N)` `fp32`, `lam_returns: (15, N)` `fp32`
- **Exact Losses (DreamerV3, NO `lam_dyn` multiplying KL!):**
  - `kl_dyn = clamp(KL(sg(post) || prior), min=1.0).mean()` (**`0.5`** weight); `kl_rep = clamp(KL(post || sg(prior)), min=1.0).mean()` (**`0.1`** weight). `unimix=0.01`.
  - `rew_loss = TwoHotSymLog(121 or 255, vmin=-20, vmax=20).soft_ce(rew_logits, r).mean()` (**`1.0`** weight; zero-init `rew.fc2`, `critic.fc2`!).
  - `cont_loss = BCEWithLogits(cont_logits, 1.0 - done).mean()` (**`1.0`** weight; `gamma_t = gamma * sigmoid(cont_logits)` in `λ`-return, `gamma = physical_invariant_gamma(ar)` = `0.99` at `ar=2`, `0.9801` at `ar=4`!).
  - **Return `perc_norm` (`fp32`, updated EVERY update, NO host sync!):** Keep `S` as a 0-d GPU buffer (`S = max(1.0, (1-tau)*S + tau*(P95-P5))`, `tau=0.01`, read directly in `adv = (lam_returns - V_live[:-1].detach()) / S`; log `.item()` only every 50 steps!).
  - **Actor loss (continuous reparam `a = tanh(u)`):** `-(disc_t * (adv + 3e-4 * ent)).mean()`, fixed DreamerV3 entropy coef `3e-4` (NOT dualized `+0.2*A`!), `log_std ∈ [-5.0, 2.0]`, **`imag_v` from LIVE `critic`**; `critic_targ` (`tau=0.02`) used ONLY as DreamerV3 slow-critic regularizer: `critic_loss = soft_ce(critic, sg(lam_returns)) + 1.0 * soft_ce(critic, sg(critic_targ_val))` (both zero-init `fc2`, `AdamW` `eps=1e-8`, `wd=1e-6`, `clip=100.0`).
- **T4 `fp16` Overflow Guards (NO `bf16` on T4!):**
  - Wrap WM + Actor + Critic in `torch.cuda.amp.GradScaler(init_scale=2**12, growth_interval=500)`.
  - Force **`fp32`** for: `GRUCell` gate matmul (optional `fp16` only with `eps=1e-4`), `softmax` / `log_softmax` / `KL` / `unimix`, `TwoHotSymLog`, `symlog`, `perc_norm`, `tanh` `log_det = 2*(log2 - u - softplus(-2u))` (guard `clamp(-20, 20)` on `u` inside `log_det`), `err2` pixel-sum (`fp32` reduction avoids `fp16` max `65,504` overflow!), and `clip_grad_norm_` after `scaler.unscale_()`.
  - Replace `torch.quantile` inside `RunningScale` with `torch.kthvalue` or sorted sub-sample (avoids shape-limit errors & unnecessary syncs).

### 2.5 Continual `OrganBank` + L2 `SelfMonitorOrgan` (`0.0` Frozen Drift)
- **Transfer (`cheetah -> walker`):**
  1. Freeze `cheetah` bank (`enc`, `gru`, `prior`, `posterior`, `rew`, `actor`, `critic`, `cont`, `z_var_ema`, `bank_id`, `act_dim`, `acuity`) — **EVICT `decoder` & `critic_targ` before saving** (`-3.36M b` at 16M / `-5.68M b` at 32M!).
  2. Never average raw unaligned embeddings (`v542:553`). On `walker`, mount `FactoredOrthoResidual(acuity=True, in_ch=3, w=16, r=32, z=256)` (**`205,040 b`**) on `embed` input + zero-init low-rank `GRU` input adapter `Linear(embed_dim, 32)→SiLU→Linear(32, z_flat)` (**`~80K b`**) + **new task `masked_decoder`** (`2.15M b`, evicted post-training!).
  3. **Multi-bank routing:** Score each frozen bank in its **own** coords via `KL(post_b || prior_b)` normalized by `bank.kl_ema`, passed to `FixedShareOrganRouter(eta=1.068, alpha=0.05)` (hard MAP selection -> `0.0` frozen drift, `0.0` interference).
  4. **Dynamics shift (`D_res`):** Freeze base `gru` + `prior`, attach zero-init `ResidualShiftDynamics(h+z+A, h, hidden=128)` (`~550K b` `i4+H64`), train on masked `KL(free_nats=1) + recon` (`0.0` base drift).
- **L2 `SelfMonitorOrgan` (`146,672 b`, `< 200K b`):**
  - Small `i8` MLP `(64 → 128 → 64 → 8)` reading **zero-GT internal telemetry** (normalized `recon_masked`, `kl_dyn`, `kl_rep`, `rew_ce`, `cont_bce`, `z_entropy`, `h_norm`, `grad_norm`, `S_scale`, `r_eff`, `shift_e_var`, `pool_util`, EMA velocity/ratios -> `64` dims) predicting: `[freeze_ready_p, shift_alarm_p, collapse_risk_p, growth_utility, q_uncertainty_scale, lr_mult, imag_horizon_frac, decoder_evict_p]`. Zero privileged state, zero host flush per step.

---

## 3. Exact Colab T4 Speed & VRAM Math (`15.6 GB` VRAM, `2 vCPU` `llvmpipe`)

### 3.1 Replay RAM & GPU VRAM Budget (`k=1` Single-Frame `uint8`, `12,321 B/step`)
| Replay Cap `N` | RGB RAM (`3×64×64 u8`) | w/ `act+rew+done+ep` | (If `k=3` were materialized) |
|---:|---:|---:|---:|
| `100,000` | `1.23 GB` (`1.14 GiB`) | `1.23 GB` | `3.69 GB` |
| `150,000` | `1.84 GB` (`1.72 GiB`) | `1.85 GB` | `5.53 GB` |
| `250,000` | `3.07 GB` (`2.86 GiB`) | `3.08 GB` | `9.22 GB` |
| `500,000` | `6.14 GB` (`5.72 GiB`) | `6.16 GB` | `18.43 GB` |

- **GPU VRAM peak (T4 = `15.6 GB` / `14.53 GiB`):**
  - `16M-Strict` (`~3.56M` params) fp32 master+grad+AdamW(`m,v`): **`57 MB`** (`32M-Strict`, `~5.54M` params: **`89 MB`**).
  - Chunk `(B=32, T=32 = 1,024)` fp16: input `25 MB`, `enc` acts `103 MB`, `dec` acts `82 MB`, `imag(H=15, N=1024)` `59 MB` (×2 w/ bwd ≈ **`0.47 GB`**; `~0.35 GB` if `N=256`).
  - CUDA context + cuDNN workspace: **`~0.6 GB`**.
  - **Total VRAM w/ `150K` replay ON-GPU (`1.85 GB`):** **`~3.0 GB` / `15.6 GB`** (or **`~1.2 GB`** if replay is in CPU RAM)! Zero OOM risk — even `250K` (`3.08 GB`) fits easily in VRAM with `>11 GB` headroom (eliminates PCIe H2D copies completely!).

### 3.2 FLOPs & Measured-Anchor Wall-Clock Estimate
- **Measured `v5.6` T4 baselines (`latent_wm_6dof_v56/results/`):**
  - `F1/F2_cartpole` (`250K ar=4`, `62.5K` ctrl, freeze@60k): `3,993 s` (`62.6 env/s`, `15.6 ctrl/s`).
  - `C1_cheetah` (`400K ar=4`, `100K` ctrl, freeze@60k): `6,916 s` (`57.8 env/s`, `14.5 ctrl/s`).
  - `D1_cheetah` (`300K ar=4`, `75K` ctrl, no freeze, `5Q`, `utd=0.75`): `6,361 s` (`47.2 env/s`, `11.8 ctrl/s`).
  - `B2_walker` (`300K ar=4`, `75K` ctrl, freeze@60k, `post_utd=2.0`): `8,177 s` (`36.7 env/s`, `9.2 ctrl/s`).
  - `E2_reacher` (`200K ar=2`, `100K` ctrl, no freeze, `utd=0.75`): `5,667 s` (`35.3 env/s`, `17.6 ctrl/s`).
  - `D2_reacher` (`175K ar=2`, `87.5K` ctrl, no freeze, `utd=0.75`): `6,316 s` (`27.7 env/s`, `13.8 ctrl/s`).
- **Per-update FLOPs (`2×MACs`, `fwd+bwd = 3×`):**
  - `v5.7-16M` (`1,024` frames/upd): `enc=21.1M`, `dec=39.3M`, `gru=0.80M` -> WM **`191.5 GFLOPs`** + Imag(`H=15, N=256`) **`24.3 GFLOPs`** (**`216 GFLOPs`/upd**; `N=1024` = **`289 GFLOPs`/upd**). On T4 (`65 TF` fp16, ~25–35% MFU w/ small `GRUCell`): **`~15–30 ms/upd`** (with `torch.jit.script`/fused loop, `(B=32, T=32)`!).
  - `v5.6` (`B=256, n_step=3, 5Q, 3dyn, k=3`): **`~66 GFLOPs`/upd** but runs **`utd=0.75..2.0` updates/ctrl** (`~53K–131K` kernel-launch-heavy updates!) -> **`~50–90 ms/ctrl`** GPU+overhead.
- **Amortized update cadence (`B×T = 1,024` frames/upd; `tr` = replay frames trained per `ctrl_step`):**

| `tr` (`ctrl`-basis) | Cadence (1 upd / X ctrl) | `300K ar=4` (`75K` ctrl) | `500K ar=4` (`125K` ctrl) | `300K ar=2` (`150K` ctrl) | `500K ar=2` (`250K` ctrl) |
|---:|:---:|---:|---:|---:|---:|
| **`64`** (T4 fast) | 1 / `16` ctrl | `4,688` upd -> **`16–22 min`** | `7,813` upd -> **`26–37 min`** | `9,375` upd -> **`31–44 min`** | `15,625` upd -> **`52–73 min`** |
| **`128`** (balanced) | 1 / `8` ctrl | `9,375` upd -> **`20–28 min`** | `15,625` upd -> **`33–47 min`** | `18,750` upd -> **`39–55 min`** | `31,250` upd -> **`65–92 min`** |
| **`256`** | 1 / `4` ctrl | `18,750` upd -> **`26–38 min`** | `31,250` upd -> **`44–64 min`** | `37,500` upd -> **`52–76 min`** | `62,500` upd -> **`87–127 min`** |
| **`512`** (DreamerV3) | 1 / `2` ctrl | `37,500` upd -> **`38–58 min`** | `62,500` upd -> **`64–97 min`** | `75,000` upd -> **`76–116 min`** | `125,000` upd -> **`127–193 min`** |

*Assumptions:* `llvmpipe` `64×64` render + MuJoCo + `B=1` `act()` + eval ≈ **`10–15 ms/ctrl`** (`cartpole`/`cheetah`/`reacher`) to **`15–20 ms/ctrl`** (`walker`), + `25 ms/upd` GPU (uncompiled Python loop may add `+10–15 ms/upd`). **Result at `tr=64–128`:** `300K ar=4` drops from **`106 min` (`D1`) / `136 min` (`B2`) -> `~20–28 min` (`~4×–5×` faster!)**; `300K ar=2` drops from **`~140–180 min` (`E2/D2` pace) -> `~39–55 min` (`~3.5×` faster!)**. Note: `tr=512` saturates T4 closer to `2×` speedup, and `llvmpipe` becomes the hard floor (`~12–15 min` for `75K` ctrl) below `tr=64`.

---

## 4. Minimal Ablation Plan (3 Crisp T4 Runs + CPU Smoke)

0. **CPU Smoke Gate (~2 min):** Assert Zero-GT AST, `F1=0 b`, `NoisyTV=100%` decoy quarantine (with `m_aug` shift-first gradient check = exact `0.0` on decoys), `FlatBitPool ≤ 16M` (`15.40M b` train / `9.13M b` ctrl), `GradScaler` finite step in `fp16` (CUDA), `0.0` frozen bank drift, `SelfMonitorOrgan < 200K b`.
1. **Run 1 — `cheetah/run` (`ar=4`, `300K`, `tr=128`, `16M-Strict`, `~24 min`):**
   - **Target:** Beat `v5.6 D1 = 478.4` (`pi_only`; `final=289.0`, `int4=375.1`, `106 min`) in **`<30 min`**, with `int4/i8` deployed drop `<10%` and `decoder` evicted cleanly. Save `cheetah_v57_bank.pt`.
   - **Kill criterion:** `<350` at `300K` or `KL` collapse (`z_ent < 0.1` nats) -> escalate to `32M-Strict` (`i8` GRU, `h=512`, `mlp=320`) before Run 2.
2. **Run 2 — `reacher/hard` (`ar=2`, `300K`, `tr=128`, `S=16` firewall + pixel-sum masked `symlog` decoder, `~45 min`):**
   - **Target:** Beat `v5.6` (`D2=634.7 peak / collapsed to 0.0`, `E2=0.6` final!) with **sustained `>500`** final eval (proving masked pixel-sum solves the 13-px red target dot!).
   - **Kill criterion:** `<150` sustained at `200K` -> double-check `m_aug` includes `STATIC_LANDMARK` dot and test `alpha_rec` / `inv_dyn` ablation.
3. **Run 3 — `walker/walk` (`ar=4`, `300K`, `tr=128`, load `cheetah_v57_bank.pt` + `FactoredOrthoResidual` + `D_res`, `~28 min`):**
   - **Target:** Beat `v5.6 B2` (`422.2` final / `402.5` int4 / `136 min`; prompt target `438.9`) with **`frozen_drift == 0.0`** and verify **100% `NoisyTV` immunity** via a quick follow-up `cartpole/swingup NoisyTV` (`250K ar=4`, `~18 min`, beat `E1=501.6`).

**Total T4 budget for all 3 core falsification runs:** **`~97 min`** (less than a *single* `v5.6 D1` or `B2` run!).