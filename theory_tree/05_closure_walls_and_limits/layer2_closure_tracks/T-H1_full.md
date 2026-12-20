# Track T-H1: Axiom-I Closure — Sufficient Causal State, Recurrent Memory & Action-Independent Landmarks

*(Read-only analysis grounded in `latent_wm_6dof_v56/{occam_v56_unified,v56_components,run_v56_fast}.py`, `latent_wm_6dof_v55/occam_v55_unified.py`, `latent_wm_6dof_v54/{v54_common,occam_v542_rssm}.py`, `latent_wm_6dof_v53/v53_common.py`, `research/Meta/META_THEORY.md`, `research/jepa/theory/JEPA_CAUSAL_QUOTIENT_THEORY.md`, and verified `v55`/`v56` result logs.)*

---

## 0. Grounded Code & Log Forensics (Key Extra Findings)
- **`reacher/hard` firewall did NOT drop the red dot:** `PatchRIPrFirewall16` (`v56_components.py:970-973`) keeps all `stat_land` patches whenever `n_certified_active >= 1`; `C2`/`D2`/`E2` all report `n_kept=242/256`, `b_lambda_certified=0.2111`. `RandomShiftAug.shift_seq` (`v53_common.py:484`) shifts each trajectory consistently, so the static dot produces **zero** within-episode prediction residual. In `D2`, `balanced_reward_frac > 0` without IS-bias correction also lifted `rew_kl` to `0.1078–0.1713` (vs `0.0017–0.0059` in `E2`), while `E2` collapsed all four duals to their floors (`lam_dyn=0.25, lam_rew=0.25, lam_inv=0.25, alpha_ent=0.0005`).
- **`walker/walk` `lam_dyn` ceiling pin:** `occam_v56_unified.py:237-240` sets `lam_dyn_tgt=0.25` when `mppi_horizon>0` (`0.35` otherwise), below the non-Markovian `ar=4` Bayes floor (`B2`: `jepa_n=0.3665–0.4007`, `dyn_mse_n=0.3895` at 300K), forcing `lam_dyn` irreversibly to ceiling `3.0` — violating T-E V2 (excess-over-Bayes-floor).
- **`cheetah/run` `C1` vs `D1` exact numbers & confounder:** `C1` (`frz=60K, 2-Q, S&P=1`, 400K) gave `390.74 MPPI / 394.08 pi_only / 350.22 int4 / 338.98 int4_pi`. `D1` (`frz=0, 5-Q, S&P=0`, 300K) gave `288.99 MPPI / 478.38 pi_only / 375.09 int4 / 474.08 int4_pi` (**`+84.3` fp32 `pi_only`, `+135.1` `int4_pi`**, while MPPI *hurt* `D1` by `-189.4` due to `dyn_mse_n=0.1879` compounding across `H=3 × ar=4 = 12` physics steps). **Confounder:** `C1` vs `D1` varied `(frz, num_q, plasticity_reset)` jointly. Note also `785.13 int4` (`std=5.79`) comes from `v55` `cartpole` (`summary_v55_cartpole_250k_ar4_frz60k_utd075_s0.json`); in `v56` `cartpole` `frz=60K` achieved `B1=739.29 MPPI / 689.06 pi_only / 313.00 int4`, `F2=528.97 MPPI / 811.71 pi_only / 512.62 int4`.

---

## 1. Minimal Sufficient Causal State Theorem (Axiom I + Kramer + Myhill–Nerode)

Under Axiom I (`META_THEORY.md` §2.1), $S_t = \Upsilon_{U_{t-1}}(S_{t-1})$, $Y_t = \psi(S_t)$, observable history $H_t = (Y_{1:t}, U_{0:t-1})$, and retained code $Z_t = f(H_t)$. By the Compression Corollary (`META_THEORY.md` §2.1) and Kramer directed information $I(U^{T} \to Y^{T}) := \sum_{t=1}^T I(U_{0:t-1}; Y_t \mid Y_{1:t-1})$, causal sufficiency for an action-reward horizon $H$ requires that $Z_t$ refine the **reward-conditioned Myhill–Nerode / $\epsilon$-machine equivalence**:
$$h \sim_{\mathrm{MN}}^{R} h' \iff \forall w \in \mathcal{A}^{\le H},\;\; \mathcal{L}\big(R_{t+1:t+|w|},\, Y^{\mathrm{ctrl}}_{t+1:t+|w|} \mid h, \mathrm{do}(w)\big) = \mathcal{L}\big(R_{t+1:t+|w|},\, Y^{\mathrm{ctrl}}_{t+1:t+|w|} \mid h', \mathrm{do}(w)\big).$$
Factor the latent world state into three disjoint subspaces:
$$S_t = \big(S_t^{\mathrm{endo}},\; G_t,\; S_t^{\mathrm{exo}}\big),$$
where $S_t^{\mathrm{endo}}$ is action-controllable (`I(U_t; S_{t+1}^{\mathrm{endo}} | S_t) > 0`), $G_t$ is **action-independent yet reward-relevant** ($G_{t+1}\perp U_t \mid S_t$, $I(G_t; R_{t+k} \mid S_t^{\mathrm{endo}}, \mathrm{do}(a_{0:k})) > 0$; e.g., `reacher` red dot), and $S_t^{\mathrm{exo}}$ is action- and reward-independent (`NoisyTV`).

### Theorem 1 (Strict Insufficiency of `inv_dyn` + Latent `JEPA`)
Consider the `v5.6` representation objective (excluding $q_{\mathrm{loss}}$),
$$\mathcal{L}_{\mathrm{rep}}(\phi, T) = \lambda_{\mathrm{inv}}\frac{\mathbb{E}\|g(Z_t, Z_{t+1}) - A_t\|_2^2}{A_{\max}^2/3} + \lambda_{\mathrm{dyn}}\frac{\mathbb{E}\|T(Z_t, A_t) - Z_{t+1}\|_2^2}{\mathrm{Var}(Z_{t+1})} + \mathrm{VICReg}(u_t), \quad Z_t = \phi(O_t).$$
**Then $\mathcal{L}_{\mathrm{rep}}$ is strictly insufficient for $\sim_{\mathrm{MN}}^R$ in two independent ways:**

1. **(a) Blindness to action-independent landmarks (`reacher/hard`).** Suppose $G_{t+1} = G_t$ within episodes (teleports only on reset) and $A_t \perp G_t \mid (S_t^{\mathrm{endo}}, S_{t+1}^{\mathrm{endo}})$. Take any dot-blind encoder $\phi^*(O_t) = \psi(S_t^{\mathrm{endo}})$ with $I(Z_t; G_t \mid S_t^{\mathrm{endo}}) = 0$ and deterministic $T^*(z, a) = \psi(f_{\mathrm{endo}}(\psi^{-1}(z), a))$. By the chain rule and conditional independence:
   $$I(Z_t, Z_{t+1}; A_t) = I(S_t^{\mathrm{endo}}, S_{t+1}^{\mathrm{endo}}; A_t) = I(S_t, S_{t+1}; A_t),$$
   $$\frac{\mathbb{E}\|T^*(Z_t, A_t) - Z_{t+1}\|_2^2}{\mathrm{Var}(Z_{t+1})} = 0 \quad \text{(exact global minimum, independent of } H(G_t)\text{!)}.$$
   Even if `VICReg` preserves unit variance on pre-logits $u_t$, $S_t^{\mathrm{endo}}$ fills the subspace with zero penalty. Thus `dyn_mse_n → 0.036` and `inv_n → 0.25` are *mathematically compatible* with $I(Z_t; G_t) = 0$. The resulting Bayes decision shortfall (`META_THEORY.md` §2.1 Operational Contract) is strictly positive:
   $$R_\ell(Z) - R_\ell(S) = \mathbb{E}\!\left[\min_a \mathbb{E}[\ell(\Theta, a)\mid S^{\mathrm{endo}}] - \min_a \mathbb{E}[\ell(\Theta, a)\mid S^{\mathrm{endo}}, G]\right] > 0.$$
   *Why `q_loss` alone failed to rescue `D2`/`E2`:* $G_t$'s sole gradient is $\nabla_\phi \mathcal{L}_Q \propto \mathrm{Var}(r_n \mid S_t^{\mathrm{endo}}, G_t)$. In `reacher/hard`, once `ema_nz` drops (`D2`: `0.1546@125K → 0.0219@150K → 0.0044@175K`), $\mathrm{Var}(r_n \mid \text{arm}, G_t) \to 0$, erasing the dot representation while `dyn_mse_n` stays `0.036–0.054`. *(AC-State / EX-BMDP theorems of Efroni et al. 2022 & Lamb et al. 2023 only guarantee recovering $S_t^{\mathrm{endo}}$, NOT static $G_t$!)*

2. **(b) Discontinuous contact non-Markovianity under `ar=4` (`walker`/`cheetah`).** One macro-action $a_t$ executes $m=4$ MuJoCo substeps: $S_{t+1} = \Upsilon_{a_t}^{(4)}(S_t)$. With `frame_stack=3` and $64\times 64$ quantized pixels, pre-impact angular velocities, foot compliance, and mid-step impulse times are partially unobserved, yielding **strictly positive Kramer history residual**:
   $$\Delta_{\mathrm{hist}} := I(Y_{t+1}; H_{t-3} \mid O_{t-2:t}, A_t) > 0.$$
   For *any* feedforward deterministic predictor $T(Z_t, A_t)$, $L^2$ projection gives the irreducible floor:
   $$\mathrm{jepa\_norm}(T) = \frac{\mathbb{E}\|T(Z_t, A_t) - Z_{t+1}\|_2^2}{\mathrm{Var}(Z_{t+1})} \;\ge\; \frac{\mathbb{E}[\mathrm{Var}(Z_{t+1} \mid Z_t, A_t)]}{\mathrm{Var}(Z_{t+1})} =: \beta_{\mathrm{floor}}(O_{t-2:t}) > 0.$$
   By the residual decomposition, whenever `lam_dyn_tgt < β_floor` (`0.25 < 0.37` in `walker/walk B2`), the mirror dual diverges to `hi = 3.0`, over-weighting irreducible MSE and destabilizing Q/encoder gradients. Moreover, by the **step-error lifetime bound** (`META_THEORY.md` §3), MPPI compounds $\delta_{\mathrm{step}} \ge \sqrt{\beta_{\mathrm{floor}}\mathrm{Var}(Z)}$ over $H=3$ steps ($e_H \le \delta_{\mathrm{step}}\Phi_\gamma(H)$), explaining `D1`'s MPPI regression (`288.99` vs `478.38 pi_only`). $\blacksquare$

### Exact Contrast of Representation Anchors (Bits & `NoisyTV` Immunity)
*(All bit counts exact via `count_module_tiered_bits` / `_count_rssm_tiered_bits`, `group_size=64`, `H_64` `int4` + Tier-1 `int8`.)*

| Anchor | Recovers $S^{\mathrm{endo}}$? | Recovers static $G_t$? | `NoisyTV` Leak $I(Z; S^{\mathrm{exo}})$ | Plastic Bits (`act=6`) | Deployed / Frozen Bits |
|---|---|---|---|---|---|
| Latent-only `JEPA` + `inv_dyn` (`v5.6`) | Yes | **No** (Thm 1a) | $0$ bits (via $M_{\mathrm{RIPr}}$) | `279,776` (`inv_dyn`) | `0` (evicted) |
| **`M_RIPr`-masked focal/patch-masked pixel decoder** *(recommended)* | Yes | **Yes** ($H(G_t\mid Z_t)\!\to\!0$) | **$0$ bits** (exact: targets zeroed outside $M_{\mathrm{RIPr}}$) | **`263,136`** (`CompactConvDec` `256→3×64×64`, `deconv.6=int8`) | **`0` (evicted at freeze)** |
| Contrastive InfoNCE (inter-ep negs, masked) | Yes | Partial (fragile to crop erasing 13-px dot) | $0$ bits (via $M_{\mathrm{RIPr}}$) | `~135K–260K` proj | `0` (evicted) |
| Reward-predictive / DBC bisimulation | Yes | Only after `ema_nz > 0` (**starves at 0**) | $0$ bits (via $M_{\mathrm{RIPr}}$) | `0` extra (`rew` head) | `0` |

- **Exact `NoisyTV` proof for `M_RIPr`-masked reconstruction:** Set target $\tilde{x}_t = M_{\mathrm{RIPr}} \odot x_t$ (with `PatchRIPrFirewall16` zeroing every uncertified dynamic patch before encoding *and* before loss). Because $\tilde{x}_t$ is deterministic in $(S_t^{\mathrm{endo}}, G_t)$, by DPI $I(\hat{x}_t(Z_t); S_t^{\mathrm{exo}}) \le I(\tilde{x}_t; S_t^{\mathrm{exo}}) = 0$ identically — **even under spatial variance weighting** inside $M_{\mathrm{RIPr}}$!
- **Crucial SNR fix for 13-px dot:** In a $64\times 64$ frame, 13 px is only $13/4096 = 0.317\%$ of pixels, so uniform L2 dilutes dot gradient by $\sim 315\times$. Use **Zero-GT inverse-frequency spatial saliency weighting inside $M_{\mathrm{RIPr}}$** (using buffer pixel mean $\bar{\mu}(p)$ & variance): $w(p) = M_{\mathrm{RIPr}}(p)\cdot(1 + \kappa\,\mathrm{clip}(\|\tilde{x}_t(p)-\bar{\mu}(p)\|_2^2/\tau_{\mathrm{bg}}, 0, 20))$, plus random spatial feature masking ($p_{\mathrm{mask}}=0.25$–$0.5$, à la Seo et al., CoRL 2022) so the encoder cannot take a trivial copy shortcut. *(Alternative dense `Linear(256,256)->16×16×3` patch-mean decoder costs `1,097,760` b — 4.17× heavier than `CompactConvDec` `263,136` b!)*
- **Note on `M_RIPr` caveat:** If a distractor is *static* inside $M_{\mathrm{RIPr}}$, it uses minor capacity (never `NoisyTV` dynamic entropy); if `n_cert_active == 0` (F1 noise), `M_RIPr = 0` so `CompactConvDec` is never allocated (`0` b).

---

## 2. Self-Growing State Dimension & Recurrent Memory $(h_t, z_t)$ in `FlatBitPool`

To honor `drift = 0.0` on frozen banks and stay inside `FlatBitPool(16M)`, **separate three distinct capacity deficits** (never conflate them with MLP width `dw`!):
1. **Grow `dw` (MLP approximation gap):** `jepa_n` falls when widening `dyn`, while lag-gain $\Delta_h \approx 0$ and `r_eff / z_dim` $< \rho_{\mathrm{sat}}$.
2. **Grow `h_dim` (Markov-order gap, e.g. `walker` contact impulses):** On held-out replay sequences, test **lagged-history surprise gain** (zero-GT):
   $$\Delta_h := \widehat{L}_{\mathrm{1step}}(z_t, a_t) - \widehat{L}_{\mathrm{1step}}(h_t, z_t, a_t) \quad\text{or}\quad \widehat{I}(Z_{t+1}; Z_{t-L:t-1}, A_{t-L:t-1} \mid Z_t, A_t) > \tau_h$$
   (probed via a lightweight detached residual reader), gated by `EndogenousGrowthGate` (`h_eff = 16M`, `edit_tax = ΔB / 16M`).
3. **Grow `z_dim = 8K` (representation rank gap):** Effective rank saturation $r_{\mathrm{eff}}(Z_t) / z_{\mathrm{dim}} > \rho_{\mathrm{sat}}$ (e.g., `0.45`) **or** masked-pixel reconstruction residual stalled on $M_{\mathrm{RIPr}}$ rare static patches while $\Delta_h \le \tau_h$.

### (a) Function-Preserving Growth of Recurrent State `h_dim: h → h + Δh`
- **Option 1 — Dense `GRUCell` (`v542`-style):** Partition $W_{ih} = [W_{ir}; W_{iz}; W_{in}] \in \mathbb{R}^{3h \times d_{\mathrm{in}}}$, $W_{hh} = [W_{hr}; W_{hz}; W_{hn}] \in \mathbb{R}^{3h \times h}$. For each gate $g\in\{r,z,n\}$, append $\Delta h$ small-init rows ($0.1\times$ Kaiming) to $W_{ig}$, zero bias to $b_{ig}$ (optionally $b_{iz,\mathrm{new}}=-2$), and block-pad $W_{hg}$:
  $$W_{hg}' = \begin{pmatrix} W_{hg} & \mathbf{0}_{h \times \Delta h} \\ W_{\mathrm{new}\leftarrow\mathrm{old}} & W_{\mathrm{new}\leftarrow\mathrm{new}} \end{pmatrix}.$$
  Apply `widen_linear_in(..., zero_init=True)` to every consumer of $h_t$ (`dyn`, `rew`, `Q_i`, `Q_i_targ`, `pi`, `prior`, `post`).
  - *Exact preservation & symmetry breaking:* At step 0, upper-right $\mathbf{0}$ blocks and zero consumer columns guarantee $h'_{t,1:h} \equiv h_{t,1:h}$ and **all outputs bit-identical** ($\Delta\mathrm{out} = 0$). Because $h'_{t,\mathrm{new}} \neq 0$ (from small-init $W_{ig,\mathrm{new}}$), downstream zeroed columns immediately receive **non-zero gradient** $\partial \mathcal{L}/\partial W_{\mathrm{out,new}} = (\partial \mathcal{L}/\partial \hat{y})\, h_{\mathrm{new}}'^\top \neq 0$ on step 1 (avoiding the all-zero saddle!).
- **Option 2 — Diagonal-Gated SSM (MGU/LRU-style, *strongly recommended for `FlatBitPool`*):**
  $$g_t = \sigma(W_g[z_t, a_t] + \alpha_g \odot h_t + b_g), \quad h_{t+1} = g_t \odot h_t + (1 - g_t) \odot \tanh(W_c[z_t, a_t] + b_c).$$
  No dense $h \times h$ matrix: growing `h → h + Δh` only appends $\Delta h$ rows to $(W_g, W_c)$, $\Delta h$ scalars to $\alpha_g$, and zero-init consumer columns. **Exact `2.24×–2.96×` cheaper than `GRUCell`** and preserves exact `group_size=64` / `H_64` alignment for $\Delta h \equiv 0 \pmod{64}$!
- **Post-freeze compatibility:** Re-propagating $h_{1:t}$ through the compact stored `(z, a)` ring buffer takes seconds on GPU (zero RGB needed) and leaves `frozen_source_drift() == 0.0`.

### (b) Function-Preserving Growth of Stochastic Latent `z_dim: 8K → 8(K + ΔK)` (`Δz = 64`)
Mutating `frozen_encoder.fc` would violate `drift = 0.0`. Instead, **append orthogonal new SimNorm(8) simplex blocks via a dedicated sidecar** `E_ext: x → R^{Δz}`:
$$z_t' = \big[\underbrace{z_t^{\mathrm{frozen}}}_{8K,\ \mathrm{drift}=0.0} \;\big\|\; \underbrace{\mathrm{SimNorm}_8(E_{\mathrm{ext}}(x_t))}_{\Delta z = 8\Delta K}\big] \in (\Delta^7)^{K+\Delta K}.$$
*(Pre-freeze, simply widen `encoder.fc` rows with small init while freezing existing rows if desired.)*
- Consumer layers (`Q_i`, `Q_i_targ`, `rew`, `pi`, `dyn.fc1`, `gru/ssm` input): `widen_linear_in(m, in + Δz, zero_init=True)`.
- `dyn.fc2`: `widen_linear_out(..., out + Δz, zero_init=False)` scaled by $0.1$, keeping the old $8K$ block dynamics loss separate from the new $\Delta z$ block so `z_var` of old coordinates is never diluted.
- **Preservation & `H_64` invariance:** At step 0, zeroed input columns imply **every head output is bit-identical**, `frozen_source_drift() == 0.0`, and because $\mathrm{SimNorm}_8(E_{\mathrm{ext}}(x_t)) \in \Delta^7$ is strictly non-zero, consumer columns escape zero on step 1. Requiring $\Delta z \equiv 0 \pmod{64}$ (e.g., `256 → 320`) preserves exact QuaRot `H_64 @ 0 = 0` (`block_hadamard_rotate`).

### Exact `FlatBitPool` & Replay Bit Ledger (`acuity, dw=256, act_dim=6, 2-Q, int4 + Tier-1 int8`)

| Configuration | Module / Stack Bits | Delta vs `(z=256, h=0)` | Replay Bits/Step (`u4` $z$, `i4` $h$, $a, r$) | Ratio vs Raw RGB (`98,304` b) |
|---|---|---|---|---|
| `z=128, h=0` | `3,412,336` b | `-1,630,208` b | `672` b | `146.3×` |
| `z=192, h=0` | `4,227,440` b | `-815,104` b | `896` b | `109.7×` |
| **`z=256, h=0` (`v5.6` base)** | **`5,042,544` b** | `0` b | `1,120` b (`z=896, a+r=224`) | `87.8×` |
| `z=320, h=0` (`Δz=+64`) | `5,857,648` b | `+815,104` b | `1,344` b | `73.1×` |
| `z=256, h=64` (`GRUCell`) | `5,780,000` b | `+737,456` b (`GRU=264,368` b) | `1,384` b (`h_i4=264` b) | `71.0×` |
| `z=256, h=128` (`GRUCell`) | `6,618,800` b | `+1,576,256` b (`GRU=630,080` b) | `1,648` b (`h_i4=528` b) | `59.7×` |
| `z=256, h=256` (`GRUCell`) | `8,600,528` b | `+3,557,984` b (`GRU=1,665,632` b) | `2,176` b (`h_i4=1,056` b) | `45.2×` |
| `GRUCell` vs **Diag-SSM** (`h=64 / 128 / 256`) | `264K / 630K / 1,666K` vs **`141K / 282K / 564K`** b | **Saves `123K / 348K / 1,102K` b** | Identical | Identical |

*(Note: `AcuityEncoder` = `1,500,192` b vs `AntiCollapseEncoder` = `1,613,456` b; `FactoredOrthoResidual(w=16, r=32)` = `238,464` b [`210,352` b acuity]; `CompactConvDec(256)` = `263,136` b [`330,720` b at `z=384`].)*

---

## 3. Coverage-Closure Freeze Criterion (Zero-GT, Zero Future Leakage)

### Why `60K` Freeze Worked on `cartpole` and Hit a DPI Wall on `cheetah`/`walker`
Freezing $E_t$ permanently fixes a deterministic map $Z = E_t(X)$. Under future policy occupancy $\pi'$, **DPI imposes an unrecoverable excess prediction loss** whenever $\pi'$ visits equivalence classes merged under $\pi_t$:
$$\Delta_{\mathrm{DPI}}(E_t \to \pi') := \mathbb{E}_{\pi'}\big[I(Y_{t+1}; H_t \mid E_t(X_t), A_t) - I(Y_{t+1}; H_t \mid X_t, A_t)\big] \ge 0.$$
- **`cartpole/swingup` (`ar=4`, 1-DoF, 4 active patches, `ema_nz=1.0`):** Low-dimensional $S^1\times\mathbb{R}^2$ state; by 50K (`eval=313`), random/early trajectories already span the attractor (`jepa_n: 0.275→0.181`), so $\Delta_{\mathrm{DPI}} \approx 0$ (`v55`: `785.13 int4`, `v56 B1`: `739.29 MPPI`).
- **`cheetah/run` (`ar=4`, 6-DoF, 19 active patches):** At 50K (`D1`: `eval=119.49`), the policy only crawls! Freezing at 60K locked an encoder blind to high-speed gait states (`C1`: `394.08 pi_only@400K` vs `D1`: `478.38 pi_only@300K`, `inv_n` still dropping `0.635→0.475` after 60K!).
- **`walker/walk` (`ar=4`, 6-DoF, 32 active patches):** At 50K (`B2`: `eval=185.86`, `jepa_n=0.467 > eps_jepa=0.35`), both occupancy AND Markov-closure failed, stalling `dyn_mse_n=0.3895` and `lam_dyn=3.0`.

### Zero-GT, Zero-Future-Leakage Freeze Rule (`v5.7` Conjuncts C1–C6)
Keep `v5.6` `c1..c3` + two-sided int4 compression gate (`occam_v56_unified.py:1215-1235`), replace `c4`, and add **empirical coverage-closure C5–C6** (computed strictly from past replay $\mathcal{B}_{\mathrm{old}}$ vs recent window $\mathcal{B}_{\mathrm{rec}}$ — **zero future data**):
- **C4 (Sparse-void guard):** `ema_nz >= 0.05` and `nz_rew_seen >= 64` (prevents `reacher` void-freeze), *or* `env_step >= n_max_rgb`.
- **C5 (Occupancy-closure via Hellinger k-NN tail):** On SimNorm(8) simplex, define novelty quantile $\nu_t := \mathbb{P}_{z \sim \mathcal{B}_{\mathrm{rec}}}\!\big(d_H^{(5)}(z, \mathcal{B}_{\mathrm{old}}) > Q_{0.95}(d_H^{(5)}(\mathcal{B}_{\mathrm{old}}))\big)$; require $\nu_t \le 0.08$ **and** return-regime stability $|\bar{R}_{\mathrm{rec}} - \bar{R}_{\mathrm{prev}}| / \max(\sigma_R, 1) \le 0.15$ across 2 consecutive checks (`cheetah` crawling→running keeps $\nu_t$ and $\Delta \bar{R}$ high, automatically deferring freeze!).
- **C6 (Markov-closure & reconstruction closure):** Excess dynamics loss `jepa_n <= eps_jepa` (where `lam_dyn` targets excess over empirical aleatoric floor, never pinning at `3.0`) **and** lagged-history gain $\Delta_h \le \tau_h$ **and** masked-pixel residual $\mathrm{vel}(\mathcal{L}_{\mathrm{dec}}) \le 0.08$.

### Progressive `E_res` Sprouting (Dominates Binary Freeze on Multi-Regime Control)
Rather than an irreversible binary freeze, freeze base $E_0$ (`drift=0.0`, evict `inv_dyn` + `CompactConvDec` -> reclaim `543K` b) once C1–C4 pass, **and** treat `FactoredOrthoResidual(w=16, r=32)` (`210,352` b acuity / `238,464` b std; `0.13–0.15×` of $E_0$) as a **progressive post-freeze DPI relief valve**: if `OnlineShiftDetector` observes $\nu_t > 0.12$ or sustained `dyn_mse_n` jump post-freeze (keeping a small circular RGB tail buffer, e.g. 16K frames), auto-sprout `E_res` (with training-only `CompactConvDec` re-attached) in orthogonal subspace $u = \alpha u_0 + r_\perp$, then freeze `E_res` as a child `BankEntry` once C5–C6 close. Zero base drift, zero permanent DPI wall, bounded `~210–238K` b per new gait regime!

---

## 4. Falsifiable Predictions for `v5.7` (with Controlled Ablations)

To eliminate the `C1 vs D1` confounder (`frz`, `num_q`, `S&P`), run **single-factor paired ablations** (matched seeds, `b_core <= 16M` b, `frozen_drift = 0.0`, `NoisyTV` decoy quarantine `= 100%`):

| Task | `v5.6` Baseline | `v5.7` Single-Factor Intervention | Falsifiable Target (Kill if Missed) |
|---|---|---|---|
| `reacher/hard` (`ar=2, 200K`) | `D2`: `634.7 → 121.3 → 0.0`; `E2`: `178.2 → 0.6` (`dyn_mse_n=0.036`) | Add `M_RIPr`-masked focal `CompactConvDec` (`263K` b, evicted at freeze) + exact IS-weighted balanced replay (`rew_kl < 0.02`) + C4 void guard | Sustained **`>= 600`** final eval (not transient spike) & dot linear-probe $R^2 \ge 0.85$ from $Z_t$ (`dyn_mse_n` unchanged `~0.04`); **`NoisyTV` quarantine = `1.00`** |
| `walker/walk` (`ar=4, 300K`) | `B2`: `422.2 MPPI / 438.9 pi_only`, `jepa_n=0.369–0.401`, `lam_dyn=3.0` | Add growable Diag-SSM `h_t` (`0→64→128`, `+141K–282K` b) + excess-over-floor `lam_dyn` target + C6 lag-gain gate | **`jepa_n <= 0.22`** (`lam_dyn < 2.0`, unpinned!), **`>= 580–680`** `pi_only` / `int4_pi` at `300K` (`+140`–`240` delta) |
| `cheetah/run` (`ar=4, 300K`) | `C1` (`frz=60K, 2Q`): `394.1 pi_only`; `D1` (`frz=0, 5Q`): `478.4 pi_only / 289.0 MPPI` | Fixed `5-Q`, `S&P=0`: compare `frz=60K` vs **C5+C6 auto-freeze** vs **progressive `E_res` sprouting**; gate MPPI by `H`-step roll error | Isolate `frz=60K` vs C5+C6 delta **`>= +60` `int4_pi`** (`>= 480–530` @300K); `E_res` sprout matches `frz=0` within **`<= 25`** pts while using `< 12M` b; MPPI never regresses `pi_only` by `> 20` pts |

*Kill criteria:* If `M_RIPr`-masked focal `CompactConvDec` fails to keep `reacher/hard` dot $R^2 \ge 0.5$ at `200K` or drops `NoisyTV` quarantine below `1.00`, Thm 1(a) diagnosis is incomplete (suspect `AcuityEncoder` spatial pooling or replay starvation). If `h=128` Diag-SSM fails to cut `walker/walk` `jepa_n` below `0.30`, the floor is stochastic contact jitter rather than Markov order (switch to stochastic prior-posterior KL as in `v542`).

---

## Primary Citations (Verified)
- **Kramer, G. (1998).** *Directed Information for Channels with Feedback*. Ph.D. thesis, ETH Zurich (Diss. ETH No. 12656; Hartung-Gorre Verlag).
- **Shalizi, C. R., & Crutchfield, J. P. (2001).** Computational mechanics: Pattern and prediction, structure and simplicity. *J. Stat. Phys.*, 104, 816–879. `arXiv:cond-mat/9907176`.
- **Efroni, Y., et al. (2022).** Provable RL with exogenous distractors via multistep inverse dynamics. *ICLR 2022*. `arXiv:2110.08847`.
- **Lamb, A., Islam, R., Efroni, Y., et al. (2023).** Guaranteed discovery of control-endogenous latent states with multi-step inverse models. *TMLR*. `arXiv:2207.08229`.
- **Islam, R., et al. (2023).** Agent-controller representations: Principled offline RL with rich exogenous information. *ICML 2023*. `arXiv:2211.00164`.
- **Subramanian, J., Sinha, A., Seraj, R., & Mahajan, A. (2022).** Approximate information state for approximate planning and reinforcement learning in partially observed systems. *JMLR*, 23(12):1–83.
- **Zhang, A., McAllister, R., Calandra, R., Gal, Y., & Levine, S. (2021).** Learning invariant representations for reinforcement learning without reconstruction. *ICLR 2021* (Oral). `arXiv:2006.10742`.
- **Seo, Y., Hafner, D., Liu, H., Liu, F., James, S., Lee, K., & Abbeel, P. (2022).** Masked world models for visual control. *CoRL 2022*. `arXiv:2206.14244`.
- **Hafner, D., Pašukonis, J., Ba, J., & Lillicrap, T. (2025; preprint 2023).** Mastering diverse domains through world models. *Nature*. `arXiv:2301.04104`.
- **Hansen, N., Su, H., & Wang, X. (2024).** TD-MPC2: Scalable, robust world models for continuous control. *ICLR 2024* (Spotlight). `arXiv:2310.16828`.
- **Chen, T., Goodfellow, I., & Shlens, J. (2016).** Net2Net: Accelerating learning via knowledge transfer. *ICLR 2016*. `arXiv:1511.05641`.
- **Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L., & Courville, A. (2022).** The primacy bias in deep reinforcement learning. *ICML 2022*. `arXiv:2205.07802`.
