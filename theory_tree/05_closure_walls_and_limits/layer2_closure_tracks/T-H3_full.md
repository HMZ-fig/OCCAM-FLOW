# Track T-H3: Axiom-III Closure — Unified Nat-Currency World-Model Objective, VoI Sparse-Reward Weighting & Joint Brain-vs-Replay Pareto

*(Read-only audit of `occam_v56_unified.py`, `v56_components.py`, `occam_v55_unified.py`, `occam_v55_meta.py`, `v54_common.py`, `occam_v542_rssm.py`, `v53_common.py`, and `v55`/`v56` result logs. Zero files edited.)*

---

## 0. Root-Cause Diagnosis of All Verified Failures (Code-Exact)

1. **Unit-incommensurable loss tearing:**
   - `occam_v56_unified.py:973–974` sums **5 incompatible units**: `q_loss` (nats/121 bins) + `jepa_norm` (`MSE/Var(z)`, dimensionless) + `rew_ce_loss` (nats/101 bins, diluted by `w_is`) + `inv_norm` (`MSE/(a_max^2/3)`, dimensionless) + `var_loss` (`ReLU(1-std)` logits), plus optional `BetaNLLUncertaintyHead.loss` (`v56_components.py:700–707`, missing $\tfrac12\ln 2\pi$ and **mean** instead of **sum** over `z_dim=256`: a $256\times$ unit-of-nats error).
   - `occam_v542_rssm.py:740–766` uses DreamerV3 KL-balancing/free-bits (`dyn_weight=0.5, rep_weight=0.1, free_nats=1.0`, lines `298–300`), **yet** (a) multiplies `recon + kl` by `lam_dyn` (`tgt=0.04` on MSE, line `325`), (b) sets `recon_base_scale=25.0` on `F.mse_loss` **averaged over all $12{,}288$ channels** (including zeroed decoy pixels $\mathcal{M}^c$!), implying $\sigma_x^2 = 12{,}288 / 50 = 245.76$ ($\sigma_x = 15.68$ on $[-1,1]$) — **underweighting pixel NLL by $246\times$ vs $\sigma_x=1$ (or $492\times$ vs DreamerV3 sum-MSE $\sigma_x^2=\tfrac12$)**, (c) omits the continuation BCE head, and (d) keeps `lam_rew`, `lam_inv`, and `var_loss`.
2. **Exact empirical tearing trajectories verified in logs:**
   - **Inverted dynamics gain (`cheetah D1`, 5-Q MPPI):** At step `175k`, `lam_dyn=1.01`, `jepa_n=0.2000 < lam_dyn_tgt=0.25` (`occam_v56_unified.py:237–240`), peak `eval=438.70±7.55`. Better dynamics drove `lam_dyn` down to floor `0.50` (`250k–300k`), collapsing `MPPI` to `134.33` (`225k`), `140.17` (`275k`), and `288.99±125.85` (`300k`, `jepa_n=0.2274`). Same floor trap hit `cartpole B1` (`jepa_n=0.1812 -> lam_dyn=0.50`) and `reacher E2` (`jepa_n=0.2178 -> lam_dyn=0.25`).
   - **Reward starvation (`reacher E2`, `S=16`):** `rew_kl=0.0017–0.0113` (`0.0059` final) `< rew_tgt=0.20` drove `lam_rew -> 0.25` floor (`eval=0.6±1.8` final; peak `178.2` at `150k`).
   - **Ceiling pin (`cheetah C1/D1`, `cartpole B1/E1`):** Irreducible continuous-reward quantization/entropy left `rew_kl = 0.3661 (B1), 0.5788 (E1), 0.7017 (D1), 0.8260 (C1) > 0.20`, pinning `lam_rew = 2.5` permanently.
   - **Heteroscedastic NLL explosion (`v5.5-meta`, `occam_v55_meta.py:42,223,245`):** `log_var_min=-7.0` allows $e^7 = 1096.6\times$; empirical `sigma_alea=0.1038` (`lv=-4.53`) drove $e^{-lv} = 92.8\times$ (effective MSE weight $0.25\cdot 0.5\cdot 92.8 = 11.6\times$) with un-stabilized easy-transition precision blow-up (Seitzer et al., 2022), crashing `cartpole` from **`765.6±46.7`** (`v5.5`) to **`488.5±75.5`** (`v5.5-meta`).
3. **Important bug discovered in `sample_balanced_sequences` (`v56_components.py:214–269`):**
   - For mixture $q = (1-\rho)p_{\mathrm{uni}} + \rho p_{\mathrm{pos}}$, `w_u = 1.0` ignores uniform draws landing in $\mathcal{E}_+$ (double-counting!), omits $1/(1-\rho)$ on negatives, approximates $P(\mathcal{E}_+) \approx h \cdot p_{\mathrm{pos,true}}$ (ignores temporal clustering, up to $h\times$ bias), and clamps `w_p >= 0.02` (at `p_pos=0.001, h=3, rho=0.25`, true ratio is $0.012$ vs $0.02$). After dividing by `mean(w_all) ≈ 0.755`, negatives carry **`99.34%`** of batch weight and positives **`0.66%`**, which `occam_v56_unified.py:938–939` then multiplies into **`rew_ce_loss` / `rew_kl_loss`**, starving reward gradients.

---

## 1. Unified Axiom-III Rate-Distortion World-Model Objective (Pure Nats)

Replace ALL pseudo-Lagrangians (`lam_dyn`, `lam_rew`, `lam_inv`, `jepa_tgt`, `rew_tgt`, `VICReg` hinge) with ONE prequential MDL / negative-ELBO prefix-code length in **nats per transition** (Rissanen 1984; Dawid 1984; Hafner et al. 2023/2025).

Let $\mathcal{M} \subseteq \{1,\dots,H\}\times\{1,\dots,W\}$ be the `PatchRIPrFirewall`-certified patch mask ($D_{\mathcal{M}} = 3|\mathcal{M}|$ channels; quarantined $\mathcal{M}^c$ is **omitted**, NOT zero-filled), $c_t = 1 - \mathrm{done}_t \in \{0,1\}$, and $y_t^{\mathcal{M}} = \mathrm{symlog}(x_t^{\mathcal{M}})$ (or centered $x_t^{\mathcal{M}} \in [-1,1]$). With deterministic state $h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1})$, posterior $q_t = q_\phi(z_t \mid h_t, x_t^{\mathcal{M}})$, and prior $p_t = p_\theta(z_t \mid h_t)$ (32 categoricals $\times$ 16 classes, 1% unimix):

$$\boxed{\mathcal{L}_{\mathrm{AxIII}}(\theta,\phi) = \mathbb{E}_{q_\phi}\!\sum_{t=1}^{T}\Big[\underbrace{-\ln p_\theta(x_t^{\mathcal{M}} \mid h_t, z_t)}_{\text{obs NLL (nats), }0\text{ on }\mathcal{M}^c} \;\underbrace{-\ln p_\theta(r_t \mid h_t, z_t)}_{\text{TwoHot NLL (nats)}} \;\underbrace{-\ln p_\theta(c_t \mid h_t, z_t)}_{\text{cont. BCE NLL (nats)}} \;+\; \underbrace{\mathcal{K}_{\mathrm{bal}}^{\mathrm{fb}}(q_t, p_t)}_{\text{KL+free-bits (nats)}}\Big]}$$

### Exact Term Definitions (Zero Ad-Hoc Scales)
- **Masked observation NLL (sum over $j \in \mathcal{M}$, zero `NoisyTV` bits):**
  - *Fixed-variance Gaussian* (DreamerV3-aligned; drops $\mathcal{M}^c$ from both sum and gradient):
    $$-\ln p_\theta(x_t^{\mathcal{M}}\!\mid s_t) = \sum_{j\in\mathcal{M}}\!\left[\frac{(y_{t,j}-\hat y_{t,j})^2}{2\sigma_x^2} + \tfrac12\ln(2\pi\sigma_x^2)\right] = \frac{D_{\mathcal{M}}}{2\sigma_x^2}\,\mathrm{MSE}_{\mathcal{M}} + \text{const}.$$
    For $[-1,1]$ pixels, $\sigma_x = 1$ gives coeff $\frac{1}{2}$ per pixel channel (DreamerV3 `symlog` sum-MSE uses $\sigma_x^2 = \frac12$, coeff $1$ — **NOT** `25/12288 = 0.00203`!). If a **single global** scalar $\sigma_x$ is learned (or pixel-wise Laplace $-\sum_{j\in\mathcal{M}}\!\big(\frac{|y_{t,j}-\hat y_{t,j}|}{b_x}+\ln 2b_x\big)$), floor $\sigma_x \ge \Delta_{\mathrm{quant}} = 2/255$ (8-bit RGB bin width); if heteroscedastic, use **$\beta$-NLL ($\beta=0.5$)** summed over dims (Seitzer et al. 2022): $\nabla_\mu \mathcal{L} \propto \sigma^{-1}(y-\mu)$ (std-normalized, eliminating `v5.5-meta`'s $\sigma^{-2} = 92.8\times$ blow-up).
  - *Reward TwoHot NLL (nats, weight = 1.0):* $-\sum_{k=1}^{K_r} w_k(\mathrm{symlog}(r_t))\ln p_{\theta,k}(r_t\mid s_t)$. Note `twohot_excess_kl` = $\mathrm{CE} - H(w)$ has identical parameter gradient because $H(w)$ is stop-grad constant; unit weight `1.0` is Bayes-optimal in MDL.
  - *Continue Bernoulli BCE NLL (nats, weight = 1.0):* $-c_t\ln\hat c_t - (1-c_t)\ln(1-\hat c_t)$ (missing in both `v5.42` and `v5.6`).
  - *KL-balancing with free-bits (nats, **summed over all 32 categoricals per step**):*
    $$\mathcal{K}_{\mathrm{bal}}^{\mathrm{fb}}(q_t,p_t) = \beta_{\mathrm{dyn}}\max\!\big(f_{\mathrm{free}},\, D_{\mathrm{KL}}(\mathrm{sg}[q_t]\|p_t)\big) + \beta_{\mathrm{rep}}\max\!\big(f_{\mathrm{free}},\, D_{\mathrm{KL}}(q_t\|\mathrm{sg}[p_t])\big),$$
    with $f_{\mathrm{free}}=1.0$ nat, $\beta_{\mathrm{rep}}=0.1$, and $\beta_{\mathrm{dyn}}=0.5$ (DreamerV3 v1 / `v5.42:299–300`) or $\beta_{\mathrm{dyn}}=1.0$ (DreamerV3 *Nature* 2025, matching exact ELBO unit coefficient on the prior code length).

### Why `free-bits` Is the Exact Axiom-III Floor — and Theorem on Collapse Elimination
Under Variational Information Bottleneck / Rate-Distortion (Tishby et al. 1999; Alemi et al. 2017, 2018), minimizing $D(q) + \beta R(q)$ trades distortion $D = \mathbb{E}[-\ln p(x^{\mathcal{M}},r,c\mid h,z)]$ against coding rate $R = D_{\mathrm{KL}}(q\|p) \ge I(X^{\mathcal{M}};Z\mid H)$. Adding the prefix-code floor $R_t \ge f_{\mathrm{free}} = 1.0$ nat (Kingma et al. 2016) creates an exact zero-KL-tax deadzone $\{R_t < 1.0\}$: below 1 nat/step ($\approx 2.72$ stochastic futures on top of deterministic $h_t$), $\nabla_{q,p}\mathcal{K}_{\mathrm{bal}}^{\mathrm{fb}} \equiv 0$.

**Theorem 1 (Collapse Elimination Dichotomy — Exact Necessary & Sufficient Conditions).**
1. **Case A — With certified masked-pixel NLL (Axiom-III RSSM):** Let decoder $p_\theta$ be expressive and $H(x_t^{\mathcal{M}} \mid h_t) > 0$. Any collapsed posterior $q_t \equiv p_t$ has $R_t = 0 < f_{\mathrm{free}} = 1.0$, so $\nabla_{\phi,\theta}\mathcal{K}_{\mathrm{bal}}^{\mathrm{fb}} \equiv 0$ and $\nabla\mathcal{L}_{\mathrm{AxIII}} = \nabla\mathbb{E}_{q_\phi}[-\ln p_\theta(x_t^{\mathcal{M}}, r_t, c_t \mid h_t, z_t)]$. Encoding any non-zero residual variance $\Delta H \le f_{\mathrm{free}}$ strictly reduces distortion by $\Delta D > 0$ at **zero KL cost**. Thus $q_t \equiv p_t$ **is not a stationary point**: collapse ($z_{\mathrm{std}}\to 2\times 10^{-5}$) is **formally eliminated WITHOUT `lam_dyn`, `lam_inv`, `inv_dyn`, or `VICReg`**. (If $x_t^{\mathcal{M}}$ is purely deterministic given $h_t$, $R_t \to 0$ is *legitimate* compression because $h_t$ retains full state.)
   - **Exact Residual Edge Case (tiny/low-contrast objects, e.g., `reacher/hard`):** An object of $m$ pixels ($3m$ channels) and RMS contrast $\delta$ vs background reduces Gaussian NLL by $\Delta D_{\mathrm{obj}} = \frac{3m\delta^2}{2\sigma_x^2}$ nats, while specifying its location on a $64\times 64$ grid costs $\Delta R_{\mathrm{obj}} \le \ln(64^2) = 8.32$ nats. Above the free-bits floor, retaining it requires:
     $$\frac{3m\delta^2}{2\sigma_x^2} > \beta_{\mathrm{rep}}\,\Delta R_{\mathrm{obj}}.$$
     For `reacher` ($m=13$, $3m=39$, $\delta=1.0$, $\beta_{\mathrm{rep}}=0.1$):
     - **Sum-NLL ($\sigma_x=1$):** $\Delta D_{\mathrm{obj}} = \mathbf{19.5\text{ nats}} \gg 0.1\times 8.32 = \mathbf{0.83\text{ nats}}$ ($23.5\times$ margin — `inv_dyn` **NOT** required).
     - **`v5.42` bug ($25\cdot\mathrm{MSE}_{\mathrm{mean}}$, $\sigma_x^2=245.76$):** $\Delta D_{\mathrm{obj}} = \mathbf{0.079\text{ nats}} \ll 0.83\text{ nats}$ ($10.5\times$ **below** threshold — tiny target washed out!).
     - **Low-contrast edge case ($\delta=0.15, \sigma_x=1$):** $\Delta D_{\mathrm{obj}} = 0.44 < 0.83$ nats — **strictly here** (or if unquarantined high-entropy background passes `PatchRIPr`), an optional **evictable** action-likelihood term $-\ln p_\psi(a_t \mid z_t, z_{t+1})$ (in nats, replacing `inv_norm`) or higher pixel precision ($\sigma_x = 0.5$) is warranted.
2. **Case B — Without pixel NLL (`v5.6` decoder-free SimNorm JEPA):** **`free-bits` CANNOT prevent collapse!** On $99\%$ `r=0` reward voids, $e_\phi(x)\equiv\mathbf{c}, f_\theta(z,a)\equiv\mathbf{c}$ achieves zero JEPA error and constant `rew_ce`; `free-bits` is flat ($\nabla = 0$) at $R_t=0$ (and 1 nat of pure ungrounded noise satisfies $R_t=1$). **Minimal Axiom-III fix for `v5.6`:** attach an **evictable bootstrap masked-patch decoder** (`533,472 b`, only $1.9\times$ `inv_dyn`'s `277,056 b`, **0 b post-freeze** after apoptosis!) — OR, if staying decoder-free, replace `inv_norm` with exact Gaussian action NLL $-\ln p(a_t\mid z_t, z_{t+1})$ plus a uniform-entropy floor, and keep bootstrap apoptosis at freeze.

---

## 2. Exact Unbiased Value-of-Information (VoI) Weighting for Sparse Rewards (`reacher/hard`)

### Why `D2` Blew Up and `E2` Starved
Let $\mathcal{E}_+ = \{\exists t \in [0,h): r_t > 0\}$ with true sequence probability $p_+ = P_{\mathrm{uni}}(\mathcal{E}_+)$, and draw from mixture $q(\tau) = (1-\rho)p_{\mathrm{uni}}(\tau) + \rho p_{\mathrm{pos}}(\tau)$ ($\rho=0.25$).
- **`D2` (no `w_is`):** Uncorrected Bellman targets iterate a reward-tilted kernel where $\mathbb{E}_q[r] / \mathbb{E}_{p_{\mathrm{uni}}}[r] = \frac{\rho}{p_+} \approx 12\times\text{–}50\times$ (at $p_+\!\in\![0.005,0.02]$), pushing critic predictions into bimodal saturation (`q_std` peaked at **`68.09`** at `125k`, `eval=634.67±448.88`).
- **`E2` (buggy `w_is` on both `Q` and `rew`):** Exact mixture Radon-Nikodym derivative shrinks positives back to true mass, cutting `q_std` to **`15.71`** at `75k` (**$4.3\times$ lower** than `D2` peak; `31.80` at `200k`), **but** applying `w_is` to `rew_ce_loss`/`rew_kl_loss` destroys positive-reward gradient SNR (`0.66%` effective weight!) and triggers `lam_rew -> 0.25`.

### Exact Unbiased Axiom-III Separation (Reward Likelihood vs. Value/Policy)
1. **Reward Model $p_\theta(r_t \mid h_t, z_t)$ — Two Strictly Unbiased Zero-Starvation Options:**
   - **Option A — Single-Step Case-Control Balanced Batch + Exact Prior-Odds Logit Offset (Elkan 2001; King & Zeng 2001):**
     Sample **single transitions** $(s_t,a_t,r_t)$ with $\mathbf{1}[r_t>0]$ rate $q_+ = \rho + (1-\rho)p_1$ vs true rate $p_1 = P_{\mathrm{uni}}(r_t>0)$ (oversampling odds ratio $\omega = \frac{q_+/p_1}{(1-q_+)/(1-p_1)}$). Train **unweighted** TwoHot NLL ($\mathbf{w \equiv 1}$, **$38\times\text{–}75\times$ higher gradient SNR** on `r=1`!) with offset added **only during training** to positive-reward bins $\mathcal{B}_+$:
     $$\tilde\ell_{\theta,k}(s,a) = \ell_{\theta,k}(s,a) + \mathbf{1}[k\in\mathcal{B}_+]\ln\omega.$$
     *3-line exact proof:* Under Bayes' rule, $q(r\mid s,a) \propto p(r\mid s,a)\,\omega^{\mathbf{1}[r>0]}$, so $\mathrm{softmax}_k(\ell_{\theta,k}+\mathbf{1}[k\in\mathcal{B}_+]\ln\omega) = q^*(r\mid s,a) \iff \mathrm{softmax}_k(\ell_{\theta,k}) = p^*(r\mid s,a)$. Dropping $+\ln\omega$ at planning/imagination yields an **exact unbiased** reward model with zero starvation. (Use **single-step** sampling here — sequence $\mathcal{E}_+$ breaks exact per-step $\omega$ factorization.)
   - **Option B — Covariate-Only VoI Prioritization (Strictly Unbiased, No Offset Needed):**
     Prioritize $(s_t, a_t)$ using quantities **measurable without reading $r_t$** — e.g. expected information gain $I(r_t;\theta\mid s_t,a_t)$ (BALD / ensemble reward variance) or dynamics disagreement $b_{\mathrm{dyn}}(s_t,a_t)$. Under strictly proper scoring rules (Gneiting & Raftery 2007), shifting only the **covariate marginal** $p(s,a)$ leaves $p^*(r\mid s,a)$ **100% invariant**.
2. **Critic $Q$ & Policy $\pi$ — Completely Decoupled:**
   - **Axiom-III RSSM (`v5.42`):** Train actor/critic exclusively on **imagined $\lambda$-return rollouts** seeded from **uniform** (unbiased) replay states $s_0$ using the unbiased reward head from Option A/B. **Zero** outcome-sampling bias can enter $V/Q/\pi$, and no `w_is` is needed at all.
   - **Model-free/hybrid TD (`v5.6`):** Fix `v56_components.py:266–267` with the **exact** mixture Radon-Nikodym weight applied **ONLY** to `q_loss` (NEVER `rew`):
     $$w^*(\tau) = \frac{p_{\mathrm{uni}}(\tau)}{q(\tau)} = \begin{cases}\dfrac{1}{1-\rho}, & \tau \notin \mathcal{E}_+, \\[6pt] \dfrac{1}{(1-\rho)+\rho/p_+}, & \tau \in \mathcal{E}_+,\end{cases}$$
     computing $p_+ = |\{\text{valid starts}: \exists t<h, r_{s+t}>0\}| / |\text{valid starts}|$ (exact, NOT $h\cdot p_{\mathrm{pos,true}}$) with **no `0.02` clamp**. Minimizing $\mathrm{Var}_q[w^*(\tau)g(\tau)]$ yields **Neyman-optimal** $\rho^* = \frac{p_+\sigma_+}{p_+\sigma_+ + (1-p_+)\sigma_-}$ (e.g., at $p_+=0.01, \sigma_+/\sigma_-=20$, $\rho^* \approx 0.17$, cutting TD variance without bias).

---

## 3. Joint Brain + Replay Total Bit-Budget Theorem ($B_m + B_r \le B_{\mathrm{total}}$)

Let $B_m = B(\mathcal{G})$ be model bits, $B_r = |W_{\mathrm{scr}}| = N\cdot b_{\mathrm{tr}}$ be replay bits ($N$ stored transitions at $b_{\mathrm{tr}}$ bits/transition), and total excess prediction risk obey two-part power-law scaling (MDL approximation + statistical coverage):
$$\mathcal{E}(B_m, N) = c_m B_m^{-\alpha} + c_r N^{-\beta} = c_m B_m^{-\alpha} + c_r b_{\mathrm{tr}}^{\beta} B_r^{-\beta}, \qquad \text{s.t. } B_m + B_r = B_{\mathrm{total}}.$$
**Theorem 2 (Optimal Brain-vs-Replay Split).** Setting $\partial_{B_m}\mathcal{E} = \partial_{B_r}\mathcal{E}$ yields the unique optimum:
$$\alpha c_m B_m^{*-(\alpha+1)} = \beta c_r b_{\mathrm{tr}}^{\beta} B_r^{*-(\beta+1)} \implies \boxed{\frac{B_r^*}{B_m^*} = \left(\frac{\beta c_r}{\alpha c_m}\right)^{\!\frac{1}{\beta+1}} b_{\mathrm{tr}}^{\,\frac{\beta}{\beta+1}}\, B_m^{*\,\frac{\alpha-\beta}{\beta+1}}.}$$
- **Symmetric $O(N^{-1/2})$ law ($\alpha=\beta=0.5$):** ratio is scale-invariant, $B_r^*/B_m^* \propto b_{\mathrm{tr}}^{1/3}$! Compressing $b_{\mathrm{tr}}$ by **$383.5\times$** (`raw RGB -> RSSM z+h_ckpt/64`) shrinks the optimal replay-to-brain ratio by **$383.5^{1/3} = 7.27\times$** (or **$19.6\times$** at $\alpha=\beta=1$ classical $1/N$ rate), flipping the system from **replay-swamped (`90%` replay)** to **near-parity (`46%` brain / `54%` replay)**.
- **Exact transition bit costs ($64\times 64\times 3$, `act_dim=6`):**

| Replay Encoding | Formula (bits/transition) | $b_{\mathrm{tr}}$ (`A=6`) | Bytes | vs. Raw RGB |
|---|---|---:|---:|---:|
| Raw `uint8` RGB (`Uint8ReplayBuffer`) | $64^2\!\cdot\!3\!\cdot\!8 + 32A + 32 + 32 + 1$ | **98,561 b** | 12,320.1 B | $1.0\times$ |
| `PatchRIPr` masked RGB ($f_{\mathrm{keep}}=0.50$) | $0.50\cdot 98{,}304 + 32A + 33$ | **49,377 b** | 6,172.1 B | $2.0\times$ |
| `PatchRIPr` masked RGB ($f_{\mathrm{keep}}=0.20$) | $0.20\cdot 98{,}304 + 32A + 33$ | **19,885 b** | 2,485.6 B | $5.0\times$ |
| Frozen `SimNorm(8)` `uint4` + `fp32 (a,r)` (`v5.6` code) | $32\!\cdot\!7\!\cdot\!4 + 32A + 32$ | **1,120 b** (`960` at `A=1`) | 140.0 B | **$88.0\times$** (`102.5×` at `A=1`) |
| Frozen `SimNorm(8)` `uint4` + `int8 a, fp16 r, done` | $896 + 8A + 16 + 1$ | **961 b** | 120.1 B | **$102.6\times$** |
| **Frozen RSSM `z` idx + `h` `fp16` ckpt/64 + `int8 a, fp16 r`** | $32\!\cdot\!4 + 8A + 17 + \frac{256\cdot 16}{64}$ | **257 b** (`217` at `A=1`) | **32.1 B** | **$383.5\times$** |
| RSSM + prioritized/stratified coreset tag (`+16b`) | $257 + 16$ | **273 b** | 34.1 B | **$361.0\times$** |

- **Pareto Allocation Table** *(illustrative calibration: $\alpha=0.35$ Chinchilla-like, $\beta=0.50$ MC/coverage, anchored at $B_{m,0}=8\mathrm{Mb}\leftrightarrow N_0=50\mathrm{k}$; exact `v5.42` Stage-1 brain = `10.75M–10.79M b` [`9.94M–9.98M` post-freeze w/o `inv_dyn`+`decoder`], `v5.6` measured = `6.57M–10.96M b`)*:

| $B_{\mathrm{total}}$ (bits / MB) | Encoding | $B_m^*$ (share) | $B_r^*$ (share) | $N^*$ (frames) | $B_r^*/B_m^*$ |
|---|---|---:|---:|---:|---:|
| **16M b (2 MB)** | raw RGB | 1.13M (7.1%) | 14.87M (92.9%) | **150** | $13.1\times$ |
| 16M b (2 MB) | 20% masked RGB | 1.93M (12.1%) | 14.07M (87.9%) | **707** | $7.3\times$ |
| 16M b (2 MB) | `SimNorm-u4` (1,120 b) | 4.48M (28.0%) | 11.52M (72.0%) | **10,285** | $2.6\times$ |
| 16M b (2 MB) | **RSSM `z+ckpt` (257 b)** | **6.35M (39.7%)** | **9.65M (60.3%)** | **37,554** | **$1.5\times$** |
| **32M b (4 MB)** | raw RGB | 2.43M (7.6%) | 29.57M (92.4%) | **299** | $12.2\times$ |
| 32M b (4 MB) | `SimNorm-u4` (1,120 b) | 9.45M (29.5%) | 22.55M (70.5%) | **20,134** | $2.4\times$ |
| 32M b (4 MB) | **RSSM `z+ckpt` (257 b)** | **13.27M (41.5%)** | **18.73M (58.5%)** | **72,896** | **$1.4\times$** |
| **64M b (8 MB)** | raw RGB | 5.22M (8.2%) | 58.78M (91.8%) | **596** | $11.3\times$ |
| 64M b (8 MB) | `SimNorm-u4` (1,120 b) | 19.91M (31.1%) | 44.09M (68.9%) | **39,369** | $2.2\times$ |
| 64M b (8 MB) | **RSSM `z+ckpt` (257 b)** | **27.68M (43.3%)** | **36.32M (56.7%)** | **141,320** | **$1.3\times$** |
| **256M b (32 MB)** | raw RGB | 23.99M (9.4%) | 232.01M (90.6%) | **2,353** | $9.7\times$ |
| 256M b (32 MB) | `SimNorm-u4` (1,120 b) | 88.00M (34.4%) | 168.00M (65.6%) | **150,000** | $1.9\times$ |
| 256M b (32 MB) | **RSSM `z+ckpt` (257 b)** | **120.01M (46.9%)** | **135.99M (53.1%)** | **529,125** | **$1.1\times$** |

- **Direct Comparison to Current Baselines:**
  - `DreamerV3-12M` (`12M` params: `384M b` fp32 / `192M b` bf16) + `1M` raw `64×64×3` frames (`98.30G b = 12.29 GB`): **$B_r/B_m = 256\times$ (fp32) / $512\times$ (bf16)**, total **`12.34 GB`**.
  - `DreamerV3-200M` (`6.4G b` fp32 / `3.2G b` bf16) + `1M` raw frames: **$B_r/B_m = 15.4\times$ (fp32) / $30.7\times$ (bf16)**, total **`13.09 GB`**.
  - `v5.6` measured (`C1 cheetah`): `6.57M b` brain + `112.0M b` `SimNorm-u4` (`100K` frames) = **`118.6M b` (`14.8 MB`)**, **$B_r/B_m = 17.0\times$** (plus unbilled transient plastic RGB buffer pre-freeze).
  - **Axiom-III RSSM at `256M b (32 MB)`** keeping fixed `10.8M b` brain fits **`954,085` latent frames (`~1M` transitions)** inside **`32 MB` total — `386×` smaller than `DreamerV3-12M` (`12.34 GB`)!**
  - **Binding constraint at `16M b (2 MB)`:** `v5.42`'s Stage-1 RSSM (`10.75M–10.79M b`) exceeds $B_m^* = 6.35\mathrm{M}$ (`gru=2.47M`, `critic+targ=2.07M`), leaving only `5.2M b` (`~20.2K` RSSM frames or `53` raw RGB frames). To sit on the `16M` Pareto knee, shrink `gru` hidden or stage-1 width (`192`) to $\approx 6.5\mathrm{M b}$, AND pair `90%` FIFO ring buffer with a **`10%` stratified coreset** (permanent retention of sparse `r>0` transitions; `+16 b/tr`). Note peak pre-freeze plastic RGB window requires an explicit separate transient cap or streaming-online / masked-RGB coreset.

---

## 4. Falsifiable Predictions & Primary Citations

| # | Prediction (All Zero-GT, Matched Bits/Steps) | Falsification Threshold |
|---|---|---|
| **P1** | Replacing `v5.6` duals (`lam_dyn, lam_rew, lam_inv`) with **pure-nat Axiom-III RSSM** ($\sigma_x=1$ masked sum-NLL + TwoHot `rew` + BCE `cont` + $\beta_{\mathrm{dyn}}\in\{0.5,1.0\},\beta_{\mathrm{rep}}=0.1,f_{\mathrm{free}}=1.0$, **no `inv_dyn`, no `VICReg`**) eliminates `lam_dyn=0.5` collapse on `cheetah/run` (`ar=4, 300k`) and keeps `z_std > 0.05` on `cartpole` + `cheetah` + `NoisyTV`. | `cheetah` `< 438.7` (D1 pre-collapse peak) or `z_std < 0.01` over 3 seeds. |
| **P2** | Fixing `v5.42`'s `25·MSE_mean` bug to **masked sum-NLL** ($\sigma_x=1$, zero loss on $\mathcal{M}^c$) raises `reacher/hard` target-encoding gain from `0.079 -> 19.5 nats` and eliminates `NoisyTV` gradient leakage (100% invariant to arbitrary pixel variance inside $\mathcal{M}^c$). | `reacher/hard` fails to improve over `v5.42` (`25·MSE_mean`) or `NoisyTV` alters `recon` loss by $>10^{-6}$ nats. |
| **P3** | On `v5.6`, replacing `0.5·dyn_nll` (`v5.5-meta` `lv_min=-7.0`) with fixed-scale sum-NLL (or $\beta$-NLL $\beta=0.5$, $\sigma_{\min}\ge\frac{1}{15\sqrt{12}}$) recovers `cartpole` from **`488.5 -> >= 750`** (matching `v5.5`'s `765.6`). | Final `cartpole` `< 700` across 3 seeds. |
| **P4** | On `reacher/hard` (`ar=2, 200k`), **decoupled single-step balanced `rew` + exact $+\ln\omega$ offset** (Option A) + **unbiased imagined $\lambda$-returns** (or fixed $w^*(\tau)$ on `q_loss` only, no `0.02` clamp) achieves `q_std < 25` (no `D2` `68.1` blow-up) **and** nonzero `r=1` recall `> 0.70` (no `E2` starvation). | `q_std > 40` **or** `r=1` Brier/recall worse than uniform `E2`. |
| **P5** | At strict joint cap $B_m + B_r = 32\mathrm{M b}$ (`4 MB`) post-freeze, **`RSSM z+h_ckpt/64` (`257 b`, ~73K frames)** beats **`SimNorm-u4` (`1,120 b`, ~20K frames)** and **`raw RGB` (~299 frames)** on `cheetah/run` and `reacher/hard` final return and catastrophic-forgetting retention. | `RSSM z+h_ckpt/64` underperforms `SimNorm-u4` at matched `B_total=32M b`. |

**Primary Citations:**
- **Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T.** (2023/2025). *Mastering Diverse Domains through World Models* (DreamerV3), arXiv:2301.04104 (v1: $\beta_{\mathrm{dyn}}=0.5, \beta_{\mathrm{rep}}=0.1, f_{\mathrm{free}}=1.0$ nat); *Nature* (2025), *"Mastering diverse control tasks through world models"* (`12M/200M` params, `1M` replay, $\beta_{\mathrm{dyn}}=1.0$).
- **Rissanen, J.** (1984). *Universal Coding, Information, Prediction, and Estimation.* IEEE Trans. Inf. Theory (prequential MDL).
- **Tishby, N., Pereira, F. C., & Bialek, W.** (1999). *The Information Bottleneck Method.* Allerton Conference.
- **Alemi, A. A., Fischer, I., Dillon, J. V., & Murphy, K.** (2017). *Deep Variational Information Bottleneck.* ICLR 2017.
- **Kingma, D. P., Salimans, T., Jozefowicz, R., Chen, X., Sutskever, I., & Welling, M.** (2016). *Improved Variational Inference with Inverse Autoregressive Flow.* NeurIPS 2016 (free bits).
- **Rezende, D. J., & Viola, F.** (2018). *Taming VAEs.* arXiv:1810.00597 (GECO constrained optimization).
- **Seitzer, M., Tavakoli, A., Antić, D., & Martius, G.** (2022). *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks.* ICLR 2022 ($\beta$-NLL, $\beta=0.5$).
- **Hansen, N., Su, H., & Wang, X.** (2024). *TD-MPC2: Scalable, Robust World Models for Continuous Control.* ICLR 2024 (SimNorm, symlog two-hot, latent consistency).
- **Elkan, C.** (2001). *The Foundations of Cost-Sensitive Learning.* IJCAI 2001 & **King, G., & Zeng, L.** (2001). *Logistic Regression in Rare Events Data.* Political Analysis (exact $+\ln\omega$ prior-odds offset).
- **Gneiting, T., & Raftery, A. E.** (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA.