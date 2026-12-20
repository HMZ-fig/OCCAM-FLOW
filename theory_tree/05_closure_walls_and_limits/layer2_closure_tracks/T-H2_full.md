# Track T-H2: Axiom-II Closure — Self-Consistent World-Model Control (`H=15` Imagination vs `MPPI` vs `pi_only`)

> Read-only audit of `occam_v56_unified.py`, `v56_components.py`, `occam_v542_rssm.py`, `run_v56_fast.py`, `v53_common.py`, and `results/summary_*.json`. Zero files edited.

---

## 0. Root-Cause Diagnosis Found Directly in Code & Logs
1. **Zero model-to-policy gradient (`v56` L985–997):** `z_det = z_0.detach()`, `pi_loss = (alpha_ent * log_prob - self.pi_scale(q_pi)).mean()`. `dyn` and `rew` send **0% gradient** into `pi`.
2. **RedQ random-pair bug inside deterministic planning (`v56` L421–431, L598):** `_mppi_q` calls `_q_min_and_spread(..., use_targets=False)` which for `num_q > 2` (like `D1`, `5-Q`) runs `torch.randperm(5)[:2]` **every CEM iteration** (`n_iters=4`), injecting stochastic argmax bias into `latent_mppi_plan` (`v56_components.py` L798).
3. **Unnormalized winner's-curse MPPI temperature (`v56_components.py` L749, L801):** `temp=0.5` multiplies raw reward-scale returns (`q_std = 15.6–34.2`), collapsing elite softmax weights toward a single argmax trajectory.
4. **Dual wind-down into collapse (`v56` L235–245, `D1` history):** `jepa_n ≈ 0.20–0.23 < lam_dyn_tgt = 0.25` drove `lam_dyn` from `1.895` (75k) → **`0.500`** floor (250–300k), a **3.79× drop** in dynamics pressure precisely as `q_std` grew `2.65×` (`7.35 → 19.49`) and `MPPI` crashed (`438.7 @ 175k → 134.3 @ 225k → 140.2 @ 275k → 289.0 @ 300k`).
5. **Entropy target + `log_std_min` bug (`v56` L235, `v55` L92):** `h_tgt = -0.25 * act_dim` (`-1.50` on `cheetah`, vs `+0.2 * act_dim` in `v542` L326) drove `alpha_ent` from `0.02 → 0.00137` by 175k; combined with `log_std_min = -5.0` and tanh Jacobian `-log(1 - a^2)`, `ent` collapsed to **`-2.701`** (`a_std = 0.756`, near saturation).
6. **Note on `mppi_train_prob`:** `B1` used default `mppi_train_prob=0.5` + `post_freeze_utd=2.0` + `redo_every=20000` (`129` resets); `F1/F2/C1/D1/E1` all ran `mppi_train_prob=0.0`, `post_freeze_utd=1.0`, `redo_every=0`.

---

## 1. Compounding Error & Q-Hallucination Inequality

Let $z_{t+1}^* = f^*(z_t^*, a_t)$, $\hat{z}_{t+1} = \hat{f}(\hat{z}_t, a_t) = \mathrm{SimNorm}_8(g_{\theta_D}(\hat{z}_t, a_t))$. Because each 8-dim softmax block satisfies $v^\top(\mathrm{diag}(z_g)-z_g z_g^\top)v = \mathrm{Var}_{z_g}(v) \le \tfrac{1}{2}\|v\|_2^2$ (tight at $z_g=(\tfrac12,\tfrac12,0,\dots)$), the dynamics Lipschitz constant obeys
$$L_D := \sup_{z,a}\|\nabla_z \hat{f}(z,a)\|_2 \;\le\; \tfrac{1}{2}\,L_{g_{\theta_D}}.$$
Let $\varepsilon_D(\mu)=\mathbb{E}_{\mu}\|\hat{f}-f^*\|$, $\varepsilon_R(\mu)=\mathbb{E}_{\mu}|\hat{r}-r^*|$, and $\hat{Q}(\hat{z}_H,a_H)-Q^*(z_H^*,a_H)=b_Q+\xi_Q$ with Lipschitz constants $L_R, L_Q$.

**Recursive rollout error ($e_0=0$):**
$$e_{t+1} \le L_D e_t + \varepsilon_D \implies e_t \le \varepsilon_D\,\Phi_t, \qquad \Phi_t := \sum_{j=0}^{t-1} L_D^j = \begin{cases}(L_D^t-1)/(L_D-1), & L_D\neq 1,\\ t, & L_D=1.\end{cases}$$

**Return estimation error** $\delta(\mathbf{a}) := \hat{J}_H(\mathbf{a}) - J_H^*(\mathbf{a})$ for $\mathbf{a} = (a_0,\dots,a_{H-1})$:
$$|\delta(\mathbf{a})| \le \varepsilon_R \frac{1-\gamma^H}{1-\gamma} + L_R\,\varepsilon_D \sum_{t=0}^{H-1}\gamma^t\Phi_t + \gamma^H\Big(|b_Q(\mu_{\mathbf{a}})| + |\xi_Q(\mu_{\mathbf{a}})| + L_Q\,\varepsilon_D\,\Phi_H\Big).$$

**MPPI-vs-`pi_only` inversion condition.** Since `pi_seq[:, 0]` is explicitly included in `seqs` (`v56_components.py` L784), $\hat{J}_H(\hat{\mathbf{a}}_{\text{MPPI}}) \ge \hat{J}_H(\mathbf{a}_\pi)$. Let $\Delta_{\text{plan}}^* := J_H^*(\hat{\mathbf{a}}_{\text{MPPI}}) - J_H^*(\mathbf{a}_\pi)$ be the true planning gain. Then:
$$\boxed{\hat{\mathbf{a}}_{\text{MPPI}} \text{ beats } \mathbf{a}_\pi \iff \Delta_{\text{plan}}^* \;>\; \delta(\hat{\mathbf{a}}_{\text{MPPI}}) - \delta(\mathbf{a}_\pi)}$$
with worst-case suboptimality bounded (for $N_{\text{eff}} \le N^I$ correlated candidates, $\mathrm{temp}=0.5$ acting as hard $\arg\max$) by
$$J_H^*(\mathbf{a}_\pi) - J_H^*(\hat{\mathbf{a}}_{\text{MPPI}}) \;\le\; \underbrace{\Delta\varepsilon_R \frac{1-\gamma^H}{1-\gamma} + L_R\Delta\varepsilon_D \sum_{t=0}^{H-1}\gamma^t\Phi_t}_{\text{reward rollout shift}} + \gamma^H\Big[\underbrace{\Delta\varepsilon_Q(\mu_{\text{MPPI}}\|\mu_\pi)}_{\text{OOD critic bias}} + \underbrace{\sigma_Q^{\text{pair}}\sqrt{2\ln N_{\text{eff}}}}_{\text{winner's curse + randperm}(K)} + \underbrace{L_Q\,\Delta\varepsilon_D\,\Phi_H}_{\text{compounded dyn shift}}\Big],$$
where $\Delta\varepsilon_\bullet := \varepsilon_\bullet(\mu_{\text{MPPI}}) - \varepsilon_\bullet(\mu_\pi) \propto D_{\mathrm{TV}}(\mu_{\text{MPPI}}, \mu_\pi)$. (Note: `D1` `gamma=0.9801`, `H=3` gives $\gamma^3 = 0.9415$, so terminal $Q$-hallucination dominates!)

| Run (`results/summary_*.json`) | `mppi_train_p` | `utd_post` | `K`, `N×I` | `lam_dyn` | `jepa_n / dyn_n` | `rew_kl` | `ent` | `MPPI` | `pi_only` | $\Delta$ | Mechanism |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `D1` (`cheetah`, `frz=0`) | `0.0` | `1.0` | `5`, `256×4` | `0.50` | `0.227 / 0.188` | `0.702` | `-2.70` | `288.99±125.9` | **`478.38±12.8`** | **`-189.4`** | Max $D_{\mathrm{TV}}$, `randperm(5)[:2]`, $N^I$ curse, `lam_dyn` floor, `ent` collapse |
| `F1` (`cartpole s1`) | `0.0` | `1.0` | `2`, `128×2` | `0.50` | `0.208 / 0.183` | `0.437` | `-0.17` | `441.68±56.0` | **`625.62±52.2`** | **`-183.9`** | `mppi_train_p=0` (`train_ep=655.8` ran `pi_only`!) → OOD eval shift |
| `F2` (`cartpole s2`) | `0.0` | `1.0` | `2`, `128×2` | `0.50` | `0.194 / 0.139` | `0.334` | `-0.29` | `528.97±70.4` | **`811.71±7.3`** | **`-282.7`** | `train_ep=765.9` ran `pi_only`; MPPI jumped off-manifold |
| `E1` (`cartpole NTV`) | `0.0` | `1.0` | `2`, `128×2` | `0.50` | `0.209 / 0.146` | `0.579` | `-0.27` | `501.57±37.8` | **`547.30±74.8`** | **`-45.7`** | Same OOD gap + higher `rew_kl` |
| `B2` (`walker tx`) | `0.5` | `2.0` | `2`, `128×2` | `3.00` | **`0.369 / 0.390`** | **`1.025`** | `-1.62` | `422.18±35.1` | **`438.94±31.0`** | **`-16.8`** | Calibrated, but $\varepsilon_D,\varepsilon_R$ 2–3× too large (`lam_dyn` hit cap `3.0`) |
| `B1` (`cartpole s0`) | **`0.5`** | **`2.0`** | `2`, `128×2` | `0.50` | **`0.181 / 0.154`** | **`0.366`** | **`-0.01`** | **`739.29±58.2`** | `689.06±36.3` | **`+50.2`** | $D_{\mathrm{TV}}\!\to\!0$ (`train_ep=728.3`), `2-Q` det min, ReDo=`129` |
| `B1 shift_eval` | `0.5` | `2.0` | `2`, `128×2` | `0.50` | `mse: .0125→.0091` | — | — | `346.6→387.9` | — | **`+41.3`** | `shift_d_res` (`-27.1%` MSE) lifts $\Delta^*_{\text{plan}} \gg \mathcal{E}_{\text{asym}}$ |
| `C1 int4` (`dyn0.fc2=int8`) | `0.0` | `1.0` | `2`, `128×2` | `0.90` | `0.258 / 0.201` | `0.826` | `-1.89` | **`350.22`** | `338.98` | **`+11.2`** | Higher `lam_dyn`, `int4_pi` hurt (`-14.0%`), `dyn0.fc2=int8` compensates |

*(Also in `D1`: `int4_mppi = 375.09` > `fp32_mppi = 288.99` by `+86.1` because `int4` smoothing damped sharp adversarial `5-Q` peaks under `256×4` optimization — still `-99.0` below `int4_pi = 474.08`.)*

---

## 2. `H=15` Latent Imagination `λ`-Return Actor-Critic (Axiom-II Closure)

### 2.1 Differentiable Rollout Graphs: `RSSM` (`v542`) vs `SimNorm(8)` (`v56`)
Hold $\theta_D, \theta_R, \bar\theta_Q$ **frozen** (`requires_grad_(False)` during actor backward, `v542` L778–784) to block reward hacking (Farahmand/Lambert mismatch firewall):
- **`v542` RSSM (`(h_t, z_t)`, `32×16` categorical, `unimix` $\alpha_u=0.01$):**
  $$a_t = \tanh(\mu_\psi(s_t) + \sigma_\psi(s_t)\odot\epsilon_t), \quad h_{t+1} = \mathrm{GRUCell}([z_t,a_t], h_t) + D_{\text{res}}(h_t,z_t,a_t),$$
  $$p_{t+1} = (1-\alpha_u)\mathrm{softmax}(P(h_{t+1})) + \tfrac{\alpha_u}{16}, \quad z_{t+1}^{\text{ST}} = \mathrm{onehot}(\arg\max_c(\log p_{t+1,c}+g_{t,c})) + p_{t+1} - \mathrm{sg}(p_{t+1}).$$
  Gradient flows pathwise through `h_t` and unimix straight-through `z_{t+1}^{ST}` ($\partial z^{\text{ST}}/\partial \ell = \partial p/\partial \ell$).
- **`v56` `SimNorm(8)` (Markov $z_t \in \Delta_7^{32}$, NO `h_t`):**
  $$a_t = a_{\max}\tanh(\mu_\psi(z_t)+\sigma_\psi(z_t)\odot\epsilon_t), \quad z_{t+1} = \mathrm{SimNorm}_8\!\big(D_0([z_t,a_t]) + D_{\text{res}}([z_t,a_t]) + A_{\text{ctx}}(c)\big).$$
  **Strictly cleaner than RSSM:** $z_t$ is already continuous on $\Delta_7^{32}$ — **zero Gumbel, zero straight-through bias**, exact analytical Jacobian with $\|J_{\mathrm{SimNorm}}\|_2 \le \tfrac{1}{2}$ (bounded BPTT over $H=15$!).

### 2.2 `TwoHotSymLog` Expectation Gradients (No ST Needed!)
In `v53_common.py` L564–567, `TwoHotSymLog.decode(ℓ)` is **already smooth**: $\hat{r}(z,a)=\mathrm{symexp}(\mathrm{softmax}(\ell_r)^\top b_r)$, with exact Jacobian $\frac{\partial \hat{r}}{\partial \ell_r} = e^{|u|}\mathrm{Cov}_p(b_r,\cdot)$ ($u=p^\top b_r$). *Optional 0-bit fix:* use DreamerV3's $\mathrm{softmax}(\ell)^\top \mathrm{symexp}(b)$ to remove Jensen bias on bimodal rewards.

### 2.3 `λ`-Return Target, `continue`, `perc_norm`, Entropy `η=3e-4` (0 Extra Parameter Bits!)
For DMC continuing tasks, $\hat{c}_t \equiv 1$ (**0 bits**; episodic termination optionally adds `Linear(256, 1)` = `1,056` bits, `0.0066%` of 16M). Reuse `self.q_targs` (all `K` critics, **no `randperm`!**) to eliminate a separate `V`-head:
$$V_{\bar\theta}(z_t) := \mu_Q(z_t,\bar{a}_t) - \kappa\,\sigma_Q(z_t,\bar{a}_t), \quad \bar{a}_t=\mathrm{sg}(a_t),\; \kappa=0.5\text{ (or } \min_k Q_{\bar\theta_k}\text{)},$$
$$R_H^\lambda = V_{\bar\theta}(z_H), \qquad R_t^\lambda = \hat{r}(z_t,a_t) + \gamma\hat{c}_t\big[(1-\lambda)\,V_{\bar\theta}(z_{t+1}) + \lambda R_{t+1}^\lambda\big], \quad \lambda=0.95,\; H=15.$$
Normalize via existing `RunningScale` (`S = EMA(P95 - P5)`, `min_scale=1.0`, `v53_common.py` L575 — **0 extra weight bits**):
$$\mathcal{L}_\pi^{\text{imag}} = -\frac{1}{H}\sum_{t=0}^{H-1}\gamma^t\left[\frac{R_t^\lambda - \mathrm{sg}(V_{\bar\theta}(z_t))}{\max(1, S)} + \eta\,\mathcal{H}_{\text{raw}}\!\big(\mathcal{N}(\mu_\psi(z_t),\sigma_\psi(z_t))\big)\right], \quad \eta = 3\times 10^{-4}.$$
**Entropy-collapse fix (`D1` `-2.70`):** Raise `log_std_min: -5.0 → -2.30` (`std_min = 0.1`, DreamerV3 default) and regularize **pre-tanh** Gaussian entropy $\mathcal{H}_{\text{raw}}$ (or switch `h_tgt = +0.2 * act_dim` as in `v542` L326), eliminating the tanh Jacobian penalty blow-up `-log(1 - a^2)` and preventing `DualMirrorController` from crushing `alpha_ent → 5e-4`.
**Self-consistency critic term (optional, 0 bits):** Train `self.qs` on real TD target **plus** detached-imagined `λ`-return `0.25 * two_hot_q.soft_ce(q(sg(z_t, a_t)), sg(R_t^\lambda))` so `Q` stays grounded on imagined rollouts (closing Axiom-II!).

```python
# v56 drop-in imagination actor step (0 extra neural parameter bits; works in latent_mode!)
def imagination_actor_loss(agent, z0, H=15, lam=0.95, eta=3e-4, kappa=0.5):
    frozen = list(agent.dyns) + [agent.rew] + list(agent.q_targs)
    if agent.shift_d_res is not None: frozen.append(agent.shift_d_res)
    flags = [(p, p.requires_grad) for m in frozen for p in m.parameters()]
    for p, _ in flags: p.requires_grad_(False)
    try:
        z, zs, acts, rews, h_ents = z0.detach(), [], [], [], []
        for _ in range(H):
            mu, ls = agent.pi(z)                       # ls clamped [-2.30, -0.13]
            std = ls.float().exp()
            raw = mu.float() + std * torch.randn_like(mu, dtype=torch.float32)
            a = torch.tanh(raw) * agent.a_max
            h_ents.append((0.5 + 0.5 * math.log(2 * math.pi) + ls.float()).sum(-1))
            rews.append(agent.two_hot_rew.decode(agent.rew(torch.cat([z, a], -1))))
            zs.append(z); acts.append(a)
            z = agent._predict_next_z(z, a, head_idx=0)  # smooth SimNorm(8) BPTT!
        # Full-ensemble LCB value (NO randperm(5)[:2]!), terminal step bootstrapped at z_H
        a_H, _ = agent.pi.sample(z, deterministic=False)
        zs_all, acts_all = torch.stack(zs + [z]), torch.stack(acts + [a_H.detach() * agent.a_max])
        q_vals = torch.stack([agent.two_hot_q.decode(qt(torch.cat([zs_all, acts_all], -1)))
                              for qt in agent.q_targs], dim=0)     # (K, H+1, B)
        v_targ = q_vals.mean(0) - kappa * q_vals.std(0, unbiased=False)
        rew_t = torch.stack(rews)                                  # (H, B)
        R = torch.empty_like(rew_t); nxt = v_targ[-1]
        for t in range(H - 1, -1, -1):
            nxt = rew_t[t] + agent.gamma * ((1.0 - lam) * v_targ[t + 1] + lam * nxt)
            R[t] = nxt
        adv = R - v_targ[:-1].detach()
        if agent.step_count % agent.dual_cadence == 0 or not agent.pi_scale._initialized:
            agent.pi_scale.update(R)
        disc = (agent.gamma ** torch.arange(H, device=z0.device)).unsqueeze(-1)
        pi_loss = -(disc * (agent.pi_scale(adv) + eta * torch.stack(h_ents))).mean()
    finally:
        for p, f in flags: p.requires_grad_(f)
    return pi_loss, zs_all[:-1].detach(), acts_all[:-1].detach(), R.detach()
```
*(In `v56`, training with `H=15` imagination + `mppi_horizon=0` **removes** all `128×2×3 = 768` MPPI rollouts/step; one `H=15, B=256` latent MLP rollout uses ~0 RGB I/O and works natively post-freeze.)*

**Why `int4_pi` is ultra-robust (`D1`: `478.38 → 474.08`, `-0.90%`):**
1. **`H=0` error depth:** `pi` executes once on `z_0` ($\|\delta a\| \le \varepsilon_{\text{enc}} L_\pi + \varepsilon_\pi$), whereas `MPPI` compounds `dyn0` quantization error $\varepsilon_D^q$ by $\Phi_H = (L_D^H-1)/(L_D-1)$ and runs `I`-step `topk`/softmax over quantized `Q` (`q_fc2_int4=True` in `D1/C1/B2`).
2. **Smooth manifold averaging:** With `H=15` imagination trained directly through `dyn0` (with `qat_ste=True`), `pi` amortizes planning into a Lipschitz low-sensitivity map — absorbing weight perturbation without winner's-curse amplification!

---

## 3. Unified Mode Selector (Training Imagination vs Test-Time Calibrated MPPI)

All signals are **Zero-GT** observables already present in `OccamV56Agent` (zero extra neural bits):

1. **Empirical dynamics Lipschitz & effective trust horizon** (1 `no_grad` finite-diff check every 50 steps):
   $$\hat{L}_D = \max_i \frac{\|\hat{f}(z_i+\delta u_i, a_i)-\hat{f}(z_i,a_i)\|_2}{\delta},\qquad H_{\text{imag}}(t) = \operatorname{clip}\!\left(\left\lfloor\frac{\ln\!\big(1+\tau_D(\hat{L}_D-1)/\hat{\varepsilon}_D\big)}{\ln \hat{L}_D}\right\rfloor,\; 0,\; 15\right),$$
   with $\hat{\varepsilon}_D = \text{EMA}(\text{jepa\_n})$, $\hat{\varepsilon}_R = \text{EMA}(\text{rew\_kl})$, $\tau_D = 0.35$. (Take $\lfloor \tau_D/\hat{\varepsilon}_D\rfloor$ if $|\hat{L}_D-1|<10^{-2}$.)
2. **Training actor blend:** $\omega_t = \mathbf{1}[H_{\text{imag}} \ge 1 \wedge \hat{\varepsilon}_R \le 0.9]\cdot \exp(-2\hat{\varepsilon}_D - 0.5\hat{\varepsilon}_R)$,
   $$\mathcal{L}_\pi = (1 - \omega_t)\,\mathcal{L}_\pi^{\text{MF}} + \omega_t\,\mathcal{L}_\pi^{\text{imag}}(H_{\text{imag}}), \qquad \text{lam\_dyn\_lo} = 1.0 \text{ whenever } \omega_t > 0 \text{ or MPPI active.}$$
   *(Replaces `lam_dyn_lo=0.50`, stopping the `D1` 175k–300k dynamics decay!)*
3. **Test-time action mode (`pi_only` vs Calibrated `MPPI`):** Upgrade `latent_mppi_plan` to **(i)** full-`K` LCB critic $\mu_Q - \kappa\sigma_Q$ (no `randperm`), **(ii)** normalized temperature $\mathrm{temp} = \tau_0/\max(1, \sigma_{\text{elite}})$, $\tau_0 = 2.0$, **(iii)** optional `n_dyn` disagreement penalty. Invoke `MPPI` **iff ALL 4 gates hold**:
   - **G1 (Quantization):** `fp32` model, OR (`dyn0.fc2=int8` **and** `dyn_mse_n_q ≤ 0.22`). Else **`pi_only`**.
   - **G2 (World-model accuracy):** `dyn_mse_n ≤ 0.25` **and** `rew_kl ≤ 0.75` (automatically disables MPPI on `B2`: `0.390, 1.025`).
   - **G3 (Support / Shift):** `mppi_train_prob ≥ 0.25` (nominal calibrated, e.g. `B1`) **OR** active adapted shift (`shift_detector.triggers > 0` $\wedge$ `shift_d_res is not None` $\wedge$ `mse_after ≤ 0.85 * mse_before`, e.g. `B1/D1` `shift_eval`). (Automatically falls back to `pi_only` on nominal `D1/F1/F2/E1`!)
   - **G4 (Certified Value-of-Planning margin):** Accept $\hat{\mathbf{a}}_{\text{MPPI}}$ over $\mathbf{a}_\pi$ iff
     $$\hat{J}_H^{\text{LCB}}(\hat{\mathbf{a}}_{\text{MPPI}}) - \hat{J}_H^{\text{LCB}}(\mathbf{a}_\pi) \;>\; \gamma^H \hat{L}_Q\,\hat{\varepsilon}_D\,\Phi_H + \hat{\varepsilon}_R\frac{1-\gamma^H}{1-\gamma}.$$

---

## 4. Falsifiable Predictions, Ablations & Primary Citations

Baselines (verified on disk, `ar=4`, `300k` steps, `B_core <= 16M`): **`D1` `cheetah` `pi_only = 478.4` (`int4_pi = 474.1`, `MPPI = 289.0`, `shift = 410.5`)** · **`B2` `walker tx` `pi_only = 438.9` (`MPPI = 422.2`)**. Run `>=3` seeds at matched compute/bits/env-steps:

| Ablation Row (`v56` matched `300k`) | Actor Loss | `log_std_min` / `η` | `lam_dyn_lo` | Eval Mode | Predicted `D1` (`cheetah`) | Predicted `B2` (`walker tx`) | Falsification Kill Criterion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0. Current `v56` (`D1`/`B2`) | `H=0` MF | `-5.0` / dual `-0.25A` | `0.50` | `pi_only` | `478 ± 13` (ref) | `439 ± 31` (ref) | — |
| R1. Entropy + `lam_dyn` fix only | `H=0` MF | `-2.30` / `3e-4` raw | `1.00` | `pi_only` | `495–520` (`+17..42`) | `445–470` (`+6..31`) | `ent < 0` or `Δ < +10` vs R0 |
| R2. **`H=15` Imag (`0` extra bits)** | `ω·imag(15)` | `-2.30` / `3e-4` raw | `1.00` | **`pi_only`** | **`545–620` (`+67..142`)** | **`485–545` (`+46..106`)** | **`Δ(R2-R1) < +25` on ≥2/3 seeds** |
| R3. R2 + full-`K` LCB/G1–G4 `MPPI` | `ω·imag(15)` | `-2.30` / `3e-4` raw | `1.00` | **Gated `MPPI`** | `545–630` (`≥ R2`, `0` crash) | `485–545` (`G2` → `pi_only`) | `MPPI < pi_only - 15` (gate fail!) |
| R4. R3 on `shift_eval` (`0.25x, 1.4x`) | `ω·imag(15)` | `-2.30` / `3e-4` raw | `1.00` | `shift_d_res`+`MPPI` | **`+25..60` over R2 `pi_only`** | `+15..40` over R2 `pi_only` | `MPPI ≤ pi_only` post-adapt |
| R5. `D1` `MPPI` bug isolation (`K=5`) | `H=0` MF | `-5.0` / dual | `0.50` | LCB+`temp` norm | **`430–475` (recovers `+140..185` vs `289`)** | — | `< 370` (means OOD shift dominates) |

Additional falsifiable check: **`int4_pi` retention of R2** stays within **`≤ 3%` drop** on `cheetah` (`≥ 530` int4) because `H=15` imagination runs with `qat_ste=True` and amortized execution remains `H=0`.

**Primary Citations:**
- Hafner, Pasukonis, Ba, Lillicrap (2023/2025), *Mastering Diverse Domains through World Models (DreamerV3)*, `arXiv:2301.04104` (*Nature* 2025).
- Hansen, Su, Wang (2024), *TD-MPC2: Scalable, Robust World Models for Continuous Control*, ICLR 2024, `arXiv:2310.16828`.
- Janner, Fu, Zhang, Levine (2019), *When to Trust Your Model: Model-Based Policy Optimization (MBPO)*, NeurIPS 2019, `arXiv:1906.08253`.
- Farahmand, Barreto, Nikovski (2017), *Value-Aware Loss Function for Model-Based RL*, AISTATS 2017; Farahmand (2018), *Iterative Value-Aware Model Learning*, NeurIPS 2018.
- Lambert, Amos, Yadan, Calandra (2020), *Objective Mismatch in Model-Based Reinforcement Learning*.
