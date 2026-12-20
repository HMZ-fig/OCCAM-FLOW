# Track T-H6 Verdict: Can Layer-2 Non-Stationary Representation-Control Be Closed by Calculus?

**Short Answer: No — only *half* of Layer 2 is calculus.** Holding a certified representation $E^{(m)}$ fixed on a smooth region, local parameter adaptation, ELBO, BPTT/Grönwall rollout bounds, Fisher curvature, and orthogonal gating are smooth calculus / two-timescale stochastic approximation (closing to a *local* fixed point up to explicit approximation floors). **Structural closure of Layer 2 as a whole is provably NOT calculus**: coupled non-convex representation-control games admit relaxation-oscillation cycles and strictly suboptimal DPI attractors; topology choice (`Net2Wider`/`E_res`/`freeze`), sparse reward coverage, contact bifurcations, and self-auditing hit NP-hardness, NFL, zero-gradient, discontinuity, and Lawvere barriers.

*(Files audited read-only, zero edits: `GRAND_CLOSURE_THEOREM.md`, `JEPA_CAUSAL_QUOTIENT_THEORY.md`, `v56_components.py`, `summary_{C1,D1,E2}_*.json`, `stdout_{C2,D2,E2}_*.log`, `p2-official-dmc-closed-loop/REPORT.md`, `occam_flow/v5_11/CLAIMS.md`. Note: no `v5.7` artifact exists on disk yet; latest verified runs are `v5.6` and `v5_11`.)*

---

## 1. Exact Bilevel Game Between Representation $E_\phi$ and Policy $\pi_\theta$

### 1.1 Coupled Formulation & Two-Timescale SA
Consider a uniformly ergodic MDP with transition $P$, reward $r \in [0, R_{\max}]$, encoder $E_\phi:\mathcal{X}\to\mathcal{Z}$ ($\phi\in\Phi\subset\mathbb{R}^{d_E}$), and latent-conditioned policy $\pi_\theta(\cdot\mid E_\phi(s))$ ($\theta\in\Theta\subset\mathbb{R}^{d_\pi}$) inducing occupancy measure $\mu_\theta$:
$$\min_{\phi\in\Phi}\;\mathcal{L}_{\rm rep}(\phi;\mu_\theta) \qquad\text{coupled with}\qquad \max_{\theta\in\Theta}\;J(\theta;\phi):=\mathbb{E}_{(s,a)\sim\mu_\theta}[r(s,a)].$$
Two-timescale stochastic approximation (writing $\phi$ fast, $\theta$ slow; reverse for $\pi$-fast/$E$-slow):
$$\phi_{n+1}=\phi_n+a_n\big[h(\phi_n,\theta_n)+M_{n+1}^1\big],\qquad \theta_{n+1}=\theta_n+b_n\big[g(\phi_n,\theta_n)+M_{n+1}^2\big],$$
with $h(\phi,\theta)=-\nabla_\phi\mathcal{L}_{\rm rep}(\phi;\mu_\theta)$ and $g(\phi,\theta)=\nabla_\theta J(\theta;\phi)$ (or actor-critic surrogate).

### 1.2 Theorem 1 (When Calculus *Does* Converge — Borkar 1997 / Konda–Tsitsiklis 2003 / Jin et al. 2020)
Assume:
- **(B1)** $h,g$ are globally Lipschitz in $(\phi,\theta)$;
- **(B2)** $a_n,b_n>0$, $\sum_n a_n=\sum_n b_n=\infty$, $\sum_n(a_n^2+b_n^2)<\infty$, and $b_n/a_n\to 0$;
- **(B3)** $\mathbb{E}[M_{n+1}^i\mid\mathcal{F}_n]=0$, $\mathbb{E}[\|M_{n+1}^i\|^2\mid\mathcal{F}_n]\le K(1+\|\phi_n\|^2+\|\theta_n\|^2)$ (Markovian noise via Poisson equation, Konda & Tsitsiklis 2003);
- **(B4)** Almost-sure boundedness: $\sup_n(\|\phi_n\|+\|\theta_n\|)<\infty$ a.s.;
- **(B5)** For every frozen $\theta$, the fast ODE $\dot\phi=h(\phi,\theta)$ has a **unique** globally asymptotically stable (GAS) equilibrium $\phi^*(\theta)$ with $\phi^*(\cdot)$ Lipschitz;
- **(B6)** The reduced slow ODE $\dot\theta=g(\phi^*(\theta),\theta)$ has a GAS equilibrium $\theta^*$ (or, in smooth non-convex gradient flows, convergence is only to an internally chain transitive set of the slow ODE).

**Conclusion:** $(\phi_n,\theta_n)\to(\phi^*(\theta^*),\theta^*)$ a.s. (Borkar 1997; Borkar 2008). Locally at a stationary point $(h,g)=(0,0)$ with Jacobian $J_{\rm tot}=\begin{pmatrix}A&B\\C&D\end{pmatrix}=\begin{pmatrix}\nabla_\phi h&\nabla_\theta h\\\nabla_\phi g&\nabla_\theta g\end{pmatrix}$, strict linear stability for $\phi$-fast/$a_n\gg b_n$ requires $A$ and the Schur complement $D-CA^{-1}B$ Hurwitz (and for $\theta$-fast/$b_n\gg a_n$, $D$ and $A-BD^{-1}C$ Hurwitz; Jin et al. 2020 links strict linear stability in the $\infty$-timescale limit to *local minimax* / sequential Stackelberg optimality, up to degenerate points).

**Hidden Stackelberg Gap:** For $\nabla^2_{\phi\phi}\mathcal{L}_{\rm rep}(\phi^*(\theta);\mu_\theta)\succ 0$, differentiating $\nabla_\phi\mathcal{L}_{\rm rep}(\phi^*(\theta);\mu_\theta)=0$ gives the true Stackelberg hypergradient of $F(\theta):=J(\theta;\phi^*(\theta))$:
$$\nabla_\theta F(\theta)=\underbrace{\nabla_\theta J(\theta;\phi^*)}_{g(\phi^*,\theta)}-\underbrace{\nabla^2_{\theta\phi}\mathcal{L}_{\rm rep}\,\big(\nabla^2_{\phi\phi}\mathcal{L}_{\rm rep}\big)^{-1}\nabla_\phi J(\theta;\phi^*)}_{\text{missing implicit-function term }\Delta_{\rm St}}.$$
Detached two-timescale updates drop $\Delta_{\rm St}$, so they solve a simultaneous fixed point $(h=0,g=0)$ rather than the sequential Stackelberg leader problem unless $\nabla_\phi J=0$ (representation sufficient) or $\nabla^2_{\theta\phi}\mathcal{L}_{\rm rep}=0$ ($E$ decoupled from $\mu_\theta$).

### 1.3 Counterexample A — Smooth Bilevel Relaxation-Oscillation Limit Cycle (Failure of B5)
Let $\phi,\theta\in\mathbb{R}$ with smooth polynomial potentials:
$$\mathcal{L}_{\rm rep}(\phi;\theta)=\tfrac{1}{4}\phi^4-\tfrac{1}{2}\phi^2-\theta\phi,\qquad J(\theta;\phi)=-\theta\phi,$$
giving fast ODE $\dot\phi=-\phi^3+\phi+\theta$ and slow ODE $\dot\theta=-\phi$ (a polarity-coupled encoder/policy analogous to `R3_ActionGaugeFlip`).
- **Unique joint stationary point** $(\phi,\theta)=(0,0)$ has Jacobian $\begin{pmatrix}1&1\\-1&0\end{pmatrix}$ with eigenvalues $\frac{1\pm i\sqrt{3}}{2}$ (**unstable focus**, $\operatorname{Re}>0$).
- **Two stable fast branches** exist for $|\theta|<\theta_c:=\frac{2}{3\sqrt{3}}$ (since $f(\phi)=\phi^3-\phi$ hits $f'(\phi)=3\phi^2-1=0$ at $\phi=\pm 1/\sqrt{3}$), violating **(B5)**.
- **Exact hysteresis cycle:** Starting on the upper branch $\phi^*_+(\theta)>1/\sqrt{3}$, $\dot\theta=-\phi<0$ drives $\theta$ down to $-\theta_c$, where $\phi^3-\phi+\frac{2}{3\sqrt{3}}=(\phi-\frac{1}{\sqrt{3}})^2(\phi+\frac{2}{\sqrt{3}})=0$ forces an instantaneous snap to $\phi=-2/\sqrt{3}$. Then $\dot\theta=-\phi>0$ drives $\theta$ up to $+\theta_c$, snapping back to $+2/\sqrt{3}$. For $|\theta|>\theta_c$, $\theta\phi^*(\theta)>0$ forces $\frac{d}{dt}(\frac{1}{2}\theta^2)<0$, trapping all trajectories inside $[-\frac{2}{\sqrt{3}},\frac{2}{\sqrt{3}}]\times[-\theta_c,\theta_c]$.
- **Exact slow period** (substituting $d\theta=(3\phi^2-1)d\phi$):
  $$T_{\rm cycle}=2\int_{1/\sqrt{3}}^{2/\sqrt{3}}\frac{3\phi^2-1}{\phi}\,d\phi=2\left[\tfrac{3}{2}\phi^2-\ln\phi\right]_{1/\sqrt{3}}^{2/\sqrt{3}}=3-2\ln 2\approx 1.6137>0.$$
Increasing timescale separation $a_n/b_n\to\infty$ does **not** eliminate oscillation — it sharpens the Van der Pol relaxation cycle. *(Purely bilinear $\mathcal{L}_{\rm rep}=J=-c\phi\theta$ likewise yields Hamiltonian circles $\phi^2+\theta^2=\text{const}$, eigenvalues $\pm ic$.)*

### 1.4 Counterexample B — Strictly Suboptimal DPI Attractor (`cheetah` `C1` vs `D1` & `reacher` Dot Erasure)
Let $s=(s_1,s_2)$ with independent $s_1\sim\mathcal{N}(0,\sigma_1^2)$, $s_2\sim\mathcal{N}(0,\sigma_2^2)$ ($\sigma_1\gg\sigma_2>0$: large background/coarse motion $s_1$ vs. tiny target dot $s_2$). Use a capacity-1 unit-norm encoder $z=\phi_1 s_1+\phi_2 s_2$ ($\phi_1=\sqrt{1-\phi_2^2}$), linear policy $a=\theta z$, representation loss $\mathcal{L}_{\rm rep}(\phi)=\lambda_{\rm rep}(\sigma_1^2-\operatorname{Var}(z))=\lambda_{\rm rep}(\sigma_1^2-\sigma_2^2)\phi_2^2$ (same local quadratic form at $0$ as PCA/JEPA reconstruction excess, up to $(\sigma_1^2-\sigma_2^2)/\sigma_1^2$), and task reward $r(s,a)=-\frac{R}{\sigma_2^2}(s_2-a)^2$ ($R>0$).
$$J(\theta,\phi_2)=-R\Big[(1-\theta\phi_2)^2+\frac{\sigma_1^2}{\sigma_2^2}\theta^2(1-\phi_2^2)\Big].$$
- At the representation-optimal point $(\phi_2,\theta)=(0,0)$, $\nabla(J-\mathcal{L}_{\rm rep})=(0,0)$ and the Hessian is
  $$H(0,0)=\begin{pmatrix}-2\lambda_{\rm rep}(\sigma_1^2-\sigma_2^2) & 2R\\ 2R & -2R\sigma_1^2/\sigma_2^2\end{pmatrix}.$$
- Always $\operatorname{tr}(H)<0$, and $\det(H)=4R\big[\lambda_{\rm rep}\frac{\sigma_1^2(\sigma_1^2-\sigma_2^2)}{\sigma_2^2}-R\big]>0$ iff
  $$\lambda_{\rm rep}\;>\;\lambda_{\rm rep}^{\rm crit}:=\frac{R\,\sigma_2^2}{\sigma_1^2(\sigma_1^2-\sigma_2^2)}.$$
  *(Independently confirmed by substituting fast $\theta^*(\phi_2)=\frac{\sigma_2^2}{\sigma_1^2}\phi_2+O(\phi_2^3)$ into $J-\mathcal{L}_{\rm rep}=-R+\big[\frac{R\sigma_2^2}{\sigma_1^2}-\lambda_{\rm rep}(\sigma_1^2-\sigma_2^2)\big]\phi_2^2+O(\phi_2^4)$.)*
- **Consequence:** Whenever $\lambda_{\rm rep}>\lambda_{\rm rep}^{\rm crit}$, $(0,0)$ is a **strictly locally asymptotically stable attractor** (both eigenvalues $<0$) with $J_{\rm DPI}=-R$, versus global optimum $(\phi_2,\theta)=(1,1)$ with $J^*=0$ (gap $=R$). As target variance $\sigma_2^2\to 0$, $\lambda_{\rm rep}^{\rm crit}\to 0$: even a huge reward $R$ cannot pull local gradients out of the DPI basin. Freezing $E$ corresponds to $\lambda_{\rm rep}=\infty$, where $I(s_2;z)=I(s_2;s_1)=0$ locks every policy at $J\le -R$ by DPI.
- **Empirical match (with honest confound note):**
  - `reacher/hard` (`r=0.015`, tiny 1–2 px target; `early_reward_nz_frac=0.0435`): `E2_reacher_isw_ar2_200k_s16_s0` spikes `178.2` (`150k`) / `171.4` (`175k`) then collapses to `0.6` (`ema_nz=0.0`, `rew_kl=0.0059`); `C2_reacher_v56_300k` drops `204.67` (`25k`) $\to$ `0.0` (`75k`, freeze at `80,034`) $\to$ `125.33` (`125k`) $\to$ `1.33` (`175k`, `ema_nz=0.0`); `p2` sees bimodal `3/6` hit vs `3/6` zero.
  - `cheetah/run`: frozen `C1_cheetah_v56_400k_ar4_s0` (`freeze_enc_at=60k`, `frozen_drift=0.0`, `alpha_eres=1.0`, `num_q=2`, `inv_n=0.0`, `latent_mode=true`, `jepa_n=0.2581`) plateaus at `pi_only=394.08 ± 14.70` (`eval_mean=390.74`), whereas plastic `D1_cheetah_plastic_ar4_300k_5q_s0` (`freeze_enc_at=0`, `num_q=5`, `inv_n=0.4752`, `latent_mode=false`, `jepa_n=0.2274`) reaches `pi_only=478.38 ± 12.81` (`eval_mean=288.99 ± 125.85`). This is *consistent with* a frozen-encoder DPI ceiling, though **confounded** by `num_q` (`2` vs `5`), `inv_n` (`0` vs `0.475`), `env_steps` (`400k` vs `300k`), and `latent_mode` — not a single-variable proof.

---

## 2. Continuous-to-Discrete Bridge: Smooth Calculus vs. Non-Calculus Walls

| Layer-2 Mechanism | Category | Exact Mathematical Basis / Barrier |
| :--- | :---: | :--- |
| Masked-RSSM ELBO | **Smooth calculus** | KL variational bound; reparameterized Fréchet gradients. |
| BPTT / $H$-step rollout | **Smooth calculus** | Discrete Grönwall: $\|\hat z_h-z_h\|\le \varepsilon_{\rm dyn}\Phi_{L_f}(h)$, $\Phi_L(h)=\frac{L^h-1}{L-1}$ ($L\ne 1$), $h$ ($L=1$) (`JEPA_CAUSAL_QUOTIENT_THEORY.md` §1); **requires true global $L_f$**, not 3 power iterations (`v5_11/CLAIMS.md` #3). |
| Fisher bit selection / EWC | **Smooth calculus** | Local Taylor $\Delta\mathcal{L}=\frac{1}{2}\Delta\theta^\top F\Delta\theta+O(\|\Delta\theta\|^3)$ around $\nabla\mathcal{L}=0$. |
| `orthogonal_block_gate` (`v56_components.py`) | **Smooth (interior)** | Per-`simnorm_dim=8` Gram–Schmidt $r_\perp=r_c-\frac{\langle r_c,u_{0,c}\rangle}{\|u_{0,c}\|^2+\varepsilon}u_{0,c}$ gives exact $\langle r_\perp,u_{0,c}\rangle=0$; $\alpha\in(0,1)$ smooth, clamped $\{0,1\}$ piecewise KKT. |
| `Net2Wider` *embedding* | **Smooth fiber** | Given a fixed split of unit $j$ into $k$ copies ($W_2'=W_2/k$), $f_{G'}\equiv f_G$ identically. Only the *embedding* is calculus; deciding *when/where/how wide* is discrete. |
| Topology / DAG search & proposal (`C46`, `C47`, `W1`, `W2`) | **Non-calculus wall** | Capped DAG closure $\max_{S\in\mathcal{I}(G),\,c(S)\le B}\Phi(S)$ is **Strongly NP-Hard** ($k$-Clique, `C46` CE-2). Unstructured proposal satisfies NFL $P_{\rm fail}(Q)\ge[1-(rQ+1)/|\mathcal{H}|]_+$; on $D=12,k=4$ parity, **298/298** degree-$<4$ subsets have exact `0` MI (`C47` Thm 1 & CE-1). |
| Sparse needle covering time (`reacher/hard`, Shamir 2018) | **Non-calculus wall** | For reward on ball $B_r(s^*)\subset\mathbb{R}^d$, $\nabla_\theta J\equiv 0$ until coverage hits $B_r$; random hitting time is $\Omega((R_0/r)^d/T)$. Even for smooth periodic/parity targets on nice distributions, gradient variance can be exponentially small, blocking poly-precision GD (Shamir 2018, JMLR 19(32):1–29). |
| Contact bifurcations (`Thm 6`, `W5`) | **Non-calculus wall** | Codimension-1 contact manifolds $\Sigma_{\rm contact}$ cause discontinuous $\nabla_z f$ and asymmetric value jump $\Delta_{\rm asym}>0$; any symmetric metric incurs $\ge\frac{1}{2}\Delta_{\rm asym}$ error (`JEPA_CAUSAL_QUOTIENT_THEORY.md` §4.1), breaking single-chart Grönwall/Taylor bounds. |
| `freeze`, `E_res` birth, `int4` rounding | **Non-calculus wall** | Discrete rank jumps ($0\to r$), `requires_grad` mode switches, and lattice quantization $\mathcal{Q}_4^P$; plus non-monotone bilevel cycles/traps (§1.3–1.4). |
| Self-auditing kernel (`C29`, `W4`) | **Non-calculus wall** | Lawvere's fixed-point theorem (1969): if $g:A\to Y^A$ is point-surjective, every $t:Y\to Y$ has a fixed point. For $Y=\{\top,\bot\}, t=\neg$, no self-reference space can completely certify its own integrity; $\mathcal{K}_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ must sit outside self-modification. |

---

## 3. Practical "Closed-Up-To-Approximation" Theorem for `v5.7` (`Masked-RSSM + H=15 + Progressive E_res`)

### Theorem 2 (Staged Lyapunov + Borkar + Kakade–Langford Stability Bound)
Fix a certified stage $m$ with frozen base encoder $E_0$ and progressive orthogonal stack $E^{(m)}=\alpha_m E_0+\sum_{k=1}^m P^\perp_{E^{(k-1)}}(E_{{\rm res},k})$ (zero-initialized output head `fc2` at birth; `0.0` drift on $E_0$). Suppose on the visited compact set $\mathcal{K}$:
1. *(Discrete Ledger & Residual Acceptance)* Every accepted structural edit (`freeze`, `Net2Wider`, `E_res` birth, eviction) enforces $\Delta\mathcal{L}_{\rm total}+\mathcal{D}_{\rm edit}<0$ (`C42`), and $E_{{\rm res},m}$ is committed only when held-out residual error drops by $\ge\tau_m>0$.
2. *(Global Regularity)* Masked-RSSM transition $\hat P_\psi$ is globally $L_f$-Lipschitz in $z$ on $\mathcal{K}$ with 1-step error $\|E^{(m)}(s_{h+1})-\hat P_\psi(E^{(m)}(s_h),a_h)\|\le\varepsilon_{\rm dyn}^{(m)}$; reward $r$ is $L_r$-Lipschitz with error $\le\varepsilon_r$; $V^{\pi_k}$ is $L_V$-Lipschitz with critic error $|\hat V_\omega-V^{\pi_k}|\le\varepsilon_V$; $\gamma\in(0,1)$.
3. *(Two-Timescale Fixed-$E^{(m)}$ Inner Loop)* On stage $m$ (with $E^{(m)}$ frozen), fast $(\psi,\omega)$ and slow $\theta$ obey Borkar (B1–B4), with unique GAS fast equilibrium $(\psi^*(\theta),\omega^*(\theta))$.

Then:
- **(a) Strict Monotone Outer Lyapunovs:** $\mathcal{L}_{\rm total}(x_t)$ strictly decreases on every accepted edit (bounded below by $\mathcal{L}_{\min}\ge 0 \implies$ **finitely many edits**); certified representation error $\mathcal{R}(E^{(m)})$ is strictly non-increasing with `0` base drift, **eliminating the representation-policy hysteresis cycle of Counterexample A**.
- **(b) Inner-Loop Convergence & Rollout Bias:** By discrete Grönwall on coupled open-loop $H$-step rollouts (closed-loop adds $W_1(\pi(\cdot\mid\hat z_h),\pi(\cdot\mid z_h))$), $\|\hat z_h-z_h\|\le\varepsilon_{\rm dyn}^{(m)}\Phi_{L_f}(h)$ and $|\hat Q^{\pi_k}_H-Q^{\pi_k}|\le\delta_H^{(m)}$, where
  $$\delta_H^{(m)}:=\sum_{h=0}^{H-1}\gamma^h\big(\varepsilon_r+L_r\varepsilon_{\rm dyn}^{(m)}\Phi_{L_f}(h)\big)+\gamma^H\big(\varepsilon_V+L_V\varepsilon_{\rm dyn}^{(m)}\Phi_{L_f}(H)\big).$$
  Under conservative updates $\pi_{k+1}=(1-\eta)\pi_k+\eta\pi'_k$ (Kakade & Langford 2002), true return strictly improves whenever
  $$\mathbb{E}_{s\sim d^{\pi_k},a\sim\pi'_k}[\hat A^{\pi_k}_H(s,a)]\;>\;2\delta_H^{(m)}+\frac{2\gamma\eta}{1-\gamma}\max_s\big|\mathbb{E}_{a\sim\pi'_k}[A^{\pi_k}(s,a)]\big|.$$
- **(c) Closed-Up-To-Approximation Suboptimality:** Any $\varepsilon_{\rm opt}$-approximate greedy fixed point $\pi_m^*\in\Pi(E^{(m)})$ (i.e., $\mathbb{E}_{d^{\pi^*_{E^{(m)}}}}\hat A^{\pi_m^*}_H\le\varepsilon_{\rm opt}$) satisfies, by the Kakade–Langford Performance Difference Lemma,
  $$J^*_{\rm real}-J(\pi_m^*)\;\le\;\underbrace{\Delta_{\rm DPI}(E^{(m)})}_{\text{quotient loss}}+\underbrace{\frac{2\delta_H^{(m)}}{1-\gamma}}_{H\text{-step RSSM+critic bias}}+\underbrace{\frac{\varepsilon_{\rm opt}}{1-\gamma}}_{\text{non-convex local gap}}+\underbrace{\varepsilon_{\rm cov}(T)}_{\text{finite-sample coverage}},$$
  where $\Delta_{\rm DPI}(E^{(m)}):=J^*_{\rm real}-\sup_{\pi\in\Pi(E^{(m)})}J(\pi)$.
- **Exact $H=15$ Tradeoff:** At $\gamma=0.9801$ (`cheetah/ar4`), $\gamma^{15}\approx 0.740$; at $\gamma=0.99$ (`reacher/ar2`), $\gamma^{15}\approx 0.860$. Increasing $H$ shrinks $\gamma^H\varepsilon_V$ while growing $\Phi_{L_f}(H)$ linearly ($L_f=1$) or exponentially ($L_f>1$). Thus $H=15$ reduces bias **only** when $\varepsilon_{\rm dyn}^{(m)}L_f^{15}\ll\varepsilon_V$.

### What Remains Irreducible / Engineering Heuristic in `v5.7`
1. **Unverified global $L_f$:** Power-iteration / spectral-norm checks are lower bounds; SiLU/GroupNorm/attention are not automatically 1-Lipschitz (`C45`, `W2`, `v5_11/CLAIMS.md` #3).
2. **Free discrete choices:** Horizon $H=15$, freeze time $t_0$, `E_res` `(width,rank)`, and ledger prices $(w,\kappa,\alpha)$ (`C42`, `W2`, `W4`).
3. **Uncontrolled $\Delta_{\rm DPI}$, $\varepsilon_{\rm opt}$, $\varepsilon_{\rm cov}(T)$:** Note that $\mathcal{L}_{\rm total}$ descent proves a property of the *acceptance rule*, not optimality on real reward (`v5_11/CLAIMS.md` #2); shrinking $\Delta_{\rm DPI}$ and $\varepsilon_{\rm cov}(T)$ on sparse needles (`reacher/hard`) still requires inductive priors (`P-Loc/Sym/Hier/Sparse`, `W1`) and active exploration.
4. **Statistical validity & hybrid physics:** Split-sample correction for `PatchRIPrFirewall` masks (`v5_11/CLAIMS.md` #1 — same-sample selection is diagnostic only), non-smooth contact jumps (`W5`), and high-dim generalization (`W3`).

---

## 4. Verified Primary Citations

1. Borkar, V. S. (1997). *Stochastic approximation with two time scales.* Systems & Control Letters, 29(5), 291–294.
2. Borkar, V. S. (2008). *Stochastic Approximation: A Dynamical Systems Viewpoint.* Cambridge University Press (ISBN 978-0-521-51592-4).
3. Konda, V. R., & Tsitsiklis, J. N. (2003). *On actor-critic algorithms.* SIAM Journal on Control and Optimization, 42(4), 1143–1166. doi:10.1137/S0363012901385691.
4. Jin, C., Netrapalli, P., & Jordan, M. I. (2020). *What is local optimality in nonconvex-nonconcave minimax optimization?* ICML 2020, PMLR 119:4880–4889.
5. Kakade, S., & Langford, J. (2002). *Approximately optimal approximate reinforcement learning.* ICML 2002, pp. 267–274.
6. Shamir, O. (2018). *Distribution-specific hardness of learning neural networks.* JMLR, 19(32):1–29.
7. Lawvere, F. W. (1969). *Diagonal arguments and cartesian closed categories.* Lecture Notes in Mathematics, Vol. 92, pp. 134–145. doi:10.1007/BFb0080769.