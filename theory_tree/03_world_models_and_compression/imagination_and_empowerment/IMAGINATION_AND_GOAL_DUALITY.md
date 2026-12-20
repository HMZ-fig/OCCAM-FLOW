# Closed-Loop Imagination Horizon Tube and Empowerment–Goal Duality

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms); extends Theory Canon cards `C05`, `C14`, `C22`, and `C24`.
> **Cold Verification.** [`checks/imagination_and_goal_duality.py`](../checks/imagination_and_goal_duality.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite checks: `305` exact checks, `0` discrepancies).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Certified Empowerment](CERTIFIED_EMPOWERMENT.md) · [Shared Memory](SHARED_MEMORY.md) · [Flow Equivalence & Decomposition](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) · [Causal Rate-Distortion](CAUSAL_RATE_DISTORTION.md)

## Position in the Theory Tower (Track 1 / `C25` — Blind Spot #3)

| Open Gap | Closest Existing Card | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| When must latent MPC/MPPI halt internal imagination and query the physical port? | `C22` ([`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md), Theorem 1) | Shift from full-transcript TV (linear $k\varepsilon$, non-contracting) to time-$k$ marginal state TV under Dobrushin contraction $\eta\in[0,1)$ of $(W\bowtie F)$ on verified support $\mathcal B$. | Error saturates geometrically at $\varepsilon\frac{1-\eta^k}{1-\eta}$ ($\ge 5\times$ tighter than $k\varepsilon$ at $k=10,\eta=\frac12$), yielding exact stopping horizon $k^*(\varepsilon,\eta,\tilde\Delta)$—yet breaks to $\mathrm{TV}=1$ on step $1$ if rollout exits $\mathcal B$ onto a cliff. |
| How does goal-directed planning avoid stalling in empowerment hubs or collapsing into irreversible traps? | `C05` ([`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md)) & `C14` ([`SHARED_MEMORY.md`](SHARED_MEMORY.md)) | Augment `LedgerJ` + certified empowerment $B_\lambda$ with terminal goal shortfall $\ell_G$ at Lagrangian price $\mu_G$ (and shifting-goal hazard $p_{\rm shift}$). | Concave-hull slopes $\mu_j^*$ partition empowerment preservation, balanced staging, and goal collapse with `LedgerJ` hysteresis; $p_{\rm shift}$ calibrates $\mu_G$ rationally, exposing both $\mu_G=0$ stall and $\mu_G\to\infty$ dead-end traps. |

---

## 1. Theorem A — Contractive Multi-Step Imagination Tube & Exact Stopping Horizon $k^*$

### 1.1 Closed-Loop Marginal State Dynamics & Contraction Premises

Let $\mathcal S$ be a finite Markovian latent/port state space over clean bath horizon $k\le N_b$ (Axioms I–II). Fix a candidate control flow $F=\{F_t(u_t\mid s_{t-1})\}$ evaluated inside both the **true world** $W$ and the agent's **internal world model** $\widehat W$, inducing closed-loop state transition kernels
$$
 K_t(s'\mid s):=\sum_{u\in\mathcal U}F_t(u\mid s)\,W_t(s'\mid s,u),
 \qquad
 \widehat K_t(s'\mid s):=\sum_{u\in\mathcal U}F_t(u\mid s)\,\widehat W_t(s'\mid s,u),
$$
with identical initial port reading $\mu_0=\widehat\mu_0\in\Delta_{\mathbb Q}(\mathcal S)$ and time-$k$ marginals $\mu_k=\mu_0 K_1\cdots K_k$, $\widehat\mu_k=\mu_0\widehat K_1\cdots\widehat K_k$.

*Scope Separation from `C22`:* Even when $K_t$ is maximally contractive ($\eta_{\rm TV}=0$, i.i.d. draws), the **full trajectory** TV $\mathrm{TV}(P^{(k)}_{W\bowtie F},P^{(k)}_{\widehat W\bowtie F})$ still grows linearly as $O(k\varepsilon)$ because trajectories retain every past discrepancy. Contraction applies specifically to **time-$k$ marginal distributions** $\mu_k,\widehat\mu_k$ (and hence every terminal or additive per-step score $\mathbb E[r(S_t)]$ with $r\in[0,1]$).

Recall (`C22` §2.4) the **Dobrushin contraction coefficient** $\eta_{\rm TV}(K):=\max_{s,s'\in\mathcal S}\mathrm{TV}(K(\cdot\mid s),K(\cdot\mid s'))\in[0,1]\cap\mathbb Q$, which satisfies $\mathrm{TV}(\nu K,\nu'K)\le\eta_{\rm TV}(K)\,\mathrm{TV}(\nu,\nu')$ for all $\nu,\nu'\in\Delta(\mathcal S)$.

### 1.2 Theorem A1 — Dual Contractive Imagination Tube

**[Conditional Theorem]** *Added Premises:* Finite Markov state space $\mathcal S$, common initialization $\mu_0=\widehat\mu_0$, and verified support invariance (every state–action pair reached along the rollout stays in support $\mathcal B$ where the uniform bounds below hold). Define one-step model discrepancies $\varepsilon_t^{\rm true}:=\mathbb E_{S\sim\mu_{t-1}}[\mathrm{TV}(K_t(\cdot\mid S),\widehat K_t(\cdot\mid S))]$ and $\varepsilon_t^{\rm imag}:=\mathbb E_{S\sim\widehat\mu_{t-1}}[\mathrm{TV}(K_t(\cdot\mid S),\widehat K_t(\cdot\mid S))]$.

1. **Dual Exact Recurrences.** For every $t\ge 1$:
   $$
    \mathrm{TV}(\mu_t,\widehat\mu_t)\le\eta_{\rm TV}(\widehat K_t)\,\mathrm{TV}(\mu_{t-1},\widehat\mu_{t-1})+\varepsilon_t^{\rm true}
    \quad\text{(Direction 1: agent-computable }\widehat K_t\text{)},
   $$
   $$
    \mathrm{TV}(\mu_t,\widehat\mu_t)\le\eta_{\rm TV}(K_t)\,\mathrm{TV}(\mu_{t-1},\widehat\mu_{t-1})+\varepsilon_t^{\rm imag}
    \quad\text{(Direction 2: true-world }K_t\text{)}.
   $$
   *(Direction 1 is operationally crucial: $\eta_{\rm TV}(\widehat K_t)$ is computed purely inside the agent's model $\widehat W$, paired with $\varepsilon_t^{\rm true}$ calibrated on real port receipts!)*
2. **Closed-Form Geometric Tube & Cumulative Return Bound.** Under uniform bounds $\eta\in[0,1]$ and $\varepsilon\ge 0$ in either direction, for every $k\ge 0$:
   $$
    \boxed{
    \mathrm{TV}(\mu_k,\widehat\mu_k)\le\varepsilon\,\Phi_\eta(k),
    \qquad
    \Phi_\eta(k):=\begin{cases}\dfrac{1-\eta^k}{1-\eta}, & 0\le\eta<1,\\[6pt] k, & \eta=1.\end{cases}}
   $$
   For any bounded per-step scores $r_t:\mathcal S\to[0,1]$, the cumulative $k$-step imagined return error obeys
   $$
    \left|\sum_{t=1}^k\mathbb E_{\mu_t}[r_t]-\sum_{t=1}^k\mathbb E_{\widehat\mu_t}[r_t]\right|
    \le \sum_{t=1}^k\mathrm{TV}(\mu_t,\widehat\mu_t)
    \le \frac{\varepsilon}{1-\eta}\!\left(k-\eta\,\Phi_\eta(k)\right)\quad(\eta<1).
   $$

*Proof.* For Direction 1, insert $\mu_{t-1}\widehat K_t$: by the triangle inequality, $\mathrm{TV}(\mu_{t-1}K_t,\widehat\mu_{t-1}\widehat K_t)\le\mathrm{TV}(\mu_{t-1}K_t,\mu_{t-1}\widehat K_t)+\mathrm{TV}(\mu_{t-1}\widehat K_t,\widehat\mu_{t-1}\widehat K_t)$. Convexity of TV bounds the first term by $\varepsilon_t^{\rm true}$; Dobrushin contraction bounds the second by $\eta_{\rm TV}(\widehat K_t)\mathrm{TV}(\mu_{t-1},\widehat\mu_{t-1})$. Inserting $\widehat\mu_{t-1}K_t$ proves Direction 2. Unrolling $e_t\le\eta e_{t-1}+\varepsilon$ from $e_0=0$ gives $\varepsilon\sum_{j=0}^{k-1}\eta^j=\varepsilon\Phi_\eta(k)$; summing $\Phi_\eta(t)$ over $t=1..k$ yields the cumulative bound. $\square$

### 1.3 Theorem A2 — Exact Latent-MPC Stopping Horizon $k^*(\varepsilon,\eta,\Delta_{\rm dec})$

**[Conditional Theorem]** *Added Premises:* Theorem A1 holds for candidate plan(s) scoring bounded terminal utility $r:\mathcal S\to[0,1]$, with imagined decision margin $\Delta_{\rm dec}>0$ ($c_{\rm arm}=2$ for comparing top two plans $\widehat J_k(\pi_1)-\widehat J_k(\pi_2)=\Delta_{\rm dec}$, or $c_{\rm arm}=1$ for a single-plan threshold $\widehat J_k(\pi)-\tau=\Delta_{\rm dec}$). Set effective single-arm margin $\tilde\Delta:=\Delta_{\rm dec}/c_{\rm arm}>0$.

Then the plan ranking is **certified immune to decision reversal** ($J_k(\pi_1)>J_k(\pi_2)$) whenever $\varepsilon\,\Phi_\eta(k)<\tilde\Delta$. The **exact maximum certified imagination horizon** $k^*(\varepsilon,\eta,\tilde\Delta)\in\mathbb Z_{\ge 0}\cup\{+\infty\}$ is
$$
 \boxed{
 k^*(\varepsilon,\eta,\tilde\Delta)=
 \begin{cases}
  0, & \varepsilon\ge\tilde\Delta,\\
  +\infty\text{ (capped at }N_b\text{)}, & (\eta=0\text{ and }\varepsilon<\tilde\Delta)\ \text{or}\ (0<\eta<1\text{ and }\varepsilon\le(1-\eta)\tilde\Delta),\\
  \left\lceil\dfrac{\ln\!\big(1-(1-\eta)\tilde\Delta/\varepsilon\big)}{\ln\eta}\right\rceil-1, & 0<\eta<1\ \text{and}\ (1-\eta)\tilde\Delta<\varepsilon<\tilde\Delta,\\
  \left\lceil\tilde\Delta/\varepsilon\right\rceil-1, & \eta=1\ \text{and}\ 0<\varepsilon<\tilde\Delta.
 \end{cases}}
$$
*Boundary Precision Note:* For $0<\eta<1$, the exact boundary $\varepsilon=(1-\eta)\tilde\Delta$ yields $k^*=+\infty$ (up to $N_b$) because $\eta^k>0$ keeps $\varepsilon\Phi_\eta(k)=\tilde\Delta(1-\eta^k)<\tilde\Delta$ strictly for every finite $k\ge 1$. For any $k>k^*$, the tube permits a true decision reversal and the planner **must halt imagination and query the physical port**.

### 1.4 Two Sharp Exact `Fraction` Counterexamples for Theorem A

1. **[Sharp Counterexample A(i) — Exact Contractive Attainment ($\ge 5\times$ Tighter than Linear $k\varepsilon$)].** On $\mathcal S=\{0,1\}$ with $\mu_0=\widehat\mu_0=(1,0)$, take $p=\frac{1}{10},\eta=\frac12,\varepsilon=\frac{1}{10}$:
   $$
    K=\begin{pmatrix}9/10 & 1/10\\ 4/10 & 6/10\end{pmatrix},\qquad
    \widehat K=\begin{pmatrix}8/10 & 2/10\\ 3/10 & 7/10\end{pmatrix}.
   $$
   Here $\eta_{\rm TV}(K)=\eta_{\rm TV}(\widehat K)=\frac12$ and $\mathrm{TV}(K(s,\cdot),\widehat K(s,\cdot))=\frac{1}{10}$ for all $s$. By induction, $\Delta_k=\widehat\mu_k(1)-\mu_k(1)=\frac{1}{10}\frac{1-(1/2)^k}{1-1/2}$ with **literal exact equality** for every $k\ge 1$:
   - At $k=10$: exact $\mathrm{TV}_{10}=\frac{1023}{5120}\approx 0.199805$ vs `C22` linear $10\varepsilon=1$ (vacuous!) — exact ratio $\frac{5120}{1023}\approx\mathbf{5.0049\times>5\times}$ (and $>10\times$ at $k=20$).
   - With pairwise margin $\Delta_{\rm dec}=\frac{7}{20}$ ($\tilde\Delta=\frac{7}{40}$): $k^*=2$ (`TV_2 = 3/20 < 7/40`, worst true gap $+\frac{1}{20}>0$), exact boundary hit at $k=3$ (`TV_3 = 7/40`, worst gap $0$), and strict reversal at $k=4$ (worst gap $-\frac{1}{40}<0$).
2. **[Sharp Counterexample A(ii) — Unvisited Trigger/Permission Cliff Breaking Local Contraction].** Let $\mathcal S=\{0,1,2\}$ where $\mathcal B=\{0,1\}$ is the visited basin and state $2$ is an unvisited absorbing lockout cliff (`C04`, `C19`, `C22`). Under visited action $u=0$, both $K$ and $\widehat K$ stay in $\mathcal B$ with $\eta_{\rm local}=\frac12$ and $\varepsilon_{\mathcal B}=\frac{1}{20}$, falsely predicting $k^*_{\rm local}=+\infty$ for $\tilde\Delta=\frac14$ (ceiling $\frac{1}{10}<\frac14$). Yet under unvisited action $u=1$ from $s=1$, smooth $\widehat W$ extrapolates to safe $s'=0$ (reward $1$) while real $W$ enters absorbing cliff $s'=2$ (reward $0$, forcing true $\eta_{\rm global}=1$). At $k=1$: $\mathrm{TV}(\mu_1,\widehat\mu_1)=\mathbf{1}$ (**$20\times$ violation of local step bound $\frac{1}{20}$**, `100%` utility collapse $1\to 0$).

---

## 2. Theorem B — Empowerment vs. Goal-Directed Compression Duality

### 2.1 Augmented Empowerment–Goal `LedgerJ` Lagrangian (`C05` + `C14`)

At a finite cut under Axioms I–III, let each reachable operating state/regime $s\in\mathcal S$ carry:
- **Certified Empowerment $B_\lambda(s)\ge 0$ (`C05`):** guaranteed controllable channel capacity (bits) remaining open to a fresh private action against $\mathcal A_{\rm indep}$ (zero at an irreversible absorbing trap).
- **Terminal Goal Shortfall $\ell_G(s)\in\mathbb Q_{\ge 0}$:** bounded loss (or KL distortion $D_{\rm KL}(P_s\Vert G^*)$) against target distribution $G^*$.
- **`LedgerJ` Representation & Damping Cost (`C14`):** resident width $h(s)$ priced at rent $c\ge 0$, plus write/collapse cost $a$ and eviction/recovery damping $b$ when moving from incumbent $s_0$.

For goal price $\mu_G\in\mathbb Q_{\ge 0}$ (exchanging terminal goal accuracy against option capacity), define the **Empowerment–Goal Lagrangian** and steady-state net empowerment $v(s):=B_\lambda(s)-c\,h(s)$:
$$
 \boxed{
 \mathcal F(s;\mu_G) := B_\lambda(s) - \mu_G\,\ell_G(s) - c\,h(s) - a\,\Delta h_+(s;s_0) - b\,\Delta h_-(s;s_0).}
$$

### 2.2 Theorem B1 — Concave-Envelope Phase Transitions, `LedgerJ` Hysteresis & Shifting-Goal Calibration

**[Conditional Theorem]** *Added Premises:* Finite reachable regime set $\mathcal S$ with rational $(\ell_G(s),v(s))$, and (for part 3) a two-stage shifting-goal horizon with target alphabet size $M=2^m$ and shift hazard $p_{\rm shift}\in[0,1]$.

1. **[Exact Identity — Upper-Concave-Hull Phase Law].** Maximizing $\mathbb E_p[v(S)-\mu_G\ell_G(S)]$ over all mixtures $p\in\Delta(\mathcal S)$ yields the convex dual $\Phi(\mu_G)=\max_{s\in\mathcal S}\{v(s)-\mu_G\ell_G(s)\}$. Let $(s_0,s_1,\dots,s_r)$ be the vertices of the **upper concave hull** of $\{(\ell_G(s),v(s))\}$ ordered by strictly decreasing $\ell_G(s_0)>\dots>\ell_G(s_r)$ and $v(s_0)>\dots>v(s_r)$, with consecutive marginal option-loss slopes
   $$
    \boxed{\mu_j^* := \frac{v(s_{j-1})-v(s_j)}{\ell_G(s_{j-1})-\ell_G(s_j)}\in\mathbb Q_{>0}
    \qquad (0<\mu_1^*<\mu_2^*<\dots<\mu_r^*<\infty).}
   $$
   Then every interior state strictly below the upper concave hull never wins for any $\mu_G\ge 0$; $s_0$ (**Empowerment Preservation**) uniquely wins on $0\le\mu_G<\mu_1^*$; balanced staging $s_j$ wins on $\mu_j^*<\mu_G<\mu_{j+1}^*$; and $s_r$ (**Goal Collapse**) uniquely wins for $\mu_G>\mu_r^*$.
2. **[Exact Identity — `LedgerJ` Collapse/Recovery Hysteresis].** Between a high-empowerment hub $s_{\rm hub}$ and a low-empowerment goal state $s_{\rm goal}$ (base slope $\mu^*=\frac{v_{\rm hub}-v_{\rm goal}}{\ell_{\rm hub}-\ell_{\rm goal}}$) with transition write/collapse price $a_{\rm col}\ge 0$ and recovery damping $b_{\rm col}\ge 0$:
   $$
    \mu_{\rm collapse}^* = \mu^* + \frac{a_{\rm col}}{\Delta\ell} \;>\; \mu^* - \frac{b_{\rm col}}{\Delta\ell} = \mu_{\rm recover}^*.
   $$
   Physically irreversible goal traps correspond to $b_{\rm col}=+\infty$: once collapsed, no finite $\mu_G$ can recover $s_{\rm hub}$.
3. **[Conditional Theorem — Rational Calibration of $\mu_G$ from Goal-Shift Hazard $p_{\rm shift}$].** Suppose Stage 1 pays $\ell_1(s)$ against initial goal $G_1^*$, and in Stage 2 the goal persists with probability $1-p_{\rm shift}$ or jumps uniformly to a fresh $G_2^*\sim\mathrm{Unif}\{1,\dots,M\}$ with probability $p_{\rm shift}$. From a reversible hub $s_{\rm hub}$ ($2^{B_\lambda}=M$ reachable targets, Stage-1 loss $\ell_{\rm hub}>0$) vs an irreversible terminal trap $s_{\rm trap}$ ($2^{B_\lambda}=1$, $B_\lambda=0$, Stage-1 loss $0$), the two-stage expected losses are $(2-p_{\rm shift})\ell_{\rm hub}$ and $p_{\rm shift}\frac{M-1}{M}$. Hence Empowerment Preservation strictly beats Goal Collapse **if and only if**
   $$
    \boxed{p_{\rm shift} > p_{\rm shift}^* := \frac{2M\ell_{\rm hub}}{M-1+M\ell_{\rm hub}}\in\mathbb Q.}
   $$
   For $M=2$ ($B_\lambda(s_{\rm hub})=1$ bit), this is **algebraically identical** to the Lagrangian inequality $\mu_G(p_{\rm shift})<\mu_1^*=\frac{1}{\ell_{\rm hub}}$ under the exact hazard-calibrated price $\mu_G(p_{\rm shift}):=\frac{2(2-p_{\rm shift})}{p_{\rm shift}}$.

### 2.3 Two Sharp Exact Finite-World Counterexamples for Theorem B

1. **[Sharp Counterexample B(i) — Pure Empowerment Stall ($\mu_G=0$)].** On the 3-state world `Hub` ($\ell_G=1$, 4 distinguishable outcomes $\Rightarrow B_\lambda=2$ bits), `Mid` ($\ell_G=\frac13$, 2 outcomes $\Rightarrow B_\lambda=1$ bit), and absorbing `Goal` ($\ell_G=0$, 1 outcome $\Rightarrow B_\lambda=0$ bits; dominated `Subopt` at $(\frac23,1)$ excluded by concave hull), the exact phase boundaries are $\mu_1^*=\frac32$ and $\mu_2^*=3$. Setting $\mu_G=0<\frac32$ locks the agent permanently into `Hub`, accumulating $T$-step goal loss **$T$** for every horizon $T\ge 2$ (vs total loss $1+\frac13=\frac43$ to reach `Goal` in 2 steps).
2. **[Sharp Counterexample B(ii) — Greedy Goal-Collapse Dead-End Trap ($\mu_G\to\infty$)].** On the 4-state world `{Hub, Trap_G1, Safe_G1, Goal_2}`, `Trap_G1` achieves $\ell_1=0$ on initial goal $G_1$ but is an irreversible absorbing dead-end ($B_\lambda=0$ bits, RIPr column-max sum $=1$), while `Hub` pays Stage-1 loss $\ell_1=\frac14$ yet retains $B_\lambda=1$ full bit (RIPr column-max sum $=2$) reaching either `Safe_G1` or `Goal_2` in 1 step with `0` Stage-2 loss. Over $T$ post-shift rounds, `Hub` pays total loss $\frac14$ while greedy `Trap_G1` ($\mu_G\to\infty$) pays $T\cdot p_{\rm shift}$, losing strictly whenever $p_{\rm shift}>\frac{1}{4T}$. At $T=4,p_{\rm shift}=\frac12$: `Trap_G1` suffers loss **$2$** vs **`1/4`** for `Hub` (**exact $8\times$ loss blowup**!).

---

## 3. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprint (`ImaginationHorizonGuard`)

Designed for direct drop-in integration with `w44b` latent MPPI planning (separating write-locked Layer 2A math from adaptive Layer 2B estimation):

- **Layer 2A Write-Locked Core (`L2A.imagination_horizon_guard`, `mutable_online=False`):**
  - *Inputs:* exact/quantized rational upper bounds $(\hat\varepsilon,\hat\eta,\Delta_{\rm dec},c_{\rm arm}\in\{1,2\})$, binary verified-support flag `in_verified_support` (from Layer 2A `IntervalAbstentionGuard` / state-action coverage tracker), bath horizon $N_b$, and $(\hat B_\lambda,\ell_G,h_{\rm mem},\mu_G,c_{\rm rent})$.
  - *Rule 1 (Support-Gated Stopping Horizon):* If `not in_verified_support`, return `k* = 0` (`HALT_OFF_SUPPORT_CLIFF`). Otherwise compute exact rational $k^*(\hat\varepsilon,\hat\eta,\Delta_{\rm dec}/c_{\rm arm})$ via Theorem A2, capped at $N_b$; halt MPPI latent rollout immediately once $k>k^*$ and query the physical port.
  - *Rule 2 (Lagrangian Empowerment–Goal Gate):* Score candidate MPPI terminal states by $\mathcal F(s;\mu_G)=\hat B_\lambda(s)-\mu_G\ell_G(s)-c_{\rm rent}h_{\rm mem}(s)$, rejecting irreversible traps ($\hat B_\lambda=0$) whenever $\mu_G<\mu_{\rm collapse}^*$.
- **Layer 2B Online Estimators (`L2B.imagination_tube_calibrator`, `mutable_online=True`):**
  - $\hat\varepsilon$: conservative online upper envelope of 1-step port-prediction TV (or Pinsker upper bound $\sqrt{\frac{\ln 2}{2}\widehat D_{\rm KL}}$) on recent real port transitions; $\hat\eta$: paired-perturbation empirical contraction ratio of $\widehat W$ over visited states $\mathcal B$; $\Delta_{\rm dec}$: MPPI elite vs runner-up normalized return gap; $\mu_G$: online goal-shift hazard estimator $\hat p_{\rm shift}\mapsto\frac{2(2-\hat p_{\rm shift})}{\hat p_{\rm shift}}$ clipped to $[\mu_{\min},\mu_{\max}]$.
- **Falsification Protocol:** (i) Inject synthetic cliff outside $\mathcal B$: guard must emit `k*=0` before step-1 cliff execution; (ii) compare contractive $k^*$ vs fixed-horizon MPPI on shifting-goal MuJoCo/PushT rollouts with matched port queries: any uncertified decision reversal while `in_verified_support=True` refutes the $(\hat\varepsilon,\hat\eta)$ calibration and triggers `RestartSupermartingaleR` (`C06`).

---

## 4. Cold Verification Summary (`checks/imagination_and_goal_duality.py`)

Executed cold via `venv_w42/Scripts/python.exe -I -B research/jepa/checks/imagination_and_goal_duality.py` (`EXIT=0`, `305` exact `Fraction` checks, `0` discrepancies):
- **`A1_tube` (`106` checks):** Exact `Fraction` equality $\mathrm{TV}(\mu_k,\widehat\mu_k)=\varepsilon\Phi_\eta(k)$ & cumulative error across 4 chains ($k=1..20$), $\frac{5120}{1023}>5\times$ tightening over $k\varepsilon$ at $k=10$ ($>10\times$ at $k=20$), and Direction-1/Direction-2 verification on asymmetric 3-state & 4-state kernels.
- **`A2_kstar` (`106` checks):** Full $5\times 4\times 5$ grid over $(\eta,\varepsilon,\tilde\Delta)$ verifying exact boundary $\varepsilon\Phi_\eta(k^*)<\tilde\Delta\le\varepsilon\Phi_\eta(k^*+1)$, $\varepsilon=(1-\eta)\tilde\Delta$ infinity boundary, and pairwise reversal at $k^*+1=3$.
- **`CE_A_cliff` (`2` checks):** Visited basin $\eta_{\rm local}=\frac12,k^*_{\rm local}=\infty$ vs off-support step-1 $\mathrm{TV}=1$ collapse.
- **`B1_duality` (`61` checks):** Concave-hull transitions ($\mu_1^*=\frac32,\mu_2^*=3$) excluding `Subopt`, `LedgerJ` hysteresis ($\mu_{\rm collapse}^*=\frac52,\mu_{\rm recover}^*=\frac54$), and $M\in\{2,4,8\}$ shifting-goal calibration.
- **`CE_B_stall_trap` (`25` checks) & `Guard` (`5` checks):** Exact RIPr column sums (`4,2,1` and `2,1`), pure-empowerment stall, $8\times$ dead-end trap blowup, and `ImaginationHorizonGuard` falsification suite.

---

## 5. Honest Boundaries (Proved vs. Open)

- **Proved:** Exact geometric marginal-TV tube and stopping horizon $k^*$ on verified Markov support $\mathcal B$; exact sharpness ($\ge 5\times$ gain over linear `C22`) and off-support cliff breakdown; exact concave-hull Empowerment–Goal phase transitions, `LedgerJ` hysteresis, and rational $p_{\rm shift}\leftrightarrow\mu_G$ calibration on finite discrete ports.
- **Open (Outside Scope of Axioms I–III Alone):** (1) **Chaotic / non-contractive basins ($\eta=1$):** when true dynamics have positive Lyapunov exponents or deterministic memory without mixing, $\Phi_1(k)=k$ offers no geometric gain over `C22`, and certifying tighter rollouts requires problem-specific Lipschitz/symplectic invariants outside TV contraction; (2) **Off-support $\eta$ estimation:** no finite in-basin trace can certify $\eta$ or absence of cliffs outside visited support $\mathcal B$ (`C04`, Counterexample A(ii)); (3) **High-dimensional continuous latent spaces:** estimating empirical TV contraction $\hat\eta$ and finite-sample RIPr $B_\lambda(s)$ in continuous neural latents introduces estimation error and metric-to-TV mismatch (Pinsker slack) that must be audited empirically per environment.
