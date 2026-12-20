# Learnability-Bounded `LedgerJ` and Symmetry-Constrained Off-Support Extrapolation

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms); extends Theory Canon cards `C14`, `C25`, `C26`, `C27`, and `C28`.
> **Cold Verification.** [`checks/learnability_and_extrapolation.py`](../checks/learnability_and_extrapolation.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `193` exact checks including `3,600`-pair global Lipschitz verification, `0` discrepancies).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Compute-Bounded Ledger (`C27`)](COMPUTE_BOUNDED_LEDGER.md) · [Imagination & Goal Duality (`C25`)](IMAGINATION_AND_GOAL_DUALITY.md) · [Continuous Irreversible Bridge (`C26`)](CONTINUOUS_IRREVERSIBLE_BRIDGE.md) · [Sparse Higher-Order & Binding (`C28`)](SPARSE_HIGHER_ORDER_AND_BINDING.md)

## Position in the Theory Tower (Wave 2 Track 1 / `C30` — 2nd-Order Blind Spots #1 & #2)

| 2nd-Order Blind Spot | Closest Existing Card | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **#1 · Training/Growth Acquisition Cost** | `C27` ([`COMPUTE_BOUNDED_LEDGER.md`](COMPUTE_BOUNDED_LEDGER.md)) & `C14` ([`SHARED_MEMORY.md`](SHARED_MEMORY.md)) | Add finite sample-and-gradient acquisition cost $C_{\rm learn}(C;\mathcal A_{\rm opt},\varepsilon_{\rm opt})$ to `C27`'s inference-only ledger $J_{\rm comp}$ over lifecycle horizon $T_{\rm life}$. | An $n$-bit parity organ passes `C27` ($H=n$, depth $\tau=1$) yet requires $\frac{2^n+1}{2}$ vs $n+1$ local queries (`1927.56×` at $n=16$); fresh growth beats frozen `OrganBank` reuse iff $T_{\rm life}>T_{\rm learn}^*$, with sunk-acquisition hysteresis and $+11$ lifecycle regret if $C_{\rm learn}$ is ignored. |
| **#2 · Off-Support Extrapolation Conservatism** | `C25` ([`IMAGINATION_AND_GOAL_DUALITY.md`](IMAGINATION_AND_GOAL_DUALITY.md)) & `C26` ([`CONTINUOUS_IRREVERSIBLE_BRIDGE.md`](CONTINUOUS_IRREVERSIBLE_BRIDGE.md)) | Add explicit falsifiable $G$-equivariance ($\delta_G$) + TV-Lipschitz ($L$) premises on domain $\mathcal D$ instead of unrestricted off-support worlds. | Lifts `C25`'s off-support $k^*=0$ to $k^*\ge k>0$ inside $r_{\rm ext}$-balls around visited orbits $G\cdot\mathcal B$; yet a single boundary defect ($95\%$ symmetry, $5\%$ cliff) causes $\mathrm{TV}=1$ unless coupled to Ville-safe `RestartSupermartingaleR`, which refutes on the exact first contact tick. |

---

## 1. Theorem A — Learnability / Optimization-Bounded `LedgerJ` (Extending `C27`)

### 1.1 Lifecycle Ledger with Finite Acquisition Cost $C_{\rm learn}$

In `C27`, the compute-bounded ledger $J_{\rm comp}(C;D,\tau)=(c+a)H(C)+(a+b)H(D\mid C)-aH(D)+T_{\rm life}[wH_{\mathcal V_\tau}(Y\mid C,U)+\kappa\mathrm{Cost}_{\rm tick}(C;\tau)]$ prices persistent storage, reversible damping, and per-tick inference, while implicitly assuming candidate $C$ is supplied at zero search cost. Under Axiom III (accountable edits), discovering a fresh organ $C$ to tolerance $\varepsilon_{\rm opt}$ using a declared bounded optimizer $\mathcal A_{\rm opt}$ incurs a one-time acquisition bill
$$
 C_{\rm learn}(C;\mathcal A_{\rm opt},\varepsilon_{\rm opt})
 := \kappa_{\rm opt}\,Q_{\rm opt}(C;\mathcal A_{\rm opt},\varepsilon_{\rm opt})
  + \kappa_{\rm port}\,N_{\rm samp}(C;\mathcal A_{\rm opt},\varepsilon_{\rm opt})\in\mathbb Q_{\ge 0},
$$
counting optimizer queries/steps $Q_{\rm opt}$ and paid port samples $N_{\rm samp}$. Reusing an already-frozen `OrganBank` organ $C_{\rm bank}$ pays only a binding/adapter charge $C_{\rm bind}\ll C_{\rm learn}$. The unified **Learnability-Bounded Lifecycle Ledger** is
$$
 \boxed{
 J_{\rm life}(C;D,\tau,\mathcal A_{\rm opt},T_{\rm life})
 := (c+a)H(C)+(a+b)H(D\mid C)-aH(D)
  + C_{\rm learn}(C;\mathcal A_{\rm opt},\varepsilon_{\rm opt})
  + T_{\rm life}\!\left[wH_{\mathcal V_\tau}(Y\mid C,U)+\kappa\mathrm{Cost}_{\rm tick}(C;\tau)\right].}
$$

### 1.2 Theorem A1 — Exact Finite Exponential Separation (Inference-Cheap, Optimization-Hard)

**[Conditional Theorem]** *Added Premises:* Binary parameter family $\Theta=\{0,1\}^n$ ($n\ge 3$) with uniform secret target $\theta^*\sim\mathrm{Unif}\{0,1\}^n$; every organ $C_\theta$ has identical bit-width $H(C_\theta)=n$ bits and identical 1-step inference depth $\tau=1$ (`Cost_tick = 1`). Learner $\mathcal A_{\rm loc}$ is a 1-bit local coordinate-gradient / query optimizer evaluating population loss $\ell(\theta;\theta^*)$ and Hamming-1 neighbors $N_1(\theta)=\{\theta\oplus e_j\}$.

1. **Smooth Graded-Gradient Organ (`OneMax` Coordinate Loss):** For $\ell_{\rm smooth}(\theta;\theta^*):=\frac1n d_{\rm Ham}(\theta,\theta^*)$, every mismatched coordinate has strict discrete gradient $\Delta_j\ell_{\rm smooth}=-\frac1n<0$. A single deterministic coordinate pass recovers $\theta^*$ exactly ($\varepsilon_{\rm opt}=0$) from **every** start $\theta_0$ in **exact $Q_{\rm smooth}=n+1$ queries**.
2. **Flat-Plateau Exact Parity Organ ($Y=(\theta^*\cdot X)\bmod 2$, $X\sim\mathrm{Unif}\{0,1\}^n$):**
   - **[Exact Identity]:** Exhaustive averaging over $X\in\{0,1\}^n$ gives population 0–1 loss $\ell_{\rm parity}(\theta;\theta^*)=\frac12\mathbf 1\{\theta\ne\theta^*\}$.
   - On all $2^n-(n+1)$ hypotheses outside $\{\theta^*\}\cup N_1(\theta^*)$, **every** 1-bit discrete gradient vanishes identically ($\Delta_j\ell_{\rm parity}=0$).
   - A zero-restart local hill-climber succeeds with exact probability $\frac{n+1}{2^n}$ (failing permanently on $98.93\%$ of worlds at $n=10$). Any query learner without algebraic $\mathbb F_2$-elimination requires exact expected queries $\mathbb E[Q_{\rm parity}]=\frac{2^n+1}{2}$ (worst-case $2^n-1$), giving the **exact rational acquisition separation**:
     $$
      \boxed{\frac{\mathbb E[Q_{\rm parity}]}{Q_{\rm smooth}}=\frac{2^n+1}{2(n+1)}\in\mathbb Q}
      \qquad\left(\tfrac{17}{10}\text{ at }n=4;\ \tfrac{257}{18}\text{ at }n=8;\ \tfrac{1025}{22}\text{ at }n=10;\ \tfrac{65537}{34}\approx 1927.56\times\text{ at }n=16\right).
     $$
   *Consequence:* Both organs have **identical** `C27` storage ($H=n$) and inference depth ($\tau=1$), proving inference-only `C27` is strictly insufficient without $C_{\rm learn}(C;\mathcal A_{\rm opt})$. (An algebraic $\mathbb F_2$ Gaussian-elimination solver recovers $\theta^*$ from $n$ port samples in $O(n^3)$ ops, confirming that $C_{\rm learn}$ is jointly a property of $(C,\mathcal A_{\rm opt})$.)

### 1.3 Theorem A2 — Amortized Learn-vs-Reuse Horizon $T_{\rm learn}^*$ & Damped Hysteresis

**[Conditional Theorem]** *Added Premises:* Resident frozen `OrganBank` organ $D=C_{\rm bank}$ (width $H_{\rm bank}$, binding fee $C_{\rm bind}$, per-tick inference bill $r_{\rm bank}$) vs fresh candidate $C_{\rm new}$ (width $H_{\rm new}$, acquisition bill $C_{\rm learn}>C_{\rm bind}$, lower per-tick bill $r_{\rm new}=r_{\rm bank}-\Delta r$ with $\Delta r=w\Delta\varepsilon+\kappa\Delta\mathrm{Cost}_{\rm tick}>0$). Let $\Delta J_{\rm mem}:=(c+a)H_{\rm new}-(c-b)H_{\rm bank}$.

1. **Exact Learn-vs-Reuse Horizon Threshold:** Growing fresh $C_{\rm new}$ (evicting $C_{\rm bank}$) strictly lowers $J_{\rm life}$ over horizon $T_{\rm life}$ **if and only if**
   $$
    \boxed{T_{\rm life} > T_{\rm learn}^* := \frac{(C_{\rm learn}-C_{\rm bind})+(c+a)H_{\rm new}-(c-b)H_{\rm bank}}{\Delta r}\in\mathbb Q.}
   $$
   Higher eviction damping $b$ strictly increases $T_{\rm learn}^*$, protecting resident `OrganBank` organs from premature churn.
2. **Sunk-Acquisition + Damping Hysteresis Gap:** Once $C_{\rm new}$ is acquired ($C_{\rm learn}$ sunk), reverting back to $C_{\rm bank}$ pays only $C_{\rm bind}+aH_{\rm bank}+bH_{\rm new}$, yielding retirement threshold $T_{\rm retire}^*=\frac{c(H_{\rm new}-H_{\rm bank})-aH_{\rm bank}-bH_{\rm new}-C_{\rm bind}}{\Delta r}$ and exact positive hysteresis band
   $$
    \boxed{T_{\rm learn}^*-T_{\rm retire}^*=\frac{C_{\rm learn}+(a+b)(H_{\rm new}+H_{\rm bank})}{\Delta r}>0.}
   $$
3. **[Sharp Counterexample A — Ignoring $C_{\rm learn}$ Causes Net Lifecycle Regret].** Take $H_{\rm bank}=H_{\rm new}=4$, $c=\frac12,a=\frac14,b=\frac14$ ($\Delta J_{\rm mem}=2$), $\Delta r=\frac{1}{10}$, $C_{\rm bind}=1$, and $C_{\rm learn}=20$. A `C27`-only gate sets $C_{\rm learn}=0$, computing $T_{\rm C27}^*=\frac{0-1+2}{1/10}=\mathbf{10}$ ticks, and falsely triggers growth on an episode of $T_{\rm life}=100$ ticks! True threshold is $T_{\rm learn}^*=\frac{(20-1)+2}{1/10}=\mathbf{210}$ ticks, so blind growth suffers exact net lifecycle regret **$+11$** units (whereas at $T_{\rm life}=300>210$, growth yields **$+9$** net gain).

---

## 2. Theorem B — Symmetry & Lipschitz-Constrained Off-Support Extrapolation (`C25`/`C26`)

### 2.1 Arbitrary Off-Support Impossibility (`C25` Baseline)

**[Boundary / Impossibility]** Let $(\mathcal S,d)$ be a finite metric state space with visited support $\mathcal B\subseteq\mathcal S$ where $\max_{b\in\mathcal B}\mathrm{TV}(K(\cdot\mid b),\widehat K(\cdot\mid b))\le\varepsilon_{\mathcal B}$. Without any structural premise linking states $s\notin\mathcal B$ to $\mathcal B$, for every unvisited $s\notin\mathcal B$ an admissible world $K$ matches $\widehat K$ identically on $\mathcal B$ ($\varepsilon_{\mathcal B}=0$) while mapping $s$ to an absorbing cliff ($\mathrm{TV}(K(\cdot\mid s),\widehat K(\cdot\mid s))=1$). Hence any premise-free certificate must enforce $k^*=0$ off $\mathcal B$ (`C25` Counterexample A(ii)).

### 2.2 Explicit Falsifiable Premises & Theorem B1 (Certified Extrapolation Radius $r_{\rm ext}$)

To tighten $k^*=0$ honestly without hidden assumptions, declare two falsifiable premises on domain $\mathcal D\subseteq\mathcal S$:
- **Premise S1 ($G$-Equivariance up to Defect $\delta_G$):** A finite group $G$ acts by isometries on $(\mathcal S,d)$ such that $\widehat K$ is exact $G$-equivariant ($\widehat K(g\cdot s'\mid g\cdot s)=\widehat K(s'\mid s)$) and the true world obeys $\sup_{s\in\mathcal D,\,g\in G}\mathrm{TV}(K(\cdot\mid g\cdot s),g_\# K(\cdot\mid s))\le\delta_G\in[0,1]\cap\mathbb Q$.
- **Premise S2 (TV-Lipschitz Continuity $L=L_K+L_{\widehat K}$):** For all $s,s'\in\mathcal D$, $\mathrm{TV}(K(\cdot\mid s),K(\cdot\mid s'))\le L_K d(s,s')$ and $\mathrm{TV}(\widehat K(\cdot\mid s),\widehat K(\cdot\mid s'))\le L_{\widehat K} d(s,s')$.

Define the **$G$-orbit distance** from visited support $\mathcal B$: $d_G(s,\mathcal B):=\min_{b\in\mathcal B,\,g\in G}d(s,g\cdot b)$.

**[Conditional Theorem — Exact Orbit-Lipschitz Error Bound & Certified Extrapolation Radius]** Under Axioms I–III + Premises S1 ($\delta_G$) and S2 ($L=L_K+L_{\widehat K}$) on $\mathcal D$, with Dobrushin contraction $\eta\in[0,1]$ and effective margin $\tilde\Delta=\Delta_{\rm dec}/c_{\rm arm}>0$ (`C25`):
1. **Pointwise Orbit-Lipschitz Bound:** For every $s\in\mathcal D$ at orbit distance $r=d_G(s,\mathcal B)$:
   $$
    \boxed{\mathrm{TV}\!\big(K(\cdot\mid s),\,\widehat K(\cdot\mid s)\big)\le\varepsilon_{\rm ext}(r):=\min\!\big(1,\ \varepsilon_{\mathcal B}+\delta_G+L\,r\big).}
   $$
   In particular, on every unvisited state $s\in G\cdot\mathcal B\setminus\mathcal B$ ($r=0$), model error stays $\le\varepsilon_{\mathcal B}+\delta_G$, lifting `C25`'s $k^*=0$ to $k^*(\varepsilon_{\mathcal B}+\delta_G,\eta,\tilde\Delta)>0$.
2. **Exact Certified Extrapolation Radius $r_{\rm ext}(G,L,\tilde\Delta;k,\eta)$:** Any imagined rollout remaining inside $N_r(G\cdot\mathcal B)\cap\mathcal D$ preserves decision ranking through horizon $k$ ($\varepsilon_{\rm ext}(r)\Phi_\eta(k)<\tilde\Delta$, where $\Phi_\eta(k)=\frac{1-\eta^k}{1-\eta}$ for $\eta<1$ and $k$ for $\eta=1$) whenever $r<r_{\rm ext}$, where
   $$
    \boxed{r_{\rm ext}(G,L,\tilde\Delta;k,\eta):=\left[\frac{\tilde\Delta/\Phi_\eta(k)-(\varepsilon_{\mathcal B}+\delta_G)}{L}\right]_+\in\mathbb Q_{\ge 0}\quad(L>0).}
   $$
   For infinite-horizon safety ($\eta<1$), $\Phi_\eta(\infty)=\frac{1}{1-\eta}$ yields $r_{\rm ext}^{(\infty)}=\left[\frac{(1-\eta)\tilde\Delta-(\varepsilon_{\mathcal B}+\delta_G)}{L}\right]_+$.

*Proof.* Let $b\in\mathcal B,g\in G$ attain $d(s,g\cdot b)=r$. By the triangle inequality, S2, S1, and bijection TV-invariance $\mathrm{TV}(g_\#K(\cdot\mid b),g_\#\widehat K(\cdot\mid b))=\mathrm{TV}(K(\cdot\mid b),\widehat K(\cdot\mid b))\le\varepsilon_{\mathcal B}$:
$$
 \mathrm{TV}(K(\cdot\mid s),\widehat K(\cdot\mid s))
 \le L_K r + \delta_G + \varepsilon_{\mathcal B} + L_{\widehat K} r = \varepsilon_{\mathcal B}+\delta_G+Lr.
$$
Substituting $\varepsilon_{\rm ext}(r)$ into `C25`'s tube inequality $\varepsilon_{\rm ext}(r)\Phi_\eta(k)<\tilde\Delta$ and solving for $r$ gives $r_{\rm ext}$. $\square$

*Verified 60-State Tightness Witness:* On $(\mathbb Z_{12}\times\{0..4\},\,d_{\rm cyc}+|\Delta y|)$ with a **single** visited state $\mathcal B=\{(0,0)\}$, $\varepsilon_{\mathcal B}=\frac{1}{20},\delta_G=\frac{1}{40},L_K=\frac{3}{40},L_{\widehat K}=\frac{1}{40}$ ($L=\frac{1}{10}$), exhaustive verification over all `60` states and `3,600` metric pairs confirms literal equality on every odd $x$; at $\eta=\frac12,\tilde\Delta=\frac35$, $r_{\rm ext}(k=2)=\frac{13}{4}$ certifies `48/60` states ($y\le 3$) for $k=2$ and $r_{\rm ext}^{(\infty)}=\frac94$ certifies `36/60` states ($y\le 2$) for all finite $k$!

### 2.3 Sharp Counterexample B — 95%-Symmetric Ring with Boundary Cliff & Instant `RestartSupermartingaleR` Refutation

**[Sharp Counterexample / Failure Boundary]** Consider the cyclic 20-state ring $\mathbb Z_{20}=\{0,\dots,19\}$ plus an absorbing `cliff` state under translation group $G=\mathbb Z_{20}$:
- On all **19 symmetric states** $s\in\{0,\dots,18\}$ (**exact `19/20 = 95%`**), $K$ translates $+1\pmod{20}$ w.p. $\frac{9}{10}$ and stays w.p. $\frac{1}{10}$ ($\delta_G=0$).
- At the **single boundary defect** $s=19$ (**`1/20 = 5%`**), $K(\text{cliff}\mid 19)=1$.
- **Unguarded Failure:** An equivariant model $\widehat K$ fitted on $\mathcal B=\{0,1,2\}$ extrapolates with exact `0` TV error across all 16 unvisited states $\{3,\dots,18\}$, yet suffers catastrophic **$\mathrm{TV}(K(\cdot\mid 19),\widehat K(\cdot\mid 19))=\mathbf{1}$** on the defect!
- **Exact Ville-Safe `RestartSupermartingaleR` Rescue (`C06`):** Couple `SymmetryOrbitExtrapolator` with the exact finite-horizon restart mixture $M_t=\sum_{r=1}^t w_r\prod_{j=r}^t E_j$ ($H=20$, $w_r=\frac{1}{20}$, null out-of-orbit floor $\alpha_{\rm null}=\frac{1}{10000}$, $e_{\rm lo}=\frac{19}{20}$, exact matching $e_{\rm hi}=\frac{10019}{20}$, Ville barrier $B=20$ for $5\%$ Type-I error):
  - Under $H_0^{\rm sym}$: $\mathbb E_{H_0}[E_t]=\frac{1}{10000}\cdot\frac{10019}{20}+\frac{9999}{10000}\cdot\frac{19}{20}=\mathbf{1}$ and $\sum_{r=1}^{20}w_r=\mathbf{1}\implies\Pr_{H_0}(\exists t\le 20:M_t\ge 20)\le\frac{1}{20}$.
  - On **every** possible first-contact tick $t_{\rm hit}\in\{1,\dots,20\}$: $M_t<1<20$ for all $t<t_{\rm hit}$ (zero false alarms), and on exact tick $t=t_{\rm hit}$, **$M_{t_{\rm hit}}\ge w_{t_{\rm hit}}e_{\rm hi}=\frac{10019}{400}=25.0475>20$**, refuting global $G$-symmetry **immediately on first contact** and collapsing the horizon guard back to $k^*=0$!

---

## 3. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprints

1. **`LearnabilityAmortizationGate` (Layer 2A, `L2A_Theorem`, `mutable_online=False`, pure stdlib `Fraction`):**
   - *Formula:* `T_learn* = ((C_learn - C_bind) + (c + a)*H_new - (c - b)*H_bank) / delta_r`. Admits fresh growth over frozen `OrganBank` reuse iff `T_life > T_learn*`; enforces sunk-acquisition hysteresis `T_learn* - T_retire*` on eviction.
   - *Falsification Check:* Rejects fresh growth at `T_life=100 < 210` (avoiding `+11` regret) while authorizing growth at `T_life=300 > 210` (`+9` gain).
2. **`SymmetryOrbitExtrapolator` (Layer 2B adaptive orbit/Lipschitz verifier coupled with Layer 2A `RestartSupermartingaleR`):**
   - *Online Estimators:* Empirically estimates group equivariance defect $\hat\delta_G$ via active orbit-pair probes $(s, g\cdot s)$ and local Lipschitz $\hat L$ via paired perturbations; exports exact `r_ext(G, L, delta_tilde; k, eta)` to `ImaginationHorizonGuard` (`C25`).
   - *Safety Coupling:* Feeds every realized port transition into exact-`Fraction` Ville-safe `RestartSupermartingaleR`; crossing barrier $1/\delta$ sets `symmetry_refuted=True`, forcing `r_ext = 0` and immediately collapsing unvisited rollouts back to `C25`'s $k^*=0$.

---

## 4. Cold Verification Summary (`checks/learnability_and_extrapolation.py`)

Executed cold via `venv_w42/Scripts/python.exe -I -B research/jepa/checks/learnability_and_extrapolation.py` (`EXIT=0`, `193` exact checks, `0` discrepancies):
- **`A1_sep` (`40` checks):** Exhaustive $n=3..6$ smooth coordinate descent (`n+1` queries) vs exact parity loss `(1/2)*1{theta!=theta*}` over all $2^n$ inputs, exact flat-plateau count $2^n-(n+1)$, and exact ratios `17/10, 257/18, 1025/22, 65537/34`.
- **`A2_amort` (`34` checks):** Full rational grid over $T_{\rm learn}^*$ & hysteresis gap $T_{\rm learn}^*-T_{\rm retire}^*$, plus `+11` regret / `+9` gain counterexample.
- **`B1_radius` (`72` checks):** Off-support impossibility, 60-state product metric + exhaustive `3,600`-pair global Lipschitz audit, literal odd-$x$ tightness, exact $r_{\rm ext}(k=2)=\frac{13}{4}$ and $r_{\rm ext}^{(\infty)}=\frac94$.
- **`CE_B_defect` (`41` checks) & `Ops` (`6` checks):** Exact `19/20` (`95%`) ring symmetry + `TV=1` defect at $s=19$, exact $\mathbb E_{H_0}[E_t]=1$, instant first-contact refutation $M_{t_{\rm hit}}\ge\frac{10019}{400}>20$ for every $t_{\rm hit}\in\{1..20\}$, and blueprint falsification checks.

---

## 5. Honest Boundaries (Proved vs. Open)

- **Proved:** Exact finite-query / 1-bit local-search exponential separation for $n$-bit parity vs smooth organs at matched `C27` width & depth; exact rational amortization horizon $T_{\rm learn}^*$ and sunk-cost hysteresis; exact $G$-orbit + TV-Lipschitz extrapolation radius $r_{\rm ext}$ and exact Ville-safe first-contact boundary-defect refutation.
- **Open:** (1) **Deep non-convex SGD landscapes:** modern over-parameterized neural networks enjoy implicit regularization, grokking, and feature-learning dynamics not captured by worst-case 1-bit discrete query lower bounds—empirical $C_{\rm learn}$ in Layer 3 neural organs remains an environment-measured statistic rather than a tight closed-form lower bound; (2) **Pre-contact cliff prediction:** while `RestartSupermartingaleR` refutes a symmetry defect on the **exact first boundary contact**, no symmetry-only certificate can predict an unvisited boundary wall *before* either contacting it or sensing it via an exogenous range/vision cue (`C04`, `C26`).
