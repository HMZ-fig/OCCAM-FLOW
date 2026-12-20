# Non-Gaussian Multimodal Bits, Irreversible Absorbing Boundaries, and Adaptive Port Symbolization

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Anchored strictly in Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms); every relaxation beyond finite reversible bijections (`R-A`: absorbing traps / $t > N_b$ bath exhaustion; `R-B`: continuous multimodal densities on $\mathbb R^d$) is explicitly declared and isolated below.
> **Cold Verification.** [`checks/continuous_irreversible_bridge.py`](../checks/continuous_irreversible_bridge.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration + certified quadrature: `884` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Meta Theory](../../Meta/META_THEORY.md) · [Certified Empowerment](CERTIFIED_EMPOWERMENT.md) · [First Loss](FIRST_LOSS.md) · [Burst](BURST.md) · [Carriage](CARRIAGE.md) · [Causal Rate-Distortion](CAUSAL_RATE_DISTORTION.md)

---

## Position in the Theory Tower (`C26` · Blind Spot #4)

| Foundational Gap | Closest Existing Row | Explicit Relaxation / Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Irreversible boundaries & bath exhaustion ($t > N_b$)** | [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (`C01`), [`FIRST_LOSS.md`](FIRST_LOSS.md) (`C08`), [`CARRIAGE.md`](CARRIAGE.md) (`C19`) | Relax Axiom I's global bijection $\Upsilon_u$ to a reversible core $\mathcal S_{\rm rev}$ + irreversible absorbing trap $\mathcal S_{\rm trap}$ (or lift $t \le N_b$ via action-dependent bath exhaustion $b_{t+1} = [b_t - d_{\rm bath}(U_t)]_+$). | An action with strictly positive 1-step gain $\Delta g_1 > 0$ becomes strictly **net-negative** whenever $\Delta g_1 < \Phi_{\rm irrev}$ (exact One-Way Option Value fee); greedy 1-step maximization suffers unbounded linear horizon regret ($64.2\%$ loss at $H=20$), ex-post handback fails on trap entry requiring ex-ante `EarlyHandbackCap` warning/exposure bounds, and safe pre-commitment requires positive `CARRIAGE` probe TV. |
| **Multimodal contact bits & single-Gaussian distortion** | [`META_THEORY.md`](../../Meta/META_THEORY.md#1-measurement-conventions-and-invariances) (§1), [`CAUSAL_RATE_DISTORTION.md`](CAUSAL_RATE_DISTORTION.md) (`C24`) | Replace isotropic / heteroscedastic single-Gaussian MSE/NLL (`LearnableNoiseScaleGainMeter`) on continuous contact responses $Y \in \mathbb R^d$ with self-consistent Log-Sum-Exp finite mixtures. | Single-Gaussian NLL violates DPI by **$> 3.98\times$** on Stick-vs-Slip variance jumps (`3.98` vs `1.00` bit) AND collapses to **`0` bits** (`101\times` / $\infty\times$ under-count) on equal-variance multimodal regimes, **reversing feature rankings in both directions**; self-consistent $\mathcal L_{\rm LSE}(q_\theta) \le I(Y; W)$ restores DPI safety and exact tightness. |
| **Continuous-to-discrete port symbolization** | [`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md) (`C05`), [`BURST.md`](BURST.md) (`C11`) | Map continuous port observations $Y \in \mathbb R^d$ through a finite measurable symbolizer $\phi: \mathbb R^d \to \mathcal Y_K$ ($K \le 2^C$) feeding Layer 2A `solve_ripr`. | Naive coarse uniform binning destroys certified empowerment completely ($B_\lambda = 0$ on `100%`-controllable channels) and non-dyadic uniform refinement ($K = 2 \to 3$) regresses $B_\lambda$ from `1` to `2/3` bits; an $M$-symbol prospective Bayes-MAP symbolizer attains the exact continuous dominance ceiling $S^*_{\rm cont}$ while maintaining **zero** passive-decoy leakage. |

---

## 0. Axiom Base & Explicit Relaxation Boundaries

Under Axioms I–II (`META_THEORY.md` §0–§2.1, `C01`), the universe is a finite permutation $\Phi_{\rm univ}$ on $\{0,1\}^{B_{\rm univ}}$ whose boundary $\Phi_\partial$ evolves $S_t = \Upsilon_{U_{t-1}}(S_{t-1})$ bijectively with clean returns $(U_t^-, D_t^-) = (0,0)$ strictly inside the finite bath horizon $t \le N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$. Continuous distortion in `META_THEORY.md` §1 is measured via excess log-loss $\mathcal D_\eta(P\Vert Q) = D_{\rm KL}(K_\eta P\Vert K_\eta Q)$, which collapses to squared error $\|y-\hat y\|^2/(2\sigma^2\ln 2)$ **only** under equal isotropic Gaussian observation kernels.

To bridge Axioms I–III to physical contact control and irreversible failure modes without hidden neural assumptions, we separate two explicit premises:
- **Relaxation (R-A) — Reversible Core + Irreversible Absorbing Trap:** Partition the accessible state space as $\mathcal S = \mathcal S_{\rm rev} \sqcup \mathcal S_{\rm trap}$ with a rational Markov port kernel $W(s', y \mid s, u)$ such that: (i) every $s \in \mathcal S_{\rm rev}$ admits at least one reversible baseline action $u_0 \in \mathcal U_{\rm safe}(s)$ keeping $W(\mathcal S_{\rm rev} \mid s, u_0) = 1$, and (ii) $\mathcal S_{\rm trap}$ is strictly forward-invariant ($W(\mathcal S_{\rm trap} \mid s, u) = 1$ for all $s \in \mathcal S_{\rm trap}, u \in \mathcal U$) with input-independent port law ($B_\lambda(s) = 0$ by `C05`) and fixed per-step floor $r_\bot \in \mathbb Q$.
- **Relaxation (R-B) — Continuous Multimodal Port Space:** Observations lie in a measurable space $(\mathcal X, \mathcal F, \nu)$ (specifically $\mathbb R^d$ with Lebesgue measure $\nu$) admitting finite sub-densities $p_m(y)$ under interventions $\pi_m$, quantized to finite port alphabets $\mathcal Y_K = \{1,\dots,K\}$ ($K \le 2^C$) before entering Layer 2A discrete firewalls.

---

## 1. Theorem A — Irreversible Absorbing Boundaries, Bath Exhaustion ($t > N_b$), and Exact One-Way Option Value

### 1.1 Exact Embedding of Axiom-I/II Bath Exhaustion ($t > N_b$) as an Absorbing Trap

1. **[Exact Identity — Lemma A0 (Bath Exhaustion as an Absorbing Trap inside Axioms I–II)].** Consider Axioms I–II (`C01`) with initial clean bath capacity $B_{\rm bath} \in \mathbb Z_{\ge 0}$, per-tick port export floor $A + D \ge 1$, and action-dependent bath consumption $d_{\rm bath}(u) \in \mathbb Z_{\ge A+D}$. Track the augmented state $\tilde S_t := (S_t, b_t)$ where remaining clean bath slack obeys $b_0 = B_{\rm bath}$ and $b_{t+1} = [b_t - d_{\rm bath}(U_t)]_+$. Then:
   - $b_{t+1} \le b_t$ monotonically along every path, so the **bath-exhaustion set** $\mathcal S_{\rm trap}^{\rm bath} := \{(s, b) : b < A + D\}$ is strictly forward-invariant (absorbing) once reached at any tick $t > N_b(u_{0:t-1})$;
   - Inside $\mathcal S_{\rm trap}^{\rm bath}$, the clean-return guarantee $(U_t^-, D_t^-) = (0, 0)$ of Axiom I fails, blocking any fresh clean-window certified empowerment round (`CERTIFIED_EMPOWERMENT.md` §6, `C05`).
   Thus **Relaxation (R-A) requires no new physical ontology to model $t > N_b$**: bath exhaustion inside a globally reversible finite substrate is operationally isomorphic to an absorbing trap on horizon $H > N_b$ (and similarly for any globally reversible state whose shortest recovery path under legal menu $\mathcal U$ exceeds remaining horizon $H$).

### 1.2 Theorem A1 — Exact One-Way Option Value & Irreversibility Risk Fee (Heterogeneous Core)

Let $H \ge 1$ be the remaining decision horizon (in ticks, with $H \le N_b$ on the reversible core if bath-limited). Each state-action pair $(s, u)$ yields immediate 1-step gain $g(s, u) \in \mathbb Q$ (in homogeneous service or certified bit units; `META_THEORY.md` §2.3), trap-entry probability $p_{\rm trap}(s, u) := W(\mathcal S_{\rm trap} \mid s, u) \in [0, 1] \cap \mathbb Q$, and optimal $(H-1)$-step continuation value $V^*_{H-1}(s')$. For $s' \in \mathcal S_{\rm trap}$, absorbing invariance gives $V^*_{H-1}(s') = (H-1)r_\bot$. Define the **net reversible continuation option value** above the trap floor and its conditional survival expectation:
$$
 \Omega_{H-1}(s') := V^*_{H-1}(s') - (H-1)\,r_\bot \quad (\Omega_{H-1}|_{\mathcal S_{\rm trap}} \equiv 0),
 \qquad
 \bar\Omega_{H-1}^{\rm rev}(s, u) := \mathbb E\!\left[\Omega_{H-1}(S') \mid s, u, S' \in \mathcal S_{\rm rev}\right].
$$

2. **[Exact Identity — Theorem A1 (General Irreversibility Risk Fee)].** Under Relaxation (R-A), for every core state $s \in \mathcal S_{\rm rev}$, every horizon $H \ge 1$, and **any** pair of actions $(u, u_0)$ with trap probabilities $p_u = p_{\rm trap}(s, u)$ and $p_0 = p_{\rm trap}(s, u_0)$:
   $$
    \boxed{
    Q_H(s, u) - Q_H(s, u_0)
    = \underbrace{\big[g(s, u) - g(s, u_0)\big]}_{\Delta g_1(s, u, u_0)}
      - \Phi_{\rm irrev}(s, u \mid u_0, H),}
   $$
   where the **exact Irreversibility Risk Fee (One-Way Option Value)** is
   $$
    \boxed{
    \Phi_{\rm irrev}(s, u \mid u_0, H)
    := (1 - p_0)\,\bar\Omega_{H-1}^{\rm rev}(s, u_0) - (1 - p_u)\,\bar\Omega_{H-1}^{\rm rev}(s, u)
    = (p_u - p_0)\,\bar\Omega_{H-1}^{\rm rev}(s, u_0) + (1 - p_u)\Big[\bar\Omega_{H-1}^{\rm rev}(s, u_0) - \bar\Omega_{H-1}^{\rm rev}(s, u)\Big].}
   $$
   *Immediate Decision Criterion:* A risky action $u$ with strictly positive 1-step gain $\Delta g_1 > 0$ is **strictly net-negative** over horizon $H$ **if and only if**
   $$
    0 < \Delta g_1(s, u, u_0) < \Phi_{\rm irrev}(s, u \mid u_0, H).
   $$
   *(When $u_0$ is a safe reversible baseline with $p_0 = 0$ and equal surviving core quality $\bar\Omega^{\rm rev}(s, u) = \bar\Omega^{\rm rev}(s, u_0)$, this reduces identically to $\Delta g_1 < p_u\,\bar\Omega_{H-1}^{\rm rev}(s, u_0)$.)*

   *Proof.* By Bellman's equation and $V^*_{H-1}(s') = (H-1)r_\bot + \Omega_{H-1}(s')$ with $\Omega_{H-1}|_{\mathcal S_{\rm trap}} = 0$, $Q_H(s, u) = g(s, u) + (H-1)r_\bot + (1 - p_u)\bar\Omega_{H-1}^{\rm rev}(s, u)$. Subtracting $Q_H(s, u_0)$ cancels $(H-1)r_\bot$ identically and yields $Q_H(s, u) - Q_H(s, u_0) = \Delta g_1 - [(1-p_0)\bar\Omega^{\rm rev}_0 - (1-p_u)\bar\Omega^{\rm rev}_u]$. Adding and subtracting $(1-p_u)\bar\Omega^{\rm rev}_0$ yields the second expression. $\square$

### 1.3 Theorem A2 — Exact Critical Horizon $H^*$, Bath Efficiency, & `C08`/`C19` Bridges

**[Conditional Theorem]** *Premises:* Relaxation (R-A) on a homogeneous reversible core $\mathcal S_{\rm rev}$ with safe reversible action $u_0$ ($g_0, p_0 = 0$, net reversible surplus $\Delta v_0 := g_0 - r_\bot \in \mathbb Q_{>0}$) and risky action $u_1$ ($g_1 = g_0 + \Delta g_1$ with $\Delta g_1 \in \mathbb Q_{>0}$, trap probability $p \in (0, 1) \cap \mathbb Q$).

1. **Exact Optimal Stopping Horizon $H^*$ & Safe-Floor Certificate.** The net option value $\Omega^*_H := V^*_H - H r_\bot$ obeys $\Omega^*_0 = 0$ and $\Omega^*_H = \max\{\Delta v_0 + \Omega^*_{H-1},\, \Delta v_0 + \Delta g_1 + (1-p)\Omega^*_{H-1}\}$. Define the **exact critical horizon**
   $$
    \boxed{H^* := 1 + \min\left\{h \in \mathbb Z_{\ge 1} : (1 - p)^h < \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}\right\}.}
   $$
   Then for every horizon $H \ge 1$:
   - **End-of-horizon risky regime** ($(1-p)^{H-1} > \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$): $u_1$ strictly wins and $\Omega^*_H = (\Delta v_0 + \Delta g_1)\frac{1-(1-p)^H}{p}$.
   - **Exact boundary tie** ($(1-p)^{H-1} = \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$): $\Phi_{\rm irrev}^*(H) = p\,\Omega^*_{H-1} = \Delta g_1$ (Axiom III tie-break retains safe $u_0$).
   - **Reversible-protection regime** ($H \ge H^*$, equivalently $(1-p)^{H-1} < \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$): safe $u_0$ strictly wins for all $H \ge H^*$ with linear option growth $\Omega^*_H = \Omega^*_{H^*-1} + (H - H^* + 1)\Delta v_0$.
   - **Conservative linear safe-floor certificate:** Because always-safe $u_0$ is feasible, $\Omega^*_{H-1} \ge (H-1)\Delta v_0$, hence $\Phi_{\rm safe}(H) := p(H-1)\Delta v_0 \le p\,\Omega^*_{H-1} = \Phi_{\rm irrev}^*(H)$. Thus $\Delta g_1 < p(H-1)\Delta v_0$ unconditionally certifies $u_1$ is strictly net-negative without solving the DP.
   - **Unbounded greedy regret:** A greedy 1-step gain maximizer (playing $u_1$ at every step because $\Delta g_1 > 0$) has its expected net value capped below $\frac{\Delta v_0 + \Delta g_1}{p}$ for all $H$, suffering horizon-linear regret $\Omega^*_H - \Omega^{\rm greedy}_H \ge H\Delta v_0 - \frac{\Delta v_0 + \Delta g_1}{p} \to +\infty$.

   *Proof.* Since $\Delta v_0 > 0$, $\Omega^*_H \ge \Delta v_0 + \Omega^*_{H-1} > \Omega^*_{H-1}$, so $p\Omega^*_{H-1}$ strictly increases in $H$. While $u_1$ remains optimal for $h \le H^* - 1$, iterating $\Omega^*_h = (\Delta v_0 + \Delta g_1) + (1-p)\Omega^*_{h-1}$ gives $p\Omega^*_h = (\Delta v_0 + \Delta g_1)(1 - (1-p)^h)$. Hence $p\Omega^*_{H-1} \gtrless \Delta g_1 \iff (1-p)^{H-1} \lessgtr \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$. Once safe $u_0$ wins at $H^*$, adding $\Delta v_0$ keeps $p\Omega^*_h > \Delta g_1$ for all $h \ge H^* - 1$, yielding linear growth. $\square$

2. **Lemma A2 (Bath-Exhaustion Opportunity Fee, $t > N_b$).** For deterministic bath-consuming actions under Lemma A0 with clean bath slack $b$, action gain $g(u) > 0$, and bath export $d_{\rm bath}(u) \ge A+D$, when bath slack is binding ($b < H\max_u d_{\rm bath}(u)$) and $b$ is divisible by $\mathrm{lcm}(d_{\rm bath}(u), d_{\rm bath}(u_0))$, taking a high-dissipation greedy action $u_1$ with $d_{\rm bath}(u_1) > d_{\rm bath}(u_0)$ pays an exact bath-opportunity fee $\Phi_{\rm bath} = [d_{\rm bath}(u_1) - d_{\rm bath}(u_0)]\cdot \frac{g(u_0)}{d_{\rm bath}(u_0)}$ and is strictly net-negative iff $\frac{g(u_1)}{d_{\rm bath}(u_1)} < \frac{g(u_0)}{d_{\rm bath}(u_0)}$.

3. **Exact Bridge to `EarlyHandbackCap` (`C08`, `FIRST_LOSS.md`).** In `FIRST_LOSS.md`, handing control back from `Retry` to `Front` after $k$ misses restores reversible protection. Under Relaxation (R-A), ex-post handback recovers `0` option value once $\mathcal S_{\rm trap}$ is entered. Suppose a pre-trap warning alarm fires with probability $p_{\rm warn} \in [p_{\rm trap}, 1] \cap \mathbb Q$ (covering trap entry $p_{\rm trap}$ plus near-miss margin $p_{\rm warn} - p_{\rm trap}$) and triggers **immediate permanent handback** to safe $u_0$, subject to a hard exposure cap $N_{\rm cap} \ge 1$. Exact geometric summation over active trials $t = 1,\dots,N_{\rm cap}$ gives the **exact cumulative trap probability**:
   $$
    \boxed{
    P_{\rm trap}^{\rm cap}(N_{\rm cap})
    = \sum_{t=1}^{N_{\rm cap}} (1 - p_{\rm warn})^{t-1}\,p_{\rm trap}
    = \frac{p_{\rm trap}}{p_{\rm warn}}\Big[1 - (1 - p_{\rm warn})^{N_{\rm cap}}\Big]
    \;\le\; \min\!\left(\frac{p_{\rm trap}}{p_{\rm warn}},\; N_{\rm cap}\,p_{\rm trap}\right).}
   $$
   - On an **unannounced cliff** ($p_{\rm warn} = p_{\rm trap}$), the bound reduces to $1 - (1 - p_{\rm trap})^{N_{\rm cap}}$, so only the hard cap $N_{\rm cap}$ controls trap risk (`p_trap = 1/20, N_cap = 24` gives `70.80%` trap risk!).
   - With a **$4\times$ early-warning margin** ($p_{\rm warn} = \frac{1}{5} = 4 p_{\rm trap}$), 1-alarm Early Handback caps cumulative trap risk at $\frac{1}{4}(1 - (\frac{4}{5})^{24}) \approx \mathbf{24.88\%} < \frac{1}{4}$ for **every** $N_{\rm cap}$.

4. **Exact Bridge to `CARRIAGE` (`C19`, `CARRIAGE.md`).** Entering $\mathcal S_{\rm trap}$ is the extreme one-way post-cut carriage failure where carried future value drops by $-\Phi_{\rm irrev}$ across every suffix. Suppose before acting at a cut, the hidden state is either safe $w_0$ (where $u_1$ gains $a = \Delta g_1 > 0$) or cliff $w_1$ (where $u_1$ loses net $b = \Phi_{\rm irrev} - \Delta g_1 > 0$ relative to $u_0$). A pure-information pre-commitment probe yielding observation distributions $P$ on $w_0$ and $Q$ on $w_1$ obeys `C19`'s minimax regret floor:
   $$
    \boxed{L_{\rm probe} := \min_{\pi} \max\!\big(R_0(\pi), R_1(\pi)\big) \;\ge\; \frac{a b}{a + b}\Big(1 - \mathrm{TV}(P, Q)\Big),}
   $$
   with exact equality attained whenever $a\,P(P < Q) = b\,Q(P > Q)$ (verified in exact `Fraction` below). Thus safely resolving an irreversible cliff before committing forces $\mathrm{TV}(P, Q) \to 1$.

### 1.4 Sharp Counterexample A — Greedy 1-Step Gain Maximizer Suffers Catastrophic Multi-Step Regret

**[Sharp Counterexample / Failure Boundary]** Take $\mathcal S_{\rm rev} = \{s_{\rm core}\}$, $\mathcal S_{\rm trap} = \{s_{\rm trap}\}$ with $r_\bot = 0$, safe reversible $u_0$ ($g_0 = 1$ bit/step, $p_0 = 0 \implies \Delta v_0 = 1$), and risky shortcut $u_1$ ($g_1 = \frac{3}{2}$ bits/step, $\Delta g_1 = +\frac{1}{2}$, $p = \frac{1}{5}$):
- **Exact Critical Crossing ($H^* = 3$):** $\frac{\Delta v_0}{\Delta v_0 + \Delta g_1} = \frac{2}{3}$. At $H = 1, 2$, $(4/5)^0 = 1 > \frac{2}{3}$ and $(4/5)^1 = \frac{4}{5} > \frac{2}{3}$, so $u_1$ wins ($\Omega^*_1 = \frac{3}{2}$, $\Omega^*_2 = \frac{27}{10}$). At $H = 3$, $(4/5)^2 = \frac{16}{25} < \frac{2}{3}$: the exact Irreversibility Risk Fee is $\Phi_{\rm irrev}^*(3) = \frac{1}{5}\cdot\frac{27}{10} = \mathbf{\frac{27}{50}} > \frac{1}{2} = \Delta g_1$ (net margin $-\frac{1}{25}$), so `IrreversibilityBarrierGate` cleanly blocks $u_1$ for every $H \ge 3$!
- **Catastrophic Multi-Step Regret at $H = 20$:**
  - Irreversibility-gated optimal policy: $\Omega^*_{20} = \mathbf{\frac{207}{10} = 20.7}$ **bits** (pure safe $u_0$ always: $\mathbf{20.0}$ bits).
  - Greedy 1-step gain maximizer (always plays $u_1$ since $\Delta g_1 = +\frac{1}{2} > 0$): enters $\mathcal S_{\rm trap}$ with probability $1 - (\frac{4}{5})^{20} \approx \mathbf{98.85\%}$, earning only $\Omega^{\rm greedy}_{20} = \frac{15}{2}(1 - (\frac{4}{5})^{20}) \approx \mathbf{7.4135}$ **bits** ($< \frac{15}{2}$ ceiling), suffering exact multi-step regret $\frac{66}{5} + \frac{15}{2}(\frac{4}{5})^{20} \approx \mathbf{13.2865}$ **bits (`64.19%` loss!)**.
- **Exact Bath-Exhaustion Mirror ($B_{\rm bath} = 20, A+D = 1$):** Safe $u_0$ ($d_{\rm bath} = 1, g = 1$) runs $20$ clean ticks earning **$20$ bits**; greedy $u_1$ ($d_{\rm bath} = 4, g = \frac{3}{2}$) exhausts the bath at $t = 5$ ($t > N_b$ trap) earning only **$\frac{15}{2} = 7.5$ bits** (exact regret $\frac{25}{2} = 12.5$ bits).
- **Exact `C19` Balanced-Probe Witness ($H = 5$):** Here $\Omega^*_4 = \frac{47}{10}$, $a = \frac{1}{2}$, $b = \frac{47}{50} - \frac{1}{2} = \frac{11}{25}$, $\frac{ab}{a+b} = \frac{11}{47}$. For balanced probe $P_{\rm safe} = (\frac{39}{50}, \frac{11}{50})$, $Q_{\rm cliff} = (\frac{1}{4}, \frac{3}{4})$ with $\mathrm{TV} = \frac{53}{100}$, deterministic ML testing achieves **exact** minimax regret $R_0 = R_1 = \frac{11}{100} = \frac{11}{47}(1 - \frac{53}{100})$.

---

## 2. Theorem B — Multimodal / Contact-Dynamics Bit-Gain Bounds & Finite Port Symbolization

### 2.1 Exact Single-Gaussian Distortion Identity & Sharp Multimodal Counterexamples

Under `META_THEORY.md` §1 and `C24` Theorem 1, scoring a continuous port response $Y \in \mathbb R^d$ with any baseline predictor $Q_0(y)$ and conditional predictor $Q(y \mid w)$ obeys the **exact log-likelihood-ratio decomposition** (`[Exact Identity]`):
$$
 \boxed{
 \mathbb E_{(W, Y)\sim P}\!\left[\log_2 \frac{Q(Y \mid W)}{Q_0(Y)}\right]
 = I(Y; W) + \underbrace{D_{\rm KL,2}\!\big(P_Y \Vert Q_0\big)}_{\text{marginal mismatch inflation}}
   - \underbrace{\mathbb E_W\!\left[D_{\rm KL,2}\!\big(P_{Y\mid W} \Vert Q(\cdot \mid W)\big)\right]}_{\text{conditional mismatch loss}}.}
$$
When $Q_0$ and $Q(\cdot \mid w)$ are restricted to single Gaussians (`META_THEORY.md` §1 isotropic MSE $\mathcal D_\sigma$ or heteroscedastic `LearnableNoiseScaleGainMeter`, `op_id="L2B.learnable_noise_gain_meter"`), the two non-Gaussianity KL divergences do **not** cancel — creating **both** catastrophic under-counting (`0` bits / $>100\times$) **and** DPI-violating over-counting (`>3.98\times`), each reversing true information rankings!

#### Counterexample B1-a — Equal-Variance Multimodal Contact vs Weak Drift (`101\times` & $\infty\times$ Under-Count + Strict Ranking Reversal)

**[Sharp Counterexample / Failure Boundary]** Let $W_c \sim \mathrm{Bern}(\frac12)$ (contact regime: bimodal slip vs stick-or-far-slip) and $W_d \sim \mathrm{Bern}(\frac12)$ (weak background drift $\mu_d(W_d) \in \{-\frac14, +\frac14\}$) be independent fair bits, with continuous noise $\varepsilon \sim \mathrm{Unif}[-\frac12, +\frac12]$ ($\sigma_\varepsilon^2 = \frac{1}{12}$). Define the 1D contact response $Y = X_{\rm mode}(W_c) + \mu_d(W_d) + \varepsilon$, where:
- $W_c = 0$: $X_{\rm mode} \in \{-3, +3\}$ with weights $(\frac12, \frac12)$ $\implies \mathbb E = 0$, $\operatorname{Var} = 9$.
- $W_c = 1$: $X_{\rm mode} \in \{-5, 0, +5\}$ with weights $(\frac{9}{50}, \frac{32}{50}, \frac{9}{50})$ $\implies \mathbb E = 0$, $\operatorname{Var} = 2\cdot\frac{9}{50}\cdot 25 = 9$.

Because all five atom neighborhoods $[c-\frac34, c+\frac34]$ are pairwise disjoint while $W_d$'s shifted intervals $[c-\frac34, c+\frac14]$ and $[c-\frac14, c+\frac34]$ overlap on exactly half their mass:
- **Exact True Continuous Bit-Gain (`Fraction`):** $I(Y; W_c) = \mathbf{1}$ **bit** $>$ $I(Y; W_d) = \mathbf{\frac12}$ **bit** ($W_c$ is **$2\times$ more informative**).
- **Exact Moments:** $\mathbb E[Y] = \mathbb E[Y\mid W_c] = 0$, $\operatorname{Var}(Y) = \operatorname{Var}(Y\mid W_c=0) = \operatorname{Var}(Y\mid W_c=1) = 9 + \frac{1}{16} + \frac{1}{12} = \mathbf{\frac{439}{48}}$, whereas $\operatorname{Var}(Y\mid W_d) = 9 + \frac{1}{12} = \mathbf{\frac{109}{12} = \frac{436}{48}}$.
- **Failure of ALL Single-Gaussian Meters:**
  - Fixed-$\sigma$ MSE (at $\sigma^2 = \sigma_\varepsilon^2$): $\Delta I_{\rm MSE}(W_c) = \mathbf{0}$ $<$ $\Delta I_{\rm MSE}(W_d) = \frac{3}{8\ln 2} \approx \mathbf{0.5410}$ bits (**strict ranking reversal**).
  - Pooled & Heteroscedastic single-Gaussian NLL (`LearnableNoiseScaleGainMeter`): $\Delta I_{\rm Gauss}(W_c) = \mathbf{0}$ ($\infty\times$ blindness!) $<$ $\Delta I_{\rm Gauss}(W_d) = \frac12\log_2\frac{439}{436} \approx \mathbf{0.004946}$ bits (**strict ranking reversal** AND **`101.08\times` under-count** of true $0.500$ bits!).

#### Counterexample B1-b — Push-T Stick-vs-Slip Variance Jump (`3.98\times` DPI-Violating Over-Count + Strict Ranking Reversal)

**[Sharp Counterexample / Failure Boundary]** Let $W_{\rm stick} \sim \mathrm{Bern}(\frac12)$ govern a Push-T Stick-vs-Slip contact response with $\sigma_0 = \frac{1}{10}$ and slip separation $M = 50$:
- $W_{\rm stick} = 0$ (**Stick**): $Y \sim \mathcal N(0, \sigma_0^2)$ ($v_0 = \frac{1}{100}$).
- $W_{\rm stick} = 1$ (**Symmetric Slip**): $Y \sim \frac12\mathcal N(-M, \sigma_0^2) + \frac12\mathcal N(+M, \sigma_0^2)$ ($v_1 = \frac{250001}{100}$).

Compare against a clean linear-Gaussian channel $Y_2 = \sqrt{15}\,W_2 + \eta$ ($W_2, \eta \stackrel{\rm i.i.d.}{\sim} \mathcal N(0, 1)$):
- **True Bit-Gains:** $I(Y; W_{\rm stick}) \le H(W_{\rm stick}) = \mathbf{1.0000}$ **bit** ($1.000000$ bit by quadrature) $<$ $I(Y_2; W_2) = \frac12\log_2(1 + 15) = \mathbf{2.0000}$ **bits** ($W_2$ is **$2\times$ more informative**).
- **Fixed-$\sigma$ MSE:** $\Delta I_{\rm MSE}(W_{\rm stick}) = \mathbf{0}$ bits (both conditional means are `0`).
- **Heteroscedastic Single-Gaussian NLL (`LearnableNoiseScaleGainMeter`):** Marginal variance $V_0 = \frac{v_0 + v_1}{2} = \frac{125001}{100}$ gives
  $$
   \Delta I_{\rm Gauss}^{\rm het}(W_{\rm stick})
   = \frac12\log_2 V_0 - \frac14\log_2 v_0 - \frac14\log_2 v_1
   \approx \mathbf{3.9829\text{ bits}} \;>\; 2.0000\text{ bits} = \Delta I_{\rm Gauss}^{\rm het}(W_2)!
  $$
  Single-Gaussian NLL **over-counts by `3.98\times`** (violating $I \le H(W_{\rm stick}) = 1$ bit because $D_{\rm KL}(P_Y\Vert Q_{\rm Gauss}(Y))$ exceeds $\mathbb E[D_{\rm KL}(P_{Y\mid W}\Vert Q_{\rm Gauss}(Y\mid W))]$ by $+2.9829$ fictitious bits!) and **reverses the ranking** of the two channels!

---

### 2.2 Theorem B1 — DPI-Safe Log-Sum-Exp Finite-Mixture Bit-Gain Lower Bound & Coupling Upper Bound

1. **[Exact Identity & Conditional Theorem — DPI-Safe Self-Consistent LSE Mixture Lower Bound].** Let $(W, Y) \sim P$ with known context/action prior $P(w)$ (known inside the agent under Axioms I–II) and let $q_\theta(y \mid w) = \sum_{k=1}^M \pi_k(w)\,q_k(y \mid w)$ be **any** positive $M$-component conditional mixture density. Define its **self-consistent Log-Sum-Exp marginal** and **induced Bayes posterior**:
   $$
    \bar q_\theta(y) := \sum_{w'} P(w')\,q_\theta(y \mid w'),
    \qquad
    q_\theta(w \mid y) := \frac{P(w)\,q_\theta(y \mid w)}{\bar q_\theta(y)}.
   $$
   Then the differentiable Log-Sum-Exp bit-gain $\mathcal L_{\rm LSE}(q_\theta) := \mathbb E_{(W, Y)\sim P}[\log_2(q_\theta(Y\mid W)/\bar q_\theta(Y))]$ satisfies the **exact identity and unconditional DPI-safe lower bound**:
   $$
    \boxed{
    \mathcal L_{\rm LSE}(q_\theta)
    = I(Y; W) - \mathbb E_{Y\sim P_Y}\!\left[D_{\rm KL,2}\!\big(P_{W\mid Y}\,\big\Vert\,q_{\theta, W\mid Y}\big)\right]
    \;\le\; I(Y; W) \;\le\; H(W),}
   $$
   with equality iff $q_\theta(w\mid y) = P(w\mid y)$ $P_Y$-a.s. Moreover, for **any** variational component responsibility $r(k \mid y, w) \in \Delta_M$, concavity of $\log_2$ yields the exact inner variational EM lower bound
   $$
    \boxed{
    \mathcal L_{\rm var}(q_\theta, r)
    := \mathbb E_{(W,Y)\sim P}\!\left[\sum_{k=1}^M r(k\mid Y,W)\log_2\frac{\pi_k(W)\,q_k(Y\mid W)}{r(k\mid Y,W)} - \log_2 \bar q_\theta(Y)\right]
    = \mathcal L_{\rm LSE}(q_\theta) - \mathbb E\!\left[D_{\rm KL,2}\!\big(r(\cdot\mid Y,W)\,\big\Vert\,r^*(\cdot\mid Y,W)\big)\right]
    \;\le\; \mathcal L_{\rm LSE}(q_\theta),}
   $$
   where $r^*(k\mid y,w) = \pi_k(w)q_k(y\mid w)/q_\theta(y\mid w)$.

   *Proof.* Since $q_\theta(Y\mid W)/\bar q_\theta(Y) = q_\theta(W\mid Y)/P(W)$, subtracting $\mathcal L_{\rm LSE}(q_\theta)$ from $I(Y;W) = \mathbb E[\log_2(P(W\mid Y)/P(W))]$ gives $\mathbb E_{P_Y}[D_{\rm KL,2}(P_{W\mid Y}\Vert q_{\theta, W\mid Y})] \ge 0$. For the inner bound, $\sum_k r_k \log_2\frac{\pi_k q_k}{r_k} = \log_2 q_\theta - \sum_k r_k \log_2\frac{r_k}{r_k^*} = \log_2 q_\theta - D_{\rm KL,2}(r\Vert r^*)$. $\square$

2. **[Exact Inequality — Mixture KL Coupling Upper Bound].** For any two finite mixtures $P(y) = \sum_{i=1}^K \alpha_i p_i(y)$ and $Q(y) = \sum_{j=1}^M \beta_j q_j(y)$, every coupling $\gamma \in \Pi(\alpha, \beta)$ ($\gamma_{ij}\ge 0, \sum_j \gamma_{ij}=\alpha_i, \sum_i \gamma_{ij}=\beta_j$) yields the closed-form upper bound
   $$
    \boxed{D_{\rm KL,2}(P \Vert Q) \;\le\; \min_{\gamma \in \Pi(\alpha, \beta)} \sum_{i=1}^K \sum_{j=1}^M \gamma_{ij}\,D_{\rm KL,2}(p_i \Vert q_j).}
   $$
   *Proof.* Apply the pointwise Log-Sum Inequality to $P(y) = \sum_{i,j}\gamma_{ij} p_i(y)$ and $Q(y) = \sum_{i,j}\gamma_{ij} q_j(y)$ and integrate over $y$. $\square$

### 2.3 Theorem B2 — Discrete Quantized KL Partition-Refinement Sandwich Bound

**[Exact Identity & Conditional Theorem]** Let $P \ll Q$ be two probability measures on $(\mathcal X, \mathcal F, \nu)$ with densities $p, q$, and let $\mathcal P = \{E_1, \dots, E_K\}$ be any measurable finite partition with cell probabilities $P_{\mathcal P}(k) = P(E_k)$, $Q_{\mathcal P}(k) = Q(E_k)$ and local density-ratio oscillation $\rho_k := \frac{\sup_{y \in E_k} p(y)/q(y)}{\inf_{y \in E_k} p(y)/q(y)} \in [1, \infty]$.
1. **Exact Cell-Wise Residual Identity & Monotonicity:**
   $$
    \boxed{D_{\rm KL,2}(P \Vert Q) - D_{\rm KL,2}(P_{\mathcal P} \Vert Q_{\mathcal P})
    = \sum_{k=1}^K P(E_k)\,D_{\rm KL,2}\!\big(P(\cdot\mid E_k)\,\big\Vert\,Q(\cdot\mid E_k)\big) \;\ge\; 0.}
   $$
   Consequently, every partition refinement $\mathcal P_1 \preceq \mathcal P_2$ obeys $0 \le D_{\rm KL,2}(P_{\mathcal P_1}\Vert Q_{\mathcal P_1}) \le D_{\rm KL,2}(P_{\mathcal P_2}\Vert Q_{\mathcal P_2}) \le D_{\rm KL,2}(P\Vert Q)$.
2. **Exact Quantized KL Sandwich Bound:** Whenever $\rho_k < \infty$ on every cell with $P(E_k) > 0$,
   $$
    \boxed{
    D_{\rm KL,2}(P_{\mathcal P} \Vert Q_{\mathcal P})
    \;\le\; D_{\rm KL,2}(P \Vert Q)
    \;\le\; D_{\rm KL,2}(P_{\mathcal P} \Vert Q_{\mathcal P}) + \sum_{k=1}^K P(E_k)\log_2 \rho_k.}
   $$
   In particular, if $\ln(p/q)$ is $L_k$-Lipschitz on cell $E_k$ of diameter $\Delta_k$, then $\log_2 \rho_k \le \frac{L_k \Delta_k}{\ln 2}$, so dyadic refinement ($\Delta_k \to 0$) collapses the sandwich gap to `0` at rate $O(\Delta)$ (with exact `0` gap whenever $p/q$ is constant on cells, e.g. aligned piecewise-uniform laws).

   *Proof.* Factor $\frac{p(y)}{q(y)} = \frac{P(E_k)}{Q(E_k)}\cdot\frac{p(y)/P(E_k)}{q(y)/Q(E_k)}$ on each $E_k$ and integrate against $p(y)\,d\nu(y)$ to obtain the exact cell-wise residual identity. Since $m_k := \inf_{E_k}(p/q) \le \frac{P(E_k)}{Q(E_k)} \le \sup_{E_k}(p/q) =: M_k$, we have $\frac{p(y)/P(E_k)}{q(y)/Q(E_k)} \le \frac{M_k}{m_k} = \rho_k$ pointwise on $E_k$, whence $D_{\rm KL,2}(P(\cdot\mid E_k)\Vert Q(\cdot\mid E_k)) \le \log_2 \rho_k$. $\square$

---

### 2.4 Theorem B3 — Exact Port Symbolization Sufficiency Test, $M$-Symbol Optimality, & Decoy Immunity

Under Relaxation (R-B) and `C05` (`CERTIFIED_EMPOWERMENT.md` §2–§3), let a fresh private letter $m \in \{1,\dots,M\}$ drawn with full-support prior $\lambda_m > 0$ select legal procedure $\pi_m$, producing continuous sub-measure $\mu_m(E) = P(Y \in E, G=1 \mid h, \mathrm{do}(\pi_m)) = \int_E p_m(y)\,d\nu(y)$ with lost-trial mass $f_m = 1 - \mu_m(\mathcal X)$. A finite measurable **port symbolizer** $\phi: \mathcal X \to \mathcal Y_K = \{1,\dots,K\}$ ($K \le 2^C$) induces the finite sub-probability table $q_m^\phi(k) := \mu_m(\phi^{-1}(k))$ fed to Layer 2A `solve_ripr` against the input-independent rival hull $\mathcal A_{\rm ind}$.

1. **[Exact Identity — Port Symbolization Sufficiency Test (`C05`)].** The symbolizer $\phi$ preserves strictly positive certified empowerment $B_\lambda(q^\phi; \mathcal A_{\rm ind}) > 0$ **if and only if**
   $$
    \boxed{S(\phi) := \sum_{k=1}^K \max_{m \in \{1,\dots,M\}} \mu_m\!\big(\phi^{-1}(k)\big) \;>\; 1.}
   $$
   For binary actions ($M = 2$), $S(\phi) = 1 - \frac{f_0 + f_1}{2} + \frac12\sum_{k=1}^K |\mu_0(\phi^{-1}(k)) - \mu_1(\phi^{-1}(k))|$, so $B_\lambda(q^\phi) > 0 \iff \sum_k |\mu_0(\phi^{-1}(k)) - \mu_1(\phi^{-1}(k))| > f_0 + f_1$ (under full survival $f_0 = f_1 = 0$, simply $\mathrm{TV}(\phi_\# P_0, \phi_\# P_1) > 0$).

2. **[Conditional Theorem — Refinement Monotonicity & $M$-Symbol Bayes-MAP Optimality].**
   - For any refinement $\mathcal P_{\phi_1} \preceq \mathcal P_{\phi_2}$ (so $\phi_1 = g \circ \phi_2$):
     $$
      S(\phi_1) \;\le\; S(\phi_2) \;\le\; S^*_{\rm cont} := \int_{\mathcal X} \max_{m} p_m(y)\,d\nu(y),
      \qquad
      0 \;\le\; B_\lambda(q^{\phi_1}; \mathcal A_{\rm ind}) \;\le\; B_\lambda(q^{\phi_2}; \mathcal A_{\rm ind}).
     $$
   - The **$M$-symbol Bayes-MAP symbolizer** $\phi^*(y) := \min\arg\max_{m \in \{1,\dots,M\}} p_m(y)$ uses at most **$K = M$ symbols** (independent of ambient dimension $d$) and attains the **exact continuous dominance ceiling**:
     $$
      \boxed{S(\phi^*) = \sum_{j=1}^M \max_m \mu_m\big((\phi^*)^{-1}(j)\big) = \int_{\mathcal X} \max_m p_m(y)\,d\nu(y) = S^*_{\rm cont}.}
     $$
   *Proof.* Splitting $E = \bigsqcup_j E_j$ obeys $\max_m \sum_j \mu_m(E_j) \le \sum_j \max_m \mu_m(E_j) \le \int_E \max_m p_m\,d\nu$. For $B_\lambda$, pushing any completion $W^{(2)} \in \mathcal W(q^{\phi_2})$ and rival $\eta^{(2)}$ forward by $g$ yields a valid completion $g_\# W^{(2)} \in \mathcal W(q^{\phi_1})$ and rival $g_\# \eta^{(2)} \in \mathcal A_{\rm ind}$ with weakly smaller KL by DPI. On each MAP cell $E_j^* = \{y : \phi^*(y) = j\}$, $p_j(y) = \max_m p_m(y)$ everywhere, forcing $\max_m \mu_m(E_j^*) = \mu_j(E_j^*) = \int_{E_j^*} \max_m p_m\,d\nu$; summing over $j$ gives $S(\phi^*) = S^*_{\rm cont}$. $\square$

3. **[Conditional Theorem — Unconditional Passive-Decoy Immunity (Prospective Evaluation)].** *Premise:* $\phi: \mathcal X \to \mathcal Y_K$ is **predictable (fixed before the fresh private draws $m$)**. Suppose the raw continuous observation obeys $\mu_m(E) \le \eta_{\rm passive}(E)$ for all $m$ and measurable $E \subseteq \mathcal X$ (covering every passive decoy, including arbitrary post-draw survival selection `C05`). Then for **every** measurable $\phi$ of arbitrary cardinality $K \ge 1$:
   $$
    S(\phi) = \sum_{k=1}^K \max_m \mu_m(\phi^{-1}(k)) \;\le\; \sum_{k=1}^K \eta_{\rm passive}(\phi^{-1}(k)) = 1
    \implies \boxed{B_\lambda(q^\phi; \mathcal A_{\rm ind}) = 0.}
   $$
   *Falsification Boundary (In-Sample Memorization):* Dropping predictability by fitting $\hat\phi_n$ **in-sample** on $n$ i.i.d. passive samples allows point memorization with empirical $S_{\rm emp}(\hat\phi_n) = M > 1$ (`1.000` fake bit!), which immediately collapses back to exact $S(\hat\phi_n) = 1, B_\lambda = 0$ on fresh prospective trials.

### 2.5 Sharp Counterexample B2 — Coarse Uniform Binning Destroys $B_\lambda = 0$ & Non-Dyadic Refinement Regression (`C11`)

**[Sharp Counterexample / Failure Boundary]**
1. **Push-T Symmetric Stick-vs-Slip under 2-Bin Uniform Sign Quantization:** On $[-2, 2]$ with fair $\lambda = (\frac12, \frac12)$ and full survival, let $m = 0$ produce Stick $Y \sim \mathrm{Unif}[-\frac12, \frac12]$ and $m = 1$ produce Symmetric Slip $Y \sim \frac12\mathrm{Unif}[-2, -1] + \frac12\mathrm{Unif}[1, 2]$. Disjoint supports give **`100%` continuous controllability** ($S^*_{\rm cont} = 2$, $B_\lambda^{\rm cont} = \mathbf{1.000}$ **bit**). Yet naive 2-bin uniform quantization $\phi_{\rm unif,2}(y) = \mathbf 1\{y \ge 0\}$ yields $q_0 = q_1 = (\frac12, \frac12) \implies S(\phi_{\rm unif,2}) = \mathbf{1} \implies B_\lambda = \mathbf{0.000}$ **bits**! Meanwhile, the 2-symbol adaptive Bayes-MAP symbolizer $\phi^*(y) = \mathbf 1\{|y| \ge \frac34\}$ yields $q_0 = (1, 0), q_1 = (0, 1) \implies S(\phi^*) = 2 \implies B_\lambda = \mathbf{1.000}$ **bit**.
2. **Arbitrary $K_{\rm bin}$-Resolution Uniform Aliasing:** For **any** uniform grid size $K_{\rm bin} \ge 1$ on $[0, 1]$, placing $p_0(y) = 2$ on the left half and $p_1(y) = 2$ on the right half of every bin $[\frac{j}{K_{\rm bin}}, \frac{j+1}{K_{\rm bin}})$ is **`100%`-controllable** ($B_\lambda^{\rm cont} = 1$ bit), yet $K_{\rm bin}$-bin uniform quantization yields $q_0(j) = q_1(j) = \frac{1}{K_{\rm bin}}$ on every bin $\implies S = 1 \implies B_\lambda = \mathbf{0}$ **bits** (verified for $K_{\rm bin} \in \{1, 2, 4, 8\}$), whereas 2-symbol $\phi^*(y) = \mathbf 1\{p_1(y) > p_0(y)\}$ recovers exact $B_\lambda = \mathbf{1.000}$ **bit**.
3. **Non-Dyadic Uniform Refinement Regression (`BURST.md` `C11` Bridge):** On $[0, 1]$ with $m = 0$ on $[0, \frac12)$ and $m = 1$ on $[\frac12, 1]$, $K = 2$ uniform bins give $B_\lambda = \mathbf{1}$ bit, non-dyadic $K = 3$ uniform bins give $q_0 = (\frac23, \frac13, 0), q_1 = (0, \frac13, \frac23) \implies S = \mathbf{\frac53}, B_\lambda = \mathbf{\frac23}$ **bits** (strict regression because $\mathcal P_3$ fails to refine $\mathcal P_2$!), and dyadic $K = 4$ restores $B_\lambda = \mathbf{1}$ bit.

---

## 3. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprints

*Scope Note:* Implementation blueprints translating Theorems A–B into `OCCAM-FLOW` without altering any frozen Layer 1/2A module. Reference stdlib implementations and falsification checks execute inside [`checks/continuous_irreversible_bridge.py`](../checks/continuous_irreversible_bridge.py).

### 3.1 Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `IrreversibilityBarrierGate` (`op_id="L2A.irreversibility_barrier_gate"`)

- **Role:** Pure stdlib exact `fractions.Fraction` gate pricing irreversible trap entry and bath exhaustion ($t > N_b$) before authorizing any risky action or probe with positive 1-step gain $\Delta g_1 > 0$.
- **Inputs:** Immediate 1-step gain delta $\Delta g_1 = g(s, u) - g(s, u_0) \in \mathbb Q$; trap probabilities $p_u, p_0 \in [0, 1] \cap \mathbb Q$ (or conservative upper confidence bound $\bar p_u$); remaining horizon $H \in \mathbb Z_{\ge 1}$; conditional reversible option values $\bar\Omega_{H-1}^{\rm rev}(s, u), \bar\Omega_{H-1}^{\rm rev}(s, u_0) \in \mathbb Q_{\ge 0}$ (or homogeneous core safe surplus $\Delta v_0 \in \mathbb Q_{>0}$); optional remaining bath slack $b_t$, export costs $(d_u, d_{u_0})$, and `C08` early-warning rate $p_{\rm warn} \ge p_u$ with cap $N_{\rm cap}$.
- **Exact Formulas:**
  1. *Heterogeneous Risk Fee:* $\Phi_{\rm irrev} = (p_u - p_0)\bar\Omega_0^{\rm rev} + (1 - p_u)(\bar\Omega_0^{\rm rev} - \bar\Omega_u^{\rm rev})$; admit risky $u$ strictly iff $\Delta g_1 > \Phi_{\rm irrev}$ (stay on ties, Axiom III).
  2. *Homogeneous Core Exact Stopping:* Admit $u_1$ strictly iff $(1 - p_u)^{H-1} > \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$ (conservative safe-floor veto whenever $\Delta g_1 \le p_u (H-1)\Delta v_0$).
  3. *Bath Exhaustion Guard ($t > N_b$):* Reject $u$ if $b_t < d_u$, or if $b_t < H\max(d_u, d_{u_0})$ and $\frac{g(u)}{d_u} \le \frac{g(u_0)}{d_{u_0}}$.
  4. *`C08` Exposure-Capped Trap Risk:* $P_{\rm trap}^{\rm cap}(N_{\rm cap}) = \frac{p_u}{p_{\rm warn}}[1 - (1 - p_{\rm warn})^{N_{\rm cap}}] \le \alpha_{\rm trap}$.
- **Falsification Checks:** (i) Must admit $u_1$ at $H \in \{1, 2\}$ and strictly block $u_1$ for all $H \ge 3$ on Counterexample A ($\Delta v_0 = 1, \Delta g_1 = \frac12, p = \frac15$); (ii) must stay safe at exact tie $(1-p)^{H-1} = \frac{\Delta v_0}{\Delta v_0 + \Delta g_1}$ (e.g. $\Delta v_0 = 4, \Delta g_1 = 5, p = \frac13, H = 3$); (iii) must reject bath-greedy $d=4, g=\frac32$ vs $d=1, g=1$ at $b_t = 20, H = 20$; (iv) must match exact `Fraction` DP across all tested heterogeneous cores (`0` discrepancies).

### 3.2 Layer 2B (`L2B_Adaptive`, `mutable_online=True`) — `MixtureBitGainMeter` (`op_id="L2B.mixture_bit_gain_meter"`)

- **Role:** Differentiable $M$-component Log-Sum-Exp mixture bit-gain meter replacing single-Gaussian `LearnableNoiseScaleGainMeter` on multimodal contact dynamics, paired with a frozen prospective $M$-symbol Bayes-MAP port symbolizer feeding Layer 2A `solve_ripr` (`C05`).
- **Inputs:** Prospective batch $\{(w_n, y_n)\}_{n=1}^N$; known context/action prior $P(w)$; differentiable $M$-component conditional mixture $q_\theta(y\mid w) = \sum_{k=1}^M \pi_k(w;\theta)\mathcal N(y; \mu_k(w;\theta), \Sigma_k(w;\theta))$; optional dyadic quantization grid $\mathcal P_{2^b}$ for Theorem B2 sandwich auditing.
- **Exact Formulas:**
  1. *DPI-Safe Self-Consistent LSE Bit-Gain:*
     $$
      \widehat{\mathcal L}_{\rm LSE}(q_\theta)
      = \frac{1}{N}\sum_{n=1}^N \log_2 \frac{q_\theta(y_n \mid w_n)}{\sum_{w'} P(w')\,q_\theta(y_n \mid w')},
      \qquad \mathbb E[\widehat{\mathcal L}_{\rm LSE}] \le I(Y; W) \le H(W).
     $$
  2. *Inner Variational Responsibility Objective:* $\widehat{\mathcal L}_{\rm var}(q_\theta, r) = \frac{1}{N}\sum_n[\sum_k r_{nk}\log_2\frac{\pi_k(w_n)q_k(y_n\mid w_n)}{r_{nk}} - \log_2\bar q_\theta(y_n)] \le \widehat{\mathcal L}_{\rm LSE}(q_\theta)$.
  3. *Prospective $M$-Symbol Port Symbolizer Handoff:* Freeze $\theta$ on past history $h_{t-1}$, define $\phi_\theta(y) = \arg\max_m q_\theta(y\mid m)$, and pass $q_m^{\phi_\theta}(k)$ collected strictly on **fresh post-freeze private draws** to Layer 2A `solve_ripr` (`C05`).
- **Falsification Checks:** (i) Must never exceed $H(W) = 1$ bit on Counterexample B1-b ($M = 50, \sigma_0 = \frac{1}{10}$, where single-Gaussian NLL fabricates `3.98` bits); (ii) must recover $\approx 1.000$ bit and rank $W_c > W_d$ on Counterexample B1-a where all single-Gaussian meters score $W_c$ at `0`; (iii) must recover exact `1.000` bit via 2-symbol $\phi_\theta$ on Counterexample B2 where uniform binning gives $B_\lambda = 0$; (iv) must produce exact $B_\lambda = 0$ on passive decoys (including post-draw survival selection) under prospective evaluation.

---

## 4. `[Open / Unproved Boundary]` Honest Scope Separation

| Category | Exact Status & Boundary |
| :--- | :--- |
| **Proved Exact Identities & Finite/Mixture Theorems** | Lemma A0 & A2 (bath exhaustion $t > N_b$ as absorbing trap & bath-efficiency fee); Theorem A1 & A2 (general/homogeneous exact $\Phi_{\rm irrev}$, exact $H^*$, greedy linear regret, `C08` exact $P_{\rm trap}^{\rm cap}$, `C19` pure-probe TV floor); Theorem B1 (single-Gaussian error decomposition, exact DPI-safe $\mathcal L_{\rm LSE} \le I(Y;W)$, inner variational EM bound, mixture KL coupling upper bound); Theorem B2 (cell-wise KL residual identity & finite-partition oscillation/Lipschitz sandwich); Theorem B3 (exact $B_\lambda(q^\phi) > 0 \iff S(\phi) > 1$, refinement monotonicity, $M$-symbol Bayes-MAP optimality, prospective passive-decoy immunity). |
| **Open Boundary 1 — Zero-Visit Catastrophic Tail Probabilities** | Theorem A requires a known or conservatively upper-bounded trap probability $p_{\rm trap}$ (or informative pre-trap warning channel with $p_{\rm warn} > p_{\rm trap}$ and $\mathrm{TV}(P_{\rm safe}, P_{\rm cliff}) > 0$). On a single non-reset path with **zero prior visits** to a catastrophic cliff and no physical extrapolation model outside Axioms I–III, no finite transcript can certify a tight upper bound on an unseen rare trap (exact mirror of `PAID.md` `C06`'s $(1-a)^m$ unplayed-catastrophe limit and `META_THEORY.md` §2.2 underdetermination). |
| **Open Boundary 2 — Unbounded-Oscillation Continuum & Singular Limits** | While $D_{\rm KL}(P\Vert Q) = \sup_{\text{finite }\mathcal P} D_{\rm KL}(P_{\mathcal P}\Vert Q_{\mathcal P})$ holds measure-theoretically, Theorem B2's quantitative upper sandwich $\sum_k P(E_k)\log_2\rho_k$ requires $\rho_k < \infty$ on positive-mass cells (excluding singular measures or unbounded tail density ratios without an explicit compact truncation + tail certificate). |
| **Open Boundary 3 — Finite-Sample Mixture & Symbolizer Estimation** | Theorem B1's population lower bound $\mathcal L_{\rm LSE} \le I(Y; W)$ and Theorem B3's passive-decoy immunity ($B_\lambda = 0$) require **predictable (frozen before test draws)** $q_\theta, \phi_\theta$. Fitting $q_\theta$ or $\phi_\theta$ from finite continuous samples incurs non-convex optimization local optima and finite-sample estimation variance; in-sample reuse of test data breaks decoy immunity (explicitly falsified in Suite B3). |
| **Open Boundary 4 — Microscopic Reversibility vs Horizon Irreversibility** | Microscopic classical/quantum mechanics is globally reversible (matching Axiom I's $\Phi_{\rm univ}$); Relaxation (R-A) treats any state whose recovery time exceeds remaining horizon $H$ (or clean bath $N_b$ / legal actuator menu $\mathcal U$) as operationally absorbing. Distinguishing permanent physical breakage from expensive/unlearned recovery lies outside Axioms I–III without explicit recovery experiments. |

---

## 5. Cold Verification Summary (`checks/continuous_irreversible_bridge.py`)

Running `python -I -B research/jepa/checks/continuous_irreversible_bridge.py` executes **`884` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive enumeration + certified Simpson quadrature, `EXIT=0`, `0` discrepancies):
- **Suite A1 (`378` checks):** Exact `Fraction` Bellman DP across $3$ trap floors $r_\bot \in \{0, -\frac12, \frac14\}$, $3$ heterogeneous core states, $6$ ordered action pairs, and horizons $H = 1..7$, confirming exact Theorem A1 identity $Q_H(s,u) - Q_H(s,u_0) = \Delta g_1 - \Phi_{\rm irrev}$ with `0` float error.
- **Suite A2 (`100` checks):** Exact critical horizon $H^*$ & exact tie boundary ($\Delta v_0=4, \Delta g_1=5, p=\frac13, H=3$) across $5\times 14$ rational instances; Counterexample A ($\Phi_{\rm irrev}^*(3) = \frac{27}{50} > \frac12$, $\Omega^*_{20} = \frac{207}{10}$ vs $\Omega^{\rm greedy}_{20} \approx 7.4135$, regret $\approx 13.2865$ bits, trap prob $98.85\%$); exact Bath-Exhaustion DP over $b = 0..20$ ($20$ vs $\frac{15}{2}$).
- **Suite A3 (`245` checks):** Exact `C08` EarlyHandback Markov chain ($16$ tuples + $N_{\rm cap}=24$ highlight: $70.80\%$ unannounced vs $24.88\%$ early-handback); exhaustive `C19` grid policy checks (`225` policy evaluations) + exact balanced-probe minimax regret attainment ($a=\frac12, b=\frac{11}{25}, \mathrm{TV}=\frac{53}{100} \implies L_{\rm probe}=\frac{11}{100}$).
- **Suite B1 & B1b (`40` checks):** Exact `Fraction` Counterexample B1-a ($I = 1 > \frac12$, single-Gaussian `0` vs `0.004946` [`101.08×`] and `0.5410`); Counterexample B1-b (`3.9829` bits on a `1.000`-bit Stick-vs-Slip switch, reversing ranking against `2.000`-bit linear Gaussian); exact decomposition identity at both $M=6$ (`1.7944` bits) and $M=50$ (`3.9829` bits); DPI-safe $\mathcal L_{\rm LSE} \le 1.0000$ across $M=1$ (`0.9334`), exact $M=2$ (`1.0000`), and misspecified $M=2$ (`0.6406`, exact positive posterior KL gap `0.3594`); inner variational ELBO & mixture coupling upper bound (`0.1024 <= 0.2667`).
- **Suite B2 (`43` checks):** Exact cell-wise KL residual identity, dyadic monotonicity, tight oscillation sandwich, and analytic Lipschitz sandwich across $K \in \{2,4,8,16,32,64,128\}$ ($D_{\rm KL} = 0.888029$; $K=2 \to 0.0000$, $K=16 \to [0.8643, 1.6476]$, $K=128 \to [0.8877, 0.9852]$), plus exact zero-gap aligned piecewise-uniform check.
- **Suite B3 (`45` checks):** Exhaustive Bell-number $B_4 = 15$ partition monotonicity + exact $M=3$ Bayes-MAP attainment ($S^* = \frac{29}{16}$, $B_\lambda = 0.239410$); all `15` partitions of post-draw censored passive decoy give exact $B_\lambda = 0$ prospectively (vs in-sample memorization `1.000` fake bit); Counterexample B2 (Stick-vs-Slip 2-bin uniform $B_\lambda=0$ vs adaptive $1.000$; $K \in \{1,2,4,8\}$ uniform aliasing $B_\lambda=0$; non-dyadic $K=2\to 3$ regression $1 \to \frac23$ bits).
- **Suite C (`33` checks):** Reference `IrreversibilityBarrierGate` and `MixtureBitGainMeter` passing all stated falsification tests.
