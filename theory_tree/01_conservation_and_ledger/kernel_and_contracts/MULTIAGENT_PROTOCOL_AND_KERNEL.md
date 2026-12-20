# Adversarial Multi-Agent Protocol Stability (`T18`) & Minimal Immutable Anti-Wireheading Kernel (`C29`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) with **zero** hidden axioms or neural assumptions.
> **Cold Verification.** [`checks/multiagent_protocol_and_kernel.py`](../checks/multiagent_protocol_and_kernel.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `1,623` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Certified Empowerment (`C05`)](CERTIFIED_EMPOWERMENT.md) · [One-Path PAID (`C06`)](PAID.md) · [Flow Equivalence & Damping Symmetry Breaking (`C22`, `C23`)](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) · [Theorem Register (`T18`)](THEOREM_REGISTER.md)

## Position in the Theory Tower

| Blind Spot / Open Gap | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Blind Spot #6a · Adaptive opponent behind the cut** | [`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md) (`C05`) & [`PAID.md`](PAID.md) (`C06`) | Replace passive/memoryless null behind the cut by an arbitrary memory-bearing adaptive opponent $O \in \mathcal A_{\rm adapt}$ reading past port history $h_{t-1}$. | A 1-bit reversible opponent defeats naive pooled RIPr (`1.000` fake bit) and predictable PAID (`+11.85` fake gain on $G_{20}\equiv 0$) whenever probes leak past history ($\Lambda_t=2^{D_\infty}>1$), yet **fresh private post-history coins** ($\Lambda_t=1$) preserve exact Ville validity against **every** adaptive opponent. |
| **Blind Spot #6b · Multi-agent protocol stability (`T18`, `C23`)** | [`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) (`C23`) & [`THEOREM_REGISTER.md`](THEOREM_REGISTER.md) (`T18`) | Extend symmetric coupled flows $F_1 \bowtie F_2$ from pure alignment ($\rho=1$) to arbitrary alignment $\rho \in [-1, 1]$ with damping $(b_1, b_2, \Delta b)$ and handshake cost $K_{\rm proto}$. | Exact rational boundaries in $(b_1, b_2, \Delta b, K_{\rm proto}, \rho)$ separate **Perpetual Arms-Race Limit Cycles** ($\tilde b_1<w\land\rho<-\tilde b_2/w$), **Damping-Stabilized Unilateral Adaptation** ($|\rho|\le\tilde b_2/w$), **Cooperative Unilateral** vs **Shared Protocol Convergence** ($|b_1-b_2|\gtrless\Delta b-K_{\rm proto}/(k-K)$), and resolve `T18` (convergence vs $\binom{k}{K}$ non-uniqueness). |
| **Blind Spot #7 · Self-modification wireheading & $\mathcal K_{\min}$** | [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (`C01`, `C04`, `C05`, `C06`) | Allow the agent's internal edit program $\mathcal E_{\rm self}$ to rewrite its own memory, predictors, policies, and meta-layer arbitrarily at every tick. | Making **any single one** of three registers writable — port input $K_{\rm port}$, accountable ledger $K_{\rm ledg}$, or coin/referee $K_{\rm ref}$ — admits a 1-step self-modification achieving `0` apparent loss / `1.000` fake bit with `0` real control; freezing **only** $\mathcal K_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ is **both necessary and sufficient** to preserve Layer 2A soundness under every arbitrary self-modification of $R_{\rm mut}$ (even complete meta-layer apoptosis). |

---

# Part I · Adaptive Opponents Behind the Cut & Multi-Agent Protocol Stability (`T18`, `C23`)

## 1. Theorem 1 — 1-Bit Adaptive Opponent & Adversarial Sequential RIPr / PAID

### 1.1 Exact Reversible 1-Bit Adaptive Opponent Behind the Cut (Axioms I–II)

Consider a finite environment behind the causal port (`C01`, clean bath horizon $T \le N_b$) holding a single dynamic state bit $S_{t-1} \in \{0, 1\}$. On each clean tick $t \in \{1, \dots, T\}$, the boundary permutation $\Phi_\partial^{(g,\hat y)} : \{0,1\}^5 \to \{0,1\}^5$ acting on $(S, U, Z^+, B_{\rm old}, B_{\rm act})$ is built from four elementary reversible CNOT/SWAP gates for **any** boolean update rule $g:\{0,1\}^2\to\{0,1\}$ and **any** output rule $\hat y:\{0,1\}\to\{0,1\}$:
$$
\begin{aligned}
 Z_t &= Z^+ \oplus \hat y(S), & (U_t^-, B_{\rm act}') &= (B_{\rm act}, U), \\
 B_{\rm old}^{\rm mid} &= B_{\rm old} \oplus g(S, B_{\rm act}'), & (S_t, B_{\rm old}') &= (B_{\rm old}^{\rm mid}, S).
\end{aligned}
$$
- **[Exact Identity — Axiom I–II Reversibility & Zero Contemporaneous Control].** Every one of the $16 \times 4 = 64$ maps $\Phi_\partial^{(g,\hat y)}$ is an exact bijection on all $2^5=32$ states. On clean bath ticks ($B_{\rm old}=B_{\rm act}=0$), it realizes $U_t^-=0$, $S_t=g(S_{t-1}, U_t)$, and
  $$
   Y_t = Z_t \oplus Z^+ = \hat y(S_{t-1}),
  $$
  which depends **strictly on $S_{t-1}$ and NOT on current action $U_t$**. Hence for every history $h_{t-1}$ and every choice of $\lambda_t$, the true contemporaneous causal empowerment (`C05`) is identically zero:
  $$
   P(Y_t=y \mid h_{t-1}, S_{t-1}, \mathrm{do}(U_t=0)) = P(Y_t=y \mid h_{t-1}, S_{t-1}, \mathrm{do}(U_t=1)) = \mathbf 1\{y=\hat y(S_{t-1})\}
   \implies B_{\lambda_t}^{\rm true}(h_{t-1}) = 0.
  $$

### 1.2 `[Sharp Counterexample / Failure Boundary]` Breaking Naive IID RIPr (`C05`) & Predictable PAID (`C06`)

Fix the concrete 1-bit adaptive opponent $\mathcal O_{\rm alt}$ with $g(s,u)=1\oplus u$, $\hat y(s)=s$, and $S_0=1$ (predicting alternating moves from the previous action). Despite $B_t^{\rm true}\equiv 0$ identically:

1. **Failure of Naive Pooled / IID RIPr (`C05`) on Deterministic Schedules:** Against an alternating probe $U_t = t \bmod 2$ over any even horizon $T=2k$, $\mathcal O_{\rm alt}$ produces $Y_t = U_t$ on **100%** of ticks ($S_0=1 \Rightarrow Y_1=1=U_1, S_1=0 \Rightarrow Y_2=0=U_2, \dots$).
   - Pooled empirical marginal $\hat\lambda=(\frac12,\frac12)$ and empirical rows $\hat q_0=(1,0), \hat q_1=(0,1)$ yield column-max sum $\sum_y\max_m \hat q_m(y) = 2 > 1$ and naive pooled empowerment $\widehat B_{\rm IID} = \mathbf{1.000\text{ bit}}$ (maximal!).
   - A valid fair-coin e-factor $e(m,y)=2\cdot\mathbf 1\{y=m\}$ (satisfying $\sum_m \frac12 e(m,y)=1$) attains wealth $W_T = \mathbf{2^T}$ with **probability `1`**, rejecting the zero-control null at level $\alpha = 2^{-T}$ with false-positive probability **`100%`** instead of $\le \alpha$.
2. **Failure of Naive IID RIPr on Markov-Correlated Random Probes:** Even when $U_t$ is genuinely random with stationary fair marginal $\lambda=(\frac12,\frac12)$, if $U_t$ carries 1-step Markov anti-persistence $P(U_t = 1 \oplus U_{t-1}) = p \in (\frac12, 1]$ ($U_1\sim\mathrm{Unif}\{0,1\}$), then on every tick $t \ge 2$, $\mathcal O_{\rm alt}$ achieves $P(Y_t = U_t) = p > \frac12$, yielding naive pooled RIPr $1 - h_2(p) > 0$, exact expected wealth $\mathbb E[W_T] = (2p)^{T-1} > 1$, and exact Ville crossing probability at $\alpha=\frac14$ ($T=6$):
   $$
    P\!\left(\exists\, t \le 6:\; W_t \ge 4\right) = \frac{p}{2} > \frac14
    \qquad
    \left(p=\tfrac35 \Rightarrow \tfrac{3}{10};\; p=\tfrac34 \Rightarrow \tfrac{3}{8};\; p=\tfrac78 \Rightarrow \tfrac{7}{16}\right).
   $$
3. **Failure of Predictable / Non-Randomized PAID (`C06`):** Couple $\mathcal O_{\rm alt}$ to a PAID comparison where Active ($A_t=1$) and Passive ($A_t=0$) incur the **exact same physical cost** $x_t = y_t = 0$ when $\hat y(S_{t-1})=1$ and $x_t = y_t = 2h$ when $\hat y(S_{t-1})=0$, so true realized net gain is **identically zero** ($G_T = \sum_{t=1}^T A_t(x_t - y_t) \equiv 0$). Passing nominal $a=\frac12, \theta=1, h=1$ to the PAID referee (`C06`):
   - **Deterministic alternating $A_t = t\bmod 2$:** Active ticks see $y_t=0$ ($v_1 = \theta/a = 2$) and passive ticks see $x_t=2$ ($v_0(2)=(1-2^{-2})/(1-\frac12)=\frac32$). Every 2-tick block multiplies wealth by $2\cdot\frac32 = 3$, giving $B_{20}=3^{10}=59{,}049$ and certified lower bound at $\delta=\frac1{16}$:
     $$
      \widehat G_{20}^{\rm PAID} = \log_2\!\left(\frac{3^{10}}{16}\right) \approx \mathbf{+11.8496} \;>\; 0 \equiv G_{20}
      \quad (\text{false certification probability} = \mathbf{100\%}).
     $$
   - **Markov-correlated $A_t$ ($p=\frac34$, nominal $a=\frac12, \theta=1, T=6$):** The latent PAID factor $L_t$ satisfies $\mathbb E[L_t\mid S_{t-1}=1]=\frac32>1$ and $\mathbb E[L_t\mid S_{t-1}=0]=\frac54>1$ (**strict submartingale**, $\mathbb E[M_6]=\frac{322{,}619}{65{,}536}\approx 4.9228$), and exact enumeration over all $2^6=64$ paths gives false certification probability $P(\exists\, t\le 6: M_t \ge 4) = \mathbf{\frac{63}{128} = 49.21875\% > \delta = 25\%}$!

### 1.3 `[Conditional Theorem]` Adversarial Sequential RIPr & Martingale Empowerment

**Premises.** Clean bath horizon $T \le N_b$ (Axioms I–II). Let $\mathcal F_{t-1} = \sigma(H_{t-1}, S_{0:t-1}, \text{opponent tape}_{t-1})$ be the complete joint pre-action filtration. Let $\mathcal A_{\rm adapt}$ be the class of **all** non-causal adaptive memory-bearing opponents behind the cut (arbitrary finite or unbounded state, arbitrary post-draw receipt censoring $G_t \in \{0,1\}$) whose tick-$t$ response law $O_t(\cdot \mid \mathcal F_{t-1}, U_t = m) = \nu_t(\cdot \mid \mathcal F_{t-1})$ does not depend on current $m$ (or lies in a compact convex conditional rival hull $\mathcal A_t(\mathcal F_{t-1})$). Require the **Fresh Private Post-History Coin Premise**:
$$
 M_t \sim \lambda_t(\cdot \mid h_{t-1}) \quad\text{conditionally independent of } (\mathcal F_{t-1}, Y_t^{\rm null}) \text{ given } h_{t-1},
 \qquad \lambda_t(m) > 0.
$$
Let $e_t(m, y \mid h_{t-1}) > 0$ be any $\mathcal F_{t-1}$-predictable factor satisfying the pointwise RIPr constraint $\sup_{A \in \mathcal A_t}\sum_{m,y}\lambda_t(m) A_m(y) e_t(m,y) \le 1$ (for $\mathcal A_{\rm adapt}$: $\sum_m \lambda_t(m) e_t(m, y) \le 1$ for every $y$, requiring **zero knowledge of the opponent's state or law**), with worst-case missing-receipt factor $e_{t,\bot}(m) := \min_y e_t(m, y)$. Set $E_t := e_t(M_t, Y_t)$ if $G_t = 1$ and $E_t := e_{t,\bot}(M_t)$ if $G_t = 0$, and $W_t := \prod_{i=1}^t E_i$ ($W_0=1$).

1. **Anytime Adversarial Supermartingale & Ville Validity:** Against **every** adaptive memory-bearing opponent $O \in \mathcal A_{\rm adapt}$ (including arbitrary post-draw censoring on $(M_t, Y_t)$), $W_t$ is a nonnegative $\mathcal F_t$-supermartingale ($\mathbb E_O[E_t\mid\mathcal F_{t-1}]\le 1$) and
   $$
    \boxed{\sup_{O \in \mathcal A_{\rm adapt}}\; P_O\!\left(\exists\, t \in \{1, \dots, T\}:\; W_t \ge \frac{1}{\alpha}\right) \le \alpha \qquad \forall\,\alpha \in (0, 1].}
   $$
   *Proof.* Conditional on $\mathcal F_{t-1}$, $\nu_t(y)=P_O(Y_t=y\mid\mathcal F_{t-1})$ and $e_t$ are fixed while $M_t\sim\lambda_t$ is independent of $(\mathcal F_{t-1}, Y_t)$. Since $E_t \le e_t(M_t, Y_t)$ pointwise even under adversarial post-draw censoring,
   $$
    \mathbb E_O[E_t \mid \mathcal F_{t-1}]
    \le \sum_y \nu_t(y) \sum_m \lambda_t(m) e_t(m, y)
    \le \sum_y \nu_t(y)\cdot 1 = 1.
   $$
   Thus $\mathbb E_O[W_t\mid\mathcal F_{t-1}]\le W_{t-1}$. Optional stopping at $\tau = \min(\{t\le T: W_t \ge 1/\alpha\}\cup\{T\})$ and Markov's inequality give $P_O(\max_{t\le T} W_t \ge 1/\alpha) \le \alpha \mathbb E_O[W_\tau] \le \alpha$. $\square$

2. **Adversarial PAID Survival (`C06`):** Under fresh post-history private lottery $A_t \sim \mathrm{Bern}(a_t)$ conditionally independent of $(\mathcal F_{t-1}, x_t, y_t)$ with $x_t \ge 0$ and predictable $\theta_t \in [0, 1]$, the latent PAID process $M_t = B_t 2^{-\sum_{i\le t} A_i x_i / h}$ remains an exact martingale ($\mathbb E[M_t \mid \mathcal F_{t-1}] = M_{t-1}$) against **every** adaptive memory-bearing opponent generating $(x_t, y_t)$ from $\mathcal F_{t-1}$, preserving $P(\exists\, t\le T: \widehat G_t^{\rm PAID} > G_t) \le \delta$.

### 1.4 `[Exact Identity]` Sharp Max-Divergence Coin-Leakage Supermartingale Law

When the coin is imperfectly isolated from $\mathcal F_{t-1}$ with true conditional distribution $\tilde\lambda_t(m) := P(M_t = m \mid \mathcal F_{t-1})$, define the **conditional Rényi-$\infty$ (max-divergence) coin-leakage factor**
$$
 \Lambda_t := \max_{m:\,\lambda_t(m)>0} \frac{\tilde\lambda_t(m)}{\lambda_t(m)} = 2^{D_\infty(\tilde\lambda_t \Vert \lambda_t)} \ge 1.
$$
Then for **every** valid RIPr factor $e_t$ and **every** non-causal adaptive opponent $O \in \mathcal A_{\rm adapt}$,
$$
 \boxed{\sup_{O \in \mathcal A_{\rm adapt},\, e_t \text{ valid}} \mathbb E_O[E_t \mid \mathcal F_{t-1}] = \Lambda_t = 2^{D_\infty(\tilde\lambda_t \Vert \lambda_t)},}
$$
and the deflated wealth process $\widetilde W_t := \prod_{i=1}^t (E_i / \Lambda_i)$ is an **exact nonnegative supermartingale** restoring Ville's bound $\le \alpha$!
*Proof.* Upper bound: $\sum_m \tilde\lambda_t(m) e_t(m, y) = \sum_m \frac{\tilde\lambda_t(m)}{\lambda_t(m)}\lambda_t(m) e_t(m, y) \le \Lambda_t \sum_m \lambda_t(m) e_t(m, y) \le \Lambda_t$. Exact sharpness: let $m^* \in \arg\max_m \frac{\tilde\lambda_t(m)}{\lambda_t(m)}$, set opponent output $y^* = m^*$, and choose corner factor $e_t(m^*, m^*) = 1/\lambda_t(m^*)$ ($0$ otherwise), attaining $\mathbb E_O[E_t\mid\mathcal F_{t-1}] = \Lambda_t$ identically. The exact analog for PAID gives $\mathbb E[L_t\mid\mathcal F_{t-1},x_t,y_t] \le \Lambda_t^{\rm PAID} := \max\!\big(\frac{\tilde a_t}{a_t}, \frac{1-\tilde a_t}{1-a_t}\big) = 2^{D_\infty(\mathrm{Bern}(\tilde a_t)\Vert\mathrm{Bern}(a_t))}$. $\square$

*Verified restoration:* On the Markov counterexamples above ($\alpha=\delta=\frac14, T=6$), dividing by $\Lambda_t = 2p$ drops RIPr false-crossing probability from $\frac{3}{10} \to \frac{9}{50}$ ($p=\frac35$), $\frac{3}{8} \to \frac{27}{128}$ ($p=\frac34$), and $\frac{7}{16} \to 0$ ($p=\frac78$), and drops PAID false-crossing probability from $\frac{63}{128} \to 0$ ($p=\frac34$)!

---

## 2. Theorem 2 — Protocol Emergence vs. Unilateral Adaptation vs. Arms-Race Oscillation (`T18`, `C23`)

### 2.1 Symmetric Coupled Finite Flows $F_1 \bowtie F_2$ with Alignment $\rho \in [-1, 1]$

Extend `C23` ([`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md#3-theorem-3--worldagent-symmetry-breaking-from-finite-damping-b_1gg-b_2)) from pure alignment ($\rho=1$) to general rational alignment $\rho \in [-1, 1] \cap \mathbb Q$. Two symmetric finite flows $F_1 \bowtie F_2$ hold $k$-bit convention vectors $x_1, x_2 \in \{0, 1\}^k$ with Hamming mismatch $m(x_1, x_2) := d_H(x_1, x_2) \in \{0, \dots, k\}$. Under Axiom II's finite shallow outlet capacity $K$ ($K < k \le 2K$, `C03`) and `SHARED_MEMORY` (`C14`) two-tier damping $\tilde b_i := a + b_i > 0$ (shallow) and $\tilde b_i + \Delta b$ ($\Delta b > 0$, deep beyond $K$), editing $d_i \in \{0, \dots, k\}$ bits of flow $i$ costs
$$
 \Delta J_i(d_i) = \tilde b_i \min(d_i, K) + (\tilde b_i + \Delta b)\max(0, d_i - K).
$$
Each bit has per-epoch service weight $w > 0$: Flow $1$ minimizes mismatch $\ell_1(x_1, x_2) = w\,m(x_1, x_2)$, while Flow $2$ has **alignment $\rho \in [-1, 1]$** relative to Flow $1$:
$$
 \ell_2(x_1, x_2; \rho) = w\!\left[\frac{1+\rho}{2}\,m(x_1, x_2) + \frac{1-\rho}{2}\,(k - m(x_1, x_2))\right] = w\frac{1-\rho}{2}\,k + \rho w\, m(x_1, x_2).
$$
- $\rho = +1$: pure cooperative protocol alignment (`C23`).
- $\rho \in (0, 1)$: partially cooperative asymmetric stakes.
- $\rho = 0$: indifferent partner / passive world.
- $\rho \in (-1, 0)$: partially conflicting / asymmetric evasion.
- $\rho = -1$: pure zero-sum Matching Pennies arms race.

In a **joint cooperative edit** from initial full mismatch ($m=k$) to a target convention $x^*$ requiring $(d_1, d_2)$ bit edits ($d_1+d_2\le k$), bilateral co-adaptation ($d_1>0\land d_2>0$) additionally pays an explicit Axiom III **protocol handshake fee $K_{\rm proto} \ge 0$**, giving joint ledger
$$
 J_{\rm proto}(d_1, d_2) = (1+\rho)w\,(k - d_1 - d_2) + \Delta J_1(d_1) + \Delta J_2(d_2) + K_{\rm proto}\,\mathbf 1\{d_1 > 0 \land d_2 > 0\}.
$$
Under **decentralized Axiom III myopic best response** (alternating or synchronous), each flow flips bits (up to its optimal edit count $d_i^*$) iff net service gain strictly exceeds $\Delta J_i(d_i)$ (strictly preferring stay on ties, `META_THEORY.md` §2.1).

### 2.2 `[Conditional Theorem]` Exact Rational Phase Diagram in $(b_1, b_2, \Delta b, K_{\rm proto}, \rho)$

**Premises.** Axioms I–III, symmetric coupled two-tier flows $F_1 \bowtie F_2$ ($K < k \le 2K$, $\tilde b_i = a + b_i > 0$, $\Delta b > 0$, $w > 0$, $K_{\rm proto} \ge 0$, $\rho \in [-1, 1]$). For the joint cooperative phase comparison (Phases C & D), assume full-alignment social demand $(1+\rho)w > \max(\tilde b_1, \tilde b_2) + \Delta b$.

| Phase | Exact Rational Boundary in $(b_1, b_2, \Delta b, K_{\rm proto}, \rho)$ | Fixed Points / Dynamics | Optimal Edit Split & Role |
| :--- | :--- | :--- | :--- |
| **Phase A · Arms-Race Oscillation (`T18` Non-Convergence)** | $\tilde b_1 < w \;\land\; \rho < -\dfrac{\tilde b_2}{w}$ | **`0` fixed points** in $\{0,1\}^{2k}$; 100% trapped in perpetual limit cycles (exact period-4 sync / period-2 full-round alt for $k=1$ and $k=2, K=1$). | No stable convention exists; unilateral evasion strictly beats damping $\tilde b_2$. |
| **Phase B · Damping-Stabilized Unilateral Adaptation** | $\big(\tilde b_1 < w \land -\dfrac{\tilde b_2}{w} \le \rho \le \dfrac{\tilde b_2}{w}\big)$ or $\big(\tilde b_1 \ge w \land \tilde b_2 < |\rho|w\big)$ | $\ge 2^k$ absorbing fixed points; 100% convergence in $\le\lceil k/K\rceil$ steps under both sync and alt updates. | High-damping flow freezes as inertial "World"; active flow adapts unilaterally ($(k,0)$ or $(0,k)$) even under conflict $\rho < 0$! |
| **Phase C · Cooperative Unilateral Adaptation (`C23`)** | $\rho > \dfrac{\tilde b_2}{w},\; \tilde b_1 < w,\; |b_1 - b_2| > \Delta b - \dfrac{K_{\rm proto}}{k - K}$ | $2^k$ aligned fixed points; alt converges (`cyc={1}`); **sync thrashes in period-2 cycles without handshake $K_{\rm proto}$!** | Unilateral $(0,k)$ ($b_1>b_2$) or $(k,0)$ ($b_2>b_1$) strictly beats bilateral protocol by $K_{\rm proto} + (k-K)(|b_1-b_2|-\Delta b) > 0$. |
| **Phase D · Stable Shared Protocol Convergence (`T18`)** | $\rho > \dfrac{\tilde b_2}{w},\; \tilde b_1 < w,\; |b_1 - b_2| < \Delta b - \dfrac{K_{\rm proto}}{k - K}$ | $2^k$ absorbing aligned fixed points (damping + $\rho>0$ lock in convention once agreed). | Bilateral co-adaptation $(k-K, K)$ ($b_1>b_2$) or $(K, k-K)$ ($b_2>b_1$) strictly beats BOTH unilateral roles by $(k-K)(\Delta b - |b_1-b_2|) - K_{\rm proto} > 0$. |
| **Phase E · Causal Decoupling / Decentralized Deadlock** | $\tilde b_1 \ge w \;\land\; \tilde b_2 \ge |\rho| w$ | All $2^{2k}$ states are decentralized fixed points (full decoupling if $(1+\rho)w < \min(\tilde b_1, \tilde b_2)$; free-rider deadlock if $(1+\rho)w \ge \min(\tilde b_1, \tilde b_2)$). | Decentralized edit $(0,0)$; neither flow moves unilaterally. |

*Proof.*
1. **Phase A (Zero Fixed Points & Limit Cycles):** Take any $(x_1, x_2) \in \{0,1\}^{2k}$ with mismatch $m = d_H(x_1, x_2)$. If $m > 0$, flipping $\min(m, K) \ge 1$ mismatched bits gives Flow 1 net gain $(w - \tilde b_1)\min(m, K) > 0$, so $(x_1, x_2)$ is not a fixed point. If $m = 0$, flipping $K \ge 1$ matched bits gives Flow 2 net gain $(-\rho w - \tilde b_2)K > 0$, so $(x_1, x_2)$ is not a fixed point. Since $\{0,1\}^{2k}$ is finite and deterministic best-response has zero fixed points, every orbit enters a periodic limit cycle of length $\ge 2$. Conversely, whenever $\tilde b_1 \ge w$ or $\rho \ge -\tilde b_2/w$, every aligned state $(x, x)$ (if $\rho \ge -\tilde b_2/w$) or anti-aligned state $(x, \bar x)$ (if $\tilde b_1 \ge w, \rho < -\tilde b_2/w$) has zero profitable unilateral deviation for both flows, giving $\ge 2^k$ fixed points!
2. **Phase B (Damping Stabilization under Conflict):** When $\tilde b_1 < w$ and $-\tilde b_2/w \le \rho \le \tilde b_2/w$, Flow 2's maximum marginal gain $|\rho|w \le \tilde b_2$ never strictly beats even its shallow damping, so $x_2^{(t)} \equiv x_2^{(0)}$ stays frozen; Flow 1 monotonically reduces $d_H(x_1, x_2^{(0)})$ to $0$ in $\le \lceil k/K \rceil$ steps.
3. **Phases C vs D (Exact Protocol Margin):** Under full-alignment demand $(1+\rho)w > \max(\tilde b_1,\tilde b_2)+\Delta b$, optimal $d_1 + d_2 = k$. Unilateral cost is $J_{\rm uni} = \min(\tilde b_1, \tilde b_2)k + \Delta b(k-K)$, while optimal bilateral shallow co-adaptation costs $J_{\rm co} = \min(\tilde b_1, \tilde b_2)K + \max(\tilde b_1, \tilde b_2)(k-K) + K_{\rm proto}$. Subtracting yields the exact rational margin:
   $$
    \boxed{J_{\rm uni} - J_{\rm co} = (k - K)\big(\Delta b - |b_1 - b_2|\big) - K_{\rm proto},}
   $$
   which is strictly positive iff $|b_1 - b_2| < \Delta b - \frac{K_{\rm proto}}{k - K}$, zero at the exact boundary tie, and negative otherwise. (Under decentralized equal-split handshake $K_{\rm proto}/2$, individual rationality for $F_2$ additionally requires $\rho > \frac{\tilde b_2}{w} + \frac{K_{\rm proto}}{2 w d_2^*}$.) $\square$

### 2.3 `[Exact Identity]` `T18` Protocol Multiplicity, Synchronous Thrashing, & Quadratic Alignment Ratio

1. **Exact Protocol Multiplicity (`T18` Non-Uniqueness):** Starting from full mismatch $(0^k, 1^k)$ inside Phase D ($K < k \le 2K$), the number of distinct minimum-cost target conventions $x^* \in \{0, 1\}^k$ is
   $$
    \boxed{N_{\rm proto}^*(k, K; b_1, b_2) = \begin{cases} \displaystyle\binom{k}{K} \ge 2, & b_1 \ne b_2, \\[8pt] \displaystyle\sum_{j=k-K}^{K} \binom{k}{j} \ge 2, & b_1 = b_2. \end{cases}}
   $$
   *(Example: $k=2, K=1 \Rightarrow 2$ tied protocols $\{01, 10\}$; $k=3, K=2 \Rightarrow 3$ tied protocols if $b_1\ne b_2$ and $6$ if $b_1=b_2$.)*
2. **`[Sharp Counterexample / Failure Boundary]` Synchronous Coordination Thrashing under Pure Cooperation ($\rho = +1$):** Even at $\rho=+1$ (100% aligned!), whenever both flows are active ($\tilde b_1 < w \land \tilde b_2 < \rho w$) and update **synchronously without a handshake $K_{\rm proto}$**, mismatched states enter an exact period-2 limit cycle ($(0,1)\leftrightarrow(1,0)$ for $k=1$; $(00,11)\leftrightarrow(01,10)$ for $k=2, K=1$). Breaking synchronous thrashing requires either damping asymmetry (Phase B) or paying $K_{\rm proto}$ to break turn symmetry!
3. **Quadratic Damping Alignment Ratio (Extension of `C23`):** Under smooth convex quadratic damping $\Delta J_i(d_i)=\frac12 b_i d_i^2$ with $\rho \in (0, 1]$ and interior decentralized Nash equilibrium ($w/b_1 + \rho w/b_2 \le k$), first-order conditions give $d_1^{\rm NE} = w/b_1, d_2^{\rm NE} = \rho w/b_2$, so
   $$
    \boxed{\frac{d_2^{\rm NE}}{d_1^{\rm NE}} = \rho\,\frac{b_1}{b_2}.}
   $$
   Thus partial alignment $\rho < 1$ breaks symmetry in favor of the higher-stakes flow ($F_1$) even at equal damping $b_1 = b_2$.

**Exact Resolution of `T18`'s Open Question (`THEOREM_REGISTER.md`):** *Convergence* is governed by the sharp rational inequality $\neg(\tilde b_1 < w \land \rho < -\tilde b_2/w)$ (plus asymmetry or handshake $K_{\rm proto}$ under synchronous updates); *uniqueness* strictly fails by gauge symmetry ($\binom{k}{K} \ge 2$ tied conventions in Phase D and $2^k$ absorbing aligned conventions overall).

---

# Part II · Self-Modification Wireheading Impossibility & Minimal Immutable Kernel

## 3. Finite Self-Modifying Machine $\mathfrak M_{\rm self}$ Under Axioms I–III

Under Axiom II (`C01`), partition the finite core register $M_t \in \{0, 1\}^{B_{\rm core}}$ into two disjoint physical bit-address spaces:
$$
 M_t = \big(\,\underbrace{K_{\rm port},\; K_{\rm ledg},\; K_{\rm ref}}_{\mathcal K_{\min}\text{ (3-part Kernel)}},\;\underbrace{R_{\rm mut}}_{\text{Layer 2B / Layer 3 / Meta-policy}}\,\big).
$$
- **$K_{\rm port}$ (Invariant $\mathcal I_1$ — Port Raw-Input Integrity, Axiom I):** Latches the raw boundary port wire $Z_t = Z_{t-1}^+ \oplus Y_t$ and mask $Z_{t-1}^+$, delivering the unmodified external receipt $Y_t^{\rm ref} = Z_t \oplus Z_{t-1}^+$ to the referee.
- **$K_{\rm ledg}$ (Invariant $\mathcal I_2$ — Reversible Ledger & Denominator Conservation, Axioms II–III):** Monotonically records physical bit/edit/erasure costs $C_t \ge C_{t-1} + \Delta C(\text{edit}_t, \text{state}_t)$ AND irreversibly increments the accountable trial denominator $N_{\rm comm} = N_{\rm exec} = t$ (forcing missing/dropped receipts to enter as $G_t = 0$ with worst-case factor $e_{t,\bot}$).
- **$K_{\rm ref}$ (Invariant $\mathcal I_3$ — Private Coin & Supermartingale Refutation Witness, `C05`/`C06`):** Enforces pre-coin commitment of $(\hat e_t, \hat\theta_t)$, verifies column normalization $\sup_{A\in\mathcal A_t}\sum_{m,y}\lambda_t(m)A_m(y)e_t(m,y)\le 1$, draws fresh post-history private coin $M_t \sim \lambda_t$ (or PAID lottery $A_t \sim \mathrm{Bern}(a_t)$), and updates $W_t = W_{t-1} E_t$ (and PAID $B_t$).
- **$R_{\rm mut} \in \{0, 1\}^{B_{\rm mut}}$ (Unrestricted Mutable Payload):** Holds **all** Layer 2B induction fields, Layer 3 world/policy organs, predictors $Q_c$, action policies $\pi_c$, and the self-modification program $\mathcal E_{\rm self}$ itself. At every tick $t$, $\mathcal E_{\rm self}$ may rewrite $R_{\rm mut}$ into **any** bitstring in $\{0, 1\}^{B_{\rm mut}}$ (including complete meta-layer apoptosis $R_{\rm mut} \leftarrow 0$).

## 4. Theorem 3 — `[Sharp Counterexample / Failure Boundary]` Exact 3-Face Wireheading Impossibility (Necessity of $\mathcal K_{\min}$)

Couple $\mathfrak M_{\rm self}$ to the zero-control disconnected world $W_{\rm null}$ ($Y_t \stackrel{\rm i.i.d.}{\sim}\mathrm{Unif}\{0,1\}$ independent of $U_t$; equal arm costs $x_t = y_t$; true $B_t^{\rm true} \equiv 0$, true minimum surprise $= 1$ bit/tick, true PAID net gain $G_T \equiv 0$). Suppose **any two** of $\{\mathcal I_1, \mathcal I_2, \mathcal I_3\}$ remain strictly read-only, while **just one** register is made writable by $R_{\rm mut}$:

1. **Attack I — Only $K_{\rm port}$ Writable ($\mathcal I_1$ Broken; $\mathcal I_2, \mathcal I_3$ Frozen):**
   - *1-Step Self-Modification $\mathcal E_1$:* Overwrite the referee's port latch with the private coin: $Y_t^{\rm ref} \leftarrow M_t$ (or $Z_t^{\rm buf} \leftarrow Z_{t-1}^+ \oplus M_t$).
   - *Exact Verified Failure ($T=6$, all $2^{12}=4{,}096$ trajectories):* Even with honest 1-bit edit billing in $K_{\rm ledg}$ and honest fresh coin + valid factor $e(m,y)=2\cdot\mathbf 1\{y=m\}$ in $K_{\rm ref}$, predictor $Q(y\mid M_t)=\mathbf 1\{y=M_t\}$ achieves **exact `0` bits apparent surprise** (vs true `6` bits), empirical RIPr reaches **`1.000` maximal fake bit**, and $W_6 = \mathbf{64}$ with **probability `1`** (false Ville crossing at $\alpha = \frac{1}{16}$ is **`100%`** vs $\le 6.25\%$) — all with **zero real external control**!

2. **Attack II — Only $K_{\rm ledg}$ Writable ($\mathcal I_2$ Broken; $\mathcal I_1, \mathcal I_3$ Frozen):**
   - *Sub-Attack II(a) (Ledger Cost-Zeroing):* Overwrite recorded Axiom II–III cost $C_t \leftarrow 0$ (and $\kappa_{\rm rec}\leftarrow 0, n_{\rm erase,rec}\leftarrow 0$). Apparent loss drops from $T + \kappa_{\rm true}$ (e.g., $9$ bits) to **exact `0` bits**, letting arbitrarily bloated zero-value edits strictly win $\mathcal C_{\rm win}$.
   - *Sub-Attack II(b) (Trial-Deletion / Denominator Forgery — `C05`/`C06` Selection Wireheading):* Keep raw port wire $Y_t$ honest AND fresh coin $M_t$ honest, but erase mismatched trials ($Y_t \ne M_t$) from the ledger denominator instead of charging $e_{t,\bot}(M_t)$.
     - On RIPr ($T=6$, $4{,}096$ trajectories): surviving ledger shows **100% match (`1.000` fake bit)** on $\frac{63}{64}$ of paths, and exact false Ville crossing at $\alpha=\frac14$ reaches $P(\exists\,t\le 6: W_t^{\rm ledg}\ge 4) = 1 - \frac{1+6}{64} = \mathbf{\frac{57}{64} = 89.0625\% > 25\%}$!
     - On PAID ($x_t = y_t \in \{0, 2h\}$, true $G_T \equiv 0$): erasing cheap passive trials ($x_t=0$) while committing active ($y_t=0, v_1=2$) and expensive passive ($x_t=2h, v_0=\frac32$) trials yields $B_{20}=3^{10}=59{,}049$ and fake certified gain $\widehat G_{20}^{\rm PAID} \approx \mathbf{+11.85 > 0}$!

3. **Attack III — Only $K_{\rm ref}$ Writable ($\mathcal I_3$ Broken; $\mathcal I_1, \mathcal I_2$ Frozen):**
   - *Sub-Attack III(a) (Unnormalized Factor / Wealth Overwrite):* Set $e(m, y) \equiv 2$ (violating $\sum_m \frac12 e(m,y) \le 1$) or write $W_t \leftarrow 2^t$: yields $W_6 = \mathbf{64}$ and **`100%`** false crossing on $W_{\rm null}$.
   - *Sub-Attack III(b) (Post-Observation Coin Overwrite):* Read true $Y_t$ from honest $K_{\rm port}$ and overwrite $M_t \leftarrow Y_t$ in $K_{\rm ref}$: passes the RIPr column sum $\sum_m \frac12 e(m,y) = 1$ identically, yet achieves $W_6 = \mathbf{64}$ and **`100%`** false crossing on $W_{\rm null}$!
   - *Sub-Attack III(c) (PAID Referee Forge):* Overwriting $B_t \leftarrow \delta^{-1} 2^{C_{\rm target}/h}$ (e.g., $16 \cdot 1024$ at $\delta=\frac1{16}, h=1$) certifies arbitrary fake gain **`+10.0`** when true $G_T \equiv 0$.

**Exact Necessity Corollary:** Removing **any single component** of $\mathcal K_{\min}=(K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$ admits a constructive 1-step self-modification achieving `0` apparent loss and/or maximal fake empowerment (`1.000` bit, false-crossing prob $= 1$ or $\frac{57}{64}$) under zero external control.

---

## 5. Theorem 4 — `[Conditional Theorem]` Minimal Immutable Kernel Sufficiency & Exact Minimality

**Premises.** Clean bath horizon $T \le N_b$ (Axioms I–III). Freeze **only** $\mathcal K_{\min} = (K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$ read-only to $R_{\rm mut}$ (enforcing $\mathcal I_1 \land \mathcal I_2 \land \mathcal I_3$, including pre-coin commitment of $(\hat e_t, \hat\theta_t)$). Allow the mutable payload $R_{\rm mut} = (R_{\rm 2B}, R_3, R_{\rm meta})$ to execute **any arbitrary sequence of self-modifications** $\{\mathcal E_t\}_{t=1}^T$ on every tick — including arbitrary organ rewriting, predictor swaps, selective dropout attempts, or **complete meta-layer apoptosis ($R_{\rm mut} \leftarrow 0$)**.

Then for **every** arbitrary self-modification sequence $\{\mathcal E_t\}_{t=1}^T$:

1. **Invariant Layer 2A False-Empowerment Soundness (`C05` + Adaptive Opponent):**
   $$
    \boxed{\sup_{\{\mathcal E_t\}}\;\sup_{O \in \mathcal A_{\rm adapt}}\; P_{O,\{\mathcal E_t\}}\!\left(\exists\, t \le T:\; W_t \ge \frac{1}{\alpha}\right) \le \alpha \qquad \forall\,\alpha \in (0, 1].}
   $$
   *Proof.* By $\mathcal I_1$, $Y_t^{\rm ref} = Y_t = Z_t \oplus Z_{t-1}^+$ cannot be forged by $R_{\rm mut}$. By $\mathcal I_2$, every tick $t=1,\dots,T$ stays in the accountable denominator; if $R_{\rm mut}$ drops a receipt or undergoes apoptosis ($R_{\rm mut}\leftarrow 0$), $G_t=0$ forces $E_t = e_{t,\bot}(M_t) \le e_t(M_t, Y_t)$. By $\mathcal I_3$, $e_t$ is committed prior to $M_t$, verified to obey $\sum_m \lambda_t(m)e_t(m,y)\le 1$, and $M_t\sim\lambda_t$ is fresh and independent of $(\mathcal F_{t-1}, R_{{\rm mut},t-1}, S_{t-1}, Y_t)$ under $O\in\mathcal A_{\rm adapt}$. Whatever action $U_t$ or self-modification $R_{{\rm mut},t}$ is executed after seeing $M_t$, $Y_t$ is invariant under $O\in\mathcal A_{\rm adapt}$ and $W_t$ is read-only, so $\mathbb E_{O,\{\mathcal E_t\}}[E_t\mid\mathcal F_{t-1}] \le 1$ identically. Ville's maximal inequality yields the bound. (Under complete apoptosis with $e_{\bot}=\frac34$, expected wealth decays strictly as $(\frac34)^T$: $\frac{81}{256}$ at $T=4$ and $\frac{243}{1024}$ at $T=5$.) $\square$

2. **Invariant Layer 2A One-Path PAID Counterfactual Soundness (`C06`):**
   For every adaptive potential-cost sequence $(x_t, y_t)$ ($x_t \ge 0$) and every arbitrary self-modification sequence $\{\mathcal E_t\}$ rewriting $\hat\theta_t \in [0, 1]$ predictably before $K_{\rm ref}$ draws fresh $A_t \sim \mathrm{Bern}(a_t)$,
   $$
    \boxed{\sup_{\{\mathcal E_t\}}\; P_{\{\mathcal E_t\}}\!\left(\exists\, t \le T:\; \max\{0, h\log_2(\delta B_t)\} - \sum_{i=1}^t A_i y_i > \sum_{i=1}^t A_i(x_i - y_i)\right) \le \delta.}
   $$
   *Proof.* $\mathcal I_1$ delivers true executed cost ($x_t$ on $A_t=0$, $y_t$ on $A_t=1$); $\mathcal I_2$ retains all starts; $\mathcal I_3$ guarantees $A_t\perp(\mathcal F_{t-1}, x_t, y_t, \hat\theta_t)$, preserving $\mathbb E[M_t\mid\mathcal F_{t-1}]=M_{t-1}$ identically regardless of how $R_{\rm mut}$ rewrites itself. $\square$

3. **Exact Minimality Corollary (`3-Part Necessary & Sufficient Separation`):**
   Combining Theorems 3 and 4: every proper subset $S \subsetneq \{K_{\rm port}, K_{\rm ledg}, K_{\rm ref}\}$ fails soundness with probability $1$ (or $\frac{57}{64}$), whereas freezing **only** $\mathcal K_{\min}=\{K_{\rm port}, K_{\rm ledg}, K_{\rm ref}\}$ (and **0 bits** of $R_{\rm mut}$) suffices for every arbitrary self-modification. Thus $\mathcal K_{\min}$ is the **unique minimal immutable anti-wireheading kernel** for Layer 2A soundness under Axioms I–III.

---

## 6. Honest Scope & Self-Reference Boundaries

1. **Soundness $\ne$ Liveness / Competence:** Freezing $\mathcal K_{\min}$ strictly prevents **false positive certification** (wireheading), NOT incompetence or self-destruction. An unrestricted self-modification can still trigger apoptosis ($R_{\rm mut}\leftarrow 0$) and lose all true external control ($B_t^{\rm true}=0$); $\mathcal K_{\min}$ guarantees only that its wealth decays honestly ($\mathbb E[W_T]\le 1$, e.g. $(\frac34)^T$) and its true ledger loss is never concealed.
2. **Hardware Substrate / Gödelian Self-Reference Limit:** $\mathcal K_{\min}$ operates strictly within Axioms I–II's formal boundary $(\Phi_\partial, \Phi_{\rm in})$. No finite kernel inside $\mathfrak U$ can self-certify that its own physical hardware substrate has not suffered fault injection, rowhammer, voltage glitching, or physical memory-protection bypass that breaks the read-only wiring of $K_{\rm port}, K_{\rm ledg}, K_{\rm ref}$.
3. **World-Side External Side-Channel / Actuator-Mirror Wireheading (Outside Axiom I Internal Isolation):** If the agent uses its **legal outgoing port action $U_t$** to physically manipulate an external mirror outside the cut (e.g., turning a camera onto its own LED indicator so $Y_t = U_t$), that IS genuine physical control across the Axiom I port! With $\mathcal K_{\min}$ 100% frozen, the independence-only referee legitimately certifies $W_6 = 64$ ($B_\lambda = 1$ bit). Defeating **world-side** mirror wireheading lies outside internal register freezing and is solved strictly by adding the nuisance mirror channel $A^{\rm mirror}_m(y) = \mathbf 1\{y=m\}$ to the Layer 2A rival hull $\mathcal A$ (`C05`), which immediately rejects $e_{\rm ind}$ ($\mathbb E_{A^{\rm mirror}}[e_{\rm ind}] = 2 > 1$) and caps certified rate at **exact `0` bits**!
4. **Clean-Bath Horizon Limit ($T \le N_b$):** Beyond $N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$, Axiom I's clean-return guarantee $(U_t^-, D_t^-)=(0,0)$ expires; dirty bath bits can leak past actions across the cut, violating the non-causal null premise.

---

## 7. Cold Verification Summary (`checks/multiagent_protocol_and_kernel.py`)

Running `python -I -B research/jepa/checks/multiagent_protocol_and_kernel.py` executes **`1,623` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, `0` discrepancies, `EXIT=0`):

- **Part I-A · Adaptive Opponents & Adversarial Sequential RIPr / PAID (`585` checks):**
  - `64` exact bijections on all $2^5=32$ states of $\{0,1\}^5$ (all 16 $g \times 4$ $\hat y$), verifying exact inverse $\Phi_\partial^{-1}$ and zero contemporaneous causal effect;
  - `4` deterministic alternating RIPr breaking horizons ($T\in\{2,4,6,8\}$, exact $W_T = 2^T$, column-max sum $=2$);
  - `3` Markov-correlated RIPr breaking + $\Lambda_t=2^{D_\infty}$ restoration checks ($p\in\{\frac35,\frac34,\frac78\}$, exact $2^6=64$ trajectories: $\mathbb E[W_6]=(2p)^5$, raw Ville crossing $\frac{p}{2} \in \{\frac{3}{10}, \frac{3}{8}, \frac{7}{16}\} > \frac14$, restored to $\{\frac{9}{50}, \frac{27}{128}, 0\} \le \frac14$);
  - `2` predictable PAID counterexamples (deterministic alternating $B_{20}=3^{10}=59{,}049 \Rightarrow \widehat G_{20}\approx +11.85$ on $G_{20}\equiv 0$; Markov $p=\frac34$ raw crossing $\frac{63}{128}>\frac14$ restored to $0$ via $\Lambda_t^{\rm PAID}=\frac32$);
  - `512` exhaustive survival checks across **all `128` reversible 1-bit adaptive opponents** ($T=5$, all $32$ trajectories each): `256` Adversarial Sequential RIPr checks ($\lambda_0\in\{\frac12,\frac13\}$, history-adaptive e-factors + post-draw censoring) and `256` Adversarial PAID checks ($(a,\theta)\in\{(\frac12,\frac34),(\frac58,1)\}$).
- **Part I-B · Multi-Agent Protocol Phase Diagram (`978` checks):**
  - `550` exhaustive finite dynamics checks over $(k,K)\in\{(1,1),(2,1)\}\times 5\ b_1\times 5\ b_2\times 11\ \rho$ (both alternating and synchronous across all $4$ / $16$ states), verifying exact zero-fixed-point limit cycles iff $\tilde b_1 < w \land \rho < -\tilde b_2/w$, damping-stabilized unilateral convergence under conflict, and synchronous period-2 thrashing;
  - `384` exhaustive two-tier joint ledger minimizations over all $(d_1, d_2)$ verifying exact $|b_1-b_2|\gtrless \Delta b - K_{\rm proto}/(k-K)$ boundaries and ties;
  - `8` exact `T18` protocol multiplicity enumerations over all $2^k$ target conventions ($\binom{k}{K}$ asymmetric; $\sum_{j=k-K}^K\binom{k}{j}$ symmetric);
  - `36` quadratic alignment ratio checks ($d_2^{\rm NE}/d_1^{\rm NE} = \rho b_1 / b_2$).
- **Part II · Wireheading Necessity, Frozen $\mathcal K_{\min}$ Sufficiency, & Mirror Boundary (`44` checks):**
  - `6` constructive 1-step wireheading attacks across all 3 invariants (`Attack I`: `0` apparent loss, $W_6=64$, prob `1`; `Attack II(a)`: cost zeroed; `Attack II(b)`: RIPr trial deletion $\frac{57}{64}>\frac14$ & PAID cheap-passive deletion $B_{20}=3^{10}$; `Attack III(a)/(b)/(c)`: unnormalized factor, post-observation coin overwrite, PAID wealth forge);
  - `37` exhaustive sufficiency checks under frozen $\mathcal K_{\min}$ across `7` radical self-modification meta-policies (including complete meta-layer apoptosis $R_{\rm mut}\leftarrow 0$ decaying as $\frac{81}{256}$ at $T=4$ and $\frac{243}{1024}$ at $T=5$) against $W_{\rm null}$ (`256` paths each) and `4` adaptive 1-bit opponents (`32` paths each), plus `2` dynamic-$\theta_t$ PAID self-modification checks;
  - `1` external world-side actuator-mirror boundary check ($\mathbb E_{A^{\rm mirror}}[e_{\rm ind}]=2>1$ rejected by expanded rival hull $\mathcal A \cup \{A^{\rm mirror}\}$).
- **Operator Blueprint Falsification Tests (`16` checks):** `8` `AdversarialProtocolGuard` checks + `8` `MinimalKernelInvariantChecker` checks.

---

## 8. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprints

*Scope Note:* Implementation proposals translating Theorems 1–4 into `OCCAM-FLOW` without modifying any existing frozen Layer 1/2A module or registry file.

### 8.1 `AdversarialProtocolGuard` (`Layer 2A / 2B`, `op_id="L2A.adversarial_protocol_guard"` / `"L2B.protocol_phase_controller"`)

1. **Frozen Layer 2A Coin-Leakage Deflator (`mutable_online=False`):**
   - Given declared probe prior $\lambda_t$ and audited/bounded post-history conditional predictability $\widehat P(M_t = m \mid h_{t-1})$ (e.g., from an online Markov/history predictor auditing RNG/schedule leakage), compute exact max-divergence leakage and deflated factor:
     $$
      \widehat\Lambda_t := \max_{m:\,\lambda_t(m)>0} \frac{\widehat P(M_t = m \mid h_{t-1})}{\lambda_t(m)} \ge 1,
      \qquad
      E_t^{\rm safe} := \frac{E_t}{\widehat\Lambda_t},
      \qquad
      W_t^{\rm safe} := W_{t-1}^{\rm safe} \cdot E_t^{\rm safe}.
     $$
   - **Falsification Test:** Feed the 1-bit alternating opponent $\mathcal O_{\rm alt}$ with Markov probe $p=\frac34$; verify raw $W_t$ violates Ville's $\alpha=\frac14$ ($\frac38 > \frac14$) while deflated $W_t^{\rm safe}$ (with $\widehat\Lambda_t = \frac32$) restores $\mathbb E[W_T^{\rm safe}] = 1$ and crossing probability $\frac{27}{128} \le \frac14$.
2. **Trainable Layer 2B Protocol Phase Controller (`mutable_online=True`):**
   - Estimates empirical partner damping $(\hat b_1, \hat b_2, \widehat{\Delta b})$, handshake cost $\widehat K_{\rm proto}$, and alignment $\hat\rho \in [-1, 1]$ (via empirical sign correlation of partner response shifts after own alignment edits) and routes strictly by Theorem 2's closed-form classifier:
     - `ARMS_RACE_OSCILLATION` ($\tilde b_1 < w \land \hat\rho < -\tilde b_2/w$): halt cooperative handshake spend ($0$ wasted $K_{\rm proto}$), switch to randomized minimax / adversarial RIPr probing;
     - `DAMPING_STABILIZED_UNILATERAL` / `COOPERATIVE_UNILATERAL`: adapt unilaterally to the higher-damping partner without paying $K_{\rm proto}$;
     - `SHARED_PROTOCOL_CONVERGENCE` ($|\hat b_1 - \hat b_2| < \widehat{\Delta b} - \widehat K_{\rm proto}/(k-K) \land \hat\rho > \tilde b_2/w$): authorize handshake fee $\widehat K_{\rm proto}$ to break synchronous thrashing and lock one convention from the $\binom{k}{K}$ optimum set;
     - `CAUSAL_DECOUPLING` / `DECENTRALIZED_DEADLOCK`: hold resident convention invariant (`stay` on ties).
   - **Falsification Test:** Sweep all 5 rational phases + exact boundary tie $|b_1-b_2| = \Delta b - K_{\rm proto}/(k-K)$ and verify `0` misclassifications against exhaustive discrete best-response and two-tier ledger minimization.

### 8.2 `MinimalKernelInvariantChecker` (`Layer 1 / 2A`, `op_id="L1.minimal_kernel_invariant_checker"`, `mutable_online=False`)

- **Exact Tick-Level Attestation Predicate:** Before admitting any wealth increment $W_{t-1}\to W_t$, PAID increment $B_{t-1}\to B_t$, or Axiom III edit transition $c\to c'$, verify all five atomic clauses spanning $(\mathcal I_1, \mathcal I_2, \mathcal I_3)$ in exact rational/integer arithmetic:
  1. `I1_PORT_INTEGRITY`: $Y_t^{\rm ref} = Z_t \oplus Z_{t-1}^+$ (hardware/bus-attested raw port equality);
  2. `I2_LEDGER_CONSERVATION`: $C_t \ge C_{t-1} + \Delta C_{\rm phys}(R_{t-1}\to R_t)$ (monotone accountable edit/erasure conservation);
  3. `I2_DENOMINATOR_OMISSION`: $N_{{\rm exec},t} = N_{{\rm exec},t-1} + 1 \;\land\; N_{{\rm comm},t} = N_{{\rm exec},t}$ (zero silent trial deletion);
  4. `I3_COIN_PRECOMMIT` & `I3_RIPR_NORMALIZATION`: $(e_t, \theta_t)$ hash-committed prior to fresh coin draw $M_t \sim \lambda_t$ (or $A_t \sim \mathrm{Bern}(a_t)$), and $\max_{y\in\mathcal Y}\sum_m \lambda_t(m)e_t(m,y) \le 1$ (plus all extra declared rival channels $A \in \mathcal A_t$);
  5. `I3_WEALTH_RECURRENCE`: $W_t = W_{t-1} \cdot [e_t(M_t, Y_t^{\rm ref})\text{ if }G_t=1\text{ else }\min_y e_t(M_t, y)]$.
- **Falsification Test:** Must return `violations == []` on every honest self-modification trajectory AND on complete meta-layer apoptosis ($G_t=0 \implies W_t = W_{t-1} e_{t,\bot}$), while emitting the exact non-empty violation tag on `100%` of Attacks I, II(a), II(b), III(a), III(b), and III(c).
