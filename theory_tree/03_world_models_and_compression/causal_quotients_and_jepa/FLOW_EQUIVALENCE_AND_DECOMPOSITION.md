# Causal-Flow Equivalence, World Decomposition, and World–Agent Symmetry Breaking

> **Provenance.** Author: `XiaontOVO`; assisted by `Gemini 4 Neon (via Antigravity)`, continuing the formal theoretical program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) with **zero** additional axioms.
> **Cold Verification.** [`checks/flow_equivalence_and_decomposition.py`](../checks/flow_equivalence_and_decomposition.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive enumeration: `1,893` exact checks, `0` discrepancies).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Shared Memory](SHARED_MEMORY.md) · [Law, Binding, Permission](LAW_BINDING_AUTHORITY.md) · [Carriage](CARRIAGE.md) · [Behavioral Resolution](BEHAVIORAL_RESOLUTION.md)

## Position in the Theory Tower

| Foundational Gap | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Flow equivalence in $W$** | [`META_THEORY.md`](../../Meta/META_THEORY.md#22-observational-boundaries) (`C01`, `C04`, `C19`) | Treat world $W$ and controller/organ $F$ symmetrically as non-anticipating causal flows coupled in closed loop $W\bowtie F$. | Global non-equivalence ($\mathrm{TV}=1$) collapses to exact $F_1\equiv_W F_2$ on $\mathcal R(W,F_1)$; closed-loop divergence obeys sharp $k$-step TV telescoping ($\le k\varepsilon$) and exact KL chaining, yet zero open-loop loss on visited states collapses to $\mathrm{TV}=1$ across a trigger/permission cliff. |
| **World composition & decomposition** | [`BEHAVIORAL_RESOLUTION.md`](BEHAVIORAL_RESOLUTION.md) (`C17`) & [`THEOREM_REGISTER.md`](THEOREM_REGISTER.md) (`T17`) | Formalize $\otimes,\circ,\bowtie$ on finite causal flows and prove exact necessary-and-sufficient parallel factorization + cut bandwidth. | Zero bilateral action cross-talk is **insufficient** for factorization: a reversible shared bath bit yields $0$ cross-talk yet $1$ full bit of cut loss ($B_{12}\ge 1$). Serial $\circ$ obeys Dobrushin contraction ($\eta_{\rm TV}\le 1$), while feedback $\bowtie$ obeys exact $\Delta_{\rm couple}\gtrless 0$. |
| **World vs Agent origin** | [`SHARED_MEMORY.md`](SHARED_MEMORY.md) (`C14`) & [`THEOREM_REGISTER.md`](THEOREM_REGISTER.md) (`T18`) | Couple two structurally identical adaptive flows $F_1\bowtie F_2$ under identical Axioms I–III differing **only** in damping $(b_1,b_2)$. | "World" ($d_1^*=0$) vs "Agent" ($d_2^*=k$), niche construction ($d_1^*=k,d_2^*=0$), and mutual protocol emergence ($|b_1-b_2|<\Delta b$) emerge as exact rational phases of one ledger—no 4th axiom needed. |

---

## 0. Symmetric Causal-Flow Primitives (Axioms I–III)

Under Axioms I–II (`META_THEORY.md` §2.1), every interactive system behind a finite reversible cut—whether conventionally termed a "world", "sub-world", "agent", or "organ"—induces a **non-anticipating causal flow** over clean bath horizons $k\le N_b$:
$$
 W = \{W_t(y_t\mid h_{t-1},u_t)\}_{t=1}^k,\qquad
 F = \{F_t(u_t\mid h_{t-1})\}_{t=1}^k,
$$
mapping finite past transcripts $h_{t-1}=(u_1,y_1,\dots,u_{t-1},y_{t-1})\in(\mathcal U\times\mathcal Y)^{t-1}$ to rational distributions $\Delta_{\mathbb Q}(\mathcal Y)$ and $\Delta_{\mathbb Q}(\mathcal U)$. Feedback coupling $W\bowtie F$ induces the symmetric $k$-tick transcript law
$$
 P^{(k)}_{W\bowtie F}(h_k)
 = \prod_{t=1}^k F_t(u_t\mid h_{t-1})\,W_t(y_t\mid h_{t-1},u_t).
$$
Neither flow carries a built-in ontological label. Exchanging the ports exchanges the roles of $W$ and $F$.

---

## 1. Theorem 1 — Contextual Causal-Flow Equivalence & Closed-Loop $\varepsilon$-Approximation inside World $W$

### 1.1 Contextual Equivalence on the Reachable History Cone

Define the **$t$-step reachable history cone** of $W\bowtie F_1$ by $\mathcal R_t(W,F_1):=\{h_{t-1}:P^{(t-1)}_{W\bowtie F_1}(h_{t-1})>0\}$. Call $F_1,F_2$ **globally equivalent** ($F_1\equiv F_2$) iff $F_{1,t}(\cdot\mid h_{t-1})=F_{2,t}(\cdot\mid h_{t-1})$ on all syntactic transcripts, and **contextually equivalent inside $W$** ($F_1\equiv_W^{(k)} F_2$) iff $P^{(k)}_{W\bowtie F_1}=P^{(k)}_{W\bowtie F_2}$.

1. **[Exact Identity — Reachable-Cone Characterization].**
   $$
    F_1\equiv_W^{(k)} F_2
    \iff
    \forall\,t\in\{1,\dots,k\},\ \forall\,h_{t-1}\in\mathcal R_t(W,F_1):\quad
    F_{1,t}(\cdot\mid h_{t-1}) = F_{2,t}(\cdot\mid h_{t-1}).
   $$
   *Proof.* ($\Leftarrow$) Induct on $t$: equal prefix laws $P^{(t-1)}$ share support $\mathcal R_t(W,F_1)$, and multiplying by identical $F_{1,t}=F_{2,t}$ on $\mathcal R_t$ and the common $W_t$ gives $P^{(t)}_{W\bowtie F_1}=P^{(t)}_{W\bowtie F_2}$. ($\Rightarrow$) Matching $P^{(k)}$ implies matching prefix marginals $P^{(t-1)}$ and $(h_{t-1},u_t)$-marginals; dividing by $P^{(t-1)}_{W\bowtie F_1}(h_{t-1})>0$ forces $F_{1,t}=F_{2,t}$ on $\mathcal R_t(W,F_1)$. $\square$
   *Collapse Corollary:* Whenever $W$ enforces an invariant excluding off-cone transcripts (e.g. deterministic $y_t=u_t$), two globally maximally distinct flows ($\mathrm{TV}=1$ off $\mathcal R_t$) collapse to exact $F_1\equiv_W^{(k)} F_2$ (`0` TV, `0` KL), while moving to a noisy world $W'$ exposing off-cone transcripts immediately breaks equivalence ($\mathrm{TV}>0$).

### 1.2 Closed-Loop $k$-Step TV Telescoping & Exact KL Chain Decomposition

2. **[Exact Identity — Closed-Loop KL Chain Rule].** Whenever $\operatorname{supp}(P^{(k)}_{W\bowtie F_1})\subseteq\operatorname{supp}(P^{(k)}_{W\bowtie F_2})$, the shared world kernel $W_t$ cancels identically in the log-likelihood ratio:
   $$
    \boxed{D_{\rm KL,2}\!\left(P^{(k)}_{W\bowtie F_1}\,\Big\Vert\,P^{(k)}_{W\bowtie F_2}\right)
    =\sum_{t=1}^k \mathbb E_{H_{t-1}\sim P^{(t-1)}_{W\bowtie F_1}}\!\left[
      D_{\rm KL,2}\!\left(F_{1,t}(\cdot\mid H_{t-1})\,\Big\Vert\,F_{2,t}(\cdot\mid H_{t-1})\right)\right].}
   $$
   *(By port symmetry, approximating $W_1$ by $W_2$ under a fixed policy $F$ obeys the exact dual identity with $W_1,W_2$ replacing $F_1,F_2$.)*

3. **[Conditional Theorem — Exact $k$-Step Closed-Loop TV Telescoping Bound & Sharp $k\varepsilon$ Equality].** For **every** ambient world $W$ and **every** pair of causal flows $F_1,F_2$ over horizon $k\le N_b$:
   $$
    \boxed{\mathrm{TV}\!\left(P^{(k)}_{W\bowtie F_1},\,P^{(k)}_{W\bowtie F_2}\right)
    \le \sum_{t=1}^k \mathbb E_{H_{t-1}\sim P^{(t-1)}_{W\bowtie F_1}}\!\left[
      \mathrm{TV}\!\left(F_{1,t}(\cdot\mid H_{t-1}),\,F_{2,t}(\cdot\mid H_{t-1})\right)\right].}
   $$
   *Proof (Hybrid-Chain Telescoping).* For $m\in\{0,\dots,k\}$, let $Q^{(m)}$ be the closed-loop transcript law running $F_1$ on ticks $1,\dots,m$ and $F_2$ on ticks $m+1,\dots,k$ against the same $W$, so $Q^{(k)}=P^{(k)}_{W\bowtie F_1}$ and $Q^{(0)}=P^{(k)}_{W\bowtie F_2}$. For each $t\in\{1,\dots,k\}$, $Q^{(t)}$ and $Q^{(t-1)}$ share the identical prefix marginal $P^{(t-1)}_{W\bowtie F_1}(h_{t-1})$, differ at tick $t$ by $F_{1,t}(\cdot\mid h_{t-1})$ vs $F_{2,t}(\cdot\mid h_{t-1})$, and then apply the identical causal continuation kernel $K_t(\text{suffix}\mid h_{t-1},u_t)$ induced by $W\bowtie F_2$. TV contraction under the shared post-kernel $K_t$ gives $\mathrm{TV}(Q^{(t)},Q^{(t-1)})\le\mathbb E_{H_{t-1}\sim P_{W\bowtie F_1}}[\mathrm{TV}(F_{1,t},F_{2,t})]$; summing via the triangle inequality proves the bound. $\square$
   - **Exact Sharpness ($\mathrm{TV}=k\varepsilon$):** For any $k\ge 1$ and rational $\varepsilon\in(0,1/k]$, let $W$ reveal a uniform slot $X\sim\mathrm{Unif}\{1,\dots,k\}$ and copy $y_t=u_t$. Let $F_1$ always output $0$, while $F_2$ outputs $1$ with probability $k\varepsilon$ solely at tick $t=X$ and $0$ otherwise. At every tick $t$, $\mathbb E_{P_{W\bowtie F_1}}[\mathrm{TV}(F_{1,t},F_{2,t})]=\frac1k(k\varepsilon)=\varepsilon$, and the disjoint slot events give **exact equality** $\mathrm{TV}(P^{(k)}_{W\bowtie F_1},P^{(k)}_{W\bowtie F_2})=k\varepsilon$.
   - **Uniform Pointwise Sharpness:** Under the stronger pointwise constraint $\sup_h\mathrm{TV}(F_{1,t}(\cdot\mid h),F_{2,t}(\cdot\mid h))\le\varepsilon$, an absorbing-latch world ($y_t=1$ permanently after any $u_s=1$) attains exact $\mathrm{TV}=1-(1-\varepsilon)^k\le k\varepsilon$.

### 1.3 Sharp Counterexample — Trigger / Permission Boundary Shift (`C04`, `C19`)

**[Sharp Counterexample / Failure Boundary]** Let $W$ be a 4-output deterministic permission-cliff world (`0`: safe, `1`: warning branch, `2`: recovered safe, `3`: permanent lockout cliff): at $t=1$, $u_1=0\mapsto 0$ and $u_1=1\mapsto 1$; from $y_1=1$, only $u_2=1$ recovers (`2`), whereas $u_2=0$ triggers permanent lockout (`3`) for all remaining $k-1$ ticks (`C19` post-deadline carriage).
- **Face 1 (Asymmetric Reachable-Cone Amplification & Horizon-Linear Regret):** Let $F_1$ play $u_1=0$ and recover ($u_2=1$) on $y_1=1$; let $F_2$ perturb the $t=1$ trigger by $\varepsilon=\frac{1}{10}$ ($F_{2,1}(1)=\varepsilon$) and remain uncalibrated on unvisited $y_1=1$ ($F_{2,2}(0\mid y_1=1)=1$, analogous to `C04`'s accuracy-optimal 3-bit predictor with zero risk-free grants). On $F_1$'s visited cone $\mathcal R(W,F_1)$, $F_2$ has **exact `0` error at every tick $t\ge 2$** ($\sum_{t=1}^k\mathbb E_{P_{W\bowtie F_1}}[\mathrm{TV}]=\varepsilon$), yet under its own closed-loop cone $P_{W\bowtie F_2}$ its total 1-step error doubles ($\sum_{t=1}^k\mathbb E_{P_{W\bowtie F_2}}[\mathrm{TV}]=2\varepsilon$), its conditional failure rate on the permission event is **`100%`**, and it loses $\varepsilon(k-1)$ service rounds!
- **Face 2 (Zero Open-Loop Loss $\implies$ `100%` Closed-Loop Collapse):** An optimistic world model $\widehat W$ matching $W$ identically everywhere except predicting safe `2` on unvisited $u_1=1$ satisfies $\widehat W\equiv_{F_1}^{(k)} W$ (`0` TV, `0` bits KL open-loop under $F_1$), yet optimizing inside $\widehat W$ yields policy $\hat F$ ($u_1=1$) with closed-loop divergence $\mathrm{TV}(P^{(k)}_{W\bowtie\hat F},P^{(k)}_{\widehat W\bowtie\hat F})=1$ (`100%` collapse, service $1\to 0$).

---

## 2. Theorem 2 — World Composition ($\otimes, \circ, \bowtie$) & Exact World Decomposition Law

### 2.1 Three Canonical Composition Operators

On clean bath horizons $k\le N_b$ (Axioms I–III, requiring positive loop delay $d_e\ge 1$):
- **Parallel product ($W_1\otimes W_2$):** Joint port $(U_1,U_2)\to(Y_1,Y_2)$ with kernel $W_{1,t}(y_{1,t}\mid h_{1,t-1},u_{1,t})\,W_{2,t}(y_{2,t}\mid h_{2,t-1},u_{2,t})$.
- **Open-loop serial composition ($W_2\circ W_1$):** $U\xrightarrow{W_1} Z\xrightarrow{W_2} Y$, kernel $\sum_z W_1(z\mid u)W_2(y\mid z)$ (per tick on memoryless/Markov cuts).
- **Closed-loop feedback coupling ($W_1\bowtie W_2$):** Delayed mutual wiring $Y_{1,t}\sim W_{1,t}(\cdot\mid h_{t-1},U_{1,t},Y_{2,t-1})$ and $Y_{2,t}\sim W_{2,t}(\cdot\mid h_{t-1},U_{2,t},Y_{1,t-1})$.

### 2.2 3-Condition Exact Factorization Theorem & Cut-Cost Identity

1. **[Exact Identity — Three-Term Factorization Excess Log-Loss].** At any reachable history $h$ with strictly positive full-support input law $P(u_1,u_2\mid h)>0$ (neither independence $U_1\perp U_2$ nor stationarity is required!), let $W_i^{\rm marg}(y_i\mid u_i,h):=P(y_i\mid u_i,h)$ be the marginal local kernels. Then the exact expected excess log-loss (bits) of replacing $W$ by $W_1^{\rm marg}\otimes W_2^{\rm marg}$ is
   $$
    \boxed{\mathbb E\!\left[D_{\rm KL,2}\!\left(W(\cdot,\cdot\mid U_1,U_2,h)\,\Big\Vert\,W_1^{\rm marg}(\cdot\mid U_1,h)\otimes W_2^{\rm marg}(\cdot\mid U_2,h)\right)\,\Big|\,h\right]
    =\underbrace{I(U_1;Y_2\mid U_2,h)}_{\text{(i) }1\to 2\text{ cross-talk}}
    +\underbrace{I(U_2;Y_1\mid U_1,h)}_{\text{(ii) }2\to 1\text{ cross-talk}}
    +\underbrace{I(Y_1;Y_2\mid U_1,U_2,h)}_{\text{(iii) shared bath}}.}
   $$
   *Proof.* Expand $\log_2\frac{P(Y_1,Y_2\mid U_1,U_2,h)}{P(Y_1\mid U_1,h)P(Y_2\mid U_2,h)}=\log_2\frac{P(Y_1,Y_2\mid U_1,U_2,h)}{P(Y_1\mid U_1,U_2,h)P(Y_2\mid U_1,U_2,h)}+\log_2\frac{P(Y_1\mid U_1,U_2,h)}{P(Y_1\mid U_1,h)}+\log_2\frac{P(Y_2\mid U_1,U_2,h)}{P(Y_2\mid U_2,h)}$ and take expectation over $(U_1,U_2,Y_1,Y_2)\mid h$. $\square$

2. **[Conditional Theorem — 3-Condition Exact Parallel Factorization].** At every reachable history $h$ with $P(u_1,u_2\mid h)>0$, the single-tick kernel factorizes losslessly as $W(y_1,y_2\mid u_1,u_2,h)=W_1(y_1\mid u_1,h)\,W_2(y_2\mid u_2,h)$ **if and only if** all three non-negative terms vanish simultaneously:
   $$
    \text{(i) }I(U_1;Y_2\mid U_2,h)=0,\qquad
    \text{(ii) }I(U_2;Y_1\mid U_1,h)=0,\qquad
    \text{(iii) }I(Y_1;Y_2\mid U_1,U_2,h)=0.
   $$
   *Multi-Tick Lift:* Across a $k$-tick trajectory, lossless decomposition into $W_1\otimes W_2$ (each factor reading only its own local sub-history $H_{i,t-1}$) additionally requires the history-isolation conditions $I(Y_{1,t};H_{2,t-1}\mid H_{1,t-1},U_{1,t})=0$ and $I(Y_{2,t};H_{1,t-1}\mid H_{2,t-1},U_{2,t})=0$ at each tick $t$. Without them, single-tick factorization at every $h$ can still leak past cross-actions ($y_{2,2}=u_{2,2}\oplus u_{1,1}$ leaks $1$ full bit across ticks!).

3. **[Exact Identity — Finite-Interface Cut-Cost Decomposition].** Suppose we factor $W$ into $(W_1,W_2)$ linked by a deterministic finite interface message $M_{12}=f_1(U_1,Y_1,h)$ of width $B_{12}$ bits sent from subsystem $1$ to $2$ (with $Q_M(y_1,y_2\mid u_1,u_2,h):=P(y_1\mid u_1,h)\,P(y_2\mid u_2,M_{12},h)$). Expanding via the chain rule yields the **exact additive cut-cost identity**:
   $$
    \boxed{\mathbb E\!\left[D_{\rm KL,2}\!\left(W\,\big\Vert\,Q_M\right)\,\Big|\,h\right]
    = I(U_2;Y_1\mid U_1,h) + I\!\left(Y_2;\,(U_1,Y_1)\mid U_2,M_{12},h\right).}
   $$
   (With a bidirectional message $M_{21}=f_2(U_2,h)$ sent $2\to 1$ before $Y_1$, the first term becomes $I(U_2;Y_1\mid U_1,M_{21},h)$.) Setting $M_{12}$ constant recovers the 3-term sum above. Closing a one-way cut ($I(U_2;Y_1\mid U_1,h)=0$) losslessly forces the **exact minimum interface bandwidth**:
   $$
    \boxed{B_{12}\ge H(M_{12}\mid U_2,h)\ge I\!\left(Y_2;\,(U_1,Y_1)\mid U_2,h\right)=I(U_1;Y_2\mid U_2,h)+I(Y_1;Y_2\mid U_1,U_2,h).}
   $$

### 2.3 Sharp Counterexample — Reversible Shared-Bath World (Zero Action Cross-Talk, `1`-Bit Cut)

**[Sharp Counterexample / Failure Boundary]** Let $B\sim\mathrm{Unif}\{0,1\}$ be a shared hidden bath bit and $U_1,U_2\stackrel{\rm i.i.d.}{\sim}\mathrm{Unif}\{0,1\}$. Define
$$
 Y_1 = U_1\oplus B,\qquad Y_2 = U_2\oplus B.
$$
- **Axioms I–II Reversibility:** On the 5-bit boundary register $(U_1,U_2,Z_1^+,Z_2^+,B)\in\{0,1\}^5$, the transition $\Phi_\partial(U_1,U_2,Z_1^+,Z_2^+,B)=(U_1,U_2,Z_1^+\oplus U_1\oplus B,Z_2^+\oplus U_2\oplus B,B)$ is an exact involution ($\Phi_\partial^2=\mathrm{id}$, bijection on all $32$ states).
- **Zero Action Cross-Talk, Yet Factorization Fails:** Both (i) $I(U_1;Y_2\mid U_2)=0$ bits and (ii) $I(U_2;Y_1\mid U_1)=0$ bits vanish identically, while (iii) $I(Y_1;Y_2\mid U_1,U_2)=1$ full bit (since $Y_1\oplus Y_2=U_1\oplus U_2$). Parallel factorization $W_1\otimes W_2$ incurs **exact `1` bit** excess log-loss.
- **Sharp Bandwidth & Content Requirement:** The minimum interface width is $B_{12}=1$ bit. Sending $M_{12}=U_1\oplus Y_1=B$ closes the cut to **exact `0` excess bits**, whereas forwarding raw $Y_1$ alone (without $U_1$) leaves **exact `1` full bit** of loss because $U_1$ masks $B$.

### 2.4 Composition Contrast — Serial Dobrushin Contraction vs Feedback Emergence ($\Delta_{\rm couple}\gtrless 0$)

1. **[Conditional Theorem — Open-Loop Serial Dobrushin Contraction].** For finite channel $W_2:\mathcal Z\to\Delta_{\mathbb Q}(\mathcal Y)$ with Dobrushin coefficient $\eta_{\rm TV}(W_2):=\max_{z,z'}\mathrm{TV}(W_2(\cdot\mid z),W_2(\cdot\mid z'))\in[0,1]\cap\mathbb Q$, every upstream $W_1:\mathcal U\to\Delta_{\mathbb Q}(\mathcal Z)$ obeys
   $$
    \mathrm{TV}\!\left((W_2\circ W_1)(\cdot\mid u),(W_2\circ W_1)(\cdot\mid u')\right)
    \le \eta_{\rm TV}(W_2)\,\mathrm{TV}\!\left(W_1(\cdot\mid u),W_1(\cdot\mid u')\right),
   $$
   with equality attained when $W_1=\mathrm{id}$ (and $I(U;Y)\le\min(I(U;Z),I(Z;Y))$: serial open-loop composition can never create information).
2. **[Exact Identity — Feedback Coupling Synergy vs Redundancy/Interference].** For any coupled 2-port joint law on $(U_1,U_2,Y_1,Y_2)$, define the coupling emergence gap $\Delta_{\rm couple}:=I((U_1,U_2);(Y_1,Y_2))-[I(U_1;Y_1)+I(U_2;Y_2)]$. Expanding conditional entropies gives the **exact identity**:
   $$
    \boxed{\Delta_{\rm couple} = I(U_1;Y_2\mid Y_1)+I\!\left(U_2;\,(U_1,Y_1)\mid Y_2\right)-I(U_1;U_2).}
   $$
   - **Strict Emergent Synergy ($\Delta_{\rm couple}>0$):** Whenever $U_1\perp U_2$, $\Delta_{\rm couple}\ge 0$ unconditionally! Both the reversible shared-bath feedback ($Y_1=U_1\oplus B,Y_2=U_2\oplus B$) and coupled XOR ($Y_1=Y_2=U_1\oplus U_2$) achieve $I_1=I_2=0$ yet $I_{\rm joint}=1$, giving **$\Delta_{\rm couple}=+1$ full bit**; an additive sum bus ($Y_1=Y_2=U_1+U_2$) yields $I_1=I_2=\frac12,I_{\rm joint}=\frac32\Rightarrow\Delta_{\rm couple}=+\frac12$.
   - **Strict Redundancy / Interference ($\Delta_{\rm couple}<0$):** Under closed-loop feedback that correlates inputs ($U_1=U_2\sim\mathrm{Unif}\{0,1\}$ with $Y_1=U_1,Y_2=U_2$), $I_1=I_2=1$ and $I_{\rm joint}=1$, giving **$\Delta_{\rm couple}=-I(U_1;U_2)=-1$ bit $<0$**. Separately, relative to two uncoupled $1$-bit isolated ports ($I_1^{\rm iso}+I_2^{\rm iso}=2$), coupling onto the additive sum bus loses $\Delta_{\rm couple}^{\rm vs\,iso}=\frac32-2=-\frac12<0$ (and $-1$ on colliding XOR).

---

## 3. Theorem 3 — World–Agent Symmetry Breaking from Finite Damping ($b_1\gg b_2$)

### 3.1 Symmetric Coupled Adaptive Flows under `SHARED_MEMORY.md` (`C14`)

Consider **two structurally identical adaptive flows** $F_1\bowtie F_2$ interacting across a shared cut under Axioms I–III, with **zero** built-in "World" or "Agent" designation. Each flow $i\in\{1,2\}$ holds a resident $m$-bit convention/representation $D_i\in\{0,1\}^m$ that initially disagrees with the other flow on $k\in\{1,\dots,m\}$ bits ($H(D_1\oplus D_2)=k$). Each unresolved mismatch bit incurs joint service/prediction penalty $w\in\mathbb Q_{>0}$.

By Axiom II and [`SHARED_MEMORY.md`](SHARED_MEMORY.md#1-a-single-edit-under-the-three-axioms) (`C14`), replacing $D_i$ by $C_i$ via an isolated reversible update pays $J_i(C_i;D_i)=cH(C_i)+aH(C_i\mid D_i)+b_iH(D_i\mid C_i)$ (common rent $c$ cancels at fixed width $m$, common write price $a\ge 0$). Under Axiom II's finite shallow scratch/outlet capacity $K\in\{1,\dots,k-1\}$ ($K<k\le 2K$, `C03`) and hierarchical damping (`C14`: shallow damping $b_i>0$ within $K$ bits, deep topological damping $b_i+\Delta b$ with $\Delta b>0$ beyond $K$), editing $d_i\in\{0,\dots,k\}$ bits of flow $i$ costs
$$
 \Delta J_i(d_i) =
 \begin{cases}
  (a+b_i)\,d_i, & 0\le d_i\le K,\\
  (a+b_i)\,K + (a+b_i+\Delta b)(d_i-K), & K<d_i\le k.
 \end{cases}
$$
The joint Axiom III edit ledger over disjoint alignment edits $d_1,d_2\in\mathbb Z_{\ge 0}$ ($d_1+d_2\le k$) is
$$
 J_{\rm joint}(d_1,d_2) = w(k-d_1-d_2) + \Delta J_1(d_1) + \Delta J_2(d_2).
$$

### 3.2 Exact Four-Phase Rational Equilibrium Diagram & Smooth Damping-Ratio Law

1. **[Conditional Theorem — Exact Four-Phase World–Agent Symmetry Breaking].** Under the symmetric two-tier `SHARED_MEMORY` ledger above with $K<k\le 2K$ and full-alignment demand $w>a+\max(b_1,b_2)+\Delta b$ (or decoupling check $w<a+\min(b_1,b_2)$), the unique Axiom III global minimizer $(d_1^*,d_2^*)$ partitions $(w,b_1,b_2)$ into **four exact rational phases**:
   - **Phase 0 — Causal Decoupling ($w<a+\min(b_1,b_2)$):** $(d_1^*,d_2^*)=(0,0)$. Neither flow adapts.
   - **Phase 1 — Emergent World $F_1$ / Agent $F_2$ ($b_1-b_2>\Delta b$):** $(d_1^*,d_2^*)=(0,k)$. $F_1$ remains **strictly invariant** ("World") while $F_2$ absorbs $100\%$ of representation and alignment edits ("Agent"), strictly beating mutual co-adaptation by
     $$
      J_{\rm co} - J_{\rm uni}^{(2)} = (k-K)\big[(b_1-b_2)-\Delta b\big] > 0.
     $$
   - **Phase 2 — Mirror Symmetry: Niche Construction ($b_2-b_1>\Delta b$):** $(d_1^*,d_2^*)=(k,0)$. $F_2$ stays fixed while $F_1$ absorbs $100\%$ of edits (environment engineering / tool shaping), with exact mirrored saving $(k-K)[(b_2-b_1)-\Delta b]>0$.
   - **Phase 3 — Mutual Co-Adaptation / Protocol Emergence (`T18`, $|b_1-b_2|<\Delta b$):** Both flows edit within their shallow capacity: $(d_1^*,d_2^*)=(k-K,K)$ if $b_1>b_2$ (or $(K,k-K)$ if $b_2>b_1$; all shallow splits $d_1,d_2\le K,d_1+d_2=k$ tie when $b_1=b_2$), strictly beating **both** unilateral strategies by
     $$
      \min\!\big(J_{\rm uni}^{(1)},J_{\rm uni}^{(2)}\big) - J_{\rm co} = (k-K)\big[\Delta b - |b_1-b_2|\big] > 0.
     $$
   - **Exact Phase Boundary ($|b_1-b_2|=\Delta b$):** Unilateral adaptation and mutual co-adaptation tie identically ($J_{\rm uni}=J_{\rm co}$).

   *Proof.* In the full-alignment regime every bit is resolved ($d_1+d_2=k$). For $b_1\ge b_2$, moving one bit from $F_2$'s shallow tier ($d_2\le K$) to $F_1$ never reduces cost since $b_1\ge b_2$, so optimal $d_2^*\ge K$. Moving one bit from $F_2$'s deep tier ($d_2>K$, marginal cost $a+b_2+\Delta b$) to $F_1$'s shallow tier ($d_1<K$, marginal cost $a+b_1$) changes total cost by $(b_1-b_2)-\Delta b$, which is constant across all $k-K$ overflow bits. Its sign uniquely selects $(0,k)$ when $b_1-b_2>\Delta b$ and $(k-K,K)$ when $b_1-b_2<\Delta b$. Symmetry $1\leftrightarrow 2$ proves Phase 2; $w<a+\min(b_1,b_2)$ makes every marginal edit strictly increase $J_{\rm joint}$, proving Phase 0. $\square$

2. **[Exact Identity — Smooth Quadratic Congestion & Protocol Fee Threshold].** Replacing piecewise-linear tiers by convex quadratic damping $\Delta J_i(d_i)=ad_i+\frac12 b_id_i^2$ ($d_1,d_2\ge 0,d_1+d_2=k$) yields exact unique minimizer
   $$
    d_1^*=\frac{b_2}{b_1+b_2}\,k,\qquad d_2^*=\frac{b_1}{b_1+b_2}\,k,\qquad \frac{d_2^*}{d_1^*}=\frac{b_1}{b_2},
   $$
   with co-adaptation saving $J_{\rm uni}^{(2)}-J_{\rm co}^*=\frac{b_2^2 k^2}{2(b_1+b_2)}$. Adding an Axiom III bilateral handshake/protocol edit bill $K_{\rm proto}>0$ yields the exact rational symmetry-breaking threshold:
   $$
    \text{Unilateral World–Agent strictly beats Mutual Co-Adaptation}
    \iff \boxed{\frac{b_1}{b_2} > \frac{b_2 k^2}{2K_{\rm proto}} - 1.}
   $$

### 3.3 Sharp Counterexample — Premature Unilateral Adaptation Failure ($b_1<b_2$)

**[Sharp Counterexample / Failure Boundary]** Take $K=1,k=2,a=0,\Delta b=4,w=20$.
- **Role Inversion ($b_1=1,b_2=10$):** An agent that hardcodes "$F_1$ is the immutable World" and forces unilateral adaptation $(0,2)$ pays $J_{\rm uni}^{(2)}=24$, whereas true optimal role assignment $(2,0)$ (shaping the low-damping partner/medium $F_1$) pays $J_{\rm uni}^{(1)}=6$—a **`4x` cost blowup** (excess waste $=18$).
- **Near-Symmetric Damping ($b_1=4,b_2=5$, $|b_1-b_2|=1<\Delta b=4$):** Unilateral adaptation by $F_2$ pays $14$ and unilateral adaptation by $F_1$ pays $12$, while **mutual co-adaptation $(1,1)$ pays $9$**, strictly beating both unilateral roles!

Thus **World Modeling**, **Niche Construction**, and **Multi-Agent Protocol Emergence (`T18`)** are unified as exact damping phases of Axioms I–III without introducing any 4th axiom.

---

## 4. Cold Verification Summary (`checks/flow_equivalence_and_decomposition.py`)

Running `python -I -B research/jepa/checks/flow_equivalence_and_decomposition.py` executes `1,893` exact pure-stdlib checks (`fractions.Fraction` + exhaustive enumeration, exit `0`, `0` discrepancies):
- **T1 (`55` checks):** Contextual equivalence collapse ($\mathrm{TV}=1$ off-cone $\to 0$ in $W$, broken in $W'$), exhaustive $k=1..4$ TV telescoping & exact KL chain rule across $3\times 2\times 4$ world/flow pairs, exact $k\varepsilon$ slot-alarm sharpness ($k=1..5$), exact $1-(1-\varepsilon)^k$ latch bound, and both faces of the permission-cliff counterexample (reverse-cone $2\varepsilon$ amplification, $\varepsilon(k-1)$ regret, and `0` open-loop $\to \mathrm{TV}=1$ closed-loop collapse).
- **T2 (`48` checks):** Exact 3-term KL factorization identity & finite-interface cut-cost identity on correlated and product inputs, 32-state involution bijection check on reversible shared-bath world (`0` action cross-talk, `1` bit bath coupling, `0` vs `1` bit cut error for $M_{12}=U_1\oplus Y_1$ vs $Y_1$), Dobrushin serial contraction, exact $\Delta_{\rm couple}$ emergence identity ($+1, +\frac12, -1$), and multi-tick history-isolation leak check (`1` bit).
- **T3 (`1,790` checks):** Exhaustive integer minimization over all $(d_1,d_2)$ across `1,728` two-tier damping instances verifying all 4 phases & exact $|b_1-b_2|=\Delta b$ boundary ties, `60` quadratic damping-ratio + $K_{\rm proto}$ checks, and `2` premature-unilateral counterexample checks ($24$ vs $6$; $14,12$ vs $9$).

---

## 5. `[Implementation Proposal]` Suggested Layer 2A / 2B Operator Signatures (`registry/operator_registry.py`)

*Scope Note:* Implementation proposals translating Theorems 1–3 into `OCCAM-FLOW` without altering existing frozen Layer 1/2A modules.

1. **Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `ThreeConditionCutAuditor` (`op_id="L2A.three_condition_cut_auditor"`):**
   - Exact finite-sample auditor decomposing cross-subsystem cut excess log-loss into $I(U_1;Y_2\mid U_2,h)+I(U_2;Y_1\mid U_1,h)+I(Y_1;Y_2\mid U_1,U_2,h)$ plus multi-tick history leakage and computing the exact minimum interface bandwidth $B_{12}$ before authorizing parallel organ factorization $W_1\otimes W_2$.
2. **Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `ClosedLoopTelescopingGuard` (`op_id="L2A.closed_loop_telescoping_guard"`):**
   - Exact $k$-step closed-loop TV telescoping envelope & reachable-cone shift detector flagging when an open-loop $\varepsilon$-accurate surrogate enters an unvisited permission/trigger cone (`C04`, `C19`).
3. **Layer 2B (`L2B_Adaptive`, `mutable_online=True`) — `DampingPhaseRoleRouter` (`op_id="L2B.damping_phase_role_router"`):**
   - Online symmetry-breaking router measuring empirical reconfiguration damping asymmetry $|b_1-b_2|\gtrless\Delta b$ to switch cleanly between unilateral world-modeling, niche-shaping, and bilateral protocol co-adaptation (`T18`).
