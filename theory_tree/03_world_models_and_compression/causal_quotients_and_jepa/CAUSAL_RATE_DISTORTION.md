# Causal Rate-Distortion: World-Cancellation, Vertical–Horizontal Bifurcation, and Damped Hysteresis

> **Provenance.** Author: `XiaontOVO`; assisted by `Gemini 4 Neon (via Antigravity)`, continuing the formal theoretical program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms).
> **Cold Verification.** [`checks/causal_rate_distortion.py`](../checks/causal_rate_distortion.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `254` exact checks, `0` discrepancies).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Certified Empowerment](CERTIFIED_EMPOWERMENT.md) · [Shared Memory](SHARED_MEMORY.md) · [Growth by Continuation](GROWTH_BY_CONTINUATION.md) · [Flow Equivalence & Decomposition](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md)

## Position in the Theory Tower

| Question | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| Where does the Causal Rate-Distortion signal come from when oracle $G$ is never observed? | [`META_THEORY.md`](../../Meta/META_THEORY.md#theory-tower) (`C01`, `C05`, `C14`, `C22`) | Minimize $\mathcal L_G(W;\lambda)=\lambda H(W)+I(Y;G\mid W,U)$ ($\lambda=c/w$) using **only** port receipts without access to $G$. | The unobservable oracle floor $H(Y\mid G,U)$ cancels identically in every pairwise comparison, reducing optimization to port log-loss drops gated by `solve_ripr` (`C05`) and `ThreeConditionCutAuditor` (`C22`). |
| Does one knob $\lambda=c/w$ unify vertical refinement, horizontal factoring, and reverse compression? | [`SHARED_MEMORY.md`](SHARED_MEMORY.md#3-the-hierarchy-and-the-cost-of-storing-the-wrong-bits) (`C14`) & [`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) (`C22`) | Combine vertical entropy cost $\Delta H$, horizontal cut bandwidth $\Delta B_{\rm cut}$ / loss $I_{\rm cut}$, and reversible update damping $(a,b)$ in one $\lambda$-sweep. | On modular/linear demands, $\lambda$ sweeps an exact nested vertical/horizontal tower with a damped hysteresis loop ($\lambda_{\rm grow}=(c+a)/w>\lambda_{\rm evict}=(c-b)/w$), yet breaks sharply under coupled-XOR / hard-cap non-convexity and passive Noisy-TV mirages. |

---

## 0. Causal Rate-Distortion Objective (Axioms I–III)

Let $G$ denote the complete (unobservable) underlying world history behind the causal port (Axiom I), $U$ a declared intervention protocol chosen from accessible records, and $Y$ the accessible port response within the clean bath window. A candidate internal representation $W$ coarsens $G$ ($W\preceq G$) if $Y\perp W\mid(G,U)$ (Markov sufficiency: $W$ carries no future information outside $(G,U)$). For bit rent $c>0$, task weight $w>0$, and price ratio $\lambda:=c/w\in\mathbb Q_{>0}$, define the **Oracle Causal Rate-Distortion (CRD) functional**:
$$
 \mathcal L_G(W;\lambda) := \lambda H(W) + I(Y;G\mid W,U),
 \qquad
 W^*(\lambda) \in \arg\min_{W\preceq G} \mathcal L_G(W;\lambda).
$$
Here $I(Y;G\mid W,U)=H(Y\mid W,U)-H(Y\mid G,U)$ is the exact ideal excess log-loss (in bits) incurred by substituting $W$ for oracle $G$ (`THEOREM_REGISTER.md` `T0`).

---

## 1. Theorem 1 — Exact World-Cancellation & Port-Observable Gain Identity

1. **[Exact Identity — Nested World Cancellation].** Let $W\preceq W'\preceq G$ satisfy (i) deterministic coarsening $W=g(W')$ and (ii) no oracle leakage $Y\perp W'\mid(G,U)$ (automatic whenever $W'$ is computed strictly from past port transcripts). Then the unobservable world gap drop **cancels $G$ identically**:
   $$
    \boxed{
    I(Y;G\mid W,U)-I(Y;G\mid W',U)
    = I(Y;W'\mid W,U)
    = H(Y\mid W,U)-H(Y\mid W',U),}
   $$
   and the exact CRD objective improvement from refining $W\to W'$ is purely port-observable:
   $$
    \boxed{
    \mathcal L_G(W;\lambda)-\mathcal L_G(W';\lambda)
    = \big[H(Y\mid W,U)-H(Y\mid W',U)\big] - \lambda H(W'\mid W).}
   $$
   *Proof.* Since $W=g(W')$, $H(W')-H(W)=H(W',W)-H(W)=H(W'\mid W)$ and $H(Y\mid W,W',U)=H(Y\mid W',U)$. By $Y\perp W'\mid(G,U)$ (hence $Y\perp W\mid(G,U)$), $I(Y;G\mid W,U)=H(Y\mid W,U)-H(Y\mid G,U)$ and $I(Y;G\mid W',U)=H(Y\mid W',U)-H(Y\mid G,U)$. Subtracting eliminates $H(Y\mid G,U)$ identically, leaving $H(Y\mid W,U)-H(Y\mid W',U)=H(Y\mid W,U)-H(Y\mid W,W',U)=I(Y;W'\mid W,U)$. $\square$

2. **[Exact Identity — Arbitrary Non-Nested Candidates & Executable Predictors].** For **any** two (not necessarily nested) candidates $W_1,W_2\preceq G$ obeying $Y\perp W_i\mid(G,U)$, the same cancellation yields
   $$
    \mathcal L_G(W_1;\lambda)-\mathcal L_G(W_2;\lambda)
    =\big[H(Y\mid W_1,U)-H(Y\mid W_2,U)\big]-\lambda\big[H(W_2)-H(W_1)\big].
   $$
   For executable finite predictors $Q_i(Y\mid W_i,U)$ evaluated on the **same** port receipt stream (Axiom III fixed replay),
   $$
    \mathbb E\!\left[\log_2\frac{Q_2(Y\mid W_2,U)}{Q_1(Y\mid W_1,U)}\right]
    =\big[H(Y\mid W_1,U)-H(Y\mid W_2,U)\big]
     +\mathbb E[D_{\rm KL,2}(P_1\Vert Q_1)]-\mathbb E[D_{\rm KL,2}(P_2\Vert Q_2)].
   $$

**Operational Answer to Question (1) & Honest Scope Boundary.** The agent **never observes $G$**. Every comparison between proposed representations reduces exactly to port-measurable residual log-loss differences, provided two Layer 2A firewalls remain active:
- **Layer 2A `solve_ripr` (`C05`):** Restricts $Y$ to certified intervention-responsive channels ($B_\lambda>0$), defeating passive high-entropy mirages (Counterexample B).
- **Layer 2A `ThreeConditionCutAuditor` (`C22`):** Computes cross-cut excess log-loss $I_{\rm cut}=I(U_1;Y_2\mid U_2,h)+I(U_2;Y_1\mid U_1,h)+I(Y_1;Y_2\mid U_1,U_2,h)$ directly from joint port observations $(U_1,U_2,Y_1,Y_2)$ without oracle $G$.
- *Scope Boundary:* Cancelling $H(Y\mid G,U)$ determines **relative** superiority among tested proposals; it cannot certify that no untested hidden variable in $G$ remains unobserved (`META_THEORY.md` §2.2 Underdetermination).

---

## 2. Theorem 2 — Unified Vertical–Horizontal Bifurcation & Damped Hysteresis

**[Conditional Theorem]** *Premises:* Axioms I–III, port-certified causal channels ($B_\lambda>0$), and modular / supermodular linear demands (`SHARED_MEMORY.md` §3 `C14`) with $m$ controllable distinctions of bit-widths $h_j>0$, causal gains $g_j=\Delta I_{{\rm causal},j}>0$, and strictly ordered causal densities $\rho_1>\rho_2>\dots>\rho_m>0$ ($\rho_j:=g_j/h_j$). For any coupled two-port subsystem $(W_1,W_2)$, let horizontal factoring with finite cut message $M_{12}$ of width $B_{\rm cut}$ save $\Delta H_{\rm factor}:=H(W_{\rm joint})-[H(W_1)+H(W_2)+B_{\rm cut}]>0$ storage bits while incurring exact cross-cut excess log-loss $I_{\rm cut}(M_{12})$ (`C22`).

1. **Nested Vertical Refinement Tower ($\Delta B_{\rm cut}=0$).** Away from the finite threshold set $\{\rho_j\}$, the unique global CRD minimizer $W^*(\lambda)=\{j:\rho_j>\lambda\}$ is **strictly nested** as $\lambda=c/w$ decreases ($\lambda'<\lambda\implies W^*(\lambda)\preceq W^*(\lambda')$). In general, a proposed structural step with causal gain $\Delta I_{\rm causal}$ and total added bit cost $\Delta H+\Delta B_{\rm cut}>0$ strictly reduces $\mathcal L_G$ **if and only if**
   $$
    \boxed{\frac{\Delta I_{\rm causal}}{\Delta H+\Delta B_{\rm cut}} > \lambda = \frac{c}{w}.}
   $$
2. **Horizontal World-Factorization Bifurcation ($I_{\rm cut}$ vs $\Delta H_{\rm factor}$).** Comparing coupled $W_{\rm joint}$ against factored $(W_1,W_2,M_{12})$ gives
   $$
    \mathcal L_G(W_1,W_2,M_{12};\lambda) < \mathcal L_G(W_{\rm joint};\lambda)
    \iff \boxed{\frac{I_{\rm cut}(M_{12})}{\Delta H_{\rm factor}} < \lambda = \frac{c}{w}.}
   $$
   - When $I_{\rm cut}=0$ (exact 3-condition factorization, `C22`), horizontal factoring wins strictly at **every** $\lambda>0$.
   - When $I_{\rm cut}>0$, sweeping $\lambda$ down past $\lambda_{\rm couple}^*:=I_{\rm cut}(M_{12})/\Delta H_{\rm factor}$ smoothly bifurcates from parallel factored organs ($\lambda>\lambda_{\rm couple}^*$) to coupled joint representation ($\lambda<\lambda_{\rm couple}^*$).
3. **Damped Reverse Compression & Exact Hysteresis Loop (`C14`).** Under Axiom II's isolated reversible update with write price $a\ge 0$ and eviction damping $b>0$ (`SHARED_MEMORY.md` `C14`), dividing the `LedgerJ` objective $J(C;D)=cH(C)+wI(Y;G\mid C,U)+aH(C\mid D)+bH(D\mid C)$ by $w>0$ produces two strictly separated rational thresholds:
   $$
    \boxed{\lambda_{\rm grow}:=\frac{c+a}{w} \;>\; \lambda_{\rm evict}:=\frac{c-b}{w},\qquad \Delta\lambda_{\rm hyst}=\frac{a+b}{w}>0.}
   $$
   - **Descending $\lambda$ (growing from absent):** feature $j$ enters iff $\rho_j>\lambda_{\rm grow}=(c+a)/w$.
   - **Ascending $\lambda$ (reverse compression from resident):** feature $j$ survives across the hysteresis zone $\lambda_{\rm evict}\le\rho_j\le\lambda_{\rm grow}$ and is evicted only when $\rho_j<\lambda_{\rm evict}=(c-b)/w$.
   - Consequently, cycling $\lambda$ down and back up traces a **strictly path-dependent hysteresis loop** $W_\downarrow(\lambda)\subsetneq W_\uparrow(\lambda)$ on the band where $\rho_j\in[\lambda_{\rm evict},\lambda_{\rm grow}]$ (e.g. for $\rho=(\frac{9}{10},\frac{7}{10},\frac12,\frac15)$, $w=1,a=\frac{3}{20},b=\frac{7}{20}$ at $c=\frac12$: downward sweep admits $\{1,2\}$ while upward reverse compression retains all $\{1,2,3,4\}$!).

*Proof.* Under modular demands, $\mathcal L_G(S;\lambda)=\sum_j g_j+\sum_{j\in S}(\lambda h_j-g_j)$ separates additively by coordinate, proving unique nesting $S^*(\lambda)=\{j:\rho_j>\lambda\}$. Horizontal comparison follows by subtracting $\lambda H(W_{\rm joint})$ from $\lambda(H(W_{\rm joint})-\Delta H_{\rm factor})+I_{\rm cut}(M_{12})$. With update damping $(a,b)$, dividing the `LedgerJ` marginal saving $w g_j-(c+a)h_j$ (for $j\notin D$) and $(c-b)h_j-w g_j$ (for $j\in D$) by $w h_j$ yields $\rho_j>(c+a)/w$ for growth and $\rho_j<(c-b)/w$ for eviction. $\square$

---

## 3. Mandatory Sharp Counterexamples

### 3.1 Counterexample A — Non-Convex Coupled-XOR Deadlock & Hard-Cap Non-Monotonicity

**[Sharp Counterexample / Failure Boundary]** Greedy 1-bit refinement along $\lambda$ and hard capacity caps **both break** Theorem 2's nested single-bit sweep:
1. **Coupled-XOR Greedy Deadlock (`0` Marginal 1-Bit Gain, `1`-Bit Joint Jump):** Let $G=(X_1,X_2)\sim\mathrm{Unif}\{0,1\}^2$, $U\sim\mathrm{Unif}\{0,1\}$ independent, and $Y=U\oplus X_1\oplus X_2$.
   - Empty $W=\varnothing$: $H=0$, $I(Y;G\mid\varnothing,U)=1\Rightarrow\mathcal L_G(\varnothing;\lambda)=1$.
   - Any single bit $W=X_1$ or $W=X_2$: $I(Y;X_1\mid U)=I(Y;X_2\mid U)=0$ bits $\Rightarrow \mathcal L_G(X_i;\lambda)=\lambda+1>1$ for **every** $\lambda>0$! Greedy 1-bit $\lambda$-refinement deadlocks permanently at $W=\varnothing$.
   - Joint 2-bit **`CoFundEscrow`** jump $W'=(X_1,X_2)$: $H=2$, $I(Y;G\mid X_1,X_2,U)=0\Rightarrow\mathcal L_G((X_1,X_2);\lambda)=2\lambda<1$, strictly winning for every $\lambda\in(0,\frac12)$!
2. **Parity-Bundle Co-Growth Valley (`SHARED_MEMORY.md` §3):** With 3 unit-weight demands $\{X_1,X_2,X_1\oplus X_2\}$ on $\mathbb F_2^2$, every 1-bit linear subspace captures only $1$ bit ($\Delta\mathcal L=\lambda-1>0$), while the joint 2-bit plane captures $3$ bits ($\Delta\mathcal L=2\lambda-3<0$) across the entire interval $\lambda\in(1,\frac32)$.
3. **Hard-Cap Non-Monotonicity (`SHARED_MEMORY.md` §4 `C14`):** On $\mathbb F_2^3$ with demands $X(3),Y(3),X\oplus Y(3),Z(4)$, exhaustive enumeration over all $16$ subspaces proves the unique optimal $1$-bit record is $W^*(B=1)=\{Z\}$ (captured $=4$), whereas the unique optimal $2$-bit record is $W^*(B=2)=\langle X,Y\rangle$ (captured $=9$, strictly beating $\langle Z,X\rangle$ at $7$). Thus $W^*(B=1)\not\preceq W^*(B=2)$: lifting a hard cap forces complete eviction of $Z$.

### 3.2 Counterexample B — Passive High-Entropy Noisy-TV Mirage (`B_lambda = 0`)

**[Sharp Counterexample / Failure Boundary]** Let $G=(S_{\rm act},S_{\rm tv})\sim\mathrm{Unif}\{0,1\}^2$, $U\sim\mathrm{Unif}\{0,1\}$, and $E\sim\mathrm{Bern}(\frac18)$ independent. Define the 2-bit port observation $Y=(Y_{\rm act},Y_{\rm tv})$ by
$$
 Y_{\rm act} = U\oplus S_{\rm act}\oplus E \quad(\text{controllable noisy latch}),
 \qquad
 Y_{\rm tv} = S_{\rm tv} \quad(\text{uncontrollable deterministic Noisy-TV}).
$$
Compare the two 1-bit candidates $W_{\rm act}=S_{\rm act}$ and $W_{\rm tv}=S_{\rm tv}$ at $\lambda=\frac34$:
- **Un-gated port predictive gain $\Delta H_{\rm port}=H(Y\mid U)-H(Y\mid W,U)$:**
  - $W_{\rm tv}$ earns **exact `1.000000` bit** $> \lambda=\frac34$ $\implies$ **admitted**!
  - $W_{\rm act}$ earns $1-h_2(\frac18)\approx\mathbf{0.456436}$ **bits** $< \lambda=\frac34$ $\implies$ **rejected**!
  Un-gated CRD chases the passive Noisy-TV mirage while discarding the sole controllable physical variable.
- **Layer 2A `solve_ripr` Certified Empowerment Gate (`C05`):**
  - On $Y_{\rm tv}$ (both unconditioned and given $S_{\rm tv}$): $\sum_y\max_u P(Y_{\rm tv}=y\mid U=u,S_{\rm tv}=s)=1\implies B_\lambda(U\to Y_{\rm tv}\mid S_{\rm tv})=0$ bits (**exact zero** $\implies$ immediately rejected!).
  - On $Y_{\rm act}$: without $S_{\rm act}$, $\sum_y\max_u P(Y_{\rm act}=y\mid U=u)=1$ ($0$ bits); **with $S_{\rm act}$**, $\sum_y\max_u P(Y_{\rm act}=y\mid U=u,S_{\rm act}=s)=\frac74>1\implies\Delta B_\lambda(W_{\rm act})=1-h_2(\frac18)\approx +0.456436$ certified bits!
  Gating port gain by Layer 2A `solve_ripr` completely eliminates the Noisy-TV mirage without observing oracle $G$.

---

## 4. Cold Verification Summary (`checks/causal_rate_distortion.py`)

Running `python -I -B research/jepa/checks/causal_rate_distortion.py` executes `254` exact pure-stdlib checks (`fractions.Fraction` + exhaustive enumeration, exit `0`, `0` discrepancies):
- **T1 (`132` checks):** Exact world-cancellation identity across $4$ asymmetric rational worlds, $5$ nested pairs, $3$ non-nested pairs, $4$ rational $\lambda$ values, plus suboptimal executable predictor log-likelihood ratio decomposition.
- **T2 (`113` checks):** Exhaustive $16$-subset $\lambda$-sweep verifying unique strict nesting (`18` grid points), exact horizontal cut bifurcation (`40` checks), and complete downward+upward `LedgerJ` hysteresis loop (`55` checks confirming exact $\lambda_{\rm grow}=(c+a)/w$, $\lambda_{\rm evict}=(c-b)/w$, and strict path-dependent loop at $c=\frac12$).
- **Counterexample A (`7` checks):** Exact Coupled-XOR `0`-bit 1D deadlock vs 2-bit jump, parity-bundle valley on $\mathbb F_2^2$, and exhaustive $16$-subspace hard-cap non-monotonicity check on $\mathbb F_2^3$.
- **Counterexample B (`2` checks):** Exhaustive $16$-state verification of the Noisy-TV mirage (`1.000` vs `0.456436` un-gated) and exact `Fraction` `solve_ripr` column-max sums (`1` vs `7/4`).
