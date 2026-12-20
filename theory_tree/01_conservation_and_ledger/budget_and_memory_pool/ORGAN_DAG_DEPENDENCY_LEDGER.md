# Organ Dependency DAG Conservation, Lindahl Credit Flow & Dependency-Closed Eviction (`C46`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (**zero 4th axiom**). Directly closes `C42` Open Boundary 1 for arbitrary finite dependency DAGs (including shared-ancestor diamonds) without relaxing Axiom II bit conservation or Axiom III accountable edit admission.
> **Cold Verification.** [`checks/organ_dag_dependency_ledger.py`](../checks/organ_dag_dependency_ledger.py) (`python -I -B`, pure Python stdlib `fractions.Fraction` + exhaustive $2^{|V|}$ enumeration: `302` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon (`C01`–`C45`)](../../Meta/THEORY_CANON.md) · [`C13` Continuation Co-Growth](GROWTH_BY_CONTINUATION.md) · [`C14` Shared Memory](SHARED_MEMORY.md) · [`C37` Multi-Module Stability](MULTI_MODULE_STABILITY_CONSTRAINTS.md) · [`C42` Unified Lyapunov Master Ledger](UNIFIED_LYAPUNOV_MASTER_LEDGER.md)

---

## Position in the Theory Tower (Phase 1 Final Internal Closure · Track P1-5 / `C46`)

| Internal Closure Question | Prior Canon Boundary | Structural Move (Zero 4th Axiom) | Exact Closure Achieved |
| :--- | :--- | :--- | :--- |
| How does ONE scalar shadow price $\lambda$ coordinate **non-additive** organ pipelines (`Encoder -> Cell -> Dynamics -> {Critic, Option}` and shared-ancestor diamonds) where upstream organs have **zero direct utility**? | `C42` Theorem 2 requires Premise `(P1)` (additive separability); myopic node pricing starves upstream infrastructure (`-4 < 0`) or triggers `-22` collapse on eviction. | Restrict feasible configurations to the distributive lattice of **dependency-valid order ideals** $\mathcal{I}(G)$ and reduce $\max_{S \in \mathcal{I}(G)} \Phi(S; \lambda)$ to **Picard's $s$–$t$ Minimum Cut / Maximum Flow**. | **Theorem 1:** Exact equivalence to Picard max-flow (`5` topologies verified exhaustively against all $2^{|V|}$ subsets), **strict antitone nesting** $S_{\max}^*(\lambda_2) \subseteq S_{\min}^*(\lambda_1)$ in ONE scalar $\lambda$, exact rational breakpoints $\lambda_k = \rho(B_k) - c$, `0` clearing-cap inversions, and exact residual slack bound. |
| How can upstream zero-reward organs receive credit from downstream task heads **without double-counting** or subsidizing parasitic leaves, and how do damped edits avoid dangling broken organs? | Naive descendant-sum crediting fabricates `4×` fake utility (`104 vs 26`) and illegally admits `Parasite`; single-node eviction breaks downstream dependencies. | Route non-negative **Conservative Lindahl Credit Flows** $f_{v \to p} \ge 0$ upstream along $(p \to v)$ and replace single-node edits by **Dependency-Closed Atomic Edits** (`CoFundEscrow` ancestor co-grow + cascade descendant eviction). | **Theorem 2:** Exact conservation $\sum \tilde u_w \equiv \sum u_w$; **Hall / Max-Flow Duality** (primal-dual partner of Picard's network!) certifying self-support iff every upper-closed $U \subseteq S$ has $\Phi_{\rm raw}(U;\lambda) \ge 0$; exact damped swap decomposition; **Cascade-Safe Lyapunov Descent** (`0` dangling organs, `0` cycles). |
| Can ONE scalar shadow price solve arbitrary hard-cap $B_{\rm core}$ allocation on general organ DAGs in polynomial time? | `C14` §4 & `C42` Theorem 2.4 showed discrete knapsack integrality gaps on independent organs. | Prove **Strong NP-Hardness** even on depth-2 unit-width shared-ancestor DAGs via a 4-line $k$-Clique reduction, and separate the exact polytime frontier from bounded engineering packing. | **CE-2 & Engineering Table:** Explicit non-clearing cap gaps (`B_core = 6, 10, 7`), strict 4-way separation `Scalar(0) < Greedy(8) < Exact(10) < Dual(119/8)`, and Phase 2 solution (`Parametric Min-Cut + Bounded CoFundEscrow + Small-K B&B`). |

---

## 1. Organ Dependency DAG Model, Order Ideals & Exact Cut Identity

### 1.1 Finite Organ Dependency DAG & Realized Utility `[Exact Identity]`

Under Axioms I–III, let $G = (V, E)$ be a finite directed acyclic graph (DAG) of internal organs, where a directed edge $(p \to v) \in E$ means downstream organ $v \in V$ structurally requires upstream parent organ $p \in V$ to execute (e.g., `Encoder -> QuotientCell -> Dynamics -> {Critic, MacroOption}`, or a shared-ancestor diamond `Encoder -> {SpatialCell, TemporalCell} -> Dynamics -> {Critic, Option}`). Denote:
- Parents $\mathrm{Pa}(v) := \{p \in V : (p \to v) \in E\}$ and children $\mathrm{Ch}(w) := \{v \in V : (w \to v) \in E\}$;
- **Ancestor closure** $\mathrm{Anc}(v) := \{u \in V : \exists\text{ directed path } u \rightsquigarrow v\text{ in } G\}$ (with $v \in \mathrm{Anc}(v)$) and $\mathrm{Anc}(A) := \bigcup_{v \in A} \mathrm{Anc}(v)$;
- **Descendant cone** $\mathrm{Desc}(v) := \{w \in V : \exists\text{ directed path } v \rightsquigarrow w\text{ in } G\}$ (with $v \in \mathrm{Desc}(v)$) and $\mathrm{Desc}(A) := \bigcup_{v \in A} \mathrm{Desc}(v)$.

Each organ $v \in V$ carries strictly positive Axiom-III billed `FlatBitPool` width $h_v \in \mathbb{Q}_{>0}$, direct per-epoch operating utility $u_v \in \mathbb{Q}_{\ge 0}$ (homogenized net non-bit operating saving from `C42`, taking $T_{\rm life} = 1$ without loss of generality; upstream representation organs such as `Encoder` typically have $u_v = 0$), and global residence/damping prices $(c, a, b) \in \mathbb{Q}_{\ge 0}^3$ (optionally specialized per organ to $c_v, a_v, b_v \ge 0$ for `L2B.damping_spectrum_pool`), shared `FlatBitPool` shadow price $\lambda \in \mathbb{Q}_{\ge 0}$, and hard bit capacity $B_{\rm core} \in \mathbb{Q}_{\ge 0}$.

An organ $v \in S$ realizes its direct utility $u_v$ **if and only if** its entire ancestor closure is resident ($\mathrm{Anc}(v) \subseteq S$). Define the **dependency-valid order ideals** (downward-closed subsets of $G$), the **maximal valid interior** of any $S \subseteq V$, and the **effective realized utility**:
$$
 \mathcal{I}(G) := \big\{S \subseteq V : \forall (p \to v) \in E,\ v \in S \implies p \in S\big\}, \qquad
 \mathrm{Valid}(S) := \big\{v \in S : \mathrm{Anc}(v) \subseteq S\big\} \in \mathcal{I}(G),
 \tag{1.1}
$$
$$
 U_{\rm eff}(S) := \sum_{v \in \mathrm{Valid}(S)} u_v, \qquad
 \Phi(S; \lambda) := U_{\rm eff}(S) - \sum_{v \in S} (c_v + \lambda) h_v, \qquad
 H(S) := \sum_{v \in S} h_v.
 \tag{1.2}
$$
In `C42` Master Lyapunov Potential notation, shifting by the constant $\sum_{v \in V} u_v$ yields the **DAG Master Potential** on $S \in \mathcal{I}(G)$ (and $+\infty$ whenever $S \notin \mathcal{I}(G)$ or $H(S) > B_{\rm core}$):
$$
 \mathcal{L}_{\rm DAG}(S; \lambda) \;:=\; \sum_{v \in V} u_v - \Phi(S; \lambda) \;=\; \sum_{v \in S} (c_v + \lambda) h_v + \sum_{v \in V \setminus S} u_v \qquad \big(S \in \mathcal{I}(G),\ H(S) \le B_{\rm core}\big).
 \tag{1.3}
$$
For any subset $A \subseteq S$ inside an already-active ideal $S \in \mathcal{I}(G)$, define its **additive in-ideal surplus** $\Phi_{\rm raw}(A; \lambda) := \sum_{w \in A}[u_w - (c_w + \lambda)h_w]$ and **gross block density** $\rho(A) := (\sum_{w \in A} u_w) / H(A)$ (for $A \ne \varnothing$).

### 1.2 Structural Preliminaries: Distributive Lattice, Supermodularity & Dangling Dominance `[Exact Identity]`

1. **Distributive Lattice & Ideal–Filter Duality:** $\mathcal{I}(G)$ is closed under set union $\cup$ and set intersection $\cap$. For any $S \in \mathcal{I}(G)$ and $U \subseteq S$, $U$ is **upper-closed in $S$** ($\mathrm{Desc}(U) \cap S = U$) **if and only if** $S \setminus U \in \mathcal{I}(G)$; in that case $\Phi_{\rm raw}(U; \lambda) \equiv \Phi(S; \lambda) - \Phi(S \setminus U; \lambda)$.
2. **Strict Failure of `C42` Additive Premise `(P1)` (Supermodularity):** For all $A, B \subseteq V$ and every $v \in V$, $\mathbf{1}[\mathrm{Anc}(v) \subseteq A \cup B] + \mathbf{1}[\mathrm{Anc}(v) \subseteq A \cap B] \ge \mathbf{1}[\mathrm{Anc}(v) \subseteq A] + \mathbf{1}[\mathrm{Anc}(v) \subseteq B]$, so $U_{\rm eff}(A \cup B) + U_{\rm eff}(A \cap B) \ge U_{\rm eff}(A) + U_{\rm eff}(B)$ whenever $u_v \ge 0$ (strictly supermodular whenever any $u_v > 0$ has $|\mathrm{Anc}(v)| \ge 2$; verified across all `1,024` pairs on `WM5`).
3. **Lemma 1.1 (Dangling-Organ Dominance):** For EVERY subset $S \subseteq V$ and $c_v + \lambda \ge 0$, removing dangling (broken) organs $D(S) := S \setminus \mathrm{Valid}(S)$ gives $\Phi(\mathrm{Valid}(S); \lambda) - \Phi(S; \lambda) = \sum_{v \in D(S)} (c_v + \lambda) h_v \ge 0$ (strictly $> 0$ whenever $D(S) \ne \varnothing$ and $c_v + \lambda > 0$). Hence maximizing $\Phi(S; \lambda)$ over all $2^{|V|}$ subsets reduces without loss to $\mathcal{I}(G)$.

---

## 2. Theorem 1 — Picard Maximum-Weight Closure Reduction & Parametric Scalar Shadow-Price Monotonicity `[Exact Identity + Conditional Theorem]`

### 2.1 Picard Auxiliary Flow Network & Exact Cut-Capacity Identity `[Exact Identity]`

Fix any finite DAG $G = (V, E)$, shadow price $\lambda \in \mathbb{Q}_{\ge 0}$, and net node weights $w_v(\lambda) := u_v - (c_v + \lambda) h_v \in \mathbb{Q}$. Set $V_+(\lambda) := \{v \in V : w_v(\lambda) > 0\}$, $V_-(\lambda) := \{v \in V : w_v(\lambda) < 0\}$, and $W_+(\lambda) := \sum_{v \in V_+(\lambda)} w_v(\lambda)$. Construct **Picard's Auxiliary Flow Network** $\mathcal{N}(G, \lambda) = (V \cup \{s, t\}, A, \mathrm{cap}_\lambda)$:
- For each $v \in V_+(\lambda)$: directed arc $(s \to v)$ with finite capacity $\mathrm{cap}_\lambda(s, v) := w_v(\lambda) > 0$;
- For each $v \in V_-(\lambda)$: directed arc $(v \to t)$ with finite capacity $\mathrm{cap}_\lambda(v, t) := -w_v(\lambda) > 0$;
- For each dependency edge $(p \to v) \in E$ ("$v$ requires $p$"): **upstream** directed arc $(v \to p)$ with capacity $\mathrm{cap}_\lambda(v, p) := +\infty$ (or any rational sentinel $M_\infty > \sum_{v \in V} |w_v(\lambda)|$).

**Theorem 1A (Exact Picard Reduction & Optimal Closure Sublattice `[Exact Identity]`):**
*For every $s$–$t$ cut $(\{s\} \cup S,\; \{t\} \cup (V \setminus S))$ with $S \subseteq V$ and cut capacity $\mathrm{Cut}_\lambda(S)$:*
1. *$\mathrm{Cut}_\lambda(S) < +\infty \iff S \in \mathcal{I}(G)$ (dependency-valid order ideals correspond bijectively to finite-capacity $s$–$t$ cuts, including arbitrary shared-ancestor diamond DAGs).*
2. *For EVERY $S \in \mathcal{I}(G)$, the objective and cut capacity satisfy the literal algebraic identity:*
   $$
    \boxed{\Phi(S; \lambda) \;\equiv\; W_+(\lambda) - \mathrm{Cut}_\lambda(S), \qquad\text{hence}\qquad \max_{S \in \mathcal{I}(G)} \Phi(S; \lambda) \;=\; W_+(\lambda) - \mathrm{MaxFlow}\big(\mathcal{N}(G, \lambda)\big).}
    \tag{2.1}
   $$
3. *The optimal closure family $\mathcal{S}^*(\lambda) := \arg\max_{S \in \mathcal{I}(G)} \Phi(S; \lambda)$ is a non-empty sublattice of $\mathcal{I}(G)$ whose unique inclusion-minimal and inclusion-maximal elements are canonically read off the residual graph $G_f$ of ANY exact max-flow $f^*$:*
   $$
    S_{\min}^*(\lambda) = \big\{v \in V : s \rightsquigarrow_{G_f} v\big\}, \qquad
    S_{\max}^*(\lambda) = \big\{v \in V : v \not\rightsquigarrow_{G_f} t\big\}.
    \tag{2.2}
   $$

*Proof.* (1) An infinite-capacity arc $(v \to p)$ crosses from $\{s\} \cup S$ to $\{t\} \cup \bar S$ iff $v \in S$ and $p \notin S$, so no infinite arc crosses iff $S \in \mathcal{I}(G)$. (2) When $S \in \mathcal{I}(G)$, the only crossing arcs are $(s \to v)$ for $v \in \bar S \cap V_+(\lambda)$ and $(v \to t)$ for $v \in S \cap V_-(\lambda)$, giving
$$
 \mathrm{Cut}_\lambda(S)
 = \sum_{v \in \bar S \cap V_+(\lambda)} w_v(\lambda) + \sum_{v \in S \cap V_-(\lambda)} (-w_v(\lambda))
 = \Big(W_+(\lambda) - \sum_{v \in S \cap V_+(\lambda)} w_v(\lambda)\Big) - \sum_{v \in S \cap V_-(\lambda)} w_v(\lambda)
 = W_+(\lambda) - \Phi(S; \lambda).
$$
Max-Flow Min-Cut (exact in $\mathbb{Q}$ via strongly polynomial Edmonds–Karp) yields Eq. (2.1). (3) Since $\mathcal{I}(G)$ is closed under $\cup, \cap$ and $\Phi(\cdot; \lambda)$ is modular on $\mathcal{I}(G)$, any $S_1, S_2 \in \mathcal{S}^*(\lambda)$ obey $\Phi(S_1 \cup S_2; \lambda) + \Phi(S_1 \cap S_2; \lambda) = \Phi(S_1; \lambda) + \Phi(S_2; \lambda) = 2\Phi^*(\lambda)$, forcing $S_1 \cup S_2, S_1 \cap S_2 \in \mathcal{S}^*(\lambda)$; standard residual-cut duality identifies $S_{\min}^*$ and $S_{\max}^*$ uniquely. $\square$

### 2.2 Exact Parametric Monotonicity in ONE Scalar Shadow Price $\lambda$ `[Conditional Theorem]`

**Declared Premises:** Finite DAG $G = (V, E)$, strictly positive billed widths $h_v > 0$ ($\forall v \in V$), and rational utility/rent parameters ($u_v, c_v \in \mathbb{Q}$). *(Does NOT require `C42` additive separability `(P1)`!)*

**Theorem 1B (Strict Scalar Antitone Nesting, Exact Rational Breakpoints & Clearing Strong Duality):**
1. **Strict Global Antitone Nesting:** *For ALL $\lambda_1 < \lambda_2$ and ANY optimal closures $S_1 \in \mathcal{S}^*(\lambda_1),\ S_2 \in \mathcal{S}^*(\lambda_2)$:*
   $$
    \boxed{S_2 \subseteq S_1 \qquad \text{(in particular, } S_{\max}^*(\lambda_2) \subseteq S_{\min}^*(\lambda_1) \text{ and } H(S_2) \le H(S_1)\text{)}.}
    \tag{2.3}
   $$
2. **Exact Finite Rational Breakpoint Chain:** *On $\lambda \in [0, \infty)$, there exist $m \le |V|$ exact rational breakpoints $0 \le \lambda_1 < \lambda_2 < \dots < \lambda_m$ and a strictly nested principal ideal chain $S_0 \supsetneq S_1 \supsetneq \dots \supsetneq S_m = \varnothing$ with upper-closed dropped blocks $B_k := S_{k-1} \setminus S_k \ne \varnothing$ such that:*
   $$
    \boxed{\lambda_k \;=\; \frac{\sum_{v \in B_k} (u_v - c_v h_v)}{H(B_k)} \;\stackrel{c_v \equiv c}{=}\; \rho(B_k) - c \;\in\; \mathbb{Q}, \qquad \rho(B_1) < \rho(B_2) < \dots < \rho(B_m).}
    \tag{2.4}
   $$
   *Exact Eisner–Severance divide-and-conquer computes all $m$ rational breakpoints in at most $2m + 1 \le 2|V| + 1$ exact `Fraction` max-flow solves with zero floating-point error.*
3. **Zero Clearing-Cap Inversions, Strong Duality & Exact Residual-Slack Bound:** *Let $H_k := H(S_k)$ ($H_0 > H_1 > \dots > H_m = 0$). Whenever $B_{\rm core} = H_k$ is a breakpoint clearing cap, $S_k$ is an exact global integer optimum of the constrained DAG problem with zero duality gap and zero block-density inversions:*
   $$
    \max_{S \in \mathcal{I}(G),\ H(S) \le H_k} \Phi(S; 0)
    \;=\; \min_{\lambda \ge 0}\Big[\max_{S \in \mathcal{I}(G)} \Phi(S; \lambda) + \lambda H_k\Big]
    \;=\; \Phi(S_k; 0).
    \tag{2.5}
   $$
   *On ANY non-clearing cap $H_k < B_{\rm core} < H_{k-1}$ ($k \ge 1$), the scalar clearing solution $S_k$ obeys the exact residual-slack optimality bound (with strict inequality $<$ whenever $\lambda_k > 0$, and exact $0$ gap if $\lambda_k = 0$):*
   $$
    0 \;\le\; \Phi(S_{\rm opt}; 0) - \Phi(S_k; 0) \;\le\; \lambda_k\big(B_{\rm core} - H_k\big) \;\le\; \lambda_k\big(H_{k-1} - H_k\big) \;=\; \Phi_{\rm raw}(B_k; 0).
    \tag{2.6}
   $$

*Proof.* (1) Since $S_1 \cup S_2, S_1 \cap S_2 \in \mathcal{I}(G)$ and $\Phi$ is additive on $\mathcal{I}(G)$, optimality of $S_1$ at $\lambda_1$ gives $\Phi_{\rm raw}(S_2 \setminus S_1; \lambda_1) = \Phi(S_1 \cup S_2; \lambda_1) - \Phi(S_1; \lambda_1) \le 0$, while optimality of $S_2$ at $\lambda_2$ gives $\Phi_{\rm raw}(S_2 \setminus S_1; \lambda_2) = \Phi(S_2; \lambda_2) - \Phi(S_1 \cap S_2; \lambda_2) \ge 0$. Subtracting yields $0 \le -(\lambda_2 - \lambda_1)\sum_{v \in S_2 \setminus S_1} h_v$. Since $\lambda_2 > \lambda_1$ and every $h_v > 0$, $S_2 \setminus S_1 = \varnothing$, proving $S_2 \subseteq S_1$. (2) Because $\mathcal{S}^*(\lambda)$ shrinks strictly across at most $|V|$ subsets and vanishes for $\lambda > \max_v(u_v/h_v - c_v)$, the piecewise-linear convex dual $\max_{S \in \mathcal{I}(G)} \Phi(S; \lambda)$ has $m \le |V|$ corners where $\Phi(S_{k-1}; \lambda_k) = \Phi(S_k; \lambda_k) \iff \Phi_{\rm raw}(B_k; \lambda_k) = 0$, giving Eq. (2.4). At any recursion step $(\lambda_{\rm lo}, S_{\rm lo} \supsetneq S_{\rm hi}, \lambda_{\rm hi})$, strict minimality of $S_{\rm lo} = S_{\min}^*(\lambda_{\rm lo})$ and maximality of $S_{\rm hi} = S_{\max}^*(\lambda_{\rm hi})$ guarantee $\lambda_{\rm lo} < \lambda_{\rm mid} < \lambda_{\rm hi}$, bounding max-flow calls by $2m + 1$. (3) For any $S \in \mathcal{I}(G)$ with $H(S) \le B_{\rm core}$ and any $\lambda \ge 0$, $\Phi(S; 0) = \Phi(S; \lambda) + \lambda H(S) \le \Phi(S_k; \lambda) + \lambda B_{\rm core} = \Phi(S_k; 0) + \lambda(B_{\rm core} - H_k)$; setting $B_{\rm core} = H_k$ with $\lambda = \lambda_k$ gives Eq. (2.5), while $H_k < B_{\rm core} < H_{k-1}$ with $\lambda = \lambda_k$ yields Eq. (2.6). $\square$

### 2.3 Exhaustive 5-Topology Verification Summary (`S2_T1`: `80` Exact Checks, `0` Discrepancies)

| Topology | $|V|$ | $2^{|V|}$ Subsets | Valid $|\mathcal{I}(G)|$ | Exact Rational Breakpoints $\lambda_k$ (Width Drop & Dropped Block $B_k$) | Brute-Force Match & Inversions |
| :--- | :-: | :-: | :-: | :--- | :---: |
| **`WM5`** (5-Node WM Branch) | `5` | `32` | `7` | `6/7` (`14 -> 0`, `{E,C,D,Critic,Option}`) | `100%` exact · `0` inv. |
| **`Diamond6`** (Shared-Ancestor Diamond) | `6` | `64` | `9` | `1/2` (`12 -> 10`, `{Option}`), `6/5` (`10 -> 0`, `{E,S,T,D,Critic}`) | `100%` exact · `0` inv. |
| **`DoubleDiamond7`** (Multi-Stage) | `7` | `128` | `15` | `1/4` (`16 -> 12`, `{AuxLeaf}`), `1` (`12 -> 6`, `{PathR,MidFuse,FuseHead}`), `11/3` (`6 -> 0`, `{RootEnc,PathL,CoreHead}`) | `100%` exact · `0` inv. |
| **`Complex8`** (Overlapping Ancestors) | `8` | `256` | `27` | `1` (`17 -> 6`, `{E2,M2,M3,H2,H3}`), `2` (`6 -> 0`, `{E1,M1,H1}`) | `100%` exact · `0` inv. |
| **`TieLattice6`** ($\lambda=0$ & 4-Ideal Tie) | `6` | `64` | `16` | `0` (`11 -> 8`, `{Z0}`), `1` (`8 -> 4`, `{B,C}` 4-ideal sublattice), `3/2` (`4 -> 0`, `{R,A}`) | `100%` exact · `0` inv. |

---

## 3. Theorem 2 — Conservative Lindahl Credit Flow & Dependency-Closed Atomic Edits `[Exact Identity + Conditional Theorem]`

### 3.1 Zero-Double-Counting Credit Conservation & Upper-Closed Flux Identity `[Exact Identity]`

Fix any active dependency-valid order ideal $S \in \mathcal{I}(G)$ with induced edge set $E_S := \{(p \to v) \in E : p, v \in S\}$. A **downstream-to-upstream Lindahl credit flow** is any non-negative edge vector $f = \{f_{v \to p}\}_{(p \to v) \in E_S} \in \mathbb{Q}_{\ge 0}^{E_S}$ transferring credit from dependent child $v$ up to required parent $p \in \mathrm{Pa}(v)$. Define the **attributed utility** of every organ $w \in S$:
$$
 \boxed{\tilde u_w(f) \;:=\; u_w \;+\; \sum_{v \in \mathrm{Ch}(w) \cap S} f_{v \to w} \;-\; \sum_{p \in \mathrm{Pa}(w)} f_{w \to p}.}
 \tag{3.1}
$$

**Theorem 2A (Exact Flow Conservation & One-Way Upper-Closed Flux `[Exact Identity]`):**
*For EVERY non-negative credit flow $f \in \mathbb{Q}_{\ge 0}^{E_S}$:*
1. **Zero-Double-Counting Global Conservation:**
   $$
    \boxed{\sum_{w \in S} \tilde u_w(f) \;\equiv\; \sum_{w \in S} u_w \qquad \text{(identically; every } f_{v \to p} \text{ enters } p \text{ with } +1 \text{ and } v \text{ with } -1\text{)}.}
    \tag{3.2}
   $$
2. **One-Way Upper-Closed Flux Bound:** *For EVERY upper-closed subset $U \subseteq S$ ($\mathrm{Desc}(U) \cap S = U$), no edge $(p \to v) \in E_S$ enters $U$ from $S \setminus U$, so $U$ can only export credit upstream:*
   $$
    \sum_{w \in U} \tilde u_w(f)
    \;=\; \sum_{w \in U} u_w \;-\; \sum_{\substack{(p \to v) \in E_S \\ p \in S \setminus U,\ v \in U}} f_{v \to p}
    \;\le\; \sum_{w \in U} u_w.
    \tag{3.3}
   $$

### 3.2 Existence of Self-Supporting Lindahl Credit Flow (Max-Flow / Hall Duality) `[Exact Identity + Conditional Theorem]`

Fix an active ideal $S \in \mathcal{I}(G)$ and per-organ rent floors $q_w := (c_w + \lambda) h_w$ (or damped retention floors $q_w^{\rm evict} := (c_w + \lambda - b_w) h_w$). Set $w_v := u_v - q_v$, partition $S_+ := \{v \in S : w_v > 0\}$ and $S_- := \{v \in S : w_v < 0\}$, let total upstream deficit be $D_{\rm req} := \sum_{v \in S_-} (-w_v)$, and form the **Lindahl Feasibility Network** $\mathcal{M}(S, \lambda)$—literally Picard's network restricted to the induced sub-DAG $G[S]$ (edges $(s \to v)$ of capacity $w_v$ for $v \in S_+$, $(v \to t)$ of capacity $-w_v$ for $v \in S_-$, and $(v \to p)$ of capacity $+\infty$ for $(p \to v) \in E_S$).

**Theorem 2B (Lindahl Self-Support $\iff$ Upper-Closed Hall Condition $\iff$ Picard Primal-Dual Witness):**
*For any active order ideal $S \in \mathcal{I}(G)$ and shadow price $\lambda \ge 0$, the following four conditions are **strictly equivalent**:*
1. **Self-Supporting Lindahl Credit Flow:** *There exists $f \in \mathbb{Q}_{\ge 0}^{E_S}$ satisfying $\tilde u_w(f) \ge (c_w + \lambda) h_w$ for EVERY $w \in S$ (including zero-direct-reward `Encoder`, `Cell`, `Dynamics`).*
2. **Upper-Closed Self-Sufficiency (Hall Condition):** *For EVERY upper-closed subset $U \subseteq S$,*
   $$
    \boxed{\sum_{w \in U} u_w \;\ge\; \sum_{w \in U} (c_w + \lambda) h_w \qquad\Longleftrightarrow\qquad \Phi_{\rm raw}(U; \lambda) \;\ge\; 0.}
    \tag{3.4}
   $$
3. **Sub-Ideal Optimality (No Parasitic Filter):** *$\Phi(S; \lambda) = \max_{S' \in \mathcal{I}(G),\ S' \subseteq S} \Phi(S'; \lambda)$.*
4. **Max-Flow Saturation:** *$\mathrm{MaxFlow}\big(\mathcal{M}(S, \lambda)\big) = D_{\rm req}$.*

*Moreover:*
- **Constructive Witness & Parasitic Certificate:** *Whenever $\mathrm{MaxFlow} = D_{\rm req}$, the exact rational max-flow values $f_{v \to p}^*$ along $(v \to p)$ directly construct a self-supporting Lindahl flow with $\sum \tilde u_w = \sum u_w$. Whenever $\mathrm{MaxFlow} < D_{\rm req}$, the minimum-cut complement $U^* := S \setminus \{v \in S : s \rightsquigarrow_{G_f} v\}$ is the exact **maximally parasitic upper-closed cone** obeying $\Phi_{\rm raw}(U^*; \lambda) = \mathrm{MaxFlow} - D_{\rm req} < 0$.*
- **Exact Breakpoint-Ceiling Corollary (`Corollary 2.1`):** *Every optimal Picard closure $S^*(\lambda)$ automatically admits a constructive self-supporting Lindahl flow. Under uniform rent $c$, an active ideal $S \ne \varnothing$ admits a self-supporting Lindahl flow at shadow price $\lambda$ **iff** $\lambda \le \mu(S) := \min_{\varnothing \ne U \subseteq S,\ \text{upper}} \rho(U) - c$, where $\mu(S)$ equals the exact next parametric withdrawal breakpoint of $S$!*

*Proof.* Every finite-capacity $s$–$t$ cut $(\{s\} \cup T,\; \{t\} \cup U)$ of $\mathcal{M}(S, \lambda)$ has $T \in \mathcal{I}(G[S])$ and $U := S \setminus T$ upper-closed in $S$, with exact cut capacity:
$$
 \mathrm{Cut}_{\mathcal{M}(S,\lambda)}(S \setminus U)
 = \sum_{v \in U \cap S_+} w_v + \sum_{v \in (S \setminus U) \cap S_-} (-w_v)
 = D_{\rm req} + \sum_{v \in U} w_v
 = D_{\rm req} + \Phi_{\rm raw}(U; \lambda).
 \tag{3.5}
$$
By Max-Flow Min-Cut, $\mathrm{MaxFlow}(\mathcal{M}(S, \lambda)) = D_{\rm req} + \min_{U\text{ upper}} \Phi_{\rm raw}(U; \lambda)$. Hence (4) $\iff$ (2) $\iff$ (3) (using $\Phi_{\rm raw}(U; \lambda) = \Phi(S; \lambda) - \Phi(S \setminus U; \lambda)$). For (4) $\implies$ (1): a flow of value $D_{\rm req}$ saturates every sink edge $(w \to t)$ ($w \in S_-$), giving $\tilde u_w = u_w + d_w = q_w$, while every donor $w \in S_+$ exports $x_{s,w} \le w_w$, keeping $\tilde u_w = u_w - x_{s,w} \ge q_w$. For (1) $\implies$ (2): immediate from Eq. (3.3). $\square$

### 3.3 Dependency-Closed Atomic Edits, Exact Swap Decomposition & Cascade-Safe Lyapunov Descent `[Exact Identity + Conditional Theorem]`

Under Axioms II–III, any transition $S \to S'$ between valid ideals $S, S' \in \mathcal{I}(G)$ pays the non-negative reversible edit barrier $\mathcal{D}_{\rm edit}(S'\mid S) := \sum_{v \in S' \setminus S} a_v h_v + \sum_{v \in S \setminus S'} b_v h_v \ge 0$ obeying exact Axiom-II conservation $\Delta H_+ - \Delta H_- = H(S') - H(S)$, and is admitted iff $S' \in \mathcal{I}(G)$, $H(S') \le B_{\rm core}$, and $\Delta\mathcal{J}_{\rm DAG}(S'\mid S; \lambda) := \Delta\mathcal{L}_{\rm DAG}(S'\mid S; \lambda) + \mathcal{D}_{\rm edit}(S'\mid S) < 0$.

1. **Atomic Ancestor Co-Grow (Generalized `CoFundEscrow`, `C13`):** Growing target organ(s) $A \subseteq V \setminus S$ MUST atomically co-fund $\Delta_+(A; S) := \mathrm{Anc}(A) \setminus S$ so $S'_+ = S \cup \Delta_+ \in \mathcal{I}(G)$, accepted iff:
   $$
    H(S) + H(\Delta_+) \le B_{\rm core} \qquad\text{AND}\qquad
    \sum_{w \in \Delta_+} \big[u_w - (c_w + \lambda + a_w) h_w\big] \;>\; 0.
    \tag{3.6}
   $$
2. **Cascade Descendant Eviction:** Evicting resident organ(s) $A \subseteq S$ MUST atomically price and remove the ENTIRE active descendant cone $\Delta_-(A; S) := \mathrm{Desc}(A) \cap S$ so $S'_- = S \setminus \Delta_- \in \mathcal{I}(G)$ (zero dangling broken organs), accepted iff:
   $$
    \sum_{w \in \Delta_-} \big[u_w - (c_w + \lambda - b_w) h_w\big] \;<\; 0.
    \tag{3.7}
   $$
3. **Exact Damped Swap Decomposition & 3-Zone DAG Hysteresis `[Exact Identity]`:** For ANY incumbent $S \in \mathcal{I}(G)$ and ANY target ideal $S' \in \mathcal{I}(G)$,
   $$
    \Delta\mathcal{J}_{\rm DAG}(S' \mid S; \lambda)
    \;\equiv\; \Delta\mathcal{J}_{\rm DAG}(S' \cup S \mid S; \lambda) + \Delta\mathcal{J}_{\rm DAG}(S' \cap S \mid S; \lambda)
    \;\equiv\; \sum_{v \in S} \tilde w_v(S;\lambda) - \sum_{v \in S'} \tilde w_v(S;\lambda),
    \tag{3.8}
   $$
   where $\tilde w_v(S;\lambda) := u_v - (c_v + \lambda - b_v)h_v$ for $v \in S$ and $u_v - (c_v + \lambda + a_v)h_v$ for $v \notin S$. Consequently:
   - Finding the globally best uncapped damped edit over ALL $S' \in \mathcal{I}(G)$ is **ONE Picard max-flow solve** with weights $\tilde w_v(S;\lambda)$;
   - Under uniform prices $(c, a, b)$ and non-binding cap, $S \in \mathcal{I}(G)$ is a **Damped DAG Hysteresis Equilibrium** (generalizing `C14`'s $c-b \le u \le c+a$) **if and only if** $\max_{\varnothing \ne I \in \mathcal{I}(G[V \setminus S])} \rho(I) \le c + \lambda + a$ **AND** $S$ admits a damped conservative Lindahl flow at floor $(c + \lambda - b) h_w$ ($\min_{\varnothing \ne U \subseteq S\text{ upper}} \rho(U) \ge c + \lambda - b$).
4. **Cascade-Safe Lyapunov Descent & Strict Finite-Edit Termination `[Conditional Theorem]`:** Starting from any valid feasible $S^{(0)} \in \mathcal{I}(G)$ ($H(S^{(0)}) \le B_{\rm core}$) at fixed $\lambda \ge 0$ with positive damping floor $\delta_{\min} := \min(a_{\min}, b_{\min})\min_v h_v > 0$, EVERY sequence of serialized accepted dependency-closed atomic edits maintains $S^{(t)} \in \mathcal{I}(G)$ (`0` dangling organs), satisfies strict descent $\mathcal{L}_{\rm DAG}(S^{(t)};\lambda) - \mathcal{L}_{\rm DAG}(S^{(t-1)};\lambda) < -\mathcal{D}_{\rm edit} \le -\delta_{\min} < 0$, forbids limit cycles (`0` thrashing), and halts in at most $N_{\rm edits} \le \min\{|\mathcal{I}(G)| - 1,\; \lfloor(\mathcal{L}_{\rm DAG}(S^{(0)};\lambda) - \mathcal{L}_{\min}(\lambda))/\delta_{\min}\rfloor\}$ edits (exhaustively verified across `144` full trajectories in `S3_T2`). $\square$

---

## 4. Sharp Counterexamples (`CE-1` & `CE-2`) `[Sharp Counterexample / Failure Boundary]`

### 4.1 CE-1 — 5-Node WM DAG + `Parasite` & 6-Node Shared-Ancestor Diamond (Starvation, Eviction Collapse, Double-Counting & Parametric Withdrawal)

#### CE-1A: Exact 5-Node WM DAG + `Parasite` ($c = 1, a = b = \frac{1}{2}$)
Consider the 5-organ World Model pipeline `Encoder(h=4, u=0) -> Cell(h=3, u=0) -> Dynamics(h=3, u=0) -> {Critic(h=2, u=16), Option(h=2, u=10)}` plus optional parasitic leaf `Parasite(h=5, u=1)` attached to `Dynamics`. At $\lambda = 0$, the exact global optimal order ideal is the 5-node WM $S^* = \{\text{Encoder}, \text{Cell}, \text{Dynamics}, \text{Critic}, \text{Option}\}$ ($H = 14$, $U = 26$, net $\Phi(S^*; 0) = 26 - 14 = \mathbf{+12}$), while admitting `Parasite` drops net utility by **`-4`** (`+12 -> +8`).

| Regime / Pricing Rule | Selected / Resulting State | True Net $\Phi(0)$ | Exact Mechanism & Quantified Failure / Cure |
| :--- | :--- | :---: | :--- |
| **1. Myopic Node-by-Node `C42` (Cold Start)** | $\varnothing$ (`0` organs) | **`0`** (vs **`+12`**) | `Encoder` scores $u - ch = 0 - 4 = \mathbf{-4 < 0}$ $\implies$ starved at root; `Cell`, `Dynamics`, `Critic`, `Option` never unlock (**`100%` value lost**). |
| **2. Myopic `C42` Eviction (From Active 5-Node)** | `{Cell, Dynamics, Critic, Option}` (4 dangling!) | **`-10`** ($\Delta = \mathbf{-22}$) | Evicting `Encoder` (`-4 < 0`) ignores downstream collapse: realized utility drops `26 -> 0` while 4 broken organs still pay `10` rent (`+12 -> -10`, exact **`-22`** destruction!). Cascade Eviction prices the entire cone $\Delta_- = S^*$ ($\Delta\mathcal{L}=+12, \mathcal{D}_{\rm edit}=+7, \Delta\mathcal{J}=\mathbf{+19 > 0}$) and **strictly rejects**. |
| **3. Naive Double-Counting** (credit full descendant cone $\sum_{d\in\mathrm{Desc}(v)} u_d$) | `S* U {Parasite}` (illegal admission!) | **`+8`** (`-4` loss) | `Encoder, Cell, Dynamics` EACH claim `26` (`26+26+26+16+10 = 104`, **`4.0×`** true `26`!). `Dynamics` retains fake surplus `26 - 3 = 23` and subsidizes `Parasite` (`23 + 1 - 5 = +19 > 0`), illegally admitting `Parasite` and destroying `-4` true utility. |
| **4. Exact Conservative Lindahl Flow + Picard + `CoFundEscrow`** | Exact 5-node $S^*$ (`Parasite` rejected!) | **`+12`** (**Optimal**) | Exact Lindahl flow satisfies $\sum \tilde u_w \equiv \mathbf{26}$ (`0` double-counting): at $\lambda = 0$, $f = \{(\text{Critic}\to\text{Dyn}): 10,\ (\text{Dyn}\to\text{Cell}): 7,\ (\text{Cell}\to\text{Enc}): 4\}$, $\tilde u = (4, 3, 3, 6, 10) \ge (4, 3, 3, 2, 2)$; at exact threshold $\lambda = \mathbf{6/7}$ (rent $\frac{13}{7}$/bit), $f = \{(\text{Critic}\to\text{Dyn}): \frac{86}{7},\ (\text{Opt}\to\text{Dyn}): \frac{44}{7},\ (\text{Dyn}\to\text{Cell}): 13,\ (\text{Cell}\to\text{Enc}): \frac{52}{7}\}$, $\tilde u = (\frac{52}{7}, \frac{39}{7}, \frac{39}{7}, \frac{26}{7}, \frac{26}{7})$, sum $= \frac{182}{7} = \mathbf{26}$! Adding `Parasite` yields Hall deficit **`4`** with exact witness $U^* = \{\text{Parasite}\}$. Under write damping $a = \frac{1}{2}$, `Critic` alone (`16 - 18 = -2`) and `Option` alone (`10 - 18 = -8`) BOTH fail, yet atomic bundle `CoFundEscrow({Critic, Option})` clears **`26 - 21 = +5 > 0`**! |

*Sharp Structural Finding on CE-1A Parametric Sweep:* Because `Option(h=2, u=10)` has standalone density $\rho(\text{Option}) = 5 > \frac{4}{3} = \rho(\{E, C, D, \text{Critic}\})$, `Option` is a **spine co-funding pillar** rather than a marginal leaf (without `Option`, `{E,C,D,Critic}` survives only to $\lambda = \frac{1}{3}$, whereas together they survive to $\lambda_1 = \frac{6}{7}$!). Thus on the verbatim CE-1A weights, Picard withdraws all 5 nodes atomically at $\lambda_1 = \frac{6}{7}$.

#### CE-1B: Exact Multi-Stage Nested Parametric Withdrawal (`Full -> Drop Option -> Drop All`) & Shared-Ancestor Diamond
Whenever a downstream head has marginal density strictly between base rent $c$ and the core spine density ($c < \rho(\text{Option}) < \rho(\text{Core})$), increasing scalar $\lambda$ triggers **exact multi-stage nested withdrawal**:
1. **5-Node Marginal-Option Variant** (`Critic(2, 24), Option(2, 3)` + `Parasite(5, 1)`, $c=1$):
   - $\lambda \in [0, \frac{1}{2})$: **Full 5-node** ($H = 14, U = 27$);
   - $\lambda \in (\frac{1}{2}, 1)$: **Drop `Option`** $\to \{E, C, D, \text{Critic}\}$ ($H = 12, U = 24$, breakpoint $\lambda_1 = \frac{3}{2} - 1 = \mathbf{1/2}$);
   - $\lambda > 1$: **Drop All** $\to \varnothing$ ($H = 0$, breakpoint $\lambda_2 = \frac{24}{12} - 1 = \mathbf{1}$).
2. **6-Node True Shared-Ancestor Diamond** (`Encoder(2,0) -> {SpatialCell(2,0), TemporalCell(2,0)} -> Dynamics(2,0) -> {Critic(2,22), Option(2,3)}` + `Parasite(5,1)`, $c=1$):
   - $\lambda \in [0, \frac{1}{2})$: **Full 6-node Diamond** ($H=12, U=25, \Phi(0)=+13$), sustained by split-and-reconverge Lindahl credit flow across BOTH diamond branches (`Dynamics -> SpatialCell: 4, Dynamics -> TemporalCell: 2, SpatialCell -> Encoder: 2, Critic -> Dynamics: 8`, $\sum \tilde u_w = \mathbf{25}$, `0` double-counting);
   - $\lambda \in (\frac{1}{2}, \frac{6}{5})$: **Drop `Option`** at $\lambda_1 = \mathbf{1/2}$ $\to$ 5-node Diamond ($H=10, U=22$; at $\lambda = 1$, branches conservatively forward `4` combined units to `Encoder` with $\sum \tilde u_w = \mathbf{22}$);
   - $\lambda > \frac{6}{5}$: **Drop All** at $\lambda_2 = \mathbf{6/5}$ $\to \varnothing$ (`Parasite` rejected for all $\lambda \ge 0$).

---

### 4.2 CE-2 — NP-Hard General-Cap DAG Knapsack Boundary & Engineering Solution `[Unsolvable / NP-Hard Boundary -> Engineering Solution]`

#### Proposition 4.1 (Strong NP-Hardness on Depth-2 Unit-Width Shared-Ancestor DAGs `[Conditional Theorem]`)
*Deciding whether $\max_{S \in \mathcal{I}(G),\ H(S) \le B_{\rm core}} \Phi(S; 0) \ge V_{\rm target}$ is **strongly NP-hard** even on depth-2 DAGs with uniform unit widths $h_v \equiv 1$ and $u_v \in \{1, 2\}$ ($c = 1$).*

*Proof (4-Line Reduction from $k$-Clique).* Given an undirected graph $H = (V_H, E_H)$ and integer $k \ge 2$, construct depth-2 DAG $G$ with upstream vertex nodes $v \in V_H$ ($h_v = 1, u_v = 1 \Rightarrow w_v = 0$) and downstream edge nodes $e = \{x, y\} \in E_H$ ($\mathrm{Pa}(e) = \{x, y\},\ h_e = 1, u_e = 2 \Rightarrow w_e = 1$), and set unary cap $B_{\rm core} := k + \binom{k}{2}$. For any ideal $S = A \cup F \in \mathcal{I}(G)$ ($A \subseteq V_H, F \subseteq E_H$) with $|A| + |F| \le k + \binom{k}{2}$, achieving $\Phi(S; 0) = |F| \ge \binom{k}{2}$ forces $|A| \le k$; since $S \in \mathcal{I}(G)$ requires both endpoints of every $e \in F$ to lie in $A$, $|F| \le \binom{|A|}{2} \le \binom{k}{2}$, so equality holds **iff** $|A| = k$ and $A$ is a $k$-clique in $H$. *(Verified exhaustively over all `1,024` subsets each on $K_3$-containing graph `max Phi = 3` vs triangle-free $C_5$ `max Phi = 2 < 3` at $k=3, B_{\rm core}=6$.)* $\square$

#### Concrete Non-Clearing Cap Integrality Gaps & Engineering Recovery (`S5_CE2`)
1. **CE-2A (6-Node Shared-Root DAG, $c = 1$):** `Root(1,0)` feeding `Branch A: SpineA(4,0)->HeadA(2,28)` ($\lambda_A = 3$), `Branch B: SpineB(2,0)->HeadB(2,15)` ($\lambda_B = \frac{11}{4}$), and `Branch C: HeadC(2,7)` ($\lambda_C = \frac{5}{2}$). Exact clearing caps are $H \in \{0, 7, 11, 13\}$ (`0` duality gap on all 4).
   - At non-clearing cap **$B_{\rm core} = 6 \in (0, 7)$**: NO scalar $\lambda \ge 0$ can hit any ideal of width in $(0, 7)$! Scalar min-cut clearing returns $\varnothing$ (**`0`**), exact Lagrangian dual upper bound is **`18`** (at $\lambda = 3$), and the exact integer DAG knapsack optimum is `{Root, SpineB, HeadB}` ($H = 5$, **`+10`**, strict duality gap **`8`**). Phase 2 Engineering (`Parametric Min-Cut + Bounded CoFundEscrow`) recovers the exact optimum **`+10`** (`100%` recovery)!
   - At non-clearing cap **$B_{\rm core} = 10 \in (7, 11)$**: Scalar clearing returns `{Root, Branch A}` ($H=7$, **`21`**), dual bound is **`117/4 = 29.25`** (gap `13/4`), while exact knapsack & Phase 2 Engineering pack `{HeadC}` into the `3`-bit residual slack to recover **`+26`** ($H = 9$, exact global optimum over all `64` subsets)!
2. **CE-2B (Honest Greedy-Approximation Gap at $B_{\rm core} = 7$):** On `Root(1,1)` feeding `BigA(7,24)` ($\lambda_3 = \frac{17}{8}$), `MedB(4,12)` ($\lambda_2 = 2$), and `PackC1(3,8), PackC2(3,8)` ($\lambda_1 = \frac{5}{3}$), at non-clearing $B_{\rm core} = 7 \in (0, 8)$ we obtain a strict 4-way separation:
   $$
    \underbrace{\mathbf{0}}_{\text{Scalar Clearing } S_3}
    \;<\; \underbrace{\mathbf{8}}_{\text{Parametric + Greedy CoFundEscrow } \{\text{Root}, \text{MedB}\}}
    \;<\; \underbrace{\mathbf{10}}_{\text{Exact DAG Knapsack / Small-}K\text{ B\&B } \{\text{Root}, C_1, C_2\}}
    \;<\; \underbrace{\mathbf{119/8}}_{\text{Lagrangian Dual UB}}.
   $$
   This sharply separates what scalar pricing proves vs. what greedy `CoFundEscrow` recovers vs. where NP-hardness requires bounded small-$K$ exact search (`|V| <= 16` live organ candidates in `OCCAM-FLOW v5`).

---

## 5. Phase 2 Minimal Blueprint (`OrganDAGLedger` for `OCCAM-FLOW v5`) `[Implementation Proposal]`

`OrganDAGLedger` extends `C42`'s write-locked Layer 2A `UnifiedLyapunovLedger` (`layer="L2A_Theorem"`, `mutable_online=False`, **pure Python stdlib `collections` + `dataclasses` + `fractions.Fraction` + `itertools`**, zero numpy/scipy/torch) to arbitrary finite organ dependency DAGs. When $E = \varnothing$, it reduces **verbatim** to `C42` (verified in `S6_BP`: exact breakpoints `[1, 3/2, 3, 4]` and `Slot+Critic = 34`). Reference implementation and `302`-check falsification suite live in [`checks/organ_dag_dependency_ledger.py`](../checks/organ_dag_dependency_ledger.py).

### Minimal Pure-Stdlib API Contract
- **Frozen Value Types:**
  - `OrganNode(organ_id, h_bits, u_direct, parents=(), c_override=None, a_override=None, b_override=None)` (rejects $h_v \le 0$, self-loops, unknown parents, and directed cycles via Kahn topological sort);
  - `DAGPrices(c_rent, a_write, b_evict, b_core)`;
  - `BreakpointEntry(lambda_bp, ideal_before, ideal_after, dropped_block, block_density)`;
  - `LindahlReceipt(feasible, total_u, total_u_tilde, flows, u_tilde, deficit, parasitic_cone)`;
  - `DAGEditDecision(accepted, status, edit_kind, delta_nodes, delta_l, d_edit, delta_j, h_after, active_after)` with exact status codes `{"ACCEPT", "HOLD_HYSTERESIS", "REJECT", "CAPACITY_BLOCKED", "DEPENDENCY_VIOLATION"}`.
- **Core Methods (8 Write-Locked Pure-Stdlib Primitives):**
  1. `ancestors(A)` / `descendants(A)` / `is_order_ideal(S)` / `valid_interior(S)`: Exact DAG closure operators enforcing zero dangling broken organs.
  2. `potential(S, lambda_t=0)` & `edit_barrier(S_old, S_new)`: Evaluates $\mathcal{L}_{\rm DAG}(S; \lambda_t)$ and $\mathcal{D}_{\rm edit}(S'\mid S)$ while asserting exact Axiom-II conservation $\Delta H_+ - \Delta H_- = H(S') - H(S)$.
  3. `solve_picard_closure(lambda_t=0, weights_override=None)`: Exact rational Edmonds–Karp max-flow (`cap=None` for exact $+\infty$) returning canonical `(S_min, S_max, phi_star, max_flow)`.
  4. `parametric_breakpoints(lam_min=0)`: Exact Eisner–Severance divide-and-conquer computing all exact rational withdrawal breakpoints $\lambda_1 < \dots < \lambda_m$ in $\le 2|V| + 1$ max-flow solves.
  5. `compute_lindahl_flow(S, lambda_t=0, use_damped_evict=False)`: Exact primal-dual Lindahl credit flow with zero double-counting ($\sum \tilde u_w \equiv \sum u_w$) or exact Hall-violating parasitic cone $U^*$.
  6. `evaluate_cogrow(S, targets, lambda_t=0)` & `evaluate_cascade_evict(S, targets, lambda_t=0)`: Dependency-closed atomic `CoFundEscrow` ancestor co-grow and cascade descendant eviction.
  7. `best_damped_edit(S, lambda_t=0)`: Single Picard max-flow solving $\arg\min_{S' \in \mathcal{I}(G)} \Delta\mathcal{J}_{\rm DAG}(S'\mid S; \lambda_t)$ across all co-grows, cascade evictions, and mixed swaps.
  8. `allocate_with_cap(b_core=None, allow_exact_small_k=0)`: Three-stage hard-cap allocator: (i) exact parametric min-cut clearing + dual upper bound, (ii) bounded `CoFundEscrow` greedy residual packing on $V \setminus S_{\rm clear}$, and (iii) optional exact small-$K$ search when $|V| \le K_{\rm exact}$ (`K_exact <= 16`).

---

## 6. Explicit Unsolvable-vs-Engineering Table & Cold Verification Summary

### 6.1 Unsolvable / NP-Hard Frontier vs. Exact Polytime & Engineering Solutions

| Problem / Regime | Complexity & Formal Status | Exact Boundary / Witness | Concrete Phase 2 Engineering Solution (`OCCAM-FLOW v5`) |
| :--- | :--- | :--- | :--- |
| **Unconstrained or Clearing-Cap DAG Allocation ($\max_{S \in \mathcal{I}(G)} \Phi(S; \lambda)$)** | **Exact Polytime (`SOLVED`)** (`Theorem 1A/1B`) | Exact on arbitrary finite DAGs (incl. shared-ancestor diamonds) at every $\lambda \ge 0$ and every clearing cap $B_{\rm core} = H_k$; `0` duality gap, `0` inversions. | Exact rational Picard Edmonds–Karp (`solve_picard_closure`) + Eisner–Severance breakpoints (`<= 2|V|+1` solves). |
| **Zero-Double-Counting Credit Attribution & Parasite Detection** | **Exact Polytime (`SOLVED`)** (`Theorem 2A/2B`) | Self-supporting flow exists iff every upper-closed $U \subseteq S$ has $\Phi_{\rm raw}(U; \lambda) \ge 0$; unique parasitic cone $U^*$ extracted on failure. | Constructive `compute_lindahl_flow` on $\mathcal{M}(S, \lambda)$ certifying $\sum \tilde u_w \equiv \sum u_w$ and feeding Layer 2A eviction guards. |
| **Uncapped Best Damped DAG Edit & Serialized Lyapunov Settling** | **Exact Polytime (`SOLVED`)** (`Theorem 2C`) | Exact swap decomposition Eq. (3.8) reduces all damped co-grows, cascade evictions & swaps to ONE Picard solve; `0` dangling organs, `0` limit cycles. | `best_damped_edit`, `evaluate_cogrow`, `evaluate_cascade_evict` with positive damping floor $\delta_{\min} > 0$. |
| **Arbitrary Non-Clearing Hard-Cap DAG Knapsack ($H_k < B_{\rm core} < H_{k-1}$)** | **Strongly NP-Hard (`UNSOLVABLE` in worst-case polytime unless $\mathrm{P}=\mathrm{NP}$)** (`CE-2`, Prop. 4.1) | Depth-2 unit-width $k$-Clique reduction; strict scalar cap jumps (`B_core=6, 10, 7`) and greedy gap `0 < 8 < 10 < 119/8`. | **3-Stage `allocate_with_cap`:** (1) Exact parametric min-cut clearing $S_k$ + dual UB certificate $\lambda_k(B_{\rm core}-H_k)$; (2) Bounded `CoFundEscrow` greedy residual packing (recovers `100%` on CE-2A `B_core=6,10`); (3) Exact branch-and-bound fallback when active organ count $|V| \le 16$. |
| **Dynamic Non-Additive / Non-DAG Operating Synergy (e.g. XOR `C24` CE-A) & Cyclic Organ Graphs** | **Outside Pure DAG Model (`Open / External Boundary`)** | Pure dependency DAG captures monotone prerequisite structure ($\mathrm{Anc}(v) \subseteq S$); cyclic feedback organs require Axiom-III positive-delay `d_e >= 1` unrolling or supernode contraction (SCC quotient). | Contract strongly connected cyclic organ loops into atomic SCC supernodes (`d_e >= 1`) before DAG ledger pricing; wrap cross-branch XOR synergies into explicit `CoFundEscrow` bundle targets (`C13`). |

### 6.2 Cold Verification Output (`checks/organ_dag_dependency_ledger.py`)

Executed cold with zero external dependencies (`python -I -B`, pure Python stdlib `fractions.Fraction`):
```text
ORGAN_DAG_DEPENDENCY_LEDGER_CHECK=PASS S1_MODEL=20 S2_T1=80 S3_T2=113 S4_CE1=39 S5_CE2=31 S6_BP=19 total=302
EXIT=0
```
- **`S1_MODEL` (`20` checks):** Distributive lattice closure ($\cup, \cap$), exact ideal–filter duality ($U$ upper in $S \iff S \setminus U \in \mathcal{I}(G)$), strict dangling-organ dominance, exact Picard cut-capacity identity across ALL $2^{|V|}$ subsets of `WM5` and `Diamond6`, and strict supermodularity of $U_{\rm eff}$ across all `1,024` subset pairs of `WM5`.
- **`S2_T1` (`80` checks):** Exhaustive $2^{|V|}$ brute-force cross-checks of Picard max-flow/min-cut, exact Eisner–Severance rational breakpoints, strict global antitone nesting $S_{\max}^*(\lambda_2) \subseteq S_{\min}^*(\lambda_1)$, exact strong duality on every clearing cap, and exact residual-slack bounds across `5` DAG topologies (`WM5`, `Diamond6`, `DoubleDiamond7`, `Complex8`, `TieLattice6`).
- **`S3_T2` (`113` checks):** Exact flow conservation & upper-closed flux inequality (`2`), exhaustive Hall / Max-Flow Duality across all `88` `(non-empty ideal, lambda)` instances (`40` on `WM6` + `48` on `Diamond7`), exact breakpoint-ceiling identity $\mu(S) \in \{\frac{6}{7}, \frac{1}{2}, \frac{6}{5}\}$ (`5`), exact damped swap decomposition & 3-zone DAG hysteresis equivalence (`6`), and `144` full Cascade-Safe Lyapunov descent trajectories across all ideals & schedules (`12`, `0` dangling organs, `0` cycles).
- **`S4_CE1` (`39` checks):** Verbatim CE-1A 5-node WM + `Parasite` (`-4` starvation, `0 vs +12`, `-22` myopic eviction collapse, `+19` cascade rejection, `104 vs 26` double-counting & illegal `Parasite` admission, exact Lindahl flows at $\lambda \in \{0, \frac{1}{3}, \frac{6}{7}\}$ summing to `26`, Hall deficit `4` on `Parasite`, damped `CoFundEscrow` joint bundle `+5`, atomic breakpoint $\frac{6}{7}$) + CE-1B multi-stage nested withdrawal (`Full -> Drop Option -> Drop All`) on both 5-node marginal variant ($\frac{1}{2}, 1$) and 6-node shared-ancestor diamond ($\frac{1}{2}, \frac{6}{5}$).
- **`S5_CE2` (`31` checks):** Exact depth-2 unit-width $k$-Clique reduction (`1,024` subsets each for $K_3$ vs $C_5$), CE-2A clearing (`0, 7, 11, 13`) and non-clearing caps (`B_core = 6`: `0 -> 10 <= 18`; `B_core = 10`: `21 -> 26 <= 117/4`), and CE-2B 4-way separation at `B_core = 7` (`0 < 8 < 10 < 119/8`).
- **`S6_BP` (`19` checks):** Cycle/self-loop/zero-width rejection, all `5` `DAGEditDecision` status codes, invalid/overflow `potential() == None`, exact Axiom-II conservation across swaps, heterogeneous `DampingSpectrumPool` overrides (`SlowEnc` vs `FastLeaf`), and verbatim reduction to `C42` when $E = \varnothing$.
