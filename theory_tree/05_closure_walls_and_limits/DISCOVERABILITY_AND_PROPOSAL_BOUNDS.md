# Discoverable Physical-World Priors, Proposal-Complexity Separation & Unsolvable-to-Engineering Matrix (`C47`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (**zero 4th axiom**). The four physical-world structural priors (`P-Loc`, `P-Sym`, `P-Hier`, `P-Sparse`) are strictly **explicit, Layer-2A-refutable world-class assumptions**, never a 4th axiom.
> **Cold Verification.** [`checks/discoverability_and_proposal_bounds.py`](../checks/discoverability_and_proposal_bounds.py) (`python -I -B`, pure Python stdlib `fractions.Fraction` + exhaustive finite enumeration: **`636`** exact checks including all `298` degree-`1,2,3` subsets of the $D=12, k=4$ flat-parity dark world, **`0`** discrepancies, `EXIT=0`).

[Theory Canon (`C01`–`C45`)](../../Meta/THEORY_CANON.md) · [Grand Closure Theorem](../../Meta/GRAND_CLOSURE_THEOREM.md) · [`C04` Prediction vs Permission](LAW_BINDING_AUTHORITY.md) · [`C27` Compute-Bounded Ledger](COMPUTE_BOUNDED_LEDGER.md) · [`C28` Sparse Higher-Order & Binding](SPARSE_HIGHER_ORDER_AND_BINDING.md) · [`C30` Learnability & Extrapolation](LEARNABILITY_AND_EXTRAPOLATION.md) · [`C31` Object Slots](OBJECT_SLOT_EMERGENCE.md) · [`C38` High-Dim Estimation](HIGH_DIM_ESTIMATION_CONSTRAINTS.md) · [`C41` Ecology & Inheritance](MULTIAGENT_ECOLOGY_AND_INHERITANCE.md) · [`C42` Master Ledger](UNIFIED_LYAPUNOV_MASTER_LEDGER.md)

---

## Position in the Theory Tower (Phase 1 Final Internal Closure · Track P1-6 / `C47`)

| Final Closure Question | Prior Canon Anchor | Structural Move (Zero 4th Axiom) | Exact Closure Achieved |
| :--- | :--- | :--- | :--- |
| `C42`–`C46` closed polynomial-time **verification & allocation** of candidate organs; can Axioms I–III also guarantee polynomial-time **hypothesis proposal / structure synthesis** for arbitrary worlds? | `C04`, `C27`, `C28`, `C30`, `C42`–`C46` | Separate the two-stage causal-discovery game into **Stage A (Audit/Verification)** vs **Stage B (Proposal/Structure Synthesis)** under finite $B_{\rm core}$ and $\tau$. | **§1 + Theorem 1:** Proves **exact exponential separation** — universal poly-time proposal is **provably UNSOLVABLE** inside Axioms I–III (`P_fail >= 1 - (Q+1)/|H|`, finite-$B_{\rm core}$ pigeonhole wall, and $\mathcal{V}_\tau$ fan-in cone blindness $I_{\mathcal{V}_\tau} = 0$). |
| Which explicit physical-world assumptions collapse proposal complexity from $\Omega(2^D)$ / $\Omega(\binom{D}{k})$ to polynomial / polylogarithmic without adding a 4th axiom? | `C28`, `C30`, `C31`, `C38`, `C41` | Isolate **4 orthogonal, Layer-2A-refutable world-class priors**: `P-Loc`, `P-Sym`, `P-Hier`, and `P-Sparse`. | **Theorem 2 + CE-1 + CE-2:** Proves exact rational speedups (`28×–2,482×` `P-Loc`, $|G|$ `P-Sym`, $O(kD)$ `P-Hier`, `45.4×–50.8×` `P-Sparse`); proves all `298` degree-`1..3` subsets of $D=12, k=4$ flat parity have exact **`0` MI & `0` RIPr** (`CE-1`), and dropping ANY single prior re-opens combinatorial/exponential blowup (`CE-2`). |
| What is the exact boundary between what Axioms I–III **prove** vs what Phase 2 (`OCCAM-FLOW v5`) must solve via **auditable engineering**? | `C29`, `C38`, `C39`, `C41`, `C42`–`C47` | Map every provably unsolvable / external wall to one concrete Layer 2B/3 engineering mechanism guarded fail-closed by Layer 2A. | **§5:** Delivers the complete **5-Wall Unsolvable-to-Engineering Translation Matrix** locking Phase 2 `OCCAM-FLOW v5` engineering choices honestly. |

---

## 1. Verification vs. Proposal Complexity Separation `[Exact Identity]`

Under Axioms I–III (`META_THEORY.md` §2.1), fix a $D$-channel causal port with inputs $X_t \in \{0,1\}^D$ (or clamped-idle actions $U_t \in \{-1,0,+1\}^D$) and responses $Y_t \in \mathcal{Y}$ within clean bath horizon $T \le N_b$, internal resident pool capacity $B_{\rm core} \in \mathbb{Z}_{\ge 0}$, per-tick compute budget $\tau \in \mathbb{Z}_{\ge 0}$ restricting executable predictors to $\mathcal{V}_\tau$ (`C27`), immutable anti-wireheading kernel $\mathcal{K}_{\min} = (K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$ (`C29`), and a finite candidate hypothesis family $\mathcal{H} \subseteq \{h : \{0,1\}^D \to \Delta(\mathcal{Y})\}$.

Formalize causal discovery as a **Two-Stage Game**:

1. **Stage A — Audit / Verification Operator $\mathsf{Audit}(h; \mathcal{T}_N, \mathcal{K}_{\min})$:**
   Given an **already-proposed** candidate local program $h \in \mathcal{H}$ ($H(h) \le B_{\rm core}, \tau(h) \le \tau$) and a recorded $N$-tick transcript $\mathcal{T}_N$ over a prospectively symbolized $K$-bin channel (`C26`), Layer 2A audits whether $h$ legally replaces incumbent $c_0$ via:
   - Replay & empirical distortion $L_{\rm emp}(h)$ (`C01`/`C27`): $O(N \cdot \tau(h))$ bit operations;
   - Certified empowerment & finite-sample margin (`C05`/`C38`): $O(N + K)$ exact operations (`solve_ripr` zero test $\sum_y \max_m q_m(y) > 1$ and $\Delta_{\rm RIPr}(N, K, \alpha)$);
   - Horizon, quantization, and safety invariants (`C25`/`C44`/`C45`): $O(K^2 + H(h))$ operations;
   - Master Lyapunov commit & shadow-price / parametric min-cut check (`C42`/`C46`): $\mathrm{poly}(|\mathcal{V}_{\rm org}|, N, B_{\rm core}, \tau)$.

   Consequently, **single-candidate verification complexity is strictly polynomial and completely independent of $|\mathcal{H}|$**:
   $$
    T_{\rm verify}(h; N, K, B_{\rm core}, \tau) \;=\; \mathrm{poly}(N, K, B_{\rm core}, \tau).
    \tag{1.1}
   $$

2. **Stage B — Proposal / Structure Synthesis Operator $\mathsf{Propose}(\mathcal{T}_Q, K_{\rm ref}) \to \hat h \in \mathcal{H}$:**
   Without an oracle supplying candidate $h^*$, the observer must synthesize a winning candidate $\hat h \in \mathcal{H}$ from $Q$ raw $D$-bit port queries (using only resident state $B_{\rm core}$, compute $\tau$, and private coins $K_{\rm ref}$) *before* $\mathsf{Audit}$ can certify it.

**Exact Discovery-Cost Decomposition `[Exact Identity]`:**
For any propose-then-verify discovery algorithm issuing $C_{\rm propose}(\mathcal{H}, \mathcal{A})$ synthesis work and handing $Q_{\rm audit}$ candidates to Layer 2A, the total Axiom-III acquisition bill (`C30` $C_{\rm learn}$) decomposes identically as
$$
 \boxed{
 C_{\rm discover}(\mathcal{H}, \mathcal{A})
 \;=\; \underbrace{C_{\rm propose}(\mathcal{H}, \mathcal{A})}_{\text{Structure synthesis (depends on } |\mathcal{H}| \text{ \& world priors)}}
 \;+\; \underbrace{Q_{\rm audit} \cdot C_{\rm verify}(N, K, B_{\rm core}, \tau)}_{\text{Poly-time Layer 2A audit (`C42`–`C46`)}}.}
 \tag{1.2}
$$
Define the **Proposal-to-Verification Separation Ratio** $\Sigma_{\rm PV}(\mathcal{H}) := Q_{\rm propose}^{\min}(\mathcal{H}) / T_{\rm verify}(h^*)$. Just as `C04` proved an information gap between *prediction* and *zero-error permission* ($3$ vs $8$ bits at $n=8$ anonymous affine ports, hit rate $\le \frac35$), Eq. (1.2) isolates an **exponential algorithmic separation** between **auditing** a proposed law (closed in polynomial time by `C42`–`C46`) and **synthesizing** that law from unstructured port streams (exceeding $10^6\times$ already at $D=32$ for parity families).

---

## 2. Theorem 1 — Universal NFL & Finite-`B_core` / $\mathcal{V}_\tau$ Proposal Impossibility `[Exact Identity + Boundary / Impossibility]`

**Statement.** *Strictly under Axioms I–III (no structural world priors), every adaptive proposer $\mathcal{A}$ (deterministic, or randomized using private coins $K_{\rm ref}$ independent of $h^*$) confronts three exact, unbreakable impossibility walls:*

### 2.1 Exact $r$-Elimination & Point-Test Minimax/Bayes Failure Floor `[Exact Identity + Boundary / Impossibility]`

Let $\mathcal{H}$ be any finite unstructured hypothesis class ($M := |\mathcal{H}| \ge 2$) under uniform prior $h^* \sim \mathrm{Unif}(\mathcal{H})$. Suppose each adaptive probe yields a non-default witness distinguishing at most $r \ge 1$ hypotheses in $\mathcal{H}$ (in particular, $r = 1$ for candidate point-testing, exact-$k$ lockout, capped-weight $k$-product, flat $k$-XOR degree-$\le k$ statistical queries, or flat parity black-box optimization). Then after $Q \ge 0$ adaptive probes:
$$
 \boxed{
 \max_{h^* \in \mathcal{H}} \Pr[\mathcal{A}(h^*) \ne h^*]
 \;\ge\; \Pr_{h^* \sim \mathrm{Unif}(\mathcal{H})}[\mathcal{A}(h^*) \ne h^*]
 \;\ge\; \left[1 - \frac{rQ + 1}{|\mathcal{H}|}\right]_+ .}
 \tag{2.1}
$$
For point-testing / 1-elimination ($r = 1$), Eq. (2.1) specializes to the exact tight floor
$$
 \boxed{
 P_{\rm fail}(Q) \;\ge\; 1 - \frac{Q + 1}{|\mathcal{H}|} \qquad (0 \le Q \le |\mathcal{H}| - 1),}
 \tag{2.2}
$$
attained with literal equality by deterministic enumeration without replacement. Moreover, under any **unrestricted** Axiom-I port returning $C$ response bits per tick ($\le 2^C$ branches per adaptive query), any depth-$Q$ decision tree has at most $2^{CQ}$ leaves, forcing the universal information-theoretic floor
$$
 \boxed{
 P_{\rm fail}^{\rm tree}(Q) \;\ge\; \left[1 - \frac{2^{CQ}}{|\mathcal{H}|}\right]_+,
 \qquad
 Q_{\rm zero\text{-}err} \;\ge\; \left\lceil \frac{\log_2 |\mathcal{H}|}{C} \right\rceil.}
 \tag{2.3}
$$

**Proof.** Fix any deterministic adaptive query tree $\mathcal{T}$ of depth $Q$. Trace the unique default-answer path $q_1, \dots, q_Q$: each step separates at most $r$ hypotheses from the default branch, so at most $rQ$ hypotheses exit before the default leaf, and at that leaf $\mathcal{T}$ guesses at most $1$ hypothesis correctly. Hence $\mathcal{T}$ succeeds on at most $rQ + 1$ hypotheses out of $M$, giving Bayes failure $\ge [1 - (rQ+1)/M]_+$. By Yao's minimax principle (every private-coin `K_ref` proposer is a convex mixture over deterministic trees), the same lower bound governs randomized Bayes failure and therefore minimax worst-case failure. Eq. (2.3) follows identically since a $2^C$-ary tree of depth $Q$ outputs at most $2^{CQ}$ distinct labels. $\square$

**Verbatim Exact Recoveries of Unstructured Families & Prior Canon Floors `[Exact Identity]`:**

| Hypothesis Family $\mathcal{H}$ | Cardinality $|\mathcal{H}|$ | Probe Regime | Exact Failure / Query Floor | Verified Canon Match |
| :--- | :---: | :--- | :--- | :--- |
| **Unstructured Boolean Truth Tables** $\{0,1\}^{\{0,1\}^D}$ | $2^{2^D}$ | Unrestricted 1-bit I/O queries $x_t \in \{0,1\}^D$ | Exact $P_{\rm fail}^{\rm IO}(Q) = 1 - 2^{-(2^D - Q)}$; exact zero-error $Q = 2^D$; **unseen-input Bayes error $\equiv \frac12$ identically for all $Q < 2^D$** | Exhaustively verified on all $16$ ($D=2$) & $256$ ($D=3$) truth tables |
| **Unstructured $k$-XOR Family** $\binom{[D]}{k}$ | $\binom{D}{k}$ | 1-elimination ($r=1$) | $P_{\rm fail}(Q) \ge 1 - \frac{Q+1}{\binom{D}{k}}$; worst-case $Q = \binom{D}{k} - 1$; Las Vegas mean $\frac{(M-1)(M+2)}{2M} = \frac{M+1}{2} - \frac{1}{M}$ | Recovers **`C28` Thm 1A** verbatim (`19` at $(6,3)$, `55` at $(8,3)$, `494` at $(12,4)$, `559` at $(16,3)$) |
| **Flat $n$-Bit Parity Family** $\{0,1\}^n$ | $2^n$ | 1-elimination ($r=1$) | $P_{\rm fail}(Q) \ge 1 - \frac{Q+1}{2^n}$; worst-case $2^n - 1$; full-verification mean **$\frac{2^n + 1}{2}$** (differs from no-final-verify mean by exact $\frac{1}{2^n}$) | Recovers **`C30` Thm A1** verbatim (`17/2`, `257/2`, `1025/2`, `65537/2` for $n=4,8,10,16$) |


### 2.2 Finite-`B_core` & $\mathcal{V}_\tau$ Representability Wall (`C01`/`C27`) `[Exact Identity + Boundary / Impossibility]`

Even when **infinite port samples** ($N \to \infty$) and **unbounded offline search** are granted, Axioms II–III impose two structural representability walls:

1. **Finite-`B_core` Pigeonhole Collision Floor (`C01`/`C03`):** A core register of $B_{\rm core}$ physical bits indexes at most $2^{B_{\rm core}}$ distinct executable causal programs. Whenever minimal hypothesis description length $\lceil \log_2 |\mathcal{H}| \rceil > B_{\rm core}$, exact identification collides on at least $|\mathcal{H}| - 2^{B_{\rm core}}$ worlds:
   $$
    \boxed{P_{\rm collision}(B_{\rm core}; \mathcal{H}) \;\ge\; \left[1 - \frac{2^{B_{\rm core}}}{|\mathcal{H}|}\right]_+ .}
    \tag{2.4}
   $$
   *(Example: on $D=3$ truth tables $|\mathcal{H}|=256$, $B_{\rm core} \in \{4, 6, 7\}$ forces collision floors $\frac{15}{16}, \frac{3}{4}, \frac{1}{2}$; on $D=12, k=4$ parity $|\mathcal{H}|=495$, $B_{\rm core}=8$ forces $\frac{239}{495} \approx 48.28\%$ irreducible collision.)*

2. **$\mathcal{V}_\tau$ Fan-In Cone Blindness Wall (`C27`):** Even when $h^*$ has a tiny $O(1)$-bit description fitting effortlessly inside $B_{\rm core}$, any fan-in-2 gate circuit in $\mathcal{V}_\tau^{{\rm gate},(r)}$ ($\tau$ gates, $r$-wire readout) has input dependency cone bounded by $|V_{\rm in}| \le \tau + r$ (`C27` Lemma 1.2). If the true causal law is a uniform $k$-bit parity $Y = \bigoplus_{i \in S^*} X_i$ with $k > \tau + r$ (e.g., $k=4, \tau=2, r=1 \implies |V_{\rm in}| \le 3 < 4$), then **every** $\mathcal{V}_\tau$-computable predictor depends on at most $\tau + r < k$ coordinates and is strictly independent of $Y$:
   $$
    \boxed{
    |V_{\rm in}| \le \tau + r < k
    \;\Longrightarrow\;
    \forall f \in \mathcal{V}_\tau,\ \Pr[f(X) = Y] = \frac{1}{2}
    \;\Longrightarrow\;
    I_{\mathcal{V}_\tau}(Y; X) \;=\; 0 \text{ bits identically.}}
    \tag{2.5}
   $$
   *(Verified exhaustively across all $\binom{4}{3} \times 2^{2^3} = \mathbf{1,024}$ Boolean predictors of $\le 3$ coordinates against 4-bit parity: every single predictor scores exact `8/16 = 1/2` and exact `0` $\mathcal{V}_2$-information!)*

### 2.3 Explicit Classification `[Boundary / Impossibility]`

> **Theorem 1 Conclusion:** **Universal polynomial-time hypothesis generation / causal structure synthesis for arbitrary worlds is mathematically UNSOLVABLE inside Axioms I–III.** No clever Layer 2A ledger, Lyapunov potential, or reversible-cut accounting rule can bypass Eq. (2.1)–(2.5) without restricting the world class $\mathcal{H}_{\rm phys} \subset \mathcal{H}_{\rm all}$.

---

## 3. Theorem 2 — The 4 Explicit Physical-World Structural Priors Restoring Polynomial Discoverability `[Conditional Theorem]`

**Methodological Discipline (Zero 4th Axiom):** The four structural priors below are **NOT** a 4th axiom. They are **explicit, falsifiable world-class assumptions** characterizing structured physical environments. If an environment satisfies them, proposal complexity collapses from exponential $\Omega(2^D)$ / $\Omega(\binom{D}{k})$ to polynomial / polylogarithmic; if an environment violates any prior, Layer 2A (`C05`, `C22`, `C28`, `C30`, `C38`) detects and refutes it fail-closed without hallucinating false certainty (§3.5).

### 3.1 Prior 1 · `P-Loc` (Spatial Locality: Bounded Interaction Radius $r_0$ & Degree $d_0$)

- **World-Class Premise:** The $D$ state/port sites reside on a discrete lattice (canonical case: 1D cyclic ring $\mathbb{Z}_D$ with $2r_0 + 1 \le D$) such that every $d_0$-body causal interaction anchored at site $i \in [D]$ couples only to $d_0 - 1$ partner sites inside its radius-$r_0$ causal light cone $N_{r_0}(i) \setminus \{i\}$ ($|N_{r_0}(i) \setminus \{i\}| = 2r_0$).
- **Exact Complexity Collapse `[Conditional Theorem]`:** Neighbor-tuple search collapses from unstructured $\binom{D}{d_0} = \Theta(D^{d_0})$ to linear-in-$D$ local search $D \cdot \binom{2r_0}{d_0 - 1} = \Theta(D)$ (and per-site anchored search from $\binom{D-1}{d_0-1}$ to $\binom{2r_0}{d_0-1} = O(1)$), yielding the exact rational speedup ratio:
  $$
   \boxed{
   \rho_{\rm Loc}(D, r_0, d_0)
   \;:=\; \frac{\binom{D}{d_0}}{D \cdot \binom{2r_0}{d_0 - 1}}
   \;=\; \frac{(D-1)(D-2)\cdots(D-d_0+1)}{d_0! \cdot \binom{2r_0}{d_0 - 1}}
   \;=\; \Theta\!\left(D^{d_0 - 1}\right),
   \qquad
   \rho_{\rm Loc}^{\rm site} \;=\; \frac{\binom{D-1}{d_0-1}}{\binom{2r_0}{d_0-1}} \;=\; d_0 \cdot \rho_{\rm Loc}.}
   \tag{3.1}
  $$

| $(r_0, d_0)$ | $D = 16$ Global / Local (`Exact Ratio`) | $D = 32$ Global / Local (`Exact Ratio`) | $D = 64$ Global / Local (`Exact Ratio`) |
| :---: | :---: | :---: | :---: |
| $(1, 3)$ | $560 / 16 = \mathbf{35\times}$ | $4,960 / 32 = \mathbf{155\times}$ | $41,664 / 64 = \mathbf{651\times}$ |
| $(2, 3)$ | $560 / 96 = \mathbf{35/6 \approx 5.83\times}$ | $4,960 / 192 = \mathbf{155/6 \approx 25.83\times}$ | $41,664 / 384 = \mathbf{217/2 = 108.50\times}$ |
| $(2, 4)$ | $1,820 / 64 = \mathbf{455/16 = 28.4375\times}$ | $35,960 / 128 = \mathbf{4,495/16 = 280.9375\times}$ | $635,376 / 256 = \mathbf{39,711/16 = 2,481.9375\times}$ |

### 3.2 Prior 2 · `P-Sym` (Symmetry / Group Equivariance $G$: Translation $\mathbb{Z}_P$ & Permutation $S_M$)

- **World-Class Premise (`C30`/`C31`):** A finite symmetry group $G$ acts on state/port configurations such that the true causal law is $G$-equivariant ($h^*(g \cdot x) = g \cdot h^*(x)$, $\delta_G = 0$).
- **Exact Orbit-Sharing Collapse `[Conditional Theorem]`:**
  1. **Hypothesis Search & Free-Orbit Sample Collapse (Factor $|G|$):** On any free $G$-action ($|G \cdot x| = |G|$), orbit sharing pools all $|G|$ symmetric realizations into ONE canonical orbit law, cutting both per-orbit hypothesis search and `C38` per-state coverage sample requirements by **exact factor $|G|$**:
     - *Spatial translation $G = \mathbb{Z}_P$ ($|G| = P$):* Ties all $P$ lattice sites to ONE shared local law, cutting per-site search $P \cdot \binom{2r_0}{d_0-1} \to \binom{2r_0}{d_0-1}$ (exact **$P\times$**: `8×, 16×, 32×, 64×`) and total hypothesis space $F^P \to F$. **Joint `P-Loc` + `P-Sym` ($\mathbb{Z}_{64}$) at $D=64, r_0=2, d_0=4$:** collapses $\binom{64}{4} = 635,376 \to \binom{4}{3} = \mathbf{4}$ (**exact `158,844×` collapse**, completely $O(1)$ in $D$!).
     - *Object permutation $G = S_M$ ($|G| = M!$, `C31`):* Cuts distinct-$M$-object ordered orbit space by exact factor **$M!$** (`6×` at $M=3$, `24×` at $M=4$, `120×` at $M=5$, **`720×`** at $M=6$), collapses $M$ self-laws to `1` (`M×`) and $M(M-1)$ directed pairwise laws to `1` (`M(M-1)×`), and obeys exact Burnside quotient count $|\mathcal{S}/G| = \frac{1}{|G|}\sum_{g\in G} |\mathrm{Fix}(g)|$ on non-free actions (verified exhaustively on $\{0,1\}^M / S_M$ yielding exact $M+1$ for $M=3, 4, 5$).


### 3.3 Prior 3 · `P-Hier` (Hierarchical Compositional Staircase — Nonzero Sequential Low-Degree Marginals)

- **World-Class Premise:** Unlike flat $k$-parity (whose Walsh–Fourier energy vanishes identically below degree $k$), the target order-$k$ causal law along an unknown chain $\pi = (\pi(1), \dots, \pi(k))$ of distinct coordinates in $[D]$ obeys a **compositional staircase** exposing strictly positive marginal / conditioned empowerment at **every** stage $j = 1 \to 2 \to \dots \to k$. We prove exact collapse for **both** canonical realizations:
  1. **Additive Rational Staircase ($X \sim \mathrm{Unif}\{-1,+1\}^D$, $\alpha_j \in \mathbb{Q}_{>0}$):**
     $$
      Y_{\rm real}(X) \;=\; \sum_{j=1}^{k} \alpha_j \prod_{i=1}^{j} X_{\pi(i)}.
      \tag{3.2}
     $$
     Given discovered prefix $S_{j-1} = \{\pi(1), \dots, \pi(j-1)\}$ and monomial $M_{j-1}(X) = \prod_{i=1}^{j-1} X_{\pi(i)}$, orthogonality yields for every remaining candidate $u \in [D] \setminus S_{j-1}$:
     $$
      \widehat{Y}_{\rm real}(S_{j-1} \cup \{u\})
      \;=\; \mathbb{E}\big[Y_{\rm real}(X)\, M_{j-1}(X)\, X_u\big]
      \;=\; \begin{cases} \alpha_j > 0, & u = \pi(j), \\ 0, & u \ne \pi(j). \end{cases}
      \tag{3.3}
     $$
  2. **1-Bit Binary-Port Nested-Monomial Staircase ($x \in \{0,1\}^D$, $Y_{\rm bool}(x) \in \{0,1\}$):**
     $$
      Y_{\rm bool}(x) \;=\; \bigoplus_{j=1}^{k} \prod_{i=1}^{j} x_{\pi(i)} \pmod{2}.
      \tag{3.4}
     $$
     Let $p_r := \Pr[Y_{\rm bool}^{(r)} = 1]$ for an order-$r$ staircase under uniform bits ($p_0 = 0$). Conditioning on $x_{\pi(1)} \in \{0, 1\}$ gives exact recurrence $p_r = \frac{1}{2}(1 - p_{r-1})$ with exact closed form:
     $$
      \boxed{p_r \;=\; \frac{2^r - (-1)^r}{3 \cdot 2^r} \qquad (r \ge 0).}
      \tag{3.5}
     $$
     Actively clamping discovered prefix $x_{\pi(1)} = \dots = x_{\pi(j-1)} = 1$ (with remaining bits randomized by `K_ref`), the true next variable $u = \pi(j)$ exposes exact TV separation $\mathrm{TV}_j(\pi(j)) = 1 - p_{k-j} \ge \frac{1}{2}$ (`5/8, 3/4, 1/2, 1` for $k=4$), exact `C05` binary RIPr zero-test $\sum_y \max_m q_m(y) = 1 + \mathrm{TV}_j \ge \frac{3}{2} > 1$, and exact universal empowerment floor
     $$
      \boxed{
      B_{1/2}\!\left(\pi(j) \mid x_{S_{j-1}} = \mathbf{1}\right)
      \;=\; h_2\!\left(\frac{\mathrm{TV}_j}{2}\right) - \frac{1}{2} h_2(\mathrm{TV}_j)
      \;\ge\; \frac{3}{2} - \frac{3}{4}\log_2 3 \;\approx\; 0.311278\text{ bits}}
      \tag{3.6}
     $$
     at **every** stage $j = 1, \dots, k$ (independent of $k$!), while ALL $D - k$ irrelevant coordinates yield exact `0` TV, `0` MI, and `0` RIPr! For all $j \le k - 2$, $\pi(j)$ is the unique strict maximum of $\mathrm{TV}_j$; at $j = k - 1$ the final pair $\{\pi(k-1), \pi(k)\}$ uniquely shares $\mathrm{TV} = \frac{1}{2}$ (all others `0`) and is ordered by 1 polarity probe (`x_{\pi(k-1)} = 0 \Rightarrow Y \equiv \text{const}`, whereas `x_{\pi(k)} = 0` leaves $Y$ varying).

- **Exact Complexity Collapse `[Conditional Theorem]`:** Sequential stage-by-stage discovery synthesizes the entire order-$k$ chain in exact
  $$
   \boxed{
   Q_{\rm Hier}(D, k) \;=\; \sum_{j=1}^{k} \big(D - (j - 1)\big) \;=\; kD - \frac{k(k-1)}{2} \;=\; O(k \cdot D)}
   \tag{3.7}
  $$
  candidate probes (vs $\binom{D}{k} - 1$ or $2^k - 1$ for flat parity):

| $(D, k)$ | Flat Parity Floor $\binom{D}{k} - 1$ | Unordered Subset $2^k - 1$ | Exact `P-Hier` Sweeps $Q_{\rm Hier}(D, k)$ | Exact Speedup vs $\binom{D}{k}-1$ |
| :---: | ---: | ---: | ---: | ---: |
| $(12, 4)$ | $494$ | $15$ | **`42`** | **`247/21 ≈ 11.76×`** |
| $(16, 8)$ | $12,869$ | $255$ | **`100`** | **`12,869/100 = 128.69×`** |
| $(32, 8)$ | $10,518,299$ | $255$ | **`228`** | **`10,518,299/228 ≈ 46,132.89×`** |
| $(32, 16)$ | $601,080,389$ | $65,535$ | **`392`** | **`601,080,389/392 ≈ 1,533,368.34×`** (`65,535/392 ≈ 167.18×` vs $2^k-1$) |

### 3.4 Prior 4 · `P-Sparse` (Monotone / Group-Testable $s$-Sparsity, Recovering `C28`)

- **World-Class Premise (`C28` Thm 1B):** The causal law depends on at most $s \ll D$ active coordinates ($|U^*| = s$) and permits unrestricted simultaneous active excitation ($|{\rm supp}(u_t)| \le D$) under either (i) positive monotone-support interaction on ternary port $\{-1,0,+1\}^D$, or (ii) sparse $\mathbb{F}_2$-linear parity on binary port $\{-1,+1\}^D$.
- **Exact Complexity Collapse `[Conditional Theorem]`:**
  1. **Adaptive Complement-Clamped Hwang GBS:** Recovers exact $U^*$ deterministically in $\le \lceil \log_2 \binom{D}{s} \rceil + s - 1 = O(s \log(D/s))$ active probes. Exhaustive verification across all `560` supports at $(D=16, s=3)$ confirms exact max **`11`** probes vs `559` adversary floor = exact rational ratio **`559/11 ≈ 50.82×`** (`6` vs `19` at $(6,3)$; `8` vs `55` at $(8,3)$; `10` vs `219` at $(12,3)$).
  2. **Non-Adaptive BCH `[15, 5, 7]` Switchback:** Querying the `10` rows of the binary parity-check matrix over $\mathbb{F}_{16} = \mathbb{F}_2[\alpha]/(\alpha^4+\alpha+1)$ maps all **`576`** supports of weight $0, 1, 2, 3$ at $D=15$ to `576` pairwise-distinct 10-bit syndromes (`0` collisions), recovering all `455` three-way XORs in **exact `10` deterministic non-adaptive probes** vs `454` adversary floor = **`227/5 = 45.40×`** (`45.4×–50.8×` verified band).

### 3.5 Why `P-Loc`, `P-Sym`, `P-Hier`, `P-Sparse` Are NOT a 4th Axiom (Layer 2A Fail-Closed Refutability) `[Conditional Theorem]`

Axioms I–III govern the observer's physical cut and ledger; the four priors govern only the **external world's hypothesis class** and are each **empirically refutable online** by existing Layer 2A operators:
- **`P-Loc` violation** (non-local coupling beyond $r_0$) $\to$ detected by `ThreeConditionCutAuditor` (`C22`, positive cross-cut MI $I(Y_i; X_{\rm far} \mid X_{N_{r_0}(i)}, U) > 0$).
- **`P-Sym` violation** (broken $\mathbb{Z}_P$ or $S_M$ equivariance) $\to$ refuted on exact first contact tick by `SymmetryOrbitExtrapolator` + Ville-safe `RestartSupermartingaleR` (`C30` CE-B, $M_{t_{\rm hit}} = \frac{10019}{400} > 20$).
- **`P-Hier` violation** (flat parity cliff) $\to$ `solve_ripr` + `C38` $\Delta_{\rm RIPr}$ returns exact `0` certified bits across all degree-$1..k-1$ marginals (`0%` hallucinated growth), triggering fallback to `P-Sparse` switchback (`C28`), `CoFundEscrow`, or `C41` `OrganBank` inheritance.
- **`P-Sparse` violation** (exact-$k$ lockout or dense cancellation) $\to$ full-excitation probe `+1_[D]` returns `0` or exceeds the $O(s\log(D/s))$ probe cap, triggering `C28` Paid Abort-to-Cold-Start / randomized antipodal switchback.


---

## 4. Sharp Counterexamples `[Sharp Counterexample / Failure Boundary]`

### 4.1 CE-1 — Cryptographic / Flat-Parity Dark World ($D = 12, k = 4$: Unsolvable Without Curriculum / Inheritance)

Consider the exact finite Axiom I–III binary port world with $D = 12$ uniform inputs $X = (X_0, \dots, X_{11}) \sim \mathrm{Unif}(\{0,1\}^{12})$ ($2^{12} = 4,096$ states), unknown support $S^* \in \binom{[12]}{4}$ ($\binom{12}{4} = \mathbf{495}$ possible laws; concrete witness $S^* = \{0, 3, 7, 11\}$), and 1-bit parity output
$$
 Y_{\rm dark}(X) \;=\; \bigoplus_{i \in S^*} X_i \;=\; X_0 \oplus X_3 \oplus X_7 \oplus X_{11} \in \{0, 1\}.
 \tag{4.1}
$$

**Exhaustive 4,096-State Audit Across ALL `298` Low-Degree Subsets (`100%` Exact `Fraction`):**
1. **Total Low-Degree Subsets ($1 \le |T| \le 3$):**
   $$\binom{12}{1} + \binom{12}{2} + \binom{12}{3} \;=\; 12 + 66 + 220 \;=\; \mathbf{298} \text{ subsets.}$$
2. **Complete Spectral, Information-Theoretic, and Empowerment Blindness:** By literal exhaustive enumeration over all $2^{12} = 4,096$ states, for **EVERY SINGLE ONE of the `298` subsets** $T \subset [12]$ with $1 \le |T| \le 3$, every assignment $x_T \in \{0,1\}^{|T|}$ satisfies exact balance $N(x_T, Y=0) = N(x_T, Y=1) = 2^{11 - |T|}$ (`1,024` for $|T|=1$, `512` for $|T|=2$, `256` for $|T|=3$). Therefore, simultaneously across all **`298 / 298`** subsets:
   $$
    \boxed{
    I(X_T; Y_{\rm dark}) \;=\; \mathbf{0}\text{ bits},
    \qquad
    \sum_{y \in \{0,1\}} \max_{m \in \{0,1\}^{|T|}} q_m(y) \;=\; \mathbf{1} \;\Longleftrightarrow\; B_{\rm unif}(q_T; \mathcal{A}_{\rm indep}) \;=\; \mathbf{0}\text{ bits},
    \qquad
    \widehat{Y}_{\rm dark}(T) \;=\; \mathbf{0}.}
    \tag{4.2}
   $$
   Furthermore, exact integer FWHT across all $2^{12} = 4,096$ subsets confirms that **all `494` wrong degree-4 subsets** also have exact `0` Fourier correlation, leaving **only $T = S^*$** with exact $I(X_{S^*}; Y_{\rm dark}) = 1$ bit, $\sum_y \max_m q_m(y) = 2$, $B_{\rm unif} = 1$ bit, and $\widehat{Y}_{\rm dark}(S^*) = 1$.
3. **Consequence & Exact Escape Paths:** Every local, greedy, gradient-based, or degree-$\le 3$ polynomial proposer receives **literally `0` bits of causal signal across all `298` subsets** and collapses to Theorem 1's adversary floor of $\binom{12}{4} - 1 = \mathbf{494}$ degree-4 probes. Polynomial discovery on $(D=12, k=4)$ requires EITHER:
   - *(i) Breaking Flat Parity into a `P-Hier` Staircase (§3.3):* Replacing $Y_{\rm dark}$ by $Y_{\rm bool} = X_0 \oplus X_0 X_3 \oplus X_0 X_3 X_7 \oplus X_0 X_3 X_7 X_{11}$ yields strictly positive TV (`5/8, 3/4, 1/2, 1`) and `C05` RIPr (`0.4188, 0.5488, 0.3113, 1.0000` bits) at every stage, solving in **`42`** sweeps (`247/21 ≈ 11.76×` faster); OR
   - *(ii) External Curriculum / `C41` Intergenerational `OrganBank` Inheritance:* Importing a single pre-discovered 2-bit organ $Z_1 = X_0 \oplus X_3$ collapses the remaining search to $\binom{10}{2} = \mathbf{45}$ pairs (`494/45 ≈ 10.98×` faster); importing both $Z_1 = X_0 \oplus X_3$ and $Z_2 = X_7 \oplus X_{11}$ solves $Y = Z_1 \oplus Z_2$ in **`1`** pair check (**`494×`** collapse), gated against drift by `C41`'s Refutable Inheritance threshold $p_{\rm refute}^* = 1 - \frac{c_{\rm val}}{C_{\rm learn} - C_{\rm bind}}$.

### 4.2 CE-2 — 4-Way Prior Ablation Matrix (Irreducible Necessity of Every Single Prior)

Fix the unified physical benchmark family on a $D$-site ring $\mathbb{Z}_D$ ($D = 64$, local radius $r_0 \in \{2, 4\}$, interaction order $d_0 / k / s$). When **all 4 priors (`P-Loc`, `P-Sym`, `P-Hier`, `P-Sparse`) hold simultaneously**, proposal complexity collapses to **$O(1)$ / polylogarithmic completely independent of $D$ and $M$** (exact `4` local stencils at $r_0=2, d_0=4$; exact `10` hierarchical local probes; exact max `8` Hwang GBS probes on local window $W = 2r_0 = 8, s = 3$). Dropping **ANY SINGLE ONE** of the 4 priors while retaining the others immediately re-opens an exact combinatorial or exponential blowup:

| Ablated Prior (Dropped Alone) | Exact Finite Witness Construction | All-4-Active Cost | Ablated Cost | Exact Verified Blowup (`Fraction`) | Scaling Regime Re-Opened |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Baseline: None (All 4 Active)** | $\mathbb{Z}_{64}$ ring, `P-Loc` ($r_0=2/4$), `P-Sym` ($\mathbb{Z}_{64}$), `P-Hier`, `P-Sparse` ($s=3$) | **`4`** stencil / **`8`** GBS / **`10`** hier | — | **`1×`** | **$O(1)$ / polylog in $D, M$** |
| **Drop `P-Loc` ONLY** *(Spatial Locality Violated)* | Non-local $r_0 \to D/2$ on $\mathbb{Z}_{64}$ (`P-Sym` active, $d_0=4$): partner legs anywhere in $\mathbb{Z}_{64}\setminus\{0\}$ | `4` (`10` hier) | **`39,711`** (`246` hier) | **`39,711/4 = 9,927.75×`** (`123/5 = 24.6×` hier) | Combinatorial $\binom{D-1}{d_0-1} = \Theta(D^{d_0-1})$ & $\Theta(kD)$ scan |
| **Drop `P-Sym` ONLY** *(Equivariance Violated)* | Heterogeneous sites ($G=\{\mathrm{id}\}$): $F=4$ local laws/site on $D=16$ (`|H| = 4^16`); $\mathbb{Z}_{64}$ search; $S_6$ objects | `4` laws / `1` orbit | **`4^16`** laws / `256` sites / **`720`** $S_6$ orbits | **`4^{15} = 1,073,741,824×`** (`64×` $\mathbb{Z}_{64}$, **`720×`** $S_6$) | Exponential $F^D$ space & super-exponential $M!$ sample blowup |
| **Drop `P-Hier` ONLY** *(Staircase Violated)* | Flat $k$-parity dark world (`CE-1`) on local patch $W \in \{12, 32\}$, $k \in \{4, 8, 16\}$ (`0` MI/RIPr on all $<k$ subsets) | `42` / `228` / `392` | **`494`** / **`10,518,299`** / **`601,080,389`** | **`247/21 ≈ 11.76×`** / **`46,132.89×`** / **`1,533,368.34×`** | Combinatorial $\binom{W}{k}-1$ blind cliff (`0` low-deg signal) |
| **Drop `P-Sparse` ONLY** *(Sparsity / Group-Test Violated)* | *(a)* Exact-$k$ lockout at $W=16, k=3$ (`560/560` miss `+1_[16]`) & $W=15$; *(b)* Dense $s = W/2$ local truth table ($W=32, 64$) | `11` GBS (`10` BCH) / `8` vertices ($2^3$) | **`559`** (`454`) / **`65,536`** ($W=32$) / **`4.295e9`** ($W=64$) | **`559/11 ≈ 50.82×`** (`227/5 = 45.4×`) / **`8,192×`** / **`536,870,912×`** | Lockout $\binom{W}{k}-1$ & exponential $2^{W/2}$ truth-table blowup |


---

## 5. Complete Unsolvable-to-Engineering Translation Matrix (`OCCAM-FLOW v5` Phase 2 Specification) `[Unsolvable / External Boundary -> Engineering Solution]`

Phase 1 (`C01`–`C47`) draws a razor-sharp mathematical line between what Axioms I–III **close provably** (Layer 1–2A audit, conservation, empowerment, stability, and resource allocation) and the **5 external / provably unsolvable walls** that NO finite axiom system can bypass universally. Rather than hand-waving over these 5 walls, `OCCAM-FLOW v5` translates EVERY ONE into an explicit, falsifiable, Layer-2A-audited engineering answer:

| # | Provably Unsolvable / External Wall | Canon Anchor | Why Mathematically Unsolvable Inside Axioms I–III | Concrete `OCCAM-FLOW v5` Engineering Solution (Phase 2) | Fail-Closed Layer 2A Safety Audit |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | **Universal NFL Proposal Generation & Finite-`B_core` / $\mathcal{V}_\tau$ Synthesis** | `C47` Thm 1, `C28`, `C30`, `C27`, `C41` | Unstructured worlds enforce exact $P_{\rm fail}(Q) \ge 1 - \frac{Q+1}{|\mathcal{H}|}$ ($\Omega(2^D)$ / $\Omega(\binom{D}{k})$), finite-$B_{\rm core}$ collision floors, and $\mathcal{V}_\tau$ cone blindness ($|V_{\rm in}| > \tau+r \implies I_{\mathcal{V}_\tau}=0$). | Embed the 4 explicit physical-world inductive biases inside Layer 2B/3 proposers: **`P-Loc`** (local spatial patch conv / windowed local attention of radius $r_0$), **`P-Sym`** (weight-tied spatial conv + $S_M$-equivariant `CausalQuotientCell` object slots), **`P-Hier`** (progressive frozen-`int4` residual `D_res` stacking), and **`P-Sparse`** (active group-switchback & BCH probing in `PortBridge`) + **`C41` curriculum `OrganBank` inheritance** for non-hierarchical dark laws. | `solve_ripr` (`C05`) + `C38` $\Delta_{\rm RIPr}$ + `C30` $T^*_{\rm learn}$ + `C41` Refutable Inheritance (`p_drift < p*_refute = 33/35` witness; Paid Abort caps worst-case drift regret). |
| **2** | **NP-Hard Arbitrary-Cap DAG Knapsack & Deep Nonlinear Global Lipschitz Certification** | `C46`, `C42`, `C45` | Exact combinatorial packing of non-additive coupled organ DAGs under arbitrary hard caps $B_{\rm core}$ is NP-hard (`C46`/`C42` integrality gap); tight global Lipschitz certification of deep nonlinear networks is NP-hard (`C45`). | **DAG Allocation (`UnifiedLyapunovLedger`):** Solve exact poly-time **Parametric Min-Cut breakpoints** (`C46`) for exact clearing capacities + **`CoFundEscrow`** residual bundle packing (`C13`/`C24`/`C46`) below $B_{\rm core}$. **Lipschitz (`PortBridge` / `I3`):** Enforce explicit architectural **spectral normalization / 1-Lipschitz layers** ($\hat L_{\rm spec} \ge L_{\rm true}$, preserving `eps_q = 1/28 <= 1/10 -> k*=+inf` vs `L=10 -> k*=0`) + **empirical post-`int4` validation rollout audit**. | Hard `FlatBitPool` cap `H_tot <= B_core` (`0` budget inversions, `0` thrashing); `NeuralInt4ContractAuditor.audit_i3` + `R` collapse $k^*_{\rm safe} \to 0$ on post-`int4` error exceedance. |
| **3** | **Tight Non-Convex Deep Vision Generalization Bounds & Curse of Raw Pixel Dimensionality** | `C38`, `C30`, `C45` | Distribution-free discrete `C38` refusal scales as $N_{\rm refuse}(K,\alpha) = 2\ln\frac{2^K-2}{\alpha}$ (`17,040.78` already at $K=12{,}288$ bins, and astronomical $\Theta(2^{12288})$ on raw $64\times 64\times 3$ bit frames); tight non-convex SGD rates depend on external manifold geometry. | Apply a **prospective low-dimensional quantized causal-quotient projection** $\phi: \mathcal{Y}_{\rm raw} \to [K_{\rm proj}]$ with $K_{\rm proj} \ll 2^{12288}$ (`K_proj in {2, 4, 8}` cuts $N_{\rm refuse}$ to `7.38 / 11.27 / 17.07`—over `1,500×` below linear $K=12{,}288$!) fitted strictly on a prior split *before* `C38` $\Delta_{\rm RIPr}$, paired with held-out validation splits and online **`RestartSupermartingaleR`** runtime alarm. | Prospective split prevents in-sample leakage into $\Delta_{\rm RIPr}$; any OOD generalization failure crosses `W_t >= 1/alpha` within `1`–`2` awake contradictions (`C44` Thm 1C). |
| **4** | **External Exchange Calibration $(w, \kappa, \alpha)$ & Gödelian Immutable Kernel** | `C29`, `C42` | Axioms I–III fix conservation laws, NOT exogenous task/hardware exchange prices $(w, \kappa, \alpha)$; by `C29` Thm 3, no self-modifying agent can preserve anti-wireheading soundness if $\mathcal{K}_{\min} = (K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$ is internally writable. | Externalize all exchange prices into an explicit versioned hardware/task deployment config **`LedgerPrices(c, a, b, w, kappa, alpha, B_core)`**, and enforce a boot-time **AST-audited, write-locked `ImmutableKernel`** (isolated read-only module / OS permission boundary confirming zero mutable hooks into all 3 kernel wires). | `MinimalKernelChecker` AST assertion at boot; `C29` guarantees arbitrary Layer 2B/3/Meta mutations preserve Ville soundness iff all 3 components of $\mathcal{K}_{\min}$ stay immutable. |
| **5** | **Strongly Nonlinear 3D Turbulence, Advective CFL Light-Cones & Multi-Agent Sybil Cryptography** | `C39`, `C41`, `C43` | 3D nonlinear turbulence ($\xi \to \infty$) breaks `C39` local block equilibrium ($\delta_{\rm RG} > 0$); hyperbolic advection couples space–time along tilted CFL cones ($2^{\ell_s} \approx v 2^{\ell_t}$) off `C43`'s orthogonal blocks; anti-Sybil peer attestation requires physical crypto outside abstract state transitions. | Model unresolved turbulent sub-grid fluxes with a **learned Layer 3 sub-grid residual (`D_res`) audited online by `R`**; span variable wave speeds via **multi-scale pyramidal receptive fields** (parallel dyadic `CausalQuotientCell` pyramid); require **hardware-backed signed cryptographic attestation** (+ `C40` `GF(2^r)` MAC, `1/8` cap on `GF(16)`) in adversarial multi-agent networks. | `RestartSupermartingaleR` throttles $k^*_{\rm safe}$ when sub-grid residual spikes; unattested peer symbols are strictly quarantined by `CrossModalGroundingArbiter` (`100%` local physical backup preserved). |

---

## 6. Cold Verification Summary (`checks/discoverability_and_proposal_bounds.py`)

Executed cold via `venv_w42/Scripts/python.exe -I -B research/jepa/checks/discoverability_and_proposal_bounds.py` (`EXIT=0`, pure Python stdlib ONLY, **`636`** exact `Fraction` / exhaustive checks, **`0`** discrepancies):

| Verification Suite | Exact Checks | Verified Content & Sharp Witnesses |
| :--- | ---: | :--- |
| **`S1_verify_vs_propose`** | `19` | Exact $C_{\rm discover}$ decomposition; poly-time Layer 2A audit vs exponential synthesis ($>10^6\times$ by $D=32$); `C04` $n=8$ prediction (`3`b) vs permission (`8`b) cross-check. |
| **`S2_thm1_nfl_and_walls`** | `102` | Exact $r$-elimination floor $P_{\rm fail}(Q) \ge [1-(rQ+1)/|\mathcal{H}|]_+$; exhaustive depth-$Q$ point-test trees at $M=5$; exhaustive $D=2$ (`16`) & $D=3$ (`256`) Boolean truth-table NFL (`1/2` unseen error); verbatim `C28` & `C30` recovery (`1/2^n` gap); finite-$B_{\rm core}$ pigeonhole wall; exhaustive **`1,024`-predictor** $\mathcal{V}_2$ fan-in cone blindness check (`I_{V_2} == 0`). |
| **`S3_thm2_loc_sym`** | `36` | Exact `P-Loc` rational ratios across $D \in \{16, 32, 64\}$ (`455/16`, `4495/16`, `39711/16`, `35, 155, 651`); exact `P-Sym` $|G|$ orbit collapse for $\mathbb{Z}_P$ (`158,844×` joint `P-Loc`+`P-Sym` at $D=64$) & $S_M$ (`6, 24, 120, 720`, exhaustive free orbits & Burnside lemma on $\{0,1\}^M$). |
| **`S3_thm2_hier_sparse`** | `130` | Exhaustive `4,096`-state `P-Hier` additive staircase (`42` sweeps) & 1-bit Boolean staircase (`p_k` closed form $k=1..16$, stage TVs `5/8, 3/4, 1/2, 1`, universal `B_{1/2} >= 0.311278`b, `1`-step tie-break); exact speedups up to `1.53M×`; exhaustive Hwang GBS across all `560` supports at `(16,3)` (`11` probes = `559/11 ≈ 50.82×`); exact BCH `[15,5,7]` zero collisions across all `576` supports (`10` probes = `227/5 = 45.40×`). |
| **`S4_ce1_dark_world_D12_k4`** | `309` | Exhaustive `4,096`-state joint-count verification across **ALL `298` degree-`1,2,3` subsets** (`12 + 66 + 220`) confirming exact `0` MI, exact `0` RIPr (`sum_y max_m q_m(y) == 1`), and exact `0` Walsh–Fourier energy; exact `4,096`-subset FWHT confirming all `494` wrong degree-4 subsets vanish while `S*` achieves `1`b MI & `1`b RIPr; exact `C41` `OrganBank` rescue (`45` pairs / `1` pair). |
| **`S5_ce2_4way_ablation`** | `19` | Complete 4-Way Prior Ablation Matrix confirming $O(1)$ baseline (`4` stencil / `8` GBS / `10` hier) vs sharp single-prior drop blowups (`9,927.75×`, `4^{15} = 1.07e9×`, `720×`, `1.53e6×`, `50.82×` with `560/560` lockout misses, `536.87M×`). |
| **`S6_engineering_matrix`** | `21` | Structural & quantitative audit of all 5 `OCCAM-FLOW v5` Engineering Matrix walls (`p_refute* = 33/35`, `I3` `int4` conservation `1/28 <= 1/10`, `C38` $N_{\rm refuse}$ `17,040.78 -> 11.27` projection collapse, 3-wire $\mathcal{K}_{\min}$, `GF(16)` `1/8` MAC bound). |
| **TOTAL** | **`636`** | **`0` discrepancies · `EXIT=0` · Pure Python stdlib ONLY** |
