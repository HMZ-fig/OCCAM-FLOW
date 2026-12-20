# Sparse Higher-Order ($k \ge 3$) Interaction Discovery and Paid Off-Support Active Carrier Binding

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms).
> **Cold Verification.** [`checks/sparse_higher_order_and_binding.py`](../checks/sparse_higher_order_and_binding.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `8,612` exact checks, `0` discrepancies).

[Theory Canon (`C01`–`C24`)](../../Meta/THEORY_CANON.md) · [Growth by Continuation (`C13`)](GROWTH_BY_CONTINUATION.md) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Retired Handover (`C15`)](RETIRED.md) · [Deferral (`C20`)](DEFERRAL.md) · [Switchback & Partial Refutation (`C21`)](INDUCTION_AND_PARTIAL_REFUTE.md) · [Law, Binding, Authority (`C04`)](LAW_BINDING_AUTHORITY.md) · [Binding Test](BINDING_TEST.md)

## Position in the Theory Tower (`T14` & `P1` — Blind Spots #2 & #5)

| Open Question / Blind Spot | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Blind Spot #2 (`T14`):** How can finite-budget growth discover $k \ge 3$ interactions without $\binom{D}{k}$ search? | [`GROWTH_BY_CONTINUATION.md`](GROWTH_BY_CONTINUATION.md#5-no-fixed-number-of-continuations-suffices) (`C13`), [`INDUCTION_AND_PARTIAL_REFUTE.md`](INDUCTION_AND_PARTIAL_REFUTE.md#14-theorem-a3--sharp-counterexample-parity--signed-xor-blindness) (`C21`), [`CAUSAL_RATE_DISTORTION.md`](CAUSAL_RATE_DISTORTION.md#31-counterexample-a--non-convex-coupled-xor-deadlock--hard-cap-non-monotonicity) (`C24`) | Separate **unstructured** exact-$k$ / passive parity queries from **sparse monotone-support / active group-switchback** ports ($|{\rm supp}(u)| \le D$) coupled to Layer 1 `CoFundEscrow`. | Unstructured black-box discovery hits a hard $\binom{D}{k}-1$ adversary floor ($19$ at $D=6$, $55$ at $D=8$ for $k=3$), whereas adaptive complement-clamped group-testing & Walsh-Hadamard BCH switchback recover exact $k \ge 3$ supports in $O(k\log_2(D/k))$ active probes ($8$ at $D=8$, $11$ at $D=16$, $10$ non-adaptive probes for all $576$ weight-$\le 3$ parities at $D=15$). |
| **Blind Spot #5 (`P1`):** What transfers off visited support, and how is negative transfer prevented? | [`RETIRED.md`](RETIRED.md) (`C15`), [`META_THEORY.md`](../../Meta/META_THEORY.md#6-when-can-one-theory-serve-several-processes) (`C17`), [`DEFERRAL.md`](DEFERRAL.md) (`C20`), [`LAW_BINDING_AUTHORITY.md`](LAW_BINDING_AUTHORITY.md) (`C04`) | Replace zero-shot off-support reuse with a **structured carrier group** $\alpha_M \in \mathcal{G}_d$ ($S_d, B_d, \mathrm{AGL}(d,\mathbb{F}_2)$) identified by paid active switchback and gated by an Axiom III **abort-to-cold-start** threshold. | Zero-shot off-support reuse has zero average gain and worst-case `100%` error (strictly positive KL excess $D_{\rm KL}(\mathrm{Unif}_K\Vert\hat Q_p)$); active switchback binds $\alpha_M \in B_d$ in $1+\lceil\log_2 d\rceil$ vector ticks ($d+d\lceil\log_2 d\rceil-2^{\lceil\log_2 d\rceil}+1$ scalar probes), yielding exact $4\times$ savings when isomorphic while $B_{\rm bind}+\Delta_{\rm mismatch}>B_{\rm scratch}$ eliminates catastrophic negative transfer deterministically. |

---

## Part I · Worst-Case Lower Bound vs. Sparse Higher-Order ($k \ge 3$) Discovery (`T14`)

### 1.1 Port, Cut, and Interaction Classes (Axioms I–III)

- **Axiom I (Causal port).** Consider a $D$-actuator causal port ($D > k \ge 3$) within clean bath horizon $N \le N_b$:
  - **Ternary clamped-idle port:** $U_t \in \{-1, 0, +1\}^D$, where $0$ clamps actuator $j$ idle and $\pm 1$ applies antipodal excitation, with active support ${\rm supp}(u) := \{j \in [D] : u_j \ne 0\}$ (the exact port of `C21`).
  - **Pure binary port (no idle symbol):** $U_t \in \{-1, +1\}^D \cong \mathbb{F}_2^D$ under $u_j = (-1)^{x_j}$.
- **Axiom II (Reversible cut & accountable query counting).** Each physical probe issues one port vector $u_t$ and reads one response $Y_t$ across the cut. Every hypothesis class below extends to a boundary permutation $\Phi_\partial$ by XOR into a clean response register (`META_THEORY.md` §2.1).
- **Axiom III (Accountable comparison & no oracle switching).** To avoid conflating oracle models, Theorems 1A and 1B operate on the **same** Axiom I port; the separation is strictly determined by whether the world obeys a **monotone-support / sparse linear-parity structural prior** vs. an **unstructured exact-$k$ / passive-marginal adversary**.

Let $\mathcal{S}_{D,k} := \binom{[D]}{k}$ have exact cardinality $M := \binom{D}{k}$. Write $\mathcal{H}^*_{D,k} = \{W_S : S \in \mathcal{S}_{D,k}\}$ and $\mathcal{H}^0_{D,k} = \mathcal{H}^*_{D,k} \cup \{W_\varnothing\}$ ($W_\varnothing \equiv 0$, cardinality $M+1$).

### 1.2 Theorem 1A — Exact Finite Adversary Lower Bound $\Omega\!\left(\binom{D}{k}\right)$ & Yao Minimax Floor

**[Boundary / Impossibility]** *Premises:* Axioms I–III on a $D$-channel port with hidden $k$-way synergy $S^* \in \mathcal{S}_{D,k}$ ($1 \le k < D$, $M = \binom{D}{k}$), under **any** of the following three unstructured query regimes:
1. **Unrestricted-weight active queries on exact-$k$-support cross-talk-fragile synergy (`C13` lockout):** $W^{\rm exact}_S(u) := \mathbf{1}\{{\rm supp}(u) = S\}\prod_{j \in S} u_j$ for arbitrary adaptive $u_t \in \{-1,0,+1\}^D$ (extra active actuators suppress the interaction).
2. **Active clamped queries with simultaneous-excitation cap $\|u_t\|_0 \le k$ on clamped-idle $k$-product (`C21` A3):** $W^{\rm prod}_S(u) := \prod_{j \in S} u_j$ with $|{\rm supp}(u_t)| \le k$.
3. **Unstructured passive statistical / subset-parity queries on pure $k$-XOR (`C14`, `C21`):** $Y_S(X) = \prod_{j \in S} X_j$ with $X \sim \mathrm{Unif}\{-1,+1\}^D$, where each query evaluates either Walsh-Hadamard correlation $\hat{Y}_S(T) = \mathbb{E}[Y_S(X)\prod_{j\in T} X_j]$ for any $T \subseteq [D]$ or conditional mutual information $I(X_T; Y_S)$ with decoder width $|T| \le k$.

Then **every** adaptive algorithm (deterministic or randomized) obeys the following exact finite lower bounds:
1. **[Exact Identity — Deterministic Zero-Error Worst-Case Floor]:**
   $$
    \boxed{
    Q_{\rm det}^{\rm worst}\!\left(\mathcal{H}^*_{D,k}\right) = \binom{D}{k} - 1,
    \qquad
    Q_{\rm det}^{\rm worst}\!\left(\mathcal{H}^0_{D,k}\right) = \binom{D}{k}.}
   $$
2. **[Boundary / Impossibility — Exact Yao Minimax Randomized Accuracy Ceiling]:** For every adaptive randomized algorithm $\mathcal{A}$ making at most $q \in \{0, \dots, M-1\}$ queries and outputting $\hat{S} \in \mathcal{S}_{D,k}$,
   $$
    \boxed{
    \min_{S^* \in \mathcal{S}_{D,k}} \Pr[\mathcal{A}(W_{S^*}) = S^*]
    \;\le\; \Pr_{S^* \sim \mathrm{Unif}(\mathcal{S}_{D,k})}[\hat{S} = S^*]
    \;\le\; \frac{q + 1}{\binom{D}{k}},}
   $$
   (and $\le \frac{q+1}{\binom{D}{k}+1}$ on $\mathcal{H}^0_{D,k}$). Hence attaining worst-case error $\le \delta \in [0, 1 - 1/M)$ requires
   $$
    q \;\ge\; \left\lceil (1-\delta)\binom{D}{k} - 1 \right\rceil = \Omega\!\left(\binom{D}{k}\right).
   $$
3. **[Exact Identity — Las Vegas Zero-Error Expected Query Floor]:** Any randomized zero-error adaptive algorithm obeys
   $$
    \boxed{
    \max_{S^* \in \mathcal{S}_{D,k}} \mathbb{E}[Q(S^*)]
    \;\ge\; \mathbb{E}_{S^* \sim \mathrm{Unif}(\mathcal{S}_{D,k})}[Q(S^*)]
    \;\ge\; \frac{(M-1)(M+2)}{2M} = \frac{\binom{D}{k}+1}{2} - \frac{1}{\binom{D}{k}}}
   $$
   on $\mathcal{H}^*_{D,k}$, and $\ge \frac{M(M+3)}{2(M+1)}$ over uniform $\mathcal{H}^0_{D,k}$.
4. **[Contrast with Shannon / Fano Floor (`META_THEORY.md` §3)]:** Counting only bits per binary reply gives the much smaller information-theoretic floor $Q_{\rm info}(D,k) \ge \lceil \log_2 \binom{D}{k} \rceil = \Theta(k \log_2(D/k))$. Without a structural prior, adversary query complexity suffers an **exponential separation** $\Omega((D/k)^k)$ over $\lceil \log_2 \binom{D}{k} \rceil$.

**Proof.** In all three regimes, fix any single query $x$ with associated subset $T \subseteq [D]$:
- In (1), $W^{\rm exact}_S(u) \ne 0 \iff S = T$ (zero hits if $|T| \ne k$, exactly one hit $S = T$ if $|T| = k$).
- In (2), $|T| \le k = |S|$ implies $S \subseteq T \iff S = T$, so at most one $S \in \mathcal{S}_{D,k}$ gives $W^{\rm prod}_S(u) \ne 0$.
- In (3), Walsh-Hadamard orthogonality gives $\hat{Y}_S(T) = \mathbf{1}\{T=S\}$ and $I(X_T; Y_S) = \mathbf{1}\{S \subseteq T\} = \mathbf{1}\{T=S\}$ for $|T| \le k$.

Thus every query produces a non-null reply for **at most one** world in $\mathcal{H}^*_{D,k}$. Fix any deterministic adaptive query tree $\mathcal{T}$ of depth $q$. Follow the unique **all-zero path** $x_1, \dots, x_q$ where every reply is $0$. Each step eliminates at most one world $S_i \in \mathcal{S}_{D,k}$, so at least $M - q$ distinct worlds in $\mathcal{H}^*_{D,k}$ (and $M + 1 - q$ in $\mathcal{H}^0_{D,k}$) reach the identical all-zero leaf. At that leaf $\mathcal{T}$ outputs at most one label $\hat{S}$, succeeding on at most $q$ eliminated worlds plus $1$ leaf guess, i.e., at most $q+1$ worlds total. Averaging over uniform $S^*$ yields $\Pr[\hat{S} = S^*] \le (q+1)/M$ for every deterministic tree; by Yao's minimax principle (convex combination of deterministic trees), the same ceiling bounds every randomized algorithm and its worst-case accuracy. Setting $\delta=0$ requires $q+1 \ge M \iff q \ge M-1$ (and $q+1 \ge M+1 \iff q \ge M$ on $\mathcal{H}^0_{D,k}$), attained by enumerating $\mathcal{S}_{D,k}$. For Las Vegas zero-error trees on $\mathcal{H}^*_{D,k}$, at most one world halts at each depth $j = 1, \dots, M-2$ and at most two worlds (the $(M-1)$-th tested world and the deduced final world) halt at depth $M-1$; hence $\sum_{S} Q(S) \ge \sum_{j=1}^{M-1} j + (M-1) = \frac{(M-1)(M+2)}{2}$, dividing by $M$ proves (3). The $\mathcal{H}^0_{D,k}$ sum adds one verification query for the $M$-th world, giving $\sum_{j=1}^{M} j + M = \frac{M(M+3)}{2}$. $\square$

| $(D, k)$ | $M=\binom{D}{k}$ | Shannon Floor $\lceil\log_2 M\rceil$ | Det. Worst ($\mathcal{H}^*_{D,k}$ / $\mathcal{H}^0_{D,k}$) | Exact Las Vegas Mean ($\mathcal{H}^*_{D,k}$) | Rand. Floor ($\delta=\frac14$) |
| :---: | ---: | ---: | :---: | ---: | ---: |
| $(6, 3)$ | $20$ | $5$ | $19$ / $20$ | $209/20 = 10.4500$ | $14$ |
| $(8, 3)$ | $56$ | $6$ | $55$ / $56$ | $1595/56 \approx 28.4821$ | $41$ |
| $(12, 3)$ | $220$ | $8$ | $219$ / $220$ | $24309/220 \approx 110.4955$ | $164$ |
| $(15, 3)$ | $455$ | $9$ | $454$ / $455$ | $103739/455 \approx 227.9978$ | $341$ |
| $(16, 3)$ | $560$ | $10$ | $559$ / $560$ | $157079/560 \approx 280.4982$ | $419$ |
| $(32, 3)$ | $4,960$ | $13$ | $4,959$ / $4,960$ | $12303279/4960 \approx 2480.4998$ | $3,719$ |
| $(64, 3)$ | $41,664$ | $16$ | $41,663$ / $41,664$ | $867965279/41664 \approx 20832.5000$ | $31,247$ |


### 1.3 Theorem 1B — $O(k \log_2 D)$ Sparse Higher-Order Discovery via Adaptive Group-Testing & Walsh-Hadamard Switchback

**[Conditional Theorem]** *Premises:* Axioms I–III on an active $D$-channel causal port permitting **unrestricted simultaneous excitation** ($|{\rm supp}(u_t)| \le D$), together with one of the following explicit **sparse structural priors**:

#### Mechanism 1B.1 — Complement-Clamped Adaptive Binary Group-Testing (Monotone-Support $s$-Sparse $k$-Interaction)
Assume the ternary port $U_t \in \{-1, 0, +1\}^D$ realizes an $s$-sparse positive monotone-support interaction
$$
 f(u) = \sum_{r=1}^{s} c_r \prod_{j \in S_r} u_j,
 \qquad c_r \in \mathbb{Q}_{>0},\quad |S_r| \le k,\quad U^* := \bigcup_{r=1}^{s} S_r,\quad u := |U^*| \le s k.
$$
For any subset $A \subseteq [D]$, define the **complement-clamped probe** $u^{(-A)} \in \{0, +1\}^D$ by $u^{(-A)}_i = 0$ for $i \in A$ and $+1$ for $i \notin A$.

1. **[Exact Identity — Complement-Clamped Disjunction Oracle]:** For every $A \subseteq [D]$,
   $$
    \boxed{
    f(+1_{[D]}) - f\!\left(u^{(-A)}\right)
    = \sum_{r\,:\,S_r \cap A \ne \varnothing} c_r \;>\; 0
    \iff U^* \cap A \ne \varnothing.}
   $$
   In particular, for a single signed-$k$-product $f(u) = \prod_{j \in S^*} u_j$ ($s=1$, $f(+1_{[D]})=+1$), clamping $A$ to $0$ yields $f(u^{(-A)}) = 0 \iff S^* \cap A \ne \varnothing$ (and zero RIPr bits on $[D]\setminus A$ iff $S^* \cap A \ne \varnothing$).
2. **[Conditional Theorem — Exact Non-Asymptotic Active Probe Bounds]:** Given $f(+1_{[D]})$ (either normalized to $+1$ for $s=1$ or measured in $+1$ baseline probe), adaptive complement-clamped binary group-testing recovers the **exact** active support $U^*$ ($|U^*|=u \ge 1$) deterministically with zero error:
   - **Static-Block Binary Splitting (known $u$, self-contained bound):** Partition $[D]$ into $m = \lceil D / 2^\alpha \rceil$ blocks of size $\le 2^\alpha$ where $\alpha = \lfloor \log_2(D/u) \rfloor$. Testing each block sequentially and binary-searching positive blocks recovers exact $U^*$ in
     $$
      \boxed{Q_{\rm SBS}(D, u) \;\le\; u(\alpha + 1) + (m - 1) \;<\; u \log_2\!\left(\frac{D}{u}\right) + 2u \quad\text{active probes.}}
     $$
   - **Hwang Generalized Binary Splitting (known $u$):** Dynamically adjusting $\alpha = \lfloor \log_2((n-d+1)/d) \rfloor$ attains $Q_{\rm GBS}(D, u) \le \lceil \log_2 \binom{D}{u} \rceil + u - 1$ (within $u-1$ probes of the Shannon floor!).
   - **Unknown-$k$ Galloping Binary Splitting (zero prior knowledge of $u$ or $k$):** Testing $[D]$ once, then galloping disjoint windows of sizes $1, 2, 4, \dots, 2^r$ from the last discovered coordinate with binary search inside the hitting window recovers exact $U^*$ in
     $$
      \boxed{Q_{\rm gallop}(D, u) \;\le\; 2u \log_2\!\left(\frac{D}{u}\right) + 2u + 1 = O\!\left(s k \log_2 \frac{D}{s k}\right) \quad\text{active probes.}}
     $$
3. **[Two-Stage `CoFundEscrow` Reduction for $s \ge 1$]:** Once Stage 1 isolates $U^*$ ($|U^*| = u \le sk \ll D$), clamping $[D]\setminus U^*$ permanently to $0$ shrinks the remaining search space from $\binom{D}{k}$ to $2^u$ local Walsh-Hadamard vertices on $U^*$ (completely independent of ambient $D$), letting Layer 1 `CoFundEscrow` fund only the exact active $k$-tuples inside $U^*$ ($0$ extra search when $s=1$!).

**Proof.** Identity (1) follows because $\prod_{j \in S_r} u^{(-A)}_j = \mathbf{1}\{S_r \cap A = \varnothing\}$ and all $c_r > 0$. For Static-Block Binary Splitting, let $\theta = \log_2(D/u) - \alpha \in [0, 1)$. Each of the $u$ active elements triggers one positive block query plus $\le \alpha$ binary-search queries ($\le u(\alpha+1)$). Each block triggers at most one negative query, and the block yielding the $u$-th active element halts immediately ($\le m-1$ negative queries). Since $m = \lceil D/2^\alpha \rceil = \lceil u \cdot 2^\theta \rceil$, convexity of $2^\theta$ on $[0,1]$ gives $m - 1 < u \cdot 2^\theta \le u(1+\theta)$, whence $Q_{\rm SBS} < u(\alpha+1) + u(1+\theta) = u\log_2(D/u) + 2u$. For unknown-$k$ galloping, let $U^* = \{j_1 < \dots < j_u\}$, $j_0 = 0$, $\Delta_i = j_i - j_{i-1} \ge 1$ ($\sum_{i=1}^u \Delta_i \le D$), and $r_i = \lfloor \log_2 \Delta_i \rfloor$. Finding $j_i$ spends $\le r_i + 1$ window tests, $\le r_i$ binary-search queries, and $\le 1$ suffix check, plus $1$ root check: $Q_{\rm gallop} \le 1 + \sum_{i=1}^u (2r_i + 2) \le 1 + 2u + 2\sum_{i=1}^u \log_2 \Delta_i \le 2u\log_2(D/u) + 2u + 1$ by concavity of $\log_2$. $\square$

#### Mechanism 1B.2 — Active Walsh-Hadamard Switchback on Pure Binary Ports ($U \in \{-1, +1\}^D$, No Idle `0`)
When the port has **no idle state** and $Y_{S^*}(u) = \prod_{j \in S^*} u_j$ ($|S^*| \le k$):
1. **[Exact Identity — Randomized Walsh-Hadamard Switchback Group Witness]:** Fix reference $u^{(0)} = (+1, \dots, +1)$. For any candidate subset $A \subseteq [D]$, draw a uniform random sign-flip sub-mask $R \subseteq A$ ($u^{(R)}_j = -1$ if $j \in R$, $+1$ otherwise). Then
   $$
    \boxed{\Pr_{R \subseteq A}\!\left[Y_{S^*}(u^{(R)}) \ne Y_{S^*}(u^{(0)})\right] = \begin{cases} 0, & S^* \cap A = \varnothing, \\ \tfrac{1}{2}, & S^* \cap A \ne \varnothing. \end{cases}}
   $$
   *Proof.* $Y_{S^*}(u^{(R)}) Y_{S^*}(u^{(0)}) = (-1)^{|S^* \cap R|}$. If $S^* \cap A = \varnothing$, $|S^* \cap R|=0$. If $\exists j^* \in S^* \cap A$, conditioning on $R\setminus\{j^*\}$ shows toggling $j^*$ flips the parity, giving exact probability $\frac12$. $\square$
   Repeating $t = \lceil \log_2(Q_{\max}/\delta) \rceil$ random sub-masks per group test certifies exact support recovery with probability $\ge 1-\delta$ in $O(k \log_2(D/k)\log_2(k\log(D/k)/\delta))$ active probes.
2. **[Conditional Theorem — Exact Deterministic Non-Adaptive BCH Switchback]:** Writing $u_j = (-1)^{x_j}$, querying the $m$ rows $h_1, \dots, h_m \in \mathbb{F}_2^D$ of any binary parity-check matrix $H \in \mathbb{F}_2^{m \times D}$ with minimum distance $d_{\min}(H) \ge 2k+1$ produces distinct syndromes $H\mathbf{1}_{S^*}$ for **all** $\sum_{w=0}^k \binom{D}{w}$ supports of order $\le k$ in $m = O(k\log_2 D)$ deterministic non-adaptive probes!
   - **Verified Explicit Realization (`BCH [15, 5, 7]`):** For $D = 15, k \le 3$, the $10 \times 15$ parity-check matrix over $\mathbb{F}_{16} = \mathbb{F}_2[\alpha]/(\alpha^4+\alpha+1)$ (columns $(\alpha^i, \alpha^{3i}, \alpha^{5i}|_{\mathbb{F}_4})$) uniquely recovers **all `576` supports** of weight $0, 1, 2, 3$ (including all $\binom{15}{3} = 455$ three-way XORs) in **exact `10` active probes** (`45.5×` below the $455$ adversary floor!).

| $(D, k)$ | Adversary $\binom{D}{k}-1$ | Shannon $\lceil\log_2\binom{D}{k}\rceil$ | Exhaustive Max `Hwang GBS` | Exhaustive Max `Static-Block BS` | Exhaustive Max `Unknown-k Gallop` | Reduction (`Adv / GBS`) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $(6, 3)$ | $19$ | $5$ | **`6`** (all $20$) | $8$ ($<9$) | $11$ ($\le 13$) | $3.17\times$ |
| $(8, 3)$ | $55$ | $6$ | **`8`** (all $56$) | $9$ ($<10.25$) | $13$ ($\le 15.49$) | $6.88\times$ |
| $(12, 3)$ | $219$ | $8$ | **`10`** (all $220$) | $11$ ($<12$) | $17$ ($\le 19$) | $21.90\times$ |
| $(16, 3)$ | $559$ | $10$ | **`11`** (all $560$) | $12$ ($<13.25$) | $19$ ($\le 21.49$) | **`50.82×`** |
| $(15, \le 3)$ | $454$ (`k=3`) | $9$ | **`10`** (`BCH [15,5,7]`, all $576$) | — | — | **`45.40×`** |

### 1.4 Sharp Counterexamples — Collapse Back to the $\binom{D}{k}$ Floor

**[Sharp Counterexample / Failure Boundary]** Violating the structural premises of Theorem 1B immediately destroys $O(k\log_2 D)$ group discovery:
1. **Counterexample 1A — Exact-$k$ Cross-Talk Lockout (Monotone-Support Violated):** On $W^{\rm exact}_{S^*}(u) = \mathbf{1}\{{\rm supp}(u)=S^*\}\prod_{j\in S^*} u_j$ for $k=3, D \in \{6, 8\}$, every probe with $|{\rm supp}(u)| > 3$ returns `0`, including $u = (+1,\dots,+1)$. Complement-clamped group-testing fails on **`20/20` (`100%`)** worlds at $D=6$ and **`56/56` (`100%`)** worlds at $D=8$, collapsing exact discovery back to Theorem 1A's $\binom{D}{k}-1$ floor (`19` and `55`).
2. **Counterexample 1B — Signed Dense Cancellation (Monotone Positivity $c_r > 0$ Violated):** On $D=6$ with $Y(u) = \prod_{j\in\{0,1,2\}} u_j - \prod_{j\in\{3,4,5\}} u_j$, $Y(+1_{[6]}) = 1 - 1 = 0$, and **all `49` subsets** $A$ intersecting both triples satisfy $Y(u^{(-A)}) = 0 = Y(+1_{[6]})$, producing false negatives for deterministic monotone clamping. *Exact Cure Scope:* Randomized antipodal switchback ($u \in \{-1,+1\}^6$) breaks the cancellation on exact `32/64 = 1/2` of vertices ($|Y|=2$).
3. **Counterexample 1C — Pure 3-XOR Spectral Blindness Under Passive Uniform Excitation:** Exhaustive evaluation over all $2^6 = 64$ ($D=6$) and $2^8 = 256$ ($D=8$) vertices for $Y_{S^*}(x) = \prod_{j \in S^*} x_j$ verifies **exact `0`** on every degree-1 ($\hat{Y}(\{i\}) = 0$), every degree-2 ($\hat{Y}(\{i,j\}) = 0$, defeating pairwise `PairedInteractionEscrowProber`), and every wrong degree-3 coefficient ($\hat{Y}(T)=0$ for $T\ne S^*$, vs $\hat{Y}(S^*)=1$). Without active group interventions or a lower-order spectral proxy, passive discovery collapses identically to $\binom{D}{3}-1$.


---

## Part II · Off-Support Impossibility vs. Paid Active Carrier Binding ($\alpha_M$, `P1`)

### 2.1 Transfer Port, Support Split, and Carrier Group Setup (Axioms I–III)

Connecting [`RETIRED.md`](RETIRED.md) (`C15`), [`META_THEORY.md`](../../Meta/META_THEORY.md#6-when-can-one-theory-serve-several-processes) (`C17`), [`DEFERRAL.md`](DEFERRAL.md) (`C20`), [`LAW_BINDING_AUTHORITY.md`](LAW_BINDING_AUTHORITY.md) (`C04`), and [`BINDING_TEST.md`](BINDING_TEST.md):
- An agent holds a frozen source organ $O_{\rm src}$ encoding a finite causal law $W_{\rm src} : \mathcal{U} \to \mathcal{Y}$ ($|\mathcal{Y}| = K \ge 2$, or $d$-channel ports $\mathcal{U} \subseteq \{-1,0,+1\}^d, \mathcal{Y} \subseteq \{-1,0,+1\}^d$).
- Upon entering a new world $W'$, partition the action domain into visited overlap $\mathcal{U}_{\rm vis}$ and **unvisited off-support** $\mathcal{U}_{\rm off}$ ($m = |\mathcal{U}_{\rm off}| \ge 1$).
- By `C17` (`META_THEORY.md` §6), aligning domain $M$ via carrier translator $Z = \alpha_M(X, U)$ splits cross-domain KL loss identically into
  $$
   \mathbb{E} D_{\rm KL}(P_{Y \mid M, X, U} \Vert Q_{Y \mid Z, U})
   = I(Y; X \mid M, Z, U) + I(Y; M \mid Z, U) + \mathbb{E} D_{\rm KL}(P_{Y \mid Z, U} \Vert Q_{Y \mid Z, U}),
  $$
  where $I(Y; M \mid Z, U)$ prices structural incompatibility after alignment and Axiom III charges $|\alpha_M|$ plus discovery probes.

### 2.2 Theorem 2A — Off-Support Zero-Shot Impossibility & Exact Negative Transfer Floor

**[Boundary / Impossibility]** *Premises:* Axioms I–III; zero active probes on $\mathcal{U}_{\rm off}$; source organ $O_{\rm src}$ provides a zero-shot predictor $\hat{Q}(\cdot \mid u)$ (or deterministic map $\hat{y}_{\rm src}(u)$) on $\mathcal{U}_{\rm off}$. Suppose $W'|_{\mathcal{U}_{\rm off}}$ has **zero shared invariant** outside $\mathcal{U}_{\rm vis}$ — specifically, either (i) an unknown uniform output bijection $\sigma \sim \mathrm{Unif}(\mathrm{Sym}(\mathcal{Y}))$, (ii) an unknown uniform signed channel permutation $(\pi, s) \sim \mathrm{Unif}(B_d)$ on $\{-1,+1\}^d$, or (iii) an unknown uniform action bijection over balanced binary tables ($m$ even, $|W'^{-1}(1)| = m/2$).

1. **[Exact Identity — Zero Guaranteed Savings]:** Every zero-shot deterministic predictor achieves exact average 0–1 error $1 - \frac{1}{K}$ under $\mathrm{Sym}(\mathcal{Y})$ (and exact $\frac{1}{2}$ per channel under $B_d$ and balanced action bijections), identical to cold-start uniform guessing (`0` guaranteed savings).
2. **[Exact Identity — Strict Positive Excess Log-Loss of Any Confident Zero-Shot Reuse]:** If $\hat{Q}_p(\cdot \mid u)$ places mass $p \in (\frac{1}{K}, 1)$ on its transferred prediction and $\frac{1-p}{K-1}$ on each alternative, its exact average excess log-loss over cold-start $\mathrm{Unif}(\mathcal{Y})$ under $\sigma \sim \mathrm{Unif}(\mathrm{Sym}(\mathcal{Y}))$ is strictly positive:
   $$
    \boxed{
    \Delta L_{\rm neg}(p, K)
    := \mathbb{E}_{\sigma}\!\left[-\log_2 \hat{Q}_p(\sigma(y) \mid u)\right] - \log_2 K
    = D_{\rm KL}\!\left(\mathrm{Unif}_K \,\Big\Vert\, \hat{Q}_p\right)
    = \frac{1}{K}\log_2\frac{1}{Kp} + \frac{K-1}{K}\log_2\frac{K-1}{K(1-p)} \;>\; 0,}
   $$
   diverging to $+\infty$ as $p \to 1$.
3. **[Boundary / Impossibility — Worst-Case `100%` Negative Transfer]:**
   - Under $\mathrm{Sym}(\mathcal{Y})$ ($K \ge 2$), every derangement $\sigma$ ($!K$ such bijections; $!4 = 9$ at $K=4$) inflicts exact `100%` error ($1 > 1 - \frac{1}{K}$) simultaneously on all outputs; under $B_d$, flipping $s = -\hat{y}$ inflicts exact `100%` error across all $d$ channels ($1 > \frac{1}{2}$).
   - Over balanced binary laws on $m$ even off-support actions, any fixed deterministic zero-shot table $\hat{y}$ of weight $r = |\hat{y}^{-1}(1)| \in \{0, \dots, m\}$ obeys the **exact worst-case error identity**:
     $$
      \boxed{\max_{|W|=m/2} \mathrm{Err}(\hat{y}; W) = \frac{1}{2} + \frac{\min(r, m - r)}{m} \in \left[\frac{1}{2},\, 1\right],}
     $$
     strictly worse than cold-start ($\frac12$) for **every** non-constant transferred law ($1 \le r \le m-1$) and hitting exact `100%` ($1$) for balanced laws ($r = m/2$).

**Proof.** Symmetry of $\mathrm{Unif}(\mathrm{Sym}(\mathcal{Y}))$ makes $\sigma(y)$ uniform on $\mathcal{Y}$, giving average 0–1 error $1 - 1/K$ and average log-loss $\frac{1}{K}\sum_{y'} -\log_2 \hat{Q}(y') = \log_2 K + D_{\rm KL}(\mathrm{Unif}_K \Vert \hat{Q}) \ge \log_2 K$, strict whenever $\hat{Q} \ne \mathrm{Unif}_K$. For balanced binary tables of weight $m/2$ against a weight-$r$ table $P$, maximizing $|P \triangle W| = |P| + |W| - 2|P \cap W|$ minimizes $|P \cap W|$ at $\max(0, r - m/2)$, giving $r + m/2 - 2\max(0, r-m/2) = m/2 + \min(r, m-r)$. Dividing by $m$ yields (3). $\square$

### 2.3 Theorem 2B — Active Switchback Carrier Binding ($\alpha_M$) in $O(d \log_2 d)$ Probes

**[Conditional Theorem]** *Premises:* Axioms I–III; $W'$ shares the source dynamical law up to an unknown structured carrier isomorphism $\alpha_M \in \mathcal{G}_d$ over $d \ge 2$ channels — specifically pure permutation $S_d$ ($|S_d| = d!$), signed permutation $B_d = \{\pm 1\}^d \rtimes S_d$ ($|B_d| = 2^d d!$, relabeled and sign-flipped joints/sensors), or finite affine map $\mathrm{AGL}(d, \mathbb{F}_2)$ ($y = Au \oplus b$, $A \in \mathrm{GL}(d, \mathbb{F}_2)$) — with an accessible linear/sign-labeled calibration tick $y_i(u) = s_{\pi^{-1}(i)} u_{\pi^{-1}(i)}$ (or $Au \oplus b$).

1. **[Conditional Theorem — Vector-Readout Bit-Plane Switchback Binding]:** Reading all $d$ sensor channels per tick:
   - **Tick 0 (Sign calibration):** Issue $u^{(0)} = (+1, \dots, +1)$, reading $y_i^{(0)} = s_{\pi^{-1}(i)} \in \{-1, +1\}$ for all $i \in \{0, \dots, d-1\}$.
   - **Ticks $t = 1, \dots, \lceil \log_2 d \rceil$ (Binary-address Walsh switchback):** Set $u^{(t)}_j = -1$ if bit $t-1$ of $j$ is $1$, else $+1$. Then $y_i^{(0)} y_i^{(t)} = (-1)^{\mathrm{bit}_{t-1}(\pi^{-1}(i))}$ decodes $\pi^{-1}(i)$ **simultaneously on all $d$ channels**!
   - **Exact Cost:** $\lceil \log_2 d \rceil$ ticks for $S_d$, **$1 + \lceil \log_2 d \rceil$ ticks** ($d(1+\lceil\log_2 d\rceil) = \Theta(d\log_2 d)$ bit-reads, within $O(d)$ bits of Shannon floor $\log_2(2^d d!)$) for $B_d$, and **$d + 1$ ticks** ($u = 0, e_1, \dots, e_d$) for $\mathrm{AGL}(d, \mathbb{F}_2)$.
   - **Built-in Integrity / Early-Abort Certificate:** Any zero/dead response at Tick 0 aborts immediately in **`1` tick**; any out-of-range index ($\hat{j} \ge d$) or channel collision ($\hat{j}(i_1) = \hat{j}(i_2)$) deterministically certifies $\alpha_M \notin B_d$ before deployment.
2. **[Exact Identity — Scalar-Readout Switchback Binding]:** If each scalar probe queries one grouped subset test $\mathbf{1}\{\pi(j) \in T\}$ (or one channel sign), binary searching the shrinking unmatched pool of size $d, d-1, \dots, 2$ (deducing the final match in $0$ probes) plus $d$ sign probes recovers exact $(\pi, s) \in B_d$ in
   $$
    \boxed{
    Q_{\rm bind}^{\rm scalar}(S_d) = \sum_{m=2}^{d} \lceil \log_2 m \rceil = d\lceil \log_2 d \rceil - 2^{\lceil \log_2 d \rceil} + 1,
    \qquad
    Q_{\rm bind}^{\rm scalar}(B_d) = d + Q_{\rm bind}^{\rm scalar}(S_d) = O(d \log_2 d)}
   $$
   scalar probes (exact match to $\lceil \log_2(d!) \rceil$ at $d=4$: `5 = 5`; within `1` probe at $d=6$: `11` vs `10`, and $d=8$: `17` vs `16`!).

| Carrier Group $\mathcal{G}_d$ | Group Size $|\mathcal{G}_d|$ | Vector Ticks | Bit-Reads | Scalar Probes ($d=4$ / $d=6$ / $d=8$ / $d=16$) |
| :--- | :---: | :---: | :---: | :---: |
| Permutation $S_d$ | $d!$ | $\lceil \log_2 d \rceil$ | $d\lceil \log_2 d \rceil$ | `5` / `11` / `17` / `49` |
| Signed Perm $B_d = \{\pm 1\}^d \rtimes S_d$ | $2^d d!$ | $1 + \lceil \log_2 d \rceil$ | $d(1+\lceil\log_2 d\rceil)$ | `9` / `17` / `25` / `65` |
| Affine $\mathrm{AGL}(d, \mathbb{F}_2)$ | $2^d\prod_{i=0}^{d-1}(2^d-2^i)$ | $d + 1$ | $d(d+1)$ | `4` ticks (`1,344/1,344` verified at $d=3$) |

**Proof.** For bit-plane switchback, every $j \in \{0, \dots, d-1\}$ has a unique $\lceil \log_2 d \rceil$-bit expansion, and multiplying $y_i^{(t)} = s_j u_j^{(t)}$ by $y_i^{(0)} = s_j$ cancels $s_j^2 = 1$ identically. For the scalar closed form, let $r = \lceil \log_2 d \rceil$: among $m \in \{2, \dots, d\}$, exactly $2^{j-1}$ integers have $\lceil \log_2 m \rceil = j$ for each $1 \le j \le r-1$, and $d - 2^{r-1}$ integers have $\lceil \log_2 m \rceil = r$. Summing $\sum_{j=1}^{r-1} j \cdot 2^{j-1} + r(d - 2^{r-1}) = [(r-2)2^{r-1}+1] + rd - r2^{r-1} = rd - 2^r + 1$ proves the identity. $\square$

### 2.4 Theorem 2C — Paid Abort-to-Cold-Start Threshold & Deterministic Elimination of Negative Transfer

**[Exact Identity & Conditional Theorem]** *Premises:* Axioms I–III; common rational cost units $\mathbb{Q}_{\ge 0}$ over a finite service horizon $H \ge 1$. Let:
- $B_{\rm scratch} \in \mathbb{Q}_{>0}$ be the full Axiom III cost of growing a fresh organ for $W'$ from scratch (`GrowFreshOrgan`).
- $B_{\rm bind} = B_{\rm bind}^{\rm probe} + B_{\rm bind}^{\rm exec} \in \mathbb{Q}_{>0}$ be the total carrier binding cost, split explicitly into **sunk discovery/verification probes** $B_{\rm bind}^{\rm probe} = c_{\rm probe}(Q_{\rm bind}(\mathcal{G}_d) + Q_{\rm ver})$ and **prospective adapter residency / per-lease execution cost** $B_{\rm bind}^{\rm exec} \ge 0$.
- $\Delta_{\rm mismatch} := \min\{H \cdot \delta_{\rm mis},\, B_{\rm patch}(\delta_{\rm mis})\} \in \mathbb{Q}_{\ge 0}$ be the post-binding structural mismatch cost (excess service/KL loss from $I(Y; M \mid Z, U)$ over $H$ steps, or `OrganBank` $D_{\rm res}$ patch cost).

1. **[Exact Identity — Net-Transfer Break-Even Threshold]:** Committed reuse beats cold-start **if and only if** $B_{\rm bind} + \Delta_{\rm mismatch} < B_{\rm scratch}$. Equivalently, net negative transfer occurs **if and only if**
   $$
    \boxed{B_{\rm bind} + \Delta_{\rm mismatch} > B_{\rm scratch} \implies \text{abort reuse and grow fresh organ.}}
   $$
2. **[Conditional Theorem — Exact Two-Stage Paid Abort Gate & Deterministic Regret Cap]:** Account cleanly for sunk vs. prospective charges:
   - **Stage 0 (Zero-Probe Pre-Screen):** If $B_{\rm bind} \ge B_{\rm scratch}$, abort immediately at **`0` probes spent** (total cost $= B_{\rm scratch}$, exact `0` negative transfer).
   - **Stage 1 (Post-Audit Continuation Gate, $B_{\rm bind} < B_{\rm scratch}$):** After paying $B_{\rm bind}^{\rm probe}$ to fit $\hat{\alpha}_M$ and audit $\Delta_{\rm mismatch}$, abort reuse and grow a fresh organ iff $B_{\rm bind}^{\rm exec} + \Delta_{\rm mismatch} > B_{\rm scratch}$ (which reduces identically to $B_{\rm bind} + \Delta_{\rm mismatch} > B_{\rm scratch}$ for prospective / recurring-lease binding where $B_{\rm bind}^{\rm probe} = 0$).
   - **Exact Deterministic Cost & Regret Law:** Across **every** world $W'$ (even adversarial off-support worlds with $\Delta_{\rm mismatch} \to \infty$), the gated total cost obeys
     $$
      \boxed{
      C_{\rm gated}(W') = B_{\rm bind}^{\rm probe} + \min\!\left(B_{\rm bind}^{\rm exec} + \Delta_{\rm mismatch},\; B_{\rm scratch}\right)
      \;\le\; B_{\rm scratch} + B_{\rm bind}^{\rm probe},}
     $$
     creating three sharp rational regimes:
     - **Zone 1 (Certified Positive Transfer, $\Delta_{\rm mismatch} < B_{\rm scratch} - B_{\rm bind}$):** Commits reuse; strictly beats cold-start by $B_{\rm scratch} - B_{\rm bind} - \Delta_{\rm mismatch} > 0$.
     - **Zone 2 (Sunk-Cost Salvage Buffer, $B_{\rm scratch} - B_{\rm bind} < \Delta_{\rm mismatch} < B_{\rm scratch} - B_{\rm bind}^{\rm exec}$):** Prospective lease aborts (`0` negative transfer); one-shot sunk-probe commits salvage, beating discarding by $(B_{\rm scratch} - B_{\rm bind}^{\rm exec}) - \Delta_{\rm mismatch} > 0$ with regret strictly $\le B_{\rm bind}^{\rm probe}$.
     - **Zone 3 (Catastrophic Mismatch Abort, $B_{\rm bind}^{\rm exec} + \Delta_{\rm mismatch} > B_{\rm scratch}$):** Aborts reuse and grows fresh organ, **deterministically eliminating unbounded negative transfer** (exact `0` negative transfer for prospective leases; worst-case overhead capped at $\le B_{\rm bind}^{\rm probe}$ for one-shot sunk probes).

### 2.5 Sharp Counterexamples & Verified Finite Worlds (`W'_1`, `W'_2`, `W'_3`, `W'_broken`)

**[Sharp Counterexample / Failure Boundary]** Fix $d = 8$, carrier group $B_8$ ($|B_8| = 10,321,920$), $Q_{\rm bind}^{\rm scalar}(B_8) = 25$, $Q_{\rm ver} = 5$, $B_{\rm bind} = 30$, $B_{\rm scratch} = 120$, and deployment horizon $H = 200$:

| Finite World | Structural Match | Un-Gated Forced Transfer | Cold-Start $B_{\rm scratch}$ | Paid Abort Gate (Prospective / Sunk-Probe) | Exact Verdict |
| :--- | :---: | ---: | ---: | :---: | :--- |
| **`W'_1`** (Isomorphic $B_8$, $\delta_{\rm mis}=0$) | Exact $\alpha_M \in B_8$ | `30` | `120` | **`30`** / **`30`** | **`4.0×` saving ($> 3\times$)**; exhaustive $B_4$ ($384/384$): `12` vs `48` (`4.0×`) |
| **`W'_2`** (Mismatch $\delta_{\rm mis}=\frac34$, $H=200$) | $\Delta_{\rm mis}=150 > 120$ | **`180`** (`-60` neg. transfer) | `120` | **`120`** (`0` neg.) / **`150`** (cap $+30$) | Forced transfer fails (`330` at $H=400$); abort gate cures it cleanly |
| **`W'_3`** (Salvage $\delta_{\rm mis}=\frac12$, $H=200$) | $\Delta_{\rm mis}=100 \in (90,120)$ | `130` | `120` | **`120`** (abort) / **`130`** (salvage $< 150$) | Cleanly separates ex-ante (`90`) vs ex-post (`120`) thresholds |
| **`W'_broken`** (Dead / collapsed channel) | $\alpha_M \notin B_8$ | Catastrophic | `120` | Early abort in **`1`** tick (dead) / **`4`** ticks (collision) | Caught during binding before deployment |


---

## 3. Exact Cold Verification (`checks/sparse_higher_order_and_binding.py`)

Running `python -I -B research/jepa/checks/sparse_higher_order_and_binding.py` executes **`8,612` independent pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, zero NumPy/SciPy/PyTorch) with **`0` discrepancies** (`EXIT=0`):
- **Theorem 1A (`620` checks):** Exhaustive $2^D$ support-matrix verification for $k=3, D \in \{6, 8\}$ ($64$ and $256$ query supports), exact deterministic floor (`19`/`20`, `55`/`56`), Yao minimax $(q+1)/\binom{D}{k}$ ceiling across all $q$, exact `Fraction` Las Vegas means (`209/20`, `230/21`, `1595/56`, `1652/57`), $\delta=\frac14$ floors (`14`, `41`), and exponential gap vs Shannon floor up to $D=64$.
- **Theorem 1B (`3,241` checks):** Exhaustive verification of Static-Block BS, Hwang GBS, and Unknown-$k$ Galloping BS across **all** $\binom{D}{3}$ worlds for $D \in \{6, 8, 12, 16\}$ ($856 \times 3 = 2,568$ runs) plus $D \in \{32, 64\}$ scaling samples, $s=2, k=3, D=16$ multi-term positive unions + exact local Walsh-Hadamard `CoFundEscrow` recovery, exhaustive $2^6$ randomized Walsh-Hadamard switchback identity (`0` vs `1/2`), and exhaustive `BCH [15, 5, 7]` verification (`576/576` unique 10-probe syndromes over $\mathbb{F}_{16}$).
- **Counterexamples 1A/1B/1C (`275` checks):** Exact-$k$ lockout (`20/20` misses at $D=6$, `56/56` at $D=8$), 2-term signed cancellation (`49` false-zero clamps, `32/64 = 1/2` switchback detection), and exhaustive $2^D$ pure 3-XOR spectra (`0` on every degree-1, degree-2, and wrong degree-3 Walsh-Hadamard coefficient for $D=6, 8$).
- **Theorem 2A (`124` checks):** Exhaustive $4! = 24$ output permutations (`9` derangements), exact KL excess log-loss $\Delta L_{\rm neg}(p, K) > 0$ for $K \in \{2, 4, 8\}$, exhaustive $384$-element $B_4$ zero-shot audit (avg `1/2`, worst `1`), and exhaustive $2^6 \times \binom{6}{3}$ balanced action-permutation identity $\max \mathrm{Err} = \frac12 + \frac{\min(r, 6-r)}{6}$.
- **Theorem 2B (`3,735` checks):** Exact scalar identity $Q_{\rm bind}^{\rm scalar}(S_d) = d\lceil\log_2 d\rceil - 2^{\lceil\log_2 d\rceil} + 1$ for $d = 2..32$, exhaustive bit-plane & scalar binding across **all `384`** elements of $B_4$ (`3` ticks / `9` scalar probes), **all `720`** permutations of $S_6$ (`4` ticks / `11` scalar probes), deterministic test suites on $B_8$ (`4` ticks / `25` scalar) and $B_{16}$ (`5` ticks / `65` scalar), and **all `1,344`** affine maps in $\mathrm{AGL}(3, \mathbb{F}_2)$ (`4` ticks).
- **Theorem 2C & Counterexamples (`617` checks):** World `W'_1` exact `4×` saving (`30` vs `120`) + exhaustive `384/384` $B_4$ `4×` saving (`12` vs `48`), `W'_2` negative transfer cured (`180 -> 120` prospective / `150` sunk), `W'_3` 3-zone salvage separation (`120` vs `130`), full $5 \times 9 \times 5 = 225$-point rational sweep confirming deterministic regret cap $\le B_{\rm bind}^{\rm probe}$, and early-abort collision detection (`1` tick dead / `4` ticks collapse).

---

## 4. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprints

*Scope Note:* The two operator specifications below are **implementation proposals** translating Theorems 1A–2C into `OCCAM-FLOW` without altering any frozen Layer 1 / Layer 2A axiom or existing file. Both pair a **differentiable / trainable continuous relaxation** (for online gradient or bandit adaptation) with a **hard discrete snap audited by Layer 2A exact certificates** (`solve_ripr` `C05`, `PAID` `C06`, `ThreeConditionCutAuditor` `C22`).

### 4.1 `SparseGroupInteractionProber` (Layer 2B · Proposed `op_id="L2B.sparse_group_interaction_prober"`)

- **Role & Coupling:** Extends `L2B.action_group_switchback` and `L2B.paired_interaction_prober` (`C21`) to $k \ge 3$ interactions and feeds discovered active supports $U^*$ directly into Layer 1 `L1.cofund_escrow` (`C13`).
- **Exact Discrete Mode (Theorem 1B):**
  1. **Ternary clamped port ($U \in \{-1,0,+1\}^D$):** Triggered when all $m=1$ marginal and $m=2$ pairwise `solve_ripr` certificates stay at `0` despite positive residual variance. Runs complement-clamped `Hwang GBS` (when target order $k$ is budgeted) or `Unknown-k Galloping BS` using witness $g(A) = \mathbf{1}\{\widehat{\Delta}(A) > \tau_{\rm mad}\}$, where $\widehat{\Delta}(A) = |\hat{Y}(+1_{[D]}) - \hat{Y}(u^{(-A)})|$ (paired with randomized antipodal draws $u_{[-A]} \sim \mathrm{Unif}\{-1,+1\}^{D-|A|}$ to defeat Counterexample 1B signed cancellation!).
  2. **Pure binary port ($U \in \{-1,+1\}^D$):** Executes randomized Walsh-Hadamard switchback masks $R \subseteq A$ ($t = \lceil \log_2(Q_{\max}/\delta)\rceil$ repeats per group test) or precomputed BCH parity-check probe matrices $H \in \mathbb{F}_2^{m \times D}$ ($d_{\min} \ge 2k+1$).
  3. **Local `CoFundEscrow` Stage 2:** Clamps $[D]\setminus \hat{U}^*$ to `0` and runs local Walsh-Hadamard / tensor identification over $2^{|\hat{U}^*|}$ only, requesting Layer 1 `CoFundEscrow` admission on the exact active $k$-tuple(s).
- **Trainable Relaxation Hook (Continuous Actuators):** Parameterize a soft group-clamp gate $m_j = \sigma(\theta_j / \tau) \in (0, 1)$ minimizing $\mathcal{L}_{\rm grp}(\theta) = \mathbb{E}[(Y(u) - \hat{Y}(m \odot u))^2] + \lambda_1 \|m\|_1$ with temperature annealing $\tau \downarrow 0$, then **snap** $\hat{U}^* = \{j : m_j > \frac12\}$ and verify with exact discrete complement-clamped / switchback probes before granting `CoFundEscrow` bits!
- **Complexity & Runtime Falsification Checks:**
  - **Probe complexity:** $\le k\log_2(D/k) + 2k$ (known $k$), $\le 2u\log_2(D/u) + 2u + 1$ (unknown $u \le sk$), or $m = O(k\log_2 D)$ non-adaptive BCH probes.
  - **Falsification Check F1 (Counterexample 1A Lockout Detector):** If $u = (+1,\dots,+1)$ AND $t$ independent random full-support antipodal probes $u \sim \mathrm{Unif}\{-1,+1\}^D$ all yield `0` variance while residual loss remains nonzero under sparse activations, certify **monotone-support violation** and refuse to claim $S^* = \varnothing$ (report exact-$k$ lockout boundary).
  - **Falsification Check F2 (Layer 2A RIPr Empowerment Gate):** Every discovered $k$-tuple $\hat{S}$ must pass `solve_ripr` ($B_\lambda(\hat{S}) > 0$) on a held-out private switchback batch before `CoFundEscrow` commits bits to `FlatBitPool`.

### 4.2 `ActiveCarrierBinder` (Layer 2B / Layer 3 `OrganBank` Upgrade · Proposed `op_id="L2B.active_carrier_binder"`)

- **Role & Coupling:** Replaces passive/zero-shot gauge fitting in Layer 3 `L3.organ_bank` (`C15`, `C17`, `C20`) with active $O(d\log_2 d)$ carrier identification $\hat{\alpha}_M \in \mathcal{G}_d$ and deterministic Layer 2A/Axiom III abort-to-cold-start gating.
- **Exact Active Protocol (Theorems 2B–2C):**
  1. **Stage 0 Pre-Screen (0 probes):** Compute exact rational binding price $B_{\rm bind}(\mathcal{G}_d) = B_{\rm bind}^{\rm probe} + B_{\rm bind}^{\rm exec}$ (`1 + ceil(log2 d)` vector ticks or `d + d*ceil(log2 d) - 2^ceil(log2 d) + 1` scalar probes for $B_d$, plus $Q_{\rm ver}$ audit probes). If $B_{\rm bind} \ge B_{\rm scratch}$, **abort immediately at `0` probes** and invoke `GrowFreshOrgan`.
  2. **Active Bit-Plane / Scalar Switchback Binding:** Execute Tick 0 ($u^{(0)} = +1_{[d]}$) + binary-address Walsh ticks $t = 1, \dots, \lceil \log_2 d \rceil$ (or $d+1$ affine ticks for $\mathrm{AGL}(d)$). Run immediate integrity check (zero-response abort at Tick 0; index collision abort at Tick $\lceil\log_2 d\rceil$).
  3. **Post-Binding Verification Audit & Paid Abort Gate:** Run $Q_{\rm ver}$ fresh randomized switchback probes comparing $W'(u)$ against $W_{\rm src}(\hat{\alpha}_M(u))$ to estimate mismatch rate $\hat{\delta}_{\rm mis}$ (and lower/upper confidence bounds via Layer 2A `PAID` `C06`), forming $\widehat{\Delta}_{\rm mismatch} = \min(H \cdot \hat{\delta}_{\rm mis}, B_{\rm patch})$. Enforce the exact Axiom III Paid Abort Gate:
     $$
      \text{Prospective lease: } B_{\rm bind} + \widehat{\Delta}_{\rm mismatch} > B_{\rm scratch}
      \quad\Big(\text{One-shot sunk probe: } B_{\rm bind}^{\rm exec} + \widehat{\Delta}_{\rm mismatch} > B_{\rm scratch}\Big)
      \implies \text{ABORT \& } \texttt{GrowFreshOrgan}.
     $$
- **Trainable Relaxation Hook (Continuous / Noisy Sensors):** Parameterize a differentiable signed-permutation carrier $\tilde{\alpha}_M(u) = (P_\tau \odot \tanh(\phi)) u + b$ via temperature-annealed Sinkhorn projection $P_\tau = \mathrm{Sinkhorn}(W / \tau) \in \mathcal{B}_d$ (Birkhoff polytope) fit on active switchback pairs $\{(u^{(t)}, y^{(t)})\}_{t=0}^{\lceil\log_2 d\rceil}$ by minimizing $\sum_t \|y^{(t)} - W_{\rm src}(\tilde{\alpha}_M(u^{(t)}))\|_2^2 + \lambda_{\rm ent} H(P_\tau)$, then **snap** $P_\tau \to \hat{\pi} \in S_d$ (Hungarian / argmax bijection check) and $\operatorname{sgn}(\phi) \to \hat{s} \in \{\pm 1\}^d$ for exact `FlatBitPool` bit billing ($|\hat{\alpha}_M| = d + \lceil\log_2(d!)\rceil$ bits) and Stage-1 abort auditing!
- **Complexity & Runtime Falsification Checks:**
  - **Probe complexity:** $1 + \lceil\log_2 d\rceil$ vector ticks ($d(1+\lceil\log_2 d\rceil)$ bits) / $d + d\lceil\log_2 d\rceil - 2^{\lceil\log_2 d\rceil} + 1$ scalar probes for $B_d$; $d+1$ ticks for $\mathrm{AGL}(d)$.
  - **Falsification Check F3 (Bijection Integrity Gate):** Reject $\hat{\alpha}_M \notin B_d$ immediately whenever Tick 0 exhibits a dead channel or bit-plane decoding collides on two output channels (`W'_broken`).
  - **Falsification Check F4 (Zero-Shot Negative-Transfer Audit):** Log $C_{\rm gated} - B_{\rm scratch}$ on every cross-world transfer; verify empirically $C_{\rm gated} \le B_{\rm scratch} + B_{\rm bind}^{\rm probe}$ on **100%** of episodes (and $C_{\rm gated} \le B_{\rm scratch}$ on prospective leases), catching any miscalibrated $\widehat{\Delta}_{\rm mismatch}$ via Layer 2A `RestartSupermartingaleR` (`C06`, `C21`).
