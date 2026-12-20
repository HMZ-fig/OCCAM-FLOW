# Compute-Bounded Causal Rate-Distortion ($\mathcal{V}_\tau$-Information) & Exact Time–Space Organ Consolidation Law

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms), supplemented by explicitly declared finite compute-model premises (§0).
> **Cold Verification.** [`checks/compute_bounded_ledger.py`](../checks/compute_bounded_ledger.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `885` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Meta-Theory §1–§2](../../Meta/META_THEORY.md#1-measurement-conventions-and-invariances) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Causal Rate-Distortion (`C24`)](CAUSAL_RATE_DISTORTION.md) · [Reserving Capacity (`C03`)](RESERVING_CAPACITY.md) · [Growth by Continuation (`C13`)](GROWTH_BY_CONTINUATION.md)

## Position in the Theory Tower

| Question | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| When does a tiny $O(1)$-bit law still yield **zero** usable causal information per tick? | [`CAUSAL_RATE_DISTORTION.md`](CAUSAL_RATE_DISTORTION.md) (`C24`) & [`META_THEORY.md`](../../Meta/META_THEORY.md#1-measurement-conventions-and-invariances) (§1 Runtime) | Restrict per-tick predictors to bounded-gate / bounded-depth / bounded-query local programs $\mathcal{V}_\tau$ ($\le \tau$ ops/tick) instead of unbounded Bayes decoders. | Unbounded $I(Y;C\mid U)=1$ bit collapses to **exact** $I_{\mathcal{V}_\tau}(Y;C\mid U)=0$ for all $\tau<\tau^*$; deterministic precomputation breaks DPI (`0 -> 1` bit); zero-error width jumps on an exact staircase $R_{\rm comp}^{\rm bit}(0,\tau)=(7,4,3)$. |
| Why do brains & neural networks materialize compact laws as thick frozen weights (`OrganCapsule`)? | [`SHARED_MEMORY.md`](SHARED_MEMORY.md#1-a-single-edit-under-the-three-axioms) (`C14`) & [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (Axiom III) | Couple Axiom II–III reversible-cut `LedgerJ` with additive serial compute cost $\kappa\cdot\mathrm{Cost}_{\rm tick}(C)$ and tick deadline $\tau$ over $T_{\rm reuse}$ queries. | Reuse $f$ drives an exact phase transition: compile at $f>f_{\rm compile}^*$, hold across hysteresis band $[f_{\rm evict}^*, f_{\rm compile}^*]$, evict at $f<f_{\rm evict}^*$; hard deadlines ($\mathrm{Cost}_{\rm sym}>\tau$) force thick caching even at low reuse and $\kappa=0$. |

---

## 0. Axiomatic Grounding & Explicitly Declared Compute-Model Premises

Under Axioms I–III (`META_THEORY.md` §2.1):
- **Axiom I (`Causal Port`):** Within the clean bath window $N_b$, the environment evolves by a reversible permutation $\Upsilon_u$ and exposes finite port alphabets $(U, Y) \in \mathcal U \times \mathcal Y$ from hidden world history $G$.
- **Axiom II (`Reversible Cut`):** Internal resident state occupies a finite physical pool `FlatBitPool` of width $B_{\rm core}$ bits (`C01`, `C03`). An isolated reversible edit $(D, \text{in}) \leftrightarrow (C, \text{out})$ obeys exact bit conservation $H_{\rm in}(C\mid D) - H_{\rm out}(D\mid C) = H(C) - H(D)$ (`C14`).
- **Axiom III (`Local Programs & Accountable Edits`):** A configuration $c=\Pi_{\mathfrak C}(M)$ executes a finite local graph $\mathcal G=(V,E,d)$ with fixed-width storage $B(\mathcal G)=\sum_v|p_v|+\sum_e|\alpha_e|\le B_{\rm core}$ and explicit serial work ledger (`META_THEORY.md` §1: *"Actual serial work adds in physical units"*).

Because Axioms I–III do **not** by themselves fix the elementary gate basis or tick deadline, we declare the following **Compute-Model Premises** explicitly (and never smuggle them into Axioms I–III):

1. **Nested Compute-Bounded Predictor Hierarchy $\mathcal{V}_\tau$.** Fix an integer per-tick compute budget $\tau \in \mathbb Z_{\ge 0}$. A predictor $Q(y \mid c, u) \in \mathcal{V}_\tau$ is an executable conditional law produced by running a local program of operational cost $\le \tau$ on resident record $C \in \{0,1\}^B$ and feeding a bounded readout to a conditional output head $q_u(\cdot \mid z) \in \Delta(\mathcal Y)$, with $\mathcal{V}_0 \subseteq \mathcal{V}_1 \subseteq \dots \subseteq \mathcal{V}_\infty$. We analyze three exact discrete models:

| Model | Symbol | What Costs `1` Unit of Budget $\tau$ | Allowed at $\tau = 0$ (on $C \ne \varnothing$) | Exact Input Dependency Cone |
| :--- | :---: | :--- | :--- | :--- |
| **Fan-In-2 Gate Circuit** ($r$-wire readout) | $\mathcal{V}_\tau^{{\rm gate},(r)}$ (default $r=1$: $\mathcal{V}_\tau^{\rm gate}$) | One binary fan-in-2 gate from **all $16$ Boolean ops** $\{0,1\}^2\to\{0,1\}$ (arbitrary fan-out DAG) | Constants or up to $r$ raw coordinate wires of $C$ (wire read free) | $|V_{\rm in}| \le \tau + r$ coordinates of $C$ |
| **Bounded-Depth Fan-In-2 Circuit** ($r$-wire) | $\mathcal{V}_d^{{\rm depth},(r)}$ | One parallel circuit layer of fan-in-2 gates (all $16$ ops) | Constants or up to $r$ raw wires | $|V_{\rm in}| \le r \cdot 2^d$ coordinates of $C$ |
| **Adaptive Decision Tree** (Query Budget) | $\mathcal{V}_\tau^{\rm DT}$ | One adaptive coordinate read $C_i$ (conditioned on $U$ and prior reads) | Zero reads of $C$ (baseline $q_u(y)$ only) | $\le \tau$ queried coordinates per root-to-leaf path |

   In all three models, on the empty record $C = \varnothing$, no $C$-wires exist, so $\inf_{Q \in \mathcal{V}_\tau} \mathbb E[-\log_2 Q(Y\mid \varnothing, U)] = H(Y\mid U)$ for every $\tau \ge 0$ (assuming $\mathcal{V}_0$ contains every valid $C$-independent distribution $q(y\mid u) \in \Delta(\mathcal Y)$). Notice we generously grant the output head $q_u(\cdot \mid z)$ free access to the action $U$ and allow $U$ to select the $\tau$-bounded circuit $g_u(C)$; our impossibility lower bounds hold even against this stronger family!

2. **Billed Resident Bit-Width vs. Unbounded Shannon Entropy (Anti-Handwaving Distinction).** Under unbounded computation, any deterministic compilation $C_{\rm org} = \mathrm{Compile}(C_{\rm sym})$ satisfies $H(C_{\rm org}) = H(C_{\rm sym})$ identically. Yet in Axiom III's `FlatBitPool`, a resident representation $C \in \{0,1\}^{B(C)}$ that serves direct $\tau$-bounded reads cannot be kept in slow entropy-compressed form: it occupies physical register width $B(C)$ bits (lower-bounded by the compute-bounded rate $R_{\rm comp}^{\rm bit}(D,\tau)$ of §1.4). In §2, $H(C)$ denotes the Axiom III billed resident bit-count — matching literal Shannon entropy on independent stored distinctions (`C14`) and exact `FlatBitPool` fixed field width $B(C)$ on materialized redundant caches — with reversible exchange widths $(H_{\rm in}(C\mid D), H_{\rm out}(D\mid C))$ obeying exact conservation $H_{\rm in}(C\mid D) - H_{\rm out}(D\mid C) = H(C) - H(D)$.

---

## 1. Theorem A — Compute-Bounded Causal Rate-Distortion $R_{\rm comp}(D,\tau)$ & $\mathcal{V}_\tau$-Information Separation

### 1.1 [Exact Identity] $\mathcal{V}_\tau$-Information Decomposition, Monotonicity, & Oracle $G$-Cancellation

For any finite causal port law $(G, U, Y)$, internal record $C \preceq G$ ($Y \perp C \mid (G, U)$), and compute-bounded predictor class $\mathcal{V}_\tau$ containing $P_{Y \mid U}$, define the **compute-bounded predictive entropy** and **compute-bounded causal information**:
$$
 H_{\mathcal{V}_\tau}(Y \mid C, U) := \inf_{Q \in \mathcal{V}_\tau} \mathbb E_{(C,U,Y)}\!\big[-\log_2 Q(Y \mid C, U)\big],
 \qquad
 I_{\mathcal{V}_\tau}(Y; C \mid U) := H_{\mathcal{V}_\tau}(Y \mid \varnothing, U) - H_{\mathcal{V}_\tau}(Y \mid C, U).
$$
Define the **compute-gap KL penalty** and **compute-bounded oracle excess distortion**:
$$
 \Delta_{\rm comp}(\tau; C) := \inf_{Q \in \mathcal{V}_\tau} \mathbb E_{C,U}\!\big[D_{\rm KL,2}\big(P_{Y \mid C, U} \,\Vert\, Q_{\cdot \mid C, U}\big)\big] \ge 0,
 \qquad
 D_{\rm comp}(C; \tau) := H_{\mathcal{V}_\tau}(Y \mid C, U) - H(Y \mid G, U).
$$
1. **Exact Decomposition:** For every $\tau \ge 0$ and every finite law $(C, U, Y)$,
   $$
    \boxed{H_{\mathcal{V}_\tau}(Y \mid C, U) = H(Y \mid C, U) + \Delta_{\rm comp}(\tau; C),
    \qquad
    I_{\mathcal{V}_\tau}(Y; C \mid U) = I(Y; C \mid U) - \Delta_{\rm comp}(\tau; C).}
   $$
2. **Monotonicity in Compute Budget $\tau$:** Whenever $\tau_1 \le \tau_2$ ($\mathcal{V}_{\tau_1} \subseteq \mathcal{V}_{\tau_2}$),
   $$
    0 \le I_{\mathcal{V}_{\tau_1}}(Y; C \mid U) \le I_{\mathcal{V}_{\tau_2}}(Y; C \mid U) \le I(Y; C \mid U),
    \qquad
    H(Y \mid U) \ge H_{\mathcal{V}_{\tau_1}}(Y \mid C, U) \ge H_{\mathcal{V}_{\tau_2}}(Y \mid C, U) \ge H(Y \mid C, U).
   $$
   *Graduated Nonlinear Monotonicity Witness:* On the 5-bit Axiom I–II reversible Toffoli-XOR involution $\Psi(x) = (x_0 \oplus x_1 \oplus x_2 \oplus (x_3 \wedge x_4), x_1, x_2, x_3, x_4)$ with $Y = U \oplus [\Psi(C)]_0$, exact exhaustive optimization over $\mathcal{V}_\tau^{\rm gate}$ gives the strictly climbing profile:
   $$
    I_{\mathcal{V}_0} = 0,\quad I_{\mathcal{V}_1} = 0,\quad
    I_{\mathcal{V}_2} = 1 - h_2(\tfrac14) \approx 0.188722,\quad
    I_{\mathcal{V}_3} = 1 - \tfrac34 h_2(\tfrac13) \approx 0.311278,\quad
    I_{\mathcal{V}_4} = 1\text{ bit}
   $$
   (attained at $\tau = 3$ by the 3-gate circuit $z = (\neg x_3) \wedge (x_0 \oplus x_1 \oplus x_2)$, verified optimal over all $2^{16} = 65{,}536$ functions of $\le 4$ coordinates).
3. **Exact Oracle $G$-Cancellation (`C24` Extension):** For **any** two candidates $C_1, C_2 \preceq G$ with $Y \perp C_i \mid (G, U)$, $D_{\rm comp}(C_i; \tau) = I(Y; G \mid C_i, U) + \Delta_{\rm comp}(\tau; C_i)$, and the unobservable oracle floor $H(Y \mid G, U)$ cancels identically:
   $$
    \boxed{D_{\rm comp}(C_1; \tau) - D_{\rm comp}(C_2; \tau)
    = H_{\mathcal{V}_\tau}(Y \mid C_1, U) - H_{\mathcal{V}_\tau}(Y \mid C_2, U)
    = I_{\mathcal{V}_\tau}(Y; C_2 \mid U) - I_{\mathcal{V}_\tau}(Y; C_1 \mid U).}
   $$
*Proof.* Writing $\mathbb E[-\log_2 Q(Y\mid C,U)] = H(Y\mid C,U) + \mathbb E[D_{\rm KL,2}(P_{Y\mid C,U}\Vert Q_{\cdot\mid C,U})]$ and taking $\inf_{Q\in\mathcal{V}_\tau}$ proves (1); nested infima over $\mathcal{V}_0\subseteq\mathcal{V}_{\tau_1}\subseteq\mathcal{V}_{\tau_2}\subseteq\mathcal{V}_\infty$ with $P_{Y\mid U}\in\mathcal{V}_0$ prove (2); subtracting $D_{\rm comp}(C_2;\tau)$ from $D_{\rm comp}(C_1;\tau)$ eliminates $H(Y\mid G,U)$ identically, proving (3). $\square$

### 1.2 [Conditional Theorem] Fan-In-2 Cone Lemma & Reversible LFSR $\Phi^9$ Separation

*Extra Premises:* Compute-Model Premises of §0 ($\mathcal{V}_\tau^{{\rm gate},(r)}$, $\mathcal{V}_d^{{\rm depth},(r)}$, or $\mathcal{V}_\tau^{\rm DT}$); Axiom I–II reversible port world.

**Lemma (Exact Fan-In-2 Cone Bound).** Let $g: \{0,1\}^m \to \{0,1\}^r$ be computed by an arbitrary DAG of $\tau \ge 0$ fan-in-2 Boolean gates (all $16$ binary gates and unrestricted fan-out allowed). Let $V_{\rm in} \subseteq \{0,\dots,m-1\}$ be the set of input coordinates with a directed path to at least one of the $r$ output wires. Then:
$$
 \boxed{|V_{\rm in}| \le \tau + r \qquad (\text{and } |V_{\rm in}| \le r \cdot 2^d \text{ for depth } d).}
$$
*Proof.* Let $H$ be the induced ancestor DAG on $V_{\rm in} \cup G$, where $G$ is the set of active gates ($|G| \le \tau$). Every gate $v \in G$ has in-degree $\mathrm{deg}_H^-(v) \le 2$ and inputs have in-degree $0$, so $|E(H)| \le 2|G|$. Conversely, every vertex in $V_{\rm in} \cup G$ has out-degree $\mathrm{deg}_H^+(v) \ge 1$ except at most the $r$ output wires, so $|E(H)| \ge |V_{\rm in}| + |G| - r$. Combining yields $|V_{\rm in}| + |G| - r \le 2|G| \implies |V_{\rm in}| \le |G| + r \le \tau + r$. At depth $d$, each output wire's fan-in-2 tree reaches at most $2^d$ inputs, giving $|V_{\rm in}| \le r \cdot 2^d$. $\square$

**Theorem A (Exact Finite-World Separation).** Fix $m \ge 2$ and a reversible Axiom I–II primitive shift-XOR LFSR permutation $\Phi_m: \{0,1\}^m \to \{0,1\}^m$. Concretely, for $m = 4$ (and identically for $m \in \{6, 7\}$ with the **same $O(1)$-bit 1-XOR local rule**!):
$$
 \Phi_m(x_0, x_1, \dots, x_{m-1}) := (x_1, \dots, x_{m-1},\; x_0 \oplus x_1),
 \qquad
 \Phi_m^{-1}(y_0, \dots, y_{m-1}) = (y_{m-1} \oplus y_0,\; y_0, \dots, y_{m-2}).
$$
For $m = 4$, $\Phi_4$ has exact period $15$ on $\{0,1\}^4 \setminus \{0\}$ and at round $k_4^* = 9$ satisfies $[\Phi_4^9(x)]_3 = x_0 \oplus x_1 \oplus x_2 \oplus x_3$ for all $16$ states (likewise $k_6^* = 53$ on period $63$, $k_7^* = 115$ on period $127$, and $k_8^* = 168$ on period $255$ for $x^8+x^4+x^3+x^2+1$). Let $C = S_0 \sim \mathrm{Unif}\{0,1\}^m$, $U \sim \mathrm{Unif}\{0,1\}$ independent, and $Y = U \oplus [\Phi_m^{k_m^*}(C)]_{m-1}$. Then:
1. The symbolic world law has **$O(1)$ description length** (one shift + one XOR tap), unbounded causal information is $I(Y; C \mid U) = \mathbf{1}$ **bit**, and Layer 2A `solve_ripr` (`C05`) certifies exact empowerment $B_\lambda = 1$ bit given $C$ ($\sum_y \max_u P(Y=y\mid U=u,C=c) = 2$).
2. Yet for **every** compute budget below the exact threshold ($\tau < \tau^* := m - r$ in $\mathcal{V}_\tau^{{\rm gate},(r)}$; $d < d^* := \lceil \log_2(m/r) \rceil$ in $\mathcal{V}_d^{{\rm depth},(r)}$; $\tau < \tau_{\rm DT}^* := m$ in $\mathcal{V}_\tau^{\rm DT}$), compute-bounded causal information vanishes **identically**:
   $$
    \boxed{I_{\mathcal{V}_\tau}(Y; C \mid U) = \mathbf{0\text{ bits}} \quad (\forall\, \tau < \tau^*),
    \qquad
    I_{\mathcal{V}_{\tau^*}}(Y; C \mid U) = \mathbf{1\text{ bit}} = I(Y; C \mid U).}
   $$
*Proof & Sharp Characterization.* For $\tau < m - r$, the Cone Lemma gives $|V_{\rm in}| \le \tau + r < m$, leaving at least one untouched bit $x_{j^*}$ independent of $(g_u(C), U)$ and uniform on $\{0,1\}$; hence $P(Y=1 \mid g_u(C)=z, U=u) = \frac12$ identically for every $(z, u)$, forcing $H_{\mathcal{V}_\tau}(Y\mid C,U)=1$ and $I_{\mathcal{V}_\tau}=0$. The identical unqueried-bit argument holds for every leaf of any adaptive decision tree of depth $\le m - 1$. At $\tau = m - 1$ ($r = 1$), a balanced XOR tree of $m - 1$ gates and depth $\lceil \log_2 m \rceil$ computes $Y \oplus U$ exactly, giving $I_{\mathcal{V}_{\tau^*}} = 1$. By Boolean Fourier analysis on $\{0,1\}^m$, exact zero correlation with all subsets of size $\le m - 1$ (`(m-1)`-resilience) uniquely characterizes full parity $\bigoplus_{j=0}^{m-1} x_j$ (up to complement). $\square$

*Exhaustive Cold Check on $m=4$ ($r=1, \tau^*=3$):* Brute-force enumeration of **100% of all** $\tau=0$ (`6`), $\tau\le 1$ (`70`), and $\tau\le 2$ (`526`) distinct fan-in-2 truth tables over all $16$ binary gates (`602` total) plus all `130` adaptive decision-tree leaf constraints up to depth $3$ verifies exact `Fraction(1, 2)` conditional laws everywhere (`0` bits), jumping to `1` bit at $\tau = 3$.

### 1.3 [Sharp Counterexample / Failure Boundary] Data-Processing Inequality (DPI) Failure

In the $\Phi_4^9$ world above, define the deterministic 1-bit compiled cache $f(C) := [\Phi_4^9(C)]_3 = C_0 \oplus C_1 \oplus C_2 \oplus C_3 \in \{0,1\}$. Although $Y \perp f(C) \mid (C, U)$ and classical Shannon DPI holds ($I(Y; f(C) \mid U) = 1 \le 1 = I(Y; C \mid U)$), for **every** $\tau \in \{0, 1, 2\}$ in $\mathcal{V}_\tau^{\rm gate}$ (and every $\tau \in \{1, 2, 3\}$ in $\mathcal{V}_\tau^{\rm DT}$):
$$
 \boxed{I_{\mathcal{V}_\tau}(Y; C \mid U) = 0 \;<\; 1 = I_{\mathcal{V}_\tau}(Y; f(C) \mid U).}
$$
**Operational Meaning:** Deterministic computation (precomputing/compiling a law into cached state or frozen weights) **strictly creates $\mathcal{V}_\tau$-accessible causal information (`0 -> 1` bit)** without acquiring a single new bit from the external world port!

### 1.4 [Conditional Theorem] Exact Compute-Bounded Causal Rate-Distortion Staircase $R_{\rm comp}^{\rm bit}(0, \tau)$

Define the **compute-bounded causal rate-distortion width** for distortion $D \ge 0$ and tick budget $\tau \ge 0$ over all deterministic finite encoders $E: \mathcal G \to \{0,1\}^B$:
$$
 R_{\rm comp}^{\rm bit}(D, \tau) := \min\!\Big\{ B \in \mathbb Z_{\ge 0} : \exists\, E: \mathcal G \to \{0,1\}^B \text{ with } D_{\rm comp}(E(G); \tau) \le D \Big\}.
$$
Clearly $R_{\rm comp}^{\rm bit}(D, \tau_1) \ge R_{\rm comp}^{\rm bit}(D, \tau_2) \ge R_{\rm comp}^{\rm bit}(D, \infty)$ for $\tau_1 \le \tau_2$. Consider the **All-Parity Query World on $\mathbb F_2^m$**: hidden state $X \sim \mathrm{Unif}\{0,1\}^m$, query-action $U = (q, a) \sim \mathrm{Unif}((\mathbb F_2^m \setminus \{0\}) \times \{0,1\})$, port response $Y = a \oplus \langle q, X \rangle$ (certified `solve_ripr` $B_\lambda = 1$ bit on every query $q$). For $m = 3$, unconditionally over **all arbitrary (including nonlinear!) encoders** $E: \{0,1\}^3 \to \{0,1\}^B$ and all $16$ binary gates ($\mathcal{V}_\tau^{\rm gate}$, $r=1$):
$$
 \boxed{R_{\rm comp}^{\rm bit}(0, 0) = 7 \;>\; R_{\rm comp}^{\rm bit}(0, 1) = 4 \;>\; R_{\rm comp}^{\rm bit}(0, \tau \ge 2) = 3 = R_{\rm Shannon}(0).}
$$
*Proof.* (i) $\tau=0$: all $7$ non-zero parities on $\{0,1\}^3$ are balanced, distinct, and pairwise non-complementary; since 0-gate readouts return only raw coordinates (up to complement), Pigeonhole forces $B \ge 7$, attained by $C_{\rm org} = (\langle q, X\rangle)_{q\ne 0}$. (ii) $\tau=1$: any 3-bit zero-error encoder $E:\{0,1\}^3\to\{0,1\}^3$ must be a bijection (since all 7 parities determine $X$), so $C=E(X)\sim\mathrm{Unif}\{0,1\}^3$; over uniform 3-bit inputs and all $16$ binary gates, $\le 1$ gate produces **exactly $6$** distinct balanced functions up to complement ($\{c_0, c_1, c_2, c_0\oplus c_1, c_0\oplus c_2, c_1\oplus c_2\}$). By Pigeonhole ($6 < 7$), $B = 3$ is impossible for all $8! = 40{,}320$ nonlinear bijections; $B = 4$ is attained by $C_{\rm mid} = (x_0, x_1, x_2, x_0\oplus x_1)$. (iii) $\tau\ge 2$: $C_{\rm sym}=(x_0,x_1,x_2)$ achieves $0$ error in $\le 2$ gates, and $H(X)=3$ forbids $B\le 2$. For general $m$, $\tau=0$ forces $R_{\rm comp}^{\rm bit}(0,0)=2^m-1$, and $\tau=1$ yields at most $B + 5\binom{B}{2}$ genuinely distinct non-constant functions (up to complement, since $5$ of the $16$ binary gate complementary pairs genuinely depend on both inputs), forcing $R_{\rm comp}^{\rm bit}(0,1)=\Omega(2^{m/2})$ vs $R_{\rm comp}^{\rm bit}(0,m-1)=m$ — an **exponential space–compute separation**. $\square$

---

## 2. Theorem B — Exact Time–Space Organ Consolidation Phase Transition & Damped Hysteresis Law

### 2.1 [Exact Identity] Unified Compute-Aware `LedgerJ`

Extend `SHARED_MEMORY.md` §1 (`C14`) and `META_THEORY.md` §1 (additive serial runtime) to a resident configuration $C$ replacing incumbent $D$ inside `FlatBitPool` over an edit epoch of duration $T_{\rm ep} > 0$ containing $T_{\rm reuse} = f \cdot T_{\rm ep} \ge 0$ identically weighted query ticks (reuse frequency $f = T_{\rm reuse}/T_{\rm ep}$). Let $c > 0$ be bit rent per epoch, $a \ge 0$ write damping, $b > 0$ eviction damping ($a + b > 0$), $w > 0$ predictive-loss weight per bit per tick, $\kappa \ge 0$ additive work price per elementary op, and $\tau \ge 0$ the per-tick compute deadline. Under Axiom II's exact reversible exchange conservation $H_{\rm in}(C \mid D) - H_{\rm out}(D \mid C) = H(C) - H(D)$ (with §0's Axiom III billed resident bit-count convention),
$$
 J_{\rm comp}(C; D, \tau)
 := c H(C) + a H_{\rm in}(C \mid D) + b H_{\rm out}(D \mid C)
 + T_{\rm reuse} \cdot \left[ w \cdot H_{\mathcal{V}_\tau}(Y \mid C, U) + \kappa \cdot \mathrm{Cost}_{\rm tick}(C; \tau) \right]
$$
satisfies the **exact `C14` canonical identity** (writing $H(D \mid C) := H_{\rm out}(D \mid C)$):
$$
 \boxed{
 J_{\rm comp}(C; D, \tau)
 = (c + a) H(C) + (a + b) H(D \mid C) - a H(D)
 + T_{\rm reuse} \cdot \left[ w \cdot H_{\mathcal{V}_\tau}(Y \mid C, U) + \kappa \cdot \mathrm{Cost}_{\rm tick}(C; \tau) \right].}
$$
*Dimensional consistency:* Every term has identical units (`cost per edit epoch`): $c, a, b$ in `cost/bit`, $T_{\rm reuse}$ in `queries/epoch`, $w$ in `cost/(bit·query)`, $\kappa$ in `cost/op`, and $\mathrm{Cost}_{\rm tick}$ in `ops/query`.

### 2.2 [Conditional Theorem] Exact Compilation Threshold, Damped Hysteresis Band, & Hard-Deadline Caching

*Extra Premises:* Axioms I–III + §0 Compute-Model Premises; two feasible candidates in `FlatBitPool` ($H_{\rm sym} < H_{\rm org} \le B_{\rm core}$):
- **Compact Slow Symbolic Program $C_{\rm sym}$:** $H_{\rm sym}$ bits, full-evaluation cost $\mathrm{Cost}_{\rm sym}$ ops/tick, executed cost $\mathrm{Cost}_{\rm tick}(C_{\rm sym}; \tau)$ under budget $\tau$.
- **Materialized Thick Fast Organ $C_{\rm org}$:** $H_{\rm org} > H_{\rm sym}$ bits ($\Delta H := H_{\rm org} - H_{\rm sym} > 0$), faster execution $\mathrm{Cost}_{\rm org} < \mathrm{Cost}_{\rm sym}$ ops/tick.

Let $d_{\rm fwd} := H_{\rm in}(C_{\rm org} \mid C_{\rm sym}) \ge \Delta H$ and $d_{\rm rev} := H_{\rm out}(C_{\rm sym} \mid C_{\rm org}) \ge 0$ be the reversible exchange widths ($d_{\rm fwd} - d_{\rm rev} = \Delta H$; **nested cache:** $d_{\rm rev} = 0, d_{\rm fwd} = \Delta H$; **disjoint replacement:** $d_{\rm rev} = H_{\rm sym}, d_{\rm fwd} = H_{\rm org}$). Define the per-tick operational saving of $C_{\rm org}$ over $C_{\rm sym}$ at deadline $\tau$:
$$
 \Delta S_{\rm tick}(\tau)
 := w \cdot \underbrace{\big[H_{\mathcal{V}_\tau}(Y \mid C_{\rm sym}, U) - H_{\mathcal{V}_\tau}(Y \mid C_{\rm org}, U)\big]}_{\Delta H_{\rm err}(\tau)}
 + \kappa \cdot \underbrace{\big[\mathrm{Cost}_{\rm tick}(C_{\rm sym}; \tau) - \mathrm{Cost}_{\rm tick}(C_{\rm org}; \tau)\big]}_{\Delta \mathrm{Cost}(\tau)}.
$$
Assuming $\Delta S_{\rm tick}(\tau) > 0$ and Axiom III tie-breaking in favor of the incumbent:

1. **Exact Compilation Threshold ($D = C_{\rm sym} \to C_{\rm org}$):** Compiling into the frozen organ strictly reduces $J_{\rm comp}$ **if and only if**
   $$
    \boxed{f > f_{\rm compile}^*(\tau)
    := \frac{(c + a)\,\Delta H + (a + b)\,d_{\rm rev}}{T_{\rm ep} \cdot \Delta S_{\rm tick}(\tau)}
    = \frac{c\,\Delta H + a\,d_{\rm fwd} + b\,d_{\rm rev}}{T_{\rm ep} \cdot \big[w\,\Delta H_{\rm err}(\tau) + \kappa\,\Delta\mathrm{Cost}(\tau)\big]}.}
   $$
2. **Exact Eviction Threshold ($D = C_{\rm org} \to C_{\rm sym}$):** Evicting back to slow symbolic recomputation strictly reduces $J_{\rm comp}$ **if and only if**
   $$
    \boxed{f < f_{\rm evict}^*(\tau)
    := \frac{(c - b)\,\Delta H - (a + b)\,d_{\rm rev}}{T_{\rm ep} \cdot \Delta S_{\rm tick}(\tau)}
    = \frac{c\,\Delta H - a\,d_{\rm rev} - b\,d_{\rm fwd}}{T_{\rm ep} \cdot \big[w\,\Delta H_{\rm err}(\tau) + \kappa\,\Delta\mathrm{Cost}(\tau)\big]}.}
   $$
   *(Eviction-Lock Boundary: if $c\,\Delta H \le a\,d_{\rm rev} + b\,d_{\rm fwd}$, then $f_{\rm evict}^* \le 0$ and the compiled organ stays permanently locked for all $f \ge 0$ until bit rent $c$ rises!)*
3. **Exact Damped Hysteresis Band:** Subtracting (2) from (1) gives a strictly positive hysteresis gap proportional to damping $a + b$ and symmetric edit distance $d_{\rm fwd} + d_{\rm rev} = \Delta H + 2 d_{\rm rev}$:
   $$
    \boxed{f_{\rm compile}^*(\tau) - f_{\rm evict}^*(\tau)
    = \frac{(a + b)\,(d_{\rm fwd} + d_{\rm rev})}{T_{\rm ep} \cdot \Delta S_{\rm tick}(\tau)} > 0.}
   $$
   For a **nested additive cache** ($d_{\rm rev}=0, d_{\rm fwd}=\Delta H, T_{\rm ep}=1$):
   $$
    f_{\rm compile}^*(\tau) = \frac{(c + a)\,\Delta H}{\Delta S_{\rm tick}(\tau)},\qquad
    f_{\rm evict}^*(\tau) = \frac{(c - b)\,\Delta H}{\Delta S_{\rm tick}(\tau)},\qquad
    \Delta f_{\rm hyst}(\tau) = \frac{(a + b)\,\Delta H}{\Delta S_{\rm tick}(\tau)}.
   $$
   Hence $f$ partitions behavior into **3 exact zones**: `Compact` ($f < f_{\rm evict}^*$), `Damped Hysteresis Hold` ($f_{\rm evict}^* \le f \le f_{\rm compile}^*$), and `Consolidated Organ` ($f > f_{\rm compile}^*$).
4. **Hard Real-Time Deadline Regime ($\mathrm{Cost}_{\rm org} \le \tau < \mathrm{Cost}_{\rm sym}$):** When $C_{\rm sym}$ misses the tick deadline $\tau$, Theorem A forces a strict compute-bounded distortion jump $\Delta H_{\rm err}(\tau) > 0$. Even at **low reuse** $f$ (far below $f_{\rm compile}^{\rm soft}$) and **even when $\kappa = 0$**, compiling the thick organ is strictly mandatory whenever
   $$
    \boxed{w > w_{\rm crit}(f, \tau)
    := \frac{(c + a)\,\Delta H + (a + b)\,d_{\rm rev} - f\,T_{\rm ep}\,\kappa\,\Delta\mathrm{Cost}(\tau)}{f\,T_{\rm ep}\,\Delta H_{\rm err}(\tau)}.}
   $$

*Proof.* At incumbent $D = C_{\rm sym}$, $J_{\rm comp}(C_{\rm sym}; C_{\rm sym}) - J_{\rm comp}(C_{\rm org}; C_{\rm sym}) = f T_{\rm ep} \Delta S_{\rm tick}(\tau) - (c \Delta H + a d_{\rm fwd} + b d_{\rm rev}) > 0 \iff f > f_{\rm compile}^*(\tau)$, using $c\Delta H + a d_{\rm fwd} + b d_{\rm rev} = (c+a)\Delta H + (a+b) d_{\rm rev}$. At incumbent $D = C_{\rm org}$, $J_{\rm comp}(C_{\rm org}; C_{\rm org}) - J_{\rm comp}(C_{\rm sym}; C_{\rm org}) = (c\Delta H - a d_{\rm rev} - b d_{\rm fwd}) - f T_{\rm ep} \Delta S_{\rm tick}(\tau) > 0 \iff f < f_{\rm evict}^*(\tau)$, using $c\Delta H - a d_{\rm rev} - b d_{\rm fwd} = (c-b)\Delta H - (a+b) d_{\rm rev}$. Subtracting the two numerators yields $(a+b)(d_{\rm fwd}+d_{\rm rev})$. Rearranging $f > f_{\rm compile}^*(\tau)$ for $w$ under $\Delta H_{\rm err}(\tau) > 0$ gives $w > w_{\rm crit}(f, \tau)$. $\square$

*Verified Exact `Fraction` Lifecycle (`checks/compute_bounded_ledger.py`):*
- **Soft-Compute Nested Cycle ($\Phi_4^9$):** $H_{\rm sym}=4, H_{\rm org}=16$ ($\Delta H=12, d_{\rm rev}=0$), $\mathrm{Cost}_{\rm sym}=9, \mathrm{Cost}_{\rm org}=1$, $c=1, a=\frac13, b=\frac12, w=1, \kappa=\frac12, T_{\rm ep}=1 \implies \Delta S_{\rm tick}^{\rm soft}=4$, **$f_{\rm compile}^* = 4$**, **$f_{\rm evict}^* = \frac32$**, hysteresis width **$\frac52$**. Sweeping $f$ up `1 -> 3/2 -> 2 -> 3 -> 4 -> 9/2 -> 5 -> 6` stays `compact` through `4` and **compiles** at `9/2`; sweeping back down `5 -> 4 -> 3 -> 2 -> 3/2 -> 5/4 -> 1` **holds** `org` across `[3/2, 4]` and **evicts** back to `compact` at `5/4`!
- **Disjoint Replacement ($d_{\rm fwd}=16, d_{\rm rev}=4, a=b=\frac14$):** exact $f_{\rm compile}^* = \frac{17}{4}$, $f_{\rm evict}^* = \frac74$, $\Delta f_{\rm hyst} = \frac52$; setting $b=1 \ge c$ triggers exact eviction lock even at $f=0$.
- **Exact 3-Tier Cascade on $\mathbb F_2^3$ (`C_sym` 3b $\to$ `C_mid` 4b $\to$ `C_org` 7b):** Using Theorem A3's exact costs $(\frac57, \frac37, 0)$ gates/tick and errors $(H_{\mathcal{V}_0}=(\frac47,\frac37,0), H_{\mathcal{V}_1}=(\frac17,0,0), H_{\mathcal{V}_2}=(0,0,0))$ with $c=w=\kappa=1, a=b=0$: at $\tau=2$, marginal compute densities $\frac27 > \frac17$ gates/(tick·bit) cleanly select `sym` ($f < \frac72$), `mid` ($\frac72 < f < 7$), and `org` ($f > 7$); tightening to $\tau=0$ with $\kappa=0, w=2$ forces `org` (`7b`) even at $f=4$.

### 2.3 [Sharp Counterexample / Failure Boundary] Compute-Blind Planner Catastrophe ($\kappa = 0, \tau = \infty$)

1. **Hard-Deadline Catastrophe (Even at Low Reuse $f=2$ & $\kappa=0$):** On the $\Phi_4^9$ world ($H_{\rm sym}=4, H_{\rm org}=16, d_{\rm rev}=0$, parallel cost $\mathrm{Cost}_{\rm sym}=3$ vs $\mathrm{Cost}_{\rm org}=0$ gates) under real-time deadline $\tau = 2 < \tau^* = 3$, low reuse $f = 2$, $w = 10, c = 1, a = \frac13, b = \frac12, \kappa = 0$:
   - **Compute-blind classical planner** (unbounded $H(Y\mid C,U)=0$ for both, $\kappa=0$): computes $J_{\rm blind}(C_{\rm sym}) = 4 < 20 = J_{\rm blind}(C_{\rm org})$ and **picks $C_{\rm sym}$**.
   - **True real-time outcome at $\tau = 2$:** By Theorem A2, $C_{\rm sym}$ yields **exact $I_{\mathcal{V}_2}(Y; C_{\rm sym} \mid U) = 0$ bits** (`100%` deadline failure, `50%` random guessing every tick!). Even with generous 0-op early abort, $J_{\rm true}(C_{\rm sym}) = 4 + 2(10\cdot 1) = \mathbf{24} > \mathbf{20} = J_{\rm true}(C_{\rm org})$ (since $w = 10 > w_{\rm crit} = 8$). At $f = 10$, the blind planner pays **`104` vs `20` ($5.2\times$ blowup)**!
2. **Soft-Deadline Work Blowup ($\tau \ge 9$, true $\kappa = \frac12$, $f = 10 > f_{\rm compile}^* = 4$):** Setting $\kappa_{\rm plan} = 0$ picks $C_{\rm sym}$ (`blind 4 < 20`) and pays true cost **`49` vs `25`**, diverging linearly in $f$.

---

## 3. [Implementation Proposal] Quantifiable & Trainable Operator Blueprint (`ComputeAwarePriceLedger`)

To deploy Theorems A–B directly inside `OCCAM-FLOW` without altering Layer 1 axioms (`FlatBitPool`, `LedgerJ`, `int4_packed_bits`), we separate **exact arithmetic pricing** (Layer 2A) from **adaptive online price calibration** (Layer 2B):

### 3.1 Layer 2A Specification — Exact `Fraction` Effective-Bit-Price Gate (`ComputeAwarePriceLedger`)
Inputs (all exact `Fraction` / integer quantities): `FlatBitPool` capacity $B_{\rm core}$, current prices $(c, a, b, w, \kappa)$, tick deadline $\tau$, epoch duration $T_{\rm ep}$, reuse count $T_{\rm reuse} = f \cdot T_{\rm ep}$, candidate specs `(H_bits, raw_cost_tick, exec_cost_under_tau, H_v_err)` (with `H_bits` billed via `int4_packed_bits` + header/index bits inside `FlatBitPool`, and `H_v_err` gated by Layer 2A `solve_ripr` `C05` to block Noisy-TV mirages).

1. **Effective Bit-Equivalent Bill** (converting per-tick FLOPs/latency into memory-equivalent bits at exchange rate $\kappa/c$):
   $$
    B_{\rm eff}(C; T_{\rm reuse}) := H(C) + \frac{T_{\rm reuse}\,\kappa}{c} \cdot \mathrm{Cost}_{\rm tick}(C; \tau).
   $$
2. **Single Organ Effective Bit Price $\lambda_{\rm eff}(C)$** (unifying space rent and compute work per bit per predictive-loss unit):
   $$
    \boxed{\lambda_{\rm eff}(C) := \frac{c}{w\,T_{\rm reuse}} + \frac{\kappa}{w} \cdot \frac{\mathrm{Cost}_{\rm tick}(C; \tau)}{H(C)},}
    \qquad
    \frac{J_{\rm comp}^{\rm static}(C; \tau)}{w\,T_{\rm reuse}} = \lambda_{\rm eff}(C)\,H(C) + H_{\mathcal{V}_\tau}(Y \mid C, U).
   $$
3. **Marginal Edit Effective Bit Prices** for compiling $C_{\rm sym} \to C_{\rm org}$ ($\Delta H > 0$, $\Delta\mathrm{Cost}_{\rm saved} = \mathrm{Cost}_{\rm sym} - \mathrm{Cost}_{\rm org}$):
   $$
    \boxed{
    \lambda_{\rm eff}^{\rm grow} := \frac{(c + a)\,\Delta H + (a + b)\,d_{\rm rev} - T_{\rm reuse}\,\kappa\,\Delta\mathrm{Cost}_{\rm saved}}{w\,T_{\rm reuse}\,\Delta H},
    \qquad
    \lambda_{\rm eff}^{\rm evict} := \frac{(c - b)\,\Delta H - (a + b)\,d_{\rm rev} - T_{\rm reuse}\,\kappa\,\Delta\mathrm{Cost}_{\rm saved}}{w\,T_{\rm reuse}\,\Delta H}.}
   $$
   - **Exact Consolidation Decision Rule** (proven algebraically identical to $J_{\rm comp}$ minimization):
     - Block if $H_{\rm org} > B_{\rm core}$ (`CAPACITY_BLOCKED`, enforcing `FlatBitPool` hard cap `C03`).
     - From incumbent $C_{\rm sym}$: compile iff $\frac{\Delta H_{\rm err}(\tau)}{\Delta H} > \lambda_{\rm eff}^{\rm grow}$ (tagged `MANDATORY_DEADLINE_COMPILE` whenever $\mathrm{Cost}_{\rm sym}^{\rm raw} > \tau \ge \mathrm{Cost}_{\rm org}^{\rm raw}$, else `COMPILE_ORGAN`). In soft compute ($\Delta H_{\rm err}=0$), compiling wins iff $\lambda_{\rm eff}^{\rm grow} < 0$ (saved FLOPs literally pay the organ's `FlatBitPool` rent!).
     - From incumbent $C_{\rm org}$: evict iff $\frac{\Delta H_{\rm err}(\tau)}{\Delta H} < \lambda_{\rm eff}^{\rm evict}$ (`EVICT_TO_COMPACT`), else `HOLD_HYSTERESIS`.
   - **Exact `C24` Reduction:** Setting $\kappa = 0, T_{\rm reuse} = 1, d_{\rm rev} = 0$ recovers $\lambda_{\rm eff}^{\rm grow} = \frac{c+a}{w}$ and $\lambda_{\rm eff}^{\rm evict} = \frac{c-b}{w}$ identically (`CAUSAL_RATE_DISTORTION` Theorem 2).

### 3.2 Layer 2B Adaptive Realization — Online Compute-Shadow-Price & `OrganBank` Tier-0/1/2 Routing
- **Measured Per-Tick Cost Meter:** Measure exact static FLOPs / MACs (integer op count) and wall-clock tick latency $\hat{\ell}_t(C)$ via EMA across port calls; track empirical query reuse rate $\hat{f}_t$ per edit epoch.
- **Primal–Dual Compute Shadow Price $\kappa_t$:** Mirror `PrimalDualAccuracyPressure` (`L2B.primal_dual_pressure`) on deadline utilization $u_t = \hat{\ell}_t / \tau$:
  $$\kappa_{t+1} = \mathrm{clip}\!\big(\kappa_t + \eta_\kappa \cdot \mathrm{deadband}(u_t - u_{\rm target},\,\delta_\kappa),\; \kappa_{\min},\; \kappa_{\max}\big),$$
  automatically raising $\kappa_t$ as tick latency approaches deadline $\tau$ and driving $\lambda_{\rm eff}^{\rm grow}$ negative on hot slow laws.
- **`OrganBank` Tier-0/1/2 Consolidation Protocol:** Couples directly to `OrganCapsule` (`L3.organ_capsule`), `OrganBank` (`L3.organ_bank`), and `DampingSpectrumPool` (`L2B.damping_spectrum_pool`):
  - **Tier 0 (`8b` Reflex Organ):** Lowest $(H, \mathrm{Cost}_{\rm tick})$, zero-gate fast path (analogous to cached $C_{\rm org}$ wires for high-frequency reflexes).
  - **Tier 1 (`RLS -> int4` Analytical Organ):** Moderate $(H, \mathrm{Cost}_{\rm tick})$ (analogous to 4b $C_{\rm mid}$ on $\mathbb F_2^3$), promoted when mid-reuse or intermediate $\tau$ triggers $\frac{\Delta H_{\rm err}}{\Delta H} > \lambda_{\rm eff}^{\rm grow}$.
  - **Tier 2 (`Local-BP -> int4` Frozen Neural Organ):** Thick `int4` weight cache, single-pass fast inference; compiled when either (a) high reuse drives $\lambda_{\rm eff}^{\rm grow} < 0$ or (b) slow multi-step symbolic rollout / MPC planning violates $\tau$, then protected against thrashing by `DampingSpectrumPool` ($b_{\rm slow} \gg b_{\rm fast}$) across $[\lambda_{\rm eff}^{\rm evict}, \lambda_{\rm eff}^{\rm grow}]$.

---

## 4. Honest Scope Boundaries: Proved vs. Open

| Status | Domain / Claim | Exact Boundary |
| :--- | :--- | :--- |
| **Proved (Exact)** | Finite $\mathcal{V}_\tau$-information decomposition, $\tau$-monotonicity, oracle $G$-cancellation, & DPI failure (`T-A1`, `T-A2`, `CE-DPI`) | Exact for any finite discrete port law and nested predictor family $\mathcal{V}_0 \subseteq \dots \subseteq \mathcal{V}_\infty$ containing $P_{Y\mid U}$. |
| **Proved (Exact)** | Exact `0` vs `1` bit finite-world separation on $\Phi_m^{k_m^*}$ & unconditional rate-distortion staircase $R_{\rm comp}^{\rm bit}(0,\tau)=(7,4,3)$ (`T-A2`, `T-A3`) | Exact for deterministic fan-in-2 Boolean circuits (all $16$ gates, arbitrary fan-out), bounded-depth circuits, and adaptive decision trees; lower bounds are **worst-case / exact-zero-error** or exact uniform-input averages. |
| **Proved (Exact)** | Unified `LedgerJ` consolidation thresholds $(f_{\rm compile}^*, f_{\rm evict}^*)$, damped hysteresis width, eviction-lock boundary, & hard-deadline mandatory caching (`T-B`) | Exact for known/declared reuse count $T_{\rm reuse}$ over an edit epoch and declared reversible exchange widths $(d_{\rm fwd}, d_{\rm rev})$ under §0 billing. |
| **Open / Future Work** | **Average-case SGD / gradient-based training complexity** vs. worst-case circuit depth | Proving how many gradient steps / samples SGD needs to *discover* a $\tau$-gate organ (learning complexity vs. inference circuit complexity) is **not** settled by worst-case circuit cone bounds; cryptographically hard/noisy parities (`SQ` / `LPN`) create an additional train-time barrier beyond inference-time $\tau^*$. |
| **Open / Future Work** | **Non-stationary / adversarial unknown reuse frequency $f_t$** & multi-organ shared subcircuit packing | Theorem B assumes a known epoch reuse count $T_{\rm reuse}$; unknown future arrival streams require coupling `J_comp` with `C14` §7 online rent-or-buy / unfinished-stream settling intervals (`[u+v-(max S_k - min S_k)]_+`) and `CoFundEscrow` (`C13`) when multiple organs share compiled subcircuits. |
| **Open / Future Work** | **Continuous/randomized neural activations & hardware memory-hierarchy IO** | Extending discrete fan-in-2 gate cones to quantized matrix-multiply latency + SRAM/DRAM bandwidth (`META_THEORY` §4 `cost_L3`) requires empirical calibration (Layer 2B) rather than pure combinational bounds. |

---

## 5. Cold Verification Summary (`checks/compute_bounded_ledger.py`)

Running `python -I -B research/jepa/checks/compute_bounded_ledger.py` executes **`885` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, `EXIT=0`, `0` discrepancies):
- **`TA1_id_cancel` (`61` checks):** Exact $\mathcal{V}_\tau$ decomposition $I_{\mathcal{V}_\tau} = I - \Delta_{\rm comp}$, $\tau$-monotonicity, and oracle $G$-cancellation across $3$ asymmetric rational worlds, $3$ representations, and $\tau \in \{0,1,2\}$, plus exhaustive verification of the 5-bit reversible Toffoli-XOR involution curve ($0 = 0 < 1-h_2(\frac14) < 1-\frac34 h_2(\frac13) < 1$, checking all $2^{16}$ 4-coordinate partitions at $\tau=3$).
- **`TA2_lfsr_dpi` (`745` checks):** Exact bijection, inverse, period-$15$, round $k_4^*=9$ full-parity, and `solve_ripr` empowerment checks on $\Phi_4^9$; **100% exhaustive brute-force verification** of all `6` ($\tau=0$), `70` ($\tau\le 1$), and `526` ($\tau\le 2$) fan-in-2 truth tables (`602` circuits across all $16$ binary gates) plus all `130` adaptive decision-tree leaves (depth $\le 3$) and $r=2$ multi-wire circuits; exact maximal-period scaling on $m \in \{6, 7, 8\}$ ($k^* = \{53, 115, 168\}$); sharp DPI failure counterexample (`0 -> 1` bit).
- **`TA3_rd_stair` (`16` checks):** Exact $\mathbb F_2^3$ all-parity staircase $R_{\rm comp}^{\rm bit}(0, \tau) = (7, 4, 3)$ (including exhaustive $6$-balanced-function count over all $16$ binary gates on 3-bit bijections and exact $5$-pair 2-var gate count for $\Omega(2^{m/2})$ scaling), exact `H_{V_tau}` profiles, and exact average gate costs $(\frac57, \frac37, 0)$.
- **`TB_consol_hyst` (`46` checks):** Exact `Fraction` identity between direct and canonical `J_comp`, full nested `(compact -> compile at f>4 -> hysteresis hold on [3/2,4] -> evict at f<3/2)` cycle, disjoint replacement cycle (`17/4` vs `7/4`) + eviction lock, 3-tier $\mathbb F_2^3$ cascade (`3b -> 4b -> 7b`), hard-deadline mandatory caching (`w=10 > w_crit=8`), and compute-blind catastrophe counterexamples (`24 vs 20` at $f=2$, `104 vs 20` at $f=10$, `49 vs 25` soft work blowup).
- **`OP_blueprint` (`17` checks):** Exact `Fraction` reference verification of `ComputeAwarePriceLedger` (`effective_bit_bill`, `lambda_eff_organ`, `lambda_eff_edit_grow/evict`, `decide_consolidation`, `CAPACITY_BLOCKED`, `MANDATORY_DEADLINE_COMPILE`, disjoint sweep, and exact `C24` reduction).
