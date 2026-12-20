# Unsupervised Dynamic Object-Slot Emergence and Entity-Shared Physics Laws Under Axioms I–III

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) with **zero** built-in object ontologies or hand-coded segmentation priors.
> **Cold Verification.** [`checks/object_slot_emergence.py`](../checks/object_slot_emergence.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `2,071` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon (`C01`–`C29`)](../../Meta/THEORY_CANON.md) · [Meta Theory](../../Meta/META_THEORY.md) · [Certified Empowerment (`C05`)](CERTIFIED_EMPOWERMENT.md) · [Orbit Memory (`C10`/`T24`)](../checks/t24/THEORY.md) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Flow Decomposition (`C22`)](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) · [Causal Rate-Distortion (`C24`)](CAUSAL_RATE_DISTORTION.md) · [Higher-Order & Binding (`C28`)](SPARSE_HIGHER_ORDER_AND_BINDING.md)

---

## Position in the Theory Tower (`C31` · 2nd-Order Blind Spot #3)

| Foundational Gap | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Static spatial channels $\to$ dynamic moving object slots** | [`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) (`C22`), [`CAUSAL_RATE_DISTORTION.md`](CAUSAL_RATE_DISTORTION.md) (`C24`), [`SHARED_MEMORY.md`](SHARED_MEMORY.md) (`C14`) | Replace fixed spatial channel factoring on $P$ pixels with **permutation-equivariant shared-law entity dynamics** ($\Psi_{\rm obj}, \Psi_{\rm col}$) over $M \ll P$ moving slots + dynamic spatial pointers $\lceil\log_2 P\rceil$. | Above an exact critical grid size $P^*(M, H_{\rm law}, H_{\rm router})$ (and damped `LedgerJ` reuse hysteresis), `1` shared physics organ + $M$ dynamic slots strictly beats **both** pixel-fixed channel organs ($62.17\times$ at $P=256, M=3$) **and** weight-tied convolutional pixel maps ($P \ge 52$), and generalizes **zero-shot** to $M' > M$ objects in $O((M'-M)\log_2 P)$ pointer bits with `0` physics rewrites. |
| **Visual appearance clustering vs causal slot identifiability** | [`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md) (`C05`), [`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) (`C22`), [`SPARSE_HIGHER_ORDER_AND_BINDING.md`](SPARSE_HIGHER_ORDER_AND_BINDING.md) (`C28`) | Define object slots strictly by Layer 2A `solve_ripr` ($B_\lambda > 0$) + non-contact `ThreeConditionCutAuditor` ($I_{\rm cut} = 0$ inter-slot, $>0$ intra-slot) rather than pixel color/shape similarity. | Passive Noisy-TV pixels drop out ($B_\lambda = 0$); visually distinct **rigidly glued twins** (`I_cut = 2` bits, `0` relative DoF) are **Pareto-strictly merged into `1` composite slot** across every $\lambda > 0$ (`8` vs `14`/`12` bits). |
| **Memoryless pixel-to-slot assignment across occlusion** | [`T24`](../checks/t24/THEORY.md) (`C10` Recurrent vs State-Quotient Orbit Memory) | Allow visually identical objects to cross paths or pass behind an opaque occluder $\mathcal O$ under permutation group $G \subseteq S_M$. | Every memoryless pixel-to-slot assigner (state quotient) suffers exact **`50%` (`1/2`) swap error** (`1 - 1/M` for $S_M$) and `1.0` bit excess log-loss (`B_lambda = 0`), whereas retaining **`1` bit** ($\lceil\log_2|G|\rceil$ bits) of `C10`/`T24` recurrent orbit/velocity memory yields **`100%` exact slot identity**. |

---

## 0. Finite-Grid Dynamic Multi-Entity World (Axioms I–III)

Consider a finite spatial pixel grid $\mathcal V = \{0, 1, \dots, P - 1\}$ ($P \ge 2$, e.g. 1D torus $\mathbb Z_P$ or 2D finite torus $\mathbb Z_{L_x} \times \mathbb Z_{L_y}$ of $P = L_x L_y$ sites and neighbor degree $\Delta$) containing $M$ dynamic entities ($1 \le M \ll P$) within clean bath horizon $t \le N_b$ (Axioms I–II):
- **Entity state:** Each entity $i \in \{1, \dots, M\}$ holds a spatial location $x_i(t) \in \mathcal V$ (or rigid footprint $R_i(t) \subseteq \mathcal V$) and internal physical attributes $a_i(t) \in \mathcal A$ (e.g. velocity $v_i$, hidden mass/charge $m_i$, orientation; width $H_{\rm attr} = \lceil \log_2 |\mathcal A| \rceil$ bits).
- **Port cut (Axiom I):** At each tick, the pixel sensor outputs $Y_t \in \Sigma_{\rm pix}^P$ (showing occupied pixel appearances, background $\bot$, or opaque occluder mask $\#$ on $\mathcal O \subseteq \mathcal V$), and the agent issues legal intervention $U_t$.
- **Permutation-equivariant shared local physics ($\Psi_{\rm obj}, \Psi_{\rm col}$):**
  - Isolated entity transition (when pairwise contact predicate $C(x_i, x_j) = 0$ for all $j \ne i$):
    $$
     (x_i(t+1), a_i(t+1)) = \Psi_{\rm obj}\big(x_i(t), a_i(t), u_i(t)\big).
    $$
  - Sparse pairwise contact transition (active **only** when $C(x_i, x_j) = 1$, e.g. adjacent/coincident cells, with at most $E_{\rm col}^{\rm max}(M) \le \min\{\binom{M}{2}, \lfloor \Delta M / 2 \rfloor\}$ simultaneous contacts):
    $$
     (x_i', a_i', x_j', a_j') = \Psi_{\rm col}\big(x_i, a_i, x_j, a_j, u_i, u_j\big).
    $$
  - **Symmetry contract:** Global transition $\Psi$ is **$S_M$-permutation-equivariant** ($\Psi(\sigma\cdot\mathbf e, \sigma\cdot\mathbf u) = \sigma\cdot\Psi(\mathbf e, \mathbf u)$ for every $\sigma \in S_M$) and **grid-translation-equivariant** on $\mathcal V$.
  - *Literal Axiom I Reversibility Witness (Suite A0):* On $\mathbb Z_6$ with $M = 2$ entities ($\mathcal S = \mathbb Z_6^2 \times \{-1, +1\}^2$, `144` states), two-half-step streaming $x_i' = (x_i + v_i) \bmod 6$ followed by opposite-velocity elastic exchange on collision is a **literal bijection** (exact permutation $\Upsilon_u$ on all `144` states) obeying exact $S_2$ and $\mathbb Z_6$ equivariance.

---

## 1. Theorem A — Dynamic Object-Slot Factorization & Exact `FlatBitPool` / `LedgerJ` Phase Transition

### 1.1 Exact `FlatBitPool` Bit-Cost Accounting (`C01`, `C03`, `C22`)

Compare two lossless zero-error representations of $\mathcal W(P, M, \Psi_{\rm obj}, \Psi_{\rm col})$ billed inside Layer 1 `FlatBitPool` (integer register widths, zero bit smuggling):

1. **Pixel-Fixed Channel Organs (`C22` Static Spatial Factorization):**
   Assign one local organ $O_p$ to each fixed pixel site $p \in \mathcal V$. Because any entity can traverse any site, un-tied pixel organs duplicate the shared transition law $H_{\rm law}$ across all $P$ sites and maintain persistent inter-pixel spatial cut channels $B_{\rm cut}^{\rm pixel}(P) = \sum_{(p,q)\in E_{\rm grid}} I(Y_{q,t+1}; (U_p, Y_{p,t}) \mid U_q, h) =: P \cdot b_{\rm pix}$ (`C22`):
   $$
    \boxed{H_{\rm pixel}(P) = P \cdot H_{\rm law} + B_{\rm cut}^{\rm pixel}(P) = P \cdot (H_{\rm law} + b_{\rm pix}).}
   $$
   *(Stronger Weight-Tied Convolutional Pixel Baseline:* Even if weights $H_{\rm law}$ are tied once across all $P$ pixels, a dense pixel-grid representation still pays per-pixel state and spatial cut bandwidth across all $P$ pixels—including $P - M$ empty background sites: $H_{\rm pixel}^{\rm tied}(P) = H_{\rm law} + P \cdot b_{\rm pix}^{\rm tied}$ with $b_{\rm pix}^{\rm tied} \ge 1$.)*

2. **Shared-Law Dynamic Object Slots (`1` Shared Physics Organ + $M$ Dynamic Slots):**
   Store $\Psi_{\rm obj}, \Psi_{\rm col}$ **once** ($H_{\rm law}$ bits), add a dynamic pixel-to-slot address router/binder ($H_{\rm router}$ bits, connecting to `C28` carrier binding), allocate $M$ addressable slot registers each holding a dynamic spatial pointer ($\lceil \log_2 P \rceil$ bits) and internal attributes ($H_{\rm attr}$ bits), and reserve sparse contact-event cut bandwidth $B_{\rm contact}(M)$ (`0` bits outside contact $C(x_i, x_j) = 0$; worst-case synchronous write-tick bandwidth $B_{\rm contact}^{\rm worst}(M) = E_{\rm col}^{\rm max}(M) b_{\rm col} = O(M)$ on degree-$\Delta$ grids, or amortized $\binom{M}{2} p_{\rm col} b_{\rm col}$):
   $$
    \boxed{H_{\rm slot}(M, P) = H_{\rm law} + H_{\rm router} + M\big(\lceil \log_2 P \rceil + H_{\rm attr}\big) + B_{\rm contact}(M).}
   $$
   *(Unordered-set information lower bound on $M$ distinct locations is $\log_2 \binom{P}{M} = M\log_2 P - \log_2(M!) + O(M^2/P)$; Axiom II addressable slot registers bill the exact integer ceiling $M\lceil\log_2 P\rceil$.)*

### 1.2 Theorem A1 — Exact Slot Emergence Phase Transition ($P > P^*$) & Damped `LedgerJ` Hysteresis (`C14`, `C24`)

**[Exact Identity & Conditional Theorem]** *Premises:* Axioms I–III on $\mathcal W(P, M, \Psi_{\rm obj}, \Psi_{\rm col})$ at matched zero excess prediction loss ($I_{\rm loss}^{\rm slot} = I_{\rm loss}^{\rm pixel} = 0$, so task terms cancel identically by `C24` Theorem 1).

1. **Exact Static Bit-Pool Phase Transition ($P^*$):** Shared-law dynamic object slots strictly lower `FlatBitPool` bit rent $c H$ relative to pixel-fixed channel organs **if and only if**
   $$
    \Delta H_{\rm save}(M, P)
    := H_{\rm pixel}(P) - H_{\rm slot}(M, P)
    = (P - 1) H_{\rm law} + P\,b_{\rm pix} - H_{\rm router} - M\big(\lceil \log_2 P \rceil + H_{\rm attr}\big) - B_{\rm contact}(M) \;>\; 0.
   $$
   Define the **exact critical phase-transition grid size**:
   $$
    \boxed{
    P^*(M, H_{\rm law}, H_{\rm router})
    := \min\Big\{P \in \mathbb Z_{\ge M} : (P - 1)H_{\rm law} + P\,b_{\rm pix} > H_{\rm router} + M\big(\lceil \log_2 P \rceil + H_{\rm attr}\big) + B_{\rm contact}(M)\Big\}.}
   $$
   - Because $\lceil\log_2(P+1)\rceil - \lceil\log_2 P\rceil \le 1$, whenever $H_{\rm law} + b_{\rm pix} > M$ (always true for $M \ll P$), $\Delta H_{\rm save}(M, P)$ is **strictly increasing** for all $P \ge P^*$ with unbounded compression ratio $\frac{H_{\rm pixel}(P)}{H_{\rm slot}(M, P)} = \Theta\!\big(\frac{P(H_{\rm law}+b_{\rm pix})}{H_{\rm law} + H_{\rm router} + M\log_2 P + B_{\rm contact}(M)}\big) \to \infty$.
   - *Crowded Regime ($P < P^*$):* When $M \approx P$ or $H_{\rm router}$ is large, pixel-fixed organs strictly win because dynamic routing + pointers exceed law duplication savings.
   - *Weight-Tied Pixel Dominance:* Even against weight-tied convolutional pixels ($H_{\rm pixel}^{\rm tied} = H_{\rm law} + P\,b_{\rm pix}^{\rm tied}$), slots strictly win for every $P \ge P^*_{\rm tied}$ where $P\,b_{\rm pix}^{\rm tied} > H_{\rm router} + M(\lceil\log_2 P\rceil + H_{\rm attr}) + B_{\rm contact}(M)$ ($O(P)$ vs $O(M\log_2 P)$).

2. **Exact Damped `LedgerJ` 3-Zone Migration Hysteresis (`C14`, `C24`):** Under Axiom II–III reversible `LedgerJ` with per-tick bit rent $c > 0$, reuse horizon $T_{\rm reuse} \in \mathbb Z_{\ge 1}$, write price $a \ge 0$, eviction damping $b > 0$, and shared invariant law width $H_{\rm share} \in \{0, H_{\rm law}\}$, define the **non-shared structural widths** $\tilde H_{\rm pix} := H_{\rm pixel} - H_{\rm share} > 0$ and $\tilde H_{\rm slot} := H_{\rm slot} - H_{\rm share} > 0$:
   - **Short-Horizon Damping Lock ($T_{\rm reuse} \le b/c$):** Because $T_{\rm reuse} c - b \le 0$, **neither** Pixel $\to$ Slot emergence **nor** Slot $\to$ Pixel collapse is strictly profitable regardless of grid size $P$; damping protects against churning on transient scenes.
   - **Three-Zone Rational Hysteresis Diagram ($T_{\rm reuse} > b/c$):** Comparing stay cost $T_{\rm reuse} c H_D$ against migration cost $T_{\rm reuse} c H_C + a \tilde H_C + b \tilde H_D$ yields the exact symmetric rational bands:
     $$
      \boxed{
      \underbrace{\frac{\tilde H_{\rm slot}}{\tilde H_{\rm pix}} < \frac{T_{\rm reuse} c - b}{T_{\rm reuse} c + a}}_{\text{Zone 1: Emerge Slots (Pix}\to\text{Slot)}},
      \qquad
      \underbrace{\frac{T_{\rm reuse} c - b}{T_{\rm reuse} c + a} \;\le\; \frac{\tilde H_{\rm slot}}{\tilde H_{\rm pix}} \;\le\; \frac{T_{\rm reuse} c + a}{T_{\rm reuse} c - b}}_{\text{Zone 2: Damped Hysteresis (retain incumbent)}},
      \qquad
      \underbrace{\frac{\tilde H_{\rm slot}}{\tilde H_{\rm pix}} > \frac{T_{\rm reuse} c + a}{T_{\rm reuse} c - b}}_{\text{Zone 3: Collapse to Pixels (Slot}\to\text{Pix)}}.}
     $$
     Equivalently, Pixel $\to$ Slot emergence requires reuse horizon $T_{\rm reuse} > T^*_{\rm emerge} := \frac{a \tilde H_{\rm slot} + b \tilde H_{\rm pix}}{c(\tilde H_{\rm pix} - \tilde H_{\rm slot})}$.

   *Proof.* Since $H_{\rm pix} - H_{\rm slot} = \tilde H_{\rm pix} - \tilde H_{\rm slot}$, Pixel $\to$ Slot beats staying iff $T_{\rm reuse} c(\tilde H_{\rm pix} - \tilde H_{\rm slot}) > a\tilde H_{\rm slot} + b\tilde H_{\rm pix} \iff (T_{\rm reuse} c - b)\tilde H_{\rm pix} > (T_{\rm reuse} c + a)\tilde H_{\rm slot}$. Exchanging $\tilde H_{\rm pix} \leftrightarrow \tilde H_{\rm slot}$ gives the symmetric collapse inequality. For $T_{\rm reuse} c \le b$, $(T_{\rm reuse} c - b)\tilde H_{\rm pix} \le 0 < (T_{\rm reuse} c + a)\tilde H_{\rm slot}$ rules out both transitions. $\square$

### 1.3 Theorem A2 — Zero-Shot Entity-Count Generalization ($M \to M' > M$)

**[Exact Identity & Conditional Theorem]** *Premises:* Axioms I–III; shared-law slot organ $(\Psi_{\rm obj}, \Psi_{\rm col}, \alpha_{\rm route})$ learned on $M$ entities deployed to an unseen scene on grid $P$ with $M' > M$ identical-law entities obeying the same $S_{M'}$-equivariant local+pairwise physics.
1. **Exact Incremental Bit Allocation (`FlatBitPool`):** Because $H_{\rm law}$ and $H_{\rm router}$ are completely invariant to entity count (`0` rewrite bits, `0` new physics probes!), scaling $M \to M'$ pays **only** the incremental pointer, attribute, and contact-slot bits:
   $$
    \boxed{
    \Delta H_{\rm slot}(M \to M')
    = (M' - M)\big(\lceil \log_2 P \rceil + H_{\rm attr}\big) + \big[B_{\rm contact}(M') - B_{\rm contact}(M)\big]
    = O\!\big((M' - M)\log_2 P\big),}
   $$
   achieving **exact `0` excess log-loss** (`100%` zero-shot accuracy) on isolated motion and pairwise collisions of the new entities (verified across `120/120` unseen $M' \in \{3, 4\}$ grid states in Suite A2!).
2. **Contrast with Pixel-Fixed Channel Organs (`C28` Theorem 2A):** Without shared-law slots, newly visited pixel neighborhoods or unseen multi-object pixel contexts require rewriting local channel laws at cost up to $O(P \cdot H_{\rm law})$ bits (and incur strictly positive zero-shot excess log-loss $\Delta L_{\rm neg} > 0$ off visited per-pixel support by `C28`).

| Regime (`2D 4-Neighbor Grid`, $H_{\rm attr}=4, b_{\rm pix}=2, b_{\rm col/obj}=8$) | $P^*$ (`Pixel-Fixed`) | $P^*_{\rm tied}$ (`Weight-Tied`) | $H_{\rm pixel}(256)$ | $H_{\rm pixel}^{\rm tied}(256)$ | $H_{\rm slot}(M, 256)$ | Exact Compression Ratio |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **Canonical** ($H_{\rm law}=32, H_{\rm router}=48, M=3$) | **`4`** | **`52`** (tie at `51`) | `8,704` | `544` | **`140`** | **`2176/35` (`62.17×`)** vs fixed · **`3.89×`** vs tied |
| **Zero-Shot Jump** ($M = 3 \to M' = 8$, $\Delta H_{\rm slot} = 100$b) | `8` | — | `8,704` | `544` | **`240`** | **`544/15` (`36.27×`)** · **`0`** physics rewrites |
| **High-Router Crowded** ($H_{\rm law}=8, H_{\rm router}=96, M=3/5/8$) | **`16` / `19` / `25`** | — | `2,560` | `520` | `164` / `204` / `264` | Pixel wins on $P < P^*$; slots win for all $P \ge P^*$ |
| **Damped Hysteresis** ($T_{\rm reuse}=8, c=1, a=2, b=3$) | — | — | — | — | — | Emerge $< \mathbf{\frac12}$, Lock $[\mathbf{\frac12}, \mathbf{2}]$, Collapse $> \mathbf{2}$ (locked $\forall T\le 3$) |

---

## 2. Theorem B — Causal Slot Identifiability & Two Sharp Failure Counterexamples

### 2.1 Theorem B1 — Exact Causal Slot Partition (`C05` + `C22`) & Uniqueness

On a finite pixel grid $\mathcal V = \{0, \dots, P-1\}$ evaluated on non-contact ticks ($C = 0$) with localized full-support interventions $P(u) > 0$, define a partition $\Pi = \{S_1, \dots, S_K, S_{\rm bg}\}$ of $\mathcal V$ to be an **Exact Causal Slot Partition** iff it obeys three Layer-2A contracts:
1. **Active Empowerment Filter (`C05` `solve_ripr`):** Every passive background or Noisy-TV pixel $p \in S_{\rm bg}$ satisfies $B_\lambda(U \to Y_p) = 0$ ($\sum_y \max_u P(Y_p = y \mid U = u) = 1$), whereas every active slot $S_a$ ($a = 1,\dots,K$) has strictly positive certified empowerment $B_\lambda(U_{S_a} \to Y_{S_a}) > 0$.
2. **Inter-Slot Cut Vanishing (`C22` `ThreeConditionCutAuditor`):** For every distinct pair of slots $a \ne b$ outside contact ($C(S_a, S_b) = 0$), the exact 3-term cut excess log-loss vanishes:
   $$
    \boxed{I_{\rm cut}(S_a, S_b \mid C = 0) := I(U_{S_a}; Y_{S_b} \mid U_{S_b}) + I(U_{S_b}; Y_{S_a} \mid U_{S_a}) + I(Y_{S_a}; Y_{S_b} \mid U_{S_a}, U_{S_b}) = 0 \implies B_{ab} = 0.}
   $$
3. **Intra-Slot Causal Indecomposability:** Every nontrivial bipartition $S_a = A \sqcup B$ ($A, B \ne \varnothing$) has strictly positive internal cut coupling $I_{\rm cut}(A, B) > 0$ (no lossless zero-bandwidth split exists).

**[Conditional Theorem — Uniqueness of the Causal Slot Partition].** *Premises:* Axioms I–III; full-support interventions $P(u) > 0$ outside contact ($C = 0$); pairwise-determined block independence (or lifted to hypergraph cut connectivity for `C28` higher-order $k \ge 3$ couplings). Define the non-contact active coupling graph $\mathcal G_{\rm cut} = (\mathcal V_{\rm act}, E_{\rm cut})$ with $(p, q) \in E_{\rm cut} \iff I_{\rm cut}(\{p\}, \{q\}) > 0$. Then the **Exact Causal Slot Partition $\Pi^*$ is UNIQUE** and equals the exact connected components of $\mathcal G_{\rm cut}$ (with passive pixels assigned to $S_{\rm bg}$).

*Proof.* Every connected component $S_a$ has zero cut edges to $S_b$ ($b \ne a$), so $I_{\rm cut}(S_a, S_b) = 0$ (Condition 2); every proper bipartition $A \sqcup B = S_a$ crosses at least one edge $(p, q) \in E_{\rm cut}$, so $I_{\rm cut}(A, B) \ge I_{\rm cut}(\{p\}, \{q\}) > 0$ (Condition 3). Uniqueness follows immediately: splitting any component violates Condition 2, and merging any two distinct components violates Condition 3. $\square$
- *Explicit `C28` Higher-Order Caveat (Verified in Suite B1):* On 3 pixels with pure 3-XOR coupling ($Y_0 = U_0, Y_1 = U_1, Y_2 = U_0 \oplus U_1 \oplus U_2$), pairwise cuts vanish identically ($I_{\rm cut}(\{0\},\{2\}) = I_{\rm cut}(\{1\},\{2\}) = 0$), whereas the bipartition cut $I_{\rm cut}(\{0,1\}, \{2\}) = \mathbf{1.0}$ **bit**! Hence pairwise $\mathcal G_{\rm cut}$ must be lifted to hypergraph bipartition cuts / `C28` group-testing probes whenever $k \ge 3$ pure-parity locks exist.

---

### 2.2 Sharp Counterexample B1 — Rigidly Glued Twin Objects (`LedgerJ` Pareto-Strictly Merges to `1` Slot)

**[Sharp Counterexample / Failure Boundary]** Construct an exact 5-pixel finite world on $\mathbb Z_{16}$ ($\lceil \log_2 16 \rceil = 4$ bits/pointer) with uniform independent binary actions $(U_{\rm free}, U_{\rm red}, U_{\rm blue}) \sim \mathrm{Unif}\{0,1\}^3$ and passive noise $E_{\rm tv} \sim \mathrm{Unif}\{0,1\}$:
- `bg0`: $Y_{\rm bg0} = E_{\rm tv}$ (1-bit Noisy-TV decoy); `bg1`: $Y_{\rm bg1} = 0$ (static background).
- `free`: $Y_{\rm free} = U_{\rm free}$ (1-pixel independent controllable object).
- `glued_red` & `glued_blue`: two **visually distinct** adjacent blocks (`Red` $\ne$ `Blue`, $X_{\rm blue} \equiv (X_{\rm red} + 1) \bmod 16$) **bolted together rigidly** with shared additive displacement $Y_{\rm red} = Y_{\rm blue} = U_{\rm red} + U_{\rm blue} \in \{0, 1, 2\}$.

Exact `Fraction` audit across all $16$ equiprobable joint states proves:
1. **Layer 2A `solve_ripr` (`C05`):** $S(\text{bg0}) = S(\text{bg1}) = \mathbf{1} \implies B_\lambda = \mathbf{0}$ (both passive pixels dropped), while $S(\text{free}) = 2$ and $S(\text{red}) = S(\text{blue}) = 3$ ($B_\lambda > 0$).
2. **Maximal Internal Coupling & Zero Independent DoF (`C22` + `C05`):**
   - Free vs glued pixels: exact $I_{\rm cut}(\text{free}, \text{red}) = I_{\rm cut}(\text{free}, \text{blue}) = \mathbf{0}$ bits.
   - Inside glued pair: $I(U_{\rm blue}; Y_{\rm red} \mid U_{\rm red}) = \mathbf{1}$ bit, $I(U_{\rm red}; Y_{\rm blue} \mid U_{\rm blue}) = \mathbf{1}$ bit $\implies$ exact `C22` cut loss $I_{\rm cut}(\text{red}, \text{blue}) = \mathbf{2.0}$ **bits**!
   - Relative displacement $Y_{\rm blue} - Y_{\rm red} \equiv 0 \implies S_{\rm rel} = \mathbf{1} \implies B_\lambda(U \to (Y_{\rm blue} - Y_{\rm red})) = \mathbf{0}$ **bits** (zero independent DoF!), while composite $H(Y_{\rm red}) = H(Y_{\rm red}, Y_{\rm blue}) = \mathbf{\frac32}$ bits and position coupling $I(X_{\rm red}; X_{\rm blue}) = \log_2 16 = \mathbf{4}$ bits ($H(X_{\rm blue} \mid X_{\rm red}) = 0$).
3. **Pareto-Strict `LedgerJ` Dominance of `1` Composite Slot Across EVERY $\lambda = c/w > 0$:**
   With pointer width $\lceil\log_2 16\rceil = 4$, $H_{\rm attr} = 2$, rigid bond shape $H_{\rm shape} = 2$, and lossless rigid cut $B_{AB} = 2$:
   - **`1` Composite Rigid Slot** $S_{\rm comp}$: $H_{\rm 1comp} = 4 + 2 + 2 = \mathbf{8}$ **bits**, `0` excess log-loss.
   - **Hallucinated `2` Lossless Slots** (appearance-split Red/Blue + rigid cut channel): $H_{\rm 2lossless} = 2(4 + 2) + 2 = \mathbf{14}$ **bits**, `0` loss (strictly wastes `6` bits!).
   - **Hallucinated `2` Lossy Decoupled Slots:** $H_{\rm 2lossy} = 2(4 + 2) = \mathbf{12}$ **bits** **AND** $I_{\rm cut} = \mathbf{2}$ **bits/tick excess loss**!
   Thus **for EVERY $\lambda = c/w > 0$**, `1` composite slot strictly beats **both** 2-slot hallucinations simultaneously on rate AND distortion:
   $$
    \boxed{\mathcal L_G(S_{\rm 1comp}; \lambda) = 8\lambda \;<\; \min\!\big(14\lambda,\; 12\lambda + 2\big) \qquad (\forall\, \lambda > 0).}
   $$

---

### 2.3 Sharp Counterexample B2 — Identical-Appearance Occlusion Swap & `C10`/`T24` `1`-Bit Orbit Memory

**[Sharp Counterexample / Failure Boundary]** Consider a 5-cell 1D track $\mathcal V = \{0, 1, 2, 3, 4\}$ with opaque central occluder $\mathcal O = \{2\}$ (`#`) and $M = 2$ **visually identical** objects (`O`) carrying a hidden physical responsiveness/mass bit (`Light` $= 1$, `Heavy` $= 0$). Over the $4$ equiprobable histories $(m_{\rm left}^{(0)}, c) \in \{0, 1\}^2$:
- $m_{\rm left}^{(0)} \in \{0, 1\}$ specifies whether `Light` starts at $x = 1$ ($m_{\rm left}^{(0)} = 1$) or $x = 3$ ($m_{\rm left}^{(0)} = 0$), known at $t = 0$.
- $c \in \{0, 1\}$ is the occlusion crossing parity ($c = 0$: objects bounce/return to $(1, 3)$ without swapping; $c = 1$: ballistic pass-through crossing swaps $1 \leftrightarrow 3$ behind `#`), observable from pre-occlusion velocity ($t = 0$) or the public `T24` action word $g \in S_2$.
- At $t = 0$ and $t = 2$, the raw pixel frame is **bit-for-bit identical** in ALL `4` worlds: $Y_0 = Y_2 = (\texttt{.}, \texttt{O}, \texttt{\#}, \texttt{O}, \texttt{.})$ (and blank $(\texttt{.}, \texttt{.}, \texttt{\#}, \texttt{.}, \texttt{.})$ at $t = 1$). Terminal query: push pixel $x = 3$ (moves iff `Light` is at $x = 3$, true answer $A^* = (1 - m_{\rm left}^{(0)}) \oplus c$).

1. **Exact Memoryless State-Quotient Impossibility (`T24`):** Because $Y_2$ is identical across $c = 0$ and $c = 1$, **every** deterministic or randomized memoryless pixel-to-slot assignment $\pi(Y_2, m_{\rm left}^{(0)})$ suffers:
   - **Exact `50%` (`1/2`) identity swap error** (verified over all $25$ rational grid policies $\pi \in \{0, \frac14, \frac12, \frac34, 1\}^2$);
   - **Exact `1.000` full bit** of conditional excess log-loss $H(A^* \mid Y_2, m_{\rm left}^{(0)}) = 1$;
   - **Exact `0` bits** of `C05` certified empowerment on targeting the `Light` object ($S = 1 \implies B_\lambda = 0$).
2. **Exact `1`-Bit `C10`/`T24` Recurrent Orbit/Velocity Memory Resolution:** Retaining **exact `1` bit** of recurrent orbit/velocity memory $z_t = c \in \{0, 1\}$ ($\log_2|S_2| = 1$ bit in `T24` Eq. (1)/(3)) transporting slot pointers via $x_{\rm Light}(2) = (4 - x_{\rm Light}(0))$ if $z = 1$ else $x_{\rm Light}(0)$ achieves:
   - **Exact `0%` (`0`) swap error (`100%` exact slot identity)**, **exact `0` bits** excess log-loss, and restores the full **`1.000` bit** of `C05` certified empowerment ($S = 2$).
3. **Exact $M$-Entity $S_M$ Generalization (Exhaustively Verified for $M \in \{2, 3, 4\}$):** Under a uniform unknown occlusion permutation $\sigma \sim \mathrm{Unif}(S_M)$ of $M$ identical objects, every memoryless pixel-to-slot assigner suffers exact expected mismatch fraction $\mathbf{1 - \frac{1}{M}}$ (`1/2, 2/3, 3/4`) and exact any-swap probability $\mathbf{1 - \frac{1}{M!}}$ (`1/2, 5/6, 23/24`), whereas a `T24` recurrent orbit register of width $\lceil \log_2(M!) \rceil$ bits (`1, 3, 5` bits) maintains **`100%` exact slot identity**!

---

## 3. `[Implementation Proposal]` Quantifiable & Trainable Operator Blueprint (`CausalObjectSlotAllocator`)

*Scope Note:* Layer 2B/3 implementation proposal translating Theorems A–B into `OCCAM-FLOW` without modifying any frozen Layer 1/2A module. Reference stdlib logic and all 4 falsification tests execute in [`checks/object_slot_emergence.py`](../checks/object_slot_emergence.py).

### `CausalObjectSlotAllocator` (`layer="L2B_Adaptive"` / `L3_Emergent`, `op_id="L2B.causal_object_slot_allocator"`, `mutable_online=True`)

- **Architecture (Four Strictly Layered Components):**
  1. **Layer 2A Causal Slot Firewall (`C05` + `C22`):** Runs `solve_ripr` per pixel to drop passive background / Noisy-TV channels ($B_\lambda = 0$), then runs `ThreeConditionCutAuditor` on non-contact active pixel pairs (lifting to `C28` bipartition cuts if pure $k\ge 3$ parity locks are detected) to form the unique connected-component Causal Slot Partition $\Pi^*$ — automatically merging rigidly glued twins into `1` composite slot.
  2. **Layer 1 `FlatBitPool` / `LedgerJ` Phase-Transition & Hysteresis Gate (`C01`, `C14`):** Bills exact integer widths $H_{\rm slot}(M, P) = H_{\rm law} + H_{\rm router} + M(\lceil\log_2 P\rceil + H_{\rm attr}) + B_{\rm contact}(M)$ vs $H_{\rm pixel}(P) = P(H_{\rm law} + b_{\rm pix})$. Triggers Pixel $\to$ Slot emergence strictly iff $\frac{\tilde H_{\rm slot}}{\tilde H_{\rm pix}} < \frac{T_{\rm reuse} c - b}{T_{\rm reuse} c + a}$ (and Slot $\to$ Pixel collapse strictly iff $> \frac{T_{\rm reuse} c + a}{T_{\rm reuse} c - b}$), remaining locked on transient scenes $T_{\rm reuse} \le b/c$.
  3. **Permutation-Equivariant Shared Entity Physics Organ ($\Psi_{\rm obj}, \Psi_{\rm col}$):** Single shared-weight local transition organ applied uniformly across all $M$ active slot registers + sparse pairwise contact head gated strictly by spatial contact predicate $C(x_i, x_j) = 1$. Scales zero-shot to unseen $M' > M$ by allocating only $(M' - M)(\lceil\log_2 P\rceil + H_{\rm attr}) + \Delta B_{\rm contact}$ pointer/contact bits in `FlatBitPool` (`0` physics weight rewrites).
  4. **`C10`/`T24` Recurrent Orbit/Velocity Tie-Breaker:** Retains per-slot recurrent velocity/orbit state $z_i(t)$ updated across occluded frames ($x_i^{\rm pred}(t + \Delta t) = x_i(t) + \Delta t \cdot v_i(t)$) and binds post-occlusion active components by minimum transported-frame residual rather than instantaneous pixel order.
- **Verified Falsification Checks (Suite C):**
  - *(F1 — Phase & Hysteresis):* Stays `pixel` below $P^*$ ($P = 3, M = 3$) and on short-horizon lock ($T_{\rm reuse} = 3 \le b/c$ at $P = 256$); emerges cleanly to `slot` at $P = 256, T_{\rm reuse} = 8$; stays `slot` inside hysteresis ($P = 3, M = 3$, ratio $96/70 \in [\frac12, 2]$); collapses to `pixel` when crowded ($P = 3, M = 8$, ratio $176/70 > 2$).
  - *(F2 — Zero-Shot Scaling):* Scaling $M = 3 \to M' = 8$ at $P = 256$ remains in `slot` mode with exact `100`-bit increment (`0` physics rewrites).
  - *(F3 — Rigid-Glue Merging):* On Counterexample B1, segments active pixels into exact `[(2,), (3, 4)]` (drops passive `bg0, bg1`, merges glued `red + blue` into `1` composite slot).
  - *(F4 — Occlusion Crossing):* Suffers exact `50%` (`2/4`) swap error with `use_t24_memory=False`, and exact `0%` (`0/4`, `100%` identity) with `use_t24_memory=True`.

---

## 4. `[Open / Unproved Boundary]` Honest Scope Separation

| Category | Exact Status & Boundary |
| :--- | :--- |
| **Proved Exact Finite-Grid Results** | Literal Axiom I–II bijectivity & $S_M/\mathbb Z_P$ equivariance of finite multi-entity grids (Suite A0); exact `FlatBitPool` phase transition $P^*$ vs both pixel-fixed and weight-tied pixel organs, exact 3-zone damped `LedgerJ` hysteresis, and zero-shot $O((M'-M)\log_2 P)$ scaling (Theorems A1–A2); unique `C05`+`C22` Causal Slot Partition (Theorem B1), Pareto-strict merging of rigidly glued twins (CE-B1), and exact `50%` (`1 - 1/M`) memoryless occlusion swap floor vs `100%` `C10`/`T24` `1`-bit ($\lceil\log_2|G|\rceil$-bit) recovery (CE-B2). |
| **Open Boundary 1 — Continuous Deformable Cloth, Fluids & Non-Rigid Continua** | Continuous PDE fields (liquids, smoke, granular media, deformable cloth, tearing/merging bodies) lack a fixed crisp finite entity count $M$ and sparse pairwise contact graph $C(x_i, x_j)$: every spatial volume element couples continuously to its neighbors, breaking $M \ll P$ sparsity and favoring continuum/mesh/spectral organs over discrete object slots. |
| **Open Boundary 2 — 3D Perspective Projection & Visual-Only Overlap** | Under 3D-to-2D camera projection, 2D pixel footprints scale with depth and visually occlude one another without physical 3D contact ($C_{\rm 3D} = 0$ despite 2D pixel overlap), requiring explicit 3D pose/depth coordinates beyond a 2D pixel pointer $\lceil\log_2 P\rceil$. |
| **Open Boundary 3 — Purely Higher-Order ($k \ge 3$) Zero-Pairwise Rigid Locks** | As proved in `C28` and verified in Suite B1 (`0.0` pairwise vs `1.0` bipartition on 3-XOR), pairwise `ThreeConditionCutAuditor` edges miss purely $k \ge 3$ parity couplings; full identifiability requires hypergraph bipartition cuts or active `C28` group-testing probes. |
| **Open Boundary 4 — Unsupervised Search for $\alpha_{\rm route}$ from High-Dimensional Raw Pixels** | Theorem A establishes the exact `LedgerJ` / MDL dominance of shared-law object slots once proposed; discovering the pixel-to-slot router $\alpha_{\rm route}$ from raw high-dimensional sensory streams under finite compute/sample budgets remains constrained by `C27` ($\mathcal V_\tau$-compute) and `C28` (active binding cost). |

---

## 5. Cold Verification Summary (`checks/object_slot_emergence.py`)

Running `python -I -B research/jepa/checks/object_slot_emergence.py` executes **`2,071` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, `EXIT=0`, `0` discrepancies):
- **Suite A0 (`290` checks):** Exhaustive check over all `144` configurations of $\mathbb Z_6^2 \times \{-1, +1\}^2$ (both free ballistic and elastic collision) confirming literal Axiom I bijectivity (`144/144` unique images), $S_2$ permutation equivariance, and $\mathbb Z_6$ translation equivariance.
- **Suite A1 (`1,520` checks):** Exact $P \in [M, 256]$ sweeps across $M \in \{1, 2, 3, 5, 8, 12\}$ verifying $P^*$ and strict monotonicity above $P^*$, canonical $P = 256$ compression (`8,704` vs `140` = `2176/35 ≈ 62.17×`), weight-tied pixel crossover (`P* = 52`, exact tie at `51`; `544` vs `140` at `256`), and high-router crowded-vs-sparse transitions ($P^* = 16, 19, 25$ for $M = 3, 5, 8$).
- **Suite A2 (`174` checks):** Exact 3-zone damped `LedgerJ` hysteresis across $T_{\rm reuse} \in \{1..3\}$ (short-horizon lock) and $\{4, 6, 8, 12\}$ (exact rational boundaries $\frac12, 2$ at $T=8$), exact zero-shot $M = 3 \to 8$ bit increment (`100` bits, `240` vs `8,704` = `544/15 ≈ 36.27×`), and literal zero-shot execution across `120/120` unseen $M' \in \{3, 4\}$ grid states (`0` errors).
- **Suite B1 (`27` checks):** Exact `Fraction` 16-state 5-pixel world verifying `C05` background rejection (`S = 1`), `C22` inter-slot zero cuts (`0.0`) vs glued pair (`2.0` bits), zero relative DoF (`S_rel = 1`), Pareto-strict `1` composite slot dominance (`8` vs `14` lossless & `12 + 2` lossy) across all $\lambda \in [\frac{1}{100}, 100]$, plus `C28` 3-XOR hypergraph check (`0.0` pairwise vs `1.0` bipartition).
- **Suite B2 (`46` checks):** Exact 5-cell occluded crossing world confirming bit-for-bit identical $Y_0 = Y_2$, exact `1/2` (`50%`) swap error across all $25$ rational memoryless policies, exact `1.0` bit excess log-loss & `B_lambda = 0` (`S = 1`) vs `0` error (`100%` identity) & `1.0` bit empowerment (`S = 2`) with `1`-bit `C10`/`T24` orbit memory, plus exhaustive $S_M$ ($M=2,3,4$) verification (`1/2, 2/3, 3/4` expected mismatch; `1/2, 5/6, 23/24` any-swap; `1, 3, 5` orbit bits).
- **Suite C (`14` checks):** All 4 falsification tests passing on `CausalObjectSlotAllocator`.
