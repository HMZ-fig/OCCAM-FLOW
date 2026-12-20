# Space–Time–Abstraction Quotient Cell Duality Under Axioms I–III (`C43`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) with **zero** 4th axiom and zero hand-coded neural ontologies.
> **Cold Verification.** [`checks/spacetime_quotient_cell_duality.py`](../checks/spacetime_quotient_cell_duality.py) (`python -I -B`, pure Python stdlib `fractions.Fraction` + exhaustive finite enumeration: `747` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon (`C01`–`C41`)](../../Meta/THEORY_CANON.md) · [Causal Quotient (`C09`)](JEPA_CAUSAL_QUOTIENT_THEORY.md) · [Orbit Memory (`C10`/`T24`)](../checks/t24/THEORY.md) · [Burst Dyadic Refinement (`C11`)](BURST.md) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Dynamic Object Slots (`C31`)](OBJECT_SLOT_EMERGENCE.md) · [Temporal Options (`C32`)](TEMPORAL_OPTIONS_EMERGENCE.md) · [Episodic–Semantic Consolidation (`C35`)](EPISODIC_SEMANTIC_CONSOLIDATION.md) · [Field Renormalization (`C39`)](FIELD_RENORMALIZATION_CONSTRAINTS.md)

---

## Position in the Theory Tower (`C43` · Phase 1 Grand Theory Closure Track P1-2)

| Foundational Unification | Cards Unified | Structural Insight Under Axioms I–III | Sharp Boundary / Payoff |
| :--- | :---: | :--- | :--- |
| **Universal Primitive `QuotientCell`** | `C10`/`T24`, `C31`, `C32`, `C35`, `C39` | All 5 seemingly distinct world-model organs (Dynamic Slots, Spatial RG Fields, Episodic–Semantic+`D_res`, Macro-Options, and Orbit Identity Memory) are **exact parameter realizations of ONE Axiom-III primitive** `QuotientCell(axis, scale_l, damping_b, residual_res)` priced by one unified `LedgerJ`. | Exact 5-in-1 algebraic recovery (`0` discrepancies across all canonical widths, ratios, cutoffs, and hysteresis constants). |
| **Exact Space–Time Duality $\mathcal{D}_{\rm ST}$** | `C31` $\leftrightarrow$ `C35` (`1A`) & `C39` $\leftrightarrow$ `C32` (`1B`) | Spatial pixel-to-slot factoring is the exact algebraic dual of temporal episodic-to-semantic consolidation (`D_res` $\leftrightarrow$ `B_contact`), and spatial dyadic RG coarsening ($P/2^{\ell_s}$) is the exact algebraic dual of temporal dyadic macro-option coarsening ($L_t = 2^{\ell_t}$). | Unconditional strict temporal scale-density monotonicity ($\rho_{\rm time}(\ell+1)/\rho_{\rm time}(\ell) \ge 6$ at $\ell=0$, $\ge 12$ at $\ell\ge 1$), identical cutoff $\ell^*(\lambda)$, and identical hysteresis ratio $\frac{c_{\rm ep}+a}{c_{\rm ep}-b}$. |
| **4-Phase Classification & Symmetry Breaking** | Axioms I–III + `C05`, `C14`, `C25` | Parametrized by `(coherence chi, sparsity rho, damping b/c)`, ONE `QuotientCell` partitions into 4 exact rational phases + damping lock—yet **Axiom I breaks Space–Time symmetry**: space permits bidirectional boundary flux whereas time forbids look-ahead conditioning. | Acausal temporal Haar averaging on a `0`-bit uncontrollable chain violates Axiom-I DPI and fabricates exact fake empowerment (`3/4, 11/16, 163/256`; up to `1.0000` full bit); unified 2D `QuotientCell` dominates all 4 monolithic classes (`272` vs `320..32,968`). |

Every claim below is strictly tagged as `[Exact Identity]`, `[Conditional Theorem]`, `[Sharp Counterexample / Failure Boundary]`, `[Implementation Proposal]`, or `[Open / External Boundary]`.

---

## 0. Universal Primitive `QuotientCell` on a Space–Time Causal Lattice $\mathcal{X} \times \mathcal{T}$

Consider a finite space–time causal lattice within clean bath horizon $T \le N_b$ (Axioms I–II):
$$
\Lambda \;=\; \mathcal{X} \times \mathcal{T},
\qquad
\mathcal{X} = \{0, 1, \dots, P - 1\} \ (P = 2^{L_s}),
\qquad
\mathcal{T} = \{0, 1, \dots, T - 1\} \ (k = 2^{L_t} \text{ or } N \text{ episodes}).
$$
Each tick $t \in \mathcal{T}$ crosses the Axiom I causal port $P_t^+ = (Z_t^+, U_t, D_t^+)$, $P_t^- = (Z_t, 0, 0)$ with reversible boundary dynamics $S_t = \Upsilon_{U_{t-1}}(S_{t-1})$.

### Definition 0.1 `[Exact Identity]` — The Single Primitive `QuotientCell` and Unified Axiom-III Ledger

An Axiom-III **Quotient Cell** along an index axis $\text{axis} \in \{\mathcal{X}, \mathcal{T}\}$ of extent $N_{\rm ax} \in \{P, k, N\}$ is the finite local program specification
$$
C \;=\; \mathrm{QuotientCell}\big(\text{axis},\; \ell,\; b,\; R_{\rm res}\big)
\quad\text{with register fields}\quad
\big(H_{\rm law},\; H_{\rm router},\; K_\ell,\; b_{\rm mode},\; b_{\rm res},\; B_{\rm cut},\; H_{\rm orb}\big),
$$
where $\ell \in \{0, 1, \dots, L_{\rm ax}\}$ is the `C11` nested dyadic coarsening scale ($K_\ell = N_{\rm ax}/2^\ell$ macro-blocks of size $2^\ell$, with $\ell = L_{\rm ax}$ denoting global sharing across the entire axis), $b \ge 0$ is Axiom-II eviction damping, $R_{\rm res} \in \mathbb{Z}_{\ge 0}$ is the cardinality of the sparse addressable residual table (object slots $M$, `D_res` exceptions $E$), and $H_{\rm orb} = \lceil\log_2|G_{\rm orb}|\rceil$ is the optional `C10`/`T24` recurrent orbit/frame tag.

1. **Exact `FlatBitPool` Register Width (`[Exact Identity]`):**
   $$
   \boxed{H_{\rm pool}(C) \;:=\; H_{\rm law} + H_{\rm router} + K_\ell\,b_{\rm mode} + R_{\rm res}\,b_{\rm res} + B_{\rm cut} + H_{\rm orb} \;\in\; \mathbb{Z}_{\ge 0}.}
   $$
2. **Unified Axiom-III Accountable Migration Ledger (`[Exact Identity]`):** For incumbent $D$ and candidate $C$ sharing $H_{\rm share}(C, D) \in [0, \min(H_{\rm pool}(C), H_{\rm pool}(D))]$ in-place bits over reuse horizon $T_{\rm use}$ with epoch bit rent $c_{\rm ep} > 0$ (`C31`: $c_{\rm ep} = T_{\rm reuse} c_{\rm tick}$; `C35`: $c_{\rm ep} = c$), write damping $a \ge 0$, eviction damping $b \ge 0$, distortion weight $w > 0$, compute price $\kappa \ge 0$, and sunk acquisition fee $C_{\rm learn}(C \mid D)$ (`0` when $C = D$):
   $$
   \boxed{
   \mathcal{J}_{\rm cell}(C; D) \;:=\;
   c_{\rm ep}\,H_{\rm pool}(C)
   + a\,H_{\rm in}(C \mid D)
   + b\,H_{\rm out}(D \mid C)
   + C_{\rm learn}(C \mid D)
   + T_{\rm use}\Big[w\,\delta_{\rm closure}(C) + \kappa\,\mathrm{Cost}_{\rm op}(C)\Big],}
   $$
   where $H_{\rm in}(C \mid D) := H_{\rm pool}(C) - H_{\rm share}(C, D)$ and $H_{\rm out}(D \mid C) := H_{\rm pool}(D) - H_{\rm share}(C, D)$ obey **literal Axiom-II bit-pool conservation**:
   $$
   H_{\rm in}(C \mid D) - H_{\rm out}(D \mid C) \;=\; H_{\rm pool}(C) - H_{\rm pool}(D).
   $$

### Proposition 0.2 `[Exact Identity]` — Exact 5-in-1 Realization Theorem (Suite U, `95` Checks)

Every one of the five canonical world-model structures in `THEORY_CANON.md` is an exact parameter specialization of `QuotientCell` + $\mathcal{J}_{\rm cell}(C; D)$ with zero extra terms:

| # | World-Model Organ | Canon | `axis` | Scale $\ell$ | Residual $R_{\rm res}$ / Orbit $H_{\rm orb}$ | Exact Recovered Width / Cost (Suite U Verified) |
| :-: | :--- | :---: | :---: | :---: | :--- | :--- |
| **1** | **Dynamic Object Slots** | `C31` | $\mathcal{X}$ | $\ell_s = L_s$ (global law) | $R_{\rm res} = M$, $b_{\rm res} = \lceil\log_2 P\rceil + H_{\rm attr}$, $B_{\rm cut} = B_{\rm contact}(M)$ | $H_{\rm slot}(3, 256) = \mathbf{140}$b vs $H_{\rm pixel} = \mathbf{8,704}$b (`2176/35 ≈ 62.17×`); beats tied (`544`b) $\forall P \ge 52$ (tie at `51`: `134`b) |
| **2** | **Spatial Dyadic RG Field** | `C39` | $\mathcal{X}$ | $\ell_s = \ell_s^*(\lambda_s)$ | $R_{\rm res} = 0$ (Pure RG) or $M_{\rm fg}$ + $B_{\rm fg\text{-}bg}$ (Hybrid) | Coarse RG `52`b (+`6`b blur); Hybrid `176`b (`0` loss) strictly beats Coarse RG iff $\lambda_s < \mathbf{\frac{3}{62}}$ |
| **3** | **Episodic–Semantic + `D_res`** | `C35` | $\mathcal{T}$ | $\ell_t = L_t$ (global law) | $R_{\rm res} = E$ (`D_res`), $b_{\rm res} = b_{\rm key} + b_{\rm val} = b_{\rm slot}$ | CE-1 ($T=128$): **`24`** vs `256` (raw) & `416` (pure sem); CE-2: **`60`** vs `640` (`32/3 ≈ 10.67×`); Axiom-II $16 - 248 = 24 - 256$ |
| **4** | **Temporal Macro-Options** | `C32` | $\mathcal{T}$ | $\ell_t = \ell_t^*(\lambda_t)$ ($L_t = 2^{\ell_t}$) | $R_{\rm res} = 0$ (pure) or primitive suffix / `beta_interrupt` | $k=12$: $L^* = 3$ gives **`107/75`** vs `1024/25` (`3072/107 ≈ 28.71×`) & `271/50` (`813/214 ≈ 3.80×`); $f_{\rm opt}^* = \frac{57}{12040}, f_{\rm evict}^* = \frac{9}{12040}$ |
| **5** | **Orbit Identity Memory** | `C10`/`T24` | $\mathcal{X}$ or $G$ | Coset $n - \dim H$ | $H_{\rm orb} = \lceil\log_2|PH|\rceil$ (or $\lceil\log_2(M!)\rceil$ under $S_M$ occlusion) | `M=2` occlusion: **`1`** orbit bit cuts error `1/2 -> 0` ($S_M$ exhaustive $M=2,3,4$); $f=1,r=n-3$ tie at $n=11$ (`10`), strict win $\forall n \ge 12$ (`12 vs 15` at $n=16$; `21 vs 127` at $n=128$) |


---

## 1. Theorem 1 — Exact Spatial–Temporal Algebraic Duality $\mathcal{D}_{\rm ST}$

We now construct the explicit algebraic duality map $\mathcal{D}_{\rm ST} = (\mathcal{D}_{\rm ST}^{(A)}, \mathcal{D}_{\rm ST}^{(B)})$ pairing global law-factoring across Space vs Time (`C31` $\leftrightarrow$ `C35`) and multi-scale dyadic coarsening across Space vs Time (`C39` $\leftrightarrow$ `C32`).

### 1.1 Theorem 1A `[Exact Identity + Conditional Theorem]` — `C31` Dynamic Slots $\longleftrightarrow$ `C35` Episodic-to-Semantic + `D_res`

**Added Premises:** Axioms I–III (`FlatBitPool` exact widths, `C14` damped `LedgerJ`, `C27` additive compute overhead $\Delta C_{\rm comp}$), matched zero excess prediction loss between raw and factored incumbents ($I_{\rm loss}^{\rm raw} = I_{\rm loss}^{\rm fact} = 0$), and fixed pointer/key address width $b_{\rm ptr} = \lceil\log_2 P\rceil = b_{\rm key}$.

Define the **explicit Space–Time Duality Dictionary $\mathcal{D}_{\rm ST}^{(A)}$** mapping every `C31` spatial slot parameter onto its exact `C35` temporal episodic–semantic dual:

| Quotient-Cell Role | `C31` Spatial Axis ($\mathcal{X}$) | `C35` Temporal Axis ($\mathcal{T}$) | Literal Dictionary $\mathcal{D}_{\rm ST}^{(A)}$ |
| :--- | :--- | :--- | :--- |
| **Unfactored Axis Extent** | $P$ pixel sites | $N$ episodic key-value records | $P \longleftrightarrow N$ |
| **Sparse Residual Count** | $M \ll P$ active object slots | $E \ll N$ residual exceptions (`D_res`) | $M \longleftrightarrow E$ |
| **Per-Site Unfactored Width** | $b_{\rm pix}^{\rm eff} = H_{\rm law} + b_{\rm pix}$ (un-tied) or $b_{\rm pix}^{\rm tied}$ (weight-tied) | $b_{\rm slot} = b_{\rm key} + b_{\rm val}$ | $b_{\rm pix}^{\rm eff} \longleftrightarrow b_{\rm slot}$ |
| **In-Place Shared Width** | $H_{\rm share}^{\rm space} \in \{0, H_{\rm law}\}$ | $H_{\rm share}^{\rm time} = E\,b_{\rm slot}$ (`D_res` kept in place) | $H_{\rm share}^{\rm space} \longleftrightarrow H_{\rm share}^{\rm time}$ |
| **Non-Shared Evicted Width** | $\tilde H_{\rm pix} = H_{\rm pixel}(P) - H_{\rm share}^{\rm space}$ ($P\,b_{\rm pix}^{\rm tied}$ if tied) | $\tilde H_{\rm ep} = (N - E)\,b_{\rm slot}$ | $\tilde H_{\rm pix} \longleftrightarrow \tilde H_{\rm ep}$ |
| **Non-Shared Written Width** | $\tilde H_{\rm slot} = (H_{\rm law} - H_{\rm share}^{\rm space}) + H_{\rm router} + M(b_{\rm ptr}+H_{\rm attr}) + B_{\rm contact}(M)$ | $\tilde H_{\rm sem} = H_{\rm sem}$ | $\tilde H_{\rm slot} \longleftrightarrow H_{\rm sem}$ |
| **Compute / Coupling Overhead** | $\Delta C_{\rm comp}^{\rm space} = T_{\rm reuse}\kappa[\mathrm{Cost}_{\rm slot} - \mathrm{Cost}_{\rm pix}]$ | $\Delta C_{\rm comp} = T_{\rm reuse}\kappa[\mathrm{Cost}_{\rm sem+res} - \mathrm{Cost}_{\rm ep}]$ | $\Delta C_{\rm comp}^{\rm space} \longleftrightarrow \Delta C_{\rm comp}$ |
| **Rare Exception Channel** | Sparse contact cut $B_{\rm contact}$ / rare entity ($b_{\rm col}, p_{\rm col}, w_{\rm col}$) | Exception slot in `D_res` ($b_{\rm slot}, p_k, w_k$) | $B_{\rm contact} \longleftrightarrow \texttt{D\_res}$ |
| **Epoch Bit Rent & Damping** | $(c_{\rm ep} = T_{\rm reuse} c_{\rm tick},\; a,\; b)$ | $(c_{\rm ep} = c,\; a,\; b)$ | $(T_{\rm reuse} c_{\rm tick}, a, b) \longleftrightarrow (c, a, b)$ |

Under $\mathcal{D}_{\rm ST}^{(A)}$, the following four laws hold with **literal algebraic equality** across Space (`C31`) and Time (`C35`):

1. **Exact Factoring & Unfactoring Threshold Identity `[Exact Identity]`:** Let $U_{\rm reg} := \tilde H_{\rm raw} / b_{\rm raw}$ ($U_{\rm reg} = P$ for weight-tied `C31`; $U_{\rm reg} = N - E$ for `C35`). Whenever $c_{\rm ep} > b$,
   - **Factor (`Pix -> Slot` $\longleftrightarrow$ `Ep -> Sem+D_res`)** strictly lowers $\mathcal{J}_{\rm cell}$ iff
     $$
     \boxed{U_{\rm reg} \;>\; \theta_{\rm grow} \;:=\; \frac{(c_{\rm ep} + a)\,\tilde H_{\rm fact} + \Delta C_{\rm comp}}{(c_{\rm ep} - b)\,b_{\rm raw}}.}
     $$
   - **Unfactor (`Slot -> Pix` $\longleftrightarrow$ `Sem+D_res -> Ep`)** strictly lowers $\mathcal{J}_{\rm cell}$ iff
     $$
     \boxed{U_{\rm reg} \;<\; \theta_{\rm evict} \;:=\; \frac{(c_{\rm ep} - b)\,\tilde H_{\rm fact} + \Delta C_{\rm comp}}{(c_{\rm ep} + a)\,b_{\rm raw}}.}
     $$
   - **Short-Epoch Damping Lock:** Whenever $c_{\rm ep} \le b$ ($\beta := b/c_{\rm ep} \ge 1$) and $\Delta C_{\rm comp} \ge 0$, **both** transitions are strictly unprofitable for every $U_{\rm reg} \ge 1$ (`C31` $T_{\rm reuse} \le b/c_{\rm tick}$ $\longleftrightarrow$ `C35` $c \le b$).
2. **Exact Hysteresis Band Ratios `[Exact Identity]`:** At $\Delta C_{\rm comp} = 0$ and $c_{\rm ep} > b$, writing static crossover $\theta_{\rm static} := \tilde H_{\rm fact}/b_{\rm raw}$, both axes share the **exact symmetric rational hysteresis band**
   $$
   \boxed{
   \frac{\tilde H_{\rm fact}}{\tilde H_{\rm raw}} \;\in\; \left[\frac{c_{\rm ep} - b}{c_{\rm ep} + a},\;\; \frac{c_{\rm ep} + a}{c_{\rm ep} - b}\right],
   \qquad
   \frac{\theta_{\rm grow}}{\theta_{\rm static}} \;=\; \frac{\theta_{\rm static}}{\theta_{\rm evict}} \;=\; \frac{c_{\rm ep} + a}{c_{\rm ep} - b},
   \qquad
   \frac{\theta_{\rm grow}}{\theta_{\rm evict}} \;=\; \left(\frac{c_{\rm ep} + a}{c_{\rm ep} - b}\right)^2.}
   $$
   *(Verified verbatim on `C35` CE-2: $c=3,a=1,b=1 \Rightarrow \frac{c+a}{c-b}=2$, $\theta_{\rm cons}=8, \theta_{\rm decons}=2, \frac{8}{2} = 2^2 = 4$; and on `C31` un-tied: $T_{\rm reuse}=8, c_{\rm tick}=1, a=2, b=3 \Rightarrow [\frac12, 2]$ locking $P=3, M=3$ at ratio $\frac{90}{70} \in [\frac12, 2]$.)*
3. **Exact Residual Exception Retention Duality (`D_res` $\longleftrightarrow$ `B_contact` / Rare Unshared Entities) `[Exact Identity]`:** Retaining an individual sparse exception entry (temporal `D_res` slot of width $b_{\rm slot}$ in `C35`, or spatial sparse contact channel $b_{\rm col}$ / unshared entity register in `C31`) with per-use query/contact probability $p_{\rm exc}$ and distortion stake $w_{\rm exc}$ obeys the **identical damped retention law** on both axes:
   $$
   \boxed{
   \text{Add iff } T_{\rm use}\,p_{\rm exc}\,w_{\rm exc} > (c_{\rm ep} + a)\,b_{\rm exc},
   \qquad
   \text{Evict iff } T_{\rm use}\,p_{\rm exc}\,w_{\rm exc} < (c_{\rm ep} - b)\,b_{\rm exc},
   \qquad
   \frac{\text{Add}}{\text{Evict}} = \frac{c_{\rm ep} + a}{c_{\rm ep} - b}.}
   $$
4. **Honest Logarithmic-Pointer Qualification:** In `C35`, $b_{\rm key}$ is fixed across a cluster of size $N$, making $\theta_{\rm cons}$ closed-form; in `C31`, as $P$ varies dynamically, $\tilde H_{\rm slot}(M, P)$ grows logarithmically via $M\lceil\log_2 P\rceil$, so $P^*$ is the least fixed point satisfying $P > \theta_{\rm grow}(P)$. At every fixed pointer width $b_{\rm ptr} = \lceil\log_2 P\rceil = b_{\rm key}$, $\mathcal{D}_{\rm ST}^{(A)}$ is an exact literal isomorphism (`167` exact `Fraction` checks in Suite D1A, `0` discrepancies).

*Proof.* Compare $\mathcal{J}_{\rm cell}(C_{\rm fact}; C_{\rm raw}) - \mathcal{J}_{\rm cell}(C_{\rm raw}; C_{\rm raw}) = (c_{\rm ep}+a)\tilde H_{\rm fact} - (c_{\rm ep}-b)\tilde H_{\rm raw} + \Delta C_{\rm comp}$ and its reverse swap after canceling $c_{\rm ep} H_{\rm share}$ identically on both axes. For residual retention, compare $C_{\rm keep}$ ($H_{\rm pool} = H_0 + b_{\rm exc}, \delta = 0$) against $C_{\rm drop}$ ($H_{\rm pool} = H_0, \delta = p_{\rm exc} w_{\rm exc}$) with $H_{\rm share} = H_0$. $\square$


### 1.2 Theorem 1B `[Exact Identity + Conditional Theorem]` — `C39` Spatial Dyadic RG $\longleftrightarrow$ `C32` Temporal Macro-Options

**Added Premises:** Axioms I–III; dyadic spatial lattice $P = 2^{L_s}$ (`C11`/`C39`) and dyadic temporal planning horizon $k = 2^{L_t}$ ($L_t \ge 2$, option lengths $L(\ell_t) = 2^{\ell_t}$, $M \ge 2$ macro-options, `C32`), linear option-bank width $H_{\rm opt}(2^{\ell_t}) = h_0 2^{\ell_t}\mathbf{1}_{\ell_t > 0}$ ($h_0 > 0$).

| Dyadic RG Quantity | `C39` Spatial Dyadic RG ($\ell_s \in \{0,\dots,L_s\}$) | `C32` Temporal Macro-Options ($\ell_t \in \{0,\dots,L_t\}$) |
| :--- | :--- | :--- |
| **Block Size & Macro Count** | $S_s(\ell_s) = 2^{\ell_s}$ pixels; $P_{\ell_s} = P / 2^{\ell_s}$ blocks | $L_t(\ell_t) = 2^{\ell_t}$ ticks; $K_{\ell_t} = k / 2^{\ell_t}$ macro-epochs |
| **Exact Telescoping Identity** | $\bar\rho_{t+1}^{(\ell_s)}(j) = \bar\rho_t^{(\ell_s)}(j) + J_{j2^{\ell_s}-1\to j2^{\ell_s}} - J_{(j+1)2^{\ell_s}-1\to (j+1)2^{\ell_s}}$ | $X_{(m+1)2^{\ell_t}} - X_{m2^{\ell_t}} = \sum_{\tau=m2^{\ell_t}}^{(m+1)2^{\ell_t}-1}\Delta X_\tau$ |
| **Boundary Closure Bound** | $\delta_{\rm RG}(\ell_s) \le I(\mathbf{J}_\partial^{(\ell_s)}; d_t^{(<\ell_s)}\mid \bar\rho_t^{(\ell_s)}, U_t) \le H(\mathbf{J}_\partial^{(\ell_s)}\mid \bar\rho_t^{(\ell_s)}, U_t)$ | $\delta_{\rm macro}(\ell_t) \le I(\mathcal{B}_{\rm exit}^{(\ell_t)}; \mathcal{H}_{<mL}\mid S_{mL}, \omega_m) \le H(\mathcal{B}_{\rm exit}^{(\ell_t)}\mid S_{mL}, \omega_m)$ |
| **Decreasing Resource $R(\ell)$** | Field width $R_{\rm space}(\ell_s) = H_{\rm field}(P/2^{\ell_s}, \ell_s)$ | Search leaves $R_{\rm time}(\ell_t) = M^{k / 2^{\ell_t}}$ |
| **Increasing Distortion $D(\ell)$** | Control discard loss $D_{\rm space}(\ell_s) = L_{\rm RG}(\ell_s)$ | Corridor mismatch + amortized rent $D_{\rm time}(\ell_t) = \delta_{\rm sub}(2^{\ell_t}) + \frac{c_{\rm eff}}{w}H_{\rm opt}(2^{\ell_t})$ |
| **Dual Price $\lambda$** | Bit-to-distortion price $\lambda_s = c/w$ | Compute-to-distortion price $\lambda_t = \kappa/w$ |
| **Physical Reach Dilation** | Spatial span $2^{\ell_s}\cdot k_{\rm macro}$ | Certified horizon $k_{\rm phys}^*(\ell_t) = 2^{\ell_t}\cdot k^*(\varepsilon_{\rm macro}, \eta_{\rm macro}, \tilde\Delta)$ |

Under $\mathcal{D}_{\rm ST}^{(B)}$, the following four theorems hold across Space (`C39`) and Time (`C32`) (Suite D1B, `241` exact checks):

1. **Exact Telescoping & Boundary-Closure Bound `[Exact Identity + Conditional Theorem]`:**
   - Along Space (`C39` Theorem B1), summing local conserved fluxes across $2^{\ell_s}$ cells cancels all $2^{\ell_s}-1$ internal fluxes identically, bounding macro-update closure error by boundary-flux conditional entropy $\delta_{\rm RG}(\ell_s) \le H(\mathbf{J}_\partial^{(\ell_s)}\mid\bar\rho_t^{(\ell_s)}, U_t)$ (`0` under local block equilibrium).
   - Along Time (`C32` dual), summing trajectory increments cancels all $2^{\ell_t}-1$ intermediate states identically; for any semi-Markov macro-option with exit boundary $\mathcal{B}_{\rm exit}^{(\ell_t)}(m)$ mediating $S_{(m+1)2^{\ell_t}}$ from epoch $m$, Axiom-I causal Markovity + DPI yields the exact dual bound
     $$
     \boxed{\delta_{\rm macro}(\ell_t) := I\!\left(S_{(m+1)2^{\ell_t}};\,\mathcal{H}_{<m2^{\ell_t}} \mid S_{m2^{\ell_t}}, \omega_m\right)
     \;\le\; I\!\left(\mathcal{B}_{\rm exit}^{(\ell_t)}(m);\,\mathcal{H}_{<m2^{\ell_t}} \mid S_{m2^{\ell_t}}, \omega_m\right)
     \;\le\; H\!\left(\mathcal{B}_{\rm exit}^{(\ell_t)}(m) \mid S_{m2^{\ell_t}}, \omega_m\right),}
     $$
     vanishing identically ($\delta_{\rm macro} = 0$) when $\mathcal{B}_{\rm exit}^{(\ell_t)}$ is Markov in $(S_{m2^{\ell_t}}, \omega_m)$.
2. **Unconditional Strict Temporal Scale-Density Monotonicity & Unified Unique Cutoff $\ell^*(\lambda)$ `[Exact Identity + Conditional Theorem]`:**
   Define scale-marginal density $\rho(\ell) := \frac{D(\ell+1) - D(\ell)}{R(\ell) - R(\ell+1)}$ and unified objective $\mathcal{L}(\ell; \lambda) := \lambda R(\ell) + D(\ell)$.
   - On dyadic temporal horizons $k = 2^{L_t}$ with `C32` exact corridor mismatch $\delta_{\rm sub}(2^{\ell_t}) = 2^{\ell_t - 2}\mathbf{1}_{\ell_t > 0}$ and $\gamma := c_{\rm eff} h_0 / w \ge 0$, letting $x_\ell := M^{k / 2^{\ell+1}} \ge M \ge 2$, we have $\Delta R_{\rm time}(\ell) = x_\ell(x_\ell - 1)$ with $x_\ell = x_{\ell+1}^2$, $\Delta D_{\rm time}(0) = \Delta D_{\rm time}(1) = 2(\frac14+\gamma)$, and $\Delta D_{\rm time}(\ell) = 2^\ell(\frac14+\gamma)$ for $\ell \ge 1$. Therefore, **unconditionally** for EVERY $L_t \ge 2$, $M \ge 2$, and $\gamma \ge 0$:
     $$
     \boxed{
     \frac{\rho_{\rm time}(\ell + 1)}{\rho_{\rm time}(\ell)}
     \;=\; \begin{cases} x_1(x_1 + 1) \ge \mathbf{6} & (\ell = 0), \\ 2\,x_{\ell+1}(x_{\ell+1} + 1) \ge \mathbf{12} & (\ell \ge 1), \end{cases}
     \qquad\Longrightarrow\qquad
     0 < \rho_{\rm time}(0) < \rho_{\rm time}(1) < \dots < \rho_{\rm time}(L_t - 1)!}
     $$
   - Consequently, whenever spatial scale-density is diffusive ($\rho_{\rm space}(0) < \dots < \rho_{\rm space}(L_s - 1)$) — and **automatically** on every dyadic temporal corridor — **BOTH** axes obey the **exact same unique discrete-convexity cutoff formula**:
     $$
     \boxed{\ell_{\rm axis}^*(\lambda_{\rm axis}) \;=\; \min\Big\{\ell \in \{0, \dots, L_{\rm axis} - 1\} : \rho_{\rm axis}(\ell) > \lambda_{\rm axis}\Big\} \quad (\text{or } L_{\rm axis} \text{ if none}).}
     $$
3. **Exact Sign-Dual Damped Scale Hysteresis (`C14`) `[Exact Identity]`:**
   - **Space (`C39`):** Refining ($\ell_s + 1 \to \ell_s$) writes $\Delta H_{\rm RG}$ bits; coarsening ($\ell_s \to \ell_s + 1$) evicts $\Delta H_{\rm RG}$ bits. Refine iff $\rho_{\rm space}(\ell_s) > \frac{c_{\rm ep} + a}{w}$; coarsen iff $\rho_{\rm space}(\ell_s) < \frac{c_{\rm ep} - b}{w}$. Hysteresis ratio $= \mathbf{\frac{c_{\rm ep} + a}{c_{\rm ep} - b}}$.
   - **Time (`C32`):** Coarsening ($\ell_t \to \ell_t + 1$) writes $\Delta H_{\rm opt}(\ell_t) = H_{\rm opt}(2^{\ell_t+1}) - H_{\rm opt}(2^{\ell_t}) > 0$ bits to save compute; refining ($\ell_t + 1 \to \ell_t$) evicts $\Delta H_{\rm opt}$ bits. Defining per-bit net surplus density $\sigma_{\rm time}(\ell_t) := \frac{T_{\rm use}[\kappa\Delta R_{\rm time}(\ell_t) - w\Delta\delta_{\rm sub}(\ell_t)]}{\Delta H_{\rm opt}(\ell_t)}$ (at $C_{\rm learn} = 0$), coarsen iff $\sigma_{\rm time}(\ell_t) > c_{\rm ep} + a$; refine iff $\sigma_{\rm time}(\ell_t) < c_{\rm ep} - b$. Exact hysteresis band ratio $= \mathbf{\frac{c_{\rm ep} + a}{c_{\rm ep} - b}}$ (verified on $k=16, c=3,a=2,b=2 \Rightarrow$ ratio `5`, locking $\ell_t = 1$ and $\ell_t = 2$ simultaneously at $\sigma = 3 \in [1, 5]$, exact twin of spatial `l_from_fine=1` vs `l_from_coarse=2`!).
4. **Physical Horizon Dilation vs Blind-Chaining Invariance `[Exact Identity + Conditional Theorem]`:** Just as spatial RG requires direct coarse closure rather than fine tracking, blind chaining $\widehat K^{2^{\ell_t}}$ satisfies exact telescoping invariance $\varepsilon_{\rm blind}(2^{\ell_t})\Phi_{\eta^{2^{\ell_t}}}(m) \equiv \varepsilon_{\rm prim}\Phi_\eta(m 2^{\ell_t})$ (`0` horizon gain), whereas a direct macro-jump kernel $\widehat K_\omega$ dilates certified physical horizon to $k_{\rm phys}^*(\ell_t) = 2^{\ell_t}\,k^*(\varepsilon_{\rm macro}, \eta_{\rm macro}, \tilde\Delta)$ (`2 -> +inf` leap for $\ell_t \in \{1, 2, 3\}$ at $\eta_{\rm prim}=\frac12$, and exact $2^{\ell_t}\times$ scaling at $\eta = 1$).
5. **Dual Scale-Monotonicity Failure Boundaries:** Along Space, `C39`'s chaotic finest-scale parity $Y_{\rm chaos} = d_t^{(1)} \oplus U_t$ inverts $\rho_{\rm space}$ and forces $\ell_s^* = 0$; along Time, `C32`'s unmonitored mid-option absorbing hazard (CE-1) or exact-hit penalty without suffix (CE-2) forces $\ell_t^* = 0$ unless guarded by `beta_interrupt` or primitive terminal suffix.


---

## 2. Theorem 2 — 4-Phase Space–Time Classification Diagram of ONE `QuotientCell`

Parametrize ONE `QuotientCell` along $\text{axis} \in \{\mathcal{X}, \mathcal{T}\}$ by three dimensionless rational order parameters derived strictly from $\mathcal{J}_{\rm cell}$:
1. **Coherence Persistence $\chi \in [0, 1] \cap \mathbb{Q}$:** Fraction of fine-grained causal structure persisting across the cell (Space $\chi_s$: rigid entity identity persistence vs mixing/shatter decoherence $1 - \chi_s$; Time $\chi_t$: contiguous temporal regime persistence vs non-contiguous random-key regime break $1 - \chi_t$).
2. **Axis Sparsity $\rho \in [0, 1] \cap \mathbb{Q}$:** Fraction of the axis carrying active foreground / unshared exception degrees of freedom (Space $\rho_s = M / P$; Time $\rho_t = E / N$).
3. **Damping Ratio $\beta := b / c_{\rm ep} \in \mathbb{Q}_{\ge 0}$** (paired with write damping ratio $\alpha := a / c_{\rm ep} \in \mathbb{Q}_{\ge 0}$): Governs hysteresis width and critical structural lock-in at $\beta \ge 1$.

### Theorem 2 `[Exact Identity + Conditional Theorem]` — Exact Rational 4-Phase Boundaries (Suite P4, `118` Checks)

**Added Premises:** Axioms I–III; canonical parametric `QuotientCell` distortion profiles: (i) on Space ($\text{axis} = \mathcal{X}$, $P = 2^{L_s}$, shared $H_{\rm law}$, $\lambda_s = \frac{c_{\rm ep}}{w T_{\rm use}}$), slot decoherence loss $I_{\rm slot}(\chi_s) = (1 - \chi_s)I_{\max}$ and coarse RG blur $\delta_{\rm RG}(\chi_s, \rho_s, \ell_s) = \chi_s \rho_s P \ell_s$; (ii) on Time ($\text{axis} = \mathcal{T}$, $k = 2^{L_t}$, $N$ episodes), macro-option net surplus $\Delta S_{\rm net}(\chi_t; L_t) = \chi_t \kappa(A^k - M^{k/L_t}) - w[\delta_{\rm sub}(L_t) + (1-\chi_t)L_{\rm break}]$.

1. **Spatial Slice ($\text{axis} = \mathcal{X}$) — Phase I (Rigid Object Slot `C31` + `T24` Orbit Tag) vs Phase II (Coarse Spatial RG Field `C39`):**
   With non-shared structural widths $\tilde H_{\rm slot}(\rho_s) = H_{\rm router} + \rho_s P(\lceil\log_2 P\rceil + H_{\rm attr} + b_{\rm col})$ and $\tilde H_{\rm RG}(\ell_s) = (P/2^{\ell_s})b_{\rm mode} + B_{\rm flux}$:
   - **Crystallize (`Phase II -> Phase I`)** iff $\chi_s > \chi_{\rm cryst}^*(\rho_s; \alpha, \beta)$ and **Melt (`Phase I -> Phase II`)** iff $\chi_s < \chi_{\rm melt}^*(\rho_s; \alpha, \beta)$, where
     $$
     \boxed{
     \chi_{\rm cryst}^*(\rho_s; \alpha, \beta) = \frac{I_{\max} + \lambda_s\big[(1+\alpha)\tilde H_{\rm slot}(\rho_s) - (1-\beta)\tilde H_{\rm RG}(\ell_s)\big]}{I_{\max} + \rho_s P \ell_s},
     \qquad
     \chi_{\rm melt}^*(\rho_s; \alpha, \beta) = \frac{I_{\max} + \lambda_s\big[(1-\beta)\tilde H_{\rm slot}(\rho_s) - (1+\alpha)\tilde H_{\rm RG}(\ell_s)\big]}{I_{\max} + \rho_s P \ell_s},}
     $$
     with exact rational hysteresis gap $\chi_{\rm cryst}^* - \chi_{\rm melt}^* = \frac{\lambda_s(\alpha+\beta)(\tilde H_{\rm slot} + \tilde H_{\rm RG})}{I_{\max} + \rho_s P \ell_s} > 0$ for all $\alpha + \beta > 0$.
   - **Crowded Sparsity Ceiling ($\chi_s = 1, \alpha = \beta = 0$):** Even at perfect rigidity $\chi_s = 1$, slots beat a fine lossless field ($\ell_s = 0$, $b_{\rm mode}^{\rm fine}$) iff $\rho_s < \rho_s^* := \frac{b_{\rm mode}^{\rm fine} - H_{\rm router}/P}{b_{\rm ptr}}$ (on $P=64, H_{\rm router}=48, b_{\rm mode}^{\rm fine}=3, b_{\rm ptr}=18$: exact $\rho_s^* = \mathbf{\frac{1}{8}}$, i.e. $M < 8$!).
   - **`C10`/`T24` Orbit Tag Activation Inside Phase I:** Under identical-appearance occlusion hazard $p_{\rm occ}$, adding $H_{\rm orb} = \lceil\log_2(M!)\rceil$ bits strictly wins iff $p_{\rm occ}\,\Delta I_{\rm swap} > \lambda_s(1 + \alpha)H_{\rm orb}$ (for $M = 2, \Delta I_{\rm swap}=1, H_{\rm orb}=1, \alpha=0$: $p_{\rm occ} > \lambda_s = \frac{1}{20}$).
2. **Temporal Slice ($\text{axis} = \mathcal{T}$) — Phase III (Temporal Macro-Option `C32`) vs Phase IV (Episodic Buffer + Semantic Law + `D_res` `C35`):**
   - **Compile (`Phase IV / Prim -> Phase III`)** iff $\chi_t > \chi_{\rm opt}^{\rm grow}(\alpha)$ and **Evict (`Phase III -> Phase IV / Prim`)** iff $\chi_t < \chi_{\rm opt}^{\rm evict}(\beta)$, where
     $$
     \boxed{
     \chi_{\rm opt}^{\rm grow}(\alpha) = \frac{w(\delta_{\rm sub} + L_{\rm break}) + \frac{c_{\rm ep}(1+\alpha)H_{\rm opt} + C_{\rm learn}}{f T_{\rm ep}}}{\kappa(A^k - M^{k/L_t}) + w L_{\rm break}},
     \qquad
     \chi_{\rm opt}^{\rm evict}(\beta) = \frac{w(\delta_{\rm sub} + L_{\rm break}) + \frac{c_{\rm ep}(1-\beta)H_{\rm opt}}{f T_{\rm ep}}}{\kappa(A^k - M^{k/L_t}) + w L_{\rm break}},}
     $$
     with exact hysteresis gap $\chi_{\rm opt}^{\rm grow} - \chi_{\rm opt}^{\rm evict} = \frac{c_{\rm ep}(\alpha+\beta)H_{\rm opt} + C_{\rm learn}}{f T_{\rm ep}[\kappa(A^k - M^{k/L_t}) + w L_{\rm break}]} > 0$. Notice that when $\beta \ge 1$, the rent term $c_{\rm ep}(1-\beta)H_{\rm opt} \le 0$ locks Phase III unless regime drift forces $\Delta S_{\rm net}(\chi_t) < 0$ (`C32` Theorem A1 item 4).
   - **Phase IV Sub-Transition (Phase IV-a Raw Episodic $\longleftrightarrow$ Phase IV-b Consolidated Semantic + `D_res`)** for $\beta < 1$ and $\Delta C_{\rm comp} = 0$:
     $$
     \boxed{
     \text{Consolidate (IV-a}\to\text{IV-b) iff } \rho_t < \rho_t^{\rm cons}(\alpha, \beta) := 1 - \frac{(1+\alpha)H_{\rm sem}}{(1-\beta)N b_{\rm slot}},
     \qquad
     \text{De-Consolidate (IV-b}\to\text{IV-a) iff } \rho_t > \rho_t^{\rm decons}(\alpha, \beta) := 1 - \frac{(1-\beta)H_{\rm sem}}{(1+\alpha)N b_{\rm slot}}.}
     $$
   - **Critical Damping Lock ($\beta \ge 1$):** Whenever $\beta = b/c_{\rm ep} \ge 1$ (and $\Delta C_{\rm comp} \ge 0$), Phase IV-a is **unconditionally locked** against rent-driven consolidation for ALL $\rho_t \in [0, 1]$ (verified at $\beta \in \{1, \frac32, 2\}$).

### Exact Unified 4-Phase Classification Table (Suite P4 Verified Witnesses)

| Phase | Axis | Coherence $\chi$ | Sparsity $\rho$ | Damping $\beta = b/c_{\rm ep}$ | Verified Exact Rational Witness (`Suite P4`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase I · Rigid Slot + `T24`** | $\mathcal{X}$ | High ($\chi_s > \chi_{\rm cryst}^*$) | Sparse ($\rho_s < \rho_s^*$) | $\beta < 1$ (or locked) | $P=64, \lambda_s=\frac{1}{20}, \alpha=\frac{3}{20}, \beta=\frac14, M=3$: $\chi_{\rm cryst}^* = \mathbf{\frac{163}{200}}$; $\rho_s^* = \mathbf{\frac18}$; `T24` active for $p_{\rm occ} > \frac{1}{20}$ |
| **Phase II · Coarse RG Field** | $\mathcal{X}$ | Low ($\chi_s < \chi_{\rm melt}^*$) or Dense ($\rho_s > \rho_s^*$) | Dense / Mixing | $\beta < 1$ (or locked) | Same params, $M=3$: $\chi_{\rm melt}^* = \mathbf{\frac{587}{840}}$ (and $M=1$ gives $\chi_{\rm cryst}^* = \frac{1003}{1000} > 1$: router lockout keeps Field!) |
| **Phase III · Macro-Option** | $\mathcal{T}$ | High ($\chi_t > \chi_{\rm opt}^{\rm grow}$) | Dyadic blocks ($L_t = 2^{\ell_t^*}$) | $\beta < 1$ (lock-in if $\beta \ge 1$) | $k=16, L_t=4, \alpha=\beta=\frac14$: $\chi_{\rm opt}^{\rm grow} = \mathbf{\frac{350}{523}}$, $\chi_{\rm opt}^{\rm evict} = \mathbf{\frac{950}{1569}}$; at $\beta=\frac32$: $\chi_{\rm opt}^{\rm evict} = \mathbf{\frac{275}{523}}$ (drift-only) |
| **Phase IV · Ep/Sem + `D_res`** | $\mathcal{T}$ | Low / Random-Key ($\chi_t < \chi_{\rm opt}^{\rm evict}$) | IV-b: $\rho_t < \rho_t^{\rm cons}$; IV-a: $\rho_t > \rho_t^{\rm decons}$ | $\beta < 1$ (IV-a lock if $\beta \ge 1$) | $N=32, b_{\rm slot}=8, H_{\rm sem}=16, \alpha=\beta=\frac13$: $\rho_t^{\rm cons} = \mathbf{\frac78}$, $\rho_t^{\rm decons} = \mathbf{\frac{31}{32}}$; locked $\forall \beta \in \{1, \frac32, 2\}$ |
| **Hysteresis / Lock Zone** | $\mathcal{X}, \mathcal{T}$ | $[\chi_{\rm low}^*, \chi_{\rm high}^*]$ | $[\rho_{\rm low}^*, \rho_{\rm high}^*]$ | $\alpha + \beta > 0$ or $\beta \ge 1$ | Retains incumbent `QuotientCell` verbatim (`0` thrashing edits, connecting to `C37` Lyapunov stability) |


---

## 3. Two Sharp Counterexamples & Failure Boundaries

### 3.1 CE-1 `[Sharp Counterexample / Failure Boundary]` — Exact Space–Time Symmetry Breaking Under Axiom I (Suite CE1, `58` Checks)

**Question:** Are Space and Time completely symmetric under $\mathcal{D}_{\rm ST}$? **NO.**
- **Spatial Bidirectionality (Lawful Under Axioms I–II):** Inside a single equal-time spatial port slice $Y_t = (Y_{x,t})_{x\in\mathcal{X}}$ on $\mathbb{Z}_4$, left-to-right flux $I(Y_{2,t+1}; U_{1,t}\mid U_{2,t})$ and right-to-left flux $I(Y_{1,t+1}; U_{2,t}\mid U_{1,t})$ are **simultaneously strictly positive** (exact `1 - h_2(1/4) ≈ 0.188722` bits in both directions on Suite CE1's symmetric BSC lattice), and equal-time spatial Haar RG coarsening $\mathcal{R}_1(Y_{t+1}) = Y_{1,t+1} + Y_{2,t+1}$ strictly obeys **Axiom-I Causal DPI**: $I(U_t; \mathcal{R}_1(Y_{t+1})) < I(U_t; Y_{t+1})$ on controllable dynamics and **exact `0.0000` bits** on uncontrollable noise!
- **Temporal Causal Arrow (Axiom I Non-Anticipation):** Along Time, Axiom I ($S_t = \Upsilon_{U_{t-1}}(S_{t-1})$) enforces strict forward non-anticipation: any legal control policy $U_0$ may condition **only** on past/current observations ($Y_0$ and private coin $\xi$), **never** on future $Y_{1:L-1}$.

**Explicit Finite-Chain Witness (100% Uncontrollable World):** Fix a reversible Axiom-I environment with trivial action permutations $\Upsilon_0 = \Upsilon_1 = \mathrm{id}$ emitting i.i.d. uniform bits $Y_0, \dots, Y_{L-1} \stackrel{\rm i.i.d.}{\sim} \mathrm{Unif}\{0, 1\}$ ($L = 2^{\ell_t} \in \{2, 4, 8\}$), completely independent of $U_0$:
1. **True Causal Empowerment = Exact `0` Bits:** Because $P(Y_{L-1} = y \mid \mathrm{do}(U_0 = u)) = \frac12$ for all $u, y$, `C05`'s RIPr independence test gives $\sum_y \max_u P(Y_{L-1} = y \mid \mathrm{do}(u)) = \mathbf{1} \implies B_{1/2}^{\rm causal} = \mathbf{0}$ bits, and exhaustive evaluation across all `25` causal policies $U_0 \sim \mathrm{Bern}(q_{Y_0})$ at $L = 2$ (plus past-only $L = 4$ filter $U_0 = (Y_0+Y_1+Y_2)\bmod 2$) confirms exact $I(U_0; Y_{L-1}) = I(U_0; Y_{L-1}\mid Y_0) = \mathbf{0}$ bits.
2. **Naive Spatial-Style Bidirectional Temporal Haar Averaging Violates Axiom-I DPI & Fabricates Fake Empowerment:** Apply the literal spatial RG block sum $\bar Y^{(\ell_t)} := \sum_{t=0}^{L-1} Y_t \in \{0, \dots, L\}$ across the temporal block $\{0, \dots, L-1\}$ and let the controller choose $U_0 = 1$ if $\bar Y^{(\ell_t)} > L/2$, $U_0 = 0$ if $\bar Y^{(\ell_t)} < L/2$, and fair coin if $\bar Y^{(\ell_t)} = L/2$:
   - **Exact Closed-Form Combinatorial Identity (Exhaustively Verified Over All $2^L$ Trajectories for $L \in \{2, 4, 8\}$):** Writing $\Delta_L := \binom{L-1}{L/2} 2^{-(L-1)}$ (the exact central binomial coefficient of `C21`), acausal temporal block averaging fabricates conditional match probability and `C05` RIPr sum:
     $$
     \boxed{
     P_{\rm acausal}(Y_{L-1} = u \mid U_0 = u) \;=\; \frac12 + \frac{\Delta_L}{2} \;=\; \frac12 + \binom{L-1}{L/2}2^{-L},
     \qquad
     S_{\rm RIPr}^{\rm fake}(L) \;=\; 1 + \Delta_L \;>\; 1,
     \qquad
     B_{1/2}^{\rm fake}(L) \;=\; 1 - h_2\!\left(\frac12 + \frac{\Delta_L}{2}\right) \;>\; 0!}
     $$
   - **Full-Bit Leak When Combined With $Y_0$ ($L = 2$):** Since $Y_1 = \bar Y^{(1)} - Y_0$ identically, conditioning $U_0 = \bar Y^{(1)} - Y_0$ leaks the entire future bit $Y_1$, fabricating $S_{\rm RIPr}^{\rm fake} = \mathbf{2 > 1}$ and **`1.0000` full bit** of fake empowerment on a `0`-bit uncontrollable process!

| Temporal Block Length $L = 2^{\ell_t}$ | True Causal $B_{1/2}^{\rm causal}$ | Acausal Haar Match $P(Y_{L-1}=u\mid U_0=u)$ | Fabricated RIPr Sum $1 + \Delta_L$ | Fabricated Empowerment $B_{1/2}^{\rm fake}$ (bits) |
| :---: | :---: | :---: | :---: | :---: |
| **$L = 2$ (Haar $\bar Y^{(1)}$ only)** | **`0`** (`RIPr = 1`) | **`3/4`** (`0.7500`) | **`3/2 > 1`** | **`0.188722`** (`> 0` DPI violation!) |
| **$L = 4$ (Haar $\bar Y^{(2)}$ only)** | **`0`** (`RIPr = 1`) | **`11/16`** (`0.6875`) | **`11/8 > 1`** | **`0.103962`** (`> 0` DPI violation!) |
| **$L = 8$ (Haar $\bar Y^{(3)}$ only)** | **`0`** (`RIPr = 1`) | **`163/256`** (`0.6367`) | **`163/128 > 1`** | **`0.054627`** (`> 0` DPI violation!) |
| **$L = 2$ (`(Y_0, \bar Y^{(1)})`, $U_0 = \bar Y^{(1)} - Y_0$)** | **`0`** (`RIPr = 1`) | **`1`** (`1.0000`) | **`2 > 1`** | **`1.000000`** (full-bit fabrication!) |

**Structural Conclusion:** $\mathcal{D}_{\rm ST}$ is an **exact algebraic semi-duality up to Axiom-I causal orientation**: ledger costs, Axiom-II conservation, hysteresis ratio $\frac{c_{\rm ep}+a}{c_{\rm ep}-b}$, dyadic cutoff $\ell^*(\lambda)$, and rare-exception retention are algebraically identical, whereas spatial operators permit **bidirectional** equal-time cuts while temporal operators MUST be strictly **forward-causal / past-measurable** (`K_omega` forward semi-Markov jumps + $\mathcal{F}_t$-adapted `beta_interrupt`).

---

### 3.2 CE-2 `[Sharp Counterexample / Failure Boundary]` — Joint 2D Space–Time Mixed Benchmark (Suite CE2, `68` Checks)

Construct an explicit finite 2D Space–Time Mixed World $\mathcal{W}_{\rm 2D}$ uniting all four prior regimes verbatim:
- **Space (`C39` Phase III on $P = 64 = 2^6$ cells):** $M_{\rm fg} = 2$ coherent rigid foreground objects (`116`b slots) moving through a smooth diffusive background fluid (coarse RG $\ell_s^* = 3$, $K_{\rm bg} = 8$ blocks: `52`b, `0` fluid loss; `C22` drag cut $B_{\rm fg\text{-}bg} = 8$b; dropping fluid loses `12`b/ep; blurring foreground loses `6`b/ep; full-slots = `1,232`b; fine lossless field = `224`b).
- **Time (`C32` + `C35` CE-1):** Periodic planning horizon $k = 16 = 2^4, A = M = 2$ (dyadic macro-option $L_t = 4$ + 3-step primitive suffix: `8`b, `128` ops/ep, `0` reachability loss vs primitive `65,536` ops/ep) coupled with $N = 32$ episodic context rules ($b_{\rm slot} = 8$b, raw `256`b) obeying a shared semantic law (`16`b) plus **$E = 1$ rare high-stakes exception** ($p_{\rm exc} = \frac{1}{32}, w_{\rm exc} = 100 \implies \frac{25}{8}$/ep regret if dropped; `D_res` = `8`b, `0` regret).

Evaluating the exact 3D cost vector $(H_{\rm pool},\; \mathcal{D}_{\rm ep},\; \mathcal{C}_{\rm comp})$ and canonical unified `LedgerJ` total bill $J_{\rm 2D} = c_{\rm ep} H_{\rm pool} + T_{\rm ep}(w\mathcal{D}_{\rm ep} + \kappa\mathcal{C}_{\rm comp})$ at $T_{\rm ep} = 64, c_{\rm ep} = 1, w = 1, \kappa = \frac{1}{128}$ ($\lambda_s = \frac{1}{64}, \lambda_t = \frac{1}{128}$):

| Architecture | `H_pool` (bits) | `D_ep` (loss/ep) | `C_comp` (ops/ep) | Exact `J_2D` (`T=64`) | Exact Ratio vs Unified | Dominance Type |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **Unified `QuotientCell` (`Slot+RG` $\times$ `Opt+Sem+D_res`)** | **`208`** | **`0`** | **`128`** | **`272`** | **`1.000×` (Unique Opt)** | — |
| `M1` Monolithic Pure Slots (No Opt/Sem) | `1,488` | `0` | `65,536` | `34,256` | `2141/17` (`125.94×`) | **Strict 3D Vector Pareto** |
| `M2/M3` Monolithic Fine RG / Pure Episodic (No Opt) | `480` | `0` | `65,536` | `33,248` | `2078/17` (`122.24×`) | **Strict 3D Vector Pareto** |
| `M4` Monolithic Pure Primitive + Fine Field | `248` | `0` | `65,536` | `33,016` | `4127/34` (`121.38×`) | **Strict 3D Vector Pareto** |
| `B1a` Oracle-Time + Pure All-Slots | `1,264` | `0` | `128` | `1,328` | `83/17` (`4.88×`) | **Strict 3D Vector Pareto** |
| `B1b` Oracle-Time + FG-Only Slots | `148` | `12` | `128` | `980` | `245/68` (`3.60×`) | Strict `LedgerJ` ($\lambda_s < \frac15$) |
| `B2a` Oracle-Time + Pure Fine RG Field | `256` | `0` | `128` | `320` | `20/17` (`1.18×`) | **Strict 3D Vector Pareto** |
| `B2b` Oracle-Time + Pure Coarse RG Field | `84` | `6` | `128` | `532` | `133/68` (`1.96×`) | Strict `LedgerJ` ($\lambda_s < \frac{3}{62}$) |
| `B2c` Coarse RG + Pure Semantic (No `D_res`) | `76` | `73/8` | `128` | `724` | `181/68` (`2.66×`) | Strict `LedgerJ` ($\lambda_s < \frac{3}{62}$) |
| `B3a` Oracle-Space + Pure Episodic | `440` | `0` | `128` | `504` | `63/34` (`1.85×`) | **Strict 3D Vector Pareto** |
| `B3b` Oracle-Space + Pure Semantic (No `D_res`) | `200` | `25/8` | `128` | `464` | `29/17` (`1.71×`) | Strict `LedgerJ` ($\lambda_s < \frac{25}{64}$) |
| `B4` Oracle-Space+Sem + Pure Primitive Steps | `200` | `0` | `65,536` | `32,968` | `4121/34` (`121.21×`) | Strict `LedgerJ` ($\lambda_t > \frac{\lambda_s}{8176}$) |

**Exact 2D Price Dominance Cone (`[Exact Identity]`):** Even when every monolithic baseline is granted the **oracle-optimal hybrid architecture on the opposite axis**, the single unified `QuotientCell` **strictly dominates all 8 oracle-assisted competitors simultaneously** if and only if
$$
\boxed{
0 \;<\; \lambda_s \;<\; \min\!\left(\frac{1}{5},\; \frac{3}{62},\; \frac{25}{64}\right) \;=\; \mathbf{\frac{3}{62}}
\qquad\land\qquad
\lambda_t \;>\; \frac{\lambda_s}{8,176},}
$$
with exact boundary ties verified at $\lambda_s = \frac{3}{62}$ (vs `B2b`, flipping at $\frac{3}{61}$) and $\lambda_t = \frac{\lambda_s}{8,176}$ (vs `B4`, flipping at $\frac{\lambda_s}{8,177}$), AND **strict 3D vector Pareto dominance** over all 4 un-hybridized monolithic baselines (`M1`–`M4`) plus all 3 lossless oracle-assisted competitors (`B1a`, `B2a`, `B3a`) at EVERY positive $(\lambda_s, \lambda_t) > 0$!


---

## 4. `[Implementation Proposal]` Phase 2 Minimal Blueprint (`OCCAM-FLOW v5` `CausalQuotientCell`)

*Scope Note:* Minimal pure-stdlib Layer 2A/2B primitive unifying `C10`/`T24`, `C31`, `C32`, `C35`, and `C39` for Phase 2's `OCCAM-FLOW v5` world model without adding any 4th axiom or modifying any frozen Layer 1/2A kernel. Reference implementation and all falsification checks execute inside [`checks/spacetime_quotient_cell_duality.py`](../checks/spacetime_quotient_cell_duality.py).

### `CausalQuotientCell` (`layer="L2A_Theorem"` + `L2B_Adaptive`, `op_id="L2A.causal_quotient_cell"`)

| Method / Field | Pure-Stdlib Exact Signature & Contract | Grounding Theorem |
| :--- | :--- | :---: |
| **State Fields** | `(axis: {"space","time"}, scale_l: int, damping_b: Fraction, residual_res: int, orbit_bits: int)` | Def. 0.1 (`FlatBitPool` exact widths) |
| **`enforce_causal_direction(axis, offsets) -> bool`** | Allows arbitrary bidirectional neighborhoods on `axis="space"`; **hard-rejects** any temporal operator with look-ahead offset $\Delta t > 0$ on `axis="time"`. | CE-1 (Axiom-I causal arrow firewall) |
| **`ledger_j_cell(cand, inc, params, h_share)`** | Evaluates exact `Fraction` $\mathcal{J}_{\rm cell}(C; D)$ and asserts literal Axiom-II conservation $H_{\rm in} - H_{\rm out} = H_{\rm pool}(C) - H_{\rm pool}(D)$ (`0` bit smuggling). | Def. 0.1 & Prop. 0.2 (`C14`, `C27`, `C30`) |
| **`audit_residual_entry(p_exc, w_exc, b_exc, T, c_ep, a, b, resident)`** | Returns `{"ADD","DROP","KEEP","EVICT"}` via exact damped stake gate $T p_{\rm exc} w_{\rm exc} \gtrless (c_{\rm ep}+a)b_{\rm exc}$ / $(c_{\rm ep}-b)b_{\rm exc}$ for `D_res`, `B_contact`, and `T24` orbit tags. | Theorem 1A (`C31` $\leftrightarrow$ `C35` residual duality) |
| **`select_dyadic_cutoff_hysteresis(axis, r_seq, d_seq, inc_l, ...)`** | Unified damped dyadic cutoff selector: spatial RG (`C39`: refine $> \frac{c_{\rm ep}+a}{w}$, coarsen $< \frac{c_{\rm ep}-b}{w}$) and temporal macro-options (`C32`: coarsen $\sigma > c_{\rm ep}+a$, refine $\sigma < c_{\rm ep}-b$). | Theorem 1B (`C39` $\leftrightarrow$ `C32` RG duality) |
| **`classify_phase(axis, chi, rho, alpha, beta, incumbent, ...)`** | Unified 4-phase Space–Time classifier (`PHASE_I_OBJECT_SLOT`, `PHASE_II_RG_FIELD`, `PHASE_III_MACRO_OPTION`, `PHASE_IV_RAW_EPISODIC`, `PHASE_IV_SEM_DRES`) enforcing hysteresis bands and $\beta \ge 1$ critical damping lock. | Theorem 2 (4-phase diagram) |

- **Verified Falsification Checks (Suite CE2, `17` Blueprint Checks):** (1) Allows bidirectional `(-1, 0, +1)` on `"space"` and `(-2, -1, 0)` on `"time"`, hard-rejects `(-1, 0, +1)` and `(0, +1)` on `"time"`; (2) exact `ADD/DROP/KEEP/EVICT` decisions on `D_res`/`B_contact`; (3) exact path-dependent damped scale hysteresis on both space (`l_fine=1` vs `l_coarse=2`) and time (`l=1` vs `l=2` at $\sigma=3 \in [1, 5]$); (4) all 4 phase transitions + hysteresis retention + $\beta \ge 1$ critical lock.

---

## 5. `[Open / External Boundary]` Honest Proved-vs-Open Boundaries

| Status | Scope & Precise Mathematical Boundary |
| :--- | :--- |
| **Proved (`[Exact Identity]`)** | 5-in-1 exact specialization of `QuotientCell` + Axiom-II conservation $H_{\rm in} - H_{\rm out} = H_{\rm pool}(C) - H_{\rm pool}(D)$ (Prop. 0.2); literal algebraic duality $\mathcal{D}_{\rm ST}^{(A)}$ (`C31` $\leftrightarrow$ `C35` thresholds, lock $\beta \ge 1$, hysteresis ratio $\frac{c_{\rm ep}+a}{c_{\rm ep}-b}$ and $(\frac{c_{\rm ep}+a}{c_{\rm ep}-b})^2$, `D_res` $\leftrightarrow$ `B_contact`, Theorem 1A); exact dyadic spatial flux & temporal increment telescoping, unconditional strict temporal scale-density monotonicity $\rho_{\rm time}(\ell+1)/\rho_{\rm time}(\ell) \ge 6$ ($\ell=0$) / $\ge 12$ ($\ell \ge 1$), sign-dual hysteresis ratio $\frac{c_{\rm ep}+a}{c_{\rm ep}-b}$, and blind-chaining invariance (Theorem 1B); closed-form acausal Haar look-ahead empowerment fabrication $P = \frac12 + \binom{L-1}{L/2}2^{-L}$ (CE-1); exact 2D dominance cone $0 < \lambda_s < \frac{3}{62} \land \lambda_t > \frac{\lambda_s}{8176}$ and 3D vector Pareto dominance on $\mathcal{W}_{\rm 2D}$ (CE-2). |
| **Proved (`[Conditional Theorem]`)** | Unique discrete-convex spatial cutoff $\ell_s^*(\lambda_s)$ under diffusive scale-density monotonicity and temporal horizon dilation $2^{\ell_t} k^*(\varepsilon_{\rm macro}, \eta_{\rm macro}, \tilde\Delta)$ under support-closed direct macro-jump learning (Theorem 1B); exact 4-phase rational diagram in $(\chi, \rho, \beta)$ under linear decoherence/break profiles (Theorem 2). |
| **Open Boundary 1 — Strongly Coupled Advective / Light-Cone Space–Time Coarsening** | Theorem 1 factorizes space ($\ell_s$) and time ($\ell_t$) along orthogonal lattice axes; in advective/hyperbolic PDEs with finite wave speed $v$ (CFL condition $\Delta x / \Delta t = v$), optimal spatial scale $\ell_s$ and temporal scale $\ell_t$ lock along tilted characteristic cones $2^{\ell_s} \approx v\,2^{\ell_t}$, requiring joint Lorentz/characteristic quotient cells beyond axis-aligned dyadic blocks. |
| **Open Boundary 2 — Non-Potential Multi-Cell Coupling Curl (`C37`)** | When multiple `QuotientCell` instances compete over a shared finite `FlatBitPool` $B_{\rm core}$ with non-potential cross-cell payoffs ($\mathrm{Curl}_{ij} \ne 0$), local per-cell `LedgerJ` updates require `C37`'s serialized commit coordinator or timescale damping separation to guarantee thrashing impossibility. |
| **Open Boundary 3 — Logarithmic Pointer Drift & Automated Discovery (`C27`/`C28`)** | Exact bijection $\mathcal{D}_{\rm ST}^{(A)}$ fixes address width $b_{\rm ptr} = \lceil\log_2 P\rceil = b_{\rm key}$; across growing $P$, `C31` requires solving a fixed point $P > \theta_{\rm grow}(P)$. Furthermore, `QuotientCell` prices candidate quotients once proposed; discovering compact routers $\alpha_{\rm route}$, semantic rules $f_{\rm sem}$, or subgoal partitions from raw continuous streams remains bounded by `C27` ($\mathcal{V}_\tau$ compute) and `C28` (higher-order sample complexity). |
| **Open Boundary 4 — Non-Euclidean / Continuous Irregular Manifolds** | Dyadic coarsening uses regular $P = 2^{L_s}$ and $k = 2^{L_t}$ lattices (`C11`); irregular triangulated meshes, continuous-time event streams, and strongly nonlinear turbulent cascades ($\delta_{\rm RG} > 0$) remain outside exact dyadic telescoping. |

---

## 6. Cold Verification Summary (`checks/spacetime_quotient_cell_duality.py`)

Executed cold with zero external dependencies (`python -I -B`, Python `3.10.11`, pure stdlib `fractions.Fraction`):
```text
SPACETIME_QUOTIENT_CELL_DUALITY_CHECK=PASS U=95 D1A=167 D1B=241 P4=118 CE1=58 CE2=68 total=747
CE1_ACAUSAL_TABLE={2: {'p_match': '3/4', 'ripr_sum': '3/2', 'fake_bits': 0.188722}, 4: {'p_match': '11/16', 'ripr_sum': '11/8', 'fake_bits': 0.103962}, 8: {'p_match': '163/256', 'ripr_sum': '163/128', 'fake_bits': 0.054627}}
EXIT=0
```
- **Suite U (`95` checks):** Exact 5-in-1 reduction of `QuotientCell` + unified `LedgerJ` to `C31`, `C39`, `C35`, `C32`, `C10`/`T24` + Axiom-II conservation.
- **Suite D1A (`167` checks):** Exact rational-grid isomorphism `C31` $\leftrightarrow$ `C35`, short-epoch lock ($\beta \ge 1$), un-tied/tied hysteresis ratios $\frac{c_{\rm ep}+a}{c_{\rm ep}-b}$ & $(\frac{c_{\rm ep}+a}{c_{\rm ep}-b})^2$, and `D_res` $\leftrightarrow$ `B_contact` retention duality.
- **Suite D1B (`241` checks):** Spatial/temporal telescoping, boundary-flux & semi-Markov closure bounds, unconditional strict temporal monotonicity ($\ge 6, \ge 12$), unique cutoffs $\ell_s^*, \ell_t^*$, sign-dual damped hysteresis, and horizon dilation vs blind-chaining invariance.
- **Suite P4 (`118` checks):** Exact 4-phase classification boundaries in $(\chi, \rho, \beta)$, hysteresis gaps, `T24` orbit activation, and $\beta \ge 1$ critical damping lock.
- **Suite CE1 (`58` checks):** Lawful bidirectional spatial RG & DPI on $\mathbb{Z}_4$ vs exhaustive $2^L$-trajectory verification ($L \in \{2, 4, 8\}$) of acausal temporal Haar look-ahead empowerment fabrication (`3/4, 11/16, 163/256`; `1.0000` full bit with $(Y_0, \bar Y^{(1)})$).
- **Suite CE2 (`68` checks):** Exact `Fraction` 2D Space–Time benchmark (`272` vs `320..34,256`), exact dominance cone $0 < \lambda_s < \frac{3}{62} \land \lambda_t > \frac{\lambda_s}{8176}$ (plus boundary flips), and all `17` Phase-2 `CausalQuotientCell` blueprint falsification checks.
