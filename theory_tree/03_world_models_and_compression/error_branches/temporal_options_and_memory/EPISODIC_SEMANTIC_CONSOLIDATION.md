# Episodic Retrieval Interference and the Episodic-to-Semantic Consolidation Phase Transition Under Axioms I–III

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) with `C27` explicitly declared additive per-tick compute work $\kappa\,\mathrm{Cost}_{\rm tick}$.
> **Cold Verification.** [`checks/episodic_semantic_consolidation.py`](../checks/episodic_semantic_consolidation.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `852` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon (`C01`–`C29`)](../../Meta/THEORY_CANON.md) · [Reserving Capacity (`C03`)](RESERVING_CAPACITY.md) · [Burst Compression (`C11`)](BURST.md) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Compute-Bounded Ledger (`C27`)](COMPUTE_BOUNDED_LEDGER.md) · [Object-Slot Emergence (`C31`)](OBJECT_SLOT_EMERGENCE.md)

---

## Position in the Theory Tower (`C35` · Temporal Dual of `C31`)

| Foundational Gap | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **When should raw episodic records consolidate into a semantic law + exception table?** | [`SHARED_MEMORY.md`](SHARED_MEMORY.md) (`C14`), [`COMPUTE_BOUNDED_LEDGER.md`](COMPUTE_BOUNDED_LEDGER.md) (`C27`), [`OBJECT_SLOT_EMERGENCE.md`](OBJECT_SLOT_EMERGENCE.md) (`C31`) | Replace $N$ verbatim `FlatBitPool` episodic key-value slots (`N*(b_key+b_val)` bits) by `1` shared Semantic Organ ($H_{\rm sem}$) + $E \ll N$ preserved Residual Exception slots (`D_res`) under `C14`+`C27` damped `LedgerJ`. | Consolidation undergoes an exact rational phase transition at $N \ge N_{\rm consolidate}^*$ with a symmetric 3-zone hysteresis band ($\theta_{\rm decons} < \theta_{\rm cons}$) that is the **exact temporal dual** of `C31`'s spatial object-slot hysteresis; pure semantic compression without `D_res` suffers catastrophic rare-exception regret (`416 vs 24`). |
| **What interference floor governs capacity-limited episodic retrieval?** | [`RESERVING_CAPACITY.md`](RESERVING_CAPACITY.md) (`C03`), [`BURST.md`](BURST.md) (`C11`) | Route $N$ episodic records through $K < N$ capacity-1 hash/attention buckets (or truncated key width $b'_{\rm key} < \lceil\log_2 N\rceil$) under hard `FlatBitPool` budget $B_{\rm cap}$. | Deterministic pigeonhole forces error $\ge [1 - K/N]_+$ and conditional entropy $\ge \log_2(N/K)$; uniform hashing suffers exact occupancy error $1 - \frac{K}{N}[1 - (1 - \frac1K)^N]$ (`36.21%` even at $K = N = 32$!), and no key-width truncation can prevent $\ge 75\%$ interference when $N(b_{\rm key}+b_{\rm val}) \gg B_{\rm cap}$—cured cleanly to **`0%`** error + **`10.67×`** bit reduction by consolidation. |

---

## 0. Key-Value Episodic Bank vs. Semantic Organ + Residual Exceptions (`FlatBitPool`, Axioms I–III)

Over clean bath horizon $t \le N_b$ (Axioms I–II), consider a finite cluster of $N \in \mathbb Z_{\ge 1}$ distinct episodic key-value records $\mathcal D_N = \{(k_1, v_1), \dots, (k_N, v_N)\}$ billed slot-by-slot inside Layer 1 `FlatBitPool` (`C01`, `C03`) with integer register widths $b_{\rm key} \ge \lceil\log_2 N\rceil$ bits, $b_{\rm val} \ge 1$ bits, and per-slot width $b_{\rm slot} := b_{\rm key} + b_{\rm val}$ bits. Suppose $\mathcal D_N$ obeys a compact shared semantic law $f_{\rm sem}: \{0,1\}^{b_{\rm key}} \to \{0,1\}^{b_{\rm val}}$ (billed width $H_{\rm sem} \in \mathbb Z_{\ge 1}$ bits) everywhere except on an exception subset $\mathcal E \subseteq \mathcal D_N$ of cardinality $E := |\mathcal E| \in \{0, \dots, N\}$ ($E \ll N$, $M_{\rm reg} := N - E$ law-abiding regular records).

We compare three `FlatBitPool`-billed architectures under `C27`'s unified compute-aware `LedgerJ` over an edit epoch with bit rent $c > 0$, write damping $a \ge 0$, eviction damping $b > 0$, $T_{\rm reuse} \in \mathbb Z_{\ge 0}$ queries, and additive per-op compute price $\kappa \ge 0$:
$$
 J_{\rm comp}(C; D) := c H(C) + a H_{\rm in}(C \mid D) + b H_{\rm out}(D \mid C) + T_{\rm reuse}\big[\text{Regret}_{\rm query}(C) + \kappa\,\mathrm{Cost}_{\rm tick}(C)\big].
$$

| Architecture | Exact `FlatBitPool` Width | Recall Error on $\mathcal D_N$ | Per-Query Compute |
| :--- | :--- | :---: | :--- |
| **1. Raw Episodic Bank ($C_{\rm ep}$)** | $H_{\rm ep}(N) = N \cdot (b_{\rm key} + b_{\rm val}) = N b_{\rm slot}$ | `0` (if $K \ge N$) | $\mathrm{Cost}_{\rm ep}(N)$ (hash $O(1)$ or scan $c_{\rm scan} N$) |
| **2. Pure Semantic Organ ($C_{\rm pure}$)** | $H_{\rm pure} = H_{\rm sem}$ | $E / N$ (drops all $\mathcal E$!) | $\mathrm{Cost}_{\rm sem}$ |
| **3. Semantic + Residual Table ($C_{\rm sem+res}$, `D_res`)** | $H_{\rm sem+res}(E) = H_{\rm sem} + E \cdot b_{\rm slot}$ | **`0` (100% exact incl. $\mathcal E$)** | $\mathrm{Cost}_{\rm sem+res}(E) = \mathrm{Cost}_{\rm sem} + \mathrm{Cost}_{\rm res}(E)$ |

**Exact Reversible Exchange Widths (Axiom II Conservation):** Consolidating $C_{\rm ep} \to C_{\rm sem+res}$ **retains the $E$ exception records in place** ($H_{\rm share} = E b_{\rm slot}$), writes $H_{\rm in}(C_{\rm sem+res} \mid C_{\rm ep}) = H_{\rm sem}$ bits, and evicts $H_{\rm out}(C_{\rm ep} \mid C_{\rm sem+res}) = (N - E) b_{\rm slot}$ bits, obeying $H_{\rm in} - H_{\rm out} = H_{\rm sem+res}(E) - H_{\rm ep}(N)$ identically (`C14`).

---

## 1. Theorem A — Exact Consolidation Phase Transition $N_{\rm consolidate}^*$, 3-Zone Hysteresis, and `C31` Space–Time Duality

### 1.1 Theorem A1 — Exact Static & Compute-Aware Consolidation Thresholds (`C14` + `C27`)

**[Exact Identity & Conditional Theorem]** *Premises:* Axioms I–III + `C27` additive serial work $\kappa \ge 0$; matched zero recall error between $C_{\rm ep}$ ($K \ge N$) and $C_{\rm sem+res}$ (both incur `0` query regret); write $\Delta C_{\rm comp}(N, E) := T_{\rm reuse}\,\kappa\,\big[\mathrm{Cost}_{\rm sem+res}(E) - \mathrm{Cost}_{\rm ep}(N)\big]$.

1. **Exact Static Bit-Pool Crossover ($\kappa = 0, a = b = 0$):** $H_{\rm sem+res}(E) < H_{\rm ep}(N)$ holds **if and only if** $(N - E)b_{\rm slot} > H_{\rm sem}$, i.e.
   $$
    \boxed{N \;\ge\; N_{\rm static}^* := E + \left\lfloor \frac{H_{\rm sem}}{b_{\rm key} + b_{\rm val}} \right\rfloor + 1.}
   $$
2. **Exact Damped `LedgerJ` + `C27` Consolidation & De-Consolidation Conditions:**
   - **Consolidate ($C_{\rm ep} \to C_{\rm sem+res}$)** strictly reduces $J_{\rm comp}$ **if and only if**:
     $$
      \boxed{(c - b)\,(N - E)\,b_{\rm slot} \;>\; (c + a)\,H_{\rm sem} + \Delta C_{\rm comp}(N, E).}
     $$
   - **De-Consolidate ($C_{\rm sem+res} \to C_{\rm ep}$)** strictly reduces $J_{\rm comp}$ **if and only if**:
     $$
      \boxed{(c + a)\,(N - E)\,b_{\rm slot} \;<\; (c - b)\,H_{\rm sem} + \Delta C_{\rm comp}(N, E).}
     $$
   - **Short-Epoch Damping Lock:** Whenever $c \le b$ and $\Delta C_{\rm comp} \ge 0$, bit rent never overcomes eviction damping, locking memories in episodic form for every $N$.
   - **Constant Compute Overhead ($\Delta\mathrm{Cost} = \Delta_{\rm op}$, $c > b$):** Define the exact rational thresholds on regular record count $M_{\rm reg} = N - E$:
     $$
      \boxed{
      \theta_{\rm cons} := \frac{(c + a)H_{\rm sem} + T_{\rm reuse}\kappa\Delta_{\rm op}}{(c - b)b_{\rm slot}}
      \;>\;
      \theta_{\rm decons} := \frac{(c - b)H_{\rm sem} + T_{\rm reuse}\kappa\Delta_{\rm op}}{(c + a)b_{\rm slot}},}
     $$
     yielding integer thresholds $N_{\rm consolidate}^* := E + \lfloor \theta_{\rm cons} \rfloor + 1$ and $N_{\rm decons}^* := E + \lceil \theta_{\rm decons} \rceil - 1 < N_{\rm consolidate}^*$, partitioning $M_{\rm reg} = N - E$ into **three exact rational phases**:
     - **Zone 1 (`Episodic Hold / De-Consolidate`, $N - E < \theta_{\rm decons}$):** Raw episodic table wins; drifted semantic organs with growing $E$ de-consolidate back to episodic storage.
     - **Zone 2 (`Damped Hysteresis Band`, $\theta_{\rm decons} \le N - E \le \theta_{\rm cons}$):** Both incumbents stay locked (anti-thrashing buffer!).
     - **Zone 3 (`Semantic Consolidation`, $N - E > \theta_{\rm cons}$):** Consolidating into `Semantic Organ + E Residual Exceptions` strictly wins.
   - **Linear Episodic Attention-Scan Double Win ($\mathrm{Cost}_{\rm ep}(N) = c_{\rm scan} N$, $\mathrm{Cost}_{\rm sem+res}(E) = c_{\rm sem} + c_{\rm scan} E$):** Here $\Delta C_{\rm comp} = T_{\rm reuse}\kappa[c_{\rm sem} - c_{\rm scan}(N-E)]$, so consolidation triggers iff
     $$
      \big[(c - b)b_{\rm slot} + T_{\rm reuse}\kappa c_{\rm scan}\big](N - E) \;>\; (c + a)H_{\rm sem} + T_{\rm reuse}\kappa c_{\rm sem},
     $$
     enabling compute-driven consolidation **even when $c = b$** (verified: $N - E > 20$ at $c = b = 1, a = 1, H_{\rm sem} = 40, T\kappa = 5, c_{\rm scan} = 1, c_{\rm sem} = 4$).

   *Proof.* Direct comparison of $J_{\rm comp}(C_{\rm sem+res}; C_{\rm ep}) < J_{\rm comp}(C_{\rm ep}; C_{\rm ep})$ and $J_{\rm comp}(C_{\rm ep}; C_{\rm sem+res}) < J_{\rm comp}(C_{\rm sem+res}; C_{\rm sem+res})$ after canceling shared exception rent $c E b_{\rm slot}$. Since $(c+a)/(c-b) > 1 > (c-b)/(c+a)$, $\theta_{\rm cons} - \theta_{\rm decons} = \frac{(a+b)[(2c+a-b)H_{\rm sem} + T_{\rm reuse}\kappa\Delta_{\rm op}]}{(c-b)(c+a)b_{\rm slot}} > 0$ whenever the numerator is positive. $\square$

### 1.2 Theorem A2 — Exact Space–Time Duality with `C31` (Object-Slot Emergence)

**[Exact Identity]** Setting $\kappa = 0$ and writing $\tilde H_{\rm unfactored} = (N - E)b_{\rm slot}$ (evicted regular episodes) and $\tilde H_{\rm factored} = H_{\rm sem}$ (written semantic law), the `C35` temporal consolidation hysteresis band is **algebraically identical** to `C31`'s spatial object-slot hysteresis band (`OBJECT_SLOT_EMERGENCE.md` Theorem A1):
$$
 \boxed{
 \frac{H_{\rm sem}}{(N - E)b_{\rm slot}}
 \in \left[\frac{c - b}{c + a},\;\frac{c + a}{c - b}\right]
 \quad \Longleftrightarrow \quad
 \text{exact temporal dual of }
 \frac{\tilde H_{\rm slot}}{\tilde H_{\rm pix}}
 \in \left[\frac{T c - b}{T c + a},\;\frac{T c + a}{T c - b}\right] \text{ (`C31`).}}
$$

| Structural Dimension | `C31` Spatial Factorization (Across $P$ Pixels) | `C35` Temporal Consolidation (Across $N$ Episodes) |
| :--- | :--- | :--- |
| **Unfactored Duplication** | $P$ Pixel-Fixed Channel Organs: $P(H_{\rm law} + b_{\rm pix})$ | $N$ Raw Episodic Key-Value Slots: $N(b_{\rm key} + b_{\rm val})$ |
| **Shared Compact Organ** | $1$ Shared Entity Physics Organ $H_{\rm law}$ (+ $H_{\rm router}$) | $1$ Shared Semantic Rule Organ $H_{\rm sem}$ (+ `C27` $\Delta C_{\rm comp}$) |
| **Sparse Dynamic Table** | $M \ll P$ Moving Object Pointers: $M(\lceil\log_2 P\rceil + H_{\rm attr}) + B_{\rm contact}$ | $E \ll N$ Residual Exception Slots (`D_res`): $E(b_{\rm key} + b_{\rm val})$ |
| **Zero-Shot Generalization** | Unseen entity count $M \to M'$ in $O((M'-M)\log_2 P)$ bits | Unseen future regular keys $N \to N'$ in **`0` extra bits** (`48/48` verified) |

---

## 2. Theorem B — Finite-Capacity Retrieval Interference & Key-Width Compression Bound (`C03` + `C11`)

Let $N \ge 2$ distinct episodic records $(k_1, v_1), \dots, (k_N, v_N)$ be routed into $K \in \{1, \dots, N\}$ capacity-1 hash/attention buckets (or truncated key width $b'_{\rm key} < \lceil\log_2 N\rceil$ yielding $K = 2^{b'_{\rm key}} < N$ addressable buckets), where each occupied bucket $j$ stores at most one representative value $\hat v_j$ of width $b_{\rm val}$ bits.

### 2.1 Theorem B1 — Exact Deterministic Pigeonhole Error & Entropy Floor

**[Exact Identity]** Let bucket $j \in \{1, \dots, K\}$ receive $n_j \ge 0$ records ($\sum_{j=1}^K n_j = N$) and let $K_{\rm occ} := |\{j : n_j \ge 1\}| \le \min(K, N)$ be the occupied bucket count. On distinct target values $v_1, \dots, v_N$ queried uniformly ($i \sim \mathrm{Unif}\{1, \dots, N\}$):
1. **Exact Deterministic Retrieval Error Floor:**
   $$
    \boxed{\mathrm{Err}_{\rm det}(\phi) = \frac{N - K_{\rm occ}}{N} \;\ge\; \frac{[N - K]_+}{N} = \left[1 - \frac{K}{N}\right]_+ = \left[1 - \frac{2^{b'_{\rm key}}}{N}\right]_+,}
   $$
   attained with equality iff all $K$ buckets are occupied ($K_{\rm occ} = K$).
2. **Exact Conditional Entropy Loss Floor (`C03` / `C11`):**
   $$
    \boxed{H(V \mid \phi(K)) = \sum_{j=1}^K \frac{n_j}{N}\log_2 n_j \;\ge\; \max\!\left(0,\; \log_2 \frac{N}{K}\right) = \max\!\big(0,\; \log_2 N - b'_{\rm key}\big)\text{ bits},}
   $$
   by Jensen's inequality on convex $x \log_2 x$, with equality when $K \mid N$ and $n_j = N/K$.

### 2.2 Theorem B2 — Exact Uniform-Hash Collision & Occupancy Retrieval Interference Identities

**[Exact Identity]** Suppose keys are mapped independently and uniformly to $K \ge 1$ buckets ($h(k_i) \stackrel{\rm i.i.d.}{\sim} \mathrm{Unif}\{1, \dots, K\}$), modeling unstructured random hashing or untrained random-feature attention keys. Then for a uniformly random queried record $i \sim \mathrm{Unif}\{1, \dots, N\}$:
1. **Exact Per-Item Collision Probability:**
   $$
    \boxed{P_{\rm coll}(N, K) := \Pr\!\big[\exists\, j \ne i : h(k_j) = h(k_i)\big] = 1 - \left(1 - \frac{1}{K}\right)^{N - 1} \in \mathbb Q.}
   $$
2. **Exact Distinct-Value Retrieval Error (Occupancy Identity):** Because every occupied bucket recalls exactly $1$ item and $\mathbb E[K_{\rm occ}] = K[1 - (1 - \frac{1}{K})^N]$,
   $$
    \boxed{\mathbb E\!\big[\mathrm{Err}_{\rm hash}(N, K)\big] = 1 - \frac{K}{N}\left[1 - \left(1 - \frac{1}{K}\right)^N\right] \;\ge\; \left[1 - \frac{K}{N}\right]_+.}
   $$
   In particular, even at **exact bucket parity $K = N$** (where deterministic error is `0`), unstructured random hashing still incurs exact error $(1 - \frac1N)^N \to \frac1e \approx 36.79\%$ (`36.21%` at $N = K = 32$).
3. **Exact Finite-Alphabet ($V = 2^{b_{\rm val}}$) Overwrite / Uniform-Collision Error:** When record values are i.i.d. uniform on $\{0, \dots, V - 1\}$ ($V \ge 2$) and each bucket retains one uniform colliding occupant, the binomial identity $\mathbb E[\frac{1}{M_{\rm other}+1}] = \frac{K}{N}[1 - (1 - \frac1K)^N]$ yields
   $$
    \boxed{\mathbb E\!\big[\mathrm{Err}_{\rm hash}^{(V)}(N, K)\big] = \left(1 - \frac{1}{V}\right)\left\{1 - \frac{K}{N}\left[1 - \left(1 - \frac{1}{K}\right)^N\right]\right\} \in \mathbb Q.}
   $$

*Proof.* (1) The $N - 1$ other keys avoid $h(k_i)$ independently with probability $(1 - 1/K)^{N-1}$. (2) Each bucket $b$ is occupied with probability $1 - (1 - 1/K)^N$; summing over $K$ buckets gives $\mathbb E[K_{\rm occ}]$ and dividing $\mathbb E[N - K_{\rm occ}]$ by $N$ gives the exact error. (3) Given $M \sim \mathrm{Bin}(N-1, 1/K)$ other items in $i$'s bucket, item $i$ is retained with probability $1/(M+1)$; otherwise the retained other item disagrees with $v_i$ with probability $(V-1)/V$. Using $\sum_{m=0}^{n} \frac{1}{m+1}\binom{n}{m} p^m(1-p)^{n-m} = \frac{1-(1-p)^{n+1}}{(n+1)p}$ at $n=N-1, p=1/K$ completes the proof. $\square$

### 2.3 Theorem B3 — Hard-Capacity Key-Width Trade-Off & `C11` Non-Dyadic Regression

**[Conditional Theorem]** *Premises:* Hard `FlatBitPool` budget $B_{\rm cap}$ (`C03`), $N$ distinct-value records of value width $b_{\rm val}$. Choosing truncated key width $b'_{\rm key} \in \mathbb Z_{\ge 0}$ yields slot width $b'_{\rm key} + b_{\rm val}$ and at most $K_{\max}(b'_{\rm key}) = \min\{2^{b'_{\rm key}},\, \lfloor B_{\rm cap}/(b'_{\rm key} + b_{\rm val})\rfloor\}$ addressable buckets. Whenever $N(\lceil\log_2 N\rceil + b_{\rm val}) > B_{\rm cap}$, **every** pure episodic key-width choice incurs strictly positive unavoidable retrieval interference:
$$
 \boxed{\min_{b'_{\rm key} \ge 0} \mathrm{Err}_{\rm det}^{\rm ep}(N, B_{\rm cap}; b'_{\rm key}) \;\ge\; 1 - \frac{1}{N}\max_{b'_{\rm key} \ge 0}\min\!\left(2^{b'_{\rm key}},\; \left\lfloor \frac{B_{\rm cap}}{b'_{\rm key} + b_{\rm val}} \right\rfloor\right) \;>\; 0.}
$$
Moreover, just as in `BURST.md` (`C11`), non-dyadic uniform bucket refinements ($K = 2 \to 3$ on an ordered 12-key step function) strictly regress retrieval error from **`0` to `1/6`**, restored to `0` at dyadic $K = 4$. By contrast, whenever $H_{\rm sem} + E b_{\rm slot} \le B_{\rm cap} < N b_{\rm slot}$, consolidating into `Semantic + Residual` simultaneously drives interference to **exact `0`** and restores $B_{\rm cap} - (H_{\rm sem} + E b_{\rm slot})$ bits of `C03` capacity slack!

---

## 3. Two Sharp Counterexamples (Exact `Fraction` Verification)

### 3.1 Counterexample 1 (CE-1) — Premature Pure-Semantic Consolidation Destroying Rare High-Stakes Exceptions

**[Sharp Counterexample / Failure Boundary]** Consider $N = 32$ distinct episodic records ($b_{\rm key} = 5, b_{\rm val} = 3 \implies b_{\rm slot} = 8$ bits/slot, $H_{\rm ep}(32) = 256$ bits) with bit rent $c = 1$:
- $31$ regular records follow shared semantic rule $f_{\rm sem}(k) = k \bmod 8$ ($H_{\rm sem} = 16$ bits, standard stake $w_{\rm reg} = 1$).
- $E = 1$ **rare high-stakes exception** at $k_{\rm exc} = 31$ has true value $v_{\rm exc} = 0 \ne 7 = f_{\rm sem}(31)$ and irreversible failure stake $w_{\rm exc} = 100$ (`C19`/`C26`).

| Architecture | `FlatBitPool` Width | Recall Error on $k_{\rm exc}$ | Expected Ledger Cost ($T_{\rm reuse}=64$) | Expected Ledger Cost ($T_{\rm reuse}=128$) | Exact Verdict |
| :--- | ---: | :---: | ---: | ---: | :--- |
| **Raw Episodic Bank ($C_{\rm ep}$)** | `256` b | `0%` | `256` | `256` | Zero error, wastes `232` bits |
| **Pure Semantic ($C_{\rm pure}$, NO `D_res`)** | `16` b | **`100%`** | `16 + 200 = 216` | **`16 + 400 = 416`** | **Catastrophic!** Loses to raw episodic (`+160`) |
| **Semantic + Residual (`D_res`, $C_{\rm sem+res}$)** | **`24` b** | **`0%`** | **`24`** | **`24`** | **`10.67×`** vs raw · **`17.33×`** vs pure (`T=128`) |

**Exact Per-Exception `D_res` Retention Rule:** Retaining exception $i \in \mathcal E$ inside the residual table strictly beats dropping it into pure-semantic error **iff** $T_{\rm reuse}\,p_i\,w_i > c\,b_{\rm slot}$ (here $\frac{128}{32}\cdot 100 = 400 > 8$ by `50×`!).

### 3.2 Counterexample 2 (CE-2) — Episodic Hoarding Capacity Collapse vs Consolidation (`> 10×` Compression, `0%` Error)

**[Sharp Counterexample / Failure Boundary]** Fix a hard `FlatBitPool` capacity ceiling $B_{\rm cap} = 128$ bits (`C03`) receiving $N = 64$ distinct experiences ($b_{\rm key} = 6, b_{\rm val} = 4 \implies b_{\rm slot} = 10$ bits/slot, unconsolidated $H_{\rm ep}(64) = \mathbf{640}$ bits $\gg 128$) obeying a shared semantic rule $f_{\rm sem}(k) = (k \oplus \lfloor k/4\rfloor) \bmod 16$ ($H_{\rm sem} = 40$ bits) with $E = 2$ exceptions (`k = 17, 53`):
1. **Unconsolidated Episodic Hoarding (`640` bits overflows $B_{\rm cap} = 128$):**
   - At full key width ($b'_{\rm key} = 6$), `FlatBitPool` holds at most $K_{\rm cap} = \lfloor 128/10 \rfloor = \mathbf{12}$ slots $\implies$ deterministic pigeonhole interference $= \mathbf{\frac{13}{16} = 81.25\%}$ (uniform-hash error $= \mathbf{81.32\%}$).
   - Sweeping **every** truncated key width $b'_{\rm key} \in \{0, \dots, 6\}$ (`Theorem B3`) attains its global optimum at $b'_{\rm key} = 4, K_{\max} = \mathbf{16}$ buckets — which **still suffers exact $\frac{3}{4} = 75.00\%$ deterministic interference** (`75.40%` uniform-hash)!
2. **Consolidation at $N \ge N_{\rm consolidate}^*$ (`Semantic Organ + 2 Residual Exceptions`):**
   - Exact thresholds: static $N_{\rm static}^* = 2 + \lfloor 40/10 \rfloor + 1 = \mathbf{7}$; damped ($c=3, a=1, b=1, \kappa=0$) $\theta_{\rm cons} = 8 \implies N_{\rm consolidate}^* = \mathbf{11}$ (and $\theta_{\rm decons} = 2 \implies N_{\rm decons}^* = \mathbf{3}$).
   - Consolidated width at $N = 64$: $H_{\rm sem+res}(2) = 40 + 2 \times 10 = \mathbf{60}$ **bits** $\le 128$ — freeing **`580` bits** (**`Fraction(32, 3) ≈ 10.67×` bit reduction, $> 5\times$**), leaving **`68` bits** of clean `FlatBitPool` headroom, and cutting retrieval error from **$\ge 75.00\%$** down to **EXACT `0.00%` (`64/64` exact recall)**!

---

## 4. `[Implementation Proposal]` Operator Blueprint (`EpisodicSemanticConsolidator`)

*Scope Note:* Layer 2A/2B operator blueprint directly upgrading `WM v5`'s `BilledEpisodicMemory` (`FlatBitPool`-billed `MemorySlot` table) without modifying any frozen Layer 1/2A module. Reference stdlib logic and falsification checks execute inside [`checks/episodic_semantic_consolidation.py`](../checks/episodic_semantic_consolidation.py).

### `EpisodicSemanticConsolidator` (`layer="L2A_Theorem"` + `L2B_Adaptive`, `op_id="L2A.episodic_semantic_consolidator"`)

- **Component 1 — Layer 2A Exact Consolidation & Hysteresis Gate (`Theorem A1`):** Tracks regular count $M_{\rm reg} = N - E$, bit rent $c$, damping $(a, b)$, `C27` compute delta $\Delta C_{\rm comp}$, and Axiom II synchronous outlet width $D_{\rm out}$ (`C03`). Authorizes Episodic $\to$ Semantic+Residual strictly iff $(c - b)M_{\rm reg} b_{\rm slot} > (c + a)H_{\rm sem} + \Delta C_{\rm comp}$ (staged over $\lceil M_{\rm reg} b_{\rm slot} / D_{\rm out} \rceil$ clean write ticks) and de-consolidates strictly iff $(c + a)M_{\rm reg} b_{\rm slot} < (c - b)H_{\rm sem} + \Delta C_{\rm comp}$.
- **Component 2 — Layer 2A Retrieval Interference Auditor (`Theorem B1–B3`):** Computes exact deterministic pigeonhole $[1 - K_{\rm cap}/N]_+$ and uniform-hash error $1 - \frac{K_{\rm cap}}{N}[1 - (1 - \frac{1}{K_{\rm cap}})^N]$ before `BilledEpisodicMemory` reaches `max_slots` / $B_{\rm cap}$, triggering proactive consolidation before collision collapse.
- **Component 3 — Layer 2B/3 Semantic Extractor + `D_res` Residual Exception Table:** Fits compact `int4_packed_bits` semantic organ $\hat f_{\rm sem}$, filters residual exceptions via exact stake gate $T_{\rm reuse} p_k w_k > c b_{\rm slot}$ (`CE-1`), retains surviving exceptions in `BilledEpisodicMemory.slots`, and executes atomic `FlatBitPool` swap verifying $H_{\rm sem} - H_{\rm evict} = B_{\rm new} - B_{\rm old}$ (`0` bit smuggling).
- **Verified Falsification Checks (Suite D):** (i) Exact hysteresis thresholds $N_{\rm consolidate}^*=11$, hold on $[4..10]$, de-consolidate at $N=3$, plus exact `C03` staging count $\lceil 90/32 \rceil = 3$ ticks; (ii) CE-1 per-exception `D_res` rescue (`24` bits, `32/32` exact recall); (iii) CE-2 proactive interference flag (`13/16`) + consolidation rescue (`60 <= 128` bits, `620` bits evicted, `64/64` exact recall).

---

## 5. `[Open / Unproved Boundary]` Honest Scope Separation

| Category | Exact Status & Boundary |
| :--- | :--- |
| **Proved Exact Finite Results** | Exact Axiom II conservation $H_{\rm in} - H_{\rm out} = H_{\rm sem+res}(E) - H_{\rm ep}(N)$; exact static/damped/`C27`-compute thresholds $N_{\rm static}^*, N_{\rm consolidate}^*, N_{\rm decons}^*$ and 3-zone hysteresis (Theorem A1); exact algebraic space–time duality with `C31` (Theorem A2); exact `Fraction` deterministic pigeonhole, conditional entropy, uniform-hash collision/occupancy, and finite-alphabet $V$ interference identities (Theorem B1–B2); hard-capacity optimal key-width truncation floor & `C11` non-dyadic bucket regression (Theorem B3); sharp counterexamples CE-1 (`D_res` rescue) and CE-2 (`10.67×` bit rescue, `0%` error). |
| **Open Boundary 1 — Unsupervised Discovery of Shortest $f_{\rm sem}$** | Theorem A prices consolidation **given** a proposed semantic organ $f_{\rm sem}$ of width $H_{\rm sem}$ and empirical exception set $\mathcal E$; searching for an optimal compact $f_{\rm sem}$ from raw noisy episodic streams remains bounded by `C27` ($\mathcal V_\tau$ compute), `C28` (higher-order sample complexity), and Kolmogorov uncomputability in general. |
| **Open Boundary 2 — Continuous Softmax Attention Crosstalk** | Theorem B proves exact interference for discrete capacity-1 hash/key buckets ($K$ buckets, key width $b'_{\rm key}$); continuous high-dimensional softmax attention in $\mathbb R^d$ exhibits smooth superposition/dot-product crosstalk governed by temperature and Johnson–Lindenstrauss geometry rather than hard discrete bucket collisions. |
| **Open Boundary 3 — Unseen Rare-Exception Stakes & Distribution Shift** | The per-exception `D_res` criterion $T_{\rm reuse} p_k w_k > c b_{\rm slot}$ requires known or conservatively bounded future query rates $p_k$ and stakes $w_k$; an unseen future high-stakes exception whose episode was never visited (or earlier evicted under shift) cannot be certified from past receipts alone (`C06`, `C26`). |
| **Open Boundary 4 — Synchronous Outlet-Width Bottlenecks (`C03`)** | Evicting $(N - E)b_{\rm slot}$ bits requires $\lceil (N - E)b_{\rm slot} / D_{\rm out} \rceil$ clean ticks within clean bath horizon $N_b$; sudden massive evictions exceeding remaining bath slack $b_t$ trigger `C26` bath-exhaustion constraints unless staged proactively. |

---

## 6. Cold Verification Summary (`checks/episodic_semantic_consolidation.py`)

Running `python -I -B research/jepa/checks/episodic_semantic_consolidation.py` executes **`852` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, `EXIT=0`, `0` discrepancies):
- **Suite A1 (`466` checks):** Axiom II conservation & static $N_{\rm static}^*$ across $3\times 3\times 4$ grids; short-epoch damping lock ($c \le b$); exact 3-zone `LedgerJ` + `C27` hysteresis for $\Delta_{\rm op} \in \{-2, 0, +4\}$ ($\kappa=0$: $\theta_{\rm decons}=2, \theta_{\rm cons}=8, N_{\rm decons}^*=3, N_{\rm consolidate}^*=11$; $\Delta_{\rm op}=+4$: $\theta_{\rm decons}=\frac52, \theta_{\rm cons}=9, N_{\rm decons}^*=4, N_{\rm consolidate}^*=12$); linear attention-scan compute-driven consolidation ($N - E > 20$ even at $c = b$).
- **Suite A2 (`228` checks):** Exact algebraic isomorphism with `C31`'s spatial hysteresis ratios $[\frac{c-b}{c+a}, \frac{c+a}{c-b}]$ across rational parameter grids + `48/48` zero-shot unseen regular keys (`0` extra bits, `0` errors).
- **Suite B1 (`97` checks):** Exhaustive enumeration over **ALL $K^N$ hash maps** across `22` $(N, K)$ pairs (up to $4^6 = 4,096$ maps) and **ALL $K^N \times V^N$ finite-alphabet assignments** ($V \in \{2,3,4\}$) confirming exact `Fraction` equality for deterministic pigeonhole floor, conditional entropy floor, collision probability $1 - (1 - \frac1K)^{N-1}$, occupancy error $1 - \frac{K}{N}(1 - (1 - \frac1K)^N)$, finite-alphabet overwrite error, and $K=N$ penalty (`36.21%` at $N=K=32$).
- **Suite B2 (`32` checks):** Exhaustive key-width sweep under hard `B_cap` + `C11` non-dyadic uniform bucket regression (`K=2: 0`, `K=3: 1/6`, `K=4: 0`).
- **Suite C (`17` checks):** Exact `Fraction` CE-1 (`256` raw vs `416` pure semantic vs **`24`** semantic+residual at $T=128$, `32/32` exact recall) & CE-2 (`640` raw overflowing $B_{\rm cap}=128$, `13/16 = 81.25%` full-key / `3/4 = 75.00%` best truncated interference vs **`60` bits [`32/3 ≈ 10.67×`], `68` bits headroom, `0%` error on `64/64` keys**).
- **Suite D (`12` checks):** `EpisodicSemanticConsolidator` blueprint passing all hysteresis, `C03` staging (`3` ticks), CE-1 `D_res`, and CE-2 proactive consolidation falsification checks.
