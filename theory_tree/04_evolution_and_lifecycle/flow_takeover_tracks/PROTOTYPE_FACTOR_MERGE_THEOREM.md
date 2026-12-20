# Prototype-Indexed Flow Tree & Horizontal `FACTOR / MERGE` Theorem

- **Location:** `theory_tree/04_evolution_and_lifecycle/flow_takeover_tracks/PROTOTYPE_FACTOR_MERGE_THEOREM.md`
- **Grounding:** Axioms I-III (`META_THEORY.md`), `C25` Contraction Tube, `C29` Immutable Kernel, `C38` Zero Forgetting, `C42` Shadow Price, `C46` Tree DP vs. Arbitrary DAG NP-Hardness, Bryant (1986, ROBDD), Nevill-Manning & Witten (1997, Sequitur Grammar Compression).
- **1-to-1 Implementation:** `versions/v5.8/flow_takeover_tree.py` (`PrototypeEntry`, `factor_merge_prototypes`, `copy_on_write_detach`) verified by `FT7_factor_merge_and_cow`.

---

## 1. The Structural Gap in Pure Trees (Cross-Branch Duplication Bloat)

A strict flow tree $\mathcal{T}$ resolves `C46 CE-2`'s Strong NP-hardness by enabling exact $O(|\mathcal{T}|)$ bottom-up dynamic programming for vertical `SPLIT` and `COLLAPSE` moves. However, when the **same local physical law** appears at $m \ge 2$ distinct locations in $\mathcal{T}$ (e.g., 4 identical limbs of a quadruped, $m$ identical interacting objects across spatial slots, or a recurring contact sub-skill across distinct task branches), a strict tree must store $m$ independent copies costing $\sum_{i=1}^m B(u_i) = \Omega(m \cdot B(M^*))$ bits, causing linear memory bloat under `FlatBitPool` ($B_{\rm core}$).

---

## 2. Theorem 1 — Horizontal `FACTOR / MERGE` Criterion (Axiom III Pure-Bit Rule)

Let $U = \{u_1, \dots, u_m\} \subset \mathcal{T}$ ($m \ge 2$) be $m$ active nodes at distinct tree positions, and let $M^*$ be a candidate canonical prototype of resident size $B(M^*)$ equipped with cheap per-site gauge/coordinate transforms $g_i$ (e.g., spatial translation, index permutation, or low-rank adapter of size $b(g_i) \ll B(M^*)$). Define each site's causal predictive merge error on controlled future ports as
$$\varepsilon_{\rm merge}(u_i, M^*) \;:=\; \mathrm{TV}\!\big(P_{u_i}(\cdot\mid h, \mathrm{do}(a)),\; P_{M^* \circ g_i}(\cdot\mid h, \mathrm{do}(a))\big).$$

**Claim (Legal Horizontal Factoring).** Hoisting $M^*$ into a read-only prototype library (`OrganBank`) $\mathcal{L}$ and replacing every $u_i \in U$ with a thin reference $(\mathrm{ptr}(M^*), g_i)$ of size $b_{\rm ptr}(u_i) := \lceil\log_2(|\mathcal{L}|+1)\rceil + b(g_i)$ strictly wins Axiom III's ledger **if and only if**:
1. **Per-Site `C25` Contraction Safety:** Every site satisfies $\varepsilon_{\rm merge}(u_i, M^*)\,\Phi_\eta(H) \le \Delta_{\rm safe}$ (certified by `L2A` Ville e-process on fresh receipts); and
2. **Net Bit-Dividend Dominance:**
   $$B(M^*) + \sum_{i=1}^m \Big(\lceil\log_2(|\mathcal{L}|+1)\rceil + b(g_i) + N_{u_i}\,\varepsilon_{\rm merge}(u_i, M^*)\Big) \;<\; \sum_{i=1}^m B(u_i).$$

**Immediate Corollary (Linear Bloat Elimination).** When $B(u_i) = B(M^*)$ and $b(g_i) + N_{u_i}\varepsilon_{\rm merge} \ll B(M^*)$, factoring reduces memory from $m\,B(M^*)$ to $B(M^*) + O(m\log|\mathcal{L}|)$, yielding an immediate net saving of $\approx (m-1)\,B(M^*)$ bits returned to `FlatBitPool`.

---

## 3. Theorem 2 — Exact $O(|\mathcal{T}|)$ Tree DP Preservation (Avoiding `C46 CE-2` NP-Hardness)

**Why Merging Does Not Re-Introduce Arbitrary-DAG NP-Hardness:**
Once a prototype $M^*$ is committed as an **immutable** entry in the read-only dictionary $\mathcal{L}$, its resident cost $B(M^*)$ is paid **once at library level** (`Shared-Trunk` / `OrganBank` invariant). Every tree node $u_i$ referencing $M^*$ pays strictly its local thin-pointer + residual cost $b_{\rm ptr}(u_i)$ with **zero mutable coupling** between sibling/distant branches. Consequently:
- Disjoint subtrees in $\mathcal{T}$ remain **Cartesian-separable**;
- Bottom-up `optimize_dp()` retains **exact $O(|\mathcal{T}|)$ global optimality** (and $O(|\mathcal{T}|Q^2)$ under quantized hard-cap blocks);
- Candidate discovery for new duplicate clusters $U$ reduces to polynomial-time pairwise causal-distance clustering + single-pass inequality verification.

---

## 4. Theorem 3 — Copy-on-Write Detach (Zero-Forgetting Local Shift Immunity)

Suppose after factoring $m$ sites onto immutable prototype $M^* \in \mathcal{L}$, **one** site $u_j$ experiences a local regime shift (e.g., 1 damaged leg or local friction anomaly) detected by its `L2A` Residual Sentinel ($W_t^{(j)} \ge 1/\alpha$). Because $M^*$ is **write-locked** (`C29`/`C38`):
- Site $u_j$ executes **Copy-on-Write Detach**: it unbinds from $\mathrm{ptr}(M^*)$ (or attaches a local orthogonal residual $D_{\rm res}^{(j)}$) while allocating only $u_j$'s local delta bits inside `FlatBitPool`.
- All other $m-1$ healthy sites continue sharing $M^*$ with **exact `0.0` parameter drift and `0.0` forgetting**!

---

## 5. Complete 3-Move Grammar of Flow-Tree Evolution

| Move | Direction | Trigger | Mathematical Guarantee |
| :--- | :--- | :--- | :--- |
| **`SPLIT`** | Vertical (Down) | High residual error ($\mathcal{N}>0, \mathcal{C}>0$) | Controllability-gated Best-First Water-Filling (logarithmic depth balance) |
| **`COLLAPSE`** | Vertical (Up) | Small parent error + Dual-Gate Ville pass | Exact $O(|\mathcal{T}|)$ Tree DP + Hibernate-before-Apoptose (Whittle eviction) |
| **`FACTOR / MERGE`** | Horizontal (Across) | $m \ge 2$ distant nodes with small $\varepsilon_{\rm merge}$ | Saves $(m-1)B(M^*)$ bits; preserves $O(|\mathcal{T}|)$ DP; Copy-on-Write shift isolation |
