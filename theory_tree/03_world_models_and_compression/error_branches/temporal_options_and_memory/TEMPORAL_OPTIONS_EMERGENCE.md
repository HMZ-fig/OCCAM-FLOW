# Temporal Abstraction & Macro-Option Emergence Under Axioms I–III (`C32`)

- **Author:** XiaontOVO
- **AI Assistance:** Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex)
- **Status:** Foundational Theory Note (Wave 3 Track 1 · Candidate Canon Card `C32`)
- **Cold Verification Script:** [`research/jepa/checks/temporal_options_emergence.py`](../checks/temporal_options_emergence.py) (`python -I -B`, pure stdlib `fractions.Fraction`, `157` exact checks, `EXIT=0`)

---

## 0. Scope & Position in the Theory Tower

The finite-information program under Axioms I–III (`META_THEORY.md`) has formalized spatial/representational growth (`C14` `LedgerJ`, `C24` Causal Rate-Distortion), closed-loop imagination horizon tubes (`C25`), irreversibility barriers (`C26`), inference-compute-bounded ledgers (`C27`), and acquisition-cost amortization (`C30`), yet leaves the **temporal axis** of control un-derived: *when does an agent strictly reduce its finite-information lifecycle bill by compiling a recurring $L$-step primitive action sequence into a reusable Macro-Option organ, what is the optimal chunk length $L^*$, when does semi-Markov macro-imagination strictly extend the certified physical planning horizon beyond primitive 1-step imagination, and where does temporal chunking break catastrophically?*

| Dependency Card | Role Imported into `C32` |
| --- | --- |
| `C06` (`RestartSupermartingaleR`) | Anytime-valid Ville-safe sequential change/hazard detection for mid-option interruptibility |
| `C14` (`LedgerJ` / `SHARED_MEMORY`) | Exact rent $c$, write/evict damping $(a, b)$, and hysteresis gap for resident vs absent organs |
| `C25` (`IMAGINATION_AND_GOAL_DUALITY`) | Dobrushin contraction tube $\varepsilon\,\Phi_\eta(k)$ and exact stopping horizon $k^*(\varepsilon,\eta,\tilde\Delta)$ |
| `C26` (`IRREVERSIBILITY_BARRIER`) | Irreversibility hazard barrier triggering `beta_interrupt` before absorbing trap contact |
| `C27` (`COMPUTE_BOUNDED_LEDGER`) | Finite planning/inference compute price $\kappa$ transforming exponential search savings into `LedgerJ` credit |
| `C30` (`LEARNABILITY_AND_EXTRAPOLATION`) | Sunk acquisition/compilation cost $C_{\rm learn}$ breaking compile/evict symmetry |

Every claim below is strictly tagged as `[Exact Identity]`, `[Conditional Theorem]` (with all extra premises stated explicitly), `[Sharp Counterexample / Failure Boundary]`, or `[Implementation Proposal]`.

---

## 1. Formal Setup Under Axioms I–III

1. **Primitive Causal Port (Axiom I):** A finite discrete-time environment $W$ exposes finite state/observation interface $\mathcal{S}$ and finite primitive action alphabet $U$ of cardinality $|U| = A \ge 2$. Planning exhaustively (or evaluating a fixed fraction of a branching tree) over physical horizon $k \in \mathbb{Z}_{\ge 1}$ with primitive actions incurs branching compute $\kappa A^k$ per planning episode, where $\kappa > 0$ is the finite compute-to-ledger conversion rate from `C27`.
2. **Macro-Option Organ (Axiom III — Local Program & Accountable Edit):** A length-$L$ macro-option bank $\Omega$ ($L \in \mathbb{Z}_{\ge 2}$, $|\Omega| = M \ge 2$, with $L \mid k$ for clean horizon tiling) compiles recurring $L$-step local control programs $\omega = (\pi_\omega, \beta_\omega, L)$ into resident storage of bit-width $H_{\rm opt}(L) > 0$.
   - **Lifecycle Accountable Costs (`C14`, `C30`):** Over lifecycle horizon $T_{\rm ep} \ge 1$ episodes in which the option family is invoked at fraction $f \in [0, 1]$ of episodes ($n_{\rm use} = f T_{\rm ep}$):
     - Resident storage rent over the lifecycle: $c H_{\rm opt}(L)$ (`C14`).
     - One-time write damping on compilation (absent $\to$ resident): $a H_{\rm opt}(L)$ (`C14`), plus sunk learning/compilation cost $C_{\rm learn}(L) \ge 0$ (`C30`).
     - One-time eviction damping on deletion (resident $\to$ absent): $b H_{\rm opt}(L)$ (`C14`).
   - **Per-Episode Planning & Subgoal Trade-Off:** Replacing $k$-step primitive search ($A^k$) with $(k/L)$-step macro search ($M^{k/L}$) saves compute $\kappa(A^k - M^{k/L})$ per invocation, while constraining decisions to the coarse length-$L$ temporal grid incurs expected subgoal mismatch penalty $w\,\delta_{\rm sub}(L) \ge 0$ (weight $w > 0$). Define the **per-invocation net surplus**:
     $$\Delta S_{\rm net}(L) \;:=\; \kappa\bigl(A^k - M^{k/L}\bigr) - w\,\delta_{\rm sub}(L).$$

---

## 2. Theorem A — Compute-Aware Macro-Option Emergence & Optimal Length $L^*$

### Theorem A1 `[Conditional Theorem]` — Macro-Option Emergence, Eviction, & Hysteresis Law

**Added Premises:** Fixed planning horizon $k$ with $L \mid k$, constant per-episode reuse frequency $f \in [0, 1]$ over lifecycle $T_{\rm ep} > 0$, positive rent/damping parameters $c > 0$, $a, b \ge 0$, $C_{\rm learn}(L) \ge 0$, and $H_{\rm opt}(L) > 0$.

1. **Strict Infeasibility Boundary:** If $\Delta S_{\rm net}(L) \le 0$, then compiling $\omega$ strictly increases (or never improves) the lifecycle `LedgerJ` bill at **every** reuse frequency $f \in [0, 1]$; an absent option MUST remain rejected and a resident option with $c > b$ MUST be evicted.
2. **Exact Emergence & Eviction Thresholds:** Whenever $\Delta S_{\rm net}(L) > 0$:
   - From **absent**, compiling $\omega$ strictly lowers total lifecycle `LedgerJ` cost if and only if
     $$f \;>\; f_{\rm opt}^*(L) \;:=\; \frac{(c + a)\,H_{\rm opt}(L) + C_{\rm learn}(L)}{T_{\rm ep}\,\Delta S_{\rm net}(L)}.$$
   - From **resident** (where $a H_{\rm opt}(L)$ and $C_{\rm learn}(L)$ are sunk, and eviction saves rent $c H_{\rm opt}(L)$ minus eviction penalty $b H_{\rm opt}(L)$), evicting $\omega$ strictly lowers remaining `LedgerJ` cost if and only if
     $$f \;<\; f_{\rm evict}^*(L) \;:=\; \frac{(c - b)\,H_{\rm opt}(L)}{T_{\rm ep}\,\Delta S_{\rm net}(L)}.$$
3. **Exact Hysteresis Deadband `[Exact Identity]`:** Whenever $\Delta S_{\rm net}(L) > 0$, the compile-vs-evict separation is strictly positive whenever $a + b > 0$ or $C_{\rm learn}(L) > 0$:
   $$f_{\rm opt}^*(L) - f_{\rm evict}^*(L) \;=\; \frac{(a + b)\,H_{\rm opt}(L) + C_{\rm learn}(L)}{T_{\rm ep}\,\Delta S_{\rm net}(L)} \;>\; 0.$$
   For any $f \in [f_{\rm evict}^*(L), f_{\rm opt}^*(L)]$, an absent option stays absent and a resident option stays resident (preventing thrashing under non-stationary demand).
4. **Lock-In Boundary:** If $b \ge c$ and $\Delta S_{\rm net}(L) > 0$, then $f_{\rm evict}^*(L) \le 0$, so once compiled, the option is never evicted for any $f \ge 0$ unless task drift drives $\Delta S_{\rm net}(L) \le 0$.

**Proof.** Compare lifecycle `LedgerJ` bills relative to the primitive baseline ($J_{\rm prim} = T_{\rm ep} f\,\kappa A^k$ plus fixed non-option terms):
- Compiling from absent saves $f T_{\rm ep}\Delta S_{\rm net}(L)$ and pays $(c + a)H_{\rm opt}(L) + C_{\rm learn}(L)$, so $\Delta J_{\rm compile} = (c + a)H_{\rm opt}(L) + C_{\rm learn}(L) - f T_{\rm ep}\Delta S_{\rm net}(L) < 0 \iff f > f_{\rm opt}^*(L)$ when $\Delta S_{\rm net}(L) > 0$, and $\Delta J_{\rm compile} > 0$ for all $f \in [0, 1]$ when $\Delta S_{\rm net}(L) \le 0$.
- Evicting from resident forgoes $f T_{\rm ep}\Delta S_{\rm net}(L)$ and recovers $(c - b)H_{\rm opt}(L)$, so $\Delta J_{\rm evict} = f T_{\rm ep}\Delta S_{\rm net}(L) - (c - b)H_{\rm opt}(L) < 0 \iff f < f_{\rm evict}^*(L)$ when $\Delta S_{\rm net}(L) > 0$. Subtracting yields the exact hysteresis identity. $\square$

**Verified Canonical Witness (`temporal_options_emergence.py`):** At $k=12, A=M=2, L=3, H_{\rm opt}(3)=6, \kappa=\frac{1}{100}, w=1, \delta_{\rm sub}(3)=\frac{2}{3}, T_{\rm ep}=100, c=1, a=\frac{1}{2}, b=\frac{1}{2}, C_{\rm learn}=10$:
$$\Delta S_{\rm net}(3) = \frac{602}{15}, \quad f_{\rm opt}^*(3) = \frac{57}{12040} \approx 0.004734, \quad f_{\rm evict}^*(3) = \frac{9}{12040} \approx 0.000748, \quad \Delta f_{\rm hyst} = \frac{6}{1505}.$$
At midpoint $f_{\rm mid} = \frac{33}{12040} \in (f_{\rm evict}^*, f_{\rm opt}^*)$, compilation is strictly rejected from absent while retention is strictly maintained from resident.

### Theorem A2 `[Exact Identity + Conditional Theorem]` — Exact Corridor Mismatch & Optimal Chunk Length $L^*$

**Added Premises:** 1D discrete horizon corridor $\{0, 1, \dots, k\}$ with uniform random target $g \sim \mathrm{Unif}\{1, \dots, k\}$, coarse macro-option stopping grid $\mathcal{G}_L = \{0, L, 2L, \dots, k\}$ ($L \mid k$), linear option-bank storage $H_{\rm opt}(L) = h_0 L\,\mathbf{1}_{L > 1}$ ($h_0 > 0$), and effective amortized rent-per-invocation $c_{\rm eff} = \frac{(c+a) + C_{\rm learn}/H_{\rm opt}}{f T_{\rm ep}} > 0$ (or per-episode rent $c_{\rm eff} > 0$ at $C_{\rm learn} = 0, n_{\rm use} = 1$).

1. **Exact Subgoal Mismatch & Unreachability Identities `[Exact Identity]`:** Over $g \sim \mathrm{Unif}\{1, \dots, k\}$ with $L \mid k$, the expected nearest-grid L1 distance $\delta_{\rm sub}(L) := \mathbb{E}_g[\min_{z \in \mathcal{G}_L} |g - z|]$ and exact-hit miss rate $\delta_{\rm hit}(L) := \Pr_g[g \notin \mathcal{G}_L]$ satisfy:
   $$\delta_{\rm sub}(L) \;=\; \frac{\lfloor L^2 / 4 \rfloor}{L} \;=\; \begin{cases} L / 4 & \text{if } L \text{ is even,} \\ (L^2 - 1)/(4L) & \text{if } L \text{ is odd,} \end{cases} \qquad \delta_{\rm hit}(L) \;=\; \frac{L - 1}{L}.$$
2. **Strict Convexity & Optimal Divisor Bracketing `[Conditional Theorem]`:** The continuous total-cost upper surrogate
   $$F_{\rm cont}(L) \;:=\; \kappa M^{k/L} + \beta_{\rm eff} L, \qquad \beta_{\rm eff} \;:=\; \frac{w}{4} + c_{\rm eff} h_0 \;>\; 0,$$
   is **strictly convex** on $(0, \infty)$ with
   $$F''_{\rm cont}(L) \;=\; \kappa\,\frac{k \ln M}{L^4}\bigl(k \ln M + 2L\bigr)\,M^{k/L} \;>\; 0.$$
   Hence $F_{\rm cont}$ has a unique real minimizer $L^*_{\rm cont} > 0$ satisfying $M^{k/L^*_{\rm cont}} / (L^*_{\rm cont})^2 = \beta_{\rm eff}/(\kappa k \ln M)$, and the discrete optimum $L^* \in \mathcal{D}(k) = \{L : L \mid k\}$ of $J_{\rm pure}(L) = \kappa M^{k/L} + w\,\delta_{\rm sub}(L) + c_{\rm eff} h_0 L\,\mathbf{1}_{L > 1}$ avoids both primitive blowup ($L = 1$) and over-chunking ($L = k$) whenever $1 < L^*_{\rm cont} < k$ (bracketed by the divisors adjacent to $L^*_{\rm cont}$, up to the $O(1/(4L))$ odd-parity correction).

**Proof.** Partition $\{1, \dots, k\}$ into $k/L$ congruent blocks $\{mL+1, \dots, (m+1)L\}$. Within one block, distances to $\{mL, (m+1)L\}$ are $1, 2, \dots, r, r-1, \dots, 1, 0$ (sum $r^2 = L^2/4$) when $L = 2r$, and $1, \dots, r, r, \dots, 1, 0$ (sum $r(r+1) = (L^2-1)/4 = \lfloor L^2/4 \rfloor$) when $L = 2r+1$; dividing by $L$ gives $\delta_{\rm sub}(L)$ exactly. Exactly one element per block ($(m+1)L$) hits $\mathcal{G}_L$, giving $\delta_{\rm hit}(L) = (L-1)/L$. Differentiating $F_{\rm cont}(L)$ twice yields $F''_{\rm cont}(L) > 0$ for all $L > 0$. $\square$

**Verified Exact Cost Table ($k=12, A=M=2, \kappa=\frac{1}{100}, w=1, h_0=2, c_{\rm eff}=\frac{1}{10}$, `temporal_options_emergence.py`):**

| Chunk $L$ | Search $\kappa \cdot 2^{12/L}$ | Mismatch $w\,\delta_{\rm sub}(L)$ | Storage $c_{\rm eff} H_{\rm opt}(L)$ | Total $J_{\rm pure}(L)$ | Ratio vs $L^*=3$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (primitive) | `1024/25` (`40.96`) | `0` | `0` | `1024/25` (`40.9600`) | **`3072/107` (`28.71x`)** |
| `2` | `16/25` (`0.64`) | `1/2` (`0.50`) | `2/5` (`0.40`) | `77/50` (`1.5400`) | `1.079x` |
| **`3` ($L^*$)** | **`4/25` (`0.16`)** | **`2/3` (`0.6667`)** | **`3/5` (`0.60`)** | **`107/75` (`1.4267`)** | **`1.000x` (unique min)** |
| `4` | `2/25` (`0.08`) | `1` (`1.00`) | `4/5` (`0.80`) | `47/25` (`1.8800`) | `1.318x` |
| `6` | `1/25` (`0.04`) | `3/2` (`1.50`) | `6/5` (`1.20`) | `137/50` (`2.7400`) | `1.921x` |
| `12` (over-chunk) | `1/50` (`0.02`) | `3` (`3.00`) | `12/5` (`2.40`) | `271/50` (`5.4200`) | **`813/214` (`3.80x`)** |

Here $\beta_{\rm eff} = \frac{9}{20}$, $F'_{\rm cont}(2) < 0 < F'_{\rm cont}(3) \implies L^*_{\rm cont} \in (2, 3)$, cleanly bracketed by divisors $\{2, 3\}$ with unique global optimum $L^* = 3$.

---

## 3. Theorem B — Semi-Markov Contractive Imagination Tube (Extending `C25`)

Let $K$ be the true primitive closed-loop Markov kernel on finite latent support $\mathcal{S}_{\rm vis}$ with Dobrushin coefficient $\eta_{\rm prim} = \eta_{\rm TV}(K) \in [0, 1]$ and 1-step learned error $\varepsilon_{\rm prim} = \max_{s \in \mathcal{S}_{\rm vis}} \mathrm{TV}(K(\cdot\mid s), \widehat K(\cdot\mid s))$. Recall $\Phi_\eta(m) := \sum_{j=0}^{m-1} \eta^j = (1 - \eta^m)/(1 - \eta)$ for $\eta < 1$ (and $m$ for $\eta = 1$) and `C25`'s certified stopping horizon $k^*(\varepsilon, \eta, \tilde\Delta) := \sup\{m \ge 0 : \varepsilon\,\Phi_\eta(m) < \tilde\Delta\}$ (with $k^* = +\infty$ when $\varepsilon \le (1-\eta)\tilde\Delta$ and $\eta > 0$, or $\varepsilon < \tilde\Delta$ and $\eta = 0$).

### Part 1 `[Exact Identity]` — Exact Telescoping Invariance of Blind Chaining

Suppose a length-$L$ macro-option induces true $L$-step kernel $K_\omega = K^L$ with $\eta_{\rm macro} = \eta_{\rm prim}^L$, and the planner constructs its macro model by **blindly rolling out the primitive 1-step model $L$ times**: $\widehat K_{\rm blind} = \widehat K^L$, incurring tight compound error $\varepsilon_{\rm blind}(L) = \varepsilon_{\rm prim}\Phi_{\eta_{\rm prim}}(L)$. Then for **every** $m \ge 1$ and $\eta_{\rm prim} \in [0, 1]$:
$$\varepsilon_{\rm blind}(L)\,\Phi_{\eta_{\rm prim}^L}(m) \;=\; \varepsilon_{\rm prim}\,\Phi_{\eta_{\rm prim}}(L)\,\Phi_{\eta_{\rm prim}^L}(m) \;\equiv\; \varepsilon_{\rm prim}\,\Phi_{\eta_{\rm prim}}(mL).$$
Consequently, blind chaining $\widehat K^L$ yields **exact `0` extension** of the certified physical imagination horizon beyond primitive imagination.

**Proof.** For $\eta \in [0, 1)$, $\frac{1 - \eta^L}{1 - \eta} \cdot \frac{1 - (\eta^L)^m}{1 - \eta^L} = \frac{1 - \eta^{mL}}{1 - \eta} = \Phi_\eta(mL)$; for $\eta = 1$, $L \cdot m = mL$. $\square$

### Part 2 `[Conditional Theorem]` — Direct Macro-Jump Contractive Tube & Strict Horizon Extension

**Added Premises:** Support closure on $\mathcal{S}_{\rm vis}$ (`C25`), true macro-jump kernel $K_\omega$ of duration $L$ with Dobrushin coefficient $\eta_{\rm macro} = \eta_{\rm TV}(K_\omega) \in [0, 1]$, and a **directly learned** macro-jump predictor $\widehat K_\omega$ trained on $L$-step empirical transitions $(s_t, \omega, s_{t+L})$ with 1-macro-step TV error $\varepsilon_{\rm macro} := \max_{s \in \mathcal{S}_{\rm vis}} \mathrm{TV}(K_\omega(\cdot\mid s), \widehat K_\omega(\cdot\mid s))$.

1. **Semi-Markov Contractive Tube:** Starting from $\mu_0 = \widehat\nu_0$ on $\mathcal{S}_{\rm vis}$, after $m$ macro-steps ($k_{\rm phys} = mL$ physical ticks):
   $$\mathrm{TV}(\mu_{mL}, \widehat\nu_m) \;\le\; \varepsilon_{\rm macro}\,\Phi_{\eta_{\rm macro}}(m), \qquad k_{\rm phys}^* \;=\; L \cdot k^*(\varepsilon_{\rm macro}, \eta_{\rm macro}, \tilde\Delta).$$
2. **Strict Horizon-Tube & Asymptotic Ceiling Improvement:** Direct macro-jump learning strictly tightens the $mL$-step tube relative to primitive compounding whenever $\varepsilon_{\rm macro} < \varepsilon_{\rm prim}\Phi_{\eta_{\rm prim}}(L)$ (with $\eta_{\rm macro} \le \eta_{\rm prim}^L$), and strictly improves the infinite-horizon asymptotic error ceiling whenever
   $$\frac{\varepsilon_{\rm macro}}{1 - \eta_{\rm macro}} \;<\; \frac{\varepsilon_{\rm prim}}{1 - \eta_{\rm prim}} \qquad (\eta_{\rm prim}, \eta_{\rm macro} < 1).$$
   In particular, whenever $\varepsilon_{\rm macro} \le (1 - \eta_{\rm macro})\tilde\Delta < \frac{1 - \eta_{\rm macro}}{1 - \eta_{\rm prim}}\varepsilon_{\rm prim}$, direct macro learning causes a **finite-to-infinite horizon phase leap** ($k_{\rm prim}^* < \infty \to k_{\rm phys}^* = +\infty$). At $\eta_{\rm prim} = \eta_{\rm macro} = 1$ with $\varepsilon_{\rm macro} = \varepsilon_{\rm prim}$, direct macro prediction achieves exact **$L\times$ physical horizon extension** ($k_{\rm phys}^* = L \cdot k_{\rm prim}^*$).
3. **Bounded Variable-Duration Corollary:** If option duration $T_\omega \in [L_{\min}, L_{\max}]$ is random with jump-chain kernel $K_\omega(s' \mid s)$, the exact tube $\mathrm{TV}(\mu_{\tau_m}, \widehat\nu_m) \le \varepsilon_{\rm macro}\Phi_{\eta_{\rm macro}}(m)$ holds at every decision epoch $\tau_m = \sum_{j=1}^m T_{\omega_j}$, certifying minimum physical horizon $\ge L_{\min}\,k_{\rm macro}^*$ and expected horizon $\mathbb{E}[T_\omega]\,k_{\rm macro}^*$.

**Proof.** Apply `C25`'s triangle-plus-Dobrushin induction directly to $(\mu_{mL}, \widehat\nu_m)$ under $(K_\omega, \widehat K_\omega)$: $\mathrm{TV}(\mu_{mL}, \widehat\nu_m) \le \mathrm{TV}(\mu_{(m-1)L} K_\omega, \widehat\nu_{m-1} K_\omega) + \mathrm{TV}(\widehat\nu_{m-1} K_\omega, \widehat\nu_{m-1} \widehat K_\omega) \le \eta_{\rm macro}\mathrm{TV}(\mu_{(m-1)L}, \widehat\nu_{m-1}) + \varepsilon_{\rm macro}$, unrolling to $\varepsilon_{\rm macro}\Phi_{\eta_{\rm macro}}(m)$. Comparing $\varepsilon_{\rm macro}\Phi_{\eta_{\rm macro}}(m)$ against Part 1's identity $\varepsilon_{\rm prim}\Phi_{\eta_{\rm prim}}(L)\Phi_{\eta_{\rm prim}^L}(m)$ yields the strict dominance and ceiling inequalities immediately. $\square$

**Verified Exact Witnesses (`temporal_options_emergence.py`):** On `C25`'s 2-state chain $K = \bigl(\begin{smallmatrix}3/4 & 1/4\\ 1/4 & 3/4\end{smallmatrix}\bigr)$ ($\eta_{\rm prim} = \frac{1}{2}$), $\widehat K = \bigl(\begin{smallmatrix}13/20 & 7/20\\ 3/20 & 17/20\end{smallmatrix}\bigr)$ ($\varepsilon_{\rm prim} = \frac{1}{10}$), and $\tilde\Delta = \frac{7}{40}$ ($k_{\rm prim}^* = 2$):
- **Blind chaining ($L \in \{2, 3, 4\}$):** $\mathrm{TV}(\mu_{mL}, \widehat\mu_m^{\rm blind}) = \varepsilon_{\rm blind}(L)\Phi_{(1/2)^L}(m) = \frac{1}{10}\Phi_{1/2}(mL)$ holds with exact equality across all $m = 1, \dots, 6$ (`0` horizon extension).
- **Direct macro $L=3$ ($\eta_{\rm macro} = \frac{1}{8}$) — Finite-to-Infinite Leap:** $\widehat K_{\rm dir}^{(a)} = \bigl(\begin{smallmatrix}7/16 & 9/16\\ 5/16 & 11/16\end{smallmatrix}\bigr)$ gives $\varepsilon_{\rm macro}^{(a)} = \frac{1}{8} < \varepsilon_{\rm blind}(3) = \frac{7}{40}$ and ceiling $\frac{1}{7} < \frac{7}{40} \implies k_{\rm macro}^* = k_{\rm phys}^* = +\infty$ (verified tightly through $m = 10$, $30$ physical ticks).
- **Direct macro $L=3$ — Strict Finite Extension:** $\widehat K_{\rm dir}^{(b)} = \bigl(\begin{smallmatrix}161/400 & 239/400\\ 111/400 & 289/400\end{smallmatrix}\bigr)$ gives $\varepsilon_{\rm macro}^{(b)} = \frac{4}{25}$, $\mathrm{TV}_3 = \frac{4}{25} < \frac{7}{40}$, $\mathrm{TV}_6 = \frac{9}{50} > \frac{7}{40} \implies k_{\rm macro}^* = 1 \implies k_{\rm phys}^* = 3 > 2 = k_{\rm prim}^*$.
- **Non-contractive $\eta = 1$:** $\varepsilon_{\rm macro} = \varepsilon_{\rm prim} = \frac{1}{10}, \tilde\Delta = \frac{7}{20} \implies k_{\rm prim}^* = 3, k_{\rm phys}^* = 3L$ (exact $L\times$ scaling for $L \in \{2, 3, 4\}$), plus a general asymmetric 3-state contractive chain ($\eta_3 = \frac{1}{3}, \varepsilon_3 = \frac{1}{20}$) verified across 5 initial distributions for $m=1,\dots,6$.

---

## 4. Two Sharp Counterexamples & Failure Boundaries

### CE-1 `[Sharp Counterexample / Failure Boundary]` — Blind Open-Loop Macro-Option Hazard vs Layer 2A `beta_interrupt`

Consider a $L = 4$ corridor $0 \to 1 \to 2 \to 3 \to 4$ with a stochastic absorbing hazard at $s = 2$ (probability $p_{\rm haz} = \frac{1}{2}$, irreversible trap loss $L_{\rm haz} = 10$). At intermediate tick $t_{\rm cue} = 1$ ($s = 1$), a reliable warning cue fires iff the hazard is active (false-alarm rate under safe null $H_0$: $\alpha_{\rm null} = \frac{1}{10000}$), and an immediate safe detour costs $c_{\rm det} = \frac{1}{2}$ (avoiding the trap completely).

1. **Blind Open-Loop Failure ($\beta_\omega \equiv 0$):** Executing the length-$4$ macro-option without intermediate port checks commits blindly through $s = 2$, suffering expected loss $p_{\rm haz} L_{\rm haz} = 5$ and a **`100%` irreversible trap rate** on every active-hazard episode.
2. **Layer 2A Interruptible Cure (`beta_interrupt`):** Coupling intermediate observation monitoring with TWO Layer 2A gates:
   - **`IrreversibilityBarrierGate` (`C26`):** On cue arrival, posterior trap hazard $p_{\rm haz\mid cue} = 1 > c_{\rm det}/L_{\rm haz} = \frac{1}{20} \implies$ immediate abort to safe detour.
   - **Ville-Safe `RestartSupermartingaleR` (`C06`/`C30`):** Over horizon $H = 4$ with uniform restart weights $w_r = \frac{1}{4}$, alert level $\alpha_{\rm alert} = \frac{1}{20}$, and exact $H_0$-e-variable $e_{\rm lo} = \frac{19}{20}$, $e_{\rm hi} = \frac{1 - (1-\alpha_{\rm null})e_{\rm lo}}{\alpha_{\rm null}} = \frac{10019}{20}$ ($\mathbb{E}_{H_0}[E_t] \equiv 1$), exhaustive enumeration over all $2^4 = 16$ cue paths verifies $\mathbb{E}_{H_0}[R_t] = \frac{t+1}{4} \le 1$, anytime false-alarm probability $1 - (\frac{9999}{10000})^4 < \frac{1}{20}$, and immediate trip on the cue: $R_1 = \frac{1}{4}\cdot\frac{10019}{20} = \frac{10019}{80} = 125.2375 > 20 = 1/\alpha_{\rm alert}$.
   Expected loss drops from `5` to $p_{\rm haz} c_{\rm det} = \frac{1}{4}$ (**exact `20x` reduction**, `0%` trap rate).
3. **Exact Monitoring Break-Even Boundary `[Exact Identity]`:** When checking the port at each intermediate tick costs $c_{\rm mon} \ge 0$, interruptible execution strictly dominates blind open-loop execution iff
   $$p_{\rm haz}(L_{\rm haz} - c_{\rm det}) \;>\; \bigl[(1 - p_{\rm haz})(L - 1) + p_{\rm haz} t_{\rm cue}\bigr]\,c_{\rm mon} \;\iff\; c_{\rm mon} < c_{\rm mon}^* = \frac{19}{8},$$
   with cue-location-independent worst-case threshold ($t_{\rm cue} = L - 1$) $c_{\rm mon}^{\rm wc} = \frac{p_{\rm haz}(L_{\rm haz} - c_{\rm det})}{L - 1} = \frac{19}{12}$. Above $c_{\rm mon}^*$, blind execution is cheaper despite hazards.

### CE-2 `[Sharp Counterexample / Failure Boundary]` — Over-Chunking Reachability Loss & Hybrid Primitive Suffix Recovery

On the binary-port corridor ($k = 12, A = M = 2$, primitive actions `step +1` / `stay`), increasing pure macro-option length $L$ destroys reachability to intermediate goals off $\mathcal{G}_L$: exact unreachable fractions $\delta_{\rm hit}(L)$ are `0` ($L=1$), `1/2` ($L=2$), `2/3` ($L=3$), `3/4` ($L=4$), `5/6` ($L=6$), and **`11/12` (`91.67%`)** at $L = 12$ (causing the **`813/214 ≈ 3.80x`** cost blowup in Theorem A2).

**Exact Hybrid Cure (Macro Prefix + Primitive Terminal Suffix):** Allowing a forward primitive fine-tuning suffix of length $\le L - 1$ from the preceding coarse anchor $z = \lfloor g/L \rfloor L \in \mathcal{G}_L$ using the **same** binary port ($A = 2$) restores **`100%` reachability (`0` distance)** on all $12$ targets with search budget $M^{k/L} A^{L-1} = 2^{k/L + L - 1}$ (AM-GM optimum $L \approx \sqrt{k}$):
- At **$L^* = 3$**: search budget drops from `4096` to **`64`** (**exact `64x` compression** at `0` reachability loss), and exact total cost $J_{\rm hyb}(3) = \kappa \cdot 64 + c_{\rm eff}\cdot 6 = \frac{31}{25} = 1.24$ strictly beats BOTH pure macro-only ($\frac{107}{75} \approx 1.4267$) and primitive ($\frac{1024}{25} = 40.96$).
- At **$L = 12$ (over-chunking)**: hybrid search budget collapses back to $2^1 \cdot 2^{11} = 4096$, giving $J_{\rm hyb}(12) = \frac{1084}{25} = 43.36 > \frac{1024}{25} = 40.96$ (strictly worse than primitive!).

---

## 5. Quantifiable & Trainable Operator Blueprint `[Implementation Proposal]`

### `TemporalOptionChunkingGate` (Layer 2A Gate + Layer 2B Online Estimator)

- **Layer 2A Exact Pure-`Fraction` Core** (implemented & falsification-tested in `temporal_options_emergence.py`):
  - `decision_compile_or_keep(freq, resident, h_opt, search_save, delta_sub) -> {"COMPILE", "KEEP", "EVICT", "REJECT"}`: Enforces Theorem A1 (`Delta S_net <= 0` hard rejection/eviction, hysteresis band `[f_evict*, f_opt*]`, and `b >= c` lock-in awareness).
  - `select_optimal_length(k_hor, a_act, m_opt, c_eff, hybrid_suffix) -> (L*, J*)`: Exact discrete divisor minimizer across Theorem A2 pure and CE-2 hybrid macro+suffix regimes.
  - `macro_horizon(eps_macro, eta_macro, delta_tilde, l_len) -> (k_macro*, k_phys*)`: Enforces Theorem B certified physical imagination horizon and rejects blind-chained models failing $\hat\varepsilon_{\rm macro} < \hat\varepsilon_{\rm prim}\Phi_{\hat\eta_{\rm prim}}(L)$.
  - `check_interrupt(p_haz_post, c_det, loss_haz, r_martingale) -> bool`: Layer 2A `beta_interrupt` firing immediately whenever `p_haz_post * loss_haz > c_det` (`C26`) OR `r_martingale >= 1 / alpha_alert` (`C06`/`C30`).
- **Layer 2B Trainable / Online Estimators (for Latent MPC / MPPI Integration):**
  - Empirically track option invocation rate $\hat f_\omega$, direct $L$-step jump predictor $\widehat K_\omega$ trained on empirical tuples $(z_t, \omega, z_{t+L})$ with held-out TV/KL calibration error $\hat\varepsilon_{\rm macro}$ and empirical Dobrushin contraction $\hat\eta_{\rm macro}$ (`C25`), and online hazard e-values feeding `RestartSupermartingaleR` at intermediate ticks.
  - **Falsification Rule:** Disable/evict macro-option $\omega$ if (i) $\hat\varepsilon_{\rm macro} \ge \hat\varepsilon_{\rm prim}\Phi_{\hat\eta_{\rm prim}}(L)$ (fails to beat blind chaining), (ii) $\hat f_\omega < f_{\rm evict}^*(L)$, or (iii) unmonitored hazard cost violates CE-1 break-even.

---

## 6. Cold Verification Summary

Executed cold with zero external dependencies (`python -I -B`, Python `3.10.11`, pure stdlib `fractions.Fraction`):
```text
TEMPORAL_OPTIONS_EMERGENCE_CHECK=PASS A1=32 A2=22 B_blind=19 B_direct=44 CE1=17 CE2_be=10 BP=13 total=157
EXIT=0
```

---

## 7. Honest Proved-vs-Open Boundaries

| Status | Scope & Precise Boundary |
| --- | --- |
| **Proved (Exact)** | Theorem A1 emergence/eviction hysteresis & lock-in (`C14`/`C27`/`C30`); Theorem A2 exact 1D corridor mismatch $\lfloor L^2/4\rfloor/L$, surrogate strict convexity, and unique interior $L^*$; Theorem B blind-chaining invariance identity & direct macro-jump contractive tube (fixed-$L$ + bounded variable-$L$ jump-chain corollary); CE-1 `beta_interrupt` (`20x` hazard reduction, exhaustive Ville safety, monitoring break-even); CE-2 hybrid primitive-suffix `0`-loss recovery (`64x` search speedup, AM-GM $L \approx \sqrt{k}$). |
| **Open / Future Work** | (1) Automatic discovery of **bottleneck subgoal partitions** in high-dimensional continuous non-corridor state spaces (where $\delta_{\rm sub}(L)$ is topology-dependent rather than 1D uniform); (2) **Multi-level recursive option hierarchies** ($L_1 < L_2 < \dots < L_d$) balancing nested storage against exponentially deeper horizons; (3) **Off-support macro-jump generalization** (combining `C32` direct macro-jumps with `C30`'s symmetry-orbit extrapolation when options are invoked in unvisited states); (4) **Continuous-state empirical estimation of $\hat\eta_{\rm macro}$ and $\hat\varepsilon_{\rm macro}$** under partial observability (`C25`/`C28`). |
