# Multi-Module Coupling Constraints, Thrashing Impossibility & Global Lyapunov Budget Stability (`C37`)

- **Author:** XiaontOVO
- **AI Assistance:** Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex)
- **Status:** Foundational Systems-Constraint Note (Wave 4 Track 1 · Blind Spot A · Candidate Canon Card `C37`)
- **Cold Verification Script:** [`research/jepa/checks/multi_module_stability_constraints.py`](../checks/multi_module_stability_constraints.py) (`python -I -B`, pure stdlib `fractions.Fraction`, `391` exact checks, `EXIT=0`)

---

## 0. Scope, Systems Framing & Position in the Theory Tower

Cards `C01`–`C36` establish locally exact finite-information laws for individual subsystems—shared memory (`C14`), closed-loop imagination (`C25`), immutable reference coins (`C29`), temporal macro-options (`C32`), cross-modal symbol grounding (`C34`), episodic-to-semantic consolidation (`C35`), and event-triggered port scheduling (`C36`). Yet **local optimality of $K$ isolated modules does NOT imply global stability, convergence, or soundness** when those modules are coupled inside one finite-information agent sharing ONE hard `FlatBitPool` capacity cap $B_{\rm core}$ and ONE physical observation port.

Following a **constraint-and-invariant discipline** (focusing on necessary conservation laws, sharp instability counterexamples, and structural developmental direction rather than contrived closed-form world assumptions), this note proves:
1. Two exact cross-module failure mechanisms (**CE-1A/1B** pool/curl thrashing; **CE-2A/2B** event-triggered horizon collapse and phase-locked liar blindness);
2. Two exact global stability & coupling conservation laws (**Theorem 1** Global Joint Lyapunov Potential + Curl-Damping Bound; **Theorem 2** Coupled `C36`–`C25`–`C34` Error-Inflation Invariant + Energy–Drift–Security Trilemma); and
3. The mandatory **developmental architectural trend** and pure-`Fraction` Layer 2A `GlobalCouplingLyapunovMonitor` implied by these constraints.

| Coupled Canon Cards | Shared Physical / Information Bottleneck | Primary Cross-Module Failure Mode |
| --- | --- | --- |
| `C14` + `C32` + `C35` | Hard `FlatBitPool` cap $B_{\rm core}$ & joint state occupancy | Synchronous cap thrashing (`CE-1A`) & asymmetric curl cycling (`CE-1B`) |
| `C36` + `C25` | Sub-threshold drift budget during sleep ticks $(T_{\max}-1)\theta_{\rm ev}$ | Uncoupled `C25` hallucinates past decision margin (`CE-2A`) |
| `C36` + `C34` (+ `C29`) | Physical verification cadence vs private-coin audit rate | Phase-locked liar hides in sleep ticks with `0%` quarantine (`CE-2B`) |

---

## 1. Cross-Module Thrashing Counterexamples (`CE-1A` & `CE-1B`)

### CE-1A `[Sharp Counterexample / Failure Boundary]` — Synchronous Shared-`FlatBitPool` Cap Thrashing

Consider two locally exact `LedgerJ` (`C14`) modules—Module 1 (`C32` macro-option bank, $h_1 = 6$ bits, value density $v_1 = 3$) and Module 2 (`C35` semantic consolidation bank, $h_2 = 6$ bits, value density $v_2 = \frac{5}{2}$)—sharing ONE `FlatBitPool` of hard cap $B_{\rm core} = 8$ bits ($h_1 + h_2 = 12 > 8$, so at most one fits). Base rent is $c = 1$, overflow cap penalty is $\Psi_{\rm cap}(H) = \pi_{\rm cap}[H - B_{\rm core}]_+$ with $\pi_{\rm cap} = 4$, and both modules use **exact post-edit marginal cap pricing** $\Delta\Psi_{\rm cap}$ under **synchronous** updates:
- At $x^{(0)} = (0, 0)$ ($H = 0$): each module independently computes $\Delta\Psi_{\rm cap}(6) - \Delta\Psi_{\rm cap}(0) = 0$ and sees $v_i > c + a_i = \frac{3}{2}$ (at $a_i = b_i = \frac{1}{2}$). Both locally grow simultaneously $\implies x^{(1)} = (1, 1)$ ($H = 12 > 8$, cap overflow by $4$ bits).
- At $x^{(1)} = (1, 1)$: removing either module saves $\Delta\Psi_{\rm cap} = 16$ ($\frac{8}{3}$ per bit), raising effective eviction rent to $c + \frac{8}{3} = \frac{11}{3}$. Module 1 evicts iff $b_1 < \frac{11}{3} - 3 = \frac{2}{3}$; Module 2 evicts iff $b_2 < \frac{11}{3} - \frac{5}{2} = \frac{7}{6}$. At $b_1 = b_2 = \frac{1}{2}$, **both locally evict simultaneously** $\implies x^{(2)} = (0, 0)$.

**Verified Instability & Sharp Boundaries (`multi_module_stability_constraints.py`):**
1. **Infinite Period-2 Limit Cycle:** $(0,0) \leftrightarrow (1,1)$ repeats forever, violating the hard cap $B_{\rm core} = 8$ on **`50%`** of ticks and burning **`6` damping units/tick** indefinitely (`120` over 20 ticks).
2. **Sharp Asymmetric Damping Cure:** Raising Module 1's eviction damping to the exact rational threshold $b_1^* = c + \frac{\Psi_{\rm cap}(12)-\Psi_{\rm cap}(6)}{6} - v_1 = \frac{2}{3}$ (while $b_2 = \frac{1}{2}$) halts the cycle permanently at feasible optimum $(1, 0)$ on tick 2 (`0` edits forever after); at $b_1 = \frac{7}{12} < \frac{2}{3}$, thrashing persists forever.
3. **Serialized Coordinator Cure:** Serializing commits (Module 1 commits first, updating $H = 6$ before Module 2 evaluates $\Delta\Psi_{\rm cap} = 16$) converges in **1 single edit** $(0,0)\to(1,0)$ even at low damping $a_i = b_i = \frac{1}{2}$.

### CE-1B `[Sharp Counterexample / Failure Boundary]` — Asynchronous Non-Potential Curl Thrashing

Does strict serialization (1-module-at-a-time asynchronous updates) *alone* eliminate all cross-module thrashing? **NO.** Consider two modules (`C32` temporal option $x_1 \in \{0,1\}$, `C35` semantic consolidation $x_2 \in \{0,1\}$, $h_1 = h_2 = 6$) with asymmetric operational coupling:
$$V_1(x_1, x_2) = 24\,x_1 x_2 \quad\text{(options need consolidated states)}, \qquad V_2(x_1, x_2) = 24\,(1 - x_1) x_2 \quad\text{(consolidation needs primitive exploration)}.$$
The discrete cross-module mixed second differences are $\Delta_{12} V_1 := [V_1(1,1)-V_1(0,1)] - [V_1(1,0)-V_1(0,0)] = +24$ and $\Delta_{12} V_2 := [V_2(1,1)-V_2(1,0)] - [V_2(0,1)-V_2(0,0)] = -24$, giving **nonzero discrete curl** $\mathrm{Curl}_{12}(V) := \Delta_{12} V_1 - \Delta_{12} V_2 = 48 \neq 0$ (no scalar joint potential exists).

At $c_1 = c_2 = 2, a_i = b_i = 1$ (so $(a_i + b_i)h_i = 12 < 24$), strictly alternating single-module `LedgerJ` updates execute the **infinite period-4 limit cycle**:
$$(0, 0) \xrightarrow{\text{Mod 2 grows}} (0, 1) \xrightarrow{\text{Mod 1 grows}} (1, 1) \xrightarrow{\text{Mod 2 evicts}} (1, 0) \xrightarrow{\text{Mod 1 evicts}} (0, 0) \to \cdots$$
burning **`24` damping units per 4-tick cycle** (`144` over 24 ticks). Even just below the Theorem 1B boundary—at $(a_2 + b_2)h_2 = 23 < 24$ ($a_2 = \frac{1}{2}, b_2 = \frac{10}{3}, c_2 = \frac{41}{12}$)—the exact period-4 limit cycle persists forever!

---

## 2. Theorem 1 — Global Joint Lyapunov Potential, Curl-Damping & Timescale-Separation Stability

### Part 1 `[Exact Identity + Conditional Theorem]` — Potential-Coupled $K$-Module Global Lyapunov Convergence

**Added Premises:** $K$ finite-state `LedgerJ` modules $x = (x_1, \dots, x_K) \in \prod_{i=1}^K \mathcal{X}_i$ sharing ONE hard `FlatBitPool` cap $\mathcal{X}_{\rm feas} = \{x : \sum_{i=1}^K h_i(x_i) \le B_{\rm core}\}$ (or convex penalty $\Psi_{\rm cap}(\sum_i h_i(x_i))$), anchored to a **common scalar joint potential** $V_{\rm joint}(x)$ (i.e., vanishing pairwise discrete curl $\mathrm{Curl}_{ij} \equiv 0$), with strictly positive edit damping $\delta_{\min} := \min_{i,\,\Delta h \ne 0}(a_i\Delta h_{i,+} + b_i\Delta h_{i,-} + C_{{\rm learn}, i}\mathbf{1}_{\Delta h_{i,+}>0}) > 0$. Define the **Global Joint Lyapunov Potential**:
$$\mathcal{L}(x) \;:=\; \sum_{i=1}^K c_i h_i(x_i) - V_{\rm joint}(x) + \Psi_{\rm cap}\!\left(\sum_{i=1}^K h_i(x_i)\right).$$

1. **Exact Step-Decrease Identity `[Exact Identity]`:** Under **strictly serialized** (or strictly timescale-separated) single-module accountable commits $x \to x'$ (enforcing $x' \in \mathcal{X}_{\rm feas}$), a module-$i$ edit is accepted by `LedgerJ` iff
   $$\mathcal{L}(x') - \mathcal{L}(x) \;<\; -\Bigl(a_i\Delta h_{i,+} + b_i\Delta h_{i,-} + C_{{\rm learn}, i}\mathbf{1}_{\Delta h_{i,+}>0}\Bigr) \;\le\; -\delta_{\min} \;<\; 0.$$
2. **Global Thrashing Impossibility & Finite-Edit Bound `[Conditional Theorem]`:** Because $\mathcal{X}_{\rm feas}$ is finite, $\mathcal{L}_{\min} := \min_{x \in \mathcal{X}_{\rm feas}} \mathcal{L}(x) > -\infty$. Consequently, **every** serialized/timescale-separated trajectory halts at a feasible hysteresis equilibrium with **zero limit cycles** in at most
   $$N_{\rm edits} \;\le\; \left\lfloor \frac{\mathcal{L}(x^{(0)}) - \mathcal{L}_{\min}}{\delta_{\min}} \right\rfloor \;<\; \infty$$
   total module edits, regardless of the priority permutation.

**Proof.** Any single-module edit $x_i \to x'_i$ changes module $i$'s local `LedgerJ` objective by identically $\mathcal{L}(x') - \mathcal{L}(x)$ plus the one-time damping/acquisition bill $a_i\Delta h_{i,+} + b_i\Delta h_{i,-} + C_{{\rm learn},i}\mathbf{1}_{\Delta h_{i,+}>0}$. Summing $\mathcal{L}(x^{(t)}) - \mathcal{L}(x^{(t-1)}) < -\delta_{\min}$ over $N_{\rm edits}$ accepted edits yields $\mathcal{L}_{\min} \le \mathcal{L}(x^{(N_{\rm edits})}) \le \mathcal{L}(x^{(0)}) - N_{\rm edits}\,\delta_{\min}$. $\square$

**Verified Exhaustive Witness ($K=4, B_{\rm core}=14$):** With $h=(4,5,6,3), v=(5,4,3,2), c=1, a_i=b_i=\frac{1}{2}, C_{{\rm learn},i}=1$, and symmetric potential coupling $-6 x_0 x_3$ ($\delta_{\min}=\frac{3}{2}$, `14` feasible states), exhaustive verification across **all `24` timescale priority permutations $\times$ `14` feasible starts (`336` trajectories)** confirms `0` limit cycles, `0` cap violations, and strict adherence to $N_{\rm edits} \le \lfloor(\mathcal{L}_0 - \mathcal{L}_{\min})/\delta_{\min}\rfloor$. Crucially, while *every* ordering halts safely, **priority order selects which local equilibrium is reached under a hard cap**: value-density-first ordering `(0,1,2,3)` from `(0,0,0,0)` reaches $\mathcal{L} = -40$ vs `-30` under `(2,1,0,3)`.

### Part 2 `[Conditional Theorem]` — Exact Curl-vs-Damping Bound for Non-Potential Modules

**Added Premises:** Two binary modules $x \in \{0,1\}^2$ with potentially asymmetric payoffs $(V_1, V_2)$ ($\mathrm{Curl}_{12}(V) = \Delta_{12}V_1 - \Delta_{12}V_2 \ne 0$) executing strictly asynchronous single-module `LedgerJ` updates.

1. **Necessary Condition for Asynchronous Limit Cycles:** An alternating 4-cycle exists ONLY IF both modules simultaneously violate their damping margins:
   $$|\Delta_{12} V_1| \;>\; (a_1 + b_1)h_1 + C_{{\rm learn},1} \qquad \text{AND} \qquad |\Delta_{12} V_2| \;>\; (a_2 + b_2)h_2 + C_{{\rm learn},2}$$
   (with $\Delta_{12} V_1$ and $\Delta_{12} V_2$ of opposite sign), which implies $|\mathrm{Curl}_{12}(V)| > \sum_{i=1}^2[(a_i+b_i)h_i + C_{{\rm learn}, i}]$.
2. **Sufficient Damping-Absorption Condition:** If **either** module (in particular, the slow timescale tier) satisfies
   $$(a_i + b_i)h_i + C_{{\rm learn},i} \;\ge\; |\Delta_{12} V_i|,$$
   then **every asynchronous limit cycle is impossible**, and every trajectory reaches an exact fixed point in $\le 3$ edits.

**Proof.** Around any 4-cycle on $\{0,1\}^2$, each module $i$ must both grow at some $x_{-i}$ ($V_i(1, x_{-i})-V_i(0, x_{-i}) > (c_i+a_i)h_i + C_{{\rm learn},i}$) and evict at $1 - x_{-i}$ ($V_i(1, 1-x_{-i})-V_i(0, 1-x_{-i}) < (c_i-b_i)h_i$). Subtracting yields $|\Delta_{12} V_i| > (a_i+b_i)h_i + C_{{\rm learn},i}$ for BOTH $i \in \{1, 2\}$. $\square$

**Verified Sharpness (`multi_module_stability_constraints.py`):** On CE-1B ($|\Delta_{12} V_2| = 24$), $(a_2+b_2)h_2 = 23$ still cycles forever, whereas at exact equality $(a_2+b_2)h_2 = 24$, exhaustive verification over `5` damping splits $\times$ `41` rents $\times$ `4` starts (`820` trajectories) confirms **zero cycles** and exact convergence in $\le 3$ edits.

---

## 3. Port-Timing Coupling Constraints (`C36` $\leftrightarrow$ `C25` $\leftrightarrow$ `C34`)

### CE-2A & Theorem 2A `[Exact Identity + Conditional Theorem]` — `C36` $\to$ `C25` Coupled Error-Inflation & Conservation Inequality

**Added Premises:** Base world model $\widehat K$ with 1-step TV error $\varepsilon_0$ and Dobrushin contraction $\eta \in [0, 1)$ (`C25`), fed by a `C36` event-triggered port with sub-threshold deadband $\theta_{\rm ev} > 0$ and watchdog $T_{\max} \ge 1$ (allowing up to $T_{\max} - 1$ silent sleep ticks with undetected drift $\Delta_{\rm sleep} = (T_{\max}-1)\theta_{\rm ev}$).

1. **Two Exact Coupled Rollout Regimes:**
   - **Static-Kernel Stale Anchor (drift in initial state $\mu_0$ only):** $\mathrm{TV}(\mu_k, \widehat\mu_k) \le \eta^k (T_{\max}-1)\theta_{\rm ev} + \varepsilon_0\,\Phi_\eta(k)$.
   - **Drifting-Kernel Persistent Bias (sub-threshold transition drift during sleep):** Every rollout step inherits effective 1-step TV error
     $$\varepsilon_{\rm eff} \;=\; \min\!\bigl(1,\; \varepsilon_0 + (T_{\max} - 1)\theta_{\rm ev}\bigr), \qquad \mathrm{TV}(\mu_k, \widehat\mu_k) \;\le\; \varepsilon_{\rm eff}\,\Phi_\eta(k),$$
     strictly tightening `C25`'s certified stopping horizon to $k^*_{\rm coupled} = k^*(\varepsilon_{\rm eff}, \eta, \tilde\Delta) \le k^*(\varepsilon_0, \eta, \tilde\Delta)$.
2. **Exact Coupled Budget Conservation Inequality (`C36` $\leftrightarrow$ `C25`):** Preserving infinite certified imagination ($k^*_{\rm coupled} = +\infty$, $\eta \in (0,1)$) enforces the hard trade-off:
   $$(T_{\max} - 1)\,\theta_{\rm ev} \;\le\; (1 - \eta)\,\tilde\Delta - \varepsilon_0.$$

**Verified Witness (`C25` 2-State Chain):** With $K_0 = \bigl(\begin{smallmatrix}3/4 & 1/4\\ 1/4 & 3/4\end{smallmatrix}\bigr)$ ($\eta=\frac{1}{2}$), $\widehat K = \bigl(\begin{smallmatrix}7/10 & 3/10\\ 1/5 & 4/5\end{smallmatrix}\bigr)$ ($\varepsilon_0 = \frac{1}{20}$), and $\tilde\Delta = \frac{7}{40}$, uncoupled `C25` certifies $k^*_0 = +\infty$ (ceiling $\frac{1}{10} < \frac{7}{40}$). Enabling `C36` sleep ($T_{\max}=5, \theta_{\rm ev}=\frac{1}{40}$) lets 4 silent ticks drift $K_0 \to K_{\rm drift} = \bigl(\begin{smallmatrix}17/20 & 3/20\\ 7/20 & 13/20\end{smallmatrix}\bigr)$, attaining exact equality $\varepsilon_{\rm eff} = \frac{3}{20}$ and $\mathrm{TV}_k = \frac{3}{20}\Phi_{1/2}(k)$ ($k=1..6$): uncoupled `C25` violates the margin at $k=2$ ($\frac{9}{40} > \frac{7}{40}$) and suffers **`3x`** ceiling blowup ($\frac{3}{10}$), while coupled `C25`+`C36` halts safely at $k^*_{\rm coupled} = 1$. The conservation bound $(T_{\max}-1)\theta_{\rm ev} \le \frac{3}{80}$ is exact: at $T_{\max}=5$, $\theta_{\max} = \frac{3}{320}$ preserves $k^*_{\rm coupled} = +\infty$ while $\frac{3}{320} + 10^{-4}$ collapses it to finite (and at $\theta_{\rm ev}=\frac{1}{40}$, $T_{\max} = 2$ stays $+\infty$ while $T_{\max} = 3$ drops to $k^*_{\rm coupled} = 2$).

### CE-2B & Theorem 2B `[Sharp Counterexample + Exact Identity]` — `C36` $\to$ `C34` Liar Blindness & Exact Energy–Drift–Security Trilemma

Under `C34`, symbolic-port grounding (`RestartSupermartingale`) requires physical-port intervention receipts $Y_{\rm phys}$; during `C36` sleep ticks, no physical receipt arrives ($e_t^{\rm lie} = 1$).

1. **CE-2B (Watchdog-Phase-Locked Intermittent Liar):** Under a deterministic watchdog of period $T_{\max} = 5$, an adversary who is honest on every awake tick $t \equiv 0 \pmod 5$ and emits silent lies on every sleep tick $t \not\equiv 0 \pmod 5$ achieves **`(T_max - 1)/T_max = 4/5 = 80%`** undetected betrayal (`40/50` ticks) while keeping `C34`'s supermartingale $\le 1$ forever (**`0%` quarantine rate**). Even a non-phase-locked persistent liar needing $m_{\rm req}$ awake contradictions inflates worst-case physical quarantine delay linearly to $d_{\rm quar}^{\rm det} = T_{\max}\cdot m_{\rm req}$ (**`5x`** inflation: `5, 10, 15` ticks for $m_{\rm req} \in \{1, 2, 3\}$).
2. **Exact Energy–Drift–Security Conservation Trilemma `[Exact Identity]`:** Let $S \in \{1, \dots, T_{\max}\}$ be ANY random inter-wake interval obeying the hard `C25` drift-cap ceiling $S \le T_{\max}$ a.s. Then $\mathbb{E}[S] \le T_{\max}$ with equality **if and only if** $\Pr[S = T_{\max}] = 1$ (deterministic watchdog). Hence defeating a phase-locked `C34` liar ($\Pr[S < T_{\max}] > 0$ via `C29`'s immutable private coin `K_ref`) **strictly forces** a positive wake-energy premium:
   $$p_{\rm wake} \;=\; \frac{1}{\mathbb{E}[S]} \;>\; \frac{1}{T_{\max}} \qquad \Longleftrightarrow \qquad \Pr[S < T_{\max}] \;>\; 0.$$
   - **Operating Point 1 (Truncated-Bernoulli Private-Coin Watchdog, $p_{\rm rand} = \frac{1}{5}, T_{\max} = 5$):** Preserves the exact hard `C25` drift cap $4\theta_{\rm ev}$ AND catches the 4-sleep-tick phase-locked liar with probability $1 - (\frac{4}{5})^4 = \frac{369}{625}$ (`59.04%`) per cycle (`> 93.1%` in 3 cycles), paying the exact `C36` renewal wake rate $p_{\rm wake} = \frac{p_{\rm rand}}{1 - (1-p_{\rm rand})^5} = \frac{625}{2101}$ (exact overhead $\Delta p_{\rm wake} = \frac{1024}{10505} \approx +9.75\%$).
   - **Operating Point 2 (Block-Uniform Private-Coin Watchdog, $U_b \sim \mathrm{Unif}\{1..5\}$):** Preserves exact wake rate $\frac{1}{5}$ AND catches $\frac{4}{5}$ per block (`24/25 = 96%` in 2 blocks, `124/125 = 99.2%` in 3 blocks), at the exact cost of **doubling** the worst-case consecutive sleep gap to $2(T_{\max}-1) = 8$ (doubling `C25`'s drift cap!).

---

## 4. Developmental Architectural Trend & Layer 2A Operator Blueprint `[Implementation Proposal]`

Theorems 1 and 2 dictate three non-negotiable architectural trends for ANY self-organizing multi-module agent built under Axioms I–III:
1. **Strictly Ordered Timescale & Damping Hierarchy (`L2B.damping_spectrum_pool`):** Modules MUST stratify into strictly ordered update tiers—**Fast** (online control / `C36` triggers, low damping), **Medium** (`C32` temporal options / `C34` grounding gates), and **Slow** (`C35` semantic consolidation / world laws, high damping satisfying $(a_{\rm slow}+b_{\rm slow})h_{\rm slow} \ge |\Delta_{\rm curl}|$)—ranked by marginal value density so cap-constrained serialization converges to superior equilibria (`-40` vs `-30` in Theorem 1).
2. **Single Serialized Global Shadow-Price Coordinator (`FlatBitPool` Lock):** No two `FlatBitPool`-consuming modules may commit synchronously on stale occupancy; all edits serialize through one Layer 2A Lyapunov monitor checking hard cap $H_{\rm tot} \le B_{\rm core}$ and $\Delta\mathcal{L} < -\delta_{\min}$.
3. **Co-Adapted Port–Horizon–Security Budget (`C36` $\leftrightarrow$ `C25` $\leftrightarrow$ `C34`):** Event-trigger sleep $(T_{\max}, \theta_{\rm ev})$ and private-coin audit rate $p_{\rm rand}$ (`K_ref`) MUST be coupled to `C25`'s remaining error margin $(1-\eta)\tilde\Delta - \varepsilon_0$ and `C34`'s anti-liar detection budget.

### `GlobalCouplingLyapunovMonitor` (Layer 2A Pure-`Fraction` Blueprint)
Implemented and falsification-tested in `multi_module_stability_constraints.py`:
- `propose_serialized_edit(state, module_id, new_val, lyap_fn) -> (accepted, next_state, delta_L)`: Enforces hard `FlatBitPool` cap $H_{\rm tot} \le B_{\rm core}$ and strict Lyapunov step decrease $\Delta\mathcal{L} < -(a_i\Delta h_+ + b_i\Delta h_- + C_{{\rm learn}, i})$.
- `audit_curl_damping(d12_v1, d12_v2, damp_1, damp_2) -> (is_potential, cycle_impossible, curl_mag)`: Computes exact discrete curl $\mathrm{Curl}_{12}$ and certifies asynchronous cycle impossibility whenever $\mathrm{Curl}_{12} = 0$ or $\max_i(\mathrm{damp}_i - |\Delta_{12}V_i|) \ge 0$.
- `audit_coupled_port_budget(eps0, eta, delta_tilde, theta_ev, t_max, p_rand, m_req) -> dict`: Returns exact $\varepsilon_{\rm eff}$, $k^*_{\rm uncoupled}$ vs $k^*_{\rm coupled}$, exact infinite-horizon threshold $\theta_{\rm ev}^{\max}$, exact renewal wake rate $p_{\rm wake}$, phase-lock safety flag (`p_rand > 0`), and worst-case deterministic quarantine delay $T_{\max} m_{\rm req}$.

---

## 5. Cold Verification Summary

Executed cold with zero external dependencies (`python -I -B`, Python `3.10.11`, pure stdlib `fractions.Fraction`):
```text
MULTI_MODULE_STABILITY_CHECK=PASS CE1A=3 CE1B=8 T1=337 CE2_T2=33 BP=10 total=391
EXIT=0
```
(`T1=337` exhaustively checks all `24` priority permutations $\times$ `14` feasible starts + priority equilibrium gap; `CE1B=8` includes `820` boundary trajectories spanning `5` splits $\times$ `41` rents $\times$ `4` starts.)

---

## 6. Honest Proved-vs-Open Boundaries

| Status | Scope & Precise Boundary |
| --- | --- |
| **Proved (Exact)** | CE-1A synchronous cap thrashing & sharp asymmetric damping boundary ($b_1^* = 2/3$); CE-1B asynchronous non-potential curl cycle & razor-sharp threshold $(a_i+b_i)h_i \ge |\Delta_{12} V_i|$ (`23` cycles vs `24` zero cycles); Theorem 1 global $K$-module Lyapunov descent & finite-edit bound across all priority orderings; Theorem 2A exact `C36` $\to$ `C25` static-anchor and persistent-drift tubes + exact conservation inequality; Theorem 2B phase-locked liar blindness (`80%` undetected) & exact Energy–Drift–Security Trilemma ($p_{\rm wake} = 1/\mathbb{E}[S] > 1/T_{\max}$ iff $\Pr[S < T_{\max}] > 0$). |
| **Open / Future Work** | (1) **General $K \ge 3$ non-potential curl graphs** (characterizing tight cycle-free damping margins on arbitrary $K$-module signed directed interaction graphs beyond pairwise $\{0,1\}^2$ cycles); (2) **Non-stationary / exogenous demand shocks** (extending static Lyapunov bounds to dynamic regret / bounded switching rate under slowly drifting $V_t(x)$); (3) **Continuous primal-dual step-size stability** when shadow price $\lambda_t$ updates via noisy stochastic gradient ascent rather than exact discrete cap serialization; (4) **Online estimation of empirical cross-module curl $\widehat{\mathrm{Curl}}_{ij}$** during live neural training. |
