# Unified 4-Way Act / Probe / Grow / Consolidate-Sleep Scheduler Under Axioms I–III (`C44`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) — **zero 4th axiom**. Unifies Theory Canon cards `C05`, `C14`, `C25`, `C26`, `C30`, `C33`, `C35`, `C36`, `C37`, and `C38` into one common-currency online arbitration law.
> **Cold Verification.** [`checks/joint_control_explore_grow_scheduler.py`](../checks/joint_control_explore_grow_scheduler.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive $2^T$ Ville enumeration + 4 independent exact finite-horizon Bellman DPs: **`1,827` exact checks, `0` discrepancies, `EXIT=0`**).

[Theory Canon](../../Meta/THEORY_CANON.md) · [`C05` Empowerment](CERTIFIED_EMPOWERMENT.md) · [`C14` Shared Memory](SHARED_MEMORY.md) · [`C25` Imagination](IMAGINATION_AND_GOAL_DUALITY.md) · [`C26` Irreversible Bridge](CONTINUOUS_IRREVERSIBLE_BRIDGE.md) · [`C30` Learnability](LEARNABILITY_AND_EXTRAPOLATION.md) · [`C33` Active Experiments](MULTISTEP_ACTIVE_EXPERIMENTS.md) · [`C35` Consolidation](EPISODIC_SEMANTIC_CONSOLIDATION.md) · [`C36` Event Port](DELAYED_CREDIT_AND_EVENT_PORT.md) · [`C37` Coupling Stability](MULTI_MODULE_STABILITY_CONSTRAINTS.md) · [`C38` Finite-Sample Constraints](HIGH_DIM_ESTIMATION_CONSTRAINTS.md)

---

## Position in the Theory Tower (Phase 1 Grand Theory Closure · Track P1-3 / `C44`)

| Unification Gap | Closest Existing Cards | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Joint online arbitration across `ACT`, `PROBE`, `GROW`, and `CONSOLIDATE/SLEEP`** | `C25`/`C26` (Control), `C05`/`C33` (Probing), `C14`/`C30`/`C38` (Growth), `C35`/`C36`/`C37` (Consolidation/Sleep) | Couple all four competing subsystem laws under ONE shared finite horizon $H$, clean bath $B_{\rm safe}$, `FlatBitPool` cap $B_{\rm core}$, shadow price $\lambda_t$, per-state sample count $n_{\min}$, and `RestartSupermartingaleR` wealth $W_t$. | Subsystem-local schedulers fail catastrophically across regimes (`CE-1`: premature `GROW` loses `70.5`; `CE-2`: every 1/2/3-way scheduler suffers `12.5–124.67` worst-regime regret), whereas unified `C44` forces an ordered 4-stage lifecycle (`PROBE -> GROW -> ACT -> SLEEP`), matches exact Bellman DP with **`0` regret on all 4 regimes**, and triggers immediate shift-interrupt recovery at $W_t \ge 1/\alpha$. |
| **Formal diagnosis of `w44b`'s premature over-growth trap** | `C14`, `C30`, `C38` | Model finite-sample overfitting risk $\mathrm{Loss}_{\rm var}(n) = d_{\rm eff}/(n+1)$ jointly with upfront `LedgerJ`+`C30` commitment bill $K_{\rm grow} = (c+a)\Delta H + C_{\rm learn}$ and eviction damping $b\Delta H$. | Un-gated greedy `GROW` at $n < n_{\min}^{\rm cert}$ (mirroring `w44b`'s `3.44M` bits on `4K` frames $= 860$ b/frame, $4{,}000 < N_{\rm refuse}$) burns `70.5` regret (`28.5` even with optimal late evict+regrow); strict discrete concavity yields a closed-form optimal stopping count $n^*(H)$ identical to exact finite-horizon Bellman DP (`720/720` states). |

---

## 0. Unified Axiom I–III State Vector & Explicitly Declared Premises

Under Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`), every competing operation consumes the **same** conserved physical resources: finite remaining ticks $H$, finite clean bath $B_{\rm safe} \le N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$ (`C01`/`C03`), finite `FlatBitPool` occupancy $U \le B_{\rm core}$ (`C03`/`C37`), and finite private-coin evidence $n_{\min}$ (`C05`/`C38`). No 4th axiom is introduced; we carry forward **only** the explicitly declared operational premises of `C25`/`C26`/`C30`/`C33`/`C35`/`C36`/`C37`/`C38`:

At decision tick $t$, the unified **Scheduler State** is the finite rational tuple
$$
\Xi_t \;=\; \big(H,\; B_{\rm safe},\; n_{\min},\; U,\; \lambda_t,\; p_{\rm ev},\; W_t,\; s_t,\; g_{\rm cap}\big),
$$
where:
- $H \in \mathbb{Z}_{\ge 1}$ is the remaining mission/decision horizon, and $B_{\rm safe} \in \mathbb{Z}_{\ge 0}$ is the remaining clean-bath safe-excursion write budget (`C01`/`C26`/`C33`).
- $n_{\min} \in \mathbb{Z}_{\ge 0}$ is the minimum per-state / per-arm private-coin sample count on verified support $\mathcal{B}$ (`C05`/`C38`), inducing finite-sample safety margins $(\Delta_{\rm RIPr}, \Delta_\varepsilon, \Delta_\eta)$, certified horizon $k^*_{\rm safe}(n_{\min}) = k^*(\widehat\varepsilon_{\rm safe}, \widehat\eta_{\rm safe}, \tilde\Delta)$, and mandatory growth-certification floor $n_{\min}^{\rm cert}$ (where $N > N_{\rm refuse}(K,\alpha) = 2\ln((2^K-2)/\alpha)$ and $B_{1/2}^{\rm safe} > 0$, `C38`).
- $U \in \{0, \dots, B_{\rm core}\}$ is `FlatBitPool` occupancy (ratio $U/B_{\rm core} \in [0, 1] \cap \mathbb{Q}$; episodic regular count $M_{\rm reg} = N_{\rm ep} - E$), with effective bit rent $c_{\rm eff}(\lambda_t) := c + \lambda_t$ driven by pool shadow price $\lambda_t \in \mathbb{Q}_{\ge 0}$ (`C14`/`C37`).
- $p_{\rm ev} \in [0, 1] \cap \mathbb{Q}$ is the empirical supra-threshold innovation rate on the event-triggered port (`C36`), paired with sub-threshold deadband $\theta_{\rm ev} > 0$, watchdog ceiling $T_{\max} \ge 1$, and private-coin audit probability $p_{\rm rand} \in [0, 1] \cap \mathbb{Q}$ (`C29`/`C37`).
- $W_t \in \mathbb{Q}_{\ge 0}$ is the $O(1)$-memory Ville-safe `RestartSupermartingaleR` alarm wealth (`C30`/`C34`: $A_t = (A_{t-1} + \pi_t)e_t^{\rm shift}$, $W_t = A_t + R_t$, testing stationarity at significance $\alpha \in (0, 1)$, threshold $1/\alpha$).
- $s_t \in \mathcal{S}_{\rm rev}$ is the current reversible-core state (safe return distance $d_{\rm back}(s_t \to \mathcal{S}_{\rm rev})$, home baseline rate $r_0 \in \mathbb{Q}_{\ge 0}$), and $g_{\rm cap} \in \{0, 1\}$ indicates whether the candidate capacity upgrade of width $\Delta H$ is already resident.

---

## 1. Common Currency & Exact 4-Way Decision Law (`[Exact Identity + Conditional Theorem]`)

### 1.1 `[Exact Identity]` Common-Currency Net Continuation Surpluses

By Axiom III (`Accountable Edits`), every feasible mode $\mathcal{O} \in \{\mathtt{ACT}, \mathtt{PROBE}, \mathtt{GROW}, \mathtt{SLEEP}\}$ is priced in **one homogeneous continuation currency**—net $H$-tick expected boundary-service surplus $\Delta J_H(\mathcal{O}; \Xi_t) := J_H(\mathcal{O}; \Xi_t) - J_H^{\rm base}(\Xi_t)$ above the zero-edit safe reactive baseline $J_H^{\rm base}(\Xi_t) = H r_0$ (uniform polling cost $R_0 := \gamma_{\rm bath} + \kappa C_{\rm run}$ and current pool rent $c_{\rm eff}(\lambda_t) U$):

1. **`ACT` — Certified Closed-Loop Exploitation / Imagination Planning (`C25` + `C26` + `C38`):**
   With certified imagination horizon $k^*_{\rm safe}(n_{\min})$ anchored by a terminal Value Critic (`C25`), per-tick marginal exploitation value rate $v_{\rm act}(k^*_{\rm safe}) \in \mathbb{Q}_{\ge 0}$ ($v_{\rm act}(0) = 0$), and `C26` irreversibility fee $\Phi_{\rm irrev} = (p_u - p_0)\bar\Omega_0^{\rm rev} + (1 - p_u)(\bar\Omega_0^{\rm rev} - \bar\Omega_u^{\rm rev})$ (amortized per-tick rate $\phi_{\rm irrev} := \Phi_{\rm irrev}/H$):
   $$
   \boxed{
   \Delta J_{\rm act}(\Xi_t)
   \;=\; H\,v_{\rm act}\!\big(k^*_{\rm safe}(n_{\min})\big) - \Phi_{\rm irrev}
   \;=\; H\Big(v_{\rm act}\!\big(k^*_{\rm safe}\big) - \phi_{\rm irrev}\Big),
   \qquad
   s_{\rm act}(n_{\min}) := v_{\rm act}\!\big(k^*_{\rm safe}(n_{\min})\big) - \phi_{\rm irrev}.}
   $$
2. **`PROBE` — Travel-Costed Multi-Step Active Causal Experiment (`C05` + `C33` + `C26`):**
   For excursion batch $m^*_{\rm safe} = \min(m^*_{\rm unconstrained}, M_{\rm safe})$ with $M_{\rm safe} = \lfloor(B_{\rm safe} - d_{\rm go} - d_{\rm back})/d_{\rm probe}\rfloor$ (`0` if $d_{\rm back} = \infty$), $D_{\rm trip} = d_{\rm go} + d_{\rm back}$, $H_{\rm rem}(m) = H - D_{\rm trip} - m d_{\rm probe}$, $K_{\rm trip} = D_{\rm trip} r_0 + C_{\rm trip}$, and $k_{\rm probe} = d_{\rm probe} r_0 + c_{\rm probe}$:
   $$
   \boxed{
   \Delta J_{\rm probe}(m^*_{\rm safe}; H)
   \;:=\; \Delta J_{\rm exc}(m^*_{\rm safe}; H)
   \;=\; (1 - p_m)\,H_{\rm rem}(m^*_{\rm safe})\,g_{\rm lab}(m^*_{\rm safe})
         - K_{\rm trip} - m^*_{\rm safe}\,k_{\rm probe}
         - p_m\,H_{\rm rem}(m^*_{\rm safe})\,(r_0 - r_\bot),}
   $$
   where $g_{\rm lab}$ captures both direct operational VOI (`C33`) and statistical sample-unlock value ($n_{\min} \mapsto n_{\min} + m$).
3. **`GROW` — Certified Capacity Commit / New Organ Growth (`C14` + `C30` + `C37` + `C38`):**
   Let $\Delta v_{\rm safe}(n_{\min}) := [\widehat{\Delta v}(n_{\min}) - \Delta_{\rm est}(n_{\min})]_+$ be the `C38` non-asymptotic lower-confidence marginal value rate (identically `0` whenever $n_{\min} < n_{\min}^{\rm cert}$). Under `C14`+`C30`+`C37` effective rent $c_{\rm eff}(\lambda_t) = c + \lambda_t$, write damping $a$, and optimization acquisition cost $C_{\rm learn}$:
   $$
   \boxed{
   \Delta J_{\rm grow}(n_{\min}, H; \lambda_t)
   \;=\; H\,\Delta v_{\rm safe}(n_{\min})\,\mathbf{1}\{n_{\min} \ge n_{\min}^{\rm cert}\}
         - \Big[\big(c + \lambda_t + a\big)\,\Delta H + C_{\rm learn}\Big].}
   $$
   *(Note: At unconstrained pool $\lambda_t = 0$, the upfront bill reduces verbatim to $[(c+a)\Delta H + C_{\rm learn}]$ as in `C14`/`C30`; when pool occupancy approaches $B_{\rm core}$, $\lambda_t$ rises monotonically to serialize cap allocation via `C37`.)*
4. **`CONSOLIDATE / SLEEP` — Episodic Compression (`C35`) + Private-Coin Event-Port Watchdog (`C36` + `C37`):**
   Combining `C35` regular-episode consolidation ($M_{\rm reg} = N_{\rm ep} - E$ slots of width $b_{\rm slot} \to$ semantic organ $H_{\rm sem}$ + $E$ preserved `D_res` exceptions, cap relief $\Delta\Psi_{\rm cap}$) with `C36`+`C37` event-triggered sleep at combined wake hazard $p_{\rm tot} := 1 - (1 - p_{\rm ev})(1 - p_{\rm rand})$ and exact renewal wake rate
   $$
   \boxed{
   p_{\rm wake}(p_{\rm ev}, p_{\rm rand}, T_{\max})
   \;=\; \begin{cases}
         \dfrac{p_{\rm tot}}{1 - (1 - p_{\rm tot})^{T_{\max}}}, & p_{\rm tot} > 0, \\[6pt]
         \dfrac{1}{T_{\max}}, & p_{\rm tot} = 0,
         \end{cases}
   \qquad \Big(p_{\rm rand}=0 \Rightarrow \text{`C36` } p_{\rm eff};\;\; p_{\rm ev}=0 \Rightarrow \text{`C37` } \tfrac{625}{2101}\Big),}
   $$
   gives the exact two-component saving functional:
   $$
   \boxed{
   \Delta J_{\rm sleep}(\lambda_t, p_{\rm ev}, p_{\rm rand}, T_{\max}; H)
   \;=\; \underbrace{\Big[\big(c_{\rm eff}(\lambda_t) - b\big)M_{\rm reg} b_{\rm slot} - \big(c_{\rm eff}(\lambda_t) + a\big)H_{\rm sem} - \Delta C_{\rm comp} + \Delta\Psi_{\rm cap}\Big]_+}_{\Delta J_{\rm cons}(\lambda_t)\;\;(\text{`C35`})}
         + \underbrace{H\,\Big[\big(1 - p_{\rm wake}\big)\big(\gamma_{\rm bath} + \kappa C_{\rm run} - w\,d_{\rm sub}\big) - \big(\kappa C_{\rm trig} + c_{\rm wd}\big)\Big]_+}_{\Delta J_{\rm evport}(p_{\rm ev}, p_{\rm rand}, T_{\max}; H)\;\;(\text{`C36`+`C37`})}.}
   $$


### 1.2 `[Conditional Theorem]` Layer 2A Hard Admissibility Gates & Unified 4-Way Arbitration Law

Define the **Layer 2A Admissible Action Set** $\mathcal{A}_{\rm adm}(\Xi_t) \subseteq \{\mathtt{ACT}, \mathtt{PROBE}, \mathtt{GROW}, \mathtt{SLEEP}\}$ enforcing every immutable Axiom I–III contract simultaneously:

| Mode $\mathcal{O}$ | Hard Layer 2A Admissibility Gate $\mathcal{G}_{\mathcal{O}}(\Xi_t)$ | Enforced Canon Contracts |
| :--- | :--- | :--- |
| **`ACT`** | $W_t < 1/\alpha \;\land\; k^*_{\rm safe}(n_{\min}) \ge 1 \;\land\; \Delta J_{\rm act} \ge 0$ (`C26` $\Delta g_1 \ge \Phi_{\rm irrev}$) | `C25`, `C26`, `C34`, `C38` |
| **`PROBE`** | $d_{\rm back}(s_{\rm lab}) < \infty \;\land\; M_{\rm safe} \ge 1 \;\land\; b_t \ge d_{\rm back}(s_t) \;\land\; p_m < p_{\rm crit}(m) := \frac{g_{\rm lab}(m)}{g_{\rm lab}(m)+r_0-r_\bot}$ | `C05`, `C08`, `C26`, `C33` |
| **`GROW`** | $W_t < 1/\alpha \;\land\; g_{\rm cap}=0 \;\land\; n_{\min} \ge n_{\min}^{\rm cert} \;\land\; U + \Delta H \le B_{\rm core} \;\land\; \Delta J_{\rm grow} > 0$ (serialized) | `C14`, `C30`, `C37`, `C38` |
| **`SLEEP`** | $W_t < 1/\alpha \;\land\; \Big[\Delta J_{\rm cons} > 0 \;\lor\; \big((T_{\max}-1)\theta_{\rm ev} \le (1-\widehat\eta_{\rm safe})\tilde\Delta - \widehat\varepsilon_{\rm safe} \;\land\; p_{\rm rand} > 0 \;\land\; \Delta J_{\rm evport} > 0\big)\Big]$ | `C29`, `C35`, `C36`, `C37` |

**Unified 4-Way Tick Decision Law:** At every tick $t$, select
$$
\boxed{
\mathcal{O}^*(\Xi_t) \;=\;
\begin{cases}
 \mathtt{PROBE} + \mathtt{D\_res}\text{ Soft-Adaptation} \quad (\text{or Safe Reactive Fallback if } \mathcal{G}_{\rm PROBE}\text{ fails}), & W_t \ge 1/\alpha, \\[6pt]
 \displaystyle\arg\max_{\mathcal{O} \in \mathcal{A}_{\rm adm}(\Xi_t)} \Delta J_H(\mathcal{O}; \Xi_t)
 \quad \big(\text{Axiom III tie-break: }\mathtt{ACT}\succ\mathtt{SLEEP}\succ\mathtt{PROBE}\succ\mathtt{GROW}\big), & W_t < 1/\alpha.
\end{cases}}
$$
*(Security Tax Identity: For every $T_{\max} \ge 2$, $p_{\rm ev} < 1$, and $p_{\rm rand} > 0$, $p_{\rm wake}(p_{\rm ev}, p_{\rm rand}, T_{\max}) > p_{\rm eff}(p_{\rm ev}, T_{\max}) \ge \frac{1}{T_{\max}}$ strictly—the exact `C37` Energy–Drift–Security premium paid to defeat phase-locked adversaries.)*

---

## 2. Theorem 1 — 4-Way Dominance, Universal 4-Stage Developmental Lifecycle & Shift-Interrupt

### 2.1 Theorem 1A `[Exact Identity + Conditional Theorem]` — Exact Partition of $(n_{\min}, H, U/B_{\rm core}, p_{\rm ev})$

*Extra Premises:* Stationary regime ($W_t < 1/\alpha$), clean bath supporting $M_{\rm safe} \ge 1$, safe probe risk $p_m < p_{\rm crit}(m)$, and `C37`-admissible sleep tuple $(T_{\max}, \theta_{\rm ev}, p_{\rm rand} > 0)$. Write $\tilde g_{\rm eff}(m) := (1-p_m)g_{\rm lab}(m) - p_m(r_0 - r_\bot)$, $s_{\rm act} := v_{\rm act}(k^*_{\rm safe}) - \phi_{\rm irrev}$, and $s_{\rm sleep}(p_{\rm ev}) := [(1-p_{\rm wake})(\gamma_{\rm bath}+\kappa C_{\rm run}-w d_{\rm sub})-(\kappa C_{\rm trig}+c_{\rm wd})]_+$. Then the four modes partition $(n_{\min}, H, U/B_{\rm core}, p_{\rm ev})$ across **exact closed-form rational boundaries**:

1. **Mandatory Premature-Growth Refusal Half-Space (`C38`):** For every $n_{\min} < n_{\min}^{\rm cert}$, $\Delta v_{\rm safe}(n_{\min}) = 0 \implies \Delta J_{\rm grow}(n_{\min}, H; \lambda_t) = -[(c+\lambda_t+a)\Delta H + C_{\rm learn}] < 0$ for **all** $H \ge 1$: `GROW` is unconditionally dominated and refused.
2. **Exact `GROW` vs. `ACT` Break-Even Horizon:** For $n_{\min} \ge n_{\min}^{\rm cert}$, $U + \Delta H \le B_{\rm core}$, and $\Delta v_{\rm safe} > s_{\rm act}$ (at baseline $s_{\rm act} = 0$, $\Delta v_{\rm safe} > 0$), `GROW` strictly dominates `ACT` **if and only if**
   $$
   \boxed{H \;>\; H_{\rm grow}^*(n_{\min}, \lambda_t) \;:=\; \frac{(c + \lambda_t + a)\,\Delta H + C_{\rm learn}}{\Delta v_{\rm safe}(n_{\min}) - s_{\rm act}} \in \mathbb{Q}_{>0}.}
   $$
3. **Exact `PROBE` vs. `ACT` Break-Even Horizon (Anti-Eternal-Probing Cutoff):** For $\tilde g_{\rm eff}(m^*_{\rm safe}) > s_{\rm act}$, `PROBE` strictly dominates `ACT` **if and only if**
   $$
   \boxed{H \;>\; H_{\rm probe}^*(m^*_{\rm safe}) \;:=\; \frac{K_{\rm trip} + m^*_{\rm safe} k_{\rm probe} + (D_{\rm trip} + m^*_{\rm safe} d_{\rm probe})\,\tilde g_{\rm eff}(m^*_{\rm safe})}{\tilde g_{\rm eff}(m^*_{\rm safe}) - s_{\rm act}} \in \mathbb{Q}_{>0}.}
   $$
   As $H$ falls below $H_{\rm probe}^*$ (or as residual VOI $\tilde g_{\rm eff} \le s_{\rm act}$), `ACT` strictly overtakes `PROBE`.
4. **Exact `CONSOLIDATE / SLEEP` vs. `ACT` Dominance Surface (`C35` + `C36` + `C37`):**
   - *Pool-Shadow-Price Consolidation Trigger (`C35`/`C37`):* `CONSOLIDATE` strictly wins whenever $U + \Delta H > B_{\rm core}$ blocks needed `GROW` ($\lambda_t \uparrow$) OR $M_{\rm reg} > \theta_{\rm cons}(\lambda_t) := \frac{(c_{\rm eff}(\lambda_t)+a)H_{\rm sem}+\Delta C_{\rm comp}}{(c_{\rm eff}(\lambda_t)-b)b_{\rm slot}}$ with $\Delta J_{\rm cons}(\lambda_t) > H(s_{\rm act} - s_{\rm sleep})$.
   - *Security-Adjusted Event-Port Sleep Trigger (`C36`/`C37`):* Under $p_{\rm rand} > 0$ and the `C37` drift ceiling, `SLEEP` strictly dominates `ACT` **if and only if**
     $$
     \boxed{s_{\rm sleep}(p_{\rm ev}) > s_{\rm act} \;\Longleftrightarrow\; p_{\rm wake}(p_{\rm ev}, p_{\rm rand}, T_{\max}) \;<\; p_{\rm sleep}^*(s_{\rm act}) := 1 - \frac{\kappa C_{\rm trig} + c_{\rm wd} + s_{\rm act}}{\gamma_{\rm bath} + \kappa C_{\rm run} - w\,d_{\rm sub}}.}
     $$

*Proof.* Each inequality follows by exact rational subtraction of the linear-in-$H$ common-currency surpluses in §1.1 under the hard gates in §1.2, preserving Axiom III tie-breaking (`ACT` on exact equality). Verified across exact sign-flip sweeps in Suite 2 (`152` checks, `0` discrepancies): e.g., $H_{\rm grow}^* \in \{15, 20, 25\}$ for $\lambda_t \in \{0, \frac12, 1\}$, $H_{\rm probe}^* = 12$, $p_{\rm sleep}^*(\frac12) = \frac58$, and pool-consolidation crossover $\lambda_t^* = \frac{21}{16}$. $\square$

### 2.2 Theorem 1B `[Conditional Theorem]` — Universal 4-Stage Developmental Lifecycle

*Extra Premises:* Start a finite-capacity rational agent cold ($n_{\min}(0) = 0 < n_{\min}^{(k\ge 1)} \le n_{\min}^{\rm cert}$, $g_{\rm cap}(0) = 0$, $U(0) = 0$, stationary $W_t < 1/\alpha$, sufficient clean bath $B_{\rm safe}(0)$ and mission horizon $H_0 > H_{\rm life}^*$, with episodic buffer $M_{\rm reg}(t)$ accumulating during exploitation and/or innovation $p_{\rm ev}(t)$ falling after mastery).

Then **every** Layer-2A-sound rational agent **necessarily traverses an ordered 4-stage lifecycle** (skipping any stage either violates a hard Layer 2A gate or incurs strictly positive regret):

| Stage | State Condition | Mandatory Dominant Mode | Why Skipping Is Impossible / Suboptimal |
| :--- | :--- | :---: | :--- |
| **Stage 0** | $n_{\min} < n_{\min}^{\rm cert}$ (and $n_{\min} < n_{\min}^{(k\ge 1)}$) | **Safe `PROBE`** + **Refuse `GROW`** | `C38` forces $\Delta v_{\rm safe} = 0 \Rightarrow \Delta J_{\rm grow} < 0$ (and $k^*_{\rm safe} = 0$); un-gated early `GROW` burns `CE-1` variance + damping regret (`70.5`). |
| **Stage 1** | $n_{\min} \ge n_{\min}^{\rm cert}$, $g_{\rm cap} = 0$, $H > H_{\rm grow}^*$, $U+\Delta H \le B_{\rm core}$ | **Certified `GROW`** (serialized `C37`) | First certified tick with $\Delta J_{\rm grow} > 0$; delaying by $d \ge 1$ ticks forfeits $d\,\Delta v_{\rm safe} > 0$; `C37` enforces strict Lyapunov drop $\Delta\mathcal{L} < -\delta_{\min}$. |
| **Stage 2** | $g_{\rm cap} = 1$, $k^*_{\rm safe} \ge 1$, residual VOI $\to 0$, $p_{\rm wake} \ge p_{\rm sleep}^*$ | **Certified `ACT`** ($k^*_{\rm safe}$ + Value Critic) | Post-growth exploitation rate $v_{\rm act}(k^*_{\rm safe}) - \phi_{\rm irrev}$ dominates further probing ($H \le H_{\rm probe}^*$) and premature sleep. |
| **Stage 3** | $M_{\rm reg} > \theta_{\rm cons}(\lambda_t)$ ($\lambda_t \uparrow$) **OR** $p_{\rm wake} < p_{\rm sleep}^*$ | **`CONSOLIDATE / SLEEP`** (`C35`+`C36`+`C37`) | Compresses $M_{\rm reg}$ regular slots $\to H_{\rm sem} + E\,b_{\rm slot}$ (`D_res`, relieving `FlatBitPool` headroom for future growth) and extends `C03` clean-bath longevity to $N_b/p_{\rm wake}$ under `C37` ceiling + $p_{\rm rand} > 0$. |

### 2.3 Theorem 1C `[Exact Identity + Conditional Theorem]` — Exact Shift-Interrupt Theorem

*Extra Premises:* Physical-port receipts are audited by `C30`/`C34`'s $O(1)$-memory `RestartSupermartingaleR` $A_t = (A_{t-1} + \pi_t)e_t^{\rm shift}$, $W_t = A_t + R_t$ ($e_t^{\rm shift} = \frac{\eta_1}{\eta_0}$ on contradiction $D_t = 1$, $\frac{1-\eta_1}{1-\eta_0}$ on $D_t = 0$, and $1$ on silent sleep ticks), using private-coin watchdog $p_{\rm rand} > 0$ (`C29`/`C37`).

1. **Exact Anytime False-Interrupt Bound (`[Exact Identity]`):** Under stationary null $\mathcal{H}_0(\eta_0)$, $\mathbb{E}_{\mathcal{H}_0}[W_t \mid \mathcal{F}_{t-1}] \le W_{t-1}$ with exact equality $\mathbb{E}_{\mathcal{H}_0}[W_T] = 1$ (verified exhaustively across all $2^8 = 256$ histories in Suite 2!), enforcing $\sup_{P \in \mathcal{H}_0} P(\exists t \ge 1 : W_t \ge 1/\alpha) \le \alpha$ by Ville's inequality.
2. **Strict Invalidation of `SLEEP`, `ACT`, and Shared-Backbone `GROW` (`[Conditional Theorem]`):** At alarm $\tau_{\rm alarm} := \inf\{t : W_t \ge 1/\alpha\}$, the stationarity premise of prior samples is refuted, forcing $n_{\min}^{\rm post} \leftarrow 0$ and $\widehat\varepsilon_{\rm safe} \leftarrow 1$:
   - **`ACT` Invalidated (`C25`/`C30`):** $\widehat\varepsilon_{\rm safe} = 1 \ge \tilde\Delta \implies k^*_{\rm safe} = 0$ identically (`ACT` $\notin \mathcal{A}_{\rm adm}$).
   - **`SLEEP` Strictly Invalidated (`C37`):** $(T_{\max}-1)\theta_{\rm ev} \le (1-\widehat\eta_{\rm safe})\tilde\Delta - 1 < 0$ has **zero feasible solutions** for every $T_{\max} \ge 2$ (`SLEEP` $\notin \mathcal{A}_{\rm adm}$, forcing immediate wake $T_{\max} \leftarrow 1$).
   - **Shared `GROW` Invalidated (`C38`):** $n_{\min}^{\rm post} = 0 < n_{\min}^{\rm cert}$ blocks full `GROW`, and un-isolated gradient steps on converged resident weights incur `C38` Theorem B1 forgetting (`1/4 -> 11/4 = 11×` blowup verified in Suite 2).
   - **Unique Admissible Transition:** Immediately freeze resident `OrganBank` weights (`0` Task-1 drift), enter Stage-0 **safe `PROBE`** ($b_t \ge d_{\rm back}(s_t)$), and adapt via an **orthogonal `D_res` patch** until $n_{\min}^{\rm post}$ re-certifies Stage 1/2!
3. **Exact Bounded Interrupt Delay (`C34` + `C37`):** Regardless of prior honest duration $T_0 \ge 0$, under uniform $\pi_s = 1/T$ the alarm fires within at most $k_{\rm alarm}^* = \lceil \log_2(1/(\alpha \pi_{s^*})) / \log_2(\eta_1/\eta_0)\rceil$ audited contradictions (e.g., `2` awake ticks at $T=40, \alpha=\frac{1}{20}, \eta_0=\frac{1}{40}, \eta_1=\frac{39}{40}$: $W \ge \frac{1521}{40} = 38.025 \ge 20$), giving worst-case wall-clock delay $\le T_{\max} \cdot k_{\rm alarm}^*$ and catching phase-locked adversaries with probability $1 - (1 - p_{\rm rand})^{T_{\max}-1} > 0$ per cycle (`369/625 = 59.04%` at $p_{\rm rand}=\frac15, T_{\max}=5$ vs `0%` deterministic!). $\square$


---

## 3. Sharp Counterexamples (`[Sharp Counterexample / Failure Boundary]`)

### 3.1 CE-1 — Exact Finite-Horizon Diagnosis of `w44b`'s Premature Over-Growth Trap

**Finite-Horizon Rational Model (Axioms I–III + `C14` + `C30` + `C38`):** Starting from $n_0 = 1$ initial per-state sample over finite mission horizon $H \in \mathbb{Z}_{\ge 1}$:
- Safe baseline ($g=0$) earns $r_0 = 4$ per tick (`J_stay(H) = 4H`).
- Executing `1` tick of safe `PROBE` earns $r_{\rm probe} = 2$ (net probe opportunity cost $k_{\rm probe} = r_0 - r_{\rm probe} = 2$) and increments $n \mapsto n + 1$.
- Growing a full-capacity organ ($\Delta H = 12$ bits, rent $c = \frac12$, write damping $a = \frac12$, eviction damping $b = \frac12$, learning cost $C_{\rm learn} = 6$) pays upfront commitment bill $K_{\rm grow} = (c + a)\Delta H + C_{\rm learn} = \mathbf{18}$ (and irreversible eviction burn $b\Delta H = \mathbf{6}$ if later evicted), locking in finite-sample out-of-sample rate (`C38` quadratic estimation risk $\mathrm{Loss}_{\rm var}(n) = \frac{d_{\rm eff}}{n+1}$ with $d_{\rm eff} = \frac12 \Delta H = 6$, true asymptotic gain $\Delta v_{\rm true} = 2$):
  $$
  r_{\rm grown}(n) \;=\; r_0 + \Delta v_{\rm true} - \frac{d_{\rm eff}}{n + 1} \;=\; 6 - \frac{6}{n + 1}.
  $$

1. **`[Exact Identity]` Strictly Discretely Concave Delay Surplus & Conserved Stopping Invariant:** Probing $m \ge 0$ ticks ($n = n_0 + m$) then committing `GROW` for the remaining $H - m$ ticks yields exact net surplus above $H r_0$:
   $$
   \boxed{
   \Delta J_{\rm delay}(m; H)
   \;=\; (H - m)\!\left(\Delta v_{\rm true} - \frac{d_{\rm eff}}{n_0 + m + 1}\right) - m\,k_{\rm probe} - K_{\rm grow}
   \;=\; H\Delta v_{\rm true} + d_{\rm eff} - K_{\rm grow} - m(\Delta v_{\rm true} + k_{\rm probe}) - \frac{d_{\rm eff}(H + n_0 + 1)}{n_0 + m + 1}.}
   $$
   Its discrete second difference is **strictly negative everywhere**,
   $$
   \Delta^2_m \Delta J_{\rm delay}(m; H) \;=\; -\frac{2\,d_{\rm eff}\,(H + n_0 + 1)}{(n_0 + m)(n_0 + m + 1)(n_0 + m + 2)} \;<\; 0,
   $$
   and along every probing trajectory $(H_{\rm rem}, n) \mapsto (H_{\rm rem} - 1, n + 1)$ the quantity **$H_{\rm rem} + n + 1 = H_0 + n_0 + 1$ is strictly invariant**! Therefore, the 1-step `C44` stopping test ($\Delta J_{\rm delay}(m+1; H) \le \Delta J_{\rm delay}(m; H)$) achieves **exact global Bellman DP optimality** at the unique rational crossover:
   $$
   \boxed{
   (n_0 + m)(n_0 + m + 1) \;<\; \frac{d_{\rm eff}(H + n_0 + 1)}{\Delta v_{\rm true} + k_{\rm probe}}
   \quad\Longrightarrow\quad
   n^*(H) = \Theta\!\left(\sqrt{\frac{d_{\rm eff}\,H}{\Delta v_{\rm true} + k_{\rm probe}}}\right).}
   $$
   *(Verified exhaustively against an independent backward-induction finite-horizon Bellman DP across **all `720` states** $(H, n) \in \{1..45\} \times \{0..15\}$: **`1,440/1,440`** exact value & action matches, **`0` discrepancies**! Exact worthiness horizon crossover at $n_0 = 1$: $H = 29 \implies \max_m \Delta J = -\frac47 < 0$ [`ACT` wins], $H = 30 \implies \max_m \Delta J = +\frac47 > 0$ [`PROBE -> GROW` wins for all $H \ge 30$].)*

2. **Exact Separation at $H = 40, n_0 = 1$ (Optimal Stopping $m^* = 6 \implies n^* = 7$):**

| Policy at $H = 40, n_0 = 1$ | Commit $n$ | Net Surplus $\Delta J$ | Exact Total Return | Exact Regret vs. Bellman DP |
| :--- | :---: | ---: | ---: | ---: |
| **Premature Greedy `GROW` (un-gated, no rescue)** | $n = 1$ | **`-58`** | **`102`** | **`141/2 = 70.50`** (`-40.9%`!) |
| **Premature `GROW` + 2 Bad Ticks + Evict (`bΔH=6`) + Optimal Re-Grow** | $1 \to 7$ | **`-16`** | **`144`** (`< 160` base!) | **`57/2 = 28.50`** (sunk burn!) |
| **Safe Reactive Baseline (`ACT` only, $0$ growth)** | — | `0` | `160` | `25/2 = 12.50` |
| **Delayed `PROBE` $\to$ `GROW` at $n = 5$ ($m = 4$)** | $n = 5$ | `+10` | `170` | `5/2 = 2.50` |
| **`C44` Unified Scheduler ($m^* = 6 \implies n^* = 7$)** | **`n* = 7`** | **`+25/2 = +12.5`** | **`345/2 = 172.5`** | **`0` (Exact Bellman DP Match!)** |

3. **Exact `w44b` Diagnostic (`3.44M` Bits Grown on `4K` Frames):** In `w44b`, growing $\Delta H = 3{,}440{,}000$ bits on $N = 4{,}000$ frames places the system at capacity-to-sample ratio $\Delta H / N = \mathbf{860}$ **bits/frame** ($\Delta H \gg N$). Under `C38` Theorem A1, even a modest $12$-bit raw alphabet ($K = 4{,}096, \alpha = \frac{1}{20}$) enforces mandatory refusal floor $N_{\rm refuse}(4{,}096, \frac{1}{20}) = 2\ln((2^{4096}-2)\cdot 20) \approx \mathbf{5{,}684.24} > 4{,}000$, placing `w44b` simultaneously inside `C38`'s mandatory growth-refusal region ($N < N_{\rm refuse}$) AND CE-1's premature over-growth trap ($n \ll n^*$).

### 3.2 CE-2 — Myopic Scheduler Failure Matrix Across 4 Regimes vs. Exact Bellman DP

We evaluate **all 7 ablated/myopic schedulers** against **Unified 4-Way `C44`** and **4 independent exact `Fraction` finite-horizon Bellman DPs**:
- **Regime 1 (`Clean Growth`, `C14`/`C30`/`C38`, $H=40, n_0=1$):** CE-1 developmental growth MDP (high innovation, stationary).
- **Regime 2 (`Gated-Lab`, `C33`, $H=20, B_{\rm safe}=10$):** 2-step gated causal lab (`unlock -> probe -> return`, 1-step `RIPr = 0` at `Home`).
- **Regime 3 (`Low-Innovation + Pool/Bath Cap`, `C35`/`C36`/`C37`, $H=40, b_0=15, T_{\max}=5, p_{\rm ev}=\frac{1}{20}, p_{\rm rand}=\frac{1}{5}$):** Scarce clean bath ($b_0 = 15 < 40$) + unconsolidated episodic overflow rent (`1`/tick, `CONSOLIDATE` cost `4`) + `C37` private-coin sleep ($p_{\rm tot} = \frac{6}{25}$).
- **Regime 4 (`Mid-Episode Stealth Shift + R-Interrupt`, `C34`/`C37`/`C38`, $H=40, b_0=24, t_{\rm shift}=21$):** Ticks `1..20` stationary low-innovation Mode A; tick `21` stealth sub-threshold shift to Mode B ($p_{\rm ev,B} = 0$, audited ONLY via `C37` private-coin watchdog $p_{\rm rand}=\frac15$ or $\tau=4$; `RestartSupermartingaleR` crosses $W_t \ge 20$ on `2nd` awake contradiction, triggering `2`-tick safe `PROBE` + orthogonal `D_res` patch [cost `2`, `0` Mode-A forgetting] $\to$ Stage-2 `ACT`).

| Scheduler | R1: Clean Growth (`C14/30/38`) | R2: Gated Lab (`C33`) | R3: Low-Innov + Bath (`C35/36/37`) | R4: Mid-Shift + `R` (`C34/37/38`) | Worst-Regime Regret | Regimes Failed |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ACT`-only** (1-way) | `160` (`-12.5`) | `20` (`-14`) | **`30`** (`-94.6748`) | **`56`** (`-38.4626`) | **`94.6748`** | **4 / 4** |
| **`ACT+GROW` (no `PROBE`)** (2-way) | **`102`** (`-70.5`) | `20` (`-14`) | **`30`** (`-94.6748`) | **`56`** (`-38.4626`) | **`94.6748`** | **4 / 4** |
| **`PROBE`-greedy (no cutoff)** | **`80`** (`-92.5`) | **`0`** (`-34`) | **`0`** (`-124.6748`) | **`0`** (`-94.4626`) | **`124.6748`** | **4 / 4** |
| **`ACT+SLEEP` (no `R`, no `P`/`G`)** | `160` (`-12.5`) | `20` (`-14`) | `124.6748` (`0`) | **`47.3950`** (`-47.0676`) | **`47.0676`** | **3 / 4** |
| **`ACT+PROBE+GROW` (no `SLEEP`)** | `345/2` (`0`) | `34` (`0`) | **`30`** (`-94.6748`) | **`58`** (`-36.4626`) | **`94.6748`** | **2 / 4** |
| **`ACT+PROBE+SLEEP` (no `GROW`)** | **`160`** (`-12.5`) | `34` (`0`) | `124.6748` (`0`) | `94.4626` (`0`) | **`12.5000`** | **1 / 4** |
| **`C44` WITHOUT `R`-Interrupt** | `345/2` (`0`) | `34` (`0`) | `124.6748` (`0`) | **`47.3950`** (`-47.0676`) | **`47.0676`** | **1 / 4** |
| **`SLEEP` WITHOUT `C35` Consolidate** | — | — | **`93.6052`** (`-31.0696`) | — | **`31.0696`** | Fails R3 |
| **Unified 4-Way `C44` Scheduler** | **`345/2` (`172.5`)** | **`34`** | **`124.6748`** (exact $\mathbb{Q}$) | **`94.4626`** (exact $\mathbb{Q}$) | **`0.0000`** | **0 / 4** |
| **Exact Finite-Horizon Bellman DP** | **`345/2` (`172.5`)** | **`34`** | **`124.6748`** (exact $\mathbb{Q}$) | **`94.4626`** (exact $\mathbb{Q}$) | **`0.0000`** | Reference |

*(Exact `Fraction` values verified in `joint_control_explore_grow_scheduler.py`: R3 `C44 == DP == 412514398248375872299615840886160389115089848509160065497 / 3308722450212110699485634768279851414263248443603515625` $\approx 124.6748$, R3 `SLEEP_no_CONSOLIDATE` $\approx 93.6052$; R4 `C44 == DP == 67119724804883762255221580345288248 / 710542735760100185871124267578125` $\approx 94.4626$, R4 `ACT_SLEEP_no_R` $\approx 47.3950$. Against a phase-locked Regime-4 adversary attacking sleep ticks only, deterministic watchdog catch is `0%` vs `369/625 = 59.04%` per cycle and `> 93.1%` in 3 cycles under `C37` private-coin $p_{\rm rand} = \frac15$.)*
**Conclusion of CE-2:** Every single one of the 4 modes (`ACT`, `PROBE`, `GROW`, `CONSOLIDATE/SLEEP`) **plus** the `RestartSupermartingaleR` Shift-Interrupt is **strictly necessary**—removing ANY single element induces catastrophic regret on at least one Axiom I–III regime!


---

## 4. `[Implementation Proposal]` Phase 2 Minimal Blueprint (`CertifiedImaginationPlanner` & 4-Way Tick Arbiter)

*Scope Note:* This section is an **implementation proposal** translating `C44` into Phase 2's `OCCAM-FLOW v5` pure-stdlib Layer 2A architecture without touching any frozen Layer 1 file or `C29`'s Minimal Immutable Kernel $\mathcal{K}_{\min} = (K_{\rm port}, K_{\rm ledg}, K_{\rm ref})$. Reference exact `Fraction` code and 18 falsification tests execute directly inside [`checks/joint_control_explore_grow_scheduler.py`](../checks/joint_control_explore_grow_scheduler.py) (`Suite 5`).

### 4.1 Minimal Pure-Stdlib Layer 2A API Specification (`L2A_Theorem`, `mutable_online=False`)

```python
class FourWayTickArbiter:
    """Stateless exact Fraction arbiter unifying C05/C14/C25/C26/C30/C33/C35/C36/C37/C38."""
    @staticmethod
    def evaluate_modes(st: SchedulerState) -> dict[str, object]:
        # 1. Exact Shift-Interrupt check (Theorem 1C): if W_t >= 1/alpha, invalidate
        #    ACT/SLEEP/GROW, collapse k_safe -> 0, emit PROBE_DRES_INTERRUPT (if C33 safe).
        # 2. Enforce Layer 2A hard gates:
        #    - ACT:   k_safe >= 1 AND H*v_act - Phi_irrev >= 0 (C25/C26/C38)
        #    - PROBE: d_back < inf AND m_safe >= 1 AND b_safe >= d_back AND p_m < p_crit (C33)
        #    - GROW:  g_cap == 0 AND n_min >= n_min_cert AND U + dH <= B_core AND dJ > 0 (C37/C38)
        #    - SLEEP: C35 cons > 0 OR ((T_max-1)*theta_ev <= (1-eta)*delta - eps AND p_rand > 0) (C37)
        # 3. Return argmax admissible surplus with Axiom III tie-break ACT > SLEEP > PROBE > GROW.

class CertifiedImaginationPlanner:
    """Phase 2 OCCAM-FLOW v5 planner binding RestartSupermartingaleR + C25/C26 + FourWayTickArbiter."""
    def observe_receipt(self, contradiction: int, awake: bool = True) -> tuple[Fraction, bool]: ...
    def certify_act_plan(self, eps_safe, eta_safe, delta_tilde, delta_g1, phi_irrev,
                         sleep_t_max=1, theta_ev=Fraction(0)) -> dict[str, object]: ...
    def arbitrate_tick(self, st: SchedulerState) -> dict[str, object]: ...
    def reset_after_dres_adapt(self) -> None: ...
```

### 4.2 Mandatory Runtime Falsification Hooks (`OCCAM-FLOW v5` Layer 2A/2B Coupling)
- **`F1` (No-Premature-Growth Audit, `C38`):** Log `n_min`, `n_min_cert`, and `delta_v_safe` on every `GROW` proposal; assert **zero** commits with `n_min < n_min_cert` or `U + dH > B_core` (preventing `w44b` CE-1 over-growth).
- **`F2` (Dynamic Turnaround Audit, `C33`):** Assert `b_safe >= d_back(s_t)` before every outbound step and every probe in an active excursion; trigger `C08` Early Handback immediately on breach.
- **`F3` (Coupled Sleep–Horizon Audit, `C37`):** Recompute $\varepsilon_{\rm eff} = \min(1, \widehat\varepsilon_{\rm safe} + (T_{\max}-1)\theta_{\rm ev})$ and assert `p_rand > 0` before authorizing event-triggered sleep; tighten `k*_safe` online automatically.
- **`F4` (Shift-Interrupt & Zero-Forgetting Audit, Theorem 1C):** Upon `W_t >= 1/alpha`, assert immediate freeze of resident `int4` `OrganBank` weights (`0` Task-1 drift), immediate invalidation of `SLEEP`/`ACT`, and routing of post-shift samples exclusively to orthogonal `D_res`.
- **`F5` (Serialized Cap & Lyapunov Audit, `C37`):** Route all `GROW` and `CONSOLIDATE` commits through `GlobalCouplingLyapunovMonitor` so $\Delta\mathcal{L} < -\delta_{\min}$ holds on every pool mutation (`0` synchronous thrashing).

---

## 5. `[Open / External Boundary]` Honest Proved-vs-Open Boundaries

| Status | Claim / Domain | Precise Boundary & Limitations |
| :--- | :--- | :--- |
| **Proved (`Exact Identity`)** | Homogeneous 4-way net continuation surpluses ($\Delta J_{\rm act}, \Delta J_{\rm probe}, \Delta J_{\rm grow}, \Delta J_{\rm sleep}$), combined wake rate $p_{\rm wake}(p_{\rm ev}, p_{\rm rand}, T_{\max})$, security tax $p_{\rm wake} > p_{\rm eff}$, `CE-1` concave delay surplus & invariant $H_{\rm rem} + n + 1$, and exact martingale $\mathbb{E}_{\mathcal{H}_0}[W_T] = 1$. | Exact in `fractions.Fraction` under Axioms I–III + declared finite-horizon rational ledger/port parameters. |
| **Proved (`Conditional Theorem`)** | Theorem 1A exact rational phase boundaries ($H_{\rm grow}^*, H_{\rm probe}^*, \theta_{\rm cons}(\lambda_t), p_{\rm sleep}^*$); Theorem 1B universal 4-stage lifecycle (`Stage 0 -> 1 -> 2 -> 3`); Theorem 1C Shift-Interrupt invalidation of `SLEEP`/`ACT`/shared `GROW` + Ville bound $\le \alpha$ + bounded delay $\le T_{\max} k_{\rm alarm}^*$; exact global Bellman DP optimality on CE-1 (`720/720` states) and CE-2 (`4/4` regimes). | Requires explicitly declared premises: finite verified support $\mathcal{B}$, prospectively symbolized $K$-bin channels (`C26`/`C38`), monotone concave probe VOI (`C33`), known/bounded rational quadratic risk scaling (`CE-1`), and immutable `K_ref` private coins (`C29`). |
| **Open / External Boundary 1** | **Non-stationary / gradually drifting unknown shift rates $p_{{\rm shift}, t}$** | Theorem 1C handles abrupt shifts detected by `RestartSupermartingaleR` (`W_t >= 1/alpha`) and `C37` sub-threshold drift caps $(T_{\max}-1)\theta_{\rm ev}$; optimal Bayes-adaptive scheduling under *continuously drifting* non-stationary dynamics (without sharp changepoints) remains open beyond bounded dynamic regret. |
| **Open / External Boundary 2** | **Online estimation of true marginal value rates $(\Delta v_{\rm true}, g_{\rm lab}, v_{\rm act})$ from raw high-dimensional pixels** | `C44` proves optimal arbitration given conservative Layer 2A lower-confidence bounds (`C38`); tightening continuous-space estimation margins (`w44b`/`WM v5` neural critics & RKHS/Wasserstein bounds) without leaking adaptive symbolizer bias remains open (`C38` §4). |
| **Open / External Boundary 3** | **Simultaneous multi-organ / multi-lab combinatorial scheduling ($K_{\rm organs}, L_{\rm labs} \ge 2$)** | `C44` solves exact 4-way arbitration for a candidate organ + single-lab batched excursion serialized via `C37`; joint knapsack + orienteering scheduling across multiple interacting organs and distant labs is NP-hard in general (`C33` §6) and requires approximation ratios or primal-dual shadow-price relaxations. |
| **Open / External Boundary 4** | **Stochastic continuous-time horizon $H$ & multi-agent competitive scheduling (`C41`)** | Extending deterministic finite horizon $H$ to random termination times (survival hazard) replaces $H$ by effective geometric discount factor $(1-\gamma)^{-1}$, while strategic multi-agent competition over shared labs/public goods couples `C44` into `C41` Volunteer's Dilemma / coalition stability constraints. |

---

## 6. Cold Verification Summary (`checks/joint_control_explore_grow_scheduler.py`)

Executed cold with zero external libraries (`python -I -B`, pure Python stdlib `fractions.Fraction`):
```text
JOINT_CONTROL_EXPLORE_GROW_CHECK=PASS S1_common_currency_gates=115 S2_T1_dominance_lifecycle_shift=152 S3_CE1_premature_overgrowth_dp=1491 S4_CE2_four_regime_matrix_dp=51 S5_phase2_blueprint_falsification=18 total=1827
EXIT=0
```
- **`S1_common_currency_gates` (`115` checks):** Exact `C36`/`C37` wake-rate reductions (`625/2101`, `64/175`, `1/5`), strict private-coin security tax across `48` $(T_{\max}, p_{\rm ev}, p_{\rm rand})$ tuples, exact `C35` threshold $\theta_{\rm cons} = 8$, exact `C37` drift ceiling $\theta_{\max} = \frac{3}{320}$, and every hard Layer 2A gate rejection (`C38`, `C37`, `C33`, `C26`, `C25`).
- **`S2_T1_dominance_lifecycle_shift` (`152` checks):** Exact sign flips across $H_{\rm grow}^*(\lambda_t)$, $H_{\rm probe}^* = 12$, $p_{\rm sleep}^*(\frac12) = \frac58$, and pool shadow price $\lambda_t^* = \frac{21}{16}$; ordered 4-stage lifecycle `PROBE -> GROW -> ACT -> SLEEP`; exhaustive $2^8 = 256$-path exact Ville proof ($\mathbb{E}_{\mathcal{H}_0}[W_8] = 1$, $P_{\mathcal{H}_0}(\text{alarm}) \le \frac{1}{20}$); exact `W_t >= 20` invalidation of `SLEEP`/`ACT`/`GROW` & `k*_safe -> 0`; guaranteed `2`-awake-tick interrupt after arbitrary $T_0 \in \{0, 10, 25, 35\}$ honest ticks; and exact `0`-drift Mode-A preservation via frozen `OrganBank` + orthogonal `D_res` vs `11×` shared-backbone forgetting.
- **`S3_CE1_premature_overgrowth_dp` (`1,491` checks):** Closed-form delay identity & strict discrete concavity (`16` + `14`), **`1,440/1,440`** exact value & action matches between `C44`'s closed-form stopping rule and independent backward-induction Bellman DP over all $(H, n) \in \{1..45\} \times \{0..15\}$, exact horizon worthiness flip at $H_{\rm worth} = 30$ ($-\frac47 \to +\frac47$), exact $H=40$ regrets (`70.5` greedy, `28.5` evict-regrow vs `0` for `C44` at `345/2`), and exact `w44b` diagnostic (`860` bits/frame, `4,000 < 5,684.24`).
- **`S4_CE2_four_regime_matrix_dp` (`51` checks):** 4 independent exact `Fraction` finite-horizon Bellman DPs proving **`0` regret** for Unified 4-Way `C44` across all 4 regimes (`345/2`, `34`, `124.6748`, `94.4626`), catastrophic failure of every 1/2/3-way scheduler + `C44`-without-`R`-interrupt + `SLEEP`-without-`CONSOLIDATE`, and exact phase-locked liar catch (`0%` deterministic vs `369/625 = 59.04%`/cycle private-coin).
- **`S5_phase2_blueprint_falsification` (`18` checks):** End-to-end falsification of `CertifiedImaginationPlanner` and `FourWayTickArbiter` (`C37` coupled horizon tightening `+inf -> 1`, `C26` trap rejection, live `RestartSupermartingaleR` `10` honest + quiet-tick invariance + `2`-tick interrupt + `k*_safe -> 0` + post-`D_res` clean reset).
