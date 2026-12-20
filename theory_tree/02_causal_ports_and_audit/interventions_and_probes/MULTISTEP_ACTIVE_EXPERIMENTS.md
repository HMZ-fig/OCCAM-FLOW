# Travel-Costed Multi-Step Active Causal Experiment Design Under Axioms I–III

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) and `C26` Relaxation (R-A) (reversible core + absorbing trap / clean-bath exhaustion); extends Theory Canon cards `C01`, `C05`, `C21`, `C26`, `C28`, and `C30`.
> **Cold Verification.** [`checks/multistep_active_experiments.py`](../checks/multistep_active_experiments.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive parameter grids + exact finite-horizon Bellman DP: `1,045` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Certified Empowerment (`C05`)](CERTIFIED_EMPOWERMENT.md) · [Switchback Probing (`C21`)](INDUCTION_AND_PARTIAL_REFUTE.md) · [Continuous Irreversible Bridge (`C26`)](CONTINUOUS_IRREVERSIBLE_BRIDGE.md) · [Sparse Higher-Order & Binding (`C28`)](SPARSE_HIGHER_ORDER_AND_BINDING.md) · [Learnability & Extrapolation (`C30`)](LEARNABILITY_AND_EXTRAPOLATION.md)

## Position in the Theory Tower (Wave 3 Track 2 / `C33`)

| Foundational Gap | Closest Existing Card | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **Stateful travel-costed causal probing & excursion batching** | `C05` ([`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md)), `C21` ([`INDUCTION_AND_PARTIAL_REFUTE.md`](INDUCTION_AND_PARTIAL_REFUTE.md)), `C28` ([`SPARSE_HIGHER_ORDER_AND_BINDING.md`](SPARSE_HIGHER_ORDER_AND_BINDING.md)), `C30` ([`LEARNABILITY_AND_EXTRAPOLATION.md`](LEARNABILITY_AND_EXTRAPOLATION.md)) | Lift stateless single-tick probing to a stateful reversible/semi-reversible graph where reaching probing site $s_{\rm lab}$ costs $d_{\rm go}$ outbound steps, $d_{\rm back}$ return steps, and `C26` irreversibility fee $\Phi_{\rm irrev}$. | Myopic 1-step VOI/RIPr stalls permanently at `0` bits on 2-step gated mechanisms (`20 vs 34` at $H=20$), while un-amortized $m=1$ travel burns net value (`-5`, `-6`); batching $m^* \ge 3$ probes amortizes $D_{\rm trip} = d_{\rm go} + d_{\rm back}$ via exact discrete concavity (`+5`, `+27/16`). |
| **Safe closed-loop Reach–Probe–Return budget** | `C01` ([`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms)), `C08` ([`FIRST_LOSS.md`](FIRST_LOSS.md)), `C26` ([`CONTINUOUS_IRREVERSIBLE_BRIDGE.md`](CONTINUOUS_IRREVERSIBLE_BRIDGE.md)) | Couple multi-step excursion length $d_{\rm go} + m d_{\rm probe} + d_{\rm back}$ directly to finite clean-bath / safe budget $B_{\rm safe}$ and absorbing one-way bridges ($d_{\rm back} = +\infty$). | Crossing a lucrative one-way bridge (`V=6`) incurs `80%` regret (`6 vs 30` at $H=20$), and ignoring the dynamic turnaround invariant $b_t \ge d_{\rm back}(s_t)$ traps 1 step from home (`-3/2 vs 23`); clamping $m^*_{\rm safe} = \min(m^*, M_{\rm safe})$ matches exact finite Bellman DP (`45/45`). |

---

## 0. Stateful Causal Experiment Graph (Axioms I–III + `C26` Relaxation R-A)

In `C05`, `C21`, and `C28`, active causal probes are priced statelessly at a fixed cut without state-transition latency. Under Axioms I–III and `C26` Relaxation (R-A), model a stateful environment as a finite rational graph $\mathcal{G} = (\mathcal{S}, \mathcal{U}, W, \mathcal{S}_{\rm rev}, \mathcal{S}_{\rm trap})$ over remaining decision horizon $H \in \mathbb{Z}_{\ge 1}$:

- **Reversible core $\mathcal{S}_{\rm rev}$ & home exploitation state $s_0 \in \mathcal{S}_{\rm rev}$:** Staying at $s_0$ with current knowledge earns baseline service rate $r_0 \in \mathbb{Q}_{\ge 0}$ per tick ($J_{\rm stay}(H) = H r_0$). Following `META_THEORY.md` §2.1 (`C02`/`C19`), acquiring transcript $T$ raises per-tick Bayes-optimal exploitation rate at $s_0$ by exact operational **Value of Information (VOI)**:
  $$
   \Delta v(T) := \mathbb{E}\!\left[\max_{a} \mathbb{E}[r(\Theta, a) \mid T]\right] - \max_{a} \mathbb{E}[r(\Theta, a)] \in \mathbb{Q}_{\ge 0},
  $$
  expressed in the same homogeneous units as $r_0$ (including certified bits when the boundary service is `C05` empowerment).
- **Distant probing site $s_{\rm lab} \in \mathcal{S}$:**
  - Outbound path $\gamma_{\rm go} : s_0 \leadsto s_{\rm lab}$ of length $d_{\rm go} \in \mathbb{Z}_{\ge 0}$ ticks (direct cost $C_{\rm go} \ge 0$), safe return path $\gamma_{\rm back} : s_{\rm lab} \leadsto s_0$ of length $d_{\rm back} \in \mathbb{Z}_{\ge 0} \cup \{+\infty\}$ (direct cost $C_{\rm back} \ge 0$). Write round-trip length and direct cost as
    $$
     D_{\rm trip} := d_{\rm go} + d_{\rm back}, \qquad C_{\rm trip} := C_{\rm go} + C_{\rm back}, \qquad K_{\rm trip} := D_{\rm trip}\,r_0 + C_{\rm trip}.
    $$
  - Each active private-coin probe at $s_{\rm lab}$ consumes $d_{\rm probe} \in \mathbb{Z}_{\ge 1}$ ticks and direct fee $c_{\rm probe} \in \mathbb{Q}_{\ge 0}$ ($k_{\rm probe} := d_{\rm probe}\,r_0 + c_{\rm probe}$). Issuing $m \in \{1, \dots, M_{\max}\}$ probes ($M_{\max} := \lfloor (H - D_{\rm trip})/d_{\rm probe} \rfloor$) before returning leaves $H_{\rm rem}(m) := H - D_{\rm trip} - m d_{\rm probe} \ge 0$ exploitation ticks at $s_0$ and produces cumulative per-tick VOI gain $g_{\rm lab}(m) := \Delta v(Y^{\rm lab}_{1:m})$ with $g_{\rm lab}(0) = 0$ and marginal increment $\Delta g(m) := g_{\rm lab}(m) - g_{\rm lab}(m-1) \ge 0$.
  - **Irreversibility hazard (`C26`):** An excursion of batch size $m$ may enter absorbing trap $\mathcal{S}_{\rm trap}$ (per-tick floor $r_\bot \le r_0$, $B_\lambda = 0$) with probability $p_m \in [0, 1] \cap \mathbb{Q}$, surviving to exploit for $H_{\rm rem}(m)$ ticks with probability $1 - p_m$.
- **Zero-travel local comparator at $s_0$:** Local probing ($d_{\rm go}=d_{\rm back}=0, p=0$) runs $m_{\rm loc}$ probes of duration $d_{\rm loc}$ and cost $c_{\rm loc}$ ($k_{\rm loc} := d_{\rm loc} r_0 + c_{\rm loc}$), earning gain $g_{\rm loc}(m_{\rm loc})$ and net surplus over staying:
  $$
   \Delta J_{\rm loc}(m_{\rm loc}; H) := (H - m_{\rm loc} d_{\rm loc})\,g_{\rm loc}(m_{\rm loc}) - m_{\rm loc}\,k_{\rm loc}.
  $$

---

## 1. Theorem A — Travel-Costed VOI Threshold & Optimal Excursion Batching

### 1.1 Exact Travel-VOI Decomposition & Critical Horizons

1. **[Exact Identity — Travel-Costed VOI + `C26` Irreversibility Decomposition]:** For any excursion $(s_{\rm lab}, m)$ with total expected return $J_{\rm exc}^{\rm irrev}(m; H) = (1 - p_m) H_{\rm rem}(m)(r_0 + g_{\rm lab}(m)) + p_m H_{\rm rem}(m) r_\bot - C_{\rm trip} - m c_{\rm probe}$, its net surplus over safe staying $J_{\rm stay}(H) = H r_0$ decomposes identically into
   $$
    \boxed{
    \Delta J_{\rm exc}(m; H) := J_{\rm exc}^{\rm irrev}(m; H) - H r_0
    = \underbrace{(1 - p_m)\,H_{\rm rem}(m)\,g_{\rm lab}(m)}_{\Delta V_{\rm info}(m, H)}
      \;-\; K_{\rm trip} \;-\; m\,k_{\rm probe}
      \;-\; \underbrace{p_m\,H_{\rm rem}(m)\,(r_0 - r_\bot)}_{\Phi_{\rm irrev}(m, H)}.}
   $$
   *(Scope Remark: If trap entry occurs at tick $t_{\rm fail} < D_{\rm trip} + m d_{\rm probe}$ and pays $r_\bot$ during the failed travel ticks, $(D_{\rm trip} + m d_{\rm probe} - t_{\rm fail}) r_\bot$ adds identically to $J_{\rm exc}^{\rm irrev}$; at the canonical `C26` trap floor $r_\bot = 0$, both coincide identically.)*

2. **[Conditional Theorem — Exact Travel-Costed VOI Inequality & Irreversibility Ceiling]:**
   - **Distant Excursion vs. Local Probe / Stay:** Traveling to $s_{\rm lab}$ for batch $m$ strictly dominates local batch $m_{\rm loc}$ (including $m_{\rm loc} = 0$, staying) **if and only if**
     $$
      \boxed{
      \Delta V_{\rm info}(m, H) - \Delta J_{\rm loc}(m_{\rm loc}; H)
      \;>\; K_{\rm trip} + m\,k_{\rm probe} + \Phi_{\rm irrev}(m, H).}
     $$
   - **Hard Irreversibility Ceiling (`Boundary / Impossibility`):** Define the effective per-tick net gain $\tilde{g}_{\rm eff}(m) := (1 - p_m)g_{\rm lab}(m) - p_m(r_0 - r_\bot)$. Whenever
     $$
      \boxed{p_m \;\ge\; p_{\rm crit}(m) := \frac{g_{\rm lab}(m)}{g_{\rm lab}(m) + r_0 - r_\bot} \in \mathbb{Q} \cap [0, 1],}
     $$
     $\tilde{g}_{\rm eff}(m) \le 0$ and **no finite horizon $H$ can ever make the excursion beat safe staying** ($\Delta J_{\rm exc}(m; H) < 0$ for all $H \ge D_{\rm trip} + m d_{\rm probe}$).
   - **Exact Break-Even Horizons:** For $p_m < p_{\rm crit}(m)$ ($\tilde{g}_{\rm eff}(m) > 0$), the excursion strictly beats staying iff
     $$
      \boxed{
      H \;>\; H_{\rm break}^{\rm irrev}(m) := D_{\rm trip} + m d_{\rm probe} + \frac{K_{\rm trip} + m k_{\rm probe}}{(1 - p_m)g_{\rm lab}(m) - p_m(r_0 - r_\bot)} \in \mathbb{Q}_{>0}}
     $$
     (simplifying at $p_m = 0$ to $H_{\rm break}(m) = D_{\rm trip} + m d_{\rm probe} + \frac{K_{\rm trip} + m k_{\rm probe}}{g_{\rm lab}(m)}$). For safe $p_m = 0$ and $g_{\rm lab}(m) > g_{\rm loc}(m_{\rm loc})$, the distant excursion strictly beats zero-travel local batch $m_{\rm loc}$ **if and only if**
     $$
      \boxed{
      H \;>\; H_{\rm beat}(m \mid m_{\rm loc})
      := \frac{K_{\rm trip} + m k_{\rm probe} - m_{\rm loc} k_{\rm loc} + (D_{\rm trip} + m d_{\rm probe})g_{\rm lab}(m) - m_{\rm loc} d_{\rm loc} g_{\rm loc}(m_{\rm loc})}{g_{\rm lab}(m) - g_{\rm loc}(m_{\rm loc})}.}
     $$

**Proof.** Expanding $H r_0 = (D_{\rm trip} + m d_{\rm probe} + H_{\rm rem}(m))r_0$ and subtracting from $J_{\rm exc}^{\rm irrev}$ gives $(1 - p_m)H_{\rm rem}g_{\rm lab} - p_m H_{\rm rem}(r_0 - r_\bot) - (D_{\rm trip} r_0 + C_{\rm trip}) - m(d_{\rm probe} r_0 + c_{\rm probe})$, proving (1). Rearranging $\Delta J_{\rm exc}(m; H) > \Delta J_{\rm loc}(m_{\rm loc}; H)$ yields the VOI inequality. Writing $\Delta J_{\rm exc}(m; H) = H_{\rm rem}(m)\tilde{g}_{\rm eff}(m) - (K_{\rm trip} + m k_{\rm probe})$ shows $\tilde{g}_{\rm eff}(m) \le 0 \iff p_m \ge p_{\rm crit}(m)$ forces $\Delta J_{\rm exc} < 0$ for every $H$ (since $K_{\rm trip} + m k_{\rm probe} > 0$), while $\tilde{g}_{\rm eff}(m) > 0$ isolates $H > H_{\rm break}^{\rm irrev}(m)$. Solving $\Delta J_{\rm exc}(m; H) > \Delta J_{\rm loc}(m_{\rm loc}; H)$ linearly in $H$ yields $H_{\rm beat}(m \mid m_{\rm loc})$. $\square$


### 1.2 Theorem A2 — Strict Discrete Concavity & Exact Optimal Excursion Batch Size $m^*$

**[Conditional Theorem]** *Premises:* Safe reversible excursion ($p_m = 0$) to $s_{\rm lab}$ with $M_{\max} := \lfloor (H - D_{\rm trip})/d_{\rm probe} \rfloor \ge 1$ and monotone non-decreasing, concave cumulative VOI $g_{\rm lab}(m)$ ($\Delta g(m) := g_{\rm lab}(m) - g_{\rm lab}(m-1) \ge 0$ and $\Delta g(m+1) \le \Delta g(m)$ for all $m \ge 1$).

1. **[Exact Identity — Discrete First & Second Differences]:** For every $m \in \{1, \dots, M_{\max}\}$, the exact marginal return of the $m$-th probe during the excursion is
   $$
    \boxed{
    \Delta_m J_{\rm exc}(m; H) := J_{\rm exc}(m; H) - J_{\rm exc}(m - 1; H)
    = \big(H - D_{\rm trip} - m d_{\rm probe}\big)\,\Delta g(m)
      - \Big[d_{\rm probe}\big(r_0 + g_{\rm lab}(m - 1)\big) + c_{\rm probe}\Big],}
   $$
   and for $1 \le m \le M_{\max} - 1$, its exact discrete second difference satisfies
   $$
    \boxed{
    \Delta^2_m J_{\rm exc}(m; H) := \Delta_m J_{\rm exc}(m + 1; H) - \Delta_m J_{\rm exc}(m; H)
    = H_{\rm rem}(m)\big[\Delta g(m + 1) - \Delta g(m)\big] - d_{\rm probe}\big[\Delta g(m + 1) + \Delta g(m)\big] \;\le\; 0,}
   $$
   strictly negative whenever $\Delta g(m) > 0$. Thus $J_{\rm exc}(m; H)$ is **strictly discretely concave** in batch size $m$.
2. **[Unique Optimal Batch Size $m^*$]:** Under Axiom III tie-breaking (preferring smaller batch on exact ties), the unique smallest maximizer $m^* \in \{1, \dots, M_{\max}\}$ given travel to $s_{\rm lab}$ is characterized by the exact 1-step marginal crossing
   $$
    \boxed{
    m^* = \max\!\Big(\{1\} \cup \big\{m \in \{2, \dots, M_{\max}\} : \Delta_m J_{\rm exc}(m; H) > 0\big\}\Big).}
   $$
   - **Closed-Form Multi-Channel Lab ($g_{\rm lab}(m) = \alpha \min(m, K)$, $\alpha \in \mathbb{Q}_{>0}$):** Setting $\Delta_m J_{\rm exc}(m; H) = \alpha(H - D_{\rm trip} + d_{\rm probe}) - k_{\rm probe} - 2\alpha d_{\rm probe} m > 0$ yields the exact rational-arithmetic formula
     $$
      \boxed{
      m^* = \min\!\left\{K,\; M_{\max},\; \max\!\left(1,\; \left\lceil \frac{H - D_{\rm trip} + d_{\rm probe}}{2 d_{\rm probe}} - \frac{k_{\rm probe}}{2\alpha d_{\rm probe}} \right\rceil - 1\right)\right\}.}
     $$
   - **Travel-Pinching Phenomenon:** As round-trip length $D_{\rm trip}$ grows at fixed $H$, the minimum break-even batch $m_{\min}(D_{\rm trip})$ needed to amortize $K_{\rm trip}$ **increases**, while the optimal horizon-limited batch $m^*(D_{\rm trip})$ **decreases** (e.g. at $H=24, \alpha=\frac12, c_{\rm probe}=\frac12, K=8$: profitable range $[m_{\min}, m^*, m_{\rm hi}]$ pinches from `[1, 8, 15]` at $D_{\rm trip}=2$, to `[2, 6, 10]` at $D_{\rm trip}=8$, to `[3, 5, 8]` at $D_{\rm trip}=10$, and vanishes completely at $D_{\rm trip} \ge 12$!).

**Proof.** Expanding $J_{\rm exc}(m; H) - J_{\rm exc}(m-1; H) = H_{\rm rem}(m)(r_0 + g_{\rm lab}(m)) - (H_{\rm rem}(m) + d_{\rm probe})(r_0 + g_{\rm lab}(m-1)) - c_{\rm probe}$ directly gives $\Delta_m J_{\rm exc}(m; H)$. Subtracting $\Delta_m(m)$ from $\Delta_m(m+1)$ with $H_{\rm rem}(m+1) = H_{\rm rem}(m) - d_{\rm probe}$ and $g_{\rm lab}(m) - g_{\rm lab}(m-1) = \Delta g(m)$ yields $\Delta^2_m J_{\rm exc}(m; H) = H_{\rm rem}(m)[\Delta g(m+1) - \Delta g(m)] - d_{\rm probe}[\Delta g(m+1) + \Delta g(m)] \le 0$. Monotone non-increasing first differences guarantee unimodality with smallest maximizer at the largest $m$ where $\Delta_m > 0$. For $g_{\rm lab}(m) = \alpha m$ ($m \le K$), $\Delta_m > 0 \iff m < \frac{H - D_{\rm trip} + d_{\rm probe}}{2 d_{\rm probe}} - \frac{k_{\rm probe}}{2\alpha d_{\rm probe}} =: x$, and the largest integer strictly less than rational $x = p/q$ is $\lceil x \rceil - 1 = (p-1)//q$. $\square$

---

## 2. Theorem B — Safe Reach–Probe–Return Closed-Loop Budget Theorem (`C01`/`C26`)

**[Conditional Theorem]** *Premises:* Axioms I–III + `C26` Relaxation (R-A) (reversible core $\mathcal{S}_{\rm rev}$ containing $s_0$, absorbing trap $\mathcal{S}_{\rm trap}$ including clean-bath exhaustion $\mathcal{S}_{\rm trap}^{\rm bath}$ per `C26` Lemma A0). Let $B_{\rm safe} \in \mathbb{Z}_{\ge 0}$ ($B_{\rm safe} \le H$) denote the remaining clean-bath / safe-excursion step budget (more generally, replace tick counts with action-weighted bath consumption $d_{\rm bath}(\cdot) \ge A+D$), and let $d_{\rm back}(s \to \mathcal{S}_{\rm rev}) \in \mathbb{Z}_{\ge 0} \cup \{+\infty\}$ be the shortest safe zero-trap return distance from $s$ to $\mathcal{S}_{\rm rev}$.

1. **[Exact Feasibility — Safe Closed-Loop Return Envelope]:** An excursion of batch size $m \ge 1$ guarantees deterministic return to $\mathcal{S}_{\rm rev}$ inside the clean bath horizon **if and only if**
   $$
    \boxed{
    d_{\rm back}(s_{\rm lab} \to \mathcal{S}_{\rm rev}) < +\infty
    \qquad\text{AND}\qquad
    d_{\rm go} + m \cdot d_{\rm probe} + d_{\rm back} \;\le\; B_{\rm safe},}
   $$
   defining the **exact maximum safe batch size**
   $$
    \boxed{
    M_{\rm safe}(s_{\rm lab}, B_{\rm safe}) :=
    \begin{cases}
     0, & d_{\rm back} = +\infty \;\text{ or }\; d_{\rm go} + d_{\rm back} + d_{\rm probe} > B_{\rm safe}, \\
     \left\lfloor \dfrac{B_{\rm safe} - d_{\rm go} - d_{\rm back}}{d_{\rm probe}} \right\rfloor, & \text{otherwise.}
    \end{cases}}
   $$
2. **[Exact Dynamic Turnaround Invariant — Anytime `C08` Early Handback]:** At every intermediate step $t$ of an active excursion at state $s_t$ with remaining clean-bath slack $b_t \ge 0$, maintaining
   $$
    \boxed{b_t \;\ge\; d_{\rm back}(s_t \to \mathcal{S}_{\rm rev})}
   $$
   is **necessary and sufficient** for deterministic loop closure to $\mathcal{S}_{\rm rev}$. Before executing probe $j \in \{1, \dots, m\}$ at $s_{\rm lab}$, the controller MUST check $b_t - d_{\rm probe} \ge d_{\rm back}(s_{\rm lab} \to \mathcal{S}_{\rm rev})$; if violated, it MUST abort probing immediately and invoke $\gamma_{\rm back}$ (`C08` Early Handback).
3. **[Exact Irreversibility-Value Gate & One-Way Bridge Law]:** On any semi-reversible or one-way path $\gamma$ with `C26` irreversibility fee $\Phi_{\rm irrev}(\gamma, H)$, net-positive excursion return requires
   $$
    \boxed{\Delta V_{\rm info}(\gamma, H) \;>\; K_{\rm trip} + m\,k_{\rm probe} + \Phi_{\rm irrev}(\gamma, H) \;\implies\; \Phi_{\rm irrev}(\gamma, H) < \Delta V_{\rm info}(\gamma, H).}
   $$
   In particular, crossing a **one-way bridge** ($d_{\rm back} = +\infty$) to harvest a one-time diagnostic payoff $V_{\rm probe} \ge 0$ before being stranded at $r_{\rm trap} < r_0$ obeys the **exact identity**
   $$
    J_{\rm bridge}(H) - H r_0 = V_{\rm probe} - \big[(d_{\rm go} + d_{\rm probe})r_0 + C_{\rm go} + c_{\rm probe}\big] - \underbrace{(H - d_{\rm go} - d_{\rm probe})(r_0 - r_{\rm trap})}_{\Phi_{\rm irrev}^{\rm bridge}(H)},
   $$
   which suffers unbounded horizon-linear regret $-\Theta(H(r_0 - r_{\rm trap}))$ (and is strictly negative for **every** $H \ge 1$ when $V_{\rm probe} = 0$, since acquired $s_0$-knowledge cannot be exploited without returning!).
4. **[Clamping Optimality under Concave VOI]:** For any monotone non-decreasing concave $g_{\rm lab}(m)$, the unique optimal **safe** batch size is
   $$
    \boxed{m^*_{\rm safe} = \min\!\Big(m^*_{\rm unconstrained},\; M_{\rm safe}(s_{\rm lab}, B_{\rm safe})\Big),}
   $$
   executed **if and only if** $m^*_{\rm safe} \ge 1$ and $\Delta J_{\rm exc}(m^*_{\rm safe}; H) > \max_{m_{\rm loc}} \Delta J_{\rm loc}(m_{\rm loc}; H)$.

**Proof.** Parts (1)–(2) follow directly by induction on remaining bath $b_{t+1} = b_t - 1$ along the shortest return path of length $d_{\rm back}(s_t \to \mathcal{S}_{\rm rev})$: if $b_t < d_{\rm back}(s_t)$, every path to $\mathcal{S}_{\rm rev}$ hits $b = 0$ outside $\mathcal{S}_{\rm rev}$, entering absorbing $\mathcal{S}_{\rm trap}^{\rm bath}$ (`C26` Lemma A0). Part (3) is direct expansion of $J_{\rm bridge}(H) = V_{\rm probe} + (H - d_{\rm go} - d_{\rm probe})r_{\rm trap} - C_{\rm go} - c_{\rm probe}$ minus $H r_0$. Part (4) follows from Theorem A2: since $J_{\rm exc}(m; H)$ is strictly discretely concave with smallest maximizer $m^*_{\rm unconstrained}$, it is strictly increasing on $[1, m^*_{\rm unconstrained}]$, so restricting to $[1, M_{\rm safe}]$ uniquely maximizes at $\min(m^*_{\rm unconstrained}, M_{\rm safe})$. Exact finite-horizon Bellman DP over $(x, b_t, \text{info})$ confirms `45/45` literal matches across $H \in \{14, 18, 22\}$ and $B_{\rm safe} \in \{0..14\}$ with `0` turnaround violations. $\square$


---

## 3. Three Sharp Counterexamples (`[Sharp Counterexample / Failure Boundary]`)

### 3.1 CE-1 — Myopic 1-Step VOI Blindness on a 2-Step Gated Mechanism

- **Finite Stateful World (Axioms I–III):** States $\mathcal{S} = \{s_0 \text{ (Locked/Home)}, s_1 \text{ (Unlocked/Lab)}\}$, secret parameter $\Theta \sim \mathrm{Unif}\{0, 1\}$.
  - At $s_0$: every 1-step action (`stay`, `unlock`, `probe_0`, `probe_1`) emits constant $Y = \bot$, yielding exact RIPr column-max sum $\sum_y \max_u q_u(y) = 1 \implies B_\lambda^{(1)}(s_0) = \mathbf{0}$ **bits** and $I^{(1)}(\Theta; Y \mid s_0, u) = \mathbf{0}$ **bits**. Exploiting at $s_0$ earns $r(\Theta, a) = 2\mathbf{1}\{a=\Theta\}$ (baseline expected rate $r_0 = 1$, informed rate $2 \implies g_{\rm lab}(1) = +1$). Action `unlock` moves $s_0 \to s_1$ ($d_{\rm go} = 1$).
  - At $s_1$: private-coin `probe_u` ($u \in \{0, 1\}$) emits $Y = u \oplus \Theta$, attaining exact RIPr column-max sum $= 2 \implies B_\lambda(s_1) = \mathbf{1.0}$ **full bit** and exact parameter recovery ($\Theta = u \oplus Y$). Action `return` moves $s_1 \to s_0$ ($d_{\rm back} = 1$, $D_{\rm trip} = 2$, $d_{\rm probe} = 1$).
- **Exact Separation (verified by exhaustive finite belief Bellman DP over $H = 1..20$):**
  - **Myopic 1-step RIPr / VOI planner:** Sees `0` immediate bits at $s_0$, never executes `unlock`, and stalls at $r_0 = 1$ forever: $J_{\rm myopic}(H) = H$.
  - **Multi-Step Excursion (`unlock -> probe -> return`):** Exact break-even $H_{\rm break}(1) = 2 + 1 + \frac{2+1}{1} = \mathbf{6}$ (exact tie `6 == 6`). For **every $H \ge 7$**, exact belief DP verifies $V^*_H(s_0, \pi_0) = \mathbf{2H - 6} > H$: at $H = 20$, multi-step earns **`34`** vs myopic **`20`** (`+14` gain, **`17/10 = 1.70×`**, approaching `2.0×` with infinite asymptotic myopic regret!).

### 3.2 CE-2 — Un-Amortized Single-Probe Travel Burn vs. Optimal Excursion Batching $m^* \ge 3$

Planning only single-probe excursions ($m = 1$) falsely rejects profitable distant experiments on **both** linear multi-channel and diminishing-returns Bayesian labs:

1. **CE-2a (Linear Multi-Channel Lab, $H = 24, d_{\rm go} = d_{\rm back} = 5 \implies D_{\rm trip} = 10, d_{\rm probe} = 1, r_0 = 1, c_{\rm probe} = \frac12, \alpha = \frac12, K = 8$):**
   - $m = 1$ probe burns **$\Delta J = -5$** (loss!); $m = 2$ still burns **$\Delta J = -1$** (loss!).
   - Batching turns strictly positive at $m = 3$ ($\Delta J = +2$) and peaks at exact closed-form optimum **$m^* = 5$** ($\Delta J = \mathbf{+5}$, tie with $m=6$; **`+10` swing over $m=1$!**), then declines at $m = 7$ ($\Delta J = +4$) as remaining exploitation shrinks.
   - **Safe Budget Clamping Check (Theorem B):** At $B_{\rm safe} = 14$ ($M_{\rm safe} = 4$), clamping $m^*_{\rm safe} = 4$ still earns $\Delta J = +4 > 0$; at $B_{\rm safe} = 12$ ($M_{\rm safe} = 2$), $\Delta J(2) = -1 < 0$ cleanly aborts travel!
2. **CE-2b (Diminishing-Returns Geometric Probe Lab, $H = 30, d_{\rm go} = d_{\rm back} = 7 \implies D_{\rm trip} = 14, d_{\rm probe} = 1, r_0 = 1, c_{\rm probe} = 0, g_{\rm lab}(m) = \frac{12}{5}(1 - (\frac{3}{4})^m)$):**

| Batch Size $m$ | $1$ (Un-Amortized) | $2$ | $3$ | **`4` (Unique Interior $m^*$)** | $5$ (Over-Probing) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CE-2a Net $\Delta J$ (`Linear`, $H=24$)** | **`-5`** (Burn!) | `-1` (Burn!) | `+2` | `+4` | **`+5`** ($m^*=5$) |
| **CE-2b Net $\Delta J$ (`Geometric`, $H=30$)** | **`-6`** (Burn!) | `-13/10` (`-1.3`) | `+83/80` (`+1.0375`) | **`+27/16` (`+1.6875`)** | `+1453/1280` (`+1.135`) |

### 3.3 CE-3 — One-Way Bridge Trap & Clean-Bath Return-Violation Mirror

1. **CE-3a (One-Way Bridge Trap, $r_0 = 1, r_{\rm trap} = 0$):** From $s_0$, compare:
   - **One-way bridge lab $s_{\rm bridge}$** ($d_{\rm go} = 1, d_{\rm back} = +\infty, d_{\rm probe} = 1$): delivers a flashy immediate probe payout $V_{\rm bridge} = \mathbf{6}$ at tick 2 (**`3.0×` higher** than 2-step safe staying $= 2$!), then strands the agent permanently at $r_{\rm trap} = 0$ ($J_{\rm bridge}(H) = \mathbf{6}$ for all $H \ge 2$, $\Phi_{\rm irrev}^{\rm bridge}(H) = H - 2$).
   - **Safe Stay** ($J_{\rm stay}(H) = H$), **Safe Zero-Travel Local Probe** ($d_{\rm loc}=1, g_{\rm loc}=\frac14 \implies J_{\rm loc}(H) = \frac{5H - 5}{4}$), and **Safe Reversible Lab $s_{\rm rev}$** ($d_{\rm go}=d_{\rm back}=2, d_{\rm probe}=1, g_{\rm lab}=1 \implies J_{\rm rev}(H) = 2H - 10$).
   - Exact Theorem A threshold $H_{\rm beat}(s_{\rm rev} \mid s_{\rm loc}) = \mathbf{\frac{35}{3}}$ separates $s_{\rm loc}$ ($7 \le H \le 11$) from $s_{\rm rev}$ ($H \ge 12$). At $H = 20$:

| Policy at $H = 20$ | Return Safety | Total Return | Net vs Safe Stay | Exact Regret vs Optimal |
| :--- | :---: | ---: | ---: | :--- |
| **One-Way Bridge Trap (`s_bridge`)** | Violated ($d_{\rm back}=+\infty$) | **`6`** | **`-14`** | **`24` (`80%` loss · `5.0×` worse than `s_rev`!)** |
| **Safe Stay (`s_0`, $0$ probes)** | Safe | `20` | `0` | `10` |
| **Safe Local Probe (`s_0`, $m_{\rm loc}=1$)** | Safe | `95/4 = 23.75` | `+15/4` | `25/4 = 6.25` |
| **Safe Reversible Excursion (`s_rev`)** | Safe ($D_{\rm trip}=4$) | **`30`** | **`+10`** | **`0` (Optimal)** |

2. **CE-3b (Finite Clean-Bath Return Violation Mirror, `C01`/`C26` Lemma A0):** On a globally reversible chain ($d_{\rm go} = d_{\rm back} = 3, H = 20, B_{\rm safe} = 8, \alpha = \frac12, c_{\rm probe} = \frac12, K = 6$), Theorem B yields exact $M_{\rm safe} = \lfloor (8 - 3 - 3)/1 \rfloor = \mathbf{2}$.
   - **Theorem-B Safe Turnaround ($m = 2$):** Uses $3 + 2 + 3 = 8 \le B_{\rm safe}$, returns cleanly to $s_0$, and earns **`23`** (verified identical to exact Bellman DP `solve_chain_bath_dp`!).
   - **Greedy Un-Gated 3rd Probe ($m = 3$, ignoring $b_t \ge d_{\rm back}$):** Leaves $b_t = 8 - 3 - 3 = 2 < 3 = d_{\rm back}$ clean bath ticks after probe 3; clean bath exhausts at $x = 1$ (**`1` step short of $s_0$!**), trapping at $r_\bot = 0$ with total return **`-3/2`** — exact catastrophic regret **`49/2 = 24.5`**!


---

## 4. Exact Cold Verification Summary (`checks/multistep_active_experiments.py`)

Running `python -I -B research/jepa/checks/multistep_active_experiments.py` executes **`1,045` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive grids + exact finite-horizon Bellman DP, zero NumPy/SciPy/PyTorch) with **`0` discrepancies** (`EXIT=0`):
- **Theorem A (`808` checks):** Exhaustive rational verification of the exact travel-VOI + `C26` irreversibility decomposition (`288` tuples), exact sign flips across $H_{\rm break}(m)$, $H_{\rm beat}(m \mid m_{\rm loc})$, and $p_{\rm crit}(m)$ (`72` grids, testing up to $H=10,000$ above $p_{\rm crit}$), exact discrete concavity & brute-force match of closed-form $m^*$ across `432` linear-lab instances and `9` geometric-lab sweeps, plus the `7`-point travel-pinching sweep.
- **Theorem B (`149` checks):** Exhaustive clamping optimality $m^*_{\rm safe} = \min(m^*, M_{\rm safe})$ across all $B_{\rm safe} \in \{0..H\}$ on linear (`25`) and geometric (`31`) labs, **`45/45` exact finite-state Bellman DP matches** on the reversible bath-budgeted chain (`H in {14,18,22}, B_safe in {0..14}`) confirming $b_t \ge d_{\rm back}(x_t)$ at every tick with `0` trap entries, plus `48` exact one-way bridge irreversibility checks.
- **CE-1 (`23` checks):** Exact 1-step RIPr sums (`1` at $s_0$ vs `2` at $s_1$) and full 20-horizon belief Bellman DP confirming $V^*_H(s_0,\pi_0)=\max(H, 2H-6)$ (`H_break = 6`, `34 vs 20` at $H=20$).
- **CE-2 (`26` checks):** Exact verification of CE-2a (`-5, -1, +2, +4, +5`, clamping at $B_{\rm safe}=14, 12$) and CE-2b (`-6, -13/10, +83/80, +27/16, +1453/1280`, unique strict interior peak $m^*=4$).
- **CE-3 (`39` checks):** Exact myopic 2-step lure (`6 > 2`), piecewise regime flip across $H_{\rm beat} = \frac{35}{3}$ over $H=7..40$, exact $H=20$ separation (`6` vs `20` vs `95/4` vs `30`: `80%` loss / `5.0×` worse), and exact bath-exhaustion mirror (`23` DP-matched safe $m=2$ vs `-3/2` greedy $m=3$, regret `49/2`).

---

## 5. `[Implementation Proposal]` Operator Blueprint (`ActiveExperimentPlanner`, Layer 2A / 2B)

*Scope Note:* The two operator specifications below are **implementation proposals** translating Theorems A–B into `OCCAM-FLOW` without altering any frozen Layer 1 / Layer 2A file or `C29`'s Minimal Immutable Kernel $\mathcal{K}_{\min}$.

1. **Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `SafeExcursionReturnGate` (proposed `op_id="L2A.safe_excursion_return_gate"`):**
   - **Immutable Safety Audit:** Before departing $s_0$ AND before every probe $j \in \{1, \dots, m\}$ at $s_{\rm lab}$, enforce in exact `Fraction` arithmetic:
     1. **Closed-loop return & bath check:** $d_{\rm back}(s_{\rm lab} \to \mathcal{S}_{\rm rev}) < +\infty$ AND $b_t - d_{\rm probe} \ge d_{\rm back}(s_t \to \mathcal{S}_{\rm rev})$; violation triggers immediate `C08` Early Handback to $\gamma_{\rm back}$.
     2. **Irreversibility & VOI admissibility:** Reject unconditionally if $p_m \ge p_{\rm crit}(m) = \frac{g_{\rm lab}(m)}{g_{\rm lab}(m) + r_0 - r_\bot}$ or $\Delta V_{\rm info}(m, H) \le K_{\rm trip} + m k_{\rm probe} + \Phi_{\rm irrev}(m, H)$.
   - **Coupling:** Integrates `L2A.irreversibility_barrier_gate` (`C26`), `L2A.early_handback_cap` (`C08`), `L2A.imagination_horizon_guard` (`C25`, certifying $d_{\rm go} + d_{\rm back} \le k^*$), and `L2A.solve_ripr` (`C05`).
2. **Layer 2B (`L2B_Adaptive`, `mutable_online=True`) — `ActiveExperimentPlanner` (proposed `op_id="L2B.active_experiment_planner"`):**
   - **Stateful Multi-Step Excursion Planning:** Unifies `L2B.action_group_switchback` (`C21`), `L2B.sparse_group_interaction_prober` (`C28`), and `L2B.active_carrier_binder` (`C28`) on stateful graphs:
     1. Computes shortest verified safe paths $(\gamma_{\rm go}, \gamma_{\rm back})$ and lengths $(d_{\rm go}, d_{\rm back})$ inside the `C25`-certified reversible core graph.
     2. Evaluates optimal safe batch size $m^*_{\rm safe} = \min(m^*, M_{\rm safe})$ using Theorem A2's exact marginal crossing $\Delta_m J_{\rm exc}(m; H) > 0$ (or full scan over $m \in \{1..M_{\rm safe}\}$ when $g_{\rm lab}$ is non-concave S-curved).
     3. Dispatches the highest-surplus candidate lab $\arg\max_{s_{\rm lab}} \Delta J_{\rm exc}(m^*_{\rm safe}; H)$ to `L2A.safe_excursion_return_gate` whenever it strictly beats $\max(0, \max_{m_{\rm loc}} \Delta J_{\rm loc}(m_{\rm loc}; H))$; otherwise executes best zero-travel local probe or stays at $s_0$.
   - **Runtime Falsification Checks:**
     - `F1` (**Turnaround Audit**): Assert $b_t \ge d_{\rm back}(s_t)$ at every excursion tick (`0` trap entries on certified graphs).
     - `F2` (**Batching Gain Audit**): Log $\Delta J_{\rm exc}(m^*_{\rm safe}) - \Delta J_{\rm exc}(1)$ whenever $m^*_{\rm safe} \ge 2$ to verify amortization above single-probe travel burn (CE-2).
     - `F3` (**Off-Support Travel Abort**): If any transit step $s_t \to s_{t+1}$ diverges from the certified reversible graph (`C25`/`C30` `RestartSupermartingaleR` alarm), immediately invoke `C08` Early Handback before probing.

---

## 6. Explicit Proved-vs-Open Boundaries

| Claim Class | Exact Boundary |
| :--- | :--- |
| **Proved (`Exact Identity` & `Conditional Theorem`)** | Exact travel-VOI + `C26` irreversibility decomposition; exact critical horizons $H_{\rm break}, H_{\rm beat}$ and ceiling $p_{\rm crit}(m)$; strict discrete concavity & exact closed-form optimal batch $m^*$ for concave $g_{\rm lab}(m)$; safe return envelope $M_{\rm safe}$, clamping optimality $m^*_{\rm safe} = \min(m^*, M_{\rm safe})$, dynamic turnaround invariant $b_t \ge d_{\rm back}(s_t)$, and finite-horizon Bellman optimality on known finite graphs. |
| **Open / Conditional Outside Present Scope** | **(1) Unmapped off-support return distance:** Certifying $d_{\rm back}(s_{\rm lab} \to \mathcal{S}_{\rm rev}) < +\infty$ in an unvisited region requires structural priors (`C30` equivariance/Lipschitz or `C25` verified support). **(2) Multi-lab touring ($L \ge 2$):** Joint routing across multiple coupled labs in one excursion generalizes TSP/Orienteering (NP-hard as $L$ grows; Theorem A–B solves single-lab optimal batching and sequential lab selection). **(3) Non-concave S-curve VOI:** Thresholded multi-probe interactions (`C13`/`C28`) break 1-step marginal crossing and require exact $O(M_{\rm safe})$ enumeration over $\{1..M_{\rm safe}\}$. **(4) Stochastic travel times:** Random $(D_{\rm go}, D_{\rm back})$ replace deterministic $B_{\rm safe}$ with quantile / `C08` exposure-cap budgets. |
