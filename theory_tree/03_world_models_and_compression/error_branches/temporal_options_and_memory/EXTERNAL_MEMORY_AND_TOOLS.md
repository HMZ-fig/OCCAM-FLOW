# External-World Memory (Stigmergy / Extended Mind) and Tool-Mediated Effective Port Expansion Constraints Under Axioms I–III

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived **strictly from Axioms I–III** (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) **without adding a 4th axiom**; extends Theory Canon cards `C01`, `C03`, `C05`, `C14`, `C23`, `C26`, and `C33`.
> **Cold Verification.** [`checks/external_memory_and_tools.py`](../checks/external_memory_and_tools.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `4,866` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Meta Theory (`C01`)](../../Meta/META_THEORY.md) · [Reserving Capacity (`C03`)](RESERVING_CAPACITY.md) · [Certified Empowerment (`C05`)](CERTIFIED_EMPOWERMENT.md) · [Shared Memory (`C14`)](SHARED_MEMORY.md) · [Flow Decomposition & Damping (`C23`)](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md) · [Irreversible Bridge (`C26`)](CONTINUOUS_IRREVERSIBLE_BRIDGE.md) · [Multi-Step Active Experiments (`C33`)](MULTISTEP_ACTIVE_EXPERIMENTS.md)

## Position in the Theory Tower (Wave 4 Track 4 / `C40` — Blind Spot D)

| Foundational Question | Closest Existing Card | Assumption Changed (Zero 4th Axiom) | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **When MUST a bounded-$B_{\rm core}$ agent offload memory onto external matter (stigmergy)?** | `C01`/`C03`, `C14` ([`SHARED_MEMORY.md`](SHARED_MEMORY.md)), `C23` ([`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`](FLOW_EQUIVALENCE_AND_DECOMPOSITION.md)), `C33` ([`MULTISTEP_ACTIVE_EXPERIMENTS.md`](MULTISTEP_ACTIVE_EXPERIMENTS.md)) | Treat an external high-damping register $S_{\rm ext} \subseteq S_t$ (decay $p_{\rm ext}$, round-trip I/O bill $c_{\rm io}$) inside Axiom I's existing dynamic state as a competing storage tier against `FlatBitPool` shadow rent $\lambda_{\rm core}$. | Derives 3 exact phase constraints: (1) fidelity $p_{\rm ext} < p_{\rm ext}^*(T, \delta_{\rm req})$, (2) economic offloading $c_{\rm io} + w\,\mathrm{Err}(p_{\rm ext}, T) < T\lambda_{\rm core}(H_{\rm msg}-b_{\rm ptr})$ creating a U-shaped horizon window (`[5, 16]`), and (3) super-capacity breakthrough ($H_{\rm task} > B_{\rm core}$: internal floor `11/64` bit / `15/16` block vs `0/2048` errors with $O(\log B_{\rm ext})$ pointer bits). |
| **How can physical tools expand effective control without violating fixed Axiom-I port width $L$?** | `C01`, `C05` ([`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md)), `C23`, `C26` ([`CONTINUOUS_IRREVERSIBLE_BRIDGE.md`](CONTINUOUS_IRREVERSIBLE_BRIDGE.md)), `C33` | Place a persistent external mediator $S_{\rm tool} \subseteq S_t$ (setup $d_{\rm setup}, C_{\rm tool}$, breakage $p_{\rm brk}$) between fixed-$A$-bit actions $U_t$ and target $S_{\rm targ}$. | Respects Axiom I's 1-tick ceiling $B_\lambda^{(1)} \le A$ identically while strictly expanding multi-step empowerment ($1.0 \to 2.0$ bits at $k \ge 3$ on $A=1$); beats bare-handed iff $H > H_{\rm tool}^*$ (`16` ticks) and $p_{\rm brk} < p_{\rm brk}^*$ (`1/10`). |

---

## 0. Strictly Axiom-I–III Substrate (Why No 4th Axiom Is Needed)

Under Axioms I–II (`META_THEORY.md` §2.1, `C01`), the observer possesses a strictly finite internal core $M_t \in \{0, 1\}^{B_{\rm core}}$ (`FlatBitPool`) coupled across a fixed-width-$L$ causal port ($L = C + A + D$) to an external dynamic register $S_t$. Decomposing $S_t$ via `C22`/`C23` yields controllable physical sub-registers strictly **inside** the existing environment state:
$$
 S_t = \big(S_{\rm ext,t},\; S_{\rm tool,t},\; S_{\rm targ,t},\; S_{\rm env,t}\big).
$$
- **Stigmergy / External Memory ($S_{\rm ext}$):** Offloading *state* into high-damping external matter ($b_{\rm ext} \gg b_{\rm agent}$ in `C23` $\implies$ low spontaneous drift $p_{\rm ext} \ll \frac12$).
- **Physical Tools ($S_{\rm tool}$):** Offloading *stateful mechanical/transduction coupling* into durable external matter ($p_{\rm brk} \ll 1$), trading setup ticks $d_{\rm setup}$ for persistent multi-step target leverage within the unchanged 1-tick port width $L$.

---

## 1. Theorem A — External-World Memory Phase Constraints (Stigmergy / Extended Mind)

Let a task require retaining a uniform message $X \sim \mathrm{Unif}\{0, 1\}^{H_{\rm msg}}$ across retention horizon $T \in \mathbb{Z}_{\ge 1}$ ticks, scored at error weight $w \in \mathbb{Q}_{>0}$. External storage $S_{\rm ext} \in \{0, 1\}^{B_{\rm ext}}$ incurs round-trip write/read port & travel cost $c_{\rm io}(n) \in \mathbb{Q}_{\ge 0}$ and latency $d_{\rm io} = d_{\rm write} + d_{\rm read}$ ($d_{\rm io} + T \le N_b$ per `C01`/`C33`), and suffers independent per-tick bit-flip decay $p_{\rm ext} \in [0, \frac12) \cap \mathbb{Q}$ (`BSC(p_ext)` per tick).

### 1.1 Exact $T$-Tick Decay Law & Constraint A1 — Retention Fidelity + ECC

1. **[Exact Identity — $T$-Tick Cumulative External Decay]:** Composing $T$ independent $\mathrm{BSC}(p_{\rm ext})$ ticks produces an exact rational $\mathrm{BSC}(q_T)$ channel:
   $$
    \boxed{q_T(p_{\rm ext}) := \frac{1 - (1 - 2 p_{\rm ext})^T}{2} \in \mathbb{Q} \cap \left[0, \tfrac12\right).}
   $$
   *Proof.* Base $T=0$: $q_0 = 0$. Induction: $q_{T+1} = q_T(1 - p_{\rm ext}) + (1 - q_T)p_{\rm ext} = p_{\rm ext} + (1 - 2 p_{\rm ext})q_T = \frac{1 - (1 - 2p_{\rm ext})^{T+1}}{2}$. $\square$

2. **[Conditional Theorem — Constraint A1 (Retention Fidelity & Exact ECC Overhead)]:**
   - **Uncoded retention ($n = H_{\rm msg}$):** Meeting per-bit recall error $< \delta_{\rm req} \in (0, \frac12)$ over $T$ ticks holds **if and only if**
     $$
      \boxed{p_{\rm ext} \;<\; p_{\rm ext}^{*(1)}(T, \delta_{\rm req}) := \frac{1 - (1 - 2\delta_{\rm req})^{1/T}}{2}.}
     $$
   - **Finite Error-Correcting Redundancy ($n \le B_{\rm ext}$, rate $R = k/n$):**
     - *Repetition-3 ($n = 3k$, majority vote):* exact per-bit error $\mathrm{Err}_{\rm rep3}(q_T) = q_T^2(3 - 2q_T) < q_T$ for all $q_T \in (0, \frac12)$.
     - *Binary Hamming `[7, 4, 3]` ($n = 7$ per $k = 4$ message bits):* exact rational block error
       $$
        \mathrm{Err}_{\rm Ham7}(q_T) = 1 - (1 - q_T)^7 - 7 q_T (1 - q_T)^6 \;<\; 1 - (1 - q_T)^4 = \mathrm{Err}_{\rm unc4}(q_T)
       $$
       (e.g. at $q_T = \frac{1}{10}$: exact `93559/625000 = 14.97%` vs `3439/10000 = 34.39%`, a **`2.30×` error reduction** for `1.75×` external width; Axiom III adopts ECC iff $w[\mathrm{Err}_{\rm unc} - \mathrm{Err}_{\rm ECC}] > c_{\rm io}(n) - c_{\rm io}(k)$).
   - **Universal Fano/Shannon External Capacity Ceiling (`[Boundary / Impossibility]`):** For **any** code of length $n \le B_{\rm ext}$ over $\mathrm{BSC}(q_T)$, meeting block error $\le \delta_{\rm req}$ is **impossible** whenever
     $$
      B_{\rm ext}\big(1 - h_2(q_T(p_{\rm ext}))\big) \;<\; (1 - \delta_{\rm req})H_{\rm msg} - h_2(\delta_{\rm req}).
     $$

### 1.2 Constraint A2 — Economic Offloading & U-Shaped Horizon Window

**[Exact Identity & Conditional Theorem]** Suppose $H_{\rm msg} \le B_{\rm core}$ and internal `FlatBitPool` storage carries marginal shadow residence price $\lambda_{\rm core} \in \mathbb{Q}_{>0}$ per bit-tick (`C14`/`C24`), while external offloading retains $b_{\rm ptr} \in \{0, \dots, H_{\rm msg}-1\}$ internal pointer bits:
$$
 \boxed{
 \text{External offloading strictly beats internal storage}
 \iff
 c_{\rm io} + w \cdot \mathrm{Err}(p_{\rm ext}, T) \;<\; T \cdot \lambda_{\rm core} \cdot (H_{\rm msg} - b_{\rm ptr})}
$$
(simplifying for $b_{\rm ptr} = 0$ to $c_{\rm io} + w \cdot \mathrm{Err}(p_{\rm ext}, T) < T \cdot \lambda_{\rm core} \cdot H_{\rm msg}$).
- **U-Shaped Viability Window $[T_{\min}, T_{\rm fid}^*]$:** Short horizons $T < T_{\min}$ fail economically because fixed round-trip I/O $c_{\rm io}$ exceeds internal rent $T\lambda_{\rm core}H_{\rm msg}$; excessively long horizons $T > T_{\rm fid}^*$ violate retention fidelity $q_T(p_{\rm ext}) < \delta_{\rm req}$ (verified exact window $T \in [5, 16]$ at $H_{\rm msg}=4, \lambda_{\rm core}=\frac14, c_{\rm io}=3, w=20, p_{\rm ext}=\frac{1}{50}, \delta_{\rm req}=\frac14$). High external damping (`C23`: $b_{\rm ext} \gg b_{\rm agent} \implies p_{\rm ext} \to 0$) is **strictly required** to open a wide offloading window!


### 1.3 Constraint A3 — Super-Capacity Breakthrough ($H_{\rm task} > B_{\rm core}$)

**[Boundary / Impossibility & Conditional Theorem]** *Premises:* Axioms I–III; a task requires recalling a uniform random $H_{\rm task}$-bit message $X \in \{0, 1\}^{H_{\rm task}}$ ($H_{\rm task} > B_{\rm core}$) upon receiving a random query index $q \sim \mathrm{Unif}\{0, \dots, H_{\rm task}-1\}$ after $T$ ticks.

1. **Strict Internal-Only Impossibility Floors:** Any internal-only agent maps $\{0, 1\}^{H_{\rm task}}$ through $M_T \in \{0, 1\}^{B_{\rm core}}$ (at most $2^{B_{\rm core}}$ states):
   - **Exact Pigeonhole Block-Recall Floor (`[Exact Identity]`):**
     $$
      \boxed{\Pr[\hat{X} = X] \;\le\; 2^{-(H_{\rm task} - B_{\rm core})}, \qquad \mathrm{Err}_{\rm blk}^{\rm int} \;\ge\; 1 - 2^{-(H_{\rm task} - B_{\rm core})} \;>\; 0.}
     $$
   - **Exact Rate-Distortion & Finite Hamming-Ball Per-Bit Floor:** By Fano's inequality, $h_2(d_{\rm bit}^{\rm int}) \ge 1 - B_{\rm core}/H_{\rm task} > 0$. Tighter still in finite bits, $2^{B_{\rm core}}$ reconstruction strings cover at most $2^{B_{\rm core}}\binom{H_{\rm task}}{j}$ inputs at Hamming distance $j$.
   - **Verified Exact Instance ($H_{\rm task} = 8 > B_{\rm core} = 4$, $256$ messages, $16$ internal states):** At most $16$ inputs get distance $0$, $16 \times 8 = 128$ get distance $1$, and the remaining $112$ incur distance $\ge 2$, forcing total Hamming error $\ge 352$:
     $$
      \boxed{d_{\rm bit}^{\rm int}(4, 8) \;\ge\; \frac{352}{256 \times 8} = \frac{11}{64} = \mathbf{17.1875\%}, \qquad \mathrm{Err}_{\rm blk}^{\rm int}(4, 8) \;\ge\; \frac{15}{16} = \mathbf{93.75\%},}
     $$
     attained with **literal equality** by the `[8, 4, 4]` extended binary Hamming code (exhaustive `256`-input verification: exact histogram `{d=0: 16, d=1: 128, d=2: 112}`).
2. **Exact Zero-Error External Breakthrough Using $O(\log B_{\rm ext})$ Pointer Bits:** Given a clean high-damping external register $S_{\rm ext}$ of width $B_{\rm ext} = H_{\rm task}$ with $1 + \lceil \log_2 B_{\rm ext} \rceil \le B_{\rm core}$ (i.e. $H_{\rm task} \le 2^{B_{\rm core}-1}$), the bounded-$B_{\rm core}$ agent streams $X$ bit-by-bit into $S_{\rm ext}[0..B_{\rm ext}-1]$ using $\lceil \log_2 B_{\rm ext} \rceil$ internal address-pointer bits plus $1$ data-buffer bit, clears the buffer, and reads $S_{\rm ext}[q]$ on query $q$:
   - At $B_{\rm core} = 4, H_{\rm task} = B_{\rm ext} = 8$ (`3` pointer bits + `1` buffer bit $= 4 \le B_{\rm core}$): achieves **`0/2,048` (`0.00%`) errors** across all $256$ messages $\times 8$ queries, bypassing the `17.1875%` bit / `93.75%` block internal wall completely!

---

## 2. Theorem B — Tool-Mediated Effective Port Expansion Within Fixed Axiom-I Width $L$

### 2.1 Axiom-I 1-Tick Conservation vs. Multi-Step Empowerment Expansion ($B_\lambda^{(k), \rm tool} > B_\lambda^{(k), \rm bare}$)

1. **[Exact Identity — Strict Axiom-I Port Conservation]:** Under Axiom I, outgoing action width is fixed at $A$ bits and incoming sensor width at $C$ bits ($L = C + A + D$). By DPI (`C01`/`C05`), **no** external tool $S_{\rm tool}$ can violate the single-tick or $k$-tick port bandwidth ceiling:
   $$
    B_\lambda^{(1), \rm tool}(s) \;\le\; \min(A, C) \;<\; L,
    \qquad
    B_\lambda^{(k), \rm tool}(s) \;\le\; k \cdot \min(A, C) \qquad (\forall\, k \ge 1).
   $$
2. **[Conditional Theorem — Tool-Mediated Multi-Step Leverage & Resolution Expansion]:** Suppose bare-handed dynamics $\Upsilon^{\rm bare}_u$ steer target $S_{\rm targ}$ to at most $2^{B_{\rm bare}}$ states across any $k$-tick word ($B_\lambda^{(k), \rm bare}(S_{\rm targ}) \le B_{\rm bare}$ due to static-friction/reach barriers), whereas engaging a persistent external mediator $S_{\rm tool}$ ($d_{\rm setup} \ge 1$ ticks) couples subsequent $A$-bit commands into an $r$-bit ($r > B_{\rm bare}$) target space (e.g. a geared shift-register lever or clamp). Then:
   $$
    \boxed{
    B_\lambda^{(k), \rm tool}(S_{\rm targ}) = \min\!\Big(r,\; \max\!\big(0,\, (k - d_{\rm setup})\,A\big)\Big) \;\le\; k A,}
   $$
   which **strictly expands** multi-step target empowerment ($B_\lambda^{(k), \rm tool} > B_\lambda^{(k), \rm bare}$) **if and only if** $k > d_{\rm setup} + B_{\rm bare}/A$, trading $d_{\rm setup}$ ticks of setup time for persistent mechanical leverage strictly inside Axiom I!
   - **Verified Finite Port Realization ($A = 1$ raw bit, $4$-state / $2$-bit target, $d_{\rm setup} = 1$, exhaustive over all $2^k$ words):**
     - Bare-handed: reaches only $\{0, 1\}$ $\implies B_\lambda^{(k), \rm bare} = \mathbf{1.0}$ **bit** permanently for all $k \in \{1, 2, 3, 4\}$.
     - Geared tool: $k=1 \to \mathbf{0.0}$b (setup), $k=2 \to \mathbf{1.0}$b, $k=3, 4 \to \mathbf{2.0}$ **full bits** (reaches all `4` states $\{0,1,2,3\}$; strictly $> 1.0$b bare and $\le k A = 3, 4$b!).

### 2.2 Exact Tool Amortization Horizon $H_{\rm tool}^*$ & Structural Durability Ceiling $p_{\rm brk}^*$

**[Exact Identity & Conditional Theorem]** Over remaining task horizon $H \in \mathbb{Z}_{\ge 1}$, compare bare-handed execution (rate $v_{\rm bare} \in \mathbb{Q}_{\ge 0}$, $J_{\rm bare}(H) = H v_{\rm bare}$) against building/equipping a tool ($d_{\rm setup} \ge 1$ ticks setup, direct cost $C_{\rm tool} \ge 0$, gross rate $v_{\rm tool}$, per-tick wear $c_{\rm wear} \ge 0$, net rate advantage $\Delta v_{\rm tool} := (v_{\rm tool} - c_{\rm wear}) - v_{\rm bare}$):

1. **[Exact Identity — Tool Net Surplus & Amortization Horizon $H_{\rm tool}^*$]:**
   $$
    J_{\rm tool}(H) - J_{\rm bare}(H) = (H - d_{\rm setup})\,\Delta v_{\rm tool} - \big(d_{\rm setup}\,v_{\rm bare} + C_{\rm tool}\big).
   $$
   - If $\Delta v_{\rm tool} \le 0$: building the tool loses strictly for **every** $H \ge 1$.
   - If $\Delta v_{\rm tool} > 0$: tool-mediated execution strictly dominates bare-handed execution **if and only if**
     $$
      \boxed{
      H \;>\; H_{\rm tool}^* := d_{\rm setup} + \frac{d_{\rm setup}\,v_{\rm bare} + C_{\rm tool}}{(v_{\rm tool} - c_{\rm wear}) - v_{\rm bare}}
      = \frac{d_{\rm setup}\,(v_{\rm tool} - c_{\rm wear}) + C_{\rm tool}}{(v_{\rm tool} - c_{\rm wear}) - v_{\rm bare}} \in \mathbb{Q}_{>0}.}
     $$
2. **[Conditional Theorem — Structural Durability Ceiling (`C23`/`C26` High-Damping Tool Constraint)]:** If an active tool breaks at the end of each working tick with probability $p_{\rm brk} \in (0, 1) \cap \mathbb{Q}$ (reverting to bare-handed rate $v_{\rm bare}$ thereafter), expected net surplus over $n = H - d_{\rm setup}$ post-setup ticks is $\Delta v_{\rm tool}\frac{1 - (1 - p_{\rm brk})^n}{p_{\rm brk}} - (d_{\rm setup} v_{\rm bare} + C_{\rm tool}) < \frac{\Delta v_{\rm tool}}{p_{\rm brk}} - (d_{\rm setup} v_{\rm bare} + C_{\rm tool})$. Consequently, a tool can amortize its setup cost at **some** finite horizon **if and only if**
   $$
    \boxed{p_{\rm brk} \;<\; p_{\rm brk}^* := \frac{\Delta v_{\rm tool}}{d_{\rm setup}\,v_{\rm bare} + C_{\rm tool}} \in \mathbb{Q}_{>0}.}
   $$
   *Unifying Law:* Both external memory ($p_{\rm ext} < p_{\rm ext}^*$) and physical tools ($p_{\rm brk} < p_{\rm brk}^*$) are strictly gated by **`C23` high external damping**!


---

## 3. Sharp Counterexamples (`[Sharp Counterexample / Failure Boundary]`)

### 3.1 CE-1a — Noisy Low-Damping Notepad Loses to Compressed Internal Summary (and ECC Rescue)

Fix $H_{\rm msg} = 4$ bits, retention horizon $T = 10$ ticks, shadow rent $\lambda_{\rm core} = \frac{3}{10}$ per bit-tick, error penalty $w = 40$, uncoded I/O cost $c_{\rm io} = 2$, and Repetition-3 ECC I/O cost $c_{\rm io}^{\rm rep3} = 4$:
- **Full Internal Retention ($4$ bits):** exact cost $= 10(\frac{3}{10})(4) = \mathbf{12}$ (`0` error).
- **Compressed 3-Bit Internal Summary ($3$ exact bits + $1$ guessed $\implies$ bit error $\frac18$):** exact cost $= 9 + 40(\frac18) = \mathbf{14}$.
- **Exact Economic Thresholds for Uncoded External Notepad ($2 + 40 q_{10}$):** $q_{\rm full}^* = \mathbf{\frac14}$ (`25%`) and $q_{\rm comp}^* = \mathbf{\frac{3}{10}}$ (`30%`):

| External Substrate ($T = 10$ ticks) | $p_{\rm ext}$ | Exact $q_{10}(p_{\rm ext})$ | Uncoded External Cost | Verdict vs Internal (`12`) & Compressed 3b (`14`) |
| :--- | :---: | ---: | ---: | :--- |
| **High-Damping Stone Tablet** | $1/100$ | `0.09146` ($<1/4$) | **`5.6585`** | Strictly dominates **both** (`2.12×` vs Full, `2.47×` vs Comp-3) |
| **Intermediate Notepad (Uncoded vs Rep-3)** | $1/20$ | `0.32566` ($>3/10$) | `15.0264` (`Rep-3`: **`13.9636`**) | Uncoded loses to both; **Rep-3 ECC rescues** dominance vs Comp-3! |
| **Noisy Low-Damping Notepad** | $1/10$ | `8717049/19531250 ≈ 0.44631` | **`19.8525`** | **Fails strictly** (`+7.85` worse than Full, `+5.85` worse than Comp-3!) |

### 3.2 CE-1b — Adversarial Tampering Behind the Cut & Internal `GF(16)` MAC Authentication

Suppose an adversarial environment behind the causal port (`C29`) silently overwrites $S_{\rm ext} \leftarrow \tilde{X} \ne X$ after the agent clears $X$ from `B_core`:
- **Unauthenticated External Notepad (`0` internal MAC bits):** Accepts forged $\tilde{X}$ with **exact `100%` undetected spoofing**.
- **Internal Polynomial MAC inside `B_core` ($m$ blocks of $r$ bits over $\mathbb{F}_{2^r}$):** Draw private key $a \sim \mathrm{Unif}(\mathbb{F}_{2^r})$ and keep **only** $(a, t)$ inside `B_core` ($2r$ internal bits, **independent of $m$**!), where $t = \bigoplus_{j=0}^{m-1} X_j a^j \in \mathbb{F}_{2^r}$. Because $\sum_{j=0}^{m-1}(\tilde{X}_j \oplus X_j)a^j = 0$ is a nonzero degree-$\le(m-1)$ polynomial over $\mathbb{F}_{2^r}$, it has at most $m - 1$ roots:
  $$
   \boxed{\max_{\tilde{X} \ne X} \Pr_{a \sim \mathrm{Unif}(\mathbb{F}_{2^r})}\!\left[h_a(\tilde{X}) = h_a(X)\right] \;\le\; \frac{m - 1}{2^r}.}
  $$
  - **Exhaustive `GF(16)` Verification ($r = 4$):**
    - $m = 2$ ($8$ external bits, `255` nonzero forgeries $\times 16$ keys): exact max undetected forgery $= \mathbf{\frac{1}{16} = 6.25\%}$.
    - $m = 3$ (**`12` external bits authenticated with ONLY `8` internal key+tag bits $< 12$!**, exhaustive over all `4,095` nonzero forgeries $\times 16$ keys $= \mathbf{65,520}$ pairs): exact max undetected forgery $= \mathbf{\frac{2}{16} = \frac{1}{8} = 12.5\%}$ (vs **`100%`** unauthenticated!).

### 3.3 CE-2 — Over-Engineered Tool Setup ($H < H_{\rm tool}^*$) & Fragile Tool Ceiling

Take bare-handed rate $v_{\rm bare} = 1$, tool setup $d_{\rm setup} = 6$ ticks, direct fabrication cost $C_{\rm tool} = 4$, gross rate $v_{\rm tool} = \frac52$, wear $c_{\rm wear} = \frac12$ (net rate $2$, advantage $\Delta v_{\rm tool} = 1$):
- **Exact Amortization Horizon:** $H_{\rm tool}^* = \frac{6(2) + 4}{1} = \mathbf{16}$ **ticks**; exact durability ceiling $p_{\rm brk}^* = \frac{1}{6(1)+4} = \mathbf{\frac{1}{10}}$ (`10%/tick`).
- **Short Horizon $H = 10 < 16$ (Over-Engineered Setup):** Bare-handed earns **`10`**, whereas building the tool earns $(10 - 6)(2) - 4 = \mathbf{4}$ (**`-6` = `60%` net burn!**).
- **Exact Boundary Tie $H = 16$:** Both earn **`16`** (Axiom III retains bare-handed).
- **Long Horizon $H = 30 > 16$:** Tool earns $(30 - 6)(2) - 4 = \mathbf{44}$ vs bare **`30`** (**`+14` gain, `22/15 ≈ 1.467×`**).
- **Fragile Tool ($p_{\rm brk} = \frac{1}{10} = p_{\rm brk}^*$):** Even at $H = 1,000$ ticks, net surplus remains strictly negative (`-(9/10)^994 * 10 < 0`), whereas durable $p_{\rm brk} = \frac{1}{20} < \frac{1}{10}$ turns strictly positive by $H = 30$.

---

## 4. Exact Cold Verification Summary (`checks/external_memory_and_tools.py`)

Running `python -I -B research/jepa/checks/external_memory_and_tools.py` executes **`4,866` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, zero NumPy/SciPy/PyTorch) with **`0` discrepancies** (`EXIT=0`):
- **Theorem A (`416` checks):** Exact $T$-tick BSC composition (`105` checks), retention threshold flips (`9`), exhaustive $2^3$ Rep-3 & $2^7$ Hamming `[7,4,3]` checks (`9`, exact `3439/10000` vs `93559/625000`), U-shaped window `[5, 16]` (`35`), exhaustive `256`-input `[8,4,4]` Hamming-ball floor (`11/64` bit, `15/16` block), and `2,048`-query bounded-core external notepad check (`0/2048` errors).
- **Theorem B (`91` checks):** Exhaustive $2^k$ action-word empowerment audit (`1.0b` bare vs `0.0 -> 1.0 -> 2.0b` tool obeying $\le k A$, plus $r$-bit scaling), exact $H_{\rm tool}^*$ rational grid (`48`), and exact geometric breakage ceiling $p_{\rm brk}^*$ (`6`).
- **Counterexamples CE-1a/1b & CE-2 (`4,359` checks):** CE-1a stone/full/comp3/noisy + Rep-3 rescue (`4`), CE-1b exhaustive `255` (`m=2`: `1/16`) + `4,095` (`m=3`: `1/8`, `65,520` key-forgery pairs) `GF(16)` MAC checks (`4,350`), and CE-2 over-engineered & fragile tool checks (`5`).


---

## 5. `[Implementation Proposal]` Operator Blueprint (`ExternalMemoryAndToolViabilityGate`, Layer 2A / 2B)

*Scope Note:* The two operator specifications below are **implementation proposals** translating Theorems A–B into `OCCAM-FLOW` strictly within Axioms I–III without modifying any frozen Layer 1 / Layer 2A file or `C29`'s Minimal Immutable Kernel $\mathcal{K}_{\min}$.

1. **Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `ExternalMemoryAndToolViabilityGate` (proposed `op_id="L2A.external_memory_and_tool_gate"`):**
   - **External-Memory Admission Gate (Theorem A):**
     1. Compute exact $T$-tick decay $q_T(\hat{p}_{\rm ext}) = \frac{1 - (1 - 2\hat{p}_{\rm ext})^T}{2}$ and reject uncoded offloading whenever $q_T \ge \delta_{\rm req}$ (checking ECC codes `Rep-3` / `Hamming [7,4,3]` when $B_{\rm ext}$ allows, and rejecting unconditionally when $B_{\rm ext}(1 - h_2(q_T)) < (1-\delta_{\rm req})H_{\rm msg} - h_2(\delta_{\rm req})$).
     2. Enforce economic offloading $c_{\rm io}(n) + w\,\mathrm{Err}_{\rm code}(q_T) < T\lambda_{\rm core}(H_{\rm msg} - b_{\rm ptr})$ whenever $H_{\rm msg} \le B_{\rm core}$; when $H_{\rm task} > B_{\rm core}$ (super-capacity regime), approve external pointer offloading iff $1 + \lceil\log_2 B_{\rm ext}\rceil + 2r_{\rm MAC} \le B_{\rm core}$.
     3. **Tamper-Detection Guard (`C29` / CE-1b):** Under adversarial/shared external media, allocate $2r_{\rm MAC}$ bits inside `FlatBitPool` for key+tag $(a, h_a(X))$ over $\mathbb{F}_{2^r}$ (certifying forgery risk $\le (m-1)/2^r$); any tag mismatch triggers immediate Layer 2A `RestartSupermartingaleR` quarantine of the external notepad!
   - **Tool-Use Admission Gate (Theorem B):**
     1. Verify multi-step `C05` empowerment lift $B_\lambda^{(k), \rm tool} > B_\lambda^{(k), \rm bare}$ on $k > d_{\rm setup} + B_{\rm bare}/A$ while keeping $d_{\rm setup} + d_{\rm back} \le B_{\rm safe}$ (`C33`).
     2. Enforce exact amortization $H > H_{\rm tool}^* = \frac{d_{\rm setup}(v_{\rm tool} - c_{\rm wear}) + C_{\rm tool}}{\Delta v_{\rm tool}}$ AND structural durability $\hat{p}_{\rm brk} < p_{\rm brk}^* = \frac{\Delta v_{\rm tool}}{d_{\rm setup} v_{\rm bare} + C_{\rm tool}}$.
2. **Layer 2B (`L2B_Adaptive`, `mutable_online=True`) — `StigmergyAndToolController` (proposed `op_id="L2B.stigmergy_tool_controller"`):**
   - Online estimator measuring external substrate damping/decay $\hat{p}_{\rm ext}$ and tool breakage rate $\hat{p}_{\rm brk}$ via held-out canary marks (`C21`/`C33`), selecting the minimum-cost storage tier (`Internal` vs `Compressed` vs `External Uncoded / ECC + MAC`) and submitting candidate external-memory / tool-setup edits to `L2A.external_memory_and_tool_gate`.
   - **Runtime Falsification Checks:**
     - `F1` (**Canary Decay Audit**): Periodically read back a dedicated canary register in $S_{\rm ext}$; if empirical flip rate crosses $p_{\rm ext}^*$, revoke offloading immediately.
     - `F2` (**MAC Integrity Audit**): Reject any external recall with $h_a(\tilde{X}) \ne t$ (`0` silent corruption accepted on tag mismatch).
     - `F3` (**Tool Setup Burn Audit**): Log realized $(H - d_{\rm setup})\Delta v_{\rm tool} - (d_{\rm setup} v_{\rm bare} + C_{\rm tool})$ across tool episodes to falsify over-engineered setups (CE-2).

---

## 6. Developmental Trend & Honest Proved-vs-Open Boundaries

- **Inevitable Developmental Trend Under Axioms I–III (Zero 4th Axiom):** As task state complexity $H_{\rm task}$ grows past fixed internal `B_core` and task horizons $H, T$ grow long inside a world containing high-damping external matter (`C23`: $b_{\rm ext} \gg b_{\rm agent}$), Axiom III's cost-minimization + Axiom II's finite-capacity ceiling **mathematically force** a bounded agent through three transitions: (1) pure internal `FlatBitPool` retention ($T < T_{\min}$, $H_{\rm task} \le B_{\rm core}$), (2) authenticated high-damping **external memory / stigmergy** ($T \in [T_{\min}, T_{\rm fid}^*]$ or $H_{\rm task} > B_{\rm core}$, using $O(\log B_{\rm ext})$ pointer + $2r$ MAC bits), and (3) **persistent physical tool use** ($H > H_{\rm tool}^*$, $p_{\rm brk} < p_{\rm brk}^*$) expanding multi-step reachability strictly inside fixed 1-tick port width $L$.

| Claim Class | Exact Boundary |
| :--- | :--- |
| **Proved (`Exact Identity`, `Boundary`, `Conditional Theorem`)** | Exact $T$-tick BSC flip $q_T(p_{\rm ext})$; exact fidelity $p_{\rm ext}^*(T, \delta_{\rm req})$, Rep-3 / Hamming `[7,4,3]` ECC laws, and Fano capacity floor; exact economic offloading & U-shaped window $[T_{\min}, T_{\rm fid}^*]$; exact super-capacity Hamming-ball floor (`11/64`, `15/16`) vs `0/2048` external pointer; exact `GF(2^r)` polynomial MAC forgery bound $(m-1)/2^r$; strict Axiom-I conservation $B_\lambda^{(k)} \le kA$ with tool expansion $B_\lambda^{(k),\rm tool} > B_\lambda^{(k),\rm bare}$; exact $H_{\rm tool}^*$ and breakage ceiling $p_{\rm brk}^*$. |
| **Open / Conditional Outside Present Scope** | **(1) Autonomous physical tool discovery / invention:** Theorem B prices *when* to build/use a discovered tool $S_{\rm tool}$ and bounds its empowerment lift; discovering novel continuous tool affordances from raw pixels without pre-labeled tool registers requires coupling `C31` (object slots) + `C33` (multi-step probing). **(2) Correlated / bursty external erasure & multi-agent shared stigmergy:** Correlated noise or cooperative multi-agent external ledgers extend i.i.d. $\mathrm{BSC}(p_{\rm ext})$ to `C29` protocol games. **(3) Active external memory refresh cycles:** Periodically reading and rewriting $S_{\rm ext}$ every $\tau < T_{\rm fid}^*$ ticks extends $T_{\rm fid}^* \to \infty$ at added refresh I/O cost $\lfloor T/\tau \rfloor c_{\rm io}$ (straightforward extension of A1–A2). |
