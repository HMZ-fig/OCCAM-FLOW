# Unknown-Delay Causal Credit Assignment & Event-Triggered Adaptive Causal Port Under Axioms I–III

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms), building on `C01`, `C03`, `C06`, `C07`, `C27`, and `C28`, with explicitly declared delay-channel and event-comparator premises (§0).
> **Cold Verification.** [`checks/delayed_credit_and_event_port.py`](../checks/delayed_credit_and_event_port.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `760` exact checks, `0` discrepancies, `EXIT=0`).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Meta-Theory §2.1](../../Meta/META_THEORY.md#21-three-axioms) · [Reserving Capacity (`C03`)](RESERVING_CAPACITY.md) · [Paid (`C06`)](PAID.md) · [Quiet Grid (`C07`)](QUIET_GRID.md) · [Compute-Bounded Ledger (`C27`)](COMPUTE_BOUNDED_LEDGER.md) · [Sparse Higher-Order & Binding (`C28`)](SPARSE_HIGHER_ORDER_AND_BINDING.md)

## Position in the Theory Tower

| Question | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| How much sliding memory and how many probes are needed to assign credit to an **unknown** action delay $D^* \in \{1,\dots,D_{\max}\}$? | [`THEORY_CANON.md`](../../Meta/THEORY_CANON.md) (`C01`, `C06`, `C07`, `C28`) | Action $U_{t-D^*}$ drives $Y_t$ at unknown lag $D^*$ amidst confounding intermediate actions & noise (replacing fixed known 1-tick delay). | Pre-identification requires exact $D_{\max}\cdot A$ bits vs $D^* A$ (continuous pipe) or $2\lceil\log_2 D_{\max}\rceil+A$ (event port) after identification; De-Bruijn probes identify $D^*$ in exact $\lceil\log_2 D_{\max}\rceil$ obs ticks and antipodal m-seq/Walsh-Hadamard deconvolve confounded FIR lags with `0` cross-talk, whereas periodic probes suffer exact aliasing (`CE-2`). |
| When should an Axiom I causal port abandon uniform polling for an **event-triggered** adaptive clock? | [`RESERVING_CAPACITY.md`](RESERVING_CAPACITY.md) (`C03`) & [`COMPUTE_BOUNDED_LEDGER.md`](COMPUTE_BOUNDED_LEDGER.md) (`C27`) | Replace uniform every-tick bath writes & inference by innovation-triggered ticks ($|\Delta y_t|\ge\theta_{\rm ev}$) plus a mandatory watchdog heartbeat every $T_{\max}$ ticks. | Exact renewal rate $p_{\rm eff}=\frac{p_{\rm ev}}{1-(1-p_{\rm ev})^{T_{\max}}}$ extends `C03` clean-bath longevity to $N_b^{\rm ev}=N_b/p_{\rm eff}$, strictly dominates uniform polling iff $p_{\rm eff}<p_{\rm eff}^*$, and cures unbounded sub-threshold drift (`CE-1`) with exact convex optimal watchdog $T_{\max}^*$. |

---

## 0. Axiom I–III Realizations & Explicitly Declared Premises

Under Axioms I–III (`META_THEORY.md` §2.1):
- **Axiom I (`Causal Port`) & Clean Bath (`C01`, `C03`):** Every active port tick consumes $(A+D)$ bits of clean bath $B_{\rm bath}$, bounding the active clean-bath horizon to $N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$ writes. Raw port observations satisfy $Y_t = Z_t \oplus Z_{t-1}^+$.
- **Axiom II–III (`Reversible Cut` & `FlatBitPool`):** Every resident state register, delay line ($|\alpha_e| = d_e w_e$ bits), watchdog counter, and per-tick operation count (`C27`) is explicitly billed inside $B_{\rm core}$ and the additive serial work ledger (`META_THEORY.md` §1).

We explicitly declare two structural premises (never hidden inside Axioms I–III):

1. **Unknown-Delay Reversible Shift-Register Environment (Part I):** Inside the clean bath window $T \le N_b$, the environment maintains a reversible delay line $R_t = (R_t^{(1)}, \dots, R_t^{(D_{\max})}) \in (\{0,1\}^A)^{D_{\max}}$ updated by $R_t^{(1)} = U_{t-1}$, $R_t^{(d)} = R_{t-1}^{(d-1)}$ ($2 \le d \le D_{\max}$, pushing $R_{t-1}^{(D_{\max})}$ into the clean bath $B_t$), so $R_t^{(d)} = U_{t-d}$ for $t \ge d$. We analyze two exact causal response channels:
   - **Single-Lag Delayed Channel (Noiseless or Binary Symmetric Noise):** $Y_t = U_{t - D^*} \oplus E_t$ with unknown $D^* \in \{1, \dots, D_{\max}\}$ and independent $E_t \sim \mathrm{Bern}(\varepsilon)^{\otimes A}$ ($\varepsilon \in [0, \frac12)$).
   - **Confounded Multi-Lag FIR Superposition Channel (Bipolar Actions $u_t \in \{-1, +1\}$):**
     $$Y_t = c_0 + \sum_{d=1}^{D_{\max}} h_d\, u_{t-d} + \eta_t, \qquad h \in \mathbb Q^{D_{\max}}, \quad c_0 \in \mathbb Q,$$
     where unknown constant sensor bias $c_0$ and arbitrary non-zero intermediate-lag couplings $h_d$ ($d \ne D^*$) physically confound the target lag $h_{D^*}$, alongside zero-mean independent noise $\eta_t$ ($\mathrm{Var}(\eta_t)=\sigma^2$).

2. **Event-Triggered Adaptive Causal Port with Watchdog Heartbeat (Part II):** Let physical base ticks occur at $t = 1, 2, \dots$. Rather than forcing an active bath write and full $C_{\rm run}$-op inference (`C27`) on every base tick, a lightweight boundary comparator of **explicitly billed** per-tick cost $C_{\rm trig} \in [0, C_{\rm run})$ ops and an explicitly billed $\lceil \log_2 T_{\max} \rceil$-bit watchdog counter $\tau_{\rm idle} \in \{0, \dots, T_{\max}-1\}$ (amortized rent $c_{\rm wd} \ge 0$ per base tick) emit an active port tick ($e_t = 1$: consume $(A+D)$ bath bits, execute $C_{\rm run}$ ops, reset $\tau_{\rm idle} \leftarrow 0$ and reference $y_{\rm last} \leftarrow y_t$) iff:
   $$e_t = \mathbf{1}\!\Big\{\, |\Delta y_t| \ge \theta_{\rm ev} \;\lor\; \tau_{\rm idle} = T_{\max} - 1 \,\Big\},$$
   where $\Delta y_t$ is either the **reference-anchored innovation** $y_t - y_{\rm last}$ or the **step-delta (incremental) innovation** $y_t - y_{t-1}$ (contrasted sharply in §2.3 `CE-1`). On silent ticks ($e_t = 0$), the boundary executes $\mathrm{id}$ (`0` bath bits consumed, `0` core inference ops, only comparator cost $\kappa C_{\rm trig}$ paid), increments $\tau_{\rm idle} \leftarrow \tau_{\rm idle} + 1$, and holds $\hat{y}_t = y_{\rm last}$.

---

## 1. Theorem A — Unknown-Delay Causal Credit Assignment ($D^* \in \{1, \dots, D_{\max}\}$)

### 1.1 [Conditional Theorem] Exact Minimum Sliding-Window Memory Lower Bound

*Extra Premises:* Axiom I–III shift-register port (§0) with width-$A$ action alphabet $\{0,1\}^A$, unknown fixed lag $D^* \in \{1, \dots, D_{\max}\}$, and arbitrary fresh external/exploratory action streams $U_0, U_1, \dots \in \{0,1\}^A$.

1. **Before $D^*$ Is Identified (Worst-Case Simultaneous Lag-Readiness Bound):** To maintain lossless credit attribution across all candidate lags $d \in \mathcal{D}_{\rm live} \subseteq \{1, \dots, D_{\max}\}$ (or zero-error prediction of $Y_t = U_{t - D^*}$ over all consistent $D^* \in \mathcal{D}_{\rm live}$), any internal core state $M_{t-1}$ in `FlatBitPool` must satisfy:
   $$
    \boxed{B_{\rm win}^{\rm unknown}(\mathcal{D}_{\rm live}) \ge |\mathcal{D}_{\rm live}| \cdot A \text{ bits},
    \qquad
    \text{in particular } B_{\rm win}^{\rm unknown} \ge D_{\max} \cdot A \text{ bits at } \mathcal{D}_{\rm live} = \{1, \dots, D_{\max}\}.}
   $$
   *Proof.* There are $2^{|\mathcal{D}_{\rm live}| A}$ distinct action tuples $(u_{t-d})_{d \in \mathcal{D}_{\rm live}}$. By Pigeonhole Principle, any resident state of $< |\mathcal{D}_{\rm live}| A$ bits merges two distinct tuples $u \ne u'$ differing at some lag $d_0 \in \mathcal{D}_{\rm live}$ ($u_{t-d_0} \ne u'_{t-d_0}$). Under $D^* = d_0$, the decoder cannot distinguish $Y_t = u_{t-d_0}$ from $Y_t = u'_{t-d_0}$ (strictly positive prediction/attribution error). Exact equality is attained by Axiom III's $D_{\max}$-stage shift register ($|\alpha_e| = D_{\max} A$ bits). $\square$

2. **After $D^*$ Is Identified (Exact Post-Identification Dichotomy):** Once $D^*$ is uniquely certified:
   - **Lag-Pointer Storage Alone:** Exact $\lceil \log_2 D_{\max} \rceil$ bits (recording the binding $D^* \in \{1, \dots, D_{\max}\}$).
   - **Event-Triggered / Sparse-Command Port** (inter-action gap $\ge D^*$, at most one command in flight — Theorem B): total live credit memory collapses **exponentially** from $D_{\max} A$ bits to
     $$
      \boxed{B_{\rm event}^{\rm post} = 2\lceil \log_2 D_{\max} \rceil + A = O(\log_2 D_{\max} + A)\text{ bits}}
     $$
     (lag pointer $D^*$, countdown clock $\tau_{\rm lag} \in \{0,\dots,D^*-1\}$, and the single active command $U$; e.g. at $D_{\max}=64, A=4$: `256` bits $\to$ `16` bits = **`16×` compression**).
   - **Continuous Full-Rate i.i.d. Fresh-Action Pipe** (a fresh arbitrary $A$-bit command $U_t$ issued every single tick): all $D^*$ commands $U_{t-D^*}, \dots, U_{t-1}$ remain simultaneously in flight, so by Pigeonhole the exact tight post-identification buffer width is
     $$
      \boxed{B_{\rm pipe}^{\rm post} = D^* \cdot A \text{ bits} \qquad (\text{saving exact } (D_{\max} - D^*) A \text{ bits; provably incompressible below } D^* A).}
     $$

### 1.2 [Conditional Theorem] Optimal Structured Lag-Identification Probes (Zero Confounding Cross-Talk)

*Extra Premises:* Clean bath window $T \le N_b$ (§0); unknown initial delay-line state $R_0$ (probes never rely on $t < 0$, requiring $D_{\max}$ warm-up actions before the first aligned observation tick $t = D_{\max}$).

1. **Noiseless Single-Lag Optimal Identification via De-Bruijn Sequence $B(2^A, K^*)$:** Issuing actions $u_0, \dots, u_{D_{\max}+K-2} \in \{0,1\}^A$ and reading $K$ observations $Y_{D_{\max}}, \dots, Y_{D_{\max}+K-1}$ yields candidate signature $y^{(d)} = (u_{D_{\max}-d}, \dots, u_{D_{\max}+K-1-d}) \in (\{0,1\}^A)^K$ for lag $d$.
   - **Exact Information-Theoretic Lower Bound:** Unique identification of all $D_{\max}$ lags requires $2^{K A} \ge D_{\max} \iff K \ge K^* := \lceil (\log_2 D_{\max})/A \rceil$ observation ticks. (Verified exhaustively across all $2^{D_{\max}+K-1}$ binary sequences for $(D_{\max}, K) \in \{(4,1), (5,2), (8,2)\}$: `100%` collide when $K < K^*$!)
   - **Exact Attainment:** The length-$(D_{\max} + K^* - 1)$ linear prefix of a cyclic De-Bruijn sequence $B(2^A, K^*)$ makes all $D_{\max}$ sliding $K^*$-windows **pairwise distinct**, resolving exact $\log_2 D_{\max}$ bits (`100%` identification) in **exact $K^* = \lceil (\log_2 D_{\max})/A \rceil$ observation ticks** (e.g., $A=1, D_{\max}=8 \implies K^* = 3$ obs ticks, `10` total actions; $A=2, D_{\max}=16 \implies K^* = 2$ obs ticks, `17` actions via quaternary $B(4,2)$).

2. **Confounded Multi-Lag FIR Deconvolution via Antipodal Primitive-LFSR m-Sequence Switchback ($O(D_{\max})$ Streaming):** Let $m_0, \dots, m_{L-1} \in \{+1, -1\}$ be a primitive-LFSR m-sequence of period $L = 2^r - 1 \ge D_{\max}$ ($0 \mapsto +1, 1 \mapsto -1$, so $\sum_{t=0}^{L-1} m_t = -1$). Over ticks $t \in [D_{\max}, D_{\max}+L-1]$:
   - **Exact Two-Level Gram Matrix & Sherman–Morrison Inverse:**
     $$
      \boxed{G_{d,d'} = \sum_{t=D_{\max}}^{D_{\max}+L-1} m_{(t-d)\bmod L}\, m_{(t-d')\bmod L}
      = (L+1)\delta_{d,d'} - 1,}
      \qquad
      \det(G) = (L+1)^{D_{\max}-1}(L+1-D_{\max}) > 0,
     $$
     with exact rational inverse $G^{-1} = \frac{1}{L+1}\!\big(I_{D_{\max}} + \frac{1}{L+1-D_{\max}}\mathbf{1}\mathbf{1}^\top\big)$.
   - **Exact Zero Cross-Talk & Zero DC Bias (Antipodal Pair $+m, -m$):** Run one streaming block with $u_t^{(+)}=+m_{t\bmod L}$ and one antipodal block with $u_t^{(-)}=-m_{t\bmod L}$, form $\Delta Y_t := \frac12(Y_t^{(+)} - Y_t^{(-)})$ (cancelling any unknown constant offset $c_0$ identically!), and apply the shifted filter:
     $$
      \boxed{\hat{h}_d^{\rm mseq} := \frac{1}{L+1}\sum_{t=D_{\max}}^{D_{\max}+L-1} \big(m_{(t-d)\bmod L} - 1\big)\,\Delta Y_t = h_d + \bar{\xi}_d \qquad (\forall\, d \in \{1, \dots, D_{\max}\}),}
     $$
     since $\sum_t (m_{t-d}-1) m_{t-d'} = (L+1)\delta_{d,d'}$ **identically**! Single-cycle noise variance is $\frac{2}{L+1}\sigma^2$ ($\frac{1}{L+1}\sigma^2$ for the antipodal pair). On a noisy `BSC(\varepsilon)` single-lag channel, every distinct lag pair $d_1 \ne d_2$ achieves the exact equidistant simplex Hamming separation $d_H = \frac{L+1}{2}$ (at $L=7, \varepsilon=\frac18$: exact pairwise ML error $\frac{11}{256} \approx 4.30\%$ vs $50\%$ under periodic aliasing!).

3. **Walsh–Hadamard Block Switchback (Strictly Diagonal $G = M \cdot I_{D_{\max}}$ & Cramér–Rao Optimality):** For $M = 2^{\lceil \log_2(D_{\max}+1) \rceil}$, take columns $1, \dots, D_{\max}$ of the Sylvester Hadamard matrix $H_M \in \{+1,-1\}^{M\times M}$. In epoch $e \in \{0,\dots,M-1\}$, emit prefix $u_{e, D_{\max}-d} = H_M[e, d]$ ($d=1,\dots,D_{\max}$) and read $Y_e = Y_{e, D_{\max}}$. Then $\sum_e H_M[e, d] = 0$ (exact zero DC bias), $G = M \cdot I_{D_{\max}}$ (literally diagonal), and
   $$
    \boxed{\hat{h}_d^{\rm WH} := \frac{1}{M}\sum_{e=0}^{M-1} H_M[e, d]\, Y_e = h_d + \frac{1}{M}\sum_{e=0}^{M-1} H_M[e, d]\,\eta_e,
    \qquad
    \mathrm{Var}(\hat{h}_d^{\rm WH}) = \frac{\sigma^2}{M}\;\;(\text{exact Cramér–Rao bound}).}
   $$

| Probe Sequence | Action Ticks | Obs Ticks | Confounded FIR Cross-Talk | Unknown DC Offset $c_0$ | Noise Variance ($\sigma^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **De-Bruijn $B(2^A, K^*)$** | $D_{\max} + K^* - 1$ | **$K^* = \lceil \frac{\log_2 D_{\max}}{A}\rceil$** | Single-lag only | Needs known map | Sensitive (noiseless optimal) |
| **Antipodal m-Sequence (`+m/-m`)** | $2(D_{\max} + L) = O(D_{\max})$ | $2L$ (streaming, `0` resets) | **Exact `0`** | **Exact `0`** | $\sigma^2 / (L + 1)$ |
| **Walsh–Hadamard Block ($H_M$)** | $M \cdot D_{\max}$ | $M$ aligned readouts | **Exact `0` ($G = M I$)** | **Exact `0`** | **$\sigma^2 / M$ (Cramér–Rao)** |

### 1.3 [Sharp Counterexample / Failure Boundary — CE-2] Periodic Action-Cadence Lag Aliasing

Suppose an agent probes with **any** period-$P$ action cadence $u_{t+P} = u_t$ with $P < D_{\max}$ (e.g., naive alternating switchback $+1, -1, +1, -1, \dots$ with $P = 2$). Then for every lag pair $D_1, D_2 \in \{1, \dots, D_{\max}\}$ with $D_2 \equiv D_1 \pmod P$ (in particular $D_2 = D_1 + P$), $u_{t-D_2} = u_{t-D_1}$ for **every** $t \ge D_{\max}$:
- The induced infinite-horizon response distributions are **literally identical** ($\mathrm{TV} = 0$, $D_{\rm KL} = 0$, exact `0` distinguishing bits inside each residue class!).
- The FIR Gram matrix $G$ is rank-deficient ($\mathrm{rank}(G) \le P < D_{\max}$, $\det(G) = 0$), making multi-lag deconvolution algebraically unidentifiable regardless of horizon $T \to \infty$.
- **Verified Concrete Instance ($D_{\max} = 8$, $P = 2$ alternating probe over $T = 100$ ticks):** Lags collapse permanently into two indistinguishable residue classes $\{1, 3, 5, 7\}$ and $\{2, 4, 6, 8\}$; identifying mutual information is capped at **exact `1.0` bit out of `3.0` bits** (`2.0` bits lost forever!), and Bayes accuracy is capped at **exact $\frac14 = 25\%$** (vs `100%` in `3` obs ticks via De-Bruijn $B(2,3)$, and full rank `8` with exact `0` cross-talk via $L=15$ antipodal m-sequence / $M=16$ Walsh–Hadamard!).

---

## 2. Theorem B — Event-Triggered Adaptive Causal Port Under `C03` & `C27`

### 2.1 [Exact Identity] Renewal Effective Trigger Rate, Markov Stationarity, & `C03` Bath Longevity

Consider a sparse/bursty innovation stream over base ticks $t = 1, 2, \dots$: independently on each tick, a large supra-threshold causal event ($|\Delta y_t| \ge \theta_{\rm ev}$) arrives with rational probability $p_{\rm ev} \in \mathbb Q \cap [0, 1]$, and with probability $q := 1 - p_{\rm ev}$ a sub-threshold quiet tick occurs ($|\Delta y_t| < \theta_{\rm ev}$). Under the hybrid event-triggered port $\Pi_{\rm ev}(\theta_{\rm ev}, T_{\max})$ (§0), the idle counter $\tau_{\rm idle} \in \{0, 1, \dots, T_{\max}-1\}$ forms an exact $T_{\max}$-state finite Markov chain (advancing $k \to k+1$ with prob $q$ for $k < T_{\max}-1$, resetting $k \to 0$ with prob $p_{\rm ev}$, and forcing a watchdog reset $T_{\max}-1 \to 0$ with prob $1$).

1. **Exact Effective Trigger Rate & Stationary Law (Exact in $\mathbb Q$):** The inter-event gap $L_{\rm gap} \in \{1, \dots, T_{\max}\}$ satisfies $P(L_{\rm gap} \ge k) = q^{k-1}$ ($1 \le k \le T_{\max}$), giving $\mathbb E[L_{\rm gap}] = \sum_{k=0}^{T_{\max}-1} q^k$ and exact stationary distribution $\pi_k = p_{\rm eff}\, q^k$ ($0 \le k \le T_{\max}-1$) with **exact effective trigger probability**:
   $$
    \boxed{
    p_{\rm eff}(p_{\rm ev}, T_{\max}) := \frac{1}{\mathbb E[L_{\rm gap}]}
    = \begin{cases}
      \dfrac{p_{\rm ev}}{1 - (1 - p_{\rm ev})^{T_{\max}}}, & p_{\rm ev} > 0, \\[8pt]
      \dfrac{1}{T_{\max}}, & p_{\rm ev} = 0,
      \end{cases}
    \qquad p_{\rm eff} \in \left[\frac{1}{T_{\max}},\, 1\right] \cap \mathbb Q.}
   $$
   For every $T_{\max} \ge 2$, $p_{\rm eff}(p_{\rm ev}, T_{\max})$ is **strictly increasing** in $p_{\rm ev}$ (since $\mathbb E[L_{\rm gap}] = 1 + \sum_{k=1}^{T_{\max}-1}(1-p_{\rm ev})^k$ is strictly decreasing), and $\lim_{T_{\max}\to\infty} p_{\rm eff}(p_{\rm ev}, T_{\max}) = p_{\rm ev}$.

2. **Exact `C03` Clean-Bath Wall-Clock Longevity Extension:** Since each active port tick consumes $(A+D)$ bath bits out of $B_{\rm bath}$ ($N_b = \lfloor B_{\rm bath}/(A+D)\rfloor$ active writes), the exact expected clean-bath wall-clock horizon is:
   $$
    \boxed{N_b^{\rm ev}(p_{\rm ev}, T_{\max}) := N_b \cdot \mathbb E[L_{\rm gap}] = \frac{N_b}{p_{\rm eff}(p_{\rm ev}, T_{\max})} \in [N_b,\; T_{\max}\, N_b],
    \qquad
    \lim_{T_{\max}\to\infty} N_b^{\rm ev} = \frac{N_b}{p_{\rm ev}}.}
   $$

3. **Exact Stationary Missed-Impulse Distortion Bounds:** For any idle-age distortion profile $d(k)$ with $d(0) = 0$ on active ticks, $\bar D_{\rm ev} = \sum_{k=0}^{T_{\max}-1} \pi_k d(k)$:
   - *Reference-anchored bounded sub-threshold miss* ($d(k) = d_{\rm sub}$ for $k \ge 1$): $\boxed{\bar D_{\rm ev}^{\rm ref}(p_{\rm ev}, T_{\max}) = (1 - p_{\rm eff})\, d_{\rm sub}.}$
   - *Step-delta cumulative sub-threshold drift* ($d(k) = k\,\delta_{\rm sub}$ for $|\delta_t| \le \delta_{\rm sub} < \theta_{\rm ev}$):
     $$\boxed{\bar D_{\rm ev}^{\rm drift}(p_{\rm ev}, T_{\max}) = p_{\rm eff}\,\delta_{\rm sub}\sum_{k=1}^{T_{\max}-1} k(1-p_{\rm ev})^k \le \frac{T_{\max}-1}{2}\,\delta_{\rm sub} < \frac{T_{\max}-1}{2}\,\theta_{\rm ev}.}$$

### 2.2 [Conditional Theorem] Exact Dominance Threshold $p_{\rm eff}^*, p_{\rm ev}^*$ & Optimal Watchdog Period $T_{\max}^*$

*Extra Premises:* §0 Event-Triggered Port accounting with `C03` bath-tick shadow price $\gamma_{\rm bath} \ge 0$, `C27` compute work price $\kappa \ge 0$, core inference ops $C_{\rm run} > C_{\rm trig} \ge 0$ (always-on comparator ops), predictive distortion weight $w > 0$, bounded silent-tick miss loss $d_{\rm sub} \ge 0$, and amortized watchdog register rent $c_{\rm wd} \ge 0$ per base tick.

Compare per-base-tick costs of Uniform Polling ($J_{\rm unif} = \gamma_{\rm bath} + \kappa C_{\rm run}$) vs. Event-Triggered Port ($J_{\rm ev} = \kappa C_{\rm trig} + c_{\rm wd} + p_{\rm eff}(\gamma_{\rm bath} + \kappa C_{\rm run}) + (1 - p_{\rm eff}) w\, d_{\rm sub}$):

1. **Exact Effective Activity Threshold $p_{\rm eff}^*$ & Activity-Rate Threshold $p_{\rm ev}^*(T_{\max})$:** Subtracting yields $J_{\rm unif} - J_{\rm ev} = (1 - p_{\rm eff})(\gamma_{\rm bath} + \kappa C_{\rm run} - w\,d_{\rm sub}) - (\kappa C_{\rm trig} + c_{\rm wd})$.
   - If $\gamma_{\rm bath} + \kappa C_{\rm run} \le w\,d_{\rm sub}$, event-triggering **never** beats uniform polling for any $p_{\rm ev} \in [0, 1]$.
   - Otherwise ($\gamma_{\rm bath} + \kappa C_{\rm run} > w\,d_{\rm sub}$), event-triggering **strictly dominates** uniform polling **if and only if**:
     $$
      \boxed{p_{\rm eff}(p_{\rm ev}, T_{\max}) < p_{\rm eff}^* := 1 - \frac{\kappa C_{\rm trig} + c_{\rm wd}}{\gamma_{\rm bath} + \kappa C_{\rm run} - w\, d_{\rm sub}}.}
     $$
   - **Watchdog Floor & Unique $p_{\rm ev}^*(T_{\max})$:** Because $p_{\rm eff} \ge 1/T_{\max}$, strict dominance requires $T_{\max} > 1/p_{\rm eff}^*$; whenever $T_{\max} > 1/p_{\rm eff}^*$, strict monotonicity of $p_{\rm eff}$ yields a unique critical arrival rate $p_{\rm ev}^*(T_{\max}) \in (0, p_{\rm eff}^*)$ (with exact rational closed forms $p_{\rm ev}^*(\infty) = p_{\rm eff}^*$ and $p_{\rm ev}^*(2) = 2 - 1/p_{\rm eff}^*$ whenever $p_{\rm eff}^* > \frac12$) such that $J_{\rm ev} < J_{\rm unif} \iff p_{\rm ev} < p_{\rm ev}^*(T_{\max})$.
   - **Hard Bath-Horizon Mission Regime ($H_{\rm mission} > N_b$):** Uniform polling exhausts the clean bath at tick $N_b < H_{\rm mission}$ (`C01`/`C26` bath overflow), whereas $\Pi_{\rm ev}$ survives the full mission in expectation iff $N_b^{\rm ev} \ge H_{\rm mission} \iff p_{\rm eff}(p_{\rm ev}, T_{\max}) \le N_b / H_{\rm mission}$.

2. **Exact Discrete Convex Optimal Watchdog Period $T_{\max}^*$ (Pure Sub-Threshold Drift $p_{\rm ev} = 0$):** Under cumulative sub-threshold drift $\delta_{\rm sub} > 0$, ignoring weak $\log T_{\max}$ register rent, the per-tick cost $g(T) = \frac{R_0}{T} + \frac{w\,\delta_{\rm sub}}{2}(T - 1)$ ($R_0 := \gamma_{\rm bath} + \kappa C_{\rm run}$) is **strictly convex on $\mathbb Z_{\ge 1}$** with forward difference $g(T+1) - g(T) = \frac{w\,\delta_{\rm sub}}{2} - \frac{R_0}{T(T+1)}$, so its exact global minimizer $T_{\max}^*$ is the smallest positive integer solving:
   $$
    \boxed{T_{\max}^*(T_{\max}^* + 1) \ge \frac{2(\gamma_{\rm bath} + \kappa C_{\rm run})}{w\,\delta_{\rm sub}}
    \qquad \left(\text{exact tie with } T_{\max}^* + 1 \text{ iff equality holds}\right).}
   $$
   *Proof.* Exact algebraic subtraction for (1) and exact discrete forward-difference monotonicity $\Delta g(T) \ge 0 \iff T(T+1) \ge 2 R_0/(w\delta_{\rm sub})$ for (2). $\square$

*Verified Exact `Fraction` Instances (`checks/delayed_credit_and_event_port.py`):*
- **Dominance Sweep:** With $C_{\rm run}=8, C_{\rm trig}=2, \gamma_{\rm bath}=1, \kappa=1, w=1, d_{\rm sub}=3, c_{\rm wd}=1$: $J_{\rm unif}=9$, **$p_{\rm eff}^* = \frac12$**. At $T_{\max}=2$, $p_{\rm eff}(0,2)=\frac12$ ties and all $p_{\rm ev}>0$ lose; at $T_{\max}=4$, $p_{\rm ev}=\frac14$ gives $p_{\rm eff}=\frac{64}{175}<\frac12$ and **$J_{\rm ev} = \frac{1434}{175} \approx 8.194 < 9$** (bath longevity $273.44$ vs $100$), while $p_{\rm ev}=\frac12$ gives $p_{\rm eff}=\frac{8}{15}>\frac12$ and **$J_{\rm ev} = \frac{46}{5} = 9.2 > 9$**. With lower overhead `ovh=1` ($p_{\rm eff}^* = \frac56$), $T_{\max}=2$ has exact threshold $p_{\rm ev}^*(2) = \frac45$.
- **Hard Bath Mission ($N_b=100, H_{\rm mission}=400$):** At $p_{\rm ev}=\frac1{10}, T_{\max}=10$, exact $N_b^{\rm ev} = \frac{6513215599}{10000000} \approx \mathbf{651.32} > 400$ (survives mission!), vs uniform bath exhaustion at tick `100`.
- **Optimal Watchdog $T_{\max}^*$:** For $w=\delta_{\rm sub}=1$: $R_0=10 \implies T_{\max}^*\in\{4,5\}$ (`cost = 4` vs uniform `10`, $2.5\times$ saving); $R_0=12 \implies$ unique **$T_{\max}^*=5$** (`cost = 22/5 = 4.4`); $R_0=21 \implies T_{\max}^*\in\{6,7\}$ (`cost = 6`).

### 2.3 [Sharp Counterexample / Failure Boundary — CE-1] Sub-Threshold Cumulative Drift Blindness

Consider a Type I step-delta comparator triggering on $|y_t - y_{t-1}| \ge \theta_{\rm ev}$ with $\theta_{\rm ev} = 1$, facing an adversary injecting constant sub-threshold drift $\delta = \theta_{\rm ev} - \epsilon = \frac{99}{100}$ on every tick for $T = 1{,}000$ ticks:
- **Without Watchdog Heartbeat ($T_{\max} = \infty$):** At every single tick, $|y_t - y_{t-1}| = \frac{99}{100} < 1$, yielding **exact `0` triggered events** while cumulative state drift explodes linearly to **$1000 \cdot \frac{99}{100} = 990$** (unbounded $T(\theta_{\rm ev} - \epsilon) \to \infty$!).
- **Exact Hybrid Watchdog Cure ($T_{\max} = 5$):** Enforcing $e_t = \mathbf{1}\{|y_t - y_{t-1}| \ge \theta_{\rm ev} \lor \tau_{\rm idle} = T_{\max}-1\}$ forces exact `200` resets across `1,000` ticks, sharply bounding worst-case drift for **all** $t \ge 0$ by
  $$
   \boxed{\sup_{t \ge 0} |y_t - \hat y_t| = (T_{\max}-1)\,\delta = \frac{99}{25} = \mathbf{3.96} \;<\; 4 = (T_{\max}-1)\,\theta_{\rm ev},}
  $$
  with exact average drift $\frac{T_{\max}-1}{2}\,\delta = \frac{99}{50} = \mathbf{1.98}$ (`500×` smaller final error than unguarded event-triggering!).

---

## 3. [Implementation Proposal] Quantifiable & Trainable Operator Blueprints

Both operators plug directly into Layer 2A (exact `Fraction` gates) and Layer 2B (adaptive scheduling) without modifying Layer 1 axioms (`FlatBitPool`, `LedgerJ`, `int4_packed_bits`).

### 3.1 `DelayedCreditSwitchbackAuditor` (Layer 2A Exact Lag Auditor + Layer 2B Delay-Shift Re-Binder)
- **Layer 2A (`Exact`):**
  1. **Aliasing Firewall (`audit_probe_aliasing`):** Before executing any probe sequence $u_{0:D_{\max}+K-2}$, checks that all $D_{\max}$ sliding $K$-windows are pairwise distinct (single-lag) or that the exact rational Gram matrix $G$ has full rank $D_{\max}$ ($\det(G) \ne 0$), deterministically blocking `CE-2` periodic lag aliasing before spending clean bath ticks.
  2. **Structured Probe Dispatch:** Selects De-Bruijn $B(2^A, \lceil (\log_2 D_{\max})/A \rceil)$ for minimal-observation single-lag identification ($K^* = \lceil (\log_2 D_{\max})/A \rceil$ obs ticks), Antipodal primitive-LFSR m-sequence (`+m/-m`, $L = 2^{\lceil \log_2(D_{\max}+1) \rceil}-1$) for streaming zero-cross-talk + zero-DC FIR deconvolution (`deconvolve_antipodal_mseq`), or Walsh–Hadamard $H_M$ blocks for diagonal Cramér–Rao-optimal lag attribution.
  3. **Post-Identification `FlatBitPool` Release:** Once `solve_ripr` (`C05`) certifies empowerment $B_\lambda > 0$ at the identified lag $D^*$ (`identify_single_lag`), immediately frees $(D_{\max} - D^*) A$ bits on a continuous fresh-action pipe, or frees $D_{\max} A - (2\lceil \log_2 D_{\max}\rceil + A)$ bits when paired with `EventTriggeredPortScheduler`.
- **Layer 2B (`Adaptive`):** Couples residual monitoring to `RestartSupermartingaleR` (`L2A.restart_supermartingale`); upon online refutation of the bound lag $D^*$, triggers a fresh antipodal m-sequence switchback block to re-bind $D_{\rm new}^*$ while keeping unrelated frozen organs in `OrganBank` intact (`C21`/`C28`).

### 3.2 `EventTriggeredPortScheduler` (Layer 2A Exact Mode & Watchdog Gate + Layer 2B Adaptive Threshold Tuner)
- **Layer 2A (`Exact`):**
  1. **Exact Threshold & Longevity Evaluator:** Computes exact `Fraction` $p_{\rm eff}(p_{\rm ev}, T_{\max})$, `C03` clean-bath longevity $N_b^{\rm ev} = N_b / p_{\rm eff}$, dominance threshold $p_{\rm eff}^* = 1 - \frac{\kappa C_{\rm trig} + c_{\rm wd}}{\gamma_{\rm bath} + \kappa C_{\rm run} - w\,d_{\rm sub}}$, and discrete convex optimal watchdog $T_{\max}^*$ solving $T(T+1) \ge \frac{2(\gamma_{\rm bath}+\kappa C_{\rm run})}{w\,\delta_{\rm sub}}$.
  2. **Port Mode Router (`choose_port_mode`):** Routes deterministically to `EVENT_TRIGGERED_MISSION_REQUIRED` when $H_{\rm mission} > N_b$ and $N_b^{\rm ev} \ge H_{\rm mission}$, `EVENT_TRIGGERED_COST_OPTIMAL` when $p_{\rm eff} < p_{\rm eff}^*$, or `UNIFORM_POLL` otherwise.
  3. **Hybrid Watchdog Trigger (`step_trigger`):** Emits $e_t = \mathbf{1}\{|y_t - y_{\rm last}| \ge \theta_{\rm ev} \lor \tau_{\rm idle} \ge T_{\max}-1\}$, billing $\lceil \log_2 T_{\max} \rceil$ counter bits in `FlatBitPool` and strictly guaranteeing worst-case drift $< (T_{\max}-1)\theta_{\rm ev}$ (`CE-1` immune).
- **Layer 2B (`Adaptive`):** Tracks empirical innovation rate $\hat{p}_{\rm ev}$ via EMA and updates bath shadow price $\gamma_{{\rm bath},t}$ via `PrimalDualAccuracyPressure` (`L2B.primal_dual_pressure`) to keep effective bath burn $\hat{p}_{\rm eff} \le N_b / H_{\rm mission}$ while respecting the hard drift envelope $\Delta_{\max} = (T_{\max}-1)\theta_{\rm ev}$ and `ComputeAwarePriceLedger` (`C27`) work price $\kappa_t$.

---

## 4. Honest Scope Boundaries: Proved vs. Open

| Status | Domain / Claim | Exact Boundary |
| :--- | :--- | :--- |
| **Proved (Exact)** | Pre-identification sliding-window bound $D_{\max} A$ vs post-identification $D^* A$ (pipe) / $2\lceil\log_2 D_{\max}\rceil + A$ (event port) (`T-A1`) | Exact for deterministic worst-case zero-error credit attribution over unknown fixed lag $D^* \in \{1,\dots,D_{\max}\}$ and arbitrary fresh actions $U_t \in \{0,1\}^A$. |
| **Proved (Exact)** | De-Bruijn $K^* = \lceil (\log_2 D_{\max})/A \rceil$ optimality, Antipodal m-seq & Walsh–Hadamard `0`-cross-talk / `0`-DC FIR recovery, & `CE-2` periodic aliasing (`T-A1/A2`, `CE-2`) | Exact for fixed time-invariant delay $D^*$ or linear FIR superposition $Y_t = c_0 + \sum_{d=1}^{D_{\max}} h_d u_{t-d} + \eta_t$ within clean bath horizon $T \le N_b$. |
| **Proved (Exact)** | Exact renewal $p_{\rm eff}(p_{\rm ev}, T_{\max})$, `C03` longevity $N_b^{\rm ev}=N_b/p_{\rm eff}$, `C03`+`C27` dominance $p_{\rm eff}^*$, convex $T_{\max}^*$, & `CE-1` hybrid drift cap (`T-B`, `CE-1`) | Exact for i.i.d. Bernoulli supra-threshold event arrivals $p_{\rm ev} \in \mathbb Q$ and bounded sub-threshold miss/drift loss $(d_{\rm sub}, \delta_{\rm sub})$. |
| **Open / Future Work** | **Stochastic / state-dependent jittering delays $D_t^*$** & nonlinear multi-lag Volterra cross-terms $u_{t-d_1} u_{t-d_2}$ | Jittering random lags smear single-lag De-Bruijn windows; nonlinear multi-lag products require combining m-sequences with `C28` sparse higher-order group testing (`BCH` / `CoFundEscrow`). |
| **Open / Future Work** | **Correlated / Markov-bursty (non-i.i.d.) event arrivals** & adversarial worst-case arrival patterns | Correlated bursts (e.g., two-state Gilbert–Elliott arrival chains) modify the geometric renewal sum $\mathbb E[L_{\rm gap}]$; adversarial arrival schedules require coupling `EventTriggeredPortScheduler` with `C14` §7 online rent-or-buy competitive bounds. |
| **Open / Future Work** | **Asynchronous multi-agent event-triggered ports** (`C29` + `C36`) | When two coupled flows $F_1 \bowtie F_2$ trigger on independent local clocks, cross-port race conditions and missing silence timestamps require explicit timestamp coding or bounded-skew handshake protocols. |

---

## 5. Cold Verification Summary (`checks/delayed_credit_and_event_port.py`)

Running `python -I -B research/jepa/checks/delayed_credit_and_event_port.py` executes **`760` exact pure-stdlib checks** (`fractions.Fraction` + exhaustive finite enumeration, `EXIT=0`, `0` discrepancies):
- **`TA1_mem_debruijn` (`611` checks):** Exhaustive pairwise lag-conflict check on $\{0,1\}^3$, pre- vs post-identification memory accounting across $(D_{\max}, A) \in \{(4,1),(8,1),(16,2),(64,4)\}$, exact De-Bruijn $B(2, K^*)$ unique lag identification for $D_{\max} \in \{4, 7, 8, 15, 16\}$ + quaternary $B(4, 2)$ ($A=2, D_{\max}=16, K^*=2$), plus **100% exhaustive brute-force collision verification** across all `16 + 64 + 512 = 592` binary sequences with $K < K^*$!
- **`TA2_orth_ce2` (`81` checks):** Exact `Fraction` Gram matrices, analytical determinants, Sherman–Morrison inverses, zero-cross-talk + zero-DC FIR recovery, simplex Hamming distance $(L+1)/2$, and exact `BSC(1/8)` pairwise error (`11/256`) for antipodal m-sequences ($L \in \{7, 15\}$, $D_{\max} \in \{7, 8, 15\}$) and Walsh–Hadamard blocks ($M \in \{8, 16\}$); exact `CE-2` periodic aliasing checks ($P \in \{2, 3, 4\}$ on $D_{\max}=8$, confirming `TV = 0`, `rank <= P`, `det = 0`, `1.0/3.0` bit MI cap, and `1/4` Bayes accuracy for $P = 2$).
- **`TB_event_ce1` (`54` checks):** Exact `Fraction` Markov stationarity $\pi P = \pi$ and renewal identity $N_b^{\rm ev} = N_b / p_{\rm eff}$ across $35$ `(p_ev, T_max)` pairs, exact dominance threshold $p_{\rm eff}^* = \frac12$ (`1434/175 < 9 < 46/5` at $T_{\max}=4$), exact closed-form $p_{\rm ev}^*(2) = \frac45$, hard bath-mission survival (`651.3215599 > 400 > 100`), exact `1,000`-tick `CE-1` drift simulation (`0` triggers & drift `990` unguarded vs `200` resets, max drift `99/25 = 3.96 < 4`, avg `99/50 = 1.98` with $T_{\max}=5$), and exact discrete convex optimal watchdog $T_{\max}^*$ across $T \in \{1, \dots, 50\}$.
- **`OP_blueprints` (`14` checks):** Exact `Fraction` verification of `DelayedCreditSwitchbackAuditor` (aliasing firewall, De-Bruijn identification + bit release, antipodal m-seq deconvolution) and `EventTriggeredPortScheduler` (`p_eff*`, `optimal_watchdog_period`, mode router, hybrid watchdog `step_trigger`).
