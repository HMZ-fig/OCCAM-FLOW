# Isolated Action-Group Probing and Factored-Premise Partial Refutation

> **Provenance.** Author: `XiaontOVO`; assisted by `Gemini 4 Neon (via Antigravity)`, continuing the formal theoretical program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms).
> **Cold Verification.** [`checks/induction_and_partial_refute.py`](../checks/induction_and_partial_refute.py) (`python -I -B`, pure Python stdlib, `fractions.Fraction` + exhaustive finite enumeration: `7,815` exact checks, `0` discrepancies).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Certified Empowerment](CERTIFIED_EMPOWERMENT.md) · [Growth by Continuation](GROWTH_BY_CONTINUATION.md) · [Ordered Routing](ORDERED.md) · [Deferral & Expired Ticket](DEFERRAL.md)

## Position in the Theory Tower (`META_THEORY.md` Open Questions `P0/P1/P2`)

| Open Question | Closest Existing Row | Assumption Changed | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| **P2** · Which trial can prevent blindness? | [`CERTIFIED_EMPOWERMENT.md`](CERTIFIED_EMPOWERMENT.md) (`C05`) & [`GROWTH_BY_CONTINUATION.md`](GROWTH_BY_CONTINUATION.md) (`C13`) | Move from a 1-channel private letter to a $D$-actuator port ($D\ge 2$) under matched total probe budget $N$ with additive cross-joint interference vs co-active parity interaction. | Isolated switchback prevents an exact RIPr blackout for censoring $f\in[\frac{\Delta_D}{1+\Delta_D},\frac12)$ and beats simultaneous probing above $\gamma_0=1$, yet suffers **exact `0`-bit blindness** on $Y=\prod_{j=1}^D U_j$, proving it must pair with `CoFundEscrow` interaction probes. |
| **P0 / P1** · Which past evidence can be shared before buying new trials? | [`DEFERRAL.md`](DEFERRAL.md#when-to-retire-a-calibration) (`8c985751`, `C20`) & [`ORDERED.md`](ORDERED.md#a-subject-that-may-change-which-clock-it-trusts) (`ccd7a972`, `C12`) | Replace an atomic law with a two-factor law $\Theta=(s,\gamma)$ under regime shifts with sign-flip hazard $q_{\rm flip}$ and possible hidden sign–scale correlation. | Partial retention of $s_0$ strictly dominates both `HardFlush` and `NoRefute` iff $q_{\rm flip}<q_{\rm flip}^*(\beta)=\frac{k_s}{2(k_s+\beta(T-k_s))}$; above $q_{\rm flip}^*$, unguarded retention strictly loses to `HardFlush` unless gated by `ExpiredCalibrationTicket` or routed by `FixedShareOrganRouter`. |

---

## 1. Theorem A — Action-Group Switchback Empowerment vs Simultaneous Probing Separation Law

### 1.1 Port, Cut, and Matched-Budget Setup (Axioms I–III)

- **Axiom I (Causal port).** The outgoing action port has $D\ge 2$ actuator coordinates $U_t=(U_{t,1},\dots,U_{t,D})\in\{-1,0,+1\}^D$, where $0$ denotes an idle/clamped actuator and $\pm 1$ denotes antipodal excitation. All probes occur within the clean bath window $N\le N_b$ on a shared finite observation channel $Y_t$.
- **Axiom II (Reversible cut & matched budget).** Fix a matched total probe budget $N=DK$ ticks ($K\ge 1$), partitioned across $G=D/m$ disjoint action groups of size $m\mid D$. Under **isolated single-joint switchback** ($m=1,G=D$), each joint $j$ receives $K=N/D$ ticks with $U_{t,j}\sim\mathrm{Unif}\{-1,+1\}$ and $U_{t,i}=0$ for $i\ne j$. Under **simultaneous all-joint probing** ($m=D,G=1$), all $D$ joints are drawn i.i.d. $U_{t,i}\sim\mathrm{Unif}\{-1,+1\}$ on all $N$ ticks. A marginal per-joint receiver tests controllability of actuator $j$ from $(U_{t,j},Y_t)$ alone against the `CERTIFIED_EMPOWERMENT.md` input-independent null $\mathcal A_{\rm indep}$ (without observing $U_{t,-j}$ across the cut).
- **Axiom III (Accountable comparison).** Both protocols pay the identical total number of physical port calls $N$. Any joint multi-actuator decoder that cancels cross-joint interference across ticks must pay its additional Axiom II/III state and multi-action decoding bill separately.

### 1.2 Theorem A1 — Exact Finite-Channel RIPr Blackout & Capacity Separation

**[Conditional Theorem]** *Premises:* Axioms I–III above, additive ternary sign readout $Y_t=\operatorname{sgn}\!\big(\sum_{i=1}^D U_{t,i}\big)\in\{-1,0,+1\}$, uniform per-trial receipt-loss / censoring rate $f\in[0,\frac12)$ (keeping lost trials in the denominator per `CERTIFIED_EMPOWERMENT.md` §2), and marginal per-joint certification against $\mathcal A_{\rm indep}$. Define the exact central binomial rational
$$
 \Delta_D := \binom{D-1}{\lfloor (D-1)/2\rfloor}\,2^{-(D-1)} \in \mathbb{Q}_{>0},
 \qquad
 f^*(D) := \frac{\Delta_D}{1+\Delta_D} \in \mathbb{Q}\cap\!\left(0,\tfrac13\right].
$$

1. **[Exact Identity — Marginal Simultaneous Channel].** For every $D\ge 2$ and every joint $j$, the un-censored simultaneous marginal transition law $W_{\rm sim}(y\mid U_j=+1)$ is
   $$
    \text{Odd }D:\ \left(\tfrac{1+\Delta_D}{2},\, 0,\, \tfrac{1-\Delta_D}{2}\right),
    \qquad
    \text{Even }D:\ \left(\tfrac{1}{2},\, \Delta_D,\, \tfrac{1}{2}-\Delta_D\right)
   $$
   for $y=(+1,0,-1)$, with $W_{\rm sim}(y\mid -1)=W_{\rm sim}(-y\mid +1)$. In **both** parities, the exact RIPr column-maximum sum obeys
   $$
    \sum_{y\in\{-1,0,+1\}} \max_{u\in\{-1,+1\}} q_u^{\rm sim}(y) = (1-f)(1+\Delta_D),
    \qquad
    \sum_{y\in\{-1,0,+1\}} \max_{u\in\{-1,+1\}} q_u^{\rm iso}(y) = 2(1-f).
   $$
2. **[Conditional Theorem — Exact RIPr Blackout Separation].** For every $D\ge 2$:
   - Isolated switchback achieves strictly positive per-probe certified empowerment $B_{\rm iso}^{(1)}(f)=1-h_2(1-f)>0$ for **all** $f\in[0,\frac12)$, yielding matched-budget per-joint empowerment $E_{\rm iso}(N,f)=\frac{N}{D}(1-h_2(1-f))>0$.
   - Simultaneous marginal probing has **exact closed-form primal–dual RIPr empowerment**
     $$
      B_{\rm sim}^{(1)}(f)=
      \begin{cases}
       0, & f\ge f^*(D),\\
       1-h_2\!\left((1-f)\tfrac{1+\Delta_D}{2}\right), & f<f^*(D),\ D\text{ odd},\\
       (x+z)\!\left[1-h_2\!\left(\tfrac{x}{x+z}\right)\right], & f<f^*(D),\ D\text{ even},
      \end{cases}
     $$
     where $x=\frac{1-f}{2}$ and $z=\frac{1+f}{2}-(1-f)\Delta_D$.
   - Consequently, on the entire censoring interval $f\in\big[f^*(D),\frac12\big)$, simultaneous marginal probing suffers **complete RIPr blackout ($B_{\rm sim}^{(1)}(f)=0$ bits for every budget $N$)**, whereas isolated switchback retains strictly positive certified bits! Probing an isolated subgroup of size $g\in\{1,\dots,D\}$ lifts the blackout threshold monotonically to $f^*(g)=\frac{\Delta_g}{1+\Delta_g}$.
3. **[Conditional Theorem — Zero-Censoring ($f=0$) Separation].** Even at $f=0$, matched-budget per-joint capacity obeys:
   - Exact tie at $D=2$: $E_{\rm iso}(N,0)/N = \frac12 = E_{\rm sim}(N,0)/N$.
   - Strict isolated dominance for **all** $D\ge 3$: $E_{\rm iso}(N,0) > E_{\rm sim}(N,0)$, with exact asymptotic separation
     $$
      \lim_{D\to\infty}\frac{E_{\rm iso}(N,0)}{E_{\rm sim}(N,0)}=\pi\ln 2\approx 2.177586
     $$
     (approaching from below at rate $O(D^{-1})$ for odd $D$ and $O(D^{-1/2})$ for even $D$ due to the $1-\Delta_D$ erasure factor of $Y=0$).

**Proof.** Let $S_{-j}=\sum_{i\ne j}U_i$. For odd $D=2k+1$, $S_{-j}$ is even and symmetric, so $\Pr(S_{-j}+1>0)=\frac12+\frac12\Pr(S_{-j}=0)=\frac{1+\Delta_D}{2}$ and $Y=0$ has mass $0$. For even $D=2k$, $S_{-j}$ is odd, so $Y=+1\iff S_{-j}\ge 1$ (mass $\frac12$), $Y=0\iff S_{-j}=-1$ (mass $\binom{2k-1}{k-1}2^{-(2k-1)}=\Delta_D$), and $Y=-1$ has mass $\frac12-\Delta_D$. Summing column maxima gives $1+\Delta_D$ in both cases. By `CERTIFIED_EMPOWERMENT.md` §2, $B_{\rm sim}^{(1)}(f)=0\iff (1-f)(1+\Delta_D)\le 1\iff f\ge f^*(D)$. For $f<f^*(D)$ and even $D$, any symmetric completion $W_+(+1)=x=\frac{1-f}{2}$, $W_+(-1)=z=(1-f)(\frac12-\Delta_D)+\beta$, $W_+(0)=1-x-z$ ($\beta\in[0,f]$) has mutual information $x\log_2\frac{2x}{x+z}+z\log_2\frac{2z}{x+z}$, whose derivative $\frac{d}{dz}=\log_2\frac{2z}{x+z}<0$ for $z<x$. Hence the primal minimum places all missing mass $\beta=f$ on the opposite letter $-u$. The dual betting factor $e^*(+1,+1)=\frac{2x}{x+z}$, $e^*(+1,0)=1$, $e^*(+1,-1)=\frac{2z}{x+z}$ obeys $\frac12 e^*(+1,y)+\frac12 e^*(-1,y)=1$, has worst-case failure factor $e_\bot(+1)=e^*(+1,-1)$, and attains exact primal–dual equality (`CERTIFIED_EMPOWERMENT.md` §3). The odd-$D$ case is the binary symmetric completion of §3. For $f=0$, Stirling's formula gives $\Delta_D\sim\sqrt{2/(\pi D)}$, so $I_{\rm sim}^{(1)}(D)\sim\frac{\Delta_D^2}{2\ln 2}\sim\frac{1}{\pi\ln 2\cdot D}$, yielding the limit $\pi\ln 2$. $\square$

| $D$ | Exact $\Delta_D$ | Blackout $f^*(D)$ | $E_{\rm iso}/N$ ($f=0$) | $E_{\rm sim}/N$ ($f=0$) | Ratio ($f=0$) | $E_{\rm iso}/N$ ($f=1/4$) | $E_{\rm sim}/N$ ($f=1/4$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | $1/2$ | $1/3$ | $0.500000$ | $0.500000$ | $1.0000\times$ | $0.094361$ | $0.018156$ |
| 3 | $1/2$ | $1/3$ | $0.333333$ | $0.188722$ | $1.7663\times$ | $0.062907$ | $0.011301$ |
| 4 | $3/8$ | $3/11$ | $0.250000$ | $0.173795$ | $1.4385\times$ | $0.047180$ | $0.000980$ |
| 6 | $5/16$ | $5/21$ | $0.166667$ | $0.106321$ | $1.5676\times$ | $0.031454$ | **`0.000000`** |
| 8 | $35/128$ | $35/163$ | $0.125000$ | $0.076091$ | $1.6428\times$ | $0.023590$ | **`0.000000`** |
| 10 | $63/256$ | $63/319$ | $0.100000$ | $0.059022$ | $1.6943\times$ | $0.018872$ | **`0.000000`** |

### 1.3 Theorem A2 — Exact Rational SNR Phase Boundary Across Action-Group Sizes

**[Conditional Theorem]** *Premises:* Additive weighted observation channel $Y_t=\sum_{i=1}^D w_i U_{t,i}+\varepsilon_t$ with zero-mean exogenous noise $\operatorname{Var}(\varepsilon_t)=\sigma^2>0$ independent of $U_t$, matched total budget $N=DK$, and marginal per-joint correlation detector on $(U_{t,j},Y_t)$. Under isotropic Gaussian noise, per-probe Gaussian KL divergence in bits satisfies $D_{\rm KL}(+1\Vert -1)=\frac{2}{\ln 2}\mathrm{SNR}^{(1)}$ (`META_THEORY.md` §1).

1. **[Exact Identity — Weighted & Group-Size Ratio].** For actuator $j$ with cross-joint interference energy $W_{-j}^2:=\sum_{i\ne j}w_i^2$, the matched-budget total marginal SNR ratio between isolated single-joint switchback ($m=1$) and simultaneous all-joint probing ($m=D$) is
   $$
    \boxed{\mathcal R_j(D;w,\sigma^2)
    :=\frac{\mathrm{SNR}_{\rm iso}^{\rm tot}(j;N)}{\mathrm{SNR}_{\rm sim}^{\rm tot}(j;N)}
    =\frac{W_{-j}^2+\sigma^2}{D\sigma^2}\in\mathbb{Q}_{>0}.}
   $$
   For equal weights $w_i=w$ with per-joint base SNR $\gamma_0:=w^2/\sigma^2$ and any action-group size $m\mid D$ ($G=D/m$ groups, $N/G=mN/D$ probes per group), the matched-budget per-joint SNR is
   $$
    \mathrm{SNR}_{\rm group}^{\rm tot}(m;N)=\frac{Nm}{D}\cdot\frac{\gamma_0}{(m-1)\gamma_0+1},
    \qquad
    \frac{\mathrm{SNR}_{\rm group}^{\rm tot}(m;N)}{\mathrm{SNR}_{\rm sim}^{\rm tot}(N)}
    =\frac{m\big(1+(D-1)\gamma_0\big)}{D\big(1+(m-1)\gamma_0\big)}.
   $$
2. **[Sharp Phase Boundary in $\gamma_0$].** Since $\frac{d}{dm}\!\left[\frac{m}{(m-1)\gamma_0+1}\right]=\frac{1-\gamma_0}{((m-1)\gamma_0+1)^2}$:
   - **Interference-dominated ($\gamma_0>1$):** $\mathrm{SNR}_{\rm group}^{\rm tot}(m;N)$ is **strictly decreasing** in group size $m$. Isolated single-joint switchback ($m=1$) uniquely maximizes marginal SNR, beating simultaneous probing by $\frac{1+(D-1)\gamma_0}{D}>1$ (e.g., at $D=6,\gamma_0=10$: $51/6=8.5\times$; for a weak actuator $w_1=1$ amidst five strong actuators $w_{2..6}=3,\sigma^2=1$: $\mathcal R_1=23/3\approx 7.667\times$).
   - **Critical boundary ($\gamma_0=1$):** Exact tie across **all** group sizes $m\mid D$.
   - **Noise-dominated ($\gamma_0<1$, Sharp Failure Boundary of Isolated Probing):** $\mathrm{SNR}_{\rm group}^{\rm tot}(m;N)$ is **strictly increasing** in $m$. Simultaneous probing ($m=D$) strictly dominates isolated switchback by up to factor $D$ as $\gamma_0\to 0$.

**Proof.** On any active group of size $m$, the $m-1$ independent Rademacher peers contribute variance $\sum_{i\in g\setminus\{j\}}w_i^2$, giving per-probe marginal SNR $w_j^2/(\sum_{i\in g\setminus\{j\}}w_i^2+\sigma^2)$. Multiplying by the allocated probe count $N/G=mN/D$ and dividing by the $m=D$ expression yields both exact rational identities directly. $\square$

### 1.4 Theorem A3 — Sharp Counterexample: Parity / Signed-XOR Blindness

**[Sharp Counterexample / Failure Boundary]** *Claim:* Isolated single-group switchback is **strictly incomplete**: there exist deterministic finite worlds obeying Axioms I–III where **every** proper-subset isolated switchback AND **every** proper-subset simultaneous marginal decoder obtain **exact `0` bits**, whereas paired / full-bundle `CoFundEscrow` interaction probing achieves **exact `1` full bit**.

1. **Construction 1 — Clamped-Idle Signed-XOR World ($D\ge 2$).** On the ternary port $U\in\{-1,0,+1\}^D$, define the deterministic response (extendable to a boundary permutation $\Phi_\partial$ by XOR into a clean response cell per Axiom I)
   $$
    Y=\prod_{j=1}^D U_j \in \{-1,0,+1\}.
   $$
   Restricted to active vertices $\{-1,+1\}^D\cong\mathbb F_2^D$ (under $+1\mapsto 0,-1\mapsto 1$), $Y$ is **isomorphic to $D$-bit parity / XOR** $\bigoplus_{j=1}^D b_j$. For every nonempty proper subset $S\subsetneq\{1,\dots,D\}$:
   - **Clamped switchback** ($U_i=0$ for $i\notin S$, $U_S\sim\mathrm{Unif}\{-1,+1\}^{|S|}$): $Y=0$ identically $\implies \sum_y\max_{u_S}q_{u_S}(y)=1 \implies I(U_S;Y)=B_\lambda^{\rm iso}(S)=0$ bits.
   - **Simultaneous $\mathrm{Unif}\{-1,+1\}^D$ probing with marginal decoder on $U_S$:** At least one coordinate $k\notin S$ is an independent fair sign, so $W(+1\mid u_S)=W(-1\mid u_S)=\frac12$ for every $u_S\in\{-1,+1\}^{|S|}$ $\implies \sum_y\max_{u_S}q_{u_S}(y)=1 \implies I(U_S;Y)=B_\lambda^{\rm sim}(S)=0$ bits.
   - **Paired / Full-Bundle `CoFundEscrow` Interaction Probe:** Co-funding all $D$ coordinates via private letter $M\in\{-1,+1\}$ with $U^{(M)}=(M,+1,\dots,+1)$ (or decoding $M=\prod_{j=1}^D U_j$ jointly) yields $Y=M$ deterministically $\implies \sum_y\max_m q_m(y)=2 \implies I(M;Y)=B_\lambda^{\rm joint}=1$ full bit.
2. **Construction 2 — Pure Binary XOR World ($Y=\bigoplus_{j=1}^D U_j$ on $\{0,1\}^D$) & Exact Axiom I Boundary.** Under simultaneous uniform probing (or whenever inactive joints drift unpinned $U_{-S}\sim\mathrm{Unif}\{0,1\}^{D-|S|}$), every proper subset $S\subsetneq\{1,\dots,D\}$ satisfies $W(0\mid u_S)=W(1\mid u_S)=\frac12$ (exact `0` bits), while joint `CoFundEscrow` probing achieves `1` full bit. *Honest Scope Remark:* If the physical port in binary XOR permits clamping $U_{-j}=0$ deterministically, then $Y=U_j\oplus 0=U_j$ collapses to a single-joint channel (`1` bit). Construction 1 ($Y=\prod_{j=1}^D U_j$) defeats **both** clamped switchback and unpinned marginal probing simultaneously, forming the probing dual of the $k$-bundle co-growth valley in [`GROWTH_BY_CONTINUATION.md`](GROWTH_BY_CONTINUATION.md#5-no-fixed-number-of-continuations-suffices).

**Architectural Consequence.** Layer 2B `ActionGroupSwitchbackInducer` ($m=1$) cures additive cross-joint interference and RIPr censoring blackout, but MUST be paired with Layer 1 `CoFundEscrow` / higher-order interaction probes (and an online check of $\gamma_0\gtrless 1$) to avoid permanent `0`-bit blindness on co-active / parity dynamics.

---

## 2. Theorem B — Factored-Premise Partial Refutation Law

### 2.1 Setup from Axioms I–III (Extending `DEFERRAL.md` `8c985751` & `SoftRefutationBank`)

In [`DEFERRAL.md`](DEFERRAL.md#when-to-retire-a-calibration) (`8c985751`), a failed joint service rejects the conjunction of timing, closing, visibility, and sign premises without proving every premise false individually. We formalize this for a two-factor operational law
$$
 \Theta=(s,\gamma)\in\{-1,+1\}\times\Gamma,\qquad |\Gamma|=M\ge 2,
$$
where $s\in\{-1,+1\}$ is the **sign / structural premise** (1 bit) and $\gamma\in\Gamma$ is the **scale / calibration premise** ($\lceil\log_2 M\rceil$ bits). Suppose at epoch $t=0$ a Layer 2A refuter (`RestartSupermartingaleR`) certifies that the old law $\Theta_0=(s_0,\gamma_0)$ has shifted ($\Theta_1\ne\Theta_0$), initiating a finite post-refutation service window of $T\ge 2$ rounds (Axioms I–III):
- **Regime-shift law conditioned on refutation:**
  - With probability $1-q_{\rm flip}$ (**sign-preserving scale shift**): $s_1=s_0$ and $\gamma_1\sim\mathrm{Unif}(\Gamma\setminus\{\gamma_0\})$.
  - With probability $q_{\rm flip}$ (**sign-flip shift**): $s_1=-s_0$, with $\gamma_1=\gamma_0$ w.p. $\rho\in[0,1]$ and $\gamma_1\sim\mathrm{Unif}(\Gamma\setminus\{\gamma_0\})$ w.p. $1-\rho$.
- **Factored per-round service loss:** $\ell((\hat s_t,\hat\gamma_t),(s_1,\gamma_1))=L_s\mathbf1\{\hat s_t\ne s_1\}+L_\gamma\mathbf1\{\hat\gamma_t\ne\gamma_1\}$ ($L_s,L_\gamma\in\mathbb{Q}_{>0}$).
- **Finite-sample acquisition latencies (Axiom I/II):** Cold re-identification of $s_1$ (`HardFlush`) incurs uniform sign-guessing error $\frac12 L_s$ for $k_s\in\{1,\dots,T-1\}$ warm-start rounds before locking $s_1$; cold scale refitting incurs total scale loss $C_\gamma\in\mathbb{Q}_{>0}$ (canonically $C_\gamma=\frac{M-1}{M}L_\gamma$ for a 1-round uniform scale refit before locking $\gamma_1$). Under `FactoredPartialRetention` with post-window sign-check miss probability $\beta\in[0,1]$, the controller retains $s_0$ during the $k_s$ warm-start rounds, refits $\gamma_1$ at cost $C_\gamma$, and detects a sign mismatch after round $k_s$ with probability $1-\beta$ ($\beta=0$: exact 1-use expiry/check; $\beta=1$: unconditional permanent retention of $s_0$ over all $T$ rounds).

### 2.2 Theorem B1 — Exact Finite-Sample Risk Identities & Rational Dominance Threshold $q_{\rm flip}^*$

1. **[Exact Identity — Expected $T$-Round Risks].** Let $m_{\rm eff}(\beta):=k_s+\beta(T-k_s)\in[k_s,T]$. Averaging over the $2M$ post-shift worlds gives the exact rational risks:
   $$
    \begin{aligned}
     R_{\rm NoRefute}(q_{\rm flip}) &= T\big[q_{\rm flip}L_s+(1-q_{\rm flip}\rho)L_\gamma\big],\\
     R_{\rm HardFlush} &= \frac{k_s}{2}L_s + C_\gamma,\\
     R_{\rm Partial}^{(\beta)}(q_{\rm flip}) &= m_{\rm eff}(\beta)\,q_{\rm flip}L_s + C_\gamma.
    \end{aligned}
   $$
2. **[Conditional Theorem — Exact Rational Dominance Region].** `FactoredPartialRetention` strictly dominates `HardFlush` **if and only if**
   $$
    \boxed{q_{\rm flip} < q_{\rm flip}^*(\beta) := \frac{k_s}{2\big(k_s+\beta(T-k_s)\big)} \in \mathbb{Q}\cap\!\left[\frac{k_s}{2T},\,\frac12\right],}
   $$
   with exact risk saving $\Delta_{\rm vs\,Flush}=\big(\frac{k_s}{2}-m_{\rm eff}(\beta)q_{\rm flip}\big)L_s>0$. Simultaneously, `FactoredPartialRetention` strictly dominates `NoRefute` **if and only if**
   $$
    C_\gamma < T(1-q_{\rm flip}\rho)L_\gamma + (1-\beta)(T-k_s)q_{\rm flip}L_s.
   $$
   For canonical 1-step scale refitting ($C_\gamma=\frac{M-1}{M}L_\gamma$) and any $T\ge 2,M\ge 2,\rho\in[0,1],\beta\in[0,1]$, this second inequality holds **unconditionally on all of $[0,q_{\rm flip}^*(\beta)]$** (since $T(1-q_{\rm flip}^*\rho)\ge \frac{T}{2}\ge 1>\frac{M-1}{M}$). Hence `FactoredPartialRetention` strictly dominates **both** `HardFlush` and `NoRefute` on the exact rational interval $q_{\rm flip}\in[0,q_{\rm flip}^*(\beta))$.
3. **[Exact Identity — Brier Warm-Prior Threshold].** For a probabilistic warm prior $\hat p=p\in(\frac12,1]$ on $\{s_1=s_0\}$ scored under squared Brier loss against `HardFlush` ($\hat p=\frac12$, constant risk $\frac14$),
   $$
    \big[(1-q_{\rm flip})(1-p)^2+q_{\rm flip}p^2\big]-\frac14
    =(2p-1)\!\left(q_{\rm flip}-\frac{3-2p}{4}\right),
   $$
   giving the exact rational Brier dominance threshold $q_{\rm Brier}^*(p)=\frac{3-2p}{4}\in[\frac14,\frac12)$.

**Proof.** On each world $(s_1,\gamma_1)$, `NoRefute` pays $L_s\mathbf1\{s_1\ne s_0\}+L_\gamma\mathbf1\{\gamma_1\ne\gamma_0\}$ on all $T$ rounds; summing against $\Pr(s_1\ne s_0)=q_{\rm flip}$ and $\Pr(\gamma_1\ne\gamma_0)=1-q_{\rm flip}\rho$ yields $R_{\rm NoRefute}$. `HardFlush` pays $\frac12 L_s$ across $k_s$ cold sign rounds plus $C_\gamma$. `Partial` incurs $L_s$ on $k_s$ warm rounds plus $\beta(T-k_s)$ undetected post-window rounds iff $s_1=-s_0$, yielding $R_{\rm Partial}^{(\beta)}$. Subtracting gives the exact linear inequalities; expanding $(1-q)(1-p)^2+qp^2-\frac14$ proves the Brier identity. $\square$

### 2.3 Theorem B2 — Sharp Counterexample (Correlated Sign-Flip Hazard) & Dual-Guard Recovery

**[Sharp Counterexample / Failure Boundary]** Take $M=2$ scales, horizon $T=8$, $k_s=1$, $L_s=L_\gamma=1$, $\rho=0$, and $C_\gamma=\frac12$ (giving $R_{\rm HardFlush}=1$). Suppose hidden sign–scale correlation concentrates sign flips on detected scale-shift alarms (as in `POLARITY.md` axis redraws):
- **Moderate hazard $q_{\rm flip}=\frac14\in(\frac{1}{16},\frac12)$:** Unconditional retention ($\beta=1$) has $q_{\rm flip}^*(1)=\frac{1}{16}$, so it suffers $R_{\rm Uncond}=\frac52>1=R_{\rm HardFlush}$ (losing $\frac32$ to `HardFlush` even though sign is preserved $75\%$ of the time!), whereas 1-use guarded retention ($\beta=0$, $q_{\rm flip}^*(0)=\frac12$) achieves $R_{\rm 1\text{-}use}=\frac34<1<10=R_{\rm NoRefute}$.
- **Correlated / adversarial hazard $q_{\rm flip}=\frac34>\frac12$:** Now `NoRefute` pays $14$, `UncondPartial` pays $\frac{13}{2}$, and **even un-gated 1-use retention pays $\frac54>1=R_{\rm HardFlush}$** — strictly losing to `HardFlush`!

Two exact Layer 2A guards mathematically cure this breaking boundary under distinct information cuts:

#### Guard 1 — `ExpiredCalibrationTicket` (1-Use Consistency-Ratio Gate, extending `DEFERRAL.md` `8c985751`)

**[Conditional Theorem]** Before committing round 1, suppose the port supplies a fresh consistency check $C_1\in\{0,1\}$ (e.g. `DEFERRAL.md`'s duration-ratio agreement $(1+i)(1+v)=(1+j)(1+u)$) with conditional pass rates $p_{\rm agree}^{\rm keep}=\Pr(C_1=1\mid s_1=s_0)$ and $p_{\rm agree}^{\rm flip}=\Pr(C_1=1\mid s_1=-s_0)$, likelihood ratio $\mathrm{LR}_C:=p_{\rm agree}^{\rm keep}/p_{\rm agree}^{\rm flip}$. The 1-use ticket unconditionally expires after round 1 (zero self-renewal), applies retained $s_0$ on round 1 iff $C_1=1$, and falls back to `HardFlush` iff $C_1=0$.
1. **[Exact Identity].**
   $$
    R_{\rm HardFlush}-R_{\rm Ticket}(q_{\rm flip})
    =\frac{L_s}{2}\Big[(1-q_{\rm flip})\,p_{\rm agree}^{\rm keep}-q_{\rm flip}\,p_{\rm agree}^{\rm flip}\Big].
   $$
2. **[Exact Ratio-Gated Threshold & Double Boundary].** `ExpiredCalibrationTicket` strictly beats `HardFlush` **if and only if**
   $$
    \boxed{q_{\rm flip} < q_{\rm ticket}^* := \frac{p_{\rm agree}^{\rm keep}}{p_{\rm agree}^{\rm keep}+p_{\rm agree}^{\rm flip}}=\frac{\mathrm{LR}_C}{1+\mathrm{LR}_C}\in\mathbb{Q}.}
   $$
   - For a **sound refuter** ($p_{\rm agree}^{\rm flip}=0$, matching exact ratio-conflict exclusion in `DEFERRAL.md`), $q_{\rm ticket}^*=1$: **zero-regret dominance over `HardFlush` for every $q_{\rm flip}\in[0,1]$**.
   - For a **leaky check** $(p_{\rm agree}^{\rm keep},p_{\rm agree}^{\rm flip})=(\frac45,\frac{1}{10})$ ($\mathrm{LR}_C=8$, $q_{\rm ticket}^*=\frac89$): at the adversarial point $q_{\rm flip}=\frac34$, `ExpiredCalibrationTicket` rescues partial retention with $R_{\rm Ticket}=\frac{15}{16}<1=R_{\rm HardFlush}$ (vs $\frac54$ un-gated), yet **sharply breaks** above $\frac89$ (at $q_{\rm flip}=\frac{19}{20}$: $R_{\rm Ticket}=\frac{411}{400}>1$).

#### Guard 2 — `FixedShareOrganRouter` (Nonstationary Multi-Shift Mixture, extending `ORDERED.md` `ccd7a972`)

**[Conditional Theorem]** Over $n$ sequential regime shifts $r=1,\dots,n$ with unknown, possibly adversarial sign-flip outcomes $y_r=\mathbf1\{s_r\ne s_{r-1}\}\in\{0,1\}$, run the exact positive-integer `FixedShareOrganRouter` (`ORDERED.md` §"A subject that may change which clock it trusts") over $J$ competing sign-prior experts (e.g. $J=2$: `PartialWarm` $p=\frac78$ and `HardFlush` $p=\frac12$; or $J=3$ adding `AntiWarm` $p=\frac18$) with integer share denominator $D>J$ ($J\mid D$, state width $\lceil\log_2\binom{D-1}{J-1}\rceil$ bits).
- **[Exact Rational Wealth Bound].** On **every** deterministic shift sequence $y_{1:n}\in\{0,1\}^n$ and **every** hindsight expert schedule $j_{1:n}\in\{1,\dots,J\}^n$ with $s$ switches, exact integer-share largest-remainder updates guarantee
  $$
   \boxed{W_n = \prod_{r=1}^n g_r \;\ge\; \frac{1}{J}\,D^{-s}\!\left(\frac{D-J}{D}\right)^{n-1-s}\prod_{r=1}^n P_{j_r}(y_r)}
  $$
  (equivalently, switching log-loss regret $\le\log_2 J+s\log_2 D+(n-1-s)\log_2\frac{D}{D-J}$).
- **Verified Regime-Shift Separation ($n=20$: $10$ sign-preserving shifts followed by $10$ correlated sign flips, $s=1$):**

| Policy (20-Shift Correlated Flip Sequence) | Persistent Share State | Total Log Loss (bits) | vs `HardFlush` | `ORDERED` Upper Bound |
| :--- | :---: |---:|---:|---:|
| Static `PartialWarm` ($p=7/8$, unguarded) | $0$ b | $31.926451$ | $+11.926$ (loses) | — |
| Static `HardFlush` ($p=1/2$) | $0$ b | $20.000000$ | $0.000$ | — |
| `FixedShareOrganRouter` ($J=2, D=38$: Warm + Flush) | $6$ b | **$17.039544$** | **$-2.960$ (wins)** | $19.578424$ b |
| `FixedShareOrganRouter` ($J=3, D=57$: Warm + Flush + Anti) | $11$ b | **$11.778287$** | **$-8.222$ (wins)** | $12.674799$ b |

---

## 3. Exact Cold Verification (`checks/induction_and_partial_refute.py`)

Running `python -I -B research/jepa/checks/induction_and_partial_refute.py` executes `7,815` independent pure-stdlib checks (`fractions.Fraction` + exhaustive enumeration, zero NumPy/SciPy/PyTorch) with `0` discrepancies:
- **A1 (`55` checks):** Exhaustive $2^D$ sign-channel enumeration for $D=2..10$, exact `Fraction` blackout threshold $f^*(D)=\Delta_D/(1+\Delta_D)$, explicit dominating null channels above $f^*(D)$, exact primal–dual RIPr equality below $f^*(D)$, exact $D=2$ tie & $D\ge 3$ strict gap at $f=0$, and $D=500,501$ convergence to $\pi\ln 2$.
- **A2 (`289` checks):** Exact `Fraction` SNR ratios & exhaustive interference variance across $D\in\{2,3,4,6,8,12\}$, all divisors $m\mid D$, $\gamma_0\in[\frac{1}{10},10]$ (verifying strict sign flip across $\gamma_0=1$), plus heterogeneous weak-joint ratio $\frac{23}{3}$.
- **A3 (`72` checks):** Exhaustive enumeration of all $2^D-2$ proper subsets for $D\in\{2,3,4\}$ on clamped-idle $Y=\prod U_j$ and binary $Y=\bigoplus U_j$ (`0` bits on every proper subset vs `1` full bit for `CoFundEscrow`).
- **B1 (`1,225` checks):** Exhaustive $2M$-world expectation matching closed-form rational risks across $(M,T,k_s,L_s,L_\gamma,\rho,\beta,q_{\rm flip})$ straddling $q_{\rm flip}^*(\beta)$, plus exact Brier polynomial identity.
- **B2 (`28` ticket + `6,146` fixed-share checks):** Counterexample points ($q_{\rm flip}=\frac14,\frac34$), exact `ExpiredCalibrationTicket` identity & double boundary ($q_{\rm ticket}^*=\frac89$, rescue $\frac{15}{16}<1$, break $\frac{411}{400}>1$), exhaustive exact-`Fraction` wealth inequality over **all $2^{10}=1,024$ shift sequences $\times 3$ switch counts** for both $J=2$ ($D=18$) and $J=3$ ($D=27$), plus the 20-shift regime-switch dominance check.

---

## 4. `[Implementation Proposal]` Suggested Layer 2A / 2B Operator Signatures (`registry/operator_registry.py`)

*Scope Note:* The signatures below are **implementation proposals** translating Theorems A and B into `OCCAM-FLOW` without modifying any existing frozen code or axioms.

1. **Layer 2A (`L2A_Theorem`, `mutable_online=False`) — `FactoredRefutationTicketGate` (`op_id="L2A.factored_refutation_ticket"`):**
   - Exact rational gate verifying $q_{\rm flip}<q_{\rm ticket}^*=\mathrm{LR}_C/(1+\mathrm{LR}_C)$ and wrapping Layer 2A `ExpiredCalibrationTicket` + `FixedShareOrganRouter` (`J=2` or `J=3`) so post-refutation partial retention NEVER incurs unguarded regret under correlated sign–scale shifts.
   - Proposed entry: `OperatorEntry("L2A.factored_refutation_ticket", "L2A_Theorem", "[Theorem-Exact]", "FactoredRefutationTicketGate", ..., mutable_online=False, theory_files=("research/jepa/theory/INDUCTION_AND_PARTIAL_REFUTE.md", "research/jepa/theory/DEFERRAL.md", "research/jepa/theory/ORDERED.md"))`.
2. **Layer 2B (`L2B_Adaptive`, `mutable_online=True`) — `PairedInteractionEscrowProber` (`op_id="L2B.paired_interaction_prober"`):**
   - Online regime selector pairing `ActionGroupSwitchbackInducer` ($m=1$ when $\hat\gamma_0>1$ or $\hat f\ge f^*(D)$) with simultaneous probing (when $\hat\gamma_0<1$ and $\hat f<f^*(D)$) and Layer 1 `CoFundEscrow` pairwise/higher-order parity probes whenever all marginal $m=1$ RIPr certificates stay at `0` bits despite nonzero residual variance.
   - Proposed entry: `OperatorEntry("L2B.paired_interaction_prober", "L2B_Adaptive", "[Adaptive Realization]", "PairedInteractionEscrowProber", ..., mutable_online=True, theory_files=("research/jepa/theory/INDUCTION_AND_PARTIAL_REFUTE.md", "research/jepa/theory/CERTIFIED_EMPOWERMENT.md", "research/jepa/theory/GROWTH_BY_CONTINUATION.md"))`.
