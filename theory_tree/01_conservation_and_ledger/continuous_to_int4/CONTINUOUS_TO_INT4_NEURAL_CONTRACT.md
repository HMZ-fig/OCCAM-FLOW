# Continuous-Neural to Discrete-`int4` Axiom Contract (`C45`)

> **Provenance.** Author: `XiaontOVO` · AI Assistance: `Gemini 4 Neon (via Antigravity)`, extending the formal program co-developed with `GPT-6.3 (via Codex)`.
> **Axiom Base.** Derived strictly from Axioms I–III (`Causal Port`, `Reversible Cut`, `Local Programs & Accountable Edits`) in [`META_THEORY.md`](../../Meta/META_THEORY.md#21-three-axioms) (zero 4th axiom), anchored verbatim to Layer 1's `int4_packed_bits` and `FlatBitPool` in [`occam_flow/layer1_axiom/axiom_core.py`](../../../occam_flow/layer1_axiom/axiom_core.py) and bridging Theory Canon cards `C01`, `C03`, `C05`, `C09`, `C25`, `C26`, `C29`, and `C38`.
> **Cold Verification.** [`checks/continuous_to_int4_neural_contract.py`](../checks/continuous_to_int4_neural_contract.py) (`python -I -B`, pure Python stdlib ONLY, `fractions.Fraction` + exact discrete enumeration: **`303` exact checks, `0` discrepancies, `EXIT=0`**).

[Theory Canon](../../Meta/THEORY_CANON.md) · [Meta Theory](../../Meta/META_THEORY.md) · [Imagination & Goal Duality (`C25`)](IMAGINATION_AND_GOAL_DUALITY.md) · [Continuous Irreversible Bridge (`C26`)](CONTINUOUS_IRREVERSIBLE_BRIDGE.md) · [High-Dim Estimation Constraints (`C38`)](HIGH_DIM_ESTIMATION_CONSTRAINTS.md)

---

## Position in the Theory Tower (Phase 1 Closure · Track P1-4 / `C45`)

| Open Gap | Closest Existing Cards | Explicitly Declared Extra Premise | Answer That Now Differs |
| :--- | :--- | :--- | :--- |
| How does symmetric `int4` quantization (`axiom_core.py`) perturb `C25`'s certified imagination horizon $k^*$? | `C01`, `C25` ([`IMAGINATION_AND_GOAL_DUALITY.md`](IMAGINATION_AND_GOAL_DUALITY.md)), `C38` | Continuous $L_w$-Lipschitz neural transition $f_\theta$ quantized via symmetric signed $b$-bit / `int4` ($q \in \{-7,\dots,+7\}$) with group size $G$ and scale width $b_{\rm scale}$. | Unbounded Lipschitz collapses $k^*_{\rm fp32}=+\infty \to k^*_{\rm int4}=0$ (`CE-1`); preserving $k^*_{\rm int4}=+\infty$ obeys exact conservation law $\varepsilon_q \le (1-\eta)\tilde\Delta - \varepsilon_0$, yielding a 3-regime `FlatBitPool` Pareto diagram (per-tensor `int4` vs group-wise `int4` $G^*$ vs `int8`). |
| Is training in `float32` + Adam (`96`b/param) while billing only `int4` (`4`b/param) legal under Axioms II–III? | `C01`, `C03` ([`RESERVING_CAPACITY.md`](RESERVING_CAPACITY.md)), `C38` | Active optimizer scratchpad $m_{\rm opt}$ (`32` SGD, `64` SGD+Mom, `96` Adam) + activations $B_{\rm act}$ resident inside core register $B_{\rm core}$ during plasticity, flushed via synchronous outlet $D_{\rm out}$ upon freeze. | Un-billed `fp32` Adam smuggles **`24×`** $B_{\rm core}$ (`CE-2a`, Axiom II violation); legal monolithic training caps at $P_{\rm mono}=B_{\rm eff}/m_{\rm opt}$, whereas **Progressive Frozen-`int4` Stacking** + small active `D_res` is the **unique Axiom-II-legal route** to `8×` (SGD) / `24×` (Adam) frozen capacity (`CE-2b`: `21.2×` realized tick-by-tick!). |
| What is the exact minimal neural contract for Phase 2 Layer 3 without ad-hoc regularizer stacking? | `C05`, `C09`, `C25`, `C26`, `C29`, `C38` | Combine `C26` LSE/prospective symbolizer, `C05`/`C09`/`C38` non-collapse floors, Theorem 1 Lipschitz/group ceiling, and Theorem 2/`C38` frozen `int4` + orthogonal `D_res`. | Four irreducible invariants (**I1–I4**) are **both necessary** (dropping any 1 triggers a concrete failure witness while the other 3 hold) **and jointly sufficient** for Axiom I–III operational soundness—no extra heuristic regularizers needed. |

---

## 0. Exact Layer 1 Bit-Billing Ground Truth & Declared Premises

### 0.1 `[Exact Identity]` Layer 1 Symmetric `int4` Bit-Accounting (`axiom_core.py`)
In [`occam_flow/layer1_axiom/axiom_core.py`](../../../occam_flow/layer1_axiom/axiom_core.py#L18-L23), Layer 1's frozen Axiom II substrate bills packed signed `int4` weights via:
$$
 B_{\rm int4}(P; N_g, b_{\rm scale}, H_{\rm hdr})
 := \texttt{int4\_packed\_bits}(P, N_g, b_{\rm scale}, H_{\rm hdr})
 = 4 P + N_g\, b_{\rm scale} + H_{\rm hdr}
 \qquad (P, N_g, b_{\rm scale}, H_{\rm hdr} \in \mathbb Z_{\ge 0}).
$$
More generally, for symmetric signed $b$-bit quantization ($b \ge 2$, signed integer range $\{-Q_b, \dots, +Q_b\}$ with $Q_b := 2^{b-1}-1$, so $Q_4 = 7$ for `int4` and $Q_8 = 127$ for `int8`) partitioned into $N_g = \lceil P / G \rceil$ disjoint groups of maximum size $G \ge 1$ (per-tensor quantization is $G = P, N_g = 1$):
$$
 \boxed{
 B_{\rm packed}(P; b, G, b_{\rm scale}, H_{\rm hdr})
 = b P + \left\lceil\frac{P}{G}\right\rceil b_{\rm scale} + H_{\rm hdr},
 \qquad
 m_{\rm frz}(b, G, b_{\rm scale}) := b + \frac{b_{\rm scale}}{G}
 \quad (\text{amortized bits/param for } G \mid P,\; H_{\rm hdr}=0).}
$$
For default Layer 1 scale width $b_{\rm scale} = 8$ bits: per-tensor `int4` approaches $4$ bits/param; group-wise `int4` costs $4.25$ ($G=32$), $4.50$ ($G=16$), $5.00$ ($G=8$) bits/param; per-tensor `int8` approaches $8$ bits/param.

### 0.2 Explicitly Declared Continuous-to-Discrete Bridge Premises
No 4th axiom is added. Every continuous neural claim below rests strictly on Axioms I–III (`META_THEORY.md` §2.1) plus three explicitly isolated modeling premises:
- **Premise N-1 (Symmetric $b$-Bit Quantizer & Lipschitz Transition Head):** A continuous world model transition kernel $\widehat K_\theta(s' \mid s)$ on verified support $\mathcal B$ (`C25`) depends on parameters $\theta \in \mathbb R^P$ partitioned into groups $\mathcal G_1, \dots, \mathcal G_{N_g}$ ($|\mathcal G_g| \le G$), quantized via $\Delta_{q,g} = W_{\max,g}/Q_b$ ($W_{\max,g} := \max_{j \in \mathcal G_g} |\theta_j|$), $q_j = \operatorname{clip}(\operatorname{round}(\theta_j / \Delta_{q,g}), -Q_b, Q_b)$, $\hat\theta_j = q_j \Delta_{q,g}$, with declared TV- or $W_1$-Lipschitz sensitivities $L_{w,g}$.
- **Premise N-2 (Active Optimizer Scratchpad Accounting):** During plasticity on $\Delta P$ parameters, the physical hardware stores $m_{\rm opt} = b_w + k_{\rm mom} b_{\rm mom}$ bits/param (e.g., `32` for `fp32` SGD, `64` for `fp32` SGD+Momentum, `96` for `fp32` Adam $(w, m_t, v_t)$) plus active backprop workspace $B_{\rm act} \ge 0$, all subject to Axiom III's core ceiling $B(\mathcal G) + |W_{\rm scr}| \le B_{\rm core}$ and Axiom II's synchronous outlet $D_{\rm out}$ (`C03`).
- **Premise N-3 (Layer 2A Statistical & Geometric Prerequisites):** Prospective symbolization (`C26`), i.i.d. finite-sample RIPr confidence margins (`C38` S-1), and local quadratic resident-task risk $L_1(\theta)$ (`C38` G-1).

---

## 1. Theorem 1 — Exact Symmetric `int4` Quantization-Error Propagation into `C25` Dobrushin Horizon

### 1.1 `[Exact Identity]` Symmetric `int4` / $b$-Bit Rounding Geometry & Outlier Isolation
Let $w \in \mathbb R^P$ be partitioned into groups $\mathcal G_1, \dots, \mathcal G_{N_g}$ with group maxima $W_{\max,g} = \max_{j \in \mathcal G_g} |w_j|$ and global maximum $W_{\max} = \max_g W_{\max,g}$. Under exact scale $\Delta_{q,g} = W_{\max,g}/Q_b$ ($Q_4 = 7$ for `int4`):

1. **Zero Clipping & Sharp Per-Coordinate Bound:** Since $|w_j / \Delta_{q,g}| \le Q_b$ for all $j \in \mathcal G_g$, clipping never activates. Every coordinate obeys
   $$
    \boxed{|\hat w_j - w_j| \;\le\; \frac{\Delta_{q,g}}{2} = \frac{W_{\max,g}}{2 Q_b}
    \;\stackrel{b=4}{=}\; \frac{W_{\max,g}}{14},}
   $$
   with **exact zero error** at every group argmax ($|w_{j^*}| = W_{\max,g} \implies q_{j^*} = \pm Q_b \implies \hat w_{j^*} = w_{j^*}$) and **literal equality** $|\hat w_j - w_j| = \frac{W_{\max,g}}{2 Q_b}$ attained at all $2 Q_b$ half-integer midpoints $w_j = \frac{2k+1}{2 Q_b} W_{\max,g}$ ($k \in \{-Q_b,\dots,Q_b-1\}$; all `14` midpoints for `int4`).
2. **Outward-Rounded Quantized Scale Corollary:** If the stored $b_{\rm scale}$-bit scale $\hat W_{\max,g}$ is rounded outward ($W_{\max,g} \le \hat W_{\max,g} \le (1 + \delta_{\rm sc}) W_{\max,g}$ with $\delta_{\rm sc} \ge 0$), clipping remains strictly zero and $|\hat w_j - w_j| \le \frac{(1 + \delta_{\rm sc}) W_{\max,g}}{2 Q_b}$ uniformly across all $|\mathcal G_g|$ coordinates.
3. **Exact $\ell_\infty$, $\ell_1$, $\ell_2$ Parameter Perturbation & 1-Outlier Reduction:** Defining group-averaged amplitudes $\bar W_{\max}^{(1)}(G) := \frac{1}{P}\sum_g |\mathcal G_g| W_{\max,g}$ and $\bar W_{\max}^{(2)}(G) := \big(\frac{1}{P}\sum_g |\mathcal G_g| W_{\max,g}^2\big)^{1/2}$:
   $$
    \|\hat w - w\|_\infty \le \frac{W_{\max}}{2 Q_b},
    \qquad
    \|\hat w - w\|_1 \le \frac{P\,\bar W_{\max}^{(1)}(G)}{2 Q_b},
    \qquad
    \|\hat w - w\|_2 \le \frac{\sqrt{P}\,\bar W_{\max}^{(2)}(G)}{2 Q_b}.
   $$
   When a layer has $1$ outlier of magnitude $\kappa W_{\rm small}$ ($\kappa > 1$) and $P-1$ bulk weights bounded by $W_{\rm small}$, grouping into blocks of size $G$ isolates the outlier into a single group, shrinking the $\ell_1$ worst-case amplitude from $\kappa W_{\rm small}$ (per-tensor) down to
   $$
    \boxed{\bar W_{\max}^{(1)}(G) = \left(1 + \frac{G}{P}(\kappa - 1)\right) W_{\rm small} \;<\; \kappa W_{\rm small} \qquad (G < P,\; \kappa > 1).}
   $$

### 1.2 `[Conditional Theorem]` 1-Step Transition TV & Wasserstein Perturbation $\varepsilon_q$
*Extra Premises:* Axioms I–III + Premise N-1 on verified support $\mathcal B$. Let the continuous transition head $\widehat K_\theta(\cdot\mid s)$ have group-wise TV sensitivity $\mathrm{TV}(\widehat K_{\hat\theta}(\cdot\mid s), \widehat K_\theta(\cdot\mid s)) \le \sum_{g=1}^{N_g} L_{w,g}^{\rm TV} \|\hat\theta_g - \theta_g\|_{p_g}$ for all $s \in \mathcal B$ (or global $\ell_p$-Lipschitz constant $L_w$). Setting $c_\infty(m)=1$, $c_2(m)=\sqrt{m}$, $c_1(m)=m$ gives the **exact 1-step quantization TV perturbation bound**:
$$
 \boxed{
 \varepsilon_q(G, b, L_w, W_{\max})
 := \min\!\left(1,\; \frac{1}{2(2^{b-1}-1)} \sum_{g=1}^{N_g} L_{w,g}^{\rm TV}\, c_{p_g}(|\mathcal G_g|)\, W_{\max,g}\right)
 \;\stackrel{\text{global }p,\;b=4}{=}\;
 \min\!\left(1,\; \frac{L_w\, c_p(P)\, \bar W_{\max}^{(p)}(G)}{14}\right).}
$$
Three canonical neural transition heads instantiate $L_w^{\rm TV}$ explicitly with zero hidden constants:
1. **Clipped-Affine Probability Head** $p_\theta(1\mid s) = \operatorname{clip}(\theta^\top \phi(s), 0, 1)$: $L_{w,g}^{\rm TV} = \max_{s \in \mathcal B} \|\phi_g(s)\|_{p_g^*}$ (100% exact `Fraction`).
2. **Categorical Softmax Logit Head** $\widehat K_\theta(\cdot\mid s) = \operatorname{softmax}(z(\theta; s))$ (`[Exact Inequality]`): along the linear path $p(t)=\operatorname{softmax}(z + t\delta)$ ($\delta = \hat z - z$), $\|dp/dt\|_1 = \mathbb E_{p(t)}[|\delta - \mathbb E\delta|] \le \frac12\operatorname{osc}(\delta) \le \|\delta\|_\infty$, yielding the **literally sharp** TV-Lipschitz law
   $$
    \boxed{\mathrm{TV}\big(\operatorname{softmax}(\hat z), \operatorname{softmax}(z)\big)
    \;\le\; \frac{1}{4}\operatorname{osc}(\hat z - z)
    \;\le\; \frac{1}{2}\|\hat z - z\|_\infty,}
   $$
   so $L_w^{\rm TV} = \frac12 L_{\rm logit}$ (and $\frac14 L_{\rm logit}$ for binary sigmoid $\sigma(a)$).
3. **Continuous Gaussian Transition Head** $\widehat K_\theta(\cdot\mid s) = \mathcal N(f_\theta(s), \sigma^2 I_d)$ (`META_THEORY.md` §1): exact Wasserstein-1 perturbation $W_1 = \|f_{\hat\theta}(s) - f_\theta(s)\|_2 \le L_f \|\hat\theta - \theta\|_p$, and exact Gaussian TV satisfies
   $$
    \mathrm{TV}\big(\mathcal N(f_{\hat\theta}, \sigma^2 I_d), \mathcal N(f_\theta, \sigma^2 I_d)\big)
    = \operatorname{erf}\!\left(\frac{\|f_{\hat\theta} - f_\theta\|_2}{2\sqrt{2}\,\sigma}\right)
    \;\le\; \frac{\|f_{\hat\theta} - f_\theta\|_2}{\sqrt{2\pi}\,\sigma}
    \;<\; \frac{\|f_{\hat\theta} - f_\theta\|_2}{2\sigma}\;\text{(Pinsker)}.
   $$
4. **Depth-$D$ Multi-Layer Telescoping (`[Exact Inequality]`):** For $f_\theta(x) = \sigma_D(W^{(D)}\cdots \sigma_1(W^{(1)}x))$ with $\rho_\ell$-Lipschitz activations, $\|x\| \le R_x$, and quantized layers $\widehat W^{(\ell)} = W^{(\ell)} + E^{(\ell)}$, telescoping over $\ell = 1..D$ gives
   $$
    \|f_{\hat\theta}(x) - f_\theta(x)\|
    \;\le\; R_x \sum_{\ell=1}^D \!\left(\prod_{j > \ell}\rho_j \|\widehat W^{(j)}\|_{\rm op}\right)\!\rho_\ell \|E^{(\ell)}\|_{\rm op}\!\left(\prod_{j < \ell}\rho_j \|W^{(j)}\|_{\rm op}\right),
   $$
   proving that un-clamped upstream/downstream spectral norms multiply `int4` rounding noise exponentially across depth $D$.

### 1.3 `[Conditional Theorem]` Propagation into `C25` Dobrushin Horizon, Conservation Law & `FlatBitPool` Pareto Phases
*Extra Premises:* Axioms I–III + `C25` Theorem A1–A2 (verified support $\mathcal B$, true closed-loop contraction $\eta = \eta_{\rm TV}(K) \in [0, 1)$, decision margin $\tilde\Delta = \Delta_{\rm dec}/c_{\rm arm} > 0$, float32 1-step error $\sup_{s\in\mathcal B}\mathrm{TV}(K_s, \widehat K_{{\rm fp32}, s}) \le \varepsilon_0$) + Premise N-1.

1. **Exact Quantized Dobrushin Rollout Tube:** By the triangle inequality, $\mathrm{TV}(K_s, \widehat K_{{\rm int4}, s}) \le \varepsilon_{\rm int4} := \min(1, \varepsilon_0 + \varepsilon_q)$ for every $s \in \mathcal B$. Applying `C25` Theorem A1 (Direction 2 using true $\eta$, or Direction 1 directly re-auditing $\eta = \eta_{\rm TV}(\widehat K_{\rm int4})$) gives for every $k \ge 1$:
   $$
    \boxed{
    \mathrm{TV}(\mu_k, \widehat\mu_k^{\rm int4}) \;\le\; \varepsilon_{\rm int4}\,\Phi_\eta(k),
    \qquad
    \varepsilon_{\rm int4} := \min(1, \varepsilon_0 + \varepsilon_q),
    \qquad
    k^*_{\rm int4} := k^*(\varepsilon_{\rm int4}, \eta, \tilde\Delta).}
   $$
   *(Un-Reaudited Direction-1 Corollary: If $\eta_{\rm int4}$ is NOT re-measured after quantization and only pre-quantization $\eta_{\rm fp32} = \eta_{\rm TV}(\widehat K_{\rm fp32})$ is available, then $\eta_{\rm int4} \le \min(1, \eta_{\rm fp32} + 2\varepsilon_q)$ tightens the infinite-horizon certificate to $(1 + 2\tilde\Delta)\varepsilon_q \le (1-\eta_{\rm fp32})\tilde\Delta - \varepsilon_0$.)*
2. **Minimum Quantization Bit-Width / Group-Size / Lipschitz Conservation Law:** Define the **contraction slack** $\tau_{\rm slack} := (1 - \eta)\tilde\Delta - \varepsilon_0$ (for $k^*_{\rm int4} = +\infty$, capped at clean bath $N_b$, when $0 < \eta < 1$) and finite-horizon slack $\tau_{\rm slack}(k_{\rm req}) := \frac{\tilde\Delta}{\Phi_\eta(k_{\rm req})} - \varepsilon_0$ (for $k^*_{\rm int4} \ge k_{\rm req} \ge 1$). Then:
   $$
    \boxed{
    k^*_{\rm int4} = +\infty \iff \varepsilon_q \;\le\; (1 - \eta)\tilde\Delta - \varepsilon_0,
    \qquad
    k^*_{\rm int4} \ge k_{\rm req} \iff \varepsilon_q \;<\; \frac{\tilde\Delta}{\Phi_\eta(k_{\rm req})} - \varepsilon_0.}
   $$
   *(Exact boundary note: equality $\varepsilon_q = (1-\eta)\tilde\Delta - \varepsilon_0$ preserves $k^*=+\infty$ for $0<\eta<1$ since $\varepsilon_{\rm int4}\Phi_\eta(k) = \tilde\Delta(1-\eta^k) < \tilde\Delta$ strictly for all finite $k$; equality $\varepsilon_q = \tau_{\rm slack}(k_{\rm req})$ yields $k^* = k_{\rm req} - 1$, so strict `<` is required for finite $k_{\rm req}$.)*
   Writing $S_q(G) := \sum_g L_{w,g}^{\rm TV} c_{p_g}(|\mathcal G_g|) W_{\max,g}$, preserving $k^*_{\rm int4} = +\infty$ (when $\tau_{\rm slack} > 0$) requires equivalently:
   - **Minimum Bit-Width:** $b \;\ge\; b_{\min}(G, L_w, W_{\max}) := \max\!\big(2,\; 1 + \lceil\log_2(1 + S_q(G)/(2\tau_{\rm slack}))\rceil\big)$.
   - **Maximum `int4` Lipschitz Ceiling ($b=4, Q_4=7$):** $L_w \;\le\; L_{\max}^{\rm int4}(G, W_{\max}) := \frac{14\,\tau_{\rm slack}}{c_p(P)\,\bar W_{\max}^{(p)}(G)}$.
   - **Optimal `int4` Group Size (1-Outlier Layer):** For $1$ outlier of magnitude $\kappa W_{\rm small}$ ($\kappa > 1$) among $P$ weights with $\ell_1$ sensitivity $L_w$, `FlatBitPool` cost $B_{\rm gw4}(G) = 4P + \lceil P/G \rceil b_{\rm scale}$ decreases in $G$ while $\varepsilon_q^{\rm gw4}(G) = \frac{L_w[G\kappa + (P-G)]W_{\rm small}}{14}$ increases in $G$. Thus the **unique minimal-bit feasible `int4` group size** is the largest feasible $G \le G_{\max} := \lfloor\frac{14\tau_{\rm slack}/(L_w W_{\rm small}) - P}{\kappa - 1}\rfloor$, strictly cheaper than per-tensor `int8` ($8P + b_{\rm scale}$) for every $G \ge 2$ at $b_{\rm scale} = 8$.
3. **Exact 3-Regime `FlatBitPool` Pareto Phase Diagram (Verified at $P=64, b_{\rm scale}=8, W_{\rm small}=\frac{1}{64}, \eta=\frac12, \tilde\Delta=\frac25, \varepsilon_0=\frac{1}{20} \implies \tau_{\rm slack}=\frac{3}{20}$):**

| Operating Regime | Parameters $(L_w, \kappa)$ | Per-Tensor `int4` (`264`b) | Group `int4` $G^*=16$ (`288`b) | Per-Tensor `int8` (`520`b) | `FlatBitPool` Optimal Choice |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Regime 1 · Uniform Bulk** | $(7/16,\; 1)$ | $\varepsilon_q = \frac{1}{32},\; k^* = +\infty$ | $k^* = +\infty$ (`+24`b waste) | $k^* = +\infty$ (`+256`b waste) | **Per-Tensor `int4` (`264` bits)** |
| **Regime 2 · Sparse Outlier** | $(7/16,\; 16)$ | $\varepsilon_q = \frac{1}{2},\; \mathbf{k^* = 0}$ (`FAIL`) | $\varepsilon_q = \frac{19}{128},\; \mathbf{k^* = +\infty}$ | $\varepsilon_q = \frac{7}{254},\; k^* = +\infty$ | **Group `int4` $G^*=16$ (`288`b, `65/36 ≈ 1.81×` cheaper than `int8`)** |
| **Regime 3 · Dense High-$L_w$** | $(4,\; 1)$ | $\varepsilon_q = \frac{2}{7},\; k^* = 1$ (`FAIL`) | All $G$ fail uniform bound | $\varepsilon_q = \frac{2}{127},\; \mathbf{k^* = +\infty}$ | **Per-Tensor `int8` (`520`b) or Clamp $L_w \le L_{\max}^{\rm int4}$** |

*(In Regime 2, intermediate $G=32$ [`272`b] has $\varepsilon_q = \frac{17}{64} > \frac{3}{20}$ and still collapses to finite $k^*=1$, proving sharpness of $G_{\max}=16$.)*

### 1.4 `[Sharp Counterexample / Failure Boundary — CE-1]` Unbounded-Lipschitz Post-`int4` Horizon Collapse
Let $\mathcal S = \{0, 1\}$ with true Markov kernel $K = \begin{pmatrix}3/4 & 1/4\\ 1/4 & 3/4\end{pmatrix}$ ($\eta = \frac12$), decision margin $\tilde\Delta = \frac{3}{10}$, and exact infinite-horizon threshold $(1-\eta)\tilde\Delta = \frac{3}{20}$. Consider a 4-weight clipped-affine neural transition head $p_\theta(1\mid s) = \operatorname{clip}(w^\top \phi(s), 0, 1)$ with all 4 features strictly active, $\phi(s) = (1, s, L, 1)$ ($L = 10$ un-clamped upstream gain), and rational weights $w = (-\frac{619}{2800}, \frac12, \frac{3}{70}, \frac{1}{16})$:

1. **Float32 Baseline (`k*_fp32 = +inf`):** $p_{\rm fp32}(1\mid 0) = \frac{27}{100}$ and $p_{\rm fp32}(1\mid 1) = \frac{77}{100}$, giving $\varepsilon_0 = \mathbf{\frac{1}{50}} < \frac{3}{20} \implies \mathbf{k^*_{\rm fp32} = +\infty}$ (exact 12-step rollout TV $= \frac{1}{50}\Phi_{1/2}(t) < \frac{1}{25} \ll \frac{3}{10}$).
2. **Unclamped Per-Tensor `int4` Collapse (`24` bits $\implies k^*_{\rm int4} = 0$):** Here $W_{\max} = \frac12$, $\Delta_q = \frac{1}{14}$, exact integer codes $q = (-3, 7, 1, 1)$ (zero half-integer ties!), reconstructing $\hat w = (-\frac{3}{14}, \frac12, \frac{1}{14}, \frac{1}{14})$. The rounding error $+\frac{1}{35}$ on $w_2$ is amplified by $L = 10$ into $+\frac{2}{7}$, yielding $p_{\rm int4}(1\mid 0) = \mathbf{\frac{4}{7}}$ ($\varepsilon_q = \frac{211}{700}$):
   $$
    \varepsilon_{\rm int4} = \mathrm{TV}\big(K_0, \widehat K_{{\rm int4}, 0}\big) = \frac{4}{7} - \frac{1}{4} = \mathbf{\frac{9}{28}} \approx 0.3214 \;>\; \frac{3}{10} = \tilde\Delta
    \implies \mathbf{k^*_{\rm int4} = 0} \quad (\text{literal step-1 decision reversal!}).
   $$
3. **Cure A — Group-Wise `int4` Scaling ($G = 2$, `32` bits, same $L = 10$):** Splitting $\{w_0, w_1\}$ ($\Delta_{q,1} = \frac{1}{14}$) and $\{w_2, w_3\}$ ($\Delta_{q,2} = \frac{1}{112}$) yields $q = (-3, 7, 5, 7)$. Even the **conservative all-coordinate Theorem 1 bound** gives $\varepsilon_q^{\rm bound} = \frac{27}{224} \implies \varepsilon_0 + \varepsilon_q^{\rm bound} = \mathbf{\frac{787}{5600}} \approx 0.1405 < \frac{3}{20} \implies \mathbf{k^*_{\rm int4} = +\infty}$ (actual $\varepsilon_{\rm int4} = \frac{5}{112} \approx 0.0446$; all 12 steps safe!).
4. **Cure B — Theorem 1 Lipschitz Clamping ($L_{\rm clamp} = \frac12$, per-tensor `int4`, `24` bits):** Reparameterizing the exact same float32 kernel via $\phi_{\rm clamp}(s) = (1, s, \frac12, 1)$ and $w' = (\frac{3}{400}, \frac12, \frac25, \frac{1}{16})$ satisfies Theorem 1's conservative bound $\varepsilon_0 + \varepsilon_q^{\rm bound} = \frac{1}{50} + \frac18 = \mathbf{\frac{29}{200}} = 0.145 < \frac{3}{20} \implies \mathbf{k^*_{\rm int4} = +\infty}$ (actual $\varepsilon_{\rm int4} = \frac{1}{28} \approx 0.0357$) at minimum cost **`24` bits** (`< 32`b group-`int4` `< 40`b `int8`).
5. **Softmax-Logit Witness (`CE-1b`):** On the identical 2-state chain with sigmoid logit $z(s) = w_0 + w_1 s + 32 w_2$, $w = (-\frac{11}{5}, \frac{11}{5}, \frac{11}{320}, \frac{1}{16})$ gives $\varepsilon_0 \approx 0.00026 \implies k^*_{\rm fp32} = +\infty$ ($\tilde\Delta = 0.24$), yet per-tensor `int4` rounds $w_2 \mapsto 0$ collapsing $\varepsilon_{\rm int4} = 0.25 > 0.24 \implies \mathbf{k^*_{\rm int4} = 0}$, while $G=2$ group-wise `int4` drops error to $0.0086 \ll 0.12$ restoring $\mathbf{k^*_{\rm int4} = +\infty}$.

---

## 2. Theorem 2 — Float32 Scratchpad Billing, Zero-Bit-Smuggling & Progressive Frozen-`int4` Stacking

### 2.1 `[Exact Identity + Conditional Theorem]` Theorem 2A — Zero-Bit-Smuggling & Synchronous Outlet Flush Law
*Extra Premises:* Axioms I–III (`C01`, `C03`) + Premise N-2 (core width $B_{\rm core}$, synchronous outlet width $D_{\rm out}$, active optimizer cost $m_{\rm opt}$ bits/param, backprop workspace $B_{\rm act} \ge 0$, frozen `int4` cost $m_{\rm frz} = 4 + \frac{b_{\rm scale}}{G}$ bits/param with $m_{\rm frz} < m_{\rm opt}$).

1. **Zero-Bit-Smuggling Law (`[Exact Identity]`):** Under Axiom II, every realizable local program configuration $c = \Pi_{\mathfrak C}(M_t)$ resides in $\{0, 1\}^{B_{\rm core}}$, bounding reachable states by $2^{B_{\rm core}}$ and resident entropy by $H(M_t) \le B_{\rm core}$. Under Axiom III, $B(\mathcal G) + |W_{\rm scr}(c)| \le B_{\rm core}$ MUST hold on **every tick $t$**. Holding $P_{\rm act}$ plastic parameters in un-billed `float32` + optimizer moments ($m_{\rm opt} P_{\rm act}$ physical bits) while billing only `int4` ($m_{\rm frz} P_{\rm act} \le B_{\rm core}$) creates an illegal side-channel register of exact width
   $$
    |W_{\rm hidden}| = (m_{\rm opt} - m_{\rm frz}) P_{\rm act},
    \qquad
    \frac{B_{\rm phys}}{B_{\rm billed}} = \frac{m_{\rm opt}}{m_{\rm frz}}
    \;\in\; \big\{\mathbf{8\times}\text{ (SGD)},\; \mathbf{16\times}\text{ (SGD+Mom)},\; \mathbf{24\times}\text{ (Adam)}\big\}
    \quad (\text{bare } m_{\rm frz} = 4).
   $$
   Whenever $P_{\rm act} > \lfloor (B_{\rm core} - B_{\rm act})/m_{\rm opt} \rfloor$, the true state count $2^{m_{\rm opt} P_{\rm act}} > 2^{B_{\rm core}}$ cannot embed in **any** $\{0,1\}^{B_{\rm core}}$ permutation $\Phi_{\rm in}$: un-billed float32 training is **mathematically illegal bit smuggling**.
2. **Exact Axiom-II-Legal Freeze & Reversible Flush Law (`[Conditional Theorem]`):** To obey Axioms II–III on every tick during plasticity and `OrganBank` freeze:
   - **Pre-Allocation Gate:** Before training an active chunk of $\Delta P$ parameters atop resident frozen pool $B_{\rm frz,curr}$, `FlatBitPool` MUST verify $B_{\rm frz,curr} + m_{\rm opt}\Delta P + B_{\rm act} \le B_{\rm core}$.
   - **Freeze & Reversible Outlet Export (`axiom_core.py` + `C03`):** Upon freezing to `int4` (`B_frz(Delta P) <= B_plast(Delta P)`, obeying `axiom_core.py:freeze_must_not_expand_bits`), the released scratchpad width $\Delta B_{\rm flush}(\Delta P) := (m_{\rm opt} - m_{\rm frz})\Delta P + B_{\rm act}$ MUST be exported synchronously through $D_{\rm out}$ (deferred deletion is rejected by `C03` and `FlatBitPool.can_commit`):
     - Evicting only the staged scratchpad-delta record(s) requires exact minimum synchronous flush ticks
       $$
        \boxed{T_{\rm flush}(\Delta P, D_{\rm out}) = \left\lceil \frac{(m_{\rm opt} - m_{\rm frz})\Delta P + B_{\rm act}}{D_{\rm out}} \right\rceil,}
       $$
       whereas monolithic 1-tick `takeover_swap(add=[frz], evict=[plast])` (`axiom_core.py` L170) additionally requires $B_{\rm plast}(\Delta P) \le D_{\rm out}$.
     - Cumulative flushes across $K$ stacking stages consume $K \cdot \Delta B_{\rm flush}(\Delta P)$ clean-bath dump bits, bounded by Axiom I's clean bath $B_{\rm bath}^{\rm dump}$ (`C01`).

### 2.2 `[Exact Identity + Conditional Theorem]` Theorem 2B — Progressive Frozen-`int4` Stacking Capacity & Uniqueness
*Extra Premises:* Axioms I–III + Premise N-2 with effective parameter budget $B_{\rm eff} := B_{\rm core} - B_{\rm act} > 0$, active optimizer rate $m_{\rm opt} > m_{\rm frz} > 0$.

1. **Monolithic End-to-End Capacity Ceiling (`[Exact Identity]`):** Simultaneous plastic training of $P$ parameters requires $m_{\rm opt} P \le B_{\rm eff}$, capping monolithic capacity strictly at
   $$
    P_{\rm mono} = \left\lfloor \frac{B_{\rm eff}}{m_{\rm opt}} \right\rfloor
    \qquad \left(\text{continuous relaxation: } P_{\rm mono}^{\rm cont} = \frac{B_{\rm eff}}{m_{\rm opt}}\right).
   $$
2. **Progressive Frozen-`int4` Stacking Capacity Theorem (`[Exact Identity]`):** Training orthogonal residual chunks (`D_res`, `C38`) of size $\Delta P \in [1, P_{\rm mono}]$ one at a time, freezing each to `int4` (`m_frz * Delta P` bits), and reversibly flushing its scratchpad through `D_out` hits peak occupancy $(k - 1)m_{\rm frz}\Delta P + m_{\rm opt}\Delta P \le B_{\rm eff}$ during stage $k$. Hence the exact maximum legal stage count and total frozen capacity are:
   $$
    K_{\max} = 1 + \left\lfloor \frac{B_{\rm eff} - m_{\rm opt}\Delta P}{m_{\rm frz}\,\Delta P} \right\rfloor,
    \qquad
    \boxed{
    P_{\rm stack}^{\rm cont}(\Delta P)
    = \frac{B_{\rm eff} - m_{\rm opt}\Delta P}{m_{\rm frz}} + \Delta P
    = \left[\frac{m_{\rm opt}}{m_{\rm frz}} - \left(\frac{m_{\rm opt}}{m_{\rm frz}} - 1\right)\frac{\Delta P}{P_{\rm mono}^{\rm cont}}\right] P_{\rm mono}^{\rm cont}
    \;\xrightarrow{\;\Delta P / P_{\rm mono} \to 0^+\;}\; \frac{m_{\rm opt}}{m_{\rm frz}}\, P_{\rm mono}^{\rm cont}.}
   $$
   For bare `int4` ($m_{\rm frz} = 4$), the exact asymptotic amplification ceiling is **`8×`** for `fp32` SGD (`32/4`), **`16×`** for `fp32` SGD+Momentum (`64/4`), and **`24×`** for `fp32` Adam (`96/4`).
3. **Uniqueness Corollary (Joint Attractor of Axiom II Capacity + `C38` Zero-Forgetting) `[Conditional Theorem]`:** At any tick $t$, partitioning $P_{\rm tot}(t) = P_{\rm frz}(t) + P_{\rm act}(t)$ enforces $m_{\rm frz} P_{\rm frz}(t) + m_{\rm opt} P_{\rm act}(t) \le B_{\rm eff}$. Therefore **every** Axiom-II-legal schedule exceeding $P_{\rm mono}$ MUST satisfy:
   $$
    \boxed{
    P_{\rm frz}(t) \;\ge\; \frac{m_{\rm opt} P_{\rm tot}(t) - B_{\rm eff}}{m_{\rm opt} - m_{\rm frz}} > 0,
    \qquad
    P_{\rm act}(t) \;\le\; \frac{B_{\rm eff} - m_{\rm frz} P_{\rm tot}(t)}{m_{\rm opt} - m_{\rm frz}} < P_{\rm mono}.}
   $$
   Thus progressive frozen `OrganBank` + small active orthogonal `D_res` is simultaneously the **unique Axiom-II-legal mechanism** to scale neural capacity past monolithic training memory AND the **necessary zero-forgetting attractor** under full-rank saturation (`C38` Theorem B1)!
4. **Header-Aware Optimal Organ Chunk Size Corollary `[Exact Identity]`:** When each organ carries a fixed descriptor/routing header $H_{\rm hdr} > 0$, peak constraint $(K-1)(m_{\rm frz}\Delta P + H_{\rm hdr}) + m_{\rm opt}\Delta P + H_{\rm hdr} \le B_{\rm eff}$ yields $P_{\rm stack}(\Delta P; H_{\rm hdr}) = \Delta P \cdot \frac{B_{\rm eff} - \delta m\,\Delta P}{m_{\rm frz}\Delta P + H_{\rm hdr}}$ ($\delta m := m_{\rm opt} - m_{\rm frz}$), uniquely maximized at the exact interior chunk size
   $$
    \boxed{
    \Delta P^* = \frac{H_{\rm hdr}}{m_{\rm frz}}\left(\sqrt{1 + \frac{B_{\rm eff}\,m_{\rm frz}}{\delta m\,H_{\rm hdr}}} - 1\right),
    \qquad
    P_{\rm stack}^* = \frac{B_{\rm eff} - 2\,\delta m\,\Delta P^*}{m_{\rm frz}}.}
   $$
   *(Verified exact integer optimum: at $B_{\rm eff}=92{,}000, m_{\rm opt}=96, m_{\rm frz}=4, H_{\rm hdr}=50$, radicand $= 81 \implies \Delta P^* = \mathbf{100}$ params, $K = \mathbf{184}$ stages, $P_{\rm stack}^* = \mathbf{18{,}400}$ params, strictly dominating all smaller and larger chunk sizes.)*

### 2.3 `[Sharp Counterexample / Failure Boundary — CE-2]` Float32 Optimizer Bit-Smuggling vs. Legal Progressive Stacking

1. **CE-2a — Constructive `24×` Axiom II Bit-Smuggling Witness ($B_{\rm core} = 96$ bits, $P = 24$ params):**
   - *Axiom II Pigeonhole Ceiling:* Any legal $\{0,1\}^{96}$ core has at most $2^{96}$ reachable internal states, losing $\ge 2{,}208$ bits on any $2{,}304$-bit uniform secret (at most $\frac{1}{24}$ recovery).
   - *Un-Billed Adam Smuggling:* A learner with $P = 24$ parameters bills only bare `int4` ($4 \times 24 = \mathbf{96 = B_{\rm core}}$ bits), yet holds `24` triples of IEEE-754 `fp32` words $(w_j, m_j, v_j)$ = **`2,304` physical bits** (**`24×` $B_{\rm core}$**!). Packing `2,208` arbitrary secret bits into the `28` low mantissa bits of $w_j$ + `32` bits of $m_j$ + `32` bits of $v_j$ leaves all `24` billed `int4` codes **100% invariant** while losslessly decoding all **`2,208` hidden bits with `0` errors**—a literal $2^{2208}\times$ state-space violation of Axiom II!
2. **CE-2b — Honest Tick-by-Tick `FlatBitPool` Stacking ($B_{\rm core} = 96{,}000$ bits, Adam $m_{\rm opt} = 96$, $D_{\rm out} = 16{,}384$):**

| Training Schedule | Frozen Bit Formula (`int4_packed_bits`) | Legal Stages $K$ | Peak `used_bits` ($\le 96{,}000$) | Total Legal Params | Gain vs. Monolithic |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Monolithic Legal Adam** | `96`b/param active (`1,001` rejected) | `1` | `96,000` (`100.0%`) | **`1,000`** | `1.000×` |
| **Progressive Per-Chunk `int4`** ($\Delta P = 100, G = 100$) | `4*100 + 1*8 = 408`b (`4.08`b/p) | **`212`** (`424` ticks) | **`95,688`** (`0` violations) | **`21,200`** | **`21.200×` (`106/5`)** |
| **Progressive Group-Wise `int4`** ($\Delta P = 64, G = 32$) | `4*64 + 2*8 = 272`b (`4.25`b/p) | **`331`** (`662` ticks) | **`95,904`** (`0` violations) | **`21,184`** | **`21.184×` (`2648/125`)** |

   - *Synchronous Outlet Enforcement (`D_out = 4,096 < 9,192`):* Attempting a 1-tick flush of the `9,192`-bit scratchpad fails (`outlet_exceeded`) and deferred eviction fails (`deferred_deletion_rejected`), whereas serial reversible flushing in exact $T_{\rm flush} = \lceil 9{,}192 / 4{,}096 \rceil = \mathbf{3}$ ticks succeeds with exact bath conservation (`9,192` bits). At intermediate $D_{\rm out} = 9{,}200$, in-place scratchpad-delta eviction (`9,192 <= 9,200`) succeeds in 1 tick while monolithic plastic-record eviction (`9,600 > 9,200`) is rejected.

---

## 3. Theorem 3 — Minimal 4-Invariant Neural Contract for Layer 3

### 3.1 `[Conditional Theorem]` Exact Statement of the 4 Necessary & Sufficient Layer 3 Invariants
*Extra Premises:* Axioms I–III + Premises N-1, N-2, N-3 (`C05`, `C09`, `C25`, `C26`, `C29`, `C38`) for any Layer 3 continuous neural world-model organ $(f_\phi, T_\psi, q_\theta)$ interfaced with Layer 1 `FlatBitPool` and Layer 2A referees on verified support $\mathcal B$ with target empowerment $b_{\rm req} > 0$, confidence $1-\alpha$, decision margin $\tilde\Delta > 0$, and required rollout horizon $k_{\rm req} \in \mathbb Z_{\ge 1} \cup \{+\infty\}$.

Define the **4-Invariant Layer 3 Neural Contract**:
- **Invariant I1 (`C26` + `C38` — DPI-Safe Multimodal LSE & Finite-Sample RIPr Floor):** Continuous bit-gain uses self-consistent Log-Sum-Exp finite mixtures $\mathcal L_{\rm LSE}(q_\theta) = \mathbb E[\log_2(q_\theta(Y\mid W)/\bar q_\theta(Y))] \le I(Y; W) \le H(W)$, and prospective $M$-symbol Bayes-MAP symbolization $\phi_\theta$ clears Layer 2A's finite-sample RIPr floor $B_{1/2}^{\rm safe} = \frac{[\widehat{\mathrm{TV}} - \Delta_{\rm RIPr}(N, K, \alpha)]_+^2}{2\ln 2} \ge b_{\rm req}$ (forcing $N > N_{\rm refuse}(K,\alpha)$).
- **Invariant I2 (`C05` + `C09` + `C38` — Paired Action-Contrast Non-Collapse Variance & Rank Floor):** Under paired action contrast (`C09`: $\frac12\mathbb E\|Z_{t+1}(W,U)-Z_{t+1}(W,U')\|_2^2 = \mathbb E[\mathrm{tr}\,\mathrm{Cov}(Z_{t+1}\mid W)]$), the latent encoder obeys
  $$
   \mathbb E\big[\mathrm{tr}\,\mathrm{Cov}(Z_{t+1}\mid Z_t)\big] \;\ge\; \max\!\Big\{(2\sigma^2\ln 2)\,b_{\rm req},\; p\,\sigma^2\big(2^{2 b_{\rm req}/p}-1\big)\Big\},
   \qquad
   \mathrm{rank}\big(\mathrm{Cov}(Z_{t+1}\mid Z_t)\big) \;\ge\; \left\lceil \frac{2 b_{\rm req}}{\log_2(1 + V_{\max}/\sigma^2)} \right\rceil.
  $$
- **Invariant I3 (`Theorem 1` + `C25` — Quantization-Safe Lipschitz & Group-Scale Ceiling):** On verified support $\mathcal B$, post-`int4` transition perturbation satisfies $\varepsilon_q(G, 4, L_w, W_{\max}) \le (1-\eta)\tilde\Delta - \varepsilon_0$ (for $k_{\rm req} = +\infty$) or $\varepsilon_q < \tilde\Delta / \Phi_\eta(k_{\rm req}) - \varepsilon_0$ (for finite $k_{\rm req}$), enforced by group-size selection $G \le G_{\max}$ or Lipschitz clamping $L_w \le L_{\max}^{\rm int4}$.
- **Invariant I4 (`Theorem 2` + `C38` + Axioms II–III — Frozen `int4` Base + Orthogonal `D_res` Billed Scratchpad):** On every tick $t$, $B_{\rm frz}(\theta_{\rm bank}) + m_{\rm opt}\Delta P_{\rm res} + B_{\rm act} \le B_{\rm core}$ (zero un-billed optimizer state), converged resident organs remain immutable in frozen `int4` `OrganBank` ($P_{\rm frozen} g_{\rm new} = 0 \implies \Delta L_1 \equiv 0$), adaptation routes through orthogonal `D_res` chunks, and scratchpad release $\Delta B_{\rm flush}$ exports synchronously through $D_{\rm out}$ in $T_{\rm flush} = \lceil\Delta B_{\rm flush}/D_{\rm out}\rceil$ ticks inside clean bath $N_b$.

### 3.2 `[Sharp Counterexample / Failure Boundary]` 4-Row Irreducibility (Necessity) Matrix & Conditional Sufficiency

1. **Necessity (Irreducibility):** No subset of 3 invariants implies the 4th; dropping **any single invariant** admits an exact finite witness of catastrophic Axiom failure while the other 3 invariants hold strictly:

| Dropped Invariant | Held Invariants | Concrete Exact Failure Witness (Cold-Verified in Suite 5) | Operational Failure |
| :---: | :---: | :--- | :--- |
| **Drop I1 only** | I2, I3, I4 hold | `C26` Stick-vs-Slip single-Gaussian NLL (`3.9829 > 1.0` fake bits) OR `C38` under-sampled null ($N=4, K=4 \implies \Delta_{\rm RIPr} \ge 1$) | **DPI forgery** / **`89.1%` passive mirage growth** |
| **Drop I2 only** | I1, I3, I4 hold | Rank-0 collapsed encoder $f_\phi(x)\equiv z_0$ ($L_w=0\Rightarrow\varepsilon_q=0$, `0` bits, $\mathcal L_{\rm LSE}=0\le 1$) OR rank-1 bottleneck (`rank=1 < 2`) | **Zero-loss latent collapse** ($\mathcal L_{\rm pred}=0$, $B_\lambda=0$) |
| **Drop I3 only** | I1, I2, I4 hold | **CE-1** unclamped $L=10$ per-tensor `int4` (`24`b, valid LSE & full rank, legal `FlatBitPool`) | **Post-`int4` horizon collapse** ($k^*_{\rm fp32}=+\infty \to k^*_{\rm int4}=0$) |
| **Drop I4 only** | I1, I2, I3 hold | **CE-2a/b** un-billed Adam (`24×` cap breach / `97,200 > 96,000`) OR `C38` CE-2 un-isolated shared-backbone overwrite (`11×` Task-1 loss) | **Axiom II bit smuggling** OR **`11×` catastrophic forgetting** |

2. **Conditional Sufficiency (Why No Extra Heuristic Regularizers Are Required for Axiom Soundness):** Under Axioms I–III and Premises N-1–N-3, satisfying $\mathbf{I1 \land I2 \land I3 \land I4}$ jointly guarantees:
   - **(S1) Sound Causal Admission:** By I1, $\mathcal L_{\rm LSE} \le I(Y; W) \le H(W)$ and $B_{1/2}^{\rm safe} \le B_{1/2}(W)$ with probability $\ge 1-\alpha$ (`0` passive-decoy admission).
   - **(S2) Non-Collapsed Controllable Representation:** By I2, conditional latent variance and active rank are strictly bounded away from `0`, blocking every degenerate $\mathcal L_{\rm pred}=0$ attractor.
   - **(S3) Certified Post-`int4` Rollout Tube:** By I3, $\mathrm{TV}(\mu_k, \widehat\mu_k^{\rm int4}) \le (\varepsilon_0+\varepsilon_q)\Phi_\eta(k) < \tilde\Delta$ for all $k \le k_{\rm req}$ (or all $k \le N_b$), certifying zero post-quantization decision reversal.
   - **(S4) Legal Zero-Forgetting Continual Scaling:** By I4, `used_bits(t) <= B_core` on every tick (zero bit smuggling), `Delta L_1 = 0` on every frozen `OrganBank` organ, and legal frozen capacity scales up to $\frac{m_{\rm opt}}{m_{\rm frz}} P_{\rm mono}$ (`24×` Adam).
   *Precision Boundary:* I1–I4 eliminate ad-hoc heuristic regularizers (e.g., VICReg covariance penalties, arbitrary L2 weight decay, heuristic EWC) for **Axiom I–III soundness**; architectural choices affecting *optimization convergence speed* $C_{\rm learn}$ (`C30`, e.g., LayerNorm, residual skips, domain equivariance) remain orthogonal efficiency levers outside Axiom soundness.

---

## 4. `[Implementation Proposal]` Phase 2 Minimal Blueprint (`PortBridge` + Layer 3 Neural Contract)

Designed as the drop-in Phase 2 interface for `OCCAM-FLOW v5` without modifying any frozen Layer 1 (`axiom_core.py`) or Layer 2A kernel:

1. **Layer 2A Write-Locked Contract Auditor (`L2A.neural_int4_contract_auditor`, `mutable_online=False`, pure Python stdlib ONLY):**
   Reference implementation cold-verified in [`checks/continuous_to_int4_neural_contract.py`](../checks/continuous_to_int4_neural_contract.py):
   - `audit_i1_lse_and_ripr(lse_bits, h_w_bits, tv_hat, n_samples, k_bins, alpha, b_req)`: rejects DPI violations (`lse_bits > h_w_bits`), under-sampled channels (`Delta_RIPr >= 1`), and sub-threshold empowerment (`B_safe < b_req`).
   - `audit_i2_non_collapse(trace_cov, rank_cov, sigma_sq, v_max, dim_p, b_req)`: enforces exact `C38` conditional variance and effective-rank floors on paired action-contrast batches (`C09`).
   - `audit_i3_quantization_horizon(eps_0, eta, delta_tilde, eps_q, k_req)` & `select_min_bit_scheme(...)`: computes exact `Fraction` $\varepsilon_{\rm int4} = \min(1, \varepsilon_0 + \varepsilon_q)$ and $k^*_{\rm int4}$, rejects any organ failing $k^*_{\rm int4} \ge k_{\rm req}$, and automatically selects the minimum-bit scheme across `{per_tensor_int4, group_int4(G*), per_tensor_int8}` (or emits `clamp_lipschitz_required`).
   - `audit_i4_scratchpad_and_freeze(pool, delta_p, m_opt, frozen_bits, act_bits, frozen_bank_immutable)`: verifies `frozen_bank_immutable == True`, `frozen_bits <= plastic_bits`, `pool.used_bits + plastic_bits <= pool.capacity_bits` BEFORE allocating optimizer tensors, and returns exact synchronous flush ticks $T_{\rm flush} = \lceil(B_{\rm plast} - B_{\rm frz})/D_{\rm out}\rceil$.
2. **`PortBridge` Lifecycle Protocol (Continuous Layer 3 $\leftrightarrow$ Discrete Layer 1/2A):**
   - *Step 1 (Read-Only Port Intake, `C29` $K_{\rm port}$):* Raw continuous port tuples $(X_t, U_t, Y_t)$ feed (a) frozen prospective $M$-symbol Bayes-MAP symbolizer $\phi_\theta$ (`C26`) $\to$ Layer 2A `solve_ripr`, and (b) Layer 3 `D_res` plastic module.
   - *Step 2 (Pre-Plasticity `FlatBitPool` Reservation, Theorem 2A):* Before creating `fp32` weights/Adam buffers for a new `D_res` chunk of size $\Delta P$, `PortBridge` allocates `m_opt * Delta_P + B_act` bits in `FlatBitPool` (split into `organ_base` + `scratchpad_delta` records so freeze flush exports only $\Delta B_{\rm flush}$).
   - *Step 3 (Four-Invariant Audit & `int4` `OrganBank` Freeze):* Upon convergence, `PortBridge` packs weights via symmetric `int4` (`int4_packed_bits`), audits **I1 $\land$ I2 $\land$ I3 $\land$ I4** via `NeuralInt4ContractAuditor`, commits the immutable `int4` record via `AtomicEdits.freeze_or_retire`, and flushes `scratchpad_delta` through `D_out` over $T_{\rm flush}$ synchronous ticks.
   - *Step 4 (Fail-Closed Rejection):* Any single-invariant violation aborts freeze, keeps `OrganBank` untouched, and reverts/flushes the failed `D_res` scratchpad cleanly through `D_out`.

---

## 5. Cold Verification Summary (`checks/continuous_to_int4_neural_contract.py`)

Executed cold via `venv_w42/Scripts/python.exe -I -B research/jepa/checks/continuous_to_int4_neural_contract.py` (**`EXIT=0`**, **`303` exact checks**, **`0` discrepancies**, pure Python stdlib ONLY):

| Suite | Exact Checks | Verified Core Claims |
| :--- | :---: | :--- |
| `T1_quant_geometry` | **`73`** | Verbatim `int4_packed_bits` parity, exact $b \in \{2,3,4,5,8\}$ coordinate bounds, argmax `0`-error, literal equality at all `14` `int4` midpoints, outward-scale bound, 1-outlier $\ell_1$/$\ell_2$ grouping reduction, sharp softmax TV-Lipschitz $\frac14\operatorname{osc}\le\frac12\|\cdot\|_\infty$, Gaussian `erf`/Pinsker TV sandwich, exact depth-3 ReLU telescoping. |
| `T1_dobrushin_pareto` | **`85`** | Exact `Fraction` $k^*(\varepsilon,\eta,\tilde\Delta)$ vs `math.log`, exact infinite-horizon conservation boundary `=`, finite-$k_{\rm req}$ strict `<` boundary, Direction-1 un-reaudited $\eta_{\rm fp32}+2\varepsilon_q$ corollary (`1/12` vs `3/20`), minimum bit-width $b_{\min}$, 3-regime `FlatBitPool` Pareto diagram (`264`b vs `288`b [`65/36` saved over `520`b `int8`] vs `520`b). |
| `CE1_horizon_collapse` | **`43`** | Exact `Fraction` 2-state clipped-affine chain ($k^*_{\rm fp32}=+\infty$, 12-step exact tube) collapsing to $k^*_{\rm int4}=0$ ($\frac{9}{28}>\frac{3}{10}$ step-1 reversal), cured by $G=2$ group-`int4` (`787/5600 < 3/20`) AND $L_{\rm clamp}=\frac12$ (`29/200 < 3/20`, `24`b); plus `CE-1b` 2-state softmax-logit collapse & cure. |
| `T2_stacking_and_CE2` | **`76`** | Constructive `2,208`-bit smuggling witness (`24×` $B_{\rm core}$ with `100%` invariant `int4` codes), exact `8×`/`16×`/`24×` stacking ratios & uniqueness lower bound, exact header-aware $\Delta P^*=100, P^*=18{,}400$, tick-by-tick `FlatBitPool` simulation (`21.2×` over `424` ticks, `21.184×` over `662` ticks, `0` cap breaches), synchronous outlet $T_{\rm flush}=3$ & delta-vs-monolithic eviction. |
| `T3_four_invariants_and_auditor` | **`26`** | Full 4-row single-invariant irreducibility matrix (`Drop I1..I4` + composite gate), `C26` `3.9829`b DPI forgery, `C38` `11×` forgetting, rank/variance collapse, and end-to-end `PortBridge` + `NeuralInt4ContractAuditor` lifecycle. |
| **TOTAL** | **`303`** | **`0` discrepancies (`python -I -B`, zero non-stdlib imports).** |

---

## 6. `[Open / External Boundary]` Honest Scope Table: Proved vs. Open

| Status | Domain / Claim | Exact Boundary |
| :--- | :--- | :--- |
| **Proved (Exact Identity)** | `int4_packed_bits` accounting, symmetric $b$-bit rounding $|\hat w_j - w_j| \le W_{\max,g}/(2Q_b)$ & 14-midpoint sharpness, argmax zero error, 1-outlier group reduction, softmax TV-Lipschitz $\frac14\operatorname{osc} \le \frac12\|\cdot\|_\infty$, monolithic vs progressive stacking capacity $P_{\rm stack}(\Delta P)$ (`8×`/`16×`/`24×`), header-aware optimal chunk $\Delta P^*$. | Exact for deterministic symmetric quantization with exact (or outward-rounded $(1+\delta_{\rm sc})$) scales and integer bit accounting inside Axioms I–III. |
| **Proved (Conditional Theorem)** | Quantized Dobrushin tube $\varepsilon_{\rm int4}=\min(1,\varepsilon_0+\varepsilon_q)$, conservation law $\varepsilon_q \le (1-\eta)\tilde\Delta - \varepsilon_0$, 3-regime `FlatBitPool` Pareto diagram, Zero-Bit-Smuggling & uniqueness of frozen `OrganBank` + `D_res`, Minimal 4-Invariant Neural Contract (necessity + conditional sufficiency). | Conditional on `C25` verified support $\mathcal B$ with Dobrushin $\eta < 1$, declared Lipschitz sensitivities $L_w$, `C26` prospective symbolization, and `C38` i.i.d. finite-sample / local quadratic risk premises. |
| **Open / External Boundary 1** | **Quantization-Aware Training (QAT), Hessian-Weighted & Non-Uniform Codes** | Theorem 1 bounds worst-case post-training symmetric rounding ($\Delta_{q,g}/2$). QAT (straight-through estimators), GPTQ/AWQ Hessian-weighted rounding, or non-uniform `NF4` codes can achieve smaller empirical $\varepsilon_q$ than worst-case PTQ; certifying tighter bounds requires additional curvature/weight-distribution assumptions outside Axioms I–III. |
| **Open / External Boundary 2** | **Deep Non-Convex Expressive Penalty of Progressive Freezing** | Theorem 2B proves frozen `int4` stacking + orthogonal `D_res` is uniquely capacity-optimal under Axiom II, but freezing lower layers blocks retroactive cross-task feature co-adaptation (`C38` open boundary); bounding expressive gap vs. monolithic joint backprop in deep nonlinear networks remains task- and architecture-dependent. |
| **Open / External Boundary 3** | **Tight Global Lipschitz Certification of Deep Nonlinear Networks** | Computing the exact global Lipschitz constant $L_w$ of arbitrary deep networks is NP-hard; spectral-norm products (Theorem 1.2 item 4) are valid conservative upper bounds preserving soundness, but can be loose unless layers enforce explicit spectral/1-Lipschitz structure. |
| **Open / External Boundary 4** | **IEEE-754 Finite-Precision Accumulation & Hardware Scale Formats** | Theorem 1.1 covers outward-rounded quantized scales via $(1+\delta_{\rm sc})$, while low-level hardware IEEE-754 floating-point non-associativity and subnormal underflow during matrix multiply lie outside the abstract bit-pool model and must be audited empirically in Phase 2 kernels. |
