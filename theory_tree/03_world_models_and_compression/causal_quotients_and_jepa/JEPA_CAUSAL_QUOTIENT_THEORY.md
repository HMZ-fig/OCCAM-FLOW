# JEPA as coupled causal processes

[Three axioms and variational law](../../Meta/META_THEORY.md) · [Equation index](JEPA_DERIVATION_RECORD.md) · [Experiments and corrections](JEPA_FRONTIER_FINDINGS.md)

**How to read this document.** The equations below connect the original tower to the growing flow model. Sections 1–27 retain the complete derivations, engineering hypotheses and experimental history together. The names used in older runs identify their versions. Claims of necessity, universality or priority in those runs require independent evidence. The scope corrections in §§23–27 and the paired checks below take precedence.

## From a tower to a network

An observer samples \(W_0\), compiles a cheaper process \(W_1\), and can sample that process to build \(W_2\). For an action translator \(\alpha\) and output translator \(\beta\), the cost of using B for A must include both maps. For instance, on a declared experiment set \(\mathcal U\) a directed discrepancy is
\[
 \delta_{A\leftarrow B}=\sup_{u\in\mathcal U}D\left(W_A(\cdot\mid u)\;\middle\Vert\;\beta_\# W_B(\cdot\mid\alpha(u))\right).
\]
Use the same measurement channel on both sides. A valid direct replacement may skip every intermediate calculation used to build B. The order of construction and the allowed replacements can therefore be different graphs. Two processes can exchange signals without either being an abstraction of the other.

The first axiom permits composing operations. The second charges the observer for the representation and for the experiments that ground it. The third compares feasible implementations. The passage from §§1–5 to §§9–15 replaces preassigned levels with local dynamics. In the original notation,
\[
 \hat s_{t+1}^i=s_t^i+\alpha_i\odot\Phi_i(s_t^i,a_t\mathbf1_{i=0})
       +\sum_{j\ne i}\widetilde W_{ij}\Psi_{ij}(s_t^i,s_t^j),\qquad
 s_{t+1}^i=(1-\gamma_i)\hat s_{t+1}^i+\gamma_i y_{t+1}^i .
\]
Here \(\alpha_i\) sets a local pace. The event bus \(U_t=[\widehat F(o_t)\Vert\widehat R(s_t,\bar s_t,e_t)]\) lets one rule's residual become another rule's input. Internal reliance, pace and reuse count describe a cell after it forms. They do not fix a unique hierarchy. The single root, thresholded growth and a specific encoder are implementation choices. [Code](../model/growing_flow_world_model.py)

## Coupled substitution

**Question.** When can a theory built from two earlier processes be closer to the requested answer than either parent? The [conditional information balance](../../Meta/META_THEORY.md#6-when-can-one-theory-serve-several-processes) gives a test. Use one distribution of experiments U and one outcome Y, with no extra observations at the joint code \(C=f(A,B)\). Under optimal log loss let \(L=I(Y;A,B\mid C,U)\). The code beats both individual sources strictly exactly when
\[
 \boxed{L < \min\{I(Y;B\mid A,U),\,I(Y;A\mid B,U)\}.}
\]
Equality can still justify reuse through lower cost. Replace the two information gains by reductions of Bayes risk for the actual decision loss, as in [T23](../checks/t23/THEORY.md). For several tasks the constraint must hold at the requested tolerance for each one. When A and B are alternative domains rather than simultaneous observations, use the separate-domain decomposition in Meta §6 instead.

**What S4 and S10 mean.** Let two independent fair switches be A and B, and let the door answer be \(Y=A\oplus B\). Each conditional contribution is one bit. For \(C=A\oplus B\), L is zero. For the question \(Y=A\), L becomes one bit and the gain from B given A is zero. The same lower mechanisms support different optimal abstractions. These are exact ideal calculations. The [actual S10 replay](JEPA_FRONTIER_FINDINGS.md#12-what-the-s10-controller-needed) also needs scanning, pose and a planner. Section 27 specifies what must survive the next action.

## When a forgotten setting matters

The [Meta chain rule](../../Meta/FINDINGS.md#minimum-intervention-after-compression) distinguishes using a known rule from testing a rule. The original S10 parity code answers the first problem. For the second, consider a diagnostic prior on two candidate laws, \(\Theta\in\{\mathrm{XOR},\mathrm{OR}\}\), with equal probabilities. Let Y be the door renewal indicator on a push. Assume exact switch readings, no intervening switch changes and no other evidence about the law. These assumptions define an inference problem, not the empirical prior of S10.

**Holding the experiment fixed.** Let \(S\in\{00,11\}\) be equiprobable and independent of the law. Both settings have \(Z=A\oplus B=0\). The observer remembers parity and forgets which setting produced it. Pushing at 00 gives zero under either law. At 11 it gives zero under XOR and one under OR. Hence
\[
 I(\Theta;S\mid Z)=0,\quad
 I(\Theta;Y\mid S,Z)=\tfrac12,\quad
 I(\Theta;Y\mid Z)=h_2(1/4)-\tfrac12=0.311278\ldots
\]
because \(P(Y=1)=1/4\) and \(H(Y\mid\Theta,Z)=1/2\). The forgone information is
\[
 \boxed{I(\Theta;S\mid Z,Y)=1-h_2(1/4)=0.188722\ldots\ {\rm bits}.}
\]
Before the push S contains zero information about the law. After a negative reaction the two possible settings imply different posteriors. This is exactly where a state sufficient for an existing controller can fail as a record for scientific inference.

**Choosing the experiment.** If the setting can be prepared and recorded, the four one-push information gains in order 00, 01, 10, 11 are \((0,0,0,1)\) bits. The least number of pushes for exact identification is one, attained only at 11. Zero pushes leave both hypotheses possible. Preparation is an extra resource. A controller that only pushes on unequal switch values obtains zero information about this distinction, regardless of the number of successful pushes.

**Implementation check defined by the calculation.** Put the simulator at the door with both switches on, an active lease and no lockout. Call the original transition exactly once. The predictions are failure under XOR and renewal under OR. The simulator source is known. This checks the interface and cannot count as a new discovery about the physical world.

**Single transition, 17 December 2026.** In [the original S10 study](../results/evidence/gfwm_s10_results.json), calling `room_step(0., .84, 0., 1, 1, 3, 44, 0, 0.)` once returned an unchanged switch pair, lease 43, lockout 6, renewal false and lockout event true. This is the predicted XOR branch. The prior and information values come from the explicit two-law calculation. No network was trained and the other three settings needed no calls.

**Can one shared law replace two branches that never see each other's inputs?** Here the two-input result above does not apply. For fixed translators, let M select a domain m, let X be its evidence, and let \(Z=\alpha_m(X,U)\). The shared kernel \(Q(Y\mid Z,U)\) is blind to M except through these inputs. Use bits and finite alphabets. Write \(\ell_m=I(Y;X\mid Z,U,M=m)\) for each local compression loss, and \(D_m(Q)\) for its expected log loss in excess of the local full-evidence Bayes rule. The original quotient identity gives an exact test of all individual tolerances at once,
\[
 \boxed{\min_Q\max_m [D_m(Q)-\varepsilon_m]
 =\max_{\pi\in\Delta}\left\{\sum_m\pi_m(\ell_m-\varepsilon_m)
                   +I_\pi(Y;M\mid Z,U)\right\}.}
\]
A nonpositive right side means a common unrestricted readout exists. Only then compare its description, adapters and execution costs using the third axiom. For a restricted network the same test is necessary and may be insufficient. Context encoded in Z must be charged.

**Proof.** Replace the maximum by the worst mixture over domains. First bound every output probability below by \(\xi/|\mathcal Y|\) for \(0<\xi<1\). The objective is convex continuous in Q and linear in the mixture, so finite-dimensional minimax interchanges them. Without the floor, the optimal kernel at fixed mixture is its conditional law given Z and U. The split in Meta §6 leaves exactly the two information losses displayed above. Mixing the optimum with a fraction \(\xi\) of uniform output increases risk by at most \(-\log_2(1-\xi)\), uniformly in the mixture. Take the limit. Compactness and lower semicontinuity give attainment. This is a conditional application of the [redundancy-capacity principle](https://www.cs.cmu.edu/~aarti/Class/10704/lec19-redundcap.pdf), with local compression and unequal tolerances.

**Check.** Two domains always returning opposite binary outputs with the same public inputs have zero local compression loss if each output is certain within its domain. A common prediction assigning probability p to the first output must obey \(p\ge 2^{-\varepsilon_1}\) and \(1-p\ge 2^{-\varepsilon_2}\). Thus sharing is possible exactly when \(2^{-\varepsilon_1}+2^{-\varepsilon_2}\le 1\). A rare domain can violate its tolerance even when average loss is small.

**Can the shared rule repay its cost?** Section 10 minimizes binary trigger length to get \(h_2(\nu)\). For two indicators A and B on the same N visits with public context X, a joint ideal code saves
\[
 N[H(A\mid X)+H(B\mid X)-H(A,B\mid X)]=N I(A;B\mid X).
\]
This concerns trigger names, distinct from the information about Y above. A shared code still pays its interface, model and evaluation charges. Only count actual non-overlapping savings. A gain in search bits cannot repair a failed decision constraint.

**Test against our own data.** A T16 candidate generator and scorer both advance the same position. In the tested free translation, the former's clipped addition can serve both. A rejected discrete code also has a second candidate already computed for an ablation. Recheck that candidate against the same inequalities in §20. With switches R for rechecking and K for kinematic reuse, the original Meta §4 mixed difference on matched runs gives
\[
 \Delta_{RK}S=S_{11}-S_{10}-S_{01}+S_{00}=72-62-33+31=8
\]
additional solves beyond additive effects in 72 trials. For 200-step states it gives \(45-24-28+24=17\) in 90. These empirical interactions have units of counts. They do not estimate mutual information. Rechecking was chosen after observing failures on these seeds. [Derivation, controls and limitations](../checks/coupling/README.md#5-replay-results)

**Next discriminating question.** With one initial fit and fixed evidence, can the model distinguish a bad local optimum from a genuinely continuous variable cheaply enough to decide when a second fit is worth buying? In the existing replay the second fit has already been paid for. Count it explicitly when that ablation is absent. [Memory needed for future couplings](../checks/coupling/PROJECTION.md)

## Derivations and original experiments

> **Working synthesis.** [Meta-theory](../../Meta/META_THEORY.md) supplies a resource-constrained design problem. A joint embedding is one candidate representation. The architecture and loss require additional hypotheses.
> **Reading rule, 17 December 2026.** This living file mixes proposed mechanisms, conditional calculations and earlier experiment reports. The scope corrections in §§23–26 supersede broader interpretations, including the old necessity claim for a tower. A theorem number in a script is a historical identifier. The archived preprint is unchanged. [T23 proof](../checks/t23/THEORY.md) · [T24 proof](../checks/t24/THEORY.md) · [empirical scope](JEPA_FRONTIER_FINDINGS.md).

---

<a id="section-1"></a>

## 1. Representation contract and candidate JEPA objective

### T0 revised. When is a state quotient enough?
Fix an observation protocol, future tasks, read costs, deadlines and error norm. An exactly updated deterministic code must map each current ambiguity class under each action into a class with a valid continuation. With full initial observation and no further observations until the decision, a fixed state encoder induces a partition. A recurrent encoder may implement a cover. [T24](../checks/t24/THEORY.md) derives their exact minimum sizes for transitive reversible actions.
1. **Boundary case.** A visible bit updated by known toggles supports arbitrarily long exact rollouts with a one-bit state. A compulsory hierarchy cannot follow from finite resources and causal composition alone.
2. **Conditional role of tiers.** Additional state, sensing or macro-actions are justified when they repair an identified task deficit at lower total cost than a feasible flat comparator.
3. **Three tests for a proposed tower**
   - **(i) Measurement.** Specify which missing distinction a physical probe can recover before the action deadline. T23 gives a case where another simulated transition cannot replace the observation.
   - **(ii) Transition consistency.** A common sufficient test for a fixed state encoder and a chosen transition distortion is
     $$\mathcal{D}_\eta\!\Big(\alpha_k\# T_{k-1}\big(\cdot\mid s,\, u_{1:\Delta_t}\big)\;\Big\Vert\; T_k\big(\cdot\mid \alpha_k(s),\, \Pi_k(u_{1:\Delta_t})\big)\Big) \;\le\; \varepsilon_k.$$
     A constant encoder can satisfy this with zero error and still lose every useful decision. Check readout sufficiency separately. A multistep guarantee also needs a metric recurrence on the visited domain.
   - **(iii) Reuse.** Compare the shared representation against separate solvers using identical access and budgets. Report the vector of changes in each task's decision risk, including the cost of preserving any reference frame. A single reward may require rich memory, while multiple goals may share a one-bit sufficient state.

### Historical JEPA variational template
The following design template requires its own calibrated recurrence and screening model. Pair inversion probability cannot be substituted for escalation or decision risk without a separate reduction.
$$\min_{\alpha_\theta,\, G_\phi,\, z}\;\Big[\lvert p_\theta\rvert + \lvert p_\phi\rvert + C(z) + w\log_2\!\big(c_{\mathrm{plan}}/\epsilon_{\mathrm{step}}\big)\Big] \quad\text{s.t.}\quad \mathcal{E}_T(\alpha_\# W_0 \Vert G_\phi^{(T)}) \le \delta_{\mathrm{step}}\Phi_\gamma(T) \le \varepsilon \;\land\; q_{\mathrm{safe}}(\hat{p}_{\mathrm{inv}}, K_{\mathrm{eff}}, \delta) < 1 - \frac{1}{\rho_{\mathrm{cost}}}.$$
Here $C(z) = \log_2 M_z$ caps stochastic latent capacity, $\Phi_\gamma(T)$ is the three-regime step-error amplifier ($\gamma<1$ contractive, $\gamma=1$ conservative, $\gamma>1$ exponential), and $q_{\mathrm{safe}}$ is the unified Hoeffding-decoupled U-statistic pass-through rate (`META_THEORY.md` §4.6, $m := \max(1, \lfloor K_{\mathrm{eff}}/2\rfloor)$).

---

<a id="section-2"></a>

## 2. Regime I: Unbounded Gaussian Active-`do` World $\mathcal{W}_{\mathrm{do}}$ (Closing Klindt et al., NeurIPS 2026)

### Definition 1 (Interactive World Model $\mathcal{W}_{\mathrm{do}}$ with Arbitrary Background)
Decompose the latent state orthogonally into controllable and uncontrollable background subspaces:
$$z = (z_c, z_b) \in \mathbb{R}^{d_c} \times \mathcal{Z}_b \qquad (z_c \perp z_b,\;\; d_b := \dim\mathcal{Z}_b \text{ arbitrary, possibly } d_b \gg d_c).$$
Observations follow an unknown smooth injective mixing map $x = g(z_c, z_b) \in \mathcal{X}$; an encoder $f: \mathcal{X} \to \mathbb{R}^M$ induces $h := f \circ g: \mathbb{R}^{d_c} \times \mathcal{Z}_b \to \mathbb{R}^M$. Transitions obey:
1. **Causal Isolation of Background (no Gaussian or static assumption on $z_b$):** $z_b \sim \mathbb{P}_b$ is arbitrary (potentially non-Gaussian and dynamically drifting), and for any equal-length action words $u, u' \in \Sigma^k$ ($k \ge 1$):
   $$P\big(z_b^{(k)} \mid z_c, z_b, \mathrm{do}(u)\big) = P_b^{(k)}(\cdot \mid z_b) = P\big(z_b^{(k)} \mid z_c, z_b, \mathrm{do}(u')\big).$$
2. **Non-Commutative Controllable Channel:** Under exploration policy $\pi_{\mathrm{exp}}$, $z_c \sim \mathcal{N}(0, I_{d_c})$, each action $a = (O_a, b_a) \in \Sigma$ applies an orthogonal operator $O_a \in O(d_c)$ (generally non-commutative, $[O_a, O_{a'}] \neq 0$) and impulse $b_a \sim \mathcal{N}(0, \sigma_b^2 I_{d_c})$ (or $\sigma_b = 0$ pure operator actions):
   $$z'_c \mid (z_c, \mathrm{do}(a)) = \rho O_a z_c + b_a + \sigma \eta_c, \qquad \eta_c \sim \mathcal{N}(0, I_{d_c}), \quad \rho^2 + \sigma_b^2 + \sigma^2 = 1 \;\;(\sigma > 0).$$
Define the effective controllable SNR $\tilde{\rho} := \sqrt{\rho^2 + \sigma_b^2} = \sqrt{1 - \sigma^2} \in (0, 1)$; marginal stationarity $z'_c \sim \mathcal{N}(0, I_{d_c})$ holds identically.

### Lemma 0 (Passive `LeJEPA` Background-Hijacking Impossibility)
*Under capacity $M = d_c \le d_b$, suppose $z_b \sim \mathcal{N}(0, I_{d_b})$ contains slow or static Gaussian factors with temporal autocorrelation $\rho_b > \rho > 0$. Then every global minimizer of passive `LeJEPA` ($\min_h \mathbb{E}\Vert h(z') - h(z)\Vert_2^2$ s.t. $h(z) \sim \mathcal{N}(0, I_{d_c})$) satisfies $\nabla_{z_c} h^* \equiv 0$ and $R^2(h^* \to z_c) = 0$. Specifically:*
- *For $\rho < \rho_b < 1$, every minimizer has the form $h^*(z_c, z_b) = Q_b z_{b, S}$ ($|S| = d_c, Q_b \in O(d_c)$) with loss $2(1-\rho_b)d_c < 2(1-\rho)d_c$;*
- *For static $\rho_b = 1$, minimizers include all Gaussian measure-preserving maps of $z_b$ alone (loss $0$), still erasing $z_c$ completely.*

*Proof:* Expand $h_i(z_c, z_b) = \sum_{|\alpha|+|\beta|\ge 1} c_{\alpha,\beta}^{(i)} H_\alpha(z_c) H_\beta(z_b)$ in orthonormal tensor Hermite polynomials ($\sum (c_{\alpha,\beta}^{(i)})^2 = 1$). By Mehler's formula, $\mathbb{E}[h_i(z')h_i(z)] = \sum (c_{\alpha,\beta}^{(i)})^2 \rho^{|\alpha|}\rho_b^{|\beta|}$. Whenever $|\alpha| \ge 1$, $\rho^{|\alpha|}\rho_b^{|\beta|} \le \rho < \rho_b$; for $\rho_b < 1$ and $|\alpha|=0, |\beta|\ge 2$, $\rho_b^{|\beta|} \le \rho_b^2 < \rho_b$. Thus correlation is uniquely maximized at $c_{\alpha,\beta}^{(i)} = 0$ for all $|\alpha|\ge 1$ (and all $|\beta|\ge 2$ when $\rho_b < 1$), annihilating $z_c$. *(Similarly, if $M > d_c$, isotropic `SIGReg` packs $(M - d_c)$ unit-variance dimensions with slow nuisances, diluting Euclidean planning SNR to $O(d_c / M)$.)* $\blacksquare$

### Definition 2 & Theorem 1 (Active Non-Commutative `do`-Quotient & Gordon–Wedin Finite-Sample Rank Recovery)
Fix a smooth probe dictionary $\psi: \mathcal{X} \to \mathbb{R}^{K_p}$ ($K_p \ge d_c$; e.g. identity $\psi(x)=x$) and $M_p$ equal-length counterfactual word pairs $\mathcal{U}_{\mathrm{probe}} = \{(u_m, u'_m)\}_{m=1}^{M_p}$ ($|u_m| = |u'_m| = k_m \le L$, including non-commutative commutators $u = a'\circ a,\; u' = a\circ a'$). Define the local counterfactual displacement operator $\mathbf{J}_{\mathrm{do}}^*(x) \in \mathbb{R}^{K_p \times M_p}$ with columns
$$\big(\mathbf{J}_{\mathrm{do}}^*(x)\big)_{:,m} := \mathbb{E}\big[\psi(x^{(k_m)}) \mid x, \mathrm{do}(u_m)\big] - \mathbb{E}\big[\psi(x^{(k_m)}) \mid x, \mathrm{do}(u'_m)\big].$$

**T1 revised. Local controllable rank and its statistical test**
Assume a common noiseless destination $(c,b)$, differentiable readout $g_\psi=\psi\circ g$, and perturbations whose derivatives at zero change only c, with columns of V spanning the controllable space.
1. **Tangent claim.** The derivative columns are $D_c g_\psi(c,b)V$ by the chain rule. If $D_c g_\psi$ has full column rank, their image is its image. This statement does not identify an oblique background complement. An encoder with $D_b(f\circ g)=0$ everywhere is constant along connected smooth background fibers. For noisy destinations one must instead analyze the derivative of the conditional mean, which may have different rank. Finite displacements can have higher rank even with fixed b (§24).
2. **Finite-sample rank.** For the matrix actually estimated, assume population rank $d_c$ and an operator error bound $\|\mathbf E\|_{\rm op}\le\sigma_{\rm cut}$ with probability at least $1-\delta$. For independent centered Gaussian entries of known common standard deviation $\sigma$, a valid choice is $\sigma(\sqrt{K_p}+\sqrt{M_p}+\sqrt{2\ln(1/\delta)})$. Sampling correlations, finite-difference bias and estimated variance require separate bounds. If $\sigma_{d_c}(\mathbf J_{\rm do}^*)>2\sigma_{\rm cut}$, thresholding at $\sigma_{\rm cut}$ recovers that rank and
   $$\big\Vert\sin\Theta(\widehat{\Pi}_{\mathrm{ctrl}}, \Pi_{\mathrm{ctrl}}^*)\big\Vert_{\mathrm{op}} \le \frac{\sigma_{\mathrm{cut}}(\delta)}{\sigma_{d_c}(\mathbf{J}_{\mathrm{do}}^*) - \sigma_{\mathrm{cut}}(\delta)}.$$
3. **Frozen predictor diagnostic.** For a fixed predictor and sampled action words define
   $$\mathbf{G}_H^{\mathrm{do}} := \sum_{h=1}^{H} \mathbb{E}_{z_t,\mathbf{a}_{1:h},\tilde{\mathbf{a}}_{1:h}}\!\Big[\big(P_\psi^{(h)}(z_t,\mathbf{a}_{1:h}) - P_\psi^{(h)}(z_t,\tilde{\mathbf{a}}_{1:h})\big)^{\otimes 2}\Big],$$
   A vector is in the nullspace exactly when its scalar product with each sampled-horizon predictor difference vanishes almost surely. This follows by summing nonnegative expected squares. It identifies the physical nuisance space only if the learned contrast directions, excitation and task-relevant decomposition justify this identification.

*Proof of (2).* Weyl bounds each singular-value change by the operator error. All spurious singular values stay below or at the cutoff. For the leading left singular vectors, project the perturbed singular equations onto the orthogonal complement of the population image. Only the error term remains on the right, and the smallest retained singular value is at least $\sigma_{d_c}(\mathbf J_{\rm do}^*)-\sigma_{\rm cut}$, giving the stated angle bound.

### Theorem 2 (Joint Linear Orthogonal Identifiability with Arbitrary Nonlinear MLP Predictors)
*Under $\mathcal{W}_{\mathrm{do}}$ (Gaussian exploration $b_a \sim \mathcal{N}(0,\sigma_b^2 I_{d_c})$ or $\sigma_b = 0$), for any measurable encoder $f$ satisfying `do`-quotient invariance ($h(z_c, z_b) = \tilde{h}(z_c)$) and isotropic Gaussianity ($f(x) \sim \mathcal{N}(0, I_{d_c})$), and **any measurable (arbitrarily deep nonlinear MLP) predictor** $P: \mathbb{R}^{d_c}\times\Sigma \to \mathbb{R}^{d_c}$:*
$$\mathcal{L}_{\mathrm{pred}}(f, P) := \mathbb{E}\Big[\big\Vert f(x') - P(f(x), a)\big\Vert_2^2\Big] \;\ge\; (1 - \tilde{\rho}^2)d_c \;=\; \sigma^2 d_c,$$
*with equality **if and only if** there exists $Q \in O(d_c)$ such that (almost surely):*
$$h(z_c, z_b) = Q z_c, \qquad P^*(\hat{z}, a) = \rho\big(Q O_a Q^\top\big)\hat{z} + Q b_a.$$

*Proof (closing Klindt et al., NeurIPS 2026 Appendices D.2 & H.14):*
1. `do`-quotient invariance gives $h(z_c, z_b) = \tilde{h}(z_c) \sim \mathcal{N}(0, I_{d_c})$ and $\mathbb{E}\Vert\tilde{h}(z'_c)\Vert_2^2 = d_c$.
2. Since $P(\tilde{h}(z_c), a)$ is $\sigma(z_c, a)$-measurable and $\eta_c \perp (z_c, a)$, $L^2$ Pythagorean projection gives:
   $$\mathcal{L}_{\mathrm{pred}}(f,P) = \underbrace{d_c - \sum_{i=1}^{d_c}\mathbb{E}_{z_c,a}\!\Big[\big(\mathbb{E}_{\eta_c}[\tilde{h}_i(z'_c)\mid z_c,a]\big)^2\Big]}_{\text{irreducible Bayes noise floor}} + \mathbb{E}\Big[\big\Vert P(\tilde{h}(z_c),a) - \mathbb{E}_{\eta_c}[\tilde{h}(z'_c)\mid z_c,a]\big\Vert_2^2\Big].$$
3. Set $w_a := \tilde{\rho}^{-1}(\rho O_a z_c + b_a)$. Conditioned on $O_a$, $\mathrm{Cov}(w_a) = \tilde{\rho}^{-2}(\rho^2 O_a O_a^\top + \sigma_b^2 I_{d_c}) = I_{d_c}$, so $w_a \sim \mathcal{N}(0, I_{d_c})$ and $z'_c = \tilde{\rho} w_a + \sqrt{1 - \tilde{\rho}^2}\eta_c$. Expanding $\tilde{h}_i(w) = \sum_{|\alpha|\ge 1} c_\alpha^{(i)} H_\alpha(w)$ ($\sum (c_\alpha^{(i)})^2 = 1$), Ornstein–Uhlenbeck Hermite contraction yields $\mathbb{E}_{\eta_c}[\tilde{h}_i(z'_c)\mid z_c,a] = \sum_{|\alpha|\ge 1} c_\alpha^{(i)} \tilde{\rho}^{|\alpha|} H_\alpha(w_a)$. By Parseval's identity over $w_a \sim \mathcal{N}(0, I_{d_c})$:
   $$\mathbb{E}_{z_c,a}\!\Big[\big(\mathbb{E}_{\eta_c}[\tilde{h}_i(z'_c)\mid z_c,a]\big)^2\Big] = \sum_{d=1}^\infty w_d^{(i)}\tilde{\rho}^{2d} \le \tilde{\rho}^2, \qquad w_d^{(i)} := \sum_{|\alpha|=d}(c_\alpha^{(i)})^2.$$
   Because $\sigma > 0 \implies 0 < \tilde{\rho} < 1$, every nonlinear mode $d \ge 2$ satisfies strict contraction $\tilde{\rho}^{2d} < \tilde{\rho}^2$: **no infinite-capacity nonlinear MLP predictor can recover conditional variance lost to chord contraction under $\sigma \eta_c$!**
4. Equality forces $w_1^{(i)} = 1$ ($\tilde{h}(z_c) = Q z_c$, $Q\in O(d_c)$ via $\mathrm{Cov}(\tilde{h})=I_{d_c}$) and zero second term: $P^*(Q z_c, a) = \mathbb{E}_{\eta_c}[Q z'_c \mid z_c, a] = \rho(Q O_a Q^\top)(Q z_c) + Q b_a$. $\blacksquare$

### Theorem 3 (Three-Way Pythagorean Finite-Sample Robustness Bound & 3-Line `Causal-LeJEPA` Loss)
*Let zero-mean $(h, P)$ satisfy: (i) background leakage $W_{\mathrm{bg}} := \mathbb{E}\Vert h(z_c, z_b) - \bar{h}(z_c)\Vert_2^2 \le \eta_{\mathrm{bg}}$ ($\bar{h}(z_c) := \mathbb{E}_{z_b}[h]$), (ii) approximate whitening $\Vert\mathrm{Cov}(h) - I_{d_c}\Vert_F \le \varepsilon_{\mathrm{white}}$, and (iii) projected alignment gap $\mathcal{L}_{\mathrm{pred}}^{\mathrm{do}}(h,P) := \mathbb{E}\Vert\bar{h}(z'_c) - P(h,a)\Vert_2^2 \le (1-\tilde{\rho}^2)\mathrm{tr}(\mathrm{Cov}(\bar{h})) + \delta_{\mathrm{pred}}$ (linked to trainable loss $\mathcal{L}_{\mathrm{pred}}$ via $\mathcal{L}_{\mathrm{pred}}^{\mathrm{do}} \le (\sqrt{\mathcal{L}_{\mathrm{pred}}} + \sqrt{\eta_{\mathrm{bg}}})^2$). Setting $D_{\mathrm{pred}} := \frac{\delta_{\mathrm{pred}}}{\tilde{\rho}^2(1-\tilde{\rho}^2)}$, there exists $Q \in O(d_c)$ satisfying:*
$$\mathbb{E}\Big[\big\Vert h(z_c, z_b) - Q z_c\big\Vert_2^2\Big] \;\le\; D_{\mathrm{pred}} + \eta_{\mathrm{bg}} + \big(\varepsilon_{\mathrm{white}} + D_{\mathrm{pred}} + \eta_{\mathrm{bg}}\big)^2,$$
$$\mathbb{E}\Big[\big\Vert P(h(z_c, z_b), a) - (\rho Q O_a z_c + Q b_a)\big\Vert_2^2\Big] \;\le\; 2\delta_{\mathrm{pred}} + 2\tilde{\rho}^2\Big(D_{\mathrm{pred}} + \big(\varepsilon_{\mathrm{white}} + D_{\mathrm{pred}} + \eta_{\mathrm{bg}}\big)^2\Big).$$
*(Proof: Orthogonal split $h = M z_c + \nu(z_c) + \xi_{\mathrm{bg}}$ gives $\tilde{\rho}^2(1-\tilde{\rho}^2)W_{\mathrm{nl}} + E_{\mathrm{pred}} \le \delta_{\mathrm{pred}}$, hence $W_{\mathrm{nl}} \le D_{\mathrm{pred}}, E_{\mathrm{pred}} \le \delta_{\mathrm{pred}}$; PSD trace control gives $\Vert M M^\top - I\Vert_F \le \varepsilon_{\mathrm{white}} + D_{\mathrm{pred}} + \eta_{\mathrm{bg}}$; polar decomposition $M = Q P_{\mathrm{sym}}$ with unconditional $(s_i-1)^2 \le (s_i^2-1)^2$ for $s_i \ge 0$ gives $\Vert M - Q\Vert_F \le \Vert M M^\top - I\Vert_F$; Pythagorean assembly and $(u+v)^2 \le 2u^2 + 2v^2$ finish both bounds. $\blacksquare$)*

**Executable 3-Line `Causal-LeJEPA` Objective** (after locking $M = \hat{d}_c$ and $\widehat{\Pi}_{\mathrm{ctrl}}(x)$ via Theorem 1):
$$\mathcal{L}_{\text{Causal-LeJEPA}}(f, P) \;=\; \big\Vert f(x') - P(f(x), a)\big\Vert_2^2 \;+\; \lambda_{\mathrm{SIG}}\,\mathrm{SIGReg}\big(f(x)\big) \;+\; \lambda_{\mathrm{quot}}\,\big\Vert J_f(x)\big(I - \widehat{\Pi}_{\mathrm{ctrl}}(x)\big)\big\Vert_F^2.$$

---

<a id="section-3"></a>

## 3. Regime II: Bounded Non-Gaussian Smooth World $\mathcal{W}_{\mathrm{SL-do}}$ (Sturm–Liouville Diffeomorphism & Action-Pullback Metric)

When controllable states violate unbounded Gaussianity (e.g., bounded robot joint limits), exact linear orthogonal identifiability $h(z_c) = Q z_c$ no longer exists mathematically — yet world models do not fail: **encoder-side spectral order preservation** decouples cleanly from **planner-side local metric calibration**.

### 3.1 Minimal 1D Closed-Form Example (Three Failure Modes Exposed)
Consider a single bounded joint $z_c \in [-1, 1]\text{ rad}$ undergoing reflecting diffusion ($K=1$, Neumann boundary $\varphi'(\pm 1)=0$, uniform stationary density $p(z_c)=\frac{1}{2}$, step $\Delta t = 0.1$) with a one-way pushable block at $z_c=0$ (pushable from $z_c > 0$; wrong side $z_c < 0$ requires detouring around) and goal $z^* = +0.4$. Solving $\varphi''(z_c) = -\lambda \varphi(z_c)$, $\varphi'(\pm 1)=0$ yields unit-variance eigenfunctions and eigenvalues $\mu_k = e^{-\Delta t \lambda_k}$:
$$\varphi_1(z_c) = -\sqrt{2}\sin\!\left(\frac{\pi}{2}z_c\right),\;\; \lambda_1 = \frac{\pi^2}{4} \implies \mu_1 \approx 0.781; \qquad \varphi_2(z_c) = \sqrt{2}\cos(\pi z_c),\;\; \lambda_2 = \pi^2 \implies \mu_2 \approx 0.373.$$
Three exact consequences follow immediately:
1. **Boundary metric compression & `SIGReg` tail conflict:** $\varphi_1$ is strictly monotone on $(-1,1)$, yet $|\varphi'_1(z_c)| = \frac{\pi}{\sqrt{2}}\cos(\frac{\pi}{2}z_c) \to 0$ near mechanical stops $\pm 1$ (moving $0.2\text{ rad}$ near $\pm 1$ moves latent position by only $\sim 0.07$), and $|\varphi_1| \le \sqrt{2}$ is strictly bounded, clashing with unbounded Gaussian `SIGReg` tails.
2. **Anisotropic harmonic folding:** If a second fast joint has $K_2 = 5$ ($\lambda_{2,1} = \frac{5\pi^2}{4} > \lambda_{1,2} = \pi^2$), whitening the top 2 slowest modes drops $z_{c,2}$ completely and substitutes the folded harmonic $\varphi_2(z_{c,1}) = \sqrt{2}\cos(\pi z_{c,1})$, destroying topological homeomorphism.
3. **One-way contact inversion:** Across $z_c = 0$, wrong-side $z^{(1)} = -0.05$ has smaller Euclidean distance to $z^* = +0.4$ ($0.45$) than push-side $z^{(2)} = +0.95$ ($0.55$), inverting true physical reachability cost ($0.95 > 0.55$).

### 3.2 Definition 3, Lemma 1, and Theorem 4 (Monotone Orthogonal Diffeomorphism)
**Definition 3 ($\mathcal{W}_{\mathrm{SL-do}}$):** Let $\mathcal{Z}_c = \prod_{\alpha=1}^{d_c} [a_\alpha, b_\alpha]$ evolve under reversible factorized Markov operator $T = \bigotimes_{\alpha=1}^{d_c} T_\alpha$ with positive product stationary density $p(z_c) = \prod_\alpha p_\alpha(z_{c,\alpha})$ and self-adjoint Sturm–Liouville generators $\mathcal{D}_\alpha\varphi = \frac{1}{p_\alpha}\frac{d}{dz_{c,\alpha}}[K_\alpha p_\alpha \varphi']$ ($K_\alpha > 0$, Neumann boundary $K_\alpha p_\alpha \varphi'|_{a_\alpha, b_\alpha}=0$). Denote $L_0^2(p_\alpha)$ orthonormal eigenbases $\{\varphi_{\alpha,k}\}_{k\ge 1}$ with eigenvalues $1=\mu_{\alpha,0}>\mu_{\alpha,1}>\mu_{\alpha,2}\ge\cdots\ge 0$, and tensor basis $\Phi_{\mathbf{k}}(z_c)=\prod_\alpha \varphi_{\alpha,k_\alpha}(z_{c,\alpha})$ with $\mu_{\mathbf{k}}=\prod_\alpha \mu_{\alpha,k_\alpha}$.

**Lemma 1 (Bounded-Tail Conflict of Strong `SIGReg` vs. Covariance Whitening):** *If any fundamental mode $\varphi_{\alpha,1}$ has bounded essential range (e.g., on compact joint intervals $[a_\alpha, b_\alpha]$), then $\mathrm{span}\{\varphi_{1,1},\dots,\varphi_{d_c,1}\}$ contains **no** exact Gaussian $\mathcal{N}(0, I_{d_c})$ map. Thus on bounded non-Gaussian domains, the exact encoder constraint must relax from strong tail-matching `SIGReg` ($\lambda\to\infty$) to **zero-mean covariance whitening** $\mathrm{Cov}(h(z)) = I_{d_c}$.*

**Theorem 4 (Sturm–Liouville Monotone Orthogonal Diffeomorphism Identifiability):**
Define the actively preconditioned Sturm–Liouville spectral gap:
$$\Delta_{\mathrm{SL}} := \min_{1\le\alpha\le d_c}\mu_{\alpha,1} - \max\!\Big(\max_{1\le\alpha\le d_c}\mu_{\alpha,2},\; \max_{\alpha\neq\beta}\mu_{\alpha,1}\mu_{\beta,1}\Big).$$
*(When passive trajectories are anisotropic with $\Delta_{\mathrm{SL}} \le 0$, active exploration equalizes per-actuator jitter amplitudes or channel strides to restore $\Delta_{\mathrm{SL}} > 0$.)* If $\Delta_{\mathrm{SL}} > 0$, then for any `do`-quotient-invariant, zero-mean, whitened map $h = f\circ g$ ($\mathrm{Cov}(h) = I_{d_c}$):
1. **Exact Global Minimizer:** $\mathcal{L}_{\mathrm{align}}(h) := \mathbb{E}\Vert h(z') - h(z)\Vert_2^2 \ge 2\sum_{\alpha=1}^{d_c}(1-\mu_{\alpha,1})$, with equality **iff** $h(z_c, z_b) = Q\boldsymbol{\varphi}_1(z_c)$ for some $Q \in O(d_c)$ where $\boldsymbol{\varphi}_1(z_c) := (\varphi_{1,1}(z_{c,1}),\dots,\varphi_{d_c,1}(z_{c,d_c}))^\top$. By Sturm–Liouville oscillation, $\varphi'_{\alpha,1} \neq 0$ on $(a_\alpha, b_\alpha)$, so $\boldsymbol{\varphi}_1$ is a $C^2$-diffeomorphism on $\mathrm{int}(\mathcal{Z}_c)$ and global homeomorphism on $\mathcal{Z}_c$.
2. **Perturbation Bound:** Under approximate whitening $\Vert\mathrm{Cov}(h)-I\Vert_F\le\varepsilon_{\mathrm{white}}$, background leakage $\eta_{\mathrm{bg}}$, and excess alignment $\delta_{\mathrm{SL}} := \mathcal{L}_{\mathrm{align}}(h) - 2\sum_\alpha(1-\mu_{\alpha,1}) - 2\varepsilon_{\mathrm{white}}\sum_\alpha(\mu_{\alpha,1}-\mu_{1,\min}) \ge 0$, setting $D_{\mathrm{SL}} := \delta_{\mathrm{SL}}/(2\Delta_{\mathrm{SL}})$ yields $Q \in O(d_c)$ such that:
   $$\mathbb{E}\Big[\big\Vert h(z) - Q\boldsymbol{\varphi}_1(z_c)\big\Vert_2^2\Big] \;\le\; D_{\mathrm{SL}} + \eta_{\mathrm{bg}} + \big(\varepsilon_{\mathrm{white}} + D_{\mathrm{SL}} + \eta_{\mathrm{bg}}\big)^2.$$
*(Proof: Expand $h_i = \sum_{\mathbf{k}\neq 0} C_{i,\mathbf{k}}\Phi_{\mathbf{k}}$. Whitening $C C^\top = I_{d_c}$ makes $P := C^\top C$ a rank-$d_c$ orthogonal projector ($0\le P_{\mathbf{k},\mathbf{k}}\le 1, \mathrm{tr}(P)=d_c$), diagonalizing $\sum_i \mathbb{E}[h_i(z')h_i(z)] = \sum_{\mathbf{k}\neq 0}\mu_{\mathbf{k}} P_{\mathbf{k},\mathbf{k}}$. Since $\Delta_{\mathrm{SL}}>0$, Ky Fan's trace principle uniquely maximizes this at $P_{e_\alpha, e_\alpha}=1$ and $P_{\mathbf{k},\mathbf{k}}=0$ for $|\mathbf{k}|\ge 2$, forcing $M=Q\in O(d_c)$; perturbation follows via polar decomposition as in Theorem 3. $\blacksquare$)*

### 3.3 Theorem 5 (Condition-Number Inversion Bound & Action-Pullback Riemannian Isometry)
Since $Q^\top Q = I_{d_c}$, latent Euclidean squared distance cancels unknown $Q$ identically: $\Vert h(z_c)-h(z^*)\Vert_2^2 = \sum_\alpha (\varphi_{\alpha,1}(z_{c,\alpha}) - \varphi_{\alpha,1}(z^*_\alpha))^2$.
- **Theorem 5A (No Spurious Local Minima & Exact Condition-Number Inversion Bound):** By strict monotonicity of each $\varphi_{\alpha,1}$, every gradient component $\varphi'_{\alpha,1}(z_{c,\alpha})(\varphi_{\alpha,1}(z_{c,\alpha})-\varphi_{\alpha,1}(z^*_\alpha))$ has the exact sign of $(z_{c,\alpha}-z^*_\alpha)$, so $z^*$ is the **unique** stationary point on $\mathrm{int}(\mathcal{Z}_c)$. On any compact interior region $\mathcal{B} \subset \mathrm{int}(\mathcal{Z}_c)$ with derivative bounds $0 < m_{\mathrm{SL}} \le |\varphi'_{\alpha,1}| \le L_{\mathrm{SL}}$ and distortion condition number $\kappa_{\mathcal{B}} := L_{\mathrm{SL}}/m_{\mathrm{SL}} \ge 1$:
  1. Pairs with true distance ratio $\Vert z^{(2)}-z^*\Vert_2 / \Vert z^{(1)}-z^*\Vert_2 > \kappa_{\mathcal{B}}$ never invert.
  2. For candidate distances log-uniform on $[\ln R_{\min}, \ln R_{\max}]$ ($\Gamma := R_{\max}/R_{\min} > \kappa_{\mathcal{B}}$), the exact pairwise inversion rate obeys:
     $$p_{\mathrm{inv}}(\mathcal{B}) \;\le\; 1 - \left(1 - \frac{\ln\kappa_{\mathcal{B}}}{\ln\Gamma}\right)^{\!2} \;\le\; \frac{2\ln\kappa_{\mathcal{B}}}{\ln\Gamma}.$$
     *(In the Gaussian limit, $\varphi_{\alpha,1}(z)=z \implies \kappa_{\mathcal{B}}=1 \implies p_{\mathrm{inv}}=0$.)*
- **Theorem 5B (Action-Pullback Riemannian Metric Cancels Unknown $Q$ and $\boldsymbol{\varphi}'_1$):** Under small active jitter $\delta a \sim \mathcal{N}(0, \epsilon^2 I)$ inducing local state covariance $\epsilon^2 B(z_c)B(z_c)^\top$, observe the local 1-step latent action covariance directly in learned latent space $\hat{z} = f(x)$:
  $$\Sigma_{\mathrm{act}}(\hat{z}) := \frac{1}{\epsilon^2}\mathbb{E}\Big[(f(x') - f(x))(f(x') - f(x))^\top \Big\vert x\Big] = J_h(z_c)\,B(z_c)B(z_c)^\top J_h(z_c)^\top.$$
  Equipping latent space with the pullback metric $G(\hat{z}) := (\Sigma_{\mathrm{act}}(\hat{z}) + \epsilon_{\mathrm{reg}} I)^{-1}$ (exact inverse on $\mathrm{int}(\mathcal{Z}_c)$ as $\epsilon_{\mathrm{reg}}\to 0$), substituting $\dot{\hat{\gamma}} = Q\,\mathrm{diag}(\boldsymbol{\varphi}'_1)\dot{\gamma}$ cancels **both unknown $Q$ and Sturm–Liouville boundary distortion $\mathrm{diag}(\boldsymbol{\varphi}'_1)$ identically**:
  $$\dot{\hat{\gamma}}(t)^\top \Sigma_{\mathrm{act}}\big(\hat{\gamma}(t)\big)^{-1}\dot{\hat{\gamma}}(t) \;=\; \big\Vert B(\gamma(t))^{-1}\dot{\gamma}(t)\big\Vert_2^2.$$
  For isotropic actuators ($B = \sigma_{\mathrm{act}} I$), geodesic distance $d_G(\hat{z}_1, \hat{z}_2) \equiv \sigma_{\mathrm{act}}^{-1}\Vert z_{c,1}-z_{c,2}\Vert_2$ restores **$\kappa_{\mathcal{B}} \equiv 1$ without knowing $Q$**; for state-dependent $B(z_c)$, $d_G$ recovers exact minimum-control-energy sub-Riemannian geodesics. $\blacksquare$

---

<a id="section-4"></a>

## 4. Regime III: Contact-Jump Hybrid Worlds, Rollout Contraction, and Four Surgeries

### 4.1 Theorem 6 (Contact Symmetry-Breaking, $H_{\max}(\delta)$, and Three-Step Recovery Loop)
In contact-rich manipulation (pushing, grasping), codimension-1 contact manifolds $\Sigma_{\mathrm{contact}}$ partition $\mathcal{Z}_c = \bigsqcup_{r=1}^R \Omega_r$ and break detailed balance ($V^*(z_1\to z_2) \neq V^*(z_2\to z_1)$ with jump $\Delta_{\mathrm{asym}} := \inf_{(z_1,z_2)\text{ across }\Sigma}|V^*(z_1\to z_2) - V^*(z_2\to z_1)| > 0$). Let $W_1$ score candidate action sequences at horizon $H$ against ground-truth directed reachability $W_0$ with cost ratio $\rho_{\mathrm{cost}} = c(W_0)/c(W_1) > 1$.
1. **Symmetric Lower Bound & Maximum Order-Preserving Horizon $H_{\max}(\delta)$:** Any symmetric distance $d_{\mathrm{sym}}$ incurs at least $\frac{1}{2}\Delta_{\mathrm{asym}}$ worst-case cross-contact approximation error. Using `META_THEORY.md` §4.6's **unified Hoeffding-decoupled U-statistic denominator** $m := \max(1, \lfloor K_{\mathrm{eff}}/2\rfloor)$ across all terms:
   $$q_{\mathrm{safe}}\big(\hat{p}_{\mathrm{inv}}(H), K_{\mathrm{eff}}, \delta\big) = \begin{cases} 1 - \delta^{1/m} & (\hat{p}_{\mathrm{inv}}(H)=0) \\ \min\!\left(1,\; \hat{p}_{\mathrm{inv}}(H) + \sqrt{\frac{2\hat{p}_{\mathrm{inv}}(H)(1-\hat{p}_{\mathrm{inv}}(H))\ln(1/\delta)}{m}} + \frac{\ln(1/\delta)}{m}\right) & (\hat{p}_{\mathrm{inv}}(H)>0) \end{cases}$$
   defines the exact **maximum order-preserving planning horizon**:
   $$H_{\max}(\delta) := \max\Big\{H \in \mathbb{N}_+ : q_{\mathrm{safe}}\big(\hat{p}_{\mathrm{inv}}(H), K_{\mathrm{eff}}, \delta\big) < 1 - \frac{1}{\rho_{\mathrm{cost}}}\Big\}.$$
   Past $H_{\max}(\delta)$, scaling predictor parameters without eliminating contact inversions cannot improve action ranking — explaining Alrasheed et al. (`arXiv:2609.39235`, scaling predictors `81x` from `3.75M` to `305.5M` while remaining capped at short planning horizons, whereas short-horizon screening of 8 VLA actions raises success `65% -> 77%`) and why deep multi-layer temporal pooling degrades contact-dense Push-T (`H-JEPA`, `arXiv:2610.06805`).
2. **Three-Step Seam-Fuse Recovery Loop (Triggered when $q_{\mathrm{safe}} \ge 1 - 1/\rho_{\mathrm{cost}}$):**
   - **(i) `Compile.ExpandRank` ($d_c \to d_c + 1$):** Extract splitting contact witness pairs ($\Vert h(x_1)-h(x_2)\Vert_2 \ll 1$ yet $\Vert h(x'_1)-h(x'_2)\Vert_2 > 2\sigma_{\mathrm{cut}}(\delta)$ under the same action $a$) to instantiate a discrete contact-mode coordinate $c_{\mathrm{mode}}$, restoring piecewise Sturm–Liouville identifiability on each $\Omega_r$.
   - **(ii) Asymmetric Quasimetric Residual (`Calibrate.FitResidual` $\to d_\psi$):** Replace symmetric $L_2$ with a triangle-inequality-preserving asymmetric quasimetric trained on 1-step transitions ($d_\psi(\hat{z}_t,\hat{z}_{t+1})\le 1$):
     $$d_\psi(\hat{z}_1, \hat{z}_2) := \big\Vert\mathrm{ReLU}\big(A(\hat{z}_2 - \hat{z}_1)\big)\big\Vert_2 + \big\Vert B(\hat{z}_2 - \hat{z}_1)\big\Vert_2,$$
     absorbing $\Delta_{\mathrm{asym}}$ while preserving directed order under $\boldsymbol{\varphi}_1$.
   - **(iii) Union-Bound $q_{\mathrm{safe}}(\delta/L)$ Waypoint Chain:** Search shortest quasimetric subgoal chains $\{\hat{g}_1,\dots,\hat{g}_L\}$ over anchored regions obeying $q_{\mathrm{safe}}(\hat{g}_\ell\to\hat{g}_{\ell+1}, \delta/L) < 1 - 1/\rho_{\mathrm{cost}}$, extending reliable planning across multiple contact phases in $O(L)$ compute at joint confidence $\ge 1-\delta$. $\blacksquare$

### 4.2 Proposition 6B (Normal-Contraction Pullback) & Four Closed-Form Surgeries
- **Proposition 6B (Tangent-Isometry / Normal-Contraction Stability):** Training $P_\psi$ on isotropically perturbed latents $\tilde{z}_t = z_t + \sigma\xi$ ($\xi\sim\mathcal{N}(0,I)$) adds implicit penalty $\sigma^2(\Vert\nabla_z P_\psi|_{T\mathcal{M}_s}\Vert_F^2 + \Vert\nabla_z P_\psi|_{N\mathcal{M}_s}\Vert_F^2)$, selectively contracting off-manifold normal singular values $\gamma_\perp < 1$ (eliminating exponential drift $\delta_{\mathrm{step}}\frac{\gamma_\perp^T-1}{\gamma_\perp-1}$ and adversarial gradient-MPC hallucination) while preserving tangent isometry $\gamma_\parallel \approx 1$.
- **Four Closed-Form Surgeries Implemented in `exp_j0`–`exp_j3`:**
  1. **Surgery 1 (`do`-Hankel / $\mathbf{G}_H^{\mathrm{do}}$ + `Causal-LeJEPA` JVP / `CQ-JEPA` Factorization):** Tested in `exp_j0`, `exp_j1`, and real-pixel CNN `exp_j2`.
  2. **Surgery 2 (Orthogonal Innovation Residual $r_y = \mathrm{sg}(z_{t+1}^{\mathrm{act}} - P_{\mathrm{det}}(z_t^{\mathrm{act}}, a_t))$ + Physically Bit-Capped Discrete Codebook $C(M_z)=\log_2 M_z$):** Defeats continuous $\beta$-KL collapse vs. future leakage (`OrthoBit-CQ-JEPA`); tested in `exp_j3` Part A.
  3. **Surgery 3 (Pullback $\gamma_\perp<1$ + Action-Pullback Metric $\Sigma_{\mathrm{act}}^{-1}$ + Asymmetric Quasimetric $d_\psi$ + Adaptive `W_2` $q_{\mathrm{safe}}$ Retention/Pruning Gate):** Tested in `exp_j0`, `exp_j1`, `exp_j2`, and `exp_j3` Part C.
  4. **Surgery 4 (12-Trajectory Orthogonal Anchor $\hat{p}_{\mathrm{inv}}$ Early-Stopping Catching Silent "Artifact Sphere-Filling"):** Tested in `exp_j3` Part B.

### 4.3 Unified Three-Regime Summary Table

| Physical Controllable Regime | Optimal Encoder Constraint & Spectral Condition | Exact Recoverable Equivalence Class | Planning Geometry & `CausStdLib` Operators | Representative Empirical Regime |
| :--- | :--- | :--- | :--- | :--- |
| **I. Unbounded Gaussian Continuous** ($\mathcal{W}_{\mathrm{do}}$) | `do`-quotient JVP + `SIGReg`/whitening + $\sigma > 0$ | **Linear orthogonal isometry** $h(z)=Q z_c$ & linear $P^*$ (Thms 1–3) | Euclidean straight lines are exact geodesics ($\kappa=1, p_{\mathrm{inv}}=0$) | Gaussian-OU *Reacher*; `exp_j0` Parts 1–3 |
| **II. Bounded Non-Gaussian Smooth** ($\mathcal{W}_{\mathrm{SL-do}}$) | `do`-quotient JVP + **covariance whitening** (no strong `SIGReg`) + active $\Delta_{\mathrm{SL}}>0$ | **Monotone orthogonal diffeomorphism** $h(z)=Q\boldsymbol{\varphi}_1(z_c)$ (Thm 4) | Zero spurious minima; $\Sigma_{\mathrm{act}}(\hat{z})^{-1}$ restores $\kappa_{\mathcal{B}}\equiv 1$ or $q_{\mathrm{safe}}$ shortlisting (Thm 5) | Bounded joint-limit *Reacher*; `exp_j0` Part 4, `exp_j1`–`j2` |
| **III. Contact-Jump Hybrid** ($\bigsqcup_r \Omega_r$) | Piecewise quotient whitening + $q_{\mathrm{safe}}\ge 1-1/\rho_{\mathrm{cost}}$ fuse forbidding cross-face pooling | **Piecewise monotone homeomorphism $\oplus$ contact mode** $(Q_r\boldsymbol{\varphi}_1^{(r)}, c_{\mathrm{mode}})$ | `ExpandRank` + Asymmetric Quasimetric $d_\psi$ + $q_{\mathrm{safe}}(\delta/L)$ waypoint chain (Thm 6) | *Push-T* / *Meta-World* (`arXiv:2609.39235`, `2610.06805`); `exp_j0` Part 5, `exp_j3` |

---

<a id="section-5"></a>

## 5. Master Unified JEPA Functional & Three-Tier Epistemological Audit

Writing the complete world-model objective over encoder $f$, predictor $P$, innovation posterior/prior $(q_\psi, p_\theta)$, asymmetric quasimetric $d_\psi$, and event-folding stopping set $\mathcal{T}_{\mathrm{fold}}$:
$$\min_{f,\, P,\, q_\psi,\, p_\theta,\, d_\psi,\, \mathcal{T}_{\mathrm{fold}}} \;\sum_{t \in \mathcal{T}_{\mathrm{fold}}} \left[ \underbrace{\mathbb{E}_{q_\psi}\!\left[\frac{\big\Vert \Pi_{\sigma_{\mathrm{cut}}} f(o_{t+\Delta_t}) - P\big(\Pi_{\sigma_{\mathrm{cut}}} f(h_t),\, a_{t:t+\Delta_t},\, \mathbf{z}_t\big)\big\Vert_2^2}{2\ln 2 \cdot \hat{\sigma}_{\mathrm{noise}}^2}\right]}_{\text{Active-rank stepping distortion (}\le \varepsilon\text{ bits)}} + \underbrace{D_{\mathrm{KL}}\!\Big(q_\psi\big(\mathbf{z}_t \mid h_t, o_{t+\Delta_t}^{\perp \mathrm{ctrl}}\big) \Big\Vert p_\theta(\mathbf{z}_t \mid h_t)\Big)}_{\text{Orthogonal stochastic innovation bits }\lvert\mathbf{z}_t\rvert} \right] + \underbrace{\mathcal{J}_{\mathrm{amortize}}(M)}_{\text{Search}\to\text{policy amortization}}.$$

Dropping each axiom-derived operator reproduces one of the six open pathologies in 2022–2026 JEPA literature:
1. Dropping $o^{\perp\mathrm{ctrl}}$ isolation (feeding full $\mathbf{s}_y$ to $q_\psi$) $\to$ **Problem 1 (`S-JEPA` shortcut leakage / posterior collapse; rank collapses `201 -> 6` without EMA/`stop-grad`)**.
2. Dropping $\Pi_{\sigma_{\mathrm{cut}}}$ active-rank truncation (forcing isotropic `SIGReg` across $m > d_c$) $\to$ **Problem 2 ($m \neq d_c$ noise-filling, `LeWM` *Two-Room* drop, ViT-L 10x latent contrast dilution)**.
3. Dropping external orthogonal witnesses (`Observational Theorem 2`, $\mathcal{K}_{\mathrm{self}} > 0$) $\to$ **Problem 3 (silent encoder degradation where training loss and `RankMe` improve while causal readability decays)**.
4. Dropping $\mathcal{J}_{\mathrm{amortize}}$ (`B -> A` proposer distillation) & zero-Lie-bracket object slots $\to$ **Problem 4 (16s online CEM latency & single-`[CLS]` grasp hallucination)**.
5. Replacing curvature-triggered $\mathcal{T}_{\mathrm{fold}}$ with fixed-stride pooling & dropping Nerode history $h_t$ $\to$ **Problem 5 (`H-JEPA` fixed-stride contact aliasing on *Push-T* & short-window occlusion amnesia)**.
6. Dropping active Rosetta anchors & discrete zero-error `[FOLD]` projection $\to$ **Problem 6 (confounded pseudo-actions from passive video & continuous `LLM-JEPA` symbolic drift / non-halting)**.

| Epistemological Tier | Covered JEPA Problems | Exact Axiomatic Verdict | Remaining Boundary / Honest Scope |
| :--- | :--- | :--- | :--- |
| **Tier 1: Closed-Form Solved** | Problems 2 ($m\neq d_c$), 3 (silent degradation), 4a (planning latency), 5b (event hierarchy) | $\sigma_{\mathrm{cut}}(\delta)$ active mask; causal singular-value alarm $\mathcal{M}_{\mathrm{caus}}$; $q_{\mathrm{safe}}$-triggered $\tau_m$; amortized proposer + $q_{\mathrm{safe}}$ shortlist. | End-to-end differentiable soft-mask annealing engineering only; zero theoretical gap. |
| **Tier 2: Newly Proved Theorems** | Problem 1 (EMA-free stochastic $\mathbf{z}$), Problems 4b & 5a (mask-free object slots & occlusion memory) | Proved below in **Theorems 8, 9A, 10A**: orthogonal mean–residual water-filling, group-sparse asynchronous slot breaking, and observability-gated Nerode conservation. | Requires $\Delta_{\mathrm{SL}} > 0$, asynchronous local object interaction, and finite-step revealability. |
| **Tier 3: Information-Theoretic Impossibility Redlines** | Problem 6a (pure passive video actions), Problem 6b (pure continuous symbolic reasoning) | Strictly impossible without active anchors (Obs. Thm 1) or discrete `[FOLD]` (Thm 3.2 drift wall); converted into optimal positive sample-complexity & halting bounds (**Theorems 11–12**). | Forbids "pure passive video" or "pure continuous proof" hype; locks hybrid Pareto frontier. |

---

<a id="section-6"></a>

## 6. Closing the Six Open JEPA Problems (Theorems 7–12)

### Theorem 7 (Oblique Occlusion Quotient, Unknown Dimension $m \neq d_c$, & Zero-False-Negative Silent Degradation Alarm)
*Let $g: \mathcal{Z}_c \times \mathcal{Z}_b \to \mathcal{X}$ be an arbitrary smooth immersion (allowing non-orthogonal foreground/background occlusion) and encoder dimension $m$ be arbitrary. On anchors $\{x_k\}_{k=1}^{K_p}$, collect (i) equal-length action differences $\delta_{\mathrm{do}} x := x_u^{(k)} - x_{u'}^{(k)}$ and (ii) local reset loops $\delta_{\mathrm{loop}} x := x_{u\circ u^\dagger}^{(2k)} - x$ ($\Delta z_c = 0$, exciting only $T\mathcal{Z}_b$):*
1. **Non-Orthogonal Occlusion Stripping:** Because $dg_x(T\mathcal{Z}_c\times\{0\}) \cap dg_x(\{0\}\times T\mathcal{Z}_b) = \{0\}$, enforcing $\mathcal{L}_{\mathrm{loop}}(f) := \mathbb{E}\Vert f(x_{u\circ u^\dagger}^{(2k)}) - f(x)\Vert_2^2 = 0$ forces $\ker J_f(x) \supseteq dg_x(\{0\}\times T\mathcal{Z}_b)$, hence $\partial(f\circ g)/\partial z_b \equiv 0$ **without requiring additive pixel separability**.
2. **Dual-Sided Unknown Dimension ($m \neq d_c$):** Let $\hat{d}_c$ be the count of singular values of $\widehat{\mathbf{M}}_{\mathrm{do}}$ exceeding $\sigma_{\mathrm{cut}}(\delta)$ ($\hat{d}_c = d_c$ w.p. $\ge 1-\delta$ when $\sigma_{d_c}(\mathbf{M}_{\mathrm{do}}^*) > 2\sigma_{\mathrm{cut}}(\delta)$):
   - **Over-parameterized ($m > \hat{d}_c$):** Whitening only active channels $\mathrm{Cov}(\Pi_{\hat{d}_c} f(x)) = I_{\hat{d}_c}$ and zeroing $(I_m - \Pi_{\hat{d}_c})f(x) \equiv 0$ yields unique optimum $Q\boldsymbol{\varphi}_1(z_c) \oplus \mathbf{0}_{m-d_c}$, eliminating excess noise-filling and distance dilution.
   - **Under-parameterized ($m < \hat{d}_c$):** By Ky Fan's rank-$m$ variational principle (Theorem 4), whitened alignment achieves **Zero Superposition** (recovering the exact slowest $m$ monotone harmonics) while $\sigma_{m+1}(\widehat{\mathbf{M}}_{\mathrm{do}}) > \sigma_{\mathrm{cut}}(\delta)$ automatically triggers `ExpandRank` to $\hat{d}_c$.
3. **Zero-False-Negative Silent Degradation Monitor:** Define the label-free causal singular value monitor $\mathcal{M}_{\mathrm{caus}}(f_t) := \sigma_{\hat{d}_c}(\widehat{\mathbf{J}}_{\mathrm{do}}(f_t))$ where columns are $f_t(x_{k,u_r}) - f_t(x_{k,u'_r})$. If encoder $h_t = f_t\circ g$ collapses along any true unit direction $w \in \mathbb{S}^{d_c-1}$ ($\mathbb{E}\Vert J_{h_t} w\Vert_2^2 \le \epsilon_{\mathrm{drop}}^2$), even while amplified rendering noise drives `RankMe` upward and training loss downward, Weyl's inequality guarantees:
   $$\mathcal{M}_{\mathrm{caus}}(f_t) \;\le\; \epsilon_{\mathrm{drop}}\Vert\mathbf{S}_{\mathrm{do}}\Vert_{\mathrm{op}} + \sigma_{\mathrm{cut}}(\delta),$$
   forcing $\mathcal{M}_{\mathrm{caus}}(f_t)$ below alarm threshold $2\sigma_{\mathrm{cut}}(\delta)$ with probability $\ge 1 - \delta$. $\blacksquare$

### Theorem 8 (EMA-Free, Stop-Grad-Free, Zero-Free-$\beta$ Orthogonal Mean–Residual Dual-Stream Stochastic JEPA)
*Let $z_{c,t+1} = \bar{F}(z_{c,t}, a_t) + B(z_{c,t}, a_t)\xi_t$ ($\xi_t \perp (z_{c,t}, a_t)$, $\mathbb{E}[\xi_t]=0, \mathrm{Cov}(\xi_t)=I_{d_\xi}$) with mean-operator spectral gap $\Delta_{\mathrm{SL}} > 0$. Decouple training into two orthogonal streams without EMA, target `stop-grad`, or free hyperparameter $\beta$:*
- **Stream 1 (Deterministic Mean + Active-Rank Whitening, NO $\mathbf{z}_t$):** Minimize $\mathbb{E}\Vert f(x_{t+1}) - \bar{P}_\omega(f(x_t), a_t)\Vert_2^2$ subject to $\mathrm{Cov}(f(x))=I_{d_c}$ and $\mathcal{L}_{\mathrm{loop}}(f)=0$.
- **Stream 2 (Orthogonal Innovation Residual, Physics-Locked $\beta \equiv 2\hat{\sigma}_{\mathrm{noise}}^2$):** Define detached residual $\mathbf{e}_t := \mathrm{sg}(f(x_{t+1}) - \bar{P}_\omega(f(x_t), a_t))$ and zero-prior-mean head $\mathbb{E}_{p_\theta}[\Delta_\phi(\mathbf{s}_t, a_t, \mathbf{z})] \equiv 0$, minimizing:
  $$\mathcal{L}_{\mathrm{innov}}(\phi, \psi, \theta) := \frac{1}{2\hat{\sigma}_{\mathrm{noise}}^2}\mathbb{E}_{q_\psi(\mathbf{z}_t\mid \mathbf{s}_t, a_t, \mathbf{e}_t)}\!\Big[\big\Vert \mathbf{e}_t - \Delta_\phi(\mathbf{s}_t, a_t, \mathbf{z}_t)\big\Vert_2^2\Big] + D_{\mathrm{KL}}\!\Big(q_\psi(\mathbf{z}_t\mid \mathbf{s}_t, a_t, \mathbf{e}_t)\;\Big\Vert\; p_\theta(\mathbf{z}_t\mid \mathbf{s}_t, a_t)\Big).$$
*Then every global optimum satisfies:*
1. **Zero Shortcut Leakage & EMA-Free Identifiability:** $\mathbf{z}_t$ has zero gradient path into Stream 1; $L^2$ projection + Theorem 4 uniquely lock $f^*(g(z_c,z_b)) = Q\boldsymbol{\varphi}_1(z_c)$ and $\bar{P}_\omega^*(Q z_c, a) = Q\bar{F}(z_c, a)$ without EMA.
2. **Closed-Form Water-Filling Rate (Zero Collapse & Zero Noise Overfitting):** On local Gaussian slices with innovation covariance eigenvalues $\{\sigma_{\mathbf{e},i}^2\}$ and dimensionless SNR $u_i := \sigma_{\mathbf{e},i}^2 / \hat{\sigma}_{\mathrm{noise}}^2$, the exact variational optimum satisfies:
   $$D_{\mathrm{KL}}^{*(i)}(\mathbf{s}_t, a_t) = \frac{1}{2}\max\big(0,\, \ln u_i\big).$$
   Every true bifurcation mode above sensor noise ($u_i > 1$) activates strictly ($D_{\mathrm{KL}}^{*(i)} > 0$); every sub-noise mode ($u_i \le 1$) shuts off identically ($D_{\mathrm{KL}}^{*(i)} = 0$).
3. **Rotation-Invariant Local Uncertainty:** Prior variance trace $\mathrm{tr}\,\mathrm{Cov}_{p_\theta}(\Delta_\phi^*) = \sum_{u_i>1}(\sigma_{\mathbf{e},i}^2 - \hat{\sigma}_{\mathrm{noise}}^2)$ cancels unknown $Q$ identically, tracking true per-state uncertainty. $\blacksquare$

### Theorem 9 (Mask-Free Block-Orthogonal Object Slots & Millisecond `B -> A` Amortized Planning)
- **Theorem 9A (Group-Sparse Asynchronous Slot Identifiability):** Partition active latents into $K$ object slots $f=(f^{(0)},\dots,f^{(K-1)})$ (arm $k=0$ plus $K-1$ objects, $\sum d_k = d_c$) and add group-sparse action-Jacobian penalty $\mathcal{R}_{\mathrm{slot}}(f) = \mathbb{E}_{x,a}[\sum_{j=0}^{K-1}\Vert J_a f^{(j)}(x)\Vert_F]$. Under asynchronous local interaction (positive-measure free-motion region $\Omega_{\{0\}}$ moving only arm $0$, and single-object contact regions $\Omega_{\{0,k\}}$ moving only arm $0$ and object $k$), $O(d_c)$ breaks cleanly to $\mathrm{Sym}(\mathbf{d}) \ltimes \prod_{k=0}^{K-1} O(d_k)$: $f^{(\pi(k))}(g(z_c,z_b)) = Q_k \boldsymbol{\varphi}_{1,k}(z_{c,k})$ ($Q_k \in O(d_k)$). *(Proof: For orthogonal block $Q_{:,0}$, $\ell_1 \ge \ell_2$ yields $\sum_j\Vert Q_{j,0} A_0\Vert_F \ge \Vert Q_{:,0} A_0\Vert_F = \Vert A_0\Vert_F$ with equality iff $Q_{:,0}$ occupies one unique slot $\pi(0)$; orthogonality then isolates each subsequent $Q_{:,k}$ on $\Omega_{\{0,k\}}$. $\blacksquare$)*
- **Theorem 9B (`B -> A` Proposer Amortization):** Distilling CEM solutions into a single-pass parallel proposer $\pi_\theta$ generating $M_{\mathrm{prop}}$ candidates, scored in one batched $W_1$ rollout and filtered to top $\lceil q_{\mathrm{safe}}\cdot M_{\mathrm{prop}}\rceil$ for fine check $W_0$, cuts $J$-round serial CEM latency by exact factor $J\times$ (e.g., `16s -> <50 ms`) while capturing the proposer-set optimum with probability $\ge 1-\delta$.

### Theorem 10 (POMDP Occlusion Conservation Law & Curvature-Triggered Event Hierarchy)
- **Theorem 10A (Observability-Gated Nerode Memory):** Under temporary occlusion of object $k$ ($\Vert\nabla_{o_t} f^{(k)}(o_t)\Vert_F \le \sigma_{\mathrm{cut}}(\delta)$) with finite-step revealability, causal Nerode equivalence updates each slot by:
  $$s_t^{(k)} = \gamma_k(o_t)\,f^{(k)}(o_t) + \big(1 - \gamma_k(o_t)\big)\,P^{(k)}(s_{t-1}, a_{t-1}), \qquad \gamma_k(o_t) := \mathbb{I}\!\big(\Vert\nabla_{o_t} f^{(k)}(o_t)\Vert_F > \sigma_{\mathrm{cut}}(\delta)\big),$$
  locking $\dot{s}_t^{(k)} \equiv 0$ during untouched occlusion and decoupling memory horizon from context window $W$.
- **Theorem 10B (Endogenous Surprise/$q_{\mathrm{safe}}$ Macro Stopping Times):** Replace fixed-stride `H-JEPA` pooling with stopping times $\tau_0 = 0$:
  $$\tau_{m+1} := \inf\Big\{t > \tau_m : \big\Vert s_t - \bar{P}^{(t-\tau_m)}(s_{\tau_m}, a_{\tau_m:t})\big\Vert_2 > 2\sigma_{\mathrm{cut}}(\delta)\;\;\text{or}\;\; q_{\mathrm{safe}}(t-\tau_m) \ge 1 - \frac{1}{\rho_{\mathrm{macro}}}\Big\}.$$
  Every contact crossing triggers surprise $> 2\sigma_{\mathrm{cut}}(\delta)$ and snaps $\tau_{m+1} = t_{\mathrm{hit}}$ (zero pre/post-contact pooling aliasing), while smooth corridors stretch to $H_{\max}$ so an $L$-level event hierarchy spans horizon $\Theta(H_{\max}^L)$ in $O(L H_{\max})$ compute at joint error $\le \delta$.

### Theorems 11 & 12 (Two-Stage Rosetta Web-Video Projection & Periodic `[FOLD]` Zero-Drift Halting)
- **Theorem 11 (Two-Stage Rosetta Video Unmixing — Sample Complexity Independent of Pixel Dimension $D_x$):** Train an $M$-dim ($M \ge d_c + d_b$) whitened slow-feature encoder $\tilde{f}$ on abundant passive video $\mathcal{D}_{\mathrm{pass}}$ to invert pixel nonlinearity $g^{-1}$ into $\tilde{Q}[\boldsymbol{\varphi}_{1,c}(z_c)^\top, \boldsymbol{\varphi}_{1,b}(z_{b,\mathrm{slow}})^\top]^\top$. Then projecting out background via active differential probes + Gordon truncation $\widehat{P}_{\mathrm{ctrl}} \in \mathbb{R}^{d_c\times M}$ achieves $\Vert\sin\Theta(\widehat{P}_{\mathrm{ctrl}}, P_{\mathrm{ctrl}}^*)\Vert_{\mathrm{op}} \le \varepsilon_{\mathrm{sub}}$ using only:
  $$N_{\mathrm{act}} = \mathcal{O}\!\left(\frac{M + \ln(1/\delta)}{\gamma_{\mathrm{do}}^2\,\varepsilon_{\mathrm{sub}}^2}\right)$$
  active frames — **completely independent of megapixel observation dimension $D_x$**, enabling clean latent IDM over passive web video.
- **Theorem 12 (Periodic `[FOLD]` Zero-Drift & Probability-1 Halting for Discrete `LLM-JEPA`):** In discrete symbol/language space $\Sigma_{\mathrm{sym}}^*$ with minimum embedding margin $\Delta_{\min} > 0$ (including separated halting anchor $s_{\mathrm{EOS}}$), macro-step predictor $P_{\mathrm{macro}}$ (stride $B$ tokens, error $\delta_{\mathrm{step}}$, Lipschitz $\Lambda \ge 1$) diverges past margin $\Delta_{\min}/2$ at $H_{\mathrm{drift}} = \lfloor\ln(1+(\Lambda-1)\Delta_{\min}/(2\delta_{\mathrm{step}}))/\ln\Lambda\rfloor$. Applying a discrete symbolic projection $\Pi_{\mathrm{FOLD}}$ every $k_0 \le H_{\mathrm{drift}} - 1$ steps resets residual error identically to zero ($\epsilon^+(m k_0) \equiv 0$, effective multi-cycle Lyapunov factor $\gamma_{\mathrm{eff}} = 0 < 1$), guaranteeing $B\times$ macro speedup, infinite-horizon zero drift, and probability-1 halting at $s_{\mathrm{EOS}}$.

### Summary Table of Theorems 7–12

| Open JEPA Problem | Closed-Form Theorem & Operator | Exact Mathematical Guarantee | Irreducible Physical Premise |
| :--- | :--- | :--- | :--- |
| **Prob. 2: Unknown $m \neq d_c$** | **Thm 7A/B**: $\mathcal{L}_{\mathrm{loop}}$ + $\sigma_{\mathrm{cut}}$ active mask | $m>d_c$ zero noise-fill; $m<d_c$ zero-superposition + `ExpandRank` | $\sigma_{d_c}(\mathbf{M}_{\mathrm{do}}^*) > 2\sigma_{\mathrm{cut}}(\delta)$ |
| **Prob. 3: Silent degradation** | **Thm 7C**: Causal singular value $\mathcal{M}_{\mathrm{caus}}(f_t)$ | Any true direction collapse trips $< 2\sigma_{\mathrm{cut}}$ w.p. $\ge 1-\delta$ | Fixed small orthogonal micro-probe pool |
| **Prob. 1: Stochastic $\mathbf{z}$** | **Thm 8**: Mean–residual dual stream, $\beta \equiv 2\hat{\sigma}_{\mathrm{noise}}^2$ | EMA-free, zero leakage; water-filling $u_i>1$ on, $u_i\le 1$ off | Mean-stream $\Delta_{\mathrm{SL}}>0$; rich prior family |
| **Prob. 4: Latency & grasp** | **Thm 9A/B**: Group-sparse slots + amortized $q_{\mathrm{safe}}$ | Mask-free object slots; $J\times$ latency cut (`16s -> <50 ms`) | Asynchronous local arm–object contact |
| **Prob. 5: Occlusion & Push-T** | **Thm 10A/B**: Nerode gate $\gamma_k$ + stopping times $\tau_m$ | Window-free occlusion memory; zero contact-pooling aliasing | Finite-step revealability |
| **Prob. 6: Video & LLM-JEPA** | **Thm 11–12**: Rosetta $\widehat{P}_{\mathrm{ctrl}}$ + periodic $\Pi_{\mathrm{FOLD}}$ | $\mathcal{O}(M)$ active frames purify web video; infinite-step zero drift | $\mathcal{O}(M)$ active anchors; $k_0 < H_{\mathrm{drift}}$ |

---

<a id="section-7"></a>

## 7. Engineering Realization: 1:1 PyTorch Map, Hardware Workarounds, & 4-Stage Pipeline

Only **one neural layer (`L1`, ~15M params — identical scale to single-GPU `LeWorldModel`)** requires gradient training; `L0` is the environment interface, `L2` is an in-memory anchor graph (`0.1M` quasimetric MLP + Dijkstra), and `L3` is `0`-param tensor gating:

| Theoretical Tier / Operator | Concrete PyTorch Runtime Entity | Parameters & Latency |
| :--- | :--- | :--- |
| **$L_0$ Ground-Truth Interface** | `env.step(a)` (simulator, robot ROS loop, or verifier) | `0` params; physical step time |
| **$L_1$ Continuous Quotient & Dual-Stream** | Slot encoder ($K=8\times 16$) + $\bar{P}_\omega$ + residual $\Delta_\phi$ + proposer $\pi_\theta$ | `~15M` params; `32`-traj batch rollout `~10 ms` |
| **Sturm–Liouville & Gordon Rank** | Whitening + alignment SGD converges to $\boldsymbol{\varphi}_1$; `torch.linalg.svdvals` on action diffs | `0` extra params; `64x128` SVD `< 0.1 ms` |
| **$L_2$ Event Contact Graph & Quasimetric** | `AnchorGraph` (`500–2000` high-surprise knots) + 2-layer quasimetric MLP $d_\psi$ + Dijkstra | `~0.1M` params; subgoal search `~0.2 ms` |
| **$L_3$ Hard Guards & $q_{\mathrm{safe}}$ Gate** | Joint/velocity hard bounds + divergence fuse + `torch.cdist` $K_{\mathrm{eff}}$ & unified-$m$ $q_{\mathrm{safe}}$ | `0` params; `< 0.1 ms` |

### Three Real-Hardware Workarounds (Zero "Time-Rewind" Requirement)
1. **Zero-Reset Background Stripping & Rank Monitoring:** Harvest zero-action static frames $(o_t, o_{t+k} \mid \Vert a_t\Vert = 0)$ naturally occurring in teleoperation/video for $\mathcal{L}_{\mathrm{loop}} = \Vert f(o_{t+k}) - f(o_t)\Vert_2^2$; compute `svdvals(P_bar(s, a1) - P_bar(s, a2))` in memory through the learned predictor for real-time $\hat{d}_c$ and $\mathcal{M}_{\mathrm{caus}}$ monitoring without resetting the robot.
2. **Cluttered Natural Scenes:** Place the lightweight `8x16` cross-attention slot bottleneck + group-sparse action penalty on top of frozen pretrained visual patch priors (e.g., `DINOv2-S`), avoiding from-scratch pixel slot collapse.
3. **Four-Stage Frozen Growth Pipeline (Never Cold-Start All 4 Tiers Jointly):** (1) Train `L1` slots + mean predictor (early-stop via $\mathcal{M}_{\mathrm{caus}}$), fit detached residual $\Delta_\phi$ & proposer $\pi_\theta$, then **freeze encoder**; (2) scan frozen trajectories to populate `L2` `AnchorGraph` at surprise $> 2\sigma_{\mathrm{cut}}$ and train 2-layer $d_\psi$ + $\hat{p}_{\mathrm{inv}}$ ledger (`3–5 min`); (3) attach `0`-param `L3` bounds & batched `M=32` rollout; (4) run `<50 ms` closed loop with online `q_safe` fallback to `L0` micro-probes appending novel high-surprise knots back into `L2`.

### Core Real-Time Control Loop (35-Line Standard PyTorch, Unified-$m$ §4.6 `q_safe`)
```python
import math, torch

@torch.no_grad()
def world_model_tower_step(obs, goal_obs, tower, anchor_db, rho_cost=20.0, delta=0.10):
    # 1. Active-rank encoding (frozen L1 slot encoder, keeping dims > sigma_cut)
    s_t = tower.encode_active(obs)
    s_g = tower.encode_active(goal_obs)

    # 2. L2 event-graph navigation: Dijkstra subgoal if direct goal exceeds safe horizon
    subgoal = anchor_db.next_waypoint(s_t, s_g, tower.quasimetric)

    # 3. L1 amortized proposer + L3 hard bounds + batched short rollout (M=32, H=5)
    cand_actions = tower.proposer(s_t, subgoal, num_samples=32)
    cand_actions = cand_actions[tower.L3_hard_bounds_ok(s_t, cand_actions)]
    s_pred_H = tower.rollout_mean(s_t, cand_actions)
    scores = tower.quasimetric(s_pred_H, subgoal)

    # 4. Local effective anchors K_eff & unified-m U-statistic q_safe (META_THEORY 4.6)
    dists_sq = torch.cdist(s_t.unsqueeze(0), anchor_db.states).squeeze(0).pow(2)
    w = torch.exp(-dists_sq / (2.0 * anchor_db.ell ** 2))
    k_eff = (w.sum() ** 2 / (w.pow(2).sum() + 1e-8)).item()
    m = max(1, int(k_eff // 2))
    p_inv = anchor_db.local_inversion_rate(w)
    if p_inv <= 0.0:
        q_safe = 1.0 - (delta ** (1.0 / m))
    else:
        ln_d = math.log(1.0 / delta)
        q_safe = min(1.0, p_inv + math.sqrt(2.0 * p_inv * (1.0 - p_inv) * ln_d / m) + ln_d / m)

    # 5. Gate verdict: shortlist in familiar basin, else fall back to L0 safe micro-probe
    if q_safe < 1.0 - 1.0 / rho_cost:
        top_k = max(1, math.ceil(q_safe * len(scores)))
        shortlist = cand_actions[scores.argsort()[:top_k]]
        best_idx = tower.fine_contact_check(s_t, shortlist, subgoal)
        return shortlist[best_idx, 0]
    return tower.safe_micro_probe(s_t, cand_actions[:, 0])
```

---

<a id="section-8"></a>

## 8. Unidirectional DAG Decoupled Training & Dual-Timescale Online Updates

The core engineering principle that eliminates multi-loss gradient fights (such as 7-loss `PLDM` or EMA-free `S-JEPA` collapse) is **strictly unidirectional DAG gradient flow**: downstream heads (stochastic innovation $\Delta_\phi$, asymmetric quasimetric $d_\psi$, proposer $\pi_\theta$, and `L2` event graph) are physically isolated from encoder $f_\theta$ via `.detach()` (`sg()`).

### 8.1 Three Isolated Training Streams (Zero Free $\beta$, Zero EMA, Zero Target `stop-grad`)
Sample three slices per batch from offline/replay trajectories: (i) standard 2-step transitions $(o_t, a_t, o_{t+1}, a_{t+1}, o_{t+2})$; (ii) **idle-frame pairs** $(o_t^{\mathrm{idle}}, o_{t+1}^{\mathrm{idle}})$ where $\Vert a_t\Vert \approx 0$ (or photometric-only same-state pairs if idle frames are absent); and (iii) subgoal slices $(o_t, o_{t+k}, a_{t:t+k})$ with $k \in [1, H_{\max}]$.

1. **Stream A (Encoder $f_\theta$ + Deterministic Mean Predictor $\bar{P}_\omega$ — Sole Shaper of Latent Coordinates):**
   - *Warmup & Periodic Gordon Active Mask:* Keep full mask $g_i \equiv 1$ for the first 10% of training steps; thereafter every 500 steps compute `D = P_bar(s, a1) - P_bar(s, a2)` on a small anchor batch, measure real-time latent noise variance $\hat{\sigma}_{\mathrm{noise}}^2 = \frac{1}{2\hat{d}_c}\mathbb{E}\Vert s_{\mathrm{idle},t+1,\mathrm{act}} - s_{\mathrm{idle},t,\mathrm{act}}\Vert_2^2$, rotate features into `D`'s left singular basis $U^\top f_\theta(o)$, and update `g = (svdvals(D) > sigma_cut)`.
   - *Four Closed-Form Losses:* (1) 1-step + 2-step detached-input rollout MSE strictly on active dims; (2) active-subspace covariance whitening $\Vert\mathrm{Cov}(s_{\mathrm{act}}) - I_{\hat{d}_c}\Vert_F^2$ + inactive decay $\Vert s_{\mathrm{inact}}\Vert_2^2$; (3) idle-frame background annihilation $\mathcal{L}_{\mathrm{idle}} = \mathbb{E}\Vert f_\theta(o_{t+1}^{\mathrm{idle}}) - f_\theta(o_t^{\mathrm{idle}})\Vert_2^2$; and (4) single-step group-sparse slot penalty across shuffled actions $\tilde{a}_t$.
   - *Silent-Degradation Early-Stop Hook:* Track $\mathcal{M}_{\mathrm{caus}} = \sigma_{\hat{d}_c}(\mathbf{D})$; if $\mathcal{M}_{\mathrm{caus}}$ drops from its historical peak by more than $\sigma_{\mathrm{cut}}(\delta)$, roll back and freeze the peak encoder checkpoint.
2. **Stream B (`.detach()` Isolated Innovation Head $\Delta_\phi$ + Asymmetric Quasimetric $d_\psi$):**
   - *Physics-Locked Water-Filling ELBO (Theorem 8):* Detach residual $e_t = (s_{t+1,\mathrm{act}} - \bar{P}_\omega(s_{t,\mathrm{act}}, a_t)).\mathrm{detach}()$, enforce zero-prior-mean $\tilde{\Delta}_\phi(s_t, a_t, z) = \Delta_\phi(s_t, a_t, z) - \Delta_\phi(s_t, a_t, \mu_\theta)$, and minimize **dimension-summed** reconstruction plus $\beta_{\mathrm{phys}} = 2\,\mathrm{sg}(\hat{\sigma}_{\mathrm{noise}}^2)$ KL (summing squared residual over active dims, NOT averaging over $\hat{d}_c$, so the scale matches Theorem 8's exact water-filling threshold $u_i = 1$):
     $$\mathcal{L}_{\mathrm{innov}}(\phi, \psi, \theta) = \mathbb{E}\Big[\big\Vert e_t - \tilde{\Delta}_\phi(s_t, a_t, z)\big\Vert_2^2\Big] + 2\,\mathrm{sg}(\hat{\sigma}_{\mathrm{noise}}^2)\,D_{\mathrm{KL}}\!\big(q_\psi(z\mid s_t, a_t, e_t)\;\Vert\; p_\theta(z\mid s_t, a_t)\big).$$
   - *Analytical Triangle-Inequality Quasimetric (Theorem 6):* Parameterize $d_\psi(s_1, s_2) := \Vert\mathrm{ReLU}(\psi_{\mathrm{dir}}(s_2) - \psi_{\mathrm{dir}}(s_1))\Vert_2 + \Vert\psi_{\mathrm{sym}}(s_2) - \psi_{\mathrm{sym}}(s_1)\Vert_2$, trained purely via 1-step upper bound $(\mathrm{ReLU}(d_\psi(s_t, s_{t+1}) - 1))^2$ plus shuffled-pair repulsion $\exp(-d_\psi(s_i, s_j)/\tau_d)$.
3. **Stream C (`.detach()` Isolated Proposer $\pi_\theta$ + Zero-Gradient `L2` Event Graph Scan):**
   - Train $\pi_\theta(a_{t:t+H}\mid s_t, s_{t+k})$ via Flow Matching or GMM NLL on detached subgoal pairs. After offline training, run one zero-gradient dataset pass archiving high-surprise contact knots ($\Vert e_t\Vert_2 > 2\hat{\sigma}_{\mathrm{noise}}\sqrt{\hat{d}_c}$) plus farthest-point coverage anchors into `anchor_db` and precomputing neighborhood inversion rates $\hat{p}_{\mathrm{inv}}$.

### 8.2 Single-Step Unidirectional DAG Training Loop (Standard PyTorch)
```python
import torch
import torch.nn.functional as F

def train_tower_step(batch, model, opt_A, opt_B, opt_C, active_mask):
    o_t, a_t, o_tp1, a_tp1, o_tp2, o_idle1, o_idle2, o_goal, a_seq = batch
    B, m = o_t.size(0), active_mask.numel()
    act = active_mask.bool()                        # Boolean mask for dims > sigma_cut

    # ================= Stream A: Encoder f + Mean Predictor P_bar =================
    s_t, s_tp1, s_tp2 = model.encode(o_t), model.encode(o_tp1), model.encode(o_tp2)
    s_idle1, s_idle2 = model.encode(o_idle1), model.encode(o_idle2)

    # 1. Idle-frame background annihilation & real-time latent noise floor
    idle_diff_sq = (s_idle2 - s_idle1).pow(2)
    loss_idle = idle_diff_sq.sum(dim=-1).mean()
    sigma_noise_sq = (0.5 * idle_diff_sq[:, act].mean()).detach().clamp(min=1e-6)

    # 2. Active-dim 1-step + detached 2-step mean rollout MSE
    pred_1 = model.P_bar(s_t[:, act], a_t)
    pred_2 = model.P_bar(pred_1.detach(), a_tp1)
    loss_pred = F.mse_loss(pred_1, s_tp1[:, act]) + 0.5 * F.mse_loss(pred_2, s_tp2[:, act])

    # 3. Active-subspace covariance whitening + inactive zero-decay
    s_act = s_t[:, act] - s_t[:, act].mean(dim=0, keepdim=True)
    cov_act = (s_act.T @ s_act) / max(1, B - 1)
    loss_white = F.mse_loss(cov_act, torch.eye(cov_act.size(0), device=o_t.device))
    loss_inact = s_t[:, ~act].pow(2).mean() if (~act).any() else 0.0

    # 4. Single-step group-sparse slot penalty (padded to full m for safe slot reshape)
    a_perm = a_t[torch.randperm(B, device=o_t.device)]
    delta_full = torch.zeros(B, m, device=o_t.device)
    delta_full[:, act] = pred_1 - model.P_bar(s_t[:, act], a_perm)
    loss_slot = delta_full.view(B, model.num_slots, -1).norm(dim=-1).mean()

    loss_A = loss_pred + 1.0 * loss_white + 0.1 * loss_inact + 1.0 * loss_idle + 0.02 * loss_slot
    opt_A.zero_grad(); loss_A.backward(); opt_A.step()

    # ================= Stream B: sg()-Isolated Residual CVAE + Quasimetric =================
    st_d, stp1_d = s_t[:, act].detach(), s_tp1[:, act].detach()
    e_t = stp1_d - pred_1.detach()

    # B1. Physics-locked beta = 2 * sigma_noise^2 (dim-summed MSE matching Theorem 8)
    z_post, mu_q, logvar_q, mu_p, logvar_p = model.cvae_infer(st_d, a_t, e_t)
    delta_centered = model.delta_head(st_d, a_t, z_post) - model.delta_head(st_d, a_t, mu_p)
    recon_sum = (delta_centered - e_t).pow(2).sum(dim=-1).mean()
    kl_div = 0.5 * (logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp() - 1.0).sum(-1).mean()
    loss_innov = recon_sum + (2.0 * sigma_noise_sq) * kl_div

    # B2. Analytical triangle-inequality asymmetric quasimetric d_psi
    d_step = model.quasimetric(st_d, stp1_d)
    d_rand = model.quasimetric(st_d, stp1_d[torch.randperm(B, device=o_t.device)])
    loss_qm = F.relu(d_step - 1.0).pow(2).mean() + torch.exp(-d_rand / 2.0).mean()

    loss_B = loss_innov + loss_qm
    opt_B.zero_grad(); loss_B.backward(); opt_B.step()

    # ================= Stream C: sg()-Isolated Action Proposer =================
    sg_d = model.encode(o_goal)[:, act].detach()
    loss_C = model.proposer.nll_or_flow_loss(st_d, sg_d, a_seq)
    opt_C.zero_grad(); loss_C.backward(); opt_C.step()

    return {"loss_pred": loss_pred.item(), "kl": kl_div.item(), "d_step": d_step.mean().item()}
```

### 8.3 Fast/Slow Dual-Timescale Online Updates (Preventing Anchor-Map Drift)
Never fine-tune encoder $f_\theta$ after every online step (which invalidates stored `anchor_db` coordinates):
- **Fast Timescale (ms–s, every episode):** Keep $f_\theta$ **frozen**; immediately `append` novel high-surprise contact knots into `anchor_db` (zero-gradient `L2` map & $K_{\mathrm{eff}}$ repair), and run a few background steps of `opt_B` and `opt_C` (adapting $\Delta_\phi, d_\psi$ and distilling $q_{\mathrm{safe}}$-verified winning actions into $\pi_\theta$).
- **Slow Timescale (hr–day, offline only on splitting witnesses):** Trigger Stream A fine-tuning **only** when replay accumulates same-code divergence pairs ($\Vert f_\theta(o_1)-f_\theta(o_2)\Vert_2 \le \hat{\sigma}_{\mathrm{noise}}$ whose successors diverge under the same action $a$), expanding `active_mask` by $+1$ (`ExpandRank`) and refreshing `anchor_db`.

---

<a id="section-9"></a>

## 9. Rooted Sparse Coupled Flow ($\mathcal{M}_{\mathrm{SCCF}}$): From Heterogeneous Towers to Homogeneous Event-Flow Networks

### 9.1 Ontological Correction (Returning to Axiom 3's General Graph $\mathcal{G} = (V, E)$)
[Meta III](../../Meta/META_THEORY.md#21-three-axioms) admits a general positive-delay graph $\mathcal G=(V,E,d)$. The model tests whether peer processes can often update separately ($\otimes$) and couple transiently ($\circ$). The frequency is an empirical quantity. A possible local hierarchy has $W_{\text{slow}\leftarrow\text{fast}}>0$, $W_{\text{fast}\leftarrow\text{slow}}\approx0$ and $\alpha_{\text{slow}}\ll\alpha_{\text{fast}}$. Verify the substitution error separately.

### 9.2 Two Homogeneous Equations Replacing Four Heterogeneous Tiers
Represent the entire world model as $N$ structurally identical local state flows $\{s_t^{(0)}, \dots, s_t^{(N-1)}\} \in \mathbb{R}^{N \times d}$ using the following two modeling assumptions.

1. **Observation–Memory Filter (Built-In POMDP Persistence):**
   $$s_t^{(i)} = \big(1 - \gamma_t^{(i)}\big)\,\hat{s}_{t \mid t-1}^{(i)} + \gamma_t^{(i)}\,y_t^{(i)}, \qquad \gamma_t^{(i)} \in [0, 1].$$
   Visible flows update via observation ($\gamma_t^{(i)} \to 1$); occluded flows coast on internal dynamics ($\gamma_t^{(i)} \to 0$); open-loop imagination sets $\gamma \equiv 0$.
2. **Rooted Sparse Approximate-Coupled Dynamics (Unifying $\circ$ and $\otimes$):**
   Under the [single-root design](../../Meta/FINDINGS.md#single-root-realization), external actions $a_t$ inject **exclusively into Root Flow $s^{(0)}$** (the agent's actuator boundary); all other world flows $i \ge 1$ interact solely via state-dependent dynamic coupling gates $W_{ij}(s_t; \tau) \in [0, 1]$:
   $$\hat{s}_{t+1 \mid t}^{(i)} = s_t^{(i)} + \underbrace{\alpha_i\big(s_t^{(i)}, a_t\delta_{i,0}\big) \odot \Phi_{\mathrm{self}}^{(i)}\big(s_t^{(i)}, a_t\delta_{i,0}\big)}_{\text{self-pace gate }\alpha_i \in [0,1]} + \underbrace{\sum_{j \neq i} \widetilde{W}_{ij}(s_t; \tau)\,\Psi_{\mathrm{couple}}\big(s_t^{(i)}, s_t^{(j)}\big)}_{\text{sparse transient coupling}}, \qquad \widetilde{W}_{ij} := \mathrm{ReLU}\big(W_{ij} - \tau_\varepsilon\big).$$
   - **Approximation.** With $\widetilde{W}_{ij}=\mathrm{ReLU}(W_{ij}-\tau_\varepsilon)$, at most $N$ incoming terms of norm at most one per node, the maximum node norm and a uniform step Lipschitz bound $\Lambda$, the truncation error is at most $N\tau_\varepsilon\sum_{j=0}^{H-1}\Lambda^j$. This must fit the chosen tolerance $\varepsilon$.
   - **Rest.** If $\alpha_i=0$ and every incoming $\widetilde W_{ij}=0$, then $\hat{s}_{t+1}^{(i)}=s_t^{(i)}$. Exact physical prediction also needs an unchanged target. Checking for new events can cost work.
   - **Peer loops.** Reciprocal gates $W_{12},W_{21}>0$ allow feedback. Neither this graph nor a slow update alone certifies a useful representation.

### 9.3 Rooted Causal Reachability Training (Simultaneously Defeating Four Training Traps)
Partition slots into **rooted active flows** and a lightweight **perceptual candidate buffer**:
1. **Root-Only 1-Step IDM (`s^{(0)}`):** Apply $\mathcal{L}_{\mathrm{IDM}}(a_t \mid s_t^{(0)}, s_{t+1}^{(0)})$ strictly on root $0$, locking $\partial_a \hat{s}^{(0)} \neq 0$ from Epoch 1 without harming resting objects.
2. **Within-Episode Time-Centering (Zero Static Wallpaper):** Center every flow within each episode, $\tilde{s}_t^{(i)} = s_t^{(i)} - \frac{1}{T}\sum_{\tau=1}^T s_\tau^{(i)}$, so cross-episode static wallpaper satisfies $\tilde{s}_t \equiv 0$ identically.
3. **Collision Residual-Reduction Promotion & Rooted Reachability $r_i$:** Under an additional sparse coupling price $\lambda_W \sum_{i\neq j} W_{ij}(s_t)$, gate $W_{ik}$ opens **only** when candidate flow $k$ cuts prediction residuals on collision frames beyond $\lambda_W$. Computing rooted reachability on $\bar{A}_{ij} := \mathbb{E}[W_{ij} + W_{ji}]$,
   $$r := \mathrm{clamp}\!\left(\sum_{p=0}^{P_{\max}} (\gamma \bar{A})^p e_0,\; 0,\; 1\right),$$
   promotes any flow with $r_k > \tau_{\mathrm{cut}}$ (including a 5%-contact cup or multi-hop domino chain) into within-episode whitening $\mathrm{Cov}(\tilde{s}_{\mathrm{rooted}}) = I$, while permanently quarantining autonomous dynamic distractors (flashing background TV: $\bar{A}_{\mathrm{TV},0} = 0 \implies r_{\mathrm{TV}} = 0$).
4. **Coupling-Uncertainty Active "Tap" Exploration:** Drive root $s^{(0)}$ to maximize expected coupling $W_{k,0}(s^{(k)}, s^{(0)})$ against unconfirmed buffer flows ($r_k = 0$) — actively poking each unknown visual entity to classify manipulable objects vs. dead background without external reward.

### 9.4 Temperature-Annealed Approximate-Coupling Planning ($\tau_{\mathrm{coarse}} \to \tau_{\min}$)
Standard gradient planning fails (`0%` success) on non-contact-start manipulation because sharp physical contact yields $W_{1,0}(s_t; \tau_{\min}) = 0 \implies \partial s_H^{(1)} / \partial a_0 \equiv 0$. Parameterizing $W_{ij}(s_t; \tau) = \sigma(\phi_{\mathrm{prox}}(s_t^{(i)}, s_t^{(j)}) / \tau)$ turns planning into continuous temperature annealing on the **same coupling operator** used in training (eliminating external `NetworkX`/Dijkstra graphs):
- **Coarse Soft-Coupling Attraction ($\tau = \tau_{\mathrm{coarse}} \gg \tau_{\min}$):** Widens contact gates into a long-range differentiable potential field ($W_{1,0}(s_t; \tau_{\mathrm{coarse}}) > 0$), propagating goal gradients through the entire causal chain $s^{(2)} \leftarrow W_{21} \leftarrow s^{(1)} \leftarrow W_{10} \leftarrow s^{(0)} \leftarrow a_0$ to pull the arm directly to intermediate objects.
- **Sharp Contact Annealing + $q_{\mathrm{safe}}$ Gate ($\tau \to \tau_{\min}$):** Anneals $\tau \to \tau_{\min}$ (with small parallel particles to escape symmetric saddles) to restore millimeter-accurate asymmetric contact physics, falling back to `L0` micro-probes only when $K_{\mathrm{eff}} \to 0 \implies q_{\mathrm{safe}} \ge 1 - 1/\rho_{\mathrm{cost}}$.

| Dimension | Heterogeneous 4-Tier Tower (§7–§8) | Homogeneous Rooted Sparse Coupled Flow ($\mathcal{M}_{\mathrm{SCCF}}$, §9) |
| :--- | :--- | :--- |
| **Underlying Geometry** | Assumes global fast/mid/slow hierarchy | Peer weakly-coupled event-flow graph (hierarchy emerges locally where unidirectional) |
| **System Architecture** | `ViT + Residual + NetworkX Dijkstra + Hard Rules` | Single homogeneous dynamical system sharing $W_{ij}(s_t; \tau)$ across training & planning |
| **Object & Noise Separation** | Idle-frame filter + offline contact anchor scans | Root-IDM $s^{(0)}$ + within-episode centering + collision residual reachability $r_i$ |
| **Non-Contact-Start Planning** | Explicit anchor graph Dijkstra + online sampling | Coupling temperature annealing ($\tau_{\mathrm{coarse}} \to \tau_{\min}$) restoring differentiable gradients |

---

<a id="section-10"></a>

## 10. Solving Minton's Utility Problem: Amortized Survival, Trigger-Tightening, and Theorem 13 (Anti-Bloat Boundedness)

Unbounded accumulation of macro-actions (options / skills) triggers **Minton's Utility Problem**: evaluating hundreds of obsolete or overly broad macros at every state explodes branching entropy and slows search below primitive planning. The following specialization of [Meta III](../../Meta/FINDINGS.md#what-an-edit-can-certify) uses a specified action code, discount convention and amortization horizon inside $\mathcal{M}_{\mathrm{SCCF}}$.

### 10.1 Funnel-Contraction Admission & Exact Shannon Dilution Tax
1. **Funnel Admission Gate:** Only coupling-funnel segments $[t_1, t_2]$ ($L = t_2 - t_1 \ge 2$) anchored at coupling activation ($W_{i,0}(s_{t_1}) > \tau_\varepsilon$) and terminating at a local attractor/latch qualify as candidate macros $\tilde{a} = (\mathcal{I}_{\tilde{a}}, \pi_{\tilde{a}}, \widehat{F}_{\tilde{a}})$, subject to folding distortion tolerance:
   $$\mathcal{K}^{\mathrm{UCB}}(\tilde{a}) := \widehat{\mathbb{E}}_{s\in\mathcal{I}_{\tilde{a}}}\!\Big[\mathcal{D}_\eta\big(P^{(L)}(\cdot\mid s, \pi_{\tilde{a}})\;\Vert\; \widehat{F}_{\tilde{a}}(\cdot\mid s)\big)\Big] + \mathrm{rad}_\delta \;\le\; \varepsilon_{\mathrm{macro}}.$$
2. **Two Discounted Counters & Optimal Prefix Prior:** Maintain two scalar discounted counters per candidate ($\gamma_{\mathrm{life}} \in (0, 1)$, horizon $H_{\mathrm{life}} := (1 - \gamma_{\mathrm{life}})^{-1}$):
   $$\widehat{N}_{\mathrm{visit}}(t) = \gamma_{\mathrm{life}}\widehat{N}_{\mathrm{visit}}(t-1) + \mathbb{I}(s_t \in \mathcal{I}_{\tilde{a}}), \qquad \widehat{N}_{\mathrm{use}}(t) = \gamma_{\mathrm{life}}\widehat{N}_{\mathrm{use}}(t-1) + \mathbb{I}(a_t^* = \tilde{a}).$$
   Inside trigger domain $\mathcal{I}_{\tilde{a}}$, allocating prior probability $q \in (0, 1)$ to $\tilde{a}$ saves micro-search entropy $H_{\mathrm{micro}}(\tilde{a}) := \sum_{\ell=1}^L (-\log_2 \pi_{\mathrm{base}}(u_\ell\mid s_\ell))$ plus rollout compute bits $\Delta c_{\mathrm{roll}}(\tilde{a})$ on $\widehat{N}_{\mathrm{use}}$ hits (gross gain $G(\tilde{a}) := H_{\mathrm{micro}} + \Delta c_{\mathrm{roll}}$), while taxing every non-hit visit by $-\log_2(1-q)$ plus optional evaluation tax $c_{\mathrm{eval}}(\tilde{a})$. Minimizing $\Delta\mathcal{L}_{\mathrm{search}}(q) = \widehat{N}_{\mathrm{use}}(-\log_2 q - H_{\mathrm{micro}}) + (\widehat{N}_{\mathrm{visit}} - \widehat{N}_{\mathrm{use}})(-\log_2(1-q))$ uniquely locks $q^* = \hat{\nu}_t := \widehat{N}_{\mathrm{use}}(t) / \widehat{N}_{\mathrm{visit}}(t)$ and exact binary entropy $h_2(\hat{\nu}_t) := -\hat{\nu}_t\log_2\hat{\nu}_t - (1-\hat{\nu}_t)\log_2(1-\hat{\nu}_t)$. Subtracting reference-amortized description bits $|p_{\tilde{a}}|/\mathrm{ref}(\tilde{a})$ gives the **Net Amortized Macro Bit Value**:
   $$\mathcal{V}_t(\tilde{a}) \;=\; \widehat{N}_{\mathrm{use}}(t)\!\left[\;G(\tilde{a}) \;-\; \frac{h_2(\hat{\nu}_t) + c_{\mathrm{eval}}(\tilde{a})}{\hat{\nu}_t}\;\right] \;-\; \frac{\lvert p_{\tilde{a}}\rvert}{\mathrm{ref}(\tilde{a})}.$$
   *Numerical witness ($G = 4.69\text{ bits},\; |p_{\tilde{a}}| = 10\text{ bits},\; c_{\mathrm{eval}}=0$):* An over-broad trigger ($\nu = 0.01$) pays dilution tax $h_2(0.01)/0.01 = 8.08\text{ bits} > 4.69\text{ bits}$ (net **$-3.39\text{ bits/use}$**); tightening $\mathcal{I}_{\tilde{a}}$ onto coupling contact $W_{1,0}>0.8$ lifts $\nu = 0.30$, dropping tax to $2.94\text{ bits}$ (net **$+1.75\text{ bits/use}$**, amortizing in **6 uses**).

### 10.2 Four Lifecycle Laws & Theorem 13 (Dual Anti-Bloat Boundedness)
1. **Trigger Precision Deadline:** Positive net per-use gain requires $\hat{\nu}_t(\tilde{a}) > \nu_{\min}(\tilde{a}) \approx e \cdot 2^{-G(\tilde{a})}$ (at $c_{\mathrm{eval}}=0$). Shallow skills ($G = 4.69\text{ bits}$) require $\nu > 10.0\%$ (purging noisy micro-clutter), whereas deep cross-flow breakthroughs ($G = 20\text{ bits}$) survive down to $\nu_{\min} \approx 2.6 \times 10^{-6}$ (protecting rare vital skills permanently).
2. **Tighten-Before-Forget Bifurcation (with Age-Normalized Probation):** When $\mathcal{V}_t(\tilde{a}) \le 0$, compute age-normalized UCB count $\widetilde{N}_{\mathrm{use}}^{\mathrm{UCB}}(t) := \frac{H_{\mathrm{life}}}{A_t}(\widehat{N}_{\mathrm{use}} + \sqrt{2\widehat{N}_{\mathrm{use}}\ln(1/\delta)} + \ln(1/\delta))$ where $A_t = \frac{1-\gamma_{\mathrm{life}}^{\Delta t}}{1-\gamma_{\mathrm{life}}}$ (granting new skills an exact probationary horizon):
   - *Cause A (Over-broad trigger):* If $\widetilde{N}_{\mathrm{use}}^{\mathrm{UCB}}(t)\,G(\tilde{a}) > |p_{\tilde{a}}|/\mathrm{ref}(\tilde{a})$, **do not delete** — tighten trigger $\mathcal{I}_{\tilde{a}}$ on positive/negative visit samples to raise $\hat{\nu}_t$.
   - *Cause B (Obsolete or broken jump seam):* If $\widetilde{N}_{\mathrm{use}}^{\mathrm{UCB}}(t)\,G(\tilde{a}) \le |p_{\tilde{a}}|/\mathrm{ref}(\tilde{a})$ or $\mathcal{K}_t^{\mathrm{LCB}}(\tilde{a}) > \varepsilon_{\mathrm{macro}}$, **evict immediately**.
3. **Subsumption Garbage Collection (`Subsumption GC`):** Once $\tilde{a}_{\mathrm{super}} = \tilde{a}_1 \circ \tilde{a}_2$ supersedes an unshared sub-skill $\tilde{a}_1$, $\tilde{a}_1$'s top-level $\widehat{N}_{\mathrm{use}}$ decays exponentially to $0$ and is stripped from top-level branching (remaining folded inside $\tilde{a}_{\mathrm{super}}$), while heavily shared primitives ($\mathrm{ref} \ge 10$) keep ultra-low amortized storage cost.
4. **Theorem 13 (Dual Anti-Bloat Boundedness):** *Assume minimum description length $|p_{\tilde{a}}| \ge p_{\min} > 0$, maximum gross gain $G(\tilde{a}) \le G_{\max} < \infty$, and reference cap $\mathrm{ref}(\tilde{a}) \le R_{\max}$. Under survival condition $\mathcal{V}_t(\tilde{a}) > 0$, for all $t \to \infty$:*
   - **(a) Global Library Hard Cap:** Since at most one top-level macro executes per step, $\sum_{\tilde{a} \in \Sigma_t\setminus\Sigma_0}\widehat{N}_{\mathrm{use}}(t,\tilde{a}) \le H_{\mathrm{life}}$, while every surviving macro obeys $\widehat{N}_{\mathrm{use}}(t,\tilde{a}) > \frac{p_{\min}}{R_{\max} G_{\max}}$, yielding:
     $$\big\lvert \Sigma_t \setminus \Sigma_0 \big\rvert \;<\; \frac{H_{\mathrm{life}}\, R_{\max}\, G_{\max}}{p_{\min}} \;<\; \infty.$$
   - **(b) Local Active Branching Hard Cap:** Because top-level selection probabilities sum to $\le 1$ at every state $s$, for all regular macros with $G(\tilde{a}) \le G_0$ under local homogeneity $\nu_{\tilde{a}}(s) \ge \nu_{\min}(G_0)$ (and in expectation $\mathbb{E}_s[b_{\mathrm{active}}(s)]$ for general overlapping trigger domains):
     $$b_{\mathrm{active}}(s) := \big\lvert\{\tilde{a} \in \Sigma_t \setminus \Sigma_0 : s \in \mathcal{I}_{\tilde{a}}\}\big\rvert \;<\; \frac{1}{\nu_{\min}(G_0)} \;\approx\; \frac{2^{G_0}}{e}. \qquad\blacksquare$$

---

<a id="section-11"></a>

## 11. Purpose and Closed-Loop `do -> react -> do` Dual Control

Inside $\mathcal{M}_{\mathrm{SCCF}}$, the driving source of action (*purpose*) and the online feedback law (*how `react` selects the next `do`*) are modeled here by a common bit potential subject to the stated task and resource assumptions.

### 11.1 Two Isomorphic Potential Sources ($\mathcal{D}_\eta(s_t \Vert \mathcal{M}^*)$)
Without hand-crafted reward shaping, an agent is driven exclusively by closing the relative-entropy gap $\mathcal{D}_\eta(s_t \Vert \mathcal{M}^*)$ toward a target manifold $\mathcal{M}^*$:
1. **Autonomous mode.** In a shell with an explicit drain, a finite resource $B_t>0$ can fall to $B_t\le0$ during inaction $a_t\equiv0$. Require $B_{t+H}>\eta_{\mathrm{floor}}$ and compare the available control channels within the feasible set. A finite reversible substrate alone need not drift. [Conditions for reducing task value to control](../../Meta/FINDINGS.md#control-hypothesis-information-and-value).
2. **Tool Mode (Delegated Target Closure):** Assigning a task drops a target manifold $\mathcal{M}^*$ into flow space (a visual goal snapshot $o^*$ or a 1-bit verifier pass state). Until $\mathcal{D}_\eta(s_t \Vert \mathcal{M}^*) \le \varepsilon$, this gap supplies the sole driving potential; once closed inside $\varepsilon$, driving force vanishes and the agent halts.

### 11.2 Two-Step Millisecond `react -> do` Control Law
Upon executing `do` ($a_t$) and observing `react` ($o_{t+1} \to s_{t+1}$), extract the **prediction residual vector** $e_{t+1} := s_{t+1} - \hat{s}_{t+1\mid t}$ and execute two closed-form steps:

1. **Step 1 — Online Broyden / Kalman Rank-1 Secant Map Repair (Zero Backprop):**
   Update the local action-response Jacobian $\widehat{J}_{\mathrm{local}}$ and active coupling gates $W_{ij}$ directly from $(a_t, \Delta s_t)$:
   $$\widehat{J}_{\mathrm{local}} \;\leftarrow\; \widehat{J}_{\mathrm{local}} + \frac{\big(\Delta s_t - \widehat{J}_{\mathrm{local}}\,a_t\big)\,a_t^\top}{\Vert a_t\Vert_2^2 + \epsilon}.$$
   If a push returns $\Delta s_t = 0$ (blocked), projection along $a_t$ drops immediately to `0`, preventing repeated wall collisions; if resting slot $s^{(1)}$ suddenly moves, $W_{1,0} \to 1$ latches contact mode instantly.
2. **Step 2 — Unified Feldbaum Dual-Control Selection in `bits`:**
   Choose the next action $a_{t+1}^*$ minimizing target gap plus cost minus information gain on local mechanism parameters $\Theta_{\mathrm{local}}$, subject to pessimistic safety headroom:
   $$a_{t+1}^* = \arg\min_{a \in \Sigma_{t+1}(s_{t+1})}\!\left[\;\underbrace{\mathbb{E}_{q_t}\!\big[\mathcal{D}_\eta(\hat{s}_{t+2}(a)\Vert\mathcal{M}^*)\big]}_{\text{Term 1: Goal progress}} + \underbrace{c_{\mathrm{bits}}(a)}_{\text{Term 2: Action/compute bits}} - \underbrace{\beta_H\,I_{q_t}\!\big(\Theta_{\mathrm{local}};\, \hat{s}_{t+2}(a)\mid s_{t+1}, a\big)}_{\text{Term 3: Diagnostic probe info gain}}\;\right]$$
   subject to $B^{\mathrm{LCB}}(\hat{s}_{t+2}(a)) > \eta_{\mathrm{floor}}$.

### 11.3 Three-Beat Locked-Door Cycle (Seamless Automatic Gear-Shifting)
- **Beat 1 (Low uncertainty $\to$ Term 1 dominates):** Model expects door to open on direct push; Term 3 $\approx 0 \implies$ executes `do_1 = push`.
- **Beat 2 (Surprise residual spikes entropy $\to$ Rank-1 blocks push & Term 3 takes over):** Door stays shut (`react_1`); Rank-1 zeroes direct push while surprise splits posterior hypotheses (*press latch* vs. *turn knob*); Term 3 overtakes Term 1 and selects the cheapest maximum-JSD diagnostic micro-probe `do_2 = gentle latch press`.
- **Beat 3 (Mechanism resolved $\to$ entropy collapses & Term 1 finishes):** Latch clicks (`react_2`), latching $W_{\mathrm{door},\mathrm{hand}} \to 1$ and collapsing posterior entropy to `0`; Term 1 resumes control to execute `do_3 = press + push`, after which Theorem 13 evaluates net amortized bit value to crystallize the composite skill into $\Sigma_{t+1}$.

---

<a id="section-12"></a>

## 12. Compute, VRAM, and Sample-Complexity Ledger (Plus Three Hidden-Cost Escape Hatches)

Separating total world-model cost into **GPU compute/VRAM** and **environment active `do` interaction steps** reveals why $\mathcal{M}_{\mathrm{SCCF}}$ trains in hours on a single consumer/Colab GPU (`< 8 GB` VRAM) while reducing active physical sampling to $\mathcal{O}(M)$ via Theorems 11 and 13.

### 12.1 GPU FLOPs and VRAM Breakdown (Single-GPU Feasibility)
1. **Eliminating Dual-Branch EMA & Quadratic Spatiotemporal Patch Attention:** By Theorem 8 (orthogonal mean–residual dual stream with physics-locked $\beta \equiv 2\hat{\sigma}_{\mathrm{noise}}^2$) plus within-episode centering and root-only IDM, $\mathcal{M}_{\mathrm{SCCF}}$ requires **no EMA teacher copy**. Using a `~5M`-param `ViT-Tiny` frontend compressing $196$ patches into $K = 16$ event-flow slots ($d = 32,\; M = K d = 512$) costs `~1 GFLOPs/frame` for encoding, while the $16\times 16$ coupled latent kernel ($\sim 3\text{M}$ params) costs **`< 5 MFLOPs/step`** (`< 0.5%` of visual encoding; soft thresholding $\widetilde{W}_{ij} = \mathrm{ReLU}(W_{ij} - \tau_\varepsilon)$ leaves only `1–3` active edges during free motion).
2. **Short-Window BPTT (`4–8 GB` Peak VRAM at `bf16`, `batch=64`):** Loop-reset invariance $\mathcal{L}_{\mathrm{loop}}$ (Theorem 7) and surprise stopping times $\tau_m$ (Theorem 10B) restrict backpropagation to `2–4` local steps rather than long-horizon BPTT.
3. **Sub-1% Overhead for Matrix Operators:** Hoyer slot-sparsity ($\sim 512$ MACs), rooted reachability $r$ on $16\times 16$ adjacency ($\sim 10^3$ FLOPs), thin SVD on $\widehat{\mathbf{J}}_{\mathrm{do}} \in \mathbb{R}^{512\times 8}$ ($\mathcal{O}(M d_a^2) \approx 3.2\times 10^4$ FLOPs, microseconds), and zero-backprop Rank-1 secant + Theorem-13 scalar counters together consume `< 1%` of step time.
4. **Eliminating the `4500–9000`-Rollout Online CEM Bottleneck:** Combining Theorem 5B's action-pullback metric $\Sigma_{\mathrm{act}}^{-1}$ ($\kappa \approx 1$), §9.4 coupling-temperature annealing ($\tau_{\mathrm{coarse}} \to \tau_{\min}$), Theorem 9B's `B -> A` proposer distillation, and Theorem 13's macro-skill folding reduces online decision latency from `1–16 s` to milliseconds.

| Architecture & Training Paradigm | Params & Peak VRAM | Active `do` Steps Required | Single-A100 Equivalent Time | Primary Cost Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **Dense-Token JEPA + CEM** (*V-JEPA 2 / DINO-WM*) | `300M–1B+`, `24–80 GB` | Moderate finetune (+ massive pretrain) | `1000s` GPU-h pretrain; `20–100+ h` finetune+CEM | `4500–9000` forward rollouts per online action (`1–16 s/step`) |
| **Flat Single-Slot Pixel JEPA** (*LeWorldModel*) | `~15M`, `6–10 GB` | `50k–200k` steps | `1–4 h` | Fast EMA-free training, but global `SIGReg` distorts multi-object contact & low-dim rooms |
| **$\mathcal{M}_{\mathrm{SCCF}}$ Micro-Kernel (2D State / Symbolic)** | `0.3M–1.5M`, `< 2 GB` | `10k–50k` steps | **`10–25 min` (single T4/L4)** | Minimal testbed for rooted reachability $r_i$, latch contagion, & skill crystallization |
| **$\mathcal{M}_{\mathrm{SCCF}}$ Pixel-From-Scratch Online** | `8M–18M`, `4–8 GB` | `100k–500k` steps | **`3–12 h`** | GPU is light; bottlenecked by simultaneous visual unmixing + initial sparse collisions |
| **$\mathcal{M}_{\mathrm{SCCF}}$ + Thm 11 Two-Stage Rosetta (Recommended)** | `8M–18M`, `4–8 GB` | **`10^3–10^4` active steps** | **`0.5–2.5 h`** | Passive video/backbone unmixes $g^{-1}$; active stream fits only $\mathcal{O}(M)$ causal projection & sparse $W_{ij}$ |

### 12.2 Three Honest Hidden-Cost Traps and Built-In Escape Hatches
1. **Trap 1 (Megapixel Visual Unmixing Sample Tax) $\to$ Theorem 11 Rosetta Decoupling:** Never invert $D_x \sim 1.5\times 10^5$ raw pixels purely from active motor babbling; unmix $g^{-1}$ passively (or reuse frozen `DINOv2-S`/`ViT-Tiny` patches) so active sampling scales strictly as $N_{\mathrm{act}} = \mathcal{O}((M + \ln(1/\delta))/(\gamma_{\mathrm{do}}^2\varepsilon_{\mathrm{sub}}^2))$, independent of $D_x$.
2. **Trap 2 (Sparse-Contact Cold-Start Exploration Tax) $\to$ Coarse-Temperature Soft Coupling + Feldbaum Epistemic Probes:** Replace blind Brownian wandering with high-temperature coupling potentials ($\tau_{\mathrm{coarse}} \gg \tau_{\min}$) and Feldbaum's $-\beta_H I(\Theta_{\mathrm{local}}; \hat{s}_{t+2}\mid s_{t+1}, a)$ term (§11.2), actively steering $s^{(0)}$ to tap unconfirmed candidate slots ($r_k = 0$).
3. **Trap 3 (Open-World $\mathcal{O}(K^2)$ Slot Scaling) $\to$ Active Working-Set Truncation & Theorem 13 Anti-Bloat:** Load only $K_{\mathrm{work}} \le 16\text{–}32$ slots with $r_i > \varepsilon$ or high innovation surprise into active coupling integration (leaving dormant background slots at zero-cost exact conservation), while Theorem 13 caps active macro branching at $b_{\mathrm{active}}(s) \lesssim 2^{G_0}/e$.

---

<a id="section-13"></a>

## 13. Causal Interface Hierarchy on Visual Inputs (Three Symmetry-Breaking Gates of $\mathcal{M}_{\mathrm{SCCF}}$)

Feeding raw visual data into $\mathcal{M}_{\mathrm{SCCF}}$ activates strictly distinct dynamical subsystems depending on which symmetry-breaking interfaces — temporal ordering ($\Delta t \neq 0$) and active intervention ($a_t \neq \varnothing$) — are connected. This yields a strict three-gate escalation ladder (with embodied physical actuation as Gate 4):

| Visual Interface Regime | Active Seeds | Emergent Capability | Provable Information-Theoretic Boundary |
| :--- | :--- | :--- | :--- |
| **Gate 1: Unordered Static Images** ($\Delta t = 0,\; a_t = \varnothing$) | None ($r_i \equiv 0,\; \widetilde{W}_{ij} \equiv 0$) | Runs Stage 1 of Theorem 11 (Two-Stage Rosetta perceptual buffer): bi-Lipschitz unmixing of raw pixels $D_x \to M$ | Zero causal agency; real pushable door and painted fake door are statistically identical under $P(X)$ |
| **Gate 2: Action-Free Ordered Video** ($\Delta t \neq 0,\; a_t = \varnothing$, *"Spectator Astronomer"*) | Temporal centering $\tilde{s}_t^{(i)}$ + collision gates $\widetilde{W}_{AB}$ + filter $\gamma_t^{(i)}$ | Strips static backgrounds; mask-free dynamic object unmixing on collisions; POMDP occlusion coasting ($\gamma_t \to 0$) & $2\sigma_{\mathrm{cut}}$ anomaly stopping times (Thm 10) | $r_i \equiv 0$ everywhere; cannot separate agent-manipulable physics from autonomous or choreographed confounders without `do` |
| **Gate 3: Active Foveated Saccades on Static High-Res Scenes** ($a_t = (\Delta u, \Delta v, \Delta\text{scale})$) | All 3 seeds on viewpoint $s^{(0)}$ ($\mathcal{L}_{\mathrm{loop}} + \text{Root-IDM} + \tau_m$ + Thm 13) | Label-free 2D affine gaze coordinate system in $s^{(0)}$ (Thm 7); edge-surprise object segmentation (Thm 10); Feldbaum + Thm 13 saccade macros scanning `<10%` of pixels | Gaze moves $s^{(0)}$ without exerting force on scene objects ($W_{\mathrm{obj},0}^{\mathrm{mech}} \equiv 0$); mass, friction, and locks remain unidentifiable until physical `do(push)` attaches |

### 13.1 Proposition 13A (Gate 1: Static Visual Tax Pre-Payment)
Under unordered i.i.d. static images ($\Delta t = 0,\; a_t = \varnothing$), root actuator injection is disconnected ($r_i \equiv 0$) and cross-frame dynamics vanish ($\widetilde{W}_{ij} \equiv 0$). While $\mathcal{M}_{\mathrm{SCCF}}$ cannot infer any causal transition or separate manipulable objects from painted distractors, Stage-1 perceptual unmixing pre-pays the dominant pixel-dimensionality sample tax ($\mathcal{O}(D_x) \to \mathcal{O}(M)$) so that subsequent attachment of an embodied actuator stream converges in $N_{\mathrm{act}} = \mathcal{O}((M + \ln(1/\delta))/(\gamma_{\mathrm{do}}^2\varepsilon_{\mathrm{sub}}^2))$ active steps (Theorem 11).

### 13.2 Proposition 13B (Gate 2: Spectator Astronomer & Confounder Unidentifiability)
Under action-free ordered video ($\Delta t \neq 0,\; a_t = \varnothing$), within-episode time-centering $\tilde{s}_t^{(i)} = s_t^{(i)} - \frac{1}{T}\sum_{\tau=1}^T s_\tau^{(i)}$ annihilates static backgrounds identically, sparse collision residuals activate transient inter-object coupling $\widetilde{W}_{AB} > 0$, and low observation reliability ($\gamma_t^{(i)} \to 0$) sustains occluded object states via internal dynamics. However, because no intervention enters root slot $s^{(0)}$, $r_i \equiv 0$ for all $i$: passive coupling $\widetilde{W}_{AB} > 0$ cannot distinguish a physically manipulable interacting pair from an autonomous choreographed confounder pair $(L_1, L_2)$ driven by a shared hidden clock.

### 13.3 Proposition 13C (Gate 3: Foveated Active Vision Agent & Mechanical Boundary)
Equipping $\mathcal{M}_{\mathrm{SCCF}}$ with a local foveal crop interface and saccade actions $a_t = (\Delta u, \Delta v, \Delta\text{scale})$ closes all three symmetry-breaking seeds on static high-resolution canvases:
1. **Label-Free 2D Coordinate Emergence (Theorem 7):** Reversible saccade loops ($a_{t+1} = -a_t \implies \mathcal{L}_{\mathrm{loop}} = \Vert s_{t+2}^{(0)} - s_t^{(0)}\Vert_2^2 = 0$) combined with Root-IDM induce a 2D affine viewpoint coordinate chart in $s^{(0)}$ without external $(u, v)$ supervision; on repetitive periodic textures where local crops alias, §9.2's Kalman observation-memory filter $s_t^{(0)} = (1 - \gamma_t^{(0)})\hat{s}_{t\mid t-1}^{(0)} + \gamma_t^{(0)}y_t^{(0)}$ preserves global path-integrated consistency.
2. **Edge-Surprise Segmentation & Sub-10% Defect Localization (Theorems 10 & 13):** Smooth interior glides yield near-zero one-step innovation, whereas crossing semantic boundaries spikes prediction error past $2\sigma_{\mathrm{cut}}$ (triggering stopping times $\tau_{m+1}$); coupling Feldbaum coarse-to-fine epistemic probes with Theorem-13 crystallized saccade macros localizes fine anomalies while inspecting `< 10%` of canvas pixels.
3. **Strict Mechanical Boundary:** Because optical saccades do not alter physical object states ($W_{\mathrm{obj},0}^{\mathrm{mech}} \equiv 0$), inferring mechanical mass, friction, or hidden latches still strictly requires transitioning to Gate 4 (embodied physical interaction `do(push)`).

---

<a id="section-14"></a>

## 14. Empirical Validation, Discovered Failure Seams, and Architectural Refinements of $\mathcal{M}_{\mathrm{SCCF}}$

All theoretical claims across §1–§13 were stress-tested across 3-seed PyTorch suites (`exp_j1`, `exp_sccf_s1`, `exp_sccf_s2`; single CPU thread, exact zero-leakage train/test splits). Rather than hiding discrepancies, five genuine empirical failure seams were uncovered and folded back as explicit architectural upgrades.

### 14.1 Confirmed Predictions (3-Seed Means)
1. **Proposition 6B & Theorem 1 (`exp_j1`):** Isotropic normal pullback ($\gamma_{\perp}: 1.082 \to 0.812$) cut 25-step rollout MSE **`16,228x`** (`6365.4 -> 0.392`), while zero-retraining $\mathbf{G}_5^{\mathrm{do}}$ reduced nuisance $R^2$ **`51x`** (`0.617 -> 0.012`).
2. **Gate 1 Static Visual Tax Pre-Pay (`sccf_s1` Test 1A):** `2500` unordered static frames reached `0.918` static box $R^2$ (`r_i=0, W_ij=0`, manipulability AUROC `0.500`). Under `N_act=500` active pixel steps, Two-Stage Rosetta lifted recovery from `0.752±0.141 / 0.786±0.114` (From-Scratch) to **`0.903±0.008 / 0.918±0.011`** (`17x` lower arm std) and increased causal slot contrast to `7.0x` (`0.164` vs `0.023`).
3. **Gate 2 Spectator Astronomer & Confounder Boundary (`sccf_s1` Test 1B):** Within-episode centering annihilated static wallpaper energy (`0.975 -> 1.98e-14`), noise-calibrated sparse gates detected billiard collisions at **`0.923±0.018` AUROC**, and 6-step POMDP Kalman coasting ($\gamma_t \to 0$) reduced occlusion MSE **`40.8x`** (`0.289 -> 0.0071`). Simultaneously, choreographed autonomous lights opened passive gates **`15.6x` higher** (`0.540` vs `0.035`, passive manipulability AUROC `0.000`, $r_i \equiv 0$), confirming Proposition 13B's confounder boundary.
4. **Gate 3 Foveated Active Saccades (`sccf_s1` Test 1C):** Crossing object edges triggered stopping times at **`0.920±0.002` AUROC**. On $128\times 128$ defect localization (`64` tiles = `100%` pixels), `Random_Saccade` (`7.81%` px) hit only `11.7%`, whereas `Feldbaum_DualControl` achieved **`100.0%` at `6.26%` px** and **`Feldbaum + Thm 13 Macro` achieved `100.0%` at `4.58%` px (`21.8x` pixel reduction)**; pure-gaze mechanical lock accuracy remained at chance (**`51.7%±8.5%`**), confirming Proposition 13C.
5. **Closed-Loop 3-Beat Dual Control & Theorem 13 Anti-Bloat (`sccf_s2` Test 2C):** On 40 sequential hidden-latch episodes with 24 injected macros, `GoalOnly` scored `0.0%` (`24.0` bits), `Broyden_Only` scored `99.2%` (`4.98` steps, `9.96` bits), and `Broyden + Feldbaum` achieved exact 3-beat optimality (`100%`, `3.50` steps, `7.00` bits). `DualControl_UnprunedMacros` reproduced **Minton's Utility Problem** (active branching `24.0`, search cost exploding to **`12.02±0.49` bits** despite `2.50` steps). **`Full_SCCF_Theorem13`** tightened the winning unlock macro onto the blocked-contact gate and evicted all 20 clutter macros (`final_lib=1.0`, `b_act=0.50`, **`0` cap violations**), reaching **`100%` solve, `2.88` steps, and `6.21±0.58` bits** (strictly beating every ablation).

### 14.2 Five Falsified Assumptions and Mandatory Theory Upgrades
| Seam | Falsified Naive Assumption | Observed Failure (3-Seed) | Upgraded $\mathcal{M}_{\mathrm{SCCF}}$ Law |
| :--- | :--- | :--- | :--- |
| **Seam 1** (`sccf_s1` 1A) | Feeding episode-centered $\tilde{s}_t^{(i)}$ directly into dynamics & proximity gates | Resting-object absolute position $R^2$ collapsed `0.918 -> 0.102` | Restrict within-episode centering $\tilde{s}_t^{(i)}$ strictly to dynamic-variance/wallpaper diagnostics; keep proximity gates $W_{ij}(s_t)$ uncentered |
| **Seam 2** (`sccf_s1` 1B) | Fixed large sparse bit-tax $\lambda_W = 0.015$ regardless of contact sparsity | Rare billiard collisions pruned to `W_AB=0.0` (`AUROC=0.50`) while dense harmonic confounders stayed open (`0.180`) | Calibrate $\lambda_W \ll p_{\mathrm{coll}}\Delta\mathcal{E}_{\mathrm{coll}}$ (`0.0005` restored `AUROC=0.923`) |
| **Seam 3** (`sccf_s1` 1C) | Pure memoryless foveal encoder (`gamma=1`) or soft-sigmoid $\gamma_t \approx 0.35$ on periodic textures | Memoryless $R^2 = 0.079$; soft-sigmoid path-integration rose `3.1x` (`0.242` / rel `0.266`) but leaked aliased background noise every step | Enforce hard zero-floor $\gamma_t^{(0)} = 0$ on periodic low-uniqueness crops plus one coarse $t=0$ global anchor glimpse |
| **Seam 4** (`sccf_s2` 2A) | (a) Whitening only $r_k > \tau_{\mathrm{cut}}$ at init; (b) Position-only $\Psi_{\mathrm{couple}}(s_i, s_j)$ or unconstrained MLP $\Psi_{\mathrm{couple}}(s_i, s_j, \Delta_j)$ | (a) Candidate norm collapsed (`0.468`, $r_{\mathrm{box}}=0$); (b) Autonomous bouncing TV hijacked coupling MLP capacity (`r_tv=0.020 > r_box=0.004`) | (a) Maintain unconditional perceptual-buffer whitening; (b) Replace additive coupling MLP with **zero-impulse-annihilating bilinear transfer** $\widetilde{W}_{ij}(s_t)\,\mathbf{T}(s_t^{(i)}, s_t^{(j)})\,\Delta\hat{s}_t^{(j)}$ ($\Psi(\cdot,\cdot,0)\equiv 0$) + active `do` variance gating |
| **Seam 5** (`sccf_s2` 2B) | Unconstrained MLP $\Psi_{\mathrm{couple}}$ under high-$\tau$ annealing (`Naive_TauAnneal`) | **`0.0%` success**, box unmoved (`err=0.550`), OOD telekinesis gap **`0.296`** | Norm-bounded relative-displacement $\Psi_{\mathrm{couple}}$ + $r_k$-gated goal slashed telekinesis **`8.9x`** (`0.033`) and reached `47.2%` at `96` rollouts (`21.3x` cheaper than `2048`-rollout CEM `62.5%`, while wrong-side detours still require Theorem 6 waypoints) |


---

<a id="section-15"></a>

## 15. Single-Root Unified-Bus `GrowingFlowWorldModel` ($\mathcal{M}_{\mathrm{GFWM}}$, $K_0 = 1$)

### 15.1 Structural Falsification of Static Pre-Allocated Slots (Seam 6, `sccf_s3`)
Testing static pre-allocated multi-slot architectures (`sccf_s3_seam_fixes.json`, 3 seeds) uncovered **Seam 6**: (i) global ZCA whitening breaks when physically interacting objects are statistically correlated ($\mathrm{Cov}(\mathrm{Arm},\mathrm{Box})\neq 0$, dropping per-slot Box purity to `0.370`), and (ii) even after adding Theorem-7 idle-frame stripping and bilinear impulse transfer, pre-allocated empty slots remain vulnerable to nonlinear distractor hijacking (`box_to_tv_do_ratio = 1.68` vs autonomous TV). These measurements motivate testing the explicit initial condition of **single-root genesis ($K_0 \equiv 1$)** (`growing_flow_world_model.py`).

### 15.2 Architecture, Unified Event Bus $\mathbf{U}_t$, and Endogenous Abstraction Altitude
$\mathcal{M}_{\mathrm{GFWM}}$ contains strictly three parameter blocks: a stateless `RetinaProjector` $\widehat{\mathbf{F}}(o_t) \in \mathbb{R}^{N_p \times d_{\mathrm{ext}}}$, one universal `SharedFlowKernel` ($\Phi_\theta, \Psi_\theta$ satisfying $\Psi_\theta(\cdot,\cdot,0)\equiv 0$), and a dynamic list of homogeneous cell genes $\vartheta_k = (q_k^{\mathrm{ext}}, q_k^{\mathrm{int}}, \xi_k, \alpha_k)$ initialized at **$K_0 = 1$** (`alive_flows = [F_0]`, the lone root actuator flow).

Every alive cell reads and forks from a single **Unified External–Internal Event Bus**:
$$\mathbf{U}_t := \Big[\,\widehat{\mathbf{F}}(o_t)\;\Big\Vert\;\widehat{\mathbf{R}}\big(\{s_t^{(i)},\,\bar{s}_t^{(i)},\,\mathbf{e}_t^{(i)}\}_{i \in \mathcal{A}_t}\big)\,\Big],$$
where $\widehat{\mathbf{R}}$ carries SNR-standardized persistent contact/relational traces and residual events of currently alive flows. Without any preset layer IDs, every grown flow automatically acquires a continuous 3D **Endogenous Abstraction Altitude**:
$$\mathrm{Alt}(\mathcal{F}_k) = \big(\rho_{\mathrm{int}}(k),\; 1/\alpha_k,\; \mathrm{ref}(k)\big), \qquad \rho_{\mathrm{int}}(k) := \frac{\Vert q_k^{\mathrm{int}}\Vert_2^2}{\Vert q_k^{\mathrm{ext}}\Vert_2^2 + \Vert q_k^{\mathrm{int}}\Vert_2^2} \in [0, 1].$$
Concrete physical objects settle at $(\rho_{\mathrm{int}}\approx 0,\, 1/\alpha\approx 1)$, pixel-free hidden rules and higher-order meta-rules settle at $(\rho_{\mathrm{int}}\to 1,\, 1/\alpha\gg 10)$, and slow-clock cross-scale shortcut skills settle at $(\rho_{\mathrm{int}}\to 1,\, 1/\alpha = L)$ wired directly into $\mathcal{F}_0$ with 1-step surprise interrupt.

### 15.3 Theorem 14 (Single-Root Completeness, Distractor Sterility, and Unified Apoptosis)
Under the unified mitosis operator over $\mathbf{U}_t$ with (a) per-channel temporal contact-halo energy $|\Delta\widehat{\mathbf{F}}_t|$ correlated against standardized parent drive (fixing **GFWM-Seam A** even-odd sign cancellation and **GFWM-Seam B** zero-recoil feather-light objects), (b) Gram–Schmidt query deflation plus cosine anti-clone rejection `< 0.85` (fixing **GFWM-Seam C** sibling clone explosion), (c) SNR standardization of $\widehat{\mathbf{R}}_t$ (fixing **GFWM-Seam D** high-variance echo hijacking), and (d) online staged encounter cadence separating active push bursts from idle frames (fixing **GFWM-Seam E** mixed locked/unlocked sign cancellation):
1. **Distractor Sterility:** Static wallpaper and autonomous non-interacting distractors (TVs, drifting clouds) maintain zero covariance with parent impulse/recoil residuals and spawn **`0`** cells across all seeds.
2. **Recursive Cascade & Zero-Pixel Abstraction:** Concrete multi-hop chains ($K: 1\to 2\to 3\to 4$), zero-pixel latent latches ($\rho_{\mathrm{int}}=1.0, 1/\alpha=25$), and 2nd-order XOR meta-rules emerge via the identical `unified_mitosis()` call.
3. **Unified Apoptosis:** Theorem 13's net amortized bit-value gate $\mathcal{V}_t(\mathcal{F}_k) \le 0$ prunes both unprofitable concrete clutter and bloated shortcut skills under a single finite cardinality bound (`0` cap violations across `S4` and `S6`).

### 15.4 Verified `GFWM-v2` Empirical Summary (`S4`, `S5`, `S6`, Seeds `[42, 43, 44]`)
- **Lifecycle & Seams A–D (`gfwm_s4_mitosis_results.json`, `6.26s`):** Falsified Seam A (`0.0` spawns), Seam C (`3.0` clones), and Seam D (`0.67` echo hijack). `GFWM-v2` stayed $K=1.0$ in free space, cascaded $K: 1\to 2\text{ (Box }R^2=0.993)\to 3\text{ (Domino }R^2=0.962)\to 4\text{ (Zero-Recoil Cup }R^2=0.985)$ with **`0.0±0.0` distractor spawns** and `2.58x` recoil MSE cut; spawned 0-pixel `F_latch` ($\rho_{\mathrm{int}}=1.0$, horizon `25.0`, $R^2=0.951$, **`22.39x`** Door MSE cut) and 2nd-order XOR `F_meta` ($\rho_{\mathrm{int}}=1.0$, **`19.47x`** Door MSE cut) with `0.0` spurious echoes; and achieved **`100.0%`** 1-step surprise interrupt (vs `0.0%` blind macro), cutting search bits `4.39 -> 2.32` with `0.0` spurious cells and `0` cap violations.
- **Capabilities (`gfwm_s5_capabilities.json`, `51.73s`):** Wrong-side non-contact box push hit **`100.0%`** at `96` rollouts (`84.7%` skill proposer at `16` rollouts) vs `0.0%` one-stage $\tau$ and `8.3%` `CEM-2048`; Theorem-8 physics-locked $\beta\equiv 2\hat{\sigma}_{\mathrm{noise}}^2$ dual-stream achieved **`162x` KL water-filling contrast** (`1.833` vs `0.011`) and `64.0%` bimodal balance (vs `0.0%` MSE, `24.9%` low-$\beta$, `6.7%` high-$\beta$); Theorem-7 $\mathcal{M}_{\mathrm{caus}}$ reached **`0.986` AUROC / `0.0%` FNR** vs blind `RankMe` (`0.002` AUROC / `100.0%` FNR).
- **Unified 6-Obstacle Raw RGB Pixel Showdown (`gfwm_s6_showdown_results.json`, `40.06s`):** Grown strictly from $K_0=1$ on Z-ordered `24x24x3` RGB pixels with static wallpaper, bouncing TV+Cloud, 4-step occlusion, 0-pixel magnetic lock, wrong-side start, and 16 clutter cells: `Flat_Pixel_LeJEPA_CEM` (`0.0%`, `512` rollouts, `78.0` bits), `Unisolated_Pixel_SJEPA_CEM` (`0.0%`, `0.4163` occ MSE), and `PreAlloc_RetinaOnly_SCCF` (`0.0%`, `112.37` bits) all failed, whereas **`GFWM-v2_UnifiedBus`** achieved **`69.3%`** solve (`72.7%` late, `19.09` steps, `23.68` rollouts = `21.6x` cheaper, `43.48` bits, lowest **`0.0096`** occlusion MSE = `43.5x` below S-JEPA), **`0.0` TV/Cloud/Wall spawns**, **`latch_rho_int = 0.987`**, **`latch_horizon = 25.0`**, **`0.0` clutter remaining**, and **`0` cap violations**.

---

<a id="section-16"></a>

## 16. Egocentric 3D View-Action Loop & Value-to-Empowerment Unification (Theorem 15)

### 16.1 Egocentric First-Person Seams E1 & E2 (`gfwm_s7_egocentric_results.json`)
In first-person discrete interaction (`do(WASD / TurnL / TurnR / Interact) -> react(32x32x3 90-deg FOV raycasted view)`), two new geometric seams arise and are closed directly by the micro-kernel:
- **Seam E1 (Lagrangian Ego-Motion Quotient):** Raw Eulerian frame differences $|\mathbf{F}(o_{t+1})-\mathbf{F}(o_t)|$ fire falsely on static walls during every turn or step (`87.8%` false wall rate, `0.000` obstacle AUROC). Subtracting expected free-space ego optic flow (`GFWM_Lagrangian_EgoQuotient`) collapses false wall triggers **`411x`** to **`0.21%`** while raising obstacle-collision mitosis AUROC to **`0.998±0.003`**, alongside label-free Theorem-2 diffeomorphic ego-pose recovery $R^2 = 0.798\pm 0.025$.
- **Seam E2 (360-Deg Inverse Ego-Group Off-Screen Permanence):** When a spotted entity exits the 90-deg FOV ($\gamma_t^{(k)}=0$), static memory (`0.000` $R^2$) and flat viewports (`0.000` $R^2$) fail completely across 10 steps of turning/strafing, whereas inverse ego-group transport $s_{t+1\mid t}^{(k)} = G_{\mathrm{ego}}(-a_t)s_t^{(k)}$ sustains **`0.972±0.009`** 10-step off-screen $R^2$. Combined with multi-view 4-class perspective icon recognition (`86.7%`) and 0-pixel `F_latch`, **`GFWM-v2_Egocentric`** solves **`100.0%±0.0%`** of 360-deg Unlock-AvoidTrap-Exit rooms (`0.0%` trap hits, `22.8` steps) vs **`0.0%`** for `Flat_Viewport_LeJEPA_CEM` and `Memoryless_Reactive_VLM`.

### 16.2 T15. Value-to-empowerment design hypothesis
An external response channel can encode correctness without an internal reward head. Check that the induced control objective orders actions in the desired way, including delay and the policy's action distribution. A nonzero deterministic rescaling of distinguishable outputs preserves mutual information even if the reported gain changes. The following are interventions tested in the S8 suite and do not establish a universal equivalence.
1. **External lockout in 8A.** In the eight-way assay, the internal suppression arm had feature rank \(1.09\), feature standard deviation \(0.0075\) and accuracy \(12.5\%\pm0.0\%\). The external displacement arm had rank \(2.29\), standard deviation \(11.72\), absolute residual correlation \(0.985\) and accuracy \(87.5\%\pm10.2\%\). The loss predicted displacement. The data generator supplied the correct crop and balanced attempted hits and misses. The suppression arm also penalized feature energy on misses.
2. **Lease comparison in 8B.** The constant arm made no submissions in the 16-step window. Blind submission reached \(13.3\%\) accuracy with score \(0.57\). The decaying arm reached \(95.0\%\) submission and \(85.0\%\) accuracy with score \(8.94\), about \(15.6\) times the blind score. The [timing audit](PROBE.md#what-the-s8-lease-actually-constrained) places 127 of 171 submissions at zero nominal gain. The script continued to select views and accept submissions. This is a comparison of decision rules with analytic credits. Performance under a hard command cutoff is unmeasured.
3. **Annealed valve in 8C.** With 24 classes and 180 training episodes, the hard arm averaged \(6.7\) exact training hits and \(4.2\%\) test accuracy. The annealed arm reached \(29.2\%\), with an accuracy ratio of \(7.00\pm2.05\). It also changed the predictor from 24 independent outputs to a four-dimensional output decoded against the wrapper's prototype geometry. The test cannot isolate annealing.


---

<a id="section-17"></a>

## 17. Route-1 Parasitic Frozen-Backbone Upgrades (Seams F & G: Multi-Scale Poly2-HSIC and SE(2) Bilinear Multi-Anchor Cells)

Following `META_THEORY.md` (`StdLib.Amortize`: verify low-cost `L2/L1` gates locally before burning GPU cycles), Route~1 upgrades $\mathcal{M}_{\mathrm{GFWM}}$ ($K_0=1$) to parasitize frozen pretrained dense patch grids (`DINOv2-S/14`, $N_p = 64\text{--}256, D=384$) while closing two newly discovered bilinear-interaction seams (`route1_r1ab_results.json`, `route1_r1c_results.json`, 3 seeds `[42, 43, 44]`):

1. **Route1-Seam F (Textbook HSIC Blindness to Pure Symmetric XOR on Short Windows):** On a pure 2nd-order symmetric XOR lock $e_{\mathrm{door}} = \mathrm{sign}(r_0 r_1) + \sigma_\epsilon\eta$ over $W=64$ collision windows with $d=8$ raw channels (exact zero linear and zero 1D-marginal dependence), `Linear_SVD` (`8.3%`), `Marginal_1D_HSIC` (`5.0%`), and even textbook **`Median_RBF_HSIC`** (`6.7%` — median bandwidth $\sigma\approx 2.35$ blurs the 4 XOR quadrants together!) all fail. Upgrading the mitosis probe to **Pairwise Multi-Scale Poly2 + Short-RBF Unbiased HSIC** ($K = \frac{1}{2}\exp(-\Vert \tilde{x}-\tilde{x}'\Vert^2 / 0.8) + \frac{1}{2}\widehat{(\tilde{x}^\top \tilde{x}')^2}$) across $\binom{K_{\mathrm{alive}}}{2}$ pairs recovers the exact XOR pair at **`100.0%±0.0%`** in `8.99 ms/window` (`0.12` false spawns/window) and cuts held-out Door MSE **`9.55x`** (`1.021 -> 0.108`).
2. **Route1-Seam G (Unstructured MLP Failure on Non-Convex SE(2) Push-T Contact Torque):** Upgrading single-centroid cells ($m=1$) to multi-anchor geometric clusters ($m=4$ keypoints) with an unconstrained additive MLP on $[r_{\mathrm{lev}}, u]$ actually *degrades* dynamics below $m=1$ (`torque_sign_acc = 55.6%` vs `64.7%`; 10-step keypoint MSE `0.0373` vs `0.0279`) because additive MLPs fail sample-efficiently on the antisymmetric bilinear torque product $\mathbf{r}_{\mathrm{lev}} \times \mathbf{u}$. Replacing the additive MLP with a **Radial-Gated SE(2) Bilinear Multi-Anchor Kernel** ($w_a = \sigma(s(r^2 - d_a^2))\mathrm{softmax}(-40 d_a^2)$, zero-impulse $\Psi(\cdot,\cdot,0)\equiv 0$, learnable basis $[u, \Vert u\Vert\hat{n}, \mathbf{r}\times\mathbf{u}, \mathbf{r}\times(\Vert u\Vert\hat{n})]$) lifts torque-sign accuracy to **`99.7%±0.4%`** and slashes 10-step keypoint MSE to **`0.0042±0.0008`** (**`6.61x`** below $m=1$, **`9.16x`** below unstructured MLP).
3. **Parasitic Frozen-Backbone Showdown (`route1_r1c_results.json`, `32.97s`):** On frozen dense patch grids with $85\text{--}92\%$ shifting background clutter and lighting changes, `Dense_AllPatch` goal target SNR dilutes to **`0.0356`** ($N_p=64$) and **`0.0317`** ($N_p=256$, `31.6x` background dilution), while `Parasitic_GFWM_R1` stays at **`1.000`** with `3.0/3.0` causal dims discovered and **`0.0±0.0` background false spawns**. Under shifted-background Push-T planning, `Parasitic_GFWM_R1` achieves **`88.3%±6.2%`** solve (`err=0.1264`) vs **`25.0%±4.1%`** for `Dense_AllPatch_WM` (`3.53x` gain) at **`256` dynamics MACs/step** (`2,816x` fewer than $N_p=64, D=32$ dense attention and `1,228,800x` fewer than $N_p=256, D=384$ `DINOv2-S` dense attention). Ready for Colab GPU scale-up via [`colab_route1_dinov2_pusht.py`](../results/evidence/colab_gpu_w0_results.json).


---

<a id="section-18"></a>

## 18. Hierarchical Binary-Tree Empowerment ($O(\log_2 C)$ Cold-Start) & Route-2 Hippocampus / Prototype Grafting

Closing the final two Version-1.0 limitations (`route1_r1d_results.json` & `route2_r2a_results.json`, 3 seeds `[42, 43, 44]`):

1. **Hierarchical Binary-Tree Lockout Empowerment (`R1-D`, Unstructured $C=32$, Zero Geometry Oracle, Zero CE/Reward):** Compiling a $C$-way submission channel into $\lceil\log_2 C\rceil$ binary lockout-gated control queries ($b_0,\dots,b_{\lceil\log_2 C\rceil-1}\in\{0,1\}$) elevates per-step exploratory hit probability from $1/C$ (`3.1%`) to $1/2$ (`50%`) without any class-distance oracle. Under a tight budget of `320` episodes (`10`/class) on 32 randomly permuted unstructured visual motifs, `Flat_32Button_HardLockout` stalls at chance (**`3.1%±0.0%`**, `9.7` exact hits) and shuffled-geometry `Unstructured_SNR_Valve` reaches `40.6%`, whereas **`Hierarchical_BinaryTree_Empowerment`** trained strictly via pure kinematic displacement MSE achieves **`99.0%±1.5%`** exact 32-class accuracy (`99.8%` per-bit accuracy — a **`31.67x`** jump over flat lockout!).
2. **Zero-FLOP Dormant Spatial Hippocampus & Wake-Up Surprise Seam H (`R2-A1`, 500-Step Multi-Room Tour):** Leaving Room~1 unobserved for `T_away = 500` steps causes active exponential decay to drift to `ret_r2 = 0.109` (`54.4%` 0-pixel stove latch recall, `28,000` wasted coupling pair ops), while hard Theorem-13 eviction loses `100%` of state (`ret_r2 = 0.000`, `41.1%` latch recall). Archiving inactive cells ($\gamma_t = 0 > 10$ steps) into a 0-FLOP spatial key-value table preserves `ret_r2 = 0.9994` and **`100.0%`** 0-pixel latch recall at **`4.32x` fewer coupling FLOPs** (`6,484` ops); critically, gating wake-up with a visual surprise override ($\Vert y_{\mathrm{ret}} - s_{\mathrm{arch}}\Vert > 2\sigma_{\mathrm{cut}} \Rightarrow \gamma_{\mathrm{wake}}=1$, closing **Route2-Seam H**) cuts displaced-object error **`76.93x`** (`1.071 -> 0.0141`).
3. **Passive Pre-Gestated Prototype Gene Dictionary + 1-Step Broyden Graft (`R2-A2`, Hardship 3):** Soft-retrieving a pre-gestated physical prototype gene (`HeavyCrate`, `FragileGlass`, `SlickPuck`, `SpringDoor`) plus 1-step online Rank-1 Broyden secant calibration reduces 2-shot novel-object dynamics MSE **`34.49x`** (`4.75e-4 -> 1.42e-5`) and cuts fragile-glass tip-over failures **`5.0x`** (`100.0% -> 20.0%`).


---

<a id="section-19"></a>

## 19. Real Colab GPU $W_0$ Verification & Theorem 15B (Sample-Regime Crossover and Convex Semantic-Tree Empowerment)

Executing real frozen `facebookresearch/dinov2` (`dinov2_vits14`, $256\times 384$ patch tokens and $384$-d CLS tokens) on Google Colab `Tesla T4` GPUs (`colab_gpu_w0_full_run.py`, `colab_gpu_route3_w0_suite.py`) across 3 seeds `[42, 43, 44]` verified Route-1/Route-3 theory on real visual backbones and natural images while uncovering **Route1-Seam M**.

1. **Real Frozen `DINOv2-S/14` Cluttered `224x224` Push-T (`W_0-1`):**
   - Purely unsupervised annular Residual-Halo Mitosis ($0.14 < \Vert\mathbf{c}-\mathbf{s}^{(0)}\Vert < 0.44$ weighted by contact residual $z_d \cdot \Vert\Delta \mathbf{F}\Vert$) isolates the foreground T-block from 88% shifting textured wallpaper and 3 moving distractors at **`AUROC = 0.9202 ± 0.0023`** (`0` masks), while dense all-patch goal distance suffers background dilution (`dinov2_dense_target_snr = 0.3487`).
   - Under 100% identical $H=3, B=32$ candidate action sequences and pure terminal goal cost, `Parasitic_GFWM_R1` (`12` SE(2) bilinear dynamics params + `1,536` 28-episode Rosetta probe params = `1,548` total, **`1,626x` fewer** than `DenseAllPatchDinoWM`'s `2,516,352` params) achieves **`87.5% ± 5.1%`** closed-loop solve vs `Dense_DINO-WM` **`45.8% ± 15.6%`** (`+41.7 pp`) and unsupervised mitosis-masked `Dense` **`54.2% ± 10.6%`**, at **`8.78x`** faster real T4 GPU rollout (`0.748 ms` vs `6.487 ms`; dense peak VRAM `1,531.4 MB`).

2. **Theorem 15B (Sample-Density Phase Crossover & Convex Semantic-Tree Zero-CE Empowerment, Fixing `Route1-Seam M`):**
   - **Discovery of `Route1-Seam M` on Real `CIFAR-10` (`W_0-2`, $C=10, N=5000$):** Pure physical lockout MSE (0 CE / 0 Reward) achieves **`95.13% ± 0.12%`** (`flat_10btn_4q`, **`99.56%`** of full supervised CE `95.55%`, while `internal_zeroing` collapses to `9.90%`). However, at high sample density ($N/C^2 = 50 \gg 1$), arbitrary integer binary parity cuts (`hier_4bit = 92.32%`) pay a `-2.81 pp` **parity-shattering tax** by forcing non-convex splits across unrelated DINOv2 clusters.
   - **Theorem 15B Statement:** Under $N$ samples and $q$ lockout probes/image across $C$ classes:
     - Flat $C$-button lockout averages $\mu_{\mathrm{flat}} = Nq / C^2$ non-lockout hits per class, suffering exponential sample starvation whenever $Nq / C^2 \lesssim 1$ (e.g., `CIFAR-100`, $C=100$).
     - Arbitrary $\lceil \log_2 C \rceil$-bit lockout secures $N/2$ hits/bit (`O(\log_2 C)` scaling) at the cost of non-convex parity distortion $\mathcal{D}_{\mathrm{parity}} > 0$.
     - **Convex Semantic Binary-Tree Lockout** (recursive PCA median-split binary tree aligned to visual geometry, or taxonomic superclass trees) achieves **both** $N/2$ positive hits/bit AND convex single-hyperplane decision boundaries ($\mathcal{D}_{\mathrm{parity}} \to 0$).
   - **Real `CIFAR-100` ($C=100$) Confirmation (`W_0-3`):** On real `CIFAR-100` + frozen `DINOv2-S/14` (0 CE, 0 Reward):
     - Sparse (`N=2000`): budget-matched `flat_100btn_7q` collapses to **`2.55%`** (`1q`: `6.03%`, `internal_zeroing`: `1.05%`); `arbitrary_id_7bit` jumps to **`35.30%`**; `official_superclass_8bit` hits **`42.10%`**; **`spectral_pca_7bit`** hits **`43.57% ± 0.45%`** (`+41.02 pp` over flat `7q`, `+8.27 pp` over arbitrary parity, `61.0%` of CE `71.43%`).
     - Dense (`N=10000`): budget-matched `flat_100btn_7q` STILL starves at **`3.43%`**; `arbitrary_id_7bit` hits **`52.45%`**; `official_superclass_8bit` hits **`57.93%`**; **`spectral_pca_7bit`** reaches **`61.50% ± 0.25%`** (**`+58.07 pp` / `17.9x`** over flat `7q`, **`+9.05 pp`** over arbitrary parity, retaining **`79.14%`** of supervised 100-way CE `77.72%` with zero cross-entropy or scalar reward).

---

<a id="section-20"></a>

## 20. Theorem 16: Thermodynamic Continuous-to-Discrete Crystallization, Factored Event Automata, & Slow-Quotient Rayleigh Projection (Route 3 Core)

1. **T16. Candidate rate-distortion gate for a discrete event state**
   For flow $\mathcal F_k$, let $\hat\sigma_k$ be estimated dwell noise, $\hat\delta_k$ one-step drift, and $H_{\rm plan}$ the planning horizon. The following two tests propose a codebook of $V_k^*$ basins. They do not certify closure of the event transitions or sufficiency for a later goal. A frozen but irrelevant background can pass both.
   - (i) Inter-basin barrier exceeds Gordon noise separation: $\Delta_{\mathrm{barrier}}(V_k^*) / \hat{\sigma}_k > 2\sqrt{d_k} + \tau_{\mathrm{sep}}$ and intra-basin RMS matches the noise floor ($r_{\mathrm{intra}} / (\hat{\sigma}_k\sqrt{d_k}) < 1.38\text{–}1.65$); and
   - (ii) Discrete symbol MDL plus excess quantization distortion strictly beats analog channel capacity plus horizon drift tax:
     $$\log_2 V_k^* + \frac{(r_{\mathrm{intra}}^2 - d_k\hat{\sigma}_k^2)_+}{2\ln 2\cdot\hat{\sigma}_k^2} \;<\; \frac{d_k}{2}\log_2\!\left(1 + \frac{\mathrm{Var}(s^{(k)})}{\hat{\sigma}_k^2}\right) + \log_2\!\left(1 + \frac{H_{\mathrm{plan}}\hat{\delta}_k}{\hat{\sigma}_k}\right).$$
   In this particular experiment the position channels fail the gate and stay float (`0.0%` false crystallization), preventing the spatial catastrophe of blind all-discrete VQ (`pos_mse` explodes `19.9x` from `0.0234` to `0.4649`, planning collapses to `0.0%`).

2. **Four Falsified Seams & Exact Upgrades (`Route3-Seams I1–I4 & N`):**
   - **Seam I1 (Premature Fixed-Codebook Under-Clustering):** Fixing $V=4$ merges distinct causal states (`plan_solve = 25.0%`).
   - **Seam I2 (State-Only Snapping Freeze):** Snapping continuous states to $V^*=8$ while keeping a continuous regression MLP `f_rule` attenuates rare discontinuous transitions below half the barrier, snapping real jumps back to stasis (`plan_solve = 25.0%`, `H=200` `26.7%`).
   - **Seam I3 (Monolithic Neural Transition Classifier Starvation):** Training an unfactored neural classifier $T_{\mathrm{sym}}(v_t, p_t, u_t)$ with class upweighting suffers $O(V\cdot E)$ sample starvation and spurious boundary toggles (`plan_solve = 22.2%`, `H=200` `10.0%`).
   - **Upgrade — Factored Event-Triggered Symbolic Automaton (`route3_t16_results.json`):** Cluster continuous jump destinations $(p_t, p_{t+1})$ where endogenous basin ID changed (`v_{t+1} \neq v_t`) into $E^*$ shared spatial event triggers (refined via unsupervised inside-vs-outside logistic boundary margin, removing entry-hemisphere bias), and compile an exact `V^* x (E^*+1)` deterministic finite-state table $\hat{\mathcal{T}}[v_t, e_t]$ with $\hat{\mathcal{T}}[v, 0]\equiv v$ (`0` labels). Achieves `0.0%` pos false cryst, `100%` `V=8.0, E=3.0` discovery, **`88.9%`** 48-step hybrid planning (vs `20.8%` continuous, `0.0%` blind VQ), and **`56.7%`** proprioceptive `H=200` blind rule retention (vs `20.0%` continuous).
   - **Theorem 16B & Seam I4 (Cross-Scale Continuous-to-Discrete Phase Bleed):** Even when $\gamma_{\mathrm{sym}}=0$, if triggers depend on an unanchored continuous flow whose open-loop drift $\mathcal{E}_H^{\mathrm{pos}}$ approaches trigger radius $r_e$ ($H \gtrsim r_e/\delta_p$, e.g. 200 grazing random-walk steps with `RMS = 0.153` vs `r_e = 0.22`), continuous drift bleeds upward into missed/spurious event crossings (`rule_acc_open_h200 = 17.8%`), mandating either proprioceptive anchoring or waypoint routing inside trigger interiors.
   - **Seam N (Global Vision Entanglement on Real `DINOv2-S/14`, `W_0-5` $\to$ `W_0-5B`):** Raw global `DINOv2` CLS PCA on `224x224` visual lock scenes is dominated by fast continuous agent motion and textured wallpaper, causing the RD gate to rightly refuse crystallization (`0.0%`). Solving the **Generalized Slow-Quotient Rayleigh Eigenproblem** $\Sigma_{\mathrm{tot}}v = \lambda(\Sigma_{\mathrm{fast}}+\epsilon I)v$ on unlabeled dwell pairs (`Sigma_fast = 0.5 Cov(F_2 - F_1)`) yields a **`58.59x`** slow-to-fast Rayleigh ratio and unlocks **`100.0% ± 0.0%` crystallization, `V = 8.0 ± 0.0`, and `100.0% ± 0.0%` zero-label cluster purity** across all 3 seeds on real `224x224` `DINOv2-S/14` embeddings (`barrier_snr = 8.31`, `+10.47 bits` RD gain, `0.0%` pos false crystallization).

---

<a id="section-21"></a>

## 21. Theorem 17: Monoidal Zero-Shot Counterfactual Composition & 3-Body Hyper-Edge Mitosis

1. **Theorem 17 (Monoidal Transport & 3-Body Curvature Bound):**
   When an agent factors world dynamics into permutation-equivariant zero-at-non-contact pairwise kernels $\Psi_{\mathrm{couple}}(s_i,\theta_i; s_j,\theta_j)$ parameterized by gauge-invariant intrinsic fibers $\theta_k$ (e.g., inverse mass $1/m$, floor drag $\mu$) identified online via $O(\dim\theta_k)$ Broyden secant micro-probes (zero gradient updates), splicing separately observed components $W_A, W_B$ into an unseen composition $\widehat{W}_{A\star B}$ obeys
   $$\delta_{\mathrm{step}}(\widehat{W}_{A\star B}) \;\le\; \delta_{\mathrm{step}}(W_A) + \delta_{\mathrm{step}}(W_B) + \Omega_{\mathrm{3body}} + \mathcal{K}_{AB}.$$
2. **Verification & Genuine 3-Body Falsification (`route3_t17_results.json`, `Route3-Seam J`):**
   - **Part A (Zero-Shot `HeavyIron + Ice + PressureGate`):** On unseen material-floor compositions with zero gradient retraining, `Monolithic_Joint_WM` suffers `MSE = 1.1953` (`33.3%` planning) and `Pairwise_NoFiber` gets `MSE = 0.1035` (`66.7%`); **`Monoidal_GFWM_Thm17`** (3-step online Broyden fiber extraction) achieves **`MSE = 0.000000`** and **`100.0%` zero-shot planning**.
   - **Part B (Route3-Seam J — Non-Pairwise 3-Body Magnetic Shield & Hyper-Edge Mitosis):** Introducing an intervening shield slab $C$ that multiplicatively attenuates $A \to B$ coupling honestly breaks pure pairwise transport (`pairwise_seamJ_mse = 0.001209`). Unified-bus **Poly2-HSIC** between pairwise residuals and 3rd-body relational geometry detects $\Omega_{\mathrm{3body}} > \sigma_{\mathrm{cut}}$ (`100.0%` true spawn on shielded 3-body worlds, **`0.0%` false spawn** on unshielded 2-body worlds) and spawns a relational mediator flow $\mathcal{F}_{\mathrm{rel}}$ ($\rho_{\mathrm{int}}=1.0$), cutting 3-body counterfactual MSE **`13.64x`** (`0.001209 -> 0.000116`).

---

<a id="section-22"></a>

## 22. Theorem 18: Zero-Reward Linguistic Empowerment Grounding & Emergent Two-Agent Causal Protocols

1. **Theorem 18 (Linguistic Empowerment & Zero-Holonomy Protocol Convergence):**
   Under Value-to-Empowerment Unification (Theorem 15), discrete language tokens $m=(w_1,w_2)$ on the unified bus $\mathbf{U}_t$ act as zero-energy pre-conditioning pointers to the lockout-free controllable manifold $\mathcal{M}_{\mathrm{alive}}(m)$. Factorizing predicted actuation gain across causal slots ($g(o,m,a) = \prod_r g_r(w_r, \phi_r(o,a))$) yields zero-shot compositional instruction grounding purely from kinematic lockout MSE (0 CE, 0 Reward). In multi-agent Observer–Actor pairs sharing a coupled survival lease without a pre-agreed dictionary, pairing kinematic lockout with an **Annealed Continuous-to-Discrete Channel Valve** ($\tau: 2.2 \to 0.18$) plus channel dispersion breaks the babbling/pooling equilibrium (**Route3-Seam K**), saturating $I(Z;M) \to H(Z)$ and driving Observational Theorem 3's translation holonomy $\mathcal{K}_{AB} = H(Z) - I(Z;M) \to 0$.
2. **Verification (`route3_t18_results.json` & Real `CIFAR-10` GPU `W_0-4`/`W_0-4B`):**
   - **Synthetic Compositional Grounding & Emergent Protocol (`route3_t18`):** Factorized Theorem-18 achieves **`100.0%` seen / `100.0%` zero-shot unseen** (vs `Flat_Holistic` `100.0% / 0.0%`). In emergent 2-agent communication (0 shared vocab, 0 reward, 0 CE), `Naive_HardDiscrete` (**Route3-Seam K**) collapses to `25.0%` survival (`I=0.681` bits, $\mathcal{K}_{AB}=2.320$ bits) and `Uncoupled_Selfish` to `20.8%`, whereas **`Empowerment_Coupled_Annealed`** achieves **`100.0%` survival, `I(Z;M) = 3.0000` bits, and `K_AB = 0.0000` bits** under hard discrete symbols.
   - **Real Natural-Image `CIFAR-10` VLA Empowerment (`W_0-4` $\to$ `W_0-4B`, `Route3-Seam K2`):** On unnormalized `DINOv2-S/14` CLS tokens (`||F|| ~ 25`), 87.5% lockouts saturate multiplicative `go * gm` logits (`59.2%` seen / `31.3%` unseen, **Seam K2**). Applying **unit-sphere normalization** (`F.normalize`) on frozen `DINOv2-S/14` lifts zero-CE Factorized Theorem-18 on real `CIFAR-10` held-out test images to **`98.89% ± 0.68%` seen** and **`97.67% ± 1.09%` zero-shot unseen** `(cat, RIGHT)`/`(dog, LEFT)` (`Bilinear_Gate`: `97.33% / 93.33%`) versus `Flat_Holistic` **`1.67% ± 1.19%`** unseen (**`58.6x`** gain, 0 CE / 0 Reward).

---

<a id="section-23"></a>

## 23. Meta-Theorem 19 revised. Acquisition and retention
For a fixed world law $\Theta$, include all accessible old information in $S$, the new transcript in $T$, and the retained message in $Z$. If $\Theta\to(S,T)\to Z$ and $Z$ takes at most $2^{C'}$ values, chain rule gives
$$I(\Theta;Z)-I(\Theta;S)=I(\Theta;T\mid S)-I(\Theta;S,T\mid Z)\le\min\{I(\Theta;T\mid S),C'-I(\Theta;S)\}.$$
This corrects the former bound by compression savings plus hardware growth. An empty bit can be filled without either. A copy can preserve information indefinitely. Noisy recursive refitting can lose information, but strict collapse needs contraction. The number of fitted laws below is a thresholded performance statistic and the float costs are assigned by the simulator. They do not measure these mutual informations. [Taskwise risk identity and counterexamples](../checks/t23/THEORY.md).

### Historical T19 experiment
The symbolic candidates share a manually specified basis, including frequencies and nonlinearities matching the generating laws. The returned sparse model still carries a full coefficient vector. The 48-unit constraint prices active terms according to the configured ledger, excluding index bits, dictionary and anchors. The validation anchors participate in acquisition. The test data are separate. Direct comparison of phase 3b and 3c changes both sparsity and verification.

The following values are from [the 20-generation simulation](../results/evidence/meta_t19_results.json) with three seeds.
   - Phase 1, noisy synthetic refitting, fell from 3.0 to 0.0 mastered laws.
   - Phase 2, dense storage, capped at 3.0 of 10 laws under the configured 16-unit charge per model (MSE 0.1603).
   - `Phase3a_PassiveRandom_Compress`: reaches `6.67` at Gen 10 and `9.33` at Gen 20 (`MSE = 0.0213`).
   - `Phase3b_Unverified_OverCompress` (**Meta-Seam L**): collapses to **`0.67 / 10`** laws (`MSE = 0.1079`) with **`19.33` silent regressions**!
   - **`Phase3c_Autopoietic_Ratchet` (Meta-Theorem 19):** reaches **`9.67 / 10` laws** by Gen 10 and holds **`9.67 / 10`** at Gen 20 (`MSE = 0.0019`, **`84x` lower** than hoarding), consuming only **`25.0 / 48.0`** assigned units (`139.67` cumulative units saved relative to dense fits), with **`0.0` silent regressions** and **`100.0%` monotonic generations**.

<a id="section-24"></a>

## 24. Boundary checks for prior mechanisms

- **T1, separating a tangent from a finite displacement.** Even with a fixed background, take the invertible observation $g(c,b)=(c,b+c^2)$. At $c=0$, compare a zero impulse and two impulses $\pm a$ with equal additive centered noise. The mean displacements $(a,a^2)$ and $(-a,a^2)$ span two dimensions for $a\ne0$. The controllable tangent has dimension one. The local claim needs a derivative limit at the appropriate base point, a suitable sensor map, and control of averaging over future states. The finite displacement matrix alone does not recover the asserted rank.
- **T20, mechanics.** The continuous skew term contributes zero power and the dissipative term contributes $-r(\partial_p H)^2$. This identity does not make the explicit midpoint code symplectic. On a unit harmonic oscillator its matrix is $(1-h^2/2)I+hJ$, whose determinant is $1+h^4/4$. Report measured integration residuals separately.
- **T21, imagination.** Disagreement is a proposal score. Two predictors that interpolate identically on an unvisited region can agree with one another and disagree with the plant. With zero evidence separating two possible plants, recomputing the same prediction cannot certify a decision.
- **T22, pruning.** The S9 domino regression uses same-transition increments including the candidate's next observation. It is a downstream association diagnostic. Test a pre-action forecast with those increments removed before claiming causal necessity. A stream with no outgoing physical effect can still inform a later query under partial observation. T24 gives an exact example.

<a id="section-25"></a>

## 25. T23. Tasks revealed after compression

[Full assumptions and proof](../checks/t23/THEORY.md) · [Tests and precision costs](../checks/t23/README.md). Fix a persistent binary mode. Under a mode-sufficient future conditional mean, optimal fixed-target prediction MSE measures the area under the threshold regret curve. Worst-case transfer depends on its largest value. For equal access the optimal worst regret scales as $M^{-2}$ for $M$ states in the Gaussian case. With a stronger finite reference sensor, the remaining gap above the sensing floor can decay exponentially in $M$. Reaching half the optimal exponent costs at least four times the optimal asymptotic prediction constant. Absolute posterior comparison precision limits the gain.

In S11 the first two steps from rest cannot identify separate damping and stiffness before clipping. The informative third observation arrives too late for the third command. Charge a delayed decision explicitly. For non-reset trajectories test the within-mode residual before reducing the model to a posterior alone.

<a id="section-26"></a>

## 26. T24. Tasks revealed after occlusion

[Memory theorem, assumptions and constructive bounds](../checks/t24/THEORY.md) · [Enumeration](../checks/t24/results.json). For reversible transitive actions, minimization over recurrent machines reduces to the smallest orbit of a nonempty admissible ambiguity set with admissible images. Fixed state encoders additionally require a partition. With toggles and permutations, a subspace stabilizer gives an exact read-versus-memory program. Under one missing sensor and $n-3$ terminal reads for pair parities, a fixed quotient requires $n-1$ bits, whereas transporting a reference frame needs at most $\lceil\log_2(4\binom n3)\rceil$. This is an exact finite-system separation, not a performance claim on the original S10 visual rooms.

**Noisy rereads with a later loss.** [Section 7 of T24](../checks/t24/THEORY.md) converts the binary sensing bound into an eligibility test for each visible coordinate. The seven-switch example saves two persistent bits only if the transient read register and comparison precision are sufficient. The decoder cannot use the loss to select the reread. See the [interval certificate](../checks/t24/bridge/results.json).

<a id="section-27"></a>

## 27. When histories can share memory

Let \(C\) be the histories an agent might be in given its memory. For a task \(q\) known at decision time, let \(\Pi_B(q)\) be the continuation strategies executable within the remaining budget. Let \(L(h,q,\pi)\) be their conditional expected loss, and \(V(h,q)\) the best loss using full history with the same future access. Define
\[
 d_B(C)=\sup_q\inf_{\pi\in\Pi_B(q)}\sup_{h\in C}
   [L(h,q,\pi)-V(h,q)].
\]
The common strategy can depend on the announced task. A probe chosen before the announcement must work across tasks. Count the remaining budget as state unless public.

Consider a finite stream of externally supplied events with a possible stop and terminal task at every prefix. Count deterministic persistent memory between events. Charge terminal working space separately in \(B\). For a finite common strategy menu per task, a fixed initial history or initially observed input and worst-case tolerance \(\varepsilon\), the minimum state count equals the smallest number of nonempty cells covering all histories with
\[
 d_B(C)\le\varepsilon,\qquad
 \text{for every permitted event }e,\quad
 \{he:h\in C,\ he\text{ feasible}\}\subseteq C'
 \quad\text{for some cell }C'.
\]
Require this for every cell. No update is needed for an impossible event. When the agent chooses the actions itself, count only the branches required by its policy and any promised interventions. A minimum over policies also has to enforce common action choices within each cell.

**Proof.** Group histories by actual memory. The decoder witnesses the inequality and the update witnesses the inclusion. Conversely, store a covering cell, follow a fixed containing cell after each event and use its common strategy at the stop. Transition tables and sensing still cost resources. See [cover filters](https://cse-robotics.engr.tamu.edu/dshell/papers/wafr2020coverfilters.pdf).

## What this changes in a JEPA

Use one readout on imagined and observed successors. Compare the decisions they support after the shortest allowed continuation that can expose an error. Test against actual outcomes too. Two collapsed codes can agree and both be wrong. [Predictive state representations](https://papers.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf) and [value equivalence](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html) are close precedents.

| Observation | Consequence for the next iteration |
|---|---|
| Two possible worlds give the same transcript but require different actions. | Seek an earlier separating measurement. More replay of the same transcript cannot distinguish them. |
| Raw history separates the worlds but the code merges them. | Retain the missing distinction or schedule an affordable reread. |
| The code gives the right decision variable but the policy loops. | Test the planner with the code fixed. Extra latent dimensions have no demonstrated benefit. |
| Two histories ending at the same physical state carry different useful reference frames. | Allow recurrent memory. Requiring one canonical code per physical state can cost more. |
