# Reaching an informative intervention

[Three axioms](../../Meta/META_THEORY.md) · [Motion and action derivatives](TRANSPORT.md)

## What does one bit measure?

Fix a scene, a nominal plan and a direction. Collect these, including any proposal randomization, in \(X\). Flip a fair independent bit \(B\) to choose between two interventions. Let \(Y\) be a specified endpoint measurement. For a deterministic reset and response, in bits,
\[
 I(B;Y\mid X) = \mathbb E_X\,\mathrm{JSD}_{1/2}
  (\delta_{Y_-},\delta_{Y_+}) = \Pr(Y_-\ne Y_+).
\]
At each \(X\) the posterior is the prior when the two atoms coincide and a point mass otherwise. For arbitrary response laws the first equality holds with the two conditional laws in place of the atoms. A single noisy pair cannot estimate this divergence. For scalar endpoints, gaps above \(2\epsilon\) suffice to distinguish the signs under bounded observation noise of magnitude \(\epsilon\) given both laws. We record both exact differences and gaps above \(10^{-4}\). These measure the actuator's effect on a particular outcome. Information about an unknown mechanism \(I(\Theta;Y\mid X,B)\) is a different quantity and can vanish even at perfect sign transmission.

Use \(Y\) equal to the evaluator's object error. With random tie breaking, conditional directional accuracy \(a\) on non-ties and non-tie rate \(q\), total accuracy is \(1/2+q(a-1/2)\). The [previous assay](../results/rotation/ROTATION.md) had 98 exact ties in 144 pairs. A sealed replay shows 97 of them had no pusher-body contact in either branch. All 46 non-ties had contact in at least one branch. This observation motivates a change to the distribution of interventions before fitting another predictor.

**One physical path.** When the acting memory lacks part of the scene, knowing each branch law can leave [the paired disagreement completely unresolved](../../Meta/FINDINGS.md#can-the-actor-tell-whether-a-different-action-would-have-mattered). For a fixed binary endpoint, [a randomized audit of the easier forecast](../../Meta/FINDINGS.md#can-one-reliable-forecast-replace-a-counterfactual-trial) brackets the actual disagreement on the reached starts. This requires no access to the evaluator's hidden state. A branch-specific measurement or a new sensory action must respect the same observation cut and time budget.

## One executed branch and a fixed intervention question

**What can one real command teach?** Axiom I permits a randomized probe at a feasible boundary. II gives one received word and a finite prediction committed before assignment. III prices that word once. Let a fair bit \(B\in\{-1,+1\}\) select between two admissible commands independently of potential outcomes given history \(H\). Write \(\mu_b=E[Y^b\mid H]\), \(m=(\mu_++\mu_-)/2\), \(d=(\mu_+-\mu_-)/2\). Freeze a baseline \(a(H)\) before the draw. With only the observed response, set
\[
 T=B(Y^B-a),\qquad E[T\mid H]=d,\qquad
 E[\|T-d\|^2\mid H]=\|m-a\|^2+\tfrac12\sum_{b=\pm1}\mathrm{tr}\,\mathrm{Cov}(Y^b\mid H).
\]
Substitute \(Y^b=m+bd+\varepsilon_b\) and average over the fair assignment. For deterministic outcomes the only noise in the estimate comes from the baseline error. Reuse exactly the same \(T\) for two predictors \(p,q\) committed before assignment. The expected difference of their squared errors against \(T\) equals the difference against \(d\), since the target variance cancels. If the baseline is the frozen average of the two forecasts, the gradient for the half-difference is also the ordinary selected-branch squared-error gradient. This does not produce two independent training examples. It permits a one-receipt comparison. Keep the joint expectation and the actual reached endpoint as separate questions.

The estimate also applies to an adaptive stream conditional on the information available at each draw. It needs sign overlap, recorded assignment and a valid pre-draw baseline. A deterministic policy supplies no unchosen response. The two forecasts used to define the baseline must stay fixed for the receipt. Do not infer a full response law or a one-pass convergence guarantee. A delayed result needs the stored question, origin and prediction version. Retain a separate model for frozen evaluation.

**A testable assignment choice.** In two matched contexts with a common motor boundary, compare their half-responses \(d_1-d_0\). In a deterministic reset write \(e_i=m_i-a_i\). Each context executes one sign. For fair signs of correlation \(\rho\), subtract the two estimates. The conditional squared error averaged over signs is
\[
 \|e_1\|^2+\|e_0\|^2-2\rho\langle e_1,e_0\rangle .
\]
A common sign minimizes this risk if the error inner product is positive. Antithetic signs win for a negative product. Neither choice needs the other branch during execution. A common sign is a hypothesis for an additive common actuator. The comparator samples independently using the same action law. Equal or larger risk rejects the advantage. This comparison requires two matched contexts and no carryover from the first into the second. A real stream may lack the second context. The single-context identity still applies with its own conditions.

**Replay design.** Use all 8,192 existing [crossed action records](../benchmarks/crossed_actions.py), each containing two contexts and two alternative five-command words, projected by 32 fixed random signs with seed 70967. The estimator receives only one selected outcome per context and the initial sketch. The evaluator retains both alternatives and scores all four sign assignments as well as seeds 42, 43 and 44. Compare independent and shared signs under the current-sketch baseline against the same interaction and unit of squared sketch error. Report error relative to predicting no interaction. A variance reduction can coexist with an unusably noisy absolute estimate. This replay cannot validate online policy learning.

## Which prediction errors hide the effect of an action?

**A second question from one execution.** The preceding signed measurement estimates a difference of means. Now ask for the **mean squared distance between the two outcomes at the same physical start**. In this section use branch labels \(b=0,1\), with unmasked visual readings \(Z_b\) in the same fixed Euclidean space. They may be precommitted readings of a high-dimensional video window. Keep the physical intervention, deadline, feature map and units identical across alternatives. A constant learned feature would erase the question, so protect the port readings independently of this test.

At each eligible cut freeze both forecasts \(g_b\) using only the available history. Define
\[
 e_b=Z_b-g_b,\qquad h=g_1-g_0,\qquad
 a_b=\|e_b\|^2+2(2b-1)h^\top e_b .
\]
Expansion gives
\[
 D=\|Z_1-Z_0\|^2=\|h\|^2+a_0+a_1-2 e_0^\top e_1 .
\]
Only the last term requires a pairing of the errors. A single executed branch suffices to estimate every other term in expectation under fair assignment. In particular a good forecast of the mean difference cannot by itself establish the same-start effect.

**A simultaneous bracket from a single path.** Before a fair private assignment \(B\), choose any symmetric positive definite \(G\) and set \(G_0=G,\ G_1=G^{-1}\). Use only the actual outcome to compute
\[
 W^\pm=\|h\|^2+2(a_B\pm e_B^\top G_B e_B).
\]
Conditional on the actual pair before assignment, \(\mathbb E W^-\le D\le\mathbb E W^+\). Indeed both squared norms
\(\|G^{1/2}e_0\pm G^{-1/2}e_1\|^2\)
are nonnegative. Thus for \(N\) disjoint trials and both scores bounded in absolute value by \(L\), with probability at least \(1-\delta\),
\[
 \boxed{\overline W^- - L\sqrt{2\ln(2/\delta)/N}
 \le \overline D \le
 \overline W^+ + L\sqrt{2\ln(2/\delta)/N}.}
\]
Apply two conditional one-sided Hoeffding bounds. If readings and forecasts have norm at most one and both matrices have operator norm at most \(K\), \(L=28+8K\) suffices. Forecasts and \(G\) may evolve on earlier receipts. The target follows the starts actually reached. Audit finite precision, mode selection and any extra observation channel. The matrix supplies bounds on uncertainty in the chosen distance. It does not change the distance or weight the planning objective.

**The smallest population half-width in this family.** On a common distribution or conditional stratum, write \(A_b=\mathbb E[e_b e_b^\top]\) without centering. The best constant choice in that stratum obeys
\[
 \boxed{\begin{aligned}
 \inf_{G\succ0}\ \mathrm{tr}(GA_0+G^{-1}A_1)
 &=2\mathrm{tr}\sqrt{A_0^{1/2}A_1 A_0^{1/2}}\\
 &=2\min_{\{v_i\}\ {\rm orthonormal\ basis}}
   \sum_i\sqrt{(v_i^\top A_0v_i)(v_i^\top A_1v_i)} .
 \end{aligned}}
\]
The first equality is the [matrix fidelity variational formula](https://arxiv.org/abs/1712.01504). For invertible \(A_0,A_1\), put \(X=A_0^{1/2}GA_0^{1/2}\) and \(C=(A_0^{1/2}A_1 A_0^{1/2})^{1/2}\). The excess over \(2\mathrm{tr}C\) is \(\|X^{1/2}-X^{-1/2}C\|_F^2\), zero at \(X=C\). For singular matrices add \(\epsilon I\) to both and let \(\epsilon\downarrow0\). The regularized objectives dominate the original and converge pointwise, so their infima converge to its infimum. Diagonalize \(G\) and minimize each positive eigenvalue separately to obtain the second equality. On a fixed direction with errors \(a,b>0\) the minimizing eigenvalue is \(\sqrt{b/a}\). Clipping it to \([1/K,K]\) minimizes the same scalar bound with the finite-sample cap.

The infimum is zero exactly when the two residual ranges are orthogonal. Equivalently there exists a basis in which each coordinate is predicted exactly for at least one of the two branches. It may be a different branch on each coordinate. Without a finite norm cap the optimal value can be approached only in a limit. For pilot data the matrix \(2{\bf1}\{B=b\}e_B e_B^\top\) estimates the outer product for branch \(b\) in conditional expectation. Fit a shared basis or matrix on pilot receipts, then evaluate the bracket on later draws. Estimating a new basis using the current withheld outcome invalidates the bound.

**A matching ambiguity, with its scope.** If only zero means and second moments of the residuals are prescribed, with no extra support restriction, the half-width is sharp in the worst case even given identical single-branch laws in two rival worlds. Let \(A_0^{1/2}A_1^{1/2}=U\Sigma V^\top\) be a singular value decomposition and \(S\) a vector of independent fair signs. Couple
\(e_0=A_0^{1/2}US,\ e_1=\pm A_1^{1/2}VS\).
Both signs give the same individual residual distributions. Their mean inner products are \(\pm\mathrm{tr}\Sigma\). With fixed forecasts the two mean distances differ by \(4\mathrm{tr}\Sigma\). Actual support constraints or a known coupling can narrow the interval.

For example, let both forecasts be zero and let \(R,T\) be fair signs with unknown dependence. For \(Z_0=(R,0), Z_1=(0,T)\) both prediction errors have squared norm one, yet the squared distance is always two. Move the second response to \(Z_1=(T,0)\). The same two individual error energies now allow distance zero if \(T=R\) and four if \(T=-R\). The missing information lies in how the two errors coincide. A new view that resolves this pairing can be more valuable for this question than one that reduces a large error orthogonal to the other branch.

**Implication for a flow edit.** Before requesting a larger joint predictor, compare the future reduction of this bracket at fixed port resolution and matched cost from a targeted view, retained state or changed operator. Raw residual energy alone cannot rank these edits. A narrow bracket establishes a property of the specified responses, not the direction of a physical edge or a gain in task success. See the [binary decision guarantee](../../Meta/FINDINGS.md#can-one-reliable-forecast-replace-a-counterfactual-trial) for the extra preference assumption.

## Which bit can the planner use in time?

**Protocol for a prospective audit.** Fix two feasible programs issued only through the root. Freeze a finite pre-command description \(e=(i,j)\) from two candidate reads at the cut. Include the announced task input or hold it fixed. Choose one predeclared binary event on an external reaction at a common deadline. A sealed goal predicate is admissible only as an explicitly declared evaluation contract. Never insert hidden pose, a simulator's second branch, or a future instrument reading into the actor. A random sketch threshold can instead define an observable question. Its preferred direction needs a physical interpretation before claiming task improvement.

For each branch use the same executable response model to commit the probability of that event before assignment. Marginalize an existing probability law when available. A deterministic vector forecast alone supplies no calibrated event probability. A separately frozen observation code for an audit must be fitted on earlier data and charged. There is no requirement to add an action classifier, a scalar reward predictor or a new training objective. The selected action must have known positive probability under a genuine intervention. Demonstration actions and shuffled controls do not meet this test.

**Minimal record.** For the measured event bit \(Y\) and selected branch \(B\) accumulate the log ratio of the committed branch probability of the received bit to its mixture under the actual assignment probabilities. In the cell \(e\), add that signed number only to the entry for the choice opposite the forecast winner. Keep both entries including negative totals. Use [the two minima and their simultaneous time guarantee](../../Meta/FINDINGS.md#can-a-single-trajectory-refute-every-refit-of-the-current-reads).

| Result at a protected evidence level | Permitted interpretation and next comparison |
|---|---|
| Neither class rejected | Check coverage and calibration. A weak forecast or unvisited combination can leave a real interaction unresolved. |
| Separate monotone votes rejected, arbitrary joint choice still live | Compare a joint operator using the same retained inputs against the best affordable separate refit. Test prospective success before attributing a gain. |
| All fixed joint choices rejected | Check goal changes, drift and omitted information available before the command. Test a retained distinction or an earlier measurement. Extra weights implementing a fixed choice of the same labels cannot remove a true reversal within a cell. |

The narrower class has the larger statistic. Use the same threshold for these nested hypotheses. If any null is true, the smallest true class controls false rejection of every larger true class. Separate searches over new partitions or events still need fresh evidence or simultaneous protection. Computation of a global order can be expensive. A certified lower bound suffices for rejection. A failed search for a good order does not.

If every frame gets a unique label, an unrestricted joint refit can agree with every earlier forecast winner. Predeclare either a reusable label cut or a [nested executable budget](../../Meta/FINDINGS.md#can-unique-video-frames-establish-a-memory-requirement). For a memory claim fix the update library, include the frame buffers and rule state, and test complete programs on the same actual history. A failed optimizer by itself proves no capacity lower bound.

**Measure actual choice quality separately.** For a finite exact-match target \(Z\), draw a desired symbol independently of the physical start conditional on shared task context, with declared distribution \(g\). Let \(d(b\mid C,z)\) be a frozen planner using the pre-command record and the announced target. Suppose each possible program is sampled with known probability \(\pi_b>0\) before reading the endpoint. Its one-execution score
\[
 T=\frac{g(Z)\,d(B\mid C,Z)}{\pi_B}
\]
has conditional expectation \(\sum_{z,b}g(z)d(b\mid C,z)W^b(z)\) at the start. Sum over the sampled branch and its actual endpoint law \(W^b\). This is [inverse propensity evaluation](https://icml.cc/2011/papers/554_icmlpaper.pdf) with a goal supplied to the planner. In the uniform case the optimal value has the [pointwise coding expression](../../Meta/FINDINGS.md#which-action-information-arrives-before-the-choice). For a general fixed success set replace the numerator by the sum of \(g(z)d(B\mid C,z)\) over targets satisfied by the receipt. The goal may change the planner's selection among the logged programs. Changing their physical execution after selection needs coverage of those new programs.

This audit can evaluate an alternative choice at reached starts. It does not replay its entire closed-loop state distribution. In particular a future goal frame drawn from the same demonstration is not automatically independent of the hidden start. Establish the goal protocol or compare real assigned policies directly. Evidence against a restricted order, survival under the III ledger and success of a controller have separate requirements. The derivation adds no measured benchmark result.

## The smallest change that reaches a surface in the free model

Use the measured command response \(v_i=b u_i+c u_{i-1}+d v_{i-1}\) and \(p_i=p_{i-1}+v_i\). With held action knots \(A\) this gives \(p_t=f_t+L_t A\). Obtain \(f_t\) by zero commands with live history and each column of \(L\) by a unit input with zero history. For a visible site \(s\) transported by the current optical frame, let \(\ell=L_t\). Per axis, clip \(s-f_t\) to the reachable interval \([-\|\ell\|_1,\|\ell\|_1]\) to obtain \(r\). Solve
\[
 \min_{U\in[-1,1]^m}\tfrac12\|U-A\|^2,\qquad \ell U=r .
\]
The optimum is unique by strict convexity. Minimizing the Lagrangian over the box at a fixed multiplier gives
\[
 U_i=\mathrm{clip}(A_i+\lambda\ell_i,-1,1),\quad
 \ell U(\lambda)=r.
\]
This last function is continuous and nondecreasing, with slopes equal to the squared norms of the unsaturated columns. Bisection gives the root. For interior solutions the change is \(\ell^\top(r-\ell A)/\|\ell\|^2\). A zero row leaves the plan unchanged. No object goal, target pose, collision normal or simulator contact enters this calculation. The cost is squared change in knot commands, distinct from the [cost of acquiring evidence](../../Meta/FINDINGS.md).

This solves arrival in a free continuation. The physical path may collide earlier, encounter a moving site, or miss it due to observation or dynamics error. A local derivative of an exactly flat object response vanishes throughout the free region. A nonlocal arrival can cross that region. Arrival alone gives no reason to expect the correct impulse.

## Two tests with distinct failure criteria

1. On a new panel with seed offset 300, use 12 scenes and four paired plans per seed. Apply the same directions of norm 0.12 after projecting each center. Compare raw commands, a quarter-turn of the desired displacement around the optical root, the observed centroid and one uniformly chosen aligned site. Clip perturbed commands to the action box. Hold out both signs until all forecasts are fixed. Check contact coverage, measurable gaps, directional accuracy and realized improvement over taking no action. Compare the released LeWM and the full, fixed-axis and torque-deleted fields on the identical plans. The projected LeWM arms receive the same optical proposal assistance.
2. On a disjoint panel with offset 400 use a 40-tick deadline, a horizon up to 20, five-tick holds and 128 forward candidates per decision. Compare unmodified search, replacing half the initial population by projected sites, and controls. Treat the final object pose and strict joint success as separate outcomes. A transfer claim fails if the coverage gain does not translate into final control. Compare the same underlying solver and proposal count. Charge calibration and forecast time separately.

To see the danger, write \(C\) for any body contact after a stationary reset, \(Y_0\) for stationary error and \(G=Y_0-Y\). If the object stays still without contact, then
\[
 \mathbb E G = \Pr(C)\,\mathbb E[G\mid C].
\]
A controller can improve the first factor and worsen the product. The identity requires an immobile no-contact continuation and need not hold for an already moving object. Conditional means across proposal laws can also change through selection. Use paired unconditional outcomes to assess the intervention.

## After the first reaction

The site projection distinguished 143/144 signs. In only 9 pairs did at least one action beat the zero command by more than \(10^{-4}\). The centroid alone distinguished 144/144. Both projections increased average physical error. The distinction between consequences and decisions can now be tested directly.

Set \(O=\mathbf 1[Y<Y_0-10^{-4}]\). With fixed deterministic resets \(Y_0\) is a function of \(X\), so
\[
 I(B;Y\mid X)=I(B;O\mid X)+I(B;Y\mid O,X).
\]
Only 6/144 site pairs transmitted the bit through \(O\). The second term can be large for two harmful actions. Conversely two useful actions can have identical \(O\). A loss-sensitive accounting is needed. For a fixed set \(\mathcal A\) including the idle command, true loss \(Y\) and a forecast-selected command \(\hat u\in\mathcal A\),
\[
 Y_0-Y(\hat u)=\underbrace{Y_0-\min_{u\in\mathcal A}Y(u)}_{\text{attainable improvement}}
 -\underbrace{Y(\hat u)-\min_{u\in\mathcal A}Y(u)}_{\text{selection regret}}.
\]
Both terms on the right are nonnegative. Only the evaluator may compute them. If the first term is small, a perfect scorer will still do little. If the second dominates, better search can amplify forecast errors.

**Next intervention.** On offset 500 with eight paired probes per scene, preserve either the early or the late part of a nominal plan as much as feasibility allows. For ordered columns, at step \(i\) let \(r_i\) be the still-required displacement and \(S_i=\sum_{j>i}|\ell_j|\). Choose the nearest command to \(A_i\) in
\[
 [-1,1]\cap\{u: |r_i-\ell_i u|\le S_i\},\qquad r_{i+1}=r_i-\ell_i u.
\]
This interval is exactly the viable set, since independent bounded suffix commands fill the remaining displacement interval. Induction proves lexicographic minimality of the absolute changes for either order. Compare both orders with Euclidean projection at the final tick, projection at a random tick and unmodified plans. The prefix intervention leaves room for an initial detour. Greater site coverage need not follow.

Measure attainable improvement and selection regret over 16 commands plus idle in each scene. A second forecast drops the root marker from the existing optical discrepancy and compares only the peer response. This deletion tests an objective mismatch since the audited endpoint is object-only. It uses the learned root binding and no pose labels. It is specific to this endpoint. Do not use it to claim a joint improvement.

## Closing the loop on new scenes

In the 30-room control panel the site mixture reduced the full model's mean normalized terminal error in each seed. The centroid had more hits. The torque deletion remained competitive. The independent decision panel gave every tested scorer negative mean 20-tick gain in all five proposal families even with abstention available. An existence argument about a good plan is therefore insufficient. Test whether selecting just the first five ticks still helps.

Freeze a follow-up with 20 new rooms per calibration seed at offset 600. Draw planner noise from a separate child stream to remove any dependence on the simulator's reset pseudorandom stream. The earlier control protocols initialized both generators from the same integer. No room parameters were passed to a planner. Compare raw, centroid and site for both full and torque-deleted fields, the aligned-site law with its response kernels collapsed to the center, and raw versus assisted LeWM. Include the two ordered proposals under the full field. Keep the 128-trajectory budget. The primary check is whether the site mixture again reduces full-model terminal error relative to raw in all three seeds. Also report final hits and strict joint hits. Do not select a new winner by pooling this panel with the discovery rooms. Reusing the fits tests scene generalization only.

## Separating the readout from the forecast

Replay the frozen decisions from offset 500. Let \(u_*\) minimize physical error, \(u_Z\) minimize the visual discrepancy computed on the *realized* terminal images and \(u_F\) minimize its forecast. Hold candidates, images of the goal, tie order and scoring function fixed. Then
\[
 Y(u_F)-Y(u_*)=
 [Y(u_Z)-Y(u_*)]+[Y(u_F)-Y(u_Z)] .
\]
The first term is the selection regret with perfect access to this particular terminal representation. The second is signed. Forecast errors can accidentally compensate for a readout error. Grounding the score in the complete image can disadvantage a joint discrepancy on an object-only endpoint. Include the peer-only deletion on both paths. If the realized-image choice still has negative gain, a perfect endpoint prediction alone will not repair this decision rule on the observed candidate set. Realized images are used only by the auditor.

## A directed test for replacing one level by another

The replay exposes two different substitutions. A forecast \(F\) stands in for an image discrepancy \(Z\). That discrepancy in turn stands in for physical error \(Y\). All three assign smaller scores to preferred choices. Can a cheaper score replace its neighbor if the set of available actions changes?

For a fixed finite set of commands define, for \(d\ge0\),
\[
 \omega_{Y\leftarrow Z}(d)
 =\max_{i,j:\; Z_i-Z_j\le d}(Y_i-Y_j).
\]
Self-pairs ensure nonnegativity. The map is nondecreasing. The arrow has an operational direction. A solver tolerating error \(d\) in \(Z\) incurs at most this much regret in \(Y\) over **every nonempty subset** of these commands. Indeed, take \(i\) to be the solver choice and \(j\) the physical minimizer in the subset. Conversely, the maximizing pair alone forms a subset attaining the bound under an allowed choice of \(i\). This converse assumes both actions can be the only available choices, including adverse tie resolution. An always-present idle command or a fixed tie rule can lower the maximum.

Two consequences give a test of the original idea of adjacent approximation without a prescribed tower.
\[
 \omega_{Y\leftarrow Z}(0)
 =2\inf_{g\ {\rm nondecreasing}}\|Y-g(Z)\|_\infty,\qquad
 \omega_{Y\leftarrow F}(d)
 \le \omega_{Y\leftarrow Z}\big(\omega_{Z\leftarrow F}(d)\big).
\]
For the first equality, any inversion of magnitude \(w\) forces one of its endpoints to miss by at least \(w/2\). For \(w=\omega_{Y\leftarrow Z}(0)\), set \(g(t)=\max_{Z_i\le t}Y_i-w/2\) on the observed range. At \(t=Z_j\) the maximum lies between \(Y_j\) and \(Y_j+w\). For the second inequality, carry the same pair through both comparisons. Maximizing separately can be loose because different pairs may be worst. For \(F=Y=(0,1)\) and \(Z=(1,0)\) the direct loss is zero and the composed bound is one.

This is a finite decision criterion with no learned reward. It is invariant to strictly increasing recodings of the input score at zero tolerance. Its units are those of the output error. A constant physical error gives zero in one direction for any surrogate, while the reverse can be positive. A low average loss on a single large menu does not certify replacement on submenus. Each calculation below uses one room and one proposal family, without pooling unrelated states. The same observed commands cannot give a population guarantee or identify which new commands are safe.

On the suffix proposals, access to actual terminal images reversed the mean gain of the full field from \(-1.038\) to \(+0.315\). Nevertheless the mean worst readout inversion was \(4.0571\) units. The mean direct bound \(5.6042\) improved on the composed \(6.5269\) and was strictly smaller in 24 of 36 rooms. This is one concrete reason to check a direct coupling when an intermediate score is already available. The two comparisons use the same physical units, candidate set and tolerance. An improvement of the bound does not change the controller by itself.

[Measurements and limitations](../results/intervention/INTERVENTION.md). Codex assisted with the analysis, implementation and verification.

## Does the replacement actually change the action?

The [adjacent score test](#a-directed-test-for-replacing-one-level-by-another) compares rankings on a command menu. A deployed policy also changes the histories on which it will be queried. Fix a common installation, real start law, short deadline, command vocabulary, observation channel and externally scored event. Include timing, any extra camera commands and failure states in the transcript. Keep the world kernel conditional on the complete transcript and issued action the same under each policy. No policy may use an unlogged intervention path or share private coins with the world.

**A direct comparison on old executions.** For old and new causal policies \(\pi,\sigma\), let \(P,Q\) be their respective real joint action and observation transcript laws. Use the new policy's own deployed memory update, initialized by the proposed transfer. At a transcript \(\tau\) of positive \(P\) mass define
\[
       L(\tau)=\prod_t \frac{\sigma(a_t\mid h_t)}{\pi(a_t\mid h_t)},\qquad
       D(\tau)=(1-L(\tau))_+ .
\]
The start and real transition factors cancel, as in [trajectory importance sampling](https://finale.seas.harvard.edu/sites/g/files/omnuum4281/files/finale/files/state_relevance_for_off-policy_evaluation.pdf#page=2). The ratios must be actual conditional action probabilities, integrating out any unobserved policy state correctly. A proposed action sequence is not such a probability. All statements here use finite alphabets.

The expected bounded quantity \(D\) gives an exact discrepancy on this transcript and a directional bound for any \(F(\tau)\in[0,1]\):
\[
 \boxed{\begin{aligned}
 {\rm TV}(P,Q)&=\mathbb E_P D,\\
 -\mathbb E_P[DF]&\le\mathbb E_Q F-\mathbb E_P F
                              \le\mathbb E_P[D(1-F)] .
 \end{aligned}}
\]
The common mass is \(P(\tau)\min(1,L(\tau))\) on old support and zero elsewhere. Remove it from both measures. The two remainders have the same mass \(\mathbb E_P D\), and the old remainder contributes exactly \(\mathbb E_P[DF]\). This proof allows positive new mass outside old support. It gives an interval there, with no estimate of the value of a never-executed action. If \(F\) is physical success, only old success mass lost from the overlap can contribute to a decline. Purely visual discrepancies and changes of internal identifiers alone do not enter.

For deterministic policies the ratio is one until the first differing command and zero thereafter. Run the new program in parallel on each old execution until this first disagreement or the deadline. Its disagreement frequency estimates the TV of the **joint** transcript laws. If all commands agree, later consequences have the same law. Dropping command labels can strictly reduce TV. A disagreement can be entirely harmless. A shared seed makes the same argument on an enlarged transcript containing the seed, an upper bound for the seed-marginal comparison. Keep seeds independent of the world. With continuous action vectors exact disagreement can be nearly certain. A claimed tolerance requires an effect bound or a protocol that actually issues quantized commands.

### One randomized decision at the first disagreement

**An unbiased alternative when disagreement is frequent.** Run both deterministic programs until their first different command. A fixed pairing of independent-from-world policy seeds also works. On prefixes with no disagreement execute the common commands, and record \(X=0\) if this lasts to the deadline. At a split draw a private fair sign \(B\). For \(+1\) commit to the new program for the rest of the trial, for \(-1\) to the old one. Carry the chosen program's own state from the common prefix. Observe its terminal measurement \(F\) and record
\[
                      X=B(2F-1).
\]
Let \(D_*\) be the indicator of a split. Before either program diverges the law of the stopped prefix is identical under either one. At a split the conditional mean of \(X\) is the difference of the two conditional continuation scores. Without a split their difference is zero. Thus
\[
             \mathbb E X=\mathbb E_Q F-\mathbb E_P F,\qquad
             \mathbb E X^2\le\Pr(D_*=1).
\]
Every unit of evidence uses one executed continuation. The companion reading is a policy proposal. Do not count it as a real rollout. When \(F\) is binary the second inequality is equality. Dividing by the number of splits changes the estimand to a conditional effect.

With \(N\) completed, registered, nonoverlapping trials, \(X\in[-1,1]\) gives fixed-count radius \(\sqrt{2\ln(2/\alpha)/N}\) about the average conditional difference at the visited starts by conditional Hoeffding. Use a prospectively defined result for a failed interface or missed deadline. Adaptation across trials is allowed when policies are frozen for the trial before its observed future. Account for multiple comparisons and use [sequential bounds](../../Meta/FINDINGS.md#learning-on-one-path-without-resets) for optional counts. This does not recover the long-run start law that exclusively using one controller would have induced. A trial is permissible only where either branch is feasible under the same service contract.

**Which edit failed?** To isolate a lost update, compare the replacement running freely with the same reader supplied at each tick with its intended record recomputed from the accessible audit history. This is an explicitly more expensive diagnostic. Compare that refreshed policy against the incumbent separately on common starts. For the same start law the two signed differences add to the total substitution effect. The direct test needs no intermediate model. The refreshed test requires a well-defined record and cannot supply a hidden simulator state. Run the [prediction and update audit](../../Meta/FINDINGS.md#does-a-substitute-still-work-after-it-starts-writing-its-own-memory) separately if the claim concerns prediction accuracy as well as policy use. No new benchmark measurement is reported here.

## Which trials should get extra memory?

**Locate a possible switch.** For fixed candidates with costs \(c_{(1)}\le\cdots\le c_{(n)}\) and \(1\le k<n\), the distance to a tie that can change the set of the best \(k\) is
\[
 m_2=\frac{c_{(k+1)}-c_{(k)}}{\sqrt 2},\qquad
 m_\infty=\frac{c_{(k+1)}-c_{(k)}}{2}.
\]
The closest pair can meet at its midpoint. Every other crossing of the selection boundary needs at least as large a perturbation by the dual norm bound on a pairwise difference. Use \(k=1\) for a single winner. This protects membership only. Within-set ordering, continuous commands, score-dependent weights and changes in the sampled proposals need their own comparisons. For adaptive search, check the [first possible split](../../Meta/FINDINGS.md#can-an-average-prediction-error-certify-a-hard-switch) on shared prefixes. The last observed gap cannot certify earlier choices.

The proposed edge gate \(g=\operatorname{clip}((z+1)/2,0,1)\) is continuous and \(1/2\)-Lipschitz in its score. On a declared domain with bounds \(|g|\le\bar g,\ \|m\|\le\bar m\) and Lipschitz constants \(L_z,L_m\) in the same input, the transmitted message obeys
\[
                   {\rm Lip}(g m)\le \bar g L_m+\tfrac12\bar m L_z .
\]
This follows by adding and subtracting a cross term. The self update, all incoming messages, quantization and discrete graph edits still matter. The [nonlinear distance](../../Meta/FINDINGS.md#when-does-the-hyperbolic-distance-extend-to-a-nonlinear-flow) requires assumptions that the full architecture has yet to establish.

**Test the value of a cue.** At a registered start, compare letting a draft expire with retaining its record until a fixed later read. Specify both continuations, the same physical deadline, the charged resource unit and a bounded external outcome \(F\in[0,1]\). For example, a transient cue might predict a later change in the selected action. The effect of keeping that cue on the response is the quantity of interest. The score is used for evaluation only. A small margin can nominate the cue, but says nothing about whether a read repairs the decision.

Before the allocation coin, freeze two selectors. Let \(r_0,r_1\in[0,1]\) be their probabilities of purchasing the extra read at this start. One could use forecast uncertainty alone and the other a [conditional improvement estimate](../../Meta/FINDINGS.md#which-cue-is-worth-retaining-to-allocate-a-scarce-read) fit to earlier windows. Both must use information actually available before the choice. Include the cost of sensing and retaining the cue for each selector. This comparison isolates the allocation effect where the selectors share the same two executable continuations.

At each eligible nonoverlapping start with both arms feasible, draw an independent fair sign \(A\), execute the paid arm on \(+1\) and the cheap arm on \(-1\), and record one outcome including the registered treatment of timeouts. With \(\mathcal H\) the pre-coin history and \(\delta_{\mathcal H}\) the paid minus cheap conditional mean, put
\[
 Z=A(2F-1),\qquad X=(r_1-r_0) Z,\qquad
 \mathbb E[X\mid\mathcal H]=(r_1-r_0)\delta_{\mathcal H}.
\]
Averaging over the two signs gives the identity even if the environment never revisits that history. For \(N\) fixed completed trials use the preceding conditional bound \(\sqrt{2\ln(2/\alpha)/N}\) on the difference between the sample and conditional means of \(X\). Report the mean of \(r_1-r_0\) separately as the change in expected use on these starts. At a fixed price subtract \(\lambda(r_1-r_0)\) from each \(X\) and its conditional mean, leaving the same confidence radius. Compare at equal use or state the price. Use [sequential inference](../../Meta/FINDINGS.md#learning-on-one-path-without-resets) for optional stopping. This tests two declared selectors on visited starts. It cannot certify every attainable budget, recover both potential outcomes of one trial or value later opportunities outside the deadline.

## Is the content worth the capacity it occupies?

**The missing comparison.** A [temporary read](#which-trials-should-get-extra-memory) can help on a later response and crowd out an even more useful record. The [one-register calculation](../../Meta/FINDINGS.md#what-does-a-temporary-record-displace) prices the latter on a common arrival tree. An executed command can change the next image and the opportunities that arrive. Use three frozen programs to test the net effect without assuming a common arrival tree.

| Program | Candidate payload | Capacity visible to later proposals |
|---|---|---|
| Free \(P\) | Absent | Available |
| Reserved \(B\) | Absent | Withhold the candidate's declared space |
| Live \(L\) | Present | Withhold the same space |

Fix a feasible reservation duration and size before the trial. Use a clock or charged reservation marker for \(B\), with no carrier of candidate content. Match access rights on all remaining capacity, proposal timing, the service deadline and all unaffected procedures. Reserve enough accounting space in every arm. The live decoder may use the payload, including changing commands. Count any difference in computation, access or discharge separately. A release rule reading private candidate contents cannot silently be copied into \(B\). Either use a public rule, compare a fixed interval or report the result for the two whole policies without the content interpretation.

At the pre-assignment history let \(f_P,f_B,f_L\) denote conditional means of the same external score \(F\in[0,1]\). Then
\[
 \boxed{\underbrace{f_L-f_P}_{\text{net effect}}=
        \underbrace{(f_L-f_B)}_{\text{use at fixed reservation}}-
        \underbrace{(f_P-f_B)}_{\text{effect of releasing the space}}.}
\]
This is an identity of program contrasts on a common start law. It allows downstream changes to the observations. Neither component is required to have a particular sign for frozen controllers. A controller with a free register can perform worse if it misuses extra offers. Nonnegative displacement follows for an optimizer only when it can emulate the reserved program without extra cost. A separate comparison of the live arm with a refit, a smaller representation or reentry is required to claim the least expensive implementation.

**One executed future.** At each registered nonoverlapping start where all three are feasible, draw a uniform assignment \(J\in\{P,B,L\}\) independent of the future given the start. Execute just that program and form
\[
 X_{ij}=3({\bf1}\{J=i\}-{\bf1}\{J=j\})(F-1/2).
\]
Then \(\mathbb E_t X_{ij}=f_i-f_j\) and \(X_{LP}=X_{LB}-X_{PB}\) on every trial. For \(N\) fixed trials with prospectively scored timeouts the simultaneous two-sided radius is \(3\sqrt{\ln(6/\alpha)/(2N)}\) by conditional Hoeffding and a union bound over three contrasts. This targets the average conditional effects on visited starts. Use [sequential bounds](../../Meta/FINDINGS.md#learning-on-one-path-without-resets) for optional stopping. Reusing a recorded future after physical commands diverge would change this test.

If the only protected score is external and internal choices cannot affect the world before a command changes, each pair separately admits a [first different command](#does-the-replacement-actually-change-the-action) version. When assigned either member, run its partner in charged scratch along the same receipts only until their first different command. Set that pair's statistic to zero if they never split. When assigned the third member its statistic is already zero. The no-split paths have equal conditional laws under the pair and cancel in expectation. The second moment is at most \(3\Pr(\text{pair splits})/2\), since either member is drawn with total probability \(2/3\) and the squared magnitude is at most \(9/4\). These separately stopped estimates need not satisfy the sample identity above. Do not apply this shortcut to unequal internal bills or to a controller that changes timing through the scratch calculation.

**Decision.** If the live payload improves on reservation but loses to free admission, the tested duration and width cost more than their content earns on these starts. Test earlier release or a cheaper retained distinction before widening the model. If reservation beats free admission, inspect which later proposals consume the unlocked capacity. If the effects straddle zero at the declared precision, leave the attribution unresolved. No new measurements are asserted here.

## How can many expiry rules share an intervention?

Freeze one keep program and one release program. Allow their commands, later proposals and visual inputs to differ after release. Each registered rule can inspect an accessible prefix and request one irreversible release. The keep program must behave identically up to that point for every rule. Count the state required for logging and running the rules. A rule may read a stored precursor that was actually carried. It cannot reconstruct an unrecorded cue from the future.

1. Include immediate release and the last permissible release as reference rules. Identify a structural bound \(k\) on the number of distinct release ticks on any keep trajectory. The number of ticks and the number of registered rules are both valid upper bounds. The smaller one suffices. For example, if all rules can request release only at four shared causal events, use at most four groups even if the events occur at different absolute times across windows.
2. Draw one hidden uniform rank from \(1,\dots,k\). At each tick collect the rules requesting their **first** release then. Advance the rank counter only on a nonempty group. Release for real at the chosen rank. If the rank is absent, follow the registered fallback and record zero indicators. Never infer the rank from a future suffix.
3. With external result \(F\in[0,1]\), let \(I_i\) record membership in the chosen group. Accumulate \(k(I_i-I_j)(F-1/2)\) for every registered comparison, including zero contributions. The [single-switch identity](../../Meta/FINDINGS.md#can-the-time-to-forget-be-learned-when-actions-change-the-world) allows action-dependent futures. The [variance and simultaneous bounds](../../Meta/FINDINGS.md#how-many-release-times-must-be-tested) concern the reached starts. For a single comparison fixed beforehand, randomizing directly between its two policies is sufficient.

For a concrete draft, compare a fixed expiry with keeping until a registered earlier cue and with waiting for one additional observation before deciding. A candidate duration can earn a positive comparison while the special cue contributes nothing. Test the cue against a rule without access to it at comparable resource use. A change to the read head or an early message that changes actions before the selected rank breaks the shared prefix. Use a separate whole-program comparison for that change.

## Can the allocation rule and reader be tested together?

**Use the existing causal cut.** Pick a registered future question \(Y\) about the external port under common actions. The prediction must be committed before seeing the answer. At a pre-choice history issue one internal assignment \(A=i\) with known positive probability \(\pi_i\), independent of unobserved future noise conditional on the available history. For example an authorized scratch write can preserve one of two candidate responses to a raw visual or internal cue. Both begin from the same root and use the same resource unit. Only one is actually written. No second resident is initialized. Let \(S\) include everything the subsequent reader sees. The private trial trace is unavailable to both readers.

**Freeze four comparisons on one path.** Propose a new assignment law \(p_i(X)\) using only information available before the draw, and two normalized forecasts \(Q_0,Q_1\) on the same answer. The reader must operate on the actual \(S\) at the same deadline. Require a common conditional law of \(S,Y\) given \(X,A\), with \(X\) including the conditioning history for the draw. A change in the distribution of internal assignments is allowed. If a reader changes physical behavior before the scored answer, or changing the lottery changes other computation on the same assigned write, use a full program trial instead. Hold all shared parameters outside these two edits fixed. An encoder refit that changes \(S\) on a given assigned write is another edit.

In the randomized reference trial store a declared finite representation of \(w=p_A(X)/\pi_A\) or a sufficient record to recover it. Charge it even if it lives only in scratch. Let \(\ell_j=\log_2 Q_j(Y\mid S)\). Record these signed statistics in bits:

| Quantity | Single observed statistic |
|---|---|
| Change the allocation alone | \((w-1)\ell_0\) |
| Change the reader alone | \(\ell_1-\ell_0\) |
| Interaction of the edits | \((w-1)(\ell_1-\ell_0)\) |
| Change both | \(w\ell_1-\ell_0\) |

The first three sum to the last on each trial. Taking conditional expectations gives the four program contrasts by summing over \(A\). No observation is a counterfactual second execution. In particular the interaction estimates the difference of the reader improvement under the two assignment laws. This calculation needs neither calibration nor a fitted value network. For a bounded physical score where both readers cannot be evaluated on the same receipt, assign all four feasible policies with positive support before their first difference and compare actual continuations.

**Discovery with a signed trace.** When the old forecast is calibrated, the [mixed moment](../../Meta/FINDINGS.md#how-can-the-old-program-detect-a-missing-joint-update) can nominate two edits even if the individual edits fail. For a predeclared direction \(h\) and a response feature \(\phi\), the ideal statistic is \(v_h(\phi-\mathbb E_0[\phi\mid S])\), where \(v_h=h_A(X)/\pi_A\). A practical residual calculation uses frozen fits \(\widehat a(S),\widehat b(S)\) for \(a=\mathbb E_0[v_h\mid S]\), \(b=\mathbb E_0[\phi\mid S]\). Then
\[
 \mathbb E_0[(v_h-\widehat a)(\phi-\widehat b)]
   =\mathbb E_0[v_h(\phi-b)]+\mathbb E_0[(a-\widehat a)(b-\widehat b)] .
\]
Condition on \(S\) to remove the cross terms. The absolute bias is at most the product of the two RMS estimation errors. Without a bound on these errors treat the result as a proposal. Validate with the directly scored four comparisons. Keep a trial in which the private assignment trace is withheld from discovery, and check that it never leaks into either evaluated reader. The [finite separation](../../Meta/FINDINGS.md#can-a-higher-order-read-discover-its-own-allocation-signal) shows why that trace can matter. A stored weight or signed feature can implicitly carry a lost visual bit.

**An affordable falsification.** Before evaluation, bound \(0\le w\le W\), with \(W\ge1\), and restrict both realized log scores to \([-L,0]\) by the declared positive forecast code on a common finite alphabet. For every statistic in the table a conservative range length is \(2WL\). For \(N\) fixed nonoverlapping trials and \(M\) predeclared signed contrasts, use simultaneous radii \(WL\sqrt{2\ln(2M/\alpha)/N}\) about their conditional means on visited starts. A bound chosen after inspecting the worst weights does not justify this interval. Include timeouts, assignment overhead, lookup precision, the costs of both edits and repeated uses on the same accounting window. Report the realized or estimated change in owner frequencies separately. Test matched-use claims only where the frequencies are controlled or the mismatch is bounded.

A positive interaction alone cannot authorize an edit. The joint advantage must pay the actual implementation and edit fees and preserve the promised answers. Compare also with a cheaper one-piece write. If the old representation remains unpredictive, inspect whether a useful joint direction ever reached the competing writes before widening the kernel. No model scores or training changes are asserted by this protocol.

## When the edit changes the physical path

**Problem.** The [unknown-frequency test](SHARED_MEMORY.md#7-when-the-future-frequency-is-unknown) can compare both storage bills on one record. Here the stored bit can change the next action, the images that follow, and the opportunity to acquire other bits. We can still price a *mean difference on the starts actually reached*. We cannot generally reconstruct the missing individual outcome.

**Why recovery cost alone cannot be the value.** If one state can reproduce every continuation of another by the same deadline at extra cost $k$, its optimal future bill exceeds the other's by at most $k$, by running the imitation. Equality need not hold. Let one switch cost one unit and affect only whether a second command is available. For a question both modes already answer the loss is zero. For a question requiring that command the loss can be one. Restoration after the deadline can also cost zero while the missed response had positive value. For general future questions use the existing [comparison of feasible response kernels](../../Meta/FINDINGS.md#which-opportunities-can-the-port-itself-put-at-risk). This section prices the evidence needed for a particular comparison.

**The sharp replacement for adding two separate penalties.** Keep the previous finite kernel setup. Augment each achievable kernel $K$ by its vector $a$ of expected implementation costs under the possible initial conditions $\theta$. Include the cost and consequences of recovery itself. Use compact convex menus of jointly attainable pairs, with no free access to $\theta$. Fix a common physical deadline and a nonnegative price $\lambda$ for one unit of terminal service. Define $V_A$ to be the minimum, over $(K,a)$ available from $A$, of $\mathbb E_\mu[a_\theta-\lambda K_\theta f_\theta]$ for a prior $\mu$ and a score $0\le f_\theta(y)\le1$. Then

\[
 \boxed{\sup_{\mu,f}(V_A-V_B)
 =\max_{(L,b)\in\mathcal K_B}
  \min_{(K,a)\in\mathcal K_A}
  \max_\theta\{a_\theta-b_\theta+\lambda\,{\rm TV}(K_\theta,L_\theta)\}.}
\]

Choose the comparator $(L,b)$ before taking the supremum. For this pair maximize over $(\mu,w)$ with $0\le w_{\theta y}\le\mu_\theta$ and $\sum\mu_\theta=1$, where $w_{\theta y}=\mu_\theta f_\theta(y)$. The expression is bilinear in these variables and $(K,a)$, so finite-dimensional convex minimax interchanges the extrema. Collect the positive mass of each signed row and take its largest adjusted cost. This extends the existing opportunity comparison by charging **the same plan** for recovery and the remaining discrepancy. It requires a declared service family and a conversion price. A prior-independent envelope can be a loose answer for one later task.

Suppose $B$ delivers a flag immediately at zero cost. $A$ can pay $k$ to reproduce it by the deadline or return the other flag for free. Its worst disadvantage is $\min(k,\lambda)$. The cheapest cost and the smallest discrepancy separately are both zero. Adding the full recovery bill to the full unrecovered loss would also be wrong. If the flag is already overdue, omit the late recovery altogether. The challenge is to measure the comparison when the kernel menus are unknown.

### One trial and two programs

**I.** At an actual start freeze two complete causal programs, $P$ (incumbent) and $Q$ (candidate). Their actions can depend on prior port replies. Let $x=(a_1,y_1,\ldots,y_{H-1},a_H)$ be the prefix through the last action. The final bounded external score $Y\in[0,1]$ has a common meaning, including on failure. Include clocks, masks and all world-visible actions. A program cannot change the question, scoring rule or start of the audit. The plant sees only the physical interaction. Audit coins are private. Condition on the accessible start throughout.

Write $p(x),q(x),m(x)$ for the products of the programs' action probabilities along these replies, the last for the sampling program $M$. Integrate internal coins and updates correctly. These are probabilities of emitting actions given a *forced reply history*. No environment probability enters their computation. Let $w(x)$ be the product of the actual conditional probabilities of the intermediate replies. It can depend arbitrarily on earlier actions. For $d=q-p$, the effect of replacing $P$ by $Q$ is

\[
 \Delta=\sum_x w(x)d(x)\,\mathbb E[Y\mid x],\qquad
 \sum_x w(x)d(x)=0 .
\]

Here $\mathbb E[Y\mid x]$ denotes the kernel under the specified physical path, including paths not sampled by $M$. Only the proof uses it. If secret instruction labels affect the score, include them under a common assignment before comparing. A simulated pose hidden from the subject cannot be an online score.

**II.** Assume finite alphabets and a finite observation window. All sampled paths must be legal and affordable. The sharp lower bounds allow every deterministic response tree and independent binary terminal choices on its different branches. A large enough finite reversible system realizes such a tree on the window. Store the tree index and the growing action prefix. Each action maps a prefix injectively to a new tagged prefix, which extends to a permutation on a finite set. Read the reply from the new prefix. If the physical family is smaller, the upper bounds still apply and the lower bounds may weaken.

**III.** Limit the *range length* of a single signed report to $R>0$, and require a fraction $1-e$ of trials to use the incumbent. The remainder can run another causal experiment, so $M=(1-e)P+eB$ by a private draw at the beginning. Here $e$ prices the opportunity to intervene. It differs from the probability an actuator actually changes and from the work of executing a path. Enforce separate resource and risk constraints. The axioms do not set $R$ or the required decision tolerance.

### Exact bias and minimum additional intervention

For a nonnegative leaf demand $b$, let

\[
 \mathcal N(b)=\max_{\gamma}\sum_{x\sim\gamma} b(x),
\]

where $\gamma$ chooses the intermediate replies after each action, and $x\sim\gamma$ follows these replies. Evaluate from the leaves by summing over actions and maximizing over replies in their actual order. In particular $\mathcal N(m)=1$. If $\mathcal N(b)>0$ one causal sampler covers every leaf with mass at least $b(x)/\mathcal N(b)$. At each action split in proportion to the child requirements, then carry the allocated mass into every possible reply. This is the [earlier causal normalization](../../Meta/FINDINGS.md#how-much-protection-can-a-newly-proposed-law-receive) with the roles of action and reply exchanged.

**Fixed sampler.** The minimum worst absolute bias among all single-trial reports of range length at most $R$ is

\[
 \boxed{\beta_R(M)=\tfrac12\,\mathcal N\!\left((|d|-Rm)_+\right).}
\]

On the observed prefix report
$Z=\operatorname{clip}(d(x)/m(x),-R,R)(Y-1/2)$.
Centering leaves the target unchanged since the signed masses sum to zero under every reply tree. The missing absolute weight times $1/2$ bounds the bias, with the full missing contribution at $m=0$. Random intermediate replies are mixtures of deterministic trees.

For necessity fix a maximizing tree. On exactly the leaves with $|d|>Rm$ construct two worlds with opposite terminal flags oriented by the sign of $d$. Elsewhere give both worlds the same flag. Their target gap is the sum of $|d|$ on those leaves. Under any estimator, the report means can differ by at most $R$ times their total sampling mass. At least half of the remaining difference is bias in one world. This includes randomized reports and hidden audit state.

**Choose the experiment.** Set $b_e=(|d|-R(1-e)p)_+$. Optimizing the remaining fraction gives

\[
 \boxed{\beta^*_R(e)=\tfrac12[\mathcal N(b_e)-Re]_+.}
\]

A tree attaining $\mathcal N(b_e)$ receives at most $Re$ extra coverage. Conversely use the covering sampler for $b_e$. The residual at every leaf is at most $b_e(x)[1-Re/\mathcal N(b_e)]_+$. If the requirement is zero, no design is needed. The minimum $e$ for bias at most $\beta$ is the first crossing of this monotone curve. Equivalently, for a tree $\gamma$ and any subset $S$ of its paths write $D(S)=\sum_S |d(x)|$, $P(S)=\sum_S p(x)$. If $\mathcal N(|d|)>R+2\beta$, no fraction works. Otherwise

\[
 e_{\min}=\max_{\gamma,S:\,P(S)<1}
 \frac{[D(S)-R P(S)-2\beta]_+}{R(1-P(S))}.
\]

Expand the positive parts as a maximum over subsets. The terms with $P(S)=1$ are covered by feasibility. This threshold concerns a specified one-report range and bias. It is not a sample complexity impossibility for all estimators.

**Several comparisons.** For simultaneous *unbiased* scores of range at most $R$ on the same experiment, replace $|d|$ by $\max_i|d_i|$. Necessity follows leaf by leaf by varying a single terminal reply. Sufficiency follows by covering that maximum and reporting each signed contrast. The same substitution gives a sufficient common design for nonzero bias, without claiming it is then sharp.

### How much of the two programs can run identically?

Let $\rho=\mathcal N(|q-p|)/2$. Then $1-\rho$ is the **largest probability of executing an identical causal subprogram** in a decomposition
\[
 P=(1-\rho)C+\rho P',\qquad Q=(1-\rho)C+\rho Q'.
\]
This is an environment-independent decomposition over complete programs, with a coin drawn before the first action. It makes no assertion about whether two realized physical trajectories could merge later.

**Proof.** Put an upper bound $\min(p,q)$ at each leaf on any shared submass. Propagate capacities up the tree by summing over actions and taking a **minimum** over replies. At an action allocate the available shared mass among children up to their capacities. At a reply every child must accommodate the incoming mass. This recursively attains the root capacity. Subtracting this shared submass from each program leaves nonnegative causal masses, so both residuals normalize when $\rho>0$. The root capacity is the minimum over reply trees of the sum of the smaller masses. On each tree both original totals are one. Thus that minimum is $1-\mathcal N(|q-p|)/2$.

**An implementable shortcut.** A large model can expose any such decomposition by construction, possibly with a larger residual fraction $s\ge\rho$. For instance, enable one memory-dependent override with a private coin of probability $s$ at the start. Both programs can depend on all later receipts. We have $|\Delta|\le s$. A cost of $s$ or more in the same service units rules out a strict win from this edit on this horizon alone.

For $R\ge1+s$ run $P$ except on a fraction $e=s/R$ on which the candidate residual $Q'$ runs. Indeed $d_+\le s q'$ and $(-d)_+\le p$. The sampler therefore covers $|d|/R$. There is no need to enumerate image trees if the component probabilities along the actual tape can be computed. The extra fraction is optimal if one admissible response tree puts the whole new residual on paths absent from $P$. On that tree a subset with $P(S)=0$ and $D(S)=s$ forces $e\ge s/R$. With more overlap the optimum can be smaller. If $s=0$ no trial is needed. Identical distributions cannot establish positive value from the edit on this test.

**Example.** Both programs issue a fair first bit $a$ and see a binary reply $y$. The old always sends zero next. The new remembers the first bit and sends one with probability $1/4$ when $a=y$, zero otherwise. Score the final physical flag. With $R=2$ the smallest worst bias is $[1/8-e]_+$. The tree $y=a$ forces this cost through the two missing leaves. With probability $1/8$, run the rule that always sends one on a match. Otherwise run the old rule. This eliminates the bias. When $y$ always differs from $a$ the actual decision gap is zero. The worst-tree calculation alone cannot tell which environment the actor has reached.

### What can a single continuing actor actually measure?

The global tree can be unaffordable. There is a different, local way to bound what is missing. On a paid actual prefix let $W=(q-p)/m$ and compute in addition to $Z$

\[
 B=(-W)_+-\tfrac12\min(|W|,R).
\]

Suppose $m\ge r p$ for a known $r>0$. Then, conditional on this start,

\[
 \boxed{\mathbb E B=\tfrac12\sum_x w(x)(|d(x)|-Rm(x))_+,\qquad
 \mathbb E[Z-B]\le\Delta\le\mathbb E[Z+B].}
\]

Indeed every negative term of $d$ lies on covered paths, and the weighted positive and negative masses are equal. The expected first term of $B$ recovers half of the *entire* absolute difference even when some positive mass is unreachable under the sampler. Subtract the measured covered part. The remaining absolute mass gives the two bias bounds by centering. A single $B$ can be negative. Do not clip individual allowances or read them as pointwise error bars. With $m=p$ and $R\ge1$ the expectation reduces to half the remaining positive excess above $(1+R)p$.

On successive nonoverlapping opportunities, choose the programs and sampler before each trial. The endpoint reports $Z-B$ and $Z+B$ lie respectively in $[-1/r,R]$ and $[-R,1/r]$, by separating the signs of $W$. At a prespecified $n$, using common bounds $R,r$, a valid interval for the average conditional contrast at the reached starts is
\[
 \left[\overline{Z-B}-h_n,\ \overline{Z+B}+h_n\right],
 \qquad h_n=(R+1/r)\sqrt{\frac{\ln(2/\alpha)}{2n}} .
\]
Apply conditional Hoeffding separately to the two one-sided errors. For successive looks and new comparisons use the [prospective error allocation](../../Meta/FINDINGS.md#what-can-one-continuous-record-certify-about-a-repair). Register the next trial before issuing it. A weighted average with predictable weights needs its own bound. Under proved zero bias one can use $Z$ alone with range $R$.

**Decision rule.** If either endpoint settles the decision against the common fee, stay or propose the corresponding edit. If uncertainty is dominated by sampling variation, more ordinary receipts can help. If coverage prevents the decision, choose a legal sampler that changes coverage and score subsequent starts. With fixed precision $\tau$ and trial count $n$, one sufficient design uses $\beta+R\sqrt{\ln(2/\alpha)/(2n)}\le\tau$. Compare the actual costs across admissible widths. Optimizing the probe fraction at fixed width does not minimize total learning time. Retain every failure. A gap from earlier starts only transports under a stated stability hypothesis.

**What remains unidentified.** Two worlds can agree at every issued or permitted action and disagree arbitrarily after an excluded command. If a terminal flag for such a command reverses the ranking, increasing the count of ordinary receipts cannot decide it. A new accessible proxy needs an externally justified link to the protected consequence. The [indirect observation test](../../Meta/FINDINGS.md#can-a-successful-avoidance-still-teach-what-was-avoided) specifies this missing link. Even perfect mean estimation cannot reveal both potential outcomes of a unique encounter. Repeatedly installing the winner can also change the distribution of subsequent starts. A [finite test with anonymous addresses](LAW_BINDING_AUTHORITY.md#5-can-a-source-discover-a-transferable-rule-without-object-labels) separates the bits needed to act from the extra bits needed to know when the evidence suffices.

**Checks and prior methods.** The [audit](../checks/causal_audit.py) compares the formulas to a linear program with free sampler realization masses, a free report center and a separate bounded score for every terminal record. The optimizer sees all 64 reduced deterministic two-step worlds. For six policies, all ordered pairs, four widths and four intervention fractions, all 576 bias comparisons agreed to $10^{-8}$. The minimum fractions at two bias allowances agreed in all 288 cases, including 90 infeasible budgets. The priced recovery formula agreed with the separate optimization over priors and scores in 180 finite comparisons. The common subprogram construction passed 156 policy pairs. Delayed cue checks covered 216 cases. The [source replacement diagnostic](../results/instruction/TRANSFER.md#does-the-internal-score-measure-transfer) uses existing measurements with no simulated counterfactual.

Related work addresses [minimax off-policy estimation](https://arxiv.org/abs/2101.07781), [safe data collection for policy comparisons](https://proceedings.mlr.press/v162/wan22b.html), [partial identification with smoothness](https://proceedings.mlr.press/v235/khan24b.html), and [contextual Shtarkov sums](https://arxiv.org/abs/2410.03849). Here the target is the exact bias of a bounded single-trial contrast in a finite response tree with a protected incumbent fraction. No general priority or empirical performance claim follows.

## What must survive when the editor can edit itself?

**An unchanged decision question.** A proposal can change how the *next* proposal will be generated. Treat each such generator with its actual downstream writes and actions as one complete program through a declared deadline. The [comparison of ledgers](../../Meta/FINDINGS.md#what-must-remain-comparable-when-the-observer-edits-itself) already explains why changing the terminal test can produce spurious progress. Here even a fixed score can be biased when the editor controls which receipts count. Protect the externally readable consequence, trial assignment, timing, record of omissions and the comparison rule through each test. Their implementation can move if the replacement is verifiably equivalent.

### The price of seeing the score before committing

On one fixed start let $Z$ be a signed comparison report of mean $\mu$, and $V$ the information the editor sees before deciding whether to count the report. For a gate $I(V)\in[0,1]$ the exact largest unearned expected credit is

\[
 \boxed{\sup_I\mathbb E[I(V)(Z-\mu)]
      =\tfrac12\,\mathbb E|\mathbb E[Z\mid V]-\mu|.}
\]

Condition on $V$ and select the positive deviations. Their mean equals half the absolute deviation since the signed mean is zero. This quantity vanishes for every gate precisely when the conditional mean stays fixed. Full visibility can cost one quarter of the report range, attained with equal probabilities on its endpoints. Indeed at mean $\mu$ the endpoint mixture maximizes the positive part by convexity. An editor that repeatedly counts favorable receipts and suppresses the others can therefore manufacture linear expected credit from mean-zero tests. A failed experiment cannot simply disappear from the denominator.

**An exact cost of compression.** Suppose the raw score is $s\in[0,R]$ and a record must reproduce it in expectation using $K\ge2$ possible visible levels in this interval. At fixed $s$, apply the gate calculation to the rounding error. In a gap $[l,h]$ the least possible premium is
\[
                    \frac{(s-l)(h-s)}{h-l}.
\]
The line through the neighboring values of $(z-s)_+$ lies below that function at every available level. Mixing the two neighbors attains the bound. Both endpoints of the full interval are compulsory, so the largest gap is at least $R/(K-1)$. Equal spacing attains the minimum possible worst premium $R/[4(K-1)]$. For a binary rounding signal passed through a channel, the premium is multiplied by the TV distance between the two conditional laws of the visible signal, by direct subtraction of the two weighted terms. Hiding the rounding coin alone does not hide a visible rounded score. Removing rounding bias alone does not remove selection on the original evidence.

### One common record for the founder, parent and candidate

Use the [single-path audit](#when-the-edit-changes-the-physical-path) for $J\ge2$ registered programs. For a common width $R$ cover the leaf demand $\max_i p_i-\min_i p_i$ by $R m$ so all pairwise reports can be unbiased. The raw potentials are $z_i=p_i(x)(Y-1/2)/m(x)$, up to any common offset. At a sampled leaf $\max z_i-\min z_i\le a=R/2$. Draw a private $U$ uniform on $[0,a)$ and write the subset
\[
 S=\{i:z_i-\min_j z_j>U\},\qquad
 \widehat Z_{ij}=a({\bf1}_{i\in S}-{\bf1}_{j\in S}).
\]
If the subset is empty choose a fixed nontrivial subset or its complement by a second fair draw. These replacements have zero mean. Conditional on the potentials, the report mean is $z_i-z_j$. On every receipt $\widehat Z_{ij}+\widehat Z_{jk}=\widehat Z_{ik}$. Independent clipping can violate this identity. For instance clipping the two successive differences of one and the total difference of two at one gives a discrepancy of one.

**Sharp width.** Require a fixed decoder, no other leaf information, pairwise magnitudes bounded by $a$, exact consistency of sums and conditional unbiasedness for every allowed vector. The universal alphabet needs exactly $2^J-2$ symbols. The construction suffices. For necessity take potentials $a{\bf1}_S$ for any nonempty proper subset $S$. Every cross-cut difference saturates its bound, so every possible decoded report must give that difference exactly. Consistency fixes all remaining differences. Different subsets force different messages. These vertices arise in an actual experiment. Let the sampler choose a uniform nontrivial subset as its action. Program $i$ chooses uniformly among subsets containing $i$. At $Y=1$ the potentials are precisely the indicators with $R=2$. Thus a three-program comparison needs six symbols, or three fixed bits in this worst case. This counts the report alone. For integer grids the threshold is a finite lottery. General widths need priced precision, and program identities, coins, counts and safe disposal remain charged.

### A certificate across edits

Run a block of $n_k$ nonoverlapping trials for edit $k$ with the founding comparator $P_0$, current program $P_k$ and proposed child. Programs and the external question are fixed before the block. Register every trial and score each pair on every trial. Include abstentions using the same rule. Histories may change. Use the mean of the conditional service values on the actual starts in that block, denoted $U_k(P)$. Each comparison uses its own start's counterfactual continuation through the specified deadline. Define $P_{k+1}$ to be either the parent or the child as chosen after the block.

For predetermined block size and common width $R_k$, use
\[
 r_k=R_k\sqrt{\frac{\ln(6/\alpha_k)}{2n_k}},
 \qquad \sum_k\alpha_k\le\alpha .
\]
Conditional bounded differences and a union bound cover all three pairwise means at every registered block with probability at least $1-\alpha$. The fixed list can be read **after** the block since all three comparisons were protected. New candidates need new evidence. A child cannot choose its own accounting window retrospectively. Let $l_k$ be the selected child-over-parent mean report minus $r_k$, or zero on staying. Charge any additional proved bias. Separately require the protected obligations, including [the ability to judge permission](LAW_BINDING_AUTHORITY.md#three-bits-for-prediction-and-eight-for-permission), to pass.

Put $G_k(P)=U_k(P)-U_k(P_0)$. On the same event, for $N$ blocks indexed $0,\ldots,N-1$,

\[
 \boxed{G_{N-1}(P_N)\ \ge\ \sum_{k<N}l_k-
 \sum_{k=0}^{N-2}\left[G_k(P_{k+1})-G_{k+1}(P_{k+1})\right].}
\]

This follows by telescoping exact parent differences before replacing them by lower bounds. A positive intervening drop measures how much advantage the next starts took away. Bound it above by the old upper and next lower comparisons of the same program against the founder. Use the direct last-block comparison as well. Common changes in absolute difficulty cancel. A cycle of three programs can show three local gains of one when only the next program at each stage scores one. Returning to the founder still gives zero total gain. If all starts and the reference value function are unchanged the drift term vanishes, so improvements exceeding a fixed positive margin cannot occur forever on a bounded score.

The guarantee concerns tested starts and includes the founding program's continued executability. It neither promises discovery of better programs nor certifies the next unvisited world. An edited evaluator capable of hiding trials, modifying the source of assignment or deleting the founding comparison breaks the premise. The [finite checks](../checks/causal_audit.py) cover 3,900 potential vectors, 729 two-output leakage channels with their input mixtures, 28 rounding linear programs and all 19,683 three-stage tables with three score levels and a fixed three-program cycle.

When the founder can no longer run, a [finite joint model](RETIRED.md) can bound the old cumulative score on each covered path. This requires a warranted joint support and changes the target from a mean on reached starts to a pathwise comparison. The [retired reader](../results/pb_gcfa/online/RETIREMENT.md) exploits a private request to preserve physical actions.
