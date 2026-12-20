# When a retinal feature can be transported

## Prediction before measurement

[S9](../results/REPORT.md) learns a response from six directional extrema per visual channel. [R1-B](../checks/mechanisms/exp_route1_hsic_and_multianchor.py) applied a bilinear impulse to six-dimensional input terms built from *known* body points. Check which quantities actually transform with the body before changing the planner. The [three axioms](../../Meta/META_THEORY.md) require measuring the effect of replacing one representation by another under the same action and information budget.

Write $z=x+iy$ for a pixel, $\nu$ for an appearance-weighted probability measure on the image and $c=E_\nu z$. The point
$$A_\nu(u)=\frac{E_\nu z\exp(\beta u^\top(z-c))}{E_\nu\exp(\beta u^\top(z-c))}$$
obeys $A_{g_\#\nu}(u)=b+R A_\nu(R^\top u)$ for $g(z)=b+Rz$. The identity follows by substituting $g(z)$ and canceling the translation. S9 kept $u$ fixed. It compared two *different* material directions after rotation. This error can survive perfect segmentation. A disk gives an extreme example. The feature can stay completely still although a marked material point would move.

Use the third-order centered harmonics
$$m_j=\frac{E_\nu |z-c|^3\exp(ij\arg(z-c))}{E_\nu |z-c|^3},\qquad m'_j=e^{ij\theta}m_j.$$
For $m_1\ne0$ its phase provides a frame. For a stronger harmonic $k$ use the invariant offset $\arg(m_k\overline{m_1}^{\,k})$, estimated on calibration frames, and take the root nearest the coarse frame. On the correct branch the angular error is divided by $k$. A perturbation $|\delta m_j|\le \epsilon_j<|m_j|$ changes its phase by at most $\arcsin(\epsilon_j/|m_j|)$ by tangency to the noise disk. If the summed phase errors of the fine measurement, offset and $k$ times the coarse measurement reach $\pi$, the branch is uncertified. A symmetric body may have no oriented frame at all. In that case the observable quotient can retain multiple equivalent orientations.

For a covariant frame $R_\nu$, $B_\nu(u)=A_\nu(R_\nu u)$ obeys $B_{g_\#\nu}(u)=gB_\nu(u)$. Measure the indexed point error under a quarter turn and under actual contact separately. The former checks covariance, the latter includes occlusion, physics and sensor errors. Identical images used to fit a decoder cannot certify its control utility.

## From substitution to an intervention

For a body under planar motion write the relative approach $r=R_\nu^\top(p-c)$ and free displacement $d=R_\nu^\top \Delta p$. The smallest local response experiment compares the distribution of measured body motion under different free displacements from the same view. A stationary visual target can have small prediction error for every probe if contact is rare. Measure the *difference* between two motor interventions. Hold the scene and initial velocity fixed. Test signed angular response conditional on movement, response magnitude and the distance between predicted and realized pairs. Score a held-out fixed scene panel as well as the actual control decisions.

The dense control is the [released LeWM](https://huggingface.co/quentinll/lewm-pusht) using its [five-command convention](https://github.com/lucas-maes/le-wm/blob/main/config/eval/pusht.yaml). Retain a fixed-slot comparison, a geometry deletion and a matched generic predictor. Absolute comparisons must specify any difference in pretraining, rendering, compute and state access. A fitted readout is an assay of accessibility, separate from native planning. No auxiliary simulator state enters training or action selection.

## What the pilot refuted

The moment construction builds on classical [orientation by complex moments](https://arxiv.org/abs/1010.4203). Its value here must come from an improvement under intervention. It cannot be claimed as a new way of orienting shapes.

On development seed 41, a quarter turn gave an indexed point discrepancy below $10^{-12}$ body radii, while some estimated inter-frame turns on nearly stationary bodies approached $2\pi/3$. This is possible because the quarter-turn test transports the contaminating mass too. Let $\nu'=(1-\delta)\nu+\delta\delta_z$ and initially center $\nu$ at zero with third absolute moment $r^3$. Before recentering the contaminant's fraction of the new moment denominator is
$w=\frac{\delta |z|^3}{(1-\delta)r^3+\delta |z|^3}.$
At $\delta=10^{-3}$ and $|z|/r=10$ this exceeds one half. Recentering changes the formula but cannot make influence uniformly bounded as distance grows. We test two passes of radial trimming at 2.5 weighted median radii. This is a chosen estimator of one compact connected patch. It can discard an actual remote component. The ablation compares measured changes to true turns on the held-out episodes in the [sealed audit](../checks/rotation_audit.py). No state enters the predictor. The test includes the errors at loss of visibility.

## Which interaction is identifiable?

The local optical model fits $d_t=b a_t+c a_{t-1}+f(p_t-p_{t-1})$ from observed commands and pusher motion. This regression has a physical motivation. Eliminating the scalar velocity from $d_t=b a_t+h v_t,\ v_{t+1}=g a_t+f v_t$ yields $c=hg-fb$. Isotropy, free travel and a fixed sampling interval are additional hypotheses. The fit pools axes and uses four iterations discarding the largest fifth of the current residuals. At startup the previous command and motion are zero. At replanning they are actual measurements.

In the accepted child's frame the view supplies relative position $r$, normalized drive $u$, and six optical sites $s_j$. The center and frame evolve by a planar translation and rotation. A gate proportional to $\max_j \exp(-\|r+u-s_j\|^2/w)$ localizes the learned impulse. The fields are fitted to the next visible center and unit complex phase. Zero drive gives zero transmitted impulse. This specializes the old peer architecture to planar contact. The test uses the root, retrospective mitosis on appearance-matched windows and one selected peer. It does not infer an arbitrary scene graph.

**Deletion test.** Let $A(r,u)$ map the planar drive to a local response, and $b(r,u)$ multiply the explicit torque. Then
$A(r,u)u+b(r,u)(r_xu_y-r_yu_x)
=\left[A(r,u)+b(r,u)(-r_y,r_x)\right]u.$
An unrestricted field closed under this operation absorbs the entire cross term. A finite network may still gain sample efficiency. A test that deletes only the explicit product cannot demonstrate that torque was discarded. Likewise a single site at the center does not remove orientation if the frame survives. A fixed two-track readout on the same channels can implement the same state whenever the same child always grows. A growth advantage needs variability in the surviving dependencies and a measured cost of retaining them.

## The time argument of a prediction

The earlier controller compares the last predicted descriptor with the target image at each replan. The descriptor contains sines and cosines at four spatial frequencies for each projected material site and for the root. It never reads the simulator goal vector. Each matched plan considers $H=20$ commands and executes $k=5$. Only 40 motor commands are available. The last three replans therefore evaluate the target beyond the physical trial.

Let $a$ range over a shared finite proposal set. Write $J_d(a)$ for true conditional expected loss at the deadline, $\widehat J_d$ for the fitted loss there and $\widehat J_H$ for the fitted loss at a longer horizon. Let $\epsilon=\sup_a|\widehat J_d(a)-J_d(a)|$, $\delta(a)=\widehat J_H(a)-\widehat J_d(a)$ and $\eta$ be the optimizer gap for the long score. Subtract and add the two fitted scores at the chosen and optimal proposals to get
$J_d(\hat a_H)-\min_a J_d(a)
\le 2\epsilon+\max_a\delta(a)-\min_a\delta(a)+\eta.$
The middle term vanishes when the horizon only adds a common offset. It can dominate even with perfect physics. For instance, two allowed controls can visit the desired observation at opposite times with no option to wait. The bound concerns the sampled proposal set. It does not guarantee that the proposal set covers a good plan. For adaptive CEM only the random draws are paired. Elite updates can diverge when costs differ.

The paired intervention keeps the solver, learned parameters, proposal shapes, random numbers and current state measurement fixed up to the first differing decision. It scores only the first $\min(20,40-t)$ physical commands of the proposed plan. If errors remain large, a short horizon alone cannot explain the observed failures.

## Connection to the larger goal

These measurements separate five obstructions. A full-rank code can lose the sign of the conditional response. An exactly covariant code can select the wrong optical mass. A low average error can coexist with a multimodal branch error that changes the next action. A smooth representation can give a singular action derivative before contact. An accurate model can optimize the response at the wrong time. The resulting experiments are conditional tests. None proves a universally sufficient representation.

For a sharp lower bound, consider a family of admissible probes under which two histories have identical observable laws before a commitment. A common prediction of two deterministic responses $y_0,y_1$ incurs worst-case norm error at least $\|y_0-y_1\|/2$ by the triangle inequality. A physical intervention must separate the histories before a smaller tolerance is achievable. If Nature also draws a fresh independent fair mode after commitment, no amount of stored history predicts the mode with error below one half. Predicting the full conditional distribution can be exact. This distinguishes the problem of long-horizon distributional consistency from pathwise zero drift on a fresh random draw.

## A failed transfer of the action metric

The [original action-pullback argument](JEPA_CAUSAL_QUOTIENT_THEORY.md#section-4) uses the derivative of the response of interest. Test whether the cheaper free-root metric suffices. For the calibrated linear free response and a stack of action knots $a$, write $L\delta$ for the stacked root position changes over the next $h$ ticks, holding the observed initial motion fixed. Then
$M=L^\top L/h,\qquad \delta^\top M\delta=h^{-1}\sum_{t=1}^h\|\Delta p_t\|^2.$
A nonzero direct coefficient gives full column rank for complete knots by triangularity. Given a nonnegative terminal loss $J$ and gradient $g$, minimize the linearized loss subject to moving by at most one visual radius $r$ in this norm, stopping short of a negative linearized loss. The minimum-motion step is
$q=g^\top M^{-1}g,\qquad
\delta_*=-\min\{J/q,r/\sqrt q\}\,M^{-1}g,\quad q>0.$
Indeed $|g^\top\delta|\le\sqrt{q\,\delta^\top M\delta}$ with equality in the stated direction. For $q=0$ take the zero step. This calculation is before action clipping. The implemented solver clips each proposed knot to its actuator bounds and retains the best scored trajectory. An isotropic comparator substitutes $\mathrm{tr}(M)I/\dim M$ with the same starts and candidate count.

**Why the substitution can fail.** A contact derivative $B$ maps root displacements to changes of the task-relevant descriptor. The local task metric is $L^\top B^\top B L$, which may vanish on an entire free-motion direction. To justify replacing it by $M$, one needs a two-sided bound on $B$ restricted to the reachable image of $L$. For instance let $L=\mathrm{diag}(1,\kappa)$, $B=\mathrm{diag}(1,1/\kappa)$, $\kappa>1$. The composed response is the identity. For $J(a)=\|a\|^2/2$ and $a=(1,1)$, an inactive radius constraint gives isotropic next loss $1/4$. The free-metric next loss is
$\frac{1+\kappa^4}{2(1+\kappa^2)^2}=\frac14+\frac{(\kappa^2-1)^2}{4(1+\kappa^2)^2}.$
This counterexample refutes universal improvement. It does not identify the empirical cause. The [crossed runs](../results/rotation/ROTATION.md) also show why success counts alone cannot certify speed. A gradient requires reverse trajectories, memory traffic and per-step dispatch. Measure those costs.

**Next distinction.** If the descriptor has zero derivative throughout a neighborhood of a plan with no contact, changing a positive definite metric cannot leave that neighborhood by local descent. If contact is already present, the actual contact derivative may give a usable descent direction. Separate initiation from refinement using paired initial proposals and the same action budget. Test the derivative against physical finite interventions before trusting a metric induced by the learned predictor.

## Which sign failed?

Let $S_0$ be the sign of the directional derivative and $S_1$ the sign of the model's finite cost change. Let $S_2$ compare the predicted objective evaluated on the two actual terminal images, and $S_3$ compare the two physical endpoint errors. Resolve a tie with an independent fair sign per node. Reuse the same sign for both comparisons touching that node. Then $K=\sum_{i=1}^3 \mathbf1\{S_{i-1}\ne S_i\}$ gives the exact identity
$P(S_0\ne S_3)=P(K\text{ odd})
  =\sum_{i=1}^3 P(S_{i-1}\ne S_i)-2P(K\ge2).$
It holds sample by sample before averaging. Two errors can cancel. A good endpoint score does not by itself certify either the intermediate model or its cost function. If a system predicts before seeing the tie coin at the final node, its unconditioned agreement cannot exceed $1-P(\Delta_{\rm physical}=0)/2$. These bounds address a particular decision and measurement protocol.

On the [paired physical tests](../results/rotation/ROTATION.md), 98 of 144 interventions produced exactly equal physical endpoint errors under the two signs, so the aggregate ceiling is $95/144$. On the 46 effective pairs, the mean per-seed agreement between the derivative and the model's own finite difference was above 97% for both the full contact model and the released reference. Differences emerge later. The contact model's own cost ordering also disagrees with the physical ordering on about one fifth of effective pairs. The possible explanations include pusher motion in the descriptor, visibility and object orientation error. This comparison alone cannot separate them.

**[Follow-up](INTERVENTION.md).** At fixed start and actuation budget, estimate the probability of reaching a non-flat response before the deadline. Compare methods by effective physical responses per unit cost and by conditional sign quality on a common panel. Optimizing only the second quantity can improve reported conditional accuracy while leaving most probes uninformative.

Codex assisted with the derivations, adapter, experiments and verification. No blind-review status is claimed.
