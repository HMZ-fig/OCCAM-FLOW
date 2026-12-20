# What should grow after the actuator?

[Port, cut and edit](../../Meta/META_THEORY.md#21-three-axioms) · [Single-frame observer](ARCHITECTURE.md) · [Measurements](../results/native/REPORT.md)

## The question that distinguishes a second flow

The root issues a command. A second row is useful if it carries a distinction that the first row cannot affordably preserve and that changes the observable answer to an intervention. A rigid object is one possible carrier. A hidden condition can serve the same purpose. There is no requirement that a row correspond to a noun.

Fix the initial motor boundary. Vary the context C and the action A independently, recording the same response word Y in all four cells. Conditioning on a common past is implicit. The two directions of accountability are an incoming effect on the actuator and an outgoing effect of its command on its surroundings. A kinematic actuator can carry the latter even with identically zero recoil. Define the crossed difference of a response function f by

\[
 D_{c,c',a,a'}f=f(c,a)-f(c,a')-f(c',a)+f(c',a').
\]

**Port.** Every additive response \(g(a)+h(c)\) disappears. The converse holds on a product support if every rectangle has zero contrast. Fix a reference \(c_*,a_*\), apply the equality on its rectangle and write \(g(a)=f(c_*,a)\) and \(h(c)=f(c,a_*)-f(c_*,a_*)\). A pure copy of an actuator with a context-independent path cancels even when its evolution under a command is nonlinear. An independent screen cancels under matched randomness if its contribution is additive. Occlusion and nonlinear mixing can violate this premise. A rigid object carried identically under all contexts can be useful despite zero interaction. Retain the ordinary outward and inward tests for such cases.

**An identity.** For independent draws \(C,C'\) and \(A,A'\) and square-integrable f, let
\[
 f_* = f-\mathbb E(f\mid C)-\mathbb E(f\mid A)+\mathbb E f.
 \qquad
 \mathbb E\|Df\|^2=4\mathbb E\|f_*\|^2 .
\]
The additive terms cancel. Every cross term between two cells of \(Df_*\) vanishes by independence or by conditioning on the one common argument. This gives a data-level test of the interaction term without identifying a physical body. In the [implemented sampler](../benchmarks/crossed_actions.py) actions are opposites. The cancellation is exact, but the independent-draw factor four need not apply. With two fixed equiprobable signs the statistic instead isolates their signed difference.

**Cut.** Put \(T(C)=\tfrac12[f(C,a)-f(C,a')]\). At a fixed root code S and candidate W, the ideal reduction in squared error for this response is
\[
 \mathbb E\|T-\mathbb E[T\mid S]\|^2-\mathbb E\|T-\mathbb E[T\mid S,W]\|^2
 =\mathbb E\|\mathbb E[T\mid S,W]-\mathbb E[T\mid S]\|^2 .
\]
Orthogonality of successive conditional expectations proves the equality. Iterating with nested information sets telescopes. A copy of S cannot earn a second payment. For a complete menu, merge two histories only if the needed response functions agree to the admitted tolerance. This is the operational reason to search for a compressed context. An approximation can still lose information needed for another menu, a longer continuation or subsequent filtering.

**Edit.** Replace ideal regressions by fitted predictors and charge representation, route and update costs. For a residual target r and proposed increment p the exact improvement is
\[
 G=2\langle r,p\rangle-\|p\|^2,\qquad
 \lambda_*=\frac{[\langle r,p\rangle]_+}{\|p\|^2},\qquad
 \max_{\lambda\ge0} G(\lambda p)=\frac{[\langle r,p\rangle]_+^2}{\|p\|^2}.
\]
Take zero at zero denominator. Divide by \(2\eta^2\ln2\) for a fixed isotropic Gaussian code. This bounds the value of correcting amplitude alone. Fit any deployable scale on an independent split. The hindsight optimum is a diagnostic ceiling.

## Two distinct sources of duplication

1. In a single observation use \(F_{\rm rem}=F(o)-g_0(Q(s_0))\). The [self-field mapper](../model/conditional_read.py) is conditioned only on the current quantized root. Fit it by regression onto frozen local features. Attenuate addresses with large root evidence before the next normalization. A conditional mean removes only what is predictable in its function class. It can also subtract a correlated part of the environment. Neither perfect removal nor preservation is automatic.
2. Within a trajectory subtract temporal means, then project each candidate's variation away from earlier readings. Score the residual variation at fixed resolution. Separately fit a map B from prior response contrasts X to the candidate contrast d on calibration examples. On a distinct block compute \(r=d-XB\) and \(p=\hat d-\hat X B\). The predicted increment has no access to observed future X. A response-level diagnostic differs from explaining the entire current state. Always test both on separate data before drawing conclusions about clones. A linear projection cannot exclude nonlinear copies. Deleting a predictable component can also delete a genuine physical effect. The crossed intervention distinguishes predictive overlap from a contextual change of the action law.

## A horizon counterexample to retain in the manuscript

Let \(Y=Z_{t+h}\), \(X=Z_t\) in the same representation, \(m(X)=\mathbb E[Y\mid X]\). Then
\[
 \mathbb E\|Y-X\|^2-\mathbb E\|Y-m(X)\|^2=\mathbb E\|m(X)-X\|^2.
\]
The difference is strict precisely when the conditional mean differs from the copy on a set of positive probability. The predictor m has no action input. It can beat a copy at every horizon while tying all candidate commands. In the [three initial fits](../results/native/REPORT.md), all three measured positive skill at each five-step sample through 25. Only 5 of 150 clean trials succeeded under full search. That is a counterexample to the sufficiency of the sampled horizon. It does not identify the exact conditional expectation learned by the network or establish that the policy was uniformly random.

On a fixed contact subset, write \(e=Y-p(A)\) and \(\delta=p(A)-p(A^\pi)\) for an independently substituted action word. Then
\[
 R_{\rm do}=1-\frac{\mathbb E\|e\|^2}{\mathbb E\|e+\delta\|^2}
 =\frac{\mathbb E\|\delta\|^2+2\mathbb E\langle e,\delta\rangle}
 {\mathbb E\|e+\delta\|^2}.
\]
A constant predictor gives zero if the denominator is positive. A clone of the hand can score highly. A wrong, action-sensitive predictor can score negatively. A zero denominator is undefined. This is a frozen substitution diagnostic. The physical outcome observed under A is not an observation under \(A^\pi\). A signed finite intervention requires actually rerunning the world. The conditional response score and the skill of decoded orientation test different failure modes.

## Which modeling consequences actually follow?

- **Scale.** Squared prediction error admits a trivial zero-cost constant solution when both endpoints can shrink. An invertible change of variables shifts both differential entropies in mutual information by the same expected log Jacobian. For a nonsingular covariance, the Gaussian differential entropy is an upper bound given that covariance. Unit marginal variances still permit a singular joint covariance. A three-frame centered series has rank at most two, so a 32-dimensional temporal log determinant cannot be fixed by scaling. Variance floors are a finite-resolution safeguard. They cannot by themselves ensure noncollapse or exclude nuisance channels. [LeWorldModel](https://arxiv.org/pdf/2603.19312) uses Batch Normalization, a distributional regularizer and adaptive normalization in the predictor. A display intervention on a full model does not identify the causal effect of the regularizer.
- **Action as operator.** If a transition is differentiable, \(f(s,u)=f(s,0)+J_u f(s,0)u+o(\|u\|)\). A state-dependent linear action map is natural. Bilinearity needs an additional local approximation of the Jacobian in s. Concatenation followed by a nonlinear network can represent interactions too. Ordered action words compose without requiring a Lie group.
- **Prefix prediction.** [Fast LeWorldModel](https://arxiv.org/abs/2606.26217) queries multiple action prefixes from a common observation. Data processing for a shared channel gives nonincrease. Geometric decay needs a uniform contraction coefficient below one. Distinct commands can select different kernels. The current 25-command planner uses five learned transitions, not 25. An observation-anchored prefix can avoid recursive errors but still lose information in its action representation. Compare prefix and recurrent predictions on the same measured response and charge the prefix encoder.
- **Task quotient.** Remove a coordinate from terminal cost only when its variation preserves the success criterion or the ordering required by the task. [DDP-WM](https://arxiv.org/html/2602.01780v1) uses a mask of regions differing between current and goal images. That is different from always dropping the actuator. The simulator used here tests the joint distance of both positions and a separate angle threshold. A tool can be ignored for some intermediate decisions even when its final state matters.
- **Search.** A soft temporary gate may guide finite search whereas a resident update can be skipped only when there is no necessary state change. A zero incoming message does not imply zero storage cost. [Scope-WM](https://arxiv.org/pdf/2609.33218) allocates more candidates early and reuses elite plans later. A cache is a proposal distribution with its own footprint and a risk of stale commitments. In these trials a full 25-step plan is executed before the next plan. No unexecuted suffix remains. Reuse across such boundaries requires a separate predictive justification.

The [frozen reader](../model/joint_anchors.py) implements shared spatial queries on residual evidence. The [second gate](../checks/anchor_gate.py) evaluates action substitution on recorded contact windows. [The register](THEOREM_REGISTER.md#recent-deductions-and-proposed-operators) derives the independent hand intervention and exact finite lever score. The [planner](../model/anchor_planner.py) accounts for refinements in its sample count. Codex assisted with the derivation and implementation.
