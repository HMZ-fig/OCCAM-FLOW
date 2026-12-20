# When should a finer world change an action?

[Three axioms](../../Meta/META_THEORY.md) · [Behavioral resolution](BEHAVIORAL_RESOLUTION.md) · [Fixed optical evidence](../results/pb_gcfa/response/REPORT.md)

## Decision before fitting

I fixes the observable question. Let X be the coarse view of a history, D a further instrument reading and A an issued word. The protected answer Y is the later coarse reading at the same port, in the same units. Let m and n be the conditional means given (X,A) and (X,D,A). On the logging distribution, or under a specified randomized action law, with finite second moments,

\[
 E\|Y-m\|^2-E\|Y-n\|^2=E\|n-m\|^2,\qquad E[n-m\mid X,A]=0 .
\]

Expand the square and condition on the finer observations. For fitted predictors f and g the right hand side gains the terms \(+E\|m-f\|^2-E\|n-g\|^2\). Consequently a larger network can win even with the extra input hidden. Give the same refinement network a missing-detail control. For an actual correction r to f the paired gain is exactly \(2\langle Y-f,r\rangle-\|r\|^2\) per receipt. A perfect predictor of a changing private representation cannot win by shrinking the protected answer.

**Action test.** Let L(a,d) denote expected terminal loss under a finite executable proposal set at a given X. If old proposals remain feasible, the value of receiving D before choosing is
\[
 \min_a E_D L(a,D)-E_D\min_a L(a,D)
 =\min_a E_D[L(a,D)-\min_b L(b,D)]\ge0 .
\]
Equality holds precisely when there is a common minimizer almost surely. Better prediction alone need not change a choice. If a planner uses an approximate table with uniform error e, its true excess cost over the best entry is at most 2e by adding and subtracting its estimates at the two minimizers. A logging average cannot certify e. Execute choices against the external port.

II limits each retained row. Reuse the original bounded-eight instrument 42 and its signed-byte 128-component response code. The initial graph has one motor root. One further reading can be formed in scratch. A coarse address response and its additional learned dictionary contrasts define nested views of the same RGB exposure. The embedding basis is learned and fixed before dynamics. Coarsening acts on the code. An old program can always be called with detail hidden. This experiment changes accessible response resolution, without changing simulator physics. It assumes crossed calibration exposures are available and these readings transfer. The instrument's independent confirmation minimum was 0.98212 and its additional recording minimum was 0.98613. Other instruments did not uniformly pass.

III compares executable edits on later answers. Here a frozen coarse predictor is preserved and a residual program can be appended. Test the missing-detail and full programs at matched update counts. Charge parameters and state separately. A lower error is a feasibility result. A positive net saving in physical bits also needs a costed predictive code, lifetime and implementation price. No bit-optimality claim follows from MSE.

## Rejection tests

Use the existing 88 non-leaderboard demonstration families. Assign whole families to training, selection and test before fitting, never slide across a recording boundary. Use three initialization seeds 42, 43 and 44. Fit from single images and command words only. Record external-row squared errors for 5, 10, 15 and 25 steps against copy and commands from a different family. Report root errors separately. Reject action sensitivity at a horizon if true words fail to beat both controls. Reject the need for detail if it fails to beat matched extra capacity without the detail on protected answers. A contact-conditioned permutation score on recordings is a diagnostic with selection bias. It cannot identify an intervention law.

Execute a separate short-budget closed-loop development test on held-out simulator starts with image goals. Compare identical proposals under alternative predictions, plus open-loop controls. Use independent action contrasts to test whether better predictions buy better decisions. Keep this separate from the original full-budget leaderboard, its contact, shrinkage and distractor-edge requirements, and its reserved task files. A successful development run cannot open those gates. Restrict claims to the measured interface and task.

## Executable choice of operator

A five-command block is the existing action clock. Axiom I and the **kinematic port hypothesis** permit the factorization \(R'=R+f(R,U)\), \(W'=W+c(W,R,R')\). The edge sees the whole **predicted root path**, since equal endpoints need not give equal contact. A shared prefix reader masks future inputs before predicting each of the five root samples. It has no peer input. Significant motor prediction error under contact or a benefit from a peer-to-root edge would count against this choice. The root and tentative external row are read through the original port, then expressed in its own fitted orthonormal basis. The coarse instrument exposes the slow subspaces, the fine instrument adds the eight bounded dictionary responses. These are learned basis coefficients. No metric frame is supplied.

The old response path stays callable. The finer transition adds a residual to the coarse update and evolves the extra responses. The same network at each update sees paired visible and missing versions with the same coarse target and a visibility flag. When hidden, the extra channels are suppressed at every step. The finer loss adds mean squared error on the new answers only for the visible member. This estimates the value of access for one trained predictor. It does not optimize a separate blind network to convergence. One persistent root and one provisional scratch read are sufficient to test this operator. Scratch use is charged even when a read earns no residence. This is a restricted hypothesis class, with no claim of universal graph discovery.

Use 66/11/11 families with permutation seed 8701. Choose checkpoints on selection-family open-loop errors, report untouched test-family errors once per fit. Select the finer program for forecasting only if it improves coarse external 10-step error over both alternatives on selection. Require independent confirmation on test. Quantify the additional cost. Test decisions by short-budget search for reachable goal images. An old task loss sees identical coarse answers from every method. Report the full goal separately to expose any change in the question.

## Development execution protocol

Use one start per held-out recording, with an independently seeded start time (seed 11807, at least 25 commands left). Replay the logged ten-command prefix and its sign reversal on independent simulator copies from that start. The realized future images are evaluated by the same fixed reader. Measure correct assignment of the two predicted responses to the two outcomes, half credit for ties. Condition a second table on at least one simulator contact in either branch. This test uses reset access only in the evaluator. The reverse branch need not be on-policy. These pairs are kept out of training and planning.

Use the first four selected recordings of each test family for a 44-start development panel with the recorded image 25 steps later as goal. Shared cases allow paired comparisons. At each replan use four CEM iterations of 32 proposals with four elites over 15 steps. Execute ten steps, read RGB again and repeat up to five times. A candidate uses the training mean and spread of single commands and a shared five-step perturbation plus independent per-step noise, with equal variance contributions. Test no motion, random, motor goal alone, coarse, hidden, fine with the same coarse goal, and fine with the full goal. Exact same noise within a seed, with subsequent elite adaptation specific to each arm. Every method receives the same raw start and goal images. Preserve the engine's joint hit, wrapped joint and wrapped block-only hit separately. The recorded intervention words never seed the planner. If detail improves prediction but fails to improve closed-loop behavior, report that separation.

## A finer reading can improve prediction without improving control

The distinction can be made exact using the action port alone. Fix a coarse history, sample a word A independently of D with law q, and consider a common answer Y. For two independent words A and B let \(r_d(a)=n(a,d)-m(a)\). With squared error and \(b_d=E_q r_d(A)\),

\[
 \underbrace{E\|r_D(A)\|^2}_{\text{information usable for prediction}}
 =
 \underbrace{E\|b_D\|^2}_{\text{common shift}}
 +\underbrace{\tfrac12 E\|r_D(A)-r_D(B)\|^2}_{\text{changed action contrasts}}.
\]

To prove this, condition on D and expand the squared pair difference. The cross term is the squared norm of the conditional mean. The first term on the right is independent of the word. The second is zero exactly when the refinement leaves every supported pair difference unchanged, almost surely. The identity applies to mean responses. To infer choice invariance apply it to expected **loss** itself, since a common shift in state can change a nonlinear goal loss. For a fixed goal and pair, write \(d(D)=L(a,D)-L(b,D)\). The value of seeing D before choosing between these words is exactly
\[
 \frac{E|d(D)|-|E d(D)|}{2}.
\]
Use \(\min(x,y)=(x+y-|x-y|)/2\). The value is positive exactly when both signs occur with positive probability. An action-dependent change of magnitude without a change of sign is insufficient. This supplies a testable distinction between increased sensor resolution, better dynamics and better action selection. It also shows why a blanket requirement to preserve every old choice would prohibit useful refinement.

**An executable two-word check.** For predicted response vectors \(p_+,p_-\) and measured vectors \(y_+,y_-\), the swapped mean squared error minus the matched mean squared error equals \(\langle p_+-p_-,y_+-y_-\rangle/d\) when each mean is taken over two words and d components. Thus assignment measures the direction of the modeled intervention effect. Prediction of the same future for every word yields a tie. Assignment can still be perfect with arbitrarily poor scale or a common bias. Compare to persistence as well. The prepared simulator pairs test this sign. The logging distribution alone does not supply the independent counterfactuals assumed in the population identity.

**When growth pays.** For a fixed alphabet and a fixed known decoder Q the observed code saving is a sum of log ratios. If the old and fine decoders are the true conditional laws under the same action design, its expectation per use is \(I(D;Y\mid X,A)\) bits. An extra program costing C bits with marginal cost c per use and a remaining N uses needs \(N(I-c)>C\) in that idealized stationary case. For misspecified decoders replace I by the actual expected log ratio. With only one stream, propose on old observations, freeze both predictions before the next action, randomize among feasible probes with recorded propensities, and account only later responses. Inadequate support remains uncertainty. A fixed sensor can be refined by a learned read. Persistent missing information in otherwise identical histories instead requires a new measurement or an explicitly limited claim. The present neural fit measures squared errors and parameter counts. It does not certify this code inequality.

## A finite price for the measured edit

As a separate, fixed accounting test, use one opportunity per ten commands, starting at each recording boundary and stopping when ten future commands are unavailable. Both ends have the current optical exposure and issued commands as side information. Encode the two protected external answers rounded to 1/32 units. For each integer residual e from the model's rounded forecast assign
\[
 p(e) = \frac{1-\rho}{1+\rho}\rho^{|e|},\qquad 0<\rho<1.
\]
The geometric series sums to one. The mean absolute residual is \(2\rho/(1-\rho^2)\). Estimate a common scale from the coarse model's selection data. If the mean absolute residual is a, use \(\rho=a/(1+\sqrt{1+a^2})\), with the same small positive floor on a for all experiments. The paired saving is the difference of residual magnitudes times \(\log_2(1/\rho)\), summed over both answers. This conditional code scores the same measurable answer under all views. An arithmetic coder would also have a finite termination overhead. We report ideal log lengths.

The incremental program price here is the exact number of additional stored float32 weight bits for the residual network. Count the original optical instrument as shared. The schedule is fixed independently of the test outcomes. Even granting free computation, free extra reads and a shared decoder, test whether the sum of saved bits covers sending these raw weights once. Where positive, divide this specific price by the measured saving per use to give a stationary break-even projection. This is neither a lower bound on the shortest description of the law nor a universal price of modeling. A different horizon, weight compressor or objective changes the decision.

## Follow-up after the first control panel

Seed 42 reached 24 of 44 full-goal cases but ended on target in eight. This observation motivated a separate test. Keep all original panels. Use the next four recordings of each held-out family, already used for forecasting, with no further training. These are new control tasks in known families. Report all three fits. The sample is exploratory.

**Question.** If only ten of fifteen proposed commands are executed before the next observation, which forecast should the decision be accountable for? I permits judging the actual commitment. II makes successors at the replan boundary observable. III permits the no-edit option. Assume a block of zero commands can be issued, and test whether the forecast at the commitment boundary is more useful for endpoint retention. Zero commands need not leave an inertial system still.

**Two choices.** Evaluate terminal loss at step 15 or at 10, keeping the same command tensor, noise and 128 forward rollouts. Separately keep the original elite mean or include one zero-command word within the same budget and return the best individual word over the search. The latter avoids averaging incompatible proposals. It guarantees a modeled cost no greater than the modeled null word. A two-minimum objective with equal minima at opposite commands can make their mean worse than both. If absolute cost error is at most e for the null and selected words, the realized difference is bounded above by the modeled difference plus 2e. That bound applies to the actual commitment only for the ten-step score. It implies no guarantee of better success on this task. Failure to improve the final joint hit rate rejects this practical use. Compare the full 2 by 2 design. The second factor is a proposal-and-selection rule, so this cannot isolate the effect of either of its two operations alone.

## Can a much smaller edit earn its place?

**Exploratory question after two fits.** The unrestricted correction costs 277,897,536 raw parameter bits. Does any smaller executable change to ten-command forecasts save enough under this same integer code? The ternary residual correction \(\delta\in\{-1,0,1\}\) reduces absolute integer error by one when its nonzero sign agrees with the residual, increasing it by one otherwise. Thus a candidate's entire likelihood advantage follows from two event counts. This gives an exact rule within a small candidate class.

Use only the frozen coarse kernel. The finite edit language receives the four slow readings, eight optional contrast readings, two motor and two external changes predicted by the coarse kernel. Each of 16 wires can test its rounded value above or below zero. Two such tests can be conjoined, with repeats allowed. Two five-bit test addresses, one answer bit, one sign bit and one continuation bit cost 13 bits. One final stop bit specifies the empty suffix. All options pay the same stop bit. A new edit adds one unit of 1/32 to one protected forecast component with the chosen sign on its support. Search on disjoint opportunities in the training recordings. Require a positive margin after price on training, then charge 13 bits again in the independent selection comparison as a robustness requirement. Stop at the first rejected proposal or 32 edits. Only the selected list is stored. Test this list without further changes. Compare against the very same search with detail wires ineligible. The nominal raw price assumes a shared interpreter, command input and sensor, excluding scratch, execution and search costs. This can grow the number of active correction parameters. It cannot create a new optical law or claim online growth on a single life. These panels have already motivated the question and give exploratory evidence only.

**Downstream falsification.** After examining the paid codes for seeds 42 and 43, reserve recordings 9 through 12 of each test family for a third development control panel. They have contributed to forecasting measurements. No change to the edit search is permitted. Use the same command draws and elite-mean search. Score the executed ten-step forecast. Apply integer rounding equally to both protected external responses in all arms. Compare the empty program, edits with detail hidden, edits with detail available and the full neural refinement on this same coarse goal. Do not reward the second panel's winners with a changed proposal rule. Success in code length need not produce more joint hits.
