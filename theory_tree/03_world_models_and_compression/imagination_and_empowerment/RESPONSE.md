# Which distinctions change an intervention?

[Finite cut](../../Meta/META_THEORY.md#21-three-axioms) · [Physical and predictive memory](../../Meta/FINDINGS.md#what-comes-back-after-compression) · [Original model](ARCHITECTURE.md)

## A replacement criterion for a flow

A sensor may be predictable without being controllable. A flow may also determine the effect of a switch while contributing nothing to the mean of a passive video. A memory register should be priced for the prediction it saves. Its influence on a choice needs a separate test. Use the same conditional law for both questions.

Let \(H\) be the accessible history and \(S=f(H)\) the retained state. A probe \(a\) specifies a complete feasible intervention up to a deadline, with no feedback from hidden state. Let \(Y^a\) be a fixed boundary measurement at that deadline. Choose a fixed, bounded feature \(\phi\) of the measurement, shared by every learner and insulated from training updates. For a common finite menu and strictly positive weights \(\nu_a\) measurable from S, set
\[
 m_a(H)=\mathbb E[\phi(Y^a)\mid H],\qquad
 m_a(S)=\mathbb E[m_a(H)\mid S],\qquad
 P_\nu x_a=x_a-\sum_b\nu_b x_b .
\]
For adaptive probes use complete policies as the menu items. Without repeatable resets or intervention coverage these counterfactual moments need identification assumptions. Changing the sensor across candidates invalidates the comparison.

For any forecast \(f\), writing \(e_a=f_a-\phi(Y^a)\), the prediction error splits exactly,
\[
 \underbrace{\sum_a\nu_a\|e_a\|^2}_{\rm total}
 =\underbrace{\|\mathbb E_\nu e_a\|^2}_{\rm common}
 +\underbrace{\tfrac12\sum_{a,b}\nu_a\nu_b\|e_a-e_b\|^2}_{\rm response}.
\]
The last term is \(\|P_\nu e\|_\nu^2\). It removes any displacement shared by all outcomes in that history. It cannot by itself reconstruct a common state needed for a future interaction. Maintain the absolute predictive state when that distinction matters. A sensor that learns to vanish would make both terms zero. Fixed boundary targets prevent that particular solution.

**Conditional gain.** If a candidate flow adds a cue F, the Bayes reduction in total risk is \(\mathbb E\|m(S,F)-m(S)\|_\nu^2\). The reduction in response risk is exactly
\[
 G_{\rm act}(F\mid S)=\mathbb E\|P_\nu[m(S,F)-m(S)]\|_\nu^2 .
\]
Condition on the richer information, expand the square and cancel the cross term by zero conditional mean. The projection commutes with conditioning because the menu and its weights are already known given S. Thus \(0\le G_{\rm act}\le G_{\rm total}\). A predictive cue need not change any relative response. A response gain licenses using the cue as evidence. It does not prove that the cue is an independent physical cause. To test the latter, perturb its putative source separately. For fitted models include the difference of excess risks and test generalization.

**Silent collapse has a measurable cost.** If the conditional means differ after projection, a predictor constant across actions incurs excess response loss \(\mathbb E\|P_\nu m(H)\|_\nu^2\) over the unrestricted optimum. If histories merge, the corresponding loss is the discarded conditional gain. For finite measurements a complete indicator basis identifies the distribution, including mixtures. An equivalent basis of signed Boolean characters gives the same information by orthogonality. A partial basis can miss a mode. Predicting a point and applying \(\phi\) to it can fail even at the optimum since \(\phi(\mathbb E Y)\) need not equal \(\mathbb E\phi(Y)\). The actuator must excite the distinction within the tested horizon.

## When a good forecast changes an action

Take a query \(v\) known before selection. Minimize the expected linear score \(\langle v,m_a\rangle\), which includes squared distance to a goal feature g when all observed features have unit norm, with \(v=-2g\) and a common constant. A forecast of a mean inside the unit ball must retain the expected squared norm term. Its own squared norm can be smaller. The expected discrepancy to a unit target is \(2-2\langle g,m_a\rangle\). Scoring \(\|g-m_a\|^2\) instead discounts the predictive variance.

Let \(i\) minimize forecast scores and \(j\) minimize actual mean scores. For \(i\ne j\) put \(r_a=f_a-m_a\). Then
\[
 0\le \langle v,m_i-m_j\rangle\le
 \langle v,r_j-r_i\rangle
 \le\|v\|\sqrt{\nu_i^{-1}+\nu_j^{-1}}\,\|P_\nu r\|_\nu .
\]
Subtract the forecast ordering and use weighted Cauchy-Schwarz on the two entries. Thus the common term drops out of this decision bound. Exact preservation of every pairwise score difference for every linear query is equivalent to preservation of the projected means. The converse follows by testing a spanning family of queries. Preserving only the top choice is weaker. Physical regret requires a separate [readout test](INTERVENTION.md#a-directed-test-for-replacing-one-level-by-another). At a smooth, fixed menu, centering leaves differences of action derivatives unchanged. None of this makes a non-contact region differentiable at the contact event.

## Smallest empirical disagreement

The earlier [replay](../results/intervention/INTERVENTION.md) showed cases where even the realized image discrepancy selected a poor action. Test the forecast and the decision separately. In S9, keep the same learned optical frame, descriptor, free motion, contact field and frozen action generator. Train only the field. Compare an extra matched block of ordinary endpoint training with the same block on the response component alone. Include the unmodified field, a torque deletion, an action-independent forecast, local flat and slot predictors and the released LeWM checkpoint. The local controls and LeWM keep their native metrics. Different metrics have different scales.

Use seeds 42 to 44 with new scenes at offsets 700 and 800 for adaptation and evaluation. Each menu has one idle command sequence, three random ones, two site arrivals and two suffix-preserving arrivals. Each sequence has four five-tick holds. No goal enters adaptation. Assign 48 adaptation rooms and 16 evaluation rooms to each fit, 80 updates on six menus per update. All endpoint forecasts for a test room are fixed before replay. Compare the eight-way decision against idle and the best observed option. The primary test requires lower response error and lower physical selection regret for the response arm than the matched ordinary endpoint arm in every seed. A reversal rejects promotion. This is a short open-loop test of one operator. It cannot establish general closed-loop performance.

The original flow kernel is a separate implementation. It uses a fixed two-pass path from the current drive and assigns a slow initial pace by the fraction of internal query energy. These choices cannot establish positive delay at every edge or an emergent time scale. The S9 field tests this learning operation, with no claim of end-to-end deployment in the shared kernel.

## Reaction to the first test

The response-only fit reduced the mean response error relative to the original field from 0.12847 to 0.11083. It increased physical selection regret from 0.99318 to 1.16221. The matched ordinary endpoint fit was also worse than the original field on physical regret. This rejects promotion. Reopen the derivation at the first inequality that can be loose.

For a unit query g let \(d_a=-2\langle g,e_a\rangle\), the forecast error in the visual decision score for a deterministic menu. Orthogonal projection gives
\[
 \boxed{\ \|P_\nu e\|_\nu^2
       =\tfrac14\operatorname{Var}_\nu(d)
       +\|P_\nu(I-gg^\top)e\|_\nu^2\ }.
\]
The first part increased from 0.004370 to 0.004579. The other part dropped from 0.124099 to 0.106252. The full reduction is accounted for by directions orthogonal to this query. Even the first part controls a bound on visual decision loss, not the realized physical ordering. A tight diagnostic for a fixed menu is
\[
 Z_i-\min_j Z_j\le\max_a d_a-\min_a d_a,\qquad
 Y_i-\min_jY_j\le\omega_{Y\leftarrow Z}(\max_a d_a-\min_a d_a)
\]
where i minimizes predicted costs, Z is the realized visual score and Y is physical error. Add and subtract the two forecast scores to obtain the first inequality and use the directed substitution criterion for the second.

**Second derivation.** Integrate the relevant projection over queries that the sensor can actually express. For an independent unit query \(g\sim\rho\), the objective is
\[
 \mathcal L_\rho=\tfrac14\mathbb E_{g\sim\rho}\operatorname{Var}_\nu(d)
 = \|P_\nu e\,\Sigma_\rho^{1/2}\|_\nu^2,\qquad
 \Sigma_\rho=\mathbb E_\rho[gg^\top].
\]
Rows index actions here. This is a single second moment. It uses no inverse covariance, whitening target or fitted reward. Take the other training rooms' realized sensor features as possible queries and exclude the current room. An isotropic query distribution recovers ordinary response error up to scale. For test distribution \(\rho'\) the difference in these losses on a fixed menu has absolute value at most
\(\|\Sigma_{\rho'}-\Sigma_\rho\|_{\rm op}\|P_\nu e\|_\nu^2\), by the Rayleigh bound. A direction missing from the training query span has no protection. The query distribution is a physical assumption which must be checked.

**Dimension of a replacement.** Stack the projected true feature rows from a fixed set of histories in M and the admissible queries as columns of G. Preserving every centered comparison by a bilinear readout needs exactly \(\operatorname{rank}(MG)\) real coordinates if the two factors are unrestricted. Every width-d factorization has rank at most d. A rank factorization attains equality. This number concerns a finite collection of comparisons. It is neither a count of entities nor a bound on the bits needed to update the representation over time.

**Limited follow-up.** Retain the same training rooms, update indices and baselines. Test on unseen offset 900 with the same menu construction. Include the second moment update with and without the explicit torque term. Promote it only if its held-out projected error and physical selection regret both fall below those of the original and ordinary response fields in all three seeds. If that fails, preserve the original field and the decomposition for diagnosis. No sweep or change to the room physics.

## A separate capacity question

A finite theory discards variables. A small fitted predictor can additionally discard an otherwise computable response. For a fixed optical state, action and squared prediction loss, the population error decomposes into conditional variance, the excess of the best function of the chosen size over the conditional mean and the fitted excess over that class optimum. Only the middle term must be nonincreasing for nested classes. Compare widths before changing the sensor or branching law. A lower training error accompanied by flat held-out response quality does not identify a capacity bottleneck in generalization.

Use the original one-step fit unchanged, with two hidden layers of width 48, 192 and 512. The larger contact fields can emulate the smaller ones by zeroing connections to added units. Hold the RGB corpus, calibration, 600 minibatches, optimizer, action proposals and test rooms fixed across widths. Also remove the torque column at each width. On offset 1000 use 24 new rooms per seed. Compare training and held-out one-step prediction, 20-step drift, response error, projected error and physical choice. Check the largest against the original for a consistent decline in both held-out response error and selection regret. The intermediate size checks monotonicity. A matched-update test has unequal compute. It does not test retuned learning rates, data scaling or a larger sensor.

## The unobserved choice of reference point

**A question raised by all three panels.** A decision using even the measured terminal feature can be worse than idle. On the earlier 17-choice menus, removing the motor part of the true image score still left negative mean gain in four of five families. Could an indefinitely larger predictor identify the requested comparison from the same observations?

A rigid image point is \(p+Rx\). For any constant body-frame offset \(b\), replacing \(p\) by \(p+Rb\) and \(x\) by \(x-b\) preserves all image points. For a candidate and goal the displacement of a designated point changes from \(\delta p\) to \(\delta p+(R-R_g)b\). The change in its norm is at most \(2\|b\||\sin(\Delta\theta/2)|\). The ambiguity disappears for common orientation. It need not disappear with perfect pose forecasts. A change of coordinates that carries the same designated point along leaves physical evaluation invariant. The alternative considered here changes *which* material point the task values.

Hold the process, candidate trajectories and goal images fixed. Let two possible evaluators withhold their identity and deliver no task labels. Put \(r_{ia}=Y_{ia}-\min_jY_{ja}\) for physical regret of candidate i under convention a. If both conventions yield identical observation laws under all allowed probes, every policy has the same distribution over i under both. Its worst expected regret is at least
\[
 \min_{\pi}\max_{a\in\{0,1\}}\sum_i\pi_i r_{ia}
 =\max_{0\le t\le1}\min_i\{t r_{i0}+(1-t)r_{i1}\}.
\]
This finite matrix game follows from linear programming duality. Its value is strictly positive exactly when the optimal sets are disjoint, since regrets are nonnegative. A simple lower bound is the expression at \(t=1/2\). Requiring one fixed unknown convention across rooms also gives a lower bound on average regret by averaging these half-mixture bounds. Per-room worst cases need not hold simultaneously under one convention.

**Retrospective test.** On the identical offset 1000 trajectories compare the benchmark's original block origin to the uniform area center of the simulated rigid shape. Keep the original thresholds, angular term and published result unchanged. These are alternative evaluation questions. No simulator pose, shape, local point or goal parameter goes into a forecast, readout fit, or action proposal. Also compare the original and motor-deleted visual choices on measured images. The comparison can disprove a universal reduction to unlabeled prediction. It cannot estimate the share of current failure caused by an unknown task, or exclude an algorithm with an appropriate supplied task convention.

## Which experiment can improve this theory?

Let B be a fair bit specifying the task convention, independent of the room X. The dynamics, images, proposed menus and goals contain no B. Let T be any additional transcript and private randomness. If the decision attains zero regret under both conventions, an observer who sees its choice and X can recover B on every room with disjoint optimal sets. Thus
\[
 I(B;T\mid X)\ \ge\ I(B;\hat u\mid X)\ \ge\
 \Pr_X\{\arg\min_iY_{i0}\cap\arg\min_iY_{i1}=\varnothing\}.
\]
For arbitrary randomization independent of B include the randomizer in T. Conversely a code which supplies the label only in conflicting rooms attains this conditional information cost when both menus of losses are known to the decoder. This is an information lower bound for a fresh hidden convention, not an amount of supervision required per room when one known convention applies throughout training.

Suppose a real task communicates a binary gate through a physical action response. Under deterministic outcomes, a single intervention can identify B precisely when its two gate predictions differ. For two noisy laws use their conditional Jensen-Shannon divergence. If all supported interventions give the same channel under both laws, an adaptive policy still obtains zero information by the chain rule. Expanding predictor width cannot supply that missing experiment. If the task supplies no gate at all, a prior or a specified task convention is indispensable. This argument concerns a counterfactual comparison. The RGB planning benchmark withholds both evaluation channels.

**Measured scope.** For the 72 eight-choice menus, 25 had disjoint optima and 14 had no option within 0.1 of both optima. The exact-choice lower bound under uniform empirical sampling is therefore \(25/72\) bit. Neither convention had a threshold hit on these 576 branches. The zero-information claim applies to the binary success channel on those menus only. An evaluator with continuous feedback would be a different experiment. The [40-step replay](../results/response/RESPONSE.md) changes the diagnosis. Seven of 60 site-assisted trials give different success flags across conventions. Changing the reference leaves 47 alternate failures. A choice of reference can matter without being the principal cause of failed long-horizon control.

**Next falsifying intervention.** Preserve a common RGB prefix and freeze the competing continuations before any outcome. Compare predicted future motor and sensor responses under feasible continuation policies, include waiting as a control, and price the full time to a separating reaction. A costly branch has no information value if its predicted laws agree. If a safe branch separates the laws, use the observation to update their relative likelihood, then test whether the retained distinction predicts the response in a new setting. If no allowed branch separates them, keep the equivalence class. This rule must not use evaluation labels or the alternative material point to select a branch. The next test must also compare a dense recurrent state with the same observed history and action budget.
