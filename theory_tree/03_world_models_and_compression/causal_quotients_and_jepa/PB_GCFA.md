# PB-GCFA · Pure-bit growing causal flow architecture

[Meta](../../Meta/META_THEORY.md) · [Scope of earlier results](THEOREM_REGISTER.md) · [Operator rules](OPERATOR_CONTRACT.md)

## Current design

**Architecture and executable core, 17 December 2026.** The [neural prototype](../model/pb_gcfa.py) has **13,885,443 trainable parameters** under the [checked budget](#5-parameter-and-execution-contract). The prior count was 13,436,323. The [original equations](#four-structures-and-two-bit-objectives) and [previous gates](#order-of-evidence) remain available for comparison. [Measured optical results](../results/pb_gcfa/REPORT.md) refer only to the cold draft. No planning score has been obtained for this design.

**Current optical comparison.** The alternative [response port](../model/pb_response.py) gives a full network of 11,111,373 parameters before value selection. Its calibrated static read, 128-component quantized row and temporary draft are separate resources. [Three-seed comparisons and second recording audit](../results/pb_gcfa/response/REPORT.md) · [Finite wire example](../../Meta/FINDINGS.md#what-makes-a-bit-a-causal-state). The binary wire is a reference calculation. The neural implementation still computes with floating-point tensors.

The design objective is the cheapest recurrent graph that still predicts the observable consequences of interventions. A new row can preserve missing evidence or replace an expensive computation. Both edits must answer the same questions about the world.

~~~mermaid
flowchart LR
  O[RGB blocks] --> X[Token attention]
  X --> R[Root read]
  X --> E[Remove predicted root field]
  R --> E
  E --> Q[Competing reads and null sink]
  B[Delayed internal tokens] --> Q
  R --> M[Precision update]
  Q --> M
  M --> K[Shared graph transition]
  U[Issued action] --> P[Root port only]
  P --> K
  K -->|next prior| M
  K -->|predicted query| Q
  M -->|one tick delay| B
  K --> D[Directed planning]
  D --> U
  K --> A[Predict intervention contrasts]
  Y[Recorded branch outcomes] --> L[Held-out comparison]
  A --> L
  L -->|paid edits at boundaries| Q
~~~

The upper path runs online. The two incoming arrows at the held-out comparison meet **after** predictions have been committed. Future observations never enter the current query, fork decision or plan.

### 1. Fix the evidence before compressing it

**I gives the experiment. II limits the state. III prices replacements.** Let \(H_t\) include the available observations and issued commands. Draw a feasible intervention question \(w\) independently of private hidden state under a declared design. Let \(Y^w\) denote a fixed measurement of its real response. For a causal encoder \(M=f(H_t)\), with private randomness independent of the future conditional on history, the ideal loss of history is

\[
\mathcal D_{\rm do}(M)=
\mathbb E_w I_2(Y^w;H_t\mid M)
=\mathbb E_{H_t,w}D_2\!\left(P(Y^w\mid H_t)\Vert P(Y^w\mid M)\right).
\]

The expectation uses the same history law under each allowed assignment. Condition on any public intervention stratum throughout. Subscript 2 means bits. Nested state extension gives the exact identity
\(\mathcal D_{\rm do}(M)-\mathcal D_{\rm do}(M,F)=\mathbb E_w I_2(Y^w;F\mid M)\).
For \(F=\phi(M)\) the right side is zero. A deterministic abstraction must justify itself by cheaper execution, compression of a larger state, or meeting a deadline. If it replaces rows, compare the two complete graphs directly because they need not be nested.

**Why the evidence must be external.** A latent target and its predictor can agree perfectly on a constant. The earlier random-action likelihood ratio can also diverge. For fair binary commands and exact Gaussian conditionals \(\mathcal N(\pm a,1)\), an independent substitute gives expected contrast \(a^2/\ln 2\) while the unit-Gaussian rate is \(a^2/(2\ln 2)\). Enlarging the separation makes the difference arbitrarily favorable. The new design removes that reward from the training objective.

**Concrete measurement.** Freeze 32 signed random projections of the raw sensor word before fitting. Generate their entries from a public seed, use disjoint seeds for learning and auditing, and fit a separate evaluation-only readout on a calibration split for the audit bank. For input \(x\) of length \(n\) in \([-1,1]\), set \(\Phi(x)=Rx/\sqrt n\), with independent signs in \(R\). This instrument is outside inference. It has no trainable image parameters, semantic labels, spatial features or pixel decoder. The same contrast operator acts on observed sketches and on the model's predicted 32-vector \(b(\Psi(\widehat M))\).

| Measured question | Observable answer | Failure it separates |
|---|---|---|
| Change the port with context fixed | Difference of the two endpoint sketches | Lost action response |
| Hold the command fixed and vary prior context | Difference of endpoint sketches, including delayed endpoints | Incoming and relayed effects |
| Cross two contexts and two commands | Difference of the two action contrasts | A context-independent copy of the actuator |
| Keep one history and reveal a later question | Answer after a common suffix, with no hidden reread | Lost latch or delayed condition |

Use real matched branches wherever the design permits. The [factorial camera sampler](../benchmarks/pb_interventions.py) supplies simultaneous appearance contrasts only. It cannot certify a dynamical effect. On unpaired video measure predictive risk only. A shuffled command is a diagnostic and has no measured alternative outcome. During training the signed projection bank is a fixed instrument on the outcome side of the loss. Its outputs cannot serve as inputs, query seeds or shortcuts to planning.

The sketch preserves squared contrast in expectation up to \(32/n\) over the random bank. A finite bank can miss a distinction. Use squared response error and independent banks to check this approximation. For fixed variance \(s_q^2>0\) calibrated once per question family on training data, a Gaussian reference gives the score difference

\[
\widehat G_q=\sum_{b\in q}\frac{\|Y_b-\hat Y_b^{\rm old}\|^2-
                                      \|Y_b-\hat Y_b^{\rm new}\|^2}
                                     {2s_q^2\ln 2}.
\]

This is a relative prediction score. It estimates the ideal information gain only with additional distribution and calibration assumptions. The mean-squared criterion tests conditional means. For variance-only effects add fixed second-moment questions to the audit or withhold a sufficiency claim. A fixed bank alone cannot prevent collapse if the measured contrasts contain no predictable variation.

**A falsifiable noncollapse certificate.** Let \(L^*(X)=\inf_f\mathbb E\|Y-f(X)\|^2\) and let \(W\) contain the public question and command, excluding hidden outcomes. Orthogonal projection gives

\[
L^*(W)-L^*(M,W)=
\mathbb E\|\mathbb E[Y\mid M,W]-\mathbb E[Y\mid W]\|^2 .
\]

A strictly positive population difference rules out a constant \(M\). To test a peer, give the reference the entire incumbent graph as well as \(W\). A positive *fitted* gap can reflect unequal estimators. Hold the question bank, readout capacity, fit budget and scenes fixed. Repeat with shuffled candidates. Never infer full observability from this one-sided certificate.

### What the root may explain away

[Derivation and finite solver](../../Meta/FINDINGS.md#when-a-separate-reader-must-answer-a-question). Let \(S\) be the root, \(X\) a local reading, \(Z\) its compressed peer row, \(C\) the public question context and \(Y\) the measured answer. For a row that cannot see the future,
\[
H(Y\mid Z,C)-H(Y\mid X,S,C)
=I(Y;X\mid S,Z,C)+I(Y;S\mid Z,C).
\]
The first term is the loss of evidence in the row. The second is the price of reading it without the root. For a reversible lift the first term vanishes. Minimizing the marginal entropy of the residual can still increase the second. For example a fair bit XORed with an independent fair root is independent of that root while requiring the root to recover the original bit.

This yields two uses of the **same** prediction map. For a question held invariant under root reassignment, test a peer alone and then the identical peer with its root. Withhold the root *after* reading so the two answers share the same code. For the effect of a real interaction give the decoder both rows. An exact XOR of two causes is expected to need both. Requiring independence of their consequences would reject useful coupling. Pass no question identifier derived from the outcome to the dynamics.

With squared errors the corresponding differences are empirical prediction costs under the shared variance convention. They can be negative. To interpret the gap as access to evidence, calibrate both read modes on the fitting split, include a richer reference, and test on independent paired exposures. Keep the optical reassignment test because masking the decoder cannot remove a signal already copied by the encoder. An edit must meet every promised use separately. Do not sum two losses for the same answer.

The finite solver optimizes a two-context lookup at fixed alphabet size. It is an instrument for checking a learned lift. The neural read uses the subtractive member of the reversible family as its proposal. Accept a more expensive relabeling only if it saves total held-out cost including the table and its use. No rank table or measured answer is supplied to the camera.

### Which answers can be read without an edge?

For a finite row, collect the conditional answer laws across all declared questions in \(\theta_{sx}\). Write \(n_s(\theta)\) for the number of letters at root \(s\) with that signature. Under full question support the minimum autonomous alphabet has \(|\{\theta\}|\) labels. If the root must also recover the input from the row, it needs exactly \(\sum_\theta\max_s n_s(\theta)\) labels. [Proof, assumptions and independence criterion](../../Meta/FINDINGS.md#minimum-width-for-a-reversible-row-that-can-answer-alone).

The code has a useful split. The **signature index** carries what the answer needs. The **occurrence rank** preserves the inverse. Its incremental information about those answers given the signature and question is zero. Price the rank as retained detail, never as an extra causal discovery. A later question can make the rank predictive again. Before deleting details, test the delayed questions under the same deadline. If an autonomous read is unaffordable, retain access to the parent for questions allowing joint reads. A required autonomous read that exceeds budget remains infeasible. Counting signatures from noisy samples cannot decide a neural width.

**A concrete gradient from the crossed camera.** Index the four simultaneous exposures by an external setting \(a=\pm1\) and a motor setting \(b=\pm1\). Compute the fixed sketch \(y_{ab}\) after each independent read. The uniform contrast coefficients
\[
 w=\tfrac14\sum_{a,b}a y_{ab},\qquad
 s=\tfrac14\sum_{a,b}b y_{ab},\qquad
 j=\tfrac14\sum_{a,b}a b\,y_{ab}
\]
separate the two main effects from their interaction. The common mean is omitted. For the external-only predictor let \(d_b=(\hat y_{+,b}-\hat y_{-,b})/2\). Asking it to recover the same \(w\) with each hand yields
\[
 \tfrac12\sum_b\|d_b-w\|^2
 =\left\|\tfrac{d_++d_-}{2}-w\right\|^2+
   \left\|\tfrac{d_+-d_-}{2}\right\|^2.
\]
The second term prices a change of interpretation with the hand, with no fitted penalty multiplier. Swap roles for the root question. Train the joint reader on \(j\), so an observed interaction has its own answer. A pure product signal has zero main effects yet survives in \(j\). Under squared loss a pure additive hand copy can cancel in the external difference. Keep the separate optical intervention audit. The contrasts are exact on a crossed table. Interpreting them as stable world factors across scenes is a testable hypothesis. Occlusion can create an optical interaction even at rest.

The implementation exposes three per-scene risks through `camera_questions`. This uses four actual RGB reads, with a single transient proposal per image. The model never sees the pairing as encoder input. The joint interaction prediction and the joint predictor for the *same external question* have different targets. For the latter comparison use the separately calibrated audit predictors in `reader_costs`. A latent sign flip with the hand, a real interaction and an additive leak therefore have different checks.

### Choosing questions under a fixed readout budget

**Boundary.** For the crossed camera, the sign bank asks 32 questions of a 150,528-sample exposure. Large changes may be almost orthogonal to that particular span. I fixes the intervention distribution, II bounds how much can be reported, and III requires paying for the instrument. The following comparison holds the number of answers fixed. No response bank enters the encoder, the policy or the transition.

**Derivation.** Let \(v_q\) be a raw RGB half contrast for family \(q\in\{\text{motor},\text{external},\text{interaction}\}\). On a calibration partition set \(C_q=\sum v_qv_q^\top\) and \(C=\sum_q C_q/\mathrm{tr}(C_q)\). Treat a zero trace as an unresolved family. For a matrix \(B\) with 32 orthonormal columns, the total captured fraction is
\[
 \sum_q\frac{\sum\|B^\top v_q\|^2}{\sum\|v_q\|^2}
 =\mathrm{tr}(B^\top C B).
\]
In an eigenbasis of \(C\) this is a sum of eigenvalues times leverage scores in \([0,1]\) adding to 32. The largest 32 eigenvalues give a sharp upper bound attained by their span. This is an average energy criterion. The final test still uses the worst coordinate and both independent hand reassignments. A rare decisive distinction may have negligible energy.

**Computation.** The [training-only instrument](../benchmarks/pb_questions.py) uses two matrix-free power iterations starting at the orthogonalized original sign bank. Solve exactly inside the span of the original and iterated banks. Including the original span ensures a nondecreasing summed calibration fraction up to numerical error. No individual family or held-out fraction is guaranteed to increase. Price the extra passes and the 32 by 150,528 instrument, even though it is absent at inference. A random orthogonal span retains \(32/150528\) of isotropic raw energy in expectation. Distance estimates can remain unbiased after rescaling. Energy fractions are neither retained information fractions nor task success rates.

**Discriminating trial.** The reference is a frozen sign bank from seed 70967. The alternative fixes its directions on the first 1,536 training rectangles, checks 512 other rectangles, then keeps the directions fixed. Rescale all directions together to match aggregate reference power on the initial 128 rectangles. Both neural fits see the same 8,192 training rectangles, including the instrument check block. This block only checks the fitted subspace. It cannot certify the trained network. Keep seed 42, 4,000 updates, batch 32, sensor budget and optimizer fixed. Compare the minimum external coordinate score on new development recordings, then the two leakage tests. A worse minimum or a failed leakage criterion rules out adopting the instrument as an improvement under Gate A. Only an independently passing configuration may proceed. Comparing each reader on its own training questions cannot establish task superiority.

### Can a reader reuse a distinction across contexts?

A finite reversible renaming preserves the joint information available to an unrestricted decoder. It can change what a limited reader can compute. For independent fair signs \(X,Y\), the code \((X,XY)\) recovers \(Y\) by multiplication. Both coordinates are orthogonal to \(Y\). Its best affine prediction has zero explained variance. An interaction encoded differently in every context can fail an affine probe even if the original measurement survives.

For a deterministic test table \(Z_{ij}\) of frozen peer codes at context \(i\) and choice \(j\), center over choices within each context to obtain \(D_i\). The normalized agreement on distinct contexts is
\[
 a=\frac{\|\sum_i D_i\|_F^2-\sum_i\|D_i\|_F^2}{(n-1)\sum_i\|D_i\|_F^2}.
\]
Expanding the square gives the sum of cross-context inner products in the numerator. A shared difference code gives one. Independent mean-zero differences have a zero expected numerator. A low value need not rule out a weak shared but decodable direction. Use actual transfer as the decision.

**Diagnostic after a failed angular probe.** For each of seeds 42, 43 and 44, render 44 locations from distinct development recordings and one common recorded hand. Sweep 32 evenly spaced angles with a random phase and split alternating angles. Test the same 22 locations and odd angles under three affine readers. Fit one per site on its even angles, one pooled over these sites, and one pooled over 22 other sites. The latter two have equal training size. Compare the mean of the cosine and sine scores. A gap exceeding 0.25 between the local and unseen-site scores with a local score above 0.85 supports a context-transfer problem on this panel. Failure of the local read leaves the explanation open. This is a renderer diagnostic. A sweep may include occlusion and clipping. Neither the pose nor any fitted reader enters training or planning. The original gate is unchanged.

**What role does absolute addressing play?** I fixes the same angle-sweep question at every site. Under II, keep the full port and examine one restricted reader of the same samples. III would admit a second read only if its benefits justified its cost. As a diagnostic, tie all learned line codes to their training-time table mean and do the same to the lift's line coefficients. Keep every other weight frozen. Attention then commutes with any permutation of *whole blocks*. The root read sums over tokens, the predicted subtraction is constant over tokens, and the draft sums over the residual set. Both rows are therefore invariant to whole-block permutations in exact arithmetic. The operation preserves order within each raw block. It knows no spatial direction or coordinate. This costs one extra optical pass for comparison and supplies no new observations.

The hypothesis is that local appearance carries a transferable part of the angular question that absolute addressing hides. Rerun the identical three panels. Require a gain above 0.25 in mean unseen-site angular score with a positive resulting score to take the hypothesis forward. Also report the per-site score. Tying line tables can shift the model out of its training distribution and destroy assembly information. It cannot serve alone as a full pose estimator. A positive result motivates a shared content read. It leaves the original optical screen unchanged.

**Measured boundary.** [The relation fit](../benchmarks/pb_relations.py) applies [finite path integration](../model/pb_transport.py) to the empirical alphabet. The [development measurements](../results/pb_gcfa/REPORT.md#address-transport-from-crossed-measurements) close the measured address loops, while the raw linear response instruments fail the angular test. No analytic instrument is installed in the deployed port by this check. The [response radius and update identity](../../Meta/FINDINGS.md#coordinates-precision-and-the-radius-of-a-family-of-laws) apply to the externally tested laws. An address word alone is not a sufficient statistic.

### Conditioning the transport on response ownership

**Prediction before fitting.** On the 8,192 camera rectangles, address transport was consistent but both linear appearance filters failed to carry a common angle. I requires an independently varied intervention to identify which signal moved. II permits a single-exposure conditional code. III charges a shared dictionary and addresses once, plus each actual invocation. Suppose a small local response on one axis at one port component can usually be attributed to one of the two endpoints. For an exchangeable pair of measurements \(X,X'\) and a bounded difference observation \(D\), choose a shared scalar read \(a\) by
\[
 \min_{a\ge0} E[(a(X)+a(X')-D)^2].
\]
At an interior optimum the directional derivative gives \(a(x)+E[a(X')\mid X=x]=E[D\mid X=x]\). For a finite alphabet with symmetric joint table \(P\), the normal matrix is \(\operatorname{diag}(P\mathbf1)+P\). This can be singular on a bipartite support with no self-loops. Repeated unchanged samples constrain static symbols. Ambiguous double occupancy and occlusions can break the premise. Color names, object identities, masks, coordinates, orientation and outcomes are excluded. The initial difference is exact inequality of raw measurements. Use the fitted scalar values as the values of a common lookup attention, with a null option for unsupported evidence. The projection and attention operate on the shared components of each nonoverlapping block. The second exposure is absent at deployment.

Use the resulting ownership distribution in the learned address contractions, normalizing by its total evidence when present. Compare signed triple products to the power of the same reads on the same calibration recordings. If unseen-site angle transfer fails to improve by 0.25 over the prior response-span model or hand dependence reappears, this alone cannot justify use. Both the original A screen and the separate paid-read test still govern. A calibrated instrument is reported separately from a neural fit. Selecting a variant using development panels precludes treating them as confirmation.

**Sensor uncertainty.** For a finite prototype \(j\) of an instrument response with data-learned center \(c_j\), empirical prior \(\pi_j\) and common observation variance \(s^2\), Bayes gives attention logits
\[
 k_j^\top x+b_j=\big(2c_j^\top x-\|c_j\|^2\big)/(2s^2)+\log\pi_j.
\]
For squared response loss, the conditional mean \(\sum_j w_j(x)a_j\) minimizes Bayes risk. This uses a common observation noise hypothesis. Squaring that prediction measures **predictable** response energy. It discards posterior variance to avoid paying for uncertainty alone. Use the same address distribution and normalize energy on supported reads. An unassigned component stays with the null sink. The exploratory comparison uses 128 learned prototypes from the first 1,024 training rectangles, 12 assignment iterations and a standard deviation of ten out of 255 input levels. Check plain nearest lookup versus posterior energy on the full development split. Loss of orientation or failure of the original leakage ceiling rejects standalone use. This screen is exploratory because development data informed the change.

**A test of which coupled channels survive.** For two independent changes of the motor setting at fixed world \(W\), let \(D_h\) be the difference of an external response descriptor. Form \(D_w\) by changing the external setting at fixed motor setting. Fit the two empirical quadratic forms \(N=E[D_h D_h^\top]\) and \(S=E[D_w D_w^\top]\). On the range of \(S\), minimizing \(v^\top N v\) subject to \(v^\top S v=1\) gives \(Nv=\lambda Sv\), or the projected version when \(S\) is singular. The minimum simultaneous noise for \(k\) such mutually \(S\)-orthogonal reads is the sum of the \(k\) smallest eigenvalues, by diagonalization. For the root interchange the roles. Estimate the statistics on training recordings only. If a collection has \(\lambda_i\le\epsilon\) for every retained direction then all its linear combinations meet that ratio on that calibration law. This is a stronger contract than a single small global ratio obtained by adding high-power invariant channels. It does not prove that the relevant answers survive. The exact gate and an independent assignment check decide. The camera resets include some correlated settings. The measured quotients are empirical and the population conditional variance interpretation requires conditional independence.

**One law across neighboring responses.** A baseline fitted to each address separately can preserve almost every local answer while disagreeing across addresses. A second hypothesis is that the transported responses form connected sets on which noise-corrected neighbors preserve the same law. Given two views \(u,v\) of the same external condition under two motor assignments, center them by their joint mean. Their symmetric cross second moment is
\[
 \tfrac12 E[uv^\top+vu^\top]
 = E[mm^\top]-\tfrac14 E[(u-v)(u-v)^\top],\qquad m=(u+v)/2.
\]
For conditionally independent equal-law assignments this is the covariance of the conditional mean. More generally it is a replicated signal estimate. Truncate nonpositive directions. Coordinates with large repeatable variance need not give the most economical representation. A much faster varying function of the actual condition can have larger variance than the useful slow function.

Build an overlap graph from the training response codes alone. With symmetric nonnegative affinity \(A\), \(D_{ii}=\sum_j A_{ij}\), the least varying code at fixed \(D\)-variance minimizes \(\tfrac12\sum_{ij} A_{ij}(v_i-v_j)^2\) subject to \(v^\top D\mathbf1=0\) and \(v^\top D v=1\). Diagonalize the symmetric matrix \(D^{-1/2}AD^{-1/2}\) and discard the constant direction. The learned minimum is \(1-\lambda\) for the largest remaining eigenvalue. Interpolate a new response by attention to the frozen training dictionary. A repeated eigenvalue identifies a subspace, leaving a common change of basis. The empirical density normalization and bandwidth are hypotheses. A hidden self-intersection, disconnected overlap, or a missed part of the manifold can defeat transfer. Reject the operator when its orientation improvement fails on unseen sites, or when its paired leakage and absolute pose scores fail the unchanged screen. Use training records only for the dictionary, graph and interpolation scale. Keep all test-fitted calibration inside the evaluator. Record model and dictionary costs separately.

### Replicated response read and frozen decision

The first candidate has 128 fitted keys for component-level attention on nonoverlapping words. It shares the key map across the component groups within a block. The learned phase tables come from 4,096 training rectangles using the transport above. The only input is RGB. A linear projection followed by attention gives response energy. Complex numbers in the contraction are two scalar channels. No object-space transform is supplied. The positions of the response letters are estimated once during fitting. Only dense line and component codes persist. The prior can direct competition when there is more than one active external query. A cold trial uses no persistent graph state or real prior.

Character rates are drawn from one registered set of scales with 24 probes per scale, then doubled for the triple products. Use the slowest group for address responses. Use the higher-rate groups for the shape dictionary, including the real and imaginary product and magnitude responses. Keep the leading 16 directions of the paired cross second moment of the shape codes. Normalize Gaussian affinities by both row densities and take twice the median distance to the 16th neighbor as scale. Interpolate eight nonconstant slow functions of 4,096 replicated codes. The 16-dimensional reduction and eight-mode truncation are design choices. They do not follow uniquely from the axioms.

The number of address modes per role is the number of paired eigenvalues above the mean of the positive-part spectrum (zeros included in the divisor). Fit a least-squares transfer of motor variation from the pre-storage root code to the candidate descriptor, using training hand differences at fixed context. Subtract it under stop-gradient before the shared fixed orthogonal packing into 128 channels and the signed lattice. This version places the reversible subtraction at the descriptor interface. The full frame remains available only to the current read. No view is supplied with an externally measured mask. The cold candidate and root have the same register shape. Their continuous data ranks before rounding can be far below 128.

**Freeze decision, 17 December 2026.** The registered primary draw is 42. Draws 43 and 44 change the random character family and orthogonal packing while retaining the same training rectangles. Report them all. Development suggested the joint response family and the eight-mode dictionary. Require the unchanged development screen and a new-site sweep score above −0.148 (at least 0.25 improvement over −0.398) for the primary. Evaluate the sealed 97-family comparison only for the frozen design. This is a first confirmation of this design with the established procedure. Historical probes of other families inspected the same benchmark. A failed confirmation must remain visible in any later revision. The cold screen alone cannot certify online residence. No B or C run is entitled by a cold draft.

[Fit](../benchmarks/pb_response_fit.py) · [Online port](../model/pb_response.py) · [Frozen test](../checks/pb_response_probe.py). This candidate is fit directly from empirical response statistics, finite normal equations and eigenvectors. The shared transition and planner retain their interfaces. The former token-attention port is a separate matched control. Its older weights are not initialization for this design.

### Which histories can share one choice?

For a fixed cut and menu, the [decision test](../../Meta/FINDINGS.md#a-world-process-that-models-its-own-interventions) asks whether the acceptable action sets of **all** histories in a proposed cell have a common element. A missing intersection is a finite witness against coarsening. The [exact small-menu solver](../model/pb_growth.py) returns the fewest symbols at one decision boundary. It takes measured consequence tables and never supplies supervision to the encoder. It does not establish that recurrent updates, addresses or the physical inverse fit the same width. The [checks](../checks/pb_growth_contract.py) compare every binary three-history, three-command table with brute force.

For a range of public goals and action prices, the [exact regret bound](../../Meta/FINDINGS.md#a-world-process-that-models-its-own-interventions) selects a compact test. Keep one reference continuation and compare the change in the outcome law for each alternative. At a fixed cut common offsets cancel. Across time, split again if the same observed update sends two merged histories to incompatible cells. [Replay](../checks/pb_choice.py) checks 81 finite kernel pairs and the 72 earlier menus.

After a protected question fails, compare a new readout of the same code, a finer history partition and a changed intervention. Distinguish them with paired commands at common boundaries. Price only alternatives that pass every protected question. The response growth experiment below tests the weakness of pricing a single average calibration target. It does not measure the action intersection itself.

### One path without resets

[Conditional derivation](../../Meta/FINDINGS.md#learning-on-one-path-without-resets) · [Sequential comparison](../model/pb_online.py) · [Continuous camera audit](../results/pb_gcfa/online/REPORT.md). A port event can reference a changing image while the reader sees only an explicitly defined compressed input. Record any additional access as a change to that input. The control supervisor can implement the following decisions with no table of true transition probabilities.

| Evidence on fresh receipts | Eligible next operation |
|---|---|
| There is little separation between candidate predictions on the current menu. | Seek other feasible command words, sensor questions, contexts or deadlines. A lack of separation alone gives no validity certificate. |
| An extra historical bit separates the responses more than all available current-input readers could explain. | Recover the distinction with a new read or keep historical evidence. Test update closure and price the write. Parameter expansion at the same fixed input cannot meet an error tolerance below this floor. |
| A larger law reliably outperforms the same-input refit and other cheaper feasible changes. | Price the program on subsequent uses, including its numerical representation and operating cost. Keep its state access fixed. |
| Both candidates exhibit significant conditional residuals. | Reopen the hypotheses even if one wins the relative comparison. |
| Evidence or overlap runs out. | Record unresolved coverage. A correction inferred for those observations cannot be assigned to an unvisited branch. |

The statistical streams run in scratch. A precommitted region can be as narrow as a specific query, a prior state code or a time interval. Budget delayed feedback, starts and joint probes separately. A change to the working controller modifies future data collection, so continue to audit after an edit. A program that learns by changing its weights has a memory channel through those weights. The static-reader exclusion applies only if all such channels are frozen or explicitly included in the input.

### Which part should grow?

**When memory is scarce.** Compare expiration and temporary retention on the same declared external question. A small gap between planning candidates identifies a vulnerable decision. [Test whether keeping the cue actually improves the response](INTERVENTION.md#which-trials-should-get-extra-memory) against equally frequent allocation by forecast uncertainty. A successful temporary read warrants a separate check of repeated use, cost and displacement before committing a resident or changing shared weights. For one such allocation with several possible budgets, [size the cue by the worst lost gain](../../Meta/FINDINGS.md#how-many-bits-should-decide-whether-to-use-more-memory) and charge its payload separately.

**When a draft can displace another.** A fixed per-tick decay requires evidence for a stationary cost or an actual recurring bill. For fixed expiry and interchangeable capacity, [compare a bundle against the current release schedule](../../Meta/FINDINGS.md#what-must-cross-a-branch-of-the-schedule). With a public cue before expiry, [value the right to release after seeing the cue](../../Meta/FINDINGS.md#when-should-a-live-record-be-released). Where commands change later offers, [compare free, reserved and live programs on randomized starts](INTERVENTION.md#is-the-content-worth-the-capacity-it-occupies). When only the expiry rule varies, [group releases that would occur together](INTERVENTION.md#how-can-many-expiry-rules-share-an-intervention). The reference calculation uses conditional savings for analysis. It adds no critic, scalar reward head or requirement to fit a second model.

**How a flow can propose its own growth.** Use one shared rule to propose a change in a visual write, a delayed internal read or the next allocation rule. At the current cut the old version issues requests. Settle the [rights to use capacity](../../Meta/FINDINGS.md#can-the-same-flows-manage-their-own-growth) before installing a new version. Capacity in flight cannot be spent concurrently. Keep the score, comparison deadline and evidence trace recoverable through the edit. An independent learned manager is optional under this contract. The ability to reserve space, settle commitments and reject an invalid write must already be implementable.

**When neither separate change wins.** In scratch, allow a proposed assignment change and a proposed response read to arrive as one edit. A [shared conditional contrast](../../Meta/FINDINGS.md#which-local-exchange-can-improve-the-use-of-one-spare-register) tests allocation alone at equal mean use. Even when this contrast is flat, [conditional recalibration](../../Meta/FINDINGS.md#can-two-individually-useless-edits-pay-together) can help. [Score the actual interaction on future receipts](INTERVENTION.md#can-the-allocation-rule-and-reader-be-tested-together) before admitting the pair. Charge both proposals, the trial trace and the peak space for the transition. The effect of an internal assignment must eventually be tested at the physical port. No action enters a second resident directly.

**Search cost.** [Compare the changes in response scores that each write permits](JOINT_PROPOSALS.md#how-can-a-flow-locate-promising-joint-edits). Use their order when the contrast dimension is small. For a binary write, test the sign symmetry before learning the unchosen alternative from the executed one. The partition used to search in scratch adds no permanent hierarchy to the resident graph.

**Without an initial cue partition.** [Start from a test of persistence and measured response products](JOINT_PROPOSALS.md#what-could-generate-the-first-context-from-reactions). They can nominate coordinates to read from the original image and to update after later commands. Validate the early read and the later update separately. A coordinate can fit an existing flow. The number of response profiles cannot set the initial number of residents.

**When actions move the context.** Keep the forecast after an imposed command with the new reading withheld. On its arrival revise that forecast. [Test both parts on ordered responses](JOINT_PROPOSALS.md#how-can-a-flow-test-a-change-of-context), including whether a cue must arrive before the next command. Only a validated reversible context justifies pulling evidence back to its original coordinates. The two matrices in the reference calculation specify observable tests for the shared update and do not require separate learned networks.

**Interpret the rank before widening.** A [product of narrow uncertainty records](../../Meta/FINDINGS.md#how-large-can-the-gap-between-linear-rank-and-live-memory-be) can represent an exponentially large linear prediction table. Look for changes that merely route or update an existing factor and for joint evidence that defeats a product approximation. Keep one initial action root. The exact local marker used in the routing theorem is an additional access assumption and cannot be granted to a visual benchmark.

**Separate contact from memory.** The physical exchange can stop while a later observation of one flow can still change another flow's forecast. In the [comparison after contact](JOINT_PROPOSALS.md#which-dependence-remains-after-the-contact), test a continuing joint record against both immediate separation and separation after a final correction. Retire the record once the corrected local forecasts suffice for the protected continuations and the update fits the available bits. An inactive physical edge alone cannot license that deletion. This is a design hypothesis for the visual model.

**Before compiling a persistent relation.** In the [cross-encounter test](JOINT_PROPOSALS.md#which-part-of-a-contact-transfers-to-a-new-encounter), keep the current orientation local and try the learned relation on a pair that has never been measured together. Compare the same information held in a paid state or installed in a decoder. A new weight needs a gain over the best feasible alternative after both acquisition and reuse costs. A repeated success on a familiar pair cannot decide that choice.

**Before accepting a composition rule.** A shared relation learned from pairs must earn its use on a longer, held-out path and on an action-conditioned response. The [paired path test](JOINT_PROPOSALS.md#how-can-a-camera-test-the-composition-it-just-learned) distinguishes calibration error, a missing direction and a missing local reference under its stability assumptions. Preserve the issued root command for the operational comparison. A rank increase in this audit does not by itself allocate another live flow.

**Before discarding an autonomous cue.** In the [timing comparison](JOINT_PROPOSALS.md#how-could-an-unnamed-visual-event-earn-a-clock), test whether a compact record changes the cost of discovering a later root response. The raw signal may expire while its period remains in a delayed read. Score the effect on later external observations and charge the access policy. Timing alone grants no terminal goal weight. A full-frame patch projection cannot claim the sample savings of an instrument that restricts raw acquisition before each frame. For full frames, [limited physical excitation](../../Meta/FINDINGS.md#can-timing-matter-when-the-actor-sees-the-entire-image) is a separate testable premise.

**When whole frames never recur.** The [transfer comparison](JOINT_PROPOSALS.md#can-a-new-frame-reuse-earlier-reactions) proposes local agreement of action responses and tests it on fresh port events. Two alternative alignments can support a common prediction before either alignment is identified. Keep a successful predictor separate from any stronger claim that its proposed graph is correct. Audit the accumulated path error before using a long chain of neighbors.

**When to refine a read.** [Count actual responses before growing a distinction](JOINT_PROPOSALS.md#when-should-a-visual-reader-spend-another-bit). Under a proposed halving of the within-group spread of a response angle, resolving the next scale can cost four times as many trials. Test the prefix, a writable bit and a changed shared rule on the same future assignments. Pay for their state and description separately. A reference to one old trial and a call to a shared kernel carry different evidence. For a specified binary preference, [record the probability of a real test](../../Meta/FINDINGS.md#when-should-a-trial-be-a-probe) separately from visits and realized test counts.

**First visual question.** [Use a private root assignment to propose an external binary read](JOINT_PROPOSALS.md#how-could-the-first-visual-read-propose-the-next-one). Compete against a refit of the old read. Once the old read identifies the assignment, this test alone has no power to demand an extra flow. Change the command experiment or examine a forward consequence. The inverse score belongs to the scratch audit.

**Before contact.** [Delay a scratch read at the root](JOINT_PROPOSALS.md#how-can-a-video-stream-earn-an-early-warning) to locate the choice it can affect. A real avoidance can suppress the very residual that suggested growth. Score the later service on allowed probes, keep missing records distinct from lost opportunities, and leave the sign unresolved when the available feedback admits opposite explanations.

**Scratch planning.** [Ask which remaining program could overturn the first action](JOINT_PROPOSALS.md#which-branch-should-the-root-imagine-first). Compare its signed change against an executable continuation. Before allocating another resident, separate errors in proposal coverage, cancellation among internal routes and disagreement with the real port. Keep full paired rollouts as a costed alternative.

**Reusing a comparison.** [Search for a group of private simulation choices](JOINT_PROPOSALS.md#when-can-the-root-compile-a-joint-simulation) only under a replayable kernel. Keep the complete suffix address and its signed coefficients. A verified cancellation can avoid repeated work. A physical state claim requires a separate intervention test.

**A candidate growth rule.** [Use the same update for two questions](JOINT_PROPOSALS.md#how-could-one-root-learn-when-to-grow). Which delayed operations remain impaired, and which draft would have reduced those impairments on actual trials? The first directs the next comparison. The second gives temporary access to the root. Persistent state or shared weights still need an implementable update and fresh evidence of value. This is a design hypothesis.

**Generating a new update.** [One failed operation can specify a conditional memory edit](JOINT_PROPOSALS.md#when-can-a-visual-error-supply-a-new-update) under repeatable response assumptions. Keep its incoming rule, present value and outgoing reads together. Charge separately for distinctions needed by later decisions and for extra history retained to simplify computation.

**Growth from a forward event stream.** [Search for a direct link alongside additional independent bits](JOINT_PROPOSALS.md#how-can-a-camera-propose-an-edge-without-reversing-the-scene). A test of signed prediction errors can identify both writing and reading events for a candidate coupling. Keep the search in scratch, deploy actual finite registers prospectively and account for what the encoder already remembers.

**Event discovery.** [Propose the order labels and coupling together](JOINT_PROPOSALS.md#what-can-determine-the-first-event-labels) using earlier port changes and later randomized reactions. The compact circuit requires specific retrace and exchange laws. Retain it only after a prospective comparison with the same earlier inputs, an unordered reader and a refit of the old model.

**Irreversible operations.** [Test whether an early move preserves a later correction](JOINT_PROPOSALS.md#what-should-a-visual-flow-preserve-before-an-irreversible-move). The current decision can depend on how later opportunities vary together. A new visual predicate must also reach the later decision on time. Compare it with the best existing read and retain the actual task costs.

**Practice before a goal arrives.** The [optional exploration test](JOINT_PROPOSALS.md#what-can-the-root-practice-before-a-goal-arrives) asks which first move loses the least control relative to knowing the later question in advance. Keep the physical reference fixed when changing the encoder. To discount an actuator echo, compare the new and old receivers on the same private choice. This leaves the independent hand leakage gate in force. An outgoing command or a random seed in the measured receipt invalidates this comparison.

**Compiling a new action.** [Test the whole feedback program](JOINT_PROPOSALS.md#when-should-a-visual-predicate-become-a-new-action) against affordable blind mixtures and earlier feedback policies at the same deadline. Record separately any gain in external control and any reduction in work. A single live bit may be reused on many ticks. Charge its transmissions, read circuit and disposal.

**Starting a pair.** [Accumulate the signed cross moment and late mean](JOINT_PROPOSALS.md#how-can-a-camera-start-the-first-pair-of-reads) in scratch before fitting either read. Try both a change in the direction of the response and a reversal of the usual winner. Validate the branch against existing policies before charging any resident flow.

**When a product is missing.** [Look for recurring measured changes](JOINT_PROPOSALS.md#can-a-video-supply-a-missing-feature-without-a-new-label) before expanding a feature bank. Keep the two endpoint computations separate. Uniform private practice can preserve the exploration distribution. A fixed goal needs its own closed-loop comparison.

**Changing background.** [Test partial changes on a fixed port](JOINT_PROPOSALS.md#what-if-no-two-frame-differences-match) when no complete displacement recurs. A tentative parity can expose new first moments. Check for correlated inputs and missed interactions before treating a coordinate as redundant.

**Before adding a flow.** [Separate uncertainty about the read from an error in the shared law](JOINT_PROPOSALS.md#does-an-address-error-require-a-new-law). Temporarily competing assignments can describe one existing flow. Test their ability to explain the same randomized action menu from one pre-action state distribution. Charge any shared-law edit against the best feasible repair.

**Executable finite seed.** [The growth contract](JOINT_PROPOSALS.md#what-does-a-finite-seed-still-need-for-vision) binds a bounded draft generator to the existing online evidence code. Its measured units are Boolean instructions with delay lines. The neural image graph still has to supply a scalable proposal and demonstrate the same growth on visual consequences. The [growth register](THEOREM_REGISTER.md#which-growth-claims-were-already-constructive) tracks which ideas preceded the implementation and what transferred.

**When no rival law is available.** [Project a delayed external response error onto earlier observations after accounting for the current read](JOINT_PROPOSALS.md#which-history-read-should-a-failed-visual-forecast-create). This proposes a direction to retain. Compare moving it into an existing row, computing a joint operation and fitting a shared delayed update. Freeze each proposal before testing on later reactions. The error-area identity in Meta requires a specific invariant experiment and cannot set the width of an arbitrary neural flow.

**When the current action hides a disagreement.** Two candidate laws can prescribe the same immediate action yet assign different probabilities to its consequences given a fleeting visual cue. Before changing the physical command, [retain the sign of the disagreement for one delayed test](LATE_QUERY.md#which-lost-distinction-should-a-visual-flow-test-next). Charge the address, the predicted event, the new symbol and any access to old pixels. This diagnostic concerns the existing policy. It does not test an alternative action that was never tried.

**Before adding a resident.** [A feedback state can be necessary even with the exact law](../../Meta/FINDINGS.md#can-the-timing-of-uncertainty-itself-carry-an-instruction). [Read timing and the width across a delay](../../Meta/FINDINGS.md#when-must-several-narrow-flows-meet-before-a-delay) can force a joint update. Test a scratch read against the old read and [their midpoint on the same physical action](JOINT_PROPOSALS.md#can-one-reaction-test-whether-the-old-state-already-carries-the-proposed-flow). A gain identifies a useful alternative forecast. The case for a separate row also requires checking existing storage, message timing and cheaper refits.

[Derivation from I through III](../../Meta/FINDINGS.md#which-bit-should-the-agent-keep-before-it-knows-a-task) · [Finite instrument](../model/pb_growth.py) · [Exhaustive checks](../checks/pb_choice.py). This is a proposed online test. The optical results below predate this test. The evaluator alone observes pose labels.

1. Before a real command, let two frozen programs disagree on how an alternative command would change a future observation. Use the positive part of their contrast disagreement to propose one binary question. For an image port, use a finite scratch bank of sensor tests or joint tests on stored responses. Record the identifying bits of the chosen question. Use discovery and audit receipts separately. Reserve probe support outside current disagreement.
2. Predict the signed effect of the same question from the current program, a same-width refit, a wider law reading the same code, and a matched law reading extra pre-action history. Keep access to frame buffers and adaptive weights explicit. No candidate gets the assignment bit or the new reaction before commitment.
3. Issue just one of the two branches through the root by a private fair draw. Apply the agreed sensor test to the actual reaction. The signed agreement of the two bits has the required contrast as its conditional mean. Use the same receipt for paired errors. Evaluate separate contact and delayed questions using only pre-action strata. Selecting trials after observing whether a command moved something can bias the estimate.
4. If history improves the best available fixed-input read, test retention or a reread. If a new function of the current code helps, compare it with a refit and a cheaper computation. If all reads fail to distinguish two live explanations, look for a longer distinguishing experiment. Unknown effects stay unresolved. Only feasible programs compete on the common ledger at the designated edit time. A trial may be retained in scratch without permanent allocation.
5. Repeat across unseen contexts before sharing an update. Test deletion under the same questions. Keep at least one independent forecast comparison for exogenous events with no immediate action contrast. A bad prediction alone does not establish a missing cause.

**Discriminator for the next optical trial.** Compare bounded eight, priced columns and the same priced read with a richer fixed-input operator, all on common randomized word pairs. The earlier loss of linear angular transfer admits at least two explanations. A nonlinear fixed-code decoder may recover the response, or a retained current-image distinction may be necessary. A gain from within-code computation favors the first, while a gain confined to extra sensor evidence supports the second within the tested classes. Keep the independent optical thresholds intact. The variable under test is transfer of the action effect. The angle label cannot select queries or edits.

### Capacity chosen by repeated responses

The first frozen read passed development on three draws. Its original confirmation failed on all three. Some unit-variance graph modes are supported by roughly one anchor, as measured by \((\sum_i v_i^2)^2/\sum_i v_i^4\) after centering. A self-loop alone can make a single observation appear persistent. Preserve the initial measurements. For the revision set the diagonal to zero before fitting the graph, and permit new value columns only when their predictions of fresh external response descriptors on the opposite motor assignment save more than their code. [Projection identity and capacity bound](../../Meta/FINDINGS.md#when-does-a-parameter-really-add-capacity). A model with finite precision can increase the number of adjustable entries without gaining any new response direction.

Keep the original dictionary keys and first 2,048 training rectangles for the paired feature transform. Their learned line table uses 4,096 training rectangles. Use the next 1,024 rectangles for response regression and the next 1,024 for selecting an edit budget. The first 4,096 rows participate in address estimation, so these are calibration comparisons. Keep rows 4,096 through 8,191 for a separate control-response check. Fit 16 externally fixed questions by the paired cross moment, estimate noise scales from motor reassignment on the fitting block and predict one opposite exposure per context. Compare against a constant, with eight fixed modes as the older control. No angle label, line location, simulator state, success or evaluation trajectory is available to this process.

Allow at most 32 proposed spectral directions in scratch. Use fixed-length quantized dictionary columns, include parameter and routing costs, and normalize stored values to a fixed bounded range to prevent one scene from exhausting the register. A spent budget terminates growth. Recompute the endpoint probes on all three original seeds. Since the 97-family confirmation has been inspected, a revision must additionally be tested on new nonoverlapping recordings per family. A passed cold read does not waive the residency test. Rejection of the new program leaves the prior failures in the ledger.

### What must change after the angular transfer failure?

[First two fits](../results/pb_gcfa/REPORT.md#decision-on-the-first-matched-fits). At a fixed site the second reader can be calibrated locally. Moving that calibration is the outstanding problem. The deployment model has no site labels and receives no calibration views at the goal.

**A necessary distinction.** For a centered response table \(D_i\) at each of \(n\) contexts and a common target contrast table \(T\), let \(\bar D=n^{-1}\sum_i D_i\). For a shared linear decoder \(A\),
\[
 \frac1n\sum_i\|D_i A-T\|_F^2 =
 \|\bar D A-T\|_F^2+
 \operatorname{tr}\!\left(A^\top\left[\frac1n\sum_i(D_i-\bar D)^\top(D_i-\bar D)\right]A\right).
\]
Expand around the mean. The cross term vanishes. The second term only penalizes context variation in directions used to answer this question. Full invariance of all states would also remove useful context, including where the object is. Perfect sharing needs both \(\bar D A=T\) and \((D_i-\bar D)A=0\) for every context. A locally perfect \(A_i\) need not provide either. The empirical angle table tests this claim in the evaluator only.

**Implication for the next operator.** Use a common linear answer on a row and let its unused directions retain context. Fit the same response across two backgrounds only for questions known to stay fixed by the design. Keep the mixed contrast with the coupled predictor. For actuator pairs with a common starting boundary this can be tested directly. For an external object, two matching labels in a simulator would leak a correspondence unavailable to the model. Require independent evidence of a repeated response from the port, such as an observed overlap of short action probes. If only the actuator has matched support, leave object alignment unresolved. Never assign a global sign, angle or reference site from a probe target. A fit that improves a within-site score alone does not solve the sharing problem.

### A transport learned from interventions

The previous question bank rewards a repeatable answer at one address. A stronger requirement is to retain an answer about how the active parts relate after a common change of address. **I** supplies signed motor and external changes. **II** lets us rename sensor letters without losing their content, subject to keeping the inverse. **III** permits sharing a read program across addresses if transfer pays for the learned dictionary. The following hypotheses concern the camera. They do not follow from the axioms alone.

1. Components of a nonoverlapping raw block responding together admit a sparse relation. Connect two letters when no third is more similar to each than they are to one another, using cosine similarity of signed intervention histories. In a graph locally generated by commuting independent moves, opposite directed edges of a square represent the same letter change. Two consecutive edges with different endpoints and no other two-step route through the square continue the same change. Take the equivalence closure and retain inverse pairs. Reject inconsistent paths. Measure the same construction after reindexing the block components.
2. A learned change can continue to another token. Match the outgoing and incoming banks of components where the within-block operation ends. Require positive mutual maximum correlation of their signed responses. Check cycles and report unsupported tokens. No manually supplied neighbor labels, image positions, object poses or geometric transforms are available to the estimator. A sparse or noncommuting process may defeat this construction.
3. Suppose a measured family of address shifts acts on a linear attention response \(f_r\) as \(f_r\mapsto c_r f_r\), where \(|c_r|=1\) and \(c_{r+s}=c_rc_s\). This is the scalar character law on the inferred commuting generators. The contraction
\[
 B_{rs}= f_r f_s \overline{f_{r+s}}
\]
then survives a common shift. Its imaginary part can distinguish reversal since conjugating all responses conjugates the product. Power \(|f_r|^2\) always loses this distinction. This is an algebraic contraction of channels, with no rotation of the physical state. Occlusion, cropping, interference, missing addresses and an inaccurate representation of the shifts can break the premise. Test the imaginary and full products against power at equal sensor access. Keep separate low-rate channels that change with address, since the quotient alone cannot locate the object.
4. Fit all support, linear response filters and line numbers on the training rectangles alone. An analytical initialization must be measured separately from any subsequent neural optimization. There is no automatic right of residence for a draft. Compare on the original locked development recordings and the three angle panels. A positive unseen-site improvement of at least 0.25 in angular score is necessary to advance the mechanism. Gate A itself still requires every axis and reassignment test. Do not use the diagnostic renders to choose individual channels or fit the filters.

### Optical fitting and test boundary

[Fit](../benchmarks/pb_fit.py) · [Frozen probe](../checks/pb_probe.py) · [Bounded runner](../checks/colab_pb.py). Each image starts at one root and offers one competing draft. No draft is classified as paid at the optical gate. Only the port modules on the cold path, the set map and the response map are optimized. The action law and interval map stay frozen. No latent memory comes from a paired image.

| Operator | Extra hypothesis and boundary | Rejection test |
|---|---|---|
| Paired addressing | Under I, local intervention energy marks where two actual RGB measurements differ. Compare the normalized sum of the two ownership maps with the normalized squared change on each nonoverlapping block by squared Hellinger distance. Weight comparisons by measured energy. The assignment of change to individual images remains latent. | Low addressing loss with poor transfer to independent recordings rejects localization as sufficient for reading. |
| Lift and separation | Under II, a detached root can predict repeatable port content. Fit the predicted field by relative squared error. Under reassignment the independent-peer assumption predicts small paired power and small kernel dependence. The off-diagonal camera settings use independently sampled contexts. Penalize positive normalized dependence and the paired change relative to a different scene during training. | A missed coordinate or a large reassignment effect rejects the full operator. A small feature residual alone cannot validate separation. |
| Finite questions | Under III, normalize the three squared risks by the zero predictions on 128 fixed training rectangles, then add the two address terms, field error and two separation diagnostics with unit coefficients. This is a fit surrogate with fixed choices. | Compute paired skill against zero on the same 132 crossed development rectangles after training. A score above one in the training log is relative to the initial calibration block only. |

The optical development split fits a ridge probe on 66 recordings and evaluates 22 other recordings from the original calibration families. It uses all twelve sampled times per recording. The separate 97-family probe split remains available for confirmation. The full A decision also requires checking paid residence. The numerical screen conservatively requires both the normalized kernel statistic and the relative paired change power below 0.01. Only the original gate determines task eligibility. No score from development alone admits an edit or authorizes B.

### 2. One kind of resident

Each scene starts with exactly one row, \(V_0=\{0\}\). Only row 0 receives the action. A row stores a 128-dimensional mean, diagonal precision, a read address, a clock, an identifier, delayed incident messages and a lease account. The mean is the state probed by Gate A. Precision is uncertainty metadata. No coordinate, velocity, mass, entity type or level has a prescribed index.

| Operation | Concrete interface |
|---|---|
| Tokenize | Reshape one 224 by 224 RGB exposure into 196 nonoverlapping 16 by 16 blocks. Apply one 768 to 192 linear map, add 196 learned line codes, then three attention blocks of width 192. No sliding filter or fixed spatial basis. |
| Root and lift | Eight 16-wide cross-attention reads produce the root measurement. Subtract the detached root's predicted token field as in [the original lift](#1-one-read-and-memory-update). Preserve the root for inversion. Charge rounding and discarded fields explicitly. |
| Shared bus | Use the predicted mean and a shared proposal query to read 192-wide delayed resident tokens. The result changes only the sensor address. A purely internal cache can use the transition prior without new optical precision. Its uncertainty still depends on its parents. |
| Competition | For each token, normalize over active queries, the current trial query and a fixed zero-logit sink. Normalize each read over its owned evidence only afterwards. Pass total ownership into reliability estimation so that an empty read cannot become confident merely by renormalizing. |
| Belief | A shared 128 to 128 projection followed by softplus gives evidence precision, scaled by owned mass. Fuse in natural parameters by the [precision rule](#1-one-read-and-memory-update). If both sources are absent, abstain and charge the missing answer. The root must be observed or the episode is unscorable. |
| Cold read and goal | Use zero prior precision and new scratch for **each** image. The same learned read programs apply to each. No current observation, trace, later plan, or hidden state may seed the goal. A cold draft can help simulate, but cannot be reported as a resident. |

The query uses prior information to choose evidence. It must predict a **likelihood increment**. Returning a posterior that already includes the prior would count history twice. Calibrate predicted confidence against held-out error with and without occlusion. Replaying an identical exposure supplies no new measurement. Propagating an uncertain prior does not promise permanent memory.

A measurement supplied as a posterior must first remove the reference information already inside it. For Gaussian natural parameters \(\eta=\tau\mu\), use
\[
 (\Delta\eta,\Delta\tau)=(\eta_{\rm read}-\eta_{\rm ref},\tau_{\rm read}-\tau_{\rm ref}),
 \qquad (\eta^+,\tau^+)=(\eta^-,\tau^-)+(\Delta\eta,\Delta\tau).
\]
This requires a common likelihood and a known reference. A reader emitting a likelihood increment directly needs no subtraction. Reject an invalid negative Gaussian likelihood precision, and abstain on zero total precision. Replaying an old event cannot justify a new increment. [Exact information identity](../../Meta/FINDINGS.md#evidence-that-has-already-been-counted).

The visual and internal inputs have different evidential roles. Internal tokens can initialize a program, carry a latch or change a prediction. Reprocessing them cannot increase the observation precision of that same prediction. Compute new precision from fresh port evidence only. A deterministic internal row inherits uncertainty from its parents. Track a shared origin when comparing joint savings.

At the proposed 8-bit storage precision per mean and log-precision entry, the two arrays cost 2,048 bits per resident before the address and metadata. Include an occupancy code for missing dimensions, saturation events, pending messages, prior buffers, program storage and temporary work. Quantization and Gaussian beliefs are approximations to [the finite cut](../../Meta/META_THEORY.md#21-three-axioms).

### 3. Predict first, then pay for graph changes

Use \(h_i=[\mu_i,\log\tau_i]\) with a reserved code for missing precision. Accept one to five raw commands per transition. Zero-pad the two-component action interface and append a five-bit validity mask. Both go only to the root. The length of the time step is public. The shared operator performs

\[
\begin{aligned}
\tilde h_i&=h_i+F_{\rm self}(h_i,\mathbf1_{i=0}\operatorname{pack}(w)),\\
z_{ji}&=\langle Q\tilde h_i,K\tilde h_j\rangle/\sqrt{128}-\beta,\qquad
g_{ji}=\operatorname{clip}((z_{ji}+1)/2,0,1),\\
\hat h_{i,r}^-&=\tilde h_i+\sum_{j\ne i}g_{ji}F_{{\rm pair},r}(\tilde h_i,\tilde h_j),
\quad r=1,2,3 .
\end{aligned}
\]

The two output halves parameterize a mean and log precision. Bound precision by the finite code range. Gates are independent with exact zeros. Evaluate cheap routing before paying for a message. Keep each bootstrap branch separate during imagination. Combine their means and within- plus between-branch variances for the next real filter update. Synchronous delivery prevents an uncontrolled algebraic loop. A relay needs two deliveries. For rapid relays use single-command ticks and measure the extra cost. No adjacent state difference or geometry enters this update.

**Trial and edit.** A shared proposal query reads unexplained sensor or internal evidence. Generate proposals sequentially by attenuating previously claimed mass in scratch. At most four trials and a 32-tick replay ring are initial resource choices. A transient draft may warn before impact. It earns no persistent memory from its own forecast. Any resident may nominate a candidate. Its paid benefits must eventually affect a declared root intervention question. Audit incoming, outgoing, joint-only and delayed effects on locked response windows.

\[
\boxed{\min_{c}\mathcal C_N(c)\quad
\text{subject to}\quad
\mathcal D_{{\rm do},q}(c)\le\varepsilon_q\ \text{for every promised }q,\quad
B(c)+|W_{\rm scr}(c)|\le B_{\rm core}.}
\]

Here \(\mathcal C_N\) includes the response transcript and the implementation account over \(N\) ticks. In practice compare measured response risks to predeclared per-family tolerances. An informative family must beat a frozen state-blind control at matched interventions. A family with no measurable signal is unresolved. Select tolerances on calibration data before looking at the test set. These tolerances and deployment memory limits remain configuration inputs. Do not claim the constrained optimum from a training loss.

For the [Axiom III comparison](../../Meta/META_THEORY.md#21-three-axioms), use one predictive transcript and one implementation ledger. Charge each resource once. The edit score is

\[
\Delta\widehat{\mathcal J}
=\widehat G_{\rm response}
+C_{\rm impl}(\mathcal G)-C_{\rm impl}(\mathcal G')
-\kappa(\mathcal G'\mid\mathcal G).
\]

Compare calibrated joint response codes or disjoint questions. Summing several descriptions of the same observation overstates savings. Separate **resident width** from **innovation** \(D_2(q_t\Vert\hat P_t^-)\) and **physical erasure**. The expected innovation equals conditional information under exact Bayesian updating. Use it as a rate proxy for update coding. Do not invoice it again as a second transition surprise. The first read needs an initial code. Lease, edge and message costs must correspond to a declared code or separately reported resource budget.

1. Before teaching an edit, split proposal, fitting and audit windows by complete recording. Freeze the incumbent and alternatives before the audit. During cold construction retain a feasible reference or report that no graph is feasible.
2. Replay each graph from the same pre-event boundary. Compare a single fork, a joint fork, replacement, edge deletion and lease expiration. A pair can pay even if neither member passes alone. Persistence and exchange diagnose the case. They are insufficient as a universal admission test.
3. Take one affordable, tolerance-preserving positive winner per epoch. Otherwise keep the incumbent. Test downstream closure before removing a replaced process. A one-frame cue can justify temporary use even when it cannot pay a long lease.

This permits two distinct uses of a row. A new external distinction can reduce response error. An internal row can compute the same answer with fewer reads or shorter delayed paths. Repeating this rule creates abstraction without a fixed tower. An explicit XOR row that neither saves work nor recovers lost history should lose its lease.

**Learning schedule.** At A, fit the two main effects from the root and the draft independently, and fit their optical interaction from the joint state. Fit the lift by predicting the detached port field from the detached root. Apply the intervention U-statistic only to external reads under random reassignment. At B, fit actual five-block paths, predicting fresh questions at each prefix. Use independent recording-level bootstrap draws for the three final maps. Fit precision with a proper variance-sensitive score on fixed response residuals and verify coverage. Reserve the final independent bank for auditing. At C, no model parameters change. Online state, scratch and tested graph edits remain distinct from gradient updates.

**One deployment tick.** Receive an exposure and the last issued word. Deliver pending messages, fuse the new evidence once, and evaluate any *previously committed* forecasts whose responses have arrived. At a designated boundary accept at most one paid edit. Prepare the next query and simulate legal future words using copies of the graph. Issue the selected prefix through row 0, store the forecast before observing its consequences, then discard imagined states. An isolated single-frame call starts from row 0. It may evaluate a previously validated growth program on current evidence. It cannot copy a prior episode's rows or assert that a first-frame proposal has already been validated by its own future.

### Validity before search

**Replacing a live flow.** Transfer the in-flight state, then run the replacement with its own updates. A shorter rule may [skip an inaccurate intermediate representation](../../Meta/FINDINGS.md#can-a-shorter-theory-succeed-where-its-intermediate-model-fails) if the released obligation is genuinely private. [Exact elimination](../../Meta/FINDINGS.md#how-can-a-flow-absorb-another-without-keeping-its-implementation) provides a test for a linear approximation. Actual action effects can be [audited at the first policy disagreement](INTERVENTION.md#one-randomized-decision-at-the-first-disagreement). Retain the original protected questions and benchmark gates.

[Transcript theorem and counterexamples](../../Meta/FINDINGS.md#how-far-can-the-controller-trust-its-own-model) · [Finite binary audit](../model/pb_validity.py) · [Exhaustive comparisons](../checks/pb_validity_contract.py). The finite auditor consumes normalized next-answer probabilities and conditional counts. A latent distance, a point estimate or a list of disagreeing heads is insufficient. No horizon has been certified on the current visual system.

* Fix an observable event alphabet, the starting boundary, action set and allowed feedback before comparison. The raw response excludes the controller's own mask. Distinct histories cannot be pooled by the candidate representation without evidence that the pooling is valid.
* Look for forecasts improved by extra history and for calibration error at fixed state. Compare a different readout, a reread or an additional state bit according to which test failed. Check consistency on shared charts separately.
* At each proposed depth bound cumulative conditional KL over the feedback tree. The planner may select among branches included in a simultaneous certificate. Outside it, record unresolved coverage, shorten the plan or request a new observation. A binary test controls that experiment alone. The optical, dynamics and planning gates keep their original definitions.

### 4. Directed planning under a deadline

Use \(\Psi(M)=[\mu_0,\sum_{i\ne0}\phi(\mu_i)]\) with a shared 128-wide set map. Test that distinct tasks remain distinguishable after pooling. The target is a set of acceptable states under the task contract. A visual goal is encoded by the same cold read. Goal coordinates, success flags, simulator state and rewards stay outside the policy.

Choose a finite command alphabet with a full-support prefix code \(Q_\Sigma\). For deterministic transitions, define

\[
d_B(x,G)=\inf_{\substack{|w|\le B\\T_w x\in G}}
\sum_j-\log_2 Q_\Sigma(u_j\mid x_j).
\]

Use infinity for infeasibility and zero for an already met goal. A fixed word format or a priced stop symbol is required. For exact intermediate states, concatenation gives
\(d_{b+c}(x,z)\le d_b(x,y)+d_c(y,z)\).
For a set of intermediate states take the worst affordable continuation or retain the endpoint. A noisy plant needs a stated success probability and a policy rather than an open-loop reachability promise.

For a reusable surrogate, map the pooled state to eight groups of 16 interval endpoints. For each group take the length of the union of forward intervals \([f_j(x),f_j(y))\), empty when the right endpoint is smaller. Sum over groups. Every interval from \(x\) to \(z\) is contained in the union through \(y\), so the surrogate obeys the directed triangle inequality. It can be asymmetric and can assign zero to distinct states. It approximates an unrestricted distance. It cannot certify finite-time feasibility.

Fit with squared error on shortest **observed** coded paths between relabeled endpoints on a calibration graph. Their costs are upper bounds for the corresponding feasible deterministic problem. Use imagined shortcuts as proposals pending a measured check. Attach remaining duration to search labels, reject paths exceeding the budget and mark unverified feasibility unknown. At zero remaining budget use the terminal acceptance contract or a declared visual approximation. Never award a free continuation. No separate scalar critic is fitted.

**Autonomy.** On a declared, feasible menu of future controls, use a fixed measurement of the root response. Define \(A(P)=\max_\rho I_\rho(U;Y^0)\) over distributions on this menu. For the same hypothetical boundary, compare the full graph with the graph whose incoming root edges are cut. Use the positive drop \([A(P_{\rm free})-A(P_{\rm coupled})]_+\). This is a model-based control proxy. A common invertible displacement can change the response law without changing capacity. An action permutation can preserve capacity while changing its meaning. Keep the [earlier response KL](#4-directed-reachability-and-autonomy) as a separate diagnostic.

\[
\boxed{
\mathcal J_B(w)=\ell_\Sigma(w)
+\widehat d_{B-|w|}(\widehat M_w,G)
+\sum_{\tau\le |w|}\left(
[A_{\rm free,\tau}-A_{\rm coupled,\tau}]_+
+\operatorname{JS}_{r}(\widehat P_{r,\tau})
\right).}
\]

Price continuation only once. The ensemble JS uses a common externally defined measurement and an equal mixture of three predictions, bounded by \(\log_2 3\) bits per query. The additive risk convention is a hypothesis. Calibrate it against realized decisions. Count all model calls, including continuation probes. Reuse shared prefix branches where possible.

**Important exception.** A single-impulse avoidance trial with no further command rights can leave zero future capacity for every choice. In that protocol specify preservation of the issued root response as the task query, comparing coupled and free response laws for the issued command. Report it as a response-preservation task. The capacity-only ablation must report ties. Pure autonomy cannot infer all task preferences from I–III.

### 5. Parameter and execution contract

| Shared part | Dimensions or change from the prototype | Parameters |
|---|---|---:|
| Token port, attention, reads and predictive lift | Existing port shapes, without forced unit norm | 3,193,378 |
| Observation precision and internal token | 128 to 128 and 128 to 192 | 41,280 |
| Self evolution | 271 to 1,024 to 2,048 to 256 | 2,902,272 |
| Routing and three exchange outputs | Two 256 to 128 maps, one bias, 512 to 1,536 to 3,072 to 512, then three 256-wide outputs | 7,542,785 |
| Set map | 128 to 128 to 128 | 33,024 |
| Fixed-question predictor | 256 to 256 to 32 | 74,016 |
| Interval embedding | 256 to 256 to 128 | 98,688 |
| **Total** | **Shared across any resident count** | **13,885,443** |

**Implementation boundary.** [Tensor and finite checks](../checks/pb_contract.py) cover the actual layer counts, optical contrast gradients, cold read, masked evidence, receipt order, single-port transitions, three distinct branch paths, paid whole-graph edits and directed interval distance. The core simulates fixed-point storage with floating tensors. It supplies one alternative optical read at a time. A separate replay evaluator must provide matched costs, question risks, closure and lease accounting. Per-row clocks, persistent identities, the full four-trial scheduler and replay ring, calibration, trained bootstrap members and the deadline planner are still design commitments. No run of these checks establishes gate A, B or C.

The parameter budget includes the training response map. It excludes audit-only probes, transient activations and storage for the graph. Sparse messages do not remove the cost of a dense routing pass. [Design checks](../checks/pb_design.py) verify the arithmetic and finite examples without training a model.

| Stage | What is trained or fixed | Decision |
|---|---|---|
| A | Fit the token port and response map with paired observations. Measure external means after independent hand reassignment. Probe a cold draft and a paid read separately. | Each block coordinate R² at least 0.97 and intervention dependence below 0.01. Report paired power and all failed coordinates. A draft alone cannot certify growth. |
| B | Freeze the accepted reader. Fit shared transitions on measured continuations, including real command branches and delayed responses. Evaluate on locked contact windows and independent nuisance interventions. | External \(R_{\rm do}(10)\ge0.50\), 15-step mean norm shrink below 2% and nuisance edge gate below 0.02. Measure means before storage normalization. Check uncertainty and directional response error separately. |
| C | Freeze all weights, codes and budgets. Run joint and object-only scoring, remote parking and both incoming cases with matched controls. | 150 clean, 150 perturbed, 50 remote-goal trials, 128 direct and 128 relay encounters per declared evaluation stream. Report physical outcomes, paired differences, calls, time, residency and ancestry. |

**First discriminating test.** Hold the observer, data, read budget and parameter count fixed. Compare a self-referential latent target with the same model constrained by the external response questions. A lower internal loss with no held-out response gain rejects the proposed anchoring benefit. Before claiming abstraction, require a replacement to meet the same future-query tolerances while reducing measured cost. The earlier runs provide counterexamples and instruments only.

## Design history

## Four structures and two bit objectives

**User proposal recorded 17 December 2026.** This section preserves the original equations and their intended consequences. The [current design](#current-design) specifies revisions and tests. The [earlier contract](#earlier-frozen-contract) is retained for comparison.

The only directly commanded flow is the root. Other sources may evolve independently. Discover which distinctions persist beyond the root and affect outcomes through a sparse directed graph. Learn and plan with a common unit of account, the bit. The proposal assumes no physical dimension, rotation law, rigid body, wall, collision radius or reward. It removes separate near and far guidance, eight-direction planning probes, hand-coded exponential bottleneck pricing, standstill penalties and the separate T5B terminal weights. T5B remains a local effort result.

### 1. One read and memory update

Under I and II, the observation port exposes nonoverlapping linear blocks with learned token indices to attention. There is no sliding convolution or fixed two-dimensional adjacency. A common relabeling of block tokens and their index table preserves the representation up to a permutation. Arbitrary changes to which samples form a block need a separate argument.

Each resident has a diagonal Gaussian belief \(q_t^{(i)}=\mathcal N(\mu_t^{(i)},\operatorname{diag}((\tau_t^{(i)})^{-1}))\). Read the root observation parameters by multihead cross-attention, then apply the predictive lift

\[
\widetilde X_t=X_t-\psi_0(\operatorname{sg}(\mu_{\mathrm{obs},t}^{(0)})).
\]

External reads compete across flows with the fixed null sink \(\varnothing\) for the residual tokens. The sink stores no persistent node. Each read returns an observation mean and precision. For a compatible Gaussian likelihood and predictive prior, multiply their densities. Completing the square gives the elementwise update

\[
\begin{aligned}
\tau_t^{(i)}&=\tau_{\mathrm{obs},t}^{(i)}+\widehat\tau_{t\mid t-1}^{(i)},\\
\mu_t^{(i)}&=\frac{\tau_{\mathrm{obs},t}^{(i)}\mu_{\mathrm{obs},t}^{(i)}
+\widehat\tau_{t\mid t-1}^{(i)}\widehat\mu_{t\mid t-1}^{(i)}}{\tau_t^{(i)}}.
\end{aligned}
\]

Use zero prior precision for a fresh frame or goal. Distinct predictions should help track visually similar sources. When observation precision vanishes, propagate the prior. This replaces explicit two-frame velocity differencing and hand-coded matching in the proposal. Both precisions zero leave a component unidentified. Avoid counting the prior twice when the query already uses history. Test identity swaps, uncertainty calibration and retention over increasing occlusion lengths. A prediction can drift without a new observation.

### 2. Survival on two tests

Under I and III, start every new environment at \(V_0=\{M^{(0)}\}\), \(K_0=1\). Write \(V_t=\{M^{(0)},\ldots,M^{(K_t-1)}\}\) so \(K_t\) always counts the root. Let \(D_2(P\Vert Q)=D_{\mathrm{KL,nats}}(P\Vert Q)/\ln 2\). A proposed node rate is

\[
R_t^{(i)}=D_2(q_t^{(i)}\Vert\mathcal N(0,I)).
\]

This replaces a blanket demand for full-rank activity. A dimension matching its reference incurs zero KL. The rate is a variational charge. It does not fix the number of physical bits allocated to a register.

For a candidate \(k\), compare persistent information
\(P_k=I(M_t^{(k)};M_{t+1}^{(k)}\mid M_t^{(0)},U_t)\)
with graph exchange
\(C_k=\mathcal I_{\mathrm{couple}}(M^{(k)}\leftrightarrow\mathcal G,U)\).
The exchange test covers both an outgoing action effect and an incoming effect on a resident. Either direction can provide the evidence.

| Persistence | Exchange | Intended reading | Proposed decision |
|---|---|---|---|
| Zero | Zero | Constant or uninformative noise | Keep no record |
| Zero | Apparently positive | Root copy | Reject redundant state |
| Positive | Zero | Coherent independent distractor | Let the lease expire |
| Positive | Positive | Candidate external or hidden cause | Require positive net savings after costs |

Probe the null residual in temporary workspace. Admit a candidate only after the two tests and the edit charge, with a joint route for pure synergy detected by \(\mathcal H_e\), such as XOR with zero individual gains. Recurring savings must pay \(\kappa_{\mathrm{lease}}\). A depleted account returns its read to the sink. Test redundant copies, coherent nuisance motion, delayed impacts and joint-only effects. Specify the intervention distribution and horizon before interpreting predictive exchange causally.

### 3. World learning in bits

The command enters only node \(0\). Use a single shared ordered-pair operator and independently priced gates

\[
g_{j\to i,t}=\sigma\!\left(\frac{\langle Q(M_t^{(i)}),K(M_t^{(j)})\rangle}{\sqrt d}-\beta_0\right),
\qquad m_{j\to i,t}\sim\mathcal F_{\mathrm{pair}}(M_t^{(i)},M_t^{(j)}).
\]

Independent gates remove the requirement to distribute a unit of mass among incoming edges. Exact closure requires a discrete off event or another specified zero mechanism because a finite sigmoid is positive. Define \(\widehat P_i(u)=\widehat P(M_{t+1}^{(i)}\mid M_t,u)\). The proposed unit-weight world account is

\[
\boxed{\begin{aligned}
\mathcal L_{\mathrm{world}}=\sum_t\Bigg[&
\sum_{i\in V_t} D_2(q_{t+1}^{(i)}\Vert\widehat P_i(u_t))
+\sum_{i\in V_t} R_t^{(i)}\\
&+\sum_{i\ne j}g_{j\to i,t}\big(\kappa_{\mathrm{edge}}+R(m_{j\to i,t})\big)\\
&-\mathbb E_{u'_t}\log_2
\frac{\widehat P_0(u_t)(M_{t+1}^{(0)})}
     {\widehat P_0(u'_t)(M_{t+1}^{(0)})}\Bigg].
\end{aligned}}
\]

The last term scores the same observed root outcome under the issued and substitute commands. Its intended role is anchoring the root against collapse without EMA or pixel reconstruction. Node and message costs are intended to suppress duplication and favor transferable interactions. Specify the substitute law, finite coding precision, message reference, and possible overlap of charges before treating the sum as a code. Check for a constant representation, arbitrarily poor substitute likelihoods, hand leakage in free motion, and failure under changes of scene or role. Common units alone do not prove an optimal exchange rate.

### 4. Directed reachability and autonomy

Keep the root distinguished and pool only external rows,

\[
\Psi(M)=\left(M^{(0)},\operatorname{SetPool}\{M^{(i)}:i\ne0\}\right).
\]

Learn an interval quasimetric from unlabeled real transitions and imagined continuations. Require \(d_{\mathcal G}\ge0\), \(d_{\mathcal G}(A,A)=0\) and \(d_{\mathcal G}(A,C)\le d_{\mathcal G}(A,B)+d_{\mathcal G}(B,C)\). Opposite directions may have different costs. Use a specified action code to price reachability in bits. Expected steps need an explicit conversion. Set pooling must preserve distinctions that affect the decision.

For a horizon \(H\), let \(P^0_{\mathrm c,\tau}\) be the predicted root law under full coupling and \(P^0_{\mathrm f,\tau}\) its law under the same command word with incoming root edges closed. For ensemble member \(r\), let \(P_{r,\tau}\) be its forecast and \(\bar P_\tau\) the mixture. With the proposal's ensemble KL written as the member average, the reward-free objective is

\[
\boxed{\begin{aligned}
\mathcal J(u_{t:t+H-1})={}&
d_{\mathcal G}\!\left(\Psi(\widehat\mu_{t+H}),\Psi(\mu_{\mathrm{goal}})\right)\\
&+\sum_{\tau=1}^{H}\left[
D_2(P^0_{\mathrm c,\tau}\Vert P^0_{\mathrm f,\tau})
+\mathbb E_r D_2(P_{r,\tau}\Vert\bar P_\tau)\right].
\end{aligned}}
\]

Omit the first term when there is no goal. The second prices departures from free self-control and the third prices disagreement. The proposed tests are block-first then remote hand parking, wrong-side approach without explicit waypoints, and direct or relayed avoidance with harmless moving controls. The triangle inequality alone does not ensure a useful ordering of approach paths. Compare predicted reachability with actual remaining control cost and test whether the autonomy term also penalizes useful contact.

## Earlier frozen contract

This is a new model family. Previous engineered geometry and previous optical and transition weights are excluded. One root owns the only command port. A null destination is an attention outcome with no stored row. The upper bound on scratch reads is a resource bound. Inputs are nonoverlapping raw blocks, a single linear patch map and a learned table of token indices followed by attention. All parameters start in this project. No physical coordinates, wall margins, rotational formulas, object labels, actor masks, pretrained backbone, pixel decoder, cross-entropy loss, critic or scalar reward are model inputs or targets. The range is 10 to 15 million parameters. A state is a 128-dimensional latent, never a pair of image coordinates.

## Operators, assumptions and refutations

| Axioms | Assumption and derivation | Failure observation |
|---|---|---|
| I, II | At a fixed port, two independently varied contexts alter different local samples. Cross two settings of the port and two contexts. Differences along each axis of that rectangle estimate where changing that axis changes the input. Fit attention scores by squared error in relative patch change. | Hand reassignment changes the surviving external code or external response remains unresolved. This intervention access is stronger than passive video. |
| II, III | When learned local measurements retain relevant distinctions, a finite dictionary of token indices can locate evidence. A learned line number has no built-in adjacency or metric. Eight simultaneous attention reads fit one narrow record. | The frozen linear readout cannot recover position and orientation within the declared tolerance. |
| II, III | Given a root, subtract the least-squares prediction of the feature field. This is a reversible lift only with the root retained and exact arithmetic. Score residual dependence by a centered kernel U-statistic on separate interventions. | Test dependence at or above 0.01 rejects the read. A zero mean residual alone proves no independence. |
| I, III | A predictive query and a null destination select among competing local explanations. A signed code difference for the same physical response under different actions can pay for a temporary proposal. Charge a constant lease. | A candidate lacking positive net response savings must expire. When two individual improvements vanish, evaluate their joint response separately. |
| II, III | At fixed resolution and scale a constant representation loses marginal information. Per-row variance and covariance penalties plus a finite quantizer discourage collapse. | A low effective rank, negative motion skill or a failed optical response refutes useful noncollapse. Fixed norm alone says nothing about predictability. |
| I, III | Two readings may capture the relevant memory. Concatenate the latent and its innovation. A shared self update injects commands only through the root. Pair messages receive only proposed states. An independent sparse gate permits no incoming message. | Any dependence of a disconnected non-root prediction on the command violates the port. Weak action response or active nuisance edges reject the transition. |
| II, III | Three independently resampled message outputs approximate uncertainty. Charge each open link and its transmitted energy. A sphere of fixed radius limits radial loss. | Lower variance with no better outcome cannot certify calibrated uncertainty. Measure radius before and after normalization. |
| I, III | Task-dependent effort costs use inverse action variance, plus a finite positive hand price. Candidate-dependent exponential hand pricing can reverse an object improvement. Charge each latent lever probe, disagreement and departure from the no-incoming-edge continuation. | Test task outcomes against the frozen public reference. Candidate rankings need empirical validation. The shield may reject useful contact. |

## Order of evidence

A requires all four block probe R² values at least 0.97 on the 128-dimensional external row and intervention leakage below 0.01. Freeze the readout before scoring. Report separately the unbiased normalized kernel cross-dependence under independent hand reassignment and paired change power relative to independent scenes. Do not use the simulator targets in optimization. The hand baseline and coordinates are evaluation-only. B requires external R_do(10) at least 0.50 on the original 511 contact windows, 15-step norm loss below 2% and interference gate below 0.02. C requires both previous decisions. Use the original 150 clean, 150 perturbed and 50 parking trials plus direct and indirect avoidance. Retain earlier results under distinct names. An optical draft is diagnostic unless it has earned its lease.

Codex assisted with this implementation and record.
