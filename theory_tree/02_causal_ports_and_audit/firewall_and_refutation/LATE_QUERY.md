# Memory before the question

[External context](AGENCY.md) · [Action contrasts](RESPONSE.md) · [Reversible state](../../Meta/FINDINGS.md#reversible-realization-of-a-logical-state)

## An obstruction to caching the last answer

In the previous test each pre-action history had to answer only one binary question. Caching a preferred action could attain the optimum with one bit. To distinguish that strategy from a reusable representation, give several histories the same present image x. Freeze a finite message M first. Draw a previously unknown menu Q independently of history given x. The decoder sees x, M and Q. It cannot consult the previous frame, the velocities, a history-conditioned codebook or another history in the batch.

Let \(y_{hqa}\) be a measured consequence, here motor travel, for history h and command a in menu q. For a deterministic finite test at fixed x with equally weighted histories and menus define the cost of identifying every member of a cell C with one message,
\[
 L(C)=\frac1{|Q|}\sum_q
 \left[\sum_{h\in C}\max_{a\in q}y_{hqa}
 -\max_{a\in q}\sum_{h\in C}y_{hqa}\right].
\]
The minimum possible regret for a b-bit message is exactly
\[
 D_b(x)=\frac1{|H|}\min_{\mathcal P:\,|\mathcal P|\le 2^b}
                         \sum_{C\in\mathcal P}L(C).
\]
For a fixed encoder choose the best common answer at each cell and menu. Conversely any such partition is an encoder. Fixing all independent coins, including shared randomness, gives a deterministic policy. The expected loss is at least the minimum over these policies. The protocol assumes one common code before Q, no correlated side channel and no later updates. Compute the optimum by partitioning subsets at their first remaining index. With unique winners, zero regret requires as many messages as distinct vectors of menu winners. With ties, the intersection of the optimal sets must be nonempty in each cell for every menu. Losing a comparison that never decides an action can cost nothing.

These are lower bounds for fixed realized test menus. The oracle knows all evaluated consequences. It is never used by an encoder. A single b-bit word can encode a nonlinear joint feature that requires many scalar detectors. The result does not identify a unique physical realization, and the optimum for one b need not refine the optimum for a smaller b.

## Does a single hierarchy suffice?

A stricter design sends the first b bits of a common string for every b. Its cells must refine one another. Give each depth from zero through m weight one, and use the same optimal decoding rule per cell. Write \(\ell(C)=L(C)/|H|\). The minimum summed regret of this design obeys
\[
 T_0(C)=\ell(C),\qquad
 T_j(C)=\ell(C)+\min_{A\subseteq C}\{T_{j-1}(A)+T_{j-1}(C\setminus A)\}.
\]
The empty set costs zero. This is a finite decision version of a question studied in [successive refinement](https://isl.stanford.edu/~cover/papers/paper94.pdf). The next bit defines a split and the two subtrees then have disjoint inputs. Conversely any two subtrees can be prefixed with that bit. This proves the recurrence by induction. Thus
\[
 \Delta_{\rm tree}=T_m(H)-\sum_{b=0}^{m}D_b\ \ge 0 .
\]
Exact equality means at least one common tree simultaneously attains all optima, since no depth can beat its separate optimum. A positive value rules out that particular requirement of successive refinement on this table. It says nothing against multiscale prediction or a network that revisits lower evidence to re-encode it. Count strict gaps above \(10^{-6}\) camera pixels and retain their magnitude. The resolution check replaces individual regret r by \(\max(0,r-0.25)\) before pooling. This is a one-quarter pixel tolerance per decision.

## A constructive test

For a fixed present and a hypothetical velocity history h, predict the root's free travel response \(f_h(a)\) with the frozen world model. The error relevant to choosing between any two probes in a common finite set A is
\[
 d_A(h,k)=\operatorname{osc}_{a\in A}(f_h(a)-f_k(a))
         =\max_{a,b\in A}|[f_h(a)-f_h(b)]-[f_k(a)-f_k(b)]|.
\]
It is a pseudometric under addition of arbitrary history-specific constants. Choosing by a representative k instead of h loses at most this much predicted travel for any submenu of A. If real and predicted responses differ by at most e uniformly, add \(2e\) for physical regret. If every difference \(f_h-f_k\) is L-Lipschitz and A is a radius-r cover of the feasible commands, replacing A by the full command set adds at most \(2Lr\). These conditions are not guaranteed at contact. A small error on the reference directions alone is insufficient.

Use an offline bank of 64 unlabeled two-frame velocity samples in root-relative optical frames. At a new image, transport this bank into the measured scene. Compare whole predicted response profiles over 16 fixed reference commands. Choose the first representative by minimum mean discrepancy on the bank. Each additional representative maximizes the decrease in mean distance to the closest representative. This may compare multiple cues before any single one has paid for a split. There is no atomic velocity-label supervision. The assignment is to the nearest selected representative. Only its integer index survives. The decoder can reproduce the dictionary from x and the common bank. The codebook lookup is a model computation and its memory and probe costs must be disclosed.

Three distinctions matter. The bank can fail to contain a useful motion. The forecast can fail even with the true history. The metric can preserve the wrong set of comparisons. Keep a full-history control, an empty-history control, a cached one-answer control and a same-bank Euclidean velocity code. Compare both the actual regret and the regret of the best possible decoder of each frozen message. For any encoder,
\[
 R_{\rm deployed}=D_b+(R_{\rm best\ decoder\ of\ M}-D_b)
                 +(R_{\rm deployed}-R_{\rm best\ decoder\ of\ M}).
\]
Every term is nonnegative. The middle term diagnoses the selection of distinctions at the available bit width. The last term diagnoses how existing distinctions were used, including model and representative error.

## Which lost distinction should a visual flow test next?

The [unknown-question calculation](../../Meta/FINDINGS.md#what-must-survive-if-the-future-question-is-still-unknown) assumes that the possible future readers are specified. The [delayed learning bound](../../Meta/FINDINGS.md#why-can-the-order-of-wide-and-narrow-reads-matter) shows why always passing the shortest current answer through the gap may prevent their discovery. The following procedure concerns a pair of candidate explanations. It neither requires a coordinate label nor certifies the whole untested question space.

**Nominate before seeing the response.** On the basis of completed earlier receipts fix an external binary event \(B\), its deadline, a physical policy and two hypotheses about the response. Keep the same public starting information. Let \(X\) denote ephemeral visual evidence available before an occlusion and \(A\) the action or complete word normally issued. The current delayed record \(C=C(X)\) must be sufficient to execute that word. Condition throughout on common context or private assignment coins when appropriate. If an action label alone chooses the word, \(C=A\) suffices. If the record is richer, split that actual record. Never grant the decoder the old image after the deadline.

**Try the existing record first.** If the hypotheses already predict different laws of \((C,Y)\), test those. Otherwise, under a common law of \(X\), let \(k_i(x)\) be the probability assigned by hypothesis \(i\) to \(B\) under the same physical action. Within a selected old cell \(c\), keep the sign
\[
                      S={\bf1}\{k_0(X)>k_1(X)\}.
\]
Leave all other cells untouched. This refines the old record into \(W\) with at most one additional symbol. The root still emits the original action. The [split calculation](../../Meta/FINDINGS.md#which-extra-distinction-can-be-tested-without-changing-the-action) shows that this choice attains the best separation for the given cell and event. Choose cells and events on older data and audit on future receipts. For a continuous record replace the cell by an explicitly charged, operational partition and check whether the hypotheses agree at that resolution. If the chosen sign changes a later command before measurement, the experiment has changed as well.

**Price the forecasts at the reader that will actually exist.** The two probabilities needed after the gap are
\[
                 p_i(w)=\mathbb E_i[k_i(X)\mid W=w,\text{available old record}].
\]
The event and the mapping from \(W\) to these probabilities must be stated in advance or computed from available data. Use a conditional model or a calibration table learned before this test. Storing two fresh real-valued predictions until feedback costs extra bits. An estimated conditional table can itself be wrong. Estimates chosen after seeing the event do not qualify. For the exact pair of hypotheses with equal old laws,
\[
             \mathbb E_W|p_0(W)-p_1(W)|
                  =\mathbb E_X[{\bf1}_{C=c}|k_0(X)-k_1(X)|]=:D .
\]
Inside each new cell the sign is constant. Outside it the pair already agreed on the old cell conditional event probability.

### Sequential test on one path

At test \(t\) let \(Z_t={\bf1}_B(Y_t)\) be the actual reaction. Register the forecasts \(p_{i,t}\) from the carried word and earlier audit record before the response. The null for hypothesis \(i\) is its conditional mean given this audit information, including all variables used to select, skip, forecast or stop the test. Balance the two audits with weights \(\alpha_i>0\) summing to at most \(\alpha\). For each \(i\) initialize \(E_{i,0}=1\) and update
\[
 E_{i,t}=E_{i,t-1}\left[1+\tfrac12(p_{1-i,t}-p_{i,t})(Z_t-p_{i,t})\right].
\]
A step multiplier lies in \([1/2,3/2]\) and has conditional mean one under the stated null. At the first crossing of \(1/\alpha_i\) or the finite horizon, the stopped expectation is at most one. Hence the probability of rejecting any true registered null is at most \(\alpha\), without independent restarts. Allocate fresh error allowances for further pairs or use a registered mixture. Use nonoverlapping reaction windows unless the filtration explicitly accounts for all intermediate observations and pending selections. A failure or timeout requires an agreed external reading and must not be dropped selectively.

When the rival conditional mean is correct, use \(\ln(1+x)\ge x-x^2\) for \(|x|\le1/2\) to obtain
\[
 \mathbb E\left[\left.\log_2\frac{E_{i,t}}{E_{i,t-1}}\right|\text{pre-response audit information}\right]
 \ge\frac{(p_{1-i,t}-p_{i,t})^2}{4\ln 2}.
\]
Under the exact split assumptions, averaging over the next carried word gives a lower bound \(D^2/(4\ln 2)\) on expected log evidence for the correct rival against the tested null. This is a conditional design calculation. It is not a guaranteed realized gain, a program edit credit or a neural training loss. Use exact finite arithmetic for the declared horizon or round the evidence downward after multiplication. Downward rounding preserves the rejection bound but can weaken power and void the log-growth calculation. Charge the counter, candidate tables, routing, reversible cleanup and all continuing shadow predictions.

**What to change after the test.**

* A rejected null identifies a failed forecast on the tested paths. A surviving rival can still be wrong. If both fail, reopen the law or the measurement model. No rejection leaves the pair unresolved.
* If a useful split survives a delayed trial, compare its retention with a present-frame refit, a cheaper reread and an update of an existing row. [Joint reads and the midpoint](JOINT_PROPOSALS.md#can-one-reaction-test-whether-the-old-state-already-carries-the-proposed-flow) can be evaluated on the same event. Separate the choice to test a distinction from the choice to keep using it.
* If the full current read under the current action gives both hypotheses identical external laws, a wider copy of that same evidence cannot decide this pair. Seek a different feasible intervention, sensing route or horizon. If none exists, the distinction is outside the current experiment.
* Preserve a separate chance of testing questions on which the current pair agrees. Two misspecified theories can make the same prediction. A narrow policy on a single unchanging action cannot certify adequate coverage of all other actions.

This is a prospective protocol. Its probability calculation concerns conditional forecasts at the port. It supplies no measured advantage on the visual benchmarks.

## Fixed comparison

For each of seeds 42, 43 and 44 use the same fit as the [exchange experiments](EXCHANGE.md), with a fresh independent stream at offset 1300 for the bank and at 1400 for 24 test geometries. Test all eight combinations of three external motions at each geometry. After encoding, reveal six binary menus of new equal-length motor pulses at arbitrary angles. No future branch enters the memory. Randomize the order of the histories independently of the code. Evaluate b from zero to three. Use the original driven kernel, fixed slots, flat whitened joint features at two widths, generic pair messages, instantaneous and timed exchange. The main comparison is two-bit response memory against two-bit velocity memory on the identical frozen exchange predictor. Require lower mean physical regret and lower encoder excess per seed for a consistent advantage. A tie or reversal leaves the claim open. Count how many geometries can actually refute a cached one-bit answer. This is a controlled optics test, not evidence of unconstrained abstraction or a general solution to JEPA.
