# What can still be decided after the paths split?

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [Loss of the return certificate](SWEPT.md#how-much-of-a-competing-path-can-one-tape-price) · [Orientation symmetry](POLARITY.md#the-sign-that-no-passive-record-can-supply)

## Question and boundary

P0. A buyer has just lost permission to substitute its own fallback score for the unexecuted passive branch. Can the buyer still decide which program served more requests on the remaining suffix? We will seek a **lower bound on the realized advantage**, including every later physical failure. The missing reply at an individual instant may remain completely unidentified.

**I.** The passive reader cannot see the motor sign until after commitment. Once per request a latent direction may renew before the action, by any rule based on the previous joint history. On renewal the new direction is independently symmetric under negation, the motor bit is independently fair, and all passive evidence before commitment is invariant to simultaneously flipping them. The paired worlds use the same renewal process. Fix the passive program before observing the tape. Its actions and internal state may diverge arbitrarily from the buyer's. A public reference destroys the symmetry, so it cannot be present in this comparator.

**II.** The buyer can retain its own sign and first cue after delivery. Within a run of equal starting images assume at most two different first cue tags per sign in any interval with no renewal. This support hypothesis follows from a repeatable first response from a common physical start and two holds. Equality of images alone does not imply a common physical start. Allow failures of this premise explicitly.

**III.** Compare the same joint service under the shared action-index coupling. The sign error alone forces a miss. Price extra movement separately. No theorem asserts invariance to a new loss, arbitrary display or new action port. The three axioms fix the observation cut, memory charge and comparison. The renewal symmetry and the support bound are additional assumptions.

## What a contradiction proves

Collect first cue tags in two sets indexed by the sign revealed at the end of each word. Start new sets on a change of starting image, at no credit. Within a run, a third distinct tag with the same sign forces a renewal somewhere after the earliest retained observation and no later than the present observation. Count one, clear both sets and retain the current observation. The implied intervals of possible renewal edges are disjoint. A return to a previous tag never cancels a counted contradiction.

The count $W$ is the **smallest number of internal cuts** making the observed runs compatible with the support bound. Each earliest failure requires a cut somewhere in its interval. Cutting just before the offending observation leaves a feasible preceding piece and the shortest possible remaining suffix. Repeating gives both a feasible segmentation and a packing of disjoint intervals of the same size. If $B$ of the counted intervals have no true renewal, the actual renewal count $K$ obeys $K\ge W-B$. This inequality holds on every tape even when $B$ is hidden. Keeping only low bits can merge tags, which weakens this lower count. An erroneous join of two starting images has the opposite risk.

## From forced cuts to lost services

After the first warning, begin counting on the **next** word. The warning word may seed the first tag set. The inclusion of each new word is predictable even in the joint filtration of both physical histories. At every selected true renewal the hidden passive sign error is a fair bit conditional on the past, by the simultaneous flip. The realized buyer tag and even the number of cuts can depend on that bit. No conditional fairness given the detected cuts is required.

Let $M$ count passive sign errors on selected true renewals. The process
\[
 Z=(5/4)^{K-M}(3/4)^M=(5/4)^K(3/5)^M
\]
starts at one and has conditional multiplier mean one, including intervals without a renewal. At the first crossing of $1/\delta$, stop and retain the value. At every finite deadline the stopped mean remains one, so the probability of ever crossing is at most $\delta$. For $D_0$ passive joint failures on the selected suffixes, $M\le D_0$. Therefore simultaneously over times and every fault allowance $b$,
\[
 B\le b\quad\Longrightarrow\quad
 (5/4)^{(W-b)_+}(3/5)^{D_0}<1/\delta
\]
except on an event of probability at most $\delta$. Take the smallest nonnegative integer $d$ satisfying the strict inequality. With $D_P$ observed buyer failures the realized advantage is at least $d-D_P$. This argument uses the monotonicity of a single latent process. It does not run a test on adaptively selected apparent changes. The largest $b$ for which the verdict remains positive quantifies sensitivity to the support premise.

A second route needs no support bound. If the conditional probability of renewal is at least $1/16$ on every selected word, the sign error probability is at least $1/32$. The process $(96/95)^n(2/3)^L$ for $n$ selected words and $L$ hidden passive sign errors has conditional multiplier mean at most one. Substitute $D_0\ge L$ and invert the same way. This route is given a rate. The first route never reads one.

## Frozen test

The 40600–40663 traces informed this design. On Short at 224 the older watch abandoned 2,682 requests. Removing the warning request itself left 2,654 later requests. We observed 147 disjoint contradictions with eight low bits and 49 buyer failures. The old 160 traces share the scheduling coins. The Padded examples warn against silently upgrading the support premise to a theorem.

Freeze the [one-path reader](../checks/blind_tail.py) and use the unmodified [physical driver](../checks/swept.py) on 40700–40795, 128 words each at 224 and 160. Short is the buyer and Skip the frozen comparator. Keep the strong Static and Prior short policies for descriptive service and cost comparisons. The issuer can locally observe consecutive start equality and cue revisit by comparing its own frames. Begin after the first failed cue revisit or the first changed start immediately following a purchase. Use every later word even on failed physical service. Reset the meter at a new layout and multiply evidence across layouts within size. The two resolutions are never counted as independent replications.

Register four one-sided statements at $\delta=1/80$ each, two routes at each size. Require a strictly positive aggregate lower bound to report certified superiority. For the receipt-only headline require zero unbacked intervals in the audit. Always report fault sensitivity, observed passive loss, the separate rate route, and any negative or inconclusive result. A lower bound exceeding the actual held-out advantage is a coverage failure. Estimate also the maximum input price for which the lower advantage survives using the smallest feasible passive input charge per realized sign and action index. No threshold changes after this test.

The audit may inspect the other paths and hidden scheduling fields only after calculating the single-path bounds. Replay sealed-field perturbations, compare the cut count with exact small segmentations, and keep comparisons that fail the constant-support hypothesis. No independent draw or reset of a prior history is available to the reader.

The probability statements concern a finite-horizon experiment with independent exogenous draws as specified. The reproducible driver uses distinct pseudorandom streams indexed by a layout seed. Inspecting deterministic replays can check coverage on those layouts. It cannot prove independence, conditional symmetry, or a population error rate for a seed-aware adversary. A reader able to recover future signs from the schedule would invalidate the argument.

## Design the common history before buying information

The first [held-out panel](../results/pb_gcfa/online/BLIND_TAIL.md) failed to certify superiority. Even revealing every passive sign error at every renewal gives only 155 forced misses against 159 buyer failures at 224 and 152 against 169 at 160. This is a structural limitation. In a relaxation that fixes those sign errors but leaves all other service receipts free, assigning a pass at every other word attains exactly that floor. The physical apparatus imposes additional constraints. The problem is how to avoid needing them for every comparison.

**Common history.** Choose a time to authorize the experiment from already delivered observations, possibly never. Until authorization execute the full passive program. Include every subsequent trial, starting with the first eligible request, even when no experiment is purchased. Require identical prior actions to give identical responses under the joint coupling. Before authorization every cost and score agrees by induction, including on runs that never authorize. The new question concerns this entire conditional policy against Skip on **all** layouts. The same lower bound $d-D_P$ on its authorized suffix therefore applies to the full campaign. No assertion that a reliable past predicts a reliable next step is needed for coverage. That prediction only affects power. Choosing the admissible layouts after seeing a buyer's outcomes would destroy the identity.

**Counting changes.** For $q$ distinct tag values and capacity $c<q$ per sign the greedy alarm needs exactly
\[
 \left(\sum_{i=0}^{c}\binom qi\right)^2
\]
states between observations for arbitrary signed tags at a constant start, excluding the running total. Each pair of sets is reachable. For two different sets on one sign, if the sizes differ, append enough fresh tags outside the larger set to overflow it. The smaller cannot overflow yet. At equal size first append a tag in one set alone. This either distinguishes immediately or reduces to unequal sizes. Thus no two reachable pairs may be merged. At eight bits this is 1,082,212,609 states or 31 bits, with 36 bits sufficient using two fixed arrays and lengths. Comparing full start frames separately costs up to $24s^2$ bits for one previous RGB image of side $s$. The hash, active policy, counters, and scratch space remain separate.

### What joint success tells us about price

On an authorized suffix write $I$ for total extra insertion input. Each ordinary action costs $e_t$ on the executed path. The passive ordinary cost $e_t^0$ has the same public lower floor $l_t$ for that motor sign and command index. Set $s_t=e_t-l_t$. Let $F$ contain the buyer's **physical** failures, regardless of sign accuracy. Let $b$ bound the number of words outside $F$ on which Skip serves the joint request at a strictly cheaper ordinary cost. This unobserved exception count differs from the false interval count $B$. Let $S(k)$ sum the largest $k$ savings $s_t$ outside $F$, saturating at the number available.

At price $p$ per integer input unit, if $p\max_t s_t<1$, on the same confidence event the full net advantage is at least
\[
 d-D_P-p\left(I+\sum_{t\in F}s_t+S(d+b)\right).
\]
Indeed for $D_0$ passive losses a saving can occur on $F$, on a loss, or on one of the $b$ exceptions. The resulting lower envelope increases with $D_0$ since a further loss permits at most one additional saving of price below one. Its minimum is attained at $d$ in the relaxation with arbitrary binary passive outcomes, independently feasible floors and permission to save on those sets. Assign losses then exceptions in descending savings order outside $F$, placing excess losses inside $F$. Set every permitted ordinary cost to its floor and the remaining costs to $e_t$. This proves sharpness for that relaxation alone. A histogram suffices because there are four possible ordinary actions for a given sign and index.

Taking $b=n$ gives the unconditional effort floor. Taking $b=0$ adds the explicit **no cheaper successful alternative** assumption on shared physical passes with passive joint success. Neither the axioms nor an equal image imply that assumption. Report the largest tolerable $b$, then open the passive path to count violations. All such implications hold on the same event. The output before that audit is a sensitivity curve.

A useful equivalent form includes the price of the decision procedure itself. For a cut fault allowance $a$ set $d=d(W-a)$ using the clipped cut count. Define $T=I+\sum_{t\in F}s_t+S(d+b)$. If the total additional computation and memory charge is bounded by $R$ in pass equivalents, the sufficient condition is
\[
                       pT+R<d-D_P,\qquad p\max_t s_t<1.
\]
Any slack in this inequality can be spent **once** on e.g. retaining the previous RGB frame. At $b=n$ the right input budget can be determined from the observed branch alone. This gives a price range even if the specified deployment price falls outside it. The evidence event already covers the entire curve. It does not grant the right to redefine the primary test after observing the tape.

### Independent test of the common history

Use untouched layouts 40800–40927 at both sizes, 128 requests each. The choice of eight came from inspecting earlier layouts including 40700–40795. Screen runs Skip on the first eight requests. At least one failed physical control commits it to Skip through the deadline. On eight physical passes it permits the previous Static purchase at each absent cue tag from request nine onward. Retain the same reader state. There is no layout rejection. Static and Short continue as separate unconditional alternatives. Keep the original price $p=48/659294$. The primary question is whether the buyer can certify a **positive full joint gain against Skip** in each size using only eight-bit contradictions and no supplied rate, with zero unbacked intervals on audit. Keep the two rate checks and the same four one-sided levels of $1/80$ for this separate experiment. Use the last common word to initialize the tag sets. Report both price bounds, both fault tolerances, the actual net result, joint and physical counts, and any sacrifice against unconditional purchase. The choice is frozen before the physical runs. The earlier suffix verdict stands.
