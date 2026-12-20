# Can a controller measure the harm it prevented?

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [General ambiguity](../../Meta/FINDINGS.md#can-a-successful-avoidance-still-teach-what-was-avoided) · [A warning can change much later outcomes](../results/pb_gcfa/online/LOCAL_PRICE.md#transfer-to-fresh-layouts)

## A question about the actual intervention

P0. The earlier [one-path calculation](MEASUREMENT_BIT.md#how-long-can-a-changed-action-matter) compared bills for the same opportunity. In two independent studies, sometimes the test itself changed which future opportunities existed. We drop both the equal-quote and bounded-duration assumptions here.

* **I.** Consider the first point in a layout at which the warning policy Front would pay for a protected test and Retry would use the cheaper public test. Continue the selected program all the way to the original deadline. Each later request has a physical pass bit. Use the same assignment-independent requests to define both possible continuations. This coupling is part of the service.
* **II.** Keep a record of *which subsequent requests failed*. Encode a miss at lag $j\ge1$ by membership of $j$ in a finite set. Exclude the disputed request itself. A shorter suffix has no marks past its deadline. The record can be reduced to a single terminal flag for a question fixed in advance. Computing that flag can need more working memory.
* **III.** Count a protected layout once if any subsequent request passed which would have failed under Retry. A gain elsewhere cannot cancel that event. Charge the intervention and all actual failures separately. A controller can avert one failure and cause another. We retain both directions, reversal of total losses, and priced joint outcomes. These answer different questions.

Let $X_i$ be the potential Retry miss set and $Y_i$ the potential Front miss set for start $i$. A protected start has an avoided failure if $X_i\not\subseteq Y_i$. We keep the first disagreement, the whole subsequent tape, and all layouts with no disagreement. With no disagreement both programs issue identical commands by induction and the contribution is zero. There is no claim that a particular warning caused a particular later impulse. We are comparing **two complete programs**, including any differences in later actions.

## How much must survive after the correspondence is lost?

Imagine first that both lists of $n$ potential records are available but the pairings are lost. This question has more information than a randomized run. It provides a limit on what one should ask that run to retain. Use any finite partially ordered record alphabet with order $\preceq$ representing compatibility with *no* avoided failure. For example, partition the lag axis into bins and count misses in each. If the Retry vector is no larger in any bin, every Retry miss can be placed among Front misses at this resolution. With only the total count this comparison is scalar. With one bin per request the order is inclusion of miss sets. The completion model here retains no other start labels or timing constraints.

**One terminal bit suffices for the sharp forced count.** Among all re-pairings the minimum number of starts with evidence of prevention is
\[
 D_*=\min_\pi\sum_i {\bf1}\{X_i\npreceq Y_{\pi(i)}\}
     =\max_{U\ \mathrm{upward}}\big[\#\{X_i\in U\}-\#\{Y_i\in U\}\big].
\]
Upward means $x\in U,\ x\preceq y\Rightarrow y\in U$. Every displayed difference is a lower bound by pairing. For equality, match as many copies as possible along compatible edges. From unmatched left copies trace alternating paths, traversing compatible edges left to right and matched edges right to left. No reachable right copy is unmatched or the path would enlarge the matching. The reached left set thus has exactly the unmatched surplus over its right neighbors. Take the upward closure of the reached left records. It adds no new right neighbor, so the resulting one-bit question attains the bound. Any completion of the matching pairs the remaining copies incompatibly. This proves sharpness, including duplicate records.

The largest possible count follows by matching on incompatible edges instead. Inverting the two lists prices the opposite direction. Successively refining a nested partition only removes compatible edges. The forced count can only increase. With a known common horizon and only total misses, the lower bound is attainable even on the fine grid by nesting each smaller set inside its partner. These completions need not be physically realizable. For an unknown correspondence within public groups use the formula within each group. Conditioning on unique identifiers would give the paired answer by construction.

**Why timing matters.** Two layouts can have one miss each in both programs. If both reference misses occur at lag one and both protected misses at lag two, the totals force zero, yet both layouts must have avoided a failure and both must have suffered a different one. No detector of total losses recovers this distinction. The maximizing bit depends on both lists. Computing it from the very replies to be tested would leak the missing outcomes.

## From one randomized path to actual saves

Fix an upward witness $U$, or one per start from shared pre-assignment information. Include every start in a predetermined finite cohort. Assume that the layout and future outside draws for each program are fixed independently of the fresh private tickets. Selection into the disagreement cohort must occur before the first differing action. No resets of the actor at that point are allowed. Earlier treatments must not change later starts for this finite-population argument. Conditional on the eligible count $n$ and the number $m$ independently assigned to Retry by fair coins, the references are a simple random sample of size $m$. Equivalently assign exactly $m$ if the roster is known. There is no exchangeability requirement on the worlds or their responses.

Let $K$ be the unknown total of positive **Retry** flags under universal Retry. Observe $u$ positive flags among references and $v$ among the protected. Then
\[
 \Pr_K(U_{\rm seen}\ge u\mid m)=
 \binom{n}{m}^{-1}\sum_{j=u}^{m}\binom Kj\binom{n-K}{m-j}.
\]
At one fixed deadline let $K_L(u)$ be the least feasible $K$ whose upper tail exceeds $\alpha$. Then with probability at least $1-\alpha$,
\[
 \boxed{\#\{\text{actually protected starts with a save}\}
     \ \ge\ [K_L(u)-u-v]_+.}
\]
Indeed at most $v$ of the $K-u$ hidden flags on protected starts can be matched by positive Front flags. Every other hidden positive forces a save by monotonicity. For the true $K$ a tail probability at most $\alpha$ occurs with probability at most $\alpha$, and the tail increases with $K$ by adding positive labels. The statement holds conditionally on any training record independent of these tickets. The actor sees only its selected flag at each eligible start. Its result is a confidence statement about the realized assignments. There is no imputation of the identity of a rescued layout.

**Sharpness of the two steps.** Among deterministic lower endpoints for $K$ increasing in $u$, raising the endpoint at $u$ would exclude $K_L$ with probability strictly greater than $\alpha$ there. Given only $K,u,v$, the positive part is attained by overlapping the two sets of protected positives as much as possible in the binary completion class. No optimality among all joint confidence procedures follows. With universal protection $m=0$ the rule returns zero, as it must. The same protected tape permits $X_i=Y_i$ or an additional hidden failure wherever a later success exists.

## Which opposite trial is worth its price?

For a fixed witness let $n_{xy}$ count the four pairs of potential terminal flags. Assign $m$ references. If $r_{xy}$ references fall in each cell, the exact probability is
\[
 \frac{\prod_{xy}\binom{n_{xy}}{r_{xy}}}{\binom nm},
 \quad \sum r_{xy}=m,\quad
 u=r_{10}+r_{11},\qquad v=n_{01}+n_{11}-r_{01}-r_{11}.
\]
Thus a paired *auditor* can integrate over every ticket allocation by integer arithmetic. Under independent fair tickets the unconditional denominator is $2^n$ with no fixed-sum restriction. Report the probability of certifying a positive count, the expected certified count and any overstatement. Dropping a protected trajectory to buy another reference can improve evidence but decreases the expected number of actually protected starts with a save. The latter equals $(1-m/n)$ times the paired count. This is the price in forgone gross saves, separate from actual motor charges. Optimizing an allocation against the unseen panel is an audit ceiling for that witness, never an action of the actor.

## Frozen randomization on the retained physical records

The previous experiments have already been examined in paired form. This is a **new private lottery on fixed historical responses**. We can obtain a conditional randomization guarantee because the procedure, eligible population and potential responses are fixed before the tickets are drawn. It cannot serve as an independent test of transfer to fresh physical layouts. An auditor already knowing the historical pairs must not choose a lottery, tune a witness on the test assignments, or reroll a ticket. The actor sees only the designated receipts from each file.

Use the original motor, all 384 [source layouts](../results/pb_gcfa/online/RESPONSE_FRONTIER.md), then all 576 subsequent original layouts from [the first](../results/pb_gcfa/online/QUIET_GRID.md) and [next two](../results/pb_gcfa/online/LOCAL_PRICE.md) panels. The revised motor shares starts and is excluded. Each layout is assigned once by an independent system-random fair bit even when no warning occurs. Keep the two resolution strata together. Index lag one by the first subsequent request, stop at the original deadline and pad unobserved time beyond that deadline with no counted opportunity. Use physical control under the earlier sealed-index coupling. No alternative state or scheduler label is a feature.

For lags grouped in bins of widths 1, 4, 16 and 128, maximize the positive difference in *observed flag rates* on the selected source paths only. Equalize list lengths by uniform repetition, use the alternating construction and keep only minimal generators. With an empty arm output the empty set. Apply the four learned bits to the selected target paths. Each receives error probability $1/80$. Success requires a positive simultaneous lower bound on at least one actually protected layout with an avoided late failure. Record abstentions, actual prices, physical and joint failures, reverse damage and the complete counts. No source performance claim. Retain the chosen paths' statistics before running the new paired audit.

For each fixed source witness calculate the design power of all allocations conditional on reference count and of the fair lottery. A separate ceiling fits from the two complete marginal lists of the evaluation population. Its witness uses information unavailable to the observer. Report it even if it embarrasses the trained witnesses. A positive result on this ceiling can never rescue the stated test.

## A flag that proves the most can be harder to verify

A second question arose after the negative draw. Was the rule poorly chosen, or could even a perfect choice of the feature have too little power? The [audit](../checks/averted_check.py) optimizes success directly. This part is diagnostic.

Fix $n$ and the same finite-population endpoint. Write $s=n_{10}$ for positive separations, $d=n_{11}$ for positives common to both sides. In this target cohort **every** protected late miss set is contained in its reference set, as checked by the paired evaluator. This extra fact was never supplied to the one-path test. It fails in development. It implies $n_{01}=0$ for every upward witness here. Hence the entire power curve is a function of $(s,d)$.

**A monotonicity useful for designing the experiment.** The test gives a positive count exactly when
\[
   \Pr_{K=u+v}(U_{\rm seen}\ge u)\le\alpha .
\]
At fixed $v$, increasing $u$ by one cannot increase this tail. Couple the two populations by flipping one negative to positive. The reference count can rise by at most one. At fixed $u$, lowering $v$ also cannot increase the tail. Thus changing any potential flag pair from 00 or 11 to 10 can only help, for every fixed assignment. Increasing $s$ at fixed $d$ helps. An increase in $s$ accompanied by a change in $d$ requires the full calculation.

For a fixed size $m$ and $i$ sampled single positives, observe $u=i+j$, $v=d-j$ when the sample includes $j$ double positives. Keep the terms satisfying the tail condition in
\[
   \frac{\binom si\binom dj\binom{n-s-d}{m-i-j}}{\binom nm}.
\]
Sum over feasible $i,j$. The inner sum is a single upper tail. We check the maximizers against the independent four-cell enumeration. Average with weights $2^{-n}\binom nm$ for the fair lottery, or maximize over $m$ for the best fixed reference budget.

### Searching only the disagreements

A general record has exponentially many upward families. In these data just $k=13$ target layouts have differing late miss sets. For every subset of these $k$ rows consider the upward closure of their reference records. This yields attainable $(s,d)$ pairs and a lower bound on the best possible power.

To upper bound all other choices, take any nonconstant upward set and retain only the closure generated by its type-10 rows. This shrinks the set. Every type-10 row remains a 10, and some type-11 rows may become 10 or 00. Write its resulting pair as $(s',d')$. Then $s'\ge s$ and $d'\le d$. Unless the original set contains the empty record, $d$ is at most the number of nonempty protected records. A constant set has no power. Test all $(s',j)$ for $d'\le j\le\#\{i:Y_i\ne\varnothing\}$. At $j=d$ this dominates the original power by the monotonicity result. If $s'+j>n$, use $\min(s',n-j)$ in place of $s'$, which still dominates $s$ at $j=d$. On the measured panels $k+\#\{i:Y_i\ne\varnothing\}\le n$ directly. If this upper search and the attainable search agree we have the **exact best power of any shared upward binary question**, including questions chosen with the benefit of all the paired data before assignment. They agree for all four resolutions in the report.

A more permissive oracle is allowed a different question at each start. It can make all $k$ separated rows 10 by admitting their reference record and its supersets. On identical rows the oracle can choose any number $d$ of constant positives. Thus its exact ceiling is the maximum over $s=k$, $0\le d\le n-k$. For a general cohort with $k$ actual saves this still gives an upper bound for the same test. Replace any 01 by 00, and on a saved row replace any other pair by 10. These changes never reduce power. The bound is attainable for the favorable case with no reverse differences and arbitrary per-start flags. As $k$ increases, the best attainable power cannot decrease since one more constant row can turn into a 10. This lets the auditor invert a desired power into a necessary number of informative starts.

These are ceilings for **one binary flag and this endpoint at a fixed fee**. Multiple simultaneous questions, enriched experiments, other statistics and sequential designs have different operating characteristics. Even a high power for the oracle would give the operator no knowledge of the right witness in a new world.

[Full receipts, exact power and failure cases](../results/pb_gcfa/online/AVERTED.md)

## A refusal rule before paying for evidence

There are two different decisions. One can ask whether a certificate is possible at all under a physical exposure cap, then whether the chance of obtaining one justifies the exposure. The first needs no model of the world.

Suppose a fixed roster has $n$ starts with $m$ assigned references. Set a target of at least $b\ge1$ actual protected saves. Even granting $v=0$ the number $u$ of reference flags must satisfy
\[
 \Pr_{K=u+b-1}(U_{\rm seen}\ge u)\le\alpha .
\]
A larger $v$ only makes this condition harder. The tail is nonincreasing along this diagonal by the one-flip coupling above. For one save the condition reduces to
\[
 \frac{\binom{m}{u}}{\binom{n}{u}}\le\alpha.
\]
Thus take the smallest feasible $u$, or declare the target impossible. This is sharp for the specified endpoint over binary completions, since a sample with this $u$ and $v=0$ crosses. A nonconstant upward flag excludes the empty record. Each positive reference therefore consumes a distinct layout with a real subsequent physical miss. It need not be a miss *caused* by the choice of reference. If even that much realized loss is unacceptable, decline the measurement or change the instrument. Choosing to stop early and still using the fixed-size tail would require a new coverage argument.

For the realized roster $n=80,m=46,\alpha=1/80$, any such one-flag certificate needs at least eight reference layouts with a later miss. With two positive protected flags the threshold rises to thirteen reference flags. Reducing $m$ lowers the required count but can make the revealing sample extremely unlikely. For example, $m=1$ permits a positive decision at $u=1,v=0$ exactly at the fee boundary. On a population with just one positive reference flag and universally zero protected flags this event requires assigning the sole informative start to the reference. It then proves a false positive with probability $1/80$, saturating the error allowance. The existence of a crossing alone is a poor objective for choosing a probe.

## Choosing an exposure budget without the missing pairs

An allocation computed from all four hidden cell counts is inaccessible. A weaker input suffices for a sharp worst-case design. For one fixed flag suppose a prospective roster of size $n$ is guaranteed to have at least $R$ potential Retry positives and at most $S$ potential Front positives. The origins of such bounds must be specified separately. Write $p_m(a,b,c,d)$ for the exact crossing probability computed from the four-cell counts in order 00, 01, 10, 11 under a fixed uniform reference sample of size $m$.

**Corner rule.** The largest worst-case crossing probability with $m$ in a permitted set $\mathcal M$ is
\[
 \max_{m\in\mathcal M}
 \min_{\max(0,R+S-n)\le d\le \min(R,S)}
 p_m(n-R-S+d,\ S-d,\ R-d,\ d).
\]
Here the maximization is over fixed reference counts, with a uniform lottery at that count. The uncertainty class permits all binary completions satisfying those two marginal constraints. Start with any such table. Turn off some Retry flags until exactly $R$ remain. Turn on some protected flags until exactly $S$ are present. Under every fixed assignment the first operation can only reduce $u$, the second can only increase $v$. Neither can increase the chance of a positive lower bound. The modified table is at the indicated corner. Every integral $d$ in the displayed range realizes such a table, proving equality. This argument requires neither the actual correspondence nor an independence model between the two flags.

Given a desired power, scan permitted $m$ in order of exposure cost and refuse if the inner minimum never reaches it. To require a positive count that is also true, subtract the test size from the guaranteed crossing probability. In particular, if $R\le S$, a nested placement with no 10 cells is possible. At such a placement any positive bound overstates the number of protected type-10 events, an event of probability at most $\alpha$. **No fixed budget can guarantee power above the test size in this case.** This last obstruction holds even for randomized mixtures of budgets independent of the potential outcomes.

One can obtain simultaneous one-sided bounds on the finished roster using its own selected flags. Apply the exact sample endpoint to Retry positives and to protected negatives, complementing the latter bound. For four questions and two sides, $1/160$ per endpoint gives at most 5% error for these eight statements. They are a separate diagnostic family. The bounds describe the **finished** population. Transporting them to a new world requires a separate argument about how often that sensor flag can change. Reusing them to change the completed experiment would be invalid.
