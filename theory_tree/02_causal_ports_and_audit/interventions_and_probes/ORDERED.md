# Which timestamp deserves a bit?

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [Phase reversal](../results/pb_gcfa/online/BURST.md#what-did-the-span-forget) · [Physical service](FIRST_LOSS.md#protocol-before-new-physical-outcomes)

## Commitments

An earlier audit gave opposite answers about which record transferred better. The shortest pair span forced 24 saved starts versus 18 for the first failed lag on the older layouts. The next panel gave 14 versus 21. A forced count uses both marginal lists. The acting subject has only its own history.

**I.** At a warning choose one private fair bit independently of the two continuations. The bit decides between Retry (reference) and Front (protected). Let $X,Y$ denote the respective sets of physical failures strictly after the disputed request. Precommit the same outside request tape. If $X\subseteq Y$, protection saves no later request. With one program selected, the subject observes one reaction and knows its own assignment. The reaction reader cannot see the role or its motor realization. Partial order and common exogenous requests are extra modeling commitments.

**II.** Compress late physical receipts to an ordered record $z$. Adding a failure must never decrease the record. Consider two monotone coordinates, 128 less the lag of the first failure and 128 less the shortest inclusive span of two failures. A missing feature has value zero. Allow one terminal alarm bit and charge its working state and fitted program separately.

**III.** Train on completed assignments only. A useful distinction makes the observed physical reaction tell the subject something about the private intervention in the direction compatible with a save. Balance the two empirical arm distributions to the intended fair prior. Choose the monotone bit that maximizes their empirical mutual information in this direction. The [learner](../checks/ordered.py) computes ordered response probabilities and then merges adjacent levels optimally. Small response alphabets and prior balancing do not guarantee generalization.

## Frozen test before new tickets

Training uses the issued records from the [previous lottery](../results/pb_gcfa/online/burst/tickets.txt), never an unissued continuation. Of 2,880 histories, 364 had a first warning at index at most 125. On an early-return reference use only the prefix before a protected word. No action, command width, geometry or seed enters the learner's two coordinates. The historical choice of the two families was informed by the previous paired audit.

The [frozen question](../results/pb_gcfa/online/ordered/study.json) fires when at least one row of this table holds. The values below are learned inclusive upper bounds. The first row needs only one miss. Once the first miss occurs, a live monitor needs only the widest still permitted pair span and the age of the preceding miss clipped to that span. Further misses can only shorten the best observed span.

| First failed lag at most | Shortest pair span at most |
|---:|---:|
| 1 | Unrestricted |
| 2 | 37 |
| 3 | 7 |
| 5 | 6 |
| 6 | 2 |

The onset-only learner chose a first failure by lag 7. The span-only learner chose a pair within 44 requests. All three use the same training sample and one terminal bit. The joint bit is primary. The other two are diagnostic controls. Measure the number of joint positive decisions with no input from the actor's ticket after the reader starts. Use whole continuations under the original motor, cut 9, gap 128, twelve calls per request, 128 requests, 224 on even seeds and 160 on odd seeds. The measurement cannot change the actions.

1. **Renewed future.** Replay the 364 old initial conditions through the first dispute inclusive, then continue physically from that point with fresh requests. Draw holds, sign, command and axis renewal schedule using the original generator at seed plus 40,000,000, starting at the next absolute index. Keep the current axis until the first scheduled redraw. No reset, resampling of the selected treatment or reuse of the old outcome at the dispute. The motor can change subsequent observations. The roster and first warning are known from earlier records. The response schedule is new. This tests transfer across future demands conditional on earlier opportunities.
2. **Fresh layouts.** Run untouched original schedules on seeds 48000–48383. Eligibility is the first warning at index at most 125. Keep every layout in service totals. This separate check may be underpowered.

Use one fresh independent fair coin per start. Record the selected paths and decision before executing the other programs. Test the joint bit on panel 1 at 5%, followed only on success by panel 2 at 5%. Use the exact [one-sided randomization count](AVERTED.md#from-one-randomized-path-to-actual-saves) for actually protected starts. Require a positive count on each to claim both forms of transfer. Report both, including any non-authorizing tail. No pooled rescue. The old data no longer contribute any votes to either test.

In the paired audit report the difference between reference and protected alarm totals for each learned bit, the maximum count forced by the two coordinates together, and their individual maxima. Claim a joint measurement advantage on a panel only if its signed difference strictly exceeds both learned single-coordinate differences there. Also report priced service, harmed starts, actual saved starts, and the probability of a positive fixed-sample certificate over the assignment law. Distinguish an offline fit on unseen alternatives from the selected-path decision. Independently rerun the first two cases of each panel and two eligible fresh cases. Keep negative results.

## Why predict a private action from the reaction?

Fix one opportunity and all information visible before the private coin. Write $A=1$ for reference and $A=0$ for protection. A reaction-only score $g$ predicts the probability of reference, using a fixed common order on observations. The assignment sign is kept out of its inputs. The actor knows it for scoring. We allow a bet to use the past, including fitted rules from earlier worlds. Its current rule must precede the coin.

**A complete class for a single opportunity.** Suppose that any ordered pair $x\preceq y$ is compatible with no physical save at this resolution. A proposed nonnegative evidence multiplier is $f_R(x)$ on reference and $f_P(y)$ on protection. The requirement of mean at most one in every such case is exactly
\[
             f_R(x)+f_P(y)\le 2\qquad(x\preceq y).
\]
Every feasible pair is pointwise dominated by
\[
                (2g(x),\,2[1-g(y)]),\qquad
                g(z)=\tfrac12\max_{x\preceq z} f_R(x).
\]
Indeed the maximum is increasing and at most one by the diagonal constraint. The same inequality proves domination on protection. Conversely every increasing $g$ is valid. When some ordered pairs are physically impossible this still suffices, with completeness only for the unrestricted order model. This explains why a prediction of one's own choice has evidential content in this protocol. An observer who can read the switch or motor word directly could predict the coin perfectly even when both physical responses agree.

**Only saves on executed protection.** The product has a stronger interpretation. Let $W_t$ multiply the displayed factors on the actual observations and let $W^0_t$ do the same with both responses set to the reference record $x_t$ for the current opportunity, leaving the actual past intact. $W^0_t$ is a nonnegative mean-one martingale under the independent fair assignments, even if future opportunities depend on earlier assignments. Until the first actually protected save, $W_t\le W^0_t$. The probability of ever reaching $1/\alpha$ before such a save is at most $\alpha$, by stopping the latter product at its first crossing and letting the horizon increase. The assertion requires a common potential pair fixed before each current coin. It does not require the same physical history to recur.

For $0<g_t<1$, charge every protected observation a possible inflation factor
\[
         r_t=\frac{1-g_t(y_t)}{1-\max_z g_t(z)} .
\]
At a time with at most $s$ actual saves, $W_t$ divided by the product of the $s$ largest charges so far is at most $W^0_t$. Only a protected save can inflate the product. This gives an anytime lower count by inverting the test, allowing a predeclared prediction rule to keep learning. A zero multiplier at an extreme probability can destroy future evidence, so an executable product needs a declared finite precision or floor. These product bounds motivate the learning objective. The prospective fixed-deadline trial uses the exact count test above.

## A single ordered score for every later price

Let $a_z=\Pr(A=1,Z=z)$ and $c_z=\Pr(A=0,Z=z)$ under the desired fair assignment law. Put $w_z=a_z+c_z$ and $p_z=a_z/w_z$ on its finite positive support. These are laws of *observed* pairs of private actions and replies. Both counterfactual responses to the same start need never be known. In the empirical fit each observed arm has total mass $1/2$.

At a price $q$ per positive call keep the question that maximizes
\[
       V(q)=\max_{U\ {\rm upward}} \sum_{z\in U} w_z(p_z-q).
\]
At $q=1/2$ this is a quarter of the maximum difference of the two conditional positive rates. It prices a protection comparison. Other prices change the relative cost of missing an informative reaction and sounding on a shared failure.

**One scalar suffices on the fitted law.** There is an increasing $g_*$ for which $\{z:g_*(z)>q\}$ is optimal for every $q$. Its levels are calibrated, $\Pr(A=1\mid g_*)=g_*$. A record supporting all these optimal decisions must separate any two distinct levels. This claim concerns the present fitted law. A new distribution can require a different order or support.

To prove it, let $U,V$ optimize at $q<r$. Replacing the first set by $U\cup V$ and the second by $U\cap V$ adds $(r-q)w(V\setminus U)$, so $V\subseteq U$. Split the observed support at its weighted mean $q$. If no set has positive surplus, taking everything below the mean price and nothing above is optimal. Assign the whole block its mean. Otherwise split into a maximizing upper set and its complement. All problems above that price restrict to the upper block. Those below include the entire upper block and optimize only on the complement. Recurse, consistently choosing the least maximizer at ties. Each cut is the [integer closure calculation](FIRST_LOSS.md#pay-for-an-action-only-while-the-answer-can-change). The construction ends after at most one fewer splits than occupied observations. A price strictly between two levels and away from the finite set of ties forces opposite decisions. Unseen records receive the smallest upward extension of the learned positive set, a design choice tested at transfer.

**Why this is the information the subject can use.** With base-two logarithms put
\[
 L(g)=\sum_z w_z\left[p_z\log_2(2g_z)+(1-p_z)\log_2(2(1-g_z))\right].
\]
For every increasing $g$,
\[
 \boxed{\quad L(g_*)=I(A;g_*(Z))=
 \frac1{\ln 2}\int_0^1
       \frac{V(q)-(1/2-q)_+}{q(1-q)}\,dq,\qquad
 L(g_*)-L(g)\ge\mathbb E\,D_{\rm KL,2}({\rm Ber}(g_*)\Vert{\rm Ber}(g)).\quad}
\]
For the integral, the derivative of the pointwise log score at $q$ is $(p_z-q)/(q(1-q)\ln 2)$. Integrate from the constant $1/2$ to each $g_z$ and sum. Every upper set is optimized simultaneously by $g_*$. Calibration gives the mutual information identity. On each final block the signed residual $w_z(p_z-g_{*,z})$ has zero sum and nonpositive sum on any upper subset. Multiplying it by an increasing log odds and summing cannot increase the result, by a decomposition into upper level indicators plus a constant. Replacing $p_z$ by $g_{*,z}$ in $L(g)$ therefore gives an upper bound. Equality holds for any score constant on every calibrated block. Taking differences proves the divergence bound. Endpoint values follow by limits. This is an application of isotonic calibration to ordered physical receipts. It does not identify an unmeasured law of the environment.

## The bit that should grow

With only $B$ terminal bits, choose at most $2^B$ score values. After the preceding projection, the best assignment to any fixed ordered codebook minimizes Bernoulli divergence from each calibrated level. The difference of the two losses at candidate predictions is affine in the calibrated probability. A nearer code therefore changes only at a threshold, and a contiguous grouping of levels attains the projected bound. Since that grouping is constant on each calibrated block, it also attains the bound on the original log score.

Index the distinct levels in decreasing order. A group from $i$ to $j$ with pooled reference and protected masses $a,c$ has optimal score $a/(a+c)$ and value
\[
 B(i,j)=a\log_2\frac{2a}{a+c}+c\log_2\frac{2c}{a+c}.
\]
Starting with $F(0,0)=0$ and impossible entries at minus infinity, compute
\[
          F(k,j)=\max_{i\le j}\{F(k-1,i-1)+B(i,j)\}.
\]
The maximum over feasible $k\le 2^B$ is the exact finite message value. For a single bit there is only one cut to search. The physical trial compares integer likelihood products, with the first maximum in descending order breaking ties. A larger packet can help only through distinctions across calibrated levels. Whether the increase repays its cost is a separate comparison on new receipts. A terminal-bit calculation excludes active state, rule storage, the price of selecting that rule and observation costs.

If a second feature refines a record under a common order, the old score is still feasible. The divergence bound shows that a strictly different calibrated score on positive mass gives a strict increase in the unrestricted information. Conversely, unchanged scores imply equal value. Thus the comparison for adding onset to spacing or spacing to onset is a check of the **conditional intervention contrast left inside old cells**. A change that improves an unconstrained prediction of the private bit in the *opposite* order can be unusable for this question. The criterion applies on the given law. Evaluating a proposed refinement on the observations that nominated it can overstate the gain.

## A subject that may change which clock it trusts

This consequence was studied after sealing the single-bit experiment. Suppose $J$ candidate reaction readers can be evaluated on a common stream. At the start of an opportunity put weights $w_j$ on them using only preceding evidence. Read the same response with each candidate, then issue the single probability $g=\sum_j w_j g_j$. The probability must be computed without the current assignment label. After revealing that bit set $f_j$ to the realized evidence multiplier of reader $j$. The mixture multiplier is $f=\sum_jw_j f_j$. Starting at $1/J$ and updating $w'_j=w_j f_j/f$ gives
\[
 W_n=J^{-1}\sum_j W_{j,n},\qquad
 \log_2 W_n\ge\max_j\log_2 W_{j,n}-\log_2 J .
\]
The identity follows by induction. Monotonicity survives convex combination. Every candidate must have access to the retained reaction at its declared resolution. The bound charges the statistical cost of selecting a reader. Computing the candidates and holding exact weights have separate costs.

**Finite state and a moving comparator.** Hold positive integer shares summing to $D>J$, a multiple of $J$. After a reply compute $q_j=w_j f_j/f$. Assign $1+\lfloor(D-J)q_j\rfloor$ shares first. Distribute the remainder to the largest fractional parts, breaking ties by a fixed order. The new weights satisfy both
\[
          w'_j\ge (1-J/D)q_j,\qquad w'_j\ge 1/D.
\]
Let $j_1,\ldots,j_n$ be any reader sequence with $s$ changes. Multiplying wealth by the next selected share retains at least a fraction $1-J/D$ of the previous selected contribution on a stay, or $1/D$ on a change. The latter uses $f\ge w_{j_t}f_{j_t}$. Starting from $1/J$ and telescoping gives the deterministic inequality
\[
 \boxed{\;\sum_{t=1}^n\log_2 f_{j_t,t}-\log_2 W_n
 \le\log_2 J+s\log_2 D+(n-1-s)\log_2\frac{D}{D-J}.\;}
\]
The sequence can be chosen after all observations. The inequality compares only the common realized stream. Changing which **motor** acted may have changed that stream. A selected reader that cannot be evaluated after a different earlier action is outside this bound.

For a given positive switch count $s$ and $n>1$ the derivative of the bound with respect to real $D$ has the sign of $sD-(n-1)J$. The best feasible integer multiple is therefore found at one of the adjacent legal values, or an endpoint. For $s=0$ increasing precision helps monotonically. With a public upper limit $N=748$ and a design allowance of one change the [finite implementation](../checks/ordered_shares.py) uses $D=J(N-1)=2241$. A positive composition has $J-1$ cut positions among $D-1$ slots. Only $\lceil\log_2\binom{D-1}{J-1}\rceil=22$ persistent bits are required for the three shares. This includes neither arithmetic workspace nor the candidates. Absolute wealth and comparison with a reporting threshold are additional registers. The 22-bit state is sufficient for the relative choice update.

## Accounting for the live reader and its test

For a fixed first-warning clock and remaining horizon define states by the set of suffixes producing a positive bit. At the final tick merge states that emit the same bit. Work backward one tick at a time, merging precisely states with equal pairs of successor classes on a pass and a miss. By induction a differing pair supplies a separating continuation and equal pairs imply identical future answers. The logarithm rounded up of the largest reachable class count across known cuts gives the minimum worst-case logical width under arbitrary binary completions. The [check](../checks/ordered_theory.py) applies this calculation to each fitted bit. The [simultaneous check](../checks/ordered_mix.py) applies it to the vector of all answers.

**Exact probability of certification.** For paired diagnostic counts $a,b,c,d$ at flag pairs $00,01,10,11$, take $i,j,h,z$ references in those cells. The observable reference and protection hits are $u=h+z$ and $v=b+d-j-z$. Test for a positive count at $K=u+v=b+d+h-j$. At fixed $j,h,z$ the null upper tail can only increase as $i$ increases, by sampling an extra record without replacement. The [auditor](../checks/ordered_power.py) tabulates the last passing sample size for each $K,u$ and sums over $i$ using binomial prefixes. It weights the remaining terms by $\binom bj\binom ch\binom dz$ and divides by $2^{a+b+c+d}$. Cases with $h=c$ have no actually protected flag improvement. They can still contain a physical save invisible to this bit. This calculation uses both potential lists and does not change the frozen verdict.

## What could any other one-bit reader have recovered?

This diagnostic was added after opening the paired audit. Fix the finite population and the original fair-ticket count test. For a fixed upward flag call a draw informative if it gives a positive lower count **and** a positive reference-only flag would have occurred on at least one actually protected start. This last condition is stricter than the existence of any physical save. A flag can be blind to a real improvement.

**An upper bound that can be attained.** Enumerate candidate sets $S$ of rows with flag pair $10$. Only rows where $x_i\npreceq y_i$ are eligible. For each $S$ form the upward closure $U_-$ of its reference records and the complement $U_+$ of the downward closure of its protected records. Any realizing upward set lies between them. Skip impossible inclusions. Count $a_0$ rows forced to $00$ by $U_+$ and $d_0$ forced to $11$ by $U_-$. Write $s=|S|$.

Changing any $01$ cell to $00$ can only raise the probability of an informative draw. For every ticket assignment the reference count is unchanged, the protected count cannot rise and the actual protected $10$ witnesses are identical. This relaxation need not correspond to a real flag. It leaves just the cells $10$, $11$ and $00$. Maximize the exact informative probability over $d_0\le d\le n-s-a_0$ common positives and over candidate $S$. This bounds all choices, even those depending on both complete lists before the lottery. To lower bound the optimum also evaluate the feasible rules $U_-$ and $U_+$. These bounds coincide in the reported two-coordinate and full-record cases. On a scalar chain enumerate every threshold directly. Agreement proves the optimum for the finite population. No assumption of an always helpful action or of increasing power in $d$ is required.

**Identify a specific missing measurement.** Suppose an offline audit proposes positive examples $P$, negative examples $N$ and an existing monotone summary $T$ of raw sets of failed lags. Add the individual occupancy bits at a set of lags $L$. An upward bit realizing all labels exists exactly when
\[
   \boxed{\;\forall(x,y)\in P\times N,\quad
    T(x)\preceq T(y)\ \Longrightarrow\ L\cap(x\setminus y)\ne\varnothing .\;}
\]
A remaining comparable pair would require a decreasing answer. If none remains, take the upward closure of the enhanced positive records. This is a minimal measurement problem. Drop any difference set containing a smaller one. For the remaining family $\mathcal E$, branch over the positions of any edge $e\in\mathcal E$ and solve
\[
 m(\mathcal E)=1+\min_{t\in e}m\big(\{u\in\mathcal E:t\notin u\}\big).
\]
An empty family costs zero and an empty difference makes separation impossible. The [check](../checks/ordered_limit.py) solves this recursion exactly. It minimizes the number of added **literal lag coordinates** for stated labels. It does not minimize all possible state machines, the rule description length or the cost of learning those labels from unpaired histories.

For the post-hoc target take every reference whose full failure set is not included in its paired protected set as positive. Take all protected records and all other references as negative. Such labels can be inconsistent on another dataset. Here they provide a concrete witness for the full-record ceiling. The [subsequent analysis](REVISION.md#which-labels-survive-removal-of-the-pairing) shows that the complete unpaired lists recover these labels whenever a clean separator exists. Checking that premise here used paired outcomes. Injecting the selected positions into the tested observer would invalidate its one-path claim.
