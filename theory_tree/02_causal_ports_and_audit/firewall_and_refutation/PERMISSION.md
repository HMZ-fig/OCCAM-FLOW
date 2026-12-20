# When is a warning worth acting on?

[Deployment evidence](../results/pb_gcfa/online/PERMISSION.md#fresh-physical-deployment) · [The same decision under four continuations](../results/pb_gcfa/online/PERMISSION.md#a-successful-action-can-preserve-a-bad-continuation)

[Open questions P0 and P2](../../Meta/META_THEORY.md#four-open-questions) · [Older warning](RESPONSE_FRONTIER.md) · [Limits of keeping past answers](REVISION.md) · [Learned rule](../results/pb_gcfa/online/permission/rules.json)

## Freeze before the next action

The previous experiment classified later replies. Here a two-frame measurement changes the **next motor word**. Older comparisons exposed a striking asymmetry. Of 569 earlier first warnings, protection rescued the current physical reply in 33 and lost it in zero. All 33 had more formerly silent sites near the entering than the vacated part of a common moving letter. These development results motivated the feature and hypothesis. The [threshold fit](../checks/permission.py) receives only issued receipts and common pre-action packets.

At any warning, choose the changed letter maximizing the squared minimum of departures and arrivals divided by total occupancy across both images. Break ties by first changed occurrence in the initial image. Take the difference of the numbers of formerly silent sites within the original graph distance budget of its entering and departing sites. The learned decision protects at a difference of at least **12**. The unsigned control protects at an original warning count of at least **29**. Both are frozen. Without a warning the inherited motor decides as before. No event record, ticket or message after this action enters this decision.

**Fresh challenge.** Use 1,152 new seeds 51000–52151 in three consecutive blocks of 384. Keep original schedules, 224 on even seeds and 160 on odd seeds, cut 9, gap 128, 128 requests and 12 calls per request. Run the [directed rule](../checks/permission_live.py) at every opportunity without updates to the threshold. Seal the issued service before running alternatives. Evaluate every first warning including one at the final request. A layout without any warning has identical action streams. For a comparison policy reuse the issued path only when every action agrees. Otherwise execute a complete separate trajectory from the reproducible initial conditions. No alternative is visible to the subject.

**Primary test of prediction.** At the first warning define a rescue as physical failure under Retry and success under Front. Test for enrichment of rescues among the preselected positives using an upper hypergeometric tail at 0.05 conditional on both margins, under exchangeability of rescue labels across warnings. Also require strictly greater summed priced first-word service than both always declining and always accepting protection at these warnings. A pass requires all three. The price is joint success less $48/659294$ times absolute input. The first comparison is tested over a common pre-action history. Under different rescue rates by resolution the pooled exchangeability assumption can fail. Report both strata separately and a conditional tail stratified by resolution. Report the signed gap against the unsigned control, the reversed sign at the same threshold and the other fitted first-word controls as diagnostics.

**Deployment gate.** Require positive priced full-path differences against both Retry and Front, including all first actions, later requests, ineligible layouts and failures. Report the unsigned comparison as well. The gate uses physical inputs only. Computation and retained bits are separate. A failed gate prevents a claim of a useful full-service policy on this panel. All reported physical comparisons use paired audit data. They cannot certify a never-executed action online.

## What to measure before spending another action

**I.** A cue supplies two RGB packets $A,B$ on the same finite address graph before the next intervention. The actor has its own earlier ballots for silence, the [warning budget](RESPONSE_FRONTIER.md#from-the-port-to-a-warning) $R$ and the set $I$ of sites occupied in either packet by a previously silent majority letter. Image labels can be permuted together with their history. Assume the short step has a meaningful direction in the public address graph. No physical pose, private sign, camera hold or color name is available to the new selector.

**II.** Keep one active letter, two counts and one decision. To choose a letter $c$ define the set of arrivals $G_c=\{B=c,A\ne c\}$, departures $L_c=\{A=c,B\ne c\}$, two-sided mass $m_c=\min(\#G_c,\#L_c)$ and support size $n_c=\#\{A=c\}+\#\{B=c\}$. Give each matched arrival and departure one unit of motion evidence. On the two copies of this letter, fit one common amplitude to the resulting $2m_c$ ones and $n_c-2m_c$ zeros. The improvement over zero in squared error is $4m_c^2/n_c$, independent of which sites are paired. Choose the greatest improvement among letters with positive mass. This is a model for assigning the cue to a letter. Shape, identity and actual motion are not identified by it.

Define the unpriced contrast
\[
 D=\#(N_R(G_c)\cap I)-\#(N_R(L_c)\cap I).
\]
With no matched letter take zero and decline. Reversing the ordered packets reverses $D$ when the same letter wins. A tie broken by first occurrence need not preserve this property. The old warning must also have fired.

**Why subtract?** Condition on the observed two neighborhoods. Suppose a score adds contributions over silent sites, is invariant to their order and changes sign on exchanging the neighborhoods. The membership types 00 and 11 are fixed by exchange, so must contribute zero. Types 10 and 01 must have opposite contributions. For a common scale this forces $D$ up to multiplication. A common exposure may predict difficulty while contributing no directional evidence under this hypothesis.

**III.** The price is a lost joint reply plus $48/659294$ per unit of actuator input. The true conditional gain $g$ of protecting the next word is the expected charge avoided. For a binary permission $a$ based on observed data $H$, the best expected saving over declining is $\mathbb E[(\mathbb E[g\mid H])_+]$. Refining $H$ pays only if the incremental saving covers acquisition and deployment costs. The conditioning statement is a population benchmark.

A sufficient condition for a threshold is that the conditional mean gain given $D$ crosses zero at most once with the appropriate sign, and that zero need not trigger action. One possible extra assumption makes the algebra explicit. In a useful regime the conditional mass of $D=d$ is proportional to $h(d)e^{\lambda d}$, and in the other regime to $h(d)e^{-\lambda d}$, with common support and positive tilt. Suppose the mean gains within these regimes at any $d$ are $u>0$ and $-v<0$. Posterior log odds then have slope $2\lambda$. Protect when those log odds exceed $\log(v/u)$. The intercept includes both normalizers. This sufficient model need not hold. Neither monotonicity nor a universal cutoff follows from the axioms.

## Fitting from the issued action

At the first warning the older controllers have made the same decisions so far. A private independent fair bit $B_i$ selected Retry or Front. Fix the score $C$ in integer units, $659294$ per failed joint reply and 48 per input. Let $c_i$ be a common forecast, computed just before that action. Use
\[
 Z_i=2(1-2B_i)\,[C_i(B_i)-c_i],\quad
 \mathbb E_B Z_i=C_i(0)-C_i(1),\qquad
 \operatorname{Var}_B Z_i=(C_i(0)+C_i(1)-2c_i)^2.
\]
The identities follow by enumerating the two tickets. They hold conditional on the same external tape and pre-choice answer. Subtracting a response measured after the chosen action can invalidate them.

The [fit](../checks/permission.py) forecasts a lost joint reply on direct overlap and no loss otherwise. It adds the cost of 256 units for the public comparison and the floored historical average input excluding inserted comparison words. This centering choice and the feature were informed by older development measurements. At a fixed rule the sum of the admitted $Z_i$ estimates its first-word gain. Maximize this sum over both signs and nonzero observed thresholds with decline-all available. Break ties by fewer admissions, then larger threshold and positive direction. A selected maximum is optimistic. The new test uses fresh layouts.

| Operand | Learned sign | Threshold | Admitted on development | Fitted gain in service units |
|---|---:|---:|---:|---:|
| Entering less departing | + | 12 | 109 | 18.776 |
| Entering alone | + | 12 | 150 | 13.068 |
| All changed sites | + | 29 | 175 | 8.990 |
| Direct overlap | + | 632 | 5 | 0.064 |
| Directed without centering | + | 19 | 65 | 18.808 |

The [prefix recovery](../checks/permission_prefix.py) stopped before either alternative action at each of the 569 earlier first warnings. It checked the completed prefix and the current visible fields against the issued path. It assigned letters in first-occurrence order and stored one extra flag from earlier votes. The price fit reads no alternate trajectory. Applying the learned threshold at subsequent warnings changes the future history and the distribution of warnings. Its long-run performance remains an independent question.

## A secondary question about delayed effects

This diagnostic was specified while the issued trajectories ran. It leaves the two frozen gates intact. Use Front as the program that protects at every warning and Retry as the alternative. On the actual Front history let $w_j$ be the learned permission just before warning $j$. Put $V_j$ equal to the total priced service when the first $j$ warnings receive Front, followed by Retry forever. Preserve all actual dynamics. Then $V_0$ is Retry and $V_m$ is Front on a layout with $m$ Front warnings. The quantity
\[
 G_w=\sum_{j=1}^m w_j(V_j-V_{j-1})
\]
prices the accepted changes on the Front path with a common Retry continuation at each comparison. Compare it against the actual value of the deployed rule over Retry. Report their difference. Changes of state after declining an earlier intervention may make it large. Replaying only the accepted differences on the original path would silently drop this term.

### Pay at the boundaries

Set $w_0=w_{m+1}=0$. A finite rearrangement gives
\[
 G_w=\sum_{j=0}^m(w_j-w_{j+1})V_j
     =\sum_{[a,b]\ {\rm maximal\ run\ of\ ones}}(V_b-V_{a-1}).
\]
Thus an auditor needs at most two hybrid paths per accepted run and can share end paths already computed. The number of internal decisions in a run drops out. This is a version of the [trajectory expansion](SHARED_RECORD.md) for a predetermined rule of admission on a single reference path. It does not require a simulator in the acting subject.

Here is a second use. Suppose the actor can execute only one path, the decision to accept is predictable from the history if it has stayed on Front so far, and each trajectory score is rescaled to $[-1,1]$ by a common affine transform. The offset cancels in $G_w$. Beforehand bound the number of runs by $R$. Draw one ticket $K$ from $1,\ldots,2R$ with positive probabilities $p_i$. Walk the Front path. Count each change of $w$ before the corresponding decision. At the $K$th change switch permanently to Retry, and return the scored trajectory times the sign of the boundary divided by $p_K$. If the last word leaves a run open, close it with a virtual change at the end. An unused ticket scores zero. A switch at the first selected warning happens **before** that action. A switch closing a selected run happens at the first rejected warning. Nothing changes at any other time before the switch.

Conditional on the outside tape, every marked boundary reached by the ticket has its intended history. Its scored trajectory is exactly the corresponding $V_j$. The expectation is $G_w$. An actor that reaches the virtual end can pool all remaining tickets by using their total probability for that boundary, reducing variance. For the comparison below count the virtual end as just one ticket. Full costs, including actions on unused tickets, are charged. The procedure samples a change of control. Its effect on the subject differs from merely running the directed policy.

### Optimal reserve when the number of runs is unknown

Consider a fixed exogenous tape with $r\ge1$ runs. Require unbiasedness for arbitrary independent choices of all terminal scores in $[-1,1]$ with disclosures only at the end. Among one-ticket designs that assign probabilities before learning $r$, minimize the worst-case squared error divided by the optimal worst-case error for a known $r$. Allow tapes with identical public prefixes for the first $2r$ real changes and arbitrary termination afterwards. The sharp ratio and a law attaining it are
\[
 C_R=\sum_{j=1}^R\frac1{2j-1},
 \qquad p_{2j-1}=p_{2j}=\frac{1}{2 C_R(2j-1)}.
\]
In particular, for $R=64$ the price of unknown run count is logarithmic. A horizon-proportional fee can be avoided.

For fixed $r$ the worst-case squared error of the simple estimator is $\sum_{i=1}^{2r}1/p_i$. The second moment is bounded by this number. Equal terminal scores of one attain it since their alternating sum vanishes. No unbiased estimator with this ticket law improves the worst case. Varying a single hidden terminal score forces the conditional mean response on its ticket to be the signed score divided by $p_i$ plus a constant. Average squared error on the all-one and all-minus-one worlds. The cross terms cancel and the constants have nonnegative cost. This proof needs separable terminal scores and a class admitting real closing boundaries with later unseen outcomes. The known-count optimum is $4r^2$.

Write $q_j=p_{2j-1}+p_{2j}$. Balancing inside each pair minimizes its contribution at $4/q_j$. A competitive factor $C$ demands $\sum_{j\le r}1/q_j\le Cr^2$ at every prefix. Set $a_j=C(2j-1)$ and $b_j=1/q_j$. Prefix sums of $b_j-a_j$ are nonpositive. The decreasing weights $1/a_j^2$ give $\sum_j(b_j-a_j)/a_j^2\le0$ by summation by parts. The tangent inequality for $1/x$ now yields
\[
 1=\sum_j 1/b_j\ge\sum_j\left[1/a_j-(b_j-a_j)/a_j^2\right]\ge C_R/C.
\]
The displayed law meets every prefix with equality. This minimax statement compares loss on a family of bounded outcomes. It does not assert good absolute precision for a rare effect. Use the [full physical comparison](../results/pb_gcfa/online/PERMISSION.md) to measure the actual scale.

### What fits in one byte of randomness?

There are at most 128 warnings, hence at most 64 runs. Seven private bits force exactly one ticket on each of 128 possible endpoints if every endpoint must have positive probability. The worst ratio is then 64. With $S=256$ equiprobable tickets a [finite dynamic program](../checks/permission_ticket.py) achieves the exact minimax ratio $128/33$ relative to the known-count continuous benchmark.

For a proposed bound $C$, allocate a total of $n$ tickets to the next pair. By convexity split them as equally as possible. That pair costs
\[
 f(n)=S\left(\frac{1}{\lfloor n/2\rfloor}+\frac{1}{\lceil n/2\rceil}\right).
\]
For each prefix length $j$ and used budget $s$ keep the least attainable cumulative cost of the first $j$ pairs. Minimize the preceding cost at $s-n$ plus $f(n)$ over $n\ge2$, discarding totals above $4Cj^2$. A lower surviving cost dominates for every future continuation. The final entry at $(R,S)$ decides feasibility. Test the resulting optimum again with **strict** inequalities at every prefix to exclude all improvements. The implementation multiplies by a common denominator and uses integers. The byte counts the draw alone. Counters, the allocation program and the score ledger are separate.

For the diagnostic compare independent draws per layout under the continuous reserve, the byte law, uniform tickets on all 128 positions, and the comparator told the exact number of marked endpoints. Compute conditional variance by summing over all tickets with no rerolling. Subtract a common forecast of 96 joint-service units, or a forecast shared by each pair using realized service before the opening boundary plus three quarters of the remaining requests. The pair offset is available to both paths and cancels in expectation. These are diagnostics of estimation cost, independent of the original gates.

## Same choice under several futures

This follow-up is motivated by the paired audit, especially layout 52030. Keep the **first actual acceptance** on each of the 58 directed layouts that ever accepted. Up to that acceptance Retry has identical behavior. Compare taking the one protected action against declining, then continue with Retry on both paths. Keep the original suffix and add three independently seeded schedules at layout seed plus 50, 60 and 70 million. Renew requests strictly after the action and preserve the axis until its first redraw. Reuse a complete path only when it already followed that exact policy. The [physical generator](../checks/permission_future.py) preserves the entire pre-choice trajectory. This is a test of possible continuation dependence at the accepted opportunities, after selection. No guarantee is sought about other layouts or the unconditioned generator.

Let $d_{ik}$ be the priced gain of the one action under suffix $k$ at cut $i$. Give the four tapes equal mass for a finite diagnostic. Even a reader with a distinct key for every history must give the same answer on indistinguishable prefixes. The largest possible advantage for such a reader is $\sum_i(\sum_k d_{ik})_+/4$. With a future oracle the advantage is $\sum_{i,k}(d_{ik})_+/4$. The unavoidable gap is
\[
 \frac14\sum_i\min\left(\sum_k (d_{ik})_+,\sum_k (-d_{ik})_+\right).
\]
The first optimum chooses the larger mean on each row. The second chooses pointwise. Randomization cannot improve the first since its expected payoff is affine in the decision probability. If some cuts share an observable key, pooling their rows can only increase this gap. A sign reversal in net score may arise merely from input cost on a physical tie. Report strict reversals in physical passes separately, including the trajectory for 52030.
