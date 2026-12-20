# Paying for an unseen alternative on one path

[Question P0](../../Meta/META_THEORY.md#four-open-questions) · [The price ambiguity](../results/pb_gcfa/online/BLIND_TAIL.md#why-knowing-even-the-exact-joint-gain-can-leave-price-undecided) · [Full program comparisons](INTERVENTION.md#when-the-edit-changes-the-physical-path)

## Frozen question

In the previous experiment a gross improvement was compatible with a net loss if the alternative could serve requests cheaply. We now spend some live opportunities operating the reference. Can one subject establish a positive **realized net advantage** over leaving that reference in charge throughout, with no promise about how much cheaper the unexecuted branch might be?

I fixes the observation cut at one executed continuation. II requires a private assignment and a persistent, charged record. III charges actual failures and effort, including every occasion spent learning. The extra experimental resource is a private lottery after the common history. The environment may depend on the previous record. Conditional on it, the potential continuations through this deadline must be independent of the new assignment. The reference cannot detect assignment except through executed actions. Both costs must respect their declared floors. Every start and omission stays in the record. For a comparison against a never-edited program over a whole campaign the next starts must be exogenous to the previous assignment. Otherwise the result compares continuations only on the starts actually reached.

Use 384 fresh layouts 41000–41383 at 224 and 160, 128 requests each. The two sizes share scheduling draws. Use separate three-bit uniform assignments drawn once per layout and size from the system random source, saved for replay. Keep the [eight-request common history](BLIND_TAIL.md#independent-test-of-the-common-history). On failure both policies keep Skip. On success activate Screen with probability $a=5/8$ and otherwise keep Skip for the remaining 120 requests. Once assigned, run to the deadline with no resets, dropouts or retries. The first eight requests are paid and identical. All layouts count. The agent uses only the executed program's receipts. Keep the paired Skip and Screen paths sealed until the one-path bounds are on record. Use the previous input price $48/659294$. No minimum renewal rate, tag support bound, control invariance or matching of ordinary costs is assumed.

On eligible continuations let $x,y$ denote the total number of joint misses plus input price under Skip and Screen respectively. Subtract the same public floor of 2,326 integer inputs per request before pricing. It is the minimum across all ordinary programs, signs and command indices. Inputs for the extra reference are charged. The primary target at each size is $\sum A_i(x_i-y_i)$, for actual activation $A_i$. This equals the gain over Skip **including** passive assignments. Also report a lower bound on the hidden passive input bill on activated continuations, using the same method with the miss count omitted. Finally bound the separate counterfactual $\sum(x_i-y_i)$ for deterministic Screen on every eligible layout. The latter pays a higher uncertainty cost. Reveal the actual paired effects for both targets and the service sacrificed by the lottery.

## Frozen meters

Keep six one-sided statements at $1/120$ each, three per view size. Require a strictly positive net lower bound on both views for primary success. Report incomplete or adverse results and any crossing above the realized truth at any prefix. No retuning on this panel. The development layouts were 40800–40927. Deployment and source acquisition compute are separate from the inherited input price. Report the room left for extra costs.

For the played target and the input-only target choose $h=14$ and $8$ pass equivalents per bit respectively. Start equal mass at $\theta=j/16$ for $j=1,\ldots,16$. The visible factors for activation and reference use are respectively
\[
 v_1=\theta/a,\qquad v_0(x)=\frac{1-\theta\,2^{-x/h}}{1-a}.
\]
Mix products, then take the base-two logarithm and subtract $\log_2 120$. Multiply by $h$ to bound the total hidden reference charge on activated continuations. Subtract the observed active charge for net gain. For the deterministic comparison use the visible factors $1-y/(240a)$ and $1+x/(240(1-a))$. Multiply the natural log of their product divided by 120 by 240. Use conservative integer rounding. Compare with the registered gross result from the previous panel only as context. A new lottery changes the deployed policy.

## What one executed continuation can prove

Consider the enlarged mathematical record containing both potential continuations, kept hidden from the agent. Let $A_i$ be the activation bit. Conditional on the preceding record and the current pair $(x_i,y_i)$ it is Bernoulli with probability $a_i\in(0,1)$. The assignment probability may depend on the available past. Use zero gain and multiplier one when the programs are forced to coincide. A block can have arbitrary internal feedback. The alternative can know its own past and learn during the block.

Write $B_t$ for the product of the visible factors $v$ in the frozen meters, allowing predictable $\theta_i\in[0,1]$ and $a_i$ and fixed $h>0$. For each possible hidden $x$ the conditional mean of the following **latent** factor is exactly one,
\[
 L_i =
 \begin{cases}
 (\theta_i/a_i)2^{-x_i/h} & A_i=1,\\
 (1-\theta_i 2^{-x_i/h})/(1-a_i) & A_i=0 .
 \end{cases}
\]
The product is $B_t 2^{-\sum_{i\le t} A_i x_i/h}$. At the first crossing of $1/\delta$ stop multiplying. At every finite deadline the stopped product still has mean one. Therefore except on an event of probability at most $\delta$, simultaneously at every completed block,
\[
 \boxed{\displaystyle
 G_t=\sum_{i\le t} A_i(x_i-y_i)
 \ \ge\
 \max\{0,h\log_2(\delta B_t)\}-\sum_{i\le t}A_i y_i .}
\]
A zero product reverts to the floor zero on the missing charge. No payment on a passive trial is fictitiously credited to the active program. Its contribution to $G_t$ is zero. A passive trial can supply evidence about the aggregate paid by the missing branch on the activated trials. A different branch could have reached entirely different pixels and received a different number of services. Neither equality of the paths after assignment nor knowledge of their response law is used.

The input-only comparison takes $x=p(E^0-E_{\min})$. Add back $E_{\min}$ on each activated block after dividing the nonnegative lower bound by $p$. For the net comparison use $x=D^0+p(E^0-E_{\min})$ and the analogous active charge. The two results are different statements. Subtracting an upper bound on an additional resource bill from a lower bound is valid. Subtracting the same effort twice is not.

### Why this shape is forced

Suppose one uses a visible score $g_1(y)$ or $g_0(x)$ and demands a nonnegative one-step test of the form $2^{(g_A-A(x-y))/h}$ with conditional mean at most one **for every pair** with $x\ge0$. Fix all history. Set $\theta=\sup_y a\,2^{(g_1(y)+y)/h}$. Testing at $x=0$ gives $\theta\le1$. At every $x$ and $y$,
\[
 g_1(y)\le h\log_2(\theta/a)-y,\qquad
 g_0(x)\le h\log_2\frac{1-\theta2^{-x/h}}{1-a}.
\]
These upper envelopes are jointly attainable by the displayed factors. Endpoints may carry zero test weight. This is pointwise completeness within this class of one-step exponential tests. It does not assert optimality among all confidence procedures or all physically constrained pairs. If every assignment is active, two worlds with identical active receipts and different passive prices remain indistinguishable. An inaccurate model of the unseen continuation cannot remove that ambiguity.

### Learning the price of uncertainty

For the envelope define $q(x)=\theta2^{-x/h}$ and let $D_2$ be KL divergence in bits. Directly averaging the log factors over the assignment gives
\[
 \boxed{\displaystyle
 \mathbb E_A[g_A\mid x,y]=a(x-y)-
 h D_2\big(\operatorname{Bern}(a)\,\Vert\,\operatorname{Bern}(q(x))\big).}
\]
This equality separates the expected benefit of the action from the evidence lost by pricing the missing alternative inaccurately. A single forecast $q=a$ is exact for constant known $x$ when $\theta=a\,2^{x/h}\le1$. An unobserved spread in $x$ can force a strict loss of evidence even at the best fixed forecast.

The actor can learn $\theta$ **even when a missing price is never revealed**. Each activated trial multiplies all latent expert weights by the same unknown factor $2^{-x/h}$. It disappears on normalization. The posterior mean of the experts' $\theta$ gives the exact arithmetic mixture's next factor by linearity. Equivalently, maintain their visible log products. For $m$ experts the common lower bound before flooring loses at most $h\log_2 m$ relative to choosing the best of those products after the fact. This is the description price of the choice. The bound applies to meters using the same assignments. It cannot compare the consequences of changing the assignment probabilities retroactively.

## When is any certifiable growth possible?

Fix the available history and suppose the conditional law of the next pair is known for this calculation. Hold $h$ fixed. Put
\[
 u=\mathbb E[Y],\qquad
 r=2^{-u/h},\qquad
 s(\theta)=2^{\mathbb E\log_2(1-\theta 2^{-X/h})}.
\]
Here $X$ and $Y$ denote the passive and active charges, not sensory images. Averaging the one-step visible score and optimizing over the assignment probability gives
\[
 \sup_a\mathbb E[g_A]= h\log_2\big(\theta r+s(\theta)\big),\qquad
 a^*(\theta)=\frac{\theta r}{\theta r+s(\theta)}.
\]
For interior choices subtract $h D_2(\operatorname{Bern}(a)\Vert\operatorname{Bern}(a^*))$ to recover the score at any other $a$. Endpoints are limits. For $T=2^{-X/h}\in[0,1]$, differentiating at $0\le\theta<1$ gives
\[
 s''(\theta)=-s(\theta)\operatorname{Var}\!\left(\frac{T}{1-\theta T}\right),\qquad
 s'(0)=-\mathbb E T.
\]
Thus the objective inside the log is concave, equals one at zero, and exceeds one somewhere exactly when
\[
 \boxed{\quad \mathbb E[Y]< -h\log_2\mathbb E[2^{-X/h}].\quad}
\]
If $T$ is nonconstant the optimizing $\theta$ is unique whenever the optimum is positive. In the constant case the objective inside the log is affine. This **rate** criterion does not include the initial $h\log_2(1/\delta)$ evidence threshold. It describes positive expected evidence-backed gain in the specified test class, with freedom to choose both parameters. The experiment fixes $a$ in advance. As $h$ grows the right side tends to the ordinary mean for bounded $X$, but the initial threshold grows linearly. In particular, shifting the passive distribution toward occasional very cheap successes at fixed mean can rule out a positive rate at a given $h$.

The new quantities are accessible without observing a pair together. For any fixed interior $\theta$, assignment-weighted observations $A Y/a$ and $(1-A)\log_2(1-\theta 2^{-X/h})/(1-a)$ have the needed conditional means. Inferring a local law by pooling earlier starts requires a separate stability or prediction assumption. A decision made from a poor forecast may lose money. The lower bound itself survives a poor predictable forecast.

## Why testing every unplayed activation costs more

Deterministic Screen would run even on the reference assignments. It requires a separate statement about $G_t^*=\sum_{i\le t}(x_i-y_i)$. Let $k=240$ and use the deterministic factors $v^*$ frozen above. The maximum excess terminal cost is $120(1+2640p)<150=ka$ for the four ordinary triples and the largest reference. Hence the factors are positive. For each fixed pair,
\[
 \mathbb E_A[v^*]=1+(x-y)/k\le\exp((x-y)/k).
\]
The same stopping argument gives $G_t^*\ge k\ln(\delta\prod v^*)$. There is a reason the full comparison has a large downside allowance. In a class with arbitrary hidden active outcomes, change $m$ specified potential active continuations to catastrophes while leaving everything else fixed. If all $m$ receive passive assignments the tape is identical, an event of probability $(1-a)^m$ at constant independent assignment. Their hidden losses can reverse $G_t^*$ on that event without changing a single term of $G_t$. This example concerns the unrestricted outcome class. It does not prove sharpness of the tangent bound for the simulator.

## A sharper comparison for the unplayed activations

The deterministic comparator lost substantial precision on the first run. A possible catastrophic active outcome forces the test to leave room on every passive assignment. We can localize the effect of that restriction. Keep $x\ge0$ and $0\le y\le144$, write $u=2^{x/h}$, $v=2^{-y/h}$ and choose a guaranteed lower floor $\rho$ for $v$. Any visible factors $v_0(x),v_1(y)$ such that
\[
 (1-a)v_0(x)+a v_1(y)\le uv
\]
give a valid deterministic gain bound $h\log_2(\delta\prod v_A)$, by multiplying each factor by $2^{-(x-y)/h}$ before applying the stopping argument. This is a problem of finding two functions of one observed argument whose **sum** fits under a product of two arguments that cannot be observed together.

Fix $0<c<\rho<\beta\le1$ and set $t=(\beta-c)/(\beta-\rho)>1$. Anchor the passive share at $c$ when $u=1$. Follow a line of slope $\beta$, capped by the loss allowed at the worst active outcome. Its greatest compatible partner has a closed form,
\[
 \begin{aligned}
 (1-a)v_0 &= \phi(u)=\min\{c+\beta(u-1),\ \rho u\},\\
 a v_1 &= \psi(v)=\min\{v-c,\ t(v-\rho)\}.
 \end{aligned}
\]
Indeed $\inf_{u\ge1}(uv-\phi(u))$ occurs at 1 or $t$. Conversely $\inf_{\rho\le v\le1}(uv-\psi(v))$ occurs at $\rho$ or $\beta$. This proves both inequalities with equality at the appropriate witnesses. Neither share can be raised alone anywhere on this relaxed rectangle. It does not prove an optimal anchor, slope or assignment probability. More generally the largest compatible share for any proposed share is this infimum against it. Replacing the two in succession gives a pair for which a third replacement changes nothing, by order reversal and the original feasibility inequalities.

### A fixed population design check

The following comparison uses the 128 earlier layouts and the 384 current layouts at each resolution as a **known finite population**. It is a separate design calculation, with no fresh confirmation claim. It cannot change the original bound, deployment lottery or verdict. Restrict to eligible starts since all other gains are identically zero. Enumerate the distribution over *every possible allocation* by integer polynomial multiplication. The two visible factors only use the chosen charge. Use both potential charges solely to compute design power for this known population.

For both methods choose $a=13/16$, terminal $1/\delta=120$, and the same common history. For the two shares choose $h=64$, $\rho=21/100$, $c=5/64$ and $\beta=15/16$. The floor follows from $(21/100)^4<1/512$. The parameters were guided by the earlier cost distribution. Compare to the previous tangent at scale 240 with the same new allocation. Round each visible score down to an eighth of a pass and the initial evidence fee up to the same units. Each resulting lower bound is itself deployable with a signed integer running total. For a pair of scores $j_0,j_1$ in these units, the generating polynomial is $3z^{j_0}+13z^{j_1}$. Divide the product's coefficients by $16^n$ for $n$ eligible layouts. Sum coefficients strictly above the fee. The full deterministic difference is fixed throughout this enumeration, so the probability of exceeding the true net gain is available as well. This is a terminal calculation. Earlier crossings are a different event.

**Scale and centering check.** After observing the first design calculation we added a stronger comparison. For $k=166$, $x_*=10$, $y_*=7$, let the two tangent factors be
\[
 1+\frac{1}{k}\left[x_*-y_*+\frac{x-x_*}{1-a}\right],\qquad
 1+\frac{1}{k}\left[x_*-y_*-\frac{y-y_*}{a}\right].
\]
Both are positive on the rectangle. They have the same mean $1+(x-y)/k$ as the corresponding uncentered construction at this scale. They use the new allocation and the same integer grid.

There is also a check independent of tuning. Every nonnegative factor pair with conditional mean $1+(x-y)/k$ throughout the rectangle must have $k\ge144$ by testing $(0,144)$. Since $\ln z\le z-1$, the expected terminal lower bound using a common $k$ and this tangent identity is at most $G^*-144\ln 120$, even with predictable changes of center. This compares **mean lower bounds**. It says nothing about a uniform ordering of success probabilities, richer support constraints or all nonlinear alternatives.

## Implementation costs

The [one-path implementation](../checks/paid.py) stores 16 signed log totals per mixture plus the observed active charge. Its integer convention is $2^{12}$ ticks per bit. For the tested 384 layouts the smallest strictly positive passive excess is at least $48/659294$ whenever the excess is nonzero. Very small excesses can round the highest expert's weight down to zero. Such a term stays dead while keeping its prior share in the denominator. Every finite passive factor retained is at least $1/(2^{48}\cdot16)$ and each upper factor is below 8. Hence a signed 32-bit counter per term with a reserved absorbing code suffices here. Two mixtures use 128 bytes for those counters. The two reusable exponent tables together have 8,192 entries of at most 49 bits, or 64 KiB with 64-bit entries. Python uses larger objects. Ticket storage, ordinary reader state, transient products and comparison arithmetic are additional.

To keep all rounding conservative, obtain lower and upper fixed-point bounds on $2^{1/4096}$ by twelve downward or upward integer square roots. Build powers by multiplying in the same direction. Inverting the upper table rounds a log downward. For a passive observation round the exponential upward because it is subtracted. For the sum of expert weights use the lower table relative to the maximum. Finally the tangent uses a rational enclosure of $\ln 2$ from the positive series for $2\operatorname{atanh}(1/3)$. This controls numerical error in the declared direction. The [exact distribution calculation](../checks/paid_design.py) uses large integers offline and is separate from the online observer.

[Experiment, failures and replay](../results/pb_gcfa/online/PAID.md)

## Independent confirmation of the deterministic comparison

Freeze the shares and both tangent meters from the design calculation unchanged. In increasing order run 768 previously unused layouts 41400–42167, 128 requests each. Alternate between 224 at even layout IDs and 160 at odd IDs. No repeated layout at the other size. This campaign estimates deterministic **Screen versus Skip** across the entire alternating sequence. Screen means the same eight-word common history and refusal to diverge if physical control fails there. This is a stronger estimand than the gain of the actual lottery and a different population from the preceding study. Report the original negative deterministic verdict unchanged.

Use a fresh independent four-bit ticket per layout. On eligibility run Screen on 0–12 and Skip on 13–15. Otherwise keep Skip. For each eligible layout feed only the chosen excess charge to the corresponding visible score. Subtract the same fee once per statement, including inactive prefixes. The primary claim requires a positive final deterministic net lower bound from the two shares on the entire alternating campaign. Also report each size separately, both tangent controls on the same assignments, all actual receipts, the hidden deterministic comparison and its physical losses. The nine statements (three meters on the campaign and each stratum) each use $1/120$, for at most 7.5% family error or $1/120$ for the single registered primary. A more conservative simultaneous 5% check uses the identical scores with fee at 180 for all nine. Require the primary to pass both fees. Do not replace an unsuccessful result by a different aggregation. Commit the one-camera meter before opening paired histories. Compare both the ordinary and the complementary assignment to independently executed trajectories.

## A future price for losing control

A later decoder might value physical control even when the current sign reader fails. Suppose the [additional service price](SWEPT.md#when-is-a-cheaper-sign-worth-a-lost-physical-reply) is any $\gamma\ge0$. Let $F$ count all physical misses on the actual activated continuations and $F_0$ those on their unexecuted references. On the **same** event as any lower bound $L$ on played net gain, for all prices simultaneously and any additional known cost cap $R$,
\[
 G_{\rm played}(\gamma)-R\ge L+\gamma(F_0-F)-R\ge L-\gamma F-R.
\]
Only $F$ is needed. The common history and unactivated episodes pay identically. If control passes were the only unknown binary labels and a common lower bound the only information on net gain, the last inequality would be attained at $F_0=0$ and gain $L$. Further constraints linking cost, sign and control can improve the bound. This simple sensitivity calculation does not certify the deterministic policy because its unexecuted activations can also fail. It provides no permission to cross a hard physical safety constraint.

## Which part of the uncertainty can the actor change?

Take the deterministic comparison with two positive shares $\phi(u),\psi(v)$. Write $r=\phi+\psi$, $q=\psi/r$ and let $S$ be the visible score before rounding and before paying the campaign fee. The score is $h\log_2(\psi/a)$ on activation and $h\log_2(\phi/(1-a))$ otherwise. Expanding the conditional mean gives an exact loss decomposition,
\[
 \boxed{\displaystyle
 (x-y)-\mathbb E_A S =
 h\log_2\frac{uv}{r}
 +h D_2\big(\operatorname{Bern}(a)\Vert\operatorname{Bern}(q)\big).}
\]
Both terms are nonnegative. The first is determined by the available comparison and the two share functions. The second can be reduced by forecasting which branch to observe. Hidden agreement on service scores does not in itself force either term to vanish. The realized signed deviation $S-\mathbb E_A S$ is separate, with conditional variance $a(1-a)(S_1-S_0)^2$. When the two potential records of each layout are fixed and assignment is independent across layouts, the variances add. The audit may use both branches to explain a result. The actor has no oracle for $q$.

For an unknown next pair with a specified conditional distribution and integrable log shares, write
\[
 b_0=2^{\mathbb E\log_2\phi},\qquad b_1=2^{\mathbb E\log_2\psi}.
\]
Then $\mathbb E S/h=\log_2(b_0+b_1)-D_2(\operatorname{Bern}(a)\Vert\operatorname{Bern}(b_1/(b_0+b_1)))$. Thus **observe the active branch with probability $b_1/(b_0+b_1)$** to maximize expected evidence per trial at fixed shares. Under a mandatory exploration interval project the optimum onto that interval by strict concavity. The same elementary log identity now specifies a learning target. The observable quantities $(1-A)\log_2\phi/(1-a)$ and $A\log_2\psi/a$ estimate the respective expected log shares without access to the other outcome. Maintaining useful estimates across visits needs recurrence or a transfer assumption. This rule optimizes evidence about a fixed policy contrast. An objective that also charges forgone deployment reward can select a different assignment. The independent run kept the previously registered constant probability.
