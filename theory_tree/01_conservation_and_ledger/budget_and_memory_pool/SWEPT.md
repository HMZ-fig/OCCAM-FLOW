# Can an experiment avoid opening a new contact?

[P0 and P3](../../Meta/META_THEORY.md#four-open-questions) · [Preceding reference test](POLARITY.md#what-should-the-next-comparison-price) · [Causal comparison](INTERVENTION.md#when-the-edit-changes-the-physical-path)

## What has to be preserved

The earlier extra command sequence summed to zero. Under the [short response law](PROBE.md#how-to-make-a-probe-teach-its-own-scale) that restores an endpoint. A previously untouched part of the path can still encounter a new obstacle. What can the agent guarantee before seeing an obstacle, using a set of response laws rather than a list of possible objects?

Axiom I fixes the deadline for a sign guess. Axiom II distinguishes the return of an observed pose from the return of all state. Axiom III prices every action and lost future service. The following restrictions supply physical content. In each compatible free law a prefix traces a compact set $S$ of configurations. A static, unknown forbidden set $B$ causes a first contact exactly on intersection. Once touched, the response may change arbitrarily. The class admits a small isolated hazard around any point off the baseline trace. For two proposed prefixes under the **same** free law the condition
\[
 S_{\rm test}\subseteq S_{\rm base}
\]
is necessary and sufficient to guarantee that a contact-free baseline cannot acquire a first contact under the edit. Sufficiency is inclusion. For necessity the distance of an uncovered point from the compact baseline is positive, so place a small hazard there. With several compatible laws require inclusion separately in each law. There is no need to recover the locations of all obstacles. The same argument gives the directed distance $\sup_{x\in S_{\rm test}}\inf_{z\in S_{\rm base}}d(x,z)$ as the least uniform clearance sufficient to cover an excursion, with strict clearance above this value for a closed hazard. Contact already present, speed-sensitive hazards, moving objects and delayed internal effects require extra assumptions.

## A public test inside the ordinary preparation

Measure displacement along the private sign in the [two-duration family](PROBE.md#how-to-make-a-probe-teach-its-own-scale). Native displacement is the cumulative signed input minus $\alpha$ times the most recent input, $0<\alpha<1/3$. Assume a continuous monotone traversal between native endpoints. The ordinary preparation sends $sX,-sY$ with $s=\pm1$, $X=922$, $Y=1126$, first duration $a$ and all other durations $b$ independently selected from one and two. Its first cue is at $Q=(a-\alpha)X$. The second is at $M=aX-(b-\alpha)Y$. The ordinary trace contains $[aX-bX,Q]$. Indeed for $a\ge b$ the lower end is nonnegative. For $(a,b)=(1,2)$, $(2-\alpha)Y>2X$ ensures $M<-X$.

Choose $D=\lceil 2X/3\rceil$ and $r=X-D$. Immediately after the cue insert
\[
 (-sD,\ 0,\ +r,\ 0,\ -r-s(X-D),\ +sX).
\]
The only public reference between the two resting reads is $+r$. The reader cannot inspect the sign register, the commands, or the return move. The initial negative command lands no higher than $Q$ since $(1-\alpha)D\ge\alpha X$. The two resting positions are $aX-bD$ and $aX-b(D-sr)$. Their distances below the cue are $bD-\alpha X$ and $b(D-sr)-\alpha X$. They are nonnegative since $D-r\ge X/3$. Their difference is $sbr$. A strictly increasing common distance sensor therefore reveals the sign by comparing both to the existing cue. The cumulative private offset just before the last command is $-bX$. The increment reaching it has private sign nonpositive. Each native position lies between adjacent cumulative inputs, so it never crosses below $aX-bX$. The last command ends exactly at $Q$. The ordinary second command follows with unchanged initial input memory. All inserted positions remain inside the stated interval.

The opposing control negates every inserted command. Its two distances above the cue are $bD+\alpha X$ and $b(D-sr)+\alpha X$, with identical signed gap $sbr$. On a common request it has identical absolute inputs at every tick and excursions outside the ordinary upper endpoint. Both protocols use twelve port calls in total. One zero remains after the ordinary release.

## Development

Use the [driver](../checks/swept.py) on previous seeds 40400–40407 at 224. Compare skip, the two signed insertions and the earlier fixed one-sided radius 271 with escalation. Keep the old four-entry lookup on every path. On a miss Skip uses one-bit Rank. Each controller advances on its own trajectory. A common private fair response index sets each reader's demand as in the [coupling proof](PROBE.md#how-to-compare-readers-on-one-entire-trajectory). Only the auditor compares the five actual images at every request. This makes coincident prefixes and subsequent disagreement observable without supplying any alternate outcome to a controller.

## A transferable decision from delayed feedback

In development 198 of 1,024 inward requests differed from Skip on at least one of five RGB comparisons. Two layouts accounted for all 198. The outward control differed on 262 requests across seven layouts. The pilot had 901 inward joint passes and 866 on Skip. There is no simulator-level exact return guarantee.

Let a miss mean no record for the first cue in the earlier four-tag table. On each miss observe $g$, the number of consecutive intervening hits since the previous miss. Use 128 on the first miss. After delivery the motor reveals $H$ whether or not an intervention was bought. Therefore the wrong-sign indicator $E$ of the passive one-bit fallback is known on every visited miss. It can be evaluated without assuming any answer on a different physical branch.

Suppose temporarily that an insertion reveals the correct sign, preserves all later service and costs its mean extra effort $2X+r$. Price one integer input at $p=48/(25224445-24565151)$ services, the previously reported [break-even price divided by 4096](../results/pb_gcfa/online/POLARITY.md#which-trade-survives-a-price-on-the-complete-action). This is a pre-existing test convention. Consider threshold policies on $g$ under the falsifiable hypothesis that a late novelty more often signals a new direction. With full physical success, their empirical improvement on an unchanged trajectory is
\[
 L(d)=\sum_{\text{misses}}\mathbf1\{g\ge d\}[E-p(2X+r)],\qquad 0\le d\le129.
\]
Each observation adds the bracketed amount to the candidate thresholds up to and including $g$. Select the smallest maximizer. This fits one integer using the responses the agent actually receives. The ideal assumptions only motivate the score.

On the 32 earlier 224 streams of Always at seeds 40400–40431 this selects $d=3$ and 254 of 1,127 opportunities. We inspected both sizes and two previous panels during design. Prior takes only the fitted cutoff. Online starts with all scores zero and continually refits on its own visits. Random buys with the constant source propensity $254/1127$ independently on each of its own misses. These expected rates need not match after transfer.

## How much of a competing path can one tape price?

Let $J$ denote a joint pass, $C$ physical control and $V_0$ the passive fallback on the actual path of a buyer $P$. Then $A^P_t=C^P_t\mathbf1\{V^P_{0,t}=H_t\}$ is an observable same-path score. With a matched private index the exact decomposition over the two actual paths is
\[
 \sum(J^P-J^0)=\sum(J^P-A^P)+\sum(A^P-J^0).
\]
The first term measures sign replacement at fixed physical replies. The second contains the effect of changed physical replies and later records. When the complete path agrees this term vanishes. For the price, subtract extra insertion effort on the actual path and the difference in ordinary effort across paths separately.

The inward approach measures the return to the cue before resuming the preparation. Let $\tau$ be the first failed revisit, with $T+1$ for none and requests numbered from one. Under the **additional** condition that every successful revisit preserves the counterfactual continuation until another edit, the missing passive joint total is in
\[
 [B,B+T+1-\tau],\qquad B=\sum_{t<\tau} A^P_t.
\]
Induct from the common start using shared physical commands and identical records before each edit. After the first failed revisit all remaining binary scores are unknown. Given only this prefix condition, the interval is sharp for unrestricted binary continuations. Extend the missing branch by all misses or all hits. Other physical restrictions can narrow it. Pixel equality is not sufficient to assume this condition. Check both the five-image replay and the service interval on held-out peers. A failure of one pixel-level check does not necessarily reverse a service score.

## Frozen comparison

Use 48 new layouts 40500–40547 at 224 and 160, 128 continuous requests each. Keep both resolutions paired within seed. Generate seven physical streams on each. Track exact RGB equality to Skip at start, first cue, second exposure, closing and delivery. Revisit and equality labels are audit-only. Use one-sided exact paired sign tests omitting ties at 0.05/4 each and require a positive aggregate on the named quantity.

1. Inward versus Outward, fewer requests with any of the five images different from Skip.
2. Inward versus Skip, more joint passes.
3. Prior versus Random, higher joint total after charging all absolute input at $p$.
4. Prior versus Online, higher total at the same price.

Report the earlier Static control and all cost and disagreement counts. The source is already observed. Separately charge its 4,096 requests if gathered exclusively for transfer. Check the revisit premise independently of the directional tests. No forecast of its success is assumed.

## The price of staying inside

For a uniform guarantee consider insertions between the same two commands, with zero net input, two internal rest reads, a common first read location in private coordinates for either sign, and public net input $+r$ between them. The last inserted command is after both reads. At the end of the insertion the private input sum is $aX$. To stay at or below $Q$ the last command in private coordinates must be at least $X$ by the positive lag. For $s=+1$ the inter-read segment adds at least $r$ to positive variation. For $s=-1$ it may lie in the negative part of the return. Doubling the positive variation gives a lower bound of $2X+2r$ and $2X$ respectively. The construction attains both. At $a=b=1$ the ordinary trace lies in $[0,Q]$. The two possible second reads are separated by $2r$, so requiring containment for every lag up to $1/3$ gives $r\le X/3$. The chosen integer 307 attains the grid limit. The scope of this optimum excludes a change to the original preparation, a different timing of the measurements or a sign-dependent first read location.

## A failure after a perfect revisit

At seed 40506 the transferred threshold bought an inward reference on request 64, counted from one. The reference returned to a pixel-identical cue. All five logged images also matched Skip. The next request started with a different image and its other four images agreed with Skip. That one start changed the test of exact return. Across the 128 requests at 224 the predicted Skip total was 49, and the measured total was 50. At 160 both totals dropped by seven. The random gate gave an error of the opposite sign. The same episode refutes the implication from an optical revisit to a preserved continuation.

There is a timing intervention with no change in absolute input. After $-sD,0,+r$ measure immediately. The difference of distances to the original cue now equals $s(b-\alpha)r$ in the short law. Its sign is still correct. Compare two sequences using this same read. Padded uses the six commands above. Short removes the zero after $+r$ and places it after the ordinary release. All nonzero commands coincide at a matched purchase. The shortened trace stays inside the same interval. The input before the closing suffix is unchanged. Earlier arithmetic still permits the two versions to differ under other response laws.

In particular let a third tap add $-\beta u_{n-1}$ to native displacement. At a given identical release of amplitude $w$, one trailing zero call with $b=1$ can leave $-\beta w$ at the next start. Two trailing zeros remove that term. The four-command readings and the choice of release can also change under the extra tap. This mechanism is sufficient to explain a possible failure, not an identification of the simulator from pixels. In the three offending first deviations on 40506 the preceding hold was one.

**Independent timing panel.** Replay 40506 separately as a known diagnostic. Use untouched 40600–40663 at both sizes for the test. Keep Skip, Padded and Short at every missing tag, the corresponding two versions using the old threshold three and the earlier Static control. Count mismatches of next start to Skip and joint passes. Keep the four registered comparisons from the preceding study separate. At 0.025 each use one-sided sign tests on paired seed totals, omitting ties, requiring aggregate improvement, for fewer start mismatches on Short than Padded and more joint passes on Short than Static. Separately audit prefix certificates against measured Skip outcomes. They are refuted by even one counterexample. A second observable rule stops at the earlier of a failed cue revisit and a changed start following a purchase. This watch permits a shorter certified prefix. It makes no universal guarantee from finite data.

## When is a cheaper sign worth a lost physical reply?

A method can improve sign recognition and still lose physical control. With a nonnegative input price $p$, let $U_i=J_i-pE_i$ be the priced joint total under program $i$. Keep $C_i$ for its physical control total. This distinction matters if a different future reader could have used a physical reply missed by the current sign decoder. A minimum number of preserved physical opportunities is an **additional service constraint**. The axioms supply neither its level nor its price.

Under ex ante randomization over the programs, the best expected $U$ subject to expected $C\ge c$ is the upper boundary of their convex hull with this lower bound. For a feasible $c$ its value is
\[
 \min_{\lambda\ge0}\left[\max_i (U_i+\lambda C_i)-\lambda c\right].
\]
Every nonnegative multiplier gives an upper bound by adding $\lambda(C-c)$. At an optimum with slack use multiplier zero. Otherwise a supporting line with slope $-\lambda$ touches one program or a segment between two programs bracketing $c$. Mixing those endpoints attains the bound. This is a statement about **expectations**. It gives no per-trajectory safety guarantee.

One program can be preferred for some opportunity price exactly if the half-lines $(C_i-C_j)\lambda\ge U_j-U_i$ over all rivals meet $[0,\infty)$. This also tests a single price on input effort by taking $U_i=J_i$ and the slope to be negative effort in normalized units. In the empirical tables each program ran on its own path before making this comparison. The two envelopes are descriptive and do not alter the registered tests.
