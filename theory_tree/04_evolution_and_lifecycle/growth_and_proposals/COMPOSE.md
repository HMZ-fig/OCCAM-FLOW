# How much does it cost to invent a safe comparison?

[Open questions P2 and P3](../../Meta/META_THEORY.md#four-open-questions) · [Previous timing rule](RENEWAL.md#a-decision-at-the-first-cue) · [Path assumption](SWEPT.md#what-has-to-be-preserved) · [Driver](../checks/compose.py)

The previous learner decided **when** to spend a prescribed experiment. Here the magnitude, command order and sampling calls can depend on successful ordinary movements. Can the actor turn a movement into a new measuring instrument without losing the service that supplied it?

## A contrast paid for once

I limits the actor to RGB, its public instructions and delayed receipts. II gives a finite command alphabet, a deadline and a bounded memory. III prices the whole delivery and all subsequent damage. These restrictions leave the response law open. Adopt the [previous two-duration hypothesis](SWEPT.md#a-public-test-inside-the-ordinary-preparation) for a proposed experiment only. The motor has a private sign $s=\pm1$. The first command $sX$ lasts $a$ native steps. All later calls last $b$ steps, with $a,b\in\{1,2\}$. The free endpoint is cumulative input less $\alpha$ times the current command, $0<\alpha<1/3$. Interpolate monotonically. Neither duration, axis, sign nor geometry goes to the experimenter before commitment.

Insert an integer word $w$ of total zero after the cue. Let $S_i=\sum_{t\le i}w_t$. The difference of two exposed positions is
\[
 D_{ij}=b(S_j-S_i)-\alpha(w_j-w_i).
\]
The whole unknown first movement cancels. We want a positive public displacement under either sign. At $b=1$ each observed point lies between two consecutive prefix sums, translated by the same amount. Their span is at most half the total variation $E=\sum|w_t|$ of a path returning to zero. Thus a guaranteed contrast $g$ costs $E\ge2g$, extending the [resting bound](POLARITY.md#a-minimal-intervention-in-action-amplitude) to moving reads. Equality at any interior lag forces each sampled point to be an extremum of the cumulative path. Both adjacent prefix sums must coincide there. Hence **both sampled commands must be zero**. This derives the timing restriction for efficient words.

Enumerate words of at most five calls using zero, both signs of previously successful dispatch and release magnitudes, and one balancing integer. Keep $D_{ij}=bg>0$ and $E=2g$. For a given $g$ minimize peak absolute prefix, length, lexicographic word and then read indices. This ordering is an explicit design choice. A three-call word cannot qualify. Two unused calls remain after release. Center tests the stronger simplification that arbitrary subdivision is legal. Split the desired integer $g$ into $\ell=\lceil g/2\rceil$ and $r=g-\ell$, and send $(-\ell,0,g,0,-r)$. This minimizes peak absolute prefix at the given gap under free subdivision.

## What containment costs

At $b=1$ a purely public insertion of total zero cannot stay inside the ordinary trace for both signs. Its last position in the private frame is $aX-\alpha s w_{\rm last}$. To stay below the cue $(a-\alpha)X$ requires $s w_{\rm last}\ge X$ for both signs. The motor must participate. Permit commands $u+s v$ for public coefficients $u,v$ fixed without reading $s$.

**Sharp bound.** Require zero total insertion for each sign, no overshoot of the cue, and two resting reads with second position at least $g>0$ above the first in the public direction at $b=1$. For each common plan valid under both signs,
\[
 E_+\ge 2(X+g),\qquad E_-\ge 2X.
\]
For either sign the last command contributes at least $X$ of positive variation in the private frame. It cannot be one of the resting reads. For $s=+1$ the intervening movement contributes at least another $g$ before the last command. Zero total doubles the required variation. The mean bound $2X+g$ applies to a fair pair of signs at a fixed design. A selected subset of purchases need not be balanced. Charge actual effort on every trial.

For extreme public offsets $-\ell,r$ with $\ell+r=g$, take any integer
\[
 \max(\lceil X/2\rceil+\ell,\lceil X/3\rceil+r)\le D\le X-\max(\ell,r).
\]
Covered uses the lower rounded midpoint. The motor executes
\[
 (-sD-\ell,\ 0,\ g,\ 0,\ s(D-X)-r,\ sX).
\]
The resting positions in the private frame are $aX-b(D+s\ell)$ and $aX-b(D-sr)$. Their difference in the public direction remains $bg$. The first native retreat is at least $(1-\alpha)X/2\ge\alpha X$. Both resting offsets below $aX$ are in $[bX/3,bX]$. The fifth command moves inward or stays put and the last restores the cue exactly. Every native endpoint is inside the [ordinary interval](SWEPT.md#a-public-test-inside-the-ordinary-preparation) $[aX-bX,(a-\alpha)X]$. The input sums attain both lower bounds. The guarantee concerns a free path and first contact with a static excluded set. Existing contact, impacts and the camera response can violate its premises. If the interval is empty we have no certificate from this construction.

## A scale learned from service

After each physical pass remember the absolute dispatch and release magnitudes $|k|,|c|$ and the smallest nominal visible displacement $2(\hat j+1)|c|$ to date. Here $\hat j$ is the actor's own zero-based estimate of the second hold. Under exact closure the cumulative offset before dispatch is $-sb c$ and $(b-\alpha)k=-bc$ under the old inverse. The two signs of dispatch therefore give a null response and a displacement of magnitude $2b|c|$. Rounding, a quiet receipt, a wrong duration or a changed view can make the observed minimum a poor choice of scale. This is a nomination from the controller's commands. It does not identify a minimum visible pixel movement.

Compose takes the smallest menu gap above or equal to that scale. On a zero public code or a wrong final sign, discard that gap and smaller gaps for this layout. Covered filters for the containment interval and uses the largest unretired feasible gap if the target is too high. Center applies the same retirement with unit increments. An empty eligible menu means abstain. First always takes the smallest available gap without the scale estimate or retirement. All clear state on a new layout. The menu cache is a deterministic computation on the set of magnitudes. With the present four possible issued pairs, four membership bits suffice to regenerate that set and the scale. The Python implementation keeps the literal values.

Use the [two signed orders](RENEWAL.md#a-decision-at-the-first-cue) on the start-to-cue and first-to-second differences. Guess positive for positive dot product and negative for negative, using the existing fallback on a tie. The hypothesis is that the code of a positive movement lies within an acute angle of the code of any other positive movement on this local axis, with the opposite property for negative movements. Also log the two differences of changed-byte counts relative to the start and the cue. These readers can be compared on the recorded purchases while fixing the schedule, including its later retirements. Their closed-loop policies could retire different gaps.

## Frozen comparison

On the 15 previously selected damaged layouts the [pilot](../results/pb_gcfa/online/compose/pilot/) gave 31 wrong readings in 106 purchases for First and zero in 105 for Compose. Compose still lost 15 physical passes relative to Skip. This motivated Covered and the independent Center simplification. The ordinary fallback, gate and service stay fixed. Use the previous source cut 9, 12 calls, eight-request permission and sealed index for all active comparisons. Replay all 128 requests per layout on separate paths. No action ever uses the audit labels.

Run 43000–43191 once, alternating 224 and 160. Use each full layout as one unit. Compare Compose against Cheap and First, and Covered against Transfer and Cheap, on joint passes less $48/659294$ times total input. Require positive aggregate gain and one-sided paired sign tail below $0.05/4$ on non-ties for each asserted improvement under independent fair signs under the null. Report the simpler Center on the same data, every physical loss versus Skip, both camera sizes and actual probe errors. Price does not include computation or acquisition of the shared threshold. A positive score does not establish physical non-regression or general transfer. This is an intervention and communication experiment on a Push-T carrier.

## The exact price of a little extra reach

A further question after freezing the above comparison is whether relaxing containment buys information more cheaply. The free law lets us solve the entire trade for two ordered resting samples. This strengthens the zero-clearance lower bound and gives one equal-input comparison.

Allow the inserted path to reach $h\ge0$ above the ordinary cue in the private frame. Keep the same lower limit $aX-bX$. Let $0<g\le X/2$, $L=(X-3h)_+$ and permit real amplitudes, or even integer $X,L,g$. The sharp costs are
\[
 \boxed{E_+^*=2(L+g),\qquad E_-^*=2\max(L,L/2+g).}
\]
For $b=1$ take the limit $\alpha\uparrow 1/3$. The last private increment must be at least $X-3h$. For $L>0$ it is strictly positive. Positive variation must cover it and, for the positive sign, an earlier increase of at least $g$. For the negative sign the first native step must retreat by at least $L/2$ in command units, since $2/3$ of that command is visible immediately. A later retreat of at least $g$ between the resting reads is disjoint from this first command. Thus negative variation must cover $L/2+g$, and also the return charge $L$ by balance. For $L=0$ either path already costs at least $2g$ by the ordered contrast. These arguments hold for each fixed design required to work under all compatible delays and holds.

**Attainment.** Write $d_1=L/2+(1+s)g/2$, $d_2=L/2+(1-s)g/2$. In the private frame issue
\[
 (-d_1,\quad 0,\quad sg,\quad 0,\quad d_2-L,\quad L).
\]
In the public frame multiply through by $s$. The middle pulse is always $+g$. Every call is a fixed linear combination of public and private commands. The resting contrast is $bg$. The cumulative private retreats, before multiplying by the hold, lie in $[0,X]$. At the first native point the retreat is at least $(1-\alpha)L/2$, which is at least $\alpha X-h$. Intermediate points up to the return interpolate between depths at least $L/2$. At the last point the retreat is $\alpha L\ge\alpha X-h$. All bounds hold also when $L=0$. Summing absolute input gives the two displayed minima. The terminal position need not equal the cue for $h>0$. The ordinary reverse command restores the same free endpoint by zero total input.

**Why a private component matters even at identical effort.** With a purely public word, the two cumulative offsets must differ by at least $g$. One has magnitude at least $g/2$. Under the worse sign and $b=2$ the overshoot can approach at least $X/3+g$. The centered public word attains this worst-case value. At $L=0$ the mixed word above uses the same $2g$ input and reduces the maximum excess to $X/3$. No claim about actual contact frequency follows without a law of obstacles.

**Diagnostic on known damage.** Reuse the 15 selected layouts only. Fix the gap once after the eight ordinary requests at the smaller of the nominated scale and the largest even integer at most $X/2$. Keep the sign reader, cut, duration and two exposure calls fixed. Compare Public (symmetric with one final zero), Limit ($L=0$), Knee ($L=2g$) and Strict ($L=X$). These are separate trajectories. A limited reach can still meet the same obstruction. No new significance claim is attached to this diagnostic.

## Why the search can disappear

For positive available magnitudes $A$, at most five calls, one balancing integer and two ordered resting exposures, the efficient gaps in the public grammar are exactly
\[
 (A\cup(A+A))\cap[1,U_{\max}].
\]
There are at most three moving calls. The positive movement between the reads totals $g$ and the negative movement outside them totals $g$. Any change of sign inside either part would lose efficiency. One of these two parts uses a single call of magnitude $g$ and the other uses at most two. At least one part contains only old atoms, proving inclusion. Conversely $g\in A$ permits $(-g,0,g,0)$. For $g=x+y$ use $(-x,0,g,0,-y)$. A word visiting both a strictly negative and a strictly positive endpoint must use exactly these latter five positions. Its two outside magnitudes are either both old atoms or one old atom and the difference between $g\in A$ and that atom. A one-sided optimum reduces to the four-call case if $g\in A$. Otherwise a two-sided sum strictly improves the peak. This gives the complete tie-broken menu in quadratic pair visits plus sorting. The [independent replay](../checks/compose_check.py) compares this replacement with the original exhaustive search on every attainable set of successful command pairs.

## When should a refusal expire?

The post-hoc constant test at the minimum source scale reproduces every Center delivery. On this path 883 of 1,069 joint losses occur during the eight initial requests or after denial. An exact restriction follows by induction. Two controllers sharing these first actions and the permanent refusal cannot disagree anywhere on a denied layout under matched exogenous draws. The best such edit must still lose all 883. Perfectly repairing every other delivery would reach only 23,693 of 24,576.

**Follow-up on the same panel.** Preserve the original policy on all initially admitted layouts. On the others compare permanent denial with renewed permission whenever the preceding eight delivered physical replies all passed. Each physical failure suspends permission again. This needs a saturated run counter and the initial decision. The run length reuses the original safety convention. Nothing in the axioms establishes stationarity or proves eight sufficient. Compare the constant public word and the sharp $L=X$ protection on renewed requests. Hold the gap at the source minimum. Credit the orientation fallback alone with the passes it would earn on the unchanged unprobed path under the same rolling permission, using the sealed-index coupling. Report physical losses, priced gains over that stronger reader and the number of actual resumptions. This diagnostic was motivated by the observed denial losses. It is not an independent confirmation.

**Independent test.** Screen seeds 43200–43391 in order with the same eight ordinary requests. The estimand is conditional on denial. Retain every accepted prefix and execute all 128 requests on every denied layout with Skip, Passive, Retry and Protect. The initial screen costs eight extra calls to the service per layout for the auditor, outside every arm. The repeated prefix must match. Passive uses the rolling permission to switch readers and never probes. Retry and Protect use the same timing rule, respectively with the public centered word and its strict containment variant at gap 128 from the source. Both primary comparisons are priced differences over Passive, with positive total and a one-sided paired layout sign tail below 0.025 required individually. Preserve every adverse physical result. No guarantee of safety follows from either test.
