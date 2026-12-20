# Learning which evidence to keep from a single action

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [Earlier contrast identity](INTERVENTION.md#one-executed-branch-and-a-fixed-intervention-question) · [Common disturbance](SHARED_TRAJECTORY.md#what-one-trajectory-cannot-average-away)

## One observation, two questions

P0 and P3. Suppose a bit changes the accuracy of a common forecast but has no influence on which branch is preferable. Can the agent learn its value from one receipt even when it cannot yet reliably resolve that preference? I fixes the two feasible continuations at a fork. II requires the predictions and shared history to survive until the delayed reply. III compares the full cost of retaining them. The following calculation takes design variance as a specified measure of evaluation error. It has squared service units. No automatic exchange rate between these units and storage bits follows from the axioms.

Fix a pair of possible scores at this start, $Y_+=m+d$ and $Y_-=m-d$. The chosen arm is $B=\pm1$ with fresh fair probability independent of both responses. Only $Y_B$ is seen. Choose a common forecast $f$ and a half-difference forecast $u$ from the shared prefix before assignment. Then
\[
 \begin{pmatrix}Y_B-Bu-m\\ B(Y_B-f)-d\end{pmatrix}
 =B\begin{pmatrix}d-u\\m-f\end{pmatrix}.
\]
A single reply exchanges the two prediction errors. Counting these two estimates as independent evidence would be wrong.

The full policy difference is $\Delta=2d$. Its one-draw estimate $2B(Y_B-f)$ has conditional variance $V_f=4(m-f)^2$. Let $g$ be the forecast made available by storing another distinction. Its true contribution to measurement is $G=V_f-V_g$. The actor can score the edit by
\[
 \widehat G=4\left[(Y_B-Bu-f)^2-(Y_B-Bu-g)^2\right],
 \qquad
 \boxed{\widehat G-G=8B(g-f)(d-u)} .
\]
The common squared disturbance cancels by subtracting errors on the same receipt. This is the reciprocal use of the earlier contrast identity. With $u=0$ the conditional variance is $16(g-f)^2\Delta^2$. If the policies tie the audit of the forecast edit is exact **on that one draw**, however surprising the common reply. The policy estimate itself can remain noisy. A large unknown policy gap can reverse this advantage.

**Sharpness under a symmetric ambiguity.** Require unbiased measurement of $G$ under every independent completion of the two scores on a common finite alphabet. Conditional on the assigned action and reply, any estimator then equals $4(g-f)(2Y_B-g-f)+B c$ for some common constant $c$. To prove it, subtract the displayed unbiased estimator at $u=0$. Holding one branch fixed and varying the other forces each remaining function to be a constant. Their mean must vanish. Any additional randomization adds variance. If both swaps of $m\pm d$ are allowed, minimizing the worse conditional variance sets $c=0$. With a forecast $u$, the equivalent statement for $d$ in a symmetric interval about $u$ centers the two extreme errors. A narrow conditional interval is an additional assumption.

**Adaptive use.** For predictions fixed before each draw the cumulative error is a martingale sum with conditional variance increments $64(g-f)^2(d-u)^2$. Earlier choices may change subsequent starts. The resulting target then concerns those visited starts. A rule selected retrospectively by scanning the same errors has no such unbiasedness guarantee. Use distinct nominations and receipts for admission. The realized sum is a noisy measurement, not a confidence certificate. Only the external auditor may evaluate the exact variance increments in the paired study.

## What the one-bit split earns

For a suffix of length $n$, predict the remaining score by $n\mu$. For a binary predicate on the common history, let $A_j=\sum_{t:b_t=j}n_t^2$ and $\mu_j=\sum_{t:b_t=j} n_t m_t/A_j$ for nonempty cells. Relative to one fitted rate the optimal split reduces total conditional variance by
\[
 4\,\frac{A_0A_1}{A_0+A_1}(\mu_0-\mu_1)^2.
\]
Expand the two squares about each cell optimum. An empty cell earns zero. This is an oracle training improvement. A learned split must still repay its own estimation errors on later starts. Each numerator can be estimated from the chosen $Y_B$. The same bit can save zero decision loss if the preferred policy never changes.

## Procedure and scope

The [implementation](../checks/measurement_bit.py) takes the first disagreement between Front and Protect. Their earlier replies are shared. A layout without disagreement has zero difference and no forecast bill. Use one randomly selected path on each of the previous 384 layouts, with a fixed reproducibility stream started at 761923. The former paired study informed this question. Those layouts are development data.

Read only completed words of the prefix. The finite grammar has length plus sums, ranges, distinct counts and final values for 15 receipt channels. These include current visual changes, clock guesses and completed service. No actual holds, simulator state, other path outcomes, seed or future response form a feature. Fit one threshold on layouts 43400–43655 by minimizing leave-one-layout-out squared prediction loss for each proposed partition, with at least two split layouts per side. Refit on those starts and round rates to signed 16-bit words in units of $2^{-14}$. Retaining the choice uses a six-bit column, 32-bit cut and two rates, plus one current cell bit. This excludes the shared grammar, feature computation and search memory. The constant rate already needs one rate word.

On 43656–43783 keep the split only if cumulative visible variance savings at $u=0$ remain positive after removing its largest contribution. This deletion checks dependence on a single observation. It is a decision heuristic. The nominated bit was cumulative orientation discrepancy greater than 310. It lost 360.896 squared pass units on this check, and 1,255.804 after deleting the largest gain. It receives **no authority**. Keep its forecasts as a falsification control.

**Transfer diagnostic.** On the separately specified [two carriers](QUIET_GRID.md#frozen-comparison) report the frozen rate, rejected split, online single rate, and a scalar interpolation from the rate toward the split. For the interpolation choose $\lambda\in[0,1]$ minimizing $\sum (Y_B-f-\lambda(g-f))^2$ on earlier receipts in that carrier, initially zero. This is a separate online competitor. Freeze the forecast before the next choice. Retain the original primary endpoints. This diagnostic was specified while the physical campaign ran, before opening its aggregate outcomes. Report both the actor's single-path estimates and the exact paired audit, including a negative result.

## How long can a changed action matter?

**P0.** The [single-receipt identity](#one-observation-two-questions) needs a lottery because both physical trajectories may be arbitrary. Here I gives an extra instrument. A rival can quote the input for the *same* opportunity before either trajectory changes. II charges us for following the chosen path, and III prices every later failure as well as that immediate input difference.

### A one-sided test using the executed trajectory

Run Front. Let $J_t\in\{0,1\}$ be the observed joint reply. At each step keep the common history and replace just the test command by a rival's prescription on that history. At the fixed gap the public word costs 256. The protected word costs $1972+128s$ in absolute units for preparation sign $s\in\{-1,1\}$, which the motor knows by the receipt. Sum the resulting changes to the bill to get $D$ in priced pass units, positive if Front is cheaper. Let $A$ be the set of requests with different test commands. No later interventions of the rival are needed for this calculation.

For integer $w\ge0$ mark $U_w=\bigcup_{t\in A}[t,t+w]$ inside the layout. Count a failed joint request only once. Write $M_w=\sum_{t\in U_w}(1-J_t)$. The actor knows
\[
             L_w=D-M_w .
\]
Let $J'_t$ and $E'$ be the rival's actual replies and total input on the same outside tape. Write $E$ for our input, $p=48/659294$, and $\delta=p(E'-E)-D$. With $\Delta$ the priced advantage of Front, the exact identity is
\[
 \boxed{\Delta=L_w+
       \sum_{t\in U_w}(1-J'_t)+
       \sum_{t\notin U_w}(J_t-J'_t)+\delta .}
\]
It follows by separating marked requests from the rest. All three terms after $L_w$ require the paired auditor. A hidden advantage for the rival can reverse a positive $L_w$ only if cheaper unquoted input and gains outside the marked region together cover **at least** $L_w$, plus all its marked misses. This is a sensitivity calculation on any observed run.

**Sharp bound.** If the rival can gain at most $B$ net units from the last two terms then $\Delta\ge L_w-B$. With only binary service, unchanged replies outside the marks, and an exact input quote, $L_w$ is attained by filling every marked position with a success. In that completion class the attainable values are $L_w+j$ for each integer $0\le j\le |U_w|$. The same construction attains the reduced bound if the class permits $B$ units of cheaper input independently. A specific motor may exclude some completions. No discount on the missing path is justified merely because earlier trajectories agreed.

In particular, simultaneous exact pricing and equality of the joint bits outside $U_w$ suffice. They can fail separately. The more conservative auditor charges
\[
 B_w=(-\delta)_+ + \sum_{t\notin U_w}(J'_t-J_t)_+ .
\]
This ignores favorable cancellation and always gives a valid paired lower bound. The actor does **not** get $B_w$. A zero hidden budget is a falsifiable transfer hypothesis. A single observed trajectory cannot exclude a world which improves the rival's unobserved suffix while leaving every chosen response unchanged.

**What can be learned before assuming a duration?** Sum within each layout and then across layouts. Each miss contributes once, at the age since its most recent different prescription. Thus $L_w$ is nonincreasing. The largest $w$ with $L_w>0$ is the largest duration tolerable under zero extra debt in the completion class. It may be empty or cover the entire suffix. One counter for age and a histogram of miss ages compute the whole curve online. One age counter and one cumulative signed score suffice for a specified $w$. Runs with no disagreement contribute zero. Exogenous starts must be shared when interpreting a sum over layouts. If the intervention changes the next start, the calculation concerns the starts visited.

### A prospective challenge

The earlier 384 layouts and both versions of the next 192 informed the hypothesis. Two losses of opposite sign canceled exactly in the first total. In all three comparisons to Protect the affected joint replies appeared on the disputed request or its successor. This motivates testing $w=1$. The one-bit temporal extension costs a single previous-disagreement flag. Also report $w=0,4,127$ and the whole positive radius. Reject the **structural** hypothesis on any layout with an incorrect total input quote or any joint discrepancy outside $U_1$, even when the net conclusion survives. Require a positive sum of $L_1$ and agreement with the paired sign for the operational test. Show the actual shortfall and all structural exceptions.

Freeze the original Front, Protect and Retry on 192 further layouts 44100–44291 using the same gap, cutoff, twelve calls, exogenous streams, alternating resolutions and 128 requests. Only Front is observed for the proposed test. Independently execute both full rivals for the audit. Against Protect the changed commands occur on clear purchases. Against Retry the changed commands occur on warnings, where feedback into opportunities and later costs is plausible. Apply exactly the same calculation to this adverse control. Record the result even if the test abstains, fails or the proposed distinction between the two settings disappears. This concerns the specified intervention family on a Push-T communication carrier.

### A duration budget and a transfer test

A common bound of one later request for **every** disputed action is stronger than the same bound on average. Distinguish an unobserved total length from a bound per action. Allow each dispute to pay one unit for each subsequent marked request until its effect expires. The disputed request is free. Count all covered failures as recoverable. Assume the direct quote is exact for now.

Freeze a further comparison on layouts 44300–44491 at the same two resolutions. Run the original Retry as the image reference and both versions of Front and Protect. For each version only Front supplies input to the calculation. Compute the minimum total length needed to erase Front's positive advantage even granting perfect rival service in the affected intervals. Compare the exact array indexed by recovered failures against a fixed price of two length units per failure learned on the earlier 384 layouts and eight parallel prices $1,2,4,\ldots,128$. Each price only retains the running excess of priced failures over age, its segment maximum, and the sum of previous maxima. At the end subtract that sum from price times the number of recoveries needed. Use the largest nonnegative bound, never the rival trajectory, to pick a price. Illustrate transfer under a change in the shared motor. The empirical target for each version separately is at least 90% of the exact length with eight prices. A fixed-price miss is retained. No empirical bound on actual causal duration is assumed.

Report the earlier one-step checks and every violation again for both carriers on these layouts. The adverse comparison to Retry uses the original Front. The previous adverse study failed the exact-price and outside-agreement hypotheses at two starts. Small duration on the clear subset cannot grant permission to extrapolate to warnings.

### A sharp price for unequal delays

**What does the single stream prove without a bound on the duration?** It gives the least total influence a rival would need to wipe out the measured premium. The result separates *how much* unobserved influence would matter from *whether* that influence is present.

For each dispute allow a nonnegative integer duration $\ell_i$ in later requests. Only gains for the rival require coverage. There is no charge for the disputed request itself. Let $D$ now denote the total direct premium, $b$ an allowed aggregate unquoted input advantage expressed in priced units, and $K=\max(0,\lceil D-b\rceil)$. Tying suffices to cancel a strict preference. Each gain uses an actual miss of the observed service. Independent layouts do not lend one another physical influence, though they may share accounting.

Cut the trajectory at each disputed command and at the layout boundary. In segment $i$ let $d_{ir}$ be the age, starting at zero, of its $r$th miss, with $d_{i0}=0$ and impossible entries infinite. A miss on the disputed command gives $d_{i1}=0$. The least total length for a tie or better in the unrestricted binary completion problem is
\[
 \boxed{C(K)=\min_{\sum_i r_i=K}\sum_i d_{i r_i}.}
\]
To see why, trim any overhang at the next dispute and restart its remaining reach there, taking the maximum with any existing duration. This preserves coverage and never increases cost. Thus each segment can pay for its own prefix independently. Recovering $r$ misses there requires reaching the $r$th. Conversely fill those misses with successes, copy the remaining replies and use the available input advantage. Attainability assumes that this completion and the input allowance are feasible together. If they are not, the formula remains a necessary cost of reversal. The algorithm starts with $A(0)=0$ and all other entries infinite, replacing $A(k)$ after each segment by $\min_{0\le r\le k}(A(k-r)+d_{ir})$.

For example, two disputes followed by one miss at age two in the first segment and no miss in the second have $C(1)=2$. The same total budget spent one step at each dispute recovers nothing. A common duration and a mean duration can lead to opposite decisions.

### What has to be retained before the final price is known?

The actor can track an entire family of necessary costs by reading the same tape once. For any nonnegative price $q$ expressed in steps per recovered failure,
\[
 h_i(q)=\max_r(qr-d_{ir}),\qquad
 C(K)\ge L(q,K)=qK-\sum_i h_i(q).
\]
Sum the separate inequalities at a feasible allocation. On a request with age $a$ and cumulative misses $m$, the running value is $qm-a$. Start at zero before counting the first reply, add $q$ on misses, deduct one per later request and retain the maximum including zero. On the next dispute deposit the maximum and clear both local registers. A large $q$ tolerates long delays. One can ask about a new input price or $b$ afterward using only the accumulated premiums and maxima. A lower bound from any set of prices remains valid when selected after the run, since every inequality is deterministic on that very tape.

**Approximation theorem.** For segments of at most $T\ge2$ requests, suppose $0\le K\le$ the number of eligible misses. Let $C_f$ be the fractional relaxation that mixes prefix choices within each segment. Then
\[
 C_f=\max_{q\ge0}L(q,K),\qquad
 C_f\le C(K)\le C_f+T-1,\qquad
 \max\big(0,\max_{q\in\mathcal P}L(q,K)\big)\ge C_f/2,
\quad
 \mathcal P=\{2^j:0\le j\le\lceil\log_2(T-1)\rceil\}.
\]
Take the lower convex hull of the finite points $(r,d_{ir})$ in each segment. Merging the hull edges in order of increasing slope and taking $K$ units of horizontal length is optimal by exchanging expensive length for cheaper available length. A price equal to the last used slope supports every chosen segment, including any partially used edge. The sum of supporting-line identities gives equality with $L$. There is at most one partial edge, even with ties. Rounding this segment up costs at most $T-1$ extra and one may discard surplus recoveries. For $K=0$ take $q=0$. A segment can have one free recovery at age zero. Every positive edge slope lies between one and $T-1$ because subsequent distinct ages grow by at least one per miss. For positive optimum, the preceding dyadic price is at least half the supporting slope. Concavity of $L$ in $q$ and $L(0,K)=0$ give the last assertion. If eligible misses are insufficient, an ordinary counter detects $C(K)=\infty$.

The half factor concerns the **fractional** cost. There is no general 90% theorem for the integer problem. For one segment with misses at $m,m+1,\ldots,2m-1$ and $K=1$, the exact cost is $m$ while mixing the all-miss prefix with the empty choice costs at most $(2m-1)/m$. The ratio can vanish. Many rare clustered failures can make average-delay reasoning especially misleading.

**Packed realization.** Only increments in a segment maximum need to enter the global sum. Keep its deficit $a$ over the current running value. On an ordinary covered request with miss indicator $u$ set $x=qu-1-a$. At a dispute start set $x=qu$. Before any dispute ignore the request. Deposit $[x]_+$ and set $a=[-x]_+$. Subtracting the old maximum from the new running value gives exactly this recurrence. The initial flag is cleared at each layout boundary. This implementation never revisits a past reply.

For $N=24576$ requests with at most 128 per layout, $a\le127$ and each deposited sum is at most $2^jN$. Therefore the eight prices cost $\sum_{j=0}^7(7+15+j)=204$ bits. Include one active flag, a 15-bit eligible miss counter and 24 bits for cumulative extra input in units of four (at most $461N$). The [implementation](../checks/price_width.py) passes a **244-bit state packed in 31 bytes** between requests. The source campaign with twice the requests takes 254 bits. These counts exclude fixed code, arithmetic scratch, the physical controller, the reply itself and the audit arrays. They measure the additional retained record for this question. The array and the packed state answer the same duration question with different precision. Neither measures the duration actually realized by an unseen path.

### Which history must grow when the question changes?

A whole histogram of miss ages suffices for **every common duration**. Even perfect knowledge of this histogram can fail for unequal delays. What disappears is whether two misses share the same initiating act.

Take eight otherwise identical disputes with positive preparation sign and enough room afterward. With $b=0$ the direct bill is $8\cdot1844\cdot48/659294$, strictly between one and two. Put the only two misses at ages three and four after one dispute, or at the same ages after two different disputes. The complete common-duration curve, bill, eligible miss count and the deposited total at the old price $q=2$ agree. Use a final identical segment to clear any difference in the running deficit. The cost $C(2)$ is four in the first history and seven in the second. At a budget of five the answer differs. Price four distinguishes the cases exactly. This is a necessity for a distinction about *which responses go together*.

**Lower bound for an unknown later question.** Assume the abstract response interface admits independent binary miss tapes, fresh identical dispute opportunities and a later demand for any $C(K)$. Read the history once. Charge all retained information including external storage accessible later. A representation answering every later demand exactly must distinguish at least $2^{96}$ histories on 192 layouts of 128 requests, even given the entire common-duration curve and all opportunity times free.

Use two layouts for each $r=2,\ldots,97$, each with one dispute at request index eight. The two misses at ages $r,r+1$ either share the first dispute or split across the two. These choices preserve the histogram. If the actor could answer every $C(K)$, one could reconstruct the function
\[
 H(q)=\max_K(qK-C(K))=\sum_i h_i(q)
\]
from that same retained record by enumerating the possible questions. Moving a split pair together raises $H(q)$ by
\[
  [2q-r-1]_+-[q-r]_+-[q-r-1]_+
\]
for $q\ge0$. Indeed the single-recovery option in the shared segment never beats both zero and the two-recovery option. The difference is $r-1$ at $q=r$ and stays at $r$ for every integer $q>r$. At the largest index $r$ where two histories differ, compare $H(r+1)-H(r)$. Every smaller pair contributes the same increment under either assignment because its difference has already saturated. Larger pairs agree. The chosen pair changes the increment by exactly one. Counting forces at least 96 bits of fixed-width memory. This is a lower bound for exact later questions, without assuming that this motor realizes every abstract history. It does not apply to a single known $K$.

Even for the eight deposits alone one can independently vary six counts. Take sixteen pairs for each $r=2,4,8,16,32,64$. At the smallest scale with different counts the corresponding price separates the histories. Contributions from larger scales still vanish and contributions from smaller scales coincide. Each count has 17 values, requiring at least $\lceil\log_2(17^6)\rceil=25$ bits for the exact deposits when the age histogram is already given. These lower bounds do not establish optimality of the 31-byte implementation.
