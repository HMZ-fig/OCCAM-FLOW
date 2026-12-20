# When a learned direction should be checked again

[Four questions](../../Meta/META_THEORY.md#four-open-questions) · [The 15 losses](../results/pb_gcfa/online/PAID.md#opening-the-independent-trajectories) · [One orientation bit](POLARITY.md#when-a-single-bit-can-serve-several-clocks) · [Containing a test](SWEPT.md#what-has-to-be-preserved)

## A decision at the first cue

P2 and P3. The last campaign established a net improvement while losing physical control on 15 layouts. On 14 of these there was no earlier physical failure before the first pixel discrepancy from Skip. On all 15 the start and cue still matched at that discrepancy and the next image differed. A trigger that waits for a failed service cannot prevent most initial discrepancies. A test after the closing motion would violate the previous commitment deadline. Keep the existing order of observations and the signed commands unchanged.

I restricts an experiment to replies available before its decision. II permits carrying a small description of the last signed observation. III charges for the complete intervention and subsequent physical service. These constraints motivate comparing two hypotheses before spending another action. A previous relation may still apply at a different exposure scale, or it may need a new public reference. The covariance of the response under a change of exposure is a **testable extra hypothesis**.

Take the previous signed byte comparison $B$ before thresholding. For byte changes $d$, let $u_i=(d_i)_+$ and $v_i=(-d_i)_+$. For a port order $\pi$ define
\[
 B_\pi(d)=\sum_{\pi(i)<\pi(j)}(v_i u_j-u_i v_j).
\]
This is the signed imbalance of paired changes in that order. It reverses under $d\mapsto-d$, and a common positive gain multiplies it by the square of that gain. Use the native address order and the order with the first two image axes exchanged. Both preserve channel order. They are two fixed orderings of the same observation. No physical coordinates, segmentation or rule for pixel colors enter. A sensor with an unrelated address permutation need not work.

Divide the pair by its largest absolute entry and round to signed bytes in $[-127,127]$, with zero staying zero. After delivery retain this pair multiplied by the newly revealed sign. This costs 16 bits of persistent orientation memory. The next cue gives a pair $r$ while $p$ is the retained one. Let $\sigma\in\{-1,1\}$ be the unknown current motor sign.
\[
 \min_{\sigma,\ c\ge0}\frac{\|r-\sigma c p\|^2}{\|r\|^2}
 =1-\frac{\langle p,r\rangle^2}{\|p\|^2\|r\|^2},\qquad
 \widehat\sigma=+1\ \Longleftrightarrow\ \langle p,r\rangle>0.
\]
Minimize the scalar quadratic on each half-line. A tie uses the negative sign. With a zero vector give the residual its maximal value one. With only a single nonzero scalar this residual is always zero. Two channels are the minimum for detecting departure from a line by this test. If $r=\sigma c p+e$ with $\|e\|<c\|p\|$, the sign is correct by Cauchy–Schwarz. A renewal along the same line with reversed polarity is completely invisible to this residual. A change in exposure need not be a scalar gain in the first place.

## Buying a test from delayed labels

Use the integer bin $j=\lfloor128\,\mathrm{residual}\rfloor$. After every word, including a word without a purchase, the sign $H$ becomes public. For the earlier inward Short test the absolute input cost is $1844+614H$. Let $p_a=48/659294$ be the previous input price and let $E$ be the orientation error of the two-byte prediction. The proxy payoff for buying at threshold $k$ is
\[
 f_t(k)=\mathbf1\{j_t\ge k\}\,[E_t-p_a(1844+614H_t)].
\]
This payoff would be exact for always successful physical control, perfect public readings and unchanged future receipts. Under imperfect control and return it is a hypothesis to be audited. Its full vector is computable from the delivered label, including on no-purchase trials. In a context where the expected bracket is nondecreasing with bin, an optimal threshold starts at its first positive value. We also test the rule when that single crossing is only approximate.

Start with all cumulative scores $S_0(k)=0$ for $k=0,\ldots,129$ and choose the largest maximizer of $S_{t-1}$ before the current reply. Thus the blank controller initially abstains. Add the bracket to the prefix ending at $j_t$ after the reply. The last threshold never buys. At a new layout clear the orientation and physical state. The first word has no previous pair. All subsequent labels update the account, including labels on the common prefix and on layouts refusing probes. This permits separate accounting for learning and permission to act. Charge every realized input. The fixed transfer variant retains the largest maximizer only, one byte. A cold learner keeps 130 signed integer scores and a sample counter. With at most 24 layouts of 127 updates each, even $3048\cdot659294<2^{31}$, so 32 bits per score suffice. The reference implementation uses 64 bits. The opening reader, clock, current frames and transient byte products are separate.

## Frozen physical comparison

The 40 layouts 41400–41439 replay Skip to learn a threshold from their own reactions. The previously identified 15 harmed layouts are a selected stress test. Those results and the two response orders informed development. The [driver](../checks/renewal.py) will run 384 fresh layouts 42200–42583 in 16 independent learning histories of 24 layouts, alternating the two previous view sizes. Each program gets its own continuous physical path for 128 requests per layout. Preserve the common eight-request gate. If it fails, all programs remain Skip for that layout. The gate status cannot be changed by a later reply. The command index stays hidden until commitment.

Compare Skip, the old Screen, Inside (same missing-tag decision with the inward Short reference), Age (same online account and two-order sign predictor, using zero at a cache hit and the preceding hit run plus one on a miss, capped at 128), Online (residual bin and its own account), Transfer (one source threshold), and Cheap (same transferred threshold, one-sided Static reference). Age, Online and Transfer use Short. The first eight requests still use the original fallback even when a new account is being fitted. The two online learners start blank at the beginning of each history. Keep all failures. No program reads a held-out controller or the latent renewal flag.

Register four one-sided sign tests across 16 histories on paired totals, ignoring ties, each at 0.0125. Require a positive aggregate and a passing test for each named advantage. Compare Online against Skip on priced joint service, against Screen on physical passes, and against Inside and Age separately on priced joint service. Report joint and physical losses against Skip, regardless of significance. Report whether Online also beats Screen on net service and whether the inherited threshold recovers acquisition cost. Do not declare physical non-regression on a tie. Every comparison concerns the stated communication service in the physical simulator.

## Which mistakes could more learning have prevented?

A delayed sign label is available even if the actor declines to test. The response to a declined test is still missing. We can separate the two uncertainties. Write $c_t$ for the deterministic price of Short given the delivered sign. Let $C^1_t$ be physical success if the actor buys at this visited start, and $W^1_t$ the error of the resulting sign decision. On that test path the improvement in joint passes from correcting the orientation, net of the extra command cost, is
\[
 z_t=C^1_t(E_t-W^1_t)-c_t=E_t-c_t-D_t,\qquad
 D_t=(1-C^1_t)E_t+C^1_tW^1_t\ge0.
\]
It compares two readings on the same test response. A different physical trajectory can add or subtract value later. The actor learns $D_t$ whenever it buys. Let $A_t$ be its purchase decision and let $b_t(k)$ indicate that a competing threshold would buy at this same permitted opportunity. The actor can compute
\[
 \boxed{
 \sup_{\mathrm{missing}\ C^1,W^1}\max_k\sum_t (b_t(k)-A_t)z_t
 =\max_k\sum_t b_t(k)\underbrace{(E_t-c_t-A_tD_t)}_{\bar z_t}
   -\sum_t A_t\bar z_t .}
\]
The supremum is over arbitrary binary completions on unpurchased opportunities. On those words every coefficient $b_t(k)-A_t$ is nonnegative. The same completion $C^1_t=1,W^1_t=0$ maximizes the expression for every threshold. On bought words nothing is missing. This proves equality in the relaxation and an upper bound under more restrictive laws. A negative result means the changing rule beat every fixed threshold on this measure even under the most favorable missing replies. It is **not** an upper bound on control improvements that could follow a different earlier physical path. Use one upper bound per independent learning history before summing.

A second, exact identity prices how much the online algorithm lost on the optimistic proxy. With $k_t$ the maximizing cut before word $t$, let $S_t^*=\max_k S_t(k)$. Then
\[
 S_T^*-\sum_t f_t(k_t)=\sum_t[S_t^*-S_t(k_t)] .
\]
Indeed $S_t(k_t)=S_{t-1}^*+f_t(k_t)$. The right side measures the sum of improvements a one-label lookahead would have made in the cumulative account. It is observable even if the world changes adaptively. This identity includes every update label. Only the first bound is restricted to permitted purchases. Neither statement assumes the regret must be small.

### The remaining physical term

Use the original four-tag fallback on the experimental trajectory as an intermediate guess with error $E^o_t$. Let $E_t$ use the experimental fallback on permitted words and the ordinary one elsewhere. Write $C_t$ for the observed physical pass, $J^0_t$ for passive joint service, and $e_t,e^0_t$ for the ordinary input costs before adding any insertion. With $D_t$ observed when $A_t=1$, the total gain over Skip has the exact decomposition
\[
 \sum_t C_t(E^o_t-E_t)
 +\sum_{t:A_t=1}(E_t-c_t-D_t)
 +\sum_t\big[C_t(1-E^o_t)-J^0_t-p_a(e_t-e_t^0)\big].
\]
The first term is the value of the changed fallback. The second is the paid direct correction. Use the actual intervention price here even for the earlier one-sided test. Both terms require only the executed trajectory and the prior fallback. The last term requires the paired audit or [independent assignment](PAID.md). In particular a near-optimal threshold can coexist with a poor physical policy.

### What information is actually transferred?

The maximum of a cumulative score table selects a cut. One byte suffices to reuse that cut unchanged. To keep learning from an earlier account one generally needs more. Take two cuts $a,b$ with a common winner $a$, but different gaps $S(a)-S(b)$. A subsequent net advantage for $b$ strictly between those gaps forces different choices even though both exported the same winner. This works whenever a feasible continuation can realize that intermediate advantage and other cuts cannot overtake both. A compact instruction for execution need not retain the evidence needed to revise it. Test the value of the instruction against the cold learner after charging acquisition separately.

### A lower bound even with the same winner and the same last reading

Consider a controller required to continue the **exact cumulative rule** on arbitrary streams of the signed byte pairs, with enough remaining time for the distinguishing suffix. This is a statement at the code interface. No claim that every such sequence can be generated by Push-T is needed. Let the first unlabeled-for-scoring observation be $q=(127,0)$ with delivered bit zero. For each $j=0,\ldots,127$ there exists a pair $(x_j,y_j)$ with $x_j>0$, $y_j\ge0$, maximum entry 127 and
\[
 \left\lfloor128y_j^2/(x_j^2+y_j^2)\right\rfloor=j .
\]
The [finite check](../checks/renewal_check.py) enumerates the boundary of the byte square. The two-word continuation $(-x_j,y_j),q$ with both bits zero visits bin $j$ twice, gets both guesses wrong, and returns to the same orientation register. Reversing the intermediate pair gets both right while visiting exactly the same bin. In integer price units the two loops change that bin's accumulated value by $2u$ and $-2v$ respectively, where $u=570782$, $v=88512$, and $u>v$.

For each positive composition of $T$ into 128 parts, present that many positive loops per bin. Every history has exactly the same length, final orientation register, price per update and maximizing cut zero. Take two compositions differing at coordinate $j$ with counts $m<n$. Append $\lceil m u/v\rceil$ negative loops at $j$. This makes the contribution from $j$ nonpositive on the first and strictly positive on the second. If $j>0$, append more than $Tu/v$ negative loops at $j-1$ to defeat every earlier cut on both histories. Later bins already have positive counts, so no cut above $j+1$ can win, except for the immaterial tie between the two empty upper cuts when $j=127$. The largest-maximizer rule therefore distinguishes the histories. Even if all other current outputs agree, exact future revision requires at least
\[
 \boxed{\left\lceil\log_2 {T-1\choose127}\right\rceil\ \text{bits}.}
\]
At $T=1500$ this is **623 bits after 3,000 updates**, versus eight bits to execute the winner. This is a worst-case bound with further updates allowed, not a lower bound for the last instant of a fixed 24-layout campaign. A shorter future or a tolerated decision error may allow much more compression.

## An anchor change can imitate a new relation

On 42384, the sole Online layout with fewer physical passes than Skip, the first image discrepancy was on request 35, with a changed start visible before the purchase. The two rank pairs were taken relative to different images. Even when a constant action law would give the same signed difference relative to a common anchor, a changed reference can introduce an arbitrary additional difference. In byte space, replacing the origin $a$ by $a'$ adds $a-a'$ to the measured displacement. Any two decompositions with the same sum remain observationally equivalent without a restriction on the moving reference. The response law can also vary with the start. Equality of RGB frames is only a necessary condition for applying a rule restricted to the same observed anchor. It does not establish equality of hidden state. The conservative option is to withdraw permission for an extra physical action on that word. The ordinary response still supplies a label. This choice can lose useful sign information.

**Follow-up frozen separately.** Registered keeps the complete Online rule and its own continuing account, with an additional requirement of exact equality to its own preceding start frame for purchasing. It keeps the same sign fallback and still learns from every delayed label after initialization. Charge one extra retained RGB frame, $24s^2$ bits at side $s$, unless already retained for observation. Screen, the choice of orders and all thresholds in the original panel stay unchanged.

Re-execute all 24 layouts in any development history where Online purchased on a changed start. On every other history the entire action sequence is identical by induction, because the first changed action would have to be an Online purchase on such a start. Count these histories too. Then run 42600–42983 on 16 fresh histories with Skip, Online and Registered from scratch. Report all physical and paid differences on the full panel, number of opportunities refused and first affected words. For a physical improvement over Online require positive aggregate and one-sided paired history sign test at 0.05. Zero empirical harm relative to Skip, if found, is a descriptive check only. A single new adverse case refutes a hard preservation claim. Keep this diagnosis separate from the original comparisons.
