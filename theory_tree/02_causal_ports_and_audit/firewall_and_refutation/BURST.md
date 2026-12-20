# Which part of a failure history should outlive the question?

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [Stopping and memory](FIRST_LOSS.md#distinguish-the-cost-of-a-question-from-its-value) · [One assigned path](AVERTED.md#from-one-randomized-path-to-actual-saves)

**Motivation.** Two saved pairs [missed by both learned detectors](../results/pb_gcfa/online/FIRST_LOSS.md#what-the-second-bit-added) occurred at lags 19–20 and 71–72. They share a short separation. In 1,728 previously inspected layouts, 216 reached a warning and 213 had at least two later requests. Among these 213, adjacent misses appeared on 50 Retry and 31 Front continuations. These data informed the question class. They do not provide a prospective trial.

## Scope and derivation

I gives an ordered response port. For a fixed outside tape two actions first disagree on a warning. II caps the memory crossing that cut and subsequent updates. III charges actions where the programs disagree, live state and retained evidence separately. We reuse the [physical service](../results/pb_gcfa/online/FIRST_LOSS.md#three-ways-a-reply-can-be-counted), external request schedule and its recorded physical pass bit. No outcome at the disagreement itself enters the late failure set.

**Hypothesis.** A disturbance may start at different offsets in different layouts. A future reader may ask if at least $k$ late misses occurred inside **some** window of at most $w$ requests. Before the observation neither the concentration level $k$ nor the width $w$ need be specified within the chosen range. This family tolerates shifts in onset. It can lose equal patterns at distinct phases. The three axioms supply no reason to assume that phase is universally irrelevant.

For a word of late misses $x$ of length at most $H=127$, let $b_k(x)$ be the shortest interval length containing $k$ misses, infinity if there are too few. For miss positions $t_1<\ldots<t_m$,
\[
 b_k(x)=\min_{j\ge k,\ j\le m}(1+t_j-t_{j-k+1}).
\]
A threshold question is $b_k\le w$. The vector of requested minima is the coarsest terminal record for every width. Two unequal finite or infinite minima are separated by the smaller finite threshold. No other feature is necessary to answer the declared family.

For the physical trial use $k=2$ and allow **every** width from 2 through 127. There are 127 possible answers before the width is chosen, including infinity. Seven persistent bits are necessary and sufficient for an unrestricted terminal record. The controller also carries the age of the last miss when it can still improve the answer. If a pair at distance one has occurred, nothing can improve it. Before issuing a disputed command, compare the best span already observed with the span if every remaining late request failed. If these agree, return control to Front and freeze the answer. This [endpoint rule](FIRST_LOSS.md#pay-for-an-action-only-while-the-answer-can-change) retains the exact full Retry minimum. Actual subsequent damage and input remain chargeable.

## Protocol before new assignments

1. Preserve old arms and tickets. Use all 960 layouts from [Averted](../results/pb_gcfa/online/AVERTED.md), the following 576 and 192 from [First loss](../results/pb_gcfa/online/FIRST_LOSS.md), and **1,152 new layouts 46000–47151**. Generate one new independent fair bit per layout and commit it once. Zero selects reference and one selects Front. For old records take only the selected complete Retry or Front trajectory. For new ones run only the selected physical trajectory first, with exact early return on references. The clock, detector, cut 9, gap 128, 128 requests, twelve calls and even 224 / odd 160 resolutions stay fixed. Eligibility is a first warning at index at most 125. Include all layouts in service totals. With fewer than two later requests the pair answer is known in advance.
2. Freeze the price of widening the question from the **previous** 960 single assignments at 5700ed3. Write $h_w$ for the number of those 122 eligible records with $b_2\le w$. Condition on the new number $m$ of eligible references. For a sample of $m$ scores define
\[
 T=\max_{2\le w\le127}\{122N_w-m h_w\},
 \quad N_w=\#\{i:b_2(i)\le w\}.
\]
Use the narrowest maximizing width for display. The template charges the empirical frequency of unrelated or common patterns in that older mixture. Its predictive usefulness is a hypothesis. The scan is one statistic fixed before assignment. Use the selected reference records only for the maximum. A nominal fixed-width tail at its winner would ignore selection.
3. The primary question asks whether **at least one actually protected layout** avoided a late physical miss in the finite pooled replay plus live experiment. Use the exact upper tail below at 5% and invert for a lower count. Only after that passes, test the same criterion on the fresh panel at 5% in fixed sequence. Report both results even on failure. Report the old part, fixed widths and other representations diagnostically. The pooled statement conditions on old records and prior choices. The independent panel alone tests new-world transfer. Neither cohort identifies which layout was saved from the chosen path.
4. Seal the one-path results before opening the new alternative trajectories. Then recover both full programs, check the projected score on each actual reference, record harms in either direction, physical and priced service, and compare forced counts for full, count-only and span records. Repeat the first four new layouts and the first three nontrivial early departures. Preserve any abstention. This is a physical communication task in the continuous simulator.

## Exact test with a width chosen after observation

Let $a_i=b_2(X_i)$ under full Retry and $c_i=b_2(Y_i)$ under Front. Conditional on a fixed eligible roster, tapes and the number $m$ of references, the set $R$ is a uniformly drawn $m$-subset. The experiment reveals $a_i$ there and $c_i$ elsewhere. A smaller span is stronger evidence of clustered loss. If $a_i<c_i$, then some reference miss disappeared on protection, even if another miss was introduced. The converse may fail.

For proposed count $s$, replace the $s$ largest reported protected spans by 2, with infinity ordered last. Keep the observed references unchanged. Denote this multiset by $Z_s$. Compute
\[
 p_s=\Pr_{R'}\{T(Z_s[R'])\ge T(a[R])\},
\]
where $R'$ ranges over all $m$-subsets. Return the smallest nonnegative $s$ with $p_s>0.05$, capped by the number protected. A width with no possible sample supplies no evidence.

**Reason.** If the realized number of protected starts with $a_i<c_i$ is at most $s$, the sorted full reference vector is coordinatewise at least the sorted $Z_s$. For every threshold the largest possible increase in the protected count is attained by moving the same $s$ largest entries to 2. Couple uniform samples by ranks. As $T$ cannot decrease on moving any score down, $p_s$ dominates the randomization tail calculated with the true complete reference array. The latter tail at a uniformly selected sample is superuniform by its ranks, including ties. Apply this argument at the *realized* number of improvements to obtain a simultaneous one-sided count. It does not require exchangeable worlds. Independence of tickets from both potential paths and no interference between starts are essential. The replacement is sharp over unrestricted span completions of the protected records. Each eligible record admits the value 2. The argument does not assert attainability within a specific mechanical model.

To count the tail exactly, group $Z_s$ by increasing score. For each group of size $d$, add $j$ sampled records in $\binom dj$ ways. Retain only partial samples for which the scan has stayed strictly below the observed maximum at every threshold so far. Complete the survivors with infinities. Subtract their count from $\binom nm$. This handles all widths with integer arithmetic and no simulated p-values.

## A state grows when a future reply can still change the record

Fix a nonempty finite set of possible counts $J\subseteq\{1,\ldots,H\}$, all widths and a public clock. Put $K=\max J$. Require exact answers after any remaining binary continuation. At a cut with $r$ requests left, keep the completed minima $b_k$ for $k\in J$. Let $a_i$ be the length of the shortest suffix with $i$ misses, infinity if absent. A new miss starts $a_1=1$ and moves a finite $a_i$ to $a_{i+1}=a_i+1$ using the old value. A pass simply increments the lengths. Take the smaller of each completed minimum and the corresponding new suffix length.

**Which suffixes survive?** Allocate an age entry for $i$ exactly when
\[
 \boxed{\exists\, k\in J,\quad 1\le k-i\le r,\qquad
                    a_i+(k-i)<b_k .}
\]
The comparison involves an observed record, the remaining budget and the earliest possible cost of completing a new pattern. It uses no estimate of the distribution of future events. It produces both a birth and a retirement decision. An existing age may cease to be useful because the completed record improved or because its remaining opportunity ran out.

**Sufficiency.** For a new word $y$ let $t_j(y)$ be the position of its $j$th miss, counting from one. Any best interval lies on one side of the cut or crosses it. Thus
\[
 b_k(xy)=\min\left\{b_k(x), b_k(y),
     \min_{1\le i<k}\{a_i(x)+t_{k-i}(y)\}\right\}.
\]
Since $t_j\ge j$, discarded terms cannot improve the result. They cannot regain relevance. After a pass their ages rise and the budget shrinks. After a miss the old omitted $a_i$ would have produced $a_{i+1}'=a_i+1$. A strict improvement by this new age would have passed the old test for the same $k$. A possible improvement on the very next miss was covered by $k-i=1$. This proves closure of the update using only retained entries.

**Necessity.** The tuple of completed minima and retained indexed ages, with missing entries interpreted as infinity, is precisely the partition by future answers. If the completed minima differ, append passes. Otherwise take an index with different entries and the smaller finite age. Let $j=k-i$ witness its retention. Append $j$ consecutive misses followed by passes. The new minimum for $k$ is
\[
               \min\{b_k(x),a_i(x)+j\}.
\]
A window using fewer new misses has to reach correspondingly farther back and cannot be shorter. The two answers differ. This proves necessity of each distinction up to arbitrary recoding. Correlated entries need not be stored in independent fields. The argument uses no physical reset. These separating suffixes belong to the declared completion class, with no claim that the controller can force them physically.

**Example.** For pair questions the old histories 100 and 001 have the same completed answer. A final miss yields widths four and two. A saved answer alone fails to update. After 011 the width is already two and every suffix age can be discharged. For a later question about a triple, 011 and 110 would yield different answers after another miss. The right to discharge an age depends on the question family.

## Exact cost of leaving the scale open

For $J=\{2\}$ let $n$ be the prefix length with at least one step left. A last age $a$ is live precisely if $a+1<b_2$. At infinity there are $n+1$ states, covering zero or one previous miss. For finite $b=2,\ldots,n$ the age can range from 1 to $n-b+1$. Each is attained by two misses at the required separation. All ages at least $b-1$ collapse to the same inactive symbol. Hence
\[
 N(n)=n+1+\sum_{b=2}^{n}\min\{b-1,n-b+1\}
     =n+1+\lfloor n^2/4\rfloor .
\]
At $n=126$ this is exactly 4,096 classes. The lower bound is 12 bits for the live record at that clock. Every shorter prefix can be left-padded by passes without changing its state. Consecutively number the rows of this triangle to attain the bound at every earlier clock. At the deadline there are 127 terminal symbols, so seven bits suffice. A fixed clock, the program, scratch and the intervention interface are separate. The trial used a simpler triangular numbering allowing unreachable age combinations, with 8,128 addresses in 13 bits. The [compact implementation](../checks/burst_memory.py) is a separate exact recoding with identical observable behavior. Python integers and interpreter objects are not literal hardware bit counts.

**When an age can be dropped, where does it go?** For the minimum register and the final receipt held fixed, the largest fibers of the transition are 127 after a pass and 126 after a miss. With a pass, all 127 histories with no pair land in the infinity class. With a miss, each old finite minimum of at least three and age one, the old saturated minimum, and the one recent isolated miss all land at two. Each other output has fewer predecessors. Thus for this isolated transition with no other surviving side information a [reversible realization](../../Meta/FINDINGS.md#reversible-realization-of-a-logical-state) must preserve or discharge up to seven bits of predecessor identity. This worst-case label width does not imply that every update dissipates seven information bits. Memory freed for use has a different price from memory occupied by a predecessor label.

## How expensive is a wider family of future questions?

Let $B(H,K)$ denote the maximum over cuts of the fixed-width bits needed to answer every width for counts $1,\ldots,K$, with the same update requirement. The clock and description of the family are public. For $2\le K\le H$,
\[
 B(H,K)=\Theta\!\left(K\log_2(1+H/K)\right).
\]
For fixed $K\ge2$ the stronger statement is
\[
                 B(H,K)=(2K-2)\log_2 H+O_K(1).
\]
For terminal-only storage the fixed-$K$ leading coefficient is $K-1$.

**Upper bounds.** The finite minima strictly increase with count. Store the sorted set of at most $K-1$ finite values beyond count one, the presence bit, a mask of live age indices and the sorted set of at most $K-1$ live ages. Both sets are subsets of $\{1,\ldots,H\}$. Enumerating each set costs at most $\lceil\log_2\sum_{i=0}^{K-1}\binom Hi\rceil$ bits. For $K\le H/2$ bound the sum by $(eH/K)^K$ using the binomial expansion with weight $K/H$. For larger $K$ use $2^H$. At fixed $K$ each set costs at most $(K-1)\log_2 H+O_K(1)$. The terminal state drops the ages.

**Uniform lower bound.** Take $m=\min(K-1,\lfloor H/3\rfloor)$ misses anywhere in the first $H-m$ positions and leave $m$ steps open. Every age is live, because count $m+1$ has never occurred and $j=m+1-i$ is available. The record must distinguish all $\binom{H-m}{m}$ histories. The bound follows from $\binom nm\ge(n/m)^m$ for $m\ge1$, with small horizons checked directly. Thus leaving the scale open can be cheap. Leaving every multiplicity open all the way through a continuation can require linear storage.

**Fixed-$K$ lower bound.** Use $H-1$ positions and one final free receipt. Let $D=\lfloor(H-1)/(4K)\rfloor$ and take $H$ sufficiently large at fixed $K$. In a first block beginning at position one put $K$ misses, with strictly increasing gaps chosen from the integers in $[D,D+D/(16K)]$. The first $k$ misses give $b_k$ for each $k\le K$. Put $K-1$ more misses at the end with independent gaps in $[D+D/(8K),D+D/(4K)]$ and last age from 1 to $\lfloor D/4\rfloor$. The separating gap exceeds all within-block lengths. No later block can improve a completed minimum. Each suffix age for $i\le K-1$ satisfies $a_i+1<b_{i+1}$, so all remain live. The first block supplies $\Omega_K(H^{K-1})$ distinct vectors of minima. The second supplies that many independent age vectors. The lower bound follows by multiplication and the exact distinction argument. Using just the first block proves the corresponding terminal claim.

The result separates a cheap state for one future family from an expensive guarantee over many possible families. It gives a finite price for admitting another count. Deciding whether that price buys enough future service still requires measured consequences or an assumption on future demand.

## How much evidence could a shorter record lose in a future world?

This section concerns storing a **completed list** of observations. It is separate from the live single-word memory. Let $D(X,Y)$ be the [unmatched count](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost) on two equal-length multisets of records with a common partial order. Larger records have more evidence of failure. Let $L$ be a proposed conservative replacement of $X$, with each retained record no larger than its source. Then
\[
 \boxed{\sup_Y\{D(X,Y)-D(L,Y)\}=D(X,L).}
\]
For every upward question the difference of positive counts between $X$ and $Y$ splits exactly at $L$. Maximizing each part separately proves the triangle inequality and the upper bound. The future list $Y=L$ attains it. Equivalently, the right side is the largest number of positive answers lost on any one upward question about this list. It can be measured **before the future comparison or its question arrives**. An application with a restricted set of realizable future worlds retains the upper bound. This is a price in forced counts. It does not assert that mistakes carry identical physical costs. Repeated replacements can be priced at each step with a cumulative upper bound by addition.

For the pair reader smaller spans are stronger. The price of a conservative replacement is the largest vertical deficit of the cumulative count $F(w)=\#\{b_2\le w\}$ over widths. It follows that retaining an exact count curve supports every threshold and every future list comparison in this order. The counts also reconstruct the multiset of scores exactly. They discard the association to individual layouts, so a later question about conditional differences by layout needs additional records.

**Write only when necessary.** Require a uniform deficit at most $r$ on every future threshold and a lower staircase. Start at zero, sweep widths in increasing order and write the current width and count as soon as the old stored count falls more than $r$ behind. Each such write is forced by that deadline. Writing as late as permitted lets the new height be at least as high as every earlier admissible choice. Induction over the writes proves the minimum possible number of jumps. At most $\lfloor n/(r+1)\rfloor$ writes suffice. This minimizes jumps in this class. Arbitrary codes and alternative side information need separate bounds.

If an arm has $n$ records and there are $h=126$ finite widths, an exact count list ranges over $\binom{h+n}n$ multisets including infinity. Given arm sizes, the rounded-up logarithm of the product of these two cardinalities is the minimum worst-case joint width. For the [sparse implementation](../checks/burst_transfer.py) use a header of $\lceil\log_2(1+\min(h,n))\rceil$ bits for the number $d$ of jumps, then a joint rank in $\binom hd\binom nd$ possibilities for the strictly increasing positions and heights. The reported costs are actual logical packet widths including the two headers. They omit the fixed decoding program, public arm sizes, fixed error allowance, assignment records and temporary arithmetic and sorting space.

**Check the decision without trusting the compressed score.** The written lower staircase $L$ and $U=\min(n,L+r)$ enclose every original count. At a proposed saved count $s$ the least favorable pooled count at width $w$ is $F_R(w)+\min(n_P,F_P(w)+s)$, where $R$ denotes references and $P$ protected records. Its tail probability increases in the pooled counts and decreases in the observed scan maximum. For an upper probability use both upper curves in the pool and the lower reference curve for the scan maximum. Reverse the endpoints for a lower probability. Rank coupling proves both inequalities at **all** widths and all $s$. The inversions bracket the original reported lower count. The upper endpoint of this bracket concerns the report, not the actual number of saved starts. Agreement of the two integers means that further precision cannot change the reported count. This diagnostic never changes the frozen test.

This gives two different ways to decide when a record should grow. On a live trajectory, grow when a possible suffix still separates responses. Across completed trajectories, pay for a finer record when the largest consequential comparison loss exceeds the allowance. Neither comparison determines the allowance from the three axioms alone.

## When both sides will use the new representation

A replacement code $T$ may report only occupied time bins. A positive bin need not have a least raw representative. Let $T$ be an order-preserving map between finite partially ordered record alphabets. Use $D_T(X,Y)=D(TX,TY)$ with the output order. For a raw upward question $U$ define
\[
 B_T(U)=\{x\in U:\ \exists y\notin U,\quad T(x)\preceq T(y)\}.
\]
The **exact worst loss against an as yet unknown future list** of the same length is
\[
 \boxed{\max_Y [D(X,Y)-D_T(X,Y)]=
        \max_{U\ {\rm upward}}\#\{i:X_i\in B_T(U)\}.}
\]
Count multiplicities. The right side uses only old records and the comparison relation induced by the new code. No sample of the future list is required.

**Upper bound.** For arbitrary $Y$ choose a raw maximizing $U$. In a maximum coded matching, every matched $X_i$ that lies in $U$ but outside $B_T(U)$ forces a distinct $Y_j\in U$. At most $D_T(X,Y)$ left records are unmatched. Subtract the right count in $U$ to obtain the bound.

**Attainment.** For each old record in the maximizing boundary choose one witnessing $y$ outside $U$. Copy all other records unchanged. This constructs a future list with a perfect coded matching and with raw surplus on $U$ equal to the displayed boundary size. Feasibility is over the unrestricted record alphabet. Restricted physical futures can lower the price.

The same question has to witness all counted losses at once. Charging every individually ambiguous old record can be too pessimistic. For example, in the ordered set $0<1<2<3$ let $T$ merge the first two and the last two elements separately. On the old list $(1,3)$ each element can individually lose a distinction. No upward question can separate both pairs. The price is one. This identity extends the conservative replacement argument to two-sided re-encoding. A finer order can only shrink these boundaries. An extra bit with an unrelated allocation need not refine the old order. The [phase audit](../results/pb_gcfa/online/BURST.md#what-did-the-span-forget) tests this distinction.
