# Which old answers must change?

[Theory tower](../../Meta/META_THEORY.md#four-open-questions) · [Ordered reactions](ORDERED.md#what-could-any-other-one-bit-reader-have-recovered) · [Frozen learner](../checks/revision.py) · [Questions](../results/pb_gcfa/online/revision/rules.json)

## Protocol before fresh assignments

Use the two previous panels as development data. Their paired results informed the research question. The learner reads only assigned receipts. Fit the balanced ordered one-bit rule on the **full failed-lag sets** of 364 renewed starts. Save its answers on these starts. On the 45 later eligible layouts mark every issued protected record negative. Propose as positive each issued reference contained in none of those protected records. Retract exactly the incompatible old answers. Keep everything else, including duplicate obligations. On top of onset and span choose the fewest individual lag bits that permit a monotone rule for the resulting answers, breaking ties by the smallest integer mask with lag one at the low end. Extend by the upward closure of required positives. Call this rule `edited_sparse_low`.

Test once on 1,152 new layouts at seeds 49000–50151. Keep the [original physical programs and eligibility](ORDERED.md#frozen-test-before-new-tickets), original schedules, no intervention on the prefix, fresh independent fair assignments, 128 requests, 12 calls per request, cut nine, gap 128, 224 on even seeds and 160 on odd seeds. A first warning through index 125 is eligible. The reaction starts strictly after the warning. Only one program runs per layout before the ruling. Readers score the receipts without motor access. The primary test is a positive [95% lower count of actually protected cases](AVERTED.md#from-one-randomized-path-to-actual-saves) for the edited rule over this whole eligible panel. No optional stopping or retuning. A positive count would establish some protection, without establishing superiority to another reader.

Diagnostic controls retain all old decisions or start blank on the 45. For all three, compare the sparse reader with all lags and the smallest extension with the largest one consistent with the required negatives. Include onset, span and the earlier joint bit as controls. Seal all selected outcomes before opening alternatives. Then compare paired cells, including protected saves, common alarms and losses, and the number of timing distinctions the representation still allows. Use the three consecutive 384-layout groups only for descriptive variability. Charge all starts. Do not pool earlier votes. No neural model is trained.

## What forces a new measurement?

**I.** The subject can change the program through a private assignment. Denote the sets of later failed replies by $X_i$ under the reference and $Y_i$ under protection. Only one arrives at the port. A save means $X_i\nsubseteq Y_i$. The same exterior schedule, independence of the fresh assignment, and no carryover across layouts are experimental assumptions. The underlying world can be deterministic.

**II.** A finite reader keeps $T(x)$, the two timing coordinates, and the occupancy of a chosen set $L$ of lags. Write $x\preceq_L y$ when $T(x)\le T(y)$ componentwise and $L\cap(x\setminus y)=\varnothing$. Require the alarm to be increasing. This extra constraint lets a reference alarm and a protected silence certify a saved reply. All lags recover inclusion. Clock addresses and fitted boundaries cost storage beyond the output bit.

**III.** First minimize how many old answers on the issued records change. Among minimizers, minimize the number of new literal coordinates beyond $T$. This lexicographic price is an explicit hypothesis about transfer. It can be bad for prediction. The old answers are commitments of a fitted rule, so retracting an answer need not mean losing a real ability.

### Which labels survive removal of the pairing?

With complete marginal lists $A$ of reference records and $B$ of protected records, the most permissive increasing alarm silent on every protection is the complement of $\downarrow B$. Every $x\in A\setminus\downarrow B$ therefore forces a save under **every** pairing. A reference in $\downarrow B$ has at least one compatible partner, so can avoid a save under some pairing. These choices need not hold simultaneously for all references. [Matching](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost) can force additional saves in aggregate.

If an increasing bit fires on every actual save under reference and on no protected record, its positive reference labels must be exactly $A\setminus\downarrow B$. This follows in both directions from the preceding observation. The paired audit can check the premise. Once it holds, both the labels and the minimal lag problem survive stripping the pairing. In particular, any other reference lies below some negative already. Using only **sampled** lists turns this identity into a hypothesis. A reference may look unique solely because its sole covering protection was never issued.

### A rule for changing the fewest old answers

Let $O^+,O^-$ be the multisets of old answers on raw records, consistent with inclusion. Impose new positive requirements $P$ and negative requirements $N$ with $P\cap\downarrow N=\varnothing$. In the experiment take the observed protected set as $N$ and the observed references outside $\downarrow N$ as $P$. Then the unique minimum set of old answers to reverse is
\[
 \boxed{\quad E=(O^+\cap\downarrow N)\;\uplus\;(O^-\cap\uparrow P).\quad}
\]
Every listed answer contradicts a new requirement. After dropping them, no positive lies below a negative, either within a cohort or across cohorts. The upward closure of all remaining and new positives meets every obligation and reverses every listed answer. Positive prices on individual old answers give the same forced set. The proof works for any fixed partial order under which both input tasks are consistent.

Now let $U,V$ contain the remaining and new positives and negatives. For each $(x,y)\in U\times V$ with $T(x)\le T(y)$, hit $x\setminus y$ with a lag. The [minimum cover](ORDERED.md#what-could-any-other-one-bit-reader-have-recovered) is the exact second minimum. Even after deleting the old commitments from the training set their reversals are forced by monotonicity. A single forced singleton difference proves that lag mandatory. Distinct minimum covers can give different answers elsewhere.

For the chosen representation every legal extension lies between
\[
 f_-(z)={\bf1}\{\exists x\in U:x\preceq_L z\},\qquad
 f_+(z)={\bf1}\{\nexists y\in V:z\preceq_L y\}.
\]
Both are attainable. A contemplated pair $(x,y)$ can be separated precisely if $x\npreceq_L y$, $f_+(x)=1$ and $f_-(y)=0$. Add the two required labels and apply the same proof. To separate several pairs at once also check the cross comparisons. Thus a missed consequence can require a finer reading, a changed answer, or merely a different decision in the free interval. When $x\subseteq y$, adding clocks to the same record can never allow $f(x)>f(y)$. Keeping both conflicting answers would require an additional observable context that separates them or a change to the service contract.

A weighted version puts the two costs on one scale. For each earlier answer let $e_i$ permit its removal, with new requirements fixed at $e_i=0$. For each lag let $z_t$ buy it. On every positive-negative pair with $T(x_i)\le T(y_j)$ impose
\[
 e_i+e_j+\sum_{t\in x_i\setminus y_j}z_t\ge1 .
\]
Minimizing any nonnegative linear cost on these binary variables is exact. A reader pays for all its reversals. In the other direction surviving labels admit the upward closure, possibly realizing fewer changes than authorized. The experiment solves only the lexicographic case. The cheaper joint alternative depends on the exchange rate.

## What one random branch can estimate

**A sharp test.** Assume a finite roster of independent fair assignments with both potential tapes fixed, and an unrestricted product class of possible tapes. A functional $H$ of all the potential tapes has a design-unbiased estimator from one assignment per start if and only if, holding the other starts fixed, every within-start rectangle satisfies
\[
 H(x,y)-H(x',y)-H(x,y')+H(x',y')=0 .
\]
Necessity follows by averaging over assignments. Each term sees at most one of $x,y$. For sufficiency anchor the two arguments at $x_0,y_0$ and substitute
$H(x,y)=H(x,y_0)+H(x_0,y)-H(x_0,y_0)$ at each start in turn. Every resulting term needs at most one branch per start. Multiply it by $2^k$ when all its $k$ required branches are issued, and otherwise use zero. Linearity gives the result. The expansion can be expensive. This is an identification result for unbiased averages over assignments. A realized estimate may be imprecise.

In particular, for a fixed reader every count of lost comparisons **between different starts** can be estimated by multiplying observed reference-to-protection comparisons by four. A same-start save fails the rectangle test already on empty and singleton tapes. An exact requirement for one extra coordinate can also fail it. Take $x=\{1,2,4\}$, $x'=\varnothing$, $y=\{1,2\}$ and $y'=x$. Charge one if $X\nsubseteq Y$ but $T(X)\le T(Y)$. Only $(x,y)$ pays. Both sides have the same onset and pair span. A new assumption linking the branches can change this conclusion. No claim of impossibility is made for lower bounds.

### Pricing old commitments before seeing both arms

Freeze old positive records $a$ and the reader $L$ before a new lottery. Let $J_a(L)=\{i:a\preceq_L Y_i\}$ and let $C_a$ count the members actually assigned to protection. Only the latter is observed. For silence on every protection, the total number of old positives that conflict with that demand is
\[
 M_L=\sum_a {\bf1}\{J_a(L)\ne\varnothing\}.
\]
For the full record it is an unavoidable reversal count. $M_L-M_{\rm full}$ counts obligations that finer observations could release from this particular conflict. It excludes old negatives and other obligations.

With fair tickets a hidden set of size $d$ is missed with probability $2^{-d}$. Its observed parity is exactly fair for $d>0$. Consequently
\[
 \widehat M_L=2\sum_a{\bf1}\{C_a\ {\rm odd}\},\quad
 \mathbb E\widehat M_L=M_L,\qquad
 \operatorname{Var}(\widehat M_L)=\sum_{J\ne\varnothing}m_J^2 ,
\]
where $m_J$ is the multiplicity of the same hidden witness set. To see the variance, the centered error for a nonempty set is minus the product of independent ticket signs on that set. Two products are orthogonal unless their sets coincide. For a contrast of readers aggregate **signed** multiplicities before squaring. This also yields an unbiased estimate of the incremental value of any fixed clock. Reusing the largest noisy estimate as certified evidence would require a selection correction.

For independent protection probability $p\in(0,1)$ the unique unbiased contribution depending only on $C$ for all $d=0,\ldots,n$ is $1-[-(1-p)/p]^C$. Expand the binomial expectation. The triangular system has diagonal $p^d>0$, proving uniqueness in this class. At $p<1/2$ the second moment of the centered error is $[(1-p)/p]^d$ for $d>0$. Cheap sampling can make this meter unusable. Even at half, the estimate can exceed the number of commitments. A directly witnessed conflict justifies a revision under the declared contract. The parity estimate diagnoses aggregate scarcity and never identifies which unseen answer to reverse.

### A bounded estimate under squared error

An alternative follows from the price of underestimating a revision. Condition on $m$ protected assignments among $n$ eligible starts. For $N$ fixed old positive obligations, let $V$ count those with at least one issued protected witness and $M$ the true total with any witness at all. With $q=(n-m)/n$, put
\[
 b=\frac{\sqrt q}{1+\sqrt q},\qquad \widetilde M=V+b(N-V).
\]
Over unrestricted witness incidences the exact minimax squared risk is $N^2 b^2$. A witnessed obligation contributes one. An unwitnessed one contributes $b$. A truly absent witness set has squared error $b^2$. A nonempty set escapes the sample with probability at most $q$, giving risk at most $q(1-b)^2=b^2$. Cauchy–Schwarz gives the total bound, even with arbitrarily dependent obligations.

For sharpness compare no witnesses with one uniformly hidden site that covers every obligation. Keep all reference outcomes fixed. On missing that site the observed data have exactly the null distribution, including the identities of the sampled starts. If the mean null estimate is $c$, Jensen bounds the two risks below by $c^2$ and $q(N-c)^2$. Equalizing proves the result. In an actual experiment the deadlines or physics may preclude that common site. The upper bound survives a restriction of the class. This is a reserve under squared error. The only compulsory revisions visible to the subject remain the $V$ witnessed ones.

## Where did the transferred contrasts go?

The following diagnostic was added after the primary decision. Define the signed gap $\Delta(f)=\sum_i[f(X_i)-f(Y_i)]$. A positive gap lower bounds how many starts had a saved reply for any pairing of the two lists. Both lists are needed for this diagnostic. Let $D$ maximize the gap on raw sets, $D_L$ after projection, and $D_{L,O}$ after also imposing the retained and new obligations. For the feasible reader $f$,
\[
 D-\Delta(f)=(D-D_L)+(D_L-D_{L,O})+(D_{L,O}-\Delta(f)).
\]
These are lost comparisons from measurement, commitments and the extension to unseen records, in this order. They are nonnegative, and changing the order can change the attribution.

**Computing the middle boundary.** Let $F=\{z:f_-(z)=0,\ f_+(z)=1\}$ on the projected lists. Then
\[
 D_{L,O}=\Delta(f_-)+
 D_*(X\cap F,Y\cap F),
\]
where lists retain multiplicities and $D_*$ is the number of left copies unmatched by a maximum [compatible matching](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost). Every legal choice on $F$ is an upper set in its induced order. Conversely the upward closure of such a choice together with the forced positives gives a legal extension. It adds no forced negative, so the free part is an unconstrained matching problem. Empty lists and a negative best gap are allowed. The calculation gives an exact bound on a signed count. Detection probability and net physical utility price other effects.

## How many live bits does a rule actually need?

A full-record lower rule accepts when every lag in some minimal positive set has failed. A full-record upper rule rejects when every lag **outside** some maximal negative set succeeded. Either task reduces to checking whether at least one clause survives to completion. On each input remove contradicted clauses, erase the current literal from surviving ones, then discard any clause containing a smaller survivor. The empty family is false. A family containing the empty clause is true. For short horizons pad with successes after the last available request.

At a fixed public time the resulting antichain is a canonical residual function. Two different antichains have different minimal satisfying suffixes, hence some binary continuation distinguishes them. If $s_t$ such states are reachable after $t$ steps, the exact worst live cost for all binary words is
\[
 b_{\rm live}=\lceil\log_2\max_t s_t\rceil .
\]
This assumes a free clock, identical terminal decision and separate program storage. A direct table with a public layer index takes $\sum_{t=0}^{126}2s_t\lceil\log_2 s_{t+1}\rceil+s_{127}$ bits for destinations and outputs given layer sizes. Its size is one implementation cost. A shorter logic circuit may exist. The [compiler](../checks/revision_memory.py) checks the canonical states again by backward minimization. The number of lags a reader can consult gives no general lower bound on its live register size.

[Measurements and limits](../results/pb_gcfa/online/REVISION.md)
