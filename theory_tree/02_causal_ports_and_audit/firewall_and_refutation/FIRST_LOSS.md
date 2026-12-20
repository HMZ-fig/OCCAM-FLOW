# How early can an experiment give control back?

[P0](../../Meta/META_THEORY.md#four-open-questions) · [First comparison](AVERTED.md) · [The two actions](RESPONSE_FRONTIER.md)

## Protocol before new physical outcomes

The earlier one-path bound used completed trajectories of Retry and Front. A comparison consumed permission for the entire layout even when a single late failure had supplied its evidence. Axiom I lets the actor read a prefix. II allows a finite counter at the cut and forbids undoing an unobserved change by declaring it gone. III charges all 128 physical requests including those after the actor changes its mind.

Let $X$ and $Y$ denote the sets of failed physical requests **strictly after** the first different test of Retry and Front. For each reference trial we can end the use of Retry just after its $k$th late miss. Write $X_k$ for the first $k$ elements of $X$, retaining all if fewer. Subsequent requests use the Front prescription with the current state and evidence. They continue on the same physical path. This switching program is neither pure controller. The recorded prefix equals the corresponding Retry prefix up to that stopping time by identical decisions. We will test that identity. A late miss that would have been prevented on a wholly protected start is the inference target. The complete cost on switched starts is a separate endpoint.

For any upward flag $f$, $f(X_k)=1$ and $f(Y)=0$ imply a real save on the unmodified protected trajectory. No conclusion about the effects of switching follows from this implication. For a pairing-blind comparison the smallest count forced by the two marginal lists equals the number of unmatched reference records in a maximum matching along $X_k\subseteq Y$. This is the [earlier matching argument](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost) applied to the measured prefix.

On 960 older layouts there were 125 first disagreements. With the correspondence hidden the minimum counts were 12, 15, 21 and 22 for the first one, two, three and all late reference misses. These data informed the design.

**New layouts 45000–45575.** Run the original motor at 224 on even seeds and 160 on odd seeds. Use Front, Retry and two alternatives that switch from Retry to Front after one or three late physical misses. The first differing action itself is excluded from the count. Keep the reference schedule, 128 requests, 12 calls each and paired external randomness. The [physical driver](../checks/first_loss.py) can reuse a full Retry path only if the other policy never orders a different action on that path. Check all such decisions, rerun all programs on the first four layouts and up to three examples of each kind of divergence, and compare every row. No privileged variable enters the decision.

* Primary retention test. Require a positive full lower count and retention of at least 90% with three misses. Report one and two as diagnostics. Also report the actual paired count and temporal reversals for every cap.
* Separate physical test. Require improved aggregate physical control and a one-sided exact sign tail below 0.025 on independent non-tied layout signs for each claim that switching helps relative to Retry. Report all losses, post-switch misses, priced service, and both resolutions. No interpretation of the cap as a limit on downstream damage.
* Single-path test. Fit a question from the **original 960 single assignments** stored at 5700ed3. Use the first three late misses on reference records and all late misses on protected records, at exact lags. Drop every reference pattern included in any observed protected pattern. Keep the minimal remaining generators and test upward membership. This rule maximizes observed reference hits subject to zero observed protected hits. It can severely overfit. Empty training arms give an empty rule.

On the new layouts, order starts chronologically. At the first disagreement, while the test is open, assign the three-miss reference with probability $7/32$ and otherwise Front using one private five-bit ticket drawn in advance per layout. Close the experiment immediately after a positive protected flag, after the second positive reference flag, or after 24 reference assignments, whichever comes first. On closure choose Front on every subsequent layout. Declare a save only on reaching two positive reference flags before a positive protected one, including a second positive on the 24th reference. Disclose no other path to the observer. Record the one draw before inspecting the paired outcomes. This is a randomized replay on freshly generated physical trajectories. Conditional validity requires private assignments independent of potential responses at their cut. There is no claim of an actual online hardware deployment.

**Error bound.** On a false declaration all previous protected starts with a latent positive reference flag must have shown a protected positive, which would have closed the trial. Hence the first two latent reference positives both received reference tickets. On each latent positive the fresh ticket is independent of both possible replies, conditional on all earlier trials. The probability of a false declaration is at most $(7/32)^2=49/1024<0.05$. This argument remains valid when later starts depend on past choices, provided each current potential pair is fixed before its own ticket. No guarantee follows from reuse of the same tickets to choose the question.

Keep this outcome even on abstention. Separately calculate the exact probability of success and of a false declaration over the original allocation law using the paired evaluator. A cap of 24 layouts and three late misses per reference bounds misses before return to protection at 72, excluding the first disputed call and all misses on the rest of service. This is a bound on experimental exposure only.

## A measurement can be interrupted on only one side

If two programs share actions up to a stopping time, their prefixes agree in a deterministic world with a fixed outside tape. The same statement applies conditionally in a stochastic world admitting such a tape. It gives a one-sided observation. For example, if a cheap action causes a hidden loss at lag seven, then cutting off the experiment at three misses can withhold evidence of that loss. A recorded earlier miss stays recorded when the arm changes. Since $X_k\subseteq X$, an upward set $U$ gives
\[
       {\bf1}\{X_k\in U,\ Y\notin U\}
         \le {\bf1}\{X\setminus Y\ne\varnothing\}.
\]
Censoring $Y$ instead can create fictitious savings. If both paths miss at lags two and five, a detector for lag five would announce a prevention after clipping just the protected path to one miss.

**Optimal certificate from two unpaired lists of unequal precision.** For fixed $k$, connect a measured reference prefix to a protected record when $X_k\subseteq Y$. This pairing is consistent with zero savings because a reference continuation with no further misses is allowed in the free completion class. Every pairing outside the relation forces a save. The [matching theorem](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost) thus applies without filling in a single withheld reply. For the same horizon and unlabelled records let $D_k$ be the unmatched count. It cannot decrease with $k$.

There is a constructive way to ask how many misses are needed to retain a proposed measurement. Denote the minimal generators of an upward set by $\mathcal M$. For a given reference tape $x$, let
\[
 c_{\mathcal M}(x)=\min_{A\in\mathcal M,\ A\subseteq x}
             \#\{t\in x:t\le\max A\}.
\]
Use infinity on no feasible generator and zero for the empty generator. The flag fires before or at the $k$th miss exactly when $c_{\mathcal M}(x)\le k$. This follows by reading in chronological order. A short generator can take many misses to complete. The same flag at a smaller cap loses exactly the number of positive reference records whose cost exceeds the cap. The protected count stays fixed. Thus retaining the full value of a particular question and finding an equally good question at a smaller cap are different requirements.

**One-path learning under a strict source constraint.** Given selected protected histories $Y_j$, any candidate generator $A$ contained in any $Y_j$ would trigger a protected alarm on the source. Conversely every other $A$ is allowed. Retain the minimal elements of the observed $X_k$ with no such containment. Their upward closure hits every admissible source reference while having zero protected hits. Any other upward detector achieving the same maximum under the same constraint has to include those generators. The comparison is empirical. A new protected path can include a generator.

## A rule with no known number of future opportunities

Make the flag and the two continuation programs predictable before each assignment. Only the first experimenter uses the capped observation. Count reference flags up to $r$ and close on the first protected flag or at an independent operational exposure limit. At stage $j=1,\ldots,r$ use a fresh private reference coin of probability $p_j$ until the next reference flag. A declaration at $r$ claims at least one saved protected start. At a false crossing the first $r$ latent reference flags must have gone to references. Iterated conditioning just before the ticket of each such opportunity gives
\[
 \Pr(\text{ever declare without a prior paid save})\le\prod_{j=1}^r p_j.
\]
The opportunities can depend on earlier action choices. One can condition at each finite potential occurrence and sum over its possible times. A missing next occurrence only lowers the bound. Repeated common positives with no effective protection attain equality when there is room for $r$ assignments. A cap on total assignments and a finite deadline do not invalidate the inequality. A restarting rule would need a new argument or an error allocation.

**Fastest clean detection within this family.** For a design calculation fix $K$ reference positives among arbitrary blank encounters. Assume every protected record is negative. Omit any limit on blank assignments. The number of positive encounters required to declare is the sum of independent geometric waiting times on $\{1,2,\ldots\}$ with parameters $p_j$. Among stage-constant independent coins of product at most $\alpha$, the choice
\[
                 \boxed{p_1=\cdots=p_r=\alpha^{1/r}}
\]
maximizes the probability of declaration by **every** $K$. Increasing any probability cannot slow this idealized search, so use the entire allowance. For two consecutive probabilities of fixed product $P$ and sum $s$ the generating function of their cumulative hitting probabilities is
\[
  \frac{Pz^2}{(1-z)\big[1-(2-s)z+(1-s+P)z^2\big]} .
\]
Its derivative in $s$ is $-Pz^3$ divided by the square of the bracket. The inverse bracket factors into two geometric series with nonnegative coefficients. Every cumulative probability therefore improves weakly when replacing the pair by their geometric mean. Convolution with the remaining waiting times preserves the ordering. Repeated averaging of the log probabilities converges to the equal design. When $K>r$, a crossing implies at least one actual paid save over the completed clean roster because protection takes over on all remaining starts. When $K=r$ a crossing can instead use up every informative start. Common positive flags, an assignment limit, changes of future opportunities and heterogeneous trial costs can change the optimum. The experiment rounds the equal coin downward.

## A sharp comparison when a roster is available

A finite known population can support a different design. Fix a uniform random subset of $m$ of $n$ candidate starts before deployment. Use a reference at these indices until the $r$th positive one. Stop unsuccessfully on the first protected positive. No other reference is needed. Keep the predetermined outside tapes independent of the roster lottery. This assumption is stronger than in the online rule.

For **any** distribution of subsets selected in advance, the probability of a false declaration is at most the largest inclusion probability of any $r$ specified indices. The first $r$ latent positives must be included. Conversely let exactly those indices be common positives with no saves anywhere. This attains the largest probability. Among subsets of a fixed size the uniform one minimizes this worst risk, since the inclusion probabilities average $\binom mr/\binom nr$.

In a clean roster with $K\ge r$ opportunities the crossing probability under the uniform rule is
\[
 F_K(m)=\frac{\sum_{j\ge r}\binom mj\binom{n-m}{K-j}}{\binom nK}.
\]
Permit a maximum roster size $M\ge r$ and random size. Set $B=\min(\alpha\binom nr,\binom Mr)$. Choose the two adjacent sizes bracketing $B$ in the scale $\binom mr$ and mix them so their mean on this scale equals $B$. At an exact knot choose that size alone. If $M<r$ no crossing is possible. This design simultaneously maximizes the worst placement power for every clean $K\ge r$ among these preselected subset rules. To prove it, average power over all $K$-subsets and average risk over all $r$-subsets. Conditional on the chosen size the averages are the displayed power and risk. The successive slope is
\[
 \frac{F_K(m+1)-F_K(m)}{\binom{m+1}r-\binom mr}
       =\frac{\binom{n-m-1}{K-r}}{\binom nK},\qquad m\ge r-1 .
\]
Only sets containing the added index and exactly $r-1$ earlier selections contribute. Slopes decrease, so linear interpolation on this scale is concave. No feasible distribution can exceed the interpolation at $B$. Uniform selection within each size makes both averages independent of placement.

The one-alarm case also covers adaptive choices on blank records when tickets are the only randomness, the only feedback is the binary flag, a reference hit always triggers declaration while open, and no more references are permitted afterward. Follow the private tape in an all-blank world. Its proposed reference indices are a random subset. Up to the first positive reference the clean path makes exactly those decisions. A sole common positive tests the corresponding inclusion probability. The same upper bound and attaining design follow. It does not extend automatically to richer observation channels or general adaptive rules after multiple alarms.

## Pay for an action only while the answer can change

**After the failed three-miss test.** There are two clocks. A counter returns permission to Front at the $k$th late miss. The physical continuation stops being a Retry measurement only at the first command that actually differs. Count all late misses before that command, including those after the return of permission, as $Z_k$. The receipt at the different command is excluded. Induction on issued actions against a fixed external tape proves
\[
              X_k\subseteq Z_k\subseteq X,\qquad
              D_k\le D(Z_k,Y)\le D(X,Y).
\]
Each inclusion can only remove edges of the compatibility graph as the reference grows. All earlier receipts are already paid for. Beyond the first different action a causal world can change the unissued reply while preserving the observed path. This is the maximal guaranteed prefix in the unrestricted completion class. A restricted motor model might force more.

**Turn this argument around.** Choose one upward question $f$ about the *full* reference failure set. I supplies a public deadline and response order. II allows a finite summary of the past. III charges one use of Retry whenever Front would issue a different action. This charge measures exposure, with no assumption about its physical price. Assume a common prefix has arbitrary binary continuations on a departure from Retry. At a potential departure $j$ let $L_j$ be the late failures already observed and $H_j$ the union of $L_j$ with every unresolved late request. Both are known before sending the action. The current request is unresolved unless it is the excluded initial dispute.

\[
 \boxed{e_j=f(H_j)-f(L_j),\qquad C(f)=\sum_{i,j} e_{ij}.}
\]

Issue Retry at a disagreement exactly when $e_j=1$. At zero, store the common answer and hand control to Front. On agreement use the common action. At the deadline read the answer if still undecided. For an upward question the two endpoints agree exactly when every completion gives the same bit. This suffices for lossless recovery of that bit. It is necessary for zero-error recovery over arbitrary completions. After early departure with unequal endpoints, two worlds can agree on every observation of the actor yet give opposite answers on the departed branch. Along complete Retry records the intervals only shrink, so every term after settlement is zero. Summing over *all* disagreements on original tapes therefore gives the pointwise minimum number of disputed reference actions for this fixed question. This result covers deterministic decisions and zero-error randomization on the finite class. It makes no promise of minimal physical damage, computation, or memory.

**Learn the question and its stopping cost together.** Let $m,n>0$ be the number of full reference and protected records in a training sample. For a fixed price $\lambda\ge0$ maximize
\[
 n\sum_{i=1}^m f(X_i)-m\sum_{j=1}^n f(Y_j)-\lambda C(f).
\]
All terms are linear in membership of observed masks. Give each lower endpoint weight $+\lambda$ and each upper endpoint weight $-\lambda$ in addition to the two sample weights. Sum coincident weights. A source arc pays each positive weight and a sink arc charges the magnitude of each negative one. Connect every positive mask to every negative superset with capacity exceeding the total positive mass. The source side of a minimum cut, extended upward from its positive masks, maximizes the objective. Indeed any upward choice gives a feasible cut. Conversely all negative masks forced by selected positives already lie on the source side. Closing upward adds no other costs. Reachability after maximum flow gives the least optimal upward choice. This construction uses only masks in the ledger, even when there are exponentially many possible failure sets.

## Test of early answers

This is a separate full-record question. Clipping to the first three failures can displace an existing mark when a new earlier failure is added. The two-endpoint argument must apply to the upward function of the full set.

The [learner](../checks/first_loss_tail.py) uses only the 960 previously assigned histories at 5700ed3. First maximize the empirical difference of flag rates (Gap). A second rule maximizes reference hits with zero protected hits on training (Clean). For each, minimize the count of disputed reference actions among ties, then take the least upward set. Multiply the primary integer objective by one plus all training reference opportunities. For Clean a single protected hit costs more than all reference hits. Each rule is fixed before the following physical test.

On **45000–45575** the two rules have already been inspected offline. Rerun both on all 64 eligible layouts to check that early release works on the physical motor. The existing other paths agree by construction. On **45600–45791** run Retry on 192 new layouts and run Front and both [early controllers](../checks/early_answer.py) independently wherever a first disagreement exists. Use 128 requests, identical outside tapes and alternating resolutions as before. Require exact equality to the original full Retry answer on every start, equality to the predicted exposure count, and a strict reduction in that count for each rule on the new cohort. Report all physical and priced differences from Retry and both directions of flag mismatch with Front. A cheaper measurement with an uninformative answer fails as a detector. No authorization test will be rerun on these layouts.

## What does a second question cost?

The following consequence was added during the early answer audit. Suppose several questions concern the **same reference program**, use the same stopping opportunities and have a common fallback. For a family $A$ let $c_i(f)$ denote the number of disputed actions needed to answer $f$ on the original tape of layout $i$. The exact joint cost and the additional cost of another question are
\[
 C(A)=\sum_i\max_{f\in A}c_i(f),\qquad
 C(A\cup\{q\})-C(A)=
 \sum_i\left[c_i(q)-\max_{f\in A}c_i(f)\right]_+ .
\]
Use zero for the empty maximum. Each undecided interval is an initial segment of the **same** list of opportunities. Continue while any bit is undecided. The union of those segments is the longest one, and earlier departure leaves a pair of completions for at least one question. This proves the formula and diminishing marginal cost under set inclusion. For nonnegative common charges per opportunity use cumulative charges instead of counts. Internal memory and decoding still have their own bills.

This also gives a precise limitation when the next question is unknown. At departure a later upward question is answerable from a retained prefix exactly when it is constant between its two endpoints, under free completion. If every single-lag question is possible, any unresolved late request admits a separating question. Consequently no early departure with an unresolved reply can guarantee every later answer. If a family is specified in advance, retain only its answers once settled, or a sufficient summary for them. A question added after throwing away the prefix may require a new experiment even when its extra physical cost would have been zero. This is a reason to separate the price of observing a distinction from the price of preserving it.

## Distinguish the cost of a question from its value

Fix two lists of equal length, one of reference records and one of protected records. If only the answers to a family $A$ survive, connect $i$ to $j$ when $f(X_i)\le f(Y_j)$ for every $f\in A$. Let $D_A$ be the unmatched count. This lower bound is exact for the strongest upward test of the **answer vectors**, by the [matching argument](AVERTED.md#how-much-must-survive-after-the-correspondence-is-lost). Extra constraints on which records could produce those answers can give more information. When a stopped reference prefix $L_i$ already settles every answer, we obtain
\[
             D_A\ \le\ D(L,Y)\ \le\ D(X,Y).
\]
Indeed a subset relation between an observed lower endpoint and a protected failure set implies the answer inequalities, and every reference mark already observed is genuine.

**When can another measured bit help?** On these lists a new question increases $D_A$ exactly if it removes at least one edge of **every** old maximum matching. Any intact optimum witnesses equality. If none survives, the remaining graph has strictly smaller matching number. This test needs both marginal lists. It can guide development but cannot use a hidden arm to certify deployment.

Although acquisition cost has diminishing returns, evidence need not. Take reference vectors $10,01$ and protected vectors $11,00$. Projecting onto either coordinate alone admits a perfect matching. Together both reference vectors require the single $11$, forcing one saved layout. Conversely, the [physical audit](../results/pb_gcfa/online/FIRST_LOSS.md#what-the-second-bit-added) finds an extra question with positive cost and no extra forced save.

**A universal memory lower bound.** Suppose the reference mask has $H$ possible lag positions and must be stored before the protected list or the future question is known. Any deterministic representation preserving the exact forced count for every pair of singleton lists must be injective. If two distinct masks collide, name them $x,x'$ so $x\not\subseteq x'$. Choose the protected mask $y=x'$. The counts are one and zero on the same stored input. Thus an unrestricted fixed-width store needs at least $H$ bits in the worst case, attained by the raw mask. With a promised family of $N$ masks the same argument gives $\lceil\log_2 N\rceil$ bits plus any shared description cost. This is a worst-case result for arbitrary future comparisons. A single known upward question needs only one answer bit once settled. The membership test, counters and transient memory are additional.
