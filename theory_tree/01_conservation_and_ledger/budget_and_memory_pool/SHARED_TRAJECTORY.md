# How many experiments can one trajectory price?

[P0](../../Meta/META_THEORY.md#four-open-questions) · [Earlier two-branch design](PAID.md#which-part-of-the-uncertainty-can-the-actor-change) · [Five competing policies](RESPONSE_FRONTIER.md#frozen-test)

I lets an actor run several candidate decision rules on the same incoming evidence before issuing a single action. II charges for their surviving records. III compares the value learned per physical experiment. Suppose the candidate rules are deterministic given that evidence, each can be run in the available scratch memory, equal action histories force equal receipts for the same exogenous tape, and the private lottery is independent of that tape. Include every decision affecting the bill in the observable action. A hidden state update alone is allowed if its effect can be simulated from this history. All claims below concern a finite menu.

## The observation changes the unit of comparison

At a new start retain all $K$ rules. On a disagreement choose one proposed action and drop the rules that did not propose it. Each survivor still has the right history by induction. The final set $S$ is exactly one cell of the partition of rules by complete action path in this particular world. All members share the same service. Different cells can have identical scores. Nothing requires that partition to be known before acting.

For a realized cell let $q_S>0$ be the product of the probabilities of its choices at the successive disagreements. This number is known on the executed path. Write $y_S$ for the realized score less any common offset, such as the score up to the first fork and a forecast from there to the deadline. Conditional on all potential responses, the following estimator simultaneously prices every pair from the one selected path.
\[
 \hat d_{ij}=\frac{y_S}{q_S}(\mathbf1_{i\in S}-\mathbf1_{j\in S}),
 \qquad \mathbb E[\hat d_{ij}]=y_{S(i)}-y_{S(j)}.
\]
Summing over the partition proves the equality. At a start where all rules coincide every estimate vanishes exactly, even if the score was extremely surprising. No overlap assumption between worlds is needed for this identity. If a previous deployment changes later starts, it prices rivals at the reached starts only.

**Forgetting the ticket helps.** Start by drawing a single named rule uniformly at random. The probability of a path of $m$ rules is $m/K$. Averaging the ordinary inverse probability estimate over the ticket conditional on the path gives exactly the displayed estimator. For a pair in that cell, even a very large common bill cancels. The same idea applies to any fixed positive proposal weights.

## What to try at the next disagreement

A realized cell of size $m$ separates precisely $m(K-m)$ unordered pairs. Set $w_S=m(K-m)y_S^2$. Then the sum of the ten conditional variances when $K=5$, or of all pair variances generally, is
\[
 \mathcal V(q)=\sum_S\frac{w_S}{q_S}-\sum_{i<j}d_{ij}^2.
\]
The unpooled uniform ticket has first term $K(K-1)\sum_S m y_S^2$. Pooling with uniform tickets has first term $K\sum_S(K-m)y_S^2$. The exact saving is $K^2\sum_S(m-1)y_S^2$. Rooted action sharing helps when redundant rules reach the same high-residual branch.

An oracle knowing every path and bill would choose $q_S^*\propto\sqrt{w_S}$. For $Z=\sum_S\sqrt{w_S}>0$ the excess over this infimum is exactly $Z^2\sum_S(q_S^*-q_S)^2/q_S$, by expansion. Zero weights may require taking a limit for positive coverage. If a current split is the last one and all absolute residuals share one bound, choosing child probabilities proportional to $\sqrt{m(K-m)}$ minimizes the worst first term under that bound. This local rule may be wrong when branches split again or have different residual sizes.

**Learning from one chosen path.** Compare the uniform ticket design $u$ and this local rule $v$. Take their mixture on whole paths $q_\lambda=(1-\lambda)u+\lambda v$. The current path reveals both probabilities. The gradient of the first term with respect to the mixture coefficient admits the observable unbiased estimate
\[
 g=\frac{w_S(u_S-v_S)}{q_\lambda(S)^3}.
\]
One power of the denominator pays for missing all other paths. A change in another rule's unobserved future responses can leave this realized gradient unchanged. No latent outcome supplies an update.

With $G_t^2=\sum_{i\le t} g_i^2$ use the projected step $\lambda_{t+1}=\Pi_{[0,1]}(\lambda_t-g_t/G_t)$, skipping a zero denominator. For each fixed comparator $b$ the squared distance inequality gives
\[
 \sum_t g_t(\lambda_t-b)\le
 \tfrac12 G_T+\tfrac12\sum_t g_t^2/G_t\le\tfrac32 G_T.
\]
The first term follows by summation by parts with distances bounded by one. Convexity and conditional expectation give the same upper bound in expectation on cumulative variance regret against each fixed mixture, for the ideal arithmetic rule and fixed comparator. A comparator chosen afterward from the same adaptive tape needs further justification. No guarantee of small absolute error follows. Circuit costs and erasures remain outside this statistical comparison.

## Audit plan

Use the five active rules of the ongoing 43400–43783 study, excluding Skip. Fix the common remaining-score forecast per word to the development Retry average over all 3,072 requests. Subtract the actual shared score before the first disagreement. Use uniform, pooled uniform, local and adaptive allocations. Enumerate every conditional moment after playing each layout. The adaptive chooser receives one trajectory per layout with a fixed reproducibility seed 761923, starting at one half. Use integer local weights $\lfloor4096\sqrt{m(K-m)}\rfloor$ and round the mixture for each draw to the nearest multiple of $1/65536$ while retaining the continuous update state. The proof of unbiased scoring uses these actual probabilities. The preceding regret display is for the ideal update. Report summed conditional variances separately from realized errors. These are secondary design calculations on the matched data. A successful allocation must beat pooled uniform on summed variance to count as an improvement.

## What one trajectory cannot average away

This extends the earlier [two-choice centering identity](INTERVENTION.md#one-executed-branch-and-a-fixed-intervention-question) to simultaneous estimation with indistinguishable programs. It also distinguishes the physical observation here from [cancellation in an internal simulation](../../Meta/FINDINGS.md).

**Sharp common uncertainty bound.** Condition on a public prefix $H$. Give the observer even the true partition and probabilities in advance. Fix all branch disclosures other than a scalar score $z_S$ available at the end of the selected path. Require an estimator of the vector of all pairwise differences to be unbiased for every assignment of those terminal scalars in a common finite alphabet, with no extra evidence about them. Let $a_S$ be the vector with components $\mathbf1_{i\in S}-\mathbf1_{j\in S}$. On a test population where every path has the **same** random scalar $Z$, the target is identically zero. Yet the least attainable conditional mean squared norm of the report for this unbiased class is
\[
 \operatorname{Var}(Z\mid H)\sum_S\frac{m_S(K-m_S)}{q_S}
 \ \ge\
 \operatorname{Var}(Z\mid H)
 \left(\sum_S\sqrt{m_S(K-m_S)}\right)^2.
\]
For proof, condition the estimator on the selected path and observed scalar. This removes only variance. Write the resulting vector function as $f_S(z)$. Vary one permitted scalar at a time in $\sum q_S f_S(z_S)=\sum a_S z_S$. It forces $f_S(z)=a_S z/q_S+b_S$ with $\sum q_S b_S=0$. The optimal constants subtract the common mean, since $\sum a_S=0$. The second inequality is Cauchy–Schwarz, attained at the local square-root weights when the partition is known. A single cell needs no experiment. The richness of the competing laws matters. If all candidate continuations are known equal, returning zero is valid. The bound is for a class required to remain correct when scores could instead vary separately.

**Even allowing bias.** For two alternatives with arbitrary terminal replies in $\{-a,+a\}$, let absolute bias be at most $\epsilon$ on both opposite-sign worlds. Take the average second moment over the two equal-sign worlds. It is exactly the average second moment on the two opposite worlds, because each chosen action exposes the same marginal mixture in the two experiments. Jensen bounds it below by $(2a-\epsilon)_+^2$. A fair action followed by the product of the chosen action sign, observed reply sign and $(2a-\epsilon)_+$ attains it, with zero bias on equal worlds. This argument needs no estimate of a hidden noise variance. It works for every assignment independent of the terminal pair.

**What makes an extra bit useful.** Keep the same partition and probabilities. An earlier observable bit $B$ improves the optimal common-uncertainty risk by exactly
\[
 \left(\sum_S m_S(K-m_S)/q_S\right)
 \operatorname{Var}(\mathbb E[Z\mid H,B]\mid H)
\]
by total variance, under the same richness conditional on $B$. It is possible for this bit to have zero information about the sign of any pairwise preference yet be valuable for measuring those preferences reliably. It must be available on all alternatives before choosing. Subtracting a path-specific surprise after choosing can silently remove the effect of interest.

## An observable update for a common forecast

After inspecting the first single-path estimates, keep the same allocations and replay three common offsets. In addition to the fixed forecast, use the empirical mean score before the first split, or a running forecast indexed by the single bit that a physical failure has already occurred. The bit is a routing key. The two accumulated forecasts cost extra memory. The controller can see the prefix and compute that bit before choosing. The estimate from each earlier chosen path is the only label used for the running forecast.

For a suffix of $n$ requests with total score $T_S$, put $b_S=m_S(K-m_S)/q_S$. The summed variance of the estimator with common offset $c$ is a quadratic with minimum at $c^*=\sum b_ST_S/\sum b_S$ when the denominator is positive. Its excess over that minimum is exactly $(\sum b_S)(c-c^*)^2$. This yields a per-layout diagnostic after opening all paths. The optimum uses unavailable scores and has no operational interpretation as a forecast. For an offset $n\mu$ the unobservable least-squares numerator and denominator have single-path unbiased estimates
\[
 \frac{m_S(K-m_S)}{q_S^2}\,nT_S,\qquad
 \frac{m_S(K-m_S)}{q_S^2}\,n^2 .
\]
Accumulate separately per bit and take their ratio on subsequent layouts, starting with the fixed forecast. The ratio need not itself be unbiased. Only its being a common predictable forecast is needed for validity. The [audit](../checks/path_shares.py) keeps the assignment updates unchanged, verifies both variance formulas using rational arithmetic and reports this diagnostic separately.
