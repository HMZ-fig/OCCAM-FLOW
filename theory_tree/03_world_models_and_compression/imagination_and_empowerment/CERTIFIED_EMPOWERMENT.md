# What can a subject value before it has a task?

**Proposed service.** Keep open a route by which a fresh private choice can make a verifiable difference outside the root. Measure the route after accounting for lost access and the strongest admitted alternative explanation. This supplies a candidate return for [growth by continuation](GROWTH_BY_CONTINUATION.md) without specifying a target object, pose or reward head.

I fixes who can issue a command and what can return. II constrains the memory, outlet and clean working window. III compares feasible programs on a specified service. Choosing to preserve a particular route is a boundary condition on the installation. All three axioms also admit an isolated register which preserves its bits and never acts. Thus we can specialize III without a fourth axiom, but cannot prove that every subject prefers this service.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Existing unannounced-call contract](../../Meta/FINDINGS.md#what-if-the-next-command-can-arrive-at-any-observed-time) · [Existing joint delivery test](PROBE.md#does-a-visual-distinction-buy-a-usable-command) · [Binding limits](LAW_BINDING_AUTHORITY.md)

**Main results.** [§2](#2-the-smallest-control-information-consistent-with-the-receipts) gives the sharp zero test. [§3](#3-the-same-number-is-the-best-sustainable-log-evidence) turns it into a score usable on a continuing tape. [§5](#5-what-supplies-the-future-difference-in-a-growth-decision) supplies the difference for the growth rule. [§6](#6-when-can-shocks-force-a-new-state-and-a-new-law) derives the joint return from an experiment and a register.

## 1. A selection effect worth one fictitious bit

Draw a fair private bit $M$. A disconnected screen shows an independent fair bit $Y$. Suppose a record survives only when $Y=M$. The surviving records show one full bit of mutual information. Multiplying this by the survival frequency still gives half a bit. Yet changing $M$ never changes the screen's law. A fixed screen combined with a selective observation process can make an apparently impeccable data set.

A live flag known **before** the new command is drawn is harmless in this example. Selection **after** the draw creates the issue. If every response is actually available, retain it for the causal test and report survival separately. If the failure symbol itself is a legitimate effect the controller is allowed to use, declare that different channel. Below, neither failure nor a missing report may serve as a free signaling alphabet.

## 2. The smallest control information consistent with the receipts

At an accessible public history $h$, freeze a finite set of legal equal-deadline root procedures. A private letter $m$ is drawn with probabilities $\lambda_m>0$ independently of the hidden world conditional on $h$. It selects a procedure. $Y$ is the designated external receipt before access loss, with a finite alphabet. $G=1$ means that the result is available and meets the declared continued-access check. The receiver gets no private command, internal state, actuator log or self-generated sensor mask. Charge any common history, earlier calibration and later verification. A failed trial stays in the denominator.

Write

\[
 q_m(y)=P(Y=y,G=1\mid h,{\rm do}(\pi_m)),\qquad
 f_m=1-\sum_y q_m(y),\qquad
 {\cal W}(q)=\{W:\ W_m\in\Delta({\cal Y}),\ W_m(y)\ge q_m(y)\}.
\]

A completion assigns the unobserved mass arbitrarily. This is a conservative comparison when the failed system has no physical continuation. It assumes no privileged knowledge of that continuation. It is sharp under unrestricted selection on the message and receipt. If the same physical mechanism must tie several rows together, the restriction can tighten the result.

Let $\mathcal A$ be a compact convex family of full receipt channels that count as inadequate. Always include the input-independent channels $A_m=\nu$ for all $m$. Add disclosed nuisance mechanisms, such as a responsive display disconnected from the claimed body. Include all mixtures allowed by the timing of the comparison. Define the certified quantity for this protocol, in bits,

\[
 \boxed{B_\lambda(q;\mathcal A)=
   \min_{W\in\mathcal W(q),\, A\in\mathcal A}
   \sum_m\lambda_m D_2(W_m\Vert A_m).}
\]

With only input-independent rivals, minimize over $\nu$ by expanding the relative entropy around $\sum_m\lambda_m W_m$. This gives exactly $\min_{W\in\mathcal W(q)}I_\lambda(M;Y)$. With full reporting, maximizing over the letter probabilities recovers ordinary channel capacity for that procedure menu. With extra rivals the quantity is a conservative discrimination rate in bits, at most the forced mutual information. Calling it the actual physical capacity would overstate the result.

For a single fresh letter chosen before execution use ordinary mutual information, including when its encoding procedure uses feedback. For fresh sequential letters, freeze the timing and the receiver's side information at each cut. The forward directed information from issued inputs to external responses and the reverse information used to select directives answer different questions. A log of the same bit repeated in many frames supplies no new private message.

**An exact zero test.** Full support of $\lambda$ and equality in nonnegative KL imply

\[
 B_\lambda=0\iff
 \exists A\in\mathcal A\quad A_m(y)\ge q_m(y)\quad\text{for all }m,y.
\]

For input-independent rivals this reduces to

\[
 \boxed{ B_\lambda>0 \iff \sum_y\max_m q_m(y)>1.}
\]

A common channel must cover the column maxima. If their sum is at most one, add the remaining mass anywhere to obtain one. For $k$ equiprobable messages the sum is $k$ times optimal **joint** decoding and continued-access success. A measured success above $1/k$ with a frozen reader therefore rules out arbitrary censoring of an independent channel at the population level. The converse for a weak reader does not hold. Even a failure to exclude a rival is a statement of insufficient guaranteed information. The underlying body may still be controllable.

This bound is stricter than subtracting the best constant guess on surviving trials. In §1, joint success is $1/2$ and the best constant achieves $1/4$. Its incremental success is positive, but the sum of column maxima is exactly one.

## 3. The same number is the best sustainable log evidence

This identity turns a full-table definition into an instrument that can be tested on just the issued procedure. Choose a positive factor $e(m,y)$ before the private draw. Require

\[
 \sup_{A\in\mathcal A}\sum_{m,y}\lambda_m A_m(y)e(m,y)\le1 .
\]

Use $e(m,y)$ when observed and $e_\bot(m)=\min_y e(m,y)$ on failure. The auditor knows the message after the receiver has committed. The receiver never sees the message as an input. For the input-independent family the constraint is simply $\sum_m\lambda_m e(m,y)\le1$ for each $y$.

**Theorem.** Under the finite assumptions above,

\[
\boxed{B_\lambda=
 \sup_e \sum_m\lambda_m
 \left[\sum_y q_m(y)\log_2 e(m,y)
       +f_m\log_2 e_\bot(m)\right].}
\]

**Proof.** For fixed $e$ the bracket is the worst completed expectation, because each missing mass can be placed at a minimizing receipt. For any full channels $W,A$, write $P(m,y)=\lambda_m W_m(y)$ and $Q(m,y)=\lambda_m A_m(y)$. Then

\[
 D_2(P\Vert Q)=\sup_g
 \left\{\mathbb E_P g-\log_2\mathbb E_Q 2^g\right\}.
\]

Normalize $Q\,2^g$ and use nonnegative KL to obtain the upper bound. Approximate the likelihood ratio with positive finite factors for the reverse bound, using a limit for zeros. The objective is convex and continuous in $(W,A)$ for every finite $g$, and concave and continuous in $g$. Finite-dimensional convex minimax applies because the channel sets are compact and convex. Interchanging the minimum and supremum leaves the worst completion in the first term and the largest normalizer in the second. Put $e=2^g/\sup_A\mathbb E_Q 2^g$. Conversely any feasible positive $e$ can only improve by normalizing to equality. This proves the identity.

There is a second proof of the underlying comparison. The inadequate observed laws are exactly the rows $r_m\le A_m$ with the leftover mass in the failure symbol. Applying the same selection rule $q_m(y)/W_m(y)$ to $W$ and $A$ cannot increase KL. Conversely, given an inadequate observed law $r$, distribute both failed masses according to the conditional distribution of the missing letters under $A$, proportional to $A_m-r_m$. The completed rows dominate $q$, and forgetting the observation flag cannot increase KL. When the rival has no failures, finite divergence requires the tested row also to have none. Together these arguments give equality between $B_\lambda$ and minimum KL on the observed records including failure.

**A binary specialization.** Use a fair bit and a fixed decoder. Put $p=P(G=1,\widehat M=M)$, counting failures as wrong. Bet $2u$ on a correct live answer and $2(1-u)$ otherwise, with $1/2\le u<1$. An independent screen, however censored, has conditional expected factor at most one. Maximizing $p\log_2(2u)+(1-p)\log_2(2(1-u))$ gives zero for $p\le1/2$ and $1-h_2(p)$ for $p>1/2$, using a limit for $p=1$. A constant decoder can conservatively use the same failure payment. Extra artifact rivals must satisfy the factor bound too.

For symmetric binary rows $q_0=(a,b)$ and $q_1=(b,a)$ with $a\ge b$, this lower bound is exact against input independence. If $a\le1/2$, fair rows complete both. Otherwise put all missing mass on each wrong letter. The result is the symmetric channel of accuracy $a$, which attains the bound. With perfect surviving answers on 90% of attempts this gives $1-h_2(0.9)=0.5310$ guaranteed bits under unrestricted loss. A verified independent erasure channel would give a different answer.

## 4. A single continuing observer

No conditional distribution is handed to the learner. A draft proposes a causal procedure, a receipt and a factor. The proposed factor must be valid against the entire stated conditional null, including uncertainty about its parameters. Fit on past records and score prospectively. With no credible bound on the rival, the score is exploratory. For the input-independent null the pointwise column constraint needs no fitted environmental law.

On each nonoverlapping opportunity use the actual factor $E_t$, including its failure payment. If the conditional null is true, $\prod_{i\le t}E_i$ is a nonnegative supermartingale starting at one. The probability of ever crossing $1/\alpha$ within a finite horizon is at most $\alpha$. Allocate risk across candidate screens and restarts. This tests the null. It does not make a wealth balance a probability of safety.

For a separate quantitative statement let $s_t=\log_2 E_t$ be predictably bounded in an interval of common length $L$, and let $B_t$ denote the true conditional optimum for that **issued protocol**. Since $\mathbb E[s_t\mid\mathcal F_{t-1}]\le B_t$, conditional Hoeffding and $\sum_n 1/[n(n+1)]=1$ give, simultaneously in $n$ with probability at least $1-\alpha$,

\[
 \frac1n\sum_{t=1}^n B_t
 \ge \frac1n\sum_{t=1}^n s_t
       -L\sqrt{\frac{\ln(n(n+1)/\alpha)}{2n}} .
\]

The claim concerns visited starts. No stationary kernel or repeated reset is needed. It does require fresh legal draws, nonanticipation and a valid bound at those starts. The factor can be bounded by design. Raising small factors after seeing failures without renormalizing can invalidate the null. If the actor ceases to operate, a precommitted independent audit must account for the missing horizon. A survivor's own record cannot certify what happened on lost paths.

**Relation to the local OCCAM-DUEL proposal.** In the read-only wave25-theory snapshot at fa7e88c, the wave31 v06 kernel compares signed response contrasts against registered programs of no greater price and explicit extra rivals. It calls a separate goal function for action selection. The comparison can nominate an informative experiment. Beating every listed fixed rival separately need not beat a rival allowed to switch. For example two displays copy with accuracy $0.9$ and $0.1$ respectively. A device copying with accuracy $0.7$ differs from both but is their mixture with weights $3/4,1/4$. Independent redraw at each use reproduces the entire memoryless channel. A single fixed hidden choice for the whole path is a smaller null that can be challenged by [a persistence test](LAW_PERSISTENCE.md). State which mechanism is legal. Program description length prioritizes searches. It cannot guarantee coverage of every disconnected carrier.

## 5. What supplies the future difference in a growth decision?

For a declared future interval choose a common schedule of opportunities and a physical budget. At each live opening a fresh message is offered. Contracts and readers must be chosen with the information actually available. Closed opportunities contribute zero future availability, and an attempted but lost receipt is charged as a failure. Compliance with hard survival conditions is checked first.

A population benchmark is the best expected sum of the conditional $B_{\lambda_t}$ over feasible causal protocols during that interval. Optimize over whole policies. The sum of separate pointwise maxima can demand mutually incompatible actions. An executable lower benchmark is the expected sum of prospective log factors in §4. For each candidate continuation $i$ let $F_i$ be the sum of these log scores on **fresh** calls less agreed running costs. Use

\[
 d_q^{\rm self}(y)=
 \mathbb E[F_B\mid h,q,y,{\rm do}(B)]-
 \mathbb E[F_A\mid h,q,y,{\rm do}(A)] .
\]

This is the difference for actual implementations. Two lower bounds do not lower-bound a difference of optimal capacities. To claim such an improvement, compare a new lower bound against an old upper bound. For the actual choice between two registered policies the [whole-procedure randomized comparison](GROWTH_BY_CONTINUATION.md#6-what-to-do-on-a-continuing-tape) measures their relative return. Include recovery, missed calls and changes to future inputs. A terminal stock of capacity counted once can replace the future service interval. Adding the stock again at every frame would repeatedly credit the same option.

**A necessary accounting check.** Let $U$ include the complete issued action word, timing and any side command that can carry the private letter. Let $W$ contain the initial conditions and exogenous randomness, independent of $M$ at the declared start. If a full receipt $Y$ is determined by $(W,U)$, then even with feedback,

\[
 B_\lambda\le I(M;Y)\le I(M;Y,W)
 =I(M;Y\mid W)\le H(U\mid W)\le H(U).
\]

This presumes the actual full response is one possible completion. The bound also follows by giving the receiver the missing letters under an admissible physical completion. A system valuing only its own transmissions at one bit per certified bit while subtracting at least the entire entropy of those same commands cannot earn a positive surplus over costless silence. Keep transmission traffic within a matched budget and price the **incremental** maintenance and selection messages separately, or impose a required service level and minimize its cost. The measurement still consumes physical time and resources. It cannot finance itself by labeling its outgoing bits as useful.

**Four boundary cases.**

* A screen independent of the private bit has zero guaranteed credit by itself. It can still be useful side information. If $N$ is fair and independent, $M\oplus N$ and $N$ each reveal nothing alone and together reveal $M$. Only a conditional comparison can delete the second read. In the previous growth equation a zero advantage does not imply $0<\log_2((1-p)/p)$ for every call frequency.
* An actuator mirror carrying the bit perfectly has high ordinary capacity. When a registered mirror can produce all accepted receipts its guaranteed rate against that rival is zero. Positive discrimination against a limited library gives no immunity to an omitted mechanism.
* A known permanent loss before the next call leaves zero future capacity. A risky action with a large upside can still beat a safe action in expectation. If any such failure is forbidden, state a hard pathwise or probability constraint.
* An opening that permits $n$ fresh, equally valuable calls can repay a one-time edit. A single repeated receipt or simultaneous incompatible opportunities cannot earn $n$ times the credit. Use conditional survival and the value of the calls that actually remain.

## 6. When can shocks force a new state and a new law?

The preceding value alone permits a quiet corner with a reliable physical channel. Finite bath width bounds the clean window in I. It does not imply that a corner is unsafe. Here is a sufficient physical condition under which available control collapses without learning an external response.

### A pressure on a finite reader

Use the [delayed disturbance construction](../../Meta/FINDINGS.md#can-a-delayed-disturbance-make-the-first-memory-bit-compulsory) with a cue before a sequence of $n$ protective commands. All steps fit in the clean window. There is one action bit and one dump bit at a tick. The installation requires a clean sensor return throughout. A response record that violates that condition fails the service check. This is a restriction of the physical installation. An unrestricted mask outlet can defeat the argument.

A private binary letter is drawn before the challenge. It occupies paid storage. A visible cue $X$ determines a required word $T(X)$ through the environment. The subject never receives that word. At each protective tick the root chooses $U_j$. At the next response the environment displays $L_j=U_j\oplus T_j(X)$, two fresh background bits, and, only on mismatch, a fresh uniform $k$-bit payload. A mismatch is a change in exposure rather than a label supplied to the learner. The payloads are independent of all earlier records. The environment can implement each flag by XOR into a blank cell and advance a cyclic pointer over a preloaded finite tape. At the end a still usable installation has an opportunity to send the private letter to a physical latch readable at the external port. Failures before that cut are recorded as missing. No action log is delivered.

Let $B$ bound all physical core bits including code and temporary storage. At the **first** mismatch, fix the preceding physical record. There are $2^{k+2}$ equiprobable inputs. With a clean sensor return there are at most $2^{B+2}$ possible outputs, counting the entire new core and both free outlets. Injectivity in II implies a conditional probability of continued compliance at most $\epsilon=\min(1,2^{B-k})$. This argument needs no assumption about later recovery.

Let $s$ bound the probability of avoiding every mismatch for each private letter. Every live row has mass at most $s'=s+(1-s)\epsilon$. Put $u=\max(1/2,s')$. Then, for either letter prior,

\[
 \boxed{ B_\lambda \le 1-h_2(u). }
\]

To prove it, normalize each live row to $P_i$ (arbitrary on an empty row). A completion is $W_i=uP_i+(1-u)P_{1-i}$. This factors through a binary symmetric channel with crossover $1-u$ and so has information at most $1-h_2(u)$. The bound is sharp for the independence-only comparison with disjoint perfect live responses of mass $s'$ at fair input. Thus failing to keep adequate access can leave zero guaranteed control even with perfect decoding of every live letter.

### The exact joint price of acquiring a rule and carrying its consequence

Make a falsifiable family assumption. $X$ is uniform on $N$ bits. The unknown law is a uniformly drawn binary linear map $F$ to $n$ bits, fixed across encounters, with $T(X)=FX$. Earlier low-exposure encounters supplied paid pairs $(x,Fx)$ because the root can recover the response from its action and the observed flag. Assume these training inputs were available without selection on undisclosed values of $F$. They determine $F$ on a subspace $V$ of dimension $d$. Let $r=\operatorname{rank}(F|_V)$. Treat this evidence as fixed side information and pay for its retention.

After seeing a fresh $X$, at most $b$ bits depending on it may cross the delay, including changes of weights, timing and external records. The command side receives no other cue-dependent signal before a mismatch apart from the prescribed flags. Independent backgrounds and timing coins can be fixed for the count. On a path without mismatch every flag is zero. The action label of the private letter is fixed in this comparison. The following is the optimal probability of avoiding all mismatches conditional on the earlier evidence, averaging over the remaining law uncertainty:

\[
 \boxed{
 s(d,r,b)=
 2^{d-N}\min(1,2^{b-r})+(1-2^{d-N})2^{-n}.
 }
\]

Within $V$, $FX$ is uniform on $2^r$ possible words. Follow the hypothetical path with all flags zero. The reader can emit at most $2^b$ different words, even if it would change its decisions after a failure. Correctly indexing any $2^b$ of the words, or all if fewer, attains the first term. Outside $V$, the value at any given new input remains uniform on $n$ bits even given the input and previous evidence. Each zero-flag path is a single guess there. A list of guesses offers no benefit when the writer cannot tell which one is correct. This gives the second term. Sufficient implementation space for the fixed reader and a streamable linear projection is assumed. In the linear case accumulate the selected coordinates by XOR as the cue arrives and release the raw cue through a free outlet. Reserve enough outlets and a clock for this acquisition phase.

The state bottleneck depends on $r$. The missing evidence depends on $d$. Raw input width alone determines neither. With the full law available a rank-one response to a million input combinations can require just one live bit across this cut. The circuit for computing it can still be expensive.

**Which experiment is useful?** Let $a=2^{d-N}$ and offer one safe new measurement at a selectable $x\notin V$ before the next challenge, with $d<N$. Its response lies in the old output span with probability $2^{r-n}$, otherwise it raises the rank by one. Substituting the two new ranks gives the gross expected increase in no-mismatch probability

\[
 \Delta_{\rm probe}(b)=
 \begin{cases}
 a(1-2^{-n}) & b\ge r+1,\\
 a(2^b-1)2^{-n} & b\le r .
 \end{cases}
\]

A repeated noiseless measurement inside $V$ gains zero. At $b=r$ an extra register by itself gains zero. The extra value of the new register **in combination** with the independent measurement is $a(1-2^{r-n})$. In this family every independent new direction has the same gross value. Prefer the least costly accessible one when all other effects agree. If no safe independent measurement is reachable, the result supplies no procedure for learning it. No-mismatch probability is not automatically a bit score. Translate to the actual delivery contract before comparing costs.

**Numerical separation.** Take $N=n=8$, $d=7$, $r=b=3$, with $k\ge B+10$. Consider the following alternatives before learning the last independent response.

| Added resources | Expected probability of avoiding every mismatch |
|---|---:|
| Neither | $257/512=50.1953125\%$ |
| One live bit only | $257/512=50.1953125\%$ |
| One independent measurement only | $33/64=51.5625\%$ |
| Both together | $1=100\%$ |

The last row uses the learned map and at most four live cue bits. On the measurement-only branch, with probability $31/32$ the new rank is four and the old register admits just half the required words. Its certified rate on that branch is at most $1-h_2(1/2+2^{-11})$. With probability $1/32$ the rank remains three. If the final latch is perfect and the only rivals are input-independent, the joint edit can deliver one full certified bit. An admitted copy mechanism indistinguishable from the latch removes that conclusion. These are exact properties of the stipulated finite family, not physical rollout percentages.

**Which budget was held fixed?** The calculation above grants retention of the measured response as side information and varies the live cue register. [Reserving capacity before a probe](RESERVING_CAPACITY.md) puts the new association and its live index into a common finite register. At eleven joint bits in this example, the best fixed split achieves $51.5625\%$, while a response-dependent prefix assignment reaches $75.78125\%$ with adequate disposal. The additional live bit in the original comparison assumes the full eight-bit response is already retained.

### Leaving a protected corner

With a common per-slot traffic budget, suppose every local policy, conditional on being live at slot $t$, earns at most $b_c$ certified bits and loses access before the next slot with probability at least $\delta_t$. Require permanent loss over this horizon. Suppose an outward policy takes $\tau$ slots to prepare, is live at $\tau$ with probability at least $\sigma$, then earns at least $b_e$ per live slot with conditional loss probability at most $\eta_t$. Let $K$ include all incremental costs relative to the local comparison in common units, with nonnegative earning during preparation or any deficit already charged. A sufficient strict separation is

\[
 \sigma b_e \sum_{t=\tau}^{H-1}\prod_{j=\tau}^{t-1}(1-\eta_j)-K
 >
 b_c \sum_{t=0}^{H-1}\prod_{j=0}^{t-1}(1-\delta_j).
\]

The empty product is one. Iterate the conditional survival bounds and sum. No independence across slots is needed. The test is exact for constant-rate mechanisms attaining these bounds with no preparation earnings. With a one-bit local channel, hazard $1/4$, a two-slot outward preparation and safe one-bit service thereafter, even a stationary hazard suffices. With $K=0$ the first strict win is $H=6$. A one-bit extra bill moves the crossing to $H=7$. At $H=5$ the local alternative wins. The bath must cover the actual horizon.

A shock hitting only the wallpaper, an unavoidable shock that disables every option equally, or a sealed corner with unlimited renewal need not favor expansion. Persistent growth would require successive reachable and affordable improvements. The finite substrate imposes a ceiling.

## 7. Handoff and checks

The decisive comparison for a growing controller crosses independent information acquisition with one extra live bit. Hold the delayed reader, commands, deadline, camera and discharge budget fixed. Charge the early measurement, full rule description and every failed start. Independently vary the rank of the required responses and the span of earlier experiments. A successful joint edit should approach the predicted interaction under the stated family. Check that the recovery disappears when the new measurement lies in the old span, and test whether a pre-existing interpreter with the same live bit already suffices. No truth label, exposure flag or intervention bit can be fed to a decoder before its promised deadline.

Finite rational checks covered 6,075 binary combinations of censored rows and priors, 8,000 three-message zero tests, and 3,051 small linear-map, evidence and width cases including 435 next-measurement comparisons. In the binary check enumerate all row masses in eighths and priors $1/4,1/2,3/4$. Minimize over completed binary rows on that grid and compare with the score using the optimal completed likelihood ratios and the smaller factor on failure. For three messages enumerate triples of subprobability rows on the three-letter grid of thirds and test for a common completion. For $1\le N,n\le3$, enumerate every linear map and group by its first $d$ columns. For each binary live width from zero to $n$, compare every output menu of size $\min(2^b,2^n)$ and the best assignment given the actual cue. Marginalize the unknown columns before choosing a word.

The standard action-to-sensor capacity is [empowerment](https://arxiv.org/abs/1310.1863). The column maximum connects to [operational leakage](https://arxiv.org/abs/1807.07878). Log-optimal testing has a general [reverse information projection](https://arxiv.org/abs/2402.18810) theory. The question here is which portion of a controllable effect remains guaranteed under arbitrary lost receipts and explicit carrier rivals, and when a delayed act of protection forces a joint experiment and memory edit. No claim of literature priority is implied.
