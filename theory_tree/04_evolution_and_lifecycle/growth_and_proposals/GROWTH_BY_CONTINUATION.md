# What should grow after a reaction?

**Propose a complete change of behaviour.** Name a future choice that the current controller cannot make well. Work backwards to the smallest distinction that would change that choice, then to a feasible experiment that could supply it in time. The experiment may be an ordinary action. Retain the distinction only through its last useful read. Test a shared program against doing this locally each time.

There is one object to compare, a causal procedure from the current cut to the last affected request. This note gives an exact binary rule, a certificate for excluding entire families of procedures, and a case in which every proper subset of the required continuations loses. The results are conditional design rules. They do not assert that a finite agent can find every useful program.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Earlier binary choice identity](../../Meta/FINDINGS.md#which-bits-pay-for-a-better-action) · [Law and binding](LAW_BINDING_AUTHORITY.md) · [Persistence test](LAW_PERSISTENCE.md)

**Design in one line.** For the same service window choose the feasible complete procedure maximizing

\[
 \underbrace{\mathbb E[\text{protected return}-\text{running cost}]}_{\text{includes the experimental path}}
 -\underbrace{\mathbb E[\text{actual directive length}]}_{\text{includes writing and reusing decisions}}
 -\underbrace{\text{fixed edit cost}}_{\text{includes shared dependencies once}} .
\]

For an admissible incumbent a change needs a strict improvement. If the incumbent fails a hard obligation, first compare feasible repairs. An empty feasible set requires a named missing capability. Compressing by refusing all service cannot pass the same contract.

## 1. What the three axioms leave to specify

* **I, port.** An experiment $q$ is a legal causal word or procedure. Its result $y$ is the accessible history at the next decision. It changes the starting point of every later operation. Include a no-extra-probe option that reuses the available history.
* **II, cut.** Draw the cut between the writer that saw $y$ and the future reader. Specify what both already know. Here the reader knows preceding directives and the public contract. Any extra information it uses must cross the cut. Count coordinates, shared weights, clocks, private coins, delayed messages and the space to release or export old records. A different cut can have a different optimum.
* **III, comparison.** Enforce feasibility and protected services first. Compare a candidate with staying on a common service and time interval. Pay for a new executable description once, including dependencies. Charge any actual changes of binding, recovery and erased records. Stay on ties.

**Additional assumptions.** A finite horizon, finite menus, and a bounded common score in bits are specified. A service may be the ability to convey a later private message under a fixed external decoding test. A log prediction comparison needs the same observation contract. Their numbers cannot be added merely because both use bits. Let $R$ denote the agreed net return before the separately priced directive stream and fixed edit charge $K$. Any price for delay or disturbance is part of the contract. A hard constraint is tested directly. No learned reward signal is required.

A directive is the message that selects a continuation at the declared cut. It may call an existing action, keep a local state, invoke a stored rule, or commission a new reader. The sole physical action still exits through the root. A stored rule and the code that invokes it are different expenses. Do not also charge the same directive as an external action if it is fully recoverable from the first code. Compare equivalent internal representations at equal access and lifetime.

We first use an ideal prefix price averaged over comparable opportunities. It gives the entropy of the directive conditional on the reader's public information. A literal one-shot register may cost more. The entropy is no measure of available memory or physical erasure. Restrict to a single public cell below, or condition on that information throughout.

For a subject without a named goal, [certified control](CERTIFIED_EMPOWERMENT.md) supplies an optional service. Its realized observations can price a continuation without revealing any desired object or location. Exposure, receiver access and failure handling must be specified independently of the draft.

## 2. One binary fork

Let $A,B$ be two complete legal continuations after $q$. Let $d_q(y)$ be the conditional expected return of $B$ minus that of $A$, including all later effects, subsequent releases and local operating charges. Let $a_q$ be the expected net return of issuing $q$ and always using $A$, relative to the incumbent. Thus even an informative probe starts in debt if it damages the carrier. If the writer selects $B$ on a set $S$ of receipts, its directive has frequency $p=P_q(S)$. The best incremental value of the fork is

\[
\boxed{
 G(q,A,B)=a_q-K+
 \max_{S}\left\{\mathbb E_q[{\bf1}_S d_q]-h_2(P_q(S))\right\}.}
\]

$K$ is fixed for the given candidate. Compare simpler unconditional controllers at their own prices too. For receipt-dependent scope, charge those differences inside $d_q$. The formula is exact for the stated service and ideal directive price when the writer can implement the indicated predicate. Otherwise it is an upper bound before testing feasibility.

**Derivation and synthesis.** For a prior call probability $u$, the two lengths are $-\log_2(1-u)$ and $-\log_2 u$. Averaging them and optimizing gives $h_2(p)$. Maximize first over the branch chosen on each receipt, then over $u$. The same value inside the braces is

\[
 \max_{0\le u\le1}
 \mathbb E_q\log_2\max\{1-u,\ u\,2^{d_q(y)}\}.
\]

The maximizing writer needs only a comparison. In a nonconstant optimum one may choose

\[
 B\quad\text{when}\quad d_q(y)>\log_2[(1-u)/u].
\]

The endpoints give the two constant programs. At an optimum the prior can be chosen equal to the induced call frequency. Ties can be assigned to a single side by maximizing at fixed prior and then refitting that prior. Thus sorting the action differences and testing prefixes suffices even under unequal receipt probabilities. This is an existence statement for the optimal predicate. Its approximation, learning and execution have costs. The rule does not assume a simulator, access to both counterfactuals on a trial or a bank of object labels.

**A distinction can be too rare to keep.** Suppose $B$ earns four bits more on one receipt of probability $1/16$ and loses four otherwise. Free addressing would gain $1/4$ bit. The ideal flag costs $h_2(1/16)=0.337290$ bits. With $a_q=K=0$ the best single-use controller stays. If the same bit remains valid across two identical calls and each difference is earned again, its net value becomes $0.162710$ bits. A one-shot physical flag costing one bit instead needs five calls for a strict gain. These thresholds apply to a setup in which only the first write is needed.

More generally, for a fixed proposed predicate of frequency $p>0$, expected advantage $g>0$ per selected use, and $n$ protected uses of that **same** decision, a sufficient and exact condition for this particular edit is

\[
 n p g > h_2(p)+K-a_q .
\]

If the carrier can fail, replace $npg$ by the sum of signed, survival-dependent advantages, including the loss incurred before revocation. Repeated observations of the same bit earn no new predictive credit. Separate later services can earn new delivery credit.

**Consequences for growth.** An old bit that already reaches the reader at the right time has zero added directive price. A fresh response that must outlive its frame needs a paid channel. Across visits a reusable law must compete with the full history-dependent program already affordable, including a persistent register, interpolation or a direct lookup. A gain from shared compilation can be time or width saved at the same behaviour. For a claim of expanded behaviour, the old alternatives must actually fail. An intrinsic distinction between a parameter and a persistent state is impossible at equal read, write and reuse costs.

## 3. A common recursion over many cuts

A one-bit test with a frozen downstream policy can miss a needed change later. Consider a finite tree alternating choices of directives and replies from the world. The controller sees its actual past $h$. A blind code sees just the directive prefix $v$. Take a fixed finite set of legal full directive words, pad early stops, and require this word menu to be legal on the relevant reply branches. If availability depends on an uncharged private cue, the following whole-tree calculation cannot silently use it. Terminal outcomes have bounded score $R$. Coding and implementation are separated below.

Put a prior mass $\mu(w)$ on each complete directive word $w$. It prices the string. It does not commit the subject to drawing the string before receiving feedback. With nonnegative masses define $Z_\mu$ from the leaves toward the root.

| Location | Deterministic choice | Information relaxation |
|---|---|---|
| Complete path with directive word $w$ | $\mu(w)2^R$ | $\mu(w)2^R$ |
| Reply $y$ after a real action | $\prod_y Z_y^{P(y\mid h,{\rm do}(a))}$ | Same |
| Choice with history $h$ available | $\max_a Z_a$ | $\sum_a Z_a$ |

Omit zero-probability replies. A positive-probability zero factor makes the product zero. Observation before the first directive is also a reply node. With normalized mass the two optimum scores are

\[
 J_{\max}=\log_2\max_{\mu} Z^\mathrm{max}_\mu(\mathrm{root}),
 \qquad
 J_+=\log_2\max_{\mu} Z^+_\mu(\mathrm{root}).
\]

**Why the two operations differ.** With fixed mass a deterministic writer maximizes expected $R+\log_2\mu(W)$. A choice takes the best conditional value. A physical reply averages the log value with the actual intervention probabilities. Exponentiating gives exactly the left column. Optimizing the common prior gives $\max_\pi\{\mathbb E_\pi R-H_\pi(W)\}$ over deterministic full-history policies. The prior is shared across histories with the same directive prefix. Allowing a separate prior for each hidden camera history would make the memory price disappear. For exact instantaneous codes restrict $\mu$ to products of conditional Kraft masses at the public prefixes. Unused mass is permitted. Literal register and complete controller costs still apply.

For the right column allow stochastic choice and add the conditional entropy of each choice given the complete preceding history. At a choice with child log values $l_a$, maximizing $\sum p_a l_a+H(p)$ gives $\log_2\sum 2^{l_a}$ by nonnegativity of KL. The choice probabilities are proportional to the child values $Z_a$. Optimizing the prior gives

\[
 J_+=\max_\pi\left\{\mathbb E_\pi R-
 \sum_t I_\pi(Y_{\le t};D_t\mid D_{<t})\right\}.
\]

Here $Y_{\le t}$ includes all private inputs seen before directive $D_t$ under the declared causal timing. Expand $H(W)$ by the chain rule and subtract the conditional entropies just added. This uses the [existing directed information accounting](../../Meta/FINDINGS.md#how-much-sensory-feedback-reached-the-outside). It is an optimistic relaxation of the deterministic price. It does not grant an actual refund for local randomness. Unrestricted history in either column can exceed the executable state budget. For a shared finite circuit, test the proposed lower bound by executing the circuit at its true price.

Averaging $Z$ arithmetically at a reply would overweight lucky outcomes. Using a maximum there would let the subject choose the reaction. The geometric mean follows from the expected log objective and causal order.

## 4. A certificate that sees dormant branches

The relaxed recursion has a useful property. A weighted geometric mean is concave and homogeneous of degree one on the nonnegative orthant. For example it is the infimum of $\sum_i p_i s_i x_i$ over $s_i>0$ with $\sum_i p_i\log s_i=0$, by the arithmetic-geometric mean inequality with equality at equal products $s_i x_i$ for positive $x_i$. Monotonicity and composition with addition give concavity and the same homogeneity of $Z^+_\mu$ in all leaf masses. Maximization is over a simplex.

**Test the first missing directive together with everything it enables.** Let $\mu$ optimize the old relaxed menu, extended by zeros to an enlarged menu. Let $P_*$ be the old policy that chooses in proportion to $Z^+$ at each active decision. At a public prefix $v$ of positive mass consider a child $b$ of zero mass. Include previously available children of zero mass, since a new continuation can change their value. Let $\nu$ be any normalized distribution on the allowed full suffixes through $b$, common to all private histories at $v$. Write

* $Z(h)$ for the old value at this choice computed with the global mass $\mu$,
* $W_\nu(h,b)$ for the value of the proposed child with unit total mass, computed by the same relaxed recursion including the immediate reaction and all later choices.

The conditional prior at $v$ gives old value $Z(h)/\mu(v)$. Define

\[
 r_\nu(h,b)=\frac{W_\nu(h,b)}{Z(h)/\mu(v)},\qquad
 \rho=\max\left\{1,\ \max_{v,b}\ \max_\nu
       \mathbb E_*[r_\nu(h,b)\mid v]\right\}.
\]

**Theorem.** For nested finite menus with unchanged scores on old paths and no change in fixed charges, the relaxed optimum increases strictly if and only if $\rho>1$. Moreover,

\[
 0\le J_+^{\rm enlarged}-J_+^{\rm old}\le\log_2\rho .
\]

For any one child and a conditional mass share $0\le\eta<1$, a lower bound on the relaxed increase is

\[
 \mu(v)\,\mathbb E_*[\log_2(1-\eta+\eta r_\nu(h,b))\mid v].
\]

**Proof.** At a supported leaf $w$, differentiating the root value with respect to its mass gives $Z(\mathrm{root})P_*(W=w)/\mu(w)$. Indeed at an addition the derivative with respect to a child is one. At a geometric mean the derivative is the parent times the reply probability divided by the child. Multiplying along the path leaves the intervening choice probabilities, then summing over private histories gives the formula. All supported derivatives are equal at the simplex optimum. Their mass-weighted sum is the root value by homogeneity. Thus $P_*(W=w)=\mu(w)$ and $P_*(v)=\mu(v)$.

For a zero child do not differentiate its possibly singular descendants separately. Give its whole proposed subtree mass $t$. Its exact child value is $tW_\nu(h,b)$ by homogeneity. At the active parent the derivative of the root with respect to $Z(h)$ is $Z(\mathrm{root})P_*(h)/Z(h)$ by the same chain calculation. Summing over histories at prefix $v$ gives derivative divided by old root value equal to $\mathbb E_*[r_\nu\mid v]$.

Every new distribution decomposes into masses on supported words and groups indexed by their first unsupported edge. At the active nodes directional derivatives add. Normalize each unsupported group into its own suffix distribution. Toward any new distribution the root derivative divided by the old root value is therefore a convex average of these scores and ones, minus one. Concavity bounds the entire increase in root value by that derivative. Taking logarithms proves the upper bound. A score greater than one gives a positive direction by shifting some prior mass from the old distribution. For the lower bound, keep the old policy before $v$ and its prior probability of reaching $v$. At $v$ mix the conditional priors with weights $1-\eta,\eta$ and reoptimize the downstream policy at this fixed prior. The log gain at the choice is exactly the displayed logarithm. Optimizing the rest of the tree cannot reduce the result. This proves both claims.

**How to use the certificate.** For an actual incumbent with certified score $L$, a mandatory incremental edit charge $K$, and a valid bound on every omitted subtree, the candidate is uneconomic whenever

\[
 J_+^{\rm old}-L+\log_2\rho\le K.
\]

Use identical accounting for old overhead in $L$ and the two relaxed scores. The gap $J_+^{\rm old}-L$ matters. A saturated relaxed menu can still admit a useful implementation that closes this gap. In the other direction, $\rho>1$ justifies a draft in the relaxation. It cannot by itself install a physical branch. Searching a sample of suffixes gives a lower bound on $\rho$. Only an upper bound over the entire declared class licenses rejection of that class.

A useful check is the rare binary example above. The relaxed directional score of the alternative to staying is $\mathbb E2^d=271/256>1$. The actual one-use deterministic gate has zero optimal gain. This separates proposing a branch from paying for it.

### A worked certificate below an active prefix

An initial fair observation chooses a coordinate $x=0,1$. The old writer can send $P$ or $Q$. After either, it sees a fresh fair bit and chooses a reply. The terminal multipliers $2^R$ for correct and incorrect replies are $4$ and $1$, multiplied by the corresponding coordinate of $(4,1)$ after $P$ or $(1,4)$ after $Q$. At the relaxed optimum each old subtree splits its mass equally by symmetry. Its unit-mass vector before the first choice is therefore $P=(10,5/2)$ or $Q=(5/2,10)$. The old optimum uses half of each, giving $O=(25/4,25/4)$ and root value $\sqrt{O_0O_1}=25/4$.

Only after $P$, allow a third operation instead of the old reply. It samples a further fair bit. After that, matching the further bit has multiplier $4$ and missing it has multiplier $1/4$, both multiplied by the corresponding coordinate of $(4,2)$. One fixed reply has geometric multiplier one. Both replies together, with equal mass, have multiplier $17/8$. Thus the new branch alone has vector $(4,2)$ for either singleton and $B=(17/2,17/4)$ for the pair.

At the active prefix $P$, the conditional probabilities of $x$ are $4/5,1/5$. The singleton score is $12/25$. The pair score is $(4/5)B_0/P_0+(1/5)B_1/P_1=51/50$. The certificate permits at most $\log_2(51/50)=0.02857$ extra bits. In fact the new optimum mixes $365/552$ on $B$ with the remaining mass on $Q$. Its vector is $(595/92,595/96)$. For this vector $V$, the directional ratios $\tfrac12\sum_x A_x/V_x$ are one for $A=B,Q$ and strictly below one for $A=P$. Concavity proves optimality. The gain is $\tfrac12\log_2(14161/13800)=0.01863$ bits. Testing singleton replies would have missed it. An unavoidable extra bill of $0.03$ bits over the same interval would already rule out a net improvement over the old relaxed optimum.

## 5. No fixed number of continuations suffices

Let $k=2^b$ with $b\ge1$. Staying earns zero. One preparation costs $c=b+2-1/k$ units and exposes a uniform symbol $y$ on the camera side of a cut. At the deadline the other side must choose one of $k$ responses. A matching response opens a later channel worth $r=2b+2$ bits. All other responses leave the channel unavailable. For instance, the channel can deliver a fresh $r$-bit private message after the match. The price of the preparation is stipulated. A finite reversible implementation can record the old address and gate result outside the controller through this finite test. No copy of $y$ is available for free after the cut.

Suppose only $m$ distinct continuation responses can be produced. For suffix weights $p_j$, each covered symbol contributes $\log_2(1+(2^r-1)p_j)$ and each uncovered symbol contributes zero. Concavity gives uniform weights as the best relaxed choice. Its net score conditional on the preparation is

\[
 L_m=\frac{m}{k}\log_2\left(1+\frac{2^r-1}{m}\right)-c .
\]

It increases with $m$ by inclusion. Even $L_{k-1}<0$. To see this, expand $kL_{k-1}$ as

\[
 -(b+1)+(k-1)\log_2\frac{k}{k-1}
 +(k-1)\log_2\left(1+\frac{k-2}{4k^2}\right)
 < -(b+1)+\frac{5}{4\ln 2}<0 .
\]

Thus every proper response subset loses even under the relaxed price. With all $k$ responses, a deterministic writer sends the symbol in exactly $b$ bits, yielding $r-c-b=1/k>0$. Any extra fixed edit costs must fit inside this surplus or be amortized by repeated uses. For $k=4$, every three-response draft loses, while a two-bit copy followed by the matching action earns $1/4$ bit per use.

The conclusion concerns distinct executable outcomes. A single shared copy instruction can implement all $k$ responses. No library of $k$ separately stored objects or branches is required. Testing only individual additions at the first missing edge, or setting a constant upper limit on the number of different answers an admissible draft may express, can miss the entire benefit. A bounded physical horizon still limits which examples fit.

## 6. What to do on a continuing tape

**Generate from a disagreement.** Start from a future call on which two executable continuations differ. Look for a writer that separates the histories where the preferred continuation changes. Try the current register, a recomputation from the paid history, an ordinary service action with an informative return, then a dedicated probe. This is a search order. It confers no preference in the final comparison. A dedicated probe can be cheaper than recovering a long history.

**Compare whole procedures.** Freeze the writer, read time, service, decoder and release rule before scoring them. The derivation uses conditional expectations. A single trajectory supplies only the issued action and outcome. The [prospective comparison on one record](../../Meta/FINDINGS.md#what-can-one-continuous-record-certify-about-a-repair) applies to randomized complete procedures with positive coverage. If the only difference is the interpretation of a private uniform request by a permutation, the [shared physical experiment](../../Meta/FINDINGS.md#can-the-same-update-restore-a-capability-and-grow-a-better-rule) can remove redundant trials. An unknown response kernel makes an unrestricted global certificate unavailable. Report the measured comparison and its domain.

**Pay for the actual calls.** For a finite block of $N$ binary directives with $m$ calls, a shared code can transmit the count and the rank within that count at cost at most $\lceil\log_2(N+1)\rceil+\lceil\log_2{N\choose m}\rceil$. That is a block code with delay. For a causal probability assignment use $(m_t+1)/(t+2)$ after $m_t$ calls in $t$ opportunities. Its ideal sequence length is exactly $\log_2(N+1)+\log_2{N\choose m}$ by multiplication. A reader needing immediate physical messages must still pay the actual instantaneous cost. For example a nonconstant binary message with no shared side channel needs one bit per immediate use under a single-symbol prefix code.

**Promote by deletion tests.** First remove the new observation, then the retained bit across the delay, then the shared edit while keeping the best affordable state-only reader. Repeat each test on eligible fresh starts with matched budgets. Record interactions between deletions. An indispensable bundle need not have any useful isolated part. Keep the representation that meets the service contract at the lowest verified total price.

**Direct handoff.** Register one comparison in which a binary cue costs the same to read but the number of remaining calls varies. Require the first command, reachable menu and observable prefix to match across alternatives. Compare a stateless controller, a paid latch, an affordable old interpreter with the latch and a newly compiled reader. Predict the switch in retention from measured conditional differences before releasing later outcomes. Include a regime in which the carrier changes during the delay. [The persistence allowance](LAW_PERSISTENCE.md#3-how-far-does-the-conclusion-survive-drift) then changes the payable advantage. The strongest falsification is a well-calibrated sign and price model predicting positive net value while the held-out, completely charged procedure loses.

**One prospective acceptance test.** At disjoint eligible starts draw a private fair sign $S_i$ choosing the entire draft on $+1$ and the incumbent on $-1$. Both must be legal, including their recovery paths. Let $Y_i\in[0,L]$ be the realized common net score after the actual running and directive costs, shifted by a common constant if needed. Hold the one-time edit bill out. Then $Z_i=2S_i(Y_i-L/2)$ has conditional mean equal to the difference in expected scores at that start and lies in $[-L,L]$. For a predeclared draft of risk weight $w$ the one-sided conditional Hoeffding bound and a union bound give the following lower bound for the sum of the conditional advantages simultaneously in $n$.

\[
 \sum_{i=1}^n Z_i-L\sqrt{2n\ln\!\frac{n(n+1)}{\alpha w}} .
\]

The total error probability is at most $\alpha$ across drafts when the weights sum to at most one. The bound uses $\sum_{n\ge1}1/[n(n+1)]=1$. Compare it with the full incremental bill appropriate to that block. Counts and costs start only after registration. Charge discovery separately. A positive result concerns the visited starts. Extending it to a future block requires a stability or transport assumption, and the same bit of predictive evidence cannot then be claimed again. When the probe itself risks an irreversible violation, this randomized comparison is unavailable.

### Finite arithmetic checks

For five receipts of weights $(1,2,3,4,5)$ and gaps in $\{-4,-1,0,1,4\}$, the sorted thresholds attained the maximum in all 3,125 tables against all 100,000 binary encoders counted with their tables. For a selected subset of total weight $m$, compare the integers $m^m(15-m)^{15-m}2^{60+\sum_{i\in S}w_i d_i}$ with $0^0=1$. This removes common factors and logarithm rounding. The active-prefix example also passed the 561 three-way mass mixtures on the grid of denominator 32. For $b=1,\ldots,8$, all 502 proper subset sizes passed the integer inequality $(m+2^r-1)^m<m^m2^{kc}$. Direct enumeration of all maps at $k=2,4$ agreed on the sign of every restricted optimum. These are mathematical cross-checks. No trained model or environment performance is inferred.

## Relation to existing results

The entropy benchmark has prior foundations. [Caplin, Dean and Leahy](https://academic.oup.com/restud/article/86/3/1061/5060717) characterize optimal consideration under Shannon costs. [Steiner, Stewart and Matějka](https://doi.org/10.3982/ECTA13636) study sequential costly information and optimal defaults. [Tanaka, Sandberg and Skoglund](https://arxiv.org/abs/1708.09096) optimize transfer-entropy-regularized control. The exponential choice formula alone is not a novelty claim. The questions addressed here are how to price the entire first unused subtree when actions alter the next observation, how many continuations must be proposed together, and when an information-based proposal fails a literal implementation price. No priority claim is made.
