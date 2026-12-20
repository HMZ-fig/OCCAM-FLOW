# What transfers when the actuator changes?

A camera can respond to every command in the right order while the intended body stays still. A law predicts the order. A binding says where that law acts today. Authority says which use of this binding has earned its cost. The distinction is operational even when all three are implemented by the same small program.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Prior generated probes](SYNTHESIS.md) · [Live results](../results/instruction/TRANSFER.md)

## 1. What can be identified?

I gives a finite port law $W_e^h(dz\mid {\rm do}(u))$ on a continuing history $h$ in environment $e$. Here $u$ may be a causal packet policy, with the same horizon and observation convention on both sides. II restricts the observer to its core and port. Its reversible realization must account for the old records, random assignments and dumps. III compares the costs of implementable edits, including new state, messages, probes and their consequences. None of these statements supplies an object label, a task price, a clock, a decoder or a decomposition.

**H1 (transfer class).** On a declared set of packets there is a common stochastic response kernel $L(dy\mid x,a)$. A current binding $b$ encodes the accessible history and command into $(x,a)$ and translates a response into the port alphabet through $D_b$. Write $T_bL=D_b L(\cdot\mid b(h,u))$. The discrepancy budget of this representation is $\rho$. Replacing the current history with an earlier episode's history is disallowed.

**Identifiability.** Change internal alphabets by bijections $R,S$ of inputs and outputs. Replacing $b$ by $Rb$, $L$ by $SLR^{-1}$ and $D_b$ by $D_b S^{-1}$ leaves every port prediction unchanged. Even the physical carrier can be ambiguous. Put a second finite apparatus behind the cut that implements the same response tree on all affordable words, with its intended body disconnected. Finite histories can be retained as auxiliary registers on this horizon. A logical transition storing the old state is injective on the initialized domain and extends to a permutation by pairing unused inputs and outputs. Induct on the transcript length, coupling private coins identically. Both apparatuses induce the same law of every transcript and stopping decision. If their correct permissions differ, the two error probabilities sum to one. No richer internal memory fixes this observational equivalence.

**Corollary (source replacement).** Freeze the target, random tape, search initialization and all state except the proposed source program. If two programs choose identical next packets and stops on every reachable common prefix, the full target paths agree by induction. A faster algorithm that also changes access search cannot by that comparison identify positive value of its learned law. With a fixed table, identical paths in a sample are evidence of this ambiguity on that sample. A smaller comparator gap requires a task family where the optimal responses actually vary.

**Value of a source law.** Let $C$ be the accessible context including the proposed carrier and search initialization. Let $R$ be the source law message. On a finite comparison, let $Y=(Y_a)_a$ denote potential payoffs in $[0,1]$ of the same feasible downstream policies. A joint potential-outcome coupling is an extra assumption. Define $U_a(c,r)=\mathbb E[Y_a\mid c,r]$. Under this assumption, the gross value of reading the message before choosing is

$$
0\le V_R=\mathbb E_{C,R}\max_a U_a(C,R)
 -\mathbb E_C\max_a\mathbb E[U_a(C,R)\mid C]
\le \sqrt{\tfrac{\ln 2}{2}I(R;Y\mid C)}
\le \sqrt{\tfrac{\ln 2}{2}H(R\mid C)} .
$$

The first inequality follows by choosing a common maximizer without the message. For the upper bound take the informed maximizer and subtract its value under the conditional marginal. Its payoff gap is at most conditional TV. Average, apply Pinsker in bits and Jensen. The value is zero exactly when, almost surely in the context, some common policy maximizes the conditional payoff for every supported message. Indeed, the regret of a best common policy is nonnegative pointwise and has expectation $V_R$. Thus even a highly variable source table need not be worth sending. Charge message and discovery costs separately.

The primary schedule, cuts and proposal are constant on the 32 observed source fits. Their empirical entropy is zero. This argument excludes the varying comparison table and ray. It says nothing about a new source population. To test positive law transfer, hold the binding information fixed and exhibit two supported laws whose optimal policies have no common maximizer. Score a source-conditioned choice against the best common policy and a target-only probe, charging all three for information acquired.

## 2. A useful law can outlive a revoked binding

**H2 (delivery contract).** A use of length $H$ has measured payoff in $[0,1]$ on the declared output. A physical payoff requires an additional independently tested link to that output. Suppose on the unchanged binding class the maximum TV errors for the representation, replacing the true law with its estimate, and replacing the binding with its estimate are $\rho,\ell,b$ respectively. If applicable, let $d$ bound the chance of invalidation during use. These are conditional assumptions and do not follow from a log account.

For a frozen packet policy $u$, insert $T_bL$ and $T_b\widehat L$ between $W$ and $T_{\hat b}\widehat L$. The triangle inequality and contraction through a common decoder bound the error in expected payoff by

$$
\epsilon_H \le \min(1,\rho+\ell+b+d).
$$

Here $b$ in the sum denotes the binding error budget. The invalidation term follows by coupling to the unchanged process until the first break. A uniform bound over feasible choices implies regret at most $2\epsilon_H$ for a maximizing policy by adding and subtracting its predicted value and that of the comparator. A single average error gives no such post-selection guarantee. A binding change can increase $b$ or $d$ while leaving $\ell$ unchanged.

**H3 (priced action).** Relative to abstaining, a valid use pays $g>0$, an invalid use costs $l>0$ and execution costs $c\ge0$ in common units. For calibrated joint validity $p$ the sign of $p(g+l)-l-c$ decides permission, with ties deferred. A lower bound suffices for a conservative grant. If a reversible use limits $l$, its threshold can be lower. Four and sixteen evidence bits do not by themselves measure either probability. For a probe $q$ with outcome $z$, the one-step decision value is

$$
V(q)=\mathbb E_z \max_a U(a\mid h,q,z)-\max_a U(a\mid h)-c_q .
$$

Use the actual post-probe history, including lost access. If two hypotheses induce the same probe output law and the probe cannot improve subsequent opportunities, its decision value is nonpositive. For finite hypotheses with different optimal actions, a ranking reversal under an affordable experiment is a reason to test. The implementation below tests a separation without assuming calibrated utilities.

## 3. An intervention inside an existing word

The standing experiment tries a lower reach and then a higher one. Both a real contact and a display of running peaks can fire in exactly that order. Spending more trials on the same order can make the wrong explanation arbitrarily confident. Keep the final reach and total commanded advance fixed. Move only the internal split.

$$
r_1=r+\delta(1+J/2),\qquad r_2=r+2\delta,\qquad
J\in\{-1,1\},\qquad
X=J\,{\rm sign}(N_1-N_2).
$$

$N_1$ counts changed RGB addresses on the first lower pulse, using the preparation if present. $N_2$ counts them on the higher pulse. A repeat of the lower pulse never replaces its first reading. All trials, including silences and ties, enter the split experiment. Only previous data determine whether to probe. The fourth private draw in the existing schedule supplies $J$.

**H4 (testable null).** Conditional on the past and other assignments, the pair of sizes is independent of a fresh fair $J$. Then $\mathbb E[X\mid\mathcal F_{\rm past}]=0$. More generally the following remains conservative for nonpositive conditional mean. The product

$$
 E_n=\prod_{t\le n}(1+X_t/2)=3^{n_+}2^{-n_+-n_-}
$$

is a nonnegative supermartingale starting at one. Stop at the first crossing or the finite horizon. Its expectation is at most one, so the crossing probability at 64 is at most $1/64$. A union bound over at most four binding or refit attempts gives $1/16$. The test spends no additional command packets per tested word. It can change future contact, audit length, and physical damage. The adaptive arm restores equal splits immediately after crossing. It skips the destructive bypass only for this specific challenger. Failure to cross triggers a paid bypass if the other checks survive.

**Power prediction.** If expected changed area is locally proportional to the incremental reach and the sign is correct with probability $p$ conditional on a non-tie, expected log growth per non-tie is $p\log_2 3-1$. Positive mean area alone is insufficient. Growth requires $p>1/\log_2 3$. A display that draws a larger change when the first stroke is stronger can pass. A real body with occlusion or quantization can fail. An adversary with sensor-level access to the command can invalidate H4. The test cannot certify physical identity.

The separate order bet uses the conditional hit null $p_t\le3/4$ on predictably funded trials. Let $h,m$ be hits and misses. Its exact mixture is

$$
 E^{\rm order}_{h,m}=\frac{\sum_{k=97,99,\ldots,127} k^h(128-k)^m}{16\,96^h32^m}.
$$

Every factor has conditional expectation at most one under that null. For transfer the barrier is $4\cdot2^{16}$ per fresh attempt, giving a family bound $2^{-16}$ under the null. The original screen and pooled comparator keep one $2^{16}$ account. Its conclusion is about the funded optical sequence, including any changes of direction. It does not certify a common binding. The numerical budgets for order and split cannot be added as independent evidence. The private randomization assumption is idealized in seeded simulation.

[Testing whether one old rule persists](LAW_PERSISTENCE.md) extends the source replacement test to two paid interactions. It gives a calibrated comparison, an allowance for changes of carrier and an exact limit on distinguishing a new response from rapid switching.

## 4. What changes in the controller?

* Store a proposed order law separately from the current ray, scale and recent response support. Preserve a usable law across an access failure. Reset transfer evidence after changing binding or refitting the table. Finite search uses at most three ray searches and one refit.
* After optical crossing, challenge the current footprint with transverse actions, idle returns and a retracted sweep. For unresolved split evidence, make a symmetric detour, then query the interior and charge any recentering. A negative interior result can mean that the detour itself moved the body. The bounded command alphabet does not implement the ideal free path by assumption.
* Grant at most 48 uses. Two silent service words stop the guarded variants. This is a finite lease. Continuous background prediction, a sandbox with priced rollback, persistent multi-chart recall, group identification and autonomous motif synthesis remain open. No claim of an indefinitely safe action follows from finite approval.

The current audit uses an address-free RGB-letter cycle and address-wise sign reversal in the original A2 history, and local response tests on B2. Fixed-amplitude noise, general camera motion and observation gauges beyond the declared transforms require new tests. No universal whiteness or invariance is assumed.

## 5. Can a source discover a transferable rule without object labels?

**Question.** A fixed table reproduced the physical endpoints in the [source replacement comparison](../results/instruction/TRANSFER.md#does-the-internal-score-measure-transfer). Which test can exclude *every* target-only reader on its stated interface? A late request can force many independent relations to survive the cut. There is a second, stricter question. Can the reader tell when using the transferred answer would amount to guessing?

### A law from variation across encounters

**I.** Let $n$ be the number of distinguishable command addresses. An encounter permits a set $S$ of reads. Each commanded address returns one bit. Assume the responses in encounter $e$ are restrictions of
\[
                 Y_e=f\oplus N_e,\qquad N_e\sim{\rm Unif}(N),
\]
where $f$ is fixed, and $N$ is an unknown binary subspace of changes of carrier. The masks are fresh conditional on the past. No address has an object label. A schedule of reads in one encounter must not change its other responses. This is a falsifiable restriction on physical coupling. One realization moves a clock along a finite tape of independent masks and stores issued commands reversibly. It never restores an earlier state. The learner needs aligned command identities and valid observation windows.

**II.** A panel is one allowed set of addresses within an encounter. Let $\mathcal B$ be the source panels. Given the response supports on these panels, take differences of replies *within each panel across encounters*. They span the projected nuisance space. Find its orthogonal complement, extend each relation by zeros off the panel, and keep its observed parity. The complete learned linear information is
\[
 H_{\mathcal B}=\sum_{S\in\mathcal B}
    \{h\in N^\perp:\operatorname{supp}(h)\subseteq S\},
 \qquad h\longmapsto h^\top f \pmod 2 .
\]
Adding two relations cancels shared addresses. This can answer a panel never measured as a unit. For a held panel $T$ with one missing address and indicator $t\in H_{\mathcal B}$, XOR the other answers with the stored parity to recover the missing answer.

**Sharp boundary.** A uniform affine distribution is specified by its constant parities and their values. Hence the displayed information determines every allowed panel law. Conversely the same panel laws imply the same information. Even with unknown $N$, the alternate nuisance space $H_{\mathcal B}^\perp$ has exactly the same projected laws on all source panels. A proposed additional invariant outside $H_{\mathcal B}$ cannot be certified over this unrestricted family. For known $N$ and arbitrary $f$, offsets differing by an element of $H_{\mathcal B}^\perp$ also remain indistinguishable. If subsets are chosen adaptively within an encounter require that every completed path fits an allowed panel. Matching full panel laws then matches each path by restricting to its read prefix. Fresh masks extend indistinguishability to the whole adaptive tape.

This is the [older relative-sign argument](../../Meta/FINDINGS.md#when-does-a-stored-sign-become-a-shared-rule) with higher-order dependencies. Under independent uniform changes every false single parity is fair. Freeze a basis computed on discovery windows and challenge it on fresh occurrences as in [the trace test](SHARED_MEMORY.md#5-can-the-actor-measure-this-order-on-one-tape). A lack of changes during discovery does not establish a fixed law.

**III.** Suppose the side reads of every late request are jointly uniform and independent of the offset, with the requested address determined by those reads and the panel parity. For known binding, the exact number of shared bits for all these requests is the rank of their panel indicators when all offsets are possible. A basis attains it. Different parity lists must be distinguished because every side reading remains possible for both. Charge the binding, code, temporary storage, source visits and refits separately. If there are several informative side relations, this simple rank argument need not hold.

### Three bits for prediction and eight for permission

Consider eight anonymized addresses. A hidden permutation assigns them once to the points of the three-dimensional binary cube. In each encounter the carrier adds a fresh uniform affine function of the point. The persistent $f$ can be **any** eight-bit table. The source is allowed all four-address panels containing one distinguished reference address. Future service uses only panels of four **excluding** the reference. The panel and the address to be completed are revealed after transfer. Read the other three in one fresh encounter and commit one command bit $u$. A physical return $u\oplus Y_e(j)$ of zero delivers the requested response. Nobody receives the hidden permutation, mask or offset. Past target feedback on the same law would be a further source and is excluded from the first-use test.

1. **What can be learned?** Each triple is affinely independent, so its answers are uniform even given $f$. No number of fresh three-read encounters teaches this law. A quadruple has constant parity precisely when its four points form a plane. Otherwise the four answers are jointly uniform. In this dimension the affine mask space is self-orthogonal by even intersections of planes, and its dimension four makes it equal to its orthogonal complement. The seven planes through the reference span this space. The seven complementary planes avoid the reference and span a three-dimensional space. To see both counts put the reference at zero. The plane indicators through it are $1+a^\top x$ and the complements are $a^\top x$ for the seven nonzero $a$.
2. **What actually transfers?** Each of the 35 late panels is equally likely. On seven of them the learned relations give the correct answer always, on the other 28 a fair guess is optimal even with the complete law. The maximum hit rate is $(7+28/2)/35=60\%$. Every target-only procedure achieves at most $50\%$ for a uniform unknown offset, even if it knows the geometry. This follows by flipping the unseen offset entry. A fixed law, an independently resampled source, or a signal carrying only binding has the same limitation. The ten-point gain is a gross first-use effect at equal target access. It does not cover source acquisition.
3. **Why three bits suffice without the layout.** On the complementary planes the stored parity is a linear function of $a$. It equals $a^\top z$ for one cube point $z$. The writer finds the unique *address* whose membership in the seven panels agrees with all seven bits. Send just that address. For **any** late panel XOR its membership with the three measured replies. Even though the reader has no idea which panels are valid, this attains $60\%$. Less than three bits cannot preserve all eight distinct answer profiles even on one layout. With a paid known layout, a single preselected valid panel needs just one bit. Requiring a late choice among valid panels gives best hit counts $28,37,44,56$ out of 56 uniform profile-question pairs for zero through three bits, including nonlinear codes.
4. **Why every optimal three-bit predictor has zero certifiable coverage.** Require a grant only when the fourth reply is determined. For any layout the eight profiles use disjoint messages in an optimal reader, since the same three side bits can arise with every profile. With eight messages every message must therefore occur in every layout. Each late panel is invalid in some layout. Conditional on that layout every triple is possible and the fourth answer is fair. No combination of the message, panel and three replies permits a zero-error grant. This also applies with public coins by conditioning on any optimal coin realization in the finite experiment.
5. **What the other five bits buy.** To grant on *all and only* the determined panels and answer them, the writer must distinguish the seven-panel set as well as the eight answer profiles. The $8!$ permutations give 30 distinct sets. Indeed preserving all planes after aligning the origin forces preservation of every sum $x+y$ by the plane through $0,x,y$. The affine symmetry group has size $8\cdot7\cdot6\cdot4=1344$. Every triple still has full support. Thus there are $30\cdot8=240$ distinguishable records, and $\lceil\log_2 240\rceil=8$ bits are necessary and sufficient. Send a layout index and the address. This is a fixed-width result for this particular grant condition. Neither zero-error prediction on all panels nor a universal five-bit safety surcharge follows.

The distinction matters for self-improvement. A rule that judges memory by hit rate alone can delete every bit needed to distinguish reliable actions from guesses at **zero** loss on its own metric. Permission has to be protected as an additional observable obligation. Its price must be compared with the cost of testing again or abstaining.

### When accuracy hides a growing cost of permission

For $n=2^m$ anonymous addresses, $m\ge3$, keep the same affine changes, arbitrary offset and four-address protocol. Distinguish these costs for a *single* late question.

| Addresses | Maximum average hit rate | Minimum prediction bits, bounds if unequal | Exact bits including permission |
|---:|---:|---:|---:|
| 8 | 60.0000% | 3 | 8 |
| 16 | 53.8462% | 10 to 14 | 36 |
| 32 | 51.7241% | 25 to 30 | 115 |
| 64 | 50.8197% | 56 to 62 | 312 |

**Derivation.** Every triple has a unique plane completion, possibly the excluded reference. Exactly $(n-4)(n-1)(n-2)/24$ planes avoid the reference. Among all $\binom{n-1}{4}$ late panels their fraction is $1/(n-3)$. Uniform testing of a uniform hidden offset gives maximum accuracy $1/2+1/[2(n-3)]$. In particular, even the best transfer effect can disappear in the average as the number of addresses grows.

The source planes span all checks orthogonal to the affine functions. A table vanishing on their parity checks satisfies $f(0)+f(x)+f(y)+f(x+y)=0$ and is affine. The late planes alone have rank $h=n-m-2$ on the $n-1$ remaining addresses. Indeed if a table passes all late checks, for each nonzero $a$ the difference $f(x+a)+f(x)$ is constant wherever both endpoints avoid zero. Two distinct such pairs form a late plane. By choosing $x,x+a,x+a+b$ all nonzero, these constants add under composition. Thus the table is the restriction of an affine function. The converse is immediate. Prediction requires at least $h$ bits for any fixed layout. Sending any compatible representative on the remaining addresses modulo a common flip costs at most $n-2$ bits and suffices without a layout.

The list of late planes identifies the affine geometry. A triple of distinct nonzero addresses is missing its fourth point exactly when it adds to zero. This reconstructs addition given the reference. Consequently the exact joint width is

\[
 \boxed{h+\left\lceil\log_2\frac{n!}
              {n\prod_{i=0}^{m-1}(n-2^i)}\right\rceil.}
\]

The numerator counts labelings, the denominator selects an origin and an ordered linearly independent basis. The quotient counts distinct permission lists. The bound follows by the same full-support argument as for eight addresses. This width grows as $n\log_2 n$ to leading order, while the maximum gain in accuracy shrinks as $1/(2n)$. The affine evaluation algebra is classical [Reed–Muller structure](https://arxiv.org/abs/2002.03317). Arbitrary offsets, unknown address permutations, a late request and the permission requirement define the transfer problem here.

### Which experiment should come next?

For eight addresses, compare **distinct panels selected** first. An ideal query reveals whether a proposed anchor panel has constant parity and returns the parity if it does. The actor knows the family of possible layouts but receives no layout ID. We require exact recovery of the permission list and all seven answers. The unrestricted support method above needs no such family to discover relations. The family speeds up the search.

A fixed list needs at least 20 panels. On each layout the seven valid source indicators have rank four. To determine the three late directions, four independent source checks are necessary. Each individual source check has a reference bit, so any span of three containing one such check has reference-free dimension at most two. Each anchor panel is valid on six of the 30 layouts. Counting incidences gives $4\cdot30/6=20$.

**The exact adaptive worst case is eleven.** For a surviving layout set $C$, query $i$ separates $C_i$ where the check holds from $C\setminus C_i$ where it fails. Count only the misses for the moment. The minimum worst number is
\[
 D(C)=\min_{i:\,\varnothing\ne C_i\ne C}
     \max\{D(C_i),1+D(C\setminus C_i)\},\qquad D(\{j\})=0 .
\]
On the all-zero offset branch every hit returns zero, so no algorithm can rely on its value to separate layouts in the worst case. Every genuine split that hits adds an independent check. Otherwise all surviving layouts would imply it. Identify the layout, then fill the basis to four hits. Thus the total optimum is $4+D(C_{\rm all})$. The [exhaustive decision check](../checks/transfer_scope.py) rejects a budget of six misses and constructs a tree with seven. Its only size pruning is $|C|\le1+6d$ with $d$ misses left, by following the miss branch, which can remove at most six candidates per step. The 20 bound concerns preselected panels. It does not price fresh masks, computation or physical disturbance.

**Finite measurements.** On a panel, reject constancy as soon as a parity differs from the first. Otherwise accept after $L$ fresh encounters. A true relation passes always. A false one passes with probability $p=2^{1-L}$ and costs $3-2p$ encounters on average. Under the model the probability of leaving the true decision path is at most $1-(1-p)^7$. If a premise thought certain fails, withhold the code. A previously accepted false hit can still survive as a wrong code. Evaluate the complete decision tree with these branch probabilities to separate that event from refusal.

| $L$ | Mean four-read encounters | Worst wrong code | Worst refusal |
|---:|---:|---:|---:|
| 3 | 16.4931 | 0.275589 | 0.697815 |
| 7 | 37.4752 | 0.015633 | 0.089453 |
| 11 | 54.3982 | 0.000977 | 0.005842 |

Means weight layouts equally, maxima are evaluated separately over layouts. In five seeded checks at $L=11$ over all 480 layout and offset classes per seed, the mean was $54.335\pm0.141$ encounters per class (sample SD across seeds 42–46). The numbers of withheld codes were $1,0,2,0,5$ and there were no observed wrong codes. This leaves 56 valid panels unserved across 2,400 classes. The positive exact risk above takes precedence over an observed zero.

**Replay and boundaries.** Run `python -I -B checks/transfer_scope.py` in the JEPA directory. Full-support checks use all projected responses, separately from the finite encounter sampler. The code checks 307 affine worlds on four ports under seven menus, 30 layouts of eight ports, all 4,140 partitions of the eight late profiles, and the plane ranks through 64 addresses. The three-bit decoder scored 645,120 of 1,075,200 equally weighted completions. Of these 215,040 were fully predictable and 860,160 were unresolved. No layout index or affine coordinate enters the support discovery routine. The restricted adaptive tree is compiled from all possible layouts and follows only observed parities. The support and code checks are finite mathematics. They supply neither RGB address discovery nor evidence for stable physical bindings. Disturbance within a panel, a repeated offset that leaks through layout or seed, and changes beyond the fitted variation family require new tests.
