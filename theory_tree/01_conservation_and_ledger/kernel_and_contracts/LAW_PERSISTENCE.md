# Does one old rule persist across two interactions?

**Question for the next model.** A controller improves after interpolating two stored response curves. Did it encounter an intermediate law, or does it still face one of the old laws and lack the bit naming it? A single response distribution can be identical in these cases. Under specified calibration, one transient comparison bit tests persistence on a continuous path. The test can also say when this distinction is impossible.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Prior test of the whole action menu](../../Meta/FINDINGS.md#can-every-action-fit-separately-while-the-old-model-fails) · [Source replacement and authority](LAW_BINDING_AUTHORITY.md)

## The claim and its boundary

I fixes a causal port. A procedure can issue several commands, receive replies and adapt, but the next command cannot depend on an unseen world label. II makes everything that crosses a time cut chargeable, including a private seed, retained replies and the contents of a changed weight. III compares feasible programs on the same obligations and charges for edits. None implies a stationary world, correct calibration, a particular utility or even two relevant laws.

Choose a future operation with two possible continuations. Label each viable old explanation by the sign $s_i\in\{-1,+1\}$ of the better continuation under a common criterion. For example, try to deliver a fresh private bit at a later deadline and compare two preparations by the probability that a fixed external reader recovers it. A goal-image contract is another choice. Ties need no distinction for this comparison. Include admissible changes of binding, local state and old refits in the family. If all signs agree, identifying this sign cannot improve this choice. A claim about one pair of continuations requires a separate comparison against the entire old action menu.

The new question starts where a test of the one-use response hull can have zero power. A *single* old explanation must account for both readings if it is to persist. The stronger premise is testable only when the current port can still be read after the first action.

## 1. Which experiment is worth issuing?

At a given accessible prefix, procedure $q$ gives a finite receipt $z$ with conditional law $P_i^q$ under old explanation $i$. Its cost $c_q$ includes any recovery. A receipt may be a short sequence of innovations in RGB. The index $i$ is a hypothesis evaluated by a predictor, never an input from the simulator.

**Calibration hypothesis.** There is a legal randomized procedure and a signed read $X$ with $|X|\le B$ and $\mathbb E_i X=s_i$ for every old explanation. The equality includes the fresh choice of procedure. It must hold at the histories where the read is used. A reused training residual is insufficient evidence for this hypothesis.

For a finite menu the smallest common bound under expected cost $C$ is the following linear program. Hard path constraints must already be satisfied by every procedure in the menu.

\[
\begin{aligned}
 B_*=\min_{g,t}\quad &\sum_q t_q\\
 \text{subject to}\quad
 &\sum_{q,z}P_i^q(z)g_{qz}=s_i\quad(\text{all }i),\\
 &-t_q\le g_{qz}\le t_q,\qquad \sum_q(c_q-C)t_q\le0 .
\end{aligned}
\]

**Proof.** A procedure distribution $\pi$ and bounded read give $g_{qz}=\pi_q X(q,z)$ and $t_q=B\pi_q$. Conversely set $B=\sum_q t_q$, choose with probability $t_q/B$ and return $B g_{qz}/t_q$ on positive rows. The equations give the required means and the last constraint pays for the search. Necessarily $B\ge1$. With no cost constraint feasibility is exactly membership of the sign vector in the span of the experiment columns. A singular family can still identify the particular distinction needed for action. For an infeasible one-step menu, consider longer legal procedures or a different sensor before growing memory.

**Operational interpretation.** Privately round to a sign $R$ with $P(R=1\mid X)=(1+X/B)/2$. The probability that $R=s_i$ is exactly $(1+1/B)/2$ for every $i$. Conversely a sign reader with the same accuracy $p>1/2$ for every $i$ yields $X=R/(2p-1)$. Thus minimizing $B$ maximizes common equalized accuracy. This is a specific criterion. Different error prices or unequal attainable accuracies can favor a different experiment. With a hard deadline, compare against using an ordinary service stroke as the experiment.

## 2. A persistence test with one transient sign

Use disjoint pairs of reads. Let $\mathcal F$ be the record before the pair and $\mathcal H$ the full experimental history between reads, including $X_1$ and any rounding coins even if the controller has discarded them. The second command can adapt to the retained part of the first return. Fix the two bounds $B_1,B_2$ before starting. A common $B_2$ must cover all reached branches. The second calibration is conditional on $\mathcal H$, including any private information that influences the second procedure.

* **Persistent old class.** One latent sign $S=\pm1$ lasts through the pair. Require $\mathbb E[X_1\mid\mathcal F,S]=S$ and $\mathbb E[X_2\mid\mathcal H,S]=S$. The sign can change arbitrarily between pairs.
* **Intermediate response.** Replace $S$ in both calibration equations by a scalar $\theta\in[-1,1]$ fixed for the pair. This is a premise about two conditional means, stronger than agreement of marginal averages.

**Pair identity.** In the second model, conditioning also on $\theta$,

\[
\mathbb E[X_1X_2\mid\mathcal F,\theta]
=\mathbb E[X_1\mathbb E[X_2\mid\mathcal H,\theta]\mid\mathcal F,\theta]
=\theta^2.
\]

Consequently $1-X_1X_2$ has mean zero for any mixture of persistent old classes and mean $1-\theta^2$ for an intermediate response. The proof needs neither a reset nor independent frames. It uses the same calibrated meaning at two different physical histories. In particular an unconditional mean of zero at the second read does not suffice.

Round each read independently with fresh private randomness as above. Only the first sign needs to survive for this comparison. Write $D={\bf1}\{R_1\ne R_2\}$ and $K=B_1B_2$. Conditional calibration after the first rounding gives

\[
\boxed{\quad
P_{\rm old}(D=1\mid\mathcal F)=\frac{1-1/K}{2},\qquad
P_\theta(D=1\mid\mathcal F,\theta)=\frac{1-\theta^2/K}{2}.
\quad}
\]

The same argument conditions on $R_1$ in the history, so adaptive later commands remain legal. One bit refers only to the comparison across the cut. The predictors, binding record, coins, clock, subsequent evidence register and memory release still have costs. A system already retaining the first return can use the unrounded product.

**When exactly one bit matters.** With equally likely persistent signs and two identical noisy binary sensors, each correct with probability $3/4$ conditional on the sign and independent given it, the two single-read marginals are fair. Compare with independent fair replies. With a fixed second procedure, no side channel and no surviving bit of the first reply, the final reader sees the same law. Retaining the first sign gives $B_1=B_2=2$ and disagreement probabilities $3/8$ and $1/2$. Symmetry makes disagreement sufficient for this simple comparison. Under independent repetitions of these pairs the expected log likelihood gain for the fair alternative is $\tfrac12\log_2(16/15)=0.04655$ bits per pair. Sixteen bits correspond to about 344 pairs at that mean rate. This is neither a sample guarantee nor a universal stopping time.

## 3. How far does the conclusion survive drift?

Let the endpoint signs be $S_1,S_2$. Suppose each conditional mean has absolute error at most $\delta_j$ relative to its current sign, and $P(S_1\ne S_2\mid\mathcal F)\le\rho$. The second error bound conditions on the full past and $S_2$. If the first read can trigger the switch, a valid allowance for the unrounded deficit is

\[
 \mathbb E[1-X_1X_2\mid\mathcal F]\le
 \beta=\delta_1+B_1\delta_2+2B_1\rho .
\]

Indeed $\mathbb E[X_1S_1\mid\mathcal F]\ge1-\delta_1$. Substituting $S_2$ costs at most $2B_1\rho$. Substituting the actual second mean costs at most $B_1\delta_2$. Replacing $X_j$ by $B_j R_j$ gives the same bound for the rounded test. With exact calibration and $\mathbb E[X_1\mid \mathcal F,S_1,S_2]=S_1$ the unrounded deficit is exactly twice the switch probability. Applying this sharper claim to a switch caused by the first response is generally invalid.

For rounded receipts a predictable upper bound is $p_0=\min(1,(1-(1-\beta)/K)/2)$. If $p_0\ge1/2$, this bound provides no separation against the ideal centered alternative. Do not turn more repetitions into a claim of identification. Tighten calibration, shorten the pair, or use a less disruptive action.

For $0<p_0<1/2$, the following factor is valid for any predictable $p_1\in(p_0,1)$.

\[
 L=\left(\frac{p_1}{p_0}\right)^D
 \left(\frac{1-p_1}{1-p_0}\right)^{1-D}.
\]

Its conditional expectation is at most one because the expectation increases linearly with the actual disagreement probability. The product over disjoint pairs is a nonnegative supermartingale starting at one. Stopping at a crossing before a finite horizon bounds the probability of crossing $1/\alpha$ by $\alpha$. A zero upper bound makes a single disagreement contradictory under exact assumptions. Use a separate error allocation when calibrating from data, testing several proposals or restarting. A missing second receipt must be modeled in advance, for example as a separate port symbol. Selecting completed pairs after seeing their first replies can bias this test.

**Which pair earns its cost?** If an independently justified conditional TV error for the fitted receipt law is $e_j$, the corresponding read bias is at most $2B_je_j$ by the range of the read. This bound must hold on the reached histories, including the selected commands. A training mean error cannot replace it. For example with $B_1=B_2=2$ and a common read bias bound $\delta$, the reactive allowance is $3\delta+4\rho$. Crossing one exhausts this certificate against the centered alternative.

For a nominated pair with disagreement forecast $p_*>p_0>0$, the best expected log evidence against the bounded null using only $D$ is $D_2({\rm Bern}(p_*)\Vert{\rm Bern}(p_0))$. Set $p_1=p_*$ above for attainment, allowing a zero factor at the endpoint. For any rival factor $F$ valid under the null, Jensen's inequality gives $\mathbb E_{p_*}\log_2(F/L)\le\log_2\mathbb E_{p_0}F\le0$, with the ratio evaluated on the alternative support. Thus compare this divergence per expected paid cost among affordable pairs, including displacement and lost service under a declared price. This optimizes a one-pair measurement under the nominated forecast. A policy maximizing lifetime service may prefer to leave a fragile carrier untouched.

**A sharp obstruction.** Suppose the intermediate kernel at every reachable history is the same convex combination of the two old kernels with weight $(1+\theta)/2$ on the positive endpoint. An apparatus secretly drawing a fresh endpoint at each use generates exactly that kernel. Induction gives the same law for every adaptive transcript. Its within-pair switch probability is $(1-\theta^2)/2$. If that mechanism is admissible, even infinitely precise port measurements cannot distinguish it from the intermediate kernel. A deficit rejects only the declared persistence and calibration model. An interpolation of two mean curves also need not equal a mixture of their full response laws. Test the single-use hull first.

## 4. When a higher-order response needs a longer experiment

Here is a sharp family for the comparison itself. In each of two windows the port can reveal individual bits of a $d$-bit word. Under persistence, choose a fair parity once and then draw the two words independently conditional on that common parity. Under refresh, draw two independent uniform words. The first experiment can recover a window's sign by multiplying its $d$ signed replies. The comparison needs $2d$ distinct replies in the worst case.

**Proof.** Under persistence the concatenated word is uniform on the even-parity subset of $2d$ bits. Deleting any one coordinate produces the uniform law on the remaining coordinates, exactly as under refresh. Every shorter adaptive transcript is a union of cylinders fixing fewer than $2d$ coordinates, with the same probabilities under both laws. At $2d$ replies the parity comparison never disagrees under persistence and disagrees half the time under refresh. A running XOR suffices across the windows given the schedule. No repeated reading of the same address buys a missing coordinate.

This separates the depth needed to read a law from the depth needed to challenge its persistence. The construction is a worst-case bound on that family. It gives no general doubling law for physical systems.

## 5. What would justify growth?

1. **State.** If the old mechanism remains adequate and a sign changes the best continuation, charge for carrying the sign until the next choice. The hypothesis that the sign is persistent must remain revocable.
2. **Binding.** If admissible relabelings, sensor error or a change of carrier still explain the observations, include them in the old family. A failed calibration system identifies a missing experiment or an unsupported read. It cannot decide which circuit to add.
3. **Shared edit.** Compare against the entire executable old family, including online state, mixtures and interpolation already affordable before the experiment. For example, a four-bit index into fifteen precomputed interpolants can be ordinary state. Reusing that index later can save search without enlarging the response family. A proposed edit must beat old alternatives on future, commonly scored receipts after charging the edit and its retained dependencies. Confirm a separate improvement on fresh choices at matched budgets before granting new authority.

This last distinction follows from a recoding argument. On a finite horizon, a program reading a persistent field of $b$ bits can instead read the same $b$ bits from a preserved state register with the same update schedule, provided access, readout, width and transition costs are allowed. The ports then coincide by induction. An intrinsic distinction between state and parameter is unidentifiable without specifying those costs and lifetimes. The [older state and instruction result](../../Meta/FINDINGS.md#where-can-the-first-new-rule-come-from) applies unchanged.

[Choosing what to grow together](GROWTH_BY_CONTINUATION.md) prices the possible later uses of this distinction, including the case where testing the experiment and new reader separately misses their joint benefit.

## Handoff for architecture and measurement

Use a pair of ordinary service strokes if they support conditional calibration. Compare the best affordable probe with a greedy task stroke under the same physical budget. Freeze the reader, sign convention, error allowance and binding lifetime before scoring. Preserve the unrounded data for the full old-family comparison.

| Mechanism | Prediction under the assumptions | Essential countercheck |
|---|---|---|
| A stable but unidentified endpoint | Mean signed product one even with a balanced prior | Swap endpoint names consistently in both reads |
| An intermediate conditional mean | Product deficit $1-\theta^2$ | Include a controller that selects from the entire precomputed interpolation grid |
| A fresh hidden endpoint at each use | Can exactly match the intermediate response | Permit this null and require abstention when the two kernels coincide |
| A carrier altered by probing | Can create a deficit with perfect endpoint laws | Keep failed, missing and delayed second reads and price recovery |
| One shared edit worth retaining | Later paid choices improve after the local register expires | Compare retained, erased and equally priced state-only alternatives on independent layouts |

Raw RGB calibration is an open empirical condition. In particular, a few examples with one fitted curve, a large change in pixel count or a small self-prediction loss cannot establish the conditional bounds in this note.

## 6. Can a rule expose its own remaining error?

A useful rule can still leave a large, structured error. The following test works before a challenger has been fitted. It needs no second visit to a world state and no supplied noise rate. It concerns one binary service with a specific noise model.

**What is sealed.** By I, issue independent fair action bits $A_t$. In the [masked instruction experiment](../../Meta/FINDINGS.md#can-the-root-learn-a-new-instruction-while-executing-it), one late line is $C_t=A_t\oplus F_t\oplus E_t$. All other lines and their motion evolve independently of the fair assignment and the channel noise. The independent errors have one unknown rate $e\le 1/2$. Before fitting, withhold an even block of $n$ action labels. The entire unlabelled record can still be used to estimate motion, choose features and predict the sealed labels. In particular, the observer need not know which line is $C$.

For the proof, condition on the latent trajectory of the other lines, all motions, the visible tape and the unsealed labels. The change of variables $(A_t,E_t)\mapsto(C_t,E_t)$ preserves the independent fair factor. Thus the sealed errors are still independent with reliability $s=1-2e$. This is stronger than having random actions. An action that also steers later visible frames can disclose the sealed label. A reused random mask or a leaking selector can do the same. In such a system prove the conditional factorization separately or change the experiment.

**Sharp two-moment bound.** For a frozen guess $g_t$ of $A_t$, write $Z_t=(-1)^{g_t\oplus A_t}=D_t(-1)^{E_t}$, where the hidden signs $D_t$ compare the guess to $C_t\oplus F_t$. Average over a uniformly sampled disjoint pair of adjacent times and both orders within that pair. Put $u=|\mathbb E Z|$ and $c=\mathbb E[ZZ']$. Conditional expectations include the independent sealed errors. If the guess can be reversed in polarity, its best accuracy is $(1+u)/2$. The reader given the ideal line and law gets $(1+s)/2$.

The complete interval of reliabilities compatible with just these two moments, allowing any symmetrized latent pair law, is

\[
 [s_*,1],\qquad
 s_*=
 \begin{cases}
 \sqrt{c}, & c\ge u^2,\\
 u+\sqrt{u^2-c}, & c<u^2 .
 \end{cases}
 \qquad
 \boxed{\text{excess error}\ \ge (s_*-u)/2.}
\]

To see sharpness choose the positive polarity. For $s>0$, the required probabilities for $++$, $--$ and disagreement of the latent signs are

\[
 \frac{1+2u/s+c/s^2}{4},\qquad
 \frac{1-2u/s+c/s^2}{4},\qquad
 \frac{1-c/s^2}{2}.
\]

Nonnegativity gives $u\le s$, $2us-s^2\le c\le s^2$. Conversely these masses with an equal split of disagreement and independent noise realize the pair law. At $s=0$ both moments vanish. Sharpness refers to population pair summaries. A fixed finite tape can impose additional integer constraints. The gap to the ideal reader can include a binding error, a missing state or a law error. An implementable repair might be unaffordable.

**Why the second moment matters.** With $u=0.2,c=0.36$, the reader is at least 20 percentage points short even with the best sign. With $u=0.2,c=0.04$ the floor is zero. A perfect reader through a noisy channel and a reader that discards an independent disturbance of suitable bias in a cleaner channel can yield the same entire sign process. Zero is inconclusive. A clean reader with *correlated* errors can also have $c>u^2$. Independent errors at varying rates only imply the weaker $s_{\rm avg}\ge |c|$, since $s_i s_j\le(s_i+s_j)/2$. For example, alternating pairs with reliabilities $(1,1)$ and $(0,0)$ would fool the common-rate test. Require the assumption or weaken the claim.

**Finite alarm.** Declare $M$ possible fits before opening the sealed labels. Each fit must be computable without the labels, including its alignment. They can be computed lazily in a fixed order. For error allowance $\alpha$ set

\[
 r=\sqrt{2\ln(8M/\alpha)/n},\qquad
 [u_L,u_U]=[|\bar Z|-r,|\bar Z|+r]\cap[0,1],
 \qquad c_{L,U}=\overline{ZZ'}\mp\sqrt2\,r .
\]

Conditional on the hidden signs, there are $n$ independent bounded signs and $n/2$ independent pair products. The two-sided bounded-sum inequality and a union bound give simultaneous coverage with probability at least $1-\alpha/2$. The two series need not be independent of each other. A computable lower bound in accuracy units is

\[
 L(g)=\tfrac12\max\left\{0,\sqrt{[c_L]_+}-u_U,
                               \sqrt{[u_L^2-c_U]_+}\right\}.
\]

II charges the sealed labels, the pairing clock and the alternative fits. A stream of residual signs itself needs one pending sign and two counters to compute these statistics. III separates **continue searching** from **replace the rule**. Spend the other half of $\alpha$ on the $J=M(M+1)/2$ possible promotions, counting a fair reference. In counts of successes, require a gain above $\sqrt{n\ln(2J/\alpha)/2}$ over the reference mean $n/2$. Against a previous fit require more than $\sqrt{2d\ln(2J/\alpha)}$ additional hits, where $d$ is the observed number of disagreements between predictions. On those sites the difference is a sign, elsewhere it vanishes. The same inequality proves simultaneous lower comparisons. A promotion can be warranted while $L(g)>0$ still warrants further search. The tested strategy stops on the first promotion with zero floor, or retains the best licensed incumbent at the cap. It abstains without any promotion. This is a budget rule with no guarantee of optimal stopping.

All guarantees here concern conditional means on the sealed tape under the stated service. Fresh execution tests whether a retrospective joint fit remains usable by two separate causal readers. [The moving-port check](../results/instruction/COLD_READS.md) illustrates both a premature promotion and a later repair. A changed future law remains outside this certificate.
