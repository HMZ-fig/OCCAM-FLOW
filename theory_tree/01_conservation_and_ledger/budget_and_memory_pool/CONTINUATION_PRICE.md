# Which distinctions can still change a later decision?

**Result.** On a nested read interface, retain the marginal prices of being ready for each possible next precision. Their cumulative differences give the largest disagreement in the value of **any common continuation**. A concrete suffix attains it. Separately, one signed reply is enough to run a growth rule without estimating how long the current relation will last. The latter has a worst-case guarantee and lost to simpler rules on the [RGB records](../results/pb_gcfa/online/PRICES.md).

The [previous account](PROSPECTIVE_KERNEL.md#which-interval-buys-the-edit) asks how much deployment remains after an audition. The [retirement argument](RETIRED.md) protects an old score even after the program is gone. Here the benchmark can itself change its program at every step. We bound a comparison on every prefix without predicting the duration of a regime.

## From three axioms to a testable interface

* **I.** The agent chooses a read before the next reply. Fix a coupled stream of commands and reactions common to the alternatives. Each alternative gets its own answer. An ordinary trial can reveal a direction of error. If an edit changes the physical command law, establish a new coupling or [charge the missing outcomes](INTERVENTION.md#when-the-edit-changes-the-physical-path).
* **II.** At the cut only a paid record persists. Width $b$ can be chosen when the current cue is present. Increasing it later cannot recover an old discarded bit. A separate auditor holding an array of alternatives has separate costs.
* **III.** Count each scored error, acquisition and occupied bit on the same trajectory. Starting at $b_0=0$, the comparison for $b_t\in\{0,\ldots,B\}$ is
\[
 C_T=\sum_{t=1}^T [L_t(b_t)+K(b_t-b_{t-1})_+],\qquad
 L_t(b)=e_t(b)+\rho b.
\]
$K>0$ includes the cost of making an extra bit available. Release is free under this convention. The tariffs are external comparison assumptions. The axioms alone fix neither their magnitudes nor the response law.

**Extra hypothesis for the reader.** Predict a repeat of the previous sign when the retained prefix matches, and a flip otherwise. Bit indices start at one, least significant first. Let $d$ be the first differing bit, $B+1$ on equality. Let $f$ indicate an actual sign flip and $J$ the physical eligibility signal in the [whole-path coupling](PROBE.md#how-to-compare-readers-on-one-entire-trajectory). The error is
\[
 e_t(b)=J\,\mathbf1\{\mathbf1\{b<d\}=f\}.
\]
When the signs differ, a mistaken reader knows all narrower readers would fail. When they agree, a mistaken reader knows all wider ones would fail. The switch can occur inside an unannounced segment. No recurrence or independent lifetime is assumed. Both types of errors can occur on the same trajectory.

## A complete test of future value

Use the [work function](https://www.tau.ac.il/~nivb/download/mts-alt10.pdf#page=4) of an informed comparator. $V_t(y)$ is the least past bill with width $y$ prepared for the next request, including the extra acquisition but no next rent. The prefix-optimal bill is $V_t(0)$. The recursion is
\[
 V_0(y)=Ky,\qquad V_t(y)=\min_b[V_{t-1}(b)+L_t(b)+K(y-b)_+].
\]
Each profile is nondecreasing with increments $p_i=V(i)-V(i-1)\in[0,K]$. A forward minimum of $V+L-Kb$ and a reverse minimum of $V+L$ implement the update in linear time. Normalize by subtracting $V(0)$ when only additional costs matter.

**Theorem.** Take two pasts with prepared costs $V,V'$. For any common future stream, the difference between their final optimal bills has magnitude at most $\|V-V'\|_\infty$. If $\rho B<1$ and all digit demands below are possible, this bound is attained. For bills **in addition to the past** the exact distance is therefore
\[
 \boxed{\max_{0\le y\le B}\left|\sum_{i=1}^y(p_i-p'_i)\right|.}
\]
Equality of normalized profiles is necessary and sufficient for preserving every such future cost. The result concerns the optimal cost, with ties allowed. It does not identify the same optimal plan or a unique physical state.

**Proof and separating experiment.** A common min-plus update cannot increase sup distance. To expose entry $y>0$ ask for the first difference at digit $y$ with $f=J=1$ on
\[
 n_y=\left\lceil Ky/(1-\rho y)\right\rceil
\]
successive comparisons. Starting at $y$ costs $V(y)+n_y\rho y$. Any path ever reaching $y$ or higher has paid at least $V(y)$ in entry and activation charges, with per-step operating cost at least $\rho y$ even while below $y$. A path never reaching $y$ costs at least $V(0)+n_y$, sufficient by construction. The empty suffix exposes $y=0$. Thus choosing a maximizing entry realizes the gap. On an abstract cue port, alternate two fingerprints differing at that bit and flip the sign. On a physical port the relevant controllability needs its own test. A restricted interface or short bath retains the upper bound.

**What is the minimum memory?** With zero rent and positive integer $K$, every one of $(K+1)^B$ vectors of integer marginal prices is reachable on the abstract interface. Start from all $K$. A unit demand for digit $i$ replaces $V(y)$ for $y<i$ by $\min(V(y)+1,V(i))$ and leaves higher values unchanged. As long as $p_i>0$ this decrements only $p_i$. Spend exactly $K-p_i$ such demands at each digit, padding with zero-cost neutral trials to equal length. Any two resulting vectors have distinct future incremental bills by the theorem. An exact online value reporter with a write-only past tally needs and can use $\lceil B\log_2(K+1)\rceil$ retained bits for the vector, excluding code, temporary work and the sensor. This is a lower bound for answering arbitrary future **valuation** questions. A controller can act without keeping this table.

## Missing bits and a choice that can already be ruled out

Retain at each comparison just $(b,J,f,d_{\rm seen})$, with $d_{\rm seen}=0$ on a projected match. A mismatch specifies all widths' losses. On a match at $b$, the first differing index is between $b+1$ and $B+1$. When $f=1$ the favorable completion sets $d=b+1$ and the unfavorable completion sets $d=B+1$. Reverse these choices for $f=0$. Both choices are valid when $b=B$.

These are simultaneous extrema for every width. Monotonicity of the recursion gives two profiles $V^-,V^+$. Both extrema occur for readers whose widths depend only on the stated receipts and fixed coins. On the unrestricted cue alphabet take successive XOR increments zero or the one indicated bit. On the measured alphabet missing the all-ones word, choose an initial offset avoiding that word on each exposure. Fewer than $2^B$ exposures exclude fewer offsets than exist. The compressed record excludes the literal tags and any physical restrictions on cue sequences. A physical subset can only narrow the interval.

Consequently $V^-(0)=V^+(0)$ prices the present comparison even if some other entries differ. The largest absolute uncertainty after any common suffix equals $\max_y(V^+(y)-V^-(y))$ on the rich interface. If a fixed issued program has known bill $C$ and a dynamic competitor must pay additional selector cost $S$, then **$V^-(0)+S>C$ rules out the entire competitor family on this tape**, even granting it future knowledge. Unknown future receipts can reverse the decision. A shorter encoding of the selector changes the premise. The [recorded test](../results/pb_gcfa/online/PRICES.md#what-the-removed-bits-could-still-change) also compares to a restriction allowing only increases.


## One signed reply can govern growth

For a width $x$ pay $K$ to expand a bit. After delivery send upward mass one on an eligible error with a true flip, downward mass one on an eligible error with a true repeat, and downward mass $\rho x$ for rent. Suppress unavailable directions. Divide each mass by $K$ to obtain disjoint move probabilities. Otherwise hold. Assume $K\ge1+\rho B$. This law needs the current width and a private draw. No running estimate of the remaining lifetime appears.

**Theorem.** On every exogenous sequence of any fixed length, expected service errors, rent and expansions together cost at most **three times** the best fully informed width trajectory. This includes the after-service decision on the last trial. Shared initialization is excluded. The online trajectory starts at zero. The informed competitor can pay to start anywhere. Extra metadata not common to the competitors must be added separately. A stopping decision depending on the private draws cannot be justified by conditioning on the resulting tape.

**Proof on a rooted tree of edits.** This proof also distinguishes changing the read from introducing a new branch. Let a tree edge have outward cost $a$, inward cost $b$, with $a\ge b\ge0$ and $D=a+b>0$. Write $c_{xz}$ for the cost in the direction used. At current program $x$ let the observed reaction assign nonnegative amounts $m_e$ to incident directions. Assume
\[
 \sum_e m_e\le L(x),\quad \sum_e m_e/D_e\le1,\qquad
 L(x)-m_{e(x,y)}\le L(y)\quad(y\ne x),
\]
where $e(x,y)$ is the first edge toward $y$. The last inequality needs a justified relation between alternatives. A receipt allowing two incompatible perfect corrections on different branches violates it. The width reader satisfies it because each paid component that points away from $y$ must be paid at $y$ too.

Move on edge $e$ with probability $m_e/D_e$. Set $\Phi(x,y)$ to the sum of $D_e+c_{uv}$ along the path from $x$ to $y$. A move toward $y$ costs $-D_e$ after including the potential change. A move elsewhere costs $2D_e$. With $m_{e(x,x)}=0$ the conditional total is
\[
 L(x)+2\sum_e m_e-3m_{e(x,y)}\le3L(y).
\]
When the comparator moves, the potential increases by at most the directed path price in $\Phi$. Its outward and inward traversals of an edge cost at most $2a+b$ and $a+2b$ in this bound. Together a round trip costs $3(a+b)$, and an unmatched outward traversal costs at most $3a$. Both start at the root. Sum, telescope and discard the nonnegative terminal potential. Future outputs across branches must be specified on the common tape. A movement changing which evidence is available must be paid or represented in the state.

**A sharp deterministic boundary.** At $K=1,\rho=0$ the chain rule is deterministic. Even on one edge an adversary can demand the other width at each step by choosing $d=1$ and the appropriate sign relation. For a deterministic online rule the tape can be fixed in advance. On $n$ trials with $m$ expansions the bill is $n+m$. The better constant comparator pays at most $n/2+1$ and the path always choosing the opposite width pays at most $m+1$. Thus the online bill is at least three times the optimum minus three. This lower bound does not address randomized rules against an oblivious adversary.

### When should the agent pay for a probe?

The signed-reply assumption can be tested at a given state. On a finite menu of hidden situations $\theta$, suppose a legal diagnostic $q$ costs $d_q$ and supplies a known reply channel $P_\theta(o\mid q)$ after service. It leaves the common process intact. Choose a lottery $u_q$ over tests including silence. Choose nonnegative joint masses $v_{qoe}$ with $\sum_e v_{qoe}\le u_q$ for every reply. Conditional on $q,o$ move on edge $e$ with probability $v_{qoe}/u_q$ when $u_q>0$. Set $p_{\theta e}=\sum_{q,o} P_\theta(o\mid q)v_{qoe}$. The exact one-step test for the displayed potential is linear in these choices,
\[
 L_\theta(x)+\sum_q u_q d_q+2\sum_e D_e p_{\theta e}
 -3D_{e(x,y)}p_{\theta,e(x,y)}\le3L_\theta(y)
 \quad\text{for every }\theta,y .
\]
Set the last term to zero for $x=y$. Minimize the expected diagnostic fee subject to this test. Infeasibility rules out this local proof. Other memory and potentials may help.

For a symmetric star with crossing cost $c$ in either direction, suppose an observed failure costs one and exactly one arm would have served for free. Silence cannot point to two different possible correct arms while meeting the factor three test. Even a perfect test with positive fee violates it. To see what a new budget buys, set the potential to $\alpha c$ per edge. Suppose a permutation-symmetric probe costs $d$, has accuracy $a$ conditional on moving to its recommendation, and the move is made with probability $p$. With a uniform prior over correct arms for symmetrization, assume the best recommendation is the received arm and confidence is the same at every output. For the correct arm and for staying the two requirements reduce to
\[
 1+d\le pc[\alpha(2a-1)-1],\qquad
 1+d+pc(1+\alpha)\le\alpha .
\]
The latter also covers wrong comparator arms. Thus $a>1/2$ is needed and the smallest local factor for this protocol is
\[
 \max\left\{1+d+\frac{2+d}{2a-1},\quad
       \frac{1+(1+d)/c}{2a-1}\right\}.
\]
Compare only attainable probes. This prices confusion, acquisition and actuation jointly. It cannot identify a missing response channel from the tape.

## A bit that can cancel a deletion

The [second replay](PROBE.md#paying-for-a-change-before-learning-the-lifetime) tries faster expansion and slower deletion. Grow by one on an eligible false match, clearing a flag. On an eligible false mismatch cast a downward vote. On a correct or unscored answer cast one with probability $\rho x$, unless $x>0$ and the eligible correct answer would have failed at $x-1$, in which case clear the flag. Each second vote deletes one bit and clears the flag. At the top a false match clears the flag and stays. A witness uses the last digit already in the retained tag. Rent is charged regardless of the vote.

For $\rho B\le1$, $K\ge1$, write $s=1+\rho B$, $a=K+1$, and $z\in\{0,1\}$ for the pending vote. The potential
\[
 \Psi(x,z,y)=
 \begin{cases}
 a(y-x+z/2)& y\ge x,\\
 2s(x-y)-s z& y<x
 \end{cases}
\]
gives factor $K+4s$ for the common width costs. For $y<x$ a downward vote reduces potential by $s$ even when deleting. Its expected reduction pays the operating bill on ordinary rent and overprecision. A contrary witness can cost at most $s+\rho B$ and forces a comparator error. Expansion or a blocked false match forces an error there too and costs at most $K+4s$ including the potential. For $y\ge x$ a downward vote increases potential by $a/2$ and the comparator pays the corresponding operating cost. A successful expansion toward $y$ recovers at least $a$. At $y=x$ expansion adds at most $2s$ in potential and the comparator also fails. The blocked case cannot improve at higher width. Comparator increments cost at most $a$ upward and $2s$ downward in potential. Since it starts at zero, $(a+2s)/K\le K+4s$ suffices. The extra flag is priced separately. This weaker guarantee makes the empirical comparison essential.

## Scope and checks

The informed work function and competitive comparison come from online algorithms. [Albers and Quedenfeld](https://arxiv.org/abs/1807.05112) analyze discrete capacity with convex operating costs. A numerical factor of three alone establishes no novelty. Our questions concern the information left by a **chosen** prefix read, post-action direction, and how much of an optimum remains identifiable after deleting evidence. The result needs a justified service relation, a fixed comparison currency and a legitimate common sequence. It cannot decide an arbitrary change of physics or of the scoring rule.

[Independent checks](../checks/price_contract.py) cover 1,966,080 local integer inequalities, all coin values along a short changing sequence, 1,024 exhaustive small cost comparisons, 400 receipt classes, all 99 marginal vectors for three levels and $K=1,2,3$ at zero rent, and 1,920 forcing continuations. These checks concern the chain. The general tree and probe results are derivations. Codex assisted with the analysis and checks.
