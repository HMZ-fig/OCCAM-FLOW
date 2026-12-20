# When does local state become a shared parameter?

**A role can emerge from the cost of access.** Consider a fact learned at a port. It can stay in several local records, be reconstructed on demand, or enter one record that survives and serves several future decisions. The same bit can occupy any of these positions. With finite update costs the old record acts like one more reader. With a fixed family of binary linear responses, even an arbitrary nonlinear writer faces an exact sequence of thresholds for sharing. A hard limit on shared space can break that sequence. An optimal writer may need to replace everything it kept when it had one fewer bit.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Recoding a parameter as state](LAW_PERSISTENCE.md#5-what-would-justify-growth) · [Earlier independent bits and relative signs](../../Meta/FINDINGS.md#which-relative-signs-should-become-shared-parameters) · [Reserving capacity](RESERVING_CAPACITY.md)

## 1. A single edit under the three axioms

**I fixes the tests.** Specify the future responses or commands $Y_i$ required from the same acquired evidence, with deadlines, before choosing a representation. Each $i$ is a separate obligation that cannot borrow another reader's local memory in time. A reader able to cache a fact for a hundred calls counts once for storage. Multiple writes after compulsory resets can count separately. A future test with many possible questions requires a sufficient answer strategy if the writer must commit before the question arrives. All measurements use the same port convention.

**II fixes the cut.** An old record $D$ is available. The writer will leave a shared record $C$ and supply private information to each reader. No other information about the evidence reaches a reader. The shared update is a separate reversible operation. Its only old input is $D$, plus a fresh packet, and its outputs are $C$ and a return packet. Thus the incoming width is at least $H(C\mid D)$ and the outgoing width at least $H(D\mid C)$. These follow by decoding $C$ in the forward direction and $D$ in reverse. They can change if other copies are accessible at this operation. Returning a bit to its source need not dissipate it. Each private width is at least $H(Y_i\mid C)$ by exact decoding.

**III compares executable edits.** Use positive prices $c,w_i$ for a shared bit and a private bit at reader $i$, and nonnegative prices $a,b$ for a fresh and a returned bit. State the actual billing mechanism, such as copies along a delay, a charge for accessing evidence, or an opportunity cost under other obligations. Do not count the same physical write twice. If any remaining independent form can equally be regenerated in time at a fixed per-bit price, $w_i$ can be the cheaper of the two prices. Free computation on the same insufficient input cannot create a missing distinction.

For this comparison the ideal charge in base-two units is

\[
 J(C;D)= c H(C)+\sum_i w_i H(Y_i\mid C)
                   +a H(C\mid D)+b H(D\mid C).
\]

This is also a lower bound on the corresponding sum of fixed field widths. We assume shared read access, a writer able to compute the demanded values from its evidence, and equal or separately charged program, fan-out, alignment, scratch and timing costs. The price model is a hypothesis. The three axioms alone do not set these prices or ensure that the minimizing program fits.

**An identity for arbitrary finite observations.** Subtract the cost of staying. With positive sign for a saving,

\[
\begin{aligned}
 J(D;D)-J(C;D)
 &=\sum_i w_i I(Y_i;C\mid D) -(c+a)H(C\mid D)\\
 &\quad-\sum_i w_i I(Y_i;D\mid C) +(c-b)H(D\mid C).
\end{aligned}
\]

The first line values newly useful information. The second prices the answers made harder by forgetting. Equivalently, by the entropy chain rule,

\[
 \boxed{J(C;D)=(c+a)H(C)+\sum_i w_i H(Y_i\mid C)
                  +(a+b)H(D\mid C)-aH(D).}
\]

Hence **the old memory is an additional reader** with weight $a+b$ at shared price $c+a$. This accounts for the direction of time without assigning different intrinsic types to stored bits. A shared bit has the role of a learned parameter only when it actually configures a rule across later uses. A broadcast of the present observation can remain ordinary state.

## 2. An exact growth and retirement test

Assume the joint demands and the old record are linear functions of a finite binary word $X$. Use $U_i$ for the span of the forms required by reader $i$, and $O$ for the old subspace. For any subspace $S$, write $SX$ for the values of a basis, $d(S)$ for its dimension, and let $W$ span all demanded and old forms. Bases are immaterial. Use a uniform word for the entropy calculation. For exact fixed widths on every word, uniformity is only a device for the converse.

**Example from the [delayed exposure test](CERTIFIED_EMPOWERMENT.md#6-when-can-shocks-force-a-new-state-and-a-new-law).** Take $X$ to be the entries of the acquired restriction of an unknown binary linear map $F_{\rm env}$. Each future reader will receive one of a known set of cues after its local training tape has expired. It must return $F_{\rm env}v$ for any of its cues $v$. Stacking those evaluations gives exactly $U_i$. A persisted basis configures responses to later inputs, so it functions as a parameter. If the map is instead already shared and a fresh cue must reach several actuators, take $X$ to be the cue. The same calculation allocates live state. The distinction depends on what varies across uses and which cuts the packet crosses.

Define the value of the answers already available from a shared subspace,

\[
 F(S)=\sum_i w_i d(U_i\cap S).
\]

**Theorem.** With no extra binding caps, the best saving relative to keeping $O$ is

\[
 \boxed{\max_{S\le W}\left\{
  F(S)-F(O)-(c+a)d(S/(S\cap O))+(c-b)d(O/(S\cap O))
 \right\}.}
\]

The formula is exact for the ideal charge, even allowing stochastic nonlinear records, and for the weighted sum of fixed widths with arbitrary exact encoders. It requires both the private delivery and the isolated update interfaces of §1.

**Attainment.** Store $SX$. Supply each reader a complement of $U_i\cap S$ in $U_i$. For the update choose a basis of $I=S\cap O$, retain its values, exchange the remaining old coordinates for the new ones, then change basis locally. Each basis change is invertible. This meets every entropy bound with fixed fields. The converse for nonlinear alternatives is proved in §3.

**Decision.** Define the best expansion density and the weakest retained density,

\[
 \rho_+(O)=\max_{T\supsetneq O}\frac{F(T)-F(O)}{d(T)-d(O)},\qquad
 \rho_-(O)=\min_{T\subsetneq O}\frac{F(O)-F(T)}{d(O)-d(T)}.
\]

Use $-\infty$ and $+\infty$ respectively when the comparison set is empty. Staying is optimal exactly when

\[
                    \boxed{\rho_+(O)\le c+a,\qquad \rho_-(O)\ge c-b.}
\]

Indeed $F$ is supermodular. For each reader, $(U_i\cap S)+(U_i\cap O)$ lies in $U_i\cap(S+O)$, and the overlap is $U_i\cap S\cap O$. Consequently $F(S)-F(O)$ is at most $F(S+O)-F(O)+F(S\cap O)-F(O)$. The two width terms split exactly between these pure expansion and contraction edits. A profitable replacement therefore implies at least one profitable pure edit when both edits are available. Either test can involve many bits at once. Prefer the incumbent at equality.

For an independent bit with total private price $u$, acquire it when $u>c+a$ and retire it when $u<c-b$. In between, the optimal choice depends on what was already stored. This gives a reason for persistent redundancy even under stationary demands. If the same fresh private copies must be supplied in $n$ rounds, $u=n u_1$ while a shared copy costs $c=c_0+n c_1$. First acquisition then requires $n(u_1-c_1)>c_0+a$. A longer life helps only when its recurring savings exceed its upkeep.

## 3. The hierarchy and the cost of storing the wrong bits

Absorb the old record as in §1. Denote the augmented readers by $V_i$, their weights by $v_i$, the shared price by $p=c+a$, and the augmented value by $G(S)=F(S)+(a+b)d(S\cap O)$. Omit zero weights. Start at $S_0=0$. At each step take the largest maximizer by inclusion,

\[
 \lambda_j=\max_{T\supsetneq S_{j-1}}
       \frac{G(T)-G(S_{j-1})}{d(T)-d(S_{j-1})},
 \qquad S_j=\text{largest maximizing }T,\qquad
 d_j=d(S_j)-d(S_{j-1}).
\]

Stop at $S_m=W$. At price $\lambda_j$ the current space and every maximizer tie on its upper interval. Supermodularity makes the sum and intersection of two maximizers optimal on that interval, proving existence of the largest. The next density is strictly smaller, since a tie or improvement would have extended or beaten the previous maximizer. Thus at most $d(W)$ strict increases in width occur. This construction prices reuse. It assumes no order on the readers.

**A bound for every encoding.** Put $Z_j=S_jX$, $Z_0$ constant, and $h_j=I(Z_j;C\mid Z_{j-1})$. In a uniform word $0\le h_j\le d_j$. The minimum and a lower bound on excess charge are

\[
\begin{aligned}
 J_* &= \sum_j d_j\min(p,\lambda_j)-a H(D),\\
 J(C;D)-J_* &\ge pH(C\mid Z_m)\\
 &\quad+\sum_{\lambda_j>p}(\lambda_j-p)(d_j-h_j)
       +\sum_{\lambda_j<p}(p-\lambda_j)h_j .
\end{aligned}
\]

The bound separates unused information, missing high-value distinctions and unnecessarily retained low-value distinctions. It is attained by storing any prefix $Z_k$ of the chain, including prefixes of suboptimal width. In particular a prefix containing precisely the layers with $\lambda_j>p$ is optimal. This completes the optimization in §2 once the inequality is proved.

Away from a threshold every optimal record is equivalent to this prefix up to a bijection on used labels. More quantitatively, let $Z_*$ be the optimal prefix and let $\delta>0$ be the minimum of $p$ and the distances from $p$ to all slopes. The chain rule gives

\[
 \delta\,[H(Z_*\mid C)+H(C\mid Z_*)]\ \le\ J(C;D)-J_*.
\]

The result identifies the information that must agree. Neural coordinates and program instructions can still differ. At a tie, the two adjacent prefixes both work. The bound imposes no penalty on the tied layer itself.

**Proof of the entropy bound.** Within layer $j$, write $E=S_j/S_{j-1}$ and let $L_i$ be the image of $V_i\cap S_j$ in $E$. For every $R\le E$, lift $R$ to the intermediate space between $S_{j-1}$ and $S_j$. The density test gives

\[
 \sum_i v_i d(L_i\cap R)\le \lambda_j d(R),
 \qquad \sum_i v_i d(L_i)=\lambda_j d(E).
\]

For any random vector $Q$ on the dual of $E$, the resulting projections obey
$\sum_i v_i H(L_iQ)\ge\lambda_j H(Q)$.
Here is a short proof. Maximize $f(Q)=\lambda_j H(Q)-\sum_i v_i H(L_iQ)$ over all laws, breaking ties by largest entropy. With independent copies $Q,Q'$ and $T=Q+Q'$, the chain rule gives

\[
 2f(Q)\le f(T)+\mathbb E_t f(Q'\mid T=t)\le 2\max f .
\]

The first inequality uses $H(L_iQ'\mid L_iT)\ge H(L_iQ'\mid T)$. Thus $T$ also maximizes $f$. Since $H(T)\ge H(T\mid Q')=H(Q)$, the tie rule forces equality. The conditional laws of $T$ given $Q'$ coincide. Hence the law of $Q$ is invariant under all differences of its support and is uniform on a coset of their span $B$. Put $R=B^\perp$. Its projected entropies are $d(L_i)-d(L_i\cap R)$, so the two dimension inequalities yield $f(Q)\le0$. This proves the claim for every law.

For each reader apply the entropy chain rule in a basis adapted to $V_i\cap S_j$. At each step conditioning on the whole previous layer can only reduce the reader's remaining entropy. Apply the preceding inequality for each fixed $(Z_{j-1},C)$, choosing representatives of the layer modulo known offsets. This yields

\[
 \sum_i v_i H(V_iX\mid C)
 \ \ge\ \sum_j\lambda_j H(Z_j\mid Z_{j-1},C)
 \ =\ \sum_j\lambda_j(d_j-h_j).
\]

Add $pH(C)=p\sum_jh_j+pH(C\mid Z_m)$ and subtract $aH(D)$. A prefix earns exactly $G(S_k)=\sum_{j\le k}\lambda_j d_j$ in private savings. This proves both displayed bounds, including attainability. For the fixed-width converse use uniform inputs to lower-bound any implementation required to serve all words.

**Scope of the order.** At fixed $O,a,b$ and reader demands, decreasing $c$ selects nested prefixes. Holding $c,a,b,O$ fixed while adding readers or increasing their weights also makes the largest optimal subspace grow by inclusion. Indeed the additional value is increasing under inclusion. If $S$ was optimal and $T$ is the new largest optimum, compare $S$ with $S\cap T$ before the change and $T$ with $S+T$ after it. Supermodularity forces $S+T$ to be a new optimum. Shrinking obligations, changing the old memory, restricted access or an additional cap require a fresh comparison. The order concerns distinctions among answers. It does not require a layered network.

**Why an entire layer may arrive at once.** Give separate readers the $n$ independent bits and one more reader their parity, with $n\ge2$, unit prices and an empty old record. Any proper $k$-dimensional subspace contains at most $k$ requested lines because every proper subset of these $n+1$ forms is independent. The full space releases $n+1$ private bits. For $1<p<1+1/n$ the sole layer has width $n$. Every nonempty proper linear proposal loses. Every strict subset of readers has the same joint response law it would have under $n+1$ independent bits. The savings first appear in the joint experiment.

## 4. One more free bit can require replacing the whole record

Let $x,y,z$ be independent bits. Four groups of separate readers need the forms below. The numbers are counts of private copies. Charge one unit per common or private bit. Use fixed widths, no old record and a hard shared cap $B$.

| Form | $x$ | $y$ | $x\oplus y$ | $z$ |
|---|---:|---:|---:|---:|
| Private copies | 3 | 3 | 3 | 4 |

A scalar reader needs one private bit unless its answer is determined everywhere by the shared message. If a message determines forms of rank $d$, at least $2^d$ distinct values are required, even for a nonlinear message. Storing those forms attains the bound.

| $B$ | Optimal shared information | Shared + private bill | Cost if the first $z$ must stay shared |
|---:|---|---:|---:|
| 0 | Empty | 13 | Infeasible |
| 1 | $z$ | 10 | 10 |
| 2 | $x,y$ | 6 | 8 |
| 3 | $x,y,z$ | 3 | 3 |

At $B=2$ only the plane of the three parity-related requests saves nine copies. A plane containing $z$ saves at most seven. Each optimum in the table is unique up to relabeling. The price order in §3 would introduce the plane at $9/2$ and $z$ at $4$. No single shared price makes the one-bit solution strictly optimal. This is a failure of replacing a hard capacity by a price.

**Transition.** Upgrading the one-bit optimum to the two-bit optimum requires two incoming bits and one outgoing bit through the isolated update. The net width change is one. When the old record is the only surviving evidence and the two incoming bits cannot be recovered before the deadline, the second optimum is unreachable. Additional empty space cannot reconstruct lost evidence.

**A choice before the next request.** Suppose a second service on the same word will occur with exogenous probability $q$. The first cap is one and the second cap is two. A paid source can resupply evidence at the second cut. Price both directions of the update at one per bit, with no first setup cost beyond the first bill. Each round has fresh private readers. For an initial $z$ the best second cost is nine, by either replacing it with the plane or adding one form. A two-bit record with service cost below eight must determine the whole plane, requiring exactly the exchange just computed. An initial plane form costs eleven now and seven in the second round. No later bill below seven is possible from one bit, since attaining six requires rank two. Any other initial encoding costs at least thirteen now and at least six later. Thus

\[
 J_{\rm two\ rounds}=\min\{10+9q,\ 11+7q\}.
\]

Above $q=1/2$ it pays to **forgo one unit of immediate saving** and retain any one of $x,y,x\oplus y$ in anticipation. Below it keep $z$. With an interval for $q$ straddling the boundary, a measurement matters only if it can change this choice enough to pay for itself. Even perfect knowledge of whether the second round will occur can save at most $\min(q,1-q)$ in expectation, by averaging the two endpoint optima. This is an instance of [pricing a continuation](GROWTH_BY_CONTINUATION.md). An experiment that changes the chance of that round needs its own continuation calculation.

## 5. Can the actor measure this order on one tape?

**Observable coordinates.** Suppose the writer can collect aligned blocks of the actual required response bits, including any relevant old record. Each block must describe a common cue or a still valid common binding. Let $Y$ stack the bits from one block. A row for reader $i$ is now simply its binary trace across collected blocks. Compute spans, sums and intersections on these traces. No name or position for the hidden cue is required.

Here is a finite certificate. Assume a fixed noiseless linear family and fresh, conditionally uniform excitation of its input in the validation window. The discovery policy can be adaptive. Compute the vector space of all parities that vanished on every discovery block. Freeze a basis and reject on the first violation in the next $L$ aligned blocks.

* Every true zero relation belongs to the discovery space.
* If this space is too large, at least one fixed member of its frozen basis is false. Its reply is fair under each validation excitation. Passing the entire basis on every block requires that one false relation to vanish $L$ times. The probability of accepting a wrong space is at most $2^{-L}$ for this attempt.
* On correct acceptance the evaluation map from the true span to the trace span is an isomorphism. It preserves every intersection and every density in §§2–3 at once. A shared basis can be realized as combinations of the measured bits whenever those inputs are available at the writing cut.

More generally a conditional violation floor $\gamma$ on every false parity gives $(1-\gamma)^L$. The bound concerns false acceptance, not the posterior probability of error given a pass. With retries allocate a summable error budget. A linear law over hidden inputs, aligned access, stable binding and excitation are substantive assumptions. Noisy readout can destroy true zero relations. A deficient exploration policy can validate the wrong restriction. Estimating reader costs and acquiring new responses at deployment remain separate problems.

**Which quantity varies?** Randomizing cues for one fixed map excites the live input. It does not resample the map's unknown entries. For the parameter example in §2 the demand rows follow from the declared cue menus and the linear hypothesis. Inferring an unknown population of laws by the validation argument would require variation across laws or another justified instrument. One fixed realization can leave that order unidentified.

**The test to request.** For the $n+1$ readers in §3, suppose each encounter has a fresh hidden cue and only the selected answers are visible. Any policy observing at most $n$ distinct answers per encounter sees the same tape law in the parity world and in the independent world. This holds under adaptive action choices by conditioning on the answers already seen. At $1<p<1+1/n$ the former benefits from a shared record and the latter does not. The missing experiment is a joint read on one valid cue. Repeating shorter reads on unrelated cues cannot answer the question. If a common reference is already available from the tape, use it first.

**Scope for approximate theories.** If the private decoder can miss an entire $Y_i$ with probability $e_i$, its width is at least $H(Y_i\mid C)-h_2(e_i)-e_i\log_2(|\mathcal Y_i|-1)$ for alphabets of size at least two. Encode the error flag and a correction among the alternatives on errors. For exact shared updates, subtract the weighted sum of these allowances from the storage lower bounds. This gives a one-sided test for near-optimal approximate readers. It gives no guarantee that arbitrary RGB features realize the linear family. Reader-specific side information changes the problem even without noise. If two readers want $x,y$ and privately know $y,x$ respectively, one shared parity serves both.

## 6. Checks and mathematical context

Run `python -I -B checks/shared_memory.py` from `research/jepa`. The [finite check](../checks/shared_memory.py) enumerates all 4,140 partitions of eight words into deterministic messages up to relabeling. It uses the scalar demands of §4 and a second menu of planes $\langle x,y\rangle,\langle x+y,z\rangle,\langle x,z\rangle$ with weights $2,3,4$. For all 16 old subspaces, $a=1,b=2$, it compares the layer bound with the actual information captured by each partition in 132,480 cases. It uses integer powers of entropy ratios, with no threshold tolerance. For $c=1,\ldots,12$, all 384 price comparisons agree with the directional tests and the best subspace. In all 334 cases with a unique optimal subspace the optimal partition is also unique. The four capped bills are $13,10,6,3$. The two-round check compares 128 initial partitions against 2,795 possible second partitions using lower bounds on the directional widths. Linear exchanges attain the two relevant minima.

The common and private interfaces follow the [multi-reader Gray–Wyner problem](https://arxiv.org/abs/1106.2050). The entropy step specializes the finite group extremality method of [Lau and Nair](https://chandra.ie.cuhk.edu.hk/pub/papers/HC/doubling-discrete.pdf), related to [Christ's discrete Brascamp–Lieb constants](https://arxiv.org/abs/1307.8442). The density order is a principal partition construction on a subspace lattice, as in the [filtration argument of Iwamasa, Oki and Soma](https://drops.dagstuhl.de/storage/00lipics/lipics-vol334-icalp2025/html/LIPIcs.ICALP.2025.99/LIPIcs.ICALP.2025.99.html). The use here is to price a reversible change of shared memory, quantify the cost of missing a prescribed distinction, and identify the experiment that could overturn a proposed sharing decision. These checks establish no empirical result for a trained world model.

## 7. When the future frequency is unknown

**What changes relative to §4?** The [retention test](../../Meta/FINDINGS.md#applying-the-existing-redundancy-and-retention-results-to-parameter-groups) prices a return under a specified law. We can instead ask when observations *already received* settle a past decision for **every** remaining tail. This can supply a target for the next decision without a model of arrival frequencies.

In §4, worlds with and without a later opportunity can present identical prefixes. Keeping a plane form loses one unit without expansion. Keeping $z$ loses one with expansion. If the world cannot observe the random choice before fixing the event, choosing the plane with probability $p$ gives worst regret $\max(p,1-p)$. Its minimum is $1/2$. The coin is a robust choice under this criterion. It says nothing about the true $q$. A storage option that genuinely defers the entire choice until disclosure warrants at most this much guaranteed expense under the same criterion. Availability of such an option is an extra assumption.

**A narrower question with an observable answer.** I supplies one stream of actual requests. Assume each receipt allows both service bills $\ell_t(A),\ell_t(B)$ to be computed, even if only one record was installed. II permits conversion before each service at costs $u$ from $A$ to $B$ and $v$ in reverse, with paid access to missing bits. III compares total costs for identical delivered service. Assume the choice affects only the current bill and installed record. An example is a shared code for a changing menu of required forms in §2 with a common resupply source. If keeping a different record changes the physical action, later requests, or access to the missing evidence, the comparison needs [separate intervention evidence](../../Meta/FINDINGS.md#what-can-one-continuous-record-certify-about-a-repair).

**When actions also diverge.** The [single-path comparison](INTERVENTION.md#when-the-edit-changes-the-physical-path) gives the minimum extra sampling fraction for an average contrast under a common bounded score and a specified reporting precision. It cannot substitute for the missing individual bill in this recursion.

**How far back can an unfinished stream teach?** Let $V_t(s)$ be the best hindsight bill from tick $t$ given previous record $s$. Put $x_t=\ell_t(A)-\ell_t(B)$, $D_t=V_t(A)-V_t(B)$. Subtract the two minima over staying and changing. With $[z]_{l}^{r}=\min(r,\max(l,z))$,

\[
 D_t=[x_t+D_{t+1}]_{-v}^{u}.
\]

Either record can imitate the other by paying the conversion fee. Thus the entire unobserved future influences the current comparison through one number in $[-v,u]$. For an observed segment $x_1,\ldots,x_n$ let $S_0=0$, $S_k=\sum_{j=1}^k x_j$. The **exact width** of remaining possible values of $D_1$, allowing arbitrary continuation bills, is

\[
 \boxed{[u+v-(\max_{0\le k\le n} S_k-\min_{0\le k\le n} S_k)]_+.}
\]

Start with $[L,R]=[-v,u]$. For each new $S_k$, clip the two endpoints $S_k-v,S_k+u$ to the previous interval. Indeed composing the translated clipping maps projects each new interval onto the earlier ones. Until they separate, this is their intersection. After separation the image is a singleton forever. Both extremes can be attained by a sufficiently large future bill of either sign. If the tail is restricted, this remains an upper bound. With $u=v=1$, later gaps $+1,+1$ settle the value. Alternating $+1,-1$ forever leaves one unit unresolved.

**One update rule.** At a past decision with previous record $s$, the excess cost of choosing $A$ over $B$ with optimal continuation is
$g_t=x_t+D_{t+1}+v{\bf1}_{s=B}-u{\bf1}_{s=A}$.
Start the interval **after** this decision. A positive lower endpoint for $g_t$ favors $B$, a negative upper endpoint favors $A$. Otherwise withhold a strict label. On a completed tape with zero terminal bill,

\[
 J_{\rm actual}-V_1(s_0)
 =\sum_{t:a_t=A}[g_t]_+ +\sum_{t:a_t=B}[-g_t]_+ .
\]

Each term equals the paid bill including conversion plus $V_{t+1}(a_t)-V_t(s)$. The potentials cancel, so overlapping continuations receive no duplicate credit.

If two histories merged by the current reader have opposite certified preferences, try a bit $f$ available *before* the choice. Over such decisions, let $G_b=\sum_{t:f_t=b}g_t$. The best separate choices reduce the sum of local decision losses over one common choice by
$(|G_0|+|G_1|-|G_0+G_1|)/2$.
This follows by minimizing the two sums of positive and negative parts. Opposed group totals certified by intervals give a lower bound equal to the smaller guaranteed magnitude. Use this only to nominate the split at the visited states. Freeze the rule and test total paid cost on later requests including its own switches, storage and evidence. A cue can require temporary state. A reusable predictor of which cue to retain can warrant a persistent edit. Past labels alone cannot guarantee the next use.

This uses [two-state task costs](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-20.pdf) and the principle of [settling earlier choices on a continuing path](https://compbio.fmph.uniba.sk/~bbrejova/papers/data/2007hmmmem.pdf). For lengths one to five, gaps in $\{-2,-1,0,1,2\}$ and $(u,v)$ in $\{(1,1),(1,2),(2,1),(3,2)\}$, direct backward minimization confirmed the endpoint calculation on 15,620 segments. Both initial records and all choice sequences gave 888,880 checks of the cancellation identity.
