# How much capacity should be free before an experiment?

**The one-bit rule is exact for one narrow question.** One independent input to a fixed binary linear map can add at most one dimension to its response span. At saturation, one free live bit suffices to index that new dimension **if the new mapping is already retained**. Learning which old or new word the input produces is a separate expense. Under a uniform prior that expense can be $n$ bits for a single $n$-bit reply, including cases in which no new live bit is needed.

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Delayed exposure and the previous calculation](CERTIFIED_EMPOWERMENT.md#6-when-can-shocks-force-a-new-state-and-a-new-law) · [A complete growth decision](GROWTH_BY_CONTINUATION.md)

## 1. Which upper bound applies?

I fixes a causal port and the timing of the next request. II counts what has to survive the cut and where the other information goes. III compares the opportunity cost of freeing space with the gain on subsequent operations. These commitments alone do not require an idle bit.

Given a $b$-bit record and a reply in $\mathcal Y$, a writer that knows the one required action immediately can store the action or the entire pair. If it may replace the old record, its extra **logical** width is bounded by

\[
 \left[\min\{b+\lceil\log_2|\mathcal Y|\rceil,\,
                  \lceil\log_2|\mathcal U|\rceil\}-b\right]_+ .
\]

This does not bound temporary storage, a required old copy, a delayed program or reversible disposal. For a question arriving later, replace the action by a complete answer strategy. A $k$-bit receipt followed by a request for any one of its bits requires $k$ retained bits for exact answers despite a two-action menu. Every pair of different receipts disagrees at some index. A known set of $k$ distinguishable states by itself needs only $\lceil\log_2 k\rceil$ bits.

A fixed history of zero replies is compatible with a map that stays zero and one that sends a new independent input to any designated nonzero word. A positive lower bound on **realized extra demand** does not follow from that history. A worst-case commitment can still require a positive reserve. A prior, an invariant, controlled randomization and an exchangeable sample are different ways of gaining information.

## 2. One experiment, two storage costs

Use the previous finite exposure test. A fixed unknown linear map $F$ over the binary field produces $n$ protective commands. Its restriction to the measured input span $V$ is available and paid for. Write $S=F(V)$, $r=\dim S$, $K=2^r$ and $M=2^n$. Probe one available $x_*\notin V$. Its reply $Y=Fx_*$ can be recovered from the actual commands and the observed mismatch flags on a safe measurement. No answer for an unissued action is supplied.

Take a later cue uniformly in the enlarged span. Equivalently, the writer knows a fair bit $e$ and $t=Fv$ uniform in $S$, independent of $Y$. The correct command word is

\[
                 T=t\oplus eY.
\]

The older experiment used all $N$ input dimensions. Here we first condition on the enlarged span. If $a=2^{\dim V-N}$ and each remaining direction has a uniform unknown image as in the earlier model, convert a conditional success $s$ to $2as+(1-2a)/M$.

**Contract.** The experiment ends before the cue. The only additional dependence on $Y$ that survives is a prefix tag $c(Y)$ for the learned mapping. A fixed decoder can read the tag throughout service and reuse it after the live cue expires. The writer sends a live index for the current cue. On the hypothetical path with no mismatch, each tag and live index determine one command word, even with later feedback. We score the probability of avoiding every mismatch. This is distinct from the price in certified bits. Fix the private message and independent background tape for the counting argument.

There are $R$ bits for the tag and live index jointly in addition to the previously paid machinery. A tag of length $\ell_c$ leaves $b_c=R-\ell_c$ live bits. Thus $\sum_c2^{b_c}\le2^R$ by the prefix condition. Conversely integral widths satisfying this bound have such a prefix assignment. No program may smuggle the tag into changed weights, a record address, the clock or a decoder table. The menu logic, codebook, probe address, scratch, outlets and public randomness must be available separately. The result is an information optimum at this cut. It does not promise cheap circuits for arbitrary tables.

With exact retention and repeated access to the mapping, distinct replies require distinct tags. On the new input itself the required word is $Y$. Conditional on the tag, the possible service words are $S\cup(Y+S)$. This union has $K$ elements inside the old span and $2K$ outside. Consequently

\[
 b_{\rm live}(Y)=r+{\bf1}\{Y\notin S\},\qquad
 2^R\ge K^2+2K(M-K).
\]

The count is attainable by the prefix assignment above. With all $M$ replies possible the minimum whole-bit budget is $n+r+1$ if $r<n$ and $n+r$ if $r=n$. For a uniform unknown column the expected live increment is $1-2^{r-n}$. Even if told that $Y\in S$, there are still $2^r$ possible new associations. The live loan returns in this case. Identifying the association can still cost $r$ bits given this side information. The count changes when the mapping can be forgotten after a single use.

## 3. Exact allocation under a hard cap

Assume $R\ge r$ and put $H=2^{R-r}$. The response law $p_y$ is the pre-experiment distribution conditional on the available evidence. A chosen response word costs one unit of $H$ inside $S$ and two outside. Define

\[
 \boxed{J_H(p)=\max_{T_*\subseteq\mathbb F_2^n}
           \left\{\sum_{y\in T_*}p_y:\,
             |T_*\cap S|+2|T_*\setminus S|\le H\right\},
 \qquad
 s_R^*=\frac{1+J_H(p)}{2}.}
\]

One unit means $K$ joint tag and index configurations. It is not a bit. Sort weights independently in the two groups. For each feasible number of outside words take the heaviest ones and spend the remaining units on the heaviest inside words. A scan over the two prefix sums solves the allocation. This calculation assumes the weights or a justified model for them. It is possible to reserve the coded configurations without activating any new sensor node.

**Proof of attainability.** Give each selected word a tag with $r$ or $r+1$ live bits. Always deliver old words. For the new coset use the tag's representative. Unrepresented replies can share an existing tag and count as failures on new requests. No such receipt earns a certificate of exact recall. A separate refusal symbol, if required, must be priced.

**Proof of optimality.** Group all replies with a common tag in $C$. Its decoder can issue a menu $A$ of at most $2^{b_c}$ different words. With the best writer its contribution to $2Ks$ is

\[
 p(C)|A\cap S|+\sum_{t\in S}
 \max\big(\{p_y:y\in C,\ t\oplus y\in A\}\cup\{0\}\big).
\]

The writer sees $t$ and the tag, so it can make just one guess at the unknown reply for each $t$. Compare with $Kp(C)$ for the old half.

* If $b_c<r$, the two terms together are at most $2p(C)|A|\le Kp(C)$. Such a tag adds no surplus.
* If $b_c=r$, the inside part of the second term is at most $K\max_{C\cap S}p_y$, taking an empty maximum as zero. Bound each outside maximum by a sum. For each outside $y$, at most $|A\setminus S|$ values of $t$ can hit. Their contribution is at most $p(C)(K-|A\cap S|)$, already lost on the old half. Surplus is at most the mass of one inside representative times $K$.
* With $b_c>r$ the second term is at most $K\max_C p_y$. This tag uses at least two units.

The contributing tags therefore nominate distinct representatives within budget. Summation gives the claimed bound even if the original controller was willing to sacrifice old requests. Randomizing cannot improve a known-prior mean over the best deterministic code with the same resources.

**Price the experiment against guessing.** Without a fresh measurement, the best conditional success is $(1+J_0^{\rm blind})/2$, where $J_0^{\rm blind}=\max_{y\in S}p_y$ if $H=1$ and $\max_y p_y$ otherwise. Apply the same proof with one tag. The gross conditional gain is $(J_H-J_0^{\rm blind})/2$. In the earlier whole-domain test this becomes $a(J_H-J_0^{\rm blind})$. Convert to the declared service and deduct the probe, recovery and displacement costs. An independently justified TV error $\delta$ on the model for $p$ loses at most $2\delta$ in covered mass when using the estimated maximizer, by applying the TV bound to the two selected sets.

A rank rise alone cannot price the probe. Take $K=2,M=8,H=4$. Both candidate distributions put all mass outside $S$. If uniform on two outside words the gross conditional gain is $1/4$. If uniform on six it is $1/12$. A cost of $1/8$ in conditional success units separates the two decisions although both have $p_{\rm need}=1$.

## 4. How much does borrowing and returning buy?

With the uniform prior and $R\ge r$, let $j$ count the equally weighted replies paid for by the optimal code. Then

\[
 j_{\rm elastic}=\min\{M,H,\lfloor(H+K)/2\rfloor\},\qquad
 j_{\rm fixed}=\max\{\min(H,K),\min(\lfloor H/2\rfloor,M)\}.
\]

For the first expression take cheaper replies first. For a single fixed split into live and persistent bits, $b=r$ buys up to $\min(H,K)$ useful tags and $b=r+1$ buys up to $\min(H/2,M)$. Less live space gives no surplus and more cannot improve that count. Neither formula gives the probe a free record.

On the previous $N=n=8,\ \dim V=7,\ r=3$ example, $s=1/2+j/512$.

| Joint bits $R$ | Best fixed $j$ | Elastic $j$ | Elastic success |
|---:|---:|---:|---:|
| 3 | 1 | 1 | 50.1953125% |
| 4 | 2 | 2 | 50.390625% |
| 6 | 8 | 8 | 51.5625% |
| 7 | 8 | 12 | 52.34375% |
| 8 | 16 | 20 | 53.90625% |
| 11 | 128 | 132 | 75.78125% |
| 12 | 256 | 256 | 100% |

The previous $51.5625\%\to100\%$ comparison holds with a complete eight-bit law record fixed separately and live width changing from three to four. Reoptimizing both at eleven total bits already gives $75.78125\%$. At four total bits, the sole extra bit optimally distinguishes two old-span associations. Reserving it exclusively for a new live dimension leaves no means to record the measured word and yields $50.1953125\%$.

**A reversible ingestion limit.** In a stricter variant require old service exactly for every tag. When writing the tag, all other cells must return clean for live use. Only $D$ bits can leave at this write, all $M$ replies are physically possible, and there is no further scratch across the cut. Then each tag can absorb at most $2^D$ different replies by injectivity. At least $L=\lceil M/2^D\rceil$ tags are needed. The exact coverage constraint becomes

\[
 |T_*\cap S|+2|T_*\setminus S|+[L-|T_*|]_+\le H.
\]

Every extra tag needs at least $r$ live bits for old service. Conversely pad with narrow tags to the required count, distribute unrepresented replies among available tag fibers, and export the within-tag index. The resulting injection on reachable inputs extends to a permutation given the stated outlets and initialization. $H<L$ means infeasibility. In the eleven-bit row $D=0$ leaves only narrow tags, reducing success to $51.5625\%$. One available outlet bit restores $75.78125\%$. The time of that outlet matters. A promise of later deletion cannot clean the current write.

## 5. When the response law is unknown

**A prior-free guarantee within the same linear family.** Suppose the world fixes $y$ before a public random code is drawn, independently of that draw. The encoder and decoder can reconstruct this code, and its storage, random bits and execution are separately affordable. For $H\ge2$, $1\le r<n$, the best worst-word probability of successful delivery on the new half, with perfect old service, is

\[
             \min\left(1,\frac{H}{2M-K}\right).
\]

For the converse, give each reply prior mass proportional to its cost of one or two units and use the allocation theorem. For attainment when $H<2M-K$, choose an even number $j$ of inside representatives between $\max(0,H-2(M-K))$ and $\min(K,H)$ and $(H-j)/2$ outside. Randomize between neighboring feasible even integers to give $j$ mean $KH/(2M-K)$. This mean lies between the bounds and both endpoints are even. Draw uniform subsets within groups. Every word has the same probability of inclusion. This is a probability over paid code choices. It gives no deterministic promise on a particular unseen word.

For $H=1$ and $K<M$, an outside word cannot be protected. For $K=1<M$ and even $H$, at most $H/2$ distinct representatives fit, and a uniform subset attains $\min(1,H/(2M))$. For $K=M$ all words are cheap and the answer is $\min(1,H/M)$. Extra restrictions on disposal can lower these guarantees.

**Novelty of a symbol and novelty of a direction.** For independent draws from a fixed discrete law on fixed labels, the [Good–Turing missing-mass estimate](https://arxiv.org/abs/1412.8652) uses the singleton fraction $N_1/t$. Its expectation is $\sum_y p_y(1-p_y)^{t-1}$, the expected unseen mass after $t-1$ draws. A changing probe policy generally changes the sampling law. Even a valid missing-symbol estimate may have the wrong target. If all observed vectors form a basis and every future vector is in their span, the singleton fraction can equal one while the next rank increment is certainly zero. Use a direct test of membership in the current span. A scalar novelty probability still cannot replace the response weights in §3.

## 6. A stopping rule that needs no distribution on the hidden law

There is a stronger way to control the reserve when the subject can choose its own test inputs. Assume a fixed noiseless binary linear map over the measurement window. Each new private input is uniform on the whole domain, independent of previous draws. The response reader is stable and exact. Let $j$ be the **unknown** difference between the final image rank and the current rank. Conditional on the entire previous record and fixed map,

\[
 P\{Fx\in S\}=2^{-j}.
\]

The image of a uniform input is uniform on the image space because every fiber has equal size. Each growth reduces $j$ by exactly one. For a uniform draw restricted to inputs outside $V$, the probability of no growth is $(2^{-j}-2^{d-N})/(1-2^{d-N})\le2^{-j}$ when $d<N$. That variant can discover new input directions on every safe draw. These are design probabilities for a fixed map. The earlier $1-2^{r-n}$ is a posterior growth probability for an independent direction under a uniform prior on maps.

**Procedure.** Reset a counter on every rank rise. Otherwise increment it. Pause expansion of live rank after $L$ consecutive non-rises. If the initial deficit is $j_0$, then for any tolerated residual $h\ge0$,

\[
 \boxed{
 P\{\text{pause with more than }h\text{ directions missing}\}
 \le 1-\prod_{j=h+1}^{j_0}(1-2^{-jL})
 \le \frac{2^{-(h+1)L}}{1-2^{-L}} .
 }
\]

At deficit $j$ the probability of pausing before the next rise is $2^{-jL}$ for unrestricted uniform inputs. Multiply the conditional probabilities of passing each deficit without pausing. This gives equality in the first bound with enough time to finish and unrestricted uniform trials. The second bound sums the geometric tail. The upper bounds remain valid if the conditional no-growth probability at deficit $j$ never exceeds $2^{-j}$. A physical deadline reached before this stopping rule fires is unresolved. Do not report a timeout as a certificate.

* Seven consecutive non-rises bound the probability of any missing direction at this stop by $1/127$, about $0.7874\%$. Six cannot guarantee one percent, since a single remaining direction already misses six times with probability $1/64$.
* Four consecutive non-rises bound the probability of more than one missing direction by $1/240$, about $0.4167\%$. At that confidence, one spare live bit covers all residual rank. Maintaining a spare bit **before** this stop requires either rolling allocation or a fallible refusal rule.

The probability concerns the entire stopping procedure over the private commands. It is neither a posterior on the particular history nor a bound for infinitely many restarts. A high-dimensional sensor, motion drift, lost binding or a noisy rank decision can break the premises. Even perfect knowledge of the image span does not identify the mapping to that span. Continue testing the law whenever appropriate.

## 7. Implication for the next architecture

When the roles of live and persistent bits are themselves open to revision, [price the change of record](SHARED_MEMORY.md). One extra shared bit can require two fresh bits of evidence and one outgoing bit. The best first record can depend on the probability of needing the second one.

Before issuing a probe, distinguish the capacity to **receive and clear** the reply, the capacity to **retain its association** across visits and the live width to **use** it after a delay. Only the last has a universal one-bit increment in this one-column linear experiment. A full core must free capacity first if no legal writing route exists. A reachable outlet, a reusable tag or a safe refusal can change that decision. A new flow receives authority only after the separate service test.

The identifying comparison is a fixed total register with the same acquired evidence, same commands and identical old service. Compare a reserved live bit, a reserved law bit and a prefix assignment, then vary the outlet at the exact writing tick. Hold the decoder price and accessible side information explicit. A missing carrier, a wrong reply and a deliberate refusal are different diagnostics and all remain in assigned demand. The formulas predict ideal success on the stated finite contract. They make no automatic claim for an RGB encoder.

**Arithmetic checks.** For $n=1,2$, every $0\le r\le n$, and every vector of unnormalized weights in $\{1,2,4\}^{2^n}$, enumerate all partitions of replies, possible decoder menus and feasible live widths. For each tag and each cue maximize over its menu before summing over cues. Use the prefix budget to combine tags. There were 1,278 adaptive comparisons, including the region $R<r$ where a single untagged menu suffices for optimal mean success. There a nonempty prefix consumes at least one bit on every branch, and its combined old and new score per unit tag probability is at most $2^R$. A single menu of $2^R$ old responses already reaches that much from old requests alone. The uniform fixed-split count matched 144 comparisons. With exact old protection and $0\le D\le n$, 3,024 outlet comparisons also matched, including infeasible budgets. For deficits one through ten and run lengths one through eight, summing over the possible wait until the next rise agreed with the product formula in 80 rational checks.
