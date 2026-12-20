# Can a successful rule test whether it still belongs?

[Shared storage](SHARED_RECORD.md) exposes a problem with judging a rule by its own hits. A predicate can keep answering correctly after the ordinary read has become sufficient. Another reader can then be denied forever. This note gives a way to test whether a predicate still has its original binding, using an address that the joint record must already carry. It also quantifies when that test is blind.

## What the port makes possible

**I.** Eight concurrent readers answer before the current signs are disclosed. Each ordinary record contains the preceding sign and a residue $u$ of a cue modulo $D=25$. An eligible false match can admit one of $S=30$ predicates. Exactly one reader at a time may carry a predicate. The [physical service and its coupling](PROBE.md#how-to-compare-readers-on-one-entire-trajectory) are fixed. A change in the binding means a changed **residue**, a directly specified relation on this port. Its relationship to an actual mechanism change has to be tested separately.

**II.** The shared 48-bit record must decode the seven ordinary records literally. For each fixed owner and each tuple of ordinary records allow the same number $M$ of owner symbols. The required configuration count is
\[
 50^8+8M50^7\le 2^{48}.
\]
This gives $M\le38$ exactly. Retaining both a complete binding and a predicate would require $25\cdot30=750$ owner symbols under independent support. Indeed for perfect detection any two possible binding labels must have disjoint sets of stored symbols at a given address, and each needs 30. This leaves room for a partial test.

**III.** A new test must earn the displaced opportunities, computation, transmission and storage it actually consumes. The [two panels](../results/pb_gcfa/online/CHALLENGE.md) compare retained capacity and joint hits. They do not set an exchange rate for execution, synchronization or erasure. All policies are simultaneous joint controllers. The new ones read the previous sign fields of their peers for addressing. No peer's current sign is available when predicting.

**Address.** Let $z$ be the seven other signs in the joint record as an integer, first ordinary reader in index order contributing the low bit. When writing a holder, form the new address from the signs just delivered. When reading, recover that address from the stored fields before any label can be overwritten. At each continuing step bind again against the new cue and address. No address is retained separately. Rollback of a stale rule is an ordinary rewrite from the current reply. This is a logical state count. The computation still has a decoder and consumes temporary work.

## What an unannounced motion can reveal

For rotation take $M=37$, $k=1+(z\bmod36)$. Write $v=(r+ku)\bmod37$. At the next cue with residue $u'$ recover
\[
 r'=(v-ku')\bmod37.
\]
If $r'<30$, predict with $r'$ and apply the normal eligibility rule. Otherwise guess zero and vacate after delivery. Rebinding on a surviving trial uses $r'$. An unchanged residue exactly preserves the predicate. On a changed residue, the 36 multipliers generate the 36 residues other than $r$ once each. Seven lead outside the predicate range. Every multiplier occurs at least three times among 128 addresses. Thus a uniform fresh address causes at least $21/128$ invalidations per change. At an eligible change at most 15 predicates predict the correct sign, each with at most four addresses. The probability of surviving the trial is at most $60/128$.

An invalidation can be a correct answer and a valid symbol can silently replace a useful rule. The [first panel](../results/pb_gcfa/online/CHALLENGE.md#rotation) measured both. This motivates a stricter question. How often can a test detect a changed binding while preserving the exact predicate for **every** input?

## The optimal lossless test on this interface

**Contract.** For every fixed $z$, a deterministic code $E_z(r,u)$ takes at most 38 values. The original predicate must always be recoverable from the record, even on a changed cue. All 30 predicates and all 25 residues must be supported at every address. False alarms are forbidden on an unchanged residue. Thus a pair can be separated precisely when its two codes differ. The best worst-case detection probability under 128 equiprobable addresses is
\[
 \boxed{\max_E\min_{r,\ u\ne v}\Pr_z[E_z(r,u)\ne E_z(r,v)] =
             \frac{17}{128}.}
\]
This limit concerns post-answer binding checks. It does not maximize task performance.

**Upper bound.** At an address a predicate using one symbol separates no pairs. A second symbol separates at most $12\cdot13=156$ of the 300 unordered pairs. For three or more symbols the total is at most $300\le156(m-1)$ for $m$ symbols. Symbols for different predicates must be disjoint, leaving at most eight extra symbols per address. Across all addresses, predicates and unordered pairs, the minimum integer number of separations cannot exceed the average
\[
 \left\lfloor\frac{128\cdot 8\cdot156}{30\cdot300}\right\rfloor=17 .
\]

**Construction.** Assign each residue a 34-bit word with pairwise Hamming distances 17 or 18. Use the [Paley II construction](https://doc.sagemath.org/html/en/reference/combinat/sage/combinat/matrices/hadamard_matrix.html) at order 36. Explicitly take the symmetric conference matrix $C$ indexed by $\infty$ and $0,\dots,16$. The diagonal is zero, off-diagonal entries touching $\infty$ are one and the remaining entries are $+1$ on nonzero square differences modulo 17, $-1$ otherwise. Direct finite multiplication gives $CC^\top=17I$. Hence
\[
 \begin{pmatrix} C+I&C-I\\ C-I&-C-I\end{pmatrix}
\]
has orthogonal rows with squared norm 36. Normalize signs to make the first column and row positive. Two rows differ in 18 places. Removing the constant column and one other column leaves distance 17 or 18. Take the first 25 rows, drop the first and last columns, and encode negative entries as ones.

Number assignments by $j=30t+r$ for column $t=0,\ldots,33$. Use address $\lfloor j/8\rfloor$ and spare index $j\bmod8$. The 1,020 assignments fit 1,024 positions. A block of eight contains at most one copy of a given predicate. If the residue bit is one, send the corresponding spare symbol $30+(j\bmod8)$, otherwise send $r$. An unassigned predicate also sends $r$. A spare symbol and the stored address identify both its predicate and its column. Recompute the code at the new residue. On disagreement, still answer with the original predicate and release on this delivery. This attains the upper bound. The [enumeration](../checks/binding_contract.py) counts 9,360 ordered triples separated 17 times and 8,640 separated 18 times.

**Simpler rival.** Assign one duplicate to every predicate in the class $r\bmod4=z\bmod4$. At most eight are eligible. Mark the parity of the five-bit residue under the mask $\lfloor z/4\rfloor$. For distinct residues 16 of the 32 masks distinguish them, since toggling a differing bit pairs even and odd parities. This gives exactly $16/128$ for every triple using only shifts and parity. One extra guaranteed address need not earn the more complicated code.


## How an ordinary action becomes a test

**Additional assumption.** At a checked change, condition on the predicate, the two residues, relevant eligibility and the past before drawing the seven signs used as address, including earlier survival. Assume these signs jointly uniform under that conditioning. They may serve physical duties at the same time. With this assumption the observer needs no extra motor command to test a binding. Current predictions use the stored address only. This is a test of a relationship inside the record, not a physical intervention that identifies an unobserved alternative world.

For a continuing holder in independent lanes, other lanes' previous signs can be fresh relative to its own next motion because the protected update ignores incoming requests on a surviving step. The very first address after a competitive admission need not be fresh. Conditioning on who won can bias the distribution of contenders. Exclude that first check unless independence is justified. The later checked changes must be selected without looking at the testing address. An actor choosing a residue after seeing the address can evade the bound.

Conditional on the stated law, the probability of reaching and surviving $m$ further checked changes is at most $(111/128)^m$ for the lossless marker. Apply the conditional escape bound at each next check, assigning zero survival mass to a path that already ended or never reaches that change. This does not bound elapsed time without a lower bound on the rate of informative changes. At a tag change rate of at least $p$ per step under the same conditioning, survival has per-step factor at most $1-p(17/128)$ and expected further tenure at most $128/(17p)$. Here termination includes an ordinary mistake. Other readers are not guaranteed immediate admission.

**Measuring the assumption.** Let $A$ be the separating addresses for the selected triple and $q$ the actual conditional address law. Put $d=q(A)$ and $p_0=|A|/128$. By the binary partition of relative entropy,
\[
 D_2(q\Vert U_{128})\ \ge\
 d\log_2(d/p_0)+(1-d)\log_2((1-d)/(1-p_0)).
\]
Thus eliminating detection on that opportunity requires at least $\log_2(128/111)$ bits of deviation from uniformity. Equality for the actual $p_0$ is attained by uniformity separately within both parts with masses $d,1-d$. A fixed address can miss a change on every visit. A change of raw cue inside an unchanged residue also escapes this particular check. The [counterexamples](../checks/binding_contract.py) exhibit both. A new probe must distinguish the unresolved pair in its actual support. More draws of an uninformative address cannot help.

## How to price the decision

Use the [unlimited-reader continuation values](SHARED_RECORD.md#what-was-a-denied-repair-worth) on the common tape purely as a retrospective audit. At each step subtract the immediate original-predicate hit from the new hit on the same state. Add the difference between the unlimited values of the new and original next records. Include the current-policy probability of reaching that state. This second difference is zero on unchanged updates, a new-predicate increment on replacement, and the negative old increment on release. Subtract refused admission credits under the new policy and add those refused under protection. The resulting total equals the expected hit difference by telescoping. Both directions of each transition are priced. In particular, keeping a predicate that the original rule would have removed also enters the continuation term.

For the lossless test the immediate and replacement terms vanish identically. Any measured advantage must be earned through release and later admission. Neither term goes into the online decision. A detected residue change invalidates the original binding evidence. It need not mean the predicate has become harmful. An ordinary reference that also fails on the new residue may justify another experiment. This is the remaining distinction between testing identity and estimating value.

The probability bounds use a specified address source. The [recorded panels](../results/pb_gcfa/online/CHALLENGE.md) check service, independent reproduction and finite arithmetic. They do not infer a conditional entropy bound on arbitrary live traffic. Codex assisted with analysis, implementation and verification.
