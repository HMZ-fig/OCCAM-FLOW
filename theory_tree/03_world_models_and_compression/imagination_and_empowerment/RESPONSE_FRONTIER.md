# When should an action stop trusting its old response law?

[P0 and P2](../../Meta/META_THEORY.md#four-open-questions) · [Cost of clearance](COMPOSE.md#the-exact-price-of-a-little-extra-reach) · [Previous losses](../results/pb_gcfa/online/COMPOSE.md#independent-test-of-renewed-permission) · [Driver](../checks/frontier.py)

An agent can be correct about the direction of an intervention and still be wrong about the area it will affect. In the preceding study the cheap test earned 131 extra joint passes on 58 initially denied layouts, with physical losses on two. A different layout lost two physical passes despite a perfect prefix and no change of starting image. The question here concerns a decision **before** the test.

## From the port to a warning

I gives a finite set of addresses $P$ and two packets $A_t,B_t$ received before buying extra information. II limits the retained evidence. III asks whether an edit helps on the entire subsequent path after input costs. No axiom requires a particular visual vocabulary or local interaction. We test three extra restrictions.

1. A site carries an anonymous finite letter. A response that reaches a previously inactive large part of the image can encounter a different law. Its constitutive letters must have been observable earlier for this detector to work.
2. The public address graph joins successive sites within each row and within each column. There is no wrap. Assume a bound on propagation in this graph for the one additional action under consideration.
3. An ordinary packet often contains a repeated letter whose displacement bounds that propagation. This is a scale hypothesis. The actuator is free to violate it.

**Retained evidence.** Let $D_t$ be the sites where the start and first cue disagree. A letter $z$ has one vote for silence on this word if
\[
 \#A_t^{-1}(z)>|D_t|,\qquad z\notin A_t(D_t)\cup B_t(D_t).
\]
The first inequality means that even spending all current changes on the letter could not remove it. The second means none touched it. Write $S_t$ for this set. It contains at most $\lfloor |P|/(1+|D_t|)\rfloor$ entries. Accumulate only completed physical passes. Before purchase let $V$ minimize $\sum_{u<t:C_u=1}|V\triangle S_u|$, breaking ties by smaller size. This includes precisely the strict majority letters. Each member independently costs its number of absences if kept and its number of appearances if dropped. The past evidence stays fixed through the decision. On the present packet let $I=A_t^{-1}(V)\cup B_t^{-1}(V)$. A change on such a site is already informative, even though the vote *on this word* would now drop the letter.

**Extrapolation.** Choose the letter with largest positive $\min(|A_t^{-1}(z)\cap D_t|,|B_t^{-1}(z)\cap D_t|)$. Ties use first occurrence in the changed start packet. Take the Hausdorff distance $R$ of its two occurrence sets on the entire address graph. Equivalently $R$ is the least integer for which every occurrence in either packet has at least one possible predecessor or successor within $R$ hops. This is a cover in both directions. It does not require a one-to-one matching. Without a shared changed letter the scale is unknown. Use all three bytes jointly as a letter, with no learned or prescribed color semantics.

**Exact scope of a warning.** Suppose a response edit can propagate at most $R$ edges from $D_t$ and any violation of the ordinary law requires reaching $I$. Put
\[
 W_t=\mathbf 1\{N_R(D_t)\cap I\ne\varnothing\}.
\]
A zero guarantees no such violation. Conversely if every path of at most $R$ edges can carry a disturbance and any site in $I$ may change the response on contact, one admits a violating completion exactly when $W_t=1$. A shortest path to the intersection constructs the completion. This is a necessary and sufficient statement about **possibility** in the declared class. A hidden obstruction without a visible letter, a missed scale, unrelated movement, or a longer latent memory invalidates the inference. The current packet alone provides no certificate of those premises.

An arbitrary bijection on the letters preserves this entire selector, including ties. An arbitrary permutation of addresses can preserve all votes and the test for immediate contact while moving a silent site inside or outside the predicted area. The two hypotheses can therefore be separated experimentally. The earlier sign reader uses signed byte differences and does not share this full alphabet invariance.

## Why the warning cannot grant authority

When both laws fit all receipts so far, extend them at the first newly exposed site with opposite changes to future control. They agree on every warning input while ranking the probe oppositely. Thus even an exact witness of possible change need not tell us whether to pay for protection, proceed normally or abstain. This is the same [distinction between binding and authority](LAW_BINDING_AUTHORITY.md) with an observable spatial condition.

A useful calculation separates the two prices. Under the same external draws let $B$ be the full public policy and $F$ a protection rule. Denote joint deliveries by $J$, physical passes by $C$ and total absolute input by $E$. A price $\rho$ per physical failure favors $F$ exactly when
\[
 (J_F-J_B)-p(E_F-E_B)+\rho(C_F-C_B)>0.
\]
If both physical totals agree, no finite $\rho$ can change this ordering. If $F$ improves physical control, the numerator $p(E_F-E_B)-(J_F-J_B)$ divided by $C_F-C_B$ gives the break-even price. Estimate both policies on their actual trajectories. A warning's association with a failure is an observational quantity available to the actor. The difference in prices generally requires external comparison or [random assignment](PAID.md#what-one-executed-continuation-can-prove).

## Frozen test

Use the [previous activation rule](COMPOSE.md#when-should-a-refusal-expire) on every layout. The first eight requests must all pass for permanent permission. Otherwise the preceding eight physical passes grant a temporary retry. All active arms share the inherited cut 9 and public gap 128. Compare the following policies under the same private command index and twelve calls per request.

| Program | Action at a purchase opportunity |
|---|---|
| Skip | Keep the old passive reader throughout |
| Retry | Always use the cheap public word |
| Protect | Always use the strictly contained word |
| Touch | Protect only if $D_t\cap I$ is already nonempty |
| Front | Protect on a warning or an unknown scale |
| Wait | Abstain on immediate contact using the current orientation fallback, otherwise follow Front |

The 24 development layouts contain a contiguous slice and eight selected earlier divergences. On the latter eight, Front flagged all six losses and both gains at the first image discrepancy from Skip under Retry. Touch missed two of the six losses. On all 24, Front and Protect had the same physical total. Development is selected and gives no estimate of prospective accuracy.

**Test on 384 new layouts 43400–43783**, 128 requests per layout, alternating 224 and 160. Use every layout. The primary comparisons are Front over Protect on priced joint deliveries with $p=48/659294,\rho=0$, and Front over Touch on physical passes. Require positive aggregate difference and a one-sided paired sign tail below 0.025 for each assertion, dropping ties, assuming independent layout signs with win probability at most one half under each null. A failed physical test bars a claim that the extra address hops improve control. Report all physical losses against Skip, comparisons to Retry, counts of clear, nearby, touched and unknown exposures on Retry, the actor's own physical failures there and the first paired image discrepancy per layout. Do not count a first image discrepancy as a physical failure. The decision to abstain is exploratory.

For an unexecuted arm, scan a complete existing trajectory with its own rules. It is reusable exactly when the alternate rule always requests the same action type there. Induct on the request index. The same frames, receipts, internal update, tie rule and accumulated counts reproduce the next decision. Any first different action requires another **complete** live path. The simulator and cross-policy equality checks are available only to the auditor. Full live reruns on development layouts test the equivalence. Future returns and other trajectories are never sent to a controller.
