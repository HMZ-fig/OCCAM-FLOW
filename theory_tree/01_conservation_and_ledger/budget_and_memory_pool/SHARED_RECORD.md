# When a record can select its own update

**Question.** Can a program change the way it reads a cue without retaining a separate register for the current rule? Yes, when the ordinary record and the exception it licenses are mutually exclusive at the next cut. Displacing ordinary records has an exact cost. Several readers can pay that cost jointly when they rarely need exceptions at the same time.

This is a restricted answer to [the cost of choosing a precision](CONTINUATION_PRICE.md#missing-bits-and-a-choice-that-can-already-be-ruled-out). The [new test](../results/pb_gcfa/online/BINDING.md) has a failed individual comparison, a successful shared comparison and a counterexample to keeping every successful rule.

## The smallest reserve with an ordinary reader

I fixes the order of observation, prediction and delivery. Use the [private-request coupling](PROBE.md#how-to-compare-readers-on-one-entire-trajectory). Before predicting a binary sign, a reader sees a cue $x\in\{0,\ldots,P-1\}$ and its own retained record. Only after delivery does it learn the true sign $h$ and eligibility $J$. An eligible wrong sign costs one joint hit. II charges all persistent distinctions, including mode and ownership. III compares changes under the same delivered service and a finite capacity. The following read family, the uniform draw and the assumptions on recurring cues are additional hypotheses.

An ordinary record contains a residue $u=x\bmod D$ and the sign. A new cue predicts the stored sign on a residue match and its opposite elsewhere. Write the new residue and sign after delivery. An eligible false match can instead install a binary predicate of the current cue. That predicate is the entire new record. Keep it until its first eligible mistake, then write an ordinary record from that very reply. Each future predicate has a fixed readout. Randomness selects the record after delivery. There is no persistent random tape.

**Exact count.** Require finite expected mistakes on every stable segment of arbitrary length containing two distinct cues, one per sign, in arbitrary order. Allow all such segments, including full eligibility. Preserve all $2D$ ordinary records. With $s$ additional predicate records the condition is exactly
\[
                 D\binom{s}{\lfloor s/2\rfloor}\ge P .                 \tag{1}
\]
Consider $2\le D<P$ and $s\ge2$. Within a residue class an ordinary rule gives identical predictions on the two cues. Represent each cue by the subset of predicate positions returning one. If two subsets are comparable by inclusion, one orientation cannot be answered correctly on both cues by any record. On independent fair presentations from this pair every conditional error is at least one half. The [antichain argument](PROBE.md#which-update-can-guarantee-a-finite-number-of-errors) bounds each class by the middle binomial coefficient. The largest class contains $\lceil P/D\rceil$ cues.

For sufficiency, unrank the quotient $\lfloor x/D\rfloor$ among middle-sized subsets in lexicographic order. Reuse the same predicates in every class. On a false match draw uniformly among the positions predicting the delivered sign on this cue. On a stable colliding pair at least one of these positions also answers the other cue correctly. Conditional success probability per admission is at least $1/\lceil s/2\rceil$. Each failed attempt costs at most two errors including the triggering mistake. An unsuccessful predicate never making a scored mistake does no damage. A stale initial record costs at most one further mistake before an ordinary rewrite or a fresh attempt. For different residues one ordinary rewrite suffices, with at most one spurious excursion from stale evidence. Thus $1+2\lceil s/2\rceil$ bounds expected errors on a stable segment from an arbitrary state. This bound does not estimate its duration. It does not guarantee a small first error.

At $P=2^{31}-1$ and 64 available states this permits 17 ordinary residues and 30 predicates. With 18 residues at most 28 predicates remain and (1) fails. The [six-bit trial](../results/pb_gcfa/online/BINDING.md#individual-records) shows why the cost of the sacrificed residues matters.

## Sharing an exception across roots

For $n$ ordered readers let $a=2D$. If any subset of at most $q$ readers can use a predicate, with all retained records independently representable within that limit, the exact number of configurations is
\[
                   M_q=\sum_{k=0}^q\binom nk s^k a^{n-k}.             \tag{2}
\]
Count the owners first, then their predicates and the remaining ordinary values. Enumeration gives an inverse. A fixed register for the entire declared state space needs $\lceil\log_2 M_q\rceil$ bits. This bound is for a lossless record of the specified product, not all possible read families. It charges owner identities. If rows must be read without decoding their neighbors, additional indexing or computation may be required.

For $q=1$, reserve the first $a^n$ integer values for ordinary tuples. Otherwise encode
\[
 a^n+(is+r)a^{n-1}+\operatorname{rank}_a(\text{remaining ordinary records}),
\]
for zero-based owner $i$ and predicate $r$. Division and remainder recover all entries. At $n=8$ with 48 bits, (1)–(2) permit $D=25,s=30$, giving 226,562,500,000,000 configurations. For $D=26$ the least reserve still has 30 positions and the budget fails. Larger choices are checked by [finite enumeration](../checks/pooled_reader.py). Giving each of the eight readers the independent right to all 80 states requires 51 bits even with joint packing. The programs, access costs, private draws and temporary decoding workspace are distinct from this persistent count.

**When sharing must fail.** Under the ordinary rewrite rule choose $r>q$ readers with opposite signs alternating on a pair of distinct cues in one residue class. All trials are eligible. After the first rewrite any ordinary reader among them must fail at the next flip. At least $r-q$ errors per tick persist. The bound concerns this protocol. Correlated activity can destroy the advantage of pooling even when average demand is low.

### Should a successful holder give way?

Fix $q=1$. Under the protected rule a successful holder blocks admission. After a change it might be correct on two cues with distinct residues forever. Its ordinary read could now serve too. Another reader with a colliding pair can therefore lose every comparison although a good configuration exists.

Under the alternative rule let an incoming eligible conflict displace even a successful holder. The displaced reader writes today's ordinary record. Assign the newly free position to one uniform contender, then choose its predicate as above. No dormant record is restored for free.

**One simultaneous collision is the sharp boundary for this alternative.** Suppose on a segment at most one reader's two cues share an ordinary residue. After the first delivery all ordinary readers with different residues become correct and issue no more requests. At most one old predicate can remain. It can cause one mistake before releasing. From the second delivery any ordinary request is from the unique colliding pair and is admitted immediately. No other stream can displace its predicate. The argument for (1) bounds expected mistakes by $n+1+2\lceil s/2\rceil$ over a segment of any length from any state, allowing first-step mistakes by all readers. Two permanently colliding readers already give the contrary example. With frequent changes this proof can give a very loose bound.


## What was a denied repair worth?

The opportunity cost of holding a successful rule depends on the alternative that actually needs the space. The [earlier release calculation](../../Meta/FINDINGS.md#when-should-a-live-record-be-released) compares fresh offers under a specified process. Here a common physical tape allows an exact retrospective decomposition without knowing the response distribution.

Fix a tape of eligible replies, one per reader and time. In the unlimited version let $U_{it}$ be the expected remaining hits of reader $i$ just before $t$ in ordinary mode, $R_{itr}$ the same for predicate $r$. After every ordinary rewrite the retained pair is determined by the preceding receipt. Use terminal values zero. An ordinary conflict at $t$ offers the conditional increment
\[
 g_{it}=\frac{1}{|C_{it}|}\sum_{r\in C_{it}}R_{i,t+1,r}-U_{i,t+1},
\]
where $C_{it}$ consists of positions correct on the delivered pair. Set $g=0$ without an ordinary conflict. A retained predicate that would continue has value over release
\[
 h_{itr}=R_{i,t+1,r}-U_{i,t+1}.
\]
Compute these quantities backward. Add the current hit to the appropriate expected continuation. For predicates the next state is the same predicate on success or ineligibility, and ordinary on failure. For an ordinary reader it is the ordinary continuation plus $g_{it}$.

Let $A$ be the total for never using predicates at the same modulus. In the pooled policy let $d_{it}$ be the unconditional probability of an actual denied ordinary request and $e_{itr}$ the probability of displacing a predicate that would otherwise have stayed. With independent draws conditional on acceptance,
\[
 \boxed{E[\text{pooled hits}]=
       A+\sum_{it}g_{it}
        -\sum_{it}d_{it}g_{it}
        -\sum_{itr} e_{itr}h_{itr}.}                            \tag{3}
\]
First telescope the ordinary recursion to get the unlimited score $A+\sum g$. Next follow the actual pooled trajectories and evaluate the unlimited continuation on each actual state. Only a refused draw or a forced release changes its expected next value. Subtracting these two kinds of differences and summing cancels all intermediate values. A future intervention can have negative value. Counting each refusal as a lost hit is unjustified. This is the finite-horizon form of the [performance difference identity used by Schulman et al., §2](https://proceedings.mlr.press/v37/schulman15.pdf#page=2), who credit Kakade and Langford.

To compare against a larger fixed dictionary, also add $A-A_{\rm fixed}$. That is precisely the displacement cost missed by measuring the repair on a reduced tag set alone. Likewise the gain from allowing displacement of a successful holder equals the change in refusal costs less the net value given up. In the [measurements](../results/pb_gcfa/online/BINDING.md#when-a-request-displaces-another-rule) the latter term was larger. The proof needs a common physical process and a fixed continuation rule. The evaluator uses later replies to diagnose the policy. No such quantity reaches the deployed selector.

## Limits

This construction learns which stored predicate to keep under a prescribed family. It does not evolve the family, infer shared physical laws from other agents, or establish novelty of state enumeration. It counts logical records across simultaneous deliveries. The cost of predicate evaluation, indexing, synchronization, generating random draws and reversible release remains to be priced for deployment. An implementation that persists the decoded rows alongside the packed record would violate the stated cap. All live results use already specified sensor and actuator programs. Codex assisted with derivation, implementation and verification.

For an online test that can release a correct rule, see [the change of binding](BINDING_TEST.md) and the [matched release comparison](../results/pb_gcfa/online/CHALLENGE.md#where-the-hits-came-from).
