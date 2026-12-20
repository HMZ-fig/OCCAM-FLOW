# Which neighboring measurements are enough?

[Previous experiment](ONE_WIRE.md) · [Original bit-port learner](../model/pb_wire.py)

## Question and contract before the new runs

Can a subject discover where one learned motion changes another without identifying every individual cell? Keep the previous one-bit port, pulse identification, physical inverse actions, scratch versus resident accounting, 384-bit ceiling, admission against a fresh private bit, seed schedule for routes and the 64 write-and-return tasks. Measure discovery, prospective verification and deployment separately. An inverse action and every toggle cost their full primitive duration. The old dense method wrote a binary address into every cell across successive passes. Here a temporary mark will represent an entire equivalence class of addresses.

**Development.** Use 520–535 and smaller hand checks. Preserve the earlier 600–615 full-map measurements for replay comparisons. The primary new test uses seeds 700–715 with both blank and random textures, identical disturbances across arms. Test the original reversal and simultaneous changes of both directions with unknown nonzero speeds. Keep rotations of the wire and direction permutations. The two textures share dynamics. Use the blank runs for paired comparisons. Report setup in physical ticks, number of sites visited before admission, full graph agreement after fitting and 64 held-out task outcomes per world. Include the first read and repeated closed tours in the accounting. Keep the 48-step outbound distribution, single lasting toggle, exact pose requirement and return limit of one period in compound motions. No state, phase, positions, dimension or map are supplied to the subject.

**Comparisons.** Use a full address sweep, independent measurements at every point on an axis and shared measurements along translated orbits. The latter two should learn the same descriptor and use exactly the same prospective test. A timing claim needs strictly fewer discovery ticks and no loss of fitted transitions or deadline hits in the paired low-diversity cases. Test a high-diversity speed profile and motions outside the hypothesis. Inspect all seeds including rejected models. Report any cases where a cheaper method accepts a wrong map. The last test conjugates vertical motion by a cell permutation at one hidden column. This preserves its period, global inverse and ability to move between all rows. No result on it is presumed.

## Assumptions

1. The causal port is the same as in the [first one-wire experiment](ONE_WIRE.md). No other communication with the learner is allowed. A compound movement is an identified word returning to the pulse boundary. The subject has to find its own basis.
2. Suppose the reachable floor admits unknown product coordinates over a prime field of order \(p\). Each compound letter \(j\) changes one factor \(i\) by a nonzero amount \(d_j\). This amount is independent of its own coordinate and may depend on at most one other factor. There is a globally consistent opposite letter. Movement does not depend on the mutable bit. Coordinate permutations, rescaling and a different choice of origin are immaterial. This hypothesis permits reciprocal influences. It excludes hidden joint dependence on several other factors, and redundant diagonal letters need not respect it. Primality can be replaced by requiring every stride to generate the entire cyclic factor.
3. Charge for the factor descriptors, exception tables and one address using the existing code. Temporary marks, discovery traces, counters and program execution are separate resources. Permanent admission uses the old private prospective experiment without changing its threshold. The assumed hypothesis class and batch probing policy are design choices. Reversibility alone does not imply them.

## A causal measurement of a whole set

In a closed, repeatable tour, let a bit be toggled once at every site in a set \(S\) between two executions, then restored. The XOR of two corresponding readings at \(v\) is exactly \({\bf1}\{v\in S\}\). This is true on an arbitrary initial texture. Marking a singleton gives the old equality test. Marking the orbit of another letter gives a quotient measurement. A nonzero stride visits the entire orbit once in \(p\) steps. These are interactions with mutable memory. The subject never reads the addresses of the marked sites.

Measure the endpoint of each letter against the existing basis orbits through home. If it appears at index \(a\), record its factor and home stride \(a\). If it belongs to none, adjoin a new representative. Each representative takes unit steps at home by choice of scale. Under the product hypothesis distinct orbits intersect only at home. Nonzero motions never have home as their endpoint. Under the global opposite hypothesis the negative of a home effect identifies a usable reverse in the distinct-letter case. When home effects are repeated we must either identify the inverse by another test or decline to resolve the ambiguity.

## Why the measurement works even with feedback

Let \(H\) be the representative of a potential conditioning factor and \(V\) the representative of the affected factor. Use coordinates in which home is zero. Starting from home, follow \(V^b\) and then mark one full orbit of \(H\). This marks the set
\[
 S_b=\{x_H=a,\ x_V=b,\ x_{\rm rest}=0 : a\in\mathbb F_p\}.
\]
Changing the speed of \(H\) at level \(b\) can permute the order of the traversal. The set stays fixed. In a pair of tours, at the \(a\)-th step of the home \(H\) orbit apply \(j\), read and reverse \(j\). The XOR for this excursion equals
\[
 \mathbf1\{d_j(a)=b\}.
\]
Take \(b=d_j(0)\) first. Only mismatches remain unresolved. To name the level of one mismatch, mark the entire \(H\) orbit through its endpoint and read the home \(V\) orbit. Its unique changed index is the unknown level. Test the newly identified level in parallel on the remaining sites. Reverse motion and erase every mark. The calibration path is retained in every cost measure.

If \(d_j\) depends on at most one other factor, testing each other factor individually recovers the entire function. Otherwise, a test holding a second conditioning factor fixed can miss an interaction. This is the same logical obstruction as a balanced higher-order Boolean rule. Exactness here is conditional on the factorization. A later trial can reject it but cannot certify the hypothesis on an arbitrary world.

## Cost and an obstruction

For fixed alphabet and rank, a sweep, a changed-level identification and a mask each cost \(O(p)\) compound actions. With at most \(s\) distinct levels per profile this gives \(O(ps)\) discovery cost using the measured inverse letters. The transient data per comparison are two strings of length at most \(p\), apart from the retained profiles. An individual measurement at every conditioning site costs \(O(p^2)\) in the direct implementation. The old two-dimensional address sweep visits at least \(p^2\) sites even on a uniform floor. These comparisons exclude the common prospective audit, reported separately.

The low-diversity bound is sharp in order for exact discovery in the single hidden reversal family. Run a deterministic subject on a uniform law. If it never applies an affected command in some column, changing only that column gives the identical transcript by induction. No exact all-world answer is possible until every candidate column has been touched with such a command. For a uniformly hidden changed column, a coupled run with at most \(m\) distinct tested columns encounters it with probability at most \(m/p\). This lower bound counts distinct contexts, not travel. For an arbitrary single-site change to a row permutation, even this reduction to columns can fail.

## Preserve the question and shorten the physical audit

Development showed that admission can cost more than discovery. Freeze the following compiler separately. Keep the exact same nominal moves, private random draws, receipt definition, lower bound and stopping rule. Compare it on every earlier evaluation trajectory including failures. Reserve seeds 800–815 for an additional matched test. In particular, a faster compiler should also reproduce any incorrectly admitted map.

* **Word reduction.** Since \(B^{2q}\) is the identity at every site, combine neighboring pulse runs modulo \(2q\). Replace a backward motion by its identified opposite under the explicit global-inverse assumption. This does not substitute a predicted shorter route for an unverified path. No commuting assumption is used.
* **Logical equality by a local edit.** Read home \(z\), run the tested word \(W\). A different bit proves departure. Return by the reverse word. On equality, flip the endpoint, reverse the word and compare the current home bit with \(z\). Exactly one cell was flipped. A changed home bit proves return, in which case one local flip restores the floor. Otherwise physically revisit and erase the remote mark, then come home. This decision is exact even when the model's predicted address is wrong.
* **Shared preparation.** Before validation, for each possible direction \(j\) make the bit at \(o\,g_j^2\) different from home when necessary. Remember only which changes were made. Unwind all changes after the audit, including a failed audit. The nominal miss branch ends there if the forecast is correct. These bits can save the second visit. They do not determine the answer to an ambiguous test. Count every preparation and cleanup tick.

The implementation compares records and trial-by-trial receipts on the two compilers. The equality comparison concerns one receipt per physical test. The number of underlying commands is deliberately different. Coverages before audit are measured independently of its travel.
