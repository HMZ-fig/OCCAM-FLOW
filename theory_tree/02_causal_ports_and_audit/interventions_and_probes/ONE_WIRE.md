# One wire, many actions

## Hypothesis and a falsifiable test

The outgoing and incoming ports each carry one bit per tick. A hidden interpreter is necessary in the weak sense that the world has two response maps \(T_0,T_1\). It need not assign names to compound actions. In one tick there are at most two command choices. With feedback, conditional on a fixed external start and exogenous randomness, the entire outgoing word has at most \(2^L\) possible values in \(L\) ticks. To reliably address \(M\) distinct effects with zero error one needs \(L\ge\lceil\log_2 M\rceil\). Neither bound supplies two independent axes. Identical primitive maps are a counterexample.

**Question.** Can the subject determine the number of independent motions and compile a short return after a persistent edit using this port alone? Test a family of original finite block worlds. No positions, headings, block counts or sensor maps cross the boundary. The memory of the world is the mutable floor. This is one small extension from the [previous seed](SUBJECT.md). Each action is paid. An inverse traversal is a real sequence of commands.

## Assumptions beyond the axioms

* I supplies the cut and the port alphabet. Assume one primitive advances by a nonzero translation at the present phase. Repeating the other changes phase with period \(q\) and toggles the local bit once per wrap. The primitive assignment, period, directions, dimension and initial phase are unknown. The sensor reads the local bit. This is a hypothesis class designed by the researcher. The learner tries to identify a member. A score on this family cannot establish the discovery of arbitrary instruction sets.
* II permits testing a closed sequence without restoring the world externally. Assume a noiseless, stationary memory, a free translation action of an elementary abelian group of prime exponent \(p\), and motion independent of floor contents. In particular a written bit persists and does not change the route. The blank read-only control removes the writer. The motion hypothesis fails for an impassable wall.
* III prices a factorization by the retained word dictionary, periods, and one group address. Cap this description at 384 bits. A future randomized return test must pay the descriptor against a fair response under the same evidence rule as the seed. Separately count every discovery and audit command. The temporary sweeps and path search are also real costs.

## How a one-bit read distinguishes endpoints

First repeat each primitive. A periodic change of the observation once per \(q\) steps nominates a phase pulse. At the pulse boundary call this primitive \(B\) and the other \(A\). Then \(J=B^q\) toggles the current bit and \(B^{2q}\) is an identity. Check the period of an \(A\) orbit both before and after marking a cell. For a prime orbit at least one of the two binary sequences is nonconstant, hence its least period is \(p\). The search has finite limits and rejects inconsistent periods. At the chosen phase let
\[
 g_j=B^j A B^{2q-j},\quad 0\le j<q .
\]
Words execute from left to right. The phase excursions have even total toggle parity at the destination and none at the departure. The \(g_j\) are candidates for transport. Their directions are unknown. Powers with \(A^{p-1}\) instead of \(A\) implement their inverses.

Now follow a tour \(L\) ending where it started, and pay to execute \(J L J\) after it. Compare the two read sequences at matched visits. At an endpoint \(z\) the XOR of readings is
\[
 x(z)\oplus(x\oplus{\bf1}_{z_0})(z)={\bf1}_{z=z_0}.
\]
The subject has synthesized an equality test by changing the world. It works even on an initially blank floor. Repeatability and a localized reversible write are essential. On a uniform read-only floor every command history yields the same observation sequence in every dimension. No algorithm can identify dimension from this sensor in that case.

## When a new axis is necessary

Given independent translations \(g_1,\ldots,g_r\), test a candidate \(g\) followed by a sweep of all products \(g_1^{a_1}\cdots g_r^{a_r}\). Use the equality test above. Exactly one changed reading names the inverse address of \(g\) in the known span. No changed reading means \(g\) is outside the span. Multiple hits reject the current model. For prime \(p\), any nonzero coefficient is invertible, so adjoining an outside element multiplies the reachable count by \(p\). Verify commutators by paid tours. This yields a minimal generating rank for the visited translation subgroup, up to an invertible change of basis. It supplies no inner product. A right angle and a shear have the same algebra.

Within this class a one-pass summary that can return open-loop after any outbound word must distinguish \(p^r\) displacements. If two distinct displacements share the same memory their common return cannot invert both, by cancellation. Conversely the sum of the learned columns suffices. This gives exactly \(\lceil r\log_2 p\rceil\) bits with packed indexing. The bound excludes a fresh search of the floor during return. It does not price the interpreter or word dictionary.

## Which approximation has to be close?

Define the response radius of two starting histories at horizon \(H\) as the supremum, over executable probing policies of length at most \(H\), of the total variation distance between their port transcript laws. A deterministic terminal decoder is an event on these transcripts. Its probability gap is bounded by the radius, by the definition of total variation. If a representation merges two histories admitting an event gap \(d\), the triangle inequality forces some prediction from the shared code to miss by at least \(d/2\). Conversely, exact port equivalence makes every such event agree. This does not require resemblance between the bit patterns of the physical state and the root.

For the measured chart, suppose the measured next-address kernel has a total variation error at most \(\delta\) at every visited history and chosen letter, and the initial address is known. Sequentially couple the two kernels while their addresses agree. At each step the conditional chance of staying matched is at least \(1-\delta\). Thus an \(H\)-letter path can disagree with probability at most \(1-(1-\delta)^H\le H\delta\). This bound needs uniform one-step control. Average prediction accuracy, a successful test at the origin or a single response through a seam cannot supply it.

For an isolated endpoint with a reliable baseline, each of the \(b\) mask comparisons may err with conditional probability at most \(e\). A union bound gives at most \(be\) probability of any wrong label bit, without independence. Errors in the underlying write or inverse trajectory can invalidate the bound by corrupting later starts. These distinctions state precisely what fails when moving to a more general world.

## Experiment before measurement

Seeds 500–507, periods 13, 17, 19 or 23. Include four phases spanning one direction, four spanning two, six with redundant directions, sheared generators, random and blank floors, and blank read-only worlds. The subject is given none of those labels. Test 64 fresh length-48 routes per run. Toggle just the endpoint and restore the initial pose. Charge every primitive, including phase transitions. Require a return within one learned period in compound moves. Compare reversing the route with opposite letters, retaining one axis, and shortest paths in the learned quotient. Audit exact pose and the whole floor after execution in evaluation only. A failed discovery counts against all deployment attempts. Report acquisition cost and failure cases alongside the score. Never count unavailable physical actions as tests.

### Outside the translation hypothesis

After the above measurements freeze a stress test on seeds 520–535. Start with the square and reverse the polarity of vertical motion in one column, leaving every orbit period and inverse letter intact. A local commutator away from the column still vanishes. A loop crossing the column can fail. Compare the admitted factorization with an additional check that tests the commutators at every reachable address before deployment. Count rejections separately from return failures. On rejection one can always physically reverse each primitive using the inferred orders if those orders hold globally. This costs extra actions and does not meet the short deadline. No wall location or orientation reaches either controller.

### A serial way to learn the missing local response

Freeze a new arm after the seam failure. Use seeds 520–535 as development, 600–615 for new blank and textured seams. Require exact recovery of the measured table, no change to the initial floor after fitting, a descriptor within 384 bits, the original prospective admission and the same 64 tasks per seed. Include line, square, skew and redundant letters as checks on the same code. No physical address or direction enters the learner.

**Endpoint identification.** An ordered sweep of \(N\) unnamed sites serves as a provisional index. The assumed inverse excursions let the subject visit each starting site, apply a letter, read its endpoint and undo that letter, all in one tour. Include the empty letter. Record a baseline tour. On round \(k\) toggle each starting site whose index \(i+1\) has bit \(k\) set. Repeat the very same tour. XOR each reading with its baseline and erase this mask by a second visit. The resulting column for each endpoint is exactly its starting-site label. Zero identifies a site outside the sweep. The empty-letter column must reproduce every label or the chart is invalid. Two occurrences at one physical site would have the same column, so this test also rules out aliases. Reject any letter that fails closure or injectivity.

With binary probes one observation per unknown endpoint per mask can separate at most \(2^b\) cases after \(b\) masks. Therefore \(\lceil\log_2(N+1)\rceil\) masks suffice and are necessary for an *isolated* endpoint among \(N\) labels and one outside possibility, with no other relations known. This is a bound on masks in this experiment, not a global bound on commands or on learning a permutation. The world temporarily stores a bit per site and the learner pays for travel and erasure. All motion must preserve the written patterns. A writable tile that changes traversal would void the argument.

**Conditional factorization.** Try orders of the inferred generators in scratch. For each bijective chart fit the measured difference of every letter by a constant or by a function of one chart component with a default and exceptions. Keep the shortest exact description and reject overflow. The intermediate measured table is discarded. An independent action on the whole chart has zero exceptions. A small exceptional set justifies a localized interaction. There is no privileged physical basis. Only the recovered transition table must agree. With a bijective chart, closure and content-invariant deterministic motion, induction on word length transfers that agreement to every finite word. The later private probes are a separate admission condition.
