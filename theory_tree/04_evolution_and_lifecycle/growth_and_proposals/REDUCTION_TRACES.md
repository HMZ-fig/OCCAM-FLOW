# Can several reductions use the same simple world?

## Scope

Three questions have different answers. Can different worlds use one interpreter? Can two actions of one world become simple in different coordinates? Can all the actions be replaced by those of a single simpler world after forgetting the translators? A positive answer to the first two can coexist with a negative answer to the third.

**I fixes the experiments.** Compare answers to the same realizable commands with the same deadlines and meanings of the physical readout. In the experiment below the question is motion of a writable site after a word of compound actions. The single-bit marking test makes equality of sites an operational distinction. We assume stable reversible motion, persistent marks, a known compound alphabet learned at acquisition, and the two transverse cycle families in [the measurement experiment](ALTERNATING_TOURS.md). Each motion has a positive letter and its inverse. We compare aligned sites. We do not approximate the hidden environment as a whole.

**II keeps the translation record.** For each generator \(T_i\), index the starting point of each learned cyclic fiber by zero and count along that fiber. Let \(\alpha_i\) send a site to (fiber, count). All cycles have length \(p\). The ordinary shift \(\sigma(f,k)=(f,k+1\bmod p)\) now gives
\[
 T_i=\alpha_i^{-1}\sigma\alpha_i,\qquad P_{ji}=\alpha_j\alpha_i^{-1}.
\]
A run of signed letters on axis \(i\) uses the sum \(h\) of their signs in \(\sigma^h\). Keep the current index when the next letter uses the same axis. On an axis change apply \(P_{ji}\). Decode at the end. Expanding the definitions cancels intermediate charts. The result equals the original word for any length. For an intermediate observation decode at its own tick. Skipping intermediate outputs is permitted only when the question asks for the endpoint. This is a second realization of the [overlap law](../../Meta/FINDINGS.md#when-a-local-frame-can-carry-a-shared-law). A compiled action still has its original physical cost.

The actual invariant is smaller than the chart table. Another chart for the same letter has form \(C_i\alpha_i\) with \(C_i\sigma=\sigma C_i\), since both charts conjugate that letter to the shift. The transfer then changes to \(C_j P_{ji} C_i^{-1}\). Conversely any such change preserves all physical answers with the corresponding input and output translators. One cannot discard the whole transfer merely because each local formula has become trivial.

**III prices what remains.** Fix a declared distribution over aligned starts, worlds and probe commands, and a finite port answer \(Y\). Let \(S\) be the carried common state and \(R\) the trace or context record. For optimal logarithmic codes the saving from retaining that record is exactly
\[
 H(Y\mid S,A)-H(Y\mid S,A,R)=I(R;Y\mid S,A).
\]
An unobservable world index cannot be supplied for free. A route generated entirely from \(S,A\) and private coins has no extra conditional information about a fixed future answer independent of those coins given \(S,A\). It may still save computation. A physically acquired chart, pending history or additional observation can supply new information. Its costs must be included. For nested deterministic summaries \(S_{k+1}=f_k(S_k)\) of the same input \(S_0\), the exact predictive loss is
\[
 I(S_0;Y\mid S_m,A)=\sum_{k<m} I(S_k;Y\mid S_{k+1},A).
\]
This is the chain rule on one common distribution. It excludes the cost of updating the new summary. For that cost use the [separate successor-state identity](../../Meta/FINDINGS.md#can-a-shorter-theory-succeed-where-its-intermediate-model-fails). Switching among non-nested routes requires a common test, not this telescoping identity.

## What extends to any finite reversible world?

Under I, at the full dynamical state of the finite world each letter is a permutation. For one letter, start at an unlisted state and follow it until a state repeats. Injectivity forces the first repeated state to be the start. Remove that cycle and repeat. Thus for every letter \(a\) there is an index \(\alpha_a\) and a list of lengths \(l_{a,c}\) with
\[
 \alpha_a T_a\alpha_a^{-1}(c,k)=(c,k+1\bmod l_{a,c}).
\]
The same successor interpreter works for all letters and worlds. To switch letters one must still supply \(\alpha_b\alpha_a^{-1}\), the initial address, the lengths and a compatible port reader \(\psi\alpha_a^{-1}\). Different cycle types cannot be conjugate to a single fixed permutation, since conjugation preserves the return times. This is an existence result on the full state. A partial observer need not have a way to identify or update those addresses. Untracked bath or time variables may be necessary for reversibility.

**The common part can be cheap while its interface is expensive.** Even with a single length \(N\), hold the first letter fixed to one cycle and allow the second to be any \(N\)-cycle on named states. There are \((N-1)!\) possibilities. When the port tests can distinguish these transitions and states are aligned, any fixed-width lossless distinguishing record costs at least \(\lceil\log_2((N-1)!)\rceil\) bits in the worst case. A switch table can contain almost the entire problem. If the allowed questions erase distinctions, count the distinguishable answers instead.

**Which parts of an approximation should be improved first?** Fix an open-loop word with \(m\) maximal runs. Suppose charts and final readout are exact and only the switch tables are approximate. Couple true and approximate runs from the same starting address. Until their first different lookup the two trajectories agree. If \(\mu_j\) is the true arrival law at switch \(j\), then
\[
 \Pr(\widehat Y\ne Y)\le
 \sum_{j=1}^{m-1}\mu_j\{x:\widehat P_j(x)\ne P_j(x)\}.
\]
Every first mismatch lies in one of those events, proving the bound. For uniform aligned starts and permutation dynamics these measures are uniform. For new tasks or a controller selecting actions from history, the visits can concentrate on a rare exception. The formula prices the arrival distribution of the specific task. It suggests revising a translator on a frequently visited conflicting set before adding capacity everywhere. Its unknown true frequencies still require port evidence.

## A lower bound on a common flat world

Let \(d(F,G)=\Pr_{x\sim{\rm Unif}(\Omega)}[Fx\ne Gx]\) for permutations of a finite set of sites. It is invariant under a common left or right permutation. If a candidate pair \(U,V\) commutes in one common frame, then
\[
 d(FG,GF)\le d(FG,UV)+d(VU,GF)
 \le 2[d(F,U)+d(G,V)].
\]
Thus in *every* common relabeling at least one single-motion error is at least \(d(FG,GF)/4\). The word-order defect is detectable by walking one path and then the inverse of the other and testing the starting mark. Splitting the reduction into arbitrarily many steps cannot remove this obstruction. Different assumptions are needed for nonuniform starts or noninvertible transitions.

## An adjacent edit with a known price

Within one cycle let \(L\) take the ordinal position to the measured coordinate. The motion is \(L\sigma L^{-1}\). Replace \(L\) by \(\tau L\), interchanging only two output addresses in that cycle. The updated motion is \(\tau T\tau^{-1}\). For any signed power \(h\),
\[
 d(T^h,\tau T^h\tau^{-1})\le 4/|\Omega|.
\]
A change requires a moved input or an output in the two swapped addresses. A word with \(b\) contiguous blocks of the affected letter has endpoint change at most \(\min(1,4b/|\Omega|)\) by telescoping those blocks. This pays for changes of context and reuse. A block of repeated letters does not pay once per step for this particular conjugation. A worst-case deterministic distinction, in contrast, can jump to one at a single affected site.

Sorting each \(L\) into the identity by transpositions yields a reduction to ordinary shifts, one two-address change at a time. It is lossy if the corrections are discarded. With the corresponding transport retained the same edits are changes of coordinates and can be exact. Endpoint error on a fixed menu is checked against the original, even when every adjacent cost is small. No theorem identifies a universal low-cost simple world for arbitrary environments.

## Retrospective measurement

Replay the 80 new canonical programs from seeds at least 1000, using the installed descriptions only. No privileged simulator coordinates or new actions. Enumerate each address as a start and use the same 64 outbound 48-letter requests per run as in deployment. Report maximum single edit as a fraction of the entire address space for the affected positive letter, mean final one-letter disagreement over both axes, the order obstruction, and terminal disagreement of the uncorrected grid. Check the carried-transfer interpreter on every requested word and start and verify both orders of removing the two families of permutations. These are exact computations about learned programs, not independent physical evidence. The original graph checks are reported separately.
