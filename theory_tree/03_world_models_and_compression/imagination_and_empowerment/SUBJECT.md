# One subject in a finite visual world

**Revision after the first replay.** The first reader connects two never coactive
sites if both directions have been observed. Finite coverage can join unrelated
groups. For a source with visit set \(V_i\), form \(H_{ij}=\{t\in V_i:X_{t+1,j}=1\}\).
Keep a link only if some other successor has support exactly
\(V_i\setminus H_{ij}\), and require the reverse link to pass its own check.
This follows from the exclusive successor hypothesis and requires no position
labels. A missed transition, an occlusion or an accidental complete cover can
still falsify the reader. Preserve the first reader as the loose ablation.
Seeds 42–44 and 100–102 informed development. For an additional frozen check
use seeds 103–105 with 88 input bits, two changes drawn independently in
[5000,9000) and [13000,18000) by a separate generator seeded at 909007 plus
the seed. Keep the original controller and six cycles, with every visit scored.

**Question.** Can the root discover which part of a changing image it can affect, remember what reverses its actions, and restore part of a previously seen image? A single world supplies the pixels. The only path between world and self is a root that carries an image in and one bit out. The self starts with no readers, no correction and no description of the world. Every retained circuit and pixel address belongs to the self.

## Contract before measurement

* **I, port.** Commit a read, issue a private fair bit through the root, then observe the next image. The image has no response label. Hypothesize that some mutually exclusive sets of changing lines admit two reciprocal successor choices. Recover such sets from coactivity and observed transitions, then reuse the [transport alphabet](../model/pb_transport.py) to orient the choices consistently. An arbitrary reversal of the alphabet is allowed. A missing successor, occlusion or merged component can defeat this read. Never fill in geometry from the simulator.
* **II, memory.** The root holds the current frame. The self can retain the sign of an observed transition and pay for delayed copies. It can keep one earlier image to pose a question. Price address tables and every carried sign with the [circuit](../model/pb_seed.py). The environment moves by permutations controlled by a single bit, with an initial finite tape for independent motion. Check its inverse after the run. Treat the learner's ordinary Python updates, replay log and a physical reversible implementation separately.
* **III, growth.** For each discovered read \(j\) the observed movement is \(Y^j_t\). Fit a correction \(f_j(H_t)\) to \(A_t\oplus Y^j_t\), where the inputs end at the last completed transition. Use the existing two-input and joint search, constant corrections and a same-address refit when available. Charge the whole candidate including every auxiliary read. Test only the selected complete program on later trials. A support channel can earn its place through the joint comparison without being individually controllable.

For a fixed draft predict \(Y^j_t=A_t\oplus f_j(H_t)\) with probability \(3/4\), against the uniform reference. The log saving in bits is \(\log_2(3/2)\) on agreement and \(-1\) otherwise. Under a fair command independent of the starting history, an action-independent read agrees half the time in conditional expectation, so its expected saving is negative. This includes an unpredictable autonomous mover. A real effect can also fail this conservative code. Use the [one-path bound](../../Meta/FINDINGS.md#learning-on-one-path-without-resets) with a summable error allocation. Charge an edit against an operating incumbent on the same question. Favor staying on ties. A response that ceases to beat chance can lose its lease. No claim of a unique object decomposition follows.

**Acting on the learned law.** Store an old image, wander, then try to recover the old reading at a fixed deadline. Use only the learned transition graph and the predicted correction. Backward reachable sets give a feasible next branch. The environment never receives the stored image or the choice of question. This is an explicit purpose for the seed. All certification data exclude directed return attempts. No observation score, hidden state or task outcome trains the planner.

**Failure conditions.** Compare real terminal returns against blind actions, a reader without older motion and the same learned controller deprived of its delays during execution. Keep failed discoveries in the denominator. Test a disconnected actuator and permuted sensor addresses. Require exact replay from the port transcript. Score the externally controlled part separately from the self's selected part. A wrong read cannot credit itself by choosing a conveniently stable target.

## What actually crosses the cut

Let \(X_t\) be the incoming bit field and \(A_t\) the command. The [world](../benchmarks/bit_world.py) contains the moving field, its fixed wiring, a clock and finite tapes. No external physics engine supplies positions or laws to the [subject](../model/pb_subject.py). The clock advances on every command. Write the two sides of the interaction as

\[
(S_t^+,A_t)=D(S_t,X_t),\qquad
(W_{t+1},X_{t+1})=T(W_t,A_t),\qquad
S_{t+1}=U(S_t^+,X_t,A_t,X_{t+1}).
\]

The root owns the current image and enforces one outstanding command. The physical cut is the argument list of \(T\). The runner retains a separate transcript. A second subject given the initial private seed and just the sequence of received images must reproduce every command, intention and edit. The world must invert each realized fixed-action transition. These checks give two different guarantees. Ordinary learner updates can overwrite Python objects. An exact physical realization of the learner would also need to account for discarded bits.

## A masked effect can have zero marginal action information

Assume a fair independent command, a balanced binary correction \(B_t=f(H_t)\) determined by completed history, and independent noise \(N_t\sim{\rm Bernoulli}(p)\). Let the response of one discovered read be

\[
Y_t=A_t\oplus B_t\oplus N_t .
\]

Marginalizing the balanced correction gives a fair response for either command. Conditioning on history leaves one binary symmetric channel, up to a possible reversal. Hence

\[
I(A_t;Y_t)=0,\qquad I(A_t;Y_t\mid H_t)=1-h_2(p).
\]

This gives a direct reason to propose auxiliary memories jointly with the target. A read can be useless as a target and essential for action. For a desired branch \(M_t\), the command \(A_t=M_t\oplus\widehat B_t\) misses it with probability
\(p+(1-2p)\Pr(\widehat B_t\ne B_t)\) when the error is independent of the fresh noise. A private fair \(M_t\) keeps the command fair in discovery and audit, even with a wrong correction. A directed return has a different command distribution. Its performance is measured separately.

The identities use an ensemble with the stated independence. A deterministic seeded transcript alone cannot certify that ensemble. The code never tests for a named object or evaluates mutual information from hidden world bits. A fixed forecast with error frequency \(e\) saves on average
\(\log_2(3/2)-e\log_2 3\) bits per trial. Positive saving already needs \(e<0.3691\) before paying for uncertainty and storage. Weak effects can go undetected.

## When a circuit may change

Let \(L_j\) be total saving on the fresh audit of proposal \(j\), \(V_j\) the sum of squared half-ranges of the increments and \(b_j\) the complete candidate bill. The [existing evidence routine](../model/pb_online.py) uses

\[
a_j=\frac{0.01}{3j(j+1)},\qquad
r(V,a)=\sqrt{(V+1)[\ln(V+1)-2\ln a]}.
\]

One audit buys the candidate only if \(L_j-r(V_j,a_j)>b_j\). A supported incumbent on the same target also demands that the lower bound on the paired difference exceed \(b_j\). A different target can replace it only after loss of support. An incumbent whose upper bound is negative expires. The three allocations cover the draft, incumbent and paired comparison under the sequential assumptions. The receipt concerns these audit steps. Nothing guarantees that the next step shares their law.

The 384-bit cap applies to the logical installed description, its address lists, carried signs and delay registers. The root frame, remembered image, private randomness, program interpreter, counters, discovery scratch, concurrent trial circuit and external log are separate. The packed discovery history alone costs \(1537w+1536\) bits at width \(w\). Computing the search and storing Python objects cost more. One installed law is allowed at a time. Its auxiliary reads, logic gates and delays can grow or shrink. The schedule, read family, candidate grammar, confidence level and desire to return are explicit design choices.

[Measurements, implementation and replay](../results/subject/REPORT.md)
