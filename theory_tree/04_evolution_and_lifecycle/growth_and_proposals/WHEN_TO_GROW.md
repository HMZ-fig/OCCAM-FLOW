# When can a subject afford to experiment?

## Test contract, before the new trajectories

A subject must keep serving requests while its response law may change. It gets one causal port and a private coin. It can write at most six proposals and keep one 384-bit circuit. Keep the [original world, grammar, costs and failure](SUBJECT.md). Every 16 commands form one return attempt, including discovery and testing. Keep the 384 original endpoint indices separately. The original schedule reserves the other 1,152 attempts for learning. Compare schedules on **all** 1,536 attempts. A study of timing requires a comparator with the same simultaneous service, read hypotheses, prospective audit, planner, proposal cap and command count.

* Development uses 42–44 and 103–105. After development, freeze a separate run on 200–211. Use the same 88-bit generator and randomized switch intervals as 103–105. Primary contrast is per-seed return percentage, event timing minus periodic timing. Keep all failures. Require a positive paired mean plus an exact two-sided sign test below 0.05 for a directional timing claim. Report realized searches and timing. A saving in searches cannot rescue a failed primary contrast.
* Controls include the original schedule, periodic service, the same event clock with the original reachability policy, a clock admitting only wandering trials as evidence, and a policy buying fair trials even when they displace a directed choice. Also test permanent disconnection, temporary disconnection and no changes. Treat the first six seeds as development throughout.
* For transfer use the installed PushT simulator and raw RGB in a separate physical feedback test. Declare its intervention and scoring before the measurement. Report any limitations even if the finite case succeeds. There is no main leaderboard claim.

## I. How much is one independent intervention worth?

Fix a history, two feasible commands and the conditional probability \(Q_a\) of a terminal success after command \(a\) and optimal continuation in the internal model. A policy picks command 1 with probability \(p\). Ask how often the policy can first declare a trial and then draw an independent fair command, without changing that policy's marginal probabilities.

**Binary decomposition.** The largest possible mass of fair trials is \(f=2\min(p,1-p)\). Trial mass \(f\) consumes \(f/2\) of each command. Draw a trial with probability \(f\) and otherwise take the more frequent command. This attains the upper bound. With the remainder all on the better command the expected loss relative to best is exactly
\[
  f\,|Q_1-Q_0|/2.
\]
Consequently a model-optimal policy can supply an entire fresh fair trial on a tie. When both commands have different values even a small fair trial rate costs something. This is a claim about the model and a fixed start. A wrong model can rank commands incorrectly and different actions change future opportunities.

**Multiple steps.** Compute ordered pairs by backward induction. The first component is the maximum terminal success probability. The second is the maximum expected count of fair trials while attaining that first component. At a strict preference take the better child. On a tie compare the better child's future count with one plus the mean of the two counts. The decomposition makes the objective linear in \(f\) on the tie, so an endpoint suffices. This avoids spending a free choice now if it would destroy more future choices. No numerical weight mixes return with information. The hypothesis for the finite controller is two inverse transitions on a learned ring, with a symmetric error channel of design rate \(1/8\). This rate is a tolerance, not an estimate from the simulator. Use integer arithmetic for ties. The preceding eight wander moves supply fair trials under the task contract.

## II. Which bits justify opening a search?

Monitor all predictions, including directed execution. Under the explicit reliability hypothesis \(\Pr(E_t=1\mid\text{past})\le q\) on a supported interval, choose \(r>q\) and set
\[
 b_t=(r/q)^{E_t}[(1-r)/(1-q)]^{1-E_t},\qquad
 Z_t=(Z_{t-1}+1/[t(t+1)]) b_t .
\]
Use \(q=1/8,r=1/4\) on movement errors. A private command can remain random while an old model is broken. The receipt is still the measured response against the pre-action prediction. Start at zero and alarm when \(Z_t\ge 1/\alpha_w\), spending half the risk on alarms. Number the monitored observations globally, including across replacements. The conditional expectation of \(b_t\) is at most one. Adding the unspent tail \(1/(t+1)\) to \(Z_t\) gives a nonnegative supermartingale starting at one. Discarding current wealth is permitted. By stopping at first crossing the chance of any such alarm under the global reliability hypothesis is at most \(\alpha_w\). No bound follows for an already misspecified incumbent.

When there is no supported circuit collect a new block. Otherwise open the search on an alarm, or at the next fixed service interval in the periodic arm. The clock needs no change labels. A warning does not authorize a write.

## III. Which tests may buy a write?

A proposal uses the current block in scratch. Test its frozen response only on later, predeclared fair branches. The incumbent and challenger must both predict before the outcome. Use the [same evidence and description test](SUBJECT.md#when-a-circuit-may-change) with the remaining half of the risk, stop at the first sufficient payment, and charge failed searches to the same finite budget. No reset, target ID or hidden transition is available. The observation budget, time in service, search count and installed description are distinct resources.

## Scope and neighbors

Sequential change detection in control has prior work, including [Banerjee, Liu and How](https://arxiv.org/abs/1609.06757). Starting a process at each possible change time follows the [e-detector framework](https://arxiv.org/abs/2203.03532). Here the summable weights target a crossing probability under the stated null. [Information-directed sampling](https://arxiv.org/abs/1403.5556) also trades information against performance. Our secondary count concerns eligible randomized trials. A trial may carry zero information. The empirical question is whether the timing and selection of such trials pay for a finite circuit during service. We do not claim priority for sequential detection, the binary mixture identity or backward induction.

## Revision after the long outage

The first event clock used all six proposals before service returned on seeds 200–204. Its negative control exposed a missing case. A dead channel supplies no reliable incumbent to monitor. A retry timer can spend the entire budget on that silence. Preserve that arm unchanged.

**A receipt for renewed influence.** While waiting with no law, issue fair commands. In scratch take read maps from the last failed search window and freeze them before observing new commands. For every current read \(Y^i\) and every parity \(f\) of zero, one or two delayed read bits among the last three transitions, count agreements of \(A_t\oplus f(H_t)\) with \(Y_t^i\) in either orientation. There are \(M=2k[1+3k+\binom{3k}2]\) tests for \(k\) reads. Under conditional disconnection each hit is fair given the past, even for a deterministic movie. With \(h\) hits in \(n\) trials the likelihood ratio is \(1.5^h\,0.5^{n-h}\). The product is a nonnegative martingale under the null. It suffices that
\[
 h\log_2 3-n > \log_2(Mj(j+1)/\alpha_d)
\]
in block \(j\). A union bound covers all blocks and directions. Check every 64 complete receipts within each 512-trial block. Use a fresh block after a miss, never reorient on the test answers. This opens a search. A separate future audit still has to pay the whole bill. A conditional effect orthogonal to all tested parities can escape this test. In particular, restricting a test to the empty parity misses a balanced hidden reversal.

**Costs.** One extra read extraction from the discarded fit buffer on entry to dormancy, one history word for each valid movement and a packed count scan. Charge the extra work separately. Allocate 0.0025 to each of the two warnings and 0.005 to admission. Retain one initial full fit at birth and the original cap of six. Keep the old event results and primary contrast untouched.

**Fresh test after revision.** Seeds 300–307. Compare periodic, event, empty parity and full wake on ordinary switch, a permanent null, a long outage spanning the second change, and an outage with the first masked channel throughout. Both outages start and end at newly drawn times in [11200,12400) and [18700,20700). Add a pure two-history XOR recovery check. Score all attempts, completed attempts entirely after reconnection, actual readmission times with misses, searches and scratch scans. No extra search when the known horizon is near.

## From a bit ring to real camera feedback in the PushT simulator

**Scope.** This transfer task changes the observation and actuation model. It tests whether the two timing decisions still help a controller receiving RGB from contact dynamics. It does not test goal-image block placement. Use the repository's [PushT loader](../benchmarks/physics.py) with stable-worldmodel 0.1.1, 96 by 96 RGB, action markers and target hidden, one initialization per run. Only the current and remembered RGB frames enter the subject. Discard rewards, done flags, contacts, coordinates and proprioception. Ignore task termination to maintain one path. No undo is available.

The world applies an unreported random signed impulse of magnitude 0.32 along an axis fixed randomly for the run. The subject sees views \(X,Y\) before and after this disturbance, chooses one command bit and receives \(Z\) after its own impulse. Both impulses use one active tick followed by six zero commands. Use normalized task-independent recovery with the integer criterion \(2d(X,Z)<d(X,Y)\) on whole-frame bit Hamming distance. Zero motion counts as failure. Also measure how often the emitted command caused an impulse opposite to the disturbance, using the simulator adapter only after the run. This secondary measure distinguishes a bad visual instrument from poor command selection. The response bit is computed inside the subject from RGB. No task outcome enters the engine. The changing external actuator sends \(A_t\), then \(A_t\oplus A_{t-1}\), then \(1-A_t\) to the engine. The physical sign convention and switch times stay outside the subject.

**Additional assumption.** Some displacement is recognizable through a stable antisymmetric overlap of two consecutive bit fields. A port word has 24 bits per pixel in serialization order. For each nonzero shift \(l\) of pixel indices on this circular tape define
\[
 R_l(X,Y)=\mathrm{popcount}(X\land \mathrm{roll}_l(Y))
          -\mathrm{popcount}(Y\land \mathrm{roll}_l(X)).
\]
Swapping the input frames negates this statistic exactly. Search one representative of each pair \(l,-l\). Use the sign of this integer, optionally XOR the preceding command, and fit one polarity bit. The forecast is an XOR correction to the current command just as in the finite study. This hypothesis introduces a specific prior on serialized shifts. A superposed or spatially varying displacement can invalidate it. Fourier evaluation accelerates discovery only. Verify its integers against direct bit operations. The installed model uses one index, a polarity, a memory switch and the previous command if needed. No pretrained parameters.

**Protocol.** Use 1,536 disturbance and response pairs. Draw change indices uniformly in [410,570) and [940,1100). The first development seeds are 42–44. Fit from 48 records, then use up to 160 future private fair commands. Keep the same positive prospective lower bound above description length, a cap of six searches, and the same incumbent comparison. A new law on the same read must pay for a paired improvement while its incumbent remains supported. The warning uses \(q=1/8,r=1/2\) for visual return failure. A single binary action to recover a disturbance offers no guaranteed free tie. Pay for private trials with service when required. Every pair counts including testing. Compare event timing, fixed 256-pair intervals, a frozen controller, a memory-free event fit and fair commands. The same visual rule, success criterion and simulator budget apply. Freeze fresh seeds only after development. Report all development failures.

### Repair after the RGB development failures

The first event schedule scored 1310, 467 and 465 recoveries out of 1536 on seeds 42–44. On 43 and 44 the last perturbation with visible bit change came at zero-based indices 767 and 934. The camera can stop supplying evidence along an exploration path. The observed tape alone cannot establish the physical cause. Keep all attempts. No resets or return to a checkpoint.

**A conditional shortcut with an observable error bound.** Define two potential binary receipts \(Y^0,Y^1\) for one realized start and exogenous randomness held fixed. For the observed pair \(A,Y^A\) define \(B=A\oplus Y^A\). If \(Y^1=1-Y^0\), then \(B=Y^0\) irrespective of the execution policy. Otherwise the inferred other receipt is wrong. Thus the exact probability of imputing the wrong opposite branch equals the complement defect \(\Pr(Y^0=Y^1)\). For any predictable binary forecast \(b\), a private fair trial gives
\[
 \Pr(Y^0=Y^1\mid H)\le 2\Pr(A\oplus Y^A\ne b\mid H,\mathrm{fair}).
\]
On equal pairs precisely one fair command errs. The constant two is sharp. No simultaneous access to the two branches enters the algorithm. The estimate only concerns starts drawn for monitoring. Bad forecasts can loosen it.

For a sequence of fair audits let \(E_i\) indicate an error and \(p_i\) its conditional probability. At any stopping time, except with probability \(\alpha\),
\[
 \sum_i p_i \le [\ln(1/\alpha)+\sum_i E_i]/(1-e^{-1}).
\]
Indeed the conditional expectation of \(\exp((1-e^{-1})p_i-E_i)\) is at most one by \(1-x\le e^{-x}\). Multiply these factors and stop. Report twice the bound per trial, capped at one. This does not prove universal complementarity.

**Interpreting a failure as new data.** Keep the original paid visual read. The correction from a subsequent receipt is \(A\oplus Y^A\oplus b_{\rm live}\). On the extra hypothesis above, a directed success supplies this observation as well as a failure. For a bounded family of all 16 Boolean tables on the previous two issued commands, mix with a uniform restart of mass \(1/(n+1)\) after \(n\) repair observations, then predict by the majority posterior for the current input. Weight consistent tables by 7 and inconsistent ones by 1, the declared error odds. Project the posterior to a 65,535-count simplex by largest remainder. Initially trust the paid law. This calculation is a design approximation to a switching model. A reversible world does not imply that model.

Post-admission updates are provisional filters conditional on complementarity. They cannot certify a new causal edge. Declare an independent fair audit with probability 1/16 before issuing the command, and track its failures separately. A strict matched alternative stores the most recent correction at each of the two values of the previous command. A shorter one stores only the last correction. The latter controls distinguish the value of the observation from a particular filter. All three keep the initial visual audit and the same subsequent randomization. Also measure a version without subsequent fair audits, which cannot support the defect bound. Retain all original camera comparators. The initial physical action exposure is still a vulnerability.

**Freeze for camera seeds 400–404.** Keep all nine arms, six-search cap, 1,536 responses per seed, interventions, disturbance timing and receipt as specified. The two-cell last-correction lookup won among the monitored development filters. Treat it as the strongest monitored competitor. The unwatched filter has a different audit budget. Report raw counts, visible changes, opposite commands, directed and all-attempt success, number of search starts and a pointwise 95% upper bound on the conditional complement defect from subsequent audits per run. Count every blank or unchanged camera failure.
