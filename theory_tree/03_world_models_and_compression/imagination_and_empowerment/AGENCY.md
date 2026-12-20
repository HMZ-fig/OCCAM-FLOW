# Which actions were mine, and which events matter?

[Three axioms](../../Meta/META_THEORY.md) · [Coupling and motion](EXCHANGE.md) · [Target-dependent decisions](RESPONSE.md)

## A self boundary is a causal interface

From Meta I, reserve a copy of the issued command \(U_t\) at the actuator boundary. From Meta II, account for that register or reconstruct it from the post-update core. The executed motor displacement, external disturbances and other agents' commands are separate random variables. A command may be blocked, and a stationary motor may be carried by another body. In a passive recording without an identified actuator, swapping two exchangeable sources and their hidden ownership labels leaves every observation unchanged. No predictor can infer ownership in both accounts. An externally generated event is evidence. Calling it an intervention requires a known assignment mechanism or an explicit causal model.

Use a randomized motor probe B with alternatives specified by the accessible context S. Record the assignment internally. Remove the outgoing sensor mask from the incoming boundary measurement at each tick. Keep the command copy out of the outcome Y. Require assignment independent of the pre-action state given S and no path from the randomizer to Y except the actuator. Distinct laws of Y under the two assignments then witness an available effect of changing the command. This measures total effects, including outside reactions. It cannot tell whether a particular observed event was entirely self-caused. Evidence of a direct effect would require additional controls.

## How an external event becomes useful

Let F be a pre-action distinction, possibly produced by a different agent, and let \(B\perp F\mid S\) under the probe. Applying the information chain rule twice gives
\[
 \boxed{\begin{aligned}
 G(F\mid S)
 &= I(B;Y\mid S,F)-I(B;Y\mid S)\\
 &= I(F;Y\mid S,B)-I(F;Y\mid S)\\
 &= I(B;F\mid S,Y)\ \ge 0 .
 \end{aligned}}
\]
This is the extra information about the command recoverable from its measured consequence when the context is retained. It does not assert that F is actuated by the agent. If the probe depends on the cue, the last expression must subtract \(I(B;F\mid S)\). Future signals can appear useful by simply copying the action. Test pre-action availability and repeat on a fresh intervention law.

For a fair independent command bit and external bit, \(Y=B\oplus F\) gives \(I(B;Y)=I(F;Y)=0\), yet \(G(F)=1\). A naive filter would delete both signals. Even a causally responsive world can conceal all single-channel control information. If F is truly inaccessible this bit cannot be recovered from Y alone. Conversely a self-generated display echo can carry the full command while changing nothing outside. For nuisance N satisfying \(N\perp Y\mid S,B\) and \(B\perp N\mid S\), the gain is zero for this question. A zero gain is insufficient for deletion because N can predict a later event or matter jointly with another cue.

For nested retained distinctions \(S_j=(S_{j-1},F_j)\) computed before one common probe,
\[
 \sum_{j=1}^m G(F_j\mid S_{j-1})
 = I(B;Y\mid S_m)-I(B;Y\mid S_0)
 \le H(B\mid S_0)-I(B;Y\mid S_0).
\]
This is an accounting order, not a prescribed layered architecture. For \(Y=B\oplus F_1\oplus F_2\) with three independent fair bits, each singleton gain vanishes but their joint gain is one bit. A greedy rule requiring positive gain from every new singleton cannot discover that law. A provisional residual and a joint candidate can. Re-encoding retained evidence cannot add Shannon information conditional on that evidence. A compiled higher-order flow earns its cost by replacing inaccessible history, reducing repeated work or enabling an executable intervention within the deadline.

The [joint proposal analysis](JOINT_PROPOSALS.md) separates posterior evidence, action effects and usable memory. Two reversible dynamics can have identical instantaneous spectra and require different communication at the next update.

## From prediction to choosing

For a fixed attainable measurement criterion \(l\), write \(Q_a(s,f)=\mathbb E[l(Y)\mid s,f,{\rm do}(a)]\), with larger values preferred. Under the same feasible menu and initial state distribution the value of observing F before choosing is
\[
 V_F=\mathbb E_{s,f}\max_a Q_a(s,f)
      -\mathbb E_s\max_a\mathbb E_{f\mid s} Q_a(s,f)\ge0.
\]
For finite menus equality holds precisely when, for almost every s, a common maximizing action exists for almost all its contexts. Subtract the payoff of the best common action from the pointwise maximum. The difference is nonnegative, so a zero mean forces pointwise equality. This is a test of the effect on the decision. It differs from both causal transmission and general predictive benefit. The implementation predicts vector motion only. The experiment compares issued actions by predicted realized travel. No success label, action classifier, reward or value head is fitted.

**Two explicit accounting conventions.** For ideal conditional log codes the forecast saving from F is \(I(F;Y\mid S,B)\). The part also available without knowing the command is \(I(F;Y\mid S)\). The difference is G. Adding G again to the forecast saving would double count it. Use the [edit rule](../../Meta/FINDINGS.md#what-an-edit-can-certify) for the cost, and test decision adequacy separately. One-step screening cannot certify a long-horizon substitution.

## Smallest test

In a passive paired test the motor is held fixed while a different body arrives at one of two speeds. In an active test cross two privately assigned motor directions with two external approaches. For each geometry, render the same present image across all four branches. Only the preceding RGB image indicates which side is approaching. Keep action and external assignments independent and compute information from the full factorial table conditional on geometry. Use root travel in camera pixels, quantized independently of assignment at widths 1, 2 and 4. These are exact empirical menu quantities for deterministic resets with two alternatives on each axis. They cannot estimate a noisy channel from one realization.

Test a frozen predictor on all four branches and select the action with larger predicted optical travel before scoring. Compare the actual mean with the optimal common action and the context-dependent optimum. Suppress the previous observation as an ablation. A further control gives the predictor the other approach history, keeping the present and command fixed. To check disclosure of command ownership, average predictions over the private assignment and measure the additional error when predicting the observed reaction. All branches reuse the calibration and single-pair training protocol. This experiment does not train a hierarchy or demonstrate acquisition of an unknown action interface.

## How much of the context must survive?

In all 192 measured geometries the preferred action changes with the approach and has no tie. For a balanced approach F and any retained code M available to the chooser, let e be the probability of choosing the inferior command. Given geometry S, the correct command identifies F. The binary error indicator thus implies
\[
 I(F;M\mid S)\ge 1-h_2(e).
\]
Include all usable records in M and independent private randomness in the decoder. At zero error, at least one bit must be available, and one bit specifying the preferred branch suffices for this fixed menu. Caching a choice would attain that upper bound without learning a reusable external law. A stronger test must freeze the code before disclosing which continuation menu or downstream receiver will be queried. A feature that survives such rebinding is a stronger abstraction candidate. [Measurements](../results/agency/AGENCY.md).
