# Keeping a causal port open

[Meta](../../Meta/META_THEORY.md) · [Ownership of commands](AGENCY.md) · [Delayed query](LATE_QUERY.md)

## The agent inside the world

A world transition takes the states of all coupled processes, including the controller, into their successors. The cut at the actuator identifies a direction in this transition that the controller can vary. A mechanical impulse has components, duration and an application site. The sending port and issuance time belong to its record. Force at the receiver can mix several impulses. Two physically identical impulses can arrive through different ports, and an issued command can transmit no force at all. Treat other people's actions as observed evidence unless their assignment is known. No source tag is required for every object.

A coupling is the dependence of the joint transition on its inputs. A probe is a feasible variation through a coupling, together with an observation and a time window. Its operational signature is a **family** of laws
\[
 W_h^{a,e}(y\mid b)=P(Y=y\mid h,{\rm do}(a),{\rm do}(b e)).
\]
Here h is the available history, a is today's command and b is tomorrow's independently randomized signed pulse along e. The observation is a physical measurement beyond the outgoing port. The family measures the whole path to the instrument, including indirect paths. It cannot identify every internal edge. An effector can also alter the coupling itself, for instance through a grasp.

Fix the instrument, admissible continuations, and precision before looking for abstractions. Responses r and r' following the same prefix and action are interchangeable for this experiment exactly when their resulting histories yield the same laws for all its continuations. Pool exact equals. Use a costed approximation for near equals. For a full sequential state include every feasible future action word and its joint observation transcript. Equality of these laws survives appending a common action and positive-probability observation by conditioning the joint law. Single-step equality alone lacks this property. A finite sample supports a test over a restricted family only. This specifies which distinctions to learn without hand-labeling events as collisions, switches, noise or self-motion.

## What vanishes when reactions are merged?

Take a fair independent bit B, condition throughout on the common image, menu and axis, and let M be a message computed from H before these questions. For a fixed decision \(a=a(M)\), write \(W_H=W_H^{a,e}\) and \(J(W)=I(B;Y)\). Then
\[
 \boxed{\ \mathbb E J(W_H)-\mathbb E J(\mathbb E[W_H\mid M])
             = I(B;H\mid Y,M)\ \ge 0 .\ }
\]
Apply the chain rule to \(I(B;Y,H\mid M)\) in both orders using \(B\perp H\mid M\). The first term uses privileged knowledge of the past. Only the second is available to a receiver with M and this instrument alone. Equality requires identical posteriors of B given each shared output within a cell, on overlapping supports. With equal prior mass, a perfect channel and its bit complement each carry one bit while their mixture carries zero. Storing only how many bits a coupling transmits can destroy the entire usable effect. Conversely, appending independent sensor noise leaves the posterior unchanged. Under a different continuation that noise may become informative.

For any proposed cell C of equally likely histories define the optimal loss in bits per opportunity, weighted by its frequency,
\[
 \ell(C)=\frac1{|H|}\mathbb E_q
 \left[\sum_{h\in C}\max_{a\in q} J(W_h^{a,e_q})
 - |C|\max_{a\in q} J\left(|C|^{-1}\sum_{h\in C}W_h^{a,e_q}\right)\right].
\]
Set the empty cost to zero. Both maximizing a common action and losing information about its effect can hurt. Use this loss in the same [finite partition bound](LATE_QUERY.md). A decoder using a prior over pasts must mix the predicted **channels** before computing information. For the separate immediate travel question it should average predicted travel before choosing. In neither case is a single typical past guaranteed to be adequate.

## Two different questions about the same reaction

A current reaction is both an answer about the preceding pulse and evidence for the next decision. Let the physical reaction be R and a local compression be \(Z=f(R)\). For the first question, under a fixed prior and accessible context S,
\[
 I(B;R\mid S)-I(B;Z\mid S)
 =\mathbb E_{S,R}D_{\rm KL}\big(P(B\mid S,R)\Vert P(B\mid S,Z)\big).
\]
This follows by conditioning on the deterministic statistic. Group by the same posterior on its support. For a full-support prior and fixed s this means proportional likelihood vectors over b. For the second question, let \(H=(S,R)\) and compute the future channel cell cost above. The difference between these criteria is physical. In \(R=(B,N)\) with independent fair N, retaining B answers the first question exactly. If tomorrow's readout is \(Y=B'\oplus N\) for an independent new pulse, retaining B loses the entire next bit. Conversely N preserves that bit and loses all evidence of the first pulse. If the requirement covers both, the four pairs must remain distinct in this example. Neither singleton is intrinsically noise. One need not store a semantic name for either bit.

**Exact split test.** A cell has zero future loss if and only if for each supported menu there is one common maximizing action for all its histories *and*, for that action, the posterior of tomorrow's probe agrees on shared outputs across these histories. Indeed for any common action subtract and add the sum of its conditional informations before mixing. The first gap is the sum of the individual opportunity losses. The second is the conditional information identity above. Each must vanish. For preserving every action, test every action rather than just the winners. With incomplete support, compatibility on intersections need not be transitive. Check a whole cell. As a result a minimal memory for a menu can be nonunique and need not be a persistent state for another menu.

## Persistence and its limit

A one-tick test of persistence asks how much influence remains *after* committing to an action. A finite-horizon extension could ask for the probability of maintaining a specified control floor and the observer's required memory and resource slack throughout a horizon. The time, floor, interface and admissible recovery gaps are part of that question. A locked joint may temporarily remove control while protecting the controller against an impact. A private blinking light can sustain a channel while the body loses its other functions. No task-independent survival preference follows from the three axioms. The current experiment tests one future instrument and no more.

### Which control remains available after maintenance?

A probe that can override the controller measures the physical channel. A voluntary command must also preserve the installation's ability to continue. Fix a public history, a receiver with an unmasked external reading and two programs selected by a fresh fair bit. Define \(\mathcal P\) as the feasible pairs under the physical menu alone. Let \(\mathcal P_{\rm keep}\) be those meeting the stated continuation contract, including any promised recovery deadline. Then
\[
 d_{\rm keep}=\sup_{(\pi_0,\pi_1)\in\mathcal P_{\rm keep}}
 {\rm TV}(W^{\pi_0},W^{\pi_1})
 \ \le\ d_{\rm plant}=\sup_{(\pi_0,\pi_1)\in\mathcal P}
 {\rm TV}(W^{\pi_0},W^{\pi_1}).
\]
Report infeasibility separately if no continued operation is possible. For a nonempty menu the best fair-bit recovery is \((1+d)/2\) with the optimal receiver. The comparison needs a common physical start distribution and an explicit rule for mixtures. A test allowed to violate the contract can upper-bound what remains for the agent.

For example, in the [binary exposure calculation](../../Meta/FINDINGS.md#can-physical-exposure-force-control-even-with-a-free-sensor-return) suppose the earlier cue is known, the receiver sees the exposure flag, and the only constraint at this one decision is an average exposure probability at most \(\epsilon\le1/2\). If \(p_b\) is the exposure probability chosen under bit \(b\), the measured separation is \(|p_1-p_0|\). Its maximum is \(2\epsilon\) under the average constraint and \(\epsilon\) if each command separately has to meet the cap. With deterministic choices and an average cap strictly below \(1/2\), the maximum is zero. Randomized achievability requires access to the stated coins. A physical entropy ceiling can imply such a cap without making every load-feasible policy realizable.

For a visual flow model the relevant comparison is between admissible **policies**. A large action derivative can identify a dangerous disturbance while leaving no discretionary action. Compare held-out external delivery and actual loss of the required interface on the same starts. Charge every sensing route, including a camera or a submission command that stays active when another actuator freezes. No entropy-load bound follows just from a large latent residual, a small feature rank or a neural width restriction.

### Does a visual distinction buy a usable command?

**A risk-sensitive test for the root.** [A guaranteed choice](../../Meta/FINDINGS.md#what-does-a-theory-have-to-preserve-for-a-guaranteed-choice) requires disjoint possible receipts. [Allowing rare failures](../../Meta/FINDINGS.md#does-the-separation-survive-a-small-chance-of-failure) changes that prediction. For finite visual trials, fix a start distribution, an external sensor record \(Y\), an observation deadline and a check \(G\) that the required interface remained usable. Let a fresh uniform instruction \(J\) select one of \(m\) policies in the same installation. It enters through the root. No goal label, action log or private state goes to the receiver. A fresh instruction is an experimental input independent of the start, and \(G\) is an external check. Neither is a reward head.

Write \(q_j(y)=P(Y=y,G=1\mid{\rm do}(\pi_j))\) and \(p_j=\sum_y q_j(y)\). Keep these masses unnormalized. At this cut the best joint probability of a correct receipt and continued service, and the best such probability without reading the receipt, are
\[
 S^*=\frac1m\sum_y\max_j q_j(y),\qquad S_{\rm blind}^*=\frac1m\max_j p_j .
\]
Choose the best label at each word for the first identity and one label for the second. For a fair binary instruction the advantage is
\[
 \boxed{S^*-S_{\rm blind}^*
    =\frac{\|q_0-q_1\|_1-|p_0-p_1|}{4}.}
\]
The absolute difference of survival probabilities is deducted because a constant guess can already exploit it. If one instruction always destroys the apparatus and the other always succeeds, a perfect score on surviving episodes alone coexists with zero advantage. Report the two service rates, joint success, advantage and failure counts separately. A decision can be safe yet convey nothing.

**One continuous path.** Register nonoverlapping tests at available cuts. For a particular actor freeze a decoder \(D_t(Y)\) and a finite comparison menu of \(C\) guesses \(c_t\) using only information available to the receiver before the new message. They can depend on earlier completed trials. Draw \(J_t\) independently after registration. For each guess record
\[
 X_t(c)={\bf1}_{G_t}\,[{\bf1}\{D_t(Y_t)=J_t\}-{\bf1}\{c_t=J_t\}].
\]
Treat a failed deadline as joint failure and record it, including any interruption. For a fixed number \(N\) of completed tests with observable failure status, the minimum empirical mean over the menu minus
\[
                        \sqrt{2\ln(C/\alpha)/N}
\]
is a simultaneous lower bound at confidence \(1-\alpha\) on the tested decoder's mean advantage over the best listed guess in conditional expectation along those starts. Condition before each draw, use the exponential bound for a variable in \([-1,1]\) and union over guesses. The menu must include all constants to compare with the best constant. A finite menu cannot represent unrestricted history-dependent guessing. A fixed decoder gives a lower bound on best decoding. Lack of evidence for that decoder does not upper-bound every decoder. For optional stopping use [sequential accounting](../../Meta/FINDINGS.md#learning-on-one-path-without-resets). Do not condition away loss of the ability to collect the remaining tests.

**Which operator to grow.** The [delayed four-step law](../../Meta/FINDINGS.md#can-the-timing-of-uncertainty-itself-carry-an-instruction) suggests a specific comparison. Separate a current read, an otherwise identical read given a retained earlier reaction, and a rival that changes only the fixed mapping of the current read. Match what all other inputs, buffers and clocks reveal. To compare on common reached starts, assign the tested programs before the fresh instruction with logged positive probabilities and account for the assignment, as in the [one-action test](../../Meta/FINDINGS.md#what-can-one-tape-establish-about-an-incoming-load). A reproducible gain from the retained reaction over the tested current reads justifies investigating state. A change of prediction law that helps on later independent contexts suggests a reusable program edit. A failure of restricted competitors proves no general lower bound on all current-frame functions. The [rank result](../../Meta/FINDINGS.md#how-many-choices-does-a-shared-unknown-parameter-cost) requires actual equations on responses and common knowledge of which equations were obtained. A feature covariance rank alone does not meet those premises. This is an analytic protocol for a declared instrument. No visual result is inferred from the binary construction.

**How precise must the theory be?** Fix the same implementable policy and decoder menus in a model and in the physical trial. Let \(M_W(\epsilon)\) be the largest number of equiprobable instructions with joint failure at most \(\epsilon\) under law \(W\). Include a separate failure symbol in each receipt law. If the total variation error between model and world is at most \(\delta\) for every eligible policy at the chosen horizon and starts, then for \(\delta\le\epsilon\le 1-\delta\)
\[
 M_{\rm model}(\epsilon-\delta)\le M_{\rm world}(\epsilon)
                      \le M_{\rm model}(\epsilon+\delta).
\]
For each fixed instruction the event of continued service and correct decoding shifts by at most \(\delta\). Average and transfer the same protocol in each direction. Thus if the model gives the same count at both endpoints, the count is determined without identifying every pixel probability. For transferring a **particular** protocol as a lower bound, it suffices to control its success events alone. Upper bounds need coverage of the rival policies. A single observed path can test a committed protocol on the starts it actually reaches. It does not supply a uniform error bound over unseen policies.

## What the S8 lease actually constrained

**Source and evidence.** This is an algebraic audit of [the S8 script](../checks/mechanisms/exp_gfwm_s8_empowerment_recognition.py), [its capacity function](../model/sensors.py) and the [per-seed record](../results/evidence/gfwm_s8_empowerment_results.json). It assumes that the saved numbers were produced by the displayed scoring rule. No policy was retrained or rerun. The log has aggregate statistics, not individual trajectories.

**The important distinction.** In 8B the decaying gain is \(g_t=(1-t/5)_+\) at zero-based step \(t\). It enters the submission comparison and the score. The loop still assigns a gaze quadrant, crops a fresh view and allows a submission at zero gain. The four-quadrant permutation, crop standard-deviation threshold \(0.14\), clipped hit estimate and look-ahead rule are supplied by the protocol. A submission ends the episode. A correct one receives a computed renewal credit. The loop does not execute nine more physical commands or roll out ten failed commands. A thresholded score and the available commands are distinct interfaces here.

**Recovering timing from the saved totals.** Use the exact constants in the script. Define
\[
 c_t=\log_2(1+g_t^2/0.57735027^2),\quad
 W=\sum_{t=0}^{4}c_t=5.3316477961,\quad
 P=\sum_{t=0}^{4}0.9^{t+1}c_t=4.2901164371 .
\]
The two fresh horizons cover the same five positive terms. The submit estimate is \(Pp\) for the current estimated hit probability \(p\le0.97\). The look estimate is at least \(c_t+0.9Pp\). With a visible motif the next estimate equals \(p\). Otherwise it is at least \(1/4\) while \(p=1/8\). Through \(t=3\), \(c_t\ge0.56559>0.1P\cdot0.97\approx0.41614\). Thus submission before step 4 is impossible in this arm. At step 4 a visible motif needs \(p\ge c_4/(0.1P)\approx0.38111\). At zero gain the code still submits on a visible motif.

Let \(s,a,\bar t,\bar B\) be the saved submission rate, correct fraction of **all** episodes, mean dwell and mean score over \(N=60\) episodes per seed. A non-submission has dwell 16. An episode collects its undiscounted look scores until submission and adds \(P\) on correctness. Relative to five looks, only a step-4 submission loses any look score, exactly \(c_4=0.1634987318\) to the shown precision. Consequently
\[
 \boxed{N_4=\frac{N(W+Pa-\bar B)}{c_4},\qquad
        N_{\ge5}=Ns-N_4.}
\]
The three inferred \(N_4\) values lie within \(10^{-9}\) of the displayed integers using the saved precision. For the zero-gain look count use
\(N\bar t-4N_4-5N_{\ge5}-5N(1-s)\).
This includes the eleven zero-gain looks of each timeout. A look is an executed branch of the script, not evidence that the camera changed its position.

| Seed | Submitted | Correct | Submitted at 4 | Submitted at 5 or later | Correct at 5 or later, lower bound | Zero-gain looks |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 57 | 52 | 14 | 43 | 38 | 138 |
| 43 | 54 | 54 | 10 | 44 | 44 | 151 |
| 44 | 60 | 47 | 20 | 40 | 27 | 115 |
| Total | 171 | 153 | 44 | 127 | 109 | 404 |

**Interpretation.** The recorded \(95.0\%\) submission rate, \(85.0\%\) correct rate and \(8.9383\) mean score stand. Of the submissions, \(127/171\) occurred at zero nominal gain. At least \(109/153\) successes did. The aggregates cannot assign correctness to individual submission times. Step 5 may still use an image reached by the last positive-gain look. Among submitted episodes the sums of \((t-5)_+\) are \(105,85,115\). Since a submission occurs no later than step 15, at least \(11+9+12=32\) submissions occurred strictly after step 5.

If the identical realized decisions were cut off at \(t=5\), with no further submission allowed, between 26 and 44 of the 180 episodes would count as correct. This range uses each seed's submitted and correct totals. It is a censoring calculation. An agent anticipating a real cutoff could change its earlier choices. Its performance under that intervention is unknown. The 8B score combines undiscounted look credits and a discounted renewal credit from a Gaussian channel formula. It cannot be reported as measured information transmitted on the actual path.

**Survival question for a future comparison.** Separate the act of sensing from the ability to change gaze, submit or renew. Record which interventions alter an external reading at each remaining lease age, including zero. If a final deadline is claimed, specify every route that can restore an actuator after expiry. Test the [fresh-command criterion](../../Meta/FINDINGS.md#which-event-can-the-subject-discover-without-a-task-label) using only those routes. A working renewal channel at zero gaze gain is itself part of the physical system.

## Closest precedents

[Predictive representations of state](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) already represent dynamical state through action-conditioned tests. [Empowerment](https://researchprofiles.herts.ac.uk/en/publications/all-else-being-equal-be-empowered/) studies actuator-to-sensor capacity. [Klyubin, Polani and Nehaniv](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0004018) explicitly discuss compressing interaction history into a context automaton to improve empowerment. The experiment fixes a fair future pulse and a delayed question. It does not maximize over input laws or train an automaton. Its specific diagnostic is a finite cost of merging histories, with separate checks of which distinctions the code saves and how it uses them. These identities and tests alone make no priority claim.

## Test fixed after the first travel experiment

1. Keep the same two-bit velocity and travel-response messages. Measure decoding with one representative versus the empirical mixture of all prior bank histories encoded to that word. Hold out new geometries at seed offset 1600, menus at 1700, and next-probe axes at 1800. Use the same three fits and bank as before. Require lower immediate travel regret on every new seed for a consistent decoding improvement. Compare the corrected response and velocity codes under the same mixture decoder.
2. For each new menu, reveal a common axis e uniform on the circle. After either proposed command apply a fresh independent signed impulse of magnitude 0.36 in command units on the next tick. Take the motor displacement on that second tick projected along e. A one-bit sensor reports whether this exceeds a hidden independent threshold uniform between minus and plus the calibrated displacement of a unit motor pulse. Use the exact Bernoulli probabilities by integrating the threshold. This deliberately noisy instrument permits fractional information. No reward, hidden gate or target coordinate trains a model. Information depends on this instrumentation.
3. Compare choosing by travel versus choosing by the next channel, using the same frozen prediction law. The primary persistence test is a positive paired increase in measured bits under full-history exchange on all three seeds. With two bits compare grouping by the signed conditional channel against grouping by its information alone, and against velocity and travel response. Compare under the same future information decoder. A consistent advantage requires more measured information and smaller encoder loss on every seed. The reference channel signatures use both coordinate axes for each of the 16 reference impulses. Use maximum absolute probability or information discrepancy over these probes. Unknown menu axes, contact, learned law and finite bank can defeat either code. Keep failures.
4. This is a two-tick planning test without intermediate feedback. The instrument only receives the message, question, selected action and binary reading. It does not receive the source motion or the intermediate RGB image. An implementation with more sensors has a different bound. Neither this oracle nor the one for travel enters the inference path.

## Which missing bit must cross the decision boundary?

**Changed premise.** The [two-moment test](LAW_PERSISTENCE.md#6-can-a-rule-expose-its-own-remaining-error) detects excess error under independent channel noise. Here the controller can privately randomize a preparation before reading the current image. It tests the value of carrying history across that read under arbitrary drift. The question is operational. Can *any* larger fixed law on the current input replace the memory that the preparation created?

### A test with one physical outcome

By [I](../../Meta/META_THEORY.md#21-three-axioms) freeze a protocol at each visited start $C$ before fresh randomness. Include in $C$ the prior record, the legal pair of commands, a predicted anchor image $x_*(C)$ and a polarity $b(C)$. Choose a private fair bit $H$ and execute the corresponding preparation. Observe the complete current image $X$. A proposed edit can retain $V$ during preparation. A freshly requested independent fair bit $M$ asks for one of two outcomes. Issue

\[
 A=M\oplus g(C,X,V),\qquad
 F=\mathbf1\{X=x_*(C)\},\quad
 S=\mathbf1\{Y=M\},\quad
 R=F\,\mathbf1\{Y=A\oplus H\oplus b(C)\}.
\]

The environment sees the command. The common binary response $Y$ may depend on the entire physical history and the preparation, with no direct access to $M$ or the private reader beyond actual commands. The reader of $X$ alone receives $C,X,M$ but no information produced after drawing $H$ except $X$. Record every failed return. The audit has access to the random assignments. The [earlier orientation identity](../../Meta/FINDINGS.md#can-an-observed-reaction-become-the-next-probe) explains why the same trial can score a second orientation.

**Sharp bound.** At a start, or averaging the conditional experiments over visited starts, let $r=\mathbb E R$ and $v=\mathbb E S$. Then

\[
 \boxed{\sup_{\pi(C,X,M)} v_\pi\le \min(1,3/2-r)},\qquad
 \boxed{\Delta=v+r-3/2>0\ \Longrightarrow\
 I(H;V\mid C,X)\ge 1-h_2(1/2+\Delta).}
\]

The expectation across starts means draw a row from their empirical list and use its **preparation-time conditional kernel**. Conditioning those kernels on later realized rows would invalidate the private-coin argument. The supremum even allows a separate reader chosen with full pre-preparation information at each start. It holds the preparations, two legal commands, event and deadline fixed.

**Proof.** For a fixed reader input a deterministic map of the fair request either permutes the two commands or is constant. A constant has success one half. An independent fair choice between the two permutations also gives one half at that input. Thus for average success it suffices to test permutations, including mixtures. Every such strategy issues a conditionally fair command. Hence $r$ is the same under all of them. This is where exclusion of a second channel from the private request matters.

If both tests succeed, $F=1$ and the guessed preparation bit $\widehat H=A\oplus M\oplus b(C)$ equals $H$. Therefore

\[
 v+r-1\le P(F=1,\widehat H=H).
\]

For a current-image reader the right side is at most $1/2$. On a return its output is exactly the same function of the already specified anchor, request and private coins. Dropping the return condition *after this substitution* bounds the event by a fair guess. This works even if return probability depends on $H$ and even if successive anchors never coincide. For $r=1$ let the preparations have the same final image with opposite perfect orientations. For $r=1/2$ let only one preparation return and make the two images distinguishable with perfect orientations. For $r=0$ use two distinguishable images away from the anchor. Mixing these kernels with the mixture index available at the start attains the envelope at every $r$.

For the information claim, replace the joint conditional distribution of $H,V$ by the product given $C,X$. Preserve the law of $C,X,H$ and the rule for producing the guess. The product experiment gives the same upper bound $1/2$. In the real experiment the event has probability at least $1/2+\Delta$. Projecting relative entropy to this binary event gives the claimed bound in bits. At $\Delta=1/2$ one bit is necessary and the copied preparation bit suffices for the perfect opposite orientations. At any strictly positive gap a zero-bit register is impossible. A raw frame buffer, a clock hint, a recent action or a changed weight can carry the bit. By II count it wherever it crosses. The inequality does not locate the physical source of that information.

### Paying for an experiment that separates the alternatives

On a fixed $n$ scheduled trials take $Z_i=(S_i+R_i)/2$ and $\mu_i$ its conditional mean just before the fresh preparation. For $\lambda>0$ set before the audit, a lower bound for this comparison at error allowance $\alpha$ is

\[
 \Delta_{\rm low}
 =2\max\left\{0,\frac{\exp(\lambda\bar Z+\ln(\alpha)/n)-1}
                          {\exp(\lambda)-1}\right\}-\frac32 .
\]

Indeed the conditional mean of $\exp(\lambda Z_i)$ is at most $1+\mu_i(\exp(\lambda)-1)$ by the chord on $[0,1]$. Multiply the ratios, bound their product by $1/\alpha$ outside an event of probability $\alpha$, then use the arithmetic mean to upper-bound the geometric mean of the denominators. The result allows adaptive pasts, arbitrary camera correlations and unobserved state drift. The scheduled arm must be known before preparing. Use a separate allowance for each reported comparison. This test does not condition on a successful revisit, estimate a reset distribution or pay for replacing the root policy on different starts.

**How to nominate the next probe.** III values an experiment that both demonstrates a useful response and excludes a cheaper explanation. Maximize the same two hit counts on discovery data. A failed return can mean a larger current reader could already solve the problem. A perfect return without usable contrast could merely be a dead channel.

One cheap search is possible under an extra, falsifiable assumption. For one frozen pair of orientations, each individual pass condition has an interval of valid amplitudes on an ordered grid. Two attempts $l<r$ each fail but jointly cover every condition. A condition passing at $r$ and failing at $l$ excludes every common solution at or below $l$. Another condition excludes every solution at or above $r$. Only the strict interior remains. At its midpoint, any failed condition must have passed at an endpoint and therefore cuts away at least one side. Opposing cuts can prove inconsistency. A midpoint with all conditions satisfied finishes. With $k$ interior sites a guaranteed singleton can require $\lceil\log_2(k+1)\rceil$ trials if the answer must actually be observed. Two interval conditions of the form $x\le j$ and $x\ge j$ implement ordered search for $j$. One comparison tree of depth $d$ can hit at most $2^d-1$ different singleton answers. Bisection attains the bound under the premises. A changing carrier or disconnected success sets can break the search argument. Use it only to order proposals and test the chosen word on a fresh stream. The [full-image experiment](../results/pb_gcfa/online/RETURN_BIT.md) does so without assuming interval structure for its statistical claim.

## Can the port generate its own preparation?

The [previous test](#which-missing-bit-must-cross-the-decision-boundary) supplied the shape of a short motor sequence. Can the port find a pair of histories that look identical at decision time yet require opposite actions? [I–III](../../Meta/META_THEORY.md#21-three-axioms) fix what can be observed, which record crosses the cut and which alternatives must be costed. The following **additional hypotheses** make the search constructive. The statistical test above still applies if the search model is false.

### One direction from unsigned replies

Suppose that on short sequences starting at rest there is one hidden displacement coordinate. Its increment is locally proportional to $\sum_{j=0}^{L-1}h_j u_{t-j}$, with stable taps and $h_0=1$ after absorbing a nonzero gain. Only issued commands and images enter the learner. For an ideal independent Gaussian command stream let $z$ be the latest $L$ commands, newest first, divided by their standard deviation. Put $d=h/\|h\|$. Suppose the count $W$ of changed RGB bytes has conditional mean $\psi(|d^\top z|)$ with $\psi$ increasing and nonconstant on the realized distribution. Then

\[
 E[Wzz^\top]=E[W]I+\operatorname{Cov}(W,(d^\top z)^2)\,dd^\top .
\]

Condition on $d^\top z$. The perpendicular component retains identity covariance on its subspace and zero mean. The covariance in the display is positive by pairing independent absolute projections and multiplying their ordered differences in $\psi$ and in squared magnitude. The top eigenspace recovers the direction up to sign. Dividing by its first component fixes the convention.

For a deterministic strictly increasing camera link, $F_W(W)$ is the rank of a half-normal amplitude. Map a tie occupying the rank interval $[a,b]$ to

\[
 \frac{2[\phi(\Phi^{-1}((1+a)/2))-\phi(\Phi^{-1}((1+b)/2))]}{b-a},
\]

the conditional mean of that amplitude, with $\phi,\Phi$ the standard normal density and CDF. This estimate is unchanged by a strictly increasing recoding. Tied bytes, overlapping windows, clipped inputs, drift and collisions can all spoil recovery of the taps. The [implementation](../checks/pb_word_discovery.py) uses [spectral initialization](https://arxiv.org/abs/1702.06435) and [alternating signs and least squares](https://arxiv.org/abs/1306.0160). Its rank variant normalizes the design by QR and finally refines the unsigned fit. For each fitted magnitude choose its nearest sign, then weight the squared residual by $1/\max(|r_{\rm old}|,1/192)$. For the Huber loss this is a quadratic majorization up to common scaling and additive constants, by concavity in squared residual. Matching the old signs gives equality at the old fit. This argues descent of the refinement objective only.

### Exact obstruction to a hidden return

Let $g_j=\sum_{i=0}^j h_i$. Prepare either sign of an input vector $v$ of length $1\le p<L$. The row $e_q=(g_{q-1},\ldots,g_0,0,\ldots,0)$ reads the integrated displacement after step $q\le p$. The next increment before its new command is $d_p v$, where $d_p=(h_p,\ldots,h_1)$. A useful preparation obeys

\[
 e_p v=0,\qquad e_q v\ne0\ \text{for some }q<p,\qquad d_p v\ne0 .
\]

**Criterion.** Such a vector exists exactly when $d_p\notin\operatorname{row}(e_p)$, equivalently when some $g_j\ne(1+h_1)^j$ for $0\le j\le p$. Indeed the annihilator of the endpoint kernel is its row span. The stacked $e_q$ form a triangular invertible matrix, so every nonzero return has an earlier cue. Proportional rows would require $h_j=h_1g_{j-1}$ for $1\le j\le p$, precisely the geometric recursion. The probe $-d_p v$ cancels the increment for one sign and doubles its magnitude for the other. Scaling can meet a positive amplitude bound in the continuous model. The first departure from a geometric response specifies the earliest possible length in this family. A finite sensor can still miss both effects. Equality of one hidden coordinate need not return the whole scene.

**Shortest common release.** After $n$ free commands, including the probe, require terminal displacement zero for every length-$L$ filter. With $T$ total commands the coefficient of tap $j$ is $\sum_{i=1}^{T-j} u_i$. Consecutive differences force $L-1$ trailing zeros and the remaining sum must vanish. A free last input can be nonzero and the free sum arbitrary. Thus $T\ge n+L$, attained uniquely at equality by cancelling the sum then waiting. Call this linear extension $D$. This result also holds for unknown taps with $h_0=1$ by varying every other tap independently. Charge the actual release every time. It cannot certify restoration of the simulator's state.

**Which preparation to try first.** Score the product of earlier visibility and later contrast per command. With independent fair preparation and probe signs, mean squared work for the complete sequence is $v^\top Gv$ where $K=D^\top D$, $n=p+1$ and $G=K_{1:p,1:p}+K_{nn}d_p^\top d_p$. The mixed terms average to zero. Let $Z$ span $\ker e_p$ with $Z^\top G Z=I$, $a=Z^\top e_q^\top$, $b=Z^\top d_p^\top$. For $p\ge2$,

\[
 \max_{e_pv=0,\ v^\top Gv\le B^2}|(e_qv)(d_pv)|
 =\frac{B^2}{2}(\|a\|\|b\|+|a^\top b|).
\]

Substitute $v=Zx$ and take the spectral radius of $(ab^\top+ba^\top)/2$. For nonzero factors an optimizer uses $x$ parallel to the sum of the unit vectors after choosing their signs to make an acute or right angle. Compare all $p,q$ after division by $T$. With $B=1/\sqrt2$ either relative sign has squared work at most one before rounding. Check every command again on the actual grid.

Refine the largest endpoint coefficient first and the probe second. Each trial tests both signs on one ongoing trajectory. Suppose two nonnegative discrepancy readings fall coordinatewise to a common zero and then rise. For any untried location, the largest compatible subset of past readings has size equal to the sum of two longest nonincreasing subsequences taken from opposite ends up to that cut. Each side is necessary and they join freely at zero. The search ranks locations first by this count on failure indicators, then by the count on byte differences. Its tie rule gives site $k$ weight $1/(1+|k-k_{\rm predicted}|)$ and takes a weighted median within the heaviest contiguous run of winners. This ordering is a heuristic. [Fresh deliveries](../results/pb_gcfa/online/WORDS.md) test the proposed sequence after all refinements.

### When should a target buy a clock test?

Consider two normalized source profiles $a,b$ and the first unequal tap $j\ge1$. Under the same short-response hypothesis, no command history of length at most $j$ exposes that tap. At $p=j+1$ choose a vector $w$ with

\[
 (e_p^a+e_p^b-e_1)w=0,\qquad
 (e_p^a-e_p^b)w=(a_j-b_j)w_1\ne0.
\]

The second equality follows from the first unequal index. The first row has last entry 2, so any nonzero first input can be accommodated. The two endpoints lie on opposite sides of the midpoint between the starting image coordinate and the first cue. If camera distance is a common strictly increasing function of absolute latent separation, comparing distance to those two frames separates the hypotheses even with unknown scale and sign. An additive distance error bounded by $\rho$ preserves the sign for a distance gap above $2\rho$. To maximize separation at fixed release work, with $N$ spanning the kernel of the first row, scale $N(N^\top D^\top DN)^{-1}N^\top e_1^\top$ to the budget by Cauchy–Schwarz. Here $D$ extends $p$ inputs. Verify midpoint separation after rounding. This proves earliest separation for the normalized models and this observation law. A tie or weak contrast in RGB can defeat the decoder.

**The value of a decision change.** Fix a layout, a deadline and two equally likely clocks. Let $J^-_{ck}$ and $J^+_{ck}$ be the expected service under program $k$ before and after paying for the test. The superscript includes any physical effect of testing. Suppose the symbol $y_c$ is deterministic, and only selects a program. The best blind choice and the best decoder in this menu have values

\[
 B=\frac12\max_k\sum_c J^-_{ck},\qquad
 A=\frac12\sum_y\max_k\sum_{c:y_c=y} J^+_{ck}.
\]

Condition on the observed group. A randomized choice can only average the displayed alternatives. Thus $A>B$ is the exact test for buying the signal **given the payoff table**. When both clocks have the same symbol, its information value is zero. When separated, the value over ignoring the paid signal is positive exactly when the sets of maximizing programs on the two clocks are disjoint. With noisy symbols one needs the joint law of the reply and the subsequent service under each choice.

**An explicit interval law.** For two programs, let $T_{ck}$ be their setup times after testing, yielding perfect service from that time onward. Give failures a time exceeding the largest deadline. Define

\[
 I_c=[\min_k T_{ck},\max_k T_{ck}),\qquad
 s_c=\operatorname{sign}(T_{c1}-T_{c0}).
\]

Only inside $I_c$ does clock $c$ impose a strict preference. Consequently, for any deadline distribution $\nu$ common to the two clocks and known deadline at choice time, the information value over ignoring the reply is exactly

\[
 \tfrac12\,\mathbf1\{y_1\ne y_2,\ s_1s_2<0\}\,\nu(I_1\cap I_2).
\]

Subtract the blind loss from running the test to obtain net value. An accurate clock classifier can have no value on the entire deadline range. A reply that separates only the cases of conflicting preferences can preserve all value. This identifies which distinction a transferable record has to retain. It does not supply the preference intervals to a learner.

**Learning with one observed outcome.** As a limited check of the missing table, fix a deadline across $n$ successive layouts. Treat buying the test with a fixed decoder as one executable choice alongside two blind choices. Assume for planning independent stationary Bernoulli service probabilities with uniform priors. If $z$ stores one pair of hit and miss counts $(h_j,m_j)$ per choice, $p_j=(1+h_j)/(2+h_j+m_j)$. At zero remaining layouts set $V_0=0$. Conditioning on the next observed hit or miss gives

\[
 V_\ell(z)=\max_j\{p_j[1+V_{\ell-1}(z+e_{j,+})]+(1-p_j)V_{\ell-1}(z+e_{j,-})\}.
\]

Only the selected pair changes. The prior defines this decision rule. Its [evaluation](../results/pb_gcfa/online/WORDS.md#learning-from-past-layouts) instead uses actual outcomes at the logged starts over all fair clock schedules. The counters and computation also cost capacity under III. Neither the prior nor the two-program menu follows from the axioms.

### Test on continuing trajectories

The [previous one-outcome comparison](../results/pb_gcfa/online/WORDS.md#learning-from-past-layouts) replays independently initialized layouts. Change the assumption. The same motor preparation now contains a readable prefix before its closing command. On a failure the agent can repair the command and carry it into a subsequent encounter. This permits a prospective test on changing physical starts, including all repair costs.

Freeze the [experiment](../checks/pb_carry.py) after development on 9390–9393. Use seeds 9460–9471, one continuous simulator per seed and program, 16 consecutive encounters per stream. Draw a fresh motor axis and a fair one- or two-step hold per encounter, hidden from the policy. The recalibration boundary is given. All programs start with eight zeros. Require 16 fresh binary deliveries after calibration. Use joint successes (correct request, exact return and correct motor reference) over 16 times $(2241-T)/2241$ for setup time $T$ as primary score. Missing deliveries are zeros. Count all trials including initial acquisition, failed tests, release and any separate clock question. Report raw hits, setup and total command costs, and the last eight encounters. The hold determines actual engine steps.

Compare the conditional record in order against the most recent record, the direct ratio from the current images and the fixed two medians learned on the development layouts. Require positive paired gain and two-sided exact sign probability below 0.05 over seed means, skipping ties, stopping confirmation at the first miss. Report all comparisons, including cold search and buying a separate ten-command question, even after a miss. Give the fixed two medians free acquisition. Distinguish a gain against online alternatives from a gain against that compiled competitor. Keep every arm and every failure.

### Follow-up test of a missing action

In the preceding panel, 20 missed encounters on 9463 and 9471 showed opposite successes on adjacent closing integers. These cases motivated [the following change](../checks/pb_adjacent.py). Freeze it before running 9500–9547. At the first witnessed crossing, compare continued common-integer search, a common half-integer and selecting one of the two witnessed integers using the preparation sign. Keep the signed terminal menu fixed within each deployment. Charge the two-sign return test, quiet test, opposite test and release, under the same overall cap. Test a persistent flag that prioritizes the immediate neighbour after an earlier repair, against trying this on every eligible encounter and against leaving the search order unchanged.

Use the same continuous protocol, horizon and primary joint score as above. Test paired seed means by the same ordered sign rule. Compare the conditional integer repair on the growing program first with the original, then with the common midpoint. Compare remembered priority against no priority, then against always prioritizing. Publish the number of independent seeds with differences, all failures, the other arms and a comparison to fixed medians with the same repair. The latter is exploratory. Run a complete new trajectory whenever a different action is possible. Before the first possible change a shared deterministic path counts once. Midpoint recovery preserves fractional commands including the release. Integer schedules are unchanged.

### A question inside a preparation

**From the axioms.** By I a reply can select a later input, never an earlier one. By II only a reply or an equivalent retained history crossing that cut can change the input. Under III a test that duplicates a required prefix can be removed if the alternative reaches the same necessary information and continuation at lower cost. A precise sufficient condition is that both executions share the same conditional law of the routing bit and the physical start for the suffix, as seen by every suffix in the menu. In that case the induced service laws coincide by conditioning. The shorter route saves the test length. If the joint laws differ by at most $\delta$ in total variation, any terminal score in $[0,1]$ can lose up to $\delta$ before accounting for the saved time. A matching marginal frequency of the bit gives no such guarantee.

**Constructing the prefix.** Keep the [short response hypothesis](#one-direction-from-unsigned-replies). Choose a nominal tap $\mu$ and send $sX,sY$ with $s\in\{-1,+1\}$ and $Y=-(1/2+\mu)X$. In normalized units the intermediate point is $s m$ where $m=(1/2+h_1-\mu)X$. Compare its distances from the anchor and the first cue $sX$. For $X>0$, the sign of the difference of squared latent distances is the sign of

\[
 m^2-(m-X)^2=2X^2(h_1-\mu).
\]

The sign survives a common strictly increasing distance law. Therefore the agent can query a threshold of the first unknown lag in the very sequence it is trying to correct. The comparison is available before closing. For a two-tap model and linear camera distances with $0\le m\le X$, the ratio $D(0,m)/(D(0,m)+D(m,X))$ even recovers $m/X$. This gives the strong memory-free ratio control. With a nominal lag estimate $r$ the two-tap model nominates $z=-(1+r)(X+Y)$ and $k=-rz$. The real commands after the prefix are $sz$ followed by either $+k$ or $-k$. Additional lags, unmodelled contact and finite camera cells require testing both signs.

**A signed repair from images.** A difference in the number of changed bytes can point in the wrong direction. Let $J(x)$ be the image at displacement $x$. Suppose squared image distances on this local path have the form $D(|x-y|)$. For a failed closing residual $e$ and $m>0$,

\[
 \langle J(-e)-J(e),J(-m)-J(m)\rangle
       = D(|m+e|)-D(|m-e|).
\]

Expand the inner product into four squared distances. An increasing $D$ gives the sign of $e$ wherever the two distances differ. Subtract the initial image on each preparation before differencing the signs. This cancels a common anchor. The same procedure can be tried for the probe after the two anchor returns. On a finite plateau the sign can be zero, or wrong under drift. The implementation scales a proposed step by relative byte counts, bisects a bracket when available, and falls back to the earlier order test. Only observed byte equality and an opposite-command contrast can grant deployment. The step size and the chosen lag threshold remain design hypotheses.

**What grows.** Cache one confirmed pair $(z,k)$ and its prefix bit. A new record is needed within this lookup family when the old pair failed on the other bit and a different pair has just passed. Require agreement of the bit on the final two signed pairs before writing. This rule nominates a split. Different successful integers alone do not exclude a common untested solution. A one-record competitor can replace its last answer on every encounter. A fixed two-record program can also win when the records are already available.

### A local certificate that a shared action cannot work

Assume that while trying a repair, each sign has an unchanged interval of integer closing commands returning the whole image to its own anchor. Call these $I_-$ and $I_+$. **This is a condition on unobserved commands.** Under it one can sometimes rule out an entire menu from just two scalar tests. At $z$ only one sign succeeds, and at $z+1$ only the other succeeds. The first interval cannot extend beyond $z$ to the right, and the second cannot pass $z+1$ to the left. Thus $I_-\cap I_+=\varnothing$. Any common closing integer fails at least one preparation, even when the proposed integer was never tried. Under fair signs its return rate is at most $1/2$. Choosing the observed integer for each sign gives both returns. If the signs are unavailable at this choice, no extra fixed parameters can make the two inputs differ.

**What the observation buys.** With fixed lower integer $z$, one orientation bit specifies which sign takes $z+1$. There are two possible assignments and they demand opposite choices. The sign already exists during preparation. The orientation bit can leave after this encounter. Its presence does not give the final reader the sign. The later menu $\{-k,+k\}$ is identical under both preparations, with the final sign determined by the earlier cue and the subsequent private request. Charge the branch indicator and logic separately from its two-way payload. One can reuse the existing labelled code space when the program itself knows it is at the fork.

This exclusion is sharp under the interval premise. With an untested integer between the two witnesses both acceptance intervals could contain it. With disconnected acceptance sets both could share a distant third point. With drifting intervals the two tests can come from different problems. When the ordered tests show the same sign both succeeding and failing at one input, the implementation withholds this certificate. Lack of a detected contradiction cannot prove stationarity.

### Why an extra precision bit and an extra branch bit differ

Normalize the grid step to one. Suppose the closing displacement before applying the preparation sign is $z-z_*$ with $z_*=z+\theta$ and $0<\theta<1$. In the coordinates of the sign that succeeds at $z$, let the camera cell be $[-d,b]$. In the opposite coordinates it is $[-b,d]$. A crossing requires

\[
 0\le b<\min(\theta,1-\theta),\qquad d\ge\max(\theta,1-\theta).
\]

The common midpoint succeeds exactly when $|1/2-\theta|\le b$. Finer common precision may help, but no fixed finite refinement guarantees a common point for arbitrarily small $b$. The two witnessed integers work immediately for the signed preparation. They must still admit **one common probe**. Suppose its quiet-direction displacements in signed coordinates are

\[
 q_L=k-k_*-\gamma\theta,\qquad q_R=k-k_*+\gamma(1-\theta).
\]

Here $k_*$ absorbs the unknown intercept, and $\gamma=1+h_1$ in the local integrated response. The inequalities $q_L\in[-d,b]$ and $q_R\in[-b,d]$ intersect in a region symmetric about $k-k_*=\gamma(\theta-1/2)$. Explicitly the feasible interval has half-width

\[
 r=\min(b+\gamma/2,\ d-\gamma/2).
\]

A negative radius means no real solution. For $\gamma\ge1$ and $d\ge(\gamma+1)/2$ it contains an integer before action bounds. A deployed solution must also respect the release limit, have $k>0$ and move both images for the opposite command. Flipping changes the signed coordinates to $q_L-2k,q_R-2k$, so $2k>d+b$ is sufficient for that contrast. The agent verifies these events at its port without observing the cell boundaries. A tight cell on both sides or a change in the response between the trials can still defeat the fork.

**Whether to remember the extra trial.** On a later single-sign miss of a cached lower integer, an immediate test of its upper neighbour costs one signed pair. Suppose it would shorten the remaining search by $s$ pairs on a useful encounter with probability $p$, with identical continuation after a miss. Relative to declining it, the expected saving is $ps-1$ pairs when $s$ counts the search bypassed before charging the test. This establishes a threshold only conditional on that model. The one-flag rule remembers whether a fork last succeeded on a relevant encounter and tests the neighbour early when the flag is set. It has to beat both always and never testing early after all first visits. The [measurements](../results/pb_gcfa/online/CARRY.md) distinguish these decisions.

### Independent test at the first conflict

The 48-seed panel contained 15 branch repairs on **one** independent layout. Freeze [a larger test](../checks/pb_carry_screen.py) using every seed 10800–11311. Include a case for the conditional comparison only when a crossing occurs in its first encounter. Fix inclusion at the first witnessed crossing, before evaluating any follow-up. Require identical signed trials up to this point. Compare the first encounter of integer branching with continued shared-integer search and then midpoint refinement. For the first six encounters at the selected seeds, compare retained priority with unchanged search order. Use seed means of the earlier joint score and the same ordered exact sign rule. Report the denominator of the full screen and every non-trigger. The conditional mean does not estimate prevalence.

Independently of the trigger, on the first 48 layouts run all 16 encounters. Recreate the fixed pair from the four pilot streams. Add an initially empty list of exceptions to the fixed pair. A confirmed different answer changes one entry, and a confirmed return to the compiled answer removes that exception. All three policies use the priority flag. In this separate family compare the exception policy first with the compiled pair and then with growing from scratch. Report paired differences and sign tests, with a two-sided threshold of 0.025 in each of the two families in this section. Require positive mean and stop confirmation on the first failed comparison within each family. Give source generation, target setup, total port and native costs separately. Also compare total portfolio cost including a single rebuild of the source table. The on-time score charges target setup alone. A claim that source acquisition has paid for itself here requires both higher service and fewer total port calls than growing from scratch.

### How often can an inherited answer earn its acquisition cost?

**Changed premise relative to the [transfer test](#independent-test-at-the-first-conflict).** Suppose each encounter presents a common observable key $b_t$ and demands one answer $r_t$. A wrong first guess costs an extra $w_t\ge0$, independent of the wrong value. Every completed encounter, including a repair, reveals the same $r_t$ under both programs. Both write it to that key, never evict it, and use it on the next occurrence. Future keys and answers have a common realization. The answers can change arbitrarily. These hypotheses are much stronger than access to one trajectory.

Let the cold and inherited initial answers be $u_b$ and $v_b$. Write $f_b$ for the first visit to a key. With acquisition price $K$ the net saving of the inherited law over cold learning is exactly

\[
 -K+\sum_{b\ \mathrm{visited}}w_{f_b}
  \big(\mathbf1\{u_b\ne r_{f_b}\}-\mathbf1\{v_b\ne r_{f_b}\}\big)
 \ \le\ -K+\sum_{b\ \mathrm{visited}} w_{f_b}.
\]

Both answers agree on every revisit because the last write was common. The bound is sharp when every inherited first answer is right and every cold first answer wrong. It also bounds savings against an arbitrary cold guess on the first use of each key, provided later guesses use that key's last answer. With a fixed capacity and common eviction schedule replace first visits by first uses after each loss. A rebuild for each independent lifetime starts a new sum. An unlimited sequence of visits to the same retained key does not.

**When an exception earns its keep.** Against keeping the inherited answer forever, index the visits to one key by $j$. The exact advantage of retaining the last answer is

\[
 \sum_{j>1} w_j\big(\mathbf1\{v_b\ne r_j\}
                      -\mathbf1\{r_{j-1}\ne r_j\}\big).
\]

A common default that usually works can lose when the exceptions persist. Alternating deviations can make a last-answer cache worse. Charge memory and editing separately. In the simple model a source can save only on first visits while a learned exception can keep saving on revisits.

**A falsifier.** If two legal guesses can lead to two different accepted answers, the common-write premise is no longer available. A set of acceptable answers containing both guesses at the first visit, then only the inherited answer at the next, gives a second-visit gain even with an unchanged key. To test this premise, record the relevant commands actually written after the first encounter under separate paired policies. Equal costs alone cannot certify a common write. On the continuous paths the [physical comparison](../results/pb_gcfa/online/CARRY.md#transfer-cost) also counts visits after the first appearance of each apparatus clock. This last grouping is an evaluator diagnostic. The apparatus clock is hidden, while the actor's measured key and the later physical starts can differ by policy.

**Fixed replication.** The 512-start screen found four eligible starts. All four favored branching but the declared sign test did not pass. Test the unchanged screen once more on seeds 15000–17047 inclusive. Keep all 2,048 starts, regardless of the number of triggers. Use the three conflict comparisons in the order above at two-sided 0.01, with no pooling, no target transfer retest and no extension based on this outcome. Retain the earlier inconclusive panels. The comparison conditions on a trigger before the policies separate.

## Can the agent discover a distinction without a change notification?

**Test fixed after 17800–17803.** The [previous transfer test](#independent-test-at-the-first-conflict) announced each new opportunity to calibrate and supplied the sensory comparison that routed a correction. Remove both privileges for the growing program. Keep a known private request protocol. Every 12 commands now carries one real request, beginning with the first. The apparatus independently redraws the scalar axis and hold before each such word with probability $1/16$, and always on the first word. The policy receives no notification or hold. One initial reset per trajectory, no reserved calibration or recovery outside the word. Hold is stable within a word. The score requires full anchor return, correct earlier sign and the requested camera change. Compare on seeds 18000–18023, 256 words at both 224 and 160 square RGB resolution. The same seeds define paired exogenous paths across policies and sizes.

The [frozen code](../checks/pb_implicit.py) starts the principal learner with one response interval. Only a contradiction can create a branch, using two prior signed inequalities to choose a sensor coordinate and threshold. Cap the number of leaves at eight. Compare fork with forgetting on conflict, with the same rule without retaining a past success, with a fixed development threshold scaled by image area, with exact averaging over dyadic partitions of the three counts using one or two correction laws, and with two fixed development medians with and without online exceptions. The latter two receive the 1,024 development words from four earlier trajectories. Give them free acquisition for the accuracy comparison. Expose the acquisition and storage costs separately. No held layout informs any compiled constant.

Test positive change in the mean joint hit rate. Each seed contributes one paired difference averaged over the two resolutions. Use two-sided exact sign tests, dropping tied seeds. At 0.025 test fork against forgetting, then the scaled fixed threshold, then the better mean of the two compiled controls (require both paired comparisons). Stop confirmation on the first miss. In a separate family at 0.025 test one shared correction law versus two independent laws with the same tree averaging. Report both resolutions, the first and final 64 requests, every competitor, sensory and control failures, and memory growth even if a test fails. The trials address a relative advantage on this service. They do not establish effectiveness on a general visual task.

### One request gives a signed constraint

**Boundary.** By [I–III](../../Meta/META_THEORY.md#21-three-axioms) the agent can branch only on replies arriving before each command, must pay for whatever survives, and compares executable edits on a common service. They leave the local motion law and loss of resolution unspecified. In the [earlier repair](#a-question-inside-a-preparation) the camera had to show both preparations at calibration. Here one uninterrupted signed preparation can give a direction of repair, under the following hypotheses.

Use a short linear displacement response with current tap 1, preceding tap $\ell\in[0,1]$ and no older taps. The overall sign and scale are arbitrary. Measure displacement in normalized actuator units and let $g=1+\ell$. Let $J(r)$ denote the image at displacement $r$ along the signed axis for this request. Assume squared image distance is an increasing function $D$ of local separation where used. For exact returns allow a cell containing zero and assume its inverse on the line is an interval. The axis, gain and cell can change between requests. The signed cuts below need strict contrast only on a failed test, and their consequence for a shared law requires a common feasible answer for the observed contexts. These are testable restrictions.

**Choosing the question.** In units of $1/4096$ send $X,-X-d,z$ with the privately chosen sign. The first displacement is $X$. The second is $m=\ell X-d$. Require that the first two views bracket the anchor for every allowed lag. The largest guaranteed smaller distance is $\max_X\min(X,d-X)=d/2$. Cap both corrections at half the full range, $B=2048$, to leave release capacity. Exact closing would take $z_*=gd$, so $d\le B/2$. The largest symmetric margin has $d=B/2=1024$, $X=d/2$, second command $-3X$. Allow the closing integer $d<z\le2d$ and a final magnitude $1\le k\le 2d$. Cancelling the sum needs at most $3d$ units. With the [common release](#exact-obstruction-to-a-hidden-return) each word costs twelve commands. The cap, lag interval, unit grid and binary service are supplied. This derivation chooses a prefix in that family. The agent learns the subsequent partition and corrections.

**The same law at two cuts.** In signed coordinates the third displacement and negative-probe fourth displacement are

\[
 e=z-gd,\qquad r=e+\ell z-k=g(z-d)-k .
\]

The two unknown answers therefore share the scalar $q=gd$. On its integer grid a candidate $q$ commands $z=q$ and nominates $K(q,z)=\lfloor q(z-d)/d+1/2\rfloor$ for silence at the actual $z$. Holding that executed $z$ fixed is essential when evaluating other candidates. The true $q$ need not lie on the grid. With additional taps $h_2,h_3$ the errors in these two equations are $h_2 X$ and $-d h_2+h_3 X$ respectively. The operational question is whether the same integer remains compatible with both types of receipt.

For any residual $a$ define the measured inner product

\[
 C(a)=\langle J(a)-J(0),J(X)-J(m)\rangle.
\]
Expanding squares gives
\[
 2C(a)=D(X)-D(|X-a|)+D(|a-m|)-D(|m|).
\]

Since $m<0<X$, both terms support the sign of $a$ for $2m<a<2X$ with strict distances. This argument needs no equality of the two reference magnitudes. An occlusion, a change of object, a large overshoot or a plateau can invalidate the sign. If the measured inner product vanishes on a failed move, count the miss and withhold the cut.

1. **Closing failure.** For $C(e)>0$ reject every closing integer at or above $z$. Reverse the inequality if negative. Any accepted closing value lies toward zero displacement under the interval premise.
2. **A visible reply on a quiet trial.** The anchor returned, so subtracting the third image equals subtracting the anchor. For $C(r)>0$ only a larger $k$ can restore silence. For negative contrast take smaller $k$.
3. **Silence on a requested change in signed coordinates.** If $+k$ lies in the unchanged interval and some $-k'$ is quiet, then every $0<k'\le k$ with $-k'$ quiet also has $+k'$ quiet. Thus any feasible pair of opposite commands needs a larger magnitude. There is no inference that such a pair exists.

The direction in the last two tests refers to the sign actually executed relative to preparation. A mistaken visual reader still supplies a usable physical observation. Pull the surviving magnitudes back through the monotone map $K(q,z)$. No reply under a different $z$ is imputed. In particular, the shared scalar is an exact explanation in the ideal two-tap case only to the extent that the grid, working envelope and opposite-command contrast permit it.

### When two receipts force a split

Each reliable miss rules out the tried value and leaves an integer half-line for $q$. The feasible interval after any number of such observations is represented exactly by the greatest lower constraint and the least upper constraint. If they cross, their two originating receipts alone refute every common answer in this class. This is a certificate about the recorded inequalities. Inferring a physical incompatibility additionally requires that both cuts were sound. A new state, a conditional rule and a faulty sensor can all explain a conflict.

Let $x$ be the three counts of changed RGB bytes between the anchor, first image and second image. Store the two witness vectors with the interval. On contradiction choose a coordinate maximizing their absolute difference, split at the rounded-up midpoint, and give each child its own witness constraint. A recent confirmed quiet answer can be retained on its side if still feasible. Else act at the lower integer median. An empty restriction even on the full grid is counted separately. If $x$ is identical or the eight-leaf budget is exhausted, reopen the current interval using the new constraint and count a restart. The split is local and no clock labels enter.

**Two-context guarantee.** Suppose each of two unknown groups has a common feasible answer for all its constraints. Suppose each group's feature diameter in maximum norm is at most $\delta$ and every between-group distance exceeds $2\delta$. A conflicting pair must be from different groups. In its largest coordinate the midpoint is farther than $\delta$ from each witness, so the split separates *every* point in both groups. Each group retains a compatible constraint. No further contradiction is possible under the premises. If a common answer always survives, no split occurs, even if two distinct environmental mechanisms exist.

**Pathwise price.** Let $F$ be the number of forks, $R$ the number of restarts, $O$ the count of impossible single cuts, and $U$ the count of unsigned physical failures. For a grid of length $d$ the number of physical failures satisfies

\[
 N_{\rm phys}\le(1+2F+R)(1+\lfloor\log_2 d\rfloor)+F+O+U .
\]

Every median miss at least halves the remaining length, even if an empty interval ends that cell. Count the root, two new cells per fork and one per restart. At most one nonmedian cached suggestion is inherited per fork. Once rejected it is infeasible. Subsequent successful medians can only be displaced by a cut, at which point the old median is infeasible too. These counting facts need no stationarity. Under the clean two-context assumptions there are at most 34 physical misses at $d=1024$ if $O=U=0$. With arbitrary drift the bound can be vacuous. Add orientation errors on otherwise correct trials for the joint service bound.

### A source-free rival that keeps learning

The preceding programs initialize for each layout. Give all but a reset control one persistent correction law across four successive physical layouts, alternating 224 and 160 square resolution. The program receives the image size for area normalization. It sees no new-layout flag. Carry the previous cue fingerprint across layouts too. The apparatus starts each physical layout once. This is a transfer study across physical starts with no actor reset.

For a signed inequality retain the three counts divided by the pixel count (rounded back to 224-square units), side and integer bound. Fit the best common integer or one threshold in one count coordinate with a separate integer on each side. Minimize violated inequalities. Keep a common answer on ties. Break split ties by the largest observed gap, then by coordinate and lower gap endpoint. For a side choose the lower median of the minimizing integers. Refit only on a directional failure. This is a minimum-disagreement program over observed cuts. It does not estimate the outcome of a different unexecuted motor trajectory.

Freeze the [chain comparison](../checks/pb_chain.py) before seeds 18600–18695, grouped consecutively into 24 independent chains, 128 service words per layout. Early inherits only the development failures up to the first infeasible common interval (45 words, ten failures). Full inherits the directional failures of all four development trajectories (1,024 words). Cold starts empty with identical fitting and no resets. Locked retains the full initial law without editing. Include an empty ledger reset each layout, the compact two-witness learner with persistent state and the earlier development medians with exceptions. All paid source variants share source data across chains, charged once per evaluated strategy. The reset control resets the correction law alone.

Compare early against continuous cold and then against full by paired chain joint hit counts with positive mean and two-sided exact sign probability below 0.025 sequentially. Separately at 0.025 compare full against locked and then continuous cold against reset. Also show the strongest observed alternatives. For a paid win over cold require more joint successes than cold even after subtracting one whole potential success per source word. Show both the shared-source charge and the counterfactual cost of rebuilding the source for each chain. The earliest trigger, candidate grammar and archive budget are design choices. No physical outcome on this new panel determined them.

### A comparison without a hard fork

For a [weighted-majority](https://www.sciencedirect.com/science/article/pii/S0890540184710091) control, give every legal program $f$ positive prior mass $\pi_f$. Predict the lower weighted median. On one directional failure, multiply the weights on the excluded side (including the tried command) by $\beta=1/4$. For a late decision use the induced median of $K(q,z)$ at the actual closing action. Monotonicity makes it the image of the earlier median, with no update between. No update is due for a correct control response or an unsigned error.

On each cut at least half the previous mass is penalized. After $n$ cuts the remaining mass lies between $\pi_f\beta^{e_f}$ and $((1+\beta)/2)^n$, where $e_f$ counts violated cuts of that program. Therefore, on any realized path,

\[
 n\log_2(8/5)\ \le\ \min_f\{-\log_2\pi_f+2e_f\}.
\]

Here the right side can depend on the path, including mistakes that would never have occurred if the comparator had acted. This bound controls how many **observed corrections** are possible against a compatible explanation. It makes no claim of regret under a different state distribution.

Use a uniform initial choice of the three byte counts. Read an 18-bit count from the high end. At every proper prefix give a constant response probability one half and further splitting probability one half. At full depth stop. Each leaf has a uniform integer prior. Sum over these alternatives by the [context-tree weighting recursion](https://research.tue.nl/en/publications/the-context-tree-weighting-method-basic-properties/) with the local likelihood replaced by cut penalties. If $L_v$ is the mean weight over constant answers in a cell, its marginal is $E_v=(L_v+E_{v0}E_{v1})/2$, with $E_v=L_v$ at full depth. This follows by conditioning on the first split. Only traversed paths need materialization. The implementation uses exact rationals, factoring out a common power of four per failed command. The independent control assigns separate trees to $z$ and $k$. A failed word updates at most one tree. The same bound applies with the product prior. This comparison holds the response coordinates and tree arithmetic fixed while testing the restriction to one shared lag.

### How to compare readers on one entire trajectory

Let $V$ be a visual guess of the preparation bit $H$ made at the cue. Request $M$ is fresh, fair and private. The command index $A=V\oplus M$ is uniform conditional on the complete past through the closing action, even when $V$ is wrong. Let $F$ be exact return and $Y$ indicate visible change. The controller updates from $H,A$ and physical replies only. It never uses reader agreement or the request value to fit the physical law. The joint hit factors as

\[
 \mathbf1\{F,\ V=H,\ Y=M\}
   =\mathbf1\{F,\ Y=A\oplus H\}\,\mathbf1\{V=H\}.
\]

For another causal reader $V'$ on the same input history, assign $M'=A\oplus V'$. This is again conditionally uniform. With this coupling the two issued commands, release, physical updates and later input histories agree at every word by induction. The complete reader comparison is available on one path. This extends the [single-decision orientation test](#a-test-with-one-physical-outcome). It fails if the controller trains from reader success, the command magnitude depends on $V$, the request is public to the environment before the reply, or one claims equality for the same *fixed* request sequence. The difference concerns the declared random service.

**An orientation limit.** At a hidden redraw of an independent uniformly directed motor axis, replacing the axis by its negative and flipping $H$ leaves the physical cue unchanged. A visual reader denied the current preparation sign cannot exceed probability $1/2$ of identifying it at that instant. This holds conditional on the prior tape. With independent redraw probability $p$ after the first word, the expected joint hit rate over $T$ words is at most $1-[1+(T-1)p]/(2T)$. A reader with access to its own current sign has a different cut.

**A small reader.** Retain the preceding sign and a 31-bit polynomial evaluation of the last cue over the prime field of size $2^{31}-1$. Predict the preceding sign for a match, the other sign otherwise. This implements a specific equality rule. For distinct frames of length $L$ bytes and an independent uniform public evaluation point, the collision probability is at most $(L-1)/(2^{31}-1)$ by the degree bound on roots. Couple to the exact equality rule until the first collision. A union bound on comparisons along that reference path then applies even with subsequent feedback, provided the evaluation point has no other role in choosing actions. The proof charges the public point separately. A moving image can differ even under a repeated sign. That error is distinct from a collision. The [measurements](../results/pb_gcfa/online/IMPLICIT.md) also evaluate a reader retaining a previous full image and an ideal motor record.

### The first transferable disagreement and the price of waiting

**Which history has to travel?** For each directional mistake on the source tape store $(x_i,s_i,b_i)$, meaning $s_i(q-b_i)\ge0$, with $s_i\in\{-1,1\}$. Before the maximum lower bound exceeds the minimum upper bound, the data admit a single correction. The first strict crossing is a stopping time on the receipts. No shorter prefix of this tape can prove that a common correction violates at least one recorded constraint. This proves the earliest **obstruction**. The earliest obstruction can be noise, an unseen cause or a grid failure. It need not predict another world. The [transfer experiment](../results/pb_gcfa/online/IMPLICIT.md#transfer-against-a-continuously-learning-peer) tests the extra assumption.

For a group of indices $A$ set $L(A)=\min_q\sum_{i\in A}\mathbf1\{s_i(q-b_i)<0\}$. When the index set is partitioned by one coordinate threshold into $A,B$, the best two-answer loss is $L(A)+L(B)$. Enumerating observed gaps suffices because thresholds within a gap induce identical partitions. Each violation is a prefix or suffix on the action grid. Accumulating them in increasing coordinate order gives the two loss curves for every gap. A threshold is used only if this improves over $L(A\cup B)$. The extra gap and median rules in the protocol select one minimizer. This solves the finite representation comparison exactly on the recorded cuts. It can overfit. In particular, counts from repeated failures under the old policy are not samples of the failure frequency of a replacement.

**How long to keep gathering?** Compare several source stopping policies with prices $K_i$ and subsequent expected cumulative joint service $S_i$ per independently started recipient under a specified workload. Include all target-side learning in $S_i$. For $m$ recipients reusing one acquisition, maximize $m S_i-K_i$. Comparing $i$ and $j$ with $S_j>S_i$, the latter is strictly better precisely for

\[
 m>\frac{K_j-K_i}{S_j-S_i}.
\]

Only the upper envelope matters. If the package is rebuilt each time, compare $S_i-K_i$ instead. For a single learner surviving across layouts one must measure the *whole chain* as one recipient, since later visits already benefit from cold learning. This [distinction](#how-often-can-an-inherited-answer-earn-its-acquisition-cost) can reverse a conclusion about transfer. The empirical envelope uses sample means under a fixed price convention. It is not a certificate for arbitrary unseen recipients.

### Can a smaller reader pay for retiring the old one?

**Retrospective test plan.** The previous [whole-path comparison](#how-to-compare-readers-on-one-entire-trajectory) retained the full 31-bit fingerprint and one sign. Fix the already reported [first panel](../results/pb_gcfa/online/IMPLICIT.md#first-panel), all 24 seeds, both sizes, all eight controllers and 256 requests each. We know the old aggregate results. This is an exploratory replay with a new information cut. Treat the two sizes and the controllers as paired within seed. No new rollouts.

At each cue expose the current fingerprint $X$ to the new reader. Predict the last sign on a projected match and its opposite otherwise, with first guess zero. After delivery expose $H$ and $J=\mathbf1\{F,Y=A\oplus H\}$. Keep the old guess and request hidden. Use the physical command $A$ to couple fresh requests. The only possible lost hit against the retired reader requires $J=1$, a sign flip and a projected match at less than full width. Count each such receipt as a loss, including ties we can no longer resolve. A sign repeat with a projected mismatch implies an old miss too.

Compare fixed low widths 1, 4, 8 and 31. On every possible loss, **grow** adds one low bit, **double** doubles width up to 31 and **move** advances the selected bit cyclically through the 31 positions. All three start at the lowest bit and write the current cue under the new rule. No previous full cue survives. Count the sign and charge 5 control bits for grow and move, 3 for double. Report mean occupied payload, peak, loss certificates, gross losses and gains checked on sealed fields, and joint service. Use the known word boundary for initialization. Program, physical learner, public evaluation point, within-word processing and audit output are separate costs. Compare fixed 8 against the changing reads even if it wins.

### Which update can guarantee a finite number of errors?

**Follow-up fixed after the first replay.** At about nine occupied bits the doubling rule lost 980 old hits and the fixed eight-bit tag lost 40. Compare equal hard caps of 6 through 10 total bits. The additional hypothesis is that some stretches present two distinct fingerprints, one per sign. Count stretches by the shortest such partition after the replay. The reader sees no boundaries. The hypothesis can fail on every step.

For any finite class of possible stationary relations between the current cue and its revealed label, the minimum number of deterministic states for bounded mistakes on every compatible sequence is the smallest family of response functions covering every relation. Each relation must have a function correct on its entire support. Otherwise an adversary in that relation can supply a mistake at every step. Conversely, cycle through the functions only on scored mistakes. A correct function is reached within one pass or fewer mistakes occur. Here we assume that every supported pair can recur in arbitrary order with service available, and charge all persistent information including the clock. For a finite segment the guarantee is at most one less than the number of functions from any initial state.

**Two cues.** Encode each fingerprint as the set of states guessing one. For both orientations of any pair to be possible, neither set may include the other. With $M$ states the largest such family has size $\binom{M}{\lfloor M/2\rfloor}$. Indeed a random ordering of the states has any prescribed $j$-set as its first $j$ elements with probability $1/\binom Mj$, and these events are disjoint. All middle-sized sets attain the bound. Thus 34 states fit $2^{31}-1$ cues, and 33 fail. Test the 34-state cycle using the first subsets in lexicographic order. A second six-bit implementation keeps a bit index $i$ and polarity $c$. Predict $X_i\oplus c$. After an eligible mistake advance the index cyclically, setting the new polarity to match the just revealed pair. Within a stable segment at most 31 mistakes occur because some bit differs. Both start at state zero with no extra first-word exception.

**Faster separation with more room.** In the previous match reader, pack the index and one mixed-radix digit in disjoint ranges. For a $B$-bit cap including the sign, take the smallest number $m$ of radices with sum at most $2^{B-1}$ and product at least $2^{31}-1$. Use a balanced split, larger radices first, and read in order from the least significant digit. Balancing maximizes the product since $(a+1)(b-1)>ab$ for $b>a+1$. Injectivity requires this product in the disjoint-range family. On each possible loss advance cyclically and encode the current digit under the new index. One digit separates any pair. The first reply in a segment can cost one additional mistake before its sign is stored, giving at most $m$ eligible misses per segment. Compare with retaining the low $B-1$ bits at every cap. Also count the actual gross losses against the old reader. No thresholds or segment labels reach any prediction.

**Why 34 can replace a large memory here.** Axiom I gives the exposed cue and the later correctness bit. Axiom II confines the reader to its paid state between requests. Axiom III can now price a change of the map from that state to the next guess. Under the added recurrence assumption, the observation used to change this map is simply an eligible mistake. The state indexes a working law. The 34-state argument uses [Sperner's theorem](https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec_full.pdf#page=13), with $\binom{33}{16}=1{,}166{,}803{,}110$ and $\binom{34}{17}=2{,}333{,}606{,}220$. The 6-bit count covers retained state alone. Computing a subset membership test has a cost. The universal cue domain is an assumption. A restriction to physically realizable pairs may reduce the minimum.

**Why unrestricted retirement costs more.** Suppose every next fingerprint is allowed with a label that makes the old rule correct and $J=1$. For an alphabet of size $P\ge3$ exactly $2P$ states after initialization are necessary and sufficient for sublinear worst-case cumulative loss to that rule. Store the previous cue and sign for sufficiency. For necessity take a reachable bottom strongly connected component of the finite product of old and new states on these continuations. Every transition there must be correct. A mistake lies on a repeatable cycle of positive loss. The projection covers every old state, since each change of cue flips the sign and a three-cue loop reverses it. Distinct old states require distinct response functions. With the same sign, test one of two different previous cues. With different signs, test a cue outside the two. Thus merging any two states fails. An arbitrary first reply costs at most one and does not change this rate argument. This is a claim about the declared alphabet game. It does not assert that such a sequence occurs in the simulator.

**When even one fixed partition fails.** If two distinct cues share a tag, alternate them with opposite labels and keep $J=1$. The fixed match reader loses every comparison after the first. A turn through separating digits pays at most $m-1$ such losses following initialization. A uniform improvement on short records does not follow. The [full replay](../results/pb_gcfa/online/RETIREMENT.md) finds that a fixed projection often wins. For other scores and unavailable branches see the [finite comparison](RETIRED.md).

### Paying for a change before learning the lifetime

**Exploratory replay plan.** [Retirement](../results/pb_gcfa/online/RETIREMENT.md) showed a cost of changing tests on the first panel. Keep the separate [four-layout chains](../results/pb_gcfa/online/IMPLICIT.md#transfer-against-a-continuously-learning-peer). Original service totals are known. Freeze this new comparison before evaluating alternative width trajectories. Include all 24 chains, all seven controllers and all 512 requests per chain, with no signal at a layout change. No new physical data. Retain only the preceding sign and the low $b$ bits of its fingerprint, $0\le b\le31$. After the first request take $b=0$. Couple private requests to keep the physical paths unchanged.

Let a scored error cost one. On an eligible mistake after the first request, the sign flipped despite a matching tag (offer one extra bit) or it repeated despite a mismatch (offer to release one bit). A wrong flip prediction even at full width can be unavoidable. Each occupied bit costs $\rho$ per comparison and offers a downward adjustment with total mass $\rho b$. Activating one bit costs $K$, releasing it is free. Divide each directional mass by $K$ to get the probability of its move. The events are disjoint, with remaining probability assigned to holding. Suppress moves beyond the endpoints. Make the final update even if the tape stops. Never reset the chosen width. Price all combinations $K\in\{2,4,8\}$, $\rho\in\{0,1/256,1/64\}$. Also test $K=1,\rho=0$. The primary illustration is $K=2,\rho=1/256$. Tariffs are declared exchange rates, not measured hardware prices.

Compute the full expectation on the fixed physical records by propagating the distribution of widths offline. Compare charged eligible errors plus expansion and rent against the best clairvoyant width trajectory, the best fixed width in hindsight, fixed 8 and 31, growth after each possible loss without retirement, and a reader that omits error-driven shrinkage. Report actual joint hits too. Give the clairvoyant programs a free initial choice after paying the corresponding acquisition and allow them to skip any terminal purchase. In the common interface the sign and 5-bit selector are shared. Separately charge the adaptive reader for selector storage against hardwired alternatives. Distinguish a bound on the excess attributable to reading from total physical misses. Compute per-chain means across controllers and sample SD across chains.

**Second comparison after the first ten tariffs.** At the primary price the one-step randomized policy cost 68.723 per chain versus 42.326 for immediate growth. Test whether a paid downward change should survive a contrary observation. Fix these comparisons on the same panel. Expand by one on a scored insufficient match, clearing a pending flag. A scored error on a sign repeat sends a downward vote. In the absence of a scored error, send one with probability $\rho b$. On the second vote delete one bit and clear the flag. **Wait** ignores successful comparisons. **Witness** instead cancels the flag, including any rent vote on that receipt, whenever the current correct answer would have failed with one fewer bit. Count one extra retained bit and report its acquisition and holding cost. Include an immediate growth control with just one vote required, no cancellation. Retain the old comparison even if no variant improves it. The new claim is empirical and the worst-case bound is weaker.

**Can the selector itself ever repay?** At the primary price the 5-bit selector costs $5(2+511/256)=19.98046875$ if separately acquired and held. Even with future knowledge, 33.097 plus that charge exceeds 48.820 for a fixed eight-bit tag on the mean. Test whether one can already exclude this family using only what the fixed reader observed. Retain per receipt just eligibility, sign agreement and the position of the first differing bit if it lies in the issued prefix. Allow all completions of that record. Compare the extremal optimal bills with a fully informed verifier. Measure the value of permitting deletion relative to a clairvoyant growth-only schedule. Repeat for the deployed growth-only reader. No source acquisition or fitted thresholds are credited. Include all ten prices, all controllers and all failures.

**Freeze a stronger question.** The fixed eight-bit record gave the same lower and upper mean optimal bill at every tariff to three decimals. Test equality separately for all 168 streams, each prefix and every price. After the current prefix, allow a buyer to prepare any of the 32 widths for the next request, paying for added bits. Compare the two full vectors of minimum bills under favorable and unfavorable completions. How often does the scalar optimum agree now while some future continuation can still change the comparison? Keep all prefixes and report the last cut separately. The proposed witness demands one particular digit repeatedly on the abstract cue interface. It has no claim to be a physical command in the simulator.

**Outcome.** The [full argument](CONTINUATION_PRICE.md) separates estimating the past bill, preserving the value of every later precision demand and issuing a paid edit. The [paired results and failures](../results/pb_gcfa/online/PRICES.md) include the selector charge and all prices.

### The record selects the next rule

**Protocol before the new comparisons.** The separate five-bit selector in [the price study](../results/pb_gcfa/online/PRICES.md) erased the average advantage even of a future-informed comparator. Keep its common off-policy request coupling and prices. Test a fixed-size register whose joint value selects either an ordinary response or a temporary predicate. Count the sign inside the cap this time. Old chains are development data. New chains 150 through 181 use the same driver, the untrained root correction law only, four successive layouts each, 512 requests per chain, no reader reset between layouts. No other controller, simulator modification, training or threshold adaptation is proposed.

For a cap of $B$ bits use the smallest $s$ with $D=\lfloor(2^B-s)/2\rfloor>0$ and $D\binom{s}{\lfloor s/2\rfloor}\ge2^{31}-1$. Use $2D$ states for the last sign and residue of $X$ modulo $D$. Predict the last sign on a match and its opposite otherwise. Assign the quotient of $X$ by $D$ the corresponding middle-size subset of $s$ positions in lexicographic order starting from zero. A spare position predicts its membership bit. Guess zero on the first request and write an ordinary state.

After an eligible false match (opposite signs, same residue), sample uniformly among the spare predicates correct on the current cue. Keep a selected predicate until its first eligible miss. At that point write the ordinary state for the just revealed cue. Integrate the fresh draws exactly. Controls are an ordinary tag at the full cap, the same reduced modulus without repairs, the [previous digit cycle](#which-update-can-guarantee-a-finite-number-of-errors) or bit phase at six bits, and a deterministic reserve that starts with the first compatible predicate and advances to the next compatible predicate after each wrong answer, returning to ordinary when none remains. Also show a two-state spare using quotient parity and its complement, which can alias permanently. All controls with unused states are billed at the same cap.

**Primary** is six bits against the five-bit tag plus sign, with paired difference in expected joint hits and a two-sided exact sign test across new chains, dropping ties. Report all caps 6 through 10. At $K=2,\rho=1/256$ use the older 24 chains and all seven controllers to choose separately the best fixed size among constant low tags with 0 through 31 retained fingerprint bits and the best cap of the proposed rule among 6 through 10. Maximize mean joint hits less the full register price over the 511 paid comparisons. Break ties toward smaller caps. Compare those choices on new chains, keep the original 31-bit reader, separate search, temporary computation and acquisition costs, and retain failures. No claim about block placement follows.

**Development decision before scoring new records.** Fixed and repaired readers both selected six bits counting the sign, scoring 439.482 and 441.111 expected hits net of the common tariff per stream on development. The planned primary comparison is thus also the transfer comparison. The new physical records have been generated without evaluating the new readers on them.

### Can several readers share the right to change?

**The individual test failed.** On 32 fresh chains the six-bit random repair gained 0.2654 ± 11.2821 expected joint hits over the full-budget fixed tag, 13 wins versus 19 losses ($p=0.3771$). Its gross gain over the same 17 residues without repairs was 9.6716. Compression displaced useful ordinary distinctions. Preserve these negative results.

**New design, fixed before new data.** Let eight readers operate concurrently on independent physical streams. Reuse the exact same single-reader update. Permit at most one to retain a corrective predicate across any boundary. Eight separate six-bit readers and one joint record each get 48 retained bits. With $s$ predicates and $D$ ordinary tags require
\[
 D\binom s{\lfloor s/2\rfloor}\ge 2^{31}-1,\qquad
 (2D)^8+8s(2D)^7\le 2^{48}.
\]
Maximize $D$, then minimize $s$, giving $D=25,s=30$. The joint code carries the identity of the reader using a predicate. No separate owner or occupancy flag. After delivery, preserve the current predicate until an eligible failure. It then returns to ordinary and is ineligible for the new draw on that tick. If free, choose uniformly among readers issuing an eligible false match in ordinary mode. An unselected contender writes its ordinary state from the current pair. All predictions precede every current label. Share capacity only. Actions, cues and law fits cannot be borrowed across streams.

**New panel.** Use root chains 1000 through 1255, 512 requests each. Keep consecutive groups of eight in numerical order, without re-pairing. These 32 groups are the units of comparison. Integrate the coin distribution conditional on each physical record. Primary criterion is positive mean change in joint hits per chain and a two-sided exact sign test below 0.05 excluding ties against independent six-bit fixed tags. Also report separate six-bit repairs, parity, the 25-tag ablation, unrestricted simultaneous repairs with the same 25 tags at their true capacity, and the original fingerprint reader. Report occupancy, blocked offers and a worst-case contention example. This is a test of shared memory. It makes no claim that unrelated roots have learned common physical laws.

**Post-primary question.** The 48-bit policy improved by 2.9942 ± 4.0249 joint hits over fixed tags (25 of 32 groups improved). The old predicate can stay correct after a shift even when its ordinary substitute is equally good. A permanently blocked requester could then lose every trial. On the same data test a single change to the transition. Give a current eligible ordinary conflict priority over a successful resident, which reverts to the ordinary record for its own just-revealed cue. Keep the uniform admission law and all other charges. Compare to the original pool, checking both the sacrificed resident value and the newly admitted value from the perspective of the unlimited comparator. This is exploratory. The theoretical target is finite expected mistakes for an unannounced stationary segment with at most one pair colliding in the ordinary tags, from any starting state.

**Outcome.** [Counting, finite mistakes and the displacement identity](SHARED_RECORD.md) establish the assumptions for a shared record. The [two fresh panels](../results/pb_gcfa/online/BINDING.md) retain the individual failure, the group comparison, all controls and the cost of giving way.

### Can a retained rule check its own binding?

**Protocol before new scores.** A successful predicate can indefinitely block a requester on the [48-bit port](SHARED_RECORD.md). Capacity actually admits up to 38 symbols for the owner with 25 residues per ordinary reader. Keep 30 local predicates and use 37 owner symbols. At each delivery encode local predicate $r$ at residue $u$ as $(r+ku)\bmod 37$. Set $k=1+(z\bmod 36)$, where $z$ is the previous-sign field **being written** of the other seven ordinary readers, in increasing reader order, first bit least significant. For decoding recompute $k$ from those stored signs before any new sign is exposed. Subtract $k$ times the new residue modulo 37. Use the recovered predicate if below 30, otherwise guess zero and retire on this delivery. Retire eligible mistakes in the usual way. On continuation encode the recovered local predicate against the latest residue and fresh address. The former owner never requests on the release tick. Keep admission identical. Spare signals serve as an address only. Readers see other readers' past signs through this address, requiring joint control of the record.

Use new independent root chains 2000 through 2255, consecutive groups of eight, 512 requests per chain without notices. The **primary comparison** is mean expected joint hits per chain against protecting the former predicate, with positive paired mean and two-sided exact sign test below 0.05 over 32 groups dropping ties. Integrate admission choices. Include unconditional preemption, constant $k=1$, independent fixed six-bit records, two-state parity corrections, and the full fingerprint reference. For diagnosis split effects into the changed answer on a binding check, admission and the value of continuing with a different or retired predicate. Count missed releases, occupied steps, invalid symbols, simultaneous demands and cases with an immediate correct yet invalid read. No group rearrangement, extra clock, alternate modulus or additional trial is part of the primary comparison. Test geometric loss of stale tenure separately on the finite abstract interface, including null cases with fixed addresses and with no changes of residue.

**Exploratory follow-up after the primary comparison.** On 256 fresh chains rotation gained 0.3694 expected hits per chain over protection (28 of 32 groups positive), yet the change in continuation value from replacing predicates cost 96.618 hits. Test whether a self-check can preserve the old prediction exactly. Use 38 owner symbols. Given the 7-bit address, assign up to eight predicate indices one duplicate each. Assign 34 tests per predicate in consecutive groups of eight across addresses by enumerating $j=30t+r$ for test column $t$ and predicate $r$. Use the first 25 rows of a normalized order-36 Paley II matrix after removing the first and last columns. A changed duplicate bit releases the owner after answering with the original predicate. Audit the same data against protection and rotation. This design targets the worst conditional detection probability under 128 equiprobable addresses and full recoverability of the predicate. It was not selected before scoring these chains.

### Confirmation of selective release

**Development result.** With predicate-preserving checks on chains 2000–2255 the expected gain over protection was 0.4539 ± 0.3304 hits per chain (32 of 32 group means improved). Against rotation it was 0.0845 ± 0.1826. Treat this as exploratory. Freeze the implementation in the same commit as this plan.

Use new root chains 3000–3255 with the identical protocol and no rearrangement of the 32 consecutive groups of eight. Test these fixed ordered claims on expected joint hits per chain. Demand a positive mean paired gain and a two-sided exact sign test below 0.05 on non-tied group means. Stop confirmatory interpretation at the first failure but report every result.

1. The lossless marker improves on protecting the occupant until an eligible mistake.
2. It improves on context-independent release on otherwise surviving steps with probability $1/47$. This approximate release-rate match rounds $(4818.883-925.217+359.320+92.184)/92.184$ from the development tape, ignoring terminal occupancy. Keep the observed refusal and release rates on new data.
3. It improves on the earlier 37-symbol rotation.

Report a cheaper address test as a descriptive control. Partition predicates by their index modulo four. The low two address bits select a class. The other five specify a binary linear test on the five-bit residue, including the zero test. An assigned predicate gets a duplicate when the selected parity is one. Its worst-case detection probability is $1/8$ under uniform independent addresses. Retain preemption, independent fixed six-bit, parity-repair and full fingerprint controls, expected occupied steps, voluntary releases and signed price contributions. Include a single-draw execution of the actual packed marker against protection, using common private admission draws by group and time from NumPy default_rng(4300000 + group index from zero), drawing one uniform contender index via a common rank divisible by every count 1 through 8 and one predicate index among 15 every step. This diagnostic includes coin noise. The mean over the complete lottery is the registered statistic.

**Outcome.** [The optimum for lossless recovery](BINDING_TEST.md) is 17 separating addresses out of 128 under the stated code and source conditions. [Both new panels](../results/pb_gcfa/online/CHALLENGE.md) separate the rotation test from marker development and confirmation. All three ordered confirmation comparisons passed. The extra address over the linear marker had no demonstrated performance premium.

### Can an action diagnose a change while it runs?

P2. [The old two-cut argument](#one-request-gives-a-signed-constraint) held the duration fixed inside a word. Remove that assumption. Draw a fair one- or two-tick first exposure $a$, then independently draw $b$ for all eleven remaining calls. Keep the previous redraw rate for direction. Use one continuous physical episode per seed and arm. A mistaken release affects later trials.

Hypothesize that the native signed response is proportional to cumulative command minus $\alpha$ times the last native command. Assume local image distance is strictly increasing in absolute separation. For a signed prefix $X,-Y$ the first displacement is $(a-\alpha)X$ and the second is $aX-(b-\alpha)Y$. A useful new action would separate all four histories by sorting the three distances while preserving a later controllable reply. Equal prefix cost means $X+Y=2048$ in port units. Test whether an old, calibrated scale can instead distinguish $a,b$ separately using first and second movement.

[Development implementation](../checks/within_word.py) uses the old four source trajectories, then seeds 40000–40007 with 128 scored requests each. Compare the old adaptive learner, a frozen single-duration correction, two independent readings of amplitude, ordinal decoding at the old prefix and ordinal decoding at the prefix maximizing the minimum gap on the even grid. All use two previous-sign sketches indexed by the inferred initial duration. Score simultaneous exact RGB return, sign reading and requested response. Also report sign-independent control, duration decoding and registration on the next request. Source gains and thresholds are compiled from old observations. The apparatus keeps hidden durations out of the learner inputs. Development only. Any changes require an untouched panel.

### A mixed response can teach a new reader

Pilot f61a1b9. The scale-calibrated two-reading control passed all 1,024 physical requests. Ordinal detection confused 18 cases, all in the long-long class. Test an internal repair. Under the hypothesis above, let $0<\alpha<1/3$, $2/(2-\alpha)<Y/X<1/(1-\alpha)$. A middle-ranked anchor-to-second distance occurs exactly on a mixed-duration request. That value falls strictly between both pairs of short and long responses. Save it once to classify subsequent words. This needs a common separating cut across words, a stronger assumption than the first ordinal read.

Reuse only the first unambiguous successful quiet response in the first source stream. The search stops on request 4 at $z=1408$. Also test two readers that start on exactly the same information except for that integer and update a shared gain after signed failures. A competing cold reader uses the old prefix, online extrema and the same updates. Use the development seeds for checks.

**Fresh comparison.** Seeds 40100–40131, 128 consecutive requests each, at 224 and at 160 with paired seeds. Count each seed once by pooling both resolutions. At 224 retain all original arms. At 160 use the stronger area-adjusted split and fixed-scale split, with the original scalar fork and both ordinal controls. Compare the six new policies at each size. Charge four lost services once per paired seed for any one-receipt transfer. Two directional primary tests on paired seed counts, exact one-sided sign tests omitting ties at 0.025 each.

1. Does saving the first mixed threshold improve joint hits over reading the three ranks afresh with identical source and prefix?
2. Does one initial source correction beat the otherwise identical continuously learning cold peer after the four-request charge?

Keep cold learning with the old prefix, calibrated controls, misses on unchanged and changed words and the costs of using the full source visible regardless of the outcomes. No claiming a gain over a better cold rival from a win on the matched initialization test.

### How to make a probe teach its own scale

**What follows from the axioms.** Axiom I fixes which exposures are available before closing. Axiom II charges for a distinction that survives to another request. Axiom III compares complete services including acquisition and missed replies. None specifies the following motor, sensor or request distribution. This is a constructive case of P0, P1 and P2 on a restricted port. The crucial edit makes two motions in one request supply a calibration for later requests.

**A test for an unseen branch.** Fix an observed prefix $o$ at a decision deadline. Write $W(o)$ for all continuations compatible with the declared hypotheses and $C_w$ for the set of feasible remaining controllers that pass in world $w$, including any required release. A deterministic common continuation exists exactly when
\[
 \bigcap_{w\in W(o)} C_w\ne\varnothing.
\]
Necessity follows by applying the chosen controller to every compatible world. Sufficiency follows by selecting one member for each prefix if the resulting table is affordable. Controllers include the right to branch only on subsequent observations available before each subsequent act. Pairwise agreement can miss an empty intersection. This test prices a blind spot only relative to a justified cover. A single quiet reply cannot certify which continuations belong in that cover.

Here each request has a private preparation sign, a first exposure lasting $a$ native ticks and the next eleven lasting $b$ ticks each. The holds range over $\{1,2\}$. The agent sees no durations. Use the signed axis of the preparation for the following proof only. Assume that at native tick $n$ the displacement since rest, up to a positive common scale, is
\[
 L_n=\sum_{t=1}^n u_t-\alpha u_n,\qquad 0<\alpha<1/3 .
\]
This reduces to the [earlier response](#one-request-gives-a-signed-constraint) when the exposure stays constant. Assume three RGB dissimilarities share a strictly increasing transform of absolute separation inside each request. The transform can change across requests for the ordinal result. Pixel ties, clipping, changes of axis during a request, long memory or contact with another object can violate these hypotheses.

**Two exposures suffice.** Apply $X,-Y$ with $X>0$, $\lambda=Y/X$. Divide local displacements by $X$. For the three images at rest, after the first command and after the second, the three distances before the sensor transform are
\[
 A=a-\alpha,\quad B=|a-(b-\alpha)\lambda|,\quad
 C=|(b-\alpha)\lambda-\alpha|.
\]
$A$ depends only on the initial duration and $C$ only on the subsequent duration. Subtracting the first displacement removes its unknown duration, giving the two calibrated readings behind the strongest old-prefix control. For a scale-free question choose
\[
 \frac{2}{2-\alpha}<\lambda<\frac{1}{1-\alpha}.
\]
Write $u=1-(1-\alpha)\lambda$ and $v=(2-\alpha)\lambda-2$. Then $0<u<\alpha$ and $0<v<\alpha/(1-\alpha)$. The observed ordering is as follows.

| Holds | $A$ | $B$ | $C$ | Increasing order |
|---|---:|---:|---:|---|
| 1,1 | $1-\alpha$ | $u$ | $1-\alpha-u$ | B C A |
| 1,2 | $1-\alpha$ | $1+v$ | $2-\alpha+v$ | A B C |
| 2,1 | $2-\alpha$ | $1+u$ | $1-\alpha-u$ | C B A |
| 2,2 | $2-\alpha$ | $v$ | $2-\alpha+v$ | B A C |

For example $2u<1-\alpha$ and $2v<2-\alpha$. Thus all four histories separate before closing. An action before the second exposure cannot reveal a fresh independent $b$. The two-exposure result is sharp for identifying the pair on this clock.

**Why the old question aliases.** With $\lambda=3$, histories 11, 12 and 22 all give order A B C, while 21 gives B A C. The exact closing commands for those first three cases, divided by $X$, are $2g_1,5g_2/2,2g_2$ with $g_b=b/(b-\alpha)$. They are distinct on the open lag interval. For equally likely histories, any reader restricted to the old within-request ranks can therefore close exactly with probability at most $2/4$. This is achievable in the real-command model by choosing one answer for each rank. Known cardinal scales or histories informative about $b$ weaken the obstruction. Nor does it bound exact pixel return if several closing commands render the same image.

**Which pair to issue.** At fixed effort $E=X+Y$, the smallest separation between ranked distances is at most $X\min(u,v)$. The two bounds $(2-\alpha)X-(1-\alpha)E$ and $(2-\alpha)E-(4-\alpha)X$ increase and decrease respectively. Equating them gives
\[
 X_*=\frac{3-2\alpha}{6-2\alpha}E,\qquad
 Y_*=\frac{3}{6-2\alpha}E,\qquad
 \text{gap}_*=\frac{\alpha}{6-2\alpha}E .
\]
At this point $u=v=\alpha/(3-2\alpha)<1/7$. In the table the remaining adjacent gaps are at least this large in normalized units, proving optimality on the intervening interval. On the actuator grid the implementation checks all even $X$, so either release ratio is integral. Optimality concerns additive error **before** the monotone sensor. Arbitrary monotone transforms can shrink the observed margin without limit.

**When one observation teaches a threshold.** In the table $B$ is the middle distance exactly on mixed requests. On either mixed request
\[
 \max(A_1,C_1)=1-\alpha < 1 < B_{\rm mix}
 < 1/(1-\alpha) < 2-\alpha = \min(A_2,C_2).
\]
Here the subscript on $A$ or $C$ selects its own exposure. Saving the observed middle value once therefore provides a common cut for both measurements. Under a stable sensor it recovers every subsequent pair without recognizing the much closer diagonal orders. With varying sensors the exact additional condition for this fixed comparator is that both future short readings stay at or below the stored cut and both long readings exceed it. A wrong first witness can persist. A complete ordinal read needs no such condition. A noisy diagonal comparison can benefit from the stored number even when the ideal model predicts a tie in performance between policies.

This is a finite-capacity statement. A count on $3s^2$ bytes and an unset value take $\lceil\log_2(3s^2+2)\rceil$ bits. Reuse the impossibility test above for compression. Two distinguishable cuts can share one code only if no admissible future reading between them ever needs incompatible replies. The table gives an explicit upper bound. It establishes no universal memory lower bound for an arbitrary camera.

### Paying for a transferred action

**One correction, two durations.** In an old constant-duration request with deficit $D$, exact closure gives $q=Dg_b$. If $q/D>4/3$, then $b=2$ is impossible for $\alpha<1/2$. In our narrower family a value $4/3<q/D<3/2$ identifies the short exposure and fixes $\alpha=1-D/q$. The first qualifying successful quiet source observation occurred on request 4 at $q=1408$, $D=1024$. The transferred integer ranges from 1366 to 1535, so an agreed code needs eight bits. This derivation is exact for real closure. Equality of images only gives an estimate. The one-integer reader sees neither source camera thresholds nor hidden durations.

For any inferred pair set $d=Y-aX/b$. In units of $b-\alpha$, residual displacements after closing with $z$ and then issuing the quiet command $-k$ are
\[
 e=z-g_b d,\qquad r=g_b(z-d)-k .
\]
The first expression follows by summing native inputs. The second includes the actually executed $z$. Round $g_b d$ for $z$ and $g_b(z-d)$ for $k$. Both can be negative. If rounding gives zero for $k$, try the smallest nonzero magnitude in the direction of $d$. The opposite response must still be observed. In preparation coordinates, for actual fourth input $w$, release with $d-z-w$ then seven zeros. The cumulative native command is exactly zero for a correct ratio $a/b$, even with rounded corrections. A wrong ratio leaves $X(a-b\hat a/\hat b)$, so the next request can inherit the mistake.

**A continuously learning rival.** Keep the integer interval $1025\ldots1535$ for $q$. Aim initially at its midpoint or at the inherited answer. For a failed close use the sign of the difference of squared image distances from the first cue to the anchor and to the failed reply. With positive cue location $P$ and signed residual $R$, that sign equals the sign of $R$ when $R<2P$, $R\ne0$, and squared distances increase strictly. On a quiet failure after successful return use the final reply instead. Since $g_b$ increases with $q$, the direction for the next estimate is $-\operatorname{sign}(d e)$ on a failed close and $\operatorname{sign}((z-d)r)$ on a quiet miss. The second inference holds at fixed executed $z$. Use the sign of $d$ for the second factor $z-d$ in implementation, a heuristic when rounding gives $z=d$. Move past the tested integer and bisect. On contradiction reopen the range. Count every miss and withhold an update on zero contrast. A wrong duration, a camera cell or a sign error can invalidate the cut. These updates are a testable rival, with no convergence guarantee on the simulator.

**Limits on foresight.** If a new fair duration is chosen for the closing command after the final image, two indistinguishable prefixes can require $z_*=(bY-aX)/(c-\alpha)$ for $c=1,2$. With nonzero numerator and disjoint accepted intervals the exact hit ceiling is one half, even with unlimited internal memory. A new observation or a restriction on the next change is necessary. This is the same intersection obstruction at a later deadline.

### The largest permission that preserves release

P0 and P3. [The first mixed witness](#a-mixed-response-can-teach-a-new-reader) won in 24 paired seeds and lost in six. It still lost 299 services overall. In the 224 panel seeds 40109 and 40122 inferred a mixed request on a diagonal one. Seeds 40125, 40127 and 40129 correctly recognized the initial pair yet retained counts above 2,400. Subsequent mixed cases often lay entirely below those counts. Success on the present diagnosis does not warrant a persistent change of scale.

Here is a permission rule with no tuned trust score. Compare two proposed decoders $P,Q$ at a common prefix. Regardless of the requested bit, the delivered command and the intermediate rounding, the difference in end displacement after release is
\[
 L_{\rm end}^{P}-L_{\rm end}^{Q}
   = b X(\hat a_Q/\hat b_Q-\hat a_P/\hat b_P).
\]
As $b X>0$, equal inferred ratios are necessary and sufficient for the new decoder to leave this terminal displacement unchanged for every true pair. This is the largest such permission within the response model. It holds even if both answers are wrong. In particular a retained measurement can switch 11 and 22. It cannot override 12 or 21. The physical statement leaves the within-word score, later reader records, image occlusion and external contact unconstrained. Test consecutive full-frame registration separately.

**Independent test fixed after the failure.** Use seeds 40200–40231 with both earlier resolutions and the same stream protocol, 128 requests per resolution. Keep the raw ordinal reader, unrestricted first witness and area-adjusted split. Scoped limits the first witness to the equal-ratio class. Checked additionally retains a witness only after successful physical control, expiring it on the first physical miss. Blank and seeded use that same permission and expiry, the common midpoint design and continuous cuts. Only seeded receives the source integer. Compare the 32 paired joint counts pooling resolutions in three one-sided sign tests ignoring ties, each at $0.05/3$. Require positive aggregate difference as well as a passing test. No development on these seeds.

1. Scoped against the unrestricted witness isolates permission.
2. Checked against the raw ordinal reader tests whether keeping a measurement helps over the same action without memory of its scale.
3. Seeded against blank charges the four initial services once per pair.

Report all results including the best calibrated control, path registration, effort, worst paired differences and mixed words. Treat the checked versus scoped comparison as descriptive. The earlier tests stand independently.

**Observed boundary.** The [independent panel](../results/pb_gcfa/online/WITHIN_WORD.md#independent-test-of-limited-permission) supports the full rule against fresh ranking. The permission-only comparison remains inconclusive. Neither priced initialization test passed.

**What survives a return.** For two readers with the same current cue code and chosen duration pair, the response index can still differ. Write their stored records as $R_t^P,R_t^Q$ and their common cue as $c_t$. A deterministic reader $V(c_t,R_t)$ can disagree only if the relevant records differ. Those records start empty. Trace the discrepancy back to a previous difference in writing or routing. This argument needs no alternate-world prediction. On two actual paths, partition the joint-score difference $J_t^P-J_t^Q$ into the disjoint cases of different chosen pairs, equal pairs with different sign guesses, and equal decisions. The last term checks for residual physical disagreement. In the [recorded comparison](../results/pb_gcfa/online/WITHIN_WORD.md#where-the-528-additional-replies-came-from) these sums were $396+132+0$. Thus a return of the measured physical variables still permits a later service gain through the internal record. A price on growth that stops at the next physical return can lose that term.
