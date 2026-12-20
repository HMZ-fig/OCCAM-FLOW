# Where the coupling comes from

[Current PB-GCFA architecture](PB_GCFA.md#current-design) · [Design checks](../checks/pb_design.py). The records below explain earlier experiments and the origin of the coupling assumptions.

Read the [three axioms](../../Meta/META_THEORY.md), the [equation index](JEPA_DERIVATION_RECORD.md), the [full derivation](JEPA_CAUSAL_QUOTIENT_THEORY.md) and the [executable core](../model/growing_flow_world_model.py) together. Keep the earlier equations and the evidence that led to them.

An intervention has an order, the observer has finite resources, and an approximation must pay for the distinctions it keeps. Start at a sampled history $h$. Two histories can share a continuation only up to an action family and an error tolerance. If each replacement has output error $\epsilon_i$ in a metric and later operators have Lipschitz constants $L_j$, composing the triangle inequality gives
$$d_{\rm out}\le\sum_i\epsilon_i\prod_{j>i}L_j.$$
A skip must pass the same downstream test. This is why a tower can lose its layer labels. One reusable state can stand in for several histories. The direction of that substitution and the direction of physical recoil can differ. No universal scalar height follows from a cyclic coupling graph.

The [finite reversible cut](../../Meta/FINDINGS.md#reversible-realization-of-a-logical-state) constrains how a predictive state can be implemented. A physical copy needed to keep the update injective can carry no new predictive distinction. Count those bits separately from discovered entities. The floating-point model tests the graph hypothesis. It has no reversible hardware or entropy-export guarantee.

Keep $K_0=1$, $\Psi(s_i,s_j,0)=0$, $U_t=\widehat F(o_t)\oplus\widehat R(\mathcal A_t)$ and $\vartheta_i=(q_i^{ext},q_i^{int},\xi_i,\alpha_i)$. Read $(\rho_{int},1/\alpha_i,ref_i)$ after growth. Mitosis proposes. Compare predictions of the same future parent from pre-action evidence with and without a candidate $C$, at fixed other evidence $Z$ and randomized action $U$.
$$G=E\log_2\frac{q_+(Y\mid Z,U,C)}{q_-(Y\mid Z,U)}
=I(Y;C\mid Z,U)+E D_{KL}(P_-\Vert q_-)-E D_{KL}(P_+\Vert q_+).$$
Here $P_\pm$ are the corresponding true conditionals. The identity follows by inserting both true densities. A positive score can reflect unequal approximation error. Under equal Gaussian floors the observed difference is $(\|e_-\|^2-\|e_+\|^2)/(2\ln(2)\eta^2)$. Core T13 discounts visits and uses by 0.92, clips negative average savings and charges $\widehat N_{visit}h_2(\widehat\nu)+p/ref$. Its default evaluation tax is zero. A readout of the same latent body twice cannot identify which image exerts force. If both views are exact copies then *both* unique gains vanish. Breaking this symmetry needs another intervention.

The meta update measures what the next reaction means after compression. For retained $Z=f(S)$ and probe $U$ selected from $Z$, the chain rule yields
$$I(\Theta;Z,U,Y)-I(\Theta;S)= I(\Theta;Y\mid S,Z,U)-I(\Theta;S\mid Z,U,Y).$$
This information about a law differs from the root control information $I(A;Y\mid s)$. Losing the pre-action setting may destroy the interpretation of a perfect observation.

## What is actually in memory?

A flow describes an evolving state coupled to an input and an update law. The implementation is split across instruments. A row in a tensor by itself does not guarantee continuity of identity. The row could be re-created from a fresh observation every tick.

| Inspect | Stored or passed at runtime | Boundary of the evidence |
|---|---|---|
| [GrowingFlowWorldModel](../model/growing_flow_world_model.py) | A ModuleList starts with one FlowGene. Each gene holds external and internal queries, a learned-parameter vector xi, a scalar pace, lineage and accounting fields. Mitosis appends a gene and pruning rebuilds the list. | The list holds parameters. The caller supplies states and the history windows. There is no universal recurrent table that is automatically kept aligned through pruning. The optimizer must also know about any new parameters. |
| [Calibration](../benchmarks/exchange_data.py) and [exchange](../benchmarks/exchange.py) | Inspect pos and velocity before advance. Each has shape [batch,K,2]. Their concatenation is a four-component state per row. The exchange weights have shape [batch,K,K]. | The measured color vocabulary and response windows are replayed at reset. This run does not wait for new contacts to grow each row. The exchange law uses relative motion and shared parameters. It does not consume the genes' xi or pace. Dense pairwise computation includes weak interactions. |
| [Rooms](../benchmarks/s10.py) and [pulse](../benchmarks/s10b.py) | The readout can be purely internal. The room supplies products of retained measurements and the pulse study uses history statistics. | The experiment supplies the basis. The learned readout, one-bit recurrent control and planner are distinct. No shared learned latch or autonomous macro-skill is established. |
| [Video transition](../model/video_transition.py) and [lag fields](../model/lag_memory.py) | A fresh action root has shape [batch,1,width]. The comparison passes two grids of 64 patch vectors of width 384. A rank-r compressed history holds [batch,64,r] half-precision entries plus a shared dictionary. | This is a dense temporal predictor with a separately calibrated write. It resets the root at each forecast. Its active rank is shared across scenes, and its returned root state is not carried in the training loop. No dynamic discovery or sparse compute follows. |

The core sets the initial pace to 0.04 or 1 by query composition unless explicitly overridden. It is a Python float. Even a learned small fixed pace would not establish a latch. If \(s^+=(1-\alpha)s+\alpha x\), \(s=1\), \(|x|\le1\), then \(s^+\ge 1-2\alpha\). At 0.01, at least 69 successive inputs of minus one are required to cross zero. Rapid writing and long retention require an update that can depend on the incoming event, or another state capable of the switch. A small pace or an unchanged readout does not prove zero physical erasure.

For an actual unified flow table, a surviving row must have a stable identity when another row is deleted. The state, messages, parameters and references to it must follow the same identity. To establish autonomous use, remove alternate history caches and verify update closure and a change in future decisions. The [accounting for a permanent flow](../../Meta/FINDINGS.md#when-a-joint-measurement-becomes-an-updatable-state) explains why estimation of the readout alone cannot establish this.

## Which architecture follows from the port?

Start from the [working visual loop](../results/REPORT.md). A room provides images and a response to a command. The model binds a root to the actuator, retains visual distinctions through a change of view, predicts contact and uses the forecast to choose actions. All 36 evaluation runs passed at least three doors. A 32 by 32 central crop and a calibrated turn map made that problem easier. The principle to transfer is the closed loop. Success does not require a specific intermediate variable to have a human name.

**Port.** Only the root reads the issued action. A sensor can observe the whole world. Suppose a kinematic pusher always executes its command and moves a second body on contact. Its own motion has zero residual, even if every predicted consequence on the other body is wrong. A motor-error-only fork is blind to this case. Keep a common predeclared sensor response R for comparing controllers, including changes outside the actuator. A candidate may read autonomous motion. The absence of reverse physical force does not rule out an observation of forward influence.

**Cut.** Keep just enough of history h to answer the feasible future intervention questions to the required precision. Exact agreement of every future response law implies agreement after a common action and observation on their shared support by conditioning. This gives an updatable state. Its physical storage and communication must still fit the cut. In one sparse implementation a row carries a readhead, a state and parameters of a shared transition. A single input pass can update each live state. Only past reactions can affect the current graph. The payload of an edge must be available before use. A read of the whole uncharged history would defeat the cut.

**Edit.** At common retained evidence B, let D be the old details being removed and C a proposed replacement. For the same distribution of histories H and actions A, and executable online state updates, the change in ideal next-response code length is
\[
 \mathcal L(B,D)-\mathcal L(B,C)
 = I(C;R\mid B,D,A)-I(D;R\mid B,C,A).
\]
Insert the code with both C and D. This covers a birth, a deletion and a takeover with the same expression. When C is entirely computed from B and D, its first term is zero. Reusing a higher-order flow is then justified by the cost of the lower records or repeated work that it can replace within tolerance. Merely appending a redundant variable cannot increase available information. Apply [the extra update charge](../../Meta/FINDINGS.md#when-a-joint-measurement-becomes-an-updatable-state) if either update still requires missing information. Compare actual prediction costs under one code and charge the route. Global information, local access and execution time are different quantities.

## Current model from raw RGB

The current PushT sensor is the [joint ordered reader](../model/joint_anchors.py). The single root acts through one port. A scratch read is proposed on the residual map after predicting the early local field from a detached root code. Eight anchor distributions share an orientation and translation query learned on training RGB. The 32 rotations operate on the learned query itself. No target angle enters this procedure. Single images give eight ordered two-dimensional readings per row and a 16-dimensional appearance code. The [first dynamics fit](../model/anchor_flow.py) rolls the coordinates and velocities forward with immutable appearance and a shared kernel. Its one extra draft is inspected for action sensitivity before any claim of promotion. The [test](../checks/optical_gate.py) uses two independent hand permutations with the block fixed. See the [derivation](THEOREM_REGISTER.md#self-removal-and-intervention).

### Initial joint RGB experiment

[One native transition](../model/latent_root.py) · [Training](../benchmarks/latent_train.py) · [Planning and video](../benchmarks/latent_main.py) · [Executable contract](../checks/latent_contract.py). The earlier physical models below are comparison instruments. They supply no retinal features, state targets or weights to this model.

**What can a root see?** Divide a resized 96 by 96 RGB image into 144 disjoint 8 by 8 patches. A single learned affine map sends each raw patch to a key and a value of width 32. With fixed two-dimensional Fourier basis \(p_j\),
\[
 (k_j,v_j)=E_\theta(o_j)+(\tfrac14 p_j,p_j),\quad
 \pi_{kj}=\mathrm{softmax}_j\langle q_k,k_j^\perp\rangle,\qquad
 r_k=\tanh\sum_j\pi_{kj}v_j .
\]
The sole persistent query parameter belongs to the action root. Remove the direction of its measured key from every key, and use a soft energy-weighted average of the residual as the next draft query. Repeat only inside a declared scratch budget. A query can combine several parts by attention. Its identity need not coincide with an object.

**What crosses time?** Each row has 32 components, independent of the batch size and image resolution. A sigmoid gate compares the old row and new reading. The first measurement uses the reading directly. The single-frame trial resets that filter at each replan. A bus-only proposal reads the root and the mean of the other optical rows through a shared nonlinear map. Its write fraction is conditioned on old and new contents. A learned small write fraction is a hypothesis about its useful lifetime. A prescription to hold one known bit is absent.

Only row zero receives \(u_i=\mathbf1_{i=0}M_\theta(a_{t:t+4})\). With a single set of functions across both datasets,
\[
 m_j=S_\theta(s_j,u_j),\quad w_{ij}=\mathbf1_{i\ne j}\,\sigma(g_\theta(s_i,s_j,m_j)),\quad
 h_i=\frac{\sum_j w_{ij}m_j}{\max(1,\sum_j w_{ij})},\qquad
 s_i^+=Q\big(s_i+\alpha_i L_\theta(s_i,u_i,h_i)\big).
\]
Each message uses old states. A remote change takes another physical block to propagate to the next recipient. The law uses six residual blocks of width 768 in the shared interaction computation. They carry no persistent image grid. The observer quantizes bounded values to 255 signed levels at deployment. Training adds uniform quantization noise followed by clipping and differentiates both measurements. Decoded values are calculated in floating point.

**What prevents the trivial answer from winning?** A copy already predicts a constant representation perfectly. Charge for error relative to that reference. For an array X with n rows use the finite-resolution surrogate
\[
 R_\eta(X)=\tfrac12\log_2\det\!\left(I+\frac{X^\top X}{n\eta^2}\right),\quad
 B_{\rm dyn}=R_\eta(z'-z)-R_\eta(z'-\hat z').
\]
Here z and z' are independent reads of two images through the same weights. The predictor gets only the earlier observations and commanded actions. The 5-step response term pools all measured rows during fitting. An inverse kernel \(P_\theta\) also reduces the code for the actual command word from independent optical endpoints. In standardized command units its contribution is \(R_\eta(U)-R_\eta(U-P_\theta(z,z'))\). Train the inverse for five steps and for the full plan when a 25-step demonstration is available. The same kernel supplies a candidate action mean at deployment. No success, reward or collision label enters the loss.

A constant deterministic sensor has \(B_{\rm dyn}\le0\), with equality at a perfect copy. This removes its positive prediction credit. A constant can still be stationary. The log volume is a second-moment surrogate for coding under finite precision. It is neither exact mutual information nor a general noncollapse theorem. The inverse term can exploit an expert's predictable behavior. Evaluate the effect of exchanging commands and check actual simulator decisions independently.

**What earns a row?** Score alternatives on exactly the same independently encoded future root target and use a common variance floor. On calibration blocks, discount the signed Gaussian residual savings and subtract a 4-bit nonempty edit code, 256 bits per added row, and a maintenance charge of 0.15 per discounted visit per row. When replacing rows charge a further 256 bits per discarded row under the declared local overwrite convention. Reuse the best executable recipe at each reset starting from one root. A recipe indexes the number of sequential residual reads and whether the internal proposal is present. There are up to four additional reads in all, no bank of four learned slot identities. The continuous evaluator keeps a ring of up to 32 observations and scores the three subsequent block responses retrospectively. Its re-evaluation after the action does not improve the initial decision. The ring, calibration, temporary computations and parameter storage still have real costs. The current accounting covers graph edits rather than physical reversibility.

### When can prediction pay without learning the command?

For a demonstration the current image can reveal what command the demonstrator will choose. A chronological endpoint decoder can then win even if its action input is disconnected. The first fit did exhibit substantial prediction skill with little sensitivity to replacing the command.

At a fixed measured prefix issue the two opposite commands \(a^\pm\) in independent continuations. The measurement of each resulting endpoint comes from the same retinal function and has no command input. Write \(m=(z^++z^-)/2\) and \(d=(z^+-z^-)/2\). In each coordinate, any common prediction b obeys
\[
 \tfrac12[(b-z^+)^2+(b-z^-)^2]=(b-m)^2+d^2 .
\]
With \(p\) the mean square of d and \(e\) the mean squared prediction error across both branches, the causal response score is
\[
 B_{\pm}=\frac1{2D}\sum_{i=1}^D\log_2\frac{\eta^2+p_i}{\eta^2+e_i}.
\]
Thus an action-blind predictor earns at most zero. This certificate holds even when the encoder moves during training if paired endpoints use the same measured inputs for the comparison. Compute evaluation scores with deterministic quantization. A model can earn positive credit by encoding only the easiest action consequence. It can miss rotation, contact, autonomous sources or the particular information needed for the next decision. Use actual success as the deciding measure.

The second training schedule uses this score on randomly assigned operating pairs, an inverse prediction of the command, and one ordinary recorded update per four updates. It switches both the data design and the residual code. A change cannot be ascribed to the formula alone. The [sampler](../benchmarks/latent_pairs.py) checks pixel identity up to the branch, and emits only images and control words. No privileged pose, object identifier or physical role enters training.

### Why test both a single image and a stream?

For two equally likely histories with the same current frame and opposite unique safe commands, any current-frame policy succeeds on exactly half the pair in expectation. If both commands are safe, this restriction vanishes. History and a delayed decision therefore have a precise task value even if an unconstrained network could represent the same rule. In PushT we also run the learned proposal and a zero-mean search at equal reduced budget, and retain the full-budget score as the primary comparison.

A [private preparation](PROBE.md#which-missing-bit-must-cross-the-decision-boundary) now tests that argument on a single changing trajectory. In the [exact frame-return experiment](../results/pb_gcfa/online/RETURN_BIT.md) a motor bit matched the visual bit. Check which information the root already carries before allocating a new register.

The root can [generate such a trial](PROBE.md#can-the-port-generate-its-own-preparation) from unsigned changes under a local response hypothesis. Before storing a distinction between two transferred programs, check whether [their preferred continuations diverge while both are still affordable](PROBE.md#when-should-a-target-buy-a-clock-test). The [clock comparison](../results/pb_gcfa/online/WORDS.md#pay-for-the-same-test-and-ignore-it) gives the measured cost of asking.

**Transfer on a continuing path.** Read a [distinguishing bit during a required action](PROBE.md#a-question-inside-a-preparation) if the reply arrives in time. Use the inherited answer on a new key, test any correction at the actual port, and charge only confirmed exceptions to local storage. Keep the inherited program available on a miss. A [branch can outperform an extra bit of precision](PROBE.md#why-an-extra-precision-bit-and-an-extra-branch-bit-differ), but it needs its own verification. The [paid comparison](../results/pb_gcfa/online/CARRY.md#transfer-cost) covers two possible keys and explicitly announced encounters. Extending the rule to latent visual streams requires learning the keys and recognizing when to reopen the test.

**When the switch is hidden.** A [signed failure](PROBE.md#one-request-gives-a-signed-constraint) can constrain a correction at the root. Retain the observations giving its tightest lower and upper requirements. If they conflict, test a sensory split separating those two receipts. The [bound](PROBE.md#when-two-receipts-force-a-split) counts the price of every split, restart and uninformative response. On the [binary service](../results/pb_gcfa/online/IMPLICIT.md) this learned a useful partition. The request clock and family of permissible preparations remain supplied. The same decision procedure has yet to be established for an unrestricted latent coupling kernel.

## Earlier physical reference models

The single root is a constraint on the observer. Independent physical causes can coexist. Require one initial resident \(V_0=\{v_0\}\), one command owner \(U^{self}\to v_0\), and a common endpoint for every admission decision. A rooted tree of admissions can support a cyclic physical network. Orient each ownership link from a child toward its sponsor. An arrow of physical influence may point either way.

A resident j may propose a draft C at the first surprise it sees. A permanent edit must improve the description of the root's action consequences after the other explanatory paths have been accounted for. Write \(Y^0\) for a fixed measurement of those consequences. For prescribed controls a over a horizon H, compare
\[
 V_0(C\mid S,a)=
 \log_2\frac{q_{S+C}(Y^0_{1:H}\mid a)}{q_S(Y^0_{1:H}\mid a)}
 -\Delta c .
\]
A better prediction of an unrelated local trace earns no credit here. The identity of the sensor word is fixed before comparing models. A kinematic actuator's effect on a visible surface is part of the outward response. In a collision test the measured displacement of the actuator itself is the inward response. This definition specifies an interface. Proving that an observationally predictive channel actually transmits an intervention requires independent evidence.

| Measured component | [PushT](../benchmarks/pusht_main.py) | [Incoming motion](../benchmarks/incoming.py) |
|---|---|---|
| Exposure | One current and one goal image. Fixed camera. | Three frames through the decision, then a 15-step physical continuation. Fixed camera. |
| Working row | Seven floats for center, unit orientation, velocity and angular velocity. The actuator also retains the previous two-component command inside a rollout. | Two coordinates and two velocity components per active row. |
| Sensor | [Color and moments](../model/flow_camera.py) calibrated on training RGB. The strongest stable harmonic supplies orientation relative to the first. | Color peaks, optical centers and an estimated visual length and actuation scale from calibration. |
| Birth | Start from one motor-bound root, replay calibration on visible channels, propose by recoil and local driven change. Keep channels paying for a linear command-conditioned prediction of their motion against persistence. | Empty drafts at reset. Keep up to four temporary tracks after checking three-frame continuity. A common kernel rolls them out. Replay actual motion from a ring of at most 32 snapshots. |
| Shared law | [CoupledField](../model/rooted_push.py) uses 8,451,102 field parameters plus two persistence parameters. A three-coefficient fit drives the root. | [SharedFlowKernel](../model/growing_flow_world_model.py) in exchange mode uses 2,642 fitted parameters. Its motion and timing map acts on every ordered pair. |
| Audit | A discounted empirical approximation from a fixed calibration block. It compares a local footprint with a static prediction and does not condition on every competing proxy. | [Delayed admission](../model/rooted_memory.py) prices the common root word, requires a temporally connected path and vetoes edges without a positive discounted conditional return. |
| Control | Predict five blocks of five steps. Minimize discrepancy in sine and cosine features of the measured visual state. Reinitialize velocities from zero at each plan. | Predict the deviation of the commanded body from free motion for each available impulse. Select before any collision. |

**Where the width is.** In PushT the root never reads a 1024-component recurrent vector. The 1024-wide layers are temporary hidden activations. The field uses a linear input map, four two-linear residual blocks with LayerNorm and SiLU, and a normalized output map. The count covers the fitted dynamics. Optical calibration, motor coefficients, the shared vocabulary, fixed readheads, constructor defaults and unused gene fields are separate. The default convolutional retina and random gene vectors have no predictive role here. Seven floats occupy 28 bytes in fp32. This excludes metadata, communication, the planner, scratch and network weights. Tensor storage is not a measurement of information erased.

For a five-step block let \(d^0_{i,l}\) denote free displacement, including commanded motion only for row zero. Non-root velocity and spin decay by learned factors. Recipient i reads every other row j in its current frame \(Q_i\), at scale \(b_i\).
\[
 r_{ij}=Q_i^\top(x_j-x_i)/b_i,\quad
 v_{ij,l}=Q_i^\top(d^0_{j,l}-d^0_{i,l})/b_i,\quad
 m_{ij}=\exp\!\left(-\tfrac14\min_{k=1}^5\|r_{ij}+\sum_{l=1}^k v_{ij,l}\|^2\right)
 F_\theta(r_{ij},v_{ij,1:5})\,\mathrm{vec}(v_{ij,1:5}).
\]
The matrix has three rows and ten columns. Sum the messages, map the first two entries back to image displacement and use the third as a turn. Zero relative drive gives zero interaction. Messages are evaluated on the same incoming state. This is dense pair computation. PushT has one retained recipient in the observed runs. It cannot validate peer-to-peer exchange. Its kinematic command boundary has no recoil. The separate incoming test uses the [two-moment exchange law](EXCHANGE.md) and measures that reverse direction.

**A complex body.** Treat the actuator as one logical port carrying a tuple of commands. A proposed internal split distributes delayed subcommands to narrow rows. Let \(J\) index the subset updated on an event, \(c_i\) the measured cost per local update under a common accounting convention, \(c_b\) the cost of an optimized broad state, \(c_r\) the routing cost and \(c_s(J)\) the cost of synchronization. A necessary improvement for a cost-only split at equal prediction fidelity is
\[
 \sum_i\Pr(i\in J)c_i+\mathbb E[c_s(J)]+c_r<c_b .
\]
This follows by linearity of expectation and remains valid when limb activity is correlated. Include the edit price over the expected reuse interval. A broad tensor with masked writes can tie the split. Axiom III does not force body parts to appear. The actual system has no learned body tree, autonomous long-lived latch or macro-action. Neither implementation learns the optical front end end to end.

## When may a new source act?

**Continuous-observation design.** The command has one owner. Any resident can request an edit. The existing [exchange data](../results/agency/AGENCY.md) support receiving a message from a moving peer. They do not show how to discover an unseen source in time. The following separates three times that can be far apart.

1. **Observe.** A motion trace can enter scratch before a prediction fails. Subtract common camera motion when present. Use temporal predictability beyond that common motion to propose tracks. A static image can have high temporal mutual information. A track is allocated on arrival, expires without evidence and counts against a capacity limit. A bound of four simultaneous drafts allocates zero resident genes at reset. A learned shared transition can forecast an approach if the observations and training support it. A single appearance generally does not specify incoming velocity.
2. **Act.** At time \(t\) compare two forecasts on the *same* future sensor responses under each feasible command sequence, with and without a draft. An inexpensive warning is \(\max_{a,h\le H}\mathcal D_\eta(\widehat P^+_{t,h,a}\Vert\widehat P^-_{t,h,a})\). This divergence can prioritize a draft. It need not change which action is best. Let \(L^+_t(a)\) be the task discrepancy under the augmented prediction and \(a^-_t\) the command chosen under the incumbent. The predicted loss of ignoring the draft is \(L^+_t(a^-_t)-\min_a L^+_t(a)\). It vanishes exactly when the old choice is also optimal under the augmented prediction. Neither number measures the realized saving. In particular an avoided collision supplies no label for the unchosen path.
3. **Retain.** Replay the last \(N\) observations and issued commands to propose explanations of a residual on any resident. Reconstruct each prediction using only its prefix. Freeze the edit and test on a fresh block or pay for adaptive selection. Compare the same joint sensor code on both sides. For innovations \(Y_k\) on a common intervened trajectory, conditional predictions \(q^\pm_k\) based on their available histories, and incremental charges \(\Delta c\), the edit advantage is
\[
 V(C)=\sum_k \log_2\frac{q^+_k(Y_k)}{q^-_k(Y_k)}-\Delta c .
\]
Include edit, scratch transcript and erasure charges under [axiom III](../../Meta/META_THEORY.md#21-three-axioms). Use one joint code or its chain factorization. Overlapping windows and repeated reports of one collision cannot each earn its full surprise. A draft cannot make itself profitable by adding its own reconstruction as a new target. A forecast of the common sensor word may include the effect of a push even if the actuator never recoils.

**Why the horizon matters.** For a common fixed intervention, old evidence \(B\), candidate record \(C\) and measured future \(Y_{1:H}\), the ideal gain is
\[
 G_H=I(C;Y_{1:H}\mid B)=
 \sum_{h=1}^H I(C;Y_h\mid B,Y_{<h}).
\]
Until an intervening carrier becomes visible, every term can be zero. If the first receiver reveals the entire relevant bit at tick five, the eventual root reaction may add zero new bits at tick twenty. A local proposal at the receiver can then come fifteen ticks earlier. The external proposal still needs evidence at the root before admission. Local observation does not create a second earning of that bit. A fixed list of future outputs is essential. Future actions chosen in response to observations can reveal the candidate and cannot silently be treated as randomized probes.

**A finite cut can only lose evidence.** Let \(E\) be a remote event and \(B\) all retained evidence except a summary \(M=f(E,B)\). Under the same experiment,
\[
 I(E;Y\mid B)=I(M;Y\mid B)+I(E;Y\mid B,M),\qquad I(M;Y\mid B)\le H(M\mid B)\le b
\]
for a \(b\)-bit record including timing and identity. A single retained bit suffices if it is the entire delayed trigger and its identity and time are already known. With two equally likely, otherwise identical histories requiring opposite actions, any controller with indistinguishable memories errs at least half the time. A short raw ring can therefore coexist with a sparse long record. Rarity alone gives no relevance guarantee. A familiar cue may be decisive and a rare flash may be irrelevant. A slow internal flow can replace a raw record only if its update preserves the required distinctions at the available cost.

**Boundary.** Independent noise can produce a spurious finite-sample gain. A perfectly co-moving reflection can also be predictive. Temporal continuity, a positive warning or a profitable code alone cannot establish physical causality. Failure to detect a chain within the finite horizon does not establish independence.

## Which part of the model should change first?

The [response study](RESPONSE.md) separates three questions about a proposed flow.

1. **Memory.** Compare prediction of fixed boundary measurements with and without the cue, on the same histories. A gain which is common to all actions can still pay for storage if it helps later predictions. Keep the gain signed. Never identify a causal entity by a profitable proxy alone.
2. **Coupling.** Compare the *change* in those conditional predictions across interventions, including complete delayed continuations. A message may save prediction loss without changing any available choice. Treat uncertain distinctions as an unresolved conditional distribution, keeping the competing laws when a single mean would hide them.
3. **Decision.** Require a specified, observable question about future reactions. Rank only on evidence that reaches that question. The [directed bound](INTERVENTION.md) constrains the substitution error for the measured menu. The [reference test](../results/response/RESPONSE.md) shows why scoring terminal similarity cannot identify every task.

**Implementation boundary.** The current shared kernel routes a root impulse to a peer and then to another peer inside one call. Count these as separate internal substeps or queue the messages before claiming a physical delay per edge. Its default internal initial pace is selected by query composition. An observed slow variable would instead require comparing different update intervals at matched continuation error and charging their computation. The S9 contact field uses its own dynamics after optical discovery. Its capacity test changes that field alone. No inference about the scaling of the shared kernel follows.

**A new test of that boundary.** The [exchange operator](EXCHANGE.md) receives peer motion from the previous tick. It predicts a velocity transfer and its effective time. The command still enters only at the root. Any peer can initiate a physical consequence. In the [factorial test](AGENCY.md), the outside approach is relevant even when independently randomized from the command. A predictive cue can be useful for its own sake, for disambiguating the actuator, or for both. The default law remains the original one for the existing tests.

A probe varies one available input of the coupled transition. Its measured effect can depend on another process or disappear when the observer forgets a cue. [Two directions in time](PROBE.md) distinguish an observation useful for reading the previous command from one that preserves a future action. [Finite memory](LATE_QUERY.md) tests whether one sequence of nested refinements suffices. [Video scale design](../EXPERIMENT_DESIGN.md) proposes an intervention contrast for generating new flow candidates.

## Evidence that changes the design

* [S3](../results/evidence/sccf_s3_seam_fixes.json) measured box purity 0.370 and box-to-TV response ratio 1.68. Global whitening penalizes useful covariance. This motivates the single-root hypothesis, without ruling out every fixed-slot architecture.
* [S4](../results/evidence/gfwm_s4_mitosis_results.json) recovered a physical chain and reduced latch and XOR errors by factors of 22.39 and 19.47. Its experiment supplied a special product trace. Test generic second moments and held-out conditional gain.
* [S5](../results/evidence/gfwm_s5_capabilities.json) reached 100% on a geometric detour using known coordinates. Its causal rank alarm reached 0.986 AUROC. Its gated fovea scored 0.753 against 0.759 open-loop. Verify visual planning before attributing a gain to geometry.
* [S7](../results/evidence/gfwm_s7_egocentric_results.json) attained 0.972 off-screen $R^2$ starting from noisy true relative positions. The room solver read visible relative coordinates and class IDs. Its flat arm sampled random buttons. Reuse the perspective camera and inverse transport with measured inputs and run actual CEM.
* [S8](../results/evidence/gfwm_s8_empowerment_results.json) measured rank 1.09 under feature suppression and 2.29 under external lockout. Its 24-way valve also changed the predictor geometry. Separate masking from feature suppression. Keep the same predictor under annealing. The [8B timing audit](PROBE.md#what-the-s8-lease-actually-constrained) distinguishes zero nominal gain from physical loss of the action channel.

## Sequence and tests

1. S10. Test whether retained co-activation improves the prediction of a visually unchanged surface's motor reaction. Under a Gaussian pilot $Y=gX+\epsilon$, $X\sim N(0,I_2)$, $\epsilon\sim N(0,I_2/3)$, the S8 channel gives $I=\log_2(1+3g^2)$. Sum the conditional capacities actually encountered and measure realized information density separately. A perpetual lease removes the benefit of renewal. Test this prediction without a bonus for completion.
2. S9. Test the conditional deletion score above, then the free-space residual $\Delta x-fu\widehat{Z^{-1}}$, then whether multiple image anchors extend useful open-loop prediction under torque. Compare matched search against dense and fixed memory. Reject parity if successes or budgets do not support it.
3. S11. Test whether the first residual identifies transferable response. For $v'=(1-\mu)v-kx+bu$ the first hit from rest observes only $b$. One secant fixes just the excited direction. Count failures to recover the graph and test the fivefold target with censoring visible.

The seed unit is one independent training and test run, using 42, 43 and 44 and population standard deviations as in S7 and S8. Keep old scripts, logs and oracle-only diagnostic work outside this suite. No cloud resources are needed for the local tests. Codex assisted with derivation, implementation and checks.
