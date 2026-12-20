# Growing the accessible world from coarse to fine

**Direction of development.** Let \(W_\ast\) denote the physical stream with its underlying source of responses. At resolution \(k\) a causal interface releases a history \(H_k\) and admits certain command words on the one physical root. The root first interacts with \(W^{(0)}\), then \(W^{(1)}\), and eventually finer interfaces. These are executable ways of interacting with the same source. A coarse world can also be a separate simulator, but then its agreement requires evidence. The maps going back toward a coarser view are consistency checks. A hierarchy of world interfaces and a hierarchy of internal self memories are different objects.

Assume the next view reveals a detail \(D\), with \(H_{k+1}=(H_k,D)\) up to recoding. Every old action \(a\) has a feasible implementation at the finer interface with the same elapsed time and budget. An old policy can ignore the new detail. Old outcomes \(B\) are measured at the same physical port and resolution in both experiments. Require the old joint transcript law under each tested old policy to be recovered after hiding the detail. This implies equality of every bounded old task score for that lifted policy. Under total variation discrepancy at most \(\epsilon\) the gap on a score in \([0,1]\) is at most \(\epsilon\). The best fine policy is at least as good as the lifted old policy when the lift is affordable. Learning or attention overhead can invalidate that assumption.

## Preserve the average, permit conditional discoveries

At one old history \(h\), use an old command independent of the extra detail given \(h\). Let \(p_d\) be the law of its protected response given that detail, \(\bar p=\sum_d p(d|h)p_d\), and \(Q\) the old forecast. Then
\[
 \sum_d p(d|h)D_{\rm KL,2}(p_d\Vert Q)
 =\underbrace{I(D;B\mid h,\mathrm{do}(a))}_{\text{resolved uncertainty}}
 +\underbrace{D_{\rm KL,2}(\bar p\Vert Q)}_{\text{old forecast discrepancy}} .
\]
Insert \(\bar p\) in the likelihood ratio. Under exact consistency \(Q=\bar p\) the second term vanishes. The first can still be large. Insisting that every fine conditional be within \(\epsilon\) bits of the old response also caps the new information at \(\epsilon\) bits. A split can preserve old behavior while exposing a distinction that makes new behavior possible. For a fair hidden bit \(D\) and response \(B=a\oplus D\), hiding the bit recovers the same fair response under either old action. Revealing it releases one bit and allows the request \(B=1\) to be served exactly by \(a=1\oplus D\). This is an algebraic illustration, not a new experiment.

**Learning the intermediate interfaces.** Propose one causal refinement on a limited part of the port, such as an additional spatial bit, a shorter sampling interval or an extra executable command. Keep the old interface available. On later trials estimate the change in old behavior under its lifted policy separately from what the new policy can do with the detail. Measure the additional sensing, update and storage costs. A detail may improve prediction without changing a decision. New actions or new questions require separate tests because the old experiment has no corresponding answer. A more general protocol can have branches instead of one fixed ordering of resolution. Include a joint proposal when two details have no value individually.

No finite record guarantees convergence to the external implementation. Convergence of the optimal forecasts for a fixed finite answer follows in mean square under a common probability law on nested observations, with limiting forecast conditional on the information they jointly generate. Indeed successive conditional expectations are orthogonal projections onto nested subspaces. Their squared increments telescope and their norms are bounded, giving a Cauchy sequence whose limit is the projection onto the closed union. This claim concerns a fixed old intervention and a common sampling law. It does not imply convergence of learned networks or of policies changing the sampled distribution.

## The reverse direction as a check

[Chart changes](REDUCTION_TRACES.md) preserve every address if one keeps the translators. A true reduction in resolution uses a many-to-one map \(X\mapsto Z=q(X)\). The subject must be able to execute a cheaper model from the reduced record. An exploratory proposal below separates the questions that select a merge from the state needed to update the result. It does not claim that the previous chart experiments learned this hierarchy.

## Keep the question fixed

I supplies a physical port. Specify a common experiment menu \(C\), its start distribution, an elapsed horizon and the answer alphabet \(B\) in advance. A question may ask for the subject's command under a fixed goal, or for a protected response following an executable intervention. A selector in \(C\) can distinguish these two kinds of trials. They use different data. A deterministic policy never acting on one branch supplies no evidence about that branch. A coarse observation must not get to redefine success by deleting the part that was hard to predict.

II permits a many-to-one working record if the other distinctions have somewhere to go. If returning to a finer view is required, keep a residual, pay for rereading, or declare that direction unavailable. III compares the cost of the code, state, update and any such recovery. Give the coarser candidate a strict resource advantage or a target budget. Pure behavior matching alone favors the identity.

For a fixed sampling law write \(p_x(b|c)=\Pr(B=b|X=x,C=c)\). Suppose the coarse candidate may use any normalized answer code. Then
\[
 \inf_{Q}\mathbb E D_{\rm KL,2}(p_X(\cdot|C)\Vert Q(\cdot|Z,C))
 =I(B;X\mid Z,C).
\]
Insert the conditional law given \(Z,C\) into the log ratio. The remainder is the nonnegative expected KL to \(Q\) with equality at the conditional mixture. A restricted model has additional fitting and capacity error. This is an average excess log length in bits, not a metric or a worst-case promise.

**One edit.** If just two records \(u,v\) merge and the question is fixed, let their original masses be \(w_u,w_v\). The incremental cost is
\[
 \Delta=(w_u+w_v)\,{\rm JS}_{w_u/(w_u+w_v)}(p_u,p_v).
\]
The weighted Jensen–Shannon divergence is the weighted mean KL to the mixture. All other terms vanish. This identifies an implementable proposal principle. Search local edits with a declared saving, prefer small measured damage, and verify the cheaper executable successor on later port responses.

## A degeneracy of one-step state prediction

Consider the measured class with \(N=23^2\) uniform starting sites. For each fixed movement \(T\), every cycle has length 23. Merge any two different sites into one, leaving all others separate. Then \(q(Tu)\ne q(Tv)\). Otherwise the permutation would map the pair onto itself, giving a fixed point or two-cycle. With the new next-address label as the only answer, every pair therefore costs exactly \(2/N\) bits of conditional entropy. The optimal top-one error is \(1/N\). Geometric neighbors and distant sites tie. The worst conditional error within that cell is at least one half. This is a consequence of the cycle assumption, independent of the fitted chart scores.

A fixed binary decision can separate these same proposals. At equal masses, two sites requiring the same unique action cost zero decision bits to merge. Sites requiring opposite actions cost \(2/N\) bits. If several actions have equivalent consequences, compare attainable outcomes instead of forcing an arbitrary tie break. For finite actions and a declared terminal success probability \(V(x,a)\) under a common continuation, the exact average first-decision loss is
\[
 \mathbb E[\max_a V(X,a)]-\mathbb E[\max_a\mathbb E(V(X,a)\mid Z)].
\]
It vanishes precisely when almost every merged cell has a common maximizing action among its positive-mass members. The difference follows from choosing once before or after losing the distinction. No scalar reward network is required. Estimation still needs executable comparisons or a justified model.

## A chain of small edits

For \(Z_0=X,\ Z_{i+1}=q_i(Z_i)\) with deterministic coarsening and the same external \(B,C\) on a common distribution,
\[
 \boxed{\sum_{i=0}^{m-1} I(B;Z_i\mid Z_{i+1},C)
       =I(B;X\mid Z_m,C).}
\]
Subtract consecutive conditional entropies to telescope. For the same final partition, reordering legal edits can lower the largest individual loss but cannot reduce this total. Different terminal partitions and different question menus can lead to different useful paths. A route can retain an extra bit on a boundary and merge aggressively elsewhere. The cost of the routing decision counts. Matching two paths against one another cannot rule out a shared error.

The identity concerns an optimal readout. For an executable world, separately require the coarser update on \(q_i(X_t)\) to agree with reducing the finer successor under the same intervention, and check repeated action consequences after the fine record is removed. See [the update obligation](../../Meta/FINDINGS.md#can-a-shorter-theory-succeed-where-its-intermediate-model-fails) and [the common-port error bound](../../Meta/FINDINGS.md#how-much-can-a-shortcut-amplify-an-adjacent-error). Changing the answer, the start distribution or the policy between comparisons breaks the simple telescope. Preserve rare critical questions separately if a small mean is insufficient.

## Transfer growth across several acting parts

**Question.** What has to cross a boundary when two local controllers acquire a more detailed world? Start with the old policy and its protected response. Preserve its implementation. Let each part use new evidence locally. An extra message earns a role only where the receiving part needs to choose among different continuations. A new operator, a different route to an existing one and a wider message are separate edits.

### One subject at a declared boundary

The [three commitments](../../Meta/META_THEORY.md#21-three-axioms) do not identify an absolute number of subjects.

1. **I, ownership.** Fix a joint external command port, legal joint commands, reply interface and clock. An assembly can own several wires. Each wire has one writer or a specified arbitration law. A neighbor's independent action cannot be reclassified as a self intervention by concatenating two logs.
2. **II, boundary.** If the local reversible updates, internal links, masks, queues, clock and arbitration workspace are enclosed, their composition is a single reversible update on the composite state. Include every external side channel at the cut and check the common clean-return horizon. This proves a change of description. It grants no instantaneous access to a private record. A projection that forgets internal state still needs the reversible implementation underneath.
3. **III, execution.** For a common service, require a feasible local protocol with all messages delivered by their deadlines. Count the memory of the parts, routing tables, transmissions, queue widths, scratch and cleanup. Each delayed edge of width w and delay d needs dw bits in the literal queue implementation. A newly observed private bit cannot affect another node in the same tick.

To say that the assembly behaves like a specified single agent, fix a class of adaptive callers, an observation rule and a horizon H. Compare the public transcript distributions under each caller. For a frozen implementation use
\[
 \epsilon_{\rm ext}=\sup_{\rho}
 \operatorname{TV}\big(P^{\rho}_{\rm assembly}(T_{1:H}),P^\rho_{\rm reference}(T_{1:H})\big).
\]
Then every public score in [0,1] differs by at most this amount. Equality for all such scores gives equality of laws by using event indicators. Require an affordable successor after every supported prefix for continued use. Matching one task is weaker. A passive observer at this cut cannot count internal controllers from identical transcript laws. If the question is *indispensable cooperation*, additionally compare against local-only protocols with the same budgets and a centralized controller with the same information.

A local controller can maintain its own read, memory and intervention loop inside that assembly. A change to its internal message is a local intervention. The assembly's external action still enters through its single owned interface. A feed-forward expert by itself supplies no evidence of a local intervention loop. Grouping already developed actors at a new cut does not demonstrate birth from one empty graph. The condition \(K_0=1\) applies at the chosen birth boundary.

**Testable distinction.** A common public service is a hypothesis about the assembly. If local objectives conflict, someone must specify or learn how conflicts are resolved. Under a proposed boundary, vary the public request and inject a private disturbance at one component. Compare the intact protocol to a cut link and to a link restored with the proposed sufficient message at the same delay. Check whether another component compensates and the public response is recovered. This tests the necessity of that route relative to a service. It cannot establish consciousness or infer internal organization from public behavior alone.

### How much accuracy can an extra voice buy?

For prediction, [the existing information identity](../../Meta/META_THEORY.md#6-when-can-one-theory-serve-several-processes) prices new evidence and compression separately. Here take a fixed distribution of decision prefixes and two frozen executable procedures 0 and 1. Each may be a joint policy including local feedback and memory. Let \(d_i\in[0,1]\) be the shortfall of the same observable service under procedure i. Use the same deadline and continuation convention. For accuracy use a binary failure indicator. For the self-deviation audit use its bounded discrepancy. No learned reward head is assumed.

Let C be the evidence available to the selector before commitment. Define
\[
 \Delta(C)=\mathbb E[d_0-d_1\mid C],\qquad
 R(C)=\mathbb E\min_i\mathbb E[d_i\mid C].
\]
Relative to always running the incumbent, perfect selection saves \(\mathbb E[\Delta(C)_+]\). Relative to the **best fixed procedure** it saves exactly
\[
 \boxed{\min_i\mathbb E d_i-R(C)
 =\tfrac12\big(\mathbb E|\Delta(C)|-|\mathbb E\Delta(C)|\big).}
\]
Use \(\min(a,b)=(a+b-|a-b|)/2\) twice. The improvement is strict exactly when both signs occur with positive probability. An implemented selector loses \(\mathbb E[|\Delta(C)|\,{\bf1}\{\text{strictly inferior choice}\}]\) from this optimum. This is a comparison at a fixed cut. It does not assume that the two procedures visit identical later states.

If a local observer has additional evidence D, its potential contribution **after** selection on C is
\[
 R(C)-R(C,D)=\tfrac12\big(\mathbb E|\Delta(C,D)|-\mathbb E|\Delta(C)|\big).
\]
By conditional averaging the gain is zero precisely when there is a common optimal choice within almost every C cell, allowing ties. With a known comparison and both C and D available to the sender, one timely bit indicating the sign suffices for two procedures. A sender that lacks C may need to convey an entire conditional rule. Extra private evidence can improve a forecast while preserving all choices.

The [one-future experiment](FRONTIER.md#return-to-the-existing-one-future-rule) supplies a learning signal. Choose procedure I by a private independent fair coin after recording C. For the observed shortfall d,
\[
 \mathbb E[(1-2I)(2d-1)\mid C]=\Delta(C).
\]
Fit a proposed selector on earlier receipts and evaluate its actual decisions on disjoint later receipts. A selector that needs to run every expert to decide which one to invoke has already incurred their execution costs. Never infer a cheap selector from hindsight accuracy.

### Which rule has to cross the cut?

Condition on any preexisting common information. One part sees X, chooses a local action a and can send one of m indices to a second part that sees Y. The second part acts after the index can arrive. There is no free side channel through action timing or the world before that deadline. Assume finite menus and a common conditional success probability \(v(x,y,a,b)\) under the issued joint action. The law of X,Y is fixed before the decision. Assume all required tables and local updates fit for the following ideal comparison.

A downstream program g maps Y to b. Put
\[
 q_g(x)=\max_a\mathbb E[v(x,Y,a,g(Y))\mid X=x],\qquad
 V(\mathcal L)=\mathbb E_X\max_{g\in\mathcal L}q_g(X).
\]
Every deterministic protocol with m indices defines at most m such programs. Conversely the first part selects a maximizing index and its local action from X, while the second supplies the private argument Y. Independent or shared randomization independent of the state only averages deterministic protocols for this expectation. Thus \(V_m=\max_{|\mathcal L|\le m}V(\mathcal L)\). The gain from adding one reachable program is
\[
 \boxed{V(\mathcal L\cup\{g\})-V(\mathcal L)
 =\mathbb E_X[(q_g(X)-\max_{h\in\mathcal L}q_h(X))_+].}
\]
This ideal gain decreases as the library expands. If the protocol can only select one program, and every single addition to a nonempty library has zero gain, their union also has zero gain. This conclusion can fail when two programs exchange internal evidence, when the selector itself learns a new read, or when they jointly create a new action.

Let \(V_*=\mathbb E\max_{a,b}v(X,Y,a,b)\) be the pooled-information upper bound and \(S_g=\{x:q_g(x)=\mathbb E[\max_{a,b}v(x,Y,a,b)\mid x]\}\). Exact equality \(V_m=V_*\) requires and suffices that m sets \(S_g\) cover the supported X values. Indeed the gap at each x is nonnegative, so zero mean requires zero gap at every supported x. If no g covers a particular x, even a limitless forward channel cannot suffice. For instance, a must match a fresh fair bit Y independent of X and only the second part knows it. The missing link points the other way. A fully informed single controller capable of simulating the protocol can always match it. Any advantage over such a controller requires a resource restriction or a learning difference.

The prescription viewpoint is established in [decentralized control with common information](https://arxiv.org/abs/1209.1695). The executable comparison above specializes it to a one-way deadline. [Sparse mixture of experts](https://arxiv.org/abs/1701.06538) supplies a precedent for selecting a small active set. The present formula assumes one selected downstream rule, a private argument at execution and an explicit communication cost. It does not describe every mixture or establish novelty for routing.

### Exact extra bits for a transferred joint action

Consider a binary service. A public instruction T must be reproduced in the next environmental reply
\[
 R=a\oplus b\oplus F(x,y).
\]
X and Y are private pre-action cues. Use full product support and a known deterministic table for this representation result. An implementation under I can keep the cues, XOR the expression into a clean response register and expose the result. For fixed commands this is a permutation. T is a request, not a label for the hidden law F. The actors can absorb T at the first actuator. The binary setup is a [classical one-way XOR game](https://arxiv.org/abs/1706.02653) with a port interpretation.

For fixed \(y_0\), define a row relative to its first value,
\[
 \sigma_F(x)=\big(F(x,y)\oplus F(x,y_0)\big)_{y\in\mathcal Y}.
\]
Assume both sides already know a transmitted index \(M_0(x)\) and the team keeps this old interface. The **additional fixed-width communication** needed for exact control is
\[
 \boxed{b_{\rm add}=\left\lceil\log_2
 \max_{m\ {\rm supported}}|\{\sigma_F(x):M_0(x)=m\}|\right\rceil.}
\]
Within an old message cell two x values sharing an extra index must face the same downstream rule. Their rows can differ only by a constant bit supplied by their respective local actions. This proves necessity. For sufficiency send the relative row index within the old cell, set \(a=T\oplus F(x,y_0)\), and let b read the indexed row at y. This extends the [separated reader calculation](../../Meta/FINDINGS.md#when-must-a-separated-flow-send-a-message) by allowing the sender to act. Zero additional bits means no new dependence across this cut. The local response programs themselves can still be costly.

If the old law was exactly implemented and \(F_{\rm new}=F_{\rm old}\oplus E\), then \(\sigma_{F_{\rm old}}\) is constant inside each old message cell. The count therefore depends only on \(\sigma_E\) in that cell. Equivalently, no extra transmission is necessary exactly when every supported rectangle within each such cell has
\[
 E(x,y)\oplus E(x',y)\oplus E(x,y')\oplus E(x',y')=0 .
\]
The four entries cancel for local corrections \(u(x)\oplus v_m(y)\). Conversely fixing one anchor in each cell constructs those corrections. This criterion permits large local changes. A very rare violation can demand an extra bit under exact service. Restricted support, deadlines, noisy laws and approximate service change the question.

For a **fixed** decoder g, the sender can absorb the more frequent polarity locally. Consequently the minimum expected failure with m messages and no old index is
\[
 D_m=\min_{g_1,\dots,g_m}\mathbb E_X\min_{j,\,s\in\{0,1\}}
       \Pr(F(X,Y)\ne s\oplus g_j(Y)\mid X).
\]
This distinguishes exact width from an average accuracy budget. With independent fair cues the successive release of private reads gives the following exact values. All rows use the same two actuator wires and permit each local part to ignore new evidence.

| Hidden disturbance | Neither cue | X alone | Both local, no message | One timely bit | Both pooled |
|---|---:|---:|---:|---:|---:|
| \(X\oplus Y\) | 1/2 | 1/2 | 1 | 1 | 1 |
| \(X\lor Y\) | 3/4 | 3/4 | 3/4 | 1 | 1 |

The first case allows perfect collective control even though neither private read helps alone. In the second case the two tables differ only at (1,1). Without communication the XOR of the four implemented entries is zero while the desired parity is one, so at least one entry fails. One failure is attainable. For arbitrary full-support masses the best local failure is the smallest of the four masses. Moving that mass to an arbitrarily small positive value leaves the exact one-bit requirement intact.

### A tree of local controllers

The last count extends to any finite number of parts under a specific actuator law. Fix an upward communication tree. Each vertex has a private finite input and writes one local action bit. Assume full joint support, fixed message slots, no other communication, enough time for a bottom-up pass, and a common final action deadline. The root receives T. The observable reply is
\[
 R=F(x_1,\ldots,x_n)\oplus\bigoplus_i a_i .
\]
The root of this **communication tree** can be any coordinator. The joint port of the whole assembly contains all n physical writers. The tree is a hypothesis about a feasible protocol. The world and the recurrent model may have loops.

For edge e with sending subtree S let s denote all its inputs and z the remaining inputs. Fix one global anchor assignment and use its restriction as \(z_0\). Put
\[
 \sigma_S(s)=\big(F(s,z)\oplus F(s,z_0)\big)_z,\qquad
 \boxed{b_e^*=\left\lceil\log_2|\operatorname{im}\sigma_S|\right\rceil.}
\]
These minimum widths are **simultaneously attainable** in the stated information model. This adapts the representative substitution argument for [zero-error computation on directed trees](https://www.itsoc.org/conferences/schools/past-schools/na-school-2009/poster-repository/kowshik-schoolofIT09.pdf) to distributed action. In ordinary collection the root must compute the entire answer. Here a subtree can implement the constant difference on its own wire.

**Lower bound.** Fix T. If two subtree inputs give the same message, the outside behaves identically at every common z. Their required replies can differ only by the XOR of the two local action parities. That difference is independent of z. Thus the message separates distinct relative rows. Extra private randomization cannot improve zero-error widths on a finite full-support problem.

**Construction.** Choose a representative for each relative row at each edge. A subtree sends its row index and absorbs the constant difference from its representative through its own action parity. At a leaf this follows from the definition. At a parent replace each child input by its received representative. The associated child corrections remain valid for every setting of the other inputs, so the replacements can be done in any order. Call the assembled subtree input u. The parent can compute its relative row from u and its own local tables. It passes that index up and writes \(F(u,z_0)\oplus F(\operatorname{rep}(u),z_0)\) locally. The XOR of all actions below and including the parent now corrects the original subtree to its representative. Finally the root writes T XOR the value of F on its assembled input. This proves simultaneous feasibility given enough local storage. Finding and storing the representatives, decoding, timing and reversible scratch are additional costs.

**Quadratic specialization.** For a Boolean law with only constant, unary and pair terms, split at e and write
\[
 F(s,z)=L(s)\oplus H(z)\oplus s^\top G_e z,\qquad
 \boxed{b_e^*=\operatorname{rank}_{\mathbb F_2}G_e.}
\]
Use the zero anchor. The only sender-dependent term of the relative row is the linear form with coefficient \(G_e^\top s\). Full support gives exactly \(2^{\operatorname{rank}G_e}\) such forms. Distinct cross terms can require just one transmitted bit when their effects are linearly dependent. Purely internal changes of L or H can be arbitrarily large and leave this cost unchanged.

There is a quantitative accuracy penalty as well. Under independent fair input bits, if the rank is r and only b bits can cross the cut,
\[
 \Pr(R=T)\le \tfrac12\left(1+\min\{1,2^{(b-r)/2}\}\right).
\]
Pool the parts on each side to upper-bound performance and fix all independent coins. Absorb L and H into the two output signs. The outside can use at most \(2^b\) sign functions \(g_j(z)\). The required forms \(\chi_k(z)=(-1)^{k^\top z}\), \(k=G_e^\top s\), are equiprobable and orthonormal under uniform z. An inside sign and index can achieve bias at most the mean over k of \(\max_j|\langle g_j,\chi_k\rangle|\). Its square is bounded by \(2^{-r}\sum_{j,k}\langle g_j,\chi_k\rangle^2\le 2^{b-r}\) by Cauchy–Schwarz and orthogonality. Bias is twice success minus one. The inequality need not be tight. Rare contexts can invalidate this uniform-input accuracy bound while preserving the exact-width result.

For \(F=x_1x_2\oplus x_3x_4\), the tree with edges \(1\to2,2\to4,3\to4\) needs widths \(1,0,1\). The tree \(1\to3,3\to4,2\to4\) needs \(1,2,1\). Both allow the same depth and four local controllers. Zero width means no message at that edge for this service. With a one-bit cap on each edge the first can be exact. The second has optimum **13/16** under fair inputs. Its middle cut has rank two, so the bound above gives fewer than 14 successes on the 16 equiprobable inputs of any deterministic program. The leaves send their bits to their parents. Node 3 sends whether \((x_1,x_3)\ne(0,0)\). At node 4 use zero correction for a zero message and \(x_2\lor x_4\) otherwise. This matches all four outside inputs for the zero row and three for each nonzero row. All other local actions can be zero. If the protocol permits reverse traffic or full pooling, the lower bound has different premises.

### Which earlier messages survive a move to a harder world?

A useful strengthening couples growth to a **late request**. Suppose the finer interface can still execute each earlier service. Pull the old Boolean laws back to a common private input alphabet. Assume the tree and timing stay fixed. The service index j becomes public to all parts *after* the upward messages and *before* the local actions. No hidden request bit is available to the senders. Count the public request and the registers holding local inputs until the deadline separately.

Each edge must now distinguish the tuple of relative rows \((\sigma_{S,j}(s))_{j\le k}\). A shared message implies a constant row difference for every later request. Conversely the same construction uses one representative of each tuple and computes its local correction for the announced j. Thus for quadratic laws on common binary inputs, define
\[
 D_{e,k}=\sum_{j=0}^{k}\operatorname{im}G_{e,j},\qquad D_{e,-1}=\{0\}.
\]
Here each image lies in the vector space of linear forms on the sending side. Equality of tuples means equality of all corresponding linear forms on s. Hence
\[
 \boxed{\begin{aligned}
 b^*_{e,\le k}&=\dim D_{e,k},\\
 \Delta b^*_{e,k}&=\operatorname{rank}G_{e,k}
       -\dim(\operatorname{im}G_{e,k}\cap D_{e,k-1}).
 \end{aligned}}
\]
A basis of the earlier space can be extended in place. Transmit the old evaluations first and append only new independent evaluations. The representative argument makes these labels computable bottom up, even when the sender sees only summaries from its children. This extension assumes a minimal earlier basis and the ability to update local decoding tables. It prices the extra *message width*. No assertion about the number of neural weights, discovery effort or total bit savings follows.

For one cut, let the sending side hold \(s_1,s_2\) and the other side hold z. Start with \(F_0=s_1 z\). Transfer to \(F_1=s_1 z\oplus s_1s_2\oplus z\). Each side absorbs its own new term and the old one-bit message still suffices. Add \(F_2=s_2 z\). All three services individually cost one bit. Serving the late choice requires widths \(1,1,2\) along the transfer path, since the last service asks for an independent direction. If the request is available before sending, the sender can use the same single wire for whichever bit is requested. A past task that is no longer required also changes the answer.

### What counts as transfer growth?

Keep a fixed external question with score in [0,1]. At refinement k let \(V_k\) be the deployed score, L the next-world score of the lifted old program, \(V_{\rm loc}\) the best affordable score using the old links with the new local reads and \(V_{\rm link}\) the best with the allowed additional links. Require nested executable classes including the lift. Let \(\eta=V_{\rm link}-V_{k+1}\) for the actual new implementation. Then
\[
 V_{k+1}-V_k=(L-V_k)
 +\underbrace{V_{\rm loc}-L}_{\text{local adaptation}}
 +\underbrace{V_{\rm link}-V_{\rm loc}}_{\text{extra coordination}}
 -\eta .
\]
If the old public transcript changes in total variation by at most \(\epsilon_k\), strict improvement follows when the two gains together exceed \(\epsilon_k+\eta\). Local adaptation includes refitting. Isolate new evidence by also allowing a refit with the old reads. For a chain with the same protected score the increments telescope. Scores on unrelated tasks cannot be added. The preceding exact-width example treats two different laws as separate cases. It does not assert that a change of the physical law preserves the old transcript.

Operationally keep the old program callable, test its lift, then compare local change, a delayed message and a new joint computation under matched budgets. At a common cut learn what changes a choice. At a transfer boundary check what must still work. Use the [III ledger](../../Meta/META_THEORY.md#21-three-axioms) on shared, later receipts after checking the behavioral constraints. Never add accuracy points directly to bit charges. A collection can improve with fixed parameter count, or pay more for a link than it earns. No axiom forces monotone growth or discovers the correct subject boundary without additional evidence.

**Concrete proposal for PB-GCFA.** Retain the original narrow motor root at birth. Propose a second local loop in scratch only when there is a distinct read, a permitted outgoing change and a later measured consequence. Compare the old program, a change confined to each part, a one-way selector, and an explicitly joint operation. Freeze their decision times and count what the selector actually reads. For deterministic experts \(e_i(C)\) with the same evidence, \(I(Y;e_1(C),\ldots,e_k(C)\mid C)=0\) on a fixed intervention distribution. An observed advantage can then come from the available computation or fit. Private measurements that reach the decision in time provide a separate possible gain. On a new interface keep the lifted policy as a baseline for both. The prior [three-byte correction](../results/instruction/REPORT.md) changes a shared coefficient function. It is evidence for neither a second actor nor an independently coordinated route.

**Finite checks.** Run `python -I -B checks/meta_kernel.py` from the JEPA directory. The [exact checks](../checks/meta_kernel.py) cover 625 routing cases, all 16 binary two-cue laws, the rank-two optimum with one, two and four downstream tables, both trees over all 64 four-input pair graphs, and 8,192 tree and ordered graph-pair cases with a late request. The checks compare direct table substitution with binary elimination. They assume known finite laws and give no neural performance estimate.
