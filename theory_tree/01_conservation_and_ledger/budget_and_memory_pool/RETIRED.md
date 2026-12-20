# What must survive when a comparator retires?

**Answer.** Keep enough state to bound the cumulative service of the old rule. Two explanations that keep giving the same receipts can disagree about that service. The largest sustainable disagreement prices the evidence missing from the port. The extra error of a small observer prices its memory. A switch between observers has a separate, computable cost.

The [earlier comparison](INTERVENTION.md#a-certificate-across-edits) runs a founding program in a randomized experiment and estimates conditional means on the starts reached. Here a different assumption permits a different guarantee. We protect every prefix of a **particular joint process** of receipts and reference scores, even after discarding the founding program. A [reader replay](../results/pb_gcfa/online/RETIREMENT.md) uses a simpler one-sided bound on exactly specified coupled requests.

## What has to be supplied

* **I, port.** A finite label $x$ includes the visible intervention, reply and any observed fee or switch. Fix a finite graph with initial states $I\subseteq Q$ and edges $p\xrightarrow{x,w}p'$. The hidden rational weight $w$ credits the old rule on the declared comparison. Every finite path prefix counts. A history can end now.
* **II, cut.** The observer reads $x$ and emits a rational increment using finite retained state. Its cumulative report $Y$ starts at zero. A write-only tally never feeds back into the observer. Charge compiled code, memory, output, scratch, disposal and any precision or clock needed by a decision maker. For bounded increments on a fixed grid a readable total through horizon $N$ needs $O(\log(N+1))$ bits. An unsupported receipt suspends the certificate.
* **III, comparison.** Fix a nonnegative visible price $c(x)$ in score units for acquisition or disruption. Set it to zero for pure estimation. No fee may also be deducted in the score. At every prefix of length $n$, with reference total $S$ and cumulative price $K=\sum c(x)$, require
\[
                 |S-Y|+K\le C+rn.                         \tag{1}
\]
Price is rational, $C,r\ge0$. No arbitrary conversion between bits and service is implied.

**Extra hypothesis.** A warranted graph covers the joint possibilities. This may follow from a verified coupling, an instrument or a finite physical contract. If the two policies change the physical path, include both histories and justify their coupling. An old next-action prediction on the new path cannot stand in for a different old trajectory. For necessity every path used by a witness must be possible. An outer approximation gives a sufficient guarantee and can overprice ambiguity. A graph fitted to a finite tape has no automatic coverage beyond it.

For example, suppose each forbidden response could be zero or one under exactly the same visible records. Without an extra relation both self-loops remain possible, giving $r\ge1/2$ at zero price. The graph makes this ignorance explicit. A bound in the infinite prefix model refers to a family of permissible horizons. A finite clean bath authorizes only its own horizon.

## Exact cost of indistinguishable histories

Pair states from $I^2$. Advance both on **the same label** and retain reachable pairs. Give a paired edge the weight
\[
                 a=w_1-w_2+2c(x).
\]
Let $\lambda$ be the largest reachable cycle mean (zero if acyclic). For a proposed $r$, define on pairs
\[
 D_r(p,q)=\sup_{\text{matched suffixes from }(p,q)}
                 \sum(a-2r),
\]
including the empty suffix. Start with an intact comparison.

**Theorem.** Even with the full visible history the smallest sustainable rate and the smallest intercept at each feasible rate are
\[
 \boxed{ r_*=\lambda/2,\qquad
 C_*(r)=\tfrac12\max_{p,q\in I}D_r(p,q),\quad r\ge r_* .}       \tag{2}
\]
For rational $r$ a single deterministic finite observer attains this intercept at every horizon in the sense of (1). It need not minimize the error separately on each individual word.

**Lower bound.** A common word admits one report. Two hidden totals force error at least half their difference. Their costs are equal. Repeating a reachable positive cycle of $a-2r$ defeats every finite intercept. Otherwise deleting cycles never decreases the excess, so a simple path suffices. Reversing the two paths accounts for either sign.

**Why finite state suffices.** A history far behind today's most demanding lower bound can only matter if it can recover that deficit on a future common word. The table $D=D_r$ bounds the recovery. Write $D_{\max}=\max D$. The following proof even allows a handover.

### The exact price of a handover

Several prefixes can now share one retained record. For a prefix $i$ reaching hidden state $p$, let $e_i$ be old score minus report and $b_i$ its remaining absolute error allowance. The prior certificate ensures $|e_i|\le b_i$. Store or precompute the extrema
\[
 L_p=\sup_{i\to p}(e_i-b_i),\qquad U_p=\inf_{i\to p}(e_i+b_i).
\]
Hence $L_p\le0\le U_p$. Compute the new paired graph from **all pairs in this record**, including prefixes the previous reader could distinguish. Require that allowed suffixes depend only on the carried hidden state. Include any surviving restrictions in that state. For finite rational extrema the least extra allowance, in addition to $rn$ for the next $n$ steps, is
\[
 \boxed{ C_{\rm join}=\tfrac12\left[\max_{p,q}
              (L_p-U_q+D_r(p,q))\right]_+. }                  \tag{3}
\]
A reachable positive cycle makes a finite handover impossible at this rate. Two histories with the same retained record must emit identical **future increments**, even when their old write-only totals differ. Intersecting their allowed intervals on each common suffix gives (3) as a lower bound. With $L=U=0$ it gives (2). With loose input bounds it gives a sufficient price. At a subsequent cut compute the extrema over the prefixes actually merged. A fresh empty account loses this protection.

For example, suppose the next indistinguishable increment is either zero or one and the two branches then coincide. With no slack their merger costs $1/2$. If only the high branch has $1/4$ of slack and the old errors are zero, it costs $3/8$. Issuing $3/8$ on that step attains it. Keeping the distinguishing bit can cost less. If the branches instead stay different forever at rate one, the merger forces $r\ge1/2$.

### Constructing the observer

Initialize $\ell_p=L_p-C_{\rm join}$. For each actual history ending at $q$, let $e$ be its current cumulative error and $b$ its current allowance including the new intercept, increments of $r$, and paid fees. Maintain
\[
 e-b\le\ell_q,\qquad \ell_p+D(p,q)\le e+b
 \quad\text{for all active }p .
\]
These hold initially by (3). On observing $x$ form
\[
 t_{p'}=\max_{p\xrightarrow{x,w}p'}
             (\ell_p+w+c(x)-r),\qquad
 y=\max_{p'}t_{p'},\qquad
 \ell'_{p'}=\max\{t_{p'}-y,-D_{\max}\}.                     \tag{4}
\]
Use only reachable predecessors. Emit $y$. For a real transition $q\xrightarrow{x,v}q'$ the new error is $e'=e+v-y$ and $b'=b+r-c(x)$. The first inequality follows from the real predecessor. The second before clipping follows from
\[
 D(p,q)\ge w-v+2c(x)-2r+D(p',q').
\]
At least one unclipped lower value is zero, hence $e'+b'\ge0$. Raising any lower value to $-D_{\max}$ preserves the second inequality. All lower values are nonpositive, hence $e'-b'\le0$ too. The same clipping is safe initially. This proves the bound for every prefix, including any chosen stopping time.

Only the lower values and their support survive. With common rational grid spacing $\eta$, there are at most $(2+D_{\max}/\eta)^{|Q|}$ states including absence per coordinate. This upper bound can be expensive. If the same observer persists over multiple updates already represented in the graph, the intercept is paid once. If an edit also changes the observer, apply (3) to its new cut. Switching semantics or silently deleting an admissible branch invalidates that operation.

## What one more state can buy

Fix the observer's update $\delta(m,x)$ and starting mode, allowing reports $h(m,x)$. Use the reachable product of the hidden graph and the update. Let $f_Z$ be the normalized counts of $(m,x)$ along cycle $Z$. The optimal sustainable rate with some finite intercept is
\[
 r_\delta=\min_h\max_{Z,\ s=\pm1}
      \{\bar c_Z+s(\bar w_Z-f_Z\cdot h)\}.                 \tag{5}
\]
Acyclic products have zero rate. Necessity follows by repetition. For sufficiency remove cycles separately for each signed excess and bound the finite remaining paths. At a fixed rate a pair of vertex potentials, one per sign, bounds all prefix excesses by the smallest admissible intercept via linear inequalities. For each sign require $V_s(p)\ge0$ and $V_s(p)\ge c+s(w-h)-r+V_s(q)$ on each product transition, minimizing the largest initial potential.

**Dual witness.** In (5) put nonnegative multipliers of total mass one on signed cycle inequalities. The coefficient of each free $h$ must vanish. Since frequencies on each cycle sum to one, the positive and negative sides each have mass one half. Normalizing each gives
\[
 r_\delta=\tfrac12\max_{\mu,\nu:\ E_\mu f=E_\nu f}
       \{E_\mu(\bar w+\bar c)+E_\nu(-\bar w+\bar c)\}.
\]
Finite linear programming duality gives equality. The two distributions are mixtures of reachable cycles. Equivalently use two unit edge circulations, since a nonnegative circulation decomposes by successively removing cycles. They need not share the same order of observations. This is the extra ambiguity introduced by the chosen memory.

For binary visible inputs score one whenever the bit changes, starting from a known bit. Full history gives $r_*=0$. A stateless observer sees the same frequencies in an alternating cycle as in an equal mixture of the two constant cycles. Their scores are one and zero. Reporting $1/2$ attains the forced rate $1/2$. One remembered bit suffices for exactness. Conversely, if the hidden increments are changes of a hidden binary potential starting at zero, uncertainty in the total is at most one forever. The intercept is $1/2$ when the two endpoints can already differ at step one. Summing the worst local ambiguity would charge half a point at every step.

## How to choose the next experiment

For a declared finite action interface and finite controller budget, take each legal deterministic strategy, compose it with the original graph and retain every allowed response, including refusal. Actions must depend only on what the controller knows. A separating action can itself disturb the hidden score. Encode that transition and its price. Compute (2) and (3) for each strategy, or (5) and its potential problem when the observer must also fit a smaller cap. Count the joint controller and observer state. Finite enumeration is exact for this class and can be prohibitively large.

* A high pair rate supplies two concrete explanations the present experiment cannot distinguish. Change the experiment only if the new graph improves the priced bound or the protected decision.
* A large gap $r_\delta-r_*$ warrants searching for a better retained distinction. Check another update of the same size first. Only a lower bound over **all** updates at that size establishes a need for more memory. A learned rule also owes its description and evidence costs.
* With a common score and no double charging, a current total $A$ exceeds the old one after acquisition costs if $A-Y>C+rn$. Failure to clear this sufficient threshold leaves the comparison open. Two-sided accuracy may cost more than the direct one-sided test used by the [reader experiment](../results/pb_gcfa/online/RETIREMENT.md).

For instance, after losing a persistent binary distinction earning either zero or one per step, suppose a legal probe reveals the distinction at a visible price $d$ and leaves the score dynamics intact. Never probing forces rate $1/2$. A first-step probe with one retained bit permits rate zero and intercept $d$. Over a fixed $N$-step comparison the cheaper worst-case price is $\min(d,N/2)$ in this two-action model. Any probe costs at least $d$, and no probe leaves the two totals possible. If the probe erases the distinction without revealing its previous value, a new graph is needed. A missing intervention cannot be invented from the action log.

## Evidence and boundaries

From `research/jepa` run `python -I -B checks/retired.py`. An isolated run needs only this script plus NumPy and SciPy. Codex assisted with derivation and checking.

Run the [independent checks](../checks/retired.py) with Python, NumPy and SciPy. On a two-state binary interface choose every four-edge subset of eight possible labelled transitions, three scoring conventions and two initial sets. For 420 instances an independent circulation program checked the rate. Exhaustive pairs of words through length four checked the intercept. Forward signed paths on the compiled product checked all horizons. At the optimal rate and with one third of extra rate, 327 of 840 compilations used strict clipping. Another 420 used asymmetric inherited slack and a visible quarter-point fee on label one. Of the original 420, 168 had positive intrinsic rate and 54 had a strict additional stateless penalty. These counts describe this suite only. The two categories can overlap.

[Partial observability in weighted automata](https://ii.uni.wroc.pl/~jmi/papers/jelia23.pdf) studies interval reports of deterministic word values. [Approximate determinization](https://faculty.runi.ac.il/udiboker/files/ApproxDetF.pdf) studies preserving a quantitative word function. Here the requirement is a tube around **every compatible accumulated path score**, with a permitted linear term, a handover and a write-only sum. These distinctions specify the question. Priority is unassessed. The general graph and its cost are assumptions. The replay did not recover a graph for arbitrary counterfactual physics.
