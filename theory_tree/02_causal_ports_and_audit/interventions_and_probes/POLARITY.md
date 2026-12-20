# Learning a sign when the actuator changes

[Three axioms](../../Meta/META_THEORY.md#21-three-axioms) · [Earlier failures](../results/pb_gcfa/online/WITHIN_WORD.md#where-the-528-additional-replies-came-from) · [Clock and return](PROBE.md#how-to-make-a-probe-teach-its-own-scale)

## The sign that no passive record can supply

P2. Axiom I limits a reader to evidence available before delivery. Axiom II charges for preserving an orientation across requests. Axiom III compares the full service, including the experiment used to learn it. The following results additionally require the stated symmetry, clock and response assumptions.

On a redraw the actuator axis $e$ is fresh, independent and symmetric under negation. The preparation sign $s=2H-1$ is fair and private to the motor until after delivery. Every exposure before the decision previously depended on $e$ and $s$ through their product. Replacing $(e,s)$ by $(-e,-s)$ preserves every input to the reader. No memory of the past changes the one-half ceiling there.

Even conditioning on physical success is legitimate under the [fair-message coupling](PROBE.md#how-to-compare-readers-on-one-entire-trajectory). Write $J$ for the physical pass. Flip the private demand as well under the symmetry. The command index flips, the physical input and visible reply remain the same and $J$ is unchanged. Precisely one member of a passing pair has the right sign. Thus expected joint loss on these requests is exactly half the probability of a physical pass. Finite counts need not be exactly half. If a reader can see the motor register directly, the premise fails.

## A minimal intervention in action amplitude

Insert a known reference sequence $+r,0,-2r,0,+r$ between the signed first command and the signed second command, spending five of seven trailing zeros. Read the two replies at the zeros. Under the [short response model](PROBE.md#how-to-make-a-probe-teach-its-own-scale) and unchanged second hold $b$, their signed displacements in units of the motor scale are $saX+br$ and $saX-br$. The net inserted command is zero. All subsequent displacements after the next signed command agree for a fixed subsequent action sequence. The larger of the two distances to the start reveals $s$ under any strictly increasing common distance law. No motor angle, scale, preparation sign, duration or previous sign is required.

Suppose a public reference excursion starts and ends at zero cumulative input, reads at rest with zero current command and has absolute command budget $E$. Any two sampled offsets differ by at most $E/2$ since the excursion must visit both and return. At $b=1$ the absolute separation of the two radial distances is at most $E/2$. If their order identifies the sign for both signs, at $a=1$ the two signed differences have opposite signs and differ by at most $4X$ by the triangle inequality. Their smaller magnitude cannot exceed $2X$. The symmetric excursion with $r=E/4$ attains $\min(E/2,2X)$ because the gap is $2\min(aX,br)$. This is a maximin result for two resting reads, pre-sensor distances, known reference inputs, feasible amplitude and enough calls. Five calls attain it. No minimum number of calls is asserted. The fast and slow physical histories can differ from this law. Moving to a new contact can cost the entire return.

## Development test

On the earlier 8,192 Checked requests the 543 physical passes with wrong signs included 274 redraws, 250 reads whose selected duration record was empty or predated the last redraw, and 19 reads with a current record. This classification uses hidden labels only after scoring.

[Development](../checks/polarity.py) uses the old 40200–40207 layouts at 224 to verify exact path reproduction, assess a one-bit order statistic and measure the costs of the reference. Retain the original 12 port calls and both hidden holds. Compare a very small reference at the same total preparation budget, full and fractional references, and an on-demand protocol. Trigger the latter only on a miss among the four most recent distinct camera tags. The equal-amplitude control multiplies all reference commands by the private sign. It preserves sign symmetry. All calls are real. New reader comparisons via the fair-message coupling must be distinguished from independent action paths.

## When a smaller question can pay

**One-sided alternative.** For a public rest followed by $+r,0,-r$, the two measured positions are $saX$ and $saX+br$. At $r\le R=\lfloor X/2\rfloor$, $br\le aX$, so their distance change has sign $s$ and magnitude $br$ before the sensor. At low effort $E=2r$ this meets the same $E/2$ optimum. If the recorded distances tie, continue from $r$ to $R$ before returning to zero. The complete tied insertion is $0,r,0,R-r,0,-R$. It uses six of the seven zeros. The worst amplitude cost is exactly the cost of going straight to $R$. It can alter the real path or leave too little time for release.

**P3.** Assume at each opportunity that the comparison is tied below an unknown integer $d_t\in[1,R]$ and strict with the correct sign from there to $R$. Allow $d_t$ to change arbitrarily. A plateau through the cap or a wrong strict sign violates the assumption. We only count extra absolute input here. A failed small question escalates immediately, so the physical service predicted by this model is the same for all starting radii. Let $D$ be the maximum threshold needed on the actual opportunities, at least one. Compare with $K D$ for $K$ purchases, using half the extra absolute input. The benchmark knows the smallest common sufficient radius in hindsight.

A tie at $r$ raises the certified lower bound $\ell$ on $D$ to $r+1$. A successful current trial supplies no larger bound. The adversary need never spend a larger threshold than required to produce the observed branch. Assume a predictable deterministic controller that sees only these comparisons. For $n$ remaining request slots **after** $k$ purchases, the exact worst excess from here, including the final comparator charge for the earlier $k$, satisfies
\[
 V(0,k,\ell)=-k\ell,\quad
 V(n,k,\ell)=\max\left\{V(n-1,k,\ell),
 \min_{\ell\le r\le R}\max
 \begin{cases}
 r+V(n-1,k+1,\ell),\\
 R+V(n-1,k+1,r+1)\quad (r<R).
 \end{cases}\right\}.
\]
The first choice is a slot without a purchase. Testing below $\ell$ is dominated by choosing $R$ because a tie can still cost $R$ with unchanged lower bound. With a purchase in every slot, put $k=N-n$ and let $V_n(\ell)$ denote the two-branch inner recursion with $V_0(\ell)=-N\ell$. It decreases weakly with $\ell$ since larger prior lower bounds only relax the benchmark. The two terms cross monotonically so their minimum needs only two adjacent radii. Only purchases advance the game clock. The dense rule is still minimax if an unknown subset of slots requires a purchase. For the lower bound the adversary demands all $N$. For the upper bound, after any $K$ purchases, realize the prefix with the smallest consistent maximum $\ell$ and append only easy successes. Every remaining choice is at least $\ell$, so the excess cannot decrease. A larger actual maximum only lowers the prefix excess. Thus the dense optimum also bounds the stopped game. The two problems have the same initial value.

## Independent comparison

Development at 2c140ba recovered all eight old 224 paths. Asking the full symmetric question at every step read 1,024 signs correctly but used 6,611.3 absolute units per request, against 2,915.2 for Old. Quarter radius preserved every observed registration and also read all signs. The small equal-preparation design made 27 sign errors. Development is excluded from the comparison.

Freeze seeds 40300–40331 with 128 requests per seed at each of 224 and 160, pairing resolutions inside each seed. Keep the previous Checked physical rule, motor draws, private demands and service. Each action arm has a separate physical trajectory. Old uses two cue records. Rank stores one orientation bit. Budget asks on every request at the old total preparation effort. Small buys the quarter-radius reference only on a miss in a four-entry table. Mirror buys the same magnitudes on its own misses with the sign folded into the reference. Adapt, Always, Floor and First use the one-sided protocol on misses with respectively the dense-game first move at the current bound and remaining slots, full cap, one and the initial dense-game move held fixed. At a final tie use Rank. Audit the full previous-frame comparison and a permutation control via the fair-message coupling. A rank test uses the order of changed byte addresses and the signs and magnitudes of their changes. This provides sensor structure and may fail after permuting addresses.

Use three one-sided paired sign tests on seed joint counts at $0.05/3$ each, ignoring ties, requiring an aggregate gain. Compare Rank to Old, Small to Mirror, and Budget to Old. Keep control, registration, action effort, sign errors at fresh redraws, missed non-redraws and all one-sided costs. Treat individual effort comparisons and the comparison with a full previous image as descriptive. A worst-case regret statement is not a prediction of which fixed trial performs best here.

## When a single bit can serve several clocks

A stable local relation $f$ labels each admissible visual cue $c$ by its hidden motor bit. Include the complement of each relation to represent both orientations. Suppose a reader sees the labelled first example, keeps one bit and must then answer every other example under the same relation, with arbitrary order and no timing aid. The following are equivalent.

1. A reader can do this for the whole family.
2. There is a common binary question $B(c)$ with $f(c)=B(c)\oplus\theta_f$ on each support.
3. Make a graph on cues, connecting each pair in a common support with edge label $f(c)\oplus f(c')$. Keep parallel edges. Every closed walk has even label sum.

For 1 to imply 2, each relation and its complement must use opposite states after a labelled example. The two response functions therefore complement each other on that support. Take the first as $B$ and the selected state as $\theta_f$. For 2 to imply 1 store $B(c)\oplus f(c)$ after delivery. A single persistent state cannot support both orientations at a common cue. The graph criterion follows by summing along paths, with an arbitrary root value in each component. A path contradiction rules out the entire family of one-bit readers under this one-example deadline. This sharpens the [finite cover argument](PROBE.md#which-update-can-guarantee-a-finite-number-of-errors). Observed agreement on one tape cannot certify the missing edges.

**A candidate from port order.** Write $d_i$ for cue minus initial byte in the supplied address order, $p_i=(d_i)_+$ and $n_i=(-d_i)_+$. Use
\[
 B(c)=\mathbf1\left\{\sum_{i<j}(n_i p_j-p_i n_j)>0\right\}.
\]
This compares the order of increased and decreased mass. A common positive scale on an exposure multiplies the sum by its square. Reversing all changes negates the sum. These facts do not imply that reversing the actuator negates a pixel change. The actual hypothesis is constant nonzero polarity across durations with a reversal between signs. The reader stores one previous $\theta=H\oplus B(c)$, initialized to zero. Its error after initialization is exactly a change of $\theta$. Temporary arithmetic and the fixed choice of byte order cost resources separately. Permuting addresses preserves the individual changes and can destroy this reader. No claim of invariance to camera layout follows.

**A stronger passive comparison.** Retain the preceding full cue and sign. If the anchor is fixed, the two observations lie on a line through it, and image distances are strictly increasing in separation, then the distance between cues exceeds the larger of their distances to the anchor exactly when the directions differ. This holds even at different nonzero amplitudes. The reference frame costs $24s^2$ bits for a square side of $s$ pixels. Both passive comparisons still face the sign symmetry on a new axis.

## Why the experiment has to change

Let the possible directions be related by an involution. A proposed action whose observable consequences agree under both assignments cannot learn the missing orientation. The missing bit can be earned in two distinct ways here. A previously labelled observation relates a new cue to an old one through the parity graph. A fixed public reference supplies a new action that stays fixed under the involution. It separates the assignments when the two responses are ordered differently. A larger sign-dependent excursion preserves the ambiguity if it transforms along with the rest of the sequence.

The selective implementation stores up to four recently used cue tags and their last labels in 64 payload bits, independent of the clock index. It asks on a missing tag and uses the retained sign on a hit. The receipt updates the table after the request. A repeated tag can indicate a physically ambiguous cue across a redraw or a collision of the compressed tag. Four entries are a chosen cache limit. A hit alone proves no unique label. Both public and mirrored arms consult their own tables, so neither equal firing counts nor equal trajectories are assumed.

For a one-sided comparison with a tie followed by expansion, charge $2R$ and retain the failed threshold as evidence. A strict but wrong sign at a small radius disqualifies the ordered-threshold model on that observation. No bound on successful deliveries then follows from the minimax effort calculation. Even when the assumption fails, the table mechanically bounds excess effort relative to the largest **observed lower bound** in the comparison game. This accounting does not identify an untried radius on the physical trajectory.

## A receipt can refute a strict answer

The 40300 panel contained 126 strict wrong comparisons on 1,905 purchases by Adapt. The ordered-threshold premise failed. The motor nevertheless reveals the preparation sign **after** the response. This makes both a tie and a strict wrong reading usable evidence, without another interaction or external label.

Let $R$ be the cap. For each purchase charge its actual half-effort and another $R$ for a sign error. The price equals one full reference excursion and is an explicit convention. Let $B$ count mistakes made at the cap, including after escalation. Subtract $RB$ for now and report those misses separately. Let $\ell$ start at one and become the maximum of itself and $r+1$ after any tied or incorrect first trial below the cap. This is an observable lower bound on a conservative retrospective requirement. Any radius from which **every** larger subcap trial, including itself, would have given a strict correct answer on **every reached request** must be at least $\ell$. Set that requirement to $R$ if none exists. No monotonicity across trials and no observation of unused radii is needed. A smaller isolated successful radius can still exist.

For $N$ possible purchases define $W_0(\ell)=-N\ell$. The optimal deterministic worst excess over the observable charge satisfies
\[
 W_n(\ell)=\min_{\ell\le r\le R}\max
 \begin{cases}
 r+W_{n-1}(\ell),\\
 r+R+W_{n-1}(r+1)\quad(r<R).
 \end{cases}
\]
On success the first branch is exact. A tie costs $R$ after the cap allowance. A strict error costs $r+R$ and forces the same bound update, so it dominates a tie. At $R$ the adjusted cost is always $R$. Any trial below $\ell$ can be defeated at a price above $R$ with unchanged bound. These branches can all be chosen by an unrestricted response adversary. Backward induction proves necessity and sufficiency for this comparison game, including controllers that remember the entire transcript. The stronger adversary is a premise for sharpness, not for the upper bound. Extend a shorter run with successes at radii at least the final $\ell$ to obtain
\[
 \sum_{t\le K} \mathrm{halfEffort}_t + R\,\#\mathrm{signMisses}
 \le K\ell_{\rm end} + RB + W_N(1).
\]
Only counted purchases enter this inequality. It leaves calibration hits, camera calls and physical return failures to the service ledger. The comparator depends on what the agent tried. This is not regret against the best untested action or another controller's path. At $N=128,R=461$, $W_N(1)=2225$ and the first trial is 271. The tie-only game gave 1541 and 87 on its stronger observational premise.

**Independent audit after the counterexample.** Seeds 40400–40431 with the same two sizes, workload and tag admission. Adapt retains the old tie-only update. Update changes only the feedback, admitting strict errors as well. Receipt adds the minimax rule above. Static holds 271, Double starts there and doubles on a rejected answer up to the cap, and Always goes directly to the cap. Each arm gets its own simulator and the same exogenous schedule. Register paired one-sided sign tests on 32 resolution-pooled seed totals at 0.025 each. Test whether Update makes fewer sign errors than Adapt, and whether Receipt spends less total absolute reference input than Static. Require aggregate improvement too. Independently report all joint hits and effort including the strongest alternative, count cap failures and check the receipt inequality on every prefix. Lower cost alone cannot establish better control.

## What should the next comparison price?

The [second panel](../results/pb_gcfa/online/POLARITY.md#independent-test-of-choosing-the-amplitude) gives a counterexample to choosing edits by either sign accuracy or diagnostic effort alone. Let $C^\pi$ count physical passes, $L^\pi$ count sign errors **on those passes**, and $E^\pi$ sum the absolute commands for a whole trajectory. For a fixed price $p$ in services per unit of absolute input, the change from an old to a new reader is exactly
\[
 \Delta U(p)=\Delta C-\Delta L-p\,\Delta E/4096.
\]
This is the joint service ledger for this task. Additional compute or storage prices require separate terms. Update made 20 fewer sign errors overall, but $\Delta C=-79$ and $\Delta L=-22$, giving $-57$ even at zero price. For Receipt against Adapt, joint hits decreased by 15 while total effort increased by 180,866 integer units. No nonnegative action price recovers that loss on these paths.

A measurable open question remains. Can the subject bound the change in $C$ before expanding a probe when contact or a tail of the response can continue into later requests? A receipt after delivery can refute a local sign hypothesis. It alone cannot identify whether an unexecuted alternative would have preserved the rest of the trajectory. Reuse the [branch comparison](INTERVENTION.md#when-the-edit-changes-the-physical-path) at this boundary.
