# Can an agent change the experiment to reduce a common disturbance?

[Four questions](../../Meta/META_THEORY.md#four-open-questions) · [One-trajectory obstruction](SHARED_TRAJECTORY.md#what-one-trajectory-cannot-average-away) · [Measured reversal](../results/pb_gcfa/online/RESPONSE_FRONTIER.md#a-single-observed-path-can-still-misrank-policies)

## A second use for a response law

P0 and P3. A law can help assess an edit even when it does not select the edit. Axiom I fixes the issued word, the visible reply and the delivery deadline. II charges a limited number of calls with finite integer inputs. III compares the full price of a changed experiment on actual continuations. In the old experiment a common future loss made assignment of credit noisy. If its conditional expectation is hard to predict before acting, can we **remove a source of that loss from both policies**? This changes the intervention being evaluated. An estimate for the revised service cannot stand in for the old one.

On the 384 earlier Retry trajectories, 1,644 of 1,963 physical failures occurred with both inferred holds correct. A few layouts lost dozens of replies despite a perfect start. Actual holds are visible only to the auditor. We take seriously the possibility that the common nuisance is partly made by the controller itself.

## What one spare call can buy

Keep the [existing signed preparation](PROBE.md#paying-for-a-transferred-action) and [reference word](COMPOSE.md#what-containment-costs). The hypotheses below apply to a free segment with the correct duration reading. Write all inputs in private-sign units. The first hold is $a$, the remaining holds $b$, each one or two. After $X,-Y$ and a zero-sum reference the deficit is $d=Y-aX/b$ per later hold. Use one spare call to send $p=d-D$, with $D$ a new integer deficit. Keep at least one idle call after release. The response law says that a native endpoint equals cumulative input less $\alpha$ times its latest input. Take $g=b/(b-\alpha)>1$.

For a closing command $z$, quiet dispatch $-k$ and visible dispatch $+k$ the endpoints are
\[
 e=(b-\alpha)z-bD,\qquad r_{\mp}=b(z-D)\mp (b-\alpha)k .
\]
The release is $D-z$ minus the actual dispatch. Its cumulative return is exact at the right ratio, independent of rounding. The new pulse has no dependence on the sealed index. All earlier RGB exposures remain available, including the one needed to choose $D$. With the original response law, $e=r_-=0$ requires
\[
 z=gD,\quad k=g(g-1)D,\quad r_+=2b(g-1)D.
\]
For reduced rational $g=u/v$, exact closure requires $v\mid D$. **Exact closure and quiet dispatch together require and suffice for $v^2\mid D$**, since $u(u-v)$ is coprime to $v^2$. This is a grid condition on the proposed law. A successful image return identifies neither a real-valued gain nor a perfect physical inverse.

The conditional mean of $|p|+|z|+|k|+|D-z\pm k|$ for a fresh fair index under exact closure and quiet is
\[
 |d-D| + (g+2g(g-1))|D|.
\]
Here $|k|>|D-z|$ for $D\ne0$. The coefficient exceeds one. Under a positive minimum nominal contrast $G$ and within the command caps, take the sign of $d$ and the least multiple of $v^2$ at least $G/(2b(g-1))$ in magnitude. This is optimal in the exact class. Ignoring one or both congruences gives two cheaper nominations, with nearest-integer rounding applied to $z$ and then to $g(z-D)$ based on the actual $z$. The optimum proof for exact service does not imply that the camera prefers these congruences.

The earlier qualifying response $q=1408$ at deficit 1024 nominates $\alpha=1-1024/q$ and gives gains $11/8,22/19$. Take $G=128$ from the earlier minimum service scale. With $X=922,Y=1126$ the magnitude choices for $b=1,2$ respectively are 171 and 203 without congruences, 176 and 209 with closure alone, and 192 and 361 with both. The three are called Floor, Close and Both. A calibrated gain error $\delta$ in the lag adds $-\delta z$ to closure error and $\delta k$ to quiet error. Exact grid alignment can amplify this uncertainty through its larger commands.

## A test of the memory assumption

The nominal model gives the same result for $(0,p,z)$ and $(p,0,z)$. Add an unknown linear dependence on previous commands at the native clock, with displacement equal to cumulative input less $\sum_{j\ge0} h_j u_{t-j}$. At the closing sample the difference of the two displacements, Before minus Settle, is
\[
 p\left(\sum_{j=2b}^{3b-1} h_j-\sum_{j=b}^{2b-1} h_j\right).
\]
The two prefixes and the cumulative command agree. The two blocks of length $b$ containing $p$ swap places, proving the identity. For a two-tap memory with $h_1$ the only additional coefficient this is $-p h_1$ for $b=1$ and zero for $b=2$. A violation refutes at least one of the free-response, memory, registration and sensor assumptions. A downstream pass difference does not identify a hidden coefficient.

**Development.** The [first pilot](../results/pb_gcfa/online/quiet_grid/pilot/) used ten earlier difficulties and six consecutive controls. Floor gave 1,923 physical passes, Both 1,865, a zero call before the old close 1,705 and the original Retry 1,645. The exact-grid explanation alone did poorly. In the [second pilot](../results/pb_gcfa/online/quiet_grid/delay/), ordering the zero after the adjustment gave 1,946 versus 1,919 before. On 43487 the direction reversed. The two schedules use identical command multisets at equal current readings. Longer-term effort can differ when the previous replies change the controller.

## Frozen comparison

Run the [driver](../checks/quiet_grid.py) on seeds 43800–43991, one independent 128-request trajectory for each arm at each layout with the previous alternating resolutions, paired exogenous draws and 12 calls per request. All use the established cut and permission rule. The first four use the public test at activation. Compare original Retry, Both, Before and Settle. Before and Settle both use Floor. If the public test leaves only one movable call, both omit the extra zero. The original close applies if no spare call remains. No simulator metadata enters the selection of a word.

Require positive aggregate gain and a paired one-sided layout sign tail below $0.05/3$ for each of three statements, ignoring ties under the independent fair-sign null on non-ties. Compare Settle over Retry on priced joint service, Settle over Both on physical control and Settle over Before on physical control. Priced service subtracts $48/659294$ per absolute input. Report all regressions, image registration and the two resolution strata. If the timing comparison fails, do not claim that the additional memory term was established.

**Different question, paired experiment.** Compare Front with Protect in two carriers. Keep the old carrier unchanged. In the revised carrier use Settle on all words without a paid test. Keep the original close on paid tests in both arms, so Front cannot benefit simply because a short probe leaves more spare calls than a long one. Assess the effect on one-trajectory measurement separately. At the first actual disagreement over a test, assign a private fair bit to select the remaining path. Up to there both policies must agree and all shared charges cancel. Use the same bit for both carriers, from a reproducibility stream with seed 761923, one bit per layout even if unused. A single disclosed continuation is replayed for the estimator. Paired audit records are for evaluation only.

For remaining length $n$ and priced scores $T_+,T_-$, the report is $2B(T_B-n\mu)$ for $B=\pm1$. The exact conditional variance is $(T_++T_- -2n\mu)^2$. Both the true difference and report vanish on an unsplit layout. In each carrier estimate the per-word forecast $\mu$ by the ratio of cumulative $nT_B$ to cumulative $n^2$ on earlier chosen continuations only, initializing at the same earlier Retry development rate. Compare summed conditional variance, realized errors, absolute service and prices. A lower variance with no positive net service advantage over the previous version of the same policy does not warrant a replacement. The two policy differences themselves need not agree. This is an empirical question about a modified carrier, not a guarantee of identifying arbitrary old counterfactuals.

**Implementation correction before scoring.** At dd64916 the new adjustment name overwrote the inherited reference selection field. Both pilot panels above actually used the older variable Compose references with the Retry permission rule. A protected reference rejected an odd gap when starting the new study. No fresh result file had been produced. The original development traces are retained for diagnosis only. Separate the fields, assert the inherited fixed reader and gap, and repeat development as grid_pilot and grid_delay. The fixed comparison now uses the identical public command word on every public purchase. Keep the eight policies, hypotheses, seeds and endpoints exactly as specified.
