# OCCAM-FLOW · Finite reference algorithm

[Execution contract](README.md#one-deterministic-tick) · One replaceable implementation. All arithmetic, including learning and table construction, runs on integers.

```text
Limits   L history rows, H planning steps, Dmax program bits, M drafts
         N settlements per epoch, R handoff steps, r private bits per draw
Order    increasing description length, then lexicographic bits
Start    one root, empty ring, marginal predictor, authorized fallback
Budget   return only completed comparisons, charge failed attempts
```

## Layer 1 · Represent the paid state

```text
row   = (lane, trial, retained inputs, mask, command, lottery, forecasts, reply, bill)
flow  = (cell, transition, predictor reference, delayed queues)
ring  = last L rows per trajectory, pending rows pinned
share = immutable law + local bindings, copy before local modification
edit  = 0 for stay, 1 ∥ EliasGamma(d+1) ∥ payload[d] for change
relative description bits = d + 2·bitlength(d+1) − 1
```

### Certify before starting

For a finite run choose a [reversible realization](../theory_tree/00_root_axioms/EXECUTION_REFINEMENT.md#reversible-execution). Prepay the private tape, worst-case scratch and all recovery branches.

```text
bounded witness    keep seed, clock and incoming port prefix in paid storage
forward            append P⁻, evaluate the declared local step, uncompute scratch
inverse            pop P⁻, reconstruct previous state from seed and earlier prefix
compact witness    prove a joint inverse using retained bits and D⁺ instead
neither fits       decline the run or restrict the horizon before commitment
```

The learner cannot consult recovery storage. Expiring rows, rounding, pruning and rejected proposals all use this same cut.

### Integer renormalization

```text
EXACT(n,d)          reduce by gcd, require d > 0, compare by cross products
BOUND(n,d,s)        (floor(2^s n/d), ceil(2^s n/d), s) represents [l,u]·2⁻ˢ
COARSEN(l,u,s,k)    (floor(l/2^k), ceil(u/2^k), s−k)
REFINE(l,u,s,k)     (l·2^k, u·2^k, s+k)           # identical enclosure
```

Choose the finest prepaid scale fitting all intermediates. Align sums, subtract opposite endpoints, enclose products and positive-denominator quotients by endpoint extrema. Round outwards. Charge displaced bits. If $l\le0<u$ for a strict gain, recompute from retained inputs or abstain.

### Log gain

For ratio $Q_i/P_i=a_i/b_i>0$ and signed price $m/d$ with $d>0$,

$$
\sum_i\log_2(Q_i/P_i)>m/d
\iff
2^{\max(-m,0)}(\prod_i a_i)^d>2^{\max(m,0)}(\prod_i b_i)^d.
$$

When products exceed budget use [PAID](../theory_tree/01_conservation_and_ledger/budget_and_memory_pool/PAID.md#implementation-costs) with $T=4096$ ticks per bit.

```text
F ← 2^48, v ← 2F, U[0] ← F
repeat 12 times    v ← ceil_isqrt(v·F)
for j = 1…T−1      U[j] ← ceil(U[j−1]·v/F)
LOG(a,b)           k ← unique integer with 1 ≤ a/(b·2^k) < 2   # shifts
                   return kT + max{j | U[j] ≤ floor(F·a/(b·2^k))}
gain interval      [LOG(a,b), −LOG(b,a)] ticks
```

## Layer 2 · Audit and prediction

### Integer settlement by layer 2A

For each tested claim use $e_i=1+X_i/2$ under $\mathbb E[X_i\mid h_{i-1}]\le0$. Keep separate wealth per claim.

| Claim | $X_i$ | Lower factor inputs |
|---|---|---|
| Prediction | $\log_2(Q_i/P_i)/b$, certified absolute gain bound $b=\beta/T>0$ | $\max(-\beta,\operatorname{LOG}(a_i,b_i))/\beta$, missing $-1$ |
| Port binding | $s_i-p_*$, frozen private-arm decoder success $s_i$ | Miss or missing scores zero. Round $p_*=\max_{A\in\mathcal A}\mathbb E_{\lambda A}s$ up. Include independence and echoes. |
| Shift | Observed loss minus its conditional limit | Round loss down, limit up. Both lie in $[0,1]$. |

```text
S ← 2^64, Wlo ← S, Whi ← S                   # unit needs 65 bits
B ← ceil(S·d/a)                               # assigned risk a/d
Wlo ← floor(Wlo·e_lo), Whi ← ceil(Whi·e_hi)  # one committed trial
Wlo ≥ B at authorized look → reject named null
Wlo < B ≤ Whi              → unresolved, suspend exposed actions
```

Reserve products in advance. Missing → charge failure and use the worst factor. Exhausted precision → unresolved. Never replenish a running test.

### Integer predictor and planner 2B

$$
Q(y\mid x,u)=\frac{n_y+1/2}{\sum_z n_z+|\mathcal Y|/2}
=\frac{2n_y+1}{2\sum_z n_z+|\mathcal Y|}.
$$

```text
after settlement
    update live counts only, expire old contributions, skip missing features
    read old cells, assigned bits and due messages, command only at root
    enqueue delayed messages, publish successor cells together
    forecast using integer numerator rows and a shared denominator
```

Long answers use a fixed bit order. Unread bits share a baseline code. Unknown cells use the marginal predictor. Encode the missing flag once. Use a common uniform command code for forced replay.

**[C25/C45 marginal horizon](../theory_tree/01_conservation_and_ledger/continuous_to_int4/CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md)**. Require a common start, invariant support under the proposed policy, verified contraction bound $\eta\le1$ and uniform one-step error $\epsilon$ including quantization. Cap $H$ at the remaining certified window. At integer scale $P=2^s$,

$$
z_0=0,\quad z_{j+1}=\left\lceil\frac{\lceil P\eta\rceil z_j}{P}\right\rceil+\lceil P\epsilon\rceil,\qquad
H_*=\max\{j\le H:z_j\le\lfloor P\Delta_{\rm safe}\rfloor\}.
$$

Off support set $H_*=0$. Use $\eta=1$ unless [contraction of the relevant kernel](../theory_tree/00_root_axioms/EXECUTION_REFINEMENT.md#where-contraction-is-possible) is proved. With no error bound require a direct certificate. Optional integer update for $n/2^r$ uses $\lfloor n/2^r\rfloor+\mathbf1\{U<n\bmod 2^r\}$ with a separate paid uniform $r$-bit draw.

**[Decision conflict](../theory_tree/02_causal_ports_and_audit/firewall_and_refutation/DEFERRAL.md)**. Let $A(h)$ contain supported continuations satisfying the deadline. Reuse cell $x$ when $\bigcap_{h\in x}A(h)\ne\varnothing$ and its successor is computable from retained inputs for each reachable reply. Check recursively on the tested domain.

$$
V(q)=\max_{\pi}\min_{w\in\mathcal W}
\mathbb E_w[\text{service}-\text{all costs}\mid q,\pi],\qquad
G(q)=V(q)-V(\varnothing).
$$

```text
W ← incumbent + up to M screened models, including longer histories
q ← empty probe | authorized words | fair pairs with a shared suffix
π ← legal reply-conditioned trees to H*, including return and recovery
evaluate whole trees per model, minimize over W, maximize over π
unsupported branch → abstain, never drop its probability mass
probe only if lower(G) > 0 and a decision can change before deadline
cold start → separately authorized calibration or fallback
```

## Layer 3 · Propose and transfer

```text
every N settlements
    split ring chronologically into fit and screen, skip if either is empty
    find earliest unresolved decision or cheapest equivalent replacement
    enumerate port bits, lags, changes, admitted messages and predicates
    generate edits and joint edits up to Dmax bits within scratch capacity
    screen on identical replies by signed gain less full incremental cost
    freeze at most M affordable shadows, start audit on later trials only
```

| Evidence | Candidate |
|---|---|
| Same law, changed carrier | Rebind and retest locally |
| Same record, incompatible continuations | Split state on a retained predicate |
| Sufficient record, wrong response map | Grow parameters on existing inputs |
| Residual explains a later port effect | Grow a node and delayed edge |
| Repeated sublaw or cheaper substitute | Share or collapse with exceptions |
| Weak parts, useful combination | [Test jointly](../theory_tree/04_evolution_and_lifecycle/growth_and_proposals/JOINT_PROPOSALS.md) |

**[Binary shortcut](../theory_tree/04_evolution_and_lifecycle/growth_and_proposals/GROWTH_BY_CONTINUATION.md)**. For one predictive law, sort by decreasing advantage $d(y)$ of $B$ over $A$. Check all prefixes $S$, including both constants. Reprice the winning predicate with its actual code.

$$
G=a_q-K+\max_S\left[\sum_{y\in S}P_q(y)d(y)-h_2(P_q(S))\right],
\quad
nh_2(a/n)=\log_2\frac{n^n}{a^a(n-a)^{n-a}}.
$$

$a_q$ prices probing then always using $A$ relative to staying. $K$ is the fixed edit cost. Endpoints cost zero. Bound entropy upwards via `LOG`. Skip unresolved sorts.

```text
SHADOW       no command rights, reserve recovery
AUDIT        next N trials, split draft risk α·2⁻ʲ/M among claims in epoch j ≥ 1
HANDOFF      if evidence ∧ service ∧ strict surplus ∧ covered dependencies
             step i = 1…R, c = floor(2^r·i/R)
             certify both branches and actual mixture c/2^r before drawing
             use candidate iff uniform r-bit draw < c
ACTIVE       old version dormant, monitor residuals
ALARM        withdraw authority, restore valid version or fall back
```

[Higher-order takeover](../theory_tree/00_root_axioms/EXECUTION_REFINEMENT.md#takeover) requires stable descendants, certified tolerance, positive net bits and a better direct macro, smaller quotient or audited residual. Repeated one-step prediction earns no horizon extension.

```text
ACT     supported plan
PROBE   decision-changing experiment
GROW    audited edit
SLEEP   monitored consolidation or bounded wait
```

Return complete alternatives to [step 06](README.md#one-deterministic-tick). Record every issued trial including missing replies. Simulations stay in scratch.

## Worked trace

$N=16$, candidate $3/4$ vs incumbent $1/2$ on a match, $\beta=T$, price $6T$, risk $1/16$. Match $+2396$, miss $-4096$, threshold $295147905179352825856$.

| Order | Gross ticks | Net ticks | Lower wealth register | Decision |
|---|---:|---:|---:|---|
| 16 matches | 38336 | 13760 | 1118674005264815631232 | Eligible |
| 2 misses, 14 matches | 25352 | 776 | 167415466418143115346 | Stay |

Of 65,536 paths, 137 have positive surplus and 17 pass both gates. The [log table](occam_flow/layer2a_firewall/referee_probe.py) and [wealth update](v5.8/l1_kernel.py) agree here with exact checks using $3^h>2^{22}$ for $h$ matches and $2^{6492}<3^{4096}<2^{6493}$. This is an arithmetic example.
