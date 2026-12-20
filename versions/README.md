# OCCAM-FLOW · Three-layer execution contract

[v6.0 · Executable finite integer model](v6.0/README.md) · [Five-seed results](v6.0/results.json)

[Three axioms](../theory_tree/00_root_axioms/META_THEORY.md#21-three-axioms) → [execution conditions](../theory_tree/00_root_axioms/EXECUTION_REFINEMENT.md) → [replaceable algorithm](REFERENCE_ALGORITHM.md)

**Design choices** · [Single action root](../theory_tree/00_root_axioms/FINDINGS.md#single-root-realization) and [protected kernel C29](../theory_tree/01_conservation_and_ledger/kernel_and_contracts/MULTIAGENT_PROTOCOL_AND_KERNEL.md)

$$
K_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref}),\qquad
\mathcal G_0=(\{v_0\},\varnothing),\quad K_0=1,\quad U_t\to v_0\ \text{only}.
$$

| Layer | Protected writes | Replaceable functions |
|---|---|---|
| 1 · Boundary | Port, ledger, reservations, atomic publication | None |
| 2 · Evidence and model | 2A owns tests, private draws and permissions | 2B updates, predicts and plans |
| 3 · Evolution | None | Propose and rank edits, including edits to the proposer |

**Fix per run** the service, allowed commands, deadlines, budgets, prices, risks, encodings, missing charges and fallback. Prepay initial state, clock, private tape and settlement. Start each lane with one root, no pending trial and no inherited permission.

## One deterministic tick

```text
01  L1   r ← decode(P⁻, retained mask, clock)     # initial | reply | ⊥
02  L2A  a ← initial_verdict if starting else settle_once(pending, r)
03  L1   revoke expired or refuted permissions, run recovery and wake duties
04  L2B  s ← update(s, released(r,a))            # after scoring
05  L3   C ← {STAY, no-extra-probe plan} ∪ propose(s, forecast(s), a)
06  L1   C ← filter(C, fits_all_arms ∧ certified_transition ∧ covers_dependencies)
07  L2A  C ← admissible(C, a)                    # shift → recovery probes only
08  L3   c ← best_certified(C)                   # L2A verifies comparison
09  L1   reserve(c) or remove c and repeat 08
10  L2A  seal(c, forecasts, tests, lottery) → draw private m once
11  L1   publish atomically (M′ with new_trial(c,m), P⁺ = (mask, u_c(m), dump))
```

Idle physical ticks still count. Empty menu, timeout or unresolved choice → certified fallback through 09–11, else end the run. Never redraw. Reserve the final settlement before issue.

## Layer 1 · Boundary and conservation

| Invariant | Test |
|---|---|
| I · World assumption | $\Phi_\partial$ and each $\Upsilon_u$ are permutations. $S_t=\Upsilon_{U_{t-1}}(S_{t-1})$, independent of mask and dump at fixed state and action. |
| I · Receipt | $Y_t=Z_t\oplus Z^+_{t-1}=\psi(S_t)$. Encode missingness within the port or derive it from paid state. |
| II · Fixed cut | $(M_t,P_t^+)=\Phi_{\rm in}(M_{t-1},P_t^-)$, one permutation across all versions. Retain, uncompute or export displaced bits. |
| II · Horizon | $(U_t^-,D_t^-)=(0,0)$ guaranteed for $t\le N_b=\lfloor B_{\rm bath}/(A+D)\rfloor$ from a clean bath. Beyond it verify full inputs or stop. |
| III · Peak | $B_{\rm live}+B_{\rm scratch}+B_{\rm recovery}\le B_{\rm core}$ over distinct simultaneous allocations, including masks, drafts, code and all $w_e d_e$ queue bits. |

`certified_transition` requires an inverse on the union of reachable physical inputs and agreement with the decoded logical step. Verify the entire tick before activation, including settlement, failure, rollback and all draws. Step 06 checks membership in that certified domain.

### Integer execution

[Real formula → integer renormalization → integer transition](../theory_tree/00_root_axioms/THEORY_TAKEOVER_TREE.md#5-sound-real-to-integer-realization-theorem-closing-back-to-pure-bit-axioms-iiii). Include calibration, learning and search.

```text
reserve inputs, intermediates, tables, coins, outputs
evaluate exactly or propagate certified integer bounds
lower(Δ) > 0   → PASS                         # strict improvement
upper(Δ) ≤ 0   → FAIL
otherwise      → recompute from retained inputs within budget or UNRESOLVED
```

No arithmetic wrap outside declared reversible modular maps. Suspend uncertain safety permissions. Changes outside the admitted update rule require a fresh audit.

## Layer 2 · Evidence and model

**2A** freezes $(u,\lambda,Q,\mathcal A,e,\alpha,\text{failure},\text{expiry})$ before assignment. Require fresh private bits independent of the pre-action world conditional on accessible history. Allocate risk across tests and restarts.

$$
e\ge0,\quad e(m,\bot)\le\min_{y\ne\bot}e(m,y),\quad
\sup_{A\in\mathcal A}\sum_{m,y}\lambda(m)A_m(y)e(m,y)\le1.
$$

$$
W_0^-=S,\quad W_t^-=\lfloor W_{t-1}^-e_t^-\rfloor,\quad
\mathrm{reject}\iff W_t^-\ge\lceil S/\alpha\rceil
\quad\text{at an authorized look}.
$$

$N_{\rm issued}=N_{\rm settled}+N_{\rm pending}$. Count missing once. Rollback preserves charges. Zero wealth stays zero. Reject only named rivals. [Permission](../theory_tree/01_conservation_and_ledger/kernel_and_contracts/LAW_BINDING_AUTHORITY.md) binds law, carrier, commands, horizon and expiry.

**2B** reads only old local state, assigned port bits and messages delayed by $d_e\ge1$. Return successor, positive normalized rational codes, support and continuations. Only 2A settles issued trials. The 11 steps order controller work, never zero-delay edges between flows.

## Layer 3 · Evolution

**Fixed replay** freezes block, side information and forced actions. Use $z_t^c=Z_t^{\rm log}\oplus Z_{t-1}^{+,{\rm log}}\oplus Z_{t-1}^{+,c}$ with predictable masks. Share, code or marginalize private randomness. Reject unreconstructible inputs. Hold the action code common for forced commands.

$$
Q_c(\tau\mid u_0)=\prod_{t=1}^N Q_{\mathcal G,c}(z_t^c\mid s_{t-1}^c,u_{t-1})Q_{\Sigma,c}(u_t\mid s_t^c),
\qquad J_N(c)=-\log_2 Q_c+\ell_{\rm syn,N}(c)+n_{\rm erase,N}(c).
$$

$$
\sum_{c'\in\{c\}\cup\mathcal P_c}2^{-\ell(c'\mid c)}\le1,\quad K=\ell+n_{\rm meta},
\quad \Delta=J_N(c)-J_N(c')-[K(c'\mid c)-K(c\mid c)].
$$

**Changed actions** compare [complete continuations](../theory_tree/04_evolution_and_lifecycle/growth_and_proposals/GROWTH_BY_CONTINUATION.md) on one service window, charging [each cost](../theory_tree/01_conservation_and_ledger/budget_and_memory_pool/UNIFIED_LYAPUNOV_MASTER_LEDGER.md) once. Replay supplies no counterfactual outcome. Preserve promised responses and updates. Against a feasible incumbent any edit requires strict certified surplus.

| [C44 mode](../theory_tree/04_evolution_and_lifecycle/growth_and_proposals/JOINT_CONTROL_EXPLORE_GROW_SCHEDULER.md) | Required gates |
|---|---|
| `ACT` | Valid binding, safe horizon ≥ 1, nonnegative benefit after irreversible exposure |
| `PROBE` | Named decision, authorized arms, risk below limit, funded return and failure before deadline |
| `GROW` | Fresh evidence, sample floor, service preserved, serialized reservation, strict surplus |
| `SLEEP` | Positive saving, obligations covered, watchdog and bounded wake |

`best_certified` maximizes net benefit by exact ordering or separated bounds. Keep a feasible incumbent on edit ties. Otherwise break proven ties by `ACT ≻ SLEEP ≻ PROBE ≻ GROW` then identifier. If staying fails a duty, consider feasible repairs only. One writer per output. Release replaced state after its last required read.
