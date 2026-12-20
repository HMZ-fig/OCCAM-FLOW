# From the three axioms to an executable step

This supplement specifies the assumptions used by the [execution contract](../../versions/README.md). It refines the application of [META §2.1](META_THEORY.md#21-three-axioms) and the price test in [T-E2](../04_evolution_and_lifecycle/flow_takeover_tracks/T-E2_full.md).

## Scope

| Source | Obligation | Extra choice in this design |
|---|---|---|
| I | Only the action changes the dynamic world at fixed old world state. Raw receipt $Z_t=Z^+_{t-1}\oplus\psi(S_t)$. | [One live root](FINDINGS.md#single-root-realization). Paid sensing, no simulator labels. |
| II | Both boundary and internal maps are permutations on finite registers. | Protected kernel, finite private tape, integer enclosures. |
| III | Fixed interpreter, local reads, positive delays, feasible edits and conditional codes. | Four scheduling modes, search limits, evidence thresholds. |

Boundary reversibility is a world premise. A finite trace cannot establish it globally. An external simulator needs a specified reversible realization for a literal closed-world claim. Count initial side information, including prior programs. A sealed tape of independent bits suffices for finitely many allocated draws. An exhausted tape grants no new randomized claim. Importing fresh bits changes the cut.

## Reversible execution

Let $x=(M,P^-)$ range over **all** reachable physical inputs, including versions, clock, protected state and coins. Let $g(x)=(M',Z^+,U)$ be the fixed specification before assigning a free $D$-bit dump. Require single-valuedness and the following two tests.

$$
\max_y |g^{-1}(y)|\le 2^D,\qquad
\operatorname{decode}(M',P^+)=
\operatorname{step}(\operatorname{decode}(M,P^-)).
$$

The decoder includes every control bit needed by the logical step. Each graph node still sees only its assigned inputs, old state and due messages. Test the actual selected branch, including fallback and release. All branches together must satisfy the first inequality.

**Proof.** Distinct inputs with equal $g$ need distinct dump words. Numbering each fiber supplies an injection. Pair unused inputs and outputs to extend it to a permutation. This proves existence with unrestricted wiring. Require a priced local realization or inverse circuit before admission. A prescribed dump field reduces the free width. See the [repeated-use condition](FINDINGS.md#reversible-realization-of-a-logical-state) when several physical records decode to one logical state.

**Constructive finite witness.** For $T$ steps, retain an immutable initial seed, clock and the raw prefix $P^-_{1:t}$ in initially clean space. For port width $L=C+A+D$, the prefix and clock cost $TL+\lceil\log_2(T+1)\rceil$ bits in addition to the seed, live records and temporary work. Recompute the previous reachable record using the seed and shorter prefix. Recover the last input from the last slot. This defines one inverse even across program edits. Evaluate the forward rule reversibly by computing, copying the result and undoing scratch. Clear the old record against its replayed copy. The prefix is private to recovery. All these operations must fit the work, layout and storage limits. The witness proves finite realizability given those resources. It supplies no perpetual reset.

**Counterexample.** Four different inputs produce the same $(M',Z^+,U)$. One free dump bit supplies two outputs. Charging two bits of erasure still leaves a collision. Retaining one distinguishing bit that splits the fiber evenly, or providing a second dump bit, restores injectivity for this fiber.

## Where contraction is possible

On a full state space with at least two states, a fixed action $u$ induces a permutation. For any two laws,

$$
\operatorname{TV}((\Upsilon_u)_*P,(\Upsilon_u)_*Q)=\operatorname{TV}(P,Q).
$$

The sum of absolute differences merely changes order. Thus the full kernel has coefficient one. A [C25](../03_world_models_and_compression/imagination_and_empowerment/IMAGINATION_AND_GOAL_DUALITY.md) coefficient below one must be proved for the kernel actually used in the bound, for example a supported stochastic quotient or the approximate model. A quotient must have a well-defined conditional successor law, or include a bound on aliasing. Observational compression alone can leave the coefficient at one.

## Takeover

**Correction to [theory tree §3.1](THEORY_TAKEOVER_TREE.md#31-legal-higher-order-takeover-theorem-t-e2).** The symbol $\varepsilon_{\rm take}$ appears in both a total variation bound and a bit bill. They need distinct quantities. For example, take Bernoulli laws with $p=1/16$, $q=2^{-64}$. Then

$$
\operatorname{TV}(P,Q)<1/16,\qquad
D_{\rm KL}(P\Vert Q)\ge p\log_2(1/q)-h_2(p)>3\ \text{bits}.
$$

Reducing $q$ increases the log loss without exceeding that TV bound. Use three separate gates on the declared domain.

1. **Physical feasibility.** The inverse, decoded update, capacity, work and protected obligations all pass.
2. **Behavior.** With common initialization, support invariance, uniform one-step TV error $\epsilon$ and a valid contraction coefficient $\eta$, the time-$j$ marginal discrepancy obeys $d_0=0$, $d_{j+1}\le\eta d_j+\epsilon$. Require the deployed integer upper bound within tolerance. A full transcript needs its own bound, for example $\min(1,H\epsilon)$ by coupling with uniform conditional error on every common history. A positive log-gain test alone proves neither bound.
3. **Price.** On a common replay require $\widehat{\mathcal J}_N(c)-\widehat{\mathcal J}_N(c')-\kappa>0$ against a feasible incumbent. On changed paths require a positive lower advantage on the same protected service. Subtract the charged edit cost once.

For a fixed service $f_j$ priced in bits with known range $R_j$, the marginal transfer error is bounded by $R_j d_j$. Indeed, subtract the minimum and bound the positive mass of the signed measure by TV. Sum over additive services, including both arms' uncertainty when needed. Charge only uncertainty absent from the measured bill. A terminal bound alone cannot price an entire trajectory.

The additional direct macro, quotient or residual requirement defines a **higher-order** takeover. A cheaper same-scale implementation may pass an ordinary edit. No fourth axiom is required.

## Finite checks

Run `python -I -B versions/checks/check_axioms.py` from the repository root. The [checks](../../versions/checks/check_axioms.py) cover finite witnesses and counterexamples. They leave hardware budgets and the realized world interface to each implementation.

**Combined witness.** A world bit follows $s'=s\oplus u\oplus b_0$ with a rotating six-bit noise register. Set $Z^+=s$ from the previous observation. The root issues six private bits, one per tick. Two prepaid predictors assign $1/2$ and $3/4$ to $s'=s\oplus u$. With a one-bit incremental edit code, equal auxiliary costs and risk $1/4$, 64 of 4,096 assignment/noise pairs select the second predictor. One common follow-up command exercises the selected version. Reconstruction from the shorter prefix recovers all 28,672 preceding records and raw inputs. The two zero return fields are implicit during these seven clean ticks.
