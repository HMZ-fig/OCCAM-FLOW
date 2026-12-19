# OCCAM-FLOW Theory-to-Operator Provenance Map

> **Auto-generated & AST-verified** by [`operator_registry.py`](operator_registry.py) (`python -I -B operator_registry.py --check`, `62` operators · `72` AST-verified symbols · Layer 1 imports `['dataclasses', 'fractions', 'math']`).

This map explicitly separates **exact axiom/theorem operators** from **theory-motivated adaptive probes & developmental induction fields** and **emergent/engineering organ backends**, so every code primitive in `OCCAM-FLOW` traces unambiguously to its mathematical origin.

- **Author:** `XiaontOVO`
- **AI-Assistance Provenance:** `GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations (`research/Meta/META_THEORY.md`, `research/jepa/theory/*.md` — 61 theory documents & 264 finite verification checks); `Gemini 4 Neon (via Antigravity)` assisted in architectural synthesis, Layer 1–3 implementation, cold-verified benchmarks, and manuscript preparation.
- **Machine-Readable Catalog:** [`operator_registry.json`](operator_registry.json)

---

## 1. Layer 1 — Permanently Frozen Axiom Core (`occam_flow/layer1_axiom/axiom_core.py`, `[Axiom-Exact]`)

Pure Python stdlib ONLY (`['dataclasses', 'fractions', 'math']`). `mutable_online = false`. Never edited by online learning or Meta-optimization.

| Operator / Class | Status | Exact Mathematical Law / Equation | Primary Theory Source |
| :--- | :---: | :--- | :--- |
| `FlatBitPool(B_core, D_out)` | `[Axiom-Exact]` | Single untyped finite bit pool (`used_bits <= B_core`) + synchronous reversible outlet (`evict_bits <= D_out`, zero deferred deletion) | Axiom II · `RESERVING_CAPACITY.md` (`1d8e4af`) · `t10` |
| `LedgerJ` (3-Zone Law) | `[Axiom-Exact]` | $J(C;D) = c H(C) + \sum_i w_i H(Y_i \mid C) + a H(C\mid D) + b H(D\mid C)$ $\Rightarrow$ Growth $u > c+a$, Hysteresis $c-b \le u \le c+a$, Apoptosis $u < c-b$, with hierarchical damping $0 < b_{\rm act} \ll b_{\rm topo} < \infty$ | Axiom III · `SHARED_MEMORY.md` (`3e6be94`) · `e1`/`e2`/`g3` |
| `CoFundEscrow` | `[Axiom-Exact]` | $k$-bundle co-growth & Lindahl multi-flow escrow where single-node growth loses while full shared $k$-chain strictly profits | Axiom III · `GROWTH_BY_CONTINUATION.md` (`172a96e`) · `t7`/`h3` |
| `AtomicEdits` (`Refine`, `CoGrow`, `FreezeRetire`, `TakeoverSwap`) | `[Axiom-Exact]` | Four conservation-preserving pool mutations + priced retirement handover ($C_{\rm join} = 1/2$) & direct-to-root DPI endpoint guard | Axioms I–III · `RETIRED.md` · `v1`/`f2`/`g3` |
| `int4_packed_bits` | `[Axiom-Exact]` | Exact symmetric signed `int4` parameter + exponent + header bit billing (zero float32 bit smuggling) | Axiom II · `f4`/`wave40` |

---

## 2. Layer 2A — Write-Locked Statistical & Combinatorial Firewall (`[Theorem-Exact]`)

Structurally immutable to Layer 3 & Meta (`mutable_online = false`, enforced by `assert_redlines_intact` and AST audit).

| Operator / Class | Status | Exact Mathematical Law / Guarantee | Primary Theory Source |
| :--- | :---: | :--- | :--- |
| `solve_ripr` | `[Theorem-Exact]` | Waterfill–Newton convex-hull Reverse Information Projection ($\mathcal{C}_{\rm cert}$ duality, gap $< 10^{-9}$b; exact $B_\lambda = 0$ on Noisy-TV & switching-mirror mixtures) | `CERTIFIED_EMPOWERMENT.md` (`9c016ac`) · `t8` |
| `RestartSupermartingaleR` | `[Theorem-Exact]` | Exact-integer (`UNIT = 2^64`) Ville-safe active incumbent refutation ($0$ float64 ULP drift, $O(\log k)$ shift eviction) | `META_THEORY.md` · `m5`/`t3`/`v06` |
| `DyadicSwitchbackPaidReferee` | `[Theorem-Exact]` | Outward-rounded integer $2^{1/4096}$ (12 `isqrt` steps) + dyadic switchback blocks $L \in \{1,2,4,8,16\}$ with Kraft $\delta_k$ & accountable $\max(Y^{\rm steady}, Y^{\rm full})$ | `PAID.md` · `v2`/`h3` |
| `EightPriceWidthTracker` | `[Theorem-Exact]` | `31–32` B simultaneous 8-price width envelope retaining held-out bounds across shifting carriers | `LOCAL_PRICE.md` · `wave40` |
| `MemoryEditVsPolicyEvaluator` | `[Theorem-Exact]` | Separates memory-edit savings from policy-evaluation accuracy (rejects policy-accurate negative-savings edits) | `QUIET_GRID.md` · `wave40` |
| `EarlyHandbackExposureCap` | `[Theorem-Exact]` | Non-i.i.d. exposure cap ($p_{\rm ref}=7/32, k=3, N_{\rm cap}=24$) bounding false declaration $\le 49/1024$ (`4.54%`) with hard cap $\le 72$ | `FIRST_LOSS.md` · `wave40` |
| `TwoSidedCompressionLossGate` | `[Theorem-Exact]` | Zero-future-sample worst comparison loss $\max_Y[D(X,Y)-D_T(X,Y)] = \max_U \#\{i : X_i \in B_T(U)\}$ & single-sided $\sup_Y[D(X,Y)-D(L,Y)]=D(X,L)$ | `BURST.md` (`f546c757`) · `wave41` |
| `ContinuationAgeGate` | `[Theorem-Exact]` | Zero-prior continuation state retention iff $\exists k\in J, 1\le k-i\le r, a_i+(k-i)<b_k$; exact $N(n)=n+1+\lfloor n^2/4\rfloor$ ($N(126)=4,096=12$b) | `BURST.md` (`f546c757`) · `wave41` |
| `DyadicPhaseRefiner` | `[Theorem-Exact]` | Strict dyadic occupancy-bin refinement ($B \in \{1,2,4,8,16,32,64\}$) ensuring monotone evidence vs non-dyadic boundary regression (`5->6`) | `BURST.md` (`f546c757`) · `wave41` |
| `FixedShareOrganRouter` | `[Theorem-Exact]` | Positive-integer finite-share mixture ($D=J(N-1)$, `22`b for $J=3,N=748$), deterministic switching regret $\le \log_2 J + s\log_2 D + (n-1-s)\log_2\frac{D}{D-J}$ | `ORDERED.md` (`ccd7a972`) · `wave43` |
| `IntervalAbstentionGuard` & `ThreeTermTransferLossAuditor` | `[Theorem-Exact]` | Minimal retraction $E=(O^+\cap\downarrow N)\uplus(O^-\cap\uparrow P)$, unseen free-interval abstention $[f_-(z), f_+(z)]$, exact 3-term loss $(D-D_L)+(D_L-D_{L,O})+(D_{L,O}-\Delta)$, Myhill–Nerode live bits | `REVISION.md` (`639d9885`) · `wave43` |
| `MemoryValueRegretGate` | `[Theorem-Exact]` | Exact non-regression memory value $V(h,b)-V(h)$ on intersected $A_h$, exact $\mathbb{Q}$-saddle minimax regret separating missing past memory from within-past future conflict (`3.36 -> 0.80`), & probe TV lower bound $L_{\rm probe} \ge \frac{ab}{a+b}(1-\operatorname{TV}(P,Q))$ | `CARRIAGE.md` (`74b27a69`) · `wave44` |
| `TwoDeadlineDeferralGate` | `[Theorem-Exact]` | Exact two-deadline contingent deferral deficit $\rho = \min_a \max_z \min_b \max_{w:Z(a,w)=z} D_w(a,b)$, deadline obstruction $E_w(a)+\max_b L_w(a,b) < B_w$, & raw-pair vs ratio-collapse `(00,11)` diagnostic | `DEFERRAL.md` (`160f12cc..8abf5c3b`) · `wave44` |
| `ExpiredCalibrationTicket` | `[Theorem-Exact]` | Premise-preserving 1-use non-renewable post-refutation calibration ticket: permits retired scalar once iff duration ratio $(1+i)(1+v)=(1+j)(1+u)$ agrees with fresh reading, then unconditionally expires | `DEFERRAL.md` (`8c985751`) · `wave44` |
| `FactoredRefutationTicketGate` | `[Theorem-Exact]` | Exact factored-premise refutation gate enforcing $q_{\rm flip} < q_{\rm ticket}^* = \mathrm{LR}_C/(1+\mathrm{LR}_C)$ and $q_{\rm flip}^*(\beta)=\frac{k_s}{2(k_s+\beta(T-k_s))}$ before permitting 1-use partial retention | `INDUCTION_AND_PARTIAL_REFUTE.md` (Theorem B) · `DEFERRAL.md` |
| `ClosedLoopTelescopingGuard` | `[Theorem-Exact]` | Exact $k$-step closed-loop TV telescoping bound $\sum_{t=1}^k \mathbb{E}[\mathrm{TV}(F_{1,t}, F_{2,t})]$ + off-cone permission-cliff excursion guard blocking unsafe organ substitution | `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 1) · `C04`/`C19` |
| `ThreeConditionCutAuditor` | `[Theorem-Exact]` | Pure port-count 3-term factorization excess log-loss $I(U_1;Y_2\mid U_2)+I(U_2;Y_1\mid U_1)+I(Y_1;Y_2\mid U_1,U_2)$ and exact minimum cut bandwidth $B_{12}$ before horizontal world decomposition | `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 2) |
| `ImaginationHorizonGuard` | `[Theorem-Exact]` | Exact Dobrushin contraction tube $\varepsilon\Phi_\eta(k)$, support-gated stopping horizon $k^*(\varepsilon,\eta,\tilde\Delta)$ (`0` immediately off-support), and Empowerment-vs-Goal Lagrangian $\mathcal{F}(s;\mu_G)$ with damped collapse/recovery hysteresis | `IMAGINATION_AND_GOAL_DUALITY.md` (`C25`) |
| `IrreversibilityBarrierGate` | `[Theorem-Exact]` | Exact `Fraction` Irreversibility Risk Fee $\Phi_{\rm irrev}$ / bath-exhaustion option value gate blocking greedy trap entry ($\Delta g_1 < \Phi_{\rm irrev}$) + `C08` EarlyHandback trap-risk bound $P_{\rm trap}^{\rm cap}(N_{\rm cap})$ | `CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`) · `FIRST_LOSS.md` · `CARRIAGE.md` |
| `ComputeAwarePriceLedger` | `[Theorem-Exact]` | Exact `Fraction` unified time-space `LedgerJ` consolidation/eviction frequency thresholds ($f_{\rm compile}^* > f_{\rm evict}^*$, damped hysteresis) + hard-deadline mandatory caching override | `COMPUTE_BOUNDED_LEDGER.md` (`C27`) · `CAUSAL_RATE_DISTORTION.md` |
| `AdversarialProtocolGuard` | `[Theorem-Exact]` | Exact max-divergence coin-leakage supermartingale deflator $\Lambda_t=2^{D_\infty}$ preserving Ville soundness against adaptive opponents + 5-phase multi-agent protocol classifier (`T18` / `C23`) | `MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`) · `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` |
| `MinimalKernelInvariantChecker` | `[Theorem-Exact]` | Exact 5-clause tick attestation of Minimal Immutable Kernel $\mathcal{K}_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ catching 100% of self-modification wireheading while permitting full Meta-layer apoptosis | `MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`) |
| `SinglePathSelfEditFirewall` | `[Theorem-Exact]` | Single-path off-policy $(Z\pm B)$ bracket + Hoeffding $h_n$, consistent $2^J-2=6$-symbol Founder/Parent/Child lottery coder ($\widehat Z_{01}+\widehat Z_{12}=\widehat Z_{02}$), and founder-anchored drift telescope blocking 3-program edit cycles | `INTERVENTION.md` (Codex 61/61 Audit Top-6) |
| `LawPersistenceAndResidualFloorGuard` | `[Theorem-Exact]` | 1-transient-bit law-persistence vs new-law Ville supermartingale ($P_{\rm old}=\frac{1-1/K}{2}$, drift-safe $\beta$) & challenger-free self-exposed remaining-error floor $s_*$ ($\ge (s_*-u)/2$ recoverable error) | `LAW_PERSISTENCE.md` (Codex 61/61 Audit Top-6) |
| `SharedTrajectoryPartitionPricer` | `[Theorem-Exact]` | Simultaneous $K$-policy single-trajectory partition-cell estimator $\hat d_{ij}=\frac{y_S}{q_S}(\mathbf{1}_{i\in S}-\mathbf{1}_{j\in S})$ with exact Rao-Blackwell pooled-ticket variance saving $K^2\sum(m_S-1)y_S^2$ & $\sqrt{m(K-m)}$ minimax split | `SHARED_TRAJECTORY.md` (Codex 61/61 Audit Top-6) |
| `CutMemoryAndChannelMergeGate` | `[Theorem-Exact]` | Cross-cut memory impossibility bound ($\sup_\pi v_\pi\le\min(1,3/2-r)$, $I(H;V\mid C,X)\ge 1-h_2(1/2+\Delta)$) before growing `RecurrentLatentOrgan` + exact channel-merge empowerment loss $I(B;H\mid Y,M)$ catching opposite-channel `1 -> 0`b collapse | `PROBE.md` (Codex 61/61 Audit Top-6) |

---

## 3. Layer 2B — Self-Adaptive Probes & Developmental Induction Fields (`[Adaptive Realization]`)

Safe online calibration & pure information-theoretic morphogen induction surfaces (`mutable_online = true`). They break symmetry and propose candidates, and **NEVER** weaken Layer 2A red-lines.

| Operator / Class | Status | Role & Theoretical Motivation | Primary Sources |
| :--- | :---: | :--- | :--- |
| `PrimalDualAccuracyPressure` | `[Adaptive Realization]` | Dual multiplier $w_i^{(t+1)}=\mathrm{clip}(w_i^{(t)}+\eta_w\cdot\mathrm{deadband}(e_t-\epsilon_{\rm target},\delta_{\rm hyst}), w_{\min}, w_{\max})$ operationalizing external pressure & price sweep; strictly requires multi-step $d_H(Y)$ | `CERTIFIED_EMPOWERMENT.md`, `SHARED_MEMORY.md`, `PERMISSION.md` · `wave43` |
| `HorizonDemandSpectrum` | `[Adaptive Realization]` | Morphogen Field 1: dyadic multi-horizon primal-dual demand spectrum $H \in \{1,4,16,64\}$ breaking single-horizon symmetry to induce fast reflex, mid dynamics, and slow memory niches (`3/3` niches, `17.5x` lower MSE) | `GROWTH_BY_CONTINUATION.md`, `SHARED_MEMORY.md`, `CARRIAGE.md` · `w44c` |
| `DampingSpectrumPool` | `[Adaptive Realization]` | Morphogen Field 2: unified geometric damping spectrum $b_{\rm fast} \ll b_{\rm mid} \ll b_{\rm slow}$ eliminating hardcoded State/Parameter walls via Layer 1 `LedgerJ` 3-zone routing | `SHARED_MEMORY.md` (`3e6be94`) · `w44c` |
| `ResidualNicheExcluder` | `[Adaptive Realization]` | Morphogen Field 3: orthogonal residual $D_{\rm res} = Y - \hat{Y}_{\rm frozen}$ targeting + Layer 2A `solve_ripr` decoy immunity (`0.0%` vs `83.3%` without RIPr) + $\Delta R^2_{\rm orth}$ niche exclusion | `GROWTH_BY_CONTINUATION.md`, `CERTIFIED_EMPOWERMENT.md` · `w44c` |
| `ActionGroupSwitchbackInducer` | `[Adaptive Realization]` | Morphogen Field 4: isolated action-group antipodal switchback empowerment + Layer 1 `CoFundEscrow` macro-organ bundling (`4.00/6` vs `2.17/6` certified 6-DoF `cheetah/run` actuators, `0` decoy leaks) | `CERTIFIED_EMPOWERMENT.md`, `GROWTH_BY_CONTINUATION.md` · `w44c` |
| `PairedInteractionEscrowProber` | `[Adaptive Realization]` | Regime-aware prober enforcing Theorem A phase boundaries ($f^*(D)=\Delta_D/(1+\Delta_D)$, $\gamma_0 \gtrless 1$) and escalating to Layer 1 `CoFundEscrow` paired interaction probing on marginal 0-bit signed-XOR residuals | `INDUCTION_AND_PARTIAL_REFUTE.md` (Theorem A) · `CERTIFIED_EMPOWERMENT.md` |
| `CausalRateDistortionSelector` | `[Adaptive Realization]` | Single-knob ($\lambda = c/w$) port-observable rate-distortion selector unifying vertical resolution refinement, horizontal world factorization ($\Delta I/(\Delta H + \Delta B_{\rm cut})$), and damped $(a,b)$ compression via exact $G$-cancellation | `CAUSAL_RATE_DISTORTION.md` (`C24`), `SHARED_MEMORY.md`, `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` |
| `LearnableNoiseScaleGainMeter` | `[Adaptive Realization]` | Learnable heteroscedastic log-variance $\log\sigma_i^2$ converting continuous neural residuals into `META_THEORY §1` calibrated bits $\Delta I_i = (e_{\rm old}^2-e_{\rm new}^2)/(2\sigma_i^2\ln 2)$ across `100×` sensor scale gaps | `META_THEORY.md` (§1), `CAUSAL_RATE_DISTORTION.md` (`C24`) |
| `SoftCutAdjacencyBridge` | `[Adaptive Realization]` | Differentiable soft inter-organ coupling gate $G_{ij}=\sigma(\theta_{ij}/\tau)$ with $\lambda\|G\|_1$ cut-bandwidth penalty recovering sparse world-decomposition graphs, snapped for post-hoc Layer 2A `ThreeConditionCutAuditor` verification | `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 2), `CAUSAL_RATE_DISTORTION.md` |
| `LearnableDampingPriceController` | `[Adaptive Realization]` | Online self-learned bit price $\lambda_t = c/w_t$ and continuous per-organ damping $b_k \in [b_{\min}, b_{\max}]$ learned purely from reuse persistence (eliminating manual State/Parameter tier assignment) | `SHARED_MEMORY.md`, `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 3) |
| `MixtureBitGainMeter` | `[Adaptive Realization]` | Differentiable PyTorch $M$-component Gaussian-Mixture NLL with DPI-safe Log-Sum-Exp bit-gain $\mathcal{L}_{\rm LSE} \le I(Y;W) \le H(W)$ (curing single-Gaussian `0`-bit under-count & `3.98x` over-count) + prospective Bayes-MAP finite port symbolizer | `CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`) |
| `SparseGroupInteractionProber` | `[Adaptive Realization]` | Sparse $k\ge 3$ interaction discovery via Hwang Generalized Binary Splitting (`<=11` vs `559` at $D=16$, `50.8x`) + exact non-adaptive BCH `[15,5,7]` 10-probe `GF(2^4)` decoder (`45.4x`) + randomized antipodal switchback | `SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`) |
| `ActiveCarrierBinder` | `[Adaptive Realization]` | Active bit-plane switchback identifying signed channel permutations $\alpha_M \in B_d$ in $1+\lceil\log_2 d\rceil$ ticks (`4` ticks for $B_8$ out of `10.3M` maps) + Stage-0/Stage-1 Paid Abort-to-Cold-Start Gate preventing negative transfer | `SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`) |
| `AdaptiveHistoryRankAndFusionCertifier` | `[Adaptive Realization]` | Non-IID adaptive residual-history SVD rank certificate ($\|\widehat C-C_*\|_{\rm op}\le\eta(\sqrt{km}+\sqrt{kd}\|L\|_{\rm op})$), 3-way midpoint nonlinear fusion bound, and marginal-preserving higher-order coupling supermartingale | `JOINT_PROPOSALS.md` (Codex 61/61 Audit Top-6) |
| `ConvexHullPhantomSynthesizer` | `[Adaptive Realization]` | Active convex-hull probe synthesizer $P_\pm=aC\pm D$ provably silent on ALL convex running-maximum optical phantoms + exact 1-Lipschitz leakage auditor $\max_{b\in B}\mathrm{dist}(b,\mathrm{conv}A)$ & actuator-saturation violation flag | `SYNTHESIS.md` (Codex 61/61 Audit Top-6) |
| `AutoMacroStepCalibrator` & `LocalSNRNormalizer` | `[Adaptive Realization]` | Cures 1-step full-frame MSE dilution (`dmc_cartpole` `bits=0` wall) via multi-step horizon $k$ and local-variance SNR normalization | `wave40` · `wave42/p2` |
| `OnlineMADPremiseGate` | `[Adaptive Realization]` | Adaptive median-absolute-deviation calibration curing fixed-threshold jitter collapse while preserving obstruction premise gating (`COMPOSE.md`) | `COMPOSE.md` · `h1`/`wave40` |
| `PolarMomentumGuard` | `[Adaptive Realization]` | $O(2)$ unsigned-cosine + signed Page-CUSUM 180° flip detector + 1-tick null-hold momentum check (`h2`) | `POLARITY.md` · `h2`/`wave40` |
| `PowerOptimalFlagSelector` | `[Adaptive Realization]` | Finite-cohort exact power optimization over candidate flags (beats naive max-separation; preserves stratified context) | `AVERTED.md` · `wave40` |

---

## 4. Layer 3 — Purely Emergent Organs & Empirical Backends (`[Emergent Backend]`)

Grown strictly from 0 neurons / 0 payload bits inside Layers 1–2; all implementations below are concrete empirical instantiations (NOT universal axioms):

| Operator / Class | Status | Empirical Role & Scope | Source Module |
| :--- | :---: | :--- | :--- |
| `Int4QuantizedDynamics` & `EmergentWorldOrgan` | `[Emergent Backend]` | Contrast-split sensory topology from scalar root $W^{(0)}$, frozen `8b` reflexes, on-demand `int4` dynamics + preserved $D_{\rm res}$ | `wave40` (`occam_flow/layer3_organs/emergent_organs.py`) |
| `OrganCapsule` (Tier 0 `8b` / Tier 1 RLS->`int4` / Tier 2 local-BP->`int4` freeze) | `[Emergent Backend]` | 5-layer portable organ contour (port signature, thin gauge, exact bit bill, attached R-guard, frozen int4 weights + residual hook) | `wave41` (`occam_flow/layer3_organs/organ_sdk/organ_spec.py`) |
| `OrganBank` & `OrganRuntime` | `[Emergent Backend]` | Bind-before-grow cross-scene transfer bank with thin gauge fitting, zero-forgetting $D_{\rm res}$ patch, and `R`-refuted peel-back | `wave41` (`occam_flow/layer3_organs/organ_sdk/organ_bank.py`) |
| `PersistentOrganCurriculumBank` | `[Emergent Backend]` | Cross-episode persistent frozen organ bank strictly billed inside Layer 1 `FlatBitPool` (eliminates per-episode amnesia with `0.0` core drift; `3.84x` `cheetah/run` Ep 1..4 return over amnesia baseline) | `w44c` (`occam_flow/layer2b_induction/developmental_induction.py`) |
| `MultiScaleGrowingNeuralOrgan` | `[Emergent Backend]` | Dynamic depth+width PyTorch residual block growth from `0` neurons up to `B_core` under primal-dual accuracy pressure | `wave43` (`benchmarks/primal_dual_scaling/primal_dual_scaler.py`) |
| `OccamUnifiedPushTAgent` (`441` lines) | `[Emergent Backend]` | Compact readable unified engine for unmodified official `gym_pusht/PushT-v0` A/B proof (zero-GT AST audited) | `wave42/p1` (`benchmarks/official_gym_pusht/`) |
| `OccamDMCAgent` & `OccamVisualFirewall` (`445` lines) | `[Emergent Backend]` | Compact readable unified engine for unmodified official `dm_control` MuJoCo closed-loop A/B proof (zero-`qpos/qvel` AST audited) | `wave42/p2` (`benchmarks/official_dmc_mujoco/`) |
| `SoftRefutationBank` (`FixedShareOrganRouter` + Laplace L2 Warm Prior) | `[Emergent Backend]` | Post-refutation 3-candidate bank (`W_pre`, Laplace-shrunk `W_shrunk`, zero-prior `W_fast`) routed in exact `Fraction` `FixedShareOrganRouter` (`19`b); cures `R4` gravity-shift (`242.1 vs 222.1`, $p=0.0391$) while keeping `128.7×` `R2` & `53.0×` `R3` wins (`54/54` zero regret viol) | `ORDERED.md`, `DEFERRAL.md` · `wave44/w44a` |
| `RecurrentLatentOrgan` & `LatentBeliefGRU` & `OccamW44Agent` | `[Emergent Backend]` | Compact frozen `int4` `GRUCell(11,6)` (`1,864`b inside Layer 1 `FlatBitPool`) gated by `solve_ripr + R + ContinuationAgeGate + IntervalAbstentionGuard`; `1.90×` blackout MSE cut on `cartpole` ($p=0.0024$), `117.9×` vs NoRIPr on `reacher`, `0/8` false GRU on uncontrollable control | `BURST.md`, `REVISION.md` · `wave44/w44a` |
| `OccamWorldModelV5` (Unified Closed-Loop Prototype) | `[Emergent Backend]` | Unified closed-loop world model welding live `occam_flow/` (`FlatBitPool`, `LedgerJ`, `ImaginationHorizonGuard`, `IrreversibilityBarrierGate`, `MixtureBitGainMeter`, `ActiveCarrierBinder`) + `TDLambdaValueCritic` + `BilledEpisodicMemory` (`0` overflows across all 4 multi-seed ablations) | `IMAGINATION_AND_GOAL_DUALITY.md` (`C25`), `CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`), `SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`) |
| `TDLambdaValueCritic` | `[Emergent Backend]` | `FlatBitPool`-billed expectile-weighted backward TD($\lambda$) terminal value head bootstrapped at the `ImaginationHorizonGuard` frontier $k^*$ (cures `H=6` short-MPPI blindness on 30-step sparse goal: `87.5%` vs `0.0%` success) | `IMAGINATION_AND_GOAL_DUALITY.md` (`C25`) |
| `BilledEpisodicMemory` | `[Emergent Backend]` | `FlatBitPool`-billed salience-biased key-value attention episodic memory with synchronous Layer 1 `LedgerJ` 3-zone Growth/Hysteresis/Apoptosis eviction (`100.0%` `144/144` vs `52.8%` chance on 40-step delayed-cue POMDP) | `SHARED_MEMORY.md` (`C14`), `OBJECT_SLOT_EMERGENCE.md` (`C31`) |
