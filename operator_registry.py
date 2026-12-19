"""Unified Theory-to-Operator Registry & AST/Link Provenance Auditor for OCCAM-FLOW.

Pure Python stdlib ONLY. Single source of truth for:
  - `operator_registry.json` (machine-readable Layer 1-3 operator catalog)
  - `THEORY_TO_OPERATOR_MAP.md` (auto-generated human-readable provenance table)

Audits simultaneously:
  1. Layer 1 `axiom_core.py` imports strictly subset of {'__future__', 'dataclasses', 'fractions', 'math'}.
  2. Every L1_Axiom & L2A_Theorem entry enforces `mutable_online == False`.
  3. Every registered symbol actually exists as a top-level class/function in its declared .py file.
  4. When running in the unified repo (`main`), every cited Codex theory .md file under
     `research/Meta/` or `research/jepa/theory/` actually exists on disk (0 broken theory links).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path

L1_ALLOWED_IMPORTS = frozenset({"__future__", "dataclasses", "fractions", "math"})
VALID_LAYERS = ("L1_Axiom", "L2A_Theorem", "L2B_Adaptive", "L3_Emergent")


@dataclass(frozen=True)
class OperatorEntry:
    op_id: str
    layer: str
    status: str
    symbol: str
    display_name: str
    main_path: str
    oss_path: str
    mutable_online: bool
    law_or_role: str
    theory_source: str
    theory_files: tuple[str, ...] = ()
    extra_symbols: tuple[str, ...] = ()


OPERATOR_REGISTRY: tuple[OperatorEntry, ...] = (
    # --- Layer 1: Permanently Frozen Axiom Core ---
    OperatorEntry(
        "L1.flat_bit_pool", "L1_Axiom", "[Axiom-Exact]", "FlatBitPool",
        "`FlatBitPool(B_core, D_out)`",
        "occam_flow/layer1_axiom/axiom_core.py", "occam_v3/axiom_core.py", False,
        "Single untyped finite bit pool (`used_bits <= B_core`) + synchronous reversible outlet (`evict_bits <= D_out`, zero deferred deletion)",
        "Axiom II · `RESERVING_CAPACITY.md` (`1d8e4af`) · `t10`",
        theory_files=("research/jepa/theory/RESERVING_CAPACITY.md",),
    ),
    OperatorEntry(
        "L1.ledger_j", "L1_Axiom", "[Axiom-Exact]", "LedgerJ",
        "`LedgerJ` (3-Zone Law)",
        "occam_flow/layer1_axiom/axiom_core.py", "occam_v3/axiom_core.py", False,
        r"$J(C;D) = c H(C) + \sum_i w_i H(Y_i \mid C) + a H(C\mid D) + b H(D\mid C)$ $\Rightarrow$ Growth $u > c+a$, Hysteresis $c-b \le u \le c+a$, Apoptosis $u < c-b$, with hierarchical damping $0 < b_{\rm act} \ll b_{\rm topo} < \infty$",
        "Axiom III · `SHARED_MEMORY.md` (`3e6be94`) · `e1`/`e2`/`g3`",
        theory_files=("research/jepa/theory/SHARED_MEMORY.md",),
    ),
    OperatorEntry(
        "L1.cofund_escrow", "L1_Axiom", "[Axiom-Exact]", "CoFundEscrow",
        "`CoFundEscrow`",
        "occam_flow/layer1_axiom/axiom_core.py", "occam_v3/axiom_core.py", False,
        r"$k$-bundle co-growth & Lindahl multi-flow escrow where single-node growth loses while full shared $k$-chain strictly profits",
        "Axiom III · `GROWTH_BY_CONTINUATION.md` (`172a96e`) · `t7`/`h3`",
        theory_files=("research/jepa/theory/GROWTH_BY_CONTINUATION.md",),
    ),
    OperatorEntry(
        "L1.atomic_edits", "L1_Axiom", "[Axiom-Exact]", "AtomicEdits",
        "`AtomicEdits` (`Refine`, `CoGrow`, `FreezeRetire`, `TakeoverSwap`)",
        "occam_flow/layer1_axiom/axiom_core.py", "occam_v3/axiom_core.py", False,
        r"Four conservation-preserving pool mutations + priced retirement handover ($C_{\rm join} = 1/2$) & direct-to-root DPI endpoint guard",
        "Axioms I–III · `RETIRED.md` · `v1`/`f2`/`g3`",
        theory_files=("research/jepa/theory/RETIRED.md",),
    ),
    OperatorEntry(
        "L1.int4_packed_bits", "L1_Axiom", "[Axiom-Exact]", "int4_packed_bits",
        "`int4_packed_bits`",
        "occam_flow/layer1_axiom/axiom_core.py", "occam_v3/axiom_core.py", False,
        "Exact symmetric signed `int4` parameter + exponent + header bit billing (zero float32 bit smuggling)",
        "Axiom II · `f4`/`wave40`",
        theory_files=("research/Meta/META_THEORY.md",),
    ),
    # --- Layer 2A: Write-Locked Statistical & Combinatorial Firewall ---
    OperatorEntry(
        "L2A.solve_ripr", "L2A_Theorem", "[Theorem-Exact]", "solve_ripr",
        "`solve_ripr`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        r"Waterfill–Newton convex-hull Reverse Information Projection ($\mathcal{C}_{\rm cert}$ duality, gap $< 10^{-9}$b; exact $B_\lambda = 0$ on Noisy-TV & switching-mirror mixtures)",
        "`CERTIFIED_EMPOWERMENT.md` (`9c016ac`) · `t8`",
        theory_files=("research/jepa/theory/CERTIFIED_EMPOWERMENT.md",),
    ),
    OperatorEntry(
        "L2A.restart_supermartingale", "L2A_Theorem", "[Theorem-Exact]", "RestartSupermartingaleR",
        "`RestartSupermartingaleR`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        r"Exact-integer (`UNIT = 2^64`) Ville-safe active incumbent refutation ($0$ float64 ULP drift, $O(\log k)$ shift eviction)",
        "`META_THEORY.md` · `m5`/`t3`/`v06`",
        theory_files=("research/Meta/META_THEORY.md",),
    ),
    OperatorEntry(
        "L2A.dyadic_paid_referee", "L2A_Theorem", "[Theorem-Exact]", "DyadicSwitchbackPaidReferee",
        "`DyadicSwitchbackPaidReferee`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        r"Outward-rounded integer $2^{1/4096}$ (12 `isqrt` steps) + dyadic switchback blocks $L \in \{1,2,4,8,16\}$ with Kraft $\delta_k$ & accountable $\max(Y^{\rm steady}, Y^{\rm full})$",
        "`PAID.md` · `v2`/`h3`",
        theory_files=("research/jepa/theory/PAID.md",),
    ),
    OperatorEntry(
        "L2A.eight_price_width", "L2A_Theorem", "[Theorem-Exact]", "EightPriceWidthTracker",
        "`EightPriceWidthTracker`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        "`31–32` B simultaneous 8-price width envelope retaining held-out bounds across shifting carriers",
        "`LOCAL_PRICE.md` · `wave40`",
        theory_files=("research/jepa/results/pb_gcfa/online/LOCAL_PRICE.md", "research/jepa/theory/CONTINUATION_PRICE.md"),
    ),
    OperatorEntry(
        "L2A.memory_edit_vs_policy", "L2A_Theorem", "[Theorem-Exact]", "MemoryEditVsPolicyEvaluator",
        "`MemoryEditVsPolicyEvaluator`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        "Separates memory-edit savings from policy-evaluation accuracy (rejects policy-accurate negative-savings edits)",
        "`QUIET_GRID.md` · `wave40`",
        theory_files=("research/jepa/theory/QUIET_GRID.md",),
    ),
    OperatorEntry(
        "L2A.early_handback_cap", "L2A_Theorem", "[Theorem-Exact]", "EarlyHandbackExposureCap",
        "`EarlyHandbackExposureCap`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", False,
        r"Non-i.i.d. exposure cap ($p_{\rm ref}=7/32, k=3, N_{\rm cap}=24$) bounding false declaration $\le 49/1024$ (`4.54%`) with hard cap $\le 72$",
        "`FIRST_LOSS.md` · `wave40`",
        theory_files=("research/jepa/theory/FIRST_LOSS.md",),
    ),
    OperatorEntry(
        "L2A.two_sided_compression_loss", "L2A_Theorem", "[Theorem-Exact]", "TwoSidedCompressionLossGate",
        "`TwoSidedCompressionLossGate`",
        "occam_flow/layer2a_firewall/burst_gates.py", "organ_sdk/burst_gates.py", False,
        r"Zero-future-sample worst comparison loss $\max_Y[D(X,Y)-D_T(X,Y)] = \max_U \#\{i : X_i \in B_T(U)\}$ & single-sided $\sup_Y[D(X,Y)-D(L,Y)]=D(X,L)$",
        "`BURST.md` (`f546c757`) · `wave41`",
        theory_files=("research/jepa/theory/BURST.md",),
    ),
    OperatorEntry(
        "L2A.continuation_age_gate", "L2A_Theorem", "[Theorem-Exact]", "ContinuationAgeGate",
        "`ContinuationAgeGate`",
        "occam_flow/layer2a_firewall/burst_gates.py", "organ_sdk/burst_gates.py", False,
        r"Zero-prior continuation state retention iff $\exists k\in J, 1\le k-i\le r, a_i+(k-i)<b_k$; exact $N(n)=n+1+\lfloor n^2/4\rfloor$ ($N(126)=4,096=12$b)",
        "`BURST.md` (`f546c757`) · `wave41`",
        theory_files=("research/jepa/theory/BURST.md",),
    ),
    OperatorEntry(
        "L2A.dyadic_phase_refiner", "L2A_Theorem", "[Theorem-Exact]", "DyadicPhaseRefiner",
        "`DyadicPhaseRefiner`",
        "occam_flow/layer2a_firewall/burst_gates.py", "organ_sdk/burst_gates.py", False,
        r"Strict dyadic occupancy-bin refinement ($B \in \{1,2,4,8,16,32,64\}$) ensuring monotone evidence vs non-dyadic boundary regression (`5->6`)",
        "`BURST.md` (`f546c757`) · `wave41`",
        theory_files=("research/jepa/theory/BURST.md",),
    ),
    OperatorEntry(
        "L2A.fixed_share_router", "L2A_Theorem", "[Theorem-Exact]", "FixedShareOrganRouter",
        "`FixedShareOrganRouter`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "benchmarks/primal_dual_scaling/primal_dual_scaler.py", False,
        r"Positive-integer finite-share mixture ($D=J(N-1)$, `22`b for $J=3,N=748$), deterministic switching regret $\le \log_2 J + s\log_2 D + (n-1-s)\log_2\frac{D}{D-J}$",
        "`ORDERED.md` (`ccd7a972`) · `wave43`",
        theory_files=("research/jepa/theory/ORDERED.md",),
    ),
    OperatorEntry(
        "L2A.interval_abstention_guard", "L2A_Theorem", "[Theorem-Exact]", "IntervalAbstentionGuard",
        "`IntervalAbstentionGuard` & `ThreeTermTransferLossAuditor`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "benchmarks/primal_dual_scaling/primal_dual_scaler.py", False,
        r"Minimal retraction $E=(O^+\cap\downarrow N)\uplus(O^-\cap\uparrow P)$, unseen free-interval abstention $[f_-(z), f_+(z)]$, exact 3-term loss $(D-D_L)+(D_L-D_{L,O})+(D_{L,O}-\Delta)$, Myhill–Nerode live bits",
        "`REVISION.md` (`639d9885`) · `wave43`",
        theory_files=("research/jepa/theory/REVISION.md",),
        extra_symbols=("ThreeTermTransferLossAuditor",),
    ),
    OperatorEntry(
        "L2A.memory_value_regret", "L2A_Theorem", "[Theorem-Exact]", "MemoryValueRegretGate",
        "`MemoryValueRegretGate`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Exact non-regression memory value $V(h,b)-V(h)$ on intersected $A_h$, exact $\mathbb{Q}$-saddle minimax regret separating missing past memory from within-past future conflict (`3.36 -> 0.80`), & probe TV lower bound $L_{\rm probe} \ge \frac{ab}{a+b}(1-\operatorname{TV}(P,Q))$",
        "`CARRIAGE.md` (`74b27a69`) · `wave44`",
        theory_files=("research/jepa/theory/CARRIAGE.md",),
    ),
    OperatorEntry(
        "L2A.two_deadline_deferral", "L2A_Theorem", "[Theorem-Exact]", "TwoDeadlineDeferralGate",
        "`TwoDeadlineDeferralGate`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Exact two-deadline contingent deferral deficit $\rho = \min_a \max_z \min_b \max_{w:Z(a,w)=z} D_w(a,b)$, deadline obstruction $E_w(a)+\max_b L_w(a,b) < B_w$, & raw-pair vs ratio-collapse `(00,11)` diagnostic",
        "`DEFERRAL.md` (`160f12cc..8abf5c3b`) · `wave44`",
        theory_files=("research/jepa/theory/DEFERRAL.md",),
    ),
    OperatorEntry(
        "L2A.expired_calibration_ticket", "L2A_Theorem", "[Theorem-Exact]", "ExpiredCalibrationTicket",
        "`ExpiredCalibrationTicket`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Premise-preserving 1-use non-renewable post-refutation calibration ticket: permits retired scalar once iff duration ratio $(1+i)(1+v)=(1+j)(1+u)$ agrees with fresh reading, then unconditionally expires",
        "`DEFERRAL.md` (`8c985751`) · `wave44`",
        theory_files=("research/jepa/theory/DEFERRAL.md",),
    ),
    OperatorEntry(
        "L2A.factored_refutation_ticket", "L2A_Theorem", "[Theorem-Exact]", "FactoredRefutationTicketGate",
        "`FactoredRefutationTicketGate`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Exact factored-premise refutation gate enforcing $q_{\rm flip} < q_{\rm ticket}^* = \mathrm{LR}_C/(1+\mathrm{LR}_C)$ and $q_{\rm flip}^*(\beta)=\frac{k_s}{2(k_s+\beta(T-k_s))}$ before permitting 1-use partial retention",
        "`INDUCTION_AND_PARTIAL_REFUTE.md` (Theorem B) · `DEFERRAL.md`",
        theory_files=("research/jepa/theory/INDUCTION_AND_PARTIAL_REFUTE.md", "research/jepa/theory/DEFERRAL.md"),
    ),
    OperatorEntry(
        "L2A.closed_loop_telescoping_guard", "L2A_Theorem", "[Theorem-Exact]", "ClosedLoopTelescopingGuard",
        "`ClosedLoopTelescopingGuard`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Exact $k$-step closed-loop TV telescoping bound $\sum_{t=1}^k \mathbb{E}[\mathrm{TV}(F_{1,t}, F_{2,t})]$ + off-cone permission-cliff excursion guard blocking unsafe organ substitution",
        "`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 1) · `C04`/`C19`",
        theory_files=("research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md", "research/jepa/theory/LAW_BINDING_AUTHORITY.md"),
    ),
    OperatorEntry(
        "L2A.three_condition_cut_auditor", "L2A_Theorem", "[Theorem-Exact]", "ThreeConditionCutAuditor",
        "`ThreeConditionCutAuditor`",
        "occam_flow/layer2a_firewall/carriage_deferral.py", "occam_v3/carriage_deferral_gates.py", False,
        r"Pure port-count 3-term factorization excess log-loss $I(U_1;Y_2\mid U_2)+I(U_2;Y_1\mid U_1)+I(Y_1;Y_2\mid U_1,U_2)$ and exact minimum cut bandwidth $B_{12}$ before horizontal world decomposition",
        "`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 2)",
        theory_files=("research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md", "research/jepa/theory/BEHAVIORAL_RESOLUTION.md"),
    ),
    OperatorEntry(
        "L2A.imagination_horizon_guard", "L2A_Theorem", "[Theorem-Exact]", "ImaginationHorizonGuard",
        "`ImaginationHorizonGuard`",
        "occam_flow/layer2a_firewall/frontier_guards.py", "occam_v3/frontier_guards.py", False,
        r"Exact Dobrushin contraction tube $\varepsilon\Phi_\eta(k)$, support-gated stopping horizon $k^*(\varepsilon,\eta,\tilde\Delta)$ (`0` immediately off-support), and Empowerment-vs-Goal Lagrangian $\mathcal{F}(s;\mu_G)$ with damped collapse/recovery hysteresis",
        "`IMAGINATION_AND_GOAL_DUALITY.md` (`C25`)",
        theory_files=("research/jepa/theory/IMAGINATION_AND_GOAL_DUALITY.md", "research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md"),
    ),
    OperatorEntry(
        "L2A.irreversibility_barrier_gate", "L2A_Theorem", "[Theorem-Exact]", "IrreversibilityBarrierGate",
        "`IrreversibilityBarrierGate`",
        "occam_flow/layer2a_firewall/frontier_guards.py", "occam_v3/frontier_guards.py", False,
        r"Exact `Fraction` Irreversibility Risk Fee $\Phi_{\rm irrev}$ / bath-exhaustion option value gate blocking greedy trap entry ($\Delta g_1 < \Phi_{\rm irrev}$) + `C08` EarlyHandback trap-risk bound $P_{\rm trap}^{\rm cap}(N_{\rm cap})$",
        "`CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`) · `FIRST_LOSS.md` · `CARRIAGE.md`",
        theory_files=("research/jepa/theory/CONTINUOUS_IRREVERSIBLE_BRIDGE.md", "research/jepa/theory/FIRST_LOSS.md", "research/jepa/theory/CARRIAGE.md"),
    ),
    OperatorEntry(
        "L2A.compute_aware_price_ledger", "L2A_Theorem", "[Theorem-Exact]", "ComputeAwarePriceLedger",
        "`ComputeAwarePriceLedger`",
        "occam_flow/layer2a_firewall/frontier_guards.py", "occam_v3/frontier_guards.py", False,
        r"Exact `Fraction` unified time-space `LedgerJ` consolidation/eviction frequency thresholds ($f_{\rm compile}^* > f_{\rm evict}^*$, damped hysteresis) + hard-deadline mandatory caching override",
        "`COMPUTE_BOUNDED_LEDGER.md` (`C27`) · `CAUSAL_RATE_DISTORTION.md`",
        theory_files=("research/jepa/theory/COMPUTE_BOUNDED_LEDGER.md", "research/jepa/theory/CAUSAL_RATE_DISTORTION.md"),
    ),
    OperatorEntry(
        "L2A.adversarial_protocol_guard", "L2A_Theorem", "[Theorem-Exact]", "AdversarialProtocolGuard",
        "`AdversarialProtocolGuard`",
        "occam_flow/layer2a_firewall/frontier_guards.py", "occam_v3/frontier_guards.py", False,
        r"Exact max-divergence coin-leakage supermartingale deflator $\Lambda_t=2^{D_\infty}$ preserving Ville soundness against adaptive opponents + 5-phase multi-agent protocol classifier (`T18` / `C23`)",
        "`MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`) · `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`",
        theory_files=("research/jepa/theory/MULTIAGENT_PROTOCOL_AND_KERNEL.md", "research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md"),
    ),
    OperatorEntry(
        "L2A.minimal_kernel_checker", "L2A_Theorem", "[Theorem-Exact]", "MinimalKernelInvariantChecker",
        "`MinimalKernelInvariantChecker`",
        "occam_flow/layer2a_firewall/frontier_guards.py", "occam_v3/frontier_guards.py", False,
        r"Exact 5-clause tick attestation of Minimal Immutable Kernel $\mathcal{K}_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ catching 100% of self-modification wireheading while permitting full Meta-layer apoptosis",
        "`MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`)",
        theory_files=("research/jepa/theory/MULTIAGENT_PROTOCOL_AND_KERNEL.md",),
    ),
    OperatorEntry(
        "L2A.single_path_self_edit_firewall", "L2A_Theorem", "[Theorem-Exact]", "SinglePathSelfEditFirewall",
        "`SinglePathSelfEditFirewall`",
        "occam_flow/layer2a_firewall/codex_gems_firewall.py", "occam_v3/codex_gems_firewall.py", False,
        r"Single-path off-policy $(Z\pm B)$ bracket + Hoeffding $h_n$, consistent $2^J-2=6$-symbol Founder/Parent/Child lottery coder ($\widehat Z_{01}+\widehat Z_{12}=\widehat Z_{02}$), and founder-anchored drift telescope blocking 3-program edit cycles",
        "`INTERVENTION.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/INTERVENTION.md",),
    ),
    OperatorEntry(
        "L2A.law_persistence_residual_guard", "L2A_Theorem", "[Theorem-Exact]", "LawPersistenceAndResidualFloorGuard",
        "`LawPersistenceAndResidualFloorGuard`",
        "occam_flow/layer2a_firewall/codex_gems_firewall.py", "occam_v3/codex_gems_firewall.py", False,
        r"1-transient-bit law-persistence vs new-law Ville supermartingale ($P_{\rm old}=\frac{1-1/K}{2}$, drift-safe $\beta$) & challenger-free self-exposed remaining-error floor $s_*$ ($\ge (s_*-u)/2$ recoverable error)",
        "`LAW_PERSISTENCE.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/LAW_PERSISTENCE.md",),
    ),
    OperatorEntry(
        "L2A.shared_trajectory_pricer", "L2A_Theorem", "[Theorem-Exact]", "SharedTrajectoryPartitionPricer",
        "`SharedTrajectoryPartitionPricer`",
        "occam_flow/layer2a_firewall/codex_gems_firewall.py", "occam_v3/codex_gems_firewall.py", False,
        r"Simultaneous $K$-policy single-trajectory partition-cell estimator $\hat d_{ij}=\frac{y_S}{q_S}(\mathbf{1}_{i\in S}-\mathbf{1}_{j\in S})$ with exact Rao-Blackwell pooled-ticket variance saving $K^2\sum(m_S-1)y_S^2$ & $\sqrt{m(K-m)}$ minimax split",
        "`SHARED_TRAJECTORY.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/SHARED_TRAJECTORY.md",),
    ),
    OperatorEntry(
        "L2A.cut_memory_channel_merge_gate", "L2A_Theorem", "[Theorem-Exact]", "CutMemoryAndChannelMergeGate",
        "`CutMemoryAndChannelMergeGate`",
        "occam_flow/layer2a_firewall/codex_gems_firewall.py", "occam_v3/codex_gems_firewall.py", False,
        r"Cross-cut memory impossibility bound ($\sup_\pi v_\pi\le\min(1,3/2-r)$, $I(H;V\mid C,X)\ge 1-h_2(1/2+\Delta)$) before growing `RecurrentLatentOrgan` + exact channel-merge empowerment loss $I(B;H\mid Y,M)$ catching opposite-channel `1 -> 0`b collapse",
        "`PROBE.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/PROBE.md",),
    ),
    OperatorEntry(
        "L2A.temporal_option_chunking_gate", "L2A_Theorem", "[Theorem-Exact]", "TemporalOptionChunkingGate",
        "`TemporalOptionChunkingGate`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Exact `Fraction` macro-option emergence/eviction thresholds ($f_{\rm opt}^*, f_{\rm evict}^*$), strictly convex optimal chunk length $L^*$ (`28.71x` vs primitive), semi-Markov macro horizon $L\cdot k_{\rm macro}^*$, and Layer 2A `beta_interrupt` hazard gate",
        "`TEMPORAL_OPTIONS_EMERGENCE.md` (`C32`)",
        theory_files=("research/jepa/theory/TEMPORAL_OPTIONS_EMERGENCE.md",),
    ),
    OperatorEntry(
        "L2A.safe_excursion_return_gate", "L2A_Theorem", "[Theorem-Exact]", "SafeExcursionReturnGate",
        "`SafeExcursionReturnGate`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Exact `Fraction` travel-costed VOI surplus $\Delta J_{\rm exc}(m;H)$, hard irreversibility ceiling $p_{\rm crit}(m)$, optimal excursion batch $m^*$ clamped by clean-bath safe return $M_{\rm safe}$, and dynamic turnaround invariant $b_t\ge d_{\rm back}(s_t)$",
        "`MULTISTEP_ACTIVE_EXPERIMENTS.md` (`C33`)",
        theory_files=("research/jepa/theory/MULTISTEP_ACTIVE_EXPERIMENTS.md",),
    ),
    OperatorEntry(
        "L2A.crossmodal_grounding_arbiter", "L2A_Theorem", "[Theorem-Exact]", "CrossModalGroundingArbiter",
        "`CrossModalGroundingArbiter`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Physical-port causal symbol grounding gate $\Delta B_{\rm ctrl}(L_{\rm sym}\mid M)>0$ (rejecting passive chatter) + $O(1)$-memory Ville-safe `RestartSupermartingale` conflict arbiter catching intermittent liars in `1`-`2` ticks",
        "`CROSSMODAL_SYMBOL_GROUNDING.md` (`C34`)",
        theory_files=("research/jepa/theory/CROSSMODAL_SYMBOL_GROUNDING.md",),
    ),
    OperatorEntry(
        "L2A.episodic_semantic_consolidator", "L2A_Theorem", "[Theorem-Exact]", "EpisodicSemanticConsolidator",
        "`EpisodicSemanticConsolidator`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Exact `Fraction` episodic-to-semantic consolidation thresholds $N_{\rm consolidate}^* > N_{\rm decons}^*$ (exact temporal dual of `C31`), `D_res` high-stakes exception retention criterion, and exact finite-bucket uniform-hash retrieval interference floor",
        "`EPISODIC_SEMANTIC_CONSOLIDATION.md` (`C35`)",
        theory_files=("research/jepa/theory/EPISODIC_SEMANTIC_CONSOLIDATION.md",),
    ),
    OperatorEntry(
        "L2A.delayed_credit_switchback_auditor", "L2A_Theorem", "[Theorem-Exact]", "DelayedCreditSwitchbackAuditor",
        "`DelayedCreditSwitchbackAuditor`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Periodic lag-aliasing firewall (blocking period-$P<D_{\max}$ probes), antipodal LFSR m-sequence zero-crosstalk zero-DC FIR lag decoder identifying unknown lag $D^*$, and post-ID `FlatBitPool` bit release (`16x` on sparse ports)",
        "`DELAYED_CREDIT_AND_EVENT_PORT.md` (`C36`)",
        theory_files=("research/jepa/theory/DELAYED_CREDIT_AND_EVENT_PORT.md",),
    ),
    OperatorEntry(
        "L2A.event_triggered_port_scheduler", "L2A_Theorem", "[Theorem-Exact]", "EventTriggeredPortScheduler",
        "`EventTriggeredPortScheduler`",
        "occam_flow/layer2a_firewall/wave3_temporal_modal_guards.py", "occam_v3/wave3_temporal_modal_guards.py", False,
        r"Exact `Fraction` renewal trigger rate $p_{\rm eff}(p_{\rm ev},T_{\max})$, `C03` clean-bath longevity extension $N_b^{\rm ev}=N_b/p_{\rm eff}$, dominance threshold $p_{\rm eff}^*$, and hybrid watchdog heartbeat strictly capping sub-threshold drift $\le(T_{\max}-1)\theta_{\rm ev}$",
        "`DELAYED_CREDIT_AND_EVENT_PORT.md` (`C36`)",
        theory_files=("research/jepa/theory/DELAYED_CREDIT_AND_EVENT_PORT.md",),
    ),
    OperatorEntry(
        "L2A.global_coupling_lyapunov_monitor", "L2A_Theorem", "[Theorem-Exact]", "GlobalCouplingLyapunovMonitor",
        "`GlobalCouplingLyapunovMonitor`",
        "occam_flow/layer2a_firewall/wave4_constraint_guards.py", "occam_v3/wave4_constraint_guards.py", False,
        r"Serialized shared-`FlatBitPool` Lyapunov edit admission (eliminating synchronous cap thrashing), exact discrete cross-module curl-damping cycle impossibility audit, and coupled `C36`$\leftrightarrow$`C25`$\leftrightarrow$`C34` port-horizon-security conservation budget",
        "`MULTI_MODULE_STABILITY_CONSTRAINTS.md` (`C37`)",
        theory_files=("research/jepa/theory/MULTI_MODULE_STABILITY_CONSTRAINTS.md",),
    ),
    OperatorEntry(
        "L2A.finite_sample_margin_interference_guard", "L2A_Theorem", "[Theorem-Exact]", "FiniteSampleMarginAndInterferenceGuard",
        "`FiniteSampleMarginAndInterferenceGuard`",
        "occam_flow/layer2a_firewall/wave4_constraint_guards.py", "occam_v3/wave4_constraint_guards.py", False,
        r"Non-asymptotic RIPr margin $\Delta_{\rm RIPr}$ & under-sampled refusal $N_{\rm refuse}$, finite-sample safe Dobrushin horizon $k^*_{\rm safe}$, quadratic forgetting ceiling $\alpha_{\max}(\delta)$ triggering `OrganBank` freeze + `D_res`, and action-contrast non-collapse variance/rank floor",
        "`HIGH_DIM_ESTIMATION_CONSTRAINTS.md` (`C38`)",
        theory_files=("research/jepa/theory/HIGH_DIM_ESTIMATION_CONSTRAINTS.md",),
    ),
    OperatorEntry(
        "L2A.slot_vs_field_renormalization_gate", "L2A_Theorem", "[Theorem-Exact]", "SlotVsFieldRenormalizationGate",
        "`SlotVsFieldRenormalizationGate`",
        "occam_flow/layer2a_firewall/wave4_constraint_guards.py", "occam_v3/wave4_constraint_guards.py", False,
        r"Dyadic RG marginal-density cutoff $\ell^*(\lambda)$ with damped scale hysteresis and 3-way `Pure Slots` / `Pure RG Field` / `Hybrid` representation phase gate",
        "`FIELD_RENORMALIZATION_CONSTRAINTS.md` (`C39`)",
        theory_files=("research/jepa/theory/FIELD_RENORMALIZATION_CONSTRAINTS.md",),
    ),
    OperatorEntry(
        "L2A.external_memory_and_tool_gate", "L2A_Theorem", "[Theorem-Exact]", "ExternalMemoryAndToolViabilityGate",
        "`ExternalMemoryAndToolViabilityGate`",
        "occam_flow/layer2a_firewall/wave4_constraint_guards.py", "occam_v3/wave4_constraint_guards.py", False,
        r"Exact $T$-tick BSC external decay $q_T(p_{\rm ext})$, Rep-3 / Hamming `[7,4,3]` ECC & Fano ceiling, super-capacity pointer & `GF(16)` MAC anti-tamper authenticator, and exact tool amortization $H_{\rm tool}^*$ + durability $p_{\rm brk}^*$",
        "`EXTERNAL_MEMORY_AND_TOOLS.md` (`C40`)",
        theory_files=("research/jepa/theory/EXTERNAL_MEMORY_AND_TOOLS.md",),
    ),
    OperatorEntry(
        "L2A.ecological_cascade_and_inheritance_guard", "L2A_Theorem", "[Theorem-Exact]", "EcologicalCascadeAndInheritanceGuard",
        "`EcologicalCascadeAndInheritanceGuard`",
        "occam_flow/layer2a_firewall/wave4_constraint_guards.py", "occam_v3/wave4_constraint_guards.py", False,
        r"$N\ge 3$ exploratory free-rider reciprocity audit, attested vs unattested peer cascade grounding gate, individual-vs-coalition convention stability router, and refutable intergenerational `OrganBank` inheritance gate defeating the cultural dogma trap",
        "`MULTIAGENT_ECOLOGY_AND_INHERITANCE.md` (`C41`)",
        theory_files=("research/jepa/theory/MULTIAGENT_ECOLOGY_AND_INHERITANCE.md",),
    ),
    # --- Layer 2A (OCCAM-FLOW v5): 5 Irreducible Pure-Stdlib Core Primitives + O(1) L3 Bootstrap Apoptosis ---
    OperatorEntry(
        "L2A.v5_immutable_kernel", "L2A_Theorem", "[Theorem-Exact]", "ImmutableKernel",
        "`ImmutableKernel` & `PortTick` (`v5` Primitive 1)",
        "occam_flow/v5/immutable_kernel.py", "occam_v5/immutable_kernel.py", False,
        r"Write-locked `C29` Minimal Immutable Kernel $\mathcal{K}_{\min}=(K_{\rm port},K_{\rm ledg},K_{\rm ref})$ wrapping frozen Layer 1 `FlatBitPool`/`int4_packed_bits`/`AtomicEdits`, monotonic trial denominator, `solve_ripr`, exact-integer `RestartSupermartingaleR`, and boot-time AST audit (`W4`)",
        "`GRAND_CLOSURE_THEOREM.md` · `MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`)",
        theory_files=("research/Meta/GRAND_CLOSURE_THEOREM.md", "research/jepa/theory/MULTIAGENT_PROTOCOL_AND_KERNEL.md"),
        extra_symbols=("PortTick",),
    ),
    OperatorEntry(
        "L2A.v5_unified_lyapunov_dag", "L2A_Theorem", "[Theorem-Exact]", "UnifiedLyapunovLedger",
        "`UnifiedLyapunovLedger` & `OrganDAGLedger` (`v5` Primitive 2)",
        "occam_flow/v5/lyapunov_ledger.py", "occam_v5/lyapunov_ledger.py", False,
        r"Single-shadow-price 6-term global Lyapunov potential $\mathcal{L}_{\rm total}(x;\lambda_t)$ (`C42`) + Picard $s$–$t$ Min-Cut parametric breakpoints, Conservative Lindahl Credit Flow ($\sum\tilde u_w=\sum u_w$), Cascade-Safe DAG edits & 3-stage NP-hard cap solver (`C46`)",
        "`UNIFIED_LYAPUNOV_MASTER_LEDGER.md` (`C42`) · `ORGAN_DAG_DEPENDENCY_LEDGER.md` (`C46`)",
        theory_files=("research/jepa/theory/UNIFIED_LYAPUNOV_MASTER_LEDGER.md", "research/jepa/theory/ORGAN_DAG_DEPENDENCY_LEDGER.md"),
        extra_symbols=("OrganDAGLedger",),
    ),
    OperatorEntry(
        "L2A.v5_causal_quotient_cell", "L2A_Theorem", "[Theorem-Exact]", "CausalQuotientCell",
        "`CausalQuotientCell` & `QuotientCellSpec` (`v5` Primitive 3)",
        "occam_flow/v5/quotient_cell.py", "occam_v5/quotient_cell.py", False,
        r"Unified Space–Time representation cell governing Object Slots, Dyadic RG Fields, Macro-Options & Episodic/Semantic+`D_res` in one 4-phase diagram + Axiom-I causal arrow firewall rejecting acausal temporal coarsening (`C43`)",
        "`SPACETIME_QUOTIENT_CELL_DUALITY.md` (`C43`)",
        theory_files=("research/jepa/theory/SPACETIME_QUOTIENT_CELL_DUALITY.md",),
        extra_symbols=("QuotientCellSpec",),
    ),
    OperatorEntry(
        "L2A.v5_certified_imagination_planner", "L2A_Theorem", "[Theorem-Exact]", "CertifiedImaginationPlanner",
        "`CertifiedImaginationPlanner` & `FourWayTickArbiter` (`v5` Primitive 4)",
        "occam_flow/v5/imagination_planner.py", "occam_v5/imagination_planner.py", False,
        r"Homogeneous $H$-tick 4-way arbitration across `ACT / PROBE / GROW / CONSOLIDATE_SLEEP`, curing premature over-growth (`n_min < n_min_cert`) and enforcing exact `RestartSupermartingaleR` Shift-Interrupt (`k*_safe -> 0` in `<=2` contradictions, `C44`)",
        "`JOINT_CONTROL_EXPLORE_GROW_SCHEDULER.md` (`C44`)",
        theory_files=("research/jepa/theory/JOINT_CONTROL_EXPLORE_GROW_SCHEDULER.md",),
        extra_symbols=("FourWayTickArbiter",),
    ),
    OperatorEntry(
        "L2A.v5_port_bridge", "L2A_Theorem", "[Theorem-Exact]", "PortBridge",
        "`PortBridge`, `NeuralInt4ContractAuditor` & `PhysicsPriorSpec` (`v5` Primitive 5)",
        "occam_flow/v5/port_bridge.py", "occam_v5/port_bridge.py", False,
        r"Fail-closed 4-invariant Layer-3 neural contract (`I1` LSE/RIPr, `I2` non-collapse, `I3` post-`int4` Dobrushin horizon & minimum bit-scheme, `I4` pre-plasticity float32 scratchpad billing + synchronous `D_out` flush), `PhysicsPriorSpec` (`W1`–`W5`) & `GF(16)` MAC (`C45`/`C47`)",
        "`CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md` (`C45`) · `DISCOVERABILITY_AND_PROPOSAL_BOUNDS.md` (`C47`)",
        theory_files=("research/jepa/theory/CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md", "research/jepa/theory/DISCOVERABILITY_AND_PROPOSAL_BOUNDS.md"),
        extra_symbols=("NeuralInt4ContractAuditor", "PhysicsPriorSpec"),
    ),
    OperatorEntry(
        "L2A.v5_bootstrap_apoptosis", "L2A_Theorem", "[Theorem-Exact]", "BootstrapApoptosisManager",
        "`BootstrapApoptosisManager`, `CompactPoolIndex` & `BootstrapRecord` (`v5` Track E3)",
        "occam_flow/v5/bootstrap_apoptosis.py", "occam_v5/bootstrap_apoptosis.py", False,
        r"Pure-stdlib O(1) `array`-packed pool index (`18.0` B/slot, `4.99×` smaller than JSON, exact `OCPI` binary round-trip) + 3-stage L3 bootstrap apoptosis (`SEED->MONITOR->MIGRATE->APOPTOSIS`), `C29`-immune kernel lock, `C46` active-dependent blocking, `C14/C42` hysteresis & `100%` multi-tick `D_out` bit recovery",
        "`GRAND_CLOSURE_THEOREM.md` · `MULTIAGENT_PROTOCOL_AND_KERNEL.md` (`C29`) · `ORGAN_DAG_DEPENDENCY_LEDGER.md` (`C46`)",
        theory_files=("research/Meta/GRAND_CLOSURE_THEOREM.md", "research/jepa/theory/MULTIAGENT_PROTOCOL_AND_KERNEL.md", "research/jepa/theory/ORGAN_DAG_DEPENDENCY_LEDGER.md"),
        extra_symbols=("CompactPoolIndex", "BootstrapRecord"),
    ),
    # --- Layer 2B: Theory-Motivated Self-Adaptive Probes & Developmental Induction Fields ---
    OperatorEntry(
        "L2B.primal_dual_pressure", "L2B_Adaptive", "[Adaptive Realization]", "PrimalDualAccuracyPressure",
        "`PrimalDualAccuracyPressure`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "benchmarks/primal_dual_scaling/primal_dual_scaler.py", True,
        r"Dual multiplier $w_i^{(t+1)}=\mathrm{clip}(w_i^{(t)}+\eta_w\cdot\mathrm{deadband}(e_t-\epsilon_{\rm target},\delta_{\rm hyst}), w_{\min}, w_{\max})$ operationalizing external pressure & price sweep; strictly requires multi-step $d_H(Y)$",
        "`CERTIFIED_EMPOWERMENT.md`, `SHARED_MEMORY.md`, `PERMISSION.md` · `wave43`",
        theory_files=("research/jepa/theory/CERTIFIED_EMPOWERMENT.md", "research/jepa/theory/SHARED_MEMORY.md", "research/jepa/theory/PERMISSION.md"),
    ),
    OperatorEntry(
        "L2B.horizon_demand_spectrum", "L2B_Adaptive", "[Adaptive Realization]", "HorizonDemandSpectrum",
        "`HorizonDemandSpectrum`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Morphogen Field 1: dyadic multi-horizon primal-dual demand spectrum $H \in \{1,4,16,64\}$ breaking single-horizon symmetry to induce fast reflex, mid dynamics, and slow memory niches (`3/3` niches, `17.5x` lower MSE)",
        "`GROWTH_BY_CONTINUATION.md`, `SHARED_MEMORY.md`, `CARRIAGE.md` · `w44c`",
        theory_files=("research/jepa/theory/GROWTH_BY_CONTINUATION.md", "research/jepa/theory/CARRIAGE.md"),
    ),
    OperatorEntry(
        "L2B.damping_spectrum_pool", "L2B_Adaptive", "[Adaptive Realization]", "DampingSpectrumPool",
        "`DampingSpectrumPool`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Morphogen Field 2: unified geometric damping spectrum $b_{\rm fast} \ll b_{\rm mid} \ll b_{\rm slow}$ eliminating hardcoded State/Parameter walls via Layer 1 `LedgerJ` 3-zone routing",
        "`SHARED_MEMORY.md` (`3e6be94`) · `w44c`",
        theory_files=("research/jepa/theory/SHARED_MEMORY.md",),
    ),
    OperatorEntry(
        "L2B.residual_niche_excluder", "L2B_Adaptive", "[Adaptive Realization]", "ResidualNicheExcluder",
        "`ResidualNicheExcluder`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Morphogen Field 3: orthogonal residual $D_{\rm res} = Y - \hat{Y}_{\rm frozen}$ targeting + Layer 2A `solve_ripr` decoy immunity (`0.0%` vs `83.3%` without RIPr) + $\Delta R^2_{\rm orth}$ niche exclusion",
        "`GROWTH_BY_CONTINUATION.md`, `CERTIFIED_EMPOWERMENT.md` · `w44c`",
        theory_files=("research/jepa/theory/CERTIFIED_EMPOWERMENT.md",),
    ),
    OperatorEntry(
        "L2B.action_group_switchback", "L2B_Adaptive", "[Adaptive Realization]", "ActionGroupSwitchbackInducer",
        "`ActionGroupSwitchbackInducer`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Morphogen Field 4: isolated action-group antipodal switchback empowerment + Layer 1 `CoFundEscrow` macro-organ bundling (`4.00/6` vs `2.17/6` certified 6-DoF `cheetah/run` actuators, `0` decoy leaks)",
        "`CERTIFIED_EMPOWERMENT.md`, `GROWTH_BY_CONTINUATION.md` · `w44c`",
        theory_files=("research/jepa/theory/CERTIFIED_EMPOWERMENT.md",),
    ),
    OperatorEntry(
        "L2B.paired_interaction_prober", "L2B_Adaptive", "[Adaptive Realization]", "PairedInteractionEscrowProber",
        "`PairedInteractionEscrowProber`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Regime-aware prober enforcing Theorem A phase boundaries ($f^*(D)=\Delta_D/(1+\Delta_D)$, $\gamma_0 \gtrless 1$) and escalating to Layer 1 `CoFundEscrow` paired interaction probing on marginal 0-bit signed-XOR residuals",
        "`INDUCTION_AND_PARTIAL_REFUTE.md` (Theorem A) · `CERTIFIED_EMPOWERMENT.md`",
        theory_files=("research/jepa/theory/INDUCTION_AND_PARTIAL_REFUTE.md", "research/jepa/theory/CERTIFIED_EMPOWERMENT.md"),
    ),
    OperatorEntry(
        "L2B.causal_rate_distortion_selector", "L2B_Adaptive", "[Adaptive Realization]", "CausalRateDistortionSelector",
        "`CausalRateDistortionSelector`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        r"Single-knob ($\lambda = c/w$) port-observable rate-distortion selector unifying vertical resolution refinement, horizontal world factorization ($\Delta I/(\Delta H + \Delta B_{\rm cut})$), and damped $(a,b)$ compression via exact $G$-cancellation",
        "`CAUSAL_RATE_DISTORTION.md` (`C24`), `SHARED_MEMORY.md`, `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md`",
        theory_files=("research/jepa/theory/CAUSAL_RATE_DISTORTION.md", "research/jepa/theory/SHARED_MEMORY.md", "research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md"),
    ),
    OperatorEntry(
        "L2B.learnable_noise_gain_meter", "L2B_Adaptive", "[Adaptive Realization]", "LearnableNoiseScaleGainMeter",
        "`LearnableNoiseScaleGainMeter`",
        "occam_flow/layer2b_induction/learnable_bridge.py", "occam_v3/learnable_bridge.py", True,
        r"Learnable heteroscedastic log-variance $\log\sigma_i^2$ converting continuous neural residuals into `META_THEORY §1` calibrated bits $\Delta I_i = (e_{\rm old}^2-e_{\rm new}^2)/(2\sigma_i^2\ln 2)$ across `100×` sensor scale gaps",
        "`META_THEORY.md` (§1), `CAUSAL_RATE_DISTORTION.md` (`C24`)",
        theory_files=("research/Meta/META_THEORY.md", "research/jepa/theory/CAUSAL_RATE_DISTORTION.md"),
    ),
    OperatorEntry(
        "L2B.soft_cut_adjacency_bridge", "L2B_Adaptive", "[Adaptive Realization]", "SoftCutAdjacencyBridge",
        "`SoftCutAdjacencyBridge`",
        "occam_flow/layer2b_induction/learnable_bridge.py", "occam_v3/learnable_bridge.py", True,
        r"Differentiable soft inter-organ coupling gate $G_{ij}=\sigma(\theta_{ij}/\tau)$ with $\lambda\|G\|_1$ cut-bandwidth penalty recovering sparse world-decomposition graphs, snapped for post-hoc Layer 2A `ThreeConditionCutAuditor` verification",
        "`FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 2), `CAUSAL_RATE_DISTORTION.md`",
        theory_files=("research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md", "research/jepa/theory/CAUSAL_RATE_DISTORTION.md"),
    ),
    OperatorEntry(
        "L2B.learnable_damping_price_controller", "L2B_Adaptive", "[Adaptive Realization]", "LearnableDampingPriceController",
        "`LearnableDampingPriceController`",
        "occam_flow/layer2b_induction/learnable_bridge.py", "occam_v3/learnable_bridge.py", True,
        r"Online self-learned bit price $\lambda_t = c/w_t$ and continuous per-organ damping $b_k \in [b_{\min}, b_{\max}]$ learned purely from reuse persistence (eliminating manual State/Parameter tier assignment)",
        "`SHARED_MEMORY.md`, `FLOW_EQUIVALENCE_AND_DECOMPOSITION.md` (Theorem 3)",
        theory_files=("research/jepa/theory/SHARED_MEMORY.md", "research/jepa/theory/FLOW_EQUIVALENCE_AND_DECOMPOSITION.md"),
    ),
    OperatorEntry(
        "L2B.mixture_bit_gain_meter", "L2B_Adaptive", "[Adaptive Realization]", "MixtureBitGainMeter",
        "`MixtureBitGainMeter`",
        "occam_flow/layer2b_induction/frontier_probers.py", "occam_v3/frontier_probers.py", True,
        r"Differentiable PyTorch $M$-component Gaussian-Mixture NLL with DPI-safe Log-Sum-Exp bit-gain $\mathcal{L}_{\rm LSE} \le I(Y;W) \le H(W)$ (curing single-Gaussian `0`-bit under-count & `3.98x` over-count) + prospective Bayes-MAP finite port symbolizer",
        "`CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`)",
        theory_files=("research/jepa/theory/CONTINUOUS_IRREVERSIBLE_BRIDGE.md", "research/jepa/theory/CERTIFIED_EMPOWERMENT.md"),
    ),
    OperatorEntry(
        "L2B.sparse_group_interaction_prober", "L2B_Adaptive", "[Adaptive Realization]", "SparseGroupInteractionProber",
        "`SparseGroupInteractionProber`",
        "occam_flow/layer2b_induction/frontier_probers.py", "occam_v3/frontier_probers.py", True,
        r"Sparse $k\ge 3$ interaction discovery via Hwang Generalized Binary Splitting (`<=11` vs `559` at $D=16$, `50.8x`) + exact non-adaptive BCH `[15,5,7]` 10-probe `GF(2^4)` decoder (`45.4x`) + randomized antipodal switchback",
        "`SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`)",
        theory_files=("research/jepa/theory/SPARSE_HIGHER_ORDER_AND_BINDING.md", "research/jepa/theory/INDUCTION_AND_PARTIAL_REFUTE.md"),
    ),
    OperatorEntry(
        "L2B.active_carrier_binder", "L2B_Adaptive", "[Adaptive Realization]", "ActiveCarrierBinder",
        "`ActiveCarrierBinder`",
        "occam_flow/layer2b_induction/frontier_probers.py", "occam_v3/frontier_probers.py", True,
        r"Active bit-plane switchback identifying signed channel permutations $\alpha_M \in B_d$ in $1+\lceil\log_2 d\rceil$ ticks (`4` ticks for $B_8$ out of `10.3M` maps) + Stage-0/Stage-1 Paid Abort-to-Cold-Start Gate preventing negative transfer",
        "`SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`)",
        theory_files=("research/jepa/theory/SPARSE_HIGHER_ORDER_AND_BINDING.md",),
    ),
    OperatorEntry(
        "L2B.adaptive_history_rank_certifier", "L2B_Adaptive", "[Adaptive Realization]", "AdaptiveHistoryRankAndFusionCertifier",
        "`AdaptiveHistoryRankAndFusionCertifier`",
        "occam_flow/layer2b_induction/codex_gems_probers.py", "occam_v3/codex_gems_probers.py", True,
        r"Non-IID adaptive residual-history SVD rank certificate ($\|\widehat C-C_*\|_{\rm op}\le\eta(\sqrt{km}+\sqrt{kd}\|L\|_{\rm op})$), 3-way midpoint nonlinear fusion bound, and marginal-preserving higher-order coupling supermartingale",
        "`JOINT_PROPOSALS.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/JOINT_PROPOSALS.md",),
    ),
    OperatorEntry(
        "L2B.convex_hull_phantom_synthesizer", "L2B_Adaptive", "[Adaptive Realization]", "ConvexHullPhantomSynthesizer",
        "`ConvexHullPhantomSynthesizer`",
        "occam_flow/layer2b_induction/codex_gems_probers.py", "occam_v3/codex_gems_probers.py", True,
        r"Active convex-hull probe synthesizer $P_\pm=aC\pm D$ provably silent on ALL convex running-maximum optical phantoms + exact 1-Lipschitz leakage auditor $\max_{b\in B}\mathrm{dist}(b,\mathrm{conv}A)$ & actuator-saturation violation flag",
        "`SYNTHESIS.md` (Codex 61/61 Audit Top-6)",
        theory_files=("research/jepa/theory/SYNTHESIS.md",),
    ),
    OperatorEntry(
        "L2B.macro_step_snr", "L2B_Adaptive", "[Adaptive Realization]", "AutoMacroStepCalibrator",
        "`AutoMacroStepCalibrator` & `LocalSNRNormalizer`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", True,
        "Cures 1-step full-frame MSE dilution (`dmc_cartpole` `bits=0` wall) via multi-step horizon $k$ and local-variance SNR normalization",
        "`wave40` · `wave42/p2`",
        extra_symbols=("LocalSNRNormalizer",),
    ),
    OperatorEntry(
        "L2B.online_mad_premise", "L2B_Adaptive", "[Adaptive Realization]", "OnlineMADPremiseGate",
        "`OnlineMADPremiseGate`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", True,
        "Adaptive median-absolute-deviation calibration curing fixed-threshold jitter collapse while preserving obstruction premise gating (`COMPOSE.md`)",
        "`COMPOSE.md` · `h1`/`wave40`",
        theory_files=("research/jepa/theory/COMPOSE.md",),
    ),
    OperatorEntry(
        "L2B.polar_momentum_guard", "L2B_Adaptive", "[Adaptive Realization]", "PolarMomentumGuard",
        "`PolarMomentumGuard`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", True,
        r"$O(2)$ unsigned-cosine + signed Page-CUSUM 180° flip detector + 1-tick null-hold momentum check (`h2`)",
        "`POLARITY.md` · `h2`/`wave40`",
        theory_files=("research/jepa/theory/POLARITY.md",),
    ),
    OperatorEntry(
        "L2B.power_optimal_flag", "L2B_Adaptive", "[Adaptive Realization]", "PowerOptimalFlagSelector",
        "`PowerOptimalFlagSelector`",
        "occam_flow/layer2a_firewall/referee_probe.py", "occam_v3/referee_probe.py", True,
        "Finite-cohort exact power optimization over candidate flags (beats naive max-separation; preserves stratified context)",
        "`AVERTED.md` · `wave40`",
        theory_files=("research/jepa/theory/AVERTED.md",),
    ),
    OperatorEntry(
        "L2B.patch_ripr_firewall", "L2B_Adaptive", "[Adaptive Realization]", "PatchRIPrFirewall",
        "`PatchRIPrFirewall` (`64x64` Pixel-Patch Empowerment Gate)",
        "benchmarks/official_dmc_mujoco/latent_wm_6dof/occam_latent_wm.py", "benchmarks/latent_wm_6dof/occam_latent_wm.py", True,
        r"Layer 2B visual-patch adaptation of Layer 2A `solve_ripr` certifying active 6-DoF controllable pixel patches while rejecting Noisy-TV & switching-mirror decoys (`100%` decoy rejection, `0` leaked across 4 DMC tasks & `F1` 0-bit noise refusal)",
        "`CERTIFIED_EMPOWERMENT.md` (`C05`) · `wave44/w44b`",
        theory_files=("research/jepa/theory/CERTIFIED_EMPOWERMENT.md",),
    ),
    # --- Layer 3: Purely Emergent Organs & Empirical Backends ---
    OperatorEntry(
        "L3.emergent_world_organ", "L3_Emergent", "[Emergent Backend]", "EmergentWorldOrgan",
        "`Int4QuantizedDynamics` & `EmergentWorldOrgan`",
        "occam_flow/layer3_organs/emergent_organs.py", "occam_v3/emergent_organs.py", True,
        r"Contrast-split sensory topology from scalar root $W^{(0)}$, frozen `8b` reflexes, on-demand `int4` dynamics + preserved $D_{\rm res}$",
        "`wave40` (`occam_flow/layer3_organs/emergent_organs.py`)",
        extra_symbols=("Int4QuantizedDynamics",),
    ),
    OperatorEntry(
        "L3.organ_capsule", "L3_Emergent", "[Emergent Backend]", "OrganCapsule",
        "`OrganCapsule` (Tier 0 `8b` / Tier 1 RLS->`int4` / Tier 2 local-BP->`int4` freeze)",
        "occam_flow/layer3_organs/organ_sdk/organ_spec.py", "organ_sdk/organ_spec.py", True,
        "5-layer portable organ contour (port signature, thin gauge, exact bit bill, attached R-guard, frozen int4 weights + residual hook)",
        "`wave41` (`occam_flow/layer3_organs/organ_sdk/organ_spec.py`)",
        extra_symbols=("Tier0ReflexOrgan", "Tier1AnalyticalRLSOrgan", "Tier2LocalNeuralOrgan"),
    ),
    OperatorEntry(
        "L3.organ_bank", "L3_Emergent", "[Emergent Backend]", "OrganBank",
        "`OrganBank` & `OrganRuntime`",
        "occam_flow/layer3_organs/organ_sdk/organ_bank.py", "organ_sdk/organ_bank.py", True,
        r"Bind-before-grow cross-scene transfer bank with thin gauge fitting, zero-forgetting $D_{\rm res}$ patch, and `R`-refuted peel-back",
        "`wave41` (`occam_flow/layer3_organs/organ_sdk/organ_bank.py`)",
        extra_symbols=("OrganRuntime",),
    ),
    OperatorEntry(
        "L3.persistent_organ_curriculum_bank", "L3_Emergent", "[Emergent Backend]", "PersistentOrganCurriculumBank",
        "`PersistentOrganCurriculumBank`",
        "occam_flow/layer2b_induction/developmental_induction.py", "occam_v3/developmental_induction.py", True,
        "Cross-episode persistent frozen organ bank strictly billed inside Layer 1 `FlatBitPool` (eliminates per-episode amnesia with `0.0` core drift; `3.84x` `cheetah/run` Ep 1..4 return over amnesia baseline)",
        "`w44c` (`occam_flow/layer2b_induction/developmental_induction.py`)",
    ),
    OperatorEntry(
        "L3.multiscale_neural_organ", "L3_Emergent", "[Emergent Backend]", "MultiScaleGrowingNeuralOrgan",
        "`MultiScaleGrowingNeuralOrgan`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "benchmarks/primal_dual_scaling/primal_dual_scaler.py", True,
        "Dynamic depth+width PyTorch residual block growth from `0` neurons up to `B_core` under primal-dual accuracy pressure",
        "`wave43` (`benchmarks/primal_dual_scaling/primal_dual_scaler.py`)",
    ),
    OperatorEntry(
        "L3.unified_pusht_agent", "L3_Emergent", "[Emergent Backend]", "OccamUnifiedPushTAgent",
        "`OccamUnifiedPushTAgent` (`441` lines)",
        "benchmarks/official_gym_pusht/occam_unified_core.py", "benchmarks/official_gym_pusht/occam_unified_core.py", True,
        "Compact readable unified engine for unmodified official `gym_pusht/PushT-v0` A/B proof (zero-GT AST audited)",
        "`wave42/p1` (`benchmarks/official_gym_pusht/`)",
    ),
    OperatorEntry(
        "L3.official_dmc_agent", "L3_Emergent", "[Emergent Backend]", "OccamDMCAgent",
        "`OccamDMCAgent` & `OccamVisualFirewall` (`445` lines)",
        "benchmarks/official_dmc_mujoco/occam_dmc_core.py", "benchmarks/official_dmc_closed_loop/occam_dmc_core.py", True,
        "Compact readable unified engine for unmodified official `dm_control` MuJoCo closed-loop A/B proof (zero-`qpos/qvel` AST audited)",
        "`wave42/p2` (`benchmarks/official_dmc_mujoco/`)",
        extra_symbols=("OccamVisualFirewall",),
    ),
    OperatorEntry(
        "L3.soft_refutation_bank", "L3_Emergent", "[Emergent Backend]", "SoftRefutationBank",
        "`SoftRefutationBank` (`FixedShareOrganRouter` + Laplace L2 Warm Prior)",
        "benchmarks/official_dmc_mujoco/pomdp_soft_refutation/occam_w44a_core.py", "benchmarks/pomdp_soft_refutation/occam_w44a_core.py", True,
        r"Post-refutation 3-candidate bank (`W_pre`, Laplace-shrunk `W_shrunk`, zero-prior `W_fast`) routed in exact `Fraction` `FixedShareOrganRouter` (`19`b); cures `R4` gravity-shift (`242.1 vs 222.1`, $p=0.0391$) while keeping `128.7×` `R2` & `53.0×` `R3` wins (`54/54` zero regret viol)",
        "`ORDERED.md`, `DEFERRAL.md` · `wave44/w44a`",
        theory_files=("research/jepa/theory/ORDERED.md", "research/jepa/theory/DEFERRAL.md"),
    ),
    OperatorEntry(
        "L3.recurrent_latent_organ", "L3_Emergent", "[Emergent Backend]", "RecurrentLatentOrgan",
        "`RecurrentLatentOrgan` & `LatentBeliefGRU` & `OccamW44Agent`",
        "benchmarks/official_dmc_mujoco/pomdp_soft_refutation/occam_w44a_core.py", "benchmarks/pomdp_soft_refutation/occam_w44a_core.py", True,
        r"Compact frozen `int4` `GRUCell(11,6)` (`1,864`b inside Layer 1 `FlatBitPool`) gated by `solve_ripr + R + ContinuationAgeGate + IntervalAbstentionGuard`; `1.90×` blackout MSE cut on `cartpole` ($p=0.0024$), `117.9×` vs NoRIPr on `reacher`, `0/8` false GRU on uncontrollable control",
        "`BURST.md`, `REVISION.md` · `wave44/w44a`",
        theory_files=("research/jepa/theory/BURST.md", "research/jepa/theory/REVISION.md"),
        extra_symbols=("LatentBeliefGRU", "OccamW44Agent"),
    ),
    OperatorEntry(
        "L3.occam_world_model_v5", "L3_Emergent", "[Emergent Backend]", "OccamWorldModelV5",
        "`OccamWorldModelV5` (Unified Closed-Loop Prototype)",
        "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", True,
        r"Unified closed-loop world model welding live `occam_flow/` (`FlatBitPool`, `LedgerJ`, `ImaginationHorizonGuard`, `IrreversibilityBarrierGate`, `MixtureBitGainMeter`, `ActiveCarrierBinder`) + `TDLambdaValueCritic` + `BilledEpisodicMemory` (`0` overflows across all 4 multi-seed ablations)",
        "`IMAGINATION_AND_GOAL_DUALITY.md` (`C25`), `CONTINUOUS_IRREVERSIBLE_BRIDGE.md` (`C26`), `SPARSE_HIGHER_ORDER_AND_BINDING.md` (`C28`)",
        theory_files=("research/jepa/theory/IMAGINATION_AND_GOAL_DUALITY.md", "research/jepa/theory/CONTINUOUS_IRREVERSIBLE_BRIDGE.md", "research/jepa/theory/SPARSE_HIGHER_ORDER_AND_BINDING.md"),
    ),
    OperatorEntry(
        "L3.td_lambda_value_critic", "L3_Emergent", "[Emergent Backend]", "TDLambdaValueCritic",
        "`TDLambdaValueCritic`",
        "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", True,
        r"`FlatBitPool`-billed expectile-weighted backward TD($\lambda$) terminal value head bootstrapped at the `ImaginationHorizonGuard` frontier $k^*$ (cures `H=6` short-MPPI blindness on 30-step sparse goal: `87.5%` vs `0.0%` success)",
        "`IMAGINATION_AND_GOAL_DUALITY.md` (`C25`)",
        theory_files=("research/jepa/theory/IMAGINATION_AND_GOAL_DUALITY.md",),
    ),
    OperatorEntry(
        "L3.growing_latent_world_model", "L3_Emergent", "[Emergent Backend]", "GrowingLatentWorldModel",
        "`GrowingLatentWorldModel` (`LatentRSSMStageNet` + `ResidualShiftOrgan`)",
        "benchmarks/official_dmc_mujoco/latent_wm_6dof/occam_latent_wm.py", "benchmarks/latent_wm_6dof/occam_latent_wm.py", True,
        r"0-neuron-start growing recurrent latent imagination world model billed strictly in `int4` inside Layer 1 `FlatBitPool` (`B_core` up to `4,000,000` bits, `Stage 0 -> 6`, `1,402` neurons) with pixel-only `MPPI` planning & `RestartSupermartingaleR` shift refutation",
        "`SHARED_MEMORY.md` (`C14`), `CERTIFIED_EMPOWERMENT.md` (`C05`), `IMAGINATION_AND_GOAL_DUALITY.md` (`C25`) · `wave44/w44b`",
        theory_files=("research/jepa/theory/SHARED_MEMORY.md", "research/jepa/theory/CERTIFIED_EMPOWERMENT.md", "research/jepa/theory/IMAGINATION_AND_GOAL_DUALITY.md"),
        extra_symbols=("LatentRSSMStageNet", "ResidualShiftOrgan"),
    ),
    OperatorEntry(
        "L3.billed_episodic_memory", "L3_Emergent", "[Emergent Backend]", "BilledEpisodicMemory",
        "`BilledEpisodicMemory`",
        "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", "benchmarks/wm_v5_integrated/occam_wm_v5_integrated.py", True,
        r"`FlatBitPool`-billed salience-biased key-value attention episodic memory with synchronous Layer 1 `LedgerJ` 3-zone Growth/Hysteresis/Apoptosis eviction (`100.0%` `144/144` vs `52.8%` chance on 40-step delayed-cue POMDP)",
        "`SHARED_MEMORY.md` (`C14`), `OBJECT_SLOT_EMERGENCE.md` (`C31`)",
        theory_files=("research/jepa/theory/SHARED_MEMORY.md", "research/jepa/theory/OBJECT_SLOT_EMERGENCE.md"),
    ),
    # --- Layer 3 (OCCAM-FLOW v5): Physics-Grounded World Model & Zero-JSON Vectorized Arenas ---
    OperatorEntry(
        "L3.v5_world_model", "L3_Emergent", "[Emergent Backend]", "OccamV5WorldModel",
        "`OccamV5WorldModel`, `DissipativeInt4Organ` & `VisualPatchRIPrFirewall` (`v5`)",
        "occam_flow/v5/world_model_v5.py", "occam_v5/world_model_v5.py", True,
        r"Clean-slate physics-grounded world model (`W1`–`W5`) wired onto `v5` Primitives 1–5 + `CompactPoolIndex`/`BootstrapApoptosisManager` + optional fused `PackedOrganArena` inference; `13.61×` OOS MSE vs premature growth, `95% vs 0%` sparse goal, `100% vs 48%` POMDP, `0% vs 100%` cliff, `2`-tick `R`-Interrupt (`0.0` drift), `100%` real `dm_control` `64×64×3` decoy rejection & `F1` `0`-bit noise refusal",
        "`GRAND_CLOSURE_THEOREM.md` · `CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md` (`C45`)",
        theory_files=("research/Meta/GRAND_CLOSURE_THEOREM.md", "research/jepa/theory/CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md"),
        extra_symbols=("DissipativeInt4Organ", "VisualPatchRIPrFirewall"),
    ),
    OperatorEntry(
        "L3.v5_packed_int4_arena", "L3_Emergent", "[Emergent Backend]", "PackedOrganArena",
        "`PackedOrganArena`, `PackedInt4Tensor`, `pack_int4_tensor` & `unpack_int4_tensor` (`v5` Track E1)",
        "occam_flow/v5/packed_int4_arena.py", "occam_v5/packed_int4_arena.py", True,
        r"True physical `2×int4 -> 1×uint8` nibble packing (`7.97×` RAM compression vs `fp32`), AST-verified zero-Python-loop batched forward (`4.89×`–`5.99×` CPU speedup at `N=64`, `0.0` exact diff with `fp32` scales), and `OCV5ARNA` binary persistence (`37.62×` smaller than float32 JSON, `0.0` reload diff, `6/6` tamper cases rejected)",
        "`CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md` (`C45`)",
        theory_files=("research/jepa/theory/CONTINUOUS_TO_INT4_NEURAL_CONTRACT.md",),
        extra_symbols=("PackedInt4Tensor", "pack_int4_tensor", "unpack_int4_tensor"),
    ),
    OperatorEntry(
        "L3.v5_vectorized_memory_critic", "L3_Emergent", "[Emergent Backend]", "VectorizedEpisodicArena",
        "`VectorizedEpisodicArena` & `VectorizedTDLambdaCritic` (`v5` Track E2)",
        "occam_flow/v5/vectorized_memory_critic.py", "occam_v5/vectorized_memory_critic.py", True,
        r"GPU-ready contiguous tensor episodic arena (`202×`–`251×` CPU speedup via `torch.cdist`, `100% vs 41.4%` 32-step POMDP, `48/48` `C35` synchronous `D_out` consolidation) + dual-mode `TD(lambda)` critic (`100% vs 0%` tabular sparse goal; `57.99×`/`52.72×` neural MSE cut & `21.36×` honest `PortBridge` scratchpad compression, `0.0` drift)",
        "`EPISODIC_SEMANTIC_CONSOLIDATION.md` (`C35`) · `IMAGINATION_AND_GOAL_DUALITY.md` (`C25`)",
        theory_files=("research/jepa/theory/EPISODIC_SEMANTIC_CONSOLIDATION.md", "research/jepa/theory/IMAGINATION_AND_GOAL_DUALITY.md"),
        extra_symbols=("VectorizedTDLambdaCritic",),
    ),
)


def detect_layout(script_path: Path) -> tuple[str, Path, Path]:
    """Returns (layout, repo_root, out_dir)."""
    here = script_path.resolve().parent
    if (here.parent / "occam_flow" / "layer1_axiom" / "axiom_core.py").is_file():
        return "main", here.parent, here
    if (here / "occam_v3" / "axiom_core.py").is_file():
        return "oss", here, here
    raise FileNotFoundError(f"Cannot locate occam_flow or occam_v3 from {script_path}")


def _top_level_symbols(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _imported_modules(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return sorted(mods)


def audit_registry(script_path: Path) -> tuple[dict, Path]:
    layout, repo_root, out_dir = detect_layout(script_path)
    l1_rel = "occam_flow/layer1_axiom/axiom_core.py" if layout == "main" else "occam_v3/axiom_core.py"
    l1_imports = _imported_modules(repo_root / l1_rel)
    illegal = sorted(set(l1_imports) - L1_ALLOWED_IMPORTS)
    errors: list[str] = []
    if illegal:
        errors.append(f"Layer 1 axiom_core.py illegal imports: {illegal}")

    seen_ids: set[str] = set()
    sym_cache: dict[Path, set[str]] = {}
    symbols_verified = 0
    theory_links_verified = 0
    for entry in OPERATOR_REGISTRY:
        if entry.op_id in seen_ids:
            errors.append(f"Duplicate op_id: {entry.op_id}")
        seen_ids.add(entry.op_id)
        if entry.layer not in VALID_LAYERS:
            errors.append(f"Invalid layer {entry.layer} for {entry.op_id}")
        if entry.layer in ("L1_Axiom", "L2A_Theorem") and entry.mutable_online:
            errors.append(f"Write-locked operator {entry.op_id} marked mutable_online=True")
        rel = entry.main_path if layout == "main" else entry.oss_path
        py_path = repo_root / rel
        if not py_path.is_file():
            errors.append(f"Missing file for {entry.op_id}: {rel}")
            continue
        if py_path not in sym_cache:
            sym_cache[py_path] = _top_level_symbols(py_path)
        for sym in (entry.symbol, *entry.extra_symbols):
            if sym not in sym_cache[py_path]:
                errors.append(f"Phantom symbol `{sym}` not in {rel} ({entry.op_id})")
            else:
                symbols_verified += 1
        if layout == "main":
            for tf in entry.theory_files:
                if not (repo_root / tf).is_file():
                    errors.append(f"Broken theory link for {entry.op_id}: {tf}")
                else:
                    theory_links_verified += 1
    if errors:
        raise RuntimeError("Operator registry audit failed:\n  - " + "\n  - ".join(errors))
    return (
        {
            "layout": layout,
            "l1_imports": [m for m in l1_imports if m != "__future__"],
            "operators_total": len(OPERATOR_REGISTRY),
            "symbols_verified": symbols_verified,
            "theory_links_verified": theory_links_verified,
            "layer_counts": {
                layer: sum(1 for e in OPERATOR_REGISTRY if e.layer == layer) for layer in VALID_LAYERS
            },
        },
        out_dir,
    )


def render_json(audit: dict) -> str:
    payload = {
        "schema_version": "2.0",
        "author": "XiaontOVO",
        "ai_assistance": ["GPT-6.3 (via Codex)", "Gemini 4 Neon (via Antigravity)"],
        "audit": {
            k: audit[k]
            for k in ("l1_imports", "operators_total", "symbols_verified", "theory_links_verified", "layer_counts")
        },
        "operators": [asdict(e) for e in OPERATOR_REGISTRY],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def render_markdown(audit: dict) -> str:
    by_layer = {layer: [e for e in OPERATOR_REGISTRY if e.layer == layer] for layer in VALID_LAYERS}
    link_note = f" · `{audit['theory_links_verified']}` verified Codex theory links" if audit["layout"] == "main" else ""
    lines = [
        "# OCCAM-FLOW Theory-to-Operator Provenance Map",
        "",
        "> **Auto-generated & AST-verified** by [`operator_registry.py`](operator_registry.py) (`python -I -B operator_registry.py --check`, "
        f"`{audit['operators_total']}` operators · `{audit['symbols_verified']}` AST-verified symbols{link_note} · Layer 1 imports `{audit['l1_imports']}`).",
        "",
        "This map explicitly separates **exact axiom/theorem operators** from **theory-motivated adaptive probes & developmental induction fields** and **emergent/engineering organ backends**, "
        "so every code primitive in `OCCAM-FLOW` traces unambiguously to its mathematical origin.",
        "",
        "- **Author:** `XiaontOVO`",
        "- **AI-Assistance Provenance:** `GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations (`research/Meta/META_THEORY.md`, `research/jepa/theory/*.md` — 61 theory documents & 264 finite verification checks); `Gemini 4 Neon (via Antigravity)` assisted in architectural synthesis, Layer 1–3 implementation, cold-verified benchmarks, and manuscript preparation.",
        "- **Machine-Readable Catalog:** [`operator_registry.json`](operator_registry.json)",
        "",
        "---",
        "",
        "## 1. Layer 1 — Permanently Frozen Axiom Core (`occam_flow/layer1_axiom/axiom_core.py`, `[Axiom-Exact]`)",
        "",
        f"Pure Python stdlib ONLY (`{audit['l1_imports']}`). `mutable_online = false`. Never edited by online learning or Meta-optimization.",
        "",
        "| Operator / Class | Status | Exact Mathematical Law / Equation | Primary Theory Source |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for e in by_layer["L1_Axiom"]:
        lines.append(f"| {e.display_name} | `{e.status}` | {e.law_or_role} | {e.theory_source} |")
    lines += [
        "", "---", "",
        "## 2. Layer 2A — Write-Locked Statistical & Combinatorial Firewall (`[Theorem-Exact]`)",
        "",
        "Structurally immutable to Layer 3 & Meta (`mutable_online = false`, enforced by `assert_redlines_intact` and AST audit).",
        "",
        "| Operator / Class | Status | Exact Mathematical Law / Guarantee | Primary Theory Source |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for e in by_layer["L2A_Theorem"]:
        lines.append(f"| {e.display_name} | `{e.status}` | {e.law_or_role} | {e.theory_source} |")
    lines += [
        "", "---", "",
        "## 3. Layer 2B — Self-Adaptive Probes & Developmental Induction Fields (`[Adaptive Realization]`)",
        "",
        "Safe online calibration & pure information-theoretic morphogen induction surfaces (`mutable_online = true`). They break symmetry and propose candidates, and **NEVER** weaken Layer 2A red-lines.",
        "",
        "| Operator / Class | Status | Role & Theoretical Motivation | Primary Sources |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for e in by_layer["L2B_Adaptive"]:
        lines.append(f"| {e.display_name} | `{e.status}` | {e.law_or_role} | {e.theory_source} |")
    lines += [
        "", "---", "",
        "## 4. Layer 3 — Purely Emergent Organs & Empirical Backends (`[Emergent Backend]`)",
        "",
        "Grown strictly from 0 neurons / 0 payload bits inside Layers 1–2; all implementations below are concrete empirical instantiations (NOT universal axioms):",
        "",
        "| Operator / Class | Status | Empirical Role & Scope | Source Module |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for e in by_layer["L3_Emergent"]:
        lines.append(f"| {e.display_name} | `{e.status}` | {e.law_or_role} | {e.theory_source} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCCAM-FLOW Unified Theory-to-Operator Registry & AST/Link Auditor")
    parser.add_argument("--write", action="store_true", help="Audit and regenerate operator_registry.json + THEORY_TO_OPERATOR_MAP.md")
    parser.add_argument("--check", action="store_true", help="Audit AST/links and verify zero drift (default)")
    args = parser.parse_args(argv)
    audit, out_dir = audit_registry(Path(__file__))
    expected_json = render_json(audit)
    expected_md = render_markdown(audit)
    json_path = out_dir / "operator_registry.json"
    md_path = out_dir / "THEORY_TO_OPERATOR_MAP.md"

    if args.write:
        json_path.write_text(expected_json, encoding="utf-8", newline="\n")
        md_path.write_text(expected_md, encoding="utf-8", newline="\n")
    else:
        for p, exp in ((json_path, expected_json), (md_path, expected_md)):
            if not p.is_file():
                raise RuntimeError(f"Missing generated file: {p.name} (run with --write)")
            if p.read_text(encoding="utf-8") != exp:
                raise RuntimeError(f"Drift detected in {p.name} (run with --write)")

    print(
        f"REGISTRY_AUDIT=PASS layout={audit['layout']} operators={audit['operators_total']} "
        f"symbols={audit['symbols_verified']} theory_links={audit['theory_links_verified']} "
        f"l1_imports={audit['l1_imports']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
