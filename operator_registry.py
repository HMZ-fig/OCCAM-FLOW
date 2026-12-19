"""Unified Theory-to-Operator Registry & AST Provenance Auditor for OCCAM-FLOW.

Pure Python stdlib only. Works identically in both:
  1. Research workspace layout (`research/_ops/operator_registry.py`)
  2. Public OSS repository layout (`<repo_root>/operator_registry.py`)

Single source of truth for `operator_registry.json` and `THEORY_TO_OPERATOR_MAP.md`.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

L1_ALLOWED_IMPORTS = frozenset({"__future__", "dataclasses", "fractions", "math"})
VALID_LAYERS = ("L1_Axiom", "L2A_Theorem", "L2B_Adaptive", "L3_Emergent")


@dataclass(frozen=True)
class OperatorEntry:
    op_id: str
    layer: str
    status: str
    symbol: str
    display_name: str
    oss_path: str
    local_path: str
    mutable_online: bool
    law_or_role: str
    theory_source: str
    extra_symbols: tuple[str, ...] = ()


OPERATOR_REGISTRY: tuple[OperatorEntry, ...] = (
    # --- Layer 1: Permanently Frozen Axiom Core ---
    OperatorEntry(
        "L1.flat_bit_pool", "L1_Axiom", "[Axiom-Exact]", "FlatBitPool",
        "`FlatBitPool(B_core, D_out)`",
        "occam_v3/axiom_core.py", "wave40-modular-occam-v3/occam_v3/axiom_core.py", False,
        "Single untyped finite bit pool (`used_bits <= B_core`) + synchronous reversible outlet (`evict_bits <= D_out`, zero deferred deletion)",
        "Axiom II · `RESERVING_CAPACITY.md` (`1d8e4af`) · `t10`",
    ),
    OperatorEntry(
        "L1.ledger_j", "L1_Axiom", "[Axiom-Exact]", "LedgerJ",
        "`LedgerJ` (3-Zone Law)",
        "occam_v3/axiom_core.py", "wave40-modular-occam-v3/occam_v3/axiom_core.py", False,
        r"$J(C;D) = c H(C) + \sum_i w_i H(Y_i \mid C) + a H(C\mid D) + b H(D\mid C)$ $\Rightarrow$ Growth $u > c+a$, Hysteresis $c-b \le u \le c+a$, Apoptosis $u < c-b$, with hierarchical damping $0 < b_{\rm act} \ll b_{\rm topo} < \infty$",
        "Axiom III · `SHARED_MEMORY.md` (`3e6be94`) · `e1`/`e2`/`g3`",
    ),
    OperatorEntry(
        "L1.cofund_escrow", "L1_Axiom", "[Axiom-Exact]", "CoFundEscrow",
        "`CoFundEscrow`",
        "occam_v3/axiom_core.py", "wave40-modular-occam-v3/occam_v3/axiom_core.py", False,
        r"$k$-bundle co-growth & Lindahl multi-flow escrow where single-node growth loses while full shared $k$-chain strictly profits",
        "Axiom III · `GROWTH_BY_CONTINUATION.md` (`172a96e`) · `t7`/`h3`",
    ),
    OperatorEntry(
        "L1.atomic_edits", "L1_Axiom", "[Axiom-Exact]", "AtomicEdits",
        "`AtomicEdits` (`Refine`, `CoGrow`, `FreezeRetire`, `TakeoverSwap`)",
        "occam_v3/axiom_core.py", "wave40-modular-occam-v3/occam_v3/axiom_core.py", False,
        r"Four conservation-preserving pool mutations + priced retirement handover ($C_{\rm join} = 1/2$) & direct-to-root DPI endpoint guard",
        "Axioms I–III · `RETIRED.md` · `v1`/`f2`/`g3`",
    ),
    OperatorEntry(
        "L1.int4_packed_bits", "L1_Axiom", "[Axiom-Exact]", "int4_packed_bits",
        "`int4_packed_bits`",
        "occam_v3/axiom_core.py", "wave40-modular-occam-v3/occam_v3/axiom_core.py", False,
        "Exact symmetric signed `int4` parameter + exponent + header bit billing (zero float32 bit smuggling)",
        "Axiom II · `f4`/`wave40`",
    ),
    # --- Layer 2A: Write-Locked Statistical & Combinatorial Firewall ---
    OperatorEntry(
        "L2A.solve_ripr", "L2A_Theorem", "[Theorem-Exact]", "solve_ripr",
        "`solve_ripr`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        r"Waterfill–Newton convex-hull Reverse Information Projection ($\mathcal{C}_{\rm cert}$ duality, gap $< 10^{-9}$b; exact $B_\lambda = 0$ on Noisy-TV & switching-mirror mixtures)",
        "`CERTIFIED_EMPOWERMENT.md` (`9c016ac`) · `t8`",
    ),
    OperatorEntry(
        "L2A.restart_supermartingale", "L2A_Theorem", "[Theorem-Exact]", "RestartSupermartingaleR",
        "`RestartSupermartingaleR`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        r"Exact-integer (`UNIT = 2^64`) Ville-safe active incumbent refutation ($0$ float64 ULP drift, $O(\log k)$ shift eviction)",
        "`META_THEORY.md` · `m5`/`t3`/`v06`",
    ),
    OperatorEntry(
        "L2A.dyadic_paid_referee", "L2A_Theorem", "[Theorem-Exact]", "DyadicSwitchbackPaidReferee",
        "`DyadicSwitchbackPaidReferee`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        r"Outward-rounded integer $2^{1/4096}$ (12 `isqrt` steps) + dyadic switchback blocks $L \in \{1,2,4,8,16\}$ with Kraft $\delta_k$ & accountable $\max(Y^{\rm steady}, Y^{\rm full})$",
        "`PAID.md` · `v2`/`h3`",
    ),
    OperatorEntry(
        "L2A.eight_price_width", "L2A_Theorem", "[Theorem-Exact]", "EightPriceWidthTracker",
        "`EightPriceWidthTracker`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        "`31–32` B simultaneous 8-price width envelope retaining held-out bounds across shifting carriers",
        "`LOCAL_PRICE.md` · `wave40`",
    ),
    OperatorEntry(
        "L2A.memory_edit_vs_policy", "L2A_Theorem", "[Theorem-Exact]", "MemoryEditVsPolicyEvaluator",
        "`MemoryEditVsPolicyEvaluator`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        "Separates memory-edit savings from policy-evaluation accuracy (rejects policy-accurate negative-savings edits)",
        "`QUIET_GRID.md` · `wave40`",
    ),
    OperatorEntry(
        "L2A.early_handback_cap", "L2A_Theorem", "[Theorem-Exact]", "EarlyHandbackExposureCap",
        "`EarlyHandbackExposureCap`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", False,
        r"Non-i.i.d. exposure cap ($p_{\rm ref}=7/32, k=3, N_{\rm cap}=24$) bounding false declaration $\le 49/1024$ (`4.54%`) with hard cap $\le 72$",
        "`FIRST_LOSS.md` · `wave40`",
    ),
    OperatorEntry(
        "L2A.two_sided_compression_loss", "L2A_Theorem", "[Theorem-Exact]", "TwoSidedCompressionLossGate",
        "`TwoSidedCompressionLossGate`",
        "organ_sdk/burst_gates.py", "wave41-occam-v31-organ-sdk/organ_sdk/burst_gates.py", False,
        r"Zero-future-sample worst comparison loss $\max_Y[D(X,Y)-D_T(X,Y)] = \max_U \#\{i : X_i \in B_T(U)\}$ & single-sided $\sup_Y[D(X,Y)-D(L,Y)]=D(X,L)$",
        "`BURST.md` (`f546c757`) · `wave41`",
    ),
    OperatorEntry(
        "L2A.continuation_age_gate", "L2A_Theorem", "[Theorem-Exact]", "ContinuationAgeGate",
        "`ContinuationAgeGate`",
        "organ_sdk/burst_gates.py", "wave41-occam-v31-organ-sdk/organ_sdk/burst_gates.py", False,
        r"Zero-prior continuation state retention iff $\exists k\in J, 1\le k-i\le r, a_i+(k-i)<b_k$; exact $N(n)=n+1+\lfloor n^2/4\rfloor$ ($N(126)=4,096=12$b)",
        "`BURST.md` (`f546c757`) · `wave41`",
    ),
    OperatorEntry(
        "L2A.dyadic_phase_refiner", "L2A_Theorem", "[Theorem-Exact]", "DyadicPhaseRefiner",
        "`DyadicPhaseRefiner`",
        "organ_sdk/burst_gates.py", "wave41-occam-v31-organ-sdk/organ_sdk/burst_gates.py", False,
        r"Strict dyadic occupancy-bin refinement ($B \in \{1,2,4,8,16,32,64\}$) ensuring monotone evidence vs non-dyadic boundary regression (`5->6`)",
        "`BURST.md` (`f546c757`) · `wave41`",
    ),
    OperatorEntry(
        "L2A.fixed_share_router", "L2A_Theorem", "[Theorem-Exact]", "FixedShareOrganRouter",
        "`FixedShareOrganRouter`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "wave43-primal-dual-scaling/primal_dual_scaler.py", False,
        r"Positive-integer finite-share mixture ($D=J(N-1)$, `22`b for $J=3,N=748$), deterministic switching regret $\le \log_2 J + s\log_2 D + (n-1-s)\log_2\frac{D}{D-J}$",
        "`ORDERED.md` (`ccd7a972`) · `wave43`",
    ),
    OperatorEntry(
        "L2A.interval_abstention_guard", "L2A_Theorem", "[Theorem-Exact]", "IntervalAbstentionGuard",
        "`IntervalAbstentionGuard` & `ThreeTermTransferLossAuditor`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "wave43-primal-dual-scaling/primal_dual_scaler.py", False,
        r"Minimal retraction $E=(O^+\cap\downarrow N)\uplus(O^-\cap\uparrow P)$, unseen free-interval abstention $[f_-(z), f_+(z)]$, exact 3-term loss $(D-D_L)+(D_L-D_{L,O})+(D_{L,O}-\Delta)$, Myhill–Nerode live bits",
        "`REVISION.md` (`639d9885`) · `wave43`",
        extra_symbols=("ThreeTermTransferLossAuditor",),
    ),
    OperatorEntry(
        "L2A.memory_value_regret", "L2A_Theorem", "[Theorem-Exact]", "MemoryValueRegretGate",
        "`MemoryValueRegretGate`",
        "occam_v3/carriage_deferral_gates.py", "wave44-true-latent-world-model/carriage_deferral_gates.py", False,
        r"Exact non-regression memory value $V(h,b)-V(h)$ on intersected $A_h$, exact $\mathbb{Q}$-saddle minimax regret separating missing past memory from within-past future conflict (`3.36 -> 0.80`), & probe TV lower bound $L_{\rm probe} \ge \frac{ab}{a+b}(1-\operatorname{TV}(P,Q))$",
        "`CARRIAGE.md` (`74b27a69`) · `wave44`",
    ),
    OperatorEntry(
        "L2A.two_deadline_deferral", "L2A_Theorem", "[Theorem-Exact]", "TwoDeadlineDeferralGate",
        "`TwoDeadlineDeferralGate`",
        "occam_v3/carriage_deferral_gates.py", "wave44-true-latent-world-model/carriage_deferral_gates.py", False,
        r"Exact two-deadline contingent deferral deficit $\rho = \min_a \max_z \min_b \max_{w:Z(a,w)=z} D_w(a,b)$, deadline obstruction $E_w(a)+\max_b L_w(a,b) < B_w$, & raw-pair vs ratio-collapse `(00,11)` diagnostic",
        "`DEFERRAL.md` (`160f12cc..2ad6572b`) · `wave44`",
    ),
    OperatorEntry(
        "L2A.expired_calibration_ticket", "L2A_Theorem", "[Theorem-Exact]", "ExpiredCalibrationTicket",
        "`ExpiredCalibrationTicket`",
        "occam_v3/carriage_deferral_gates.py", "wave44-true-latent-world-model/carriage_deferral_gates.py", False,
        r"Premise-preserving 1-use non-renewable post-refutation calibration ticket: permits retired scalar once iff duration ratio $(1+i)(1+v)=(1+j)(1+u)$ agrees with fresh reading, then unconditionally expires",
        "`DEFERRAL.md` (`8c985751`) · `wave44`",
    ),
    # --- Layer 2B: Theory-Motivated Self-Adaptive Probes ---
    OperatorEntry(
        "L2B.primal_dual_pressure", "L2B_Adaptive", "[Adaptive Realization]", "PrimalDualAccuracyPressure",
        "`PrimalDualAccuracyPressure`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "wave43-primal-dual-scaling/primal_dual_scaler.py", True,
        r"Dual multiplier $w_i^{(t+1)}=\mathrm{clip}(w_i^{(t)}+\eta_w\cdot\mathrm{deadband}(e_t-\epsilon_{\rm target},\delta_{\rm hyst}), w_{\min}, w_{\max})$ operationalizing external pressure (`CERTIFIED_EMPOWERMENT.md`) & price sweep (`SHARED_MEMORY.md`); strictly requires multi-step $d_H(Y)$ (per `PERMISSION.md` `52030` myopic-rescue harm proof)",
        "`CERTIFIED_EMPOWERMENT.md`, `SHARED_MEMORY.md`, `PERMISSION.md` · `wave43`",
    ),
    OperatorEntry(
        "L2B.macro_step_snr", "L2B_Adaptive", "[Adaptive Realization]", "AutoMacroStepCalibrator",
        "`AutoMacroStepCalibrator` & `LocalSNRNormalizer`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", True,
        "Cures 1-step full-frame MSE dilution (`wave35` `dmc_cartpole` `bits=0` wall) via multi-step horizon $k$ and local-variance SNR normalization",
        "`wave40` · `wave42/p2`",
        extra_symbols=("LocalSNRNormalizer",),
    ),
    OperatorEntry(
        "L2B.online_mad_premise", "L2B_Adaptive", "[Adaptive Realization]", "OnlineMADPremiseGate",
        "`OnlineMADPremiseGate`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", True,
        "Adaptive median-absolute-deviation calibration curing fixed-threshold jitter collapse (`h1/F3`) while preserving obstruction premise gating (`COMPOSE.md`)",
        "`COMPOSE.md` · `h1`/`wave40`",
    ),
    OperatorEntry(
        "L2B.polar_momentum_guard", "L2B_Adaptive", "[Adaptive Realization]", "PolarMomentumGuard",
        "`PolarMomentumGuard`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", True,
        r"$O(2)$ unsigned-cosine + signed Page-CUSUM 180° flip detector + 1-tick null-hold momentum check (`h2`)",
        "`SWEPT` · `h2`/`wave40`",
    ),
    OperatorEntry(
        "L2B.power_optimal_flag", "L2B_Adaptive", "[Adaptive Realization]", "PowerOptimalFlagSelector",
        "`PowerOptimalFlagSelector`",
        "occam_v3/referee_probe.py", "wave40-modular-occam-v3/occam_v3/referee_probe.py", True,
        "Finite-cohort exact power optimization over candidate flags (beats naive max-separation; preserves stratified context)",
        "`AVERTED.md` · `wave40`",
    ),
    # --- Layer 3: Purely Emergent Organs & Empirical Backends ---
    OperatorEntry(
        "L3.emergent_world_organ", "L3_Emergent", "[Emergent Backend]", "EmergentWorldOrgan",
        "`Int4QuantizedDynamics` & `EmergentWorldOrgan`",
        "occam_v3/emergent_organs.py", "wave40-modular-occam-v3/occam_v3/emergent_organs.py", True,
        r"Contrast-split sensory topology from scalar root $W^{(0)}$, frozen `8b` reflexes, on-demand `int4` dynamics + preserved $D_{\rm res}$",
        "`wave40` (`occam_v3/emergent_organs.py`)",
        extra_symbols=("Int4QuantizedDynamics",),
    ),
    OperatorEntry(
        "L3.organ_capsule", "L3_Emergent", "[Emergent Backend]", "OrganCapsule",
        "`OrganCapsule` (Tier 0 `8b` / Tier 1 RLS->`int4` / Tier 2 local-BP->`int4` freeze)",
        "organ_sdk/organ_spec.py", "wave41-occam-v31-organ-sdk/organ_sdk/organ_spec.py", True,
        "5-layer portable organ contour (port signature, thin gauge, exact bit bill, attached R-guard, frozen int4 weights + residual hook)",
        "`wave41` (`organ_sdk/organ_spec.py`)",
        extra_symbols=("Tier0ReflexOrgan", "Tier1AnalyticalRLSOrgan", "Tier2LocalNeuralOrgan"),
    ),
    OperatorEntry(
        "L3.organ_bank", "L3_Emergent", "[Emergent Backend]", "OrganBank",
        "`OrganBank` & `OrganRuntime`",
        "organ_sdk/organ_bank.py", "wave41-occam-v31-organ-sdk/organ_sdk/organ_bank.py", True,
        r"Bind-before-grow cross-scene transfer bank with thin gauge fitting, zero-forgetting $D_{\rm res}$ patch, and `R`-refuted peel-back",
        "`wave41` (`organ_sdk/organ_bank.py`)",
        extra_symbols=("OrganRuntime",),
    ),
    OperatorEntry(
        "L3.multiscale_neural_organ", "L3_Emergent", "[Emergent Backend]", "MultiScaleGrowingNeuralOrgan",
        "`MultiScaleGrowingNeuralOrgan`",
        "benchmarks/primal_dual_scaling/primal_dual_scaler.py", "wave43-primal-dual-scaling/primal_dual_scaler.py", True,
        "Dynamic depth+width PyTorch residual block growth from `0` neurons up to `B_core` under primal-dual accuracy pressure",
        "`wave43` (`benchmarks/primal_dual_scaling/primal_dual_scaler.py`)",
    ),
    OperatorEntry(
        "L3.unified_pusht_agent", "L3_Emergent", "[Emergent Backend]", "OccamUnifiedPushTAgent",
        "`OccamUnifiedPushTAgent` (`441` lines)",
        "benchmarks/official_gym_pusht/occam_unified_core.py", "wave42-ironclad-third-party-proof/p1-official-gym-pusht/occam_unified_core.py", True,
        "Compact readable unified engine for unmodified official `gym_pusht/PushT-v0` A/B proof (zero-GT AST audited)",
        "`wave42/p1` (`benchmarks/official_gym_pusht/`)",
    ),
    OperatorEntry(
        "L3.official_dmc_agent", "L3_Emergent", "[Emergent Backend]", "OccamDMCAgent",
        "`OccamDMCAgent` & `OccamVisualFirewall` (`445` lines)",
        "benchmarks/official_dmc_closed_loop/occam_dmc_core.py", "wave42-ironclad-third-party-proof/p2-official-dmc-closed-loop/occam_dmc_core.py", True,
        "Compact readable unified engine for unmodified official `dm_control` MuJoCo closed-loop A/B proof (zero-`qpos/qvel` AST audited)",
        "`wave42/p2` (`benchmarks/official_dmc_closed_loop/`)",
        extra_symbols=("OccamVisualFirewall",),
    ),
)


def detect_layout(root: Path) -> str:
    if (root / "occam_v3" / "axiom_core.py").is_file():
        return "oss"
    if (root / "wave40-modular-occam-v3" / "occam_v3" / "axiom_core.py").is_file():
        return "local"
    raise FileNotFoundError(f"Cannot locate occam_v3/axiom_core.py under {root}")


def _resolve_rel(entry: OperatorEntry, layout: str) -> str:
    return entry.oss_path if layout == "oss" else entry.local_path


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


def audit_registry(root: Path) -> dict:
    layout = detect_layout(root)
    l1_rel = "occam_v3/axiom_core.py" if layout == "oss" else "wave40-modular-occam-v3/occam_v3/axiom_core.py"
    l1_imports = _imported_modules(root / l1_rel)
    illegal = sorted(set(l1_imports) - L1_ALLOWED_IMPORTS)
    errors: list[str] = []
    if illegal:
        errors.append(f"Layer 1 axiom_core.py illegal imports: {illegal}")

    seen_ids: set[str] = set()
    sym_cache: dict[Path, set[str]] = {}
    symbols_verified = 0
    for entry in OPERATOR_REGISTRY:
        if entry.op_id in seen_ids:
            errors.append(f"Duplicate op_id: {entry.op_id}")
        seen_ids.add(entry.op_id)
        if entry.layer not in VALID_LAYERS:
            errors.append(f"Invalid layer {entry.layer} for {entry.op_id}")
        if entry.layer in ("L1_Axiom", "L2A_Theorem") and entry.mutable_online:
            errors.append(f"Write-locked operator {entry.op_id} marked mutable_online=True")
        rel = _resolve_rel(entry, layout)
        py_path = root / rel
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
    if errors:
        raise RuntimeError("Operator registry audit failed:\n  - " + "\n  - ".join(errors))
    return {
        "layout": layout,
        "l1_imports": [m for m in l1_imports if m != "__future__"],
        "operators_total": len(OPERATOR_REGISTRY),
        "symbols_verified": symbols_verified,
        "layer_counts": {
            layer: sum(1 for e in OPERATOR_REGISTRY if e.layer == layer) for layer in VALID_LAYERS
        },
    }


def render_json(audit: dict) -> str:
    payload = {
        "schema_version": "1.0",
        "author": "XiaontOVO",
        "ai_assistance": ["GPT-6.3 (via Codex)", "Gemini 4 Neon (via Antigravity)"],
        "audit": {k: audit[k] for k in ("l1_imports", "operators_total", "symbols_verified", "layer_counts")},
        "operators": [asdict(e) for e in OPERATOR_REGISTRY],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def render_markdown(audit: dict) -> str:
    by_layer = {layer: [e for e in OPERATOR_REGISTRY if e.layer == layer] for layer in VALID_LAYERS}
    lines = [
        "# OCCAM-FLOW Theory-to-Operator Provenance Map",
        "",
        "> **Auto-generated & AST-verified** by [`operator_registry.py`](operator_registry.py) (`python -I -B operator_registry.py --check`, "
        f"`{audit['operators_total']}` operators · `{audit['symbols_verified']}` AST-verified symbols · Layer 1 imports `{audit['l1_imports']}`).",
        "",
        "This map explicitly separates **exact axiom/theorem operators** from **theory-motivated adaptive probes** and **emergent/engineering organ backends**, "
        "so every code primitive in `OCCAM-FLOW` traces unambiguously to its mathematical origin (with zero conflation between formal theorems and heuristic implementations).",
        "",
        "- **Author:** `XiaontOVO`",
        "- **AI-Assistance Provenance:** `GPT-6.3 (via Codex)` assisted in companion formal theoretical derivations (`META_THEORY.md`, `GROWTH_BY_CONTINUATION.md`, `CERTIFIED_EMPOWERMENT.md`, `RESERVING_CAPACITY.md`, `SHARED_MEMORY.md`, `PAID.md`, `RETIRED.md`, `LOCAL_PRICE.md`, `QUIET_GRID.md`, `AVERTED.md`, `FIRST_LOSS.md`, `BURST.md`, `ORDERED.md`, `REVISION.md`, `PERMISSION.md`, `CARRIAGE.md`, `DEFERRAL.md`); `Gemini 4 Neon (via Antigravity)` assisted in architectural synthesis, Layer 1–3 implementation, cold-verified benchmarks, and manuscript preparation.",
        "- **Machine-Readable Catalog:** [`operator_registry.json`](operator_registry.json)",
        "",
        "---",
        "",
        "## 1. Layer 1 — Permanently Frozen Axiom Core (`occam_v3/axiom_core.py`, `[Axiom-Exact]`)",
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
        "Structurally immutable to Layer 3 & Meta (`mutable_online = false`, enforced by `assert_redlines_intact` and AST audit; `g3/F1` proves relaxing it causes `97.6%` self-deception).",
        "",
        "| Operator / Class | Status | Exact Mathematical Law / Guarantee | Primary Theory Source |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for e in by_layer["L2A_Theorem"]:
        lines.append(f"| {e.display_name} | `{e.status}` | {e.law_or_role} | {e.theory_source} |")
    lines += [
        "", "---", "",
        "## 3. Layer 2B — Theory-Motivated Self-Adaptive Probes (`[Adaptive Realization]`)",
        "",
        "Safe online calibration surfaces tuned by experiments (`mutable_online = true`). They **propose** candidates or set demand weights, and **NEVER** weaken Layer 2A red-lines.",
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
    parser = argparse.ArgumentParser(description="OCCAM-FLOW Theory-to-Operator Registry & AST Auditor")
    parser.add_argument("--write", action="store_true", help="Audit and regenerate operator_registry.json + THEORY_TO_OPERATOR_MAP.md")
    parser.add_argument("--check", action="store_true", help="Audit AST and verify generated files have zero drift (default)")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    audit = audit_registry(root)
    expected_json = render_json(audit)
    expected_md = render_markdown(audit)
    json_path = root / "operator_registry.json"
    md_path = root / "THEORY_TO_OPERATOR_MAP.md"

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
        f"symbols={audit['symbols_verified']} l1_imports={audit['l1_imports']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
