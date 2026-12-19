"""OCCAM-FLOW v5: Clean-Slate 5-Primitive Self-Refuting World Model Architecture.

Derived directly from the 6 Master Laws (C42-C47) and 5 Physics-Grounded Engineering
Contracts (W1-W5) documented in `research/Meta/GRAND_CLOSURE_THEOREM.md`.

Pure-Stdlib Write-Locked Core (Zero numpy/scipy/torch):
  1. ImmutableKernel             (immutable_kernel.py)    — K_port, K_ledg, K_ref
  2. UnifiedLyapunovLedger / OrganDAGLedger (lyapunov_ledger.py) — C42 + C46
  3. CausalQuotientCell          (quotient_cell.py)       — C43 Space-Time Duality
  4. CertifiedImaginationPlanner (imagination_planner.py) — C44 4-Way Arbiter + R-Interrupt
  5. PortBridge / NeuralInt4ContractAuditor (port_bridge.py) — C45 I1-I4 + C47 Priors
  6. CompactPoolIndex / BootstrapApoptosisManager (bootstrap_apoptosis.py) — O(1) Pool + L3 Apoptosis

Physics-Grounded PyTorch/CUDA Realization & Vectorized Systems Engines (lazy-imported):
  - OccamV5WorldModel (world_model_v5.py)
  - PackedOrganArena / pack_int4_tensor / unpack_int4_tensor (packed_int4_arena.py)
  - VectorizedEpisodicArena / VectorizedTDLambdaCritic (vectorized_memory_critic.py)
"""

from .bootstrap_apoptosis import (
    BootstrapApoptosisManager,
    BootstrapRecord,
    CompactPoolIndex,
    FLAG_ACTIVE,
    FLAG_FROZEN,
    FLAG_PROTECTED_KERNEL,
    FLAG_TOPOLOGY,
    PROTECTED_KERNEL_IDS,
)
from .imagination_planner import CertifiedImaginationPlanner, FourWayTickArbiter, SchedulerState
from .immutable_kernel import (
    AtomicEdits,
    EditResult,
    FlatBitPool,
    FlowRecord,
    ImmutableKernel,
    LedgerJ,
    PortTick,
    RestartSupermartingaleR,
    int4_packed_bits,
    solve_ripr,
)
from .lyapunov_ledger import (
    DAGOrganNode,
    EditDecision,
    LedgerPrices,
    ModuleCandidate,
    OrganDAGLedger,
    UnifiedLyapunovLedger,
)
from .port_bridge import NeuralInt4ContractAuditor, PhysicsPriorSpec, PortBridge
from .quotient_cell import CausalQuotientCell, QuotientCellSpec

__all__ = [
    "AtomicEdits",
    "BootstrapApoptosisManager",
    "BootstrapRecord",
    "CausalQuotientCell",
    "CertifiedImaginationPlanner",
    "CompactPoolIndex",
    "DAGOrganNode",
    "EditDecision",
    "EditResult",
    "FLAG_ACTIVE",
    "FLAG_FROZEN",
    "FLAG_PROTECTED_KERNEL",
    "FLAG_TOPOLOGY",
    "FlatBitPool",
    "FlowRecord",
    "FourWayTickArbiter",
    "ImmutableKernel",
    "LedgerJ",
    "LedgerPrices",
    "ModuleCandidate",
    "NeuralInt4ContractAuditor",
    "OrganDAGLedger",
    "PROTECTED_KERNEL_IDS",
    "PhysicsPriorSpec",
    "PortBridge",
    "PortTick",
    "QuotientCellSpec",
    "RestartSupermartingaleR",
    "SchedulerState",
    "UnifiedLyapunovLedger",
    "int4_packed_bits",
    "solve_ripr",
]
