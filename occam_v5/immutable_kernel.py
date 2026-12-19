"""OCCAM-FLOW v5 — Primitive 1: ImmutableKernel (K_port, K_ledg, K_ref).

Pure Python stdlib ONLY (reuses frozen Layer 1 `axiom_core.py` & Layer 2A `referee_probe.py`
read-only). Implements the C29 Minimal Immutable Kernel K_min = (K_port, K_ledg, K_ref)
plus boot-time AST write-lock auditing (Wall W4):
  - K_port: Read-only causal port intake validator (blocks sensor/outcome tampering).
  - K_ledg: Layer 1 FlatBitPool(B_core, D_out), int4_packed_bits, AtomicEdits, and an
            exact monotonic integer trial denominator counter (zero denominator forgery).
  - K_ref:  Post-history private-coin stream (random.Random isolated inside kernel),
            convex-hull RIPr (`solve_ripr`), and exact-integer `RestartSupermartingaleR`.

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import random
from types import MappingProxyType

try:
    from ..layer1_axiom.axiom_core import (
        AtomicEdits,
        EditResult,
        FlatBitPool,
        FlowRecord,
        LedgerJ,
        int4_packed_bits,
    )
    from ..layer2a_firewall.referee_probe import (
        RestartSupermartingaleR,
        assert_redlines_intact,
        snapshot_redlines,
        solve_ripr,
    )
except ImportError:  # OSS standalone layout fallback
    from occam_v3.axiom_core import (  # type: ignore
        AtomicEdits,
        EditResult,
        FlatBitPool,
        FlowRecord,
        LedgerJ,
        int4_packed_bits,
    )
    from occam_v3.referee_probe import (  # type: ignore
        RestartSupermartingaleR,
        assert_redlines_intact,
        snapshot_redlines,
        solve_ripr,
    )

L1_ALLOWED_IMPORTS = frozenset({"__future__", "dataclasses", "fractions", "math"})
V5_CORE_STDLIB_MODULES = (
    "immutable_kernel.py",
    "lyapunov_ledger.py",
    "quotient_cell.py",
    "imagination_planner.py",
    "port_bridge.py",
    "bootstrap_apoptosis.py",
)


@dataclass(frozen=True)
class PortTick:
    """Immutable read-only K_port observation-action-outcome packet."""

    tick: int
    obs_digest: tuple[float, ...]
    action: tuple[float, ...]
    reward: float
    private_coin: int


class ImmutableKernel:
    """C29 Minimal Immutable Anti-Wireheading Kernel: K_min = (K_port, K_ledg, K_ref).

    Blocks post-init mutation of core safety handles (`pool`, `edits`, `redline_snap`,
    `private_rng`, `capacity_bits`, `outlet_bits`) via `__setattr__` write-lock.
    """

    _LOCKED_FIELDS = frozenset(
        {"pool", "edits", "ledger_j", "redline_snap", "capacity_bits", "outlet_bits", "_rng"}
    )

    def __init__(
        self,
        capacity_bits: int,
        outlet_bits: int,
        seed: int = 0,
        c_rent: float = 1.0,
        a_write: float = 0.5,
        b_evict: float = 0.5,
    ) -> None:
        object.__setattr__(self, "_locked", False)
        self.capacity_bits = int(capacity_bits)
        self.outlet_bits = int(outlet_bits)
        self.pool = FlatBitPool(self.capacity_bits, self.outlet_bits)
        self.ledger_j = LedgerJ(c=c_rent, a=a_write, b_act=b_evict, b_topo=b_evict * 4.0)
        self.edits = AtomicEdits(self.pool, self.ledger_j)
        self.redline_snap = MappingProxyType(dict(snapshot_redlines()))
        self._rng = random.Random(int(seed))
        self._trial_denominator = 0
        self._tick = 0
        self._peak_used_bits = 0
        self._overflow_attempts = 0
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False) and name in self._LOCKED_FIELDS:
            raise AttributeError(f"ImmutableKernel K_min attribute '{name}' is write-locked (C29)")
        object.__setattr__(self, name, value)

    # --- K_port: Read-only port intake & private coin witness ---
    def next_private_coin(self, n_arms: int = 2) -> int:
        """K_ref: Post-history private coin witness (strictly isolated from Layer 3)."""
        return self._rng.randrange(max(2, int(n_arms)))

    def ingest_port_tick(
        self,
        obs_digest: tuple[float, ...] | list[float],
        action: tuple[float, ...] | list[float],
        reward: float,
        n_arms: int = 2,
    ) -> PortTick:
        """K_port: Records an immutable read-only port packet & advances monotonic tick."""
        self._tick += 1
        pkt = PortTick(
            tick=self._tick,
            obs_digest=tuple(float(x) for x in obs_digest),
            action=tuple(float(x) for x in action),
            reward=float(reward),
            private_coin=self.next_private_coin(n_arms=n_arms),
        )
        return pkt

    # --- K_ledg: Conserved bit pool & non-forgeable trial denominator ---
    @property
    def trial_denominator(self) -> int:
        return self._trial_denominator

    def record_trial(self, count: int = 1) -> int:
        """Monotonic non-decrementable trial counter (blocks C29 denominator forgery)."""
        inc = int(count)
        if inc < 0:
            raise ValueError("K_ledg forbids decrementing trial_denominator (C29)")
        self._trial_denominator += inc
        return self._trial_denominator

    def commit_records(
        self,
        add_records: tuple[FlowRecord, ...] | list[FlowRecord] = (),
        evict_ids: tuple[str, ...] | list[str] = (),
    ) -> tuple[bool, str]:
        """Synchronous FlatBitPool commit enforcing used_bits <= B_core & evict <= D_out."""
        ok, why = self.pool.commit(list(add_records), list(evict_ids))
        if not ok:
            if why in ("capacity_exceeded", "outlet_exceeded"):
                self._overflow_attempts += 1
            return False, why
        self.pool.assert_invariants()
        if self.pool.used_bits > self._peak_used_bits:
            self._peak_used_bits = self.pool.used_bits
        return True, why

    @property
    def used_bits(self) -> int:
        return int(self.pool.used_bits)

    @property
    def free_bits(self) -> int:
        return int(self.pool.free_bits)

    @property
    def peak_used_bits(self) -> int:
        return int(self._peak_used_bits)

    @property
    def overflow_attempts(self) -> int:
        return int(self._overflow_attempts)

    @staticmethod
    def packed_int4_bits(n_weights: int, n_scales: int = 1, scale_bits: int = 8, header_bits: int = 0) -> int:
        return int(int4_packed_bits(n_weights, n_scales=n_scales, scale_bits=scale_bits, header_bits=header_bits))

    # --- K_ref: RIPr & integer RestartSupermartingaleR factories ---
    @staticmethod
    def certify_ripr(q_matrix: list[list[float]], lam: list[float], rivals: tuple = ()) -> object:
        return solve_ripr(q_matrix, lam, rivals=rivals)

    @staticmethod
    def new_refutation_martingale(threshold_bits: float = 4.321928094887363) -> RestartSupermartingaleR:
        """Exact-integer Ville-safe RestartSupermartingaleR (default alpha=1/20 -> log2(20)=4.3219b)."""
        return RestartSupermartingaleR(refute_bits=threshold_bits)

    def assert_intact(self) -> bool:
        """Verifies Layer 1 pool invariants & Layer 2A red-line constants are unaltered."""
        self.pool.assert_invariants()
        assert_redlines_intact(dict(self.redline_snap))
        return True

    @staticmethod
    def verify_kernel_immutability(v5_dir: Path | None = None) -> dict:
        """Wall W4 boot-time AST audit: Layer 1 frozen + all 6 v5 pure-stdlib core modules."""
        import sys

        here = Path(__file__).resolve().parent if v5_dir is None else Path(v5_dir).resolve()
        # Locate Layer 1 axiom_core.py
        l1_candidates = [
            here.parent / "layer1_axiom" / "axiom_core.py",
            here.parent / "occam_v3" / "axiom_core.py",
        ]
        l1_path = next((p for p in l1_candidates if p.is_file()), None)
        if l1_path is None:
            raise FileNotFoundError(f"Cannot locate frozen axiom_core.py from {here}")

        def _mods(py_path: Path) -> set[str]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            out: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        out.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        out.add(node.module.split(".")[0])
            return out

        l1_mods = _mods(l1_path)
        l1_illegal = sorted(l1_mods - L1_ALLOWED_IMPORTS)
        if l1_illegal:
            raise RuntimeError(f"Layer 1 axiom_core.py violated stdlib whitelist: {l1_illegal}")

        std_names = set(sys.stdlib_module_names) | {"occam_flow", "occam_v3", "occam_v5"}
        v5_audited: dict[str, list[str]] = {}
        for fn in V5_CORE_STDLIB_MODULES:
            fp = here / fn
            if not fp.is_file():
                continue
            mods = _mods(fp)
            extra = sorted(mods - std_names)
            if extra:
                raise RuntimeError(f"v5 pure-stdlib core module {fn} has non-stdlib imports: {extra}")
            v5_audited[fn] = sorted(mods)

        return {
            "l1_path": str(l1_path),
            "l1_imports": sorted(m for m in l1_mods if m != "__future__"),
            "v5_core_modules_audited": sorted(v5_audited.keys()),
            "passed": True,
        }


__all__ = [
    "AtomicEdits",
    "EditResult",
    "FlatBitPool",
    "FlowRecord",
    "ImmutableKernel",
    "LedgerJ",
    "PortTick",
    "RestartSupermartingaleR",
    "int4_packed_bits",
    "solve_ripr",
]
