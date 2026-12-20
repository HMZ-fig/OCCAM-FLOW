"""OCCAM-FLOW v5.8 Trunk 4 (Layer 3) — Balanced Flow-Tree Evolution & Shadow Lifecycle (Zero-GT).

[Theory: THEORY_TAKEOVER_TREE.md Trunk 4; T-E2 4-Phase Homotopy & Anti-Thrashing;
 T-E4 Exact O(|T|) Tree DP, Water-Filling & Whittle Eviction; T-E3 Fix B4 recent-tail shift adapt]
Strict downward DAG top layer: consumes immutable L2A AuditSignal packets to orchestrate
L2B flow engines, 4-phase shadow takeover, Hibernate-before-Apoptose, and multi-bank routing.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parent / "v5.7"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V57_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flow_takeover_tree import FlowNode, FlowTakeoverTree  # noqa: E402
import l1_kernel as l1  # noqa: E402
from l2a_flow_auditor import AuditSignal, L2AFlowAuditor  # noqa: E402
from l2b_flow_engines import V58FlowWorldModel  # noqa: E402
from v57_components import ResidualRSSMShift  # noqa: E402


@dataclass
class ShadowTakeoverSlot:
    """4-Phase Shadow Takeover Homotopy Controller with Kraft Dwell-Time Anti-Thrashing.

    [Theory: T-E2 Sec 2(c) & Sec 3]
    Phases: SHADOW (beta=0) -> VILLE_AUDIT -> SOFT_HANDOFF (beta: 0->1) -> ACTIVE (beta=1).
    """
    parent_id: str
    ramp_steps: int = 4
    min_dwell_steps: int = 10
    phase: str = "SHADOW"       # SHADOW | VILLE_AUDIT | SOFT_HANDOFF | ACTIVE | REVERTED
    beta: float = 0.0
    dwell_ticks: int = 0
    switches: int = 0

    def advance(self, g1_ready: bool, ville_certified: bool, sentinel_alarm: bool):
        """Advance homotopy state machine; returns updated (phase, beta)."""
        if sentinel_alarm:
            if self.phase in ("SOFT_HANDOFF", "ACTIVE"):
                self.switches += 1
            self.phase = "REVERTED"
            self.beta = 0.0
            self.dwell_ticks = 0
            return self.phase, self.beta

        if self.phase == "SHADOW":
            self.beta = 0.0
            if g1_ready:
                self.phase = "VILLE_AUDIT"
        elif self.phase == "VILLE_AUDIT":
            self.beta = 0.0
            if ville_certified:
                self.phase = "SOFT_HANDOFF"
                self.beta = 1.0 / max(1, int(self.ramp_steps))
        elif self.phase == "SOFT_HANDOFF":
            step = 1.0 / max(1, int(self.ramp_steps))
            self.beta = min(1.0, self.beta + step)
            if self.beta >= 1.0 - 1e-9:
                self.beta = 1.0
                self.phase = "ACTIVE"
                self.dwell_ticks = 0
                self.switches += 1
        elif self.phase == "ACTIVE":
            self.beta = 1.0
            self.dwell_ticks += 1
        return self.phase, round(self.beta, 4)

    def can_economic_revert(self):
        """Anti-Thrashing guard (T-E2): forbid non-emergency revert before min_dwell_steps."""
        return self.phase == "ACTIVE" and self.dwell_ticks >= self.min_dwell_steps


class V58EvolutionController:
    """Layer-3 Evolution Orchestrator uniting FlowTakeoverTree, Shadow Homotopy & Shift Organ.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 4; T-E2..T-E4]
    """

    def __init__(self, wm: V58FlowWorldModel, auditor: L2AFlowAuditor, tree: FlowTakeoverTree):
        self.wm = wm
        self.auditor = auditor
        self.tree = tree
        self.slots = {}
        self.shift_organ = None
        self.events = []

    def register_shadow_slot(self, parent_id: str, ramp_steps=4, min_dwell_steps=10):
        """Attach a 4-phase shadow takeover slot to an internal tree node."""
        slot = ShadowTakeoverSlot(parent_id=parent_id, ramp_steps=ramp_steps, min_dwell_steps=min_dwell_steps)
        self.slots[parent_id] = slot
        return slot

    def step_evolution(self, signal: AuditSignal, parent_id: str, new_branch_bits: int = 0):
        """Consume immutable L2A AuditSignal and execute Tree DP + Shadow Takeover + Lifecycle."""
        slot = self.slots.get(parent_id) or self.register_shadow_slot(parent_id)
        node = next((n for n in self.tree._walk(self.tree.root) if n.node_id == parent_id), None)
        g1_ready = bool(node is not None and self.tree._all_live_descendants_converged(node))
        sentinel_hit = bool(signal.sentinel_rollback_id == parent_id)

        phase, beta = slot.advance(
            g1_ready=g1_ready,
            ville_certified=bool(signal.takeover_cert),
            sentinel_alarm=sentinel_hit,
        )

        action = {"parent_id": parent_id, "phase": phase, "beta": beta, "route": signal.flow_diag.route}
        if sentinel_hit:
            restored = self.tree.sentinel_rollback(parent_id)
            action["lifecycle"] = {"event": "SENTINEL_ROLLBACK", "restored": restored}
            self.events.append(action)
        elif phase == "ACTIVE" and beta >= 1.0 - 1e-9 and node is not None:
            node.ville_certified = True
            dp_res = self.tree.optimize_dp()
            if dp_res["decisions"].get(parent_id) == "TAKEOVER":
                life = self.tree.apply_takeover_lifecycle(parent_id, new_branch_bits=new_branch_bits)
                action["lifecycle"] = life
                self.events.append(action)
        return action

    def adapt_shift_recent_only(self, rgb_buf, window=2048, n_steps=30, batch_size=16, lr=1e-3):
        """Train ResidualRSSMShift strictly on recent-tail frames (Fix B4) with 0.0 base drift!

        [Theory: C29; C38 zero forgetting; T-P5; T-E3 Fix B3/B4]
        Re-arms L2A OnlineShiftDetectorV58 via on_adaptation_committed(...) on completion.
        """
        base = self.wm.base
        dev = self.wm.device
        if self.shift_organ is None:
            self.shift_organ = ResidualRSSMShift(base.h_dim + base.z_flat + base.act_dim, base.h_dim, hidden=128).to(dev)
            # Verify shift organ fits inside L1 FlatBitPool
            s_bits = l1.count_v58_bits(self.shift_organ)
            bd = self.wm.plugin_bit_breakdown()
            if bd["total_v58"] + s_bits > int(base.pool.capacity_bits):
                self.shift_organ = None
                raise MemoryError(f"Shift organ overflow: {bd['total_v58']} + {s_bits} > {base.pool.capacity_bits}")

        # Freeze ALL base parameters during shift organ adaptation -> exact 0.0 base drift!
        base_flags = []
        for mod, _, _ in base._module_quant_specs():
            if mod is None:
                continue
            for p in mod.parameters():
                base_flags.append((p, p.requires_grad))
                p.requires_grad_(False)

        opt = torch.optim.AdamW(self.shift_organ.parameters(), lr=float(lr))
        post_mses = []
        try:
            for _ in range(int(n_steps)):
                obs_u8, acts, _rews, _starts = l1.sample_recent_rgb(
                    rgb_buf, window=int(window), batch_size=int(batch_size), horizon=4, device=dev,
                )
                with torch.no_grad():
                    x = obs_u8.float() / 255.0
                    bs, t_len = x.shape[0], x.shape[1]
                    emb = base._encode_frames(x.reshape(bs * t_len, -1, 64, 64)).reshape(bs, t_len, -1)
                    h = torch.zeros((bs, base.h_dim), device=dev)
                    z = torch.zeros((bs, base.z_flat), device=dev)
                    h_list, z_list, target_h = [], [], []
                    for t in range(t_len - 1):
                        h_next = base._step_cell(z, acts[:, t], h)
                        p_logits = base._post_logits(h_next, emb[:, t + 1])
                        z_next = F.softmax(p_logits.reshape(bs, base.n_cats, base.n_classes), dim=-1).reshape(bs, -1)
                        h_list.append(h)
                        z_list.append(z)
                        target_h.append(h_next)
                        h, z = h_next, z_next
                opt.zero_grad(set_to_none=True)
                loss = 0.0
                for h_cur, z_cur, a_cur, h_tgt in zip(h_list, z_list, [acts[:, t] for t in range(len(h_list))], target_h):
                    dh = self.shift_organ(torch.cat([h_cur, z_cur], dim=-1), a_cur)
                    loss = loss + F.mse_loss(h_cur + dh, h_tgt)
                loss = loss / max(1, len(h_list))
                loss.backward()
                opt.step()
                post_mses.append(float(loss.detach().item()))
        finally:
            for p, fl in base_flags:
                p.requires_grad_(fl)

        # Re-arm L2A shift detector on post-adaptation residuals (Fix B3!)
        self.auditor.shift_detector.on_adaptation_committed(post_mses)
        return {"steps": int(n_steps), "final_mse": round(post_mses[-1], 6), "adapt_epochs": self.auditor.shift_detector.adapt_epochs}
