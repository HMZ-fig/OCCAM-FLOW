"""OCCAM-FLOW v5.9 Trunk 4 (Layer 3) — Live 3-Move Flow-Tree Evolver (Zero-GT).

[Theory: theory_tree/04_evolution_and_lifecycle/ + PROTOTYPE_FACTOR_MERGE_THEOREM.md;
 T-E2 4-Phase Shadow Takeover; T-E4 Exact O(|T|) DP, Water-Filling & Whittle Eviction]
Strict downward DAG top layer for v5.9: orchestrates ALL 3 atomic tree moves:
  1. SPLIT (Vertical Down): Controllability-gated Best-First Water-Filling
  2. COLLAPSE (Vertical Up): Dual-Gate pure-int Ville Shadow Takeover + Hibernate-before-Apoptose
  3. FACTOR / MERGE (Horizontal Across): Hoist duplicate subtrees to immutable OrganBank +
     zero-forgetting Copy-on-Write detach on single-site shift!
"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_VERSIONS = _HERE.parent
for _p in (str(_HERE), str(_VERSIONS / "v5.8"), str(_VERSIONS / "v5.7"), str(_VERSIONS / "v5.3")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flow_takeover_tree import FlowNode, FlowTakeoverTree  # noqa: E402
import l1_multilane_kernel as l1  # noqa: E402
from l2a_diagnostic_router import BranchGateDecision, L2ADiagnosticRouter  # noqa: E402
from l2b_adaptive_wm import V59AdaptiveWorldModel  # noqa: E402
from l3_evolution_organs import ShadowTakeoverSlot  # noqa: E402
from v57_components import ResidualRSSMShift  # noqa: E402


class V59ThreeMoveEvolver:
    """Layer-3 orchestrator executing SPLIT + COLLAPSE + FACTOR/MERGE + recent-tail shift adapt.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 4; PROTOTYPE_FACTOR_MERGE_THEOREM.md Sec 2-5]
    """

    def __init__(self, wm: V59AdaptiveWorldModel, router: L2ADiagnosticRouter, tree: FlowTakeoverTree):
        self.wm = wm
        self.router = router
        self.tree = tree
        self.slots = {}
        self.shift_organ = None
        self.history_events = []

    def step_diagnostic_routing(self, x_seq, a_seq, patch_blocks=None, ema_nz_reward=1.0):
        """Invoke read-only L2A FlowDiagnosticProbe and apply returned BranchGateDecision to L2B."""
        gate = self.router.route_branches(x_seq, a_seq, patch_blocks=patch_blocks, ema_nz_reward=ema_nz_reward)
        applied = self.wm.apply_l2a_gate(gate)
        return gate, applied

    def propose_balanced_split(self, candidates):
        """Move 1 (Vertical SPLIT): Controllability-gated Best-First Water-Filling."""
        return self.tree.select_balanced_split(candidates)

    def step_vertical_takeover(self, parent_id: str, eps_take_bits: float, delta_r_saved_bits: float,
                               edit_plus_model_bits: int, cross_scale_ok: bool = True,
                               sentinel_res_mse=None, new_branch_bits: int = 0):
        """Move 2 (Vertical COLLAPSE): Pure-int UNIT_64 Ville audit + 4-phase homotopy + Hibernate/Rollback."""
        slot = self.slots.get(parent_id)
        if slot is None:
            slot = ShadowTakeoverSlot(parent_id=parent_id, ramp_steps=3, min_dwell_steps=5)
            self.slots[parent_id] = slot

        node = next((n for n in self.tree._walk(self.tree.root) if n.node_id == parent_id), None)
        g1_ready = bool(node is not None and self.tree._all_live_descendants_converged(node))
        cert, e_log2 = self.router.takeover_auditor.observe_takeover_pair(
            parent_id, eps_take_bits, delta_r_saved_bits, edit_plus_model_bits,
            horizon_n=self.tree.horizon_n, cross_scale_ok=cross_scale_ok,
        )
        sent_alarm = False
        if sentinel_res_mse is not None:
            sent_alarm = self.router.takeover_auditor.tick_sentinel(parent_id, sentinel_res_mse, force_wake=True)

        phase, beta = slot.advance(g1_ready=g1_ready, ville_certified=cert, sentinel_alarm=sent_alarm)
        ev = {"move": "COLLAPSE", "parent_id": parent_id, "phase": phase, "beta": beta, "e_log2": e_log2}
        if sent_alarm:
            ev["rollback_restored"] = self.tree.sentinel_rollback(parent_id)
            self.history_events.append(ev)
        elif phase == "ACTIVE" and beta >= 1.0 - 1e-9 and node is not None:
            node.ville_certified = True
            if self.tree.optimize_dp()["decisions"].get(parent_id) == "TAKEOVER":
                ev["lifecycle"] = self.tree.apply_takeover_lifecycle(parent_id, new_branch_bits=new_branch_bits)
                self.history_events.append(ev)
        return ev

    def step_horizontal_factor(self, proto_id: str, node_ids, proto_bits: int, eps_merge_by_id, eps_max=0.05):
        """Move 3 (Horizontal FACTOR/MERGE): Hoist duplicate sites to immutable OrganBank library L."""
        res = self.tree.factor_merge_prototypes(proto_id, node_ids, proto_bits, eps_merge_by_id, eps_max=eps_max)
        if res.get("merged"):
            self.history_events.append({"move": "FACTOR_MERGE", **res})
        return res

    def step_cow_detach(self, node_id: str, local_residual_bits: int):
        """Zero-forgetting Copy-on-Write detach on single-site shift (0 impact on shared prototype!)."""
        res = self.tree.copy_on_write_detach(node_id, local_residual_bits=local_residual_bits)
        if res.get("detached"):
            self.history_events.append({"move": "COW_DETACH", **res})
        return res

    def adapt_shift_multilane_recent(self, multi_buf, window=2048, n_steps=30, batch_size=16, lr=1e-3):
        """Train zero-init ResidualRSSMShift on post-shift open-loop KL+rew loss & attach live (0.0 base drift!).

        [Theory: Axiom II predictive surprise; C29 frozen-base invariance; T-E2 zero-init homotopy]
        Cures v5.8's dead-organ bug:
          1. Zero-initializes output layer so initial attachment has EXACT 0.0 perturbation;
          2. Minimizes true post-shift open-loop KL(sg(post) || prior) + rew_nll on 100% fresh tail
             (NOT imitating frozen old h_next!);
          3. Attaches shift_organ LIVE into wm.base._step_cell + STE + FlatBitPool!
        """
        base = self.wm.base
        dev = self.wm.device
        if self.shift_organ is None:
            organ = ResidualRSSMShift(base.h_dim + base.z_flat + base.act_dim, base.h_dim, hidden=128).to(dev)
            # Zero-init final projection -> exact 0.0 output jump on attachment (T-E2 homotopy!)
            with torch.no_grad():
                last_lin = [m for m in organ.modules() if isinstance(m, torch.nn.Linear)][-1]
                last_lin.weight.zero_()
                if last_lin.bias is not None:
                    last_lin.bias.zero_()
            self.wm.attach_shift_organ(organ)
            self.shift_organ = self.wm.shift_organ

        from v57_components import masked_shift_aug_seq, sample_st_categorical, unimix_probs
        base_flags = []
        for mod, _, _ in base._module_quant_specs():
            if mod is not None:
                for p in mod.parameters():
                    base_flags.append((p, p.requires_grad))
                    p.requires_grad_(False)

        opt = torch.optim.AdamW(self.shift_organ.parameters(), lr=float(lr))
        losses = []
        try:
            for _ in range(int(n_steps)):
                obs_u8, acts, rews, _starts = multi_buf.sample_recent_rgb(
                    window=int(window), batch_size=int(batch_size), horizon=6, device=dev,
                )
                x_in, _, _ = masked_shift_aug_seq(obs_u8, base.mask_grid_t, aug_pad=0, use_symlog_obs=base.use_symlog_obs, out_dtype=torch.float32)
                acts_f = acts.float()
                rews_f = rews.float()
                with torch.no_grad():
                    embeds = base._encode_frames(x_in).float()
                bs, t_len = embeds.shape[0], embeds.shape[1]
                opt.zero_grad(set_to_none=True)
                h = torch.zeros((bs, base.h_dim), device=dev)
                z = torch.zeros((bs, base.z_flat), device=dev)
                prev_a = torch.zeros((bs, base.act_dim), device=dev)
                kl_sum = 0.0
                rew_sum = 0.0
                reg_sum = 0.0
                for t in range(t_len):
                    h_base = self.wm._orig_step_cell(z, prev_a, h)
                    dh = self.shift_organ(torch.cat([h_base, z], dim=-1), prev_a)
                    h = h_base + dh
                    prior_l = base._prior_logits(h).reshape(bs, base.n_cats, base.n_classes)
                    post_l = base._post_logits(h, embeds[:, t]).reshape(bs, base.n_cats, base.n_classes)
                    z, _ = sample_st_categorical(post_l.reshape(bs, -1), base.n_cats, base.n_classes, base.unimix, deterministic=False)
                    if t > 0:
                        post_p = unimix_probs(post_l.detach(), base.n_classes, base.unimix)
                        prior_p = unimix_probs(prior_l, base.n_classes, base.unimix)
                        kl_t = (post_p * (torch.log(post_p.clamp_min(1e-8)) - torch.log(prior_p.clamp_min(1e-8)))).sum(dim=(-1, -2)).mean()
                        rew_l = base.rew(torch.cat([h, z.detach()], dim=-1))
                        rew_t = base.two_hot.soft_ce(rew_l, rews_f[:, t - 1]).mean()
                        kl_sum = kl_sum + kl_t
                        rew_sum = rew_sum + rew_t
                        reg_sum = reg_sum + dh.pow(2).mean()
                    if t < t_len - 1:
                        prev_a = acts_f[:, t]
                n_pred = max(1, t_len - 1)
                loss = (kl_sum + rew_sum) / n_pred + 1e-3 * (reg_sum / n_pred)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.shift_organ.parameters(), 10.0)
                opt.step()
                losses.append(float(loss.detach().item()))
        finally:
            for p, fl in base_flags:
                p.requires_grad_(fl)
        base._q_rollout_dirty = True
        return {
            "steps": int(n_steps),
            "init_loss": round(losses[0], 5),
            "final_loss": round(losses[-1], 5),
            "shift_organ_bits": l1.count_v58_bits(self.shift_organ),
            "attached_live": bool(self.wm.shift_organ is self.shift_organ),
        }
