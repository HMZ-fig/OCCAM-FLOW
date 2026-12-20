"""OCCAM-FLOW v5.8 Layer (L2A/L3) — Flow Diagnostic Probe & Balanced Flow-Takeover Tree (Zero-GT).

[Theory: THEORY_TAKEOVER_TREE.md v2.0 (T-E1..T-E4); Axioms I-III; C25 Dobrushin tube;
 C32 direct cross-scale; C42 shadow price; C46 tree DP exactness & Shared-Trunk FPT;
 Rissanen CTW; Shannon controllability-gated water-filling; Whittle eviction index]
Implements the theorem-complete Flow-Tree Evolution Engine incorporating ALL T-E1..T-E4 fixes:
  1. FlowDiagnosticProbe (Layer 2A, @no_grad, Zero-GT):
     - Per-coordinate standardized out-of-sample symlog coding gain vs train-mean null baseline
       (kills isotropic masking, finite-sample MI bias, drift mean-shift, and W5 spike collapse).
     - Positive-persistence lag-1 relaxation tau (prevents negative-eigenvalue oscillation mirage).
     - Residual-based jump rate with trimmed-std floored MAD (prevents MAD=0 & smooth-motion traps).
  2. FlowTakeoverTree (Layer 3):
     - Exact O(|T|) bottom-up Tree DP with regime vs spatial sample_weight conservation, linear
       Axiom III Kraft depth tax, recursive descendant convergence check (Anti-Spurious Dual-Gate),
       and complete-partition enforcement.
     - Controllability-gated Best-First Water-Filling (zero depth double-counting, Lagrangian-exact,
       kills the False Balance Trap on dead backgrounds).
     - Two-Stage Lifecycle: HIBERNATE while headroom exists (frontier-exclusive sentinel_rollback
       hibernating parent when waking children), and atomic bundle APOPTOSE ordered by exact
       Whittle Insurance-Adjusted Dividend Index ONLY under capacity pressure!
"""
from dataclasses import dataclass, field
import math
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402


@dataclass
class FlowDiagnostic:
    """Zero-GT pure-bit diagnostic quartet F(X) computed strictly on observable stream stats."""
    negentropy_bits: float      # F1: per-coord standardized OOS symlog coding gain (0 on noise)
    ctrl_bits: float            # F2: do-intervention incremental gain (0 on dead / screensaver)
    spatial_ac_ratio: float     # F3a: DC-subtracted E_AC / E_total in [0, 1]
    tau_relax_steps: float      # F3b: positive-persistence relaxation time in steps
    markov_res_bits: float      # F4a: lag-2 incremental gain over lag-1 (memory residual)
    jump_rate: float            # F4b: predicted-residual discontinuity rate (floored MAD)
    route: str = "HOLD"


class FlowDiagnosticProbe:
    """Layer-2A read-only Zero-GT diagnostic probe routing residuals to evolution operators.

    [Theory: THEORY_TAKEOVER_TREE.md Sec 2; T-E1]
    """

    def __init__(self, min_neg_bits=0.05, min_ctrl_bits=0.02, ac_sharp_thr=0.35, tau_slow_thr=4.0,
                 markov_thr=0.08, jump_thr=0.03):
        self.min_neg_bits = float(min_neg_bits)
        self.min_ctrl_bits = float(min_ctrl_bits)
        self.ac_sharp_thr = float(ac_sharp_thr)
        self.tau_slow_thr = float(tau_slow_thr)
        self.markov_thr = float(markov_thr)
        self.jump_thr = float(jump_thr)

    @staticmethod
    def _symlog(z):
        return np.sign(z) * np.log1p(np.abs(z))

    @classmethod
    def _oos_ridge_predict(cls, y, x):
        """Per-coordinate standardized OOS symlog ridge fit returning (yv_std, pred_std, null_mse_vec)."""
        ys = cls._symlog(np.asarray(y, dtype=np.float64).reshape(len(y), -1))
        xs = cls._symlog(np.asarray(x, dtype=np.float64).reshape(len(x), -1))
        n = len(ys)
        split = max(6, n // 2)
        ym, xm = ys[:split], xs[:split]
        yv, xv = ys[split:], xs[split:]

        y_mu = ym.mean(axis=0, keepdims=True)
        y_sd = np.maximum(ym.std(axis=0, keepdims=True), 1e-6)
        x_mu = xm.mean(axis=0, keepdims=True)
        x_sd = np.maximum(xm.std(axis=0, keepdims=True), 1e-6)

        ym_n, yv_n = (ym - y_mu) / y_sd, (yv - y_mu) / y_sd
        xm_n, xv_n = (xm - x_mu) / x_sd, (xv - x_mu) / x_sd

        # Train-mean null baseline MSE on validation split (defeats mean-shift distortion!)
        null_mse = np.mean(yv_n ** 2, axis=0)
        reg = 1e-2 * np.eye(xm_n.shape[1])
        w = np.linalg.solve(xm_n.T @ xm_n + reg, xm_n.T @ ym_n)
        pred_n = xv_n @ w
        return yv_n, pred_n, null_mse, ym.std(axis=0)

    @classmethod
    def _coord_coding_gain_bits(cls, y, x):
        """Mean per-coordinate OOS coding gain in bits, clamped >= 0 (T-E1 anisotropic fix)."""
        if len(y) < 12:
            return 0.0, None
        yv_n, pred_n, null_mse, raw_sd = cls._oos_ridge_predict(y, x)
        err_n = yv_n - pred_n
        mse_oos = np.mean(err_n ** 2, axis=0)
        gains = []
        for j in range(len(null_mse)):
            if raw_sd[j] < 1e-6 or null_mse[j] < 1e-10:
                gains.append(0.0)
            elif mse_oos[j] >= null_mse[j]:
                gains.append(0.0)
            else:
                denom = max(float(mse_oos[j]), 1e-12)
                gains.append(max(0.0, 0.5 * math.log2(float(null_mse[j]) / denom)))
        return float(np.mean(gains)), err_n

    def diagnose(self, x_seq, a_seq=None, patch_blocks=None):
        """Compute F(X) on sequence x_seq (T, D), actions a_seq (T, A), optional spatial patches (N, P, P)."""
        x = np.asarray(x_seq, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] < 16:
            return FlowDiagnostic(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, route="HOLD")

        # F1: Predictable negentropy (per-coord OOS symlog coding gain)
        if a_seq is not None:
            a = np.asarray(a_seq, dtype=np.float64)
            if a.ndim == 1:
                a = a[:, None]
            feat1 = np.concatenate([x[:-1], a[:-1]], axis=-1)
        else:
            a = None
            feat1 = x[:-1]
        neg_bits, pred_resid = self._coord_coding_gain_bits(x[1:], feat1)

        # F2: Active do-controllability = incremental gain of a_t over x_t (+ delta-x direct check)
        if a is not None:
            g_no_a, _ = self._coord_coding_gain_bits(x[1:], x[:-1])
            dx_ctrl, _ = self._coord_coding_gain_bits(x[1:] - x[:-1], a[:-1])
            ctrl_bits = max(0.0, neg_bits - g_no_a, dx_ctrl)
        else:
            ctrl_bits = 0.0

        # F3a: Spatial AC energy ratio on DC-subtracted patch_blocks (N, P, P)
        if patch_blocks is not None:
            pb = np.asarray(patch_blocks, dtype=np.float64)
            dc = pb.mean(axis=(-2, -1), keepdims=True)
            e_tot = float(np.mean(pb ** 2)) + 1e-12
            e_ac = float(np.mean((pb - dc) ** 2))
            ac_ratio = float(np.clip(e_ac / e_tot, 0.0, 1.0))
        else:
            ac_ratio = 0.0

        # F3b: Positive-persistence lag-1 relaxation tau (kills negative-eigenvalue oscillation mirage!)
        xc = x - x.mean(axis=0, keepdims=True)
        sd_c = np.maximum(xc.std(axis=0, keepdims=True), 1e-6)
        xn = xc / sd_c
        rho_coords = np.sum(xn[:-1] * xn[1:], axis=0) / (np.sum(xn[:-1] ** 2, axis=0) + 1e-12)
        rho_pos = float(np.clip(np.max(rho_coords), 1e-4, 1.0 - 1e-4))
        tau_relax = -1.0 / math.log(rho_pos)

        # F4a: Non-Markov memory residual = lag-2 gain minus lag-1 gain
        feat2 = np.concatenate([x[1:-1], x[:-2]], axis=-1)
        g2, _ = self._coord_coding_gain_bits(x[2:], feat2)
        g1, _ = self._coord_coding_gain_bits(x[2:], x[1:-1])
        markov_res = max(0.0, g2 - g1)

        # F4b: Robust jump rate evaluated on PREDICTED RESIDUALS with trimmed-std floored MAD (T-E1 fix!)
        res_src = pred_resid if pred_resid is not None else (x[1:] - x[:-1])
        res_norm = np.linalg.norm(res_src, axis=-1)
        med = float(np.median(res_norm))
        mad_sd = 1.4826 * float(np.median(np.abs(res_norm - med)))
        # Trimmed 10%-90% std floor defeats MAD=0 collapse on sparse piecewise-constant signals
        q10, q90 = np.percentile(res_norm, [10.0, 90.0])
        mid_vals = res_norm[(res_norm >= q10) & (res_norm <= q90)]
        trim_sd = float(np.std(mid_vals)) if len(mid_vals) > 2 else 0.0
        scale = max(mad_sd, trim_sd, 1e-3)
        jump_rate = float(np.mean(res_norm > (med + 4.5 * scale)))

        # Deterministic Zero-GT routing table (THEORY_TAKEOVER_TREE.md Sec 2)
        if neg_bits < self.min_neg_bits or ctrl_bits < self.min_ctrl_bits:
            route = "REFUSE_OR_QUARANTINE"
        elif jump_rate >= self.jump_thr:
            route = "BRANCH_B_CONTACT_GATE"
        elif markov_res >= self.markov_thr:
            route = "NET2WIDER_MEMORY"
        elif ac_ratio >= self.ac_sharp_thr:
            route = "BRANCH_A_ACUITY_HAAR"
        elif tau_relax >= self.tau_slow_thr:
            route = "BRANCH_C_TEMPORAL_RG"
        else:
            route = "BRANCH_A_SPECTRAL_DCT"

        return FlowDiagnostic(
            negentropy_bits=round(neg_bits, 5),
            ctrl_bits=round(ctrl_bits, 5),
            spatial_ac_ratio=round(ac_ratio, 5),
            tau_relax_steps=round(tau_relax, 4),
            markov_res_bits=round(markov_res, 5),
            jump_rate=round(jump_rate, 5),
            route=route,
        )


@dataclass
class FlowNode:
    """Node in the Hierarchical Flow-Takeover Tree (Trunk 4)."""
    node_id: str
    depth: int
    bits: int                         # Resident FlatBitPool bits
    takeover_err_bits: float          # Causal predictive divergence eps_take (bits/step)
    sample_weight: float = 1.0        # Regime weight (sum w_c = w_p) or 1.0 for spatial channels
    ctrl_bits: float = 0.5            # F2 active controllability (0 on dead background)
    split_overhead_bits: int = 0      # Routing/gating bit cost if delegated to children
    converged: bool = True            # Anti-Spurious-Takeover convergence flag
    ville_certified: bool = True      # Layer-2A post-G1 Ville e-process certification
    status: str = "ACTIVE"            # ACTIVE | HIBERNATED | APOPTOTIC
    shift_hazard: float = 0.01        # p_shift for Whittle eviction index
    relearn_cost_bits: float = 1e6    # C_relearn - C_rollback (bits saved by hibernation)
    sentinel_cost_bits: float = 64.0  # c_sent per epoch
    prototype_id: object = None       # Optional read-only OrganBank prototype reference (FACTOR/MERGE)
    gauge_bits: int = 0               # Thin local pointer+gauge bits when prototype_id is set
    children: list = field(default_factory=list)


@dataclass
class PrototypeEntry:
    """Immutable shared prototype hoisted into OrganBank dictionary L (FACTOR/MERGE).

    [Theory: PROTOTYPE_FACTOR_MERGE_THEOREM.md Sec 2-4; C29; C38]
    """
    proto_id: str
    bits: int
    ref_node_ids: list = field(default_factory=list)
    immutable: bool = True


class FlowTakeoverTree:
    """Exact O(|T|) Flow-Tree Optimizer with Water-Filling, Whittle Eviction & Horizontal FACTOR/MERGE.

    [Theory: THEORY_TAKEOVER_TREE.md v2.0 Sec 3; PROTOTYPE_FACTOR_MERGE_THEOREM.md; T-E2; T-E4; C42; C46]
    """

    def __init__(self, root: FlowNode, capacity_bits: int = 16_000_000, depth_tax_bits: float = 128.0,
                 horizon_n: int = 1000, min_ctrl_bits: float = 0.02):
        self.root = root
        self.capacity_bits = int(capacity_bits)
        self.depth_tax_bits = float(depth_tax_bits)  # Linear Axiom III Kraft prefix + delay tax
        self.horizon_n = int(horizon_n)
        self.min_ctrl_bits = float(min_ctrl_bits)
        self.prototypes = {}  # proto_id -> PrototypeEntry (immutable shared library L)

    def _walk(self, node):
        yield node
        for ch in node.children:
            yield from self._walk(ch)

    def used_bits(self):
        node_b = sum(n.bits for n in self._walk(self.root) if n.status != "APOPTOTIC")
        proto_b = sum(p.bits for p in self.prototypes.values() if p.ref_node_ids)
        return int(node_b + proto_b)

    def active_bits(self):
        node_b = sum(n.bits for n in self._walk(self.root) if n.status == "ACTIVE")
        active_protos = {n.prototype_id for n in self._walk(self.root) if n.status == "ACTIVE" and n.prototype_id is not None}
        proto_b = sum(self.prototypes[pid].bits for pid in active_protos if pid in self.prototypes)
        return int(node_b + proto_b)

    def shadow_price(self, lam_max=10.0):
        """C42 capacity shadow price: 0 while headroom exists, rises steeply near capacity."""
        util = self.used_bits() / max(1.0, float(self.capacity_bits))
        if util < 0.85:
            return 0.0
        return float(lam_max * min(1.0, (util - 0.85) / 0.15))

    def _all_live_descendants_converged(self, node: FlowNode):
        """Recursive Anti-Spurious Dual-Gate check across ENTIRE live subtree (T-E4 fix!)."""
        for ch in node.children:
            if ch.status == "APOPTOTIC":
                continue
            if not ch.converged or not self._all_live_descendants_converged(ch):
                return False
        return True

    def optimize_dp(self, lam_bits=None):
        """Exact O(|T|) bottom-up DP deciding TAKEOVER vs SPLIT with complete-partition guard."""
        lam = self.shadow_price() if lam_bits is None else float(lam_bits)
        decisions = {}

        def _dp(node: FlowNode):
            # Linear Axiom III Kraft prefix + delay depth tax
            d_tax = self.depth_tax_bits * float(node.depth)
            n_v = float(self.horizon_n) * float(node.sample_weight)
            cost_take = n_v * float(node.takeover_err_bits) + lam * float(node.bits) + d_tax

            # Enforce complete partition cover: if ANY child was apoptosed, split cover is incomplete!
            has_complete_children = bool(node.children) and all(c.status != "APOPTOTIC" for c in node.children)
            if not has_complete_children:
                decisions[node.node_id] = "LEAF_ACTIVE"
                return cost_take

            child_sum = sum(_dp(c) for c in node.children)
            cost_split = lam * float(node.split_overhead_bits) + child_sum

            # Recursive Anti-Spurious Dual-Gate (T-E2 + T-E4)
            can_takeover = bool(node.ville_certified and self._all_live_descendants_converged(node))
            if can_takeover and cost_take < cost_split:
                decisions[node.node_id] = "TAKEOVER"
                return cost_take
            decisions[node.node_id] = "SPLIT"
            return cost_split

        total_cost = _dp(self.root)
        return {"total_cost": round(total_cost, 4), "lam_bits": round(lam, 5), "decisions": decisions}

    def select_balanced_split(self, candidates, lam_bits=None):
        """Controllability-gated Best-First Water-Filling (zero depth double-counting, T-E4 fix!).

        candidates: list of dicts {node_id, depth, delta_loss_bits, delta_bits, ctrl_bits,
                                   sample_weight (opt), k_children (opt)}.
        Exact Lagrangian net bit-return density: rho_v = (N_v * dL - d_kraft_tax) / dB > lam_bits.
        """
        lam = self.shadow_price() if lam_bits is None else float(lam_bits)
        scored = []
        for c in candidates:
            # Controllability gate defeats False Balance Trap on dead/uncontrollable patches!
            if float(c.get("ctrl_bits", 0.0)) < self.min_ctrl_bits:
                continue
            db = max(1.0, float(c["delta_bits"]))
            depth = int(c["depth"])
            k_ch = int(c.get("k_children", 2))
            w_v = float(c.get("sample_weight", 1.0))
            # Exact incremental linear Kraft depth tax: k*(d+1)*c_d - d*c_d = ((k-1)*d + k) * c_d
            dk_tax = self.depth_tax_bits * float((k_ch - 1) * depth + k_ch)
            gain_net = float(self.horizon_n) * w_v * float(c["delta_loss_bits"]) - dk_tax
            density = gain_net / db
            if density > lam:
                scored.append((density, c["node_id"], depth, round(density, 6)))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0] if scored else None

    def whittle_eviction_index(self, bundle_nodes):
        """Exact Whittle Insurance-Adjusted Dividend Index I_evict(U) for an atomic hibernated bundle."""
        b_tot = max(1.0, float(sum(n.bits for n in bundle_nodes)))
        val = sum(
            float(n.shift_hazard) * float(n.relearn_cost_bits) - float(n.sentinel_cost_bits)
            for n in bundle_nodes
        )
        return val / b_tot

    def _collect_hibernated_bundles(self):
        """Collect maximal atomic hibernated child-groups (prevents sibling-orphan fragmentation!)."""
        bundles = []

        def _scan(node: FlowNode):
            if node.children:
                if all(c.status == "HIBERNATED" for c in node.children):
                    grp = []
                    for c in node.children:
                        grp.extend([s for s in self._walk(c) if s.status != "APOPTOTIC"])
                    bundles.append((node.node_id, grp))
                    return
                for c in node.children:
                    _scan(c)

        _scan(self.root)
        return bundles

    def apply_takeover_lifecycle(self, parent_id: str, new_branch_bits: int = 0):
        """Two-stage lifecycle: HIBERNATE when headroom exists; atomic Whittle APOPTOSE at capacity."""
        target = next((n for n in self._walk(self.root) if n.node_id == parent_id), None)
        if target is None or not target.children:
            return {"hibernated": [], "apoptosed": [], "reclaimed_bits": 0}
        if not (target.ville_certified and self._all_live_descendants_converged(target)):
            return {"hibernated": [], "apoptosed": [], "reclaimed_bits": 0, "blocked": "anti_spurious_gate"}

        # Step 1: Hibernate entire descendant subtree (zero inference FLOPs, instant rollback retained!)
        hibernated = []
        for ch in target.children:
            for sub in self._walk(ch):
                if sub.status == "ACTIVE":
                    sub.status = "HIBERNATED"
                    hibernated.append(sub.node_id)
        target.status = "ACTIVE"

        # Step 2: ONLY if used_bits + new_branch_bits > capacity_bits, apoptose atomic bundles by Whittle index!
        apoptosed = []
        reclaimed = 0
        if self.used_bits() + int(new_branch_bits) > self.capacity_bits:
            bundles = self._collect_hibernated_bundles()
            bundles.sort(key=lambda pair: self.whittle_eviction_index(pair[1]))
            for _pid, grp in bundles:
                if self.used_bits() + int(new_branch_bits) <= self.capacity_bits:
                    break
                for victim in grp:
                    victim.status = "APOPTOTIC"
                    reclaimed += int(victim.bits)
                    apoptosed.append(victim.node_id)

        return {"hibernated": hibernated, "apoptosed": apoptosed, "reclaimed_bits": reclaimed}

    def sentinel_rollback(self, parent_id: str):
        """Instant lossless rollback preserving prefix-free frontier exclusivity (parent -> HIBERNATED)."""
        target = next((n for n in self._walk(self.root) if n.node_id == parent_id), None)
        if target is None or not target.children:
            return []
        if not all(ch.status == "HIBERNATED" for ch in target.children):
            return []
        target.status = "HIBERNATED"  # T-E4 fix: preserve strict frontier mutual exclusivity!
        restored = []
        for ch in target.children:
            ch.status = "ACTIVE"
            restored.append(ch.node_id)
        return restored

    def factor_merge_prototypes(self, proto_id: str, node_ids, proto_bits: int, eps_merge_by_id,
                                gauge_bits_by_id=None, eps_max: float = 0.05):
        """3rd Atomic Move (Horizontal FACTOR/MERGE): hoist m>=2 duplicate sites to immutable library L.

        [Theory: PROTOTYPE_FACTOR_MERGE_THEOREM.md Thm 1-2]
        Verifies per-site C25 safety (eps_merge <= eps_max) AND Axiom III net bit-dividend:
          B(M*) + sum_i (ceil(log2(|L|+1)) + b(g_i) + N_i * eps_merge_i) < sum_i B(u_i).
        Preserves exact O(|T|) Tree DP because library L is immutable and sites pay only thin pointers!
        """
        ids = list(node_ids)
        if len(ids) < 2:
            return {"merged": False, "reason": "need_at_least_2_sites"}
        nodes = [next((n for n in self._walk(self.root) if n.node_id == nid), None) for nid in ids]
        if any(n is None or n.status == "APOPTOTIC" or n.prototype_id is not None for n in nodes):
            return {"merged": False, "reason": "invalid_or_already_factored_node"}

        ptr_bits = max(1, int(math.ceil(math.log2(len(self.prototypes) + 2))))
        g_map = gauge_bits_by_id or {}
        old_bits = 0
        new_cost = float(proto_bits)
        for n in nodes:
            eps_i = float(eps_merge_by_id.get(n.node_id, 1e9))
            if eps_i > float(eps_max):
                return {"merged": False, "reason": f"c25_eps_exceeded:{n.node_id}"}
            g_i = int(g_map.get(n.node_id, 64))
            n_i = float(self.horizon_n) * float(n.sample_weight)
            old_bits += int(n.bits)
            new_cost += float(ptr_bits + g_i) + n_i * eps_i

        if new_cost >= float(old_bits):
            return {"merged": False, "reason": "no_mdl_bit_dividend", "old_bits": old_bits, "new_cost": round(new_cost, 2)}

        entry = PrototypeEntry(proto_id=str(proto_id), bits=int(proto_bits), ref_node_ids=list(ids), immutable=True)
        self.prototypes[entry.proto_id] = entry
        for n in nodes:
            g_i = int(g_map.get(n.node_id, 64))
            n.prototype_id = entry.proto_id
            n.gauge_bits = ptr_bits + g_i
            n.bits = n.gauge_bits  # Node now stores ONLY thin pointer + local gauge!
            n.takeover_err_bits = float(n.takeover_err_bits) + float(eps_merge_by_id[n.node_id])
        saved_bits = old_bits - (int(proto_bits) + sum(n.bits for n in nodes))
        return {"merged": True, "proto_id": entry.proto_id, "sites": len(nodes), "saved_bits": int(saved_bits)}

    def copy_on_write_detach(self, node_id: str, local_residual_bits: int):
        """Zero-forgetting Copy-on-Write detach for a single drifting site (Thm 3, C29/C38).

        [Theory: PROTOTYPE_FACTOR_MERGE_THEOREM.md Sec 4]
        Unbinds ONLY the drifting node (attaching local residual/copy bits) with 0.0 impact on
        the immutable shared prototype or any sibling sites!
        """
        node = next((n for n in self._walk(self.root) if n.node_id == node_id), None)
        if node is None or node.prototype_id is None:
            return {"detached": False, "reason": "not_factored"}
        pid = node.prototype_id
        entry = self.prototypes.get(pid)
        if self.used_bits() + int(local_residual_bits) > self.capacity_bits:
            return {"detached": False, "reason": "capacity_exceeded"}
        node.prototype_id = None
        node.bits = int(node.gauge_bits) + int(local_residual_bits)
        if entry is not None and node_id in entry.ref_node_ids:
            entry.ref_node_ids.remove(node_id)
        return {"detached": True, "node_id": node_id, "proto_id": pid, "remaining_refs": len(entry.ref_node_ids) if entry else 0}
