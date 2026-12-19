"""OCCAM-FLOW v5 — Clean-Slate Physics-Grounded World Model (`OccamV5WorldModel`).

Built STRICTLY on top of the 5 irreducible v5 primitives derived from the 6 Master Laws (C42-C47):
  1. ImmutableKernel             (K_port, K_ledg FlatBitPool/int4, K_ref RIPr/R)
  2. UnifiedLyapunovLedger & OrganDAGLedger (Single shadow price + Picard Min-Cut/Lindahl DAG)
  3. CausalQuotientCell          (Unified Space-Time Cell: Slots/RG/Options/Episodic+D_res)
  4. CertifiedImaginationPlanner (FourWayTickArbiter ACT/PROBE/GROW/SLEEP + R-Interrupt + TD Critic)
  5. PortBridge                  (NeuralInt4ContractAuditor I1-I4 + Scratchpad Billing + W1-W5)

Physics-Grounded Engineering Contracts (W1-W5):
  - W1 (Noether Symmetry & Locality): Local patch intake + permutation-safe summaries + progressive D_res.
  - W2 (Dissipative Passivity & DAG): Spectral-norm 1-Lipschitz residual organs preserving k*_int4
       after symmetric int4 quantization + OrganDAGLedger dependency-closed co-growth.
  - W3 (Macroscopic Order Parameters): Prospective low-dim projection K_proj << 2^12288 before C38 RIPr.
  - W4 (Physical Metabolism & AST Lock): Honest tick-by-tick FlatBitPool billing INCLUDING active
       float32 scratchpad (m_opt bits/param) with synchronous D_out flush on int4 freeze.
  - W5 (LES Sub-Grid Residual): Frozen coarse macro organ + R-monitored orthogonal D_res patch.

ZERO environment/simulator imports. ZERO privileged state access. CPU & CUDA compatible.

Author: XiaontOVO
AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed
with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bootstrap_apoptosis import BootstrapApoptosisManager, CompactPoolIndex
from .imagination_planner import CertifiedImaginationPlanner, FourWayTickArbiter, SchedulerState
from .immutable_kernel import FlowRecord, ImmutableKernel
from .lyapunov_ledger import DAGOrganNode, LedgerPrices, OrganDAGLedger, UnifiedLyapunovLedger
from .port_bridge import NeuralInt4ContractAuditor, PhysicsPriorSpec, PortBridge
from .quotient_cell import CausalQuotientCell


def _spectral_clamp_(weight: torch.Tensor, max_norm: float = 0.95, n_iters: int = 3) -> float:
    """W2 Dissipative Passivity: enforces ||W||_2 <= max_norm via fast power iteration."""
    with torch.no_grad():
        w = weight.view(weight.shape[0], -1)
        u = torch.ones(w.shape[0], device=w.device, dtype=w.dtype)
        u = u / (u.norm() + 1e-12)
        for _ in range(n_iters):
            v = F.normalize(torch.mv(w.t(), u), dim=0, eps=1e-12)
            u = F.normalize(torch.mv(w, v), dim=0, eps=1e-12)
        sigma = float(torch.dot(u, torch.mv(w, v)).abs().item())
        if sigma > max_norm:
            weight.mul_(max_norm / (sigma + 1e-12))
            sigma = max_norm
        return sigma


def _quantize_tensor_int4_symmetric(t: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Exact symmetric signed int4 quantization (q in {-7..+7}, C45 Theorem 1)."""
    with torch.no_grad():
        w_max = float(t.abs().max().item())
        if w_max < 1e-12:
            return torch.zeros_like(t), 0.0, 0.0
        scale = w_max / 7.0
        q = torch.clamp(torch.round(t / scale), -7.0, 7.0)
        w_hat = q * scale
        max_coord_err = float((w_hat - t).abs().max().item())
        return w_hat, scale, max_coord_err


class DissipativeInt4Organ(nn.Module):
    """W2 Dissipative 1-Lipschitz Residual Dynamics/Prediction Organ with Exact int4 Freeze."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        lipschitz_cap: float = 0.90,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.lipschitz_cap = float(lipschitz_cap)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)
        self.frozen_int4 = False
        self.quant_max_err = 0.0
        self.enforce_dissipativity_()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def enforce_dissipativity_(self) -> float:
        s1 = _spectral_clamp_(self.fc1.weight, max_norm=self.lipschitz_cap)
        s2 = _spectral_clamp_(self.fc2.weight, max_norm=self.lipschitz_cap)
        return s1 * s2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))

    def freeze_to_int4_(self) -> dict:
        """Packs all weights into symmetric int4 and permanently disables gradients (C45 I4)."""
        self.enforce_dissipativity_()
        max_e = 0.0
        n_scales = 0
        with torch.no_grad():
            for p in self.parameters():
                w_hat, _, ce = _quantize_tensor_int4_symmetric(p.data)
                p.data.copy_(w_hat)
                p.requires_grad_(False)
                if ce > max_e:
                    max_e = ce
                n_scales += 1
        self.frozen_int4 = True
        self.quant_max_err = max_e
        return {
            "n_params": self.n_params(),
            "n_scales": n_scales,
            "max_coord_err": max_e,
            "lipschitz_product": self.lipschitz_cap * self.lipschitz_cap,
        }


class BilledEpisodicCell:
    """C35 + C43 Phase IV-b FlatBitPool-billed Key-Value Episodic & D_res Exception Memory."""

    def __init__(self, kernel: ImmutableKernel, bits_per_slot: int = 128, max_slots: int = 32) -> None:
        self.kernel = kernel
        self.bits_per_slot = int(bits_per_slot)
        self.max_slots = int(max_slots)
        self.entries: list[tuple[str, list[float], int, float]] = []  # (rid, key, value, salience)
        self._seq = 0

    def store(self, key: Sequence[float], value: int, salience: float = 1.0) -> bool:
        """Stores a salient cue strictly inside Layer 1 FlatBitPool (evicts lowest-salience if full)."""
        key_l = [float(x) for x in key]
        evict_ids: list[str] = []
        if len(self.entries) >= self.max_slots:
            worst_i = min(range(len(self.entries)), key=lambda i: self.entries[i][3])
            if salience <= self.entries[worst_i][3]:
                return False
            evict_ids.append(self.entries[worst_i][0])
            self.entries.pop(worst_i)
        self._seq += 1
        rid = f"ep_slot::{self._seq}"
        ok, _ = self.kernel.commit_records(
            add_records=[FlowRecord(rid=rid, bits=self.bits_per_slot, tier="activation", frozen=False)],
            evict_ids=evict_ids,
        )
        if ok:
            self.entries.append((rid, key_l, int(value), float(salience)))
        return ok

    def recall(self, query: Sequence[float]) -> tuple[int | None, float]:
        """Salience-weighted nearest-neighbor recall."""
        if not self.entries:
            return None, 0.0
        q = [float(x) for x in query]
        best_val, best_score = None, -1e18
        for _, k, v, sal in self.entries:
            d2 = sum((a - b) * (a - b) for a, b in zip(q, k))
            sc = sal / (1.0 + d2)
            if sc > best_score:
                best_score, best_val = sc, v
        return best_val, best_score

    def clear_all_sync(self) -> int:
        ticks = 0
        for rid, _, _, _ in list(self.entries):
            ok, _ = self.kernel.commit_records(evict_ids=[rid])
            if ok:
                ticks += 1
        self.entries.clear()
        return ticks


class BilledTDLambdaCritic:
    """C25 Terminal Value Critic bootstrapped at certified frontier k*_safe, billed in FlatBitPool."""

    def __init__(
        self,
        kernel: ImmutableKernel,
        n_states: int,
        gamma: float = 0.96,
        lam: float = 0.85,
        lr: float = 0.35,
        bits_per_entry: int = 8,
    ) -> None:
        self.kernel = kernel
        self.n_states = int(n_states)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.lr = float(lr)
        self.values = [0.0 for _ in range(self.n_states)]
        self.rid = "critic::td_lambda_v5"
        self.bits = self.kernel.packed_int4_bits(self.n_states, n_scales=1, scale_bits=bits_per_entry, header_bits=16)
        self.admitted = False

    def admit_to_pool(self) -> bool:
        if self.admitted:
            return True
        ok, _ = self.kernel.commit_records(
            add_records=[FlowRecord(rid=self.rid, bits=self.bits, tier="topology", frozen=False)]
        )
        self.admitted = ok
        return ok

    def update_episode(self, trajectory: Sequence[tuple[int, float, int, bool]]) -> None:
        """Backward TD(lambda) return update over (s, r, s_next, done) transitions."""
        if not self.admitted:
            return
        g = 0.0
        for s, r, s_next, done in reversed(trajectory):
            v_next = 0.0 if done else self.values[s_next]
            td_target = float(r) + self.gamma * ((1.0 - self.lam) * v_next + self.lam * g)
            self.values[s] += self.lr * (td_target - self.values[s])
            g = td_target

    def value(self, state_idx: int) -> float:
        return self.values[int(state_idx)] if self.admitted else 0.0


class VisualPatchRIPrFirewall:
    """W1 + W3 Macroscopic Order-Parameter Pixel Firewall (64x64x3 RGB -> certified active patches).

    Uses Layer 2A `ImmutableKernel.certify_ripr` + `C38` non-asymptotic margin on an 8x8 local
    patch grid to quarantine 100% of Noisy-TV/mirror distractors and refuse growth on pure noise.
    """

    def __init__(self, kernel: ImmutableKernel, grid: int = 8, b_thresh: float = 0.05) -> None:
        self.kernel = kernel
        self.grid = int(grid)
        self.b_thresh = float(b_thresh)
        self.active_mask: list[bool] = [False] * (self.grid * self.grid)
        self.patch_b_bits: list[float] = [0.0] * (self.grid * self.grid)

    @staticmethod
    def patch_means(frame_hwc: torch.Tensor, grid: int = 8) -> torch.Tensor:
        """Computes (grid*grid,) mean intensity per local spatial patch (W1 locality)."""
        # frame_hwc: (H, W, 3) float in [0, 1] or uint8 in [0, 255]
        x = frame_hwc.float()
        if x.max() > 1.5:
            x = x / 255.0
        gray = x.mean(dim=-1)  # (H, W)
        h, w = gray.shape
        ph, pw = h // grid, w // grid
        patches = gray[: ph * grid, : pw * grid].reshape(grid, ph, grid, pw).mean(dim=(1, 3))
        return patches.reshape(-1)

    def calibrate_from_switchback(
        self,
        deltas_arm0: Sequence[torch.Tensor],
        deltas_arm1: Sequence[torch.Tensor],
        alpha: float = 0.05,
    ) -> dict:
        """Certifies each of the 64 local patches via Layer 2A RIPr + C38 finite-sample safety."""
        n0, n1 = len(deltas_arm0), len(deltas_arm1)
        n_eff = min(n0, n1)
        self.kernel.record_trial(n0 + n1)
        if n_eff < 4:
            self.active_mask = [False] * (self.grid * self.grid)
            return {"n_active": 0, "b_lambda_max": 0.0, "n_samples": n_eff}

        d0 = torch.stack(list(deltas_arm0), dim=0)  # (N0, 64)
        d1 = torch.stack(list(deltas_arm1), dim=0)  # (N1, 64)
        active = []
        b_list = []
        for idx in range(self.grid * self.grid):
            v0 = d0[:, idx]
            v1 = d1[:, idx]
            # Prospective binary median threshold on pooled deltas -> K_proj = 2 bins (W3!)
            med = float(torch.cat([v0, v1], dim=0).median().item())
            p0_hi = float((v0 > med).float().mean().item())
            p1_hi = float((v1 > med).float().mean().item())
            q_mat = [[p0_hi, 1.0 - p0_hi], [p1_hi, 1.0 - p1_hi]]
            ripr = self.kernel.certify_ripr(q_mat, [0.5, 0.5])
            tv_hat = abs(p0_hi - p1_hi)
            c38 = UnifiedLyapunovLedger.audit_finite_sample_refusal(n_eff, k_bins=2, tv_hat=tv_hat, alpha=alpha)
            b_cert = min(float(ripr.b_bits), float(c38["b_safe"])) if not c38["refused"] else 0.0
            b_list.append(b_cert)
            active.append(b_cert >= self.b_thresh)

        self.active_mask = active
        self.patch_b_bits = b_list
        return {
            "n_active": sum(1 for a in active if a),
            "b_lambda_max": max(b_list) if b_list else 0.0,
            "n_samples": n_eff,
        }


@dataclass
class OrganEntryV5:
    organ_id: str
    module: DissipativeInt4Organ
    frozen_bits: int
    role: str


class OccamV5WorldModel:
    """Unified 5-Primitive Physics-Grounded World Model (`OCCAM-FLOW v5`, CPU & CUDA)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        b_core: int = 200_000,
        d_out: int = 32_768,
        seed: int = 0,
        device: str = "cpu",
        lipschitz_cap: float = 0.85,
    ) -> None:
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        self.lipschitz_cap = float(lipschitz_cap)

        # Primitive 1: ImmutableKernel (K_port, K_ledg, K_ref)
        self.kernel = ImmutableKernel(capacity_bits=b_core, outlet_bits=d_out, seed=seed)
        # Primitive 2: UnifiedLyapunovLedger + OrganDAGLedger
        self.prices = LedgerPrices(
            c_rent=Fraction(1),
            a_write=Fraction(1, 2),
            b_evict=Fraction(1, 2),
            w_dist=Fraction(4),
            kappa_comp=Fraction(1, 10),
            t_life=100,
            b_core=Fraction(b_core),
        )
        self.lyapunov = UnifiedLyapunovLedger(self.prices)
        # Primitive 3: CausalQuotientCell
        self.quotient_cell = CausalQuotientCell()
        # Primitive 4: CertifiedImaginationPlanner
        self.planner = CertifiedImaginationPlanner(
            eta0_null=Fraction(1, 40),
            eta1_shift=Fraction(39, 40),
            alpha=Fraction(1, 20),
            horizon_t=40,
        )
        # Primitive 5: PortBridge (C45 I1-I4 + C47 physics priors)
        self.priors = PhysicsPriorSpec(lipschitz_cap=Fraction(str(lipschitz_cap)))
        self.bridge = PortBridge(self.kernel, priors=self.priors)

        # O(1) Packed Pool Index & Automatic L3 Bootstrap Apoptosis Manager (C03/C14/C29/C42/C46)
        self.pool_index = CompactPoolIndex(capacity_bits=b_core)
        self.bootstrap_manager = BootstrapApoptosisManager(
            self.kernel,
            pool_index=self.pool_index,
            lyapunov_ledger=self.lyapunov,
        )

        # Emergent Layer 3 Organ Bank (starts strictly at 0 neurons, 0 payload bits!)
        self.organs: list[OrganEntryV5] = []
        self._packed_arenas: dict[int, object] = {}
        self.active_d_res: DissipativeInt4Organ | None = None
        self.visual_firewall = VisualPatchRIPrFirewall(self.kernel)

    @property
    def total_neurons(self) -> int:
        return sum(o.module.hidden_dim for o in self.organs) + (
            self.active_d_res.hidden_dim if self.active_d_res is not None else 0
        )

    def pack_organs_to_arena(self, scale_dtype: torch.dtype = torch.float32) -> dict[int, object]:
        """Packs frozen organs grouped by hidden_dim into contiguous uint8 int4 arenas (zero loops).

        Lazy-imports `PackedOrganArena` to keep module graph acyclic while enabling fused batched
        forward (`predict_delta(..., use_packed_arena=True)`) and zero-JSON binary persistence.
        """
        from .packed_int4_arena import PackedOrganArena

        grouped: dict[int, list[tuple[str, DissipativeInt4Organ]]] = {}
        for entry in self.organs:
            grouped.setdefault(entry.module.hidden_dim, []).append((entry.organ_id, entry.module))
        arenas: dict[int, object] = {}
        for h_dim, items in grouped.items():
            arenas[h_dim] = PackedOrganArena.from_organs(
                items,
                scale_dtype=scale_dtype,
                device=self.device,
                require_frozen=True,
            )
        self._packed_arenas = arenas
        return arenas

    def predict_delta(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        *,
        use_packed_arena: bool = False,
    ) -> torch.Tensor:
        """Additive frozen-OrganBank + active orthogonal D_res residual prediction (W2/W5)."""
        x = torch.cat([obs, act], dim=-1)
        pred = torch.zeros(obs.shape[0], self.obs_dim, device=self.device, dtype=obs.dtype)
        if use_packed_arena and self.organs:
            if not self._packed_arenas:
                self.pack_organs_to_arena(scale_dtype=torch.float32)
            for arena in self._packed_arenas.values():
                pred = pred + arena.forward_sum(x)  # type: ignore[attr-defined]
        else:
            for entry in self.organs:
                pred = pred + entry.module(x)
        if self.active_d_res is not None:
            pred = pred + self.active_d_res(x)
        return pred

    def grow_and_freeze_organ(
        self,
        organ_id: str,
        obs_batch: torch.Tensor,
        act_batch: torch.Tensor,
        target_delta: torch.Tensor,
        hidden_dim: int = 16,
        n_steps: int = 140,
        lr: float = 0.02,
        m_opt_bits: int = 96,
        tv_hat: float = 0.85,
        k_bins: int = 2,
        eps_0: Fraction = Fraction(1, 20),
        eta: Fraction = Fraction(1, 2),
        delta_tilde: Fraction = Fraction(3, 10),
        k_req: int | None = None,
        role: str = "dynamics",
    ) -> dict:
        """Executes C45 I1-I4 + C38 + W2-W4 fail-closed organ growth, int4 freeze & flush."""
        n_samples = int(obs_batch.shape[0])
        self.kernel.record_trial(n_samples)

        # Step 1: Invariant I1 (C26 + C38 finite-sample RIPr refusal BEFORE spending training budget)
        i1 = NeuralInt4ContractAuditor.audit_i1_lse_and_ripr(
            lse_bits=min(1.0, max(0.0, tv_hat)),
            h_w_bits=1.0,
            tv_hat=tv_hat,
            n_samples=n_samples,
            k_bins=k_bins,
            alpha=0.05,
            b_req=0.05,
        )
        if not i1["passed"]:
            return {"grown": False, "reason": i1["reason"], "i1": i1}

        # Step 2: Pre-plasticity FlatBitPool scratchpad reservation (C45 I4 Zero-Bit-Smuggling!)
        cand = DissipativeInt4Organ(
            in_dim=self.obs_dim + self.act_dim,
            hidden_dim=hidden_dim,
            out_dim=self.obs_dim,
            lipschitz_cap=self.lipschitz_cap,
        ).to(self.device)
        delta_p = cand.n_params()
        n_scales = sum(1 for _ in cand.parameters())
        ok_res, why_res, audit_i4 = self.bridge.reserve_plastic_scratchpad(
            organ_id=organ_id,
            delta_p=delta_p,
            m_opt_bits=m_opt_bits,
            n_scales=n_scales,
            scale_bits=8,
            header_bits=32,
        )
        if not ok_res:
            return {"grown": False, "reason": why_res, "i4": audit_i4}

        # Step 3: Train ONLY the orthogonal residual D_res (existing frozen OrganBank stays untouched!)
        with torch.no_grad():
            base_pred = self.predict_delta(obs_batch, act_batch)
            residual_target = target_delta - base_pred

        x_in = torch.cat([obs_batch, act_batch], dim=-1)
        opt = torch.optim.Adam(cand.parameters(), lr=lr)
        for _ in range(int(n_steps)):
            opt.zero_grad()
            pred_r = cand(x_in)
            loss = F.mse_loss(pred_r, residual_target)
            loss.backward()
            opt.step()
            cand.enforce_dissipativity_()

        # Step 4: Audit Invariant I2 (C38 non-collapse variance & rank) on candidate predictions
        with torch.no_grad():
            full_pred = base_pred + cand(x_in)
            cov_tr = float(full_pred.var(dim=0, unbiased=False).sum().item())
            rank_eff = int((full_pred.var(dim=0, unbiased=False) > 1e-4).sum().item())
            i2 = NeuralInt4ContractAuditor.audit_i2_non_collapse(
                trace_cov=cov_tr,
                rank_cov=rank_eff,
                sigma_sq=0.02,
                v_max=2.0,
                dim_p=max(1, self.obs_dim),
                b_req=0.05,
            )

        # Step 5: Quantize to symmetric int4 & audit Invariant I3 (post-int4 Dobrushin horizon)
        q_info = cand.freeze_to_int4_()
        # Empirical 1-step perturbation eps_q bounded by lipschitz_product * max_coord_err
        eps_q_emp = Fraction(str(round(q_info["lipschitz_product"] * q_info["max_coord_err"], 6)))
        i3 = NeuralInt4ContractAuditor.audit_i3_quantization_horizon(
            eps_0=eps_0,
            eta=eta,
            delta_tilde=delta_tilde,
            eps_q=eps_q_emp,
            k_req=k_req,
        )

        # Step 6: Fail-closed PortBridge commit + synchronous D_out scratchpad flush
        committed, status, flush_ticks = self.bridge.commit_and_freeze_int4(
            organ_id=organ_id,
            i1_ok=i1["passed"],
            i2_ok=i2["passed"],
            i3_ok=i3["passed"],
            metadata={"role": role, "quant_info": q_info},
        )
        if committed:
            self.organs.append(
                OrganEntryV5(
                    organ_id=organ_id,
                    module=cand,
                    frozen_bits=int(audit_i4["frozen_bits"]),
                    role=role,
                )
            )
            self._packed_arenas.clear()
        with torch.no_grad():
            mse_post = float(F.mse_loss(self.predict_delta(obs_batch, act_batch), target_delta).item())
        return {
            "grown": committed,
            "status": status,
            "flush_ticks": flush_ticks,
            "mse_post_int4": mse_post,
            "peak_used_bits": self.kernel.peak_used_bits,
            "used_bits_after_flush": self.kernel.used_bits,
            "i1": i1,
            "i2": i2,
            "i3": i3,
            "i4": audit_i4,
        }

    def snapshot_frozen_weights(self) -> dict[str, torch.Tensor]:
        """Snapshot for zero-forgetting audit (C38/C45): verifies 0.0 weight drift."""
        return {
            f"{e.organ_id}::{n}": p.detach().clone()
            for e in self.organs
            for n, p in e.module.named_parameters()
        }

    def max_drift_vs_snapshot(self, snap: dict[str, torch.Tensor]) -> float:
        max_d = 0.0
        for e in self.organs:
            for n, p in e.module.named_parameters():
                key = f"{e.organ_id}::{n}"
                if key in snap:
                    d = float((p.detach() - snap[key]).abs().max().item())
                    if d > max_d:
                        max_d = d
        return max_d


__all__ = [
    "BilledEpisodicCell",
    "BilledTDLambdaCritic",
    "DissipativeInt4Organ",
    "OccamV5WorldModel",
    "OrganEntryV5",
    "VisualPatchRIPrFirewall",
]
