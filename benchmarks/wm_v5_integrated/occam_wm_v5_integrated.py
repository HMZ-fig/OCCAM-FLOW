"""OCCAM-FLOW WM v5 — Unified Closed-Loop World Model Prototype.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending GPT-6.3 (via Codex).

Architectural Overview:
  Welds live `occam_flow/` Layer 1 + Layer 2A/2B frontier operators (C25, C26, C28)
  with two newly billed PyTorch organs into ONE closed-loop world model (`OccamWorldModelV5`):
    1. Layer 1 Substrate (`FlatBitPool`, `LedgerJ`, `int4_packed_bits`):
       Every PyTorch module, episodic memory slot, and carrier adapter is explicitly billed
       inside ONE `FlatBitPool` (`0` overflows verified via `pool.assert_invariants()`).
    2. Layer 2A Frontier Guards (`ImaginationHorizonGuard`, `IrreversibilityBarrierGate`):
       Dynamically caps latent MPPI rollout depth k* from online error/contraction/support
       and gates irreversible trap-entry actions using learned trap risk + Critic option value.
    3. Layer 2B Frontier Probers (`MixtureBitGainMeter`, `ActiveCarrierBinder`):
       DPI-safe multimodal contact calibration (<= H(W)) + 1+ceil(log2 d)-tick signed-permutation
       carrier binding with Paid Abort-to-Cold-Start Gate preventing negative transfer.
    4. Organ 1 (`TDLambdaValueCritic`):
       Billed long-horizon value critic trained via online TD(lambda) returns and bootstrapped
       at the `ImaginationHorizonGuard` stopping frontier k*.
    5. Organ 2 (`BilledEpisodicMemory`):
       Key-value attention memory with every slot billed in `FlatBitPool` and evicted strictly
       under Layer 1 `LedgerJ` 3-zone Growth / Hysteresis / Apoptosis thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import sys
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from occam_flow.layer1_axiom.axiom_core import (  # noqa: E402
    FlatBitPool,
    FlowRecord,
    LedgerJ,
    int4_packed_bits,
)
from occam_flow.layer2a_firewall.frontier_guards import (  # noqa: E402
    ImaginationHorizonGuard,
    IrreversibilityBarrierGate,
)
from occam_flow.layer2b_induction.frontier_probers import (  # noqa: E402
    ActiveCarrierBinder,
    MixtureBitGainMeter,
)


def _clean_frac(val: float, scale: int = 10000) -> Fraction:
    """Convert a finite float into a compact exact Fraction for Layer 2A guards."""
    f = float(val)
    if not math.isfinite(f):
        f = 0.0
    return Fraction(int(round(f * scale)), scale)


def count_module_params(module: nn.Module) -> tuple[int, int]:
    """Return (total_scalar_params, num_parameter_tensors) for exact int4 billing."""
    n_params = sum(int(p.numel()) for p in module.parameters())
    n_tensors = sum(1 for _ in module.parameters())
    return n_params, max(1, n_tensors)


def module_int4_bits(module: nn.Module, scale_bits: int = 8, header_bits: int = 16) -> int:
    """Compute Layer 1 packed int4 bit cost of a PyTorch module via `int4_packed_bits`."""
    n_params, n_tensors = count_module_params(module)
    return int4_packed_bits(
        n_weights=n_params,
        n_scales=n_tensors,
        scale_bits=scale_bits,
        header_bits=header_bits,
    )


@dataclass
class WMV5Config:
    obs_dim: int
    act_dim: int
    latent_dim: int = 16
    hidden_dim: int = 32
    mem_dim: int = 8
    max_mem_slots: int = 4
    mppi_horizon: int = 6
    mppi_samples: int = 48
    mppi_iters: int = 2
    mppi_temp: float = 0.35
    gamma: float = 0.96
    td_lambda: float = 0.90
    pool_capacity_bits: int = 40960
    pool_outlet_bits: int = 20480
    ledger_c: float = 1.0
    ledger_a: float = 0.25
    ledger_b_act: float = 0.50
    ledger_b_topo: float = 8.0
    enable_critic: bool = True
    enable_episodic_memory: bool = True
    enable_horizon_guard: bool = True
    enable_irrev_gate: bool = True
    enable_contact_meter: bool = True
    trap_risk_margin: float = 0.04
    support_z_limit: float = 6.5
    seed: int = 0


# =============================================================================
# ORGAN 2: BILLED KEY-VALUE EPISODIC MEMORY (FlatBitPool + LedgerJ)
# =============================================================================


class MemoryAttentionNet(nn.Module):
    """Differentiable key/value/query projections + learned write-salience scorer."""

    def __init__(self, obs_dim: int, mem_dim: int = 8) -> None:
        super().__init__()
        self.key_proj = nn.Linear(obs_dim, mem_dim)
        self.val_proj = nn.Linear(obs_dim, mem_dim)
        self.query_proj = nn.Linear(obs_dim, mem_dim)
        self.salience_net = nn.Sequential(
            nn.Linear(obs_dim, 12),
            nn.Tanh(),
            nn.Linear(12, 1),
        )
        # Start salience near zero so unsupervised novelty smoothly seeds early episodes
        nn.init.zeros_(self.salience_net[-1].weight)
        nn.init.zeros_(self.salience_net[-1].bias)
        self.attn_scale = float(math.sqrt(max(1, mem_dim)))

    def encode_key(self, obs: torch.Tensor) -> torch.Tensor:
        return self.key_proj(obs)

    def encode_val(self, obs: torch.Tensor) -> torch.Tensor:
        return self.val_proj(obs)

    def encode_query(self, obs: torch.Tensor) -> torch.Tensor:
        return self.query_proj(obs)

    def salience(self, obs: torch.Tensor) -> torch.Tensor:
        return self.salience_net(obs).squeeze(-1)

    def attend(
        self, query_obs: torch.Tensor, slot_obs: torch.Tensor, temp: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable scaled dot-product attention with unified salience bias.

        Args:
            query_obs: (B, obs_dim) or (obs_dim,)
            slot_obs:  (B, S, obs_dim) or (S, obs_dim)
        Returns:
            ctx:     (B, mem_dim) or (mem_dim,)
            weights: (B, S) or (S,)
        """
        single = query_obs.ndim == 1
        if single:
            q = self.encode_query(query_obs.unsqueeze(0)).unsqueeze(1)  # (1, 1, M)
            k = self.encode_key(slot_obs).unsqueeze(0)  # (1, S, M)
            v = self.encode_val(slot_obs).unsqueeze(0)  # (1, S, M)
            sal_b = self.salience(slot_obs).unsqueeze(0)  # (1, S)
        else:
            q = self.encode_query(query_obs).unsqueeze(1)  # (B, 1, M)
            k = self.encode_key(slot_obs)  # (B, S, M)
            v = self.encode_val(slot_obs)  # (B, S, M)
            bsz, n_s, odim = slot_obs.shape
            sal_b = self.salience(slot_obs.reshape(bsz * n_s, odim)).reshape(bsz, n_s)
        logits = (torch.sum(q * k, dim=-1) / self.attn_scale) * float(temp) + sal_b
        weights = F.softmax(logits, dim=-1)
        ctx = torch.sum(weights.unsqueeze(-1) * v, dim=1)  # (B, M)
        if single:
            return ctx.squeeze(0), weights.squeeze(0)
        return ctx, weights


@dataclass
class MemorySlot:
    rid: str
    obs_vec: np.ndarray
    reuse_u: float
    created_tick: int
    last_hit_tick: int
    bits: int


class BilledEpisodicMemory:
    """Key-value episodic memory strictly billed slot-by-slot in Layer 1 `FlatBitPool`.

    Every write, eviction, and episode reset executes synchronous `pool.commit(...)`
    with `pool.assert_invariants()` and Layer 1 `LedgerJ` 3-zone Growth / Hysteresis /
    Apoptosis admission and eviction rules.
    """

    def __init__(
        self,
        obs_dim: int,
        mem_dim: int,
        max_slots: int,
        pool: FlatBitPool,
        ledger: LedgerJ,
        net: MemoryAttentionNet,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.mem_dim = int(mem_dim)
        self.max_slots = int(max_slots)
        self.pool = pool
        self.ledger = ledger
        self.net = net
        # Exact per-slot int4 billing: packed (obs_dim + key_dim + val_dim) payload
        self.slot_bits = int4_packed_bits(
            n_weights=self.obs_dim + 2 * self.mem_dim,
            n_scales=3,
            scale_bits=8,
            header_bits=16,
        )
        self.slots: list[MemorySlot] = []
        self._next_id = 0
        self._tick = 0
        self.obs_ema = np.zeros(self.obs_dim, dtype=np.float32)
        self.obs_seen = 0
        # Telemetry counters
        self.total_writes = 0
        self.total_evictions = 0
        self.apoptosis_evictions = 0
        self.hysteresis_holds = 0
        self.pool_overflows = 0

    def reset_episode(self) -> None:
        """Synchronously retire all episodic activation slots from `FlatBitPool`."""
        if not self.slots:
            return
        # Evict in outlet-safe chunks if needed so `FlatBitPool` outlet_bits is never exceeded
        while self.slots:
            chunk_ids: list[str] = []
            chunk_bits = 0
            while self.slots and (chunk_bits + self.slots[-1].bits <= self.pool.outlet_bits):
                sl = self.slots.pop()
                chunk_ids.append(sl.rid)
                chunk_bits += sl.bits
            if not chunk_ids:
                raise RuntimeError("Single memory slot exceeds FlatBitPool outlet_bits")
            ok, why = self.pool.commit(add_records=(), evict_ids=tuple(chunk_ids))
            if not ok:
                self.pool_overflows += 1
                raise AssertionError(f"Episodic reset commit failed: {why}")
        self.pool.assert_invariants()

    @torch.no_grad()
    def _score_obs_batch(self, obs_mat: np.ndarray) -> np.ndarray:
        """Vectorized oracle-free utility score = learned salience + unsupervised novelty."""
        obs_t = torch.tensor(obs_mat, dtype=torch.float32)
        sal = self.net.salience(obs_t).cpu().numpy().reshape(-1)
        novelty = np.linalg.norm(obs_mat - self.obs_ema[None, :], axis=1)
        return (sal + 0.65 * novelty).astype(np.float64)

    def observe_and_write(self, obs: np.ndarray) -> dict[str, object]:
        """Score incoming observation and synchronously admit/evict inside `FlatBitPool`."""
        vec = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        self._tick += 1
        self.obs_seen += 1
        alpha_ema = min(0.25, 1.0 / float(self.obs_seen)) if self.obs_seen <= 20 else 0.03
        self.obs_ema = (1.0 - alpha_ema) * self.obs_ema + alpha_ema * vec

        if self.slots:
            batch = np.vstack([np.stack([sl.obs_vec for sl in self.slots], axis=0), vec[None, :]])
            scores = self._score_obs_batch(batch)
            for sl, sc in zip(self.slots, scores[:-1]):
                sl.reuse_u = float(sc)
            cand_u = float(scores[-1])
        else:
            cand_u = float(self._score_obs_batch(vec[None, :])[0])
        cand_zone, _ = self.ledger.zone(cand_u, stored=False, tier="activation")

        # Case 1: Free capacity in both slot cap and Layer 1 FlatBitPool
        if len(self.slots) < self.max_slots and self.pool.free_bits >= self.slot_bits:
            rid = f"ep_slot_{self._next_id}"
            self._next_id += 1
            rec = FlowRecord(rid=rid, bits=self.slot_bits, tier="activation")
            ok, why = self.pool.commit(add_records=(rec,), evict_ids=())
            if not ok:
                self.pool_overflows += 1
                return {"written": False, "reason": why, "zone": cand_zone}
            self.slots.append(MemorySlot(rid, vec.copy(), cand_u, self._tick, self._tick, self.slot_bits))
            self.total_writes += 1
            self.pool.assert_invariants()
            return {"written": True, "evicted": None, "zone": cand_zone, "reuse_u": cand_u}

        # Case 2: At capacity -> Layer 1 LedgerJ 3-zone Growth/Hysteresis/Apoptosis eviction
        if not self.slots:
            return {"written": False, "reason": "pool_full_no_slots", "zone": cand_zone}

        victim_idx = min(range(len(self.slots)), key=lambda i: (self.slots[i].reuse_u, self.slots[i].last_hit_tick))
        victim = self.slots[victim_idx]
        v_zone, v_keep = self.ledger.zone(victim.reuse_u, stored=True, tier="activation")
        hyst_margin = self.ledger.a + self.ledger.b_act

        allow_evict = False
        if (not v_keep) and (cand_u > victim.reuse_u):
            # Victim entered LedgerJ APOPTOSIS zone (< c - b_act)
            allow_evict = True
            self.apoptosis_evictions += 1
        elif cand_u > victim.reuse_u + hyst_margin:
            # Incoming entry clears strict LedgerJ hysteresis switching barrier
            allow_evict = True
        else:
            self.hysteresis_holds += 1
            return {"written": False, "reason": f"ledger_hysteresis_hold({v_zone})", "zone": cand_zone}

        if allow_evict:
            rid = f"ep_slot_{self._next_id}"
            self._next_id += 1
            rec = FlowRecord(rid=rid, bits=self.slot_bits, tier="activation")
            ok, why = self.pool.commit(add_records=(rec,), evict_ids=(victim.rid,))
            if not ok:
                self.pool_overflows += 1
                return {"written": False, "reason": why, "zone": cand_zone}
            self.slots[victim_idx] = MemorySlot(rid, vec.copy(), cand_u, self._tick, self._tick, self.slot_bits)
            self.total_writes += 1
            self.total_evictions += 1
            self.pool.assert_invariants()
            return {"written": True, "evicted": victim.rid, "victim_zone": v_zone, "reuse_u": cand_u}
        return {"written": False, "reason": "retained", "zone": cand_zone}

    @torch.no_grad()
    def query(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Attend over currently billed slots; returns (mem_ctx, attn_weights)."""
        if not self.slots:
            return np.zeros(self.mem_dim, dtype=np.float32), np.zeros(0, dtype=np.float32)
        q_t = torch.tensor(np.asarray(obs, dtype=np.float32).reshape(self.obs_dim))
        s_t = torch.tensor(np.stack([sl.obs_vec for sl in self.slots], axis=0), dtype=torch.float32)
        ctx_t, w_t = self.net.attend(q_t, s_t)
        w_np = w_t.cpu().numpy()
        top_i = int(np.argmax(w_np))
        if w_np[top_i] > 0.35:
            self.slots[top_i].last_hit_tick = self._tick
        return ctx_t.cpu().numpy().astype(np.float32), w_np.astype(np.float32)

    def snapshot_slot_obs(self) -> np.ndarray:
        """Return padded (max_slots, obs_dim) array of currently billed slots for replay training."""
        out = np.zeros((self.max_slots, self.obs_dim), dtype=np.float32)
        for i, sl in enumerate(self.slots[: self.max_slots]):
            out[i] = sl.obs_vec
        return out


# =============================================================================
# ORGAN 0 & ORGAN 1: LATENT DYNAMICS + TD(LAMBDA) VALUE CRITIC
# =============================================================================


class LatentDynamicsOrgan(nn.Module):
    """Compact PyTorch latent encoder, residual dynamics, reward, and trap-hazard organ."""

    def __init__(self, obs_dim: int, mem_dim: int, act_dim: int, latent_dim: int = 16, hidden_dim: int = 32) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.mem_dim = int(mem_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim + mem_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.trap_head = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.obs_decoder = nn.Linear(latent_dim, obs_dim)
        # Initialize trap logit moderately negative (low prior trap prob until observed)
        nn.init.constant_(self.trap_head[-1].bias, -3.5)

    def encode(self, obs: torch.Tensor, mem_ctx: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([obs, mem_ctx], dim=-1))

    def decode_obs(self, z: torch.Tensor) -> torch.Tensor:
        return self.obs_decoder(z)

    def step_latent(self, z: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, act], dim=-1)
        z_next = torch.tanh(z + 0.5 * self.dynamics(za))
        r_hat = self.reward_head(za).squeeze(-1)
        p_trap = torch.sigmoid(self.trap_head(za).squeeze(-1))
        return z_next, r_hat, p_trap


class TDLambdaValueCritic(nn.Module):
    """Billed long-horizon Value Critic trained via exact backward TD(lambda) returns."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)

    @staticmethod
    def compute_td_lambda_targets(
        rewards: Sequence[float],
        dones: Sequence[bool],
        next_values: Sequence[float],
        gamma: float = 0.96,
        td_lambda: float = 0.90,
    ) -> np.ndarray:
        """Exact backward TD(lambda) return recursion G_t^(lambda) on an observed trajectory."""
        n = len(rewards)
        targets = np.zeros(n, dtype=np.float32)
        g_next = 0.0
        for t in range(n - 1, -1, -1):
            non_term = 0.0 if dones[t] else 1.0
            v_nxt = float(next_values[t]) * non_term
            boot = (1.0 - td_lambda) * v_nxt + td_lambda * (g_next * non_term)
            g_t = float(rewards[t]) + float(gamma) * boot
            targets[t] = g_t
            g_next = g_t
        return targets


# =============================================================================
# UNIFIED CLOSED-LOOP WORLD MODEL: OccamWorldModelV5
# =============================================================================


class OccamWorldModelV5:
    """Unified closed-loop world model welding live Layer 1 + 2A/2B operators with
    billed Dynamics, TD(lambda) Value Critic, and Key-Value Episodic Memory.
    """

    def __init__(self, cfg: WMV5Config) -> None:
        self.cfg = cfg
        torch.manual_seed(int(cfg.seed))
        self.rng = np.random.default_rng(int(cfg.seed))

        # --- Layer 1 Substrate & Ledger (LIVE occam_flow.layer1_axiom.axiom_core) ---
        self.pool = FlatBitPool(
            capacity_bits=int(cfg.pool_capacity_bits),
            outlet_bits=int(cfg.pool_outlet_bits),
        )
        self.ledger = LedgerJ(
            c=cfg.ledger_c,
            a=cfg.ledger_a,
            b_act=cfg.ledger_b_act,
            b_topo=cfg.ledger_b_topo,
        )

        # --- Layer 2A & 2B Frontier Operators (LIVE occam_flow) ---
        self.horizon_guard = ImaginationHorizonGuard()
        self.irrev_gate = IrreversibilityBarrierGate()
        self.carrier_binder = ActiveCarrierBinder()
        self.contact_meter = MixtureBitGainMeter(n_modes=2, n_components=3) if cfg.enable_contact_meter else None

        # --- Learned Organs (EVERY module explicitly billed in self.pool!) ---
        self.dynamics_organ = LatentDynamicsOrgan(
            obs_dim=cfg.obs_dim,
            mem_dim=cfg.mem_dim,
            act_dim=cfg.act_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
        )
        self.value_critic = (
            TDLambdaValueCritic(latent_dim=cfg.latent_dim, hidden_dim=cfg.hidden_dim)
            if cfg.enable_critic
            else None
        )
        self.mem_net = (
            MemoryAttentionNet(obs_dim=cfg.obs_dim, mem_dim=cfg.mem_dim)
            if cfg.enable_episodic_memory
            else None
        )
        self.episodic_memory = (
            BilledEpisodicMemory(
                obs_dim=cfg.obs_dim,
                mem_dim=cfg.mem_dim,
                max_slots=cfg.max_mem_slots,
                pool=self.pool,
                ledger=self.ledger,
                net=self.mem_net,
            )
            if (cfg.enable_episodic_memory and self.mem_net is not None)
            else None
        )

        self._billed_modules: dict[str, nn.Module] = {}
        self.pool_overflows = 0
        self._bill_static_module("organ_dynamics", self.dynamics_organ, tier="topology")
        if self.value_critic is not None:
            self._bill_static_module("organ_value_critic", self.value_critic, tier="topology")
        if self.mem_net is not None:
            self._bill_static_module("organ_episodic_attn", self.mem_net, tier="topology")
        if self.contact_meter is not None:
            self._bill_static_module("prober_contact_meter", self.contact_meter, tier="topology")

        # Optimizers
        dyn_params = list(self.dynamics_organ.parameters())
        if self.mem_net is not None:
            dyn_params += list(self.mem_net.parameters())
        self.dyn_opt = torch.optim.Adam(dyn_params, lr=8e-3, weight_decay=1e-4)
        self.critic_opt = (
            torch.optim.Adam(self.value_critic.parameters(), lr=8e-3)
            if self.value_critic is not None
            else None
        )

        # Online calibration statistics (strictly from observed transitions, zero oracle)
        self.eps_hat = 0.04
        self.eta_hat = 0.72
        self.z_mean = np.zeros(cfg.latent_dim, dtype=np.float32)
        self.z_std = np.ones(cfg.latent_dim, dtype=np.float32)
        self.support_calibrated = False
        self.trap_value_floor = 0.0

        # Active carrier adapter (carrier_mode in {"none", "obs", "act"})
        self.carrier_perm: tuple[int, ...] | None = None
        self.carrier_signs: tuple[int, ...] | None = None
        self.carrier_mode: str = "none"
        self.carrier_adapter_rid = "carrier_binding_adapter"

        # Telemetry
        self.horizon_guard_calls = 0
        self.k_star_history: list[int] = []
        self.off_support_halts = 0
        self.irrev_gate_calls = 0
        self.irrev_blocked_actions = 0
        self.irrev_allowed_actions = 0
        self.contact_lse_bits: float | None = None
        self.contact_map_certified: bool = False
        self.organs_frozen = False

    def _bill_static_module(self, rid: str, module: nn.Module, tier: str = "topology") -> int:
        bits = module_int4_bits(module)
        rec = FlowRecord(rid=rid, bits=bits, tier=tier)
        evict = (rid,) if rid in self.pool.records else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.pool_overflows += 1
            raise AssertionError(f"FlatBitPool rejected billing for {rid} ({bits} bits): {why}")
        self._billed_modules[rid] = module
        self.pool.assert_invariants()
        return bits

    def audit_bit_accounting(self) -> dict[str, object]:
        """Verify 0 overflows and exact billing of every module + episodic slot in `FlatBitPool`."""
        self.pool.assert_invariants()
        expected_mod_bits = {rid: module_int4_bits(m) for rid, m in self._billed_modules.items()}
        for rid, exp_b in expected_mod_bits.items():
            assert rid in self.pool.records, f"Unbilled module {rid}"
            assert self.pool.records[rid].bits == exp_b, f"Bit mismatch for {rid}"
        ep_bits = 0
        if self.episodic_memory is not None:
            for sl in self.episodic_memory.slots:
                assert sl.rid in self.pool.records, f"Unbilled episodic slot {sl.rid}"
                ep_bits += sl.bits
        adapter_bits = (
            self.pool.records[self.carrier_adapter_rid].bits
            if self.carrier_adapter_rid in self.pool.records
            else 0
        )
        total_expected = sum(expected_mod_bits.values()) + ep_bits + adapter_bits
        assert total_expected == self.pool.used_bits, (
            f"Pool accounting discrepancy: expected={total_expected} vs used={self.pool.used_bits}"
        )
        total_overflows = self.pool_overflows + (
            self.episodic_memory.pool_overflows if self.episodic_memory is not None else 0
        )
        assert total_overflows == 0, f"Detected FlatBitPool overflows: {total_overflows}"
        return {
            "used_bits": int(self.pool.used_bits),
            "capacity_bits": int(self.pool.capacity_bits),
            "free_bits": int(self.pool.free_bits),
            "module_bits": expected_mod_bits,
            "episodic_slot_bits": int(ep_bits),
            "carrier_adapter_bits": int(adapter_bits),
            "total_evicted_bits": int(self.pool.total_evicted_bits),
            "overflows": int(total_overflows),
        }

    def remap_obs_in(self, obs_port: np.ndarray) -> np.ndarray:
        """Map raw carrier-port observation into canonical organ coordinates."""
        arr = np.asarray(obs_port, dtype=np.float32).reshape(self.cfg.obs_dim)
        if self.carrier_mode != "obs" or self.carrier_perm is None or self.carrier_signs is None:
            return arr
        canon = np.zeros_like(arr)
        for dst, (src, sgn) in enumerate(zip(self.carrier_perm, self.carrier_signs)):
            canon[src] = float(sgn) * arr[dst]
        return canon

    def remap_act_out(self, act_canon: np.ndarray) -> np.ndarray:
        """Map canonical planned action out to the active carrier actuator port."""
        arr = np.asarray(act_canon, dtype=np.float32).reshape(self.cfg.act_dim)
        if self.carrier_mode != "act" or self.carrier_perm is None or self.carrier_signs is None:
            return arr
        port = np.zeros_like(arr)
        for canon_i, (port_j, sgn) in enumerate(zip(self.carrier_perm, self.carrier_signs)):
            port[port_j] = float(sgn) * arr[canon_i]
        return port

    def clear_carrier_binding(self) -> None:
        self.carrier_perm = None
        self.carrier_signs = None
        self.carrier_mode = "none"
        if self.carrier_adapter_rid in self.pool.records:
            ok, why = self.pool.commit(add_records=(), evict_ids=(self.carrier_adapter_rid,))
            if not ok:
                self.pool_overflows += 1
                raise AssertionError(f"Failed clearing carrier adapter: {why}")
            self.pool.assert_invariants()

    def freeze_organs(self, frozen: bool = True) -> None:
        self.organs_frozen = bool(frozen)
        for mod in (self.dynamics_organ, self.value_critic, self.mem_net):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(not self.organs_frozen)

    def reset_episode(self) -> None:
        if self.episodic_memory is not None:
            self.episodic_memory.reset_episode()

    def observe_step(self, obs_port: np.ndarray, query_memory: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Process raw observation through carrier adapter + BilledEpisodicMemory.

        Returns:
            (obs_canonical, mem_ctx)
        """
        obs_c = self.remap_obs_in(obs_port)
        if self.episodic_memory is not None:
            self.episodic_memory.observe_and_write(obs_c)
            if query_memory:
                mem_ctx, _ = self.episodic_memory.query(obs_c)
            else:
                mem_ctx = np.zeros(self.cfg.mem_dim, dtype=np.float32)
        else:
            mem_ctx = np.zeros(self.cfg.mem_dim, dtype=np.float32)
        return obs_c, mem_ctx

    def calibrate_contact_channel(
        self,
        y_train: np.ndarray,
        w_train: np.ndarray,
        y_eval: np.ndarray,
        w_eval: np.ndarray,
        steps: int = 200,
        lr: float = 0.10,
    ) -> dict[str, float]:
        """Calibrate multimodal contact transitions via live `MixtureBitGainMeter` (C26)."""
        if self.contact_meter is None:
            raise RuntimeError("contact_meter is disabled in WMV5Config")
        yt = torch.tensor(np.asarray(y_train, dtype=np.float32))
        wt = torch.tensor(np.asarray(w_train, dtype=np.int64))
        ye = torch.tensor(np.asarray(y_eval, dtype=np.float32))
        we = torch.tensor(np.asarray(w_eval, dtype=np.int64))
        nll = self.contact_meter.fit_nll(yt, wt, steps=steps, lr=lr)
        lse_bits = self.contact_meter.lse_bit_gain(ye, we)
        cert = self.contact_meter.symbolize_and_certify(ye, we)
        self.contact_lse_bits = float(lse_bits)
        self.contact_map_certified = bool(cert["certified_positive"] > 0.5)
        self.pool.assert_invariants()
        return {
            "nll": float(nll),
            "lse_bits": float(lse_bits),
            "col_max_sum": float(cert["col_max_sum"]),
            "certified_positive": float(cert["certified_positive"]),
        }

    def bind_new_carrier(
        self,
        channel_oracle: Callable[[np.ndarray], np.ndarray],
        d_dim: int,
        b_bind_probe: float,
        b_bind_exec: float,
        b_scratch: float,
        verify_mismatch_fn: Callable[[tuple[int, ...], tuple[int, ...]], float] | None = None,
        tol: float = 0.25,
        carrier_mode: str = "act",
    ) -> dict[str, object]:
        """Zero-shot signed-permutation carrier binding + Paid Abort-to-Cold-Start Gate (C28)."""
        stage0 = self.carrier_binder.paid_abort_decision(
            b_bind_probe=b_bind_probe,
            b_bind_exec=b_bind_exec,
            delta_mismatch=0.0,
            b_scratch=b_scratch,
            stage=0,
            valid_bijection=True,
        )
        if stage0["action"] == "cold_start":
            self.clear_carrier_binding()
            return {"stage0": stage0, "stage1": stage0, "binding": None, "action": "abort_to_cold_start"}

        bind_res = self.carrier_binder.bind_signed_permutation(
            channel_oracle=channel_oracle,
            d_dim=int(d_dim),
            tol=tol,
        )
        delta_mismatch = 0.0
        if bind_res.valid_bijection and verify_mismatch_fn is not None:
            delta_mismatch = float(verify_mismatch_fn(bind_res.perm_src_of_dst, bind_res.signs))

        stage1 = self.carrier_binder.paid_abort_decision(
            b_bind_probe=b_bind_probe,
            b_bind_exec=b_bind_exec,
            delta_mismatch=delta_mismatch,
            b_scratch=b_scratch,
            stage=1,
            valid_bijection=bind_res.valid_bijection,
        )
        if stage1["action"] == "reuse_bound_organ":
            self.carrier_perm = bind_res.perm_src_of_dst
            self.carrier_signs = bind_res.signs
            self.carrier_mode = str(carrier_mode)
            adapter_bits = int4_packed_bits(2 * int(d_dim), n_scales=1, scale_bits=8, header_bits=16)
            evict = (self.carrier_adapter_rid,) if self.carrier_adapter_rid in self.pool.records else ()
            ok, why = self.pool.commit(
                add_records=(FlowRecord(rid=self.carrier_adapter_rid, bits=adapter_bits, tier="topology"),),
                evict_ids=evict,
            )
            if not ok:
                self.pool_overflows += 1
                raise AssertionError(f"FlatBitPool rejected carrier adapter: {why}")
            self.pool.assert_invariants()
        else:
            self.clear_carrier_binding()

        return {
            "stage0": stage0,
            "stage1": stage1,
            "binding": bind_res,
            "delta_mismatch": float(delta_mismatch),
            "action": str(stage1["action"]),
        }

    @torch.no_grad()
    def _calibrate_online_stats(
        self,
        obs_t: torch.Tensor,
        mem_t: torch.Tensor,
        act_t: torch.Tensor,
        next_obs_t: torch.Tensor,
        next_mem_t: torch.Tensor,
    ) -> None:
        """Estimate online (eps_hat, eta_hat, support envelope) strictly from observed transitions."""
        z = self.dynamics_organ.encode(obs_t, mem_t)
        z_nxt_true = self.dynamics_organ.encode(next_obs_t, next_mem_t)
        z_nxt_pred, _, _ = self.dynamics_organ.step_latent(z, act_t)

        # Normalized 1-step latent prediction error eps_hat
        per_step_err = torch.norm(z_nxt_pred - z_nxt_true, dim=-1) / math.sqrt(float(self.cfg.latent_dim))
        self.eps_hat = float(torch.clamp(per_step_err.mean(), 0.002, 0.45).item())

        # Empirical Dobrushin contraction factor eta_hat via finite-difference sensitivity
        n_sub = min(128, len(z))
        z_sub = z[:n_sub]
        a_sub = act_t[:n_sub]
        delta = torch.randn_like(z_sub)
        delta = 0.05 * delta / (torch.norm(delta, dim=-1, keepdim=True) + 1e-8)
        z_p1, _, _ = self.dynamics_organ.step_latent(z_sub, a_sub)
        z_p2, _, _ = self.dynamics_organ.step_latent(z_sub + delta, a_sub)
        ratios = torch.norm(z_p2 - z_p1, dim=-1) / (torch.norm(delta, dim=-1) + 1e-8)
        self.eta_hat = float(torch.clamp(torch.median(ratios), 0.0, 0.99).item())

        # Verified latent support envelope
        self.z_mean = z.mean(dim=0).cpu().numpy().astype(np.float32)
        self.z_std = torch.clamp(z.std(dim=0), min=0.08).cpu().numpy().astype(np.float32)
        self.support_calibrated = True

    def train_world_model(
        self,
        episodes: Sequence[dict[str, np.ndarray]],
        dyn_steps: int = 85,
        critic_steps: int = 80,
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Train Dynamics Organ + TD(lambda) Value Critic on observed closed-loop episodes."""
        if self.organs_frozen or not episodes:
            return {"dyn_loss": 0.0, "critic_loss": 0.0, "eps_hat": self.eps_hat, "eta_hat": self.eta_hat}

        obs_all = np.concatenate([ep["obs"] for ep in episodes], axis=0)
        nobs_all = np.concatenate([ep["next_obs"] for ep in episodes], axis=0)
        mem_all = np.concatenate([ep["mem_ctx"] for ep in episodes], axis=0)
        nmem_all = np.concatenate([ep["next_mem_ctx"] for ep in episodes], axis=0)
        act_all = np.concatenate([ep["acts"] for ep in episodes], axis=0)
        rew_all = np.concatenate([ep["rewards"] for ep in episodes], axis=0)
        trap_all = np.concatenate([ep["traps"] for ep in episodes], axis=0)

        obs_t = torch.tensor(obs_all, dtype=torch.float32)
        nobs_t = torch.tensor(nobs_all, dtype=torch.float32)
        mem_t = torch.tensor(mem_all, dtype=torch.float32)
        nmem_t = torch.tensor(nmem_all, dtype=torch.float32)
        act_t = torch.tensor(act_all, dtype=torch.float32)
        rew_t = torch.tensor(rew_all, dtype=torch.float32)
        trap_t = torch.tensor(trap_all, dtype=torch.float32)

        n_total = len(obs_t)
        last_dyn_loss = 0.0
        for _ in range(int(dyn_steps)):
            if n_total > batch_size:
                idx = torch.randint(0, n_total, (batch_size,))
                bo, bm, ba, br, bno, bnm, btr = (
                    obs_t[idx], mem_t[idx], act_t[idx], rew_t[idx],
                    nobs_t[idx], nmem_t[idx], trap_t[idx],
                )
            else:
                bo, bm, ba, br, bno, bnm, btr = obs_t, mem_t, act_t, rew_t, nobs_t, nmem_t, trap_t

            self.dyn_opt.zero_grad()
            z = self.dynamics_organ.encode(bo, bm)
            z_nxt_true = self.dynamics_organ.encode(bno, bnm)
            z_nxt_pred, r_pred, p_trap = self.dynamics_organ.step_latent(z, ba)

            loss_recon = F.mse_loss(self.dynamics_organ.decode_obs(z), bo)
            loss_dyn = F.mse_loss(z_nxt_pred, z_nxt_true.detach()) + F.mse_loss(
                self.dynamics_organ.decode_obs(z_nxt_pred), bno
            )
            loss_rew = F.mse_loss(r_pred, br)
            loss_trap = F.binary_cross_entropy(torch.clamp(p_trap, 1e-5, 1.0 - 1e-5), btr)
            loss = loss_recon + 1.5 * loss_dyn + 1.0 * loss_rew + 1.5 * loss_trap
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dynamics_organ.parameters(), 5.0)
            self.dyn_opt.step()
            last_dyn_loss = float(loss.item())

        self._calibrate_online_stats(obs_t, mem_t, act_t, nobs_t, nmem_t)

        # Train Organ 1: TD(lambda) Value Critic on episodic returns
        last_critic_loss = 0.0
        if self.value_critic is not None and self.critic_opt is not None and critic_steps > 0:
            with torch.no_grad():
                ep_z = [
                    self.dynamics_organ.encode(
                        torch.tensor(ep["obs"], dtype=torch.float32),
                        torch.tensor(ep["mem_ctx"], dtype=torch.float32),
                    )
                    for ep in episodes
                ]
                ep_zn = [
                    self.dynamics_organ.encode(
                        torch.tensor(ep["next_obs"], dtype=torch.float32),
                        torch.tensor(ep["next_mem_ctx"], dtype=torch.float32),
                    )
                    for ep in episodes
                ]
            z_flat = torch.cat(ep_z, dim=0)
            n_rounds = 4
            steps_per_round = max(1, int(critic_steps) // n_rounds)
            for _ in range(n_rounds):
                targ_list = []
                with torch.no_grad():
                    for ep, zn_t in zip(episodes, ep_zn):
                        v_nxt = self.value_critic(zn_t).cpu().numpy()
                        g_lam = TDLambdaValueCritic.compute_td_lambda_targets(
                            rewards=ep["rewards"],
                            dones=ep["dones"],
                            next_values=v_nxt,
                            gamma=self.cfg.gamma,
                            td_lambda=self.cfg.td_lambda,
                        )
                        targ_list.append(g_lam)
                targ_t = torch.tensor(np.concatenate(targ_list, axis=0), dtype=torch.float32)
                for _ in range(steps_per_round):
                    if len(z_flat) > batch_size:
                        idx = torch.randint(0, len(z_flat), (batch_size,))
                        bz, bt = z_flat[idx], targ_t[idx]
                    else:
                        bz, bt = z_flat, targ_t
                    self.critic_opt.zero_grad()
                    v_pred = self.value_critic(bz)
                    diff = bt - v_pred
                    # Expectile-weighted TD(lambda) Huber loss (tau=0.75) prevents suboptimal
                    # exploration trajectories from diluting optimal long-horizon value gradients
                    w_exp = torch.where(diff >= 0.0, 0.75, 0.25)
                    elem_loss = F.smooth_l1_loss(v_pred, bt, beta=2.0, reduction="none")
                    c_loss = torch.mean(w_exp * elem_loss)
                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.value_critic.parameters(), 5.0)
                    self.critic_opt.step()
                    last_critic_loss = float(c_loss.item())

        self.pool.assert_invariants()
        return {
            "dyn_loss": last_dyn_loss,
            "critic_loss": last_critic_loss,
            "eps_hat": self.eps_hat,
            "eta_hat": self.eta_hat,
        }

    def train_episodic_attention(
        self,
        decision_records: Sequence[dict[str, np.ndarray]],
        steps: int = 90,
    ) -> dict[str, float]:
        """Train episodic key/value/query attention + reward head + salience credit assignment."""
        if self.organs_frozen or not decision_records:
            return {"rew_loss": 0.0, "sal_loss": 0.0}

        obs_t = torch.tensor(np.stack([r["obs"] for r in decision_records], axis=0), dtype=torch.float32)
        act_t = torch.tensor(np.stack([r["act"] for r in decision_records], axis=0), dtype=torch.float32)
        rew_t = torch.tensor([float(r["reward"]) for r in decision_records], dtype=torch.float32)
        has_mem = self.mem_net is not None and ("slot_obs" in decision_records[0])
        slot_t = (
            torch.tensor(np.stack([r["slot_obs"] for r in decision_records], axis=0), dtype=torch.float32)
            if has_mem
            else None
        )

        last_rew_loss = 0.0
        last_sal_loss = 0.0
        for _ in range(int(steps)):
            self.dyn_opt.zero_grad()
            if has_mem and self.mem_net is not None and slot_t is not None:
                mem_ctx, attn_w = self.mem_net.attend(obs_t, slot_t)
            else:
                mem_ctx = torch.zeros((len(obs_t), self.cfg.mem_dim), dtype=torch.float32)
                attn_w = None

            z = self.dynamics_organ.encode(obs_t, mem_ctx)
            _, r_pred, _ = self.dynamics_organ.step_latent(z, act_t)
            rew_loss = F.mse_loss(r_pred, rew_t)
            recon_loss = F.mse_loss(self.dynamics_organ.decode_obs(z), obs_t)

            sal_loss = torch.tensor(0.0)
            if has_mem and self.mem_net is not None and slot_t is not None and attn_w is not None:
                # Prediction-gated attention credit assignment: only reinforce slots once
                # batch reward prediction has genuinely converged (prevents early noise
                # memorization from corrupting cue retention).
                pred_err = torch.abs(r_pred.detach() - rew_t)
                batch_mae = float(pred_err.mean().item())
                solved_mask = (pred_err < 2.5).float()
                if batch_mae < 3.0 and float(solved_mask.sum().item()) > 0.5:
                    bsz, n_s, odim = slot_t.shape
                    pred_sal = self.mem_net.salience(slot_t.reshape(bsz * n_s, odim)).reshape(bsz, n_s)
                    target_u = 0.10 + 1.90 * attn_w.detach()
                    per_elem = (pred_sal - target_u) ** 2
                    sal_loss = torch.sum(solved_mask.unsqueeze(-1) * per_elem) / (
                        float(n_s) * torch.clamp(solved_mask.sum(), min=1.0)
                    )

            total_loss = rew_loss + 0.25 * recon_loss + 0.30 * sal_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dynamics_organ.parameters(), 5.0)
            if self.mem_net is not None:
                torch.nn.utils.clip_grad_norm_(self.mem_net.parameters(), 5.0)
            self.dyn_opt.step()
            last_rew_loss = float(rew_loss.item())
            last_sal_loss = float(sal_loss.item())

        self.pool.assert_invariants()
        return {"rew_loss": last_rew_loss, "sal_loss": last_sal_loss}

    @torch.no_grad()
    def evaluate_transition_mismatch(
        self,
        obs_port: np.ndarray,
        act_port: np.ndarray,
        next_obs_port: np.ndarray,
        rewards: np.ndarray,
        perm_src_of_dst: tuple[int, ...],
        signs: tuple[int, ...],
        carrier_mode: str = "act",
    ) -> float:
        """Evaluate frozen-organ prediction MSE through a candidate carrier map (zero oracle)."""
        n = len(obs_port)
        d_o, d_a = self.cfg.obs_dim, self.cfg.act_dim
        if carrier_mode == "obs":
            oc = np.zeros((n, d_o), dtype=np.float32)
            noc = np.zeros((n, d_o), dtype=np.float32)
            ac = np.asarray(act_port, dtype=np.float32)
            for dst, (src, sgn) in enumerate(zip(perm_src_of_dst, signs)):
                oc[:, src] = float(sgn) * obs_port[:, dst]
                noc[:, src] = float(sgn) * next_obs_port[:, dst]
        else:
            oc = np.asarray(obs_port, dtype=np.float32)
            noc = np.asarray(next_obs_port, dtype=np.float32)
            ac = np.zeros((n, d_a), dtype=np.float32)
            for canon_i, (port_j, sgn) in enumerate(zip(perm_src_of_dst, signs)):
                ac[:, canon_i] = float(sgn) * act_port[:, port_j]
        ot = torch.tensor(oc, dtype=torch.float32)
        not_ = torch.tensor(noc, dtype=torch.float32)
        at = torch.tensor(ac, dtype=torch.float32)
        mt = torch.zeros((n, self.cfg.mem_dim), dtype=torch.float32)
        z = self.dynamics_organ.encode(ot, mt)
        z_nxt, r_pred, _ = self.dynamics_organ.step_latent(z, at)
        obs_mse = float(F.mse_loss(self.dynamics_organ.decode_obs(z_nxt), not_).item())
        rew_mse = float(F.mse_loss(r_pred, torch.tensor(rewards, dtype=torch.float32)).item())
        return obs_mse + 0.25 * rew_mse

    @torch.no_grad()
    def plan_action(
        self,
        obs_port: np.ndarray,
        mem_ctx: np.ndarray | None = None,
        action_low: float = -1.0,
        action_high: float = 1.0,
        explore_std: float = 0.0,
        horizon_override: int | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Closed-loop latent MPPI planner gated by C25 ImaginationHorizonGuard,
        C26 IrreversibilityBarrierGate, and bootstrapped by Organ 1 TDLambdaValueCritic.
        """
        obs_c = self.remap_obs_in(obs_port)
        if mem_ctx is None:
            if self.episodic_memory is not None:
                mem_arr, _ = self.episodic_memory.query(obs_c)
            else:
                mem_arr = np.zeros(self.cfg.mem_dim, dtype=np.float32)
        else:
            mem_arr = np.asarray(mem_ctx, dtype=np.float32).reshape(self.cfg.mem_dim)

        ot = torch.tensor(obs_c, dtype=torch.float32).unsqueeze(0)
        mt = torch.tensor(mem_arr, dtype=torch.float32).unsqueeze(0)
        z0 = self.dynamics_organ.encode(ot, mt)  # (1, Z)
        z0_np = z0.squeeze(0).cpu().numpy()

        # --- 1. Live C25 ImaginationHorizonGuard ---
        max_h = int(self.cfg.mppi_horizon if horizon_override is None else horizon_override)
        in_support = True
        if self.support_calibrated:
            z_scores = np.abs(z0_np - self.z_mean) / (self.z_std + 1e-6)
            in_support = bool(float(np.max(z_scores)) <= float(self.cfg.support_z_limit))

        guard_reason = "guard_disabled"
        if self.cfg.enable_horizon_guard:
            h_dec = self.horizon_guard.stopping_horizon(
                eps=_clean_frac(self.eps_hat),
                eta=_clean_frac(self.eta_hat),
                delta_dec=_clean_frac(0.60),
                c_arm=2,
                in_verified_support=in_support,
                max_bath_horizon=max_h,
            )
            k_star = max_h if h_dec.k_star is None else int(h_dec.k_star)
            guard_reason = h_dec.reason
            self.horizon_guard_calls += 1
            self.k_star_history.append(k_star)
            if not in_support:
                self.off_support_halts += 1
        else:
            k_star = max_h

        roll_h = max(1, k_star)
        k_num = int(self.cfg.mppi_samples)
        act_dim = int(self.cfg.act_dim)
        mean_seq = np.zeros((roll_h, act_dim), dtype=np.float32)
        std_seq = np.full((roll_h, act_dim), 0.75, dtype=np.float32)

        best_act_canon = np.zeros(act_dim, dtype=np.float32)
        n_blocked_last = 0

        for it in range(int(self.cfg.mppi_iters)):
            noise = self.rng.normal(0.0, 1.0, size=(k_num, roll_h, act_dim)).astype(np.float32)
            cand = np.clip(mean_seq[None, :, :] + std_seq[None, :, :] * noise, action_low, action_high)
            # Deterministic anchor trajectories so safe/extreme actions are always evaluated
            cand[0, :, :] = 0.0
            if k_num >= 3:
                cand[1, :, :] = action_low
                cand[2, :, :] = action_high
            if k_num >= 5 and act_dim >= 2:
                cand[3, :, 0] = action_high
                cand[3, :, 1:] = 0.0
                cand[4, :, 0] = action_low
                cand[4, :, 1:] = 0.0

            cand_t = torch.tensor(cand, dtype=torch.float32)  # (K, H, A)
            z_cur = z0.expand(k_num, -1).clone()
            total_ret = torch.zeros(k_num, dtype=torch.float32)
            surv_prob = torch.ones(k_num, dtype=torch.float32)
            r_step0 = torch.zeros(k_num, dtype=torch.float32)
            z_step1 = z_cur
            disc = 1.0

            for tau in range(roll_h):
                a_tau = cand_t[:, tau, :]
                z_nxt, r_hat, p_tr = self.dynamics_organ.step_latent(z_cur, a_tau)
                if tau == 0:
                    r_step0 = r_hat
                    z_step1 = z_nxt
                total_ret = total_ret + disc * r_hat
                surv_prob = surv_prob * (1.0 - torch.clamp(p_tr, 0.0, 0.999))
                z_cur = z_nxt
                disc *= float(self.cfg.gamma)
                if k_star == 0:
                    break

            # Terminal bootstrap via Organ 1 TDLambdaValueCritic at exact stopping frontier k*
            if self.value_critic is not None:
                v_term = self.value_critic(z_cur)
                total_ret = total_ret + disc * v_term
                v_s1 = self.value_critic(z_step1).cpu().numpy()
            else:
                v_s1 = np.zeros(k_num, dtype=np.float32)

            p_trap_traj = (1.0 - surv_prob).cpu().numpy()
            r0_np = r_step0.cpu().numpy()
            ret_np = total_ret.cpu().numpy()

            # --- 2. Live C26 IrreversibilityBarrierGate ---
            blocked = np.zeros(k_num, dtype=bool)
            if self.cfg.enable_irrev_gate:
                safe_idx = int(np.argmin(p_trap_traj))
                p_safe = float(p_trap_traj[safe_idx])
                r_safe = float(r0_np[safe_idx])
                omega_safe = max(0.0, float(v_s1[safe_idx]) - float(self.trap_value_floor))
                # If Critic is not yet warmed or disabled, fall back to safe-trajectory continuation proxy
                if omega_safe <= 1e-6 and float(ret_np[safe_idx]) > r_safe:
                    omega_safe = max(0.0, float(ret_np[safe_idx]) - r_safe)

                # Evaluate exact Fraction gate on every candidate exceeding trap_risk_margin,
                # plus at least one live attestation call on the highest-risk candidate per step.
                risky_indices = np.where(p_trap_traj > p_safe + self.cfg.trap_risk_margin)[0]
                eval_indices = (
                    risky_indices
                    if len(risky_indices) > 0
                    else np.array([int(np.argmax(p_trap_traj))], dtype=np.int64)
                )
                p_safe_f = _clean_frac(p_safe)
                omega_safe_f = _clean_frac(omega_safe)
                for idx_raw in eval_indices:
                    i = int(idx_raw)
                    p_i = float(p_trap_traj[i])
                    dg1_f = _clean_frac(float(r0_np[i]) - r_safe)
                    p_i_f = _clean_frac(p_i)
                    omega_i = min(omega_safe, max(0.0, float(v_s1[i]) - float(self.trap_value_floor)))
                    dec = self.irrev_gate.evaluate_action(
                        delta_g1=dg1_f,
                        p_trap_action=p_i_f,
                        p_trap_safe=p_safe_f,
                        omega_safe_rev=omega_safe_f,
                        omega_action_rev=_clean_frac(omega_i) if (p_i > p_safe + self.cfg.trap_risk_margin) else None,
                    )
                    self.irrev_gate_calls += 1
                    if (p_i > p_safe + self.cfg.trap_risk_margin) and (not dec.allow_action):
                        blocked[i] = True
                        self.irrev_blocked_actions += 1
                    else:
                        self.irrev_allowed_actions += 1

            n_blocked_last = int(np.sum(blocked))
            scores = np.where(blocked, -1e9, ret_np)
            s_max = float(np.max(scores))
            w_raw = np.exp(np.clip((scores - s_max) / max(1e-4, float(self.cfg.mppi_temp)), -40.0, 0.0))
            w_raw = np.where(blocked, 0.0, w_raw)
            w_sum = float(np.sum(w_raw))
            if w_sum <= 1e-12:
                best_idx = int(np.argmax(scores))
                mean_seq = cand[best_idx].copy()
            else:
                w = w_raw / w_sum
                mean_seq = np.tensordot(w, cand, axes=(0, 0)).astype(np.float32)
            std_seq = np.maximum(0.15, std_seq * 0.55)
            best_act_canon = mean_seq[0].copy()

        if explore_std > 0.0:
            best_act_canon = np.clip(
                best_act_canon + self.rng.normal(0.0, float(explore_std), size=act_dim).astype(np.float32),
                action_low,
                action_high,
            )

        act_port = self.remap_act_out(best_act_canon)
        return act_port, {
            "k_star": int(k_star),
            "in_verified_support": bool(in_support),
            "horizon_reason": guard_reason,
            "blocked_candidates": int(n_blocked_last),
        }
