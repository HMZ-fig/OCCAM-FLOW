"""OCCAM-FLOW v5 — Vectorized GPU-Ready Tensor Memory & Critic Arenas.

Replaces Python-list prototypes (`BilledEpisodicCell`, `BilledTDLambdaCritic`) with
contiguous PyTorch tensor arenas (CPU & CUDA ready) strictly governed by Layer 1
`ImmutableKernel` (`FlatBitPool`, synchronous `D_out` outlet, `int4_packed_bits`)
and Layer 3 `DissipativeInt4Organ` / `PortBridge` (C45 I4 Zero-Bit-Smuggling):

  1. `VectorizedEpisodicArena`:
     - Pre-allocated contiguous tensors (`keys`, `values`, `salience`, `valid_mask`)
       synchronized 1-to-1 with `ImmutableKernel.pool` via `slot_rids`.
     - Single vectorized `recall_batch` kernel (`torch.cdist` squared-L2 + salience
       weighting `salience / (1 + d2)`, masked by `valid_mask`, zero slot loops).
     - Synchronous `C35` `consolidate_low_salience(threshold)` keeping high-stakes
       `D_res` exceptions (`salience >= threshold`) and releasing low-salience slots
       strictly within `<= outlet_bits` per tick.

  2. `VectorizedTDLambdaCritic`:
     - `mode="tabular"`: contiguous `Tensor[n_states]` billed via `int4_packed_bits`
       with vectorized batched `[B, T]` `TD(lambda)` updates via `scatter_add_`.
     - `mode="neural"`: wraps `DissipativeInt4Organ(state_dim, hidden_dim, 1)` billed
       through `PortBridge` (fp32+Adam scratchpad -> exact symmetric `int4` freeze
       + synchronous `D_out` flush) for batched continuous `[B, T, state_dim]` states.

ZERO environment/simulator imports. ZERO privileged state access. CPU & CUDA ready.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .immutable_kernel import FlowRecord, ImmutableKernel
from .port_bridge import PortBridge
from .world_model_v5 import DissipativeInt4Organ, _quantize_tensor_int4_symmetric


class VectorizedEpisodicArena:
    """Contiguous GPU-ready episodic & D_res exception memory strictly billed in FlatBitPool."""

    def __init__(
        self,
        kernel: ImmutableKernel,
        d_key: int,
        max_slots: int = 32,
        bits_per_slot: int = 128,
        value_dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
        prefix: str = "vec_ep_slot",
    ) -> None:
        if int(d_key) <= 0:
            raise ValueError("d_key must be positive")
        if int(max_slots) <= 0:
            raise ValueError("max_slots must be positive")
        if int(bits_per_slot) < 0:
            raise ValueError("bits_per_slot must be non-negative")
        if value_dtype not in (torch.long, torch.int64, torch.int32, torch.float32, torch.float64):
            raise ValueError(f"Unsupported value_dtype: {value_dtype}")

        self.kernel = kernel
        self.d_key = int(d_key)
        self.max_slots = int(max_slots)
        self.bits_per_slot = int(bits_per_slot)
        self.value_dtype = value_dtype
        self.device = torch.device(device)
        self.prefix = str(prefix)

        # Pre-allocated contiguous tensor arena
        self.keys: torch.Tensor = torch.zeros((self.max_slots, self.d_key), dtype=torch.float32, device=self.device)
        self.values: torch.Tensor = torch.zeros((self.max_slots,), dtype=self.value_dtype, device=self.device)
        self.salience: torch.Tensor = torch.zeros((self.max_slots,), dtype=torch.float32, device=self.device)
        self.valid_mask: torch.Tensor = torch.zeros((self.max_slots,), dtype=torch.bool, device=self.device)
        self.slot_rids: list[str | None] = [None] * self.max_slots

        self._seq: int = 0
        self.last_consolidation_ticks: int = 0
        self.total_consolidation_ticks: int = 0

    @property
    def num_valid(self) -> int:
        return int(self.valid_mask.sum().item())

    @property
    def used_bits(self) -> int:
        return self.num_valid * self.bits_per_slot

    def _prepare_key(self, key: Sequence[float] | torch.Tensor) -> torch.Tensor:
        if isinstance(key, torch.Tensor):
            k = key.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        else:
            k = torch.tensor(key, dtype=torch.float32, device=self.device).reshape(-1)
        if k.numel() != self.d_key:
            raise ValueError(f"Expected key of length {self.d_key}, got {k.numel()}")
        return k

    def _prepare_value(self, value: int | float | torch.Tensor) -> int | float:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f"Expected scalar value, got shape {tuple(value.shape)}")
            raw = value.detach().item()
        else:
            raw = value
        return float(raw) if self.values.is_floating_point() else int(raw)

    def store(
        self,
        key: Sequence[float] | torch.Tensor,
        value: int | float | torch.Tensor,
        salience: float = 1.0,
    ) -> bool:
        """Bills `bits_per_slot` in FlatBitPool; evicts lowest-salience slot synchronously if full."""
        sal_f = float(salience)
        if not math.isfinite(sal_f):
            raise ValueError("salience must be finite")
        k_t = self._prepare_key(key)
        val_scalar = self._prepare_value(value)

        n_valid = self.num_valid
        need_evict = (n_valid >= self.max_slots) or (self.kernel.free_bits < self.bits_per_slot)

        evict_ids: list[str] = []
        if need_evict:
            if n_valid == 0:
                return False
            if self.bits_per_slot > self.kernel.outlet_bits:
                return False
            masked_sal = torch.where(
                self.valid_mask,
                self.salience,
                torch.full_like(self.salience, float("inf")),
            )
            target_idx = int(torch.argmin(masked_sal).item())
            if sal_f <= float(self.salience[target_idx].item()):
                return False
            old_rid = self.slot_rids[target_idx]
            if old_rid is None:
                return False
            evict_ids.append(old_rid)
        else:
            target_idx = int(torch.nonzero(~self.valid_mask, as_tuple=False)[0].item())

        self._seq += 1
        rid = f"{self.prefix}::{self._seq}"
        ok, _ = self.kernel.commit_records(
            add_records=[FlowRecord(rid=rid, bits=self.bits_per_slot, tier="activation", frozen=False)],
            evict_ids=evict_ids,
        )
        if not ok:
            return False

        self.keys[target_idx].copy_(k_t)
        self.values[target_idx] = val_scalar
        self.salience[target_idx] = sal_f
        self.valid_mask[target_idx] = True
        self.slot_rids[target_idx] = rid
        return True

    @torch.no_grad()
    def recall_batch(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single vectorized kernel: salience / (1 + ||q - k||^2), masked by valid_mask."""
        if not isinstance(queries, torch.Tensor):
            queries = torch.as_tensor(queries, dtype=torch.float32, device=self.device)
        if queries.ndim != 2 or queries.shape[1] != self.d_key:
            raise ValueError(f"Expected queries of shape [B, {self.d_key}], got {tuple(queries.shape)}")

        b_size = int(queries.shape[0])
        if b_size == 0:
            return (
                torch.empty((0,), dtype=self.values.dtype, device=self.device),
                torch.empty((0,), dtype=self.salience.dtype, device=self.device),
            )
        if not bool(self.valid_mask.any().item()):
            return (
                torch.zeros((b_size,), dtype=self.values.dtype, device=self.device),
                torch.zeros((b_size,), dtype=self.salience.dtype, device=self.device),
            )

        q = queries.to(device=self.device, dtype=self.keys.dtype)
        # Single BLAS/cuBLAS-backed pairwise squared-L2 kernel, zero Python loop over slots
        d2 = torch.cdist(q, self.keys, p=2.0).square()  # [B, max_slots]
        scores_all = self.salience.unsqueeze(0) / (1.0 + d2)  # [B, max_slots]
        scores_masked = scores_all.masked_fill(~self.valid_mask.unsqueeze(0), -float("inf"))
        best_scores, best_idx = scores_masked.max(dim=1)  # [B], [B]
        values_pred = self.values[best_idx]  # [B]
        return values_pred, best_scores

    @torch.no_grad()
    def recall(self, query: Sequence[float] | torch.Tensor) -> tuple[int | float | None, float]:
        """Single-query convenience wrapper matching BilledEpisodicCell.recall semantics."""
        if not bool(self.valid_mask.any().item()):
            return None, 0.0
        q_t = self._prepare_key(query).unsqueeze(0)
        vals, scores = self.recall_batch(q_t)
        v_raw = vals[0].item()
        v_out: int | float = float(v_raw) if self.values.is_floating_point() else int(v_raw)
        return v_out, float(scores[0].item())

    def _evict_indices_sync(self, indices: list[int]) -> tuple[int, int]:
        """Synchronously releases slot indices through D_out (<= outlet_bits per tick)."""
        if not indices:
            return 0, 0
        if self.bits_per_slot == 0:
            max_per_tick = len(indices)
        else:
            max_per_tick = self.kernel.outlet_bits // self.bits_per_slot
            if max_per_tick <= 0:
                return 0, 0

        evicted = 0
        ticks = 0
        for start in range(0, len(indices), max_per_tick):
            batch = indices[start : start + max_per_tick]
            rids = [self.slot_rids[idx] for idx in batch]
            if any(rid is None for rid in rids):
                raise RuntimeError("Desynchronized slot_rids detected during synchronous eviction")
            ok, why = self.kernel.commit_records(evict_ids=[rid for rid in rids if rid is not None])
            if not ok:
                raise RuntimeError(f"Synchronous D_out eviction failed: {why}")
            idx_t = torch.tensor(batch, dtype=torch.long, device=self.device)
            self.valid_mask[idx_t] = False
            self.salience[idx_t] = 0.0
            self.keys[idx_t] = 0.0
            self.values[idx_t] = 0
            for idx in batch:
                self.slot_rids[idx] = None
            evicted += len(batch)
            ticks += 1
        return evicted, ticks

    def consolidate_low_salience(self, threshold: float) -> int:
        """C35 selective consolidation: keeps salience >= threshold, evicts < threshold via D_out."""
        thresh = float(threshold)
        evict_mask = self.valid_mask & (self.salience < thresh)
        evict_indices = torch.nonzero(evict_mask, as_tuple=False).flatten().tolist()
        evicted, ticks = self._evict_indices_sync(evict_indices)
        self.last_consolidation_ticks = ticks
        self.total_consolidation_ticks += ticks
        return evicted

    def clear_all_sync(self) -> int:
        """Synchronously releases all occupied slots through D_out; returns tick count."""
        valid_indices = torch.nonzero(self.valid_mask, as_tuple=False).flatten().tolist()
        _, ticks = self._evict_indices_sync(valid_indices)
        self.last_consolidation_ticks = ticks
        self.total_consolidation_ticks += ticks
        return ticks

    def assert_pool_sync(self) -> bool:
        """Verifies exact 1-to-1 invariant between tensor arena and ImmutableKernel.pool."""
        self.kernel.assert_intact()
        valid_list = self.valid_mask.detach().to("cpu").tolist()
        for idx, is_valid in enumerate(valid_list):
            rid = self.slot_rids[idx]
            if is_valid:
                if rid is None or rid not in self.kernel.pool.records:
                    raise AssertionError(f"Valid slot {idx} missing from FlatBitPool: rid={rid}")
                if self.kernel.pool.records[rid].bits != self.bits_per_slot:
                    raise AssertionError(f"Slot {idx} bit mismatch in FlatBitPool")
            else:
                if rid is not None:
                    raise AssertionError(f"Invalid slot {idx} still holds rid={rid}")
        return True


class VectorizedTDLambdaCritic:
    """Vectorized GPU-ready TD(lambda) Critic supporting tabular and continuous neural modes.

    Modes:
      - ``mode="tabular"``: Contiguous ``Tensor[n_states]`` billed via ``int4_packed_bits``.
      - ``mode="neural"``: Wraps ``DissipativeInt4Organ(state_dim, hidden_dim, 1)`` with full
        C45 I4 scratchpad billing via ``PortBridge`` and exact symmetric ``int4`` freeze.
    """

    def __init__(
        self,
        kernel: ImmutableKernel,
        mode: str = "tabular",
        n_states: int | None = None,
        state_dim: int | None = None,
        hidden_dim: int = 32,
        gamma: float = 0.96,
        lam: float = 0.85,
        lr: float | None = None,
        bits_per_entry: int = 8,
        lipschitz_cap: float = 0.90,
        m_opt_bits: int = 96,
        header_bits: int = 16,
        rid: str = "critic::vec_td_lambda_v5",
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        if mode not in ("tabular", "neural"):
            raise ValueError(f"mode must be 'tabular' or 'neural', got {mode!r}")

        self.kernel = kernel
        self.mode = mode
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.bits_per_entry = int(bits_per_entry)
        self.lipschitz_cap = float(lipschitz_cap)
        self.m_opt_bits = int(m_opt_bits)
        self.header_bits = int(header_bits)
        self.rid = str(rid)
        self.device = torch.device(device)
        self.admitted: bool = False
        self.frozen_int4: bool = False
        self.freeze_info: dict | None = None

        self.n_states: int | None = None
        self.state_dim: int | None = None
        self.hidden_dim: int = int(hidden_dim)
        self.values: torch.Tensor | None = None
        self.organ: DissipativeInt4Organ | None = None
        self._bridge: PortBridge | None = None
        self._optimizer: torch.optim.Optimizer | None = None

        if self.mode == "tabular":
            if n_states is None or int(n_states) <= 0:
                raise ValueError("mode='tabular' requires positive n_states")
            self.n_states = int(n_states)
            self.lr = 0.35 if lr is None else float(lr)
            self.values = torch.zeros((self.n_states,), dtype=torch.float32, device=self.device)
            self.n_params = self.n_states
            self.n_scales = 1
            self.frozen_bits = self.kernel.packed_int4_bits(
                self.n_states,
                n_scales=1,
                scale_bits=self.bits_per_entry,
                header_bits=self.header_bits,
            )
            self.plastic_bits = self.frozen_bits
            self.bits = self.frozen_bits
        else:
            if state_dim is None or int(state_dim) <= 0:
                raise ValueError("mode='neural' requires positive state_dim")
            if self.hidden_dim <= 0:
                raise ValueError("mode='neural' requires positive hidden_dim")
            self.state_dim = int(state_dim)
            self.lr = 0.01 if lr is None else float(lr)
            if seed is not None:
                devices = [self.device] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(seed))
                    self.organ = DissipativeInt4Organ(
                        in_dim=self.state_dim,
                        hidden_dim=self.hidden_dim,
                        out_dim=1,
                        lipschitz_cap=self.lipschitz_cap,
                    ).to(self.device)
            else:
                self.organ = DissipativeInt4Organ(
                    in_dim=self.state_dim,
                    hidden_dim=self.hidden_dim,
                    out_dim=1,
                    lipschitz_cap=self.lipschitz_cap,
                ).to(self.device)
            self._bridge = PortBridge(self.kernel)
            self.n_params = self.organ.n_params()
            self.n_scales = sum(1 for _ in self.organ.parameters())
            self.frozen_bits = self.kernel.packed_int4_bits(
                self.n_params,
                n_scales=self.n_scales,
                scale_bits=self.bits_per_entry,
                header_bits=self.header_bits,
            )
            self.plastic_bits = self.n_params * self.m_opt_bits
            if self.plastic_bits < self.frozen_bits:
                raise ValueError("m_opt_bits too small: plastic_bits must be >= frozen_bits")
            self.bits = self.frozen_bits

    @property
    def current_billed_bits(self) -> int:
        if not self.admitted:
            return 0
        if self.frozen_int4 or self.mode == "tabular":
            return self.frozen_bits
        return self.plastic_bits

    def admit_to_pool(self) -> bool:
        """Strictly bills critic capacity in FlatBitPool (fail-closed with 0 overflows)."""
        if self.admitted:
            return True
        if self.mode == "tabular":
            if self.kernel.free_bits < self.frozen_bits:
                return False
            ok, _ = self.kernel.commit_records(
                add_records=[FlowRecord(rid=self.rid, bits=self.frozen_bits, tier="topology", frozen=False)]
            )
            self.admitted = ok
            return ok

        assert self._bridge is not None and self.organ is not None
        ok, _, _ = self._bridge.reserve_plastic_scratchpad(
            organ_id=self.rid,
            delta_p=self.n_params,
            m_opt_bits=self.m_opt_bits,
            n_scales=self.n_scales,
            scale_bits=self.bits_per_entry,
            header_bits=self.header_bits,
        )
        if not ok:
            return False
        self._optimizer = torch.optim.Adam(self.organ.parameters(), lr=self.lr)
        self.admitted = True
        return True

    @torch.no_grad()
    def values_batch(self, states: torch.Tensor) -> torch.Tensor:
        """Vectorized value query on discrete indices `[...]` or continuous states `[..., state_dim]`."""
        if self.mode == "tabular":
            assert self.values is not None
            idx = torch.as_tensor(states, dtype=torch.long, device=self.device)
            if not self.admitted:
                return torch.zeros(idx.shape, dtype=torch.float32, device=self.device)
            return self.values[idx]

        assert self.organ is not None and self.state_dim is not None
        x = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        if x.ndim < 1 or x.shape[-1] != self.state_dim:
            raise ValueError(f"Expected continuous states [..., {self.state_dim}], got {tuple(x.shape)}")
        if not self.admitted:
            return torch.zeros(x.shape[:-1], dtype=torch.float32, device=self.device)
        return self.organ(x).squeeze(-1)

    @torch.no_grad()
    def value(self, state: int | Sequence[float] | torch.Tensor) -> float:
        """Single-state scalar convenience query."""
        if self.mode == "tabular":
            assert self.values is not None
            if not self.admitted:
                return 0.0
            return float(self.values[int(state)].item())
        assert self.state_dim is not None
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, self.state_dim)
        return float(self.values_batch(x).item())

    def _compute_td_lambda_targets(
        self,
        v_next_all: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Vectorized backward TD(lambda) targets across [B, T] (truncation-safe, zero loop over B)."""
        b_size, t_len = rewards.shape
        not_done = (~dones).float()
        g = torch.zeros((b_size,), dtype=torch.float32, device=self.device)
        targets = torch.zeros((b_size, t_len), dtype=torch.float32, device=self.device)
        vm_f = None if valid_mask is None else valid_mask.float()

        for t in range(t_len - 1, -1, -1):
            nd_t = not_done[:, t]
            v_nxt = v_next_all[:, t]
            if t == t_len - 1:
                g_cont = v_nxt
            elif valid_mask is not None:
                g_cont = torch.where(valid_mask[:, t + 1], g, v_nxt)
            else:
                g_cont = g
            td_t = rewards[:, t] + self.gamma * nd_t * ((1.0 - self.lam) * v_nxt + self.lam * g_cont)
            if vm_f is not None:
                td_t = td_t * vm_f[:, t]
            g = td_t
            targets[:, t] = td_t
        return targets

    def update_episodes_batch(
        self,
        states: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        n_grad_steps: int = 1,
    ) -> dict:
        """Vectorized batched TD(lambda) update over `[B, T]` (tabular) or `[B, T, state_dim]` (neural)."""
        if not self.admitted:
            return {"updated": False, "reason": "not_admitted", "td_mse": 0.0, "n_transitions": 0}
        if self.frozen_int4:
            return {"updated": False, "reason": "frozen_int4", "td_mse": 0.0, "n_transitions": 0}

        rew_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
        if rew_t.ndim != 2 or done_t.shape != rew_t.shape:
            raise ValueError(f"Expected rewards/dones of shape [B, T], got {tuple(rew_t.shape)} and {tuple(done_t.shape)}")
        b_size, t_len = rew_t.shape
        if valid_mask is not None:
            vm_t = torch.as_tensor(valid_mask, dtype=torch.bool, device=self.device)
            if vm_t.shape != (b_size, t_len):
                raise ValueError(f"Expected valid_mask of shape {(b_size, t_len)}, got {tuple(vm_t.shape)}")
        else:
            vm_t = None

        if self.mode == "tabular":
            assert self.values is not None and self.n_states is not None
            s_t = torch.as_tensor(states, dtype=torch.long, device=self.device)
            ns_t = torch.as_tensor(next_states, dtype=torch.long, device=self.device)
            if s_t.shape != (b_size, t_len) or ns_t.shape != (b_size, t_len):
                raise ValueError(f"Tabular mode expects states/next_states of shape {(b_size, t_len)}")

            with torch.no_grad():
                v_next_all = self.values[ns_t]
                targets = self._compute_td_lambda_targets(v_next_all, rew_t, done_t, vm_t)
                flat_s = s_t.reshape(-1)
                flat_tgt = targets.reshape(-1)
                flat_w = torch.ones_like(flat_tgt) if vm_t is None else vm_t.reshape(-1).float()
                flat_err = (flat_tgt - self.values[flat_s]) * flat_w
                n_trans = float(flat_w.sum().item())
                td_mse = float(((flat_err * flat_err).sum() / max(1.0, n_trans)).item())

                err_sum = torch.zeros((self.n_states,), dtype=torch.float32, device=self.device)
                cnt_sum = torch.zeros((self.n_states,), dtype=torch.float32, device=self.device)
                err_sum.scatter_add_(0, flat_s, flat_err)
                cnt_sum.scatter_add_(0, flat_s, flat_w)
                visited = cnt_sum > 0
                delta = torch.zeros_like(self.values)
                delta[visited] = err_sum[visited] / cnt_sum[visited]
                self.values.add_(delta, alpha=self.lr)
                n_updated = int(visited.sum().item())

            return {
                "updated": True,
                "td_mse": td_mse,
                "n_transitions": int(n_trans),
                "n_states_updated": n_updated,
            }

        # Continuous neural mode: batched TD(lambda) targets + dissipative Adam steps
        assert self.organ is not None and self._optimizer is not None and self.state_dim is not None
        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        ns_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        expected_shape = (b_size, t_len, self.state_dim)
        if s_t.shape != expected_shape or ns_t.shape != expected_shape:
            raise ValueError(f"Neural mode expects states/next_states of shape {expected_shape}")

        with torch.no_grad():
            v_next_all = self.organ(ns_t).squeeze(-1)
            targets = self._compute_td_lambda_targets(v_next_all, rew_t, done_t, vm_t)

        vm_f = None if vm_t is None else vm_t.float()
        denom = float(b_size * t_len) if vm_f is None else max(1.0, float(vm_f.sum().item()))
        steps = max(1, int(n_grad_steps))
        loss_init = 0.0
        loss_final = 0.0
        for step_i in range(steps):
            self._optimizer.zero_grad()
            pred = self.organ(s_t).squeeze(-1)
            if vm_f is None:
                loss = F.mse_loss(pred, targets)
            else:
                loss = ((pred - targets).square() * vm_f).sum() / denom
            if step_i == 0:
                loss_init = float(loss.item())
            loss.backward()
            self._optimizer.step()
            self.organ.enforce_dissipativity_()
            loss_final = float(loss.item())

        return {
            "updated": True,
            "td_mse": loss_init,
            "loss_final": loss_final,
            "n_transitions": int(denom),
            "grad_steps": steps,
        }

    def update_episode(self, trajectory: Sequence[tuple[int, float, int, bool]]) -> dict:
        """Single-episode tabular convenience wrapper compatible with BilledTDLambdaCritic."""
        if self.mode != "tabular":
            raise ValueError("update_episode(trajectory) is only for mode='tabular'")
        if not trajectory:
            return {"updated": False, "reason": "empty_trajectory", "td_mse": 0.0, "n_transitions": 0}
        s_t = torch.tensor([[int(s) for s, _, _, _ in trajectory]], dtype=torch.long, device=self.device)
        r_t = torch.tensor([[float(r) for _, r, _, _ in trajectory]], dtype=torch.float32, device=self.device)
        ns_t = torch.tensor([[int(ns) for _, _, ns, _ in trajectory]], dtype=torch.long, device=self.device)
        d_t = torch.tensor([[bool(d) for _, _, _, d in trajectory]], dtype=torch.bool, device=self.device)
        return self.update_episodes_batch(s_t, r_t, ns_t, d_t)

    def freeze_to_int4_(self) -> dict:
        """Quantizes critic weights to symmetric signed int4 and flushes plastic scratchpad via D_out."""
        if self.frozen_int4 and self.freeze_info is not None:
            return dict(self.freeze_info)
        if not self.admitted:
            return {"frozen": False, "reason": "not_admitted"}

        if self.mode == "tabular":
            assert self.values is not None
            with torch.no_grad():
                v_hat, scale, max_err = _quantize_tensor_int4_symmetric(self.values)
                self.values.copy_(v_hat)
            self.kernel.pool.records[self.rid].frozen = True
            self.frozen_int4 = True
            self.freeze_info = {
                "frozen": True,
                "status": "frozen_int4_tabular",
                "flush_ticks": 0,
                "n_params": self.n_params,
                "n_scales": 1,
                "scale": scale,
                "max_coord_err": max_err,
                "frozen_bits": self.frozen_bits,
                "used_bits_after_flush": self.kernel.used_bits,
                "overflow_attempts": self.kernel.overflow_attempts,
            }
            return dict(self.freeze_info)

        assert self.organ is not None and self._bridge is not None
        q_info = self.organ.freeze_to_int4_()
        committed, status, flush_ticks = self._bridge.commit_and_freeze_int4(
            organ_id=self.rid,
            i1_ok=True,
            i2_ok=True,
            i3_ok=True,
            metadata={"role": "td_lambda_critic", "quant_info": q_info},
        )
        self._optimizer = None
        self.frozen_int4 = bool(committed)
        self.freeze_info = {
            "frozen": bool(committed),
            "status": status,
            "flush_ticks": flush_ticks,
            "frozen_bits": self.frozen_bits,
            "plastic_bits": self.plastic_bits,
            "used_bits_after_flush": self.kernel.used_bits,
            "peak_used_bits": self.kernel.peak_used_bits,
            "overflow_attempts": self.kernel.overflow_attempts,
            **q_info,
        }
        return dict(self.freeze_info)


__all__ = [
    "VectorizedEpisodicArena",
    "VectorizedTDLambdaCritic",
]
