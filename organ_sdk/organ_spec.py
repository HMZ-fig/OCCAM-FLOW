"""The 5-Layer Standard Organ Contour (OrganCapsule) + 3 Heterogeneous Backends.

Every OrganCapsule carries the exact 5 standard layers:
  1. PortQuotientSignature (causal channel slice W^(k), dims, empirical signature)
  2. GaugeBinding (thin invertible obs/action adapter updated without mutating core)
  3. BitBill (bits_plastic, bits_frozen, damping_class in {b_act, b_topo}, d_out_cost)
  4. AttachedRGuard (Layer 2A RestartSupermartingaleR + Page-CUSUM, read-only to organ)
  5. ResidualHook (D_res routing & localized anomaly patch attachment)

Three heterogeneous backends:
  - Tier0ReflexOrgan: 8-bit frozen sign/gain reflex (0 BP).
  - Tier1AnalyticalRLSOrgan: closed-form Ridge-RLS -> int4 frozen matrix (0 BP).
  - Tier2LocalNeuralOrgan: 2-layer local-only NumPy BP strictly during plastic phase
    -> int4 quantized freeze -> BP strictly OFF (raises RuntimeError on backward/update).
"""
from dataclasses import dataclass
import math
import os
import sys
from typing import Optional
import numpy as np

_WAVE40_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "wave40-modular-occam-v3")
)
if _WAVE40_DIR not in sys.path:
    sys.path.insert(0, _WAVE40_DIR)

from occam_v3.axiom_core import int4_packed_bits  # noqa: E402
from occam_v3.referee_probe import (  # noqa: E402
    DyadicSwitchbackPaidReferee,
    OnlineMADPremiseGate,
    RestartSupermartingaleR,
    assert_redlines_intact,
    snapshot_redlines,
)

from .burst_gates import DyadicPhaseRefiner


class Int4QuantizedMatrix:
    """Losslessly JSON-serializable signed int4 [-7,+7] quantized affine map."""

    def __init__(
        self,
        q_weights: np.ndarray,
        row_exp_idx: np.ndarray,
        col_exps: np.ndarray,
        q_bias: Optional[np.ndarray] = None,
        bias_exp_idx: int = -1,
    ):
        self.q_weights = np.array(q_weights, dtype=np.int8, copy=True)
        self.row_exp_idx = np.array(row_exp_idx, dtype=np.int16, copy=True)
        self.col_exps = np.array(col_exps, dtype=np.int8, copy=True)
        self.d_out, self.d_in = self.q_weights.shape
        self.col_scales = 2.0 ** self.col_exps.astype(np.float64)
        self.row_scales = np.where(
            self.row_exp_idx >= 0,
            2.0 ** ((self.row_exp_idx.astype(np.float64) - 160.0) / 8.0),
            0.0,
        )
        self.W_eff = (
            self.q_weights.astype(np.float64) * self.row_scales[:, None]
        ) / self.col_scales[None, :]
        if q_bias is not None:
            self.q_bias = np.array(q_bias, dtype=np.int8, copy=True)
            self.bias_exp_idx = int(bias_exp_idx)
            self.bias_scale = (
                2.0 ** ((float(self.bias_exp_idx) - 160.0) / 8.0)
                if self.bias_exp_idx >= 0
                else 0.0
            )
            self.b_eff = self.q_bias.astype(np.float64) * self.bias_scale
            n_bias, n_bscale = int(self.q_bias.size), 1
        else:
            self.q_bias = None
            self.bias_exp_idx = -1
            self.bias_scale = 0.0
            self.b_eff = np.zeros(self.d_out, dtype=np.float64)
            n_bias, n_bscale = 0, 0
        self.packed_bits = int4_packed_bits(
            n_weights=int(self.q_weights.size) + n_bias,
            n_scales=int(self.d_out) + n_bscale,
            scale_bits=8,
            header_bits=8 + 4 * int(self.d_in),
        )
        # Lock read-only flags on quantized buffers
        self.q_weights.flags.writeable = False
        self.row_exp_idx.flags.writeable = False
        self.col_exps.flags.writeable = False
        self.W_eff.flags.writeable = False
        self.b_eff.flags.writeable = False
        if self.q_bias is not None:
            self.q_bias.flags.writeable = False

    @classmethod
    def from_float(cls, W: np.ndarray, b: Optional[np.ndarray] = None, col_scales=None):
        Wf = np.asarray(W, dtype=np.float64)
        d_out, d_in = Wf.shape
        if col_scales is not None:
            cs = np.maximum(np.asarray(col_scales, dtype=np.float64), 1e-6)
            col_exps = np.clip(np.round(np.log2(cs)), -8, 7).astype(np.int8)
        else:
            col_exps = np.zeros(d_in, dtype=np.int8)
        c_sc = 2.0 ** col_exps.astype(np.float64)
        W_s = Wf * c_sc[None, :]
        q_w = np.zeros((d_out, d_in), dtype=np.int8)
        r_exp = np.full(d_out, -1, dtype=np.int16)
        for i in range(d_out):
            m = float(np.max(np.abs(W_s[i])))
            if m >= 1e-12:
                idx = int(np.clip(round(math.log2(m / 7.0) * 8.0) + 160, 0, 255))
                r_exp[i] = idx
                s = 2.0 ** ((idx - 160.0) / 8.0)
                q_w[i] = np.clip(np.round(W_s[i] / s), -7, 7).astype(np.int8)
        if b is not None:
            bf = np.asarray(b, dtype=np.float64)
            bm = float(np.max(np.abs(bf)))
            if bm >= 1e-12:
                b_idx = int(np.clip(round(math.log2(bm / 7.0) * 8.0) + 160, 0, 255))
                bs = 2.0 ** ((b_idx - 160.0) / 8.0)
                q_b = np.clip(np.round(bf / bs), -7, 7).astype(np.int8)
            else:
                b_idx = -1
                q_b = np.zeros_like(bf, dtype=np.int8)
            return cls(q_w, r_exp, col_exps, q_b, b_idx)
        return cls(q_w, r_exp, col_exps, None, -1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        if xa.ndim == 1:
            return self.W_eff @ xa + self.b_eff
        return xa @ self.W_eff.T + self.b_eff[None, :]

    def to_dict(self) -> dict:
        return {
            "q_weights": self.q_weights.tolist(),
            "row_exp_idx": self.row_exp_idx.tolist(),
            "col_exps": self.col_exps.tolist(),
            "q_bias": None if self.q_bias is None else self.q_bias.tolist(),
            "bias_exp_idx": int(self.bias_exp_idx),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Int4QuantizedMatrix":
        return cls(
            q_weights=np.asarray(d["q_weights"], dtype=np.int8),
            row_exp_idx=np.asarray(d["row_exp_idx"], dtype=np.int16),
            col_exps=np.asarray(d["col_exps"], dtype=np.int8),
            q_bias=None if d["q_bias"] is None else np.asarray(d["q_bias"], dtype=np.int8),
            bias_exp_idx=int(d["bias_exp_idx"]),
        )


@dataclass
class PortQuotientSignature:
    """Layer 1 of OrganCapsule: causal quotient mask W^(k) & empirical port summary."""

    obs_dim: int
    action_dim: int
    active_channels: tuple
    tier_name: str = "tier1_rls"
    canonical_mean: tuple = ()
    canonical_std: tuple = ()
    canonical_act_sens: tuple = ()
    canonical_trans_mat: tuple = ()
    canonical_corr: tuple = ()
    dyadic_phase_bins: int = 8

    def __post_init__(self):
        self.dyadic_phase_bins = DyadicPhaseRefiner.validate_bins(self.dyadic_phase_bins)

    @property
    def core_dim(self) -> int:
        return len(self.active_channels)

    def to_dict(self) -> dict:
        return {
            "obs_dim": int(self.obs_dim),
            "action_dim": int(self.action_dim),
            "active_channels": [int(i) for i in self.active_channels],
            "tier_name": str(self.tier_name),
            "canonical_mean": [float(v) for v in self.canonical_mean],
            "canonical_std": [float(v) for v in self.canonical_std],
            "canonical_act_sens": [float(v) for v in self.canonical_act_sens],
            "canonical_trans_mat": [[float(x) for x in r] for r in self.canonical_trans_mat],
            "canonical_corr": [[float(x) for x in r] for r in self.canonical_corr],
            "dyadic_phase_bins": int(self.dyadic_phase_bins),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PortQuotientSignature":
        return cls(
            obs_dim=int(d["obs_dim"]),
            action_dim=int(d["action_dim"]),
            active_channels=tuple(int(i) for i in d["active_channels"]),
            tier_name=str(d["tier_name"]),
            canonical_mean=tuple(float(v) for v in d.get("canonical_mean", ())),
            canonical_std=tuple(float(v) for v in d.get("canonical_std", ())),
            canonical_act_sens=tuple(float(v) for v in d.get("canonical_act_sens", ())),
            canonical_trans_mat=tuple(
                tuple(float(x) for x in r) for r in d.get("canonical_trans_mat", ())
            ),
            canonical_corr=tuple(
                tuple(float(x) for x in r) for r in d.get("canonical_corr", ())
            ),
            dyadic_phase_bins=int(d.get("dyadic_phase_bins", 8)),
        )


class GaugeBinding:
    """Layer 2 of OrganCapsule: thin invertible obs/action adapter (zero core mutation)."""

    def __init__(
        self,
        channel_perm,
        obs_scale=None,
        obs_offset=None,
        act_matrix=None,
        act_offset=None,
        action_dim: Optional[int] = None,
    ):
        self.channel_perm = tuple(int(i) for i in channel_perm)
        d = len(self.channel_perm)
        self.obs_scale = (
            np.ones(d, dtype=np.float64)
            if obs_scale is None
            else np.array(obs_scale, dtype=np.float64, copy=True)
        )
        self.obs_offset = (
            np.zeros(d, dtype=np.float64)
            if obs_offset is None
            else np.array(obs_offset, dtype=np.float64, copy=True)
        )
        if act_matrix is None:
            da = 2 if action_dim is None else int(action_dim)
            self.act_matrix = np.eye(da, dtype=np.float64)
        else:
            self.act_matrix = np.array(act_matrix, dtype=np.float64, copy=True)
            da = int(self.act_matrix.shape[0])
        self.act_offset = (
            np.zeros(da, dtype=np.float64)
            if act_offset is None
            else np.array(act_offset, dtype=np.float64, copy=True)
        )

    @classmethod
    def identity(cls, active_channels, action_dim: int) -> "GaugeBinding":
        return cls(channel_perm=active_channels, action_dim=action_dim)

    def is_invertible(self, min_scale: float = 1e-4, min_det: float = 1e-4) -> bool:
        if len(set(self.channel_perm)) != len(self.channel_perm):
            return False
        if float(np.min(np.abs(self.obs_scale))) < min_scale:
            return False
        if abs(float(np.linalg.det(self.act_matrix))) < min_det:
            return False
        return True

    def encode_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float64)
        if x.ndim == 1:
            return (x[list(self.channel_perm)] - self.obs_offset) * self.obs_scale
        return (x[:, list(self.channel_perm)] - self.obs_offset[None, :]) * self.obs_scale[None, :]

    def decode_delta(self, core_delta: np.ndarray) -> np.ndarray:
        d = np.asarray(core_delta, dtype=np.float64)
        if d.ndim == 1:
            return d / self.obs_scale
        return d / self.obs_scale[None, :]

    def encode_action(self, raw_act: np.ndarray) -> np.ndarray:
        a = np.asarray(raw_act, dtype=np.float64)
        if a.ndim == 1:
            return self.act_matrix @ a + self.act_offset
        return a @ self.act_matrix.T + self.act_offset[None, :]

    def bit_cost(self) -> int:
        # Thin adapter storage bill: 4-bit perm + quantized obs_scale/offset + act_matrix
        n_w = int(self.act_matrix.size) + 2 * len(self.channel_perm)
        return int4_packed_bits(
            n_weights=n_w, n_scales=3, scale_bits=8, header_bits=4 * len(self.channel_perm)
        )

    def to_dict(self) -> dict:
        return {
            "channel_perm": [int(i) for i in self.channel_perm],
            "obs_scale": self.obs_scale.tolist(),
            "obs_offset": self.obs_offset.tolist(),
            "act_matrix": self.act_matrix.tolist(),
            "act_offset": self.act_offset.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GaugeBinding":
        return cls(
            channel_perm=d["channel_perm"],
            obs_scale=d["obs_scale"],
            obs_offset=d["obs_offset"],
            act_matrix=d["act_matrix"],
            act_offset=d["act_offset"],
        )


@dataclass
class BitBill:
    """Layer 3 of OrganCapsule: exact FlatBitPool & LedgerJ bit accounting."""

    bits_plastic: int
    bits_frozen: int
    damping_class: str = "b_act"
    d_out_cost: int = 0
    int4_packed_bits_verified: int = 0

    def __post_init__(self):
        if self.damping_class not in ("b_act", "b_topo"):
            raise ValueError(f"damping_class must be 'b_act' or 'b_topo', got {self.damping_class}")
        if self.bits_plastic < 0 or self.bits_frozen < 0 or self.d_out_cost < 0:
            raise ValueError("BitBill entries must be non-negative")

    @property
    def ledger_tier(self) -> str:
        return "topology" if self.damping_class == "b_topo" else "activation"

    def to_dict(self) -> dict:
        return {
            "bits_plastic": int(self.bits_plastic),
            "bits_frozen": int(self.bits_frozen),
            "damping_class": str(self.damping_class),
            "d_out_cost": int(self.d_out_cost),
            "int4_packed_bits_verified": int(self.int4_packed_bits_verified),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BitBill":
        return cls(
            bits_plastic=int(d["bits_plastic"]),
            bits_frozen=int(d["bits_frozen"]),
            damping_class=str(d["damping_class"]),
            d_out_cost=int(d["d_out_cost"]),
            int4_packed_bits_verified=int(d["int4_packed_bits_verified"]),
        )


class AttachedRGuard:
    """Layer 4 of OrganCapsule: Layer 2A RestartSupermartingaleR + Page-CUSUM witness.

    Structurally owned by Layer 2 and read-only to the organ: any attempt to alter
    refute_bits, gamma, cusum thresholds, or underlying referee instances raises AttributeError.
    """

    _LOCKED_ATTRS = frozenset(
        {
            "refute_bits",
            "gamma",
            "cusum_k",
            "cusum_h",
            "_referee_r",
            "_paid_ref",
            "_redline_snap",
            "_locked",
        }
    )

    def __init__(
        self,
        organ_id: str,
        refute_bits: float = 5.0,
        gamma: float = 0.85,
        cusum_k: float = 1.8,
        cusum_h: float = 10.0,
        baseline_mse: float = 0.02,
    ):
        object.__setattr__(self, "_locked", False)
        self.organ_id = str(organ_id)
        self.refute_bits = float(refute_bits)
        self.gamma = float(gamma)
        self.cusum_k = float(cusum_k)
        self.cusum_h = float(cusum_h)
        self._referee_r = RestartSupermartingaleR(
            refute_bits=self.refute_bits, gamma=self.gamma
        )
        self._referee_r.register_stream(self.organ_id, price_bits=5.0)
        self._paid_ref = DyadicSwitchbackPaidReferee(scales=(1, 2, 4))
        self._redline_snap = snapshot_redlines(
            referee_r=self._referee_r, paid_ref=self._paid_ref
        )
        self.baseline_mse = float(max(1e-6, baseline_mse))
        self.cusum_stat = 0.0
        self.steps_observed = 0
        self.mad_gate = OnlineMADPremiseGate()
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False) and name in self._LOCKED_ATTRS:
            raise AttributeError(
                f"AttachedRGuard red-line '{name}' is owned by Layer 2 and read-only to organs"
            )
        object.__setattr__(self, name, value)

    def assert_redlines_intact(self) -> bool:
        return assert_redlines_intact(
            self._redline_snap, referee_r=self._referee_r, paid_ref=self._paid_ref
        )

    def reset_monitor(self, baseline_mse: Optional[float] = None):
        self._referee_r.reset_refute(self.organ_id)
        self.cusum_stat = 0.0
        self.steps_observed = 0
        self.mad_gate.reset()
        if baseline_mse is not None:
            self.baseline_mse = float(max(1e-6, baseline_mse))

    def observe_step(self, pred_mse: float, null_mse: float = 1.0) -> dict:
        """Layer-2 invoked step witness: updates Ville-safe R and Page-CUSUM."""
        self.steps_observed += 1
        ratio = float(pred_mse) / max(self.baseline_mse, 1e-6)
        # Convert relative MSE blowup into predictive likelihood p_pred vs null p_alt=0.5
        # Under nominal baseline (ratio <= 1.2), p_pred >= 0.52 so E[R] <= 1 (Ville-safe)
        p_pred = max(0.03, min(0.85, 0.72 * math.exp(-0.22 * max(0.0, ratio - 1.0))))
        self._referee_r.observe_refute(self.organ_id, p_pred=p_pred, p_alt=0.5)
        self.cusum_stat = max(0.0, self.cusum_stat + (ratio - self.cusum_k))
        r_refuted = self._referee_r.is_refuted(self.organ_id)
        c_tripped = self.cusum_stat >= self.cusum_h
        return {
            "ratio": ratio,
            "r_log2": float(self._referee_r.refute_log2(self.organ_id)),
            "r_refuted": bool(r_refuted),
            "cusum_stat": float(self.cusum_stat),
            "cusum_tripped": bool(c_tripped),
            "tripped": bool(r_refuted or c_tripped),
        }

    @property
    def is_refuted(self) -> bool:
        return bool(
            self._referee_r.is_refuted(self.organ_id)
            or (self.cusum_stat >= self.cusum_h)
        )

    @property
    def refute_log2(self) -> float:
        return float(self._referee_r.refute_log2(self.organ_id))

    def to_dict(self) -> dict:
        return {
            "organ_id": self.organ_id,
            "refute_bits": self.refute_bits,
            "gamma": self.gamma,
            "cusum_k": self.cusum_k,
            "cusum_h": self.cusum_h,
            "baseline_mse": self.baseline_mse,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AttachedRGuard":
        return cls(
            organ_id=d["organ_id"],
            refute_bits=float(d["refute_bits"]),
            gamma=float(d["gamma"]),
            cusum_k=float(d["cusum_k"]),
            cusum_h=float(d["cusum_h"]),
            baseline_mse=float(d["baseline_mse"]),
        )


class ResidualHook:
    """Layer 5 of OrganCapsule: D_res anomaly routing & localized residual patch."""

    def __init__(
        self,
        explained_channels,
        residual_threshold: float = 0.15,
        patch_organ: Optional["OrganCapsule"] = None,
        patch_gate: Optional[dict] = None,
    ):
        self.explained_channels = tuple(int(c) for c in explained_channels)
        self.residual_threshold = float(residual_threshold)
        self.patch_organ = patch_organ
        self.patch_gate = patch_gate

    def gate_active(self, raw_obs: np.ndarray) -> bool:
        if self.patch_organ is None or self.patch_gate is None:
            return False
        w = np.asarray(self.patch_gate["weights"], dtype=np.float64)
        b = float(self.patch_gate["bias"])
        ch = self.patch_gate["obs_channels"]
        x = np.asarray(raw_obs, dtype=np.float64)[ch]
        return bool(float(w @ x + b) > 0.0)

    def attach_patch(self, patch_organ: "OrganCapsule", patch_gate: dict):
        self.patch_organ = patch_organ
        self.patch_gate = {
            "weights": [float(v) for v in patch_gate["weights"]],
            "bias": float(patch_gate["bias"]),
            "obs_channels": [int(c) for c in patch_gate["obs_channels"]],
        }

    def to_dict(self) -> dict:
        return {
            "explained_channels": [int(c) for c in self.explained_channels],
            "residual_threshold": float(self.residual_threshold),
            "patch_gate": self.patch_gate,
            "patch_organ": (
                None if self.patch_organ is None else self.patch_organ.to_package()
            ),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ResidualHook":
        po = d.get("patch_organ")
        return cls(
            explained_channels=d["explained_channels"],
            residual_threshold=float(d["residual_threshold"]),
            patch_organ=(None if po is None else OrganCapsule.from_package(po)),
            patch_gate=d.get("patch_gate"),
        )


class OrganCapsule:
    """5-Layer Standard Organ Contour (abstract base for Tier-0, Tier-1, Tier-2)."""

    BACKEND_TYPE = "base"
    TIER = -1

    def __init__(
        self,
        organ_id: str,
        signature: PortQuotientSignature,
        gauge: GaugeBinding,
        bit_bill: BitBill,
        r_guard: AttachedRGuard,
        residual_hook: ResidualHook,
        frozen: bool = False,
        reuse_count: float = 1.0,
    ):
        self.organ_id = str(organ_id)
        self.signature = signature
        self.gauge = gauge
        self.bit_bill = bit_bill
        self.r_guard = r_guard
        self.residual_hook = residual_hook
        self._frozen = bool(frozen)
        self.reuse_count = float(reuse_count)
        self.bp_steps_used = 0

    @property
    def frozen(self) -> bool:
        return self._frozen

    def _assert_plastic(self, op_name: str):
        if self._frozen:
            raise RuntimeError(
                f"OrganCapsule '{self.organ_id}' is frozen: '{op_name}' is strictly forbidden"
            )

    def _predict_core(self, core_obs: np.ndarray, core_act: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_main_only(self, raw_obs: np.ndarray, raw_act: np.ndarray) -> np.ndarray:
        core_obs = self.gauge.encode_obs(raw_obs)
        core_act = self.gauge.encode_action(raw_act)
        core_delta = self._predict_core(core_obs, core_act)
        return self.gauge.decode_delta(core_delta)

    def predict(self, raw_obs: np.ndarray, raw_act: np.ndarray) -> np.ndarray:
        main_delta = self.predict_main_only(raw_obs, raw_act)
        if self.residual_hook.gate_active(raw_obs):
            patch_delta = self.residual_hook.patch_organ.predict_main_only(raw_obs, raw_act)
            return main_delta + patch_delta
        return main_delta

    def predict_batch(self, raw_obs_mat: np.ndarray, raw_act_mat: np.ndarray) -> np.ndarray:
        core_obs = self.gauge.encode_obs(raw_obs_mat)
        core_act = self.gauge.encode_action(raw_act_mat)
        core_delta = self._predict_core(core_obs, core_act)
        main_deltas = self.gauge.decode_delta(core_delta)
        if self.residual_hook.patch_organ is not None and self.residual_hook.patch_gate is not None:
            w = np.asarray(self.residual_hook.patch_gate["weights"], dtype=np.float64)
            b = float(self.residual_hook.patch_gate["bias"])
            ch = self.residual_hook.patch_gate["obs_channels"]
            scores = raw_obs_mat[:, ch] @ w + b
            mask = scores > 0.0
            if np.any(mask):
                p_obs = self.residual_hook.patch_organ.gauge.encode_obs(raw_obs_mat[mask])
                p_act = self.residual_hook.patch_organ.gauge.encode_action(raw_act_mat[mask])
                p_core = self.residual_hook.patch_organ._predict_core(p_obs, p_act)
                main_deltas = main_deltas.copy()
                main_deltas[mask] += self.residual_hook.patch_organ.gauge.decode_delta(p_core)
        return main_deltas

    def frozen_weight_arrays(self) -> list:
        raise NotImplementedError

    def max_weight_delta(self, before_arrays: list) -> float:
        cur = self.frozen_weight_arrays()
        if len(cur) != len(before_arrays):
            return float("inf")
        diffs = [float(np.max(np.abs(a - b))) if a.size else 0.0 for a, b in zip(cur, before_arrays)]
        return max(diffs) if diffs else 0.0

    def backward(self, *args, **kwargs):
        self._assert_plastic("backward")
        raise NotImplementedError(f"{self.BACKEND_TYPE} does not use backpropagation")

    def update(self, *args, **kwargs):
        self._assert_plastic("update")
        raise NotImplementedError

    def freeze(self):
        raise NotImplementedError

    def _core_to_dict(self) -> dict:
        raise NotImplementedError

    def to_package(self) -> dict:
        return {
            "sdk_version": "occam-flow-v3.1",
            "backend_type": self.BACKEND_TYPE,
            "tier": int(self.TIER),
            "organ_id": self.organ_id,
            "frozen": bool(self._frozen),
            "reuse_count": float(self.reuse_count),
            "signature": self.signature.to_dict(),
            "gauge": self.gauge.to_dict(),
            "bit_bill": self.bit_bill.to_dict(),
            "r_guard": self.r_guard.to_dict(),
            "residual_hook": self.residual_hook.to_dict(),
            "core_payload": self._core_to_dict(),
        }

    @classmethod
    def from_package(cls, pkg: dict) -> "OrganCapsule":
        bt = pkg["backend_type"]
        registry = {
            "tier0_reflex": Tier0ReflexOrgan,
            "tier1_rls": Tier1AnalyticalRLSOrgan,
            "tier2_local_neural": Tier2LocalNeuralOrgan,
        }
        if bt not in registry:
            raise ValueError(f"Unknown OrganCapsule backend_type: {bt}")
        return registry[bt]._from_package_impl(pkg)


class Tier0ReflexOrgan(OrganCapsule):
    """Backend 0: Compact 8-bit frozen sign/gain reflex organ (ZERO BP)."""

    BACKEND_TYPE = "tier0_reflex"
    TIER = 0

    def __init__(
        self,
        organ_id: str,
        signature: PortQuotientSignature,
        gauge: Optional[GaugeBinding] = None,
        r_guard: Optional[AttachedRGuard] = None,
        residual_hook: Optional[ResidualHook] = None,
    ):
        d = signature.core_dim
        da = signature.action_dim
        g = GaugeBinding.identity(signature.active_channels, da) if gauge is None else gauge
        bill = BitBill(
            bits_plastic=32,
            bits_frozen=8,
            damping_class="b_topo",
            d_out_cost=8,
            int4_packed_bits_verified=8,
        )
        rg = AttachedRGuard(organ_id) if r_guard is None else r_guard
        rh = ResidualHook(signature.active_channels) if residual_hook is None else residual_hook
        super().__init__(organ_id, signature, g, bill, rg, rh, frozen=False)
        self._sign_mat = np.zeros((d, da), dtype=np.int8)
        self._gain_idx = 0
        self._gain = 0.0

    def fit_plastic(self, core_obs: np.ndarray, core_act: np.ndarray, core_delta: np.ndarray):
        self._assert_plastic("fit_plastic")
        A = np.asarray(core_act, dtype=np.float64)
        Y = np.asarray(core_delta, dtype=np.float64)
        # Closed-form sign correlation reflex (0 BP)
        corr = (Y.T @ A) / max(1, A.shape[0])
        thr = 0.25 * float(np.max(np.abs(corr))) if corr.size else 0.0
        self._sign_mat = np.where(np.abs(corr) >= thr, np.sign(corr), 0.0).astype(np.int8)
        raw_pred = A @ self._sign_mat.T
        denom = float(np.sum(raw_pred * raw_pred))
        g_est = float(np.sum(raw_pred * Y) / denom) if denom > 1e-12 else 0.0
        # 4-bit quantized positive gain index (0..15) -> 8-bit compact frozen reflex
        self._gain_idx = int(np.clip(round(max(0.0, g_est) * 10.0), 0, 15))
        self._gain = self._gain_idx / 10.0

    def update(self, core_obs: np.ndarray, core_act: np.ndarray, core_delta: np.ndarray):
        self._assert_plastic("update")
        self.fit_plastic(core_obs[None, :], core_act[None, :], core_delta[None, :])

    def freeze(self):
        if self._frozen:
            return
        self._sign_mat = np.array(self._sign_mat, dtype=np.int8, copy=True)
        self._sign_mat.flags.writeable = False
        self.bit_bill.bits_frozen = 8
        self.bit_bill.int4_packed_bits_verified = 8
        self._frozen = True

    def _predict_core(self, core_obs: np.ndarray, core_act: np.ndarray) -> np.ndarray:
        a = np.asarray(core_act, dtype=np.float64)
        if a.ndim == 1:
            return self._gain * (self._sign_mat.astype(np.float64) @ a)
        return self._gain * (a @ self._sign_mat.astype(np.float64).T)

    def frozen_weight_arrays(self) -> list:
        return [self._sign_mat.copy(), np.array([self._gain], dtype=np.float64)]

    def _core_to_dict(self) -> dict:
        return {
            "sign_mat": self._sign_mat.tolist(),
            "gain_idx": int(self._gain_idx),
        }

    @classmethod
    def _from_package_impl(cls, pkg: dict) -> "Tier0ReflexOrgan":
        sig = PortQuotientSignature.from_dict(pkg["signature"])
        inst = cls(
            organ_id=pkg["organ_id"],
            signature=sig,
            gauge=GaugeBinding.from_dict(pkg["gauge"]),
            r_guard=AttachedRGuard.from_dict(pkg["r_guard"]),
            residual_hook=ResidualHook.from_dict(pkg["residual_hook"]),
        )
        inst.bit_bill = BitBill.from_dict(pkg["bit_bill"])
        inst.reuse_count = float(pkg["reuse_count"])
        cp = pkg["core_payload"]
        inst._sign_mat = np.asarray(cp["sign_mat"], dtype=np.int8)
        inst._gain_idx = int(cp["gain_idx"])
        inst._gain = inst._gain_idx / 10.0
        if pkg["frozen"]:
            inst._sign_mat.flags.writeable = False
            inst._frozen = True
        return inst


class Tier1AnalyticalRLSOrgan(OrganCapsule):
    """Backend 1: Closed-form Ridge-RLS predictor -> signed int4 frozen matrix (ZERO BP)."""

    BACKEND_TYPE = "tier1_rls"
    TIER = 1

    def __init__(
        self,
        organ_id: str,
        signature: PortQuotientSignature,
        gauge: Optional[GaugeBinding] = None,
        r_guard: Optional[AttachedRGuard] = None,
        residual_hook: Optional[ResidualHook] = None,
        ridge: float = 1e-2,
    ):
        d = signature.core_dim
        da = signature.action_dim
        d_in = d + da
        g = GaugeBinding.identity(signature.active_channels, da) if gauge is None else gauge
        est_frozen = int4_packed_bits(
            n_weights=d * d_in + d, n_scales=d + 1, scale_bits=8, header_bits=8 + 4 * d_in
        )
        # Plastic RLS holds float32 W, b and (d_in+1)^2 covariance matrix P
        bits_plastic = max(est_frozen + 64, 32 * (d * (d_in + 1) + (d_in + 1) ** 2))
        bill = BitBill(
            bits_plastic=bits_plastic,
            bits_frozen=est_frozen,
            damping_class="b_act",
            d_out_cost=est_frozen,
            int4_packed_bits_verified=est_frozen,
        )
        rg = AttachedRGuard(organ_id) if r_guard is None else r_guard
        rh = ResidualHook(signature.active_channels) if residual_hook is None else residual_hook
        super().__init__(organ_id, signature, g, bill, rg, rh, frozen=False)
        self.ridge = float(ridge)
        self._d_core = d
        self._d_act = da
        self._W_float = np.zeros((d, d_in), dtype=np.float64)
        self._b_float = np.zeros(d, dtype=np.float64)
        self._col_scales = np.ones(d_in, dtype=np.float64)
        self._P = np.eye(d_in + 1, dtype=np.float64) / max(1e-6, self.ridge)
        self._qmat: Optional[Int4QuantizedMatrix] = None

    def fit_plastic(self, core_obs: np.ndarray, core_act: np.ndarray, core_delta: np.ndarray):
        self._assert_plastic("fit_plastic")
        Z = np.asarray(core_obs, dtype=np.float64)
        A = np.asarray(core_act, dtype=np.float64)
        Y = np.asarray(core_delta, dtype=np.float64)
        X = np.hstack([Z, A])
        cstd = np.maximum(np.std(X, axis=0), 1e-2)
        Xn = X / cstd[None, :]
        ones = np.ones((Xn.shape[0], 1), dtype=np.float64)
        Xa = np.hstack([Xn, ones])
        reg = (self.ridge * max(1.0, float(Xn.shape[0]))) * np.eye(Xa.shape[1], dtype=np.float64)
        reg[-1, -1] = 1e-6
        G = Xa.T @ Xa + reg
        W_full = np.linalg.solve(G, Xa.T @ Y).T
        self._W_float = W_full[:, :-1] / cstd[None, :]
        self._b_float = W_full[:, -1]
        self._col_scales = cstd
        self._P = np.linalg.inv(G)

    def update(self, core_obs: np.ndarray, core_act: np.ndarray, core_delta: np.ndarray):
        """Online Sherman-Morrison RLS step strictly while plastic."""
        self._assert_plastic("update")
        x_raw = np.concatenate([np.asarray(core_obs, dtype=np.float64),
                                np.asarray(core_act, dtype=np.float64)])
        x_aug = np.concatenate([x_raw / self._col_scales, [1.0]])
        y = np.asarray(core_delta, dtype=np.float64)
        Px = self._P @ x_aug
        denom = 1.0 + float(x_aug @ Px)
        k = Px / max(1e-12, denom)
        pred = self._W_float @ x_raw + self._b_float
        err = y - pred
        dW = np.outer(err, k)
        self._W_float = self._W_float + dW[:, :-1] / self._col_scales[None, :]
        self._b_float = self._b_float + dW[:, -1]
        self._P = self._P - np.outer(k, Px)

    def freeze(self):
        if self._frozen:
            return
        self._qmat = Int4QuantizedMatrix.from_float(
            self._W_float, self._b_float, col_scales=self._col_scales
        )
        # Drop plastic float buffers and RLS covariance
        self._W_float = None
        self._b_float = None
        self._P = None
        self.bit_bill.bits_frozen = int(self._qmat.packed_bits)
        self.bit_bill.d_out_cost = int(self._qmat.packed_bits)
        self.bit_bill.int4_packed_bits_verified = int(self._qmat.packed_bits)
        self._frozen = True

    def core_matrices(self):
        if self._frozen:
            W = self._qmat.W_eff
            b = self._qmat.b_eff
        else:
            W = self._W_float
            b = self._b_float
        return W[:, : self._d_core], W[:, self._d_core :], b

    def _predict_core(self, core_obs: np.ndarray, core_act: np.ndarray) -> np.ndarray:
        z = np.asarray(core_obs, dtype=np.float64)
        a = np.asarray(core_act, dtype=np.float64)
        x = np.concatenate([z, a]) if z.ndim == 1 else np.hstack([z, a])
        if self._frozen:
            return self._qmat.forward(x)
        if x.ndim == 1:
            return self._W_float @ x + self._b_float
        return x @ self._W_float.T + self._b_float[None, :]

    def frozen_weight_arrays(self) -> list:
        if self._frozen:
            arrs = [self._qmat.q_weights.copy(), self._qmat.W_eff.copy(), self._qmat.b_eff.copy()]
            if self._qmat.q_bias is not None:
                arrs.append(self._qmat.q_bias.copy())
            return arrs
        return [self._W_float.copy(), self._b_float.copy()]

    def _core_to_dict(self) -> dict:
        if self._frozen:
            return {"qmat": self._qmat.to_dict(), "ridge": self.ridge}
        return {
            "W_float": self._W_float.tolist(),
            "b_float": self._b_float.tolist(),
            "col_scales": self._col_scales.tolist(),
            "ridge": self.ridge,
        }

    @classmethod
    def _from_package_impl(cls, pkg: dict) -> "Tier1AnalyticalRLSOrgan":
        sig = PortQuotientSignature.from_dict(pkg["signature"])
        cp = pkg["core_payload"]
        inst = cls(
            organ_id=pkg["organ_id"],
            signature=sig,
            gauge=GaugeBinding.from_dict(pkg["gauge"]),
            r_guard=AttachedRGuard.from_dict(pkg["r_guard"]),
            residual_hook=ResidualHook.from_dict(pkg["residual_hook"]),
            ridge=float(cp.get("ridge", 1e-2)),
        )
        inst.bit_bill = BitBill.from_dict(pkg["bit_bill"])
        inst.reuse_count = float(pkg["reuse_count"])
        if pkg["frozen"]:
            inst._qmat = Int4QuantizedMatrix.from_dict(cp["qmat"])
            inst._W_float = None
            inst._b_float = None
            inst._P = None
            inst._frozen = True
        else:
            inst._W_float = np.asarray(cp["W_float"], dtype=np.float64)
            inst._b_float = np.asarray(cp["b_float"], dtype=np.float64)
            inst._col_scales = np.asarray(cp["col_scales"], dtype=np.float64)
        return inst


class Tier2LocalNeuralOrgan(OrganCapsule):
    """Backend 2: 2-layer local-only NumPy BP organ -> int4 freeze -> BP strictly OFF.

    Local backprop operates strictly inside plastic shadow weights (ZERO graph/gradient
    flow into Layer 1 FlatBitPool/LedgerJ or Layer 2 RIPr/R). On freeze(), both layers
    quantize to signed int4, all float weights & optimizer buffers are destroyed, and
    any subsequent backward()/update() raises RuntimeError.
    """

    BACKEND_TYPE = "tier2_local_neural"
    TIER = 2

    def __init__(
        self,
        organ_id: str,
        signature: PortQuotientSignature,
        gauge: Optional[GaugeBinding] = None,
        r_guard: Optional[AttachedRGuard] = None,
        residual_hook: Optional[ResidualHook] = None,
        hidden_dim: int = 24,
        seed: int = 0,
    ):
        d = signature.core_dim
        da = signature.action_dim
        d_in = d + da
        h = int(hidden_dim)
        g = GaugeBinding.identity(signature.active_channels, da) if gauge is None else gauge
        est_f1 = int4_packed_bits(h * d_in + h, n_scales=h + 1, scale_bits=8, header_bits=8 + 4 * d_in)
        est_f2 = int4_packed_bits(d * h + d, n_scales=d + 1, scale_bits=8, header_bits=8 + 4 * h)
        est_frozen = est_f1 + est_f2
        n_params = h * d_in + h + d * h + d
        # Plastic neural phase holds float32 params + Adam m, v + local grads (4x 32-bit)
        bits_plastic = max(est_frozen + 128, 32 * 4 * n_params)
        bill = BitBill(
            bits_plastic=bits_plastic,
            bits_frozen=est_frozen,
            damping_class="b_act",
            d_out_cost=est_frozen,
            int4_packed_bits_verified=est_frozen,
        )
        rg = AttachedRGuard(organ_id) if r_guard is None else r_guard
        rh = ResidualHook(signature.active_channels) if residual_hook is None else residual_hook
        super().__init__(organ_id, signature, g, bill, rg, rh, frozen=False)
        self.hidden_dim = h
        self._d_core = d
        self._d_act = da
        rng = np.random.default_rng(int(seed))
        self._W1 = rng.normal(0.0, math.sqrt(2.0 / max(1, d_in + h)), size=(h, d_in))
        self._b1 = np.zeros(h, dtype=np.float64)
        self._W2 = rng.normal(0.0, math.sqrt(1.0 / max(1, h + d)), size=(d, h))
        self._b2 = np.zeros(d, dtype=np.float64)
        self._in_mean = np.zeros(d_in, dtype=np.float64)
        self._in_std = np.ones(d_in, dtype=np.float64)
        self._q1: Optional[Int4QuantizedMatrix] = None
        self._q2: Optional[Int4QuantizedMatrix] = None

    def _norm_input(self, core_obs: np.ndarray, core_act: np.ndarray) -> np.ndarray:
        z = np.asarray(core_obs, dtype=np.float64)
        a = np.asarray(core_act, dtype=np.float64)
        x = np.concatenate([z, a]) if z.ndim == 1 else np.hstack([z, a])
        if x.ndim == 1:
            return (x - self._in_mean) / self._in_std
        return (x - self._in_mean[None, :]) / self._in_std[None, :]

    def backward(self, X_norm: np.ndarray, Y_target: np.ndarray, l2: float = 1e-4, qat: bool = False):
        """Explicit pure-NumPy local-only backward pass (strictly plastic phase only)."""
        self._assert_plastic("backward")
        N = max(1, X_norm.shape[0])
        if qat:
            q1 = Int4QuantizedMatrix.from_float(self._W1, self._b1)
            q2 = Int4QuantizedMatrix.from_float(self._W2, self._b2)
            W1_use, b1_use = q1.W_eff, q1.b_eff
            W2_use, b2_use = q2.W_eff, q2.b_eff
        else:
            W1_use, b1_use = self._W1, self._b1
            W2_use, b2_use = self._W2, self._b2
        z1 = X_norm @ W1_use.T + b1_use[None, :]
        h = np.tanh(z1)
        y_hat = h @ W2_use.T + b2_use[None, :]
        diff = y_hat - Y_target
        loss = float(np.mean(diff * diff))
        dy = (2.0 / float(N * self._d_core)) * diff
        dW2 = dy.T @ h + 2.0 * l2 * self._W2
        db2 = np.sum(dy, axis=0)
        dh = dy @ W2_use
        dz1 = dh * (1.0 - h * h)
        dW1 = dz1.T @ X_norm + 2.0 * l2 * self._W1
        db1 = np.sum(dz1, axis=0)
        self.bp_steps_used += 1
        return loss, (dW1, db1, dW2, db2)

    def fit_plastic(
        self,
        core_obs: np.ndarray,
        core_act: np.ndarray,
        core_delta: np.ndarray,
        epochs: int = 240,
        lr: float = 0.018,
        l2: float = 1.5e-4,
    ):
        self._assert_plastic("fit_plastic")
        self.r_guard.assert_redlines_intact()
        Z = np.asarray(core_obs, dtype=np.float64)
        A = np.asarray(core_act, dtype=np.float64)
        Y = np.asarray(core_delta, dtype=np.float64)
        X_raw = np.hstack([Z, A])
        self._in_mean = np.mean(X_raw, axis=0)
        self._in_std = np.maximum(np.std(X_raw, axis=0), 0.1)
        Xn = (X_raw - self._in_mean[None, :]) / self._in_std[None, :]
        params = [self._W1, self._b1, self._W2, self._b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        qat_start = max(1, int(epochs) - 35)
        for ep in range(1, int(epochs) + 1):
            use_qat = ep >= qat_start
            cur_lr = lr * (0.35 if use_qat else (0.5 ** (ep / 160.0)))
            _, grads = self.backward(Xn, Y, l2=l2, qat=use_qat)
            for idx, g in enumerate(grads):
                m[idx] = b1_a * m[idx] + (1.0 - b1_a) * g
                v[idx] = b2_a * v[idx] + (1.0 - b2_a) * (g * g)
                mh = m[idx] / (1.0 - b1_a ** ep)
                vh = v[idx] / (1.0 - b2_a ** ep)
                params[idx] -= cur_lr * mh / (np.sqrt(vh) + eps)
        self._W1, self._b1, self._W2, self._b2 = params
        self.r_guard.assert_redlines_intact()

    def update(self, core_obs: np.ndarray, core_act: np.ndarray, core_delta: np.ndarray, lr: float = 0.01):
        self._assert_plastic("update")
        Xn = self._norm_input(core_obs[None, :], core_act[None, :])
        _, (dW1, db1, dW2, db2) = self.backward(Xn, core_delta[None, :])
        self._W1 -= lr * dW1
        self._b1 -= lr * db1
        self._W2 -= lr * dW2
        self._b2 -= lr * db2

    def freeze(self):
        if self._frozen:
            return
        self._q1 = Int4QuantizedMatrix.from_float(self._W1, self._b1)
        self._q2 = Int4QuantizedMatrix.from_float(self._W2, self._b2)
        # Permanently destroy float plastic weights (local BP strictly OFF)
        self._W1 = None
        self._b1 = None
        self._W2 = None
        self._b2 = None
        self._in_mean = np.array(self._in_mean, dtype=np.float64, copy=True)
        self._in_std = np.array(self._in_std, dtype=np.float64, copy=True)
        self._in_mean.flags.writeable = False
        self._in_std.flags.writeable = False
        tot_bits = int(self._q1.packed_bits + self._q2.packed_bits)
        self.bit_bill.bits_frozen = tot_bits
        self.bit_bill.d_out_cost = tot_bits
        self.bit_bill.int4_packed_bits_verified = tot_bits
        self._frozen = True

    def _predict_core(self, core_obs: np.ndarray, core_act: np.ndarray) -> np.ndarray:
        xn = self._norm_input(core_obs, core_act)
        if self._frozen:
            h = np.tanh(self._q1.forward(xn))
            return self._q2.forward(h)
        if xn.ndim == 1:
            h = np.tanh(self._W1 @ xn + self._b1)
            return self._W2 @ h + self._b2
        h = np.tanh(xn @ self._W1.T + self._b1[None, :])
        return h @ self._W2.T + self._b2[None, :]

    def frozen_weight_arrays(self) -> list:
        if self._frozen:
            return [
                self._q1.q_weights.copy(),
                self._q1.W_eff.copy(),
                self._q1.b_eff.copy(),
                self._q2.q_weights.copy(),
                self._q2.W_eff.copy(),
                self._q2.b_eff.copy(),
                self._in_mean.copy(),
                self._in_std.copy(),
            ]
        return [self._W1.copy(), self._b1.copy(), self._W2.copy(), self._b2.copy()]

    def _core_to_dict(self) -> dict:
        base = {
            "hidden_dim": int(self.hidden_dim),
            "in_mean": self._in_mean.tolist(),
            "in_std": self._in_std.tolist(),
        }
        if self._frozen:
            base["q1"] = self._q1.to_dict()
            base["q2"] = self._q2.to_dict()
        else:
            base["W1"] = self._W1.tolist()
            base["b1"] = self._b1.tolist()
            base["W2"] = self._W2.tolist()
            base["b2"] = self._b2.tolist()
        return base

    @classmethod
    def _from_package_impl(cls, pkg: dict) -> "Tier2LocalNeuralOrgan":
        sig = PortQuotientSignature.from_dict(pkg["signature"])
        cp = pkg["core_payload"]
        inst = cls(
            organ_id=pkg["organ_id"],
            signature=sig,
            gauge=GaugeBinding.from_dict(pkg["gauge"]),
            r_guard=AttachedRGuard.from_dict(pkg["r_guard"]),
            residual_hook=ResidualHook.from_dict(pkg["residual_hook"]),
            hidden_dim=int(cp["hidden_dim"]),
        )
        inst.bit_bill = BitBill.from_dict(pkg["bit_bill"])
        inst.reuse_count = float(pkg["reuse_count"])
        inst._in_mean = np.asarray(cp["in_mean"], dtype=np.float64)
        inst._in_std = np.asarray(cp["in_std"], dtype=np.float64)
        if pkg["frozen"]:
            inst._q1 = Int4QuantizedMatrix.from_dict(cp["q1"])
            inst._q2 = Int4QuantizedMatrix.from_dict(cp["q2"])
            inst._W1 = inst._b1 = inst._W2 = inst._b2 = None
            inst._in_mean.flags.writeable = False
            inst._in_std.flags.writeable = False
            inst._frozen = True
        else:
            inst._W1 = np.asarray(cp["W1"], dtype=np.float64)
            inst._b1 = np.asarray(cp["b1"], dtype=np.float64)
            inst._W2 = np.asarray(cp["W2"], dtype=np.float64)
            inst._b2 = np.asarray(cp["b2"], dtype=np.float64)
        return inst
