"""Layer 2B Quantifiable & Learnable Differentiable Bridge (`learnable_bridge.py`).

Bridges exact finite-information theory (H, I, B_cut, lambda, damping b) to continuous
high-dimensional neural world models via explicit, learnable Layer 2B parameters — while
keeping Layer 1 FlatBitPool & Layer 2A firewalls (solve_ripr, ThreeConditionCutAuditor)
permanently write-locked and audited post-hoc:

  1. LearnableNoiseScaleGainMeter:
     Learns per-channel heteroscedastic noise log-variance log(sigma_i^2) via Gaussian NLL
     and converts continuous MSE drops into META_THEORY §1 calibrated bits:
       Delta_I_i = (e_old^2 - e_new^2) / (2 * sigma_i^2 * ln 2).
  2. SoftCutAdjacencyBridge:
     Learnable soft inter-organ coupling gate G_ij = sigmoid(theta_ij / tau) with L1 cut
     bandwidth penalty lambda * sum_{i!=j} G_ij, snapping to binary edges for post-hoc
     Layer 2A ThreeConditionCutAuditor verification.
  3. LearnableDampingPriceController:
     Online primal-dual adaptation of effective bit price lambda_t = c / w_t AND continuous
     per-organ damping b_k in [b_min, b_max] learned purely from reuse persistence (zero
     hardcoded State vs Parameter vs Organ boundaries).
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

LN2 = math.log(2.0)


class LearnableNoiseScaleGainMeter(nn.Module):
    """Learns per-channel noise variance sigma_i^2 to express continuous gains in exact bits."""

    def __init__(self, n_channels: int, min_log_var: float = -12.0, max_log_var: float = 6.0) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_var = nn.Parameter(torch.zeros(self.n_channels, dtype=torch.float32))

    def clamped_log_var(self) -> torch.Tensor:
        return torch.clamp(self.log_var, self.min_log_var, self.max_log_var)

    def sigma(self) -> torch.Tensor:
        return torch.exp(0.5 * self.clamped_log_var())

    def gaussian_nll(self, residuals: torch.Tensor) -> torch.Tensor:
        """Exact per-sample Gaussian NLL 0.5 * (log(sigma^2) + e^2 / sigma^2) up to const."""
        lv = self.clamped_log_var()
        inv_var = torch.exp(-lv)
        return 0.5 * torch.mean(lv + (residuals ** 2) * inv_var)

    @torch.no_grad()
    def bit_calibrated_gain(self, err_before: torch.Tensor, err_after: torch.Tensor) -> torch.Tensor:
        """META_THEORY §1 exact bit gain: (E[e_before^2] - E[e_after^2]) / (2 * sigma^2 * ln 2)."""
        var = torch.exp(self.clamped_log_var())
        mse_before = torch.mean(err_before ** 2, dim=0)
        mse_after = torch.mean(err_after ** 2, dim=0)
        return torch.clamp((mse_before - mse_after) / (2.0 * var * LN2), min=0.0)


class SoftCutAdjacencyBridge(nn.Module):
    """Differentiable inter-organ interface gate G_ij penalized by cut bandwidth lambda * ||G||_1."""

    def __init__(self, n_organs: int, tau: float = 0.5, init_logit: float = 0.0) -> None:
        super().__init__()
        self.n_organs = int(n_organs)
        self.tau = float(tau)
        self.logits = nn.Parameter(torch.full((self.n_organs, self.n_organs), float(init_logit)))
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(self.n_organs, dtype=torch.float32))

    def gate_matrix(self, include_self: bool = True) -> torch.Tensor:
        soft = torch.sigmoid(self.logits / self.tau) * self.off_diag_mask
        if include_self:
            return soft + (1.0 - self.off_diag_mask)
        return soft

    def apply_gated_weights(
        self, raw_weight: torch.Tensor, max_abs: float = 1.0, include_self: bool = True
    ) -> torch.Tensor:
        """Bound weight range via tanh(W/max_abs)*max_abs so scale inflation cannot cheat L1 cut penalty."""
        bounded = float(max_abs) * torch.tanh(raw_weight / float(max_abs))
        return bounded * self.gate_matrix(include_self=include_self)

    def cut_bandwidth_penalty(
        self,
        lam: float,
        raw_weight: torch.Tensor | None = None,
        weight_l2: float = 0.04,
        eps: float = 0.05,
    ) -> torch.Tensor:
        """Monotone-concave log-sum wire cost + off-diagonal L2 weight regularization.

        Log-sum penalty lam * log(1 + G / eps) / log(1 + 1 / eps) is strictly monotone
        increasing on [0, 1] (pushing false edges strictly to 0) yet concave (pushing
        active edges to G -> 1 without the G = 0.5 half-wire cheat when paired with L2).
        """
        off = self.gate_matrix(include_self=False)
        wire_cost = float(lam) * torch.sum(
            torch.log1p(off / float(eps)) / math.log1p(1.0 / float(eps))
        )
        if raw_weight is not None:
            wire_cost = wire_cost + float(weight_l2) * torch.sum(
                (raw_weight * self.off_diag_mask) ** 2
            )
        return wire_cost

    @torch.no_grad()
    def snap_discrete_graph(self, thresh: float = 0.5) -> np.ndarray:
        """Hard binary off-diagonal coupling adjacency for post-hoc Layer 2A cut audit."""
        off = self.gate_matrix(include_self=False).cpu().numpy()
        return (off >= float(thresh)).astype(np.int64)


class LearnableDampingPriceController:
    """Self-learns effective bit price lambda = c/w and per-organ continuous damping b_k online."""

    def __init__(
        self,
        residence_c: float = 1.0,
        target_err: float = 0.05,
        eta_w: float = 0.5,
        w_min: float = 0.2,
        w_max: float = 32.0,
        b_min: float = 0.05,
        b_max: float = 4.0,
        ema_alpha: float = 0.15,
    ) -> None:
        self.residence_c = float(residence_c)
        self.target_err = float(target_err)
        self.eta_w = float(eta_w)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.b_min = float(b_min)
        self.b_max = float(b_max)
        self.ema_alpha = float(ema_alpha)
        self.pressure_w: float = 1.0
        self.persistence_ema: dict[str, float] = {}
        self.damping_b: dict[str, float] = {}

    @property
    def effective_lambda(self) -> float:
        return self.residence_c / max(1e-9, self.pressure_w)

    def step_price(self, observed_err: float, deadband: float = 0.005) -> float:
        diff = float(observed_err) - self.target_err
        if abs(diff) <= deadband:
            delta = 0.0
        else:
            delta = diff - math.copysign(deadband, diff)
        self.pressure_w = float(min(self.w_max, max(self.w_min, self.pressure_w + self.eta_w * delta)))
        return self.effective_lambda

    def update_organ_damping(self, organ_id: str, prediction_stable_01: float) -> float:
        """Update learned damping b_k smoothly from online stability/reuse persistence in [0, 1]."""
        s = float(min(1.0, max(0.0, prediction_stable_01)))
        prev = self.persistence_ema.get(organ_id, 0.5)
        ema = (1.0 - self.ema_alpha) * prev + self.ema_alpha * s
        self.persistence_ema[organ_id] = ema
        # Geometric interpolation b_min * (b_max / b_min)^ema (exact continuous damping spectrum!)
        b_val = self.b_min * ((self.b_max / self.b_min) ** ema)
        self.damping_b[organ_id] = float(b_val)
        return float(b_val)

    def snapshot(self) -> dict:
        return {
            "pressure_w": self.pressure_w,
            "effective_lambda": self.effective_lambda,
            "damping_b": dict(self.damping_b),
            "persistence_ema": dict(self.persistence_ema),
        }
