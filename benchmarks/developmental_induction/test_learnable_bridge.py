"""Cold-Verification Benchmark for Layer 2B Quantifiable & Learnable Bridge (`learnable_bridge.py`).

Tests 3 quantifiable/learnable capabilities across 8 seeds (< 15s):
  1. 100x Scale-Heterogeneity Sensor Calibration (LearnableNoiseScaleGainMeter):
     Channels with true noise sigma = (0.05, 5.0) — raw MSE suppresses ch0 by ~10,000x,
     whereas learned Gaussian NLL calibrates both scales & balances bit-gains within 2x.
  2. Differentiable World Decomposition Recovery (SoftCutAdjacencyBridge):
     4-node coupled dynamical world (pairs {0,1} and {2,3} coupled; 0 cross-pair edges) —
     joint gradient descent + lambda*||G||_1 recovers >= 95% exact binary adjacency.
  3. Self-Learned Damping Separation (LearnableDampingPriceController):
     Volatile fast signal vs persistent stationary signal -> learned b_persistent > 3x b_volatile
     purely from online reuse statistics (zero manual tier labels!).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2b_induction.learnable_bridge import (  # noqa: E402
    LearnableDampingPriceController,
    LearnableNoiseScaleGainMeter,
    SoftCutAdjacencyBridge,
)


def run_bridge_suite(n_seeds: int = 8) -> dict:
    scale_errs, bit_gain_ratios, raw_mse_ratios = [], [], []
    edge_accs, true_edge_means, false_edge_means = [], [], []
    damping_ratios = []

    true_adj = np.array([
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=np.int64)
    off_mask = (1 - np.eye(4, dtype=np.int64)).astype(bool)

    for seed in range(n_seeds):
        rng = np.random.default_rng(6000 + seed * 19)
        torch.manual_seed(6000 + seed * 19)

        # --- Test 1: 100x scale-heterogeneity noise calibration ---
        sig_true = np.array([0.05, 5.0], dtype=np.float32)
        n_pts = 400
        # Signal SNR=2.0 on BOTH channels (identical information, 100x different raw amplitude!)
        u = rng.choice([-1.0, 1.0], size=(n_pts, 2)).astype(np.float32)
        noise = rng.normal(size=(n_pts, 2)).astype(np.float32) * sig_true
        y_sig = 2.0 * sig_true * u + noise
        e_before = torch.tensor(y_sig)
        e_after = torch.tensor(noise)

        meter = LearnableNoiseScaleGainMeter(n_channels=2)
        opt_m = torch.optim.Adam(meter.parameters(), lr=0.08)
        for _ in range(250):
            opt_m.zero_grad()
            loss = meter.gaussian_nll(e_after)
            loss.backward()
            opt_m.step()

        sig_hat = meter.sigma().detach().numpy()
        rel_err = float(np.max(np.abs(sig_hat - sig_true) / sig_true))
        gains_bits = meter.bit_calibrated_gain(e_before, e_after).numpy()
        raw_drops = np.mean(y_sig ** 2, axis=0) - np.mean(noise ** 2, axis=0)
        scale_errs.append(rel_err)
        bit_gain_ratios.append(float(max(gains_bits) / max(1e-9, min(gains_bits))))
        raw_mse_ratios.append(float(max(raw_drops) / max(1e-9, min(raw_drops))))

        # --- Test 2: Differentiable World Decomposition Recovery (SoftCutAdjacencyBridge) ---
        W_true = np.array([
            [0.65, 0.55, 0.0, 0.0],
            [-0.50, 0.65, 0.0, 0.0],
            [0.0, 0.0, 0.65, 0.55],
            [0.0, 0.0, -0.50, 0.65],
        ], dtype=np.float32)
        X = rng.normal(size=(500, 4)).astype(np.float32)
        Y = X @ W_true.T + 0.08 * rng.normal(size=(500, 4)).astype(np.float32)
        xt, yt = torch.tensor(X), torch.tensor(Y)

        bridge = SoftCutAdjacencyBridge(n_organs=4, tau=0.35, init_logit=0.2)
        W_param = nn.Parameter(0.1 * torch.randn(4, 4))
        opt_b = torch.optim.Adam([W_param, bridge.logits], lr=0.05)
        for _ in range(350):
            opt_b.zero_grad()
            pred = xt @ (W_param * bridge.gate_matrix(include_self=True)).T
            loss = torch.mean((pred - yt) ** 2) + bridge.cut_bandwidth_penalty(
                lam=0.015, raw_weight=W_param, weight_l2=0.04
            )
            loss.backward()
            opt_b.step()

        G_soft = bridge.gate_matrix(include_self=False).detach().numpy()
        G_bin = bridge.snap_discrete_graph(thresh=0.5)
        acc = float(np.mean(G_bin[off_mask] == true_adj[off_mask]))
        edge_accs.append(acc)
        true_edge_means.append(float(np.mean(G_soft[true_adj == 1])))
        false_edge_means.append(float(np.mean(G_soft[(true_adj == 0) & off_mask])))

        # --- Test 3: Self-Learned Damping Separation ---
        ctrl = LearnableDampingPriceController(b_min=0.05, b_max=4.0, ema_alpha=0.20)
        for t in range(40):
            ctrl.step_price(observed_err=0.25 if t < 20 else 0.02)
            # Volatile channel flips frequently (low stability); persistent channel stays stable
            ctrl.update_organ_damping("volatile_stream", 0.10 + 0.05 * (t % 2))
            ctrl.update_organ_damping("persistent_law", 0.95)
        snap = ctrl.snapshot()
        damping_ratios.append(snap["damping_b"]["persistent_law"] / snap["damping_b"]["volatile_stream"])

    res = {
        "test1_scale_heterogeneity": {
            "mean_max_rel_sigma_err": float(np.mean(scale_errs)),
            "mean_calibrated_bit_gain_ratio": float(np.mean(bit_gain_ratios)),
            "mean_raw_mse_imbalance_ratio": float(np.mean(raw_mse_ratios)),
        },
        "test2_soft_cut_decomposition": {
            "mean_exact_edge_accuracy": float(np.mean(edge_accs)),
            "mean_true_edge_gate": float(np.mean(true_edge_means)),
            "mean_false_edge_gate": float(np.mean(false_edge_means)),
        },
        "test3_learned_damping_separation": {
            "mean_b_persistent_over_b_volatile": float(np.mean(damping_ratios)),
            "min_ratio": float(np.min(damping_ratios)),
        },
    }
    assert res["test1_scale_heterogeneity"]["mean_max_rel_sigma_err"] < 0.25, res
    assert res["test1_scale_heterogeneity"]["mean_calibrated_bit_gain_ratio"] < 2.0, res
    assert res["test2_soft_cut_decomposition"]["mean_exact_edge_accuracy"] >= 0.95, res
    assert res["test3_learned_damping_separation"]["min_ratio"] > 3.0, res
    return res


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_bridge_suite(n_seeds=8)
    out = {"wall_seconds": round(time.perf_counter() - t0, 2), "results": res}
    (HERE / "learnable_bridge_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("LEARNABLE_BRIDGE_SUITE=PASS")
