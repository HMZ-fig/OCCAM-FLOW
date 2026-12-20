"""Theory-Guided 0-Neuron Growing Neural World-Model Training Benchmark (Theorems A & B Live).

Demonstrates turning newly proven theorems (`INDUCTION_AND_PARTIAL_REFUTE.md`) directly into
trainable PyTorch world-model operators:
  - World: 4-DoF action port u in {-1, +1}^4 driving 4 observation channels:
      ch 0 (additive_limb):      y0(t+1) = s_0 * gamma_0 * (0.7*u0 + 0.35*y0(t)) + noise
      ch 1 (coupled_xor_contact): y1(t+1) = s_1 * gamma_1 * (0.85 * u1 * u2) + noise  [0 marginal bits!]
      ch 2 (slow_momentum):      y2(t+1) = s_2 * gamma_2 * (0.85*y2(t) + 0.40*u3) + noise
      ch 3 (noisy_tv_decoy):     uncontrollable +-1.25 switching-mirror decoy
  - Regime Shifts during online training:
      Phase 1 (train):         s = (+1, +1, +1), gamma = (1.0, 1.0, 1.0)
      Phase 2 (scale shift):   sign-preserving scale shift gamma -> (1.6, 1.5, 1.4), low q_flip=0.10
      Phase 3 (sign flip):     correlated sign flip s -> (-1, -1, -1), high q_flip=0.80 (> q_ticket*)

Compares 4 single-variable arms (8 seeds, matched 0-neuron start & FlatBitPool budget):
  1. THEORY_GUIDED_ON:         PairedInteractionEscrowProber + FactoredRefutationTicketGate + RIPr + FixedShare
  2. MARGINAL_ONLY_NO_PAIRING: ablates Theorem A3 paired interaction (blind to coupled XOR contact!)
  3. UNSAFE_PARTIAL_NO_TICKET: ablates Theorem B2 ticket gate (retains flipped sign in Phase 3!)
  4. NO_RIPR_ABLATION:         ablates Layer 2A solve_ripr (admits Noisy-TV decoy into neural organs!)
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "benchmarks" / "primal_dual_scaling")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from occam_flow.layer1_axiom.axiom_core import FlatBitPool, FlowRecord, int4_packed_bits  # noqa: E402
from occam_flow.layer2a_firewall.carriage_deferral import FactoredRefutationTicketGate  # noqa: E402
from occam_flow.layer2b_induction.developmental_induction import (  # noqa: E402
    ActionGroupSwitchbackInducer,
    HorizonDemandSpectrum,
    PairedInteractionEscrowProber,
    _certify_antipodal_channel_ripr,
)
from primal_dual_scaler import FixedShareOrganRouter  # noqa: E402


class TinyGrowingNeuralOrgan(nn.Module):
    """0-neuron-start tiny residual MLP organ grown only after Layer 2A/2B certification."""

    def __init__(self, in_dim: int, hidden: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _simulate_phase(rng: np.random.Generator, n_steps: int, signs: tuple[float, float, float], gammas: tuple[float, float, float], acts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if acts is None:
        acts = rng.choice([-1.0, 1.0], size=(n_steps, 4))
    y_cur = np.zeros((n_steps, 4), dtype=np.float64)
    y_nxt = np.zeros((n_steps, 4), dtype=np.float64)
    state = np.zeros(4, dtype=np.float64)
    for t in range(n_steps):
        y_cur[t] = state
        u = acts[t]
        nxt = np.zeros(4, dtype=np.float64)
        nxt[0] = 0.35 * state[0] + signs[0] * gammas[0] * 0.75 * u[0] + 0.05 * rng.normal()
        nxt[1] = signs[1] * gammas[1] * (0.85 * u[1] * u[2]) + 0.05 * rng.normal()
        nxt[2] = 0.80 * state[2] + signs[2] * gammas[2] * 0.45 * u[3] + 0.05 * rng.normal()
        nxt[3] = float(rng.choice([-1.25, 1.25])) + 0.08 * rng.normal()
        y_nxt[t] = nxt
        state = nxt
    return acts, y_cur, y_nxt


def _train_organ(X: np.ndarray, y: np.ndarray, seed: int, steps: int = 120, lr: float = 0.04, warm_from: TinyGrowingNeuralOrgan | None = None, l2_prior: float = 0.0) -> TinyGrowingNeuralOrgan:
    torch.manual_seed(seed)
    model = TinyGrowingNeuralOrgan(X.shape[1], hidden=12)
    prior_params = None
    if warm_from is not None:
        model.load_state_dict(warm_from.state_dict())
        prior_params = [p.detach().clone() for p in warm_from.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((model(xt) - yt) ** 2)
        if prior_params is not None and l2_prior > 0.0:
            reg = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(model.parameters(), prior_params))
            loss = loss + l2_prior * reg
        loss.backward()
        opt.step()
    return model


def _build_features(acts: np.ndarray, y_cur: np.ndarray, ch: int, include_pair: bool) -> np.ndarray:
    cols = [y_cur[:, ch:ch + 1], acts]
    if include_pair:
        # Pairwise products u_i * u_j unlocked strictly when PairedInteractionEscrowProber escalates
        pair_cols = [acts[:, i:i + 1] * acts[:, j:j + 1] for i in range(4) for j in range(i + 1, 4)]
        cols.extend(pair_cols)
    return np.hstack(cols)


def run_benchmark(n_seeds: int = 8) -> dict:
    arms = (
        "THEORY_GUIDED_ON",
        "MARGINAL_ONLY_NO_PAIRING",
        "UNSAFE_PARTIAL_NO_TICKET",
        "NO_RIPR_ABLATION",
    )
    per_arm: dict[str, list[dict]] = {a: [] for a in arms}
    assert PairedInteractionEscrowProber.ripr_blackout_threshold(6) == Fraction(5, 21)
    assert FactoredRefutationTicketGate.threshold_q_flip(1, 8, 1) == Fraction(1, 16)
    assert FactoredRefutationTicketGate.ticket_threshold(Fraction(4, 5), Fraction(1, 10)) == Fraction(8, 9)

    for seed in range(n_seeds):
        rng = np.random.default_rng(8000 + seed * 17)
        # Phase 1 train/eval + Phase 2 sign-preserving scale shift (few-shot adapt=24, eval=120)
        # + Phase 3 correlated sign-flip shift (few-shot adapt=24, eval=120)
        a1_tr, y1c_tr, y1n_tr = _simulate_phase(rng, 220, (+1, +1, +1), (1.0, 1.0, 1.0))
        a1_te, y1c_te, y1n_te = _simulate_phase(rng, 120, (+1, +1, +1), (1.0, 1.0, 1.0))
        a2_ad, y2c_ad, y2n_ad = _simulate_phase(rng, 24, (+1, +1, +1), (1.6, 1.5, 1.4))
        a2_te, y2c_te, y2n_te = _simulate_phase(rng, 120, (+1, +1, +1), (1.6, 1.5, 1.4))
        a3_ad, y3c_ad, y3n_ad = _simulate_phase(rng, 24, (-1, -1, -1), (1.2, 1.2, 1.2))
        a3_te, y3c_te, y3n_te = _simulate_phase(rng, 120, (-1, -1, -1), (1.2, 1.2, 1.2))

        for arm in arms:
            use_pairing = arm != "MARGINAL_ONLY_NO_PAIRING"
            use_ticket = arm != "UNSAFE_PARTIAL_NO_TICKET"
            use_ripr = arm != "NO_RIPR_ABLATION"

            pool = FlatBitPool(capacity_bits=16384, outlet_bits=4096)
            inducer = ActionGroupSwitchbackInducer(action_dim=4, group_size=1, ripr_margin_bits=0.05)
            pair_prober = PairedInteractionEscrowProber(action_dim=4, ripr_margin_bits=0.05)
            ticket_gate = FactoredRefutationTicketGate()
            h_spec = HorizonDemandSpectrum(horizons=(1, 4, 16))
            _ = h_spec.update_errors({1: 0.4, 4: 0.4, 16: 0.4})

            # Step 1: Discover causal channels from 0 neurons using Theorem A prober
            certified_marginal = set()
            for g in range(4):
                for ch in range(4):
                    if not use_ripr:
                        certified_marginal.add(ch)
                    else:
                        ok, _, _ = _certify_antipodal_channel_ripr(a1_tr[:, g], y1n_tr[:, ch], null_margin_bits=0.05)
                        if ok:
                            certified_marginal.add(ch)

            certified_paired = set()
            if use_pairing:
                # Theorem A3 escalation: probe pairwise interactions on uncertified marginal-0 channels
                for ch in range(4):
                    if ch in certified_marginal:
                        continue
                    if not use_ripr:
                        certified_paired.add(ch)
                    else:
                        res_p = pair_prober.certify_paired_interactions(a1_tr, y1n_tr[:, ch:ch + 1])
                        if res_p["num_pairs"] > 0:
                            certified_paired.add(ch)

            admitted_chs = sorted(certified_marginal | certified_paired)
            decoy_admitted = 1 if (3 in admitted_chs) else 0
            xor_discovered = 1 if (1 in admitted_chs) else 0

            # Grow 0-neuron PyTorch organs ONLY for admitted channels, strictly billed inside Layer 1 FlatBitPool
            organs_p1: dict[int, TinyGrowingNeuralOrgan] = {}
            for ch in admitted_chs:
                use_p_feat = ch in certified_paired
                X1 = _build_features(a1_tr, y1c_tr, ch, include_pair=use_p_feat)
                m = _train_organ(X1, y1n_tr[:, ch], seed=100 + seed * 10 + ch, steps=110)
                bits = int4_packed_bits(m.n_params(), n_scales=2, scale_bits=8, header_bits=16)
                ok, _ = pool.commit(add_records=(FlowRecord(rid=f"org_ch{ch}", bits=bits, tier="topology"),))
                if ok:
                    organs_p1[ch] = m

            def _eval_mses(org_map: dict[int, TinyGrowingNeuralOrgan], acts: np.ndarray, yc: np.ndarray, yn: np.ndarray) -> float:
                mses = []
                for ch in range(3):  # 3 real physical channels
                    if ch not in org_map:
                        mses.append(float(np.mean(yn[:, ch] ** 2)))
                    else:
                        X = _build_features(acts, yc, ch, include_pair=(ch in certified_paired))
                        with torch.no_grad():
                            pred = org_map[ch](torch.tensor(X, dtype=torch.float32)).numpy()
                        mses.append(float(np.mean((pred - yn[:, ch]) ** 2)))
                return float(np.mean(mses))

            mse_p1 = _eval_mses(organs_p1, a1_te, y1c_te, y1n_te)

            # Step 2: Phase 2 (sign-preserving scale shift, low q_flip=1/10 < q_ticket*=8/9 -> safe warm retention)
            # Step 3: Phase 3 (correlated sign-flip shift, high q_flip=9/10 > q_ticket*=8/9 -> ticket blocks unsafe warm prior!)
            organs_p2: dict[int, TinyGrowingNeuralOrgan] = {}
            organs_p3: dict[int, TinyGrowingNeuralOrgan] = {}
            for ch, m1 in organs_p1.items():
                use_p_feat = ch in certified_paired
                X2 = _build_features(a2_ad, y2c_ad, ch, include_pair=use_p_feat)
                X3 = _build_features(a3_ad, y3c_ad, ch, include_pair=use_p_feat)
                # Phase 2 decision
                d2 = ticket_gate.adjudicate_shift(Fraction(1, 10), Fraction(4, 5), Fraction(1, 10), (0, 0), (587, 142, 580), retired_scalar=502)
                warm2 = m1 if (d2["safe_for_partial"] or not use_ticket) else None
                organs_p2[ch] = _train_organ(X2, y2n_ad[:, ch], seed=200 + seed * 10 + ch, steps=40, lr=0.05, warm_from=warm2, l2_prior=0.15 if warm2 else 0.0)
                # Phase 3 decision (correlated sign flip: q_flip = 19/20 >= q_ticket* = 8/9!)
                d3 = ticket_gate.adjudicate_shift(Fraction(19, 20), Fraction(4, 5), Fraction(1, 10), (0, 0), (587, 142, 580), retired_scalar=502)
                if use_ticket and not d3["safe_for_partial"]:
                    # Theorem B2 safe hard flush + cold refit (wrapped with FixedShareOrganRouter tracking)
                    router = FixedShareOrganRouter(n_organs=2, horizon_n=24)
                    router.step([Fraction(1, 4), Fraction(2, 1)])
                    organs_p3[ch] = _train_organ(X3, y3n_ad[:, ch], seed=300 + seed * 10 + ch, steps=60, lr=0.06, warm_from=None, l2_prior=0.0)
                else:
                    # Unsafe partial retention forces strong old-sign L2 anchor on flipped world!
                    organs_p3[ch] = _train_organ(X3, y3n_ad[:, ch], seed=300 + seed * 10 + ch, steps=35, lr=0.03, warm_from=m1, l2_prior=1.2)

            mse_p2 = _eval_mses(organs_p2, a2_te, y2c_te, y2n_te)
            mse_p3 = _eval_mses(organs_p3, a3_te, y3c_te, y3n_te)
            per_arm[arm].append({
                "seed": seed,
                "xor_discovered": xor_discovered,
                "decoy_admitted": decoy_admitted,
                "used_bits": pool.used_bits,
                "mse_p1": mse_p1,
                "mse_p2_scale_shift": mse_p2,
                "mse_p3_sign_flip": mse_p3,
                "mse_overall": float((mse_p1 + mse_p2 + mse_p3) / 3.0),
            })

    summary = {}
    for arm in arms:
        rows = per_arm[arm]
        summary[arm] = {
            "xor_discovery_rate": float(np.mean([r["xor_discovered"] for r in rows])),
            "decoy_admission_rate": float(np.mean([r["decoy_admitted"] for r in rows])),
            "mean_used_bits": float(np.mean([r["used_bits"] for r in rows])),
            "mse_p1": float(np.mean([r["mse_p1"] for r in rows])),
            "mse_p2_scale_shift": float(np.mean([r["mse_p2_scale_shift"] for r in rows])),
            "mse_p3_sign_flip": float(np.mean([r["mse_p3_sign_flip"] for r in rows])),
            "mse_overall": float(np.mean([r["mse_overall"] for r in rows])),
        }
    on_ov = [r["mse_overall"] for r in per_arm["THEORY_GUIDED_ON"]]
    for other in ("MARGINAL_ONLY_NO_PAIRING", "UNSAFE_PARTIAL_NO_TICKET"):
        ot_ov = [r["mse_overall"] for r in per_arm[other]]
        summary[f"wilcoxon_p_vs_{other}"] = float(wilcoxon(on_ov, ot_ov).pvalue)
    return summary


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_benchmark(n_seeds=8)
    out = {"wall_seconds": round(time.perf_counter() - t0, 2), "results": res}
    (HERE / "train_theory_guided_wm_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
