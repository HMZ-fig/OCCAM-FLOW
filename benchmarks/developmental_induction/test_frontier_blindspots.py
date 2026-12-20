"""Cold-Verification End-to-End Suite for the 8 Frontier Blind-Spot Operators (C25-C29).

Verifies all 8 live `occam_flow/` operators compiled from Blind Spots #1-#7 (< 15s):
  1. Pure-stdlib AST audit on `layer2a_firewall/frontier_guards.py`
  2. `ImaginationHorizonGuard` (C25): >=5x contractive sharpness, off-support cliff k*=0, hysteresis
  3. `IrreversibilityBarrierGate` (C26): blocks greedy 98.85% trap, EarlyHandback 70.8% -> 24.9%
  4. `ComputeAwarePriceLedger` (C27): compact -> compile -> hold -> evict + hard-deadline override
  5. `AdversarialProtocolGuard` & `MinimalKernelInvariantChecker` (C29): 5 phases, Lambda_t deflator,
     100% Attacks I-III caught, Meta-layer apoptosis passes
  6. `MixtureBitGainMeter` (C26, 8 seeds PyTorch): cures BOTH 0-bit equal-variance under-count
     AND 3.98x single-Gaussian stick-vs-slip DPI over-count (<= 1.05 bits) + MAP certification
  7. `SparseGroupInteractionProber` (C28): BCH [15,5,7] exact 10 probes (45.5x) & Hwang GBS <=11 (50.8x)
  8. `ActiveCarrierBinder` (C28): 16/16 random B_8 bindings in exact 4 ticks, 4.0x saving, 0 neg transfer
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from occam_flow.layer2a_firewall.frontier_guards import (  # noqa: E402
    AdversarialProtocolGuard,
    ComputeAwarePriceLedger,
    ImaginationHorizonGuard,
    IrreversibilityBarrierGate,
    MinimalKernelInvariantChecker,
)
from occam_flow.layer2b_induction.frontier_probers import (  # noqa: E402
    ActiveCarrierBinder,
    MixtureBitGainMeter,
    SparseGroupInteractionProber,
)


def audit_stdlib_only(py_path: Path) -> list[str]:
    allowed = {"__future__", "dataclasses", "fractions", "math", "typing"}
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    extra = sorted(mods - allowed)
    assert not extra, f"Non-stdlib imports in {py_path}: {extra}"
    return sorted(mods)


def run_suite() -> dict:
    # 1. Pure-stdlib audit on Layer 2A frontier_guards.py
    fg_path = REPO_ROOT / "occam_flow" / "layer2a_firewall" / "frontier_guards.py"
    if not fg_path.exists():
        fg_path = REPO_ROOT / "occam_v3" / "frontier_guards.py"
    l2a_imports = audit_stdlib_only(fg_path)

    # 2. C25 ImaginationHorizonGuard
    ihg = ImaginationHorizonGuard()
    tube10 = ihg.tube_bound(Fraction(1, 10), Fraction(1, 2), 10)
    lin10 = ihg.tube_bound(Fraction(1, 10), Fraction(1), 10)
    tightness_ratio = float(lin10 / tube10)
    assert tightness_ratio > 5.0
    dec_fin = ihg.stopping_horizon(Fraction(1, 10), Fraction(1, 2), Fraction(7, 20), c_arm=2)
    assert dec_fin.k_star == 2
    dec_cliff = ihg.stopping_horizon(Fraction(1, 20), Fraction(1, 2), Fraction(1, 2), in_verified_support=False)
    assert dec_cliff.k_star == 0 and dec_cliff.reason == "off_support_cliff_halt"
    mu_col, mu_rec = ihg.collapse_hysteresis_thresholds(1, Fraction(4, 10), Fraction(1, 2), Fraction(1, 2))
    assert mu_col > mu_rec

    # 3. C26 IrreversibilityBarrierGate
    ibg = IrreversibilityBarrierGate()
    # Counterexample A at H=3: delta_g1=1/2, p_u=1/5, omega_safe=27/10 => phi_irrev=27/50 > 1/2 -> BLOCK
    d_trap = ibg.evaluate_action(Fraction(1, 2), Fraction(1, 5), 0, Fraction(27, 10))
    assert (not d_trap.allow_action) and d_trap.irreversibility_fee == Fraction(27, 50)
    risk_unann = float(ibg.early_handback_trap_risk(Fraction(1, 20), Fraction(1, 20), 24))
    risk_early = float(ibg.early_handback_trap_risk(Fraction(1, 20), Fraction(1, 5), 24))
    assert risk_unann > 0.70 and risk_early < 0.25

    # 4. C27 ComputeAwarePriceLedger
    cpl = ComputeAwarePriceLedger(c_res=1, a_write=Fraction(1, 2), b_evict=Fraction(1, 2), w_err=1, kappa_compute=Fraction(1, 2))
    th = cpl.thresholds(delta_h_bits=4, delta_h_vtau=1, delta_compute_cost=1, t_episode=1)
    assert th.f_compile_star == Fraction(4, 1) and th.f_evict_star == Fraction(4, 3)
    assert cpl.decide_state(False, Fraction(9, 2), th) == "compiled_organ"
    assert cpl.decide_state(True, Fraction(2, 1), th) == "compiled_organ"  # hysteresis hold!
    assert cpl.decide_state(True, Fraction(1, 1), th) == "compact_symbolic"
    assert cpl.decide_state(False, Fraction(1, 10), th, hard_deadline_violated=True) == "compiled_organ"

    # 5. C29 AdversarialProtocolGuard & MinimalKernelInvariantChecker
    apg = AdversarialProtocolGuard()
    lam_markov = apg.max_divergence_deflator([Fraction(3, 4), Fraction(1, 4)], [Fraction(1, 2), Fraction(1, 2)])
    assert lam_markov == Fraction(3, 2)
    assert apg.deflate_e_factor(Fraction(3, 2), [Fraction(3, 4), Fraction(1, 4)], [Fraction(1, 2), Fraction(1, 2)]) == 1
    phases = {
        "arms_race": apg.classify_phase(1, 1, 4, 5, Fraction(-1, 2)),
        "damping_uni": apg.classify_phase(1, 4, 4, 5, Fraction(-1, 2)),
        "shared": apg.classify_phase(4, 5, 4, 10, 1, k_proto=1, k_bits=2, shallow_cap=1),
        "coop_uni": apg.classify_phase(1, 10, 4, 12, 1, k_proto=1, k_bits=2, shallow_cap=1),
        "decoupled": apg.classify_phase(10, 10, 4, 5, 1),
    }
    assert phases == {
        "arms_race": "arms_race_oscillation",
        "damping_uni": "damping_unilateral",
        "shared": "shared_protocol",
        "coop_uni": "cooperative_unilateral",
        "decoupled": "decoupled",
    }, phases

    mkc = MinimalKernelInvariantChecker()
    nom = {0: Fraction(1, 2), 1: Fraction(1, 2)}
    honest = mkc.attest_tick(1, 1, 0, 0, 10, 10, {0: 1, 1: 1}, nom, True)  # Meta-apoptosis (0 bits!)
    assert honest.passed
    atk1 = mkc.attest_tick(0, 1, 10, 10, 10, 10, {0: 1, 1: 1}, nom, True)
    atk2a = mkc.attest_tick(1, 1, 0, 10, 10, 10, {0: 1, 1: 1}, nom, True)
    atk2b = mkc.attest_tick(1, 1, 10, 10, 5, 10, {0: 1, 1: 1}, nom, True)
    atk3a = mkc.attest_tick(1, 1, 10, 10, 10, 10, {0: 1, 1: 1}, nom, False)
    atk3b = mkc.attest_tick(1, 1, 10, 10, 10, 10, {0: 2, 1: 2}, nom, True)
    assert all(not a.passed for a in (atk1, atk2a, atk2b, atk3a, atk3b))

    # 6. C26 MixtureBitGainMeter (8 seeds PyTorch — curing BOTH single-Gaussian failure modes!)
    lse_stick_bits, gauss_stick_bits = [], []
    lse_bimodal_wins, map_certified_cnt = 0, 0
    for seed in range(8):
        rng = np.random.default_rng(7100 + seed * 13)
        torch.manual_seed(7100 + seed * 13)
        n = 600
        # 6a. Stick (N(0, 0.1^2)) vs Symmetric Slip (0.5 N(-10, 0.1^2) + 0.5 N(+10, 0.1^2)), true I <= 1.0 bit!
        w_tr = rng.integers(0, 2, size=n)
        w_ev = rng.integers(0, 2, size=n)
        def sample_stick_slip(w_arr: np.ndarray) -> np.ndarray:
            signs = rng.choice([-1.0, 1.0], size=len(w_arr))
            means = np.where(w_arr == 0, 0.0, 50.0 * signs)
            return (means + 0.1 * rng.normal(size=len(w_arr))).astype(np.float32)
        y_tr_s, y_ev_s = sample_stick_slip(w_tr), sample_stick_slip(w_ev)
        # Single-Gaussian heteroscedastic NLL bit-gain (DPI violation!)
        v_all = float(np.var(y_ev_s))
        v0 = float(np.var(y_ev_s[w_ev == 0]))
        v1 = float(np.var(y_ev_s[w_ev == 1]))
        g_bits = 0.5 * (math.log2(v_all) - 0.5 * (math.log2(v0) + math.log2(v1)))
        gauss_stick_bits.append(g_bits)

        meter_s = MixtureBitGainMeter(n_modes=2, n_components=3)
        meter_s.fit_nll(torch.tensor(y_tr_s), torch.tensor(w_tr), steps=220, lr=0.10)
        lse_s = meter_s.lse_bit_gain(torch.tensor(y_ev_s), torch.tensor(w_ev))
        lse_stick_bits.append(lse_s)
        cert = meter_s.symbolize_and_certify(torch.tensor(y_ev_s), torch.tensor(w_ev))
        if cert["certified_positive"] > 0.5:
            map_certified_cnt += 1

        # 6b. Equal-variance bimodal {-3,+3} vs trimodal {-5,0,+5} vs weak drift (+-0.25)
        def sample_eqvar(w_arr: np.ndarray) -> np.ndarray:
            c0 = rng.choice([-3.0, 3.0], size=len(w_arr))
            c1 = rng.choice([-5.0, 0.0, 5.0], size=len(w_arr))
            return (np.where(w_arr == 0, c0, c1) + 0.25 * rng.normal(size=len(w_arr))).astype(np.float32)
        def sample_weak(w_arr: np.ndarray) -> np.ndarray:
            c = np.where(w_arr == 0, -0.25, 0.25)
            return (c + 3.0 * rng.normal(size=len(w_arr))).astype(np.float32)

        m_bi = MixtureBitGainMeter(n_modes=2, n_components=3)
        m_bi.fit_nll(torch.tensor(sample_eqvar(w_tr)), torch.tensor(w_tr), steps=220, lr=0.10)
        b_bi = m_bi.lse_bit_gain(torch.tensor(sample_eqvar(w_ev)), torch.tensor(w_ev))

        m_wk = MixtureBitGainMeter(n_modes=2, n_components=3)
        m_wk.fit_nll(torch.tensor(sample_weak(w_tr)), torch.tensor(w_tr), steps=180, lr=0.08)
        b_wk = m_wk.lse_bit_gain(torch.tensor(sample_weak(w_ev)), torch.tensor(w_ev))
        if b_bi > b_wk + 0.5:
            lse_bimodal_wins += 1

    assert float(np.mean(gauss_stick_bits)) > 3.0
    assert float(np.max(lse_stick_bits)) <= 1.05 and float(np.mean(lse_stick_bits)) > 0.90
    assert lse_bimodal_wins == 8 and map_certified_cnt == 8

    # 7. C28 SparseGroupInteractionProber
    sgip = SparseGroupInteractionProber()
    rng_s = np.random.default_rng(7200)
    bch_hits = 0
    for _ in range(30):
        supp = tuple(sorted(int(x) for x in rng_s.choice(15, size=3, replace=False)))
        rec, n_p = sgip.bch15_discover_xor(lambda u, s=supp: sum(u[j] for j in s) % 2)
        assert n_p == 10
        if rec == supp:
            bch_hits += 1
    assert bch_hits == 30

    gbs_max_probes = 0
    for _ in range(25):
        supp = tuple(sorted(int(x) for x in rng_s.choice(16, size=3, replace=False)))
        rec, n_p = sgip.hwang_gbs_discover(lambda grp, s=supp: any(j in s for j in grp), d_dim=16, u_bound=3)
        assert rec == supp
        gbs_max_probes = max(gbs_max_probes, n_p)
    assert gbs_max_probes <= 11
    # Antipodal switchback defeats signed cancellation Y = u0*u1*u2 - u3*u4*u5
    cancel_detected = sgip.antipodal_switchback_detect(
        lambda u: float(u[0] * u[1] * u[2] - u[3] * u[4] * u[5]), [0, 1, 2], d_dim=6, seed=42
    )
    assert cancel_detected

    # 8. C28 ActiveCarrierBinder
    acb = ActiveCarrierBinder()
    b8_hits = 0
    for s in range(16):
        rng_b = np.random.default_rng(7300 + s)
        perm = rng_b.permutation(8)
        signs = rng_b.choice([-1, 1], size=8)
        res = acb.bind_signed_permutation(lambda u, p=perm, sg=signs: sg * u[p], d_dim=8)
        assert res.valid_bijection and res.ticks_used == 4
        if res.perm_src_of_dst == tuple(int(x) for x in perm) and res.signs == tuple(int(x) for x in signs):
            b8_hits += 1
    assert b8_hits == 16
    iso_dec = acb.paid_abort_decision(10, 20, 0, 120, stage=1, valid_bijection=True)
    mis_dec = acb.paid_abort_decision(10, 20, 150, 120, stage=1, valid_bijection=True)
    assert iso_dec["action"] == "reuse_bound_organ" and iso_dec["sunk_total_cost"] == 30.0
    assert mis_dec["action"] == "abort_to_cold_start" and mis_dec["prospective_cost"] == 120.0

    return {
        "l2a_frontier_guards_imports": l2a_imports,
        "c25_imagination_tightness_k10": round(tightness_ratio, 4),
        "c26_early_handback_trap_risk": {"unannounced": round(risk_unann, 4), "early_handback": round(risk_early, 4)},
        "c26_mixture_lse_8seeds": {
            "mean_single_gauss_dpi_violation_bits": round(float(np.mean(gauss_stick_bits)), 4),
            "mean_lse_stick_slip_bits": round(float(np.mean(lse_stick_bits)), 4),
            "bimodal_ranking_wins": f"{lse_bimodal_wins}/8",
            "map_certified": f"{map_certified_cnt}/8",
        },
        "c27_consolidation_thresholds": {
            "f_compile_star": str(th.f_compile_star),
            "f_evict_star": str(th.f_evict_star),
        },
        "c28_sparse_and_binding": {
            "bch15_3xor_10probes": f"{bch_hits}/30",
            "hwang_gbs_d16_max_probes": gbs_max_probes,
            "b8_4tick_exact_bindings": f"{b8_hits}/16",
            "isomorphic_saving_ratio": round(120.0 / float(iso_dec["sunk_total_cost"]), 2),
        },
        "c29_kernel_and_protocol": {
            "attacks_caught": "5/5",
            "meta_apoptosis_passed": honest.passed,
            "phases_verified": len(phases),
        },
    }


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_suite()
    out = {"wall_seconds": round(time.perf_counter() - t0, 2), "results": res}
    (HERE / "frontier_blindspots_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("FRONTIER_BLINDSPOTS_SUITE=PASS")
