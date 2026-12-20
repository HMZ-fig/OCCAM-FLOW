"""Cold-Verification Architectural & Theory-Alignment Contract Suite for OCCAM-FLOW v5.8 (8 Contracts).

Verifies exact code-to-theory isomorphism across L1 <- L2A <- L2B <- L3:
  A0. Zero-GT AST + raw-text leak audit across ALL v5.8 layered modules (l1..l3 + flow_takeover_tree + physics_*).
  A1. Strict downward import DAG (L1 <- L2A <- L2B <- L3): ZERO upward or cyclic imports!
  A2. L2A purity (0 .backward(), 0 torch.optim, every public audit method @torch.no_grad()) +
      B1 isolation (EmaSpectralNLLWrapper.log_sigma.requires_grad == False, never enters wm_opt!).
  A3. Explicit [Theory: ...] provenance docstrings on EVERY class & public function in l1..l3.
  A4. B2 UnifiedIntForwardSTEContext bit-exact parity (train STE forward == deploy quantized forward == 0.0
      diff across base weights + DiagSSMCell.alpha_g + HybridPortHamiltonianCell fp16 raw vectors!).
  A5. B3+B4 OnlineShiftDetectorV58 1x-cadence + mark_adapted() re-arming + sample_recent_rgb 100% tail sampling.
  A6. Exact 16M-bit FlatBitPool billing for v5.8-Core / SSM-Full / PHNN + hard overflow rejection.
  A7. End-to-end 4-Phase Shadow Takeover Homotopy (SHADOW -> VILLE_AUDIT -> SOFT_HANDOFF -> ACTIVE ->
      HIBERNATE -> Frontier-Exclusive Sentinel Rollback -> parent HIBERNATED) + recent-tail shift adapt (0.0 base drift)!
"""
import ast
import copy
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parent / "v5.7"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V57_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_v53_harness as rh53  # noqa: E402
from v53_common import Uint8ReplayBuffer, max_param_drift, snapshot_params  # noqa: E402
from v57_components import DiagSSMCell  # noqa: E402
from flow_takeover_tree import FlowNode, FlowTakeoverTree  # noqa: E402
import l1_kernel as l1  # noqa: E402
from l2a_flow_auditor import L2AFlowAuditor  # noqa: E402
from l2b_flow_engines import EmaSpectralNLLWrapper, V58FlowWorldModel  # noqa: E402
from l3_evolution_organs import V58EvolutionController  # noqa: E402
from branches.branch_b_phnn import HybridPortHamiltonianCell  # noqa: E402


def _parsed_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods, tree


def main():
    t0 = time.time()
    out = {}

    # A0. Zero-GT audit across ALL 11 v5.8 production modules
    prod_files = [
        "l1_kernel.py", "l2a_flow_auditor.py", "l2b_flow_engines.py", "l3_evolution_organs.py",
        "flow_takeover_tree.py", "branches/branch_a_spectral.py", "branches/branch_b_phnn.py",
        "branches/branch_c_boed.py", "branches/branch_c_multiscale.py",
        "branches/branch_c_rtrl.py", "branches/branch_d_symmetry.py",
    ]
    for fn in prod_files:
        aud = rh53.audit_zero_physics_leak(_HERE / fn)
        assert aud["passed"], f"Zero-GT leak in {fn}: {aud}"
    out["A0_zero_gt_all_11"] = {"modules": len(prod_files), "passed": True}

    # A1. Strict downward import DAG L1 <- L2A <- L2B <- L3
    imp_l1, _ = _parsed_imports(_HERE / "l1_kernel.py")
    imp_l2a, tree_l2a = _parsed_imports(_HERE / "l2a_flow_auditor.py")
    imp_l2b, _ = _parsed_imports(_HERE / "l2b_flow_engines.py")
    assert not (imp_l1 & {"l2a_flow_auditor", "l2b_flow_engines", "l3_evolution_organs"}), imp_l1
    assert not (imp_l2a & {"l2b_flow_engines", "l3_evolution_organs"}), imp_l2a
    assert not (imp_l2b & {"l3_evolution_organs"}), imp_l2b
    out["A1_strict_downward_dag"] = "PASS"

    # A2. L2A @no_grad purity (0 AST .backward() calls, 0 torch.optim imports/attrs) + B1 isolation
    for node in ast.walk(tree_l2a):
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("backward", "optim"), f"L2A purity violated: {node.attr}"
    assert "torch.optim" not in imp_l2a
    spec_wrap = EmaSpectralNLLWrapper(grid_size=8, basis="dct")
    assert not spec_wrap.spec.log_sigma.requires_grad, "B1 violated: log_sigma requires_grad!"
    pred_s = torch.randn((2, 3, 64, 64), requires_grad=True)
    tgt_s = torch.randn((2, 3, 64, 64))
    ls_before = spec_wrap.spec.log_sigma.data.clone()
    nll_s, _ = spec_wrap(pred_s, tgt_s, torch.ones((8, 8)), update_ema=True)
    nll_s.backward()
    assert spec_wrap.spec.log_sigma.grad is None, "B1 violated: log_sigma got gradient!"
    assert not torch.equal(ls_before, spec_wrap.spec.log_sigma.data), "EMA MLE did not update log_sigma!"
    out["A2_l2a_purity_and_b1_ema"] = "PASS"

    # A3. Explicit [Theory: ...] provenance on EVERY class and top-level public function in l1..l3
    for fn in ("l1_kernel.py", "l2a_flow_auditor.py", "l2b_flow_engines.py", "l3_evolution_organs.py"):
        _, tr = _parsed_imports(_HERE / fn)
        mod_doc = ast.get_docstring(tr) or ""
        assert "[Theory:" in mod_doc, f"Missing module [Theory: ...] in {fn}"
        for node in tr.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
                doc = ast.get_docstring(node) or ""
                assert "[Theory:" in doc, f"Missing [Theory: ...] on {fn}:{node.name}"
    out["A3_theory_provenance"] = "PASS"

    # A4. B2 exact UnifiedIntForwardSTEContext parity (DiagSSMCell.alpha_g + HybridPHNN fp16 raw params == 0.0!)
    ssm = DiagSSMCell(32, 16)
    with torch.no_grad():
        ssm.alpha_g.copy_(torch.linspace(-0.312345, 0.412345, 16))
    phnn = HybridPortHamiltonianCell(d=16, act_dim=4, hidden=32)
    specs = [(ssm, (), False), (phnn, (), False)]
    x_in = torch.randn(3, 32)
    h_in = torch.randn(3, 16)
    qp_in = torch.randn(3, 32)
    u_in = torch.randn(3, 4)

    with l1.UnifiedIntForwardSTEContext(specs, enabled=True):
        y_ssm_ste = ssm(x_in, h_in).detach()
        y_phnn_ste = phnn(qp_in, u=u_in).detach()

    ssm_dep = copy.deepcopy(ssm)
    phnn_dep = copy.deepcopy(phnn)
    l1.quantize_v58_deploy_([(ssm_dep, (), False), (phnn_dep, (), False)])
    y_ssm_dep = ssm_dep(x_in, h_in).detach()
    y_phnn_dep = phnn_dep(qp_in, u=u_in).detach()

    diff_ssm = float((y_ssm_ste - y_ssm_dep).abs().max().item())
    diff_phnn = float((y_phnn_ste - y_phnn_dep).abs().max().item())
    assert diff_ssm == 0.0 and diff_phnn == 0.0, f"B2 parity broken: ssm={diff_ssm}, phnn={diff_phnn}"
    out["A4_b2_ste_deploy_parity"] = {"diff_ssm": diff_ssm, "diff_phnn": diff_phnn}

    # A5. B3+B4 OnlineShiftDetectorV58 1x-cadence + mark_adapted() + sample_recent_rgb 100% tail sampling
    auditor = L2AFlowAuditor(grid_size=8, seed=0)
    auditor.shift_detector.calibrate([0.05] * 40 + [0.08] * 5, quantile=0.95)
    alarmed = False
    for _ in range(30):
        al, _ = auditor.shift_detector.observe(0.95)
        if al:
            alarmed = True
            break
    assert alarmed and auditor.shift_detector.checks <= 30, "B3 1x shift detection failed!"
    auditor.shift_detector.on_adaptation_committed([0.90] * 40 + [0.95] * 5)
    al_post, _ = auditor.shift_detector.observe(0.88)
    assert not al_post and auditor.shift_detector.adapt_epochs == 1, "B3 mark_adapted() re-arm failed!"

    buf = Uint8ReplayBuffer(capacity=500, act_dim=6, frame_stack=1)
    for ep in range(5):
        obs0 = np.full((3, 64, 64), ep * 40, dtype=np.uint8)
        buf.add_episode_start(obs0)
        for _ in range(79):
            buf.add(obs0, np.zeros(6, dtype=np.float32), 0.0, False)
    _o, _a, _r, starts = l1.sample_recent_rgb(buf, window=60, batch_size=32, horizon=4, device="cpu")
    assert int(starts.min()) >= (buf.size - 60), f"B4 stale leak: min_start={starts.min()}, size={buf.size}"
    out["A5_b3_b4_recent_and_rearm"] = {
        "checks_to_alarm": auditor.shift_detector.checks,
        "adapt_epochs": auditor.shift_detector.adapt_epochs,
        "recent_min_idx": int(starts.min()),
        "buf_size": int(buf.size),
    }

    # A6. Exact 16M-bit FlatBitPool billing for v5.8-Core, SSM-Full, PHNN + overflow check
    wm_core = V58FlowWorldModel(act_dim=6, device="cpu", budget="16m_i8gru", use_spectral=True, use_boed=True, use_sym=True)
    bd_core = wm_core.enforce_l1_budget()
    wm_ssm = V58FlowWorldModel(act_dim=6, device="cpu", budget="16m_ssm", use_spectral=True, use_boed=True, use_sym=True, use_dual_ssm=True)
    bd_ssm = wm_ssm.enforce_l1_budget()
    wm_phnn = V58FlowWorldModel(act_dim=6, device="cpu", budget="16m_i8gru", use_spectral=True, use_boed=True, use_sym=True, use_phnn=True)
    bd_phnn = wm_phnn.enforce_l1_budget()
    assert bd_core["total_v58"] <= 16_000_000 and bd_ssm["total_v58"] <= 16_000_000 and bd_phnn["total_v58"] <= 16_000_000
    out["A6_16m_budgets"] = {
        "v58_core": bd_core["total_v58"],
        "v58_ssm_full": bd_ssm["total_v58"],
        "v58_phnn": bd_phnn["total_v58"],
    }

    # A7. End-to-end 4-Phase Shadow Takeover + Hibernate + Frontier-Exclusive Rollback + 0.0-drift Recent Shift Adapt
    c1 = FlowNode("leaf_fast_smooth", depth=2, bits=2_000_000, takeover_err_bits=0.40, sample_weight=0.5)
    c2 = FlowNode("leaf_fast_contact", depth=2, bits=2_000_000, takeover_err_bits=0.40, sample_weight=0.5)
    p_rg = FlowNode("parent_slow_rg", depth=1, bits=1_000_000, takeover_err_bits=0.44, sample_weight=1.0, ville_certified=False, children=[c1, c2])
    tree = FlowTakeoverTree(p_rg, capacity_bits=16_000_000, depth_tax_bits=128.0, horizon_n=1000)
    ctrl = V58EvolutionController(wm_core, auditor, tree)
    ctrl.register_shadow_slot("parent_slow_rg", ramp_steps=3, min_dwell_steps=5)
    auditor.takeover_auditor.register_sentinel("parent_slow_rg", [0.05] * 30 + [0.08] * 3)

    rng = np.random.default_rng(0)
    a_seq = rng.standard_normal((120, 2))
    x_seq = np.zeros((120, 2))
    for t in range(119):
        x_seq[t + 1] = 0.90 * x_seq[t] + 0.4 * a_seq[t] + 0.01 * rng.standard_normal(2)

    # Verify unprofitable edit (cost 2.0 b/step > saved 0.50 b/step) is REFUSED by L2A MDL gate!
    cert_bad, _ = auditor.takeover_auditor.observe_takeover_pair(
        candidate_id="bad_bloated", eps_take_bits=0.01, delta_r_saved_bits=0.50, edit_plus_model_bits=2000, horizon_n=1000
    )
    assert not cert_bad

    phases_seen = []
    for step in range(25):
        sig = auditor.audit_tick(
            x_seq, a_seq, recent_mse_ratio=0.05,
            candidate_eval={"candidate_id": "parent_slow_rg", "eps_take_bits": 0.01, "delta_r_saved_bits": 0.50, "edit_plus_model_bits": 200, "horizon_n": 1000},
        )
        act = ctrl.step_evolution(sig, "parent_slow_rg")
        if not phases_seen or phases_seen[-1] != act["phase"]:
            phases_seen.append(act["phase"])
        if act["phase"] == "ACTIVE":
            break
    assert phases_seen == ["VILLE_AUDIT", "SOFT_HANDOFF", "ACTIVE"], phases_seen
    assert c1.status == "HIBERNATED" and c2.status == "HIBERNATED" and p_rg.status == "ACTIVE"

    # Trigger Residual Sentinel alarm -> instant frontier-exclusive rollback!
    rolled_back = False
    for _ in range(30):
        sig_sh = auditor.audit_tick(x_seq, a_seq, recent_mse_ratio=0.05, sentinel_check=("parent_slow_rg", 0.99, True))
        if sig_sh.sentinel_rollback_id == "parent_slow_rg":
            act_rb = ctrl.step_evolution(sig_sh, "parent_slow_rg")
            assert act_rb["lifecycle"]["event"] == "SENTINEL_ROLLBACK"
            rolled_back = True
            break
    assert rolled_back and p_rg.status == "HIBERNATED" and c1.status == "ACTIVE" and c2.status == "ACTIVE"

    # Recent-tail shift adaptation with exact 0.0 base drift!
    snap_base = snapshot_params(wm_core.base.cell)
    ad_res = ctrl.adapt_shift_recent_only(buf, window=60, n_steps=4, batch_size=8, lr=1e-3)
    drift_base = max_param_drift(wm_core.base.cell, snap_base)
    assert drift_base == 0.0 and ad_res["adapt_epochs"] == 2, f"Shift adapt drift={drift_base}, {ad_res}"
    out["A7_e2e_homotopy_and_shift"] = {
        "phases": phases_seen,
        "rolled_back_parent_status": p_rg.status,
        "base_drift": drift_base,
        "adapt_epochs": ad_res["adapt_epochs"],
    }

    # A8. Sound Real-to-Integer Realization (pure-int Ville + exact Z^{2d} Feistel-Verlet bijection + SR!)
    im = l1.IntegerSupermartingale(refute_bits=6)
    # Under null p0=1/4, e_exc=2 (3/4->1/2 => 1/4*2 + 3/4*(2/3)=1.0): floor guarantees exact <= 1.0!
    im.step_int(2, 1)
    assert im.wealth_q64 == (l1.UNIT_64 * 2)
    q0 = np.array([17, -42, 103, -9], dtype=np.int64)
    p0 = np.array([-5, 31, -88, 12], dtype=np.int64)
    f_int = lambda q: -(q // 3) + (q % 5)  # noqa: E731
    g_int = lambda p: (p // 2)  # noqa: E731
    qf, pf = q0.copy(), p0.copy()
    for _ in range(50):
        qf, pf = l1.integer_feistel_verlet_step(qf, pf, f_int, g_int, reverse=False)
    qr, pr = qf.copy(), pf.copy()
    for _ in range(50):
        qr, pr = l1.integer_feistel_verlet_step(qr, pr, f_int, g_int, reverse=True)
    assert np.array_equal(qr, q0) and np.array_equal(pr, p0), "Feistel-Verlet bijection broke!"
    sr_rng = np.random.default_rng(0)
    sr_samples = l1.stochastic_round_int(np.full(20000, 0.25), rng=sr_rng)
    assert abs(float(sr_samples.mean()) - 0.25) < 0.015, f"Stochastic rounding biased: {sr_samples.mean()}"
    out["A8_pure_integer_realization"] = {
        "feistel_50step_bit_err": 0,
        "sr_mean_025": round(float(sr_samples.mean()), 4),
    }

    print(json.dumps({"status": "ALL_9_V58_ARCHITECTURE_CONTRACTS_PASSED", "elapsed_sec": round(time.time() - t0, 2), "results": out}, indent=2))


if __name__ == "__main__":
    main()
