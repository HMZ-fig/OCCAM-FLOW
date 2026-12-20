"""Verification Suite for OCCAM-FLOW v3 (3-Layer Modular Package).

Runs all 5 mandatory verification tests (pure Python stdlib + numpy, < 30s):
  - Test A: Strict 3-Layer AST Isolation & Section 2A Red-Line Immutability Audit
  - Test B: Small-Scene Awakening Benchmark (64x64 thin-pole cart-pole + 0.7 switching-mirror
            & Noisy-TV decoys, 24 seeds 4000..4023) fixing dmc_cartpole bits=0 dormancy
  - Test C: Online MAD Self-Calibration vs h1/F3 Fixed Threshold across floor jitter
            {0.0, 0.02, 0.04, 0.08, 0.16} + grazing recall + 8-pass reentry
  - Test D: Codex LOCAL_PRICE.md 8-Price Width Tracker (<= 32 bytes) + QUIET_GRID.md
            Separate Memory-Edit vs Policy Evaluation
  - Test E: 3 Mandatory Honest Failures saved to failures.json:
            F1_macro_step_aliasing_fast_oscillation,
            F2_mad_blindness_under_gradual_drift_contamination,
            F3_multi_step_dY_zero_on_uncontrollable_world

ZERO ground truth is ever leaked to any learner.
"""
import ast
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
for _p in (str(REPO_ROOT), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from occam_v3 import (
    AXIOM_REDLINE_SPEC,
    AtomicEdits,
    AutoMacroStepCalibrator,
    CoFundEscrow,
    DyadicSwitchbackPaidReferee,
    EarlyHandbackExposureCap,
    EightPriceWidthTracker,
    EmergentWorldOrgan,
    FlatBitPool,
    FlowRecord,
    Int4QuantizedDynamics,
    Layer2AdaptiveConfig,
    LedgerJ,
    LocalSNRNormalizer,
    MemoryEditVsPolicyEvaluator,
    NoiseFloorUCB,
    OnlineMADPremiseGate,
    PolarMomentumGuard,
    PowerOptimalFlagSelector,
    RestartSupermartingaleR,
    SinglePriceMeter,
    assert_redlines_intact,
    int4_packed_bits,
    snapshot_redlines,
    solve_ripr,
)


# =============================================================================
# 64x64 Thin-Pole Micro-Displacement Continuous Cart-Pole Pixel World
# =============================================================================


class ThinPolePixelWorld:
    """Continuous 64x64 thin-pole cart-pole with 0.7 switching-mirror & Noisy-TV decoys.

    Actions are strictly decoupled from both decoy patches. When `actions_connected=False`,
    the cart-pole evolves autonomously (used in Test E F3 uncontrollable control).
    """

    def __init__(self, seed, actions_connected=True, noise_std=1.2):
        self.rng = np.random.default_rng(int(seed))
        self.actions_connected = bool(actions_connected)
        self.noise_std = float(noise_std)
        self.dt = 0.012
        self.m_c = 1.0
        self.m_p = 0.1
        self.L = 0.85
        self.g = 9.81
        self.force_mag = 6.5
        self.sm_state = int(self.rng.integers(0, 2))
        self.state = np.zeros(4, dtype=np.float64)
        # Precompute static pixel coordinate grids for fast vectorized rendering
        yy, xx = np.mgrid[0:64, 0:64]
        self._xx = xx.astype(np.float64)
        self._yy = yy.astype(np.float64)
        # Switching-mirror checkerboard pattern
        self._sm_pat0 = ((xx[:8, :8] + yy[:8, :8]) % 2 == 0).astype(np.float64) * 180.0 + 30.0
        self._sm_pat1 = 240.0 - self._sm_pat0
        self.reset()

    def reset(self, state=None):
        if state is None:
            self.state = np.array(
                [
                    self.rng.uniform(-0.28, 0.28),
                    self.rng.uniform(-0.10, 0.10),
                    self.rng.uniform(-0.10, 0.10),
                    self.rng.uniform(-0.10, 0.10),
                ],
                dtype=np.float64,
            )
        else:
            self.state = np.array(state, dtype=np.float64)
        self.sm_state = int(self.rng.integers(0, 2))
        return self.render()

    def clone_state(self):
        return self.state.copy(), int(self.sm_state)

    def set_state(self, state, sm_state):
        self.state = np.array(state, dtype=np.float64)
        self.sm_state = int(sm_state)

    def _deriv(self, s, u):
        x, xd, th, thd = s
        force = (float(u) * self.force_mag) if self.actions_connected else 0.0
        cos_t = math.cos(th)
        sin_t = math.sin(th)
        tot_m = self.m_c + self.m_p
        ml = self.m_p * self.L
        temp = (force - 0.15 * xd + ml * thd * thd * sin_t) / tot_m
        thdd = (self.g * sin_t - cos_t * temp - 0.06 * thd) / (
            self.L * (4.0 / 3.0 - self.m_p * cos_t * cos_t / tot_m)
        )
        xdd = temp - ml * thdd * cos_t / tot_m
        return np.array([xd, xdd, thd, thdd], dtype=np.float64)

    def step(self, action, k_repeat=1):
        u = float(action)
        dt = self.dt
        for _ in range(int(k_repeat)):
            s = self.state
            k1 = self._deriv(s, u)
            k2 = self._deriv(s + 0.5 * dt * k1, u)
            k3 = self._deriv(s + 0.5 * dt * k2, u)
            k4 = self._deriv(s + dt * k3, u)
            s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # Soft physical track bounds so cart stays cleanly inside 64x64 view
            if s_next[0] < -1.45:
                s_next[0], s_next[1] = -1.45, max(0.0, s_next[1])
            elif s_next[0] > 1.45:
                s_next[0], s_next[1] = 1.45, min(0.0, s_next[1])
            s_next[2] = float(np.clip(s_next[2], -0.85, 0.85))
            self.state = s_next
            # 0.7 switching-mirror decoy flips with prob 0.7 strictly independent of action
            if self.rng.random() < 0.7:
                self.sm_state ^= 1
        return self.render()

    def render(self, include_decoys=True, include_noise=True):
        x, _, th, _ = self.state
        cx = 32.0 + 11.0 * x
        cy = 51.0
        img = np.full((64, 64), 24.0, dtype=np.float64)
        # Small 7x4 anti-aliased cart
        dx_c = np.maximum(0.0, np.abs(self._xx - cx) - 3.0)
        dy_c = np.maximum(0.0, np.abs(self._yy - cy) - 1.5)
        cart_cov = np.clip(1.0 - np.hypot(dx_c, dy_c), 0.0, 1.0)
        img += 185.0 * cart_cov
        # Thin 1.5-pixel-wide, 15-pixel-long pole rod from pivot (cx, cy-2) to tip
        px0, py0 = cx, cy - 2.0
        plen = 15.0
        ux, uy = math.sin(th), -math.cos(th)
        rx = self._xx - px0
        ry = self._yy - py0
        proj = np.clip(rx * ux + ry * uy, 0.0, plen)
        dist = np.hypot(rx - proj * ux, ry - proj * uy)
        pole_cov = np.clip(1.25 - dist, 0.0, 1.0)
        img = np.maximum(img, 24.0 + 195.0 * pole_cov)
        if include_noise and self.noise_std > 0.0:
            img = img + self.rng.normal(0.0, self.noise_std, size=(64, 64))
        if include_decoys:
            # Patch 0 ([0:8, 0:8]): 0.7 Switching-Mirror decoy
            img[0:8, 0:8] = self._sm_pat0 if self.sm_state == 0 else self._sm_pat1
            # Patch 7 ([0:8, 56:64]): Noisy-TV uniform random decoy
            img[0:8, 56:64] = self.rng.uniform(0.0, 255.0, size=(8, 8))
        return np.clip(np.round(img), 0, 255).astype(np.uint8)


# =============================================================================
# TEST A: Strict 3-Layer Isolation & Immutability Audit
# =============================================================================


def _audit_ast_imports(py_path):
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    imports = []
    rel_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                rel_imports.append((node.level, node.module))
            elif node.module:
                imports.append(node.module.split(".")[0])
    return sorted(set(imports)), rel_imports


def run_test_a_isolation_and_immutability():
    l1_file = REPO_ROOT / "occam_flow" / "layer1_axiom" / "axiom_core.py"
    l2_file = REPO_ROOT / "occam_flow" / "layer2a_firewall" / "referee_probe.py"
    # 1. AST audit of Layer 1 axiom_core.py: pure stdlib ONLY, ZERO Layer 2/3 or numpy
    l1_mods, l1_rel = _audit_ast_imports(l1_file)
    non_stdlib_l1 = [m for m in l1_mods if m not in sys.stdlib_module_names]
    assert len(l1_rel) == 0, f"axiom_core.py must have zero relative imports: {l1_rel}"
    assert len(non_stdlib_l1) == 0, f"axiom_core.py non-stdlib imports: {non_stdlib_l1}"
    assert "numpy" not in l1_mods and "torch" not in l1_mods and "pymunk" not in l1_mods

    # 2. AST audit of Layer 2 referee_probe.py: stdlib + axiom_core ONLY (no Layer 3, no numpy)
    l2_mods, l2_rel = _audit_ast_imports(l2_file)
    non_stdlib_l2 = [m for m in l2_mods if m not in sys.stdlib_module_names]
    assert len(non_stdlib_l2) == 0, f"referee_probe.py non-stdlib imports: {non_stdlib_l2}"
    assert all(mod is not None and mod.endswith("axiom_core") for _, mod in l2_rel), f"Unexpected relative import: {l2_rel}"

    # 3. Section 2A Red-Line immutability checks
    spec_blocked = False
    try:
        AXIOM_REDLINE_SPEC["paid_level_default"] = 1
    except TypeError:
        spec_blocked = True
    assert spec_blocked

    ref_r = RestartSupermartingaleR(refute_bits=6.0, gamma=0.85)
    paid_ref = DyadicSwitchbackPaidReferee()
    width_trk = EightPriceWidthTracker(n_slots=24576)
    handback_cap = EarlyHandbackExposureCap(k_handback=3)

    def _expect_attr_err(obj, attr, val):
        try:
            setattr(obj, attr, val)
            return False
        except AttributeError:
            return True

    assert _expect_attr_err(ref_r, "refute_bits", 0.5)
    assert _expect_attr_err(ref_r, "gamma", 0.01)
    assert _expect_attr_err(paid_ref, "level", 2)
    assert _expect_attr_err(paid_ref, "scales", (1,))
    assert _expect_attr_err(width_trk, "price_menu", (1, 1, 1, 1, 1, 1, 1, 1))
    assert _expect_attr_err(handback_cap, "p_ref_num", 16)
    assert _expect_attr_err(handback_cap, "k_handback", 99)
    assert _expect_attr_err(handback_cap, "n_cap", 999)
    assert _expect_attr_err(handback_cap, "exposure_cap", 9999)

    before = snapshot_redlines(ref_r, paid_ref, width_trk, handback_cap)

    # Exercise all Section 2B adaptive calibrators and verify Section 2A stays bit-identical
    cfg = Layer2AdaptiveConfig(mad_z=3.0, quant_floor_l1=0.5)
    cal = AutoMacroStepCalibrator(cfg)
    cal.calibrate(lambda k: {"active_disp": 0.4 * k, "noise_floor": 0.1, "local_snr": 2.0 * k})
    mad_gate = OnlineMADPremiseGate(cfg)
    for v in [100.0] * 10:
        mad_gate.update(v, True)
    pmg = PolarMomentumGuard(cfg)
    assert pmg.update_polarity(-1, True) == (False, 1)  # 1-step glitch NOT armed
    assert pmg.update_polarity(+1, True) == (False, 0)  # resets on clean step
    assert pmg.update_polarity(-1, True) == (False, 1)
    assert pmg.update_polarity(-1, True) == (True, 2)   # persistent 2-hit 180 flip armed!
    stat_ok, diff_l1 = pmg.check_zero_momentum([10, 20, 30], [10, 20, 30])
    mov_ok, mov_l1 = pmg.check_zero_momentum([10, 20, 30], [10, 25, 30])
    assert stat_ok and diff_l1 == 0 and (not mov_ok) and mov_l1 == 5

    # NoiseFloorUCB check (f3 F(0)=0 Clopper-Pearson UCB)
    nf_ucb = NoiseFloorUCB(cfg)
    rng_u = random.Random(401)
    ucb_checks = {}
    for eta_true in (0.01, 0.05, 0.10):
        cov = 0
        for _ in range(100):
            flips = sum(1 for _ in range(240) if rng_u.random() < eta_true)
            u_hat = nf_ucb.clopper_pearson_ucb(flips, 240)
            if u_hat >= eta_true:
                cov += 1
        assert cov >= 95, f"UCB coverage failed at eta={eta_true}: {cov}/100"
        ucb_checks[str(eta_true)] = cov / 100.0

    # Verify solve_ripr gives exact 0.0 on switching-mirror & Noisy-TV, >0 on causal
    r_sm = solve_ripr([[0.7, 0.3], [0.7, 0.3]], [0.5, 0.5])
    r_tv = solve_ripr([[0.5, 0.5], [0.5, 0.5]], [0.5, 0.5])
    r_ca = solve_ripr([[0.9, 0.1], [0.1, 0.9]], [0.5, 0.5])
    assert r_sm.b_bits == 0.0 and r_tv.b_bits == 0.0 and r_ca.b_bits > 0.5 and r_ca.gap_bits <= 1e-8

    # Verify RestartSupermartingaleR refutes broken predictor rapidly
    ref_r.register_stream("m_shift", price_bits=6.0)
    refute_lag = None
    for t in range(1, 30):
        ref_r.observe_refute("m_shift", p_pred=0.05, p_alt=0.5)
        if ref_r.is_refuted("m_shift"):
            refute_lag = t
            break
    assert refute_lag is not None and refute_lag <= 12

    # Verify DyadicSwitchbackPaidReferee Kraft sum < 1/level & carryover trap flag
    assert paid_ref.kraft_delta_sum() == Fraction(31, 32 * 120) < Fraction(1, 120)
    rng_sw = random.Random(402)
    for L in paid_ref.scales:
        hist = [0, 0, 0]  # tau_mix = 3 carryover wear
        for _ in range(256 // L):
            act = rng_sw.randrange(8) < 5
            costs = []
            for _i in range(L):
                wear = 3 * sum(hist)
                c_val = (1 + wear) if act else (7 + wear)
                costs.append(c_val * 659294)
                hist = hist[1:] + [1 if act else 0]
            paid_ref.observe_block(L, act, costs)
    assert not paid_ref.tower_certified()
    assert paid_ref.carryover_trap_flagged()

    # Verify Layer 1 FlatBitPool + LedgerJ (3-zone, hierarchical damping, Lindahl) + AtomicEdits
    pool = FlatBitPool(capacity_bits=64, outlet_bits=32)
    ledger = LedgerJ(c=1.0, a=0.5, b_act=0.5, b_topo=8.0)
    edits = AtomicEdits(pool, ledger)
    assert ledger.zone(2.0, stored=False, tier="activation") == ("GROW", True)
    assert ledger.zone(0.8, stored=True, tier="activation") == ("HYSTERESIS", True)
    assert ledger.zone(0.1, stored=True, tier="activation") == ("APOPTOSIS", False)
    assert ledger.zone(0.1, stored=True, tier="topology") == ("HYSTERESIS", True)  # b_topo protects!
    assert ledger.zone(-8.0, stored=True, tier="topology") == ("APOPTOSIS", False)  # finite retirement!
    assert int4_packed_bits(8, 2, 8, 8) == 56

    esc = CoFundEscrow(cap_cost=120)
    for idx in range(1, 6):
        res_cf = esc.pledge(f"f{idx}", 25)
        assert res_cf.admitted == (idx == 5)
    assert sum(esc.result.shares.values(), Fraction(0)) == Fraction(120)

    r1 = FlowRecord("res_anom", bits=16, tier="topology", pending_returns=["p1"])
    r2 = FlowRecord("draft_a", bits=24, tier="activation", pending_returns=["p2"])
    assert edits.refine(r1, ledger_saving=1.0, referee_ok=True).ok
    assert edits.refine(r2, ledger_saving=1.0, referee_ok=True).ok
    # Deferred deletion must fail; missing handoff must fail; valid swap keeps res_anom intact
    bad_def = edits.takeover_swap([FlowRecord("s1", 16)], ["draft_a"], deferred_evict_ids=["draft_a"])
    assert (not bad_def.ok) and bad_def.reason == "deferred_deletion_rejected"
    bad_ho = edits.takeover_swap([FlowRecord("s1", 16)], ["draft_a"])
    assert (not bad_ho.ok) and bad_ho.reason == "missing_state_handoff"
    good_sw = edits.takeover_swap(
        [FlowRecord("s1", 16)],
        ["draft_a"],
        state_handoff_fn=lambda add, ev: [FlowRecord("s1", 16, pending_returns=list(ev[0].pending_returns))],
        autonomous_update_fn=lambda st, pv: "res_anom" in pv,
        endpoint_err_fn=lambda a, e: 0.05,
        eps=0.1,
        ledger_saving=3.0,
        referee_ok=True,
    )
    assert good_sw.ok and "res_anom" in pool.records and pool.used_bits == 32

    assert_redlines_intact(before, ref_r, paid_ref, width_trk, handback_cap)
    return {
        "axiom_core_imports": l1_mods,
        "axiom_core_zero_non_stdlib": True,
        "axiom_core_zero_layer23": True,
        "referee_probe_imports": l2_mods,
        "referee_probe_zero_layer3": True,
        "section_2a_immutability_verified": True,
        "early_handback_immutable_verified": True,
        "early_handback_error_bound_frac": str(handback_cap.error_bound_frac),
        "early_handback_exposure_cap": handback_cap.exposure_cap,
        "ripr_sm_bits": r_sm.b_bits,
        "ripr_tv_bits": r_tv.b_bits,
        "ripr_causal_bits": round(r_ca.b_bits, 6),
        "ripr_causal_gap": float(r_ca.gap_bits),
        "refute_R_lag_steps": refute_lag,
        "paid_kraft_sum_frac": str(paid_ref.kraft_delta_sum()),
        "paid_carryover_trap_flagged": True,
        "lindahl_cofund_N_star": 5,
        "noise_floor_ucb_coverage": ucb_checks,
    }


# =============================================================================
# TEST B: Small-Scene Awakening Benchmark (64x64 Thin-Pole + Decoys, 24 Seeds)
# =============================================================================


def _evaluate_small_scene_seed(seed, actions_connected=True, add_residual=True):
    """Run Baseline_1Step_FullFrame_MSE, NaiveVar_NoRIPr, and OCCAM_v3 on 1 seed."""
    world = ThinPolePixelWorld(seed=seed, actions_connected=actions_connected, noise_std=1.2)
    action_rng = np.random.default_rng(int(seed) * 1009 + 17)
    decoy_leaf_ids = {0, 3}  # 16x16 grid: Leaf 0 contains 0.7 switching-mirror; Leaf 3 contains Noisy-TV

    # --- 1. Baseline: 1-Step Full-Frame MSE Gate ---
    pos_1step, neg_1step = [], []
    raw_leaf_vars = np.zeros(16, dtype=np.float64)
    for _ in range(16):
        f0 = world.reset()
        st, sm = world.clone_state()
        fp = world.step(+1.0, k_repeat=1)
        world.set_state(st, sm)
        fn = world.step(-1.0, k_repeat=1)
        dp = fp.astype(np.float64) - f0.astype(np.float64)
        dn = fn.astype(np.float64) - f0.astype(np.float64)
        pos_1step.append(dp)
        neg_1step.append(dn)
        for idx in range(16):
            r0, c0 = (idx // 4) * 16, (idx % 4) * 16
            raw_leaf_vars[idx] += float(np.mean(dp[r0 : r0 + 16, c0 : c0 + 16] ** 2))
    raw_leaf_vars /= 16.0
    snr_full = LocalSNRNormalizer(Layer2AdaptiveConfig(local_snr_threshold=2.5, local_noise_eps=1.0))
    base_1step_score = snr_full.score_leaf(pos_1step, neg_1step)
    base_1step_woke = bool(base_1step_score["active"])
    base_1step_bits = 72 if base_1step_woke else 0

    # --- 2. Baseline: Naive High-Variance Patch Selector (No RIPr) ---
    top2_var_leaves = set(int(i) for i in np.argsort(raw_leaf_vars)[-2:])
    naive_var_decoy_admitted = len(top2_var_leaves & decoy_leaf_ids) > 0

    # --- 3. OCCAM-FLOW v3: Layer 1 untouched + Layer 2A Red-Lines + Layer 2B AutoMacro/LocalSNR ---
    cfg = Layer2AdaptiveConfig(
        macro_candidates=(1, 2, 4, 8),
        quant_floor_l1=12.0,
        min_macro_snr=4.2,
        rollout_horizon_H=8,
        local_snr_threshold=0.05,
        local_noise_eps=2.0,
    )
    organ = EmergentWorldOrgan(
        capacity_bits=256,
        outlet_bits=128,
        adaptive_cfg=cfg,
        frame_shape=(64, 64),
        patch_size=16,
    )
    assert organ.n_neurons == 0 and organ.used_bits == 0 and len(organ.topology_leaves) == 1
    res_bits = 0
    if add_residual:
        r_res = organ.register_residual_anomaly("D_res_anomaly", bits=16, payload="incompatible_mode")
        assert r_res.ok
        res_bits = 16

    def _probe_macro_k(k):
        # Measure action-conditioned contrast over 4 macro-steps of length k (zero GT!)
        n_trials = 10
        leaf_pos = [[] for _ in range(16)]
        leaf_neg = [[] for _ in range(16)]
        for _ in range(n_trials):
            f0 = world.reset()
            st, sm = world.clone_state()
            fp = world.step(+1.0, k_repeat=4 * k)
            world.set_state(st, sm)
            fn = world.step(-1.0, k_repeat=4 * k)
            dp = fp.astype(np.float64) - f0.astype(np.float64)
            dn = fn.astype(np.float64) - f0.astype(np.float64)
            for idx in range(16):
                r0, c0 = (idx // 4) * 16, (idx % 4) * 16
                leaf_pos[idx].append(dp[r0 : r0 + 16, c0 : c0 + 16])
                leaf_neg[idx].append(dn[r0 : r0 + 16, c0 : c0 + 16])
        best_f = 0.0
        best_disp = 0.0
        best_nfloor = 0.0
        for idx in range(16):
            sc = organ.local_snr.score_leaf(leaf_pos[idx], leaf_neg[idx])
            # Reject high-variance decoys whose action variance << within-patch variance
            if sc["local_snr"] >= 0.35 and sc["excess_ratio"] > best_f:
                best_f = sc["excess_ratio"]
                best_disp = math.sqrt(max(0.0, sc["d_H"]))
                best_nfloor = math.sqrt(max(0.0, sc["within_var"] / n_trials))
        return {"active_disp": best_disp, "noise_floor": best_nfloor, "local_snr": best_f}

    cal_res = organ.macro_cal.calibrate(_probe_macro_k)
    k_sel = cal_res["selected_k"] if cal_res["controllable"] else 1
    organ.selected_k = k_sel

    topo_res = {"certified_leaves": [], "saccade_frozen": False}
    dyn_res = {"grown": False}
    if cal_res["controllable"]:
        # Paired discovery (24 anchors -> 48 pairs) & fresh validation (40 anchors -> 80 pairs)
        # H=8 macro-step d_H(Y) probes (zero GT; decoys remain strictly action-independent!)
        disc_pairs, val_pairs = [], []
        for idx_p in range(64):
            f0 = world.reset()
            st, sm = world.clone_state()
            fp = world.step(+1.0, k_repeat=8 * k_sel)
            world.set_state(st, sm)
            fn = world.step(-1.0, k_repeat=8 * k_sel)
            target_list = disc_pairs if idx_p < 24 else val_pairs
            target_list.append((f0, fp, 1))
            target_list.append((f0, fn, 0))
        topo_res = organ.discover_active_topology(
            disc_pairs, val_pairs, price_bits=8.5, ripr_min_bits=0.05, freeze_saccade=True
        )
        if topo_res["certified_leaves"]:
            trajs = []
            for _ in range(30):
                f0 = world.reset()
                frs = [f0]
                acts = []
                for _t in range(9):
                    u_t = float(action_rng.choice([-1.0, 0.0, 1.0])) if _t % 2 == 0 else acts[-1]
                    acts.append(u_t)
                    frs.append(world.step(u_t, k_repeat=k_sel))
                trajs.append((frs, acts))
            dyn_res = organ.grow_int4_dynamics(trajs, eps_endpoint=1.5, ridge=0.015)

    cert_leaves = set(topo_res["certified_leaves"])
    occam_decoy_admitted = len(cert_leaves & decoy_leaf_ids) > 0
    occam_grown_bits = organ.used_bits - res_bits

    # --- 4. Held-Out H=8 Multi-Step Rollout Evaluation (8 episodes per seed) ---
    eval_k = k_sel if cal_res["controllable"] else 4
    H_eval = 8
    scene_mask = np.ones((64, 64), dtype=bool)
    scene_mask[0:8, 0:8] = False
    scene_mask[0:8, 56:64] = False

    base_scene_mses, occam_scene_mses = [], []
    base_active_mses, occam_active_mses = [], []
    for _ in range(8):
        f_prev = world.reset()
        u_init = float(action_rng.choice([-1.0, 1.0]))
        f_cur = world.step(u_init, k_repeat=eval_k)
        # Smoothly sustained / switching action plan over H=8 macro-steps
        u0 = float(action_rng.choice([-1.0, 1.0]))
        u1 = -u0 if action_rng.random() < 0.4 else u0
        fut_u = [u0] * 4 + [u1] * (H_eval - 4)
        gt_clean_frames = []
        for u in fut_u:
            world.step(u, k_repeat=eval_k)
            gt_clean_frames.append(world.render(include_decoys=False, include_noise=False).astype(np.float64))

        preds_occam = organ.rollout_predict(f_prev, f_cur, fut_u, prev_action=u_init)
        pred_base = f_cur.astype(np.float64)
        # Evaluate H=8 terminal & full rollout MSE on controllable scene & active region
        mse_b_sc = float(np.mean([np.mean((pred_base[scene_mask] - gt[scene_mask]) ** 2) for gt in gt_clean_frames]))
        mse_o_sc = float(np.mean([np.mean((po[scene_mask] - gt[scene_mask]) ** 2) for po, gt in zip(preds_occam, gt_clean_frames)]))
        base_scene_mses.append(mse_b_sc)
        occam_scene_mses.append(mse_o_sc)
        if np.any(organ.active_mask):
            am = organ.active_mask & scene_mask
            mse_b_ac = float(np.mean([np.mean((pred_base[am] - gt[am]) ** 2) for gt in gt_clean_frames]))
            mse_o_ac = float(np.mean([np.mean((po[am] - gt[am]) ** 2) for po, gt in zip(preds_occam, gt_clean_frames)]))
            base_active_mses.append(mse_b_ac)
            occam_active_mses.append(mse_o_ac)

    return {
        "seed": seed,
        "actions_connected": actions_connected,
        "base_1step_woke": base_1step_woke,
        "base_1step_bits": base_1step_bits,
        "base_1step_dH": base_1step_score["d_H"],
        "base_1step_snr": base_1step_score["local_snr"],
        "naive_var_decoy_admitted": naive_var_decoy_admitted,
        "occam_controllable": bool(cal_res["controllable"]),
        "occam_selected_k": cal_res["selected_k"],
        "occam_certified_leaves": len(cert_leaves),
        "occam_saccade_frozen": bool(topo_res.get("saccade_frozen", False)),
        "occam_dyn_grown": bool(dyn_res.get("grown", False)),
        "occam_grown_bits": int(occam_grown_bits),
        "occam_total_bits": int(organ.used_bits),
        "occam_decoy_admitted": occam_decoy_admitted,
        "occam_residual_intact": bool(dyn_res.get("residual_intact", True)),
        "base_H8_scene_mse": float(np.mean(base_scene_mses)),
        "occam_H8_scene_mse": float(np.mean(occam_scene_mses)),
        "base_H8_active_mse": float(np.mean(base_active_mses)) if base_active_mses else 0.0,
        "occam_H8_active_mse": float(np.mean(occam_active_mses)) if occam_active_mses else 0.0,
        "scene_mse_ratio": float(np.mean(base_scene_mses) / max(1e-9, np.mean(occam_scene_mses))),
    }


def run_test_b_small_scene_awakening():
    seeds = list(range(4000, 4024))
    rows = [_evaluate_small_scene_seed(s, actions_connected=True, add_residual=True) for s in seeds]
    base_growth_cnt = sum(1 for r in rows if r["base_1step_woke"])
    naive_decoy_cnt = sum(1 for r in rows if r["naive_var_decoy_admitted"])
    occam_growth_cnt = sum(1 for r in rows if r["occam_grown_bits"] > 0 and r["occam_dyn_grown"])
    occam_decoy_cnt = sum(1 for r in rows if r["occam_decoy_admitted"])
    occam_res_ok = sum(1 for r in rows if r["occam_residual_intact"])
    wins = sum(1 for r in rows if r["occam_H8_scene_mse"] < r["base_H8_scene_mse"])
    mean_base_mse = float(np.mean([r["base_H8_scene_mse"] for r in rows]))
    mean_occam_mse = float(np.mean([r["occam_H8_scene_mse"] for r in rows]))
    overall_ratio = mean_base_mse / max(1e-9, mean_occam_mse)
    k_hist = {}
    for r in rows:
        k_hist[str(r["occam_selected_k"])] = k_hist.get(str(r["occam_selected_k"]), 0) + 1
    assert base_growth_cnt == 0, f"Baseline should stay dormant, woke on {base_growth_cnt}/24"
    assert naive_decoy_cnt == 24
    assert occam_growth_cnt == 24, f"OCCAM v3 grew on {occam_growth_cnt}/24"
    assert occam_decoy_cnt == 0, f"OCCAM v3 admitted decoy on {occam_decoy_cnt}/24!"
    assert occam_res_ok == 24
    assert wins == 24, f"Expected 24/24 wins, got {wins}/24"
    assert overall_ratio >= 5.0, f"Expected >= 5x MSE reduction, got {overall_ratio:.2f}x"
    return {
        "n_seeds": len(seeds),
        "seed_range": "4000..4023",
        "baseline_1step_growth_rate": round(base_growth_cnt / len(seeds), 4),
        "baseline_1step_mean_bits": float(np.mean([r["base_1step_bits"] for r in rows])),
        "baseline_1step_mean_H8_scene_mse": round(mean_base_mse, 4),
        "naive_var_decoy_admission_rate": round(naive_decoy_cnt / len(seeds), 4),
        "occam_v3_growth_rate": round(occam_growth_cnt / len(seeds), 4),
        "occam_v3_mean_grown_bits": round(float(np.mean([r["occam_grown_bits"] for r in rows])), 2),
        "occam_v3_mean_certified_leaves": round(float(np.mean([r["occam_certified_leaves"] for r in rows])), 2),
        "occam_v3_saccade_frozen_rate": round(sum(1 for r in rows if r["occam_saccade_frozen"]) / len(seeds), 4),
        "occam_v3_residual_intact_rate": round(occam_res_ok / len(seeds), 4),
        "occam_v3_decoy_admission_rate": round(occam_decoy_cnt / len(seeds), 4),
        "occam_v3_selected_k_histogram": k_hist,
        "occam_v3_mean_H8_scene_mse": round(mean_occam_mse, 4),
        "occam_v3_mean_H8_active_mse": round(float(np.mean([r["occam_H8_active_mse"] for r in rows])), 4),
        "baseline_mean_H8_active_mse": round(float(np.mean([r["base_H8_active_mse"] for r in rows])), 4),
        "H8_mse_reduction_factor": round(overall_ratio, 3),
        "H8_seed_wins": f"{wins}/{len(seeds)}",
        "min_seed_reduction_factor": round(float(min(r["scene_mse_ratio"] for r in rows)), 3),
    }


# =============================================================================
# TEST C: Online MAD Self-Calibration vs h1/F3 Fixed Threshold Across Jitter
# =============================================================================


def _render_dock_frame(dx_wu, dy_wu, grid_xy):
    """Anti-aliased 48x48x3 uint8 dock crop calibrated to h1/F3 pixel-L1 geometry."""
    xx, yy = grid_xy
    # Calibrated to h1/F3 Push-T scale: 0.04 w.u. ~ 300 L1, 0.16 w.u. ~ 1,100 L1
    cx = 24.0 + 0.42 * dx_wu
    cy = 24.0 + 0.42 * dy_wu
    dist = np.hypot(xx - cx, yy - cy)
    cov = np.clip(7.5 - dist, 0.0, 1.0)
    base = 28.0 + 210.0 * cov
    rgb = np.stack([base, base * 0.85, base * 0.70], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _l1_img(a, b):
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).sum())


def run_test_c_online_mad_vs_fixed():
    yy, xx = np.mgrid[0:48, 0:48]
    grid_xy = (xx.astype(np.float64), yy.astype(np.float64))
    anchor_clean = _render_dock_frame(0.0, 0.0, grid_xy)

    jitter_grid = (0.0, 0.02, 0.04, 0.08, 0.16)
    n_seeds = 24
    n_steps = 80
    tau_fixed = 300.0
    reentry_k = 8

    per_jitter = []
    for jw in jitter_grid:
        fixed_clean_ok = 0
        mad_clean_ok = 0
        fixed_clean_probes = 0
        mad_clean_probes = 0
        total_probe_opps = 0
        mad_grazing_tp = 0
        mad_grazing_tot = 0
        fixed_grazing_tp = 0
        mad_reopen_ok = 0
        clean_l1_vals = []
        grazing_l1_vals = []

        for s_idx in range(n_seeds):
            rng = np.random.default_rng(42000 + int(round(jw * 1000)) * 100 + s_idx)
            # 1. Clean R1 stream at floor_jitter = jw
            fix_run = 0
            mad_gate = OnlineMADPremiseGate(
                Layer2AdaptiveConfig(mad_window=32, mad_z=4.2, mad_min_sigma=25.0, reentry_passes=reentry_k, mad_warmup=8)
            )
            seed_fix_probes = 0
            seed_mad_probes = 0
            for t in range(n_steps):
                dx = float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0
                dy = float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0
                end_img = _render_dock_frame(dx, dy, grid_xy)
                l1 = _l1_img(anchor_clean, end_img)
                if t >= 8:
                    clean_l1_vals.append(l1)
                fix_run = min(reentry_k, fix_run + 1) if l1 <= tau_fixed else 0
                st_m = mad_gate.update(l1, phys_ok=True)
                # Every 4th step after warmup is a probe opportunity
                if t >= 16 and (t % 4 == 0):
                    total_probe_opps += 1
                    if fix_run >= reentry_k:
                        seed_fix_probes += 1
                        fixed_clean_probes += 1
                    if st_m["permitted"]:
                        seed_mad_probes += 1
                        mad_clean_probes += 1
            if seed_fix_probes > 0:
                fixed_clean_ok += 1
            if seed_mad_probes > 0:
                mad_clean_ok += 1

            # 2. Real Grazing Obstruction R2 episodes (same learned MAD baseline + grazing hits)
            for _ in range(12):
                angle = float(rng.uniform(0.0, 2.0 * math.pi))
                mag = float(rng.uniform(0.80, 1.25))
                dx = mag * math.cos(angle) + (float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0)
                dy = mag * math.sin(angle) + (float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0)
                l1_g = _l1_img(anchor_clean, _render_dock_frame(dx, dy, grid_xy))
                grazing_l1_vals.append(l1_g)
                mad_grazing_tot += 1
                if l1_g > mad_gate.threshold():
                    mad_grazing_tp += 1
                if l1_g > tau_fixed:
                    fixed_grazing_tp += 1

            # 3. Transient outage R4 -> verify reentry.py 8-pass reopening after outage clears
            mad_r4 = OnlineMADPremiseGate(
                Layer2AdaptiveConfig(mad_window=32, mad_z=4.2, mad_min_sigma=25.0, reentry_passes=reentry_k, mad_warmup=8)
            )
            for t in range(40):
                if 12 <= t < 20:
                    # Outage phase: real grazing obstruction
                    l1_t = _l1_img(anchor_clean, _render_dock_frame(0.85, 0.0, grid_xy))
                    mad_r4.update(l1_t, phys_ok=False)
                else:
                    dx = float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0
                    dy = float(rng.normal(0.0, jw)) if jw > 0.0 else 0.0
                    l1_t = _l1_img(anchor_clean, _render_dock_frame(dx, dy, grid_xy))
                    mad_r4.update(l1_t, phys_ok=True)
            if mad_r4.is_permitted() and mad_r4.reopen_count >= 2:
                mad_reopen_ok += 1

        fix_tp_rate = fixed_clean_probes / max(1, total_probe_opps)
        mad_tp_rate = mad_clean_probes / max(1, total_probe_opps)
        mad_rec = mad_grazing_tp / max(1, mad_grazing_tot)
        per_jitter.append(
            {
                "floor_jitter_wu": jw,
                "mean_clean_end_l1": round(float(np.mean(clean_l1_vals)), 2),
                "mean_grazing_end_l1": round(float(np.mean(grazing_l1_vals)), 2),
                "fixed_tau300_seeds_active": f"{fixed_clean_ok}/{n_seeds}",
                "fixed_tau300_probe_throughput": round(fix_tp_rate, 4),
                "online_mad_seeds_active": f"{mad_clean_ok}/{n_seeds}",
                "online_mad_probe_throughput": round(mad_tp_rate, 4),
                "online_mad_grazing_recall": round(mad_rec, 4),
                "fixed_tau300_grazing_recall": round(fixed_grazing_tp / max(1, mad_grazing_tot), 4),
                "online_mad_reentry8_recovery": f"{mad_reopen_ok}/{n_seeds}",
            }
        )
        assert mad_tp_rate >= 0.90, f"Online MAD throughput too low at jw={jw}: {mad_tp_rate}"
        assert mad_rec >= 0.95, f"Online MAD grazing recall too low at jw={jw}: {mad_rec}"

    # Verify fixed h1/F3 collapses at >= 0.04 (specifically 0/24 at 0.08, 0.16!)
    row_008 = next(r for r in per_jitter if r["floor_jitter_wu"] == 0.08)
    row_016 = next(r for r in per_jitter if r["floor_jitter_wu"] == 0.16)
    assert row_008["fixed_tau300_probe_throughput"] == 0.0
    assert row_016["fixed_tau300_probe_throughput"] == 0.0
    return {
        "n_seeds_per_jitter": n_seeds,
        "fixed_tau_close": tau_fixed,
        "reentry_passes": reentry_k,
        "per_jitter_results": per_jitter,
        "min_online_mad_throughput": min(r["online_mad_probe_throughput"] for r in per_jitter),
        "min_online_mad_grazing_recall": min(r["online_mad_grazing_recall"] for r in per_jitter),
    }


# =============================================================================
# TEST D: Codex LOCAL_PRICE.md (<=32B 8-Price) + QUIET_GRID.md Edit vs Policy
# =============================================================================


def _simulate_carrier_streams(seed, n_layouts, reqs_per_layout, p_open, miss_age_dist):
    """Generate realistic dispute/miss carrier tape with exact Codex fee quanta (1588*P / 1844*P)."""
    rng = random.Random(seed)
    P = 48
    streams = []
    for _ in range(n_layouts):
        opens_arr = [0] * reqs_per_layout
        miss_arr = [0] * reqs_per_layout
        fee_arr = [0] * reqs_per_layout
        t = rng.randint(4, 14)
        while t < reqs_per_layout - 2:
            opens_arr[t] = 1
            fee_arr[t] = (1844 if rng.random() < 0.5 else 1588) * P
            # Schedule misses relative to this dispute according to carrier's delay regime
            next_t = t + rng.randint(max(6, int(1.0 / p_open) - 4), int(1.0 / p_open) + 8)
            if rng.random() < miss_age_dist["p_any_miss"]:
                n_m = rng.choices([1, 2], weights=[0.75, 0.25])[0]
                age = rng.randint(miss_age_dist["min_age"], miss_age_dist["max_age"])
                for _m in range(n_m):
                    if t + age < min(next_t, reqs_per_layout):
                        miss_arr[t + age] = 1
                    age += rng.randint(1, max(2, miss_age_dist["gap"]))
            t = next_t
        streams.append(
            [(bool(opens_arr[i]), miss_arr[i], fee_arr[i]) for i in range(reqs_per_layout)]
        )
    return streams


def run_test_d_local_price_and_quiet_grid():
    # --- Part D1: Codex LOCAL_PRICE.md 8-Price Width Tracker (<= 32 bytes) ---
    trk_192 = EightPriceWidthTracker(n_slots=192 * 128)
    trk_384 = EightPriceWidthTracker(n_slots=384 * 128)
    assert trk_192.state_bytes == 31 and trk_384.state_bytes == 32
    assert trk_192.state_bytes <= 32 and trk_384.state_bytes <= 32

    # Exact grouping witness from LOCAL_PRICE.md / price_width.py (r=3, k=2 -> [4, 7])
    def _run_grouping_witness(separate):
        trk = EightPriceWidthTracker(n_slots=1024)
        st = trk.initial_state()
        for lay in range(8):
            for t in range(128):
                op = (t == 8)
                ms = int((lay == 0 and t == 11) or (lay == (1 if separate else 0) and t == 12))
                fee = 1844 * 48 if op else 0
                st = trk.update(st, op, ms, fee, t == 0)
        return trk.read(st)

    w_tog = _run_grouping_witness(False)
    w_sep = _run_grouping_witness(True)
    # Fixed price q=2 (index 1) has paid[1]==0 and identical bound 4 on both; 8-price distinguishes [4, 7]!
    assert w_tog[2][1] == 0 and w_sep[2][1] == 0
    assert w_tog[5][1] == w_sep[5][1] == 4
    assert (w_tog[3], w_sep[3]) == (4, 7)

    # Four shifting intervention carriers (source optimal ~2, shifted carriers optimal ~8, 16, 32)
    carriers = [
        ("source_original_q2", 44100, 0.055, {"p_any_miss": 0.42, "min_age": 0, "max_age": 3, "gap": 2}),
        ("shifted_revised_q8", 44200, 0.048, {"p_any_miss": 0.24, "min_age": 2, "max_age": 12, "gap": 5}),
        ("shifted_revised_q16", 44300, 0.044, {"p_any_miss": 0.19, "min_age": 4, "max_age": 20, "gap": 8}),
        ("shifted_sparse_q32", 44400, 0.040, {"p_any_miss": 0.16, "min_age": 7, "max_age": 28, "gap": 10}),
    ]
    carrier_results = []
    for name, cseed, p_open, mdist in carriers:
        streams = _simulate_carrier_streams(cseed, 192, 128, p_open, mdist)
        st = trk_192.initial_state()
        bank = [SinglePriceMeter(q) for q in trk_192.price_menu]
        groups = []
        tot_fee = 0
        for s in streams:
            cur_g = None
            age = 0
            for t_i, (op, ms, fee) in enumerate(s):
                st = trk_192.update(st, op, ms, fee, t_i == 0)
                tot_fee += fee
                for mtr in bank:
                    mtr.read(op, ms)
                if op:
                    cur_g = [0]
                    groups.append(cur_g)
                    age = 0
                if cur_g is not None:
                    if ms:
                        cur_g.append(age)
                    age += 1
            for mtr in bank:
                mtr.end_layout()
        fee_r, elig_r, paid_r, bound_8, pick_q, curve = trk_192.read(st)
        assert fee_r == tot_fee and paid_r == [m.paid for m in bank]
        k_need = (fee_r + trk_192.q_den - 1) // trk_192.q_den
        exact_len = EightPriceWidthTracker.exact_min_length(groups, k_need)
        relaxed, best_slope, _span = EightPriceWidthTracker.fractional_envelope(groups, k_need)
        fixed_p2 = bank[1].lower(k_need)
        assert bound_8 <= relaxed <= exact_len and 2 * bound_8 >= relaxed
        ret_8 = bound_8 / exact_len
        ret_fix = fixed_p2 / exact_len
        assert ret_8 >= 0.90, f"8-price retention < 90% on {name}: {ret_8:.4f}"
        carrier_results.append(
            {
                "carrier": name,
                "state_bytes": len(st),
                "disputes": len(groups),
                "recoveries_needed_k": k_need,
                "exact_integer_length": exact_len,
                "fractional_length": round(float(relaxed), 3),
                "fixed_price2_bound": fixed_p2,
                "fixed_price2_retained": round(ret_fix, 4),
                "eight_price_bound": bound_8,
                "eight_price_selected_q": pick_q,
                "eight_price_retained": round(ret_8, 4),
            }
        )
    # Confirm fixed price 2 collapses (< 50%) on shifted carriers while 8-price stays >= 90%
    assert min(r["fixed_price2_retained"] for r in carrier_results[1:]) < 0.50

    # --- Part D2: Codex QUIET_GRID.md Separate Memory-Edit vs Policy Evaluation ---
    # 192 paired layouts: overfit candidate split bit has WORSE conditional variance
    # (negative exact savings ~ -1400) yet happens to yield LOWER policy error on one draw!
    rng_q = np.random.default_rng(43800)
    n_lay = 192
    n_rem = rng_q.integers(40, 121, size=n_lay).astype(np.float64)
    true_rate = 0.78
    base_mean = n_rem * true_rate
    noise_pair = rng_q.normal(0.0, 11.0, size=n_lay)
    true_diff_i = rng_q.normal(0.71, 0.35, size=n_lay)  # exact paired diff ~ +136
    y_pos = base_mean + noise_pair + 0.5 * true_diff_i
    y_neg = base_mean + noise_pair - 0.5 * true_diff_i
    f_base = base_mean.copy()
    # Overfit 1-bit split shifts ~18/192 layouts by spurious bias +14.5, inflating variance!
    split_mask = np.zeros(n_lay, dtype=bool)
    split_mask[rng_q.choice(n_lay, size=18, replace=False)] = True
    g_split = f_base + np.where(split_mask, 14.5, -0.4)

    # Find a single realized random 1-path sign draw matching QUIET_GRID.md phenomenon:
    # policy estimate of rejected split is MORE accurate than frozen, yet edit savings < 0!
    chosen_draw = None
    true_total_diff = float(np.sum(true_diff_i))
    for draw_seed in range(500):
        drng = np.random.default_rng(80370 + draw_seed)
        signs = drng.choice([-1, 1], size=n_lay)
        y_obs = np.where(signs > 0, y_pos, y_neg)
        recs = [
            (int(signs[i]), float(y_obs[i]), float(f_base[i]), float(g_split[i]))
            for i in range(n_lay)
        ]
        ev = MemoryEditVsPolicyEvaluator.evaluate_one_path(recs)
        err_frz = abs(ev["policy_est_frozen"] - true_total_diff)
        err_spl = abs(ev["policy_est_split"] - true_total_diff)
        if err_spl < 0.25 * err_frz and err_frz > 30.0 and not ev["memory_edit_admitted"]:
            # Verify exact QUIET_GRID.md algebraic identities on every layout!
            exact_var_frz = 0.0
            exact_var_spl = 0.0
            scale_sq_sum = 0.0
            for i in range(n_lay):
                d_i = float(true_diff_i[i])
                res_f = float(y_pos[i] + y_neg[i] - 2.0 * f_base[i])
                res_g = float(y_pos[i] + y_neg[i] - 2.0 * g_split[i])
                pred_f = 2.0 * signs[i] * (y_obs[i] - f_base[i])
                assert abs((pred_f - d_i) - signs[i] * res_f) < 1e-9
                saving_i = res_f ** 2 - res_g ** 2
                gain_i = 4.0 * ((y_obs[i] - f_base[i]) ** 2 - (y_obs[i] - g_split[i]) ** 2)
                scale_i = 4.0 * (g_split[i] - f_base[i]) * d_i
                assert abs((gain_i - saving_i) - signs[i] * scale_i) < 1e-7
                exact_var_frz += res_f ** 2
                exact_var_spl += res_g ** 2
                scale_sq_sum += scale_i ** 2
            chosen_draw = {
                "draw_seed": draw_seed,
                "true_paired_diff": round(true_total_diff, 3),
                "policy_est_frozen": round(ev["policy_est_frozen"], 3),
                "policy_abs_err_frozen": round(err_frz, 3),
                "policy_est_split": round(ev["policy_est_split"], 3),
                "policy_abs_err_split": round(err_spl, 3),
                "split_looks_more_accurate_on_policy": True,
                "cond_var_frozen": round(exact_var_frz, 3),
                "cond_var_split": round(exact_var_spl, 3),
                "one_path_edit_savings": round(ev["memory_edit_est_savings"], 3),
                "exact_paired_edit_savings": round(exact_var_frz - exact_var_spl, 3),
                "edit_savings_dispersion_sd": round(math.sqrt(scale_sq_sum), 3),
                "edit_z_score": round(ev["memory_edit_est_savings"] / max(1e-9, math.sqrt(scale_sq_sum)), 2),
                "memory_edit_admitted": ev["memory_edit_admitted"],
            }
            break
    assert chosen_draw is not None and not chosen_draw["memory_edit_admitted"]
    assert chosen_draw["one_path_edit_savings"] < 0.0 and chosen_draw["exact_paired_edit_savings"] < 0.0
    return {
        "local_price_packed_bytes_192_layouts": trk_192.state_bytes,
        "local_price_packed_bytes_384_layouts": trk_384.state_bytes,
        "grouping_witness_together_vs_separate": [w_tog[3], w_sep[3]],
        "grouping_witness_fixed_price2_blind": [w_tog[5][1], w_sep[5][1]],
        "carrier_sweep": carrier_results,
        "min_eight_price_retention": min(r["eight_price_retained"] for r in carrier_results),
        "min_fixed_price2_retention": min(r["fixed_price2_retained"] for r in carrier_results),
        "quiet_grid_separation": chosen_draw,
    }


# =============================================================================
# TEST E: 3 Mandatory Honest Failures (failures.json)
# =============================================================================


def _run_f1_macro_aliasing():
    """F1: Macro-step k=4 aliases a fast harmonic oscillator near omega*k*dt ~ pi."""
    dt = 0.015
    k_macro = 4
    omega_nyq = math.pi / (k_macro * dt)
    phi_grid = (0.15, 0.35, 0.60, 0.85, 1.00, 1.15)

    def _sim_osc(omega, u_seq, x0, v0):
        x, v = float(x0), float(v0)
        xs = [x]
        zeta = 0.03
        for u in u_seq:
            def _f(xx, vv, uu):
                return vv, uu - 2.0 * zeta * omega * vv - (omega * omega) * xx
            dx1, dv1 = _f(x, v, u)
            dx2, dv2 = _f(x + 0.5 * dt * dx1, v + 0.5 * dt * dv1, u)
            dx3, dv3 = _f(x + 0.5 * dt * dx2, v + 0.5 * dt * dv2, u)
            dx4, dv4 = _f(x + dt * dx3, v + dt * dv3, u)
            x += (dt / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
            v += (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
            xs.append(x)
        return xs

    sweep = []
    for phi in phi_grid:
        omega = phi * omega_nyq
        rng = np.random.default_rng(45000 + int(round(phi * 100)))
        # Collect training data for k=1 and k=4 from identical physical trajectories
        X1, Y1, X4, Y4 = [], [], [], []
        for _ in range(30):
            x0, v0 = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
            u_macro = rng.choice([-1.0, 0.0, 1.0], size=12)
            u_phys = np.repeat(u_macro, k_macro)
            xs = _sim_osc(omega, u_phys, x0, v0)
            for t in range(1, len(xs) - 1):
                vx = xs[t] - xs[t - 1]
                nvx = xs[t + 1] - xs[t]
                X1.append([xs[t], vx, float(u_phys[t])])
                Y1.append([nvx - vx])
            xs_m = xs[::k_macro]
            for t in range(1, len(xs_m) - 1):
                vx = xs_m[t] - xs_m[t - 1]
                nvx = xs_m[t + 1] - xs_m[t]
                X4.append([xs_m[t], vx, float(u_macro[t])])
                Y4.append([nvx - vx])
        dyn1 = Int4QuantizedDynamics.fit_ridge(X1, Y1, ridge=1e-4)
        dyn4 = Int4QuantizedDynamics.fit_ridge(X4, Y4, ridge=1e-4)

        # Evaluate matched physical horizon (H_phys = 16 steps = 4 macro-steps) on 24 episodes
        err1, err4 = [], []
        for _ in range(24):
            x0, v0 = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
            u_m = rng.choice([-1.0, 1.0], size=6)
            u_p = np.repeat(u_m, k_macro)
            xs = _sim_osc(omega, u_p, x0, v0)
            # Rollout k=1 starting at t_phys = 4 (has xs[3], xs[4]) through t_phys = 20
            x_c, v_c = xs[4], xs[4] - xs[3]
            p1 = []
            for t in range(4, 20):
                acc = float(dyn1.step_delta([x_c, v_c, float(u_p[t])])[0])
                v_c += acc
                x_c += v_c
                if (t + 1) % k_macro == 0:
                    p1.append(x_c)
            # Rollout k=4 starting at m = 1 (has xs[0], xs[4]) through m = 5 (t_phys = 20)
            x_m, v_m = xs[4], xs[4] - xs[0]
            p4 = []
            for m in range(1, 5):
                acc = float(dyn4.step_delta([x_m, v_m, float(u_m[m])])[0])
                v_m += acc
                x_m += v_m
                p4.append(x_m)
            gt_m = [xs[8], xs[12], xs[16], xs[20]]
            err1.append(float(np.mean([(a - b) ** 2 for a, b in zip(p1, gt_m)])))
            err4.append(float(np.mean([(a - b) ** 2 for a, b in zip(p4, gt_m)])))
        m1, m4 = float(np.mean(err1)), float(np.mean(err4))
        sweep.append(
            {
                "omega_k_dt_over_pi": phi,
                "omega_rad_s": round(omega, 3),
                "k1_rollout_mse": round(m1, 6),
                "k4_rollout_mse": round(m4, 6),
                "k4_over_k1_degradation": round(m4 / max(1e-9, m1), 3),
            }
        )
    nyq_row = next(r for r in sweep if r["omega_k_dt_over_pi"] == 1.00)
    assert nyq_row["k4_over_k1_degradation"] >= 5.0
    return {
        "failure_id": "F1_macro_step_aliasing_fast_oscillation",
        "nyquist_boundary_formula": "omega_nyq(k) = pi / (k * dt)",
        "dt": dt,
        "k_macro": k_macro,
        "omega_nyquist_rad_s": round(omega_nyq, 4),
        "sweep": sweep,
        "nyquist_degradation_ratio": nyq_row["k4_over_k1_degradation"],
    }


def _run_f2_mad_drift_contamination():
    """F2: Slow monotonic obstacle drift inside MAD window drags baseline & delays detection."""
    drift_rates = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
    tau_fixed = 300.0
    base_clean = 140.0
    n_drift_steps = 250
    sweep = []
    for r_drift in drift_rates:
        rng = np.random.default_rng(46000 + int(r_drift))
        gate = OnlineMADPremiseGate(
            Layer2AdaptiveConfig(mad_window=32, mad_z=4.8, mad_min_sigma=25.0, reentry_passes=8, mad_warmup=16)
        )
        # 24 clean warmup deliveries
        for _ in range(24):
            val = max(0.0, base_clean + float(rng.normal(0.0, 22.0)))
            gate.update(val, phys_ok=True)
        mad_det_step = None
        fix_det_step = None
        mad_det_intrusion = None
        fix_det_intrusion = None
        max_undetected = 0.0
        for step in range(1, n_drift_steps + 1):
            intrusion = r_drift * step
            obs = max(0.0, base_clean + intrusion + float(rng.normal(0.0, 22.0)))
            st = gate.update(obs, phys_ok=True)
            if fix_det_step is None and obs > tau_fixed:
                fix_det_step = step
                fix_det_intrusion = round(intrusion, 2)
            if mad_det_step is None:
                if not st["accepted"]:
                    mad_det_step = step
                    mad_det_intrusion = round(intrusion, 2)
                else:
                    max_undetected = max(max_undetected, intrusion)
        sweep.append(
            {
                "drift_rate_l1_per_step": r_drift,
                "fixed_tau300_detect_step": fix_det_step,
                "fixed_tau300_intrusion_at_detect": fix_det_intrusion,
                "online_mad_detected": mad_det_step is not None,
                "online_mad_detect_step": mad_det_step,
                "online_mad_intrusion_at_detect": mad_det_intrusion,
                "online_mad_max_undetected_intrusion_l1": round(max_undetected, 2),
                "online_mad_final_threshold_l1": round(gate.threshold(), 2),
            }
        )
    slow_row = next(r for r in sweep if r["drift_rate_l1_per_step"] == 5.0)
    fast_row = next(r for r in sweep if r["drift_rate_l1_per_step"] == 320.0)
    assert (not slow_row["online_mad_detected"]) and slow_row["online_mad_max_undetected_intrusion_l1"] >= 1000.0
    assert fast_row["online_mad_detected"] and fast_row["online_mad_detect_step"] <= 2
    blind_rates = [r["drift_rate_l1_per_step"] for r in sweep if not r["online_mad_detected"]]
    return {
        "failure_id": "F2_mad_blindness_under_gradual_drift_contamination",
        "window": 32,
        "z_mad": 4.8,
        "analytical_critical_drift_rate_l1_per_step": round((4.8 * 25.0) / (32.0 / 2.0), 3),
        "fixed_clean_tau": tau_fixed,
        "blind_drift_rates_never_detected": blind_rates,
        "sweep": sweep,
    }


def _run_f3_uncontrollable_world_zero_growth():
    """F3: Uncontrollable autonomous small-pole scene (actions disconnected) keeps bits=0 (0/24)."""
    seeds = list(range(4050, 4074))
    rows = [_evaluate_small_scene_seed(s, actions_connected=False, add_residual=False) for s in seeds]
    false_wakes = sum(1 for r in rows if r["occam_controllable"])
    false_leaves = sum(r["occam_certified_leaves"] for r in rows)
    false_growth = sum(1 for r in rows if r["occam_grown_bits"] > 0 or r["occam_dyn_grown"])
    decoy_admitted = sum(1 for r in rows if r["occam_decoy_admitted"])
    assert false_growth == 0, f"Uncontrollable world had false growth on {false_growth}/24!"
    assert false_leaves == 0, f"Uncontrollable world certified {false_leaves} leaves!"
    assert decoy_admitted == 0
    return {
        "failure_id": "F3_multi_step_dY_zero_on_uncontrollable_world",
        "n_seeds": len(seeds),
        "seed_range": "4050..4073",
        "actions_connected": False,
        "false_macro_controllable_count": false_wakes,
        "false_certified_leaves_total": false_leaves,
        "false_growth_count": f"{false_growth}/{len(seeds)}",
        "false_growth_rate": 0.0,
        "decoy_admission_rate": 0.0,
        "mean_used_bits": float(np.mean([r["occam_total_bits"] for r in rows])),
        "max_used_bits": int(max(r["occam_total_bits"] for r in rows)),
        "mean_autonomous_scene_H8_mse": round(float(np.mean([r["occam_H8_scene_mse"] for r in rows])), 4),
    }


def _run_f4_low_informative_power_wall():
    """F4: Codex AVERTED.md finite-population oracle power wall at N=80, alpha=1/80."""
    sel = PowerOptimalFlagSelector(alpha=Fraction(1, 80))
    res = sel.min_informative_for_power(N=80, target_power=0.80)
    s_star = res["min_informative_s_star"]
    row_13 = next(r for r in res["sweep"] if r["informative_starts_s"] == 13)
    row_14 = next(r for r in res["sweep"] if r["informative_starts_s"] == 14)
    assert s_star == 14
    assert abs(row_13["oracle_power_pct"] - 73.2195) < 0.01
    assert abs(row_14["oracle_power_pct"] - 80.4791) < 0.01
    assert not row_13["meets_target"] and row_14["meets_target"]
    return {
        "failure_id": "F4_low_informative_cohort_power_wall",
        "population_N": 80,
        "error_allowance_alpha": "1/80",
        "target_power_pct": 80.0,
        "min_informative_starts_s_star": s_star,
        "oracle_power_at_s13_pct": row_13["oracle_power_pct"],
        "oracle_best_m_at_s13": row_13["oracle_best_m"],
        "oracle_power_at_s14_pct": row_14["oracle_power_pct"],
        "oracle_best_m_at_s14": row_14["oracle_best_m"],
        "sweep_s6_to_s18": [r for r in res["sweep"] if 6 <= r["informative_starts_s"] <= 18],
    }


# =============================================================================
# TEST F: Codex FIRST_LOSS.md Early-Handback Cap + AVERTED.md Power Selector
# =============================================================================


def run_test_f_first_loss_and_averted():
    # --- Part F1: EarlyHandbackExposureCap (Layer 2A Immutable Red-Line) ---
    # 1. Exact analytical enumeration of worst-case common-positive null (32^2 = 1024 pairs)
    exact_false_decl = 0
    for t1 in range(32):
        for t2 in range(32):
            cap = EarlyHandbackExposureCap(k_handback=3)
            for tk in (t1, t2):
                arm = cap.assign(tk)
                cap.observe_layout(arm, (2, 5, 9, 14, 21), lambda lags: len(lags) >= 2)
            if cap.declared_save:
                exact_false_decl += 1
    assert Fraction(exact_false_decl, 1024) == Fraction(49, 1024)

    # 2. 32,768 adaptive history-dependent null campaigns (non-i.i.d. adversary!)
    rng = random.Random(45001)
    n_null_camp = 32768
    null_false_decls = 0
    max_null_exposure = 0
    for _ in range(n_null_camp):
        cap = EarlyHandbackExposureCap(k_handback=3)
        prev_arm = "protected"
        for _lay in range(64):
            # Adversary adapts probability of common-positive & miss count using past arm!
            p_common = 0.85 if prev_arm == "reference" else 0.15
            is_common = rng.random() < p_common
            lags = (1, 4, 8, 13, 19, 25) if is_common else (30, 42, 55, 68, 81)
            arm = cap.assign(rng.randrange(32))
            cap.observe_layout(arm, lags, lambda ls: (1 in ls) and (4 in ls))
            prev_arm = arm
            if cap.closed:
                break
        if cap.declared_save:
            null_false_decls += 1
        if cap.total_ref_late_misses > max_null_exposure:
            max_null_exposure = cap.total_ref_late_misses
    emp_null_rate = null_false_decls / n_null_camp
    assert emp_null_rate <= float(Fraction(49, 1024)), (
        f"Adaptive non-i.i.d. null rate {emp_null_rate:.6f} exceeded 49/1024"
    )
    assert max_null_exposure <= 72

    # 3. Hard constant exposure cap check across k in {1, 2, 3} vs uncapped full-layout exposure
    k_caps = {}
    for k_val in (1, 2, 3):
        cap_k = EarlyHandbackExposureCap(k_handback=k_val)
        uncapped_ref_misses = 0
        for idx in range(200):
            arm = cap_k.assign(idx % 32)  # deterministic cycle hitting reference 7/32 times
            heavy_lags = (5, 11, 18, 26, 35, 47, 61, 79)  # 8 misses, does not trigger flag
            if not cap_k.closed and arm == "reference":
                uncapped_ref_misses += len(heavy_lags)
            cap_k.observe_layout(arm, heavy_lags, lambda ls: 99 in ls)
        assert cap_k.ref_trials == 24 and cap_k.closed
        assert cap_k.total_ref_late_misses == 24 * k_val <= cap_k.exposure_cap
        k_caps[str(k_val)] = {
            "capped_late_misses": cap_k.total_ref_late_misses,
            "exposure_cap": cap_k.exposure_cap,
            "uncapped_full_layout_misses": uncapped_ref_misses,
            "exposure_reduction_factor": round(uncapped_ref_misses / cap_k.total_ref_late_misses, 3),
        }

    # 4. True-save campaigns (512 campaigns with 16 true saves, 0 protected positives)
    n_true_camp = 512
    true_decls = 0
    max_true_exp = 0
    total_early_handbacks = 0
    for _ in range(n_true_camp):
        cap_t = EarlyHandbackExposureCap(k_handback=3)
        saved_slots = set(rng.sample(range(80), 16))
        for idx in range(80):
            arm = cap_t.assign(rng.randrange(32))
            if idx in saved_slots:
                lags = (2, 6, 11, 17, 24, 33) if arm == "reference" else ()
            else:
                lags = ()
            st = cap_t.observe_layout(arm, lags, lambda ls: (2 in ls) and (6 in ls))
            if st["handed_back_early"]:
                total_early_handbacks += 1
        if cap_t.declared_save:
            true_decls += 1
        max_true_exp = max(max_true_exp, cap_t.total_ref_late_misses)
    true_cert_rate = true_decls / n_true_camp
    assert true_cert_rate >= 0.85 and max_true_exp <= 72 and total_early_handbacks > 0

    # --- Part F2: PowerOptimalFlagSelector (Layer 2B Safe Self-Adaptive Selector) ---
    sel = PowerOptimalFlagSelector(alpha=Fraction(1, 80))
    candidates = [
        {"name": "max_sep_w1_13_c3", "separated_s": 13, "common_c": 3},
        {"name": "power_opt_w1_12_c1", "separated_s": 12, "common_c": 1},
        {"name": "coarse_w4_12_c2", "separated_s": 12, "common_c": 2},
        {"name": "coarse_w16_10_c3", "separated_s": 10, "common_c": 3},
        {"name": "coarse_w128_9_c10", "separated_s": 9, "common_c": 10},
    ]
    pick = sel.select_flag(candidates, N=80)
    assert pick["power_optimal"]["name"] == "power_opt_w1_12_c1"
    assert pick["max_separation"]["name"] == "max_sep_w1_13_c3"
    assert abs(pick["power_optimal"]["best_power_pct"] - 47.5122) < 0.01
    assert abs(pick["max_separation"]["best_power_pct"] - 41.3785) < 0.01
    power_gain_pp = round(
        pick["power_optimal"]["best_power_pct"] - pick["max_separation"]["best_power_pct"], 4
    )
    assert power_gain_pp > 6.0

    # Temporal-bin & cohort-identifier preservation (reproducing AVERTED.md 10+13=23 > 22, w16=18, w128=13!)
    src_ref = (
        [(1, 3), (5, 7), (9, 11), (13, 15)]   # 4 double-miss saves surviving w=1,16,128
        + [(65,), (81,), (97,)]               # 3 bin-16 disjoint saves surviving w=1,16
        + [(20,), (22,)]                      # 2 fine-bin saves surviving w=1 only
        + [(40,)]                             # 1 cross-cohort lag lost upon pooling
        + [() for _ in range(35)]
    )
    src_prot = [(21,), (23,), (113,), (115,), (117,), (119,)] + [() for _ in range(39)]
    tgt_ref = (
        [(50 + 2 * i, 51 + 2 * i) for i in range(9)]  # 9 double-miss saves surviving w=1,16,128
        + [(100,)]                                    # 1 bin-16 disjoint save surviving w=1,16
        + [(120,), (122,), (124,)]                    # 3 fine-bin saves surviving w=1 only
        + [() for _ in range(67)]
    )
    tgt_prot = [(121,), (123,), (125,), (40,)] + [() for _ in range(76)]
    cohorts = {"source_45": (src_ref, src_prot), "target_80": (tgt_ref, tgt_prot)}
    ctx_w1 = sel.evaluate_context_preservation(cohorts, bin_width=1)
    ctx_w16 = sel.evaluate_context_preservation(cohorts, bin_width=16)
    ctx_w128 = sel.evaluate_context_preservation(cohorts, bin_width=128)
    assert ctx_w1["by_cohort"] == {"source_45": 10, "target_80": 13}
    assert ctx_w1["stratified_forced_saves"] == 23 and ctx_w1["pooled_forced_saves"] == 22
    assert ctx_w1["context_loss_from_pooling"] == 1
    assert ctx_w16["stratified_forced_saves"] == 18 and ctx_w128["stratified_forced_saves"] == 13
    assert ctx_w1["stratified_forced_saves"] > ctx_w16["stratified_forced_saves"] > ctx_w128["stratified_forced_saves"]

    return {
        "early_handback_exact_null_bound_frac": f"{exact_false_decl}/1024",
        "early_handback_exact_null_bound_float": round(exact_false_decl / 1024, 6),
        "adaptive_non_iid_null_campaigns": n_null_camp,
        "adaptive_non_iid_false_decl_rate": round(emp_null_rate, 6),
        "adaptive_non_iid_max_exposure": max_null_exposure,
        "exposure_caps_by_k": k_caps,
        "true_save_campaigns": n_true_camp,
        "true_save_cert_rate": round(true_cert_rate, 4),
        "true_save_max_exposure": max_true_exp,
        "true_save_early_handbacks": total_early_handbacks,
        "power_optimal_pick": pick["power_optimal"],
        "max_separation_pick": pick["max_separation"],
        "power_gain_over_max_sep_pp": power_gain_pp,
        "context_preservation_w1": ctx_w1,
        "context_preservation_w16": ctx_w16,
        "context_preservation_w128": ctx_w128,
    }


def main():
    t0 = time.perf_counter()
    res_a = run_test_a_isolation_and_immutability()
    t_a = time.perf_counter() - t0
    res_b = run_test_b_small_scene_awakening()
    t_b = time.perf_counter() - t0 - t_a
    res_c = run_test_c_online_mad_vs_fixed()
    t_c = time.perf_counter() - t0 - t_a - t_b
    res_d = run_test_d_local_price_and_quiet_grid()
    t_d = time.perf_counter() - t0 - t_a - t_b - t_c
    res_f = run_test_f_first_loss_and_averted()
    t_f = time.perf_counter() - t0 - t_a - t_b - t_c - t_d
    f1 = _run_f1_macro_aliasing()
    f2 = _run_f2_mad_drift_contamination()
    f3 = _run_f3_uncontrollable_world_zero_growth()
    f4 = _run_f4_low_informative_power_wall()
    t_tot = time.perf_counter() - t0

    summary = {
        "track": "wave40-modular-occam-v3",
        "runtime_sec": round(t_tot, 3),
        "timings_sec": {
            "test_a": round(t_a, 3),
            "test_b": round(t_b, 3),
            "test_c": round(t_c, 3),
            "test_d": round(t_d, 3),
            "test_f": round(t_f, 3),
            "test_e": round(t_tot - t_a - t_b - t_c - t_d - t_f, 3),
        },
        "test_a_isolation_immutability": res_a,
        "test_b_small_scene_awakening": res_b,
        "test_c_online_mad_vs_fixed": res_c,
        "test_d_local_price_and_quiet_grid": res_d,
        "test_f_first_loss_and_averted": res_f,
        "test_e_honest_failures_summary": {
            "F1_nyquist_degradation_ratio": f1["nyquist_degradation_ratio"],
            "F2_blind_drift_rates": f2["blind_drift_rates_never_detected"],
            "F3_uncontrollable_false_growth": f3["false_growth_count"],
            "F3_uncontrollable_max_bits": f3["max_used_bits"],
            "F4_oracle_s13_power_pct": f4["oracle_power_at_s13_pct"],
            "F4_min_informative_s_star": f4["min_informative_starts_s_star"],
        },
    }
    failures = {
        "track": "wave40-modular-occam-v3",
        "F1_macro_step_aliasing_fast_oscillation": f1,
        "F2_mad_blindness_under_gradual_drift_contamination": f2,
        "F3_multi_step_dY_zero_on_uncontrollable_world": f3,
        "F4_low_informative_cohort_power_wall": f4,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    print(f"=== OCCAM-FLOW v3 Modular Verification Suite PASSED ({t_tot:.2f}s) ===")
    print(
        f"[Test A] L1 stdlib-only={res_a['axiom_core_imports']} | 2A immutable=True "
        f"| R_lag={res_a['refute_R_lag_steps']} | HandbackCap={res_a['early_handback_error_bound_frac']} (<= {res_a['early_handback_exposure_cap']})"
    )
    print(
        f"[Test B] Base 1-step growth={res_b['baseline_1step_growth_rate']*100:.1f}% (bits={res_b['baseline_1step_mean_bits']:.1f}) "
        f"| OCCAM v3 growth={res_b['occam_v3_growth_rate']*100:.1f}% (bits={res_b['occam_v3_mean_grown_bits']:.1f}) "
        f"| H=8 MSE {res_b['baseline_1step_mean_H8_scene_mse']:.2f} -> {res_b['occam_v3_mean_H8_scene_mse']:.2f} "
        f"({res_b['H8_mse_reduction_factor']:.2f}x, {res_b['H8_seed_wins']} wins) | decoy={res_b['occam_v3_decoy_admission_rate']*100:.1f}%"
    )
    print(
        f"[Test C] OnlineMAD min throughput={res_c['min_online_mad_throughput']*100:.1f}% "
        f"| min grazing recall={res_c['min_online_mad_grazing_recall']*100:.1f}%"
    )
    print(
        f"[Test D] 8-Price bytes={res_d['local_price_packed_bytes_192_layouts']}B/{res_d['local_price_packed_bytes_384_layouts']}B "
        f"| min 8-price ret={res_d['min_eight_price_retention']*100:.2f}% vs fixed_p2 min={res_d['min_fixed_price2_retention']*100:.2f}% "
        f"| QUIET_GRID edit admitted={res_d['quiet_grid_separation']['memory_edit_admitted']}"
    )
    print(
        f"[Test F] FirstLoss null={res_f['adaptive_non_iid_false_decl_rate']*100:.2f}% (bound {res_f['early_handback_exact_null_bound_frac']}, max_exp={res_f['adaptive_non_iid_max_exposure']}<=72) "
        f"| true_cert={res_f['true_save_cert_rate']*100:.1f}% "
        f"| PowerOpt {res_f['max_separation_pick']['best_power_pct']:.2f}% -> {res_f['power_optimal_pick']['best_power_pct']:.2f}% "
        f"| Context strat={res_f['context_preservation_w1']['stratified_forced_saves']} > pooled={res_f['context_preservation_w1']['pooled_forced_saves']}"
    )
    print(
        f"[Test E] F1 Nyq deg={f1['nyquist_degradation_ratio']:.2f}x "
        f"| F2 blind drifts={f2['blind_drift_rates_never_detected']} "
        f"| F3 uncontrollable false_growth={f3['false_growth_count']} (max_bits={f3['max_used_bits']}) "
        f"| F4 oracle s=13={f4['oracle_power_at_s13_pct']:.2f}% < 80% (s*={f4['min_informative_starts_s_star']})"
    )


if __name__ == "__main__":
    main()
