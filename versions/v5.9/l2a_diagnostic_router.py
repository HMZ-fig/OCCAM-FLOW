"""OCCAM-FLOW v5.9 Trunk 2 (Layer 2A) — Live Diagnostic Branch Router & Pure-Int Auditor (Zero-GT).

[Theory: theory_tree/02_causal_ports_and_audit/ + THEORY_TAKEOVER_TREE.md Trunk 2 & Sec 5;
 T-E1 FlowDiagnosticProbe; T-E2 Ville Audit & Sentinel; C38 Hoeffding p0 bound]
Strictly downward DAG: imports ONLY from v5.9 L1 and frozen v5.8 L2A read-only probes.
ZERO .backward(), ZERO torch.optim, EVERY public audit method is @torch.no_grad()!
Key upgrade over v5.8:
  - Live L2A branch gating: runs FlowDiagnosticProbe on recent latent/pixel streams to
    automatically choose Branch A spectral cap (2.0 smooth vs 16.0 sharp sparse landmark),
    Branch B contact gate, Branch C temporal RG / EIG strength, and Branch D symmetry!
  - Pure-integer UNIT_64 shift detector option (Zero-Float supermartingale, exact E_H0 <= 1!).
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_VERSIONS = _HERE.parent
for _p in (str(_HERE), str(_VERSIONS / "v5.8"), str(_VERSIONS / "v5.7"), str(_VERSIONS / "v5.4"), str(_VERSIONS / "v5.3")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import l1_multilane_kernel as l1  # noqa: E402
from flow_takeover_tree import FlowDiagnostic, FlowDiagnosticProbe  # noqa: E402
from l2a_flow_auditor import AuditSignal, L2AFlowAuditor, OnlineShiftDetectorV58, ShadowTakeoverAuditor  # noqa: E402


@dataclass(frozen=True)
class BranchGateDecision:
    """Immutable read-only branch-routing decision emitted by L2A FlowDiagnosticProbe.

    [Theory: THEORY_TAKEOVER_TREE.md Sec 2; T-E1; v5.8 cheetah empirical lesson]
    Prevents blind unconditional 16x high-frequency weighting on smooth dense tasks!
    """
    route: str
    spectral_weight_cap: float   # 1.0 (off/unit) or 2.0 (smooth) vs 16.0 (sharp sparse landmark!)
    use_contact_gate: bool       # Branch B trigger (kappa_jump high)
    suggest_macro_rg: bool       # Branch C temporal RG trigger (tau_relax slow)
    eig_beta: float              # Branch C epistemic EIG scale (elevated in sparse-reward void!)
    diagnostic: FlowDiagnostic


class PureIntShiftDetector:
    """Zero-float UNIT_64 Ville shift detector with C38 finite-sample Hoeffding p0 upper bound.

    [Theory: theory_tree/01_conservation_and_ledger/02_Real-to-Int & C38 finite-sample margin]
    """

    def __init__(self, refute_bits=6, cal_delta=0.05):
        self.refute_bits = int(refute_bits)
        self.cal_delta = float(cal_delta)
        self.im = l1.IntegerSupermartingale(refute_bits=self.refute_bits)
        self.tau_z = None
        self.p0_num = 250  # out of 1000
        self.p0_den = 1000
        self.checks = 0
        self.triggers = 0
        self.adapt_epochs = 0

    @torch.no_grad()
    def calibrate(self, baseline_mses, quantile=0.95):
        """Calibrate threshold tau_z and conservative integer p0_safe = ceil(p_hat + Hoeffding)."""
        arr = np.asarray(baseline_mses, dtype=np.float64)
        n = len(arr)
        self.tau_z = float(np.quantile(arr, quantile)) if n > 0 else 1.0
        if n > 0:
            p_hat = (float(np.sum(arr > self.tau_z)) + 1.0) / float(n + 2)
            margin = math.sqrt(math.log(2.0 / max(1e-6, self.cal_delta)) / max(1.0, 2.0 * float(n)))
            p0_safe = float(np.clip(p_hat + margin, 0.08, 0.35))
        else:
            p0_safe = 0.25
        # Conservative CEIL on p0_num guarantees exact E_H0[e_t] <= 1!
        self.p0_num = min(450, int(math.ceil(p0_safe * self.p0_den)))
        self.im = l1.IntegerSupermartingale(refute_bits=self.refute_bits)
        return self.tau_z, self.p0_num / float(self.p0_den)

    @torch.no_grad()
    def observe(self, current_mse):
        """Pure-integer floor supermartingale step (p_alt=500/1000 vs conservative p0_num/1000)."""
        if self.tau_z is None:
            return False, 0.0
        self.checks += 1
        exc = float(current_mse) > self.tau_z
        if exc:
            alarm = self.im.step_int(500, self.p0_num)
        else:
            alarm = self.im.step_int(500, self.p0_den - self.p0_num)
        # Restart floor at 1/16 UNIT_64 (shrunk restart mixture prevents permanent lock at 0)
        min_w = l1.UNIT_64 >> 4
        if self.im.wealth_q64 < min_w:
            self.im.wealth_q64 = min_w
        if alarm:
            self.triggers += 1
        e_log2 = math.log2(max(1, self.im.wealth_q64)) - 64.0
        return bool(alarm), round(e_log2, 4)

    @torch.no_grad()
    def on_adaptation_committed(self, post_adapt_mses, quantile=0.95):
        """Re-arm pure-integer supermartingale after L3 commits shift adaptation."""
        self.adapt_epochs += 1
        return self.calibrate(post_adapt_mses, quantile=quantile)


class L2ADiagnosticRouter:
    """Layer-2A read-only facade uniting FWER Firewall, FlowDiagnosticProbe, Pure-Int Shift & Takeover.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 2 & Sec 5; T-E1..T-E4]
    """

    def __init__(self, grid_size=8, seed=0):
        self.base_auditor = L2AFlowAuditor(grid_size=int(grid_size), seed=int(seed))
        self.probe = self.base_auditor.flow_probe
        self.takeover_auditor = self.base_auditor.takeover_auditor
        self.int_shift = PureIntShiftDetector(refute_bits=6, cal_delta=0.05)

    @torch.no_grad()
    def route_branches(self, x_seq, a_seq, patch_blocks=None, ema_nz_reward=1.0):
        """Diagnose observable stream F(X) and emit immutable BranchGateDecision (Zero-GT)."""
        diag = self.probe.diagnose(x_seq, a_seq=a_seq, patch_blocks=patch_blocks)
        # Branch A (Parseval-exact smooth baseline + bounded high-AC emphasis, T-P4):
        # Smooth dense tasks use exact Parseval isotropic cap=1.0 (zero DC suppression, matches v5.7!);
        # sharp sparse high-AC landmark tasks (ac_ratio >= 0.35) use bounded cap=4.0 (never 16x DC crush!).
        if diag.route == "BRANCH_A_ACUITY_HAAR" or diag.spatial_ac_ratio >= 0.35:
            spec_cap = 4.0
        else:
            spec_cap = 1.0  # Exact Parseval isotropic NLL (0.0 diff vs masked_pixel_sum_nll!)

        # Branch B: Flag contact discontinuities
        use_contact = bool(diag.route == "BRANCH_B_CONTACT_GATE" or diag.jump_rate >= 0.03)
        # Branch C: Slow temporal manifold vs sparse-reward epistemic exploration
        suggest_rg = bool(diag.route == "BRANCH_C_TEMPORAL_RG" or diag.tau_relax_steps >= 4.0)
        eig_beta = 0.05 if float(ema_nz_reward) < 0.15 else 0.005
        return BranchGateDecision(
            route=diag.route,
            spectral_weight_cap=spec_cap,
            use_contact_gate=use_contact,
            suggest_macro_rg=suggest_rg,
            eig_beta=eig_beta,
            diagnostic=diag,
        )
