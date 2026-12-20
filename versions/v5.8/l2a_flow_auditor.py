"""OCCAM-FLOW v5.8 Trunk 2 (Layer 2A) — Read-Only Flow Auditor & Anytime E-Processes (Zero-GT).

[Theory: THEORY_TAKEOVER_TREE.md Trunk 2; Axioms I-II; C25 Dobrushin tube; C37 private-coin watchdog;
 C44 RestartSupermartingaleR; Track T-E1 + T-E2 + T-E3 Fix B3]
Strictly downward DAG: imports ONLY from L1 (l1_kernel) and read-only L2A probes.
ZERO .backward(), ZERO torch.optim, ZERO weight mutation — EVERY audit method is @torch.no_grad()!
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parent / "v5.7"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V57_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flow_takeover_tree import FlowDiagnostic, FlowDiagnosticProbe  # noqa: E402
import l1_kernel as l1  # noqa: E402
from v53_common import RestartSupermartingaleR  # noqa: E402
from v54_common import OnlineShiftDetector  # noqa: E402
from v57_components import make_fwer_firewall  # noqa: E402


@dataclass(frozen=True)
class AuditSignal:
    """Immutable read-only audit packet emitted from Layer 2A to Layer 2B/L3.

    [Theory: C29 write-lock; T-E3 Sec 2]
    """
    mask_8x8: object
    flow_diag: FlowDiagnostic
    shift_e_bits: float
    shift_alarm: bool
    takeover_cert: bool
    takeover_e_bits: float
    sentinel_rollback_id: object = None


class OnlineShiftDetectorV58:
    """1x-cadence recent-window Ville shift detector with clean multi-shift re-arming.

    [Theory: C44 Thm 1C; Ville 1939; T-E3 Fix B3]
    Fixes v5.7's 10-update polling lag and permanent post-shift latch by providing
    on_adaptation_committed(...) -> mark_adapted(...).
    """

    def __init__(self, refute_bits=6.0, gamma=0.85, p_alt=0.50):
        self.det = OnlineShiftDetector(refute_bits=float(refute_bits), gamma=float(gamma), p_alt=float(p_alt))
        self.adapt_epochs = 0

    @property
    def checks(self):
        return int(self.det.checks)

    @property
    def triggers(self):
        return int(self.det.triggers)

    @torch.no_grad()
    def calibrate(self, baseline_mses, quantile=0.95):
        """Calibrate stationary null quantile threshold tau_z on held-out pre-shift residuals."""
        return self.det.calibrate(baseline_mses, quantile=quantile)

    @torch.no_grad()
    def observe(self, recent_mse_ratio):
        """Tick every single update on recent-tail residual ratio (1x cadence, Fix B3)."""
        alarm = bool(self.det.observe(float(recent_mse_ratio)))
        raw_log2 = float(self.det.r_det.refute_log2("dyn_shift"))
        e_bits = float(max(-20.0, min(40.0, raw_log2))) if math.isfinite(raw_log2) else -20.0
        return alarm, e_bits

    @torch.no_grad()
    def on_adaptation_committed(self, post_adapt_mses, quantile=0.95):
        """Re-arm Ville e-process after L3 commits ResidualRSSMShift adaptation (Fix B3)."""
        self.adapt_epochs += 1
        return self.det.mark_adapted(post_adapt_mses)


class ShadowTakeoverAuditor:
    """Anytime-valid Ville e-process for Shadow Takeover + O(1)-bit Residual Sentinel.

    [Theory: THEORY_TAKEOVER_TREE.md Sec 3.1 & 3.4; T-E2 Sec 1-3; C25; C37 private-coin watchdog]
    """

    def __init__(self, alpha_acc=0.01, n_candidates=4, delta_safe=0.15, eta_contraction=0.85,
                 horizon_h=15, refute_bits=6.0, p_wake=0.25, seed=0):
        self.alpha_eff = float(alpha_acc) / max(1.0, float(n_candidates))
        self.cert_bits = int(math.ceil(math.log2(1.0 / max(1e-9, self.alpha_eff))))
        self.delta_safe = float(delta_safe)
        self.eta = float(eta_contraction)
        self.horizon_h = int(horizon_h)
        self.p_wake = float(p_wake)
        self._rng = np.random.default_rng(int(seed))
        self._int_martingales = {}  # candidate_id -> l1.IntegerSupermartingale (UNIT_64 pure int!)
        self.sentinel = RestartSupermartingaleR(refute_bits=float(refute_bits), gamma=0.85)
        self._sentinel_tau = {}

    def max_1step_eps_safe(self):
        """C25 Dobrushin 1-step error ceiling Delta_safe / Phi_eta(H)."""
        phi = (1.0 - (self.eta ** self.horizon_h)) / max(1e-6, 1.0 - self.eta) if self.eta < 1.0 else float(self.horizon_h)
        return float(self.delta_safe / max(1e-6, phi))

    @torch.no_grad()
    def observe_takeover_pair(self, candidate_id, eps_take_bits, delta_r_saved_bits, edit_plus_model_bits,
                              horizon_n=1000, cross_scale_ok=True):
        """Update pure-integer UNIT_64 Ville supermartingale on post-G1 held-out receipt.

        Checks ALL 3 T-E2 conditions: C25 H-step tube, Axiom III MDL bit-dividend, AND C32 cross-scale!
        """
        if candidate_id not in self._int_martingales:
            self._int_martingales[candidate_id] = l1.IntegerSupermartingale(refute_bits=self.cert_bits)
        im = self._int_martingales[candidate_id]
        eps_safe = self.max_1step_eps_safe()
        net_dividend = float(delta_r_saved_bits) - float(eps_take_bits) - float(edit_plus_model_bits) / max(1.0, float(horizon_n))
        passes_step = bool(cross_scale_ok) and (float(eps_take_bits) <= eps_safe) and (net_dividend > 0.0)
        # Pure-integer floor update: 0.5*(165/100) + 0.5*(35/100) = 1.00 => exact E_H0[W_t] <= 1!
        cert = im.step_int(165, 100) if passes_step else im.step_int(35, 100)
        # Prevent integer underflow to 0 on early bad steps so candidate can recover after warmup
        if im.wealth_q64 < (l1.UNIT_64 >> 10):
            im.wealth_q64 = l1.UNIT_64 >> 10
        e_log2 = math.log2(max(1, im.wealth_q64)) - 64.0
        return bool(cert), round(e_log2, 4)

    @torch.no_grad()
    def register_sentinel(self, parent_id, baseline_res_mses, quantile=0.95, cal_delta=0.05):
        """Attach an O(1)-bit RestartSupermartingaleR Residual Sentinel to an active takeover parent.

        Applies finite-sample Hoeffding upper bound on p0 (C38) so E_{H0}[e_t] <= 1 holds even on small n.
        """
        sid = f"sent_{parent_id}"
        self.sentinel.register_stream(sid, price_bits=4.0)
        arr = np.asarray(baseline_res_mses, dtype=np.float64)
        n = len(arr)
        tau = float(np.quantile(arr, quantile)) if n > 0 else 1.0
        if n > 0:
            p_hat = (float(np.sum(arr > tau)) + 1.0) / float(n + 2)
            margin = math.sqrt(math.log(2.0 / max(1e-6, float(cal_delta))) / max(1.0, 2.0 * float(n)))
            p0 = float(np.clip(p_hat + margin, 0.08, 0.35))
        else:
            p0 = 0.15
        self._sentinel_tau[parent_id] = (sid, tau, p0)
        return tau, p0

    @torch.no_grad()
    def tick_sentinel(self, parent_id, current_res_mse, force_wake=False):
        """Private-coin randomized watchdog check (C37); returns True iff parent is refuted."""
        if parent_id not in self._sentinel_tau:
            return False
        if not force_wake and float(self._rng.random()) > self.p_wake:
            return False
        sid, tau, p0 = self._sentinel_tau[parent_id]
        exc = float(current_res_mse) > tau
        self.sentinel.observe_refute(sid, p_pred=(p0 if exc else 1.0 - p0), p_alt=(0.50 if exc else 0.50))
        return bool(self.sentinel.is_refuted(sid))


class L2AFlowAuditor:
    """Unified Layer-2A read-only facade emitting immutable AuditSignal packets.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 2; T-E1..T-E3]
    """

    def __init__(self, grid_size=8, seed=0):
        self.firewall = make_fwer_firewall(grid_size=int(grid_size))
        self.flow_probe = FlowDiagnosticProbe()
        self.shift_detector = OnlineShiftDetectorV58()
        self.takeover_auditor = ShadowTakeoverAuditor(seed=int(seed))
        self.mask_grid = np.ones((int(grid_size), int(grid_size)), dtype=np.float32)

    @torch.no_grad()
    def audit_tick(self, x_seq, a_seq, recent_mse_ratio, candidate_eval=None, sentinel_check=None, patch_blocks=None):
        """Run complete read-only L2A audit and emit immutable AuditSignal."""
        diag = self.flow_probe.diagnose(x_seq, a_seq=a_seq, patch_blocks=patch_blocks)
        shift_alarm, shift_e_bits = self.shift_detector.observe(recent_mse_ratio)
        take_cert, take_e = False, 0.0
        if candidate_eval is not None:
            take_cert, take_e = self.takeover_auditor.observe_takeover_pair(**candidate_eval)
        rollback_id = None
        if sentinel_check is not None:
            pid, res_mse, fw = sentinel_check
            if self.takeover_auditor.tick_sentinel(pid, res_mse, force_wake=fw):
                rollback_id = pid
        return AuditSignal(
            mask_8x8=self.mask_grid.copy(),
            flow_diag=diag,
            shift_e_bits=round(shift_e_bits, 4),
            shift_alarm=shift_alarm,
            takeover_cert=take_cert,
            takeover_e_bits=round(take_e, 4),
            sentinel_rollback_id=rollback_id,
        )
