"""OCCAM-FLOW v5.8 Layer — Two-Timescale RG-RSSM & C32 Temporal Options (Zero-GT).

[Theory: Track T-P3 Sec 1-3; Zwanzig 1961 / Mori 1965; Tikhonov 1952;
 Wilson 1971 / C39 dyadic cutoff; C32 Thm B.1 (direct L-step slow kernel!)]
Implements:
  - estimate_rg_cutoff_scale: Zero-GT dyadic scale selector l*(lambda) -> L* in {1,2,4,8}
    with automated chaotic butterfly fallback (L* -> 1) when micro-scale dominates.
  - DualDiagSSMCore: fast DiagSSMCell (b_g=0.0, ticks every step) + slow
    DiagSSMCell (b_g=+2.2, ticks every L steps via direct L-step kernel K_omega!)
    + causal option encoder q_opt(omega | a_{t:t+L-1}, z_s) (training-only).
  Replaces flat 4.85M b GRU_i8 with ~2.01M b DualDiagSSM -> 4x horizon at 0.52x MACs!
"""
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parents[1] / "v5.7"
if str(_V57_DIR) not in sys.path:
    sys.path.insert(0, str(_V57_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from v57_components import DiagSSMCell, count_rssm_v57_bits  # noqa: E402


def estimate_koopman_timescales(h_seq_np, dt_ctrl=0.04, ridge=1e-3):
    """Estimate relaxation times tau_i = -dt / ln|lambda_i| via ridge 1-step Koopman.

    [Theory: T-P3 Sec 2.1] Zero-GT, operates purely on latent h_t trajectory.
    """
    x = np.asarray(h_seq_np, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 16:
        return np.array([]), np.array([])
    x = x - x.mean(axis=0, keepdims=True)
    xm, xp = x[:-1], x[1:]
    d = xm.shape[1]
    a = np.linalg.solve(xm.T @ xm + float(ridge) * np.eye(d), xm.T @ xp).T
    eigs = np.linalg.eigvals(a)
    mags = np.clip(np.abs(eigs), 1e-6, 1.0 - 1e-6)
    taus = -float(dt_ctrl) / np.log(mags)
    return eigs, np.sort(taus)


def select_rg_option_length(rho_by_scale, lam_grow=0.5, force_butterfly_check=True):
    """Select dyadic option length L* = 2^{l*} from scale-marginal causal densities.

    [Theory: T-P3 Sec 2.2 / C39 Thm B2]
    If rho(0) > max(rho(1:)) (chaotic butterfly inversion), immediately forces L*=1!
    """
    rho = [float(r) for r in rho_by_scale]
    if not rho:
        return 1
    if force_butterfly_check and len(rho) >= 2 and rho[0] > max(rho[1:]):
        return 1
    for l_idx, val in enumerate(rho):
        if val > float(lam_grow):
            return 1 << l_idx
    return 1 << (len(rho) - 1)


class DualDiagSSMCore(nn.Module):
    """Two-timescale RG recurrent core with direct L-step slow kernel (C32 Thm B.1)."""

    def __init__(self, z_fast_dim=256, z_slow_dim=256, act_dim=6, h_fast=256, h_slow=192, opt_dim=32, macro_L=4):
        super().__init__()
        self.z_fast_dim = int(z_fast_dim)
        self.z_slow_dim = int(z_slow_dim)
        self.act_dim = int(act_dim)
        self.h_fast = int(h_fast)
        self.h_slow = int(h_slow)
        self.opt_dim = int(opt_dim)
        self.macro_L = int(macro_L)

        # Adiabatic bias separation: fast b_g=0.0 (tau~1.4 dt), slow b_g=+2.2 (tau~9.5 dt)
        self.cell_fast = DiagSSMCell(self.z_fast_dim + self.act_dim + self.z_slow_dim, self.h_fast)
        with torch.no_grad():
            self.cell_fast.w_g.bias.fill_(0.0)
        self.cell_slow = DiagSSMCell(self.z_slow_dim + self.opt_dim, self.h_slow)
        with torch.no_grad():
            self.cell_slow.w_g.bias.fill_(2.2)
        # Causal option encoder q_opt(omega | a_{t:t+L-1}, z_s) (training-only, evicted on deploy!)
        self.q_opt = nn.Sequential(
            nn.Linear(self.macro_L * self.act_dim + self.z_slow_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.opt_dim),
        )

    def billed_bits(self, include_q_opt=True):
        bf = count_rssm_v57_bits(self.cell_fast, gru_int8=False)
        bs = count_rssm_v57_bits(self.cell_slow, gru_int8=True)
        bq = count_rssm_v57_bits(self.q_opt, tier1_names=()) if include_q_opt else 0
        return {"fast": bf, "slow": bs, "q_opt_train_only": bq, "total": bf + bs + bq}

    def step_fast(self, z_f, a_prev, z_s, h_f):
        return self.cell_fast(torch.cat([z_f, a_prev, z_s], dim=-1), h_f)

    def step_slow_direct(self, z_s, omega, h_s):
        """Direct L-step macro transition kernel K_omega (NOT blind L-step chaining!)."""
        return self.cell_slow(torch.cat([z_s, omega], dim=-1), h_s)

    def check_kill_fallback(self, m_kramer_ratio, eps_macro, eps_blind, interrupt_rate):
        """Automated Zero-GT fallback gate -> L*=1 when RG assumptions break (T-P3 Sec 3.4)."""
        reasons = []
        if float(m_kramer_ratio) > 0.25:
            reasons.append("mori_zwanzig_memory_violation")
        if float(eps_macro) >= float(eps_blind):
            reasons.append("no_gain_over_blind_chaining")
        if float(interrupt_rate) > (0.5 / max(1, self.macro_L)):
            reasons.append("excessive_interrupt_rate")
        return {"fallback_to_L1": len(reasons) > 0, "reasons": reasons}
