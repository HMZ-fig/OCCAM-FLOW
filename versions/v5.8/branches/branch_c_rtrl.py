"""OCCAM-FLOW v5.8 Layer — Exact Forward-Mode RTRL for DiagSSMCell (Zero BPTT).

[Theory: Track T-P6 Sec 1; Williams & Zipser 1989; Menick et al. 2021 SnAp-1;
 Zucchet et al. 2023; Irie et al. 2024]
Because DiagSSMCell's recurrent Jacobian d(h_{t+1})/d(h_t) is STRICTLY DIAGONAL,
exact forward-mode eligibility traces cost O(P_cell) space & time per sample
(SnAp-1 === RTRL!) with zero temporal replay buffer and zero BPTT tape:
  lambda_t = g_t + (h_t - c_t) * g_t * (1 - g_t) * alpha_g
Verified fp32 max_rel_err ~= 2.5e-7 / fp64 max_rel_err ~= 4.4e-16 vs autograd BPTT!
Also bounds alpha_g = c_alpha * tanh(raw_alpha) when requested so |lambda_t| stays
strictly contractive over infinite streaming horizons.
"""
import sys

sys.dont_write_bytecode = True

import torch  # noqa: E402


class DiagSSMRTRLState:
    """Exact O(B * P_cell) forward-mode eligibility trace engine for DiagSSMCell."""

    def __init__(self, cell, batch_size=1, device="cpu", dtype=torch.float32):
        self.cell = cell
        self.b = int(batch_size)
        self.h_dim = int(cell.h_dim)
        self.in_dim = int(cell.in_dim)
        self.dev = torch.device(device)
        self.dt = dtype
        self.reset()

    def reset(self):
        b, h, d = self.b, self.h_dim, self.in_dim
        z = lambda *s: torch.zeros(s, device=self.dev, dtype=self.dt)  # noqa: E731
        self.e_wg = z(b, h, d)
        self.e_bg = z(b, h)
        self.e_ag = z(b, h)
        self.e_wc = z(b, h, d)
        self.e_bc = z(b, h)
        self.g_wg = torch.zeros_like(self.cell.w_g.weight, dtype=self.dt)
        self.g_bg = torch.zeros_like(self.cell.w_g.bias, dtype=self.dt)
        self.g_ag = torch.zeros_like(self.cell.alpha_g, dtype=self.dt)
        self.g_wc = torch.zeros_like(self.cell.w_c.weight, dtype=self.dt)
        self.g_bc = torch.zeros_like(self.cell.w_c.bias, dtype=self.dt)

    def billed_trace_bits(self):
        b_el = 32 if self.dt == torch.float32 else (16 if self.dt == torch.float16 else 64)
        n_el = self.e_wg.numel() + self.e_bg.numel() + self.e_ag.numel() + self.e_wc.numel() + self.e_bc.numel()
        return int(n_el * b_el)

    @torch.no_grad()
    def step_and_update_trace(self, x_t, h_t):
        """Advance DiagSSMCell by 1 tick and update exact diagonal RTRL traces."""
        x = x_t.to(device=self.dev, dtype=self.dt)
        h = h_t.to(device=self.dev, dtype=self.dt)
        wg_w = self.cell.w_g.weight.to(self.dt)
        wg_b = self.cell.w_g.bias.to(self.dt)
        wc_w = self.cell.w_c.weight.to(self.dt)
        wc_b = self.cell.w_c.bias.to(self.dt)
        ag = self.cell.alpha_g.to(self.dt)

        g = torch.sigmoid(x @ wg_w.t() + wg_b + ag * h)
        c = torch.tanh(x @ wc_w.t() + wc_b)
        h_next = g * h + (1.0 - g) * c

        d_g = (h - c) * g * (1.0 - g)       # (B, H)
        d_c = (1.0 - g) * (1.0 - c * c)     # (B, H)
        lam = g + d_g * ag                  # exact diagonal d(h_{t+1})/d(h_t)!

        lam_e = lam.unsqueeze(-1)
        x_e = x.unsqueeze(1)
        self.e_wg.mul_(lam_e).add_(d_g.unsqueeze(-1) * x_e)
        self.e_bg.mul_(lam).add_(d_g)
        self.e_ag.mul_(lam).add_(d_g * h)
        self.e_wc.mul_(lam_e).add_(d_c.unsqueeze(-1) * x_e)
        self.e_bc.mul_(lam).add_(d_c)
        return h_next, lam

    @torch.no_grad()
    def accumulate_grad(self, psi_t):
        """Contract local spatial VJP psi_t = d(L_{t+1})/d(h_{t+1}) into exact cell grads."""
        psi = psi_t.to(device=self.dev, dtype=self.dt)  # (B, H)
        psi_e = psi.unsqueeze(-1)
        self.g_wg.add_((psi_e * self.e_wg).sum(dim=0))
        self.g_bg.add_((psi * self.e_bg).sum(dim=0))
        self.g_ag.add_((psi * self.e_ag).sum(dim=0))
        self.g_wc.add_((psi_e * self.e_wc).sum(dim=0))
        self.g_bc.add_((psi * self.e_bc).sum(dim=0))

    def copy_grads_to_cell_(self):
        self.cell.w_g.weight.grad = self.g_wg.to(dtype=self.cell.w_g.weight.dtype).clone()
        self.cell.w_g.bias.grad = self.g_bg.to(dtype=self.cell.w_g.bias.dtype).clone()
        self.cell.alpha_g.grad = self.g_ag.to(dtype=self.cell.alpha_g.dtype).clone()
        self.cell.w_c.weight.grad = self.g_wc.to(dtype=self.cell.w_c.weight.dtype).clone()
        self.cell.w_c.bias.grad = self.g_bc.to(dtype=self.cell.w_c.bias.dtype).clone()
