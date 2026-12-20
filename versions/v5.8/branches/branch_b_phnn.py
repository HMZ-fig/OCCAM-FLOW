"""OCCAM-FLOW v5.8 Layer — Factorized Hybrid Port-Hamiltonian Cell (Zero-GT).

[Theory: Track T-P2 Sec 1-3; Desai et al. 2021 PHNN; Zhong et al. 2020b;
 Moreau 1988; Stewart & Trinkle 1996; Hairer et al. 2006 symplectic Verlet]
Separates smooth dissipative-actuated Hamiltonian flow from discrete contact
impulses (W5 discontinuity):
  q_dot = d_p H = M^{-1} p
  p_dot = -d_q V(q) - R(q, p) M^{-1} p + G(q) u
where:
  - J = [[0, I], [-I, 0]] is PARAMETER-FREE (0 b, exact skew-symmetry under int4!)
  - R = diag(softplus(r_0)) + L L^T >= 0 is FACTORIZED AFTER quantization
    (exact asym=0.0, min_eig>=0.0 under H_64 int4 — fixes direct-matrix blow-up!)
  - Discrete mode gate z_c in Delta^{M_c} applies Moreau-Jean normal impulse
    lambda_n = ReLU(-(1 + e) * (J_c M^{-1} p^-) / (J_c M^{-1} J_c^T + eps)) >= 0
    guaranteeing exact passivity Delta T <= 0 on impact!
"""
import math
import sys

sys.dont_write_bytecode = True

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


class HybridPortHamiltonianCell(nn.Module):
    """Dissipative PHNN (symplectic Verlet) + Moreau-Jean discrete contact gate."""

    def __init__(self, d=128, act_dim=6, hidden=128, r_rank=4, n_contact_modes=4, n_substeps=2, dt=0.05):
        super().__init__()
        self.d = int(d)
        self.h_dim = 2 * self.d
        self.act_dim = int(act_dim)
        self.r_rank = int(r_rank)
        self.n_contact_modes = int(n_contact_modes)
        self.n_substeps = int(n_substeps)
        self.dt = float(dt)

        # Positive diagonal inverse mass M^{-1} = softplus(log_inv_m) + 1e-3
        self.raw_inv_m = nn.Parameter(torch.zeros(self.d))
        # Smooth C^2 potential V(q) (Softplus: bounded Hessian, zero LayerNorm distortion!)
        self.v_net = nn.Sequential(
            nn.Linear(self.d, int(hidden)),
            nn.Softplus(),
            nn.Linear(int(hidden), 1),
        )
        # Factorized PSD dissipation: R = diag(softplus(r_0)) + L L^T
        self.raw_r_diag = nn.Parameter(torch.full((self.d,), -2.0))
        self.r_factor = nn.Parameter(torch.zeros(self.d, self.r_rank))
        # Control input port G(q) u
        self.g_net = nn.Sequential(
            nn.Linear(self.d, 64),
            nn.SiLU(),
            nn.Linear(64, self.d * self.act_dim),
        )
        nn.init.normal_(self.g_net[-1].weight, std=0.02)
        nn.init.zeros_(self.g_net[-1].bias)
        # Contact Jacobian J_c(q) (M_c rows x d cols) & restitution logits e_m in (0, 1)
        self.jc_net = nn.Sequential(
            nn.Linear(self.d, 64),
            nn.SiLU(),
            nn.Linear(64, self.n_contact_modes * self.d),
        )
        self.raw_restitution = nn.Parameter(torch.zeros(self.n_contact_modes))
        nn.init.zeros_(self.jc_net[-1].bias)

    def inv_mass(self):
        return F.softplus(self.raw_inv_m.float()) + 1e-3

    def build_R_matrix(self):
        """Construct guaranteed-PSD symmetric R AFTER any weight quantization."""
        rd = F.softplus(self.raw_r_diag.float())
        lf = self.r_factor.float()
        return torch.diag(rd) + lf @ lf.t()

    def potential(self, q):
        return self.v_net(q.float()).squeeze(-1)

    def hamiltonian(self, q, p):
        inv_m = self.inv_mass()
        kinetic = 0.5 * (p.float().pow(2) * inv_m).sum(dim=-1)
        return kinetic + self.potential(q)

    def grad_potential(self, q):
        with torch.enable_grad():
            qg = q.float().detach().requires_grad_(True)
            v = self.v_net(qg).sum()
            grad = torch.autograd.grad(v, qg, create_graph=self.training)[0]
        return grad

    def continuous_rhs(self, q, p, u=None, use_dissipation=True):
        """Exact dissipative PHNN vector field (q_dot, p_dot)."""
        inv_m = self.inv_mass()
        q_dot = p.float() * inv_m
        p_dot = -self.grad_potential(q)
        if use_dissipation:
            r_mat = self.build_R_matrix()
            p_dot = p_dot - (q_dot @ r_mat)
        if u is not None:
            bs = q.shape[0]
            g_mat = self.g_net(q.float()).reshape(bs, self.d, self.act_dim)
            p_dot = p_dot + torch.bmm(g_mat, u.float().unsqueeze(-1)).squeeze(-1)
        return q_dot, p_dot

    def symplectic_step(self, q, p, u=None, dt=None, use_dissipation=True):
        """Störmer-Verlet (leapfrog) substep (exact det=1 when R=0, u=0!)."""
        h = self.dt if dt is None else float(dt)
        inv_m = self.inv_mass()
        # Half kick
        _, pd0 = self.continuous_rhs(q, p, u=u, use_dissipation=use_dissipation)
        p_half = p.float() + 0.5 * h * pd0
        # Full drift
        q_new = q.float() + h * (p_half * inv_m)
        # Half kick at new q
        _, pd1 = self.continuous_rhs(q_new, p_half, u=u, use_dissipation=use_dissipation)
        p_new = p_half + 0.5 * h * pd1
        return q_new, p_new

    def apply_contact_reset(self, q, p, z_contact):
        """Discrete-gated Moreau-Jean normal impulse reset (exact Delta T <= 0!)."""
        bs = q.shape[0]
        inv_m = self.inv_mass()
        jc = self.jc_net(q.float()).reshape(bs, self.n_contact_modes, self.d)
        e_m = torch.sigmoid(self.raw_restitution.float())  # in (0, 1)
        # Normal pre-impact velocity v_n^- = J_c M^{-1} p^-
        vel = p.float() * inv_m
        v_n = torch.einsum("bmd,bd->bm", jc, vel)
        # Delassus scalar W_c = diag(J_c M^{-1} J_c^T) > 0
        w_c = torch.einsum("bmd,d,bmd->bm", jc, inv_m, jc).clamp_min(1e-5)
        lam_n = F.relu(-(1.0 + e_m.unsqueeze(0)) * v_n / w_c)
        # Enforce straight-through single-mode one-hot gate when soft multi-mode probs are passed
        # so exact passivity Delta T <= 0 holds even for M_c > 1 (T-P2 Sec 2.3)!
        zc = z_contact.float()
        if zc.shape[-1] > 1:
            idx = zc.argmax(dim=-1)
            oh = F.one_hot(idx, num_classes=zc.shape[-1]).float()
            active = (zc.max(dim=-1, keepdim=True).values > 0.5).float()
            zc_st = oh * active + (zc - zc.detach())
        else:
            zc_st = zc.clamp(0.0, 1.0)
        dp = torch.einsum("bm,bm,bmd->bd", zc_st, lam_n, jc)
        return q.float(), p.float() + dp

    def forward(self, state_qp, u=None, z_contact=None, use_dissipation=True):
        q, p = state_qp.chunk(2, dim=-1)
        sub_dt = self.dt / float(self.n_substeps)
        for _ in range(self.n_substeps):
            q, p = self.symplectic_step(q, p, u=u, dt=sub_dt, use_dissipation=use_dissipation)
        if z_contact is not None:
            q, p = self.apply_contact_reset(q, p, z_contact)
        return torch.cat([q, p], dim=-1)
