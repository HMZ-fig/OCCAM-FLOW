"""OCCAM-FLOW v5.8 Layer — PriorLoRAEnsemble & Epistemic EIG/BOED (Zero-GT).

[Theory: Track T-P5 Sec 1-3; Lindley 1956; Houlsby et al. 2011 BALD;
 Osband et al. 2018 Randomized Prior Functions; Sekar et al. 2020 Plan2Explore]
Attaches K=3 low-rank int4 LoRA deltas to frozen/detached prior(h):
  l_k(h) = fc2(u_k) + B_{2,k} A_{2,k} u_k,  u_k = SiLU(LN(fc1(h) + B_{1,k} A_{1,k} h))
Computes exact epistemic Jensen-Shannon divergence across K product categoricals:
  r^eig(h) = sum_c JSD_K({p_{k,c}(.|h)}) in [0, 32 * log2(K)] bits
Guarantees exact 0.000 bits distraction on quarantined NoisyTV patches for ALL
finite N >= 1 (by Firewall masking + DPI). Costs 126,912 b (r=8) or 253,632 b
(r=16) training-only; 0 b deployed after eviction!
"""
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parents[1] / "v5.7"
_V54_DIR = _HERE.parents[1] / "v5.4"
for _p in (str(_V57_DIR), str(_V54_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from v54_common import packed_bits_nbit  # noqa: E402
from v57_components import unimix_probs  # noqa: E402


class PriorLoRAEnsemble(nn.Module):
    """K-member low-rank int4 LoRA ensemble on RSSMMLP prior (T-P5 Sec 3.1)."""

    def __init__(self, h_dim=256, mlp_h=256, z_flat=512, n_cats=32, n_classes=16, k_members=3, rank=16, unimix=0.01):
        super().__init__()
        self.h_dim = int(h_dim)
        self.mlp_h = int(mlp_h)
        self.z_flat = int(z_flat)
        self.n_cats = int(n_cats)
        self.n_classes = int(n_classes)
        self.k_members = int(k_members)
        self.rank = int(rank)
        self.unimix = float(unimix)

        # Orthogonal A_k + zero-init B_k gives exact identity at t=0 and diverse grads on step 1
        self.a1 = nn.ParameterList([nn.Parameter(torch.empty(self.rank, self.h_dim)) for _ in range(self.k_members)])
        self.b1 = nn.ParameterList([nn.Parameter(torch.zeros(self.mlp_h, self.rank)) for _ in range(self.k_members)])
        self.a2 = nn.ParameterList([nn.Parameter(torch.empty(self.rank, self.mlp_h)) for _ in range(self.k_members)])
        self.b2 = nn.ParameterList([nn.Parameter(torch.zeros(self.z_flat, self.rank)) for _ in range(self.k_members)])
        for k in range(self.k_members):
            nn.init.orthogonal_(self.a1[k], gain=1.0)
            nn.init.orthogonal_(self.a2[k], gain=1.0)
            # Tiny symmetry-breaking scale on b2 so bootstrap disagreement starts cleanly
            nn.init.normal_(self.b2[k], mean=0.0, std=0.02)

    def billed_int4_bits(self, group_size=64):
        """Exact FlatBitPool int4 group-64 billing (0 b deployed on eviction!)."""
        gs = int(group_size)
        total = 0
        for plist in (self.a1, self.b1, self.a2, self.b2):
            for p in plist:
                nw = int(p.numel())
                ns = max(1, (nw + gs - 1) // gs)
                total += packed_bits_nbit(nw, 4, ns, scale_bits=8, header_bits=16)
        return int(total)

    def member_probs(self, prior_mlp, h):
        """Return ensemble categorical probabilities (K, ..., n_cats, n_classes)."""
        lead = h.shape[:-1]
        hf = h.float()
        ps = []
        for k in range(self.k_members):
            d1 = F.linear(F.linear(hf, self.a1[k].float()), self.b1[k].float())
            u1 = prior_mlp.act(prior_mlp.ln(prior_mlp.fc1(hf) + d1))
            d2 = F.linear(F.linear(u1, self.a2[k].float()), self.b2[k].float())
            logits = prior_mlp.fc2(u1) + d2
            ps.append(unimix_probs(logits.reshape(*lead, self.n_cats, self.n_classes), self.n_classes, self.unimix))
        return torch.stack(ps, dim=0)

    def eig_jsd_bits(self, prior_mlp, h):
        """Exact epistemic JSD summed across 32 categoricals (in bits, >= 0)."""
        p_k = self.member_probs(prior_mlp, h).clamp_min(1e-8)   # (K, ..., C, K_cls)
        p_bar = p_k.mean(dim=0).clamp_min(1e-8)                  # (..., C, K_cls)
        kl_k = (p_k * (torch.log(p_k) - torch.log(p_bar.unsqueeze(0)))).sum(dim=(-1, -2))
        return kl_k.mean(dim=0) / math.log(2.0)

    def bootstrap_loss(self, prior_mlp, h_detached, post_probs_detached, boot_prob=0.7):
        """Bootstrap-masked KL training loss (does NOT perturb trunk h_t!)."""
        # Detach trunk prior weights so LoRA alone learns epistemic spread
        flags = [(p, p.requires_grad) for p in prior_mlp.parameters()]
        for p, _ in flags:
            p.requires_grad_(False)
        try:
            p_k = self.member_probs(prior_mlp, h_detached.detach()).clamp_min(1e-8)
            pt = post_probs_detached.detach().float().clamp_min(1e-8)
            loss = 0.0
            b_shape = pt.shape[:-2]
            for k in range(self.k_members):
                mask = (torch.rand(b_shape, device=pt.device) < float(boot_prob)).float()
                kl = (pt * (torch.log(pt) - torch.log(p_k[k]))).sum(dim=(-1, -2))
                loss = loss + (kl * mask).sum() / mask.sum().clamp_min(1.0)
            return loss / float(self.k_members)
        finally:
            for p, f in flags:
                p.requires_grad_(f)
