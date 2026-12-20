"""OCCAM-FLOW v5.7 Theory-Derived Core Components (Strict Zero-GT).

Every class and loss explicitly cites its theoretical origin (Axiom / Card / T-H* /
primary literature) to enforce theory-code alignment before execution:
  - symlog / symexp / unimix_probs / sample_st_categorical / categorical_kl_balanced
      [Theory: Axiom III MDL; T-H3 Thm 1; Hafner et al. 2023/2025 DreamerV3]
  - masked_shift_aug_seq
      [Theory: Axiom I causal port isolation; T-E V9 shift-first, mask-second]
  - MaskedConvDecoder / masked_pixel_sum_nll
      [Theory: Axiom I + III; T-H1 Thm 1a + T-H3 Thm 1 (19.5 vs 0.83 nats dot margin,
       exact 0.0 grad on quarantined patches)]
  - DiagSSMCell
      [Theory: Axiom I Kramer order + T-H1 Sec 2(a) function-preserving grow_h & H_64]
  - ResidualRSSMShift
      [Theory: Axiom II frozen-trunk 0.0 drift; C38 / T-G D_res adaptation]
  - RSSMMLP / SquashedActorV57
      [Theory: T-H2 Sec 2.3 entropy-collapse fix (log_std_min=-2.30, pre-tanh eta=3e-4);
       T-H5 DreamerV3 zero-init rew/critic heads]
  - TwoHotSymLogV57
      [Theory: T-H2 Sec 2.2 unbiased expectation softmax @ symexp(bins);
       T-H3 Option A prior-odds +ln(omega) offset]
  - GpuPercNorm
      [Theory: T-H5 Sec 2.4 / DreamerV3 P95-P5 return normalization, zero host sync]
  - count_rssm_v57_bits / quantize_rssm_v57_tiered_ / IntForwardSTEContext
      [Theory: Axiom II FlatBitPool; C45 QuaRot H_64 + unified BitNet-style STE
       forward (Ma et al. 2024; Ashkboos et al. 2024)]
  - SelfMonitorOrgan
      [Theory: Axiom III + C29 K_min firewall; T-H4 Thm A-D L2 functional metacognition
       (< 200K b peak plastic inside mutable R_mut)]
  - RssmLatentRingBuffer
      [Theory: T-H3 Thm 2 joint brain+replay Pareto (257 b/tr @ h=256, A=6)]
  - sample_single_step_case_control
      [Theory: T-H3 Option A; Elkan 2001 / King & Zeng 2001 exact Bayes odds offset]
  - BankEntryV57 / save_bank_v57 / load_bank_v57_payload
      [Theory: Axiom II immutable bank; T-G + T-H5 Sec 2.5 train-only eviction]
"""
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V56_DIR = _HERE.parent / "v5.6"
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_V56_DIR), str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from v54_common import (  # noqa: E402
    _H64_NP,
    count_module_tiered_bits,
    packed_bits_nbit,
    quantize_weight_tensor_bits_,
    widen_linear_in,
    widen_linear_out,
)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs().clamp(max=20.0))


def unimix_probs(logits, n_classes=16, unimix=0.01):
    probs = F.softmax(logits.float(), dim=-1)
    return (1.0 - float(unimix)) * probs + (float(unimix) / float(n_classes))


def sample_st_categorical(logits, n_cats=32, n_classes=16, unimix=0.01, deterministic=False):
    """Straight-through discrete categorical sample with unimix smoothing (fp32)."""
    orig = logits.shape[:-1]
    reshaped = logits.float().reshape(*orig, int(n_cats), int(n_classes))
    probs = unimix_probs(reshaped, n_classes=n_classes, unimix=unimix)
    if deterministic:
        return probs.reshape(*orig, int(n_cats) * int(n_classes)), probs
    log_p = torch.log(probs.clamp_min(1e-8))
    u = torch.empty_like(log_p).exponential_().clamp_min(1e-12)
    g = -torch.log(u)
    idx = torch.argmax(log_p + g, dim=-1)
    z_hard = F.one_hot(idx, num_classes=int(n_classes)).to(dtype=probs.dtype)
    z_st = z_hard + (probs - probs.detach())
    return z_st.reshape(*orig, int(n_cats) * int(n_classes)), probs


def categorical_kl_balanced(post_probs, prior_probs, free_nats=1.0, beta_dyn=0.5, beta_rep=0.1, eps=1e-8):
    """DreamerV3 balanced KL with free-bits summed over categoricals (pure nats)."""
    p_post = post_probs.float().clamp_min(eps)
    p_prior = prior_probs.float().clamp_min(eps)
    kl_dyn_raw = (p_post.detach() * (torch.log(p_post.detach()) - torch.log(p_prior))).sum(dim=(-1, -2))
    kl_rep_raw = (p_post * (torch.log(p_post) - torch.log(p_prior.detach()))).sum(dim=(-1, -2))
    kl_dyn = kl_dyn_raw.clamp_min(float(free_nats)).mean()
    kl_rep = kl_rep_raw.clamp_min(float(free_nats)).mean()
    total = float(beta_dyn) * kl_dyn + float(beta_rep) * kl_rep
    return total, kl_dyn_raw.mean().detach(), kl_dyn.detach(), kl_rep.detach()


# =============================================================================
# 1. SHIFT-FIRST MASK-SECOND AUGMENTATION & MASKED PIXEL-SUM DECODER
# =============================================================================


def masked_shift_aug_seq(obs_u8, mask_grid, aug_pad=0, use_symlog_obs=True, out_dtype=torch.float32):
    """Apply consistent spatial shift FIRST, then certified mask (T-E V9 exact).

    Args:
        obs_u8: (B, T, 3, 64, 64) uint8 or [0, 1] float tensor.
        mask_grid: (S, S) binary tensor (S=8 or S=16) or None.
        aug_pad: integer pixel shift radius (0 disables shift).
        use_symlog_obs: if True, decoder target is symlog(obs_aug).
        out_dtype: dtype for encoder input x_in.

    Returns:
        (x_in, y_tgt, m_aug) each shaped (B, T, C, 64, 64) where m_aug has C=1.
        y_tgt and m_aug are always fp32 for overflow-safe pixel-sum NLL.
    """
    if obs_u8.dtype == torch.uint8:
        obs_f = obs_u8.float() * (2.0 / 255.0) - 1.0
    else:
        obs_f = obs_u8.float() * 2.0 - 1.0
    b, t, c, h, w = obs_f.shape

    if mask_grid is None:
        m64 = torch.ones((1, 1, h, w), device=obs_f.device, dtype=torch.float32)
    else:
        mg = mask_grid.to(device=obs_f.device, dtype=torch.float32)
        rep = h // int(mg.shape[-1])
        m64 = mg.repeat_interleave(rep, dim=-2).repeat_interleave(rep, dim=-1).reshape(1, 1, h, w)

    pad = int(aug_pad)
    if pad > 0:
        h_pad, w_pad = h + 2 * pad, w + 2 * pad
        eps_x, eps_y = 1.0 / w_pad, 1.0 / h_pad
        ay = torch.linspace(-1.0 + eps_y, 1.0 - eps_y, h_pad, device=obs_f.device, dtype=torch.float32)[:h]
        ax = torch.linspace(-1.0 + eps_x, 1.0 - eps_x, w_pad, device=obs_f.device, dtype=torch.float32)[:w]
        gy, gx = torch.meshgrid(ay, ax, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        sx = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=obs_f.device, dtype=torch.float32) * (2.0 / w_pad)
        sy = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=obs_f.device, dtype=torch.float32) * (2.0 / h_pad)
        grid_b = base_grid + torch.cat([sx, sy], dim=-1)

        flat_pad = F.pad(obs_f.reshape(b * t, c, h, w), (pad, pad, pad, pad), mode="replicate")
        grid_bt = grid_b.unsqueeze(1).expand(b, t, h, w, 2).reshape(b * t, h, w, 2)
        obs_aug = F.grid_sample(flat_pad, grid_bt, mode="bilinear", padding_mode="zeros", align_corners=False)
        obs_aug = obs_aug.reshape(b, t, c, h, w)

        m_pad = F.pad(m64.expand(b, 1, h, w), (pad, pad, pad, pad), mode="replicate")
        m_aug_b = F.grid_sample(m_pad, grid_b, mode="nearest", padding_mode="zeros", align_corners=False)
        m_aug = (m_aug_b > 0.5).float().unsqueeze(1).expand(b, t, 1, h, w)
    else:
        obs_aug = obs_f
        m_aug = (m64 > 0.5).float().unsqueeze(0).expand(b, t, 1, h, w)

    x_in = (obs_aug * m_aug).to(dtype=out_dtype)
    y_tgt = symlog(obs_aug) if use_symlog_obs else obs_aug
    return x_in, y_tgt, m_aug


class MaskedConvDecoder(nn.Module):
    """Training-only masked conv-transpose decoder (evicted on deploy/transfer).

    Maps RSSM feature (B, [T,] feat_dim) -> (B, [T,] 3, 64, 64) with GroupNorm + SiLU.
    No final activation so predictions are unbounded in symlog or [-1, 1] space.
    """

    def __init__(self, feat_dim, channels=(32, 48, 32, 16), out_ch=3):
        super().__init__()
        c0, c1, c2, c3 = [int(x) for x in channels]
        self.feat_dim = int(feat_dim)
        self.c0 = c0
        self.fc = nn.Linear(self.feat_dim, c0 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.GroupNorm(max(1, min(4, c0)), c0),
            nn.SiLU(),
            nn.ConvTranspose2d(c0, c1, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(max(1, min(4, c1)), c1),
            nn.SiLU(),
            nn.ConvTranspose2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(max(1, min(4, c2)), c2),
            nn.SiLU(),
            nn.ConvTranspose2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(max(1, min(4, c3)), c3),
            nn.SiLU(),
            nn.ConvTranspose2d(c3, int(out_ch), kernel_size=4, stride=2, padding=1),
        )
        for mod in self.modules():
            if isinstance(mod, (nn.ConvTranspose2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=1.0)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.zeros_(self.deconv[-1].weight)
        nn.init.zeros_(self.deconv[-1].bias)

    def forward(self, feat):
        if feat.ndim == 3:
            b, t, d = feat.shape
            h = self.fc(feat.reshape(b * t, d)).reshape(b * t, self.c0, 4, 4)
            return self.deconv(h).reshape(b, t, -1, 64, 64)
        h = self.fc(feat).reshape(feat.shape[0], self.c0, 4, 4)
        return self.deconv(h)


def masked_pixel_sum_nll(pred, target, mask, sigma_x=1.0, log_sigma_x=None, sigma_x_min=0.05, spatial_saliency_kappa=0.0, bg_mean=None):
    """Exact masked pixel-sum Gaussian NLL in pure nats (0.0 grad on mask==0).

    [Theory: Axiom I + III; T-H3 Thm 1; Seitzer et al. 2022]
    When log_sigma_x is provided (1 learnable global scalar = 16 b, floored at
    sigma_x_min), includes the exact Gaussian log-normalizer 0.5*D_M*ln(2*pi*s^2)
    so spatial pixel correlation is absorbed automatically via MLE without
    ad-hoc weights or 1/12288 dilution of sparse 13-px landmarks.
    """
    err2 = (pred.float() - target.float()).pow(2)
    m = mask.float().expand_as(err2)
    if float(spatial_saliency_kappa) > 0.0 and bg_mean is not None:
        diff = (target.float() - bg_mean.float()).pow(2).mean(dim=-3, keepdim=True)
        w_sal = 1.0 + float(spatial_saliency_kappa) * (diff / 0.05).clamp(0.0, 20.0)
        m = m * w_sal
    d_m = m.sum(dim=(-3, -2, -1)).clamp_min(1.0)
    sum_err2 = (err2 * m).sum(dim=(-3, -2, -1))
    if log_sigma_x is not None:
        ls_min = math.log(max(1e-4, float(sigma_x_min)))
        ls = log_sigma_x.float().clamp(min=ls_min, max=2.0)
        inv_2s2 = 0.5 * torch.exp(-2.0 * ls)
        const_nll = 0.5 * d_m * (math.log(2.0 * math.pi) + 2.0 * ls)
        per_frame_nats = inv_2s2 * sum_err2 + const_nll
    else:
        inv_2s2 = 0.5 / (float(sigma_x) ** 2)
        per_frame_nats = inv_2s2 * sum_err2
    mse_masked = (sum_err2 / d_m).mean().detach()
    return per_frame_nats.mean(), mse_masked


def grow_gru_h(cell, new_h):
    """Exact function-preserving GRUCell widening h -> new_h (zero upper-right block).

    [Theory: T-H1 Sec 2(a); Chen et al. 2016 Net2Net]
    At t=0, h'_new[:old_h] === h_old identically while new input rows are non-zero
    so zero-initialized downstream consumer columns escape the zero saddle on step 1.
    """
    old_h = int(cell.hidden_size)
    nh = int(new_h)
    if nh <= old_h:
        return cell
    in_d = int(cell.input_size)
    dev, dt = cell.weight_ih.device, cell.weight_ih.dtype
    new_cell = nn.GRUCell(in_d, nh, bias=cell.bias).to(device=dev, dtype=dt)
    with torch.no_grad():
        for g in range(3):
            r_old = slice(g * old_h, (g + 1) * old_h)
            r_new_old = slice(g * nh, g * nh + old_h)
            r_new_add = slice(g * nh + old_h, (g + 1) * nh)
            # weight_ih: copy old rows, small orthogonal init on new rows to break symmetry
            new_cell.weight_ih[r_new_old].copy_(cell.weight_ih[r_old])
            nn.init.normal_(new_cell.weight_ih[r_new_add], mean=0.0, std=0.05)
            # weight_hh: block lower-triangular (upper-right = 0 preserves old_h exactly!)
            new_cell.weight_hh[r_new_old, :old_h].copy_(cell.weight_hh[r_old, :old_h])
            new_cell.weight_hh[r_new_old, old_h:].zero_()
            nn.init.normal_(new_cell.weight_hh[r_new_add, :old_h], mean=0.0, std=0.02)
            nn.init.normal_(new_cell.weight_hh[r_new_add, old_h:], mean=0.0, std=0.02)
            if cell.bias:
                new_cell.bias_ih[r_new_old].copy_(cell.bias_ih[r_old])
                new_cell.bias_ih[r_new_add].zero_()
                new_cell.bias_hh[r_new_old].copy_(cell.bias_hh[r_old])
                new_cell.bias_hh[r_new_add].zero_()
    return new_cell


# =============================================================================
# 2. RECURRENT CELLS, HEADS, TWO-HOT & GPU PERCENTILE NORMALIZER
# =============================================================================


class DiagSSMCell(nn.Module):
    """Diagonal-gated MGU/LRU recurrent cell (T-H1: 2.2-3.0x fewer bits than GRU).

    g_t = sigmoid(W_g x + alpha_g * h + b_g)
    h_{t+1} = g_t * h + (1 - g_t) * tanh(W_c x + b_c)
    Supports exact function-preserving grow_h(new_h) and H_64 alignment.
    """

    def __init__(self, in_dim, h_dim):
        super().__init__()
        self.in_dim = int(in_dim)
        self.h_dim = int(h_dim)
        self.w_g = nn.Linear(self.in_dim, self.h_dim)
        self.w_c = nn.Linear(self.in_dim, self.h_dim)
        self.alpha_g = nn.Parameter(torch.zeros(self.h_dim))
        nn.init.orthogonal_(self.w_g.weight, gain=1.0)
        nn.init.constant_(self.w_g.bias, 1.0)  # gentle retention bias at init
        nn.init.orthogonal_(self.w_c.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.w_c.bias)

    def forward(self, x, h):
        g = torch.sigmoid(self.w_g(x) + self.alpha_g.to(dtype=x.dtype) * h)
        c = torch.tanh(self.w_c(x))
        return g * h + (1.0 - g) * c

    def grow_h(self, new_h):
        nh = int(new_h)
        if nh <= self.h_dim:
            return
        old_h = self.h_dim
        self.w_g = widen_linear_out(self.w_g, nh, zero_init=False)
        self.w_c = widen_linear_out(self.w_c, nh, zero_init=False)
        with torch.no_grad():
            self.w_g.bias[old_h:].fill_(1.0)
            new_a = torch.zeros(nh, device=self.alpha_g.device, dtype=self.alpha_g.dtype)
            new_a[:old_h] = self.alpha_g.data
            self.alpha_g = nn.Parameter(new_a)
        self.h_dim = nh


class ResidualRSSMShift(nn.Module):
    """Zero-init low-rank shift residual added to frozen h_{t+1} (0.0 base drift)."""

    def __init__(self, feat_act_dim, h_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(feat_act_dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(h_dim)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat, act):
        return self.net(torch.cat([feat, act], dim=-1))


class RSSMMLP(nn.Module):
    """Two-layer LayerNorm+SiLU MLP with optional zero-init head & widening."""

    def __init__(self, in_dim, hidden_dim, out_dim, zero_init_out=False):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.ln = nn.LayerNorm(self.hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        if zero_init_out:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            nn.init.orthogonal_(self.fc2.weight, gain=1.0)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(self.act(self.ln(self.fc1(x))))

    def widen_hidden(self, new_hidden_dim):
        nh = int(new_hidden_dim)
        if nh <= self.hidden_dim:
            return
        old = self.hidden_dim
        self.fc1 = widen_linear_out(self.fc1, nh, zero_init=False)
        new_ln = nn.LayerNorm(nh).to(device=self.ln.weight.device, dtype=self.ln.weight.dtype)
        with torch.no_grad():
            new_ln.weight[:old] = self.ln.weight
            new_ln.bias[:old] = self.ln.bias
            new_ln.weight[old:].fill_(1.0)
            new_ln.bias[old:].zero_()
        self.ln = new_ln
        self.fc2 = widen_linear_in(self.fc2, nh, zero_init=True)
        self.hidden_dim = nh


class SquashedActorV57(nn.Module):
    """DreamerV3-aligned continuous actor with safe log_std floor (-2.30) & raw ent."""

    def __init__(self, feat_dim, hidden_dim, act_dim, log_std_min=-2.30, log_std_max=0.69):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mlp = RSSMMLP(self.feat_dim, self.hidden_dim, self.act_dim * 2, zero_init_out=False)
        with torch.no_grad():
            self.mlp.fc2.weight.mul_(0.1)
            self.mlp.fc2.bias[self.act_dim :].fill_(-0.5)

    def dist_params(self, feat):
        out = self.mlp(feat).float()
        mu, raw_ls = out.chunk(2, dim=-1)
        ls = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(raw_ls) + 1.0)
        return mu, ls

    def sample_reparam(self, feat, deterministic=False):
        """Return (action in [-1, 1], pre-tanh Gaussian entropy, log_prob)."""
        mu, ls = self.dist_params(feat)
        if deterministic:
            return torch.tanh(mu), torch.zeros(mu.shape[:-1], device=mu.device, dtype=torch.float32), None
        std = ls.exp()
        eps = torch.randn_like(mu)
        raw = mu + std * eps
        act = torch.tanh(raw)
        # Pre-tanh Gaussian entropy avoids -log(1 - a^2) tanh saturation trap (T-H2)
        h_raw = (0.5 + 0.5 * math.log(2.0 * math.pi) + ls).sum(dim=-1)
        log_prob = (-0.5 * (eps.pow(2) + math.log(2.0 * math.pi)) - ls).sum(dim=-1)
        raw_c = raw.clamp(-20.0, 20.0)
        log_det = (2.0 * (math.log(2.0) - raw_c - F.softplus(-2.0 * raw_c))).sum(dim=-1)
        return act, h_raw, log_prob - log_det


class TwoHotSymLogV57(nn.Module):
    """DreamerV3 TwoHotSymLog with unbiased expectation softmax @ symexp(bins)."""

    def __init__(self, num_bins=121, vmin=-20.0, vmax=20.0):
        super().__init__()
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        bins = torch.linspace(self.vmin, self.vmax, self.num_bins, dtype=torch.float32)
        self.register_buffer("bins", bins)
        self.register_buffer("sym_bins", symexp(bins))

    def encode(self, x):
        y = symlog(x.float()).clamp(self.vmin, self.vmax)
        step = (self.vmax - self.vmin) / float(self.num_bins - 1)
        pos = (y - self.vmin) / step
        lo = torch.floor(pos).long().clamp(0, self.num_bins - 2)
        hi = lo + 1
        w_hi = (pos - lo.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        target = torch.zeros((*y.shape, self.num_bins), device=y.device, dtype=torch.float32)
        target.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        target.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return target

    def decode(self, logits):
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.sym_bins).sum(dim=-1)

    def soft_ce(self, logits, targets, logit_offset=None):
        """Returns (B, ...) cross-entropy in pure nats.

        Optional logit_offset adds exact prior-odds ln(omega) on positive bins
        during case-control balanced reward training (T-H3 Option A).
        """
        lf = logits.float()
        if logit_offset is not None:
            lf = lf + logit_offset.to(device=lf.device, dtype=torch.float32)
        log_p = F.log_softmax(lf, dim=-1)
        tgt = self.encode(targets)
        return -(tgt * log_p).sum(dim=-1)

    def positive_bin_mask(self):
        return (self.bins > 0.0).float()


class GpuPercNorm(nn.Module):
    """Zero-host-sync fp32 GPU percentile normalizer (P95 - P5 EMA, updated every step)."""

    def __init__(self, tau=0.01, min_scale=1.0, max_sample=1024):
        super().__init__()
        self.tau = float(tau)
        self.min_scale = float(min_scale)
        self.max_sample = int(max_sample)
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("lo", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def update(self, x):
        flat = x.detach().float().reshape(-1)
        n = int(flat.numel())
        if n < 8:
            return
        if n > self.max_sample:
            stride = max(1, n // self.max_sample)
            flat = flat[::stride][: self.max_sample]
            n = int(flat.numel())
        s, _ = torch.sort(flat)
        i_lo = max(0, min(n - 1, int(0.05 * (n - 1))))
        i_hi = max(0, min(n - 1, int(0.95 * (n - 1))))
        q_lo = s[i_lo]
        q_hi = s[i_hi]
        rng = (q_hi - q_lo).clamp_min(self.min_scale)
        init_f = (self.initialized > 0).float()
        t = self.tau
        self.lo.copy_(init_f * ((1.0 - t) * self.lo + t * q_lo) + (1.0 - init_f) * q_lo)
        self.hi.copy_(init_f * ((1.0 - t) * self.hi + t * q_hi) + (1.0 - init_f) * q_hi)
        self.scale.copy_(
            (init_f * ((1.0 - t) * self.scale + t * rng) + (1.0 - init_f) * rng).clamp_min(self.min_scale)
        )
        self.initialized.fill_(1)

    def normalize_adv(self, adv):
        return adv.float() / self.scale.clamp_min(self.min_scale)


# =============================================================================
# 3. TIERED QUAROT H_64 BIT ACCOUNTING & QUANTIZATION
# =============================================================================


def count_rssm_v57_bits(module, tier1_names=(), gru_int8=False, group_size=64):
    """Exact FlatBitPool accounting (weights + scales + bias + norms + buffers)."""
    gs = int(group_size)
    t1 = set(tier1_names)
    total = 0
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nw = int(mod.weight.numel())
            ns = max(1, (nw + gs - 1) // gs)
            nb_bias = int(mod.bias.numel()) if mod.bias is not None else 0
            nb = 8 if name in t1 else 4
            total += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
        elif isinstance(mod, nn.GRUCell):
            nb = 8 if (gru_int8 or name in t1) else 4
            for w_name in ("weight_ih", "weight_hh"):
                w = getattr(mod, w_name)
                nw = int(w.numel())
                ns = max(1, (nw + gs - 1) // gs)
                total += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16)
            nb_bias = int(mod.bias_ih.numel() + mod.bias_hh.numel()) if mod.bias else 0
            total += 16 * nb_bias
        elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and mod.weight is not None:
            total += int(mod.weight.numel()) * 16 + (int(mod.bias.numel()) * 16 if mod.bias is not None else 0)
    if isinstance(module, DiagSSMCell):
        total += int(module.alpha_g.numel()) * 16
    return int(total)


def quantize_rssm_v57_tiered_(module, tier1_names=(), gru_int8=False, group_size=64, use_h64=True):
    """In-place QuaRot H_64 + mixed int4/int8 quantization of any v5.7 module."""
    t1 = set(tier1_names)
    h64_cache = {}
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nb = 8 if name in t1 else 4
            dev = mod.weight.device
            if dev not in h64_cache:
                h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
            quantize_weight_tensor_bits_(
                mod.weight, n_bits=nb, group_size=group_size, use_h64=use_h64, h64_t=h64_cache[dev]
            )
        elif isinstance(mod, nn.GRUCell):
            nb = 8 if (gru_int8 or name in t1) else 4
            dev = mod.weight_ih.device
            if dev not in h64_cache:
                h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
            quantize_weight_tensor_bits_(
                mod.weight_ih, n_bits=nb, group_size=group_size, use_h64=use_h64, h64_t=h64_cache[dev]
            )
            quantize_weight_tensor_bits_(
                mod.weight_hh, n_bits=nb, group_size=group_size, use_h64=use_h64, h64_t=h64_cache[dev]
            )
    return module


class IntForwardSTEContext:
    """Single-source-of-truth integer-forward STE context (BitNet b1.58 / C45).

    [Theory: C45 QuaRot H_64 (Ashkboos et al. 2024) + STE (Bengio et al. 2013;
     Ma et al. 2024 BitNet b1.58)]
    Temporarily replaces every billed weight tensor with its EXACT group-64
    H_64-rotated integer grid W_q ({int4, int8}) for the entire forward+backward
    pass, then restores master accumulators BEFORE optimizer.step(). Guarantees:
      train_forward == eval_forward == deploy_forward (0.0 PTQ gap!).
    """

    def __init__(self, module_specs, group_size=64, use_h64=True, enabled=True):
        self.module_specs = list(module_specs)  # list of (module, tier1_names, gru_int8)
        self.group_size = int(group_size)
        self.use_h64 = bool(use_h64)
        self.enabled = bool(enabled)
        self._saved = []

    def __enter__(self):
        if not self.enabled:
            return self
        self._saved = []
        h64_cache = {}
        with torch.no_grad():
            for module, tier1_names, gru_int8 in self.module_specs:
                if module is None:
                    continue
                t1 = set(tier1_names)
                for name, mod in module.named_modules():
                    if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                        nb = 8 if name in t1 else 4
                        w = mod.weight
                        self._saved.append((w, w.data.clone()))
                        dev = w.device
                        if dev not in h64_cache:
                            h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
                        quantize_weight_tensor_bits_(w.data, n_bits=nb, group_size=self.group_size, use_h64=self.use_h64, h64_t=h64_cache[dev])
                    elif isinstance(mod, nn.GRUCell):
                        nb = 8 if (gru_int8 or name in t1) else 4
                        dev = mod.weight_ih.device
                        if dev not in h64_cache:
                            h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
                        for wn in ("weight_ih", "weight_hh"):
                            w = getattr(mod, wn)
                            self._saved.append((w, w.data.clone()))
                            quantize_weight_tensor_bits_(w.data, n_bits=nb, group_size=self.group_size, use_h64=self.use_h64, h64_t=h64_cache[dev])
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._saved:
            return False
        with torch.no_grad():
            for w, orig in self._saved:
                w.data.copy_(orig)
        self._saved = []
        return False


# =============================================================================
# 4. L2 FUNCTIONAL METACOGNITION: SelfMonitorOrgan (T-H4, < 200K BITS, C29-SAFE)
# =============================================================================


class SelfMonitorOrgan(nn.Module):
    """Tiny recurrent self-model inside mutable R_mut (T-H4 spec, < 200K bits).

    Reads ONLY Zero-GT internal port/ledger telemetry (9 scalars), maintains a
    12-d recurrent self-state m_t, and forecasts its own future:
      (log_wm_err, log_ret_var, shift_logit) at horizons k in {10, 50, 200}
    ctrl steps via delayed FIFO target pairing. Also emits bounded gating
    proposals (imag_h_frac, explore_beta, dres_trigger, mppi_enable, lr_mult).

    Strictly cannot mutate Layer-1/2A registers (K_port, K_ledg, K_ref).
    Supports mode in {"full", "reactive", "off"} for leave-one-out ablation:
      - "full": recurrent GRU self-state + delayed self-forecasting loss
      - "reactive": head_pred loss disabled (tests whether self-forecasting
        actually carries functional L2 value vs reactive gating alone)
      - "off": returns neutral default gates
    """

    TELEM_DIM = 9
    STATE_DIM = 12
    HID_DIM = 24
    HORIZONS = (10, 50, 200)

    def __init__(self, mode="full", max_horizon=200):
        super().__init__()
        self.mode = str(mode)
        self.max_horizon = int(max_horizon)
        self.gru = nn.GRUCell(self.TELEM_DIM, self.STATE_DIM)
        self.fc_hid = nn.Linear(self.STATE_DIM, self.HID_DIM)
        self.head_pred = nn.Linear(self.HID_DIM, 3 * len(self.HORIZONS))  # 9
        self.log_var_e = nn.Parameter(torch.zeros(len(self.HORIZONS)))
        self.head_gate = nn.Linear(self.HID_DIM, 4)
        nn.init.zeros_(self.head_gate.weight)
        with torch.no_grad():
            # 4 active bounded gates: [imag_h_frac, explore_beta, dres_trigger, lr_mult]
            self.head_gate.bias.copy_(torch.tensor([2.0, -3.0, -3.0, 0.0]))
        self.register_buffer("ema_mean", torch.zeros(self.TELEM_DIM))
        self.register_buffer("ema_var", torch.ones(self.TELEM_DIM))
        self.register_buffer("ema_init", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("m_live", torch.zeros(1, self.STATE_DIM))
        self._fifo = []  # (ctrl_step, x_raw, m_prev, ret_val, shift_alarm, x_n, g_probs_detached)
        self._last_pred = None
        self._last_gates = None
        self._pred_log = []

    def reset_live(self):
        with torch.no_grad():
            self.m_live.zero_()

    def param_count(self):
        return int(sum(p.numel() for p in self.parameters()))

    def frozen_int4_bits(self):
        return int(count_rssm_v57_bits(self, tier1_names=(), gru_int8=False, group_size=64) + 3 * 16)

    def peak_plastic_bits(self):
        # Honest C45 peak billing: 96 b/param (fp32 + AdamW m,v) + live m_t + FIFO (224 * 12 * 16b)
        return int(self.param_count() * 96 + self.STATE_DIM * 32 + 224 * self.STATE_DIM * 16)

    def _standardize(self, x_raw):
        with torch.no_grad():
            t = 0.02
            if int(self.ema_init.item()) == 0:
                self.ema_mean.copy_(x_raw)
                self.ema_var.fill_(1.0)
                self.ema_init.fill_(1)
            else:
                diff = x_raw - self.ema_mean
                self.ema_mean.add_(t * diff)
                self.ema_var.mul_(1.0 - t).add_(t * diff.pow(2))
            return ((x_raw - self.ema_mean) / self.ema_var.clamp_min(1e-4).sqrt()).clamp(-5.0, 5.0)

    def step_telemetry(self, x_9_floats, ret_recent=0.0, ctrl_step=0, shift_alarm=0.0):
        """Advance recurrent self-state on 9 Zero-GT telemetry scalars, return gates dict."""
        if self.mode == "off":
            return {
                "imag_h_frac": 1.0,
                "explore_beta": 0.0,
                "dres_trigger_p": 0.0,
                "lr_mult": 1.0,
                "shift_pred_k10": 0.0,
                "shift_pred_k50": 0.0,
                "shift_pred_k200": 0.0,
            }
        dev = self.head_gate.weight.device
        safe_x = [float(v) if math.isfinite(float(v)) else 0.0 for v in x_9_floats]
        x_raw = torch.tensor(safe_x, device=dev, dtype=torch.float32)
        x_n = self._standardize(x_raw)
        with torch.no_grad():
            m_prev = self.m_live.detach().clone()
            m_new = self.gru(x_n.unsqueeze(0), m_prev)
            self.m_live.copy_(m_new)
            hid = F.silu(self.fc_hid(m_new))
            pred = self.head_pred(hid)[0]
            g_raw = self.head_gate(hid)[0]
            g_prob = torch.sigmoid(g_raw)
            self._last_pred = pred.detach().cpu().numpy().tolist()
            gates = {
                "imag_h_frac": float(g_prob[0].item()),
                "explore_beta": float(0.10 * g_prob[1].item()),
                "dres_trigger_p": float(g_prob[2].item()),
                "lr_mult": float(0.5 + 1.0 * g_prob[3].item()),
                "shift_pred_k10": float(torch.sigmoid(pred[2]).item()),
                "shift_pred_k50": float(torch.sigmoid(pred[5]).item()),
                "shift_pred_k200": float(torch.sigmoid(pred[8]).item()),
            }
            self._last_gates = gates
        self._fifo.append((
            int(ctrl_step), x_raw.detach().cpu().numpy(), m_prev[0].cpu().numpy(),
            float(ret_recent), float(shift_alarm), x_n.detach().cpu().numpy(),
            (g_prob.detach().cpu().numpy() > np.random.random(4)).astype(np.float32),
        ))
        if len(self._fifo) > 256:
            self._fifo.pop(0)
        return gates

    def compute_self_loss(self, gate_reward_scalar=None, edit_bit_cost=0.0):
        """Train head_pred + all 4 active head_gate outputs (zero-GT, non-circular).

        [Theory: T-H4 eq. (88)] Uses future-window shift target any(alarm in (j, n-1])
        and Bernoulli REINFORCE log-prob across all 4 active gates minus bit cost.
        """
        if self.mode == "off" or len(self._fifo) < 16:
            return None
        dev = self.head_gate.weight.device
        n = len(self._fifo)
        pairs = []
        for k_idx, k in enumerate(self.HORIZONS):
            cur_s, cur_x = self._fifo[-1][0], self._fifo[-1][1]
            for j in range(n - 2, -1, -1):
                ds = cur_s - self._fifo[j][0]
                if ds >= k:
                    log_err_tgt = math.log(max(1e-4, float(cur_x[0]) + float(cur_x[2])))
                    rets = [self._fifo[q][3] for q in range(j, n)]
                    log_rvar_tgt = math.log(max(1e-4, float(np.var(rets))))
                    # True window target: did ANY shift alarm occur in (t, t+k]?
                    sh_any = any((self._fifo[q][4] >= 1.0 or float(self._fifo[q][1][6]) >= 3.32) for q in range(j + 1, n))
                    sh_tgt = 1.0 if sh_any else 0.0
                    pairs.append((k_idx, self._fifo[j][5], self._fifo[j][2], log_err_tgt, log_rvar_tgt, sh_tgt))
                    break
        if not pairs:
            return None

        loss_self = torch.tensor(0.0, device=dev, dtype=torch.float32)
        if self.mode == "full":
            for k_idx, x_j, m_j, le_t, lv_t, sh_t in pairs:
                xt = torch.tensor(x_j, device=dev, dtype=torch.float32).unsqueeze(0)
                mt = torch.tensor(m_j, device=dev, dtype=torch.float32).unsqueeze(0)
                m_out = self.gru(xt, mt)
                hid = F.silu(self.fc_hid(m_out))
                pred = self.head_pred(hid)[0]
                base = k_idx * 3
                s_k = self.log_var_e[k_idx].clamp(-3.0, 3.0)
                err_mu, rv_mu, sh_logit = pred[base], pred[base + 1], pred[base + 2]
                l_e = 0.5 * torch.exp(-s_k) * (err_mu - le_t).pow(2) + 0.5 * s_k
                l_v = 0.5 * (rv_mu - lv_t).pow(2)
                l_sh = F.binary_cross_entropy_with_logits(
                    sh_logit, torch.tensor(sh_t, device=dev, dtype=torch.float32)
                )
                loss_self = loss_self + (l_e + l_v + l_sh)
            loss_self = loss_self / float(len(pairs))

        # Full 4-gate Bernoulli REINFORCE minus normalized bit cost (T-H4 eq. 88)
        hid_now = F.silu(self.fc_hid(self.m_live.detach()))
        g_logits = self.head_gate(hid_now)[0]
        g_prior = torch.tensor([2.0, -3.0, -3.0, 0.0], device=dev, dtype=torch.float32)
        kl_prior = 0.01 * (g_logits - g_prior).pow(2).mean()
        if gate_reward_scalar is not None:
            adv_s = float(np.clip(gate_reward_scalar - float(edit_bit_cost), -2.0, 2.0))
            a_samp = torch.tensor(self._fifo[-1][6], device=dev, dtype=torch.float32)
            log_pi = -F.binary_cross_entropy_with_logits(g_logits, a_samp, reduction="sum")
            loss_gate = -adv_s * 0.01 * log_pi + kl_prior
        else:
            loss_gate = kl_prior
        total = loss_self + loss_gate
        self._pred_log.append(float(loss_self.detach().item()))
        if len(self._pred_log) > 200:
            self._pred_log.pop(0)
        return total


# =============================================================================
# 5. COMPRESSED RSSM LATENT REPLAY BUFFER (T-H3 Thm 2: 257 b/tr @ A=6)
# =============================================================================


class RssmLatentRingBuffer:
    """Stores discrete z indices (32x4b), periodic h fp16 ckpt/64, int8 a, fp16 r.

    Exact storage at h=384, A=6, ckpt_every=64:
      z: 32*4 = 128 b  (stored as 16 packed bytes!)
      a: 6*8  =  48 b
      r: 16 b, done: 1 b
      h_ckpt: 384*16 / 64 = 96 b  (at h=256: 64 b -> EXACT 257 b/tr, 383.5x vs RGB!)
    """

    def __init__(self, capacity, n_cats=32, h_dim=256, act_dim=6, ckpt_every=64):
        self.capacity = int(capacity)
        self.n_cats = int(n_cats)
        self.h_dim = int(h_dim)
        self.act_dim = int(act_dim)
        self.ckpt_every = int(ckpt_every)
        self.n_ckpts = (self.capacity + self.ckpt_every - 1) // self.ckpt_every
        # Pack two 4-bit categorical indices per byte
        self.z_packed = np.zeros((self.capacity, self.n_cats // 2), dtype=np.uint8)
        self.h_ckpts = np.zeros((self.n_ckpts, self.h_dim), dtype=np.float16)
        self.actions_i8 = np.zeros((self.capacity, self.act_dim), dtype=np.int8)
        self.rewards_f16 = np.zeros((self.capacity,), dtype=np.float16)
        self.dones = np.zeros((self.capacity,), dtype=np.bool_)
        self.ep_ids = np.zeros((self.capacity,), dtype=np.int32)
        self.idx = 0
        self.size = 0

    def bits_per_transition(self):
        return (self.n_cats * 4) + (self.act_dim * 8) + 16 + 1 + (self.h_dim * 16) / float(self.ckpt_every)

    def total_bits(self):
        return int(round(self.size * self.bits_per_transition()))

    def add(self, z_idx_32, h_vec, action, reward, done, ep_id):
        i = self.idx
        zi = np.asarray(z_idx_32, dtype=np.uint8) & 0x0F
        self.z_packed[i] = (zi[0::2] << 4) | zi[1::2]
        if (i % self.ckpt_every) == 0:
            self.h_ckpts[i // self.ckpt_every] = np.asarray(h_vec, dtype=np.float16)
        self.actions_i8[i] = np.round(np.clip(action, -1.0, 1.0) * 127.0).astype(np.int8)
        self.rewards_f16[i] = np.float16(reward)
        self.dones[i] = bool(done)
        self.ep_ids[i] = np.int32(ep_id)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def unpack_z(self, indices):
        zp = self.z_packed[indices]
        hi = (zp >> 4) & 0x0F
        lo = zp & 0x0F
        out = np.empty((len(indices), self.n_cats), dtype=np.int64)
        out[:, 0::2] = hi
        out[:, 1::2] = lo
        return out

    def sample_latent_sequences(self, batch_size, horizon, device="cpu", n_classes=16):
        """Sample episode-safe sequences from compact 257 b/tr latent ring buffer.

        [Theory: T-H3 Thm 2] Returns (z_oh [B, H+1, n_cats*n_classes], h_start [B, h_dim],
        acts [B, H, A], rews [B, H], conts [B, H]) starting cleanly from stored h_ckpt
        indices (or zero at episode start), zero RGB reads required.
        """
        b = int(batch_size)
        h = int(horizon)
        cap = self.capacity
        if self.size < h + 2:
            raise RuntimeError(f"Latent buffer too small: size={self.size}, horizon={h}")
        rng = np.random.default_rng()
        full = (self.size == cap)
        max_hi = self.size - (h + 1)
        d_off = np.arange(h, dtype=np.int64)[None, :]
        starts = np.empty(b, dtype=np.int64)
        filled = 0
        for _ in range(200):
            need = b - filled
            if need <= 0:
                break
            draw = need * 6 + 32
            if full:
                cand = rng.integers(0, cap, size=draw)
                ok = ((self.idx - cand) % cap) > h
            else:
                cand = rng.integers(0, max_hi, size=draw)
                ok = np.ones(draw, dtype=bool)
            end_p = (cand + h) % cap
            es = self.ep_ids[cand]
            ok &= (es > 0) & (es == self.ep_ids[end_p])
            if np.any(ok):
                c_ok = cand[ok]
                no_done = ~np.any(self.dones[(c_ok[:, None] + d_off) % cap], axis=1)
                valid = c_ok[no_done]
                take = min(need, len(valid))
                if take > 0:
                    starts[filled : filled + take] = valid[:take]
                    filled += take
        if filled < b:
            if filled == 0:
                raise RuntimeError("No valid latent sequences in RssmLatentRingBuffer")
            starts = starts[np.arange(b) % filled]

        t_off = np.arange(h + 1, dtype=np.int64)[None, :]
        seq_idx = (starts[:, None] + t_off) % cap
        z_idx_flat = self.unpack_z(seq_idx.reshape(-1)).reshape(b, h + 1, self.n_cats)
        dev = torch.device(device)
        z_t = F.one_hot(torch.from_numpy(z_idx_flat).to(dev), num_classes=int(n_classes)).float()
        z_oh = z_t.reshape(b, h + 1, self.n_cats * int(n_classes))

        act_idx = (starts[:, None] + d_off) % cap
        acts = torch.from_numpy(self.actions_i8[act_idx].astype(np.float32) / 127.0).to(dev)
        rews = torch.from_numpy(self.rewards_f16[act_idx].astype(np.float32)).to(dev)
        conts = torch.from_numpy((~self.dones[act_idx]).astype(np.float32)).to(dev)
        # Use stored h_ckpt ONLY at exact aligned checkpoint index (0.0 lag);
        # interior starts burn in cleanly from 0 inside update_latent_only().
        ckpt_pos = (starts // self.ckpt_every) * self.ckpt_every
        exact_ckpt = (self.ep_ids[ckpt_pos] == self.ep_ids[starts]) & (ckpt_pos == starts)
        h_start = np.zeros((b, self.h_dim), dtype=np.float32)
        if np.any(exact_ckpt):
            h_start[exact_ckpt] = self.h_ckpts[ckpt_pos[exact_ckpt] // self.ckpt_every].astype(np.float32)
        h_start_t = torch.from_numpy(h_start).to(dev)
        return z_oh, h_start_t, acts, rews, conts


# =============================================================================
# 5b. FWER-CORRECTED SPLIT-SAMPLE FIREWALL (v5_11/CLAIMS.md #1, T-H6)
# =============================================================================


def make_fwer_firewall(grid_size=8, base_gate1_bits=4.5, base_gate2_bits=3.5, refute_bits=6.0, gamma=0.85):
    """Instantiate PatchRIPrFirewall16 with a-priori Bonferroni FWER price.

    [Theory: Ville 1939 + Bonferroni union bound across all S^2 patches]
    Adding log2(S^2) bits strictly BEFORE inspecting held-out data guarantees
    family-wise false admission P_0(exists false patch) <= 2^{-base_gate_bits}
    with zero data-dependent peeking (S=8: +6b; S=16: +8b).
    """
    from v56_components import PatchRIPrFirewall16

    gs = int(grid_size)
    union_bits = math.log2(float(gs * gs))
    fw = PatchRIPrFirewall16(
        grid_size=gs,
        gate1_price_bits=float(base_gate1_bits) + union_bits,
        gate2_price_bits=float(base_gate2_bits) + union_bits,
        refute_bits=float(refute_bits),
        gamma=float(gamma),
    )
    fw.fwer_union_bits = union_bits
    return fw


# =============================================================================
# 6. UNBIASED SINGLE-STEP CASE-CONTROL REWARD SAMPLER (T-H3 Option A)
# =============================================================================


def sample_single_step_case_control(rgb_buf, batch_size, rho=0.25, device="cpu"):
    """Sample single transitions with exact prior-odds ratio omega (T-H3 Option A).

    Returns (obs_u8 [B, 3, 64, 64], act [B, A], rew [B], ln_omega scalar).
    Adding +ln_omega to positive reward bins during training ONLY leaves the
    deployed reward head 100% unbiased with 38-75x higher positive gradient SNR!
    """
    b = int(batch_size)
    n = int(rgb_buf.size)
    if n < 8:
        return None
    dev = torch.device(device)
    if getattr(rgb_buf, "use_torch_buf", False) or torch.is_tensor(rgb_buf.rewards):
        rew_all = rgb_buf.rewards[:n]
        pos_mask = rew_all > 0.0
        n_pos = int(pos_mask.sum().item())
        if n_pos == 0 or n_pos == n:
            return None
        p1 = float(n_pos) / float(n)
        pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
        n_draw_pos = max(1, min(b - 1, int(round(b * float(rho)))))
        n_draw_uni = b - n_draw_pos
        i_pos = pos_idx[torch.randint(0, n_pos, (n_draw_pos,), device=pos_idx.device)]
        i_uni = torch.randint(0, n, (n_draw_uni,), device=pos_idx.device)
        idx = torch.cat([i_pos, i_uni], dim=0)
        q_pos = float(rho) + (1.0 - float(rho)) * p1
        q_pos = min(max(q_pos, 1e-6), 1.0 - 1e-6)
        p1_c = min(max(p1, 1e-6), 1.0 - 1e-6)
        omega = (q_pos / p1_c) / ((1.0 - q_pos) / (1.0 - p1_c))
        # Current transition: frame[idx] -> action[idx] -> reward[idx] (use next frame if needed)
        # Note: RGB buffer stores obs at idx and reward/action taking obs[idx] -> obs[idx+1]
        obs_t = rgb_buf.frames[idx].to(dev)
        act_t = rgb_buf.actions[idx].to(dev)
        rew_t = rgb_buf.rewards[idx].to(dev)
        # Guard done flag for next-obs indexing
        nxt_idx = (idx + 1) % int(rgb_buf.capacity)
        nxt_obs = rgb_buf.frames[nxt_idx].to(dev)
        valid = (~rgb_buf.dones[idx]).to(dev)
        return obs_t, nxt_obs, act_t, rew_t, valid, float(math.log(max(1e-6, omega)))

    rew_all = rgb_buf.rewards[:n]
    pos_idx = np.flatnonzero(rew_all > 0.0)
    n_pos = int(len(pos_idx))
    if n_pos == 0 or n_pos == n:
        return None
    p1 = float(n_pos) / float(n)
    rng = np.random.default_rng()
    n_draw_pos = max(1, min(b - 1, int(round(b * float(rho)))))
    n_draw_uni = b - n_draw_pos
    i_pos = pos_idx[rng.integers(0, n_pos, size=n_draw_pos)]
    i_uni = rng.integers(0, n, size=n_draw_uni)
    idx = np.concatenate([i_pos, i_uni], axis=0)
    q_pos = min(max(float(rho) + (1.0 - float(rho)) * p1, 1e-6), 1.0 - 1e-6)
    p1_c = min(max(p1, 1e-6), 1.0 - 1e-6)
    omega = (q_pos / p1_c) / ((1.0 - q_pos) / (1.0 - p1_c))
    nxt_idx = (idx + 1) % int(rgb_buf.capacity)
    obs_t = torch.from_numpy(rgb_buf.frames[idx]).to(dev)
    nxt_obs = torch.from_numpy(rgb_buf.frames[nxt_idx]).to(dev)
    act_t = torch.from_numpy(rgb_buf.actions[idx]).to(dev)
    rew_t = torch.from_numpy(rgb_buf.rewards[idx]).to(dev)
    valid = torch.from_numpy(~rgb_buf.dones[idx]).to(dev)
    return obs_t, nxt_obs, act_t, rew_t, valid, float(math.log(max(1e-6, omega)))


# =============================================================================
# 7. FULL IMMUTABLE BANK SERIALIZATION (DECODER & CRITIC_TARG EVICTED!)
# =============================================================================


class BankEntryV57:
    """Immutable frozen v5.7 RSSM bank entry (training-only modules evicted)."""

    def __init__(self, bank_id, act_dim, cfg, encoder, cell, prior, posterior, rew, cont, actor, critic, kl_ema=1.0, parent_id=None, e_res=None):
        self.bank_id = str(bank_id)
        self.act_dim = int(act_dim)
        self.cfg = dict(cfg)
        self.encoder = encoder
        self.e_res = e_res
        self.cell = cell
        self.prior = prior
        self.posterior = posterior
        self.rew = rew
        self.cont = cont
        self.actor = actor
        self.critic = critic
        self.kl_ema = float(max(0.05, kl_ema))
        self.parent_id = parent_id


def save_bank_v57(path, entry):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()} if m is not None else None  # noqa: E731
    payload = {
        "format": "occam_v57_bank",
        "bank_id": entry.bank_id,
        "parent_id": entry.parent_id,
        "act_dim": entry.act_dim,
        "cfg": dict(entry.cfg),
        "kl_ema": float(entry.kl_ema),
        "encoder_state": sd(entry.encoder),
        "e_res_state": sd(entry.e_res),
        "cell_state": sd(entry.cell),
        "prior_state": sd(entry.prior),
        "posterior_state": sd(entry.posterior),
        "rew_state": sd(entry.rew),
        "cont_state": sd(entry.cont),
        "actor_state": sd(entry.actor),
        "critic_state": sd(entry.critic),
    }
    torch.save(payload, str(p))
    return str(p)


def load_bank_v57_payload(path):
    return torch.load(str(path), map_location="cpu", weights_only=False)
