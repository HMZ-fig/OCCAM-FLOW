"""OCCAM-FLOW v5.32: DreamerV3-Style Discrete Categorical RSSM (Strict Zero-GT).

Consumes ONLY raw 64x64x3 RGB frames, own actions a_t, and scalar rewards r_t
through the shared Layer 1 FlatBitPool and Layer 2A PatchRIPrFirewall.

Architecture summary:
- Visual encoder: 4-layer strided Conv2d+SiLU (9->32->32->64->64, k=4, s=2, p=1)
  + Linear(1024, 256). On continual transfer, adds zero-init
  OrthogonalVisualResidual(9, 256, width=32) to frozen source encoder output.
- Discrete categorical RSSM: fixed deterministic GRUCell(z_flat + act_dim, 256),
  32 categoricals x 16 classes (z_flat=512, feat_dim=768) with 1% unimix
  smoothing and straight-through discrete gradients.
- Lossless Net2Wider MLP widths (GroupedNormAct, group_size=64, Mish):
  Stage 1 = 256, Stage 2 = 384, Stage 3 = 512 across prior, posterior, rew,
  critic, critic_targ (EMA tau=0.02), and actor.
- Decoder: Linear(768, 512) -> (32, 4, 4) -> 4-layer ConvTranspose2d(32->64->32
  ->16->3) reconstructing ONLY the latest causal-masked frame obs[:, :, -3:].
- Budget accounting: all deployed modules (encoder, GRUCell, decoder Linear +
  ConvTranspose2d, prior, posterior, rew, critic, actor, and optional e_res /
  shift_d_res) are billed at exact group-64 int4 packed bits in FlatBitPool.
  Training-only EMA shadow critic_targ is discarded at deployment and excluded
  from deployed FlatBitPool capacity (its exact bit size is tracked separately).
"""
import contextlib
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v53_common import (
    BaseV53Agent,
    FlowRecord,
    GroupedNormAct,
    OrthogonalVisualResidual,
    ResidualShiftDynamics,
    RunningScale,
    TwoHotSymLog,
    int4_packed_bits,
    get_amp_dtype,
    mask_frames_gpu,
    max_param_drift,
    quantize_module_group_int4_,
    snapshot_params,
    widen_grouped_norm,
    widen_linear_in,
    widen_linear_out,
)


STAGE_WIDTHS = {1: 256, 2: 384, 3: 512}


# =============================================================================
# 1. CATEGORICAL HELPERS & QUANTIZATION UTILITIES
# =============================================================================


def _unimix_probs(logits, n_classes=16, unimix=0.01):
    probs = F.softmax(logits.float(), dim=-1)
    return (1.0 - unimix) * probs + (unimix / float(n_classes))


def _sample_st_categorical(logits, n_cats=32, n_classes=16, unimix=0.01, deterministic=False):
    """Straight-through discrete categorical sample with unimix smoothing."""
    orig = logits.shape[:-1]
    reshaped = logits.reshape(*orig, n_cats, n_classes)
    probs = _unimix_probs(reshaped, n_classes=n_classes, unimix=unimix)
    if deterministic:
        return probs.reshape(*orig, n_cats * n_classes), probs
    log_p = torch.log(probs.clamp_min(1e-8))
    u = torch.empty_like(log_p).exponential_().clamp_min(1e-12)
    g = -torch.log(u)
    idx = torch.argmax(log_p + g, dim=-1)
    z_hard = F.one_hot(idx, num_classes=n_classes).to(dtype=probs.dtype)
    z_st = z_hard + (probs - probs.detach())
    return z_st.reshape(*orig, n_cats * n_classes), probs


def _categorical_kl(p, q):
    """Per-category KL(p || q) summed over classes (last dim), in nats."""
    p_f = p.float().clamp_min(1e-8)
    q_f = q.float().clamp_min(1e-8)
    return torch.sum(p_f * (torch.log(p_f) - torch.log(q_f)), dim=-1)


def _count_extra_int4_bits(module, group_size=64):
    """Exact int4 packed bits including ConvTranspose2d and GRUCell layers."""
    gs = int(group_size)
    total_bits = 0
    total_weights = 0
    total_scales = 0
    for mod in module.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
            nw = int(mod.weight.numel())
            ns = max(1, (nw + gs - 1) // gs)
            nb = int(mod.bias.numel()) if mod.bias is not None else 0
            total_bits += int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=16 + 16 * nb)
            total_weights += nw
            total_scales += ns
        elif isinstance(mod, nn.GRUCell):
            for w_name, b_name in (("weight_ih", "bias_ih"), ("weight_hh", "bias_hh")):
                w = getattr(mod, w_name)
                b = getattr(mod, b_name, None)
                nw = int(w.numel())
                ns = max(1, (nw + gs - 1) // gs)
                nb = int(b.numel()) if b is not None else 0
                total_bits += int4_packed_bits(nw, n_scales=ns, scale_bits=8, header_bits=16 + 16 * nb)
                total_weights += nw
                total_scales += ns
    return total_bits, total_weights, total_scales


def _quantize_tensor_group_int4_(w, group_size=64):
    gs = int(group_size)
    orig_shape = w.shape
    flat = w.reshape(-1).float()
    nw = int(flat.numel())
    pad = (gs - (nw % gs)) % gs
    flat_p = F.pad(flat, (0, pad)) if pad > 0 else flat
    groups = flat_p.reshape(-1, gs)
    max_abs = groups.abs().amax(dim=1, keepdim=True)
    scales = (max_abs / 7.0).clamp(min=1e-8)
    q = torch.round(groups / scales).clamp(-7.0, 7.0)
    deq = (q * scales).reshape(-1)[:nw].reshape(orig_shape)
    w.copy_(deq.to(dtype=w.dtype))


def _quantize_extra_int4_(module, group_size=64):
    """In-place group-64 signed int4 quantization for ConvTranspose2d and GRUCell."""
    with torch.no_grad():
        for mod in module.modules():
            if isinstance(mod, nn.ConvTranspose2d):
                _quantize_tensor_group_int4_(mod.weight.data, group_size=group_size)
            elif isinstance(mod, nn.GRUCell):
                _quantize_tensor_group_int4_(mod.weight_ih.data, group_size=group_size)
                _quantize_tensor_group_int4_(mod.weight_hh.data, group_size=group_size)


# =============================================================================
# 2. NEURAL BUILDING BLOCKS
# =============================================================================


class _ConvEncoder(nn.Module):
    """4-layer strided Conv2d+SiLU encoder mapping (9, 64, 64) -> embed_dim."""

    def __init__(self, in_ch=9, embed_dim=256):
        super().__init__()
        self.in_ch = int(in_ch)
        self.embed_dim = int(embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_ch, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.fc = nn.Linear(1024, self.embed_dim)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            f = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            return self.fc(f).reshape(b, t, self.embed_dim)
        f = self.conv(x).reshape(x.shape[0], -1)
        return self.fc(f)


class _ConvDecoder(nn.Module):
    """Latest-frame ConvTranspose2d decoder mapping feat_dim -> (3, 64, 64)."""

    def __init__(self, feat_dim=768, out_ch=3):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.out_ch = int(out_ch)
        self.fc = nn.Linear(self.feat_dim, 32 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(16, self.out_ch, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, feat):
        orig = feat.shape[:-1]
        flat = feat.reshape(-1, self.feat_dim)
        h = self.fc(flat).reshape(-1, 32, 4, 4)
        img = self.deconv(h)
        return img.reshape(*orig, self.out_ch, 64, 64)


class _WideningMLP(nn.Module):
    """Two-layer GroupedNormAct MLP supporting exact lossless Net2Wider."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish"):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.gn = GroupedNormAct(self.hidden_dim, group_size=self.group_size, act=act)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)

    def forward(self, x):
        return self.fc2(self.gn(self.fc1(x)))

    def widen_(self, new_hidden_dim):
        new_h = int(new_hidden_dim)
        if new_h <= self.hidden_dim:
            return
        self.fc1 = widen_linear_out(self.fc1, new_h, zero_init=False)
        self.gn = widen_grouped_norm(self.gn, new_h)
        self.fc2 = widen_linear_in(self.fc2, new_h, zero_init=True)
        self.hidden_dim = new_h


# =============================================================================
# 3. OCCAM-FLOW v5.32 AGENT
# =============================================================================


class OccamV532Agent(BaseV53Agent):
    """DreamerV3-style discrete categorical RSSM under OCCAM-FLOW v5.3."""

    variant_name = "v532"

    def __init__(
        self,
        act_dim,
        device="cpu",
        b_core_bits=16_000_000,
        frame_stack=3,
        seed=0,
        group_size=64,
    ):
        super().__init__(
            act_dim=act_dim,
            device=device,
            b_core_bits=b_core_bits,
            frame_stack=frame_stack,
            seed=seed,
            group_size=group_size,
        )
        # Fixed latent dimensions
        self.embed_dim = 256
        self.h_dim = 256
        self.n_cats = 32
        self.n_classes = 16
        self.z_flat = self.n_cats * self.n_classes  # 512
        self.feat_dim = self.h_dim + self.z_flat    # 768
        self.unimix = 0.01

        # Loss / RL hyperparameters
        self.free_nats = 1.0
        self.dyn_weight = 0.5
        self.rep_weight = 0.1
        self.recon_weight = 100.0
        self.gamma = 0.99
        self.lam = 0.95
        self.critic_tau = 0.02
        self.ent_coef = 1e-3
        self.log_std_min = -5.0
        self.log_std_max = 2.0
        self.grad_clip = 100.0
        self.wm_lr = 3e-4
        self.actor_lr = 1e-4
        self.critic_lr = 1e-4

        self.seq_len = 12 if self.device.type == "cuda" else 8
        self.imag_horizon = 15 if self.device.type == "cuda" else 8

        self.two_hot = TwoHotSymLog(num_bins=101, vmin=-10.0, vmax=10.0).to(self.device)
        self.ret_scale = RunningScale(tau=0.01, min_scale=1.0)

        # Stage 0: zero allocated neurons and zero billed bits
        self.encoder = None
        self.e_res = None
        self.gru = None
        self.decoder = None
        self.prior = None
        self.posterior = None
        self.rew = None
        self.critic = None
        self.critic_targ = None
        self.actor = None
        self.shift_d_res = None

        self._opt_wm = None
        self._opt_actor = None
        self._opt_critic = None
        self._wm_trainable_params = []
        self._critic_targ_shadow_bits = 0

        # Episode recurrent state
        self._h = None
        self._z = None
        self._prev_a = None
        self._pre_act_state = None
        self._eval_just_widened = False

    # -------------------------------------------------------------------------
    # Billing & optimizer helpers
    # -------------------------------------------------------------------------

    def _bill_extra_module(self, rid, module, replace_rid=None, tier="topology", frozen=False):
        bits, nw, ns = _count_extra_int4_bits(module, group_size=self.group_size)
        rec = FlowRecord(
            rid=str(rid),
            bits=int(bits),
            tier=str(tier),
            active=True,
            frozen=bool(frozen),
            payload={"n_weights": nw, "n_scales": ns, "stage": self.stage},
        )
        evict = (replace_rid,) if (replace_rid is not None and replace_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            return False, why, bits
        return True, "ok", bits

    def _bill_stage_modules(self, include_base=True, encoder_frozen=False):
        if include_base:
            self.bill_module("encoder", self.encoder, replace_rid="encoder", tier="topology", frozen=encoder_frozen)
            if self.e_res is not None:
                self.bill_module("e_res", self.e_res, replace_rid="e_res", tier="topology", frozen=False)
            self._bill_extra_module("gru", self.gru, replace_rid="gru", tier="topology", frozen=False)
            self._bill_extra_module("decoder", self.decoder, replace_rid="decoder", tier="topology", frozen=False)
        self.bill_module("prior", self.prior, replace_rid="prior", tier="topology", frozen=False)
        self.bill_module("posterior", self.posterior, replace_rid="posterior", tier="topology", frozen=False)
        self.bill_module("rew", self.rew, replace_rid="rew", tier="topology", frozen=False)
        self.bill_module("critic", self.critic, replace_rid="critic", tier="topology", frozen=False)
        self.bill_module("actor", self.actor, replace_rid="actor", tier="topology", frozen=False)
        # Track training-only EMA shadow copy separately (not deployed at act time)
        ct_bits, _, _ = _count_extra_int4_bits(self.critic_targ, group_size=self.group_size)
        self._critic_targ_shadow_bits = int(ct_bits)

    def _build_optimizers(self):
        wm_mods = [self.prior, self.posterior, self.rew, self.decoder]
        if not self.has_frozen_source and self.encoder is not None:
            wm_mods.append(self.encoder)
        if self.e_res is not None:
            wm_mods.append(self.e_res)
        if self.gru is not None and self.base_dyn_snap is None:
            wm_mods.append(self.gru)
        if self.shift_d_res is not None:
            wm_mods.append(self.shift_d_res)

        wm_params = []
        seen = set()
        for mod in wm_mods:
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    wm_params.append(p)
                    seen.add(id(p))
        self._wm_trainable_params = wm_params

        fused = self.device.type == "cuda"
        self._opt_wm = torch.optim.AdamW(wm_params, lr=self.wm_lr, eps=1e-8, weight_decay=1e-6, fused=fused)
        self._opt_actor = torch.optim.AdamW(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=self.actor_lr,
            eps=1e-5,
            weight_decay=1e-6,
            fused=fused,
        )
        self._opt_critic = torch.optim.AdamW(
            [p for p in self.critic.parameters() if p.requires_grad],
            lr=self.critic_lr,
            eps=1e-5,
            weight_decay=1e-6,
            fused=fused,
        )

    def _init_rssm_and_heads(self, dw):
        self.gru = nn.GRUCell(self.z_flat + self.act_dim, self.h_dim).to(self.device)
        self.decoder = _ConvDecoder(self.feat_dim, out_ch=3).to(self.device)
        self.prior = _WideningMLP(self.h_dim, dw, self.z_flat, group_size=self.group_size, act="mish").to(self.device)
        self.posterior = _WideningMLP(
            self.h_dim + self.embed_dim, dw, self.z_flat, group_size=self.group_size, act="mish"
        ).to(self.device)
        self.rew = _WideningMLP(self.feat_dim, dw, 101, group_size=self.group_size, act="mish").to(self.device)
        self.critic = _WideningMLP(self.feat_dim, dw, 101, group_size=self.group_size, act="mish").to(self.device)
        self.critic_targ = _WideningMLP(self.feat_dim, dw, 101, group_size=self.group_size, act="mish").to(self.device)
        self.critic_targ.load_state_dict(self.critic.state_dict())
        self.critic_targ.requires_grad_(False)
        self.actor = _WideningMLP(
            self.feat_dim, dw, 2 * self.act_dim, group_size=self.group_size, act="mish"
        ).to(self.device)

    # -------------------------------------------------------------------------
    # Core forward primitives
    # -------------------------------------------------------------------------

    def _encode(self, x):
        if self.has_frozen_source:
            with torch.no_grad():
                base_e = self.encoder(x)
            if self.e_res is not None:
                return base_e + self.e_res(x)
            return base_e
        e = self.encoder(x)
        if self.e_res is not None:
            e = e + self.e_res(x)
        return e

    def _gru_step(self, h, z, act):
        h_next = self.gru(torch.cat([z, act], dim=-1), h)
        if self.shift_d_res is not None:
            h_next = h_next + self.shift_d_res(torch.cat([h, z, act], dim=-1))
        return h_next

    def _actor_dist_params(self, feat):
        raw = self.actor(feat).float()
        mean, log_std = torch.chunk(raw, 2, dim=-1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def _sample_actor(self, feat):
        mean, log_std = self._actor_dist_params(feat)
        std = torch.exp(log_std)
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        log_gauss = -0.5 * (
            ((u - mean) / std.clamp_min(1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (log_gauss - log_det).sum(dim=-1)
        ent = -log_prob
        return a, log_prob, ent

    # -------------------------------------------------------------------------
    # Stage growth & episode management
    # -------------------------------------------------------------------------

    def sprout_stage(self, target_stage):
        ts = int(target_stage)
        if ts not in STAGE_WIDTHS:
            raise ValueError(f"Unsupported stage={ts}; expected one of {sorted(STAGE_WIDTHS)}")
        if ts <= self.stage:
            return
        dw = STAGE_WIDTHS[ts]
        if self.stage == 0:
            self.encoder = _ConvEncoder(self.in_ch, self.embed_dim).to(self.device)
            self._init_rssm_and_heads(dw)
            self.stage = ts
            self._bill_stage_modules(include_base=True, encoder_frozen=False)
            self._build_optimizers()
            self.reset_episode()
            return

        # Exact lossless Net2Wider transition across MLPs (GRU h_dim stays fixed)
        self.prior.widen_(dw)
        self.posterior.widen_(dw)
        self.rew.widen_(dw)
        self.critic.widen_(dw)
        self.critic_targ.widen_(dw)
        self.critic_targ.requires_grad_(False)
        self.actor.widen_(dw)
        self.stage = ts
        self._bill_stage_modules(include_base=False, encoder_frozen=self.has_frozen_source)
        self._build_optimizers()
        self._eval_just_widened = True

    def reset_episode(self):
        self._h = torch.zeros((1, self.h_dim), device=self.device, dtype=torch.float32)
        self._z = torch.zeros((1, self.z_flat), device=self.device, dtype=torch.float32)
        self._prev_a = torch.zeros((1, self.act_dim), device=self.device, dtype=torch.float32)
        self._pre_act_state = None
        self._eval_just_widened = False

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or self.encoder is None:
            return np.zeros(self.act_dim, dtype=np.float32)
        if self._h is None or self._z is None or self._prev_a is None:
            self.reset_episode()

        if explore:
            self._eval_just_widened = False
            h_in, z_in, prev_a_in = self._h, self._z, self._prev_a
        elif self._eval_just_widened and self._pre_act_state is not None:
            h_in, z_in, prev_a_in = self._pre_act_state
            self._eval_just_widened = False
        else:
            self._pre_act_state = (
                self._h.detach().clone(),
                self._z.detach().clone(),
                self._prev_a.detach().clone(),
            )
            h_in, z_in, prev_a_in = self._h, self._z, self._prev_a

        with torch.no_grad():
            if isinstance(obs_stack_u8, torch.Tensor):
                obs_t = obs_stack_u8.to(device=self.device)
            else:
                obs_t = torch.from_numpy(np.asarray(obs_stack_u8)).to(device=self.device)
            if obs_t.ndim == 3:
                obs_t = obs_t.unsqueeze(0)
            x = mask_frames_gpu(obs_t, self.mask_8x8_t)
            embed = self._encode(x)
            h_next = self._gru_step(h_in, z_in, prev_a_in)
            post_logits = self.posterior(torch.cat([h_next, embed], dim=-1))
            z_next, _ = _sample_st_categorical(
                post_logits,
                n_cats=self.n_cats,
                n_classes=self.n_classes,
                unimix=self.unimix,
                deterministic=(not explore),
            )
            feat = torch.cat([h_next, z_next], dim=-1)
            if explore:
                a_t, _, _ = self._sample_actor(feat)
            else:
                mean, _ = self._actor_dist_params(feat)
                a_t = torch.tanh(mean)
            a_t = a_t.clamp(-1.0, 1.0)
            self._h = h_next.detach()
            self._z = z_next.detach()
            self._prev_a = a_t.detach()
        return a_t.squeeze(0).float().cpu().numpy().astype(np.float32)

    # -------------------------------------------------------------------------
    # World model + imagination actor-critic update
    # -------------------------------------------------------------------------

    def update(self, replay, batch_size=256):
        if self.stage == 0:
            raise RuntimeError("Cannot call update() at stage=0")

        b = int(batch_size)
        h_seq_len = int(self.seq_len)
        h_imag = int(self.imag_horizon)
        obs_u8, acts, rews = replay.sample_sequences(b, h_seq_len, self.device)
        t_len = h_seq_len + 1

        amp_dt = get_amp_dtype(self.device)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dt)
            if amp_dt is not None
            else contextlib.nullcontext()
        )

        # 1. World model update
        self._opt_wm.zero_grad(set_to_none=True)
        with amp_ctx:
            obs_m = mask_frames_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt)
            obs_aug = self.aug.shift_seq(obs_m)
            target_img = obs_aug[:, :, -3:].float()  # Latest causal-masked frame only
            embeds = self._encode(obs_aug)   # (B, T, embed_dim)

            h = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
            z = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
            zero_a = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)

            h_list = []
            z_list = []
            prior_list = []
            post_list = []
            for t in range(t_len):
                prev_a = zero_a if t == 0 else acts[:, t - 1]
                h = self._gru_step(h, z, prev_a)
                pr_l = self.prior(h)
                po_l = self.posterior(torch.cat([h, embeds[:, t]], dim=-1))
                z, _ = _sample_st_categorical(
                    po_l,
                    n_cats=self.n_cats,
                    n_classes=self.n_classes,
                    unimix=self.unimix,
                    deterministic=False,
                )
                h_list.append(h)
                z_list.append(z)
                prior_list.append(pr_l)
                post_list.append(po_l)

            h_seq = torch.stack(h_list, dim=1)          # (B, T, h_dim)
            z_seq = torch.stack(z_list, dim=1)          # (B, T, z_flat)
            feat_seq = torch.cat([h_seq, z_seq], dim=-1)
            prior_logits = torch.stack(prior_list, dim=1).reshape(b, t_len, self.n_cats, self.n_classes)
            post_logits = torch.stack(post_list, dim=1).reshape(b, t_len, self.n_cats, self.n_classes)

            recon_pred = self.decoder(feat_seq)
            recon_loss = F.mse_loss(recon_pred.float(), target_img.float())

            rew_logits = self.rew(feat_seq[:, 1:])
            rew_loss = self.two_hot.soft_ce(rew_logits, rews).mean()

            prior_probs = _unimix_probs(prior_logits, n_classes=self.n_classes, unimix=self.unimix)
            post_probs = _unimix_probs(post_logits, n_classes=self.n_classes, unimix=self.unimix)
            kl_dyn = _categorical_kl(post_probs.detach(), prior_probs).sum(dim=-1)
            kl_rep = _categorical_kl(post_probs, prior_probs.detach()).sum(dim=-1)
            kl_dyn_fb = torch.clamp(kl_dyn, min=self.free_nats).mean()
            kl_rep_fb = torch.clamp(kl_rep, min=self.free_nats).mean()
            kl_loss = self.dyn_weight * kl_dyn_fb + self.rep_weight * kl_rep_fb

            wm_loss = self.recon_weight * recon_loss + rew_loss + kl_loss

        wm_loss.backward()
        if self._wm_trainable_params:
            torch.nn.utils.clip_grad_norm_(self._wm_trainable_params, self.grad_clip)
        self._opt_wm.step()

        # 2. Imagination actor-critic update (world-model weights held fixed)
        h_0 = h_seq[:, :-1].detach().reshape(-1, self.h_dim)
        z_0 = z_seq[:, :-1].detach().reshape(-1, self.z_flat)
        s_0 = torch.cat([h_0, z_0], dim=-1)

        saved_flags = [p.requires_grad for p in self._wm_trainable_params]
        for p in self._wm_trainable_params:
            p.requires_grad_(False)
        try:
            self._opt_actor.zero_grad(set_to_none=True)
            self._opt_critic.zero_grad(set_to_none=True)
            with amp_ctx:
                imag_feats = [s_0]
                imag_ents = []
                h_t, z_t = h_0, z_0
                for _ in range(h_imag):
                    feat_t = torch.cat([h_t, z_t], dim=-1)
                    a_t, _, ent_t = self._sample_actor(feat_t)
                    h_t = self._gru_step(h_t, z_t, a_t)
                    pr_l = self.prior(h_t)
                    z_t, _ = _sample_st_categorical(
                        pr_l,
                        n_cats=self.n_cats,
                        n_classes=self.n_classes,
                        unimix=self.unimix,
                        deterministic=False,
                    )
                    imag_feats.append(torch.cat([h_t, z_t], dim=-1))
                    imag_ents.append(ent_t)

                imag_feats_all = torch.stack(imag_feats, dim=0)  # (H+1, N, feat_dim)
                imag_ents_t = torch.stack(imag_ents, dim=0)      # (H, N)

                imag_rew = self.two_hot.decode(self.rew(imag_feats_all[1:]))
                imag_targ_v = self.two_hot.decode(self.critic_targ(imag_feats_all))

                lam_returns = torch.empty_like(imag_rew)
                next_ret = imag_targ_v[-1]
                for t in range(h_imag - 1, -1, -1):
                    next_v = imag_targ_v[t + 1]
                    next_ret = imag_rew[t] + self.gamma * ((1.0 - self.lam) * next_v + self.lam * next_ret)
                    lam_returns[t] = next_ret

                self.ret_scale.update(lam_returns)
                adv = lam_returns - imag_targ_v[:-1].detach()
                norm_adv = self.ret_scale(adv)
                discounts = torch.pow(
                    torch.tensor(self.gamma, device=self.device, dtype=torch.float32),
                    torch.arange(h_imag, device=self.device, dtype=torch.float32),
                ).unsqueeze(-1)
                actor_loss = -(discounts * (norm_adv + self.ent_coef * imag_ents_t)).mean()

            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self._opt_actor.step()

            # Critic update on detached imagined states and lambda returns
            with amp_ctx:
                critic_logits = self.critic(imag_feats_all[:-1].detach())
                critic_ce = self.two_hot.soft_ce(critic_logits, lam_returns.detach())
                critic_loss = (discounts * critic_ce).mean()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
            self._opt_critic.step()
        finally:
            for p, flag in zip(self._wm_trainable_params, saved_flags):
                p.requires_grad_(flag)

        # 3. EMA update for target critic
        with torch.no_grad():
            for pt, p in zip(self.critic_targ.parameters(), self.critic.parameters()):
                pt.data.mul_(1.0 - self.critic_tau).add_(p.data, alpha=self.critic_tau)

        total_val = float(
            wm_loss.detach().item() + critic_loss.detach().item() + actor_loss.detach().item()
        )
        return {
            "total": total_val,
            "recon": float(recon_loss.detach().item()),
            "kl": float(kl_loss.detach().item()),
            "rew": float(rew_loss.detach().item()),
            "critic": float(critic_loss.detach().item()),
            "actor": float(actor_loss.detach().item()),
        }

    # -------------------------------------------------------------------------
    # Group-64 int4 quantization
    # -------------------------------------------------------------------------

    def quantize_inplace_(self):
        for mod in (
            self.encoder,
            self.e_res,
            self.prior,
            self.posterior,
            self.decoder,
            self.rew,
            self.critic,
            self.critic_targ,
            self.actor,
            self.shift_d_res,
        ):
            if mod is not None:
                quantize_module_group_int4_(mod, group_size=self.group_size)
        for mod in (self.decoder, self.gru):
            if mod is not None:
                _quantize_extra_int4_(mod, group_size=self.group_size)

    # -------------------------------------------------------------------------
    # Continual transfer (frozen source encoder + orthogonal E_res)
    # -------------------------------------------------------------------------

    def save_organ_bank(self, path):
        if self.encoder is None:
            raise RuntimeError("Cannot save organ bank before stage>=1")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant_name": self.variant_name,
            "in_ch": int(self.in_ch),
            "embed_dim": int(self.embed_dim),
            "encoder_state_dict": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
        }
        torch.save(payload, str(out_path))

    def load_organ_bank(self, path):
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        if int(payload["in_ch"]) != self.in_ch or int(payload["embed_dim"]) != self.embed_dim:
            raise ValueError(
                f"Organ bank shape mismatch: expected in_ch={self.in_ch}, embed_dim={self.embed_dim}; "
                f"got in_ch={payload['in_ch']}, embed_dim={payload['embed_dim']}"
            )
        self.encoder = _ConvEncoder(self.in_ch, self.embed_dim).to(self.device)
        self.encoder.load_state_dict(payload["encoder_state_dict"])
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.frozen_encoder_snap = snapshot_params(self.encoder)
        self.has_frozen_source = True
        self.organ_bank_meta = {
            "path": str(path),
            "source_variant": str(payload.get("variant_name", "")),
            "embed_dim": int(self.embed_dim),
        }

        self.e_res = OrthogonalVisualResidual(self.in_ch, self.embed_dim, width=32).to(self.device)
        self._init_rssm_and_heads(STAGE_WIDTHS[1])
        self.stage = 1
        self._bill_stage_modules(include_base=True, encoder_frozen=True)
        self._build_optimizers()
        self.reset_episode()

    def frozen_source_drift(self):
        if self.has_frozen_source and self.encoder is not None and self.frozen_encoder_snap:
            return max_param_drift(self.encoder, self.frozen_encoder_snap)
        return 0.0

    # -------------------------------------------------------------------------
    # Dynamics-shift adaptation (frozen base GRU + additive D_res)
    # -------------------------------------------------------------------------

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        if self.stage == 0 or self.gru is None:
            raise RuntimeError("Cannot adapt dynamics shift at stage=0")

        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.gru)
        self.gru.requires_grad_(False)

        prior_flags = [p.requires_grad for p in self.prior.parameters()]
        self.prior.requires_grad_(False)
        try:
            self.shift_d_res = ResidualShiftDynamics(
                self.h_dim + self.z_flat + self.act_dim, self.h_dim, hidden=128
            ).to(self.device)
            _, _, shift_bits = self.bill_module(
                "shift_d_res", self.shift_d_res, replace_rid="shift_d_res", tier="topology", frozen=False
            )
            self._build_optimizers()

            opt_shift = torch.optim.AdamW(
                self.shift_d_res.parameters(),
                lr=3e-4,
                eps=1e-8,
                weight_decay=1e-6,
                fused=(self.device.type == "cuda"),
            )
            shift_h = min(4, int(self.seq_len))
            amp_dt = get_amp_dtype(self.device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dt)
                if amp_dt is not None
                else contextlib.nullcontext()
            )

            loss_first = 0.0
            loss_last = 0.0
            for s in range(int(steps)):
                obs_u8, acts, _ = replay.sample_sequences(int(batch_size), shift_h, self.device)
                obs_m = mask_frames_gpu(obs_u8, self.mask_8x8_t)
                with torch.no_grad():
                    embeds = self._encode(obs_m)

                b = obs_m.shape[0]
                h = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
                z = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
                zero_a = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)

                opt_shift.zero_grad(set_to_none=True)
                with amp_ctx:
                    with torch.no_grad():
                        h0 = self.gru(torch.cat([z, zero_a], dim=-1), h)
                        po0 = self.posterior(torch.cat([h0, embeds[:, 0]], dim=-1))
                        z, _ = _sample_st_categorical(
                            po0, self.n_cats, self.n_classes, self.unimix, deterministic=False
                        )
                        h = h0

                    kl_acc = 0.0
                    recon_acc = 0.0
                    for t in range(1, shift_h + 1):
                        h = self._gru_step(h, z, acts[:, t - 1])
                        pr_l = self.prior(h)
                        pr_p = _unimix_probs(
                            pr_l.reshape(b, self.n_cats, self.n_classes),
                            n_classes=self.n_classes,
                            unimix=self.unimix,
                        )
                        with torch.no_grad():
                            po_l = self.posterior(torch.cat([h.detach(), embeds[:, t]], dim=-1))
                            po_p = _unimix_probs(
                                po_l.reshape(b, self.n_cats, self.n_classes),
                                n_classes=self.n_classes,
                                unimix=self.unimix,
                            )
                            z_post, _ = _sample_st_categorical(
                                po_l, self.n_cats, self.n_classes, self.unimix, deterministic=False
                            )
                        z_pr, _ = _sample_st_categorical(
                            pr_l, self.n_cats, self.n_classes, self.unimix, deterministic=False
                        )
                        kl_acc = kl_acc + _categorical_kl(po_p.detach(), pr_p).sum(dim=-1).mean()
                        pred_img = self.decoder(torch.cat([h, z_pr], dim=-1))
                        recon_acc = recon_acc + F.mse_loss(pred_img.float(), obs_m[:, t, -3:].float())
                        z = z_post

                    loss = (kl_acc + self.recon_weight * recon_acc) / float(shift_h)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.shift_d_res.parameters(), 10.0)
                opt_shift.step()
                val = float(loss.detach().item())
                if s == 0:
                    loss_first = val
                loss_last = val
        finally:
            for p, flag in zip(self.prior.parameters(), prior_flags):
                p.requires_grad_(flag)

        return {
            "steps": int(steps),
            "loss_first": loss_first,
            "loss_last": loss_last,
            "shift_d_res_bits": int(shift_bits),
        }

    def base_dynamics_drift(self):
        if self.gru is not None and self.base_dyn_snap:
            return max_param_drift(self.gru, self.base_dyn_snap)
        return 0.0

    def get_budget_stats(self):
        stats = super().get_budget_stats()
        stats["critic_targ_shadow_bits"] = int(self._critic_targ_shadow_bits)
        return stats
