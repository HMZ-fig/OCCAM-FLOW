"""OCCAM-FLOW v5.31: TD-MPC2 / SimNorm Implicit Latent World Model.

Strict pixel-only latent control agent inheriting BaseV53Agent.
Operates exclusively on masked 64x64 stacked RGB frames, actions, and scalar rewards.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v53_common import (
    BaseV53Agent,
    GroupedNormAct,
    OrthogonalVisualResidual,
    ResidualShiftDynamics,
    RunningScale,
    SimNorm,
    TwoHotSymLog,
    get_amp_dtype,
    mask_frames_gpu,
    max_param_drift,
    quantize_module_group_int4_,
    snapshot_params,
    widen_grouped_norm,
    widen_linear_in,
    widen_linear_out,
)


STAGE_WIDTHS = {
    1: 256,
    2: 384,
    3: 512,
}


def _init_linear_and_conv(module):
    """Apply clean orthogonal initialization to hidden Conv2d/Linear layers."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class SimNormEncoder(nn.Module):
    """4-layer strided Conv2d+SiLU encoder emitting pre-SimNorm logits."""

    def __init__(self, in_ch=9, z_dim=256):
        super().__init__()
        self.in_ch = int(in_ch)
        self.z_dim = int(z_dim)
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
        self.head = nn.Linear(64 * 16, self.z_dim)
        _init_linear_and_conv(self)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            feat = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            return self.head(feat).reshape(b, t, self.z_dim)
        feat = self.conv(x).reshape(x.shape[0], -1)
        return self.head(feat)


class LatentDynamics(nn.Module):
    """GroupedNormAct Mish MLP latent transition model with SimNorm output."""

    def __init__(self, z_dim, act_dim, width, group_size=64, simnorm_dim=8):
        super().__init__()
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.width = int(width)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.z_dim + self.act_dim, self.width)
        self.gn1 = GroupedNormAct(self.width, group_size=self.group_size, act="mish")
        self.fc2 = nn.Linear(self.width, self.width)
        self.gn2 = GroupedNormAct(self.width, group_size=self.group_size, act="mish")
        self.head = nn.Linear(self.width, self.z_dim)
        self.simnorm = SimNorm(simnorm_dim)
        _init_linear_and_conv(self)

    def forward_logits(self, z, a):
        x = torch.cat([z, a], dim=-1)
        h = self.gn1(self.fc1(x))
        h = self.gn2(self.fc2(h))
        return self.head(h)

    def forward(self, z, a):
        return self.simnorm(self.forward_logits(z, a))

    def widen_(self, new_width):
        nw = int(new_width)
        self.fc1 = widen_linear_out(self.fc1, nw, zero_init=False)
        self.gn1 = widen_grouped_norm(self.gn1, nw)
        self.fc2 = widen_linear_in(self.fc2, nw, zero_init=True)
        self.fc2 = widen_linear_out(self.fc2, nw, zero_init=False)
        self.gn2 = widen_grouped_norm(self.gn2, nw)
        self.head = widen_linear_in(self.head, nw, zero_init=True)
        self.width = nw


class DistributionalHead(nn.Module):
    """Reward or Q-critic MLP outputting TwoHotSymLog bin logits."""

    def __init__(self, z_dim, act_dim, width, num_bins=101, group_size=64):
        super().__init__()
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.width = int(width)
        self.num_bins = int(num_bins)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.z_dim + self.act_dim, self.width)
        self.gn1 = GroupedNormAct(self.width, group_size=self.group_size, act="mish")
        self.head = nn.Linear(self.width, self.num_bins)
        _init_linear_and_conv(self)

    def forward(self, z, a):
        x = torch.cat([z, a], dim=-1)
        h = self.gn1(self.fc1(x))
        return self.head(h)

    def widen_(self, new_width):
        nw = int(new_width)
        self.fc1 = widen_linear_out(self.fc1, nw, zero_init=False)
        self.gn1 = widen_grouped_norm(self.gn1, nw)
        self.head = widen_linear_in(self.head, nw, zero_init=True)
        self.width = nw


class SquashedGaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy with clamped log_std in [-5, 2]."""

    def __init__(self, z_dim, act_dim, width, group_size=64):
        super().__init__()
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.width = int(width)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.z_dim, self.width)
        self.gn1 = GroupedNormAct(self.width, group_size=self.group_size, act="mish")
        self.head = nn.Linear(self.width, 2 * self.act_dim)
        _init_linear_and_conv(self)

    def forward(self, z):
        h = self.gn1(self.fc1(z))
        mean, log_std = self.head(h).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        return mean, log_std

    def sample(self, z, deterministic=False, generator=None):
        mean, log_std = self.forward(z)
        if deterministic:
            return torch.tanh(mean), None
        std = torch.exp(log_std)
        if generator is not None:
            eps = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        else:
            eps = torch.randn_like(mean)
        u = mean + std * eps
        action = torch.tanh(u)
        log_gauss = -0.5 * (((u - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        squash_corr = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (log_gauss - squash_corr).sum(dim=-1)
        return action, log_prob

    def widen_(self, new_width):
        nw = int(new_width)
        self.fc1 = widen_linear_out(self.fc1, nw, zero_init=False)
        self.gn1 = widen_grouped_norm(self.gn1, nw)
        self.head = widen_linear_in(self.head, nw, zero_init=True)
        self.width = nw


class OccamV531Agent(BaseV53Agent):
    """TD-MPC2 / SimNorm implicit latent world model with lossless Net2Wider."""

    variant_name = "v531"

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
        self.z_dim = 256
        self.simnorm_dim = 8
        self.num_bins = 101
        self.n_q = 5
        self.horizon = 3
        self.gamma = 0.99
        self.tau = 0.01
        self.rho = 0.5
        self.lr = 3e-4
        self.enc_lr_mult = 0.3
        self.consistency_coef = 20.0
        self.reward_coef = 0.1
        self.value_coef = 0.5
        self.entropy_coef = 1e-4
        self.grad_clip = 20.0
        self.width = 0

        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)
        self.twohot = TwoHotSymLog(num_bins=self.num_bins, vmin=-10.0, vmax=10.0).to(self.device)
        self.q_scale = RunningScale(tau=0.01, min_scale=1.0)

        # Stage 0 starts empty (0 neurons / 0 bits in self.pool).
        self.encoder = None
        self.e_res = None
        self.dyn = None
        self.rew = None
        self.q_nets = None
        self.q_targs = None
        self.pi = None
        self.optimizer = None
        self.pi_optimizer = None

    def _encode(self, x):
        logits = self.encoder(x)
        if self.e_res is not None:
            logits = logits + self.e_res(x)
        return self.simnorm(logits)

    def _dyn_step(self, z, a):
        logits = self.dyn.forward_logits(z, a)
        if self.shift_d_res is not None:
            logits = logits + self.shift_d_res(torch.cat([z, a], dim=-1))
        return self.simnorm(logits)

    def _init_task_heads(self, width):
        w = int(width)
        self.dyn = LatentDynamics(
            self.z_dim, self.act_dim, w, group_size=self.group_size, simnorm_dim=self.simnorm_dim
        ).to(self.device)
        self.rew = DistributionalHead(
            self.z_dim, self.act_dim, w, num_bins=self.num_bins, group_size=self.group_size
        ).to(self.device)
        self.q_nets = nn.ModuleList(
            [
                DistributionalHead(
                    self.z_dim, self.act_dim, w, num_bins=self.num_bins, group_size=self.group_size
                ).to(self.device)
                for _ in range(self.n_q)
            ]
        )
        self.q_targs = nn.ModuleList(
            [
                DistributionalHead(
                    self.z_dim, self.act_dim, w, num_bins=self.num_bins, group_size=self.group_size
                ).to(self.device)
                for _ in range(self.n_q)
            ]
        )
        with torch.no_grad():
            for qn, qt in zip(self.q_nets, self.q_targs):
                qt.load_state_dict(qn.state_dict())
        self.pi = SquashedGaussianPolicy(
            self.z_dim, self.act_dim, w, group_size=self.group_size
        ).to(self.device)
        self.width = w

    def _bill_all_modules(self, replace=False):
        def _rep(rid):
            return rid if replace else None

        self.bill_module(
            "encoder",
            self.encoder,
            replace_rid=_rep("encoder"),
            tier="topology",
            frozen=bool(self.has_frozen_source),
        )
        if self.e_res is not None:
            self.bill_module("e_res", self.e_res, replace_rid=_rep("e_res"), tier="topology")
        self.bill_module(
            "dyn",
            self.dyn,
            replace_rid=_rep("dyn"),
            tier="topology",
            frozen=(self.base_dyn_snap is not None),
        )
        if self.shift_d_res is not None:
            self.bill_module(
                "shift_d_res", self.shift_d_res, replace_rid=_rep("shift_d_res"), tier="topology"
            )
        self.bill_module("rew", self.rew, replace_rid=_rep("rew"), tier="topology")
        for i, qn in enumerate(self.q_nets):
            self.bill_module(f"q_{i}", qn, replace_rid=_rep(f"q_{i}"), tier="topology")
        for i, qt in enumerate(self.q_targs):
            self.bill_module(f"q_targ_{i}", qt, replace_rid=_rep(f"q_targ_{i}"), tier="topology")
        self.bill_module("pi", self.pi, replace_rid=_rep("pi"), tier="topology")

    def _bill_widened_heads(self):
        self.bill_module(
            "dyn",
            self.dyn,
            replace_rid="dyn",
            tier="topology",
            frozen=(self.base_dyn_snap is not None),
        )
        self.bill_module("rew", self.rew, replace_rid="rew", tier="topology")
        for i, qn in enumerate(self.q_nets):
            self.bill_module(f"q_{i}", qn, replace_rid=f"q_{i}", tier="topology")
        for i, qt in enumerate(self.q_targs):
            self.bill_module(f"q_targ_{i}", qt, replace_rid=f"q_targ_{i}", tier="topology")
        self.bill_module("pi", self.pi, replace_rid="pi", tier="topology")

    def _build_optimizers(self):
        use_fused = self.device.type == "cuda"
        param_groups = []
        vis_params = []
        if (self.encoder is not None) and (not self.has_frozen_source):
            vis_params.extend([p for p in self.encoder.parameters() if p.requires_grad])
        if self.e_res is not None:
            vis_params.extend([p for p in self.e_res.parameters() if p.requires_grad])
        if vis_params:
            param_groups.append({"params": vis_params, "lr": self.lr * self.enc_lr_mult})

        head_params = []
        if (self.dyn is not None) and (self.base_dyn_snap is None):
            head_params.extend([p for p in self.dyn.parameters() if p.requires_grad])
        if self.rew is not None:
            head_params.extend([p for p in self.rew.parameters() if p.requires_grad])
        if self.q_nets is not None:
            for qn in self.q_nets:
                head_params.extend([p for p in qn.parameters() if p.requires_grad])
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr})

        self.optimizer = (
            torch.optim.AdamW(param_groups, weight_decay=0.0, fused=use_fused)
            if param_groups
            else None
        )
        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_optimizer = (
            torch.optim.AdamW(pi_params, lr=self.lr, weight_decay=0.0, fused=use_fused)
            if pi_params
            else None
        )

    def _widen_step(self, new_width):
        self.dyn.widen_(new_width)
        self.rew.widen_(new_width)
        for qn in self.q_nets:
            qn.widen_(new_width)
        for qt in self.q_targs:
            qt.widen_(new_width)
        self.pi.widen_(new_width)
        self.width = int(new_width)

    def sprout_stage(self, target_stage):
        tgt = int(target_stage)
        if tgt not in STAGE_WIDTHS:
            raise ValueError(f"Unsupported stage={tgt}; expected one of {sorted(STAGE_WIDTHS)}")
        if tgt <= self.stage:
            return

        if self.stage == 0:
            self.encoder = SimNormEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
            self._init_task_heads(STAGE_WIDTHS[1])
            self.stage = 1
            self._bill_all_modules(replace=False)
            self._build_optimizers()

        while self.stage < tgt:
            nxt_stage = self.stage + 1
            self._widen_step(STAGE_WIDTHS[nxt_stage])
            self.stage = nxt_stage
            self._bill_widened_heads()
            self._build_optimizers()

    def _randn(self, shape, generator=None):
        if generator is not None:
            return torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
        return torch.randn(shape, device=self.device, dtype=torch.float32)

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or self.encoder is None:
            return np.zeros(self.act_dim, dtype=np.float32)

        obs_t = torch.as_tensor(obs_stack_u8, device=self.device)
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(0)
        obs_m = mask_frames_gpu(obs_t, self.mask_8x8_t)

        if self.device.type == "cuda":
            n_pop, n_iters, n_elites, n_pi_trajs = 128, 3, 20, 12
        else:
            n_pop, n_iters, n_elites, n_pi_trajs = 48, 2, 8, 6

        gen = None
        if not explore:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(12345)

        h = self.horizon
        a_dim = self.act_dim
        temperature = 0.5
        min_std, max_std = 0.05, 1.5

        with torch.no_grad():
            z0 = self._encode(obs_m)  # (1, z_dim)

            # Policy-seeded trajectories
            pi_acts = torch.empty((n_pi_trajs, h, a_dim), device=self.device, dtype=torch.float32)
            z_pi = z0.expand(n_pi_trajs, -1)
            for t in range(h):
                mean, log_std = self.pi(z_pi)
                std = torch.exp(log_std)
                eps = self._randn(mean.shape, generator=gen)
                if n_pi_trajs > 0:
                    eps[0].zero_()
                a_t = torch.tanh(mean + std * eps)
                pi_acts[:, t] = a_t
                if t < h - 1:
                    z_pi = self._dyn_step(z_pi, a_t)

            mean_plan = torch.zeros((h, a_dim), device=self.device, dtype=torch.float32)
            std_plan = torch.full((h, a_dim), 1.0, device=self.device, dtype=torch.float32)
            n_rand = n_pop - n_pi_trajs

            for _ in range(n_iters):
                eps = self._randn((n_rand, h, a_dim), generator=gen)
                rand_acts = (mean_plan.unsqueeze(0) + std_plan.unsqueeze(0) * eps).clamp(-1.0, 1.0)
                all_acts = torch.cat([pi_acts, rand_acts], dim=0)

                z = z0.expand(n_pop, -1)
                ret = torch.zeros((n_pop,), device=self.device, dtype=torch.float32)
                discount = 1.0
                for t in range(h):
                    a_t = all_acts[:, t]
                    r_t = self.twohot.decode(self.rew(z, a_t))
                    ret = ret + discount * r_t
                    discount *= self.gamma
                    z = self._dyn_step(z, a_t)

                a_end, _ = self.pi.sample(z, deterministic=True)
                q_vals = torch.stack([self.twohot.decode(qn(z, a_end)) for qn in self.q_nets], dim=0)
                ret = ret + discount * q_vals.mean(dim=0)

                top_vals, top_idx = torch.topk(ret, n_elites, dim=0)
                elite_acts = all_acts[top_idx]
                scores = torch.exp(temperature * (top_vals - top_vals.max()))
                scores = scores / (scores.sum() + 1e-8)
                w = scores.view(n_elites, 1, 1)
                mean_plan = (w * elite_acts).sum(dim=0)
                var_plan = (w * (elite_acts - mean_plan.unsqueeze(0)) ** 2).sum(dim=0)
                std_plan = torch.sqrt(var_plan + 1e-6).clamp(min_std, max_std)

            action = mean_plan[0]
            if explore:
                frac = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
                noise_std = 0.05 + 0.15 * (1.0 - frac)
                action = (action + noise_std * torch.randn_like(action)).clamp(-1.0, 1.0)
            else:
                action = action.clamp(-1.0, 1.0)

        return action.detach().cpu().numpy().astype(np.float32)

    def update(self, replay, batch_size=256):
        if self.stage == 0 or self.optimizer is None or self.pi_optimizer is None:
            return {"total": 0.0, "dyn": 0.0, "rew": 0.0, "q": 0.0, "pi": 0.0}

        obs_u8, acts, rews = replay.sample_sequences(batch_size, self.horizon, self.device)
        amp_dt = get_amp_dtype(self.device)
        amp_enabled = amp_dt is not None
        obs = mask_frames_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt)
        obs = self.aug.shift_seq(obs)

        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dt or torch.float32, enabled=amp_enabled):
            with torch.no_grad():
                z_tgt_seq = self._encode(obs[:, 1:])  # (B, H, z_dim)
                next_a, _ = self.pi.sample(z_tgt_seq, deterministic=False)
                idxs = torch.randperm(self.n_q, device=self.device)[:2].tolist()
                qt_0 = self.twohot.decode(self.q_targs[idxs[0]](z_tgt_seq, next_a))
                qt_1 = self.twohot.decode(self.q_targs[idxs[1]](z_tgt_seq, next_a))
                q_next = torch.minimum(qt_0, qt_1)
                td_targets = rews.float() + self.gamma * q_next

            z = self._encode(obs[:, 0])
            zs = [z]
            dyn_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            q_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            for t in range(self.horizon):
                rho_t = self.rho ** t
                a_t = acts[:, t]
                r_t = rews[:, t]
                tgt_t = td_targets[:, t]

                r_logits = self.rew(z, a_t)
                rew_loss = rew_loss + rho_t * self.twohot.soft_ce(r_logits, r_t).mean()

                step_q = torch.zeros((), device=self.device, dtype=torch.float32)
                for qn in self.q_nets:
                    step_q = step_q + self.twohot.soft_ce(qn(z, a_t), tgt_t).mean()
                q_loss = q_loss + rho_t * (step_q / float(self.n_q))

                z_next = self._dyn_step(z, a_t)
                dyn_loss = dyn_loss + rho_t * F.mse_loss(z_next.float(), z_tgt_seq[:, t].float())
                zs.append(z_next)
                z = z_next

            inv_h = 1.0 / float(self.horizon)
            dyn_term = dyn_loss * inv_h
            rew_term = rew_loss * inv_h
            q_term = q_loss * inv_h
            model_loss = (
                self.consistency_coef * dyn_term
                + self.reward_coef * rew_term
                + self.value_coef * q_term
            )

        model_loss.backward()
        model_params = [p for g in self.optimizer.param_groups for p in g["params"] if p.grad is not None]
        if model_params:
            torch.nn.utils.clip_grad_norm_(model_params, self.grad_clip)
        self.optimizer.step()

        # Policy update with RunningScale P95-P5 normalization + entropy bonus
        self.pi_optimizer.zero_grad(set_to_none=True)
        q_req = [p.requires_grad for p in self.q_nets.parameters()]
        try:
            for p in self.q_nets.parameters():
                p.requires_grad_(False)
            with torch.amp.autocast(device_type=self.device.type, dtype=get_amp_dtype(self.device) or torch.float32, enabled=amp_enabled):
                z_pi = torch.stack([zs_t.detach() for zs_t in zs], dim=1)  # (B, H+1, z_dim)
                a_pi, log_prob = self.pi.sample(z_pi, deterministic=False)
                q_pi_all = torch.stack(
                    [self.twohot.decode(qn(z_pi, a_pi)) for qn in self.q_nets], dim=0
                ).mean(dim=0)
                self.q_scale.update(q_pi_all[:, 0])
                q_scaled = self.q_scale(q_pi_all)
                rho_w = torch.tensor(
                    [self.rho ** t for t in range(self.horizon + 1)],
                    device=self.device,
                    dtype=torch.float32,
                ).view(1, -1)
                pi_loss = (rho_w * (-q_scaled + self.entropy_coef * log_prob.float())).mean()
            pi_loss.backward()
        finally:
            for p, prev in zip(self.q_nets.parameters(), q_req):
                p.requires_grad_(prev)

        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), self.grad_clip)
        self.pi_optimizer.step()

        # EMA update of target critics
        with torch.no_grad():
            for qn, qt in zip(self.q_nets, self.q_targs):
                for pn, pt in zip(qn.parameters(), qt.parameters()):
                    pt.data.lerp_(pn.data, self.tau)

        return {
            "total": float((model_loss.detach() + pi_loss.detach()).item()),
            "dyn": float(dyn_term.detach().item()),
            "rew": float(rew_term.detach().item()),
            "q": float(q_term.detach().item()),
            "pi": float(pi_loss.detach().item()),
        }

    def quantize_inplace_(self):
        if self.stage == 0:
            return
        gs = self.group_size
        if self.encoder is not None:
            quantize_module_group_int4_(self.encoder, group_size=gs)
        if self.e_res is not None:
            quantize_module_group_int4_(self.e_res, group_size=gs)
        if self.dyn is not None:
            quantize_module_group_int4_(self.dyn, group_size=gs)
        if self.shift_d_res is not None:
            quantize_module_group_int4_(self.shift_d_res, group_size=gs)
        if self.rew is not None:
            quantize_module_group_int4_(self.rew, group_size=gs)
        if self.q_nets is not None:
            for qn in self.q_nets:
                quantize_module_group_int4_(qn, group_size=gs)
        if self.q_targs is not None:
            for qt in self.q_targs:
                quantize_module_group_int4_(qt, group_size=gs)
        if self.pi is not None:
            quantize_module_group_int4_(self.pi, group_size=gs)

    def save_organ_bank(self, path):
        if self.encoder is None:
            raise RuntimeError("Cannot save organ bank before encoder is initialized (stage 0).")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder_state_dict": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
            "z_dim": int(self.z_dim),
            "in_ch": int(self.in_ch),
            "variant_name": str(self.variant_name),
        }
        torch.save(payload, str(out_path))

    def load_organ_bank(self, path):
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        z_dim = int(payload["z_dim"])
        in_ch = int(payload["in_ch"])
        if z_dim != self.z_dim or in_ch != self.in_ch:
            raise ValueError(
                f"OrganBank mismatch: bank=(in_ch={in_ch}, z_dim={z_dim}) "
                f"vs agent=(in_ch={self.in_ch}, z_dim={self.z_dim})"
            )

        self.encoder = SimNormEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
        self.encoder.load_state_dict(payload["encoder_state_dict"])
        quantize_module_group_int4_(self.encoder, group_size=self.group_size)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()
        self.frozen_encoder_snap = snapshot_params(self.encoder)
        self.has_frozen_source = True
        self.organ_bank_meta = {
            "variant_name": str(payload.get("variant_name", "")),
            "z_dim": z_dim,
            "in_ch": in_ch,
        }

        self.e_res = OrthogonalVisualResidual(self.in_ch, self.z_dim, width=32).to(self.device)
        self.base_dyn_snap = None
        self.shift_d_res = None
        self._init_task_heads(STAGE_WIDTHS[1])
        self.stage = 1
        self._bill_all_modules(replace=True)
        self._build_optimizers()

    def frozen_source_drift(self):
        if self.has_frozen_source and self.encoder is not None and self.frozen_encoder_snap is not None:
            return float(max_param_drift(self.encoder, self.frozen_encoder_snap))
        return 0.0

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        if self.stage == 0 or self.dyn is None:
            return {"steps": 0, "loss_start": 0.0, "loss_end": 0.0, "base_drift": 0.0}

        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.dyn)
        for p in self.dyn.parameters():
            p.requires_grad_(False)
        self.dyn.eval()

        self.shift_d_res = ResidualShiftDynamics(
            self.z_dim + self.act_dim, self.z_dim, hidden=128
        ).to(self.device)
        ok, why, bits = self.bill_module(
            "shift_d_res", self.shift_d_res, replace_rid="shift_d_res", tier="topology"
        )
        if not ok:
            raise RuntimeError(f"Failed to bill shift_d_res: {why}")

        use_fused = self.device.type == "cuda"
        opt = torch.optim.AdamW(self.shift_d_res.parameters(), lr=3e-4, weight_decay=0.0, fused=use_fused)
        amp_enabled = self.device.type == "cuda"
        losses = []

        for _ in range(int(steps)):
            obs_u8, acts, _ = replay.sample_sequences(batch_size, 1, self.device)
            obs = mask_frames_gpu(obs_u8, self.mask_8x8_t)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=get_amp_dtype(self.device) or torch.float32, enabled=amp_enabled):
                with torch.no_grad():
                    z0 = self._encode(obs[:, 0])
                    z1_tgt = self._encode(obs[:, 1])
                    base_logits = self.dyn.forward_logits(z0, acts[:, 0])
                res_logits = self.shift_d_res(torch.cat([z0, acts[:, 0]], dim=-1))
                z1_pred = self.simnorm(base_logits + res_logits)
                loss = F.mse_loss(z1_pred.float(), z1_tgt.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.shift_d_res.parameters(), self.grad_clip)
            opt.step()
            losses.append(float(loss.detach().item()))

        return {
            "steps": int(steps),
            "loss_start": float(losses[0]) if losses else 0.0,
            "loss_end": float(losses[-1]) if losses else 0.0,
            "base_drift": float(self.base_dynamics_drift()),
            "shift_bits": int(bits),
        }

    def base_dynamics_drift(self):
        if self.base_dyn_snap is not None and self.dyn is not None:
            return float(max_param_drift(self.dyn, self.base_dyn_snap))
        return 0.0
