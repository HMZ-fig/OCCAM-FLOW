"""OCCAM-FLOW v5.33: DrQ-v2 + Multi-Step JEPA Hybrid Agent.

Consumes only masked raw 64x64x3 RGB frame stacks, own actions, and scalar rewards.
Implements exact lossless GroupedNormAct Net2Wider stage growth (256 -> 384 -> 512),
n=3 distributional TD critics, H=3 latent JEPA auxiliary rollout, continual transfer
with frozen visual encoder + zero-init OrthogonalVisualResidual, and zero-init
ResidualShiftDynamics adaptation.
"""
from contextlib import nullcontext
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


STAGE_WIDTHS = {1: 256, 2: 384, 3: 512}


class PixelEncoder(nn.Module):
    """4-layer strided Conv2d+SiLU encoder emitting pre-SimNorm latent logits."""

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
        self.fc = nn.Linear(1024, self.z_dim)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            feat = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            return self.fc(feat).reshape(b, t, self.z_dim)
        feat = self.conv(x).reshape(x.shape[0], -1)
        return self.fc(feat)


class GroupedMLP(nn.Module):
    """Two-layer MLP with GroupedNormAct supporting exact lossless Net2Wider."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish"):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.norm_act = GroupedNormAct(self.hidden_dim, group_size=self.group_size, act=act)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)

    def forward(self, x):
        return self.fc2(self.norm_act(self.fc1(x)))

    def widen_(self, new_hidden_dim):
        new_h = int(new_hidden_dim)
        self.fc1 = widen_linear_out(self.fc1, new_h, zero_init=False)
        self.norm_act = widen_grouped_norm(self.norm_act, new_h)
        self.fc2 = widen_linear_in(self.fc2, new_h, zero_init=True)
        self.hidden_dim = new_h


class OccamV533Agent(BaseV53Agent):
    """DrQ-v2 (n=3 distributional TD) + H=3 JEPA hybrid agent with exact Net2Wider."""

    variant_name = "v533"

    def __init__(
        self,
        act_dim,
        device="cpu",
        b_core_bits=16_000_000,
        frame_stack=3,
        seed=0,
        group_size=64,
        z_dim=256,
        simnorm_dim=8,
        num_bins=101,
        vmin=-10.0,
        vmax=10.0,
        gamma=0.99,
        tau=0.01,
        n_step=3,
        lr=3e-4,
        enc_lr=1e-4,
        pi_lr=3e-4,
        weight_decay=1e-4,
        max_grad_norm=10.0,
        jepa_coef=10.0,
        rew_coef=1.0,
        target_noise_std=0.2,
        target_noise_clip=0.3,
        std_start=1.0,
        std_end=0.1,
    ):
        super().__init__(
            act_dim=act_dim,
            device=device,
            b_core_bits=b_core_bits,
            frame_stack=frame_stack,
            seed=seed,
            group_size=group_size,
        )
        self.z_dim = int(z_dim)
        self.simnorm_dim = int(simnorm_dim)
        self.num_bins = int(num_bins)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.n_step = int(n_step)
        self.lr = float(lr)
        self.enc_lr = float(enc_lr)
        self.pi_lr = float(pi_lr)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.jepa_coef = float(jepa_coef)
        self.rew_coef = float(rew_coef)
        self.target_noise_std = float(target_noise_std)
        self.target_noise_clip = float(target_noise_clip)
        self.std_start = float(std_start)
        self.std_end = float(std_end)

        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)
        self.two_hot = TwoHotSymLog(self.num_bins, vmin=vmin, vmax=vmax).to(self.device)
        self.pi_scale = RunningScale(tau=0.01, min_scale=1.0)

        # Stage-0 starts with zero allocated neural modules and zero pool bits.
        self.encoder = None
        self.e_res = None
        self.q1 = None
        self.q2 = None
        self.q1_targ = None
        self.q2_targ = None
        self.dyn = None
        self.rew = None
        self.pi = None

        self.model_opt = None
        self.pi_opt = None
        self._head_gen = {}
        self._enc_rid = None
        self._eres_rid = None
        self._shift_gen = 0
        self._shift_rid = None

    def _amp_ctx(self):
        dt = get_amp_dtype(self.device)
        if dt is not None:
            return torch.amp.autocast("cuda", dtype=dt)
        return nullcontext()

    def _bill_versioned(self, key, module, tier="topology", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        ok, why, bits = self.bill_module(
            new_rid, module, replace_rid=prev_rid, tier=tier, frozen=frozen
        )
        if not ok:
            raise RuntimeError(f"FlatBitPool commit failed for {new_rid}: {why} (bits={bits})")
        self._head_gen[key] = new_rid
        return new_rid

    def _encode_logits(self, x):
        if self.has_frozen_source:
            with torch.no_grad():
                base = self.encoder(x)
            if self.e_res is not None:
                return base + self.e_res(x)
            return base
        return self.encoder(x)

    def _encode(self, x):
        return self.simnorm(self._encode_logits(x))

    def _predict_next_z(self, z, a):
        za = torch.cat([z, a], dim=-1)
        logits = self.dyn(za)
        if self.shift_d_res is not None:
            logits = logits + self.shift_d_res(za)
        return self.simnorm(logits)

    def _init_task_heads(self, dw):
        za_dim = self.z_dim + self.act_dim
        self.q1 = GroupedMLP(za_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.q2 = GroupedMLP(za_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.q1_targ = GroupedMLP(za_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.q2_targ = GroupedMLP(za_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.q1_targ.load_state_dict(self.q1.state_dict())
        self.q2_targ.load_state_dict(self.q2.state_dict())
        self.q1_targ.requires_grad_(False)
        self.q2_targ.requires_grad_(False)
        self.dyn = GroupedMLP(za_dim, dw, self.z_dim, group_size=self.group_size, act="mish").to(self.device)
        self.rew = GroupedMLP(za_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.pi = GroupedMLP(self.z_dim, dw, self.act_dim, group_size=self.group_size, act="mish").to(self.device)

    def _bill_task_heads(self):
        for name in ("q1", "q2", "q1_targ", "q2_targ", "dyn", "rew", "pi"):
            self._bill_versioned(name, getattr(self, name), tier="topology", frozen=False)

    def _build_optimizers(self):
        fused = self.device.type == "cuda"
        enc_params = []
        if self.encoder is not None and not self.has_frozen_source:
            enc_params.extend([p for p in self.encoder.parameters() if p.requires_grad])
        if self.e_res is not None:
            enc_params.extend([p for p in self.e_res.parameters() if p.requires_grad])

        head_params = []
        for mod in (self.q1, self.q2, self.dyn, self.rew):
            if mod is not None:
                head_params.extend([p for p in mod.parameters() if p.requires_grad])

        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": self.enc_lr, "weight_decay": self.weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": self.lr, "weight_decay": self.weight_decay})

        self.model_opt = torch.optim.AdamW(groups, lr=self.lr, fused=fused) if groups else None

        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_opt = (
            torch.optim.AdamW(pi_params, lr=self.pi_lr, weight_decay=self.weight_decay, fused=fused)
            if pi_params
            else None
        )

    def sprout_stage(self, target_stage):
        target = int(target_stage)
        if target not in STAGE_WIDTHS:
            raise ValueError(f"Unsupported target_stage={target}; expected one of {sorted(STAGE_WIDTHS)}")
        if target <= self.stage:
            return self.stage

        while self.stage < target:
            nxt = self.stage + 1
            dw = STAGE_WIDTHS[nxt]
            if self.stage == 0:
                self.stage = nxt
                self.encoder = PixelEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
                self._init_task_heads(dw)
                self._bill_versioned("encoder", self.encoder, tier="topology", frozen=False)
                self._bill_task_heads()
                self._build_optimizers()
            else:
                self.stage = nxt
                for name in ("q1", "q2", "q1_targ", "q2_targ", "dyn", "rew", "pi"):
                    mod = getattr(self, name)
                    mod.widen_(dw)
                self.q1_targ.requires_grad_(False)
                self.q2_targ.requires_grad_(False)
                self._bill_task_heads()
                self._build_optimizers()
        return self.stage

    def _exploration_std(self, step, total_steps):
        frac = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
        return self.std_start + (self.std_end - self.std_start) * frac

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or self.encoder is None or self.pi is None:
            return np.zeros(self.act_dim, dtype=np.float32)

        obs_t = torch.as_tensor(obs_stack_u8, device=self.device)
        single = obs_t.ndim == 3
        if single:
            obs_t = obs_t.unsqueeze(0)

        with torch.no_grad():
            x = mask_frames_gpu(obs_t, self.mask_8x8_t)
            z = self._encode(x)
            mu = torch.tanh(self.pi(z)).float()
            if explore:
                std = self._exploration_std(step, total_steps)
                mu = (mu + torch.randn_like(mu) * std).clamp(-1.0, 1.0)
            out = mu[0] if single else mu
        return out.detach().cpu().numpy().astype(np.float32)

    def _ema_update_targets(self):
        one_minus_tau = 1.0 - self.tau
        with torch.no_grad():
            for p, p_t in zip(self.q1.parameters(), self.q1_targ.parameters()):
                p_t.data.mul_(one_minus_tau).add_(p.data, alpha=self.tau)
            for p, p_t in zip(self.q2.parameters(), self.q2_targ.parameters()):
                p_t.data.mul_(one_minus_tau).add_(p.data, alpha=self.tau)

    def update(self, replay, batch_size=256):
        if self.stage == 0 or self.encoder is None or self.model_opt is None:
            raise RuntimeError("Cannot call update() before stage >= 1")

        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), self.n_step, self.device)
        obs = self.aug.shift_seq(mask_frames_gpu(obs_u8, self.mask_8x8_t, dtype=get_amp_dtype(self.device)))
        acts = acts.to(dtype=torch.float32)
        rews = rews.to(dtype=torch.float32)

        # 1. Encoder + Twin Distributional Critics (n=3 TD) + H=3 JEPA World Model
        self.model_opt.zero_grad(set_to_none=True)
        with self._amp_ctx():
            z_0 = self._encode(obs[:, 0])
            with torch.no_grad():
                z_next_all = self._encode(obs[:, 1:])  # (B, H, z_dim)
                z_n = z_next_all[:, self.n_step - 1]
                eps = (
                    torch.randn(z_n.shape[0], self.act_dim, device=self.device, dtype=torch.float32)
                    * self.target_noise_std
                ).clamp(-self.target_noise_clip, self.target_noise_clip)
                a_n = (torch.tanh(self.pi(z_n)).float() + eps).clamp(-1.0, 1.0)
                za_n = torch.cat([z_n.float(), a_n], dim=-1)
                q1_t = self.two_hot.decode(self.q1_targ(za_n.to(dtype=z_n.dtype)))
                q2_t = self.two_hot.decode(self.q2_targ(za_n.to(dtype=z_n.dtype)))
                q_t = torch.minimum(q1_t, q2_t)
                disc = 1.0
                r_n = torch.zeros(z_n.shape[0], device=self.device, dtype=torch.float32)
                for t in range(self.n_step):
                    r_n = r_n + disc * rews[:, t]
                    disc *= self.gamma
                r_n = r_n + disc * q_t

            za_0 = torch.cat([z_0, acts[:, 0].to(dtype=z_0.dtype)], dim=-1)
            q1_logits = self.q1(za_0)
            q2_logits = self.q2(za_0)
            q_loss = 0.5 * (
                self.two_hot.soft_ce(q1_logits, r_n).mean()
                + self.two_hot.soft_ce(q2_logits, r_n).mean()
            )

            z_roll = z_0
            jepa_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            w_sum = 0.0
            for t in range(self.n_step):
                w_t = 0.5 ** t
                a_t = acts[:, t].to(dtype=z_roll.dtype)
                za_t = torch.cat([z_roll, a_t], dim=-1)
                rew_logits_t = self.rew(za_t)
                rew_loss = rew_loss + w_t * self.two_hot.soft_ce(rew_logits_t, rews[:, t]).mean()
                z_pred = self._predict_next_z(z_roll, a_t)
                jepa_loss = jepa_loss + w_t * F.mse_loss(z_pred.float(), z_next_all[:, t].float())
                z_roll = z_pred
                w_sum += w_t
            jepa_loss = jepa_loss / w_sum
            rew_loss = rew_loss / w_sum

            total_loss = q_loss + self.jepa_coef * jepa_loss + self.rew_coef * rew_loss

        total_loss.backward()
        model_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(model_params, self.max_grad_norm)
        self.model_opt.step()

        # 2. Actor Update (RunningScale P95-P5 normalized min-Q)
        z_0_det = z_0.detach()
        for p in self.q1.parameters():
            p.requires_grad_(False)
        for p in self.q2.parameters():
            p.requires_grad_(False)
        try:
            self.pi_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                a_pi = torch.tanh(self.pi(z_0_det))
                za_pi = torch.cat([z_0_det, a_pi.to(dtype=z_0_det.dtype)], dim=-1)
                q1_pi = self.two_hot.decode(self.q1(za_pi))
                q2_pi = self.two_hot.decode(self.q2(za_pi))
                q_pi = torch.minimum(q1_pi, q2_pi)
                self.pi_scale.update(q_pi)
                pi_loss = -self.pi_scale(q_pi).mean()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), self.max_grad_norm)
            self.pi_opt.step()
        finally:
            for p in self.q1.parameters():
                p.requires_grad_(True)
            for p in self.q2.parameters():
                p.requires_grad_(True)

        # 3. EMA Target Critic Update
        self._ema_update_targets()

        return {
            "total": float(total_loss.detach().item()),
            "q": float(q_loss.detach().item()),
            "jepa": float(jepa_loss.detach().item()),
            "rew": float(rew_loss.detach().item()),
            "pi": float(pi_loss.detach().item()),
        }

    def save_organ_bank(self, path):
        if self.encoder is None:
            raise RuntimeError("Cannot save organ bank before encoder is initialized")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder_state_dict": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
            "z_dim": int(self.z_dim),
            "in_ch": int(self.in_ch),
            "variant_name": self.variant_name,
        }
        torch.save(payload, str(out_path))
        return str(out_path)

    def load_organ_bank(self, path):
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        if int(payload["z_dim"]) != self.z_dim:
            raise ValueError(f"Organ bank z_dim={payload['z_dim']} != agent z_dim={self.z_dim}")
        if int(payload["in_ch"]) != self.in_ch:
            raise ValueError(f"Organ bank in_ch={payload['in_ch']} != agent in_ch={self.in_ch}")

        self.organ_bank_meta = {
            "z_dim": int(payload["z_dim"]),
            "in_ch": int(payload["in_ch"]),
            "variant_name": str(payload.get("variant_name", "")),
        }
        self.encoder = PixelEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
        self.encoder.load_state_dict(payload["encoder_state_dict"])
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.frozen_encoder_snap = snapshot_params(self.encoder)
        self.has_frozen_source = True

        self.e_res = OrthogonalVisualResidual(self.in_ch, self.z_dim, width=32).to(self.device)
        self.stage = 1
        self._init_task_heads(STAGE_WIDTHS[1])

        self._bill_versioned("encoder", self.encoder, tier="topology", frozen=True)
        self._bill_versioned("e_res", self.e_res, tier="topology", frozen=False)
        self._bill_task_heads()
        self._build_optimizers()
        return self.stage

    def frozen_source_drift(self):
        if self.has_frozen_source and self.encoder is not None:
            return max_param_drift(self.encoder, self.frozen_encoder_snap)
        return 0.0

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        if self.dyn is None or self.encoder is None:
            raise RuntimeError("Cannot adapt dynamics shift before stage >= 1")

        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.dyn)
        self.dyn.eval()
        self.dyn.requires_grad_(False)

        self.shift_d_res = ResidualShiftDynamics(
            self.z_dim + self.act_dim, self.z_dim, hidden=128
        ).to(self.device)
        self._bill_versioned("shift_d_res", self.shift_d_res, tier="topology", frozen=False)

        opt = torch.optim.AdamW(
            self.shift_d_res.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            fused=(self.device.type == "cuda"),
        )
        losses = []
        for _ in range(int(steps)):
            obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
            obs = self.aug.shift_seq(mask_frames_gpu(obs_u8, self.mask_8x8_t, dtype=get_amp_dtype(self.device)))
            a_0 = acts[:, 0].to(dtype=torch.float32)
            with torch.no_grad():
                z_0 = self._encode(obs[:, 0]).float()
                z_1_tgt = self._encode(obs[:, 1]).float()
                za_0 = torch.cat([z_0, a_0], dim=-1)
                base_logits = self.dyn(za_0).float()

            opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                z_1_pred = self.simnorm(base_logits + self.shift_d_res(za_0))
                loss = F.mse_loss(z_1_pred.float(), z_1_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.shift_d_res.parameters(), self.max_grad_norm)
            opt.step()
            losses.append(float(loss.detach().item()))

        self._build_optimizers()
        return {
            "steps": int(steps),
            "loss_start": float(losses[0]) if losses else 0.0,
            "loss_end": float(losses[-1]) if losses else 0.0,
            "base_drift": float(self.base_dynamics_drift()),
        }

    def base_dynamics_drift(self):
        if self.base_dyn_snap and self.dyn is not None:
            return max_param_drift(self.dyn, self.base_dyn_snap)
        return 0.0

    def quantize_inplace_(self):
        total_bits = 0
        total_weights = 0
        total_scales = 0
        for mod in (
            self.encoder,
            self.e_res,
            self.q1,
            self.q2,
            self.q1_targ,
            self.q2_targ,
            self.dyn,
            self.rew,
            self.pi,
            self.shift_d_res,
        ):
            if mod is not None:
                b, nw, ns = quantize_module_group_int4_(mod, group_size=self.group_size)
                total_bits += b
                total_weights += nw
                total_scales += ns
        return {
            "total_bits": int(total_bits),
            "total_weights": int(total_weights),
            "total_scales": int(total_scales),
        }
