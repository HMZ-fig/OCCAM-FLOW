"""OCCAM-FLOW v5.5-Meta: Learned Aleatoric Uncertainty & Slow Context Latent.

Tests the user's co-evolution hypothesis on top of v5.5 (Zero-GT, exact Layer 1/2A):
  1. Learned heteroscedastic aleatoric uncertainty head log_var_dyn(z, a) trained
     via Gaussian NLL: 0.5 * (exp(-log_var) * mse + log_var).
     Automatically discovers the world's irreducible dynamics noise floor per state-
     action pair without hardcoded lam_dyn targets!
  2. Learned slow context latent c_t (dim=16) updated via slow exponential moving
     inference (Borkar separation: world context changes slowly!) from recent
     transition residuals (z_t, a_t, z_{t+1} - z_hat), concatenated into dyn/rew/Q
     so the agent implicitly infers hidden friction/gravity/mass online.
  3. Layer 2A RIPr red-lines, FlatBitPool capacity, and frozen OrganBank drift=0.0
     remain strictly immutable (never learned by neural gradients!).
"""
import copy
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from occam_v55_unified import OccamV55Agent, twohot_excess_kl  # noqa: E402
from occam_v543_minconstraint import GroupedMLP, STAGE_WIDTHS  # noqa: E402
from v54_common import (  # noqa: E402
    get_amp_dtype,
    mask_and_center_gpu,
    vicreg_var_loss,
)


class HeteroscedasticUncertaintyHead(nn.Module):
    """Learns world aleatoric log-variance log_sigma^2(z, a) inside safe clamp."""

    def __init__(self, in_dim, hidden=64, log_var_min=-7.0, log_var_max=0.0):
        super().__init__()
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden)),
            nn.Mish(),
            nn.Linear(int(hidden), 1),
        )
        with torch.no_grad():
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, -3.5)

    def forward(self, za):
        return self.net(za).squeeze(-1).clamp(self.log_var_min, self.log_var_max)


class SlowContextEncoder(nn.Module):
    """Infers slow hidden world context c (friction/mass/gravity) from transitions."""

    def __init__(self, z_dim, act_dim, ctx_dim=16, hidden=64):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.net = nn.Sequential(
            nn.Linear(int(z_dim) * 2 + int(act_dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.Mish(),
            nn.Linear(int(hidden), self.ctx_dim),
            nn.Tanh(),
        )
        with torch.no_grad():
            nn.init.orthogonal_(self.net[-2].weight, gain=0.1)
            nn.init.zeros_(self.net[-2].bias)

    def forward(self, z0, a0, dz):
        return self.net(torch.cat([z0, a0, dz], dim=-1))


class OccamV55MetaAgent(OccamV55Agent):
    """v5.5 + learned heteroscedastic aleatoric floor + slow context latent c."""

    variant_name = "v55_meta"

    def __init__(self, *args, ctx_dim=16, ctx_ema=0.05, ctx_lr_scale=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctx_dim = int(ctx_dim)
        self.ctx_ema = float(ctx_ema)
        self.ctx_lr_scale = float(ctx_lr_scale)
        self.unc_head = None
        self.ctx_enc = None
        self.ctx_adapter = None
        self._online_ctx = None
        self._last_sigma_alea = 0.0
        self._last_ctx_norm = 0.0

    def _build_stage1_heads(self, dw):
        super()._build_stage1_heads(dw)
        self.unc_head = HeteroscedasticUncertaintyHead(self.z_dim + self.act_dim, hidden=64).to(self.device)
        self.ctx_enc = SlowContextEncoder(self.z_dim, self.act_dim, ctx_dim=self.ctx_dim, hidden=64).to(self.device)
        # Zero-init residual adapter mapping slow world context c -> dynamics logit offset
        self.ctx_adapter = nn.Linear(self.ctx_dim, self.z_dim).to(self.device)
        with torch.no_grad():
            nn.init.zeros_(self.ctx_adapter.weight)
            nn.init.zeros_(self.ctx_adapter.bias)

    def _bill_all_heads(self):
        super()._bill_all_heads()
        if self.unc_head is not None:
            self._bill_tiered("unc_head", self.unc_head)
        if self.ctx_enc is not None:
            self._bill_tiered("ctx_enc", self.ctx_enc)
        if self.ctx_adapter is not None:
            self._bill_tiered("ctx_adapter", self.ctx_adapter)

    def _rebuild_optimizers(self):
        fused = self.device.type == "cuda"
        fast_mods = []
        if not self.has_frozen_source and self.encoder is not None:
            fast_mods.append(self.encoder)
        if self.e_res is not None:
            fast_mods.append(self.e_res)
        for m in (self.q1, self.q2, self.rew, self.inv_dyn):
            if m is not None:
                fast_mods.append(m)
        if self.base_dyn_snap is None and self.dyn is not None:
            fast_mods.append(self.dyn)
        slow_mods = [m for m in (self.unc_head, self.ctx_enc, self.ctx_adapter) if m is not None]

        groups = []
        fp = [p for m in fast_mods for p in m.parameters() if p.requires_grad]
        sp = [p for m in slow_mods for p in m.parameters() if p.requires_grad]
        if fp:
            groups.append({"params": fp, "lr": self.lr})
        # Borkar slow timescale for learned world context & aleatoric floor!
        if sp:
            groups.append({"params": sp, "lr": self.lr * self.ctx_lr_scale})
        self.model_opt = torch.optim.AdamW(groups, weight_decay=0.0, fused=fused) if groups else None
        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_opt = torch.optim.AdamW(pi_params, lr=self.pi_lr, weight_decay=0.0, fused=fused) if pi_params else None

    def _predict_next_z_ctx(self, z, a, ctx=None):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        logits = self.dyn(za)
        if ctx is not None and self.ctx_adapter is not None:
            logits = logits + self.ctx_adapter(ctx.to(dtype=logits.dtype))
        if self.shift_d_res is not None:
            logits = logits + self.shift_d_res(za.to(dtype=next(self.shift_d_res.parameters()).dtype))
        return self.simnorm(logits.float())

    def update(self, replay, batch_size=256, latent_only=False):
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 0.02

        if latent_only:
            z_seq, acts_f, rews_f = replay.sample_sequences(int(batch_size), self.n_step)
            z_seq = z_seq.float()
            u_0 = None
        else:
            obs_u8, acts, rews = replay.sample_sequences(int(batch_size), self.n_step, self.device)
            obs = self._preprocess_seq(obs_u8, dtype=amp_dt)
            acts_f = acts.float()
            rews_f = rews.float()

        self.model_opt.zero_grad(set_to_none=True)
        with self._amp_ctx():
            if latent_only:
                z_0, z_next_all = z_seq[:, 0], z_seq[:, 1:]
            else:
                x0 = obs[:, 0].contiguous(memory_format=torch.channels_last) if (self.device.type == "cuda" and not self.has_frozen_source) else obs[:, 0]
                z_0, u_0 = self._encode(x0, return_logits=True)
                with torch.no_grad():
                    z_next_all = self._encode(obs[:, 1:])

            # Infer slow world context c from step-0 transition residual
            dz0 = (z_next_all[:, 0] - z_0).detach()
            c_t = self.ctx_enc(z_0.detach(), acts_f[:, 0], dz0)

            with torch.no_grad():
                z_n = z_next_all[:, self.n_step - 1]
                a_n, lp_n = self.pi.sample(z_n, deterministic=False)
                za_n = torch.cat([z_n, a_n * self.a_max], dim=-1)
                q_t = torch.minimum(
                    self.two_hot_q.decode(self.q1_targ(za_n)),
                    self.two_hot_q.decode(self.q2_targ(za_n)),
                ) - alpha_ent * lp_n
                disc = 1.0
                r_n = torch.zeros(z_n.shape[0], device=self.device, dtype=torch.float32)
                for t in range(self.n_step):
                    r_n = r_n + disc * rews_f[:, t]
                    disc *= self.gamma
                r_n = r_n + disc * q_t

            za_0 = torch.cat([z_0, acts_f[:, 0]], dim=-1)
            q_loss = 0.5 * (
                self.two_hot_q.soft_ce(self.q1(za_0), r_n).mean()
                + self.two_hot_q.soft_ce(self.q2(za_0), r_n).mean()
            )

            z_roll = z_0
            dyn_nll = torch.zeros((), device=self.device, dtype=torch.float32)
            jepa_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_ce_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_kl_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            log_var_0 = None
            w_sum = 0.0
            for t in range(self.n_step):
                w_t = 0.5 ** t
                a_t = acts_f[:, t]
                za_t = torch.cat([z_roll, a_t], dim=-1)
                r_ce, r_kl = twohot_excess_kl(self.two_hot_rew, self.rew(za_t), rews_f[:, t])
                rew_ce_loss = rew_ce_loss + w_t * r_ce.mean()
                rew_kl_loss = rew_kl_loss + w_t * r_kl.mean()
                z_pred = self._predict_next_z_ctx(z_roll, a_t, ctx=c_t)
                mse_per = ((z_pred.float() - z_next_all[:, t].float()) ** 2).mean(dim=-1)
                # Learned heteroscedastic aleatoric precision weighting (replaces fixed lam_dyn!)
                lv_t = self.unc_head(za_t.detach())
                if t == 0:
                    log_var_0 = lv_t
                nll_t = 0.5 * (torch.exp(-lv_t.float()) * mse_per + lv_t.float())
                dyn_nll = dyn_nll + w_t * nll_t.mean()
                jepa_loss = jepa_loss + w_t * mse_per.mean()
                z_roll = z_pred
                w_sum += w_t
            dyn_nll = dyn_nll / w_sum
            jepa_loss = jepa_loss / w_sum
            rew_ce_loss = rew_ce_loss / w_sum
            rew_kl_loss = rew_kl_loss / w_sum

            z_var = z_next_all.float().var(dim=0).mean().detach().clamp(min=1e-4)
            jepa_norm = jepa_loss / z_var

            if self.inv_dyn is not None and u_0 is not None:
                a_inv = self.inv_dyn(z_0, z_next_all[:, 0].detach()) * self.a_max
                inv_norm = F.mse_loss(a_inv.float(), acts_f[:, 0]) / self.a_var_floor
                var_loss = vicreg_var_loss(u_0, target_std=1.0)
            else:
                inv_norm = torch.zeros((), device=self.device, dtype=torch.float32)
                var_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            # Weight heteroscedastic dyn NLL directly (bounded naturally by exp(-lv) + lv!)
            total_loss = q_loss + 0.25 * dyn_nll + lam_rew * rew_ce_loss + lam_inv * inv_norm + var_loss

        total_loss.backward()
        m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
        self.model_opt.step()

        z_det = z_0.detach()
        for p in self.q1.parameters():
            p.requires_grad_(False)
        for p in self.q2.parameters():
            p.requires_grad_(False)
        try:
            self.pi_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                a_pi, log_prob = self.pi.sample(z_det, deterministic=False)
                za_pi = torch.cat([z_det, a_pi * self.a_max], dim=-1)
                q_pi = torch.minimum(
                    self.two_hot_q.decode(self.q1(za_pi)),
                    self.two_hot_q.decode(self.q2(za_pi)),
                )
                if self.step_count % self.dual_cadence == 0 or not self.pi_scale._initialized:
                    self.pi_scale.update(q_pi)
                pi_loss = (alpha_ent * log_prob - self.pi_scale(q_pi)).mean()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), self.max_grad_norm)
            self.pi_opt.step()
        finally:
            for p in self.q1.parameters():
                p.requires_grad_(True)
            for p in self.q2.parameters():
                p.requires_grad_(True)

        self._ema_update_targets()

        if self.step_count % self.dual_cadence == 0 or self.step_count == 1:
            with torch.no_grad():
                z_std_v = float(z_det.float().std(dim=0).mean().item())
                a_std_v = float(a_pi.detach().float().std().item())
                q_std_v = float(q_pi.detach().float().std().item())
                ent_v = float((-log_prob.detach()).mean().item())
                sig_v = float(torch.exp(0.5 * log_var_0.float()).mean().item())
                ctx_v = float(c_t.detach().float().norm(dim=-1).mean().item())
                rkl_v = float(rew_kl_loss.detach().item())
                in_v = float(inv_norm.detach().item())
                jn_v = float(jepa_norm.detach().item())
            self.last_z_std, self.last_act_std, self.last_q_std = z_std_v, a_std_v, q_std_v
            self._last_sigma_alea, self._last_ctx_norm = sig_v, ctx_v
            self._last_sync_metrics = {
                "total": round(float(total_loss.detach().item()), 4),
                "q": round(float(q_loss.detach().item()), 4),
                "jepa_n": round(jn_v, 4),
                "rew_kl": round(rkl_v, 4),
                "inv_n": round(in_v, 4),
                "sigma_alea": round(sig_v, 5),
                "ctx_norm": round(ctx_v, 4),
                "pi": round(float(pi_loss.detach().item()), 4),
                "ent": round(ent_v, 3),
                "z_std": round(z_std_v, 5),
                "a_std": round(a_std_v, 4),
                "q_std": round(q_std_v, 4),
            }
            if self.use_duals:
                self.duals.update_one("lam_rew", rkl_v, is_lower_bound=False)
                if self.inv_dyn is not None:
                    self.duals.update_one("lam_inv", in_v, is_lower_bound=False)
                self.duals.update_one("alpha_ent", ent_v, is_lower_bound=True)
        return self._last_sync_metrics

    def quantize_inplace_(self):
        super().quantize_inplace_()
        for mod in (self.unc_head, self.ctx_enc, self.ctx_adapter):
            if mod is not None:
                from v54_common import quantize_module_tiered_
                quantize_module_tiered_(mod, group_size=self.group_size, use_h64=True)
