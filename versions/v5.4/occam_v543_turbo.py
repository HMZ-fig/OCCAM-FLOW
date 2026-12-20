"""OCCAM-FLOW v5.43-Turbo: High-Throughput GPU Subclass (Zero Theory Drift).

Speed upgrades over v5.43 (strictly Zero-GT, exact same Layer 1/2A/2B contracts):
  1. Zero per-step host syncs: caches scalar telemetry on GPU and syncs only every
     dual_cadence=50 updates (eliminates 11 CUDA pipeline flushes per update!).
  2. channels_last memory format for Conv2d on Turing/Ampere Tensor Cores.
  3. Batched act_batch(obs_u8_nchw) for parallel multi-env collection & eval.
  4. Optional T-B two-phase OrganBank freeze (freeze_encoder_to_bank_ + pure VRAM
     SimNorm(8) latent sequence updates: 0 Conv2d, 0 RandomShiftAug, 0.0 drift!).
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
import torch.nn.functional as F  # noqa: E402

from occam_v543_minconstraint import OccamV543Agent  # noqa: E402
from v54_common import (  # noqa: E402
    fisher_mixed_bit_select,
    get_amp_dtype,
    mask_and_center_gpu,
    quantize_module_tiered_,
    snapshot_params,
    vicreg_var_loss,
)


class GpuLatentRingBuffer:
    """VRAM-resident frozen-encoder SimNorm(8) ring buffer (T-B fast path).

    Stores fp16 (or uint4-packed) z vectors with episode-safe H-step sampling.
    At capacity=150,000, z_dim=256 fp16 = 76.8 MB (24x smaller than 1.85 GB RGB);
    uint4-equivalent packed simplex = 16.8 MB (109.7x smaller!).
    """

    def __init__(self, capacity=150_000, z_dim=256, act_dim=1, device="cuda"):
        self.capacity = int(capacity)
        self.z_dim = int(z_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        self.z_buf = torch.empty((self.capacity, self.z_dim), dtype=torch.float16, device=self.device)
        self.actions = torch.zeros((self.capacity, self.act_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=self.device)
        self.ep_ids = torch.full((self.capacity,), -1, dtype=torch.int32, device=self.device)
        self.dones = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)
        self.idx = 0
        self.size = 0
        self.cur_ep = 0

    def billed_bits_uint4(self):
        # Exact SimNorm(8) delta^7 packed billing: 7*4 = 28 bits/group
        n_groups = self.z_dim // 8
        return self.size * (n_groups * 7 * 4 + self.act_dim * 32 + 32)

    def add_episode_start(self, z_vec):
        self.cur_ep += 1
        self.z_buf[self.idx].copy_(z_vec.to(dtype=torch.float16).reshape(-1))
        self.actions[self.idx].zero_()
        self.rewards[self.idx] = 0.0
        self.ep_ids[self.idx] = self.cur_ep
        self.dones[self.idx] = False
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(self, z_next, action, reward, done=False):
        prev_idx = (self.idx - 1) % self.capacity
        self.actions[prev_idx].copy_(torch.as_tensor(action, dtype=torch.float32, device=self.device))
        self.rewards[prev_idx] = float(reward)
        self.dones[prev_idx] = bool(done)
        self.z_buf[self.idx].copy_(z_next.to(dtype=torch.float16).reshape(-1))
        self.actions[self.idx].zero_()
        self.rewards[self.idx] = 0.0
        self.ep_ids[self.idx] = self.cur_ep
        self.dones[self.idx] = False
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_sequences(self, batch_size, horizon):
        b, h = int(batch_size), int(horizon)
        cap = self.capacity
        full = self.size == cap
        max_hi = self.size - (h + 1)
        d_off = torch.arange(h, device=self.device).unsqueeze(0)
        t_off = torch.arange(h + 1, device=self.device).unsqueeze(0)
        starts = torch.empty(b, dtype=torch.long, device=self.device)
        filled = 0
        for _ in range(100):
            need = b - filled
            draw = need * 4 + 16
            if full:
                cand = torch.randint(0, cap, (draw,), device=self.device)
                ok = ((self.idx - cand) % cap) > h if self.idx > 0 else (cand + h) < cap
                end_p = (cand + h) % cap
            else:
                cand = torch.randint(0, max_hi, (draw,), device=self.device)
                ok = torch.ones(draw, dtype=torch.bool, device=self.device)
                end_p = cand + h
            es = self.ep_ids[cand]
            ok &= (es > 0) & (es == self.ep_ids[end_p])
            if ok.any():
                c_ok = cand[ok]
                no_done = ~self.dones[(c_ok.unsqueeze(1) + d_off) % cap].any(dim=1)
                valid = c_ok[no_done]
                take = min(need, int(valid.numel()))
                if take > 0:
                    starts[filled : filled + take] = valid[:take]
                    filled += take
                    if filled >= b:
                        break
        if filled < b:
            starts = starts[torch.arange(b, device=self.device) % max(1, filled)]
        z_seq = self.z_buf[(starts.unsqueeze(1) + t_off) % cap]
        a_idx = (starts.unsqueeze(1) + d_off) % cap
        return z_seq, self.actions[a_idx], self.rewards[a_idx]


class OccamV543TurboAgent(OccamV543Agent):
    """High-throughput GPU variant of OccamV543Agent (0 per-step host syncs)."""

    variant_name = "v543_turbo"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_sync_metrics = {
            "total": 0.0, "q": 0.0, "jepa": 0.0, "rew": 0.0,
            "inv": 0.0, "var": 0.0, "pi": 0.0, "ent": 0.0,
            "z_std": 0.0, "a_std": 0.0, "q_std": 0.0,
        }
        self._enc_frozen_for_latent_replay = False

    def sprout_stage(self, target_stage):
        res = super().sprout_stage(target_stage)
        if self.device.type == "cuda" and self.encoder is not None:
            self.encoder.conv.to(memory_format=torch.channels_last)
        return res

    def _encode_batch_fast(self, x):
        if x.ndim == 4 and self.device.type == "cuda" and not self.has_frozen_source:
            x = x.contiguous(memory_format=torch.channels_last)
        return self._encode(x, return_logits=True)

    @torch.no_grad()
    def act_batch(self, obs_batch_u8, explore=True, return_z=False):
        """Batched action selection for N parallel environments in 1 GPU launch."""
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            n = int(obs_batch_u8.shape[0])
            acts = np.zeros((n, self.act_dim), dtype=np.float32)
            return (acts, None) if return_z else acts
        obs_t = torch.as_tensor(obs_batch_u8, device=self.device)
        x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        with self._amp_ctx():
            z = self._encode(x)
            a, _ = self.pi.sample(z, deterministic=(not explore))
            out = a.clamp(-1.0, 1.0)
        acts_np = out.float().cpu().numpy().astype(np.float32)
        if return_z:
            return acts_np, z.detach()
        return acts_np

    @torch.no_grad()
    def encode_u8_to_z(self, obs_u8_tensor):
        x = mask_and_center_gpu(obs_u8_tensor.to(self.device), self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        with self._amp_ctx():
            return self._encode(x)

    def freeze_encoder_to_bank_(self):
        """T-B Phase 2: freeze encoder in-place to int4+H64 OrganBank (0.0 drift)."""
        if self._enc_frozen_for_latent_replay:
            return self.get_budget_stats()
        quantize_module_tiered_(self.encoder, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()
        self.frozen_banks = [self.encoder]
        self.frozen_bank_snaps = [snapshot_params(self.encoder)]
        self.frozen_encoder_snap = self.frozen_bank_snaps[0]
        self.has_frozen_source = True
        self._enc_frozen_for_latent_replay = True
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def update(self, replay, batch_size=512, latent_only=False):
        """Zero-sync GPU update supporting both raw-pixel and VRAM latent replay."""
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 2.0
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 0.01

        if latent_only:
            z_seq, acts_f, rews_f = replay.sample_sequences(int(batch_size), self.n_step)
            z_seq = z_seq.float()
            u_0 = None
        else:
            obs_u8, acts, rews = replay.sample_sequences(int(batch_size), self.n_step, self.device)
            obs = self.aug.shift_seq(mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt))
            acts_f = acts.float()
            rews_f = rews.float()

        # 1. Model / Critic / JEPA update (0 host syncs!)
        self.model_opt.zero_grad(set_to_none=True)
        with self._amp_ctx():
            if latent_only:
                z_0 = z_seq[:, 0]
                z_next_all = z_seq[:, 1:]
            else:
                z_0, u_0 = self._encode_batch_fast(obs[:, 0])
                with torch.no_grad():
                    z_next_all = self._encode(obs[:, 1:])

            with torch.no_grad():
                z_n = z_next_all[:, self.n_step - 1]
                a_n, lp_n = self.pi.sample(z_n, deterministic=False)
                za_n = torch.cat([z_n, a_n], dim=-1)
                q1_t = self.two_hot.decode(self.q1_targ(za_n))
                q2_t = self.two_hot.decode(self.q2_targ(za_n))
                q_t = torch.minimum(q1_t, q2_t) - alpha_ent * lp_n
                disc = 1.0
                r_n = torch.zeros(z_n.shape[0], device=self.device, dtype=torch.float32)
                for t in range(self.n_step):
                    r_n = r_n + disc * rews_f[:, t]
                    disc *= self.gamma
                r_n = r_n + disc * q_t

            za_0 = torch.cat([z_0, acts_f[:, 0]], dim=-1)
            q_loss = 0.5 * (
                self.two_hot.soft_ce(self.q1(za_0), r_n).mean()
                + self.two_hot.soft_ce(self.q2(za_0), r_n).mean()
            )

            z_roll = z_0
            jepa_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            w_sum = 0.0
            for t in range(self.n_step):
                w_t = 0.5 ** t
                a_t = acts_f[:, t]
                za_t = torch.cat([z_roll, a_t], dim=-1)
                rew_loss = rew_loss + w_t * self.two_hot.soft_ce(self.rew(za_t), rews_f[:, t]).mean()
                z_pred = self._predict_next_z(z_roll, a_t)
                jepa_loss = jepa_loss + w_t * F.mse_loss(z_pred.float(), z_next_all[:, t].float())
                z_roll = z_pred
                w_sum += w_t
            jepa_loss = jepa_loss / w_sum
            rew_loss = rew_loss / w_sum

            if u_0 is not None:
                a_inv = self.inv_dyn(z_0, z_next_all[:, 0].detach())
                inv_loss = F.mse_loss(a_inv.float(), acts_f[:, 0])
                var_loss = vicreg_var_loss(u_0, target_std=1.0)
            else:
                inv_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                var_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            total_loss = q_loss + lam_dyn * jepa_loss + lam_rew * rew_loss + lam_inv * inv_loss + var_loss

        total_loss.backward()
        m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
        self.model_opt.step()

        # 2. Actor update
        z_det = z_0.detach()
        for p in self.q1.parameters():
            p.requires_grad_(False)
        for p in self.q2.parameters():
            p.requires_grad_(False)
        try:
            self.pi_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                a_pi, log_prob = self.pi.sample(z_det, deterministic=False)
                za_pi = torch.cat([z_det, a_pi], dim=-1)
                q1_pi = self.two_hot.decode(self.q1(za_pi))
                q2_pi = self.two_hot.decode(self.q2(za_pi))
                q_pi = torch.minimum(q1_pi, q2_pi)
                # Update RunningScale only at dual cadence (saves per-step quantile GPU sync!)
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

        # Sync telemetry to CPU ONLY once every dual_cadence updates!
        if self.step_count % self.dual_cadence == 0 or self.step_count == 1:
            with torch.no_grad():
                z_std_v = float(z_det.float().std(dim=0).mean().item())
                a_std_v = float(a_pi.detach().float().std().item())
                q_std_v = float(q_pi.detach().float().std().item())
                ent_v = float((-log_prob.detach()).mean().item())
                tot_v = float(total_loss.detach().item())
                q_v = float(q_loss.detach().item())
                j_v = float(jepa_loss.detach().item())
                r_v = float(rew_loss.detach().item())
                i_v = float(inv_loss.detach().item())
                v_v = float(var_loss.detach().item())
                p_v = float(pi_loss.detach().item())
            self.last_z_std = z_std_v
            self.last_act_std = a_std_v
            self.last_q_std = q_std_v
            self._last_sync_metrics = {
                "total": round(tot_v, 4), "q": round(q_v, 4), "jepa": round(j_v, 5),
                "rew": round(r_v, 4), "inv": round(i_v, 4), "var": round(v_v, 4),
                "pi": round(p_v, 4), "ent": round(ent_v, 3),
                "z_std": round(z_std_v, 5), "a_std": round(a_std_v, 4), "q_std": round(q_std_v, 4),
            }
            if self.use_duals:
                self.duals.update_one("lam_dyn", j_v, is_lower_bound=False)
                self.duals.update_one("lam_rew", r_v, is_lower_bound=False)
                if not latent_only:
                    self.duals.update_one("lam_inv", i_v, is_lower_bound=False)
                self.duals.update_one("alpha_ent", ent_v, is_lower_bound=True)
                util = float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits))
                self.duals.update_one("lam_bits", util, is_lower_bound=False)
                if self.step_count % (self.dual_cadence * 4) == 0:
                    self.last_bit_map = fisher_mixed_bit_select(
                        self.q1, self.model_opt, lam_bits=self.duals.get("lam_bits"), group_size=self.group_size
                    )

        return self._last_sync_metrics
