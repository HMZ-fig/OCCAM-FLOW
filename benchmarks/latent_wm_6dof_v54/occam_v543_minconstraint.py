"""OCCAM-FLOW v5.43: Theory-Derived Minimal-Constraint World Model.

Integrates all 4 theory tracks (T-A..T-D) + fixes v5.3's z_std=2e-5 collapse:
  - AntiCollapseEncoder (centered [-1,1] masked input, GroupNorm+SiLU, ortho init,
    LayerNorm pre-SimNorm(8) logits) + InverseDynamicsHead + VICReg variance hinge.
  - Squashed-Gaussian policy with DualMirrorController adaptive alpha_ent (prevents
    tanh saturation lockup).
  - TwoHotSymLog(101, -5.0, 5.0) (2x resolution at 0 extra bits) + n=3-step Twin-Q
    + H=3 JEPA latent consistency world model.
  - QuaRot block-diagonal H_64 rotation + Tier-1 int8 quantization (0 extra bits on
    Tier-3 H_64; exact flat-pool accounting incl. target critics & norm params).
  - Minimal-constraint DualMirrorController (lam_dyn, lam_rew, lam_inv, alpha_ent,
    lam_bits), EndogenousGrowthGate (LedgerJ.zone + PrimalDualAccuracyPressure),
    OnlineShiftDetector (RestartSupermartingaleR Bernoulli e-variable + epoch),
    and multi-organ FixedShareOrganRouter (0.0 drift per frozen bank).
"""
from contextlib import nullcontext
import copy
import math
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

from v54_common import (  # noqa: E402
    AntiCollapseEncoder,
    BaseV54Agent,
    FixedShareOrganRouter,
    FlowRecord,
    GroupedNormAct,
    InverseDynamicsHead,
    OrthogonalVisualResidual,
    ResidualShiftDynamics,
    RunningScale,
    SimNorm,
    TwoHotSymLog,
    count_module_tiered_bits,
    fisher_mixed_bit_select,
    get_amp_dtype,
    mask_and_center_gpu,
    max_param_drift,
    quantize_module_tiered_,
    snapshot_params,
    vicreg_var_loss,
    widen_grouped_norm,
    widen_linear_in,
    widen_linear_out,
)


STAGE_WIDTHS = {1: 256, 2: 384, 3: 512}


class GroupedMLP(nn.Module):
    """Single-hidden-layer GroupedNormAct(64) MLP supporting lossless Net2Wider."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish"):
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.norm_act = GroupedNormAct(int(hidden_dim), group_size=int(group_size), act=act)
        self.fc2 = nn.Linear(int(hidden_dim), int(out_dim))

    def forward(self, x):
        return self.fc2(self.norm_act(self.fc1(x)))

    def widen_to_(self, new_hidden):
        self.fc1 = widen_linear_out(self.fc1, new_hidden, zero_init=False)
        self.norm_act = widen_grouped_norm(self.norm_act, new_hidden)
        self.fc2 = widen_linear_in(self.fc2, new_hidden, zero_init=True)
        return self


class SquashedGaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian actor preventing tanh saturation via adaptive entropy."""

    def __init__(self, in_dim, hidden_dim, act_dim, group_size=64, log_std_min=-5.0, log_std_max=1.5):
        super().__init__()
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mlp = GroupedMLP(in_dim, hidden_dim, self.act_dim * 2, group_size=group_size, act="mish")
        with torch.no_grad():
            nn.init.orthogonal_(self.mlp.fc2.weight, gain=0.05)
            nn.init.zeros_(self.mlp.fc2.bias)

    def forward(self, z):
        out = self.mlp(z)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, z, deterministic=False):
        mean, log_std = self.forward(z)
        if deterministic:
            return torch.tanh(mean.float()), torch.zeros(mean.shape[:-1], device=mean.device, dtype=torch.float32)
        std = torch.exp(log_std.float())
        dist = torch.distributions.Normal(mean.float(), std)
        raw = dist.rsample()
        act = torch.tanh(raw)
        log_prob = dist.log_prob(raw) - torch.log((1.0 - act * act).clamp(min=1e-6))
        return act, log_prob.sum(dim=-1)

    def widen_to_(self, new_hidden):
        self.mlp.widen_to_(new_hidden)
        return self


class OccamV543Agent(BaseV54Agent):
    """Theory-derived minimal-constraint DrQ-v2 + Anti-Collapse JEPA hybrid."""

    variant_name = "v543"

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
        n_step=3,
        gamma=0.99,
        tau=0.01,
        lr=3e-4,
        pi_lr=3e-4,
        use_duals=True,
    ):
        super().__init__(
            act_dim=act_dim,
            device=device,
            b_core_bits=b_core_bits,
            frame_stack=frame_stack,
            seed=seed,
            group_size=group_size,
            use_duals=use_duals,
        )
        self.z_dim = int(z_dim)
        self.simnorm_dim = int(simnorm_dim)
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.lr = float(lr)
        self.pi_lr = float(pi_lr)
        self.dual_cadence = 50
        self.max_grad_norm = 10.0
        self.num_bins = 101

        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)
        # T-C resolution win: [-6, 6] covers symexp(6)=402 > Q*(ar=2)=200 without clipping!
        self.two_hot = TwoHotSymLog(num_bins=self.num_bins, vmin=-6.0, vmax=6.0).to(self.device)
        self.pi_scale = RunningScale(tau=0.01, min_scale=1.0)
        self.duals.cfg["alpha_ent"]["tgt"] = -0.25 * float(self.act_dim)

        self.encoder = None
        self.e_res = None
        self.q1 = None
        self.q2 = None
        self.q1_targ = None
        self.q2_targ = None
        self.dyn = None
        self.rew = None
        self.inv_dyn = None
        self.pi = None
        self.model_opt = None
        self.pi_opt = None
        self._head_gen = {}
        self.last_bit_map = {}

    def _amp_ctx(self):
        dt = get_amp_dtype(self.device)
        if dt is not None:
            return torch.amp.autocast("cuda", dtype=dt)
        return nullcontext()

    def _bill_tiered(self, key, module, tier1_names=(), tier="topology", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        bits = count_module_tiered_bits(module, tier1_names=tier1_names, group_size=self.group_size)
        rec = FlowRecord(
            rid=new_rid,
            bits=int(bits),
            tier=str(tier),
            active=True,
            frozen=bool(frozen),
            payload={"stage": self.stage, "tier1": list(tier1_names)},
        )
        evict = (prev_rid,) if (prev_rid is not None and prev_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            raise RuntimeError(f"FlatBitPool commit failed for {new_rid}: {why} (bits={bits})")
        self._head_gen[key] = new_rid
        return bits

    def _encode_logits(self, x):
        if self.has_frozen_source and len(self.frozen_banks) > 0:
            with torch.no_grad():
                if len(self.frozen_banks) == 1:
                    base = self.frozen_banks[0](x)
                else:
                    w = self.router.weights()
                    base = sum(float(wj) * b(x) for wj, b in zip(w, self.frozen_banks))
            if self.e_res is not None:
                return base + self.e_res(x)
            return base
        return self.encoder(x)

    def _encode(self, x, return_logits=False):
        logits = self._encode_logits(x)
        z = self.simnorm(logits.float())
        if return_logits:
            return z, logits
        return z

    def _predict_next_z(self, z, a):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        logits = self.dyn(za)
        if self.shift_d_res is not None:
            logits = logits + self.shift_d_res(za.to(dtype=next(self.shift_d_res.parameters()).dtype))
        return self.simnorm(logits.float())

    def _rebuild_optimizers(self):
        fused = self.device.type == "cuda"
        model_mods = []
        if not self.has_frozen_source and self.encoder is not None:
            model_mods.append(self.encoder)
        if self.e_res is not None:
            model_mods.append(self.e_res)
        for m in (self.q1, self.q2, self.rew, self.inv_dyn):
            if m is not None:
                model_mods.append(m)
        if self.base_dyn_snap is None and self.dyn is not None:
            model_mods.append(self.dyn)
        params = [p for m in model_mods for p in m.parameters() if p.requires_grad]
        self.model_opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0, fused=fused) if params else None
        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_opt = torch.optim.AdamW(pi_params, lr=self.pi_lr, weight_decay=0.0, fused=fused) if pi_params else None

    def _build_stage1_heads(self, dw):
        za_dim = self.z_dim + self.act_dim
        self.q1 = GroupedMLP(za_dim, dw, self.num_bins, self.group_size, "mish").to(self.device)
        self.q2 = GroupedMLP(za_dim, dw, self.num_bins, self.group_size, "mish").to(self.device)
        self.q1_targ = copy.deepcopy(self.q1).to(self.device)
        self.q2_targ = copy.deepcopy(self.q2).to(self.device)
        for m in (self.q1_targ, self.q2_targ):
            for p in m.parameters():
                p.requires_grad_(False)
        self.dyn = GroupedMLP(za_dim, dw, self.z_dim, self.group_size, "mish").to(self.device)
        self.rew = GroupedMLP(za_dim, dw, self.num_bins, self.group_size, "mish").to(self.device)
        self.inv_dyn = InverseDynamicsHead(self.z_dim, self.act_dim, hidden=128).to(self.device)
        self.pi = SquashedGaussianPolicy(self.z_dim, dw, self.act_dim, self.group_size).to(self.device)

    def _bill_all_heads(self):
        # T-C Tier-1 int8 on output heads (fc2) & conv.0; Tier-3 int4 on bulk MLPs
        self._bill_tiered("q1", self.q1, tier1_names=("fc2",))
        self._bill_tiered("q2", self.q2, tier1_names=("fc2",))
        self._bill_tiered("q1_targ", self.q1_targ, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("q2_targ", self.q2_targ, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("dyn", self.dyn)
        self._bill_tiered("rew", self.rew, tier1_names=("fc2",))
        self._bill_tiered("inv_dyn", self.inv_dyn)
        self._bill_tiered("pi", self.pi, tier1_names=("mlp.fc2",))

    def estimate_next_stage_bits(self, target_stage):
        if target_stage not in STAGE_WIDTHS or target_stage <= self.stage:
            return int(self.pool.used_bits)
        tmp = copy.deepcopy(self)
        tmp._widen_heads_only(STAGE_WIDTHS[target_stage])
        extra = 0
        for key, mod, t1 in [
            ("q1", tmp.q1, ("fc2",)),
            ("q2", tmp.q2, ("fc2",)),
            ("q1_targ", tmp.q1_targ, ("fc2",)),
            ("q2_targ", tmp.q2_targ, ("fc2",)),
            ("dyn", tmp.dyn, ()),
            ("rew", tmp.rew, ("fc2",)),
            ("inv_dyn", tmp.inv_dyn, ()),
            ("pi", tmp.pi, ("mlp.fc2",)),
        ]:
            old_b = self.pool.records[self._head_gen[key]].bits if key in self._head_gen else 0
            new_b = count_module_tiered_bits(mod, tier1_names=t1, group_size=self.group_size)
            extra += new_b - old_b
        return int(self.pool.used_bits + extra)

    def _widen_heads_only(self, dw):
        self.q1.widen_to_(dw)
        self.q2.widen_to_(dw)
        self.q1_targ.widen_to_(dw)
        self.q2_targ.widen_to_(dw)
        self.dyn.widen_to_(dw)
        self.rew.widen_to_(dw)
        self.pi.widen_to_(dw)
        for m in (self.q1_targ, self.q2_targ):
            for p in m.parameters():
                p.requires_grad_(False)

    def sprout_stage(self, target_stage):
        t = int(target_stage)
        if t not in STAGE_WIDTHS:
            raise ValueError(f"Unsupported stage {t}")
        if t <= self.stage:
            return self.get_budget_stats()
        if self.stage == 0:
            dw = STAGE_WIDTHS[1]
            self.encoder = AntiCollapseEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
            self._bill_tiered("encoder", self.encoder, tier1_names=("conv.0",))
            self._build_stage1_heads(dw)
            self._bill_all_heads()
            self.stage = 1
            self._rebuild_optimizers()
            if t > 1:
                return self.sprout_stage(t)
            return self.get_budget_stats()

        for s in range(self.stage + 1, t + 1):
            dw = STAGE_WIDTHS[s]
            self._widen_heads_only(dw)
            self.stage = s
            self._bill_all_heads()
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            return np.zeros(self.act_dim, dtype=np.float32)
        obs_t = torch.as_tensor(obs_stack_u8, device=self.device)
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(0)
        with torch.no_grad():
            x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=torch.float32)
            z = self._encode(x)
            a, _ = self.pi.sample(z, deterministic=(not explore))
            out = a.squeeze(0).clamp(-1.0, 1.0)
        return out.cpu().numpy().astype(np.float32)

    def _ema_update_targets(self):
        omt = 1.0 - self.tau
        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_targ.parameters()):
                pt.data.mul_(omt).add_(p.data, alpha=self.tau)
            for p, pt in zip(self.q2.parameters(), self.q2_targ.parameters()):
                pt.data.mul_(omt).add_(p.data, alpha=self.tau)

    def update(self, replay, batch_size=256):
        if self.stage == 0 or self.model_opt is None:
            raise RuntimeError("Cannot call update() before stage >= 1")
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), self.n_step, self.device)
        obs = self.aug.shift_seq(mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt))
        acts_f = acts.float()
        rews_f = rews.float()

        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 2.0
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 0.01

        # 1. Encoder + Twin Distributional Critics + H=3 JEPA + Anti-Collapse Anchors
        self.model_opt.zero_grad(set_to_none=True)
        with self._amp_ctx():
            z_0, u_0 = self._encode(obs[:, 0], return_logits=True)
            with torch.no_grad():
                z_next_all = self._encode(obs[:, 1:])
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

            # T-D anti-collapse anchors: inverse dynamics + VICReg variance hinge
            a_inv = self.inv_dyn(z_0, z_next_all[:, 0].detach())
            inv_loss = F.mse_loss(a_inv.float(), acts_f[:, 0])
            var_loss = vicreg_var_loss(u_0, target_std=1.0)

            total_loss = q_loss + lam_dyn * jepa_loss + lam_rew * rew_loss + lam_inv * inv_loss + 1.0 * var_loss

        total_loss.backward()
        m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
        self.model_opt.step()

        # 2. Squashed-Gaussian Policy Update (RunningScale + Adaptive alpha_ent)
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

        with torch.no_grad():
            self.last_z_std = float(z_det.float().std(dim=0).mean().item())
            self.last_act_std = float(a_pi.detach().float().std().item())
            self.last_q_std = float(q_pi.detach().float().std().item())
            ent_est = float((-log_prob.detach()).mean().item())

        # T-D slow dual mirror descent update
        if self.use_duals and (self.step_count % self.dual_cadence == 0):
            self.duals.update_one("lam_dyn", float(jepa_loss.detach().item()), is_lower_bound=False)
            self.duals.update_one("lam_rew", float(rew_loss.detach().item()), is_lower_bound=False)
            self.duals.update_one("lam_inv", float(inv_loss.detach().item()), is_lower_bound=False)
            self.duals.update_one("alpha_ent", ent_est, is_lower_bound=True)
            util = float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits))
            self.duals.update_one("lam_bits", util, is_lower_bound=False)
            if self.step_count % (self.dual_cadence * 4) == 0:
                self.last_bit_map = fisher_mixed_bit_select(
                    self.q1, self.model_opt, lam_bits=self.duals.get("lam_bits"), group_size=self.group_size
                )

        return {
            "total": float(total_loss.detach().item()),
            "q": float(q_loss.detach().item()),
            "jepa": float(jepa_loss.detach().item()),
            "rew": float(rew_loss.detach().item()),
            "inv": float(inv_loss.detach().item()),
            "var": float(var_loss.detach().item()),
            "pi": float(pi_loss.detach().item()),
            "ent": round(ent_est, 3),
            "z_std": round(self.last_z_std, 5),
            "a_std": round(self.last_act_std, 4),
            "q_std": round(self.last_q_std, 4),
        }

    def eval_1step_dyn_mse(self, replay, batch_size=128):
        obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            z0 = self._encode(obs[:, 0])
            z1 = self._encode(obs[:, 1])
            zp = self._predict_next_z(z0, acts[:, 0].float())
            return float(F.mse_loss(zp, z1).item())

    def eval_val_nll(self, replay, batch_size=128):
        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            z0 = self._encode(obs[:, 0])
            z1 = self._encode(obs[:, 1])
            zp = self._predict_next_z(z0, acts[:, 0].float())
            r_ce = self.two_hot.soft_ce(self.rew(torch.cat([z0, acts[:, 0].float()], dim=-1)), rews[:, 0].float()).mean()
            d_mse = F.mse_loss(zp, z1)
            return float((r_ce + 10.0 * d_mse).item())

    def save_organ_bank(self, path):
        src_enc = self.frozen_banks[0] if self.frozen_banks else self.encoder
        if src_enc is None:
            raise RuntimeError("Cannot save organ bank before encoder is initialized")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder_state_dict": {k: v.detach().cpu() for k, v in src_enc.state_dict().items()},
            "z_dim": int(self.z_dim),
            "in_ch": int(self.in_ch),
            "variant_name": self.variant_name,
        }
        torch.save(payload, str(out_path))
        return str(out_path)

    def load_organ_bank(self, path):
        """Load & int4-quantize frozen source encoder (fixes v5.32/v5.33 bug) + E_res."""
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        enc = AntiCollapseEncoder(in_ch=int(payload["in_ch"]), z_dim=int(payload["z_dim"])).to(self.device)
        enc.load_state_dict(payload["encoder_state_dict"])
        # T-C bug fix: quantize frozen bank to exact int4 + QuaRot H_64 on load!
        quantize_module_tiered_(enc, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()
        idx = len(self.frozen_banks)
        self.frozen_banks.append(enc)
        self.frozen_bank_snaps.append(snapshot_params(enc))
        if idx == 0:
            self.encoder = enc
            self.frozen_encoder_snap = self.frozen_bank_snaps[0]
            self.has_frozen_source = True
            self.router = FixedShareOrganRouter(n_organs=1, eta=1.068, alpha=0.05)
        else:
            self.router.add_organ()
        self._bill_tiered(f"frozen_bank_{idx}", enc, tier1_names=("conv.0",), frozen=True)
        if self.e_res is None:
            self.e_res = OrthogonalVisualResidual(self.in_ch, self.z_dim, width=32).to(self.device)
            self._bill_tiered("e_res", self.e_res)
        if self.stage == 0:
            self._build_stage1_heads(STAGE_WIDTHS[1])
            self.stage = 1
            self._bill_all_heads()
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def frozen_source_drift(self):
        if not self.frozen_bank_snaps:
            return 0.0
        return max(max_param_drift(b, s) for b, s in zip(self.frozen_banks, self.frozen_bank_snaps))

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        if self.dyn is None:
            raise RuntimeError("Cannot adapt dynamics before stage >= 1")
        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.dyn)
        for p in self.dyn.parameters():
            p.requires_grad_(False)
        if self.shift_d_res is None:
            self.shift_d_res = ResidualShiftDynamics(self.z_dim + self.act_dim, self.z_dim, hidden=128).to(self.device)
            self._bill_tiered("shift_d_res", self.shift_d_res)
        self._rebuild_optimizers()
        fused = self.device.type == "cuda"
        opt = torch.optim.AdamW(self.shift_d_res.parameters(), lr=3e-4, weight_decay=0.0, fused=fused)
        loss_start, loss_end = 0.0, 0.0
        for s in range(int(steps)):
            obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
            with torch.no_grad():
                obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
                z0 = self._encode(obs[:, 0])
                z1 = self._encode(obs[:, 1])
            opt.zero_grad(set_to_none=True)
            zp = self._predict_next_z(z0, acts[:, 0].float())
            loss = F.mse_loss(zp, z1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.shift_d_res.parameters(), self.max_grad_norm)
            opt.step()
            lv = float(loss.detach().item())
            if s == 0:
                loss_start = lv
            loss_end = lv
        return {"steps": int(steps), "loss_start": round(loss_start, 6), "loss_end": round(loss_end, 6)}

    def base_dynamics_drift(self):
        return max_param_drift(self.dyn, self.base_dyn_snap) if self.base_dyn_snap else 0.0

    def quantize_inplace_(self):
        for b in self.frozen_banks:
            quantize_module_tiered_(b, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        if not self.has_frozen_source and self.encoder is not None:
            quantize_module_tiered_(self.encoder, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        for mod, t1 in [
            (self.e_res, ()),
            (self.q1, ("fc2",)),
            (self.q2, ("fc2",)),
            (self.q1_targ, ("fc2",)),
            (self.q2_targ, ("fc2",)),
            (self.dyn, ()),
            (self.rew, ("fc2",)),
            (self.inv_dyn, ()),
            (self.pi, ("mlp.fc2",)),
            (self.shift_d_res, ()),
        ]:
            if mod is not None:
                quantize_module_tiered_(mod, tier1_names=t1, group_size=self.group_size, use_h64=True)
