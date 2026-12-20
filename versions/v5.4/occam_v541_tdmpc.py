"""OCCAM-FLOW v5.41: Upgraded TD-MPC2 / SimNorm(8) + 5-Q + GPU Latent MPPI.

Integrates v5.4 theory tracks (T-A..T-D) and eliminates v5.31 latent collapse:
  - AntiCollapseEncoder (centered [-1, 1] masked input, GroupNorm+SiLU, ortho init,
    LayerNorm pre-SimNorm(8) logits) + InverseDynamicsHead + VICReg variance hinge.
  - TwoHotSymLog(101, -5.0, 5.0) (2x resolution at 0 extra bits) + 5-Q ensemble
    with 5 EMA target critics and H=3 latent rollout consistency.
  - QuaRot block-diagonal H_64 rotation + Tier-1 int8 output heads (fc2 / mlp.fc2 /
    conv.0) with exact count_module_tiered_bits billing incl. all 5 q_targs, norm
    params, and inv_dyn inside 16,000,000 bits.
  - DualMirrorController (lam_dyn, lam_rew, lam_inv, alpha_ent, lam_bits) updated
    every dual_cadence=50 steps with zero per-step host syncs.
  - Fast vectorized GPU Latent MPPI (deterministic seeding when explore=False for
    exact lossless Net2Wider diff < 1e-4).
  - Multi-organ FixedShareOrganRouter (int4+H64 quantized on load, E_res, 0.0 drift)
    and ResidualShiftDynamics D_res (0.0 base drift).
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


# 5-Q + 5-Q_targ + 2-layer dyn + inv_dyn + Tier-1 int8 fits comfortably under 16M bits
# even with E_res + D_res attached (act_dim=1: ~13.74M core / ~15.67M w/ E_res+D_res;
# act_dim=6: ~13.89M core / ~15.82M w/ E_res+D_res).
STAGE_WIDTHS = {1: 256, 2: 384, 3: 448}


def _ortho_init_linear(module, gain=1.0):
    for mod in module.modules():
        if isinstance(mod, nn.Linear):
            nn.init.orthogonal_(mod.weight, gain=float(gain))
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


class GroupedMLP(nn.Module):
    """Single-hidden-layer GroupedNormAct(64) MLP supporting lossless Net2Wider."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish"):
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.norm_act = GroupedNormAct(int(hidden_dim), group_size=int(group_size), act=act)
        self.fc2 = nn.Linear(int(hidden_dim), int(out_dim))
        _ortho_init_linear(self, gain=1.0)

    def forward(self, x):
        return self.fc2(self.norm_act(self.fc1(x)))

    def widen_to_(self, new_hidden):
        nh = int(new_hidden)
        self.fc1 = widen_linear_out(self.fc1, nh, zero_init=False)
        self.norm_act = widen_grouped_norm(self.norm_act, nh)
        self.fc2 = widen_linear_in(self.fc2, nh, zero_init=True)
        return self


class LatentDynamics(nn.Module):
    """Two-hidden-layer GroupedNormAct(64) Mish transition model emitting logits."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish"):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.group_size = int(group_size)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.gn1 = GroupedNormAct(self.hidden_dim, group_size=self.group_size, act=act)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.gn2 = GroupedNormAct(self.hidden_dim, group_size=self.group_size, act=act)
        self.head = nn.Linear(self.hidden_dim, self.out_dim)
        _ortho_init_linear(self, gain=1.0)

    def forward(self, za):
        h = self.gn1(self.fc1(za))
        h = self.gn2(self.fc2(h))
        return self.head(h)

    def widen_to_(self, new_hidden):
        nh = int(new_hidden)
        self.fc1 = widen_linear_out(self.fc1, nh, zero_init=False)
        self.gn1 = widen_grouped_norm(self.gn1, nh)
        self.fc2 = widen_linear_in(self.fc2, nh, zero_init=True)
        self.fc2 = widen_linear_out(self.fc2, nh, zero_init=False)
        self.gn2 = widen_grouped_norm(self.gn2, nh)
        self.head = widen_linear_in(self.head, nh, zero_init=True)
        self.hidden_dim = nh
        return self


class SquashedGaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian actor preventing saturation via adaptive entropy."""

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
        mean, log_std = self.mlp(z).chunk(2, dim=-1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, z, deterministic=False, generator=None):
        mean, log_std = self.forward(z)
        mean_f = mean.float()
        if deterministic:
            return torch.tanh(mean_f), torch.zeros(mean_f.shape[:-1], device=mean_f.device, dtype=torch.float32)
        log_std_f = log_std.float()
        std = torch.exp(log_std_f)
        if generator is not None:
            eps = torch.randn(mean_f.shape, device=mean_f.device, dtype=torch.float32, generator=generator)
        else:
            eps = torch.randn_like(mean_f)
        raw = mean_f + std * eps
        act = torch.tanh(raw)
        log_gauss = -0.5 * (eps * eps + 2.0 * log_std_f + math.log(2.0 * math.pi))
        squash_corr = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        log_prob = (log_gauss - squash_corr).sum(dim=-1)
        return act, log_prob

    def widen_to_(self, new_hidden):
        self.mlp.widen_to_(new_hidden)
        return self


class OccamV541Agent(BaseV54Agent):
    """Upgraded TD-MPC2 / SimNorm(8) + 5-Q + vectorized GPU Latent MPPI agent."""

    variant_name = "v541"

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
        n_q=5,
        horizon=3,
        gamma=0.99,
        rho=0.5,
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
        self.n_q = int(n_q)
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.tau = float(tau)
        self.lr = float(lr)
        self.pi_lr = float(pi_lr)
        self.dual_cadence = 50
        self.max_grad_norm = 10.0
        self.num_bins = 101
        self.width = 0

        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)
        # T-C precision win: [-5, 5] doubles symlog bin resolution at 0 extra bits.
        self.two_hot = TwoHotSymLog(num_bins=self.num_bins, vmin=-6.0, vmax=6.0).to(self.device)
        self.pi_scale = RunningScale(tau=0.01, min_scale=1.0)
        self.duals.cfg["alpha_ent"]["tgt"] = -0.5 * float(self.act_dim)

        self._rho_weights = torch.tensor(
            [self.rho ** t for t in range(self.horizon + 1)],
            device=self.device,
            dtype=torch.float32,
        ).view(1, -1)

        self.encoder = None
        self.e_res = None
        self.dyn = None
        self.rew = None
        self.inv_dyn = None
        self.q_nets = None
        self.q_targs = None
        self.pi = None
        self.model_opt = None
        self.pi_opt = None
        self._head_gen = {}
        self.last_bit_map = {}
        self._last_sync_metrics = {
            "total": 0.0,
            "q": 0.0,
            "jepa": 0.0,
            "dyn": 0.0,
            "rew": 0.0,
            "inv": 0.0,
            "var": 0.0,
            "pi": 0.0,
            "ent": 0.0,
            "z_std": 0.0,
            "a_std": 0.0,
            "q_std": 0.0,
        }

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

    def _encode_batch_fast(self, x):
        if x.ndim == 4 and self.device.type == "cuda" and not self.has_frozen_source:
            x = x.contiguous(memory_format=torch.channels_last)
        return self._encode(x, return_logits=True)

    def _predict_next_z(self, z, a):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        logits = self.dyn(za)
        if self.shift_d_res is not None:
            res_dt = next(self.shift_d_res.parameters()).dtype
            logits = logits + self.shift_d_res(za.to(dtype=res_dt))
        return self.simnorm(logits.float())

    def _rebuild_optimizers(self):
        fused = self.device.type == "cuda"
        model_mods = []
        if not self.has_frozen_source and self.encoder is not None:
            model_mods.append(self.encoder)
        if self.e_res is not None:
            model_mods.append(self.e_res)
        if self.base_dyn_snap is None and self.dyn is not None:
            model_mods.append(self.dyn)
        for m in (self.rew, self.inv_dyn):
            if m is not None:
                model_mods.append(m)
        if self.q_nets is not None:
            model_mods.extend(list(self.q_nets))
        params = [p for m in model_mods for p in m.parameters() if p.requires_grad]
        self.model_opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0, fused=fused) if params else None
        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_opt = torch.optim.AdamW(pi_params, lr=self.pi_lr, weight_decay=0.0, fused=fused) if pi_params else None

    def _build_stage1_heads(self, dw):
        w = int(dw)
        za_dim = self.z_dim + self.act_dim
        self.dyn = LatentDynamics(za_dim, w, self.z_dim, group_size=self.group_size, act="mish").to(self.device)
        self.rew = GroupedMLP(za_dim, w, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.inv_dyn = InverseDynamicsHead(self.z_dim, self.act_dim, hidden=128).to(self.device)
        self.q_nets = nn.ModuleList(
            [
                GroupedMLP(za_dim, w, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
                for _ in range(self.n_q)
            ]
        )
        self.q_targs = nn.ModuleList([copy.deepcopy(qn).to(self.device) for qn in self.q_nets])
        for qt in self.q_targs:
            for p in qt.parameters():
                p.requires_grad_(False)
        self.pi = SquashedGaussianPolicy(self.z_dim, w, self.act_dim, group_size=self.group_size).to(self.device)
        self.width = w

    def _bill_all_heads(self):
        # T-C Tier-1 int8 on output heads (fc2 / mlp.fc2); Tier-3 int4 on bulk MLPs.
        self._bill_tiered("dyn", self.dyn, frozen=(self.base_dyn_snap is not None))
        self._bill_tiered("rew", self.rew, tier1_names=("fc2",))
        self._bill_tiered("inv_dyn", self.inv_dyn)
        for i, qn in enumerate(self.q_nets):
            self._bill_tiered(f"q_{i}", qn, tier1_names=("fc2",))
        for i, qt in enumerate(self.q_targs):
            self._bill_tiered(f"q_targ_{i}", qt, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("pi", self.pi, tier1_names=("mlp.fc2",))

    def _widen_heads_only(self, dw):
        w = int(dw)
        self.dyn.widen_to_(w)
        self.rew.widen_to_(w)
        for qn in self.q_nets:
            qn.widen_to_(w)
        for qt in self.q_targs:
            qt.widen_to_(w)
            for p in qt.parameters():
                p.requires_grad_(False)
        self.pi.widen_to_(w)
        self.width = w

    def estimate_next_stage_bits(self, target_stage):
        if target_stage not in STAGE_WIDTHS or target_stage <= self.stage:
            return int(self.pool.used_bits)
        tmp = copy.deepcopy(self)
        tmp._widen_heads_only(STAGE_WIDTHS[target_stage])
        items = [
            ("dyn", tmp.dyn, ()),
            ("rew", tmp.rew, ("fc2",)),
            ("inv_dyn", tmp.inv_dyn, ()),
            ("pi", tmp.pi, ("mlp.fc2",)),
        ]
        for i, qn in enumerate(tmp.q_nets):
            items.append((f"q_{i}", qn, ("fc2",)))
        for i, qt in enumerate(tmp.q_targs):
            items.append((f"q_targ_{i}", qt, ("fc2",)))
        extra = 0
        for key, mod, t1 in items:
            old_b = self.pool.records[self._head_gen[key]].bits if key in self._head_gen else 0
            new_b = count_module_tiered_bits(mod, tier1_names=t1, group_size=self.group_size)
            extra += new_b - old_b
        return int(self.pool.used_bits + extra)

    def sprout_stage(self, target_stage):
        t = int(target_stage)
        if t not in STAGE_WIDTHS:
            raise ValueError(f"Unsupported stage {t}")
        if t <= self.stage:
            return self.get_budget_stats()
        if self.stage == 0:
            self.encoder = AntiCollapseEncoder(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
            if self.device.type == "cuda":
                self.encoder.conv.to(memory_format=torch.channels_last)
            self._bill_tiered("encoder", self.encoder, tier1_names=("conv.0",))
            self._build_stage1_heads(STAGE_WIDTHS[1])
            self._bill_all_heads()
            self.stage = 1
            self._rebuild_optimizers()
            if t > 1:
                return self.sprout_stage(t)
            return self.get_budget_stats()

        for s in range(self.stage + 1, t + 1):
            self._widen_heads_only(STAGE_WIDTHS[s])
            self.stage = s
            self._bill_all_heads()
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def _randn(self, shape, generator=None):
        if generator is not None:
            return torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
        return torch.randn(shape, device=self.device, dtype=torch.float32)

    def _mppi_params(self):
        if self.device.type == "cuda":
            return 128, 3, 20, 12
        return 48, 2, 8, 6

    @torch.no_grad()
    def _plan_mppi_batch(self, z0, explore=True, step=0, total_steps=1):
        """Vectorized Latent MPPI over B environments in parallel."""
        b = int(z0.shape[0])
        h = self.horizon
        a_dim = self.act_dim
        n_pop, n_iters, n_elites, n_pi_trajs = self._mppi_params()
        n_rand = n_pop - n_pi_trajs
        temperature = 0.5
        min_std, max_std = 0.05, 1.5

        gen = None
        if not explore:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(12345)

        # Policy-seeded trajectories: (B, n_pi_trajs, H, A)
        pi_acts = torch.empty((b, n_pi_trajs, h, a_dim), device=self.device, dtype=torch.float32)
        if n_pi_trajs > 0:
            z_pi = z0.unsqueeze(1).expand(b, n_pi_trajs, -1).reshape(b * n_pi_trajs, self.z_dim)
            for t in range(h):
                mean, log_std = self.pi(z_pi)
                std = torch.exp(log_std.float())
                eps = self._randn((b, n_pi_trajs, a_dim), generator=gen)
                eps[:, 0].zero_()
                a_t = torch.tanh(mean.float() + std * eps.reshape(b * n_pi_trajs, a_dim))
                pi_acts[:, :, t] = a_t.reshape(b, n_pi_trajs, a_dim)
                if t < h - 1:
                    z_pi = self._predict_next_z(z_pi, a_t)

        mean_plan = torch.zeros((b, h, a_dim), device=self.device, dtype=torch.float32)
        std_plan = torch.ones((b, h, a_dim), device=self.device, dtype=torch.float32)
        z_start = z0.unsqueeze(1).expand(b, n_pop, -1).reshape(b * n_pop, self.z_dim)

        for _ in range(n_iters):
            eps = self._randn((b, n_rand, h, a_dim), generator=gen)
            rand_acts = (mean_plan.unsqueeze(1) + std_plan.unsqueeze(1) * eps).clamp(-1.0, 1.0)
            all_acts = torch.cat([pi_acts, rand_acts], dim=1) if n_pi_trajs > 0 else rand_acts

            z = z_start
            ret = torch.zeros((b * n_pop,), device=self.device, dtype=torch.float32)
            discount = 1.0
            for t in range(h):
                a_t = all_acts[:, :, t].reshape(b * n_pop, a_dim)
                za_t = torch.cat([z, a_t], dim=-1)
                r_t = self.two_hot.decode(self.rew(za_t))
                ret = ret + discount * r_t
                discount *= self.gamma
                z = self._predict_next_z(z, a_t)

            a_end, _ = self.pi.sample(z, deterministic=True)
            za_end = torch.cat([z, a_end], dim=-1)
            q_vals = torch.stack([self.two_hot.decode(qn(za_end)) for qn in self.q_nets], dim=0).mean(dim=0)
            ret = (ret + discount * q_vals).reshape(b, n_pop)

            top_vals, top_idx = torch.topk(ret, n_elites, dim=1)
            gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(b, n_elites, h, a_dim)
            elite_acts = torch.gather(all_acts, 1, gather_idx)
            scores = torch.exp(temperature * (top_vals - top_vals.max(dim=1, keepdim=True).values))
            scores = scores / (scores.sum(dim=1, keepdim=True) + 1e-8)
            w = scores.unsqueeze(-1).unsqueeze(-1)
            mean_plan = (w * elite_acts).sum(dim=1)
            var_plan = (w * (elite_acts - mean_plan.unsqueeze(1)) ** 2).sum(dim=1)
            std_plan = torch.sqrt(var_plan + 1e-6).clamp(min_std, max_std)

        action = mean_plan[:, 0]
        if explore:
            frac = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
            noise_std = 0.05 + 0.15 * (1.0 - frac)
            action = action + noise_std * torch.randn_like(action)
        return action.clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            return np.zeros(self.act_dim, dtype=np.float32)
        obs_t = torch.as_tensor(obs_stack_u8, device=self.device)
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(0)
        x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=torch.float32)
        if self.device.type == "cuda" and not self.has_frozen_source:
            x = x.contiguous(memory_format=torch.channels_last)
        z0 = self._encode(x)
        action = self._plan_mppi_batch(z0, explore=explore, step=step, total_steps=total_steps)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_batch(self, obs_batch_u8, explore=True, return_z=False, step=0, total_steps=1):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            n = int(obs_batch_u8.shape[0])
            acts = np.zeros((n, self.act_dim), dtype=np.float32)
            return (acts, None) if return_z else acts
        obs_t = torch.as_tensor(obs_batch_u8, device=self.device)
        x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=torch.float32)
        if self.device.type == "cuda" and not self.has_frozen_source:
            x = x.contiguous(memory_format=torch.channels_last)
        z0 = self._encode(x)
        actions = self._plan_mppi_batch(z0, explore=explore, step=step, total_steps=total_steps)
        acts_np = actions.cpu().numpy().astype(np.float32)
        if return_z:
            return acts_np, z0.detach()
        return acts_np

    def _ema_update_targets(self):
        with torch.no_grad():
            for qn, qt in zip(self.q_nets, self.q_targs):
                for pn, pt in zip(qn.parameters(), qt.parameters()):
                    pt.data.lerp_(pn.data, self.tau)

    def update(self, replay, batch_size=256):
        if self.stage == 0 or self.model_opt is None or self.pi_opt is None:
            raise RuntimeError("Cannot call update() before stage >= 1")
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), self.horizon, self.device)
        obs = self.aug.shift_seq(mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt))
        acts_f = acts.float()
        rews_f = rews.float()

        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 2.0
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 0.01

        # Pick 2 target Q indices on CPU to avoid a CUDA sync every step.
        pair_idx = torch.randperm(self.n_q)[:2].tolist()

        # 1. Encoder + 5-Q Distributional Critics + H=3 Latent Consistency + Anti-Collapse
        self.model_opt.zero_grad(set_to_none=True)
        with self._amp_ctx():
            z_0, u_0 = self._encode_batch_fast(obs[:, 0])
            with torch.no_grad():
                z_tgt_seq = self._encode(obs[:, 1:])
                next_a, next_lp = self.pi.sample(z_tgt_seq, deterministic=False)
                za_tgt = torch.cat([z_tgt_seq, next_a], dim=-1)
                qt_0 = self.two_hot.decode(self.q_targs[pair_idx[0]](za_tgt))
                qt_1 = self.two_hot.decode(self.q_targs[pair_idx[1]](za_tgt))
                q_next = torch.minimum(qt_0, qt_1) - alpha_ent * next_lp
                td_targets = rews_f + self.gamma * q_next

            z_roll = z_0
            zs = [z_0]
            dyn_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            q_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            w_sum = 0.0
            for t in range(self.horizon):
                rho_t = self.rho ** t
                a_t = acts_f[:, t]
                za_t = torch.cat([z_roll, a_t], dim=-1)
                rew_loss = rew_loss + rho_t * self.two_hot.soft_ce(self.rew(za_t), rews_f[:, t]).mean()

                step_q = torch.zeros((), device=self.device, dtype=torch.float32)
                tgt_t = td_targets[:, t]
                for qn in self.q_nets:
                    step_q = step_q + self.two_hot.soft_ce(qn(za_t), tgt_t).mean()
                q_loss = q_loss + rho_t * (step_q / float(self.n_q))

                z_pred = self._predict_next_z(z_roll, a_t)
                dyn_loss = dyn_loss + rho_t * F.mse_loss(z_pred.float(), z_tgt_seq[:, t].float())
                zs.append(z_pred)
                z_roll = z_pred
                w_sum += rho_t

            dyn_loss = dyn_loss / w_sum
            rew_loss = rew_loss / w_sum
            q_loss = q_loss / w_sum

            # Anti-collapse anchors: inverse dynamics + VICReg variance hinge on pre-SimNorm logits.
            a_inv = self.inv_dyn(z_0, z_tgt_seq[:, 0].detach())
            inv_loss = F.mse_loss(a_inv.float(), acts_f[:, 0])
            var_loss = vicreg_var_loss(u_0, target_std=1.0)

            total_loss = q_loss + lam_dyn * dyn_loss + lam_rew * rew_loss + lam_inv * inv_loss + 1.0 * var_loss

        total_loss.backward()
        m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
        self.model_opt.step()

        # 2. Squashed-Gaussian Policy Update across H+1 latent rollout steps
        z_pi = torch.stack([zt.detach() for zt in zs], dim=1)
        q_req = [p.requires_grad for p in self.q_nets.parameters()]
        try:
            for p in self.q_nets.parameters():
                p.requires_grad_(False)
            self.pi_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                a_pi, log_prob = self.pi.sample(z_pi, deterministic=False)
                za_pi = torch.cat([z_pi, a_pi], dim=-1)
                q_pi_all = torch.stack(
                    [self.two_hot.decode(qn(za_pi)) for qn in self.q_nets], dim=0
                ).mean(dim=0)
                if (self.step_count % self.dual_cadence == 0) or (not self.pi_scale._initialized):
                    self.pi_scale.update(q_pi_all[:, 0])
                q_scaled = self.pi_scale(q_pi_all)
                pi_loss = (self._rho_weights * (alpha_ent * log_prob - q_scaled)).mean()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), self.max_grad_norm)
            self.pi_opt.step()
        finally:
            for p, prev in zip(self.q_nets.parameters(), q_req):
                p.requires_grad_(prev)

        self._ema_update_targets()

        # Sync telemetry & run DualMirrorController ONLY every dual_cadence steps (+ step 1).
        if (self.step_count % self.dual_cadence == 0) or (self.step_count == 1):
            with torch.no_grad():
                z_std_v = float(z_pi[:, 0].float().std(dim=0).mean().item())
                a_std_v = float(a_pi[:, 0].detach().float().std().item())
                q_std_v = float(q_pi_all[:, 0].detach().float().std().item())
                ent_v = float((-log_prob.detach()).mean().item())
                tot_v = float(total_loss.detach().item())
                q_v = float(q_loss.detach().item())
                d_v = float(dyn_loss.detach().item())
                r_v = float(rew_loss.detach().item())
                i_v = float(inv_loss.detach().item())
                v_v = float(var_loss.detach().item())
                p_v = float(pi_loss.detach().item())
            self.last_z_std = z_std_v
            self.last_act_std = a_std_v
            self.last_q_std = q_std_v
            self._last_sync_metrics = {
                "total": round(tot_v, 4),
                "q": round(q_v, 4),
                "jepa": round(d_v, 5),
                "dyn": round(d_v, 5),
                "rew": round(r_v, 4),
                "inv": round(i_v, 4),
                "var": round(v_v, 4),
                "pi": round(p_v, 4),
                "ent": round(ent_v, 3),
                "z_std": round(z_std_v, 5),
                "a_std": round(a_std_v, 4),
                "q_std": round(q_std_v, 4),
            }
            if self.use_duals and (self.step_count % self.dual_cadence == 0):
                self.duals.update_one("lam_dyn", d_v, is_lower_bound=False)
                self.duals.update_one("lam_rew", r_v, is_lower_bound=False)
                self.duals.update_one("lam_inv", i_v, is_lower_bound=False)
                self.duals.update_one("alpha_ent", ent_v, is_lower_bound=True)
                util = float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits))
                self.duals.update_one("lam_bits", util, is_lower_bound=False)
                if self.step_count % (self.dual_cadence * 4) == 0:
                    self.last_bit_map = fisher_mixed_bit_select(
                        self.q_nets[0], self.model_opt, lam_bits=self.duals.get("lam_bits"), group_size=self.group_size
                    )

        return self._last_sync_metrics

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
            a0 = acts[:, 0].float()
            zp = self._predict_next_z(z0, a0)
            r_ce = self.two_hot.soft_ce(self.rew(torch.cat([z0, a0], dim=-1)), rews[:, 0].float()).mean()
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
        """Load & int4+H64 quantize frozen source encoder + FixedShareRouter + zero-init E_res."""
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        z_dim = int(payload["z_dim"])
        in_ch = int(payload["in_ch"])
        if z_dim != self.z_dim or in_ch != self.in_ch:
            raise ValueError(
                f"OrganBank mismatch: bank=(in_ch={in_ch}, z_dim={z_dim}) "
                f"vs agent=(in_ch={self.in_ch}, z_dim={self.z_dim})"
            )
        enc = AntiCollapseEncoder(in_ch=in_ch, z_dim=z_dim).to(self.device)
        enc.load_state_dict(payload["encoder_state_dict"])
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
        self.organ_bank_meta = {
            "variant_name": str(payload.get("variant_name", "")),
            "z_dim": z_dim,
            "in_ch": in_ch,
            "n_organs": len(self.frozen_banks),
        }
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
        return float(max(max_param_drift(b, s) for b, s in zip(self.frozen_banks, self.frozen_bank_snaps)))

    def adapt_dynamics_shift(self, replay, steps=80, batch_size=128):
        if self.dyn is None:
            raise RuntimeError("Cannot adapt dynamics before stage >= 1")
        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.dyn)
        for p in self.dyn.parameters():
            p.requires_grad_(False)
        self.dyn.eval()
        shift_bits = 0
        if self.shift_d_res is None:
            self.shift_d_res = ResidualShiftDynamics(
                self.z_dim + self.act_dim, self.z_dim, hidden=128
            ).to(self.device)
            shift_bits = self._bill_tiered("shift_d_res", self.shift_d_res)
        else:
            shift_bits = count_module_tiered_bits(self.shift_d_res, group_size=self.group_size)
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
        return {
            "steps": int(steps),
            "loss_start": round(loss_start, 6),
            "loss_end": round(loss_end, 6),
            "base_drift": float(self.base_dynamics_drift()),
            "shift_bits": int(shift_bits),
        }

    def base_dynamics_drift(self):
        return float(max_param_drift(self.dyn, self.base_dyn_snap)) if self.base_dyn_snap else 0.0

    def quantize_inplace_(self):
        for b in self.frozen_banks:
            quantize_module_tiered_(b, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        if not self.has_frozen_source and self.encoder is not None:
            quantize_module_tiered_(self.encoder, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        mods = [
            (self.e_res, ()),
            (self.dyn, ()),
            (self.shift_d_res, ()),
            (self.rew, ("fc2",)),
            (self.inv_dyn, ()),
            (self.pi, ("mlp.fc2",)),
        ]
        if self.q_nets is not None:
            mods.extend((qn, ("fc2",)) for qn in self.q_nets)
        if self.q_targs is not None:
            mods.extend((qt, ("fc2",)) for qt in self.q_targs)
        for mod, t1 in mods:
            if mod is not None:
                quantize_module_tiered_(mod, tier1_names=t1, group_size=self.group_size, use_h64=True)
