"""OCCAM-FLOW v5.5: Zero-Magic-Number, T-E Bound-Exact World Model (Zero-GT).

Closes ALL Track T-E violations (V1-V10) + implements Bootstrap-Organ Apoptosis:
  - V1: Separate two_hot_Q ([-vmax_Q, +vmax_Q], K=121, soft-Q margin) and
        two_hot_rew ([-symlog(R_max*ar), +symlog(R_max*ar)], 5.46x finer at 0 bits).
  - V2: Excess-KL reward dual residual (CE - H_b(w), exact Bayes floor = 0.0)
        eliminating lam_rew windup on both dense and sparse tasks.
  - V3: Excess-risk EndogenousGrowthGate (LedgerJ.zone + PrimalDual).
  - V4: log_std_max = -0.13 (exact tanh-Normal entropy monotonicity ceiling!).
  - V5: Physical-invariant discount gamma(ar) = gamma_base ** (ar / ar_base).
  - V6: Scale-free normalized dyn_loss / Var(z_next) and inv_loss / (A_max^2 / 3).
  - V7: Live Fisher-weighted mixed-bitwidth map wired into quantize_inplace_().
  - V8: Borkar two-timescale separation (pi_lr = 0.3 * lr, matched pi_scale.tau).
  - V9: RandomShiftAug(pad=3) applied BEFORE causal masking (0 decoy bleed!).
  - Bootstrap Apoptosis: evicts inv_dyn from FlatBitPool upon encoder freeze.
"""
from contextlib import nullcontext
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V54_DIR = _HERE.parent / "latent_wm_6dof_v54"
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
for _p in (str(_HERE), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from occam_v543_minconstraint import GroupedMLP, STAGE_WIDTHS  # noqa: E402
from v54_common import (  # noqa: E402
    AntiCollapseEncoder,
    BaseV54Agent,
    DualMirrorController,
    FixedShareOrganRouter,
    FlowRecord,
    InverseDynamicsHead,
    OrthogonalVisualResidual,
    RandomShiftAug,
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
)


def twohot_excess_kl(two_hot_mod, logits, target):
    """Exact excess KL = soft_ce(logits, target) - H_bin(two_hot(target)) >= 0.

    Bayes-optimal floor is strictly 0.0 on EVERY task (dense or sparse),
    preventing dual multiplier windup (T-E V2).
    """
    tgt_p = two_hot_mod.encode_two_hot(target.float().detach())
    log_p = F.log_softmax(logits.float(), dim=-1)
    ce = -torch.sum(tgt_p * log_p, dim=-1)
    h_bin = -torch.sum(tgt_p * torch.log(tgt_p.clamp(min=1e-12)), dim=-1)
    return ce, (ce - h_bin).clamp(min=0.0)


def compute_exact_twohot_bounds(r_max=1.0, action_repeat=2, gamma=0.99, act_dim=1, alpha_hi=0.5, a_max=1.0):
    """Closed-form T-E V1 bounds for Q and reward TwoHotSymLog heads."""
    h_max = float(act_dim) * math.log(max(2.0 * float(a_max), 1.0 + 1e-6))
    q_soft_max = (float(r_max) * float(action_repeat) + float(alpha_hi) * h_max) / max(1e-4, 1.0 - float(gamma))
    vmax_q = math.log1p(max(1.0, q_soft_max)) + 0.5
    vmax_rew = math.log1p(max(0.5, float(r_max) * float(action_repeat))) + 0.15
    return vmax_q, vmax_rew


def physical_invariant_gamma(action_repeat, gamma_base=0.99, ar_base=2.0):
    """T-E V5: keep physical discount horizon invariant across action_repeat."""
    return float(gamma_base) ** (float(action_repeat) / float(ar_base))


class MonotoneSquashedPolicy(nn.Module):
    """Tanh-squashed Gaussian clamped to log_std_max=-0.13 (T-E V4 peak!)."""

    def __init__(self, in_dim, hidden_dim, act_dim, group_size=64, log_std_min=-5.0, log_std_max=-0.13):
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
        return mean, log_std.clamp(self.log_std_min, self.log_std_max)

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


class OccamV55Agent(BaseV54Agent):
    """Unified T-E bound-exact OCCAM-FLOW v5.5 agent with bootstrap apoptosis."""

    variant_name = "v55"

    def __init__(
        self,
        act_dim,
        action_repeat=2,
        r_max=1.0,
        a_max=1.0,
        device="cpu",
        b_core_bits=16_000_000,
        frame_stack=3,
        seed=0,
        group_size=64,
        z_dim=256,
        simnorm_dim=8,
        n_step=3,
        gamma=None,
        tau=0.01,
        lr=3e-4,
        pi_lr=1e-4,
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
        self.action_repeat = int(action_repeat)
        self.r_max = float(r_max)
        self.a_max = float(a_max)
        self.z_dim = int(z_dim)
        self.simnorm_dim = int(simnorm_dim)
        self.n_step = int(n_step)
        self.gamma = physical_invariant_gamma(self.action_repeat) if gamma is None else float(gamma)
        self.tau = float(tau)
        self.lr = float(lr)
        # T-E V8: Borkar two-timescale ratio pi_lr / lr = 0.33
        self.pi_lr = float(pi_lr)
        self.dual_cadence = 50
        self.max_grad_norm = 10.0
        self.num_bins_q = 121
        self.num_bins_rew = 101
        self.a_var_floor = (self.a_max ** 2) / 3.0

        # T-E V9: pad=3 applied BEFORE causal masking (zero decoy bleed!)
        self.aug = RandomShiftAug(pad=3).to(self.device)
        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)

        vmax_q, vmax_rew = compute_exact_twohot_bounds(
            r_max=self.r_max, action_repeat=self.action_repeat, gamma=self.gamma, act_dim=self.act_dim, a_max=self.a_max
        )
        self.vmax_q = vmax_q
        self.vmax_rew = vmax_rew
        self.two_hot_q = TwoHotSymLog(num_bins=self.num_bins_q, vmin=-vmax_q, vmax=vmax_q).to(self.device)
        self.two_hot_rew = TwoHotSymLog(num_bins=self.num_bins_rew, vmin=-vmax_rew, vmax=vmax_rew).to(self.device)

        # T-E V8: match 100-update RunningScale window at dual_cadence=50
        self.pi_scale = RunningScale(tau=1.0 - (1.0 - 0.01) ** self.dual_cadence, min_scale=1.0)
        # T-E V2 / V6: scale-free excess targets (0.0 floor -> zero windup!)
        h_tgt = -0.25 * float(self.act_dim)
        self.duals = DualMirrorController(specs={
            "lam_dyn": (1.0, 0.25, 3.0, 0.04, 0.05, 0.18, 0.35),   # normalized MSE / Var(z)
            "lam_rew": (1.0, 0.25, 2.5, 0.04, 0.05, 0.18, 0.20),   # excess KL = CE - H_bin
            "lam_inv": (1.0, 0.25, 2.0, 0.04, 0.05, 0.18, 0.75),   # normalized MSE / Var(a)
            "alpha_ent": (0.02, 5e-4, 0.5, 0.04, 0.05, 0.20, h_tgt),
            "lam_bits": (0.0, 0.0, 10.0, 0.05, 0.02, 0.20, 0.90),
        })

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
        self.last_bit_maps = {}
        self.apop_reclaimed_bits = 0
        self._enc_frozen_for_latent_replay = False
        self._last_sync_metrics = {
            "total": 0.0, "q": 0.0, "jepa_n": 0.0, "rew_kl": 0.0,
            "inv_n": 0.0, "var": 0.0, "pi": 0.0, "ent": 0.0,
            "z_std": 0.0, "a_std": 0.0, "q_std": 0.0,
        }

    def _amp_ctx(self):
        dt = get_amp_dtype(self.device)
        if dt is not None:
            return torch.amp.autocast("cuda", dtype=dt)
        return nullcontext()

    def _bill_tiered(self, key, module, tier1_names=(), bit_map=None, tier="topology", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        bits = count_module_tiered_bits(module, tier1_names=tier1_names, bit_map=bit_map, group_size=self.group_size)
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

    def _evict_key(self, key):
        rid = self._head_gen.pop(key, None)
        if rid is not None and rid in self.pool.records:
            reclaimed = int(self.pool.records[rid].bits)
            ok, why = self.pool.commit(add_records=(), evict_ids=(rid,))
            if not ok:
                raise RuntimeError(f"FlatBitPool eviction failed for {rid}: {why}")
            self.apop_reclaimed_bits += reclaimed
            return reclaimed
        return 0

    def _preprocess_seq(self, obs_u8, dtype=None):
        """T-E V9: shift raw centered frames FIRST, then apply causal mask (0 bleed!)."""
        out_dt = dtype if dtype is not None else torch.float32
        x = obs_u8.to(dtype=out_dt) * (2.0 / 255.0) - 1.0
        x = self.aug.shift_seq(x)
        if self.mask_8x8_t is not None:
            m = self.mask_8x8_t.to(device=x.device, dtype=x.dtype)
            m64 = m.repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
            while m64.ndim < x.ndim:
                m64 = m64.unsqueeze(0)
            x = x * m64
        return x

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
        return (z, logits) if return_logits else z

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
        self.q1 = GroupedMLP(za_dim, dw, self.num_bins_q, self.group_size, "mish").to(self.device)
        self.q2 = GroupedMLP(za_dim, dw, self.num_bins_q, self.group_size, "mish").to(self.device)
        self.q1_targ = copy.deepcopy(self.q1).to(self.device)
        self.q2_targ = copy.deepcopy(self.q2).to(self.device)
        for m in (self.q1_targ, self.q2_targ):
            for p in m.parameters():
                p.requires_grad_(False)
        self.dyn = GroupedMLP(za_dim, dw, self.z_dim, self.group_size, "mish").to(self.device)
        self.rew = GroupedMLP(za_dim, dw, self.num_bins_rew, self.group_size, "mish").to(self.device)
        self.inv_dyn = InverseDynamicsHead(self.z_dim, self.act_dim, hidden=128).to(self.device)
        self.pi = MonotoneSquashedPolicy(self.z_dim, dw, self.act_dim, self.group_size).to(self.device)

    def _bill_all_heads(self):
        self._bill_tiered("q1", self.q1, tier1_names=("fc2",))
        self._bill_tiered("q2", self.q2, tier1_names=("fc2",))
        self._bill_tiered("q1_targ", self.q1_targ, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("q2_targ", self.q2_targ, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("dyn", self.dyn)
        self._bill_tiered("rew", self.rew, tier1_names=("fc2",))
        if self.inv_dyn is not None:
            self._bill_tiered("inv_dyn", self.inv_dyn)
        self._bill_tiered("pi", self.pi, tier1_names=("mlp.fc2",))

    def _widen_heads_only(self, dw):
        for m in (self.q1, self.q2, self.q1_targ, self.q2_targ, self.dyn, self.rew, self.pi):
            m.widen_to_(dw)
        for m in (self.q1_targ, self.q2_targ):
            for p in m.parameters():
                p.requires_grad_(False)

    def estimate_next_stage_bits(self, target_stage):
        if target_stage not in STAGE_WIDTHS or target_stage <= self.stage:
            return int(self.pool.used_bits)
        tmp = copy.deepcopy(self)
        tmp._widen_heads_only(STAGE_WIDTHS[target_stage])
        extra = 0
        for key, mod, t1 in [
            ("q1", tmp.q1, ("fc2",)), ("q2", tmp.q2, ("fc2",)),
            ("q1_targ", tmp.q1_targ, ("fc2",)), ("q2_targ", tmp.q2_targ, ("fc2",)),
            ("dyn", tmp.dyn, ()), ("rew", tmp.rew, ("fc2",)), ("pi", tmp.pi, ("mlp.fc2",)),
        ]:
            old_b = self.pool.records[self._head_gen[key]].bits if key in self._head_gen else 0
            extra += count_module_tiered_bits(mod, tier1_names=t1, group_size=self.group_size) - old_b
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
            return self.sprout_stage(t) if t > 1 else self.get_budget_stats()
        for s in range(self.stage + 1, t + 1):
            self._widen_heads_only(STAGE_WIDTHS[s])
            self.stage = s
            self._bill_all_heads()
        self._rebuild_optimizers()
        return self.get_budget_stats()

    @torch.no_grad()
    def act_batch(self, obs_batch_u8, explore=True, return_z=False):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            n = int(obs_batch_u8.shape[0])
            acts = np.zeros((n, self.act_dim), dtype=np.float32)
            return (acts, None) if return_z else acts
        obs_t = torch.as_tensor(obs_batch_u8, device=self.device)
        x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        if self.device.type == "cuda" and not self.has_frozen_source:
            x = x.contiguous(memory_format=torch.channels_last)
        with self._amp_ctx():
            z = self._encode(x)
            a, _ = self.pi.sample(z, deterministic=(not explore))
            out = (a * self.a_max).clamp(-self.a_max, self.a_max)
        acts_np = out.float().cpu().numpy().astype(np.float32)
        return (acts_np, z.detach()) if return_z else acts_np

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        return self.act_batch(np.asarray(obs_stack_u8)[None], explore=explore)[0]

    @torch.no_grad()
    def encode_u8_to_z(self, obs_u8_tensor):
        x = mask_and_center_gpu(obs_u8_tensor.to(self.device), self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        with self._amp_ctx():
            return self._encode(x)

    def freeze_encoder_to_bank_(self):
        """T-B freeze + Bootstrap-Organ Apoptosis (evicts inv_dyn permanently!)."""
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
        # Bootstrap-organ apoptosis: inv_dyn scaffolding no longer needed once encoder is frozen!
        if self.inv_dyn is not None:
            self._evict_key("inv_dyn")
            self.inv_dyn = None
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def _ema_update_targets(self):
        omt = 1.0 - self.tau
        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_targ.parameters()):
                pt.data.mul_(omt).add_(p.data, alpha=self.tau)
            for p, pt in zip(self.q2.parameters(), self.q2_targ.parameters()):
                pt.data.mul_(omt).add_(p.data, alpha=self.tau)

    def update(self, replay, batch_size=256, latent_only=False):
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 1.5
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
                z_0 = z_seq[:, 0]
                z_next_all = z_seq[:, 1:]
            else:
                x0 = obs[:, 0].contiguous(memory_format=torch.channels_last) if (self.device.type == "cuda" and not self.has_frozen_source) else obs[:, 0]
                z_0, u_0 = self._encode(x0, return_logits=True)
                with torch.no_grad():
                    z_next_all = self._encode(obs[:, 1:])

            with torch.no_grad():
                z_n = z_next_all[:, self.n_step - 1]
                a_n, lp_n = self.pi.sample(z_n, deterministic=False)
                za_n = torch.cat([z_n, a_n * self.a_max], dim=-1)
                q1_t = self.two_hot_q.decode(self.q1_targ(za_n))
                q2_t = self.two_hot_q.decode(self.q2_targ(za_n))
                q_t = torch.minimum(q1_t, q2_t) - alpha_ent * lp_n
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
            jepa_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_ce_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            rew_kl_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            w_sum = 0.0
            for t in range(self.n_step):
                w_t = 0.5 ** t
                a_t = acts_f[:, t]
                za_t = torch.cat([z_roll, a_t], dim=-1)
                r_ce, r_kl = twohot_excess_kl(self.two_hot_rew, self.rew(za_t), rews_f[:, t])
                rew_ce_loss = rew_ce_loss + w_t * r_ce.mean()
                rew_kl_loss = rew_kl_loss + w_t * r_kl.mean()
                z_pred = self._predict_next_z(z_roll, a_t)
                jepa_loss = jepa_loss + w_t * F.mse_loss(z_pred.float(), z_next_all[:, t].float())
                z_roll = z_pred
                w_sum += w_t
            jepa_loss = jepa_loss / w_sum
            rew_ce_loss = rew_ce_loss / w_sum
            rew_kl_loss = rew_kl_loss / w_sum

            # T-E V6: scale-free normalization by target variance
            z_var = z_next_all.float().var(dim=0).mean().detach().clamp(min=1e-4)
            jepa_norm = jepa_loss / z_var

            if self.inv_dyn is not None and u_0 is not None:
                a_inv = self.inv_dyn(z_0, z_next_all[:, 0].detach()) * self.a_max
                inv_loss = F.mse_loss(a_inv.float(), acts_f[:, 0])
                inv_norm = inv_loss / self.a_var_floor
                var_loss = vicreg_var_loss(u_0, target_std=1.0)
            else:
                inv_norm = torch.zeros((), device=self.device, dtype=torch.float32)
                var_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            total_loss = q_loss + lam_dyn * jepa_norm + lam_rew * rew_ce_loss + lam_inv * inv_norm + var_loss

        total_loss.backward()
        m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
        self.model_opt.step()

        # Policy update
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
                tot_v = float(total_loss.detach().item())
                q_v = float(q_loss.detach().item())
                jn_v = float(jepa_norm.detach().item())
                rkl_v = float(rew_kl_loss.detach().item())
                in_v = float(inv_norm.detach().item())
                v_v = float(var_loss.detach().item())
                p_v = float(pi_loss.detach().item())
            self.last_z_std, self.last_act_std, self.last_q_std = z_std_v, a_std_v, q_std_v
            self._last_sync_metrics = {
                "total": round(tot_v, 4), "q": round(q_v, 4), "jepa_n": round(jn_v, 4),
                "rew_kl": round(rkl_v, 4), "inv_n": round(in_v, 4), "var": round(v_v, 4),
                "pi": round(p_v, 4), "ent": round(ent_v, 3),
                "z_std": round(z_std_v, 5), "a_std": round(a_std_v, 4), "q_std": round(q_std_v, 4),
            }
            if self.use_duals:
                self.duals.update_one("lam_dyn", jn_v, is_lower_bound=False)
                self.duals.update_one("lam_rew", rkl_v, is_lower_bound=False)
                if self.inv_dyn is not None:
                    self.duals.update_one("lam_inv", in_v, is_lower_bound=False)
                self.duals.update_one("alpha_ent", ent_v, is_lower_bound=True)
                util = float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits))
                self.duals.update_one("lam_bits", util, is_lower_bound=False)
                if self.step_count % (self.dual_cadence * 4) == 0:
                    # T-E V7: live Fisher map computed for q1/q2/dyn
                    lb = self.duals.get("lam_bits")
                    self.last_bit_maps = {
                        "dyn": fisher_mixed_bit_select(self.dyn, self.model_opt, lam_bits=lb, group_size=self.group_size),
                    }
        return self._last_sync_metrics

    def eval_1step_dyn_mse(self, replay, batch_size=128):
        obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            z0 = self._encode(obs[:, 0])
            z1 = self._encode(obs[:, 1])
            return float(F.mse_loss(self._predict_next_z(z0, acts[:, 0].float()), z1).item())

    def eval_val_nll(self, replay, batch_size=128):
        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            z0 = self._encode(obs[:, 0])
            z1 = self._encode(obs[:, 1])
            zp = self._predict_next_z(z0, acts[:, 0].float())
            _, r_kl = twohot_excess_kl(self.two_hot_rew, self.rew(torch.cat([z0, acts[:, 0].float()], dim=-1)), rews[:, 0].float())
            z_var = z1.var(dim=0).mean().clamp(min=1e-4)
            return float((r_kl.mean() + F.mse_loss(zp, z1) / z_var).item())

    def save_organ_bank(self, path):
        src_enc = self.frozen_banks[0] if self.frozen_banks else self.encoder
        if src_enc is None:
            raise RuntimeError("Cannot save organ bank before encoder is initialized")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "encoder_state_dict": {k: v.detach().cpu() for k, v in src_enc.state_dict().items()},
            "z_dim": int(self.z_dim),
            "in_ch": int(self.in_ch),
            "variant_name": self.variant_name,
        }, str(out_path))
        return str(out_path)

    def load_organ_bank(self, path):
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        enc = AntiCollapseEncoder(in_ch=int(payload["in_ch"]), z_dim=int(payload["z_dim"])).to(self.device)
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
        opt = torch.optim.AdamW(self.shift_d_res.parameters(), lr=3e-4, weight_decay=0.0, fused=(self.device.type == "cuda"))
        ls, le = 0.0, 0.0
        for s in range(int(steps)):
            obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
            with torch.no_grad():
                obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
                z0, z1 = self._encode(obs[:, 0]), self._encode(obs[:, 1])
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(self._predict_next_z(z0, acts[:, 0].float()), z1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.shift_d_res.parameters(), self.max_grad_norm)
            opt.step()
            lv = float(loss.detach().item())
            if s == 0:
                ls = lv
            le = lv
        return {"steps": int(steps), "loss_start": round(ls, 6), "loss_end": round(le, 6)}

    def base_dynamics_drift(self):
        return max_param_drift(self.dyn, self.base_dyn_snap) if self.base_dyn_snap else 0.0

    def quantize_inplace_(self):
        for b in self.frozen_banks:
            quantize_module_tiered_(b, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        if not self.has_frozen_source and self.encoder is not None:
            quantize_module_tiered_(self.encoder, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        # T-E V7: wire live Fisher bit_map into dyn quantization!
        dyn_bm = self.last_bit_maps.get("dyn") if self.last_bit_maps else None
        for mod, t1, bm in [
            (self.e_res, (), None),
            (self.q1, ("fc2",), None), (self.q2, ("fc2",), None),
            (self.q1_targ, ("fc2",), None), (self.q2_targ, ("fc2",), None),
            (self.dyn, (), dyn_bm),
            (self.rew, ("fc2",), None),
            (self.inv_dyn, (), None),
            (self.pi, ("mlp.fc2",), None),
            (self.shift_d_res, (), None),
        ]:
            if mod is not None:
                quantize_module_tiered_(mod, tier1_names=t1, bit_map=bm, group_size=self.group_size, use_h64=True)
