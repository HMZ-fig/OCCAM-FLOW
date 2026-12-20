"""OCCAM-FLOW v5.42: Upgraded DreamerV3 Discrete Categorical RSSM (Strict Zero-GT).

Integrates T-C (all-billed <=16M bits, TwoHotSymLog [-5, 5], QuaRot H_64 +
Tier-1 int8 quantization, quantized organ-bank load), T-D (DualMirrorController
synced only every dual_cadence=50 steps with zero per-step host flushes), and
anti-collapse visual encoding (centered [-1, 1] masked frames,
AntiCollapseEncoder, InverseDynamicsHead, VICReg variance hinge).

Consumes ONLY raw 64x64x3 RGB frames, own actions a_t, and scalar rewards r_t
through the shared Layer 1 FlatBitPool and Layer 2A PatchRIPrFirewall.

Architecture summary:
- Visual encoder: AntiCollapseEncoder(in_ch=9, z_dim=256) with GroupNorm + SiLU
  + orthogonal init + LayerNorm pre-logits on centered [-1, 1] masked frames
  (quarantined decoys set to 0.0). On continual transfer, routes one or more
  int4+H_64 frozen source banks via FixedShareOrganRouter(eta=1.068) plus
  zero-init OrthogonalVisualResidual(9, 256, width=32).
- Discrete categorical RSSM: fixed GRUCell(z_flat + act_dim, 256),
  32 categoricals x 16 classes (z_flat=512, feat_dim=768) with 1% unimix
  smoothing and straight-through discrete gradients.
- Compact decoder: Linear(768, 128) -> (8, 4, 4) -> 4-layer ConvTranspose2d
  (8->32->32->16->3) reconstructing ONLY the latest causal-masked frame.
- Lossless Net2Wider MLP widths (GroupedNormAct, group_size=64, Mish):
  Stage 1 = 256, Stage 2 = 320, Stage 3 = 384 across prior, posterior, rew,
  critic, critic_targ (EMA tau=0.02), and actor.
- ALL-BILLED FlatBitPool accounting (16,000,000-bit cap, act_dim=6 safe with
  room for e_res and shift_d_res): encoder, gru, decoder, prior, posterior,
  rew, critic, critic_targ (no unbilled shadow), actor, inv_dyn, GroupNorm /
  LayerNorm fp16 params, TwoHotSymLog.bins fp32 buffer, e_res, and shift_d_res.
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
    TwoHotSymLog,
    _H64_NP,
    fisher_mixed_bit_select,
    get_amp_dtype,
    mask_and_center_gpu,
    max_param_drift,
    packed_bits_nbit,
    quantize_module_tiered_,
    quantize_weight_tensor_bits_,
    snapshot_params,
    vicreg_var_loss,
    widen_grouped_norm,
    widen_linear_in,
    widen_linear_out,
)


STAGE_WIDTHS = {1: 256, 2: 320, 3: 384}


# =============================================================================
# 1. CATEGORICAL HELPERS & TIERED QUAROT H_64 BIT ACCOUNTING / QUANTIZATION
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


def _count_rssm_tiered_bits(module, tier1_names=(), bit_map=None, group_size=64):
    """Exact packed bit count covering Conv2d/Linear/ConvTranspose2d/GRUCell + Norms."""
    gs = int(group_size)
    t1 = set(tier1_names)
    total_bits = 0
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
            nw = int(mod.weight.numel())
            ns = max(1, (nw + gs - 1) // gs)
            nb_bias = int(mod.bias.numel()) if mod.bias is not None else 0
            if bit_map is not None and name in bit_map:
                nb = int(bit_map[name])
            elif name in t1:
                nb = 8
            else:
                nb = 4
            total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
        elif isinstance(mod, nn.GRUCell):
            for w_name, b_name in (("weight_ih", "bias_ih"), ("weight_hh", "bias_hh")):
                w = getattr(mod, w_name)
                b = getattr(mod, b_name, None)
                nw = int(w.numel())
                ns = max(1, (nw + gs - 1) // gs)
                nb_bias = int(b.numel()) if b is not None else 0
                full_name = f"{name}.{w_name}".lstrip(".")
                if bit_map is not None and full_name in bit_map:
                    nb = int(bit_map[full_name])
                elif full_name in t1:
                    nb = 8
                else:
                    nb = 4
                total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
        elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and mod.weight is not None:
            total_bits += int(mod.weight.numel()) * 16 + (int(mod.bias.numel()) * 16 if mod.bias is not None else 0)
    return int(total_bits)


def _quantize_rssm_tiered_(module, tier1_names=(), bit_map=None, group_size=64, use_h64=True):
    """In-place QuaRot H_64 + Tier-1 int8 / mixed {2,4,8} quantization for RSSM."""
    t1 = set(tier1_names)
    total_bits = 0
    h64_cache = {}
    with torch.no_grad():
        for name, mod in module.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
                if bit_map is not None and name in bit_map:
                    nb = int(bit_map[name])
                elif name in t1:
                    nb = 8
                else:
                    nb = 4
                dev = mod.weight.device
                if dev not in h64_cache:
                    h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
                nw, ns = quantize_weight_tensor_bits_(
                    mod.weight.data,
                    n_bits=nb,
                    group_size=group_size,
                    use_h64=use_h64,
                    h64_t=h64_cache[dev],
                )
                nb_bias = int(mod.bias.numel()) if mod.bias is not None else 0
                total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
            elif isinstance(mod, nn.GRUCell):
                for w_name, b_name in (("weight_ih", "bias_ih"), ("weight_hh", "bias_hh")):
                    w = getattr(mod, w_name)
                    b = getattr(mod, b_name, None)
                    full_name = f"{name}.{w_name}".lstrip(".")
                    if bit_map is not None and full_name in bit_map:
                        nb = int(bit_map[full_name])
                    elif full_name in t1:
                        nb = 8
                    else:
                        nb = 4
                    dev = w.device
                    if dev not in h64_cache:
                        h64_cache[dev] = torch.from_numpy(_H64_NP).to(dev)
                    nw, ns = quantize_weight_tensor_bits_(
                        w.data,
                        n_bits=nb,
                        group_size=group_size,
                        use_h64=use_h64,
                        h64_t=h64_cache[dev],
                    )
                    nb_bias = int(b.numel()) if b is not None else 0
                    total_bits += packed_bits_nbit(nw, nb, ns, scale_bits=8, header_bits=16 + 16 * nb_bias)
            elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm)) and mod.weight is not None:
                total_bits += int(mod.weight.numel()) * 16 + (int(mod.bias.numel()) * 16 if mod.bias is not None else 0)
    return int(total_bits)


# =============================================================================
# 2. COMPACT DECODER & LOSSLESS WIDENING MLP
# =============================================================================


class _CompactConvDecoder(nn.Module):
    """Compact latest-frame ConvTranspose2d decoder: 768 -> 128 -> (8,4,4) -> (3,64,64)."""

    def __init__(self, feat_dim=768, out_ch=3):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.out_ch = int(out_ch)
        self.fc = nn.Linear(self.feat_dim, 8 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(8, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(16, self.out_ch, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, feat):
        orig = feat.shape[:-1]
        flat = feat.reshape(-1, self.feat_dim)
        h = self.fc(flat).reshape(-1, 8, 4, 4)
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
# 3. OCCAM-FLOW v5.42 AGENT
# =============================================================================


class OccamV542Agent(BaseV54Agent):
    """Upgraded DreamerV3 discrete categorical RSSM with T-C/T-D and anti-collapse."""

    variant_name = "v542"

    def __init__(
        self,
        act_dim,
        device="cpu",
        b_core_bits=16_000_000,
        frame_stack=3,
        seed=0,
        group_size=64,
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
        # In centered [-1, 1] space MSE is 4x [0, 1] space: 25.0 matches v5.32's 100.0
        self.recon_base_scale = 25.0
        self.var_weight = 1.0
        self.gamma = 0.99
        self.lam = 0.95
        self.critic_tau = 0.02
        self.log_std_min = -5.0
        self.log_std_max = 1.5
        self.grad_clip = 100.0
        self.wm_lr = 3e-4
        self.actor_lr = 1e-4
        self.critic_lr = 1e-4

        self.seq_len = 12 if self.device.type == "cuda" else 6
        self.imag_horizon = 15 if self.device.type == "cuda" else 6
        self.dual_cadence = 50
        self.num_bins = 101

        # T-C free resolution win: [-5, 5] doubles bin resolution at 0 extra bits
        self.two_hot = TwoHotSymLog(num_bins=self.num_bins, vmin=-6.0, vmax=6.0).to(self.device)
        self.ret_scale = RunningScale(tau=0.01, min_scale=1.0)

        # Tune T-D dual targets for RSSM centered [-1, 1] recon / entropy floor
        self.duals.cfg["lam_dyn"]["hi"] = 10.0
        self.duals.cfg["lam_dyn"]["tgt"] = 0.04
        self.duals.cfg["alpha_ent"]["tgt"] = 0.2 * float(self.act_dim)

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
        self.inv_dyn = None
        self.shift_d_res = None

        self._opt_wm = None
        self._opt_actor = None
        self._opt_critic = None
        self._wm_trainable_params = []
        self._head_gen = {}
        self._critic_targ_shadow_bits = 0  # Everything is billed inside self.pool
        self._two_hot_bins_bits = 0
        self.last_e_std = 0.0
        self.last_bit_map = {}
        self._last_sync_metrics = {
            "total": 0.0,
            "recon": 0.0,
            "kl": 0.0,
            "rew": 0.0,
            "inv": 0.0,
            "var": 0.0,
            "critic": 0.0,
            "actor": 0.0,
            "ent": 0.0,
            "e_std": 0.0,
            "z_std": 0.0,
            "a_std": 0.0,
            "q_std": 0.0,
        }

        # Episode recurrent state & lossless Net2Wider eval replay guard
        self._h = None
        self._z = None
        self._prev_a = None
        self._pre_act_state = None
        self._eval_just_widened = False

    # -------------------------------------------------------------------------
    # AMP, billing & optimizer helpers
    # -------------------------------------------------------------------------

    def _amp_ctx(self):
        dt = get_amp_dtype(self.device)
        if dt is not None:
            return torch.amp.autocast("cuda", dtype=dt)
        return nullcontext()

    def _bill_tiered(self, key, module, tier1_names=(), tier="topology", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        bits = _count_rssm_tiered_bits(module, tier1_names=tier1_names, group_size=self.group_size)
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

    def _bill_raw_bits(self, key, bits, tier="topology", frozen=True):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        rec = FlowRecord(
            rid=new_rid,
            bits=int(bits),
            tier=str(tier),
            active=True,
            frozen=bool(frozen),
            payload={"stage": self.stage},
        )
        evict = (prev_rid,) if (prev_rid is not None and prev_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            raise RuntimeError(f"FlatBitPool commit failed for {new_rid}: {why} (bits={bits})")
        self._head_gen[key] = new_rid
        return int(bits)

    def _evict_key_if_present(self, key):
        prev_rid = self._head_gen.pop(key, None)
        if prev_rid is not None and prev_rid in self.pool.records:
            self.pool.commit(add_records=(), evict_ids=(prev_rid,))

    def _bill_base_modules(self):
        if not self.has_frozen_source and self.encoder is not None:
            self._bill_tiered("encoder", self.encoder, tier1_names=("conv.0",), frozen=False)
        self._bill_tiered("gru", self.gru, tier1_names=(), frozen=False)
        self._bill_tiered("decoder", self.decoder, tier1_names=("deconv.6",), frozen=False)
        self._bill_tiered("inv_dyn", self.inv_dyn, tier1_names=(), frozen=False)
        self._two_hot_bins_bits = self._bill_raw_bits(
            "two_hot_bins", int(self.two_hot.bins.numel()) * 32, tier="topology", frozen=True
        )

    def _bill_widenable_heads(self):
        # Tier-1 int8 on continuous-output heads (rew, critic, critic_targ, actor);
        # Tier-3 int4 + QuaRot H_64 on high-width categorical logit MLPs (prior, posterior).
        self._bill_tiered("prior", self.prior, tier1_names=(), frozen=False)
        self._bill_tiered("posterior", self.posterior, tier1_names=(), frozen=False)
        self._bill_tiered("rew", self.rew, tier1_names=("fc2",), frozen=False)
        self._bill_tiered("critic", self.critic, tier1_names=("fc2",), frozen=False)
        self._bill_tiered("critic_targ", self.critic_targ, tier1_names=("fc2",), frozen=True)
        self._bill_tiered("actor", self.actor, tier1_names=("fc2",), frozen=False)

    def _build_optimizers(self):
        wm_mods = [self.prior, self.posterior, self.rew, self.decoder, self.inv_dyn]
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
            if mod is None:
                continue
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    wm_params.append(p)
                    seen.add(id(p))
        self._wm_trainable_params = wm_params

        fused = self.device.type == "cuda"
        self._opt_wm = (
            torch.optim.AdamW(wm_params, lr=self.wm_lr, eps=1e-8, weight_decay=1e-6, fused=fused)
            if wm_params
            else None
        )
        actor_params = [p for p in self.actor.parameters() if p.requires_grad] if self.actor is not None else []
        critic_params = [p for p in self.critic.parameters() if p.requires_grad] if self.critic is not None else []
        self._opt_actor = (
            torch.optim.AdamW(actor_params, lr=self.actor_lr, eps=1e-5, weight_decay=1e-6, fused=fused)
            if actor_params
            else None
        )
        self._opt_critic = (
            torch.optim.AdamW(critic_params, lr=self.critic_lr, eps=1e-5, weight_decay=1e-6, fused=fused)
            if critic_params
            else None
        )

    def _init_rssm_and_heads(self, dw):
        self.gru = nn.GRUCell(self.z_flat + self.act_dim, self.h_dim).to(self.device)
        self.decoder = _CompactConvDecoder(self.feat_dim, out_ch=3).to(self.device)
        self.inv_dyn = InverseDynamicsHead(self.embed_dim, self.act_dim, hidden=128).to(self.device)
        self.prior = _WideningMLP(self.h_dim, dw, self.z_flat, group_size=self.group_size, act="mish").to(self.device)
        self.posterior = _WideningMLP(
            self.h_dim + self.embed_dim, dw, self.z_flat, group_size=self.group_size, act="mish"
        ).to(self.device)
        self.rew = _WideningMLP(self.feat_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.critic = _WideningMLP(self.feat_dim, dw, self.num_bins, group_size=self.group_size, act="mish").to(self.device)
        self.critic_targ = _WideningMLP(
            self.feat_dim, dw, self.num_bins, group_size=self.group_size, act="mish"
        ).to(self.device)
        self.critic_targ.load_state_dict(self.critic.state_dict())
        self.critic_targ.requires_grad_(False)
        self.actor = _WideningMLP(
            self.feat_dim, dw, 2 * self.act_dim, group_size=self.group_size, act="mish"
        ).to(self.device)
        with torch.no_grad():
            nn.init.orthogonal_(self.actor.fc2.weight, gain=0.05)
            nn.init.zeros_(self.actor.fc2.bias)

    def _widen_heads_only(self, dw):
        self.prior.widen_(dw)
        self.posterior.widen_(dw)
        self.rew.widen_(dw)
        self.critic.widen_(dw)
        self.critic_targ.widen_(dw)
        self.critic_targ.requires_grad_(False)
        self.actor.widen_(dw)

    def estimate_next_stage_bits(self, target_stage):
        ts = int(target_stage)
        if ts not in STAGE_WIDTHS or ts <= self.stage:
            return int(self.pool.used_bits)
        tmp = copy.deepcopy(self)
        tmp._widen_heads_only(STAGE_WIDTHS[ts])
        extra = 0
        for key, mod, t1 in (
            ("prior", tmp.prior, ()),
            ("posterior", tmp.posterior, ()),
            ("rew", tmp.rew, ("fc2",)),
            ("critic", tmp.critic, ("fc2",)),
            ("critic_targ", tmp.critic_targ, ("fc2",)),
            ("actor", tmp.actor, ("fc2",)),
        ):
            old_b = self.pool.records[self._head_gen[key]].bits if key in self._head_gen else 0
            new_b = _count_rssm_tiered_bits(mod, tier1_names=t1, group_size=self.group_size)
            extra += new_b - old_b
        return int(self.pool.used_bits + extra)

    # -------------------------------------------------------------------------
    # Core forward primitives
    # -------------------------------------------------------------------------

    def _encode(self, x):
        if self.has_frozen_source and len(self.frozen_banks) > 0:
            with torch.no_grad():
                if len(self.frozen_banks) == 1:
                    base_e = self.frozen_banks[0](x)
                else:
                    w = self.router.weights()
                    base_e = sum(float(wj) * b(x) for wj, b in zip(w, self.frozen_banks))
            if self.e_res is not None:
                return base_e + self.e_res(x)
            return base_e
        e = self.encoder(x)
        if self.e_res is not None:
            e = e + self.e_res(x)
        return e

    def _gru_step(self, h, z, act):
        h_f = h.float()
        za_f = torch.cat([z.float(), act.float()], dim=-1)
        h_next = self.gru(za_f, h_f)
        if self.shift_d_res is not None:
            res_in = torch.cat([h_f, za_f], dim=-1)
            res_dt = next(self.shift_d_res.parameters()).dtype
            h_next = h_next + self.shift_d_res(res_in.to(dtype=res_dt)).float()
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
            return self.get_budget_stats()
        if self.stage == 0:
            dw = STAGE_WIDTHS[1]
            self.encoder = AntiCollapseEncoder(in_ch=self.in_ch, z_dim=self.embed_dim).to(self.device)
            self._init_rssm_and_heads(dw)
            self.stage = 1
            self._bill_base_modules()
            self._bill_widenable_heads()
            self._build_optimizers()
            self.reset_episode()
            if ts > 1:
                return self.sprout_stage(ts)
            return self.get_budget_stats()

        for s in range(self.stage + 1, ts + 1):
            dw = STAGE_WIDTHS[s]
            self._widen_heads_only(dw)
            self.stage = s
            self._bill_widenable_heads()
        self._build_optimizers()
        self._eval_just_widened = True
        return self.get_budget_stats()

    def reset_episode(self):
        self._h = torch.zeros((1, self.h_dim), device=self.device, dtype=torch.float32)
        self._z = torch.zeros((1, self.z_flat), device=self.device, dtype=torch.float32)
        self._prev_a = torch.zeros((1, self.act_dim), device=self.device, dtype=torch.float32)
        self._pre_act_state = None
        self._eval_just_widened = False

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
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
            obs_t = torch.as_tensor(obs_stack_u8, device=self.device)
            if obs_t.ndim == 3:
                obs_t = obs_t.unsqueeze(0)
            x = mask_and_center_gpu(obs_t, self.mask_8x8_t, dtype=torch.float32)
            embed = self._encode(x).float()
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
    # World model + imagination actor-critic update (zero per-step syncs)
    # -------------------------------------------------------------------------

    def update(self, replay, batch_size=256):
        if self.stage == 0 or self._opt_wm is None:
            raise RuntimeError("Cannot call update() before stage >= 1")
        self.step_count += 1

        b = int(batch_size)
        h_seq_len = int(self.seq_len)
        h_imag = int(self.imag_horizon)
        obs_u8, acts, rews = replay.sample_sequences(b, h_seq_len, self.device)
        t_len = h_seq_len + 1
        acts_f = acts.float()
        rews_f = rews.float()
        amp_dt = get_amp_dtype(self.device)

        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 1.0
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 1e-3

        # 1. World model + anti-collapse anchors update
        self._opt_wm.zero_grad(set_to_none=True)
        with self._amp_ctx():
            obs_m = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=amp_dt)
            obs_aug = self.aug.shift_seq(obs_m)
            target_img = obs_aug[:, :, -3:].float()  # Latest centered causal-masked frame
            embeds = self._encode(obs_aug)           # (B, T, embed_dim)
            embeds_f = embeds.float()

            h = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
            z = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
            zero_a = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)

            h_list = []
            z_list = []
            prior_list = []
            post_list = []
            for t in range(t_len):
                prev_a = zero_a if t == 0 else acts_f[:, t - 1]
                h = self._gru_step(h, z, prev_a)
                pr_l = self.prior(h)
                po_l = self.posterior(torch.cat([h, embeds_f[:, t]], dim=-1))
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
            recon_loss = F.mse_loss(recon_pred.float(), target_img)

            rew_logits = self.rew(feat_seq[:, 1:])
            rew_loss = self.two_hot.soft_ce(rew_logits, rews_f).mean()

            prior_probs = _unimix_probs(prior_logits, n_classes=self.n_classes, unimix=self.unimix)
            post_probs = _unimix_probs(post_logits, n_classes=self.n_classes, unimix=self.unimix)
            kl_dyn = _categorical_kl(post_probs.detach(), prior_probs).sum(dim=-1)
            kl_rep = _categorical_kl(post_probs, prior_probs.detach()).sum(dim=-1)
            kl_dyn_fb = torch.clamp(kl_dyn, min=self.free_nats).mean()
            kl_rep_fb = torch.clamp(kl_rep, min=self.free_nats).mean()
            kl_loss = self.dyn_weight * kl_dyn_fb + self.rep_weight * kl_rep_fb

            # Anti-collapse anchors: inverse dynamics on (e_t, e_{t+1}) + VICReg var hinge
            e_cur = embeds_f[:, :-1].reshape(-1, self.embed_dim)
            e_nxt = embeds_f[:, 1:].reshape(-1, self.embed_dim)
            a_inv = self.inv_dyn(e_cur, e_nxt)
            inv_loss = F.mse_loss(a_inv.float(), acts_f.reshape(-1, self.act_dim))
            var_loss = vicreg_var_loss(embeds_f, target_std=1.0)

            wm_loss = (
                lam_dyn * (self.recon_base_scale * recon_loss + kl_loss)
                + lam_rew * rew_loss
                + lam_inv * inv_loss
                + self.var_weight * var_loss
            )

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
            with self._amp_ctx():
                imag_feats = [s_0]
                imag_ents = []
                imag_acts = []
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
                    imag_acts.append(a_t)

                imag_feats_all = torch.stack(imag_feats, dim=0)  # (H+1, N, feat_dim)
                imag_ents_t = torch.stack(imag_ents, dim=0)      # (H, N)
                imag_acts_t = torch.stack(imag_acts, dim=0)      # (H, N, act_dim)

                imag_rew = self.two_hot.decode(self.rew(imag_feats_all[1:]))
                imag_targ_v = self.two_hot.decode(self.critic_targ(imag_feats_all))

                lam_returns = torch.empty_like(imag_rew)
                next_ret = imag_targ_v[-1]
                for t in range(h_imag - 1, -1, -1):
                    next_v = imag_targ_v[t + 1]
                    next_ret = imag_rew[t] + self.gamma * ((1.0 - self.lam) * next_v + self.lam * next_ret)
                    lam_returns[t] = next_ret

                # Sync RunningScale quantile only at dual cadence (zero per-step flush)
                if self.step_count % self.dual_cadence == 0 or not self.ret_scale._initialized:
                    self.ret_scale.update(lam_returns)
                adv = lam_returns - imag_targ_v[:-1].detach()
                norm_adv = self.ret_scale(adv)
                discounts = torch.pow(
                    torch.tensor(self.gamma, device=self.device, dtype=torch.float32),
                    torch.arange(h_imag, device=self.device, dtype=torch.float32),
                ).unsqueeze(-1)
                actor_loss = -(discounts * (norm_adv + alpha_ent * imag_ents_t)).mean()

            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self._opt_actor.step()

            # Critic update on detached imagined states and TD(lambda) returns
            with self._amp_ctx():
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

        # 4. Sync telemetry & T-D dual mirror updates ONLY every dual_cadence steps
        if self.step_count % self.dual_cadence == 0 or self.step_count == 1:
            with torch.no_grad():
                e_std_v = float(embeds_f.detach().reshape(-1, self.embed_dim).std(dim=0).mean().item())
                z_std_v = float(z_seq.detach().float().reshape(-1, self.z_flat).std(dim=0).mean().item())
                a_std_v = float(imag_acts_t.detach().float().std().item())
                q_std_v = float(imag_targ_v.detach().float().std().item())
                ent_v = float(imag_ents_t.detach().mean().item())
                recon_v = float(recon_loss.detach().item())
                kl_v = float(kl_loss.detach().item())
                rew_v = float(rew_loss.detach().item())
                inv_v = float(inv_loss.detach().item())
                var_v = float(var_loss.detach().item())
                critic_v = float(critic_loss.detach().item())
                actor_v = float(actor_loss.detach().item())
                wm_v = float(wm_loss.detach().item())
            self.last_e_std = e_std_v
            self.last_z_std = z_std_v
            self.last_act_std = a_std_v
            self.last_q_std = q_std_v
            self._last_sync_metrics = {
                "total": round(wm_v + critic_v + actor_v, 4),
                "recon": round(recon_v, 5),
                "kl": round(kl_v, 4),
                "rew": round(rew_v, 4),
                "inv": round(inv_v, 4),
                "var": round(var_v, 4),
                "critic": round(critic_v, 4),
                "actor": round(actor_v, 4),
                "ent": round(ent_v, 3),
                "e_std": round(e_std_v, 5),
                "z_std": round(z_std_v, 5),
                "a_std": round(a_std_v, 4),
                "q_std": round(q_std_v, 4),
            }
            if self.use_duals:
                self.duals.update_one("lam_dyn", recon_v, is_lower_bound=False)
                self.duals.update_one("lam_rew", rew_v, is_lower_bound=False)
                self.duals.update_one("lam_inv", inv_v, is_lower_bound=False)
                self.duals.update_one("alpha_ent", ent_v, is_lower_bound=True)
                util = float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits))
                self.duals.update_one("lam_bits", util, is_lower_bound=False)
                if self.step_count % (self.dual_cadence * 4) == 0:
                    self.last_bit_map = fisher_mixed_bit_select(
                        self.critic, self._opt_critic, lam_bits=self.duals.get("lam_bits"), group_size=self.group_size
                    )

        return self._last_sync_metrics

    # -------------------------------------------------------------------------
    # Diagnostic evaluations (shift detector & endogenous growth hooks)
    # -------------------------------------------------------------------------

    def eval_1step_dyn_mse(self, replay, batch_size=128):
        obs_u8, acts, _ = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            embeds = self._encode(obs).float()
            b = obs.shape[0]
            h0 = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
            z0 = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
            a0 = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)
            h = self._gru_step(h0, z0, a0)
            po0 = self.posterior(torch.cat([h, embeds[:, 0]], dim=-1))
            z, _ = _sample_st_categorical(po0, self.n_cats, self.n_classes, self.unimix, deterministic=True)
            h1 = self._gru_step(h, z, acts[:, 0].float())
            pr_p = _unimix_probs(
                self.prior(h1).reshape(b, self.n_cats, self.n_classes),
                n_classes=self.n_classes,
                unimix=self.unimix,
            )
            po_p = _unimix_probs(
                self.posterior(torch.cat([h1, embeds[:, 1]], dim=-1)).reshape(b, self.n_cats, self.n_classes),
                n_classes=self.n_classes,
                unimix=self.unimix,
            )
            return float(F.mse_loss(pr_p, po_p).item())

    def eval_val_nll(self, replay, batch_size=128):
        obs_u8, acts, rews = replay.sample_sequences(int(batch_size), 1, self.device)
        with torch.no_grad():
            obs = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
            embeds = self._encode(obs).float()
            b = obs.shape[0]
            h0 = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
            z0 = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
            a0 = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)
            h = self._gru_step(h0, z0, a0)
            po0 = self.posterior(torch.cat([h, embeds[:, 0]], dim=-1))
            z, _ = _sample_st_categorical(po0, self.n_cats, self.n_classes, self.unimix, deterministic=True)
            h1 = self._gru_step(h, z, acts[:, 0].float())
            po1 = self.posterior(torch.cat([h1, embeds[:, 1]], dim=-1))
            z1, _ = _sample_st_categorical(po1, self.n_cats, self.n_classes, self.unimix, deterministic=True)
            feat1 = torch.cat([h1, z1], dim=-1)
            r_ce = self.two_hot.soft_ce(self.rew(feat1), rews[:, 0].float()).mean()
            rec_mse = F.mse_loss(self.decoder(feat1).float(), obs[:, 1, -3:].float())
            return float((r_ce + 10.0 * rec_mse).item())

    # -------------------------------------------------------------------------
    # QuaRot H_64 + Tier-1 int8 quantization
    # -------------------------------------------------------------------------

    def quantize_inplace_(self):
        for bank in self.frozen_banks:
            _quantize_rssm_tiered_(bank, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        if not self.has_frozen_source and self.encoder is not None:
            _quantize_rssm_tiered_(self.encoder, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        for mod, t1 in (
            (self.e_res, ()),
            (self.gru, ()),
            (self.decoder, ("deconv.6",)),
            (self.prior, ()),
            (self.posterior, ()),
            (self.rew, ("fc2",)),
            (self.critic, ("fc2",)),
            (self.critic_targ, ("fc2",)),
            (self.actor, ("fc2",)),
            (self.inv_dyn, ()),
            (self.shift_d_res, ()),
        ):
            if mod is not None:
                _quantize_rssm_tiered_(mod, tier1_names=t1, group_size=self.group_size, use_h64=True)

    # -------------------------------------------------------------------------
    # Continual transfer (int4+H_64 frozen banks + FixedShare router + E_res)
    # -------------------------------------------------------------------------

    def save_organ_bank(self, path):
        src_enc = self.frozen_banks[0] if self.frozen_banks else self.encoder
        if src_enc is None:
            raise RuntimeError("Cannot save organ bank before stage>=1")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant_name": self.variant_name,
            "in_ch": int(self.in_ch),
            "embed_dim": int(self.embed_dim),
            "encoder_state_dict": {k: v.detach().cpu() for k, v in src_enc.state_dict().items()},
        }
        torch.save(payload, str(out_path))
        return str(out_path)

    def load_organ_bank(self, path):
        """Load & int4+H_64-quantize frozen source encoder (fixes v5.32 bug) + E_res."""
        payload = torch.load(str(path), map_location=self.device, weights_only=True)
        if int(payload["in_ch"]) != self.in_ch or int(payload["embed_dim"]) != self.embed_dim:
            raise ValueError(
                f"Organ bank shape mismatch: expected in_ch={self.in_ch}, embed_dim={self.embed_dim}; "
                f"got in_ch={payload['in_ch']}, embed_dim={payload['embed_dim']}"
            )
        enc = AntiCollapseEncoder(in_ch=int(payload["in_ch"]), z_dim=int(payload["embed_dim"])).to(self.device)
        enc.load_state_dict(payload["encoder_state_dict"])
        # T-C bug fix: quantize frozen bank to exact int4 + QuaRot H_64 on load
        quantize_module_tiered_(enc, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()

        idx = len(self.frozen_banks)
        self.frozen_banks.append(enc)
        self.frozen_bank_snaps.append(snapshot_params(enc))
        if idx == 0:
            self._evict_key_if_present("encoder")
            self.encoder = enc
            self.frozen_encoder_snap = self.frozen_bank_snaps[0]
            self.has_frozen_source = True
            self.router = FixedShareOrganRouter(n_organs=1, eta=1.068, alpha=0.05)
            self.organ_bank_meta = {
                "path": str(path),
                "source_variant": str(payload.get("variant_name", "")),
                "embed_dim": int(self.embed_dim),
            }
        else:
            self.router.add_organ()
        self._bill_tiered(f"frozen_bank_{idx}", enc, tier1_names=("conv.0",), frozen=True)
        if self.e_res is None:
            self.e_res = OrthogonalVisualResidual(self.in_ch, self.embed_dim, width=32).to(self.device)
            self._bill_tiered("e_res", self.e_res, tier1_names=(), frozen=False)
        if self.stage == 0:
            self._init_rssm_and_heads(STAGE_WIDTHS[1])
            self.stage = 1
            self._bill_base_modules()
            self._bill_widenable_heads()
        self._build_optimizers()
        self.reset_episode()
        return self.get_budget_stats()

    def frozen_source_drift(self):
        if not self.frozen_bank_snaps:
            return 0.0
        return max(max_param_drift(b, s) for b, s in zip(self.frozen_banks, self.frozen_bank_snaps))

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
            if self.shift_d_res is None:
                self.shift_d_res = ResidualShiftDynamics(
                    self.h_dim + self.z_flat + self.act_dim, self.h_dim, hidden=128
                ).to(self.device)
                shift_bits = self._bill_tiered("shift_d_res", self.shift_d_res, tier1_names=(), frozen=False)
            else:
                shift_bits = self.pool.records[self._head_gen["shift_d_res"]].bits
            self._build_optimizers()

            opt_shift = torch.optim.AdamW(
                self.shift_d_res.parameters(),
                lr=3e-4,
                eps=1e-8,
                weight_decay=1e-6,
                fused=(self.device.type == "cuda"),
            )
            shift_h = min(4, int(self.seq_len))
            loss_first = 0.0
            loss_last = 0.0
            for s in range(int(steps)):
                obs_u8, acts, _ = replay.sample_sequences(int(batch_size), shift_h, self.device)
                obs_m = mask_and_center_gpu(obs_u8, self.mask_8x8_t, dtype=torch.float32)
                with torch.no_grad():
                    embeds = self._encode(obs_m).float()

                b = obs_m.shape[0]
                acts_f = acts.float()
                h = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
                z = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
                zero_a = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)

                opt_shift.zero_grad(set_to_none=True)
                with self._amp_ctx():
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
                        h = self._gru_step(h, z, acts_f[:, t - 1])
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

                    loss = (kl_acc + self.recon_base_scale * recon_acc) / float(shift_h)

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
            "loss_first": round(loss_first, 6),
            "loss_last": round(loss_last, 6),
            "shift_d_res_bits": int(shift_bits),
        }

    def base_dynamics_drift(self):
        if self.gru is not None and self.base_dyn_snap:
            return max_param_drift(self.gru, self.base_dyn_snap)
        return 0.0

    def get_budget_stats(self):
        stats = super().get_budget_stats()
        stats["critic_targ_shadow_bits"] = int(self._critic_targ_shadow_bits)
        stats["two_hot_bins_bits"] = int(self._two_hot_bins_bits)
        stats["all_billed"] = True
        return stats
