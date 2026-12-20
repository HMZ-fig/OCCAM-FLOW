"""OCCAM-FLOW v5.6 Unified SOTA Agent (T-F + T-G Integrated, Strict Zero-GT).

Combines ALL verified v5.5 strengths (V1-V10 exact bounds, bootstrap inv_dyn
apoptosis, PatchRIPrFirewall, FlatBitPool(16M), 0.0 frozen drift) with T-F and
T-G breakthroughs:
  1. Decoupled encoder freeze vs head widening (Stage 1->2->3 post-freeze) +
     EndogenousGrowthGate fix (h_eff = pool.capacity_bits, edit_tax=0.109).
  2. Plasticity reset (Shrink-and-Perturb lambda=0.3 on freeze) + periodic ReDo
     dead-neuron reset + DroQ dropout/weight_decay (0 extra neural bits).
  3. Conditional H-step GPU latent MPPI planner (0 extra bits w/ 2-Q, optional
     3-Q or 5-Q TD-MPC2 ensemble with Q.fc2=int4 option for Layout F < 16M).
  4. Zero-GT NGU-style sparse-void breaker: 3-head Plan2Explore dynamics
     disagreement x episodic RE3 Hellinger k-NN (SimNorm(8) simplex), added
     ONLY to TD target r_n via beta_t = beta_0 * exp(-20 * ema_nz).
  5. AcuityEncoder (stride=[2,2,2,1] + 1x1 64->16) & PatchRIPrFirewall16 (S=16).
  6. FactoredOrthoResidual (w=16, r=32 = 235K b, 0.146x E_enc) with per-block
     orthogonal gating u = alpha*u0 + r_perp (0.0 frozen drift, breaks DPI wall).
  7. True multi-bank FixedShareOrganRouter (variance-normalized dynamics loss
     in each bank's own latent coords; hard MAP deployment, 0.0 interference).
  8. 5-conjunct endogenous freeze trigger + TwoSidedCompressionLossGate.
  9. Live {4,8} H_64 QAT/STE + LedgerJ Fisher selector + always-on recent-slice
     OnlineShiftDetector working in BOTH RGB and latent_mode.
 10. Optional safe beta-NLL HeteroscedasticUncertaintyHead + online SlowContext.
"""
from collections import deque
from contextlib import nullcontext
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from occam_v543_minconstraint import GroupedMLP, STAGE_WIDTHS  # noqa: E402
from occam_v55_unified import (  # noqa: E402
    MonotoneSquashedPolicy,
    compute_exact_twohot_bounds,
    physical_invariant_gamma,
    twohot_excess_kl,
)
from v54_common import (  # noqa: E402
    AntiCollapseEncoder,
    BaseV54Agent,
    DualMirrorController,
    EndogenousGrowthGate,
    FlowRecord,
    InverseDynamicsHead,
    PatchRIPrFirewall,
    RandomShiftAug,
    ResidualShiftDynamics,
    RunningScale,
    SimNorm,
    TwoHotSymLog,
    _H64_NP,
    count_module_tiered_bits,
    get_amp_dtype,
    max_param_drift,
    quantize_module_tiered_,
    snapshot_params,
    vicreg_var_loss,
)
from v56_components import (  # noqa: E402
    AcuityEncoder,
    BankEntry,
    BetaNLLUncertaintyHead,
    DroQGroupedMLP,
    EpisodicRE3Buffer,
    FactoredOrthoResidual,
    PatchRIPrFirewall16,
    SlowContextEncoderV56,
    apply_ste_to_module_,
    latent_mppi_plan,
    ledger_fisher_bit_select_48,
    mask_and_center_grid_gpu,
    redo_reset_dead_neurons_,
    restore_ste_backups_,
    sample_balanced_sequences,
    sample_recent_rgb,
    save_bank_v56,
    shrink_and_perturb_,
)


class OccamV56Agent(BaseV54Agent):
    """Unified T-F + T-G OCCAM-FLOW v5.6 agent."""

    variant_name = "v56"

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
        # v5.6 modular switches (all strict Zero-GT)
        grid_size=8,
        acuity=False,
        num_q=2,
        q_fc2_int4=False,
        n_dyn=1,
        use_re3=False,
        re3_max_len=500,
        beta_expl=0.05,
        beta_expl_decay=20.0,
        balanced_reward_frac=0.0,
        alpha_life_max=2.0,
        aug_pad=3,
        mppi_horizon=0,
        mppi_samples=128,
        mppi_iters=2,
        mppi_elites=32,
        mppi_train_prob=0.5,
        droq_dropout=0.0,
        weight_decay=0.0,
        plasticity_reset=False,
        shrink_lam=0.3,
        redo_every=20_000,
        qat_ste=False,
        qat_ste_every=1,
        use_meta=False,
        ctx_dim=16,
        ctx_ema=0.05,
        ctx_lr_scale=0.3,
        factored_eres=True,
        eres_width=16,
        eres_rank=32,
        bank_id="task0",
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
        self.pi_lr = float(pi_lr)
        self.dual_cadence = 50
        self.max_grad_norm = 10.0
        self.num_bins_q = 121
        self.num_bins_rew = 101
        self.a_var_floor = (self.a_max ** 2) / 3.0

        # T-G Bug 3 fix: calibrate EndogenousGrowthGate edit_tax to pool capacity!
        self.growth_gate = EndogenousGrowthGate(self.ledger, self.pressure, h_eff=float(self.pool.capacity_bits))
        from v54_common import FixedShareOrganRouter
        self.router = FixedShareOrganRouter(n_organs=1, eta=1.068, alpha=0.05)

        # v5.6 config
        self.grid_size = int(grid_size)
        if self.grid_size == 16:
            self.firewall = PatchRIPrFirewall16(grid_size=16)
        else:
            self.firewall = PatchRIPrFirewall(grid_size=8)
        self.acuity = bool(acuity)
        self.num_q = max(2, int(num_q))
        self.q_fc2_int4 = bool(q_fc2_int4)
        self.n_dyn = max(1, int(n_dyn))
        self.use_re3 = bool(use_re3)
        self.beta_expl = float(beta_expl)
        self.beta_expl_decay = float(beta_expl_decay)
        self.balanced_reward_frac = float(balanced_reward_frac)
        self.alpha_life_max = float(alpha_life_max)
        self.aug_pad = int(aug_pad)
        self.mppi_horizon = int(mppi_horizon)
        self.mppi_samples = int(mppi_samples)
        self.mppi_iters = int(mppi_iters)
        self.mppi_elites = int(mppi_elites)
        self.mppi_train_prob = float(mppi_train_prob)
        self.droq_dropout = float(droq_dropout)
        self.weight_decay = float(weight_decay)
        self.plasticity_reset = bool(plasticity_reset)
        self.shrink_lam = float(shrink_lam)
        self.redo_every = int(redo_every)
        self.qat_ste = bool(qat_ste)
        self.qat_ste_every = max(1, int(qat_ste_every))
        self.use_meta = bool(use_meta)
        self.ctx_dim = int(ctx_dim)
        self.ctx_ema = float(ctx_ema)
        self.ctx_lr_scale = float(ctx_lr_scale)
        self.factored_eres = bool(factored_eres)
        self.eres_width = int(eres_width)
        self.eres_rank = int(eres_rank)
        self.bank_id = str(bank_id)

        self.aug = RandomShiftAug(pad=self.aug_pad).to(self.device)
        self.simnorm = SimNorm(self.simnorm_dim).to(self.device)
        self._h64_t = torch.from_numpy(_H64_NP).to(device=self.device, dtype=torch.float32)

        vmax_q, vmax_rew = compute_exact_twohot_bounds(
            r_max=self.r_max, action_repeat=self.action_repeat, gamma=self.gamma, act_dim=self.act_dim, a_max=self.a_max
        )
        self.vmax_q = vmax_q
        self.vmax_rew = vmax_rew
        self.two_hot_q = TwoHotSymLog(num_bins=self.num_bins_q, vmin=-vmax_q, vmax=vmax_q).to(self.device)
        self.two_hot_rew = TwoHotSymLog(num_bins=self.num_bins_rew, vmin=-vmax_rew, vmax=vmax_rew).to(self.device)

        self.pi_scale = RunningScale(tau=1.0 - (1.0 - 0.01) ** self.dual_cadence, min_scale=1.0)
        h_tgt = -0.25 * float(self.act_dim)
        # Raise lam_dyn floor to 0.50 when MPPI planning is active (T-F #2)
        lam_dyn_lo = 0.50 if self.mppi_horizon > 0 else 0.25
        lam_dyn_tgt = 0.25 if self.mppi_horizon > 0 else 0.35
        self.duals = DualMirrorController(specs={
            "lam_dyn": (1.0, lam_dyn_lo, 3.0, 0.04, 0.05, 0.18, lam_dyn_tgt),
            "lam_rew": (1.0, 0.25, 2.5, 0.04, 0.05, 0.18, 0.20),
            "lam_inv": (1.0, 0.25, 2.0, 0.04, 0.05, 0.18, 0.75),
            "alpha_ent": (0.02, 5e-4, 0.5, 0.04, 0.05, 0.20, h_tgt),
            "lam_bits": (0.0, 0.0, 10.0, 0.05, 0.02, 0.20, 0.90),
        })

        # Core modules
        self.encoder = None
        self.e_res = None
        self.qs = nn.ModuleList()
        self.q_targs = nn.ModuleList()
        self.dyns = nn.ModuleList()
        self.rew = None
        self.inv_dyn = None
        self.pi = None
        self.unc_head = None
        self.ctx_enc = None
        self.ctx_adapter = None
        self._online_ctx = None
        self._init_snaps = {}

        # Exploration / routing / freeze state
        self.re3 = EpisodicRE3Buffer(z_dim=self.z_dim, max_len=re3_max_len, k=5, simnorm_dim=self.simnorm_dim, device=self.device) if self.use_re3 else None
        self.ema_nz = 0.0
        self.nz_rew_seen = 0
        self.b_dyn_mu = 0.0
        self.b_dyn_var = 1e-4
        self._q_spread_hist = deque(maxlen=256)
        self.bank_entries = []
        self.active_bank_idx = 0
        self._parent_bank_id = None
        self._head_gen = {}
        self.last_bit_maps = {}
        self.apop_reclaimed_bits = 0
        self.redo_resets_total = 0
        self.plasticity_resets_total = 0
        self._enc_frozen_for_latent_replay = False
        self._freeze_streak = 0
        self._freeze_hist = {"inv_n": [], "jepa_n": [], "z_std": [], "val_nll": [], "r_eff": [], "env_step": []}
        self._ewma = {"inv_n": None, "jepa_n": None, "z_std": None}
        self._z_var_ema = 0.05
        self.model_opt = None
        self.pi_opt = None
        self._last_sync_metrics = {
            "total": 0.0, "q": 0.0, "jepa_n": 0.0, "rew_kl": 0.0, "inv_n": 0.0,
            "var": 0.0, "pi": 0.0, "ent": 0.0, "z_std": 0.0, "a_std": 0.0, "q_std": 0.0,
            "b_dyn": 0.0, "alpha_eres": 1.0, "sigma_alea": 0.0,
        }

    # Backward-compatible q1/q2/dyn properties
    @property
    def q1(self):
        return self.qs[0] if len(self.qs) > 0 else None

    @property
    def q2(self):
        return self.qs[1] if len(self.qs) > 1 else None

    @property
    def q1_targ(self):
        return self.q_targs[0] if len(self.q_targs) > 0 else None

    @property
    def q2_targ(self):
        return self.q_targs[1] if len(self.q_targs) > 1 else None

    @property
    def dyn(self):
        return self.dyns[0] if len(self.dyns) > 0 else None

    def _amp_ctx(self):
        dt = get_amp_dtype(self.device)
        return torch.amp.autocast("cuda", dtype=dt) if dt is not None else nullcontext()

    def _q_tier1(self):
        return () if self.q_fc2_int4 else ("fc2",)

    def _bill_tiered(self, key, module, tier1_names=(), bit_map=None, tier="topology", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        bits = count_module_tiered_bits(module, tier1_names=tier1_names, bit_map=bit_map, group_size=self.group_size)
        rec = FlowRecord(rid=new_rid, bits=int(bits), tier=str(tier), active=True, frozen=bool(frozen), payload={"stage": self.stage, "tier1": list(tier1_names)})
        evict = (prev_rid,) if (prev_rid is not None and prev_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            raise RuntimeError(f"FlatBitPool commit failed for {new_rid}: {why} (bits={bits}, used={self.pool.used_bits}/{self.pool.capacity_bits})")
        self._head_gen[key] = new_rid
        return bits

    def _bill_raw_bits(self, key, n_bits, tier="scratch", frozen=False):
        prev_rid = self._head_gen.get(key)
        next_idx = 1 if prev_rid is None else int(prev_rid.rsplit("_", 1)[1]) + 1
        new_rid = f"{key}_{next_idx}"
        rec = FlowRecord(rid=new_rid, bits=int(n_bits), tier=str(tier), active=True, frozen=bool(frozen), payload={"stage": self.stage})
        evict = (prev_rid,) if (prev_rid is not None and prev_rid in self.pool.records) else ()
        ok, why = self.pool.commit(add_records=(rec,), evict_ids=evict)
        if not ok:
            self.overflow_events += 1
            raise RuntimeError(f"FlatBitPool commit failed for {new_rid}: {why}")
        self._head_gen[key] = new_rid
        return int(n_bits)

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

    def calibrate_firewall(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        rep = self.firewall.calibrate(frames_cur, frames_next, actions, ctrl_modes, switch_flags)
        if rep["n_kept_total"] > 0:
            self.mask_8x8_t = torch.tensor(self.firewall.mask_8x8, device=self.device, dtype=torch.float32)
        else:
            self.mask_8x8_t = torch.zeros((self.grid_size, self.grid_size), device=self.device, dtype=torch.float32)
        self.firewall_report = rep
        return rep

    def _preprocess_seq(self, obs_u8, dtype=None):
        """T-E V9: shift raw centered frames FIRST, then apply SxS causal mask."""
        out_dt = dtype if dtype is not None else torch.float32
        x = obs_u8.to(dtype=out_dt) * (2.0 / 255.0) - 1.0
        x = self.aug.shift_seq(x)
        if self.mask_8x8_t is not None:
            m = self.mask_8x8_t.to(device=x.device, dtype=x.dtype)
            rep = int(x.shape[-1]) // int(m.shape[-1])
            m_full = m.repeat_interleave(rep, dim=-2).repeat_interleave(rep, dim=-1)
            while m_full.ndim < x.ndim:
                m_full = m_full.unsqueeze(0)
            x = x * m_full
        return x

    def _active_bank_entry(self):
        if len(self.bank_entries) > 0 and 0 <= self.active_bank_idx < len(self.bank_entries):
            return self.bank_entries[self.active_bank_idx]
        return None

    def _encode_logits(self, x):
        # Never average unaligned logits across banks (T-G Bug 1 fix)!
        if self.has_frozen_source and len(self.frozen_banks) > 0:
            entry = self._active_bank_entry()
            with torch.no_grad():
                if entry is not None and entry.e_res is not None and self.e_res is None:
                    base = entry.encode_logits(x)
                elif entry is not None and entry.encoder is not None:
                    base = entry.encoder(x)
                else:
                    base = self.frozen_banks[0](x)
            if self.e_res is not None:
                return self.e_res(base, x)
            return base
        return self.encoder(x)

    def _encode(self, x, return_logits=False):
        logits = self._encode_logits(x)
        z = self.simnorm(logits.float())
        return (z, logits) if return_logits else z

    def _predict_next_z(self, z, a, head_idx=0, ctx=None):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        logits = self.dyns[head_idx](za)
        if head_idx == 0 and ctx is not None and self.ctx_adapter is not None:
            logits = logits + self.ctx_adapter(ctx.to(dtype=logits.dtype))
        if self.shift_d_res is not None:
            logits = logits + self.shift_d_res(za.to(dtype=next(self.shift_d_res.parameters()).dtype))
        return self.simnorm(logits.float())

    def _dyn_disagreement(self, z, a):
        if self.n_dyn <= 1:
            return torch.zeros(z.shape[0], device=z.device, dtype=torch.float32)
        preds = torch.stack([self._predict_next_z(z, a, head_idx=k) for k in range(self.n_dyn)], dim=0)
        mean_p = preds.mean(dim=0, keepdim=True)
        return (preds - mean_p).pow(2).sum(dim=-1).mean(dim=0)

    def _q_min_and_spread(self, z, a, use_targets=False):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        mods = self.q_targs if use_targets else self.qs
        vals = torch.stack([self.two_hot_q.decode(m(za)) for m in mods], dim=0)
        if len(mods) > 2:
            idx = torch.randperm(len(mods), device=z.device)[:2]
            q_sub = torch.minimum(vals[idx[0]], vals[idx[1]])
        else:
            q_sub = vals.min(dim=0).values
        spread = vals.std(dim=0, unbiased=False) if len(mods) > 1 else torch.zeros_like(q_sub)
        return q_sub, spread

    def _make_encoder(self):
        cls = AcuityEncoder if self.acuity else AntiCollapseEncoder
        enc = cls(in_ch=self.in_ch, z_dim=self.z_dim).to(self.device)
        if self.device.type == "cuda":
            enc.conv.to(memory_format=torch.channels_last)
        return enc

    def _build_stage1_heads(self, dw):
        za_dim = self.z_dim + self.act_dim
        self.qs = nn.ModuleList([DroQGroupedMLP(za_dim, dw, self.num_bins_q, self.group_size, "mish", dropout=self.droq_dropout).to(self.device) for _ in range(self.num_q)])
        self.q_targs = nn.ModuleList([copy.deepcopy(q).to(self.device) for q in self.qs])
        for qt in self.q_targs:
            for p in qt.parameters():
                p.requires_grad_(False)
        self.dyns = nn.ModuleList([GroupedMLP(za_dim, dw, self.z_dim, self.group_size, "mish").to(self.device) for _ in range(self.n_dyn)])
        self.rew = GroupedMLP(za_dim, dw, self.num_bins_rew, self.group_size, "mish").to(self.device)
        self.inv_dyn = InverseDynamicsHead(self.z_dim, self.act_dim, hidden=128).to(self.device)
        self.pi = MonotoneSquashedPolicy(self.z_dim, dw, self.act_dim, self.group_size).to(self.device)
        if self.use_meta:
            self.unc_head = BetaNLLUncertaintyHead(za_dim, hidden=64, log_var_min=-5.0, log_var_max=0.5, beta=0.5).to(self.device)
            self.ctx_enc = SlowContextEncoderV56(self.z_dim, self.act_dim, ctx_dim=self.ctx_dim, hidden=64).to(self.device)
            self.ctx_adapter = nn.Linear(self.ctx_dim, self.z_dim).to(self.device)
            with torch.no_grad():
                nn.init.zeros_(self.ctx_adapter.weight)
                nn.init.zeros_(self.ctx_adapter.bias)
        self._snapshot_plastic_inits_()

    def _snapshot_plastic_inits_(self):
        self._init_snaps = {}
        for i, q in enumerate(self.qs):
            self._init_snaps[f"q{i}"] = snapshot_params(q)
        self._init_snaps["rew"] = snapshot_params(self.rew)
        self._init_snaps["pi"] = snapshot_params(self.pi)

    def _bill_all_heads(self):
        qt1 = self._q_tier1()
        for i, q in enumerate(self.qs):
            self._bill_tiered(f"q{i}", q, tier1_names=qt1)
        for i, qt in enumerate(self.q_targs):
            self._bill_tiered(f"q{i}_targ", qt, tier1_names=qt1, frozen=True)
        for i, d in enumerate(self.dyns):
            d_t1 = ("fc2",) if (self.mppi_horizon > 0 and i == 0) else ()
            self._bill_tiered(f"dyn{i}", d, tier1_names=d_t1)
        self._bill_tiered("rew", self.rew, tier1_names=("fc2",))
        if self.inv_dyn is not None:
            self._bill_tiered("inv_dyn", self.inv_dyn)
        self._bill_tiered("pi", self.pi, tier1_names=("mlp.fc2",))
        if self.re3 is not None:
            self._bill_raw_bits("re3_ring", self.re3.billed_bits_uint4(), tier="scratch")
        if self.unc_head is not None:
            self._bill_tiered("unc_head", self.unc_head)
        if self.ctx_enc is not None:
            self._bill_tiered("ctx_enc", self.ctx_enc)
        if self.ctx_adapter is not None:
            self._bill_tiered("ctx_adapter", self.ctx_adapter)

    def _widen_heads_only(self, dw):
        for q in self.qs:
            q.widen_to_(dw)
        for qt in self.q_targs:
            qt.widen_to_(dw)
            for p in qt.parameters():
                p.requires_grad_(False)
        for d in self.dyns:
            d.widen_to_(dw)
        self.rew.widen_to_(dw)
        self.pi.widen_to_(dw)

    def _rebuild_optimizers(self):
        fused = self.device.type == "cuda"
        fast_mods = []
        if (not self.has_frozen_source) and (not self._enc_frozen_for_latent_replay) and self.encoder is not None:
            fast_mods.append(self.encoder)
        if self.e_res is not None:
            fast_mods.append(self.e_res)
        fast_mods.extend(list(self.qs))
        if self.rew is not None:
            fast_mods.append(self.rew)
        if self.inv_dyn is not None:
            fast_mods.append(self.inv_dyn)
        if self.base_dyn_snap is None:
            fast_mods.extend(list(self.dyns))
        slow_mods = [m for m in (self.unc_head, self.ctx_enc, self.ctx_adapter) if m is not None]

        groups = []
        fp = [p for m in fast_mods for p in m.parameters() if p.requires_grad]
        sp = [p for m in slow_mods for p in m.parameters() if p.requires_grad]
        if fp:
            groups.append({"params": fp, "lr": self.lr, "weight_decay": self.weight_decay})
        if sp:
            groups.append({"params": sp, "lr": self.lr * self.ctx_lr_scale, "weight_decay": 0.0})
        self.model_opt = torch.optim.AdamW(groups, fused=fused) if groups else None
        pi_params = [p for p in self.pi.parameters() if p.requires_grad] if self.pi is not None else []
        self.pi_opt = torch.optim.AdamW(pi_params, lr=self.pi_lr, weight_decay=self.weight_decay, fused=fused) if pi_params else None

    def estimate_next_stage_bits(self, target_stage):
        if target_stage not in STAGE_WIDTHS or target_stage <= self.stage:
            return int(self.pool.used_bits)
        tmp = copy.deepcopy(self)
        tmp._widen_heads_only(STAGE_WIDTHS[target_stage])
        qt1 = self._q_tier1()
        extra = 0
        checks = [(f"q{i}", tmp.qs[i], qt1) for i in range(self.num_q)]
        checks += [(f"q{i}_targ", tmp.q_targs[i], qt1) for i in range(self.num_q)]
        checks += [(f"dyn{i}", tmp.dyns[i], ("fc2",) if (self.mppi_horizon > 0 and i == 0) else ()) for i in range(self.n_dyn)]
        checks += [("rew", tmp.rew, ("fc2",)), ("pi", tmp.pi, ("mlp.fc2",))]
        for key, mod, t1 in checks:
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
            if not self.has_frozen_source:
                self.encoder = self._make_encoder()
                self._bill_tiered("encoder", self.encoder, tier1_names=("conv.0",))
            elif self.e_res is None:
                self.e_res = FactoredOrthoResidual(
                    in_ch=self.in_ch, z_dim=self.z_dim, width=self.eres_width,
                    rank=self.eres_rank, simnorm_dim=self.simnorm_dim, acuity=self.acuity,
                ).to(self.device)
                self._bill_tiered("e_res", self.e_res)
            self._build_stage1_heads(STAGE_WIDTHS[1])
            self._bill_all_heads()
            self.stage = 1
            self._rebuild_optimizers()
            return self.sprout_stage(t) if t > 1 else self.get_budget_stats()
        # Decoupled head widening: works BOTH before AND after encoder freeze!
        for s in range(self.stage + 1, t + 1):
            self._widen_heads_only(STAGE_WIDTHS[s])
            self.stage = s
            self._bill_all_heads()
        self._snapshot_plastic_inits_()
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def reset_episode(self):
        if self.re3 is not None:
            self.re3.reset()
        self._online_ctx = None

    def observe_reward_stats(self, reward):
        nz = 1.0 if float(reward) > 0.0 else 0.0
        self.ema_nz = 0.99 * self.ema_nz + 0.01 * nz
        if nz > 0.0:
            self.nz_rew_seen += 1

    def exploration_beta(self):
        if (not self.use_re3) and self.n_dyn <= 1:
            return 0.0
        return float(self.beta_expl) * math.exp(-self.beta_expl_decay * max(0.0, self.ema_nz))

    def _mppi_predict_z(self, z, a):
        return self._predict_next_z(z, a, head_idx=0, ctx=None)

    def _mppi_rew(self, z, a):
        za = torch.cat([z, a.to(dtype=z.dtype)], dim=-1)
        return self.two_hot_rew.decode(self.rew(za))

    def _mppi_q(self, z, a):
        q_m, _ = self._q_min_and_spread(z, a, use_targets=False)
        return q_m

    @torch.no_grad()
    def act_batch(self, obs_batch_u8, explore=True, return_z=False, force_no_mppi=False):
        if self.stage == 0 or (self.encoder is None and not self.frozen_banks):
            n = int(obs_batch_u8.shape[0])
            acts = np.zeros((n, self.act_dim), dtype=np.float32)
            return (acts, None) if return_z else acts
        obs_t = torch.as_tensor(obs_batch_u8, device=self.device)
        x = mask_and_center_grid_gpu(obs_t, self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        if self.device.type == "cuda" and not self.has_frozen_source and not self._enc_frozen_for_latent_replay:
            x = x.contiguous(memory_format=torch.channels_last)
        with self._amp_ctx():
            z = self._encode(x)
            use_mppi = (self.mppi_horizon > 0) and (not force_no_mppi)
            if use_mppi and explore:
                if self.mppi_train_prob <= 0.0:
                    use_mppi = False
                elif self.mppi_train_prob < 1.0 and self.num_q >= 2:
                    a0, _ = self.pi.sample(z, deterministic=False)
                    _, spread = self._q_min_and_spread(z, a0 * self.a_max, use_targets=False)
                    sp_v = float(spread.mean().item())
                    med = float(np.median(self._q_spread_hist)) if len(self._q_spread_hist) >= 16 else 0.0
                    self._q_spread_hist.append(sp_v)
                    use_mppi = (sp_v >= med)
            if use_mppi:
                out = latent_mppi_plan(
                    z.float(), self._mppi_predict_z, self._mppi_rew, self._mppi_q,
                    self.pi.sample, act_dim=self.act_dim, horizon=self.mppi_horizon,
                    n_samples=self.mppi_samples, n_iters=self.mppi_iters, n_elites=self.mppi_elites,
                    gamma=self.gamma, a_max=self.a_max, deterministic=(not explore),
                )
            else:
                a, _ = self.pi.sample(z, deterministic=(not explore))
                out = (a * self.a_max).clamp(-self.a_max, self.a_max)
        acts_np = out.float().cpu().numpy().astype(np.float32)
        return (acts_np, z.detach()) if return_z else acts_np

    def act(self, obs_stack_u8, step=0, total_steps=1, explore=True):
        return self.act_batch(np.asarray(obs_stack_u8)[None], explore=explore)[0]

    @torch.no_grad()
    def encode_u8_to_z(self, obs_u8_tensor):
        x = mask_and_center_grid_gpu(obs_u8_tensor.to(self.device), self.mask_8x8_t, dtype=get_amp_dtype(self.device))
        with self._amp_ctx():
            return self._encode(x)

    def _active_visual_module(self):
        return self.e_res if (self.has_frozen_source and self.e_res is not None) else self.encoder

    def _quant_visual_bits(self):
        vis = self._active_visual_module()
        bm = self.last_bit_maps.get("e_res" if vis is self.e_res else "encoder")
        t1 = () if vis is self.e_res else ("conv.0",)
        quantize_module_tiered_(vis, tier1_names=t1, bit_map=bm, group_size=self.group_size, use_h64=True)
        for p in vis.parameters():
            p.requires_grad_(False)
        vis.eval()
        return vis

    def freeze_encoder_to_bank_(self):
        """Freeze active visual organ, register immutable BankEntry, evict inv_dyn, optional S&P reset."""
        if self._enc_frozen_for_latent_replay:
            return self.get_budget_stats()
        vis = self._quant_visual_bits()
        if vis is self.e_res:
            # Transfer bank: keep frozen parent encoder untouched, wrap e_res as new BankEntry
            parent = self._active_bank_entry()
            entry = BankEntry(
                bank_id=self.bank_id, act_dim=self.act_dim,
                encoder=parent.encoder if parent is not None else self.frozen_banks[0],
                e_res=self.e_res, dyn=self.dyns[0], rew=self.rew, pi=self.pi,
                q1=self.qs[0], q2=self.qs[1], z_var_ema=self._z_var_ema,
                parent_id=self._parent_bank_id, acuity=self.acuity,
            )
            self.bank_entries.append(entry)
            self.active_bank_idx = len(self.bank_entries) - 1
            self.frozen_bank_snaps.append(snapshot_params(self.e_res))
            self.e_res = None
        else:
            entry = BankEntry(
                bank_id=self.bank_id, act_dim=self.act_dim,
                encoder=self.encoder, dyn=self.dyns[0], rew=self.rew, pi=self.pi,
                q1=self.qs[0], q2=self.qs[1], z_var_ema=self._z_var_ema,
                parent_id=None, acuity=self.acuity,
            )
            self.bank_entries.append(entry)
            self.active_bank_idx = len(self.bank_entries) - 1
            self.frozen_banks = [self.encoder]
            self.frozen_bank_snaps = [snapshot_params(self.encoder)]
            self.frozen_encoder_snap = self.frozen_bank_snaps[0]
        self.has_frozen_source = True
        self._enc_frozen_for_latent_replay = True

        # Bootstrap-organ apoptosis: evict inv_dyn permanently!
        if self.inv_dyn is not None:
            self._evict_key("inv_dyn")
            self.inv_dyn = None

        # T-F #1: Shrink-and-Perturb plasticity reset on (Q, rew, pi) to erase primacy bias
        if self.plasticity_reset:
            mods = list(self.qs) + [self.rew, self.pi]
            snaps = [self._init_snaps.get(f"q{i}") for i in range(self.num_q)] + [self._init_snaps.get("rew"), self._init_snaps.get("pi")]
            shrink_and_perturb_(mods, snaps, lam=self.shrink_lam, optimizer=None)
            for q, qt in zip(self.qs, self.q_targs):
                qt.load_state_dict(q.state_dict())
            self.plasticity_resets_total += 1
        self._rebuild_optimizers()
        return self.get_budget_stats()

    def save_organ_bank(self, path):
        entry = self._active_bank_entry()
        if entry is None:
            vis = self._active_visual_module()
            entry = BankEntry(
                bank_id=self.bank_id, act_dim=self.act_dim,
                encoder=(self.frozen_banks[0] if self.has_frozen_source and len(self.frozen_banks) > 0 else vis),
                e_res=(vis if self.has_frozen_source and vis is self.e_res else None),
                dyn=self.dyns[0], rew=self.rew, pi=self.pi, q1=self.qs[0], q2=self.qs[1],
                z_var_ema=self._z_var_ema, parent_id=self._parent_bank_id, acuity=self.acuity,
            )
        return save_bank_v56(
            path, entry, z_dim=self.z_dim, dw=STAGE_WIDTHS[max(1, self.stage)],
            simnorm_dim=self.simnorm_dim, group_size=self.group_size,
            vmax_q=self.vmax_q, vmax_rew=self.vmax_rew,
            num_bins_q=self.num_bins_q, num_bins_rew=self.num_bins_rew,
        )

    def load_organ_bank(self, path, transfer_mode=True):
        """Load v5.6 OR legacy v5.5/v5.4 frozen OrganBank (0.0 drift guaranteed)."""
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        is_acuity = bool(ckpt.get("acuity", False))
        enc_cls = AcuityEncoder if is_acuity else AntiCollapseEncoder
        enc_st = ckpt.get("encoder_state")
        if enc_st is None:
            enc_st = ckpt.get("encoder_state_dict")
        if enc_st is None and "state_dict" in ckpt:
            enc_st = ckpt["state_dict"]
        if enc_st is not None:
            enc = enc_cls(in_ch=int(ckpt.get("in_ch", self.in_ch)), z_dim=int(ckpt.get("z_dim", self.z_dim))).to(self.device)
            enc.load_state_dict(enc_st, strict=True)
            quantize_module_tiered_(enc, tier1_names=("conv.0",), group_size=self.group_size, use_h64=True)
            for p in enc.parameters():
                p.requires_grad_(False)
            enc.eval()
        else:
            enc = self.frozen_banks[0] if len(self.frozen_banks) > 0 else None

        e_res_loaded = None
        if ckpt.get("e_res_state") is not None:
            em = ckpt.get("e_res_meta", {"width": 16, "rank": 32, "acuity": is_acuity})
            e_res_loaded = FactoredOrthoResidual(
                in_ch=self.in_ch, z_dim=int(ckpt.get("z_dim", self.z_dim)),
                width=int(em["width"]), rank=int(em["rank"]),
                simnorm_dim=self.simnorm_dim, acuity=bool(em.get("acuity", False)),
            ).to(self.device)
            e_res_loaded.load_state_dict(ckpt["e_res_state"], strict=True)
            for p in e_res_loaded.parameters():
                p.requires_grad_(False)
            e_res_loaded.eval()

        src_act = int(ckpt.get("act_dim", self.act_dim))
        src_dw = int(ckpt.get("dw", STAGE_WIDTHS[1]))
        dyn_m = rew_m = pi_m = q1_m = q2_m = None
        if ckpt.get("dyn_state") is not None:
            dyn_m = GroupedMLP(self.z_dim + src_act, src_dw, self.z_dim, self.group_size, "mish").to(self.device)
            dyn_m.load_state_dict(ckpt["dyn_state"], strict=True)
            for p in dyn_m.parameters():
                p.requires_grad_(False)
            dyn_m.eval()
        if ckpt.get("rew_state") is not None:
            rew_m = GroupedMLP(self.z_dim + src_act, src_dw, int(ckpt.get("num_bins_rew", self.num_bins_rew)), self.group_size, "mish").to(self.device)
            rew_m.load_state_dict(ckpt["rew_state"], strict=True)
            rew_m.eval()
        if ckpt.get("pi_state") is not None:
            pi_m = MonotoneSquashedPolicy(self.z_dim, src_dw, src_act, self.group_size).to(self.device)
            pi_m.load_state_dict(ckpt["pi_state"], strict=True)
            pi_m.eval()
        if ckpt.get("q1_state") is not None:
            q1_m = DroQGroupedMLP(self.z_dim + src_act, src_dw, int(ckpt.get("num_bins_q", self.num_bins_q)), self.group_size, "mish").to(self.device)
            q1_m.load_state_dict(ckpt["q1_state"], strict=True)
            q1_m.eval()
        if ckpt.get("q2_state") is not None:
            q2_m = DroQGroupedMLP(self.z_dim + src_act, src_dw, int(ckpt.get("num_bins_q", self.num_bins_q)), self.group_size, "mish").to(self.device)
            q2_m.load_state_dict(ckpt["q2_state"], strict=True)
            q2_m.eval()

        bid = str(ckpt.get("bank_id", Path(path).stem))
        entry = BankEntry(
            bank_id=bid, act_dim=src_act, encoder=enc, dyn=dyn_m, rew=rew_m, pi=pi_m,
            q1=q1_m, q2=q2_m, z_var_ema=float(ckpt.get("z_var_ema", 0.05)),
            parent_id=ckpt.get("parent_id"), e_res=e_res_loaded, acuity=is_acuity,
        )
        self.bank_entries.append(entry)
        self.frozen_banks.append(enc)
        self.frozen_bank_snaps.append(snapshot_params(enc))
        if self.frozen_encoder_snap is None:
            self.frozen_encoder_snap = self.frozen_bank_snaps[0]
        self._bill_tiered(f"frozen_bank_{len(self.bank_entries) - 1}", enc, tier1_names=("conv.0",), tier="frozen_bank", frozen=True)
        if e_res_loaded is not None:
            self._bill_tiered(f"frozen_eres_{len(self.bank_entries) - 1}", e_res_loaded, tier="frozen_bank", frozen=True)
        self.has_frozen_source = True
        self._parent_bank_id = bid
        if transfer_mode and self.stage == 0:
            self.e_res = FactoredOrthoResidual(
                in_ch=self.in_ch, z_dim=self.z_dim, width=self.eres_width,
                rank=self.eres_rank, simnorm_dim=self.simnorm_dim, acuity=self.acuity,
            ).to(self.device)
            self._bill_tiered("e_res", self.e_res)
            self.sprout_stage(1)
        return bid

    def frozen_source_drift(self):
        mx = 0.0
        for b, s in zip(self.frozen_banks, self.frozen_bank_snaps):
            mx = max(mx, max_param_drift(b, s))
        return mx

    def _ema_update_targets(self):
        omt = 1.0 - self.tau
        with torch.no_grad():
            for q, qt in zip(self.qs, self.q_targs):
                for p, pt in zip(q.parameters(), qt.parameters()):
                    pt.data.mul_(omt).add_(p.data, alpha=self.tau)

    def _step_redo_if_due(self, z_det, acts_0):
        if (not self.plasticity_reset) or self.redo_every <= 0 or (self.step_count % self.redo_every != 0):
            return 0
        za = torch.cat([z_det, acts_0.to(dtype=z_det.dtype)], dim=-1)
        n_tot = 0
        for q in self.qs:
            n_tot += redo_reset_dead_neurons_(q, za, optimizer=self.model_opt)
        n_tot += redo_reset_dead_neurons_(self.rew, za, optimizer=self.model_opt)
        n_tot += redo_reset_dead_neurons_(self.pi.mlp, z_det, optimizer=self.pi_opt)
        self.redo_resets_total += n_tot
        return n_tot

    def update(self, replay, batch_size=256, latent_only=False):
        self.step_count += 1
        amp_dt = get_amp_dtype(self.device)
        lam_dyn = self.duals.get("lam_dyn") if self.use_duals else 1.5
        lam_rew = self.duals.get("lam_rew") if self.use_duals else 1.0
        lam_inv = self.duals.get("lam_inv") if self.use_duals else 1.0
        alpha_ent = self.duals.get("alpha_ent") if self.use_duals else 0.02

        if latent_only:
            z_seq, acts_f, rews_f, w_is = sample_balanced_sequences(replay, int(batch_size), self.n_step, self.device, latent_only=True, pos_frac=self.balanced_reward_frac, return_is_weights=True)
            z_seq = z_seq.float()
            u_0 = None
        else:
            obs_u8, acts, rews, w_is = sample_balanced_sequences(replay, int(batch_size), self.n_step, self.device, latent_only=False, pos_frac=self.balanced_reward_frac, return_is_weights=True)
            obs = self._preprocess_seq(obs_u8, dtype=amp_dt)
            acts_f = acts.float()
            rews_f = rews.float()

        # Optional live {4, 8} H_64 QAT/STE forward pass (zero extra backward!)
        ste_backups = []
        do_ste = self.qat_ste and (self.step_count % self.qat_ste_every == 0)
        if do_ste and (not latent_only):
            vis = self._active_visual_module()
            if vis is not None:
                vkey = "e_res" if vis is self.e_res else "encoder"
                ste_backups += apply_ste_to_module_(vis, bit_map=self.last_bit_maps.get(vkey), tier1_names=(() if vis is self.e_res else ("conv.0",)), h64_t=self._h64_t)
        if do_ste:
            for i, d in enumerate(self.dyns):
                ste_backups += apply_ste_to_module_(d, bit_map=self.last_bit_maps.get(f"dyn{i}"), h64_t=self._h64_t)

        try:
            self.model_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                if latent_only:
                    z_0, z_next_all = z_seq[:, 0], z_seq[:, 1:]
                else:
                    x0 = obs[:, 0].contiguous(memory_format=torch.channels_last) if (self.device.type == "cuda" and not self.has_frozen_source) else obs[:, 0]
                    z_0, u_0 = self._encode(x0, return_logits=True)
                    with torch.no_grad():
                        z_next_all = self._encode(obs[:, 1:])

                c_t = None
                if self.use_meta and self.ctx_enc is not None:
                    dz0 = (z_next_all[:, 0] - z_0).detach()
                    c_t = self.ctx_enc(z_0.detach(), acts_f[:, 0], dz0)
                    with torch.no_grad():
                        cm = c_t.detach().mean(dim=0)
                        self._online_ctx = cm if self._online_ctx is None else (1.0 - self.ctx_ema) * self._online_ctx + self.ctx_ema * cm

                with torch.no_grad():
                    z_n = z_next_all[:, self.n_step - 1]
                    a_n, lp_n = self.pi.sample(z_n, deterministic=False)
                    q_t, _ = self._q_min_and_spread(z_n, a_n * self.a_max, use_targets=True)
                    q_t = q_t - alpha_ent * lp_n
                    beta_t = self.exploration_beta()
                    disc = 1.0
                    r_n = torch.zeros(z_n.shape[0], device=self.device, dtype=torch.float32)
                    b_dyn_avg = 0.0
                    for t in range(self.n_step):
                        r_step = rews_f[:, t]
                        if beta_t > 0.0 and (self.n_dyn > 1 or self.use_re3):
                            z_cur_s = z_0 if t == 0 else z_next_all[:, t - 1]
                            if self.n_dyn > 1:
                                bd = self._dyn_disagreement(z_cur_s, acts_f[:, t])
                                if t == 0:
                                    b_dyn_avg = float(bd.mean().item())
                                    self.b_dyn_mu = 0.99 * self.b_dyn_mu + 0.01 * b_dyn_avg
                                    self.b_dyn_var = 0.99 * self.b_dyn_var + 0.01 * float(bd.var(unbiased=False).item() + 1e-6)
                                sig_b = math.sqrt(max(1e-6, self.b_dyn_var))
                                alpha_life = (1.0 + (bd - self.b_dyn_mu) / sig_b).clamp(1.0, self.alpha_life_max)
                            else:
                                alpha_life = torch.ones(z_cur_s.shape[0], device=self.device, dtype=torch.float32)
                            if self.use_re3 and z_cur_s.shape[0] > 6:
                                # Exact Seo et al. ICML 2021 RE3 minibatch Hellinger k-NN (k=5) on SimNorm(8)
                                sz = torch.sqrt(z_cur_s.float().clamp(min=0.0))
                                dmat = torch.cdist(sz, sz, p=2.0) / math.sqrt(2.0)
                                dmat.fill_diagonal_(float("inf"))
                                knn_d, _ = torch.topk(dmat, k=5, dim=-1, largest=False)
                                r_ep = torch.log1p(knn_d.mean(dim=-1))
                            else:
                                r_ep = torch.full((z_cur_s.shape[0],), 0.25, device=self.device, dtype=torch.float32)
                            # NGU-style intrinsic bonus enters ONLY TD target r_n (never self.rew!)
                            r_step = r_step + beta_t * r_ep * alpha_life
                        r_n = r_n + disc * r_step
                        disc *= self.gamma
                    r_n = r_n + disc * q_t

                za_0 = torch.cat([z_0, acts_f[:, 0]], dim=-1)
                q_loss = sum((self.two_hot_q.soft_ce(q(za_0), r_n) * w_is).mean() for q in self.qs) / float(len(self.qs))

                z_roll = z_0
                jepa_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                dyn_nll = torch.zeros((), device=self.device, dtype=torch.float32)
                rew_ce_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                rew_kl_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                lv0 = None
                w_sum = 0.0
                for t in range(self.n_step):
                    w_t = 0.5 ** t
                    a_t = acts_f[:, t]
                    za_t = torch.cat([z_roll, a_t], dim=-1)
                    r_ce, r_kl = twohot_excess_kl(self.two_hot_rew, self.rew(za_t), rews_f[:, t])
                    rew_ce_loss = rew_ce_loss + w_t * (r_ce * w_is).mean()
                    rew_kl_loss = rew_kl_loss + w_t * (r_kl * w_is).mean()
                    z_pred0 = self._predict_next_z(z_roll, a_t, head_idx=0, ctx=c_t)
                    mse0_per = ((z_pred0.float() - z_next_all[:, t].float()) ** 2).mean(dim=-1)
                    if self.use_meta and self.unc_head is not None:
                        lv_t = self.unc_head(za_t.detach())
                        if t == 0:
                            lv0 = lv_t
                        dyn_nll = dyn_nll + w_t * self.unc_head.loss(lv_t, mse0_per).mean()
                    step_mse = mse0_per.mean()
                    # Bootstrap-masked extra dyn heads for Plan2Explore epistemic spread
                    for k in range(1, self.n_dyn):
                        zk = self._predict_next_z(z_roll.detach(), a_t, head_idx=k)
                        mk = (torch.rand(z_roll.shape[0], device=self.device) < 0.8).float()
                        mk_per = ((zk.float() - z_next_all[:, t].float()) ** 2).mean(dim=-1)
                        step_mse = step_mse + 0.5 * (mk * mk_per).sum() / mk.sum().clamp(min=1.0)
                    jepa_loss = jepa_loss + w_t * step_mse
                    z_roll = z_pred0
                    w_sum += w_t
                jepa_loss = jepa_loss / w_sum
                dyn_nll = dyn_nll / w_sum
                rew_ce_loss = rew_ce_loss / w_sum
                rew_kl_loss = rew_kl_loss / w_sum

                z_var_t = z_next_all.float().var(dim=0).mean().detach().clamp(min=1e-4)
                jepa_norm = jepa_loss / z_var_t

                if self.inv_dyn is not None and u_0 is not None:
                    a_inv = self.inv_dyn(z_0, z_next_all[:, 0].detach()) * self.a_max
                    inv_norm = F.mse_loss(a_inv.float(), acts_f[:, 0]) / self.a_var_floor
                    var_loss = vicreg_var_loss(u_0, target_std=1.0)
                else:
                    inv_norm = torch.zeros((), device=self.device, dtype=torch.float32)
                    var_loss = torch.zeros((), device=self.device, dtype=torch.float32)

                dyn_term = (0.5 * dyn_nll + 0.5 * lam_dyn * jepa_norm) if self.use_meta else (lam_dyn * jepa_norm)
                total_loss = q_loss + dyn_term + lam_rew * rew_ce_loss + lam_inv * inv_norm + var_loss

            total_loss.backward()
            m_params = [p for grp in self.model_opt.param_groups for p in grp["params"]]
            torch.nn.utils.clip_grad_norm_(m_params, self.max_grad_norm)
            self.model_opt.step()
        finally:
            if ste_backups:
                restore_ste_backups_(ste_backups)

        # Policy update
        z_det = z_0.detach()
        for q in self.qs:
            for p in q.parameters():
                p.requires_grad_(False)
        try:
            self.pi_opt.zero_grad(set_to_none=True)
            with self._amp_ctx():
                a_pi, log_prob = self.pi.sample(z_det, deterministic=False)
                q_pi, _ = self._q_min_and_spread(z_det, a_pi * self.a_max, use_targets=False)
                if self.step_count % self.dual_cadence == 0 or not self.pi_scale._initialized:
                    self.pi_scale.update(q_pi)
                pi_loss = (alpha_ent * log_prob - self.pi_scale(q_pi)).mean()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), self.max_grad_norm)
            self.pi_opt.step()
        finally:
            for q in self.qs:
                for p in q.parameters():
                    p.requires_grad_(True)

        self._ema_update_targets()
        self._step_redo_if_due(z_det, acts_f[:, 0])

        if self.step_count % self.dual_cadence == 0 or self.step_count == 1:
            with torch.no_grad():
                z_std_v = float(z_det.float().std(dim=0).mean().item())
                a_std_v = float(a_pi.detach().float().std().item())
                q_std_v = float(q_pi.detach().float().std().item())
                ent_v = float((-log_prob.detach()).mean().item())
                jn_v = float(jepa_norm.detach().item())
                rkl_v = float(rew_kl_loss.detach().item())
                in_v = float(inv_norm.detach().item())
                sig_v = float(torch.exp(0.5 * lv0.float()).mean().item()) if lv0 is not None else 0.0
                self._z_var_ema = 0.95 * self._z_var_ema + 0.05 * float(z_var_t.item())
            self.last_z_std, self.last_act_std, self.last_q_std = z_std_v, a_std_v, q_std_v
            for k, val in (("inv_n", in_v), ("jepa_n", jn_v), ("z_std", z_std_v)):
                self._ewma[k] = val if self._ewma[k] is None else (0.85 * self._ewma[k] + 0.15 * val)
            self._last_sync_metrics = {
                "total": round(float(total_loss.detach().item()), 4),
                "q": round(float(q_loss.detach().item()), 4),
                "jepa_n": round(jn_v, 4),
                "rew_kl": round(rkl_v, 4),
                "inv_n": round(in_v, 4),
                "var": round(float(var_loss.detach().item()), 4),
                "pi": round(float(pi_loss.detach().item()), 4),
                "ent": round(ent_v, 3),
                "z_std": round(z_std_v, 5),
                "a_std": round(a_std_v, 4),
                "q_std": round(q_std_v, 4),
                "b_dyn": round(float(self.b_dyn_mu), 5),
                "alpha_eres": round(
                    self.e_res.alpha() if self.e_res is not None
                    else (self._active_bank_entry().e_res.alpha() if (self._active_bank_entry() is not None and self._active_bank_entry().e_res is not None) else 1.0),
                    4,
                ),
                "sigma_alea": round(sig_v, 5),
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
                    named = [(f"dyn{i}", self.dyns[i]) for i in range(self.n_dyn)] + [(f"q{i}", self.qs[i]) for i in range(self.num_q)] + [("rew", self.rew), ("pi", self.pi)]
                    vis = self._active_visual_module()
                    if vis is not None:
                        named.insert(0, ("e_res" if vis is self.e_res else "encoder", vis))
                    self.last_bit_maps = ledger_fisher_bit_select_48(
                        named, self.model_opt, self.pool.used_bits, self.pool.capacity_bits,
                        lam_bits=self.duals.get("lam_bits"), gs=self.group_size, h64_t=self._h64_t,
                    )
        return self._last_sync_metrics

    # =========================================================================
    # ALWAYS-ON SHIFT DETECTION, ROUTING & ENDOGENOUS FREEZE TRIGGER (T-G)
    # =========================================================================

    @torch.no_grad()
    def eval_1step_dyn_mse_any(self, buf, latent_mode=False, recent_n=512, batch_size=64):
        """Scale-free recent-slice dynamics MSE in BOTH RGB and latent_mode."""
        if latent_mode:
            z_seq, a_seq, _ = buf.sample_recent(recent_n, batch_size, horizon=1)
            z0, z1, a0 = z_seq[:, 0].float(), z_seq[:, 1].float(), a_seq[:, 0].float()
        else:
            u8, a_seq, _ = sample_recent_rgb(buf, recent_n, batch_size, horizon=1, device=self.device)
            obs = mask_and_center_grid_gpu(u8, self.mask_8x8_t, dtype=torch.float32)
            z0, z1, a0 = self._encode(obs[:, 0]), self._encode(obs[:, 1]), a_seq[:, 0].float()
        z_var = float(z1.var(dim=0).mean().clamp(min=1e-4).item())
        return float(F.mse_loss(self._predict_next_z(z0, a0), z1).item()) / z_var

    @torch.no_grad()
    def step_router_and_shift(self, buf, latent_mode=False, recent_n=512, batch_size=64):
        """Task-agnostic FixedShare routing in each bank's own latent coords + shift check."""
        routed_idx = self.active_bank_idx
        if len(self.bank_entries) > 1 and (not latent_mode):
            u8, a_seq, _ = sample_recent_rgb(buf, recent_n, batch_size, horizon=1, device=self.device)
            obs = mask_and_center_grid_gpu(u8, self.mask_8x8_t, dtype=torch.float32)
            a0 = a_seq[:, 0].float()
            losses = []
            for entry in self.bank_entries:
                if entry.act_dim != self.act_dim or entry.dyn is None:
                    losses.append(1.0)
                    continue
                z0 = self.simnorm(entry.encode_logits(obs[:, 0]).float())
                z1 = self.simnorm(entry.encode_logits(obs[:, 1]).float())
                zp = self.simnorm(entry.dyn(torch.cat([z0, a0], dim=-1)).float())
                lv = float(F.mse_loss(zp, z1).item()) / max(1e-4, entry.z_var_ema)
                losses.append(min(lv / 2.0, 1.0))
            while len(self.router.log_w) < len(self.bank_entries):
                self.router.add_organ()
            w = self.router.update(losses)
            self.active_bank_idx = int(np.argmax(w))
            routed_idx = self.active_bank_idx
        cur_mse = self.eval_1step_dyn_mse_any(buf, latent_mode=latent_mode, recent_n=recent_n, batch_size=batch_size)
        triggered = False
        if self.shift_detector.observe(cur_mse):
            triggered = True
            self.adapt_dynamics_shift_any(buf, latent_mode=latent_mode, steps=80, batch_size=128)
            self.shift_detector.mark_adapted([self.eval_1step_dyn_mse_any(buf, latent_mode=latent_mode, recent_n=recent_n, batch_size=batch_size) for _ in range(8)])
        return {"routed_idx": routed_idx, "dyn_mse_n": round(cur_mse, 4), "shift_triggered": triggered}

    def adapt_dynamics_shift_any(self, buf, latent_mode=False, steps=80, batch_size=128):
        """Adapt residual shift dynamics D_res with 0.0 base dyn drift (RGB or latent)."""
        if self.base_dyn_snap is None:
            self.base_dyn_snap = snapshot_params(self.dyns[0])
            for p in self.dyns[0].parameters():
                p.requires_grad_(False)
        if self.shift_d_res is None:
            self.shift_d_res = ResidualShiftDynamics(self.z_dim + self.act_dim, self.z_dim, hidden=128).to(self.device)
            self._bill_tiered("shift_d_res", self.shift_d_res)
        opt = torch.optim.AdamW(self.shift_d_res.parameters(), lr=1e-3, weight_decay=0.0)
        losses = []
        for _ in range(int(steps)):
            if latent_mode:
                z_seq, a_seq, _ = buf.sample_recent(4096, int(batch_size), horizon=1)
                z0, z1, a0 = z_seq[:, 0].float(), z_seq[:, 1].float(), a_seq[:, 0].float()
            else:
                u8, a_seq, _ = buf.sample_sequences(int(batch_size), 1, self.device)
                obs = mask_and_center_grid_gpu(u8, self.mask_8x8_t, dtype=torch.float32)
                with torch.no_grad():
                    z0, z1 = self._encode(obs[:, 0]), self._encode(obs[:, 1])
                a0 = a_seq[:, 0].float()
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(self._predict_next_z(z0, a0), z1)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().item()))
        return {"before": round(losses[0], 5), "after": round(losses[-1], 5), "base_drift": float(self.base_dynamics_drift())}

    def base_dynamics_drift(self):
        return max_param_drift(self.dyns[0], self.base_dyn_snap) if self.base_dyn_snap is not None else 0.0

    @torch.no_grad()
    def eval_val_nll(self, buf, batch_size=128, slice_mode="random"):
        if slice_mode == "recent":
            u8, acts, rews = sample_recent_rgb(buf, min(4096, max(256, buf.size // 2)), int(batch_size), 1, self.device)
        else:
            u8, acts, rews = buf.sample_sequences(int(batch_size), 1, self.device)
        obs = mask_and_center_grid_gpu(u8, self.mask_8x8_t, dtype=torch.float32)
        z0, z1 = self._encode(obs[:, 0]), self._encode(obs[:, 1])
        a0 = acts[:, 0].float()
        zp = self._predict_next_z(z0, a0)
        z_var = z1.var(dim=0).mean().clamp(min=1e-4)
        dyn_n = float(F.mse_loss(zp, z1).item() / z_var.item())
        _, r_kl = twohot_excess_kl(self.two_hot_rew, self.rew(torch.cat([z0, a0], dim=-1)), rews[:, 0].float())
        return dyn_n + float(r_kl.mean().item())

    @torch.no_grad()
    def _effective_rank_and_split_nll(self, rgb_buf, batch_size=128):
        u8_all, a_all, r_all = rgb_buf.sample_sequences(int(batch_size), 1, self.device)
        obs_all = mask_and_center_grid_gpu(u8_all, self.mask_8x8_t, dtype=torch.float32)
        z_all = self._encode(obs_all[:, 0]).float()
        zc = z_all - z_all.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(zc).pow(2)
        p = (sv / sv.sum().clamp(min=1e-12)).clamp(min=1e-12)
        r_eff = float(torch.exp(-(p * torch.log(p)).sum()).item())
        nll_old = self.eval_val_nll(rgb_buf, batch_size=batch_size, slice_mode="random")
        nll_new = self.eval_val_nll(rgb_buf, batch_size=batch_size, slice_mode="recent")
        return nll_old, nll_new, r_eff

    @torch.no_grad()
    def _two_sided_compression_gate(self, rgb_buf, eps_q=0.05, batch_size=128):
        """Pre-freeze BURST.md gate comparing int4+H64 copy vs fp32 active visual organ."""
        vis = self._active_visual_module()
        if vis is None:
            return True
        u8, acts, _ = rgb_buf.sample_sequences(int(batch_size), 1, self.device)
        obs = mask_and_center_grid_gpu(u8, self.mask_8x8_t, dtype=torch.float32)
        z0 = self._encode(obs[:, 0])
        z1 = self._encode(obs[:, 1])
        a0 = acts[:, 0].float()
        mse_fp = float(F.mse_loss(self._predict_next_z(z0, a0), z1).item())
        vis_q = copy.deepcopy(vis)
        bm = self.last_bit_maps.get("e_res" if vis is self.e_res else "encoder")
        t1 = () if vis is self.e_res else ("conv.0",)
        quantize_module_tiered_(vis_q, tier1_names=t1, bit_map=bm, group_size=self.group_size, use_h64=True)
        if vis is self.e_res:
            b0 = self.frozen_banks[0](obs[:, 0])
            b1 = self.frozen_banks[0](obs[:, 1])
            z0q = self.simnorm(vis_q(b0, obs[:, 0]).float())
            z1q = self.simnorm(vis_q(b1, obs[:, 1]).float())
        else:
            z0q = self.simnorm(vis_q(obs[:, 0]).float())
            z1q = self.simnorm(vis_q(obs[:, 1]).float())
        mse_q = float(F.mse_loss(self._predict_next_z(z0q, a0), z1q).item())
        rel_jump = (mse_q - mse_fp) / max(1e-5, mse_fp)
        return rel_jump <= float(eps_q)

    def maybe_auto_freeze(self, rgb_buf, env_step, eps_inv=0.75, eps_jepa=0.35, min_env_step=25_000, n_max_rgb=120_000):
        """5-conjunct T-G endogenous dynamic plastic-window freeze trigger."""
        if self._enc_frozen_for_latent_replay or self.stage < 1 or self._ewma["inv_n"] is None:
            return False
        nll_old, nll_new, r_eff = self._effective_rank_and_split_nll(rgb_buf)
        h = self._freeze_hist
        h["inv_n"].append(self._ewma["inv_n"])
        h["jepa_n"].append(self._ewma["jepa_n"])
        h["z_std"].append(self._ewma["z_std"])
        h["val_nll"].append(nll_old)
        h["r_eff"].append(r_eff)
        h["env_step"].append(int(env_step))
        if int(env_step) < int(min_env_step) or len(h["inv_n"]) < 2:
            return False

        def _vel(key):
            a, b = h[key][-2], h[key][-1]
            return abs(b - a) / max(abs(a), 1e-3)

        c1 = (h["inv_n"][-1] <= eps_inv) and (h["jepa_n"][-1] <= eps_jepa) and (h["z_std"][-1] >= 0.05)
        c2 = (_vel("inv_n") <= 0.08) and (_vel("jepa_n") <= 0.08) and (_vel("z_std") <= 0.08)
        c3 = ((nll_new - nll_old) / max(nll_old, 1e-3) <= 0.12) and (_vel("r_eff") <= 0.08)
        c4 = (self.nz_rew_seen >= 32) or (int(env_step) >= int(n_max_rgb))
        if not (c1 and c2 and c3 and c4):
            self._freeze_streak = 0
            return False
        self._freeze_streak += 1
        if self._freeze_streak < 2:
            return False
        if not self._two_sided_compression_gate(rgb_buf, eps_q=0.05):
            # Defer freeze and promote visual layers to int8 safely
            vkey = "e_res" if (self.has_frozen_source and self.e_res is not None) else "encoder"
            bm = self.last_bit_maps.setdefault(vkey, {})
            for lname, m in self._active_visual_module().named_modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    bm[lname] = 8
            self._freeze_streak = 0
            return False
        self.freeze_encoder_to_bank_()
        return True

    def quantize_inplace_(self):
        vis = self._active_visual_module()
        if vis is not None:
            vkey = "e_res" if vis is self.e_res else "encoder"
            quantize_module_tiered_(vis, tier1_names=(() if vis is self.e_res else ("conv.0",)), bit_map=self.last_bit_maps.get(vkey), group_size=self.group_size, use_h64=True)
        qt1 = self._q_tier1()
        for i, q in enumerate(self.qs):
            quantize_module_tiered_(q, tier1_names=qt1, bit_map=self.last_bit_maps.get(f"q{i}"), group_size=self.group_size, use_h64=True)
        for i, d in enumerate(self.dyns):
            d_t1 = ("fc2",) if (self.mppi_horizon > 0 and i == 0) else ()
            quantize_module_tiered_(d, tier1_names=d_t1, bit_map=self.last_bit_maps.get(f"dyn{i}"), group_size=self.group_size, use_h64=True)
        quantize_module_tiered_(self.rew, tier1_names=("fc2",), bit_map=self.last_bit_maps.get("rew"), group_size=self.group_size, use_h64=True)
        quantize_module_tiered_(self.pi, tier1_names=("mlp.fc2",), bit_map=self.last_bit_maps.get("pi"), group_size=self.group_size, use_h64=True)
        if self.inv_dyn is not None:
            quantize_module_tiered_(self.inv_dyn, group_size=self.group_size, use_h64=True)
        for mod in (self.unc_head, self.ctx_enc, self.ctx_adapter):
            if mod is not None:
                quantize_module_tiered_(mod, group_size=self.group_size, use_h64=True)
        if self.shift_d_res is not None:
            quantize_module_tiered_(self.shift_d_res, group_size=self.group_size, use_h64=True)

    def make_int4_eval_copy(self):
        c = copy.deepcopy(self)
        c.quantize_inplace_()
        return c

    def get_budget_stats(self):
        return {
            "variant": self.variant_name,
            "stage": self.stage,
            "used_bits": int(self.pool.used_bits),
            "capacity_bits": int(self.pool.capacity_bits),
            "util_frac": round(float(self.pool.used_bits) / max(1.0, float(self.pool.capacity_bits)), 4),
            "apop_reclaimed_bits": int(self.apop_reclaimed_bits),
            "overflow_events": int(self.overflow_events),
            "frozen_banks": len(self.bank_entries),
            "num_q": self.num_q,
            "n_dyn": self.n_dyn,
            "acuity": self.acuity,
            "mppi_horizon": self.mppi_horizon,
            "plasticity_resets": int(self.plasticity_resets_total),
            "redo_resets": int(self.redo_resets_total),
        }
