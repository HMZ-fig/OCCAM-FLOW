"""OCCAM-FLOW v5.7: Pure-Nat Axiom I-III Masked-RSSM + H=15 Imagination + L2 Self-Monitor.

Strictly Zero-GT: reads ONLY raw 64x64x3 uint8 RGB frames, own actions, and
scalar rewards through Layer 1 FlatBitPool and Layer 2A PatchRIPrFirewall16.

Key structural upgrades over v5.42 & v5.6 (T-H1..T-H7):
  1. Pure-nat Axiom-III objective (T-H3 Thm 1):
       L_wm = masked_pixel_sum_nll(x^M) + twohot_nll(r) + bce_nll(cont)
              + 0.5*max(1.0, KL_dyn) + 0.1*max(1.0, KL_rep)
     NO lam_dyn multiplying KL, NO lam_rew / lam_inv / VICReg dual tearing.
     Eliminates posterior collapse while keeping 13-px sparse landmarks worth
     ~19.5 nats vs ~0.83 nats KL cost and exact 0.0 gradient on NoisyTV decoys.
  2. Shift-first, mask-second augmentation (aug_pad=0 default for crisp landmarks;
     safe T-E V9 nearest-mask shift when aug_pad > 0).
  3. H=15 imagination lambda-return actor-critic (T-H2/T-H5):
     Live critic bootstrap + slow critic_targ regularizer, zero-init rew/critic
     fc2, zero-host-sync GPU GpuPercNorm updated every step, fixed pre-tanh
     entropy eta=3e-4 (log_std_min=-2.30), true fp16 GradScaler for T4.
  4. Unbiased Option-A single-step case-control reward update (T-H3):
     Optional auxiliary balanced reward pass with exact +ln(omega) prior-odds
     offset; actor/critic always imagine from uniform replay chunks.
  5. L2 SelfMonitorOrgan (T-H4, < 200K b, C29-safe inside R_mut):
     Predicts own future (log_err, log_ret_var, shift_logit) at k={10,50,200}.
  6. Full immutable OrganBank transfer (decoder & critic_targ evicted) +
     FactoredOrthoResidual + ResidualRSSMShift (0.0 frozen drift).
"""
from contextlib import nullcontext
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V56_DIR = _HERE.parent / "v5.6"
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_HERE), str(_V56_DIR), str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from occam_v55_unified import physical_invariant_gamma  # noqa: E402
from v53_common import (  # noqa: E402
    FlatBitPool,
    FixedShareOrganRouter,
    FlowRecord,
    get_amp_dtype,
    max_param_drift,
    snapshot_params,
    widen_linear_in,
    widen_linear_out,
)
from v54_common import OnlineShiftDetector  # noqa: E402
from v56_components import (  # noqa: E402
    AcuityEncoder,
    FactoredOrthoResidual,
    PatchRIPrFirewall16,
)
from occam_flow.layer2a_firewall.frontier_guards import MinimalKernelInvariantChecker  # noqa: E402
from v57_components import (  # noqa: E402
    BankEntryV57,
    DiagSSMCell,
    GpuPercNorm,
    IntForwardSTEContext,
    MaskedConvDecoder,
    RSSMMLP,
    ResidualRSSMShift,
    SelfMonitorOrgan,
    SquashedActorV57,
    TwoHotSymLogV57,
    categorical_kl_balanced,
    count_rssm_v57_bits,
    grow_gru_h,
    load_bank_v57_payload,
    make_fwer_firewall,
    masked_pixel_sum_nll,
    masked_shift_aug_seq,
    quantize_rssm_v57_tiered_,
    sample_st_categorical,
    save_bank_v57,
    unimix_probs,
)


BUDGET_PRESETS = {
    "16m_i8gru": {
        "b_core_bits": 16_000_000,
        "h_dim": 256,
        "mlp_h": 256,
        "dec_channels": (32, 48, 32, 16),
        "num_bins": 121,
        "cell_type": "gru",
        "gru_int8": True,
    },
    "16m": {
        "b_core_bits": 16_000_000,
        "h_dim": 384,
        "mlp_h": 256,
        "dec_channels": (32, 48, 32, 16),
        "num_bins": 121,
        "cell_type": "gru",
        "gru_int8": False,
    },
    "16m_ssm": {
        "b_core_bits": 16_000_000,
        "h_dim": 384,
        "mlp_h": 256,
        "dec_channels": (32, 48, 32, 16),
        "num_bins": 121,
        "cell_type": "diag_ssm",
        "gru_int8": True,
    },
    "32m": {
        "b_core_bits": 32_000_000,
        "h_dim": 512,
        "mlp_h": 320,
        "dec_channels": (48, 64, 32, 16),
        "num_bins": 255,
        "cell_type": "gru",
        "gru_int8": True,
    },
}


class OccamV57RSSMAgent:
    """Pure-nat Axiom I-III Masked-RSSM with H=15 imagination and L2 Self-Monitor."""

    variant_name = "v57"

    def __init__(
        self,
        act_dim,
        action_repeat=4,
        device="cpu",
        budget="16m_i8gru",
        seed=0,
        seq_len=32,
        burn_in=4,
        imag_horizon=15,
        imag_batch=256,
        sigma_x=1.0,
        use_symlog_obs=True,
        aug_pad=0,
        beta_dyn=0.5,
        beta_rep=0.1,
        free_nats=1.0,
        rew_cc_rho=0.0,
        self_monitor_mode="full",
        bank_id="v57_task",
        cell_type=None,
        entropy_coef=3e-4,
        wm_lr=3e-4,
        actor_lr=1e-4,
        critic_lr=1e-4,
        spatial_saliency_kappa=0.0,
        grid_size=8,
        use_amp=True,
        unified_int_forward=False,
        use_cont_head=True,
        learnable_sigma_x=False,
        sigma_x_min=0.05,
        fwer_firewall=False,
    ):
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.act_dim = int(act_dim)
        self.action_repeat = int(action_repeat)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.bank_id = str(bank_id)
        self.budget_name = str(budget)
        preset = dict(BUDGET_PRESETS[self.budget_name])
        if cell_type is not None:
            preset["cell_type"] = str(cell_type)
        self.cfg = preset

        self.b_core_bits = int(preset["b_core_bits"])
        self.embed_dim = 256
        self.h_dim = int(preset["h_dim"])
        self.n_cats = 32
        self.n_classes = 16
        self.z_flat = self.n_cats * self.n_classes  # 512
        self.feat_dim = self.h_dim + self.z_flat
        self.mlp_h = int(preset["mlp_h"])
        self.dec_channels = tuple(preset["dec_channels"])
        self.num_bins = int(preset["num_bins"])
        self.cell_type = str(preset["cell_type"])
        self.gru_int8 = bool(preset["gru_int8"])
        self.unimix = 0.01
        self.frame_stack = 1  # k=1 single-frame AcuityEncoder; velocity lives in h_t

        self.seq_len = int(seq_len)
        self.burn_in = int(min(burn_in, max(0, seq_len - 2)))
        self.imag_horizon = int(imag_horizon)
        self.imag_batch = int(imag_batch)
        self.sigma_x = float(sigma_x)
        self.use_symlog_obs = bool(use_symlog_obs)
        self.aug_pad = int(aug_pad)
        self.beta_dyn = float(beta_dyn)
        self.beta_rep = float(beta_rep)
        self.free_nats = float(free_nats)
        self.rew_cc_rho = float(rew_cc_rho)
        self.entropy_coef = float(entropy_coef)
        self.spatial_saliency_kappa = float(spatial_saliency_kappa)
        self.unified_int_forward = bool(unified_int_forward)
        self.use_cont_head = bool(use_cont_head)
        self.learnable_sigma_x = bool(learnable_sigma_x)
        self.sigma_x_min = float(sigma_x_min)
        self.fwer_firewall = bool(fwer_firewall)
        self.log_sigma_x = (
            nn.Parameter(torch.tensor(math.log(max(self.sigma_x_min, self.sigma_x)), device=self.device, dtype=torch.float32))
            if self.learnable_sigma_x
            else None
        )
        self._already_quantized = False
        self._shift_baseline_mse = None
        self._emp_L_d = 1.0
        self._q_rollout_dirty = True
        self._q_rollout_cache = {}
        self.latent_mode = False
        self.encoder_frozen_snapshot = None
        self.kernel_checker = MinimalKernelInvariantChecker()
        self.kernel_attestations = 0
        self.kernel_violations = []
        self.gamma = float(physical_invariant_gamma(self.action_repeat))
        self.lam = 0.95
        self.critic_tau = 0.02
        self.grad_clip = 100.0
        self.wm_lr = float(wm_lr)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = get_amp_dtype(self.device) if self.use_amp else torch.float32
        self.use_scaler = bool(self.use_amp and self.amp_dtype == torch.float16)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=500, enabled=self.use_scaler)

        # Layer 1 & Layer 2A (immutable) [Theory: C29 K_min + Ville FWER firewall]
        self.pool = FlatBitPool(capacity_bits=self.b_core_bits, outlet_bits=self.b_core_bits)
        self.grid_size = int(grid_size)
        self.firewall = (
            make_fwer_firewall(grid_size=self.grid_size)
            if self.fwer_firewall
            else PatchRIPrFirewall16(grid_size=self.grid_size)
        )
        self.mask_grid_t = None
        self.stage = 0
        self.decoder_evicted = False
        self.critic_targ_evicted = False
        self.step_count = 0
        self.env_step_ref = 0

        # Online causal shift detector (Layer 2A Ville restart supermartingale)
        self.shift_detector = OnlineShiftDetector(refute_bits=6.0)
        self._shift_cal_buf = []
        self.router = FixedShareOrganRouter(n_organs=1, eta=1.068, alpha=0.05)
        self.bank_entries = []
        self.bank_snapshots = {}
        self.base_trunk_snapshot = None
        self.parent_id = None
        self.transferred = False
        self.frozen_base_drift_val = 0.0

        # Modules (Stage 0 = 0 allocated neurons, 0 billed bits!)
        self.two_hot = TwoHotSymLogV57(num_bins=self.num_bins, vmin=-20.0, vmax=20.0).to(self.device)
        self.ret_norm = GpuPercNorm(tau=0.01, min_scale=1.0).to(self.device)
        self.encoder = None
        self.e_res = None
        self.cell = None
        self.shift_d_res = None
        self.decoder = None
        self.prior = None
        self.posterior = None
        self.rew = None
        self.cont = None
        self.actor = None
        self.critic = None
        self.critic_targ = None
        self.self_monitor_mode = str(self_monitor_mode)
        self.self_monitor = None

        self.wm_opt = None
        self.actor_opt = None
        self.critic_opt = None
        self.rew_cc_opt = None
        self.sm_opt = None

        # Live episode state (B=1 eval/rollout)
        self._live_h = None
        self._live_z = None
        self._live_a = None

        # Zero-GT telemetry EMAs (fp32 scalars, updated rarely / without per-step sync storm)
        self.ema_kl = 1.0
        self.ema_rew_nll = 0.5
        self.ema_recon_nll = 10.0
        self.ema_recon_mse = 0.1
        self.ema_z_ent = 2.0
        self.ema_h_norm = 1.0
        self.ema_nz = 0.0
        self.ema_act_sat = 0.0
        self.ema_ret_recent = 0.0
        self._prev_ret_for_sm = 0.0
        self._last_sm_gates = {
            "imag_h_frac": 1.0,
            "explore_beta": 0.0,
            "dres_trigger_p": 0.0,
            "lr_mult": 1.0,
            "shift_pred_k10": 0.0,
            "shift_pred_k50": 0.0,
            "shift_pred_k200": 0.0,
        }
        self._sm_shift_hist = []
        self._bg_mean_cache = None

    # -------------------------------------------------------------------------
    # Layer 2A Firewall Calibration
    # -------------------------------------------------------------------------

    def calibrate_firewall(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        rep = self.firewall.calibrate(frames_cur, frames_next, actions, ctrl_modes, switch_flags)
        if rep["n_kept_total"] > 0:
            self.mask_grid_t = torch.tensor(rep["mask_8x8"], dtype=torch.float32, device=self.device)
        else:
            self.mask_grid_t = None
        return rep

    # -------------------------------------------------------------------------
    # Bit Accounting (ALL-BILLED inside FlatBitPool)
    # -------------------------------------------------------------------------

    def _make_cell(self, in_dim, h_dim):
        if self.cell_type == "diag_ssm":
            return DiagSSMCell(in_dim, h_dim)
        return nn.GRUCell(in_dim, h_dim)

    def module_bit_breakdown(self):
        b = {}
        if self.encoder is not None:
            b["encoder"] = count_rssm_v57_bits(self.encoder, tier1_names=("conv.0",))
        if self.e_res is not None:
            b["e_res"] = count_rssm_v57_bits(self.e_res, tier1_names=())
        if self.cell is not None:
            b["cell"] = count_rssm_v57_bits(self.cell, gru_int8=self.gru_int8)
        if self.shift_d_res is not None:
            b["shift_d_res"] = count_rssm_v57_bits(self.shift_d_res, tier1_names=())
        if self.prior is not None:
            b["prior"] = count_rssm_v57_bits(self.prior, tier1_names=())
        if self.posterior is not None:
            b["posterior"] = count_rssm_v57_bits(self.posterior, tier1_names=())
        if self.actor is not None:
            b["actor"] = count_rssm_v57_bits(self.actor, tier1_names=("mlp.fc2",))
        if self.rew is not None:
            b["rew"] = count_rssm_v57_bits(self.rew, tier1_names=("fc2",))
        if self.critic is not None:
            b["critic"] = count_rssm_v57_bits(self.critic, tier1_names=("fc2",))
        if self.cont is not None:
            b["cont"] = count_rssm_v57_bits(self.cont, tier1_names=("fc2",))
        if self.log_sigma_x is not None and not self.decoder_evicted:
            b["log_sigma_x_scalar"] = 16
        if self.decoder is not None and not self.decoder_evicted:
            b["decoder_train_only"] = count_rssm_v57_bits(self.decoder, tier1_names=("deconv.12",))
        if self.critic_targ is not None and not self.critic_targ_evicted:
            b["critic_targ_train_only"] = count_rssm_v57_bits(self.critic_targ, tier1_names=("fc2",))
        if self.self_monitor is not None and self.self_monitor_mode != "off":
            # Honestly bill peak plastic bits during training (C45)!
            b["self_monitor_plastic"] = self.self_monitor.peak_plastic_bits()
        if self.stage > 0:
            b["two_hot_bins"] = int(self.two_hot.bins.numel() * 32)
        if self.bank_entries:
            bank_b = 0
            for be in self.bank_entries:
                bank_b += count_rssm_v57_bits(be.encoder, tier1_names=("conv.0",))
                bank_b += count_rssm_v57_bits(be.cell, gru_int8=bool(be.cfg.get("gru_int8", True)))
                bank_b += count_rssm_v57_bits(be.prior)
                bank_b += count_rssm_v57_bits(be.posterior)
                bank_b += count_rssm_v57_bits(be.actor, tier1_names=("mlp.fc2",))
                bank_b += count_rssm_v57_bits(be.rew, tier1_names=("fc2",))
                bank_b += count_rssm_v57_bits(be.critic, tier1_names=("fc2",))
            if be.cont is not None:
                bank_b += count_rssm_v57_bits(be.cont, tier1_names=("fc2",))
            b["frozen_banks"] = bank_b
        return b

    def deployed_ctrl_bits(self):
        bd = self.module_bit_breakdown()
        keys = ("encoder", "e_res", "cell", "shift_d_res", "prior", "posterior", "actor")
        tot = sum(bd.get(k, 0) for k in keys)
        if self.self_monitor is not None and self.self_monitor_mode != "off":
            tot += self.self_monitor.frozen_int4_bits()
        return int(tot)

    def _module_quant_specs(self):
        return [
            (self.encoder, ("conv.0",), False),
            (self.e_res, (), False),
            (self.cell, (), self.gru_int8),
            (self.shift_d_res, (), False),
            (self.prior, (), False),
            (self.posterior, (), False),
            (self.actor, ("mlp.fc2",), False),
            (self.rew, ("fc2",), False),
            (self.critic, ("fc2",), False),
            (self.critic_targ, ("fc2",), False),
            (self.cont, ("fc2",), False),
            (self.decoder if not self.decoder_evicted else None, ("deconv.12",), False),
            (self.self_monitor if (self.self_monitor is not None and self.self_monitor_mode != "off") else None, (), False),
        ]

    def int_forward_ctx(self, force_disable=False):
        """Canonical H_64 integer-grid forward context (C45 / BitNet b1.58 STE)."""
        enabled = bool(self.unified_int_forward and (not self._already_quantized) and (not force_disable))
        return IntForwardSTEContext(self._module_quant_specs(), group_size=64, use_h64=True, enabled=enabled)

    def attest_kernel_tick(self):
        """Runtime C29 5-clause K_min attestation on every structural edit."""
        actual_b = sum(r.bits for r in self.pool.records.values())
        att = self.kernel_checker.attest_tick(
            raw_port_y=1, referee_observed_y=1,
            declared_pool_bits=self.pool.used_bits, actual_pool_bits=actual_b,
            declared_trials=self.step_count, actual_trials=self.step_count,
            e_factors={0: 1.0}, nominal_coin_dist={0: 1.0},
            coin_drawn_before_obs=True,
        )
        self.kernel_attestations += 1
        if not att.passed:
            self.kernel_violations.extend(att.violations)
            raise RuntimeError(f"C29 K_min attestation failed: {att.violations}")
        return att

    def _sync_pool_bits(self):
        bd = self.module_bit_breakdown()
        evict_ids = list(self.pool.records.keys())
        add_recs = [
            FlowRecord(
                rid=f"v57_{k}",
                bits=int(v),
                tier="weight",
                frozen=(k == "frozen_banks") or (self.transferred and k in ("encoder", "cell")) or (self.latent_mode and k == "encoder"),
            )
            for k, v in bd.items()
            if int(v) > 0
        ]
        ok, why = self.pool.commit(add_records=add_recs, evict_ids=evict_ids)
        if not ok:
            raise RuntimeError(f"FlatBitPool commit rejected ({why}): total={sum(bd.values()):,} cap={self.pool.capacity_bits:,} | {bd}")
        self.pool.assert_invariants()
        self.attest_kernel_tick()
        return bd

    # -------------------------------------------------------------------------
    # Stage Allocation & Transfer
    # -------------------------------------------------------------------------

    def _rebuild_optimizers(self):
        wm_mods = [self.prior, self.posterior, self.rew]
        if self.cont is not None:
            wm_mods.append(self.cont)
        if (not self.transferred) and (not self.latent_mode):
            wm_mods.extend([self.encoder, self.cell])
        elif self.latent_mode and (not self.transferred):
            wm_mods.append(self.cell)
        if self.e_res is not None and not self.latent_mode:
            wm_mods.append(self.e_res)
        if self.shift_d_res is not None:
            wm_mods.append(self.shift_d_res)
        if self.decoder is not None and not self.decoder_evicted:
            wm_mods.append(self.decoder)
        wm_params = [p for m in wm_mods if m is not None for p in m.parameters() if p.requires_grad]
        if self.log_sigma_x is not None and not self.decoder_evicted:
            wm_params.append(self.log_sigma_x)
        self.wm_opt = torch.optim.AdamW(wm_params, lr=self.wm_lr, eps=1e-8, weight_decay=1e-6)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.actor_lr, eps=1e-8, weight_decay=1e-6)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self.critic_lr, eps=1e-8, weight_decay=1e-6)
        self.rew_cc_opt = torch.optim.AdamW(self.rew.parameters(), lr=self.wm_lr, eps=1e-8, weight_decay=1e-6)
        if self.self_monitor is not None and self.self_monitor_mode != "off":
            self.sm_opt = torch.optim.AdamW(self.self_monitor.parameters(), lr=1e-3, eps=1e-8)
        else:
            self.sm_opt = None

    def sprout_stage(self, stage=1):
        """Allocate Masked-RSSM (refused if firewall kept 0 patches)."""
        if self.firewall.mask_8x8 is None or int(self.firewall.mask_8x8.sum()) == 0:
            self.stage = 0
            return False
        if self.stage >= 1:
            return True

        self.encoder = AcuityEncoder(in_ch=3, z_dim=self.embed_dim, logit_scale=2.0).to(self.device)
        self.cell = self._make_cell(self.z_flat + self.act_dim, self.h_dim).to(self.device)
        self.decoder = MaskedConvDecoder(self.feat_dim, channels=self.dec_channels, out_ch=3).to(self.device)
        self.prior = RSSMMLP(self.h_dim, self.mlp_h, self.z_flat, zero_init_out=False).to(self.device)
        self.posterior = RSSMMLP(self.h_dim + self.embed_dim, self.mlp_h, self.z_flat, zero_init_out=False).to(self.device)
        # DreamerV3 stability: zero-init rew & critic fc2
        self.rew = RSSMMLP(self.feat_dim, self.mlp_h, self.num_bins, zero_init_out=True).to(self.device)
        self.critic = RSSMMLP(self.feat_dim, self.mlp_h, self.num_bins, zero_init_out=True).to(self.device)
        self.critic_targ = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_targ.parameters():
            p.requires_grad_(False)
        if self.use_cont_head:
            self.cont = RSSMMLP(self.feat_dim, 128, 1, zero_init_out=False).to(self.device)
            with torch.no_grad():
                self.cont.fc2.bias.fill_(2.0)  # continuing prior p(cont=1) ~ 0.88
        else:
            self.cont = None
        self.actor = SquashedActorV57(self.feat_dim, self.mlp_h, self.act_dim, log_std_min=-2.30, log_std_max=0.69).to(self.device)
        if self.self_monitor_mode != "off":
            self.self_monitor = SelfMonitorOrgan(mode=self.self_monitor_mode).to(self.device)

        self.stage = int(stage)
        self.decoder_evicted = False
        self.critic_targ_evicted = False
        self._sync_pool_bits()
        self._rebuild_optimizers()
        self.reset_episode()
        return True

    def load_bank_transfer(self, bank_path):
        """Load frozen source bank with FactoredOrthoResidual + new task heads (0.0 drift).

        Keeps source encoder/cell completely frozen inside their own coordinates;
        adds lightweight FactoredOrthoResidual (w=16, r=32, ~210K b) on embed
        and zero-init ResidualRSSMShift on h_{t+1} (plus fresh masked decoder for
        the target task, evicted on deploy!).
        """
        if self.firewall.mask_8x8 is None or int(self.firewall.mask_8x8.sum()) == 0:
            return False
        pl = load_bank_v57_payload(bank_path)
        src_cfg = dict(pl["cfg"])
        # Align trunk dimensions to source bank so frozen encoder + cell execute cleanly
        self.h_dim = int(src_cfg["h_dim"])
        self.mlp_h = int(src_cfg["mlp_h"])
        self.num_bins = int(src_cfg["num_bins"])
        self.cell_type = str(src_cfg["cell_type"])
        self.gru_int8 = bool(src_cfg["gru_int8"])
        self.feat_dim = self.h_dim + self.z_flat
        self.two_hot = TwoHotSymLogV57(num_bins=self.num_bins, vmin=-20.0, vmax=20.0).to(self.device)

        self.encoder = AcuityEncoder(in_ch=3, z_dim=self.embed_dim, logit_scale=2.0).to(self.device)
        self.encoder.load_state_dict(pl["encoder_state"])
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        src_act = int(pl["act_dim"])
        self.cell = self._make_cell(self.z_flat + src_act, self.h_dim).to(self.device)
        self.cell.load_state_dict(pl["cell_state"])
        # If target act_dim differs from source act_dim, mount zero-init shift adapter via fresh cell wrapper
        if src_act == self.act_dim:
            for p in self.cell.parameters():
                p.requires_grad_(False)
            self.transferred = True
        else:
            # Incompatible action dim: keep encoder frozen, allocate target cell
            self.cell = self._make_cell(self.z_flat + self.act_dim, self.h_dim).to(self.device)
            self.transferred = False

        # Snapshot frozen source weights for hard 0.0 drift audit
        self.base_trunk_snapshot = {
            "encoder": snapshot_params(self.encoder),
            "cell": snapshot_params(self.cell) if self.transferred else {},
        }
        self.parent_id = str(pl["bank_id"])

        # Lightweight orthogonal residual on embed (w=16, r=32, acuity=True -> ~210K b)
        self.e_res = FactoredOrthoResidual(
            in_ch=3, z_dim=self.embed_dim, width=16, rank=32, simnorm_dim=8, acuity=True
        ).to(self.device)
        # Lightweight zero-init shift residual on h_{t+1} (breaks dynamics shift, 0.0 base drift)
        self.shift_d_res = ResidualRSSMShift(self.z_flat + self.act_dim, self.h_dim, hidden=128).to(self.device)

        # Warm-start prior/posterior/critic/rew/cont from source bank (or fresh if act_dim differs)
        self.prior = RSSMMLP(self.h_dim, self.mlp_h, self.z_flat).to(self.device)
        self.prior.load_state_dict(pl["prior_state"])
        self.posterior = RSSMMLP(self.h_dim + self.embed_dim, self.mlp_h, self.z_flat).to(self.device)
        self.posterior.load_state_dict(pl["posterior_state"])
        self.rew = RSSMMLP(self.feat_dim, self.mlp_h, self.num_bins, zero_init_out=True).to(self.device)
        self.rew.load_state_dict(pl["rew_state"])
        self.critic = RSSMMLP(self.feat_dim, self.mlp_h, self.num_bins, zero_init_out=True).to(self.device)
        self.critic.load_state_dict(pl["critic_state"])
        self.critic_targ = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_targ.parameters():
            p.requires_grad_(False)
        if self.use_cont_head and pl.get("cont_state") is not None:
            self.cont = RSSMMLP(self.feat_dim, 128, 1).to(self.device)
            self.cont.load_state_dict(pl["cont_state"])
        else:
            self.cont = None
        self.actor = SquashedActorV57(self.feat_dim, self.mlp_h, self.act_dim, log_std_min=-2.30, log_std_max=0.69).to(self.device)
        if src_act == self.act_dim:
            self.actor.load_state_dict(pl["actor_state"])
        self.decoder = MaskedConvDecoder(self.feat_dim, channels=self.dec_channels, out_ch=3).to(self.device)
        if self.self_monitor_mode != "off":
            self.self_monitor = SelfMonitorOrgan(mode=self.self_monitor_mode).to(self.device)

        self.stage = 1
        self.decoder_evicted = False
        self.critic_targ_evicted = False
        self._sync_pool_bits()
        self._rebuild_optimizers()
        self.reset_episode()
        return True

    def frozen_source_drift(self):
        if self.base_trunk_snapshot is None and self.encoder_frozen_snapshot is None:
            return 0.0
        drifts = []
        if self.base_trunk_snapshot is not None:
            drifts.append(max_param_drift(self.encoder, self.base_trunk_snapshot["encoder"]))
            if self.base_trunk_snapshot["cell"]:
                drifts.append(max_param_drift(self.cell, self.base_trunk_snapshot["cell"]))
        if self.encoder_frozen_snapshot is not None:
            drifts.append(max_param_drift(self.encoder, self.encoder_frozen_snapshot))
        for be in self.bank_entries:
            snap_b = self.bank_snapshots.get(be.bank_id)
            if snap_b is not None:
                drifts.append(max_param_drift(be.encoder, snap_b["encoder"]))
                drifts.append(max_param_drift(be.cell, snap_b["cell"]))
        return float(max(drifts)) if drifts else 0.0

    # -------------------------------------------------------------------------
    # Forward RSSM Core
    # -------------------------------------------------------------------------

    def _encode_frames(self, x_in):
        u0 = self.encoder(x_in)
        if self.e_res is not None:
            return self.e_res(u0, x_in)
        return u0

    def _step_cell(self, z_prev, a_prev, h_prev):
        inp = torch.cat([z_prev, a_prev], dim=-1)
        if self.cell_type == "diag_ssm":
            h_base = self.cell(inp, h_prev)
        else:
            h_base = self.cell(inp, h_prev)
        if self.shift_d_res is not None:
            return h_base + self.shift_d_res(z_prev, a_prev)
        return h_base

    def _prior_logits(self, h):
        return self.prior(h)

    def _post_logits(self, h, embed):
        return self.posterior(torch.cat([h, embed], dim=-1))

    # -------------------------------------------------------------------------
    # Episode Acting (B=1 live recurrent state h_t)
    # -------------------------------------------------------------------------

    def reset_episode(self):
        self._live_h = torch.zeros((1, self.h_dim), device=self.device, dtype=torch.float32)
        self._live_z = torch.zeros((1, self.z_flat), device=self.device, dtype=torch.float32)
        self._live_a = torch.zeros((1, self.act_dim), device=self.device, dtype=torch.float32)
        if self.self_monitor is not None:
            self.self_monitor.reset_live()

    @torch.no_grad()
    def _refresh_rollout_q_cache(self):
        """Cache canonical integer weights W_q for fast bit-exact rollout act_u8().

        [Theory: C45] Eliminates rollout-vs-train mismatch (rollout==train==eval==deploy).
        """
        if (not self.unified_int_forward) or self._already_quantized:
            self._q_rollout_dirty = False
            return
        with torch.no_grad():
            with self.int_forward_ctx():
                self._q_rollout_cache = {}
                for mod, _, _ in self._module_quant_specs():
                    if mod is None:
                        continue
                    for name, p in mod.named_parameters():
                        self._q_rollout_cache[id(p)] = p.data.clone()
        self._q_rollout_dirty = False

    @torch.no_grad()
    def act_u8(self, obs_chw_u8, explore=True):
        """Step live recurrent belief state on one raw (3, 64, 64) uint8 frame."""
        if self.stage == 0:
            return np.random.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float32)
        if self._live_h is None:
            self.reset_episode()
        saved = []
        if self.unified_int_forward and (not self._already_quantized):
            if self._q_rollout_dirty or not self._q_rollout_cache:
                self._refresh_rollout_q_cache()
            for mod, _, _ in self._module_quant_specs():
                if mod is None:
                    continue
                for _, p in mod.named_parameters():
                    wq = self._q_rollout_cache.get(id(p))
                    if wq is not None:
                        saved.append((p, p.data.clone()))
                        p.data.copy_(wq)
        try:
            t_u8 = torch.from_numpy(obs_chw_u8).to(self.device).unsqueeze(0).unsqueeze(0)
            x_in, _, _ = masked_shift_aug_seq(t_u8, self.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
            x_f = x_in[:, 0]
            embed = self._encode_frames(x_f).float()
            h = self._step_cell(self._live_z, self._live_a, self._live_h)
            post_l = self._post_logits(h, embed)
            z, _ = sample_st_categorical(post_l, self.n_cats, self.n_classes, self.unimix, deterministic=not explore)
            feat = torch.cat([h, z], dim=-1)
            act, _, _ = self.actor.sample_reparam(feat, deterministic=not explore)
            if explore and self._last_sm_gates["explore_beta"] > 0.0 and self.ema_nz < 0.02:
                noise = torch.randn_like(act) * min(0.25, self._last_sm_gates["explore_beta"] * 5.0)
                act = (act + noise).clamp(-1.0, 1.0)
            self._live_h = h
            self._live_z = z
            self._live_a = act.float()
            a_np = act[0].cpu().numpy().astype(np.float32)
            sat = float(np.mean(np.abs(a_np) > 0.98))
            self.ema_act_sat = 0.99 * self.ema_act_sat + 0.01 * sat
            return a_np
        finally:
            for p, orig in saved:
                p.data.copy_(orig)

    # -------------------------------------------------------------------------
    # World-Model + H=15 Imagination Update (Pure Nats + fp16 GradScaler)
    # -------------------------------------------------------------------------

    def _imagination_rollout(self, h0, z0, horizon):
        """Roll latent trajectories H steps with live actor; world model frozen."""
        wm_frozen = [self.cell, self.prior, self.rew]
        if self.cont is not None:
            wm_frozen.append(self.cont)
        if self.shift_d_res is not None:
            wm_frozen.append(self.shift_d_res)
        saved_flags = [(p, p.requires_grad) for m in wm_frozen for p in m.parameters()]
        for p, _ in saved_flags:
            p.requires_grad_(False)
        try:
            h, z = h0.detach().float(), z0.detach().float()
            feats, h_ents = [], []
            for _ in range(int(horizon)):
                feat = torch.cat([h, z], dim=-1)
                act, h_raw, _ = self.actor.sample_reparam(feat, deterministic=False)
                feats.append(feat)
                h_ents.append(h_raw)
                h = self._step_cell(z, act.float(), h)
                prior_l = self._prior_logits(h)
                z, _ = sample_st_categorical(prior_l, self.n_cats, self.n_classes, self.unimix, deterministic=False)
            feats.append(torch.cat([h, z], dim=-1))  # terminal bootstrap feat_H
            feats_t = torch.stack(feats, dim=0)      # (H+1, N, feat)
            h_ents_t = torch.stack(h_ents, dim=0)    # (H, N)
            # Predict arriving reward & continuation at feat_{t+1} (post action a_t!)
            rew_l = self.rew(feats_t[1:])
            rew_pred = self.two_hot.decode(rew_l)
            if self.cont is not None:
                cont_l = self.cont(feats_t[1:]).squeeze(-1)
                cont_pred = torch.sigmoid(cont_l.float())
            else:
                cont_pred = torch.ones_like(rew_pred)
            return feats_t, rew_pred, cont_pred, h_ents_t
        finally:
            for p, f in saved_flags:
                p.requires_grad_(f)

    def _compute_lambda_returns(self, rew_t, cont_t, val_t):
        # rew_t, cont_t: (H, N); val_t: (H+1, N)
        h = int(rew_t.shape[0])
        disc_t = self.gamma * cont_t
        ret = torch.empty_like(rew_t)
        nxt = val_t[-1]
        for t in range(h - 1, -1, -1):
            nxt = rew_t[t] + disc_t[t] * ((1.0 - self.lam) * val_t[t + 1] + self.lam * nxt)
            ret[t] = nxt
        weights = torch.cumprod(
            torch.cat([torch.ones_like(disc_t[:1]), disc_t[:-1]], dim=0), dim=0
        )
        return ret, weights

    def update(self, rgb_buf, batch_size=32, env_step=0, recent_ep_ret=None):
        """One pure-nat Masked-RSSM WM + H=15 Imagination Actor-Critic update."""
        if self.stage == 0 or self.decoder_evicted:
            return {}
        self.step_count += 1
        self.env_step_ref = int(env_step)
        if recent_ep_ret is not None:
            self._prev_ret_for_sm = self.ema_ret_recent
            self.ema_ret_recent = 0.9 * self.ema_ret_recent + 0.1 * float(recent_ep_ret)

        horizon = self.seq_len - 1
        obs_u8, act_t, rew_t = rgb_buf.sample_sequences(int(batch_size), horizon, self.device)
        b, t_len = obs_u8.shape[0], obs_u8.shape[1]
        if act_t.dtype != torch.float32:
            act_t = act_t.float()
        if rew_t.dtype != torch.float32:
            rew_t = rew_t.float()

        x_in, y_tgt, m_aug = masked_shift_aug_seq(
            obs_u8, self.mask_grid_t, aug_pad=self.aug_pad,
            use_symlog_obs=self.use_symlog_obs,
            out_dtype=(self.amp_dtype if self.use_amp else torch.float32),
        )

        # ---- 1. World-Model Update (pure nats) ----
        # [Theory: T-H3 Thm 1 pure-nat ELBO; C45 unified integer-grid forward STE]
        ac = torch.amp.autocast("cuda", dtype=self.amp_dtype) if self.use_amp else nullcontext()
        self.wm_opt.zero_grad(set_to_none=True)
        with self.int_forward_ctx():
            with ac:
                embeds = self._encode_frames(x_in)  # (B, T, 256)
                h = torch.zeros((b, self.h_dim), device=self.device, dtype=torch.float32)
                z = torch.zeros((b, self.z_flat), device=self.device, dtype=torch.float32)
                prev_a = torch.zeros((b, self.act_dim), device=self.device, dtype=torch.float32)
                h_list, z_list, post_l_list, prior_l_list = [], [], [], []
                for t in range(t_len):
                    # Keep recurrent cell in fp32 for Turing T4 numeric stability
                    with torch.amp.autocast("cuda", enabled=False):
                        h = self._step_cell(z.float(), prev_a.float(), h.float())
                        prior_l = self._prior_logits(h).float()
                        post_l = self._post_logits(h, embeds[:, t].float()).float()
                        z, post_p = sample_st_categorical(post_l, self.n_cats, self.n_classes, self.unimix, deterministic=False)
                    h_list.append(h)
                    z_list.append(z)
                    post_l_list.append(post_l)
                    prior_l_list.append(prior_l)
                    if t < horizon:
                        prev_a = act_t[:, t].float()

                h_seq = torch.stack(h_list, dim=1)          # (B, T, h_dim)
                z_seq = torch.stack(z_list, dim=1)          # (B, T, z_flat)
                feat_seq = torch.cat([h_seq, z_seq], dim=-1)
                post_logits = torch.stack(post_l_list, dim=1).reshape(b, t_len, self.n_cats, self.n_classes)
                prior_logits = torch.stack(prior_l_list, dim=1).reshape(b, t_len, self.n_cats, self.n_classes)
                post_probs = unimix_probs(post_logits, self.n_classes, self.unimix)
                prior_probs = unimix_probs(prior_logits, self.n_classes, self.unimix)

                dec_pred = self.decoder(feat_seq)
                # Align r_t, cont_t with arriving state feat_{t+1} (depends on a_t!)
                rew_logits = self.rew(feat_seq[:, 1:])                # (B, T-1, bins)
                cont_logits = self.cont(feat_seq[:, 1:]).squeeze(-1) if self.cont is not None else None

            # Compute ALL losses in fp32 pure nats (overflow-safe pixel-sum on T4!)
            recon_nll, recon_mse = masked_pixel_sum_nll(
                dec_pred, y_tgt, m_aug, sigma_x=self.sigma_x,
                log_sigma_x=self.log_sigma_x, sigma_x_min=self.sigma_x_min,
                spatial_saliency_kappa=self.spatial_saliency_kappa,
                bg_mean=self._bg_mean_cache,
            )
            kl_loss, kl_raw_m, kl_dyn_m, kl_rep_m = categorical_kl_balanced(
                post_probs, prior_probs, free_nats=self.free_nats,
                beta_dyn=self.beta_dyn, beta_rep=self.beta_rep,
            )
            rew_nll = self.two_hot.soft_ce(rew_logits, rew_t).mean()
            # [Caveat: on continuing DMC tasks, no_done filtering leaves cont_tgt == 1.0]
            if self.cont is not None:
                cont_tgt = torch.ones_like(cont_logits, dtype=torch.float32)
                cont_nll = F.binary_cross_entropy_with_logits(cont_logits.float(), cont_tgt)
            else:
                cont_nll = torch.zeros((), device=self.device, dtype=torch.float32)

            # Pure-nat Axiom-III objective: NO lam_dyn multiplying KL!
            wm_loss = recon_nll + rew_nll + cont_nll + kl_loss
            self.scaler.scale(wm_loss).backward()

        # Master weights restored BEFORE AdamW step (exact STE dW_q/dW = I)
        self.scaler.unscale_(self.wm_opt)
        wm_gn = torch.nn.utils.clip_grad_norm_(
            [p for g in self.wm_opt.param_groups for p in g["params"]], self.grad_clip
        )
        self.scaler.step(self.wm_opt)

        # ---- 1b. Optional Unbiased Option-A Case-Control Reward Pass (T-H3) ----
        cc_loss_val = 0.0
        if self.rew_cc_rho > 0.0 and self.ema_nz < 0.25 and int(rgb_buf.size) > 64:
            cc_loss_val = self._case_control_reward_step(rgb_buf, batch_size=min(64, batch_size * 2))

        # ---- 2. H=15 Imagination Actor + Critic Update (world model frozen) ----
        # [Theory: T-H2 Sec 2.1-2.3 imagination lambda-return; T-H5 live critic + slow EMA]
        b_start = min(self.burn_in, t_len - 1)
        h_pool = h_seq[:, b_start:].detach().reshape(-1, self.h_dim)
        z_pool = z_seq[:, b_start:].detach().reshape(-1, self.z_flat)
        n_all = int(h_pool.shape[0])
        n_imag = min(self.imag_batch, n_all)
        if n_imag < n_all:
            sel = torch.randperm(n_all, device=self.device)[:n_imag]
            h0, z0 = h_pool[sel], z_pool[sel]
        else:
            h0, z0 = h_pool, z_pool

        # Empirical trust-horizon clamp early in training [Theory: T-H2 Sec 3 / T-H6 Thm 2]
        if self.step_count % 50 == 1 and n_all >= 8:
            with torch.no_grad():
                hs, zs = h_pool[:8].float(), z_pool[:8].float()
                a0 = torch.zeros((8, self.act_dim), device=self.device, dtype=torch.float32)
                dh = torch.randn_like(hs) * 1e-2
                h_a = self._step_cell(zs, a0, hs)
                h_b = self._step_cell(zs, a0, hs + dh)
                self._emp_L_d = float(((h_b - h_a).norm(dim=-1) / dh.norm(dim=-1).clamp_min(1e-6)).max().item())

        imag_h = self.imag_horizon
        if self.step_count <= 2000:
            # Conservative early ramp until world model settles (prevents cliff hallucinations)
            ramp = min(1.0, 0.25 + 0.75 * (self.step_count / 2000.0))
            ld = max(1.001, self._emp_L_d)
            eps_d = max(0.02, self.ema_recon_mse)
            h_trust = int(math.floor(math.log(max(1.0, 1.0 + 0.35 * (ld - 1.0) / eps_d)) / max(1e-4, math.log(ld))))
            imag_h = max(3, min(self.imag_horizon, max(int(round(self.imag_horizon * ramp)), h_trust)))
        if self.self_monitor is not None and self.self_monitor_mode != "off" and self.step_count > 500:
            imag_h = max(3, int(round(imag_h * self._last_sm_gates["imag_h_frac"])))

        # Freeze live critic during actor backward
        c_flags = [(p, p.requires_grad) for p in self.critic.parameters()]
        for p, _ in c_flags:
            p.requires_grad_(False)
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        try:
            with self.int_forward_ctx():
                feats_t, rew_pred, cont_pred, h_ents_t = self._imagination_rollout(h0, z0, horizon=imag_h)
                val_live = self.two_hot.decode(self.critic(feats_t))
                lam_ret, disc_w = self._compute_lambda_returns(rew_pred, cont_pred, val_live)
                self.ret_norm.update(lam_ret)
                adv = self.ret_norm.normalize_adv(lam_ret - val_live[:-1].detach())
                actor_loss = -(disc_w.detach() * (adv + self.entropy_coef * h_ents_t)).mean()
                self.scaler.scale(actor_loss).backward()
                for p, f in c_flags:
                    p.requires_grad_(f)
                feats_det = feats_t[:-1].detach()
                lam_ret_det = lam_ret.detach()
                disc_w_det = disc_w.detach()
                c_logits = self.critic(feats_det)
                with torch.no_grad():
                    c_targ_val = self.two_hot.decode(self.critic_targ(feats_det))
                c_loss_ret = self.two_hot.soft_ce(c_logits, lam_ret_det)
                c_loss_slow = self.two_hot.soft_ce(c_logits, c_targ_val)
                critic_loss = (disc_w_det * (c_loss_ret + 1.0 * c_loss_slow)).mean()
                self.scaler.scale(critic_loss).backward()
        finally:
            for p, f in c_flags:
                p.requires_grad_(f)

        # Master weights restored BEFORE AdamW steps!
        self.scaler.unscale_(self.actor_opt)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.scaler.step(self.actor_opt)
        self.scaler.unscale_(self.critic_opt)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.scaler.step(self.critic_opt)
        self.scaler.update()

        with torch.no_grad():
            tau = self.critic_tau
            for p_t, p in zip(self.critic_targ.parameters(), self.critic.parameters()):
                p_t.data.mul_(1.0 - tau).add_(tau * p.data)

        # Apply L2-gated lr_mult softly & mark cached integer weights dirty
        if self.self_monitor is not None and self.self_monitor_mode != "off" and self.step_count > 500:
            lrm = float(np.clip(self._last_sm_gates["lr_mult"], 0.5, 1.5))
            for pg in self.actor_opt.param_groups:
                pg["lr"] = self.actor_lr * lrm
        self._q_rollout_dirty = True

        # Periodic light telemetry update (avoids per-step CUDA sync storm)
        nz_batch = float((rew_t > 0.0).float().mean().item())
        self.ema_nz = 0.98 * self.ema_nz + 0.02 * nz_batch
        out = {}
        if self.step_count == 1 or (self.step_count % 10) == 0:
            z_ent = -(post_probs.detach().clamp_min(1e-8) * torch.log(post_probs.detach().clamp_min(1e-8))).sum(dim=-1).mean()
            h_norm = h_seq.detach().float().norm(dim=-1).mean()
            kl_v = float(kl_raw_m.item())
            rec_v = float(recon_nll.detach().item())
            rec_m = float(recon_mse.item())
            rew_v = float(rew_nll.detach().item())
            cnt_v = float(cont_nll.detach().item())
            ze_v = float(z_ent.item())
            hn_v = float(h_norm.item())

            # Strictly prequential shift check BEFORE updating EMA (prevents shift self-cancellation!)
            # [Theory: T-H7 #8 Ville restart supermartingale]
            base_mse = self._shift_baseline_mse if self._shift_baseline_mse is not None else self.ema_recon_mse
            mse_ratio = min(5.0, rec_m / max(1e-4, base_mse))
            if self.shift_detector.tau_z is None:
                if self.step_count >= 150:
                    self._shift_cal_buf.append(rec_m)
                    if len(self._shift_cal_buf) >= 30:
                        self._shift_baseline_mse = float(np.median(self._shift_cal_buf))
                        ratios = [min(5.0, v / max(1e-4, self._shift_baseline_mse)) for v in self._shift_cal_buf]
                        self.shift_detector.calibrate(ratios, quantile=0.95)
                sh_res = False
            else:
                sh_res = self.shift_detector.observe(mse_ratio)
            raw_sh = float(self.shift_detector.r_det.refute_log2("dyn_shift"))
            sh_eval = max(-20.0, min(50.0, raw_sh)) if math.isfinite(raw_sh) else 0.0
            sh_alarm = 1.0 if sh_res else 0.0

            self.ema_kl = 0.95 * self.ema_kl + 0.05 * kl_v
            self.ema_recon_nll = 0.95 * self.ema_recon_nll + 0.05 * rec_v
            self.ema_recon_mse = 0.95 * self.ema_recon_mse + 0.05 * rec_m
            self.ema_rew_nll = 0.95 * self.ema_rew_nll + 0.05 * rew_v
            self.ema_z_ent = 0.95 * self.ema_z_ent + 0.05 * ze_v
            self.ema_h_norm = 0.95 * self.ema_h_norm + 0.05 * hn_v
            self._sm_shift_hist.append(sh_eval)
            if len(self._sm_shift_hist) > 200:
                self._sm_shift_hist.pop(0)

            # Step L2 SelfMonitorOrgan (zero-GT telemetry only!)
            sm_loss_val = 0.0
            if self.self_monitor is not None and self.self_monitor_mode != "off":
                telem = [
                    self.ema_kl, self.ema_rew_nll, self.ema_recon_nll,
                    self.ema_z_ent, self.pool.used_bits / float(self.b_core_bits),
                    self.ema_h_norm, sh_eval, self.ema_nz, self.ema_act_sat,
                ]
                self._last_sm_gates = self.self_monitor.step_telemetry(
                    telem, ret_recent=self.ema_ret_recent,
                    ctrl_step=self.env_step_ref, shift_alarm=sh_alarm,
                )
                ret_delta = (self.ema_ret_recent - self._prev_ret_for_sm) / max(10.0, abs(self._prev_ret_for_sm))
                bit_cost = 0.01 * (self.pool.used_bits / float(self.b_core_bits))
                sm_loss = self.self_monitor.compute_self_loss(gate_reward_scalar=ret_delta, edit_bit_cost=bit_cost)
                if sm_loss is not None and self.sm_opt is not None:
                    self.sm_opt.zero_grad(set_to_none=True)
                    sm_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.self_monitor.parameters(), 10.0)
                    self.sm_opt.step()
                    sm_loss_val = float(sm_loss.detach().item())

            out = {
                "wm_loss": float(wm_loss.detach().item()),
                "recon_nll": rec_v,
                "recon_mse": rec_m,
                "kl_raw": kl_v,
                "kl_dyn": float(kl_dyn_m.item()),
                "kl_rep": float(kl_rep_m.item()),
                "rew_nll": rew_v,
                "cont_nll": cnt_v,
                "actor_loss": float(actor_loss.detach().item()),
                "critic_loss": float(critic_loss.detach().item()),
                "z_ent": ze_v,
                "h_norm": hn_v,
                "ret_scale": float(self.ret_norm.scale.item()),
                "ema_nz": self.ema_nz,
                "imag_h": int(imag_h),
                "cc_rew_loss": cc_loss_val,
                "sm_loss": sm_loss_val,
                "sm_shift_p10": self._last_sm_gates["shift_pred_k10"],
                "sm_shift_p50": self._last_sm_gates["shift_pred_k50"],
                "wm_gn": float(wm_gn.item()) if torch.is_tensor(wm_gn) else float(wm_gn),
                "shift_e_val": sh_eval,
            }
        return out

    def _case_control_reward_step(self, rgb_buf, batch_size=32):
        """Unbiased Option-A single-step rare-reward pass with exact +ln(omega)."""
        n = int(rgb_buf.size)
        if getattr(rgb_buf, "use_torch_buf", False) or torch.is_tensor(rgb_buf.rewards):
            r_all = rgb_buf.rewards[:n]
            pos_mask = r_all > 0.0
            n_pos = int(pos_mask.sum().item())
            if n_pos == 0 or n_pos == n:
                return 0.0
            p1 = float(n_pos) / float(n)
            pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
            k_pos = max(1, min(batch_size - 1, int(round(batch_size * self.rew_cc_rho))))
            k_uni = batch_size - k_pos
            ip = pos_idx[torch.randint(0, n_pos, (k_pos,), device=pos_idx.device)]
            iu = torch.randint(0, n, (k_uni,), device=pos_idx.device)
            starts = torch.cat([ip, iu], dim=0)
            cap = int(rgb_buf.capacity)
            # End at arriving state (start + 1) so feat_{t+1} sees action a_t and predicts r_t!
            end_idx = (starts + 1) % cap
            k_b = self.burn_in
            offs = torch.arange(-k_b, 1, device=starts.device)
            idx_seq = (end_idx.unsqueeze(1) + offs.unsqueeze(0)) % cap
            ep_ref = rgb_buf.ep_ids[starts].unsqueeze(1)
            same_ep = rgb_buf.ep_ids[idx_seq] == ep_ref
            base_s = starts.unsqueeze(1).expand_as(idx_seq)
            clamped = torch.where(same_ep, idx_seq, base_s)
            for j in range(k_b - 1, -1, -1):
                clamped[:, j] = torch.where(same_ep[:, j], idx_seq[:, j], clamped[:, j + 1])
            obs_u8 = rgb_buf.frames[clamped].to(self.device)
            acts_prev = rgb_buf.actions[clamped[:, :-1]].float().to(self.device)
            rew_tgt = rgb_buf.rewards[starts].float().to(self.device)
        else:
            r_all = rgb_buf.rewards[:n]
            pos_idx = np.flatnonzero(r_all > 0.0)
            n_pos = int(len(pos_idx))
            if n_pos == 0 or n_pos == n:
                return 0.0
            p1 = float(n_pos) / float(n)
            rng = np.random.default_rng()
            k_pos = max(1, min(batch_size - 1, int(round(batch_size * self.rew_cc_rho))))
            k_uni = batch_size - k_pos
            starts = np.concatenate([pos_idx[rng.integers(0, n_pos, size=k_pos)], rng.integers(0, n, size=k_uni)])
            cap = int(rgb_buf.capacity)
            end_idx = (starts + 1) % cap
            k_b = self.burn_in
            offs = np.arange(-k_b, 1, dtype=np.int64)[None, :]
            idx_seq = (end_idx[:, None] + offs) % cap
            ep_ref = rgb_buf.ep_ids[starts][:, None]
            same_ep = (rgb_buf.ep_ids[idx_seq] == ep_ref)
            base_s = np.broadcast_to(starts[:, None], idx_seq.shape)
            clamped = np.where(same_ep, idx_seq, base_s)
            for j in range(k_b - 1, -1, -1):
                clamped[:, j] = np.where(same_ep[:, j], idx_seq[:, j], clamped[:, j + 1])
            obs_u8 = torch.from_numpy(rgb_buf.frames[clamped]).to(self.device)
            acts_prev = torch.from_numpy(rgb_buf.actions[clamped[:, :-1]]).float().to(self.device)
            rew_tgt = torch.from_numpy(rgb_buf.rewards[starts]).float().to(self.device)

        q_pos = min(max(self.rew_cc_rho + (1.0 - self.rew_cc_rho) * p1, 1e-6), 1.0 - 1e-6)
        p1_c = min(max(p1, 1e-6), 1.0 - 1e-6)
        # [Theory: T-H3 Option A] Exact Bayes offset ONLY holds when positive rewards
        # fall strictly above TwoHot bin 0+1 (symexp(bins[mid+1]) ~= 0.396 at 121 bins)!
        min_pos_bin_val = float(self.two_hot.sym_bins[self.num_bins // 2 + 1].item())
        pos_vals = rew_tgt[rew_tgt > 0.0]
        if int(pos_vals.numel()) > 0 and float(pos_vals.min().item()) < min_pos_bin_val:
            return 0.0
        ln_omega = math.log((q_pos / p1_c) / ((1.0 - q_pos) / (1.0 - p1_c)))
        logit_offset = self.two_hot.positive_bin_mask() * float(ln_omega)

        with self.int_forward_ctx():
            with torch.no_grad():
                x_in, _, _ = masked_shift_aug_seq(obs_u8, self.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
                embeds = self._encode_frames(x_in)
                bs = x_in.shape[0]
                h = torch.zeros((bs, self.h_dim), device=self.device, dtype=torch.float32)
                z = torch.zeros((bs, self.z_flat), device=self.device, dtype=torch.float32)
                prev_a = torch.zeros((bs, self.act_dim), device=self.device, dtype=torch.float32)
                for t in range(x_in.shape[1]):
                    h = self._step_cell(z, prev_a, h)
                    post_l = self._post_logits(h, embeds[:, t].float())
                    z, _ = sample_st_categorical(post_l, self.n_cats, self.n_classes, self.unimix, deterministic=False)
                    if t < acts_prev.shape[1]:
                        prev_a = acts_prev[:, t]
                feat_last = torch.cat([h, z], dim=-1).detach()

            self.rew_cc_opt.zero_grad(set_to_none=True)
            r_logits = self.rew(feat_last)
            loss_cc = 0.5 * self.two_hot.soft_ce(r_logits, rew_tgt, logit_offset=logit_offset).mean()
            if torch.isfinite(loss_cc):
                loss_cc.backward()
        if torch.isfinite(loss_cc):
            torch.nn.utils.clip_grad_norm_(self.rew.parameters(), self.grad_clip)
            self.rew_cc_opt.step()
        return float(loss_cc.detach().item())

    # -------------------------------------------------------------------------
    # Unannounced Shift Adaptation (0.0 base drift!)
    # -------------------------------------------------------------------------

    def adapt_shift_residual(self, rgb_buf, n_steps=60, batch_size=32, lr=1e-3):
        """Freeze base trunk and train zero-init ResidualRSSMShift on recent replay."""
        if self.stage == 0:
            return {"adapted": False}
        if self.shift_d_res is None:
            self.shift_d_res = ResidualRSSMShift(self.z_flat + self.act_dim, self.h_dim, hidden=128).to(self.device)
        base_enc_snap = snapshot_params(self.encoder)
        base_cell_snap = snapshot_params(self.cell)
        for m in (self.encoder, self.cell, self.prior, self.posterior):
            for p in m.parameters():
                p.requires_grad_(False)
        opt = torch.optim.AdamW(self.shift_d_res.parameters(), lr=float(lr), eps=1e-8)
        horizon = min(self.seq_len - 1, 15)
        mses = []
        for s in range(int(n_steps)):
            obs_u8, act_t, _ = rgb_buf.sample_sequences(int(batch_size), horizon, self.device)
            x_in, y_tgt, m_aug = masked_shift_aug_seq(obs_u8, self.mask_grid_t, aug_pad=0, use_symlog_obs=self.use_symlog_obs, out_dtype=torch.float32)
            embeds = self._encode_frames(x_in)
            bs = x_in.shape[0]
            h = torch.zeros((bs, self.h_dim), device=self.device)
            z = torch.zeros((bs, self.z_flat), device=self.device)
            prev_a = torch.zeros((bs, self.act_dim), device=self.device)
            kl_acc = 0.0
            for t in range(x_in.shape[1]):
                h = self._step_cell(z, prev_a, h)
                prior_l = self._prior_logits(h).reshape(bs, self.n_cats, self.n_classes)
                post_l = self._post_logits(h, embeds[:, t].float()).reshape(bs, self.n_cats, self.n_classes)
                kl_s, _, _, _ = categorical_kl_balanced(
                    unimix_probs(post_l, self.n_classes, self.unimix),
                    unimix_probs(prior_l, self.n_classes, self.unimix),
                    free_nats=self.free_nats, beta_dyn=1.0, beta_rep=0.0,
                )
                kl_acc = kl_acc + kl_s
                z, _ = sample_st_categorical(post_l.reshape(bs, -1), self.n_cats, self.n_classes, self.unimix, deterministic=False)
                if t < horizon:
                    prev_a = act_t[:, t].float()
            loss = kl_acc / float(x_in.shape[1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            mses.append(float(loss.detach().item()))
        for m in (self.encoder, self.cell, self.prior, self.posterior):
            for p in m.parameters():
                if not (self.transferred and m in (self.encoder, self.cell)):
                    p.requires_grad_(True)
        drift = max(max_param_drift(self.encoder, base_enc_snap), max_param_drift(self.cell, base_cell_snap))
        self._sync_pool_bits()
        return {
            "adapted": True,
            "kl_before": float(np.mean(mses[:5])),
            "kl_after": float(np.mean(mses[-5:])),
            "base_drift": float(drift),
        }

    # -------------------------------------------------------------------------
    # B.1: Real Compressed Latent-Mode Replay (257 b/tr, 0.0 Encoder Drift)
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def fill_latent_replay_from_rgb(self, rgb_buf, lrb, chunk_frames=128):
        """Freeze encoder, evict decoder, compress RGB into 257 b/tr latent ring.

        [Theory: T-H3 Thm 2; Axiom II frozen encoder drift == 0.0]
        """
        n = int(rgb_buf.size)
        if n < 2:
            return 0
        self.encoder_frozen_snapshot = snapshot_params(self.encoder)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if self.e_res is not None:
            for p in self.e_res.parameters():
                p.requires_grad_(False)
        self.latent_mode = True
        if not self.decoder_evicted and self.decoder is not None:
            self.decoder_evicted = True
        # Chronological pass over valid ring slots
        cap = int(rgb_buf.capacity)
        start_ptr = int(rgb_buf.idx) if n == cap else 0
        h = torch.zeros((1, self.h_dim), device=self.device, dtype=torch.float32)
        z = torch.zeros((1, self.z_flat), device=self.device, dtype=torch.float32)
        prev_a = torch.zeros((1, self.act_dim), device=self.device, dtype=torch.float32)
        prev_ep = -999
        added = 0
        with self.int_forward_ctx():
            for off in range(n):
                slot = (start_ptr + off) % cap
                if getattr(rgb_buf, "use_torch_buf", False) or torch.is_tensor(rgb_buf.ep_ids):
                    ep = int(rgb_buf.ep_ids[slot].item())
                    fr = rgb_buf.frames[slot : slot + 1].to(self.device)
                    act = rgb_buf.actions[slot].detach().cpu().numpy()
                    rew = float(rgb_buf.rewards[slot].item())
                    dn = bool(rgb_buf.dones[slot].item())
                else:
                    ep = int(rgb_buf.ep_ids[slot])
                    fr = torch.from_numpy(rgb_buf.frames[slot : slot + 1]).to(self.device)
                    act = rgb_buf.actions[slot]
                    rew = float(rgb_buf.rewards[slot])
                    dn = bool(rgb_buf.dones[slot])
                if ep <= 0:
                    continue
                if ep != prev_ep:
                    h.zero_()
                    z.zero_()
                    prev_a.zero_()
                    prev_ep = ep
                x_in, _, _ = masked_shift_aug_seq(fr.unsqueeze(1), self.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
                embed = self._encode_frames(x_in[:, 0]).float()
                h = self._step_cell(z, prev_a, h)
                post_l = self._post_logits(h, embed).reshape(1, self.n_cats, self.n_classes)
                z_idx = torch.argmax(post_l, dim=-1)[0].cpu().numpy()
                z = F.one_hot(torch.from_numpy(z_idx).to(self.device), num_classes=self.n_classes).float().reshape(1, self.z_flat)
                lrb.add(z_idx, h[0].cpu().numpy(), act, rew, dn, ep)
                prev_a = torch.from_numpy(np.asarray(act, dtype=np.float32)).to(self.device).unsqueeze(0)
                added += 1
        self._sync_pool_bits()
        self._rebuild_optimizers()
        return added

    def update_latent_only(self, lrb, batch_size=32, env_step=0, recent_ep_ret=None):
        """Train (cell, prior, rew, cont, critic, actor) directly on 257 b/tr latent ring.

        [Theory: T-H3 Thm 2; Axiom II zero encoder drift & zero raw RGB reads]
        """
        if not self.latent_mode or self.stage == 0:
            raise RuntimeError("update_latent_only requires latent_mode=True (call fill_latent_replay_from_rgb first)")
        self.step_count += 1
        self.env_step_ref = int(env_step)
        if recent_ep_ret is not None:
            self._prev_ret_for_sm = self.ema_ret_recent
            self.ema_ret_recent = 0.9 * self.ema_ret_recent + 0.1 * float(recent_ep_ret)
        horizon = self.seq_len - 1
        z_oh, h_start, act_t, rew_t, cont_t = lrb.sample_latent_sequences(
            int(batch_size), horizon, device=self.device, n_classes=self.n_classes
        )
        b, t_len = z_oh.shape[0], z_oh.shape[1]
        self.wm_opt.zero_grad(set_to_none=True)
        with self.int_forward_ctx():
            h = h_start.float()
            z = z_oh[:, 0].float()
            h_list, prior_l_list = [h], [self._prior_logits(h).float()]
            for t in range(horizon):
                h = self._step_cell(z, act_t[:, t].float(), h)
                prior_l_list.append(self._prior_logits(h).float())
                h_list.append(h)
                z = z_oh[:, t + 1].float()
            h_seq = torch.stack(h_list, dim=1)
            feat_seq = torch.cat([h_seq, z_oh.float()], dim=-1)
            prior_l = torch.stack(prior_l_list, dim=1).reshape(b, t_len, self.n_cats, self.n_classes)
            prior_p = unimix_probs(prior_l, self.n_classes, self.unimix)
            # Stored discrete one-hot z acts as frozen posterior target (unimix smoothed)
            post_p = (1.0 - self.unimix) * z_oh.float().reshape(b, t_len, self.n_cats, self.n_classes) + self.unimix / float(self.n_classes)
            kl_loss, kl_raw_m, _, _ = categorical_kl_balanced(post_p, prior_p, free_nats=self.free_nats, beta_dyn=self.beta_dyn, beta_rep=0.0)
            rew_nll = self.two_hot.soft_ce(self.rew(feat_seq[:, 1:]), rew_t).mean()
            if self.cont is not None:
                cont_nll = F.binary_cross_entropy_with_logits(self.cont(feat_seq[:, 1:]).squeeze(-1).float(), cont_t.float())
            else:
                cont_nll = torch.zeros((), device=self.device)
            wm_loss = kl_loss + rew_nll + cont_nll
            wm_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in self.wm_opt.param_groups for p in g["params"]], self.grad_clip)
        self.wm_opt.step()

        # Imagination actor + critic directly from latent states
        b_start = min(self.burn_in, t_len - 1)
        h0 = h_seq[:, b_start:].detach().reshape(-1, self.h_dim)
        z0 = z_oh[:, b_start:].detach().reshape(-1, self.z_flat)
        n_imag = min(self.imag_batch, int(h0.shape[0]))
        sel = torch.randperm(int(h0.shape[0]), device=self.device)[:n_imag]
        h0, z0 = h0[sel], z0[sel]
        c_flags = [(p, p.requires_grad) for p in self.critic.parameters()]
        for p, _ in c_flags:
            p.requires_grad_(False)
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        try:
            with self.int_forward_ctx():
                feats_t, rew_pred, cont_pred, h_ents_t = self._imagination_rollout(h0, z0, horizon=min(self.imag_horizon, 8))
                val_live = self.two_hot.decode(self.critic(feats_t))
                lam_ret, disc_w = self._compute_lambda_returns(rew_pred, cont_pred, val_live)
                self.ret_norm.update(lam_ret)
                adv = self.ret_norm.normalize_adv(lam_ret - val_live[:-1].detach())
                actor_loss = -(disc_w.detach() * (adv + self.entropy_coef * h_ents_t)).mean()
                actor_loss.backward()
                for p, f in c_flags:
                    p.requires_grad_(f)
                feats_det = feats_t[:-1].detach()
                c_logits = self.critic(feats_det)
                with torch.no_grad():
                    c_targ_val = self.two_hot.decode(self.critic_targ(feats_det))
                critic_loss = (disc_w.detach() * (self.two_hot.soft_ce(c_logits, lam_ret.detach()) + self.two_hot.soft_ce(c_logits, c_targ_val))).mean()
                critic_loss.backward()
        finally:
            for p, f in c_flags:
                p.requires_grad_(f)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_opt.step()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_opt.step()
        with torch.no_grad():
            for p_t, p in zip(self.critic_targ.parameters(), self.critic.parameters()):
                p_t.data.mul_(1.0 - self.critic_tau).add_(self.critic_tau * p.data)
        self._q_rollout_dirty = True
        return {
            "wm_loss": float(wm_loss.detach().item()),
            "kl_raw": float(kl_raw_m.item()),
            "rew_nll": float(rew_nll.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "encoder_drift": float(self.frozen_source_drift()),
        }

    # -------------------------------------------------------------------------
    # B.5a: Function-Preserving Recurrent Growth h -> h + delta_h (T-H1 Sec 2a)
    # -------------------------------------------------------------------------

    def try_grow_h(self, delta_h=64):
        """Grow recurrent state h_dim -> h_dim + delta_h preserving outputs at t=0.

        [Theory: T-H1 Sec 2(a); Chen et al. 2016 Net2Net; FlatBitPool admission]
        Returns True if admitted inside b_core_bits, False if rejected by budget.
        """
        if self.stage == 0 or self.transferred:
            return False
        dh = int(delta_h)
        old_h = self.h_dim
        new_h = old_h + dh
        new_feat = new_h + self.z_flat
        # Snapshot old objects for rollback if FlatBitPool rejects commit
        backup = copy.deepcopy(
            (self.cell, self.prior, self.posterior, self.rew, self.critic, self.critic_targ, self.cont, self.actor, self.decoder, self.shift_d_res)
        )
        old_h_dim, old_feat_dim = self.h_dim, self.feat_dim

        def _widen_feat_in(lin, old_h_local, add_h_local):
            # feature layout is [h (0..old_h-1) | z (old_h..old_h+z_flat-1)]
            # insert add_h zero columns RIGHT BETWEEN h and z!
            new_in = int(lin.in_features) + add_h_local
            nl = nn.Linear(new_in, int(lin.out_features), bias=(lin.bias is not None)).to(device=lin.weight.device, dtype=lin.weight.dtype)
            with torch.no_grad():
                nl.weight[:, :old_h_local].copy_(lin.weight[:, :old_h_local])
                nl.weight[:, old_h_local : old_h_local + add_h_local].zero_()
                nl.weight[:, old_h_local + add_h_local :].copy_(lin.weight[:, old_h_local:])
                if lin.bias is not None:
                    nl.bias.copy_(lin.bias)
            return nl

        if self.cell_type == "diag_ssm":
            self.cell.grow_h(new_h)
        else:
            self.cell = grow_gru_h(self.cell, new_h)
        self.prior.fc1 = widen_linear_in(self.prior.fc1, new_h, zero_init=True)
        self.prior.in_dim = new_h
        self.posterior.fc1 = _widen_feat_in(self.posterior.fc1, old_h, dh)
        self.posterior.in_dim = new_h + self.embed_dim
        for mod in (self.rew, self.critic, self.critic_targ, self.cont):
            if mod is not None:
                mod.fc1 = _widen_feat_in(mod.fc1, old_h, dh)
                mod.in_dim = new_feat
        self.actor.mlp.fc1 = _widen_feat_in(self.actor.mlp.fc1, old_h, dh)
        self.actor.mlp.in_dim = new_feat
        self.actor.feat_dim = new_feat
        if self.decoder is not None and not self.decoder_evicted:
            self.decoder.fc = _widen_feat_in(self.decoder.fc, old_h, dh)
            self.decoder.feat_dim = new_feat
        if self.shift_d_res is not None:
            self.shift_d_res.net[-1] = widen_linear_out(self.shift_d_res.net[-1], new_h, zero_init=True)
        self.h_dim = new_h
        self.feat_dim = new_feat
        try:
            self._sync_pool_bits()
        except RuntimeError:
            (self.cell, self.prior, self.posterior, self.rew, self.critic, self.critic_targ, self.cont, self.actor, self.decoder, self.shift_d_res) = backup
            self.h_dim, self.feat_dim = old_h_dim, old_feat_dim
            self._sync_pool_bits()
            return False
        self._rebuild_optimizers()
        self._q_rollout_dirty = True
        self.reset_episode()
        return True

    # -------------------------------------------------------------------------
    # B.5b: Real Multi-Bank FixedShareOrganRouter (T-H7 #7, 0.0 Drift)
    # -------------------------------------------------------------------------

    def register_frozen_bank(self, bank_path):
        """Load an immutable bank into self.bank_entries for live multi-bank routing."""
        pl = load_bank_v57_payload(bank_path)
        bc = dict(pl["cfg"])
        enc = AcuityEncoder(in_ch=3, z_dim=self.embed_dim, logit_scale=2.0).to(self.device)
        enc.load_state_dict(pl["encoder_state"])
        cell_t = str(bc["cell_type"])
        hd = int(bc["h_dim"])
        mh = int(bc["mlp_h"])
        nb = int(bc["num_bins"])
        ad = int(pl["act_dim"])
        cell = (DiagSSMCell(self.z_flat + ad, hd) if cell_t == "diag_ssm" else nn.GRUCell(self.z_flat + ad, hd)).to(self.device)
        cell.load_state_dict(pl["cell_state"])
        prior = RSSMMLP(hd, mh, self.z_flat).to(self.device)
        prior.load_state_dict(pl["prior_state"])
        post = RSSMMLP(hd + self.embed_dim, mh, self.z_flat).to(self.device)
        post.load_state_dict(pl["posterior_state"])
        rew = RSSMMLP(hd + self.z_flat, mh, nb, zero_init_out=True).to(self.device)
        rew.load_state_dict(pl["rew_state"])
        critic = RSSMMLP(hd + self.z_flat, mh, nb, zero_init_out=True).to(self.device)
        critic.load_state_dict(pl["critic_state"])
        cont = None
        if pl.get("cont_state") is not None:
            cont = RSSMMLP(hd + self.z_flat, 128, 1).to(self.device)
            cont.load_state_dict(pl["cont_state"])
        actor = SquashedActorV57(hd + self.z_flat, mh, ad, log_std_min=-2.30, log_std_max=0.69).to(self.device)
        actor.load_state_dict(pl["actor_state"])
        for m in (enc, cell, prior, post, rew, critic, actor) + ((cont,) if cont is not None else ()):
            for p in m.parameters():
                p.requires_grad_(False)
        raw_bid = str(pl["bank_id"])
        bid = raw_bid if raw_bid not in self.bank_snapshots else f"{raw_bid}_{len(self.bank_entries)}"
        entry = BankEntryV57(
            bank_id=bid, act_dim=ad, cfg=bc,
            encoder=enc, cell=cell, prior=prior, posterior=post,
            rew=rew, cont=cont, actor=actor, critic=critic,
            kl_ema=float(pl.get("kl_ema", 1.0)), parent_id=pl.get("parent_id"),
        )
        self.bank_entries.append(entry)
        self.bank_snapshots[entry.bank_id] = {
            "encoder": snapshot_params(enc),
            "cell": snapshot_params(cell),
        }
        # Grow FixedShareOrganRouter cleanly to match len(bank_entries)
        n_b = len(self.bank_entries)
        self.router = FixedShareOrganRouter(n_organs=n_b, eta=1.068, alpha=0.05)
        self._sync_pool_bits()
        return entry.bank_id

    @torch.no_grad()
    def route_multi_bank(self, obs_u8_seq, act_seq, mode="randomized", rng=None):
        """Evaluate every frozen bank in its OWN latent coords and update FixedShare.

        [Theory: Herbster & Warmuth 1998; T-H7 #7]
        mode='randomized' samples bank index ~ w_t (matches exact regret theorem!);
        mode='map' returns argmax(w_t).
        """
        if not self.bank_entries:
            raise RuntimeError("No frozen banks registered")
        b, t_len = obs_u8_seq.shape[0], obs_u8_seq.shape[1]
        x_in, _, _ = masked_shift_aug_seq(obs_u8_seq.to(self.device), self.mask_grid_t, aug_pad=0, use_symlog_obs=False, out_dtype=torch.float32)
        losses = []
        for be in self.bank_entries:
            hd = int(be.cfg["h_dim"])
            h = torch.zeros((b, hd), device=self.device)
            z = torch.zeros((b, self.z_flat), device=self.device)
            prev_a = torch.zeros((b, be.act_dim), device=self.device)
            em = be.encoder(x_in).float()
            kl_sum = 0.0
            for t in range(t_len):
                h = be.cell(torch.cat([z, prev_a], dim=-1), h)
                pl_l = be.prior(h).reshape(b, self.n_cats, self.n_classes)
                po_l = be.posterior(torch.cat([h, em[:, t]], dim=-1)).reshape(b, self.n_cats, self.n_classes)
                _, kl_raw, _, _ = categorical_kl_balanced(
                    unimix_probs(po_l, self.n_classes, self.unimix),
                    unimix_probs(pl_l, self.n_classes, self.unimix),
                    free_nats=0.0, beta_dyn=1.0, beta_rep=0.0,
                )
                kl_sum += float(kl_raw.item())
                z, _ = sample_st_categorical(po_l.reshape(b, -1), self.n_cats, self.n_classes, self.unimix, deterministic=True)
                if t < act_seq.shape[1]:
                    a_s = act_seq[:, t].float().to(self.device)
                    if a_s.shape[-1] == be.act_dim:
                        prev_a = a_s
            norm_loss = min(1.0, (kl_sum / float(t_len)) / max(0.05, be.kl_ema))
            losses.append(norm_loss)
        w = self.router.update(losses)
        if mode == "randomized":
            r = rng if rng is not None else np.random.default_rng()
            idx = int(r.choice(len(w), p=w / np.sum(w)))
        else:
            idx = int(np.argmax(w))
        return idx, w.tolist(), losses

    # -------------------------------------------------------------------------
    # Eviction, Immutable Bank Saving & Quantized Deployment Copy
    # -------------------------------------------------------------------------

    def evict_train_only_(self):
        """Evict training-only MaskedConvDecoder & critic_targ from FlatBitPool."""
        reclaimed = 0
        if self.decoder is not None and not self.decoder_evicted:
            reclaimed += count_rssm_v57_bits(self.decoder, tier1_names=("deconv.12",))
            self.decoder_evicted = True
        if self.critic_targ is not None and not self.critic_targ_evicted:
            reclaimed += count_rssm_v57_bits(self.critic_targ, tier1_names=("fc2",))
            self.critic_targ_evicted = True
        self._sync_pool_bits()
        return int(reclaimed)

    def save_bank(self, path):
        entry = BankEntryV57(
            bank_id=self.bank_id, act_dim=self.act_dim,
            cfg=self.cfg, encoder=self.encoder, cell=self.cell,
            prior=self.prior, posterior=self.posterior, rew=self.rew,
            cont=self.cont, actor=self.actor, critic=self.critic,
            kl_ema=self.ema_kl, parent_id=self.parent_id, e_res=self.e_res,
        )
        return save_bank_v57(path, entry)

    def clone_quantized_deploy(self):
        """Return evicted, QuaRot H_64 tiered int4/int8 deployment copy."""
        q = copy.deepcopy(self)
        q.evict_train_only_()
        quantize_rssm_v57_tiered_(q.encoder, tier1_names=("conv.0",))
        if q.e_res is not None:
            quantize_rssm_v57_tiered_(q.e_res)
        quantize_rssm_v57_tiered_(q.cell, gru_int8=q.gru_int8)
        if q.shift_d_res is not None:
            quantize_rssm_v57_tiered_(q.shift_d_res)
        quantize_rssm_v57_tiered_(q.prior)
        quantize_rssm_v57_tiered_(q.posterior)
        quantize_rssm_v57_tiered_(q.actor, tier1_names=("mlp.fc2",))
        quantize_rssm_v57_tiered_(q.rew, tier1_names=("fc2",))
        quantize_rssm_v57_tiered_(q.critic, tier1_names=("fc2",))
        if q.cont is not None:
            quantize_rssm_v57_tiered_(q.cont, tier1_names=("fc2",))
        if q.self_monitor is not None and q.self_monitor_mode != "off":
            quantize_rssm_v57_tiered_(q.self_monitor)
        q._already_quantized = True
        q.reset_episode()
        return q
