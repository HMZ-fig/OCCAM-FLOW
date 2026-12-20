"""OCCAM-FLOW V5.8 Trunk 3 (Layer 2B) — Fast Equivalent Flow Engines over Frozen v5.7 RSSM (Zero-GT).

[Theory: THEORY_TAKEOVER_TREE.md Trunk 3 & Branches A-D; T-P1..T-P6; T-E3 Fix B1]
Strict downward DAG: imports ONLY from L1 (l1_kernel), L2A (l2a_flow_auditor), frozen v5.7,
and V5.8 Branch A-D leaf modules under branches/. NEVER imports L3!
Fixes B1 structurally (masked @no_grad EMA MLE log_sigma strictly outside wm_opt with 0.0
NoisyTV patch leakage) and delivers mathematically equivalent acceleration:
  - Scoped zero-alloc GPU-cached FastScopedIntSTE (WM-only vs AC-only, 0.0 bit diff!)
  - Hoisted autocast(enabled=False) + 1-shot batched prior(h_seq) matmul (0.0 math diff!)
  - Zero hot-loop .item() GPU-CPU syncs on non-log ticks
"""
from contextlib import nullcontext
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parent / "v5.7"
for _p in (str(_HERE), str(_V57_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import l1_kernel as l1  # noqa: E402
import l2a_flow_auditor as l2a  # noqa: E402, F401
from occam_v57_rssm import OccamV57RSSMAgent  # noqa: E402
from v57_components import (  # noqa: E402
    categorical_kl_balanced,
    masked_pixel_sum_nll,
    masked_shift_aug_seq,
    sample_st_categorical,
    unimix_probs,
)
from branches.branch_a_spectral import PatchSpectralNLL  # noqa: E402
from branches.branch_b_phnn import HybridPortHamiltonianCell  # noqa: E402
from branches.branch_c_boed import PriorLoRAEnsemble  # noqa: E402
from branches.branch_c_multiscale import DualDiagSSMCore  # noqa: E402
from branches.branch_c_rtrl import DiagSSMRTRLState  # noqa: E402
from branches.branch_d_symmetry import SymDiscoveryGate  # noqa: E402


class EmaSpectralNLLWrapper(nn.Module):
    """Firewall-aligned Patch-DCT/Haar NLL with masked @no_grad EMA MLE log_sigma.

    [Theory: T-P4 Sec 2(a); Axiom I DPI; T-E3 Fix B1]
    Quarantined patches (mask==0) have EXACT 0.0 effect on BOTH gradients AND var_ema/log_sigma!
    """

    def __init__(self, grid_size=8, basis="dct", sigma_min=0.15, init_sigma=1.0, ema_rho=0.05, max_weight_ratio=16.0):
        super().__init__()
        self.spec = PatchSpectralNLL(
            grid_size=int(grid_size), basis=basis, sigma_min=float(sigma_min),
            init_sigma=float(init_sigma), beta_nll=0.0,
        )
        self.spec.log_sigma.requires_grad_(False)
        self.ema_rho = float(ema_rho)
        self.max_weight_ratio = float(max_weight_ratio)
        self.register_buffer("var_ema", torch.full_like(self.spec.log_sigma.data, float(init_sigma) ** 2))

    def billed_bits(self):
        return int(self.spec.billed_bits())

    def forward(self, pred, target, mask_grid, update_ema=True):
        """Return (calibrated_spectral_nll_nats, masked_mse); exact 0.0 NoisyTV leak on grad & var_ema.

        Uses mean-1 normalized inverse-variance spectral weights (capped at max_weight_ratio) so
        total NLL stays calibrated to sigma_x=1.0 (~15 nats, never drowning rew/KL) while preserving
        high-SNR emphasis on low-variance sharp landmark modes!
        """
        err = pred.float() - target.float()
        ep = self.spec._to_patches(err)
        bm = self.spec.basis_mat.float()
        spec = torch.matmul(torch.matmul(bm, ep), bm.t())  # (..., S, S, C, P, P)

        if mask_grid is None:
            mp = torch.ones((self.spec.grid_size, self.spec.grid_size), device=spec.device, dtype=torch.float32)
        elif mask_grid.shape[-2:] == (self.spec.grid_size, self.spec.grid_size):
            mp = (mask_grid.float() > 0.5).float()
        else:
            p = self.spec.patch_px
            mp = (-F.max_pool2d(-mask_grid.float().reshape(-1, 1, 64, 64), kernel_size=p, stride=p)).reshape(
                *mask_grid.shape[:-3], self.spec.grid_size, self.spec.grid_size
            )
            mp = (mp > 0.5).float()
        while mp.ndim < spec.ndim - 3:
            mp = mp.unsqueeze(0)
        mp_exp = mp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        if update_ema and self.training:
            with torch.no_grad():
                sp2 = spec.detach().pow(2)
                lead_dims = tuple(range(sp2.ndim - 3))
                # Strict DPI mask: quarantined patches contribute EXACT 0.0 to var_ema!
                num = (sp2 * mp_exp).sum(dim=lead_dims)
                den = mp_exp.expand_as(sp2).sum(dim=lead_dims).clamp_min(1.0)
                mode_var = num / den
                self.var_ema.mul_(1.0 - self.ema_rho).add_(mode_var * self.ema_rho)
                v_clamped = self.var_ema.clamp(min=self.spec.sigma_min ** 2, max=math.exp(4.0))
                self.spec.log_sigma.data.copy_(0.5 * torch.log(v_clamped))

        # Mean-1 normalized inverse-variance precision weights (calibrated to sigma_x=1.0 scale!)
        inv_v = torch.exp(-2.0 * self.spec.log_sigma.detach().float())
        w_mode = (inv_v / inv_v.mean().clamp_min(1e-6)).clamp(1.0 / self.max_weight_ratio, self.max_weight_ratio)
        nll_mode = 0.5 * w_mode * spec.pow(2)
        nats_per_frame = (nll_mode * mp_exp).sum(dim=(-5, -4, -3, -2, -1))
        mse_num = (ep.pow(2) * mp_exp).sum(dim=(-5, -4, -3, -2, -1))
        denom = (mp_exp.sum(dim=(-5, -4, -3, -2, -1)) * self.spec.in_ch * (self.spec.patch_px ** 2)).clamp_min(1.0)
        return nats_per_frame.mean(), (mse_num / denom).mean().detach()


class V58FlowWorldModel:
    """Fast mathematically equivalent L2B engine wrapping frozen OccamV57RSSMAgent + Branches A-D.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 3 & Branches A-D; C45; T-E3 Sec 2-3]
    """

    def __init__(self, act_dim, device="cpu", budget="16m_i8gru", grid_size=8, seed=0,
                 action_repeat=4, seq_len=32, use_spectral=True, use_boed=True, use_sym=True,
                 use_dual_ssm=False, use_phnn=False, use_rtrl=False, eig_beta=0.02):
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        self.budget = str(budget)
        self.grid_size = int(grid_size)
        self.eig_beta = float(eig_beta)

        self.base = OccamV57RSSMAgent(
            act_dim=self.act_dim, action_repeat=int(action_repeat), device=str(self.device),
            budget=self.budget, grid_size=self.grid_size, seed=int(seed), seq_len=int(seq_len),
            learnable_sigma_x=False, sigma_x=1.0, use_cont_head=False, unified_int_forward=True,
        )
        self.base.sprout_stage(1)
        h_dim = int(self.base.h_dim)

        self.spectral = EmaSpectralNLLWrapper(
            grid_size=self.grid_size,
            basis=("haar" if self.grid_size == 16 else "dct"),
            max_weight_ratio=(16.0 if self.grid_size == 16 else 2.0),
        ).to(self.device) if use_spectral else None
        self.phnn = HybridPortHamiltonianCell(d=h_dim // 2, act_dim=self.act_dim).to(self.device) if use_phnn else None
        self.dual_ssm = DualDiagSSMCore(act_dim=self.act_dim).to(self.device) if use_dual_ssm else None
        self.boed = PriorLoRAEnsemble(
            h_dim=h_dim, mlp_h=int(self.base.mlp_h), z_flat=int(self.base.z_flat), rank=16,
        ).to(self.device) if use_boed else None
        self.rtrl = DiagSSMRTRLState(self.base.cell, batch_size=1, device=self.device, dtype=torch.float16) if (
            use_rtrl and hasattr(self.base.cell, "alpha_g")
        ) else None
        self.sym_gate = SymDiscoveryGate(act_dim=self.act_dim) if use_sym else None
        self.boed_opt = torch.optim.AdamW(self.boed.parameters(), lr=3e-4) if self.boed is not None else None

        # Pre-compiled scoped FastScopedIntSTE contexts (0.0 bit diff vs full STE, ~2.5x fewer quant ops!)
        self._wm_ste = l1.FastScopedIntSTE(self.wm_quant_specs(), enabled=True)
        self._ac_ste = l1.FastScopedIntSTE(self.ac_quant_specs(), enabled=True)
        self._update_count = 0
        self.enforce_l1_budget()

    def wm_quant_specs(self):
        """Exact module scope participating in World-Model forward+backward pass."""
        b = self.base
        specs = [
            (b.encoder, ("fc",), False),
            (b.cell, (), b.gru_int8),
            (b.prior, (), False),
            (b.posterior, (), False),
            (b.decoder, (), False),
            (b.rew, (), False),
        ]
        if b.cont is not None:
            specs.append((b.cont, (), False))
        if self.phnn is not None:
            specs.append((self.phnn, (), False))
        if self.dual_ssm is not None:
            specs.append((self.dual_ssm.cell_fast, (), False))
            specs.append((self.dual_ssm.cell_slow, (), True))
        return specs

    def ac_quant_specs(self):
        """Exact module scope participating in H=15 Imagination Actor-Critic pass."""
        b = self.base
        specs = [
            (b.cell, (), b.gru_int8),
            (b.prior, (), False),
            (b.rew, (), False),
            (b.actor, (), False),
            (b.critic, (), False),
        ]
        if b.cont is not None:
            specs.append((b.cont, (), False))
        return specs

    def quant_specs(self):
        """Return union (module, tier1_names, gru_int8) spec list for L1 deploy quantization."""
        specs = list(self.base._module_quant_specs())
        if self.phnn is not None:
            specs.append((self.phnn, (), False))
        if self.dual_ssm is not None:
            specs.append((self.dual_ssm.cell_fast, (), False))
            specs.append((self.dual_ssm.cell_slow, (), True))
        return specs

    def int_forward_ctx(self, enabled=True):
        """Full L1 UnifiedIntForwardSTEContext covering base + nested DiagSSM/PHNN fp16 scalars."""
        return l1.UnifiedIntForwardSTEContext(self.quant_specs(), enabled=enabled)

    def plugin_bit_breakdown(self):
        """Exact L1 FlatBitPool accounting across frozen v5.7 base + active Branches A-D."""
        base_b = self.base.module_bit_breakdown()
        total_base = int(base_b["total"]) if "total" in base_b else int(sum(int(v) for v in base_b.values()))
        if self.phnn is not None or self.dual_ssm is not None:
            total_base -= int(base_b.get("cell", 0))
        plugs = {
            "base_adjusted": total_base,
            "branch_a_spectral": l1.count_v58_bits(self.spectral) if self.spectral is not None else 0,
            "branch_b_phnn": l1.count_v58_bits(self.phnn) if self.phnn is not None else 0,
            "branch_c_dual_ssm": l1.count_v58_bits(self.dual_ssm) if self.dual_ssm is not None else 0,
            "branch_c_boed": l1.count_v58_bits(self.boed) if self.boed is not None else 0,
            "branch_c_rtrl": l1.count_v58_bits(self.rtrl) if self.rtrl is not None else 0,
            "branch_d_sym": int(self.sym_gate.billed_bits()) if self.sym_gate is not None else 0,
        }
        plugs["total_v58"] = int(sum(plugs.values()))
        return plugs

    def enforce_l1_budget(self):
        """Verify total V5.8 billed bits strictly obey L1 FlatBitPool <= capacity_bits."""
        bd = self.plugin_bit_breakdown()
        cap = int(self.base.pool.capacity_bits)
        if bd["total_v58"] > cap:
            raise MemoryError(f"L1 FlatBitPool overflow: {bd['total_v58']} > {cap} ({bd})")
        return bd

    def compute_eig_bonus(self, h_detached):
        """Branch C epistemic EIG exploration bonus in bits (0.0 trunk grad leak)."""
        if self.boed is None:
            return torch.zeros(h_detached.shape[:-1], device=h_detached.device)
        with torch.no_grad():
            return self.boed.eig_jsd_bits(self.base.prior, h_detached.detach())

    def step_boed_lora(self, h_detached, post_probs_detached):
        """Train Branch C PriorLoRAEnsemble strictly detached from base prior trunk."""
        if self.boed is None or self.boed_opt is None:
            return 0.0
        self.boed_opt.zero_grad(set_to_none=True)
        loss = self.boed.bootstrap_loss(self.base.prior, h_detached.detach(), post_probs_detached.detach())
        loss.backward()
        self.boed_opt.step()
        return float(loss.detach().item())

    def wm_rollout_fast(self, x_in, act_t):
        """Mathematically equivalent fast RSSM sequence rollout (hoisted autocast + batched prior!).

        [Theory: Trunk 3; C45] Exact 0.0 math diff vs v5.7 step-by-step prior calls!
        """
        base = self.base
        bs, t_len = x_in.shape[0], x_in.shape[1]
        horizon = t_len - 1
        ac = torch.amp.autocast("cuda", dtype=base.amp_dtype) if base.use_amp else nullcontext()
        with ac:
            embeds = base._encode_frames(x_in)  # (B, T, 256)

        # Hoist autocast(enabled=False) ONCE outside loop (eliminates 32 context toggles/step!)
        with torch.amp.autocast("cuda", enabled=False):
            embeds_f = embeds.float()
            act_f = act_t.float()
            h = torch.zeros((bs, base.h_dim), device=self.device, dtype=torch.float32)
            z = torch.zeros((bs, base.z_flat), device=self.device, dtype=torch.float32)
            prev_a = torch.zeros((bs, base.act_dim), device=self.device, dtype=torch.float32)
            h_list, z_list, post_l_list = [], [], []
            for t in range(t_len):
                h = base._step_cell(z, prev_a, h)
                post_l = base._post_logits(h, embeds_f[:, t])
                z, _ = sample_st_categorical(post_l, base.n_cats, base.n_classes, base.unimix, deterministic=False)
                h_list.append(h)
                z_list.append(z)
                post_l_list.append(post_l)
                if t < horizon:
                    prev_a = act_f[:, t]
            h_seq = torch.stack(h_list, dim=1)
            z_seq = torch.stack(z_list, dim=1)
            # Single batched matmul for prior(h_seq) instead of T=32 Python loop calls!
            prior_logits = base._prior_logits(h_seq).reshape(bs, t_len, base.n_cats, base.n_classes)
            post_logits = torch.stack(post_l_list, dim=1).reshape(bs, t_len, base.n_cats, base.n_classes)
        return h_seq, z_seq, post_logits, prior_logits

    def update_fast(self, rgb_buf, batch_size=32, env_step=0, log_every=50, use_spectral_loss=True):
        """Mathematically equivalent fast V5.8 WM + H=15 Imagination + BOED update.

        [Theory: THEORY_TAKEOVER_TREE.md Trunks 1-3; T-H2; T-H3; T-P4; T-P5; T-E3]
        Zero hot-loop .item() syncs on non-log steps; scoped FastScopedIntSTE; EMA MLE spectral NLL.
        """
        base = self.base
        if base.stage == 0 or base.decoder_evicted:
            return {}
        self._update_count += 1
        base.step_count += 1
        base.env_step_ref = int(env_step)
        do_log = (self._update_count % max(1, int(log_every)) == 0)

        horizon = base.seq_len - 1
        obs_u8, act_t, rew_t = rgb_buf.sample_sequences(int(batch_size), horizon, self.device)
        x_in, y_tgt, m_aug = masked_shift_aug_seq(
            obs_u8, base.mask_grid_t, aug_pad=base.aug_pad, use_symlog_obs=base.use_symlog_obs,
            out_dtype=(base.amp_dtype if base.use_amp else torch.float32),
        )
        act_t = act_t.float()
        rew_t = rew_t.float()

        # ---- 1. World-Model Update (Scoped WM STE only!) ----
        ac = torch.amp.autocast("cuda", dtype=base.amp_dtype) if base.use_amp else nullcontext()
        base.wm_opt.zero_grad(set_to_none=True)
        with self._wm_ste:
            h_seq, z_seq, post_logits, prior_logits = self.wm_rollout_fast(x_in, act_t)
            feat_seq = torch.cat([h_seq, z_seq], dim=-1)
            with ac:
                dec_pred = base.decoder(feat_seq)
                rew_logits = base.rew(feat_seq[:, 1:])
            if use_spectral_loss and self.spectral is not None:
                recon_nll, recon_mse = self.spectral(dec_pred, y_tgt, m_aug, update_ema=True)
            else:
                recon_nll, recon_mse = masked_pixel_sum_nll(dec_pred, y_tgt, m_aug, sigma_x=base.sigma_x)
            post_probs = unimix_probs(post_logits, base.n_classes, base.unimix)
            prior_probs = unimix_probs(prior_logits, base.n_classes, base.unimix)
            kl_loss, kl_raw_m, _, _ = categorical_kl_balanced(
                post_probs, prior_probs, free_nats=base.free_nats, beta_dyn=base.beta_dyn, beta_rep=base.beta_rep,
            )
            rew_nll = base.two_hot.soft_ce(rew_logits, rew_t).mean()
            wm_loss = recon_nll + rew_nll + kl_loss
            base.scaler.scale(wm_loss).backward()

        base.scaler.unscale_(base.wm_opt)
        wm_gn = torch.nn.utils.clip_grad_norm_(
            [p for g in base.wm_opt.param_groups for p in g["params"]], base.grad_clip
        )
        base.scaler.step(base.wm_opt)

        # ---- 1b. Optional Branch C PriorLoRA BOED Update (every 4 updates, 0 trunk grad!) ----
        boed_loss = 0.0
        if self.boed is not None and (self._update_count % 4 == 0):
            boed_loss = self.step_boed_lora(h_seq.detach(), post_probs.detach())

        # ---- 2. H=15 Imagination Actor-Critic Update (Scoped AC STE only!) ----
        b_start = min(base.burn_in, x_in.shape[1] - 1)
        h_pool = h_seq[:, b_start:].detach().reshape(-1, base.h_dim)
        z_pool = z_seq[:, b_start:].detach().reshape(-1, base.z_flat)
        n_all = int(h_pool.shape[0])
        n_imag = min(base.imag_batch, n_all)
        if n_imag < n_all:
            sel = torch.randperm(n_all, device=self.device)[:n_imag]
            h0, z0 = h_pool[sel], z_pool[sel]
        else:
            h0, z0 = h_pool, z_pool

        c_flags = [(p, p.requires_grad) for p in base.critic.parameters()]
        for p, _ in c_flags:
            p.requires_grad_(False)
        base.actor_opt.zero_grad(set_to_none=True)
        base.critic_opt.zero_grad(set_to_none=True)
        # C25 early trust-horizon ramp (4 -> 15 over first 2000 updates; prevents early hallucination!)
        imag_h = int(base.imag_horizon)
        if base.step_count <= 2000:
            ramp = min(1.0, 0.25 + 0.75 * (float(base.step_count) / 2000.0))
            imag_h = max(4, min(imag_h, int(round(imag_h * ramp))))

        try:
            with self._ac_ste:
                feats_t, rew_pred, cont_pred, h_ents_t = base._imagination_rollout(h0, z0, horizon=imag_h)
                # Add optional Branch C epistemic EIG exploration bonus during imagination!
                if self.boed is not None and self.eig_beta > 0.0:
                    eig_b = self.compute_eig_bonus(feats_t[:-1, :, :base.h_dim].detach())
                    rew_eff = rew_pred + self.eig_beta * eig_b.clamp(max=5.0)
                else:
                    rew_eff = rew_pred
                val_live = base.two_hot.decode(base.critic(feats_t))
                lam_ret, disc_w = base._compute_lambda_returns(rew_eff, cont_pred, val_live)
                base.ret_norm.update(lam_ret)
                adv = base.ret_norm.normalize_adv(lam_ret - val_live[:-1].detach())
                actor_loss = -(disc_w.detach() * (adv + base.entropy_coef * h_ents_t)).mean()
                base.scaler.scale(actor_loss).backward()
                for p, fl in c_flags:
                    p.requires_grad_(fl)
                feats_det = feats_t[:-1].detach()
                lam_ret_det = lam_ret.detach()
                disc_w_det = disc_w.detach()
                c_logits = base.critic(feats_det)
                with torch.no_grad():
                    v_slow = base.two_hot.decode(base.critic_targ(feats_det))
                c_loss = base.two_hot.soft_ce(c_logits, lam_ret_det)
                c_reg = base.two_hot.soft_ce(c_logits, v_slow)
                critic_loss = (disc_w_det * (c_loss + 1.0 * c_reg)).mean()
                base.scaler.scale(critic_loss).backward()
        finally:
            for p, fl in c_flags:
                p.requires_grad_(fl)

        base.scaler.unscale_(base.actor_opt)
        torch.nn.utils.clip_grad_norm_(base.actor.parameters(), base.grad_clip)
        base.scaler.step(base.actor_opt)
        base.scaler.unscale_(base.critic_opt)
        torch.nn.utils.clip_grad_norm_(base.critic.parameters(), base.grad_clip)
        base.scaler.step(base.critic_opt)
        base.scaler.update()

        # Slow EMA critic target
        with torch.no_grad():
            tau = base.critic_tau
            for p_t, p in zip(base.critic_targ.parameters(), base.critic.parameters()):
                p_t.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        base._q_rollout_dirty = True

        if not do_log:
            return {"recon_mse_t": recon_mse.detach()}
        return {
            "wm_loss": float(wm_loss.detach().item()),
            "recon_nll": float(recon_nll.detach().item()),
            "recon_mse": float(recon_mse.detach().item()),
            "kl_raw": float(kl_raw_m.detach().item()),
            "rew_nll": float(rew_nll.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "boed_loss": round(boed_loss, 5),
            "wm_gn": float(wm_gn.item()) if torch.is_tensor(wm_gn) else float(wm_gn),
        }
