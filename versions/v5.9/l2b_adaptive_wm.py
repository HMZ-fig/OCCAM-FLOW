"""OCCAM-FLOW v5.9 Trunk 3 (Layer 2B) — L2A-Gated Adaptive Fast World Model (Zero-GT).

[Theory: theory_tree/03_world_models_and_compression/ + THEORY_TAKEOVER_TREE.md Trunk 3;
 C25 trust-horizon; C45 unified int forward; T-P1..T-P5; v5.8 cheetah empirical fix]
Strict downward DAG: imports ONLY from v5.9 L1/L2A and frozen v5.8 L2B/branches (NEVER L3!).
Key upgrades over v5.8:
  - Consumes immutable L2A BranchGateDecision to dynamically gate Branch A spectral_weight_cap
    (1.5 smooth vs 16.0 sharp sparse landmark) & Branch C eig_beta (0.005 dense vs 0.05 sparse)!
  - Optional Branch D zero-weight D_4 equivariant pixel+action augmentation ONLY when
    SymDiscoveryGate certifies an exact symmetry (e.g. cartpole hflip; auto-refuses cheetah!).
  - Full C25 early trust-horizon ramp (4 -> 15) + zero-lag MultiLaneUint8ReplayBuffer updates!
"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_VERSIONS = _HERE.parent
for _p in (str(_HERE), str(_VERSIONS / "v5.8"), str(_VERSIONS / "v5.7"), str(_VERSIONS / "v5.4"), str(_VERSIONS / "v5.3")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import l1_multilane_kernel as l1  # noqa: E402
from l2a_diagnostic_router import BranchGateDecision  # noqa: E402
from l2b_flow_engines import EmaSpectralNLLWrapper, V58FlowWorldModel  # noqa: E402
from branches.branch_d_symmetry import apply_d4_pixel  # noqa: E402


class V59AdaptiveWorldModel(V58FlowWorldModel):
    """Incremental v5.9 L2B engine extending frozen v5.8 with L2A-gated branches & D_4 sym aug.

    [Theory: THEORY_TAKEOVER_TREE.md Trunk 3 & Branches A-D; T-P1; T-P4; T-E3]
    """

    def __init__(self, act_dim, device="cpu", budget="16m_i8gru", grid_size=8, seed=0,
                 action_repeat=4, seq_len=32, use_spectral=True, use_boed=True, use_sym=True,
                 use_dual_ssm=False, use_phnn=False, use_rtrl=False, eig_beta=0.005):
        self.shift_organ = None
        super().__init__(
            act_dim=act_dim, device=device, budget=budget, grid_size=grid_size, seed=seed,
            action_repeat=action_repeat, seq_len=seq_len, use_spectral=use_spectral,
            use_boed=use_boed, use_sym=use_sym, use_dual_ssm=use_dual_ssm,
            use_phnn=use_phnn, use_rtrl=use_rtrl, eig_beta=eig_beta,
        )
        self.active_gate = None
        self.certified_d4_ops = {}  # name -> action sign/matrix tensor (certified by SymDiscoveryGate)
        self._orig_step_cell = self.base._step_cell
        self._ema_kl_live = None
        self.last_imag_h = int(self.base.imag_horizon)

    def attach_shift_organ(self, organ):
        """Attach a zero-initialized ResidualRSSMShift into live _step_cell + STE + FlatBitPool.

        [Theory: Axiom III; C29 zero-drift frozen base; T-E2 zero-init homotopy]
        Guarantees: (1) exact <= capacity_bits budget check, (2) 0.0 output jump at attachment
        when organ's output layer is zero-initialized, (3) live execution in WM rollout & H-step
        imagination while keeping base cell parameters frozen (0.0 base drift).
        """
        s_bits = l1.count_v58_bits(organ)
        bd = self.plugin_bit_breakdown()
        prev_bits = l1.count_v58_bits(self.shift_organ) if self.shift_organ is not None else 0
        if bd["total_v58"] - prev_bits + s_bits > int(self.base.pool.capacity_bits):
            raise MemoryError(
                f"Shift organ overflow: {bd['total_v58'] - prev_bits} + {s_bits} > {self.base.pool.capacity_bits}"
            )
        self.shift_organ = organ.to(self.device)
        orig_step = self._orig_step_cell
        wm_ref = self

        def _shifted_step_cell(z_prev, act_prev, h_prev):
            h_base = orig_step(z_prev, act_prev, h_prev)
            if wm_ref.shift_organ is None:
                return h_base
            dh = wm_ref.shift_organ(torch.cat([h_base, z_prev], dim=-1), act_prev)
            return h_base + dh

        self.base._step_cell = _shifted_step_cell
        # Rebuild scoped STE contexts so shift_organ is quantized identically in train & deploy!
        self._wm_ste = l1.FastScopedIntSTE(self.wm_quant_specs(), enabled=True)
        self._ac_ste = l1.FastScopedIntSTE(self.ac_quant_specs(), enabled=True)
        self.base._q_rollout_dirty = True
        return int(s_bits)

    def wm_quant_specs(self):
        """Include attached shift_organ in WM scoped STE (train == eval == deploy parity)."""
        specs = super().wm_quant_specs()
        if self.shift_organ is not None:
            specs.append((self.shift_organ, (), False))
        return specs

    def ac_quant_specs(self):
        """Include attached shift_organ in H-step imagination AC scoped STE."""
        specs = super().ac_quant_specs()
        if self.shift_organ is not None:
            specs.append((self.shift_organ, (), False))
        return specs

    def quant_specs(self):
        """Include attached shift_organ in full L1 deploy quantization spec."""
        specs = super().quant_specs()
        if self.shift_organ is not None:
            specs.append((self.shift_organ, (), False))
        return specs

    def plugin_bit_breakdown(self):
        """Include attached shift_organ bits in exact L1 FlatBitPool accounting."""
        plugs = super().plugin_bit_breakdown()
        s_bits = l1.count_v58_bits(self.shift_organ) if self.shift_organ is not None else 0
        plugs["shift_organ"] = int(s_bits)
        plugs["total_v58"] = int(plugs["total_v58"] + s_bits)
        return plugs

    def compute_c25_trust_horizon(self, kl_raw_live=None):
        """Closed-loop C25 Dobrushin trust horizon: ramps 4->15 and contracts on dynamics surprise.

        [Theory: C25 Dobrushin Phi_eta(H)*eps_1 <= Delta_safe]
        Prevents both early-training hallucination AND post-shift broken-model imagination!
        """
        max_h = int(self.base.imag_horizon)
        h_sched = max_h
        if self.base.step_count <= 2000:
            ramp = min(1.0, 0.25 + 0.75 * (float(self.base.step_count) / 2000.0))
            h_sched = max(4, min(max_h, int(round(max_h * ramp))))
        if kl_raw_live is not None and kl_raw_live > 0.0:
            if self._ema_kl_live is None:
                self._ema_kl_live = float(kl_raw_live)
            else:
                # Contraction factor when instantaneous KL exceeds 1.8x slow EMA baseline
                ratio = float(kl_raw_live) / max(0.5, float(self._ema_kl_live))
                if ratio > 1.8:
                    h_sched = max(4, min(h_sched, int(round(max_h / min(3.5, ratio)))))
                self._ema_kl_live = 0.98 * self._ema_kl_live + 0.02 * float(kl_raw_live)
        self.last_imag_h = int(h_sched)
        return self.last_imag_h

    def apply_l2a_gate(self, gate: BranchGateDecision):
        """Apply immutable L2A BranchGateDecision to live spectral cap & EIG scale (Zero-GT)."""
        self.active_gate = gate
        if self.spectral is not None:
            self.spectral.max_weight_ratio = float(gate.spectral_weight_cap)
        self.eig_beta = float(gate.eig_beta)
        return {
            "route": gate.route,
            "spectral_weight_cap": float(gate.spectral_weight_cap),
            "eig_beta": float(self.eig_beta),
            "use_contact_gate": bool(gate.use_contact_gate),
            "suggest_macro_rg": bool(gate.suggest_macro_rg),
        }

    def set_certified_symmetries(self, certified_dict):
        """Store FWER-certified D_4 symmetries from SymDiscoveryGate (empty on asymmetric tasks!)."""
        self.certified_d4_ops = {
            str(name): torch.as_tensor(ta, dtype=torch.float32, device=self.device)
            for name, ta in certified_dict.items()
        }

    def apply_certified_d4_aug(self, obs_u8, act_t):
        """Zero-weight-bit equivariant augmentation strictly on FWER-certified D_4 elements (Branch D)."""
        if not self.certified_d4_ops:
            return obs_u8, act_t
        names = list(self.certified_d4_ops.keys())
        idx = int(torch.randint(0, len(names) + 1, (1,)).item())
        if idx == 0:
            return obs_u8, act_t
        name = names[idx - 1]
        ta = self.certified_d4_ops[name]
        obs_aug = apply_d4_pixel(obs_u8, name)
        act_aug = torch.matmul(act_t.float(), ta.t())
        return obs_aug, act_aug

    @torch.no_grad()
    def measure_dynamics_surprise_ratio(self, multi_buf, window=256, batch_size=8, horizon=8):
        """Measure covariate-shift-invariant ratio KL_recent / max(KL_replay, 0.5) (Zero-GT).

        [Theory: Axiom II; C38; defeats policy-improvement false alarms]
        When an improving policy visits faster states under stationary dynamics, both KL_recent
        and KL_replay evolve together (ratio ~ 1.0). When environment dynamics shift abruptly,
        KL_recent (100% fresh tail) spikes while KL_replay (historical buffer) lags -> ratio jumps!
        """
        base = self.base
        from v57_components import masked_shift_aug_seq, unimix_probs

        def _seq_kl(obs_u8, act_t):
            x_in, _, _ = masked_shift_aug_seq(
                obs_u8, base.mask_grid_t, aug_pad=0, use_symlog_obs=base.use_symlog_obs,
                out_dtype=(base.amp_dtype if base.use_amp else torch.float32),
            )
            with self._wm_ste:
                _, _, post_l, prior_l = self.wm_rollout_fast(x_in, act_t.float())
            post_p = unimix_probs(post_l, base.n_classes, base.unimix)
            prior_p = unimix_probs(prior_l, base.n_classes, base.unimix)
            kl = (post_p * (torch.log(post_p.clamp_min(1e-8)) - torch.log(prior_p.clamp_min(1e-8)))).sum(dim=(-1, -2))
            return float(kl[:, 1:].mean().item())

        o_rec, a_rec, _, _ = multi_buf.sample_recent_rgb(
            window=int(window), batch_size=int(batch_size), horizon=int(horizon), device=self.device,
        )
        o_rep, a_rep, _ = multi_buf.sample_sequences(int(batch_size), int(horizon), self.device)
        kl_rec = _seq_kl(o_rec, a_rec)
        kl_rep = _seq_kl(o_rep, a_rep)
        ratio = kl_rec / max(0.5, kl_rep)
        return kl_rec, kl_rep, float(ratio)

    def update_v59(self, multi_buf, batch_size=32, env_step=0, log_every=25):
        """Zero-lag multi-lane v5.9 update with Parseval-exact L2A spectral cap, closed-loop C25 & D_4 aug."""
        # Always stay inside EmaSpectralNLLWrapper: cap=1.0 is Parseval-exact isotropic NLL (0 scale jump!)
        use_spec = bool(self.spectral is not None)
        buf_view = multi_buf
        if self.certified_d4_ops:
            wm_ref = self

            class _D4AugView:
                def sample_sequences(self_v, bs, h, dev):
                    o, a, r = multi_buf.sample_sequences(bs, h, dev)
                    o, a = wm_ref.apply_certified_d4_aug(o, a)
                    return o, a, r

            buf_view = _D4AugView()
        orig_h = int(self.base.imag_horizon)
        try:
            self.base.imag_horizon = int(self.last_imag_h)
            info = self.update_fast(
                buf_view, batch_size=batch_size, env_step=env_step,
                log_every=log_every, use_spectral_loss=use_spec,
            )
        finally:
            self.base.imag_horizon = orig_h
        if "kl_raw" in info:
            self.compute_c25_trust_horizon(kl_raw_live=float(info["kl_raw"]))
            info["c25_imag_h"] = int(self.last_imag_h)
        return info
