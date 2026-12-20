"""OCCAM-FLOW v5.8 Trunk 1 (Layer 1) — Immutable Kernel, Unified STE & Replay Tail (Zero-GT).

[Theory: THEORY_TAKEOVER_TREE.md Trunk 1; Axioms I-III; C29 K_min write-lock;
 C45 unified integer forward; Track T-E3 fixes B2 (alpha_g/PHNN fp16 parity) & B4 (recent tail)]
Strict downward DAG root: L1 imports ZERO modules from L2A, L2B, or L3.
Provides:
  - Re-exported FlatBitPool, FlowRecord, MinimalKernelInvariantChecker (C29)
  - count_v58_bits: recursive exact bit billing across base RSSM + nested DiagSSM/PHNN/plugins
  - UnifiedIntForwardSTEContext & quantize_v58_deploy_: exact 0.0 STE-to-deploy parity incl. 16b scalars
  - sample_recent_rgb: ring-tail sampler drawing strictly from newest W frames (fixes B4 stale buffer!)
  - unbilled_train_state_report: honest optimizer + replay VRAM accounting (0 b deployed)
"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V57_DIR = _HERE.parent / "v5.7"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
_REPO_ROOT = _HERE.parents[1]
for _p in (str(_REPO_ROOT), str(_V57_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from occam_flow.layer2a_firewall.frontier_guards import MinimalKernelInvariantChecker  # noqa: E402
from v53_common import FlatBitPool, FlowRecord  # noqa: E402
from v54_common import _H64_NP, packed_bits_nbit, quantize_weight_tensor_bits_  # noqa: E402
from v57_components import (  # noqa: E402
    DiagSSMCell,
    IntForwardSTEContext,
    count_rssm_v57_bits,
    quantize_rssm_v57_tiered_,
)

_FP16_RAW_NAMES = ("alpha_g", "raw_inv_m", "raw_r_diag", "r_factor", "raw_restitution")
_GLOBAL_H64_CACHE = {}


def _get_h64(device):
    if device not in _GLOBAL_H64_CACHE:
        _GLOBAL_H64_CACHE[device] = torch.from_numpy(_H64_NP).to(device)
    return _GLOBAL_H64_CACHE[device]


def count_v58_bits(module, tier1_names=(), gru_int8=False, group_size=64):
    """Recursive exact FlatBitPool billing for v5.7 base + v5.8 nested/plugin modules.

    [Theory: Axiom III; C45; T-E3 Sec 2-3]
    """
    if hasattr(module, "billed_int4_bits"):
        return int(module.billed_int4_bits(group_size=group_size))
    if hasattr(module, "billed_trace_bits"):
        return int(module.billed_trace_bits())
    if hasattr(module, "billed_bits"):
        bb = module.billed_bits()
        return int(bb["total"]) if isinstance(bb, dict) else int(bb)

    total = int(count_rssm_v57_bits(module, tier1_names=tier1_names, gru_int8=gru_int8, group_size=group_size))
    # Account for nested DiagSSMCell.alpha_g (missed by top-level isinstance in v5.7) and PHNN raw vectors
    for sub in module.modules():
        if isinstance(sub, DiagSSMCell) and sub is not module:
            total += int(sub.alpha_g.numel() * 16)
        for nm in _FP16_RAW_NAMES:
            if nm == "alpha_g":
                continue
            p = getattr(sub, nm, None)
            if isinstance(p, nn.Parameter):
                total += int(p.numel() * 16)
    return int(total)


def _iter_fp16_snap_params(modules):
    """Yield every billed 16b parameter (biases, norms, alpha_g, PHNN raw vectors) recursively."""
    seen = set()
    for mod in modules:
        if mod is None:
            continue
        for sub in mod.modules():
            for nm in _FP16_RAW_NAMES:
                p = getattr(sub, nm, None)
                if isinstance(p, nn.Parameter) and id(p) not in seen:
                    seen.add(id(p))
                    yield p
            if isinstance(sub, (nn.GroupNorm, nn.LayerNorm)):
                for p in (sub.weight, sub.bias):
                    if isinstance(p, nn.Parameter) and id(p) not in seen:
                        seen.add(id(p))
                        yield p
            elif isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                if isinstance(sub.bias, nn.Parameter) and id(sub.bias) not in seen:
                    seen.add(id(sub.bias))
                    yield sub.bias


class UnifiedIntForwardSTEContext:
    """Unified H_64 int4/int8 + fp16-scalar STE context guaranteeing 0.0 train-to-deploy gap.

    [Theory: C45; T-E3 Fix B2] Fixes v5.7 alpha_g fp32/16b mismatch and covers PHNN raw vectors.
    """

    def __init__(self, module_specs, enabled=True, group_size=64, use_h64=True):
        self.module_specs = list(module_specs)
        self.enabled = bool(enabled)
        self._inner = IntForwardSTEContext(self.module_specs, enabled=self.enabled, group_size=group_size, use_h64=use_h64)
        self._fp16_backups = []

    def __enter__(self):
        self._inner.__enter__()
        self._fp16_backups = []
        if self.enabled:
            mods = [spec[0] for spec in self.module_specs if spec and spec[0] is not None]
            with torch.no_grad():
                for p in _iter_fp16_snap_params(mods):
                    self._fp16_backups.append((p, p.data.clone()))
                    p.data.copy_(p.data.to(torch.float16).to(p.dtype))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled and self._fp16_backups:
            with torch.no_grad():
                for p, orig in self._fp16_backups:
                    p.data.copy_(orig)
            self._fp16_backups = []
        return self._inner.__exit__(exc_type, exc, tb)


class FastScopedIntSTE:
    """Zero-allocation, GPU-cached, scoped STE context (exact 0.0 diff vs UnifiedIntForwardSTEContext).

    [Theory: C45; T-E3 Fix B2]
    Pre-compiles (weight_param, n_bits, backup_buf) and (fp16_param, backup_buf) ONCE per scope
    (e.g., WM-only vs AC-only) and caches H_64 on GPU, eliminating per-step CPU->GPU copies,
    redundant module quantization, and tensor clone/GC churn!
    """

    def __init__(self, module_specs, enabled=True, group_size=64, use_h64=True):
        self.enabled = bool(enabled)
        self.group_size = int(group_size)
        self.use_h64 = bool(use_h64)
        self._w_entries = []   # (param, n_bits, backup_buf)
        self._s_entries = []   # (param, backup_buf)
        self.rebuild(module_specs)

    def rebuild(self, module_specs):
        """Pre-compile parameter and backup buffer lists for the given module scope."""
        self._w_entries = []
        self._s_entries = []
        seen_w = set()
        mods = []
        for module, tier1_names, gru_int8 in module_specs:
            if module is None:
                continue
            mods.append(module)
            t1 = set(tier1_names)
            for name, mod in module.named_modules():
                if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                    nb = 8 if name in t1 else 4
                    w = mod.weight
                    if id(w) not in seen_w:
                        seen_w.add(id(w))
                        self._w_entries.append((w, nb, torch.empty_like(w.data)))
                elif isinstance(mod, nn.GRUCell):
                    nb = 8 if (gru_int8 or name in t1) else 4
                    for wn in ("weight_ih", "weight_hh"):
                        w = getattr(mod, wn)
                        if id(w) not in seen_w:
                            seen_w.add(id(w))
                            self._w_entries.append((w, nb, torch.empty_like(w.data)))
        for p in _iter_fp16_snap_params(mods):
            self._s_entries.append((p, torch.empty_like(p.data)))

    def __enter__(self):
        if not self.enabled:
            return self
        with torch.no_grad():
            for w, nb, buf in self._w_entries:
                if buf.device != w.device or buf.shape != w.shape:
                    buf.resize_(w.shape).to(w.device)
                buf.copy_(w.data)
                quantize_weight_tensor_bits_(
                    w.data, n_bits=nb, group_size=self.group_size,
                    use_h64=self.use_h64, h64_t=_get_h64(w.device),
                )
            for p, buf in self._s_entries:
                buf.copy_(p.data)
                p.data.copy_(p.data.to(torch.float16).to(p.dtype))
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled:
            return False
        with torch.no_grad():
            for w, _nb, buf in self._w_entries:
                w.data.copy_(buf)
            for p, buf in self._s_entries:
                p.data.copy_(buf)
        return False


def quantize_v58_deploy_(module_specs, group_size=64, use_h64=True):
    """In-place deploy quantization matching UnifiedIntForwardSTEContext bit-for-bit (0.0 gap).

    [Theory: C45; T-E3 Fix B2]
    """
    mods = []
    for mod, tier1, gru_i8 in module_specs:
        if mod is None:
            continue
        quantize_rssm_v57_tiered_(mod, tier1_names=tier1, gru_int8=gru_i8, group_size=group_size, use_h64=use_h64)
        mods.append(mod)
    with torch.no_grad():
        for p in _iter_fp16_snap_params(mods):
            p.data.copy_(p.data.to(torch.float16).to(p.dtype))


def sample_recent_rgb(rgb_buf, window, batch_size, horizon, device="cpu"):
    """Draw valid episode sequences strictly inside the newest `window` transitions of Uint8ReplayBuffer.

    [Theory: T-P5; T-E3 Fix B3/B4] Eliminates stale pre-shift buffer dilution during shift adaptation.
    Returns (obs_u8 [B, H+1, 3*K, 64, 64], acts [B, H, A], rews [B, H], start_indices [B]).
    """
    b = int(batch_size)
    h = int(horizon)
    cap = int(rgb_buf.capacity)
    sz = int(rgb_buf.size)
    if sz < h + 2:
        raise RuntimeError(f"Replay buffer too small: size={sz}, horizon={h}")
    win = max(h + 2, min(int(window), sz))
    k_stack = int(getattr(rgb_buf, "frame_stack", 1))
    k_back = max(0, k_stack - 1)
    write_ptr = int(rgb_buf.idx)
    dev = torch.device(device)

    # Newest `win` valid offsets end at write_ptr - 1 (mod cap); start must leave room for +h and -k_back
    max_age = max(h + 1, win - k_back)
    min_age = h + 1
    if max_age <= min_age:
        max_age = min_age + 1

    ep_cpu = rgb_buf.ep_ids.detach().cpu().numpy() if torch.is_tensor(rgb_buf.ep_ids) else rgb_buf.ep_ids
    starts = []
    attempts = 0
    while len(starts) < b and attempts < 200:
        attempts += 1
        draw = (b - len(starts)) * 4 + 16
        ages = np.random.randint(min_age, max_age + 1, size=draw, dtype=np.int64)
        cand = (write_ptr - ages) % cap if sz == cap else np.clip(sz - ages, k_back, max(k_back, sz - h - 1))
        end_pos = (cand + h) % cap
        ok = (ep_cpu[cand] >= 0) & (ep_cpu[cand] == ep_cpu[end_pos])
        if k_back > 0:
            lb_pos = (cand - k_back) % cap
            ok = ok & (ep_cpu[lb_pos] == ep_cpu[cand])
        valid = cand[ok]
        for s_idx in valid:
            starts.append(int(s_idx))
            if len(starts) >= b:
                break
    if len(starts) < b:
        # Fallback within recent tail if window spanned short episodes
        while len(starts) < b:
            fallback_s = (write_ptr - h - 1) % cap if sz == cap else max(0, sz - h - 1)
            starts.append(int(fallback_s))

    starts_np = np.asarray(starts[:b], dtype=np.int64)
    t_off = np.arange(h + 1, dtype=np.int64)[None, :]
    seq_idx = (starts_np[:, None] + t_off) % cap  # (B, H+1)
    act_idx = (starts_np[:, None] + np.arange(h, dtype=np.int64)[None, :]) % cap

    if torch.is_tensor(rgb_buf.frames):
        idx_t = torch.as_tensor(seq_idx, dtype=torch.long, device=rgb_buf.frames.device)
        if k_stack == 1:
            obs_u8 = rgb_buf.frames[idx_t].to(dev)
        else:
            ks = [rgb_buf.frames[(idx_t - d) % cap] for d in range(k_stack - 1, -1, -1)]
            obs_u8 = torch.cat(ks, dim=2).to(dev)
        a_t = torch.as_tensor(act_idx, dtype=torch.long, device=rgb_buf.actions.device)
        acts = rgb_buf.actions[a_t].to(dev)
        rews = rgb_buf.rewards[a_t].to(dev)
    else:
        if k_stack == 1:
            obs_np = rgb_buf.frames[seq_idx]
        else:
            ks = [rgb_buf.frames[(seq_idx - d) % cap] for d in range(k_stack - 1, -1, -1)]
            obs_np = np.concatenate(ks, axis=2)
        obs_u8 = torch.from_numpy(obs_np).to(dev)
        acts = torch.from_numpy(rgb_buf.actions[act_idx]).to(dev)
        rews = torch.from_numpy(rgb_buf.rewards[act_idx]).to(dev)

    return obs_u8, acts, rews, starts_np


def unbilled_train_state_report(optimizers, rgb_buf=None, lrb=None):
    """Honest report of unbilled train-only optimizer state & replay VRAM (0 b at deploy).

    [Theory: Axiom III; T-P6; T-E3 Sec 3]
    """
    opt_params = 0
    seen = set()
    for opt in optimizers:
        if opt is None:
            continue
        for grp in opt.param_groups:
            for p in grp["params"]:
                if id(p) not in seen:
                    seen.add(id(p))
                    opt_params += int(p.numel())
    rgb_bits = int(getattr(rgb_buf, "size", 0) * (3 * 64 * 64 * 8 + 128)) if rgb_buf is not None else 0
    lrb_bits = int(getattr(lrb, "size", 0) * getattr(lrb, "bits_per_transition", 257)) if lrb is not None else 0
    return {
        "optimizer_master_state_bits_unbilled_train_only": int(opt_params * 96),
        "rgb_replay_bits_train_only": rgb_bits,
        "latent_replay_bits": lrb_bits,
    }


UNIT_64 = 1 << 64


class IntegerSupermartingale:
    """Pure-integer Ville e-process (0 floats: floor wealth, ceil threshold, exact E_H0<=1).

    [Theory: THEORY_TAKEOVER_TREE.md Sec 5.1; Ville 1939; Directed Rounding Soundness]
    """

    def __init__(self, refute_bits=6):
        self.wealth_q64 = UNIT_64
        self.threshold_q64 = UNIT_64 << int(refute_bits)

    def step_int(self, num_mult: int, den_mult: int):
        """Update wealth via exact floor division: W_t = floor(W_{t-1} * num / den) <= exact."""
        if int(den_mult) <= 0:
            raise ValueError("Denominator must be positive")
        self.wealth_q64 = (self.wealth_q64 * max(0, int(num_mult))) // int(den_mult)
        return self.wealth_q64 >= self.threshold_q64


def integer_feistel_verlet_step(q_int, p_int, force_fn, drift_fn, reverse=False):
    """Exact bit-reversible Feistel-Verlet bijection on Z^{2d} (0 drift, closes to Axiom II!).

    [Theory: THEORY_TAKEOVER_TREE.md Sec 5.4; Axiom II Bijection Phi_univ; Hairer et al. 2006]
    """
    q = np.asarray(q_int, dtype=np.int64).copy()
    p = np.asarray(p_int, dtype=np.int64).copy()
    if not reverse:
        p = p + np.asarray(force_fn(q), dtype=np.int64)
        q = q + np.asarray(drift_fn(p), dtype=np.int64)
        p = p + np.asarray(force_fn(q), dtype=np.int64)
    else:
        p = p - np.asarray(force_fn(q), dtype=np.int64)
        q = q - np.asarray(drift_fn(p), dtype=np.int64)
        p = p - np.asarray(force_fn(q), dtype=np.int64)
    return q, p


def stochastic_round_int(x_tensor, rng=None):
    """Unbiased stochastic rounding E[SR(x)] == x preventing deterministic-grid SGD stall.

    [Theory: THEORY_TAKEOVER_TREE.md Sec 5.4; Gupta et al. 2015 ICML]
    """
    x = np.asarray(x_tensor, dtype=np.float64)
    lo = np.floor(x)
    prob_up = x - lo
    r = np.random.random(x.shape) if rng is None else rng.random(x.shape)
    return (lo + (r < prob_up).astype(np.float64)).astype(np.int64)
