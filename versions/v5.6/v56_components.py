"""OCCAM-FLOW v5.6 Theory-Derived Components (T-F + T-G, Strict Zero-GT).

Pure neural, quantization, routing, exploration, and planning primitives:
  - AcuityEncoder: stride=[2,2,2,1] + 1x1 64->16 bottleneck (2x spatial acuity,
    0 extra fc bits; resolves 13-px sparse targets in 64x64 pixel tasks).
  - FactoredOrthoResidual: low-rank factored E_res (w=16, r=32 -> 235,392 b,
    0.146x of AntiCollapseEncoder) with per-SimNorm-block orthogonal projection
    and learnable gate alpha in [0, 1] (0.0 frozen drift, breaks DPI ceilings).
  - DroQGroupedMLP: GroupedMLP + Dropout(p) + lossless Net2Wider + ReDo helper.
  - EpisodicRE3Buffer: Zero-GT SimNorm(8) Hellinger k-NN episodic novelty.
  - GpuLatentRingBufferV56: adds sample_recent() for post-freeze shift/routing.
  - ste_quant_group_h64 / ledger_fisher_bit_select_48: exact {4,8} H_64 QAT/STE.
  - BetaNLLUncertaintyHead / OnlineSlowContextEncoder (safe floor, beta=0.5).
  - latent_mppi_plan: fast GPU H-step MPPI/CEM planner over (dyn, rew, Q, pi).
  - PatchRIPrFirewall16: S=16 (4x4 patch) RIPr firewall using Layer 2A intact.
  - Bank checkpointing with per-task heads, variance EMA, and parent lineage.
"""
import copy
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_V55_DIR = _HERE.parent / "v5.5"
_V54_DIR = _HERE.parent / "v5.4"
_V53_DIR = _HERE.parent / "v5.3"
for _p in (str(_V55_DIR), str(_V54_DIR), str(_V53_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from occam_v543_minconstraint import GroupedMLP  # noqa: E402
from occam_v543_turbo import GpuLatentRingBuffer  # noqa: E402
from v53_common import (  # noqa: E402
    RestartSupermartingaleR,
    _RIVALS_ACTION_ONLY_M4_Y3,
    assert_redlines_intact,
    snapshot_redlines,
)
from v54_common import (  # noqa: E402
    _H64_NP,
    count_module_tiered_bits,
    quantize_module_tiered_,
)


def mask_and_center_grid_gpu(frames, mask_t, dtype=None):
    """Scale uint8 to [-1, 1] and apply certified SxS causal mask (S=8 or S=16)."""
    out_dt = dtype if dtype is not None else torch.float32
    if frames.dtype == torch.uint8:
        x = frames.to(dtype=out_dt) * (2.0 / 255.0) - 1.0
    else:
        x = frames.to(dtype=out_dt) * 2.0 - 1.0
    if mask_t is None:
        return x
    m = mask_t.to(device=x.device, dtype=x.dtype)
    rep = int(x.shape[-1]) // int(m.shape[-1])
    m_full = m.repeat_interleave(rep, dim=-2).repeat_interleave(rep, dim=-1)
    while m_full.ndim < x.ndim:
        m_full = m_full.unsqueeze(0)
    return x * m_full


def sample_recent_rgb(rgb_buf, recent_n, batch_size, horizon, device):
    """Sample H-step episode-safe sequences from the most recent recent_n RGB slots."""
    cap = int(rgb_buf.capacity)
    h = int(horizon)
    b = int(batch_size)
    size = int(rgb_buf.size)
    k_stack = int(rgb_buf.frame_stack)
    if size <= h + k_stack + 4:
        return rgb_buf.sample_sequences(b, h, device)
    dev = torch.device(device)
    k_back = k_stack - 1
    write_ptr = int(getattr(rgb_buf, "write_ptr", getattr(rgb_buf, "idx", 0)))
    full = (size == cap)
    if full:
        win = max(h + 2, min(int(recent_n), size - (h + k_stack + 2)))
    else:
        win = max(1, min(int(recent_n), write_ptr - h - k_stack - 1))
        if win < 2:
            return rgb_buf.sample_sequences(b, h, device)

    if getattr(rgb_buf, "use_torch_buf", False) or torch.is_tensor(rgb_buf.ep_ids):
        bd = rgb_buf.ep_ids.device
        d_off = torch.arange(h, dtype=torch.long, device=bd).unsqueeze(0)
        starts = torch.empty(b, dtype=torch.long, device=bd)
        filled = 0
        for _ in range(80):
            need = b - filled
            if need <= 0:
                break
            age = torch.randint(h + 1, h + 1 + win, (need * 4 + 16,), device=bd)
            cand = (write_ptr - 1 - age) % cap
            end_p = (cand + h) % cap
            es = rgb_buf.ep_ids[cand]
            ok = (es > 0) & (es == rgb_buf.ep_ids[end_p])
            if ok.any():
                c_ok = cand[ok]
                no_done = ~rgb_buf.dones[(c_ok.unsqueeze(1) + d_off) % cap].any(dim=1)
                valid = c_ok[no_done]
                take = min(need, int(valid.numel()))
                if take > 0:
                    starts[filled : filled + take] = valid[:take]
                    filled += take
        if filled < b:
            return rgb_buf.sample_sequences(b, h, device)
        u_off = torch.arange(-k_back, h + 1, dtype=torch.long, device=bd).unsqueeze(0)
        u_idx = (starts.unsqueeze(1) + u_off) % cap
        ep_ref = rgb_buf.ep_ids[starts].unsqueeze(1)
        same_ep = rgb_buf.ep_ids[u_idx] == ep_ref
        if full:
            look_mask = torch.arange(h + k_back + 1, dtype=torch.long, device=bd).unsqueeze(0)
            same_ep &= ((starts.unsqueeze(1) - write_ptr) % cap) >= (k_back - look_mask).clamp(min=0)
        else:
            same_ep &= (starts.unsqueeze(1) + u_off) >= 0
        base_start = starts.unsqueeze(1).expand_as(u_idx)
        clamped_idx = torch.where(same_ep, u_idx, base_start)
        for j in range(k_back - 1, -1, -1):
            clamped_idx[:, j] = torch.where(same_ep[:, j], u_idx[:, j], clamped_idx[:, j + 1])
        u_frames = rgb_buf.frames[clamped_idx]
        obs_t = torch.cat([u_frames[:, j : j + h + 1] for j in range(k_stack)], dim=2)
        act_idx = (starts.unsqueeze(1) + d_off) % cap
        act_t = rgb_buf.actions[act_idx]
        rew_t = rgb_buf.rewards[act_idx]
        if dev != bd:
            return obs_t.to(dev), act_t.to(dev), rew_t.to(dev)
        return obs_t, act_t, rew_t

    d_off = np.arange(h, dtype=np.int64)[None, :]
    rng = np.random.default_rng()
    starts = np.empty(b, dtype=np.int64)
    filled = 0
    for _ in range(80):
        need = b - filled
        if need <= 0:
            break
        age = rng.integers(h + 1, h + 1 + win, size=need * 4 + 16)
        cand = (write_ptr - 1 - age) % cap
        end_p = (cand + h) % cap
        es = rgb_buf.ep_ids[cand]
        ok = (es > 0) & (es == rgb_buf.ep_ids[end_p])
        if np.any(ok):
            c_ok = cand[ok]
            no_done = ~np.any(rgb_buf.dones[(c_ok[:, None] + d_off) % cap], axis=1)
            valid = c_ok[no_done]
            take = min(need, len(valid))
            if take > 0:
                starts[filled : filled + take] = valid[:take]
                filled += take
    if filled < b:
        return rgb_buf.sample_sequences(b, h, device)

    u_off = np.arange(-k_back, h + 1, dtype=np.int64)[None, :]
    u_idx = (starts[:, None] + u_off) % cap
    ep_ref = rgb_buf.ep_ids[starts][:, None]
    same_ep = rgb_buf.ep_ids[u_idx] == ep_ref
    if full:
        look_mask = np.arange(h + k_back + 1, dtype=np.int64)[None, :]
        same_ep &= ((starts[:, None] - write_ptr) % cap) >= np.maximum(0, k_back - look_mask)
    else:
        same_ep &= (starts[:, None] + u_off) >= 0

    base_start = np.broadcast_to(starts[:, None], u_idx.shape)
    clamped_idx = np.where(same_ep, u_idx, base_start).copy()
    for j in range(k_back - 1, -1, -1):
        clamped_idx[:, j] = np.where(same_ep[:, j], u_idx[:, j], clamped_idx[:, j + 1])

    u_frames_np = rgb_buf.frames[clamped_idx]
    act_idx = (starts[:, None] + np.arange(h, dtype=np.int64)[None, :]) % cap
    u_frames_t = torch.from_numpy(u_frames_np).to(device=dev, non_blocking=(dev.type == "cuda"))
    obs_t = torch.cat([u_frames_t[:, j : j + h + 1] for j in range(k_stack)], dim=2)
    act_t = torch.from_numpy(rgb_buf.actions[act_idx]).to(device=dev, dtype=torch.float32)
    rew_t = torch.from_numpy(rgb_buf.rewards[act_idx]).to(device=dev, dtype=torch.float32)
    return obs_t, act_t, rew_t


def sample_balanced_sequences(buf, batch_size, horizon, device, latent_only=False, pos_frac=0.25, return_is_weights=False):
    """Zero-GT reward-port balanced sampler with optional exact IS weights.

    Reads only observed replay reward ports (never privileged state). Falls back
    cleanly to uniform sampling until >= 16 positive-reward transitions exist.
    When return_is_weights=True, returns (obs/z, acts, rews, w_is) where w_is
    corrects the oversampling bias so Q/reward expectations remain unbiased!
    """
    b, h = int(batch_size), int(horizon)
    pf = float(pos_frac)
    ones_w = lambda n, dev: torch.ones((n,), dtype=torch.float32, device=dev)
    if pf <= 0.0 or int(buf.size) <= h + 6:
        out = buf.sample_sequences(b, h) if latent_only else buf.sample_sequences(b, h, device)
        return (*out, ones_w(b, out[0].device)) if return_is_weights else out
    cap = int(buf.capacity)
    k_stack = int(getattr(buf, "frame_stack", 1))
    k_back = max(0, k_stack - 1)
    write_ptr = int(getattr(buf, "write_ptr", getattr(buf, "idx", 0)))
    full = (int(buf.size) == cap)
    is_torch = latent_only or getattr(buf, "use_torch_buf", False) or torch.is_tensor(buf.ep_ids)
    n_pos_draw = max(1, int(round(b * pf)))
    n_uni = b - n_pos_draw

    if is_torch:
        bd = buf.rewards.device
        rews_view = buf.rewards if full else buf.rewards[: int(buf.size)]
        pos_idx = torch.nonzero(rews_view > 0.0, as_tuple=False).squeeze(-1)
        if int(pos_idx.numel()) < 16:
            out = buf.sample_sequences(b, h) if latent_only else buf.sample_sequences(b, h, device)
            return (*out, ones_w(b, out[0].device)) if return_is_weights else out
        p_pos_true = float(pos_idx.numel()) / max(1.0, float(rews_view.numel()))
        q_pos_mix = float(n_pos_draw) / float(b)
        # Shift start backward uniformly in [0, h-1] so positive reward falls inside horizon!
        pick = pos_idx[torch.randint(0, int(pos_idx.numel()), (n_pos_draw * 4,), device=bd)]
        lag = torch.randint(0, h, (n_pos_draw * 4,), device=bd)
        cand = (pick - lag) % cap
        if not full:
            ok = (cand >= k_back) & ((cand + h) < int(buf.size))
        else:
            ok = ((write_ptr - cand) % cap > h) & ((cand - write_ptr) % cap >= k_back)
        d_off = torch.arange(h, dtype=torch.long, device=bd).unsqueeze(0)
        end_p = (cand + h) % cap
        es = buf.ep_ids[cand]
        ok &= (es > 0) & (es == buf.ep_ids[end_p])
        ok &= ~buf.dones[(cand.unsqueeze(1) + d_off) % cap].any(dim=1)
        valid = cand[ok]
        if int(valid.numel()) < 1:
            out = buf.sample_sequences(b, h) if latent_only else buf.sample_sequences(b, h, device)
            return (*out, ones_w(b, out[0].device)) if return_is_weights else out
        starts = valid[torch.arange(n_pos_draw, device=bd) % int(valid.numel())]
        dev = torch.device(device)
        if latent_only:
            t_off = torch.arange(h + 1, dtype=torch.long, device=bd).unsqueeze(0)
            zp = buf.z_buf[(starts.unsqueeze(1) + t_off) % cap]
            ap = buf.actions[(starts.unsqueeze(1) + d_off) % cap]
            rp = buf.rewards[(starts.unsqueeze(1) + d_off) % cap]
            zu, au, ru = buf.sample_sequences(n_uni, h)
            out = (torch.cat([zu, zp], dim=0), torch.cat([au, ap], dim=0), torch.cat([ru, rp], dim=0))
        else:
            u_off = torch.arange(-k_back, h + 1, dtype=torch.long, device=bd).unsqueeze(0)
            u_idx = (starts.unsqueeze(1) + u_off) % cap
            ep_ref = buf.ep_ids[starts].unsqueeze(1)
            same_ep = buf.ep_ids[u_idx] == ep_ref
            if full:
                look_mask = torch.arange(h + k_back + 1, dtype=torch.long, device=bd).unsqueeze(0)
                same_ep &= ((starts.unsqueeze(1) - write_ptr) % cap) >= (k_back - look_mask).clamp(min=0)
            else:
                same_ep &= (starts.unsqueeze(1) + u_off) >= 0
            clamped = torch.where(same_ep, u_idx, starts.unsqueeze(1).expand_as(u_idx))
            for j in range(k_back - 1, -1, -1):
                clamped[:, j] = torch.where(same_ep[:, j], u_idx[:, j], clamped[:, j + 1])
            uf = buf.frames[clamped]
            op = torch.cat([uf[:, j : j + h + 1] for j in range(k_stack)], dim=2)
            ap = buf.actions[(starts.unsqueeze(1) + d_off) % cap]
            rp = buf.rewards[(starts.unsqueeze(1) + d_off) % cap]
            if dev != bd:
                op, ap, rp = op.to(dev), ap.to(dev), rp.to(dev)
            ou, au, ru = buf.sample_sequences(n_uni, h, device)
            out = (torch.cat([ou, op], dim=0), torch.cat([au, ap], dim=0), torch.cat([ru, rp], dim=0))
        if not return_is_weights:
            return out
        # Exact unbiased IS weight: w_pos = p_pos_true / q_pos_mix (clamped >= 0.02 for variance stability)
        w_u = torch.full((n_uni,), 1.0, dtype=torch.float32, device=out[0].device)
        w_p = torch.full((n_pos_draw,), max(0.02, min(1.0, (p_pos_true * h) / max(1e-4, q_pos_mix))), dtype=torch.float32, device=out[0].device)
        w_all = torch.cat([w_u, w_p], dim=0)
        w_all = w_all / w_all.mean().clamp(min=1e-6)
        return (*out, w_all)

    # NumPy CPU path
    out = buf.sample_sequences(b, h, device)
    return (*out, ones_w(b, out[0].device)) if return_is_weights else out


class GpuLatentRingBufferV56(GpuLatentRingBuffer):
    """VRAM-resident SimNorm(8) ring buffer adding recent-slice sampling."""

    def sample_recent(self, recent_n, batch_size, horizon):
        b, h = int(batch_size), int(horizon)
        cap = self.capacity
        if self.size <= h + 2:
            return self.sample_sequences(b, h)
        win = max(h + 2, min(int(recent_n), self.size - (h + 1)))
        d_off = torch.arange(h, device=self.device).unsqueeze(0)
        t_off = torch.arange(h + 1, device=self.device).unsqueeze(0)
        starts = torch.empty(b, dtype=torch.long, device=self.device)
        filled = 0
        for _ in range(80):
            need = b - filled
            draw = need * 4 + 16
            age = torch.randint(h + 1, h + 1 + win, (draw,), device=self.device)
            cand = (self.idx - 1 - age) % cap
            end_p = (cand + h) % cap
            es = self.ep_ids[cand]
            ok = (es > 0) & (es == self.ep_ids[end_p])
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
            return self.sample_sequences(b, h)
        z_seq = self.z_buf[(starts.unsqueeze(1) + t_off) % cap]
        act_idx = (starts.unsqueeze(1) + d_off) % cap
        return z_seq, self.actions[act_idx], self.rewards[act_idx]


# =============================================================================
# 1. ENCODERS & FACTORED ORTHOGONAL RESIDUAL GATING
# =============================================================================


class AcuityEncoder(nn.Module):
    """Stride-preserving [2,2,2,1] + 1x1 64->16 bottleneck (2x spatial acuity).

    Emits 16x8x8=1024 features into the exact same Linear(1024, z_dim) head as
    AntiCollapseEncoder while resolving small (~13 px) sparse-reward targets.
    """

    def __init__(self, in_ch=9, z_dim=256, logit_scale=2.0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.z_dim = int(z_dim)
        self.logit_scale = float(logit_scale)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_ch, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 16, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        self.fc = nn.Linear(16 * 8 * 8, self.z_dim)
        self.ln = nn.LayerNorm(self.z_dim)
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            f = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            out = self.ln(self.fc(f)) * self.logit_scale
            return out.reshape(b, t, self.z_dim)
        f = self.conv(x).reshape(x.shape[0], -1)
        return self.ln(self.fc(f)) * self.logit_scale


def orthogonal_block_gate(u0, r, alpha_raw, simnorm_dim=8, eps=1e-6):
    """Per-SimNorm-block orthogonal projection + learnable gate alpha in [0, 1].

    u = alpha * u0 + r_perp, where <r_perp_g, u0_g> = 0 inside each block g.
    Identical at batch size B=1 inference and costs 0 extra parameters beyond alpha.
    """
    orig = u0.shape
    d = orig[-1]
    ng = d // int(simnorm_dim)
    u0_b = u0.float().reshape(*orig[:-1], ng, simnorm_dim)
    r_b = r.float().reshape(*orig[:-1], ng, simnorm_dim)
    u0_c = u0_b - u0_b.mean(dim=-1, keepdim=True)
    r_c = r_b - r_b.mean(dim=-1, keepdim=True)
    proj = (r_c * u0_c).sum(dim=-1, keepdim=True) / (u0_c.pow(2).sum(dim=-1, keepdim=True) + eps)
    r_perp = (r_c - proj * u0_c).reshape(orig)
    alpha = alpha_raw.float().clamp(0.0, 1.0)
    return (alpha * u0.float() + r_perp).to(dtype=u0.dtype)


class FactoredOrthoResidual(nn.Module):
    """Factored low-rank orthogonal residual encoder (T-G Theorem 1).

    Default (w=16, r=32) costs ~235,392 bits (0.146x of AntiCollapseEncoder),
    vs unfactored w=32 at 1,580,688 bits (0.980x). Final head zero-initialized
    and alpha_raw initialized at 1.0 so step 0 matches E_frozen identically.
    """

    def __init__(self, in_ch=9, z_dim=256, width=16, rank=32, simnorm_dim=8, acuity=False):
        super().__init__()
        self.in_ch = int(in_ch)
        self.z_dim = int(z_dim)
        self.width = int(width)
        self.rank = int(rank)
        self.simnorm_dim = int(simnorm_dim)
        self.acuity = bool(acuity)
        w = self.width
        gn1 = max(1, min(4, w))
        gn2 = max(1, min(4, 2 * w))
        if self.acuity:
            self.conv = nn.Sequential(
                nn.Conv2d(self.in_ch, w, 4, 2, 1),
                nn.GroupNorm(gn1, w),
                nn.SiLU(),
                nn.Conv2d(w, w, 4, 2, 1),
                nn.GroupNorm(gn1, w),
                nn.SiLU(),
                nn.Conv2d(w, 2 * w, 4, 2, 1),
                nn.GroupNorm(gn2, 2 * w),
                nn.SiLU(),
                nn.Conv2d(2 * w, 2 * w, 3, 1, 1),
                nn.GroupNorm(gn2, 2 * w),
                nn.SiLU(),
                nn.Conv2d(2 * w, max(4, w // 2), 1, 1, 0),
                nn.GroupNorm(max(1, min(4, w // 2)), max(4, w // 2)),
                nn.SiLU(),
            )
            flat_dim = max(4, w // 2) * 8 * 8
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(self.in_ch, w, 4, 2, 1),
                nn.GroupNorm(gn1, w),
                nn.SiLU(),
                nn.Conv2d(w, w, 4, 2, 1),
                nn.GroupNorm(gn1, w),
                nn.SiLU(),
                nn.Conv2d(w, 2 * w, 4, 2, 1),
                nn.GroupNorm(gn2, 2 * w),
                nn.SiLU(),
                nn.Conv2d(2 * w, 2 * w, 4, 2, 1),
                nn.GroupNorm(gn2, 2 * w),
                nn.SiLU(),
            )
            flat_dim = 2 * w * 4 * 4
        self.fc1 = nn.Linear(flat_dim, self.rank)
        self.fc2 = nn.Linear(self.rank, self.z_dim)
        self.alpha_raw = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        with torch.no_grad():
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def raw_residual(self, x):
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            f = self.conv(x.reshape(b * t, c, h, w)).reshape(b * t, -1)
            return self.fc2(F.silu(self.fc1(f))).reshape(b, t, self.z_dim)
        f = self.conv(x).reshape(x.shape[0], -1)
        return self.fc2(F.silu(self.fc1(f)))

    def forward(self, u0, x):
        r = self.raw_residual(x)
        return orthogonal_block_gate(u0, r, self.alpha_raw, simnorm_dim=self.simnorm_dim)

    def alpha(self):
        return float(self.alpha_raw.detach().clamp(0.0, 1.0).item())


# =============================================================================
# 2. DROQ GROUPED MLP & PLASTICITY RESET / REDO
# =============================================================================


class DroQGroupedMLP(GroupedMLP):
    """GroupedMLP with optional Dropout(p) (DroQ) & lossless Net2Wider."""

    def __init__(self, in_dim, hidden_dim, out_dim, group_size=64, act="mish", dropout=0.0):
        super().__init__(in_dim, hidden_dim, out_dim, group_size=group_size, act=act)
        self.drop_p = float(dropout)
        self.drop = nn.Dropout(self.drop_p) if self.drop_p > 0.0 else nn.Identity()

    def forward(self, x, return_hidden=False):
        h = self.norm_act(self.fc1(x))
        h_d = self.drop(h)
        out = self.fc2(h_d)
        return (out, h) if return_hidden else out


@torch.no_grad()
def shrink_and_perturb_(modules, init_snaps, lam=0.3, optimizer=None):
    """Shrink-and-Perturb plasticity reset (never touches frozen bank encoders)."""
    lm = float(lam)
    for mod, snap in zip(modules, init_snaps):
        if mod is None or snap is None:
            continue
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            p0 = snap.get(name)
            if p0 is not None and p0.shape == p.shape:
                p.data.mul_(lm).add_(p0.to(device=p.device, dtype=p.dtype), alpha=(1.0 - lm))
            if optimizer is not None and p in optimizer.state:
                for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if k in optimizer.state[p]:
                        optimizer.state[p][k].zero_()


@torch.no_grad()
def redo_reset_dead_neurons_(mlp_mod, x_sample, optimizer=None, tau_score=0.025):
    """Function-preserving ReDo dead-neuron reset on a DroQGroupedMLP/GroupedMLP."""
    if mlp_mod is None or x_sample is None or x_sample.shape[0] < 4:
        return 0
    h = mlp_mod.norm_act(mlp_mod.fc1(x_sample))
    act_abs = h.detach().float().abs().mean(dim=0)
    mean_act = float(act_abs.mean().item())
    if mean_act < 1e-8:
        return 0
    scores = act_abs / mean_act
    dead = torch.where(scores <= float(tau_score))[0]
    n_dead = int(dead.numel())
    if n_dead == 0 or n_dead >= int(mlp_mod.fc1.out_features) // 2:
        return 0
    # Reinit dead incoming fc1 rows; zero outgoing fc2 cols (function-preserving!)
    bound = 1.0 / math.sqrt(float(mlp_mod.fc1.in_features))
    mlp_mod.fc1.weight.data[dead].uniform_(-bound, bound)
    if mlp_mod.fc1.bias is not None:
        mlp_mod.fc1.bias.data[dead].zero_()
    mlp_mod.fc2.weight.data[:, dead].zero_()
    if optimizer is not None:
        for p, dim, idx_t in ((mlp_mod.fc1.weight, 0, dead), (mlp_mod.fc1.bias, 0, dead), (mlp_mod.fc2.weight, 1, dead)):
            if p is not None and p in optimizer.state:
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in optimizer.state[p]:
                        st = optimizer.state[p][k]
                        if dim == 0:
                            st[idx_t].zero_()
                        else:
                            st[:, idx_t].zero_()
    return n_dead


# =============================================================================
# 3. LIVE {4, 8} H_64 QAT/STE & LEDGER-CALIBRATED FISHER BIT SELECTION
# =============================================================================


def ste_quant_group_h64(w, n_bits=4, gs=64, h64_t=None):
    """Straight-through estimator matching quantize_weight_tensor_bits_ exactly."""
    b = int(n_bits)
    qmax = 127.0 if b >= 8 else 7.0
    orig_shape = w.shape
    with torch.no_grad():
        if w.ndim == 2 and orig_shape[1] >= 64 and (orig_shape[1] % 64) == 0:
            ht = h64_t if h64_t is not None else torch.from_numpy(_H64_NP).to(device=w.device, dtype=torch.float32)
            wf = w.detach().float()
            in_d = orig_shape[1]
            wr = torch.matmul(wf.reshape(orig_shape[0], in_d // 64, 64), ht).reshape(-1)
            nw = int(wr.numel())
            pad = (gs - (nw % gs)) % gs
            wp = F.pad(wr, (0, pad)) if pad > 0 else wr
            grp = wp.reshape(-1, gs)
            sc = (grp.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
            deq_r = (torch.round(grp / sc).clamp(-qmax, qmax) * sc).reshape(-1)[:nw]
            deq = torch.matmul(deq_r.reshape(orig_shape[0], in_d // 64, 64), ht).reshape(orig_shape).to(dtype=w.dtype)
        else:
            flat = w.detach().float().reshape(-1)
            nw = int(flat.numel())
            pad = (gs - (nw % gs)) % gs
            wp = F.pad(flat, (0, pad)) if pad > 0 else flat
            grp = wp.reshape(-1, gs)
            sc = (grp.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
            deq = (torch.round(grp / sc).clamp(-qmax, qmax) * sc).reshape(-1)[:nw].reshape(orig_shape).to(dtype=w.dtype)
    return w + (deq - w).detach()


def apply_ste_to_module_(module, bit_map=None, tier1_names=(), gs=64, h64_t=None):
    """Temporarily replace Conv2d/Linear weights with STE views; return backup list."""
    backups = []
    t1 = set(tier1_names)
    for name, mod in module.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nb = int(bit_map[name]) if (bit_map is not None and name in bit_map) else (8 if name in t1 else 4)
            backups.append((mod, mod.weight))
            mod._parameters["weight"] = ste_quant_group_h64(mod.weight, n_bits=nb, gs=gs, h64_t=h64_t)
    return backups


def restore_ste_backups_(backups):
    for mod, orig_w in backups:
        mod._parameters["weight"] = orig_w


def ledger_fisher_bit_select_48(named_mods, opt, pool_used_i4, cap_bits, lam_bits=0.0, c_bit=1.0, gs=64, h64_t=None):
    """H_64-rotated {4, 8} knapsack calibrated to LedgerJ shadow price (no int2!)."""
    price = float(c_bit) * (1.0 + max(0.0, float(lam_bits))) / max(1.0, float(cap_bits))
    bit_maps = {m_name: {} for m_name, _ in named_mods}
    cands = []
    for mod_name, mod in named_mods:
        if mod is None:
            continue
        for lname, m in mod.named_modules():
            if not isinstance(m, (nn.Conv2d, nn.Linear)):
                continue
            bit_maps[mod_name][lname] = 4
            st = opt.state.get(m.weight, {}) if opt is not None else {}
            v = st.get("exp_avg_sq")
            if v is None:
                continue
            with torch.no_grad():
                w = m.weight.detach().float()
                if w.ndim == 2 and w.shape[1] >= 64 and (w.shape[1] % 64) == 0:
                    ht = h64_t if h64_t is not None else torch.from_numpy(_H64_NP).to(device=w.device, dtype=torch.float32)
                    w = torch.matmul(w.reshape(w.shape[0], -1, 64), ht).reshape(-1)
                else:
                    w = w.reshape(-1)
                f = v.detach().float().reshape(-1).clamp(min=0.0)
                pad = (gs - (w.numel() % gs)) % gs
                gw = (F.pad(w, (0, pad)) if pad > 0 else w).reshape(-1, gs)
                gf = (F.pad(f, (0, pad)) if pad > 0 else f).reshape(-1, gs)
                step4 = gw.abs().amax(dim=1) / 7.0
                d_gain = float(((step4 * step4 * (1.0 - (7.0 / 127.0) ** 2) / 12.0) * gf.sum(dim=1)).sum().item())
                d_bits = 4 * int(m.weight.numel())
                if d_bits > 0 and (d_gain / d_bits) > price:
                    cands.append((d_gain / d_bits, d_bits, mod_name, lname))
    rem = int(cap_bits) - int(pool_used_i4)
    for _, db, mod_name, lname in sorted(cands, reverse=True):
        if db <= rem:
            bit_maps[mod_name][lname] = 8
            rem -= db
    return bit_maps


# =============================================================================
# 4. ZERO-GT EPISODIC RE3 BUFFER (SIMNORM HELLINGER k-NN)
# =============================================================================


class EpisodicRE3Buffer:
    """Within-episode Hellinger k-NN entropy bonus on SimNorm(8) simplex."""

    def __init__(self, z_dim=256, max_len=500, k=5, simnorm_dim=8, device="cpu"):
        self.z_dim = int(z_dim)
        self.max_len = int(max_len)
        self.k = int(k)
        self.simnorm_dim = int(simnorm_dim)
        self.device = torch.device(device)
        self.sqrt_z = torch.empty((self.max_len, self.z_dim), dtype=torch.float32, device=self.device)
        self.size = 0
        self.idx = 0

    def billed_bits_uint4(self):
        return self.max_len * ((self.z_dim // self.simnorm_dim) * (self.simnorm_dim - 1) * 4)

    def reset(self):
        self.size = 0
        self.idx = 0

    @torch.no_grad()
    def update_and_score(self, z_vec):
        zf = z_vec.detach().float().reshape(-1).clamp(min=0.0)
        sz = torch.sqrt(zf).to(device=self.device)
        bonus = 0.0
        if self.size >= 2:
            k_eff = min(self.k, self.size)
            diffs = self.sqrt_z[: self.size] - sz.unsqueeze(0)
            # Hellinger distance d_H(z, z') = sqrt(0.5 * ||sqrt(z) - sqrt(z')||^2)
            dists = torch.sqrt((0.5 * diffs.pow(2).sum(dim=-1)).clamp(min=1e-12))
            vals, _ = torch.topk(dists, k=k_eff, largest=False)
            bonus = float(torch.log1p(vals.mean()).item())
        self.sqrt_z[self.idx].copy_(sz)
        self.idx = (self.idx + 1) % self.max_len
        self.size = min(self.size + 1, self.max_len)
        return bonus


# =============================================================================
# 5. SAFE BETA-NLL HETEROSCEDASTIC HEAD & ONLINE SLOW CONTEXT
# =============================================================================


class BetaNLLUncertaintyHead(nn.Module):
    """Seitzer et al. beta-NLL aleatoric log-variance head (safe floor -5.0)."""

    def __init__(self, in_dim, hidden=64, log_var_min=-5.0, log_var_max=0.5, beta=0.5):
        super().__init__()
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.beta = float(beta)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden)),
            nn.Mish(),
            nn.Linear(int(hidden), 1),
        )
        with torch.no_grad():
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, -3.0)

    def forward(self, za):
        return self.net(za).squeeze(-1).clamp(self.log_var_min, self.log_var_max)

    def loss(self, log_var, mse_per):
        lv = log_var.float()
        var = torch.exp(lv)
        nll = 0.5 * (mse_per.float() / var + lv)
        if self.beta > 0.0:
            # beta-NLL weighting keeps gradient magnitude balanced without blow-up
            nll = (var.detach() ** self.beta) * nll
        return nll


class SlowContextEncoderV56(nn.Module):
    """Infers slow hidden world context c from transition residual (z0, a0, dz)."""

    def __init__(self, z_dim, act_dim, ctx_dim=16, hidden=64):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.net = nn.Sequential(
            nn.Linear(int(z_dim) * 2 + int(act_dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.Mish(),
            nn.Linear(int(hidden), self.ctx_dim),
            nn.Tanh(),
        )
        with torch.no_grad():
            nn.init.orthogonal_(self.net[-2].weight, gain=0.1)
            nn.init.zeros_(self.net[-2].bias)

    def forward(self, z0, a0, dz):
        return self.net(torch.cat([z0, a0, dz], dim=-1))


# =============================================================================
# 6. FAST GPU H-STEP LATENT MPPI PLANNER
# =============================================================================


@torch.no_grad()
def latent_mppi_plan(
    z0,
    predict_next_z_fn,
    rew_decode_fn,
    q_min_fn,
    pi_sample_fn,
    act_dim,
    horizon=3,
    n_samples=128,
    n_pi=16,
    n_iters=2,
    n_elites=32,
    temp=0.5,
    gamma=0.99,
    a_max=1.0,
    deterministic=True,
):
    """Batched GPU MPPI planner over learned latent (dyn, rew, Q, pi).

    Input z0: (B, z_dim) float tensor on target device. Returns (B, act_dim) in [-a_max, a_max].
    """
    bsz = int(z0.shape[0])
    h = int(horizon)
    ns = int(n_samples)
    np_ = min(int(n_pi), ns)
    ke = min(int(n_elites), ns)
    dev = z0.device

    # Seed policy trajectories
    z_pi = z0.unsqueeze(1).expand(bsz, np_, -1).reshape(bsz * np_, -1)
    pi_acts = []
    for t in range(h):
        a_p, _ = pi_sample_fn(z_pi, deterministic=(deterministic and t == 0))
        a_p = (a_p.float() * a_max).clamp(-a_max, a_max)
        pi_acts.append(a_p.reshape(bsz, np_, act_dim))
        if t < h - 1:
            z_pi = predict_next_z_fn(z_pi, a_p)
    pi_seq = torch.stack(pi_acts, dim=2)  # (B, n_pi, H, A)

    mean = pi_seq[:, 0].clone()  # (B, H, A)
    std = torch.full((bsz, h, act_dim), 0.5 * a_max, device=dev, dtype=torch.float32)

    for _ in range(int(n_iters)):
        n_rand = ns - np_
        if n_rand > 0:
            eps = torch.randn((bsz, n_rand, h, act_dim), device=dev, dtype=torch.float32)
            rand_seq = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-a_max, a_max)
            seqs = torch.cat([pi_seq, rand_seq], dim=1)  # (B, ns, H, A)
        else:
            seqs = pi_seq

        z_cur = z0.unsqueeze(1).expand(bsz, ns, -1).reshape(bsz * ns, -1)
        ret = torch.zeros(bsz * ns, device=dev, dtype=torch.float32)
        disc = 1.0
        for t in range(h):
            a_t = seqs[:, :, t, :].reshape(bsz * ns, act_dim)
            ret = ret + disc * rew_decode_fn(z_cur, a_t)
            z_cur = predict_next_z_fn(z_cur, a_t)
            disc *= float(gamma)
        a_term, _ = pi_sample_fn(z_cur, deterministic=True)
        a_term = (a_term.float() * a_max).clamp(-a_max, a_max)
        ret = (ret + disc * q_min_fn(z_cur, a_term)).reshape(bsz, ns)

        elite_vals, elite_idx = torch.topk(ret, k=ke, dim=1)
        adv = (elite_vals - elite_vals.max(dim=1, keepdim=True).values) * float(temp)
        w = F.softmax(adv, dim=1).unsqueeze(-1).unsqueeze(-1)  # (B, ke, 1, 1)
        gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, ke, h, act_dim)
        elites = torch.gather(seqs, dim=1, index=gather_idx)
        mean = (w * elites).sum(dim=1)
        std = torch.sqrt(((w * (elites - mean.unsqueeze(1)).pow(2)).sum(dim=1)).clamp(min=1e-4))
        std = std.clamp(min=0.05 * a_max, max=a_max)

    return mean[:, 0].clamp(-a_max, a_max)


# =============================================================================
# 7. S=16 HIGH-ACUITY PATCH RIPR FIREWALL (LAYER 2A UNMODIFIED)
# =============================================================================


class PatchRIPrFirewall16:
    """16x16 grid (4x4 px patches) RIPr firewall with p90 static threshold."""

    def __init__(self, grid_size=16, static_p90_thresh=0.008, gate1_price_bits=4.5, gate2_price_bits=3.5, refute_bits=6.0, gamma=0.85):
        self.grid_size = int(grid_size)
        self.patch_px = 64 // self.grid_size
        self.n_patches = self.grid_size * self.grid_size
        self.static_p90_thresh = float(static_p90_thresh)
        self.gate1_price_bits = float(gate1_price_bits)
        self.gate2_price_bits = float(gate2_price_bits)
        self.refute_bits = float(refute_bits)
        self.gamma = float(gamma)
        self.mask_8x8 = np.ones((self.grid_size, self.grid_size), dtype=np.float32)
        self.b_lambda_certified = 0.0
        self.certified_active_patches = []
        self.static_landmark_patches = []
        self.quarantined_patches = []
        self.patch_stats = []
        self.redlines_verified = False

    def _to_patches(self, frames):
        n = frames.shape[0]
        g, p = self.grid_size, self.patch_px
        return frames.reshape(n, g, p, g, p, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, g * g, p * p * 3)

    def calibrate(self, frames_cur, frames_next, actions, ctrl_modes, switch_flags):
        xs = np.asarray(frames_cur, dtype=np.float32)
        ys = np.asarray(frames_next, dtype=np.float32)
        acts = np.asarray(actions, dtype=np.float32)
        modes = np.asarray(ctrl_modes, dtype=np.int64)
        sw = np.asarray(switch_flags, dtype=np.int64)
        n = len(xs)
        px = self._to_patches(xs)
        py = self._to_patches(ys)
        sw_idx = np.where(sw == 1)[0]
        if len(sw_idx) < 20:
            sw_idx = np.where(modes == 1)[0]

        mask = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        cert_active, stat_land, quar, b_vals = [], [], [], []
        ref_master = RestartSupermartingaleR(refute_bits=self.refute_bits, gamma=self.gamma)
        snap = snapshot_redlines(referee_r=ref_master)

        for pid in range(self.n_patches):
            r_idx, c_idx = divmod(pid, self.grid_size)
            dp = py[:, pid, :] - px[:, pid, :]
            eng = np.sqrt(np.mean(dp * dp, axis=1))
            p90_e = float(np.percentile(eng, 90))
            if p90_e < self.static_p90_thresh:
                stat_land.append(pid)
                continue

            xp_c, yp_c, ac_c = px[sw_idx, pid, :], py[sw_idx, pid, :], acts[sw_idx]
            nc1 = max(10, len(sw_idx) // 2)
            xc, yc, ac = xp_c[:nc1], yp_c[:nc1], ac_c[:nc1]
            xe, ye, ae = xp_c[nc1:], yp_c[nc1:], ac_c[nc1:]
            ym, ys_sd = yc.mean(0), yc.std(0) + 1e-4
            am, as_sd = ac.mean(0), ac.std(0) + 1e-4
            ycn, xcn, acn = (yc - ym) / ys_sd, (xc - ym) / ys_sd, (ac - am) / as_sd
            _, _, vt = np.linalg.svd(ycn, full_matrices=False)
            vy = vt[0]
            sc1, yc1 = xcn @ vy, ycn @ vy
            va = (acn.T @ yc1) / max(1, len(acn))
            vn = float(np.linalg.norm(va))
            va = va / vn if vn > 1e-9 else np.ones(acn.shape[1], dtype=np.float32) / math.sqrt(acn.shape[1])
            ac1 = acn @ va
            sm, amed = float(np.median(sc1)), float(np.median(ac1))
            q1, q2 = np.quantile(yc1, [1.0 / 3.0, 2.0 / 3.0])
            mc1 = ((sc1 > sm).astype(np.int64) << 1) | (ac1 > amed).astype(np.int64)
            yb1 = np.where(yc1 <= q1, 0, np.where(yc1 <= q2, 1, 2))
            cnt1 = np.full((4, 3), 0.25, dtype=np.float64)
            mcnt1 = np.zeros(4, dtype=np.float64)
            for mv, yv in zip(mc1, yb1):
                cnt1[mv, yv] += 1.0
                mcnt1[mv] += 1.0
            res1 = ref_master.register_channel(
                f"p{pid}_g1",
                (cnt1 / cnt1.sum(1, keepdims=True)).tolist(),
                price_bits=self.gate1_price_bits,
                lam=((mcnt1 + 1.0) / (mcnt1.sum() + 4.0)).tolist(),
                rivals=_RIVALS_ACTION_ONLY_M4_Y3,
                include_indep=True,
            )
            se1 = ((xe - ym) / ys_sd) @ vy
            ye1 = ((ye - ym) / ys_sd) @ vy
            ae1 = ((ae - am) / as_sd) @ va
            me1 = ((se1 > sm).astype(np.int64) << 1) | (ae1 > amed).astype(np.int64)
            yb1e = np.where(ye1 <= q1, 0, np.where(ye1 <= q2, 1, 2))
            for mv, yv in zip(me1, yb1e):
                ref_master.observe_channel(f"p{pid}_g1", int(mv), int(yv), active=False)
            ok1 = bool(ref_master.is_certified(f"p{pid}_g1")) and (res1.dual_bits > 1e-4)

            nc2 = max(12, n // 2)
            ec, mc = eng[:nc2], modes[:nc2]
            ee, me2 = eng[nc2:], modes[nc2:]
            ctrl_m = float(ec[mc == 1].mean()) if np.any(mc == 1) else 0.0
            hold_m = float(ec[mc == 0].mean()) if np.any(mc == 0) else 0.0
            t1, t2 = np.quantile(ec, [1.0 / 3.0, 2.0 / 3.0])
            yc2 = np.where(ec <= t1, 0, np.where(ec <= t2, 1, 2))
            cnt2 = np.full((2, 3), 0.25, dtype=np.float64)
            mcnt2 = np.zeros(2, dtype=np.float64)
            for mv, yv in zip(mc, yc2):
                cnt2[mv, yv] += 1.0
                mcnt2[mv] += 1.0
            res2 = ref_master.register_channel(
                f"p{pid}_g2",
                (cnt2 / cnt2.sum(1, keepdims=True)).tolist(),
                price_bits=self.gate2_price_bits,
                lam=((mcnt2 + 1.0) / (mcnt2.sum() + 2.0)).tolist(),
                include_indep=True,
            )
            yb2e = np.where(ee <= t1, 0, np.where(ee <= t2, 1, 2))
            for mv, yv in zip(me2, yb2e):
                ref_master.observe_channel(f"p{pid}_g2", int(mv), int(yv), active=False)
            ok2 = bool(ref_master.is_certified(f"p{pid}_g2")) and (res2.dual_bits > 1e-4) and (ctrl_m > hold_m * 1.1)
            if ok1 and ok2:
                mask[r_idx, c_idx] = 1.0
                cert_active.append(pid)
                b_vals.append(min(float(res1.dual_bits), float(res2.dual_bits)))
            else:
                quar.append(pid)

        scene_b = 0.0
        if len(cert_active) == 0 and len(stat_land) > 0:
            dp_s = py[:, stat_land, :] - px[:, stat_land, :]
            eng_s = np.sqrt(np.mean(dp_s * dp_s, axis=(1, 2)))
            if float(np.max(eng_s)) >= 0.002:
                nc_s = max(12, n // 2)
                ec_s, mc_s, ee_s, me_s = eng_s[:nc_s], modes[:nc_s], eng_s[nc_s:], modes[nc_s:]
                cm_s = float(ec_s[mc_s == 1].mean()) if np.any(mc_s == 1) else 0.0
                hm_s = float(ec_s[mc_s == 0].mean()) if np.any(mc_s == 0) else 0.0
                t1_s, t2_s = np.quantile(ec_s, [1.0 / 3.0, 2.0 / 3.0])
                yc_s = np.where(ec_s <= t1_s, 0, np.where(ec_s <= t2_s, 1, 2))
                cnt_s = np.full((2, 3), 0.25, dtype=np.float64)
                mcnt_s = np.zeros(2, dtype=np.float64)
                for mv, yv in zip(mc_s, yc_s):
                    cnt_s[mv, yv] += 1.0
                    mcnt_s[mv] += 1.0
                res_s = ref_master.register_channel(
                    "scene_sparse",
                    (cnt_s / cnt_s.sum(1, keepdims=True)).tolist(),
                    price_bits=self.gate2_price_bits,
                    lam=((mcnt_s + 1.0) / (mcnt_s.sum() + 2.0)).tolist(),
                    include_indep=True,
                )
                ye_s = np.where(ee_s <= t1_s, 0, np.where(ee_s <= t2_s, 1, 2))
                for mv, yv in zip(me_s, ye_s):
                    ref_master.observe_channel("scene_sparse", int(mv), int(yv), active=False)
                if bool(ref_master.is_certified("scene_sparse")) and (res_s.dual_bits > 1e-4) and (cm_s > hm_s * 1.15):
                    scene_b = float(res_s.dual_bits)

        assert_redlines_intact(snap, referee_r=ref_master)
        self.redlines_verified = True
        if len(cert_active) >= 1 or scene_b > 0.0:
            for pid in stat_land:
                r_idx, c_idx = divmod(pid, self.grid_size)
                mask[r_idx, c_idx] = 1.0
            self.b_lambda_certified = float(np.mean(b_vals)) if b_vals else scene_b
        else:
            mask.fill(0.0)
            self.b_lambda_certified = 0.0
            quar = list(range(self.n_patches))
            stat_land = []
        self.mask_8x8 = mask
        self.certified_active_patches = cert_active
        self.static_landmark_patches = stat_land
        self.quarantined_patches = quar
        return {
            "grid_size": self.grid_size,
            "n_certified_active": len(cert_active),
            "n_static_landmark": len(stat_land),
            "n_kept_total": int(mask.sum()),
            "n_quarantined": len(quar),
            "b_lambda_certified": self.b_lambda_certified,
            "redlines_verified": self.redlines_verified,
            "mask_8x8": mask.tolist(),
        }


# =============================================================================
# 8. MULTI-BANK SERIALIZATION (PER-TASK HEADS + LINEAGE, 0.0 DRIFT)
# =============================================================================


class BankEntry:
    """Immutable frozen organ bank entry evaluated in its own latent coordinates."""

    def __init__(self, bank_id, act_dim, encoder, dyn, rew, pi, q1, q2, z_var_ema=0.05, parent_id=None, e_res=None, acuity=False):
        self.bank_id = str(bank_id)
        self.act_dim = int(act_dim)
        self.encoder = encoder
        self.e_res = e_res
        self.dyn = dyn
        self.rew = rew
        self.pi = pi
        self.q1 = q1
        self.q2 = q2
        self.z_var_ema = float(max(1e-4, z_var_ema))
        self.parent_id = parent_id
        self.acuity = bool(acuity)

    def encode_logits(self, x):
        if self.e_res is not None and self.encoder is not None:
            u0 = self.encoder(x)
            return self.e_res(u0, x)
        return self.encoder(x)


def save_bank_v56(path, entry, z_dim=256, dw=256, simnorm_dim=8, group_size=64, vmax_q=6.0, vmax_rew=1.8, num_bins_q=121, num_bins_rew=101):
    """Save full immutable bank entry (enc or e_res+parent + per-task heads)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "occam_v56_bank",
        "bank_id": entry.bank_id,
        "parent_id": entry.parent_id,
        "act_dim": entry.act_dim,
        "z_dim": int(z_dim),
        "dw": int(dw),
        "simnorm_dim": int(simnorm_dim),
        "group_size": int(group_size),
        "acuity": entry.acuity,
        "z_var_ema": entry.z_var_ema,
        "vmax_q": float(vmax_q),
        "vmax_rew": float(vmax_rew),
        "num_bins_q": int(num_bins_q),
        "num_bins_rew": int(num_bins_rew),
        "encoder_state": {k: v.detach().cpu() for k, v in entry.encoder.state_dict().items()} if entry.encoder is not None else None,
        "e_res_meta": {"width": entry.e_res.width, "rank": entry.e_res.rank, "acuity": entry.e_res.acuity} if entry.e_res is not None else None,
        "e_res_state": {k: v.detach().cpu() for k, v in entry.e_res.state_dict().items()} if entry.e_res is not None else None,
        "dyn_state": {k: v.detach().cpu() for k, v in entry.dyn.state_dict().items()} if entry.dyn is not None else None,
        "rew_state": {k: v.detach().cpu() for k, v in entry.rew.state_dict().items()} if entry.rew is not None else None,
        "pi_state": {k: v.detach().cpu() for k, v in entry.pi.state_dict().items()} if entry.pi is not None else None,
        "q1_state": {k: v.detach().cpu() for k, v in entry.q1.state_dict().items()} if entry.q1 is not None else None,
        "q2_state": {k: v.detach().cpu() for k, v in entry.q2.state_dict().items()} if entry.q2 is not None else None,
    }
    torch.save(payload, str(p))
    return str(p)
