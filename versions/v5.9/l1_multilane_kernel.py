"""OCCAM-FLOW v5.9 Trunk 1 (Layer 1) — Zero-Lag Multi-Lane Replay & Pure-Integer Kernel (Zero-GT).

[Theory: theory_tree/01_conservation_and_ledger/ + THEORY_TAKEOVER_TREE.md Trunk 1 & Sec 5;
 Axioms I-III; C29; C45]
Strict downward DAG root for v5.9: imports ONLY from frozen v5.8 l1_kernel (never L2A/L2B/L3!).
Key upgrade over v5.8:
  - MultiLaneUint8ReplayBuffer: N_env independent contiguous ring lanes on GPU/CPU so every
    transition is available on the VERY NEXT update (eliminating v5.8's 250-step episode-flush
    off-policy lag!) with ZERO cross-env interleaving and exact recent-tail sampling!
  - Re-exports FastScopedIntSTE, UnifiedIntForwardSTEContext, IntegerSupermartingale (UNIT_64),
    integer_feistel_verlet_step, stochastic_round_int, count_v58_bits, and quantize_v58_deploy_.
"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_VERSIONS = _HERE.parent
for _p in (str(_VERSIONS / "v5.8"), str(_VERSIONS / "v5.7"), str(_VERSIONS / "v5.4"), str(_VERSIONS / "v5.3"), str(_VERSIONS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import l1_kernel as l1_v58  # noqa: E402
from v53_common import FlatBitPool, FlowRecord, Uint8ReplayBuffer  # noqa: E402

# Re-export frozen v5.8 L1 primitives
UNIT_64 = l1_v58.UNIT_64
FastScopedIntSTE = l1_v58.FastScopedIntSTE
IntegerSupermartingale = l1_v58.IntegerSupermartingale
MinimalKernelInvariantChecker = l1_v58.MinimalKernelInvariantChecker
UnifiedIntForwardSTEContext = l1_v58.UnifiedIntForwardSTEContext
count_v58_bits = l1_v58.count_v58_bits
integer_feistel_verlet_step = l1_v58.integer_feistel_verlet_step
quantize_v58_deploy_ = l1_v58.quantize_v58_deploy_
stochastic_round_int = l1_v58.stochastic_round_int
unbilled_train_state_report = l1_v58.unbilled_train_state_report


class MultiLaneUint8ReplayBuffer:
    """Zero-lag N_env contiguous ring replay buffer (0 cross-env interleaving, 0 flush delay!).

    [Theory: Axiom III replay accounting; v5.9 empirical fix for v5.8 episode-flush lag]
    Each environment i owns its own contiguous Uint8ReplayBuffer lane of capacity cap // N_env.
    Every env step is pushed IMMEDIATELY and becomes sampleable on the very next update while
    preserving 100% contiguous episode sequences per lane!
    """

    def __init__(self, capacity=150_000, n_lanes=4, frame_stack=1, act_dim=1, buffer_device="auto"):
        self.n_lanes = max(1, int(n_lanes))
        self.lane_cap = max(256, int(capacity) // self.n_lanes)
        self.capacity = int(self.lane_cap * self.n_lanes)
        self.act_dim = int(act_dim)
        self.frame_stack = int(frame_stack)
        self.lanes = [
            Uint8ReplayBuffer(self.lane_cap, frame_stack=self.frame_stack, act_dim=self.act_dim, buffer_device=buffer_device)
            for _ in range(self.n_lanes)
        ]

    @property
    def size(self):
        return int(sum(ln.size for ln in self.lanes))

    def add_episode_start(self, lane_idx, obs_u8):
        """Record episode start frame in dedicated contiguous lane `lane_idx`."""
        ln = self.lanes[int(lane_idx)]
        ln.cur_ep += 1
        ln.add_episode_start(obs_u8)

    def add(self, lane_idx, obs_next_u8, act, rew, done):
        """Immediately push one transition into dedicated lane `lane_idx` (zero flush lag!)."""
        self.lanes[int(lane_idx)].add(obs_next_u8, act, rew, done)

    def sample_sequences(self, batch_size, horizon, device):
        """Draw balanced contiguous sequences uniformly across ready lanes (zero interleaving!)."""
        b = int(batch_size)
        h = int(horizon)
        ready = [ln for ln in self.lanes if ln.size >= h + 2]
        if not ready:
            raise RuntimeError(f"No replay lane ready for horizon={h} (sizes={[ln.size for ln in self.lanes]})")
        # Split batch evenly across ready lanes
        base_n = b // len(ready)
        rem = b % len(ready)
        obs_l, act_l, rew_l = [], [], []
        for idx, ln in enumerate(ready):
            nb = base_n + (1 if idx < rem else 0)
            if nb <= 0:
                continue
            o, a, r = ln.sample_sequences(nb, h, device)
            obs_l.append(o)
            act_l.append(a)
            rew_l.append(r)
        return torch.cat(obs_l, dim=0), torch.cat(act_l, dim=0), torch.cat(rew_l, dim=0)

    def sample_recent_rgb(self, window, batch_size, horizon, device="cpu"):
        """Draw contiguous recent-tail sequences strictly from the newest window of each ready lane."""
        b = int(batch_size)
        h = int(horizon)
        win_lane = max(h + 2, int(window) // self.n_lanes)
        ready = [ln for ln in self.lanes if ln.size >= h + 2]
        if not ready:
            raise RuntimeError(f"No replay lane ready for recent horizon={h}")
        base_n = b // len(ready)
        rem = b % len(ready)
        obs_l, act_l, rew_l, st_l = [], [], [], []
        for idx, ln in enumerate(ready):
            nb = base_n + (1 if idx < rem else 0)
            if nb <= 0:
                continue
            o, a, r, st = l1_v58.sample_recent_rgb(ln, window=win_lane, batch_size=nb, horizon=h, device=device)
            obs_l.append(o)
            act_l.append(a)
            rew_l.append(r)
            st_l.append(st)
        return torch.cat(obs_l, dim=0), torch.cat(act_l, dim=0), torch.cat(rew_l, dim=0), np.concatenate(st_l, axis=0)
