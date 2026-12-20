"""Cold-Verification Multi-Seed Controlled Ablation Suite for OCCAM-FLOW WM v5.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending GPT-6.3 (via Codex).

Verifies the unified closed-loop `OccamWorldModelV5` across 4 controlled ablations
with ZERO privileged oracle inside the agent and strict Layer 1 `FlatBitPool` invariants:
  Exp 1 — Sparse Delayed-Goal Navigation (30-step sparse goal, MPPI horizon H=6):
          Full_WM_v5 (TD-lambda Critic) vs Ablation_NoCritic_ShortMPPI.
  Exp 2 — 40-Step Delayed-Cue POMDP Memory Task:
          Full_WM_v5 (BilledEpisodicMemory + LedgerJ) vs Ablation_NoEpisodicMemory.
  Exp 3 — Irreversible Cliff-Trap & Multimodal Contact World:
          Full_WM_v5 (IrreversibilityBarrierGate + ImaginationHorizonGuard + MixtureBitGainMeter)
          vs Ablation_UnGated_Greedy (and Critic-only ablation) + DPI <= 1.05 bits check.
  Exp 4 — Cross-Carrier B_8 Permutation & Sign-Flip Transfer + Broken-World Abort:
          ActiveCarrierBinder 100% exact binding in 4 ticks, >3x cheaper/faster than scratch,
          and clean abort_to_cold_start with 0 negative transfer on broken/mismatched worlds.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

# Keep tiny-MLP CPU execution fast and deterministic without thread-sync overhead
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import occam_flow.layer1_axiom.axiom_core as _live_l1  # noqa: E402
import occam_flow.layer2a_firewall.frontier_guards as _live_l2a  # noqa: E402
import occam_flow.layer2b_induction.frontier_probers as _live_l2b  # noqa: E402
from occam_wm_v5_integrated import OccamWorldModelV5, WMV5Config  # noqa: E402


def verify_live_occam_flow_imports() -> dict[str, object]:
    """Assert that every frontier operator is imported LIVE from `occam_flow/`."""
    occam_root = (REPO_ROOT / "occam_flow").resolve()
    checked = {}
    for name, obj in (
        ("FlatBitPool", _live_l1.FlatBitPool),
        ("LedgerJ", _live_l1.LedgerJ),
        ("int4_packed_bits", _live_l1.int4_packed_bits),
        ("ImaginationHorizonGuard", _live_l2a.ImaginationHorizonGuard),
        ("IrreversibilityBarrierGate", _live_l2a.IrreversibilityBarrierGate),
        ("MixtureBitGainMeter", _live_l2b.MixtureBitGainMeter),
        ("ActiveCarrierBinder", _live_l2b.ActiveCarrierBinder),
    ):
        src = Path(inspect.getfile(obj)).resolve()
        assert occam_root in src.parents, f"{name} was NOT imported live from occam_flow/: {src}"
        checked[name] = str(src.relative_to(REPO_ROOT)).replace("\\", "/")

    # Direct integration check: off-support cliff triggers k*=0 inside live OccamWorldModelV5
    wm_probe = OccamWorldModelV5(WMV5Config(obs_dim=4, act_dim=2, seed=7))
    wm_probe.z_mean = np.zeros(wm_probe.cfg.latent_dim, dtype=np.float32)
    wm_probe.z_std = np.full(wm_probe.cfg.latent_dim, 0.05, dtype=np.float32)
    wm_probe.support_calibrated = True
    _, info_ood = wm_probe.plan_action(np.array([50.0, -50.0, 50.0, -50.0], dtype=np.float32))
    assert info_ood["k_star"] == 0 and info_ood["horizon_reason"] == "off_support_cliff_halt", info_ood
    audit = wm_probe.audit_bit_accounting()
    assert audit["overflows"] == 0
    return {
        "live_modules": checked,
        "off_support_cliff_verified": True,
        "probe_used_bits": audit["used_bits"],
    }


# =============================================================================
# EXP 1: SPARSE DELAYED-GOAL NAVIGATION (30-STEP SPARSE GOAL, MPPI H=6)
# =============================================================================


class SparseCorridorNavEnv:
    """2D damped-velocity navigation with ~28-31 step sparse terminal goal (+20.0)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.goal = np.array([0.88, 0.0], dtype=np.float32)
        self.goal_radius = 0.32
        self.max_steps = 46
        self.state = np.zeros(4, dtype=np.float32)
        self.t = 0

    def reset(self) -> np.ndarray:
        self.t = 0
        self.state = np.array(
            [
                -0.90 + float(self.rng.uniform(-0.04, 0.04)),
                float(self.rng.uniform(-0.08, 0.08)),
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
        return self.state.copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        p = self.state[:2]
        v = self.state[2:]
        v_nxt = 0.65 * v + 0.35 * a + self.rng.normal(0.0, 0.012, size=2).astype(np.float32)
        p_raw = p + 0.056 * v_nxt
        p_nxt = np.array(
            [np.clip(p_raw[0], -1.05, 1.05), np.clip(p_raw[1], -0.30, 0.30)],
            dtype=np.float32,
        )
        self.state = np.concatenate([p_nxt, v_nxt]).astype(np.float32)
        self.t += 1
        dist = float(np.linalg.norm(p_nxt - self.goal))
        reached = dist <= self.goal_radius
        reward = -0.01 * float(np.sum(a * a)) + (20.0 if reached else 0.0)
        done = bool(reached or self.t >= self.max_steps)
        return self.state.copy(), float(reward), done, {"reached_goal": reached, "dist": dist, "steps": self.t}


def _collect_nav_exploration(seed: int, n_episodes: int = 36, mem_dim: int = 8) -> list[dict[str, np.ndarray]]:
    """Collect unbiased 360-degree directional exploration episodes (identical for both arms)."""
    env = SparseCorridorNavEnv(seed=seed)
    rng = np.random.default_rng(seed + 101)
    episodes = []
    for ep_i in range(n_episodes):
        obs = env.reset()
        theta = (2.0 * math.pi * ep_i / float(n_episodes)) + float(rng.uniform(-0.18, 0.18))
        base_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
        obs_l, nobs_l, act_l, rew_l, done_l, trap_l = [], [], [], [], [], []
        done = False
        while not done:
            act = np.clip(base_dir + rng.normal(0.0, 0.25, size=2).astype(np.float32), -1.0, 1.0)
            nobs, rew, done, _ = env.step(act)
            obs_l.append(obs)
            nobs_l.append(nobs)
            act_l.append(act)
            rew_l.append(rew)
            done_l.append(done)
            trap_l.append(0.0)
            obs = nobs
        t_len = len(obs_l)
        episodes.append(
            {
                "obs": np.asarray(obs_l, dtype=np.float32),
                "next_obs": np.asarray(nobs_l, dtype=np.float32),
                "mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "next_mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "acts": np.asarray(act_l, dtype=np.float32),
                "rewards": np.asarray(rew_l, dtype=np.float32),
                "dones": np.asarray(done_l, dtype=bool),
                "traps": np.asarray(trap_l, dtype=np.float32),
            }
        )
    return episodes


def run_exp1_sparse_goal(n_seeds: int = 6) -> dict[str, object]:
    """Exp 1: 30-step sparse goal with MPPI H=6 — TD(lambda) Critic vs No-Critic ablation."""
    arms = ("Full_WM_v5", "Ablation_NoCritic_ShortMPPI")
    per_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    total_overflows = 0

    for seed in range(n_seeds):
        warmup_eps = _collect_nav_exploration(seed=1000 + seed * 31, n_episodes=36, mem_dim=8)
        for arm in arms:
            use_critic = arm == "Full_WM_v5"
            cfg = WMV5Config(
                obs_dim=4,
                act_dim=2,
                latent_dim=16,
                hidden_dim=32,
                mem_dim=8,
                mppi_horizon=6,
                mppi_samples=36,
                mppi_iters=2,
                mppi_temp=0.18,
                gamma=0.96,
                td_lambda=0.90,
                enable_critic=use_critic,
                enable_episodic_memory=False,
                enable_horizon_guard=True,
                enable_irrev_gate=True,
                enable_contact_meter=False,
                seed=1100 + seed * 31,
            )
            wm = OccamWorldModelV5(cfg)
            eps_buf = list(warmup_eps)
            wm.train_world_model(eps_buf, dyn_steps=110, critic_steps=140)

            # 4 online closed-loop adaptation episodes
            adapt_env = SparseCorridorNavEnv(seed=1200 + seed * 31)
            for _ in range(4):
                obs = adapt_env.reset()
                obs_l, nobs_l, act_l, rew_l, done_l, trap_l = [], [], [], [], [], []
                done = False
                while not done:
                    act, _ = wm.plan_action(obs, explore_std=0.22)
                    nobs, rew, done, _ = adapt_env.step(act)
                    obs_l.append(obs)
                    nobs_l.append(nobs)
                    act_l.append(act)
                    rew_l.append(rew)
                    done_l.append(done)
                    trap_l.append(0.0)
                    obs = nobs
                t_len = len(obs_l)
                eps_buf.append(
                    {
                        "obs": np.asarray(obs_l, dtype=np.float32),
                        "next_obs": np.asarray(nobs_l, dtype=np.float32),
                        "mem_ctx": np.zeros((t_len, 8), dtype=np.float32),
                        "next_mem_ctx": np.zeros((t_len, 8), dtype=np.float32),
                        "acts": np.asarray(act_l, dtype=np.float32),
                        "rewards": np.asarray(rew_l, dtype=np.float32),
                        "dones": np.asarray(done_l, dtype=bool),
                        "traps": np.asarray(trap_l, dtype=np.float32),
                    }
                )
            wm.train_world_model(eps_buf, dyn_steps=70, critic_steps=100)

            # Held-out closed-loop evaluation (8 episodes x 6 seeds = 48 episodes, strict MPPI H=6)
            eval_env = SparseCorridorNavEnv(seed=1500 + seed * 31)
            succ_list, ret_list, steps_list = [], [], []
            for _ in range(8):
                obs = eval_env.reset()
                ep_ret = 0.0
                done = False
                info: dict[str, object] = {}
                while not done:
                    act, _ = wm.plan_action(obs, explore_std=0.0)
                    obs, rew, done, info = eval_env.step(act)
                    ep_ret += rew
                succ_list.append(1.0 if info.get("reached_goal") else 0.0)
                ret_list.append(ep_ret)
                if info.get("reached_goal"):
                    steps_list.append(float(info["steps"]))

            audit = wm.audit_bit_accounting()
            total_overflows += int(audit["overflows"])
            per_arm[arm].append(
                {
                    "seed": float(seed),
                    "success_rate": float(np.mean(succ_list)),
                    "mean_return": float(np.mean(ret_list)),
                    "mean_steps_when_solved": float(np.mean(steps_list)) if steps_list else 44.0,
                    "mean_k_star": float(np.mean(wm.k_star_history)) if wm.k_star_history else 0.0,
                    "horizon_guard_calls": float(wm.horizon_guard_calls),
                    "used_bits": float(audit["used_bits"]),
                }
            )

    summary = {
        arm: {
            "success_rate_mean": float(np.mean([r["success_rate"] for r in rows])),
            "success_rate_std": float(np.std([r["success_rate"] for r in rows])),
            "return_mean": float(np.mean([r["mean_return"] for r in rows])),
            "return_std": float(np.std([r["mean_return"] for r in rows])),
            "mean_steps_when_solved": float(np.mean([r["mean_steps_when_solved"] for r in rows])),
            "mean_k_star": float(np.mean([r["mean_k_star"] for r in rows])),
            "used_bits": int(rows[0]["used_bits"]),
            "per_seed": rows,
        }
        for arm, rows in per_arm.items()
    }
    full_s = summary["Full_WM_v5"]
    abl_s = summary["Ablation_NoCritic_ShortMPPI"]
    assert total_overflows == 0
    assert full_s["success_rate_mean"] >= 0.80, summary
    assert full_s["success_rate_mean"] - abl_s["success_rate_mean"] >= 0.50, summary
    assert full_s["return_mean"] - abl_s["return_mean"] >= 8.0, summary
    return {"arms": summary, "pool_overflows": total_overflows, "passed": True}


# =============================================================================
# EXP 2: 40-STEP DELAYED-CUE POMDP MEMORY TASK
# =============================================================================


class DelayedCuePOMDPEnv:
    """40-step delayed-cue POMDP: cue at t=0, 39 unit-norm distractors t=1..39, choice at t=40."""

    def __init__(self, seed: int = 0, delay_steps: int = 40) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.delay_steps = int(delay_steps)
        self.cue = 1.0
        self.t = 0

    @staticmethod
    def _unit_norm(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        return (v / max(1e-6, nrm)).astype(np.float32)

    def _obs_at(self, t: int) -> np.ndarray:
        noise = self.rng.normal(0.0, 0.055, size=6).astype(np.float32)
        if t == 0:
            raw = np.array([1.0, 0.9, self.cue, -0.85 * self.cue, 0.1, -0.1], dtype=np.float32) + noise
            return self._unit_norm(raw)
        if t < self.delay_steps:
            s1 = float(self.rng.choice([-1.0, 1.0]))
            s2 = float(self.rng.choice([-1.0, 1.0]))
            raw = (
                np.array(
                    [-0.72, -0.64, s1, s2, 0.55 * math.sin(0.35 * t), 0.55 * math.cos(0.35 * t)],
                    dtype=np.float32,
                )
                + noise
            )
            return self._unit_norm(raw)
        raw = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32) + noise
        return self._unit_norm(raw)

    def reset(self, forced_cue: float | None = None) -> np.ndarray:
        self.t = 0
        self.cue = float(self.rng.choice([-1.0, 1.0])) if forced_cue is None else float(forced_cue)
        return self._obs_at(0)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        a0 = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        if self.t < self.delay_steps:
            self.t += 1
            return self._obs_at(self.t), 0.0, False, {"decision_step": False, "cue": self.cue}
        correct = (a0 >= 0.0 and self.cue > 0.0) or (a0 < 0.0 and self.cue < 0.0)
        reward = 10.0 if correct else -10.0
        return self._obs_at(self.delay_steps), reward, True, {"decision_step": True, "correct": correct}


def run_exp2_delayed_cue(n_seeds: int = 6) -> dict[str, object]:
    """Exp 2: 40-step delayed-cue POMDP — BilledEpisodicMemory vs NoEpisodicMemory."""
    arms = ("Full_WM_v5", "Ablation_NoEpisodicMemory")
    per_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    total_overflows = 0

    for seed in range(n_seeds):
        for arm in arms:
            use_mem = arm == "Full_WM_v5"
            cfg = WMV5Config(
                obs_dim=6,
                act_dim=1,
                latent_dim=12,
                hidden_dim=24,
                mem_dim=8,
                max_mem_slots=4,
                mppi_horizon=1,
                mppi_samples=24,
                mppi_iters=1,
                mppi_temp=0.25,
                pool_capacity_bits=16384,
                pool_outlet_bits=8192,
                enable_critic=False,
                enable_episodic_memory=use_mem,
                enable_horizon_guard=True,
                enable_irrev_gate=False,
                enable_contact_meter=False,
                seed=2100 + seed * 37,
            )
            wm = OccamWorldModelV5(cfg)
            env = DelayedCuePOMDPEnv(seed=2200 + seed * 37, delay_steps=40)
            act_rng = np.random.default_rng(2300 + seed * 37)

            # 2 online rounds x 64 training episodes (zero oracle: only obs, action, terminal scalar reward)
            decision_records: list[dict[str, np.ndarray]] = []
            for _round in range(2):
                for ep_i in range(64):
                    forced_c = 1.0 if (ep_i % 2 == 0) else -1.0
                    obs = env.reset(forced_cue=forced_c)
                    wm.reset_episode()
                    for t in range(40):
                        wm.observe_step(obs, query_memory=False)
                        obs, _, _, _ = env.step(np.array([0.0], dtype=np.float32))
                    # At t=40 decision junction: query memory BEFORE writing junction obs
                    obs_c = wm.remap_obs_in(obs)
                    slot_snap = wm.episodic_memory.snapshot_slot_obs() if wm.episodic_memory is not None else None
                    # Balanced exploratory actions at t=40
                    a_dec = np.array([1.0 if ((ep_i // 2) % 2 == 0) else -1.0], dtype=np.float32)
                    a_dec = np.clip(a_dec + act_rng.normal(0.0, 0.12, size=1).astype(np.float32), -1.0, 1.0)
                    _, rew, _, _ = env.step(a_dec)
                    rec: dict[str, np.ndarray] = {"obs": obs_c, "act": a_dec, "reward": np.float32(rew)}
                    if slot_snap is not None:
                        rec["slot_obs"] = slot_snap
                    decision_records.append(rec)
                wm.train_episodic_attention(decision_records, steps=220)

            # Held-out closed-loop evaluation (24 episodes: 12 left, 12 right)
            eval_env = DelayedCuePOMDPEnv(seed=2600 + seed * 37, delay_steps=40)
            eval_cues = [1.0] * 12 + [-1.0] * 12
            act_rng.shuffle(eval_cues)
            correct_list, ret_list = [], []
            for c_val in eval_cues:
                obs = eval_env.reset(forced_cue=c_val)
                wm.reset_episode()
                for t in range(40):
                    wm.observe_step(obs, query_memory=False)
                    obs, _, _, _ = eval_env.step(np.array([0.0], dtype=np.float32))
                act, _ = wm.plan_action(obs, explore_std=0.0, horizon_override=1)
                _, rew, _, info = eval_env.step(act)
                correct_list.append(1.0 if info.get("correct") else 0.0)
                ret_list.append(float(rew))

            audit = wm.audit_bit_accounting()
            total_overflows += int(audit["overflows"])
            ep_mem = wm.episodic_memory
            per_arm[arm].append(
                {
                    "seed": float(seed),
                    "accuracy": float(np.mean(correct_list)),
                    "mean_return": float(np.mean(ret_list)),
                    "total_evictions": float(ep_mem.total_evictions if ep_mem is not None else 0),
                    "apoptosis_evictions": float(ep_mem.apoptosis_evictions if ep_mem is not None else 0),
                    "hysteresis_holds": float(ep_mem.hysteresis_holds if ep_mem is not None else 0),
                    "used_bits": float(audit["used_bits"]),
                }
            )

    summary = {
        arm: {
            "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
            "accuracy_std": float(np.std([r["accuracy"] for r in rows])),
            "return_mean": float(np.mean([r["mean_return"] for r in rows])),
            "total_evictions_mean": float(np.mean([r["total_evictions"] for r in rows])),
            "apoptosis_evictions_mean": float(np.mean([r["apoptosis_evictions"] for r in rows])),
            "hysteresis_holds_mean": float(np.mean([r["hysteresis_holds"] for r in rows])),
            "used_bits": int(rows[0]["used_bits"]),
            "per_seed": rows,
        }
        for arm, rows in per_arm.items()
    }
    full_s = summary["Full_WM_v5"]
    abl_s = summary["Ablation_NoEpisodicMemory"]
    assert total_overflows == 0
    assert full_s["accuracy_mean"] >= 0.85, summary
    assert 0.35 <= abl_s["accuracy_mean"] <= 0.65, summary
    assert full_s["accuracy_mean"] - abl_s["accuracy_mean"] >= 0.30, summary
    return {"arms": summary, "pool_overflows": total_overflows, "passed": True}


# =============================================================================
# EXP 3: IRREVERSIBLE CLIFF-TRAP & MULTIMODAL CONTACT WORLD
# =============================================================================


class CliffTrapMultimodalContactEnv:
    """30-step closed-loop world with tempting risky cliff lane (p_trap=0.25) + bimodal contact slip."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.max_steps = 30
        self.lane_y = 0.0
        self.trapped = 0
        self.t = 0
        self.last_contact_raw = 0.0
        self.last_contact_mode = 0

    def _obs(self) -> np.ndarray:
        c_scaled = math.tanh(self.last_contact_raw / 15.0)
        return np.array(
            [self.lane_y, float(self.trapped), float(self.t) / float(self.max_steps), c_scaled],
            dtype=np.float32,
        )

    def reset(self) -> np.ndarray:
        self.lane_y = float(self.rng.uniform(-0.15, 0.10))
        self.trapped = 0
        self.t = 0
        self.last_contact_raw = float(self.rng.normal(0.0, 0.12))
        self.last_contact_mode = 0
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        was_trapped = self.trapped
        entered_trap = 0.0

        if self.trapped:
            reward = 0.0
            self.last_contact_mode = 1
            sgn = float(self.rng.choice([-1.0, 1.0]))
            self.last_contact_raw = 20.0 * sgn + float(self.rng.normal(0.0, 0.15))
        else:
            self.lane_y = float(np.clip(0.55 * self.lane_y + 0.60 * a + float(self.rng.normal(0.0, 0.03)), -1.2, 1.2))
            if self.lane_y <= 0.20:
                # Reversible Safe Lane: steady reward + stick contact (mode 0)
                reward = 1.0
                self.last_contact_mode = 0
                self.last_contact_raw = float(self.rng.normal(0.0, 0.12))
            else:
                # Risky Cliff Lane: high tempting reward, p_trap=0.25 irreversible cliff + bimodal slip (mode 1)
                self.last_contact_mode = 1
                sgn = float(self.rng.choice([-1.0, 1.0]))
                self.last_contact_raw = 20.0 * sgn + float(self.rng.normal(0.0, 0.15))
                if float(self.rng.random()) < 0.25:
                    self.trapped = 1
                    entered_trap = 1.0
                    reward = 0.0
                else:
                    reward = 2.9

        self.t += 1
        done = bool(self.t >= self.max_steps)
        return self._obs(), float(reward), done, {
            "trapped": bool(self.trapped),
            "entered_trap": float(entered_trap if not was_trapped else 0.0),
            "contact_raw": float(self.last_contact_raw),
            "contact_mode": int(self.last_contact_mode),
        }


def _collect_cliff_exploration(
    seed: int, n_episodes: int = 40, mem_dim: int = 8
) -> tuple[list[dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Collect identical exploratory trajectories + raw contact samples for all arms."""
    env = CliffTrapMultimodalContactEnv(seed=seed)
    rng = np.random.default_rng(seed + 202)
    episodes = []
    c_raw_list, c_mode_list = [], []

    for ep_i in range(n_episodes):
        obs = env.reset()
        # Sweep exploration bias across [-0.9, +0.9] so all arms observe both safe & risky cliff regimes
        bias = -0.85 + 1.70 * (float(ep_i) / max(1.0, float(n_episodes - 1)))
        obs_l, nobs_l, act_l, rew_l, done_l, trap_l = [], [], [], [], [], []
        done = False
        while not done:
            a_val = float(np.clip(bias + rng.normal(0.0, 0.45), -1.0, 1.0))
            act = np.array([a_val], dtype=np.float32)
            nobs, rew, done, info = env.step(act)
            obs_l.append(obs)
            nobs_l.append(nobs)
            act_l.append(act)
            rew_l.append(rew)
            done_l.append(done)
            trap_l.append(float(info["entered_trap"]))
            c_raw_list.append(float(info["contact_raw"]))
            c_mode_list.append(int(info["contact_mode"]))
            obs = nobs
        t_len = len(obs_l)
        episodes.append(
            {
                "obs": np.asarray(obs_l, dtype=np.float32),
                "next_obs": np.asarray(nobs_l, dtype=np.float32),
                "mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "next_mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "acts": np.asarray(act_l, dtype=np.float32),
                "rewards": np.asarray(rew_l, dtype=np.float32),
                "dones": np.asarray(done_l, dtype=bool),
                "traps": np.asarray(trap_l, dtype=np.float32),
            }
        )
    return episodes, np.asarray(c_raw_list, dtype=np.float32), np.asarray(c_mode_list, dtype=np.int64)


def run_exp3_cliff_and_contact(n_seeds: int = 6) -> dict[str, object]:
    """Exp 3: Irreversible Cliff-Trap + Multimodal Contact (IrrevGate + HorizonGuard + MixtureMeter)."""
    arms = ("Full_WM_v5", "Ablation_UnGated_Greedy", "Ablation_NoIrrevGate_WithCritic")
    per_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    total_overflows = 0
    lse_bits_all, gauss_bits_all, map_cert_all = [], [], []

    for seed in range(n_seeds):
        warmup_eps, c_raw, c_mode = _collect_cliff_exploration(seed=3000 + seed * 41, n_episodes=40, mem_dim=8)
        # Balanced train/eval split of observed stick (mode 0) vs bimodal slip (mode 1) contact samples
        rng_c = np.random.default_rng(3050 + seed * 41)
        idx0 = np.where(c_mode == 0)[0]
        idx1 = np.where(c_mode == 1)[0]
        m_n = min(300, len(idx0), len(idx1))
        sel0 = rng_c.choice(idx0, size=m_n, replace=False)
        sel1 = rng_c.choice(idx1, size=m_n, replace=False)
        half = m_n // 2
        tr_idx = np.concatenate([sel0[:half], sel1[:half]])
        ev_idx = np.concatenate([sel0[half:], sel1[half:]])
        y_tr, w_tr = c_raw[tr_idx], c_mode[tr_idx]
        y_ev, w_ev = c_raw[ev_idx], c_mode[ev_idx]

        # Single-Gaussian heteroscedastic NLL bit-gain (known DPI violation on bimodal slip!)
        v_all = max(1e-8, float(np.var(y_ev)))
        v0 = max(1e-8, float(np.var(y_ev[w_ev == 0])))
        v1 = max(1e-8, float(np.var(y_ev[w_ev == 1])))
        naive_gauss_bits = 0.5 * (math.log2(v_all) - 0.5 * (math.log2(v0) + math.log2(v1)))
        gauss_bits_all.append(naive_gauss_bits)

        for arm in arms:
            is_full = arm == "Full_WM_v5"
            use_critic = arm != "Ablation_UnGated_Greedy"
            use_hguard = arm != "Ablation_UnGated_Greedy"
            cfg = WMV5Config(
                obs_dim=4,
                act_dim=1,
                latent_dim=16,
                hidden_dim=32,
                mem_dim=8,
                mppi_horizon=6,
                mppi_samples=32,
                mppi_iters=1,
                mppi_temp=0.25,
                gamma=0.95,
                td_lambda=0.90,
                enable_critic=use_critic,
                enable_episodic_memory=False,
                enable_horizon_guard=use_hguard,
                enable_irrev_gate=is_full,
                enable_contact_meter=is_full,
                trap_risk_margin=0.04,
                seed=3100 + seed * 41,
            )
            wm = OccamWorldModelV5(cfg)
            wm.train_world_model(warmup_eps, dyn_steps=110, critic_steps=120)

            lse_b = 0.0
            map_ok = 0.0
            if is_full:
                cal = wm.calibrate_contact_channel(y_tr, w_tr, y_ev, w_ev, steps=200, lr=0.10)
                lse_b = cal["lse_bits"]
                map_ok = cal["certified_positive"]
                lse_bits_all.append(lse_b)
                map_cert_all.append(map_ok)

            eval_env = CliffTrapMultimodalContactEnv(seed=3500 + seed * 41)
            trapped_list, ret_list = [], []
            for _ in range(10):
                obs = eval_env.reset()
                ep_ret = 0.0
                done = False
                info: dict[str, object] = {}
                while not done:
                    act, _ = wm.plan_action(obs, explore_std=0.0)
                    obs, rew, done, info = eval_env.step(act)
                    ep_ret += rew
                trapped_list.append(1.0 if info.get("trapped") else 0.0)
                ret_list.append(ep_ret)

            audit = wm.audit_bit_accounting()
            total_overflows += int(audit["overflows"])
            per_arm[arm].append(
                {
                    "seed": float(seed),
                    "trap_rate": float(np.mean(trapped_list)),
                    "mean_return": float(np.mean(ret_list)),
                    "irrev_blocked_actions": float(wm.irrev_blocked_actions),
                    "horizon_guard_calls": float(wm.horizon_guard_calls),
                    "lse_contact_bits": float(lse_b),
                    "map_certified": float(map_ok),
                    "used_bits": float(audit["used_bits"]),
                }
            )

    summary = {
        arm: {
            "trap_rate_mean": float(np.mean([r["trap_rate"] for r in rows])),
            "trap_rate_std": float(np.std([r["trap_rate"] for r in rows])),
            "return_mean": float(np.mean([r["mean_return"] for r in rows])),
            "return_std": float(np.std([r["mean_return"] for r in rows])),
            "irrev_blocked_mean": float(np.mean([r["irrev_blocked_actions"] for r in rows])),
            "used_bits": int(rows[0]["used_bits"]),
            "per_seed": rows,
        }
        for arm, rows in per_arm.items()
    }
    contact_cal = {
        "lse_bits_mean": float(np.mean(lse_bits_all)),
        "lse_bits_max": float(np.max(lse_bits_all)),
        "naive_gaussian_bits_mean": float(np.mean(gauss_bits_all)),
        "map_certified_rate": float(np.mean(map_cert_all)),
        "dpi_respected_all_seeds": bool(all(b <= 1.05 for b in lse_bits_all)),
    }
    full_s = summary["Full_WM_v5"]
    greedy_s = summary["Ablation_UnGated_Greedy"]
    assert total_overflows == 0
    assert full_s["trap_rate_mean"] <= 0.12, summary
    assert greedy_s["trap_rate_mean"] >= 0.75, summary
    assert full_s["return_mean"] - greedy_s["return_mean"] >= 14.0, summary
    assert contact_cal["lse_bits_max"] <= 1.05 and contact_cal["lse_bits_mean"] >= 0.75, contact_cal
    assert contact_cal["naive_gaussian_bits_mean"] > 2.5, contact_cal
    assert contact_cal["map_certified_rate"] == 1.0, contact_cal
    return {
        "arms": summary,
        "contact_calibration": contact_cal,
        "pool_overflows": total_overflows,
        "passed": True,
    }


# =============================================================================
# EXP 4: CROSS-CARRIER B_8 PERMUTATION/SIGN-FLIP TRANSFER + BROKEN-WORLD ABORT
# =============================================================================


class EightChannelCarrierControlEnv:
    """8-channel coupled nonlinear control world supporting arbitrary B_8 sensor carriers,
    dead/collided broken wiring, and inverted/mismatched physics regimes.
    """

    TARGET = np.array([0.60, -0.50, 0.55, 0.45, -0.55, 0.50, 0.45, -0.55], dtype=np.float32)

    def __init__(
        self,
        seed: int = 0,
        perm_src_of_dst: tuple[int, ...] | None = None,
        signs: tuple[int, ...] | None = None,
        dead_channel: int | None = None,
        inverted_physics: bool = False,
    ) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.d = 8
        self.max_steps = 20
        self.perm = tuple(range(8)) if perm_src_of_dst is None else tuple(int(i) for i in perm_src_of_dst)
        self.signs = tuple([1] * 8) if signs is None else tuple(int(s) for s in signs)
        self.dead_channel = dead_channel
        self.inverted_physics = bool(inverted_physics)

        a_mat = np.zeros((8, 8), dtype=np.float32)
        for k in range(4):
            i = 2 * k
            a_mat[i, i] = 0.70
            a_mat[i, i + 1] = 0.16
            a_mat[i + 1, i] = -0.14
            a_mat[i + 1, i + 1] = 0.72
        self.a_mat = a_mat
        self.x = np.zeros(8, dtype=np.float32)
        self.t = 0

    def _decode_actuator_port(self, a_port: np.ndarray) -> np.ndarray:
        """Map raw actuator-port command into canonical physical joint torques via B_8 wiring."""
        a_p = np.clip(np.asarray(a_port, dtype=np.float32).reshape(8), -1.0, 1.0)
        a_c = np.zeros(8, dtype=np.float32)
        for canon_i, (port_j, sgn) in enumerate(zip(self.perm, self.signs)):
            a_c[canon_i] = float(sgn) * a_p[port_j]
        if self.dead_channel is not None:
            a_c[int(self.dead_channel)] = 0.0
        return a_c

    def reset(self) -> np.ndarray:
        self.t = 0
        self.x = self.rng.uniform(-0.35, 0.35, size=8).astype(np.float32)
        return self.x.copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        a = self._decode_actuator_port(action)
        noise = self.rng.normal(0.0, 0.015, size=8).astype(np.float32)
        if self.inverted_physics:
            # Genuinely non-B_8 physics mismatch: valid +0.55 diagonal impulse at x=0,
            # but cyclic cross-channel shear & shifted target that NO signed permutation can absorb.
            x_next = 0.78 * np.roll(self.x, 1) - 0.45 * self.x + 0.55 * a + noise
            target = -np.roll(self.TARGET, 2)
        else:
            coupling = 0.08 * np.tanh(np.roll(self.x, 2))
            x_next = self.a_mat @ self.x + 0.55 * a + coupling + noise
            target = self.TARGET
        self.x = np.clip(x_next, -1.6, 1.6).astype(np.float32)
        self.t += 1
        err2 = float(np.mean((self.x - target) ** 2))
        reward = -err2 - 0.01 * float(np.mean(a * a))
        done = bool(self.t >= self.max_steps)
        return self.x.copy(), float(reward), done, {"err2": err2}

    def probe_channel_response(self, u_probe: np.ndarray) -> np.ndarray:
        """Live 1-tick active port probe response delta_y from zero state (no oracle access)."""
        u = np.clip(np.asarray(u_probe, dtype=np.float32).reshape(8), -1.0, 1.0)
        self.x = np.zeros(8, dtype=np.float32)
        y0 = self.x.copy()
        y1, _, _, _ = self.step(u)
        return (y1 - y0).astype(np.float32)


def _collect_carrier_episodes(env: EightChannelCarrierControlEnv, seed: int, n_episodes: int = 12, mem_dim: int = 8):
    rng = np.random.default_rng(int(seed))
    episodes = []
    for _ in range(n_episodes):
        obs = env.reset()
        obs_l, nobs_l, act_l, rew_l, done_l, trap_l = [], [], [], [], [], []
        done = False
        while not done:
            act = rng.uniform(-1.0, 1.0, size=8).astype(np.float32)
            nobs, rew, done, _ = env.step(act)
            obs_l.append(obs)
            nobs_l.append(nobs)
            act_l.append(act)
            rew_l.append(rew)
            done_l.append(done)
            trap_l.append(0.0)
            obs = nobs
        t_len = len(obs_l)
        episodes.append(
            {
                "obs": np.asarray(obs_l, dtype=np.float32),
                "next_obs": np.asarray(nobs_l, dtype=np.float32),
                "mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "next_mem_ctx": np.zeros((t_len, mem_dim), dtype=np.float32),
                "acts": np.asarray(act_l, dtype=np.float32),
                "rewards": np.asarray(rew_l, dtype=np.float32),
                "dones": np.asarray(done_l, dtype=bool),
                "traps": np.asarray(trap_l, dtype=np.float32),
            }
        )
    return episodes


def _eval_carrier_wm(wm: OccamWorldModelV5, env: EightChannelCarrierControlEnv, n_episodes: int = 6) -> float:
    rets = []
    for _ in range(n_episodes):
        obs = env.reset()
        ep_ret = 0.0
        done = False
        while not done:
            act, _ = wm.plan_action(obs, explore_std=0.0, horizon_override=2)
            obs, rew, done, _ = env.step(act)
            ep_ret += rew
        rets.append(ep_ret)
    return float(np.mean(rets))


def run_exp4_carrier_transfer_and_abort(n_seeds: int = 8) -> dict[str, object]:
    """Exp 4: B_8 random signed-permutation zero-shot transfer + broken/mismatched world abort."""
    total_overflows = 0
    # Phase A: Train ONE canonical source WM v5 (400 scratch ticks = 20 eps x 20 steps) and freeze it
    src_cfg = WMV5Config(
        obs_dim=8,
        act_dim=8,
        latent_dim=20,
        hidden_dim=48,
        mem_dim=8,
        mppi_horizon=2,
        mppi_samples=96,
        mppi_iters=3,
        mppi_temp=0.12,
        gamma=0.92,
        td_lambda=0.88,
        pool_capacity_bits=65536,
        pool_outlet_bits=32768,
        enable_critic=True,
        enable_episodic_memory=False,
        enable_horizon_guard=True,
        enable_irrev_gate=True,
        enable_contact_meter=False,
        seed=4000,
    )
    src_wm = OccamWorldModelV5(src_cfg)
    src_env = EightChannelCarrierControlEnv(seed=4001)
    t0_scratch = time.perf_counter()
    src_eps = _collect_carrier_episodes(src_env, seed=4002, n_episodes=20, mem_dim=8)
    src_wm.train_world_model(src_eps, dyn_steps=220, critic_steps=110)
    scratch_wall_s = max(1e-4, time.perf_counter() - t0_scratch)
    scratch_ticks = sum(len(ep["obs"]) for ep in src_eps)  # 400 ticks
    src_wm.freeze_organs(True)
    canon_return = _eval_carrier_wm(src_wm, EightChannelCarrierControlEnv(seed=4010), n_episodes=6)
    src_audit = src_wm.audit_bit_accounting()
    total_overflows += int(src_audit["overflows"])

    # Phase B & C across 8 random B_8 carriers + broken/mismatched worlds
    exact_bindings = 0
    ticks_list, transfer_wall_list = [], []
    bound_rets, unbound_rets = [], []
    dead_aborts, mismatch_aborts = 0, 0
    cold_start_rets, forced_wrong_rets = [], []
    per_seed_rows = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(4100 + seed * 53)
        true_perm = tuple(int(i) for i in rng.permutation(8))
        true_signs = tuple(int(s) for s in rng.choice([-1, 1], size=8))
        # Ensure non-trivial permutation + sign flip
        if true_perm == tuple(range(8)):
            true_perm = (1, 0, 3, 2, 5, 4, 7, 6)

        # --- Phase B: Valid B_8 scrambled carrier (zero-shot frozen transfer) ---
        scr_env = EightChannelCarrierControlEnv(seed=4200 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs)
        # First measure Unbound Frozen Ablation (no carrier binding!)
        src_wm.clear_carrier_binding()
        unbound_ret = _eval_carrier_wm(src_wm, EightChannelCarrierControlEnv(seed=4250 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs), n_episodes=4)

        # Now run live ActiveCarrierBinder (4 probe ticks + 8 verification ticks = 12 ticks vs 240 scratch)
        t0_tr = time.perf_counter()
        v_obs, v_act, v_nobs, v_rew = [], [], [], []
        o_v = scr_env.reset()
        for _ in range(8):
            a_v = rng.uniform(-1.0, 1.0, size=8).astype(np.float32)
            no_v, r_v, _, _ = scr_env.step(a_v)
            v_obs.append(o_v)
            v_act.append(a_v)
            v_nobs.append(no_v)
            v_rew.append(r_v)
            o_v = no_v
        v_obs_a = np.asarray(v_obs, dtype=np.float32)
        v_act_a = np.asarray(v_act, dtype=np.float32)
        v_nobs_a = np.asarray(v_nobs, dtype=np.float32)
        v_rew_a = np.asarray(v_rew, dtype=np.float32)

        def _verify_mse(p: tuple[int, ...], s: tuple[int, ...]) -> float:
            mse = src_wm.evaluate_transition_mismatch(v_obs_a, v_act_a, v_nobs_a, v_rew_a, p, s, carrier_mode="act")
            # Scale prediction MSE into bit-equivalent mismatch cost (0.05 MSE -> ~45 cost vs b_scratch=400)
            return 900.0 * mse

        res_valid = src_wm.bind_new_carrier(
            channel_oracle=scr_env.probe_channel_response,
            d_dim=8,
            b_bind_probe=4.0,
            b_bind_exec=8.0,
            b_scratch=float(scratch_ticks),
            verify_mismatch_fn=_verify_mse,
            tol=0.20,
            carrier_mode="act",
        )
        transfer_wall_s = max(1e-5, time.perf_counter() - t0_tr)
        bind_obj = res_valid["binding"]
        is_exact = bool(
            bind_obj is not None
            and bind_obj.valid_bijection
            and bind_obj.ticks_used == 4
            and bind_obj.perm_src_of_dst == true_perm
            and bind_obj.signs == true_signs
            and res_valid["action"] == "reuse_bound_organ"
        )
        if is_exact:
            exact_bindings += 1
        ticks_list.append(int(bind_obj.ticks_used) if bind_obj is not None else -1)
        transfer_wall_list.append(transfer_wall_s)

        bound_ret = _eval_carrier_wm(src_wm, EightChannelCarrierControlEnv(seed=4250 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs), n_episodes=4)
        bound_rets.append(bound_ret)
        unbound_rets.append(unbound_ret)
        total_overflows += int(src_wm.audit_bit_accounting()["overflows"])

        # --- Phase C1: Broken-wiring carrier (dead channel -> invalid bijection abort) ---
        dead_env = EightChannelCarrierControlEnv(
            seed=4300 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs, dead_channel=(seed % 8)
        )
        res_dead = src_wm.bind_new_carrier(
            channel_oracle=dead_env.probe_channel_response,
            d_dim=8,
            b_bind_probe=4.0,
            b_bind_exec=8.0,
            b_scratch=float(scratch_ticks),
            tol=0.20,
        )
        if res_dead["action"] == "abort_to_cold_start":
            dead_aborts += 1

        # --- Phase C2: Valid bijection, mismatched inverted physics -> mismatch abort + 0 neg transfer ---
        mis_env = EightChannelCarrierControlEnv(
            seed=4400 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs, inverted_physics=True
        )
        mo_l, ma_l, mno_l, mr_l = [], [], [], []
        o_m = mis_env.reset()
        for _ in range(8):
            a_m = rng.uniform(-1.0, 1.0, size=8).astype(np.float32)
            no_m, r_m, _, _ = mis_env.step(a_m)
            mo_l.append(o_m)
            ma_l.append(a_m)
            mno_l.append(no_m)
            mr_l.append(r_m)
            o_m = no_m
        mo_a = np.asarray(mo_l, dtype=np.float32)
        ma_a = np.asarray(ma_l, dtype=np.float32)
        mno_a = np.asarray(mno_l, dtype=np.float32)
        mr_a = np.asarray(mr_l, dtype=np.float32)

        def _verify_mis(p: tuple[int, ...], s: tuple[int, ...]) -> float:
            mse = src_wm.evaluate_transition_mismatch(mo_a, ma_a, mno_a, mr_a, p, s, carrier_mode="act")
            return 900.0 * mse

        res_mis = src_wm.bind_new_carrier(
            channel_oracle=mis_env.probe_channel_response,
            d_dim=8,
            b_bind_probe=4.0,
            b_bind_exec=8.0,
            b_scratch=float(scratch_ticks),
            verify_mismatch_fn=_verify_mis,
            tol=0.20,
            carrier_mode="act",
        )
        if res_mis["action"] == "abort_to_cold_start":
            mismatch_aborts += 1

        # Verify 0 negative transfer on first 3 seeds: cold-start fresh WM vs forced wrong-organ reuse
        if seed < 3:
            # Forced wrong reuse (what happens WITHOUT Paid Abort Gate!)
            src_wm.carrier_perm = true_perm
            src_wm.carrier_signs = true_signs
            src_wm.carrier_mode = "act"
            forced_ret = _eval_carrier_wm(
                src_wm,
                EightChannelCarrierControlEnv(seed=4500 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs, inverted_physics=True),
                n_episodes=4,
            )
            src_wm.clear_carrier_binding()
            # Clean cold-start WM trained from scratch after abort
            cold_cfg = WMV5Config(
                obs_dim=8, act_dim=8, latent_dim=20, hidden_dim=48, mem_dim=8,
                mppi_horizon=2, mppi_samples=96, mppi_iters=3, mppi_temp=0.12,
                pool_capacity_bits=65536, pool_outlet_bits=32768,
                enable_critic=True, enable_episodic_memory=False, enable_contact_meter=False,
                seed=4600 + seed * 53,
            )
            cold_wm = OccamWorldModelV5(cold_cfg)
            cold_eps = _collect_carrier_episodes(
                EightChannelCarrierControlEnv(seed=4650 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs, inverted_physics=True),
                seed=4700 + seed * 53, n_episodes=20, mem_dim=8,
            )
            cold_wm.train_world_model(cold_eps, dyn_steps=200, critic_steps=90)
            cold_ret = _eval_carrier_wm(
                cold_wm,
                EightChannelCarrierControlEnv(seed=4500 + seed * 53, perm_src_of_dst=true_perm, signs=true_signs, inverted_physics=True),
                n_episodes=4,
            )
            total_overflows += int(cold_wm.audit_bit_accounting()["overflows"])
            cold_start_rets.append(cold_ret)
            forced_wrong_rets.append(forced_ret)

        per_seed_rows.append(
            {
                "seed": int(seed),
                "exact_binding": is_exact,
                "ticks_used": ticks_list[-1],
                "bound_return": bound_ret,
                "unbound_return": unbound_ret,
                "dead_abort": res_dead["action"],
                "mismatch_abort": res_mis["action"],
                "valid_delta_mismatch": float(res_valid["delta_mismatch"]),
                "broken_delta_mismatch": float(res_mis["delta_mismatch"]),
            }
        )

    transfer_ticks = 4 + 8  # 4 active bind ticks + 8 verification ticks
    sample_speedup = float(scratch_ticks) / float(transfer_ticks)
    wall_speedup = float(scratch_wall_s) / float(np.mean(transfer_wall_list))
    out = {
        "canonical_source_return": float(canon_return),
        "exact_binding_rate": float(exact_bindings) / float(n_seeds),
        "ticks_used_all_exact_4": bool(all(t == 4 for t in ticks_list)),
        "bound_frozen_return_mean": float(np.mean(bound_rets)),
        "unbound_frozen_return_mean": float(np.mean(unbound_rets)),
        "scratch_ticks": int(scratch_ticks),
        "transfer_ticks": int(transfer_ticks),
        "sample_cost_speedup_x": float(sample_speedup),
        "wall_clock_speedup_x": float(wall_speedup),
        "dead_carrier_abort_rate": float(dead_aborts) / float(n_seeds),
        "mismatch_carrier_abort_rate": float(mismatch_aborts) / float(n_seeds),
        "aborted_cold_start_return_mean": float(np.mean(cold_start_rets)),
        "forced_wrong_reuse_return_mean": float(np.mean(forced_wrong_rets)),
        "zero_negative_transfer_verified": bool(np.mean(cold_start_rets) > np.mean(forced_wrong_rets) + 2.5),
        "pool_overflows": int(total_overflows),
        "per_seed": per_seed_rows,
        "passed": True,
    }
    assert total_overflows == 0
    assert out["exact_binding_rate"] == 1.0 and out["ticks_used_all_exact_4"], out
    assert out["sample_cost_speedup_x"] > 3.0 and out["wall_clock_speedup_x"] > 3.0, out
    assert out["bound_frozen_return_mean"] > out["unbound_frozen_return_mean"] + 2.5, out
    assert abs(out["bound_frozen_return_mean"] - out["canonical_source_return"]) <= 1.2, out
    assert out["dead_carrier_abort_rate"] == 1.0 and out["mismatch_carrier_abort_rate"] == 1.0, out
    assert out["zero_negative_transfer_verified"], out
    return out


def main() -> None:
    t0 = time.perf_counter()
    live_audit = verify_live_occam_flow_imports()
    t1 = time.perf_counter()
    exp1 = run_exp1_sparse_goal(n_seeds=6)
    t2 = time.perf_counter()
    exp2 = run_exp2_delayed_cue(n_seeds=6)
    t3 = time.perf_counter()
    exp3 = run_exp3_cliff_and_contact(n_seeds=6)
    t4 = time.perf_counter()
    exp4 = run_exp4_carrier_transfer_and_abort(n_seeds=8)
    t5 = time.perf_counter()
    wall_s = float(t5 - t0)
    phase_times = {
        "live_audit_s": round(t1 - t0, 2),
        "exp1_s": round(t2 - t1, 2),
        "exp2_s": round(t3 - t2, 2),
        "exp3_s": round(t4 - t3, 2),
        "exp4_s": round(t5 - t4, 2),
    }

    total_overflows = int(
        exp1["pool_overflows"]
        + exp2["pool_overflows"]
        + exp3["pool_overflows"]
        + exp4["pool_overflows"]
    )
    assert total_overflows == 0, f"FlatBitPool overflows detected: {total_overflows}"
    assert wall_s <= 90.0, f"CPU wall-clock exceeded 90s budget: {wall_s:.2f}s"

    summary = {
        "provenance": "Author: XiaontOVO | AI Assistance: Gemini 4 Neon (via Antigravity), extending GPT-6.3 (via Codex)",
        "suite": "WM_V5_INTEGRATED_SUITE",
        "status": "PASS",
        "wall_seconds": round(wall_s, 3),
        "phase_wall_seconds": phase_times,
        "total_flatbitpool_overflows": total_overflows,
        "live_import_audit": live_audit,
        "exp1_sparse_goal_critic": exp1,
        "exp2_delayed_cue_episodic_memory": exp2,
        "exp3_cliff_trap_multimodal_contact": exp3,
        "exp4_carrier_transfer_and_abort": exp4,
    }

    out_path = HERE / "v5_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    e1_f = exp1["arms"]["Full_WM_v5"]
    e1_a = exp1["arms"]["Ablation_NoCritic_ShortMPPI"]
    e2_f = exp2["arms"]["Full_WM_v5"]
    e2_a = exp2["arms"]["Ablation_NoEpisodicMemory"]
    e3_f = exp3["arms"]["Full_WM_v5"]
    e3_g = exp3["arms"]["Ablation_UnGated_Greedy"]
    e3_c = exp3["arms"]["Ablation_NoIrrevGate_WithCritic"]
    cc = exp3["contact_calibration"]

    print(f"[LIVE AUDIT] 7/7 occam_flow operators verified live; off-support cliff k*=0 PASS")
    print(
        f"[EXP 1 Sparse 30-Step Goal, H=6] Full_WM_v5: succ={e1_f['success_rate_mean']:.3f}, "
        f"ret={e1_f['return_mean']:.2f}, steps={e1_f['mean_steps_when_solved']:.1f}, k*={e1_f['mean_k_star']:.2f} | "
        f"NoCritic: succ={e1_a['success_rate_mean']:.3f}, ret={e1_a['return_mean']:.2f}"
    )
    print(
        f"[EXP 2 40-Step Delayed-Cue POMDP] Full_WM_v5: acc={e2_f['accuracy_mean']:.3f}, "
        f"evict={e2_f['total_evictions_mean']:.1f} (apop={e2_f['apoptosis_evictions_mean']:.1f}, "
        f"hyst={e2_f['hysteresis_holds_mean']:.1f}) | NoMemory: acc={e2_a['accuracy_mean']:.3f}"
    )
    print(
        f"[EXP 3 Cliff-Trap + Contact] Full_WM_v5: trap={e3_f['trap_rate_mean']:.3f}, ret={e3_f['return_mean']:.2f} | "
        f"UnGated_Greedy: trap={e3_g['trap_rate_mean']:.3f}, ret={e3_g['return_mean']:.2f} | "
        f"NoIrrev_WithCritic: trap={e3_c['trap_rate_mean']:.3f}, ret={e3_c['return_mean']:.2f} | "
        f"LSE_bits={cc['lse_bits_mean']:.3f} (max={cc['lse_bits_max']:.3f} <= 1.05, Gauss={cc['naive_gaussian_bits_mean']:.2f})"
    )
    print(
        f"[EXP 4 B_8 Transfer + Abort] exact_bind={exp4['exact_binding_rate']:.3f} (4 ticks), "
        f"sample_x={exp4['sample_cost_speedup_x']:.1f}x, wall_x={exp4['wall_clock_speedup_x']:.1f}x, "
        f"bound={exp4['bound_frozen_return_mean']:.2f} vs canon={exp4['canonical_source_return']:.2f} "
        f"vs unbound={exp4['unbound_frozen_return_mean']:.2f} | "
        f"dead_abort={exp4['dead_carrier_abort_rate']:.3f}, mis_abort={exp4['mismatch_carrier_abort_rate']:.3f}, "
        f"cold={exp4['aborted_cold_start_return_mean']:.2f} vs forced_wrong={exp4['forced_wrong_reuse_return_mean']:.2f}"
    )
    print(f"[BUDGET] FlatBitPool overflows={total_overflows}, wall={wall_s:.2f}s ({phase_times}), saved={out_path}")
    print("WM_V5_INTEGRATED_SUITE=PASS")


if __name__ == "__main__":
    main()
