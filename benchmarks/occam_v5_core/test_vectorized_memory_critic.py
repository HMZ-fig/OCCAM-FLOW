"""Cold Verification Suite for OCCAM-FLOW v5 Vectorized Memory & Critic Arenas.

Tests 4 end-to-end engineering contracts with ZERO privileged oracle inside agents
and strict Layer 1 `FlatBitPool` + synchronous `D_out` accounting (`0` overflows):
  1. Delayed-Cue 32-Step POMDP (`VectorizedEpisodicArena` vs NoMemory) + `C35`
     selective low-salience consolidation under tight `D_out`.
  2. Vectorized `recall_batch` Speedup Benchmark (`B=128`, `max_slots=256`,
     `d_key=16`) vs Python-loop `BilledEpisodicCell` (exact numerical match + >=3x).
  3. 30-Step Sparse Goal (`VectorizedTDLambdaCritic` tabular vs `H=8` NoCritic MPPI).
  4. Continuous-State 2D `TD(lambda)` Bootstrapping (`mode="neural"`) with smooth
     value convergence (MSE cut >= 5x) and exact `int4` freeze + `D_out` flush.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from occam_flow.v5.immutable_kernel import ImmutableKernel  # noqa: E402
from occam_flow.v5.vectorized_memory_critic import (  # noqa: E402
    VectorizedEpisodicArena,
    VectorizedTDLambdaCritic,
)
from occam_flow.v5.world_model_v5 import BilledEpisodicCell  # noqa: E402


# =============================================================================
# TEST 1: DELAYED-CUE 32-STEP POMDP + C35 SELECTIVE CONSOLIDATION
# =============================================================================


def test_1_delayed_cue_pomdp_and_c35() -> dict:
    """96-episode 32-step Delayed-Cue POMDP (Arena vs NoMemory) + C35 D_out consolidation."""
    g = torch.Generator().manual_seed(101)
    d_key = 16
    delay_steps = 32
    n_episodes = 128

    kernel = ImmutableKernel(capacity_bits=16_384, outlet_bits=1_024, seed=101)
    arena = VectorizedEpisodicArena(
        kernel=kernel,
        d_key=d_key,
        max_slots=16,  # Strictly smaller than delay_steps=32 -> forces salience eviction!
        bits_per_slot=128,
        value_dtype=torch.long,
        device="cpu",
    )

    arena_correct = 0
    nomem_correct = 0
    for ep in range(n_episodes):
        cue_label = int(torch.randint(0, 2, (1,), generator=g).item())
        cue_key = torch.randn(d_key, generator=g)
        cue_key = cue_key / (cue_key.norm() + 1e-8)

        # t = 0: High-salience cue observation (salience observable from port signal energy)
        cue_salience = 3.5 + float(torch.rand(1, generator=g).item())
        stored_cue = arena.store(cue_key, cue_label, salience=cue_salience)
        assert stored_cue is True

        # t = 1..31: 31 low-salience distractors with random misleading labels
        for _ in range(delay_steps - 1):
            d_key_vec = torch.randn(d_key, generator=g)
            d_key_vec = d_key_vec / (d_key_vec.norm() + 1e-8)
            d_label = int(torch.randint(0, 2, (1,), generator=g).item())
            d_sal = 0.15 + 0.65 * float(torch.rand(1, generator=g).item())
            arena.store(d_key_vec, d_label, salience=d_sal)

        # t = 32: Noisy query without label
        query = cue_key + 0.08 * torch.randn(d_key, generator=g)
        pred_vals, pred_scores = arena.recall_batch(query.unsqueeze(0))
        pred_arena = int(pred_vals[0].item())
        assert float(pred_scores[0].item()) > 1.0
        if pred_arena == cue_label:
            arena_correct += 1

        # NoMemory baseline: stateless linear sign on query (independent of random cue_label)
        pred_nomem = 1 if float(query.sum().item()) >= 0.0 else 0
        if pred_nomem == cue_label:
            nomem_correct += 1

        arena.clear_all_sync()
        assert arena.num_valid == 0 and kernel.used_bits == 0

    arena.assert_pool_sync()
    arena_acc = arena_correct / n_episodes
    nomem_acc = nomem_correct / n_episodes
    assert arena_acc >= 0.98, f"Arena accuracy {arena_acc:.4f} < 0.98"
    assert 0.35 <= nomem_acc <= 0.65, f"NoMemory accuracy {nomem_acc:.4f} unexpected"
    assert kernel.overflow_attempts == 0

    # Part 1B: C35 selective consolidation under tight D_out (outlet=512 -> max 4 slots/tick)
    k_c35 = ImmutableKernel(capacity_bits=16_384, outlet_bits=512, seed=202)
    arena_c35 = VectorizedEpisodicArena(
        kernel=k_c35,
        d_key=d_key,
        max_slots=64,
        bits_per_slot=128,
        value_dtype=torch.long,
        device="cpu",
    )
    n_high = 16
    n_low = 48
    high_keys = torch.randn(n_high, d_key, generator=g)
    high_keys = high_keys / (high_keys.norm(dim=-1, keepdim=True) + 1e-8)
    high_labels = torch.randint(0, 8, (n_high,), generator=g)

    for i in range(n_high):
        assert arena_c35.store(high_keys[i], int(high_labels[i].item()), salience=3.0 + 0.1 * i)
    for j in range(n_low):
        dk = torch.randn(d_key, generator=g)
        dk = dk / (dk.norm() + 1e-8)
        assert arena_c35.store(dk, int(j % 8), salience=0.10 + 0.015 * j)

    assert arena_c35.num_valid == 64 and k_c35.used_bits == 64 * 128
    evicted = arena_c35.consolidate_low_salience(threshold=1.5)
    assert evicted == n_low, f"Expected {n_low} evicted, got {evicted}"
    assert arena_c35.num_valid == n_high
    assert arena_c35.last_consolidation_ticks == 12  # 48 slots / 4 per tick
    assert k_c35.used_bits == n_high * 128
    assert k_c35.overflow_attempts == 0
    arena_c35.assert_pool_sync()

    recalled_high, _ = arena_c35.recall_batch(high_keys)
    high_retention_acc = float((recalled_high == high_labels).float().mean().item())
    assert high_retention_acc == 1.0, f"High-salience retention {high_retention_acc} != 1.0"

    # Part 1C: Continuous float value_dtype verification
    k_cont = ImmutableKernel(capacity_bits=4_096, outlet_bits=512, seed=303)
    arena_cont = VectorizedEpisodicArena(k_cont, d_key=4, max_slots=8, bits_per_slot=128, value_dtype=torch.float32)
    c_keys = torch.eye(4)
    c_vals = torch.tensor([1.25, -2.5, 3.75, 0.5], dtype=torch.float32)
    for i in range(4):
        assert arena_cont.store(c_keys[i], float(c_vals[i].item()), salience=2.0)
    c_pred, _ = arena_cont.recall_batch(c_keys)
    assert torch.allclose(c_pred, c_vals, atol=1e-6)
    assert k_cont.overflow_attempts == 0

    return {
        "passed": True,
        "episodes": n_episodes,
        "delay_steps": delay_steps,
        "arena_accuracy": round(arena_acc, 4),
        "nomem_accuracy": round(nomem_acc, 4),
        "c35_evicted_low_salience": evicted,
        "c35_retained_high_salience": arena_c35.num_valid,
        "c35_high_recall_accuracy": high_retention_acc,
        "c35_sync_dout_ticks": arena_c35.last_consolidation_ticks,
        "overflow_attempts": kernel.overflow_attempts + k_c35.overflow_attempts + k_cont.overflow_attempts,
    }


# =============================================================================
# TEST 2: VECTORIZED SPEEDUP BENCHMARK (B=128, max_slots=256, d_key=16)
# =============================================================================


def test_2_vectorized_speedup_benchmark() -> dict:
    """Exact numerical match & CPU wall-clock speedup vs Python-loop BilledEpisodicCell."""
    g = torch.Generator().manual_seed(404)
    b_queries = 128
    max_slots = 256
    d_key = 16
    bits_per_slot = 128

    k_py = ImmutableKernel(capacity_bits=65_536, outlet_bits=4_096, seed=1)
    k_vec = ImmutableKernel(capacity_bits=65_536, outlet_bits=4_096, seed=1)
    cell = BilledEpisodicCell(k_py, bits_per_slot=bits_per_slot, max_slots=max_slots)
    arena = VectorizedEpisodicArena(
        k_vec, d_key=d_key, max_slots=max_slots, bits_per_slot=bits_per_slot, value_dtype=torch.long, device="cpu"
    )

    keys = torch.randn(max_slots, d_key, generator=g)
    vals = torch.randint(0, 32, (max_slots,), generator=g)
    sals = 0.5 + 3.0 * torch.rand(max_slots, generator=g)

    for i in range(max_slots):
        k_row = keys[i].tolist()
        v_i = int(vals[i].item())
        s_i = float(sals[i].item())
        assert cell.store(k_row, v_i, salience=s_i) is True
        assert arena.store(keys[i], v_i, salience=s_i) is True

    assert k_py.used_bits == k_vec.used_bits == max_slots * bits_per_slot
    assert k_py.overflow_attempts == 0 and k_vec.overflow_attempts == 0
    arena.assert_pool_sync()

    queries = torch.randn(b_queries, d_key, generator=g)
    queries_list = queries.tolist()

    # Exact numerical agreement check
    py_out = [cell.recall(q) for q in queries_list]
    py_vals = torch.tensor([v for v, _ in py_out], dtype=torch.long)
    py_scores = torch.tensor([sc for _, sc in py_out], dtype=torch.float32)

    vec_vals, vec_scores = arena.recall_batch(queries)
    exact_val_match = bool(torch.equal(vec_vals, py_vals))
    max_score_diff = float((vec_scores - py_scores).abs().max().item())
    assert exact_val_match, "Vectorized recall_batch values diverged from BilledEpisodicCell"
    assert max_score_diff < 1e-5, f"Max score diff {max_score_diff} >= 1e-5"

    # Fair wall-clock timing (warmup + 40 timed batches; queries_list pre-converted)
    for _ in range(3):
        _ = [cell.recall(q) for q in queries_list]
        _ = arena.recall_batch(queries)

    n_iters = 40
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = [cell.recall(q) for q in queries_list]
    t_py = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(n_iters):
        _ = arena.recall_batch(queries)
    t_vec = time.perf_counter() - t1

    speedup = t_py / max(1e-9, t_vec)
    assert speedup >= 3.0, f"Speedup {speedup:.2f}x < 3.0x"

    return {
        "passed": True,
        "batch_queries": b_queries,
        "max_slots": max_slots,
        "d_key": d_key,
        "exact_value_match": exact_val_match,
        "max_score_abs_diff": round(max_score_diff, 8),
        "python_loop_ms_per_batch": round(1000.0 * t_py / n_iters, 4),
        "vectorized_ms_per_batch": round(1000.0 * t_vec / n_iters, 4),
        "speedup_x": round(speedup, 2),
        "overflow_attempts": k_py.overflow_attempts + k_vec.overflow_attempts,
    }


# =============================================================================
# TEST 3: 30-STEP SPARSE GOAL (TABULAR TD-LAMBDA CRITIC VS H=8 NOCRITIC MPPI)
# =============================================================================


class Sparse30StepChainEnv:
    """30-step sparse-goal discrete corridor: start=0, terminal goal=30 (+20.0), effort=-0.01."""

    def __init__(self, goal_state: int = 30, max_steps: int = 45) -> None:
        self.goal_state = int(goal_state)
        self.n_states = self.goal_state + 1
        self.max_steps = int(max_steps)
        self.state = 0
        self.t = 0

    def reset(self) -> int:
        self.state = 0
        self.t = 0
        return self.state

    def step(self, action_idx: int) -> tuple[int, float, bool, dict]:
        # action_idx in {0: -1, 1: 0, 2: +1}
        delta = int(action_idx) - 1
        nxt = max(0, min(self.goal_state, self.state + delta))
        self.state = nxt
        self.t += 1
        reached = self.state == self.goal_state
        reward = (-0.01 if delta != 0 else 0.0) + (20.0 if reached else 0.0)
        done = bool(reached or self.t >= self.max_steps)
        return self.state, float(reward), done, {"reached_goal": reached, "steps": self.t}


def _collect_chain_exploration(seed: int, n_episodes: int = 64, max_steps: int = 45) -> dict:
    """Unbiased directional-drift exploration batch [B, T] (shared identically by both arms)."""
    g = torch.Generator().manual_seed(seed)
    env = Sparse30StepChainEnv(goal_state=30, max_steps=max_steps)
    states = torch.zeros((n_episodes, max_steps), dtype=torch.long)
    actions = torch.zeros((n_episodes, max_steps), dtype=torch.long)
    rewards = torch.zeros((n_episodes, max_steps), dtype=torch.float32)
    next_states = torch.zeros((n_episodes, max_steps), dtype=torch.long)
    dones = torch.zeros((n_episodes, max_steps), dtype=torch.bool)
    valid = torch.zeros((n_episodes, max_steps), dtype=torch.bool)

    for b in range(n_episodes):
        s = env.reset()
        # Symmetric spread of directional drift probabilities across episodes (no goal oracle)
        p_right = 0.05 + 0.90 * (b / max(1, n_episodes - 1))
        for t in range(max_steps):
            u = float(torch.rand(1, generator=g).item())
            if u < p_right:
                a = 2
            elif u < p_right + 0.10 * (1.0 - p_right):
                a = 1
            else:
                a = 0
            ns, r, done, _ = env.step(a)
            states[b, t] = s
            actions[b, t] = a
            rewards[b, t] = r
            next_states[b, t] = ns
            dones[b, t] = done
            valid[b, t] = True
            s = ns
            if done:
                break
    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "dones": dones,
        "valid": valid,
    }


def _fit_empirical_tabular_model(batch: dict, n_states: int, n_actions: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Learns 1-step (s, a) -> (next_state, mean_reward) strictly from exploration data (no oracle)."""
    trans_next = torch.arange(n_states, dtype=torch.long).unsqueeze(1).repeat(1, n_actions)
    trans_rew = torch.zeros((n_states, n_actions), dtype=torch.float32)
    counts = torch.zeros((n_states, n_actions), dtype=torch.float32)

    s_flat = batch["states"][batch["valid"]]
    a_flat = batch["actions"][batch["valid"]]
    r_flat = batch["rewards"][batch["valid"]]
    ns_flat = batch["next_states"][batch["valid"]]

    for i in range(int(s_flat.numel())):
        s = int(s_flat[i].item())
        a = int(a_flat[i].item())
        trans_next[s, a] = int(ns_flat[i].item())
        trans_rew[s, a] += float(r_flat[i].item())
        counts[s, a] += 1.0

    seen = counts > 0
    trans_rew[seen] = trans_rew[seen] / counts[seen]
    return trans_next, trans_rew


@torch.no_grad()
def _mppi_plan_discrete(
    state: int,
    trans_next: torch.Tensor,
    trans_rew: torch.Tensor,
    critic: VectorizedTDLambdaCritic | None,
    gamma: float,
    horizon: int,
    n_samples: int,
    gen: torch.Generator,
) -> int:
    """Vectorized H-step MPPI over discrete actions {0, 1, 2} with optional terminal critic."""
    # Sample K action sequences of length H
    act_seqs = torch.randint(0, 3, (n_samples, horizon), generator=gen, dtype=torch.long)
    cur_s = torch.full((n_samples,), int(state), dtype=torch.long)
    total_ret = torch.zeros((n_samples,), dtype=torch.float32)
    disc = 1.0
    for h in range(horizon):
        a_h = act_seqs[:, h]
        r_h = trans_rew[cur_s, a_h]
        total_ret = total_ret + disc * r_h
        cur_s = trans_next[cur_s, a_h]
        disc *= gamma

    if critic is not None:
        total_ret = total_ret + disc * critic.values_batch(cur_s)

    # MPPI softmax weighting over first-step actions {0, 1, 2}
    temp = 0.25
    adv = (total_ret - total_ret.max()) / temp
    weights = torch.softmax(adv, dim=0)
    a0_scores = torch.zeros(3, dtype=torch.float32)
    for a0 in range(3):
        mask = act_seqs[:, 0] == a0
        if bool(mask.any().item()):
            a0_scores[a0] = weights[mask].sum()
    return int(torch.argmax(a0_scores).item())


def test_3_sparse_goal_tabular_critic_vs_mppi() -> dict:
    """30-step sparse goal: VectorizedTDLambdaCritic (tabular) vs H=8 NoCritic MPPI."""
    seeds = (0, 1, 2, 3)
    eval_episodes_per_seed = 16
    gamma = 0.96
    horizon = 8

    critic_succ_total = 0
    nocritic_succ_total = 0
    total_eval = len(seeds) * eval_episodes_per_seed
    total_overflows = 0
    critic_bits_used = 0
    steps_solved: list[int] = []

    for sd in seeds:
        batch = _collect_chain_exploration(seed=500 + sd * 17, n_episodes=64, max_steps=45)
        trans_next, trans_rew = _fit_empirical_tabular_model(batch, n_states=31, n_actions=3)

        kernel = ImmutableKernel(capacity_bits=8_192, outlet_bits=1_024, seed=sd)
        critic = VectorizedTDLambdaCritic(
            kernel=kernel,
            mode="tabular",
            n_states=31,
            gamma=gamma,
            lam=0.88,
            lr=0.35,
            device="cpu",
        )
        assert critic.admit_to_pool() is True
        critic_bits_used = kernel.used_bits
        assert critic.values is not None and critic.values.is_contiguous()

        # Vectorized batched TD(lambda) training over [B=64, T=45]
        for _ in range(30):
            info = critic.update_episodes_batch(
                batch["states"],
                batch["rewards"],
                batch["next_states"],
                batch["dones"],
                valid_mask=batch["valid"],
            )
            assert info["updated"] is True

        assert kernel.overflow_attempts == 0 and kernel.assert_intact()

        # Controlled H=8 MPPI evaluation: Critic vs NoCritic
        for use_critic in (True, False):
            g_plan = torch.Generator().manual_seed(900 + sd * 31)
            for _ in range(eval_episodes_per_seed):
                env = Sparse30StepChainEnv(goal_state=30, max_steps=45)
                s = env.reset()
                done = False
                ep_info: dict = {}
                while not done:
                    a = _mppi_plan_discrete(
                        s,
                        trans_next,
                        trans_rew,
                        critic if use_critic else None,
                        gamma=gamma,
                        horizon=horizon,
                        n_samples=128,
                        gen=g_plan,
                    )
                    s, _, done, ep_info = env.step(a)
                if ep_info.get("reached_goal"):
                    if use_critic:
                        critic_succ_total += 1
                        steps_solved.append(int(ep_info["steps"]))
                    else:
                        nocritic_succ_total += 1
        total_overflows += kernel.overflow_attempts

    critic_sr = critic_succ_total / total_eval
    nocritic_sr = nocritic_succ_total / total_eval
    assert critic_sr >= 0.90, f"Tabular critic success {critic_sr:.4f} < 0.90"
    assert nocritic_sr == 0.0, f"NoCritic H=8 MPPI success {nocritic_sr:.4f} != 0.0"
    assert total_overflows == 0

    return {
        "passed": True,
        "seeds": len(seeds),
        "eval_episodes": total_eval,
        "mppi_horizon": horizon,
        "critic_success_rate": round(critic_sr, 4),
        "nocritic_success_rate": round(nocritic_sr, 4),
        "mean_steps_when_solved": round(sum(steps_solved) / max(1, len(steps_solved)), 2),
        "critic_billed_bits": critic_bits_used,
        "overflow_attempts": total_overflows,
    }


# =============================================================================
# TEST 4: CONTINUOUS-STATE 2D TD(LAMBDA) BOOTSTRAPPING (NEURAL + INT4 FREEZE)
# =============================================================================


@torch.no_grad()
def _simulate_continuous_2d_batch(
    init_states: torch.Tensor,
    max_steps: int,
    gamma: float,
    gen: torch.Generator,
) -> tuple[dict, torch.Tensor]:
    """Vectorized 2D continuous goal-reaching rollouts (agent sees only [B, T, 2] trajectories)."""
    b_size = int(init_states.shape[0])
    goal = torch.tensor([0.70, 0.45], dtype=torch.float32)
    goal_radius = 0.22

    states = torch.zeros((b_size, max_steps, 2), dtype=torch.float32)
    next_states = torch.zeros((b_size, max_steps, 2), dtype=torch.float32)
    rewards = torch.zeros((b_size, max_steps), dtype=torch.float32)
    dones = torch.zeros((b_size, max_steps), dtype=torch.bool)
    valid = torch.zeros((b_size, max_steps), dtype=torch.bool)
    mc_returns = torch.zeros((b_size,), dtype=torch.float32)

    cur = init_states.clone()
    alive = torch.ones((b_size,), dtype=torch.bool)
    disc = 1.0

    for t in range(max_steps):
        diff = goal.unsqueeze(0) - cur
        norm = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        act = (diff / norm + 0.25 * torch.randn((b_size, 2), generator=gen)).clamp(-1.0, 1.0)
        noise = 0.015 * torch.randn((b_size, 2), generator=gen)
        nxt = (cur + 0.14 * act + noise).clamp(-1.0, 1.0)

        dist = (nxt - goal.unsqueeze(0)).norm(dim=-1)
        reached = dist <= goal_radius
        rew = -0.005 * (act * act).sum(dim=-1) + reached.float()
        done_t = reached | (t == max_steps - 1)

        states[:, t, :] = cur
        next_states[:, t, :] = nxt
        rewards[:, t] = torch.where(alive, rew, torch.zeros_like(rew))
        dones[:, t] = torch.where(alive, done_t, torch.ones_like(done_t))
        valid[:, t] = alive
        mc_returns = mc_returns + disc * rewards[:, t]

        cur = torch.where(alive.unsqueeze(-1), nxt, cur)
        alive = alive & (~reached)
        disc *= gamma

    batch = {
        "states": states,
        "next_states": next_states,
        "rewards": rewards,
        "dones": dones,
        "valid": valid,
    }
    return batch, mc_returns


def test_4_continuous_neural_td_lambda_and_int4_freeze() -> dict:
    """Continuous 2D TD(lambda) neural critic convergence (MSE cut >= 5x) + exact int4 freeze."""
    gamma = 0.94
    max_steps = 25
    seeds = (0, 1, 2)

    # Held-out continuous evaluation states + Monte Carlo ground-truth V(s) (eval-only!)
    g_eval = torch.Generator().manual_seed(777)
    n_eval = 128
    n_mc = 32
    eval_states = torch.empty((n_eval, 2), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g_eval)
    eval_rep = eval_states.repeat_interleave(n_mc, dim=0)
    _, mc_rets = _simulate_continuous_2d_batch(eval_rep, max_steps=max_steps, gamma=gamma, gen=g_eval)
    v_true_eval = mc_rets.reshape(n_eval, n_mc).mean(dim=1)

    untrained_mses: list[float] = []
    trained_mses: list[float] = []
    frozen_mses: list[float] = []
    flush_ticks_list: list[int] = []
    total_overflows = 0
    plastic_bits_ref = 0
    frozen_bits_ref = 0
    max_post_freeze_drift = 0.0

    for sd in seeds:
        g_tr = torch.Generator().manual_seed(1200 + sd * 29)
        init_tr = torch.empty((160, 2), dtype=torch.float32).uniform_(-1.0, 1.0, generator=g_tr)
        tr_batch, _ = _simulate_continuous_2d_batch(init_tr, max_steps=max_steps, gamma=gamma, gen=g_tr)

        kernel = ImmutableKernel(capacity_bits=65_536, outlet_bits=4_096, seed=sd)
        critic = VectorizedTDLambdaCritic(
            kernel=kernel,
            mode="neural",
            state_dim=2,
            hidden_dim=24,
            gamma=gamma,
            lam=0.85,
            lr=0.004,
            lipschitz_cap=0.90,
            m_opt_bits=96,
            seed=2000 + sd,
            device="cpu",
        )
        assert critic.admit_to_pool() is True
        plastic_bits_ref = critic.plastic_bits
        frozen_bits_ref = critic.frozen_bits
        assert kernel.used_bits == critic.plastic_bits and kernel.overflow_attempts == 0

        mse_0 = float((critic.values_batch(eval_states) - v_true_eval).square().mean().item())
        untrained_mses.append(mse_0)

        mse_curve = [mse_0]
        for ep in range(60):
            upd = critic.update_episodes_batch(
                tr_batch["states"],
                tr_batch["rewards"],
                tr_batch["next_states"],
                tr_batch["dones"],
                valid_mask=tr_batch["valid"],
                n_grad_steps=1,
            )
            assert upd["updated"] is True
            if (ep + 1) in (10, 30, 60):
                mse_curve.append(float((critic.values_batch(eval_states) - v_true_eval).square().mean().item()))

        # Smooth convergence check: strictly decreasing from 0 -> 10 -> 30 -> 60
        assert mse_curve[3] < mse_curve[2] < mse_curve[1] < mse_curve[0], f"Non-smooth convergence: {mse_curve}"
        mse_fp32 = mse_curve[-1]
        trained_mses.append(mse_fp32)

        # Exact int4 freeze + synchronous D_out scratchpad flush
        f_info = critic.freeze_to_int4_()
        assert f_info["frozen"] is True and critic.frozen_int4 is True
        assert f_info["flush_ticks"] >= 1
        assert kernel.used_bits == critic.frozen_bits < critic.plastic_bits
        assert kernel.overflow_attempts == 0 and kernel.assert_intact()
        assert critic.organ is not None and all(not p.requires_grad for p in critic.organ.parameters())

        mse_int4 = float((critic.values_batch(eval_states) - v_true_eval).square().mean().item())
        frozen_mses.append(mse_int4)
        flush_ticks_list.append(int(f_info["flush_ticks"]))

        # Negative control: post-freeze update refused with 0.0 weight drift
        snap = [p.detach().clone() for p in critic.organ.parameters()]
        refused = critic.update_episodes_batch(
            tr_batch["states"], tr_batch["rewards"], tr_batch["next_states"], tr_batch["dones"]
        )
        assert refused["updated"] is False and refused["reason"] == "frozen_int4"
        drift = max(float((p.detach() - s).abs().max().item()) for p, s in zip(critic.organ.parameters(), snap))
        assert drift == 0.0
        max_post_freeze_drift = max(max_post_freeze_drift, drift)
        total_overflows += kernel.overflow_attempts

    # Negative control: tight FlatBitPool capacity rejects neural admit cleanly with 0 overflows
    k_tight = ImmutableKernel(capacity_bits=512, outlet_bits=256, seed=99)
    c_tight = VectorizedTDLambdaCritic(k_tight, mode="neural", state_dim=2, hidden_dim=24, m_opt_bits=96, seed=99)
    assert c_tight.admit_to_pool() is False
    assert k_tight.used_bits == 0 and k_tight.overflow_attempts == 0

    mean_untrained = sum(untrained_mses) / len(untrained_mses)
    mean_fp32 = sum(trained_mses) / len(trained_mses)
    mean_int4 = sum(frozen_mses) / len(frozen_mses)
    cut_fp32 = mean_untrained / max(1e-9, mean_fp32)
    cut_int4 = mean_untrained / max(1e-9, mean_int4)
    assert cut_fp32 >= 5.0, f"fp32 MSE cut {cut_fp32:.2f}x < 5.0x"
    assert cut_int4 >= 5.0, f"int4 MSE cut {cut_int4:.2f}x < 5.0x"
    assert total_overflows == 0

    return {
        "passed": True,
        "seeds": len(seeds),
        "eval_states": n_eval,
        "mean_mse_untrained": round(mean_untrained, 5),
        "mean_mse_trained_fp32": round(mean_fp32, 5),
        "mean_mse_frozen_int4": round(mean_int4, 5),
        "mse_cut_fp32_x": round(cut_fp32, 2),
        "mse_cut_frozen_int4_x": round(cut_int4, 2),
        "plastic_scratchpad_bits": plastic_bits_ref,
        "frozen_int4_bits": frozen_bits_ref,
        "bit_compression_x": round(plastic_bits_ref / max(1, frozen_bits_ref), 2),
        "flush_ticks_per_seed": flush_ticks_list,
        "post_freeze_max_weight_drift": max_post_freeze_drift,
        "tight_pool_fail_closed_zero_overflows": True,
        "overflow_attempts": total_overflows,
    }


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "test_1_delayed_cue_pomdp_and_c35": test_1_delayed_cue_pomdp_and_c35(),
        "test_2_vectorized_speedup_benchmark": test_2_vectorized_speedup_benchmark(),
        "test_3_sparse_goal_tabular_critic_vs_mppi": test_3_sparse_goal_tabular_critic_vs_mppi(),
        "test_4_continuous_neural_td_lambda_and_int4_freeze": test_4_continuous_neural_td_lambda_and_int4_freeze(),
    }
    report["wall_seconds"] = round(time.perf_counter() - t0, 4)
    report["all_passed"] = all(
        v["passed"] for k, v in report.items() if isinstance(v, dict)
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
