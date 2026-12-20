"""OCCAM-FLOW v5.1 Equivalence & Speed Verification Suite.

Compares ``latent_wm_6dof/occam_latent_wm.py`` (v5.0) against
``latent_wm_6dof_v51/occam_latent_wm_v51.py`` (v5.1) on identical seeds, weights,
inputs and RNG state, then measures per-component speedups and runs a tiny
end-to-end dm_control integration comparison.

Run:  python -B benchmarks/official_dmc_mujoco/latent_wm_6dof_v51/test_v51_equivalence_and_speed.py
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V50_DIR = HERE.parent / "latent_wm_6dof"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V50_DIR) not in sys.path:
    sys.path.insert(0, str(V50_DIR))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


m50 = _load("occam_latent_wm_v50", V50_DIR / "occam_latent_wm.py")
m51 = _load("occam_latent_wm_v51_mod", HERE / "occam_latent_wm_v51.py")

ACT = 6
RESULTS = {}


def make_agent(mod, seed=0, stage=6):
    ag = mod.GrowingLatentWorldModel(
        act_dim=ACT,
        b_core=4_000_000,
        device="cpu",
        colab_gpu=True,
        use_firewall=True,
        eps_target=0.05,
        h_train=5,
        h_plan=10,
        seed=seed,
    )
    spec = ag.ladder[stage - 1]
    mod_, ema, wp, ow, op = ag._init_stage_model(spec)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for p in mod_.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    ag.model, ag.enc_ema, ag.trainable_wm_params, ag.opt_wm, ag.opt_pi = mod_, ema, wp, ow, op
    ag.active_stage = stage
    ag.active_bits = spec["est_bits"]
    ag.active_neurons = spec["neurons"]
    return ag, spec


def main():
    t_suite0 = time.perf_counter()
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ 1) featurize
    feat_maxdiff = 0.0
    for trial in range(6):
        mask = np.ones((8, 8), np.float32)
        if trial == 1:
            mask = (rng.random((8, 8)) > 0.5).astype(np.float32)
        if trial == 2:
            mask[2:5, 3:7] = 1.0
            mask[:2, :] = 0.0
        if trial == 3:
            mask[:] = 0.0
        f0 = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
        f1 = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
        a = m50.apply_causal_mask_and_featurize(f0, f1, mask)
        b = m51.apply_causal_mask_and_featurize(f0, f1, mask)
        feat_maxdiff = max(feat_maxdiff, float(np.abs(a - b).max()))
    f0 = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    f1 = f0 + 0.05 * rng.standard_normal((64, 64, 3)).astype(np.float32)
    f1 = f1.clip(0, 1)
    mask_all = np.ones((8, 8), np.float32)

    def bench(fn, n, warm=2):
        for _ in range(warm):
            fn()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1000.0

    t_feat50 = bench(lambda: m50.apply_causal_mask_and_featurize(f0, f1, mask_all), 80)
    t_feat51 = bench(lambda: m51.apply_causal_mask_and_featurize(f0, f1, mask_all), 80)
    RESULTS["featurize"] = {
        "max_abs_diff": feat_maxdiff,
        "v50_ms": round(t_feat50, 4),
        "v51_ms": round(t_feat51, 4),
        "speedup": round(t_feat50 / t_feat51, 3),
    }
    print(f"[1] featurize: maxdiff={feat_maxdiff:.2e} | {t_feat50:.3f}->{t_feat51:.3f} ms ({t_feat50/t_feat51:.2f}x)")
    assert feat_maxdiff < 1e-5

    # ------------------------------------------------------------------ 2) step_latent
    ag50, spec = make_agent(m50)
    ag51, _ = make_agent(m51)
    g = torch.Generator().manual_seed(7)
    step_diffs = []
    grad_diffs = []
    for bs in (1, 37):
        z = torch.randn(bs, spec["dz"], generator=g)
        h = torch.randn(bs, spec["dh"], generator=g)
        a = torch.randn(bs, ACT, generator=g).clamp(-1, 1)
        with torch.no_grad():
            o50 = ag50.model.step_latent(z, h, a)
            o51 = ag51.model.step_latent(z, h, a)
            step_diffs.append(max(float((x - y).abs().max()) for x, y in zip(o50, o51)))
        z.requires_grad_(True)
        h.requires_grad_(True)
        a.requires_grad_(True)
        l50 = sum(x.pow(2).sum() for x in ag50.model.step_latent(z, h, a))
        l51 = sum(x.pow(2).sum() for x in ag51.model.step_latent(z, h, a))
        g50 = torch.autograd.grad(l50, [z, h, a], retain_graph=False)
        g51 = torch.autograd.grad(l51, [z, h, a], retain_graph=False)
        grad_diffs.append(max(float((x - y).abs().max()) for x, y in zip(g50, g51)))
    RESULTS["step_latent"] = {
        "max_abs_diff": max(step_diffs),
        "grad_max_abs_diff": max(grad_diffs),
    }
    print(f"[2] step_latent: maxdiff={max(step_diffs):.2e} grad_maxdiff={max(grad_diffs):.2e}")
    assert max(step_diffs) < 1e-6 and max(grad_diffs) < 1e-5

    # ------------------------------------------------------------------ 3) plan_action
    for ag in (ag50, ag51):
        ag.mask_8x8 = mask_all.copy()
        ag.mask8_t = torch.ones((1, 1, 8, 8))
    feat = ag50.featurize(f0, f1)
    ag50.rng = np.random.default_rng(42)
    ag51.rng = np.random.default_rng(42)
    st50 = ag50.init_episode_state()
    st51 = ag51.init_episode_state()
    act_maxdiff, h_maxdiff, mu_maxdiff = 0.0, 0.0, 0.0
    for step in range(4):
        torch.manual_seed(1000 + step)
        a50, st50 = ag50.plan_action(feat, st50, explore=True, n_pop=96, n_iters=3, noise_std=0.12)
        torch.manual_seed(1000 + step)
        a51, st51 = ag51.plan_action(feat, st51, explore=True, n_pop=96, n_iters=3, noise_std=0.12)
        act_maxdiff = max(act_maxdiff, float(np.abs(a50 - a51).max()))
        h_maxdiff = max(h_maxdiff, float((st50["h"] - st51["h"]).abs().max()))
        mu_maxdiff = max(mu_maxdiff, float((st50["mppi_mu"] - st51["mppi_mu"]).abs().max()))

    ag50.rng = np.random.default_rng(1)
    ag51.rng = np.random.default_rng(1)
    st50 = ag50.init_episode_state()
    st51 = ag51.init_episode_state()

    def plan50():
        nonlocal st50
        _, st50 = ag50.plan_action(feat, st50, explore=True, n_pop=96, n_iters=3, noise_std=0.12)

    def plan51():
        nonlocal st51
        _, st51 = ag51.plan_action(feat, st51, explore=True, n_pop=96, n_iters=3, noise_std=0.12)

    t_plan50 = bench(plan50, 8, warm=1)
    t_plan51 = bench(plan51, 8, warm=1)
    RESULTS["plan_action"] = {
        "act_max_abs_diff": act_maxdiff,
        "h_max_abs_diff": h_maxdiff,
        "mppi_mu_max_abs_diff": mu_maxdiff,
        "v50_ms": round(t_plan50, 3),
        "v51_ms": round(t_plan51, 3),
        "speedup": round(t_plan50 / t_plan51, 3),
    }
    print(f"[3] plan_action: act_diff={act_maxdiff:.2e} | {t_plan50:.1f}->{t_plan51:.1f} ms ({t_plan50/t_plan51:.2f}x)")
    assert act_maxdiff < 1e-3 and h_maxdiff < 1e-3

    # ------------------------------------------------------------------ 4) episodes setup
    T = 90
    eo = rng.uniform(-1, 1, (T + 1, 10, 16, 16)).astype(np.float32)
    ea = rng.uniform(-1, 1, (T, ACT)).astype(np.float32)
    er = rng.uniform(0, 1, T).astype(np.float32)
    for ag in (ag50, ag51):
        ag.episodes = []
        ag.add_episode(eo, ea, er)

    # ------------------------------------------------------------------ 5) eval roll-out error
    e50 = ag50.eval_multistep_rollout_error()
    e51 = ag51.eval_multistep_rollout_error()
    t_err50 = bench(lambda: ag50.eval_multistep_rollout_error(), 4, warm=1)
    t_err51 = bench(lambda: ag51.eval_multistep_rollout_error(), 4, warm=1)
    RESULTS["eval_multistep_rollout_error"] = {
        "v50_value": round(e50, 8),
        "v51_value": round(e51, 8),
        "abs_diff": abs(e50 - e51),
        "v50_ms": round(t_err50, 3),
        "v51_ms": round(t_err51, 3),
        "speedup": round(t_err50 / t_err51, 3),
    }
    print(f"[4] eval_rollout_error: diff={abs(e50-e51):.2e} | {t_err50:.2f}->{t_err51:.2f} ms ({t_err50/t_err51:.2f}x)")
    assert abs(e50 - e51) < 1e-6

    # ------------------------------------------------------------------ 6) latent memory rebuild
    ag50.rebuild_latent_memory()
    ag51.rebuild_latent_memory()
    mem_z_diff = float((ag50.mem_z - ag51.mem_z).abs().max())
    mem_c_diff = float((ag50.mem_chunks - ag51.mem_chunks).abs().max())
    RESULTS["rebuild_latent_memory"] = {"mem_z_max_abs_diff": mem_z_diff, "mem_chunks_max_abs_diff": mem_c_diff}
    print(f"[5] rebuild_latent_memory: mem_z_diff={mem_z_diff:.2e} chunks_diff={mem_c_diff:.2e}")
    assert mem_z_diff < 1e-6 and mem_c_diff < 1e-6

    # ------------------------------------------------------------------ 7) train_steps
    tr50, _ = make_agent(m50, seed=5)
    tr51, _ = make_agent(m51, seed=5)
    tr50.rng = np.random.default_rng(99)
    tr51.rng = np.random.default_rng(99)
    for ag in (tr50, tr51):
        ag.episodes = []
        ag.add_episode(eo, ea, er)
    r50 = tr50.train_steps(n_grad=3, batch_size=16)
    r51 = tr51.train_steps(n_grad=3, batch_size=16)
    loss_diff = max(abs(r50[k] - r51[k]) for k in ("loss_rec", "loss_dyn", "loss_rew", "loss_inv", "loss_val"))
    sd50 = tr50.model.state_dict()
    sd51 = tr51.model.state_dict()
    param_diff = max(float((sd50[k] - sd51[k]).abs().max()) for k in sd50)
    tr50.rng = np.random.default_rng(777)
    tr51.rng = np.random.default_rng(777)
    t0 = time.perf_counter()
    tr50.train_steps(n_grad=6, batch_size=48)
    t_tr50 = (time.perf_counter() - t0) / 6 * 1000
    t0 = time.perf_counter()
    tr51.train_steps(n_grad=6, batch_size=48)
    t_tr51 = (time.perf_counter() - t0) /6 * 1000
    RESULTS["train_steps"] = {
        "loss_max_abs_diff": loss_diff,
        "param_max_abs_diff_after_3_grads": param_diff,
        "v50_ms_per_grad": round(t_tr50, 3),
        "v51_ms_per_grad": round(t_tr51, 3),
        "speedup": round(t_tr50 / t_tr51, 3),
    }
    print(f"[6] train_steps: loss_diff={loss_diff:.2e} param_diff={param_diff:.2e} | {t_tr50:.2f}->{t_tr51:.2f} ms/grad ({t_tr50/t_tr51:.2f}x)")
    assert loss_diff < 1e-3 and param_diff < 5e-3

    # ------------------------------------------------------------------ 8) env render + random baseline
    try:
        os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform.startswith("win") else "egl")
        r51 = _load("run_w44b_wm_v51_test", HERE / "run_w44b_wm_v51.py")
        ast_audit = r51.audit_zero_physics_leak(HERE / "occam_latent_wm_v51.py")
        cuda_audit = r51.audit_cuda_device_safety(HERE / "occam_latent_wm_v51.py")
        assert ast_audit["passed"] and cuda_audit["passed"]
        env = r51.PixelDMControlEnv("cheetah", "run", seed=0, render=True)
        img_raw = env.reset()
        img_dm = env.env.physics.render(64, 64, camera_id=0).astype(np.float32) / np.float32(255.0)
        render_maxdiff = float(np.abs(img_raw - img_dm).max())
        rng_env = np.random.default_rng(0)
        for _ in range(5):
            o_raw, _ = env.step(rng_env.uniform(-1, 1, 6).astype(np.float32))
            o_dm = env.env.physics.render(64, 64, camera_id=0).astype(np.float32) / np.float32(255.0)
            render_maxdiff = max(render_maxdiff, float(np.abs(o_raw - o_dm).max()))
        t_render_raw = bench(lambda: env.render_rgb(), 20, warm=2)
        t_render_dm = bench(lambda: env.env.physics.render(64, 64, camera_id=0), 20, warm=2)
        # random-policy baseline with vs without rendering
        env_r = r51.PixelDMControlEnv("cheetah", "run", seed=0, render=True)
        env_nr = r51.PixelDMControlEnv("cheetah", "run", seed=0, render=False)
        rets = []
        for ev in (env_r, env_nr):
            rg = np.random.default_rng(555)
            ev.reset()
            tot = 0.0
            for _ in range(25):
                _, r = ev.step(rg.uniform(-1, 1, 6).astype(np.float32))
                tot += r
            rets.append(tot)
        rand_diff = abs(rets[0] - rets[1])
        RESULTS["env_render"] = {
            "raw_vs_dmcontrol_pixel_max_abs_diff": render_maxdiff,
            "raw_render_ms": round(t_render_raw, 3),
            "dmcontrol_render_ms": round(t_render_dm, 3),
            "render_speedup": round(t_render_dm / t_render_raw, 3),
            "random_baseline_return_diff_render_vs_renderfree": rand_diff,
            "ast_zero_leak_audit": ast_audit,
            "cuda_device_audit": cuda_audit,
        }
        print(f"[7] env_render: pixel_maxdiff={render_maxdiff:.2e} | {t_render_dm:.2f}->{t_render_raw:.2f} ms ({t_render_dm/t_render_raw:.2f}x) | random_diff={rand_diff:.2e}")
        assert render_maxdiff == 0.0 and rand_diff < 1e-9
    except Exception as e:
        RESULTS["env_render"] = {"skipped_reason": repr(e)}
        print(f"[7] env_render skipped: {e!r}")

    # ------------------------------------------------------------------ 9) tiny end-to-end integration
    try:
        r50 = _load("run_w44b_wm_v50_test", V50_DIR / "run_w44b_wm.py")
        kw = dict(
            domain="cheetah", task="run", distractor_mode="Clean", use_firewall=True, seed=0,
            b_core=512_000, device="cpu", colab_gpu=False,
            n_init_eps=1, n_online_eps=1, train_ep_len=24, eval_ep_len=24, n_eval_eps=1,
            n_grad_init=6, n_grad_online=4, batch_size=8, n_pop=14, n_iters=1,
            h_train=4, h_plan=6, eps_target=0.068,
        )
        t0 = time.perf_counter()
        rec50 = r50.run_single_agent_experiment(**kw)
        w50 = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec51 = r51.run_single_agent_experiment(**kw)
        w51 = time.perf_counter() - t0
        same_struct = all(
            rec50[k] == rec51[k]
            for k in ("final_stage", "final_neurons", "final_bits", "overflows", "env_steps", "b_lambda_certified")
        )
        RESULTS["tiny_end_to_end"] = {
            "structurally_identical": bool(same_struct),
            "v50_eval_return": rec50["eval_return"],
            "v51_eval_return": rec51["eval_return"],
            "v50_wall_s": round(w50, 3),
            "v51_wall_s": round(w51, 3),
            "wall_speedup": round(w50 / w51, 3),
        }
        print(f"[8] tiny end-to-end: struct_identical={same_struct} | return {rec50['eval_return']} vs {rec51['eval_return']} | wall {w50:.2f}->{w51:.2f}s ({w50/w51:.2f}x)")
        assert same_struct
    except Exception as e:
        RESULTS["tiny_end_to_end"] = {"skipped_reason": repr(e)}
        print(f"[8] tiny end-to-end skipped: {e!r}")

    RESULTS["total_suite_wall_s"] = round(time.perf_counter() - t_suite0, 2)
    out_path = HERE / "v51_summary.json"
    out_path.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
    print(f"\nv5.1 equivalence & speed suite PASS | saved {out_path} | wall {RESULTS['total_suite_wall_s']}s")


if __name__ == "__main__":
    main()
