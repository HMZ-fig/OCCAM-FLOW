"""Empirical Axiom I-III Habitability Zone Scanner (Zero-GT, Raw Port Only).

Maps worlds across (causal SNR, spatial Nyquist, dynamical timescale ar,
reward sparsity, distractor load) onto the exact Track T-E Goldilocks Zone:
  - HABITABLE             (ready for autonomous growth)
  - HABITABLE_SPARSE_WARN (causal ok, but p_nz=0 -> needs exploration/curriculum)
  - MARGINAL_TIMESCALE    (ar below SNR floor or above Nyquist/horizon risk)
  - REFUSED_ZERO_CAUSAL   (heat death / pure noise -> strictly 0 neurons!)
"""
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
_V53_DIR = _HERE.parent / "latent_wm_6dof_v53"
_V54_DIR = _HERE.parent / "latent_wm_6dof_v54"
for _p in (str(_HERE), str(_V53_DIR), str(_V54_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import run_v53_harness as rh53  # noqa: E402
from occam_v55_unified import physical_invariant_gamma  # noqa: E402
from v54_common import AdaptiveRIPrCalibrator, PatchRIPrFirewall  # noqa: E402

SIGMA_Q = 1.0 / (255.0 * math.sqrt(12.0))


def scan_world(domain, task, action_repeat=2, distractor="Clean", seed=0):
    env = rh53.PixelDMControlEnv(
        domain, task, seed=seed, action_repeat=action_repeat, distractor_mode=distractor, shadow_size=0
    )
    dt_raw = float(env.env.physics.timestep())
    fw = PatchRIPrFirewall()
    cal_fn = lambda seed, n_bursts, burst_len: rh53.collect_firewall_calibration(
        env, seed=seed, n_bursts=n_bursts, burst_len=burst_len
    )
    rep = AdaptiveRIPrCalibrator(6, 36, 18).run(cal_fn, fw, seed=seed)

    # Raw port SNR & reward sparsity check (120 random/hold steps)
    rng = np.random.default_rng(seed + 77)
    f_prev = env.reset_hwc_f32()
    ctrl_diffs, hold_diffs, rews = [], [], []
    for k in range(120):
        is_ctrl = (k % 20) >= 10
        a = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32) if is_ctrl else np.zeros(env.act_dim, dtype=np.float32)
        f_cur, r = env.step_hwc_f32(a)
        rms = float(np.sqrt(np.mean((f_cur - f_prev) ** 2)))
        (ctrl_diffs if is_ctrl else hold_diffs).append(rms)
        rews.append(float(r))
        f_prev = f_cur

    ctrl_rms = float(np.mean(ctrl_diffs))
    hold_rms = float(np.mean(hold_diffs))
    snr_ctrl = ctrl_rms / SIGMA_Q
    p_nz = float(np.mean(np.asarray(rews) > 0.0))
    r_max_obs = float(np.max(rews))
    drej = (
        len(set(fw.quarantined_patches) & rh53.DECOY_PATCH_IDS_DEFAULT) / float(len(rh53.DECOY_PATCH_IDS_DEFAULT))
        if distractor == "NoisyTV_SwitchMirror"
        else None
    )
    gamma_p = physical_invariant_gamma(action_repeat)
    h_eff_sec = (action_repeat * dt_raw) / (1.0 - gamma_p)

    if rep["n_kept_total"] == 0:
        zone = "REFUSED_ZERO_CAUSAL"
    elif snr_ctrl < 3.0:
        zone = "MARGINAL_LOW_SNR"
    elif p_nz == 0.0:
        zone = "HABITABLE_SPARSE_WARN"
    else:
        zone = "HABITABLE"

    return {
        "world": f"{domain}/{task}",
        "distractor": distractor,
        "action_repeat": int(action_repeat),
        "dt_raw_ms": round(dt_raw * 1000.0, 1),
        "dt_ctrl_ms": round(action_repeat * dt_raw * 1000.0, 1),
        "gamma_phys": round(gamma_p, 5),
        "h_eff_sec": round(h_eff_sec, 2),
        "act_dim": int(env.act_dim),
        "kept_patches": int(rep["n_kept_total"]),
        "active_patches": int(rep["n_certified_active"]),
        "b_lambda": round(float(rep["b_lambda_certified"]), 4),
        "ad_transitions": int(rep.get("adaptive_transitions", 0)),
        "decoy_rej": drej,
        "ctrl_rms": round(ctrl_rms, 5),
        "hold_rms": round(hold_rms, 5),
        "snr_ctrl_vs_q": round(snr_ctrl, 1),
        "p_nz_early": round(p_nz, 3),
        "r_max_obs": round(r_max_obs, 4),
        "zone": zone,
    }


def main():
    configs = [
        ("cartpole", "swingup", 1, "Clean"),
        ("cartpole", "swingup", 2, "Clean"),
        ("cartpole", "swingup", 4, "Clean"),
        ("cartpole", "swingup", 4, "NoisyTV_SwitchMirror"),
        ("cartpole", "swingup", 4, "FullFrameRandomNoise"),
        ("cheetah", "run", 2, "Clean"),
        ("cheetah", "run", 4, "Clean"),
        ("cheetah", "run", 4, "NoisyTV_SwitchMirror"),
        ("walker", "walk", 2, "Clean"),
        ("reacher", "hard", 2, "Clean"),
    ]
    rows = []
    for d, t, ar, dist in configs:
        row = scan_world(d, t, action_repeat=ar, distractor=dist, seed=0)
        rows.append(row)
        print(
            f"{row['world']:18s} ar={ar} {dist:20s} | kept={row['kept_patches']:2d} act={row['active_patches']:2d} "
            f"drej={str(row['decoy_rej']):4s} snr={row['snr_ctrl_vs_q']:5.1f} p_nz={row['p_nz_early']:.2f} "
            f"dt={row['dt_ctrl_ms']:4.0f}ms g={row['gamma_phys']:.4f} | {row['zone']}",
            flush=True,
        )
    out = _HERE / "results" / "habitability_zone_map.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"SAVED {out}")


if __name__ == "__main__":
    main()
