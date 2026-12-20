"""Axiom-I Universal Environment Port Protocol (WorldPort) + 5 Heterogeneous Worlds.

Strict Zero-GT Contract:
  Every environment behind WorldPort exposes ONLY:
    - obs_dim: int
    - action_dim: int
    - reset(seed: int) -> np.ndarray  (raw 1D float64 observation stream)
    - step(action: np.ndarray) -> np.ndarray  (raw 1D float64 observation stream)
  ZERO ground-truth poses, ZERO rewards, ZERO regime IDs, ZERO anomaly labels
  are ever returned to any learner, organ, or bank.
"""
from abc import ABC, abstractmethod
import math
import os
import sys
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

_EXTRA_PATHS = [p for p in os.environ.get("OCCAM_EXTRA_SYS_PATH", "").split(os.pathsep) if p]
for _p in reversed(_EXTRA_PATHS):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import pymunk  # noqa: E402


class WorldPort(ABC):
    """Axiom-I minimal interaction boundary: raw obs stream and action echo ONLY."""

    @property
    @abstractmethod
    def obs_dim(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def action_dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed: int) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def audit_world_port_contract(port: WorldPort, seed: int = 0) -> dict:
    """Verify strict Axiom-I zero-GT WorldPort contract on an environment instance."""
    obs0 = port.reset(seed)
    if not isinstance(obs0, np.ndarray) or obs0.shape != (port.obs_dim,):
        raise AssertionError(f"reset() violated obs_dim contract: {type(obs0)}")
    act = np.zeros(port.action_dim, dtype=np.float64)
    obs1 = port.step(act)
    if not isinstance(obs1, np.ndarray) or obs1.shape != (port.obs_dim,):
        raise AssertionError(f"step() violated obs_dim contract: {type(obs1)}")
    public_methods = {
        k for k in dir(port) if not k.startswith("_") and callable(getattr(port, k))
    }
    forbidden = {"get_gt", "ground_truth", "reward", "regime_id", "anomaly_label"}
    leaked = sorted(public_methods & forbidden)
    if leaked:
        raise AssertionError(f"Forbidden GT methods exposed on WorldPort: {leaked}")
    return {
        "obs_dim": int(port.obs_dim),
        "action_dim": int(port.action_dim),
        "obs0_shape": list(obs0.shape),
        "obs1_shape": list(obs1.shape),
        "leaked_methods": leaked,
        "contract_ok": True,
    }


class EnvA_PlanarRigid(WorldPort):
    """Real pymunk 7.2.0 coupled 2-body planar rigid pushing + STATIC+sensor decoy.

    Active physical channels (8): [x1, y1, vx1, vy1, x2, y2, vx2, vy2].
    Disconnected decoy channels (2): STATIC+sensor body position (exact 0.0 disp)
    plus independent autonomous flicker noise (zero causal dependence on actions).
    """

    def __init__(
        self,
        obs_noise: float = 0.008,
        force_gain: float = 12.0,
        space_damping: float = 0.72,
        n_substeps: int = 6,
        sub_dt: float = 1.0 / 30.0,
    ):
        self._obs_noise = float(obs_noise)
        self._force_gain = float(force_gain)
        self._space_damping = float(space_damping)
        self._n_substeps = int(n_substeps)
        self._sub_dt = float(sub_dt)
        self._rng = np.random.default_rng(0)
        self._space = None
        self._b1 = None
        self._b2 = None
        self._decoy_body = None
        self._decoy_init = (5.0, -5.0)
        self._max_disconnected_disp = 0.0
        self._decoy_phase = 0.0
        self._step_count = 0
        self._drift_angle_per_tick = 0.0
        self._drift_start_tick = 10**9
        self._drift_angle_acc = 0.0
        self.reset(0)

    @property
    def obs_dim(self) -> int:
        return 10

    @property
    def action_dim(self) -> int:
        return 2

    def _build_space(self):
        space = pymunk.Space()
        space.gravity = (0.0, 0.0)
        space.damping = self._space_damping

        b1 = pymunk.Body(mass=1.0, moment=pymunk.moment_for_circle(1.0, 0.0, 0.35))
        b1.position = (
            float(self._rng.uniform(-0.22, 0.22)),
            float(self._rng.uniform(-0.22, 0.22)),
        )
        b1.velocity = (
            float(self._rng.uniform(-0.15, 0.15)),
            float(self._rng.uniform(-0.15, 0.15)),
        )
        s1 = pymunk.Circle(b1, 0.35)
        s1.sensor = True
        space.add(b1, s1)

        b2 = pymunk.Body(mass=0.85, moment=pymunk.moment_for_circle(0.85, 0.0, 0.30))
        b2.position = (
            float(b1.position.x + self._rng.uniform(-0.2, 0.2)),
            float(b1.position.y + self._rng.uniform(-0.2, 0.2)),
        )
        b2.velocity = (
            float(self._rng.uniform(-0.1, 0.1)),
            float(self._rng.uniform(-0.1, 0.1)),
        )
        s2 = pymunk.Circle(b2, 0.30)
        s2.sensor = True
        space.add(b2, s2)

        # Disconnected Push-T style decoy block: BOTH STATIC AND sensor + reindex
        decoy_body = pymunk.Body(body_type=pymunk.Body.STATIC)
        decoy_body.position = self._decoy_init
        decoy_shape = pymunk.Poly.create_box(decoy_body, (0.8, 0.8))
        decoy_shape.sensor = True
        space.add(decoy_body, decoy_shape)
        space.reindex_shapes_for_body(decoy_body)

        self._space = space
        self._b1 = b1
        self._b2 = b2
        self._decoy_body = decoy_body

    def _raw_physical_state(self) -> np.ndarray:
        p1, v1 = self._b1.position, self._b1.velocity
        p2, v2 = self._b2.position, self._b2.velocity
        return np.array(
            [p1.x, p1.y, v1.x, v1.y, p2.x, p2.y, v2.x, v2.y], dtype=np.float64
        )

    def _observe(self) -> np.ndarray:
        phys = self._raw_physical_state()
        dp = self._decoy_body.position
        disp = math.hypot(dp.x - self._decoy_init[0], dp.y - self._decoy_init[1])
        if disp > self._max_disconnected_disp:
            self._max_disconnected_disp = disp
        # Decoy stream = STATIC body pos (0 disp) + autonomous action-independent wave
        d0 = (dp.x - self._decoy_init[0]) + 0.9 * math.sin(self._decoy_phase)
        d1 = (dp.y - self._decoy_init[1]) + 0.9 * math.cos(1.37 * self._decoy_phase)
        obs = np.concatenate([phys, np.array([d0, d1], dtype=np.float64)])
        if self._obs_noise > 0.0:
            obs = obs + self._rng.normal(0.0, self._obs_noise, size=obs.shape)
        return obs

    def _extra_substep_forces(self, p1, v1, p2, v2):
        return (0.0, 0.0), (0.0, 0.0)

    def reset(self, seed: int) -> np.ndarray:
        self._rng = np.random.default_rng(int(seed))
        self._decoy_phase = float(self._rng.uniform(0.0, 2.0 * math.pi))
        self._step_count = 0
        self._drift_angle_acc = 0.0
        self._build_space()
        return self._observe()

    def _step_physics(self, act_2d: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(act_2d, dtype=np.float64), -1.0, 1.0)
        if self._step_count >= self._drift_start_tick and self._drift_angle_per_tick != 0.0:
            self._drift_angle_acc += self._drift_angle_per_tick
            c, s = math.cos(self._drift_angle_acc), math.sin(self._drift_angle_acc)
            a = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1]], dtype=np.float64)
        fx_act = float(self._force_gain * a[0])
        fy_act = float(self._force_gain * a[1])
        k_c, c_c = 14.0, 2.0
        k_0, c_0 = 3.2, 1.2
        for _ in range(self._n_substeps):
            p1, v1 = self._b1.position, self._b1.velocity
            p2, v2 = self._b2.position, self._b2.velocity
            fcx = k_c * (p2.x - p1.x) + c_c * (v2.x - v1.x)
            fcy = k_c * (p2.y - p1.y) + c_c * (v2.y - v1.y)
            e1, e2 = self._extra_substep_forces(p1, v1, p2, v2)
            self._b1.apply_force_at_local_point(
                (fx_act + fcx - k_0 * p1.x - c_0 * v1.x + e1[0],
                 fy_act + fcy - k_0 * p1.y - c_0 * v1.y + e1[1]),
                (0.0, 0.0),
            )
            self._b2.apply_force_at_local_point(
                (-fcx - k_0 * p2.x - c_0 * v2.x + e2[0],
                 -fcy - k_0 * p2.y - c_0 * v2.y + e2[1]),
                (0.0, 0.0),
            )
            self._space.step(self._sub_dt)
        self._decoy_phase += 0.43 + float(self._rng.normal(0.0, 0.08))
        self._step_count += 1
        return self._observe()

    def step(self, action: np.ndarray) -> np.ndarray:
        return self._step_physics(action)


class EnvB_GaugeShiftedPlanar(EnvA_PlanarRigid):
    """Identical planar rigid physics under unknown +115 deg action rotation,
    observation channel permutation/sign-inversion/scaling, and shifted friction/gain.
    """

    def __init__(
        self,
        angle_deg: float = 115.0,
        force_scale: float = 1.22,
        space_damping: float = 0.70,
        obs_noise: float = 0.008,
        perm=(2, 8, 5, 0, 7, 3, 9, 1, 6, 4),
        obs_scales=(-1.15, 1.0, 0.85, -1.25, 0.90, -0.80, 1.0, 1.10, -0.95, 1.30),
        obs_offsets=(0.25, 0.0, -0.15, 0.30, -0.20, 0.10, 0.0, -0.25, 0.15, -0.10),
    ):
        rad = math.radians(float(angle_deg))
        c, s = math.cos(rad), math.sin(rad)
        self._act_rot = np.array([[c, -s], [s, c]], dtype=np.float64) * float(force_scale)
        self._perm = tuple(int(i) for i in perm)
        self._obs_scales = np.asarray(obs_scales, dtype=np.float64)
        self._obs_offsets = np.asarray(obs_offsets, dtype=np.float64)
        super().__init__(
            obs_noise=obs_noise,
            force_gain=12.0,
            space_damping=space_damping,
        )

    def _transform_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        reordered = raw_obs[list(self._perm)]
        return reordered * self._obs_scales + self._obs_offsets

    def reset(self, seed: int) -> np.ndarray:
        return self._transform_obs(super().reset(seed))

    def step(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        a_rot = self._act_rot @ a
        # Preserve linear gauge without double clipping inside base step
        return self._transform_obs(self._step_physics_unclipped(a_rot))

    def _step_physics_unclipped(self, act_2d: np.ndarray) -> np.ndarray:
        fx_act = float(self._force_gain * act_2d[0])
        fy_act = float(self._force_gain * act_2d[1])
        k_c, c_c = 14.0, 2.0
        k_0, c_0 = 3.2, 1.2
        for _ in range(self._n_substeps):
            p1, v1 = self._b1.position, self._b1.velocity
            p2, v2 = self._b2.position, self._b2.velocity
            fcx = k_c * (p2.x - p1.x) + c_c * (v2.x - v1.x)
            fcy = k_c * (p2.y - p1.y) + c_c * (v2.y - v1.y)
            self._b1.apply_force_at_local_point(
                (fx_act + fcx - k_0 * p1.x - c_0 * v1.x,
                 fy_act + fcy - k_0 * p1.y - c_0 * v1.y),
                (0.0, 0.0),
            )
            self._b2.apply_force_at_local_point(
                (-fcx - k_0 * p2.x - c_0 * v2.x,
                 -fcy - k_0 * p2.y - c_0 * v2.y),
                (0.0, 0.0),
            )
            self._space.step(self._sub_dt)
        self._decoy_phase += 0.43 + float(self._rng.normal(0.0, 0.08))
        self._step_count += 1
        return self._observe()


class EnvC_PartialAnomalyPlanar(EnvA_PlanarRigid):
    """Same base rigid-body law + localized ~15% chiral/sticky anomaly region."""

    def __init__(self, anom_x_thresh: float = 0.26, obs_noise: float = 0.008):
        self._anom_x_thresh = float(anom_x_thresh)
        self._last_in_anomaly = False
        super().__init__(obs_noise=obs_noise)

    def _extra_substep_forces(self, p1, v1, p2, v2):
        if p1.x > self._anom_x_thresh:
            # Localized sticky drag + perpendicular chiral swirl + lateral shear
            fx = -6.5 * v1.x - 8.0 * v1.y - 2.0
            fy = -6.5 * v1.y + 8.0 * v1.x + 10.0
            return (fx, fy), (0.0, 0.0)
        return (0.0, 0.0), (0.0, 0.0)

    def reset(self, seed: int) -> np.ndarray:
        self._last_in_anomaly = False
        return super().reset(seed)

    def step(self, action: np.ndarray) -> np.ndarray:
        self._last_in_anomaly = bool(self._b1.position.x > self._anom_x_thresh)
        return super().step(action)


class EnvD1_IncompatibleLaw(WorldPort):
    """Orthogonal/reversed nonlinear dynamics on identical (obs_dim=10, action_dim=2) port."""

    def __init__(self, obs_noise: float = 0.01):
        self._obs_noise = float(obs_noise)
        self._rng = np.random.default_rng(0)
        self._state = np.zeros(8, dtype=np.float64)
        self._decoy_phase = 0.0
        self.reset(0)

    @property
    def obs_dim(self) -> int:
        return 10

    @property
    def action_dim(self) -> int:
        return 2

    def _observe(self) -> np.ndarray:
        d0 = 0.8 * math.sin(self._decoy_phase)
        d1 = 0.8 * math.cos(1.61 * self._decoy_phase)
        obs = np.concatenate([self._state, np.array([d0, d1], dtype=np.float64)])
        if self._obs_noise > 0.0:
            obs = obs + self._rng.normal(0.0, self._obs_noise, size=obs.shape)
        return obs

    def reset(self, seed: int) -> np.ndarray:
        self._rng = np.random.default_rng(int(seed))
        self._state = self._rng.uniform(-0.6, 0.6, size=8)
        self._decoy_phase = float(self._rng.uniform(0.0, 2.0 * math.pi))
        return self._observe()

    def step(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        s = self._state.copy()
        # Reversed cross-coupled nonlinear law incompatible with linear planar mechanics
        ns = np.empty(8, dtype=np.float64)
        ns[0] = 0.45 * math.tanh(2.0 * s[3]) - 0.85 * a[1] + 0.55 * (a[0] ** 2 - 0.3)
        ns[1] = -0.45 * math.tanh(2.0 * s[2]) + 0.85 * a[0] - 0.50 * (a[0] * a[1])
        ns[2] = 0.50 * math.sin(2.4 * s[0]) - 0.70 * a[0] + 0.35 * s[5]
        ns[3] = 0.50 * math.cos(2.4 * s[1]) - 0.70 * a[1] - 0.35 * s[4]
        ns[4] = 0.60 * math.tanh(s[6] - s[0]) + 0.45 * a[1] * math.tanh(s[1])
        ns[5] = 0.60 * math.tanh(s[7] + s[1]) - 0.45 * a[0] * math.tanh(s[0])
        ns[6] = -0.55 * s[4] + 0.50 * math.sin(2.0 * a[0])
        ns[7] = -0.55 * s[5] + 0.50 * math.sin(2.0 * a[1])
        self._state = np.clip(ns, -2.5, 2.5)
        self._decoy_phase += 0.51
        return self._observe()


class EnvD2_SwitchingMirrorDecoy(WorldPort):
    """High raw observational MI / autocorrelation decoy with EXACT zero causal effect (B_lambda=0).

    Action is strictly ignored inside step(). Autonomous persistent + switching-mirror
    channels fool observational correlation / raw MI detectors while failing Layer 2A
    interventional RIPr + RestartSupermartingaleR at 0% admission.
    """

    def __init__(self, obs_noise: float = 0.01):
        self._obs_noise = float(obs_noise)
        self._rng = np.random.default_rng(0)
        self._z = np.zeros(10, dtype=np.float64)
        self._t = 0
        self.reset(0)

    @property
    def obs_dim(self) -> int:
        return 10

    @property
    def action_dim(self) -> int:
        return 2

    def reset(self, seed: int) -> np.ndarray:
        self._rng = np.random.default_rng(int(seed))
        self._z = self._rng.normal(0.0, 0.8, size=10)
        self._t = 0
        return self._z.copy()

    def step(self, action: np.ndarray) -> np.ndarray:
        # STRICTLY ZERO dependence on action!
        _ = action
        self._t += 1
        nxt = np.empty(10, dtype=np.float64)
        # Channels 0..3: strongly persistent autonomous AR(1) wave (high confounded MI!)
        nxt[:4] = 0.92 * self._z[:4] + self._rng.normal(0.0, 0.35, size=4)
        # Channels 4..9: autonomous random sign-switching mirror (zero action effect)
        sw = float(self._rng.choice([-1.0, 1.0]))
        nxt[4:] = sw * (0.75 * self._z[4:] + 0.45 * np.sin(0.5 * self._t + np.arange(6)))
        nxt += self._rng.normal(0.0, self._obs_noise, size=10)
        self._z = np.clip(nxt, -3.0, 3.0)
        return self._z.copy()


class EnvE_NonlinearVisualStream(WorldPort):
    """16D (4x4 grid) nonlinear Gaussian visual patch stream over overdamped swirl flow.

    Linear Tier-1 predictors on raw pixels leave large nonlinear transport residual,
    triggering Tier-2 local-BP neural organ escalation -> int4 freeze.
    """

    def __init__(self, obs_noise: float = 0.004, sigma: float = 0.64):
        self._obs_noise = float(obs_noise)
        self._sigma = float(sigma)
        coords = np.array([-1.35, -0.45, 0.45, 1.35], dtype=np.float64)
        gx, gy = np.meshgrid(coords, coords)
        self._gx = gx.ravel()
        self._gy = gy.ravel()
        self._rng = np.random.default_rng(0)
        self._uv = np.zeros(2, dtype=np.float64)
        self.reset(0)

    @property
    def obs_dim(self) -> int:
        return 16

    @property
    def action_dim(self) -> int:
        return 2

    def _render(self) -> np.ndarray:
        u, v = float(self._uv[0]), float(self._uv[1])
        d2 = (self._gx - u) ** 2 + (self._gy - v) ** 2
        img = np.exp(-d2 / (2.0 * self._sigma * self._sigma))
        if self._obs_noise > 0.0:
            img = img + self._rng.normal(0.0, self._obs_noise, size=16)
        return img.astype(np.float64)

    def reset(self, seed: int) -> np.ndarray:
        self._rng = np.random.default_rng(int(seed))
        self._uv = self._rng.uniform(-0.95, 0.95, size=2)
        return self._render()

    def _advance_uv(self, a: np.ndarray):
        u, v = float(self._uv[0]), float(self._uv[1])
        du = 0.65 * float(a[0]) + 0.26 * math.sin(1.8 * v) - 0.22 * u
        dv = 0.65 * float(a[1]) - 0.26 * math.sin(1.8 * u) - 0.22 * v
        self._uv = np.array(
            [1.35 * math.tanh((u + du) / 1.35), 1.35 * math.tanh((v + dv) / 1.35)],
            dtype=np.float64,
        )

    def step(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._advance_uv(a)
        return self._render()


class EnvE2_NonlinearVisualStream(EnvE_NonlinearVisualStream):
    """Gauge-shifted 16D nonlinear visual stream: +115 deg action rotation,
    arbitrary pixel permutation (90-deg spatial rotation + shuffle), and contrast inversion.
    """

    def __init__(
        self,
        angle_deg: float = 115.0,
        act_scale: float = 1.15,
        contrast_scale: float = -0.85,
        contrast_offset: float = 0.95,
        obs_noise: float = 0.004,
    ):
        rad = math.radians(float(angle_deg))
        c, s = math.cos(rad), math.sin(rad)
        self._act_rot = np.array([[c, -s], [s, c]], dtype=np.float64) * float(act_scale)
        # Arbitrary shuffled pixel permutation (tests general spectral Procrustes gauge)
        self._perm = (11, 3, 14, 6, 0, 9, 15, 4, 12, 7, 1, 10, 5, 13, 2, 8)
        self._c_scale = float(contrast_scale)
        self._c_offset = float(contrast_offset)
        super().__init__(obs_noise=obs_noise)

    def _gauge_obs(self, img: np.ndarray) -> np.ndarray:
        return img[list(self._perm)] * self._c_scale + self._c_offset

    def reset(self, seed: int) -> np.ndarray:
        return self._gauge_obs(super().reset(seed))

    def step(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._advance_uv(self._act_rot @ a)
        return self._gauge_obs(self._render())


class EnvF1_NonlinearGaugeWarp(EnvA_PlanarRigid):
    """Breaking-point F1 world: nonlinear polar/radial warp exceeding thin linear GaugeBinding."""

    def __init__(self, warp_kappa: float = 1.2, twist_beta: float = 0.9, obs_noise: float = 0.008):
        self._kappa = float(warp_kappa)
        self._beta = float(twist_beta)
        super().__init__(obs_noise=obs_noise)

    def _warp_obs(self, obs: np.ndarray) -> np.ndarray:
        out = obs.copy()
        for idx_x, idx_y in ((0, 1), (2, 3), (4, 5), (6, 7)):
            x, y = float(obs[idx_x]), float(obs[idx_y])
            r = math.hypot(x, y)
            if r > 1e-9:
                th = math.atan2(y, x) + self._beta * r
                r_new = r * (1.0 + self._kappa * r * r) / (1.0 + 0.35 * self._kappa * r * r)
                # Also inject asymmetric quadratic radial fold
                out[idx_x] = r_new * math.cos(th) + 0.35 * self._kappa * (y * y - x * x)
                out[idx_y] = r_new * math.sin(th) + 0.35 * self._kappa * (2.0 * x * y)
        return out

    def reset(self, seed: int) -> np.ndarray:
        return self._warp_obs(super().reset(seed))

    def step(self, action: np.ndarray) -> np.ndarray:
        return self._warp_obs(super().step(action))


class EnvF3_AdiabaticDriftPlanar(EnvA_PlanarRigid):
    """Breaking-point F3 world: slow adiabatic force-angle drift after drift_start_tick."""

    def __init__(self, drift_rad_per_tick: float = 0.01, drift_start_tick: int = 20, obs_noise: float = 0.008):
        super().__init__(obs_noise=obs_noise)
        self._drift_angle_per_tick = float(drift_rad_per_tick)
        self._drift_start_tick = int(drift_start_tick)
