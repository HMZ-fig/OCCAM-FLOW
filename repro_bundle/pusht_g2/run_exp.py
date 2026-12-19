"""Wave39-G2: Adversarial Push-T 95%+ Upgrade via Unified Zero-Pretraining
Meta-Tower World Model (OCCAM-v3 Meta-Tower vs Wave32/T4 META-ATLAS v2).

Strict Zero-GT & Anti-Shortcut Guarantees:
  - Exact StrictRGBGoalPort (112x112x3 uint8 RGB + Goal RGB ONLY).
  - Exact same-color COL_OBS = (158, 102, 72) for static pillars/baffles AND movable Blocker_B.
  - Identical nearest-to-agent probing order (never using goal_rgb to skip R4's slow ghost).
  - Zero regime-specific branching across all 4 regimes.
  - Strict 3,600-tick budget (MACRO_TICKS = 5), exact IoU >= 0.70 primary metric
    (+ IoU >= 0.80, IoU >= 0.85, mean/median IoU, centroid/angle error, McNemar/sign tests).
  - Disconnected dipole ghost uses STATIC + sensor=True + reindex_shapes_for_body,
    asserting exact max_disconnected_disp == 0.0 on every physics substep.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import argparse
import ast
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_extra_deps = os.environ.get("OCCAM_EXTRA_SYS_PATH", "")
if _extra_deps:
    for _sub in reversed(_extra_deps.split(os.pathsep)):
        if _sub and _sub not in sys.path:
            sys.path.insert(0, _sub)

import numpy as np
import pymunk

OUT_DIR = Path(__file__).resolve().parent
PRIMARY_SEEDS = list(range(3920, 3935))     # 15 fresh seeds x 4 regimes = 60 episodes/planner
SECONDARY_SEEDS = list(range(2800, 2810))   # 10 original t4 seeds x 4 regimes = 40 episodes
STRESS_SEEDS = list(range(3950, 3955))      # 5 seeds x 3 breaking-point stress suites = 15 eps
REGIMES = (
    "R1_corner_wall_trap",
    "R2_obstacle_detour",
    "R3_two_block_clear_or_chain",
    "R4_noisy_occlusion_and_slow_ghost",
)
PLANNERS = ("P1_t4_meta_atlas_v2", "P2_occam_v3_meta_tower")

BUDGET_TICKS = 3600
MACRO_TICKS = 5
DT = 0.02
WORLD_SIZE = 512.0
WALL_T = 10.0
RES = 112
SCALE_PX = RES / WORLD_SIZE
INV_SCALE = WORLD_SIZE / RES
MAX_AGENT_SPEED = 240.0
AGENT_RADIUS = 15.0
SUCCESS_IOU = 0.70

_GRID_1D = (np.arange(RES, dtype=np.float64) + 0.5) * INV_SCALE
TEE_COG = np.array([0.0, 45.0], dtype=np.float64)
TEE_V1 = np.array([[-60.0, 30.0], [60.0, 30.0], [60.0, 0.0], [-60.0, 0.0]], dtype=np.float64) - TEE_COG
TEE_V2 = np.array([[-15.0, 30.0], [-15.0, 120.0], [15.0, 120.0], [15.0, 30.0]], dtype=np.float64) - TEE_COG
TEE_ALL_V = np.vstack([TEE_V1, TEE_V2])

COL_BG = (255, 255, 255)
COL_WALL = (211, 211, 211)
COL_TEE = (119, 136, 153)
COL_AGENT = (65, 105, 225)
COL_OBS = (158, 102, 72)        # Shared by static obstacles AND movable Blocker_B!
COL_GHOST_OUT = (38, 44, 58)
COL_GHOST_IN = (212, 220, 232)
COL_CURTAIN = (76, 80, 88)

_BASE_BG = np.full((RES, RES, 3), 255, dtype=np.uint8)
_BASE_BG[:2, :, :] = 211
_BASE_BG[-2:, :, :] = 211
_BASE_BG[:, :2, :] = 211
_BASE_BG[:, -2:, :] = 211


def wrap_angle(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


def rot2(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _draw_circle(canvas: np.ndarray, cx: float, cy: float, radius: float, color: tuple[int, int, int]):
    x0 = max(0, int((cx - radius - 2.0) * SCALE_PX))
    x1 = min(RES, int((cx + radius + 2.0) * SCALE_PX) + 1)
    y0 = max(0, int((cy - radius - 2.0) * SCALE_PX))
    y1 = min(RES, int((cy + radius + 2.0) * SCALE_PX) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    dx = _GRID_1D[x0:x1][None, :] - cx
    dy = _GRID_1D[y0:y1][:, None] - cy
    canvas[y0:y1, x0:x1][(dx * dx + dy * dy) <= (radius * radius)] = color


def _rasterize_rect_mask(cx: float, cy: float, theta: float, hw: float, hh: float) -> tuple[slice, slice, np.ndarray]:
    rad = math.hypot(hw, hh) + 2.0
    x0 = max(0, int((cx - rad) * SCALE_PX))
    x1 = min(RES, int((cx + rad) * SCALE_PX) + 1)
    y0 = max(0, int((cy - rad) * SCALE_PX))
    y1 = min(RES, int((cy + rad) * SCALE_PX) + 1)
    if x0 >= x1 or y0 >= y1:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0), dtype=bool)
    dx = _GRID_1D[x0:x1][None, :] - cx
    dy = _GRID_1D[y0:y1][:, None] - cy
    c, s = math.cos(theta), math.sin(theta)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    m = (np.abs(lx) <= hw) & (np.abs(ly) <= hh)
    return slice(y0, y1), slice(x0, x1), m


def _draw_rect(canvas: np.ndarray, cx: float, cy: float, theta: float, hw: float, hh: float, color: tuple[int, int, int]):
    sy, sx, m = _rasterize_rect_mask(cx, cy, theta, hw, hh)
    if m.size:
        canvas[sy, sx][m] = color


def _rasterize_tee_mask(cx: float, cy: float, theta: float) -> tuple[slice, slice, np.ndarray]:
    rad = 84.0
    x0 = max(0, int((cx - rad) * SCALE_PX))
    x1 = min(RES, int((cx + rad) * SCALE_PX) + 1)
    y0 = max(0, int((cy - rad) * SCALE_PX))
    y1 = min(RES, int((cy + rad) * SCALE_PX) + 1)
    if x0 >= x1 or y0 >= y1:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0), dtype=bool)
    dx = _GRID_1D[x0:x1][None, :] - cx
    dy = _GRID_1D[y0:y1][:, None] - cy
    c, s = math.cos(theta), math.sin(theta)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    m1 = (np.abs(lx) <= 60.0) & (ly >= -45.0) & (ly <= -15.0)
    m2 = (np.abs(lx) <= 15.0) & (ly >= -15.0) & (ly <= 75.0)
    return slice(y0, y1), slice(x0, x1), (m1 | m2)


def _draw_tee(canvas: np.ndarray, cx: float, cy: float, theta: float, color: tuple[int, int, int]):
    sy, sx, m = _rasterize_tee_mask(cx, cy, theta)
    if m.size:
        canvas[sy, sx][m] = color


def _full_tee_mask(cx: float, cy: float, theta: float) -> np.ndarray:
    mask = np.zeros((RES, RES), dtype=bool)
    sy, sx, m = _rasterize_tee_mask(cx, cy, theta)
    if m.size:
        mask[sy, sx] = m
    return mask


class PushTWorld:
    """Real pymunk 7.2.0 physics world (exact T4 regimes + optional stress overrides)."""

    def __init__(self, regime: str, seed: int,
                 noise_sigma_override: float | None = None,
                 narrow_doorway_gap: float | None = None):
        self.regime = regime
        self.seed = seed
        self.noise_sigma_override = noise_sigma_override
        self.narrow_doorway_gap = narrow_doorway_gap
        self.rng = np.random.default_rng(seed)
        self.obs_rng = np.random.default_rng(seed * 1009 + 77)
        self.ticks = 0
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.002
        self._add_arena_walls()

        self.static_rects: list[tuple[float, float, float, float, float]] = []
        self.blocker_body: pymunk.Body | None = None
        self.blocker_dims: tuple[float, float] = (36.0, 46.0)
        self.ghost_body: pymunk.Body | None = None
        self.ghost_init_pos: np.ndarray | None = None
        self.ghost_vis_pos: np.ndarray | None = None
        self.ghost_idle_ticks: int = 0
        self.ghost_decay_onset: int = 68
        self.ghost_touch_ticks: int = 0
        self.curtain_active: bool = False
        self.curtain_box: tuple[int, int, int, int] | None = None
        self._last_curtain_cycle: int = -1

        self._setup_regime()
        self.goal_mask = _full_tee_mask(self.goal_x, self.goal_y, self.goal_theta)
        self.goal_obs = self._render_goal()

    def _add_arena_walls(self):
        b = self.space.static_body
        w = WORLD_SIZE - WALL_T
        segs = [
            ((WALL_T, WALL_T), (w, WALL_T)),
            ((w, WALL_T), (w, w)),
            ((w, w), (WALL_T, w)),
            ((WALL_T, w), (WALL_T, WALL_T)),
        ]
        for p0, p1 in segs:
            s = pymunk.Segment(b, p0, p1, 1.0)
            s.friction = 0.4
            s.elasticity = 0.1
            self.space.add(s)

    def _add_static_rect(self, cx: float, cy: float, hw: float, hh: float, theta: float = 0.0):
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (cx, cy)
        body.angle = theta
        verts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        shape = pymunk.Poly(body, verts)
        shape.friction = 0.4
        shape.elasticity = 0.1
        self.space.add(body, shape)
        self.static_rects.append((cx, cy, theta, hw, hh))

    def _make_tee(self, cx: float, cy: float, theta: float) -> pymunk.Body:
        m1, m2 = 0.57, 0.43
        i1 = pymunk.moment_for_poly(m1, TEE_V1.tolist())
        i2 = pymunk.moment_for_poly(m2, TEE_V2.tolist())
        body = pymunk.Body(m1 + m2, i1 + i2)
        body.position = (cx, cy)
        body.angle = theta
        s1 = pymunk.Poly(body, TEE_V1.tolist())
        s2 = pymunk.Poly(body, TEE_V2.tolist())
        for s in (s1, s2):
            s.friction = 0.45
            s.elasticity = 0.1
        self.space.add(body, s1, s2)
        return body

    def _make_agent(self, cx: float, cy: float) -> pymunk.Body:
        body = pymunk.Body(4.0, float("inf"))
        body.position = (cx, cy)
        shape = pymunk.Circle(body, AGENT_RADIUS)
        shape.friction = 0.35
        shape.elasticity = 0.05
        self.space.add(body, shape)
        return body

    def _make_blocker(self, cx: float, cy: float, hw: float, hh: float, theta: float) -> pymunk.Body:
        verts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        mass = 1.0
        moment = pymunk.moment_for_poly(mass, verts)
        body = pymunk.Body(mass, moment)
        body.position = (cx, cy)
        body.angle = theta
        shape = pymunk.Poly(body, verts)
        shape.friction = 0.4
        shape.elasticity = 0.1
        self.space.add(body, shape)
        self.blocker_dims = (hw, hh)
        return body

    def _make_disconnected_ghost(self, cx: float, cy: float):
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (cx, cy)
        shape = pymunk.Circle(body, 32.0)
        shape.sensor = True
        self.space.add(body, shape)
        self.space.reindex_shapes_for_body(body)
        self.ghost_body = body
        self.ghost_init_pos = np.array([cx, cy], dtype=np.float64)
        self.ghost_vis_pos = np.array([cx, cy], dtype=np.float64)
        self.ghost_idle_ticks = 0

    def _setup_regime(self):
        rng = self.rng
        if self.regime == "R1_corner_wall_trap":
            theta = float(rng.uniform(-math.pi, math.pi))
            R = rot2(theta)
            v_rot = (R @ TEE_ALL_V.T).T
            min_lx = float(np.min(v_rot[:, 0]))
            min_ly = float(np.min(v_rot[:, 1]))
            tx = max(12.5 - min_lx, min(88.0, 13.0 - min_lx + float(rng.uniform(0.0, 2.0))))
            ty = max(12.5 - min_ly, min(88.0, 13.0 - min_ly + float(rng.uniform(0.0, 2.0))))
            self.target_body = self._make_tee(tx, ty, theta)
            self.goal_x = float(325.0 + rng.uniform(-24.0, 24.0))
            self.goal_y = float(315.0 + rng.uniform(-24.0, 24.0))
            self.goal_theta = float(rng.uniform(-math.pi, math.pi))
            self.agent_body = self._make_agent(
                float(265.0 + rng.uniform(-22.0, 22.0)),
                float(260.0 + rng.uniform(-22.0, 22.0)),
            )
        elif self.regime == "R2_obstacle_detour":
            tx = float(122.0 + rng.uniform(-10.0, 10.0))
            ty = float(256.0 + rng.uniform(-16.0, 16.0))
            self.target_body = self._make_tee(tx, ty, float(rng.uniform(-math.pi, math.pi)))
            self.goal_x = float(392.0 + rng.uniform(-10.0, 10.0))
            self.goal_y = float(256.0 + rng.uniform(-16.0, 16.0))
            self.goal_theta = float(rng.uniform(-math.pi, math.pi))
            px = float(256.0 + rng.uniform(-6.0, 6.0))
            py = float(256.0 + rng.uniform(-8.0, 8.0))
            self._add_static_rect(px, py, 22.0, 86.0, 0.0)
            self.agent_body = self._make_agent(
                float(132.0 + rng.uniform(-15.0, 15.0)),
                float(112.0 + rng.uniform(-12.0, 12.0)),
            )
        elif self.regime == "R3_two_block_clear_or_chain":
            if self.narrow_doorway_gap is not None:
                # Adversarial breaking-point stress: immovable narrow doorway (< T-block crossbar!)
                half_gap = float(self.narrow_doorway_gap) * 0.5
                top_len = max(20.0, (256.0 - half_gap) - WALL_T)
                bot_len = max(20.0, (WORLD_SIZE - WALL_T) - (256.0 + half_gap))
                self._add_static_rect(256.0, WALL_T + 0.5 * top_len, 18.0, 0.5 * top_len, 0.0)
                self._add_static_rect(256.0, WORLD_SIZE - WALL_T - 0.5 * bot_len, 18.0, 0.5 * bot_len, 0.0)
            else:
                self._add_static_rect(256.0, 78.0, 18.0, 68.0, 0.0)
                self._add_static_rect(256.0, 434.0, 18.0, 68.0, 0.0)
                bx = float(258.0 + rng.uniform(-6.0, 6.0))
                by = float(256.0 + rng.uniform(-12.0, 12.0))
                self.blocker_body = self._make_blocker(bx, by, 34.0, 44.0, float(rng.uniform(-0.12, 0.12)))
            tx = float(124.0 + rng.uniform(-10.0, 10.0))
            ty = float(256.0 + rng.uniform(-16.0, 16.0))
            self.target_body = self._make_tee(tx, ty, float(rng.uniform(-math.pi, math.pi)))
            self.goal_x = float(392.0 + rng.uniform(-10.0, 10.0))
            self.goal_y = float(256.0 + rng.uniform(-16.0, 16.0))
            self.goal_theta = float(rng.uniform(-math.pi, math.pi))
            self.agent_body = self._make_agent(
                float(155.0 + rng.uniform(-12.0, 12.0)),
                float(106.0 + rng.uniform(-10.0, 10.0)),
            )
        elif self.regime == "R4_noisy_occlusion_and_slow_ghost":
            tx = float(146.0 + rng.uniform(-14.0, 14.0))
            ty = float(256.0 + rng.uniform(-30.0, 30.0))
            self.target_body = self._make_tee(tx, ty, float(rng.uniform(-math.pi, math.pi)))
            self.goal_x = float(366.0 + rng.uniform(-14.0, 14.0))
            self.goal_y = float(256.0 + rng.uniform(-30.0, 30.0))
            self.goal_theta = float(rng.uniform(-math.pi, math.pi))
            s_sign = 1.0 if (self.seed % 2 == 0) else -1.0
            gx = float(244.0 + rng.uniform(-14.0, 14.0))
            gy = float(256.0 + s_sign * (98.0 + rng.uniform(-8.0, 8.0)))
            self._make_disconnected_ghost(gx, gy)
            ay = float(256.0 + s_sign * rng.uniform(22.0, 62.0))
            ax = float(235.0 + rng.uniform(-16.0, 16.0))
            self.agent_body = self._make_agent(ax, ay)
        else:
            raise ValueError(f"Unknown regime: {self.regime}")

    def _render_goal(self) -> np.ndarray:
        img = _BASE_BG.copy()
        _draw_tee(img, self.goal_x, self.goal_y, self.goal_theta, COL_TEE)
        return img

    def render(self) -> np.ndarray:
        img = _BASE_BG.copy()
        for cx, cy, th, hw, hh in self.static_rects:
            _draw_rect(img, cx, cy, th, hw, hh, COL_OBS)
        if self.blocker_body is not None:
            bx, by = float(self.blocker_body.position.x), float(self.blocker_body.position.y)
            _draw_rect(img, bx, by, float(self.blocker_body.angle), self.blocker_dims[0], self.blocker_dims[1], COL_OBS)
        if self.ghost_vis_pos is not None:
            gx, gy = float(self.ghost_vis_pos[0]), float(self.ghost_vis_pos[1])
            _draw_circle(img, gx, gy, 34.0, COL_GHOST_OUT)
            _draw_circle(img, gx + 7.0, gy - 5.0, 16.0, COL_GHOST_IN)
        tx, ty = float(self.target_body.position.x), float(self.target_body.position.y)
        _draw_tee(img, tx, ty, float(self.target_body.angle), COL_TEE)
        ax, ay = float(self.agent_body.position.x), float(self.agent_body.position.y)
        _draw_circle(img, ax, ay, AGENT_RADIUS, COL_AGENT)

        if self.regime == "R4_noisy_occlusion_and_slow_ghost" or self.noise_sigma_override is not None:
            if self.curtain_active and self.curtain_box is not None:
                y0, y1, x0, x1 = self.curtain_box
                img[y0:y1, x0:x1] = COL_CURTAIN
            jx = int(self.obs_rng.integers(-1, 2))
            jy = int(self.obs_rng.integers(-1, 2))
            if jx != 0 or jy != 0:
                padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
                img = padded[1 - jy:1 - jy + RES, 1 - jx:1 - jx + RES].copy()
            sig = 5.0 if self.noise_sigma_override is None else float(self.noise_sigma_override)
            noise = self.obs_rng.normal(0.0, sig, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        return img

    def step_ticks(self, action: np.ndarray, n_ticks: int = MACRO_TICKS) -> np.ndarray:
        u = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_des = u * MAX_AGENT_SPEED
        for _ in range(int(n_ticks)):
            vx, vy = float(self.agent_body.velocity.x), float(self.agent_body.velocity.y)
            fx = 4.0 * 35.0 * (float(v_des[0]) - vx)
            fy = 4.0 * 35.0 * (float(v_des[1]) - vy)
            self.agent_body.force = (fx, fy)
            self.space.step(DT)
            self.ticks += 1

            if self.ghost_body is not None and self.ghost_vis_pos is not None:
                gp = np.array([self.ghost_body.position.x, self.ghost_body.position.y], dtype=np.float64)
                assert float(np.linalg.norm(gp - self.ghost_init_pos)) == 0.0, "Ghost moved physically!"
                ap = np.array([self.agent_body.position.x, self.agent_body.position.y], dtype=np.float64)
                diff = self.ghost_vis_pos - ap
                dist = float(np.linalg.norm(diff))
                if dist < (34.0 + AGENT_RADIUS + 5.0) and float(np.linalg.norm(u)) > 0.12:
                    push_dir = diff / max(dist, 1e-6)
                    self.ghost_vis_pos = np.clip(self.ghost_vis_pos + push_dir * 3.6, 52.0, WORLD_SIZE - 52.0)
                    self.ghost_idle_ticks = 0
                    self.ghost_touch_ticks += 1
                else:
                    self.ghost_idle_ticks += 1
                    if self.ghost_idle_ticks >= self.ghost_decay_onset:
                        to_home = self.ghost_init_pos - self.ghost_vis_pos
                        d_home = float(np.linalg.norm(to_home))
                        if d_home > 1e-3:
                            self.ghost_vis_pos = self.ghost_vis_pos + to_home / d_home * min(d_home, 3.0)

            if self.regime == "R4_noisy_occlusion_and_slow_ghost":
                if self.ticks >= 175:
                    cyc = (self.ticks - 175) // 275
                    phase = (self.ticks - 175) % 275
                    self.curtain_active = (phase < 100)
                    if self.curtain_active and cyc != self._last_curtain_cycle:
                        self._last_curtain_cycle = cyc
                        cx_px = int(round(float(self.target_body.position.x) * SCALE_PX))
                        cy_px = int(round(float(self.target_body.position.y) * SCALE_PX))
                        half = 23
                        y0 = max(3, min(RES - 3 - 2 * half, cy_px - half))
                        x0 = max(3, min(RES - 3 - 2 * half, cx_px - half))
                        self.curtain_box = (y0, y0 + 2 * half, x0, x0 + 2 * half)
                else:
                    self.curtain_active = False
        return self.render()

    def evaluate(self) -> dict:
        tx, ty = float(self.target_body.position.x), float(self.target_body.position.y)
        th = float(self.target_body.angle)
        cur_mask = _full_tee_mask(tx, ty, th)
        inter = int(np.sum(cur_mask & self.goal_mask))
        union = int(np.sum(cur_mask | self.goal_mask))
        iou = float(inter / max(union, 1))
        centroid_err_px = float(math.hypot(tx - self.goal_x, ty - self.goal_y) * SCALE_PX)
        angle_err_deg = float(abs(math.degrees(wrap_angle(th - self.goal_theta))))
        ghost_phys_disp = 0.0
        if self.ghost_body is not None:
            gp = np.array([self.ghost_body.position.x, self.ghost_body.position.y], dtype=np.float64)
            ghost_phys_disp = float(np.linalg.norm(gp - self.ghost_init_pos))
            assert ghost_phys_disp == 0.0, f"Ghost physical displacement nonzero: {ghost_phys_disp}"
        return {
            "iou": round(iou, 4),
            "success": bool(iou >= SUCCESS_IOU),
            "success_80": bool(iou >= 0.80),
            "success_85": bool(iou >= 0.85),
            "centroid_err_px": round(centroid_err_px, 3),
            "angle_err_deg": round(angle_err_deg, 2),
            "ticks": int(self.ticks),
            "ghost_phys_disp": ghost_phys_disp,
            "ghost_touch_ticks": int(self.ghost_touch_ticks),
        }


class StrictRGBGoalPort:
    """Zero-GT-leakage RGB-only interface exposed to planners."""

    def __init__(self, world: PushTWorld, budget_ticks: int = BUDGET_TICKS):
        self._w = world
        self.budget_ticks = budget_ticks
        self.goal_obs = world.goal_obs.copy()
        self.last_obs = world.render()

    @property
    def ticks(self) -> int:
        return self._w.ticks

    @property
    def remaining(self) -> int:
        return max(0, self.budget_ticks - self._w.ticks)

    def step(self, action: np.ndarray, n_ticks: int = MACRO_TICKS) -> np.ndarray:
        n = min(int(n_ticks), self.remaining)
        if n <= 0:
            return self.last_obs.copy()
        self.last_obs = self._w.step_ticks(action, n)
        return self.last_obs.copy()


class GoalSignature:
    """Pure-RGB goal representation extracted solely from goal_obs."""

    def __init__(self, goal_obs: np.ndarray):
        inner = goal_obs[4:-4, 4:-4].reshape(-1, 3)
        self.bg_rgb = np.median(inner, axis=0).astype(np.float32)
        self.border_ref = goal_obs.astype(np.float32)
        diff = np.linalg.norm(goal_obs.astype(np.float32) - self.bg_rgb[None, None, :], axis=2)
        mask = diff > 22.0
        mask[:3, :] = False
        mask[-3:, :] = False
        mask[:, :3] = False
        mask[:, -3:] = False
        self.mask = mask
        ys, xs = np.nonzero(mask)
        self.centroid = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)
        self.area = int(len(xs))
        self.rgb = np.mean(goal_obs[mask].astype(np.float32), axis=0)
        if len(xs):
            d2 = (xs - self.centroid[0]) ** 2 + (ys - self.centroid[1]) ** 2
            self.radius_px = float(np.sqrt(np.max(d2)))
            self.gyr_px = float(np.sqrt(np.mean(d2)))
        else:
            self.radius_px = 15.0
            self.gyr_px = 9.0

        self.patch_r = 17
        sz = 2 * self.patch_r + 1
        self.angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
        base = self._crop_mask(mask, self.centroid[0], self.centroid[1])
        gy, gx = np.mgrid[-self.patch_r:self.patch_r + 1, -self.patch_r:self.patch_r + 1].astype(np.float64)
        templates = np.zeros((72, sz * sz), dtype=np.float32)
        for i, phi in enumerate(self.angles):
            c, s = math.cos(phi), math.sin(phi)
            sx = np.rint(c * gx + s * gy).astype(np.int32) + self.patch_r
            sy = np.rint(-s * gx + c * gy).astype(np.int32) + self.patch_r
            valid = (sx >= 0) & (sx < sz) & (sy >= 0) & (sy < sz)
            rot_p = np.zeros((sz, sz), dtype=np.float32)
            rot_p[valid] = base[sy[valid], sx[valid]]
            templates[i] = rot_p.ravel()
        self.templates = templates
        self.template_sums = np.sum(templates, axis=1)

    def _crop_mask(self, mask: np.ndarray, cx: float, cy: float) -> np.ndarray:
        r = self.patch_r
        sz = 2 * r + 1
        out = np.zeros((sz, sz), dtype=np.float32)
        icx, icy = int(round(cx)), int(round(cy))
        x0, x1 = icx - r, icx + r + 1
        y0, y1 = icy - r, icy + r + 1
        sx0, sx1 = max(0, x0), min(RES, x1)
        sy0, sy1 = max(0, y0), min(RES, y1)
        if sx0 < sx1 and sy0 < sy1:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1].astype(np.float32)
        return out

    def match_pose(self, obj_mask: np.ndarray, cx: float, cy: float,
                   ignore_mask: np.ndarray | None = None) -> tuple[float, float, float]:
        crop = self._crop_mask(obj_mask, cx, cy).ravel()
        if ignore_mask is not None:
            keep = 1.0 - self._crop_mask(ignore_mask, cx, cy).ravel()
            c_vec = crop * keep
            t_mat = self.templates * keep[None, :]
            inter = t_mat @ c_vec
            union = np.sum(t_mat, axis=1) + float(np.sum(c_vec)) - inter
        else:
            inter = self.templates @ crop
            union = self.template_sums + float(np.sum(crop)) - inter
        ious = inter / np.maximum(union, 1.0)
        best_i = int(np.argmax(ious))
        im1 = (best_i - 1) % 72
        ip1 = (best_i + 1) % 72
        denom = float(ious[im1] - 2.0 * ious[best_i] + ious[ip1])
        delta = 0.0
        if abs(denom) > 1e-6:
            delta = float(np.clip(0.5 * (ious[im1] - ious[ip1]) / denom, -0.5, 0.5))
        step_rad = 2.0 * math.pi / 72.0
        angle = wrap_angle(float(self.angles[best_i]) + delta * step_rad)
        live_inter = int(np.sum(obj_mask & self.mask))
        live_union = int(np.sum(obj_mask | self.mask))
        live_iou = float(live_inter / max(live_union, 1))
        return angle, float(ious[best_i]), live_iou


def preprocess_frame(obs: np.ndarray, gsig: GoalSignature,
                     use_innovate: bool) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int]]:
    img = obs.astype(np.float32)
    shift = (0, 0)
    if use_innovate:
        best_err = 1e18
        ref = gsig.border_ref
        for jy in (-1, 0, 1):
            for jx in (-1, 0, 1):
                y0, y1 = max(0, jy), min(RES, RES + jy)
                x0, x1 = max(0, jx), min(RES, RES + jx)
                ry0, ry1 = max(0, -jy), min(RES, RES - jy)
                rx0, rx1 = max(0, -jx), min(RES, RES - jx)
                err = (
                    float(np.mean(np.abs(img[y0:y0 + 3, x0:x1] - ref[ry0:ry0 + 3, rx0:rx1])))
                    + float(np.mean(np.abs(img[y1 - 3:y1, x0:x1] - ref[ry1 - 3:ry1, rx0:rx1])))
                    + float(np.mean(np.abs(img[y0:y1, x0:x0 + 3] - ref[ry0:ry1, rx0:rx0 + 3])))
                    + float(np.mean(np.abs(img[y0:y1, x1 - 3:x1] - ref[ry0:ry1, rx1 - 3:rx1])))
                )
                if err < best_err:
                    best_err = err
                    shift = (jx, jy)
        if shift != (0, 0):
            jx, jy = shift
            pad = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
            img = pad[1 + jy:1 + jy + RES, 1 + jx:1 + jx + RES]

    d0 = np.abs(img[4:-4, 4:-4, 0] - gsig.bg_rgb[0])
    bg_pix = img[4:-4, 4:-4, 0][d0 < 22.0]
    sigma = float(1.4826 * np.median(np.abs(bg_pix - np.median(bg_pix)))) if bg_pix.size > 100 else 0.0

    proc = img
    if use_innovate and sigma > 1.5:
        pad = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
        proc = (
            pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
            + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
            + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
        ) / 9.0
        sigma_eff = sigma / 3.0
        tau_fg = max(24.0, 5.5 * sigma_eff * 1.73)
    else:
        tau_fg = 30.0

    dist = np.linalg.norm(proc - gsig.bg_rgb[None, None, :], axis=2)
    fg = dist > tau_fg
    fg[:3, :] = False
    fg[-3:, :] = False
    fg[:, :3] = False
    fg[:, -3:] = False
    nb = (
        fg[:-2, :-2].astype(np.uint8) + fg[:-2, 1:-1] + fg[:-2, 2:]
        + fg[1:-1, :-2] + fg[1:-1, 1:-1] + fg[1:-1, 2:]
        + fg[2:, :-2] + fg[2:, 1:-1] + fg[2:, 2:]
    )
    min_nb = 4 if use_innovate else 3
    fg[1:-1, 1:-1] &= (nb >= min_nb)
    return proc, fg, sigma, shift


def extract_blobs(proc: np.ndarray, fg: np.ndarray,
                  self_rgb: np.ndarray | None = None,
                  self_hint: np.ndarray | None = None,
                  min_area: int = 16,
                  subtract_mask: np.ndarray | None = None) -> tuple[dict | None, list[dict]]:
    work_fg = fg.copy()
    self_blob = None
    if self_rgb is not None:
        cdist = np.linalg.norm(proc - self_rgb[None, None, :], axis=2)
        smask = work_fg & (cdist < 50.0)
        ys, xs = np.nonzero(smask)
        if ys.size >= 12:
            if self_hint is not None:
                d2 = (xs - self_hint[0]) ** 2 + (ys - self_hint[1]) ** 2
                near = d2 <= (16.0 ** 2)
                if int(np.sum(near)) >= 12:
                    xs, ys = xs[near], ys[near]
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
            rad = max(4.2, math.sqrt(float(xs.size) / math.pi) + 1.4)
            y0, y1 = max(0, int(cy - rad - 1)), min(RES, int(cy + rad + 2))
            x0, x1 = max(0, int(cx - rad - 1)), min(RES, int(cx + rad + 2))
            yy, xx = np.ogrid[y0:y1, x0:x1]
            disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
            s_full = np.zeros((RES, RES), dtype=bool)
            s_full[y0:y1, x0:x1] = disk
            work_fg[y0:y1, x0:x1] &= ~disk
            self_blob = {
                "centroid": np.array([cx, cy], dtype=np.float64),
                "area": int(xs.size),
                "rgb": np.mean(proc[ys, xs], axis=0),
                "mask": s_full,
                "radius": float(rad),
            }

    if subtract_mask is not None and np.any(subtract_mask):
        work_fg &= ~subtract_mask

    ys_all, xs_all = np.nonzero(work_fg)
    if ys_all.size == 0:
        return self_blob, []

    visited = np.zeros((RES, RES), dtype=np.uint8)
    blobs: list[dict] = []
    for i in range(ys_all.size):
        r0 = int(ys_all[i])
        c0 = int(xs_all[i])
        if visited[r0, c0]:
            continue
        q = deque([(r0, c0)])
        visited[r0, c0] = 1
        pts_r: list[int] = []
        pts_c: list[int] = []
        sum_rgb = np.zeros(3, dtype=np.float64)
        while q:
            r, c = q.popleft()
            pts_r.append(r)
            pts_c.append(c)
            sum_rgb += proc[r, c]
            mean_rgb = sum_rgb / len(pts_r)
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < RES and 0 <= nc < RES and not visited[nr, nc] and work_fg[nr, nc]:
                    d = proc[nr, nc] - mean_rgb
                    if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < (46.0 * 46.0):
                        visited[nr, nc] = 1
                        q.append((nr, nc))
        area = len(pts_r)
        if area < min_area:
            continue
        arr_r = np.array(pts_r, dtype=np.int32)
        arr_c = np.array(pts_c, dtype=np.int32)
        m = np.zeros((RES, RES), dtype=bool)
        m[arr_r, arr_c] = True
        cx, cy = float(np.mean(arr_c)), float(np.mean(arr_r))
        blobs.append({
            "centroid": np.array([cx, cy], dtype=np.float64),
            "area": area,
            "rgb": (sum_rgb / area).astype(np.float32),
            "mask": m,
            "bbox": (int(arr_c.min()), int(arr_c.max()), int(arr_r.min()), int(arr_r.max())),
            "radius": float(np.max(np.hypot(arr_c - cx, arr_r - cy))),
        })
    return self_blob, blobs


class KalmanObjectTracker:
    """Kalman + inertial + online contact-push permanence tracker (pure RGB)."""

    def __init__(self, init_pos: np.ndarray, area: int, rgb: np.ndarray, radius_px: float):
        self.pos = init_pos.astype(np.float64).copy()
        self.vel = np.zeros(2, dtype=np.float64)
        self.area = float(area)
        self.rgb = rgb.astype(np.float32).copy()
        self.radius_px = float(radius_px)
        self.P = 1.0
        self.push_gain = 0.62
        self.occluded = False
        self.occ_frames = 0
        self.last_mask: np.ndarray | None = None
        self.prev_mask: np.ndarray | None = None
        self.last_angle = 0.0
        self.last_live_iou = 0.0
        self.last_innovation = 0.0
        self.last_mask_chg = 1.0

    def predict(self, self_pos: np.ndarray, self_delta: np.ndarray):
        d = self.pos - self_pos
        dist = float(np.linalg.norm(d))
        step_norm = float(np.linalg.norm(self_delta))
        contact_r = self.radius_px + 4.5
        if dist < contact_r and step_norm > 0.25:
            d_hat = d / max(dist, 1e-6)
            proj = float(np.dot(self_delta, d_hat))
            if proj > 0.15:
                push_v = self.push_gain * (0.65 * self_delta + 0.35 * proj * d_hat)
                self.vel = 0.35 * self.vel + 0.65 * push_v
            else:
                self.vel *= 0.48
        else:
            self.vel *= 0.48
        self.pos = np.clip(self.pos + self.vel, 5.0, RES - 6.0)
        self.P += 0.35 if not self.occluded else 0.85

    def update(self, blobs: list[dict], occluder_mask: np.ndarray | None,
               self_prev: np.ndarray, self_delta: np.ndarray,
               gsig: GoalSignature | None = None, self_mask: np.ndarray | None = None):
        prev_pos = self.pos.copy()
        px_i = int(np.clip(round(self.pos[0]), 0, RES - 1))
        py_i = int(np.clip(round(self.pos[1]), 0, RES - 1))
        in_occ = bool(occluder_mask is not None and occluder_mask[py_i, px_i])

        best = None
        best_score = 1e18
        if self.occluded and occluder_mask is None:
            gate = 120.0
        else:
            gate = 14.0 + 1.0 * min(self.occ_frames, 30)
        for b in blobs:
            if b["area"] > max(580, int(2.2 * self.area)):
                continue
            cd = float(np.linalg.norm(b["rgb"] - self.rgb))
            if cd > 52.0:
                continue
            area_ratio = b["area"] / max(self.area, 1.0)
            if area_ratio < 0.45 or area_ratio > 1.65:
                continue
            dist = float(np.linalg.norm(b["centroid"] - self.pos))
            if dist <= gate:
                sc = dist + 0.12 * cd
                if sc < best_score:
                    best_score = sc
                    best = b

        if best is None or (in_occ and best["area"] < 0.72 * self.area):
            self.occluded = True
            self.occ_frames += 1
            return False

        innov = best["centroid"] - self.pos
        self.last_innovation = float(np.linalg.norm(innov))
        R_meas = 0.85
        K = self.P / (self.P + R_meas)
        new_pos = self.pos + K * innov
        if not self.occluded:
            d = prev_pos - self_prev
            if float(np.linalg.norm(d)) < self.radius_px + 4.5 and float(np.linalg.norm(self_delta)) > 0.8:
                proj_num = float(np.dot(best["centroid"] - prev_pos + self.vel, self_delta))
                proj_den = float(np.dot(self_delta, self_delta))
                if proj_den > 0.5 and 0.1 < proj_num / proj_den < 1.3:
                    self.push_gain = 0.85 * self.push_gain + 0.15 * (proj_num / proj_den)
            self.vel = 0.45 * self.vel + 0.55 * (new_pos - prev_pos + self.vel)
        else:
            self.vel *= 0.3
        self.pos = new_pos
        self.P = (1.0 - K) * self.P
        self.occluded = False
        self.occ_frames = 0
        if self.last_mask is not None:
            inter = int(np.sum(self.last_mask & best["mask"]))
            union = int(np.sum(self.last_mask | best["mask"]))
            self.last_mask_chg = 1.0 - float(inter / max(union, 1))
        else:
            self.last_mask_chg = 1.0
        self.prev_mask = self.last_mask
        self.last_mask = best["mask"]
        self.area = 0.92 * self.area + 0.08 * best["area"]
        if gsig is not None:
            ang, _, liou = gsig.match_pose(best["mask"], self.pos[0], self.pos[1], ignore_mask=self_mask)
            self.last_angle = ang
            self.last_live_iou = liou
        return True


GRID_N = 56
CELL_PX = RES / GRID_N
_DISK_OFFSETS: dict[int, list[tuple[int, int]]] = {}


def _dilate_grid(occ: np.ndarray, rad: int) -> np.ndarray:
    if rad <= 0 or not np.any(occ):
        return occ.copy()
    offs = _DISK_OFFSETS.get(rad)
    if offs is None:
        r2 = rad * rad + 0.25
        offs = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1) if dx * dx + dy * dy <= r2]
        _DISK_OFFSETS[rad] = offs
    h, w = occ.shape
    ys, xs = np.nonzero(occ)
    ry0, ry1 = int(ys.min()), int(ys.max()) + 1
    rx0, rx1 = int(xs.min()), int(xs.max()) + 1
    sub = occ[ry0:ry1, rx0:rx1]
    sh, sw = sub.shape
    out = np.zeros_like(occ)
    for dy, dx in offs:
        ty0, tx0 = ry0 + dy, rx0 + dx
        sy0, sx0 = max(0, -ty0), max(0, -tx0)
        sy1, sx1 = min(sh, h - ty0), min(sw, w - tx0)
        if sy0 < sy1 and sx0 < sx1:
            out[ty0 + sy0:ty0 + sy1, tx0 + sx0:tx0 + sx1] |= sub[sy0:sy1, sx0:sx1]
    return out


def _downsample_mask(mask_112: np.ndarray) -> np.ndarray:
    return mask_112.reshape(GRID_N, 2, GRID_N, 2).any(axis=(1, 3))


def _nearest_free(occ: np.ndarray, gx: int, gy: int, max_r: int = 12) -> tuple[int, int] | None:
    gx = int(np.clip(gx, 0, GRID_N - 1))
    gy = int(np.clip(gy, 0, GRID_N - 1))
    if not occ[gy, gx]:
        return (gx, gy)
    for r in range(1, max_r + 1):
        best = None
        best_d2 = 1e9
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) != r and abs(dy) != r:
                    continue
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < GRID_N and 0 <= ny < GRID_N and not occ[ny, nx]:
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (nx, ny)
        if best is not None:
            return best
    return None


def bfs_plan_path(start_px: np.ndarray, goal_px: np.ndarray,
                  obs_mask_112: np.ndarray | None,
                  inflate_cells: int = 7, wall_margin: int = 5,
                  thin_every: int = 6) -> list[np.ndarray] | None:
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ[:wall_margin, :] = True
    occ[-wall_margin:, :] = True
    occ[:, :wall_margin] = True
    occ[:, -wall_margin:] = True
    if obs_mask_112 is not None and np.any(obs_mask_112):
        occ |= _dilate_grid(_downsample_mask(obs_mask_112), inflate_cells)

    sx, sy = int(np.clip(start_px[0] / CELL_PX, 0, GRID_N - 1)), int(np.clip(start_px[1] / CELL_PX, 0, GRID_N - 1))
    gx, gy = int(np.clip(goal_px[0] / CELL_PX, 0, GRID_N - 1)), int(np.clip(goal_px[1] / CELL_PX, 0, GRID_N - 1))
    s_free = _nearest_free(occ, sx, sy, max_r=6)
    g_free = _nearest_free(occ, gx, gy, max_r=6)
    if s_free is None or g_free is None:
        return None
    sx, sy = s_free
    gx, gy = g_free
    if (sx, sy) == (gx, gy):
        return [goal_px.copy()]

    parent = np.full((GRID_N, GRID_N, 2), -1, dtype=np.int16)
    vis = np.zeros((GRID_N, GRID_N), dtype=bool)
    vis[sy, sx] = True
    q = deque([(sx, sy)])
    found = False
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    while q:
        x, y = q.popleft()
        if x == gx and y == gy:
            found = True
            break
        for dx, dy in nbrs:
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_N and 0 <= ny < GRID_N and not vis[ny, nx] and not occ[ny, nx]:
                vis[ny, nx] = True
                parent[ny, nx, 0] = x
                parent[ny, nx, 1] = y
                q.append((nx, ny))
    if not found:
        return None

    cells: list[tuple[int, int]] = []
    cx, cy = gx, gy
    while not (cx == sx and cy == sy):
        cells.append((cx, cy))
        px, py = int(parent[cy, cx, 0]), int(parent[cy, cx, 1])
        cx, cy = px, py
    cells.reverse()
    wps: list[np.ndarray] = []
    for idx, (x, y) in enumerate(cells):
        if idx == len(cells) - 1 or (idx > 0 and idx % thin_every == 0):
            wps.append(np.array([(x + 0.5) * CELL_PX, (y + 0.5) * CELL_PX], dtype=np.float64))
    if wps:
        wps[-1] = goal_px.copy()
    return wps


def _reachable_grid(start_px: np.ndarray, avoid_mask: np.ndarray | None,
                    inflate_cells: int = 2, wall_margin: int = 2) -> np.ndarray:
    def _flood(inf_c: int, clear_near_self: bool = False) -> np.ndarray:
        occ = np.zeros((GRID_N, GRID_N), dtype=bool)
        occ[:wall_margin, :] = True
        occ[-wall_margin:, :] = True
        occ[:, :wall_margin] = True
        occ[:, -wall_margin:] = True
        if avoid_mask is not None and np.any(avoid_mask):
            am = avoid_mask
            if clear_near_self:
                am = avoid_mask.copy()
                ix, iy = int(np.clip(round(start_px[0]), 0, RES - 1)), int(np.clip(round(start_px[1]), 0, RES - 1))
                am[max(0, iy - 7):min(RES, iy + 8), max(0, ix - 7):min(RES, ix + 8)] = False
            occ |= _dilate_grid(_downsample_mask(am), inf_c)
        sx = int(np.clip(start_px[0] / CELL_PX, 0, GRID_N - 1))
        sy = int(np.clip(start_px[1] / CELL_PX, 0, GRID_N - 1))
        s_free = _nearest_free(occ, sx, sy, max_r=6)
        vis = np.zeros((GRID_N, GRID_N), dtype=bool)
        if s_free is None:
            return vis
        sx, sy = s_free
        vis[sy, sx] = True
        q = deque([(sx, sy)])
        while q:
            x, y = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < GRID_N and 0 <= ny < GRID_N and not vis[ny, nx] and not occ[ny, nx]:
                    vis[ny, nx] = True
                    q.append((nx, ny))
        return vis

    vis = _flood(inflate_cells, clear_near_self=False)
    if int(np.sum(vis)) < 45 and inflate_cells > 1:
        vis = _flood(1, clear_near_self=True)
    if int(np.sum(vis)) < 45:
        vis = _flood(0, clear_near_self=True)
    return vis


def find_blocker_parking(blocker_px: np.ndarray, target_px: np.ndarray, goal_px: np.ndarray,
                         static_mask_112: np.ndarray, target_mask_112: np.ndarray) -> np.ndarray:
    corridor = bfs_plan_path(target_px, goal_px, static_mask_112, inflate_cells=6, wall_margin=5)
    corr_pts = corridor if corridor else [target_px, 0.5 * (target_px + goal_px), goal_px]

    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ[:6, :] = True
    occ[-6:, :] = True
    occ[:, :6] = True
    occ[:, -6:] = True
    if np.any(static_mask_112):
        occ |= _dilate_grid(_downsample_mask(static_mask_112), 5)
    if np.any(target_mask_112):
        occ |= _dilate_grid(_downsample_mask(target_mask_112), 6)

    sx, sy = int(np.clip(blocker_px[0] / CELL_PX, 0, GRID_N - 1)), int(np.clip(blocker_px[1] / CELL_PX, 0, GRID_N - 1))
    s_free = _nearest_free(occ, sx, sy, max_r=6)
    if s_free is None:
        return np.array([86.0, 20.0], dtype=np.float64)
    sx, sy = s_free
    dist_g = np.full((GRID_N, GRID_N), -1, dtype=np.int32)
    dist_g[sy, sx] = 0
    q = deque([(sx, sy)])
    while q:
        x, y = q.popleft()
        d = dist_g[y, x] + 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_N and 0 <= ny < GRID_N and dist_g[ny, nx] < 0 and not occ[ny, nx]:
                dist_g[ny, nx] = d
                q.append((nx, ny))

    best_pt = np.array([84.0, 20.0], dtype=np.float64)
    best_sc = -1e9
    for y in range(7, GRID_N - 7, 2):
        for x in range(7, GRID_N - 7, 2):
            if dist_g[y, x] < 4:
                continue
            pt = np.array([(x + 0.5) * CELL_PX, (y + 0.5) * CELL_PX], dtype=np.float64)
            d_goal = float(np.linalg.norm(pt - goal_px))
            d_tgt = float(np.linalg.norm(pt - target_px))
            d_corr = min(float(np.linalg.norm(pt - cp)) for cp in corr_pts)
            d_self = float(np.linalg.norm(pt - blocker_px))
            if d_goal < 24.0 or d_tgt < 24.0 or d_corr < 22.0:
                continue
            fwd_dir = goal_px - target_px
            fwd_hat = fwd_dir / max(float(np.linalg.norm(fwd_dir)), 1e-6)
            fwd_proj = float(np.dot(pt - blocker_px, fwd_hat))
            sc = min(d_corr, 38.0) + 0.6 * min(d_goal, 42.0) + 0.35 * min(d_tgt, 36.0) + 0.45 * min(fwd_proj, 30.0) - 0.25 * d_self
            if sc > best_sc:
                best_sc = sc
                best_pt = pt
    return best_pt


def _dilate_mask_112(mask: np.ndarray, steps: int = 2) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        p = out.copy()
        out[1:, :] |= p[:-1, :]
        out[:-1, :] |= p[1:, :]
        out[:, 1:] |= p[:, :-1]
        out[:, :-1] |= p[:, 1:]
    return out


class AgentRuntime:
    """Shared zero-pretraining RGB runtime: BIND, L0 noise/occlusion, tracking & navigation."""

    def __init__(self, port: StrictRGBGoalPort, use_innovate: bool, v3_mode: bool = False):
        self.port = port
        self.use_innovate = use_innovate
        self.v3_mode = v3_mode
        self.gsig = GoalSignature(port.goal_obs)
        self.self_rgb: np.ndarray | None = None
        self.self_pos = np.array([56.0, 56.0], dtype=np.float64)
        self.self_mask: np.ndarray | None = None
        self.self_occluded = False
        self.B_self = np.eye(2, dtype=np.float64) * 4.8
        self.last_proc: np.ndarray | None = None
        self.last_fg: np.ndarray | None = None
        self.prev_fg: np.ndarray | None = None
        self.last_blobs: list[dict] = []
        self.prev_blobs: list[dict] = []
        self.prev_had_occluder: bool = False
        self.last_occluder: np.ndarray | None = None
        self.last_occluder_halo: np.ndarray | None = None
        self.est_sigma = 0.0
        self.trackers: list[KalmanObjectTracker] = []
        self.last_self_delta = np.zeros(2, dtype=np.float64)
        self.obs_frame_count = 0
        # Optional high-damping static envelope for b_topo same-color separation (v3 only)
        self.static_subtract_mask: np.ndarray | None = None

    def _detect_occluder(self, blobs: list[dict]) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.use_innovate:
            return None, None
        occ = None
        area_thresh = max(580, int(2.1 * self.gsig.area)) if self.v3_mode else max(620, int(2.2 * self.gsig.area))
        for b in blobs:
            is_occ = (b["area"] > area_thresh)
            if (not is_occ) and self.v3_mode and self.prev_fg is not None and b["area"] >= 380:
                x0, x1, y0, y1 = b["bbox"]
                bw, bh = x1 - x0 + 1, y1 - y0 + 1
                fill = float(b["area"]) / max(bw * bh, 1)
                ov = int(np.sum(b["mask"] & self.prev_fg))
                prev_ratio = float(ov) / max(b["area"], 1)
                # Online area-jump curtain slab detector: sudden solid rectangle appearance
                if fill >= 0.76 and min(bw, bh) >= 15 and prev_ratio < 0.22:
                    is_occ = True
            if is_occ:
                occ = b["mask"].copy() if occ is None else (occ | b["mask"])
        if occ is None:
            return None, None
        halo = _dilate_mask_112(occ, steps=3) if self.v3_mode else occ
        return occ, halo

    def sense(self, obs: np.ndarray, action_u: np.ndarray | None = None, n_ticks: int = MACRO_TICKS):
        self.obs_frame_count += 1
        self.prev_fg = self.last_fg
        self.prev_blobs = self.last_blobs
        self.prev_had_occluder = (self.last_occluder is not None)
        prev_self = self.self_pos.copy()
        scale_t = float(n_ticks) / float(MACRO_TICKS)
        pred_delta = (self.B_self @ action_u) * scale_t if action_u is not None else np.zeros(2)
        pred_self = np.clip(prev_self + pred_delta, 4.0, RES - 5.0)

        proc, fg, sigma, _ = preprocess_frame(obs, self.gsig, self.use_innovate)
        self.est_sigma = 0.7 * self.est_sigma + 0.3 * sigma if self.obs_frame_count > 1 else sigma
        sblob, blobs = extract_blobs(
            proc, fg, self_rgb=self.self_rgb,
            self_hint=pred_self if self.self_rgb is not None else None,
            min_area=16 if self.self_rgb is None else 55,
        )
        self.last_proc = proc
        self.last_fg = fg
        self.last_blobs = blobs
        self.last_occluder, self.last_occluder_halo = self._detect_occluder(blobs)

        if self.self_rgb is not None:
            if sblob is not None:
                self.self_pos = sblob["centroid"]
                self.self_mask = sblob["mask"]
                self.self_occluded = False
            elif self.use_innovate:
                self.self_pos = pred_self
                self.self_occluded = True
            self.last_self_delta = self.self_pos - prev_self

        # In v3_mode with b_topo static envelope, ONLY re-segment if a raw blob overlaps static_mask
        # with extra non-static area (same-color touching!), avoiding 2x BFS on clean frames.
        track_blobs = blobs
        if self.v3_mode and self.static_subtract_mask is not None and np.any(self.static_subtract_mask):
            need_split = False
            for b in blobs:
                if b["area"] <= 600 and np.any(b["mask"] & self.static_subtract_mask):
                    ov = int(np.sum(b["mask"] & self.static_subtract_mask))
                    if (b["area"] - ov) >= 45:
                        need_split = True
                        break
            if need_split:
                _, dyn_blobs = extract_blobs(
                    proc, fg, self_rgb=self.self_rgb,
                    self_hint=self.self_pos if self.self_rgb is not None else None,
                    min_area=55, subtract_mask=self.static_subtract_mask,
                )
                track_blobs = dyn_blobs

        for tr in self.trackers:
            tr.predict(prev_self, self.last_self_delta)
            tr.update(
                track_blobs, self.last_occluder, prev_self, self.last_self_delta,
                gsig=self.gsig if getattr(tr, "is_target", False) else None,
                self_mask=self.self_mask if not self.self_occluded else None,
            )

    def act(self, u: np.ndarray, n_ticks: int = MACRO_TICKS) -> bool:
        if self.port.remaining <= 0:
            return False
        u_clip = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        obs = self.port.step(u_clip, n_ticks=n_ticks)
        self.sense(obs, u_clip, n_ticks=n_ticks)
        return self.port.remaining > 0

    def bind_self(self):
        self.sense(self.port.last_obs)
        probes = [
            np.array([0.85, 0.0]), np.array([0.85, 0.0]),
            np.array([-0.85, 0.0]), np.array([-0.85, 0.0]),
            np.array([0.0, 0.85]), np.array([0.0, 0.85]),
            np.array([0.0, -0.85]), np.array([0.0, -0.85]),
        ]
        init_cands = [
            {"pos": b["centroid"].copy(), "rgb": b["rgb"].copy(), "area": b["area"],
             "dxs": [], "us": [], "last_pos": b["centroid"].copy()}
            for b in self.last_blobs if b["area"] < 140
        ]
        for u in probes:
            if not self.act(u):
                break
            for c in init_cands:
                best_b = None
                best_d = 12.0
                for b in self.last_blobs:
                    if b["area"] < 140 and float(np.linalg.norm(b["rgb"] - c["rgb"])) < 48.0:
                        d = float(np.linalg.norm(b["centroid"] - c["last_pos"]))
                        if d < best_d:
                            best_d = d
                            best_b = b
                if best_b is not None:
                    c["dxs"].append(best_b["centroid"] - c["last_pos"])
                    c["us"].append(u.copy())
                    c["last_pos"] = best_b["centroid"].copy()

        best_c = None
        best_sc = -1.0
        for c in init_cands:
            if len(c["dxs"]) < 3:
                continue
            dxs = np.array(c["dxs"])
            sc = float(np.sum(np.linalg.norm(dxs, axis=1)))
            if sc > best_sc:
                best_sc = sc
                best_c = c

        if best_c is not None:
            self.self_rgb = best_c["rgb"].astype(np.float32)
            self.self_pos = best_c["last_pos"].copy()
            U = np.array(best_c["us"])
            DX = np.array(best_c["dxs"])
            B_T, _, _, _ = np.linalg.lstsq(U, DX, rcond=None)
            B_fit = B_T.T
            if 2.0 < float(np.linalg.norm(B_fit)) < 14.0:
                self.B_self = B_fit
            self.sense(self.port.last_obs)

    def action_for_delta(self, delta_px: np.ndarray, max_speed: float = 1.0) -> np.ndarray:
        try:
            u = np.linalg.solve(self.B_self, delta_px)
        except np.linalg.LinAlgError:
            u = delta_px / 4.8
        nrm = float(np.linalg.norm(u))
        if nrm > max_speed:
            u = u * (max_speed / nrm)
        return u

    def navigate_agent(self, dest_px: np.ndarray, avoid_mask: np.ndarray | None,
                       max_steps: int = 38, tol_px: float = 2.8, speed: float = 0.95,
                       safe_inflate: int = 3, gentle_end: bool = False) -> bool:
        dest = np.clip(dest_px, 4.5, RES - 5.5)
        if avoid_mask is not None and np.any(avoid_mask):
            for _ in range(3):
                if self.port.remaining <= 0:
                    return False
                ix, iy = int(np.clip(round(self.self_pos[0]), 0, RES - 1)), int(np.clip(round(self.self_pos[1]), 0, RES - 1))
                y0, y1 = max(0, iy - 6), min(RES, iy + 7)
                x0, x1 = max(0, ix - 6), min(RES, ix + 7)
                patch = avoid_mask[y0:y1, x0:x1]
                if not np.any(patch):
                    break
                py, px = np.nonzero(patch)
                pts = np.stack([(px + x0).astype(np.float64), (py + y0).astype(np.float64)], axis=1)
                diffs = self.self_pos[None, :] - pts
                d2 = np.sum(diffs * diffs, axis=1)
                k = int(np.argmin(d2))
                if d2[k] >= 36.0:
                    break
                away = diffs[k]
                an = float(np.linalg.norm(away))
                if an < 1e-3:
                    away = dest - self.self_pos
                    an = max(float(np.linalg.norm(away)), 1e-3)
                self.act(self.action_for_delta((away / an) * 4.5, max_speed=0.72))

        wp = dest
        for step_i in range(max_steps):
            if self.port.remaining <= 0:
                return False
            err = dest - self.self_pos
            d_err = float(np.linalg.norm(err))
            if d_err <= tol_px:
                return True
            if step_i % 2 == 0 or float(np.linalg.norm(wp - self.self_pos)) < 2.8:
                wps = bfs_plan_path(self.self_pos, dest, avoid_mask, inflate_cells=safe_inflate, wall_margin=2, thin_every=2)
                if wps is None and safe_inflate > 3:
                    wps = bfs_plan_path(self.self_pos, dest, avoid_mask, inflate_cells=3, wall_margin=2, thin_every=2)
                if wps is None:
                    wps = bfs_plan_path(self.self_pos, dest, avoid_mask, inflate_cells=2, wall_margin=2, thin_every=2)
                if wps:
                    wp = wps[1] if (len(wps) > 1 and float(np.linalg.norm(wps[0] - self.self_pos)) < 2.5) else wps[0]
                else:
                    wp = dest
            step_spd = min(speed, 0.56) if (gentle_end and d_err < 9.5) else speed
            u = self.action_for_delta(wp - self.self_pos, max_speed=step_spd)
            self.act(u)
        return float(np.linalg.norm(dest - self.self_pos)) <= tol_px + 2.0


def build_avoid_mask(blobs: list[dict], exclude_pos: np.ndarray | None = None,
                     exclude_r: float = 12.0, occluder: np.ndarray | None = None) -> np.ndarray:
    m = np.zeros((RES, RES), dtype=bool)
    for b in blobs:
        if b["area"] > 620:
            continue
        if exclude_pos is not None and float(np.linalg.norm(b["centroid"] - exclude_pos)) < exclude_r:
            continue
        m |= b["mask"]
    if occluder is not None:
        m &= ~occluder
    return m


def _choose_torque_contact(obj_mask: np.ndarray, c: np.ndarray, ang_err: float,
                           goal_c: np.ndarray, self_pos: np.ndarray,
                           obs_mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(obj_mask)
    if xs.size < 25:
        return None
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    rel = pts - c[None, :]
    rads = np.linalg.norm(rel, axis=1)
    max_r = float(np.max(rads))
    if max_r < 5.0:
        return None
    s = -1.0 if ang_err > 0.0 else 1.0
    ang_pts = np.arctan2(rel[:, 1], rel[:, 0])
    to_goal = goal_c - c
    best = None
    best_sc = -1e9
    for sec in range(12):
        lo = -math.pi + sec * (2.0 * math.pi / 12.0)
        hi = lo + (2.0 * math.pi / 12.0)
        in_sec = (ang_pts >= lo) & (ang_pts < hi) & (rads >= 0.62 * max_r)
        if not np.any(in_sec):
            continue
        sub_r = rads[in_sec]
        sub_p = pts[in_sec]
        k = int(np.argmax(sub_r))
        p_tip = sub_p[k]
        rv = p_tip - c
        rlen = float(np.linalg.norm(rv))
        rhat = rv / max(rlen, 1e-6)
        t_hat = s * np.array([-rhat[1], rhat[0]], dtype=np.float64)
        p_stage = p_tip - 10.5 * t_hat
        if p_stage[0] < 5.5 or p_stage[0] > RES - 6.5 or p_stage[1] < 5.5 or p_stage[1] > RES - 6.5:
            continue
        ix, iy = int(round(p_stage[0])), int(round(p_stage[1]))
        y0, y1 = max(0, iy - 4), min(RES, iy + 5)
        x0, x1 = max(0, ix - 4), min(RES, ix + 5)
        if np.any(obj_mask[y0:y1, x0:x1]):
            continue
        if obs_mask is not None and np.any(obs_mask[y0:y1, x0:x1]):
            continue
        wall_clr = min(p_stage[0] - 3.0, RES - 4.0 - p_stage[0], p_stage[1] - 3.0, RES - 4.0 - p_stage[1])
        goal_bonus = float(np.dot(t_hat, to_goal))
        d_agent = float(np.linalg.norm(p_stage - self_pos))
        sc = 1.6 * rlen + 0.35 * min(wall_clr, 15.0) + 0.9 * goal_bonus - 0.14 * d_agent
        if sc > best_sc:
            best_sc = sc
            best = (p_stage, p_tip, t_hat)
    return best


def push_toward_waypoint(rt: AgentRuntime, obj_pos: np.ndarray, obj_rad: float,
                         wp: np.ndarray, avoid_mask: np.ndarray | None,
                         speed_cap: float = 0.85, occluded: bool = False,
                         orbit_steps: int = 10) -> None:
    d_vec = wp - obj_pos
    dist = float(np.linalg.norm(d_vec))
    if dist < 0.8:
        rt.act(np.zeros(2))
        return
    d_hat = d_vec / dist
    r_stage = max(10.0, min(15.5, obj_rad + (2.2 if dist < 4.5 else 3.5)))
    stage_pt = np.clip(obj_pos - r_stage * d_hat, 4.5, RES - 5.5)

    rel_a = rt.self_pos - obj_pos
    da = float(np.linalg.norm(rel_a))
    align = float(np.dot(rel_a, -d_hat)) / max(da, 1e-6)

    if occluded and align > 0.45 and da < r_stage + 10.0:
        aim = obj_pos + 2.5 * d_hat
        u = rt.action_for_delta(aim - rt.self_pos, max_speed=min(0.62, speed_cap))
        rt.act(u)
        return

    need_orbit = (align < 0.52) if (da < r_stage + 3.0) else (align < 0.62 or da > r_stage + 8.5)
    t_before = rt.port.ticks
    if need_orbit:
        rt.navigate_agent(stage_pt, avoid_mask, max_steps=orbit_steps, tol_px=3.0, speed=0.95)
    if rt.port.ticks == t_before:
        lat = rel_a - float(np.dot(rel_a, d_hat)) * d_hat
        aim = obj_pos + min(4.5, max(1.2, dist)) * d_hat - 0.38 * lat
        min_spd = 0.22 if dist < 4.0 else 0.36
        spd = min(speed_cap, max(min_spd, dist / (8.5 if dist < 4.0 else 6.0)))
        u = rt.action_for_delta(aim - rt.self_pos, max_speed=spd)
        rt.act(u)


def find_free_pocket_push(rt: AgentRuntime, obj_mask: np.ndarray, c: np.ndarray,
                          push_dir: np.ndarray, static_mask: np.ndarray | None = None,
                          reach_grid: np.ndarray | None = None,
                          stand_off: float = 7.5) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(obj_mask)
    if xs.size < 20:
        return None
    d_hat = push_dir / max(float(np.linalg.norm(push_dir)), 1e-6)
    perp = np.array([-d_hat[1], d_hat[0]], dtype=np.float64)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    if reach_grid is None:
        avoid = obj_mask if static_mask is None else (obj_mask | static_mask)
        reach_grid = _reachable_grid(rt.self_pos, avoid, inflate_cells=2, wall_margin=2)
    proj_p = (pts - c[None, :]) @ perp
    proj_d = (pts - c[None, :]) @ d_hat
    p_min, p_max = float(np.min(proj_p)), float(np.max(proj_p))
    best = None
    best_sc = -1e9
    for s_val in np.linspace(p_min + 1.0, p_max - 1.0, 11):
        sl = np.abs(proj_p - s_val) <= 1.8
        if not np.any(sl):
            continue
        sub_pts = pts[sl]
        sub_d = proj_d[sl]
        k = int(np.argmin(sub_d))
        p_hit = sub_pts[k]
        p_stage = p_hit - stand_off * d_hat
        if p_stage[0] < 4.5 or p_stage[0] > RES - 5.5 or p_stage[1] < 4.5 or p_stage[1] > RES - 5.5:
            continue
        ix, iy = int(round(p_stage[0])), int(round(p_stage[1]))
        y0, y1 = max(0, iy - 3), min(RES, iy + 4)
        x0, x1 = max(0, ix - 3), min(RES, ix + 4)
        if np.any(obj_mask[y0:y1, x0:x1]):
            continue
        if static_mask is not None and np.any(static_mask[y0:y1, x0:x1]):
            continue
        gx = int(np.clip(p_stage[0] / CELL_PX, 0, GRID_N - 1))
        gy = int(np.clip(p_stage[1] / CELL_PX, 0, GRID_N - 1))
        if not reach_grid[gy, gx]:
            continue
        w_clr = min(p_stage[0] - 3.0, RES - 4.0 - p_stage[0], p_stage[1] - 3.0, RES - 4.0 - p_stage[1])
        sc = -0.7 * abs(float(s_val)) + 0.55 * min(w_clr, 12.0) - 0.08 * float(np.linalg.norm(p_stage - rt.self_pos))
        if sc > best_sc:
            best_sc = sc
            best = (p_stage, p_hit, d_hat)
    return best


def _find_blob_match(rt: AgentRuntime, pos_hint: np.ndarray, rgb_ref: np.ndarray,
                     area_ref: float, gate: float = 20.0,
                     blobs: list[dict] | None = None) -> dict | None:
    pool = rt.last_blobs if blobs is None else blobs
    best, best_sc = None, 1e18
    for b in pool:
        if b["area"] > max(600, int(2.1 * area_ref)) or b["area"] < max(55, int(0.42 * area_ref)):
            continue
        cd = float(np.linalg.norm(b["rgb"] - rgb_ref))
        if cd > 52.0:
            continue
        dd = float(np.linalg.norm(b["centroid"] - pos_hint))
        if dd <= gate:
            sc = dd + 0.1 * cd
            if sc < best_sc:
                best_sc = sc
                best = b
    return best


def _wait_if_occluded(rt: AgentRuntime, pos_hint: np.ndarray, rgb_ref: np.ndarray,
                      area_ref: float, max_wait: int = 24) -> dict | None:
    for _ in range(max_wait):
        b = _find_blob_match(rt, pos_hint, rgb_ref, area_ref, gate=24.0)
        if b is not None:
            return b
        if rt.last_occluder is None:
            return None
        if not rt.act(np.zeros(2)):
            return None
    return _find_blob_match(rt, pos_hint, rgb_ref, area_ref, gate=24.0)


def _seg_hits_mask(p0: np.ndarray, p1: np.ndarray, mask: np.ndarray, pad: int = 5) -> bool:
    for t in np.linspace(0.08, 0.92, 22):
        pt = (1.0 - t) * p0 + t * p1
        x, y = int(round(pt[0])), int(round(pt[1]))
        y0, y1 = max(0, y - pad), min(RES, y + pad + 1)
        x0, x1 = max(0, x - pad), min(RES, x + pad + 1)
        if np.any(mask[y0:y1, x0:x1]):
            return True
    return False


# =============================================================================
# PLANNER 1: Exact Ported Wave32/T4 META-ATLAS v2 Baseline (P1_t4_meta_atlas_v2)
# =============================================================================

def certify_slot_v2(rt: AgentRuntime, cand: dict, static_mask: np.ndarray,
                    diag: dict, prefer_dir: np.ndarray | None = None) -> tuple[str, dict | None]:
    c_pos = cand["centroid"].copy()
    c_rgb = cand["rgb"].copy()
    c_area = float(cand["area"])
    xmin, xmax, ymin, ymax = cand["bbox"]

    d_norm = c_pos - rt.self_pos
    dn = float(np.linalg.norm(d_norm))
    d_norm = d_norm / max(dn, 1e-6)
    probe_dirs: list[np.ndarray] = []
    if prefer_dir is not None and float(np.linalg.norm(prefer_dir)) > 1e-3:
        pd0 = prefer_dir / float(np.linalg.norm(prefer_dir))
        probe_dirs.append(pd0)
        probe_dirs.append(-pd0)
    probe_dirs.append(d_norm)
    if ymin < 15:
        probe_dirs.append(np.array([0.0, 1.0]))
    if xmin < 15:
        probe_dirs.append(np.array([1.0, 0.0]))
    if ymax > RES - 16:
        probe_dirs.append(np.array([0.0, -1.0]))
    if xmax > RES - 16:
        probe_dirs.append(np.array([-1.0, 0.0]))
    probe_dirs.append(np.array([-d_norm[1], d_norm[0]]))
    probe_dirs.append(np.array([d_norm[1], -d_norm[0]]))
    near_any_wall = (xmin < 16 or ymin < 16 or xmax > RES - 17 or ymax > RES - 17)
    max_exec = 3 if near_any_wall else 2
    uniq_dirs: list[np.ndarray] = []
    for pd in probe_dirs:
        if all(float(np.dot(pd, u)) < 0.85 for u in uniq_dirs):
            uniq_dirs.append(pd)

    moved_dir = None
    b_after = None
    exec_count = 0
    for p_idx, p_dir in enumerate(uniq_dirs):
        if rt.port.remaining <= 130 or exec_count >= max_exec:
            break
        b0 = _wait_if_occluded(rt, c_pos, c_rgb, c_area)
        if b0 is None:
            break
        c_pos = b0["centroid"].copy()
        m0 = b0["mask"].copy()
        if p_idx == 0:
            stage = np.clip(c_pos - (b0["radius"] + 3.5) * p_dir, 4.5, RES - 5.5)
            hit_pt = c_pos
        else:
            fp = find_free_pocket_push(rt, m0, c_pos, p_dir, static_mask)
            if fp is None:
                continue
            stage, hit_pt, p_dir = fp
            diag["tangential_probes"] += 1

        avoid = build_avoid_mask(rt.last_blobs, occluder=rt.last_occluder)
        reached = rt.navigate_agent(stage, avoid, max_steps=45, tol_px=3.0, speed=0.98)
        if not reached and float(np.linalg.norm(rt.self_pos - stage)) > 8.0:
            continue
        b_pre = _wait_if_occluded(rt, c_pos, c_rgb, c_area)
        if b_pre is None:
            continue
        exec_count += 1
        p_pre = b_pre["centroid"].copy()
        m_pre = b_pre["mask"].copy()
        if p_idx == 0:
            hit_pt = p_pre.copy()

        for _ in range(6):
            if rt.port.remaining <= 0:
                break
            if float(np.linalg.norm(rt.self_pos - hit_pt)) <= b_pre["radius"] + 4.0:
                break
            rt.act(rt.action_for_delta(hit_pt - rt.self_pos, max_speed=0.90))

        for _ in range(7):
            if rt.port.remaining <= 0:
                break
            aim = hit_pt + 5.0 * p_dir
            u = rt.action_for_delta(aim - rt.self_pos, max_speed=0.95)
            rt.act(u)
            hit_pt = hit_pt + 1.6 * p_dir

        b1 = _wait_if_occluded(rt, p_pre, c_rgb, c_area)
        if b1 is None:
            continue
        disp = float(np.linalg.norm(b1["centroid"] - p_pre))
        inter = int(np.sum(m_pre & b1["mask"]))
        union = int(np.sum(m_pre | b1["mask"]))
        m_chg = 1.0 - float(inter / max(union, 1))
        if disp >= 1.8 or m_chg >= 0.18:
            moved_dir = p_dir
            b_after = b1
            break

    if moved_dir is None or b_after is None:
        return "STATIC", _find_blob_match(rt, c_pos, c_rgb, c_area, gate=22.0)

    for _ in range(3):
        rt.act(rt.action_for_delta(-moved_dir * 5.0, max_speed=0.85))
    rt.act(np.zeros(2), n_ticks=5)

    b_idle0 = _wait_if_occluded(rt, b_after["centroid"], c_rgb, c_area)
    p_idle0 = b_idle0["centroid"].copy() if b_idle0 is not None else b_after["centroid"].copy()

    tau_drift = max(1.85, 1.4 + 0.24 * rt.est_sigma)
    for inc in (13, 13, 26, 52):
        if rt.port.remaining <= 0:
            break
        rt.act(np.zeros(2), n_ticks=inc)
        b_chk = _wait_if_occluded(rt, p_idle0, c_rgb, c_area)
        if b_chk is None:
            if rt.port.remaining > 0:
                diag["ghosts_rejected"] += 1
                return "GHOST", None
            return "STATIC", None
        drift = float(np.linalg.norm(b_chk["centroid"] - p_idle0))
        if drift > tau_drift:
            diag["ghosts_rejected"] += 1
            return "GHOST", b_chk
    return "MOVABLE", b_chk


def run_p1_t4_meta_atlas_v2(port: StrictRGBGoalPort) -> dict:
    """Exact ported Wave32/T4 P2_meta_atlas_v2 baseline (v3_mode=False)."""
    rt = AgentRuntime(port, use_innovate=True, v3_mode=False)
    rt.bind_self()
    diag = {
        "certified_ghost": False,
        "certified_any": False,
        "tangential_probes": 0,
        "ghosts_rejected": 0,
        "static_certified": 0,
        "blocker_cleared": False,
        "occluded_push_frames": 0,
    }

    goal_c = rt.gsig.centroid
    static_mask = np.zeros((RES, RES), dtype=bool)
    rejected_ghosts: list[tuple[np.ndarray, np.ndarray]] = []
    target_tr: KalmanObjectTracker | None = None
    blocker_tr: KalmanObjectTracker | None = None

    def _is_known_blob(b: dict) -> bool:
        if target_tr is not None and float(np.linalg.norm(b["centroid"] - target_tr.pos)) < 14.0:
            return True
        if blocker_tr is not None and float(np.linalg.norm(b["centroid"] - blocker_tr.pos)) < 14.0:
            return True
        if np.any(static_mask & b["mask"]):
            return True
        for gr, gp in rejected_ghosts:
            if float(np.linalg.norm(b["rgb"] - gr)) < 58.0:
                return True
            if (float(np.linalg.norm(b["centroid"] - gp)) < 24.0
                    and float(np.linalg.norm(b["rgb"] - rt.gsig.rgb)) > 48.0):
                return True
        return False

    def _is_goal_match(b: dict) -> bool:
        cd = float(np.linalg.norm(b["rgb"] - rt.gsig.rgb))
        ar = b["area"] / max(rt.gsig.area, 1.0)
        _, s_iou, _ = rt.gsig.match_pose(b["mask"], b["centroid"][0], b["centroid"][1])
        return (cd < 48.0) and (0.55 <= ar <= 1.55) and (s_iou >= 0.45)

    for _pass in range(8):
        if target_tr is not None or port.remaining <= 120:
            break
        while rt.last_occluder is not None and port.remaining > 120:
            rt.act(np.zeros(2))
        cands = [b for b in rt.last_blobs if 65 <= b["area"] <= 560 and not _is_known_blob(b)]
        if not cands:
            rt.act(np.zeros(2))
            continue
        cands.sort(key=lambda b: float(np.linalg.norm(b["centroid"] - rt.self_pos)))
        cand = cands[0]
        label, b_fin = certify_slot_v2(rt, cand, static_mask, diag)
        if label == "STATIC":
            static_mask |= (b_fin["mask"] if b_fin is not None else cand["mask"])
            diag["static_certified"] += 1
        elif label == "GHOST":
            rejected_ghosts.append((cand["rgb"].copy(), cand["centroid"].copy()))
        elif label == "MOVABLE" and b_fin is not None:
            tr = KalmanObjectTracker(b_fin["centroid"], b_fin["area"], b_fin["rgb"], b_fin["radius"])
            tr.last_mask = b_fin["mask"]
            if _is_goal_match(b_fin):
                tr.is_target = True
                target_tr = tr
                rt.trackers.append(tr)
                diag["certified_any"] = True
            else:
                tr.is_target = False
                blocker_tr = tr
                rt.trackers.append(tr)

    if target_tr is None:
        return diag

    for _ in range(4):
        if port.remaining <= 160:
            break
        while rt.last_occluder is not None and port.remaining > 160:
            rt.act(np.zeros(2))
        unknowns = [b for b in rt.last_blobs if 95 <= b["area"] <= 560 and not _is_known_blob(b)]
        if not unknowns:
            break
        unk_mask = np.zeros((RES, RES), dtype=bool)
        for b in unknowns:
            unk_mask |= b["mask"]
        if blocker_tr is not None:
            if bfs_plan_path(target_tr.pos, goal_c, static_mask | unk_mask, inflate_cells=6, wall_margin=4) is not None:
                static_mask |= unk_mask
                break
        all_obs = static_mask | unk_mask
        if blocker_tr is not None and blocker_tr.last_mask is not None:
            all_obs |= blocker_tr.last_mask
        detour_path = bfs_plan_path(target_tr.pos, goal_c, all_obs, inflate_cells=6, wall_margin=4)
        corridor_hits = [b for b in unknowns if _seg_hits_mask(target_tr.pos, goal_c, b["mask"], pad=7)]
        if detour_path is not None and not corridor_hits:
            for b in unknowns:
                static_mask |= b["mask"]
            break
        pool = corridor_hits if corridor_hits else unknowns
        pool.sort(key=lambda b: float(np.linalg.norm(b["centroid"] - 0.5 * (target_tr.pos + goal_c))))
        cand = pool[0]
        corr_dir = goal_c - target_tr.pos
        label, b_fin = certify_slot_v2(rt, cand, static_mask, diag, prefer_dir=corr_dir)
        if label == "STATIC":
            static_mask |= (b_fin["mask"] if b_fin is not None else cand["mask"])
            diag["static_certified"] += 1
        elif label == "GHOST":
            rejected_ghosts.append((cand["rgb"].copy(), cand["centroid"].copy()))
        elif label == "MOVABLE" and b_fin is not None:
            tr = KalmanObjectTracker(b_fin["centroid"], b_fin["area"], b_fin["rgb"], b_fin["radius"])
            tr.last_mask = b_fin["mask"]
            tr.is_target = False
            blocker_tr = tr
            rt.trackers.append(tr)
            for b in unknowns:
                if float(np.linalg.norm(b["centroid"] - b_fin["centroid"])) > 14.0:
                    static_mask |= b["mask"]
            break

    if blocker_tr is not None:
        blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
        need_clear = (
            bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=8, wall_margin=4) is None
            or _seg_hits_mask(target_tr.pos, goal_c, blk_m, pad=9)
        )
        if need_clear:
            tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
            p_park = find_blocker_parking(blocker_tr.pos, target_tr.pos, goal_c, static_mask, tgt_m)
            for step_c in range(130):
                if port.remaining <= 220:
                    break
                blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
                tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
                if step_c % 4 == 0:
                    clear_path = bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=7, wall_margin=4)
                    if (clear_path is not None
                            and float(np.linalg.norm(blocker_tr.pos - goal_c)) > 24.0
                            and not _seg_hits_mask(target_tr.pos, goal_c, blk_m, pad=10)):
                        diag["blocker_cleared"] = True
                        break
                if float(np.linalg.norm(blocker_tr.pos - p_park)) < 5.0:
                    diag["blocker_cleared"] = True
                    break
                b_wps = bfs_plan_path(blocker_tr.pos, p_park, static_mask | tgt_m, inflate_cells=4, wall_margin=4)
                b_wp = b_wps[0] if b_wps else p_park
                if b_wps and len(b_wps) > 1 and float(np.linalg.norm(blocker_tr.pos - b_wp)) < 6.0:
                    b_wp = b_wps[1]
                push_toward_waypoint(rt, blocker_tr.pos, blocker_tr.radius_px, b_wp,
                                     static_mask | tgt_m | blk_m, speed_cap=0.92)
            blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
            if bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=6, wall_margin=4) is not None:
                diag["blocker_cleared"] = True

    stall_counter = 0
    prev_t_pos = target_tr.pos.copy()
    cached_wps: list[np.ndarray] | None = None
    replan_ctr = 0
    while port.remaining > 0:
        iou_stop = 0.73 if rt.est_sigma > 2.0 else 0.77
        if (not target_tr.occluded
                and target_tr.last_live_iou >= iou_stop
                and float(np.linalg.norm(target_tr.pos - goal_c)) < 2.2
                and abs(target_tr.last_angle) < 0.11):
            break
        if replan_ctr % 8 == 0 and rt.last_occluder is None and rt.last_fg is not None and np.any(static_mask):
            live_fg_pad = _dilate_mask_112(rt.last_fg, steps=1)
            static_mask &= live_fg_pad

        blk_m = blocker_tr.last_mask if (blocker_tr is not None and blocker_tr.last_mask is not None) else np.zeros((RES, RES), dtype=bool)
        obs_mask = static_mask | blk_m
        tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
        dist_g = float(np.linalg.norm(goal_c - target_tr.pos))

        if dist_g < 11.0 and not _seg_hits_mask(target_tr.pos, goal_c, obs_mask, pad=6):
            wp = goal_c
            cached_wps = None
        else:
            if cached_wps is None or replan_ctr % 5 == 0:
                cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=7, wall_margin=6)
                if cached_wps is None:
                    cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=6, wall_margin=5)
                if cached_wps is None:
                    cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=5, wall_margin=4)
            replan_ctr += 1
            while cached_wps and len(cached_wps) > 1 and float(np.linalg.norm(target_tr.pos - cached_wps[0])) < 7.0:
                cached_wps.pop(0)
            wp = cached_wps[0] if cached_wps else goal_c

        d_wp = wp - target_tr.pos
        d_wp_hat = d_wp / max(float(np.linalg.norm(d_wp)), 1e-6)
        wp_stage = target_tr.pos - (target_tr.radius_px + 3.0) * d_wp_hat
        sx_i, sy_i = int(np.clip(round(wp_stage[0]), 0, RES - 1)), int(np.clip(round(wp_stage[1]), 0, RES - 1))
        obs_blocks_stage = bool(
            dist_g > 12.0
            and np.any(obs_mask[max(0, sy_i - 4):min(RES, sy_i + 5), max(0, sx_i - 4):min(RES, sx_i + 5)])
        )
        near_l = dist_g > 12.0 and target_tr.pos[0] < 20.5 and wp_stage[0] < 7.5
        near_r = dist_g > 12.0 and target_tr.pos[0] > RES - 21.5 and wp_stage[0] > RES - 8.5
        near_t = dist_g > 12.0 and target_tr.pos[1] < 20.5 and wp_stage[1] < 7.5
        near_b = dist_g > 12.0 and target_tr.pos[1] > RES - 21.5 and wp_stage[1] > RES - 8.5

        if (not target_tr.occluded) and (near_l or near_r or near_t or near_b or obs_blocks_stage) and np.any(tgt_m):
            peeled = False
            reach_g = _reachable_grid(rt.self_pos, obs_mask | tgt_m, inflate_cells=2, wall_margin=2)
            if obs_blocks_stage and not (near_l or near_r or near_t or near_b):
                for ed in (d_wp_hat, np.array([-d_wp_hat[1], d_wp_hat[0]]), np.array([d_wp_hat[1], -d_wp_hat[0]])):
                    fp = find_free_pocket_push(rt, tgt_m, target_tr.pos, ed, obs_mask, reach_grid=reach_g)
                    if fp is not None:
                        p_stage, p_hit, d_hat = fp
                        rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=20, tol_px=2.6, speed=0.92)
                        for _ in range(7):
                            if port.remaining <= 0:
                                break
                            rt.act(rt.action_for_delta((p_hit + 5.0 * d_hat) - rt.self_pos, max_speed=0.85))
                            p_hit = p_hit + 1.4 * d_hat
                        peeled = True
                        break
            if (not peeled) and (near_l or near_r or near_t or near_b) and stall_counter >= 1:
                ys_m, xs_m = np.nonzero(tgt_m)
                if xs_m.size > 20:
                    if near_l or near_r:
                        idx_far = int(np.argmax(xs_m) if near_l else np.argmin(xs_m))
                        p_far = np.array([float(xs_m[idx_far]), float(ys_m[idx_far])])
                        sign_p = -1.0 if (target_tr.pos[1] > 56.0) else 1.0
                        if stall_counter % 2 == 0:
                            sign_p = -sign_p
                        t_dir = np.array([0.0, sign_p])
                    else:
                        idx_far = int(np.argmax(ys_m) if near_t else np.argmin(ys_m))
                        p_far = np.array([float(xs_m[idx_far]), float(ys_m[idx_far])])
                        sign_p = -1.0 if (target_tr.pos[0] > 56.0) else 1.0
                        if stall_counter % 2 == 0:
                            sign_p = -sign_p
                        t_dir = np.array([sign_p, 0.0])
                    p_stage = np.clip(p_far - 10.5 * t_dir, 5.0, RES - 6.0)
                    rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=22, tol_px=2.6, speed=0.90)
                    for _ in range(7):
                        if port.remaining <= 0:
                            break
                        rt.act(rt.action_for_delta((p_far + 5.0 * t_dir) - rt.self_pos, max_speed=0.80))
                        p_far = p_far + 1.4 * t_dir
                    peeled = True
            if not peeled:
                esc_dirs = []
                if near_t:
                    esc_dirs.append(np.array([0.0, 1.0]))
                if near_l:
                    esc_dirs.append(np.array([1.0, 0.0]))
                if near_b:
                    esc_dirs.append(np.array([0.0, -1.0]))
                if near_r:
                    esc_dirs.append(np.array([-1.0, 0.0]))
                for ed in esc_dirs:
                    if np.any(obs_mask) and _seg_hits_mask(target_tr.pos, target_tr.pos + 22.0 * ed, obs_mask, pad=4):
                        continue
                    fp = find_free_pocket_push(rt, tgt_m, target_tr.pos, ed, obs_mask, reach_grid=reach_g)
                    if fp is not None:
                        p_stage, p_hit, d_hat = fp
                        rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=20, tol_px=2.6, speed=0.95)
                        for _ in range(7):
                            if port.remaining <= 0:
                                break
                            rt.act(rt.action_for_delta((p_hit + 5.0 * d_hat) - rt.self_pos, max_speed=0.88))
                            p_hit = p_hit + 1.4 * d_hat
                        peeled = True
                        break
            if peeled:
                cached_wps = None
                if float(np.linalg.norm(target_tr.pos - prev_t_pos)) < 2.5 or (
                    (near_l and target_tr.pos[0] < 16.0) or (near_t and target_tr.pos[1] < 16.0)
                ):
                    stall_counter += 1
                else:
                    stall_counter = 0
                prev_t_pos = target_tr.pos.copy()
                continue

        if target_tr.occluded:
            if dist_g < 5.2:
                rt.act(np.zeros(2))
                continue
            diag["occluded_push_frames"] += 1
            push_toward_waypoint(rt, target_tr.pos, target_tr.radius_px, wp, obs_mask | tgt_m,
                                 speed_cap=0.65, occluded=True)
            continue

        need_rot = (dist_g < 6.0 and abs(target_tr.last_angle) > 0.16) or (dist_g < 4.5 and abs(target_tr.last_angle) > 0.10)
        if need_rot and np.any(tgt_m):
            tc = _choose_torque_contact(tgt_m, target_tr.pos, target_tr.last_angle, goal_c, rt.self_pos, obs_mask)
            if tc is not None:
                t_pre = port.ticks
                p_stage, p_tip, t_hat = tc
                rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=20, tol_px=2.4, speed=0.90)
                init_sign = 1.0 if target_tr.last_angle > 0 else -1.0
                for _ in range(6):
                    if port.remaining <= 0 or target_tr.occluded:
                        break
                    if float(np.linalg.norm(rt.self_pos - p_tip)) <= 4.3:
                        break
                    rt.act(rt.action_for_delta(p_tip - rt.self_pos, max_speed=0.62))
                a_abs = abs(target_tr.last_angle)
                n_tap = 6 if a_abs > 0.70 else (4 if a_abs > 0.30 else 2)
                spd = 0.58 if a_abs > 0.55 else (0.44 if a_abs > 0.25 else 0.32)
                for _ in range(n_tap):
                    if port.remaining <= 0 or target_tr.occluded:
                        break
                    if abs(target_tr.last_angle) < 0.08 or (target_tr.last_angle * init_sign < -0.04):
                        break
                    if float(np.linalg.norm(target_tr.pos - goal_c)) > 9.0:
                        break
                    rt.act(rt.action_for_delta((p_tip + 3.8 * t_hat) - rt.self_pos, max_speed=spd))
                    p_tip = p_tip + 1.0 * t_hat
                if port.ticks == t_pre:
                    rt.act(np.zeros(2))
                continue

        spd_cap = min(0.55, max(0.24, dist_g / 7.5)) if (dist_g < 11.0 and np.allclose(wp, goal_c)) else 0.98
        push_toward_waypoint(rt, target_tr.pos, target_tr.radius_px, wp, obs_mask | tgt_m, speed_cap=spd_cap)

        if float(np.linalg.norm(target_tr.pos - prev_t_pos)) < 0.3:
            stall_counter += 1
        else:
            stall_counter = 0
            prev_t_pos = target_tr.pos.copy()
    return diag


# =============================================================================
# PLANNER 2: OCCAM-v3 Meta-Tower (L0 + b_topo + L1/L2/L3 Limit-Surface CEM)
# =============================================================================

class TopoSlotMemory:
    """b_topo: High-damping pre-contact object-slot topological identity memory.
    Prevents same-color movable blockers from merging into static baffles on contact."""

    def __init__(self):
        self.slots: list[dict] = []

    def observe_precontact(self, blobs: list[dict], occluder_halo: np.ndarray | None):
        if occluder_halo is not None:
            return
        for b in blobs:
            if not (65 <= b["area"] <= 560):
                continue
            matched = False
            for s in self.slots:
                if float(np.linalg.norm(b["centroid"] - s["centroid_init"])) < 12.0:
                    matched = True
                    break
                if np.any(b["mask"] & s["mask_init"]):
                    matched = True
                    break
            if not matched:
                self.slots.append({
                    "id": len(self.slots),
                    "mask_init": b["mask"].copy(),
                    "centroid_init": b["centroid"].copy(),
                    "area_init": float(b["area"]),
                    "rgb": b["rgb"].copy(),
                    "status": "UNKNOWN",
                })

    def mark_status(self, pos: np.ndarray, mask: np.ndarray | None, status: str):
        for s in self.slots:
            if float(np.linalg.norm(pos - s["centroid_init"])) < 14.0 or (
                mask is not None and int(np.sum(mask & s["mask_init"])) > 20
            ):
                s["status"] = status
                return

    def dormant_static_envelope(self, static_mask: np.ndarray,
                                exclude_pos: np.ndarray, exclude_mask: np.ndarray,
                                live_fg: np.ndarray | None) -> np.ndarray:
        """Union of certified static_mask + all OTHER unmoved pre-contact b_topo slots."""
        env = static_mask.copy()
        if live_fg is None:
            return env
        for s in self.slots:
            if s["status"] in ("MOVABLE", "GHOST"):
                continue
            if float(np.linalg.norm(s["centroid_init"] - exclude_pos)) < 11.0:
                continue
            if int(np.sum(s["mask_init"] & exclude_mask)) > 15:
                continue
            # Slot is intact stationary obstacle if >= 82% of its initial footprint is still fg
            intact = float(np.sum(s["mask_init"] & live_fg)) / max(s["area_init"], 1.0)
            if intact >= 0.82:
                env |= s["mask_init"]
        return env


def _find_blob_with_btopo(rt: AgentRuntime, pos_hint: np.ndarray, rgb_ref: np.ndarray,
                          area_ref: float, static_env: np.ndarray | None,
                          gate: float = 24.0) -> dict | None:
    b = _find_blob_match(rt, pos_hint, rgb_ref, area_ref, gate=gate)
    if b is not None:
        if static_env is None or not np.any(b["mask"] & static_env) or b["area"] <= 1.32 * area_ref:
            return b
    # Motion-difference segmentation: subtract static_env from live_fg to split touching same-color blocks!
    if static_env is not None and np.any(static_env) and rt.last_fg is not None and rt.last_proc is not None:
        _, seg_blobs = extract_blobs(
            rt.last_proc, rt.last_fg, self_rgb=rt.self_rgb,
            self_hint=rt.self_pos, min_area=max(45, int(0.38 * area_ref)),
            subtract_mask=static_env,
        )
        b_seg = _find_blob_match(rt, pos_hint, rgb_ref, area_ref, gate=gate + 4.0, blobs=seg_blobs)
        if b_seg is not None:
            return b_seg
    return b


def _wait_if_occluded_btopo(rt: AgentRuntime, pos_hint: np.ndarray, rgb_ref: np.ndarray,
                            area_ref: float, static_env: np.ndarray | None,
                            max_wait: int = 24, gate: float = 24.0) -> dict | None:
    for _ in range(max_wait):
        b = _find_blob_with_btopo(rt, pos_hint, rgb_ref, area_ref, static_env, gate=gate)
        if b is not None:
            return b
        if rt.last_occluder is None:
            return None
        if not rt.act(np.zeros(2)):
            return None
    return _find_blob_with_btopo(rt, pos_hint, rgb_ref, area_ref, static_env, gate=gate)


def confirm_persistent_candidate(rt: AgentRuntime, cand: dict) -> tuple[bool, dict | None]:
    """L0 h2 2-frame persistence filter: reject 1-frame curtain-edge/noise transients."""
    if rt.last_occluder_halo is not None and np.any(cand["mask"] & rt.last_occluder_halo):
        return False, None
    c_pos = cand["centroid"]
    c_rgb = cand["rgb"]
    c_area = float(cand["area"])

    def _matches_in(blobs_list: list[dict]) -> dict | None:
        for b in blobs_list:
            if float(np.linalg.norm(b["centroid"] - c_pos)) <= 3.6:
                ar = float(b["area"]) / max(c_area, 1.0)
                if 0.76 <= ar <= 1.32 and float(np.linalg.norm(b["rgb"] - c_rgb)) < 38.0:
                    return b
        return None

    if (not rt.prev_had_occluder) and rt.prev_blobs and _matches_in(rt.prev_blobs) is not None:
        return True, cand
    # Execute a single 5-tick null-hold to verify 2-frame unoccluded persistence
    if not rt.act(np.zeros(2)):
        return False, None
    if rt.last_occluder is not None:
        return False, None
    b_now = _matches_in(rt.last_blobs)
    if b_now is None:
        return False, None
    if rt.last_occluder_halo is not None and np.any(b_now["mask"] & rt.last_occluder_halo):
        return False, None
    return True, b_now


def _ray_clearance(c_pos: np.ndarray, obj_mask: np.ndarray, p_dir: np.ndarray,
                   other_fg: np.ndarray, max_dist: float = 36.0) -> float:
    """Measure unobstructed forward clearance ahead of obj_mask along unit p_dir."""
    ys, xs = np.nonzero(obj_mask)
    if xs.size == 0:
        return 0.0
    d_hat = p_dir / max(float(np.linalg.norm(p_dir)), 1e-6)
    perp = np.array([-d_hat[1], d_hat[0]], dtype=np.float64)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    lead = float(np.max((pts - c_pos[None, :]) @ d_hat))
    for step in range(2, int(max_dist) + 1, 2):
        for off in (-3.0, 0.0, 3.0):
            pt = c_pos + (lead + float(step)) * d_hat + off * perp
            ix, iy = int(round(pt[0])), int(round(pt[1]))
            if ix < 4 or ix > RES - 5 or iy < 4 or iy > RES - 5:
                return float(step - 2)
            if other_fg[iy, ix]:
                return float(step - 2)
    return max_dist


def _build_physical_avoid(blobs: list[dict], rejected_ghosts: list[tuple[np.ndarray, np.ndarray]] | None = None,
                          exclude_pos: np.ndarray | None = None, exclude_r: float = 12.0,
                          occluder: np.ndarray | None = None) -> np.ndarray:
    m = np.zeros((RES, RES), dtype=bool)
    for b in blobs:
        if b["area"] > 620:
            continue
        if exclude_pos is not None and float(np.linalg.norm(b["centroid"] - exclude_pos)) < exclude_r:
            continue
        if rejected_ghosts:
            is_gh = False
            for gr, gp in rejected_ghosts:
                if float(np.linalg.norm(b["rgb"] - gr)) < 58.0 or float(np.linalg.norm(b["centroid"] - gp)) < 16.0:
                    is_gh = True
                    break
            if is_gh:
                continue
        m |= b["mask"]
    if occluder is not None:
        m &= ~occluder
    return m


def certify_slot_v3(rt: AgentRuntime, cand: dict, static_mask: np.ndarray,
                    topo: TopoSlotMemory, diag: dict,
                    prefer_dir: np.ndarray | None = None,
                    rejected_ghosts: list[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[str, dict | None]:
    """Unified zero-regime-branching CERTIFY with clear-extraction probe scoring,
    b_topo motion-difference segmentation, h2 velocity settling, and a3 nested doubling."""
    c_pos = cand["centroid"].copy()
    c_rgb = cand["rgb"].copy()
    c_area = float(cand["area"])
    m_init = cand["mask"].copy()
    xmin, xmax, ymin, ymax = cand["bbox"]
    n_walls = int(xmin < 16) + int(ymin < 16) + int(xmax > RES - 17) + int(ymax > RES - 17)
    near_any_wall = (n_walls >= 1)

    d_norm = c_pos - rt.self_pos
    d_norm = d_norm / max(float(np.linalg.norm(d_norm)), 1e-6)
    raw_dirs: list[np.ndarray] = []
    if prefer_dir is not None and float(np.linalg.norm(prefer_dir)) > 1e-3:
        pd0 = prefer_dir / float(np.linalg.norm(prefer_dir))
        raw_dirs.extend([pd0, -pd0])
    raw_dirs.extend([
        np.array([1.0, 0.0]), np.array([-1.0, 0.0]),
        np.array([0.0, 1.0]), np.array([0.0, -1.0]),
        d_norm, np.array([-d_norm[1], d_norm[0]]), np.array([d_norm[1], -d_norm[0]]),
    ])
    uniq_dirs: list[np.ndarray] = []
    for pd in raw_dirs:
        if all(float(np.dot(pd, u)) < 0.88 for u in uniq_dirs):
            uniq_dirs.append(pd)

    other_fg = _build_physical_avoid(rt.last_blobs, rejected_ghosts=rejected_ghosts,
                                     exclude_pos=c_pos, exclude_r=2.0, occluder=rt.last_occluder)
    other_fg &= ~m_init
    reach_g = _reachable_grid(rt.self_pos, other_fg | m_init, inflate_cells=2, wall_margin=2)

    scored_probes: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    pref_hat = (prefer_dir / max(float(np.linalg.norm(prefer_dir)), 1e-6)) if (prefer_dir is not None and float(np.linalg.norm(prefer_dir)) > 1e-3) else None
    for pd in uniq_dirs:
        clr = _ray_clearance(c_pos, m_init, pd, other_fg)
        fp = find_free_pocket_push(rt, m_init, c_pos, pd, other_fg, reach_grid=reach_g, stand_off=6.5)
        is_tang = False
        if fp is not None:
            p_stage, p_hit, pd_use = fp
            is_tang = (float(np.dot(pd_use, d_norm)) < 0.7)
        else:
            ys_m, xs_m = np.nonzero(m_init)
            pts_m = np.stack([xs_m.astype(np.float64), ys_m.astype(np.float64)], axis=1)
            back_ext = float(np.min((pts_m - c_pos[None, :]) @ pd))
            p_hit = c_pos + back_ext * pd
            p_stage = p_hit - 6.5 * pd
            if p_stage[0] < 4.5 or p_stage[0] > RES - 5.5 or p_stage[1] < 4.5 or p_stage[1] > RES - 5.5:
                continue
            gx = int(np.clip(p_stage[0] / CELL_PX, 0, GRID_N - 1))
            gy = int(np.clip(p_stage[1] / CELL_PX, 0, GRID_N - 1))
            if not reach_g[gy, gx]:
                continue
            pd_use = pd
        pref_bonus = 6.0 * max(0.0, float(np.dot(pd_use, pref_hat))) if pref_hat is not None else 0.0
        sc = 2.0 * min(clr, 30.0) + pref_bonus - 0.14 * float(np.linalg.norm(p_stage - rt.self_pos))
        scored_probes.append((sc, clr, p_stage, p_hit, pd_use, is_tang))

    scored_probes.sort(key=lambda x: x[0], reverse=True)
    if not scored_probes:
        # Guaranteed fallback direct probe so unreachable pocket never falsely returns STATIC
        fb_stage = np.clip(c_pos - (cand["radius"] + 3.5) * d_norm, 4.5, RES - 5.5)
        scored_probes.append((0.0, 10.0, fb_stage, c_pos.copy(), d_norm, False))
    if near_any_wall:
        ys_m, xs_m = np.nonzero(m_init)
        if xs_m.size > 20:
            if xmin < 16 or xmax > RES - 17:
                k_far = int(np.argmax(xs_m) if xmin < 16 else np.argmin(xs_m))
                p_far = np.array([float(xs_m[k_far]), float(ys_m[k_far])])
                t_d = np.array([0.0, -1.0 if c_pos[1] > 56.0 else 1.0])
            else:
                k_far = int(np.argmax(ys_m) if ymin < 16 else np.argmin(ys_m))
                p_far = np.array([float(xs_m[k_far]), float(ys_m[k_far])])
                t_d = np.array([-1.0 if c_pos[0] > 56.0 else 1.0, 0.0])
            ps_far = np.clip(p_far - 9.5 * t_d, 4.5, RES - 5.5)
            scored_probes.append((-5.0, 12.0, ps_far, p_far, t_d, True))

    max_exec = 3 if (n_walls >= 2) else 2
    moved_dir = None
    b_after = None
    exec_count = 0
    for _, clr, stage, hit_pt_init, p_dir, is_tang in scored_probes:
        if rt.port.remaining <= 130 or exec_count >= max_exec:
            break
        env_cur = topo.dormant_static_envelope(static_mask, c_pos, m_init, rt.last_fg)
        b0 = _wait_if_occluded_btopo(rt, c_pos, c_rgb, c_area, env_cur)
        if b0 is None:
            break
        c_pos = b0["centroid"].copy()
        if is_tang:
            diag["tangential_probes"] += 1
        avoid = _build_physical_avoid(rt.last_blobs, rejected_ghosts=rejected_ghosts, occluder=rt.last_occluder)
        reached = rt.navigate_agent(stage, avoid, max_steps=30, tol_px=3.0, speed=0.98)
        if not reached and float(np.linalg.norm(rt.self_pos - stage)) > 8.5:
            continue
        env_pre = topo.dormant_static_envelope(static_mask, c_pos, b0["mask"], rt.last_fg)
        b_pre = _wait_if_occluded_btopo(rt, c_pos, c_rgb, c_area, env_pre)
        if b_pre is None:
            continue
        exec_count += 1
        p_pre = b_pre["centroid"].copy()
        m_pre = b_pre["mask"].copy()
        hit_pt = hit_pt_init + (p_pre - cand["centroid"])
        for _ in range(6):
            if rt.port.remaining <= 0:
                break
            if float(np.linalg.norm(rt.self_pos - hit_pt)) <= 4.6:
                break
            rt.act(rt.action_for_delta(hit_pt - rt.self_pos, max_speed=0.90))
        for _ in range(7):
            if rt.port.remaining <= 0:
                break
            aim = hit_pt + 5.0 * p_dir
            rt.act(rt.action_for_delta(aim - rt.self_pos, max_speed=0.95))
            hit_pt = hit_pt + 1.6 * p_dir

        env_post = topo.dormant_static_envelope(static_mask, p_pre, m_pre, rt.last_fg)
        b1 = _wait_if_occluded_btopo(rt, p_pre, c_rgb, c_area, env_post, gate=36.0)
        vacated = float(np.sum(m_pre & ~rt.last_fg)) / max(float(np.sum(m_pre)), 1.0) if (rt.last_fg is not None and rt.last_occluder is None) else 0.0
        if b1 is None:
            continue
        disp = float(np.linalg.norm(b1["centroid"] - p_pre))
        inter = int(np.sum(m_pre & b1["mask"]))
        union = int(np.sum(m_pre | b1["mask"]))
        m_chg = 1.0 - float(inter / max(union, 1))
        if disp >= 1.8 or m_chg >= 0.18 or vacated >= 0.22:
            if np.any(env_post) and b1 is not None and float(np.sum(b1["mask"] & env_post)) == 0:
                diag["btopo_splits"] = diag.get("btopo_splits", 0) + (1 if vacated >= 0.22 else 0)
            moved_dir = p_dir
            b_after = b1
            break

    if moved_dir is None or b_after is None:
        env_end = topo.dormant_static_envelope(static_mask, c_pos, m_init, rt.last_fg)
        return "STATIC", _find_blob_with_btopo(rt, c_pos, c_rgb, c_area, env_end, gate=22.0)

    # Radial back-off AWAY from nearest b_after pixel (never rear-ends rotated arm!)
    b_cur = b_after
    for _ in range(3):
        if rt.port.remaining <= 0:
            break
        ys_a, xs_a = np.nonzero(b_cur["mask"])
        if xs_a.size > 0:
            pts_a = np.stack([xs_a.astype(np.float64), ys_a.astype(np.float64)], axis=1)
            diffs_a = rt.self_pos[None, :] - pts_a
            k_min = int(np.argmin(np.sum(diffs_a * diffs_a, axis=1)))
            away = diffs_a[k_min]
            an = float(np.linalg.norm(away))
            if an >= 7.5:
                break
            bdir = away / an if an > 1e-3 else -moved_dir
        else:
            bdir = -moved_dir
        rt.act(rt.action_for_delta(bdir * 5.0, max_speed=0.80))
        env_tmp = topo.dormant_static_envelope(static_mask, b_cur["centroid"], b_cur["mask"], rt.last_fg)
        b_nxt = _find_blob_with_btopo(rt, b_cur["centroid"], c_rgb, c_area, env_tmp, gate=24.0)
        if b_nxt is not None:
            b_cur = b_nxt

    # h2 velocity-settling check (<= 3 x 5t = 15t << 68t ghost onset!) so real bodies stop coasting!
    env_idle = topo.dormant_static_envelope(static_mask, b_cur["centroid"], b_cur["mask"], rt.last_fg)
    prev_idle_c = b_cur["centroid"].copy()
    b_idle0 = b_cur
    for _ in range(3):
        if rt.port.remaining <= 0:
            break
        rt.act(np.zeros(2), n_ticks=5)
        b_tmp = _wait_if_occluded_btopo(rt, prev_idle_c, c_rgb, c_area, env_idle)
        if b_tmp is not None:
            step_v = float(np.linalg.norm(b_tmp["centroid"] - prev_idle_c))
            prev_idle_c = b_tmp["centroid"].copy()
            b_idle0 = b_tmp
            if step_v < 0.35:
                break
    p_idle0 = b_idle0["centroid"].copy()

    tau_drift = max(1.85, 1.4 + 0.24 * rt.est_sigma)
    b_chk = b_idle0
    for inc in (13, 13, 26, 52):
        if rt.port.remaining <= 0:
            break
        rt.act(np.zeros(2), n_ticks=inc)
        b_chk = _wait_if_occluded_btopo(rt, p_idle0, c_rgb, c_area, env_idle)
        if b_chk is None:
            if rt.port.remaining > 0:
                diag["ghosts_rejected"] += 1
                return "GHOST", None
            return "STATIC", None
        drift = float(np.linalg.norm(b_chk["centroid"] - p_idle0))
        if drift > tau_drift:
            diag["ghosts_rejected"] += 1
            return "GHOST", b_chk
    return "MOVABLE", b_chk


class LimitSurfacePredictor:
    """L1/L2/L3 Online Ridge-RLS SE(2) Quasi-Static Ellipsoidal Limit-Surface Predictor P_LS.
    Initialized purely from visible mask gyration radius R_gyr (zero GT)."""

    def __init__(self, r_gyr_px: float):
        self.r_gyr = max(5.5, float(r_gyr_px))
        self.c2 = self.r_gyr * self.r_gyr
        # Decoupled scalar RLS gains with ridge prior (forgetting factor lam = 0.90)
        self.alpha_tr = 0.88
        self.P_tr = 0.35
        self.alpha_rot = 1.05
        self.P_rot = 0.45
        self.lam = 0.90
        self.n_updates = 0

    def predict_batch(self, rel_pts: np.ndarray, dirs: np.ndarray, strokes: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized SE(2) limit-surface prediction.
        rel_pts: (M, 2), dirs: (M, 2) unit vectors, strokes: (M,) -> (dp (M,2), dth (M,), tau (M,))."""
        tau = rel_pts[:, 0] * dirs[:, 1] - rel_pts[:, 1] * dirs[:, 0]
        denom = 1.0 + (tau * tau) / self.c2
        dp = (self.alpha_tr * strokes / denom)[:, None] * dirs
        dth = self.alpha_rot * strokes * tau / (self.c2 + tau * tau)
        return dp, dth, tau

    def update(self, rel_pt: np.ndarray, d_hat: np.ndarray, stroke: float,
               obs_dp: np.ndarray, obs_dth: float):
        if stroke < 1.2 or stroke > 26.0:
            return
        # Never poison RLS gains from missed-contact / air-push steps!
        if float(np.linalg.norm(obs_dp)) < 0.45 and abs(obs_dth) < 0.04:
            return
        tau = float(rel_pt[0] * d_hat[1] - rel_pt[1] * d_hat[0])
        denom = 1.0 + (tau * tau) / self.c2
        phi_tr = stroke / denom
        y_tr = float(np.dot(obs_dp, d_hat))
        if phi_tr > 0.7 and 0.25 * phi_tr < y_tr < 2.0 * phi_tr:
            k_tr = (self.P_tr * phi_tr) / (self.lam + phi_tr * self.P_tr * phi_tr)
            self.alpha_tr = float(np.clip(self.alpha_tr + k_tr * (y_tr - self.alpha_tr * phi_tr), 0.55, 1.45))
            self.P_tr = float(np.clip((1.0 - k_tr * phi_tr) * self.P_tr / self.lam, 0.02, 1.0))
        phi_rot = stroke * tau / (self.c2 + tau * tau)
        if abs(phi_rot) > 0.045 and abs(obs_dth) < 2.4 and (obs_dth * phi_rot > 0.0):
            k_rot = (self.P_rot * phi_rot) / (self.lam + phi_rot * self.P_rot * phi_rot)
            self.alpha_rot = float(np.clip(self.alpha_rot + k_rot * (obs_dth - self.alpha_rot * phi_rot), 0.50, 1.65))
            self.P_rot = float(np.clip((1.0 - k_rot * phi_rot) * self.P_rot / self.lam, 0.02, 1.2))
        self.n_updates += 1


def extract_boundary_contacts(obj_mask: np.ndarray, c: np.ndarray,
                              n_samples: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract N=32 evenly spaced perimeter contacts, inward unit normals & local flatness."""
    if not np.any(obj_mask):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))
    eroded = np.zeros_like(obj_mask)
    eroded[1:-1, 1:-1] = (
        obj_mask[1:-1, 1:-1]
        & obj_mask[:-2, 1:-1] & obj_mask[2:, 1:-1]
        & obj_mask[1:-1, :-2] & obj_mask[1:-1, 2:]
    )
    bmask = obj_mask & ~eroded
    ys, xs = np.nonzero(bmask)
    if xs.size < 8:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))

    f = obj_mask.astype(np.float32)
    for _ in range(2):
        p = np.pad(f, 1, mode="edge")
        f = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    p = np.pad(f, 1, mode="edge")
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]

    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    n_in = np.stack([gx[ys, xs].astype(np.float64), gy[ys, xs].astype(np.float64)], axis=1)
    norms = np.linalg.norm(n_in, axis=1)
    bad = norms < 1e-4
    if np.any(bad):
        fb = c[None, :] - pts[bad]
        fbn = np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-6)
        n_in[bad] = fb / fbn
        norms[bad] = 1.0
    n_in /= norms[:, None]

    # Local normal coherence (flat face ~= 1.0, sharp corner ~= 0.5)
    diff_all = pts[:, None, :] - pts[None, :, :]
    d2_all = diff_all[:, :, 0] ** 2 + diff_all[:, :, 1] ** 2
    nbr = d2_all <= 9.0  # within 3 px
    dots = n_in @ n_in.T
    flat = np.sum(dots * nbr, axis=1) / np.maximum(np.sum(nbr, axis=1), 1.0)

    m = pts.shape[0]
    k_sel = min(n_samples, m)
    sel = np.empty(k_sel, dtype=np.int32)
    sel[0] = int(np.argmax(np.sum((pts - c[None, :]) ** 2, axis=1)))
    min_d2 = np.sum((pts - pts[sel[0]][None, :]) ** 2, axis=1)
    for i in range(1, k_sel):
        nxt = int(np.argmax(min_d2))
        sel[i] = nxt
        d2 = np.sum((pts - pts[nxt][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return pts[sel], n_in[sel], flat[sel]


def _se2_error(pos: np.ndarray, ang: float, goal_c: np.ndarray, r_gyr: float, w_th: float = 1.15) -> float:
    dp = pos - goal_c
    return float(math.sqrt(float(dp[0] * dp[0] + dp[1] * dp[1]) + (w_th * r_gyr * ang) ** 2))


def _check_contact_feasible(p_hit: np.ndarray, d_hat: np.ndarray, stand_off: float,
                            obj_mask: np.ndarray, obs_mask: np.ndarray | None,
                            reach_grid: np.ndarray) -> tuple[bool, np.ndarray]:
    """Verify agent disk can stage at p_stage and approach p_hit cleanly without snagging."""
    p_stage = p_hit - stand_off * d_hat
    if p_stage[0] < 4.5 or p_stage[0] > RES - 5.5 or p_stage[1] < 4.5 or p_stage[1] > RES - 5.5:
        return False, p_stage
    gx = int(np.clip(p_stage[0] / CELL_PX, 0, GRID_N - 1))
    gy = int(np.clip(p_stage[1] / CELL_PX, 0, GRID_N - 1))
    if not reach_grid[gy, gx]:
        return False, p_stage
    ix, iy = int(round(p_stage[0])), int(round(p_stage[1]))
    if np.any(obj_mask[max(0, iy - 3):min(RES, iy + 4), max(0, ix - 3):min(RES, ix + 4)]):
        return False, p_stage
    if obs_mask is not None and np.any(obs_mask[max(0, iy - 4):min(RES, iy + 5), max(0, ix - 4):min(RES, ix + 5)]):
        return False, p_stage
    # Mid-approach clearance check (4.6 px behind p_hit) to prevent colliding with concave arm
    p_mid = p_hit - 4.6 * d_hat
    mx, my = int(round(p_mid[0])), int(round(p_mid[1]))
    if mx < 3 or mx > RES - 4 or my < 3 or my > RES - 4:
        return False, p_stage
    if np.any(obj_mask[max(0, my - 2):min(RES, my + 3), max(0, mx - 2):min(RES, mx + 3)]):
        return False, p_stage
    if obs_mask is not None and np.any(obs_mask[max(0, my - 3):min(RES, my + 4), max(0, mx - 3):min(RES, mx + 4)]):
        return False, p_stage
    return True, p_stage


def select_cem_contact(rt: AgentRuntime, obj_mask: np.ndarray, c: np.ndarray, ang_err: float,
                       goal_c: np.ndarray, obs_mask: np.ndarray | None,
                       pls: LimitSurfacePredictor,
                       reach_grid: np.ndarray | None = None) -> dict | None:
    """L1+L2+L3 Vectorized 2-Stage Boundary-Contact Limit-Surface CEM."""
    pts, normals, flat = extract_boundary_contacts(obj_mask, c, n_samples=32)
    if pts.shape[0] < 4:
        return None
    if reach_grid is None:
        avoid = obj_mask if obs_mask is None else (obj_mask | obs_mask)
        reach_grid = _reachable_grid(rt.self_pos, avoid, inflate_cells=3, wall_margin=2)

    dist_g = float(np.linalg.norm(goal_c - c))
    r_gyr = pls.r_gyr
    w_th = 1.15
    e_cur = _se2_error(c, ang_err, goal_c, r_gyr, w_th)
    stand_off = 8.4

    cone_angles = (0.0, 0.28, -0.28)
    cand_p: list[np.ndarray] = []
    cand_d: list[np.ndarray] = []
    cand_st: list[np.ndarray] = []
    cand_fl: list[float] = []
    for i in range(pts.shape[0]):
        p = pts[i]
        n0 = normals[i]
        fl = float(flat[i])
        for phi in cone_angles:
            d = n0 if phi == 0.0 else (rot2(phi) @ n0)
            ok, st = _check_contact_feasible(p, d, stand_off, obj_mask, obs_mask, reach_grid)
            if ok:
                cand_p.append(p)
                cand_d.append(d)
                cand_st.append(st)
                cand_fl.append(fl)
    if not cand_p:
        stand_off = 7.0
        reach_grid = _reachable_grid(rt.self_pos, obj_mask if obs_mask is None else (obj_mask | obs_mask), inflate_cells=2, wall_margin=2)
        for i in range(pts.shape[0]):
            p, n0, fl = pts[i], normals[i], float(flat[i])
            ok, st = _check_contact_feasible(p, n0, stand_off, obj_mask, obs_mask, reach_grid)
            if ok:
                cand_p.append(p)
                cand_d.append(n0)
                cand_st.append(st)
                cand_fl.append(fl)
    if not cand_p:
        return None

    P_arr = np.asarray(cand_p, dtype=np.float64)
    D_arr = np.asarray(cand_d, dtype=np.float64)
    ST_arr = np.asarray(cand_st, dtype=np.float64)
    FL_arr = np.asarray(cand_fl, dtype=np.float64)
    n_c = P_arr.shape[0]

    if abs(ang_err) > 0.70:
        # Cap rotation strokes near goal so arc sweeps turn in-place without launching into walls!
        strokes_base = np.array([3.5, 6.5, 10.5, 13.5], dtype=np.float64) if dist_g < 8.5 else np.array([4.0, 8.5, 14.0, 19.0], dtype=np.float64)
    elif dist_g < 4.5 and abs(ang_err) < 0.32:
        strokes_base = np.array([1.4, 2.4, 3.8, 5.5], dtype=np.float64)
    else:
        strokes_base = np.array([2.5, 5.5, 9.5, 14.0], dtype=np.float64)

    obs_dil_g = _dilate_grid(_downsample_mask(obs_mask), 5) if (obs_mask is not None and np.any(obs_mask)) else None
    g_wall_m = min(10.5, goal_c[0] - 2.0, RES - 3.0 - goal_c[0], goal_c[1] - 2.0, RES - 3.0 - goal_c[1])

    def _score_batch(p_b: np.ndarray, d_b: np.ndarray, st_b: np.ndarray,
                     s_b: np.ndarray, fl_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rel = p_b - c[None, :]
        dp, dth, tau = pls.predict_batch(rel, d_b, s_b)
        c_new = c[None, :] + dp
        th_new = np.arctan2(np.sin(ang_err + dth), np.cos(ang_err + dth))
        ep_new = np.linalg.norm(c_new - goal_c[None, :], axis=1)
        e_new = np.sqrt(ep_new * ep_new + (w_th * r_gyr * th_new) ** 2)
        gain = e_cur - e_new

        to_p = p_b - rt.self_pos[None, :]
        d_self_p = np.linalg.norm(to_p, axis=1)
        d_self_st = np.linalg.norm(st_b - rt.self_pos[None, :], axis=1)
        in_cone = (d_self_p <= 9.0) & ((np.sum(to_p * d_b, axis=1) / np.maximum(d_self_p, 1e-6)) > 0.76)
        t_orb = np.where(in_cone, d_self_st / 5.0, (d_self_st + 12.0) / 3.5)
        t_push = np.maximum(1.0, s_b / 2.2)
        flat_mult = np.where(np.abs(tau) < 3.0, 0.80 + 0.25 * fl_b, 0.92 + 0.08 * fl_b)
        sc = np.where(gain > 0.0, (gain * flat_mult) / (t_orb + t_push + 1.4), gain / 4.0)

        w_bad = (c_new[:, 0] < g_wall_m) | (c_new[:, 0] > RES - 1.0 - g_wall_m) | (c_new[:, 1] < g_wall_m) | (c_new[:, 1] > RES - 1.0 - g_wall_m)
        sc = np.where(w_bad, sc - 3.0, sc)
        # Penalize pushing target far away from goal (prevents launching into walls/corners!)
        sc = np.where(ep_new > max(dist_g + 4.5, 11.5), sc - 1.5, sc)
        if obs_dil_g is not None:
            cx_g = np.clip((c_new[:, 0] / CELL_PX).astype(np.int32), 0, GRID_N - 1)
            cy_g = np.clip((c_new[:, 1] / CELL_PX).astype(np.int32), 0, GRID_N - 1)
            sc = np.where(obs_dil_g[cy_g, cx_g], sc - 4.0, sc)
        if abs(ang_err) < 0.14 and dist_g < 5.0:
            sc -= 0.025 * np.abs(tau) / r_gyr
        return sc, dp, dth, tau

    n_s = strokes_base.shape[0]
    P_rep = np.repeat(P_arr, n_s, axis=0)
    D_rep = np.repeat(D_arr, n_s, axis=0)
    ST_rep = np.repeat(ST_arr, n_s, axis=0)
    FL_rep = np.repeat(FL_arr, n_s, axis=0)
    S_rep = np.tile(strokes_base, n_c)
    sc1, dp1, dth1, tau1 = _score_batch(P_rep, D_rep, ST_rep, S_rep, FL_rep)

    k_el = min(6, sc1.shape[0])
    elites = np.argpartition(sc1, -k_el)[-k_el:]
    ref_p, ref_d, ref_st, ref_s, ref_fl = [], [], [], [], []
    for idx in elites:
        p0, d0, s0, fl0 = P_rep[idx], D_rep[idx], float(S_rep[idx]), float(FL_rep[idx])
        for dphi in (-0.16, -0.08, 0.0, 0.08, 0.16):
            dn = d0 if dphi == 0.0 else (rot2(dphi) @ d0)
            ok, stn = _check_contact_feasible(p0, dn, stand_off, obj_mask, obs_mask, reach_grid)
            if not ok:
                continue
            for mult in (0.75, 1.0, 1.30):
                ref_p.append(p0)
                ref_d.append(dn)
                ref_st.append(stn)
                ref_s.append(max(1.2, min(24.0, s0 * mult)))
                ref_fl.append(fl0)
    if ref_p:
        P2 = np.asarray(ref_p, dtype=np.float64)
        D2 = np.asarray(ref_d, dtype=np.float64)
        ST2 = np.asarray(ref_st, dtype=np.float64)
        S2 = np.asarray(ref_s, dtype=np.float64)
        FL2 = np.asarray(ref_fl, dtype=np.float64)
        sc2, dp2, dth2, tau2 = _score_batch(P2, D2, ST2, S2, FL2)
        bi = int(np.argmax(sc2))
        if sc2[bi] > float(np.max(sc1)):
            return {
                "p_stage": ST2[bi], "p_hit": P2[bi], "d_hat": D2[bi],
                "stroke": float(S2[bi]), "pred_dp": dp2[bi],
                "pred_dth": float(dth2[bi]), "tau": float(tau2[bi]), "score": float(sc2[bi]),
            }
    bi = int(np.argmax(sc1))
    return {
        "p_stage": ST_rep[bi], "p_hit": P_rep[bi], "d_hat": D_rep[bi],
        "stroke": float(S_rep[bi]), "pred_dp": dp1[bi],
        "pred_dth": float(dth1[bi]), "tau": float(tau1[bi]), "score": float(sc1[bi]),
    }


def execute_cem_push(rt: AgentRuntime, target_tr: KalmanObjectTracker, goal_c: np.ndarray,
                     obs_mask: np.ndarray, cem: dict, pls: LimitSurfacePredictor,
                     iou_stop: float, diag: dict) -> bool:
    """Closed-loop L2/L3 execution with safe orbiting, zero-impulse contact & RLS update."""
    p_stage = cem["p_stage"]
    p_hit = cem["p_hit"].copy()
    d_cur = cem["d_hat"].copy()
    stroke = float(cem["stroke"])
    pred_dth = float(cem["pred_dth"])
    tau_init = float(cem["tau"])
    r_gyr = pls.r_gyr
    tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
    avoid = obs_mask | tgt_m

    c_start = target_tr.pos.copy()
    ang_start = float(target_tr.last_angle)
    e_start = _se2_error(c_start, ang_start, goal_c, r_gyr)
    in_l3 = (e_start < 4.5)

    # Fast-path: skip full orbit if agent is already tightly aligned in rear approach cone
    to_hit = p_hit - rt.self_pos
    d_hit = float(np.linalg.norm(to_hit))
    align_cone = float(np.dot(to_hit, d_cur)) / max(d_hit, 1e-6)
    direct_ok = (
        d_hit <= 8.5 and align_cone > 0.78
        and not _seg_hits_mask(rt.self_pos, p_hit - 3.6 * d_cur, avoid, pad=2)
    )
    t_start = rt.port.ticks
    if not direct_ok:
        # Match safe_inflate=3 to select_cem_contact reach_grid + gentle arrival prevents T-block clipping!
        orb_spd = 0.78 if in_l3 else 0.92
        reached = rt.navigate_agent(p_stage, avoid, max_steps=26, tol_px=2.4, speed=orb_spd, safe_inflate=3, gentle_end=True)
        if rt.port.remaining <= 0 or target_tr.occluded:
            return rt.port.ticks > t_start
        # Abort push if stage unreachable or block shifted during orbit (never drive from wrong side!)
        if (not reached and float(np.linalg.norm(rt.self_pos - p_stage)) > 4.2) or float(np.linalg.norm(target_tr.pos - c_start)) > 2.0:
            return True

    c_pre = target_tr.pos.copy()
    ang_pre = float(target_tr.last_angle)
    r_rel = p_hit - c_start
    d_init = d_cur.copy()

    # Step 1: Zero-impulse gentle contact closing (slow in L3 so 4:1 mass ratio never kicks block!)
    close_spd = 0.24 if in_l3 else (0.38 if e_start < 8.0 else 0.58)
    for _ in range(8):
        if rt.port.remaining <= 0 or target_tr.occluded:
            break
        p_now = target_tr.pos + r_rel
        if float(np.linalg.norm(rt.self_pos - p_now)) <= 4.1:
            break
        if float(np.linalg.norm(target_tr.pos - c_pre)) > 0.35 or abs(wrap_angle(float(target_tr.last_angle) - ang_pre)) > 0.03:
            break
        rt.act(rt.action_for_delta(p_now - rt.self_pos, max_speed=close_spd))

    if rt.port.remaining <= 0 or target_tr.occluded:
        return rt.port.ticks > t_start

    c_push0 = target_tr.pos.copy()
    ang_push0 = float(target_tr.last_angle)
    dist_push0 = float(np.linalg.norm(goal_c - c_push0))
    dist_prev = dist_push0
    ang_step_prev = ang_push0
    e_best = _se2_error(c_push0, ang_push0, goal_c, r_gyr)
    is_rot_push = (abs(pred_dth) > 0.22 and abs(ang_push0) > 0.35)
    is_trans_push = (abs(tau_init) < 2.8 and abs(ang_push0) < 0.28)
    max_steps = int(np.clip(round(stroke / (0.85 if in_l3 else 1.45)) + (4 if is_rot_push else 2), 1, 18))
    s_acc = 0.0
    bad_streak = 0
    diag["cem_pushes"] = diag.get("cem_pushes", 0) + 1

    for step_k in range(max_steps):
        if rt.port.remaining <= 0 or target_tr.occluded:
            break
        c_now = target_tr.pos
        ang_now = float(target_tr.last_angle)
        dist_now = float(np.linalg.norm(goal_c - c_now))
        if target_tr.last_live_iou >= iou_stop and dist_now < 2.2 and abs(ang_now) < 0.10:
            break
        # Hard distance-divergence guard: NEVER hurl Target_A past Goal into a far wall/blocker!
        if dist_now > max(dist_push0 + 5.2, 13.0) and dist_now > dist_prev + 0.2:
            break
        dist_prev = dist_now
        # Arc-following rotation update
        d_ang_step = wrap_angle(ang_now - ang_step_prev)
        if is_rot_push and abs(d_ang_step) < 0.8:
            R_inc = rot2(d_ang_step)
            r_rel = R_inc @ r_rel
            d_cur = R_inc @ d_cur
        ang_step_prev = ang_now

        e_now = _se2_error(c_now, ang_now, goal_c, r_gyr)
        if e_now < e_best:
            e_best = e_now
            bad_streak = 0
        else:
            # Strict 1-step overshoot guard in L3 precision zone!
            tol_ov = 0.14 if e_best < 4.0 else 0.38
            if e_now > e_best + tol_ov:
                bad_streak += 1
                if (e_best < 4.0) or bad_streak >= 2:
                    break
        # Universal angle zero-crossing guard (prevents +5 -> -5 deg ping-pong!)
        if abs(ang_push0) > 0.06 and abs(pred_dth) > 0.04:
            if (ang_now * ang_push0 < -0.025) and (pred_dth * ang_push0 < 0.0):
                break
        # Abort pure-translation push if parasitic spin blows up!
        if is_trans_push and abs(ang_now) > max(0.32, abs(ang_push0) + 0.22):
            break
        if s_acc >= stroke + 0.6:
            break

        s_rem = max(0.4, stroke - s_acc)
        if is_rot_push and abs(ang_now) > 0.50:
            spd = 0.72
            ahead = 4.2
        elif e_now > 4.5:
            spd = min(0.60, max(0.24, s_rem / 6.5))
            ahead = min(4.0, max(1.6, s_rem))
        else:
            # L3 precision damped micro-nudge: tiny proportional speed -> zero overshoot!
            spd = float(np.clip(0.09 + 0.055 * min(e_now, s_rem + 1.0), 0.10, 0.28))
            ahead = min(2.4, max(0.7, 0.75 * s_rem))

        p_contact = c_now + r_rel
        aim = p_contact + ahead * d_cur
        self_before = rt.self_pos.copy()
        rt.act(rt.action_for_delta(aim - rt.self_pos, max_speed=spd))
        step_proj = max(0.0, float(np.dot(rt.self_pos - self_before, d_cur)))
        s_acc += step_proj

    if not target_tr.occluded and s_acc >= 1.0:
        obs_dp = target_tr.pos - c_push0
        obs_dth = wrap_angle(float(target_tr.last_angle) - ang_push0)
        pls.update(p_hit - c_start, d_init, s_acc, obs_dp, obs_dth)
        diag["rls_updates"] = pls.n_updates

    # h2 2-frame settling ONLY when close enough to verify goal lock (zero mid-range overhead!)
    if (not target_tr.occluded
            and float(np.linalg.norm(target_tr.pos - goal_c)) < 2.6
            and abs(target_tr.last_angle) < 0.15):
        for _ in range(2):
            if rt.port.remaining <= 0 or target_tr.occluded:
                break
            if float(np.linalg.norm(target_tr.vel)) <= 0.26 and target_tr.last_mask_chg <= 0.03:
                break
            rt.act(np.zeros(2))
            diag["h2_settle_frames"] = diag.get("h2_settle_frames", 0) + 1

    if rt.port.ticks == t_start:
        rt.act(np.zeros(2))
    return True


def _carrot_waypoint(pos: np.ndarray, wps: list[np.ndarray] | None,
                     obs_mask: np.ndarray, goal_c: np.ndarray) -> np.ndarray:
    """Pure-pursuit lookahead carrot: pick farthest collision-free waypoint within 20 px."""
    if not wps:
        return goal_c
    while len(wps) > 1 and float(np.linalg.norm(pos - wps[0])) < 6.5:
        wps.pop(0)
    chosen = wps[0]
    for w in wps[:4]:
        if float(np.linalg.norm(w - pos)) > 21.0:
            break
        if not _seg_hits_mask(pos, w, obs_mask, pad=6):
            chosen = w
        else:
            break
    return chosen


def run_p2_occam_v3_meta_tower(port: StrictRGBGoalPort) -> dict:
    """OCCAM-v3 Meta-Tower: unified zero-pretraining, zero-regime-branching RGB planner.
    Combines L0 (h2 2-frame persistence + curtain area-jump filter), b_topo (pre-contact
    slot identity memory + clear-extraction CERTIFY + a3 doubling), and L1/L2/L3
    (boundary-contact limit-surface CEM + arc-following + precision contact-Jacobian)."""
    rt = AgentRuntime(port, use_innovate=True, v3_mode=True)
    rt.bind_self()
    diag = {
        "certified_ghost": False,
        "certified_any": False,
        "tangential_probes": 0,
        "ghosts_rejected": 0,
        "static_certified": 0,
        "blocker_cleared": False,
        "occluded_push_frames": 0,
        "l0_transients_rejected": 0,
        "btopo_splits": 0,
        "cem_pushes": 0,
        "rls_updates": 0,
        "h2_settle_frames": 0,
    }

    goal_c = rt.gsig.centroid
    static_mask = np.zeros((RES, RES), dtype=bool)
    topo = TopoSlotMemory()
    topo.observe_precontact(rt.last_blobs, rt.last_occluder_halo)
    pls = LimitSurfacePredictor(rt.gsig.gyr_px)
    rejected_ghosts: list[tuple[np.ndarray, np.ndarray]] = []
    target_tr: KalmanObjectTracker | None = None
    blocker_tr: KalmanObjectTracker | None = None

    def _is_known_blob(b: dict) -> bool:
        if rt.last_occluder_halo is not None and np.any(b["mask"] & rt.last_occluder_halo):
            return True
        if target_tr is not None and float(np.linalg.norm(b["centroid"] - target_tr.pos)) < 14.0:
            return True
        if blocker_tr is not None and float(np.linalg.norm(b["centroid"] - blocker_tr.pos)) < 14.0:
            return True
        if np.any(static_mask & b["mask"]):
            # Allow b_topo if blob is much larger than static overlap (touching movable block)
            ov = int(np.sum(static_mask & b["mask"]))
            if ov >= 0.55 * b["area"] or (b["area"] - ov) < 55:
                return True
        for gr, gp in rejected_ghosts:
            if float(np.linalg.norm(b["rgb"] - gr)) < 58.0:
                return True
            if (float(np.linalg.norm(b["centroid"] - gp)) < 26.0
                    and float(np.linalg.norm(b["rgb"] - rt.gsig.rgb)) > 48.0):
                return True
        return False

    def _is_goal_match(b: dict) -> bool:
        cd = float(np.linalg.norm(b["rgb"] - rt.gsig.rgb))
        ar = b["area"] / max(rt.gsig.area, 1.0)
        _, s_iou, _ = rt.gsig.match_pose(b["mask"], b["centroid"][0], b["centroid"][1])
        return (cd < 48.0) and (0.55 <= ar <= 1.55) and (s_iou >= 0.45)

    # Phase 2: Causal CERTIFY (EXACT nearest-to-agent order — zero goal-color skipping!)
    for _pass in range(10):
        if target_tr is not None or port.remaining <= 120:
            break
        while rt.last_occluder is not None and port.remaining > 120:
            rt.act(np.zeros(2))
        topo.observe_precontact(rt.last_blobs, rt.last_occluder_halo)
        cands = [b for b in rt.last_blobs if 65 <= b["area"] <= 560 and not _is_known_blob(b)]
        if not cands:
            rt.act(np.zeros(2))
            continue
        cands.sort(key=lambda b: float(np.linalg.norm(b["centroid"] - rt.self_pos)))
        ok_p, cand = confirm_persistent_candidate(rt, cands[0])
        if not ok_p or cand is None:
            diag["l0_transients_rejected"] += 1
            continue
        label, b_fin = certify_slot_v3(rt, cand, static_mask, topo, diag, rejected_ghosts=rejected_ghosts)
        if label == "STATIC":
            m_st = b_fin["mask"] if b_fin is not None else cand["mask"]
            static_mask |= m_st
            rt.static_subtract_mask = static_mask
            topo.mark_status(cand["centroid"], m_st, "STATIC")
            diag["static_certified"] += 1
        elif label == "GHOST":
            rejected_ghosts.append((cand["rgb"].copy(), cand["centroid"].copy()))
            topo.mark_status(cand["centroid"], cand["mask"], "GHOST")
        elif label == "MOVABLE" and b_fin is not None:
            topo.mark_status(cand["centroid"], cand["mask"], "MOVABLE")
            tr = KalmanObjectTracker(b_fin["centroid"], b_fin["area"], b_fin["rgb"], b_fin["radius"])
            tr.last_mask = b_fin["mask"]
            if _is_goal_match(b_fin):
                tr.is_target = True
                target_tr = tr
                rt.trackers.append(tr)
                diag["certified_any"] = True
            else:
                tr.is_target = False
                blocker_tr = tr
                rt.trackers.append(tr)

    if target_tr is None:
        return diag

    # Phase 2b: Inspect any persistent uncertified blobs obstructing Target_A -> Goal
    for _ in range(5):
        if port.remaining <= 160:
            break
        while rt.last_occluder is not None and port.remaining > 160:
            rt.act(np.zeros(2))
        topo.observe_precontact(rt.last_blobs, rt.last_occluder_halo)
        unknowns = [b for b in rt.last_blobs if 95 <= b["area"] <= 560 and not _is_known_blob(b)]
        if not unknowns:
            break
        unk_mask = np.zeros((RES, RES), dtype=bool)
        for b in unknowns:
            unk_mask |= b["mask"]
        if blocker_tr is not None:
            if bfs_plan_path(target_tr.pos, goal_c, static_mask | unk_mask, inflate_cells=6, wall_margin=4) is not None:
                static_mask |= unk_mask
                rt.static_subtract_mask = static_mask
                break
        all_obs = static_mask | unk_mask
        if blocker_tr is not None and blocker_tr.last_mask is not None:
            all_obs |= blocker_tr.last_mask
        detour_path = bfs_plan_path(target_tr.pos, goal_c, all_obs, inflate_cells=6, wall_margin=4)
        corridor_hits = [b for b in unknowns if _seg_hits_mask(target_tr.pos, goal_c, b["mask"], pad=7)]
        if detour_path is not None and not corridor_hits:
            for b in unknowns:
                static_mask |= b["mask"]
                topo.mark_status(b["centroid"], b["mask"], "STATIC")
            rt.static_subtract_mask = static_mask
            break
        pool = corridor_hits if corridor_hits else unknowns
        pool.sort(key=lambda b: float(np.linalg.norm(b["centroid"] - 0.5 * (target_tr.pos + goal_c))))
        ok_p, cand = confirm_persistent_candidate(rt, pool[0])
        if not ok_p or cand is None:
            diag["l0_transients_rejected"] += 1
            continue
        corr_dir = goal_c - target_tr.pos
        label, b_fin = certify_slot_v3(rt, cand, static_mask, topo, diag, prefer_dir=corr_dir, rejected_ghosts=rejected_ghosts)
        if label == "STATIC":
            m_st = b_fin["mask"] if b_fin is not None else cand["mask"]
            static_mask |= m_st
            rt.static_subtract_mask = static_mask
            topo.mark_status(cand["centroid"], m_st, "STATIC")
            diag["static_certified"] += 1
        elif label == "GHOST":
            rejected_ghosts.append((cand["rgb"].copy(), cand["centroid"].copy()))
            topo.mark_status(cand["centroid"], cand["mask"], "GHOST")
        elif label == "MOVABLE" and b_fin is not None:
            topo.mark_status(cand["centroid"], cand["mask"], "MOVABLE")
            tr = KalmanObjectTracker(b_fin["centroid"], b_fin["area"], b_fin["rgb"], b_fin["radius"])
            tr.last_mask = b_fin["mask"]
            tr.is_target = False
            blocker_tr = tr
            rt.trackers.append(tr)
            for b in unknowns:
                if float(np.linalg.norm(b["centroid"] - b_fin["centroid"])) > 14.0:
                    static_mask |= b["mask"]
                    topo.mark_status(b["centroid"], b["mask"], "STATIC")
            rt.static_subtract_mask = static_mask
            break

    # Phase 3: Clear movable Blocker_B cleanly out of doorway into open parking bay
    if blocker_tr is not None:
        blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
        need_clear = (
            bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=8, wall_margin=4) is None
            or _seg_hits_mask(target_tr.pos, goal_c, blk_m, pad=9)
        )
        if need_clear:
            tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
            p_park = find_blocker_parking(blocker_tr.pos, target_tr.pos, goal_c, static_mask, tgt_m)
            prev_b_pos = blocker_tr.pos.copy()
            b_stall = 0
            p3_t0 = port.ticks
            last_prog_pos = blocker_tr.pos.copy()
            last_prog_t = port.ticks
            for step_c in range(110):
                if port.remaining <= 350 or (port.ticks - p3_t0) >= 720:
                    break
                if (port.ticks - last_prog_t) >= 260 and float(np.linalg.norm(blocker_tr.pos - last_prog_pos)) < 2.5:
                    break
                if float(np.linalg.norm(blocker_tr.pos - last_prog_pos)) >= 3.0:
                    last_prog_pos = blocker_tr.pos.copy()
                    last_prog_t = port.ticks
                blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
                tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
                if step_c % 3 == 0:
                    clear_path = bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=8, wall_margin=4)
                    if (clear_path is not None
                            and float(np.linalg.norm(blocker_tr.pos - goal_c)) > 24.0
                            and not _seg_hits_mask(target_tr.pos, goal_c, blk_m, pad=10)):
                        diag["blocker_cleared"] = True
                        break
                if float(np.linalg.norm(blocker_tr.pos - p_park)) < 5.5:
                    diag["blocker_cleared"] = True
                    break
                b_obs = static_mask | tgt_m
                b_wps = bfs_plan_path(blocker_tr.pos, p_park, b_obs, inflate_cells=6, wall_margin=4)
                if b_wps is None:
                    b_wps = bfs_plan_path(blocker_tr.pos, p_park, b_obs, inflate_cells=5, wall_margin=4)
                if b_wps is None:
                    b_wps = bfs_plan_path(blocker_tr.pos, p_park, b_obs, inflate_cells=4, wall_margin=4)
                b_wp = _carrot_waypoint(blocker_tr.pos, b_wps, b_obs, p_park)
                bd_vec = b_wp - blocker_tr.pos
                bd_hat = bd_vec / max(float(np.linalg.norm(bd_vec)), 1e-6)
                b_stage_chk = blocker_tr.pos - (blocker_tr.radius_px + 3.0) * bd_hat
                bx_i = int(np.clip(round(b_stage_chk[0]), 0, RES - 1))
                by_i = int(np.clip(round(b_stage_chk[1]), 0, RES - 1))
                b_stage_blocked = bool(
                    b_stage_chk[0] < 6.5 or b_stage_chk[0] > RES - 7.5
                    or b_stage_chk[1] < 6.5 or b_stage_chk[1] > RES - 7.5
                    or np.any(b_obs[max(0, by_i - 4):min(RES, by_i + 5), max(0, bx_i - 4):min(RES, bx_i + 5)])
                )
                # If Blocker_B is flush against a baffle/wall or stalled, extract along max-clearance ray!
                if (b_stage_blocked or b_stall >= 2) and np.any(blk_m):
                    reach_b = _reachable_grid(rt.self_pos, b_obs | blk_m, inflate_cells=2, wall_margin=2)
                    d_to_p = p_park - blocker_tr.pos
                    d_to_p /= max(float(np.linalg.norm(d_to_p)), 1e-6)
                    cand_eds = [np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, -1.0]), d_to_p]
                    # Sort extraction directions by unobstructed forward ray clearance!
                    cand_eds.sort(key=lambda ed: _ray_clearance(blocker_tr.pos, blk_m, ed, b_obs) + 6.0 * max(0.0, float(np.dot(ed, d_to_p))), reverse=True)
                    pushed_b = False
                    for ed in cand_eds:
                        fp = find_free_pocket_push(rt, blk_m, blocker_tr.pos, ed, b_obs, reach_grid=reach_b, stand_off=6.5)
                        if fp is not None:
                            ps, ph, dh = fp
                            ok_nav = rt.navigate_agent(ps, b_obs | blk_m, max_steps=38, tol_px=2.8, speed=0.95)
                            if not ok_nav and float(np.linalg.norm(rt.self_pos - ps)) > 5.5:
                                continue
                            for _ in range(7):
                                if port.remaining <= 320:
                                    break
                                rt.act(rt.action_for_delta((ph + 5.0 * dh) - rt.self_pos, max_speed=0.90))
                                ph = ph + 1.5 * dh
                            pushed_b = True
                            b_stall = 0
                            break
                    if not pushed_b:
                        break
                else:
                    push_toward_waypoint(rt, blocker_tr.pos, blocker_tr.radius_px, b_wp,
                                         b_obs | blk_m, speed_cap=0.94, orbit_steps=24)
                if float(np.linalg.norm(blocker_tr.pos - prev_b_pos)) < 0.5:
                    b_stall += 1
                else:
                    b_stall = 0
                    prev_b_pos = blocker_tr.pos.copy()
            blk_m = blocker_tr.last_mask if blocker_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
            if bfs_plan_path(target_tr.pos, goal_c, static_mask | blk_m, inflate_cells=7, wall_margin=4) is not None:
                diag["blocker_cleared"] = True

    # Phase 4: Corner Extraction + Wide-BFS Detour + Occlusion Permanence + L1/L2/L3 Limit-Surface CEM
    stall_counter = 0
    prev_t_pos = target_tr.pos.copy()
    cached_wps: list[np.ndarray] | None = None
    replan_ctr = 0
    last_cem_stage: np.ndarray | None = None
    while port.remaining > 0:
        # Budget-aware precision target (targets IoU >= 0.85+ when plenty of ticks remain)
        high_prec = (port.remaining > 550)
        if rt.est_sigma > 2.0:
            iou_stop = 0.80 if high_prec else 0.73
            d_stop = 1.8 if high_prec else 2.2
            a_stop = 0.085 if high_prec else 0.115
        else:
            iou_stop = 0.85 if high_prec else 0.77
            d_stop = 1.6 if high_prec else 2.1
            a_stop = 0.075 if high_prec else 0.105

        if (not target_tr.occluded
                and target_tr.last_live_iou >= iou_stop
                and float(np.linalg.norm(target_tr.pos - goal_c)) < d_stop
                and abs(target_tr.last_angle) < a_stop):
            # h2 2-frame settled confirmation before terminating so block is not still drifting
            if float(np.linalg.norm(target_tr.vel)) <= 0.30 and target_tr.last_mask_chg <= 0.04:
                break
            rt.act(np.zeros(2))
            diag["h2_settle_frames"] += 1
            continue

        # Live static-mask consistency check (never erases during occlusion)
        if replan_ctr % 8 == 0 and rt.last_occluder is None and rt.last_fg is not None and np.any(static_mask):
            live_fg_pad = _dilate_mask_112(rt.last_fg, steps=1)
            static_mask &= live_fg_pad
            rt.static_subtract_mask = static_mask

        blk_m = blocker_tr.last_mask if (blocker_tr is not None and blocker_tr.last_mask is not None) else np.zeros((RES, RES), dtype=bool)
        obs_mask = static_mask | blk_m
        tgt_m = target_tr.last_mask if target_tr.last_mask is not None else np.zeros((RES, RES), dtype=bool)
        dist_g = float(np.linalg.norm(goal_c - target_tr.pos))

        # Plan wide-clearance BFS subgoal (inflate=8 -> 7 -> 6 -> 5 avoids pillar corner grazing!)
        clear_to_goal = not _seg_hits_mask(target_tr.pos, goal_c, obs_mask, pad=6)
        if dist_g < 15.0 and clear_to_goal:
            wp = goal_c
            cached_wps = None
        else:
            if cached_wps is None or replan_ctr % 5 == 0:
                cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=8, wall_margin=6)
                if cached_wps is None:
                    cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=7, wall_margin=5)
                if cached_wps is None:
                    cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=6, wall_margin=4)
                if cached_wps is None:
                    cached_wps = bfs_plan_path(target_tr.pos, goal_c, obs_mask, inflate_cells=5, wall_margin=4)
            replan_ctr += 1
            wp = _carrot_waypoint(target_tr.pos, cached_wps, obs_mask, goal_c)

        d_wp = wp - target_tr.pos
        d_wp_hat = d_wp / max(float(np.linalg.norm(d_wp)), 1e-6)
        wp_stage = target_tr.pos - (target_tr.radius_px + 3.0) * d_wp_hat
        sx_i, sy_i = int(np.clip(round(wp_stage[0]), 0, RES - 1)), int(np.clip(round(wp_stage[1]), 0, RES - 1))
        obs_blocks_stage = bool(
            dist_g > 12.0
            and np.any(obs_mask[max(0, sy_i - 4):min(RES, sy_i + 5), max(0, sx_i - 4):min(RES, sx_i + 5)])
        )
        near_l = dist_g > 12.0 and target_tr.pos[0] < 20.5 and wp_stage[0] < 7.5
        near_r = dist_g > 12.0 and target_tr.pos[0] > RES - 21.5 and wp_stage[0] > RES - 8.5
        near_t = dist_g > 12.0 and target_tr.pos[1] < 20.5 and wp_stage[1] < 7.5
        near_b = dist_g > 12.0 and target_tr.pos[1] > RES - 21.5 and wp_stage[1] > RES - 8.5

        # Mode 4A: Unified Wall & Static-Obstacle Face Peel / Pivot Extraction
        if (not target_tr.occluded) and (near_l or near_r or near_t or near_b or obs_blocks_stage) and np.any(tgt_m):
            peeled = False
            reach_g = _reachable_grid(rt.self_pos, obs_mask | tgt_m, inflate_cells=2, wall_margin=2)
            if obs_blocks_stage and not (near_l or near_r or near_t or near_b):
                for ed in (d_wp_hat, np.array([-d_wp_hat[1], d_wp_hat[0]]), np.array([d_wp_hat[1], -d_wp_hat[0]])):
                    fp = find_free_pocket_push(rt, tgt_m, target_tr.pos, ed, obs_mask, reach_grid=reach_g)
                    if fp is not None:
                        p_stage, p_hit, d_hat = fp
                        rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=20, tol_px=2.6, speed=0.92)
                        for _ in range(7):
                            if port.remaining <= 0:
                                break
                            rt.act(rt.action_for_delta((p_hit + 5.0 * d_hat) - rt.self_pos, max_speed=0.85))
                            p_hit = p_hit + 1.4 * d_hat
                        peeled = True
                        break
            if (not peeled) and (near_l or near_r or near_t or near_b) and stall_counter >= 1:
                ys_m, xs_m = np.nonzero(tgt_m)
                if xs_m.size > 20:
                    # Pure wall-parallel lever-arm pry (consistent sign; never push p_stage into wall!)
                    flip = ((stall_counter // 3) % 2 == 1)
                    if near_l or near_r:
                        idx_far = int(np.argmax(xs_m) if near_l else np.argmin(xs_m))
                        p_far = np.array([float(xs_m[idx_far]), float(ys_m[idx_far])])
                        sign0 = -1.0 if (target_tr.pos[1] > 56.0) else 1.0
                        if flip:
                            sign0 = -sign0
                        cand_tdirs = [np.array([0.0, sign0]), np.array([0.0, -sign0])]
                    else:
                        idx_far = int(np.argmax(ys_m) if near_t else np.argmin(ys_m))
                        p_far = np.array([float(xs_m[idx_far]), float(ys_m[idx_far])])
                        sign0 = -1.0 if (target_tr.pos[0] > 56.0) else 1.0
                        if flip:
                            sign0 = -sign0
                        cand_tdirs = [np.array([sign0, 0.0]), np.array([-sign0, 0.0])]
                    for t_dir in cand_tdirs:
                        p_stage = np.clip(p_far - 10.5 * t_dir, 5.0, RES - 6.0)
                        gx_p = int(np.clip(p_stage[0] / CELL_PX, 0, GRID_N - 1))
                        gy_p = int(np.clip(p_stage[1] / CELL_PX, 0, GRID_N - 1))
                        if not reach_g[gy_p, gx_p]:
                            continue
                        ok_piv = rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=38, tol_px=2.8, speed=0.92)
                        if ok_piv or float(np.linalg.norm(rt.self_pos - p_stage)) <= 5.5:
                            for _ in range(7):
                                if port.remaining <= 0:
                                    break
                                rt.act(rt.action_for_delta((p_far + 5.0 * t_dir) - rt.self_pos, max_speed=0.82))
                                p_far = p_far + 1.4 * t_dir
                            peeled = True
                            break
            if not peeled:
                esc_dirs = []
                if near_t:
                    esc_dirs.append(np.array([0.0, 1.0]))
                if near_l:
                    esc_dirs.append(np.array([1.0, 0.0]))
                if near_b:
                    esc_dirs.append(np.array([0.0, -1.0]))
                if near_r:
                    esc_dirs.append(np.array([-1.0, 0.0]))
                # Only if genuinely stalled against a wall (>= 2 cycles), try wall-parallel pockets!
                if stall_counter >= 2:
                    if near_l or near_r:
                        esc_dirs.extend([np.array([0.0, 1.0]), np.array([0.0, -1.0])])
                    if near_t or near_b:
                        esc_dirs.extend([np.array([1.0, 0.0]), np.array([-1.0, 0.0])])
                for ed in esc_dirs:
                    if np.any(obs_mask) and _seg_hits_mask(target_tr.pos, target_tr.pos + 22.0 * ed, obs_mask, pad=4):
                        continue
                    fp = find_free_pocket_push(rt, tgt_m, target_tr.pos, ed, obs_mask, reach_grid=reach_g)
                    if fp is not None:
                        p_stage, p_hit, d_hat = fp
                        ok_esc = rt.navigate_agent(p_stage, obs_mask | tgt_m, max_steps=38, tol_px=2.8, speed=0.95)
                        if not ok_esc and float(np.linalg.norm(rt.self_pos - p_stage)) > 5.5:
                            continue
                        for _ in range(7):
                            if port.remaining <= 0:
                                break
                            rt.act(rt.action_for_delta((p_hit + 5.0 * d_hat) - rt.self_pos, max_speed=0.88))
                            p_hit = p_hit + 1.4 * d_hat
                        peeled = True
                        break
            if peeled:
                cached_wps = None
                if float(np.linalg.norm(target_tr.pos - prev_t_pos)) < 2.5 or (
                    (near_l and target_tr.pos[0] < 16.0) or (near_t and target_tr.pos[1] < 16.0)
                ):
                    stall_counter += 1
                else:
                    stall_counter = 0
                prev_t_pos = target_tr.pos.copy()
                continue

        # Mode 4B: Kalman / Inertial Permanence across opaque occlusion (R4)
        # Keep 10 px blind dead-reckoning cushion so occluded pushes never slam target into far wall!
        if target_tr.occluded:
            if dist_g < 10.5:
                if last_cem_stage is not None and float(np.linalg.norm(rt.self_pos - last_cem_stage)) > 3.0:
                    occ_tgt = tgt_m.copy()
                    tx_i, ty_i = int(round(target_tr.pos[0])), int(round(target_tr.pos[1]))
                    r_pad = int(min(18, round(target_tr.radius_px)))
                    occ_tgt[max(0, ty_i - r_pad):min(RES, ty_i + r_pad + 1), max(0, tx_i - r_pad):min(RES, tx_i + r_pad + 1)] = True
                    rt.navigate_agent(last_cem_stage, obs_mask | occ_tgt, max_steps=3, tol_px=2.8, speed=0.75)
                else:
                    rt.act(np.zeros(2))
                continue
            diag["occluded_push_frames"] += 1
            occ_spd = min(0.58, max(0.32, (dist_g - 8.0) / 35.0))
            push_toward_waypoint(rt, target_tr.pos, target_tr.radius_px, wp, obs_mask | tgt_m,
                                 speed_cap=occ_spd, occluded=True)
            continue

        # Mode 4C: L1+L2+L3 Boundary-Contact Limit-Surface CEM + Precision Contact-Jacobian!
        use_cem = (
            np.any(tgt_m)
            and clear_to_goal
            and (dist_g < 15.0 or (dist_g < 22.0 and abs(target_tr.last_angle) > 0.85))
        )
        if use_cem:
            cem = select_cem_contact(rt, tgt_m, target_tr.pos, target_tr.last_angle, goal_c, obs_mask, pls)
            if cem is not None and cem["score"] > 0.01:
                last_cem_stage = cem["p_stage"].copy()
                execute_cem_push(rt, target_tr, goal_c, obs_mask, cem, pls, iou_stop, diag)
                prev_t_pos = target_tr.pos.copy()
                stall_counter = 0
                continue

        # Mode 4D: Wide-Clearance Inflated-BFS Subgoal Transit (brakes smoothly approaching goal!)
        if dist_g < 22.0 and clear_to_goal:
            spd_cap = min(0.75, max(0.28, dist_g / 16.0))
        else:
            spd_cap = 0.96
        push_toward_waypoint(rt, target_tr.pos, target_tr.radius_px, wp, obs_mask | tgt_m,
                             speed_cap=spd_cap, orbit_steps=22)

        if float(np.linalg.norm(target_tr.pos - prev_t_pos)) < 0.3:
            stall_counter += 1
        else:
            stall_counter = 0
            prev_t_pos = target_tr.pos.copy()
    return diag


# =============================================================================
# Evaluation, Zero-Leakage Static Audit, Exact Paired Statistics & Stress Suite
# =============================================================================

FORBIDDEN_GT_NAMES = frozenset({
    "target_body", "blocker_body", "ghost_body", "agent_body",
    "goal_x", "goal_y", "goal_theta", "goal_mask",
    "static_rects", "curtain_active", "curtain_box", "ghost_vis_pos",
    "ghost_init_pos", "ghost_decay_onset", "regime",
})


def run_static_zero_leakage_audit(script_path: Path) -> dict:
    """AST audit confirming zero GT/simulator/regime attribute references inside planners."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    planner_units = {
        "GoalSignature", "preprocess_frame", "extract_blobs", "KalmanObjectTracker",
        "bfs_plan_path", "find_blocker_parking", "AgentRuntime", "build_avoid_mask",
        "_choose_torque_contact", "push_toward_waypoint", "find_free_pocket_push",
        "certify_slot_v2", "run_p1_t4_meta_atlas_v2",
        "TopoSlotMemory", "_find_blob_with_btopo", "_wait_if_occluded_btopo",
        "confirm_persistent_candidate", "_ray_clearance", "_build_physical_avoid", "certify_slot_v3",
        "LimitSurfacePredictor", "extract_boundary_contacts", "_se2_error",
        "_check_contact_feasible", "select_cem_contact", "execute_cem_push",
        "_carrot_waypoint", "run_p2_occam_v3_meta_tower",
    }
    violations: list[str] = []
    audited: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in planner_units:
            audited.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_GT_NAMES:
                    violations.append(f"{node.name}:attr:{sub.attr}")
                elif isinstance(sub, ast.Name) and sub.id in FORBIDDEN_GT_NAMES:
                    violations.append(f"{node.name}:name:{sub.id}")
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    if sub.value in REGIMES:
                        violations.append(f"{node.name}:regime_str:{sub.value}")
    assert not violations, f"Zero-leakage/zero-regime-branching audit FAILED: {violations}"
    return {
        "passed": True,
        "audited_units": len(audited),
        "violations": violations,
    }


def _binom_cdf_tail(k: int, n: int) -> float:
    """Exact P(Bin(n, 0.5) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n))


def exact_paired_stats(eps_p1: list[dict], eps_p2: list[dict]) -> dict:
    """Exact paired McNemar & binomial sign tests on success (IoU>=0.70/0.80/0.85) and IoU."""
    idx1 = {(e["regime"], e["seed"]): e for e in eps_p1}
    idx2 = {(e["regime"], e["seed"]): e for e in eps_p2}
    keys = sorted(set(idx1.keys()) & set(idx2.keys()))
    n = len(keys)

    def _mcnemar_for(field: str) -> dict:
        n10 = sum(1 for k in keys if (not idx1[k][field]) and idx2[k][field])  # P2 wins
        n01 = sum(1 for k in keys if idx1[k][field] and (not idx2[k][field]))  # P1 wins
        n11 = sum(1 for k in keys if idx1[k][field] and idx2[k][field])
        n00 = sum(1 for k in keys if (not idx1[k][field]) and (not idx2[k][field]))
        nd = n10 + n01
        p_one = _binom_cdf_tail(n10, nd) if nd > 0 else 1.0
        p_two = min(1.0, 2.0 * _binom_cdf_tail(max(n10, n01), nd)) if nd > 0 else 1.0
        return {
            "n_pairs": n, "p2_only_wins": n10, "p1_only_wins": n01,
            "both_pass": n11, "both_fail": n00, "discordant": nd,
            "exact_mcnemar_one_sided_p": float(f"{p_one:.6e}"),
            "exact_mcnemar_two_sided_p": float(f"{p_two:.6e}"),
        }

    iou_pos = sum(1 for k in keys if idx2[k]["iou"] > idx1[k]["iou"] + 1e-6)
    iou_neg = sum(1 for k in keys if idx1[k]["iou"] > idx2[k]["iou"] + 1e-6)
    iou_nt = iou_pos + iou_neg
    iou_diffs = [idx2[k]["iou"] - idx1[k]["iou"] for k in keys]
    return {
        "mcnemar_iou70": _mcnemar_for("success"),
        "mcnemar_iou80": _mcnemar_for("success_80"),
        "mcnemar_iou85": _mcnemar_for("success_85"),
        "iou_sign_test": {
            "p2_higher_iou": iou_pos, "p1_higher_iou": iou_neg, "ties": n - iou_nt,
            "mean_delta_iou": round(float(np.mean(iou_diffs)), 4) if iou_diffs else 0.0,
            "median_delta_iou": round(float(np.median(iou_diffs)), 4) if iou_diffs else 0.0,
            "exact_sign_one_sided_p": float(f"{(_binom_cdf_tail(iou_pos, iou_nt) if iou_nt > 0 else 1.0):.6e}"),
            "exact_sign_two_sided_p": float(f"{(min(1.0, 2.0 * _binom_cdf_tail(max(iou_pos, iou_neg), iou_nt)) if iou_nt > 0 else 1.0):.6e}"),
        },
    }


def classify_failure(regime: str, ev: dict, diag: dict, stress_tag: str | None = None) -> str:
    if ev["success"]:
        return "NONE"
    if stress_tag == "S3_immovable_narrow_doorway":
        return "IMMOVABLE_NARROW_DOORWAY_GEOMETRIC_BARRIER"
    if regime == "R4_noisy_occlusion_and_slow_ghost" and diag.get("certified_ghost", False):
        return "GHOST_HIJACK_SLOW_DECAY"
    if not diag.get("certified_any", False):
        if regime == "R1_corner_wall_trap":
            return "CERTIFY_FALSE_STATIC_CORNER"
        return "CERTIFY_NO_TARGET_FOUND"
    if regime == "R4_noisy_occlusion_and_slow_ghost" and ev["ghost_touch_ticks"] >= 140:
        return "GHOST_HIJACK_SLOW_DECAY"
    if regime == "R2_obstacle_detour" and ev["centroid_err_px"] > 12.0:
        return "STATIC_OBSTACLE_COLLISION_STALL"
    if regime == "R3_two_block_clear_or_chain":
        if diag.get("certified_ghost", False):
            return "WRONG_OBJECT_SLOT_LOCK"
        if not diag.get("blocker_cleared", False) and ev["centroid_err_px"] > 12.0:
            return "CORRIDOR_BLOCKER_JAM"
    if regime == "R4_noisy_occlusion_and_slow_ghost" and ev["centroid_err_px"] > 10.0:
        return "OCCLUSION_OR_NOISE_TRACK_LOSS"
    if regime == "R1_corner_wall_trap" and ev["centroid_err_px"] > 12.0:
        return "CORNER_EXTRACTION_STALL"
    if ev["centroid_err_px"] <= 5.5 and ev["angle_err_deg"] > 18.0:
        return "ORIENTATION_ALIGNMENT_TIMEOUT"
    return "FINE_ALIGNMENT_BUDGET_TIMEOUT"


def run_episode(args: tuple) -> dict:
    regime, planner, seed, budget, noise_ov, door_gap, tag = args
    t0 = time.perf_counter()
    world = PushTWorld(
        regime, seed,
        noise_sigma_override=noise_ov,
        narrow_doorway_gap=door_gap,
    )
    port = StrictRGBGoalPort(world, budget_ticks=budget)
    if planner == "P1_t4_meta_atlas_v2":
        diag = run_p1_t4_meta_atlas_v2(port)
    elif planner == "P2_occam_v3_meta_tower":
        diag = run_p2_occam_v3_meta_tower(port)
    else:
        raise ValueError(f"Unknown planner: {planner}")
    ev = world.evaluate()
    dt_sec = time.perf_counter() - t0
    ghost_hijacked = bool(
        regime == "R4_noisy_occlusion_and_slow_ghost"
        and (diag.get("certified_ghost", False) or ev["ghost_touch_ticks"] >= 140)
    )
    fail_tax = classify_failure(regime, ev, diag, stress_tag=tag)
    return {
        "suite": tag,
        "regime": regime,
        "planner": planner,
        "seed": int(seed),
        "budget_ticks": int(budget),
        "success": ev["success"],
        "success_80": ev["success_80"],
        "success_85": ev["success_85"],
        "iou": ev["iou"],
        "centroid_err_px": ev["centroid_err_px"],
        "angle_err_deg": ev["angle_err_deg"],
        "ticks": ev["ticks"],
        "ghost_hijacked": ghost_hijacked,
        "ghost_phys_disp": ev["ghost_phys_disp"],
        "ghost_touch_ticks": ev["ghost_touch_ticks"],
        "failure_taxonomy": fail_tax,
        "wall_sec": round(dt_sec, 3),
        "diag": diag,
    }


def _summarize_group(eps: list[dict]) -> dict:
    n = len(eps)
    if n == 0:
        return {}
    s70 = sum(1 for e in eps if e["success"])
    s80 = sum(1 for e in eps if e["success_80"])
    s85 = sum(1 for e in eps if e["success_85"])
    hij = sum(1 for e in eps if e["ghost_hijacked"])
    ious = [e["iou"] for e in eps]
    return {
        "n": n,
        "success_count": s70,
        "success_rate": round(s70 / n, 4),
        "success_80_count": s80,
        "success_80_rate": round(s80 / n, 4),
        "success_85_count": s85,
        "success_85_rate": round(s85 / n, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "median_iou": round(float(np.median(ious)), 4),
        "mean_centroid_err_px": round(float(np.mean([e["centroid_err_px"] for e in eps])), 3),
        "mean_angle_err_deg": round(float(np.mean([e["angle_err_deg"] for e in eps])), 2),
        "ghost_hijack_count": hij,
        "ghost_hijack_rate": round(hij / n, 4),
        "mean_ticks": round(float(np.mean([e["ticks"] for e in eps])), 1),
        "max_disconnected_disp": float(max(e["ghost_phys_disp"] for e in eps)),
    }


def _run_jobs(jobs: list[tuple], workers: int) -> list[dict]:
    results: list[dict] = []
    if workers <= 1 or len(jobs) <= 2:
        for j in jobs:
            results.append(run_episode(j))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_episode, j) for j in jobs]
            for f in as_completed(futs):
                results.append(f.result())
    results.sort(key=lambda e: (str(e["suite"]), REGIMES.index(e["regime"]), PLANNERS.index(e["planner"]), e["seed"]))
    return results


STRESS_CONFIGS = (
    ("S1_tight_budget_1800", "R2_obstacle_detour", 1800, None, None),
    ("S2_heavy_noise_sigma12", "R4_noisy_occlusion_and_slow_ghost", 3600, 12.0, None),
    ("S2b_extreme_noise_sigma24", "R4_noisy_occlusion_and_slow_ghost", 3600, 24.0, None),
    ("S3_immovable_narrow_doorway", "R3_two_block_clear_or_chain", 3600, None, 80.0),
)


def _print_suite_table(title: str, episodes: list[dict], planners: tuple[str, ...]):
    print(f"\n================ {title} ================")
    for r in REGIMES:
        r_eps = [e for e in episodes if e["regime"] == r]
        if not r_eps:
            continue
        print(f"--- {r} ---")
        for p in planners:
            eps = [e for e in r_eps if e["planner"] == p]
            if not eps:
                continue
            m = _summarize_group(eps)
            print(
                f"  {p:24s} | >=0.70:{m['success_count']:2d}/{m['n']:2d} ({100*m['success_rate']:5.1f}%) "
                f"| >=0.80:{m['success_80_count']:2d}/{m['n']:2d} | >=0.85:{m['success_85_count']:2d}/{m['n']:2d} "
                f"| IoU={m['mean_iou']:.3f} (med {m['median_iou']:.3f}) | err={m['mean_centroid_err_px']:5.2f}px "
                f"| ang={m['mean_angle_err_deg']:5.1f}deg | hij={m['ghost_hijack_count']}/{m['n']} | ticks={m['mean_ticks']:6.1f}"
            )
    print("--- OVERALL ---")
    for p in planners:
        eps = [e for e in episodes if e["planner"] == p]
        if not eps:
            continue
        m = _summarize_group(eps)
        r4 = [e for e in eps if e["regime"] == "R4_noisy_occlusion_and_slow_ghost"]
        r4_h = sum(1 for e in r4 if e["ghost_hijacked"])
        print(
            f"  {p:24s} | >=0.70:{m['success_count']:2d}/{m['n']:2d} ({100*m['success_rate']:5.1f}%) "
            f"| >=0.80:{m['success_80_count']:2d}/{m['n']:2d} ({100*m['success_80_rate']:5.1f}%) "
            f"| >=0.85:{m['success_85_count']:2d}/{m['n']:2d} ({100*m['success_85_rate']:5.1f}%) "
            f"| IoU={m['mean_iou']:.4f} (med {m['median_iou']:.4f}) | R4_hij={r4_h}/{len(r4)} "
            f"| max_disp={m['max_disconnected_disp']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "primary", "secondary", "diag"), default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--planners", type=str, nargs="+", default=list(PLANNERS))
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    audit = run_static_zero_leakage_audit(Path(__file__).resolve())
    print(f"Static zero-leakage & zero-regime-branching AST audit: PASSED ({audit['audited_units']} units, 0 violations)")

    t0 = time.perf_counter()
    if args.mode == "diag":
        seeds = args.seeds if args.seeds else SECONDARY_SEEDS
        jobs = [(r, p, s, BUDGET_TICKS, None, None, "diag") for r in REGIMES for p in args.planners for s in seeds]
        res = _run_jobs(jobs, args.workers)
        _print_suite_table(f"DIAGNOSTIC (seeds={seeds})", res, tuple(args.planners))
        for e in res:
            if not e["success"]:
                print(f"  FAIL {e['planner']} {e['regime']} seed={e['seed']} iou={e['iou']:.3f} err={e['centroid_err_px']:.2f} ang={e['angle_err_deg']:.1f} ticks={e['ticks']} tax={e['failure_taxonomy']} diag={e['diag']}")
        print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")
        return

    prim_seeds = args.seeds if args.seeds else PRIMARY_SEEDS
    prim_jobs = [(r, p, s, BUDGET_TICKS, None, None, "primary_60") for r in REGIMES for p in PLANNERS for s in prim_seeds]
    prim_res = _run_jobs(prim_jobs, args.workers)
    _print_suite_table(f"PRIMARY 60 EPISODES/PLANNER (seeds={prim_seeds[0]}..{prim_seeds[-1]})", prim_res, PLANNERS)

    sec_res: list[dict] = []
    stress_res: list[dict] = []
    if args.mode in ("full", "secondary"):
        sec_jobs = [(r, "P2_occam_v3_meta_tower", s, BUDGET_TICKS, None, None, "secondary_t4_40")
                    for r in REGIMES for s in SECONDARY_SEEDS]
        sec_res = _run_jobs(sec_jobs, args.workers)
        _print_suite_table("SECONDARY VERIFICATION ON ORIGINAL T4 SEEDS (2800..2809)", sec_res, ("P2_occam_v3_meta_tower",))

    if args.mode == "full":
        stress_jobs = [
            (r, "P2_occam_v3_meta_tower", s, bud, sig, dgap, tag)
            for tag, r, bud, sig, dgap in STRESS_CONFIGS
            for s in STRESS_SEEDS
        ]
        stress_res = _run_jobs(stress_jobs, args.workers)
        print("\n================ ADVERSARIAL BREAKING-POINT STRESS SUITE ================")
        for tag, r, bud, sig, dgap in STRESS_CONFIGS:
            se = [e for e in stress_res if e["suite"] == tag]
            m = _summarize_group(se)
            print(
                f"  {tag:28s} ({r[:2]}) | >=0.70:{m['success_count']}/{m['n']} ({100*m['success_rate']:5.1f}%) "
                f"| IoU={m['mean_iou']:.3f} | err={m['mean_centroid_err_px']:5.2f}px | ticks={m['mean_ticks']:6.1f} "
                f"| max_disp={m['max_disconnected_disp']}"
            )

    total_sec = time.perf_counter() - t0
    all_eps = prim_res + sec_res + stress_res
    max_disp = float(max(e["ghost_phys_disp"] for e in all_eps))
    assert max_disp == 0.0, f"Disconnected ghost moved physically: {max_disp}"

    p1_prim = [e for e in prim_res if e["planner"] == "P1_t4_meta_atlas_v2"]
    p2_prim = [e for e in prim_res if e["planner"] == "P2_occam_v3_meta_tower"]
    paired_overall = exact_paired_stats(p1_prim, p2_prim)
    paired_by_regime = {
        r: exact_paired_stats([e for e in p1_prim if e["regime"] == r], [e for e in p2_prim if e["regime"] == r])
        for r in REGIMES
    }

    prim_by_regime = {
        r: {p: _summarize_group([e for e in prim_res if e["regime"] == r and e["planner"] == p]) for p in PLANNERS}
        for r in REGIMES
    }
    prim_overall = {p: _summarize_group([e for e in prim_res if e["planner"] == p]) for p in PLANNERS}
    sec_by_regime = {r: _summarize_group([e for e in sec_res if e["regime"] == r]) for r in REGIMES} if sec_res else {}
    sec_overall = _summarize_group(sec_res) if sec_res else {}
    stress_summary = {
        tag: _summarize_group([e for e in stress_res if e["suite"] == tag])
        for tag, _, _, _, _ in STRESS_CONFIGS
    } if stress_res else {}

    failed_primary = [e for e in prim_res if not e["success"]]
    failed_secondary = [e for e in sec_res if not e["success"]]
    tax_counts: dict[str, dict[str, int]] = {}
    for e in failed_primary + failed_secondary + [e for e in stress_res if not e["success"]]:
        key = f"{e['suite']}|{e['planner']}|{e['regime']}"
        tax_counts.setdefault(key, {})
        ft = e["failure_taxonomy"]
        tax_counts[key][ft] = tax_counts[key].get(ft, 0) + 1

    summary = {
        "benchmark": "wave39-g2-pusht95-adversarial-t4-upgrade",
        "zero_leakage_audit": audit,
        "max_disconnected_disp": max_disp,
        "primary_seeds": prim_seeds,
        "secondary_seeds": SECONDARY_SEEDS if sec_res else [],
        "stress_seeds": STRESS_SEEDS if stress_res else [],
        "budget_ticks": BUDGET_TICKS,
        "success_iou_threshold": SUCCESS_IOU,
        "total_wall_sec": round(total_sec, 2),
        "primary_overall": prim_overall,
        "primary_by_regime": prim_by_regime,
        "paired_tests_overall": paired_overall,
        "paired_tests_by_regime": paired_by_regime,
        "secondary_t4_overall": sec_overall,
        "secondary_t4_by_regime": sec_by_regime,
        "stress_summary": stress_summary,
        "primary_episodes": prim_res,
        "secondary_episodes": sec_res,
        "stress_episodes": stress_res,
    }
    failures = {
        "primary_failed_count": len(failed_primary),
        "secondary_failed_count": len(failed_secondary),
        "stress_failed_count": sum(1 for e in stress_res if not e["success"]),
        "taxonomy_counts": tax_counts,
        "failed_primary_episodes": failed_primary,
        "failed_secondary_episodes": failed_secondary,
        "adversarial_stress_episodes": stress_res,
    }
    print(f"\nTotal runtime: {total_sec:.2f}s | max_disconnected_disp={max_disp} | Paired McNemar IoU>=0.70 p={paired_overall['mcnemar_iou70']['exact_mcnemar_two_sided_p']:.3e}")
    if not args.no_save:
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (OUT_DIR / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"Saved {OUT_DIR / 'summary.json'} and {OUT_DIR / 'failures.json'}")


if __name__ == "__main__":
    main()
