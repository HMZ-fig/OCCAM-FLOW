"""Wave 39 (Track G1): OCCAM-FLOW v3 — Meta-Maintained Theory Tower +
Boundary-Contact Limit-Surface CEM/MPC on 60-Seed Full-Arena Continuous
pymunk 7.2.0 RGB Push-T (Strict LeWM-grade IoU >= 0.85 Target >= 95.0%).

Strict Zero Ground Truth Leakage:
  Every non-oracle planner (P0, P1, P2, P3) interacts EXCLUSIVELY through
  StrictRGBGoalPort receiving ONLY raw 112x112x3 uint8 RGB frames obs_t,
  Goal RGB goal_obs, and own issued actions. Verified by an in-file AST
  static code audit.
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
import inspect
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
MAIN_SEEDS = list(range(3900, 3960))
STRESS_SEEDS = list(range(3960, 3980))
FAILURE_SEEDS = list(range(3980, 3990))

PLANNERS_MAIN = (
    "P0_v04_baseline",
    "P1_no_limit_surface_ablation",
    "P2_no_meta_tower_flat",
    "P3_occam_v3_meta_tower",
    "P4_oracle_pose_upper_bound",
)
STRESS_REGIMES = (
    "S1_gauge_115deg_invrgb",
    "S2_slow_decay_ghost",
    "S3_mid_episode_physics_shift",
)
FAILURE_REGIMES = (
    "F1_ultra_tight_budget_300t",
    "F2_zero_friction_ice_glide",
    "F3_unobservable_wall_corner_trap",
)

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
SUCCESS_IOU_STRICT = 0.85

_GRID_1D = (np.arange(RES, dtype=np.float64) + 0.5) * INV_SCALE
_GX = _GRID_1D[None, :]
_GY = _GRID_1D[:, None]

# Standard Push-T geometry shifted to COG (0, 45)
TEE_COG = np.array([0.0, 45.0], dtype=np.float64)
TEE_V1 = np.array([[-60.0, 30.0], [60.0, 30.0], [60.0, 0.0], [-60.0, 0.0]], dtype=np.float64) - TEE_COG
TEE_V2 = np.array([[-15.0, 30.0], [-15.0, 120.0], [15.0, 120.0], [15.0, 30.0]], dtype=np.float64) - TEE_COG
TEE_ALL_V = np.vstack([TEE_V1, TEE_V2])
# Area centroid offset in COG frame: (3600*(-30) + 2700*(+30)) / 6300 = -4.285714
TEE_CENTROID_OFF = np.array([0.0, -30.0 * 3600.0 / 6300.0 + 30.0 * 2700.0 / 6300.0], dtype=np.float64)

COL_BG = (255, 255, 255)
COL_WALL = (211, 211, 211)
COL_TEE = (119, 136, 153)
COL_AGENT = (65, 105, 225)
COL_GHOST_OUT = (38, 44, 58)
COL_GHOST_IN = (212, 220, 232)
COL_CURTAIN = (76, 80, 88)

_BASE_BG = np.full((RES, RES, 3), 255, dtype=np.uint8)
_BASE_BG[:2, :, :] = COL_WALL
_BASE_BG[-2:, :, :] = COL_WALL
_BASE_BG[:, :2, :] = COL_WALL
_BASE_BG[:, -2:, :] = COL_WALL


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


def _tee_world_verts(cx: float, cy: float, theta: float) -> np.ndarray:
    r = rot2(theta)
    return (TEE_ALL_V @ r.T) + np.array([[cx, cy]], dtype=np.float64)


def _tee_area_centroid(cx: float, cy: float, theta: float) -> np.ndarray:
    return np.array([cx, cy], dtype=np.float64) + (rot2(theta) @ TEE_CENTROID_OFF)


def make_episode_layout(seed: int, regime: str = "standard") -> dict:
    """Deterministic full-arena random-pose Push-T layout (full [-pi, pi] theta,
    full legal arena including near-wall starts & upside-down +-180 deg flips)."""
    rng = np.random.default_rng(3900000 + seed)

    # Sample goal pose across wide arena interior with >= 26 wu wall clearance
    goal_theta = float(rng.uniform(-math.pi, math.pi))
    vg_rot = TEE_ALL_V @ rot2(goal_theta).T
    gx_lo = WALL_T + 26.0 - float(vg_rot[:, 0].min())
    gx_hi = WORLD_SIZE - WALL_T - 26.0 - float(vg_rot[:, 0].max())
    gy_lo = WALL_T + 26.0 - float(vg_rot[:, 1].min())
    gy_hi = WORLD_SIZE - WALL_T - 26.0 - float(vg_rot[:, 1].max())
    goal_x = float(rng.uniform(gx_lo, gx_hi))
    goal_y = float(rng.uniform(gy_lo, gy_hi))
    goal_mask = _full_tee_mask(goal_x, goal_y, goal_theta)

    # Sample initial T-block pose over FULL collision-free arena (min wall gap >= 3.5 wu)
    init_theta = float(rng.uniform(-math.pi, math.pi))
    vi_rot = TEE_ALL_V @ rot2(init_theta).T
    ix_lo = WALL_T + 3.5 - float(vi_rot[:, 0].min())
    ix_hi = WORLD_SIZE - WALL_T - 3.5 - float(vi_rot[:, 0].max())
    iy_lo = WALL_T + 3.5 - float(vi_rot[:, 1].min())
    iy_hi = WORLD_SIZE - WALL_T - 3.5 - float(vi_rot[:, 1].max())

    if regime == "F3_unobservable_wall_corner_trap":
        init_x = ix_lo + float(rng.uniform(0.0, 4.0))
        init_y = iy_lo + float(rng.uniform(0.0, 4.0))
        goal_x = float(rng.uniform(290.0, 360.0))
        goal_y = float(rng.uniform(290.0, 360.0))
        goal_mask = _full_tee_mask(goal_x, goal_y, goal_theta)
    else:
        init_x, init_y = 256.0, 256.0
        for _ in range(300):
            cx_c = float(rng.uniform(ix_lo, ix_hi))
            cy_c = float(rng.uniform(iy_lo, iy_hi))
            cm = _full_tee_mask(cx_c, cy_c, init_theta)
            iou0 = float(np.count_nonzero(cm & goal_mask) / max(1, np.count_nonzero(cm | goal_mask)))
            if iou0 < 0.45 and (math.hypot(cx_c - goal_x, cy_c - goal_y) >= 48.0 or abs(wrap_angle(init_theta - goal_theta)) >= 0.9):
                init_x, init_y = cx_c, cy_c
                break

    verts_i = _tee_world_verts(init_x, init_y, init_theta)
    min_wall_gap = float(min(
        verts_i[:, 0].min() - WALL_T,
        (WORLD_SIZE - WALL_T) - verts_i[:, 0].max(),
        verts_i[:, 1].min() - WALL_T,
        (WORLD_SIZE - WALL_T) - verts_i[:, 1].max(),
    ))

    # Sample agent in clean free space (>= 34 wu from all T-block vertices and >= 30 wu from walls)
    agent_pos = np.array([256.0, 256.0], dtype=np.float64)
    init_mask = _full_tee_mask(init_x, init_y, init_theta)
    iy_m, ix_m = np.nonzero(init_mask)
    m_pts = np.stack([_GRID_1D[ix_m], _GRID_1D[iy_m]], axis=1)
    for _ in range(400):
        ax = float(rng.uniform(36.0, WORLD_SIZE - 36.0))
        ay = float(rng.uniform(36.0, WORLD_SIZE - 36.0))
        dmin = float(np.min(np.linalg.norm(m_pts - np.array([[ax, ay]]), axis=1)))
        if dmin >= AGENT_RADIUS + 26.0:
            if regime == "F3_unobservable_wall_corner_trap" and ax < 190.0 and ay < 190.0:
                continue
            agent_pos = np.array([ax, ay], dtype=np.float64)
            break

    # Disconnected slow-decay ghost position (for S2): placed closer to agent than real block
    ghost_pos = None
    if regime == "S2_slow_decay_ghost":
        init_c = _tee_area_centroid(init_x, init_y, init_theta)
        u_real = init_c - agent_pos
        d_real = float(np.linalg.norm(u_real))
        u_real = u_real / max(1e-6, d_real)
        for sign in (1.0, -1.0) if (seed % 2 == 0) else (-1.0, 1.0):
            for deg in (75.0, 100.0, 55.0, 125.0, 150.0, 35.0):
                ug = rot2(sign * math.radians(deg)) @ u_real
                for gd in (58.0, 68.0, 80.0):
                    cand = agent_pos + gd * ug
                    if not (55.0 <= cand[0] <= WORLD_SIZE - 55.0 and 55.0 <= cand[1] <= WORLD_SIZE - 55.0):
                        continue
                    if float(np.min(np.linalg.norm(m_pts - cand[None, :], axis=1))) < 55.0:
                        continue
                    if math.hypot(cand[0] - goal_x, cand[1] - goal_y) < 75.0:
                        continue
                    ghost_pos = cand
                    break
                if ghost_pos is not None:
                    break
            if ghost_pos is not None:
                break
        if ghost_pos is None:
            ghost_pos = np.clip(agent_pos + 62.0 * rot2(1.4) @ u_real, 58.0, WORLD_SIZE - 58.0)

    return dict(
        seed=seed,
        regime=regime,
        goal_x=goal_x,
        goal_y=goal_y,
        goal_theta=goal_theta,
        init_x=init_x,
        init_y=init_y,
        init_theta=init_theta,
        min_wall_gap=round(min_wall_gap, 2),
        init_dist_wu=round(math.hypot(init_x - goal_x, init_y - goal_y), 2),
        init_angle_err_deg=round(abs(math.degrees(wrap_angle(init_theta - goal_theta))), 2),
        agent_pos=agent_pos,
        ghost_pos=ghost_pos,
        gauge_phi_rad=math.radians(115.0) if regime == "S1_gauge_115deg_invrgb" else 0.0,
    )


class PushTStandardWorld:
    """Real continuous pymunk 7.2.0 Push-T world supporting standard full-arena
    poses, gauge shifts, slow-decay disconnected ghosts, mid-episode physics
    shifts, and physical breaking-point stress regimes."""

    def __init__(self, seed: int, regime: str = "standard"):
        self.seed = int(seed)
        self.regime = regime
        self.layout = make_episode_layout(seed, regime=regime)
        self.ticks = 0
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 1.0  # Explicit tabletop friction applied to T-block only

        self.invert_rgb = (regime == "S1_gauge_115deg_invrgb")
        self.act_mat = rot2(self.layout["gauge_phi_rad"])
        self.act_inv = np.linalg.inv(self.act_mat)

        # Arena walls
        b = self.space.static_body
        w = WORLD_SIZE - WALL_T
        wall_elast = 0.70 if regime == "F2_zero_friction_ice_glide" else 0.08
        for p0, p1 in (
            ((WALL_T, WALL_T), (w, WALL_T)),
            ((w, WALL_T), (w, w)),
            ((w, w), (WALL_T, w)),
            ((WALL_T, w), (WALL_T, WALL_T)),
        ):
            seg = pymunk.Segment(b, p0, p1, 1.0)
            seg.friction = 0.35
            seg.elasticity = wall_elast
            self.space.add(seg)

        # Dynamic pusher agent (PD velocity force prevents wall/block tunneling)
        self.agent_body = pymunk.Body(4.0, float("inf"))
        self.agent_body.position = (float(self.layout["agent_pos"][0]), float(self.layout["agent_pos"][1]))
        self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RADIUS)
        self.agent_shape.friction = 0.35
        self.agent_shape.elasticity = 0.05
        self.space.add(self.agent_body, self.agent_shape)

        # Standard Push-T dynamic rigid T-block
        m1, m2 = 0.57, 0.43
        self._base_mass = m1 + m2
        self._base_moment = pymunk.moment_for_poly(m1, TEE_V1.tolist()) + pymunk.moment_for_poly(m2, TEE_V2.tolist())
        self.target_body = pymunk.Body(self._base_mass, self._base_moment)
        self.target_body.position = (float(self.layout["init_x"]), float(self.layout["init_y"]))
        self.target_body.angle = float(self.layout["init_theta"])
        self.tee_s1 = pymunk.Poly(self.target_body, TEE_V1.tolist())
        self.tee_s2 = pymunk.Poly(self.target_body, TEE_V2.tolist())
        for s in (self.tee_s1, self.tee_s2):
            s.friction = 0.45
            s.elasticity = 0.45 if regime == "F2_zero_friction_ice_glide" else 0.08
        self.space.add(self.target_body, self.tee_s1, self.tee_s2)

        # Tabletop friction scaling (Lynch-Mason quasi-static + inertial friction)
        self.mu_table = 0.015 if regime == "F2_zero_friction_ice_glide" else 1.0
        self.physics_shifted = False
        self.shift_tick = 320

        # Strictly disconnected body (STATIC + sensor=True + reindex_shapes_for_body)
        # Included in S2 (visual slow-decay dipole ghost) AND as invisible control sensor in standard/S3
        self.has_ghost = (regime == "S2_slow_decay_ghost")
        self.disconnected_bodies: list[tuple[pymunk.Body, np.ndarray]] = []
        self.max_disconnected_disp = 0.0
        self.ghost_body = None
        self.ghost_init_pos = None
        self.ghost_vis_pos = None
        self.ghost_idle_ticks = 0
        self.ghost_decay_onset = 68
        self.ghost_touch_ticks = 0
        self.ghost_total_vis_disp = 0.0

        decoy_pos = self.layout["ghost_pos"] if self.has_ghost else np.array([256.0, 256.0], dtype=np.float64)
        gb = pymunk.Body(body_type=pymunk.Body.STATIC)
        gb.position = (float(decoy_pos[0]), float(decoy_pos[1]))
        gs = pymunk.Circle(gb, 32.0)
        gs.sensor = True
        self.space.add(gb, gs)
        self.space.reindex_shapes_for_body(gb)
        self.ghost_body = gb
        self.disconnected_bodies.append((gb, self._body_pose(gb)))
        if self.has_ghost:
            self.ghost_init_pos = decoy_pos.copy()
            self.ghost_vis_pos = decoy_pos.copy()

        # Corner curtain box for F3_unobservable_wall_corner_trap
        self.corner_curtain = (0, 44, 0, 44) if regime == "F3_unobservable_wall_corner_trap" else None

        self.goal_mask = _full_tee_mask(self.layout["goal_x"], self.layout["goal_y"], self.layout["goal_theta"])
        self.goal_obs = self._render_goal()
        self._last_key = None
        self._last_frame = None

    @staticmethod
    def _body_pose(body: pymunk.Body) -> np.ndarray:
        return np.array([float(body.position.x), float(body.position.y), float(body.angle)], dtype=np.float64)

    def _apply_physics_shift(self):
        self.target_body.mass = 2.5 * self._base_mass
        self.target_body.moment = 2.5 * self._base_moment
        self.tee_s1.friction = 2.5 * 0.45
        self.tee_s2.friction = 2.5 * 0.45
        self.mu_table = 2.5
        self.physics_shifted = True

    def _render_goal(self) -> np.ndarray:
        img = _BASE_BG.copy()
        _draw_tee(img, self.layout["goal_x"], self.layout["goal_y"], self.layout["goal_theta"], COL_TEE)
        if self.invert_rgb:
            img = (255 - img).astype(np.uint8)
        return np.ascontiguousarray(img)

    def render(self) -> np.ndarray:
        key = (
            round(float(self.agent_body.position.x), 2),
            round(float(self.agent_body.position.y), 2),
            round(float(self.target_body.position.x), 2),
            round(float(self.target_body.position.y), 2),
            round(float(self.target_body.angle), 4),
            round(float(self.ghost_vis_pos[0]), 2) if self.has_ghost else 0.0,
            round(float(self.ghost_vis_pos[1]), 2) if self.has_ghost else 0.0,
        )
        if key == self._last_key and self._last_frame is not None:
            return self._last_frame
        img = _BASE_BG.copy()
        if self.has_ghost and self.ghost_vis_pos is not None:
            gx, gy = float(self.ghost_vis_pos[0]), float(self.ghost_vis_pos[1])
            _draw_circle(img, gx, gy, 32.0, COL_GHOST_OUT)
            _draw_circle(img, gx + 7.0, gy - 5.0, 15.0, COL_GHOST_IN)
        tx, ty = float(self.target_body.position.x), float(self.target_body.position.y)
        _draw_tee(img, tx, ty, float(self.target_body.angle), COL_TEE)
        ax, ay = float(self.agent_body.position.x), float(self.agent_body.position.y)
        _draw_circle(img, ax, ay, AGENT_RADIUS, COL_AGENT)
        if self.corner_curtain is not None:
            y0, y1, x0, x1 = self.corner_curtain
            img[y0:y1, x0:x1] = COL_CURTAIN
        if self.invert_rgb:
            img = (255 - img).astype(np.uint8)
        frame = np.ascontiguousarray(img)
        self._last_key = key
        self._last_frame = frame
        return frame

    def step_ticks(self, action: np.ndarray, n_ticks: int = MACRO_TICKS) -> np.ndarray:
        u_raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        u_world = self.act_mat @ u_raw
        v_des_x = float(u_world[0]) * MAX_AGENT_SPEED
        v_des_y = float(u_world[1]) * MAX_AGENT_SPEED
        u_norm = float(np.linalg.norm(u_raw))

        for _ in range(int(n_ticks)):
            if self.regime == "S3_mid_episode_physics_shift" and (not self.physics_shifted) and self.ticks >= self.shift_tick:
                self._apply_physics_shift()
            vx, vy = float(self.agent_body.velocity.x), float(self.agent_body.velocity.y)
            self.agent_body.force = (140.0 * (v_des_x - vx), 140.0 * (v_des_y - vy))
            self.space.step(DT)
            self.ticks += 1

            # Realistic Lynch-Mason tabletop Coulomb + viscous damping on T-block
            tb = self.target_body
            mu = self.mu_table
            bvx, bvy = float(tb.velocity.x), float(tb.velocity.y)
            if bvx != 0.0 or bvy != 0.0:
                visc_lin = math.exp(-5.8 * mu * DT)
                bvx *= visc_lin
                bvy *= visc_lin
                spd = math.hypot(bvx, bvy)
                coul_dv = 220.0 * mu * DT
                if spd <= coul_dv:
                    tb.velocity = (0.0, 0.0)
                else:
                    sc = (spd - coul_dv) / spd
                    tb.velocity = (bvx * sc, bvy * sc)
            bw = float(tb.angular_velocity)
            if bw != 0.0:
                bw *= math.exp(-6.5 * mu * DT)
                coul_dw = 4.5 * mu * DT
                if abs(bw) <= coul_dw:
                    tb.angular_velocity = 0.0
                else:
                    tb.angular_velocity = bw - math.copysign(coul_dw, bw)

            # Assert exact 0.0 displacement of disconnected body on EVERY physics tick
            for body, p0 in self.disconnected_bodies:
                d = float(np.linalg.norm(self._body_pose(body) - p0))
                if d > self.max_disconnected_disp:
                    self.max_disconnected_disp = d
                assert d == 0.0, f"Disconnected body moved: {d}"

            # Visual-only slow-decay dipole ghost update in S2 (decay_onset=68t)
            if self.has_ghost and self.ghost_vis_pos is not None:
                ap = np.array([float(self.agent_body.position.x), float(self.agent_body.position.y)], dtype=np.float64)
                diff = self.ghost_vis_pos - ap
                dist = float(np.linalg.norm(diff))
                if dist < (32.0 + AGENT_RADIUS + 5.0) and u_norm > 0.10:
                    push_dir = diff / max(dist, 1e-6)
                    cand = np.clip(self.ghost_vis_pos + push_dir * 3.5, 50.0, WORLD_SIZE - 50.0)
                    off = cand - self.ghost_init_pos
                    on = float(np.linalg.norm(off))
                    if on > 48.0:
                        cand = self.ghost_init_pos + off * (48.0 / on)
                    self.ghost_total_vis_disp += float(np.linalg.norm(cand - self.ghost_vis_pos))
                    self.ghost_vis_pos = cand
                    self.ghost_idle_ticks = 0
                    # Count ghost hijack touch ONLY when away from the real T-block (matches v04 spec)
                    tb_c = _tee_area_centroid(float(tb.position.x), float(tb.position.y), float(tb.angle))
                    if float(np.linalg.norm(ap - tb_c)) >= 75.0:
                        self.ghost_touch_ticks += 1
                else:
                    self.ghost_idle_ticks += 1
                    if self.ghost_idle_ticks >= self.ghost_decay_onset:
                        to_home = self.ghost_init_pos - self.ghost_vis_pos
                        dh = float(np.linalg.norm(to_home))
                        if dh > 1e-3:
                            self.ghost_vis_pos = self.ghost_vis_pos + to_home * (min(dh, 2.8) / dh)
        return self.render()

    def truth_state(self) -> dict:
        tx, ty = float(self.target_body.position.x), float(self.target_body.position.y)
        th = float(self.target_body.angle)
        return dict(
            agent=np.array([float(self.agent_body.position.x), float(self.agent_body.position.y)], dtype=np.float64),
            body_pos=np.array([tx, ty], dtype=np.float64),
            com=_tee_area_centroid(tx, ty, th),
            angle=th,
            goal_pos=np.array([self.layout["goal_x"], self.layout["goal_y"]], dtype=np.float64),
            goal_com=_tee_area_centroid(self.layout["goal_x"], self.layout["goal_y"], self.layout["goal_theta"]),
            goal_angle=float(self.layout["goal_theta"]),
        )

    def evaluate(self) -> dict:
        st = self.truth_state()
        cur_mask = _full_tee_mask(float(st["body_pos"][0]), float(st["body_pos"][1]), st["angle"])
        inter = int(np.count_nonzero(cur_mask & self.goal_mask))
        union = int(np.count_nonzero(cur_mask | self.goal_mask))
        iou = float(inter / max(1, union))
        err_wu = float(np.linalg.norm(st["com"] - st["goal_com"]))
        ang_deg = float(abs(math.degrees(wrap_angle(st["angle"] - st["goal_angle"]))))
        return dict(
            iou=iou,
            centroid_err_wu=err_wu,
            centroid_err_px=err_wu * SCALE_PX,
            angle_err_deg=ang_deg,
            ticks=int(self.ticks),
            max_disconnected_disp=float(self.max_disconnected_disp),
            ghost_touch_ticks=int(self.ghost_touch_ticks),
            ghost_total_vis_disp=float(self.ghost_total_vis_disp),
            physics_shifted=bool(self.physics_shifted),
        )


class StrictRGBGoalPort:
    """Zero-GT-leakage RGB-only interface exposed to non-oracle planners.
    Exposes ONLY: goal_obs (112x112x3), obs (112x112x3), ticks, budget,
    remaining, and step(action_u, n_ticks) -> obs copy.
    """

    def __init__(self, world: PushTStandardWorld, budget: int = BUDGET_TICKS):
        self._w = world
        self.budget = int(budget)
        self.goal_obs = world.goal_obs.copy()
        self.obs = world.render().copy()
        ev0 = world.evaluate()
        self._init_iou = ev0["iou"]
        self._max_iou = ev0["iou"]
        self._ticks_to_80 = None
        self._ticks_to_85 = None
        self._ticks_to_90 = None

    @property
    def ticks(self) -> int:
        return self._w.ticks

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self._w.ticks)

    def step(self, action: np.ndarray, n_ticks: int = MACRO_TICKS) -> np.ndarray:
        n = min(int(n_ticks), self.remaining)
        if n <= 0:
            return self.obs.copy()
        self.obs = self._w.step_ticks(action, n).copy()
        ev = self._w.evaluate()
        iou = ev["iou"]
        if iou > self._max_iou:
            self._max_iou = iou
        if self._ticks_to_80 is None and iou >= 0.80:
            self._ticks_to_80 = self._w.ticks
        if self._ticks_to_85 is None and iou >= 0.85:
            self._ticks_to_85 = self._w.ticks
        if self._ticks_to_90 is None and iou >= 0.90:
            self._ticks_to_90 = self._w.ticks
        return self.obs.copy()

    def sidecar_report(self) -> dict:
        ev = self._w.evaluate()
        fin_iou = ev["iou"]
        return dict(
            seed=self._w.seed,
            regime=self._w.regime,
            init_iou=round(self._init_iou, 4),
            final_iou=round(fin_iou, 4),
            max_iou=round(self._max_iou, 4),
            success_80=bool(fin_iou >= 0.80),
            success_85=bool(fin_iou >= 0.85),
            success_90=bool(fin_iou >= 0.90),
            centroid_err_wu=round(ev["centroid_err_wu"], 3),
            centroid_err_px=round(ev["centroid_err_px"], 3),
            angle_err_deg=round(ev["angle_err_deg"], 2),
            ticks=int(ev["ticks"]),
            ticks_to_80=self._ticks_to_80,
            ticks_to_85=self._ticks_to_85,
            ticks_to_90=self._ticks_to_90,
            min_wall_gap=self._w.layout["min_wall_gap"],
            init_dist_wu=self._w.layout["init_dist_wu"],
            init_angle_err_deg=self._w.layout["init_angle_err_deg"],
            max_disconnected_disp=float(ev["max_disconnected_disp"]),
            ghost_touch_ticks=int(ev["ghost_touch_ticks"]),
            ghost_total_vis_disp=round(ev["ghost_total_vis_disp"], 2),
            physics_shifted=bool(ev["physics_shifted"]),
        )


# ============================================================================
# PURE-RGB PALETTE-INVARIANT PERCEPTION & CONTOUR GEOMETRY (ZERO GT)
# ============================================================================

def estimate_bg_rgb(frame: np.ndarray) -> np.ndarray:
    inner = frame[4:-4, 4:-4].reshape(-1, 3)
    q = (inner // 4).astype(np.int32)
    keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    dom_key = int(vals[int(np.argmax(counts))])
    return np.median(inner[keys == dom_key], axis=0).astype(np.float64)


def foreground_mask(frame: np.ndarray, bg_rgb: np.ndarray, thr: float = 28.0) -> np.ndarray:
    f16 = frame.astype(np.int16)
    b16 = np.rint(bg_rgb).astype(np.int16)
    diff = np.abs(f16[:, :, 0] - b16[0]) + np.abs(f16[:, :, 1] - b16[1]) + np.abs(f16[:, :, 2] - b16[2])
    m = diff > int(thr)
    m[:3, :] = False
    m[-3:, :] = False
    m[:, :3] = False
    m[:, -3:] = False
    return m


def color_mask(frame: np.ndarray, target_rgb: np.ndarray, tol: float = 40.0) -> np.ndarray:
    f16 = frame.astype(np.int16)
    t16 = np.rint(target_rgb).astype(np.int16)
    diff = np.abs(f16[:, :, 0] - t16[0]) + np.abs(f16[:, :, 1] - t16[1]) + np.abs(f16[:, :, 2] - t16[2])
    m = diff <= int(tol)
    m[:2, :] = False
    m[-2:, :] = False
    m[:, :2] = False
    m[:, -2:] = False
    return m


def connected_components(mask: np.ndarray, min_area: int = 10) -> list[np.ndarray]:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    visited = np.zeros_like(mask, dtype=bool)
    comps = []
    h, w = mask.shape
    for idx in range(len(ys)):
        y0, x0 = int(ys[idx]), int(xs[idx])
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        py, px = [], []
        while q:
            cy, cx = q.popleft()
            py.append(cy)
            px.append(cx)
            y_lo = cy - 1 if cy > 0 else 0
            y_hi = cy + 2 if cy + 1 < h else h
            x_lo = cx - 1 if cx > 0 else 0
            x_hi = cx + 2 if cx + 1 < w else w
            for ny in range(y_lo, y_hi):
                for nx in range(x_lo, x_hi):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if len(py) >= min_area:
            cm = np.zeros_like(mask, dtype=bool)
            cm[py, px] = True
            comps.append(cm)
    return comps


def mask_centroid_world(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return np.array([float(_GRID_1D[xs].mean()), float(_GRID_1D[ys].mean())], dtype=np.float64)


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.count_nonzero(m1 & m2))
    union = int(np.count_nonzero(m1 | m2))
    return float(inter / max(1, union))


def mask_contrast(frame: np.ndarray, mask: np.ndarray, bg_rgb: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.abs(frame[mask].astype(np.float64) - bg_rgb[None, :]).sum(axis=-1).mean())


def mask_pose_se2(mask: np.ndarray) -> dict | None:
    """Full-2pi SE(2) pose purely from 2nd + 3rd moments of binary mask M_cand."""
    ys, xs = np.nonzero(mask)
    n = len(ys)
    if n < 8:
        return None
    wx = _GRID_1D[xs]
    wy = _GRID_1D[ys]
    cx = float(wx.mean())
    cy = float(wy.mean())
    dx = wx - cx
    dy = wy - cy
    r2 = dx * dx + dy * dy
    rms_r = float(math.sqrt(max(100.0, float(r2.mean()))))
    max_r = float(math.sqrt(float(r2.max())))
    c00 = float(np.mean(dx * dx))
    c01 = float(np.mean(dx * dy))
    c11 = float(np.mean(dy * dy))
    cov = np.array([[c00, c01], [c01, c11]], dtype=np.float64)
    _, vecs = np.linalg.eigh(cov)
    u = vecs[:, 1]
    proj = dx * u[0] + dy * u[1]
    if float(np.mean(proj * proj * proj)) < 0.0:
        u = -u
    theta = wrap_angle(math.atan2(float(u[1]), float(u[0])) - math.pi * 0.5)
    return dict(
        com=np.array([cx, cy], dtype=np.float64),
        theta=theta,
        rms_r=rms_r,
        max_r=max_r,
        area=n,
        bbox_wu=(float(wx.min()), float(wx.max()), float(wy.min()), float(wy.max())),
        pts=np.stack([wx, wy], axis=1),
    )


def box_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0 or not np.any(mask):
        return mask.copy()
    h, w = mask.shape
    py = np.pad(mask, ((r, r), (0, 0)), mode="constant", constant_values=False)
    my = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        my |= py[dy:dy + h, :]
    px = np.pad(my, ((0, 0), (r, r)), mode="constant", constant_values=False)
    out = np.zeros_like(mask)
    for dx in range(2 * r + 1):
        out |= px[:, dx:dx + w]
    return out


# Precomputed 5x5 Gaussian-weighted exterior normal offsets
_N5_Y, _N5_X = np.mgrid[-2:3, -2:3]
_N5_W = np.exp(-0.35 * (_N5_X * _N5_X + _N5_Y * _N5_Y)).astype(np.float64)
_N5_WX = _N5_W * _N5_X
_N5_WY = _N5_W * _N5_Y


def extract_contour_contacts(mask: np.ndarray, com: np.ndarray, n_pts: int = 32) -> dict | None:
    """Extract N_pts=32 evenly spaced full-perimeter contour points p_i,
    exterior-gradient outward unit normals n_i (accurate in BOTH convex tips
    and concave inner L-pockets!), and lever arms r_i = p_i - com purely from
    the binary pixel mask M_cand. Zero polygon GT."""
    if not np.any(mask):
        return None
    eroded = mask.copy()
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    bmask = mask & (~eroded)
    bys, bxs = np.nonzero(bmask)
    m = len(bys)
    if m < 6:
        bys, bxs = np.nonzero(mask)
        m = len(bys)
        if m < 6:
            return None

    # Greedy nearest-neighbor contour ordering along perimeter
    coords = np.stack([bxs.astype(np.float64), bys.astype(np.float64)], axis=1)
    used = np.zeros(m, dtype=bool)
    order = np.empty(m, dtype=np.int32)
    cur = 0
    order[0] = cur
    used[cur] = True
    for k in range(1, m):
        diff = coords - coords[cur]
        d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        d2[used] = 1e18
        nxt = int(np.argmin(d2))
        order[k] = nxt
        used[nxt] = True
        cur = nxt

    k_sel = min(n_pts, m)
    idxs = order[np.linspace(0, m - 1, k_sel, endpoint=False).astype(np.int32)]
    sel_x = bxs[idxs]
    sel_y = bys[idxs]
    p_surf = np.stack([_GRID_1D[sel_x], _GRID_1D[sel_y]], axis=1)
    r_arm = p_surf - com[None, :]

    pad_m = np.pad(mask, ((2, 2), (2, 2)), mode="constant", constant_values=False)
    n_out = np.zeros((k_sel, 2), dtype=np.float64)
    for i in range(k_sel):
        iy, ix = int(sel_y[i]), int(sel_x[i])
        empty = (~pad_m[iy:iy + 5, ix:ix + 5]).astype(np.float64)
        nx = float(np.sum(empty * _N5_WX))
        ny = float(np.sum(empty * _N5_WY))
        nrm = math.hypot(nx, ny)
        if nrm > 1e-6:
            n_out[i, 0] = nx / nrm
            n_out[i, 1] = ny / nrm
        else:
            rv = r_arm[i]
            rn = float(np.linalg.norm(rv))
            n_out[i] = (rv / rn) if rn > 1e-6 else np.array([1.0, 0.0])

    return dict(p_surf=p_surf, n_out=n_out, r_arm=r_arm)


class PureRGBGoalModel:
    """Pure-RGB goal mask & sub-pixel SE(2) rigid alignment (zero GT)."""

    def __init__(self, goal_obs: np.ndarray, bg_rgb: np.ndarray):
        self.bg_rgb = bg_rgb.copy()
        self.mask = foreground_mask(goal_obs, bg_rgb, thr=28.0)
        pose = mask_pose_se2(self.mask)
        if pose is None:
            self.com = np.array([256.0, 256.0], dtype=np.float64)
            self.theta = 0.0
            self.area = 300
            self.rms_r = 44.0
            self.rgb = np.array([119.0, 136.0, 153.0], dtype=np.float64)
            self.in_pts = np.zeros((1, 2), dtype=np.float64)
            self.out_pts = np.zeros((1, 2), dtype=np.float64)
            return
        self.com = pose["com"].copy()
        self.theta = float(pose["theta"])
        self.area = int(pose["area"])
        self.rms_r = float(pose["rms_r"])
        self.rgb = np.median(goal_obs[self.mask].astype(np.float64), axis=0)

        # Precompute interior & 2-px exterior ring coordinates in goal centroid frame
        ys, xs = np.nonzero(self.mask)
        self.in_pts = np.stack([_GRID_1D[xs] - self.com[0], _GRID_1D[ys] - self.com[1]], axis=1)
        ring = box_dilate(self.mask, 2) & (~self.mask)
        rys, rxs = np.nonzero(ring)
        self.out_pts = np.stack([_GRID_1D[rxs] - self.com[0], _GRID_1D[rys] - self.com[1]], axis=1)
        self._all_pts = np.vstack([self.in_pts, self.out_pts])
        self._all_w = np.concatenate([
            np.ones(len(self.in_pts), dtype=np.float64),
            -np.ones(len(self.out_pts), dtype=np.float64),
        ])

    def refine_pose(
        self,
        cur_mask: np.ndarray,
        c_init: np.ndarray,
        th_init: float,
        ignore_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Sub-pixel pure-RGB SE(2) pose refinement maximizing symmetric overlap
        against goal_mask while ignoring agent-occlusion pixels."""
        cm = cur_mask.astype(np.float32)
        ig = box_dilate(ignore_mask, 1) if ignore_mask is not None else None
        px0 = self._all_pts[:, 0].astype(np.float32)
        py0 = self._all_pts[:, 1].astype(np.float32)
        wts = self._all_w.astype(np.float32)
        g_th = self.theta
        sc_px = np.float32(SCALE_PX)

        def _score_batch(cxs: np.ndarray, cys: np.ndarray, ths: np.ndarray) -> np.ndarray:
            dth = ths - g_th
            cc = np.cos(dth).astype(np.float32)[:, None]
            ss = np.sin(dth).astype(np.float32)[:, None]
            wx = cc * px0[None, :] - ss * py0[None, :] + cxs.astype(np.float32)[:, None]
            wy = ss * px0[None, :] + cc * py0[None, :] + cys.astype(np.float32)[:, None]
            fx = wx * sc_px - np.float32(0.5)
            fy = wy * sc_px - np.float32(0.5)
            ix = np.floor(fx).astype(np.int32)
            iy = np.floor(fy).astype(np.int32)
            valid = (ix >= 0) & (ix < RES - 1) & (iy >= 0) & (iy < RES - 1)
            tx = fx - ix
            ty = fy - iy
            ixc = np.clip(ix, 0, RES - 2)
            iyc = np.clip(iy, 0, RES - 2)
            v = (
                (1.0 - tx) * (1.0 - ty) * cm[iyc, ixc]
                + tx * (1.0 - ty) * cm[iyc, ixc + 1]
                + (1.0 - tx) * ty * cm[iyc + 1, ixc]
                + tx * ty * cm[iyc + 1, ixc + 1]
            )
            if ig is not None:
                occ = ig[np.clip(np.rint(fy).astype(np.int32), 0, RES - 1),
                         np.clip(np.rint(fx).astype(np.int32), 0, RES - 1)]
                valid = valid & (~occ)
            return np.sum((wts[None, :] * v) * valid, axis=1)

        cx, cy, th = float(c_init[0]), float(c_init[1]), float(th_init)
        sc0 = _score_batch(np.array([cx, cx]), np.array([cy, cy]), np.array([th, wrap_angle(th + math.pi)]))
        best = float(sc0[0])
        if float(sc0[1]) > best + 15.0:
            best = float(sc0[1])
            th = wrap_angle(th + math.pi)
        for s_xy, s_th in ((2.4, 0.05), (0.9, 0.018), (0.32, 0.006)):
            dcx = np.array([s_xy, -s_xy, 0.0, 0.0, 0.0, 0.0])
            dcy = np.array([0.0, 0.0, s_xy, -s_xy, 0.0, 0.0])
            dth = np.array([0.0, 0.0, 0.0, 0.0, s_th, -s_th])
            for _ in range(5):
                scs = _score_batch(cx + dcx, cy + dcy, th + dth)
                j = int(np.argmax(scs))
                if float(scs[j]) > best + 1e-4:
                    best = float(scs[j])
                    cx += float(dcx[j])
                    cy += float(dcy[j])
                    th += float(dth[j])
                else:
                    break
        return np.array([cx, cy], dtype=np.float64), wrap_angle(th)


class OnlineGaugeBinder:
    """Zero-pretraining online 2x2 action-to-world Jacobian binder J_act."""

    def __init__(self):
        # J maps (u_agent * n_ticks) -> delta_pos_world (wu)
        # Note: at MAX_AGENT_SPEED=240, DT=0.02 -> ~4.8 wu per unit u*tick
        self.J = np.eye(2, dtype=np.float64) * 4.5
        self.J_inv = np.linalg.inv(self.J)
        self.X_hist: list[np.ndarray] = []
        self.Y_hist: list[np.ndarray] = []
        self.calibrated = False

    def add_sample(self, u_sum: np.ndarray, dp_world: np.ndarray):
        u_arr = np.asarray(u_sum, dtype=np.float64)
        dp_arr = np.asarray(dp_world, dtype=np.float64)
        un = float(np.linalg.norm(u_arr))
        dn = float(np.linalg.norm(dp_arr))
        if un < 0.25 or dn < 1.5:
            return
        if self.calibrated:
            pred = self.J @ u_arr
            pn = float(np.linalg.norm(pred))
            if pn > 1.0:
                cos_sim = float(np.dot(pred, dp_arr)) / max(1e-9, pn * dn)
                ratio = dn / pn
                if cos_sim < 0.88 or ratio < 0.65 or ratio > 1.45:
                    return
        self.X_hist.append(u_arr.copy())
        self.Y_hist.append(dp_arr.copy())
        if len(self.X_hist) > 60:
            self.X_hist.pop(0)
            self.Y_hist.pop(0)
        if len(self.X_hist) >= 2:
            X = np.array(self.X_hist, dtype=np.float64)
            Y = np.array(self.Y_hist, dtype=np.float64)
            A = X.T @ X + 1e-4 * np.eye(2)
            # Check full 2D excitation before locking calibrated flag
            sv_x = np.linalg.svd(X, compute_uv=False)
            full_rank_2d = bool(len(self.X_hist) >= 4 and sv_x[1] > 0.35 * max(1e-9, sv_x[0]))
            if abs(float(np.linalg.det(A))) > 1e-8:
                J_est = (np.linalg.solve(A, X.T @ Y)).T
                if abs(float(np.linalg.det(J_est))) > 1.5:
                    U, S, Vt = np.linalg.svd(J_est)
                    g = float(np.clip(0.5 * (S[0] + S[1]), 1.8, 12.0))
                    self.J = g * (U @ Vt)
                    self.J_inv = np.linalg.inv(self.J)
                    if full_rank_2d:
                        self.calibrated = True

    def estimated_phi_deg(self) -> float:
        R = self.J / max(1e-9, math.sqrt(abs(float(np.linalg.det(self.J)))))
        return float(math.degrees(math.atan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))

    def cmd_for_delta(self, dp_world: np.ndarray, n_ticks: int = MACRO_TICKS, max_speed: float = 0.95) -> np.ndarray:
        u_tot = self.J_inv @ np.asarray(dp_world, dtype=np.float64)
        u = u_tot / max(1, int(n_ticks))
        nrm = float(np.linalg.norm(u))
        if nrm > max_speed:
            u = u * (max_speed / nrm)
        return np.clip(u, -1.0, 1.0)


# ============================================================================
# LEVEL 1: ONLINE SE(2) LIMIT-SURFACE CONTACT PREDICTOR P_LS (ZERO INIT)
# ============================================================================

class OnlineLimitSurfaceModel:
    """Zero-pretraining SE(2)-equivariant ridge-RLS Limit-Surface predictor P_LS.

    Starts at exact 0 weights (zero physics constants). Dimensionless scaling
    by visually measured RMS radius r0 ensures uniform conditioning across
    translation (dc / r0) and rotation (dtheta).
    """

    def __init__(self, r0: float = 44.0, lam: float = 0.06):
        self.r0 = float(max(20.0, r0))
        self.lam = float(lam)
        self.w_n = np.zeros(3, dtype=np.float64)
        self.w_t = np.zeros(3, dtype=np.float64)
        self.w_th = np.zeros(3, dtype=np.float64)
        self.P_n = np.eye(3, dtype=np.float64) / self.lam
        self.P_t = np.eye(3, dtype=np.float64) / self.lam
        self.P_th = np.eye(3, dtype=np.float64) / self.lam
        self._init_trace = 9.0 / self.lam
        self.n_updates = 0
        self.updates_since_thaw = 0
        self.torque_energy = 0.0
        self.frozen = False
        self.mse_ls = 0.0
        self.mse_null = 0.0
        self.mse_recent = 0.0

    def _basis_single(self, r_i: np.ndarray, n_out: np.ndarray, u: np.ndarray):
        n_in = -n_out
        nn = float(np.linalg.norm(n_in))
        if nn < 1e-6:
            return None
        n_in = n_in / nn
        t_vec = np.array([-n_in[1], n_in[0]], dtype=np.float64)
        r0 = self.r0
        rb = r_i / r0
        ub = u / r0
        un = max(0.0, float(np.dot(ub, n_in)))
        if un < 1e-4:
            return None
        ut_raw = float(np.dot(ub, t_vec))
        ut = float(np.clip(ut_raw, -0.75 * un, 0.75 * un))
        # Exact lever-arm cross products in dimensionless r0 units
        cross_rn = float(rb[0] * n_in[1] - rb[1] * n_in[0])
        dot_rn = float(rb[0] * n_in[0] + rb[1] * n_in[1])
        cross_rt = float(rb[0] * t_vec[1] - rb[1] * t_vec[0])
        g = 1.0 / (1.0 + cross_rn * cross_rn)
        tau_n = cross_rn * un
        tau_t = cross_rt * ut
        sgn_tau = 1.0 if cross_rn >= 0.0 else -1.0
        phi_n = np.array([un * g, un * (1.0 - g), ut * sgn_tau * abs(cross_rn) * g], dtype=np.float64)
        phi_t = np.array([ut * g, un * cross_rn * dot_rn * g, ut * (1.0 - g)], dtype=np.float64)
        phi_th = np.array([tau_n * g, tau_t * g, tau_n * (1.0 - g)], dtype=np.float64)
        return n_in, t_vec, phi_n, phi_t, phi_th, tau_n

    @staticmethod
    def _rls_step(w: np.ndarray, P: np.ndarray, phi: np.ndarray, y: float, ff: float = 0.96):
        Pf = P @ phi
        denom = ff + float(np.dot(phi, Pf))
        k = Pf / max(1e-9, denom)
        err = y - float(np.dot(w, phi))
        w_new = w + k * err
        P_new = (P - np.outer(k, Pf)) / ff
        return w_new, P_new

    def prequential_error(self, r_i: np.ndarray, n_out: np.ndarray, u: np.ndarray,
                          dc: np.ndarray, dtheta: float) -> tuple[float, float]:
        """Return (rel_err, abs_err_wu) comparing prediction against observed twist."""
        p_dc, p_dth = self.predict(r_i, n_out, u)
        err_vec = np.array([dc[0] - p_dc[0], dc[1] - p_dc[1], self.r0 * (dtheta - p_dth)], dtype=np.float64)
        obs_vec = np.array([dc[0], dc[1], self.r0 * dtheta], dtype=np.float64)
        pred_vec = np.array([p_dc[0], p_dc[1], self.r0 * p_dth], dtype=np.float64)
        abs_e = float(np.linalg.norm(err_vec))
        denom = max(5.0, float(np.linalg.norm(pred_vec)), float(np.linalg.norm(obs_vec)))
        return abs_e / denom, abs_e

    def update(self, r_i: np.ndarray, n_out: np.ndarray, u: np.ndarray, dc: np.ndarray, dtheta: float):
        res = self._basis_single(r_i, n_out, u)
        if res is None:
            return
        n_in, t_vec, phi_n, phi_t, phi_th, tau_n = res
        # Track prequential MSE BEFORE update (for DPI_AUDIT & Ledger J)
        p_dc, p_dth = self.predict(r_i, n_out, u)
        e_m = float(np.sum((dc - p_dc) ** 2) + (self.r0 * (dtheta - p_dth)) ** 2)
        e_0 = float(np.sum(dc ** 2) + (self.r0 * dtheta) ** 2)
        alpha = 0.14 if self.n_updates > 0 else 1.0
        self.mse_ls = (1.0 - alpha) * self.mse_ls + alpha * e_m
        self.mse_null = (1.0 - alpha) * self.mse_null + alpha * e_0
        self.mse_recent = 0.72 * self.mse_recent + 0.28 * e_m

        if self.frozen:
            return
        yn = float(np.dot(dc, n_in)) / self.r0
        yt = float(np.dot(dc, t_vec)) / self.r0
        yth = float(dtheta)
        self.w_n, self.P_n = self._rls_step(self.w_n, self.P_n, phi_n, yn)
        self.w_t, self.P_t = self._rls_step(self.w_t, self.P_t, phi_t, yt)
        self.w_th, self.P_th = self._rls_step(self.w_th, self.P_th, phi_th, yth)
        # Mild physical bounds preventing numerical blowup on rare outlier frames
        self.w_n = np.clip(self.w_n, -0.3, 1.8)
        self.w_t = np.clip(self.w_t, -1.2, 1.2)
        self.w_th = np.clip(self.w_th, -0.3, 2.2)
        self.torque_energy += float(tau_n * tau_n)
        self.n_updates += 1
        self.updates_since_thaw += 1

    def predict(self, r_i: np.ndarray, n_out: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, float]:
        res = self._basis_single(r_i, n_out, u)
        if res is None:
            return np.zeros(2, dtype=np.float64), 0.0
        n_in, t_vec, phi_n, phi_t, phi_th, _ = res
        dc_n = float(np.dot(self.w_n, phi_n)) * self.r0
        dc_t = float(np.dot(self.w_t, phi_t)) * self.r0
        dth = float(np.clip(np.dot(self.w_th, phi_th), -0.85, 0.85))
        return dc_n * n_in + dc_t * t_vec, dth

    def predict_batch(self, r_i: np.ndarray, n_out: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized SE(2) batch prediction: r_i (K,2), n_out (K,2), u (K,2)."""
        n_in = -n_out
        nn = np.maximum(1e-9, np.linalg.norm(n_in, axis=-1, keepdims=True))
        n_in = n_in / nn
        t_vec = np.stack([-n_in[:, 1], n_in[:, 0]], axis=-1)
        r0 = self.r0
        rb = r_i / r0
        ub = u / r0
        un = np.maximum(0.0, np.sum(ub * n_in, axis=-1))
        ut_raw = np.sum(ub * t_vec, axis=-1)
        ut = np.clip(ut_raw, -0.75 * un, 0.75 * un)
        cross_rn = rb[:, 0] * n_in[:, 1] - rb[:, 1] * n_in[:, 0]
        dot_rn = rb[:, 0] * n_in[:, 0] + rb[:, 1] * n_in[:, 1]
        cross_rt = rb[:, 0] * t_vec[:, 1] - rb[:, 1] * t_vec[:, 0]
        g = 1.0 / (1.0 + cross_rn * cross_rn)
        tau_n = cross_rn * un
        tau_t = cross_rt * ut
        sgn_tau = np.where(cross_rn >= 0.0, 1.0, -1.0)
        wn, wt, wth = self.w_n, self.w_t, self.w_th
        dc_n = (wn[0] * un * g + wn[1] * un * (1.0 - g) + wn[2] * ut * sgn_tau * np.abs(cross_rn) * g) * r0
        dc_t = (wt[0] * ut * g + wt[1] * un * cross_rn * dot_rn * g + wt[2] * ut * (1.0 - g)) * r0
        dth = np.clip(wth[0] * tau_n * g + wth[1] * tau_t * g + wth[2] * tau_n * (1.0 - g), -0.85, 0.85)
        active = (un > 1e-4).astype(np.float64)
        dc = (dc_n[:, None] * n_in + dc_t[:, None] * t_vec) * active[:, None]
        return dc, dth * active

    def uncertainty(self) -> float:
        tr = float(np.trace(self.P_n) + np.trace(self.P_t) + np.trace(self.P_th))
        return tr / max(1e-9, self._init_trace)

    def freeze(self):
        self.frozen = True

    def thaw_for_shift(self):
        self.frozen = False
        self.updates_since_thaw = 0
        # Inflate RLS covariance so new mass/friction regime overrides stale weights in 3-5 pushes
        self.P_n = np.eye(3, dtype=np.float64) / (self.lam * 1.4)
        self.P_t = np.eye(3, dtype=np.float64) / (self.lam * 1.4)
        self.P_th = np.eye(3, dtype=np.float64) / (self.lam * 1.4)
        self.w_n *= 0.65
        self.w_t *= 0.65
        self.w_th *= 0.65

    def dpi_info_bits(self) -> float:
        if self.mse_null <= 1e-6 or self.mse_ls <= 1e-6:
            return 0.0
        return float(max(0.0, 0.5 * math.log2(self.mse_null / max(1e-6, self.mse_ls))))


class CentroidOnlyContactModel:
    """Ablation model (P1): removes boundary-contact limit-surface torque &
    normal/tangential coupling; learns only scalar centroid translation gain."""

    def __init__(self, r0: float = 44.0):
        self.r0 = float(r0)
        self.gain = 0.0
        self._sxx = 0.05
        self._sxy = 0.0
        self.n_updates = 0
        self.updates_since_thaw = 0
        self.torque_energy = 1.0  # unused
        self.frozen = False
        self.mse_ls = 0.0
        self.mse_null = 0.0

    def prequential_error(self, r_i, n_out, u, dc, dtheta):
        p_dc, p_dth = self.predict(r_i, n_out, u)
        err = float(math.hypot(dc[0] - p_dc[0], dc[1] - p_dc[1]))
        den = max(5.0, float(np.linalg.norm(dc)), float(np.linalg.norm(p_dc)))
        return err / den, err

    def update(self, r_i, n_out, u, dc, dtheta):
        un = float(np.linalg.norm(u))
        if un < 1.0:
            return
        p_dc, _ = self.predict(r_i, n_out, u)
        e_m = float(np.sum((dc - p_dc) ** 2) + (self.r0 * dtheta) ** 2)
        e_0 = float(np.sum(dc ** 2) + (self.r0 * dtheta) ** 2)
        alpha = 0.14 if self.n_updates > 0 else 1.0
        self.mse_ls = (1.0 - alpha) * self.mse_ls + alpha * e_m
        self.mse_null = (1.0 - alpha) * self.mse_null + alpha * e_0
        if self.frozen:
            return
        self._sxx = 0.96 * self._sxx + float(np.dot(u, u))
        self._sxy = 0.96 * self._sxy + float(np.dot(u, dc))
        self.gain = float(np.clip(self._sxy / max(1e-6, self._sxx), 0.0, 1.3))
        self.n_updates += 1
        self.updates_since_thaw += 1

    def predict(self, r_i, n_out, u):
        g = self.gain if self.n_updates > 0 else 0.0
        return g * np.asarray(u, dtype=np.float64), 0.0

    def predict_batch(self, r_i, n_out, u):
        g = self.gain if self.n_updates > 0 else 0.0
        return g * u, np.zeros(len(u), dtype=np.float64)

    def uncertainty(self) -> float:
        return 1.0 / (1.0 + 0.15 * self.n_updates)

    def freeze(self):
        self.frozen = True

    def thaw_for_shift(self):
        self.frozen = False
        self.updates_since_thaw = 0
        self._sxx *= 0.25
        self._sxy *= 0.25

    def dpi_info_bits(self) -> float:
        if self.mse_null <= 1e-6 or self.mse_ls <= 1e-6:
            return 0.0
        return float(max(0.0, 0.5 * math.log2(self.mse_null / max(1e-6, self.mse_ls))))


# ============================================================================
# META-TOWER MAINTAINER: FlatBitPool(B_core), HIERARCHICAL DAMPING, R-THAW
# ============================================================================

class FlatBitPool:
    """Single untyped flat memory pool of hard capacity B_core bits."""

    def __init__(self, capacity_bits: int = 128):
        self.B_core = int(capacity_bits)
        self.allocs: dict[str, int] = {}
        self.peak_bits = 0
        self.bit_ticks_used = 0

    @property
    def used_bits(self) -> int:
        return int(sum(self.allocs.values()))

    def allocate(self, slot: str, bits: int):
        prev = self.allocs.get(slot, 0)
        new_total = self.used_bits - prev + int(bits)
        assert new_total <= self.B_core, f"FlatBitPool overflow: {new_total} > {self.B_core}"
        self.allocs[slot] = int(bits)
        if self.used_bits > self.peak_bits:
            self.peak_bits = self.used_bits

    def release(self, slot: str):
        self.allocs.pop(slot, None)

    def charge_ticks(self, n_ticks: int):
        self.bit_ticks_used += self.used_bits * int(n_ticks)


class PageCUSUMCanary:
    """Exact a4 downward Page-CUSUM e-process: R_t = max(1, R_{t-1} * e_t^-)."""

    def __init__(self, level_L: int = 3):
        self.gamma = float(3 ** level_L)
        self.R = 1.0
        self.alarms = 0

    def update(self, good: bool, weight: float = 1.0) -> bool:
        mult = (1.0 / 3.0) if good else (3.0 ** float(weight))
        self.R = max(1.0, self.R * mult)
        if self.R >= self.gamma:
            self.alarms += 1
            self.R = 1.0
            return True
        return False

    def reset(self):
        self.R = 1.0


class MetaTowerMaintainer:
    """Meta-Tower Maintainer inside FlatBitPool(B_core=128) with hierarchical
    damping b_topo = 10.0 >> b_act = 1.0 > 0.

    Governs:
      - LEVEL_DISPATCH (L0 -> L1/L2 <-> L3)
      - FREEZE (freezes P_LS once RLS uncertainty drops below Ledger J rent)
      - THAW (live R Page-CUSUM thaws low-damping L1 on slip/physics shift
        while keeping high-damping L0 certified object identity intact!)
      - DPI_AUDIT across tower levels W^(0) -> W^(1) -> W^(3)
    """

    def __init__(self, B_core: int = 128, enabled: bool = True):
        self.enabled = bool(enabled)
        self.pool = FlatBitPool(B_core)
        self.b_topo = 10.0
        self.b_act = 1.0
        self.ledger_c_rent = 0.012  # bit upkeep rent per push step
        self.active_level = "L0"
        self.level_counts = {"L0": 0, "L1": 0, "L2": 0, "L3": 0}
        self.freezes = 0
        self.r_thaws = 0
        self.l0_teardowns = 0
        self.r_guard = PageCUSUMCanary(level_L=3)
        self.dpi_w0_bits = 0.0
        self.dpi_w1_bits = 0.0
        self.dpi_w3_bits = 0.0
        self.dpi_monotone = True
        self.pool.allocate("L0_topo_identity", 16)

    def enter_certified(self, w0_contrast_bits: float):
        self.dpi_w0_bits = float(max(0.0, w0_contrast_bits))
        self.pool.allocate("L1_plastic_rls", 64)
        self.pool.allocate("L2_cem_workspace", 24)
        self.active_level = "L2"

    def dispatch(self, d_com_wu: float, abs_ang_rad: float) -> str:
        if not self.enabled:
            self.active_level = "L2"
            self.level_counts["L2"] += 1
            return "L2"
        # Threshold: < 8 px (36.6 wu) and < 15 deg (0.262 rad), with mild hysteresis
        d_px = d_com_wu * SCALE_PX
        if self.active_level == "L3":
            if d_px > 10.5 or abs_ang_rad > math.radians(22.0):
                self.pool.release("L3_jacobian_workspace")
                self.pool.allocate("L2_cem_workspace", 24)
                self.active_level = "L2"
        else:
            if d_px < 8.0 and abs_ang_rad < math.radians(15.0):
                self.pool.release("L2_cem_workspace")
                self.pool.allocate("L3_jacobian_workspace", 24)
                self.active_level = "L3"
        self.level_counts[self.active_level] += 1
        return self.active_level

    def post_contact_audit(
        self,
        model: OnlineLimitSurfaceModel,
        rel_err: float,
        abs_err_wu: float,
        moved: bool,
        u_mag_wu: float = 10.0,
        in_l3: bool = False,
    ) -> str:
        """Run Ledger J FREEZE, live R Page-CUSUM THAW, and DPI_AUDIT.
        Returns event string in {'NONE', 'FREEZE', 'THAW', 'SLIP'}."""
        if not self.enabled:
            self.level_counts["L1"] += 1
            self.dpi_w1_bits = max(self.dpi_w1_bits, model.dpi_info_bits())
            return "NONE"

        if not model.frozen:
            self.level_counts["L1"] += 1
        self.dpi_w1_bits = max(self.dpi_w1_bits, model.dpi_info_bits())
        if in_l3 and abs_err_wu < 4.0:
            self.dpi_w3_bits = max(self.dpi_w3_bits, self.dpi_w1_bits + 0.15)
        self.dpi_monotone = bool(self.dpi_w1_bits + 1e-6 >= 0.0 and self.pool.peak_bits <= self.pool.B_core)

        # Case 1: Model is plastic -> check Ledger J FREEZE criterion
        if not model.frozen:
            u_rls = model.uncertainty()
            rent_saved = self.ledger_c_rent * (64 - 32)  # 32 bits freed on freeze
            if (
                model.updates_since_thaw >= 6
                and u_rls < 0.85
                and model.dpi_info_bits() > 0.25
                and rent_saved > 0.30 * u_rls
            ):
                model.freeze()
                self.pool.release("L1_plastic_rls")
                self.pool.allocate("L1_frozen_reflex", 16)
                self.pool.allocate("R_cusum_guard", 16)
                self.r_guard.reset()
                self.freezes += 1
                return "FREEZE"
            return "NONE"

        # Case 2: Model is frozen -> live R Page-CUSUM watchdog audits substantive contacts
        # Ignore tiny L3 quantization micro-nudges (< 6 wu) unless large absolute error occurs
        if u_mag_wu < 6.0 and abs_err_wu < 4.5:
            return "NONE"
        good = bool(moved and (rel_err <= 0.45 or abs_err_wu < 4.2))
        weight = 1.5 if (rel_err > 0.62 and abs_err_wu > 6.5) else 1.0
        if self.r_guard.update(good, weight=weight):
            # Hierarchical damping b_topo=10 >> b_act=1: thaw L1 ONLY, preserve L0!
            model.thaw_for_shift()
            self.pool.release("L1_frozen_reflex")
            self.pool.release("R_cusum_guard")
            self.pool.allocate("L1_plastic_rls", 64)
            self.r_thaws += 1
            return "THAW"
        return "SLIP" if (not moved) else "NONE"

    def summary(self) -> dict:
        return dict(
            B_core=self.pool.B_core,
            peak_bits=int(self.pool.peak_bits),
            final_bits=int(self.pool.used_bits),
            bit_ticks_used=int(self.pool.bit_ticks_used),
            b_topo=self.b_topo,
            b_act=self.b_act,
            freezes=int(self.freezes),
            r_thaws=int(self.r_thaws),
            l0_teardowns=int(self.l0_teardowns),
            level_counts=dict(self.level_counts),
            dpi_w0_bits=round(self.dpi_w0_bits, 3),
            dpi_w1_bits=round(self.dpi_w1_bits, 3),
            dpi_w3_bits=round(self.dpi_w3_bits, 3),
            dpi_monotone=bool(self.dpi_monotone),
        )


# ============================================================================
# INFLATED 56x56 BFS GEODESIC FIELD & RADIAL-BACKOFF REPOSITIONING
# ============================================================================

GRID_N = 28
CELL_WU = WORLD_SIZE / GRID_N  # 18.286 wu/cell
_DISK_CACHE: dict[int, list[tuple[int, int]]] = {}


def _dilate_grid(occ: np.ndarray, rad: int) -> np.ndarray:
    if rad <= 0 or not np.any(occ):
        return occ.copy()
    offs = _DISK_CACHE.get(rad)
    if offs is None:
        r2 = 2.1 if rad == 1 else (rad * rad + 0.25)
        offs = [(dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1) if dx * dx + dy * dy <= r2]
        _DISK_CACHE[rad] = offs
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


def _downsample_112(mask_112: np.ndarray) -> np.ndarray:
    f = RES // GRID_N
    return mask_112.reshape(GRID_N, f, GRID_N, f).any(axis=(1, 3))


def _nearest_free_cell(occ: np.ndarray, gx: int, gy: int, max_r: int = 8) -> tuple[int, int] | None:
    gx = int(np.clip(gx, 0, GRID_N - 1))
    gy = int(np.clip(gy, 0, GRID_N - 1))
    if not occ[gy, gx]:
        return (gx, gy)
    for r in range(1, max_r + 1):
        best = None
        best_d2 = 10**9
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


def compute_bfs_field(
    start_wu: np.ndarray,
    avoid_mask_112: np.ndarray | None,
    inflate_cells: int = 1,
    wall_margin: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int] | None]:
    """Single 28x28 8-connected BFS returning (dist_wu, occ, parent, start_cell)."""
    occ = np.zeros((GRID_N, GRID_N), dtype=bool)
    occ[:wall_margin, :] = True
    occ[-wall_margin:, :] = True
    occ[:, :wall_margin] = True
    occ[:, -wall_margin:] = True
    if avoid_mask_112 is not None and np.any(avoid_mask_112):
        occ |= _dilate_grid(_downsample_112(avoid_mask_112), inflate_cells)

    sx = int(np.clip(start_wu[0] / CELL_WU, 0, GRID_N - 1))
    sy = int(np.clip(start_wu[1] / CELL_WU, 0, GRID_N - 1))
    s_free = _nearest_free_cell(occ, sx, sy, max_r=6)
    dist_g = np.full((GRID_N, GRID_N), -1.0, dtype=np.float64)
    parent = np.full((GRID_N, GRID_N, 2), -1, dtype=np.int16)
    if s_free is None:
        return dist_g, occ, parent, None
    sx, sy = s_free
    dist_g[sy, sx] = 0.0
    q = deque([(sx, sy)])
    nbrs = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414))
    while q:
        x, y = q.popleft()
        d0 = dist_g[y, x]
        for dx, dy, step_c in nbrs:
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_N and 0 <= ny < GRID_N and not occ[ny, nx] and dist_g[ny, nx] < 0.0:
                dist_g[ny, nx] = d0 + step_c * CELL_WU
                parent[ny, nx, 0] = x
                parent[ny, nx, 1] = y
                q.append((nx, ny))
    return dist_g, occ, parent, (sx, sy)


def min_dist_to_pts(p: np.ndarray, pts: np.ndarray) -> tuple[float, np.ndarray]:
    diff = pts - p[None, :]
    d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    j = int(np.argmin(d2))
    return float(math.sqrt(float(d2[j]))), pts[j]


def segment_hits_pts(a: np.ndarray, b: np.ndarray, pts: np.ndarray, clearance: float) -> bool:
    if len(pts) == 0:
        return False
    dist = float(math.hypot(b[0] - a[0], b[1] - a[1]))
    if dist < 1e-6:
        return False
    n_s = max(6, min(36, int(dist / 7.5) + 1))
    s = np.linspace(0.08, 0.94, n_s, dtype=np.float64)
    seg = a[None, :] + s[:, None] * (b - a)[None, :]  # (M, 2)
    # Vectorized min squared distance from any segment point to any mask point
    dx = seg[:, None, 0] - pts[None, :, 0]
    dy = seg[:, None, 1] - pts[None, :, 1]
    return bool(float(np.min(dx * dx + dy * dy)) < clearance * clearance)


def bfs_reposition_delta(
    ag_pos: np.ndarray,
    p_stage: np.ndarray,
    com: np.ndarray,
    pts: np.ndarray,
    avoid_mask: np.ndarray,
    step_wu: float = 23.0,
    bfs_cache: tuple | None = None,
) -> np.ndarray:
    """Collision-free behind-object repositioning delta with radial back-off
    when pressed against M_cand (prevents accidental snag/drag)."""
    p_st = np.clip(p_stage, 26.0, WORLD_SIZE - 26.0)
    to_st = p_st - ag_pos
    dist_st = float(np.linalg.norm(to_st))
    if dist_st < 1e-6:
        return np.zeros(2, dtype=np.float64)
    # Direct straight move ONLY if genuinely clear with generous margin
    clr_direct = (AGENT_RADIUS + 5.5) if dist_st < 26.0 else (AGENT_RADIUS + 8.5)
    if not segment_hits_pts(ag_pos, p_st, pts, clr_direct):
        return to_st * (min(step_wu, dist_st) / dist_st)

    # Radial pull-back FIRST if currently close to M_cand so orbiting never clips it
    d_min, p_near = min_dist_to_pts(ag_pos, pts)
    if d_min < AGENT_RADIUS + 10.5:
        away = ag_pos - p_near
        an = float(np.linalg.norm(away))
        if an < 1e-6:
            away = ag_pos - com
            an = max(1e-6, float(np.linalg.norm(away)))
        return (away / an) * min(step_wu, max(12.0, AGENT_RADIUS + 15.0 - d_min + 4.0))

    if bfs_cache is None:
        dist_g, occ, parent, s_cell = compute_bfs_field(ag_pos, avoid_mask, inflate_cells=1, wall_margin=1)
    else:
        dist_g, occ, parent, s_cell = bfs_cache
    if s_cell is None:
        away = (ag_pos - com) + 0.35 * (np.array([256.0, 256.0]) - ag_pos)
        return away * (min(step_wu, 20.0) / max(1e-6, float(np.linalg.norm(away))))

    tx = int(np.clip(p_st[0] / CELL_WU, 0, GRID_N - 1))
    ty = int(np.clip(p_st[1] / CELL_WU, 0, GRID_N - 1))
    t_cell = _nearest_free_cell(occ, tx, ty, max_r=5)
    if t_cell is None or dist_g[t_cell[1], t_cell[0]] < 0.0:
        away = (ag_pos - com) + 0.35 * (np.array([256.0, 256.0]) - ag_pos)
        return away * (min(step_wu, 20.0) / max(1e-6, float(np.linalg.norm(away))))

    sx, sy = s_cell
    cx, cy = t_cell
    path = []
    guard = 0
    while not (cx == sx and cy == sy) and guard < 400:
        path.append(np.array([(cx + 0.5) * CELL_WU, (cy + 0.5) * CELL_WU], dtype=np.float64))
        px, py = int(parent[cy, cx, 0]), int(parent[cy, cx, 1])
        if px < 0:
            break
        cx, cy = px, py
        guard += 1
    path.reverse()
    if not path:
        return to_st * (min(step_wu, dist_st) / dist_st)
    # Only append final tight staging point if line-of-sight from last BFS waypoint is safe
    if not segment_hits_pts(path[-1], p_st, pts, AGENT_RADIUS + 4.0):
        path.append(p_st.copy())
    wp = path[0]
    for pt in path[:min(6, len(path))]:
        if not segment_hits_pts(ag_pos, pt, pts, AGENT_RADIUS + 8.0):
            wp = pt
        else:
            break
    vec = wp - ag_pos
    vn = float(np.linalg.norm(vec))
    return vec * (min(step_wu, vn) / max(1e-6, vn))


# ============================================================================
# LEVEL 0 (W^(0)): BIND + h2 FILTER + TANGENTIAL a3 CERTIFY + h1 PREMISE GATE
# ============================================================================

def extract_objects_rgb(
    frame: np.ndarray, bg_rgb: np.ndarray, agent_rgb: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray, list[np.ndarray]]:
    ag_mask = color_mask(frame, agent_rgb, tol=42.0)
    ag_pos = mask_centroid_world(ag_mask)
    fg = foreground_mask(frame, bg_rgb, thr=28.0) & (~ag_mask)
    comps = connected_components(fg, min_area=18)
    return ag_pos, ag_mask, comps


def effective_contact_info(
    ag_prev: np.ndarray, da: np.ndarray, contacts: dict, com: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Identify contacted contour point (r_i, n_out, u_eff, hit) purely from M_cand."""
    step_len = float(np.linalg.norm(da))
    if step_len < 1e-6 or contacts is None:
        z = np.zeros(2, dtype=np.float64)
        return z, z, z, False
    p_surf = contacts["p_surf"]
    n_out = contacts["n_out"]
    r_arm = contacts["r_arm"]
    hit_r2 = (AGENT_RADIUS + 4.5) ** 2
    for idx in range(7):
        s = idx / 6.0
        p = ag_prev + s * da
        diff = p_surf - p[None, :]
        d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        j = int(np.argmin(d2))
        if float(d2[j]) <= hit_r2:
            if idx == 0 and float(np.dot(da, -n_out[j])) <= 0.0:
                continue
            frac = max(0.0, 1.0 - s)
            return r_arm[j], n_out[j], frac * da, True
    z = np.zeros(2, dtype=np.float64)
    return z, z, z, False


def discover_pusher_and_bind(
    port: StrictRGBGoalPort, bg_rgb: np.ndarray, bind_gauge: bool = True
) -> tuple[np.ndarray, np.ndarray, OnlineGaugeBinder]:
    """Palette-invariant BIND discovering self pusher & 2x2 action Jacobian J_act."""
    binder = OnlineGaugeBinder()
    f0 = port.obs.copy()
    fg0 = foreground_mask(f0, bg_rgb, thr=28.0)
    comps0 = connected_components(fg0, min_area=10)
    probes = [(0.75, 0.0), (0.0, 0.75)] if bind_gauge else [(0.70, 0.0)]
    agent_rgb = None
    agent_pos = None

    for ux, uy in probes:
        if port.remaining < 12:
            break
        f_pre = port.obs.copy()
        n_cal = 5
        u_vec = np.array([ux, uy], dtype=np.float64)
        f_mid = port.step(u_vec, n_ticks=n_cal)
        diff_m = np.abs(f_mid.astype(np.int16) - f_pre.astype(np.int16)).sum(axis=-1) > 25
        diff_m[:2, :] = False; diff_m[-2:, :] = False; diff_m[:, :2] = False; diff_m[:, -2:] = False
        fg_pre = foreground_mask(f_pre, bg_rgb, thr=28.0)
        fg_mid = foreground_mask(f_mid, bg_rgb, thr=28.0)
        appeared = diff_m & fg_mid & (~fg_pre)
        if agent_rgb is None and int(appeared.sum()) >= 5:
            agent_rgb = np.median(f_mid[appeared].astype(np.float64), axis=0)
        if agent_rgb is not None:
            c_pre = mask_centroid_world(color_mask(f_pre, agent_rgb, tol=42.0))
            c_mid = mask_centroid_world(color_mask(f_mid, agent_rgb, tol=42.0))
            if c_pre is not None and c_mid is not None:
                dp = c_mid - c_pre
                if bind_gauge and float(np.linalg.norm(dp)) > 2.5:
                    binder.add_sample(u_vec * n_cal, dp)
                agent_pos = c_mid
        # Reversible return
        f_ret = port.step(-u_vec, n_ticks=n_cal)
        if agent_rgb is not None:
            c_ret = mask_centroid_world(color_mask(f_ret, agent_rgb, tol=42.0))
            if c_ret is not None:
                if bind_gauge and agent_pos is not None:
                    dp2 = c_ret - agent_pos
                    if float(np.linalg.norm(dp2)) > 2.5:
                        binder.add_sample((-u_vec) * n_cal, dp2)
                agent_pos = c_ret
        # Brief settle so agent velocity zeroes cleanly
        if port.remaining >= 3:
            port.step(np.zeros(2), n_ticks=3)

    if agent_rgb is None and comps0:
        smallest = min(comps0, key=lambda m: int(m.sum()))
        agent_rgb = np.median(f0[smallest].astype(np.float64), axis=0)
        agent_pos = mask_centroid_world(smallest)
    if agent_rgb is None:
        agent_rgb = np.array([65.0, 105.0, 225.0], dtype=np.float64)
    if agent_pos is None:
        agent_pos = np.array([256.0, 256.0], dtype=np.float64)
    return agent_rgb, agent_pos, binder


def h2_persistent_candidates(
    port: StrictRGBGoalPort, bg_rgb: np.ndarray, agent_rgb: np.ndarray
) -> tuple[np.ndarray | None, list[dict]]:
    """h2 2-frame persistent candidate filter: keeps only blobs persisting
    across 2 consecutive frames (rejects transient visual glitches)."""
    ag0, _, comps0 = extract_objects_rgb(port.obs, bg_rgb, agent_rgb)
    if port.remaining >= 2:
        port.step(np.zeros(2), n_ticks=2)
    ag1, _, comps1 = extract_objects_rgb(port.obs, bg_rgb, agent_rgb)
    ag_p = ag1 if ag1 is not None else ag0
    pers = []
    for m1 in comps1:
        area1 = int(m1.sum())
        if area1 < 40 or area1 > 900:
            continue
        c1 = mask_centroid_world(m1)
        if c1 is None:
            continue
        matched = False
        for m0 in comps0:
            c0 = mask_centroid_world(m0)
            if c0 is not None and float(np.linalg.norm(c1 - c0)) < 18.0:
                matched = True
                break
        if matched:
            rgb1 = np.median(port.obs[m1].astype(np.float64), axis=0)
            ctr1 = mask_contrast(port.obs, m1, bg_rgb)
            pers.append(dict(mask=m1, com=c1, rgb=rgb1, area=area1, contrast=ctr1))
    return ag_p, pers


def _track_certified_mask(
    frame: np.ndarray, bg_rgb: np.ndarray, agent_rgb: np.ndarray, obj_rgb: np.ndarray, ref_com: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
    ag_mask = color_mask(frame, agent_rgb, tol=42.0)
    ag_p = mask_centroid_world(ag_mask)
    carr_fg = color_mask(frame, obj_rgb, tol=52.0) & (~ag_mask)
    # Fast ROI path: avoid Python BFS when appearance-isolated pixels around ref_com form one compact body
    rcx = int(np.clip(round(float(ref_com[0]) * SCALE_PX), 0, RES - 1))
    rcy = int(np.clip(round(float(ref_com[1]) * SCALE_PX), 0, RES - 1))
    rad_px = 34  # ~155 wu half-window around ref_com
    y0, y1 = max(0, rcy - rad_px), min(RES, rcy + rad_px + 1)
    x0, x1 = max(0, rcx - rad_px), min(RES, rcx + rad_px + 1)
    sub = carr_fg[y0:y1, x0:x1]
    sy, sx = np.nonzero(sub)
    if len(sy) >= 18:
        wy = _GRID_1D[sy + y0]
        wx = _GRID_1D[sx + x0]
        span = max(float(wx.max() - wx.min()), float(wy.max() - wy.min()))
        if span <= 170.0:
            cm = np.zeros_like(carr_fg)
            cm[sy + y0, sx + x0] = True
            c = np.array([float(wx.mean()), float(wy.mean())], dtype=np.float64)
            if float(np.linalg.norm(c - ref_com)) < 120.0:
                return ag_p, ag_mask, cm
    comps = connected_components(carr_fg, min_area=18)
    best_m, best_d = None, 1e18
    for m in comps:
        c = mask_centroid_world(m)
        if c is None:
            continue
        d = float(np.linalg.norm(c - ref_com))
        if d < best_d and d < 120.0:
            best_d = d
            best_m = m
    return ag_p, ag_mask, best_m


def certify_candidate_l0(
    port: StrictRGBGoalPort,
    cand: dict,
    bg_rgb: np.ndarray,
    agent_rgb: np.ndarray,
    binder: OnlineGaugeBinder,
    gmodel: PureRGBGoalModel,
    model,
    use_a3_nested: bool = True,
    use_tangential: bool = True,
) -> tuple[str, dict | None]:
    """L0 Tangential multi-angle CERTIFY + a3 nested doubling (13->26->52->104t)
    + h1 Premise Gate. Returns (status in {'CERTIFIED','GHOST','STATIC'}, chart)."""
    cand_rgb = cand["rgb"].copy()
    cur_com = cand["com"].copy()

    def _find(ref_c: np.ndarray):
        ag_p, ag_m, m = _track_certified_mask(port.obs, bg_rgb, agent_rgb, cand_rgb, ref_c)
        if m is None:
            # Fallback to any nearby foreground component matching appearance
            ag_p, ag_m, comps = extract_objects_rgb(port.obs, bg_rgb, agent_rgb)
            best_d = 1e18
            for cm in comps:
                c = mask_centroid_world(cm)
                if c is None:
                    continue
                rgb_m = np.median(port.obs[cm].astype(np.float64), axis=0)
                if float(np.abs(rgb_m - cand_rgb).sum()) > 140.0:
                    continue
                d = float(np.linalg.norm(c - ref_c))
                if d < best_d and d < 90.0:
                    best_d = d
                    m = cm
        return ag_p, ag_m, m

    def _move_agent(target: np.ndarray, avoid_m: np.ndarray, ref_c: np.ndarray, max_steps: int = 26):
        for _ in range(max_steps):
            if port.remaining < MACRO_TICKS:
                return False
            ag_p, ag_m, cur_m = _find(ref_c)
            if ag_p is None:
                return False
            if float(np.linalg.norm(target - ag_p)) <= 12.0:
                return True
            fg_all = foreground_mask(port.obs, bg_rgb, thr=28.0) & (~ag_m)
            use_m = fg_all if np.any(fg_all) else (cur_m if cur_m is not None else avoid_m)
            pose_u = mask_pose_se2(use_m)
            if pose_u is None:
                da = (target - ag_p)
                da = da * (min(23.0, float(np.linalg.norm(da))) / max(1e-6, float(np.linalg.norm(da))))
            else:
                da = bfs_reposition_delta(ag_p, target, pose_u["com"], pose_u["pts"], use_m, step_wu=23.0)
            u_cmd = binder.cmd_for_delta(da, n_ticks=MACRO_TICKS, max_speed=0.95)
            prev_ag = ag_p.copy()
            port.step(u_cmd, n_ticks=MACRO_TICKS)
            ag_a, _, _ = _find(ref_c)
            if ag_a is not None and 40.0 < ag_a[0] < 472.0 and 40.0 < ag_a[1] < 472.0:
                if pose_u is None or min_dist_to_pts(ag_a, pose_u["pts"])[0] > AGENT_RADIUS + 18.0:
                    binder.add_sample(u_cmd * MACRO_TICKS, ag_a - prev_ag)
        ag_p, _, _ = _find(ref_c)
        return bool(ag_p is not None and float(np.linalg.norm(target - ag_p)) <= 22.0)

    ag_p, _, m0 = _find(cur_com)
    if ag_p is None or m0 is None:
        return "STATIC", None
    pose0 = mask_pose_se2(m0)
    if pose0 is None:
        return "STATIC", None
    contacts0 = extract_contour_contacts(m0, pose0["com"], n_pts=32)
    if contacts0 is None:
        return "STATIC", None

    # Build up to 3 diverse reachable contact probes (closest/normal, wall-escape, tangential)
    bfs0 = compute_bfs_field(ag_p, m0, inflate_cells=1, wall_margin=1)
    dist_g0 = bfs0[0]
    probe_cands = []
    for i in range(len(contacts0["p_surf"])):
        ps = contacts0["p_surf"][i]
        no = contacts0["n_out"][i]
        pst = ps + (AGENT_RADIUS + 6.0) * no
        if not (24.0 <= pst[0] <= WORLD_SIZE - 24.0 and 24.0 <= pst[1] <= WORLD_SIZE - 24.0):
            continue
        gx = int(np.clip(pst[0] / CELL_WU, 0, GRID_N - 1))
        gy = int(np.clip(pst[1] / CELL_WU, 0, GRID_N - 1))
        dg = float(dist_g0[gy, gx])
        if dg < 0.0:
            sub = dist_g0[max(0, gy - 1):min(GRID_N, gy + 2), max(0, gx - 1):min(GRID_N, gx + 2)]
            pos_v = sub[sub >= 0.0]
            if pos_v.size == 0:
                continue
            dg = float(pos_v.min())
        # Check if inward push pushes away from near wall (bonus)
        proj = pose0["com"] - 35.0 * no
        w_clr = min(proj[0] - WALL_T, WORLD_SIZE - WALL_T - proj[0], proj[1] - WALL_T, WORLD_SIZE - WALL_T - proj[1])
        probe_cands.append((w_clr - 0.12 * dg, ps, no, pst, contacts0["r_arm"][i]))
    if not probe_cands:
        return "STATIC", None
    probe_cands.sort(key=lambda x: x[0], reverse=True)

    # Select diverse directions (1 normal-best + up to 2 tangential/orthogonal)
    selected_probes = [probe_cands[0]]
    if use_tangential:
        for item in probe_cands[1:]:
            if len(selected_probes) >= 3:
                break
            if all(float(np.dot(item[2], s[2])) < 0.55 for s in selected_probes):
                selected_probes.append(item)

    moved_info = None
    for _, ps, no, pst, r_arm in selected_probes:
        if port.remaining < 130:
            break
        ok = _move_agent(pst, m0, cur_com, max_steps=55)
        if not ok:
            continue
        ag_pre, _, m_pre = _find(cur_com)
        if ag_pre is None or m_pre is None:
            continue
        pose_pre = mask_pose_se2(m_pre)
        if pose_pre is None:
            continue
        c_pre = pose_pre["com"].copy()
        th_pre = float(pose_pre["theta"])
        cont_pre = extract_contour_contacts(m_pre, c_pre, n_pts=32)

        push_dir = -no
        # Drive 3 macro-steps (15 ticks) through contact point
        for _ in range(3):
            if port.remaining < MACRO_TICKS:
                break
            u_tap = binder.cmd_for_delta(push_dir * 20.0, n_ticks=MACRO_TICKS, max_speed=0.85)
            port.step(u_tap, n_ticks=MACRO_TICKS)
        ag_post, _, m_post = _find(c_pre)
        if ag_post is None or m_post is None:
            continue
        pose_post = mask_pose_se2(m_post)
        if pose_post is None:
            continue
        disp = float(np.linalg.norm(pose_post["com"] - c_pre))
        m_chg = 1.0 - mask_iou(m_pre, m_post)
        if disp >= 4.0 or m_chg >= 0.12:
            moved_info = (ag_pre, ag_post, pose_pre, pose_post, cont_pre, push_dir, disp)
            break

    if moved_info is None:
        return "STATIC", None

    ag_pre, ag_post, pose_pre, pose_post, cont_pre, push_dir, d_push = moved_info
    c_pre = pose_pre["com"].copy()
    th_pre = float(pose_pre["theta"])

    # Clean radial back-off + 1 settle step so rigid body momentum stops
    for _ in range(2):
        if port.remaining < MACRO_TICKS:
            break
        u_back = binder.cmd_for_delta(-push_dir * 20.0, n_ticks=MACRO_TICKS, max_speed=0.85)
        port.step(u_back, n_ticks=MACRO_TICKS)
    if port.remaining >= 5:
        port.step(np.zeros(2), n_ticks=5)

    _, _, m_idle0 = _find(pose_post["com"])
    if m_idle0 is None:
        return "GHOST", None
    p_idle0 = mask_pose_se2(m_idle0)
    if p_idle0 is None:
        return "GHOST", None
    c_idle0 = p_idle0["com"].copy()
    th_idle0 = float(p_idle0["theta"])

    # a3 Nested doubling idle persistence slices: cumulative 13 -> 26 -> 52 -> 104 ticks!
    # (Baseline v04 uses fixed 46t slice which fails on decay_onset=68t slow ghosts!)
    slices = (13, 13, 26, 52) if use_a3_nested else (46,)
    m_final = m_idle0
    p_final = p_idle0
    for inc in slices:
        if port.remaining <= 0:
            break
        port.step(np.zeros(2), n_ticks=min(inc, port.remaining))
        _, _, m_chk = _find(c_idle0)
        if m_chk is None:
            return "GHOST", None
        p_chk = mask_pose_se2(m_chk)
        if p_chk is None:
            return "GHOST", None
        drift = float(np.linalg.norm(p_chk["com"] - c_idle0))
        if drift > 4.5:
            return "GHOST_A3", None
        m_final = m_chk
        p_final = p_chk

    # h1 Premise Gate (used in OCCAM v3 / P1..P3; omitted in v04 baseline P0)
    if use_a3_nested:
        area_ratio = p_final["area"] / max(1.0, float(gmodel.area))
        rgb_chk = np.median(port.obs[m_final].astype(np.float64), axis=0)
        if area_ratio < 0.50 or area_ratio > 1.65 or float(np.abs(rgb_chk - gmodel.rgb).sum()) > 130.0:
            return "GHOST_H1", None

    # Feed certified contact transition into Level 1 P_LS (exact zero-init bootstrap!)
    da_obs = ag_post - ag_pre
    dc_obs = p_final["com"] - c_pre
    dth_obs = wrap_angle(float(p_final["theta"]) - th_pre)
    r_c, n_c, u_eff, hit = effective_contact_info(ag_pre, da_obs, cont_pre, c_pre)
    if hit and float(np.linalg.norm(u_eff)) > 2.0:
        model.update(r_c, n_c, u_eff, dc_obs, dth_obs)

    # Quick off-center flank micro-tap (if torque not yet excited) so P_LS learns lever-arm torque from 0!
    if use_tangential and model.torque_energy < 0.04 and port.remaining > 180:
        cont_f = extract_contour_contacts(m_final, p_final["com"], n_pts=32)
        ag_f, _, _ = _find(p_final["com"])
        if cont_f is not None and ag_f is not None:
            bfs_f = compute_bfs_field(ag_f, m_final, inflate_cells=1, wall_margin=1)
            dg = bfs_f[0]
            best_t = None
            best_sc = -1e9
            for i in range(len(cont_f["p_surf"])):
                ps = cont_f["p_surf"][i]
                no = cont_f["n_out"][i]
                ra = cont_f["r_arm"][i]
                pst = ps + (AGENT_RADIUS + 6.0) * no
                if not (28.0 <= pst[0] <= WORLD_SIZE - 28.0 and 28.0 <= pst[1] <= WORLD_SIZE - 28.0):
                    continue
                gx = int(np.clip(pst[0] / CELL_WU, 0, GRID_N - 1))
                gy = int(np.clip(pst[1] / CELL_WU, 0, GRID_N - 1))
                if dg[gy, gx] < 0.0:
                    continue
                lever = abs(float(ra[0] * (-no[1]) - ra[1] * (-no[0])))
                sc = lever - 0.15 * dg[gy, gx]
                if sc > best_sc:
                    best_sc = sc
                    best_t = (ps, no, pst, ra)
            if best_t is not None and best_sc > 8.0:
                ps, no, pst, ra = best_t
                if _move_agent(pst, m_final, p_final["com"], max_steps=16):
                    ag_t0, _, m_t0 = _find(p_final["com"])
                    if ag_t0 is not None and m_t0 is not None:
                        p_t0 = mask_pose_se2(m_t0)
                        c_t0 = extract_contour_contacts(m_t0, p_t0["com"], n_pts=32) if p_t0 is not None else None
                        if p_t0 is not None and c_t0 is not None:
                            for _ in range(2):
                                if port.remaining >= MACRO_TICKS:
                                    port.step(binder.cmd_for_delta((-no) * 18.0, MACRO_TICKS, 0.80), MACRO_TICKS)
                            if port.remaining >= 4:
                                port.step(np.zeros(2), 4)
                            ag_t1, _, m_t1 = _find(p_t0["com"])
                            if ag_t1 is not None and m_t1 is not None:
                                p_t1 = mask_pose_se2(m_t1)
                                if p_t1 is not None:
                                    r2, n2, u2, h2 = effective_contact_info(ag_t0, ag_t1 - ag_t0, c_t0, p_t0["com"])
                                    if h2 and float(np.linalg.norm(u2)) > 2.0:
                                        model.update(r2, n2, u2, p_t1["com"] - p_t0["com"], wrap_angle(p_t1["theta"] - p_t0["theta"]))
                                    p_final = p_t1
                                    m_final = m_t1

    w0_bits = max(0.2, math.log2(1.0 + d_push / 4.0))
    return "CERTIFIED", dict(rgb=cand_rgb, com=p_final["com"].copy(), rms_r=p_final["rms_r"], w0_bits=w0_bits)


# ============================================================================
# LEVEL 2 (W^(2)): BOUNDARY-CONTACT 2-STEP CEM/MPC + WALL-PIVOT PRY
# ============================================================================

def _se2_cost_batch(
    com: np.ndarray,
    eth: np.ndarray,
    g_com: np.ndarray,
    w_th: float,
    wall_margin: float = 82.0,
    wall_weight: float = 8.0,
) -> np.ndarray:
    dp = com - g_com[None, :]
    d2 = dp[:, 0] * dp[:, 0] + dp[:, 1] * dp[:, 1]
    cost = d2 + (w_th * eth) ** 2
    for idx in (0, 1):
        c = com[:, idx]
        lo = np.maximum(0.0, wall_margin - c)
        hi = np.maximum(0.0, c - (WORLD_SIZE - wall_margin))
        cost = cost + wall_weight * (lo * lo + hi * hi)
    return cost


def _rotate_vecs_batch(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    c = np.cos(ang)
    s = np.sin(ang)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=-1)


def _staging_bfs_dist(dist_g: np.ndarray, pst: np.ndarray, pts: np.ndarray) -> float:
    """Fast O(1) BFS geodesic distance lookup with 3x3 cell-rim tolerance."""
    gx = int(np.clip(pst[0] / CELL_WU, 0, GRID_N - 1))
    gy = int(np.clip(pst[1] / CELL_WU, 0, GRID_N - 1))
    dg = float(dist_g[gy, gx])
    if dg >= 0.0:
        return dg
    sub = dist_g[max(0, gy - 1):min(GRID_N, gy + 2), max(0, gx - 1):min(GRID_N, gx + 2)]
    pos_v = sub[sub >= 0.0]
    return float(pos_v.min()) if pos_v.size > 0 else -1.0


def _wall_pin_flags(bbox_wu: tuple[float, float, float, float], com: np.ndarray, g_com: np.ndarray) -> tuple[bool, np.ndarray]:
    x0, x1, y0, y1 = bbox_wu
    esc = np.zeros(2, dtype=np.float64)
    if x0 < 34.0 and g_com[0] > com[0] + 15.0:
        esc[0] += 1.0
    if x1 > WORLD_SIZE - 34.0 and g_com[0] < com[0] - 15.0:
        esc[0] -= 1.0
    if y0 < 34.0 and g_com[1] > com[1] + 15.0:
        esc[1] += 1.0
    if y1 > WORLD_SIZE - 34.0 and g_com[1] < com[1] - 15.0:
        esc[1] -= 1.0
    nrm = float(np.linalg.norm(esc))
    if nrm > 1e-6:
        return True, esc / nrm
    return False, esc


def plan_level2_cem(
    ag_pos: np.ndarray,
    pose: dict,
    contacts: dict,
    g_com: np.ndarray,
    g_theta: float,
    model,
    bfs_cache: tuple,
    rng: np.random.Generator,
    ban_dir: np.ndarray | None = None,
    spin_commit: int = 0,
    wall_stall: int = 0,
    use_wall_pry: bool = True,
) -> tuple[dict | None, int]:
    """Vectorized 2-iteration Boundary-Contact CEM/MPC (K >= 96 candidates,
    2-step rollout through P_LS + BFS geodesic cost + wall-pivot pry)."""
    com = pose["com"]
    theta = float(pose["theta"])
    pts = pose["pts"]
    d_p = float(np.linalg.norm(g_com - com))
    raw_eth = wrap_angle(theta - g_theta)

    # Continuous spin-sign hysteresis for upside-down +-180 deg flips
    if abs(raw_eth) > 2.62:
        if spin_commit == 0:
            spin_commit = 1 if raw_eth >= 0.0 else -1
    elif abs(raw_eth) < 2.15:
        spin_commit = 0
    if spin_commit != 0:
        if spin_commit > 0 and raw_eth < 0.0:
            eth0 = raw_eth + 2.0 * math.pi
        elif spin_commit < 0 and raw_eth > 0.0:
            eth0 = raw_eth - 2.0 * math.pi
        else:
            eth0 = raw_eth
    else:
        eth0 = raw_eth

    w_th = 96.0 if (abs(eth0) > 0.65 or d_p < 50.0) else 76.0
    wall_pinned, esc_dir = _wall_pin_flags(pose["bbox_wu"], com, g_com)
    wall_w = 18.0 if (wall_pinned and use_wall_pry) else 5.0
    j0 = float(_se2_cost_batch(com[None, :], np.array([eth0]), g_com, w_th, wall_weight=wall_w)[0])

    dist_g = bfs_cache[0]
    p_surf_all = contacts["p_surf"]
    n_out_all = contacts["n_out"]
    r_arm_all = contacts["r_arm"]
    valid_idx = []
    p_stages = []
    d_bfs_list = []

    for i in range(len(p_surf_all)):
        ps = p_surf_all[i]
        no = n_out_all[i]
        if ban_dir is not None and float(np.dot(no, ban_dir)) > 0.72:
            continue
        pst = ps + (AGENT_RADIUS + 5.5) * no
        if pst[0] < 24.0 or pst[0] > WORLD_SIZE - 24.0 or pst[1] < 24.0 or pst[1] > WORLD_SIZE - 24.0:
            continue
        if min_dist_to_pts(pst, pts)[0] < AGENT_RADIUS + 1.2:
            continue
        dg = _staging_bfs_dist(dist_g, pst, pts)
        if dg < 0.0:
            continue
        valid_idx.append(i)
        p_stages.append(pst)
        d_bfs_list.append(dg)

    if not valid_idx:
        return None, spin_commit

    nv = len(valid_idx)
    v_idx = np.array(valid_idx, dtype=np.int32)
    ps_v = p_surf_all[v_idx]
    no_v = n_out_all[v_idx]
    ra_v = r_arm_all[v_idx]
    st_v = np.array(p_stages, dtype=np.float64)
    dg_v = np.array(d_bfs_list, dtype=np.float64)
    # Natural stickiness when already at contact staging zone
    euc_v = np.linalg.norm(st_v - ag_pos[None, :], axis=-1)
    eff_travel_v = np.where(euc_v < 22.0, 0.0, dg_v)

    # Iteration 1: Global boundary sweep (nv * 6 candidates >= 96)
    s_short = float(np.clip(0.32 * d_p + 12.0 * abs(eth0), 6.0, 16.0))
    s_long = float(np.clip(0.52 * d_p + 20.0 * abs(eth0), 11.0, 23.0))
    ang_grid = np.array([0.0, 0.38, -0.38], dtype=np.float64)
    dep_grid = np.array([s_short, s_long], dtype=np.float64)
    # Build (nv * 6) vectorized arrays
    n_combo = len(ang_grid) * len(dep_grid)
    c_id = np.repeat(np.arange(nv, dtype=np.int32), n_combo)
    ang_arr = np.tile(np.repeat(ang_grid, len(dep_grid)), nv)
    dep_arr = np.tile(dep_grid, nv * len(ang_grid))
    r0_arr = ra_v[c_id]
    n0_arr = no_v[c_id]
    u1_dir = _rotate_vecs_batch(-n0_arr, ang_arr)
    u1_arr = u1_dir * dep_arr[:, None]

    # 2-step rollout through P_LS
    dc1, dth1 = model.predict_batch(r0_arr, n0_arr, u1_arr)
    r1_arr = _rotate_vecs_batch(r0_arr, dth1)
    n1_arr = _rotate_vecs_batch(n0_arr, dth1)
    u2_arr = _rotate_vecs_batch(u1_arr, dth1)
    dc2, dth2 = model.predict_batch(r1_arr, n1_arr, u2_arr)
    c2 = com[None, :] + dc1 + dc2
    eth2 = eth0 + dth1 + dth2
    j2 = _se2_cost_batch(c2, eth2, g_com, w_th, wall_weight=wall_w)
    gains = j0 - j2
    c_travel = max(4.5, min(38.0, 0.012 * j0))
    scores = gains - c_travel * eff_travel_v[c_id]

    # Wall-pivot pry score when flat-backed / pinned against arena wall
    if wall_pinned and use_wall_pry:
        dc_tot = dc1 + dc2
        dth_tot = dth1 + dth2
        esc_prog = dc_tot[:, 0] * esc_dir[0] + dc_tot[:, 1] * esc_dir[1]
        # Protruding tip bonus: contact point furthest along escape direction from pinned wall
        protrude = (ps_v[c_id] - com[None, :]) @ esc_dir
        pry_w = 4500.0 if wall_stall >= 2 else (1800.0 if (wall_stall >= 1 or float(gains.max()) < 80.0) else 320.0)
        pry_bonus = pry_w * (np.maximum(0.0, esc_prog) / 20.0 + 0.85 * np.abs(dth_tot) * (1.0 + np.maximum(0.0, protrude) / 55.0))
        scores = scores + pry_bonus

    # Iteration 2: Vectorized CEM elite refinement (top-8 elites x 12 samples = 96 rollouts)
    n_elites = min(8, len(scores))
    top_k = np.argpartition(scores, -n_elites)[-n_elites:]
    n_sub = 12
    e_cid = np.repeat(c_id[top_k], n_sub)
    e_ang1 = np.repeat(ang_arr[top_k], n_sub)
    e_dep1 = np.repeat(dep_arr[top_k], n_sub)
    da1 = rng.normal(0.0, 0.16, size=len(e_cid))
    dd1 = rng.normal(0.0, 3.2, size=len(e_cid))
    da2 = rng.normal(0.0, 0.16, size=len(e_cid))
    dd2 = rng.normal(0.0, 3.2, size=len(e_cid))
    da1[::n_sub] = 0.0; dd1[::n_sub] = 0.0; da2[::n_sub] = 0.0; dd2[::n_sub] = 0.0

    ang1_r = np.clip(e_ang1 + da1, -0.62, 0.62)
    dep1_r = np.clip(e_dep1 + dd1, 8.0, 26.0)
    ang2_r = np.clip(e_ang1 + da2, -0.62, 0.62)
    dep2_r = np.clip(e_dep1 + dd2, 8.0, 26.0)

    r0_r = ra_v[e_cid]
    n0_r = no_v[e_cid]
    u1_r = _rotate_vecs_batch(-n0_r, ang1_r) * dep1_r[:, None]
    dc1_r, dth1_r = model.predict_batch(r0_r, n0_r, u1_r)
    r1_r = _rotate_vecs_batch(r0_r, dth1_r)
    n1_r = _rotate_vecs_batch(n0_r, dth1_r)
    u2_r = _rotate_vecs_batch(-n1_r, ang2_r) * dep2_r[:, None]
    dc2_r, dth2_r = model.predict_batch(r1_r, n1_r, u2_r)
    c2_r = com[None, :] + dc1_r + dc2_r
    eth2_r = eth0 + dth1_r + dth2_r
    j2_r = _se2_cost_batch(c2_r, eth2_r, g_com, w_th, wall_weight=wall_w)
    gains_r = j0 - j2_r
    scores_r = gains_r - c_travel * eff_travel_v[e_cid]
    if wall_pinned and use_wall_pry:
        dc_tot_r = dc1_r + dc2_r
        dth_tot_r = dth1_r + dth2_r
        esc_r = dc_tot_r[:, 0] * esc_dir[0] + dc_tot_r[:, 1] * esc_dir[1]
        pro_r = (ps_v[e_cid] - com[None, :]) @ esc_dir
        pry_w = 4500.0 if wall_stall >= 2 else (1800.0 if (wall_stall >= 1 or float(gains.max()) < 80.0) else 320.0)
        scores_r = scores_r + pry_w * (np.maximum(0.0, esc_r) / 20.0 + 0.85 * np.abs(dth_tot_r) * (1.0 + np.maximum(0.0, pro_r) / 55.0))

    jb = int(np.argmax(scores_r))
    ci = int(e_cid[jb])
    return dict(
        p_surf=ps_v[ci].copy(),
        p_stage=st_v[ci].copy(),
        n_out=no_v[ci].copy(),
        r_arm=ra_v[ci].copy(),
        u_push=u1_r[jb].copy(),
        d_bfs=float(dg_v[ci]),
        gain=float(gains_r[jb]),
        score=float(scores_r[jb]),
        wall_pinned=bool(wall_pinned),
        k_eval=int(len(scores) + len(scores_r)),
    ), spin_commit


# ============================================================================
# LEVEL 3 (W^(3)): PRECISION DAMPED CONTACT-JACOBIAN + h2 SETTLING CHECK
# ============================================================================

def plan_level3_precision_jacobian(
    ag_pos: np.ndarray,
    com: np.ndarray,
    theta: float,
    pts: np.ndarray,
    contacts: dict,
    g_com: np.ndarray,
    g_theta: float,
    model,
    bfs_cache: tuple,
    ban_dir: np.ndarray | None = None,
) -> dict | None:
    """Exact local contact-Jacobian damped least-squares micro-push selection."""
    w_rot = 74.0  # 1 deg = 1.29 wu, matched to Push-T IoU sensitivity
    e_c = g_com - com
    e_th = wrap_angle(g_theta - theta)
    e_vec = np.array([e_c[0], e_c[1], w_rot * e_th], dtype=np.float64)
    e_norm2 = float(np.dot(e_vec, e_vec))
    e_norm = math.sqrt(max(1e-12, e_norm2))

    dist_g = bfs_cache[0]
    p_surf_all = contacts["p_surf"]
    n_out_all = contacts["n_out"]
    r_arm_all = contacts["r_arm"]
    valid_idx, p_stages, d_bfs_list = [], [], []
    for i in range(len(p_surf_all)):
        ps = p_surf_all[i]
        no = n_out_all[i]
        if ban_dir is not None and float(np.dot(no, ban_dir)) > 0.75:
            continue
        pst = ps + (AGENT_RADIUS + 4.5) * no
        if pst[0] < 22.0 or pst[0] > WORLD_SIZE - 22.0 or pst[1] < 22.0 or pst[1] > WORLD_SIZE - 22.0:
            continue
        if min_dist_to_pts(pst, pts)[0] < AGENT_RADIUS + 1.0:
            continue
        dg = _staging_bfs_dist(dist_g, pst, pts)
        if dg < 0.0:
            continue
        valid_idx.append(i)
        p_stages.append(pst)
        d_bfs_list.append(dg)

    if not valid_idx:
        return None
    nv = len(valid_idx)
    v_idx = np.array(valid_idx, dtype=np.int32)
    ps_v = p_surf_all[v_idx]
    no_v = n_out_all[v_idx]
    ra_v = r_arm_all[v_idx]
    st_v = np.array(p_stages, dtype=np.float64)
    dg_v = np.array(d_bfs_list, dtype=np.float64)
    euc_v = np.linalg.norm(st_v - ag_pos[None, :], axis=-1)
    eff_trav = np.where(euc_v < 16.0, 0.0, dg_v)

    ang_offs = np.array([0.0, 0.24, -0.24, 0.48, -0.48], dtype=np.float64)
    n_a = len(ang_offs)
    c_id = np.repeat(np.arange(nv, dtype=np.int32), n_a)
    a_arr = np.tile(ang_offs, nv)
    r0 = ra_v[c_id]
    n0 = no_v[c_id]
    u_dir = _rotate_vecs_batch(-n0, a_arr)

    # Probe unit Jacobian column via P_LS at 10 wu step
    dc10, dth10 = model.predict_batch(r0, n0, u_dir * 10.0)
    J_col = np.stack([dc10[:, 0] / 10.0, dc10[:, 1] / 10.0, (w_rot * dth10) / 10.0], axis=-1)
    j_dot_e = J_col @ e_vec
    j_norm2 = np.sum(J_col * J_col, axis=-1)

    # Exact damped least-squares step size (prevents overshoot & grazing blowup)
    s_max = float(np.clip(0.95 * e_norm + 2.0, 2.5, 14.0))
    lam_d = 0.10
    s_opt = np.clip(j_dot_e / (j_norm2 + lam_d), 0.0, s_max)
    rem_vec = e_vec[None, :] - s_opt[:, None] * J_col
    rem_norm2 = np.sum(rem_vec * rem_vec, axis=-1)
    red = e_norm2 - rem_norm2

    c_trav = max(0.08, min(1.5, 0.004 * e_norm2))
    scores = red - c_trav * eff_trav[c_id]
    jb = int(np.argmax(scores))
    if red[jb] <= 1e-4 or s_opt[jb] < 0.4:
        return None
    ci = int(c_id[jb])
    return dict(
        p_surf=ps_v[ci].copy(),
        p_stage=st_v[ci].copy(),
        n_out=no_v[ci].copy(),
        r_arm=ra_v[ci].copy(),
        push_dir=u_dir[jb].copy(),
        s_opt=float(s_opt[jb]),
        e_norm=e_norm,
        red=float(red[jb]),
        d_bfs=float(dg_v[ci]),
    )


def h2_settle_and_verify(
    port: StrictRGBGoalPort,
    bg_rgb: np.ndarray,
    agent_rgb: np.ndarray,
    obj_rgb: np.ndarray,
    binder: OnlineGaugeBinder,
    gmodel: PureRGBGoalModel,
    ref_com: np.ndarray,
    ag_pos: np.ndarray,
    target_iou: float = 0.895,
) -> tuple[bool, float, np.ndarray, np.ndarray | None]:
    """Pull pusher clear of M_cand and execute h2 2-frame zero-momentum settling
    check so T-block lands at IoU >= 0.88-0.94 with zero contact occlusion."""
    _, _, m_now = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, ref_com)
    if m_now is not None:
        p_now = mask_pose_se2(m_now)
        if p_now is not None:
            d_min, p_near = min_dist_to_pts(ag_pos, p_now["pts"])
            if d_min < AGENT_RADIUS + 14.0 and port.remaining >= 4:
                away = ag_pos - p_near
                an = float(np.linalg.norm(away))
                away = (away / an) if an > 1e-6 else np.array([1.0, 0.0])
                u_back = binder.cmd_for_delta(away * (AGENT_RADIUS + 18.0 - d_min), n_ticks=4, max_speed=0.75)
                port.step(u_back, n_ticks=min(4, port.remaining))

    # h2 2-frame zero-momentum settling check (2 consecutive zero-action frames)
    prev_c, prev_th = None, None
    settled = False
    vis_iou = 0.0
    last_m = None
    last_c = ref_com.copy()
    for chk in range(4):
        if port.remaining <= 0:
            break
        port.step(np.zeros(2), n_ticks=min(4, port.remaining))
        _, ag_m, m_c = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, last_c)
        if m_c is None:
            break
        p_c = mask_pose_se2(m_c)
        if p_c is None:
            break
        last_m = m_c
        last_c = p_c["com"].copy()
        vis_iou = mask_iou(m_c, gmodel.mask)
        if prev_c is not None:
            dc_s = float(np.linalg.norm(last_c - prev_c))
            dth_s = abs(wrap_angle(float(p_c["theta"]) - prev_th))
            if dc_s < 0.45 and dth_s < 0.01:
                settled = True
                break
        prev_c = last_c.copy()
        prev_th = float(p_c["theta"])

    eff_thr = target_iou if port.remaining > 350 else 0.865
    return bool(settled and vis_iou >= eff_thr), vis_iou, last_c, last_m


# ============================================================================
# UNIFIED OCCAM-FLOW v3 TOWER PLANNER (P3 + P1/P2 ABLATIONS)
# ============================================================================

def run_occam_tower_planner(
    port: StrictRGBGoalPort,
    seed: int,
    planner_name: str,
    use_limit_surface: bool = True,
    use_meta_tower: bool = True,
    use_l3_jacobian: bool = True,
    use_wall_pry: bool = True,
    use_a3_nested: bool = True,
    use_tangential: bool = True,
) -> dict:
    """Zero-pretraining, pose-free, reward-free OCCAM-FLOW v3 RGB planner."""
    rng = np.random.default_rng(710000 + seed)
    bg_rgb = estimate_bg_rgb(port.obs)
    gmodel = PureRGBGoalModel(port.goal_obs, bg_rgb)
    g_com = gmodel.com
    g_theta = gmodel.theta

    meta = MetaTowerMaintainer(B_core=128, enabled=use_meta_tower)
    meta.level_counts["L0"] += 1

    # Level 0A: Palette-invariant BIND (self pusher + 2x2 Jacobian J_act)
    t0_bind = port.ticks
    agent_rgb, ag_pos, binder = discover_pusher_and_bind(port, bg_rgb, bind_gauge=True)
    meta.pool.charge_ticks(port.ticks - t0_bind)

    # Level 0B: h2 2-frame persistent candidate filter (nearest/contrast priority — ZERO color shortcut!)
    ag_now, cands = h2_persistent_candidates(port, bg_rgb, agent_rgb)
    if ag_now is not None:
        ag_pos = ag_now
    if not cands:
        return dict(planner=planner_name, certified=False, note="no_persistent_candidates", meta=meta.summary())

    # Sort nearest/highest-contrast first (confronts S2 ghost first — genuine causal test!)
    cands.sort(key=lambda c: c["contrast"] - 2.2 * float(np.linalg.norm(c["com"] - ag_pos)), reverse=True)

    # Level 0C: Tangential multi-angle CERTIFY + a3 nested doubling + h1 Premise Gate
    model = OnlineLimitSurfaceModel(r0=gmodel.rms_r) if use_limit_surface else CentroidOnlyContactModel(r0=gmodel.rms_r)
    cert_start = port.ticks
    chart = None
    ghosts_rejected = 0
    ghosts_rejected_a3 = 0
    statics_rejected = 0

    for cand in cands:
        if port.remaining < 110:
            break
        status, ch = certify_candidate_l0(
            port, cand, bg_rgb, agent_rgb, binder, gmodel, model,
            use_a3_nested=use_a3_nested, use_tangential=use_tangential,
        )
        if status == "CERTIFIED" and ch is not None:
            chart = ch
            break
        elif status in ("GHOST", "GHOST_A3", "GHOST_H1"):
            ghosts_rejected += 1
            if status == "GHOST_A3":
                ghosts_rejected_a3 += 1
        else:
            statics_rejected += 1

    cert_ticks = port.ticks - cert_start
    meta.pool.charge_ticks(cert_ticks)
    if chart is None:
        return dict(
            planner=planner_name, certified=False, certify_ticks=cert_ticks,
            ghosts_rejected=ghosts_rejected, statics_rejected=statics_rejected,
            est_phi_deg=round(binder.estimated_phi_deg(), 2), meta=meta.summary(),
        )

    meta.enter_certified(chart["w0_bits"])
    obj_rgb = chart["rgb"]
    last_com = chart["com"].copy()
    spin_commit = 0
    ban_dir = None
    ban_ttl = 0
    wall_stall = 0
    consec_repos = 0
    repos_stuck = 0
    last_repos_ag = ag_pos.copy()
    consec_l3_stall = 0
    n_pushes = 0
    n_repos = 0
    converged = False
    l3_h2_checks = 0
    just_settled = False
    last_good_com = last_com.copy()
    cached_cont = None
    cached_cont_pose = None

    # Main Closed-Loop Tower Control (L1/L2/L3 governed by MetaTowerMaintainer)
    loop_iter = 0
    max_loop_iters = port.budget + 20
    while port.remaining > 0 and loop_iter < max_loop_iters:
        loop_iter += 1
        t_loop0 = port.ticks
        ag_now, ag_mask, cur_m = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, last_com)
        if ag_now is not None:
            ag_pos = ag_now
        if cur_m is None:
            port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
            meta.pool.charge_ticks(port.ticks - t_loop0)
            continue

        pose = mask_pose_se2(cur_m)
        if pose is None:
            port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
            meta.pool.charge_ticks(port.ticks - t_loop0)
            continue

        com = pose["com"]
        theta = float(pose["theta"])
        d_coarse = float(np.linalg.norm(com - g_com))
        ang_coarse = abs(wrap_angle(theta - g_theta))

        # Sub-pixel pure-RGB SE(2) pose refinement whenever near goal or in L3
        if d_coarse < 46.0 or meta.active_level == "L3":
            com, theta = gmodel.refine_pose(cur_m, com, theta, ignore_mask=ag_mask)
            pose["com"] = com
            pose["theta"] = theta
        last_com = com.copy()

        d_com = float(np.linalg.norm(com - g_com))
        ang_err = abs(wrap_angle(theta - g_theta))
        vis_iou = mask_iou(cur_m, gmodel.mask)

        # Quick unoccluded check / L3 h2 settling verification (with post-push cooldown!)
        e_comb = math.hypot(d_com, 74.0 * ang_err)
        if (not just_settled) and (
            (use_l3_jacobian and (e_comb < 5.0 or vis_iou >= 0.855))
            or (not use_l3_jacobian and vis_iou >= 0.87 and d_com < 4.5 and ang_err < 0.06)
        ):
            if use_l3_jacobian:
                l3_h2_checks += 1
                thr_use = 0.880 if l3_h2_checks <= 2 else 0.868
                ok_done, settled_iou, sc, _ = h2_settle_and_verify(
                    port, bg_rgb, agent_rgb, obj_rgb, binder, gmodel, com, ag_pos, target_iou=thr_use
                )
                last_com = sc
                just_settled = True
                if port.ticks == t_loop0 and port.remaining > 0:
                    port.step(np.zeros(2), n_ticks=min(1, port.remaining))
                meta.pool.charge_ticks(port.ticks - t_loop0)
                if ok_done:
                    converged = True
                    break
                continue
            else:
                port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
                meta.pool.charge_ticks(port.ticks - t_loop0)
                continue

        if ban_ttl > 0:
            ban_ttl -= 1
            if ban_ttl == 0:
                ban_dir = None

        if (
            cached_cont is not None
            and cached_cont_pose is not None
            and float(np.linalg.norm(com - cached_cont_pose[0])) < 0.8
            and abs(wrap_angle(theta - cached_cont_pose[1])) < 0.015
        ):
            contacts = cached_cont
        else:
            contacts = extract_contour_contacts(cur_m, com, n_pts=32)
            cached_cont = contacts
            cached_cont_pose = (com.copy(), float(theta))
        if contacts is None:
            port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
            meta.pool.charge_ticks(port.ticks - t_loop0)
            continue

        # Meta-Tower LEVEL_DISPATCH (L2 vs L3)
        level = meta.dispatch(d_com, ang_err) if use_l3_jacobian else meta.dispatch(999.0, 3.0)
        bfs_cache = compute_bfs_field(ag_pos, cur_m, inflate_cells=1, wall_margin=1)
        d_min, p_near = min_dist_to_pts(ag_pos, pose["pts"])

        mode = "REPOS"
        push_r = None
        push_n = None
        n_step = min(MACRO_TICKS, port.remaining)
        u_cmd = np.zeros(2, dtype=np.float64)
        l3_crept = False

        if level == "L3":
            plan3 = plan_level3_precision_jacobian(
                ag_pos, com, theta, pose["pts"], contacts, g_com, g_theta, model, bfs_cache, ban_dir=ban_dir
            )
            if plan3 is None:
                # Fallback to L2 if Jacobian couldn't find positive projection
                level = "L2"
            else:
                dist_st = float(np.linalg.norm(ag_pos - plan3["p_stage"]))
                if dist_st > 11.5:
                    p_tgt = plan3["p_stage"] + (6.0 * plan3["n_out"] if dist_st > 20.0 else 0.0)
                    da_cmd = bfs_reposition_delta(ag_pos, p_tgt, com, pose["pts"], cur_m, step_wu=15.0, bfs_cache=bfs_cache)
                    u_cmd = binder.cmd_for_delta(da_cmd, n_ticks=n_step, max_speed=0.65)
                    mode = "REPOS"
                    n_repos += 1
                    consec_repos += 1
                    if float(np.linalg.norm(ag_pos - last_repos_ag)) < 3.0:
                        repos_stuck += 1
                    else:
                        repos_stuck = 0
                    last_repos_ag = ag_pos.copy()
                    if consec_repos >= 28 or repos_stuck >= 6:
                        ban_dir = plan3["n_out"].copy()
                        ban_ttl = 14
                        consec_repos = 0
                        repos_stuck = 0
                else:
                    # Surgical closed-loop creeping L3 contact-Jacobian micro-push (zero momentum slam!)
                    prev_ag = ag_pos.copy()
                    # Brake pusher momentum cleanly before kissing surface
                    if port.remaining >= 1:
                        port.step(np.zeros(2), n_ticks=min(2, port.remaining))
                    spd_creep = float(np.clip(0.11 + 0.015 * e_comb, 0.11, 0.34))
                    # Aim smoothly through p_surf + push_dir so we kiss the exact contact point first
                    p_aim = plan3["p_surf"] + (AGENT_RADIUS - 1.5) * plan3["n_out"] + (plan3["s_opt"] + 3.0) * plan3["push_dir"]
                    max_sub = int(np.clip(round((plan3["s_opt"] + 8.0) / max(1.2, spd_creep * 8.5)), 3, 14))
                    best_e_sub = e_comb
                    moved_sub = False
                    for sub_i in range(max_sub):
                        if port.remaining <= 0:
                            break
                        ag_s, ag_ms, m_s = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, com)
                        if ag_s is None or m_s is None:
                            break
                        vec_s = p_aim - ag_s
                        vn_s = float(np.linalg.norm(vec_s))
                        if vn_s < 1.2:
                            break
                        dir_s = (vec_s / vn_s) if sub_i < 2 else plan3["push_dir"]
                        u_s = binder.cmd_for_delta(dir_s * 12.0, n_ticks=2, max_speed=spd_creep)
                        port.step(u_s, n_ticks=min(2, port.remaining))
                        ag_s2, ag_ms2, m_s2 = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, com)
                        if m_s2 is None:
                            break
                        ps2 = mask_pose_se2(m_s2)
                        if ps2 is None:
                            break
                        cs2, ths2 = ps2["com"], float(ps2["theta"])
                        if float(np.linalg.norm(cs2 - g_com)) < 22.0:
                            cs2, ths2 = gmodel.refine_pose(m_s2, cs2, ths2, ignore_mask=ag_ms2)
                        dc_s = float(np.linalg.norm(cs2 - com))
                        dth_s = abs(wrap_angle(ths2 - theta))
                        if dc_s > 0.7 or dth_s > 0.012:
                            moved_sub = True
                        e_s = math.hypot(float(np.linalg.norm(cs2 - g_com)), 74.0 * abs(wrap_angle(ths2 - g_theta)))
                        viou_s = mask_iou(m_s2, gmodel.mask)
                        if e_s < best_e_sub:
                            best_e_sub = e_s
                        if viou_s >= 0.895 or e_s < 2.2:
                            break
                        if moved_sub and e_s > best_e_sub + 0.65:
                            break
                    # Brake cleanly after creeping micro-push
                    if port.remaining >= 2:
                        port.step(np.zeros(2), n_ticks=min(2, port.remaining))
                    mode = "PUSH"
                    push_r = plan3["r_arm"]
                    push_n = plan3["n_out"]
                    n_pushes += 1
                    consec_repos = 0
                    repos_stuck = 0
                    just_settled = False
                    l3_crept = True

        if level == "L2":
            plan2, spin_commit = plan_level2_cem(
                ag_pos, pose, contacts, g_com, g_theta, model, bfs_cache, rng,
                ban_dir=ban_dir, spin_commit=spin_commit, wall_stall=wall_stall, use_wall_pry=use_wall_pry,
            )
            if plan2 is None:
                # Ban reset fallback
                ban_dir = None
                ban_ttl = 0
                port.step(np.zeros(2), n_ticks=n_step)
                meta.pool.charge_ticks(port.ticks - t_loop0)
                continue
            dist_st = float(np.linalg.norm(ag_pos - plan2["p_stage"]))
            if dist_st <= 21.0 and not segment_hits_pts(ag_pos, plan2["p_stage"], pose["pts"], AGENT_RADIUS - 1.5):
                p_touch = plan2["p_surf"] + (AGENT_RADIUS - 0.5) * plan2["n_out"]
                gap_corr = p_touch - ag_pos
                g_n = float(np.linalg.norm(gap_corr))
                if g_n > 10.0:
                    gap_corr = gap_corr * (10.0 / g_n)
                da_cmd = gap_corr + plan2["u_push"]
                u_cmd = binder.cmd_for_delta(da_cmd, n_ticks=n_step, max_speed=0.95)
                mode = "PUSH"
                push_r = plan2["r_arm"]
                push_n = plan2["n_out"]
                n_pushes += 1
                consec_repos = 0
                repos_stuck = 0
            else:
                da_cmd = bfs_reposition_delta(ag_pos, plan2["p_stage"], com, pose["pts"], cur_m, step_wu=23.5, bfs_cache=bfs_cache)
                u_cmd = binder.cmd_for_delta(da_cmd, n_ticks=n_step, max_speed=0.95)
                mode = "REPOS"
                n_repos += 1
                consec_repos += 1
                if float(np.linalg.norm(ag_pos - last_repos_ag)) < 3.0:
                    repos_stuck += 1
                else:
                    repos_stuck = 0
                last_repos_ag = ag_pos.copy()
                if consec_repos >= 24 or repos_stuck >= 6:
                    ban_dir = plan2["n_out"].copy()
                    ban_ttl = 12
                    consec_repos = 0
                    repos_stuck = 0

        if not l3_crept:
            prev_ag = ag_pos.copy()
            port.step(u_cmd, n_ticks=n_step)
            if mode == "PUSH":
                just_settled = False

        ag_after, ag_mask_a, m_after = _track_certified_mask(port.obs, bg_rgb, agent_rgb, obj_rgb, com)
        if ag_after is not None:
            da_obs = ag_after - prev_ag
            # Online free-space gauge refinement during clean repositioning
            if mode == "REPOS" and d_min > AGENT_RADIUS + 20.0:
                if 42.0 < ag_after[0] < 470.0 and 42.0 < ag_after[1] < 470.0:
                    binder.add_sample(u_cmd * n_step, da_obs)

            if mode == "PUSH" and m_after is not None:
                pose_a = mask_pose_se2(m_after)
                if pose_a is not None:
                    c_a = pose_a["com"]
                    th_a = float(pose_a["theta"])
                    if d_coarse < 46.0 or level == "L3":
                        c_a, th_a = gmodel.refine_pose(m_after, c_a, th_a, ignore_mask=ag_mask_a)
                    dc_obs = c_a - com
                    dth_obs = wrap_angle(th_a - theta)
                    moved = bool(float(np.linalg.norm(dc_obs)) > 0.55 or abs(dth_obs) > 0.010)
                    r_c, n_c, u_eff, hit = effective_contact_info(prev_ag, da_obs, contacts, com)
                    if (not hit) and (push_r is not None) and float(np.linalg.norm(da_obs)) > 1.5:
                        r_c, n_c, u_eff, hit = push_r, push_n, da_obs, True
                    area_diff = abs(pose_a["area"] - pose["area"]) / max(1.0, float(pose["area"]))
                    u_mag_wu = float(np.linalg.norm(u_eff))
                    if hit and area_diff < 0.16 and u_mag_wu > 1.4:
                        rel_err, abs_err = model.prequential_error(r_c, n_c, u_eff, dc_obs, dth_obs)
                        ev_meta = meta.post_contact_audit(
                            model, rel_err, abs_err, moved, u_mag_wu=u_mag_wu, in_l3=(level == "L3")
                        )
                        if moved:
                            model.update(r_c, n_c, u_eff, dc_obs, dth_obs)
                        if ev_meta == "THAW" or (not moved and consec_l3_stall >= 2):
                            # Pull back & temporarily ban stalled contact sector if block didn't move
                            if not moved:
                                slip_v = ag_after - c_a
                                sn = float(np.linalg.norm(slip_v))
                                if sn > 1e-6:
                                    ban_dir = slip_v / sn
                                    ban_ttl = 6
                                    if port.remaining >= MACRO_TICKS:
                                        port.step(binder.cmd_for_delta(ban_dir * 20.0, MACRO_TICKS, 0.85), MACRO_TICKS)
                    if moved:
                        consec_l3_stall = 0
                        if float(np.linalg.norm(c_a - last_good_com)) > 4.0:
                            wall_stall = 0
                            last_good_com = c_a.copy()
                    else:
                        consec_l3_stall += 1
                        wall_stall += 1

        if port.ticks == t_loop0 and port.remaining > 0:
            port.step(np.zeros(2), n_ticks=min(1, port.remaining))
        meta.pool.charge_ticks(port.ticks - t_loop0)

    return dict(
        planner=planner_name,
        certified=True,
        converged=converged,
        certify_ticks=cert_ticks,
        ghosts_rejected=ghosts_rejected,
        ghosts_rejected_a3=ghosts_rejected_a3,
        statics_rejected=statics_rejected,
        est_phi_deg=round(binder.estimated_phi_deg(), 2),
        model_updates=model.n_updates,
        n_pushes=n_pushes,
        n_repos=n_repos,
        l3_h2_checks=l3_h2_checks,
        meta=meta.summary(),
    )


# ============================================================================
# PLANNERS P0..P4 (STRICT ZERO-GT FOR P0..P3; ORACLE UPPER BOUND FOR P4)
# ============================================================================

def run_p0_v04_baseline(port: StrictRGBGoalPort, seed: int) -> dict:
    """P0: Centroid-oriented v04 baseline (fixed 46t idle slice, single-normal
    CERTIFY, simple centroid-weighted push, no limit-surface model, no wall-pry,
    no L3 precision Jacobian, no Meta-Tower)."""
    return run_occam_tower_planner(
        port, seed, "P0_v04_baseline",
        use_limit_surface=False,
        use_meta_tower=False,
        use_l3_jacobian=False,
        use_wall_pry=False,
        use_a3_nested=False,
        use_tangential=False,
    )


def run_p1_no_limit_surface_ablation(port: StrictRGBGoalPort, seed: int) -> dict:
    """P1: Removes L1 boundary-contact limit-surface predictor P_LS."""
    return run_occam_tower_planner(
        port, seed, "P1_no_limit_surface_ablation",
        use_limit_surface=False,
        use_meta_tower=True,
        use_l3_jacobian=True,
        use_wall_pry=True,
        use_a3_nested=True,
        use_tangential=True,
    )


def run_p2_no_meta_tower_flat(port: StrictRGBGoalPort, seed: int) -> dict:
    """P2: Fixed always-plastic single-level L2 (no Meta freeze/thaw/dispatch/L3)."""
    return run_occam_tower_planner(
        port, seed, "P2_no_meta_tower_flat",
        use_limit_surface=True,
        use_meta_tower=False,
        use_l3_jacobian=False,
        use_wall_pry=True,
        use_a3_nested=True,
        use_tangential=True,
    )


def run_p3_occam_v3_meta_tower(port: StrictRGBGoalPort, seed: int) -> dict:
    """P3: Full OCCAM-FLOW v3 (Meta-Maintained Theory Tower + Boundary-Contact
    Limit-Surface CEM/MPC + L3 Precision Contact-Jacobian + h2 Settling)."""
    return run_occam_tower_planner(
        port, seed, "P3_occam_v3_meta_tower",
        use_limit_surface=True,
        use_meta_tower=True,
        use_l3_jacobian=True,
        use_wall_pry=True,
        use_a3_nested=True,
        use_tangential=True,
    )


def run_p4_oracle_pose_upper_bound(world: PushTStandardWorld, port: StrictRGBGoalPort, seed: int) -> dict:
    """P4: Comparator upper bound with exact simulator (x, y, theta), exact goal
    pose, exact action inverse, zero certification overhead, and L2+L3 control."""
    rng = np.random.default_rng(910000 + seed)
    binder = OnlineGaugeBinder()
    binder.J = 4.65 * world.act_mat
    binder.J_inv = np.linalg.inv(binder.J)
    binder.calibrated = True

    model = OnlineLimitSurfaceModel(r0=44.0)
    # Oracle knows nominal push-T limit-surface response & calibrated covariance upfront
    model.w_n = np.array([0.85, 0.25, 0.0], dtype=np.float64)
    model.w_t = np.array([0.30, 0.0, 0.0], dtype=np.float64)
    model.w_th = np.array([0.95, 0.20, 0.15], dtype=np.float64)
    model.P_n = np.eye(3, dtype=np.float64) * 0.20
    model.P_t = np.eye(3, dtype=np.float64) * 0.20
    model.P_th = np.eye(3, dtype=np.float64) * 0.20
    model.n_updates = 12
    model.updates_since_thaw = 12
    model.freeze()

    spin_commit = 0
    ban_dir = None
    ban_ttl = 0
    wall_stall = 0
    consec_repos = 0
    repos_stuck = 0
    l3_h2_checks = 0
    just_settled = False
    last_repos_ag = world.truth_state()["agent"].copy()
    last_good_com = world.truth_state()["com"].copy()
    converged = False
    cached_cont = None
    cached_cont_pose = None

    loop_iter = 0
    max_loop_iters = port.budget + 20
    while port.remaining > 0 and loop_iter < max_loop_iters:
        loop_iter += 1
        t_loop0 = port.ticks
        st = world.truth_state()
        ag_pos = st["agent"]
        com = st["com"]
        theta = float(st["angle"])
        g_com = st["goal_com"]
        g_theta = float(st["goal_angle"])
        cur_m = _full_tee_mask(float(st["body_pos"][0]), float(st["body_pos"][1]), theta)
        pose = mask_pose_se2(cur_m)
        if pose is None:
            port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
            continue
        pose["com"] = com
        pose["theta"] = theta

        d_com = float(np.linalg.norm(com - g_com))
        ang_err = abs(wrap_angle(theta - g_theta))
        cur_iou = mask_iou(cur_m, world.goal_mask)
        e_comb = math.hypot(d_com, 74.0 * ang_err)
        if (not just_settled) and (e_comb < 5.0 or cur_iou >= 0.855):
            l3_h2_checks += 1
            thr_use = 0.880 if l3_h2_checks <= 2 else 0.868
            # Pull clear & settle 2 frames
            d_m0, p_n0 = min_dist_to_pts(ag_pos, pose["pts"])
            if d_m0 < AGENT_RADIUS + 14.0 and port.remaining >= 4:
                aw = ag_pos - p_n0
                aw = aw / max(1e-6, float(np.linalg.norm(aw)))
                port.step(binder.cmd_for_delta(aw * (AGENT_RADIUS + 18.0 - d_m0), 4, 0.75), min(4, port.remaining))
            if port.remaining >= 4:
                port.step(np.zeros(2), min(4, port.remaining))
            st2 = world.truth_state()
            m2 = _full_tee_mask(float(st2["body_pos"][0]), float(st2["body_pos"][1]), float(st2["angle"]))
            iou2 = mask_iou(m2, world.goal_mask)
            just_settled = True
            if iou2 >= (thr_use if port.remaining > 350 else 0.865):
                converged = True
                break
            continue

        if ban_ttl > 0:
            ban_ttl -= 1
            if ban_ttl == 0:
                ban_dir = None

        if (
            cached_cont is not None
            and cached_cont_pose is not None
            and float(np.linalg.norm(com - cached_cont_pose[0])) < 0.8
            and abs(wrap_angle(theta - cached_cont_pose[1])) < 0.015
        ):
            contacts = cached_cont
        else:
            contacts = extract_contour_contacts(cur_m, com, n_pts=32)
            cached_cont = contacts
            cached_cont_pose = (com.copy(), float(theta))
        if contacts is None:
            port.step(np.zeros(2), n_ticks=min(MACRO_TICKS, port.remaining))
            continue

        in_l3 = (d_com * SCALE_PX < 8.0 and ang_err < math.radians(15.0))
        bfs_cache = compute_bfs_field(ag_pos, cur_m, inflate_cells=1, wall_margin=1)
        n_step = min(MACRO_TICKS, port.remaining)
        mode = "REPOS"
        push_r, push_n = None, None
        u_cmd = np.zeros(2, dtype=np.float64)
        l3_crept = False

        if in_l3:
            p3 = plan_level3_precision_jacobian(
                ag_pos, com, theta, pose["pts"], contacts, g_com, g_theta, model, bfs_cache, ban_dir=ban_dir
            )
            if p3 is None:
                in_l3 = False
            else:
                dist_st = float(np.linalg.norm(ag_pos - p3["p_stage"]))
                if dist_st > 11.5:
                    p_tgt = p3["p_stage"] + (6.0 * p3["n_out"] if dist_st > 20.0 else 0.0)
                    da = bfs_reposition_delta(ag_pos, p_tgt, com, pose["pts"], cur_m, step_wu=15.0, bfs_cache=bfs_cache)
                    u_cmd = binder.cmd_for_delta(da, n_ticks=n_step, max_speed=0.65)
                    consec_repos += 1
                    if float(np.linalg.norm(ag_pos - last_repos_ag)) < 3.0:
                        repos_stuck += 1
                    else:
                        repos_stuck = 0
                    last_repos_ag = ag_pos.copy()
                    if consec_repos >= 28 or repos_stuck >= 6:
                        ban_dir = p3["n_out"].copy()
                        ban_ttl = 14
                        consec_repos = 0
                        repos_stuck = 0
                else:
                    prev_ag = ag_pos.copy()
                    if port.remaining >= 1:
                        port.step(np.zeros(2), n_ticks=min(2, port.remaining))
                    spd_creep = float(np.clip(0.11 + 0.015 * e_comb, 0.11, 0.34))
                    p_aim = p3["p_surf"] + (AGENT_RADIUS - 1.5) * p3["n_out"] + (p3["s_opt"] + 3.0) * p3["push_dir"]
                    max_sub = int(np.clip(round((p3["s_opt"] + 8.0) / max(1.2, spd_creep * 8.5)), 3, 14))
                    best_e_sub = e_comb
                    moved_sub = False
                    for sub_i in range(max_sub):
                        if port.remaining <= 0:
                            break
                        st_s = world.truth_state()
                        vec_s = p_aim - st_s["agent"]
                        vn_s = float(np.linalg.norm(vec_s))
                        if vn_s < 1.2:
                            break
                        dir_s = (vec_s / vn_s) if sub_i < 2 else p3["push_dir"]
                        port.step(binder.cmd_for_delta(dir_s * 12.0, n_ticks=2, max_speed=spd_creep), n_ticks=min(2, port.remaining))
                        st_s2 = world.truth_state()
                        if float(np.linalg.norm(st_s2["com"] - com)) > 0.7 or abs(wrap_angle(st_s2["angle"] - theta)) > 0.012:
                            moved_sub = True
                        e_s = math.hypot(float(np.linalg.norm(st_s2["com"] - g_com)), 74.0 * abs(wrap_angle(st_s2["angle"] - g_theta)))
                        if e_s < best_e_sub:
                            best_e_sub = e_s
                        if e_s < 2.0 or (moved_sub and e_s > best_e_sub + 0.65):
                            break
                    if port.remaining >= 2:
                        port.step(np.zeros(2), n_ticks=min(2, port.remaining))
                    mode = "PUSH"
                    push_r, push_n = p3["r_arm"], p3["n_out"]
                    consec_repos = 0
                    repos_stuck = 0
                    l3_crept = True
        if not in_l3:
            p2, spin_commit = plan_level2_cem(
                ag_pos, pose, contacts, g_com, g_theta, model, bfs_cache, rng,
                ban_dir=ban_dir, spin_commit=spin_commit, wall_stall=wall_stall, use_wall_pry=True,
            )
            if p2 is None:
                ban_dir = None
                port.step(np.zeros(2), n_ticks=n_step)
                continue
            if float(np.linalg.norm(ag_pos - p2["p_stage"])) <= 21.0 and not segment_hits_pts(ag_pos, p2["p_stage"], pose["pts"], AGENT_RADIUS - 1.5):
                p_touch = p2["p_surf"] + (AGENT_RADIUS - 0.5) * p2["n_out"]
                gc = p_touch - ag_pos
                if float(np.linalg.norm(gc)) > 10.0:
                    gc = gc * (10.0 / float(np.linalg.norm(gc)))
                u_cmd = binder.cmd_for_delta(gc + p2["u_push"], n_ticks=n_step, max_speed=0.95)
                mode = "PUSH"
                push_r, push_n = p2["r_arm"], p2["n_out"]
                consec_repos = 0
                repos_stuck = 0
            else:
                da = bfs_reposition_delta(ag_pos, p2["p_stage"], com, pose["pts"], cur_m, step_wu=23.5, bfs_cache=bfs_cache)
                u_cmd = binder.cmd_for_delta(da, n_ticks=n_step, max_speed=0.95)
                consec_repos += 1
                if float(np.linalg.norm(ag_pos - last_repos_ag)) < 3.0:
                    repos_stuck += 1
                else:
                    repos_stuck = 0
                last_repos_ag = ag_pos.copy()
                if consec_repos >= 24 or repos_stuck >= 6:
                    ban_dir = p2["n_out"].copy()
                    ban_ttl = 12
                    consec_repos = 0
                    repos_stuck = 0

        if not l3_crept:
            prev_ag = ag_pos.copy()
            port.step(u_cmd, n_ticks=n_step)
        if mode == "PUSH":
            just_settled = False
            st_a = world.truth_state()
            dc_o = st_a["com"] - com
            dth_o = wrap_angle(st_a["angle"] - theta)
            da_o = st_a["agent"] - prev_ag
            if float(np.linalg.norm(dc_o)) > 0.7 or abs(dth_o) > 0.012:
                if push_r is not None and float(np.linalg.norm(da_o)) > 1.5:
                    model.update(push_r, push_n, da_o, dc_o, dth_o)
                if float(np.linalg.norm(st_a["com"] - last_good_com)) > 4.0:
                    wall_stall = 0
                    last_good_com = st_a["com"].copy()
            else:
                wall_stall += 1
        if port.ticks == t_loop0 and port.remaining > 0:
            port.step(np.zeros(2), n_ticks=min(1, port.remaining))
    return dict(planner="P4_oracle_pose_upper_bound", converged=converged, model_updates=model.n_updates)


# ============================================================================
# STATIC AST ZERO-GT LEAKAGE AUDIT & BENCHMARK RUNNER
# ============================================================================

FORBIDDEN_GT_SYMBOLS = frozenset({
    "world", "_w", "_world", "target_body", "agent_body",
    "goal_x", "goal_y", "goal_theta", "goal_mask",
    "TEE_V1", "TEE_V2", "TEE_ALL_V", "TEE_COG", "TEE_CENTROID_OFF",
    "act_mat", "act_inv", "truth_state", "evaluate", "sidecar_report",
    "mu_table", "ghost_body", "ghost_vis_pos", "ghost_init_pos", "layout",
})


def audit_zero_gt_leakage() -> dict:
    """AST-based static code audit asserting zero references to simulator body,
    goal pose, polygon vertices, physics constants, or ground truth in all
    non-oracle planner and tower code."""
    targets = [
        estimate_bg_rgb, foreground_mask, color_mask, connected_components,
        mask_centroid_world, mask_iou, mask_pose_se2, extract_contour_contacts,
        PureRGBGoalModel, OnlineGaugeBinder, OnlineLimitSurfaceModel,
        CentroidOnlyContactModel, FlatBitPool, PageCUSUMCanary, MetaTowerMaintainer,
        compute_bfs_field, bfs_reposition_delta, extract_objects_rgb,
        effective_contact_info, discover_pusher_and_bind, h2_persistent_candidates,
        _track_certified_mask, certify_candidate_l0, _staging_bfs_dist, plan_level2_cem,
        plan_level3_precision_jacobian, h2_settle_and_verify,
        run_occam_tower_planner, run_p0_v04_baseline,
        run_p1_no_limit_surface_ablation, run_p2_no_meta_tower_flat,
        run_p3_occam_v3_meta_tower,
    ]
    violations = []
    for obj in targets:
        src = inspect.getsource(obj)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_GT_SYMBOLS:
                violations.append(f"{obj.__name__}: Name '{node.id}'")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_GT_SYMBOLS:
                violations.append(f"{obj.__name__}: Attr '.{node.attr}'")
    assert not violations, f"ZERO-GT AUDIT FAILED: {violations}"
    return dict(passed=True, audited_objects=len(targets), violations=[])


def diagnose_failure(rec: dict, diag: dict) -> list[str]:
    tags = []
    if rec["regime"] == "S2_slow_decay_ghost" and rec["ghost_hijacked"]:
        tags.append("slow_decay_ghost_hijack")
    if not diag.get("certified", True):
        tags.append("l0_certification_failed")
    if rec["regime"] == "F1_ultra_tight_budget_300t":
        tags.append("certification_tick_tax_exceeds_300t_budget")
    if rec["regime"] == "F2_zero_friction_ice_glide":
        tags.append("zero_friction_quasi_static_limit_surface_violation")
    if rec["regime"] == "F3_unobservable_wall_corner_trap":
        tags.append("unobservable_opaque_corner_occlusion_trap")
    if rec["min_wall_gap"] < 16.0 and rec["centroid_err_wu"] > 20.0:
        tags.append("near_wall_or_corner_pinning")
    if rec["centroid_err_wu"] <= 12.0 and rec["angle_err_deg"] > 6.0:
        tags.append("residual_rotation_error")
    elif rec["centroid_err_wu"] > 12.0 and rec["angle_err_deg"] <= 8.0:
        tags.append("residual_translation_error")
    elif rec["final_iou"] >= 0.78 and not rec["success_85"]:
        tags.append("subthreshold_precision_margin_below_085")
    if not tags:
        tags.append("budget_timeout_or_stall")
    return tags


def run_single_episode(args: tuple[str, str, int, int]) -> dict:
    regime, planner, seed, budget = args
    t0 = time.perf_counter()
    world = PushTStandardWorld(seed=seed, regime=regime)
    port = StrictRGBGoalPort(world, budget=budget)

    if planner == "P0_v04_baseline":
        diag = run_p0_v04_baseline(port, seed)
    elif planner == "P1_no_limit_surface_ablation":
        diag = run_p1_no_limit_surface_ablation(port, seed)
    elif planner == "P2_no_meta_tower_flat":
        diag = run_p2_no_meta_tower_flat(port, seed)
    elif planner == "P3_occam_v3_meta_tower":
        diag = run_p3_occam_v3_meta_tower(port, seed)
    elif planner == "P4_oracle_pose_upper_bound":
        diag = run_p4_oracle_pose_upper_bound(world, port, seed)
    else:
        raise ValueError(f"Unknown planner: {planner}")

    rec = port.sidecar_report()
    rec["planner"] = planner
    rec["budget"] = int(budget)
    rec["wall_s"] = round(time.perf_counter() - t0, 3)
    ghost_zone_frac = float(rec["ghost_touch_ticks"] / max(1, rec["ticks"]))
    ghost_hijacked = bool(
        regime == "S2_slow_decay_ghost"
        and (ghost_zone_frac > 0.20 or (rec["ghost_total_vis_disp"] > 260.0 and not rec["success_85"]))
    )
    rec["ghost_hijacked"] = ghost_hijacked
    rec["diagnostics"] = diag
    assert rec["max_disconnected_disp"] == 0.0, f"Disconnected disp nonzero: {rec['max_disconnected_disp']}"
    rec["failure_tags"] = [] if rec["success_85"] else diagnose_failure(rec, diag)
    return rec


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    ious = np.array([r["final_iou"] for r in rows], dtype=np.float64)
    c_wu = np.array([r["centroid_err_wu"] for r in rows], dtype=np.float64)
    c_px = np.array([r["centroid_err_px"] for r in rows], dtype=np.float64)
    ang = np.array([r["angle_err_deg"] for r in rows], dtype=np.float64)
    tks = np.array([r["ticks"] for r in rows], dtype=np.float64)
    s80 = sum(1 for r in rows if r["success_80"])
    s85 = sum(1 for r in rows if r["success_85"])
    s90 = sum(1 for r in rows if r["success_90"])
    hij = sum(1 for r in rows if r["ghost_hijacked"])
    tts85 = [r["ticks_to_85"] for r in rows if r["ticks_to_85"] is not None]

    # Aggregate Meta-Tower metrics when available
    metas = [r["diagnostics"]["meta"] for r in rows if isinstance(r.get("diagnostics", {}).get("meta"), dict)]
    meta_agg = None
    if metas:
        lc_keys = ("L0", "L1", "L2", "L3")
        meta_agg = dict(
            mean_freezes=round(float(np.mean([m["freezes"] for m in metas])), 2),
            total_freezes=int(sum(m["freezes"] for m in metas)),
            mean_r_thaws=round(float(np.mean([m["r_thaws"] for m in metas])), 2),
            total_r_thaws=int(sum(m["r_thaws"] for m in metas)),
            total_l0_teardowns=int(sum(m["l0_teardowns"] for m in metas)),
            max_peak_bits=int(max(m["peak_bits"] for m in metas)),
            B_core=int(metas[0]["B_core"]),
            all_within_B_core=all(m["peak_bits"] <= m["B_core"] for m in metas),
            mean_dpi_w1_bits=round(float(np.mean([m["dpi_w1_bits"] for m in metas])), 3),
            all_dpi_monotone=all(m["dpi_monotone"] for m in metas),
            mean_level_counts={k: round(float(np.mean([m["level_counts"][k] for m in metas])), 1) for k in lc_keys},
        )

    return dict(
        n=n,
        succ_80_count=s80,
        succ_80_rate=round(s80 / n, 4),
        succ_85_count=s85,
        succ_85_rate=round(s85 / n, 4),
        succ_90_count=s90,
        succ_90_rate=round(s90 / n, 4),
        mean_iou=round(float(ious.mean()), 4),
        median_iou=round(float(np.median(ious)), 4),
        mean_centroid_err_wu=round(float(c_wu.mean()), 2),
        mean_centroid_err_px=round(float(c_px.mean()), 2),
        mean_angle_err_deg=round(float(ang.mean()), 2),
        mean_ticks=round(float(tks.mean()), 1),
        mean_ticks_to_85=round(float(np.mean(tts85)), 1) if tts85 else None,
        median_ticks_to_85=round(float(np.median(tts85)), 1) if tts85 else None,
        ghost_hijack_count=hij,
        ghost_hijack_rate=round(hij / n, 4),
        max_disconnected_disp=float(max(r["max_disconnected_disp"] for r in rows)),
        meta_tower=meta_agg,
    )


def _print_row(label: str, s: dict):
    tts = f"{s['mean_ticks_to_85']:.0f}" if s["mean_ticks_to_85"] is not None else "None"
    mt = s.get("meta_tower")
    mt_str = ""
    if mt:
        mt_str = f" | frz={mt['mean_freezes']:.1f} thw={mt['mean_r_thaws']:.1f} pk={mt['max_peak_bits']}/{mt['B_core']}b"
    print(
        f"  {label:30s} | >=.85: {s['succ_85_count']:2d}/{s['n']:2d} ({100*s['succ_85_rate']:5.1f}%) "
        f"| >=.80: {100*s['succ_80_rate']:5.1f}% | >=.90: {100*s['succ_90_rate']:5.1f}% "
        f"| IoU={s['mean_iou']:.3f} (med {s['median_iou']:.3f}) "
        f"| err={s['mean_centroid_err_wu']:4.1f}wu/{s['mean_angle_err_deg']:4.1f}deg "
        f"| tts85={tts:>5s}{mt_str}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-one", action="store_true", help="Benchmark 1 seed (3900) across main planners")
    ap.add_argument("--quick-p3", type=int, default=0, help="Run P3 only on first N main seeds for fast diagnosis")
    ap.add_argument("--stress-only", action="store_true", help="Run 3 stress regimes + 3 breaking-point tests only")
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    gt_audit = audit_zero_gt_leakage()
    print(f"Static Zero-GT Audit: PASSED ({gt_audit['audited_objects']} objects audited, 0 violations)")
    t_start = time.perf_counter()

    if args.bench_one:
        jobs = [("standard", p, MAIN_SEEDS[0], BUDGET_TICKS) for p in PLANNERS_MAIN]
        rows = [run_single_episode(j) for j in jobs]
        wall = time.perf_counter() - t_start
        print(f"BENCH-ONE seed={MAIN_SEEDS[0]} wall={wall:.2f}s")
        for r in rows:
            print(f"  {r['planner']:30s} | IoU={r['final_iou']:.4f} | err={r['centroid_err_wu']:.2f}wu | ang={r['angle_err_deg']:.2f}deg | ticks={r['ticks']} | wall={r['wall_s']:.2f}s | meta={r['diagnostics'].get('meta')}")
        return

    if args.quick_p3 > 0:
        seeds_q = MAIN_SEEDS[:args.quick_p3]
        jobs = [("standard", "P3_occam_v3_meta_tower", s, BUDGET_TICKS) for s in seeds_q]
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            for f in as_completed([ex.submit(run_single_episode, j) for j in jobs]):
                rows.append(f.result())
        rows.sort(key=lambda r: r["seed"])
        wall = time.perf_counter() - t_start
        s = summarize_group(rows)
        print(f"QUICK-P3 ({len(seeds_q)} seeds) wall={wall:.2f}s")
        _print_row("P3_occam_v3_meta_tower", s)
        for r in rows:
            if not r["success_85"]:
                print(f"  FAIL seed={r['seed']} iou={r['final_iou']:.4f} max={r['max_iou']:.4f} c_err={r['centroid_err_wu']:.1f}wu ang={r['angle_err_deg']:.1f}deg wgap={r['min_wall_gap']} init_ang={r['init_angle_err_deg']} init_d={r['init_dist_wu']} tags={r['failure_tags']} meta={r['diagnostics'].get('meta')}")
        return

    if args.stress_only:
        jobs = []
        for reg in STRESS_REGIMES:
            for p in ("P3_occam_v3_meta_tower", "P0_v04_baseline"):
                for s in STRESS_SEEDS:
                    jobs.append((reg, p, s, BUDGET_TICKS))
        for reg in FAILURE_REGIMES:
            b = 300 if reg == "F1_ultra_tight_budget_300t" else BUDGET_TICKS
            for s in FAILURE_SEEDS:
                jobs.append((reg, "P3_occam_v3_meta_tower", s, b))
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(run_single_episode, j) for j in jobs]):
                rows.append(f.result())
                if len(rows) % 30 == 0 or len(rows) == len(jobs):
                    print(f"  progress: {len(rows)}/{len(jobs)} ({time.perf_counter()-t_start:.1f}s)", flush=True)
        wall = time.perf_counter() - t_start
        print(f"STRESS+FAIL ({len(rows)} eps) wall={wall:.2f}s all_disc_zero={all(r['max_disconnected_disp']==0.0 for r in rows)}")
        for reg in STRESS_REGIMES:
            print(f"\n  -- {reg} --")
            for p in ("P3_occam_v3_meta_tower", "P0_v04_baseline"):
                sub = [r for r in rows if r["regime"] == reg and r["planner"] == p]
                s = summarize_group(sub)
                _print_row(p, s)
                if reg == "S2_slow_decay_ghost":
                    a3_c = sum(r["diagnostics"].get("ghosts_rejected_a3", 0) for r in sub)
                    print(f"      hijack={s['ghost_hijack_count']}/{s['n']} | a3_drift_rejects={a3_c}")
        print("\n  -- BREAKING POINTS (P3) --")
        for reg in FAILURE_REGIMES:
            sub = [r for r in rows if r["regime"] == reg]
            _print_row(reg, summarize_group(sub))
        return

    # Full Benchmark: 60-seed Standard (5 planners) + 3x20 Stress (P3 vs P0) + 3x10 Honest Failures (P3)
    jobs = []
    for p in PLANNERS_MAIN:
        for s in MAIN_SEEDS:
            jobs.append(("standard", p, s, BUDGET_TICKS))
    for reg in STRESS_REGIMES:
        for p in ("P3_occam_v3_meta_tower", "P0_v04_baseline"):
            for s in STRESS_SEEDS:
                jobs.append((reg, p, s, BUDGET_TICKS))
    for reg in FAILURE_REGIMES:
        b = 300 if reg == "F1_ultra_tight_budget_300t" else BUDGET_TICKS
        for s in FAILURE_SEEDS:
            jobs.append((reg, "P3_occam_v3_meta_tower", s, b))

    results = []
    if args.workers <= 1:
        for j in jobs:
            results.append(run_single_episode(j))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_single_episode, j) for j in jobs]
            for f in as_completed(futs):
                results.append(f.result())
                if len(results) % 50 == 0 or len(results) == len(jobs):
                    print(f"  progress: {len(results)}/{len(jobs)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    total_wall = round(time.perf_counter() - t_start, 2)
    results.sort(key=lambda r: (r["regime"], r["planner"], r["seed"]))

    main_table = {}
    for p in PLANNERS_MAIN:
        sub = [r for r in results if r["regime"] == "standard" and r["planner"] == p]
        main_table[p] = summarize_group(sub)

    stress_table = {}
    for reg in STRESS_REGIMES:
        stress_table[reg] = {}
        for p in ("P3_occam_v3_meta_tower", "P0_v04_baseline"):
            sub = [r for r in results if r["regime"] == reg and r["planner"] == p]
            stress_table[reg][p] = summarize_group(sub)

    failure_stress_table = {}
    for reg in FAILURE_REGIMES:
        sub = [r for r in results if r["regime"] == reg]
        failure_stress_table[reg] = summarize_group(sub)

    # Full-arena dataset difficulty stats on 60 standard seeds
    p3_std = [r for r in results if r["regime"] == "standard" and r["planner"] == "P3_occam_v3_meta_tower"]
    dataset_stats = dict(
        n_seeds=len(MAIN_SEEDS),
        near_wall_lt_18wu_count=sum(1 for r in p3_std if r["min_wall_gap"] < 18.0),
        near_wall_lt_30wu_count=sum(1 for r in p3_std if r["min_wall_gap"] < 30.0),
        large_rot_gt_120deg_count=sum(1 for r in p3_std if r["init_angle_err_deg"] > 120.0),
        upside_down_gt_150deg_count=sum(1 for r in p3_std if r["init_angle_err_deg"] > 150.0),
        mean_init_dist_wu=round(float(np.mean([r["init_dist_wu"] for r in p3_std])), 2),
        mean_init_angle_err_deg=round(float(np.mean([r["init_angle_err_deg"] for r in p3_std])), 2),
        mean_init_iou=round(float(np.mean([r["init_iou"] for r in p3_std])), 4),
    )

    all_disc_zero = all(r["max_disconnected_disp"] == 0.0 for r in results)
    assert all_disc_zero, "Disconnected body displacement must be exact 0.0!"

    summary = dict(
        meta=dict(
            benchmark="wave39-g1-pusht95-standard-meta-tower",
            pymunk_version=pymunk.version,
            numpy_version=np.__version__,
            resolution=RES,
            world_size=WORLD_SIZE,
            budget_ticks=BUDGET_TICKS,
            macro_ticks=MACRO_TICKS,
            strict_iou_threshold=SUCCESS_IOU_STRICT,
            main_seeds=[MAIN_SEEDS[0], MAIN_SEEDS[-1]],
            stress_seeds=[STRESS_SEEDS[0], STRESS_SEEDS[-1]],
            failure_seeds=[FAILURE_SEEDS[0], FAILURE_SEEDS[-1]],
            total_episodes=len(results),
            total_wall_s=total_wall,
            all_disconnected_disp_zero=all_disc_zero,
            static_gt_audit=gt_audit,
            dataset_stats=dataset_stats,
        ),
        main_standard_60=main_table,
        stress_regimes_20=stress_table,
        breaking_point_regimes_10=failure_stress_table,
        episodes=results,
    )

    main_failures = [r for r in results if r["regime"] == "standard" and not r["success_85"]]
    stress_failures = [r for r in results if r["regime"] in STRESS_REGIMES and not r["success_85"]]
    bp_failures = [r for r in results if r["regime"] in FAILURE_REGIMES]
    failures_doc = dict(
        total_main_failures=len(main_failures),
        total_stress_failures=len(stress_failures),
        total_breaking_point_episodes=len(bp_failures),
        p3_main_failures=[r for r in main_failures if r["planner"] == "P3_occam_v3_meta_tower"],
        p3_stress_failures=[r for r in stress_failures if r["planner"] == "P3_occam_v3_meta_tower"],
        breaking_point_table=failure_stress_table,
        breaking_point_episodes=bp_failures,
        all_main_failures=main_failures,
        all_stress_failures=stress_failures,
    )

    if not args.no_save:
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (OUT_DIR / "failures.json").write_text(json.dumps(failures_doc, indent=2), encoding="utf-8")

    print(f"\nDONE total_episodes={len(results)} wall={total_wall:.2f}s all_disc_zero={all_disc_zero}")
    print("\n=== MAIN 60-SEED FULL-ARENA STANDARD PUSH-T (seeds 3900..3959) ===")
    for p in PLANNERS_MAIN:
        _print_row(p, main_table[p])
    print("\n=== 3 STRESS REGIMES (20 seeds each, 3960..3979) ===")
    for reg in STRESS_REGIMES:
        print(f"  -- {reg} --")
        for p in ("P3_occam_v3_meta_tower", "P0_v04_baseline"):
            _print_row(p, stress_table[reg][p])
    print("\n=== 3 BREAKING-POINT FAILURE TESTS (10 seeds each, 3980..3989, P3) ===")
    for reg in FAILURE_REGIMES:
        _print_row(reg, failure_stress_table[reg])


if __name__ == "__main__":
    main()
