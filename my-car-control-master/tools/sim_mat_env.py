"""Headless closed-loop Play-Mat FPV video simulator for modular_driver.

Generates perspective 640x360 @ 25 fps FPV camera frames from the exact Unity
play-mat geometry (BuildPlayMatTrack.cs: 20.0m x 29.232m mat, 2.80m road width,
60-point closed Catmull-Rom spline, 0.764m dash period), feeds every raw frame
into the unmodified ``modular_driver`` perception + ``LapController`` pipeline,
and steps Ackermann bicycle kinematics from the resulting 8-bit ``<wheel, speed>``
commands.

Supports standardized Task 8 triplet recording (``original.mp4``, ``overlay.mp4``,
``commands.csv``) plus optional overhead sky-camera video (``sky_view.mp4``),
light/white-dash and ``--dark-dashes`` mat modes, and a reusable ``run_sim_race``
Python API for benchmarks and automated tests.

Usage examples::

    python tools/sim_mat_env.py --mode white --frames 200 --record-dir out/sim_white
    python tools/sim_mat_env.py --mode auto --frames 500 --record-dir out/sim_auto --sky-video
    python tools/sim_mat_env.py --mode auto --dark-dashes --frames 400 --record-dir out/sim_black
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# Ensure my-car-control-master is importable when invoked from anywhere
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modular_driver.camera import prepare_frame
from modular_driver.config import (
    AUTO_SCAN_CONFIRM_FRAMES,
    AUTO_SPEED,
    AUTO_SPEED_MAX_SHIFT,
    AUTO_SPEED_MIN_SHIFT,
    BACKUP_ENABLED,
    CENTER,
    DEFAULT_SPEED_SHIFT,
    FOCAL_FRACTION,
    LINE_MODE,
    MAP_MEMORY,
    STEADY_SPEED,
    STEER_GAIN,
    STEER_LOCK_TICKS,
    THROTTLE_STOP,
    TURN_BOOST,
)
from modular_driver.controller import LapController
from modular_driver.display import create_minimap, draw_view
from modular_driver.drive_auto import AUTO_VARIANT
from modular_driver.drive_black import BLACK_VARIANT
from modular_driver.drive_white import WHITE_VARIANT
from modular_driver.models import Command
from modular_driver.perception_auto import AdaptiveDashFinder, MatColorScanner
from modular_driver.runner import DriverVariant

# =============================================================================
# Exact Unity Play-Mat Geometry (Assets/Editor/BuildPlayMatTrack.cs)
# =============================================================================
MAT_WIDTH_M = 20.0
MAT_ASPECT = 1.4616
MAT_LENGTH_M = MAT_WIDTH_M * MAT_ASPECT  # 29.232 m
ROAD_WIDTH_M = 2.80                      # 0.140 * MAT_WIDTH_M
ROAD_HALF_W_M = ROAD_WIDTH_M * 0.5       # 1.40 m
DASH_PERIOD_M = 0.764                    # 3.055 / 4 m
DASH_LENGTH_M = 0.35                     # ~0.34 m (~0.45 * P in camera heights)
DASH_WIDTH_M = 0.14                      # ~0.14-0.16 m
START_FINISH_UV = (0.858, 0.595)
SPAWN_UV = (0.856, 0.5565)

# Exact 60 uniform arc-length centerline markers (CCW following chevron direction)
TRACK_MARKERS_UV: tuple[tuple[float, float], ...] = (
    (0.86000, 0.82102),  # 0
    (0.85911, 0.76375),  # 1
    (0.85823, 0.70649),  # 2
    (0.85734, 0.64922),  # 3
    (0.85646, 0.59196),  # 4
    (0.85557, 0.53469),  # 5
    (0.85469, 0.47743),  # 6
    (0.85380, 0.42016),  # 7
    (0.85291, 0.36289),  # 8
    (0.85203, 0.30563),  # 9
    (0.85114, 0.24836),  # 10
    (0.85026, 0.19110),  # 11
    (0.83278, 0.13615),  # 12
    (0.76366, 0.10697),  # 13
    (0.68103, 0.11334),  # 14
    (0.60202, 0.13219),  # 15
    (0.52103, 0.14585),  # 16
    (0.43819, 0.14110),  # 17
    (0.35892, 0.12286),  # 18
    (0.27837, 0.10777),  # 19
    (0.19718, 0.11541),  # 20
    (0.14709, 0.15919),  # 21
    (0.14300, 0.21618),  # 22
    (0.14395, 0.27341),  # 23
    (0.18229, 0.32242),  # 24
    (0.26041, 0.33867),  # 25
    (0.34411, 0.33867),  # 26
    (0.42782, 0.33867),  # 27
    (0.51152, 0.33867),  # 28
    (0.59514, 0.33958),  # 29
    (0.66383, 0.36853),  # 30
    (0.67355, 0.42333),  # 31
    (0.61727, 0.46286),  # 32
    (0.53443, 0.46730),  # 33
    (0.45072, 0.46730),  # 34
    (0.36702, 0.46730),  # 35
    (0.28833, 0.48244),  # 36
    (0.24698, 0.53019),  # 37
    (0.26702, 0.58396),  # 38
    (0.33674, 0.61234),  # 39
    (0.42031, 0.61371),  # 40
    (0.50395, 0.61524),  # 41
    (0.58008, 0.63595),  # 42
    (0.61712, 0.68596),  # 43
    (0.59650, 0.74021),  # 44
    (0.52856, 0.77155),  # 45
    (0.44606, 0.76691),  # 46
    (0.36464, 0.75362),  # 47
    (0.28268, 0.74245),  # 48
    (0.20591, 0.76210),  # 49
    (0.16780, 0.81179),  # 50
    (0.18794, 0.86619),  # 51
    (0.25591, 0.89754),  # 52
    (0.33942, 0.89970),  # 53
    (0.42313, 0.89970),  # 54
    (0.50683, 0.89970),  # 55
    (0.59054, 0.89970),  # 56
    (0.67424, 0.89970),  # 57
    (0.75788, 0.89883),  # 58
    (0.83042, 0.87323),  # 59
)

# =============================================================================
# Camera & Vehicle Calibration (matching Unity FPVCamera & RCCarPhysicsController)
# =============================================================================
SIM_FRAME_W = 640
SIM_FRAME_H = 360
SIM_FPS = 25.0
CAM_HEIGHT_M = 0.44
CAM_PITCH_DEG = -5.0          # pitched 5 deg upward -> horizon ~0.556-0.57
CAM_FWD_OFFSET_M = 0.213      # 0.28 * 0.76 car scale

WHEELBASE_M = 0.58
MAX_STEER_DEG = 28.0
STEER_SERVO_DEG_PER_S = 260.0
SPEED_PER_TICK_MPS = 0.145
MAX_FORWARD_MPS = 4.6
MAX_REVERSE_MPS = 2.2
ACCEL_LIMIT_MPS2 = 7.5
BRAKE_LIMIT_MPS2 = 12.0

PX_PER_M = 100.0              # 2000 x 2923 top-down play-mat texture

CSV_HEADER = [
    "time",
    "frame",
    "wheel",
    "speed",
    "state",
    "n_dashes",
    "n_candidates",
    "target_x",
    "target_z",
    "curvature",
    "turn_ahead_deg",
    "contrast",
    "road_v",
    "proc_ms",
    "hug_offset",
    "sim_x",
    "sim_y",
    "sim_yaw_deg",
    "sim_speed_mps",
]


def uv_to_world(u: float, v: float) -> tuple[float, float]:
    """Convert Unity play-mat UV to 2D world meters (x right, y north/+Z)."""
    return (u - 0.5) * MAT_WIDTH_M, (0.5 - v) * MAT_LENGTH_M


def world_to_tex(wx: np.ndarray | float, wy: np.ndarray | float, px_per_m: float = PX_PER_M):
    """Convert world meters (wx, wy) to top-down texture pixels (col, row)."""
    col = (wx + MAT_WIDTH_M * 0.5) * px_per_m
    row = (MAT_LENGTH_M * 0.5 - wy) * px_per_m
    return col, row


def _catmull_rom_closed(ctrl_pts: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    """Evaluate a uniform closed Catmull-Rom spline through ``ctrl_pts`` (N, 2)."""
    n = len(ctrl_pts)
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False, dtype=np.float64)
    t2 = t * t
    t3 = t2 * t
    out = np.empty((n * samples_per_seg, 2), dtype=np.float64)
    for i in range(n):
        p0 = ctrl_pts[(i - 1) % n]
        p1 = ctrl_pts[i]
        p2 = ctrl_pts[(i + 1) % n]
        p3 = ctrl_pts[(i + 2) % n]
        seg = 0.5 * (
            (2.0 * p1)[None, :]
            + (-p0 + p2)[None, :] * t[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
        )
        out[i * samples_per_seg : (i + 1) * samples_per_seg] = seg
    return out


def _resample_closed_arclength(pts: np.ndarray, step_m: float = 0.025) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Resample closed polyline uniformly by arc length; return (pts, tangents, normals, total_len)."""
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    n_samples = max(600, int(round(total_len / step_m)))
    s_new = np.linspace(0.0, total_len, n_samples, endpoint=False)
    xs = np.interp(s_new, cum, closed[:, 0])
    ys = np.interp(s_new, cum, closed[:, 1])
    res = np.stack([xs, ys], axis=1)

    nxt = np.roll(res, -1, axis=0)
    prv = np.roll(res, 1, axis=0)
    tang = nxt - prv
    tlen = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)
    tang /= tlen[:, None]
    # Right-hand normal (clockwise 90 deg from tangent in (x-right, y-north))
    normals = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    return res, tang, normals, total_len


def _find_unity_base_texture() -> str | None:
    """Locate Unity's PlayMatBase.png if present in the parent EX5 workspace."""
    workspace = os.path.dirname(_REPO_ROOT)
    candidate = os.path.join(
        workspace,
        "the simulation",
        "mini race car project sim",
        "Assets",
        "Track",
        "Textures",
        "PlayMatBase.png",
    )
    return candidate if os.path.isfile(candidate) else None


class PlayMatWorld:
    """High-resolution top-down play-mat surface + vectorized perspective FPV renderer."""

    def __init__(
        self,
        *,
        dark_dashes: bool = False,
        px_per_m: float = PX_PER_M,
        width: int = SIM_FRAME_W,
        height: int = SIM_FRAME_H,
        cam_height: float = CAM_HEIGHT_M,
        cam_pitch_deg: float = CAM_PITCH_DEG,
        use_unity_base_tex: bool = True,
    ) -> None:
        self.dark_dashes = bool(dark_dashes)
        self.px_per_m = float(px_per_m)
        self.width = int(width)
        self.height = int(height)
        self.cam_height = float(cam_height)
        self.cam_pitch_deg = float(cam_pitch_deg)

        ctrl = np.array([uv_to_world(u, v) for u, v in TRACK_MARKERS_UV], dtype=np.float64)
        dense = _catmull_rom_closed(ctrl, samples_per_seg=36)
        self.centerline, self.tangents, self.normals, self.track_length = _resample_closed_arclength(
            dense, step_m=0.025
        )
        self.ds = self.track_length / float(len(self.centerline))

        # Start/finish plane for lap counting
        self.sf_pos = np.array(uv_to_world(*START_FINISH_UV), dtype=np.float64)
        sf_idx = int(np.argmin(np.sum((self.centerline - self.sf_pos) ** 2, axis=1)))
        self.sf_fwd = self.tangents[sf_idx].copy()
        self.sf_right = self.normals[sf_idx].copy()

        # Spawn pose (on right straightaway facing +y, aligned with local track tangent)
        spawn_xy = np.array(uv_to_world(*SPAWN_UV), dtype=np.float64)
        sp_idx = int(np.argmin(np.sum((self.centerline - spawn_xy) ** 2, axis=1)))
        self.spawn_x = float(self.centerline[sp_idx, 0])
        self.spawn_y = float(self.centerline[sp_idx, 1])
        tx, ty = float(self.tangents[sp_idx, 0]), float(self.tangents[sp_idx, 1])
        self.spawn_yaw = math.atan2(tx, ty)

        # Render high-res top-down mat texture
        self.tex_w = int(round(MAT_WIDTH_M * self.px_per_m))
        self.tex_h = int(round(MAT_LENGTH_M * self.px_per_m))
        self.mat_bgr = self._render_mat_texture(use_unity_base_tex=use_unity_base_tex)
        self.border_bgr = (210, 212, 215) if self.dark_dashes else (184, 201, 212)

        # Precompute exact pinhole ground-hit tables and sky backdrop
        self._init_pinhole_tables()

    def _render_mat_texture(self, *, use_unity_base_tex: bool) -> np.ndarray:
        w, h = self.tex_w, self.tex_h
        rng = np.random.default_rng(42)

        if self.dark_dashes:
            # Bright matte white/light-grey play-mat for dark-dash / BlackDashFinder testing
            img = np.full((h, w, 3), (222, 224, 226), dtype=np.uint8)
            noise = rng.integers(-3, 4, size=(h // 4, w // 4, 1), dtype=np.int16)
            noise_big = cv2.resize(noise.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            img = np.clip(img.astype(np.float32) + noise_big[..., None], 0, 255).astype(np.uint8)
        else:
            base_path = _find_unity_base_texture() if use_unity_base_tex else None
            base_img = cv2.imread(base_path) if base_path else None
            if base_img is not None:
                img = cv2.resize(base_img, (w, h), interpolation=cv2.INTER_AREA)
            else:
                # Procedural play-mat grass + sand surround fallback
                img = np.full((h, w, 3), (62, 132, 68), dtype=np.uint8)
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), (95, 178, 198), thickness=int(0.8 * self.px_per_m))

        def world_pts_to_px(pts: np.ndarray) -> np.ndarray:
            cx, cy = world_to_tex(pts[:, 0], pts[:, 1], self.px_per_m)
            return np.stack([cx, cy], axis=1).astype(np.int32)

        # Helper to draw a closed ribbon between signed lateral offsets [off_a, off_b]
        def draw_ribbon(off_a: float, off_b: float, color: tuple[int, int, int]) -> None:
            left_pts = self.centerline + self.normals * off_a
            right_pts = self.centerline + self.normals * off_b
            # Draw as overlapping quads along the loop so self-crossing handles cleanly
            n = len(self.centerline)
            step = 4
            for i in range(0, n, step):
                j = (i + step) % n
                quad = np.array(
                    [left_pts[i], left_pts[j], right_pts[j], right_pts[i]],
                    dtype=np.float64,
                )
                cv2.fillConvexPoly(img, world_pts_to_px(quad), color, lineType=cv2.LINE_AA)

        if self.dark_dashes:
            # Dark-dash track: dark outer border + light-grey asphalt + crisp black dashes
            draw_ribbon(-ROAD_HALF_W_M - 0.14, ROAD_HALF_W_M + 0.14, (135, 138, 142))
            draw_ribbon(-ROAD_HALF_W_M, ROAD_HALF_W_M, (218, 220, 222))
            draw_ribbon(-ROAD_HALF_W_M + 0.03, -ROAD_HALF_W_M + 0.10, (115, 118, 122))
            draw_ribbon(ROAD_HALF_W_M - 0.10, ROAD_HALF_W_M - 0.03, (115, 118, 122))
            dash_color = (24, 24, 26)
        else:
            # Standard coloured play-mat matching PlayMatRoad.png (slate-navy asphalt, red/white curbs, white dashes)
            # 1. Alternating red/white rumble curbs outside road edges
            curb_inner = ROAD_HALF_W_M - 0.02
            curb_outer = ROAD_HALF_W_M + 0.18
            block_len_m = 0.55
            n = len(self.centerline)
            step = 3
            for i in range(0, n, step):
                j = (i + step) % n
                s_mid = (i + 0.5 * step) * self.ds
                is_red = (int(s_mid / block_len_m) % 2) == 0
                c_curb = (32, 32, 212) if is_red else (228, 228, 228)
                for side in (-1.0, 1.0):
                    p_in_a = self.centerline[i] + self.normals[i] * (side * curb_inner)
                    p_in_b = self.centerline[j] + self.normals[j] * (side * curb_inner)
                    p_out_a = self.centerline[i] + self.normals[i] * (side * curb_outer)
                    p_out_b = self.centerline[j] + self.normals[j] * (side * curb_outer)
                    quad = np.array([p_in_a, p_in_b, p_out_b, p_out_a], dtype=np.float64)
                    cv2.fillConvexPoly(img, world_pts_to_px(quad), c_curb, lineType=cv2.LINE_AA)

            # 2. Slate-navy asphalt road matching PlayMatRoad.png BGR ~(84, 60, 48)
            draw_ribbon(-ROAD_HALF_W_M, ROAD_HALF_W_M, (84, 60, 48))

            # 3. Crisp continuous white road-edge lines (matching BuildPlayMatTrack road texture)
            draw_ribbon(-ROAD_HALF_W_M + 0.05, -ROAD_HALF_W_M + 0.11, (226, 226, 226))
            draw_ribbon(ROAD_HALF_W_M - 0.11, ROAD_HALF_W_M - 0.05, (226, 226, 226))
            dash_color = (242, 242, 242)

        # 4. Dashed centerline with exact Unity period = 0.764 m
        n_dashes = int(round(self.track_length / DASH_PERIOD_M))
        period = self.track_length / float(max(1, n_dashes))
        half_len = DASH_LENGTH_M * 0.5
        half_w = DASH_WIDTH_M * 0.5
        n_pts = len(self.centerline)

        def sample_at_s(s_val: float) -> tuple[np.ndarray, np.ndarray]:
            idx_f = (s_val % self.track_length) / self.ds
            i0 = int(math.floor(idx_f)) % n_pts
            i1 = (i0 + 1) % n_pts
            a = idx_f - math.floor(idx_f)
            pt = (1.0 - a) * self.centerline[i0] + a * self.centerline[i1]
            nm = (1.0 - a) * self.normals[i0] + a * self.normals[i1]
            nm /= max(float(np.hypot(nm[0], nm[1])), 1e-9)
            return pt, nm

        for k in range(n_dashes):
            sc = (k + 0.5) * period
            p0, n0 = sample_at_s(sc - half_len)
            p1, n1 = sample_at_s(sc + half_len)
            quad = np.array(
                [p0 - n0 * half_w, p1 - n1 * half_w, p1 + n1 * half_w, p0 + n0 * half_w],
                dtype=np.float64,
            )
            cv2.fillConvexPoly(img, world_pts_to_px(quad), dash_color, lineType=cv2.LINE_AA)

        # 5. Start/Finish checkered line (just behind spawn, matching BuildPlayMatTrack)
        if not self.dark_dashes:
            cols, rows = 10, 2
            cell_w = (ROAD_WIDTH_M * 0.88) / cols
            cell_l = 0.24
            for r in range(rows):
                for c in range(cols):
                    lat0 = -ROAD_WIDTH_M * 0.44 + c * cell_w
                    lat1 = lat0 + cell_w
                    lng0 = (r - 1.0) * cell_l
                    lng1 = lng0 + cell_l
                    pts = np.array(
                        [
                            self.sf_pos + self.sf_right * lat0 + self.sf_fwd * lng0,
                            self.sf_pos + self.sf_right * lat1 + self.sf_fwd * lng0,
                            self.sf_pos + self.sf_right * lat1 + self.sf_fwd * lng1,
                            self.sf_pos + self.sf_right * lat0 + self.sf_fwd * lng1,
                        ],
                        dtype=np.float64,
                    )
                    col_bgr = (235, 235, 235) if ((r + c) % 2 == 0) else (32, 32, 34)
                    cv2.fillConvexPoly(img, world_pts_to_px(pts), col_bgr, lineType=cv2.LINE_AA)

        return img

    def _init_pinhole_tables(self) -> None:
        """Precompute car-frame ground hit coordinates (X_car, Z_car) for every image pixel."""
        w, h = self.width, self.height
        f = FOCAL_FRACTION * float(w)
        cx = w * 0.5
        cy = h * 0.5
        # Positive alpha tilts optical axis upward (Unity Euler X = -5 deg)
        alpha = math.radians(-self.cam_pitch_deg)
        ca, sa = math.cos(alpha), math.sin(alpha)

        u = np.arange(w, dtype=np.float32)[None, :]
        v = np.arange(h, dtype=np.float32)[:, None]
        rx = (u - cx) / f
        ry = (v - cy) / f
        rz = np.ones_like(ry)

        d_right = np.broadcast_to(rx, (h, w)).astype(np.float32)
        d_fwd = np.broadcast_to(rz * ca + ry * sa, (h, w)).astype(np.float32)
        d_down = np.broadcast_to(ry * ca - rz * sa, (h, w)).astype(np.float32)

        self.horizon_px = float(cy + f * math.tan(alpha))
        self.horizon_frac = self.horizon_px / float(h)
        self.ground_mask = d_down > 0.015
        safe_down = np.where(self.ground_mask, d_down, 1.0)

        # Ground intersection in car frame (meters; X right, Z forward)
        self.x_car = np.where(self.ground_mask, self.cam_height * (d_right / safe_down), 0.0).astype(np.float32)
        self.z_car = np.where(self.ground_mask, self.cam_height * (d_fwd / safe_down), 0.0).astype(np.float32)

        # Pre-render a realistic indoor sky/wall backdrop above the horizon
        backdrop = np.empty((h, w, 3), dtype=np.uint8)
        y_norm = np.clip(np.arange(h, dtype=np.float32) / max(1.0, self.horizon_px), 0.0, 1.0)
        if self.dark_dashes:
            top_col = np.array([212, 214, 218], dtype=np.float32)
            hor_col = np.array([232, 234, 236], dtype=np.float32)
        else:
            top_col = np.array([208, 178, 148], dtype=np.float32)  # soft sky/ceiling blue-grey
            hor_col = np.array([218, 224, 228], dtype=np.float32)  # bright indoor wall horizon
        grad = (top_col[None, :] * (1.0 - y_norm[:, None]) + hor_col[None, :] * y_norm[:, None]).astype(np.uint8)
        backdrop[:, :] = grad[:, None, :]
        # Subtle distant horizon trim band right above horizon line
        h_row = int(np.clip(round(self.horizon_px), 2, h - 2))
        wall_col = (188, 192, 198) if self.dark_dashes else (168, 178, 184)
        backdrop[max(0, h_row - 8) : h_row + 3, :] = wall_col
        self.backdrop = backdrop
        self.sky_mask = ~self.ground_mask

    def render_fpv(self, car_x: float, car_y: float, car_yaw: float) -> np.ndarray:
        """Render a 640x360 BGR perspective FPV frame from the car's roof camera."""
        sy = math.sin(car_yaw)
        cy = math.cos(car_yaw)
        cam_x = car_x + CAM_FWD_OFFSET_M * sy
        cam_y = car_y + CAM_FWD_OFFSET_M * cy

        wx = cam_x + self.z_car * sy + self.x_car * cy
        wy = cam_y + self.z_car * cy - self.x_car * sy

        map_x = ((wx + MAT_WIDTH_M * 0.5) * self.px_per_m).astype(np.float32)
        map_y = ((MAT_LENGTH_M * 0.5 - wy) * self.px_per_m).astype(np.float32)

        frame = cv2.remap(
            self.mat_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self.border_bgr,
        )
        frame[self.sky_mask] = self.backdrop[self.sky_mask]
        return frame

    def distance_to_centerline(self, x: float, y: float) -> float:
        """Minimum Euclidean distance (m) from (x, y) to the track centerline."""
        dx = self.centerline[:, 0] - x
        dy = self.centerline[:, 1] - y
        return float(math.sqrt(float(np.min(dx * dx + dy * dy))))

    def make_sky_background(self, sky_w: int = 540) -> tuple[np.ndarray, float]:
        """Return a resized top-down mat canvas for optional overhead sky_view.mp4."""
        scale = sky_w / float(self.tex_w)
        sky_h = int(round(self.tex_h * scale))
        # Ensure even height for mp4v compatibility
        if sky_h % 2 == 1:
            sky_h += 1
        bg = cv2.resize(self.mat_bgr, (sky_w, sky_h), interpolation=cv2.INTER_AREA)
        return bg, sky_w / MAT_WIDTH_M

    def draw_sky_frame(
        self,
        sky_bg: np.ndarray,
        sky_px_per_m: float,
        car_x: float,
        car_y: float,
        car_yaw: float,
        trail: list[tuple[float, float]],
        cmd: Command,
        speed_mps: float,
        frame_idx: int,
        laps: int,
    ) -> np.ndarray:
        """Draw the car, trail, and compact telemetry bar on the overhead sky view."""
        canvas = sky_bg.copy()
        sh, sw = canvas.shape[:2]

        def to_sky(wx: float, wy: float) -> tuple[int, int]:
            px = int(round((wx + MAT_WIDTH_M * 0.5) * sky_px_per_m))
            py = int(round((MAT_LENGTH_M * 0.5 - wy) * (sh / MAT_LENGTH_M)))
            return px, py

        if len(trail) >= 2:
            pts = np.array([to_sky(px, py) for px, py in trail[-600:]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)

        # Car oriented rectangle (0.85m long x 0.45m wide)
        sy, cy = math.sin(car_yaw), math.cos(car_yaw)
        hl, hw = 0.42, 0.23
        corners_local = [(-hw, hl), (hw, hl), (hw, -hl), (-hw, -hl)]
        poly = np.array(
            [to_sky(car_x + z * sy + x * cy, car_y + z * cy - x * sy) for x, z in corners_local],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, poly, (30, 60, 235), lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
        nose = to_sky(car_x + 0.75 * sy, car_y + 0.75 * cy)
        center = to_sky(car_x, car_y)
        cv2.arrowedLine(canvas, center, nose, (60, 255, 110), 2, cv2.LINE_AA, tipLength=0.35)

        cv2.rectangle(canvas, (0, 0), (sw, 34), (16, 18, 24), -1)
        hud_txt = (
            f"SKY VIEW  f={frame_idx:04d}  {cmd.state:<7s}  "
            f"v={speed_mps:4.2f}m/s  W={cmd.steering:3d} S={cmd.throttle:3d}  laps={laps}"
        )
        cv2.putText(canvas, hud_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        return canvas


@dataclass
class BicycleState:
    """Ackermann bicycle kinematic state."""

    x: float
    y: float
    yaw: float
    speed_mps: float = 0.0
    steer_deg: float = 0.0

    def step(self, wheel_byte: int, speed_byte: int, dt: float) -> float:
        """Advance state by ``dt`` seconds from 8-bit UDP commands; return distance moved (m)."""
        steer_norm = float(np.clip((int(wheel_byte) - CENTER) / float(STEER_LOCK_TICKS), -1.0, 1.0))
        target_steer_deg = steer_norm * MAX_STEER_DEG
        max_dsteer = STEER_SERVO_DEG_PER_S * dt
        self.steer_deg += float(np.clip(target_steer_deg - self.steer_deg, -max_dsteer, max_dsteer))

        raw_target_v = (int(speed_byte) - THROTTLE_STOP) * SPEED_PER_TICK_MPS
        target_v = float(np.clip(raw_target_v, -MAX_REVERSE_MPS, MAX_FORWARD_MPS))
        dv = target_v - self.speed_mps
        stopping = abs(target_v) < 0.05 or (abs(self.speed_mps) > 0.1 and math.copysign(1.0, target_v) != math.copysign(1.0, self.speed_mps))
        max_dv = (BRAKE_LIMIT_MPS2 if stopping else ACCEL_LIMIT_MPS2) * dt
        self.speed_mps += float(np.clip(dv, -max_dv, max_dv))

        substeps = 4
        sub_dt = dt / substeps
        tan_delta = math.tan(math.radians(self.steer_deg))
        dist = 0.0
        for _ in range(substeps):
            yaw_rate = (self.speed_mps / WHEELBASE_M) * tan_delta
            self.yaw = (self.yaw + yaw_rate * sub_dt + math.pi) % (2.0 * math.pi) - math.pi
            dx = self.speed_mps * math.sin(self.yaw) * sub_dt
            dy = self.speed_mps * math.cos(self.yaw) * sub_dt
            self.x += dx
            self.y += dy
            dist += math.hypot(dx, dy)
        return dist


def _build_driver_stack(
    mode: str,
    *,
    gain: float | None,
    speed_shift: int | None,
    line_mode: str | None,
    auto_speed: bool,
    map_memory: bool,
    scan_frames: int,
) -> tuple[DriverVariant, Any, LapController, MatColorScanner | None]:
    """Instantiate the unmodified modular_driver perception + controller stack for ``mode``."""
    if mode == "white":
        variant = WHITE_VARIANT
        controller = LapController()
    elif mode == "black":
        variant = BLACK_VARIANT
        controller = LapController()
    elif mode == "auto":
        variant = AUTO_VARIANT
        controller = LapController()
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of white, black, auto.")

    finder = variant.finder_factory()
    finder.line_mode = line_mode if line_mode is not None else (variant.default_line_mode or LINE_MODE)
    finder.flex_dashes = False

    scanner = (
        MatColorScanner(confirm_frames=max(1, int(scan_frames)), forced_polarity="auto")
        if variant.auto_color
        else None
    )
    if scanner is not None:
        scanner.set_flex_dashes(finder.flex_dashes)

    controller.gain = float(
        gain if gain is not None else (variant.default_gain if variant.default_gain is not None else STEER_GAIN)
    )
    controller.manual_trim = 0
    if speed_shift is not None:
        controller.speed_shift = int(speed_shift)
    elif variant.default_speed_shift is not None:
        controller.speed_shift = int(variant.default_speed_shift)
    else:
        controller.speed_shift = DEFAULT_SPEED_SHIFT
    controller.steady_speed = variant.default_steady_speed if variant.default_steady_speed is not None else STEADY_SPEED
    controller.auto_speed = bool(auto_speed) or (
        variant.default_auto_speed if variant.default_auto_speed is not None else AUTO_SPEED
    )
    controller.set_auto_speed_bounds(
        variant.default_auto_speed_min if variant.default_auto_speed_min is not None else AUTO_SPEED_MIN_SHIFT,
        variant.default_auto_speed_max if variant.default_auto_speed_max is not None else AUTO_SPEED_MAX_SHIFT,
    )
    controller.map_memory_enabled = bool(map_memory) or (
        variant.default_map_memory if variant.default_map_memory is not None else MAP_MEMORY
    )
    controller.turn_boost = float(
        variant.default_turn_boost if variant.default_turn_boost is not None else TURN_BOOST
    )
    controller.backup_enabled = (
        variant.default_backup_enabled if variant.default_backup_enabled is not None else BACKUP_ENABLED
    )
    if variant.default_backup_speed is not None:
        controller.backup_speed = int(variant.default_backup_speed)
    return variant, finder, controller, scanner


def run_sim_race(
    *,
    mode: str = "white",
    frames: int = 200,
    fps: float = SIM_FPS,
    dark_dashes: bool = False,
    record_dir: str | None = None,
    sky_video: bool = False,
    gain: float | None = None,
    speed_shift: int | None = None,
    line_mode: str | None = None,
    auto_speed: bool = False,
    map_memory: bool = False,
    scan_frames: int = AUTO_SCAN_CONFIRM_FRAMES,
    show_window: bool = False,
    world: PlayMatWorld | None = None,
) -> dict[str, Any]:
    """Run a deterministic closed-loop FPV video race and return measured metrics."""
    fps = float(fps)
    dt = 1.0 / fps
    n_frames = max(1, int(frames))

    if world is None:
        world = PlayMatWorld(dark_dashes=dark_dashes)
    car = BicycleState(x=world.spawn_x, y=world.spawn_y, yaw=world.spawn_yaw)

    variant, finder, controller, scanner = _build_driver_stack(
        mode,
        gain=gain,
        speed_shift=speed_shift,
        line_mode=line_mode,
        auto_speed=auto_speed,
        map_memory=map_memory,
        scan_frames=scan_frames,
    )
    if not variant.auto_color:
        controller.arm(0.0)

    minimap = create_minimap(
        window_name=f"Sim - {variant.window_name}",
        mode_label=f"Sim {variant.mode_label}",
        show_paint_feedback=variant.show_paint_feedback,
    )

    orig_writer = None
    ovl_writer = None
    sky_writer = None
    csv_file = None
    csv_writer = None
    sky_bg = None
    sky_px_per_m = 1.0

    if record_dir is not None:
        os.makedirs(record_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        orig_path = os.path.join(record_dir, "original.mp4")
        orig_writer = cv2.VideoWriter(orig_path, fourcc, fps, (world.width, world.height))
        if not orig_writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {orig_path}")
        csv_path = os.path.join(record_dir, "commands.csv")
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_HEADER)
        if sky_video:
            sky_bg, sky_px_per_m = world.make_sky_background(sky_w=540)
            sky_path = os.path.join(record_dir, "sky_view.mp4")
            sky_writer = cv2.VideoWriter(sky_path, fourcc, fps, (sky_bg.shape[1], sky_bg.shape[0]))
            if not sky_writer.isOpened():
                raise RuntimeError(f"Could not open VideoWriter for {sky_path}")

    # Telemetry accumulators
    wheels: list[int] = []
    speeds: list[int] = []
    proc_ms_list: list[float] = []
    chain_lens: list[int] = []
    car_speeds: list[float] = []
    trail: list[tuple[float, float]] = [(car.x, car.y)]

    track_frames = 0
    armed_frames = 0
    losses = 0
    prev_state = ""
    off_track_frames = 0
    total_distance = 0.0
    laps = 0
    last_lap_t = -10.0

    rel0 = np.array([car.x, car.y]) - world.sf_pos
    prev_sf_dot = float(np.dot(rel0, world.sf_fwd))

    wall_t0 = time.perf_counter()
    try:
        for frame_idx in range(n_frames):
            t_sim = frame_idx * dt

            # 1. Render raw 640x360 FPV video frame from car pose
            raw_frame = world.render_fpv(car.x, car.y, car.yaw)
            prepared = prepare_frame(raw_frame, extra_top_fraction=float(variant.extra_top_view))

            # 2. Run unmodified modular_driver perception + control loop
            scan_progress = None
            if scanner is not None and not scanner.locked:
                scan = scanner.step(prepared, want_mask=False)
                perc = scan.preview_perc
                scan_progress = (scan.progress, scan.total)
                if scan.locked_profile is not None:
                    prof = scan.locked_profile
                    dispatched = (
                        variant.white_variant
                        if prof.polarity == "bright"
                        else variant.black_variant
                    )
                    if dispatched is not None:
                        finder = dispatched.finder_factory()
                        finder.line_mode = (
                            line_mode
                            if line_mode is not None
                            else (dispatched.default_line_mode or finder.line_mode)
                        )
                        finder.flex_dashes = False
                        finder.set_horizon(scan.best_horizon)
                        if gain is None and dispatched.default_gain is not None:
                            controller.gain = float(dispatched.default_gain)
                        if speed_shift is None and dispatched.default_speed_shift is not None:
                            controller.speed_shift = int(dispatched.default_speed_shift)
                        if dispatched.default_turn_boost is not None:
                            controller.turn_boost = max(0.0, float(dispatched.default_turn_boost))
                        if dispatched.default_steady_speed is not None:
                            controller.steady_speed = bool(dispatched.default_steady_speed)
                        if not auto_speed and dispatched.default_auto_speed is not None:
                            controller.auto_speed = bool(dispatched.default_auto_speed)
                        if dispatched.default_auto_speed_min is not None:
                            controller.set_auto_speed_bounds(min_shift=int(dispatched.default_auto_speed_min))
                        if dispatched.default_auto_speed_max is not None:
                            controller.set_auto_speed_bounds(max_shift=int(dispatched.default_auto_speed_max))
                        if not map_memory and dispatched.default_map_memory is not None:
                            controller.map_memory_enabled = bool(dispatched.default_map_memory)
                            if not controller.map_memory_enabled:
                                controller.map_memory.reset()
                        minimap.show_paint_feedback = dispatched.show_paint_feedback
                        minimap.mode_label = f"Sim Auto ({dispatched.mode_label}): {prof.short_label}"
                    else:
                        if isinstance(finder, AdaptiveDashFinder):
                            finder.set_profile(prof)
                        finder.set_horizon(scan.best_horizon)
                        minimap.mode_label = f"Sim Auto: {prof.short_label}"
                    controller.arm(t_sim)
                    cmd = Command(CENTER, THROTTLE_STOP, state="DISARMED", detail=f"LOCKED [{prof.short_label}]")
                else:
                    cmd = Command(CENTER, THROTTLE_STOP, state="SCANNING", detail=scan.status_text)
            else:
                finder.turn_hint = controller.turn_hint(t_sim) if controller.armed else 0.0
                perc = finder.find(prepared, want_mask=False)
                cmd = controller.update(perc, t_sim)

            # 3. Record triplet outputs BEFORE stepping car to next frame
            mem_pts, mem_poly = (
                controller.map_memory.snapshot()
                if controller.map_memory_enabled
                else ([], np.zeros((0, 2), dtype=np.float64))
            )
            info = {
                "gain": controller.gain,
                "turn_trim": controller.turn_trim,
                "line_mode": finder.line_mode,
                "steady": controller.steady_speed,
                "auto_speed": controller.auto_speed,
                "auto_speed_min": controller.auto_speed_min,
                "auto_speed_max": controller.auto_speed_max,
                "auto_speed_level": controller.auto_speed_level,
                "map_memory": controller.map_memory_enabled,
                "map_memory_count": controller.map_memory.count,
                "map_memory_points": mem_pts,
                "map_memory_path": mem_poly,
                "turn_boost": controller.turn_boost,
                "backup": controller.backup_enabled,
                "backup_speed": controller.backup_speed,
                "override": controller.steer_override,
                "shift": controller.speed_shift,
                "age_ms": 0.0,
                "fps": fps,
                "auto_color": variant.auto_color,
                "color_profile": scanner.profile if scanner is not None else None,
                "scan_progress": scan_progress,
                "center_adjust_pct": finder.center_adjust_pct,
                "has_tuning": False,
                "timer_sec": t_sim,
                "timer_running": controller.armed,
                "timer_mark_sec": None,
                "timer_mark_idx": 0,
            }
            minimap.record_metrics(perc, cmd, info, t_sim)

            if orig_writer is not None:
                orig_writer.write(raw_frame)

            if record_dir is not None or show_window:
                view = draw_view(
                    perc,
                    cmd,
                    info,
                    grid=False,
                    show_mask=False,
                    minimap=minimap,
                    now=t_sim,
                    full_frame=raw_frame,
                )
                if record_dir is not None:
                    if ovl_writer is None:
                        ovl_path = os.path.join(record_dir, "overlay.mp4")
                        ovl_writer = cv2.VideoWriter(
                            ovl_path,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (view.shape[1], view.shape[0]),
                        )
                        if not ovl_writer.isOpened():
                            raise RuntimeError(f"Could not open VideoWriter for {ovl_path}")
                    ovl_writer.write(view)
                if show_window:
                    cv2.imshow("Play-Mat FPV Simulator", view)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            if sky_writer is not None and sky_bg is not None:
                sky_frame = world.draw_sky_frame(
                    sky_bg,
                    sky_px_per_m,
                    car.x,
                    car.y,
                    car.yaw,
                    trail,
                    cmd,
                    car.speed_mps,
                    frame_idx,
                    laps,
                )
                sky_writer.write(sky_frame)

            if csv_writer is not None:
                tgt = perc.target or (float("nan"), float("nan"))
                csv_writer.writerow(
                    [
                        f"{t_sim:.6f}",
                        frame_idx,
                        int(cmd.steering),
                        int(cmd.throttle),
                        cmd.state,
                        perc.n_chain,
                        len(perc.dashes),
                        f"{tgt[0]:.3f}",
                        f"{tgt[1]:.3f}",
                        f"{perc.curvature:.4f}",
                        f"{math.degrees(perc.turn_ahead):.1f}",
                        f"{perc.contrast:.2f}",
                        f"{perc.road_v:.1f}",
                        f"{perc.proc_ms:.2f}",
                        f"{perc.hug_offset:.3f}",
                        f"{car.x:.4f}",
                        f"{car.y:.4f}",
                        f"{math.degrees(car.yaw):.2f}",
                        f"{car.speed_mps:.3f}",
                    ]
                )

            # 4. Accumulate metrics
            wheels.append(int(cmd.steering))
            speeds.append(int(cmd.throttle))
            proc_ms_list.append(float(perc.proc_ms))
            chain_lens.append(int(perc.n_chain))
            car_speeds.append(float(car.speed_mps))

            if cmd.state not in ("SCANNING", "DISARMED"):
                armed_frames += 1
            if cmd.state == "TRACK":
                track_frames += 1
            if prev_state == "TRACK" and cmd.state != "TRACK":
                losses += 1
            prev_state = cmd.state

            if world.distance_to_centerline(car.x, car.y) > ROAD_HALF_W_M + 0.35:
                off_track_frames += 1

            # 5. Step Ackermann bicycle kinematics from <wheel, speed>
            total_distance += car.step(cmd.steering, cmd.throttle, dt)
            trail.append((car.x, car.y))

            # Lap crossing detection
            rel = np.array([car.x, car.y]) - world.sf_pos
            sf_dot = float(np.dot(rel, world.sf_fwd))
            sf_lat = abs(float(np.dot(rel, world.sf_right)))
            if sf_lat < 2.8 and prev_sf_dot < 0.0 <= sf_dot and (t_sim - last_lap_t) > 5.0:
                laps += 1
                last_lap_t = t_sim
            prev_sf_dot = sf_dot
    finally:
        if orig_writer is not None:
            orig_writer.release()
        if ovl_writer is not None:
            ovl_writer.release()
        if sky_writer is not None:
            sky_writer.release()
        if csv_file is not None:
            csv_file.close()
        if show_window:
            cv2.destroyAllWindows()

    wall_s = max(1e-6, time.perf_counter() - wall_t0)
    actual_frames = len(wheels)
    w_arr = np.array(wheels, dtype=np.float64)
    s_arr = np.array(speeds, dtype=np.float64)
    p_arr = np.array(proc_ms_list, dtype=np.float64)
    mean_proc = float(np.mean(p_arr)) if len(p_arr) else 0.0
    dwheel = np.abs(np.diff(w_arr)) if len(w_arr) >= 2 else np.array([0.0])
    full_lock_pct = float(np.mean(np.abs(w_arr - CENTER) >= (STEER_LOCK_TICKS - 4)) * 100.0) if len(w_arr) else 0.0

    return {
        "mode": mode,
        "dark_dashes": bool(dark_dashes),
        "frames": actual_frames,
        "fps": fps,
        "duration_s": round(actual_frames / fps, 3),
        "wall_time_s": round(wall_s, 3),
        "sim_realtime_x": round((actual_frames / fps) / wall_s, 2),
        "track_frames": track_frames,
        "armed_frames": armed_frames,
        "track_pct": round(100.0 * track_frames / max(1, actual_frames), 2),
        "armed_track_pct": round(100.0 * track_frames / max(1, armed_frames), 2),
        "losses": losses,
        "laps": laps,
        "distance_m": round(total_distance, 2),
        "off_track_frames": off_track_frames,
        "mean_speed_mps": round(float(np.mean(car_speeds)) if car_speeds else 0.0, 3),
        "max_speed_mps": round(float(np.max(car_speeds)) if car_speeds else 0.0, 3),
        "mean_chain": round(float(np.mean(chain_lens)) if chain_lens else 0.0, 2),
        "mean_proc_ms": round(mean_proc, 2),
        "p95_proc_ms": round(float(np.percentile(p_arr, 95)) if len(p_arr) else 0.0, 2),
        "max_proc_ms": round(float(np.max(p_arr)) if len(p_arr) else 0.0, 2),
        "achievable_fps": round(1000.0 / max(mean_proc, 1e-3), 1),
        "mean_abs_dwheel": round(float(np.mean(dwheel)), 2),
        "full_lock_pct": round(full_lock_pct, 2),
        "mean_wheel": round(float(np.mean(w_arr)) if len(w_arr) else float(CENTER), 2),
        "min_wheel": int(np.min(w_arr)) if len(w_arr) else CENTER,
        "max_wheel": int(np.max(w_arr)) if len(w_arr) else CENTER,
        "mean_speed_byte": round(float(np.mean(s_arr)) if len(s_arr) else float(THROTTLE_STOP), 2),
        "min_speed_byte": int(np.min(s_arr)) if len(s_arr) else THROTTLE_STOP,
        "max_speed_byte": int(np.max(s_arr)) if len(s_arr) else THROTTLE_STOP,
        "record_dir": record_dir,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Headless closed-loop Play-Mat FPV simulator for modular_driver."
    )
    p.add_argument(
        "--mode",
        choices=("white", "black", "auto"),
        default="white",
        help="modular_driver mode to evaluate (default: white).",
    )
    p.add_argument("--frames", type=int, default=200, help="Number of frames to simulate (default: 200).")
    p.add_argument("--fps", type=float, default=SIM_FPS, help="Simulation frame rate in Hz (default: 25.0).")
    p.add_argument(
        "--dark-dashes",
        action="store_true",
        help="Render a bright light-grey mat with black dashes (for black/auto dark-dash testing).",
    )
    p.add_argument(
        "--record-dir",
        default=None,
        help="Save Task 8 triplet (original.mp4, overlay.mp4, commands.csv) into this directory.",
    )
    p.add_argument(
        "--sky-video",
        action="store_true",
        help="Also save overhead sky_view.mp4 into --record-dir.",
    )
    p.add_argument("--gain", type=float, default=None, help="Override steering gain.")
    p.add_argument("--speed-shift", type=int, default=None, help="Override manual speed shift.")
    p.add_argument("--line", choices=("off", "inside", "racing"), default=None, help="Override racing line mode.")
    p.add_argument("--auto-speed", action="store_true", help="Enable vision-driven auto-speed.")
    p.add_argument("--map-memory", action="store_true", help="Enable short-term dash map memory.")
    p.add_argument("--scan-frames", type=int, default=AUTO_SCAN_CONFIRM_FRAMES, help="Color-scan frames in auto modes.")
    p.add_argument("--show-window", action="store_true", help="Display live OpenCV window during simulation.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_sim_race(
        mode=args.mode,
        frames=args.frames,
        fps=args.fps,
        dark_dashes=args.dark_dashes,
        record_dir=args.record_dir,
        sky_video=args.sky_video,
        gain=args.gain,
        speed_shift=args.speed_shift,
        line_mode=args.line,
        auto_speed=args.auto_speed,
        map_memory=args.map_memory,
        scan_frames=args.scan_frames,
        show_window=args.show_window,
    )
    print(
        f"[SIM] mode={summary['mode']} dark={summary['dark_dashes']} | "
        f"frames={summary['frames']} @ {summary['fps']:.1f}fps ({summary['duration_s']:.1f}s in {summary['wall_time_s']:.2f}s) | "
        f"TRACK={summary['track_pct']:.1f}% (armed={summary['armed_track_pct']:.1f}%) losses={summary['losses']} "
        f"off_track={summary['off_track_frames']} | dist={summary['distance_m']:.1f}m laps={summary['laps']} "
        f"mean_v={summary['mean_speed_mps']:.2f}m/s | proc={summary['mean_proc_ms']:.2f}ms (p95={summary['p95_proc_ms']:.2f}ms)"
    )
    if args.record_dir:
        print(f"[SIM] Saved triplet to: {args.record_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
