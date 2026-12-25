"""Virtual 2D crossing pedestrian injector for ``drive_smart.py``.

Pressing the trigger key during driving spawns a 2D image of a person standing
at the roadside willing to cross the road ahead of the car.  As the car drives
forward (``throttle > THROTTLE_STOP``), the pedestrian approaches in calibrated
pinhole perspective using the exact same ``GroundCamera`` / ``estimate_distance_cm``
geometry as real YOLO detections.  Once the car comes to a stop in front of the
pedestrian (``STOPPED_PED``), the pedestrian walks smoothly across the road and
disappears so the car automatically resumes driving.

Supports both a bundled crisp RGBA 2D pedestrian image (``assets/pedestrian_2d.png``)
with animated walking stride and any user-supplied PNG/JPG via ``--ped-image``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .config import FOCAL_FRACTION, HORIZON_FRACTION, MAP_MEMORY_SPEED_PER_TICK, THROTTLE_STOP
from .perception_objects import DetectedObject, ObjectPerception, estimate_distance_cm

VIRTUAL_PED_TRACK_ID = 9901
VIRTUAL_PED_CLASS_ID = 2  # Matches class_names.json ["car", "green traffic light", "pedestrian", ...]


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 16,
) -> list[tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, steps)
    pts: list[tuple[float, float]] = []
    for t in ts:
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((float(x), float(y)))
    return pts


def render_2d_pedestrian_sprite(
    width: int = 320,
    height: int = 560,
    *,
    stride: float = 0.0,
    waiting: bool = True,
) -> np.ndarray:
    """Render a high-res supersampled 2D RGBA illustration of a pedestrian facing left.

    ``stride`` in ``[-1, 1]`` smoothly drives the leg/arm walking cycle when
    ``waiting=False``.  When ``waiting=True``, renders a poised curb-side stance
    looking left across the road, ready to step off and cross.
    """
    ss = 2  # 2x supersampling for clean anti-aliased edges
    W, H = width * ss, height * ss
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    cx = W * 0.50

    def fill_poly(pts, bgr, alpha: int = 255):
        arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
        cv2.fillPoly(rgba, [arr], (*bgr, alpha), cv2.LINE_AA)

    def stroke_poly(pts, bgr, thickness: int, closed: bool = False):
        arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
        cv2.polylines(rgba, [arr], closed, (*bgr, 255), thickness, cv2.LINE_AA)

    def draw_chain_limb(pts_r, main_bgr, shade_bgr, outline_bgr):
        """Draw a seamless multi-segment limb (e.g. hip->knee->ankle) with outer outline only."""
        pad = 2.6 * ss

        def _seg_poly(p1, p2, r1, r2):
            x1, y1 = p1
            x2, y2 = p2
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / L, dx / L
            return [
                (x1 + nx * r1, y1 + ny * r1),
                (x2 + nx * r2, y2 + ny * r2),
                (x2 - nx * r2, y2 - ny * r2),
                (x1 - nx * r1, y1 - ny * r1),
            ]

        # Pass 1: unified outer outline across all segments & joints
        for (p1, r1), (p2, r2) in zip(pts_r[:-1], pts_r[1:]):
            fill_poly(_seg_poly(p1, p2, r1 + pad, r2 + pad), outline_bgr)
        for p, r in pts_r:
            cv2.circle(rgba, (int(round(p[0])), int(round(p[1]))), int(round(r + pad)), (*outline_bgr, 255), -1, cv2.LINE_AA)

        # Pass 2: unified main fill
        for (p1, r1), (p2, r2) in zip(pts_r[:-1], pts_r[1:]):
            fill_poly(_seg_poly(p1, p2, r1, r2), main_bgr)
        for p, r in pts_r:
            cv2.circle(rgba, (int(round(p[0])), int(round(p[1]))), int(round(r)), (*main_bgr, 255), -1, cv2.LINE_AA)

        # Pass 3: unified back-side shading (right edge)
        for (p1, r1), (p2, r2) in zip(pts_r[:-1], pts_r[1:]):
            x1, y1 = p1
            x2, y2 = p2
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / L, dx / L
            if nx < 0:
                nx, ny = -nx, -ny
            sh_poly = [
                (x1 + nx * r1 * 0.15, y1 + ny * r1 * 0.15),
                (x2 + nx * r2 * 0.15, y2 + ny * r2 * 0.15),
                (x2 + nx * r2 * 0.92, y2 + ny * r2 * 0.92),
                (x1 + nx * r1 * 0.92, y1 + ny * r1 * 0.92),
            ]
            fill_poly(sh_poly, shade_bgr)

    def draw_sneaker(ankle_xy, toe_dir_x: float, main_bgr, sole_bgr, outline_bgr, lift_deg: float = 0.0):
        ax, ay = ankle_xy
        # Foot pointing left when toe_dir_x = -1.0
        th = math.radians(lift_deg)
        ct, st = math.cos(th), math.sin(th)

        def rot(ox, oy):
            return (ax + ox * ct - oy * st, ay + ox * st + oy * ct)

        d = toe_dir_x
        upper = [
            rot(-15 * ss * d, -10 * ss),
            rot(13 * ss * d, -10 * ss),
            rot(32 * ss * d, 3 * ss),
            rot(36 * ss * d, 13 * ss),
            rot(-17 * ss * d, 13 * ss),
        ]
        sole = [
            rot(-18 * ss * d, 10 * ss),
            rot(37 * ss * d, 10 * ss),
            rot(35 * ss * d, 19 * ss),
            rot(-17 * ss * d, 19 * ss),
        ]
        fill_poly(upper, main_bgr)
        stroke_poly(upper, outline_bgr, int(2.4 * ss), closed=True)
        fill_poly(sole, sole_bgr)
        stroke_poly(sole, outline_bgr, int(2.0 * ss), closed=True)
        stroke_poly([rot(2 * ss * d, -2 * ss), rot(17 * ss * d, 5 * ss)], (175, 182, 196), int(2.6 * ss))

    # Color palette (BGR) — vivid jacket & crisp jeans so clearly visible on grey/white/dark mats
    outline = (26, 28, 36)
    jeans_back = (78, 52, 34)
    jeans_back_sh = (58, 38, 25)
    jeans_front = (118, 82, 54)
    jeans_front_sh = (86, 58, 38)
    shoe_back = (196, 200, 210)
    shoe_front = (240, 242, 248)
    sole_col = (54, 56, 66)
    jacket_back = (44, 72, 168)      # Deep warm coral-red (back)
    jacket_front = (58, 98, 224)     # Vivid coral-orange/red jacket (front)
    jacket_shade = (42, 72, 178)
    jacket_hi = (98, 142, 246)
    shirt_col = (238, 240, 245)
    pack_col = (56, 60, 74)
    pack_hi = (78, 84, 102)
    skin = (176, 202, 232)
    skin_shade = (146, 172, 204)
    hair = (36, 40, 50)
    hair_hi = (62, 68, 82)

    # Joint vertical anchors (compact natural proportions)
    head_y = H * 0.168
    neck_y = H * 0.236
    shoulder_y = H * 0.268
    hip_y = H * 0.545
    knee_y = H * 0.745
    ankle_y = H * 0.915

    # Pose kinematics: waiting = poised forward-step stance; crossing = smooth walk cycle
    if waiting:
        # Left (front) foot slightly forward poised at curb; right (back) foot planted
        f_hip = (cx - 6 * ss, hip_y)
        f_knee = (cx - 22 * ss, knee_y - 2 * ss)
        f_ankle = (cx - 26 * ss, ankle_y)
        f_lift = 0.0

        b_hip = (cx + 12 * ss, hip_y)
        b_knee = (cx + 20 * ss, knee_y)
        b_ankle = (cx + 26 * ss, ankle_y - 2 * ss)
        b_lift = 0.0

        # Front arm slightly bent forward / attentive; back arm relaxed
        f_sh = (cx - 6 * ss, shoulder_y + 12 * ss)
        f_el = (cx - 18 * ss, hip_y - 34 * ss)
        f_ha = (cx - 42 * ss, hip_y - 22 * ss)

        b_sh = (cx + 16 * ss, shoulder_y + 10 * ss)
        b_el = (cx + 24 * ss, hip_y - 28 * ss)
        b_ha = (cx + 18 * ss, hip_y + 14 * ss)
        lean_x = -8 * ss
    else:
        s = float(np.clip(stride, -1.0, 1.0))
        # Natural bipedal walk cycle facing left
        f_stride = s * 54 * ss
        b_stride = -s * 54 * ss
        f_lift_y = max(0.0, -s) * 14 * ss
        b_lift_y = max(0.0, s) * 14 * ss

        f_hip = (cx - 4 * ss, hip_y)
        f_knee = (cx - 12 * ss + f_stride * 0.58, knee_y - f_lift_y * 0.5)
        f_ankle = (cx - 4 * ss + f_stride, ankle_y - f_lift_y)
        f_lift = -max(0.0, s) * 10.0 + max(0.0, -s) * 14.0

        b_hip = (cx + 10 * ss, hip_y)
        b_knee = (cx + 4 * ss + b_stride * 0.58, knee_y - b_lift_y * 0.5)
        b_ankle = (cx + 10 * ss + b_stride, ankle_y - b_lift_y)
        b_lift = -max(0.0, -s) * 10.0 + max(0.0, s) * 14.0

        arm_s = -s * 42 * ss
        f_sh = (cx - 6 * ss, shoulder_y + 12 * ss)
        f_el = (cx - 4 * ss + arm_s * 0.55, hip_y - 30 * ss)
        f_ha = (cx - 14 * ss + arm_s, hip_y + 6 * ss - abs(s) * 10 * ss)

        b_sh = (cx + 16 * ss, shoulder_y + 10 * ss)
        b_el = (cx + 16 * ss - arm_s * 0.55, hip_y - 30 * ss)
        b_ha = (cx + 8 * ss - arm_s, hip_y + 6 * ss - abs(s) * 10 * ss)
        lean_x = -10 * ss

    # 1. Backpack behind back (adds clear everyday pedestrian silhouette & depth!)
    pack_pts = [
        (cx + 22 * ss + lean_x * 0.4, shoulder_y + 6 * ss),
        (cx + 56 * ss + lean_x * 0.4, shoulder_y + 16 * ss),
        (cx + 60 * ss + lean_x * 0.2, hip_y - 16 * ss),
        (cx + 48 * ss + lean_x * 0.2, hip_y - 2 * ss),
        (cx + 20 * ss, hip_y - 6 * ss),
    ]
    fill_poly(pack_pts, pack_col)
    stroke_poly(pack_pts, outline, int(2.5 * ss), closed=True)
    stroke_poly(
        [(cx + 34 * ss + lean_x * 0.3, shoulder_y + 30 * ss), (cx + 54 * ss + lean_x * 0.3, shoulder_y + 36 * ss)],
        pack_hi,
        int(3.0 * ss),
    )

    # 2. Back arm (seamless)
    draw_chain_limb([(b_sh, 15 * ss), (b_el, 12.5 * ss), (b_ha, 10 * ss)], jacket_back, (34, 56, 138), outline)
    cv2.circle(rgba, (int(round(b_ha[0])), int(round(b_ha[1] + 5 * ss))), int(11 * ss), (*outline, 255), -1, cv2.LINE_AA)
    cv2.circle(rgba, (int(round(b_ha[0])), int(round(b_ha[1] + 5 * ss))), int(9 * ss), (*skin_shade, 255), -1, cv2.LINE_AA)

    # 3. Back leg + shoe pointing LEFT (toe_dir_x = -1.0)
    draw_chain_limb([(b_hip, 22 * ss), (b_knee, 16.5 * ss), (b_ankle, 12 * ss)], jeans_back, jeans_back_sh, outline)
    draw_sneaker((b_ankle[0], b_ankle[1] + 6 * ss), -1.0, shoe_back, sole_col, outline, lift_deg=b_lift)

    # 4. Front leg + white sneaker pointing LEFT (toe_dir_x = -1.0)
    draw_chain_limb([(f_hip, 23 * ss), (f_knee, 17.5 * ss), (f_ankle, 12.5 * ss)], jeans_front, jeans_front_sh, outline)
    draw_sneaker((f_ankle[0], f_ankle[1] + 6 * ss), -1.0, shoe_front, sole_col, outline, lift_deg=f_lift)

    # 5. Torso / Jacket (tapered, natural posture leaning slightly left)
    torso_pts = [
        (cx - 30 * ss + lean_x, shoulder_y - 2 * ss),
        (cx + 28 * ss + lean_x * 0.6, shoulder_y),
        (cx + 32 * ss + lean_x * 0.2, hip_y + 18 * ss),
        (cx - 28 * ss + lean_x * 0.3, hip_y + 18 * ss),
        (cx - 35 * ss + lean_x * 0.7, (shoulder_y + hip_y) * 0.5),
    ]
    fill_poly(torso_pts, jacket_front)
    torso_sh = [
        (cx + 2 * ss + lean_x * 0.7, shoulder_y),
        (cx + 28 * ss + lean_x * 0.6, shoulder_y),
        (cx + 32 * ss + lean_x * 0.2, hip_y + 18 * ss),
        (cx + 4 * ss + lean_x * 0.2, hip_y + 18 * ss),
    ]
    fill_poly(torso_sh, jacket_shade)
    torso_hi = [
        (cx - 25 * ss + lean_x, shoulder_y + 6 * ss),
        (cx - 13 * ss + lean_x, shoulder_y + 6 * ss),
        (cx - 15 * ss + lean_x * 0.4, hip_y + 8 * ss),
        (cx - 27 * ss + lean_x * 0.4, hip_y + 8 * ss),
    ]
    fill_poly(torso_hi, jacket_hi)
    stroke_poly(torso_pts, outline, int(2.8 * ss), closed=True)

    # Crisp white shirt collar
    collar_pts = [
        (cx - 18 * ss + lean_x, shoulder_y - 4 * ss),
        (cx + 4 * ss + lean_x, shoulder_y - 4 * ss),
        (cx - 12 * ss + lean_x, shoulder_y + 28 * ss),
    ]
    fill_poly(collar_pts, shirt_col)
    stroke_poly(collar_pts, outline, int(2.0 * ss), closed=True)
    # Backpack strap across front shoulder
    strap_pts = [
        (cx + 8 * ss + lean_x * 0.8, shoulder_y - 2 * ss),
        (cx + 20 * ss + lean_x * 0.7, shoulder_y),
        (cx + 24 * ss + lean_x * 0.3, hip_y - 26 * ss),
        (cx + 12 * ss + lean_x * 0.3, hip_y - 26 * ss),
    ]
    fill_poly(strap_pts, pack_col)
    stroke_poly(strap_pts, outline, int(2.0 * ss), closed=True)

    # 6. Neck + Head (three-quarter profile facing LEFT)
    hx = cx - 4 * ss + lean_x * 1.1
    draw_chain_limb([((hx + 4 * ss, shoulder_y), 13 * ss), ((hx + 2 * ss, neck_y - 6 * ss), 11 * ss)], skin, skin_shade, outline)

    head_c = (int(round(hx)), int(round(head_y)))
    cv2.ellipse(rgba, head_c, (int(34 * ss), int(39 * ss)), 4, 0, 360, (*outline, 255), -1, cv2.LINE_AA)
    cv2.ellipse(rgba, head_c, (int(31 * ss), int(36 * ss)), 4, 0, 360, (*skin, 255), -1, cv2.LINE_AA)
    cv2.ellipse(rgba, (head_c[0] + int(8 * ss), head_c[1] + int(4 * ss)), (int(20 * ss), int(29 * ss)), 6, -70, 95, (*skin_shade, 255), -1, cv2.LINE_AA)

    nose = [
        (hx - 28 * ss, head_y - 2 * ss),
        (hx - 35 * ss, head_y + 7 * ss),
        (hx - 27 * ss, head_y + 11 * ss),
    ]
    fill_poly(nose, skin)
    stroke_poly(nose, outline, int(2.0 * ss))

    hair_curve = (
        _cubic_bezier((hx - 28 * ss, head_y - 11 * ss), (hx - 22 * ss, head_y - 47 * ss), (hx + 30 * ss, head_y - 45 * ss), (hx + 36 * ss, head_y - 6 * ss))
        + _cubic_bezier((hx + 36 * ss, head_y - 6 * ss), (hx + 38 * ss, head_y + 18 * ss), (hx + 20 * ss, head_y + 26 * ss), (hx + 10 * ss, head_y + 16 * ss))
        + _cubic_bezier((hx + 10 * ss, head_y + 16 * ss), (hx + 8 * ss, head_y - 6 * ss), (hx - 6 * ss, head_y - 17 * ss), (hx - 28 * ss, head_y - 11 * ss))
    )
    fill_poly(hair_curve, hair)
    stroke_poly(hair_curve, outline, int(2.2 * ss), closed=True)
    stroke_poly(
        _cubic_bezier((hx - 14 * ss, head_y - 27 * ss), (hx + 2 * ss, head_y - 35 * ss), (hx + 18 * ss, head_y - 29 * ss), (hx + 24 * ss, head_y - 13 * ss)),
        hair_hi,
        int(4.0 * ss),
    )

    cv2.ellipse(rgba, (int(round(hx + 12 * ss)), int(round(head_y + 6 * ss))), (int(6 * ss), int(9 * ss)), 0, 0, 360, (*skin, 255), -1, cv2.LINE_AA)
    cv2.circle(rgba, (int(round(hx - 17 * ss)), int(round(head_y - 2 * ss))), int(4.2 * ss), (34, 36, 44, 255), -1, cv2.LINE_AA)
    cv2.circle(rgba, (int(round(hx - 18.5 * ss)), int(round(head_y - 3.5 * ss))), int(1.5 * ss), (245, 245, 250, 255), -1, cv2.LINE_AA)
    stroke_poly([(hx - 24 * ss, head_y - 10 * ss), (hx - 11 * ss, head_y - 11 * ss)], hair, int(2.5 * ss))
    stroke_poly(
        _cubic_bezier((hx - 24 * ss, head_y + 17 * ss), (hx - 20 * ss, head_y + 21 * ss), (hx - 15 * ss, head_y + 20 * ss), (hx - 12 * ss, head_y + 17 * ss), steps=8),
        (115, 115, 148),
        int(2.2 * ss),
    )

    # 7. Front arm (seamless, drawn on top of torso)
    f_sh_l = (f_sh[0] + lean_x * 0.6, f_sh[1])
    f_el_l = (f_el[0] + lean_x * 0.4, f_el[1])
    f_ha_l = (f_ha[0] + lean_x * 0.3, f_ha[1])
    draw_chain_limb([(f_sh_l, 16 * ss), (f_el_l, 13 * ss), (f_ha_l, 10.5 * ss)], jacket_front, jacket_shade, outline)
    cv2.circle(rgba, (int(round(f_ha_l[0])), int(round(f_ha_l[1] + 4 * ss))), int(11.5 * ss), (*outline, 255), -1, cv2.LINE_AA)
    cv2.circle(rgba, (int(round(f_ha_l[0])), int(round(f_ha_l[1] + 4 * ss))), int(9.5 * ss), (*skin, 255), -1, cv2.LINE_AA)

    # Downsample cleanly with INTER_AREA and trim transparent border leaving small margin
    down = cv2.resize(rgba, (width, height), interpolation=cv2.INTER_AREA)
    return _trim_rgba(down, pad=6)


def _trim_rgba(rgba: np.ndarray, pad: int = 4) -> np.ndarray:
    """Crop transparent margins around a sprite while preserving a small padding."""
    ys, xs = np.where(rgba[:, :, 3] > 12)
    if len(xs) == 0 or len(ys) == 0:
        return rgba
    h, w = rgba.shape[:2]
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    return rgba[y1:y2, x1:x2].copy()


def load_pedestrian_sprite(image_path: str | None) -> np.ndarray | None:
    """Load an RGBA 2D pedestrian image from disk (auto-keying plain backgrounds if 3-ch)."""
    if not image_path or not os.path.isfile(image_path):
        return None
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        return _trim_rgba(img, pad=4)
    if img.shape[2] == 4:
        return _trim_rgba(img, pad=4)
    if img.shape[2] == 3:
        # Auto-key uniform corner background (e.g. white or chroma-key green JPG/PNG).
        h, w = img.shape[:2]
        corners = np.array([img[0, 0], img[0, w - 1], img[h - 1, 0], img[h - 1, w - 1]], dtype=np.float32)
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(img.astype(np.float32) - bg[None, None, :], axis=2)
        # Flood-fill background connected to the image border so internal matching colors stay opaque.
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        bg_cand = (dist < 42.0).astype(np.uint8) * 255
        for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if bg_cand[sy, sx] > 0:
                cv2.floodFill(bg_cand, mask, (sx, sy), 128)
        alpha = np.where(bg_cand == 128, 0, 255).astype(np.uint8)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
        rgba = np.dstack([img, alpha])
        return _trim_rgba(rgba, pad=4)
    return None


def ensure_default_pedestrian_asset(asset_path: str) -> str:
    """Write the default 2D RGBA pedestrian PNG asset to ``asset_path`` if missing."""
    if not os.path.isfile(asset_path):
        os.makedirs(os.path.dirname(os.path.abspath(asset_path)), exist_ok=True)
        sprite = render_2d_pedestrian_sprite(waiting=True)
        cv2.imwrite(asset_path, sprite)
    return asset_path


@dataclass
class VirtualPedConfig:
    """Geometry and timing parameters for the virtual crossing pedestrian."""

    spawn_z_cm: float = 46.0           # "Slightly far" ahead of car (just past ped_approach_cm=40)
    x_start_cm: float = 8.2            # Standing at right curb willing to cross left (inside |x|<=10)
    x_end_cm: float = -13.5            # Far left curb where pedestrian finishes crossing & disappears
    fade_start_x_cm: float = -10.8     # Begin smooth fade-out once past road corridor (|x|>10)
    height_cm: float = 4.7             # Scale height on mat (~1.5x car height, fits cropped main view)
    min_z_cm: float = 12.0             # Safety floor so car stops in front of (not inside) pedestrian
    stop_hold_sec: float = 0.35        # Brief settle pause once car stops before stepping off curb
    cross_speed_cm_s: float = 9.5      # Crossing walk speed across ~22 cm roadway (~2.3 s)
    camera_height_cm: float = 4.0
    focal_frac: float = FOCAL_FRACTION
    speed_cm_per_tick: float = MAP_MEMORY_SPEED_PER_TICK * 4.0  # ~1.36 cm/s per throttle tick


class VirtualPedestrian:
    """State machine + 2D sprite renderer + perception injector for an AR crossing pedestrian.

    Lifecycle:
        ``IDLE`` --(keypress)--> ``WAITING`` (far at roadside, grows as car approaches)
        ``WAITING`` --(car stops in ``STOPPED_PED``)--> ``CROSSING`` (walks right->left)
        ``CROSSING`` --(reaches far side)--> ``IDLE`` (disappears; car resumes ``CRUISE``)
    """

    def __init__(
        self,
        cfg: VirtualPedConfig | None = None,
        *,
        image_path: str | None = None,
        use_animated_walk: bool = True,
    ) -> None:
        self.cfg = cfg if cfg is not None else VirtualPedConfig()
        self.phase: str = "IDLE"  # "IDLE" | "WAITING" | "CROSSING"
        self.x_cm: float = self.cfg.x_start_cm
        self.z_cm: float = self.cfg.spawn_z_cm
        self._car_speed_cm_s: float = 0.0
        self._stopped_since: float | None = None
        self._walk_t: float = 0.0
        self._idle_t: float = 0.0
        self._last_time: float | None = None
        self._last_box_norm: tuple[float, float, float, float] | None = None
        self._age_frames: int = 0

        # Load custom 2D image if provided; otherwise load/render bundled 2D pedestrian sprite.
        loaded = load_pedestrian_sprite(image_path)
        self._custom_image = loaded is not None and not use_animated_walk
        self._wait_sprite: np.ndarray = (
            loaded if loaded is not None else render_2d_pedestrian_sprite(waiting=True)
        )
        # Pre-render 8 crisp walking-cycle frames for smooth real-time crossing animation.
        self._walk_frames: list[np.ndarray] = []
        if not self._custom_image:
            for k in range(8):
                stride = math.sin(2.0 * math.pi * k / 8.0)
                self._walk_frames.append(render_2d_pedestrian_sprite(waiting=False, stride=stride))

    @property
    def active(self) -> bool:
        return self.phase != "IDLE"

    def spawn(self, now: float | None = None) -> None:
        """Spawn the 2D pedestrian slightly far ahead at the right edge of the road."""
        self.phase = "WAITING"
        self.x_cm = float(self.cfg.x_start_cm)
        self.z_cm = float(self.cfg.spawn_z_cm)
        self._car_speed_cm_s = 0.0
        self._stopped_since = None
        self._walk_t = 0.0
        self._idle_t = 0.0
        self._last_time = now
        self._last_box_norm = None
        self._age_frames = 0

    def set_road_geometry(
        self,
        left_lane_cm: float,
        right_lane_cm: float,
        lane_offset_cm: float,
    ) -> None:
        """Align spawn and far-side fade curbs to the adapted road width when idle."""
        if self.phase != "IDLE":
            return
        self.cfg.x_start_cm = float(np.clip(right_lane_cm - lane_offset_cm + 2.2, 5.0, right_lane_cm + 1.5))
        self.cfg.fade_start_x_cm = -(lane_offset_cm + left_lane_cm - 1.0)
        self.cfg.x_end_cm = -(lane_offset_cm + left_lane_cm + 2.0)

    def reset(self) -> None:
        """Immediately remove the virtual pedestrian."""
        self.phase = "IDLE"
        self._car_speed_cm_s = 0.0
        self._stopped_since = None
        self._last_time = None
        self._last_box_norm = None
        self._age_frames = 0

    def status_tag(self) -> str:
        """Short ASCII badge for the HUD banner."""
        if self.phase == "WAITING":
            return f"WAIT {self.z_cm:.0f}cm"
        if self.phase == "CROSSING":
            return "CROSSING"
        return "OFF[W]"

    def _opacity(self) -> float:
        if self.phase != "CROSSING":
            return 1.0
        if self.x_cm >= self.cfg.fade_start_x_cm:
            return 1.0
        span = max(0.5, self.cfg.fade_start_x_cm - self.cfg.x_end_cm)
        return float(np.clip((self.x_cm - self.cfg.x_end_cm) / span, 0.0, 1.0))

    def _current_sprite(self) -> tuple[np.ndarray, float]:
        """Return ``(rgba_sprite, vertical_bob_frac)`` for the current animation frame."""
        if self.phase == "CROSSING":
            # ~1.6 strides per second; double-frequency bounce on each step.
            cycle = (self._walk_t * 1.6) % 1.0
            bob = abs(math.sin(2.0 * math.pi * cycle)) * 0.035
            if self._walk_frames:
                idx = int(cycle * len(self._walk_frames)) % len(self._walk_frames)
                return self._walk_frames[idx], bob
            return self._wait_sprite, bob
        # Waiting at curb: tiny subtle breathing shift
        bob = 0.5 * (1.0 + math.sin(self._idle_t * 3.0)) * 0.008
        return self._wait_sprite, bob

    def _project_box_px(
        self,
        frame_w: int,
        frame_h: int,
        sprite_shape: tuple[int, int],
        horizon_frac: float,
        bob_frac: float = 0.0,
    ) -> tuple[int, int, int, int, float, float]:
        """Project current ``(x_cm, z_cm)`` to pixel box ``(x1, y1, x2, y2, cx, y_feet)``."""
        fw = float(max(1, frame_w))
        fh = float(max(1, frame_h))
        z = max(float(self.z_cm), 4.0)
        f_px = self.cfg.focal_frac * fw
        y_h = float(horizon_frac) * fh
        dy = (f_px * self.cfg.camera_height_cm) / z
        y_feet = y_h + dy
        cx = 0.5 * fw + (float(self.x_cm) / z) * f_px

        h_px = max(14, int(round((f_px * self.cfg.height_cm) / z)))
        sh, sw = sprite_shape
        w_px = max(8, int(round(h_px * (sw / float(max(1, sh))))))
        bob_px = int(round(bob_frac * h_px))

        x1 = int(round(cx - 0.5 * w_px))
        y2 = int(round(y_feet)) - bob_px
        y1 = y2 - h_px
        x2 = x1 + w_px
        return x1, y1, x2, y2, cx, y_feet

    def composite(
        self,
        raw_frame: np.ndarray,
        *,
        horizon_frac: float = HORIZON_FRACTION,
    ) -> np.ndarray:
        """Return a frame with the 2D pedestrian composited onto the road (never mutates input)."""
        if not self.active:
            self._last_box_norm = None
            return raw_frame

        opacity = self._opacity()
        if opacity <= 0.01:
            self._last_box_norm = None
            return raw_frame

        out = raw_frame.copy()
        fh, fw = out.shape[:2]
        sprite, bob = self._current_sprite()
        x1, y1, x2, y2, cx, y_feet = self._project_box_px(
            fw, fh, sprite.shape[:2], horizon_frac, bob_frac=bob
        )
        w_px = x2 - x1
        h_px = y2 - y1

        # 1. Soft grounded contact shadow under the feet on the mat surface
        sh_rx = max(4, int(round(w_px * 0.34)))
        sh_ry = max(2, int(round(h_px * 0.05)))
        sy_c = int(round(y_feet))
        sx_c = int(round(cx))
        if 0 <= sy_c < fh and -sh_rx < sx_c < fw + sh_rx:
            y_lo = max(0, sy_c - sh_ry - 2)
            y_hi = min(fh, sy_c + sh_ry + 3)
            x_lo = max(0, sx_c - sh_rx - 2)
            x_hi = min(fw, sx_c + sh_rx + 3)
            if y_hi > y_lo and x_hi > x_lo:
                patch_bg = out[y_lo:y_hi, x_lo:x_hi].copy()
                cv2.ellipse(
                    patch_bg,
                    (sx_c - x_lo, sy_c - y_lo),
                    (sh_rx, sh_ry),
                    0,
                    0,
                    360,
                    (16, 16, 20),
                    -1,
                    cv2.LINE_AA,
                )
                sh_alpha = 0.42 * opacity
                out[y_lo:y_hi, x_lo:x_hi] = cv2.addWeighted(
                    patch_bg, sh_alpha, out[y_lo:y_hi, x_lo:x_hi], 1.0 - sh_alpha, 0.0
                )

        # 2. Alpha-blend the 2D pedestrian sprite clipped cleanly to the frame bounds
        resized = cv2.resize(sprite, (w_px, h_px), interpolation=cv2.INTER_AREA)
        fx1, fy1 = max(0, x1), max(0, y1)
        fx2, fy2 = min(fw, x2), min(fh, y2)
        if fx2 > fx1 and fy2 > fy1:
            sx1, sy1 = fx1 - x1, fy1 - y1
            sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
            crop = resized[sy1:sy2, sx1:sx2]
            alpha = (crop[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
            roi = out[fy1:fy2, fx1:fx2].astype(np.float32)
            blended = alpha * crop[:, :, :3].astype(np.float32) + (1.0 - alpha) * roi
            out[fy1:fy2, fx1:fx2] = np.clip(blended, 0, 255).astype(np.uint8)

        # Record normalized full-frame box with ground-contact bottom at y_feet
        self._last_box_norm = (
            float(np.clip(x1 / float(fw), 0.0, 1.0)),
            float(np.clip(y1 / float(fh), 0.0, 1.0)),
            float(np.clip(x2 / float(fw), 0.0, 1.0)),
            float(np.clip(y_feet / float(fh), 0.0, 1.0)),
        )
        return out

    def merge_into_perception(
        self,
        obj_perc: ObjectPerception,
        frame_w: int,
        frame_h: int,
        *,
        horizon_frac: float = HORIZON_FRACTION,
    ) -> ObjectPerception:
        """Return an ``ObjectPerception`` that includes the virtual 2D pedestrian.

        Never mutates ``obj_perc.objects`` in place so the background YOLO thread
        remains thread-safe.  If YOLO already detected a matching ``pedestrian``
        at the same box, keeps YOLO's native detection; otherwise injects the
        grounded ``DetectedObject`` computed via ``estimate_distance_cm()``.
        """
        if not self.active or self._last_box_norm is None or self._opacity() <= 0.05:
            return obj_perc

        box = self._last_box_norm
        # Check if YOLO natively detected this composited pedestrian already.
        for obj in obj_perc.objects:
            if obj.label != "pedestrian":
                continue
            ix1, iy1 = max(box[0], obj.box_norm[0]), max(box[1], obj.box_norm[1])
            ix2, iy2 = min(box[2], obj.box_norm[2]), min(box[3], obj.box_norm[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            area_b = max(0.0, obj.box_norm[2] - obj.box_norm[0]) * max(0.0, obj.box_norm[3] - obj.box_norm[1])
            union = area_a + area_b - inter
            if union > 0.0 and (inter / union) >= 0.25:
                return obj_perc

        x_cm, z_cm = estimate_distance_cm(
            "pedestrian",
            box,
            frame_w,
            frame_h,
            horizon_frac=horizon_frac,
            focal_frac=self.cfg.focal_frac,
            camera_height_cm=self.cfg.camera_height_cm,
        )
        self._age_frames += 1
        v_obj = DetectedObject(
            track_id=VIRTUAL_PED_TRACK_ID,
            class_id=VIRTUAL_PED_CLASS_ID,
            label="pedestrian",
            conf=0.99,
            box_norm=box,
            x_cm=x_cm,
            z_cm=z_cm,
            vz_cm_s=-self._car_speed_cm_s,
            age_frames=self._age_frames,
            missed_frames=0,
        )
        merged = sorted([*obj_perc.objects, v_obj], key=lambda o: o.z_cm)
        return ObjectPerception(
            objects=merged,
            det_ms=obj_perc.det_ms,
            det_fps=obj_perc.det_fps,
            frame_seq=obj_perc.frame_seq,
            model_loaded=obj_perc.model_loaded,
            status=obj_perc.status,
        )

    def step(
        self,
        now: float,
        *,
        throttle: int,
        behavior_state: str,
        armed: bool,
        stop_enabled: bool = True,
        stop_trigger_cm: float = 18.0,
    ) -> str | None:
        """Advance pedestrian approach / crossing kinematics for the next frame.

        Returns an optional event string (``"crossing"`` or ``"cleared"``) when a
        major phase transition occurs.
        """
        if not self.active:
            self._last_time = now
            return None

        if self._last_time is None:
            self._last_time = now
            return None
        dt = float(np.clip(now - self._last_time, 0.0, 0.20))
        self._last_time = now
        if dt <= 1e-6:
            return None

        # Update estimated forward vehicle speed from commanded throttle.
        thr_delta = int(throttle) - int(THROTTLE_STOP)
        if not armed:
            target_v = 0.0
        elif behavior_state == "BRAKING" or thr_delta < 0:
            # Active braking pulse rapidly cancels forward speed.
            target_v = 0.0
        elif thr_delta >= 3:
            target_v = float(thr_delta) * self.cfg.speed_cm_per_tick
        else:
            target_v = 0.0

        # Smooth acceleration & realistic braking coast-down (~2-3 cm rolling stop)
        if target_v > self._car_speed_cm_s:
            rate = min(1.0, dt * 7.0)
        elif behavior_state == "BRAKING":
            rate = min(1.0, dt * 5.0)
        else:
            rate = min(1.0, dt * 4.5)
        self._car_speed_cm_s += rate * (target_v - self._car_speed_cm_s)
        if self._car_speed_cm_s < 0.3:
            self._car_speed_cm_s = 0.0

        if self.phase == "WAITING":
            self._idle_t += dt
            if self._car_speed_cm_s > 0.0:
                self.z_cm -= self._car_speed_cm_s * dt
                if stop_enabled:
                    self.z_cm = max(self.cfg.min_z_cm, self.z_cm)
                elif self.z_cm <= 6.5:
                    # Stopping disabled: car drove right past the pedestrian.
                    self.reset()
                    return "cleared"

            # Trigger crossing once the car has actually come to a stop in front of the pedestrian.
            car_stopped_for_ped = (
                armed
                and (
                    behavior_state == "STOPPED_PED"
                    or (
                        int(throttle) == int(THROTTLE_STOP)
                        and self._car_speed_cm_s < 0.5
                        and self.z_cm <= stop_trigger_cm + 2.5
                    )
                )
                and int(throttle) == int(THROTTLE_STOP)
            )
            if car_stopped_for_ped:
                if self._stopped_since is None:
                    self._stopped_since = now
                if (now - self._stopped_since) >= self.cfg.stop_hold_sec:
                    self.phase = "CROSSING"
                    self._walk_t = 0.0
                    return "crossing"
            else:
                self._stopped_since = None

        elif self.phase == "CROSSING":
            self._walk_t += dt
            self.x_cm -= self.cfg.cross_speed_cm_s * dt
            if self.x_cm <= self.cfg.x_end_cm:
                self.reset()
                return "cleared"

        return None
