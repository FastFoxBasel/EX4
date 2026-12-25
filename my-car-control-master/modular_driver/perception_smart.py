"""Smart Road dash perception: White/Black/Auto finders + lane offset + object-box masking.

Provides ``SmartWhiteDashFinder`` (reusing ``WhiteDashFinder`` from ``drive_white``),
``SmartBlackDashFinder`` (reusing ``BlackDashFinder`` from ``drive_black``), and
``SmartDashFinder`` (reusing ``AdaptiveDashFinder`` from ``drive_auto``) without
modifying ``perception_white.py``, ``perception_black.py``, ``perception_auto.py``,
or ``perception_base.py``. When ``lane_offset == 0``, delegates straight to
``super()._pursuit(...)`` so straight/center driving matches the underlying driver.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .camera import GroundCamera
from .config import (
    AUTO_ROAD_AB_TOL,
    AUTO_ROAD_L_TOL,
    AUTO_ROAD_SCORE_MAX,
    GAP_REL_MAX,
    GAP_SIDE_OFFSET,
    HUG_RELEASE,
    HUG_START_DEG,
    JOIN_AHEAD,
    LOOKAHEAD,
    P,
    ROAD_HUE_TOL,
    ROAD_OK_FRACTION,
    ROAD_SIDE_OFFSET,
    ROAD_V_MARGIN,
    ROAD_V_MAX,
    STRAIGHT_FOLLOW,
    STRAIGHT_TOLERANCE,
)
from .geometry import dist_to_polyline, nearest_arclength, offset_polyline, point_along
from .models import Dash, Perception
from .perception_auto import AdaptiveDashFinder, ColorProfile
from .perception_base import BaseDashFinder
from .perception_black import BlackDashFinder
from .perception_white import WhiteDashFinder

_EDGE_DS = np.arange(0.35, 5.20, 0.08, dtype=np.float64)
_EDGE_ALONG = np.array([-0.12, 0.0, 0.12], dtype=np.float64)


@dataclass
class RoadWidthEstimate:
    """Estimated single-lane half-widths (center dashes to each curb) in camera heights."""

    left_lane_ch: float
    right_lane_ch: float
    lane_width_ch: float
    raw_left_ch: float | None = None
    raw_right_ch: float | None = None
    confidence: float = 0.0
    auto_enabled: bool = True
    edge_points: tuple[tuple[float, float], ...] = ()


def measure_road_edges(
    finder: BaseDashFinder,
    perc: Perception | None,
    *,
    ignore_boxes_norm: list[tuple[float, float, float, float]] = (),
) -> tuple[float | None, float | None, list[tuple[float, float]]]:
    """Cast vectorized lateral rays from the dash chain to detect left/right road edges.

    Works on ``AdaptiveDashFinder`` (CIE Lab road model, including ``MatColorScanner``
    probes), ``WhiteDashFinder`` (HSV road model + paint masks), and ``BlackDashFinder``
    (inverted HSV white-road model). Censors rays that exit the image border or hit
    detected object boxes so wide/borderless roads and parked cars never yield fake
    narrow widths.
    """
    cam = finder.cam
    if perc is None or len(perc.chain) < 2 or cam is None:
        return None, None, []
    use_lab = (
        isinstance(finder, AdaptiveDashFinder)
        and finder.profile is not None
        and finder._lab_s is not None
        and finder._score_s is not None
        and finder._active_road_lab is not None
    )
    use_hsv = (not use_lab) and (finder._hsv_s is not None) and (finder.road_v is not None)
    if not use_lab and not use_hsv:
        return None, None, []
    if abs(perc.turn_ahead) > math.radians(35.0):
        return None, None, []

    chain = perc.chain
    pts = np.array([(float(d.X), float(d.Z)) for d in chain], dtype=np.float64)
    st_p: list[np.ndarray] = []
    st_u: list[np.ndarray] = []
    st_n: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        v = pts[i + 1] - pts[i]
        seg_len = float(np.hypot(v[0], v[1]))
        if seg_len < 1e-4:
            continue
        u = v / seg_len
        n = np.array([u[1], -u[0]], dtype=np.float64)
        for frac in (0.25, 0.50, 0.75):
            p = pts[i] + frac * v
            if 0.8 * P <= p[1] <= 3.2 * P:
                st_p.append(p)
                st_u.append(u)
                st_n.append(n)
    if not st_p:
        return None, None, []

    p_arr = np.asarray(st_p, dtype=np.float64)  # (S, 2)
    u_arr = np.asarray(st_u, dtype=np.float64)  # (S, 2)
    n_arr = np.asarray(st_n, dtype=np.float64)  # (S, 2)
    sides = np.array([-1.0, 1.0], dtype=np.float64)  # (2,)
    n_stations = len(st_p)
    n_ds = len(_EDGE_DS)

    # Broadcast ground coordinates: (2, S, D, 3)
    X = (
        p_arr[None, :, None, None, 0]
        + sides[:, None, None, None] * _EDGE_DS[None, None, :, None] * n_arr[None, :, None, None, 0]
        + _EDGE_ALONG[None, None, None, :] * u_arr[None, :, None, None, 0]
    )
    Z = (
        p_arr[None, :, None, None, 1]
        + sides[:, None, None, None] * _EDGE_DS[None, None, :, None] * n_arr[None, :, None, None, 1]
        + _EDGE_ALONG[None, None, None, :] * u_arr[None, :, None, None, 1]
    )

    xs, ys = cam.to_image(X, Z)
    xi = np.round(xs).astype(np.int32)
    yi = np.round(ys).astype(np.int32)
    y_lo = max(0, int(cam.y_h) + 2)
    in_img = (xi >= 4) & (xi < cam.width - 4) & (yi >= y_lo) & (yi < cam.height - 2)

    in_obj = np.zeros_like(in_img)
    if ignore_boxes_norm:
        nx = xs / max(1.0, float(cam.width))
        ny = (ys + float(cam.crop_top)) / max(1.0, float(cam.full_height))
        for x1, y1, x2, y2 in ignore_boxes_norm:
            in_obj |= (
                (nx >= x1 - 0.03)
                & (nx <= x2 + 0.03)
                & (ny >= y1 - 0.02)
                & (ny <= y2 + 0.02)
            )

    xi_c = np.clip(xi, 0, cam.width - 1)
    yi_c = np.clip(yi, 0, cam.height - 1)
    if use_lab:
        assert isinstance(finder, AdaptiveDashFinder)
        lab_px = finder._lab_s[yi_c, xi_c]
        sc_px = finder._score_s[yi_c, xi_c]
        road_lab = finder._active_road_lab
        dash_l = float(finder.profile.dash_lab[0])
        tol_l = max(AUTO_ROAD_L_TOL, 0.45 * abs(dash_l - float(road_lab[0])))
        is_road = (
            (np.abs(lab_px[..., 0] - road_lab[0]) <= tol_l)
            & (np.hypot(lab_px[..., 1] - road_lab[1], lab_px[..., 2] - road_lab[2]) <= AUTO_ROAD_AB_TOL)
            & (sc_px <= AUTO_ROAD_SCORE_MAX)
            & in_img
        )
    else:
        hsv_px = finder._hsv_s[yi_c, xi_c].astype(np.float32)
        road = max(float(finder.road_v or 0.0), 20.0)
        if isinstance(finder, BlackDashFinder):
            is_road = (
                (hsv_px[..., 2] < max(ROAD_V_MAX * road, road + ROAD_V_MARGIN))
                & (hsv_px[..., 1] <= 80.0)
            )
        else:
            is_road = hsv_px[..., 2] < ROAD_V_MAX * road
            if finder.road_h is not None:
                dh = np.abs(hsv_px[..., 0] - float(finder.road_h))
                dh = np.minimum(dh, 180.0 - dh)
                is_road &= ~((hsv_px[..., 1] > 70.0) & (dh > ROAD_HUE_TOL))
            else:
                is_road &= hsv_px[..., 1] <= 85.0
            if finder._paint_block is not None:
                is_road &= ~finder._paint_block[yi_c, xi_c]
        is_road &= in_img
    n_vis = in_img.sum(axis=-1)
    center_ok = in_img[..., 1]
    obj_hit = in_obj.any(axis=-1)
    road_ok = (n_vis > 0) & (is_road.sum(axis=-1) * 2 >= n_vis)

    hits: list[list[float]] = [[], []]
    edge_pts: list[tuple[float, float]] = []
    for side_i in (0, 1):
        for s in range(n_stations):
            seen_road = 0
            run = 0
            hit_k: int | None = None
            for k in range(n_ds):
                if not center_ok[side_i, s, k] or obj_hit[side_i, s, k]:
                    break
                if road_ok[side_i, s, k]:
                    seen_road += 1
                    run = 0
                else:
                    if seen_road < 2:
                        break
                    run += 1
                    if run == 3:
                        hit_k = k - 2
                        break
            if hit_k is not None and float(_EDGE_DS[hit_k]) >= 0.70:
                hits[side_i].append(float(_EDGE_DS[hit_k]))
                edge_pts.append((float(X[side_i, s, hit_k, 1]), float(Z[side_i, s, hit_k, 1])))

    w_l = float(np.clip(np.median(hits[0]), 0.90, 5.00)) if len(hits[0]) >= 2 else None
    w_r = float(np.clip(np.median(hits[1]), 0.90, 5.00)) if len(hits[1]) >= 2 else None

    if w_l is not None and w_r is not None:
        lo, hi = min(w_l, w_r), max(w_l, w_r)
        if hi > 1.50 * lo:
            capped = 1.35 * lo
            if w_l > w_r:
                w_l = capped
            else:
                w_r = capped
    return w_l, w_r, edge_pts


class RoadWidthEstimator:
    """Rolling median + slew-limited EMA tracker for single-lane widths (in ``ch``)."""

    def __init__(
        self,
        initial_lane_width_ch: float = 2.0,
        *,
        auto_enabled: bool = True,
        window: int = 20,
        min_ch: float = 0.90,
        max_ch: float = 5.00,
    ) -> None:
        self.min_ch = float(min_ch)
        self.max_ch = float(max_ch)
        self.window = max(4, int(window))
        self.auto_enabled = bool(auto_enabled)
        init = float(np.clip(initial_lane_width_ch, self.min_ch, self.max_ch))
        self._baseline_ch = init
        self.left_lane_ch = init
        self.right_lane_ch = init
        self._left_hist: deque[float] = deque(maxlen=self.window)
        self._right_hist: deque[float] = deque(maxlen=self.window)
        self._last_left_t: float = -1e9
        self._last_right_t: float = -1e9
        self._last_raw_left: float | None = None
        self._last_raw_right: float | None = None
        self._last_edge_points: tuple[tuple[float, float], ...] = ()

    def current(self) -> RoadWidthEstimate:
        n_obs = len(self._left_hist) + len(self._right_hist)
        conf = float(np.clip(n_obs / float(max(4, self.window)), 0.0, 1.0)) if self.auto_enabled else 1.0
        return RoadWidthEstimate(
            left_lane_ch=self.left_lane_ch,
            right_lane_ch=self.right_lane_ch,
            lane_width_ch=0.5 * (self.left_lane_ch + self.right_lane_ch),
            raw_left_ch=self._last_raw_left,
            raw_right_ch=self._last_raw_right,
            confidence=conf,
            auto_enabled=self.auto_enabled,
            edge_points=self._last_edge_points if self.auto_enabled else (),
        )

    def clear_edge_points(self) -> None:
        """Clear latest visual road-edge points (e.g. while lost/searching)."""
        self._last_edge_points = ()

    def reset(self, initial_lane_width_ch: float | None = None) -> None:
        if initial_lane_width_ch is not None:
            self._baseline_ch = float(np.clip(initial_lane_width_ch, self.min_ch, self.max_ch))
        self.left_lane_ch = self._baseline_ch
        self.right_lane_ch = self._baseline_ch
        self._left_hist.clear()
        self._right_hist.clear()
        self._last_left_t = -1e9
        self._last_right_t = -1e9
        self._last_raw_left = None
        self._last_raw_right = None
        self._last_edge_points = ()

    def set_fixed_width(self, lane_w_ch: float) -> None:
        self.auto_enabled = False
        val = float(np.clip(lane_w_ch, self.min_ch, self.max_ch))
        self.left_lane_ch = val
        self.right_lane_ch = val
        self._last_edge_points = ()

    def nudge(self, delta_ch: float) -> RoadWidthEstimate:
        self.set_fixed_width(self.current().lane_width_ch + float(delta_ch))
        return self.current()

    @staticmethod
    def _step_toward(cur: float, target: float, alpha: float, max_step: float) -> float:
        delta = alpha * (target - cur)
        delta = float(np.clip(delta, -max_step, max_step))
        return cur + delta

    def update(
        self,
        raw_left_ch: float | None,
        raw_right_ch: float | None,
        now: float,
        *,
        fast: bool = False,
        edge_points: list[tuple[float, float]] | None = None,
    ) -> RoadWidthEstimate:
        if not self.auto_enabled:
            self._last_edge_points = ()
            return self.current()

        self._last_raw_left = raw_left_ch
        self._last_raw_right = raw_right_ch
        self._last_edge_points = tuple(edge_points) if edge_points is not None else ()

        if raw_left_ch is not None:
            self._left_hist.append(float(np.clip(raw_left_ch, self.min_ch, self.max_ch)))
            self._last_left_t = now
        if raw_right_ch is not None:
            self._right_hist.append(float(np.clip(raw_right_ch, self.min_ch, self.max_ch)))
            self._last_right_t = now

        min_samples = 2 if fast else 4
        alpha = 0.35 if fast else 0.12
        max_step = 0.35 if fast else 0.03

        left_ready = len(self._left_hist) >= min_samples
        right_ready = len(self._right_hist) >= min_samples

        if left_ready:
            med_l = float(np.median(self._left_hist))
            self.left_lane_ch = float(
                np.clip(self._step_toward(self.left_lane_ch, med_l, alpha, max_step), self.min_ch, self.max_ch)
            )
        if right_ready:
            med_r = float(np.median(self._right_hist))
            self.right_lane_ch = float(
                np.clip(self._step_toward(self.right_lane_ch, med_r, alpha, max_step), self.min_ch, self.max_ch)
            )

        # Single-side propagation when the opposite curb is out of view or stale.
        left_stale = (not left_ready) or ((now - self._last_left_t) > 2.5)
        right_stale = (not right_ready) or ((now - self._last_right_t) > 2.5)
        if left_ready and right_stale and raw_left_ch is not None:
            self.right_lane_ch = float(
                np.clip(
                    self._step_toward(self.right_lane_ch, self.left_lane_ch, alpha, max_step),
                    self.min_ch,
                    self.max_ch,
                )
            )
        elif right_ready and left_stale and raw_right_ch is not None:
            self.left_lane_ch = float(
                np.clip(
                    self._step_toward(self.left_lane_ch, self.right_lane_ch, alpha, max_step),
                    self.min_ch,
                    self.max_ch,
                )
            )

        # Asymmetry clamp on output.
        lo = min(self.left_lane_ch, self.right_lane_ch)
        hi = max(self.left_lane_ch, self.right_lane_ch)
        if hi > 1.45 * lo:
            capped = min(self.max_ch, 1.45 * lo)
            if self.left_lane_ch > self.right_lane_ch:
                self.left_lane_ch = capped
            else:
                self.right_lane_ch = capped

        return self.current()


def is_straight_for_overtake(
    perc: Perception | None,
    min_chain: int = 3,
    max_turn_deg: float = 18.0,
    max_curv: float = 0.14,
) -> bool:
    """Return True when the centre-dash chain ahead is straight enough to overtake.

    Measures road straightness from the un-offset dash coordinates whenever real
    ``Dash`` entries are present so a right/left lane offset does not inflate
    pure-pursuit curvature on straightaways. Falls back to ``perc.curvature``
    for synthetic ``Perception`` objects whose ``chain`` entries are placeholders.
    """
    if perc is None or perc.n_chain < min_chain:
        return False
    max_turn_rad = math.radians(max_turn_deg)
    if abs(perc.turn_ahead) > max_turn_rad:
        return False

    chain = perc.chain
    has_dash_coords = bool(chain) and all(
        d is not None and hasattr(d, "X") and hasattr(d, "Z") for d in chain
    )
    if not has_dash_coords:
        return abs(perc.curvature) <= max_curv

    pts = np.array([(float(d.X), float(d.Z)) for d in chain], dtype=np.float64)
    segs = np.diff(pts, axis=0)
    lens = np.hypot(segs[:, 0], segs[:, 1])
    if np.any(lens < 1e-6):
        return abs(perc.curvature) <= max_curv
    heads = np.arctan2(segs[:, 0], segs[:, 1])

    if len(pts) == 2:
        if abs(float(heads[0])) > math.radians(max_turn_deg + 4.0):
            return False
        ux, uz = float(segs[0, 0] / lens[0]), float(segs[0, 1] / lens[0])
        for d in chain:
            if getattr(d, "oriented", False):
                dot = min(1.0, abs(ux * float(d.ux) + uz * float(d.uz)))
                if math.acos(dot) > math.radians(20.0):
                    return False
        return True

    local = (np.diff(heads) + math.pi) % (2.0 * math.pi) - math.pi
    total = (float(heads[-1] - heads[0]) + math.pi) % (2.0 * math.pi) - math.pi
    if abs(total) > max_turn_rad or float(np.max(np.abs(local))) > max_turn_rad:
        return False
    if abs(float(np.median(heads))) > math.radians(32.0):
        return False

    chord = pts[-1] - pts[0]
    chord_len = float(np.hypot(chord[0], chord[1]))
    if chord_len < 1e-6:
        return False
    nx, nz = chord[1] / chord_len, -chord[0] / chord_len
    rel = pts[1:-1] - pts[0]
    max_sag = float(np.max(np.abs(rel[:, 0] * nx + rel[:, 1] * nz)))
    est_curv = 8.0 * max_sag / max(chord_len * chord_len, (0.5 * P) ** 2)
    return est_curv <= max_curv


def centerline_lateral_cm(
    perc: Perception | None,
    x_cm: float,
    z_cm: float,
    camera_height_cm: float = 4.0,
) -> float | None:
    """Signed lateral offset (cm) of ground point ``(x_cm, z_cm)`` from the centre-dash chain.

    Positive values lie to the right of the centre dashes (right lane); negative
    values lie to the left (left / oncoming lane). Extrapolates linearly along the
    start/end segments when ``(x_cm, z_cm)`` lies before the first dash or beyond
    the furthest dash. Returns ``None`` when ``perc`` has no real dash coordinates.
    """
    if perc is None or not perc.chain or camera_height_cm <= 1e-6:
        return None
    chain = perc.chain
    if not all(d is not None and hasattr(d, "X") and hasattr(d, "Z") for d in chain):
        return None

    h_cm = float(camera_height_cm)
    pts = np.array([(float(d.X) * h_cm, float(d.Z) * h_cm) for d in chain], dtype=np.float64)
    p = np.array([float(x_cm), float(z_cm)], dtype=np.float64)

    if len(pts) == 1:
        d0 = chain[0]
        nx, nz = 1.0, 0.0
        if getattr(d0, "oriented", False):
            ux, uz = float(d0.ux), float(d0.uz)
            norm = math.hypot(ux, uz)
            if norm > 1e-6:
                ux /= norm
                uz /= norm
                if uz < 0.0:
                    ux, uz = -ux, -uz
                nx, nz = uz, -ux
        return float((p[0] - pts[0, 0]) * nx + (p[1] - pts[0, 1]) * nz)

    n_seg = len(pts) - 1
    min_extrap_len = 4.0  # cm; avoid noisy ray extrapolation from a clipped end dash

    # Precompute stable start/end tangents for ray extrapolation.
    start_v = pts[1] - pts[0]
    if float(np.hypot(start_v[0], start_v[1])) < min_extrap_len and len(pts) >= 3:
        for j in range(2, len(pts)):
            cand = pts[j] - pts[0]
            if float(np.hypot(cand[0], cand[1])) >= min_extrap_len:
                start_v = cand
                break
    end_v = pts[-1] - pts[-2]
    if float(np.hypot(end_v[0], end_v[1])) < min_extrap_len and len(pts) >= 3:
        for j in range(len(pts) - 3, -1, -1):
            cand = pts[-1] - pts[j]
            if float(np.hypot(cand[0], cand[1])) >= min_extrap_len:
                end_v = cand
                break

    best_dist2 = float("inf")
    best_signed: float | None = None
    for i in range(n_seg):
        a = pts[i]
        b = pts[i + 1]
        v = b - a
        seg_len2 = float(v[0] * v[0] + v[1] * v[1])
        if seg_len2 < 1e-9:
            continue
        t = float((p[0] - a[0]) * v[0] + (p[1] - a[1]) * v[1]) / seg_len2
        if i == 0 and t < 0.0:
            sv_len = float(np.hypot(start_v[0], start_v[1]))
            if sv_len < 1e-6:
                continue
            u = start_v / sv_len
            s = min(0.0, float((p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1]))
            q = a + s * u
        elif i == n_seg - 1 and t > 1.0:
            ev_len = float(np.hypot(end_v[0], end_v[1]))
            if ev_len < 1e-6:
                continue
            u = end_v / ev_len
            s = max(0.0, float((p[0] - b[0]) * u[0] + (p[1] - b[1]) * u[1]))
            q = b + s * u
        else:
            t_c = max(0.0, min(1.0, t))
            q = a + t_c * v
            u = v / math.sqrt(seg_len2)
        diff = p - q
        dist2 = float(diff[0] * diff[0] + diff[1] * diff[1])
        if dist2 < best_dist2:
            best_dist2 = dist2
            # Right-pointing unit normal: (u_z, -u_x)
            best_signed = float(diff[0] * u[1] - diff[1] * u[0])
    return best_signed


class SmartDashMixin:
    """Shared smart-road layer: smooth right/left lane offset, car-box masking, and width probing."""

    mode_name: str = "auto"

    def __init__(
        self,
        *args,
        lane_slew_per_frame: float = 0.12,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_lane_offset: float = 0.0
        self.current_lane_offset: float = 0.0
        self.lane_slew_per_frame: float = float(lane_slew_per_frame)
        self.lane_keeping_enabled: bool = True
        self.lane_width_ch: float = 2.0
        self._ignore_boxes_norm: list[tuple[float, float, float, float]] = []

    def measure_road_width(
        self, perc: Perception | None
    ) -> tuple[float | None, float | None, list[tuple[float, float]]]:
        """Measure left/right lane widths from ``perc`` using the active ignore boxes."""
        return measure_road_edges(self, perc, ignore_boxes_norm=self._ignore_boxes_norm)

    def set_ignore_boxes(
        self, boxes_norm: list[tuple[float, float, float, float]]
    ) -> None:
        """Mask out dash blobs that fall inside detected car/pedestrian boxes."""
        self._ignore_boxes_norm = list(boxes_norm)

    def set_lane_offset(self, offset_ch: float, immediate: bool = False) -> None:
        """Set target ground-plane lane offset in camera heights (+ = right, - = left)."""
        self.target_lane_offset = float(offset_ch)
        if immediate:
            self.current_lane_offset = float(offset_ch)

    def _points_in_ignore_boxes(
        self,
        X: np.ndarray,
        Z: np.ndarray,
        *,
        pad_x: float = 0.045,
        pad_y: float = 0.035,
    ) -> np.ndarray:
        """Return mask of ground points (X, Z) falling inside padded detected object boxes."""
        cam = self.cam
        xa = np.atleast_1d(np.asarray(X, dtype=np.float64))
        za = np.atleast_1d(np.asarray(Z, dtype=np.float64))
        hit = np.zeros(len(xa), dtype=bool)
        if cam is None or not self._ignore_boxes_norm:
            return hit
        xs, ys = cam.to_image(xa, za)
        nx = xs / max(1.0, float(cam.width))
        ny = (ys + float(cam.crop_top)) / max(1.0, float(cam.full_height))
        for x1, y1, x2, y2 in self._ignore_boxes_norm:
            hit |= (
                (nx >= x1 - pad_x)
                & (nx <= x2 + pad_x)
                & (ny >= y1 - pad_y)
                & (ny <= y2 + pad_y)
            )
        return hit

    def _sides_are_road(self, mx: float, mz: float, ux: float, uz: float) -> bool:
        """Keep centre dashes beside a detected car or narrow curb using adaptive side offset."""
        narrow = self.lane_width_ch < 1.5
        if (not self._ignore_boxes_norm and not narrow) or self.cam is None:
            return super()._sides_are_road(mx, mz, ux, uz)
        side_off = (
            min(ROAD_SIDE_OFFSET, max(0.32, 0.55 * self.lane_width_ch))
            if narrow
            else ROAD_SIDE_OFFSET
        )
        nx, nz = uz, -ux
        along = np.array([-0.15, 0.0, 0.15]) * P
        ok_sides = 0
        occluded_sides = 0
        for s in (-1.0, 1.0):
            sx = mx + ux * along + s * side_off * nx
            sz = mz + uz * along + s * side_off * nz
            if self._ignore_boxes_norm and bool(np.any(self._points_in_ignore_boxes(sx, sz))):
                occluded_sides += 1
                continue
            frac = self._road_fraction(sx, sz)
            if frac is not None and frac < ROAD_OK_FRACTION:
                return False
            ok_sides += 1
        return ok_sides >= 1 and occluded_sides <= 1

    def _gap_is_road(self, a: Dash, b: Dash, n: int) -> bool:
        """Verify road gap between dashes while ignoring occluded sides and narrow curbs."""
        narrow = self.lane_width_ch < 1.5
        if (not self._ignore_boxes_norm and not narrow) or self.cam is None:
            return super()._gap_is_road(a, b, n)
        gap_side_off = (
            min(GAP_SIDE_OFFSET, max(0.28, 0.45 * self.lane_width_ch))
            if narrow
            else GAP_SIDE_OFFSET
        )
        dx_img, dy_img = b.x - a.x, b.y - a.y
        if math.hypot(dx_img, dy_img) / n < 8.0:
            return True
        vx, vz = b.X - a.X, b.Z - a.Z
        length = math.hypot(vx, vz) or 1.0
        nx, nz = vz / length, -vx / length
        ts = (np.arange(n) + 0.5) / n
        lat = np.array([-0.05, 0.0, 0.05]) * P
        X = (a.X + vx * ts[:, None] + nx * lat[None, :]).ravel()
        Z = (a.Z + vz * ts[:, None] + nz * lat[None, :]).ravel()
        frac = self._road_fraction(X, Z)
        if frac is not None and frac < ROAD_OK_FRACTION:
            return False
        gap = self._sample(X, Z)
        side_lat = np.array([-gap_side_off, gap_side_off])
        sX = (a.X + vx * ts[:, None] + nx * side_lat[None, :]).ravel()
        sZ = (a.Z + vz * ts[:, None] + nz * side_lat[None, :]).ravel()
        clear = (
            ~self._points_in_ignore_boxes(sX, sZ)
            if self._ignore_boxes_norm
            else np.ones(len(sX), dtype=bool)
        )
        if np.any(clear):
            side = self._sample(sX[clear], sZ[clear])
            if len(gap) and len(side):
                if float(np.median(gap[:, 2])) > GAP_REL_MAX * float(np.median(side[:, 2])) + self.gap_abs_margin:
                    return False
        return True

    def _is_continuous_curb(self, d: Dash, cam: GroundCamera) -> bool:
        """Return True when ``d`` looks like a segment of a solid/alternating curb rather than a dash.

        Real centre dashes have empty road gaps immediately beyond BOTH longitudinal tips
        (along ``+/-(ux, uz)``). Solid white curbs that break into dash-sized fragments
        (or white blocks inside a red-and-white curb) continue bright or hit curb paint
        right past their ends.
        """
        if not d.oriented or d.length <= 1e-4 or self._hsv_s is None:
            return False
        ux, uz = float(d.ux), float(d.uz)
        norm = math.hypot(ux, uz)
        if norm < 1e-6:
            return False
        ux /= norm
        uz /= norm
        # Ensure +u points away from car (+Z) so bottom-clipped blobs still check their forward tip.
        if uz < 0.0:
            ux, uz = -ux, -uz

        half_len = 0.5 * float(d.length)
        # Account for perspective row-depth (3x3 blur halo) so far dashes never sample
        # their own tip or reach all the way into the next real centre dash (~0.53*P gap).
        row_depth = (float(d.Z) * float(d.Z)) / max(float(cam.f), 1.0)
        off1 = max(0.14 * P, 1.8 * row_depth)
        off2 = off1 + max(0.12 * P, 1.5 * row_depth)
        offsets = np.array([off1, off2], dtype=np.float64)
        can_check_gap = off2 < 0.45 * P
        signs = (1.0,) if d.bottom else (-1.0, 1.0)
        lo_thr, _ = self._candidate_thresholds(float(self.road_v or 40.0))
        cont_v_thr = max(lo_thr * 0.82, 1.32 * float(self.road_v or 40.0))
        paint_block = getattr(self, "_paint_block", None)
        h, w = self._hsv_s.shape[:2]
        y_lo = max(0, int(cam.y_h) + 2)

        for sign in signs:
            ds = half_len + offsets
            ex = d.X + sign * ux * ds
            ez = d.Z + sign * uz * ds
            # Skip points behind camera or inside detected object boxes.
            if np.any(ez <= 0.25):
                continue
            if self._ignore_boxes_norm and bool(np.any(self._points_in_ignore_boxes(ex, ez, pad_x=0.02, pad_y=0.02))):
                continue
            xs, ys = cam.to_image(ex, ez)
            xi = np.round(xs).astype(np.int32)
            yi = np.round(ys).astype(np.int32)
            vis = (xi >= 1) & (xi < w - 1) & (yi >= y_lo) & (yi < h - 1)
            if not np.any(vis):
                continue
            xi_v, yi_v = xi[vis], yi[vis]
            # 1. End-cap lands directly on off-road curb/grass/sand paint (e.g. red-white-red curb).
            if paint_block is not None and bool(np.any(paint_block[yi_v, xi_v])):
                return True
            # 2. Both gap points stay bright & neutral -> continuous solid border line!
            if can_check_gap and int(vis.sum()) >= 2:
                px = self._hsv_s[yi_v, xi_v]
                bright_neutral = (px[:, 2] >= cont_v_thr) & (px[:, 1] < 110)
                if bool(np.all(bright_neutral)):
                    return True
                # Also check road fraction along the tip gap: real dashes have road right past both ends.
                frac = self._road_fraction(ex[vis], ez[vis])
                if frac is not None and frac < 0.25:
                    return True

        # 3. Outer-edge curb suppression when a fresh multi-dash centre chain is already locked.
        if (
            self.prev_path is not None
            and len(self.prev_path) >= 3
            and self._prev_path_age <= 2
            and self.lane_width_ch >= 1.2
        ):
            lat_dist = dist_to_polyline(d.X, d.Z, self.prev_path)
            if lat_dist >= max(0.82 * self.lane_width_ch, 1.65):
                return True
        return False

    def _candidates(
        self,
        work: np.ndarray,
        hsv: np.ndarray,
        cam: GroundCamera,
        want_mask: bool,
    ) -> tuple[list[Dash], np.ndarray | None]:
        dashes, mask = super()._candidates(work, hsv, cam, want_mask)
        if not dashes:
            return dashes, mask

        pad = 0.004
        inv_w = 1.0 / max(1.0, float(cam.width))
        inv_fh = 1.0 / max(1.0, float(cam.full_height))
        kept: list[Dash] = []
        for d in dashes:
            if self._ignore_boxes_norm:
                nx = d.x * inv_w
                ny = (d.y + cam.crop_top) * inv_fh
                blocked = False
                for x1, y1, x2, y2 in self._ignore_boxes_norm:
                    if (x1 - pad) <= nx <= (x2 + pad) and (y1 - pad) <= ny <= (y2 + pad):
                        blocked = True
                        break
                if blocked:
                    self.rejects.append((d.x, d.y, "object"))
                    continue
            if self._is_continuous_curb(d, cam):
                self.rejects.append((d.x, d.y, "curb_line"))
                continue
            kept.append(d)
        return kept, mask

    def _pursuit(self, chain: list[Dash], cam: GroundCamera):
        want_lane = self.target_lane_offset if self.lane_keeping_enabled else 0.0
        delta = want_lane - self.current_lane_offset
        step = self.lane_slew_per_frame
        if abs(delta) <= step:
            self.current_lane_offset = want_lane
        else:
            self.current_lane_offset += math.copysign(step, delta)

        # Identical to drive_auto.py when centered on dashes.
        if abs(self.current_lane_offset) <= 1e-3 and abs(want_lane) <= 1e-3:
            return super()._pursuit(chain, cam)

        empty = np.zeros((0, 2))
        self._path_blocked = False
        self._lead = 0.0
        if len(chain) >= 2:
            dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
            self._lead = dx / (math.hypot(dx, dz) or 1.0)
        elif chain and chain[0].oriented:
            self._lead = chain[0].ux
        turn = 0.0
        if len(chain) >= 3:
            v0 = (chain[1].X - chain[0].X, chain[1].Z - chain[0].Z)
            v1 = (chain[-1].X - chain[-2].X, chain[-1].Z - chain[-2].Z)
            turn = math.atan2(v1[0], v1[1]) - math.atan2(v0[0], v0[1])
            turn = (turn + math.pi) % (2 * math.pi) - math.pi
        self._update_hug(chain)
        if not chain:
            return empty, None, 0.0, 0.0

        pts = [(d.X, d.Z) for d in chain]
        if len(pts) == 1:
            d = chain[0]
            ux, uz = (d.ux, d.uz) if d.oriented else (0.0, 1.0)
            if uz < 0.15 and abs(ux) < 0.15:
                ux, uz = 0.0, 1.0
            pts.append((d.X + ux * P, d.Z + uz * P))
        poly = np.array(pts, dtype=np.float64)

        seg = poly[1] - poly[0]
        seg_len = float(np.hypot(*seg)) or 1.0
        direction = seg / seg_len
        if direction[1] > 0.2 and poly[0, 1] > 0.9 * P:
            back = (poly[0, 1] - 0.8 * P) / direction[1]
            back = min(back, 0.85 * P)
            poly = np.vstack([poly[0] - direction * back, poly])

        # Keep _free zeroed in lane-keeping mode so drift compensation never fights the lane offset.
        if abs(self.current_lane_offset) > 1e-3:
            self._free = 0.0
        elif self._hug_phase == "" and len(chain) >= 2 and abs(turn) < math.radians(HUG_START_DEG):
            zs = np.array([d.Z for d in chain])
            xs = np.array([d.X for d in chain])
            _slope, at_car = np.polyfit(zs, xs, 1)
            want = float(np.clip(-at_car, -STRAIGHT_TOLERANCE, STRAIGHT_TOLERANCE))
            self._free += STRAIGHT_FOLLOW * (want - self._free)
        else:
            self._free += HUG_RELEASE * (0.0 - self._free)

        # Relax lane offset on sharp turns so the offset polyline never cuts across the
        # inside curb or masks a sharp corner's true curvature.
        eff_lane_offset = self.current_lane_offset
        if abs(eff_lane_offset) > 1e-3:
            bend_deg = math.degrees(abs(turn))
            if bend_deg > 18.0:
                turning_into_lane = (turn * eff_lane_offset) > 0.0
                min_scale = 0.25 if turning_into_lane else 0.45
                span = 30.0 if turning_into_lane else 40.0
                scale = float(np.clip(1.0 - (bend_deg - 18.0) / span, min_scale, 1.0))
                eff_lane_offset *= scale

        def _aim_with_offset(base_poly: np.ndarray, total_offset: float):
            p_use = offset_polyline(base_poly, total_offset) if abs(total_offset) > 1e-3 else base_poly
            rad = np.hypot(p_use[:, 0], p_use[:, 1])
            tgt = tuple(p_use[-1])
            if rad[0] >= LOOKAHEAD:
                tgt = point_along(p_use, nearest_arclength(p_use) + JOIN_AHEAD)
            else:
                for i in range(len(p_use) - 1):
                    if rad[i] < LOOKAHEAD <= rad[i + 1]:
                        a, b = p_use[i], p_use[i + 1]
                        d_v = b - a
                        qa = float(d_v @ d_v)
                        qb = 2.0 * float(a @ d_v)
                        qc = float(a @ a) - LOOKAHEAD ** 2
                        disc = max(qb * qb - 4 * qa * qc, 0.0)
                        t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 1e-9 else 0.0
                        t = float(np.clip(t, 0.0, 1.0))
                        tgt = tuple(a + d_v * t)
                        break
            tx_i, tz_i = float(tgt[0]), float(tgt[1])
            curv_i = 2.0 * tx_i / max(tx_i * tx_i + tz_i * tz_i, (0.5 * P) ** 2)
            blocked_i = self._arc_blocked(tx_i, tz_i, curv_i)
            return p_use, (tx_i, tz_i), float(curv_i), blocked_i

        base_poly = poly
        offset = self._hug + self._free + eff_lane_offset
        poly, (tx, tz), curvature, blocked = _aim_with_offset(base_poly, offset)

        # If the lane-offset arc clips inside-corner paint (curb/grass/sand), pull back toward
        # the centre dashes before declaring the path blocked so TRACK isn't falsely aborted.
        if blocked and abs(eff_lane_offset) > 0.10:
            for frac in (0.4, 0.0):
                p_try, tgt_try, curv_try, blk_try = _aim_with_offset(
                    base_poly, self._hug + self._free + eff_lane_offset * frac
                )
                if not blk_try:
                    poly, (tx, tz), curvature, blocked = p_try, tgt_try, curv_try, blk_try
                    break

        self._path_blocked = blocked
        return poly, (float(tx), float(tz)), float(curvature), float(turn)


class SmartWhiteDashFinder(SmartDashMixin, WhiteDashFinder):
    """``drive_white.py`` perception + smart lane offset, object-box masking, and width probing."""

    mode_name: str = "white"

    def _update_paint_masks(self, hsv: np.ndarray) -> None:
        """Build curb/grass/sand paint masks while clearing regions occupied by cars/pedestrians."""
        super()._update_paint_masks(hsv)
        cam = self.cam
        if not self._ignore_boxes_norm or cam is None:
            return
        h, w = hsv.shape[:2]
        pad_x, pad_y = 0.015, 0.015
        for x1, y1, x2, y2 in self._ignore_boxes_norm:
            wx1 = max(0, int(math.floor((x1 - pad_x) * cam.width)))
            wx2 = min(w, int(math.ceil((x2 + pad_x) * cam.width)))
            wy1 = max(0, int(math.floor((y1 - pad_y) * cam.full_height - cam.crop_top)))
            wy2 = min(h, int(math.ceil((y2 + pad_y) * cam.full_height - cam.crop_top)))
            if wx2 <= wx1 or wy2 <= wy1:
                continue
            for m in self._paint_masks.values():
                m[wy1:wy2, wx1:wx2] = 0
            for t in self._paint_touch.values():
                t[wy1:wy2, wx1:wx2] = False
            if self._paint_block is not None:
                self._paint_block[wy1:wy2, wx1:wx2] = False


class SmartBlackDashFinder(SmartDashMixin, BlackDashFinder):
    """``drive_black.py`` perception + smart lane offset, object-box masking, and width probing."""

    mode_name: str = "black"


class SmartDashFinder(SmartDashMixin, AdaptiveDashFinder):
    """``AdaptiveDashFinder`` extended with smooth right/left lane offset and car-box masking."""

    mode_name: str = "auto"

    def __init__(
        self,
        profile: ColorProfile | None = None,
        *,
        lane_slew_per_frame: float = 0.12,
    ) -> None:
        super().__init__(profile=profile, lane_slew_per_frame=lane_slew_per_frame)


def create_smart_finder(
    polarity: str,
    *,
    lane_slew_per_frame: float = 0.12,
) -> SmartDashMixin:
    """Instantiate the ``drive_white`` or ``drive_black`` smart finder for ``polarity``."""
    if polarity == "bright":
        return SmartWhiteDashFinder(lane_slew_per_frame=lane_slew_per_frame)
    if polarity == "dark":
        return SmartBlackDashFinder(lane_slew_per_frame=lane_slew_per_frame)
    return SmartDashFinder(lane_slew_per_frame=lane_slew_per_frame)
