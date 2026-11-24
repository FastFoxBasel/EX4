"""Drive the toy-mat circuit by following its white centre dashes.

Why this exists
---------------
The earlier scripts either needed a cloud model (latency), looked for dashes
at one fixed image row (breaks in tight corners, where the dash line sweeps
sideways across the frame), required two dashes at all times (stops in the
middle of a corner when only one is visible), or steered at the middle of
"all dark pixels" (which mixes parallel lanes and the mat border).

This driver instead:

  1. Finds white dashes locally on every frame (no network, ~5 ms):
     bright blobs that are clearly brighter than the road around them,
     have a dash-like shape, and are surrounded by road (not floor, curb,
     checker squares or arrows).  Thresholds are *relative* to the road
     brightness, so camera auto-exposure / white-balance drift is harmless.
  2. Maps the dashes onto an approximate ground plane (a flat-road camera
     model), so "forward", "sideways" and "spacing" mean the same thing in
     a straight and in a hairpin.
  3. Chains the dashes into a path, even when the line runs sideways across
     the picture, and works with as little as ONE visible dash.
  4. Steers with pure pursuit: aim at the point on the path one lookahead
     ahead of the car.  Speed drops with the curvature it has to follow.
  5. If the line is lost it coasts, keeps turning toward the side where it
     was last seen, and only then stops -- it re-acquires on its own.

Keys (click the video window first)
-----------------------------------
  A          arm (the car stays stopped until you press A)
  X / SPACE  disarm and stop
  + / -      faster / slower (shifts both throttle values)
  [ / ]      less / more steering gain
  G          toggle ground-grid overlay (to check the camera model)
  M          toggle white-mask view
  R          start / stop recording an annotated video
  P          save a screenshot
  Q / ESC    quit (the car is stopped and centred first)

Offline test (no car needed), e.g. on a recorded lap:
  python mat_lap_drive.py --video lap.mp4 --out annotated.mp4 --log run.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
    CarController,
    clamp,
)

# =============================================================================
# TUNING -- everything you are likely to touch is in this block
# =============================================================================

# --- speed (throttle bytes; THROTTLE_STOP = 0x80 is stopped, larger = faster)
THROTTLE_STRAIGHT = THROTTLE_STOP + 16   # 0x90: line is straight and well seen
THROTTLE_CURVE = THROTTLE_FORWARD        # 0x8A: tight curve / only one dash
THROTTLE_CREEP = THROTTLE_FORWARD        # while re-finding a lost line
THROTTLE_RAMP_PER_FRAME = 2              # gentle speed-up (slowing is instant)

# --- steering: command = CENTER + STEER_GAIN * curvature
# curvature is 1 / (camera heights) of the arc that reaches the target point;
# a full-lock turn is roughly 0.3.  [ and ] change this live.
STEER_GAIN = 190.0
STEER_SMOOTHING = 0.60        # 0 = frozen, 1 = no smoothing
STEER_SLEW_PER_FRAME = 32     # biggest change of the steering byte per frame
LOOKAHEAD = 3.0               # pure-pursuit distance, in camera heights (~16 cm)
SPEED_SLOW_CURVATURE = 0.22   # |curvature| at which speed has dropped to CURVE
SPEED_FAST_CURVATURE = 0.06   # |curvature| below which speed is STRAIGHT

# --- what to do when the line disappears
COAST_SECONDS = 0.35          # hold the last steering at creep speed
SEARCH_SECONDS = 2.5          # keep turning toward where the line was last seen
SEARCH_TURN_FRACTION = 0.70   # of full lock, when the line left toward a side
FRAME_STALL_SECONDS = 0.50    # no new camera frame for this long -> stop
COMMAND_STALE_SECONDS = 0.35  # heartbeat thread stops the car if updates stop
HEARTBEAT_SECONDS = 0.05

# --- camera model (fractions of the image).  Check with the G overlay: the
# grid lines should look like evenly spaced rows of dashes on a straight.
FOCAL_FRACTION = 0.70         # focal length / image width  (~70 deg field)
HORIZON_FRACTION = 0.17       # image row of the ground horizon / image height

# --- dash detection
WORK_WIDTH = 424              # frames are shrunk to this width for vision
WHITE_SATURATION_MAX = 95
MAX_RANGE = 6.0               # ignore anything farther than this (camera heights)
SEED_RANGE = 4.2              # a chain must start closer than this
NOMINAL_PERIOD = 1.0          # dash-to-dash spacing, in camera heights
MIN_CONTRAST = 1.60           # dash brightness / surrounding road brightness
MAX_CHAIN = 8

WINDOW_NAME = "Mat Lap Drive - CLICK HERE"


# =============================================================================
# Camera model
# =============================================================================
class GroundCamera:
    """Flat-ground pinhole model.  Units are 'camera heights'.

    X is sideways (right positive), Z is forward.  Only the *shape* of the
    path matters to the controller, so an approximate model is fine.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.cx = width / 2.0
        self.f = FOCAL_FRACTION * width
        self.y_h = HORIZON_FRACTION * height
        self.y_min = self.y_h + self.f / MAX_RANGE

    def to_ground(self, x, y):
        dy = np.maximum(np.asarray(y, dtype=np.float64) - self.y_h, 1.0)
        return (np.asarray(x, dtype=np.float64) - self.cx) / dy, self.f / dy

    def to_image(self, X, Z):
        dy = self.f / np.maximum(np.asarray(Z, dtype=np.float64), 1e-3)
        return self.cx + np.asarray(X, dtype=np.float64) * dy, self.y_h + dy


# =============================================================================
# Perception data
# =============================================================================
@dataclass
class Dash:
    x: float                 # image position (work resolution)
    y: float
    w: int
    h: int
    area: int
    X: float                 # ground position
    Z: float
    ux: float                # unit vector along the dash, ground plane
    uz: float
    elong: float             # length / width in the ground plane (0 = unknown)
    contrast: float
    clipped: bool
    bottom: bool = False


@dataclass
class Perception:
    work: np.ndarray                       # shrunken BGR frame (for drawing)
    dashes: list[Dash]                     # every accepted dash
    chain: list[Dash]                      # the dashes that form the path
    path: np.ndarray                       # (N,2) ground polyline X,Z (may include extrapolated points)
    target: tuple[float, float] | None     # pure-pursuit target, ground plane
    curvature: float                       # pure-pursuit curvature (+ = right)
    turn_ahead: float                      # heading change along the chain, rad (+ = right)
    contrast: float
    road_v: float
    white_mask: np.ndarray | None = None
    proc_ms: float = 0.0
    cam: GroundCamera | None = None

    @property
    def n_chain(self) -> int:
        return len(self.chain)


# =============================================================================
# Perception
# =============================================================================
def _angle_between(ax: float, az: float, bx: float, bz: float) -> float:
    dot = ax * bx + az * bz
    cross = ax * bz - az * bx
    return abs(math.atan2(cross, dot))


def _dist_to_polyline(px: float, pz: float, poly: np.ndarray) -> float:
    if poly is None or len(poly) == 0:
        return 0.0
    if len(poly) == 1:
        return float(math.hypot(px - poly[0, 0], pz - poly[0, 1]))
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ap = np.array([px, pz]) - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
    t = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return float(np.sqrt(((closest - np.array([px, pz])) ** 2).sum(axis=1)).min())


class DashFinder:
    """Frame in, dash chain + pursuit target out."""

    def __init__(self) -> None:
        self.cam: GroundCamera | None = None
        self.road_v: float | None = None
        self.prev_path: np.ndarray | None = None
        self._prev_path_age = 99

    # ------------------------------------------------------------------ api
    def find(self, frame: np.ndarray, want_mask: bool = False) -> Perception:
        t0 = time.perf_counter()
        h0, w0 = frame.shape[:2]
        scale = WORK_WIDTH / float(w0)
        work = cv2.resize(
            frame, (WORK_WIDTH, int(round(h0 * scale))), interpolation=cv2.INTER_AREA
        )
        height, width = work.shape[:2]
        if self.cam is None or (self.cam.width, self.cam.height) != (width, height):
            self.cam = GroundCamera(width, height)
            self.prev_path = None
        cam = self.cam

        dashes, mask = self._candidates(work, cam, want_mask)
        chain = self._build_chain(dashes, cam)
        path, target, curvature, turn_ahead = self._pursuit(chain, cam)

        if len(chain) >= 2:
            self.prev_path = np.array([[d.X, d.Z] for d in chain])
            self._prev_path_age = 0
        else:
            self._prev_path_age += 1
            if self._prev_path_age > 8:
                self.prev_path = None

        contrast = float(np.mean([d.contrast for d in chain])) if chain else 0.0
        return Perception(
            work=work,
            dashes=dashes,
            chain=chain,
            path=path,
            target=target,
            curvature=curvature,
            turn_ahead=turn_ahead,
            contrast=contrast,
            road_v=float(self.road_v or 0.0),
            white_mask=mask,
            proc_ms=(time.perf_counter() - t0) * 1000.0,
            cam=cam,
        )

    # ----------------------------------------------------------- candidates
    def _candidates(self, work, cam: GroundCamera, want_mask: bool):
        height, width = work.shape[:2]
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1]
        val = hsv[..., 2]

        # Road brightness reference: the darker 35th percentile of the lower
        # part of the picture.  Dashes are few, so this is the road.
        ref = float(np.percentile(val[int(height * 0.62)::2, ::2], 35))
        self.road_v = ref if self.road_v is None else 0.7 * self.road_v + 0.3 * ref
        road_v = self.road_v
        lo_thr = max(115.0, 1.40 * road_v)
        hi_thr = max(160.0, 1.80 * road_v)

        white_lo = ((val > lo_thr) & (sat < WHITE_SATURATION_MAX)).astype(np.uint8)
        white_hi = (val > hi_thr) & (sat < WHITE_SATURATION_MAX)
        count, labels, stats, cents = cv2.connectedComponentsWithStats(
            white_lo, connectivity=8
        )
        has_hi = np.bincount(labels[white_hi], minlength=count) > 0

        dashes: list[Dash] = []
        max_area = 0.03 * width * height
        for k in range(1, count):
            bx, by, bw, bh, area = (int(v) for v in stats[k])
            cy = float(cents[k][1])
            if area < 10 or area > max_area or not has_hi[k] or cy < cam.y_min:
                continue
            if bw > 0.35 * width:
                continue

            m = max(3, int(0.7 * min(bw, bh)))
            x0, y0 = max(0, bx - m), max(0, by - m)
            x1, y1 = min(width, bx + bw + m), min(height, by + bh + m)
            blob = labels[y0:y1, x0:x1] == k
            blob_u8 = blob.astype(np.uint8)
            outer = cv2.dilate(blob_u8, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
            inner = cv2.dilate(blob_u8, np.ones((3, 3), np.uint8))
            ring = (outer > 0) & (inner == 0)
            if ring.sum() < 8:
                continue
            sub_val = val[y0:y1, x0:x1]
            blob_v = float(np.median(sub_val[blob]))
            ring_v = sub_val[ring]
            ring_med = float(np.median(ring_v))
            contrast = blob_v / max(ring_med, 1.0)
            if contrast < MIN_CONTRAST or float(np.percentile(ring_v, 85)) > 0.88 * blob_v:
                continue
            # curb stripes: white next to saturated red
            sub_bgr = work[y0:y1, x0:x1][ring].astype(np.int32)
            red = (sub_bgr[:, 2] > 1.6 * sub_bgr[:, 1]) & (sub_bgr[:, 2] > 1.4 * sub_bgr[:, 0]) & (sub_bgr[:, 2] > 90)
            if red.mean() > 0.08:
                continue

            ys, xs = np.nonzero(blob)
            gx, gz = cam.to_ground(xs + x0 + 0.5, ys + y0 + 0.5)
            mx, mz = float(gx.mean()), float(gz.mean())
            ux, uz, elong, length, thick = 0.0, 1.0, 0.0, 0.0, 0.0
            if area >= 25:
                cov = np.cov(np.vstack([gx, gz]))
                evals, evecs = np.linalg.eigh(cov)
                lam_small, lam_big = max(evals[0], 1e-9), max(evals[1], 1e-9)
                length = math.sqrt(12.0 * lam_big)
                thick = math.sqrt(12.0 * lam_small)
                elong = length / thick
                ux, uz = float(evecs[0, 1]), float(evecs[1, 1])
                if uz < 0:
                    ux, uz = -ux, -uz

            clipped = (
                by + bh >= height - 1 or bx <= 0 or bx + bw >= width
            )
            near = cy >= 0.50 * height
            if near and area >= 60:
                if length > 1.30 or thick > 0.32 or length < 0.09:
                    continue
                if elong < (1.15 if clipped else 1.7):
                    continue
            elif area > 220:
                continue

            dashes.append(
                Dash(
                    x=float(cents[k][0]), y=cy, w=bw, h=bh, area=area,
                    X=mx, Z=mz, ux=ux, uz=uz, elong=elong,
                    contrast=contrast, clipped=clipped,
                    bottom=by + bh >= height - 1,
                )
            )
        mask = (white_lo * 255) if want_mask else None
        return dashes, mask

    # ---------------------------------------------------------------- chain
    def _seed_score(self, d: Dash) -> float:
        score = -0.35 * d.Z - 0.6 * abs(d.X)
        if self.prev_path is not None:
            score -= 1.2 * _dist_to_polyline(d.X, d.Z, self.prev_path)
        score += 0.4 * min(d.contrast, 3.0) / 3.0
        if d.clipped:
            score -= 0.15
        return score

    def _grow(self, seed: Dash, dashes: list[Dash]):
        chain = [seed]
        used = {id(seed)}
        period = NOMINAL_PERIOD
        prev_dir: tuple[float, float] | None = None
        cost_total = 0.0
        while len(chain) < MAX_CHAIN:
            cur = chain[-1]
            best = None
            for cand in dashes:
                if id(cand) in used:
                    continue
                vx, vz = cand.X - cur.X, cand.Z - cur.Z
                dist = math.hypot(vx, vz)
                tol = 0.50 + 0.04 * cand.Z
                if not ((1.0 - tol) * 0.5 * period <= dist <= 2.4 * period):
                    continue
                ux, uz = vx / dist, vz / dist
                if prev_dir is None:
                    ang = _angle_between(0.0, 1.0, ux, uz)
                    if ang > math.radians(110):
                        continue
                    ang_cost = 0.35 * ang
                else:
                    ang = _angle_between(prev_dir[0], prev_dir[1], ux, uz)
                    if ang > math.radians(65):
                        continue
                    ang_cost = ang
                mis = 0.0
                for dd in (cur, cand):
                    if dd.elong >= 1.6:
                        a = math.acos(min(1.0, abs(ux * dd.ux + uz * dd.uz)))
                        if a > math.radians(55):
                            mis = None
                            break
                        mis += a
                if mis is None:
                    continue
                cost = 0.8 * abs(dist - period) / period + ang_cost + 0.5 * mis
                if best is None or cost < best[0]:
                    best = (cost, cand, ux, uz, dist)
            if best is None:
                break
            cost, nxt, ux, uz, dist = best
            chain.append(nxt)
            used.add(id(nxt))
            cost_total += cost
            period = float(np.clip(0.6 * period + 0.4 * dist, 0.7, 1.4))
            if prev_dir is None:
                prev_dir = (ux, uz)
            else:
                nx, nz = 0.6 * ux + 0.4 * prev_dir[0], 0.6 * uz + 0.4 * prev_dir[1]
                norm = math.hypot(nx, nz) or 1.0
                prev_dir = (nx / norm, nz / norm)
        return chain, cost_total

    def _build_chain(self, dashes: list[Dash], cam: GroundCamera) -> list[Dash]:
        seeds = sorted(
            (d for d in dashes if d.Z <= SEED_RANGE), key=self._seed_score, reverse=True
        )[:3]
        best_chain: list[Dash] = []
        best_value = -1e9
        for seed in seeds:
            chain, cost = self._grow(seed, dashes)
            value = 1.0 * len(chain) - 0.7 * cost + 1.0 * self._seed_score(seed)
            if value > best_value:
                best_value, best_chain = value, chain
        return best_chain

    # --------------------------------------------------------------- pursuit
    def _pursuit(self, chain: list[Dash], cam: GroundCamera):
        empty = np.zeros((0, 2))
        if not chain:
            return empty, None, 0.0, 0.0
        pts = [(d.X, d.Z) for d in chain]
        if len(pts) == 1:
            d = chain[0]
            ux, uz = (d.ux, d.uz) if d.elong >= 1.4 else (0.0, 1.0)
            if uz < 0.15 and abs(ux) < 0.15:
                ux, uz = 0.0, 1.0
            pts.append((d.X + ux * NOMINAL_PERIOD, d.Z + uz * NOMINAL_PERIOD))
        poly = np.array(pts, dtype=np.float64)

        # extend backwards toward the car so a lateral offset is seen at once
        seg = poly[1] - poly[0]
        seg_len = float(np.hypot(*seg)) or 1.0
        direction = seg / seg_len
        if direction[1] > 0.2 and poly[0, 1] > 1.6:
            back = (poly[0, 1] - 1.4) / direction[1]
            back = min(back, 1.5)
            poly = np.vstack([poly[0] - direction * back, poly])

        # pure-pursuit target: first crossing of the lookahead circle
        radius = np.hypot(poly[:, 0], poly[:, 1])
        target = tuple(poly[-1])
        if radius[0] >= LOOKAHEAD:
            target = tuple(poly[0])
        else:
            for i in range(len(poly) - 1):
                if radius[i] < LOOKAHEAD <= radius[i + 1]:
                    a, b = poly[i], poly[i + 1]
                    d = b - a
                    qa = float(d @ d)
                    qb = 2.0 * float(a @ d)
                    qc = float(a @ a) - LOOKAHEAD ** 2
                    disc = max(qb * qb - 4 * qa * qc, 0.0)
                    t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 1e-9 else 0.0
                    t = float(np.clip(t, 0.0, 1.0))
                    target = tuple(a + d * t)
                    break
        tx, tz = target
        curvature = 2.0 * tx / max(tx * tx + tz * tz, 0.25)

        # heading change along the real dashes (anticipate hairpins)
        turn = 0.0
        if len(chain) >= 3:
            v0 = (chain[1].X - chain[0].X, chain[1].Z - chain[0].Z)
            v1 = (chain[-1].X - chain[-2].X, chain[-1].Z - chain[-2].Z)
            turn = math.atan2(v1[0], v1[1]) - math.atan2(v0[0], v0[1])
            turn = (turn + math.pi) % (2 * math.pi) - math.pi
        return poly, (float(tx), float(tz)), float(curvature), float(turn)


# =============================================================================
# Controller (vision result -> steering / throttle) with lost-line handling
# =============================================================================
@dataclass
class Command:
    steering: int = CENTER
    throttle: int = THROTTLE_STOP
    state: str = "DISARMED"
    detail: str = ""


class LapController:
    def __init__(self) -> None:
        self.armed = False
        self.gain = STEER_GAIN
        self.speed_shift = 0
        self._steer = 0.0                 # filtered steering, units from CENTER
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._last_target_side = 0.0      # sign of the last target bearing
        self._last_bearing = 0.0
        self._armed_at = 0.0
        self.left_range = CENTER - STEERING_MIN
        self.right_range = STEERING_MAX - CENTER

    # -------------------------------------------------------------- arming
    def arm(self, now: float) -> None:
        self.armed = True
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._armed_at = now

    def disarm(self) -> None:
        self.armed = False
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)

    # -------------------------------------------------------------- update
    def update(self, perc: Perception | None, now: float) -> Command:
        if not self.armed:
            return Command(CENTER, THROTTLE_STOP, "DISARMED", "press A to arm")
        if perc is None:
            self._steer *= 0.5
            self._throttle = float(THROTTLE_STOP)
            return Command(CENTER, THROTTLE_STOP, "NO FRAME", "camera stalled - stopped")

        if perc.n_chain >= 1 and perc.target is not None:
            return self._track(perc, now)
        return self._lost(now)

    def _speed(self, perc: Perception) -> float:
        """0 = curve speed, 1 = straight speed."""
        k = abs(perc.curvature)
        s = (SPEED_SLOW_CURVATURE - k) / max(SPEED_SLOW_CURVATURE - SPEED_FAST_CURVATURE, 1e-6)
        s = float(np.clip(s, 0.0, 1.0))
        if abs(perc.turn_ahead) > math.radians(35):          # hairpin coming
            s = min(s, 0.0)
        elif abs(perc.turn_ahead) > math.radians(20):
            s = min(s, 0.4)
        if perc.n_chain < 2:
            s = min(s, 0.0)
        elif perc.n_chain == 2:
            s = min(s, 0.5)
        if perc.contrast < 1.9:
            s = min(s, 0.5)
        return s

    def _track(self, perc: Perception, now: float) -> Command:
        tx, tz = perc.target
        self._last_seen = now
        self._last_bearing = math.atan2(tx, max(tz, 0.1))
        if abs(self._last_bearing) > math.radians(12):
            self._last_target_side = math.copysign(1.0, self._last_bearing)

        desired = self.gain * perc.curvature
        desired = float(np.clip(desired, -self.left_range, self.right_range))
        target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
        step = float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        self._steer += step

        s = self._speed(perc)
        base = THROTTLE_CURVE + s * (THROTTLE_STRAIGHT - THROTTLE_CURVE)
        want = base + self.speed_shift
        want = max(want, THROTTLE_STOP + 6)
        if want > self._throttle:
            self._throttle = min(want, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = want
        steering = clamp(int(round(CENTER + self._steer)), STEERING_MIN, STEERING_MAX)
        throttle = clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF)
        return Command(
            steering, throttle, "TRACK",
            f"{perc.n_chain} dash{'es' if perc.n_chain != 1 else ''}  "
            f"curv {perc.curvature:+.2f}  speed {s:.2f}",
        )

    def _lost(self, now: float) -> Command:
        lost_for = now - self._last_seen
        creep = max(THROTTLE_CREEP + self.speed_shift, THROTTLE_STOP + 6)
        if lost_for <= COAST_SECONDS:
            self._throttle = min(self._throttle, creep)
            return Command(
                clamp(int(round(CENTER + self._steer)), STEERING_MIN, STEERING_MAX),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "COAST", f"line lost {lost_for:.2f}s",
            )
        if lost_for <= SEARCH_SECONDS:
            if self._last_target_side != 0.0:
                lock = self.right_range if self._last_target_side > 0 else -self.left_range
                want = SEARCH_TURN_FRACTION * lock
            else:
                want = self._steer
            self._steer += float(np.clip(want - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
            self._throttle = min(self._throttle, creep)
            return Command(
                clamp(int(round(CENTER + self._steer)), STEERING_MIN, STEERING_MAX),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "SEARCH",
                f"turning {'right' if self._last_target_side > 0 else 'left' if self._last_target_side < 0 else 'straight'} "
                f"to find the line ({lost_for:.1f}s)",
            )
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        return Command(CENTER, THROTTLE_STOP, "LOST", "line lost - stopped; will resume if it reappears")


# =============================================================================
# Safe command sender (separate thread, stops the car if updates stop)
# =============================================================================
class SafeSender:
    def __init__(self, controller: CarController | None) -> None:
        self._car = controller
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._cmd = (CENTER, THROTTLE_STOP)
        self._stamp = 0.0
        self.last_sent = (CENTER, THROTTLE_STOP)
        self.link_error = False
        self._thread = threading.Thread(target=self._loop, name="car-heartbeat", daemon=True)
        if self._car is not None:
            self._thread.start()

    def set(self, steering: int, throttle: int) -> None:
        with self._lock:
            self._cmd = (steering, throttle)
            self._stamp = time.monotonic()

    def _loop(self) -> None:
        while not self._shutdown.is_set():
            with self._lock:
                fresh = time.monotonic() - self._stamp <= COMMAND_STALE_SECONDS
                steering, throttle = self._cmd if fresh else (CENTER, THROTTLE_STOP)
            try:
                self._car.send_drive(steering, throttle)
                self.last_sent = (steering, throttle)
            except OSError:
                self.link_error = True
            self._shutdown.wait(HEARTBEAT_SECONDS)

    def close(self) -> None:
        self._shutdown.set()
        if self._car is not None:
            self._thread.join(timeout=1.0)
            try:
                self._car.stop_and_center()
            finally:
                self._car.close()


# =============================================================================
# Camera: always hand over the newest frame
# =============================================================================
class LatestFrame:
    def __init__(self, source) -> None:
        if isinstance(source, str) and source.startswith("rtsp"):
            # Low-latency decoding.  Override by setting this variable yourself
            # (for example with rtsp_transport;tcp if the picture breaks up).
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0",
            )
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self._running = True
        self.ended = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)

    def start(self) -> bool:
        if not self.cap.isOpened():
            return False
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._stamp, self._seq = frame, time.monotonic(), self._seq + 1

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None
            return self._frame, self._stamp, self._seq

    def release(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


# =============================================================================
# Drawing
# =============================================================================
SHOW = 2  # display scale over the work resolution


def draw_ground_grid(view: np.ndarray, cam: GroundCamera) -> None:
    for z in (1.5, 2.5, 3.5, 4.5, 5.5):
        xs, ys = cam.to_image(np.array([-4.0, 4.0]), np.array([z, z]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 160, 0), 1)
    for x in (-2.0, -1.0, 0.0, 1.0, 2.0):
        xs, ys = cam.to_image(np.array([x, x]), np.array([1.2, MAX_RANGE]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 160, 0), 1)


def draw_birdseye(view: np.ndarray, perc: Perception, cmd: Command) -> None:
    size = 190
    x0, y0 = view.shape[1] - size - 8, 66
    panel = np.full((size, size, 3), 24, np.uint8)
    sx = size / 8.0     # X in [-4,4]
    sz = size / 7.0     # Z in [0,7]

    def px(X, Z):
        return int(size / 2 + X * sx), int(size - Z * sz)

    for z in range(1, 7):
        cv2.line(panel, px(-4, z), (size - 1, px(0, z)[1]), (50, 50, 50), 1)
    cv2.line(panel, px(0, 0), px(0, 7), (50, 50, 50), 1)
    cv2.circle(panel, px(0, 0), int(LOOKAHEAD * sz), (70, 70, 70), 1)
    for d in perc.dashes:
        cv2.circle(panel, px(d.X, d.Z), 3, (0, 200, 255), -1)
    if len(perc.path) >= 2:
        pts = np.array([px(p[0], p[1]) for p in perc.path], np.int32)
        cv2.polylines(panel, [pts], False, (0, 255, 0), 2, cv2.LINE_AA)
    for d in perc.chain:
        cv2.circle(panel, px(d.X, d.Z), 4, (0, 255, 0), -1)
    if perc.target is not None:
        cv2.drawMarker(panel, px(*perc.target), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
    car = np.array([px(-0.35, 0.0), px(0.35, 0.0), px(0.0, 0.7)], np.int32)
    cv2.fillPoly(panel, [car], (255, 255, 255))
    view[y0:y0 + size, x0:x0 + size] = cv2.addWeighted(view[y0:y0 + size, x0:x0 + size], 0.25, panel, 0.75, 0)
    cv2.rectangle(view, (x0, y0), (x0 + size, y0 + size), (120, 120, 120), 1)


def draw_view(perc: Perception, cmd: Command, info: dict, grid: bool, show_mask: bool) -> np.ndarray:
    work = perc.work
    if show_mask and perc.white_mask is not None:
        base = cv2.cvtColor(perc.white_mask, cv2.COLOR_GRAY2BGR)
        base = cv2.addWeighted(base, 0.8, work, 0.2, 0)
    else:
        base = work
    view = cv2.resize(base, (work.shape[1] * SHOW, work.shape[0] * SHOW), interpolation=cv2.INTER_LINEAR)
    cam = perc.cam
    if grid and cam is not None:
        draw_ground_grid(view, cam)

    chain_ids = {id(d) for d in perc.chain}
    for d in perc.dashes:
        chained = id(d) in chain_ids
        colour = (0, 255, 0) if chained else (0, 200, 255)
        r = max(4, int(max(d.w, d.h) * SHOW / 2) + 2)
        cv2.circle(view, (int(d.x * SHOW), int(d.y * SHOW)), r, colour, 2 if chained else 1)
    if cam is not None and len(perc.path) >= 2:
        xs, ys = cam.to_image(perc.path[:, 0], perc.path[:, 1])
        pts = np.stack([xs * SHOW, ys * SHOW], axis=1).astype(np.int32)
        cv2.polylines(view, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
    if cam is not None and perc.target is not None:
        tx, ty = cam.to_image(perc.target[0], perc.target[1])
        cv2.drawMarker(view, (int(tx * SHOW), int(ty * SHOW)), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)
        cv2.line(view, (view.shape[1] // 2, view.shape[0] - 1), (int(tx * SHOW), int(ty * SHOW)), (0, 0, 255), 1)

    # steering bar
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 58), (20, 20, 20), -1)
    colour = {"TRACK": (0, 255, 0), "COAST": (0, 220, 255), "SEARCH": (0, 165, 255),
              "LOST": (0, 0, 255), "NO FRAME": (0, 0, 255), "DISARMED": (200, 200, 200)}.get(cmd.state, (255, 255, 255))
    cv2.putText(view, f"{cmd.state}  {cmd.detail}"[:92], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    cv2.putText(
        view,
        f"steer {cmd.steering:3d}  thr {cmd.throttle:3d}  gain {info.get('gain', 0):.0f}  "
        f"speed {info.get('shift', 0):+d}  proc {perc.proc_ms:.1f}ms  age {info.get('age_ms', 0):.0f}ms  "
        f"fps {info.get('fps', 0):.0f}",
        (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA,
    )
    bar_c = w // 2
    cv2.rectangle(view, (bar_c - 100, h - 16), (bar_c + 100, h - 6), (60, 60, 60), -1)
    off = int((cmd.steering - CENTER) / 64.0 * 100)
    cv2.rectangle(view, (bar_c, h - 16), (bar_c + off, h - 6), (0, 200, 255), -1)
    cv2.putText(view, "A arm | X stop | +/- speed | [ ] gain | G grid | M mask | R rec | Q quit",
                (8, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    draw_birdseye(view, perc, cmd)
    return view


# =============================================================================
# Main
# =============================================================================
def run(args: argparse.Namespace) -> None:
    offline = args.video is not None
    source = args.video if offline else RTSP_URL
    camera = LatestFrame(source) if not offline else None
    cap = None
    if offline:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    elif not camera.start():
        camera.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    car = None
    if not offline and not args.no_car:
        car = CarController()
        car.stop_and_center()
    sender = SafeSender(car)

    finder = DashFinder()
    controller = LapController()
    if offline:
        controller.arm(0.0)
    grid = False
    show_mask = False
    writer = None
    log_file = None
    log_writer = None
    log_path = args.log
    if log_path is None and not offline:
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join("logs", f"mat_drive_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    if log_path:
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "t", "state", "steering", "throttle", "n_dashes", "n_candidates",
            "target_x", "target_z", "curvature", "turn_ahead_deg", "contrast", "road_v", "proc_ms",
        ])
    out_path = args.out

    print("Mat lap drive ready." + ("  OFFLINE VIDEO TEST" if offline else "  Car is DISARMED."))
    if not offline:
        print("Click the video window, then A = arm, X/Space = stop, Q/Esc = quit.")
        print(f"Throttle straight/curve = {THROTTLE_STRAIGHT}/{THROTTLE_CURVE}; use +/- to change.")

    last_seq = -1
    last_frame_time = time.monotonic()
    frames = 0
    fps_t0 = time.monotonic()
    fps = 0.0
    sim_t = 0.0
    try:
        while True:
            if offline:
                ok, frame = cap.read()
                if not ok:
                    break
                sim_t += 1.0 / fps_src
                now = sim_t
                age_ms = 0.0
            else:
                got = camera.latest()
                now = time.monotonic()
                if got is None or got[2] == last_seq:
                    if now - last_frame_time > FRAME_STALL_SECONDS and controller.armed:
                        cmd = controller.update(None, now)
                        sender.set(cmd.steering, cmd.throttle)
                    key = cv2.waitKey(2) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("x"), ord("X"), ord(" ")):
                        controller.disarm()
                        sender.set(CENTER, THROTTLE_STOP)
                    continue
                frame, stamp, last_seq = got
                last_frame_time = now
                age_ms = (now - stamp) * 1000.0

            perc = finder.find(frame, want_mask=show_mask)
            cmd = controller.update(perc, now)
            sender.set(cmd.steering, cmd.throttle)

            frames += 1
            if now - fps_t0 >= 1.0 and not offline:
                fps = frames / (now - fps_t0)
                frames, fps_t0 = 0, now

            if log_writer is not None:
                tgt = perc.target or (float("nan"), float("nan"))
                log_writer.writerow([
                    f"{now:.3f}", cmd.state, cmd.steering, cmd.throttle, perc.n_chain, len(perc.dashes),
                    f"{tgt[0]:.3f}", f"{tgt[1]:.3f}", f"{perc.curvature:.4f}",
                    f"{math.degrees(perc.turn_ahead):.1f}", f"{perc.contrast:.2f}", f"{perc.road_v:.1f}",
                    f"{perc.proc_ms:.1f}",
                ])

            info = {"gain": controller.gain, "shift": controller.speed_shift, "age_ms": age_ms, "fps": fps}
            view = draw_view(perc, cmd, info, grid, show_mask)
            if out_path and writer is None:
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src if offline else 25.0,
                                         (view.shape[1], view.shape[0]))
            if writer is not None:
                writer.write(view)
            if not args.no_window:
                cv2.imshow(WINDOW_NAME, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("a"), ord("A")) and not offline:
                    controller.arm(now)
                elif key in (ord("x"), ord("X"), ord(" ")):
                    controller.disarm()
                    sender.set(CENTER, THROTTLE_STOP)
                elif key in (ord("+"), ord("=")):
                    controller.speed_shift = min(controller.speed_shift + 2, 30)
                elif key in (ord("-"), ord("_")):
                    controller.speed_shift = max(controller.speed_shift - 2, -4)
                elif key == ord("]"):
                    controller.gain *= 1.1
                elif key == ord("["):
                    controller.gain /= 1.1
                elif key in (ord("g"), ord("G")):
                    grid = not grid
                elif key in (ord("m"), ord("M")):
                    show_mask = not show_mask
                elif key in (ord("p"), ord("P")):
                    os.makedirs("assets", exist_ok=True)
                    name = os.path.join("assets", f"mat_drive_{int(time.time())}.png")
                    cv2.imwrite(name, view)
                    print("Saved", name)
                elif key in (ord("r"), ord("R")) and not offline:
                    if writer is None:
                        os.makedirs("logs", exist_ok=True)
                        out_path = os.path.join("logs", f"mat_drive_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                        print("Recording to", out_path)
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                                                 (view.shape[1], view.shape[0]))
                    else:
                        writer.release()
                        writer, out_path = None, None
                        print("Recording stopped")
    finally:
        print("Stopping and centring the car.")
        try:
            sender.close()
        finally:
            if camera is not None:
                camera.release()
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if log_file is not None:
                log_file.close()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Follow the toy-mat centre dashes.")
    p.add_argument("--video", help="run on a recorded video instead of the car (never sends commands)")
    p.add_argument("--out", help="write the annotated view to this mp4")
    p.add_argument("--log", help="write a per-frame CSV log here (live runs log to ./logs by default)")
    p.add_argument("--no-window", action="store_true", help="do not open a window (offline testing)")
    p.add_argument("--no-car", action="store_true", help="live camera but never send drive commands")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

