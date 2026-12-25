"""Local rolling 2D dash memory for blind-turn bridging and corridor gating.

Maintains a short-term body-frame map of recently observed road dashes without
requiring wheel encoders or an IMU:
- Propagates stored dash positions ``(X, Z)`` across frames using bicycle-model
  motion prediction from commanded ``(throttle, steer_norm, dt)``.
- Online-calibrates forward speed and yaw-rate scales gently from consecutive
  ``TRACK`` frames when live dashes are visible.
- Supplies a pure-pursuit "ghost path" during brief blind corner gaps (e.g.
  when dashes temporarily roll off the bottom of the camera) and provides a
  corridor distance check so ``SEEK`` ignores stray dashes from other lanes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import (
    JOIN_AHEAD,
    LOOKAHEAD,
    MAP_MEMORY_ASSIST_TTL,
    MAP_MEMORY_CORRIDOR,
    MAP_MEMORY_MAX_POINTS,
    MAP_MEMORY_MERGE_DIST,
    MAP_MEMORY_SPEED_PER_TICK,
    MAP_MEMORY_TTL,
    MAP_MEMORY_YAW_RATE,
    P,
    THROTTLE_STOP,
)
from .geometry import dist_to_polyline, nearest_arclength, point_along
from .models import Dash, Perception


@dataclass
class MemoryDash:
    """Single remembered dash point in the car's current ground frame."""

    X: float
    Z: float
    ux: float = 0.0
    uz: float = 1.0
    oriented: bool = False
    age: float = 0.0
    hits: int = 1


@dataclass
class GhostPursuit:
    """Pure-pursuit guidance derived from remembered dashes while live vision is blind."""

    path: np.ndarray                 # (N, 2) ground polyline
    target: tuple[float, float]      # pure-pursuit target (X, Z)
    curvature: float                 # signed curvature (+ right)
    turn_ahead: float                # heading change along remembered path, rad
    lead: float                      # sideways direction (+1 R .. -1 L)
    n_points: int                    # number of remembered points used
    min_age: float                   # freshest point age in seconds


class LocalDashMemory:
    """Motion-compensated rolling map of recently seen centre dashes."""

    def __init__(self) -> None:
        self.points: list[MemoryDash] = []
        self._last_time: float | None = None
        self._prev_live_chain: np.ndarray | None = None
        self._prev_live_time: float | None = None
        # Self-calibrated open-loop motion scales (camera-heights/s per throttle tick, rad/s at full lock)
        self.speed_per_tick: float = float(MAP_MEMORY_SPEED_PER_TICK)
        self.yaw_rate_max: float = float(MAP_MEMORY_YAW_RATE)

    def reset(self) -> None:
        """Clear all remembered dashes and motion history."""
        self.points.clear()
        self._last_time = None
        self._prev_live_chain = None
        self._prev_live_time = None

    @property
    def count(self) -> int:
        return len(self.points)

    def freshest_age(self) -> float:
        if not self.points:
            return float("inf")
        return min(pt.age for pt in self.points)

    # -------------------------------------------------------- motion update
    def predict(self, throttle: int, steer_norm: float, now: float) -> None:
        """Transform remembered points into the car's updated body frame."""
        if self._last_time is None:
            self._last_time = now
            return
        dt = float(np.clip(now - self._last_time, 0.0, 0.25))
        self._last_time = now
        if dt <= 1e-6 or not self.points:
            return

        thr_delta = int(throttle) - int(THROTTLE_STOP)
        # Deadband for tiny throttle values near stop
        if abs(thr_delta) < 4:
            ds = 0.0
            dtheta = 0.0
        else:
            ds = float(thr_delta) * self.speed_per_tick * dt
            # Turning only occurs while moving; reversing flips yaw sign relative to steering
            move_scale = float(np.clip(abs(thr_delta) / 16.0, 0.35, 1.5))
            dtheta = math.copysign(1.0, ds) * float(np.clip(steer_norm, -1.0, 1.0)) * self.yaw_rate_max * move_scale * dt

        c = math.cos(dtheta)
        s = math.sin(dtheta)
        kept: list[MemoryDash] = []
        max_r = 7.0 * P
        for pt in self.points:
            pt.age += dt
            if pt.age > MAP_MEMORY_TTL:
                continue
            z_shift = pt.Z - ds
            nx = pt.X * c - z_shift * s
            nz = pt.X * s + z_shift * c
            if nz < -0.6 * P or math.hypot(nx, nz) > max_r:
                continue
            nux = pt.ux * c - pt.uz * s
            nuz = pt.ux * s + pt.uz * c
            if nuz < 0.0:
                nux, nuz = -nux, -nuz
            pt.X, pt.Z = nx, nz
            pt.ux, pt.uz = nux, nuz
            kept.append(pt)
        self.points = kept

    # ------------------------------------------------------ live observation
    def observe(
        self,
        perc: Perception,
        now: float,
        *,
        throttle: int = THROTTLE_STOP,
        steer_norm: float = 0.0,
    ) -> None:
        """Fuse a confirmed live dash chain into the rolling local map."""
        if perc.n_chain < 2:
            self._prev_live_chain = None
            self._prev_live_time = None
            return

        cur_arr = np.array([[d.X, d.Z] for d in perc.chain], dtype=np.float64)
        self._calibrate_motion(cur_arr, now, throttle, steer_norm)
        self._prev_live_chain = cur_arr
        self._prev_live_time = now

        merge_r = MAP_MEMORY_MERGE_DIST
        for d in perc.chain:
            best_idx = -1
            best_dist = merge_r
            for idx, pt in enumerate(self.points):
                dist = math.hypot(d.X - pt.X, d.Z - pt.Z)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx >= 0:
                pt = self.points[best_idx]
                pt.X = 0.75 * d.X + 0.25 * pt.X
                pt.Z = 0.75 * d.Z + 0.25 * pt.Z
                if d.oriented:
                    pt.ux, pt.uz, pt.oriented = d.ux, d.uz, True
                pt.age = 0.0
                pt.hits = min(pt.hits + 1, 50)
            else:
                self.points.append(
                    MemoryDash(
                        X=float(d.X),
                        Z=float(d.Z),
                        ux=float(d.ux),
                        uz=float(d.uz),
                        oriented=bool(d.oriented),
                        age=0.0,
                        hits=1,
                    )
                )

        if len(self.points) > MAP_MEMORY_MAX_POINTS:
            self.points.sort(key=lambda pt: (pt.age, math.hypot(pt.X, pt.Z)))
            self.points = self.points[:MAP_MEMORY_MAX_POINTS]

    def _calibrate_motion(
        self,
        cur_arr: np.ndarray,
        now: float,
        throttle: int,
        steer_norm: float,
    ) -> None:
        """Gently adapt open-loop speed scale from straight-line dash progression."""
        if self._prev_live_chain is None or self._prev_live_time is None:
            return
        dt = now - self._prev_live_time
        thr_delta = int(throttle) - int(THROTTLE_STOP)
        if not (0.015 <= dt <= 0.12) or thr_delta < 8 or abs(steer_norm) > 0.25:
            return
        if len(cur_arr) < 3 or len(self._prev_live_chain) < 3:
            return
        # Match nearest forward-shifted dashes on roughly straight segments
        dz_samples: list[float] = []
        for x0, z0 in self._prev_live_chain:
            dists = np.hypot(cur_arr[:, 0] - x0, cur_arr[:, 1] - z0)
            j = int(np.argmin(dists))
            if dists[j] < 0.45 * P:
                dz = float(z0 - cur_arr[j, 1])
                if 0.0 <= dz <= 0.45 * P:
                    dz_samples.append(dz)
        if len(dz_samples) >= 2:
            v_meas = float(np.median(dz_samples)) / dt
            tick_est = v_meas / float(thr_delta)
            if 0.08 <= tick_est <= 0.70:
                self.speed_per_tick = 0.92 * self.speed_per_tick + 0.08 * tick_est

    # -------------------------------------------------------- path ordering
    def ordered_polyline(
        self,
        *,
        max_age: float = MAP_MEMORY_TTL,
        min_z: float = -0.2 * P,
    ) -> np.ndarray:
        """Order remembered dashes into a continuous nearest-neighbour polyline."""
        cands = [pt for pt in self.points if pt.age <= max_age and pt.Z >= min_z]
        if len(cands) < 2:
            return np.zeros((0, 2), dtype=np.float64)

        # Start from the candidate closest to the car (preferring points in front)
        start = min(cands, key=lambda pt: math.hypot(pt.X, max(pt.Z, 0.0)) + (0.5 * P if pt.Z < 0 else 0.0))
        ordered = [start]
        remaining = [pt for pt in cands if pt is not start]
        max_step = 2.4 * P
        while remaining and len(ordered) < 12:
            cur = ordered[-1]
            # Pick nearest remaining dash that moves away along the road without backtracking
            best = None
            best_score = float("inf")
            prev = ordered[-2] if len(ordered) >= 2 else None
            for pt in remaining:
                dx, dz = pt.X - cur.X, pt.Z - cur.Z
                dist = math.hypot(dx, dz)
                if dist < 0.25 * P or dist > max_step:
                    continue
                if prev is not None:
                    px, pz = cur.X - prev.X, cur.Z - prev.Z
                    plen = math.hypot(px, pz) or 1.0
                    # Reject sharp >105 deg reversals
                    if (dx * px + dz * pz) / (dist * plen) < -0.25:
                        continue
                score = dist + 0.35 * pt.age * P
                if score < best_score:
                    best_score = score
                    best = pt
            if best is None:
                break
            ordered.append(best)
            remaining.remove(best)

        if len(ordered) < 2:
            return np.zeros((0, 2), dtype=np.float64)
        return np.array([[pt.X, pt.Z] for pt in ordered], dtype=np.float64)

    # ---------------------------------------------------- guidance & gating
    def build_ghost_pursuit(self) -> GhostPursuit | None:
        """Build a pure-pursuit target from fresh remembered dashes when live vision is blind."""
        fresh = [pt for pt in self.points if pt.age <= MAP_MEMORY_ASSIST_TTL and pt.Z >= 0.1 * P]
        if len(fresh) < 2:
            return None
        poly = self.ordered_polyline(max_age=MAP_MEMORY_ASSIST_TTL, min_z=0.1 * P)
        if len(poly) < 2:
            return None
        # Require at least one remembered dash reasonably close ahead
        if float(np.min(np.hypot(poly[:, 0], poly[:, 1]))) > 3.5 * P:
            return None

        radius = np.hypot(poly[:, 0], poly[:, 1])
        target = tuple(poly[-1])
        if radius[0] >= LOOKAHEAD:
            target = point_along(poly, nearest_arclength(poly) + JOIN_AHEAD)
        else:
            for i in range(len(poly) - 1):
                if radius[i] < LOOKAHEAD <= radius[i + 1]:
                    a, b = poly[i], poly[i + 1]
                    d = b - a
                    qa = float(d @ d)
                    qb = 2.0 * float(a @ d)
                    qc = float(a @ a) - LOOKAHEAD ** 2
                    disc = max(qb * qb - 4.0 * qa * qc, 0.0)
                    t = (-qb + math.sqrt(disc)) / (2.0 * qa) if qa > 1e-9 else 0.0
                    t = float(np.clip(t, 0.0, 1.0))
                    target = tuple(a + d * t)
                    break

        tx, tz = float(target[0]), float(target[1])
        curvature = 2.0 * tx / max(tx * tx + tz * tz, (0.5 * P) ** 2)
        dx, dz = float(poly[-1, 0] - poly[0, 0]), float(poly[-1, 1] - poly[0, 1])
        lead = dx / (math.hypot(dx, dz) or 1.0)
        turn = 0.0
        if len(poly) >= 3:
            v0 = poly[1] - poly[0]
            v1 = poly[-1] - poly[-2]
            turn = math.atan2(float(v1[0]), float(v1[1])) - math.atan2(float(v0[0]), float(v0[1]))
            turn = (turn + math.pi) % (2.0 * math.pi) - math.pi

        return GhostPursuit(
            path=poly,
            target=(tx, tz),
            curvature=float(curvature),
            turn_ahead=float(turn),
            lead=float(lead),
            n_points=len(poly),
            min_age=min(pt.age for pt in fresh),
        )

    def distance_to_memory(self, x: float, z: float, *, max_age: float = 1.8) -> float | None:
        """Distance from ground point (x, z) to the remembered dash corridor, or None if empty."""
        poly = self.ordered_polyline(max_age=max_age, min_z=-0.4 * P)
        if len(poly) >= 2:
            return float(dist_to_polyline(x, z, poly))
        cands = [pt for pt in self.points if pt.age <= max_age]
        if not cands:
            return None
        return min(math.hypot(x - pt.X, z - pt.Z) for pt in cands)

    def filter_seek_candidates(self, options: list[Dash]) -> list[Dash]:
        """Prefer SEEK dashes that lie inside the remembered road corridor (rejecting other-lane blobs)."""
        if not options or not self.points:
            return options
        in_corridor: list[Dash] = []
        for q in options:
            dist = self.distance_to_memory(q.X, q.Z)
            if dist is not None and dist <= MAP_MEMORY_CORRIDOR:
                in_corridor.append(q)
        return in_corridor if in_corridor else options

    def snapshot(self) -> tuple[list[tuple[float, float, float]], np.ndarray]:
        """Return lightweight visualization data: [(X, Z, age_frac), ...] and ordered polyline."""
        pts = [
            (pt.X, pt.Z, float(np.clip(pt.age / max(MAP_MEMORY_TTL, 1e-3), 0.0, 1.0)))
            for pt in self.points
        ]
        poly = self.ordered_polyline(max_age=MAP_MEMORY_TTL, min_z=-0.3 * P)
        return pts, poly
