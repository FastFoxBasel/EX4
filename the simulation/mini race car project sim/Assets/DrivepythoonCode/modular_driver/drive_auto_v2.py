"""Auto-colour mat lap driver v2: improved corner lock-on, recovery, and recentering.

Standalone variant of ``drive_auto.py`` that leaves all existing files untouched
and keeps all speed/throttle behaviour identical to ``drive_auto.py``.

Key improvements over ``drive_auto.py``:
- Tighter straight-line lateral tolerance (``_free``) with automatic recentering
  when off-centre, on corners, or after line loss so the car never adopts the
  track edge as its target path.
- Relaxed sharp-corner dash chaining (unoriented far-dash bend limit, link turn
  and dash-axis alignment, plus fallback seed search when the previous path
  collapses to <= 2 dashes) so 90-degree corners are locked onto earlier.
- Fixed ``Recover -> Seek`` turn-commitment snapshot bug and bearing-based
  full-lock rescue in ``Seek`` so steering does not cut in half while off-track.
- Fixed ``TIGHT`` full-lock gating on straight recovery chains so tiny angle
  noise in ``turn_ahead`` or lowered steering gain cannot block full-lock
  pull-back when far off-centre.

Run directly::

    python modular_driver/drive_auto_v2.py
    python modular_driver/drive_auto_v2.py --gpu
    python modular_driver/drive_auto_v2.py --video video/20260629103348.mp4

Or as a module::

    python -m modular_driver.drive_auto_v2
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver import runner
from modular_driver.beginner_car_control import clamp
from modular_driver.camera import GroundCamera
from modular_driver.config import (
    BEND_FALL,
    BEND_FULL_CURVATURE,
    BEND_FULL_TURN_DEG,
    BEND_RISE,
    CHAIN_TURN_MAX_DEG,
    COMMIT_MIN,
    FIRST_LINK_TOL,
    FIRST_LINK_TURN_DEG,
    FLEX_DIST_MAX,
    FLEX_DIST_MIN,
    GAIN_STRAIGHT_FACTOR,
    GAIN_TURN_FACTOR,
    HUG_START_DEG,
    JOIN_AHEAD,
    LINK_TOL,
    LOOKAHEAD,
    P,
    PREV_PATH_GATE,
    SEED_RANGE,
    SHAPE_RANGE,
    STEER_SLEW_PER_FRAME,
    STEER_SMOOTHING,
    THROTTLE_RAMP_PER_FRAME,
    THROTTLE_STOP,
    THROTTLE_STRAIGHT,
    TIGHT_BEND,
    TIGHT_MIN_CURV,
    TURN_HINT_WEIGHT,
    TURN_MEMORY_RATE,
    ZIGZAG_DEG,
)
from modular_driver.controller import LapController
from modular_driver.geometry import (
    dist_to_polyline,
    nearest_arclength,
    offset_polyline,
    point_along,
    signed_angle,
)
from modular_driver.models import Command, Dash, Perception
from modular_driver.perception_auto import AdaptiveDashFinder
from modular_driver.runner import DriverVariant

# =============================================================================
# V2 perception & steering-recovery tuning (no speed/throttle constants changed)
# =============================================================================
# Straight-road lateral tolerance: tiny deadband near centre, active recentering
# whenever off-centre or approaching a corner.
V2_STRAIGHT_TOLERANCE = 0.15 * P    # max lane float on straights (was 0.90P)
V2_RECENTER_THRESHOLD = 0.35 * P    # beyond this lateral offset, aim at 0.0
V2_STRAIGHT_FOLLOW = 0.18           # gentle straight float tracking near centre
V2_FREE_RESET_RATE = 0.45           # rapid decay back to centre when off-centre/turning

# Sharp-corner chaining: let the beam search follow 90-degree bends earlier.
V2_LINK_MAX_DEG = 60.0              # max link-to-link turn angle (was 45 deg)
V2_FIRST_LINK_MAX_DEG = 85.0        # max first-link angle against turn_hint (was 65 deg)
V2_DASH_AXIS_MAX_DEG = 48.0         # dash axis vs link vector tolerance (was 35 deg)
V2_UNORIENTED_MAX_DEG = 55.0        # max bend for unoriented far dashes (was 20 deg)
V2_UNORIENTED_FIRST_DEG = 35.0      # first-link bend cap when a dash is unoriented
V2_FALLBACK_MIN_CHAIN = 4           # min chain length to override a <=2-dash prev_path stub

# Recovery & TIGHT full-lock steering robustness (especially at lowered gain).
V2_STRAIGHT_TURN_IGNORE_DEG = 10.0  # treat |turn_ahead| < 10 deg as straight for TIGHT
V2_OFF_CENTER_TIGHT_X = 1.1 * P     # lateral target offset that permits TIGHT rescue
V2_SEEK_FULL_LOCK_DEG = 30.0        # bearing threshold in Seek to apply full lock


class AdaptiveDashFinderV2(AdaptiveDashFinder):
    """Auto-color dash finder with early sharp-corner chaining and safe recentering."""

    def _links(self, st: dict, dashes: list[Dash]) -> list[tuple]:
        """Every valid next dash for partial chain `st`, allowing sharp 90-deg bends."""
        cur = st["chain"][-1]
        period, prev_dir = st["period"], st["prev_dir"]
        link_max = math.radians(V2_LINK_MAX_DEG)
        out = []
        for cand in dashes:
            if id(cand) in st["used"]:
                continue
            vx, vz = cand.X - cur.X, cand.Z - cur.Z
            dist = math.hypot(vx, vz)
            if dist < 1e-6:
                continue
            if self.flex_dashes:
                if dist < FLEX_DIST_MIN * P or dist > FLEX_DIST_MAX * P:
                    continue
                n = max(1, min(4, int(round(dist / P))))
                step_scale = max(1.0, dist / P)
            else:
                n = max(1, int(round(dist / period)))
                if n > 2:
                    continue
                coarse = 1.0 + 0.15 * max(cand.Z / P - 2.0, 0.0)
                tol = LINK_TOL if prev_dir is not None else FIRST_LINK_TOL
                if abs(dist - n * period) > tol * period * coarse:
                    continue
                step_scale = float(n)
            ux, uz = vx / dist, vz / dist
            if prev_dir is None:
                bend = signed_angle(0.0, 1.0, ux, uz)
                first_max = (
                    FIRST_LINK_TURN_DEG
                    if bend * self.turn_hint > 0
                    else V2_FIRST_LINK_MAX_DEG
                )
                if abs(bend) > math.radians(first_max):
                    continue
                turn = 0.0
                ang_cost = 0.35 * abs(bend)
            else:
                turn = signed_angle(prev_dir[0], prev_dir[1], ux, uz)
                bend = turn
                if abs(turn) > link_max * step_scale:
                    continue
                if abs(st["total_turn"] + turn) > math.radians(CHAIN_TURN_MAX_DEG):
                    continue
                if (
                    st["prev_turn"] * turn < 0
                    and min(abs(st["prev_turn"]), abs(turn)) > math.radians(ZIGZAG_DEG)
                ):
                    continue
                ang_cost = abs(turn) / step_scale
            mis = 0.0
            ok = True
            for dd in (cur, cand):
                if dd.oriented:
                    axis_lim = (
                        V2_DASH_AXIS_MAX_DEG
                        if (cur.Z > SHAPE_RANGE or cand.Z > SHAPE_RANGE or abs(bend) > math.radians(20.0))
                        else 38.0
                    )
                    ang = math.acos(min(1.0, abs(ux * dd.ux + uz * dd.uz)))
                    if ang > math.radians(axis_lim):
                        ok = False
                        break
                    mis += ang
                else:
                    unoriented_max = (
                        min(70.0, V2_UNORIENTED_MAX_DEG * step_scale)
                        if prev_dir is not None
                        else V2_UNORIENTED_FIRST_DEG
                    )
                    if abs(bend) > math.radians(unoriented_max):
                        ok = False
                        break
            if not ok:
                continue
            key = (id(cur), id(cand), n)
            if key not in self._gap_cache:
                self._gap_cache[key] = self._gap_is_road(cur, cand, n)
            if not self._gap_cache[key]:
                continue
            if self.flex_dashes:
                dist_cost = 0.15 * (dist / P)
            else:
                dist_cost = 0.8 * abs(dist - n * period) / period + 0.4 * (n - 1)
            cost = dist_cost + ang_cost + 0.5 * mis
            out.append((cost, cand, ux, uz, dist, n, turn))
        out.sort(key=lambda o: o[0])
        return out

    def _score_chain(self, seed: Dash, chain: list[Dash], cost: float) -> float:
        value = 1.0 * len(chain) - 0.7 * cost + 1.0 * self._seed_score(seed)
        if self.turn_hint and len(chain) >= 2:
            dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
            lead = dx / (math.hypot(dx, dz) or 1.0)
            # Keep turn_hint as a tie-breaker so it cannot suppress a much longer real corner chain.
            hint_w = TURN_HINT_WEIGHT if len(chain) <= 3 else 0.5 * TURN_HINT_WEIGHT
            value += hint_w * lead * self.turn_hint
        return value

    def _build_chain(self, dashes: list[Dash], cam: GroundCamera) -> list[Dash]:
        self._gap_cache = {}
        all_seeds = [d for d in dashes if d.Z <= SEED_RANGE and d.oriented and d.reachable]
        seeds = all_seeds
        gated = False
        if self.prev_path is not None:
            gate = PREV_PATH_GATE + 0.25 * P * self._prev_path_age
            near_prev = [
                d for d in all_seeds if dist_to_polyline(d.X, d.Z, self.prev_path) <= gate
            ]
            if near_prev or self._prev_path_age <= 2:
                seeds = near_prev
                gated = True

        top_seeds = sorted(seeds, key=self._seed_score, reverse=True)[:6]
        best_chain: list[Dash] = []
        best_value = -1e9
        for seed in top_seeds:
            chain, cost = self._grow(seed, dashes)
            value = self._score_chain(seed, chain, cost)
            if value > best_value:
                best_value, best_chain = value, chain

        # If prev_path gating collapsed to a <=2-dash stub (e.g. sharp corner entry),
        # check remaining reachable seeds in case a clean long corner chain is visible.
        if gated and len(best_chain) <= 2:
            tried = {id(s) for s in top_seeds}
            alt_seeds = sorted(
                (d for d in all_seeds if id(d) not in tried),
                key=self._seed_score,
                reverse=True,
            )[:6]
            for seed in alt_seeds:
                chain, cost = self._grow(seed, dashes)
                if len(chain) >= max(V2_FALLBACK_MIN_CHAIN, len(best_chain) + 2):
                    value = self._score_chain(seed, chain, cost)
                    if value > best_value:
                        best_value, best_chain = value, chain

        if len(best_chain) == 1:
            d = best_chain[0]
            if self.prev_path is None or dist_to_polyline(d.X, d.Z, self.prev_path) > 0.6 * P:
                return []
        return best_chain

    def _pursuit(self, chain: list[Dash], cam: GroundCamera):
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
            # Never carry stale straight-lane drift across a line loss.
            self._free = 0.0
            return empty, None, 0.0, 0.0
        if len(chain) < 2:
            self._free = 0.0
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

        # Tight straight-line float near centre; actively recenter when off-centre or turning.
        if self._hug_phase == "" and len(chain) >= 2 and abs(turn) < math.radians(HUG_START_DEG):
            zs = np.array([d.Z for d in chain])
            xs = np.array([d.X for d in chain])
            _, at_car = np.polyfit(zs, xs, 1)
            if abs(at_car) > V2_RECENTER_THRESHOLD:
                self._free += V2_FREE_RESET_RATE * (0.0 - self._free)
            else:
                want = float(np.clip(-at_car, -V2_STRAIGHT_TOLERANCE, V2_STRAIGHT_TOLERANCE))
                self._free += V2_STRAIGHT_FOLLOW * (want - self._free)
        else:
            self._free += V2_FREE_RESET_RATE * (0.0 - self._free)

        offset = self._hug + self._free
        if abs(offset) > 1e-3:
            poly = offset_polyline(poly, offset)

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
                    disc = max(qb * qb - 4 * qa * qc, 0.0)
                    t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 1e-9 else 0.0
                    t = float(np.clip(t, 0.0, 1.0))
                    target = tuple(a + d * t)
                    break
        tx, tz = target
        curvature = 2.0 * tx / max(tx * tx + tz * tz, (0.5 * P) ** 2)
        self._path_blocked = self._arc_blocked(tx, tz, curvature)
        return poly, (float(tx), float(tz)), float(curvature), float(turn)


class LapControllerV2(LapController):
    """LapController subclass with robust off-centre/recovery steering and identical speed logic."""

    def _recover(self, perc: Perception, now: float) -> Command | None:
        cmd = super()._recover(perc, now)
        if cmd is not None and abs(self._turn_memory) >= COMMIT_MIN:
            # Refresh _memory_at_loss so subsequent Search/Seek honours the confirmed
            # recovery direction instead of keeping a stale pre-corner snapshot.
            self._memory_at_loss = self._turn_memory
        return cmd

    def _seek(self, perc: Perception, now: float) -> Command | None:
        direction = self._seek_direction(now)
        cmd = super()._seek(perc, now)
        if (
            cmd is not None
            and direction == 0.0
            and abs(self._aim_bearing) >= math.radians(V2_SEEK_FULL_LOCK_DEG)
        ):
            # When the only visible dash is far sideways, pure-pursuit curvature shrinks
            # as 1/r; command full lock toward it without altering throttle/speed logic.
            lock = self.right_range if self._aim_bearing > 0 else -self.left_range
            self._steer = float(lock)
            frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
            self._turn_memory += TURN_MEMORY_RATE * (frac - self._turn_memory)
            return Command(self.steer_byte(), cmd.throttle, cmd.state, cmd.detail)
        return cmd

    def _track(self, perc: Perception, now: float) -> Command:
        tx, tz = perc.target
        self._last_seen = now
        self._last_bearing = math.atan2(tx, max(tz, 0.1))
        self._aim_bearing = self._last_bearing
        if abs(self._last_bearing) > math.radians(12):
            self._last_target_side = math.copysign(1.0, self._last_bearing)

        bend_turn = abs(perc.turn_ahead) / math.radians(BEND_FULL_TURN_DEG)
        bend_curv = abs(perc.curvature) / BEND_FULL_CURVATURE
        bend = float(np.clip(max(bend_turn, bend_curv), 0.0, 1.0))
        rate = BEND_RISE if bend > self._bend else BEND_FALL
        self._bend += rate * (bend - self._bend)
        self.gain_factor = GAIN_STRAIGHT_FACTOR + self._bend * (GAIN_TURN_FACTOR - GAIN_STRAIGHT_FACTOR)

        desired = self.gain * self.gain_factor * perc.curvature
        # Ignore tiny angle noise (<10 deg) on straight chains so TIGHT full-lock
        # still engages during high-offset straight recovery even at lowered gain.
        same_way = (
            abs(perc.turn_ahead) < math.radians(V2_STRAIGHT_TURN_IGNORE_DEG)
            or perc.turn_ahead * perc.curvature > 0
        )
        far_off_center = abs(tx) >= V2_OFF_CENTER_TIGHT_X and abs(perc.curvature) >= TIGHT_MIN_CURV
        self.tight = (
            (self._bend >= TIGHT_BEND and abs(perc.curvature) >= TIGHT_MIN_CURV and same_way)
            or (far_off_center and same_way)
        )
        if self.tight:
            desired = self.right_range if perc.curvature > 0 else -self.left_range
        desired = float(np.clip(desired, -self.left_range, self.right_range))
        target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
        step = float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        self._steer += step

        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        if abs(frac) >= COMMIT_MIN or abs(perc.lead) < 0.3:
            sample = frac
        else:
            sample = float(np.clip(perc.lead, -1.0, 1.0))
        if not self._joining:
            self._turn_memory += TURN_MEMORY_RATE * (sample - self._turn_memory)

        # Speed & throttle logic kept 100% identical to LapController._track.
        s = self._speed(perc)
        straight_drive = (THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift
        frac = self._turn_fraction()
        turn_speed_factor = frac + (1.0 - frac) * s
        want = THROTTLE_STOP + straight_drive * turn_speed_factor
        want = max(want, THROTTLE_STOP + 6) + self._turn_boost()
        if want > self._throttle:
            self._throttle = min(want, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = want
        steering = self.steer_byte()
        throttle = clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF)
        return Command(
            steering,
            throttle,
            "TRACK",
            f"{perc.n_chain} dash{'es' if perc.n_chain != 1 else ''}  "
            f"curv {perc.curvature:+.2f}  gain x{self.gain_factor:.2f}{' TIGHT' if self.tight else ''}  "
            f"line {perc.hug_phase or '-'} {'L' if perc.hug_offset < 0 else 'R'}{abs(perc.hug_offset) / P:.1f}P  "
            f"speed {s:.2f}",
        )


AUTO_V2_VARIANT = DriverVariant(
    finder_factory=AdaptiveDashFinderV2,
    window_name="Mat lap drive (auto-color v2)",
    minimap_window_name="Minimap - Auto Color v2",
    mode_label="Auto v2: Scanning...",
    show_paint_feedback=False,
    cli_description="Auto-detect mat road & dash colours (v2: early corner lock-on & recentering).",
    auto_color=True,
    default_gain=224.0,
    default_turn_boost=4.0,
    default_speed_shift=4,
    default_trim=0,
    default_line_mode="off",
    default_backup_enabled=True,
    default_backup_speed=3,
    default_steady_speed=True,
    default_flex_dashes=False,
    extra_top_view=0.00,
)


def main() -> None:
    """Launch ``AUTO_V2_VARIANT`` wired to ``LapControllerV2`` without editing shared modules."""
    orig_controller = runner.LapController
    runner.LapController = LapControllerV2
    try:
        runner.main(AUTO_V2_VARIANT)
    finally:
        runner.LapController = orig_controller


if __name__ == "__main__":
    main()
