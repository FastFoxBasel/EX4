"""Shared driving controller: vision Perception -> steering & throttle Command.

Handles normal path tracking (TRACK), sideways-dash corner recovery (RECOVER),
single-dash re-acquisition (SEEK), coasting/searching (COAST, SEARCH, LOST),
turn commitment, and automatic three-point backup manoeuvres (BACKUP).
"""
from __future__ import annotations

import math

import numpy as np

from .config import (
    AUTO_SPEED,
    AUTO_SPEED_CURVE_CURV,
    AUTO_SPEED_END_Z,
    AUTO_SPEED_FALL,
    AUTO_SPEED_MAX_SHIFT,
    AUTO_SPEED_MIN_SHIFT,
    AUTO_SPEED_OPEN_Z,
    AUTO_SPEED_RISE,
    AUTO_SPEED_SHIFT_CEIL,
    AUTO_SPEED_SHIFT_FLOOR,
    AUTO_SPEED_STRAIGHT_CURV,
    AUTO_SPEED_TURN_HIGH_DEG,
    AUTO_SPEED_TURN_LOW_DEG,
    BACKUP_AFTER_SECONDS,
    BACKUP_COOLDOWN_SECONDS,
    BACKUP_DOUBLE_TAP,
    BACKUP_ENABLED,
    BACKUP_MAX_REPEATS,
    BACKUP_REVERSE_SECONDS,
    BACKUP_SETTLE_SECONDS,
    BACKUP_SPEED_LEVEL,
    BACKUP_SPEED_STEP,
    BACKUP_STOP_SECONDS,
    BEND_FALL,
    BEND_FULL_CURVATURE,
    BEND_FULL_TURN_DEG,
    BEND_RISE,
    CENTER,
    COAST_SECONDS,
    COMMIT_AFTER_SECONDS,
    COMMIT_COUNTER_CURV,
    COMMIT_COUNTER_CURV_DASH,
    COMMIT_MAX_SECONDS,
    COMMIT_MIN,
    COMMIT_OVERRIDE_CHAIN,
    COMMIT_RELEASE_FRAMES,
    DEFAULT_SPEED_SHIFT,
    DEFAULT_TRIM,
    GAIN_MAX,
    GAIN_STRAIGHT_FACTOR,
    GAIN_TURN_FACTOR,
    LEAD_MIN_DASH,
    LEAD_TOLERANCE,
    MAP_MEMORY,
    MAP_MEMORY_CORRIDOR,
    P,
    RECOVER_CORRIDOR,
    RECOVER_DEADBAND,
    RECOVER_LOCK_FRACTION,
    RECOVER_RANGE,
    RECOVER_SIDEWAYS_DEG,
    SEARCH_SECONDS,
    SEEK_AHEAD_BAND,
    SHORT_CHAIN,
    SPEED_FAST_CURVATURE,
    SPEED_SLOW_CURVATURE,
    STEADY_SPEED,
    STEER_DAMP_ALPHA,
    STEER_DAMP_GAIN,
    STEER_DAMP_MAX_RATE,
    STEER_GAIN,
    STEER_LOCK_TICKS,
    STEER_OVERRIDE,
    STEER_OVERRIDE_TICKS,
    STEER_SLEW_PER_FRAME,
    STEER_SMOOTHING,
    STRAIGHT_CLEAR_SIDE_FRAMES,
    THROTTLE_RAMP_PER_FRAME,
    THROTTLE_STOP,
    THROTTLE_STRAIGHT,
    TIGHT_BEND,
    TIGHT_MIN_CURV,
    TIGHT_STRAIGHT_EMERGENCY_CURV,
    TIGHT_STRAIGHT_IGNORE_DEG,
    TIGHT_STRAIGHT_SUPPRESS_DEG,
    TURN_BOOST,
    TURN_CONTRA_DAMP,
    TURN_CONTRA_FULL_DEG,
    TURN_CONTRA_MAX_Z,
    TURN_CONTRA_START_DEG,
    TURN_MEMORY_MIN,
    TURN_MEMORY_RATE,
    TURN_MEMORY_STRAIGHT_RATE,
    TURN_SPEED_FRACTION,
    TURN_TRIM_FULL,
    TURN_TRIM_MIN,
    TURN_TRIM_TICKS,
)
from .map_memory import GhostPursuit, LocalDashMemory
from .models import Command, Dash, Perception
from .beginner_car_control import clamp


class LapController:
    """State-machine steering and throttle controller shared by both mat variants."""

    def __init__(self) -> None:
        self.armed = False
        self.gain = STEER_GAIN
        self.manual_trim = DEFAULT_TRIM
        self.speed_shift = DEFAULT_SPEED_SHIFT
        self.steady_speed = STEADY_SPEED
        self._auto_speed = False
        self.auto_speed = AUTO_SPEED
        self.auto_speed_min = AUTO_SPEED_MIN_SHIFT
        self.auto_speed_max = AUTO_SPEED_MAX_SHIFT
        self.auto_speed_level = 0.0
        self.map_memory_enabled = MAP_MEMORY
        self.map_memory = LocalDashMemory()
        self._last_cmd_throttle = int(THROTTLE_STOP)
        self._last_cmd_steer_norm = 0.0
        self.turn_boost = float(TURN_BOOST)
        self._joining = False
        self.backup_enabled = BACKUP_ENABLED
        self.backup_speed = BACKUP_SPEED_LEVEL
        self._backup: dict | None = None
        self._backup_count = 0
        self._backup_end = -1e9
        self._lock_since: float | None = None
        self._lock_dir = 0.0
        self._search_since: float | None = None
        self._aim_bearing = 0.0
        self._steer = 0.0
        self._bend = 0.0
        self.gain_factor = GAIN_STRAIGHT_FACTOR
        self.tight = False
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._last_target_side = 0.0
        self._turn_memory = 0.0
        self._commit_dir = 0.0
        self._commit_since = 0.0
        self._commit_ok = 0
        self._lost_since: float | None = None
        self._memory_at_loss = 0.0
        self._last_bearing = 0.0
        self._armed_at = 0.0
        self.steer_override = STEER_OVERRIDE
        self.turn_trim = 0.0
        self._prev_curv: float | None = None
        self._prev_track_t: float | None = None
        self._dcurv: float = 0.0
        self._straight_frames: int = 0

    def _reset_deriv(self) -> None:
        self._prev_curv = None
        self._prev_track_t = None
        self._dcurv = 0.0
        self._straight_frames = 0

    # ------------------------------------------------------------ steering
    def _lock(self) -> float:
        return float(STEER_OVERRIDE_TICKS if self.steer_override else STEER_LOCK_TICKS)

    @property
    def left_range(self) -> float:
        return min(self._lock(), float(CENTER + self.manual_trim))

    @property
    def right_range(self) -> float:
        return min(self._lock(), float(0xFF - (CENTER + self.manual_trim)))

    def steer_byte(self) -> int:
        """Steering byte for the current filtered steering, trim included."""
        straight = CENTER + self.manual_trim
        frac = abs(self._steer) / float(STEER_LOCK_TICKS)
        if self.gain >= GAIN_MAX - 1e-6 and frac >= TURN_TRIM_MIN:
            mag = min(1.0, (frac - TURN_TRIM_MIN) / max(TURN_TRIM_FULL - TURN_TRIM_MIN, 1e-6))
            self.turn_trim = math.copysign(TURN_TRIM_TICKS * mag, self._steer)
        else:
            self.turn_trim = 0.0
        self._steer = float(np.clip(self._steer, -self.left_range, self.right_range))
        value = int(round(straight + self._steer + self.turn_trim))
        value = clamp(value, int(straight - self.left_range), int(straight + self.right_range))
        return clamp(value, 0x00, 0xFF)

    @property
    def auto_speed(self) -> bool:
        return self._auto_speed

    @auto_speed.setter
    def auto_speed(self, enabled: bool) -> None:
        self._auto_speed = bool(enabled)
        if self._auto_speed:
            self.steady_speed = True

    def set_auto_speed_bounds(self, min_shift: int | None = None, max_shift: int | None = None) -> None:
        """Update and clamp the [min, max] speed_shift range used by Automatic Speed."""
        lo = self.auto_speed_min if min_shift is None else int(min_shift)
        hi = self.auto_speed_max if max_shift is None else int(max_shift)
        lo = max(AUTO_SPEED_SHIFT_FLOOR, min(AUTO_SPEED_SHIFT_CEIL, lo))
        hi = max(AUTO_SPEED_SHIFT_FLOOR, min(AUTO_SPEED_SHIFT_CEIL, hi))
        if min_shift is not None and max_shift is None:
            lo = min(lo, hi)
        elif max_shift is not None and min_shift is None:
            hi = max(hi, lo)
        elif lo > hi:
            lo, hi = hi, lo
        self.auto_speed_min = lo
        self.auto_speed_max = hi

    def auto_speed_throttle_bounds(self) -> tuple[int, int]:
        """Return (min_throttle, max_throttle) bytes for the current auto-speed range."""
        min_thr = max(THROTTLE_STOP + 6, THROTTLE_STRAIGHT + self.auto_speed_min)
        max_thr = max(min_thr, THROTTLE_STRAIGHT + self.auto_speed_max)
        return clamp(int(min_thr), THROTTLE_STOP, 0xFF), clamp(int(max_thr), THROTTLE_STOP, 0xFF)

    def _creep_throttle(self) -> float:
        """Throttle used during SEEK / RECOVER / COAST / SEARCH."""
        if self.auto_speed:
            self.auto_speed_level = 0.0
            min_thr, _ = self.auto_speed_throttle_bounds()
            return float(min_thr) + self._turn_boost()
        turn_creep = THROTTLE_STOP + ((THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift) * self._turn_fraction()
        return max(turn_creep, THROTTLE_STOP + 6) + self._turn_boost()

    # -------------------------------------------------------------- arming
    def arm(self, now: float) -> None:
        self.armed = True
        self._steer = 0.0
        self._bend = 0.0
        self.auto_speed_level = 0.0
        self.map_memory.reset()
        self._last_cmd_throttle = int(THROTTLE_STOP)
        self._last_cmd_steer_norm = 0.0
        self._turn_memory = 0.0
        self._commit_dir = 0.0
        self._commit_ok = 0
        self._lost_since = None
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._armed_at = now
        self._backup = None
        self._backup_count = 0
        self._backup_end = -1e9
        self._search_since = None
        self._reset_deriv()

    def disarm(self) -> None:
        self.armed = False
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        self._backup = None
        self.map_memory.reset()
        self._last_cmd_throttle = int(THROTTLE_STOP)
        self._last_cmd_steer_norm = 0.0
        self._reset_deriv()

    # -------------------------------------------------------------- update
    def update(self, perc: Perception | None, now: float) -> Command:
        if not self.armed or perc is None:
            self._backup = None
            return self._decide(perc, now)
        if self.map_memory_enabled:
            self.map_memory.predict(self._last_cmd_throttle, self._last_cmd_steer_norm, now)
        if self._backup is not None:
            cmd = self._backup_step(perc, now)
        else:
            cmd = self._decide(perc, now)
            if self.backup_enabled and self._should_back_up(cmd, now):
                cmd = self._start_backup(perc, now)
        self._last_cmd_throttle = int(cmd.throttle)
        rng = float(self.right_range if self._steer > 0 else self.left_range) or 1.0
        self._last_cmd_steer_norm = float(np.clip(self._steer / rng, -1.0, 1.0))
        return cmd

    # ------------------------------------------------------------ back up
    def _should_back_up(self, cmd: Command, now: float) -> bool:
        """Back up when the path is out of view (up to BACKUP_MAX_REPEATS times)."""
        if cmd.state != "SEARCH":
            self._search_since = None
            if cmd.state == "TRACK":
                self._backup_count = 0
            return False
        if self._search_since is None:
            self._search_since = now
            return False
        if self._backup_count >= BACKUP_MAX_REPEATS:
            return False
        # When already stopped in SEARCH after a prior backup, retry promptly instead
        # of waiting a full driving cooldown motionless.
        stationary_retry = self._backup_count > 0 and self._throttle <= THROTTLE_STOP
        cooldown = 0.55 if stationary_retry else BACKUP_COOLDOWN_SECONDS
        if (
            now - self._search_since < BACKUP_AFTER_SECONDS
            or now - self._backup_end < cooldown
        ):
            return False
        direction = self._turn_direction()
        if direction == 0.0:
            direction = self._last_target_side
        self._lock_dir = direction
        return True

    def reverse_throttle(self) -> int:
        """Reverse throttle byte for the current speed level."""
        return THROTTLE_STOP - BACKUP_SPEED_STEP * self.backup_speed

    def _start_backup(self, perc: Perception, now: float) -> Command:
        direction = self._lock_dir
        phases = [("stop", BACKUP_STOP_SECONDS, THROTTLE_STOP, -direction)]
        if BACKUP_DOUBLE_TAP:
            phases += [
                ("brake", 0.12, self.reverse_throttle(), -direction),
                ("neutral", 0.12, THROTTLE_STOP, -direction),
            ]
        phases += [
            ("reverse", BACKUP_REVERSE_SECONDS, self.reverse_throttle(), -direction),
            ("settle", BACKUP_SETTLE_SECONDS, THROTTLE_STOP, direction),
        ]
        self._backup_count += 1
        self._backup = {"dir": direction, "start": now, "phases": phases}
        return self._backup_step(perc, now)

    def _backup_step(self, perc: Perception, now: float) -> Command:
        bk = self._backup
        t = now - bk["start"]
        for name, duration, throttle, side in bk["phases"]:
            if t < duration:
                want = self.right_range if side > 0 else (-self.left_range if side < 0 else 0.0)
                self._steer += float(np.clip(want - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
                self._throttle = float(THROTTLE_STOP)
                turn = "right" if bk["dir"] > 0 else ("left" if bk["dir"] < 0 else "straight")
                return Command(
                    self.steer_byte(),
                    int(throttle),
                    "BACKUP",
                    f"{name}: three-point turn to finish the {turn} turn (#{self._backup_count}/{BACKUP_MAX_REPEATS})",
                )
            t -= duration
        direction = bk["dir"]
        self._backup = None
        self._backup_end = now
        self._search_since = None
        if direction != 0.0:
            self._commit_dir, self._commit_since = direction, now
            self._turn_memory = direction
            self._last_target_side = direction
        self._last_seen = now
        self._throttle = float(THROTTLE_STOP)
        return self._decide(perc, now)

    @staticmethod
    def _strong_road_ahead(perc: Perception) -> bool:
        """True when a solid, nearby, unblocked multi-dash road is clearly ahead."""
        return (
            perc.n_chain >= COMMIT_OVERRIDE_CHAIN
            and perc.target is not None
            and not perc.path_blocked
            and perc.chain[0].Z <= 2.2 * P
            and abs(perc.turn_ahead) < math.radians(35.0)
        )

    # ------------------------------------------------------------ decision
    def _decide(self, perc: Perception | None, now: float) -> Command:
        if not self.armed:
            return Command(CENTER, THROTTLE_STOP, "DISARMED", "press A to arm")
        if perc is None:
            self._steer *= 0.5
            self._throttle = float(THROTTLE_STOP)
            self._reset_deriv()
            return Command(CENTER, THROTTLE_STOP, "NO FRAME", "camera stalled - stopped")

        strong_road = self._strong_road_ahead(perc)
        if (
            perc.n_chain >= 2
            and perc.target is not None
            and (strong_road or self._allowed(perc.curvature, now, lead=perc.lead, blocked=perc.path_blocked))
            and self._short_chain_ok(perc)
            and not self._switch_blocked(perc)
        ):
            self._lost_since = None
            d = self._commit_dir if now - self._commit_since <= COMMIT_MAX_SECONDS else 0.0
            self._joining = (
                bool(d)
                and not strong_road
                and perc.curvature * d < -COMMIT_COUNTER_CURV
                and perc.lead * d >= -LEAD_TOLERANCE
            )
            if self._commit_dir:
                if strong_road and (
                    (abs(perc.curvature) < 0.18 and abs(perc.turn_ahead) < math.radians(15.0))
                    or perc.curvature * self._commit_dir < -COMMIT_COUNTER_CURV
                ):
                    self._commit_dir = 0.0
                    self._commit_ok = 0
                elif not self._joining:
                    self._commit_ok += 1
                    if self._commit_ok >= COMMIT_RELEASE_FRAMES:
                        self._commit_dir = 0.0
            if self.map_memory_enabled:
                self.map_memory.observe(
                    perc,
                    now,
                    throttle=self._last_cmd_throttle,
                    steer_norm=self._last_cmd_steer_norm,
                )
            return self._track(perc, now)

        self._commit_ok = 0
        self._reset_deriv()
        if self._lost_since is None:
            self._lost_since = now
            self._memory_at_loss = self._turn_memory
        if (
            not self._commit_dir
            and now - self._lost_since >= COMMIT_AFTER_SECONDS
            and abs(self._memory_at_loss) >= COMMIT_MIN
        ):
            self._commit_dir = math.copysign(1.0, self._memory_at_loss)
            self._commit_since = now
        recover = self._recover(perc, now)
        if recover is not None:
            return recover
        if self.map_memory_enabled:
            seek = self._seek(perc, now, require_corridor=True)
            if seek is not None:
                return seek
            mem_cmd = self._memory_follow(now)
            if mem_cmd is not None:
                return mem_cmd
        seek = self._seek(perc, now)
        if seek is not None:
            return seek
        return self._lost(now)

    def turn_hint(self, now: float) -> float:
        """+1 / -1 while the car is clearly turning right / left, else 0."""
        if self._commit_dir and now - self._commit_since <= COMMIT_MAX_SECONDS:
            return self._commit_dir
        if abs(self._turn_memory) >= COMMIT_MIN:
            return math.copysign(1.0, self._turn_memory)
        return 0.0

    def _switch_blocked(self, perc: Perception) -> bool:
        if not perc.path_blocked or abs(self._turn_memory) < TURN_MEMORY_MIN:
            return False
        return perc.curvature * math.copysign(1.0, self._turn_memory) < -COMMIT_COUNTER_CURV

    def _short_chain_ok(self, perc: Perception) -> bool:
        if perc.n_chain > SHORT_CHAIN or abs(self._turn_memory) < COMMIT_MIN:
            return True
        direction = math.copysign(1.0, self._turn_memory)
        if perc.lead * direction >= -LEAD_TOLERANCE and not perc.path_blocked:
            return True
        return perc.curvature * direction >= -COMMIT_COUNTER_CURV_DASH

    def _allowed(
        self,
        curvature: float,
        now: float,
        direction: float | None = None,
        limit: float = COMMIT_COUNTER_CURV,
        lead: float | None = None,
        blocked: bool = False,
    ) -> bool:
        if direction is None:
            if not self._commit_dir or now - self._commit_since > COMMIT_MAX_SECONDS:
                return True
            direction = self._commit_dir
        if not direction:
            return True
        if curvature * direction >= -limit:
            return True
        return lead is not None and lead * direction >= -LEAD_TOLERANCE and not blocked

    def _seek_direction(self, now: float) -> float:
        if self._commit_dir and now - self._commit_since <= COMMIT_MAX_SECONDS:
            return self._commit_dir
        if (
            self._lost_since is not None
            and now - self._lost_since < COMMIT_AFTER_SECONDS
            and abs(self._memory_at_loss) >= COMMIT_MIN
        ):
            return math.copysign(1.0, self._memory_at_loss)
        return 0.0

    def _commit_note(self) -> str:
        if not self._commit_dir:
            return ""
        return f"  [finishing {'right' if self._commit_dir > 0 else 'left'} turn]"

    # -------------------------------------------------------------- states
    def _memory_follow(self, now: float) -> Command | None:
        """Steer along fresh remembered dashes when live vision is briefly blind."""
        ghost: GhostPursuit | None = self.map_memory.build_ghost_pursuit()
        if ghost is None:
            return None
        tx, tz = ghost.target
        bearing = math.atan2(tx, max(tz, 0.1))
        self._aim_bearing = bearing
        if abs(bearing) > math.radians(12):
            self._last_target_side = math.copysign(1.0, bearing)

        bend_turn = abs(ghost.turn_ahead) / math.radians(BEND_FULL_TURN_DEG)
        bend_curv = abs(ghost.curvature) / BEND_FULL_CURVATURE
        bend = float(np.clip(max(bend_turn, bend_curv), 0.0, 1.0))
        rate = BEND_RISE if bend > self._bend else BEND_FALL
        self._bend += rate * (bend - self._bend)
        self.gain_factor = GAIN_STRAIGHT_FACTOR + self._bend * (GAIN_TURN_FACTOR - GAIN_STRAIGHT_FACTOR)

        desired = self.gain * self.gain_factor * ghost.curvature
        same_way = (
            abs(ghost.turn_ahead) < math.radians(TIGHT_STRAIGHT_IGNORE_DEG)
            or ghost.turn_ahead * ghost.curvature > 0
        )
        self.tight = self._bend >= TIGHT_BEND and abs(ghost.curvature) >= TIGHT_MIN_CURV and same_way
        if self.tight:
            desired = self.right_range if ghost.curvature > 0 else -self.left_range
        desired = float(np.clip(desired, -self.left_range, self.right_range))
        target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
        step = float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        self._steer += step

        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        self._turn_memory += TURN_MEMORY_RATE * (frac - self._turn_memory)

        creep = self._creep_throttle()
        if creep > self._throttle:
            self._throttle = min(creep, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = creep
        return Command(
            self.steer_byte(),
            clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
            "MEMORY",
            f"{ghost.n_points} remembered dashes  curv {ghost.curvature:+.2f}  age {ghost.min_age:.2f}s"
            + self._commit_note(),
        )

    def _seek(self, perc: Perception, now: float, *, require_corridor: bool = False) -> Command | None:
        """The line is lost but a dash is visible: steer toward it until more appear."""
        def curv(q: Dash) -> float:
            return 2.0 * q.X / max(q.X * q.X + q.Z * q.Z, (0.5 * P) ** 2)

        committed = bool(self._commit_dir and now - self._commit_since <= COMMIT_MAX_SECONDS)
        direction = self._seek_direction(now)
        filter_dir = self._commit_dir if committed else 0.0
        options = [
            q
            for q in (perc.chain if perc.n_chain == 1 else perc.dashes)
            if q.reachable
            and (
                self._allowed(curv(q), now, filter_dir, COMMIT_COUNTER_CURV_DASH)
                or (q.oriented and filter_dir and q.ux * filter_dir >= LEAD_MIN_DASH)
            )
        ]
        if not options:
            return None
        if self.map_memory_enabled and self.map_memory.count > 0:
            corridor_opts = self.map_memory.filter_seek_candidates(options)
            if require_corridor:
                # Reject out-of-corridor dashes (e.g. other lanes across infield) when memory is fresh
                in_corr = [
                    q for q in options
                    if (d := self.map_memory.distance_to_memory(q.X, q.Z)) is not None
                    and d <= MAP_MEMORY_CORRIDOR
                ]
                if not in_corr:
                    return None
                options = in_corr
            else:
                options = corridor_opts
        d = min(options, key=lambda q: math.hypot(q.X, q.Z))
        self._aim_bearing = math.atan2(d.X, max(d.Z, 0.1))
        curvature = curv(d)
        if committed and direction != 0.0 and d.X * direction > SEEK_AHEAD_BAND:
            lock = self.right_range if direction > 0 else -self.left_range
            self._steer = float(lock)
        else:
            desired = float(np.clip(self.gain * GAIN_TURN_FACTOR * curvature, -self.left_range, self.right_range))
            target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
            self._steer += float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        creep = self._creep_throttle()
        if creep > self._throttle:
            self._throttle = min(creep, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = creep
        self._last_seen = now
        if abs(d.X) > 0.2 * P:
            self._last_target_side = math.copysign(1.0, d.X)
        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        self._turn_memory += TURN_MEMORY_RATE * (frac - self._turn_memory)
        side = "right" if d.X > 0.2 * P else "left" if d.X < -0.2 * P else "ahead"
        return Command(
            self.steer_byte(),
            clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
            "SEEK",
            f"line lost - going to the dash {side} ({math.hypot(d.X, d.Z) / P:.1f}P away)" + self._commit_note(),
        )

    def _turn_direction(self) -> float:
        """+1 / -1 if the car was clearly turning right / left, else 0."""
        if self._commit_dir:
            return self._commit_dir
        if abs(self._turn_memory) >= TURN_MEMORY_MIN:
            return math.copysign(1.0, self._turn_memory)
        return 0.0

    @staticmethod
    def _sideways(near: list[Dash]) -> bool:
        """Do these dashes lie across the car's path?"""
        lim = math.sin(math.radians(RECOVER_SIDEWAYS_DEG))
        if len(near) == 2:
            vx, vz = near[1].X - near[0].X, near[1].Z - near[0].Z
            length = math.hypot(vx, vz)
            if length > 1e-6 and abs(vx) / length >= lim:
                return True
        return any(d.oriented and abs(d.ux) >= lim for d in near)

    def _recover(self, perc: Perception, now: float) -> Command | None:
        """Full lock when only 1-2 sideways dashes remain at the bottom of the picture."""
        if perc.n_chain:
            if perc.n_chain > 2 or any(d.Z > RECOVER_RANGE for d in perc.chain):
                return None
            near = list(perc.chain)
        else:
            near = [d for d in perc.dashes if d.Z <= RECOVER_RANGE]
            if not 1 <= len(near) <= 2:
                return None
        near_x = float(np.mean([d.X for d in near]))
        near_z = max(d.Z for d in near)
        for d in perc.dashes:
            if d.Z > RECOVER_RANGE and abs(d.X - near_x) <= RECOVER_CORRIDOR and d.Z - near_z <= 3.0 * P:
                return None
        if self._sideways(near):
            direction = self._turn_direction()
            why = "sideways dashes, keep turning"
            if direction == 0.0:
                mean_x = float(np.mean([d.X for d in near]))
                if abs(mean_x) >= RECOVER_DEADBAND:
                    direction, why = math.copysign(1.0, mean_x), "sideways dashes on that side"
                else:
                    direction, why = self._last_target_side, "sideways dashes, last side seen"
        else:
            return None
        if direction == 0.0:
            return None

        lock = self.right_range if direction > 0 else -self.left_range
        want = RECOVER_LOCK_FRACTION * lock
        self._steer = float(want)
        creep = self._creep_throttle()
        if creep > self._throttle:
            self._throttle = min(creep, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = creep
        self._last_seen = now
        self._last_target_side = direction
        self._turn_memory = direction
        self._memory_at_loss = direction
        n = len(near)
        return Command(
            self.steer_byte(),
            clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
            "RECOVER",
            f"full {'right' if direction > 0 else 'left'}: {why} ({n} near dash{'es' if n != 1 else ''})"
            + self._commit_note(),
        )

    def _turn_fraction(self) -> float:
        return 1.0 if self.steady_speed else TURN_SPEED_FRACTION

    def _turn_boost(self) -> float:
        rng = self.right_range if self._steer > 0 else self.left_range
        return self.turn_boost * min(1.0, abs(self._steer) / float(rng or 1))

    def _auto_speed_score(self, perc: Perception) -> float:
        """Vision-based speed score in [0, 1]: high on long straights, low near bends or path ends."""
        if perc.path_blocked or self.tight or perc.n_chain < 2:
            return 0.0

        # 1. Straightness: combine immediate curvature, upcoming turn, and steering deflection.
        k = abs(perc.curvature)
        curv_score = float(np.clip(
            (AUTO_SPEED_CURVE_CURV - k) / max(AUTO_SPEED_CURVE_CURV - AUTO_SPEED_STRAIGHT_CURV, 1e-6),
            0.0,
            1.0,
        ))
        turn_deg = math.degrees(abs(perc.turn_ahead))
        turn_score = float(np.clip(
            (AUTO_SPEED_TURN_HIGH_DEG - turn_deg) / max(AUTO_SPEED_TURN_HIGH_DEG - AUTO_SPEED_TURN_LOW_DEG, 1e-6),
            0.0,
            1.0,
        ))
        rng = float(self.right_range if self._steer > 0 else self.left_range) or 1.0
        steer_frac = abs(self._steer) / rng
        steer_score = float(np.clip((0.80 - steer_frac) / 0.65, 0.0, 1.0))
        straight_score = min(curv_score, turn_score, steer_score)

        # 2. Sightline / path ending proximity: forward reach of chain + dash count.
        far_z = max(d.Z for d in perc.chain)
        reach_score = float(np.clip(
            (far_z - AUTO_SPEED_END_Z) / max(AUTO_SPEED_OPEN_Z - AUTO_SPEED_END_Z, 1e-6),
            0.0,
            1.0,
        ))
        chain_score = float(np.clip((perc.n_chain - 2) / 2.5, 0.0, 1.0))
        runway_score = min(reach_score, chain_score)

        score = straight_score * runway_score
        if perc.contrast < 1.9:
            score = min(score, 0.5)
        return float(np.clip(score, 0.0, 1.0))

    def _speed(self, perc: Perception) -> float:
        """0 = curve speed, 1 = straight speed."""
        k = abs(perc.curvature)
        s = (SPEED_SLOW_CURVATURE - k) / max(SPEED_SLOW_CURVATURE - SPEED_FAST_CURVATURE, 1e-6)
        s = float(np.clip(s, 0.0, 1.0))
        if abs(perc.turn_ahead) > math.radians(35):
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
        self._aim_bearing = self._last_bearing
        if abs(self._last_bearing) > math.radians(12):
            self._last_target_side = math.copysign(1.0, self._last_bearing)

        straight_ahead = (
            perc.n_chain >= 3
            and abs(perc.turn_ahead) < math.radians(TIGHT_STRAIGHT_SUPPRESS_DEG)
        )
        bend_turn = abs(perc.turn_ahead) / math.radians(BEND_FULL_TURN_DEG)
        bend_curv = abs(perc.curvature) / BEND_FULL_CURVATURE
        if straight_ahead and abs(perc.curvature) < TIGHT_STRAIGHT_EMERGENCY_CURV:
            bend_curv = min(bend_curv, 0.55)
        bend = float(np.clip(max(bend_turn, bend_curv), 0.0, 1.0))
        rate = BEND_RISE if bend > self._bend else BEND_FALL
        self._bend += rate * (bend - self._bend)
        self.gain_factor = GAIN_STRAIGHT_FACTOR + self._bend * (GAIN_TURN_FACTOR - GAIN_STRAIGHT_FACTOR)

        desired_same_way = (
            abs(perc.turn_ahead) < math.radians(TIGHT_STRAIGHT_IGNORE_DEG)
            or perc.turn_ahead * perc.curvature > 0
        )

        # Wrong-way curvature attenuation: when approaching a sharp bend and the
        # near entry leg still curves the opposite way, dampen steering away from it.
        curv_for_steer = perc.curvature
        if (
            perc.n_chain >= 3
            and abs(perc.turn_ahead) >= math.radians(TURN_CONTRA_START_DEG)
            and perc.curvature * perc.turn_ahead < 0
        ):
            near_z = min(d.Z for d in perc.chain)
            mid_z = perc.chain[min(2, len(perc.chain) - 1)].Z
            prox = min(
                float(np.clip((TURN_CONTRA_MAX_Z - near_z) / (1.2 * P), 0.0, 1.0)),
                float(np.clip((4.0 * P - mid_z) / (1.5 * P), 0.0, 1.0)),
            )
            t_mag = float(np.clip(
                (abs(perc.turn_ahead) - math.radians(TURN_CONTRA_START_DEG))
                / max(math.radians(TURN_CONTRA_FULL_DEG - TURN_CONTRA_START_DEG), 1e-6),
                0.0,
                1.0,
            ))
            curv_for_steer = perc.curvature * (1.0 - TURN_CONTRA_DAMP * t_mag * prox)

        # Curvature-rate damping (PD phase lead) to settle cleanly without overshoot.
        if self._prev_curv is not None and self._prev_track_t is not None:
            dt = now - self._prev_track_t
            if 0.008 <= dt <= 0.15:
                raw_rate = float(np.clip(
                    (perc.curvature - self._prev_curv) / dt,
                    -STEER_DAMP_MAX_RATE,
                    STEER_DAMP_MAX_RATE,
                ))
                self._dcurv += STEER_DAMP_ALPHA * (raw_rate - self._dcurv)
            else:
                self._dcurv = 0.0
        else:
            self._dcurv = 0.0
        self._prev_curv = perc.curvature
        self._prev_track_t = now

        eff_gain = (
            self.gain_factor
            if desired_same_way
            else min(
                self.gain_factor,
                GAIN_STRAIGHT_FACTOR + 0.25 * (GAIN_TURN_FACTOR - GAIN_STRAIGHT_FACTOR),
            )
        )

        if straight_ahead:
            self.tight = abs(perc.curvature) >= TIGHT_STRAIGHT_EMERGENCY_CURV
        else:
            self.tight = (
                self._bend >= TIGHT_BEND
                and abs(perc.curvature) >= TIGHT_MIN_CURV
                and desired_same_way
            )

        if self.tight:
            desired = self.right_range if perc.curvature > 0 else -self.left_range
        else:
            damp_curv = float(np.clip(STEER_DAMP_GAIN * self._dcurv, -0.22, 0.22))
            desired = self.gain * eff_gain * (curv_for_steer + damp_curv)
        desired = float(np.clip(desired, -self.left_range, self.right_range))
        target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
        step = float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        self._steer += step

        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        if abs(perc.turn_ahead) >= math.radians(15.0) and perc.turn_ahead * frac < 0:
            sample = math.copysign(
                min(1.0, abs(perc.turn_ahead) / math.radians(BEND_FULL_TURN_DEG)),
                perc.turn_ahead,
            )
        elif abs(frac) >= COMMIT_MIN or abs(perc.lead) < 0.3:
            sample = frac
        else:
            sample = float(np.clip(perc.lead, -1.0, 1.0))
        clean_straight = (
            straight_ahead
            and abs(perc.curvature) < 0.14
            and abs(self._last_bearing) < math.radians(10.0)
        )
        if clean_straight:
            self._straight_frames += 1
            if self._straight_frames >= STRAIGHT_CLEAR_SIDE_FRAMES:
                self._last_target_side = 0.0
        else:
            self._straight_frames = 0

        if not self._joining:
            mem_rate = TURN_MEMORY_STRAIGHT_RATE if clean_straight else TURN_MEMORY_RATE
            self._turn_memory += mem_rate * (sample - self._turn_memory)

        s = self._speed(perc)
        if self.auto_speed:
            raw_level = self._auto_speed_score(perc)
            lvl_rate = AUTO_SPEED_RISE if raw_level > self.auto_speed_level else AUTO_SPEED_FALL
            self.auto_speed_level += lvl_rate * (raw_level - self.auto_speed_level)
            self.auto_speed_level = float(np.clip(self.auto_speed_level, 0.0, 1.0))
            min_thr, max_thr = self.auto_speed_throttle_bounds()
            want = min(
                min_thr + (max_thr - min_thr) * self.auto_speed_level + self._turn_boost(),
                float(max_thr),
            )
            speed_note = f"auto {self.auto_speed_level:.2f} [{self.auto_speed_min:+d}..{self.auto_speed_max:+d}]"
        else:
            straight_drive = (THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift
            frac = self._turn_fraction()
            turn_speed_factor = frac + (1.0 - frac) * s
            want = THROTTLE_STOP + straight_drive * turn_speed_factor
            want = max(want, THROTTLE_STOP + 6) + self._turn_boost()
            speed_note = f"speed {s:.2f}"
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
            f"{speed_note}",
        )

    def _lost(self, now: float) -> Command:
        lost_for = now - self._last_seen
        turn_dir = self._turn_direction()
        if turn_dir != 0.0:
            self._last_target_side = turn_dir

        creep = self._creep_throttle()

        if self._last_target_side != 0.0:
            lock = self.right_range if self._last_target_side > 0 else -self.left_range
            self._steer = float(lock)
            self._throttle = min(self._throttle, creep)
            side = "right" if self._last_target_side > 0 else "left"
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "SEARCH",
                f"full lock {side}: turning as hard as possible to re-find path ({lost_for:.1f}s)" + self._commit_note(),
            )

        if lost_for <= COAST_SECONDS:
            self._throttle = min(self._throttle, creep)
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "COAST",
                f"line lost {lost_for:.2f}s",
            )
        if lost_for <= SEARCH_SECONDS:
            want = self._steer
            self._steer += float(np.clip(want - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
            self._throttle = min(self._throttle, creep)
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "SEARCH",
                f"turning straight until a path is found ({lost_for:.1f}s)" + self._commit_note(),
            )
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        return Command(CENTER, THROTTLE_STOP, "LOST", "line lost - stopped; will resume if it reappears")
