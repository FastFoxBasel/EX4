"""Calibrated Smart Road behavior layer (FSM) sitting above ``LapController``.

Uses measured car/road/braking values from ``training/calibration.json`` and
exposes an RL-ready 9-float ``get_observation()`` vector for Stretch Goal B.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

from .config import BACKUP_SPEED_STEP, CENTER, THROTTLE_STOP
from .models import Command, Perception
from .perception_objects import DetectedObject, ObjectPerception
from .perception_smart import centerline_lateral_cm, is_straight_for_overtake


@dataclass
class SmartConfig:
    """Physical and behavior thresholds derived from ``training/calibration.json``."""

    camera_height_cm: float = 4.0
    lane_width_cm: float = 8.0
    left_lane_width_cm: float = 8.0
    right_lane_width_cm: float = 8.0
    car_width_cm: float = 3.0
    road_width_cm: float = 16.0
    lane_pos_frac: float = 0.50
    lane_offset_min_ch: float = 0.40
    lane_offset_max_ch: float = 1.85
    right_lane_offset_ch: float = 1.0
    left_lane_offset_ch: float = -1.0
    min_overtake_lane_ch: float = 1.15
    stop_distance_cm: float = 7.4
    brake_ms: int = 120
    brake_level: int = 2
    red_approach_cm: float = 45.0
    red_stop_trigger_cm: float = 22.0
    ped_approach_cm: float = 40.0
    ped_stop_trigger_cm: float = 18.0
    follow_trigger_cm: float = 40.0
    follow_slow_cm: float = 26.0
    follow_emergency_cm: float = 13.0
    overtake_wait_sec: float = 0.35
    follow_loss_grace_sec: float = 0.45
    straight_memory_sec: float = 2.5
    overtake_stuck_sec: float = 0.70
    backoff_reverse_sec: float = 0.40
    backoff_settle_sec: float = 0.15
    lane_change_sec: float = 0.9
    pass_min_sec: float = 1.3
    pass_clear_sec: float = 1.25
    pass_max_sec: float = 6.5
    pass_corridor_left_cm: float = -7.5
    pass_corridor_right_cm: float = 22.0
    pass_lane_max_x_cm: float = 18.0
    right_lane_min_x_cm: float = 0.0
    right_lane_max_x_cm: float = 14.0
    left_lane_max_x_cm: float = 14.0
    left_lane_margin_cm: float = 1.5
    center_lane_half_x_cm: float = 7.5
    car_cam_max_abs_x_cm: float = 14.0
    right_cam_min_x_cm: float = -3.0
    right_cam_max_x_cm: float = 7.5
    left_cam_min_x_cm: float = -12.0
    light_max_x_cm: float = 22.0
    ped_max_x_cm: float = 10.0
    overtake_left_clear_cm: float = 50.0
    overtake_left_abort_cm: float = 35.0
    green_confirm_sec: float = 0.35
    clear_confirm_sec: float = 1.1
    stop_cooldown_sec: float = 1.8
    overtake_cooldown_sec: float = 2.5

    @property
    def narrow_for_overtake(self) -> bool:
        h_cm = max(0.5, float(self.camera_height_cm))
        return min(self.left_lane_width_cm, self.right_lane_width_cm) < (self.min_overtake_lane_ch * h_cm)

    def apply_road_width(
        self,
        left_lane_ch: float,
        right_lane_ch: float,
        *,
        lane_pos_frac: float | None = None,
    ) -> None:
        """Recompute lane offsets, corridors, and lane-change timing from measured lane widths (in ``ch``)."""
        if lane_pos_frac is not None:
            self.lane_pos_frac = float(np.clip(lane_pos_frac, 0.25, 0.65))
        left_ch = max(0.5, float(left_lane_ch))
        right_ch = max(0.5, float(right_lane_ch))
        h_cm = max(0.5, float(self.camera_height_cm))

        self.left_lane_width_cm = left_ch * h_cm
        self.right_lane_width_cm = right_ch * h_cm
        self.lane_width_cm = 0.5 * (self.left_lane_width_cm + self.right_lane_width_cm)
        self.road_width_cm = self.left_lane_width_cm + self.right_lane_width_cm

        car_w_ch = self.car_width_cm / h_cm
        max_safe_r = max(self.lane_offset_min_ch, right_ch - 0.5 * car_w_ch - 0.15)
        max_safe_l = max(self.lane_offset_min_ch, left_ch - 0.5 * car_w_ch - 0.15)
        pos = self.lane_pos_frac
        right_off = float(np.clip(pos * right_ch, self.lane_offset_min_ch, min(self.lane_offset_max_ch, max_safe_r)))
        left_off = float(np.clip(pos * left_ch, self.lane_offset_min_ch, min(self.lane_offset_max_ch, max_safe_l)))
        self.right_lane_offset_ch = right_off
        self.left_lane_offset_ch = -left_off

        right_off_cm = right_off * h_cm
        left_off_cm = left_off * h_cm

        self.right_lane_max_x_cm = max(6.0, round(self.right_lane_width_cm + 6.0, 1))
        self.left_lane_max_x_cm = max(6.0, round(self.left_lane_width_cm + 6.0, 1))
        self.left_lane_margin_cm = float(np.clip(0.18 * self.left_lane_width_cm, 0.8, 2.5))
        self.center_lane_half_x_cm = max(4.5, round(self.lane_width_cm - 0.5, 1))
        self.car_cam_max_abs_x_cm = max(10.0, round(self.road_width_cm - 2.0, 1))
        self.right_cam_min_x_cm = -min(3.5, round(0.75 * right_off_cm, 1))
        self.right_cam_max_x_cm = max(4.5, round(self.right_lane_width_cm - right_off_cm + 3.5, 1))
        self.left_cam_min_x_cm = -max(8.0, round(right_off_cm + self.left_lane_width_cm, 1))
        self.pass_corridor_left_cm = -max(4.5, round(self.left_lane_width_cm - 0.5, 1))
        self.pass_corridor_right_cm = max(14.0, round(left_off_cm + self.right_lane_width_cm + 10.0, 1))
        self.pass_lane_max_x_cm = max(12.0, round(self.right_lane_width_cm + 10.0, 1))
        self.light_max_x_cm = max(16.0, round(self.road_width_cm + 6.0, 1))
        self.ped_max_x_cm = max(7.0, round(self.lane_width_cm + 2.0, 1))
        self.lane_change_sec = float(np.clip(0.45 * (right_off + left_off), 0.55, 1.65))

    @property
    def brake_throttle(self) -> int:
        return max(0, int(THROTTLE_STOP - BACKUP_SPEED_STEP * self.brake_level))

    @property
    def backoff_throttle(self) -> int:
        return max(0, int(THROTTLE_STOP - BACKUP_SPEED_STEP * max(1, self.brake_level)))


def load_smart_config(calibration_path: str | None = None) -> SmartConfig:
    """Load physical measurements and mean braking parameters from ``calibration.json``."""
    cfg = SmartConfig()
    if not calibration_path or not os.path.isfile(calibration_path):
        return cfg

    try:
        with open(calibration_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return cfg

    if data.get("camera_height_cm"):
        cfg.camera_height_cm = float(data["camera_height_cm"])
    if data.get("road_width_cm"):
        cfg.road_width_cm = float(data["road_width_cm"])
    if data.get("car_width_cm"):
        cfg.car_width_cm = float(data["car_width_cm"])
    if data.get("lane_width_cm"):
        cfg.lane_width_cm = float(data["lane_width_cm"])
    elif data.get("road_width_cm"):
        cfg.lane_width_cm = 0.5 * cfg.road_width_cm

    if cfg.camera_height_cm > 0.1:
        lane_w_ch = cfg.lane_width_cm / cfg.camera_height_cm
        cfg.apply_road_width(lane_w_ch, lane_w_ch)

    trials = data.get("braking_trials") or []
    if trials:
        dists = [float(t["stop_distance_cm"]) for t in trials if t.get("stop_distance_cm") is not None]
        if dists:
            cfg.stop_distance_cm = float(np.mean(dists))
        last = trials[-1]
        if last.get("brake_ms") is not None:
            cfg.brake_ms = int(last["brake_ms"])
        if last.get("brake_level") is not None:
            cfg.brake_level = int(last["brake_level"])
        cfg.red_stop_trigger_cm = max(16.0, round(cfg.stop_distance_cm + 13.0, 1))

    return cfg


@dataclass
class BehaviorDecision:
    """Output of ``BehaviorController.update()`` applied before ``SafeSender``."""

    state: str
    command: Command
    target_lane_offset: float
    reason: str
    lead_car: DetectedObject | None = None
    active_light: DetectedObject | None = None
    active_ped: DetectedObject | None = None


class BehaviorController:
    """Deterministic traffic-rule & overtaking state machine."""

    def __init__(self, config: SmartConfig | None = None) -> None:
        self.cfg = config if config is not None else SmartConfig()
        self.stop_enabled: bool = True
        self.overtake_enabled: bool = True
        self.lane_mode: str = "right"  # "right" or "center"
        self.reset()

    def reset(self) -> None:
        self.state: str = "CRUISE"
        self._state_since: float = 0.0
        self._brake_target_state: str = "STOPPED_RED"
        self._follow_since: float | None = None
        self._follow_last_seen: float = -1e9
        self._hold_since: float | None = None
        self._last_straight_t: float = -1e9
        self._last_curve_t: float = -1e9
        self._overtake_started_at: float = 0.0
        self._pass_last_seen: float = -1e9
        self._pass_min_z_cm: float = 200.0
        self._green_since: float | None = None
        self._clear_since: float | None = None
        self._stop_cooldown_until: float = -1e9
        self._overtake_cooldown_until: float = -1e9

    def _nominal_offset(self) -> float:
        return self.cfg.right_lane_offset_ch if self.lane_mode == "right" else 0.0

    def _enter(self, new_state: str, now: float) -> None:
        if new_state != self.state:
            self.state = new_state
            self._state_since = now

    def _classify_car_lane(
        self,
        obj: DetectedObject,
        perc: Perception | None,
    ) -> str:
        """Classify a detected car as ``'right'``, ``'left'``, ``'center'``, or ``'outside'``.

        Uses the centre-dash chain (``centerline_lateral_cm``) whenever real dash
        coordinates are available so road curves, car yaw, and lateral drift never
        mistake a left-lane car for a right-lane obstacle. Falls back to an
        asymmetric camera-frame corridor when dashes are temporarily occluded or
        absent (e.g. unit tests with placeholder dash chains).
        """
        cfg = self.cfg
        lane_x = centerline_lateral_cm(perc, obj.x_cm, obj.z_cm, cfg.camera_height_cm)
        if self.lane_mode == "center":
            lat = lane_x if lane_x is not None else obj.x_cm
            return "center" if abs(lat) <= cfg.center_lane_half_x_cm else "outside"

        if lane_x is not None:
            if (
                cfg.right_lane_min_x_cm <= lane_x <= cfg.right_lane_max_x_cm
                and abs(obj.x_cm) <= cfg.car_cam_max_abs_x_cm
            ):
                return "right"
            if -cfg.left_lane_max_x_cm <= lane_x <= -cfg.left_lane_margin_cm:
                return "left"
            return "outside"

        # Fallback when no dash coordinates exist: in right-lane mode the camera sits
        # right of the centre dashes, so right-lane cars appear near x_cm ~ 0
        # while left-lane cars sit further left.
        if cfg.right_cam_min_x_cm <= obj.x_cm <= cfg.right_cam_max_x_cm:
            return "right"
        if cfg.left_cam_min_x_cm <= obj.x_cm < cfg.right_cam_min_x_cm:
            return "left"
        return "outside"

    def _pick_objects(
        self,
        obj_perc: ObjectPerception | None,
        perc: Perception | None = None,
    ) -> tuple[
        DetectedObject | None,
        DetectedObject | None,
        DetectedObject | None,
        DetectedObject | None,
        DetectedObject | None,
    ]:
        """Return ``(lead_car, left_lane_car, light_red, light_green, pedestrian)``."""
        if obj_perc is None or not obj_perc.objects:
            return None, None, None, None, None

        lead_car = None
        left_lane_car = None
        light_red = None
        light_green = None
        ped = None
        for obj in obj_perc.objects:
            if obj.label == "car":
                # Ignore unconfirmed single-frame low-confidence close glitches (e.g. road dashes).
                if obj.z_cm < 18.0 and obj.conf < 0.65 and obj.age_frames < 2:
                    continue
                lane = self._classify_car_lane(obj, perc)
                if lane in ("right", "center"):
                    if lead_car is None or obj.z_cm < lead_car.z_cm:
                        lead_car = obj
                elif lane == "left":
                    if left_lane_car is None or obj.z_cm < left_lane_car.z_cm:
                        left_lane_car = obj
            elif obj.label == "light_red" and abs(obj.x_cm) <= self.cfg.light_max_x_cm:
                if light_red is None or obj.z_cm < light_red.z_cm:
                    light_red = obj
            elif obj.label == "light_green" and abs(obj.x_cm) <= self.cfg.light_max_x_cm:
                if light_green is None or obj.z_cm < light_green.z_cm:
                    light_green = obj
            elif obj.label == "pedestrian":
                ped_lx = centerline_lateral_cm(perc, obj.x_cm, obj.z_cm, self.cfg.camera_height_cm)
                in_ped_zone = (
                    -(self.cfg.left_lane_width_cm + 3.0) <= ped_lx <= (self.cfg.right_lane_width_cm + 3.0)
                    if ped_lx is not None
                    else abs(obj.x_cm) <= self.cfg.ped_max_x_cm
                )
                if in_ped_zone and (ped is None or obj.z_cm < ped.z_cm):
                    ped = obj
        return lead_car, left_lane_car, light_red, light_green, ped

    def _pick_passing_car(
        self,
        obj_perc: ObjectPerception | None,
        perc: Perception | None = None,
        *,
        max_z_cm: float = 42.0,
    ) -> DetectedObject | None:
        """Return the closest right-lane car occupying the front or adjacent right lane during an overtake.

        While driving in the left lane (``-4 cm`` from road centre), the overtaken
        car in the right lane (``+4 cm``) sits at ``x_cm ≈ +8..+15 cm``—outside
        the normal same-lane corridor—so a wider right-side corridor is required
        to know we have not passed it yet, while centerline checks still ignore
        cars in the opposite (left) lane.
        """
        if obj_perc is None or not obj_perc.objects:
            return None
        cfg = self.cfg
        best = None
        for obj in obj_perc.objects:
            if obj.label != "car":
                continue
            if obj.z_cm < 18.0 and obj.conf < 0.65 and obj.age_frames < 2:
                continue
            if not (cfg.pass_corridor_left_cm <= obj.x_cm <= cfg.pass_corridor_right_cm):
                continue
            if obj.z_cm > max_z_cm:
                continue
            lane_x = centerline_lateral_cm(perc, obj.x_cm, obj.z_cm, cfg.camera_height_cm)
            if lane_x is not None and not (cfg.right_lane_min_x_cm - 0.5 <= lane_x <= cfg.pass_lane_max_x_cm):
                continue
            if best is None or obj.z_cm < best.z_cm:
                best = obj
        return best

    def get_observation(
        self,
        perc: Perception | None,
        obj_perc: ObjectPerception | None,
    ) -> np.ndarray:
        """Return a normalized 9-float vector for future RL policy deployment."""
        lead_car, _left_car, light_red, _light_green, ped = self._pick_objects(obj_perc, perc)
        in_left = -1.0 if self.state in ("CHANGE_LEFT", "PASSING") else (1.0 if self.lane_mode == "right" else 0.0)
        curv = float(np.clip(perc.curvature if perc is not None else 0.0, -1.0, 1.0))
        turn = float(np.clip(perc.turn_ahead if perc is not None else 0.0, -math.pi, math.pi)) / math.pi
        lead_d = float(np.clip((lead_car.z_cm if lead_car else 100.0) / 100.0, 0.0, 1.0))
        lead_vz = float(np.clip((lead_car.vz_cm_s if lead_car else 0.0) / 50.0, -1.0, 1.0))
        straight = 1.0 if is_straight_for_overtake(perc) else 0.0
        red_flag = 1.0 if light_red is not None else 0.0
        red_d = float(np.clip((light_red.z_cm if light_red else 100.0) / 100.0, 0.0, 1.0))
        ped_d = float(np.clip((ped.z_cm if ped else 100.0) / 100.0, 0.0, 1.0))
        return np.array(
            [in_left, curv, turn, lead_d, lead_vz, straight, red_flag, red_d, ped_d],
            dtype=np.float32,
        )

    def _pass_through(self, base_cmd: Command, reason: str) -> BehaviorDecision:
        return BehaviorDecision(
            state=self.state,
            command=base_cmd,
            target_lane_offset=self._nominal_offset(),
            reason=reason,
        )

    def _override_cmd(self, base_cmd: Command, steering: int, throttle: int, reason: str) -> Command:
        return Command(
            steering=int(steering),
            throttle=int(throttle),
            state=base_cmd.state,
            detail=f"[{self.state}] {reason}",
        )

    def _road_ok_for_overtake(
        self,
        perc: Perception | None,
        now: float,
        *,
        allow_close_fallback: bool = False,
    ) -> bool:
        """True when road geometry is straight enough to start an overtake."""
        if is_straight_for_overtake(perc):
            return True
        if not allow_close_fallback:
            return False
        # Never overtake if a multi-dash curve ahead is clearly visible right now.
        if perc is not None and perc.n_chain >= 3 and abs(perc.turn_ahead) > math.radians(22.0):
            return False
        if is_straight_for_overtake(perc, min_chain=2):
            return True
        ref_t = self._hold_since if self._hold_since is not None else now
        return (
            (ref_t - self._last_straight_t) <= self.cfg.straight_memory_sec
            and self._last_straight_t > self._last_curve_t
        )

    def update(
        self,
        base_cmd: Command,
        perc: Perception | None,
        obj_perc: ObjectPerception | None,
        now: float,
        *,
        armed: bool,
    ) -> BehaviorDecision:
        """Compute final driving command and desired lane offset for this tick."""
        if not armed or base_cmd.state in ("DISARMED", "SCANNING", "NO FRAME", "BACKUP"):
            if not armed:
                self.reset()
            return self._pass_through(base_cmd, base_cmd.state.lower())

        lead_car, left_lane_car, light_red, light_green, ped = self._pick_objects(obj_perc, perc)
        active_light = light_red or light_green
        nominal_off = self._nominal_offset()
        elapsed = now - self._state_since
        cfg = self.cfg
        left_lane_blocked = (
            left_lane_car is not None and left_lane_car.z_cm <= cfg.overtake_left_clear_cm
        )

        if is_straight_for_overtake(perc) or (
            lead_car is not None
            and lead_car.z_cm <= cfg.follow_slow_cm
            and is_straight_for_overtake(perc, min_chain=2)
        ):
            self._last_straight_t = now
        elif perc is not None and perc.n_chain >= 3 and abs(perc.turn_ahead) > math.radians(22.0):
            self._last_curve_t = now

        # ------------------------------------------------------------------
        # Active braking pulse state (highest priority once initiated)
        # ------------------------------------------------------------------
        if self.state == "BRAKING":
            if elapsed < (cfg.brake_ms / 1000.0):
                cmd = self._override_cmd(base_cmd, CENTER, cfg.brake_throttle, "reverse brake pulse")
                return BehaviorDecision(
                    state="BRAKING",
                    command=cmd,
                    target_lane_offset=nominal_off,
                    reason="reverse brake pulse",
                    lead_car=lead_car,
                    active_light=active_light,
                    active_ped=ped,
                )
            self._enter(self._brake_target_state, now)
            self._green_since = None
            self._clear_since = None
            elapsed = 0.0

        # ------------------------------------------------------------------
        # Stopped states: hold zero throttle until cleared
        # ------------------------------------------------------------------
        if self.state == "STOPPED_RED":
            if not self.stop_enabled:
                self._enter("CRUISE", now)
            else:
                if light_green is not None:
                    self._green_since = self._green_since if self._green_since is not None else now
                    self._clear_since = None
                    if (now - self._green_since) >= cfg.green_confirm_sec:
                        self._stop_cooldown_until = now + cfg.stop_cooldown_sec
                        self._enter("CRUISE", now)
                elif light_red is None:
                    self._green_since = None
                    self._clear_since = self._clear_since if self._clear_since is not None else now
                    if (now - self._clear_since) >= cfg.clear_confirm_sec:
                        self._stop_cooldown_until = now + cfg.stop_cooldown_sec
                        self._enter("CRUISE", now)
                else:
                    self._green_since = None
                    self._clear_since = None

            if self.state == "STOPPED_RED":
                reason = f"red {light_red.z_cm:.0f}cm" if light_red else "waiting green"
                cmd = self._override_cmd(base_cmd, CENTER, THROTTLE_STOP, reason)
                return BehaviorDecision(
                    state="STOPPED_RED",
                    command=cmd,
                    target_lane_offset=nominal_off,
                    reason=reason,
                    lead_car=lead_car,
                    active_light=active_light,
                    active_ped=ped,
                )

        if self.state == "STOPPED_PED":
            if not self.stop_enabled:
                self._enter("CRUISE", now)
            elif ped is None:
                self._clear_since = self._clear_since if self._clear_since is not None else now
                if (now - self._clear_since) >= cfg.clear_confirm_sec:
                    self._stop_cooldown_until = now + cfg.stop_cooldown_sec
                    self._enter("CRUISE", now)
            else:
                self._clear_since = None

            if self.state == "STOPPED_PED":
                reason = f"ped {ped.z_cm:.0f}cm" if ped else "clearing ped"
                cmd = self._override_cmd(base_cmd, CENTER, THROTTLE_STOP, reason)
                return BehaviorDecision(
                    state="STOPPED_PED",
                    command=cmd,
                    target_lane_offset=nominal_off,
                    reason=reason,
                    lead_car=lead_car,
                    active_light=active_light,
                    active_ped=ped,
                )

        # ------------------------------------------------------------------
        # Safety priority 1: red light or pedestrian ahead (interrupts even passing)
        # ------------------------------------------------------------------
        if self.stop_enabled and now >= self._stop_cooldown_until:
            if ped is not None and ped.z_cm <= cfg.ped_stop_trigger_cm:
                self._brake_target_state = "STOPPED_PED"
                self._enter("BRAKING", now)
                reason = f"brake ped {ped.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, CENTER, cfg.brake_throttle, reason)
                return BehaviorDecision("BRAKING", cmd, nominal_off, reason, lead_car, active_light, ped)

            if light_red is not None and light_red.z_cm <= cfg.red_stop_trigger_cm:
                self._brake_target_state = "STOPPED_RED"
                self._enter("BRAKING", now)
                reason = f"brake red {light_red.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, CENTER, cfg.brake_throttle, reason)
                return BehaviorDecision("BRAKING", cmd, nominal_off, reason, lead_car, active_light, ped)

            if ped is not None and ped.z_cm <= cfg.ped_approach_cm:
                self._enter("APPROACH_STOP", now)
                thr = min(base_cmd.throttle, THROTTLE_STOP + 8)
                reason = f"slow ped {ped.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, thr, reason)
                return BehaviorDecision("APPROACH_STOP", cmd, nominal_off, reason, lead_car, active_light, ped)

            if light_red is not None and light_red.z_cm <= cfg.red_approach_cm:
                self._enter("APPROACH_STOP", now)
                thr = min(base_cmd.throttle, THROTTLE_STOP + 8)
                reason = f"slow red {light_red.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, thr, reason)
                return BehaviorDecision("APPROACH_STOP", cmd, nominal_off, reason, lead_car, active_light, ped)

        if self.state == "APPROACH_STOP":
            self._enter("CRUISE", now)

        # ------------------------------------------------------------------
        # Priority 2: car following & overtaking FSM
        # ------------------------------------------------------------------
        if self.state == "OVERTAKE_BACKOFF":
            if not self.overtake_enabled or self.lane_mode != "right":
                self._enter("FOLLOW", now)
            else:
                if elapsed < cfg.backoff_reverse_sec:
                    reason = f"backoff to overtake {elapsed:.1f}s"
                    cmd = self._override_cmd(base_cmd, CENTER, cfg.backoff_throttle, reason)
                    return BehaviorDecision("OVERTAKE_BACKOFF", cmd, nominal_off, reason, lead_car, active_light, ped)
                if elapsed < cfg.backoff_reverse_sec + cfg.backoff_settle_sec:
                    reason = "settling to overtake"
                    cmd = self._override_cmd(base_cmd, CENTER, THROTTLE_STOP, reason)
                    return BehaviorDecision(
                        "OVERTAKE_BACKOFF", cmd, cfg.left_lane_offset_ch, reason, lead_car, active_light, ped
                    )
                if left_lane_blocked:
                    self._enter("FOLLOW", now)
                    reason = f"left car {left_lane_car.z_cm:.0f}cm - hold right"
                    cmd = self._override_cmd(base_cmd, CENTER, THROTTLE_STOP, reason)
                    return BehaviorDecision("FOLLOW", cmd, nominal_off, reason, lead_car, active_light, ped)
                self._enter("CHANGE_LEFT", now)
                pass_car = self._pick_passing_car(obj_perc, perc, max_z_cm=42.0) or lead_car
                self._overtake_started_at = now
                self._pass_last_seen = now
                self._pass_min_z_cm = pass_car.z_cm if pass_car is not None else 25.0
                reason = "overtake after backoff"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
                return BehaviorDecision("CHANGE_LEFT", cmd, cfg.left_lane_offset_ch, reason, pass_car, active_light, ped)

        if self.state == "CHANGE_LEFT":
            pass_car = self._pick_passing_car(obj_perc, perc, max_z_cm=42.0)
            if pass_car is not None:
                self._pass_last_seen = now
                self._pass_min_z_cm = min(self._pass_min_z_cm, pass_car.z_cm)
            if (
                left_lane_car is not None
                and left_lane_car.z_cm <= cfg.overtake_left_abort_cm
                and left_lane_car.conf >= 0.65
                and left_lane_car.age_frames >= 2
            ):
                self._enter("ABORT_PASS", now)
                reason = f"left car {left_lane_car.z_cm:.0f}cm - abort pass"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, min(base_cmd.throttle, THROTTLE_STOP + 7), reason)
                return BehaviorDecision("ABORT_PASS", cmd, nominal_off, reason, pass_car or lead_car, active_light, ped)
            if perc is not None and abs(perc.turn_ahead) > math.radians(32.0):
                self._enter("ABORT_PASS", now)
                reason = "turn ahead - abort pass"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, min(base_cmd.throttle, THROTTLE_STOP + 7), reason)
                return BehaviorDecision("ABORT_PASS", cmd, nominal_off, reason, pass_car or lead_car, active_light, ped)
            if elapsed >= cfg.lane_change_sec:
                self._enter("PASSING", now)
            reason = f"changing left {elapsed:.1f}s"
            cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
            return BehaviorDecision(self.state, cmd, cfg.left_lane_offset_ch, reason, pass_car or lead_car, active_light, ped)

        if self.state == "PASSING":
            # Track the overtaken car across both the front and adjacent right lane.
            # Once we have closed beside it (< 18 cm), ignore distant cars > 26 cm ahead.
            max_track_z = 26.0 if self._pass_min_z_cm <= 18.0 else 42.0
            pass_car = self._pick_passing_car(obj_perc, perc, max_z_cm=max_track_z)
            if pass_car is not None:
                self._pass_last_seen = now
                self._pass_min_z_cm = min(self._pass_min_z_cm, pass_car.z_cm)

            clear_for = now - self._pass_last_seen
            # Require the overtaken car to disappear from our right-side FOV and stay clear
            # for pass_clear_sec so our full car body clears its front bumper before merging.
            body_cleared = (pass_car is None) and (clear_for >= cfg.pass_clear_sec)
            timed_out = (
                elapsed >= cfg.pass_max_sec
                and (pass_car is None or pass_car.z_cm > 22.0 or elapsed >= cfg.pass_max_sec + 2.5)
            )
            if (elapsed >= cfg.pass_min_sec and body_cleared) or timed_out:
                self._enter("CHANGE_RIGHT", now)
                reason = "merging right"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
                return BehaviorDecision("CHANGE_RIGHT", cmd, nominal_off, reason, pass_car or lead_car, active_light, ped)
            if pass_car is not None:
                reason = f"passing car {pass_car.z_cm:.0f}cm"
            else:
                reason = f"clearing pass {clear_for:.1f}s"
            cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
            return BehaviorDecision(self.state, cmd, cfg.left_lane_offset_ch, reason, pass_car or lead_car, active_light, ped)

        if self.state == "CHANGE_RIGHT":
            # Safety guard: if the overtaken car is still close in the right lane,
            # pull back into PASSING instead of cutting into it.
            side_car = self._pick_passing_car(obj_perc, perc, max_z_cm=22.0)
            if side_car is not None and (now - self._overtake_started_at) < (cfg.pass_max_sec + 3.0):
                self._pass_last_seen = now
                self._pass_min_z_cm = min(self._pass_min_z_cm, side_car.z_cm)
                self._enter("PASSING", now)
                reason = f"hold left car {side_car.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
                return BehaviorDecision("PASSING", cmd, cfg.left_lane_offset_ch, reason, side_car, active_light, ped)
            if elapsed >= cfg.lane_change_sec:
                self._overtake_cooldown_until = now + cfg.overtake_cooldown_sec
                self._follow_since = None
                self._enter("CRUISE", now)
                reason = "merged right"
            else:
                reason = f"merging right {elapsed:.1f}s"
            cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
            return BehaviorDecision(self.state, cmd, nominal_off, reason, side_car or lead_car, active_light, ped)

        if self.state == "ABORT_PASS":
            if elapsed >= 0.6:
                self._enter("FOLLOW", now)
            reason = "returning right"
            cmd = self._override_cmd(base_cmd, base_cmd.steering, min(base_cmd.throttle, THROTTLE_STOP + 7), reason)
            return BehaviorDecision(self.state, cmd, nominal_off, reason, lead_car, active_light, ped)

        # CRUISE / FOLLOW transitions
        if lead_car is not None and lead_car.z_cm <= cfg.follow_trigger_cm:
            if self.state != "FOLLOW":
                self._enter("FOLLOW", now)
                if (
                    self._follow_since is None
                    or (now - self._follow_last_seen) > cfg.follow_loss_grace_sec
                ):
                    self._follow_since = now
            elif self._follow_since is None:
                self._follow_since = now
            self._follow_last_seen = now

            follow_time = now - self._follow_since
            close_follow = lead_car.z_cm <= cfg.follow_slow_cm
            road_ok = self._road_ok_for_overtake(perc, now, allow_close_fallback=close_follow)
            can_overtake = (
                self.overtake_enabled
                and self.lane_mode == "right"
                and not cfg.narrow_for_overtake
                and not left_lane_blocked
                and now >= self._overtake_cooldown_until
                and follow_time >= cfg.overtake_wait_sec
                and lead_car.z_cm >= cfg.follow_emergency_cm
                and road_ok
            )
            if can_overtake:
                self._hold_since = None
                self._enter("CHANGE_LEFT", now)
                self._overtake_started_at = now
                self._pass_last_seen = now
                self._pass_min_z_cm = lead_car.z_cm
                reason = f"overtake car {lead_car.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, reason)
                return BehaviorDecision("CHANGE_LEFT", cmd, cfg.left_lane_offset_ch, reason, lead_car, active_light, ped)

            if lead_car.z_cm <= cfg.follow_emergency_cm:
                if self._hold_since is None:
                    self._hold_since = now
                if (
                    self.overtake_enabled
                    and self.lane_mode == "right"
                    and not cfg.narrow_for_overtake
                    and not left_lane_blocked
                    and now >= self._overtake_cooldown_until
                    and (now - self._hold_since) >= cfg.overtake_stuck_sec
                    and self._road_ok_for_overtake(perc, now, allow_close_fallback=True)
                ):
                    self._hold_since = None
                    self._enter("OVERTAKE_BACKOFF", now)
                    reason = f"backoff car {lead_car.z_cm:.0f}cm"
                    cmd = self._override_cmd(base_cmd, CENTER, cfg.backoff_throttle, reason)
                    return BehaviorDecision("OVERTAKE_BACKOFF", cmd, nominal_off, reason, lead_car, active_light, ped)
                thr = THROTTLE_STOP
                if cfg.narrow_for_overtake:
                    reason = f"hold car {lead_car.z_cm:.0f}cm (narrow road)"
                elif left_lane_blocked:
                    reason = f"hold car {lead_car.z_cm:.0f}cm (left car {left_lane_car.z_cm:.0f}cm)"
                else:
                    reason = f"hold car {lead_car.z_cm:.0f}cm"
                cmd = self._override_cmd(base_cmd, CENTER, thr, reason)
                return BehaviorDecision("FOLLOW", cmd, nominal_off, reason, lead_car, active_light, ped)
            else:
                self._hold_since = None
                if lead_car.z_cm <= cfg.follow_slow_cm:
                    thr = min(base_cmd.throttle, THROTTLE_STOP + 7)
                    if cfg.narrow_for_overtake:
                        reason = f"follow slow {lead_car.z_cm:.0f}cm (narrow road)"
                    elif left_lane_blocked:
                        reason = f"wait left car {left_lane_car.z_cm:.0f}cm"
                    else:
                        reason = f"follow slow {lead_car.z_cm:.0f}cm"
                else:
                    thr = min(base_cmd.throttle, THROTTLE_STOP + 11)
                    reason = f"follow {lead_car.z_cm:.0f}cm"
            cmd = self._override_cmd(base_cmd, base_cmd.steering, thr, reason)
            return BehaviorDecision("FOLLOW", cmd, nominal_off, reason, lead_car, active_light, ped)

        self._hold_since = None
        if (now - self._follow_last_seen) > cfg.follow_loss_grace_sec:
            self._follow_since = None
        if self.state != "CRUISE":
            self._enter("CRUISE", now)
        lane_txt = "right lane" if self.lane_mode == "right" else "center"
        cmd = self._override_cmd(base_cmd, base_cmd.steering, base_cmd.throttle, lane_txt)
        return BehaviorDecision("CRUISE", cmd, nominal_off, lane_txt, lead_car, active_light, ped)
