"""Standalone opaque bird's-eye minimap and telemetry/feedback window.

Shared by both ``drive_white.py`` and ``drive_black.py``.  Displays a larger,
fully opaque bird's-eye view in its own OpenCV window with real-time telemetry
and live diagnostic feedback during a run, followed by a post-run summary
screen and console report when the run ends.

This module is strictly read-only with respect to perception and control: it
never modifies driving commands, steering, throttle, or decision-making state.
"""
from __future__ import annotations

import math
import textwrap
from collections import deque
from typing import Any

import cv2
import numpy as np


# Visual colour palette (BGR) — true black / graphite instrument ramp
BG_CANVAS = (6, 6, 7)
BG_HEADER = (9, 9, 11)
BG_MAP = (10, 10, 12)
BG_ROAD = (20, 20, 24)
BG_CARD = (16, 16, 19)
BORDER_SUBTLE = (36, 36, 42)
BORDER_STRONG = (58, 58, 66)

TEXT_PRIMARY = (240, 240, 244)
TEXT_MUTED = (164, 164, 174)
TEXT_DIM = (104, 104, 114)

STATE_COLOURS: dict[str, tuple[int, int, int]] = {
    "TRACK": (115, 220, 125),
    "COAST": (70, 195, 235),
    "SEEK": (210, 195, 85),
    "MEMORY": (215, 145, 225),
    "RECOVER": (210, 130, 215),
    "SEARCH": (70, 150, 235),
    "BACKUP": (65, 120, 235),
    "LOST": (85, 85, 230),
    "NO FRAME": (85, 85, 230),
    "DISARMED": (140, 140, 150),
    "SCANNING": (70, 195, 235),
}

LOST_STATES = frozenset({"COAST", "SEEK", "RECOVER", "SEARCH", "BACKUP", "LOST"})


class Minimap:
    """Separate, larger, opaque bird's-eye minimap with live and post-run feedback."""

    def __init__(
        self,
        *,
        period: float = 1.8,
        road_half_width: float = 3.3,
        lookahead: float = 3.6,
        recover_range: float = 2.88,
        center_steer: int = 0x70,
        steer_lock_ticks: int = 96,
        throttle_stop: int = 0x80,
        window_name: str = "Minimap",
        mode_label: str = "White Dashes",
        show_paint_feedback: bool = True,
        width: int = 560,
        map_height: int = 396,
    ) -> None:
        self.period = float(period)
        self.road_half_width = float(road_half_width)
        self.lookahead = float(lookahead)
        self.recover_range = float(recover_range)
        self.center_steer = int(center_steer)
        self.steer_lock_ticks = max(1, int(steer_lock_ticks))
        self.throttle_stop = int(throttle_stop)
        self.window_name = window_name
        self.mode_label = mode_label
        self.show_paint_feedback = show_paint_feedback

        self.width = int(width)
        self.header_height = 50
        self.map_height = int(map_height)
        self.legend_height = 24
        self.panel_height = 246
        self.total_height = (
            self.header_height
            + self.map_height
            + self.legend_height
            + self.panel_height
        )

        self._window_created = False
        self.last_image: np.ndarray | None = None
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Clear accumulated telemetry for a fresh run."""
        self.total_frames = 0
        self.armed_frames = 0
        self.first_t: float | None = None
        self.last_t: float | None = None
        self._prev_t: float | None = None
        self._prev_state: str | None = None

        self.armed_duration = 0.0
        self.state_counts: dict[str, int] = {}
        self.state_time: dict[str, float] = {}

        self._recent_track: deque[bool] = deque(maxlen=60)
        self._proc_ms_samples: list[float] = []
        self._fps_samples: list[float] = []

        self.chain_sum = 0
        self.dashes_sum = 0
        self.contrast_sum = 0.0
        self.contrast_frames = 0
        self.max_abs_curvature = 0.0
        self.max_abs_turn_deg = 0.0

        self.abs_steer_sum = 0.0
        self.max_abs_steer = 0.0
        self.full_lock_frames = 0
        self.throttle_delta_sum = 0.0

        self.blocked_frames = 0
        self.paint_reject_frames = 0
        self.paint_reject_total = 0

        self.loss_episodes = 0
        self._loss_start_t: float | None = None
        self.loss_durations: list[float] = []
        self.backup_events = 0
        self.recover_events = 0
        self.last_gain = 0.0
        self.last_line_mode = "-"
        self.last_speed_shift = 0
        self.last_trim = 0

    # ------------------------------------------------------------------ update
    def update(
        self,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
        *,
        show_window: bool = True,
    ) -> np.ndarray | None:
        """Record per-frame metrics and optionally render + show the minimap window."""
        self.record_metrics(perc, cmd, info, now)
        if not show_window:
            return None
        canvas = self.render(perc, cmd, info, now)
        self.last_image = canvas
        self._show(canvas)
        return canvas

    def _show(self, canvas: np.ndarray) -> None:
        if not self._window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            self._window_created = True
        cv2.imshow(self.window_name, canvas)

    def record_metrics(
        self,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> None:
        """Update run-level and rolling statistics from the current frame."""
        if self.first_t is None:
            self.first_t = now
        dt = 0.0
        if self._prev_t is not None:
            raw_dt = now - self._prev_t
            if 0.0 <= raw_dt <= 1.0:
                dt = raw_dt
        self._prev_t = now
        self.last_t = now

        state = getattr(cmd, "state", "UNKNOWN")
        self.total_frames += 1
        self.state_counts[state] = self.state_counts.get(state, 0) + 1
        self.state_time[state] = self.state_time.get(state, 0.0) + dt

        armed = state not in ("DISARMED", "SCANNING")
        if armed:
            self.armed_frames += 1
            self.armed_duration += dt
            self._recent_track.append(state == "TRACK")

            trim_val = int(info.get("trim", 0))
            straight = self.center_steer + trim_val
            steer_off = abs(int(cmd.steering) - straight)
            self.abs_steer_sum += steer_off
            if steer_off > self.max_abs_steer:
                self.max_abs_steer = float(steer_off)
            if steer_off >= 0.92 * self.steer_lock_ticks:
                self.full_lock_frames += 1
            self.throttle_delta_sum += max(0, int(cmd.throttle) - self.throttle_stop)

            # Track line-loss episodes and recovery milestones
            if state in LOST_STATES:
                if self._loss_start_t is None:
                    self._loss_start_t = now
                    self.loss_episodes += 1
            elif self._loss_start_t is not None:
                loss_dur = max(0.0, now - self._loss_start_t)
                self.loss_durations.append(loss_dur)
                if loss_dur >= 0.40:
                    print(
                        f"[Minimap] Re-acquired line ({state}) after {loss_dur:.2f}s "
                        f"(episode #{self.loss_episodes})"
                    )
                self._loss_start_t = None

            if state == "BACKUP" and self._prev_state != "BACKUP":
                self.backup_events += 1
                print(
                    f"[Minimap] Three-point backup #{self.backup_events} started "
                    f"at t={self._elapsed(now):.1f}s"
                )
            elif state == "RECOVER" and self._prev_state != "RECOVER":
                self.recover_events += 1
            elif state == "LOST" and self._prev_state != "LOST":
                print(f"[Minimap] Car entered LOST (stopped) at t={self._elapsed(now):.1f}s")
            elif state == "NO FRAME" and self._prev_state != "NO FRAME":
                print(f"[Minimap] Camera stall (NO FRAME) at t={self._elapsed(now):.1f}s")
        else:
            # Close any open loss episode if user disarmed
            if self._loss_start_t is not None:
                self.loss_durations.append(max(0.0, now - self._loss_start_t))
                self._loss_start_t = None

        if self._prev_state == "DISARMED" and armed:
            print(f"[Minimap] Car ARMED at t={self._elapsed(now):.1f}s ({self.mode_label})")
        elif self._prev_state is not None and self._prev_state != "DISARMED" and not armed:
            print(f"[Minimap] Car DISARMED at t={self._elapsed(now):.1f}s")
        self._prev_state = state

        # Perception stats
        if perc is not None:
            self.chain_sum += int(perc.n_chain)
            self.dashes_sum += len(perc.dashes)
            if perc.contrast > 0:
                self.contrast_sum += float(perc.contrast)
                self.contrast_frames += 1
            self.max_abs_curvature = max(self.max_abs_curvature, abs(float(perc.curvature)))
            self.max_abs_turn_deg = max(
                self.max_abs_turn_deg, abs(math.degrees(float(perc.turn_ahead)))
            )
            self._proc_ms_samples.append(float(perc.proc_ms))
            if getattr(perc, "path_blocked", False):
                self.blocked_frames += 1
            paint_rejects = sum(
                1 for _, _, reason in getattr(perc, "rejects", ())
                if reason in ("curb", "grass", "sand")
            )
            if paint_rejects > 0:
                self.paint_reject_frames += 1
                self.paint_reject_total += paint_rejects

        fps = float(info.get("fps", 0.0) or 0.0)
        if fps > 0.0:
            self._fps_samples.append(fps)
        self.last_gain = float(info.get("gain", 0.0) or 0.0)
        self.last_line_mode = str(info.get("line_mode", "-"))
        self.last_speed_shift = int(info.get("shift", 0) or 0)
        self.last_trim = int(info.get("trim", 0) or 0)

    def _elapsed(self, now: float | None = None) -> float:
        if self.first_t is None:
            return 0.0
        end = self.last_t if now is None else now
        if end is None:
            return 0.0
        return max(0.0, end - self.first_t)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        mins = int(seconds // 60)
        rem = seconds - mins * 60
        return f"{mins:02d}:{rem:04.1f}"

    # ------------------------------------------------------------------ live feedback
    def _live_feedback(
        self,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> tuple[str, str, tuple[int, int, int]]:
        """Return (tag, message, accent_bgr) for the live feedback card."""
        state = getattr(cmd, "state", "UNKNOWN")
        if state == "SCANNING":
            return (
                "CALIBRATING",
                "Scanning road and dash colours ahead. Hold car on path until locked.",
                STATE_COLOURS["SCANNING"],
            )
        if state == "DISARMED":
            return (
                "STANDBY",
                "Car is disarmed. Click either window and press A to arm.",
                STATE_COLOURS["DISARMED"],
            )
        if state == "NO FRAME":
            return (
                "STALL",
                "Camera stream stalled - car stopped safely until frames resume.",
                STATE_COLOURS["NO FRAME"],
            )
        if state == "BACKUP":
            return (
                "MANEUVER",
                f"Executing 3-point backup #{self.backup_events} to re-align with the turn.",
                STATE_COLOURS["BACKUP"],
            )
        if state == "LOST":
            return (
                "STOPPED",
                "Line lost beyond search limit. Reposition or press X to disarm.",
                STATE_COLOURS["LOST"],
            )
        if state == "SEARCH":
            lost_sec = (now - self._loss_start_t) if self._loss_start_t is not None else 0.0
            return (
                "SEARCHING",
                f"No path visible ({lost_sec:.1f}s) - turning hard to re-acquire line.",
                STATE_COLOURS["SEARCH"],
            )
        if state == "RECOVER":
            return (
                "RECOVERY",
                "Sideways dashes at bottom of view - holding full lock through corner.",
                STATE_COLOURS["RECOVER"],
            )
        if state == "MEMORY":
            return (
                "MEMORY",
                "Live chain lost - following remembered dash path from local map.",
                STATE_COLOURS["MEMORY"],
            )
        if state == "SEEK":
            return (
                "SEEKING",
                "Chain broken - steering toward nearest reachable dash to rebuild path.",
                STATE_COLOURS["SEEK"],
            )
        if state == "COAST":
            return (
                "COASTING",
                "Brief line drop - holding previous steering while waiting for dashes.",
                STATE_COLOURS["COAST"],
            )

        # TRACK state: highlight useful perception / performance cues
        if perc is not None:
            if getattr(perc, "path_blocked", False):
                return (
                    "CAUTION",
                    "Aiming curve clips off-road paint (curb/grass/sand).",
                    (0, 165, 255),
                )
            if 0.0 < perc.contrast < 1.9:
                return (
                    "LOW CONTRAST",
                    f"Dash contrast is low ({perc.contrast:.2f}) - check lighting or glare.",
                    (0, 210, 255),
                )
            if perc.proc_ms > 35.0:
                return (
                    "LATENCY",
                    f"Frame processing is slow ({perc.proc_ms:.1f}ms) - watch responsiveness.",
                    (0, 190, 255),
                )
            if perc.n_chain <= 2:
                return (
                    "SHORT CHAIN",
                    f"Only {perc.n_chain} dashes chained - approaching sharp bend or occlusion.",
                    (0, 230, 255),
                )
            turn_deg = abs(math.degrees(float(perc.turn_ahead)))
            if turn_deg >= 35.0:
                side = "right" if perc.turn_ahead > 0 else "left"
                return (
                    "SHARP TURN",
                    f"Tight {side} corner ahead ({turn_deg:.0f} deg, {perc.n_chain} dashes chained).",
                    (80, 235, 190),
                )
            return (
                "SMOOTH",
                f"Tracking cleanly: {perc.n_chain} dashes chained, contrast {perc.contrast:.2f}.",
                STATE_COLOURS["TRACK"],
            )

        return ("ACTIVE", str(getattr(cmd, "detail", "")), TEXT_PRIMARY)

    # ------------------------------------------------------------------ rendering (live)
    def render(
        self,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> np.ndarray:
        """Render the complete opaque minimap window image."""
        w = self.width
        canvas = np.full((self.total_height, w, 3), BG_CANVAS, np.uint8)

        self._draw_header(canvas, cmd, info, now)
        map_top = self.header_height
        self._draw_map(canvas, map_top, perc, cmd, info)
        legend_top = map_top + self.map_height
        self._draw_legend(canvas, legend_top)
        panel_top = legend_top + self.legend_height
        self._draw_telemetry_panel(canvas, panel_top, perc, cmd, info, now)

        return canvas

    def _draw_header(
        self,
        canvas: np.ndarray,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> None:
        w = self.width
        h = self.header_height
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), BG_HEADER, -1)
        cv2.line(canvas, (0, h - 1), (w - 1, h - 1), BORDER_SUBTLE, 1)

        state = getattr(cmd, "state", "UNKNOWN")
        scol = STATE_COLOURS.get(state, TEXT_PRIMARY)

        # State badge pill
        badge_w = 108
        cv2.rectangle(canvas, (10, 10), (10 + badge_w, h - 10), scol, -1)
        txt_col = (12, 14, 18) if sum(scol) > 300 else (245, 245, 245)
        (tw, th), _ = cv2.getTextSize(state, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        tx = 10 + max(4, (badge_w - tw) // 2)
        ty = 10 + (h - 20 + th) // 2 - 1
        cv2.putText(canvas, state, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, txt_col, 2, cv2.LINE_AA)

        # Title & mode
        cv2.putText(
            canvas,
            f"BIRD'S-EYE MINIMAP",
            (130, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            self.mode_label.upper(),
            (130, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # Right side: elapsed timer + FPS
        elapsed_str = self._fmt_time(self._elapsed(now))
        fps = float(info.get("fps", 0.0) or 0.0)
        fps_str = f"{fps:4.1f} fps" if fps > 0 else "offline"
        cv2.putText(
            canvas,
            f"TIME {elapsed_str}",
            (w - 148, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{fps_str}  #{self.total_frames}",
            (w - 148, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

    def draw_embedded_map(
        self,
        roi: np.ndarray,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> None:
        """Draw the 2D bird's-eye map into an arbitrary-sized ROI for unified layouts."""
        h, w = roi.shape[:2]
        roi[:] = BG_MAP
        if h < 48 or w < 120:
            return

        p = self.period
        z_span = 5.0 * p
        pad_top = 16
        pad_bot = 20
        usable_h = max(40, h - pad_top - pad_bot)
        scale = usable_h / z_span
        origin_x = w * 0.5
        origin_y = h - pad_bot

        def px(X: float, Z: float) -> tuple[int, int]:
            return int(round(origin_x + X * scale)), int(round(origin_y - Z * scale))

        # Road corridor shading
        left_edge_x = px(-self.road_half_width, 0.0)[0]
        right_edge_x = px(self.road_half_width, 0.0)[0]
        cv2.rectangle(roi, (left_edge_x, 0), (right_edge_x, h - 1), BG_ROAD, -1)

        # Horizontal period grid lines (1P..5P)
        for k in range(1, 6):
            gy = px(0.0, k * p)[1]
            if 0 <= gy < h:
                cv2.line(roi, (0, gy), (w - 1, gy), (26, 26, 30), 1)
                cv2.putText(
                    roi,
                    f"{k}P",
                    (12, max(12, gy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    TEXT_DIM,
                    1,
                    cv2.LINE_AA,
                )

        # Road edge hairlines and center axis
        for x_edge, label in ((-self.road_half_width, "L edge"), (self.road_half_width, "R edge")):
            ex = px(x_edge, 0.0)[0]
            cv2.line(roi, (ex, 0), (ex, h - 1), (56, 44, 44), 1)
            cv2.putText(
                roi,
                label,
                (ex + (6 if x_edge < 0 else -44), h - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                TEXT_DIM,
                1,
                cv2.LINE_AA,
            )
        cx = int(round(origin_x))
        cv2.line(roi, (cx, 0), (cx, h - 1), (32, 32, 38), 1)

        # Recover & Lookahead arcs
        car_pt = px(0.0, 0.0)
        rec_r = int(round(self.recover_range * scale))
        if rec_r > 4:
            cv2.ellipse(roi, car_pt, (rec_r, rec_r), 0, 180, 360, (78, 46, 82), 1, cv2.LINE_AA)
            cv2.putText(
                roi,
                "Rec",
                (car_pt[0] - rec_r + 4, car_pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (125, 86, 130),
                1,
                cv2.LINE_AA,
            )
        la_r = int(round(self.lookahead * scale))
        if la_r > 4:
            cv2.ellipse(roi, car_pt, (la_r, la_r), 0, 180, 360, (54, 58, 68), 1, cv2.LINE_AA)
            cv2.putText(
                roi,
                "La",
                (car_pt[0] + int(la_r * 0.72), car_pt[1] - int(la_r * 0.68)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                TEXT_DIM,
                1,
                cv2.LINE_AA,
            )

        # Predicted pursuit curvature arc
        if perc is not None and perc.target is not None:
            k_curv = float(perc.curvature)
            arc_len = min(self.lookahead * 1.15, math.hypot(perc.target[0], perc.target[1]) + 0.3 * p)
            arc_pts = []
            steps = 24
            for i in range(steps + 1):
                s = arc_len * (i / steps)
                if abs(k_curv) < 1e-3:
                    ax, az = 0.0, s
                else:
                    ang = s * k_curv
                    ax = (1.0 - math.cos(ang)) / k_curv
                    az = math.sin(ang) / k_curv
                arc_pts.append(px(ax, az))
            if len(arc_pts) >= 2:
                cv2.polylines(roi, [np.array(arc_pts, np.int32)], False, (235, 180, 70), 2, cv2.LINE_AA)

        # Optional local rolling dash memory ("ghost" path + rings) drawn beneath live dashes
        mem_on = bool(info.get("map_memory", False))
        if mem_on:
            mem_poly = info.get("map_memory_path")
            if mem_poly is not None and len(mem_poly) >= 2:
                mpts = np.array([px(float(pt[0]), float(pt[1])) for pt in mem_poly], np.int32)
                cv2.polylines(roi, [mpts], False, (165, 105, 185), 1, cv2.LINE_AA)
            for mx, mz, age_frac in info.get("map_memory_points") or ():
                fade = float(np.clip(1.0 - 0.60 * float(age_frac), 0.35, 1.0))
                col = (int(215 * fade), int(145 * fade), int(225 * fade))
                cv2.circle(roi, px(float(mx), float(mz)), 6, col, 1, cv2.LINE_AA)

        if perc is not None:
            chain_ids = {id(d) for d in perc.chain}
            for d in perc.dashes:
                if id(d) in chain_ids:
                    continue
                pt = px(d.X, d.Z)
                if getattr(d, "reachable", True):
                    cv2.circle(roi, pt, 4, (70, 195, 235), -1, cv2.LINE_AA)
                else:
                    cv2.circle(roi, pt, 4, (92, 92, 100), 1, cv2.LINE_AA)
                    cv2.drawMarker(roi, pt, (92, 92, 100), cv2.MARKER_TILTED_CROSS, 6, 1)

            if len(perc.path) >= 2:
                pts = np.array([px(float(pt[0]), float(pt[1])) for pt in perc.path], np.int32)
                cv2.polylines(roi, [pts], False, (115, 220, 125), 2, cv2.LINE_AA)

            for d in perc.chain:
                pt = px(d.X, d.Z)
                if getattr(d, "oriented", False):
                    tick = 0.28 * p
                    p1 = px(d.X - d.ux * tick, d.Z - d.uz * tick)
                    p2 = px(d.X + d.ux * tick, d.Z + d.uz * tick)
                    cv2.line(roi, p1, p2, (190, 240, 195), 2, cv2.LINE_AA)
                cv2.circle(roi, pt, 5, (115, 220, 125), -1, cv2.LINE_AA)
                cv2.circle(roi, pt, 5, (230, 240, 232), 1, cv2.LINE_AA)

            if perc.target is not None:
                tgt_pt = px(float(perc.target[0]), float(perc.target[1]))
                cv2.line(roi, car_pt, tgt_pt, (70, 70, 175), 1, cv2.LINE_AA)
                cv2.drawMarker(roi, tgt_pt, (85, 85, 235), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
                tx_p = perc.target[0] / p
                tz_p = perc.target[1] / p
                label = f"({tx_p:+.1f}P, {tz_p:.1f}P)"
                lx = min(max(8, tgt_pt[0] + 10), w - 104)
                ly = min(max(16, tgt_pt[1] - 6), h - 8)
                cv2.putText(roi, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 130, 235), 1, cv2.LINE_AA)

        # Car icon + live steering needle
        trim_val = int(info.get("trim", 0))
        straight = self.center_steer + trim_val
        steer_norm = float(np.clip((int(cmd.steering) - straight) / float(self.steer_lock_ticks), -1.0, 1.0))
        steer_ang = steer_norm * math.radians(40.0)
        needle_len = 0.72 * p
        needle_tip = px(math.sin(steer_ang) * needle_len, math.cos(steer_ang) * needle_len)
        cv2.arrowedLine(roi, car_pt, needle_tip, (235, 180, 70), 2, cv2.LINE_AA, tipLength=0.28)
        car_poly = np.array(
            [px(-0.24 * p, -0.05 * p), px(0.24 * p, -0.05 * p), px(0.0, 0.44 * p)],
            np.int32,
        )
        cv2.fillPoly(roi, [car_poly], (238, 238, 242))
        cv2.polylines(roi, [car_poly], True, (24, 24, 28), 1, cv2.LINE_AA)

        # Quiet top-left inline legend (4px grid)
        legend_items = [
            ((115, 220, 125), "Path"),
            ((70, 195, 235), "Dash"),
            ((85, 85, 235), "Target"),
            ((235, 180, 70), "Arc"),
        ]
        if mem_on:
            legend_items.append(((215, 145, 225), "Mem"))
        lx = 12
        ly = 16
        cv2.putText(roi, "2D map", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_PRIMARY, 1, cv2.LINE_AA)
        lx += 60
        for col, name in legend_items:
            cv2.circle(roi, (lx + 3, ly - 4), 3, col, -1, cv2.LINE_AA)
            cv2.putText(roi, name, (lx + 10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            lx += tw + 20

        # Quiet top-right live feedback & run-health summary
        tag, fb_msg, accent = self._live_feedback(perc, cmd, info, now)
        track_frames = self.state_counts.get("TRACK", 0)
        track_pct = (100.0 * track_frames / self.armed_frames) if self.armed_frames > 0 else 0.0
        n_chain = perc.n_chain if perc is not None else 0
        n_dashes = len(perc.dashes) if perc is not None else 0
        stat_str = f"Dashes {n_chain}/{n_dashes}   Track {track_pct:4.0f}%   Losses {self.loss_episodes}"
        (sw, _), _ = cv2.getTextSize(stat_str, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
        cv2.putText(roi, stat_str, (max(12, w - sw - 12), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)

        # Compact single-line live feedback pill at bottom-right
        fb_short = fb_msg if len(fb_msg) <= 58 else fb_msg[:55] + "..."
        (fw, _), _ = cv2.getTextSize(fb_short, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        fx0 = max(12, w - fw - 28)
        if fx0 > right_edge_x + 8 or w < 640:
            cv2.circle(roi, (fx0 + 6, h - 12), 3, accent, -1, cv2.LINE_AA)
            cv2.putText(roi, fb_short, (fx0 + 14, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)

    def _draw_map(
        self,
        canvas: np.ndarray,
        y0: int,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
    ) -> None:
        w = self.width
        h = self.map_height
        roi = canvas[y0 : y0 + h, 0:w]
        roi[:] = BG_MAP

        p = self.period
        z_span = 5.0 * p
        pad_top = 18
        pad_bot = 28
        usable_h = max(100, h - pad_top - pad_bot)
        # Keep 1:1 isotropic ground aspect ratio (sx == sz)
        scale = usable_h / z_span
        origin_x = w * 0.5
        origin_y = h - pad_bot

        def px(X: float, Z: float) -> tuple[int, int]:
            return int(round(origin_x + X * scale)), int(round(origin_y - Z * scale))

        # Nominal straight road corridor shading
        left_edge_x = px(-self.road_half_width, 0.0)[0]
        right_edge_x = px(self.road_half_width, 0.0)[0]
        cv2.rectangle(roi, (left_edge_x, 0), (right_edge_x, h - 1), BG_ROAD, -1)

        # Horizontal period grid lines (1P..5P)
        for k in range(1, 6):
            z = k * p
            gy = px(0.0, z)[1]
            if 0 <= gy < h:
                cv2.line(roi, (0, gy), (w - 1, gy), (48, 52, 62), 1)
                cv2.putText(
                    roi,
                    f"{k}P",
                    (8, max(12, gy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    TEXT_DIM,
                    1,
                    cv2.LINE_AA,
                )

        # Road edge lines and center axis
        for x_edge, label in ((-self.road_half_width, "L edge"), (self.road_half_width, "R edge")):
            ex = px(x_edge, 0.0)[0]
            cv2.line(roi, (ex, 0), (ex, h - 1), (118, 76, 72), 1)
            cv2.putText(
                roi,
                label,
                (ex + (5 if x_edge < 0 else -44), h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (175, 128, 120),
                1,
                cv2.LINE_AA,
            )
        cx = int(round(origin_x))
        cv2.line(roi, (cx, 0), (cx, h - 1), (56, 62, 74), 1)

        # Recover range arc & Lookahead circle
        car_pt = px(0.0, 0.0)
        rec_r = int(round(self.recover_range * scale))
        if rec_r > 4:
            cv2.ellipse(roi, car_pt, (rec_r, rec_r), 0, 180, 360, (130, 58, 130), 1, cv2.LINE_AA)
            cv2.putText(
                roi,
                "REC",
                (car_pt[0] + int(rec_r * 0.72), car_pt[1] - int(rec_r * 0.68)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (170, 90, 170),
                1,
                cv2.LINE_AA,
            )

        la_r = int(round(self.lookahead * scale))
        if la_r > 4:
            cv2.ellipse(roi, car_pt, (la_r, la_r), 0, 180, 360, (92, 98, 112), 1, cv2.LINE_AA)
            cv2.putText(
                roi,
                "LA",
                (car_pt[0] + int(la_r * 0.74), car_pt[1] - int(la_r * 0.68)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (140, 148, 165),
                1,
                cv2.LINE_AA,
            )

        # Predicted pursuit curvature arc from car origin
        if perc is not None and perc.target is not None:
            k_curv = float(perc.curvature)
            arc_len = min(self.lookahead * 1.15, math.hypot(perc.target[0], perc.target[1]) + 0.3 * p)
            arc_pts = []
            steps = 24
            for i in range(steps + 1):
                s = arc_len * (i / steps)
                if abs(k_curv) < 1e-3:
                    ax, az = 0.0, s
                else:
                    ang = s * k_curv
                    ax = (1.0 - math.cos(ang)) / k_curv
                    az = math.sin(ang) / k_curv
                arc_pts.append(px(ax, az))
            if len(arc_pts) >= 2:
                cv2.polylines(
                    roi,
                    [np.array(arc_pts, np.int32)],
                    False,
                    (255, 165, 95),
                    2,
                    cv2.LINE_AA,
                )

        # Optional local rolling dash memory ("ghost" path + rings) drawn beneath live dashes
        mem_on = bool(info.get("map_memory", False))
        if mem_on:
            mem_poly = info.get("map_memory_path")
            if mem_poly is not None and len(mem_poly) >= 2:
                mpts = np.array([px(float(pt[0]), float(pt[1])) for pt in mem_poly], np.int32)
                cv2.polylines(roi, [mpts], False, (165, 105, 185), 1, cv2.LINE_AA)
            for mx, mz, age_frac in info.get("map_memory_points") or ():
                fade = float(np.clip(1.0 - 0.60 * float(age_frac), 0.35, 1.0))
                col = (int(215 * fade), int(145 * fade), int(225 * fade))
                cv2.circle(roi, px(float(mx), float(mz)), 6, col, 1, cv2.LINE_AA)

        if perc is not None:
            chain_ids = {id(d) for d in perc.chain}

            # All detected dashes (distinguish reachable vs blocked)
            for d in perc.dashes:
                if id(d) in chain_ids:
                    continue
                pt = px(d.X, d.Z)
                if getattr(d, "reachable", True):
                    cv2.circle(roi, pt, 5, (0, 200, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(roi, pt, 4, (115, 115, 120), 1, cv2.LINE_AA)
                    cv2.drawMarker(roi, pt, (115, 115, 120), cv2.MARKER_TILTED_CROSS, 7, 1)

            # Fitted path polyline
            if len(perc.path) >= 2:
                pts = np.array([px(float(pt[0]), float(pt[1])) for pt in perc.path], np.int32)
                cv2.polylines(roi, [pts], False, (40, 235, 100), 3, cv2.LINE_AA)

            # Chained dashes (with orientation tick if oriented)
            for d in perc.chain:
                pt = px(d.X, d.Z)
                if getattr(d, "oriented", False):
                    tick = 0.28 * p
                    p1 = px(d.X - d.ux * tick, d.Z - d.uz * tick)
                    p2 = px(d.X + d.ux * tick, d.Z + d.uz * tick)
                    cv2.line(roi, p1, p2, (200, 255, 210), 2, cv2.LINE_AA)
                cv2.circle(roi, pt, 6, (40, 255, 95), -1, cv2.LINE_AA)
                cv2.circle(roi, pt, 6, (235, 245, 235), 1, cv2.LINE_AA)

            # Target aiming line & crosshair
            if perc.target is not None:
                tgt_pt = px(float(perc.target[0]), float(perc.target[1]))
                cv2.line(roi, car_pt, tgt_pt, (70, 70, 205), 1, cv2.LINE_AA)
                cv2.drawMarker(roi, tgt_pt, (55, 55, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
                tx_p = perc.target[0] / p
                tz_p = perc.target[1] / p
                label = f"({tx_p:+.1f}P, {tz_p:.1f}P)"
                lx = min(max(8, tgt_pt[0] + 10), w - 108)
                ly = min(max(18, tgt_pt[1] - 8), h - 10)
                cv2.putText(
                    roi,
                    label,
                    (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (120, 120, 255),
                    1,
                    cv2.LINE_AA,
                )

            if getattr(perc, "path_blocked", False):
                cv2.rectangle(roi, (w - 134, 8), (w - 8, 30), (35, 35, 165), -1)
                cv2.putText(
                    roi,
                    "PATH BLOCKED",
                    (w - 126, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Car icon + live steering needle at (0, 0)
        trim_val = int(info.get("trim", 0))
        straight = self.center_steer + trim_val
        steer_norm = float(np.clip((int(cmd.steering) - straight) / float(self.steer_lock_ticks), -1.0, 1.0))
        steer_ang = steer_norm * math.radians(40.0)
        needle_len = 0.72 * p
        needle_tip = px(math.sin(steer_ang) * needle_len, math.cos(steer_ang) * needle_len)
        cv2.arrowedLine(roi, car_pt, needle_tip, (255, 230, 40), 2, cv2.LINE_AA, tipLength=0.28)

        car_poly = np.array(
            [px(-0.24 * p, -0.05 * p), px(0.24 * p, -0.05 * p), px(0.0, 0.44 * p)],
            np.int32,
        )
        cv2.fillPoly(roi, [car_poly], (245, 245, 245))
        cv2.polylines(roi, [car_poly], True, (30, 34, 42), 1, cv2.LINE_AA)

        # Bottom border of map
        cv2.line(roi, (0, h - 1), (w - 1, h - 1), BORDER_SUBTLE, 1)

    def _draw_legend(self, canvas: np.ndarray, y0: int) -> None:
        w = self.width
        h = self.legend_height
        cv2.rectangle(canvas, (0, y0), (w - 1, y0 + h - 1), BG_HEADER, -1)
        cv2.line(canvas, (0, y0 + h - 1), (w - 1, y0 + h - 1), BORDER_SUBTLE, 1)

        items = [
            ((40, 255, 95), "Chain/Path"),
            ((0, 200, 255), "Dash"),
            ((55, 55, 255), "Target"),
            ((255, 165, 95), "Pursuit Arc"),
            ((255, 230, 40), "Steer"),
        ]
        if self.show_paint_feedback:
            items.append(((135, 135, 140), "Blocked"))

        x = 12
        cy = y0 + h // 2
        for col, label in items:
            cv2.circle(canvas, (x + 4, cy), 4, col, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                label,
                (x + 13, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            x += tw + 24

    def _draw_telemetry_panel(
        self,
        canvas: np.ndarray,
        y0: int,
        perc: Any,
        cmd: Any,
        info: dict[str, Any],
        now: float,
    ) -> None:
        w = self.width
        pad = 12

        # 1. Steering gauge row
        trim_val = int(info.get("trim", 0))
        straight = self.center_steer + trim_val
        steer_delta = int(cmd.steering) - straight
        steer_norm = float(np.clip(steer_delta / float(self.steer_lock_ticks), -1.0, 1.0))
        lock_pct = int(round(abs(steer_norm) * 100))

        gy = y0 + 18
        cv2.putText(
            canvas,
            f"STEER {int(cmd.steering):3d} ({steer_delta:+d})",
            (pad, gy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        lock_label = f"FULL LOCK ({lock_pct}%)" if lock_pct >= 95 else f"Lock {lock_pct}%"
        lock_col = (40, 180, 255) if lock_pct >= 95 else TEXT_MUTED
        cv2.putText(
            canvas,
            lock_label,
            (w - 132, gy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            lock_col,
            1,
            cv2.LINE_AA,
        )

        bar_x1, bar_x2 = 158, w - 144
        bar_y1, bar_y2 = y0 + 8, y0 + 20
        bar_mid = (bar_x1 + bar_x2) // 2
        half_w = (bar_x2 - bar_x1) // 2
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (42, 46, 56), -1)
        fill_x = int(round(bar_mid + steer_norm * half_w))
        fill_col = (40, 185, 255) if lock_pct >= 95 else (255, 210, 40)
        cv2.rectangle(canvas, (min(bar_mid, fill_x), bar_y1), (max(bar_mid, fill_x), bar_y2), fill_col, -1)
        cv2.line(canvas, (bar_mid, bar_y1 - 2), (bar_mid, bar_y2 + 2), TEXT_PRIMARY, 1)
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), BORDER_SUBTLE, 1)

        # 2. Two-column telemetry cards
        card_top = y0 + 30
        card_h = 112
        col_gap = 10
        col_w = (w - 2 * pad - col_gap) // 2
        left_x = pad
        right_x = pad + col_w + col_gap

        cv2.rectangle(canvas, (left_x, card_top), (left_x + col_w, card_top + card_h), BG_CARD, -1)
        cv2.rectangle(canvas, (left_x, card_top), (left_x + col_w, card_top + card_h), BORDER_SUBTLE, 1)
        cv2.rectangle(canvas, (right_x, card_top), (right_x + col_w, card_top + card_h), BG_CARD, -1)
        cv2.rectangle(canvas, (right_x, card_top), (right_x + col_w, card_top + card_h), BORDER_SUBTLE, 1)

        cv2.putText(canvas, "PERCEPTION", (left_x + 8, card_top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, "RUN HEALTH & CONTROL", (right_x + 8, card_top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_DIM, 1, cv2.LINE_AA)

        if perc is not None:
            n_chain = perc.n_chain
            n_dashes = len(perc.dashes)
            curv_dir = "R" if perc.curvature > 0.02 else "L" if perc.curvature < -0.02 else "-"
            turn_deg = math.degrees(float(perc.turn_ahead))
            tgt_str = (
                f"X={perc.target[0] / self.period:+.2f}P  Z={perc.target[1] / self.period:.2f}P"
                if perc.target is not None
                else "none"
            )
            left_lines = [
                f"Dashes: {n_chain} chained / {n_dashes} total",
                f"Target: {tgt_str}",
                f"Curv: {perc.curvature:+.2f} ({curv_dir})  Turn: {turn_deg:+.0f}d",
                f"Contrast: {perc.contrast:.2f}  RoadV: {perc.road_v:.0f}",
                f"Proc: {perc.proc_ms:.1f}ms"
                + (f"  PaintBlkd: {self.blocked_frames}" if self.show_paint_feedback else ""),
            ]
        else:
            left_lines = ["No perception data yet"]

        for i, line in enumerate(left_lines):
            cv2.putText(
                canvas,
                line,
                (left_x + 8, card_top + 35 + i * 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        # Right card: run health & control
        track_frames = self.state_counts.get("TRACK", 0)
        overall_track_pct = (100.0 * track_frames / self.armed_frames) if self.armed_frames > 0 else 0.0
        recent_pct = (
            (100.0 * sum(self._recent_track) / len(self._recent_track))
            if self._recent_track
            else 0.0
        )
        thr_delta = int(cmd.throttle) - self.throttle_stop
        hug_str = (
            f"{perc.hug_phase or '-'} {'L' if perc.hug_offset < 0 else 'R'}{abs(perc.hug_offset) / self.period:.1f}P"
            if perc is not None
            else "-"
        )
        right_lines = [
            f"Throttle: {int(cmd.throttle):3d} ({thr_delta:+d}) Spd {info.get('shift', 0):+d} Bst {info.get('turn_boost', 0):.0f}",
            f"Track rate: {overall_track_pct:4.1f}%  (now {recent_pct:3.0f}%)",
            f"Line losses: {self.loss_episodes}   Backups: {self.backup_events}",
            f"Line: {info.get('line_mode', '-')}  Hug: {hug_str}",
            f"Gain: {info.get('gain', 0):.0f}  Trim: {trim_val:+d}  Steady: {'ON' if info.get('steady') else 'OFF'}",
        ]
        for i, line in enumerate(right_lines):
            cv2.putText(
                canvas,
                line,
                (right_x + 8, card_top + 35 + i * 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        # 3. Live Feedback Card
        fb_top = card_top + card_h + 10
        fb_h = self.total_height - fb_top - 10
        tag, fb_msg, accent = self._live_feedback(perc, cmd, info, now)
        cv2.rectangle(canvas, (pad, fb_top), (w - pad, fb_top + fb_h), BG_CARD, -1)
        cv2.rectangle(canvas, (pad, fb_top), (pad + 5, fb_top + fb_h), accent, -1)
        cv2.rectangle(canvas, (pad, fb_top), (w - pad, fb_top + fb_h), BORDER_SUBTLE, 1)

        cv2.putText(
            canvas,
            f"LIVE FEEDBACK  [{tag}]",
            (pad + 14, fb_top + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            accent,
            1,
            cv2.LINE_AA,
        )
        wrapped_fb = textwrap.wrap(fb_msg, width=62)[:2]
        for i, line in enumerate(wrapped_fb):
            cv2.putText(
                canvas,
                line,
                (pad + 14, fb_top + 38 + i * 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        detail = str(getattr(cmd, "detail", "") or "")
        if detail:
            cv2.putText(
                canvas,
                f"Detail: {detail}"[:72],
                (pad + 14, fb_top + fb_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

    # ------------------------------------------------------------------ post-run summary
    def _finalize_open_episodes(self) -> None:
        if self._loss_start_t is not None and self.last_t is not None:
            self.loss_durations.append(max(0.0, self.last_t - self._loss_start_t))
            self._loss_start_t = None

    def build_summary_data(self) -> dict[str, Any]:
        """Compute comprehensive post-run statistics and diagnostic feedback."""
        self._finalize_open_episodes()

        duration = self._elapsed()
        track_frames = self.state_counts.get("TRACK", 0)
        track_pct = (100.0 * track_frames / self.armed_frames) if self.armed_frames > 0 else 0.0
        avg_chain = (self.chain_sum / self.total_frames) if self.total_frames > 0 else 0.0
        avg_dashes = (self.dashes_sum / self.total_frames) if self.total_frames > 0 else 0.0
        avg_contrast = (
            self.contrast_sum / self.contrast_frames if self.contrast_frames > 0 else 0.0
        )

        if self._proc_ms_samples:
            arr = np.asarray(self._proc_ms_samples, dtype=np.float64)
            avg_proc = float(arr.mean())
            p95_proc = float(np.percentile(arr, 95))
            max_proc = float(arr.max())
        else:
            avg_proc = p95_proc = max_proc = 0.0

        avg_fps = (
            float(np.mean(self._fps_samples))
            if self._fps_samples
            else (self.total_frames / duration if duration > 0 else 0.0)
        )
        longest_loss = max(self.loss_durations) if self.loss_durations else 0.0
        avg_loss = float(np.mean(self.loss_durations)) if self.loss_durations else 0.0
        full_lock_pct = (
            100.0 * self.full_lock_frames / self.armed_frames if self.armed_frames > 0 else 0.0
        )
        avg_steer_off = (
            self.abs_steer_sum / self.armed_frames if self.armed_frames > 0 else 0.0
        )
        avg_thr_delta = (
            self.throttle_delta_sum / self.armed_frames if self.armed_frames > 0 else 0.0
        )

        # Overall rating
        if self.armed_frames == 0:
            rating, rating_col = "DISARMED ONLY", STATE_COLOURS["DISARMED"]
        elif track_pct >= 88.0 and self.backup_events == 0:
            rating, rating_col = "EXCELLENT", STATE_COLOURS["TRACK"]
        elif track_pct >= 72.0:
            rating, rating_col = "GOOD", (120, 235, 160)
        elif track_pct >= 50.0:
            rating, rating_col = "FAIR", (0, 215, 255)
        else:
            rating, rating_col = "NEEDS TUNING", (60, 110, 255)

        # Actionable post-run takeaways
        feedback: list[str] = []
        if self.total_frames == 0:
            feedback.append("No frames were processed during this session.")
        elif self.armed_frames == 0:
            feedback.append(
                "Car remained DISARMED for the entire run. Press A while running to arm."
            )
        else:
            if track_pct >= 88.0:
                feedback.append(
                    f"Strong tracking stability: locked onto the dash path for {track_pct:.1f}% of armed frames."
                )
            elif track_pct >= 70.0:
                feedback.append(
                    f"Solid tracking ({track_pct:.1f}% armed in TRACK) with {self.loss_episodes} brief recovery episode(s)."
                )
            else:
                feedback.append(
                    f"Low tracking ratio ({track_pct:.1f}%). Verify horizon calibration (K) and camera alignment."
                )

            if self.loss_episodes > 0:
                feedback.append(
                    f"Line lost {self.loss_episodes} time(s) (avg {avg_loss:.2f}s, longest {longest_loss:.2f}s)."
                )
            else:
                feedback.append("Zero line-loss episodes while armed.")

            if self.backup_events > 0:
                feedback.append(
                    f"Triggered {self.backup_events} three-point backup(s). "
                    "Lower speed (+/-) or raise gain ([ / ]) if corners ran wide."
                )

            if avg_contrast > 0 and avg_contrast < 1.9:
                feedback.append(
                    f"Low average dash contrast ({avg_contrast:.2f}). Improve mat lighting or reduce glare."
                )
            elif avg_chain < 2.2:
                feedback.append(
                    f"Short average dash chain ({avg_chain:.1f}). Check camera tilt or dash visibility."
                )

            if self.show_paint_feedback and self.blocked_frames > 0:
                blk_pct = 100.0 * self.blocked_frames / self.total_frames
                feedback.append(
                    f"Off-road paint blocked aiming curve on {self.blocked_frames} frames ({blk_pct:.1f}%)."
                )

            if full_lock_pct >= 35.0:
                feedback.append(
                    f"High steering demand: {full_lock_pct:.1f}% of armed frames at >=92% lock."
                )

            if avg_proc > 25.0 or max_proc > 60.0:
                feedback.append(
                    f"Vision latency peaked at {max_proc:.1f}ms (avg {avg_proc:.1f}ms, p95 {p95_proc:.1f}ms)."
                )

        return {
            "mode_label": self.mode_label,
            "duration": duration,
            "armed_duration": self.armed_duration,
            "total_frames": self.total_frames,
            "armed_frames": self.armed_frames,
            "avg_fps": avg_fps,
            "track_pct": track_pct,
            "avg_chain": avg_chain,
            "avg_dashes": avg_dashes,
            "avg_contrast": avg_contrast,
            "avg_proc": avg_proc,
            "p95_proc": p95_proc,
            "max_proc": max_proc,
            "max_abs_curvature": self.max_abs_curvature,
            "max_abs_turn_deg": self.max_abs_turn_deg,
            "loss_episodes": self.loss_episodes,
            "avg_loss": avg_loss,
            "longest_loss": longest_loss,
            "backup_events": self.backup_events,
            "recover_events": self.recover_events,
            "full_lock_pct": full_lock_pct,
            "avg_steer_off": avg_steer_off,
            "max_abs_steer": self.max_abs_steer,
            "avg_thr_delta": avg_thr_delta,
            "blocked_frames": self.blocked_frames,
            "paint_reject_frames": self.paint_reject_frames,
            "state_counts": dict(self.state_counts),
            "state_time": dict(self.state_time),
            "rating": rating,
            "rating_col": rating_col,
            "feedback": feedback,
        }

    def format_console_report(self, data: dict[str, Any] | None = None) -> str:
        """Build a clean, human-readable post-run summary report for the terminal."""
        d = self.build_summary_data() if data is None else data
        bar = "=" * 66
        lines = [
            "",
            bar,
            f"  POST-RUN MINIMAP FEEDBACK  |  {d['mode_label']}  |  [{d['rating']}]",
            bar,
            f"  Duration     : {self._fmt_time(d['duration'])}  "
            f"(armed {self._fmt_time(d['armed_duration'])})   "
            f"Frames: {d['total_frames']} (armed {d['armed_frames']})",
            f"  Performance  : {d['avg_fps']:.1f} fps avg  |  "
            f"proc avg {d['avg_proc']:.1f}ms  p95 {d['p95_proc']:.1f}ms  max {d['max_proc']:.1f}ms",
            f"  Tracking     : {d['track_pct']:.1f}% armed in TRACK  |  "
            f"Losses: {d['loss_episodes']} (longest {d['longest_loss']:.2f}s)  |  "
            f"Backups: {d['backup_events']}  Recovers: {d['recover_events']}",
            f"  Perception   : avg chain {d['avg_chain']:.2f} / avg dashes {d['avg_dashes']:.2f}  |  "
            f"avg contrast {d['avg_contrast']:.2f}",
            f"  Dynamics     : max |curv| {d['max_abs_curvature']:.2f}  |  "
            f"max turn {d['max_abs_turn_deg']:.1f} deg  |  "
            f"avg steer off {d['avg_steer_off']:.1f} (full lock {d['full_lock_pct']:.1f}%)",
        ]
        if self.show_paint_feedback:
            lines.append(
                f"  Off-road     : path blocked {d['blocked_frames']} frames  |  "
                f"paint rejects on {d['paint_reject_frames']} frames"
            )

        if d["total_frames"] > 0:
            lines.append("-" * 66)
            lines.append("  State Breakdown:")
            ordered = sorted(d["state_counts"].items(), key=lambda kv: -kv[1])
            for st, cnt in ordered:
                pct = 100.0 * cnt / d["total_frames"]
                sec = d["state_time"].get(st, 0.0)
                bar_len = int(round(pct / 5.0))
                lines.append(
                    f"    {st:<10s} {cnt:5d} frames ({pct:5.1f}%)  {sec:5.1f}s  "
                    f"[{'#' * bar_len}{'.' * (20 - bar_len)}]"
                )

        lines.append("-" * 66)
        lines.append("  Feedback & Takeaways:")
        for item in d["feedback"]:
            lines.append(f"    * {item}")
        lines.append(bar)
        lines.append("")
        return "\n".join(lines)

    def render_summary(self, data: dict[str, Any] | None = None) -> np.ndarray:
        """Render the opaque post-run summary screen inside the minimap window."""
        d = self.build_summary_data() if data is None else data
        w = self.width
        h = self.total_height
        pad = 14
        canvas = np.full((h, w, 3), BG_CANVAS, np.uint8)

        # Header banner
        cv2.rectangle(canvas, (0, 0), (w - 1, 62), BG_HEADER, -1)
        cv2.line(canvas, (0, 62), (w - 1, 62), BORDER_SUBTLE, 1)
        cv2.putText(
            canvas,
            "POST-RUN SUMMARY & FEEDBACK",
            (pad, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{d['mode_label']}  |  {d['total_frames']} frames  |  {self._fmt_time(d['duration'])}",
            (pad, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # Rating pill
        rating = d["rating"]
        rcol = d["rating_col"]
        rw = 146
        cv2.rectangle(canvas, (w - pad - rw, 14), (w - pad, 48), rcol, -1)
        rtxt_col = (12, 14, 18) if sum(rcol) > 300 else (245, 245, 245)
        (tw, th), _ = cv2.getTextSize(rating, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        cv2.putText(
            canvas,
            rating,
            (w - pad - rw + max(4, (rw - tw) // 2), 14 + (34 + th) // 2 - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            rtxt_col,
            2,
            cv2.LINE_AA,
        )

        # Top KPI row (4 cards)
        kpi_y = 74
        kpi_h = 68
        gap = 8
        card_w = (w - 2 * pad - 3 * gap) // 4
        kpis = [
            ("TRACK RATE", f"{d['track_pct']:.1f}%", f"{d['armed_frames']} armed", STATE_COLOURS["TRACK"]),
            ("LINE LOSSES", f"{d['loss_episodes']}", f"max {d['longest_loss']:.2f}s", STATE_COLOURS["SEARCH"]),
            ("BACKUPS", f"{d['backup_events']}", f"{d['recover_events']} recover", STATE_COLOURS["BACKUP"]),
            ("AVG PROC", f"{d['avg_proc']:.1f}ms", f"p95 {d['p95_proc']:.1f}ms", (245, 215, 70)),
        ]
        for idx, (title, val, sub, col) in enumerate(kpis):
            x1 = pad + idx * (card_w + gap)
            x2 = x1 + card_w
            cv2.rectangle(canvas, (x1, kpi_y), (x2, kpi_y + kpi_h), BG_CARD, -1)
            cv2.rectangle(canvas, (x1, kpi_y), (x2, kpi_y + 3), col, -1)
            cv2.rectangle(canvas, (x1, kpi_y), (x2, kpi_y + kpi_h), BORDER_SUBTLE, 1)
            cv2.putText(canvas, title, (x1 + 8, kpi_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_DIM, 1, cv2.LINE_AA)
            cv2.putText(canvas, val, (x1 + 8, kpi_y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.putText(canvas, sub, (x1 + 8, kpi_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)

        # State distribution card
        st_y = kpi_y + kpi_h + 12
        ordered_states = sorted(d["state_counts"].items(), key=lambda kv: -kv[1])[:7]
        st_h = max(110, 34 + len(ordered_states) * 23)
        cv2.rectangle(canvas, (pad, st_y), (w - pad, st_y + st_h), BG_CARD, -1)
        cv2.rectangle(canvas, (pad, st_y), (w - pad, st_y + st_h), BORDER_SUBTLE, 1)
        cv2.putText(
            canvas,
            "STATE DISTRIBUTION",
            (pad + 10, st_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_DIM,
            1,
            cv2.LINE_AA,
        )
        bar_left = pad + 105
        bar_max_w = w - 2 * pad - 220
        for idx, (st, cnt) in enumerate(ordered_states):
            ry = st_y + 40 + idx * 23
            pct = (100.0 * cnt / d["total_frames"]) if d["total_frames"] > 0 else 0.0
            sec = d["state_time"].get(st, 0.0)
            col = STATE_COLOURS.get(st, TEXT_PRIMARY)
            cv2.putText(canvas, st, (pad + 10, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_left, ry - 11), (bar_left + bar_max_w, ry + 2), (38, 42, 52), -1)
            bw = max(2, int(round(bar_max_w * pct / 100.0))) if cnt > 0 else 0
            if bw > 0:
                cv2.rectangle(canvas, (bar_left, ry - 11), (bar_left + bw, ry + 2), col, -1)
            cv2.putText(
                canvas,
                f"{pct:5.1f}%  ({sec:4.1f}s)",
                (bar_left + bar_max_w + 10, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        # Perception & Dynamics details card
        det_y = st_y + st_h + 12
        det_h = 104 if self.show_paint_feedback else 88
        cv2.rectangle(canvas, (pad, det_y), (w - pad, det_y + det_h), BG_CARD, -1)
        cv2.rectangle(canvas, (pad, det_y), (w - pad, det_y + det_h), BORDER_SUBTLE, 1)
        cv2.putText(
            canvas,
            "PERCEPTION & STEERING SUMMARY",
            (pad + 10, det_y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_DIM,
            1,
            cv2.LINE_AA,
        )
        detail_rows = [
            (
                f"Avg chain: {d['avg_chain']:.2f}  |  Avg dashes: {d['avg_dashes']:.2f}",
                f"Avg contrast: {d['avg_contrast']:.2f}",
            ),
            (
                f"Max |curv|: {d['max_abs_curvature']:.2f}  |  Max turn: {d['max_abs_turn_deg']:.0f} deg",
                f"Avg FPS: {d['avg_fps']:.1f}",
            ),
            (
                f"Avg steer offset: {d['avg_steer_off']:.1f}  (max {d['max_abs_steer']:.0f})",
                f"Full lock: {d['full_lock_pct']:.1f}%",
            ),
        ]
        if self.show_paint_feedback:
            detail_rows.append(
                (
                    f"Paint-blocked frames: {d['blocked_frames']}",
                    f"Paint-reject frames: {d['paint_reject_frames']}",
                )
            )
        for idx, (ltxt, rtxt) in enumerate(detail_rows[:4]):
            ry = det_y + 39 + idx * 17
            cv2.putText(canvas, ltxt, (pad + 10, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, rtxt, (w // 2 + 45, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)

        # Post-run feedback & recommendations card
        fb_y = det_y + det_h + 12
        footer_h = 34
        fb_h = max(90, h - fb_y - footer_h - 10)
        cv2.rectangle(canvas, (pad, fb_y), (w - pad, fb_y + fb_h), BG_CARD, -1)
        cv2.rectangle(canvas, (pad, fb_y), (pad + 5, fb_y + fb_h), rcol, -1)
        cv2.rectangle(canvas, (pad, fb_y), (w - pad, fb_y + fb_h), BORDER_SUBTLE, 1)
        cv2.putText(
            canvas,
            "KEY TAKEAWAYS & FEEDBACK",
            (pad + 14, fb_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            rcol,
            1,
            cv2.LINE_AA,
        )
        cur_y = fb_y + 40
        max_y = fb_y + fb_h - 8
        for item in d["feedback"]:
            wrapped = textwrap.wrap(item, width=62)
            for j, line in enumerate(wrapped):
                if cur_y > max_y:
                    break
                prefix = "* " if j == 0 else "  "
                cv2.putText(
                    canvas,
                    prefix + line,
                    (pad + 14, cur_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    TEXT_PRIMARY,
                    1,
                    cv2.LINE_AA,
                )
                cur_y += 16
            cur_y += 3

        # Footer bar
        cv2.rectangle(canvas, (0, h - footer_h), (w - 1, h - 1), BG_HEADER, -1)
        cv2.line(canvas, (0, h - footer_h), (w - 1, h - footer_h), BORDER_SUBTLE, 1)
        cv2.putText(
            canvas,
            "RUN COMPLETE  -  Press Q, ESC, or any key (or close window) to exit",
            (pad, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def finish(
        self,
        *,
        show_summary_window: bool = True,
        target_window_name: str | None = None,
        target_size: tuple[int, int] | None = None,
    ) -> str:
        """Print post-run feedback and optionally show the post-run summary window."""
        data = self.build_summary_data()
        report = self.format_console_report(data)
        print(report)

        if show_summary_window and self.total_frames > 0:
            summary_img = self.render_summary(data)
            self.last_image = summary_img
            win = target_window_name or self.window_name
            if target_window_name is not None:
                if target_size is not None and target_size[0] >= 320 and target_size[1] >= 240:
                    tw, th = target_size
                    canvas = np.full((th, tw, 3), BG_CANVAS, np.uint8)
                    sh, sw = summary_img.shape[:2]
                    sc = min(tw / float(sw), th / float(sh))
                    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
                    resized = cv2.resize(summary_img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
                    ox, oy = (tw - nw) // 2, (th - nh) // 2
                    canvas[oy : oy + nh, ox : ox + nw] = resized
                    cv2.imshow(win, canvas)
                else:
                    cv2.imshow(win, summary_img)
            else:
                self._show(summary_img)
            # Wait until the user presses a key or closes the summary window
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key != 255:
                    break
                try:
                    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break

        return report
