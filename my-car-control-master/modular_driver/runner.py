"""Shared main loop, CLI parsing, keyboard handling, logging, and latency test."""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import accel
from .camera import LatestFrame, prepare_frame
from .config import (
    AUTO_SCAN_CONFIRM_FRAMES,
    AUTO_SPEED,
    AUTO_SPEED_MAX_SHIFT,
    AUTO_SPEED_MIN_SHIFT,
    AUTO_SPEED_SHIFT_STEP,
    BACKUP_ENABLED,
    BACKUP_SPEED_LEVEL,
    BACKUP_SPEED_LEVELS,
    CENTER,
    DEFAULT_SPEED_SHIFT,
    DEFAULT_TRIM,
    FRAME_STALL_SECONDS,
    GAIN_MAX,
    LINE_MODE,
    LINE_MODES,
    MAP_MEMORY,
    RTSP_URL,
    STEADY_SPEED,
    STEER_GAIN,
    STEER_OVERRIDE,
    STEER_OVERRIDE_TICKS,
    THROTTLE_CURVE,
    THROTTLE_STOP,
    THROTTLE_STRAIGHT,
    TURN_BOOST,
    TURN_BOOST_LEVELS,
)
from .controller import LapController
from .display import create_minimap, draw_view
from .hardware import AlreadyRunningError, SafeSender, SingleInstanceLock
from .models import Command
from .perception_auto import AdaptiveDashFinder, MatColorScanner
from .perception_base import BaseDashFinder
from .beginner_car_control import CarController


def format_timer(seconds: float) -> str:
    """Format elapsed seconds as ASCII ``MM:SS.dd``."""
    s = max(0.0, float(seconds))
    total_cs = int(round(s * 100.0))
    mins, rem = divmod(total_cs, 6000)
    secs, cs = divmod(rem, 100)
    return f"{mins:02d}:{secs:02d}.{cs:02d}"


class DriveTimer:
    """Shared lap stopwatch: A starts/resumes, first X stops, second X resets to 0, C records split."""

    def __init__(self) -> None:
        self._accum: float = 0.0
        self._started_at: float | None = None
        self.marks: list[float] = []

    @property
    def running(self) -> bool:
        return self._started_at is not None

    @property
    def mark_sec(self) -> float | None:
        return self.marks[-1] if self.marks else None

    @property
    def mark_count(self) -> int:
        return len(self.marks)

    def start(self, now: float) -> None:
        if self._started_at is None:
            self._started_at = float(now)

    def stop(self, now: float) -> None:
        if self._started_at is not None:
            self._accum += max(0.0, float(now) - self._started_at)
            self._started_at = None

    def reset(self) -> None:
        self._accum = 0.0
        self._started_at = None
        self.marks.clear()

    def mark(self, now: float) -> tuple[int, float, float | None]:
        """Record the current elapsed timer reading and return ``(index, elapsed_sec, delta_sec)``."""
        t = self.elapsed(now)
        delta = (t - self.marks[-1]) if self.marks else None
        self.marks.append(t)
        return len(self.marks), t, delta

    def on_x_press(self, now: float) -> str:
        """Stop if running; reset to 0 if already stopped."""
        if self.running:
            self.stop(now)
            return "stopped"
        self.reset()
        return "reset"

    def elapsed(self, now: float) -> float:
        if self._started_at is None:
            return self._accum
        return self._accum + max(0.0, float(now) - self._started_at)


@dataclass(frozen=True)
class DriverVariant:
    """Configuration bundle distinguishing white-dash, black-dash, and auto-colour entry points."""

    finder_factory: Callable[[], BaseDashFinder]
    window_name: str
    minimap_window_name: str
    mode_label: str
    show_paint_feedback: bool
    cli_description: str
    auto_color: bool = False
    default_gain: float | None = None
    default_turn_boost: float | None = None
    default_speed_shift: int | None = None
    default_trim: int | None = None
    default_line_mode: str | None = None
    default_backup_enabled: bool | None = None
    default_backup_speed: int | None = None
    default_steady_speed: bool | None = None
    default_auto_speed: bool | None = None
    default_auto_speed_min: int | None = None
    default_auto_speed_max: int | None = None
    default_map_memory: bool | None = None
    default_flex_dashes: bool | None = None
    extra_top_view: float = 0.0
    live_tuning: bool = False
    white_variant: DriverVariant | None = None
    black_variant: DriverVariant | None = None


def run(args: argparse.Namespace, variant: DriverVariant) -> None:
    """Execute the live or offline driving loop for a given `DriverVariant`."""
    offline = args.video is not None
    instance_lock: SingleInstanceLock | None = None
    if not offline:
        instance_lock = SingleInstanceLock(label=variant.window_name).acquire()
    source = args.video if offline else RTSP_URL
    record_dir = getattr(args, "record_dir", None)
    max_frames = int(getattr(args, "max_frames", 0) or 0)
    extra_top_ref = [float(variant.extra_top_view)]

    def prep_frame(raw_frame):
        pf = prepare_frame(raw_frame, extra_top_fraction=extra_top_ref[0])
        if record_dir:
            pf._raw_frame = raw_frame
        return pf

    camera = LatestFrame(source, prepare=prep_frame) if not offline else None
    cap = None
    fps_src = 25.0
    if offline:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_src = fps_raw if (math.isfinite(fps_raw) and fps_raw > 0.0) else 25.0
    elif not camera.start():
        camera.release()
        if instance_lock is not None:
            instance_lock.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    car = None
    if not offline and not args.no_car:
        car = CarController()
        car.stop_and_center()
    sender = SafeSender(car)

    default_gain = variant.default_gain if variant.default_gain is not None else STEER_GAIN
    default_trim = variant.default_trim if variant.default_trim is not None else DEFAULT_TRIM
    default_line = variant.default_line_mode if variant.default_line_mode is not None else LINE_MODE
    default_steady = variant.default_steady_speed if variant.default_steady_speed is not None else STEADY_SPEED
    default_auto_speed = variant.default_auto_speed if variant.default_auto_speed is not None else AUTO_SPEED
    default_auto_min = variant.default_auto_speed_min if variant.default_auto_speed_min is not None else AUTO_SPEED_MIN_SHIFT
    default_auto_max = variant.default_auto_speed_max if variant.default_auto_speed_max is not None else AUTO_SPEED_MAX_SHIFT
    default_map_memory = variant.default_map_memory if variant.default_map_memory is not None else MAP_MEMORY
    default_backup = variant.default_backup_enabled if variant.default_backup_enabled is not None else BACKUP_ENABLED
    default_flex = variant.default_flex_dashes if variant.default_flex_dashes is not None else False

    finder = variant.finder_factory()
    finder.line_mode = args.line if args.line is not None else default_line
    finder.flex_dashes = False
    scanner = (
        MatColorScanner(
            confirm_frames=max(1, int(getattr(args, "scan_frames", AUTO_SCAN_CONFIRM_FRAMES))),
            forced_polarity=getattr(args, "polarity", "auto"),
        )
        if variant.auto_color
        else None
    )
    if scanner is not None:
        scanner.set_flex_dashes(finder.flex_dashes)
    controller = LapController()
    controller.gain = default_gain
    controller.manual_trim = 0
    if variant.default_speed_shift is not None:
        controller.speed_shift = variant.default_speed_shift
    controller.steady_speed = args.steady_speed or default_steady
    controller.auto_speed = bool(getattr(args, "auto_speed", False)) or default_auto_speed
    auto_min_arg = getattr(args, "auto_speed_min", None)
    auto_max_arg = getattr(args, "auto_speed_max", None)
    controller.set_auto_speed_bounds(
        default_auto_min if auto_min_arg is None else auto_min_arg,
        default_auto_max if auto_max_arg is None else auto_max_arg,
    )
    controller.map_memory_enabled = bool(getattr(args, "map_memory", False)) or default_map_memory
    if args.turn_boost is not None:
        controller.turn_boost = max(0.0, args.turn_boost)
    elif variant.default_turn_boost is not None:
        controller.turn_boost = max(0.0, variant.default_turn_boost)
    controller.backup_enabled = default_backup and not args.no_backup
    if variant.default_backup_speed is not None:
        controller.backup_speed = variant.default_backup_speed
    timer = DriveTimer()
    controller.steer_override = STEER_OVERRIDE or args.steer_override
    if offline and not variant.auto_color:
        controller.arm(0.0)
        timer.start(0.0)

    grid = False
    show_mask = False
    fullscreen = False
    last_canvas_size: tuple[int, int] | None = None
    tuning_panel = None
    if not args.no_window:
        from .tuning_panel import build_auto_speed_tuning_panel

        tuning_panel = build_auto_speed_tuning_panel(controller, finder=lambda: finder)
    if not args.no_window:
        cv2.namedWindow(variant.window_name, cv2.WINDOW_NORMAL)
        init_w = 1360 if (tuning_panel is not None and tuning_panel.visible) else 1080
        cv2.resizeWindow(variant.window_name, init_w, 820)
        if tuning_panel is not None:
            cv2.setMouseCallback(variant.window_name, tuning_panel.on_mouse)
    minimap = create_minimap(
        window_name=variant.window_name,
        mode_label=variant.mode_label,
        show_paint_feedback=variant.show_paint_feedback,
    )

    writer = None
    writer_size: tuple[int, int] | None = None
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
            "target_x", "target_z", "curvature", "turn_ahead_deg", "contrast", "road_v", "proc_ms", "hug_offset",
        ])
    out_path = args.out

    rec_fps = fps_src if offline else 25.0
    rec_orig_writer = None
    rec_orig_size: tuple[int, int] | None = None
    rec_overlay_writer = None
    rec_overlay_size: tuple[int, int] | None = None
    rec_csv_file = None
    rec_csv_writer = None
    rec_frame_idx = 0
    rec_t0: float | None = None
    if record_dir:
        os.makedirs(record_dir, exist_ok=True)
        rec_csv_file = open(
            os.path.join(record_dir, "commands.csv"),
            "w",
            newline="",
            encoding="utf-8",
        )
        rec_csv_writer = csv.writer(rec_csv_file)
        rec_csv_writer.writerow([
            "time", "frame", "wheel", "speed",
            "state", "n_dashes", "n_candidates",
            "target_x", "target_z", "curvature", "turn_ahead_deg",
            "contrast", "road_v", "proc_ms", "hug_offset",
        ])

    if variant.auto_color:
        print(
            "Mat lap drive (auto-color) — scanning path in front of car."
            + ("  OFFLINE VIDEO TEST" if offline else "  Car is DISARMED.")
        )
        if not offline:
            print("Once colours lock: A = arm, D = re-scan colours, X/Space = stop, Q/Esc = quit.")
            print(f"Throttle straight/curve = {THROTTLE_STRAIGHT}/{THROTTLE_CURVE}; use +/- to change.")
    else:
        print("Mat lap drive ready." + ("  OFFLINE VIDEO TEST" if offline else "  Car is DISARMED."))
        if not offline:
            print("Click the video window, then A = arm, X/Space = stop, Q/Esc = quit.")
            print(f"Throttle straight/curve = {THROTTLE_STRAIGHT}/{THROTTLE_CURVE}; use +/- to change.")

    last_seq = -1
    last_frame_time = time.monotonic()
    frames = 0
    total_frames = 0
    fps_t0 = time.monotonic()
    fps = 0.0
    sim_t = 0.0
    last_ui_time = 0.0
    ui_min_dt = (1.0 / args.ui_fps) if getattr(args, "ui_fps", 0.0) > 0.0 else 0.0
    pending_keys = []
    perc = None
    view = None
    try:
        while True:
            if max_frames > 0 and total_frames >= max_frames:
                break
            raw_frame = None
            if offline:
                ok, raw_frame = cap.read()
                if not ok:
                    break
                frame = prep_frame(raw_frame)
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
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("x"), ord("X")):
                        controller.disarm()
                        sender.set(CENTER, THROTTLE_STOP)
                        action = timer.on_x_press(now)
                        if action == "stopped":
                            print(f"Timer stopped at {format_timer(timer.elapsed(now))} (press X again to reset)")
                        else:
                            print("Timer reset to 00:00.00")
                    elif key == ord(" "):
                        controller.disarm()
                        timer.stop(now)
                        sender.set(CENTER, THROTTLE_STOP)
                    elif key in (ord("c"), ord("C")):
                        idx, t_mark, delta = timer.mark(now)
                        delta_txt = f" (+{format_timer(delta)})" if delta is not None else ""
                        print(f"Timer mark #{idx}: {format_timer(t_mark)}{delta_txt}")
                    elif key != 255:
                        pending_keys.append(key)
                    continue
                frame, stamp, last_seq = got
                raw_frame = getattr(frame, "_raw_frame", None)
                last_frame_time = now
                age_ms = (now - stamp) * 1000.0

            key = -1
            if not args.no_window:
                polled_key = cv2.waitKey(1) & 0xFF
                if polled_key != 255:
                    pending_keys.append(polled_key)
            if pending_keys:
                key = pending_keys.pop(0)
            if key in (ord("q"), 27):
                break
            if key in (ord("a"), ord("A")) and not offline:
                if scanner is not None and not scanner.locked:
                    print("Still scanning path colours — wait for colour lock before pressing A.")
                else:
                    controller.arm(now)
                    timer.start(now)
            elif key in (ord("d"), ord("D")) and scanner is not None:
                if controller.armed:
                    print("Disarm first (X/Space) before pressing D to re-scan colours.")
                else:
                    scanner.reset()
                    if variant.white_variant is not None or variant.black_variant is not None:
                        prev_center = finder.center_adjust_pct
                        finder = variant.finder_factory()
                        finder.line_mode = args.line if args.line is not None else default_line
                        finder.flex_dashes = False
                        finder.center_adjust_pct = prev_center
                        default_gain = variant.default_gain if variant.default_gain is not None else STEER_GAIN
                        controller.gain = default_gain
                        controller.speed_shift = (
                            variant.default_speed_shift
                            if variant.default_speed_shift is not None
                            else DEFAULT_SPEED_SHIFT
                        )
                        if args.turn_boost is not None:
                            controller.turn_boost = max(0.0, args.turn_boost)
                        elif variant.default_turn_boost is not None:
                            controller.turn_boost = max(0.0, float(variant.default_turn_boost))
                        else:
                            controller.turn_boost = float(TURN_BOOST)
                        controller.steady_speed = args.steady_speed or default_steady
                        controller.auto_speed = bool(getattr(args, "auto_speed", False)) or default_auto_speed
                        controller.set_auto_speed_bounds(
                            default_auto_min if auto_min_arg is None else auto_min_arg,
                            default_auto_max if auto_max_arg is None else auto_max_arg,
                        )
                        controller.map_memory_enabled = bool(getattr(args, "map_memory", False)) or default_map_memory
                        if not controller.map_memory_enabled:
                            controller.map_memory.reset()
                        controller.backup_enabled = default_backup and not args.no_backup
                        controller.backup_speed = (
                            variant.default_backup_speed
                            if variant.default_backup_speed is not None
                            else BACKUP_SPEED_LEVEL
                        )
                        extra_top_ref[0] = float(variant.extra_top_view)
                        minimap.show_paint_feedback = variant.show_paint_feedback
                    elif isinstance(finder, AdaptiveDashFinder):
                        finder.clear_profile()
                    minimap.mode_label = variant.mode_label
                    print("Re-scanning path colours...")
            elif key in (ord("x"), ord("X")):
                controller.disarm()
                sender.set(CENTER, THROTTLE_STOP)
                action = timer.on_x_press(now)
                if action == "stopped":
                    print(f"Timer stopped at {format_timer(timer.elapsed(now))} (press X again to reset)")
                else:
                    print("Timer reset to 00:00.00")
            elif key == ord(" "):
                controller.disarm()
                timer.stop(now)
                sender.set(CENTER, THROTTLE_STOP)
            elif key in (ord("c"), ord("C")):
                idx, t_mark, delta = timer.mark(now)
                delta_txt = f" (+{format_timer(delta)})" if delta is not None else ""
                print(f"Timer mark #{idx}: {format_timer(t_mark)}{delta_txt}")
            elif key in (ord("+"), ord("=")):
                controller.speed_shift = min(controller.speed_shift + 2, 30)
            elif key in (ord("-"), ord("_")):
                controller.speed_shift = max(controller.speed_shift - 2, -4)
            elif key == ord("]"):
                controller.gain = min(controller.gain * 1.1, GAIN_MAX)
                print(f"Gain: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%} of max)")
            elif key == ord("["):
                controller.gain = max(controller.gain / 1.1, 20.0)
                print(f"Gain: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%} of max)")
            elif key in (ord("9"), ord("0")):
                levels = BACKUP_SPEED_LEVELS
                k = levels.index(controller.backup_speed) + (1 if key == ord("0") else -1)
                controller.backup_speed = levels[max(0, min(len(levels) - 1, k))]
                print(f"Reverse speed: {controller.backup_speed}x (throttle {controller.reverse_throttle()})")
            elif key in (ord("n"), ord("N")):
                controller.gain = default_gain
                print(f"Gain reset to default: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%})")
            elif key in (ord("b"), ord("B")):
                controller.backup_enabled = not controller.backup_enabled
                print("Back-up (three-point turn):", "ON" if controller.backup_enabled else "OFF")
            elif key in (ord("s"), ord("S")):
                if controller.auto_speed:
                    controller.steady_speed = True
                    print("Steady speed stays ON while Automatic speed is ON")
                else:
                    controller.steady_speed = not controller.steady_speed
                    print("Steady speed in turns:", "ON" if controller.steady_speed else "OFF")
            elif key in (ord("u"), ord("U")):
                controller.auto_speed = not controller.auto_speed
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    "Automatic speed:",
                    "ON" if controller.auto_speed else "OFF",
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})",
                )
            elif key in (ord("l"), ord("L")):
                controller.map_memory_enabled = not controller.map_memory_enabled
                if not controller.map_memory_enabled:
                    controller.map_memory.reset()
                print("Local dash map memory:", "ON" if controller.map_memory_enabled else "OFF")
            elif key == ord("1"):
                controller.set_auto_speed_bounds(min_shift=controller.auto_speed_min - AUTO_SPEED_SHIFT_STEP)
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    f"Auto speed min: {controller.auto_speed_min:+d} "
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})"
                )
            elif key == ord("2"):
                controller.set_auto_speed_bounds(min_shift=controller.auto_speed_min + AUTO_SPEED_SHIFT_STEP)
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    f"Auto speed min: {controller.auto_speed_min:+d} "
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})"
                )
            elif key == ord("3"):
                controller.set_auto_speed_bounds(max_shift=controller.auto_speed_max - AUTO_SPEED_SHIFT_STEP)
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    f"Auto speed max: {controller.auto_speed_max:+d} "
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})"
                )
            elif key == ord("4"):
                controller.set_auto_speed_bounds(max_shift=controller.auto_speed_max + AUTO_SPEED_SHIFT_STEP)
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    f"Auto speed max: {controller.auto_speed_max:+d} "
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})"
                )
            elif key in (ord("t"), ord("T")):
                next_levels = [v for v in TURN_BOOST_LEVELS if v > controller.turn_boost]
                controller.turn_boost = float(next_levels[0] if next_levels else TURN_BOOST_LEVELS[0])
                print(f"Turn boost: {controller.turn_boost:.0f} (levels: {'/'.join(map(str, TURN_BOOST_LEVELS))})")
            elif key in (ord("o"), ord("O")):
                controller.steer_override = not controller.steer_override
                print(
                    f"Steering override ({STEER_OVERRIDE_TICKS} ticks):",
                    "ON" if controller.steer_override else "OFF",
                    f"-> full lock = bytes {int(CENTER - controller.left_range)}"
                    f"..{int(CENTER + controller.right_range)}",
                )
            elif key in (ord("v"), ord("V"), ord("h"), ord("H")):
                k = LINE_MODES.index(finder.line_mode)
                finder.line_mode = LINE_MODES[(k + 1) % len(LINE_MODES)]
                print("Line mode:", finder.line_mode)
            elif key in (ord("e"), ord("E")) and tuning_panel is not None:
                tuning_panel.visible = not tuning_panel.visible
                print("Live settings drawer:", "ON" if tuning_panel.visible else "OFF")
            elif key in (ord("z"), ord("Z")) and not args.no_window:
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    variant.window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
                print("Fullscreen:", "ON" if fullscreen else "OFF")
            elif key in (ord("g"), ord("G")):
                grid = not grid
            elif key in (ord("k"), ord("K")) and perc is not None:
                est = finder.estimate_horizon(perc.chain)
                if est is None:
                    print("K: need >= 4 chained dashes on a straight")
                else:
                    frac, period, err = est
                    print(
                        f"K: horizon {frac:.3f} (was {finder.horizon:.3f}), "
                        f"dash period {period:.2f} camera heights, fit error {err:.3f}. "
                        f"Applied for this run; copy into HORIZON_FRACTION / NOMINAL_PERIOD."
                    )
                    finder.set_horizon(frac)
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
            elif key in (ord("p"), ord("P")) and view is not None:
                os.makedirs("assets", exist_ok=True)
                name = os.path.join("assets", f"mat_drive_{int(time.time())}.png")
                cv2.imwrite(name, view)
                print("Saved", name)
            elif key in (ord("r"), ord("R")) and not offline and view is not None:
                if writer is None:
                    os.makedirs("logs", exist_ok=True)
                    out_path = os.path.join("logs", f"mat_drive_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                    print("Recording to", out_path)
                    writer_size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(
                        out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, writer_size
                    )
                else:
                    writer.release()
                    writer, writer_size, out_path = None, None, None
                    print("Recording stopped")

            scan_progress = None
            if scanner is not None and not scanner.locked:
                scan = scanner.step(frame, want_mask=show_mask)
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
                        prev_line = finder.line_mode
                        prev_center = finder.center_adjust_pct
                        finder = dispatched.finder_factory()
                        if args.line is not None:
                            finder.line_mode = args.line
                        elif dispatched.default_line_mode is not None:
                            finder.line_mode = dispatched.default_line_mode
                        else:
                            finder.line_mode = prev_line
                        finder.flex_dashes = (
                            bool(dispatched.default_flex_dashes)
                            if dispatched.default_flex_dashes is not None
                            else False
                        )
                        finder.center_adjust_pct = prev_center
                        finder.set_horizon(scan.best_horizon)
                        if dispatched.default_gain is not None:
                            default_gain = float(dispatched.default_gain)
                            controller.gain = default_gain
                        if dispatched.default_speed_shift is not None:
                            controller.speed_shift = int(dispatched.default_speed_shift)
                        if args.turn_boost is None and dispatched.default_turn_boost is not None:
                            controller.turn_boost = max(0.0, float(dispatched.default_turn_boost))
                        if not args.steady_speed and dispatched.default_steady_speed is not None:
                            controller.steady_speed = bool(dispatched.default_steady_speed)
                        if not args.no_backup and dispatched.default_backup_enabled is not None:
                            controller.backup_enabled = bool(dispatched.default_backup_enabled)
                        if dispatched.default_backup_speed is not None:
                            controller.backup_speed = int(dispatched.default_backup_speed)
                        if not getattr(args, "auto_speed", False) and dispatched.default_auto_speed is not None:
                            controller.auto_speed = bool(dispatched.default_auto_speed)
                        if auto_min_arg is None and dispatched.default_auto_speed_min is not None:
                            controller.set_auto_speed_bounds(min_shift=int(dispatched.default_auto_speed_min))
                        if auto_max_arg is None and dispatched.default_auto_speed_max is not None:
                            controller.set_auto_speed_bounds(max_shift=int(dispatched.default_auto_speed_max))
                        if not getattr(args, "map_memory", False) and dispatched.default_map_memory is not None:
                            controller.map_memory_enabled = bool(dispatched.default_map_memory)
                            if not controller.map_memory_enabled:
                                controller.map_memory.reset()
                        if dispatched.extra_top_view and not variant.extra_top_view:
                            extra_top_ref[0] = float(dispatched.extra_top_view)
                        minimap.show_paint_feedback = dispatched.show_paint_feedback
                        minimap.mode_label = f"Auto ({dispatched.mode_label}): {prof.short_label}"
                        logic_src = (
                            "drive_white.py (WHITE_VARIANT)"
                            if prof.polarity == "bright"
                            else "drive_black.py (BLACK_VARIANT)"
                        )
                        print(
                            f"[AUTO-COLOR] Locked: {prof.short_label} -> loaded {logic_src} "
                            f"(road Lab=({prof.road_lab[0]:.0f},{prof.road_lab[1]:.0f},{prof.road_lab[2]:.0f}), "
                            f"dash Lab=({prof.dash_lab[0]:.0f},{prof.dash_lab[1]:.0f},{prof.dash_lab[2]:.0f}), "
                            f"sep={prof.color_sep:.1f})"
                        )
                    else:
                        if isinstance(finder, AdaptiveDashFinder):
                            finder.set_profile(prof)
                        finder.set_horizon(scan.best_horizon)
                        minimap.mode_label = f"Auto: {prof.short_label}"
                        print(
                            f"[AUTO-COLOR] Locked: {prof.short_label} "
                            f"(road Lab=({prof.road_lab[0]:.0f},{prof.road_lab[1]:.0f},{prof.road_lab[2]:.0f}), "
                            f"dash Lab=({prof.dash_lab[0]:.0f},{prof.dash_lab[1]:.0f},{prof.dash_lab[2]:.0f}), "
                            f"sep={prof.color_sep:.1f})"
                        )
                    if offline:
                        print("[AUTO-COLOR] Offline video test: arming now.")
                        controller.arm(now)
                        timer.start(now)
                    else:
                        print("[AUTO-COLOR] Ready! Press A to start driving, or D to re-scan.")
                    cmd = Command(
                        CENTER,
                        THROTTLE_STOP,
                        state="DISARMED",
                        detail=f"READY [{prof.short_label}] - A to arm, D to rescan",
                    )
                else:
                    cmd = Command(CENTER, THROTTLE_STOP, state="SCANNING", detail=scan.status_text)
                sender.set(CENTER, THROTTLE_STOP)
            else:
                finder.turn_hint = controller.turn_hint(now) if controller.armed else 0.0
                perc = finder.find(frame, want_mask=show_mask)
                cmd = controller.update(perc, now)
                if scanner is not None and scanner.profile is not None and cmd.state == "DISARMED":
                    cmd = Command(
                        cmd.steering,
                        cmd.throttle,
                        state=cmd.state,
                        detail=f"READY [{scanner.profile.short_label}] - A to arm, D to rescan",
                    )
                sender.set(cmd.steering, cmd.throttle)

            frames += 1
            total_frames += 1
            if now - fps_t0 >= 1.0 and not offline:
                fps = frames / (now - fps_t0)
                frames, fps_t0 = 0, now

            if log_writer is not None:
                tgt = perc.target or (float("nan"), float("nan"))
                log_writer.writerow([
                    f"{now:.3f}", cmd.state, cmd.steering, cmd.throttle, perc.n_chain, len(perc.dashes),
                    f"{tgt[0]:.3f}", f"{tgt[1]:.3f}", f"{perc.curvature:.4f}",
                    f"{math.degrees(perc.turn_ahead):.1f}", f"{perc.contrast:.2f}", f"{perc.road_v:.1f}",
                    f"{perc.proc_ms:.1f}", f"{perc.hug_offset:.3f}",
                ])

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
                "age_ms": age_ms,
                "fps": fps,
                "auto_color": variant.auto_color,
                "color_profile": scanner.profile if scanner is not None else None,
                "scan_progress": scan_progress,
                "center_adjust_pct": finder.center_adjust_pct,
                "has_tuning": tuning_panel is not None,
                "timer_sec": timer.elapsed(now),
                "timer_running": timer.running,
                "timer_mark_sec": timer.mark_sec,
                "timer_mark_idx": timer.mark_count,
            }
            minimap.record_metrics(perc, cmd, info, now)
            skip_ui = (
                not offline
                and not args.no_window
                and ui_min_dt > 0.0
                and writer is None
                and not record_dir
                and view is not None
                and (now - last_ui_time) < ui_min_dt
            )
            if skip_ui:
                continue
            canvas_size: tuple[int, int] | None = None
            if not args.no_window:
                try:
                    _, _, win_w, win_h = cv2.getWindowImageRect(variant.window_name)
                    if win_w >= 480 and win_h >= 360:
                        canvas_size = (int(win_w), int(win_h))
                        last_canvas_size = canvas_size
                except cv2.error:
                    canvas_size = last_canvas_size
            view = draw_view(
                perc,
                cmd,
                info,
                grid,
                show_mask,
                minimap=minimap,
                now=now,
                canvas_size=canvas_size,
                tuning_panel=tuning_panel,
            )
            last_ui_time = now
            if record_dir and rec_csv_writer is not None:
                orig_src = raw_frame if raw_frame is not None else perc.work
                if rec_orig_writer is None:
                    rec_orig_size = (orig_src.shape[1], orig_src.shape[0])
                    rec_orig_writer = cv2.VideoWriter(
                        os.path.join(record_dir, "original.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        rec_fps,
                        rec_orig_size,
                    )
                if rec_overlay_writer is None:
                    rec_overlay_size = (view.shape[1], view.shape[0])
                    rec_overlay_writer = cv2.VideoWriter(
                        os.path.join(record_dir, "overlay.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        rec_fps,
                        rec_overlay_size,
                    )
                orig_out = (
                    cv2.resize(orig_src, rec_orig_size, interpolation=cv2.INTER_AREA)
                    if rec_orig_size is not None and (orig_src.shape[1], orig_src.shape[0]) != rec_orig_size
                    else orig_src
                )
                ovl_out = (
                    cv2.resize(view, rec_overlay_size, interpolation=cv2.INTER_AREA)
                    if rec_overlay_size is not None and (view.shape[1], view.shape[0]) != rec_overlay_size
                    else view
                )
                rec_orig_writer.write(orig_out)
                rec_overlay_writer.write(ovl_out)
                if rec_t0 is None:
                    rec_t0 = now
                rec_time = (rec_frame_idx / rec_fps) if offline else max(0.0, now - rec_t0)
                tgt = perc.target or (float("nan"), float("nan"))
                rec_csv_writer.writerow([
                    f"{rec_time:.6f}", rec_frame_idx, int(cmd.steering), int(cmd.throttle),
                    cmd.state, perc.n_chain, len(perc.dashes),
                    f"{tgt[0]:.3f}", f"{tgt[1]:.3f}", f"{perc.curvature:.4f}",
                    f"{math.degrees(perc.turn_ahead):.1f}", f"{perc.contrast:.2f}",
                    f"{perc.road_v:.1f}", f"{perc.proc_ms:.1f}", f"{perc.hug_offset:.3f}",
                ])
                rec_frame_idx += 1
            if out_path and writer is None:
                writer_size = (view.shape[1], view.shape[0])
                writer = cv2.VideoWriter(
                    out_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps_src if offline else 25.0,
                    writer_size,
                )
            if writer is not None:
                frame_out = (
                    cv2.resize(view, writer_size, interpolation=cv2.INTER_AREA)
                    if writer_size is not None and (view.shape[1], view.shape[0]) != writer_size
                    else view
                )
                writer.write(frame_out)
            if not args.no_window:
                cv2.imshow(variant.window_name, view)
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
            if rec_orig_writer is not None:
                rec_orig_writer.release()
            if rec_overlay_writer is not None:
                rec_overlay_writer.release()
            if rec_csv_file is not None:
                rec_csv_file.close()
            if log_file is not None:
                log_file.close()
            minimap.finish(
                show_summary_window=not args.no_window,
                target_window_name=variant.window_name if not args.no_window else None,
                target_size=last_canvas_size,
            )
            cv2.destroyAllWindows()
            if instance_lock is not None:
                instance_lock.release()


def latency_test(args: argparse.Namespace) -> None:
    """Measure end-to-end camera latency with an on-screen clock (never sends car commands)."""
    camera = LatestFrame(args.video or RTSP_URL)
    if not camera.start():
        camera.release()
        raise RuntimeError("Could not open the camera stream")
    print("Point the car camera at this window.  SPACE = freeze / unfreeze, Q = quit.")
    t_start = time.monotonic()
    frozen = None
    last_seq, frames, fps, fps_t0 = -1, 0, 0.0, time.monotonic()
    try:
        while True:
            got = camera.latest()
            now = time.monotonic()
            if got is not None and got[2] != last_seq:
                last_seq = got[2]
                frames += 1
            if now - fps_t0 >= 1.0:
                fps, frames, fps_t0 = frames / (now - fps_t0), 0, now
            if frozen is None:
                head = np.full((150, 960, 3), 255, np.uint8)
                cv2.putText(head, f"{(now - t_start) % 100:06.2f}", (20, 125),
                            cv2.FONT_HERSHEY_DUPLEX, 4.2, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(head, f"camera fps {fps:4.1f}   SPACE freeze   Q quit", (560, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
                if got is not None:
                    img = got[0]
                    img = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])))
                else:
                    img = np.zeros((540, 960, 3), np.uint8)
                view = np.vstack([head, img])
            else:
                view = frozen
            cv2.imshow("Latency test", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                frozen = None if frozen is not None else view.copy()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_args(description: str = "Follow the toy-mat centre dashes.") -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--video", help="run on a recorded video instead of the car (never sends commands)")
    p.add_argument("--out", help="write the annotated view to this mp4")
    p.add_argument("--log", help="write a per-frame CSV log here (live runs log to ./logs by default)")
    p.add_argument("--record-dir", default=None, metavar="DIR",
                   help="record synchronized race triplet (original.mp4, overlay.mp4, commands.csv) into DIR")
    p.add_argument("--max-frames", type=int, default=0, metavar="N",
                   help="optional maximum number of frames to process (0 = unlimited)")
    p.add_argument("--no-window", action="store_true", help="do not open a window (offline testing)")
    p.add_argument("--ui-fps", type=float, default=0.0, metavar="HZ",
                   help="cap UI redraw rate in Hz while perception/control run at full camera FPS (0 = every frame)")
    p.add_argument("--no-car", action="store_true", help="live camera but never send drive commands")
    p.add_argument("--no-backup", action="store_true",
                   help="never reverse to finish a turn (B toggles it while driving)")
    p.add_argument("--steer-override", action="store_true",
                   help="full lock = STEER_OVERRIDE_TICKS each way (O toggles it while driving)")
    p.add_argument("--steady-speed", action="store_true",
                   help="never slow down for turns (S toggles it while driving)")
    p.add_argument("--auto-speed", action="store_true",
                   help="automatically vary speed by path straightness and sightline (U toggles while driving)")
    p.add_argument("--auto-speed-min", type=int, default=None, metavar="N",
                   help=f"minimum speed shift in automatic speed mode (default {AUTO_SPEED_MIN_SHIFT}; keys 1/2 adjust)")
    p.add_argument("--auto-speed-max", type=int, default=None, metavar="N",
                   help=f"maximum speed shift in automatic speed mode (default {AUTO_SPEED_MAX_SHIFT}; keys 3/4 adjust)")
    p.add_argument("--map-memory", action="store_true",
                   help="remember recent dash positions to bridge blind turns and filter stray dashes (L toggles)")
    p.add_argument("--turn-boost", type=float, default=None, metavar="N",
                   help=f"extra throttle steps at full lock (default {TURN_BOOST}; 0 = off)")
    p.add_argument("--line", choices=LINE_MODES, default=None,
                   help="racing line: racing (outside then inside curb), inside (inside curb only), off")
    p.add_argument("--latency-test", action="store_true",
                   help="measure the camera delay with an on-screen clock (never drives)")
    p.add_argument("--gpu", action="store_true",
                   help="run image preprocessing on the GPU via OpenCL (AMD/Intel/NVIDIA); "
                        "falls back to CPU if OpenCL is unavailable")
    p.add_argument("--polarity", choices=("auto", "bright", "dark"), default="auto",
                   help="auto-color mode only: detect polarity automatically or force bright/dark dashes")
    p.add_argument("--scan-frames", type=int, default=AUTO_SCAN_CONFIRM_FRAMES, metavar="N",
                   help=f"auto-color mode only: confirmed frames required to lock colours (default {AUTO_SCAN_CONFIRM_FRAMES})")
    return p.parse_args()


def main(variant: DriverVariant) -> None:
    """CLI entry point shared by `drive_white.py` and `drive_black.py`."""
    args = parse_args(variant.cli_description)
    if args.gpu:
        device = accel.enable_gpu()
        if device:
            print(f"GPU mode: OpenCL on {device}")
        else:
            print("GPU mode requested but OpenCL is unavailable -- running on CPU.")
    else:
        accel.disable_gpu()
        print("CPU mode (add --gpu to use OpenCL)")
    try:
        if args.latency_test:
            latency_test(args)
        else:
            run(args, variant)
    except AlreadyRunningError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
