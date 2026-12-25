"""Smart Road self-driving launcher: ``drive_auto`` + YOLO detector + behavior FSM.

Reuses ``AdaptiveDashFinder`` (via ``SmartDashFinder``), ``MatColorScanner``,
``LapController``, ``SafeSender``, ``display.draw_view``, and ``Minimap``
without modifying any existing files in ``modular_driver/``.

Run directly::

    python modular_driver/drive_smart.py
    python modular_driver/drive_smart.py --model training/models/best.onnx
    python modular_driver/drive_smart.py --video training/raw_videos/raw_red_light_20261221_153207.mp4

Hotkeys (in addition to all standard ``drive_auto`` keys):
    L = toggle lane mode (right <-> center)
    I = toggle red-light / pedestrian stopping (ON/OFF)
    J = toggle overtaking (ON/OFF)
    U = toggle automatic speed (ON/OFF; 1/2 min, 3/4 max)
    Y = toggle adaptive road width (AUTO <-> FIXED)
    5/6 = nudge fixed lane width narrower / wider
    C = record split/mark time next to timer
    W = spawn / clear virtual 2D crossing pedestrian
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __package__ in (None, ""):
    sys.path.insert(0, _PROJECT_ROOT)


def _resolve_project_path(path: str | None) -> str | None:
    """Resolve a path against CWD first, then fall back to the project root."""
    if not path or os.path.exists(path):
        return path
    candidate = os.path.join(_PROJECT_ROOT, path)
    if os.path.exists(candidate):
        return candidate
    return path

from modular_driver import accel
from modular_driver.beginner_car_control import CarController
from modular_driver.behavior import BehaviorController, BehaviorDecision, load_smart_config
from modular_driver.camera import LatestFrame, prepare_frame
from modular_driver.config import (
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
    FRAME_STALL_SECONDS,
    GAIN_MAX,
    LINE_MODES,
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
from modular_driver.controller import LapController
from modular_driver.display import (
    FOOTER_H,
    HEADER_H,
    TELEMETRY_H,
    compute_video_layout,
    create_minimap,
    draw_view,
)
from modular_driver.hardware import SafeSender
from modular_driver.models import Command, Perception
from modular_driver.perception_auto import MatColorScanner
from modular_driver.perception_objects import ObjectDetectorThread, ObjectPerception
from modular_driver.perception_smart import (
    RoadWidthEstimate,
    RoadWidthEstimator,
    SmartBlackDashFinder,
    SmartDashFinder,
    SmartDashMixin,
    SmartWhiteDashFinder,
    centerline_lateral_cm,
    create_smart_finder,
    measure_road_edges,
)
from modular_driver.runner import DriveTimer, format_timer
from modular_driver.virtual_pedestrian import (
    VirtualPedConfig,
    VirtualPedestrian,
    ensure_default_pedestrian_asset,
)

WINDOW_NAME = "Smart Road Driver (auto-color + YOLO)"

# BGR colors for detection boxes & behavior badge (ASCII labels only).
BOX_COLORS: dict[str, tuple[int, int, int]] = {
    "light_red": (50, 50, 255),
    "light_green": (60, 230, 80),
    "car": (240, 210, 50),
    "pedestrian": (30, 150, 255),
}

STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "CRUISE": (80, 210, 110),
    "APPROACH_STOP": (40, 195, 240),
    "BRAKING": (40, 80, 255),
    "STOPPED_RED": (50, 50, 245),
    "STOPPED_PED": (30, 140, 255),
    "FOLLOW": (235, 195, 60),
    "OVERTAKE_BACKOFF": (235, 165, 60),
    "CHANGE_LEFT": (235, 140, 80),
    "PASSING": (240, 120, 220),
    "CHANGE_RIGHT": (200, 180, 90),
    "ABORT_PASS": (60, 110, 245),
}


def _draw_smart_overlay(
    view: np.ndarray,
    raw_frame: np.ndarray,
    decision: BehaviorDecision,
    obj_perc: ObjectPerception,
    behavior: BehaviorController,
    finder: SmartDashMixin,
    vped: VirtualPedestrian | None = None,
    perc: Perception | None = None,
    width_state: RoadWidthEstimate | None = None,
    canvas_size: tuple[int, int] | None = None,
    drive_logic_tag: str = "SCAN",
) -> None:
    """Draw road-edge dots, YOLO boxes, and behavior banner onto the single unified video."""
    vh, vw = view.shape[:2]
    scol = STATE_COLORS.get(decision.state, (220, 220, 220))
    font = cv2.FONT_HERSHEY_SIMPLEX

    if perc is not None:
        work_h, work_w = perc.work.shape[:2]
        vw_vid, video_h, _, _, _ = compute_video_layout(
            work_w,
            work_h,
            has_minimap=True,
            canvas_size=canvas_size,
            full_frame_shape=raw_frame.shape[:2],
        )
    else:
        chrome_h = HEADER_H + TELEMETRY_H + FOOTER_H
        vw_vid = vw
        video_h = max(120, vh - chrome_h - 260)

    # 0. Subtle teal dots at detected left/right road edges inside the full-cam viewport
    if (
        width_state is not None
        and width_state.auto_enabled
        and width_state.edge_points
        and perc is not None
        and perc.cam is not None
    ):
        cam = perc.cam
        work_h, work_w = perc.work.shape[:2]
        sx = vw_vid / float(max(1, work_w))
        sy = video_h / float(max(1.0, cam.full_height))
        y_off = float(cam.crop_top) * sy
        ex_arr = np.array([pt[0] for pt in width_state.edge_points], dtype=np.float64)
        ez_arr = np.array([pt[1] for pt in width_state.edge_points], dtype=np.float64)
        px_arr, py_arr = cam.to_image(ex_arr, ez_arr)
        for px_f, py_f in zip(px_arr, py_arr):
            ix = int(round(float(px_f) * sx))
            iy = HEADER_H + int(round(float(py_f) * sy + y_off))
            if 2 <= ix < vw_vid - 2 and HEADER_H + 2 <= iy < HEADER_H + video_h - 2:
                cv2.circle(view, (ix, iy), 3, (220, 210, 60), -1, cv2.LINE_AA)

    # 1. Draw YOLO bounding boxes directly on the unified full-camera video viewport
    for obj in obj_perc.objects:
        x1, y1, x2, y2 = obj.box_norm
        p1 = (
            max(0, min(vw_vid - 1, int(round(x1 * vw_vid)))),
            max(HEADER_H, min(HEADER_H + video_h - 1, HEADER_H + int(round(y1 * video_h)))),
        )
        p2 = (
            max(0, min(vw_vid - 1, int(round(x2 * vw_vid)))),
            max(HEADER_H, min(HEADER_H + video_h - 1, HEADER_H + int(round(y2 * video_h)))),
        )
        col = BOX_COLORS.get(obj.label, (230, 230, 230))
        tag = obj.label
        if obj.label == "car" and behavior.lane_mode == "right":
            lx = centerline_lateral_cm(perc, obj.x_cm, obj.z_cm, behavior.cfg.camera_height_cm)
            is_left = (
                lx < behavior.cfg.right_lane_min_x_cm
                if lx is not None
                else obj.x_cm < behavior.cfg.right_cam_min_x_cm
            )
            if is_left:
                col = (160, 170, 185)
                tag = "car[L]"
            else:
                tag = "car[R]"
        cv2.rectangle(view, p1, p2, col, 2)
        lbl = f"{tag} {obj.z_cm:.0f}cm {obj.conf:.2f}"
        (lw, lh), _ = cv2.getTextSize(lbl, font, 0.38, 1)
        lx0 = max(2, min(vw_vid - lw - 6, p1[0]))
        ly1 = max(HEADER_H + lh + 4, p1[1] - 2)
        ly0 = max(HEADER_H, ly1 - lh - 4)
        cv2.rectangle(view, (lx0, ly0), (lx0 + lw + 6, ly1), (14, 14, 18), -1)
        cv2.putText(view, lbl, (lx0 + 3, ly1 - 3), font, 0.38, col, 1, cv2.LINE_AA)

    # 2. Top-left compact behavior banner (drawn above boxes so status stays readable)
    bx0, by0 = 12, HEADER_H + 8
    lane_str = "CENTER" if behavior.lane_mode == "center" else (
        "LEFT" if finder.current_lane_offset < -0.25 else "RIGHT"
    )
    stop_str = "ON" if behavior.stop_enabled else "OFF"
    ovtk_str = "ON" if behavior.overtake_enabled else "OFF"
    ped_str = vped.status_tag() if vped is not None else "OFF[W]"
    width_str = ""
    if width_state is not None:
        w_mode = "A" if width_state.auto_enabled else "F"
        width_str = f" | W:{width_state.lane_width_ch:.1f}ch({w_mode})[Y]"
    det_str = (
        f"YOLO {obj_perc.det_ms:4.0f}ms {obj_perc.det_fps:3.0f}Hz"
        if obj_perc.model_loaded
        else "NO MODEL (drop best.onnx in training/models/)"
    )
    line1 = f"{decision.state} | {drive_logic_tag} | {lane_str}[L]{width_str} | STOP:{stop_str}[I] OVTK:{ovtk_str}[J]"
    line2 = f"{det_str} | PED:{ped_str} | {decision.reason}"
    (w1, _), _ = cv2.getTextSize(line1, font, 0.42, 1)
    (w2, _), _ = cv2.getTextSize(line2, font, 0.36, 1)
    bw = min(vw - 24, max(w1, w2) + 22)
    bh = 40

    # Semi-transparent banner backdrop so crossing pedestrians remain visible behind it.
    roi = view[by0 : by0 + bh, bx0 : bx0 + bw]
    dark = np.full_like(roi, (14, 14, 18))
    cv2.addWeighted(dark, 0.72, roi, 0.28, 0.0, roi)
    cv2.rectangle(view, (bx0, by0), (bx0 + bw, by0 + bh), scol, 1)
    cv2.rectangle(view, (bx0, by0), (bx0 + 5, by0 + bh), scol, -1)
    cv2.putText(view, line1, (bx0 + 11, by0 + 17), font, 0.42, (240, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(view, line2, (bx0 + 11, by0 + 33), font, 0.36, (185, 185, 198), 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smart Road self-driving RC car (drive_auto + YOLO + FSM).")
    p.add_argument("--model", default="training/models/best.onnx", help="Path to exported YOLO ONNX model")
    p.add_argument("--classes", default="training/models/class_names.json", help="Path to class_names.json")
    p.add_argument("--calibration", default="training/calibration.json", help="Path to calibration.json")
    p.add_argument("--conf", type=float, default=0.40, help="YOLO confidence threshold (default: 0.40)")
    p.add_argument("--imgsz", type=int, default=416, help="YOLO input size (default: 416)")
    p.add_argument("--lane", choices=("right", "center"), default="right", help="Default driving lane")
    p.add_argument("--road-width", type=float, default=None, help="Manual curb-to-curb road width in cm (disables auto-width)")
    p.add_argument("--lane-width", type=float, default=None, help="Manual single-lane width in cm (disables auto-width)")
    p.add_argument("--no-auto-width", action="store_true", help="Keep lane width fixed to calibration.json / CLI value")
    p.add_argument("--lane-pos", type=float, default=0.50, help="Lateral target fraction inside lane (default: 0.50)")
    p.add_argument("--no-overtake", action="store_true", help="Disable overtaking (J toggles live)")
    p.add_argument("--no-stop", action="store_true", help="Disable red-light/pedestrian stopping (I toggles live)")
    p.add_argument("--auto-speed", action="store_true", help="Automatically vary speed by path straightness and sightline (U toggles live)")
    p.add_argument("--auto-speed-min", type=int, default=None, metavar="N", help=f"Minimum speed shift in auto-speed mode (default {AUTO_SPEED_MIN_SHIFT}; keys 1/2 adjust)")
    p.add_argument("--auto-speed-max", type=int, default=None, metavar="N", help=f"Maximum speed shift in auto-speed mode (default {AUTO_SPEED_MAX_SHIFT}; keys 3/4 adjust)")
    p.add_argument("--ped-image", default=None, help="Optional custom 2D PNG/JPG image for virtual crossing pedestrian (W key)")
    p.add_argument("--ped-spawn-cm", type=float, default=46.0, help="Initial spawn distance (cm) for virtual pedestrian (default: 46)")
    p.add_argument("--ped-trigger-frame", type=int, default=0, help="Offline test helper: auto-spawn virtual pedestrian on frame N (0=off)")
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for offline tests (0=unlimited)")
    # Standard driver flags
    p.add_argument("--video", help="Run on a recorded raw video instead of the car (never sends commands)")
    p.add_argument("--out", help="Write the annotated view to this MP4")
    p.add_argument("--log", help="Write a per-frame CSV log here (live runs log to ./logs by default)")
    p.add_argument("--no-window", action="store_true", help="Do not open a window (offline testing)")
    p.add_argument("--no-car", action="store_true", help="Live camera but never send drive commands")
    p.add_argument("--no-backup", action="store_true", help="Disable three-point turn backup")
    p.add_argument("--steer-override", action="store_true", help="Enable steering override ticks")
    p.add_argument("--steady-speed", action="store_true", help="Keep steady speed in turns")
    p.add_argument("--turn-boost", type=float, default=None, metavar="N", help="Extra throttle at full lock")
    p.add_argument("--line", choices=LINE_MODES, default=None, help="Racing line mode")
    p.add_argument("--gpu", action="store_true", help="Use OpenCL GPU acceleration for preprocessing")
    p.add_argument("--polarity", choices=("auto", "bright", "dark"), default="auto", help="Dash polarity")
    p.add_argument("--scan-frames", type=int, default=AUTO_SCAN_CONFIRM_FRAMES, help="Frames to lock color")
    return p.parse_args()


def run(args: argparse.Namespace) -> None:
    model_path = _resolve_project_path(args.model)
    classes_path = _resolve_project_path(args.classes)
    calibration_path = _resolve_project_path(args.calibration)
    video_path = _resolve_project_path(args.video)

    offline = video_path is not None
    source = video_path if offline else RTSP_URL

    # Load physical calibration from Day 1 measurements and apply optional CLI width overrides.
    smart_cfg = load_smart_config(calibration_path)
    smart_cfg.lane_pos_frac = float(np.clip(args.lane_pos, 0.25, 0.65))
    h_cm = max(0.5, smart_cfg.camera_height_cm)
    if args.lane_width is not None:
        init_lane_ch = float(args.lane_width) / h_cm
    elif args.road_width is not None:
        init_lane_ch = (0.5 * float(args.road_width)) / h_cm
    else:
        init_lane_ch = smart_cfg.lane_width_cm / h_cm
    auto_width = (not args.no_auto_width) and (args.road_width is None) and (args.lane_width is None)
    width_est = RoadWidthEstimator(init_lane_ch, auto_enabled=auto_width)
    smart_cfg.apply_road_width(init_lane_ch, init_lane_ch, lane_pos_frac=smart_cfg.lane_pos_frac)
    w_mode_lbl = "AUTO" if auto_width else "FIXED"
    print(
        f"[SMART] Calibration: lane_offset=+{smart_cfg.right_lane_offset_ch:.2f}/{smart_cfg.left_lane_offset_ch:.2f}ch "
        f"(cam_h={smart_cfg.camera_height_cm:.1f}cm, lane_w={smart_cfg.lane_width_cm:.1f}cm, width={w_mode_lbl}), "
        f"brake={smart_cfg.brake_ms}ms lvl={smart_cfg.brake_level} "
        f"(stop_dist={smart_cfg.stop_distance_cm:.1f}cm, red_trigger={smart_cfg.red_stop_trigger_cm:.1f}cm)"
    )

    camera = LatestFrame(source, prepare=None) if not offline else None
    cap = None
    fps_src = 25.0
    if offline:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    elif not camera.start():
        camera.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    car = None
    if not offline and not args.no_car:
        car = CarController()
        car.stop_and_center()
    sender = SafeSender(car)

    detector = ObjectDetectorThread(
        model_path=model_path,
        classes_path=classes_path,
        imgsz=args.imgsz,
        conf_thr=args.conf,
        camera_height_cm=smart_cfg.camera_height_cm,
    )
    if detector.model_loaded:
        print(f"[SMART] YOLO model loaded: {model_path} (classes: {detector.class_names})")
    if not offline:
        detector.start()

    finder: SmartDashMixin = SmartDashFinder()
    finder.line_mode = args.line if args.line is not None else "off"
    finder.flex_dashes = False
    drive_logic_tag = "SCAN"
    scanner = MatColorScanner(
        confirm_frames=max(1, int(args.scan_frames)),
        forced_polarity=args.polarity,
    )
    scanner.set_flex_dashes(False)

    controller = LapController()
    default_gain = STEER_GAIN
    controller.gain = default_gain
    controller.manual_trim = 0
    controller.speed_shift = DEFAULT_SPEED_SHIFT
    controller.steady_speed = args.steady_speed or STEADY_SPEED
    controller.auto_speed = bool(args.auto_speed) or AUTO_SPEED
    controller.set_auto_speed_bounds(
        AUTO_SPEED_MIN_SHIFT if args.auto_speed_min is None else args.auto_speed_min,
        AUTO_SPEED_MAX_SHIFT if args.auto_speed_max is None else args.auto_speed_max,
    )
    controller.turn_boost = max(0.0, args.turn_boost) if args.turn_boost is not None else float(TURN_BOOST)
    controller.backup_enabled = BACKUP_ENABLED and not args.no_backup
    controller.backup_speed = BACKUP_SPEED_LEVEL
    controller.steer_override = STEER_OVERRIDE or args.steer_override

    behavior = BehaviorController(smart_cfg)
    behavior.lane_mode = args.lane
    behavior.stop_enabled = not args.no_stop
    behavior.overtake_enabled = not args.no_overtake
    timer = DriveTimer()

    ped_img_path = _resolve_project_path(args.ped_image) if args.ped_image else ensure_default_pedestrian_asset(
        os.path.join(_PROJECT_ROOT, "assets", "pedestrian_2d.png")
    )
    vped = VirtualPedestrian(
        VirtualPedConfig(
            spawn_z_cm=max(22.0, float(args.ped_spawn_cm)),
            camera_height_cm=smart_cfg.camera_height_cm,
        ),
        image_path=ped_img_path,
        use_animated_walk=(args.ped_image is None),
    )

    grid = False
    show_mask = False
    fullscreen = False
    last_canvas_size: tuple[int, int] | None = None
    if not args.no_window:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1024, 840)
    minimap = create_minimap(
        window_name=WINDOW_NAME,
        mode_label="Smart: Scanning...",
        show_paint_feedback=False,
    )

    width_state = width_est.current()

    def _apply_width(est: RoadWidthEstimate) -> None:
        smart_cfg.apply_road_width(est.left_lane_ch, est.right_lane_ch)
        finder.lane_width_ch = min(est.left_lane_ch, est.right_lane_ch)
        shift_ch = smart_cfg.right_lane_offset_ch + abs(smart_cfg.left_lane_offset_ch)
        finder.lane_slew_per_frame = max(0.10, shift_ch / max(10.0, smart_cfg.lane_change_sec * 18.0))
        minimap.road_half_width = est.lane_width_ch
        lane_off_cm = (
            (smart_cfg.right_lane_offset_ch if behavior.lane_mode == "right" else 0.0)
            * smart_cfg.camera_height_cm
        )
        vped.set_road_geometry(
            smart_cfg.left_lane_width_cm,
            smart_cfg.right_lane_width_cm,
            lane_off_cm,
        )

    _apply_width(width_state)

    writer = None
    writer_size: tuple[int, int] | None = None
    log_file = None
    log_writer = None
    log_path = args.log
    if log_path is None and not offline:
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join("logs", f"smart_drive_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "t", "state", "steering", "throttle", "n_dashes", "n_candidates",
            "target_x", "target_z", "curvature", "turn_ahead_deg", "contrast", "road_v",
            "proc_ms", "hug_offset",
            "behavior_state", "lane_offset_ch", "n_objects", "lead_z_cm",
            "light_state", "light_z_cm", "ped_z_cm", "det_ms",
            "left_lane_ch", "right_lane_ch",
        ])
    out_path = args.out

    print(
        "Smart Road driver ready — scanning path colours."
        + ("  OFFLINE VIDEO TEST" if offline else "  Car is DISARMED.")
    )
    if not offline:
        print("Keys: A=arm, X/Space=stop, C=mark-time, D=rescan, L=lane, I=stop-rule, J=overtake, U=auto-speed, Y=auto-width, 5/6=width-/+, W=pedestrian, Q/Esc=quit")
        print(f"Throttle straight/curve = {THROTTLE_STRAIGHT}/{THROTTLE_CURVE}; use +/- to adjust.")

    last_seq = -1
    last_frame_time = time.monotonic()
    frames = 0
    total_frames = 0
    fps_t0 = time.monotonic()
    fps = 0.0
    sim_t = 0.0
    pending_keys: list[int] = []
    perc = None
    view = None
    try:
        while True:
            if args.max_frames and total_frames >= args.max_frames:
                break
            if offline:
                ok, raw_frame = cap.read()
                if not ok:
                    break
                sim_t += 1.0 / fps_src
                now = sim_t
                age_ms = 0.0
                seq = total_frames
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
                    if key in (ord("x"), ord("X")):
                        controller.disarm()
                        behavior.reset()
                        vped.reset()
                        sender.set(CENTER, THROTTLE_STOP)
                        action = timer.on_x_press(now)
                        if action == "stopped":
                            print(f"Timer stopped at {format_timer(timer.elapsed(now))} (press X again to reset)")
                        else:
                            print("Timer reset to 00:00.00")
                    elif key == ord(" "):
                        controller.disarm()
                        behavior.reset()
                        vped.reset()
                        timer.stop(now)
                        sender.set(CENTER, THROTTLE_STOP)
                    elif key in (ord("c"), ord("C")):
                        idx, t_mark, delta = timer.mark(now)
                        delta_txt = f" (+{format_timer(delta)})" if delta is not None else ""
                        print(f"Timer mark #{idx}: {format_timer(t_mark)}{delta_txt}")
                    elif key != 255:
                        pending_keys.append(key)
                    continue
                raw_frame, stamp, last_seq = got
                last_frame_time = now
                age_ms = (now - stamp) * 1000.0
                seq = last_seq

            total_frames += 1

            if (
                args.ped_trigger_frame > 0
                and total_frames == args.ped_trigger_frame
                and scanner.locked
                and not vped.active
            ):
                vped.spawn(now)
                print(f"[VPED] Auto-spawned 2D pedestrian at {vped.z_cm:.0f}cm (frame {total_frames}).")

            # Composite active 2D virtual pedestrian onto a copy of the frame before YOLO & lane crop.
            frame_view = (
                vped.composite(raw_frame, horizon_frac=finder.horizon)
                if (vped.active and scanner.locked)
                else raw_frame
            )

            # Feed full uncropped frame to YOLO detector (async live / sync offline).
            if offline:
                obj_perc = detector.infer_sync(frame_view, seq, now, horizon_frac=finder.horizon)
            else:
                detector.submit(frame_view, seq, horizon_frac=finder.horizon)
                obj_perc = detector.latest()

            if vped.active and scanner.locked:
                obj_perc = vped.merge_into_perception(
                    obj_perc, frame_view.shape[1], frame_view.shape[0], horizon_frac=finder.horizon
                )

            # Prepare lane-crop view (exact drive_auto.py geometry).
            prep = prepare_frame(frame_view, extra_top_fraction=0.0)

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
                if not scanner.locked:
                    print("Still scanning path colours -- wait for colour lock before pressing A.")
                else:
                    controller.arm(now)
                    timer.start(now)
            elif key in (ord("d"), ord("D")):
                if controller.armed:
                    print("Disarm first (X/Space) before pressing D to re-scan colours.")
                else:
                    scanner.reset()
                    prev_line_mode = finder.line_mode
                    finder = SmartDashFinder()
                    finder.line_mode = prev_line_mode
                    finder.flex_dashes = False
                    drive_logic_tag = "SCAN"
                    width_est.reset()
                    width_state = width_est.current()
                    _apply_width(width_state)
                    vped.reset()
                    minimap.show_paint_feedback = False
                    minimap.mode_label = "Smart: Scanning..."
                    print("Re-scanning path colours & road width...")
            elif key in (ord("x"), ord("X")):
                controller.disarm()
                behavior.reset()
                vped.reset()
                sender.set(CENTER, THROTTLE_STOP)
                action = timer.on_x_press(now)
                if action == "stopped":
                    print(f"Timer stopped at {format_timer(timer.elapsed(now))} (press X again to reset)")
                else:
                    print("Timer reset to 00:00.00")
            elif key == ord(" "):
                controller.disarm()
                behavior.reset()
                vped.reset()
                timer.stop(now)
                sender.set(CENTER, THROTTLE_STOP)
            elif key in (ord("c"), ord("C")):
                idx, t_mark, delta = timer.mark(now)
                delta_txt = f" (+{format_timer(delta)})" if delta is not None else ""
                print(f"Timer mark #{idx}: {format_timer(t_mark)}{delta_txt}")
            elif key in (ord("l"), ord("L")):
                behavior.lane_mode = "center" if behavior.lane_mode == "right" else "right"
                print(f"Lane mode: {behavior.lane_mode}")
            elif key in (ord("i"), ord("I")):
                behavior.stop_enabled = not behavior.stop_enabled
                print("Red-light / pedestrian stopping:", "ON" if behavior.stop_enabled else "OFF")
            elif key in (ord("j"), ord("J")):
                behavior.overtake_enabled = not behavior.overtake_enabled
                print("Overtaking:", "ON" if behavior.overtake_enabled else "OFF")
            elif key in (ord("u"), ord("U")):
                controller.auto_speed = not controller.auto_speed
                lo_t, hi_t = controller.auto_speed_throttle_bounds()
                print(
                    "Automatic speed:",
                    "ON" if controller.auto_speed else "OFF",
                    f"(range {controller.auto_speed_min:+d}..{controller.auto_speed_max:+d}, throttle {lo_t}..{hi_t})",
                )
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
            elif key in (ord("y"), ord("Y")):
                width_est.auto_enabled = not width_est.auto_enabled
                width_state = width_est.current()
                _apply_width(width_state)
                print(
                    "Adaptive road width:",
                    "AUTO" if width_est.auto_enabled else "FIXED",
                    f"(L={width_state.left_lane_ch:.2f}ch R={width_state.right_lane_ch:.2f}ch, "
                    f"offset=+{smart_cfg.right_lane_offset_ch:.2f}/{smart_cfg.left_lane_offset_ch:.2f}ch)",
                )
            elif key in (ord("5"), ord("6")):
                delta = -0.15 if key == ord("5") else 0.15
                width_state = width_est.nudge(delta)
                _apply_width(width_state)
                print(
                    f"Fixed lane width: {width_state.lane_width_ch:.2f}ch "
                    f"({smart_cfg.lane_width_cm:.1f}cm, offset=+{smart_cfg.right_lane_offset_ch:.2f}/{smart_cfg.left_lane_offset_ch:.2f}ch)"
                )
            elif key in (ord("w"), ord("W")):
                if not scanner.locked:
                    print("[VPED] Wait for colour lock before spawning virtual pedestrian (W).")
                elif vped.active:
                    vped.reset()
                    print("[VPED] Cleared virtual pedestrian.")
                else:
                    vped.spawn(now)
                    note = "" if behavior.stop_enabled else " (STOP is OFF -- press I to enable stopping)"
                    print(f"[VPED] Spawned 2D pedestrian at {vped.z_cm:.0f}cm willing to cross.{note}")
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
                print(f"Reverse speed: {controller.backup_speed}x")
            elif key in (ord("n"), ord("N")):
                controller.gain = default_gain
                print(f"Gain reset: {controller.gain:.1f}")
            elif key in (ord("b"), ord("B")):
                controller.backup_enabled = not controller.backup_enabled
            elif key in (ord("s"), ord("S")):
                controller.steady_speed = not controller.steady_speed
            elif key in (ord("t"), ord("T")):
                next_levels = [v for v in TURN_BOOST_LEVELS if v > controller.turn_boost]
                controller.turn_boost = float(next_levels[0] if next_levels else TURN_BOOST_LEVELS[0])
            elif key in (ord("o"), ord("O")):
                controller.steer_override = not controller.steer_override
                print(f"Steering override ({STEER_OVERRIDE_TICKS}):", "ON" if controller.steer_override else "OFF")
            elif key in (ord("v"), ord("V"), ord("h"), ord("H")):
                k = LINE_MODES.index(finder.line_mode)
                finder.line_mode = LINE_MODES[(k + 1) % len(LINE_MODES)]
            elif key in (ord("z"), ord("Z")) and not args.no_window:
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key in (ord("g"), ord("G")):
                grid = not grid
            elif key in (ord("k"), ord("K")) and perc is not None:
                est = finder.estimate_horizon(perc.chain)
                if est is not None:
                    frac, period, err = est
                    print(f"K: horizon {frac:.3f}, dash period {period:.2f}, fit error {err:.3f}")
                    finder.set_horizon(frac)
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
            elif key in (ord("p"), ord("P")) and view is not None:
                os.makedirs("assets", exist_ok=True)
                name = os.path.join("assets", f"smart_drive_{int(time.time())}.png")
                cv2.imwrite(name, view)
                print("Saved", name)
            elif key in (ord("r"), ord("R")) and not offline and view is not None:
                if writer is None:
                    os.makedirs("logs", exist_ok=True)
                    out_path = os.path.join("logs", f"smart_drive_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                    writer_size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, writer_size)
                else:
                    writer.release()
                    writer, writer_size, out_path = None, None, None

            # Mask out dashes inside detected car/pedestrian boxes.
            ignore_boxes = [
                obj.box_norm for obj in obj_perc.objects if obj.label in ("car", "pedestrian")
            ]
            finder.set_ignore_boxes(ignore_boxes)

            scan_progress = None
            if not scanner.locked:
                scan = scanner.step(prep, want_mask=show_mask)
                perc = scan.preview_perc
                scan_progress = (scan.progress, scan.total)
                if (
                    width_est.auto_enabled
                    and scan.leading_polarity in scanner._probes
                    and perc is not None
                    and perc.n_chain >= 2
                ):
                    wl, wr, epts = measure_road_edges(
                        scanner._probes[scan.leading_polarity],
                        perc,
                        ignore_boxes_norm=ignore_boxes,
                    )
                    width_state = width_est.update(wl, wr, now, fast=True, edge_points=epts)
                    _apply_width(width_state)
                if scan.locked_profile is not None:
                    prof = scan.locked_profile
                    prev_line_mode = finder.line_mode
                    prev_slew = finder.lane_slew_per_frame
                    prev_target_off = finder.target_lane_offset
                    prev_cur_off = finder.current_lane_offset
                    finder = create_smart_finder(prof.polarity, lane_slew_per_frame=prev_slew)
                    finder.line_mode = prev_line_mode
                    finder.flex_dashes = False
                    finder.target_lane_offset = prev_target_off
                    finder.current_lane_offset = prev_cur_off
                    finder.set_horizon(scan.best_horizon)
                    finder.set_ignore_boxes(ignore_boxes)
                    _apply_width(width_state)
                    if isinstance(finder, SmartWhiteDashFinder):
                        drive_logic_tag = "WHITE"
                        logic_desc = "WHITE (drive_white)"
                        minimap.show_paint_feedback = True
                        minimap.mode_label = f"Smart-White: {prof.short_label}"
                    elif isinstance(finder, SmartBlackDashFinder):
                        drive_logic_tag = "BLACK"
                        logic_desc = "BLACK (drive_black)"
                        minimap.show_paint_feedback = False
                        minimap.mode_label = f"Smart-Black: {prof.short_label}"
                    else:
                        drive_logic_tag = "AUTO"
                        logic_desc = "AUTO (drive_auto)"
                        if isinstance(finder, SmartDashFinder):
                            finder.set_profile(prof)
                        minimap.show_paint_feedback = False
                        minimap.mode_label = f"Smart: {prof.short_label}"
                    print(
                        f"[AUTO-COLOR] Locked: {prof.short_label} (sep={prof.color_sep:.1f}) "
                        f"-> driving logic: {logic_desc} | "
                        f"road_w={smart_cfg.road_width_cm:.1f}cm "
                        f"(L={width_state.left_lane_ch:.2f}ch R={width_state.right_lane_ch:.2f}ch, "
                        f"offset=+{smart_cfg.right_lane_offset_ch:.2f}/{smart_cfg.left_lane_offset_ch:.2f}ch)"
                    )
                    if offline:
                        print("[AUTO-COLOR] Offline video test: arming now.")
                        controller.arm(now)
                        timer.start(now)
                    else:
                        print("[AUTO-COLOR] Ready! Press A to start driving, or D to re-scan.")
                    base_cmd = Command(
                        CENTER,
                        THROTTLE_STOP,
                        state="DISARMED",
                        detail=f"READY [{prof.short_label}] - A to arm, D to rescan",
                    )
                else:
                    base_cmd = Command(CENTER, THROTTLE_STOP, state="SCANNING", detail=scan.status_text)
                decision = behavior.update(base_cmd, perc, obj_perc, now, armed=False)
                cmd = base_cmd
                sender.set(CENTER, THROTTLE_STOP)
            else:
                finder.turn_hint = controller.turn_hint(now) if controller.armed else 0.0
                perc = finder.find(prep, want_mask=show_mask)
                base_cmd = controller.update(perc, now)
                if width_est.auto_enabled and (
                    not controller.armed or base_cmd.state not in ("BACKUP", "LOST", "SEARCH")
                ):
                    wl, wr, epts = finder.measure_road_width(perc)
                    width_state = width_est.update(
                        wl, wr, now, fast=(not controller.armed), edge_points=epts
                    )
                    _apply_width(width_state)
                elif width_est.auto_enabled:
                    width_est.clear_edge_points()
                    width_state = width_est.current()
                decision = behavior.update(base_cmd, perc, obj_perc, now, armed=controller.armed)
                # Prevent LapController's 3-point BACKUP from triggering ONLY while BehaviorController
                # intentionally holds the car for a red light, pedestrian, lead car, or overtake backoff.
                # Do NOT wipe _search_since during CRUISE SEARCH (or Backup #2/#3 can never fire).
                if (
                    decision.state in ("BRAKING", "STOPPED_RED", "STOPPED_PED", "OVERTAKE_BACKOFF")
                    or (decision.state == "FOLLOW" and decision.command.throttle == THROTTLE_STOP)
                ):
                    controller._search_since = None
                finder.set_lane_offset(decision.target_lane_offset)
                cmd = decision.command
                if scanner.profile is not None and cmd.state == "DISARMED":
                    cmd = Command(
                        cmd.steering,
                        cmd.throttle,
                        state=cmd.state,
                        detail=f"READY [{scanner.profile.short_label}] - A to arm, D to rescan",
                    )
                sender.set(cmd.steering, cmd.throttle)
                vped_evt = vped.step(
                    now,
                    throttle=cmd.throttle,
                    behavior_state=decision.state,
                    armed=controller.armed,
                    stop_enabled=behavior.stop_enabled,
                    stop_trigger_cm=smart_cfg.ped_stop_trigger_cm,
                )
                if vped_evt == "crossing":
                    print("[VPED] Car stopped -- pedestrian is crossing the road...")
                elif vped_evt == "cleared":
                    print("[VPED] Pedestrian finished crossing and disappeared.")

            frames += 1
            if now - fps_t0 >= 1.0 and not offline:
                fps = frames / (now - fps_t0)
                frames, fps_t0 = 0, now

            if log_writer is not None:
                tgt = perc.target or (float("nan"), float("nan"))
                lead_z = f"{decision.lead_car.z_cm:.1f}" if decision.lead_car else ""
                light_st = decision.active_light.label if decision.active_light else ""
                light_z = f"{decision.active_light.z_cm:.1f}" if decision.active_light else ""
                ped_z = f"{decision.active_ped.z_cm:.1f}" if decision.active_ped else ""
                log_writer.writerow([
                    f"{now:.3f}", cmd.state, cmd.steering, cmd.throttle, perc.n_chain, len(perc.dashes),
                    f"{tgt[0]:.3f}", f"{tgt[1]:.3f}", f"{perc.curvature:.4f}",
                    f"{math.degrees(perc.turn_ahead):.1f}", f"{perc.contrast:.2f}", f"{perc.road_v:.1f}",
                    f"{perc.proc_ms:.1f}", f"{perc.hug_offset:.3f}",
                    decision.state, f"{finder.current_lane_offset:.3f}", len(obj_perc.objects), lead_z,
                    light_st, light_z, ped_z, f"{obj_perc.det_ms:.1f}",
                    f"{width_state.left_lane_ch:.3f}", f"{width_state.right_lane_ch:.3f}",
                ])

            info = {
                "gain": controller.gain,
                "turn_trim": controller.turn_trim,
                "line_mode": finder.line_mode,
                "steady": controller.steady_speed,
                "auto_speed": controller.auto_speed,
                "auto_speed_min": controller.auto_speed_min,
                "auto_speed_max": controller.auto_speed_max,
                "auto_speed_level": controller.auto_speed_level,
                "turn_boost": controller.turn_boost,
                "backup": controller.backup_enabled,
                "backup_speed": controller.backup_speed,
                "override": controller.steer_override,
                "shift": controller.speed_shift,
                "age_ms": age_ms,
                "fps": fps,
                "auto_color": True,
                "color_profile": scanner.profile,
                "scan_progress": scan_progress,
                "has_tuning": False,
                "timer_sec": timer.elapsed(now),
                "timer_running": timer.running,
                "timer_mark_sec": timer.mark_sec,
                "timer_mark_idx": timer.mark_count,
            }
            minimap.record_metrics(perc, cmd, info, now)

            if not args.no_window or out_path:
                canvas_size: tuple[int, int] | None = None
                if not args.no_window:
                    try:
                        _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
                        if win_w >= 480 and win_h >= 360:
                            canvas_size = (int(win_w), int(win_h))
                            last_canvas_size = canvas_size
                    except cv2.error:
                        canvas_size = last_canvas_size
                view = draw_view(
                    perc, cmd, info, grid, show_mask,
                    minimap=minimap, now=now, canvas_size=canvas_size,
                    full_frame=frame_view,
                )
                _draw_smart_overlay(
                    view,
                    frame_view,
                    decision,
                    obj_perc,
                    behavior,
                    finder,
                    vped=vped,
                    perc=perc,
                    width_state=width_state,
                    canvas_size=canvas_size,
                    drive_logic_tag=drive_logic_tag,
                )

                if out_path and writer is None:
                    writer_size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src if offline else 25.0, writer_size)
                if writer is not None:
                    frame_out = (
                        cv2.resize(view, writer_size, interpolation=cv2.INTER_AREA)
                        if writer_size is not None and (view.shape[1], view.shape[0]) != writer_size
                        else view
                    )
                    writer.write(frame_out)
                if not args.no_window:
                    cv2.imshow(WINDOW_NAME, view)
    finally:
        print(f"[SMART] Finished {total_frames} frames. Stopping and centring the car.")
        detector.stop()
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
            minimap.finish(
                show_summary_window=not args.no_window,
                target_window_name=WINDOW_NAME if not args.no_window else None,
                target_size=last_canvas_size,
            )
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.gpu:
        device = accel.enable_gpu()
        print(f"GPU mode: OpenCL on {device}" if device else "GPU unavailable -- CPU mode.")
    else:
        accel.disable_gpu()
    run(args)


if __name__ == "__main__":
    main()
