"""Offline verification suite for the Smart Road runtime stack.

Tests:
1. ``perception_objects``: letterbox, YOLO decode + NMS, distance estimation, tracker.
2. ``perception_smart``: real video auto-color lock, car-box masking, right/left lane offset.
3. ``behavior``: red-light braking, pedestrian braking, follow & overtake, curve guard,
   mid-overtake red-light interrupt, and RL observation vector shape/finiteness.
"""
from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modular_driver.behavior import BehaviorController, load_smart_config
from modular_driver.camera import prepare_frame
from modular_driver.config import CENTER, THROTTLE_STOP
from modular_driver.models import Command, Dash, Perception
from modular_driver.perception_auto import MatColorScanner
from modular_driver.perception_objects import (
    DEFAULT_CLASS_NAMES,
    DetectedObject,
    ObjectPerception,
    ObjectTracker,
    canonicalize_label,
    decode_yolo_output,
    estimate_distance_cm,
    is_plausible_car_detection,
    letterbox_bgr,
)
from modular_driver.perception_black import BlackDashFinder
from modular_driver.perception_smart import (
    RoadWidthEstimator,
    SmartBlackDashFinder,
    SmartDashFinder,
    SmartWhiteDashFinder,
    centerline_lateral_cm,
    create_smart_finder,
    is_straight_for_overtake,
    measure_road_edges,
)
from modular_driver.perception_white import WhiteDashFinder
from modular_driver.virtual_pedestrian import (
    VirtualPedConfig,
    VirtualPedestrian,
    ensure_default_pedestrian_asset,
)


def test_perception_objects() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad_x, pad_y = letterbox_bgr(img, 416)
    assert padded.shape == (416, 416, 3), f"bad shape {padded.shape}"
    assert pad_x == 0 and pad_y > 0

    # Synthetic Ultralytics output (1, 4+C, N) with 2 overlapping red-light boxes + 1 car box.
    raw = np.zeros((1, 4 + len(DEFAULT_CLASS_NAMES), 10), dtype=np.float32)
    # Box 0: light_red (cls 2) high conf
    raw[0, :4, 0] = [250.0, 180.0, 40.0, 90.0]
    raw[0, 4 + 2, 0] = 0.92
    # Box 1: duplicate light_red overlapping Box 0 (should be suppressed by NMS)
    raw[0, :4, 1] = [252.0, 181.0, 40.0, 90.0]
    raw[0, 4 + 2, 1] = 0.70
    # Box 2: car (cls 0)
    raw[0, :4, 2] = [208.0, 260.0, 30.0, 24.0]
    raw[0, 4 + 0, 2] = 0.85

    dets = decode_yolo_output(raw, DEFAULT_CLASS_NAMES, 1280, 720, scale, pad_x, pad_y, conf_thr=0.40)
    assert len(dets) == 2, f"expected 2 detections after NMS, got {dets}"
    labels = {d[1] for d in dets}
    assert labels == {"light_red", "car"}, f"unexpected labels: {labels}"

    # Distance estimation: car below horizon and light near horizon (apparent-height fallback).
    x_car, z_car = estimate_distance_cm("car", (0.48, 0.58, 0.56, 0.72), 1280, 720, camera_height_cm=4.0)
    assert 4.0 <= z_car <= 120.0 and abs(x_car) < 10.0, f"car dist out of range: {(x_car, z_car)}"

    x_lt, z_lt = estimate_distance_cm("light_red", (0.55, 0.30, 0.63, 0.55), 1280, 720, camera_height_cm=4.0)
    assert 4.0 <= z_lt <= 150.0, f"light dist out of range: {(x_lt, z_lt)}"

    # Roboflow class-name canonicalization check.
    rf_names = ["car", "green traffic light", "pedestrian", "red traffic light"]
    assert canonicalize_label("red traffic light") == "light_red"
    assert canonicalize_label("green traffic light") == "light_green"
    raw_rf = np.zeros((1, 4 + len(rf_names), 4), dtype=np.float32)
    raw_rf[0, :4, 0] = [208.0, 180.0, 40.0, 90.0]
    raw_rf[0, 4 + 3, 0] = 0.90  # red traffic light
    raw_rf[0, :4, 1] = [120.0, 180.0, 40.0, 90.0]
    raw_rf[0, 4 + 1, 1] = 0.88  # green traffic light
    dets_rf = decode_yolo_output(raw_rf, rf_names, 1280, 720, scale, pad_x, pad_y, conf_thr=0.40)
    assert {d[1] for d in dets_rf} == {"light_red", "light_green"}, f"bad canonical labels: {dets_rf}"

    # Background human above horizon must report 200 cm (never triggers close stop).
    _, z_bg_ped = estimate_distance_cm("pedestrian", (0.45, 0.12, 0.55, 0.50), 1280, 720, camera_height_cm=4.0)
    assert z_bg_ped == 200.0, f"expected 200.0 for off-mat pedestrian, got {z_bg_ped}"
    # Pedestrian on the road (box bottom well below horizon 0.57) reports close ground distance.
    _, z_road_ped = estimate_distance_cm("pedestrian", (0.45, 0.45, 0.55, 0.75), 1280, 720, camera_height_cm=4.0)
    assert z_road_ped < 30.0, f"expected < 30 cm for on-road pedestrian, got {z_road_ped}"

    # Tracker continuity, EMA smoothing, and closing speed (< 0 when approaching).
    tracker = ObjectTracker()
    box1 = (0.46, 0.55, 0.54, 0.65)
    t1 = tracker.update([(0, "car", 0.9, box1, 2.0, 40.0)], now=0.0)
    assert len(t1) == 1
    tid = t1[0].track_id
    t2 = tracker.update([(0, "car", 0.9, box1, 2.0, 30.0)], now=0.5)
    assert len(t2) == 1 and t2[0].track_id == tid
    assert t2[0].vz_cm_s < 0.0, f"expected negative closing speed, got {t2[0].vz_cm_s}"

    # False-positive car filter: rejects tall narrow low-conf road-dash boxes, keeps real cars.
    assert is_plausible_car_detection(0.86, (0.48, 0.56, 0.58, 0.69), 1280, 720, 15.0)
    assert not is_plausible_car_detection(0.49, (0.48, 0.58, 0.505, 0.72), 1280, 720, 11.0)
    assert not is_plausible_car_detection(0.45, (0.49, 0.60, 0.51, 0.65), 1280, 720, 16.0)
    assert not is_plausible_car_detection(0.75, (0.48, 0.56, 0.50, 0.72), 1280, 720, 12.0)

    print("[PASS] perception_objects")


def test_perception_smart() -> None:
    vid = os.path.join(PROJECT_ROOT, "training", "raw_videos", "raw_car_20261221_153657.mp4")
    assert os.path.isfile(vid), f"missing video: {vid}"
    cap = cv2.VideoCapture(vid)
    assert cap.isOpened()

    scanner = MatColorScanner()
    finder = SmartDashFinder(lane_slew_per_frame=10.0)  # instant slew for unit test
    locked_frame = None
    for _ in range(80):
        ok, frame = cap.read()
        if not ok:
            break
        prep = prepare_frame(frame, extra_top_fraction=0.0)
        if not scanner.locked:
            res = scanner.step(prep)
            if res.locked_profile is not None:
                finder.set_profile(res.locked_profile)
                finder.set_horizon(res.best_horizon)
                locked_frame = prep
                break
    cap.release()
    assert locked_frame is not None and scanner.locked, "scanner failed to lock on raw_car video"

    finder.set_lane_offset(0.0, immediate=True)
    p_center = finder.find(locked_frame)
    assert p_center.n_chain >= 2, f"expected chained dashes, got {p_center.n_chain}"

    # Verify right and left lane offsets shift the pursuit path clearly.
    finder.set_lane_offset(1.0, immediate=True)
    p_right = finder.find(locked_frame)
    finder.set_lane_offset(-1.0, immediate=True)
    p_left = finder.find(locked_frame)
    assert len(p_right.path) >= 2 and len(p_left.path) >= 2
    mean_c = float(np.mean(p_center.path[:, 0]))
    mean_r = float(np.mean(p_right.path[:, 0]))
    mean_l = float(np.mean(p_left.path[:, 0]))
    assert mean_r > mean_c + 0.4, f"right offset did not shift right: c={mean_c:.2f}, r={mean_r:.2f}"
    assert mean_l < mean_c - 0.4, f"left offset did not shift left: c={mean_c:.2f}, l={mean_l:.2f}"

    # Verify ignore-box masking removes dashes falling inside a box.
    d0 = p_center.dashes[0]
    cam = p_center.cam
    nx = d0.x / float(cam.width)
    ny = (d0.y + cam.crop_top) / float(cam.full_height)
    finder.set_lane_offset(0.0, immediate=True)
    finder.set_ignore_boxes([(max(0.0, nx - 0.05), max(0.0, ny - 0.05), min(1.0, nx + 0.05), min(1.0, ny + 0.05))])
    p_masked = finder.find(locked_frame)
    assert len(p_masked.dashes) < len(p_center.dashes), "ignore-box did not mask out dash"

    # Un-offset straightness check: straight dashes with right-lane offset curvature > 0.14
    # must still be recognized as straight for overtaking.
    straight_dashes = [
        Dash(x=200.0, y=180.0 - i * 30.0, w=12, h=20, area=200, X=-0.9, Z=1.8 * (i + 1),
             ux=0.0, uz=1.0, elong=2.5, contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.8)
        for i in range(4)
    ]
    p_offset_straight = Perception(
        work=np.zeros((10, 10, 3), dtype=np.uint8),
        dashes=straight_dashes,
        chain=straight_dashes,
        path=np.zeros((2, 2), dtype=np.float64),
        target=(0.9, 2.5),
        curvature=0.22,  # inflated by right-lane offset
        turn_ahead=0.0,
        contrast=50.0,
        road_v=50.0,
    )
    assert is_straight_for_overtake(p_offset_straight), "offset straight road rejected as curved"
    assert is_straight_for_overtake(
        Perception(
            work=np.zeros((10, 10, 3), dtype=np.uint8),
            dashes=straight_dashes[:2],
            chain=straight_dashes[:2],
            path=np.zeros((2, 2), dtype=np.float64),
            target=(0.9, 2.5),
            curvature=0.22,
            turn_ahead=0.0,
            contrast=50.0,
            road_v=50.0,
        ),
        min_chain=2,
    ), "2-dash straight fallback should pass"

    # Centerline lateral offset checks: straight dashes at X = -0.9ch (-3.6cm).
    lx_right = centerline_lateral_cm(p_offset_straight, 0.4, 14.0, camera_height_cm=4.0)
    lx_left = centerline_lateral_cm(p_offset_straight, -7.6, 14.0, camera_height_cm=4.0)
    lx_far = centerline_lateral_cm(p_offset_straight, -7.6, 36.0, camera_height_cm=4.0)
    assert lx_right is not None and abs(lx_right - 4.0) < 1e-3, f"bad right lane_x: {lx_right}"
    assert lx_left is not None and abs(lx_left - (-4.0)) < 1e-3, f"bad left lane_x: {lx_left}"
    assert lx_far is not None and abs(lx_far - (-4.0)) < 1e-3, f"bad extrapolated lane_x: {lx_far}"

    print(f"[PASS] perception_smart (locked={scanner.profile.short_label}, c={mean_c:.2f} r={mean_r:.2f} l={mean_l:.2f})")


def _dummy_perc(turn_deg: float = 0.0, curv: float = 0.0, n_chain: int = 5) -> Perception:
    return Perception(
        work=np.zeros((10, 10, 3), dtype=np.uint8),
        dashes=[],
        chain=[None] * n_chain,  # type: ignore[list-item]
        path=np.zeros((2, 2), dtype=np.float64),
        target=(0.0, 2.0),
        curvature=curv,
        turn_ahead=math.radians(turn_deg),
        contrast=50.0,
        road_v=50.0,
    )


def _dash_perc(
    pts_cm: list[tuple[float, float]],
    *,
    cam_h_cm: float = 4.0,
    turn_deg: float = 0.0,
    curv: float = 0.0,
) -> Perception:
    dashes = []
    for i, (x_cm, z_cm) in enumerate(pts_cm):
        if i + 1 < len(pts_cm):
            dx = pts_cm[i + 1][0] - x_cm
            dz = pts_cm[i + 1][1] - z_cm
        elif i > 0:
            dx = x_cm - pts_cm[i - 1][0]
            dz = z_cm - pts_cm[i - 1][1]
        else:
            dx, dz = 0.0, 1.0
        n = math.hypot(dx, dz) or 1.0
        dashes.append(
            Dash(
                x=200.0, y=180.0 - i * 25.0, w=12, h=20, area=200,
                X=x_cm / cam_h_cm, Z=z_cm / cam_h_cm,
                ux=dx / n, uz=dz / n,
                elong=2.5, contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.8,
            )
        )
    return Perception(
        work=np.zeros((10, 10, 3), dtype=np.uint8),
        dashes=dashes,
        chain=dashes,
        path=np.zeros((2, 2), dtype=np.float64),
        target=(0.0, 2.0),
        curvature=curv,
        turn_ahead=math.radians(turn_deg),
        contrast=50.0,
        road_v=50.0,
    )


def _obj(label: str, z_cm: float, x_cm: float = 0.0, vz: float = 0.0, *, track_id: int = 1, age_frames: int = 3) -> DetectedObject:
    return DetectedObject(
        track_id=track_id, class_id=0, label=label, conf=0.9,
        box_norm=(0.45, 0.45, 0.55, 0.65), x_cm=x_cm, z_cm=z_cm, vz_cm_s=vz,
        age_frames=age_frames,
    )


def test_behavior() -> None:
    cal_path = os.path.join(PROJECT_ROOT, "training", "calibration.json")
    cfg = load_smart_config(cal_path)
    assert abs(cfg.right_lane_offset_ch - 1.0) < 1e-3, f"expected 1.0ch offset, got {cfg.right_lane_offset_ch}"
    assert cfg.brake_ms == 120 and cfg.brake_level == 2

    base = Command(CENTER, THROTTLE_STOP + 18, "TRACK", "cruise")
    perc_straight = _dummy_perc(0.0, 0.0, 5)
    perc_curve = _dummy_perc(40.0, 0.25, 4)

    # 1. Red light -> APPROACH_STOP -> BRAKING -> STOPPED_RED -> green -> CRUISE
    bc = BehaviorController(cfg)
    d = bc.update(base, perc_straight, ObjectPerception([_obj("light_red", 38.0)], model_loaded=True), 0.0, armed=True)
    assert d.state == "APPROACH_STOP" and d.command.throttle < base.throttle
    d = bc.update(base, perc_straight, ObjectPerception([_obj("light_red", cfg.red_stop_trigger_cm - 1.0)], model_loaded=True), 0.5, armed=True)
    assert d.state == "BRAKING" and d.command.throttle == cfg.brake_throttle
    d = bc.update(base, perc_straight, ObjectPerception([_obj("light_red", 15.0)], model_loaded=True), 0.7, armed=True)
    assert d.state == "STOPPED_RED" and d.command.throttle == THROTTLE_STOP
    d = bc.update(base, perc_straight, ObjectPerception([_obj("light_green", 15.0)], model_loaded=True), 0.8, armed=True)
    assert d.state == "STOPPED_RED"  # waiting confirm
    d = bc.update(base, perc_straight, ObjectPerception([_obj("light_green", 15.0)], model_loaded=True), 1.3, armed=True)
    assert d.state == "CRUISE" and d.command.throttle == base.throttle

    # 2. Pedestrian -> APPROACH_STOP -> BRAKING -> STOPPED_PED -> clear -> CRUISE
    bc = BehaviorController(cfg)
    d = bc.update(base, perc_straight, ObjectPerception([_obj("pedestrian", 35.0)], model_loaded=True), 0.0, armed=True)
    assert d.state == "APPROACH_STOP"
    d = bc.update(base, perc_straight, ObjectPerception([_obj("pedestrian", 15.0)], model_loaded=True), 0.2, armed=True)
    assert d.state == "BRAKING" and d.command.throttle == cfg.brake_throttle
    d = bc.update(base, perc_straight, ObjectPerception([_obj("pedestrian", 15.0)], model_loaded=True), 0.4, armed=True)
    assert d.state == "STOPPED_PED" and d.command.throttle == THROTTLE_STOP
    bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 0.5, armed=True)
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 1.8, armed=True)
    assert d.state == "CRUISE"

    # 3. Lead car on straight -> FOLLOW -> CHANGE_LEFT -> PASSING -> CHANGE_RIGHT -> CRUISE
    bc = BehaviorController(cfg)
    lead = ObjectPerception([_obj("car", 30.0)], model_loaded=True)
    d = bc.update(base, perc_straight, lead, 0.0, armed=True)
    assert d.state == "FOLLOW"
    d = bc.update(base, perc_straight, lead, 0.6, armed=True)
    assert d.state == "CHANGE_LEFT" and d.target_lane_offset == cfg.left_lane_offset_ch
    d = bc.update(base, perc_straight, lead, 1.6, armed=True)
    assert d.state == "PASSING" and d.target_lane_offset == cfg.left_lane_offset_ch
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 3.1, armed=True)
    assert d.state == "CHANGE_RIGHT" and d.target_lane_offset == cfg.right_lane_offset_ch
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 4.1, armed=True)
    assert d.state == "CRUISE"

    # 4. Lead car in hairpin -> stays FOLLOW (no overtake)
    bc = BehaviorController(cfg)
    bc.update(base, perc_curve, lead, 0.0, armed=True)
    d = bc.update(base, perc_curve, lead, 1.0, armed=True)
    assert d.state == "FOLLOW", f"should not overtake in curve, got {d.state}"

    # 5. Red light appearing mid-CHANGE_LEFT -> interrupts to BRAKING
    bc = BehaviorController(cfg)
    bc.update(base, perc_straight, lead, 0.0, armed=True)
    d = bc.update(base, perc_straight, lead, 0.6, armed=True)
    assert d.state == "CHANGE_LEFT"
    d = bc.update(base, perc_straight, ObjectPerception([_obj("car", 30.0), _obj("light_red", 16.0)], model_loaded=True), 0.8, armed=True)
    assert d.state == "BRAKING" and d.command.throttle == cfg.brake_throttle

    # 6. Deadlock breaker: stuck at 12 cm behind stopped car on straight -> OVERTAKE_BACKOFF -> CHANGE_LEFT
    bc = BehaviorController(cfg)
    # Approach along straight road so straight-road memory is primed, then lose dashes at 12 cm.
    bc.update(base, perc_straight, ObjectPerception([_obj("car", 28.0)], model_loaded=True), 0.0, armed=True)
    perc_occluded = _dummy_perc(0.0, 0.0, 0)
    close_lead = ObjectPerception([_obj("car", 12.0)], model_loaded=True)
    d = bc.update(base, perc_occluded, close_lead, 0.2, armed=True)
    assert d.state == "FOLLOW" and d.command.throttle == THROTTLE_STOP and d.command.steering == CENTER
    d = bc.update(base, perc_occluded, close_lead, 1.0, armed=True)
    assert d.state == "OVERTAKE_BACKOFF" and d.command.throttle == cfg.backoff_throttle
    d = bc.update(base, perc_occluded, close_lead, 1.45, armed=True)
    assert d.state == "OVERTAKE_BACKOFF" and d.command.throttle == THROTTLE_STOP
    d = bc.update(base, perc_straight, ObjectPerception([_obj("car", 20.0)], model_loaded=True), 1.65, armed=True)
    assert d.state == "CHANGE_LEFT" and d.target_lane_offset == cfg.left_lane_offset_ch

    # 7. Deadlock breaker must NOT trigger inside a hairpin curve
    bc = BehaviorController(cfg)
    bc.update(base, perc_curve, ObjectPerception([_obj("car", 25.0)], model_loaded=True), 0.0, armed=True)
    bc.update(base, perc_curve, close_lead, 0.2, armed=True)
    d = bc.update(base, perc_curve, close_lead, 1.2, armed=True)
    assert d.state == "FOLLOW" and d.command.throttle == THROTTLE_STOP

    # 8. Brief YOLO dropout (0.2s) does not reset follow_time
    bc = BehaviorController(cfg)
    bc.update(base, perc_straight, lead, 0.0, armed=True)
    bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 0.2, armed=True)
    d = bc.update(base, perc_straight, lead, 0.45, armed=True)
    assert d.state == "CHANGE_LEFT", f"expected CHANGE_LEFT after brief blip, got {d.state}"

    # 9. Regression (ma7assin.mp4): car in adjacent right lane (x_cm = +10cm > 7.5cm) during
    # PASSING must keep car in left lane until it exits FOV AND clears for pass_clear_sec.
    bc = BehaviorController(cfg)
    bc.update(base, perc_straight, ObjectPerception([_obj("car", 32.0, x_cm=0.5)], model_loaded=True), 0.0, armed=True)
    d = bc.update(base, perc_straight, ObjectPerception([_obj("car", 31.0, x_cm=1.0)], model_loaded=True), 0.45, armed=True)
    assert d.state == "CHANGE_LEFT"
    d = bc.update(base, perc_straight, ObjectPerception([_obj("car", 26.0, x_cm=8.5)], model_loaded=True), 1.40, armed=True)
    assert d.state == "PASSING"
    # Car still visible in right lane (x=+10..+11cm) past pass_min_sec (1.3s): must NOT merge right!
    for t_p, z_p, x_p in ((1.90, 26.5, 9.5), (2.40, 21.0, 10.5), (2.85, 16.0, 10.5), (3.20, 10.0, 10.0)):
        d = bc.update(base, perc_straight, ObjectPerception([_obj("car", z_p, x_cm=x_p)], model_loaded=True), t_p, armed=True)
        assert d.state == "PASSING" and d.target_lane_offset == cfg.left_lane_offset_ch, (
            f"premature merge at t={t_p}, z={z_p}, x={x_p}: got {d.state}"
        )
    # Car exits right edge of FOV at t=3.20; must hold left for pass_clear_sec (1.25s) to clear body
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 3.90, armed=True)
    assert d.state == "PASSING" and d.target_lane_offset == cfg.left_lane_offset_ch, f"merged before body clearance: {d.state}"
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 4.55, armed=True)
    assert d.state == "CHANGE_RIGHT" and d.target_lane_offset == cfg.right_lane_offset_ch, f"expected CHANGE_RIGHT after clearance, got {d.state}"

    # 10. Safety guard: if a close car appears on right during CHANGE_RIGHT, pull back into PASSING
    d = bc.update(base, perc_straight, ObjectPerception([_obj("car", 15.0, x_cm=9.5)], model_loaded=True), 4.75, armed=True)
    assert d.state == "PASSING" and d.target_lane_offset == cfg.left_lane_offset_ch, f"CHANGE_RIGHT failed to abort into PASSING: {d.state}"
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 6.10, armed=True)
    assert d.state == "CHANGE_RIGHT"
    d = bc.update(base, perc_straight, ObjectPerception([], model_loaded=True), 7.05, armed=True)
    assert d.state == "CRUISE"

    # 11. Regression (left overtake.mp4 @ 0:16): car parked in LEFT lane must be ignored
    # when cruising in the right lane (even if our car drifts near the centre dashes so
    # camera x_cm is -5..-6cm and z drops to 11cm). Must stay CRUISE, never FOLLOW/BACKOFF/CHANGE_LEFT.
    bc = BehaviorController(cfg)
    perc_center_dashes = _dash_perc([(0.0, 8.0), (0.0, 15.0), (0.2, 22.0), (0.4, 29.0)])
    for t_s, z_s, x_s in (
        (0.0, 33.0, -5.5),
        (0.4, 26.0, -5.8),
        (0.8, 18.0, -6.2),
        (1.2, 13.0, -6.4),
        (1.6, 11.0, -5.3),
        (2.4, 11.0, -5.3),
    ):
        d = bc.update(
            base,
            perc_center_dashes,
            ObjectPerception([_obj("car", z_s, x_cm=x_s)], model_loaded=True),
            t_s,
            armed=True,
        )
        assert d.state == "CRUISE" and d.lead_car is None and d.target_lane_offset == cfg.right_lane_offset_ch, (
            f"left-lane car triggered {d.state} at t={t_s}, z={z_s}, x={x_s}"
        )

    # 12. Right-lane car with real centre dashes still overtakes cleanly, EXCEPT when
    # a second car occupies the left lane (must stay in FOLLOW until left lane clears).
    bc = BehaviorController(cfg)
    perc_right_lane = _dash_perc([(-4.0, 8.0), (-4.0, 15.0), (-4.0, 22.0), (-4.0, 29.0)])
    right_car = _obj("car", 26.0, x_cm=0.5, track_id=1)   # lane_x = +4.5 cm (right lane)
    left_car = _obj("car", 30.0, x_cm=-8.5, track_id=2)   # lane_x = -4.5 cm (left lane)
    bc.update(base, perc_right_lane, ObjectPerception([right_car, left_car], model_loaded=True), 0.0, armed=True)
    d = bc.update(base, perc_right_lane, ObjectPerception([right_car, left_car], model_loaded=True), 0.8, armed=True)
    assert d.state == "FOLLOW" and d.lead_car is not None and d.lead_car.track_id == 1, (
        f"should hold FOLLOW when left lane occupied, got {d.state}"
    )
    # Once left-lane car clears, overtakes the right-lane car cleanly.
    d = bc.update(base, perc_right_lane, ObjectPerception([right_car], model_loaded=True), 1.0, armed=True)
    assert d.state == "CHANGE_LEFT" and d.target_lane_offset == cfg.left_lane_offset_ch, (
        f"expected CHANGE_LEFT after left lane cleared, got {d.state}"
    )

    # 13. Curved road centerline disambiguation:
    # (a) Right curve where left-lane car sits straight ahead of camera (cam x_cm = 0.0)
    #     must still be recognized as LEFT lane and ignored.
    bc = BehaviorController(cfg)
    perc_right_curve = _dash_perc([(0.0, 8.0), (2.5, 15.0), (6.0, 21.0), (10.5, 26.0)], turn_deg=25.0, curv=0.2)
    d = bc.update(base, perc_right_curve, ObjectPerception([_obj("car", 22.0, x_cm=0.0)], model_loaded=True), 0.0, armed=True)
    assert d.state == "CRUISE" and d.lead_car is None, f"left-lane car on right curve misclassified: {d.state}"
    # (b) Left curve where right-lane car sits at cam x_cm = -4.5cm (right of leftward dashes)
    #     must still be recognized as RIGHT lane (FOLLOW).
    perc_left_curve = _dash_perc([(-4.0, 8.0), (-6.5, 15.0), (-10.0, 21.0), (-14.5, 26.0)], turn_deg=-25.0, curv=-0.2)
    d = bc.update(base, perc_left_curve, ObjectPerception([_obj("car", 22.0, x_cm=-4.5)], model_loaded=True), 0.1, armed=True)
    assert d.state == "FOLLOW" and d.lead_car is not None, f"right-lane car on left curve missed: {d.state}"

    # 14. No-dash fallback in right-lane mode: left-lane car (x_cm = -5.5cm) is ignored,
    #     right-lane car directly ahead (x_cm = 0.0cm) is still followed.
    bc = BehaviorController(cfg)
    perc_empty = _dummy_perc(0.0, 0.0, 0)
    d = bc.update(base, perc_empty, ObjectPerception([_obj("car", 16.0, x_cm=-5.5)], model_loaded=True), 0.0, armed=True)
    assert d.state == "CRUISE" and d.lead_car is None, f"no-dash fallback followed left car: {d.state}"
    d = bc.update(base, perc_empty, ObjectPerception([_obj("car", 16.0, x_cm=0.0)], model_loaded=True), 0.2, armed=True)
    assert d.state == "FOLLOW" and d.lead_car is not None, f"no-dash fallback missed right car: {d.state}"

    # 15. RL observation vector check
    obs = bc.get_observation(perc_straight, lead)
    assert obs.shape == (9,) and np.all(np.isfinite(obs))

    print("[PASS] behavior")


def test_virtual_pedestrian() -> None:
    """Verify full virtual 2D pedestrian lifecycle with BehaviorController:
    spawn far -> approach & slow -> brake & stop -> cross road -> disappear -> resume CRUISE.
    """
    cal_path = os.path.join(PROJECT_ROOT, "training", "calibration.json")
    cfg = load_smart_config(cal_path)
    bc = BehaviorController(cfg)

    asset_path = ensure_default_pedestrian_asset(
        os.path.join(PROJECT_ROOT, "assets", "pedestrian_2d.png")
    )
    assert os.path.isfile(asset_path), "default pedestrian_2d.png missing"

    vped = VirtualPedestrian(
        VirtualPedConfig(spawn_z_cm=46.0, camera_height_cm=cfg.camera_height_cm),
        image_path=asset_path,
        use_animated_walk=True,
    )
    assert not vped.active

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    base = Command(CENTER, THROTTLE_STOP + 18, "TRACK", "cruise")
    perc_straight = _dummy_perc(0.0, 0.0, 5)

    vped.spawn(now=0.0)
    assert vped.active and vped.phase == "WAITING" and abs(vped.z_cm - 46.0) < 1e-3

    seen_states: list[str] = []
    seen_phases: list[str] = []
    crossed_x_zero = False
    resumed_cruise = False

    dt = 0.04  # 25 FPS
    t = 0.0
    for _ in range(300):  # up to 12 seconds simulated
        t += dt
        comp = vped.composite(frame, horizon_frac=0.57)
        if vped.active:
            # Verify compositing visibly painted the 2D person without mutating input frame
            assert np.array_equal(frame[0, 0], np.array([120, 120, 120], dtype=np.uint8))
            assert not np.array_equal(comp, frame), "2D pedestrian sprite did not composite onto frame"

        obj_perc = vped.merge_into_perception(
            ObjectPerception(model_loaded=True), 1280, 720, horizon_frac=0.57
        )
        decision = bc.update(base, perc_straight, obj_perc, t, armed=True)
        if not seen_states or seen_states[-1] != decision.state:
            seen_states.append(decision.state)
        if not seen_phases or seen_phases[-1] != vped.phase:
            seen_phases.append(vped.phase)

        if vped.phase == "CROSSING" and vped.x_cm <= 0.0:
            crossed_x_zero = True

        vped.step(
            t,
            throttle=decision.command.throttle,
            behavior_state=decision.state,
            armed=True,
            stop_enabled=True,
            stop_trigger_cm=cfg.ped_stop_trigger_cm,
        )

        if crossed_x_zero and not vped.active and decision.state == "CRUISE":
            resumed_cruise = True
            break

    assert "APPROACH_STOP" in seen_states, f"never slowed for pedestrian: {seen_states}"
    assert "BRAKING" in seen_states, f"never braked for pedestrian: {seen_states}"
    assert "STOPPED_PED" in seen_states, f"never stopped for pedestrian: {seen_states}"
    assert seen_phases[:3] == ["WAITING", "CROSSING", "IDLE"], f"bad phase sequence: {seen_phases}"
    assert crossed_x_zero, "pedestrian never crossed in front of car"
    assert resumed_cruise, f"car did not resume CRUISE after pedestrian disappeared: {seen_states}"

    # Verify pressing W with stopping OFF lets car pass and cleanly clears pedestrian.
    vped2 = VirtualPedestrian(VirtualPedConfig(spawn_z_cm=30.0))
    vped2.spawn(now=0.0)
    t2 = 0.0
    for _ in range(120):
        t2 += dt
        vped2.step(t2, throttle=THROTTLE_STOP + 18, behavior_state="CRUISE", armed=True, stop_enabled=False)
        if not vped2.active:
            break
    assert not vped2.active, "pedestrian should clear when passed with STOP=OFF"

    print(f"[PASS] virtual_pedestrian (states={seen_states}, phases={seen_phases})")


def test_adaptive_road_width() -> None:
    # 1. SmartConfig.apply_road_width scaling across narrow, standard, wide, and asymmetric roads.
    cfg = load_smart_config(os.path.join(PROJECT_ROOT, "training", "calibration.json"))
    cfg.apply_road_width(1.1, 1.1)
    assert cfg.narrow_for_overtake, "1.1ch lanes should be flagged narrow for overtaking"
    assert 0.40 <= cfg.right_lane_offset_ch < 0.70, f"bad narrow offset: {cfg.right_lane_offset_ch}"
    assert cfg.lane_change_sec < 0.70

    cfg.apply_road_width(2.0, 2.0)
    assert not cfg.narrow_for_overtake
    assert abs(cfg.right_lane_offset_ch - 1.0) < 1e-3
    assert abs(cfg.left_lane_offset_ch + 1.0) < 1e-3
    assert abs(cfg.lane_change_sec - 0.90) < 1e-3

    cfg.apply_road_width(4.5, 4.5)
    assert abs(cfg.right_lane_offset_ch - cfg.lane_offset_max_ch) < 1e-6, (
        f"wide road should clamp to FOV-safe max {cfg.lane_offset_max_ch}, got {cfg.right_lane_offset_ch}"
    )
    assert cfg.right_lane_max_x_cm > 20.0 and cfg.pass_corridor_right_cm > 30.0
    assert cfg.lane_change_sec >= 1.5

    cfg.apply_road_width(2.2, 3.0)
    assert abs(cfg.right_lane_offset_ch - 1.5) < 1e-3
    assert abs(cfg.left_lane_offset_ch + 1.1) < 1e-3

    # 2. Real videos: locks onto real curbs (~2.0..3.8 ch) and masks out object boxes.
    for fn in ("raw_car_20261221_153657.mp4", "raw_red_light_20261221_153207.mp4"):
        vid = os.path.join(PROJECT_ROOT, "training", "raw_videos", fn)
        cap = cv2.VideoCapture(vid)
        assert cap.isOpened(), f"missing video: {vid}"
        scanner = MatColorScanner()
        finder = SmartDashFinder()
        est = RoadWidthEstimator(2.0, auto_enabled=True)
        locked_prep = None
        locked_perc = None
        for i in range(60):
            ok, frame = cap.read()
            if not ok:
                break
            prep = prepare_frame(frame)
            if not scanner.locked:
                res = scanner.step(prep)
                if res.leading_polarity in scanner._probes and res.preview_perc.n_chain >= 2:
                    wl, wr, epts = measure_road_edges(scanner._probes[res.leading_polarity], res.preview_perc)
                    est.update(wl, wr, i * 0.04, fast=True, edge_points=epts)
                if res.locked_profile is not None:
                    finder.set_profile(res.locked_profile)
                    finder.set_horizon(res.best_horizon)
                continue
            perc = finder.find(prep)
            wl, wr, epts = finder.measure_road_width(perc)
            state = est.update(wl, wr, i * 0.04, fast=True, edge_points=epts)
            if locked_prep is None:
                locked_prep = prep
                locked_perc = perc
        cap.release()
        state = est.current()
        assert 2.0 <= state.lane_width_ch <= 3.8, f"{fn} locked unexpected width {state.lane_width_ch:.2f}ch"

        # Ignore-box masking: block the right side of the frame and verify no fake right-edge hit inside it.
        if fn == "raw_red_light_20261221_153207.mp4" and locked_perc is not None:
            wl_o, wr_o, _ = measure_road_edges(
                finder,
                locked_perc,
                ignore_boxes_norm=[(0.55, 0.55, 0.99, 0.99)],
            )
            assert wr_o is None, f"expected right ray censored by object box, got {wr_o}"

            # 3. Synthetically narrowed (0.55x) and widened (1.45x) frames around the dash centerline.
            work = locked_prep.work
            wh, ww = work.shape[:2]
            dash_x = float(np.mean([d.x for d in locked_perc.chain]))
            xs_dst = np.arange(ww, dtype=np.float32)

            def _scale_road_x(scale_x: float) -> float | None:
                map_x = (dash_x + (xs_dst - dash_x) / scale_x).astype(np.float32)
                map_x = np.broadcast_to(map_x[None, :], (wh, ww)).copy()
                map_y = np.broadcast_to(np.arange(wh, dtype=np.float32)[:, None], (wh, ww)).copy()
                warped = cv2.remap(work, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                from modular_driver.camera import PreparedFrame
                w_prep = PreparedFrame(warped, locked_prep.full_height, locked_prep.crop_top)
                f_w = SmartDashFinder()
                f_w.set_profile(finder.profile)
                f_w.set_horizon(finder.horizon)
                f_w.lane_width_ch = 1.0 if scale_x < 1.0 else 3.5
                p_w = f_w.find(w_prep)
                wl_w, wr_w, _ = f_w.measure_road_width(p_w)
                vals = [v for v in (wl_w, wr_w) if v is not None]
                return float(np.mean(vals)) if vals else None

            w_narrow = _scale_road_x(0.55)
            w_wide = _scale_road_x(1.45)
            assert w_narrow is not None and w_wide is not None, f"failed on scaled frames: narrow={w_narrow} wide={w_wide}"
            assert w_narrow < state.lane_width_ch < w_wide, (
                f"expected narrow < base < wide: {w_narrow:.2f} < {state.lane_width_ch:.2f} < {w_wide:.2f}"
            )

    # 4. Borderless road fallback: uniform dark road with white center dashes -> preserves baseline width.
    synth = np.full((720, 1280, 3), 50, dtype=np.uint8)
    for k in range(5):
        y1 = 440 + k * 56
        cv2.rectangle(synth, (628, y1), (652, min(719, y1 + 30)), (235, 235, 235), -1)
    from modular_driver.perception_auto import make_profile
    f_b = SmartDashFinder()
    f_b.set_profile(make_profile("bright", (50.0, 128.0, 128.0), (235.0, 128.0, 128.0)))
    f_b.set_horizon(0.57)
    p_b = f_b.find(prepare_frame(synth))
    wl_b, wr_b, _ = f_b.measure_road_width(p_b)
    assert wl_b is None and wr_b is None, f"borderless road should censor all rays, got {(wl_b, wr_b)}"
    est_b = RoadWidthEstimator(2.0, auto_enabled=True)
    for i in range(10):
        st_b = est_b.update(wl_b, wr_b, i * 0.04)
    assert abs(st_b.lane_width_ch - 2.0) < 1e-6, f"borderless road corrupted baseline: {st_b.lane_width_ch}"

    print(f"[PASS] adaptive_road_width (narrow={w_narrow:.2f}ch < base={state.lane_width_ch:.2f}ch < wide={w_wide:.2f}ch)")


def test_white_black_smart_dispatch() -> None:
    """Verify light dashes -> SmartWhiteDashFinder (drive_white) and dark dashes -> SmartBlackDashFinder (drive_black)."""
    # 1. Bright/light dashes -> SmartWhiteDashFinder on real videos
    wf = create_smart_finder("bright", lane_slew_per_frame=10.0)
    assert isinstance(wf, SmartWhiteDashFinder) and isinstance(wf, WhiteDashFinder)
    for fn in ("raw_car_20261221_153657.mp4", "raw_red_light_20261221_153207.mp4"):
        vid = os.path.join(PROJECT_ROOT, "training", "raw_videos", fn)
        cap = cv2.VideoCapture(vid)
        assert cap.isOpened(), f"missing video: {vid}"
        scanner = MatColorScanner()
        locked_prep = None
        for _ in range(40):
            ok, frame = cap.read()
            if not ok:
                break
            prep = prepare_frame(frame)
            if not scanner.locked:
                res = scanner.step(prep)
                if res.locked_profile is not None:
                    assert res.locked_profile.polarity == "bright", f"expected bright on {fn}"
                    wf = create_smart_finder(res.locked_profile.polarity, lane_slew_per_frame=10.0)
                    assert isinstance(wf, SmartWhiteDashFinder)
                    wf.set_horizon(res.best_horizon)
                    locked_prep = prep
                    break
        cap.release()
        assert locked_prep is not None

        wf.set_lane_offset(0.0, immediate=True)
        wf.set_ignore_boxes([])
        p_c = wf.find(locked_prep)
        assert p_c.n_chain >= 2, f"SmartWhiteDashFinder failed to chain on {fn}: {p_c.n_chain}"
        assert p_c.paint_masks and any(m.any() for m in p_c.paint_masks.values()), (
            f"expected drive_white paint masks on {fn}"
        )

        # Verify lane offset shifts path cleanly
        wf.set_lane_offset(1.2, immediate=True)
        p_r = wf.find(locked_prep)
        wf.set_lane_offset(-1.2, immediate=True)
        p_l = wf.find(locked_prep)
        assert float(np.mean(p_r.path[:, 0])) > float(np.mean(p_c.path[:, 0])) + 0.5
        assert float(np.mean(p_l.path[:, 0])) < float(np.mean(p_c.path[:, 0])) - 0.5

        # Verify road-width measurement works on SmartWhiteDashFinder
        wf.set_lane_offset(0.0, immediate=True)
        p_w = wf.find(locked_prep)
        wl, wr, _ = wf.measure_road_width(p_w)
        vals = [v for v in (wl, wr) if v is not None]
        assert vals and 2.0 <= float(np.mean(vals)) <= 4.5, f"bad white road width on {fn}: {(wl, wr)}"

        # Verify ignore-box clears paint masks inside detected car/pedestrian box
        if fn == "raw_car_20261221_153657.mp4":
            wf.set_ignore_boxes([(0.44, 0.50, 0.60, 0.85)])
            p_ign = wf.find(locked_prep)
            cam = p_ign.cam
            assert cam is not None
            wx1 = int(0.45 * cam.width)
            wx2 = int(0.59 * cam.width)
            wy1 = max(0, int(0.55 * cam.full_height - cam.crop_top))
            wy2 = min(cam.height, int(0.84 * cam.full_height - cam.crop_top))
            for name, mask in (p_ign.paint_masks or {}).items():
                assert not mask[wy1:wy2, wx1:wx2].any(), f"paint mask '{name}' leaked inside ignore box"

    # 2. Dark/black dashes -> SmartBlackDashFinder on synthetic white mat with black dashes & curbs
    from modular_driver.camera import GroundCamera
    synth = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cam_s = GroundCamera(1280, 720, 0.57)
    for z in np.arange(1.8, 7.5, 1.8):
        x0, y0 = cam_s.to_image(-0.12, z + 0.4)
        x1, y1 = cam_s.to_image(0.12, z - 0.4)
        cv2.rectangle(synth, (int(x0), int(y0)), (int(x1), int(y1)), (20, 20, 20), -1)
    for side in (-1.0, 1.0):
        zs = np.linspace(1.2, 8.0, 40)
        xs_b, ys_b = cam_s.to_image(np.full_like(zs, side * 2.4), zs)
        pts_b = np.stack([xs_b, ys_b], axis=1).astype(np.int32)
        cv2.polylines(synth, [pts_b], False, (15, 15, 15), 14)

    scanner_b = MatColorScanner(confirm_frames=2)
    res_b = None
    prep_b = prepare_frame(synth)
    for _ in range(4):
        res_b = scanner_b.step(prep_b)
        if res_b.locked_profile is not None:
            break
    assert res_b is not None and res_b.locked_profile is not None and res_b.locked_profile.polarity == "dark"

    bf = create_smart_finder(res_b.locked_profile.polarity, lane_slew_per_frame=10.0)
    assert isinstance(bf, SmartBlackDashFinder) and isinstance(bf, BlackDashFinder)
    bf.set_horizon(0.57)
    bf.set_lane_offset(0.0, immediate=True)
    pb_c = bf.find(prep_b)
    assert pb_c.n_chain >= 3, f"SmartBlackDashFinder failed to chain black dashes: {pb_c.n_chain}"
    assert not pb_c.paint_masks, "SmartBlackDashFinder should not emit white-mat paint masks"

    bf.set_lane_offset(1.0, immediate=True)
    pb_r = bf.find(prep_b)
    bf.set_lane_offset(-1.0, immediate=True)
    pb_l = bf.find(prep_b)
    assert float(np.mean(pb_r.path[:, 0])) > float(np.mean(pb_c.path[:, 0])) + 0.5
    assert float(np.mean(pb_l.path[:, 0])) < float(np.mean(pb_c.path[:, 0])) - 0.5

    wl_b, wr_b, _ = bf.measure_road_width(pb_c)
    assert wl_b is not None and wr_b is not None
    assert 1.9 <= wl_b <= 2.6 and 1.9 <= wr_b <= 2.6, f"bad black road width: {(wl_b, wr_b)}"

    # Verify ignore-box masking removes black dashes inside a car box
    d0 = pb_c.dashes[0]
    cam_b = pb_c.cam
    nx0 = d0.x / float(cam_b.width)
    ny0 = (d0.y + cam_b.crop_top) / float(cam_b.full_height)
    bf.set_ignore_boxes([(max(0.0, nx0 - 0.05), max(0.0, ny0 - 0.05), min(1.0, nx0 + 0.05), min(1.0, ny0 + 0.05))])
    pb_masked = bf.find(prep_b)
    assert len(pb_masked.dashes) < len(pb_c.dashes), "ignore-box did not mask black dash"

    print(f"[PASS] white_black_smart_dispatch (white_w={float(np.mean(vals)):.2f}ch, black_w=({wl_b:.2f},{wr_b:.2f})ch)")


def test_curb_rejection_corner_offset_and_3x_backup() -> None:
    """Verify: (1) continuous/alternating curbs are rejected while real dashes pass,
    (2) sharp right-turn lane offset relaxes and falls back off curb paint, and
    (3) getting lost triggers exactly 3 reverse backups (even inside drive_smart loop).
    """
    from modular_driver.camera import GroundCamera
    from modular_driver.config import BACKUP_MAX_REPEATS
    from modular_driver.controller import LapController

    # 1. Synthetic dark road with real white centre dashes + broken solid white curb + red-white curb
    synth = np.full((720, 1280, 3), (65, 58, 52), dtype=np.uint8)
    cam_s = GroundCamera(1280, 720, 0.57)
    for z in np.arange(1.8, 7.5, 1.8):
        x0, y0 = cam_s.to_image(-0.12, z + 0.4)
        x1, y1 = cam_s.to_image(0.12, z - 0.4)
        cv2.rectangle(synth, (int(x0), int(y0)), (int(x1), int(y1)), (240, 240, 240), -1)

    # Left border: continuous white curb with a tiny 2px nick that could split connectedComponents
    zs_c = np.linspace(1.3, 7.8, 60)
    xs_l, ys_l = cam_s.to_image(np.full_like(zs_c, -2.5), zs_c)
    pts_l = np.stack([xs_l, ys_l], axis=1).astype(np.int32)
    cv2.polylines(synth, [pts_l], False, (238, 238, 238), 10)
    # Put 2 narrow dim breaks along the solid white line to mimic blur/threshold splits
    for idx_b in (16, 34):
        cv2.circle(synth, (int(pts_l[idx_b, 0]), int(pts_l[idx_b, 1])), 3, (70, 62, 56), -1)

    # Right border: alternating red-white-red curb (white segment between two red segments)
    for z0, z1, col in ((1.4, 2.3, (25, 25, 225)), (2.35, 3.15, (238, 238, 238)), (3.20, 4.3, (25, 25, 225))):
        zs_r = np.linspace(z0, z1, 15)
        xs_r, ys_r = cam_s.to_image(np.full_like(zs_r, 2.5), zs_r)
        pts_r = np.stack([xs_r, ys_r], axis=1).astype(np.int32)
        cv2.polylines(synth, [pts_r], False, col, 10)

    wf = SmartWhiteDashFinder(lane_slew_per_frame=10.0)
    wf.set_horizon(0.57)
    wf.lane_width_ch = 2.5
    p_curb = wf.find(prepare_frame(synth))
    assert p_curb.n_chain >= 3, f"real centre dashes dropped by curb filter: {p_curb.n_chain}"
    # No detected candidate should lie near the left or right curbs (|X| > 1.8 ch)
    curb_false = [d for d in p_curb.dashes if abs(d.X) > 1.8]
    assert not curb_false, f"curb segment falsely accepted as dash: {[(round(d.X,2), round(d.Z,2)) for d in curb_false]}"

    # 2. Sharp right-turn offset relaxation & paint-safe fallback
    wf2 = SmartWhiteDashFinder(lane_slew_per_frame=10.0)
    wf2.set_horizon(0.57)
    wf2.cam = GroundCamera(424, 92, 0.57, full_height=238.5, crop_top=146.5)
    wf2.set_lane_offset(1.4, immediate=True)
    # Build a sharp right-turning 4-dash chain (~75 deg bend right)
    turn_pts = [(0.0, 1.8), (0.3, 3.5), (1.3, 4.8), (2.9, 5.2)]
    t_dashes = [
        Dash(x=200.0, y=60.0 - i * 10.0, w=10, h=14, area=120, X=px, Z=pz,
             ux=0.0, uz=1.0, elong=2.0, contrast=4.0, clipped=False, bottom=False, oriented=True, length=0.7)
        for i, (px, pz) in enumerate(turn_pts)
    ]
    wf2._paint_block = None
    poly_rel, tgt_rel, curv_rel, turn_rad = wf2._pursuit(t_dashes, wf2.cam)
    assert math.degrees(turn_rad) > 40.0
    # Relaxed offset should shift less than the full 1.4 ch on a sharp right turn
    assert float(poly_rel[0, 0]) - turn_pts[0][0] < 0.75, (
        f"sharp right-turn offset did not relax: shift={float(poly_rel[0, 0]) - turn_pts[0][0]:.2f}"
    )
    # Paint-blocked fallback: mark right side of work image blocked; un-offset path should stay unblocked
    pb = np.zeros((92, 424), dtype=bool)
    pb[:, 240:] = True
    wf2._paint_block = pb
    wf2.set_lane_offset(1.4, immediate=True)
    straight_d = [
        Dash(x=212.0, y=80.0 - i * 15.0, w=10, h=14, area=120, X=0.0, Z=1.8 * (i + 1),
             ux=0.0, uz=1.0, elong=2.5, contrast=4.0, clipped=False, bottom=False, oriented=True, length=0.7)
        for i in range(3)
    ]
    _, _, _, _ = wf2._pursuit(straight_d, wf2.cam)
    assert not wf2._path_blocked, "paint-safe center fallback failed to clear path_blocked"

    # 3. Exactly 3 backup reverses when lost (simulating drive_smart loop with BehaviorController)
    assert BACKUP_MAX_REPEATS == 3, f"expected BACKUP_MAX_REPEATS=3, got {BACKUP_MAX_REPEATS}"
    ctrl = LapController()
    bc = BehaviorController(load_smart_config(os.path.join(PROJECT_ROOT, "training", "calibration.json")))
    ctrl.arm(0.0)
    # Prime turn memory by tracking a brief right curve, then lose all dashes.
    p_right_turn = _dash_perc([(0.0, 8.0), (2.5, 15.0), (6.5, 20.0), (11.5, 23.0)], turn_deg=35.0, curv=0.35)
    p_right_turn.target = (1.5, 2.0)
    for k in range(10):
        t = k * 0.04
        c = ctrl.update(p_right_turn, t)
        bc.update(c, p_right_turn, ObjectPerception(model_loaded=True), t, armed=True)

    p_lost = _dummy_perc(0.0, 0.0, 0)
    p_lost.target = None
    backup_starts = 0
    in_backup = False
    t = 0.5
    for _ in range(350):  # 14 seconds at 25 fps
        t += 0.04
        base_cmd = ctrl.update(p_lost, t)
        dec = bc.update(base_cmd, p_lost, ObjectPerception(model_loaded=True), t, armed=True)
        # Exact drive_smart.py guard: MUST NOT clear _search_since in CRUISE SEARCH!
        if (
            dec.state in ("BRAKING", "STOPPED_RED", "STOPPED_PED", "OVERTAKE_BACKOFF")
            or (dec.state == "FOLLOW" and dec.command.throttle == THROTTLE_STOP)
        ):
            ctrl._search_since = None
        if base_cmd.state == "BACKUP" and not in_backup:
            backup_starts += 1
            in_backup = True
        elif base_cmd.state != "BACKUP":
            in_backup = False
    assert backup_starts == 3, f"expected exactly 3 backup reverses when lost, got {backup_starts}"

    print(f"[PASS] curb_rejection_corner_offset_and_3x_backup (backups={backup_starts})")


def main() -> int:
    test_perception_objects()
    test_perception_smart()
    test_behavior()
    test_virtual_pedestrian()
    test_adaptive_road_width()
    test_white_black_smart_dispatch()
    test_curb_rejection_corner_offset_and_3x_backup()
    print("\nALL SMART ROAD TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
