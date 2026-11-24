"""Preview metric-depth route plans, with optional supervised motor control."""

from __future__ import annotations

import csv
import os
import time
import argparse
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from beginner_car_control import (
    CENTER,
    STEERING_STEP,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
    CarController,
    RTSP_URL,
)
from depth_preview import (
    DRIVE_PREVIEW_ROI,
    DEFAULT_OBSTACLE_DISTANCE_M,
    MAX_ADVISORY_AGE_MS,
    MODEL_ID,
    PREVIEW_SIZE,
    RTSP_FFMPEG_OPTIONS,
    DepthDrivePlan,
    DepthEstimator,
    DepthOnlyDrivePlanner,
    LatestFrameStream,
    load_depth_model,
)

PLAN_LOG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs"
)
AUTONOMY_MAX_DEPTH_AGE_MS = 500
AUTONOMY_TURN_PULSE_SECONDS = 0.15
AUTONOMY_HEARTBEAT_SECONDS = 0.05


def _draw_roi(camera_view: np.ndarray) -> None:
    height, width = camera_view.shape[:2]
    left, top, right, bottom = DRIVE_PREVIEW_ROI
    roi_start = (int(width * left), int(height * top))
    roi_end = (int(width * right), int(height * bottom))
    cv2.rectangle(camera_view, roi_start, roi_end, (255, 255, 0), 1)
    for sector in (1, 2):
        x = int(width * (left + (right - left) * sector / 3))
        cv2.line(camera_view, (x, roi_start[1]), (x, roi_end[1]), (255, 255, 0), 1)


def plan_for_display(
    plan: DepthDrivePlan | None,
    depth_age_seconds: float | None,
) -> DepthDrivePlan | None:
    if plan is None:
        return None
    if (
        depth_age_seconds is None
        or depth_age_seconds > MAX_ADVISORY_AGE_MS / 1000
    ):
        return DepthOnlyDrivePlanner.hold("STALE DEPTH - PATH UNKNOWN")
    return plan


def plan_log_row(
    sequence: int,
    plan: DepthDrivePlan | None,
    depth_age_ms: float | None,
    inference_ms: float | None,
) -> dict[str, str | int]:
    displayed_plan = plan_for_display(
        plan,
        depth_age_ms / 1000 if depth_age_ms is not None else None,
    )
    if displayed_plan is None:
        displayed_plan = DepthOnlyDrivePlanner.hold("WAITING FOR DEPTH")
    speed_intent = (
        "STOP"
        if displayed_plan.motion_intent == "STOP"
        or displayed_plan.motion_intent.startswith("STOP ")
        or "(STOP)" in displayed_plan.motion_intent
        else "LOW SPEED INTENT (UNVALIDATED)"
    )
    risks = displayed_plan.sector_risks or ("", "", "")
    return {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="milliseconds"
        ),
        "frame_sequence": sequence,
        "depth_age_ms": (
            f"{depth_age_ms:.1f}" if depth_age_ms is not None else ""
        ),
        "inference_ms": (
            f"{inference_ms:.1f}" if inference_ms is not None else ""
        ),
        "steering_intent": displayed_plan.steering_intent,
        "motion_intent": displayed_plan.motion_intent,
        "speed_intent": speed_intent,
        "reason": displayed_plan.reason,
        "left_near_threshold_fraction": (
            f"{risks[0]:.4f}" if risks[0] != "" else ""
        ),
        "center_near_threshold_fraction": (
            f"{risks[1]:.4f}" if risks[1] != "" else ""
        ),
        "right_near_threshold_fraction": (
            f"{risks[2]:.4f}" if risks[2] != "" else ""
        ),
        "center_distance_estimate_m": (
            f"{displayed_plan.sector_distances_m[1]:.3f}"
            if displayed_plan.sector_distances_m is not None
            and displayed_plan.sector_distances_m[1] is not None
            else ""
        ),
    }


class LimitedAutonomy:
    """Require fresh repeated plans and bound each steering pulse."""

    def __init__(self, controller: CarController) -> None:
        self._controller = controller
        self.armed = False
        self.status = "DISARMED"
        self._last_sequence: int | None = None
        self._candidate_action: str | None = None
        self._candidate_count = 0
        self._turn_lock: str | None = None
        self._turn_deadline = 0.0
        self._command = (CENTER, THROTTLE_STOP)
        self._last_send_at = float("-inf")

    def set_armed(self, armed: bool, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.armed = armed
        self._last_sequence = None
        self._candidate_action = None
        self._candidate_count = 0
        self._turn_lock = None
        self._set_command(CENTER, THROTTLE_STOP, now, force=True)
        self.status = (
            "ARMED - WAITING FOR FRESH PLANS" if armed else "DISARMED - STOPPED"
        )

    @staticmethod
    def _plan_action(plan: DepthDrivePlan | None) -> str:
        if plan is None:
            return "STOP"
        if (
            plan.steering_intent == "CENTER"
            and plan.motion_intent == "FORWARD INTENT"
        ):
            return "FORWARD"
        if (
            plan.steering_intent == "IMAGE-LEFT"
            and plan.motion_intent.startswith("LEFT TURN INTENT")
        ):
            return "LEFT"
        if (
            plan.steering_intent == "IMAGE-RIGHT"
            and plan.motion_intent.startswith("RIGHT TURN INTENT")
        ):
            return "RIGHT"
        return "STOP"

    def _set_command(
        self,
        steering: int,
        throttle: int,
        now: float,
        force: bool = False,
    ) -> None:
        command = (steering, throttle)
        changed = command != self._command
        self._command = command
        if (
            force
            or changed
            or now - self._last_send_at >= AUTONOMY_HEARTBEAT_SECONDS
        ):
            self._controller.send_drive(*command)
            self._last_send_at = now

    def update(
        self,
        plan: DepthDrivePlan | None,
        sequence: int | None,
        depth_age_ms: float | None,
        now: float | None = None,
    ) -> str:
        now = time.monotonic() if now is None else now
        if not self.armed:
            return self.status
        if (
            plan is None
            or sequence is None
            or depth_age_ms is None
            or depth_age_ms > AUTONOMY_MAX_DEPTH_AGE_MS
        ):
            self._candidate_action = None
            self._candidate_count = 0
            self._turn_lock = None
            self._set_command(CENTER, THROTTLE_STOP, now)
            self.status = "ARMED - DEPTH STALE/UNKNOWN; STOP"
            return self.status

        action = self._plan_action(plan)
        if sequence != self._last_sequence:
            self._last_sequence = sequence
            if action == self._candidate_action:
                self._candidate_count += 1
            else:
                self._candidate_action = action
                self._candidate_count = 1

            if action != self._turn_lock:
                self._turn_lock = None

        if action == "STOP":
            self._candidate_action = None
            self._candidate_count = 0
            self._set_command(CENTER, THROTTLE_STOP, now)
            self.status = "ARMED - PATH BLOCKED/UNKNOWN; STOP"
            return self.status

        if self._candidate_count < 2:
            self._set_command(CENTER, THROTTLE_STOP, now)
            self.status = "ARMED - CONFIRMING PLAN; STOP"
            return self.status

        if action == "FORWARD":
            self._turn_lock = None
            self._set_command(CENTER, THROTTLE_FORWARD, now)
            self.status = "ARMED - LOW-SPEED FORWARD"
            return self.status

        if self._turn_lock != action:
            self._turn_lock = action
            self._turn_deadline = now + AUTONOMY_TURN_PULSE_SECONDS
            steering = (
                CENTER - STEERING_STEP
                if action == "LEFT"
                else CENTER + STEERING_STEP
            )
            self._set_command(steering, THROTTLE_FORWARD, now)
            self.status = f"ARMED - {action} TURN PULSE"
        elif now >= self._turn_deadline:
            self._set_command(CENTER, THROTTLE_STOP, now)
            self.status = "ARMED - TURN PULSE COMPLETE; STOP/REASSESS"
        else:
            steering = (
                CENTER - STEERING_STEP
                if action == "LEFT"
                else CENTER + STEERING_STEP
            )
            self._set_command(steering, THROTTLE_FORWARD, now)
            self.status = f"ARMED - {action} TURN PULSE"
        return self.status


def main(
    estimator: Any | None = None,
    obstacle_distance_m: float = DEFAULT_OBSTACLE_DISTANCE_M,
    enable_motor_control: bool = False,
) -> None:
    if estimator is None:
        estimator = load_depth_model(MODEL_ID)

    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS", RTSP_FFMPEG_OPTIONS
    )
    capture = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open the car camera stream: {RTSP_URL}")

    stream = LatestFrameStream(capture)
    depth_estimator = DepthEstimator(stream, estimator)
    planner = DepthOnlyDrivePlanner(
        metric_depth=depth_estimator.is_metric,
        obstacle_distance_m=obstacle_distance_m,
        max_depth_m=depth_estimator.max_metric_depth_m,
    )
    if enable_motor_control and not depth_estimator.is_metric:
        depth_estimator.stop()
        stream.stop()
        capture.release()
        raise RuntimeError(
            "Limited motor control requires metric depth. No motor commands "
            "were sent."
        )
    car_controller = CarController() if enable_motor_control else None
    autonomy = (
        LimitedAutonomy(car_controller)
        if car_controller is not None
        else None
    )
    latest_sequence: int | None = None
    latest_metric_depth: np.ndarray | None = None
    latest_depth: np.ndarray | None = None
    latest_captured_at: float | None = None
    latest_inference_ms: float | None = None
    latest_plan: DepthDrivePlan | None = None
    last_logged_plan_key: tuple[int, str, str, str] | None = None
    window_opened = False
    os.makedirs(PLAN_LOG_DIR, exist_ok=True)
    log_path = os.path.join(
        PLAN_LOG_DIR,
        f"depth_drive_preview_{time.strftime('%Y%m%d_%H%M%S')}.csv",
    )
    plan_log = open(log_path, "w", newline="", encoding="utf-8")
    plan_writer = csv.DictWriter(
        plan_log,
        fieldnames=(
            "timestamp",
            "frame_sequence",
            "depth_age_ms",
            "inference_ms",
            "steering_intent",
            "motion_intent",
            "speed_intent",
            "reason",
            "left_near_threshold_fraction",
            "center_near_threshold_fraction",
            "right_near_threshold_fraction",
            "center_distance_estimate_m",
        ),
    )
    plan_writer.writeheader()
    plan_log.flush()

    try:
        if car_controller is not None:
            car_controller.stop_and_center()
            print("Limited motor control is available but DISARMED.")
            print("Press A in the video window to arm; X disarms and stops.")
            print(
                "Commands are capped at gentle forward throttle, require two "
                "fresh matching plans, and stop on stale/blocked depth."
            )
            print(
                "Turns are one short pulse then STOP/reassess. Stay beside the "
                "car with immediate access to power."
            )
        else:
            print("Depth-only route planner started automatically.")
            print(
                "PREVIEW ONLY: this program cannot send steering or throttle "
                "commands."
            )
        if depth_estimator.is_metric:
            print(
                f"Using indoor metric depth estimates; route cue threshold is "
                f"{obstacle_distance_m:.2f} m (not a calibrated stopping distance)."
            )
        print(f"Planner intent log: {log_path}")
        print("Press Q or ESC in the preview window to quit.")

        while True:
            if stream.error is not None:
                raise stream.error
            if depth_estimator.error is not None:
                raise RuntimeError("Depth estimation failed.") from depth_estimator.error

            frame_data = stream.snapshot()
            if frame_data is None:
                time.sleep(0.01)
                continue
            _, live_frame, live_captured_at = frame_data

            depth_result = depth_estimator.latest_depth
            if depth_result is not None and depth_result[0] != latest_sequence:
                (
                    latest_sequence,
                    latest_metric_depth,
                    latest_depth,
                    _,
                    latest_captured_at,
                    latest_inference_ms,
                ) = depth_result
                latest_plan = planner.update(latest_metric_depth)

            depth_age = (
                time.monotonic() - latest_captured_at
                if latest_captured_at is not None
                else None
            )
            displayed_plan = plan_for_display(latest_plan, depth_age)
            autonomy_status = (
                autonomy.update(
                    displayed_plan,
                    latest_sequence,
                    depth_age * 1000 if depth_age is not None else None,
                )
                if autonomy is not None
                else "PREVIEW ONLY - MOTORS DISABLED"
            )
            if latest_sequence is not None and displayed_plan is not None:
                plan_key = (
                    latest_sequence,
                    displayed_plan.steering_intent,
                    displayed_plan.motion_intent,
                    displayed_plan.reason,
                )
                if plan_key != last_logged_plan_key:
                    depth_age_ms = depth_age * 1000 if depth_age is not None else None
                    plan_writer.writerow(
                        plan_log_row(
                            latest_sequence,
                            displayed_plan,
                            depth_age_ms,
                            latest_inference_ms,
                        )
                    )
                    plan_log.flush()
                    last_logged_plan_key = plan_key

            camera_view = cv2.resize(live_frame, PREVIEW_SIZE)
            _draw_roi(camera_view)
            cv2.putText(
                camera_view,
                (
                    f"LIVE CAMERA | local age "
                    f"{(time.monotonic() - live_captured_at) * 1000:.0f} ms"
                ),
                (12, 330),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (255, 255, 255),
                1,
            )
            depth_view = np.zeros(
                (PREVIEW_SIZE[1], PREVIEW_SIZE[0], 3), dtype=np.uint8
            )
            if latest_depth is not None:
                depth_view = cv2.applyColorMap(
                    cv2.resize(latest_depth, PREVIEW_SIZE), cv2.COLORMAP_TURBO
                )
                _draw_roi(depth_view)
                if depth_estimator.is_metric:
                    cv2.putText(
                        depth_view,
                        "Estimated metric depth (m); brighter = nearer",
                        (12, PREVIEW_SIZE[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1,
                    )

            cv2.putText(
                camera_view,
                (
                    "LIMITED AUTONOMY - EXPERIMENTAL"
                    if autonomy is not None
                    else "AUTONOMY PREVIEW - MOTORS DISABLED"
                ),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255) if autonomy is not None else (0, 0, 255),
                2,
            )
            cv2.putText(
                camera_view,
                autonomy_status,
                (12, 182),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 255) if "STOP" in autonomy_status else (0, 165, 255),
                1,
            )
            if autonomy is not None:
                cv2.putText(
                    camera_view,
                    "A: ARM | X: DISARM/STOP",
                    (12, 204),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                )
            plan_text = (
                f"PLAN: {displayed_plan.motion_intent} / "
                f"{displayed_plan.steering_intent}"
                if displayed_plan is not None
                else "PLAN: WAITING FOR DEPTH"
            )
            cv2.putText(
                camera_view,
                plan_text,
                (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                camera_view,
                displayed_plan.reason
                if displayed_plan is not None
                else "WAITING FOR FIRST DEPTH RESULT",
                (12, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            distances = (
                displayed_plan.sector_distances_m
                if displayed_plan is not None
                else None
            )
            if distances is not None:
                distance_text = "/".join(
                    f"{distance:.2f}" if distance is not None else "?"
                    for distance in distances
                )
                cv2.putText(
                    camera_view,
                    f"ESTIMATED L/C/R 10TH-PCT DISTANCE (M): {distance_text}",
                    (12, 132),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (255, 255, 255),
                    1,
                )
            cv2.putText(
                camera_view,
                (
                    f"NEAR-PATH CUE: <= {obstacle_distance_m:.2f} m "
                    f"({'MOTOR GATE' if autonomy is not None else 'DISPLAY ONLY'})"
                    if depth_estimator.is_metric
                    else "RELATIVE DEPTH - DISTANCE NOT AVAILABLE"
                ),
                (12, 156),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 165, 255),
                1,
            )
            cv2.putText(
                camera_view,
                (
                    f"DEPTH AGE: {depth_age * 1000:.0f} ms"
                    if depth_age is not None
                    else "DEPTH AGE: unavailable"
                ),
                (12, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                camera_view,
                "Q/ESC: quit",
                (12, PREVIEW_SIZE[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

            try:
                window_title = (
                    "Limited depth autonomy - experimental"
                    if autonomy is not None
                    else "Depth-only autonomy preview - motors disabled"
                )
                cv2.imshow(window_title, np.hstack((camera_view, depth_view)))
                window_opened = True
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as error:
                raise RuntimeError(
                    "OpenCV could not display the drive window; stopping."
                ) from error

            if key in (ord("q"), 27):
                break
            if key == ord("a") and autonomy is not None:
                autonomy.set_armed(True)
            elif key == ord("x") and autonomy is not None:
                autonomy.set_armed(False)

    finally:
        try:
            if car_controller is not None:
                try:
                    car_controller.stop_and_center()
                finally:
                    car_controller.close()
        finally:
            try:
                depth_estimator.stop()
            finally:
                stream.stop()
                plan_log.close()
                if window_opened:
                    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preview indoor metric depth route suggestions."
    )
    parser.add_argument(
        "--obstacle-distance-m",
        type=float,
        default=DEFAULT_OBSTACLE_DISTANCE_M,
        help=(
            "display-only near-path threshold in meters "
            f"(default: {DEFAULT_OBSTACLE_DISTANCE_M:.1f})"
        ),
    )
    parser.add_argument(
        "--enable-motor-control",
        action="store_true",
        help=(
            "allow limited supervised motor output; still requires pressing A "
            "in the video window to arm"
        ),
    )
    args = parser.parse_args()
    main(
        obstacle_distance_m=args.obstacle_distance_m,
        enable_motor_control=args.enable_motor_control,
    )
