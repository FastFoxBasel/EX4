"""Follow only the learned center_line_dash detections and treat red curbs as turn cues.

The center dash chain determines direction. Red curb pixels never become a
path; they only sharpen turn response, reduce speed, or stop the car if a curb
is too close to the detected path. The car stays stopped until A is pressed.
"""
from __future__ import annotations

import cv2
import numpy as np

from beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_STOP,
    CarController,
    clamp,
)
from center_dash_drive import (
    AUTO_BEND_THROTTLE,
    AUTO_STRAIGHT_THROTTLE,
    CenterDashDetector,
    DashDetection,
    SafeDashDriver,
    draw_view,
)

# Stronger steering than the original center-dash driver. Curbs and measured
# dash curvature use the sharp gain; straight segments still use a firm gain.
NORMAL_STEERING_GAIN = 52
SHARP_STEERING_GAIN = 76
STEERING_SMOOTHING = 0.78
CURVE_THRESHOLD = 0.10

# Red is searched beside linked center dashes, within the road-facing image.
RED_ROI_Y = 0.25
CURB_NEAR_PATH_FRACTION = 0.055
CURB_SIDE_NEAR_FRACTION = 0.10
CURB_SIDE_FAR_FRACTION = 0.30
MIN_RED_PIXELS = 10


def find_red_curbs(
    frame: np.ndarray,
    detection: DashDetection | None,
) -> tuple[np.ndarray, bool, bool]:
    """Return red mask, turn cue, and too-close-to-path flag.

    Spatial checks are anchored to the exact center-line dash chain. Red
    markings can never be selected as the driving path.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(
        hsv,
        np.array([0, 75, 45], dtype=np.uint8),
        np.array([12, 255, 255], dtype=np.uint8),
    )
    upper_red = cv2.inRange(
        hsv,
        np.array([168, 75, 45], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    red_mask = cv2.bitwise_or(lower_red, upper_red)
    red_mask[: int(height * RED_ROI_Y), :] = 0
    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )

    if detection is None or len(detection.chain) < 2:
        return red_mask, False, False

    turn_evidence = 0
    curb_too_close = False
    for dash in detection.chain:
        center_x = int(round(dash.center_x))
        center_y = int(round(dash.center_y))
        half_height = max(3, int(round(dash.height * 0.8)), int(height * 0.012))
        y1 = max(int(height * RED_ROI_Y), center_y - half_height)
        y2 = min(height, center_y + half_height + 1)
        if y2 <= y1:
            continue

        near_half_width = max(4, int(width * CURB_NEAR_PATH_FRACTION))
        near_x1 = max(0, center_x - near_half_width)
        near_x2 = min(width, center_x + near_half_width + 1)
        near_count = cv2.countNonZero(red_mask[y1:y2, near_x1:near_x2])
        if near_count >= max(5, MIN_RED_PIXELS // 2):
            curb_too_close = True

        side_inner = int(width * CURB_SIDE_NEAR_FRACTION)
        side_outer = int(width * CURB_SIDE_FAR_FRACTION)
        left_x1 = max(0, center_x - side_outer)
        left_x2 = max(0, center_x - side_inner)
        right_x1 = min(width, center_x + side_inner)
        right_x2 = min(width, center_x + side_outer)
        left_count = (
            cv2.countNonZero(red_mask[y1:y2, left_x1:left_x2])
            if left_x2 > left_x1 else 0
        )
        right_count = (
            cv2.countNonZero(red_mask[y1:y2, right_x1:right_x2])
            if right_x2 > right_x1 else 0
        )
        if max(left_count, right_count) >= MIN_RED_PIXELS:
            turn_evidence += 1

    # Requiring evidence at multiple linked dashes reduces single-frame color
    # noise from toys, reflections, or other red objects.
    return red_mask, turn_evidence >= 2, curb_too_close


class CurbAwareDashDriver(SafeDashDriver):
    """Sharper center-dash following with red-curb safety handling."""

    def update(
        self,
        detection: DashDetection | None,
        frame_width: int,
        *,
        red_turn_hint: bool = False,
        red_near_path: bool = False,
    ) -> None:
        if frame_width <= 0:
            raise ValueError("frame_width must be positive.")
        if detection is None:
            super().update(None, frame_width)
            return
        if red_near_path:
            super().update(None, frame_width)
            with self._lock:
                if self._armed:
                    self._status = "ARMED - RED CURB TOO CLOSE; STOP"
            return

        with self._lock:
            if not self._armed:
                return
            error = (detection.center_x - frame_width / 2.0) / (frame_width / 2.0)
            sharp = red_turn_hint or abs(detection.curvature) >= CURVE_THRESHOLD
            gain = SHARP_STEERING_GAIN if sharp else NORMAL_STEERING_GAIN
            desired_steering = clamp(
                CENTER + round(error * gain), STEERING_MIN, STEERING_MAX
            )
            self._steering = clamp(
                round(
                    (1.0 - STEERING_SMOOTHING) * self._steering
                    + STEERING_SMOOTHING * desired_steering
                ),
                STEERING_MIN,
                STEERING_MAX,
            )

            bend = min(1.0, max(abs(error), abs(detection.curvature) * 0.75))
            if len(detection.chain) <= 2:
                bend = max(bend, 0.45)
            self._throttle = round(
                AUTO_STRAIGHT_THROTTLE
                - bend * (AUTO_STRAIGHT_THROTTLE - AUTO_BEND_THROTTLE)
            )
            if red_turn_hint or sharp:
                self._throttle = min(self._throttle, AUTO_BEND_THROTTLE)
            if detection.mean_confidence < 0.50:
                self._throttle = min(self._throttle, AUTO_BEND_THROTTLE)

            self._valid_detection_at = __import__("time").monotonic()
            cue = " RED CURB TURN" if red_turn_hint else ""
            self._status = (
                f"FOLLOWING {len(detection.chain)} CENTER DASHES; "
                f"STEERING {self._steering}; SPEED {self._throttle}{cue}"
            )


def tint_red_curb_pixels(frame: np.ndarray, red_mask: np.ndarray) -> np.ndarray:
    """Tint detected red curb pixels for the live preview."""
    view = frame.copy()
    selected = red_mask > 0
    if np.any(selected):
        red = np.zeros_like(view[selected])
        red[:, 2] = 255
        view[selected] = cv2.addWeighted(view[selected], 0.35, red, 0.65, 0)
    return view


def main() -> None:
    detector = CenterDashDetector()
    capture = cv2.VideoCapture(RTSP_URL)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    controller = CarController()
    controller.stop_and_center()
    driver = CurbAwareDashDriver(controller)
    print("Curb-aware center-dash preview ready; car is DISARMED.")
    print("A = arm, X/Space = stop, Q/Esc = quit.")
    print("Only linked center_line_dash detections steer the car.")
    print("Red curbs are turn/safety cues only; they are never the path.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                driver.set_armed(False)
                print("Camera frame lost; stopping the car.")
                break

            red_mask: np.ndarray | None = None
            red_turn_hint = False
            red_near_path = False
            try:
                detection = detector.detect(frame)
                red_mask, red_turn_hint, red_near_path = find_red_curbs(
                    frame, detection
                )
                driver.update(
                    detection,
                    frame.shape[1],
                    red_turn_hint=red_turn_hint,
                    red_near_path=red_near_path,
                )
                message = driver.status
                if red_near_path and driver.status.startswith("ARMED"):
                    message = "ARMED - RED CURB TOO CLOSE; STOP"
                elif red_turn_hint:
                    message += " | RED CURB TURN"
            except Exception as error:
                detection = None
                driver.update(None, frame.shape[1])
                detector.visible_boxes = ()
                detector.selected_boxes = ()
                message = f"VISION ERROR - STOP: {type(error).__name__}"

            display_frame = (
                tint_red_curb_pixels(frame, red_mask)
                if red_mask is not None else frame
            )
            cv2.imshow(
                "Curb-Aware Center Dash Drive - CLICK HERE",
                draw_view(display_frame, detector, detection, message),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("a"), ord("A")):
                driver.set_armed(True)
            elif key in (ord("x"), ord("X"), ord(" ")):
                driver.set_armed(False)
    finally:
        print("Stopping and centering the car.")
        try:
            driver.close()
        finally:
            capture.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
