
"""Follow the main road using only Roboflow's center_line_dash detections.

The car stays stopped until armed with A. X or Space stops it; Q/ESC exits.
The detector calls the Roboflow hosted API, so camera frames leave this PC.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np

import roboflow as roboflow_api
from beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_STOP,
    CarController,
    clamp,
)
from roboflow import RoboflowLaneDetector
from white_line_drive import LineDetection

# The model must return this exact class. Solid road edges and unrelated white
# objects are ignored even when they are bright or white.
TARGET_CLASS = "center_line_dash"
MIN_CONFIDENCE = 0.40
INFERENCE_TIMEOUT_SECONDS = 1.5

# Only inspect the road ahead. Keep side-road dashes near the image edges out.
ROI_X_MIN = 0.15
ROI_X_MAX = 0.85
ROI_Y_MIN = 0.25
ROI_Y_MAX = 0.98
SEED_Y_MIN = 0.58
TARGET_Y = 0.82
FAR_Y = 0.60
MIN_CHAIN_DASHES = 2
MAX_CHAIN_DASHES = 8

# The manual file uses 0x8A (138) for forward. These autonomous values are
# faster, while still reducing speed somewhat as the detected path bends.
AUTO_STRAIGHT_THROTTLE = 0xA0  # 160
AUTO_BEND_THROTTLE = 0x92      # 146
AUTO_STEERING_GAIN = 36
STEERING_SMOOTHING = 0.65
INFERENCE_FRESH_SECONDS = 0.40
COMMAND_HEARTBEAT_SECONDS = 0.05


@dataclass(frozen=True)
class DashBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


@dataclass(frozen=True)
class DashDetection(LineDetection):
    boxes: tuple[DashBox, ...] = ()
    chain: tuple[DashBox, ...] = ()
    mean_confidence: float = 0.0
    owner = "basel"
    sub = "roee"
    subsub = "roe"


class CenterDashDetector(RoboflowLaneDetector):
    """Use only exact center-line dash detections and join them into a path."""

    def __init__(self) -> None:
        super().__init__()
        self.visible_boxes: tuple[DashBox, ...] = ()
        self.selected_boxes: tuple[DashBox, ...] = ()

    def detect(self, frame: np.ndarray) -> DashDetection | None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("Expected a non-empty BGR camera frame.")

        if self._previous_frame_shape != frame.shape[:2]:
            self._previous_path = ()
            self._missed_frames = 0
            self._previous_frame_shape = frame.shape[:2]

        self.visible_boxes = ()
        self.selected_boxes = ()
        encoded_ok, encoded = cv2.imencode(".jpg", frame)
        if not encoded_ok:
            raise RuntimeError("Could not encode the camera frame.")

        query = urlencode({
            "api_key": self._api_key,
            "confidence": roboflow_api.ROBOFLOW_CONFIDENCE,
            "overlap": roboflow_api.ROBOFLOW_OVERLAP,
        })
        request = Request(
            f"{roboflow_api.ROBOFLOW_API_URL}/{self._model_id}?{query}",
            data=encoded.tobytes(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=INFERENCE_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read())
        except HTTPError as error:
            raise RuntimeError(
                f"Roboflow inference failed with HTTP {error.code}."
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not reach Roboflow inference: {error.reason}"
            ) from error

        if not isinstance(payload, dict):
            raise RuntimeError("Roboflow returned an unexpected response.")
        detection = self.parse_predictions(frame.shape, payload)
        if detection is None:
            return self._miss()

        self._missed_frames = 0
        self._previous_path = detection.path_points
        return detection

    def parse_predictions(
        self,
        frame_shape: tuple[int, ...],
        payload: dict[str, object],
    ) -> DashDetection | None:
        height, width = frame_shape[:2]
        predictions = payload.get("predictions", [])
        if not isinstance(predictions, list):
            raise ValueError("Roboflow response has no predictions list.")

        boxes: list[DashBox] = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                continue
            class_name = str(prediction.get("class", "")).strip().lower()
            if class_name != TARGET_CLASS:
                continue
            try:
                confidence = float(prediction.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            if confidence < MIN_CONFIDENCE:
                continue

            points = self._prediction_points(prediction)
            if len(points) < 3:
                continue
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            if not (
                width * ROI_X_MIN <= center_x <= width * ROI_X_MAX
                and height * ROI_Y_MIN <= center_y <= height * ROI_Y_MAX
            ):
                continue
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            if x2 - x1 > width * 0.25 or y2 - y1 > height * 0.20:
                continue
            boxes.append(DashBox(x1, y1, x2, y2, confidence))

        # Merge overlapping/repeated predictions for the same painted dash.
        boxes.sort(key=lambda box: box.confidence, reverse=True)
        unique: list[DashBox] = []
        for box in boxes:
            duplicate = any(
                self._same_dash(box, kept)
                for kept in unique
            )
            if not duplicate:
                unique.append(box)
        self.visible_boxes = tuple(unique)

        chain = self._select_chain(unique, width, height)
        self.selected_boxes = tuple(chain)
        if len(chain) < MIN_CHAIN_DASHES:
            return None

        ordered = sorted(chain, key=lambda box: box.center_y)
        ys = np.asarray([box.center_y for box in ordered], dtype=np.float64)
        xs = np.asarray([box.center_x for box in ordered], dtype=np.float64)
        target_y = float(np.clip(height * TARGET_Y, ys[0], ys[-1]))
        far_y = float(np.clip(height * FAR_Y, ys[0], ys[-1]))
        near_y = float(np.clip(height * 0.93, ys[0], ys[-1]))
        target_x = float(np.interp(target_y, ys, xs))
        far_x = float(np.interp(far_y, ys, xs))
        near_x = float(np.interp(near_y, ys, xs))
        curvature = (near_x - far_x) / max(1.0, width / 2.0)
        path_points = tuple(
            (box.center_x, box.center_y)
            for box in ordered
        )
        mean_confidence = float(np.mean([box.confidence for box in chain]))
        return DashDetection(
            center_x=target_x,
            coverage=len(chain) / max(1, len(unique)),
            curvature=curvature,
            path_points=path_points,
            boxes=tuple(unique),
            chain=tuple(ordered),
            mean_confidence=mean_confidence,
        )

    @staticmethod
    def _same_dash(first: DashBox, second: DashBox) -> bool:
        intersection_width = max(
            0.0,
            min(first.x2, second.x2) - max(first.x1, second.x1),
        )
        intersection_height = max(
            0.0,
            min(first.y2, second.y2) - max(first.y1, second.y1),
        )
        intersection = intersection_width * intersection_height
        union = first.width * first.height + second.width * second.height - intersection
        overlap = intersection / max(1.0, union)
        close_centers = (
            abs(first.center_x - second.center_x) < max(7.0, min(first.width, second.width) * 0.45)
            and abs(first.center_y - second.center_y) < max(9.0, min(first.height, second.height) * 0.45)
        )
        return overlap >= 0.30 or close_centers

    def _select_chain(
        self,
        boxes: list[DashBox],
        width: int,
        height: int,
    ) -> list[DashBox]:
        seeds = [box for box in boxes if box.center_y >= height * SEED_Y_MIN]
        if not seeds:
            return []

        previous_x = (
            self._previous_path[-1][0]
            if self._previous_path
            else width / 2.0
        )
        seed = max(
            seeds,
            key=lambda box: (
                box.center_y / height
                - 0.75 * abs(box.center_x - previous_x) / width
                - 0.20 * abs(box.center_x - width / 2.0) / width
                + 0.15 * box.confidence
            ),
        )
        chain = [seed]  # bottom-most dash first, then connect upward
        remaining = [box for box in boxes if box is not seed]

        while remaining and len(chain) < MAX_CHAIN_DASHES:
            current = chain[-1]
            options: list[tuple[float, DashBox]] = []
            for candidate in remaining:
                vertical_gap = current.center_y - candidate.center_y
                if vertical_gap < height * 0.025:
                    continue
                predicted_x = current.center_x
                if len(chain) >= 2:
                    lower = chain[-2]
                    delta_y = current.center_y - lower.center_y
                    if abs(delta_y) > 1.0:
                        slope = (current.center_x - lower.center_x) / delta_y
                        predicted_x = current.center_x + slope * (
                            candidate.center_y - current.center_y
                        )
                max_lateral = max(width * 0.09, vertical_gap * 1.65)
                residual = abs(candidate.center_x - predicted_x)
                if residual > max_lateral:
                    continue
                score = (
                    residual / max_lateral
                    + 0.20 * abs(candidate.center_x - previous_x) / width
                    - 0.12 * candidate.confidence
                )
                options.append((score, candidate))
            if not options:
                break
            _, next_box = min(options, key=lambda item: item[0])
            chain.append(next_box)
            remaining.remove(next_box)

        return chain


class SafeDashDriver:
    """Send commands at a steady rate and stop when detections go stale."""

    def __init__(self, controller: CarController) -> None:
        self._controller = controller
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._armed = False
        self._steering = CENTER
        self._throttle = THROTTLE_STOP
        self._valid_detection_at = 0.0
        self._status = "DISARMED - press A"
        self._thread = threading.Thread(
            target=self._send_loop,
            name="car-command-heartbeat",
            daemon=True,
        )
        self._thread.start()

    @property
    def status(self) -> str:
        with self._lock:
            if (
                self._armed
                and time.monotonic() - self._valid_detection_at > INFERENCE_FRESH_SECONDS
            ):
                return "ARMED - VISION STALE; STOP"
            return self._status

    def set_armed(self, armed: bool) -> None:
        with self._lock:
            self._armed = armed
            self._steering = CENTER
            self._throttle = THROTTLE_STOP
            self._valid_detection_at = 0.0
            self._status = "ARMED - waiting for dash chain" if armed else "DISARMED - press A"

    def update(
        self,
        detection: DashDetection | None,
        frame_width: int,
    ) -> None:
        if frame_width <= 0:
            raise ValueError("frame_width must be positive.")
        with self._lock:
            if not self._armed:
                return
            if detection is None:
                self._steering = CENTER
                self._throttle = THROTTLE_STOP
                self._valid_detection_at = 0.0
                self._status = "ARMED - need 2 connected center dashes; STOP"
                return

            error = (detection.center_x - frame_width / 2.0) / (frame_width / 2.0)
            desired_steering = clamp(
                CENTER + round(error * AUTO_STEERING_GAIN),
                STEERING_MIN,
                STEERING_MAX,
            )
            self._steering = clamp(
                round(
                    (1.0 - STEERING_SMOOTHING) * self._steering
                    + STEERING_SMOOTHING * desired_steering
                ),
                STEERING_MIN,
                STEERING_MAX,
            )
            bend = min(1.0, max(abs(error), abs(detection.curvature) * 0.65))
            if len(detection.chain) == MIN_CHAIN_DASHES:
                bend = max(bend, 0.45)
            self._throttle = round(
                AUTO_STRAIGHT_THROTTLE
                - bend * (AUTO_STRAIGHT_THROTTLE - AUTO_BEND_THROTTLE)
            )
            if detection.mean_confidence < 0.50:
                self._throttle = min(self._throttle, AUTO_BEND_THROTTLE)
            self._valid_detection_at = time.monotonic()
            self._status = (
                f"FOLLOWING {len(detection.chain)} DASHES; "
                f"STEERING {self._steering}; SPEED {self._throttle}"
            )

    def _send_loop(self) -> None:
        while not self._shutdown.is_set():
            now = time.monotonic()
            with self._lock:
                fresh = now - self._valid_detection_at <= INFERENCE_FRESH_SECONDS
                if self._armed and fresh:
                    steering, throttle = self._steering, self._throttle
                else:
                    steering, throttle = CENTER, THROTTLE_STOP
            try:
                self._controller.send_drive(steering, throttle)
            except OSError:
                with self._lock:
                    self._armed = False
                    self._steering = CENTER
                    self._throttle = THROTTLE_STOP
                    self._status = "CONTROL LINK ERROR - STOP"
            self._shutdown.wait(COMMAND_HEARTBEAT_SECONDS)

    def close(self) -> None:
        self._shutdown.set()
        self._thread.join(timeout=1.0)
        try:
            self._controller.stop_and_center()
        finally:
            self._controller.close()


def draw_view(
    frame: np.ndarray,
    detector: CenterDashDetector,
    detection: DashDetection | None,
    status: str,
) -> np.ndarray:
    view = frame.copy()
    selected = set(detector.selected_boxes)
    for box in detector.visible_boxes:
        is_selected = box in selected
        color = (0, 255, 0) if is_selected else (220, 0, 220)
        thickness = 3 if is_selected else 2
        top_left = (int(box.x1), int(box.y1))
        bottom_right = (int(box.x2), int(box.y2))
        cv2.rectangle(view, top_left, bottom_right, color, thickness)
        label = f"{TARGET_CLASS} {box.confidence:.2f}"
        label_y = max(16, int(box.y1) - 5)
        cv2.putText(
            view,
            label,
            (int(box.x1), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    if detection is not None:
        points = np.asarray(
            [(int(x), int(y)) for x, y in detection.path_points],
            dtype=np.int32,
        )
        if len(points) > 1:
            cv2.polylines(view, [points], False, (0, 255, 255), 2, cv2.LINE_AA)
        target = (int(detection.center_x), int(view.shape[0] * TARGET_Y))
        cv2.circle(view, target, 8, (0, 255, 0), -1)
        cv2.line(view, (view.shape[1] // 2, view.shape[0] - 1), target, (0, 255, 255), 1)

    cv2.rectangle(view, (0, 0), (view.shape[1], 58), (20, 20, 20), -1)
    cv2.putText(
        view,
        status[:85],
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        view,
        "A arm | X/SPACE stop | Q/ESC quit",
        (8, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def main() -> None:
    # Prompt for the API key before connecting to the car.
    detector = CenterDashDetector()
    capture = cv2.VideoCapture(RTSP_URL)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    controller = CarController()
    controller.stop_and_center()
    driver = SafeDashDriver(controller)
    print("Center-dash preview ready; the car is DISARMED.")
    print("A = arm, X/Space = stop, Q/Esc = quit.")
    print("Only the exact class 'center_line_dash' can command movement.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                driver.set_armed(False)
                print("Camera frame lost; stopping the car.")
                break

            try:
                detection = detector.detect(frame)
                driver.update(detection, frame.shape[1])
            except Exception as error:
                detection = None
                driver.update(None, frame.shape[1])
                detector.visible_boxes = ()
                detector.selected_boxes = ()
                message = f"INFERENCE ERROR - STOP: {type(error).__name__}"
            else:
                message = driver.status

            cv2.imshow(
                "Center Dash Autonomous Drive - CLICK HERE",
                draw_view(frame, detector, detection, message),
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
