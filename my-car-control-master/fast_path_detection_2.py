"""
Fast Object Detection & Threaded Camera for Dashed White Lines.

Solves camera lag using a dedicated background capture thread.
Replaces pixel-wise line fitting with a bounding-box object detection
paradigm, specifically filtering for short dashed segments (ignoring 
long continuous lines) and steering through their centers sequentially.

UPDATES (v4 - High Strictness Standard):
- Scans only the lower 2/5 of the frame to ignore ceiling/windows.
- Rejects any white lines that overlap or are adjacent to red lines (curbs).
- Applies a 4-tick left offset to the steering trim upon initialization.
- ADDED: Strict Aspect Ratio and Area constraints to ignore long edges and small noise.
- ADDED: Solidity filtering (Area / Convex Hull Area) to explicitly reject directional 
  arrows (>>>>), curves, and non-rectangular shapes.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from beginner_car_control import (
    NOMINAL_CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    STEERING_STEP,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
    CarController,
    clamp,
)

PREVIEW_SIZE = (640, 480)

# Set the default center to be 4 ticks to the left.
TRIM_OFFSET_STEPS = 4
LINE_DRIVE_CENTER = NOMINAL_CENTER - (TRIM_OFFSET_STEPS * STEERING_STEP)

STRAIGHT_THROTTLE = 0x98 + (3 * STEERING_STEP)
CURVE_THROTTLE = THROTTLE_FORWARD

# HSV White Thresholds
WHITE_VALUE_MIN = 200
WHITE_SATURATION_MAX = 55

# HSV Red Thresholds (Curbs)
RED_LOWER1 = np.array([0, 100, 100])
RED_UPPER1 = np.array([10, 255, 255])
RED_LOWER2 = np.array([160, 100, 100])
RED_UPPER2 = np.array([180, 255, 255])

# STRICT Object Detection Filters (for short dashed lines only)
MIN_AREA = 40            # Ignores tiny specks of dust/noise
MAX_AREA = 900           # Ignores long continuous solid lines or massive glare spots
MIN_ASPECT_RATIO = 1.5   # Ignores squares (like the start/finish line checkers)
MAX_ASPECT_RATIO = 5.0   # Ignores very long continuous lines 
MIN_SOLIDITY = 0.80      # CRITICAL: Rejects arrows (>>>>), P-circles, and curved artifacts


class FastCameraStream:
    """Reads frames in a background thread to completely eliminate network/processing lag."""
    
    def __init__(self, url: str = RTSP_URL):
        self.cap = cv2.VideoCapture(url)
        # Minimize internal buffering
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.running = True
        
        if self.ret:
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()

    def _update(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.ret = ret
                self.frame = frame
            else:
                time.sleep(0.01)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.ret or self.frame is None:
            return False, None
        return self.ret, self.frame.copy()

    def stop(self) -> None:
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1.0)
        self.cap.release()


@dataclass
class DashObject:
    box: tuple[int, int, int, int]  # x, y, w, h
    center: tuple[int, int]         # cx, cy
    angle: float                    # orientation


class DashObjectDetector:
    """
    A fast bounding-box object detector optimized for short white lines.
    """
    
    def detect(self, frame: np.ndarray) -> list[DashObject]:
        # Only scan the lower 2/5 (40%) of the image
        roi_top = int(frame.shape[0] * 0.6)
        roi_frame = frame[roi_top:, :]
        
        hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        
        # --- Red Curb Detection ---
        mask_red1 = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
        mask_red2 = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        
        # Dilate the red mask to catch adjacent white lines
        kernel_red = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        mask_red_dilated = cv2.dilate(mask_red, kernel_red)

        # --- White Dash Detection ---
        mask_white = cv2.inRange(
            hsv,
            np.array([0, 0, WHITE_VALUE_MIN]),
            np.array([179, WHITE_SATURATION_MAX, 255])
        )
        
        # Fast morphology to solidify dashes
        kernel_white = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, kernel_white)
        
        contours, _ = cv2.findContours(mask_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        dashes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # 1. Strict Area Check
            if not (MIN_AREA < area < MAX_AREA):
                continue
                
            # 2. Strict Solidity Check (Rejects arrows ">>>>" and circles)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
                
            solidity = float(area) / hull_area
            if solidity < MIN_SOLIDITY:
                continue
                
            box_x, box_y, box_w, box_h = cv2.boundingRect(cnt)
            
            # 3. Anti-Curb Safety Check
            overlap = mask_red_dilated[box_y:box_y+box_h, box_x:box_x+box_w]
            if cv2.countNonZero(overlap) > 0:
                continue 
                
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            
            # Normalize aspect ratio
            if h > w:
                w, h = h, w
                angle += 90
                
            aspect_ratio = w / max(1, h)
            
            # 4. Strict Aspect Ratio Check (Must be a clear rectangle)
            if MIN_ASPECT_RATIO < aspect_ratio < MAX_ASPECT_RATIO:
                cy += roi_top
                box_y += roi_top
                
                dashes.append(DashObject(
                    box=(box_x, box_y, box_w, box_h),
                    center=(int(cx), int(cy)),
                    angle=angle
                ))
                
        # Sort dashes from bottom to top
        dashes.sort(key=lambda d: d.center[1], reverse=True)
        return dashes


class DashFollower:
    """Evaluates the sequence of detected dashes and computes steering to follow their curve."""
    
    def __init__(self, controller: CarController):
        self.controller = controller
        self.armed = False
        self.status = "DISARMED"
        self._last_send = 0.0
        
        # Initialization logic: Immediately apply the 4-tick left trim
        print(f"Applying startup trim: 4 ticks left. New center is {LINE_DRIVE_CENTER}.")
        self.controller.send_drive(LINE_DRIVE_CENTER, THROTTLE_STOP)

    def set_armed(self, armed: bool) -> None:
        self.armed = armed
        if not armed:
            # Revert to our new trimmed center when stopping
            self.controller.send_drive(LINE_DRIVE_CENTER, THROTTLE_STOP)
        self.status = "ARMED" if armed else "DISARMED"

    def update(self, dashes: list[DashObject], frame_width: int, frame_height: int) -> str:
        now = time.monotonic()
        if not self.armed:
            return self.status

        if not dashes:
            self.controller.send_drive(LINE_DRIVE_CENTER, THROTTLE_STOP)
            self.status = "ARMED - NO DASHES FOUND (STOPPED)"
            return self.status

        # Lookahead logic
        target_dash = dashes[1] if len(dashes) > 1 else dashes[0]
        
        target_x, target_y = target_dash.center
        center_x = frame_width / 2
        
        # Calculate normalized error (-1.0 to 1.0)
        error = (target_x - center_x) / (frame_width / 2)
        
        # Steering gain (applied ON TOP OF the new trimmed center)
        steering_offset = int(error * (4 * STEERING_STEP))
        steering = clamp(LINE_DRIVE_CENTER + steering_offset, STEERING_MIN, STEERING_MAX)
        
        # Throttle logic
        if abs(error) > 0.4:
            throttle = CURVE_THROTTLE
        else:
            throttle = STRAIGHT_THROTTLE

        # Heartbeat send
        if now - self._last_send > 0.05:
            self.controller.send_drive(steering, throttle)
            self._last_send = now
            
        self.status = f"ARMED - TRACKING {len(dashes)} DASHES | STR: {steering} THR: {throttle}"
        return self.status


def draw_hud(frame: np.ndarray, dashes: list[DashObject], status: str) -> np.ndarray:
    view = cv2.resize(frame, PREVIEW_SIZE)
    scale_x = PREVIEW_SIZE[0] / frame.shape[1]
    scale_y = PREVIEW_SIZE[1] / frame.shape[0]
    
    roi_top_scaled = int(frame.shape[0] * 0.6 * scale_y)
    cv2.line(view, (0, roi_top_scaled), (PREVIEW_SIZE[0], roi_top_scaled), (255, 255, 255), 1)
    cv2.putText(view, "ROI BOUNDARY", (10, roi_top_scaled - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    if dashes:
        pts = []
        for i, dash in enumerate(dashes):
            x, y, w, h = dash.box
            sx, sy = int(x * scale_x), int(y * scale_y)
            sw, sh = int(w * scale_x), int(h * scale_y)
            cx, cy = int(dash.center[0] * scale_x), int(dash.center[1] * scale_y)
            pts.append((cx, cy))
            
            color = (0, 255, 0) if (len(dashes) > 1 and i == 1) or (len(dashes) == 1 and i == 0) else (255, 100, 0)
            cv2.rectangle(view, (sx, sy), (sx + sw, sy + sh), color, 2)
            cv2.circle(view, (cx, cy), 4, (0, 0, 255), -1)

        if len(pts) > 1:
            for i in range(len(pts) - 1):
                cv2.line(view, pts[i], pts[i+1], (0, 255, 255), 2)

    cv2.putText(view, status, (15, PREVIEW_SIZE[1] - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return view


def main() -> None:
    print("Connecting to fast camera stream...")
    camera = FastCameraStream(RTSP_URL)
    
    if not camera.ret:
        print("Failed to open camera stream.")
        return

    controller = CarController()
    detector = DashObjectDetector()
    follower = DashFollower(controller)
    
    print("Ready. Press A to arm, X to stop, Q to quit.")

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                time.sleep(0.01)
                continue

            dashes = detector.detect(frame)
            status = follower.update(dashes, frame.shape[1], frame.shape[0])
            view = draw_hud(frame, dashes, status)

            cv2.imshow("Fast Object Detection - Dash Tracking V4", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key in (ord('a'), ord('A')):
                follower.set_armed(True)
            elif key in (ord('x'), ord('X')):
                follower.set_armed(False)
    finally:
        print("Cleaning up...")
        follower.set_armed(False)
        time.sleep(0.1)
        controller.close()
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()