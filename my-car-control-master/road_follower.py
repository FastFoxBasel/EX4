"""
Road Surface Follower — detects the dark road surface, not white dashes.

Why this works better than dash detection:
  The driving mat's road is a large, continuous dark navy/grey surface that
  fills most of the camera frame. Unlike tiny white dashes (easily confused
  with arrows >>>, parking lines, chevrons, floor tiles, etc.), the dark
  road surface is massive and visually unique — nothing else on the mat
  looks like it.

Latency fix:
  Uses FFmpeg low-latency RTSP flags + a background grab thread to minimize
  the camera-to-screen delay from ~1s down to ~50–150ms.

Controls:
  A     arm (start driving)
  X     stop
  M     toggle raw road-mask view (for tuning thresholds)
  +/-   raise/lower the ROAD_GRAY_MAX threshold live
  Q/ESC quit
"""

from __future__ import annotations

import os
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

# ─── Display ────────────────────────────────────────────────────────────────
PREVIEW_SIZE = (640, 480)

# ─── Steering Trim ──────────────────────────────────────────────────────────
TRIM_OFFSET_STEPS = 4
DRIVE_CENTER = NOMINAL_CENTER - (TRIM_OFFSET_STEPS * STEERING_STEP)

# ─── Throttle ───────────────────────────────────────────────────────────────
STRAIGHT_THROTTLE = 0x98 + (3 * STEERING_STEP)
CURVE_THROTTLE    = THROTTLE_FORWARD

# ─── Road Surface Detection ────────────────────────────────────────────────
#
# The road is the darkest, least-colorful surface in view. These thresholds
# isolate it from everything else (floor tiles are brighter, curbs are more
# saturated, sand/tan areas are warmer and lighter).
#
# If the mask is too sparse → raise ROAD_GRAY_MAX (or press + at runtime).
# If the mask picks up floor tiles → lower ROAD_GRAY_MAX (or press -).
#
ROAD_GRAY_MIN     = 10    # excludes pure black (sensor noise)
ROAD_GRAY_MAX     = 135   # upper brightness cutoff (raised: dashes aren't fully white)
ROAD_SAT_MAX      = 90    # excludes colorful objects (red curbs, green trees)
ROI_TOP_FRACTION  = 0.56  # analyze only the bottom 44% of the frame (4/5 of original)
MIN_ROAD_FRACTION = 0.08  # valid road band must span ≥ 8% of frame width
NUM_SCAN_BANDS    = 12    # horizontal bands scanned for road center
MORPH_KERNEL_SIZE = 9     # morphological cleanup kernel diameter

# ─── Red Curb Exclusion ────────────────────────────────────────────────────
# Red curbs border the road edges. We detect them and subtract from the
# road mask so the car never steers onto a curb.
RED_LOWER1 = np.array([0,   80, 60])    # red hue wraps around 0/180
RED_UPPER1 = np.array([12, 255, 255])
RED_LOWER2 = np.array([160, 80, 60])
RED_UPPER2 = np.array([180, 255, 255])
RED_DILATE_SIZE = 15  # pixels of safety margin around detected curbs

# ─── Steering Controller ───────────────────────────────────────────────────
IMMEDIATE_WEIGHT   = 0.35  # weight for "where is the car now"
LOOKAHEAD_WEIGHT   = 0.65  # weight for "where is the road going"
STEERING_GAIN      = 5.5 * STEERING_STEP   # proportional gain
D_GAIN_FACTOR      = 0.25  # derivative gain = STEERING_GAIN × this
CURVE_ERROR_THRESH = 0.25  # |error| or |curvature| above this → slow down
HEARTBEAT_SECONDS  = 0.05  # interval between drive commands


# ═══════════════════════════════════════════════════════════════════════════
#  LOW-LATENCY RTSP CAMERA
# ═══════════════════════════════════════════════════════════════════════════

class LowLatencyCamera:
    """Background-threaded RTSP capture with FFmpeg low-latency flags.

    Three things combine to cut the camera delay from ~1 s to ~50–150 ms:

      1. RTSP over UDP (not TCP) — no retransmission delays
      2. ``fflags=nobuffer`` tells FFmpeg's demuxer not to buffer
      3. A background thread continuously grabs (and discards) stale
         frames so ``read()`` always returns the most recently decoded one
    """

    def __init__(self, url: str = RTSP_URL):
        # Tell FFmpeg to use UDP transport and minimise internal buffering.
        # Format: key;value|key;value  (parsed by OpenCV's FFmpeg backend)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;udp"
            "|fflags;nobuffer"
            "|framedrop;1"
        )

        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ret = False
        self._running = True
        self._frame_time = 0.0

        # Verify the stream works with one blocking read.
        self._ret, self._frame = self.cap.read()
        if self._ret:
            self._frame_time = time.monotonic()
            self._thread = threading.Thread(
                target=self._grab_loop, daemon=True, name="camera-grab",
            )
            self._thread.start()

    # ── background loop ──
    def _grab_loop(self) -> None:
        while self._running:
            ok = self.cap.grab()
            if ok:
                ok, frame = self.cap.retrieve()
                if ok:
                    with self._lock:
                        self._ret = True
                        self._frame = frame
                        self._frame_time = time.monotonic()
            else:
                time.sleep(0.005)

    # ── public API ──
    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    @property
    def is_opened(self) -> bool:
        return self.cap.isOpened() and self._ret

    @property
    def latency_ms(self) -> float:
        """Milliseconds since the last frame was decoded."""
        with self._lock:
            return (time.monotonic() - self._frame_time) * 1000

    def release(self) -> None:
        self._running = False
        if hasattr(self, "_thread"):
            self._thread.join(timeout=1.0)
        self.cap.release()


# ═══════════════════════════════════════════════════════════════════════════
#  ROAD SURFACE DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RoadBand:
    """One horizontal band's road-center measurement."""
    band_y: int        # y-coordinate in full frame
    left_edge: int     # leftmost road pixel x
    right_edge: int    # rightmost road pixel x
    center_x: float    # midpoint x


@dataclass
class RoadDetection:
    """Complete road detection result for one frame."""
    road_mask: np.ndarray      # binary mask (ROI-sized)
    roi_top: int               # where the ROI starts in the full frame
    bands: list[RoadBand]      # per-band road measurements
    target_x: float | None     # weighted steering target (full-frame x)
    error: float | None        # normalised error (−1 … +1)
    curvature: float           # road bend (negative = left, positive = right)
    road_coverage: float       # fraction of bands with valid road data


class RoadDetector:
    """Finds the dark road surface and computes a center-line path.

    Algorithm
    ---------
    1. Crop to the lower region of the frame (the road is close to the car).
    2. Threshold for dark, low-saturation pixels → ``road_mask``.
    3. Scan *NUM_SCAN_BANDS* horizontal strips from bottom to top.
    4. In each strip, find the road's left and right edges → center.
    5. Blend near (immediate) and far (lookahead) centers into a single
       steering target.

    The result is robust against all the distractors that fool dash
    detection: arrows, parking lines, chevrons, floor tiles, glare.
    """

    def __init__(self):
        self.gray_max = ROAD_GRAY_MAX  # mutable so +/- keys can tune it

    def detect(self, frame: np.ndarray) -> RoadDetection:
        height, width = frame.shape[:2]
        roi_top = int(height * ROI_TOP_FRACTION)
        roi = frame[roi_top:, :]
        roi_h, roi_w = roi.shape[:2]

        # ── Build the road mask ──────────────────────────────────────────
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        mask_dark    = cv2.inRange(gray, ROAD_GRAY_MIN, self.gray_max)
        mask_low_sat = (hsv[:, :, 1] < ROAD_SAT_MAX).astype(np.uint8) * 255
        road_mask    = cv2.bitwise_and(mask_dark, mask_low_sat)

        # ── Detect and subtract red curbs ────────────────────────────
        # Red curbs border the road. By removing them (plus a safety
        # margin) from the road mask, the band scanner will naturally
        # find the road stopping before the curb, keeping the car away.
        red1 = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
        red2 = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
        red_mask = cv2.bitwise_or(red1, red2)
        # Dilate the red mask to add a safety margin around curbs
        red_kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (RED_DILATE_SIZE, RED_DILATE_SIZE),
        )
        red_dilated = cv2.dilate(red_mask, red_kern)
        # Subtract curb zones from road mask
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(red_dilated))

        # Morphological cleanup: close gaps inside the road, then remove
        # small noise islands outside.
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE),
        )
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kern)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN,  kern)

        # ── Scan horizontal bands for road center ────────────────────────
        min_road_width = int(roi_w * MIN_ROAD_FRACTION)
        bands: list[RoadBand] = []

        for i in range(NUM_SCAN_BANDS):
            # i=0 → bottom of ROI, i=N−1 → near top of ROI
            frac = i / max(1, NUM_SCAN_BANDS - 1)
            band_y_roi = int(roi_h * (1.0 - frac * 0.92))
            band_y_roi = max(0, min(roi_h - 1, band_y_roi))

            # Average a small vertical strip for robustness against noise.
            half = max(2, roi_h // (NUM_SCAN_BANDS * 2))
            y1 = max(0, band_y_roi - half)
            y2 = min(roi_h, band_y_roi + half + 1)
            col_sum = np.sum(road_mask[y1:y2, :], axis=0)
            road_cols = np.where(col_sum > 0)[0]

            if len(road_cols) >= min_road_width:
                left  = int(road_cols[0])
                right = int(road_cols[-1])
                bands.append(RoadBand(
                    band_y=band_y_roi + roi_top,
                    left_edge=left,
                    right_edge=right,
                    center_x=(left + right) / 2.0,
                ))

        # ── Compute steering target ──────────────────────────────────────
        if len(bands) < 2:
            return RoadDetection(
                road_mask=road_mask,
                roi_top=roi_top,
                bands=bands,
                target_x=None,
                error=None,
                curvature=0.0,
                road_coverage=len(bands) / NUM_SCAN_BANDS,
            )

        immediate_x = bands[0].center_x          # bottom-most = current position

        look_start = max(1, int(len(bands) * 0.6))
        lookahead_x = float(np.mean([b.center_x for b in bands[look_start:]]))

        target_x  = IMMEDIATE_WEIGHT * immediate_x + LOOKAHEAD_WEIGHT * lookahead_x
        error     = (target_x - width / 2.0) / (width / 2.0)
        curvature = (bands[-1].center_x - bands[0].center_x) / (width / 2.0)

        return RoadDetection(
            road_mask=road_mask,
            roi_top=roi_top,
            bands=bands,
            target_x=target_x,
            error=error,
            curvature=curvature,
            road_coverage=len(bands) / NUM_SCAN_BANDS,
        )


# ═══════════════════════════════════════════════════════════════════════════
#  STEERING CONTROLLER
# ═══════════════════════════════════════════════════════════════════════════

class RoadFollower:
    """PD controller that steers toward the detected road center."""

    def __init__(self, controller: CarController):
        self.controller = controller
        self.armed = False
        self.status = "DISARMED"
        self._last_send = 0.0
        self._prev_error = 0.0

        print(f"Startup trim applied: drive center = {DRIVE_CENTER}")
        self.controller.send_drive(DRIVE_CENTER, THROTTLE_STOP)

    def set_armed(self, armed: bool) -> None:
        self.armed = armed
        self._prev_error = 0.0
        if not armed:
            self.controller.send_drive(DRIVE_CENTER, THROTTLE_STOP)
        self.status = "ARMED" if armed else "DISARMED"

    def update(self, det: RoadDetection, frame_width: int) -> str:
        now = time.monotonic()
        if not self.armed:
            return self.status

        if det.target_x is None or det.error is None:
            self.controller.send_drive(DRIVE_CENTER, THROTTLE_STOP)
            self.status = (
                f"ARMED — NO ROAD ({det.road_coverage:.0%} coverage) — STOPPED"
            )
            return self.status

        # PD controller
        p_term = det.error * STEERING_GAIN
        d_term = (det.error - self._prev_error) * STEERING_GAIN * D_GAIN_FACTOR
        self._prev_error = det.error

        steering = clamp(
            DRIVE_CENTER + int(p_term + d_term),
            STEERING_MIN,
            STEERING_MAX,
        )

        in_curve = (
            abs(det.error) > CURVE_ERROR_THRESH
            or abs(det.curvature) > CURVE_ERROR_THRESH
        )
        throttle = CURVE_THROTTLE if in_curve else STRAIGHT_THROTTLE

        if now - self._last_send > HEARTBEAT_SECONDS:
            self.controller.send_drive(steering, throttle)
            self._last_send = now

        n = len(det.bands)
        self.status = (
            f"ROAD [{n}/{NUM_SCAN_BANDS}] "
            f"ERR:{det.error:+.2f} CRV:{det.curvature:+.2f} "
            f"STR:{steering} THR:{throttle}"
            + (" ↻ CURVE" if in_curve else "")
        )
        return self.status


# ═══════════════════════════════════════════════════════════════════════════
#  HUD DRAWING
# ═══════════════════════════════════════════════════════════════════════════

def draw_hud(
    frame: np.ndarray,
    det: RoadDetection,
    status: str,
    cam_latency_ms: float,
    gray_max: int,
) -> np.ndarray:
    """Render a debug overlay showing the road detection and steering."""
    view = cv2.resize(frame, PREVIEW_SIZE)
    sx = PREVIEW_SIZE[0] / frame.shape[1]
    sy = PREVIEW_SIZE[1] / frame.shape[0]

    # ROI boundary
    roi_y = int(det.roi_top * sy)
    cv2.line(view, (0, roi_y), (PREVIEW_SIZE[0], roi_y), (255, 255, 0), 1)
    cv2.putText(view, "ROI", (5, roi_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

    # Green tint for detected road pixels
    overlay_h = PREVIEW_SIZE[1] - roi_y
    if overlay_h > 0 and det.road_mask is not None:
        mask_resized = cv2.resize(det.road_mask, (PREVIEW_SIZE[0], overlay_h))
        green = np.zeros((overlay_h, PREVIEW_SIZE[0], 3), dtype=np.uint8)
        green[:, :, 1] = (mask_resized * 0.35).astype(np.uint8)
        view[roi_y:, :] = cv2.add(view[roi_y:, :], green)

    # Road center points + edge lines
    pts = []
    for band in det.bands:
        cx = int(band.center_x * sx)
        cy = int(band.band_y * sy)
        lx = int(band.left_edge * sx)
        rx = int(band.right_edge * sx)
        pts.append((cx, cy))
        cv2.circle(view, (cx, cy), 4, (0, 255, 0), -1)
        cv2.line(view, (lx, cy), (rx, cy), (0, 140, 0), 1)

    # Path polyline
    if len(pts) > 1:
        for i in range(len(pts) - 1):
            cv2.line(view, pts[i], pts[i + 1], (0, 255, 255), 2)

    # Steering target
    if det.target_x is not None:
        tx = int(det.target_x * sx)
        ty = int(PREVIEW_SIZE[1] * 0.75)
        cv2.drawMarker(view, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.line(view, (PREVIEW_SIZE[0] // 2, PREVIEW_SIZE[1]), (tx, ty),
                 (0, 0, 255), 2)

    # ── Overlays ──
    # Status bar
    cv2.rectangle(view, (0, PREVIEW_SIZE[1] - 30), (PREVIEW_SIZE[0], PREVIEW_SIZE[1]),
                  (20, 20, 20), -1)
    cv2.putText(view, status[:95], (8, PREVIEW_SIZE[1] - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    # Latency
    lat_color = (0, 255, 0) if cam_latency_ms < 150 else (0, 180, 255)
    cv2.putText(view, f"Lat: {cam_latency_ms:.0f}ms",
                (PREVIEW_SIZE[0] - 130, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, lat_color, 1)

    # Current threshold
    cv2.putText(view, f"GrayMax: {gray_max} (+/- to tune)",
                (PREVIEW_SIZE[0] - 230, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    # Controls
    cv2.putText(view, "A=arm  X=stop  M=mask  Q=quit",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    return view


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("  ROAD SURFACE FOLLOWER")
    print("  Detects the dark road — not white dashes.")
    print("=" * 60)
    print()
    print("Opening camera with low-latency RTSP flags …")

    camera = LowLatencyCamera(RTSP_URL)
    if not camera.is_opened:
        print("Failed to open camera stream.")
        print("  Is the car on? Are you on its WiFi?")
        return

    print("Camera connected.")
    controller = CarController()
    detector   = RoadDetector()
    follower   = RoadFollower(controller)

    show_mask = False

    print()
    print("Controls:")
    print("  A       arm (start driving)")
    print("  X       stop")
    print("  M       toggle road mask view (for threshold tuning)")
    print("  + / -   raise / lower brightness threshold")
    print("  Q / ESC quit")
    print()

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                time.sleep(0.01)
                continue

            det    = detector.detect(frame)
            status = follower.update(det, frame.shape[1])

            if show_mask:
                # Raw mask view — shows exactly what the detector sees.
                mask_bgr = cv2.cvtColor(
                    cv2.resize(det.road_mask, PREVIEW_SIZE),
                    cv2.COLOR_GRAY2BGR,
                )
                cv2.putText(mask_bgr,
                            f"ROAD MASK  |  GrayMax={detector.gray_max}  |  M=toggle",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1)
                cv2.imshow("Road Surface Follower", mask_bgr)
            else:
                view = draw_hud(frame, det, status,
                                camera.latency_ms, detector.gray_max)
                cv2.imshow("Road Surface Follower", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("a"), ord("A")):
                follower.set_armed(True)
                print("ARMED — car will drive!")
            elif key in (ord("x"), ord("X")):
                follower.set_armed(False)
                print("Stopped.")
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
            elif key in (ord("+"), ord("=")):
                detector.gray_max = min(200, detector.gray_max + 5)
                print(f"  gray_max → {detector.gray_max}")
            elif key in (ord("-"), ord("_")):
                detector.gray_max = max(30, detector.gray_max - 5)
                print(f"  gray_max → {detector.gray_max}")

    finally:
        print("Cleaning up …")
        follower.set_armed(False)
        time.sleep(0.1)
        controller.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
