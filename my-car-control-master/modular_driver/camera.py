"""Camera projection model, frame cropping/resizing, and low-latency RTSP reader."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import accel
from .config import (
    CROP_BELOW_HORIZON,
    CROP_MARGIN_PX,
    CROP_TOP_FRACTION,
    FOCAL_FRACTION,
    HORIZON_FRACTION,
    HORIZON_MIN,
    HORIZON_STEP,
    MAX_RANGE,
    STREAM_DECODE_THREADS,
    STREAM_OPTIONS,
    WORK_WIDTH,
)


class GroundCamera:
    """Flat-ground pinhole model.  Units are 'camera heights'.

    X is sideways (right positive), Z is forward.
    """

    def __init__(
        self,
        width: int,
        height: int,
        horizon: float = HORIZON_FRACTION,
        full_height: float | None = None,
        crop_top: float = 0.0,
    ) -> None:
        self.width = width
        self.height = height
        self.full_height = float(full_height if full_height is not None else height)
        self.crop_top = float(crop_top)
        self.cx = width / 2.0
        self.f = FOCAL_FRACTION * width
        self.set_horizon(horizon)

    def set_horizon(self, fraction: float) -> None:
        self.horizon = fraction
        self.y_h = fraction * self.full_height - self.crop_top
        self.y_min = self.y_h + self.f / MAX_RANGE

    def inside(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        return (x >= 0) & (x <= self.width - 1) & (y >= max(0.0, self.y_min)) & (y <= self.height - 1)

    def to_ground(self, x, y):
        dy = np.maximum(np.asarray(y, dtype=np.float64) - self.y_h, 1.0)
        return (np.asarray(x, dtype=np.float64) - self.cx) / dy, self.f / dy

    def to_image(self, X, Z):
        dy = self.f / np.maximum(np.asarray(Z, dtype=np.float64), 1e-3)
        return self.cx + np.asarray(X, dtype=np.float64) * dy, self.y_h + dy


@dataclass
class PreparedFrame:
    """Cropped and shrunk frame band handed to the dash detector."""

    work: np.ndarray            # cropped, shrunk band the detector works on
    full_height: float          # height of the whole frame, in work pixels
    crop_top: float             # first kept row of the whole frame, in work pixels


def crop_top_fraction(
    width: int, height: int, extra_top_fraction: float = 0.0
) -> float:
    """First image row (fraction of the height) the detector can ever use."""
    if CROP_TOP_FRACTION is not None:
        base = float(CROP_TOP_FRACTION)
    else:
        work_h = height * WORK_WIDTH / float(width)
        crop_horizon = max(HORIZON_MIN, HORIZON_FRACTION - HORIZON_STEP)
        y_min_frac = (
            crop_horizon * work_h + FOCAL_FRACTION * WORK_WIDTH / MAX_RANGE - CROP_MARGIN_PX
        ) / work_h
        base = min(HORIZON_FRACTION + CROP_BELOW_HORIZON, y_min_frac)
    return float(np.clip(base - extra_top_fraction, 0.0, 0.95))


def prepare_frame(
    frame: np.ndarray, extra_top_fraction: float = 0.0
) -> PreparedFrame:
    """Crop to the usable band and shrink to WORK_WIDTH."""
    h0, w0 = frame.shape[:2]
    scale = WORK_WIDTH / float(w0)
    top = int(round(h0 * crop_top_fraction(w0, h0, extra_top_fraction=extra_top_fraction)))
    work = cv2.resize(
        accel.to_device(frame[top:]),   # GPU (OpenCL) in --gpu mode, else plain numpy
        (WORK_WIDTH, int(round((h0 - top) * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return PreparedFrame(accel.to_host(work), h0 * scale, top * scale)


class LatestFrame:
    """Background camera thread that always exposes only the freshest decoded frame."""

    def __init__(self, source, prepare=None) -> None:
        self.prepare = prepare
        if isinstance(source, str) and source.startswith("rtsp"):
            if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
                print("Stream options from the environment:", os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"])
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = STREAM_OPTIONS
            self.cap = cv2.VideoCapture(
                source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, STREAM_DECODE_THREADS]
            )
            print(
                f"Stream: decoder threads {self.cap.get(cv2.CAP_PROP_N_THREADS):.0f}, "
                f"options {os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']}"
            )
        else:
            self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self._running = True
        self.ended = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)

    def start(self) -> bool:
        if not self.cap.isOpened():
            return False
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            stamp = time.monotonic()
            if self.prepare is not None:
                frame = self.prepare(frame)
            with self._lock:
                self._frame, self._stamp, self._seq = frame, stamp, self._seq + 1

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None
            return self._frame, self._stamp, self._seq

    def release(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()
