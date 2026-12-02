"""Optional CUDA acceleration for the drivers' per-frame color preprocessing."""
from __future__ import annotations

import cv2
import numpy as np


class CudaImageOps:
    """Run color conversion and blur on OpenCV CUDA when a usable device exists."""

    def __init__(self, device: str = "auto") -> None:
        self.device = "cpu"
        self.reason: str | None = None
        self._blur = None

        if device == "cpu":
            self.reason = "CPU selected"
            return

        cuda = getattr(cv2, "cuda", None)
        required = ("getCudaEnabledDeviceCount", "setDevice", "cvtColor",
                    "createBoxFilter", "bitwise_not")
        if cuda is None or not all(hasattr(cuda, name) for name in required) or not hasattr(cv2, "cuda_GpuMat"):
            self._unavailable(device, "OpenCV was built without the required CUDA operations")
            return

        try:
            count = cuda.getCudaEnabledDeviceCount()
            if count < 1:
                self._unavailable(device, "OpenCV found no CUDA-enabled GPU")
                return
            cuda.setDevice(0)
            self._blur = cuda.createBoxFilter(cv2.CV_8UC3, cv2.CV_8UC3, (3, 3))
        except cv2.error as exc:
            self._unavailable(device, f"OpenCV CUDA initialization failed: {exc}")
            return

        self.device = "cuda"

    def _unavailable(self, requested: str, reason: str) -> None:
        if requested == "cuda":
            raise RuntimeError(f"CUDA was requested but is unavailable: {reason}")
        self.reason = reason

    def to_hsv(self, frame: np.ndarray, invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return HSV and blurred HSV arrays, downloading them for CPU detection."""
        if self.device != "cuda":
            raise RuntimeError("CUDA preprocessing requested while the CPU backend is active")

        gpu_frame = cv2.cuda_GpuMat()
        gpu_frame.upload(frame)
        if invert:
            gpu_frame = cv2.cuda.bitwise_not(gpu_frame)

        hsv = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2HSV)
        blurred = self._blur.apply(gpu_frame)
        blurred_hsv = cv2.cuda.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        return hsv.download(), blurred_hsv.download()
