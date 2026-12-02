"""Optional GPU acceleration through OpenCV's OpenCL backend (works on AMD / Intel / NVIDIA).

Everything that can run on the GPU goes through the three helpers below, so the
rest of the driver stays identical for CPU and GPU runs:

    to_device(img)  -> numpy array on CPU mode, cv2.UMat (GPU memory) on GPU mode
    to_host(img)    -> always a numpy array (UMat.get() on GPU mode)
    enabled()       -> True when GPU mode is active

Only the per-frame image preprocessing (resize, invert, blur, BGR->HSV) runs on
the GPU.  Blob labelling and the per-dash checks have no OpenCL version and stay
on the CPU, so the results are the same in both modes.
"""
from __future__ import annotations

import cv2
import numpy as np

_ENABLED = False


def enable_gpu() -> str | None:
    """Switch to GPU mode.  Returns the device name, or None if OpenCL is unavailable."""
    global _ENABLED
    if not cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(False)
        _ENABLED = False
        return None
    cv2.ocl.setUseOpenCL(True)
    _ENABLED = cv2.ocl.useOpenCL()
    return cv2.ocl.Device.getDefault().name() if _ENABLED else None


def disable_gpu() -> None:
    global _ENABLED
    cv2.ocl.setUseOpenCL(False)
    _ENABLED = False


def enabled() -> bool:
    return _ENABLED


def to_device(img: np.ndarray):
    """Upload to GPU memory in GPU mode; no-op on CPU."""
    if not _ENABLED:
        return img
    return cv2.UMat(np.ascontiguousarray(img))


def to_host(img) -> np.ndarray:
    """Download to a numpy array (no-op if it already is one)."""
    return img.get() if isinstance(img, cv2.UMat) else img
