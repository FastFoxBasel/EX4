"""Pure ground-plane geometry helpers used by dash chaining and path pursuit."""
from __future__ import annotations

import math

import numpy as np


def signed_angle(ax: float, az: float, bx: float, bz: float) -> float:
    """Angle from direction a to direction b in the ground plane (+ = to the right)."""
    dot = ax * bx + az * bz
    cross = bx * az - bz * ax
    return math.atan2(cross, dot)


def offset_polyline(poly: np.ndarray, off: float) -> np.ndarray:
    """Return the curve parallel to `poly`, shifted `off` to its right (negative = left)."""
    seg = np.diff(poly, axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    tang = np.empty_like(poly)
    tang[0], tang[-1] = seg[0], seg[-1]
    if len(poly) > 2:
        tang[1:-1] = seg[:-1] + seg[1:]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    right = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    return poly + off * right


def nearest_arclength(poly: np.ndarray) -> float:
    """Arc length along `poly` of the point nearest the car (the origin)."""
    best_d, best_s, s_acc = float("inf"), 0.0, 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        seg = float(np.hypot(*ab))
        t = float(np.clip(-(a @ ab) / max(seg * seg, 1e-9), 0.0, 1.0))
        d = float(np.hypot(*(a + ab * t)))
        if d < best_d:
            best_d, best_s = d, s_acc + t * seg
        s_acc += seg
    return best_s


def point_along(poly: np.ndarray, s: float) -> tuple[float, float]:
    """Point at arc length `s` along `poly` (clamped to its ends)."""
    for a, b in zip(poly[:-1], poly[1:]):
        seg = float(np.hypot(*(b - a)))
        if s <= seg:
            p = a + (b - a) * (max(s, 0.0) / max(seg, 1e-9))
            return float(p[0]), float(p[1])
        s -= seg
    return float(poly[-1][0]), float(poly[-1][1])


def dist_to_polyline(px: float, pz: float, poly: np.ndarray | None) -> float:
    """Minimum Euclidean distance from (px, pz) to `poly`."""
    if poly is None or len(poly) == 0:
        return 0.0
    if len(poly) == 1:
        return float(math.hypot(px - poly[0, 0], pz - poly[0, 1]))
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ap = np.array([px, pz]) - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
    t = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return float(np.sqrt(((closest - np.array([px, pz])) ** 2).sum(axis=1)).min())
