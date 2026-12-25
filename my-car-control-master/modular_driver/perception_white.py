"""White-dash perception specialization (coloured toy mat with curbs, grass, and sand)."""
from __future__ import annotations

import cv2
import numpy as np

from .camera import GroundCamera
from .config import (
    CURB_TOUCH_PX,
    GREEN_HUE_HIGH,
    GREEN_HUE_LOW,
    GREEN_SAT_MIN,
    GREEN_VAL_MIN,
    RED_HUE_HIGH,
    RED_HUE_LOW,
    RED_MIN_AREA,
    RED_SAT_MIN,
    RED_VAL_MIN,
    ROAD_HUE_TOL,
    ROAD_V_MAX,
    SAND_HUE_HIGH,
    SAND_HUE_LOW,
    SAND_SAT_MIN,
    SAND_VAL_MIN,
    WHITE_GAP_ABS_MARGIN,
)
from .perception_base import BaseDashFinder


class WhiteDashFinder(BaseDashFinder):
    """Detects white centre dashes on a coloured mat while rejecting paint-touching marks."""

    gap_abs_margin: float = WHITE_GAP_ABS_MARGIN

    def _update_paint_masks(self, hsv: np.ndarray) -> None:
        """Find red (curb), green (grass), and mustard (sand) paint patches."""
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        raw = {
            "curb": ((h <= RED_HUE_LOW) | (h >= RED_HUE_HIGH)) & (s >= RED_SAT_MIN) & (v >= RED_VAL_MIN),
            "grass": (h >= GREEN_HUE_LOW) & (h <= GREEN_HUE_HIGH) & (s >= GREEN_SAT_MIN) & (v >= GREEN_VAL_MIN),
            "sand": (h >= SAND_HUE_LOW) & (h <= SAND_HUE_HIGH) & (s >= SAND_SAT_MIN) & (v >= SAND_VAL_MIN),
        }
        k = 2 * CURB_TOUCH_PX + 1
        self._paint_masks, self._paint_touch = {}, {}
        block = np.zeros(hsv.shape[:2], np.uint8)
        for name, m in raw.items():
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(count, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= RED_MIN_AREA
            mask = keep[labels].astype(np.uint8)
            self._paint_masks[name] = mask * 255
            self._paint_touch[name] = cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0
            block |= mask
        # Seal narrow gaps between adjacent rumble blocks / alternating curb stripes
        # for path reachability without expanding the tight blob-touching masks above.
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(block, cv2.MORPH_CLOSE, close_k)
        self._paint_block = cv2.dilate(closed, np.ones((3, 3), np.uint8)) > 0

    def _touching_paint(self, blob: np.ndarray, x0: int, y0: int) -> str | None:
        """Return 'curb' / 'grass' / 'sand' if `blob` touches that paint, else None."""
        h, w = blob.shape
        for name, touch in self._paint_touch.items():
            if np.any(touch[y0:y0 + h, x0:x0 + w] & blob):
                return name
        return None

    def _update_road_model(self, hsv: np.ndarray, cam: GroundCamera) -> None:
        """Learn both road brightness and road hue from the bottom of the frame."""
        super()._update_road_model(hsv, cam)
        row = max(0, int(cam.full_height * 0.72 - cam.crop_top))
        lower = hsv[row::2, ::2].reshape(-1, 3)
        v = lower[:, 2].astype(np.float32)
        sel = (v > 0.7 * self.road_v) & (v < 1.2 * self.road_v) & (lower[:, 1] > 50)
        if int(sel.sum()) > 50:
            hue = float(np.median(lower[sel, 0]))
            self.road_h = hue if self.road_h is None else 0.8 * self.road_h + 0.2 * hue

    def _road_fraction(self, X, Z) -> float | None:
        """Share of ground points (X, Z) that match road brightness and learned hue."""
        px = self._sample(X, Z)
        if len(px) == 0:
            return None
        good = px[:, 2] < ROAD_V_MAX * max(float(self.road_v or 0.0), 20.0)
        if self.road_h is not None:
            dh = np.abs(px[:, 0] - self.road_h)
            dh = np.minimum(dh, 180 - dh)
            good &= ~((px[:, 1] > 70) & (dh > ROAD_HUE_TOL))
        return float(good.mean())
