"""Black-dash perception specialization (white mat with black centre dashes)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import (
    BORDER_MIN_AREA_FRAC,
    BORDER_MIN_H_FRAC,
    BORDER_MIN_W_FRAC,
    BORDER_SOFT_MARGIN,
    DARK_HI_MARGIN,
    DARK_LO_MARGIN,
    GAP_ABS_MARGIN,
    ROAD_V_MARGIN,
    ROAD_V_MAX,
    WHITE_SATURATION_MAX,
)
from .perception_base import BaseDashFinder


class BlackDashFinder(BaseDashFinder):
    """Detects black centre dashes on a white road by inverting the detection frame."""

    gap_abs_margin: float = GAP_ABS_MARGIN

    def __init__(self) -> None:
        super().__init__()
        self._border_mask: np.ndarray | None = None

    def _prepare_detection_image(self, work: np.ndarray) -> np.ndarray:
        """Invert the frame so black dashes become bright marks on a dark road."""
        return cv2.bitwise_not(work)

    def _update_paint_masks(self, hsv: np.ndarray) -> None:
        """Detect continuous solid black lane border lines so faint gaps never become fake dashes."""
        super()._update_paint_masks(hsv)
        road = float(self.road_v or 0.0)
        lo_thr, _ = self._candidate_thresholds(road)
        soft_thr = min(lo_thr - 4.0, max(road + BORDER_SOFT_MARGIN, 0.72 * lo_thr))
        soft_thr = max(soft_thr, road + 20.0)

        soft = ((hsv[..., 2] > soft_thr) & (hsv[..., 1] < WHITE_SATURATION_MAX)).astype(np.uint8)
        closed = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        h, w = closed.shape[:2]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        border = np.zeros((h, w), dtype=np.uint8)
        found = False
        min_w = BORDER_MIN_W_FRAC * w
        min_h = BORDER_MIN_H_FRAC * h
        min_area = BORDER_MIN_AREA_FRAC * w * h
        for k in range(1, count):
            _, _, bw, bh, area = (int(v) for v in stats[k])
            if bw > min_w or bh > min_h or area > min_area:
                border[labels == k] = 1
                found = True
        if found:
            self._border_mask = cv2.dilate(border, np.ones((3, 3), np.uint8))
        else:
            self._border_mask = None

    def _touching_paint(self, blob: np.ndarray, x0: int, y0: int) -> str | None:
        """Reject fragments that belong to or touch a continuous solid black border line."""
        if self._border_mask is None:
            return None
        roi = self._border_mask[y0 : y0 + blob.shape[0], x0 : x0 + blob.shape[1]]
        if np.any(roi[blob]):
            return "border"
        return None

    def _candidate_thresholds(self, road_v: float) -> tuple[float, float]:
        """Use both relative ratios and additive dark margins on the inverted image."""
        return (
            max(115.0, 1.40 * road_v, road_v + DARK_LO_MARGIN),
            max(160.0, 1.80 * road_v, road_v + DARK_HI_MARGIN),
        )

    def _road_fraction(self, X, Z) -> float | None:
        """Share of ground points (X, Z) that look like white road (no hue check)."""
        px = self._sample(X, Z)
        if len(px) == 0:
            return None
        road = max(float(self.road_v or 0.0), 20.0)
        good = px[:, 2] < max(ROAD_V_MAX * road, road + ROAD_V_MARGIN)
        return float(good.mean())
