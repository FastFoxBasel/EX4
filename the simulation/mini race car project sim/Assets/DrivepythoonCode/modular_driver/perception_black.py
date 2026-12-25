"""Black-dash perception specialization (white mat with black centre dashes)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import (
    DARK_HI_MARGIN,
    DARK_LO_MARGIN,
    GAP_ABS_MARGIN,
    ROAD_V_MARGIN,
    ROAD_V_MAX,
)
from .perception_base import BaseDashFinder


class BlackDashFinder(BaseDashFinder):
    """Detects black centre dashes on a white road by inverting the detection frame."""

    gap_abs_margin: float = GAP_ABS_MARGIN

    def _prepare_detection_image(self, work: np.ndarray) -> np.ndarray:
        """Invert the frame so black dashes become bright marks on a dark road."""
        return cv2.bitwise_not(work)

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
