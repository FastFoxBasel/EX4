"""Far-range auto-colour mat lap driver: detects curves earlier and turns in sooner.

Copy of ``drive_auto.py`` wired to ``FarAdaptiveDashFinder``. Keeps
``drive_auto.py`` completely unchanged.

Run directly::

    python modular_driver/drive_auto_far.py
    python modular_driver/drive_auto_far.py --gpu
    python modular_driver/drive_auto_far.py --video video/20260629103348.mp4

Or as a module::

    python -m modular_driver.drive_auto_far
"""
from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver.perception_auto_far import FarAdaptiveDashFinder
from modular_driver.runner import DriverVariant, main

AUTO_FAR_VARIANT = DriverVariant(
    finder_factory=FarAdaptiveDashFinder,
    window_name="Mat lap drive (auto-color, far lookahead)",
    minimap_window_name="Minimap - Auto Color (Far)",
    mode_label="Auto Far: Scanning...",
    show_paint_feedback=False,
    cli_description="Auto-detect mat road & dash colours with extended lookahead for early curve turn-in.",
    auto_color=True,
    default_gain=200.0,
    default_turn_boost=4.0,
    default_speed_shift=2,
    default_trim=0,
    default_line_mode="off",
    default_backup_enabled=True,
    default_backup_speed=3,
    default_steady_speed=False,
    default_flex_dashes=False,
    extra_top_view=0.07,  # +7% more video feed at the top to keep far dashes in frame
    live_tuning=True,     # live settings drawer on the right ([E] to toggle)
)


if __name__ == "__main__":
    main(AUTO_FAR_VARIANT)
