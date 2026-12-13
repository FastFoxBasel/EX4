"""White-mat lap driver: follows black centre dashes using inverted-frame detection.

Run directly::

    python modular_driver/drive_black.py
    python modular_driver/drive_black.py --gpu
    python modular_driver/drive_black.py --video video/20260629103348.mp4

Or as a module::

    python -m modular_driver.drive_black
"""
from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver.perception_black import BlackDashFinder
from modular_driver.runner import DriverVariant, main

BLACK_VARIANT = DriverVariant(
    finder_factory=BlackDashFinder,
    window_name="Mat lap drive (black dashes)",
    minimap_window_name="Minimap - Black Dashes",
    mode_label="Black Dashes",
    show_paint_feedback=False,
    cli_description="Follow the white mat black centre dashes.",
)


if __name__ == "__main__":
    main(BLACK_VARIANT)
