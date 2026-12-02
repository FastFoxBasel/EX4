"""Modular entry point for the WHITE-DASH toy-mat driver.

Run either as:
    python modular_driver/drive_white.py [options]
or:
    python -m modular_driver.drive_white [options]
"""
from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver.perception_white import WhiteDashFinder
from modular_driver.runner import DriverVariant, main

WHITE_VARIANT = DriverVariant(
    finder_factory=WhiteDashFinder,
    window_name="Mat Lap Drive - CLICK HERE",
    minimap_window_name="Mat Lap Drive - Minimap (White Dashes)",
    mode_label="White Dashes",
    show_paint_feedback=True,
    cli_description="Follow the toy-mat white centre dashes.",
)


if __name__ == "__main__":
    main(WHITE_VARIANT)
