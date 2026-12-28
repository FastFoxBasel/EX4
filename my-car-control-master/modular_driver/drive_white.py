"""Coloured-mat lap driver: follows white centre dashes while avoiding painted curbs/grass/sand.

Run directly::

    python modular_driver/drive_white.py
    python modular_driver/drive_white.py --gpu
    python modular_driver/drive_white.py --video ../race-videos/race_01_sim_white_lap/original.mp4

Or as a module::

    python -m modular_driver.drive_white
"""
from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver.config import GAIN_MAX
from modular_driver.perception_white import WhiteDashFinder
from modular_driver.runner import DriverVariant, main

WHITE_VARIANT = DriverVariant(
    finder_factory=WhiteDashFinder,
    window_name="Mat lap drive",
    minimap_window_name="Minimap - White Dashes",
    mode_label="White Dashes",
    show_paint_feedback=True,
    cli_description="Follow the coloured toy-mat white centre dashes.",
    default_gain=0.21 * GAIN_MAX,
    default_turn_boost=6.0,
    default_speed_shift=6,
    default_line_mode="off",
    default_steady_speed=True,
)


if __name__ == "__main__":
    main(WHITE_VARIANT)
