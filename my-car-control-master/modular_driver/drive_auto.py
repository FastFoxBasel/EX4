"""Auto-colour mat lap driver: scans road & dash colours ahead, then waits for 'A'.

Run directly::

    python modular_driver/drive_auto.py
    python modular_driver/drive_auto.py --gpu
    python modular_driver/drive_auto.py --video video/20260629103348.mp4

Or as a module::

    python -m modular_driver.drive_auto

Before arming, the driver scans the path in front of the car in CIE Lab colour
space, learns the road colour and neutral dash polarity/colour (e.g. black
dashes on reddish ground, white dashes on black ground, black dashes on white
ground, white dashes on coloured ground), locks automatically once a stable
dash chain is confirmed, and waits for you to press 'A' to start driving
(or 'D' while disarmed to re-scan).
"""
from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modular_driver.perception_auto import AdaptiveDashFinder
from modular_driver.runner import DriverVariant, main

AUTO_VARIANT = DriverVariant(
    finder_factory=AdaptiveDashFinder,
    window_name="Mat lap drive (auto-color)",
    minimap_window_name="Minimap - Auto Color",
    mode_label="Auto: Scanning...",
    show_paint_feedback=False,
    cli_description="Auto-detect mat road & dash colours, then follow the centre dashes.",
    auto_color=True,
    default_gain=224.0,
    default_turn_boost=4.0,
    default_speed_shift=4,
    default_trim=0,
    default_line_mode="off",
    default_backup_enabled=True,
    default_backup_speed=3,
    default_steady_speed=True,
    default_flex_dashes=False,
    extra_top_view=0.00,  # +3% more video feed at the top (0.0 = default crop, e.g. 0.10 = +10%)
)


if __name__ == "__main__":
    main(AUTO_VARIANT)
