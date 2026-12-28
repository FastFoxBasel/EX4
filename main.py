"""Main entry point for the EX4 autonomous RC car driver.

Forwards all CLI arguments directly to ``my-car-control-master/modular_driver/drive_auto.py``
(the auto-colour mat lap driver that scans road and dash colours ahead, then waits
for you to press ``A`` to start driving).

Usage::

    python main.py
    python main.py --gpu
    python main.py --video race-videos/race_01_sim_white_lap/original.mp4
"""
from __future__ import annotations

import os
import sys

_PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my-car-control-master")
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from modular_driver.drive_auto import AUTO_VARIANT  # noqa: E402
from modular_driver.runner import main  # noqa: E402


if __name__ == "__main__":
    main(AUTO_VARIANT)
