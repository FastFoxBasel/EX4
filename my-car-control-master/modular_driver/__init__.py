"""Modular, shared self-driving mat-lap package for white-dash and black-dash mats.

Module map
----------
- ``config``           : All shared tuning constants and white/black variant thresholds.
- ``models``           : ``Dash``, ``Perception``, and ``Command`` dataclasses.
- ``geometry``         : Pure ground-plane angle and polyline math helpers.
- ``camera``           : ``GroundCamera`` pinhole model, ``prepare_frame``, ``LatestFrame``.
- ``perception_base``  : ``BaseDashFinder`` (shared detection, beam chaining, racing line, pursuit).
- ``perception_white`` : ``WhiteDashFinder`` (paint masks for curb/grass/sand + road hue).
- ``perception_black`` : ``BlackDashFinder`` (inverted-frame detection + dark margins).
- ``controller``       : ``LapController`` state machine (TRACK/SEEK/RECOVER/COAST/SEARCH/BACKUP).
- ``hardware``         : ``SafeSender`` heartbeat thread around ``CarController``.
- ``display``          : ``draw_view``, ``draw_ground_grid``, and ``create_minimap``.
- ``runner``           : ``DriverVariant``, main ``run()`` loop, ``latency_test()``, ``parse_args()``.
- ``drive_white``      : Runnable CLI entry point for the coloured mat (white dashes).
- ``drive_black``      : Runnable CLI entry point for the white mat (black dashes).
"""
from .camera import GroundCamera, LatestFrame, PreparedFrame, prepare_frame
from .controller import LapController
from .display import create_minimap, draw_ground_grid, draw_view
from .hardware import SafeSender
from .models import Command, Dash, Perception
from .perception_base import BaseDashFinder
from .perception_black import BlackDashFinder
from .perception_white import WhiteDashFinder
from .runner import DriverVariant, latency_test, main, parse_args, run

__all__ = [
    "BaseDashFinder",
    "BlackDashFinder",
    "Command",
    "Dash",
    "DriverVariant",
    "GroundCamera",
    "LapController",
    "LatestFrame",
    "Perception",
    "PreparedFrame",
    "SafeSender",
    "WhiteDashFinder",
    "create_minimap",
    "draw_ground_grid",
    "draw_view",
    "latency_test",
    "main",
    "parse_args",
    "prepare_frame",
    "run",
]
