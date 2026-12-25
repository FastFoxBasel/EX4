"""Modular, shared self-driving mat-lap package for white-dash and black-dash mats.

Module map
----------
- ``beginner_car_control`` : Low-level WiFi RC car UDP/RTSP driver (``CarController``, ``clamp``).
- ``minimap``          : Standalone opaque bird's-eye ``Minimap`` with live and post-run feedback.
- ``config``           : All shared tuning constants and white/black variant thresholds.
- ``models``           : ``Dash``, ``Perception``, and ``Command`` dataclasses.
- ``geometry``         : Pure ground-plane angle and polyline math helpers.
- ``camera``           : ``GroundCamera`` pinhole model, ``prepare_frame``, ``LatestFrame``.
- ``perception_base``  : ``BaseDashFinder`` (shared detection, beam chaining, racing line, pursuit).
- ``perception_white`` : ``WhiteDashFinder`` (paint masks for curb/grass/sand + road hue).
- ``perception_black`` : ``BlackDashFinder`` (inverted-frame detection + dark margins).
- ``perception_auto``  : ``AdaptiveDashFinder`` + ``MatColorScanner`` (CIE Lab auto-colour learning).
- ``controller``       : ``LapController`` state machine (TRACK/SEEK/RECOVER/COAST/SEARCH/BACKUP).
- ``hardware``         : ``SafeSender`` heartbeat thread around ``CarController``.
- ``display``          : ``draw_view``, ``draw_ground_grid``, and ``create_minimap``.
- ``runner``           : ``DriverVariant``, main ``run()`` loop, ``latency_test()``, ``parse_args()``.
- ``drive_white``      : Runnable CLI entry point for the coloured mat (white dashes).
- ``drive_black``      : Runnable CLI entry point for the white mat (black dashes).
- ``drive_auto``       : Runnable CLI entry point with pre-drive road/dash colour detection.
"""
from .beginner_car_control import CarController
from .camera import GroundCamera, LatestFrame, PreparedFrame, prepare_frame
from .controller import LapController
from .display import create_minimap, draw_ground_grid, draw_view
from .hardware import AlreadyRunningError, SafeSender, SingleInstanceLock
from .minimap import Minimap
from .models import Command, Dash, Perception
from .perception_auto import AdaptiveDashFinder, ColorProfile, MatColorScanner, ScanResult
from .perception_base import BaseDashFinder
from .perception_black import BlackDashFinder
from .perception_white import WhiteDashFinder
from .runner import DriverVariant, latency_test, main, parse_args, run

__all__ = [
    "AdaptiveDashFinder",
    "AlreadyRunningError",
    "BaseDashFinder",
    "BlackDashFinder",
    "CarController",
    "ColorProfile",
    "Command",
    "Dash",
    "DriverVariant",
    "GroundCamera",
    "LapController",
    "LatestFrame",
    "MatColorScanner",
    "Minimap",
    "Perception",
    "PreparedFrame",
    "SafeSender",
    "ScanResult",
    "SingleInstanceLock",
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
