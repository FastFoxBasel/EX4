"""Shared data models passed between perception, control, display, and minimap."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .config import CENTER, THROTTLE_STOP

if TYPE_CHECKING:
    from .camera import GroundCamera


@dataclass
class Dash:
    """Single detected centre-line dash in image and flat-ground coordinates."""

    x: float                 # image position (work resolution)
    y: float
    w: int
    h: int
    area: int
    X: float                 # ground position (right positive)
    Z: float                 # ground position (forward positive)
    ux: float                # unit vector along the dash, ground plane
    uz: float
    elong: float             # length / width in the ground plane (0 = unknown)
    contrast: float
    clipped: bool
    bottom: bool = False
    oriented: bool = False   # True when the dash axis (ux, uz) is trustworthy
    length: float = 0.0      # ground length (camera heights), 0 = unknown
    reachable: bool = True   # False = only reachable across curb / grass / sand


@dataclass
class Perception:
    """Complete per-frame output produced by a DashFinder."""

    work: np.ndarray                       # shrunken BGR frame (for drawing)
    dashes: list[Dash]                     # every accepted dash
    chain: list[Dash]                      # dashes forming the selected path
    path: np.ndarray                       # (N, 2) ground polyline X, Z
    target: tuple[float, float] | None     # pure-pursuit target, ground plane
    curvature: float                       # pure-pursuit curvature (+ = right)
    turn_ahead: float                      # heading change along the chain, rad (+ = right)
    contrast: float
    road_v: float
    white_mask: np.ndarray | None = None
    proc_ms: float = 0.0
    cam: GroundCamera | None = None
    paint_masks: dict | None = None        # {'curb'|'grass'|'sand': mask 0/255}
    rejects: list = field(default_factory=list)   # (x, y, reason) of dropped blobs
    hug_offset: float = 0.0                # path shift beside the dashes (+ = right)
    hug_phase: str = ""                    # racing line: 'out' / 'wait' / 'in' / ''
    path_blocked: bool = False             # curve to target crosses off-road paint
    lead: float = 0.0                      # sideways direction where path leads (+1 R .. -1 L)

    @property
    def n_chain(self) -> int:
        return len(self.chain)


@dataclass
class Command:
    """Control output sent to SafeSender and rendered on the HUD / minimap."""

    steering: int = CENTER
    throttle: int = THROTTLE_STOP
    state: str = "DISARMED"
    detail: str = ""
