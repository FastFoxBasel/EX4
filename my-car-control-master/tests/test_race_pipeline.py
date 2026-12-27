"""Automated verification suite for the autonomous RC car race pipeline.

Layers covered:
1. Unit tests (Layer 1):
   - 16-byte UDP packet format, clamping, and XOR checksum (`beginner_car_control`)
   - `GroundCamera` pinhole projection round-trip & `prepare_frame` geometry
   - Ground-plane geometry helpers (`signed_angle`, `offset_polyline`, etc.)
   - `LapController` safety invariants (DISARMED, NO FRAME stall stop, TRACK)
   - `SingleInstanceLock` mutual exclusion & `SafeSender` stale-command failsafe
2. Integration tests (Layer 3):
   - Triplet race recording via `tools/race_recorder.py` (`original.mp4`,
     `overlay.mp4`, `commands.csv` schema, exact frame-count & FPS parity,
     and 0..255 command byte bounds)
3. Closed-loop simulation tests (Layer 4):
   - Headless Play-Mat FPV simulator via `tools/sim_mat_env.py` (stability,
     `% TRACK`, and triplet recording integrity)
4. Race directory audit (`--check-races <dir>`):
   - Validates every `race_*` triplet directory under `<dir>`.

Usage::

    python my-car-control-master/tests/test_race_pipeline.py
    python my-car-control-master/tests/test_race_pipeline.py --check-races races
    python my-car-control-master/tests/test_race_pipeline.py --strict --check-races races
"""
from __future__ import annotations

import argparse
import csv
import inspect
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

THIS_FILE = Path(__file__).resolve()
TESTS_DIR = THIS_FILE.parent
PROJECT_ROOT = TESTS_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent
TOOLS_DIR = PROJECT_ROOT / "tools"

for _p in (str(PROJECT_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modular_driver.beginner_car_control import (
    BASE_PACKET,
    CAR_IP,
    CENTER,
    CHECKSUM_BYTE_OFFSET,
    CHECKSUM_INPUT_OFFSETS,
    CONTROL_PORT,
    STEERING_BYTE_OFFSET,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_BACKWARD,
    THROTTLE_BYTE_OFFSET,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
    CarController,
    build_packet,
    clamp,
)
from modular_driver.camera import GroundCamera, prepare_frame
from modular_driver.config import COMMAND_STALE_SECONDS, WORK_WIDTH
from modular_driver.controller import LapController
from modular_driver.geometry import (
    dist_to_polyline,
    nearest_arclength,
    offset_polyline,
    point_along,
    signed_angle,
)
from modular_driver.hardware import AlreadyRunningError, SafeSender, SingleInstanceLock
from modular_driver.models import Dash, Perception


# ---------------------------------------------------------------------------
# Layer 1: Unit tests
# ---------------------------------------------------------------------------

class _FakeUdpSocket:
    """In-memory UDP socket double for offline CarController verification."""

    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False

    def sendto(self, data: bytes | bytearray, addr: tuple[str, int]) -> int:
        self.sent.append((bytes(data), addr))
        return len(data)

    def close(self) -> None:
        self.closed = True


def test_udp_packet_and_checksum() -> None:
    """Verify 16-byte UDP packet layout, clamping, XOR checksum, and CarController."""
    orig_base = bytes(BASE_PACKET)
    assert len(BASE_PACKET) == 16, f"expected 16-byte BASE_PACKET, got {len(BASE_PACKET)}"
    assert BASE_PACKET[0:3] == bytearray([0xCA, 0x47, 0xD5]), "unexpected packet header"
    assert BASE_PACKET[15] == 0x99, f"unexpected trailer byte: 0x{BASE_PACKET[15]:02X}"

    test_cases = [
        (CENTER, THROTTLE_STOP, CENTER, THROTTLE_STOP),
        (STEERING_MIN, THROTTLE_BACKWARD, STEERING_MIN, THROTTLE_BACKWARD),
        (STEERING_MAX, THROTTLE_FORWARD, STEERING_MAX, THROTTLE_FORWARD),
        (0, 0, 0, 0),
        (255, 255, 255, 255),
        (-42, 999, 0, 255),
        (300, -1, 255, 0),
    ]
    for raw_steer, raw_thr, exp_steer, exp_thr in test_cases:
        pkt = build_packet(raw_steer, raw_thr)
        assert isinstance(pkt, bytearray) and len(pkt) == 16
        assert pkt[STEERING_BYTE_OFFSET] == exp_steer, f"steer mismatch: {pkt[STEERING_BYTE_OFFSET]} != {exp_steer}"
        assert pkt[THROTTLE_BYTE_OFFSET] == exp_thr, f"throttle mismatch: {pkt[THROTTLE_BYTE_OFFSET]} != {exp_thr}"
        expected_xor = 0
        for idx in CHECKSUM_INPUT_OFFSETS:
            expected_xor ^= pkt[idx]
        assert pkt[CHECKSUM_BYTE_OFFSET] == expected_xor, (
            f"XOR checksum mismatch: got 0x{pkt[CHECKSUM_BYTE_OFFSET]:02X}, expected 0x{expected_xor:02X}"
        )
        assert pkt[0:3] == bytearray([0xCA, 0x47, 0xD5]) and pkt[15] == 0x99

    # BASE_PACKET must remain unmutated
    assert bytes(BASE_PACKET) == orig_base, "build_packet mutated global BASE_PACKET"
    assert clamp(-5, 0, 255) == 0 and clamp(300, 0, 255) == 255 and clamp(128, 0, 255) == 128

    # CarController socket integration & closed-state guard
    fake_sock = _FakeUdpSocket()
    car = CarController(sock=fake_sock)  # type: ignore[arg-type]
    car.send_drive(CENTER + 10, THROTTLE_STOP + 12)
    assert len(fake_sock.sent) == 1
    payload, dest = fake_sock.sent[0]
    assert dest == (CAR_IP, CONTROL_PORT), f"unexpected destination {dest}"
    assert len(payload) == 16
    assert payload[STEERING_BYTE_OFFSET] == CENTER + 10
    assert payload[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP + 12
    assert payload[CHECKSUM_BYTE_OFFSET] == (payload[9] ^ payload[10] ^ payload[11])

    car.close()
    assert fake_sock.closed
    try:
        car.send_drive(CENTER, THROTTLE_STOP)
        raise AssertionError("CarController.send_drive should raise RuntimeError after close()")
    except RuntimeError:
        pass

    print("[PASS] udp_packet_and_checksum")


def test_ground_camera_round_trip() -> None:
    """Verify GroundCamera to_image <-> to_ground round-trip accuracy and prepare_frame."""
    cameras = [
        ("full_720p", GroundCamera(1280, 720, horizon=0.57)),
        ("cropped_work", GroundCamera(424, 92, horizon=0.57, full_height=238.5, crop_top=146.5)),
    ]
    max_err = 0.0
    for name, cam in cameras:
        for X in (-2.0, -0.75, 0.0, 0.75, 2.0):
            for Z in (1.5, 2.5, 4.0, 6.5):
                x, y = cam.to_image(X, Z)
                X2, Z2 = cam.to_ground(x, y)
                err = max(abs(float(X2) - X), abs(float(Z2) - Z))
                max_err = max(max_err, err)
                assert err < 1e-6, f"{name} round-trip error {err} at ({X}, {Z})"

        # Points above horizon / outside bounds must fail inside()
        assert not bool(cam.inside(cam.cx, cam.y_h - 5.0)), f"{name} accepted point above horizon"
        assert not bool(cam.inside(-1.0, cam.height - 1.0)), f"{name} accepted negative x"
        assert not bool(cam.inside(cam.width + 1.0, cam.height - 1.0)), f"{name} accepted x >= width"
        x_in, y_in = cam.to_image(0.0, 3.0)
        assert bool(cam.inside(x_in, y_in)), f"{name} rejected valid ground point (0, 3)"

    # prepare_frame output geometry
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    prep = prepare_frame(frame)
    assert prep.work.shape[1] == WORK_WIDTH, f"expected WORK_WIDTH={WORK_WIDTH}, got {prep.work.shape[1]}"
    assert prep.crop_top > 0.0 and prep.full_height > prep.work.shape[0]

    print(f"[PASS] ground_camera_round_trip (max_err={max_err:.2e})")


def test_geometry_helpers() -> None:
    """Verify pure ground-plane geometry helpers."""
    assert abs(signed_angle(0.0, 1.0, 1.0, 0.0) - (math.pi / 2.0)) < 1e-9
    assert abs(signed_angle(0.0, 1.0, -1.0, 0.0) + (math.pi / 2.0)) < 1e-9
    assert abs(signed_angle(0.0, 1.0, 0.0, 1.0)) < 1e-9

    poly = np.array([[0.0, 1.0], [0.0, 3.0], [0.0, 5.0]], dtype=np.float64)
    poly_r = offset_polyline(poly, 1.25)
    poly_l = offset_polyline(poly, -1.50)
    assert np.allclose(poly_r[:, 0], 1.25, atol=1e-9) and np.allclose(poly_r[:, 1], poly[:, 1], atol=1e-9)
    assert np.allclose(poly_l[:, 0], -1.50, atol=1e-9) and np.allclose(poly_l[:, 1], poly[:, 1], atol=1e-9)

    assert abs(nearest_arclength(poly) - 0.0) < 1e-9
    px, pz = point_along(poly, 2.5)
    assert abs(px - 0.0) < 1e-9 and abs(pz - 3.5) < 1e-9
    assert abs(dist_to_polyline(2.0, 3.0, poly) - 2.0) < 1e-9
    assert abs(dist_to_polyline(0.0, 0.0, poly) - 1.0) < 1e-9

    print("[PASS] geometry_helpers")


def _make_straight_perception() -> Perception:
    dashes = [
        Dash(
            x=212.0,
            y=80.0 - i * 15.0,
            w=10,
            h=14,
            area=120,
            X=0.0,
            Z=1.8 * (i + 1),
            ux=0.0,
            uz=1.0,
            elong=2.5,
            contrast=5.0,
            clipped=False,
            bottom=False,
            oriented=True,
            length=0.65,
        )
        for i in range(4)
    ]
    path = np.array([[0.0, 1.8 * (i + 1)] for i in range(4)], dtype=np.float64)
    return Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes,
        chain=dashes,
        path=path,
        target=(0.0, 3.6),
        curvature=0.0,
        turn_ahead=0.0,
        contrast=5.0,
        road_v=50.0,
    )


def test_lap_controller_safety() -> None:
    """Verify DISARMED, NO FRAME stall failsafe, TRACK bounds, and disarm() reset."""
    ctrl = LapController()
    perc = _make_straight_perception()

    # 1. Disarmed must never actuate
    cmd_disarmed = ctrl.update(perc, now=0.0)
    assert cmd_disarmed.state == "DISARMED"
    assert cmd_disarmed.steering == CENTER and cmd_disarmed.throttle == THROTTLE_STOP

    # 2. Armed + valid straight road -> TRACK with forward throttle and valid byte range
    ctrl.arm(now=1.0)
    cmd_track = ctrl.update(perc, now=1.04)
    assert cmd_track.state == "TRACK", f"expected TRACK, got {cmd_track.state}"
    assert 0 <= cmd_track.steering <= 255
    assert THROTTLE_STOP < cmd_track.throttle <= 255

    # 3. Camera stall (perc=None) -> immediate NO FRAME stop
    cmd_stall = ctrl.update(None, now=1.60)
    assert cmd_stall.state == "NO FRAME", f"expected NO FRAME, got {cmd_stall.state}"
    assert cmd_stall.steering == CENTER and cmd_stall.throttle == THROTTLE_STOP

    # 4. Disarm immediately returns to safe neutral
    ctrl.disarm()
    cmd_after = ctrl.update(perc, now=1.64)
    assert cmd_after.state == "DISARMED"
    assert cmd_after.steering == CENTER and cmd_after.throttle == THROTTLE_STOP

    print("[PASS] lap_controller_safety")


def test_controller_wobble_and_turn_in() -> None:
    """Verify straight-line tight-snap suppression, corner feedforward, and PD damping."""
    # 1. Straight road with moderate curvature must NOT snap to full lock
    ctrl = LapController()
    ctrl.arm(now=0.0)
    dashes_5 = [
        Dash(
            x=212.0, y=80.0 - i * 12.0, w=10, h=14, area=120,
            X=0.0, Z=1.5 + 1.8 * i, ux=0.0, uz=1.0, elong=2.5,
            contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.65,
        )
        for i in range(5)
    ]
    path_5 = np.array([[d.X, d.Z] for d in dashes_5], dtype=np.float64)
    p_straight_err = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes_5, chain=dashes_5, path=path_5,
        target=(1.0, 3.6), curvature=0.30, turn_ahead=0.0,
        contrast=5.0, road_v=50.0,
    )
    cmd = None
    for k in range(10):
        cmd = ctrl.update(p_straight_err, now=0.04 * (k + 1))
    assert cmd is not None and not ctrl.tight, "Straight road wrongly triggered tight full-lock"
    assert abs(cmd.steering - CENTER) < 70, f"Straight road steered too hard: {cmd.steering} (center={CENTER})"

    # 2a. Geometric corner lookahead in BlackDashFinder._pursuit():
    # near dashes sit slightly right (+0.5P/+0.6P) then curve sharply left -> negative curvature
    from modular_driver.perception_black import BlackDashFinder
    from modular_driver.config import P as _P

    finder = BlackDashFinder()
    finder.line_mode = "inside"
    cam = GroundCamera(424, 92, horizon=0.57, full_height=238.5, crop_top=146.5)
    pts_left = [
        (0.5 * _P, 1.2 * _P),
        (0.6 * _P, 2.0 * _P),
        (0.2 * _P, 2.9 * _P),
        (-0.8 * _P, 3.6 * _P),
        (-2.0 * _P, 3.9 * _P),
        (-3.2 * _P, 4.0 * _P),
    ]
    dashes_la = [
        Dash(
            x=212.0, y=80.0 - i * 10.0, w=10, h=14, area=120,
            X=gx, Z=gz, ux=0.0, uz=1.0, elong=2.5,
            contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.65,
        )
        for i, (gx, gz) in enumerate(pts_left)
    ]
    for _ in range(3):
        _, _, curv_la, turn_la = finder._pursuit(dashes_la, cam)
    assert turn_la < -math.radians(45.0) and curv_la < 0.0, (
        f"Corner lookahead failed to turn left early: curv={curv_la:.3f}, turn={math.degrees(turn_la):.1f}deg"
    )

    # 2b. Wrong-way attenuation in LapController._track():
    # sharp left corner ahead with contradictory curvature +0.18 suppresses right steer to near-neutral
    ctrl2 = LapController()
    ctrl2.arm(now=0.0)
    dashes_6 = [
        Dash(
            x=212.0, y=80.0 - i * 10.0, w=10, h=14, area=120,
            X=0.0 if i < 2 else -1.5 * (i - 1), Z=1.5 + 1.2 * i, ux=0.0, uz=1.0, elong=2.5,
            contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.65,
        )
        for i in range(6)
    ]
    path_6 = np.array([[d.X, d.Z] for d in dashes_6], dtype=np.float64)
    p_left_entry = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes_6, chain=dashes_6, path=path_6,
        target=(0.6, 3.5), curvature=0.18, turn_ahead=-math.radians(85.0),
        contrast=5.0, road_v=50.0,
    )
    cmd_turn = ctrl2.update(p_left_entry, now=0.04)

    ctrl_unatt = LapController()
    ctrl_unatt.arm(now=0.0)
    p_same_curv_straight = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes_6, chain=dashes_6, path=path_6,
        target=(0.6, 3.5), curvature=0.18, turn_ahead=0.0,
        contrast=5.0, road_v=50.0,
    )
    cmd_unatt = ctrl_unatt.update(p_same_curv_straight, now=0.04)
    assert cmd_turn.steering - CENTER <= 5 and cmd_turn.steering < cmd_unatt.steering, (
        f"Wrong-way attenuation failed: turn={cmd_turn.steering - CENTER:+d}, unatt={cmd_unatt.steering - CENTER:+d}"
    )

    # 3. PD damping: rapidly decreasing curvature produces less steer than steady curvature
    p_steady = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes_5, chain=dashes_5, path=path_5,
        target=(0.5, 3.6), curvature=0.15, turn_ahead=0.0,
        contrast=5.0, road_v=50.0,
    )
    p_high = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=dashes_5, chain=dashes_5, path=path_5,
        target=(1.0, 3.6), curvature=0.30, turn_ahead=0.0,
        contrast=5.0, road_v=50.0,
    )
    ctrl_steady = LapController()
    ctrl_steady.arm(now=0.0)
    ctrl_steady.update(p_steady, now=0.04)
    cmd_steady = ctrl_steady.update(p_steady, now=0.08)

    ctrl_damp = LapController()
    ctrl_damp.arm(now=0.0)
    ctrl_damp.update(p_high, now=0.04)
    cmd_damp = ctrl_damp.update(p_steady, now=0.08)
    assert cmd_damp.steering < cmd_steady.steering, (
        f"Expected PD damping to reduce steer on falling curvature: {cmd_damp.steering} >= {cmd_steady.steering}"
    )

    print(
        f"[PASS] controller_wobble_and_turn_in "
        f"(straight_steer={cmd.steering - CENTER:+d}, "
        f"left_entry={cmd_turn.steering - CENTER:+d}, "
        f"damp={cmd_damp.steering - CENTER:+d}<{cmd_steady.steering - CENTER:+d})"
    )


def test_border_rejection_and_seek_ahead() -> None:
    """Verify border-line rejection, fallback seeding, and no SEEK full-lock slam."""
    from modular_driver.config import P as _P
    from modular_driver.perception_black import BlackDashFinder

    # 1. BlackDashFinder rejects a faint-gap speck along a continuous solid black border line
    raw = np.full((360, 640, 3), 220, dtype=np.uint8)
    cam_full = GroundCamera(640, 360, horizon=0.57)

    # Curved solid black border on the left side with a 2px faint break near the top
    border_pts = []
    for z in np.linspace(1.6 * _P, 5.1 * _P, 80):
        bx = -1.6 * _P - 0.12 * (z - 1.6 * _P) ** 2
        ix, iy = cam_full.to_image(bx, z)
        border_pts.append((int(round(ix)), int(round(iy))))
    cv2.polylines(raw, [np.array(border_pts, dtype=np.int32)], False, (25, 25, 25), thickness=4)
    # Paint a tiny faint 2px gap along the upper border (mimicking glare/marker fade)
    gx_gap, gy_gap = border_pts[52]
    cv2.circle(raw, (gx_gap, gy_gap), 2, (165, 165, 165), -1)

    # 4 crisp black centre dashes straight ahead
    for i in range(4):
        z0 = (1.5 + i * 1.0) * _P
        z1 = z0 + 0.48 * _P
        x_half = 0.08 * _P
        poly_w = np.array([
            (-x_half, z0), (x_half, z0), (x_half, z1), (-x_half, z1)
        ], dtype=np.float64)
        px_pts = [cam_full.to_image(float(x), float(z)) for x, z in poly_w]
        cv2.fillConvexPoly(raw, np.array(px_pts, dtype=np.int32), (20, 20, 20))

    finder = BlackDashFinder()
    perc = finder.find(raw)
    assert perc.n_chain >= 3, f"Expected >=3 chained centre dashes, got {perc.n_chain}"
    border_hits = [d for d in perc.dashes if d.X < -0.9 * _P]
    assert not border_hits, f"Fake border dash slipped through: {border_hits}"

    # 2. Stubby bottom-clipped dash (oriented=False) + 3 far dashes > SEED_RANGE still chain via fallback
    cam_w = GroundCamera(424, 92, horizon=0.57, full_height=238.5, crop_top=146.5)
    stubby = Dash(
        x=212.0, y=90.0, w=20, h=6, area=100,
        X=0.0, Z=0.8 * _P, ux=1.0, uz=0.0, elong=1.2,
        contrast=4.0, clipped=True, bottom=True, oriented=False, length=0.35 * _P,
    )
    far_chain = [
        Dash(
            x=212.0, y=40.0 - i * 10.0, w=8, h=8, area=40,
            X=0.0, Z=(2.9 + i * 1.0) * _P, ux=0.0, uz=1.0, elong=2.5,
            contrast=4.0, clipped=False, bottom=False, oriented=True, length=0.5 * _P,
        )
        for i in range(3)
    ]
    finder._hsv_s = np.full((92, 424, 3), 50, dtype=np.uint8)
    finder.cam = cam_w
    finder.road_v = 50.0
    finder.prev_path = None
    finder._prev_path_age = 99
    built = finder._build_chain([stubby] + far_chain, cam_w)
    assert len(built) >= 3, f"Fallback seed range failed to chain 3 far dashes: got {len(built)}"

    # 3. Hairpin left -> clean straight -> 1-frame SEEK ahead must NOT slam full-lock left
    ctrl = LapController()
    ctrl.arm(now=0.0)
    left_dashes = [
        Dash(
            x=180.0 - i * 15.0, y=80.0 - i * 12.0, w=10, h=14, area=120,
            X=-0.5 * (i + 1), Z=1.5 + 1.2 * i, ux=-0.5, uz=0.86, elong=2.5,
            contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.65,
        )
        for i in range(4)
    ]
    p_left = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=left_dashes, chain=left_dashes,
        path=np.array([[d.X, d.Z] for d in left_dashes], dtype=np.float64),
        target=(-1.5, 3.0), curvature=-0.45, turn_ahead=-math.radians(30.0),
        contrast=5.0, road_v=50.0,
    )
    t = 0.0
    for _ in range(8):
        t += 0.04
        ctrl.update(p_left, now=t)

    p_straight = _make_straight_perception()
    for _ in range(4):
        t += 0.04
        ctrl.update(p_straight, now=t)

    ahead_dash = Dash(
        x=212.0, y=75.0, w=10, h=14, area=120,
        X=0.0, Z=0.9 * _P, ux=0.0, uz=1.0, elong=2.5,
        contrast=5.0, clipped=False, bottom=False, oriented=True, length=0.65,
    )
    p_seek = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=[ahead_dash], chain=[ahead_dash],
        path=np.array([[0.0, 0.9 * _P]], dtype=np.float64),
        target=(0.0, 0.9 * _P), curvature=0.0, turn_ahead=0.0,
        contrast=5.0, road_v=50.0,
    )
    t += 0.04
    cmd_seek = ctrl.update(p_seek, now=t)
    assert cmd_seek.state == "SEEK", f"Expected SEEK, got {cmd_seek.state}"
    assert abs(cmd_seek.steering - CENTER) <= 15, (
        f"SEEK ahead slammed steering after straight: {cmd_seek.steering - CENTER:+d}"
    )

    p_empty = Perception(
        work=np.zeros((92, 424, 3), dtype=np.uint8),
        dashes=[], chain=[], path=np.zeros((0, 2), dtype=np.float64),
        target=None, curvature=0.0, turn_ahead=0.0, contrast=0.0, road_v=50.0,
    )
    t += 0.04
    cmd_coast = ctrl.update(p_empty, now=t)
    assert cmd_coast.state == "COAST", f"Expected COAST on 1-frame drop after straight, got {cmd_coast.state}"

    print(
        f"[PASS] border_rejection_and_seek_ahead "
        f"(chain={perc.n_chain}, fallback={len(built)}, seek_steer={cmd_seek.steering - CENTER:+d}, drop={cmd_coast.state})"
    )


def test_hardware_failsafes() -> None:
    """Verify SingleInstanceLock mutual exclusion and SafeSender stale-command stop."""
    # Use a dedicated test port so we never interfere with a live driver on 23459
    test_port = 23497
    with SingleInstanceLock(label="test-primary", port=test_port):
        second = SingleInstanceLock(label="test-duplicate", port=test_port)
        try:
            second.acquire()
            raise AssertionError("Second SingleInstanceLock unexpectedly succeeded on same port")
        except AlreadyRunningError:
            pass
    # After context exit, acquiring again must succeed
    with SingleInstanceLock(label="test-reacquire", port=test_port):
        pass

    # SafeSender: active command followed by stale timeout -> drops to (CENTER, THROTTLE_STOP)
    class _MockCar:
        def __init__(self) -> None:
            self.cmds: list[tuple[int, int]] = []
            self.stopped = False
            self.closed = False

        def send_drive(self, steering: int, throttle: int) -> None:
            self.cmds.append((steering, throttle))

        def stop_and_center(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    mock_car = _MockCar()
    sender = SafeSender(mock_car)  # type: ignore[arg-type]
    try:
        sender.set(CENTER + 15, THROTTLE_STOP + 16)
        time.sleep(0.12)
        assert (CENTER + 15, THROTTLE_STOP + 16) in mock_car.cmds, "SafeSender did not transmit fresh command"
        # Wait past COMMAND_STALE_SECONDS so heartbeat reverts to safe stop
        time.sleep(COMMAND_STALE_SECONDS + 0.12)
        assert sender.last_sent == (CENTER, THROTTLE_STOP), (
            f"SafeSender failed stale-command failsafe: last_sent={sender.last_sent}"
        )
    finally:
        sender.close()
    assert mock_car.stopped and mock_car.closed, "SafeSender.close() did not stop_and_center and close car"

    print("[PASS] hardware_failsafes")


# ---------------------------------------------------------------------------
# Triplet validation helper (used by Layer 3, Layer 4, and --check-races)
# ---------------------------------------------------------------------------

def _probe_video(path: Path) -> tuple[int, float, tuple[int, int]]:
    """Return (decoded_frame_count, fps, (width, height)) for an MP4 file."""
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"failed to open video: {path}"
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count, fps, (width, height)


def validate_race_dir(race_dir: Path) -> dict[str, Any]:
    """Validate a standardized Task 8 race triplet directory.

    Enforces:
    - `original.mp4`, `overlay.mp4`, and `commands.csv` all exist and are non-empty.
    - Exact decoded frame-count parity across original.mp4, overlay.mp4, and commands.csv.
    - Exact FPS match (within 0.15 fps tolerance) between original.mp4 and overlay.mp4.
    - `commands.csv` leading header is `['time', 'frame', 'wheel', 'speed']`.
    - `frame` values are strictly contiguous `0..N-1`.
    - `time` values are finite, non-negative, and monotonically non-decreasing.
    - `wheel` and `speed` values are integers in `[0, 255]`.
    """
    orig_path = race_dir / "original.mp4"
    over_path = race_dir / "overlay.mp4"
    csv_path = race_dir / "commands.csv"

    for p in (orig_path, over_path, csv_path):
        assert p.is_file() and p.stat().st_size > 0, f"missing or empty required file: {p}"

    orig_frames, orig_fps, orig_wh = _probe_video(orig_path)
    over_frames, over_fps, over_wh = _probe_video(over_path)

    assert orig_frames > 0, f"{orig_path} decoded 0 frames"
    assert orig_frames == over_frames, (
        f"frame count mismatch in {race_dir.name}: original={orig_frames}, overlay={over_frames}"
    )
    assert orig_fps > 1.0 and over_fps > 1.0, (
        f"invalid FPS in {race_dir.name}: original={orig_fps}, overlay={over_fps}"
    )
    assert abs(orig_fps - over_fps) <= 0.15, (
        f"FPS mismatch in {race_dir.name}: original={orig_fps:.3f}, overlay={over_fps:.3f}"
    )

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        assert header is not None and len(header) >= 4, f"invalid CSV header in {csv_path}: {header}"
        assert header[:4] == ["time", "frame", "wheel", "speed"], (
            f"expected leading header ['time', 'frame', 'wheel', 'speed'] in {csv_path}, got {header[:4]}"
        )
        state_idx = header.index("state") if "state" in header else None

        rows = list(reader)

    assert len(rows) == orig_frames, (
        f"CSV row count mismatch in {race_dir.name}: rows={len(rows)}, video_frames={orig_frames}"
    )

    prev_t = -1.0
    wheels: list[int] = []
    speeds: list[int] = []
    track_count = 0
    for expected_idx, row in enumerate(rows):
        t_val = float(row[0])
        frame_val = int(row[1])
        wheel_val = int(row[2])
        speed_val = int(row[3])

        assert math.isfinite(t_val) and t_val >= 0.0, f"bad time={t_val} at row {expected_idx} in {csv_path}"
        assert t_val >= prev_t - 1e-6, f"non-monotonic time at row {expected_idx}: {t_val} < {prev_t}"
        prev_t = t_val

        assert frame_val == expected_idx, (
            f"non-contiguous frame index in {csv_path}: row {expected_idx} has frame={frame_val}"
        )
        assert 0 <= wheel_val <= 255, f"wheel out of [0,255]: {wheel_val} at frame {frame_val}"
        assert 0 <= speed_val <= 255, f"speed out of [0,255]: {speed_val} at frame {frame_val}"
        wheels.append(wheel_val)
        speeds.append(speed_val)
        if state_idx is not None and row[state_idx] == "TRACK":
            track_count += 1

    track_pct = (100.0 * track_count / len(rows)) if state_idx is not None else None
    return {
        "race": race_dir.name,
        "frames": orig_frames,
        "fps": round(orig_fps, 2),
        "orig_wh": orig_wh,
        "over_wh": over_wh,
        "mean_wheel": round(float(np.mean(wheels)), 1),
        "mean_speed": round(float(np.mean(speeds)), 1),
        "track_pct": round(track_pct, 1) if track_pct is not None else None,
    }


# ---------------------------------------------------------------------------
# Layer 3: Triplet recording integration test (race_recorder.py)
# ---------------------------------------------------------------------------

def test_triplet_recording(*, strict: bool = False) -> str:
    """Verify end-to-end video-replay triplet recording via tools/race_recorder.py."""
    try:
        import race_recorder  # type: ignore[import-not-found]
    except ImportError as exc:
        if strict:
            raise AssertionError(f"tools/race_recorder.py not available in --strict mode: {exc}") from exc
        print(f"[SKIP] triplet_recording (tools/race_recorder.py not yet present)")
        return "SKIP"

    sample_video = REPO_ROOT / "videos" / "raw" / "mat_drive_20261225_195054.mp4"
    if not sample_video.is_file():
        sample_video = REPO_ROOT / "logs" / "mat_drive_20261225_195054.mp4"
    assert sample_video.is_file(), f"missing sample video: {sample_video}"

    with tempfile.TemporaryDirectory(prefix="test_triplet_") as tmp:
        rec_dir = Path(tmp) / "smoke_triplet"
        summary = race_recorder.record_video_race(
            str(sample_video),
            "auto",
            str(rec_dir),
            max_frames=30,
        )
        assert isinstance(summary, dict), f"expected dict summary, got {type(summary)}"
        if hasattr(race_recorder, "verify_race_triplet"):
            ver = race_recorder.verify_race_triplet(str(rec_dir))
            assert isinstance(ver, dict)
        info = validate_race_dir(rec_dir)
        assert info["frames"] == 30, f"expected 30 frames, got {info['frames']}"

    print(
        f"[PASS] triplet_recording (frames={info['frames']}, fps={info['fps']}, "
        f"track={info['track_pct']}%, mean_wheel={info['mean_wheel']}, mean_speed={info['mean_speed']})"
    )
    return "PASS"


# ---------------------------------------------------------------------------
# Layer 4: Closed-loop headless simulation test (sim_mat_env.py)
# ---------------------------------------------------------------------------

def test_closed_loop_sim(*, strict: bool = False) -> str:
    """Verify closed-loop headless Play-Mat FPV simulation via tools/sim_mat_env.py."""
    try:
        import sim_mat_env  # type: ignore[import-not-found]
    except ImportError as exc:
        if strict:
            raise AssertionError(f"tools/sim_mat_env.py not available in --strict mode: {exc}") from exc
        print(f"[SKIP] closed_loop_sim (tools/sim_mat_env.py not yet present)")
        return "SKIP"

    assert hasattr(sim_mat_env, "run_sim_race"), "sim_mat_env.py missing run_sim_race() API"
    sig = inspect.signature(sim_mat_env.run_sim_race)

    with tempfile.TemporaryDirectory(prefix="test_sim_") as tmp:
        rec_dir = Path(tmp) / "sim_triplet"
        kwargs: dict[str, Any] = {}
        for k, v in (
            ("mode", "white"),
            ("max_frames", 120),
            ("frames", 120),
            ("n_frames", 120),
            ("record_dir", str(rec_dir)),
            ("out_dir", str(rec_dir)),
        ):
            if k in sig.parameters:
                kwargs[k] = v

        res = sim_mat_env.run_sim_race(**kwargs)
        assert isinstance(res, dict), f"expected dict from run_sim_race, got {type(res)}"
        info = validate_race_dir(rec_dir)
        assert info["frames"] == 120, f"expected 120 sim frames, got {info['frames']}"
        assert info["track_pct"] is not None and info["track_pct"] >= 80.0, (
            f"headless sim stability too low: track_pct={info['track_pct']}% (< 80%)"
        )

    print(
        f"[PASS] closed_loop_sim (frames={info['frames']}, fps={info['fps']}, "
        f"track={info['track_pct']}%, mean_wheel={info['mean_wheel']}, mean_speed={info['mean_speed']})"
    )
    return "PASS"


# ---------------------------------------------------------------------------
# Race directory batch validator (--check-races)
# ---------------------------------------------------------------------------

def check_races_directory(races_root: Path) -> list[dict[str, Any]]:
    """Validate every race triplet folder under `races_root`."""
    assert races_root.is_dir(), f"races directory does not exist: {races_root}"
    if (races_root / "commands.csv").is_file():
        race_dirs = [races_root]
    else:
        race_dirs = sorted(
            d for d in races_root.iterdir()
            if d.is_dir() and (d.name.startswith("race_") or (d / "commands.csv").is_file())
        )
    assert race_dirs, f"no race folders found under {races_root}"

    results: list[dict[str, Any]] = []
    for rdir in race_dirs:
        info = validate_race_dir(rdir)
        results.append(info)
        track_str = f"{info['track_pct']:.1f}%" if info["track_pct"] is not None else "n/a"
        print(
            f"[PASS] race:{info['race']} | frames={info['frames']} | fps={info['fps']} | "
            f"orig={info['orig_wh'][0]}x{info['orig_wh'][1]} | over={info['over_wh'][0]}x{info['over_wh'][1]} | "
            f"track={track_str} | wheel={info['mean_wheel']} | speed={info['mean_speed']}"
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated verification suite for the RC car race pipeline.")
    parser.add_argument(
        "--check-races",
        type=str,
        default=None,
        help="Optional directory of Task 8 race triplet folders (e.g. 'races') to validate.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of skipping if race_recorder.py or sim_mat_env.py is missing.",
    )
    args = parser.parse_args()

    test_udp_packet_and_checksum()
    test_ground_camera_round_trip()
    test_geometry_helpers()
    test_lap_controller_safety()
    test_controller_wobble_and_turn_in()
    test_border_rejection_and_seek_ahead()
    test_hardware_failsafes()
    s_rec = test_triplet_recording(strict=args.strict)
    s_sim = test_closed_loop_sim(strict=args.strict)

    if args.check_races is not None:
        races_path = Path(args.check_races)
        if not races_path.is_absolute() and not races_path.exists():
            candidate = REPO_ROOT / races_path
            if candidate.exists():
                races_path = candidate
        check_races_directory(races_path)

    print(
        f"\nALL RACE PIPELINE TESTS PASSED "
        f"(triplet_recording={s_rec}, closed_loop_sim={s_sim})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
