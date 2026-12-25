"""Record clean, uncropped, overlay-free frames/videos for YOLO training.

Important: ``modular_driver/drive_auto_far.py`` records the cropped HUD cockpit
view when pressing R. This script reads directly from RTSP (or ``--video``)
using ``LatestFrame(source, prepare=None)`` and saves full-resolution raw
frames untouched.

Examples::

    python training/record_raw.py
    python training/record_raw.py --drive --speed 14
    python training/record_raw.py --video video/20260629103348.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modular_driver.beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_STOP,
    CarController,
    clamp,
)
from modular_driver.config import THROTTLE_STRAIGHT
from modular_driver.camera import LatestFrame
from modular_driver.hardware import SafeSender

TAGS = {
    ord("1"): "general",
    ord("2"): "red_light",
    ord("3"): "green_light",
    ord("4"): "pedestrian",
    ord("5"): "car",
}


def _timestamp_ms() -> str:
    now = time.time()
    ms = int((now - int(now)) * 1000.0)
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{ms:03d}"


def _draw_preview(
    raw: np.ndarray,
    tag: str,
    recording: bool,
    auto_snap: bool,
    snap_count: int,
    rec_frames: int,
    every: int,
    drive_enabled: bool,
    steering: int,
    throttle: int,
    fps: float,
) -> np.ndarray:
    """Return a resized copy with ASCII-only HUD text (never mutates raw)."""
    h, w = raw.shape[:2]
    scale = min(960.0 / max(1, w), 540.0 / max(1, h), 1.0)
    preview = cv2.resize(
        raw,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    ) if scale < 1.0 else raw.copy()

    pw = preview.shape[1]
    cv2.rectangle(preview, (0, 0), (pw, 54), (16, 16, 16), -1)
    rec_txt = f"REC {rec_frames}f" if recording else "REC OFF"
    rec_col = (60, 60, 255) if recording else (160, 160, 160)
    snap_txt = f"AUTO/{every}" if auto_snap else "AUTO OFF"
    snap_col = (80, 220, 255) if auto_snap else (160, 160, 160)
    line1 = f"RAW {w}x{h} | FPS {fps:4.1f} | TAG [{tag}] | {rec_txt} | {snap_txt} | SNAPS {snap_count}"
    cv2.putText(preview, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(preview, rec_txt, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, rec_col, 1, cv2.LINE_AA) if False else None

    if drive_enabled:
        line2 = f"DRIVE ON steer={steering} thr={throttle} | R=rec SPACE=snap C=auto 1-5=tag WASD/X=drive Q=quit"
    else:
        line2 = "R=rec  SPACE=snap  C=auto-snap  1-5=tag  Q/Esc=quit  (no car commands)"
    cv2.putText(preview, line2, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45, snap_col if auto_snap else (200, 200, 200), 1, cv2.LINE_AA)

    if recording:
        cv2.circle(preview, (pw - 22, 22), 8, rec_col, -1)
    return preview


def main() -> None:
    parser = argparse.ArgumentParser(description="Record raw uncropped frames/videos for YOLO training.")
    parser.add_argument("--out-dir", default="training/raw_videos", help="Output dir for raw MP4 videos")
    parser.add_argument("--frames-dir", default="training/raw_frames", help="Output dir for raw JPG snapshots")
    parser.add_argument("--every", type=int, default=5, help="Auto-snap interval in frames (default: 5)")
    parser.add_argument("--drive", action="store_true", help="Enable manual WASD keyboard driving via SafeSender")
    parser.add_argument("--speed", type=int, default=max(1, THROTTLE_STRAIGHT - THROTTLE_STOP),
                        help="Throttle delta for manual --drive forward/reverse")
    parser.add_argument("--video", default=None, help="Optional offline video file instead of RTSP")
    args = parser.parse_args()

    every = max(1, int(args.every))
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)

    source = args.video if args.video is not None else RTSP_URL
    offline = args.video is not None
    if offline and not os.path.isfile(source):
        raise FileNotFoundError(f"Video not found: {source}")

    camera = LatestFrame(source, prepare=None) if not offline else None
    cap = None
    fps_src = 25.0
    if offline:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {source}")
        fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    elif not camera.start():
        camera.release()
        raise RuntimeError(f"Could not open RTSP camera: {RTSP_URL}")

    car = None
    sender = None
    if args.drive and not offline:
        car = CarController()
        car.stop_and_center()
        sender = SafeSender(car)
    else:
        if args.drive and offline:
            print("Note: --drive ignored in offline --video mode.")

    win_name = "Raw Data Recorder (uncropped)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    tag = "general"
    recording = False
    auto_snap = False
    writer = None
    rec_path = None
    rec_frames = 0
    snap_count = 0
    frame_idx = 0
    last_seq = -1

    steering = CENTER
    throttle = THROTTLE_STOP
    drive_until = 0.0
    steer_until = 0.0

    fps = 0.0
    fps_frames = 0
    fps_t0 = time.monotonic()

    print("Raw recorder ready.")
    print("Keys: R=toggle MP4 rec | SPACE=snap JPG | C=auto-snap | 1-5=tag | Q/Esc=quit")
    if sender is not None:
        print("Manual drive enabled: W=fwd S=rev A=left D=right X=stop")

    try:
        while True:
            if offline:
                ok, frame = cap.read()
                if not ok:
                    print("Reached end of video.")
                    break
                now = time.monotonic()
            else:
                got = camera.latest()
                now = time.monotonic()
                if got is None or got[2] == last_seq:
                    if sender is not None and now > drive_until:
                        throttle = THROTTLE_STOP
                    if sender is not None and now > steer_until:
                        steering = CENTER
                    if sender is not None:
                        sender.set(steering, throttle)
                    key = cv2.waitKey(5) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    continue
                frame, _stamp, last_seq = got

            frame_idx += 1
            fps_frames += 1
            if now - fps_t0 >= 1.0:
                fps = fps_frames / (now - fps_t0)
                fps_frames = 0
                fps_t0 = now

            if recording and writer is not None:
                writer.write(frame)
                rec_frames += 1

            if auto_snap and (frame_idx % every == 0):
                snap_path = os.path.join(args.frames_dir, f"{tag}_{_timestamp_ms()}.jpg")
                cv2.imwrite(snap_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                snap_count += 1

            preview = _draw_preview(
                frame, tag, recording, auto_snap, snap_count, rec_frames, every,
                sender is not None, steering, throttle, fps,
            )
            cv2.imshow(win_name, preview)

            wait_ms = max(1, int(round(1000.0 / fps_src))) if offline else 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                if not recording:
                    h, w = frame.shape[:2]
                    rec_path = os.path.join(args.out_dir, f"raw_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                    writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
                    if not writer.isOpened():
                        print(f"ERROR: Could not open VideoWriter for {rec_path}")
                        writer = None
                    else:
                        recording = True
                        rec_frames = 0
                        print(f"Recording raw video -> {rec_path} ({w}x{h})")
                else:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                    print(f"Stopped recording: {rec_path} ({rec_frames} frames)")
            elif key == ord(" "):
                snap_path = os.path.join(args.frames_dir, f"{tag}_{_timestamp_ms()}.jpg")
                cv2.imwrite(snap_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                snap_count += 1
                print(f"Saved snapshot -> {snap_path}")
            elif key in (ord("c"), ord("C")):
                auto_snap = not auto_snap
                print(f"Continuous auto-snap (every {every} frames): {'ON' if auto_snap else 'OFF'}")
            elif key in TAGS:
                tag = TAGS[key]
                print(f"Tag switched to: {tag}")
            elif sender is not None:
                if key in (ord("w"), ord("W")):
                    throttle = clamp(THROTTLE_STOP + abs(args.speed), 0, 255)
                    drive_until = now + 0.35
                elif key in (ord("s"), ord("S")):
                    throttle = clamp(THROTTLE_STOP - abs(args.speed), 0, 255)
                    drive_until = now + 0.35
                elif key in (ord("a"), ord("A")):
                    steering = STEERING_MIN
                    steer_until = now + 0.30
                elif key in (ord("d"), ord("D")):
                    steering = STEERING_MAX
                    steer_until = now + 0.30
                elif key in (ord("x"), ord("X")):
                    steering = CENTER
                    throttle = THROTTLE_STOP
                    drive_until = 0.0
                    steer_until = 0.0

            if sender is not None:
                if now > drive_until:
                    throttle = THROTTLE_STOP
                if now > steer_until:
                    steering = CENTER
                sender.set(steering, throttle)
    finally:
        if writer is not None:
            writer.release()
        if sender is not None:
            sender.close()
        if camera is not None:
            camera.release()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print(f"Done. Snapshots saved: {snap_count}, last recording frames: {rec_frames}")


if __name__ == "__main__":
    main()
