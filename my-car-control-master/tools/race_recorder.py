"""Standardized Task 8 race triplet recorder and integrity verifier.

Runs any supported driving mode (``white``, ``black``, ``auto``, ``auto_v2``,
``smart``) on an input video with ``--no-window --record-dir <dir>`` to produce
a synchronized triplet:

1. ``original.mp4`` — exact raw unannotated source frames at exact source FPS.
2. ``overlay.mp4``  — exact control-loop annotated overlay frames at exact same
   FPS and frame count.
3. ``commands.csv`` — per-frame control log with leading columns
   ``time,frame,wheel,speed`` (1 row per frame ``0..N-1``, byte range 0..255).

CLI examples::

    python tools/race_recorder.py --video ../logs/mat_drive_20261225_195054.mp4 --mode auto --record-dir ../races/race_04 --max-frames 60
    python tools/race_recorder.py --verify ../races/race_04
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from collections import Counter
from typing import Any, Sequence

import cv2

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_TOOLS_DIR)

VALID_MODES: dict[str, str] = {
    "white": "modular_driver.drive_white",
    "black": "modular_driver.drive_black",
    "auto": "modular_driver.drive_auto",
    "auto_v2": "modular_driver.drive_auto_v2",
    "smart": "smart_driver.drive_smart",
}

REQUIRED_CSV_PREFIX = ["time", "frame", "wheel", "speed"]


def _inspect_video(video_path: str) -> dict[str, Any]:
    """Return exact decoded frame count, FPS, and resolution for an MP4 file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"opened": False, "frames": 0, "fps": 0.0, "width": 0, "height": 0}
    try:
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_raw if (math.isfinite(fps_raw) and fps_raw > 0.0) else 0.0
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        frames = 0
        while cap.grab():
            frames += 1
        return {
            "opened": True,
            "frames": frames,
            "fps": fps,
            "width": width,
            "height": height,
        }
    finally:
        cap.release()


def verify_race_triplet(
    record_dir: str,
    *,
    expected_fps: float | None = None,
    fps_tol: float = 0.25,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify synchronized triplet integrity in ``record_dir`` and return summary stats.

    Checks:
    - ``original.mp4``, ``overlay.mp4``, and ``commands.csv`` exist and are non-empty.
    - Exact decoded frame count parity: ``original.mp4 == overlay.mp4 == commands.csv``.
    - Exact FPS parity between ``original.mp4`` and ``overlay.mp4`` (and optional ``expected_fps``).
    - ``commands.csv`` leading header ``time,frame,wheel,speed``, contiguous ``0..N-1``
      frame indices, non-decreasing timestamps, and integer ``wheel``/``speed`` in ``0..255``.

    When ``strict=True`` (default), raises ``ValueError`` if any integrity check fails.
    """
    rec_dir = os.path.abspath(record_dir)
    orig_path = os.path.join(rec_dir, "original.mp4")
    ovl_path = os.path.join(rec_dir, "overlay.mp4")
    csv_path = os.path.join(rec_dir, "commands.csv")

    errors: list[str] = []
    for label, path in (
        ("original.mp4", orig_path),
        ("overlay.mp4", ovl_path),
        ("commands.csv", csv_path),
    ):
        if not os.path.isfile(path):
            errors.append(f"Missing required file: {label} ({path})")
        elif os.path.getsize(path) <= 0:
            errors.append(f"Empty file: {label} ({path})")

    orig_info = _inspect_video(orig_path) if os.path.isfile(orig_path) else {
        "opened": False, "frames": 0, "fps": 0.0, "width": 0, "height": 0,
    }
    ovl_info = _inspect_video(ovl_path) if os.path.isfile(ovl_path) else {
        "opened": False, "frames": 0, "fps": 0.0, "width": 0, "height": 0,
    }

    if os.path.isfile(orig_path) and not orig_info["opened"]:
        errors.append(f"Cannot open original.mp4: {orig_path}")
    if os.path.isfile(ovl_path) and not ovl_info["opened"]:
        errors.append(f"Cannot open overlay.mp4: {ovl_path}")
    if orig_info["opened"] and orig_info["frames"] <= 0:
        errors.append("original.mp4 has 0 frames")
    if ovl_info["opened"] and ovl_info["frames"] <= 0:
        errors.append("overlay.mp4 has 0 frames")
    if orig_info["opened"] and orig_info["fps"] <= 0.0:
        errors.append("original.mp4 has invalid FPS")
    if ovl_info["opened"] and ovl_info["fps"] <= 0.0:
        errors.append("overlay.mp4 has invalid FPS")

    if orig_info["opened"] and ovl_info["opened"]:
        if orig_info["frames"] != ovl_info["frames"]:
            errors.append(
                f"Video frame count mismatch: original={orig_info['frames']} vs overlay={ovl_info['frames']}"
            )
        if abs(orig_info["fps"] - ovl_info["fps"]) > fps_tol:
            errors.append(
                f"Video FPS mismatch: original={orig_info['fps']:.4f} vs overlay={ovl_info['fps']:.4f}"
            )
        if expected_fps is not None and expected_fps > 0.0:
            if abs(orig_info["fps"] - expected_fps) > fps_tol:
                errors.append(
                    f"original.mp4 FPS {orig_info['fps']:.4f} differs from source FPS {expected_fps:.4f}"
                )
            if abs(ovl_info["fps"] - expected_fps) > fps_tol:
                errors.append(
                    f"overlay.mp4 FPS {ovl_info['fps']:.4f} differs from source FPS {expected_fps:.4f}"
                )

    csv_rows = 0
    header: list[str] = []
    wheels: list[int] = []
    speeds: list[int] = []
    proc_ms_vals: list[float] = []
    state_counts: Counter[str] = Counter()
    armed_frames = 0
    prev_t: float | None = None

    if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            if header[:4] != REQUIRED_CSV_PREFIX:
                errors.append(
                    f"Invalid commands.csv header prefix: expected {REQUIRED_CSV_PREFIX}, got {header[:4]}"
                )
            col_idx = {name: idx for idx, name in enumerate(header)}
            state_col = col_idx.get("state")
            proc_col = col_idx.get("proc_ms")

            for expected_idx, row in enumerate(reader):
                if len(row) < 4:
                    errors.append(f"commands.csv row {expected_idx} has fewer than 4 columns")
                    break
                try:
                    t_val = float(row[0])
                    if not math.isfinite(t_val) or t_val < -1e-6:
                        errors.append(f"Row {expected_idx}: invalid time '{row[0]}'")
                        break
                    if prev_t is not None and t_val < prev_t - 1e-6:
                        errors.append(
                            f"Row {expected_idx}: non-monotonic time {t_val:.6f} < {prev_t:.6f}"
                        )
                        break
                    prev_t = t_val
                except ValueError:
                    errors.append(f"Row {expected_idx}: non-numeric time '{row[0]}'")
                    break

                try:
                    frame_val = int(row[1])
                    if frame_val != expected_idx:
                        errors.append(
                            f"Row {expected_idx}: expected frame={expected_idx}, got {frame_val}"
                        )
                        break
                except ValueError:
                    errors.append(f"Row {expected_idx}: non-integer frame '{row[1]}'")
                    break

                try:
                    wheel_val = int(row[2])
                    speed_val = int(row[3])
                except ValueError:
                    errors.append(
                        f"Row {expected_idx}: non-integer wheel/speed ('{row[2]}', '{row[3]}')"
                    )
                    break

                if not (0 <= wheel_val <= 255):
                    errors.append(f"Row {expected_idx}: wheel={wheel_val} out of range 0..255")
                    break
                if not (0 <= speed_val <= 255):
                    errors.append(f"Row {expected_idx}: speed={speed_val} out of range 0..255")
                    break

                wheels.append(wheel_val)
                speeds.append(speed_val)
                if state_col is not None and state_col < len(row):
                    st = row[state_col].strip()
                    state_counts[st] += 1
                    if st not in ("DISARMED", "SCANNING", ""):
                        armed_frames += 1
                if proc_col is not None and proc_col < len(row):
                    try:
                        p_val = float(row[proc_col])
                        if math.isfinite(p_val):
                            proc_ms_vals.append(p_val)
                    except ValueError:
                        pass
                csv_rows += 1

    if csv_rows <= 0:
        errors.append("commands.csv contains 0 data rows")
    if orig_info["opened"] and csv_rows != orig_info["frames"]:
        errors.append(
            f"CSV/video row mismatch: commands.csv={csv_rows} vs original.mp4={orig_info['frames']}"
        )
    if ovl_info["opened"] and csv_rows != ovl_info["frames"]:
        errors.append(
            f"CSV/video row mismatch: commands.csv={csv_rows} vs overlay.mp4={ovl_info['frames']}"
        )

    fps = orig_info["fps"] or ovl_info["fps"]
    track_count = state_counts.get("TRACK", 0)
    track_pct = (100.0 * track_count / csv_rows) if csv_rows > 0 else 0.0
    armed_track_pct = (100.0 * track_count / armed_frames) if armed_frames > 0 else 0.0
    avg_proc_ms = (sum(proc_ms_vals) / len(proc_ms_vals)) if proc_ms_vals else 0.0
    avg_wheel = (sum(wheels) / len(wheels)) if wheels else 0.0
    avg_speed = (sum(speeds) / len(speeds)) if speeds else 0.0

    summary: dict[str, Any] = {
        "ok": len(errors) == 0,
        "errors": errors,
        "record_dir": rec_dir,
        "frames": csv_rows,
        "original_frames": orig_info["frames"],
        "overlay_frames": ovl_info["frames"],
        "csv_rows": csv_rows,
        "fps": round(fps, 4),
        "original_fps": round(orig_info["fps"], 4),
        "overlay_fps": round(ovl_info["fps"], 4),
        "duration_sec": round((csv_rows / fps) if fps > 0.0 else 0.0, 3),
        "original_resolution": [orig_info["width"], orig_info["height"]],
        "overlay_resolution": [ovl_info["width"], ovl_info["height"]],
        "header": header,
        "track_pct": round(track_pct, 2),
        "armed_frames": armed_frames,
        "armed_track_pct": round(armed_track_pct, 2),
        "avg_proc_ms": round(avg_proc_ms, 2),
        "avg_wheel": round(avg_wheel, 2),
        "min_wheel": min(wheels) if wheels else None,
        "max_wheel": max(wheels) if wheels else None,
        "avg_speed": round(avg_speed, 2),
        "min_speed": min(speeds) if speeds else None,
        "max_speed": max(speeds) if speeds else None,
        "state_counts": dict(state_counts),
    }

    if strict and errors:
        raise ValueError(
            f"Race triplet verification failed for {rec_dir}:\n  - " + "\n  - ".join(errors)
        )
    return summary


def record_video_race(
    video_path: str,
    mode: str,
    record_dir: str,
    max_frames: int = 0,
    extra_args: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run a driver on ``video_path`` to record a verified Task 8 triplet into ``record_dir``.

    Parameters
    ----------
    video_path:
        Path to an input ``.mp4`` video file.
    mode:
        One of ``"white"``, ``"black"``, ``"auto"``, ``"auto_v2"``, or ``"smart"``.
    record_dir:
        Output directory where ``original.mp4``, ``overlay.mp4``, and ``commands.csv``
        will be written.
    max_frames:
        Optional positive frame cap (``0`` = process entire video).
    extra_args:
        Optional sequence of additional CLI arguments forwarded to the driver module.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from: {', '.join(VALID_MODES)}")

    abs_video = os.path.abspath(video_path)
    if not os.path.isfile(abs_video):
        raise FileNotFoundError(f"Input video not found: {abs_video}")

    abs_record_dir = os.path.abspath(record_dir)
    os.makedirs(abs_record_dir, exist_ok=True)

    src_cap = cv2.VideoCapture(abs_video)
    src_fps_raw = float(src_cap.get(cv2.CAP_PROP_FPS) or 0.0) if src_cap.isOpened() else 0.0
    src_cap.release()
    expected_fps = src_fps_raw if (math.isfinite(src_fps_raw) and src_fps_raw > 0.0) else None

    module = VALID_MODES[mode]
    cmd = [
        sys.executable,
        "-m",
        module,
        "--video",
        abs_video,
        "--no-window",
        "--record-dir",
        abs_record_dir,
    ]
    if max_frames and int(max_frames) > 0:
        cmd.extend(["--max-frames", str(int(max_frames))])
    if extra_args:
        cmd.extend(str(a) for a in extra_args)

    proc = subprocess.run(
        cmd,
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Driver '{module}' exited with code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )

    summary = verify_race_triplet(abs_record_dir, expected_fps=expected_fps, strict=True)
    summary["mode"] = mode
    summary["video_path"] = abs_video
    summary["module"] = module
    if max_frames and int(max_frames) > 0:
        summary["max_frames_requested"] = int(max_frames)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Record and verify standardized Task 8 video-driven race triplets.",
    )
    p.add_argument("--video", default=None, help="Input MP4 video path to replay through the control loop")
    p.add_argument(
        "--mode",
        choices=tuple(VALID_MODES.keys()),
        default="auto",
        help="Driver mode to run (default: auto)",
    )
    p.add_argument("--record-dir", default=None, help="Target directory for original.mp4, overlay.mp4, commands.csv")
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0 = unlimited)")
    p.add_argument("--verify", default=None, metavar="DIR", help="Verify an existing race triplet directory and exit")
    p.add_argument("--json", action="store_true", help="Print full summary dictionary as JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args, unknown = parser.parse_known_args(argv)

    if args.verify:
        summary = verify_race_triplet(args.verify, strict=True)
    else:
        if not args.video or not args.record_dir:
            parser.error("--video and --record-dir are required unless --verify is provided.")
        summary = record_video_race(
            video_path=args.video,
            mode=args.mode,
            record_dir=args.record_dir,
            max_frames=args.max_frames,
            extra_args=unknown or None,
        )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[RACE_RECORDER] OK | dir={summary['record_dir']} | "
            f"frames={summary['frames']} | fps={summary['fps']:.2f} | "
            f"track={summary['track_pct']:.1f}% (armed {summary['armed_track_pct']:.1f}%) | "
            f"proc={summary['avg_proc_ms']:.1f}ms | "
            f"wheel={summary['avg_wheel']:.1f} [{summary['min_wheel']}..{summary['max_wheel']}] | "
            f"speed={summary['avg_speed']:.1f} [{summary['min_speed']}..{summary['max_speed']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
