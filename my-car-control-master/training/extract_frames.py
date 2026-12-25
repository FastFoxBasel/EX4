"""Extract diverse, sharp training frames from raw MP4 videos.

Examples::

    python training/extract_frames.py --input training/raw_videos --out training/dataset_raw
    python training/extract_frames.py --input video/20260629103348.mp4 --every 10 --max-frames 200
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np


def _collect_videos(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        videos = [
            os.path.join(path, name)
            for name in sorted(os.listdir(path))
            if name.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]
        return videos
    raise FileNotFoundError(f"Input path not found: {path}")


def _sharpness(frame_bgr: np.ndarray) -> float:
    """Laplacian variance on a 640px-wide grayscale copy."""
    h, w = frame_bgr.shape[:2]
    if w > 640:
        nh = max(1, int(round(h * 640.0 / w)))
        small = cv2.resize(frame_bgr, (640, nh), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
    """160x90 grayscale thumbnail for near-duplicate detection."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract sharp, non-duplicate frames from MP4 videos.")
    parser.add_argument("--input", required=True, help="MP4 file or directory containing MP4 files")
    parser.add_argument("--out", default="training/dataset_raw", help="Output directory for JPG frames")
    parser.add_argument("--every", type=int, default=5, help="Inspect every Nth frame (default: 5)")
    parser.add_argument("--max-frames", type=int, default=0, help="Max kept frames total, 0 = unlimited")
    parser.add_argument("--min-diff", type=float, default=3.0,
                        help="Min mean abs diff vs last kept 160x90 gray frame (default: 3.0)")
    parser.add_argument("--min-sharpness", type=float, default=25.0,
                        help="Min Laplacian variance at 640px width (default: 25.0)")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality 1-100 (default: 92)")
    parser.add_argument("--prefix", default="", help="Optional filename prefix")
    args = parser.parse_args()

    videos = _collect_videos(args.input)
    if not videos:
        print(f"No video files found in: {args.input}", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    every = max(1, int(args.every))
    max_frames = max(0, int(args.max_frames))
    quality = max(1, min(100, int(args.quality)))

    total_read = 0
    total_sampled = 0
    total_kept = 0
    skipped_dup = 0
    skipped_blur = 0

    for vpath in videos:
        if max_frames and total_kept >= max_frames:
            break
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"WARNING: Could not open video: {vpath}")
            continue
        stem = os.path.splitext(os.path.basename(vpath))[0]
        last_thumb: np.ndarray | None = None
        v_idx = 0
        try:
            while True:
                if max_frames and total_kept >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                total_read += 1
                v_idx += 1
                if (v_idx - 1) % every != 0:
                    continue
                total_sampled += 1

                th = _thumb(frame)
                if last_thumb is not None and args.min_diff > 0:
                    diff = float(np.mean(cv2.absdiff(th, last_thumb)))
                    if diff < args.min_diff:
                        skipped_dup += 1
                        continue

                if args.min_sharpness > 0:
                    sharp = _sharpness(frame)
                    if sharp < args.min_sharpness:
                        skipped_blur += 1
                        continue

                prefix = f"{args.prefix}_" if args.prefix else ""
                out_name = f"{prefix}{stem}_{v_idx:06d}.jpg"
                out_path = os.path.join(args.out, out_name)
                if cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                    last_thumb = th
                    total_kept += 1
        finally:
            cap.release()

    print(
        f"videos={len(videos)} frames_read={total_read} sampled={total_sampled} "
        f"kept={total_kept} skipped_dup={skipped_dup} skipped_blur={skipped_blur} "
        f"out_dir={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
