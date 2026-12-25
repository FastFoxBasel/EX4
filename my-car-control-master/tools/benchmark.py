"""Automated perception + control benchmark and offline parameter-sweep tool.

Evaluates the unmodified ``modular_driver`` perception and ``LapController``
pipeline across:
  1. Real recorded RC car videos (play-mat & smart-road datasets),
  2. Closed-loop headless Play-Mat FPV simulation (``tools/sim_mat_env.py``),
  3. Optional YOLO11n ONNX object-detector CPU latency (``smart_driver/models/best.onnx``),
  4. Offline multi-parameter grid sweep (``--sweep``) scoring composite stability + speed.

Outputs structured JSON to ``my-car-control-master/tools/benchmark_results.json``.

Examples::

    python my-car-control-master/tools/benchmark.py --sweep --onnx
    python my-car-control-master/tools/benchmark.py --skip-sim --sweep
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path setup (works from either EX5/ or my-car-control-master/)
# ---------------------------------------------------------------------------
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TOOLS_DIR)          # my-car-control-master/
REPO_ROOT = os.path.dirname(PROJECT_ROOT)          # EX5/

for _p in (PROJECT_ROOT, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modular_driver.camera import prepare_frame
from modular_driver.config import (
    CENTER,
    STEER_GAIN,
    STEER_LOCK_TICKS,
    THROTTLE_STOP,
)
from modular_driver.controller import LapController
from modular_driver.perception_auto import AdaptiveDashFinder, MatColorScanner
from modular_driver.perception_auto_far import FarAdaptiveDashFinder
from modular_driver.perception_black import BlackDashFinder
from modular_driver.perception_white import WhiteDashFinder

DEFAULT_OUTPUT_JSON = os.path.join(TOOLS_DIR, "benchmark_results.json")
DEFAULT_ONNX_MODEL = os.path.join(PROJECT_ROOT, "smart_driver", "models", "best.onnx")


# ---------------------------------------------------------------------------
# Default benchmark scenarios
# ---------------------------------------------------------------------------
def default_real_scenarios() -> list[dict[str, Any]]:
    """Standard real-video benchmark suite."""
    return [
        {
            "name": "real_mat_short",
            "category": "real_video",
            "path": os.path.join(REPO_ROOT, "logs", "mat_drive_20261225_195054.mp4"),
            "mode": "auto",
            "max_frames": 0,  # full clip (116 frames)
            "description": "Real RC car mat drive clip (1920x1056 @ 25fps, full 116 frames, auto-color)",
        },
        {
            "name": "real_mat_track_300",
            "category": "real_video",
            "path": os.path.join(PROJECT_ROOT, "video", "20260629103348.mp4"),
            "mode": "white",
            "max_frames": 300,
            "description": "Real RC car coloured play-mat track (1920x1080 @ 25.02fps, first 300 frames, white mode)",
        },
        {
            "name": "real_smart_car_300",
            "category": "real_video",
            "path": os.path.join(
                PROJECT_ROOT,
                "smart_driver",
                "training",
                "raw_videos",
                "raw_car_20261221_153657.mp4",
            ),
            "mode": "auto",
            "max_frames": 300,
            "description": "Real smart-road raw video (1280x720 @ 25fps, first 300 frames, auto-color)",
        },
    ]


def default_sim_scenarios() -> list[dict[str, Any]]:
    """Standard closed-loop headless simulation benchmark suite."""
    return [
        {
            "name": "sim_white_lap",
            "category": "simulation",
            "mode": "white",
            "dark_dashes": False,
            "max_frames": 500,
            "description": "Closed-loop headless Play-Mat FPV sim (640x360 @ 25fps, 500 frames, white mode)",
        },
        {
            "name": "sim_auto_lap",
            "category": "simulation",
            "mode": "auto",
            "dark_dashes": False,
            "max_frames": 500,
            "description": "Closed-loop headless Play-Mat FPV sim (640x360 @ 25fps, 500 frames, auto color-scan)",
        },
        {
            "name": "sim_black_mat",
            "category": "simulation",
            "mode": "black",
            "dark_dashes": True,
            "max_frames": 400,
            "description": "Closed-loop headless Play-Mat FPV sim (640x360 @ 25fps, 400 frames, dark dashes / black mode)",
        },
    ]


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(
    records: list[dict[str, Any]],
    fps: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute standardized benchmark metrics from per-frame telemetry records."""
    n = len(records)
    if n == 0:
        out: dict[str, Any] = {
            "frames": 0,
            "fps": round(float(fps), 2),
            "track_pct": 0.0,
            "losses": 0,
            "non_track_frames": 0,
            "avg_chain_length": 0.0,
            "avg_chain_length_track": 0.0,
            "proc_ms_mean": 0.0,
            "proc_ms_p95": 0.0,
            "proc_ms_max": 0.0,
            "achievable_fps": 0.0,
            "steer_smoothness": 0.0,
            "full_lock_pct": 0.0,
            "wheel_mean": float(CENTER),
            "wheel_min": int(CENTER),
            "wheel_max": int(CENTER),
            "speed_mean": float(THROTTLE_STOP),
            "speed_min": int(THROTTLE_STOP),
            "speed_max": int(THROTTLE_STOP),
            "state_counts": {},
        }
        if extra:
            out.update(extra)
        return out

    states = [r["state"] for r in records]
    state_counts: dict[str, int] = {}
    for st in states:
        state_counts[st] = state_counts.get(st, 0) + 1

    track_flags = [st == "TRACK" for st in states]
    track_count = sum(track_flags)
    non_track_frames = n - track_count

    # Count tracking loss episodes (transitions from TRACK -> non-TRACK)
    losses = 0
    for i in range(1, n):
        if track_flags[i - 1] and not track_flags[i]:
            losses += 1
    if not track_flags[0]:
        losses += 1

    chains = np.array([r["n_chain"] for r in records], dtype=np.float64)
    track_chains = np.array(
        [r["n_chain"] for r, ok in zip(records, track_flags) if ok],
        dtype=np.float64,
    )
    proc_ms = np.array([r["proc_ms"] for r in records], dtype=np.float64)
    wheels = np.array([r["wheel"] for r in records], dtype=np.float64)
    speeds = np.array([r["speed"] for r in records], dtype=np.float64)

    mean_proc = float(np.mean(proc_ms))
    p95_proc = float(np.percentile(proc_ms, 95))
    max_proc = float(np.max(proc_ms))
    achievable_fps = (1000.0 / mean_proc) if mean_proc > 0 else 0.0

    if n > 1:
        delta_wheel = np.abs(np.diff(wheels))
        steer_smoothness = float(np.mean(delta_wheel))
    else:
        steer_smoothness = 0.0

    full_lock_count = int(np.sum(np.abs(wheels - CENTER) >= (STEER_LOCK_TICKS - 1)))
    full_lock_pct = 100.0 * full_lock_count / n

    result: dict[str, Any] = {
        "frames": n,
        "fps": round(float(fps), 2),
        "track_pct": round(100.0 * track_count / n, 2),
        "losses": int(losses),
        "non_track_frames": int(non_track_frames),
        "avg_chain_length": round(float(np.mean(chains)), 2),
        "avg_chain_length_track": round(
            float(np.mean(track_chains)) if len(track_chains) > 0 else 0.0, 2
        ),
        "proc_ms_mean": round(mean_proc, 2),
        "proc_ms_p95": round(p95_proc, 2),
        "proc_ms_max": round(max_proc, 2),
        "achievable_fps": round(achievable_fps, 1),
        "steer_smoothness": round(steer_smoothness, 2),
        "full_lock_pct": round(full_lock_pct, 2),
        "wheel_mean": round(float(np.mean(wheels)), 2),
        "wheel_min": int(np.min(wheels)),
        "wheel_max": int(np.max(wheels)),
        "speed_mean": round(float(np.mean(speeds)), 2),
        "speed_min": int(np.min(speeds)),
        "speed_max": int(np.max(speeds)),
        "state_counts": state_counts,
    }
    if extra:
        result.update(extra)
    return result


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Objective offline tuning score in [0, 100] balancing stability, tracking, and speed.

    Components:
      - 45% tracking reliability (``track_pct / 100``)
      - 25% steering smoothness (``1 - mean(|delta wheel|) / 25``, clipped to [0, 1])
      - 15% steering headroom / low saturation (``1 - full_lock_pct / 100``)
      - 15% forward speed (``(speed_mean - THROTTLE_STOP) / 30``, clipped to [0, 1])
    """
    track_s = float(np.clip(metrics["track_pct"] / 100.0, 0.0, 1.0))
    smooth_s = float(np.clip(1.0 - metrics["steer_smoothness"] / 25.0, 0.0, 1.0))
    lock_s = float(np.clip(1.0 - metrics["full_lock_pct"] / 100.0, 0.0, 1.0))
    speed_s = float(np.clip((metrics["speed_mean"] - THROTTLE_STOP) / 30.0, 0.0, 1.0))
    return round(100.0 * (0.45 * track_s + 0.25 * smooth_s + 0.15 * lock_s + 0.15 * speed_s), 2)


# ---------------------------------------------------------------------------
# Perception + Controller factory
# ---------------------------------------------------------------------------
def _build_finder_and_profile(
    mode: str,
    cap: cv2.VideoCapture,
    line_mode: str = "off",
    scan_max_frames: int = 45,
) -> tuple[Any, dict[str, Any]]:
    """Create the requested DashFinder; for 'auto'/'auto_far', run pre-drive color scan."""
    meta: dict[str, Any] = {"mode": mode, "line_mode": line_mode}
    if mode == "white":
        finder = WhiteDashFinder()
        finder.line_mode = line_mode
        return finder, meta
    if mode == "black":
        finder = BlackDashFinder()
        finder.line_mode = line_mode
        return finder, meta
    if mode in ("auto", "auto_far"):
        scanner = MatColorScanner()
        locked_profile = None
        scan_frames = 0
        for _ in range(scan_max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            scan_frames += 1
            res = scanner.step(frame, want_mask=False)
            if res.locked_profile is not None:
                locked_profile = res.locked_profile
                break
        # Rewind video to frame 0 so the benchmark measures the full clip cleanly
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if locked_profile is not None:
            finder = FarAdaptiveDashFinder() if mode == "auto_far" else AdaptiveDashFinder()
            finder.set_profile(locked_profile, allow_drift=True)
            finder.horizon = scanner.best_horizon
            finder.line_mode = line_mode
            meta["scan_lock_frames"] = scan_frames
            meta["locked_profile"] = locked_profile.short_label
            meta["locked_polarity"] = locked_profile.polarity
            return finder, meta

        # Fallback if video does not lock during initial scan window
        finder = WhiteDashFinder()
        finder.line_mode = line_mode
        meta["scan_lock_frames"] = scan_frames
        meta["locked_profile"] = "FALLBACK_WHITE"
        return finder, meta

    raise ValueError(f"Unsupported benchmark mode: {mode}")


# ---------------------------------------------------------------------------
# Real-video benchmark runner
# ---------------------------------------------------------------------------
def benchmark_video(
    video_path: str,
    *,
    name: str,
    mode: str = "auto",
    max_frames: int = 0,
    gain: float | None = None,
    speed_shift: int | None = None,
    line_mode: str = "off",
    description: str = "",
) -> dict[str, Any]:
    """Run perception + LapController on a recorded video and return metrics."""
    if not os.path.isfile(video_path):
        return {
            "name": name,
            "category": "real_video",
            "status": "missing",
            "path": video_path,
            "error": f"Video not found: {video_path}",
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "name": name,
            "category": "real_video",
            "status": "error",
            "path": video_path,
            "error": f"Could not open video: {video_path}",
        }

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        finder, scan_meta = _build_finder_and_profile(mode, cap, line_mode=line_mode)
        controller = LapController()
        if gain is not None:
            controller.gain = float(gain)
        if speed_shift is not None:
            controller.speed_shift = int(speed_shift)
        controller.arm(0.0)

        records: list[dict[str, Any]] = []
        idx = 0
        while True:
            if max_frames > 0 and idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            now = idx / fps
            t0 = time.perf_counter()
            prepared = prepare_frame(frame)
            finder.turn_hint = controller.turn_hint(now)
            perc = finder.find(prepared, want_mask=False)
            cmd = controller.update(perc, now)
            proc_ms = (time.perf_counter() - t0) * 1000.0

            records.append(
                {
                    "frame": idx,
                    "state": cmd.state,
                    "n_chain": int(perc.n_chain),
                    "proc_ms": proc_ms,
                    "wheel": int(cmd.steering),
                    "speed": int(cmd.throttle),
                    "curvature": float(perc.curvature),
                }
            )
            idx += 1

        extra = {
            "name": name,
            "category": "real_video",
            "status": "ok",
            "description": description,
            "source": os.path.relpath(video_path, REPO_ROOT).replace("\\", "/"),
            "resolution": f"{width}x{height}",
            "gain": round(controller.gain, 2),
            "speed_shift": int(controller.speed_shift),
            **scan_meta,
        }
        return compute_metrics(records, fps=fps, extra=extra)
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Closed-loop simulation benchmark runner (graceful integration with sim_mat_env)
# ---------------------------------------------------------------------------
def _try_import_sim_env():
    """Return sim_mat_env module if available, else None."""
    try:
        import sim_mat_env  # type: ignore

        return sim_mat_env
    except ImportError:
        return None


def benchmark_sim_scenario(
    sim_env,
    *,
    name: str,
    mode: str = "white",
    dark_dashes: bool = False,
    max_frames: int = 500,
    gain: float | None = None,
    speed_shift: int | None = None,
    line_mode: str | None = None,
    description: str = "",
    world=None,
) -> dict[str, Any]:
    """Run a closed-loop simulation scenario via ``sim_mat_env.run_sim_race``."""
    kwargs: dict[str, Any] = {
        "mode": mode,
        "frames": int(max_frames),
        "dark_dashes": bool(dark_dashes),
        "record_dir": None,
        "world": world,
    }
    if gain is not None:
        kwargs["gain"] = float(gain)
    if speed_shift is not None:
        kwargs["speed_shift"] = int(speed_shift)
    if line_mode is not None:
        kwargs["line_mode"] = line_mode

    res = sim_env.run_sim_race(**kwargs)

    frames = int(res["frames"])
    track_frames = int(res.get("track_frames", round(frames * res["track_pct"] / 100.0)))
    return {
        "name": name,
        "category": "simulation",
        "status": "ok",
        "description": description,
        "source": "my-car-control-master/tools/sim_mat_env.py",
        "resolution": "640x360",
        "mode": mode,
        "dark_dashes": bool(dark_dashes),
        "line_mode": line_mode or "off",
        "gain": round(float(gain if gain is not None else STEER_GAIN), 2),
        "speed_shift": int(speed_shift if speed_shift is not None else (8 if mode == "white" else 4)),
        "frames": frames,
        "fps": round(float(res["fps"]), 2),
        "track_pct": float(res["track_pct"]),
        "armed_track_pct": float(res.get("armed_track_pct", res["track_pct"])),
        "losses": int(res["losses"]),
        "non_track_frames": int(frames - track_frames),
        "avg_chain_length": float(res["mean_chain"]),
        "proc_ms_mean": float(res["mean_proc_ms"]),
        "proc_ms_p95": float(res["p95_proc_ms"]),
        "proc_ms_max": float(res["max_proc_ms"]),
        "achievable_fps": float(res["achievable_fps"]),
        "steer_smoothness": float(res["mean_abs_dwheel"]),
        "full_lock_pct": float(res["full_lock_pct"]),
        "wheel_mean": float(res["mean_wheel"]),
        "wheel_min": int(res["min_wheel"]),
        "wheel_max": int(res["max_wheel"]),
        "speed_mean": float(res["mean_speed_byte"]),
        "speed_min": int(res["min_speed_byte"]),
        "speed_max": int(res["max_speed_byte"]),
        "distance_m": float(res.get("distance_m", 0.0)),
        "laps": int(res.get("laps", 0)),
        "off_track_frames": int(res.get("off_track_frames", 0)),
        "mean_speed_mps": float(res.get("mean_speed_mps", 0.0)),
        "sim_realtime_x": float(res.get("sim_realtime_x", 0.0)),
    }


# ---------------------------------------------------------------------------
# Optional YOLO11n ONNX CPU latency benchmark
# ---------------------------------------------------------------------------
def benchmark_onnx_detector(
    model_path: str = DEFAULT_ONNX_MODEL,
    imgsz: int = 416,
    runs: int = 15,
) -> dict[str, Any]:
    """Benchmark smart-road YOLO11n ONNX CPU inference latency via cv2.dnn."""
    if not os.path.isfile(model_path):
        return {"status": "missing", "model": model_path}

    net = cv2.dnn.readNetFromONNX(model_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=(1, 3, imgsz, imgsz)).astype(np.float32)

    for _ in range(3):
        net.setInput(x)
        out = net.forward()

    times_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        net.setInput(x)
        out = net.forward()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(np.max(arr))

    metrics_path = os.path.join(os.path.dirname(model_path), "metrics_summary.json")
    eval_metrics = None
    if os.path.isfile(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            eval_metrics = json.load(f)

    return {
        "status": "ok",
        "model": os.path.relpath(model_path, REPO_ROOT).replace("\\", "/"),
        "size_mb": round(os.path.getsize(model_path) / 1e6, 2),
        "backend": "cv2.dnn (OPENCV/CPU)",
        "imgsz": imgsz,
        "runs": runs,
        "output_shape": list(out.shape),
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
        "latency_ms_max": round(max_ms, 2),
        "achievable_hz": round(1000.0 / mean_ms if mean_ms > 0 else 0.0, 1),
        "test_eval_metrics": eval_metrics,
    }


# ---------------------------------------------------------------------------
# Offline parameter sweep (--sweep)
# ---------------------------------------------------------------------------
def run_parameter_sweep(
    *,
    target: str = "real",
    video_path: str | None = None,
    start_frame: int = 1500,
    sim_env=None,
    sweep_frames: int = 200,
) -> dict[str, Any]:
    """Grid-sweep STEER_GAIN scale, speed_shift, and line_mode and rank by composite score."""
    gain_scales = [0.75, 1.00, 1.25]
    speed_shifts = [0, 4, 8]
    line_modes = ["off", "inside"]

    trials: list[dict[str, Any]] = []
    use_sim = (target == "sim") and (sim_env is not None)
    if video_path is None:
        video_path = os.path.join(
            PROJECT_ROOT,
            "smart_driver",
            "training",
            "raw_videos",
            "raw_car_20261221_153657.mp4",
        )

    # Pre-decode & prepare frames once for real-video sweeps (~10x faster than re-decoding 18x)
    cached_prepared: list[Any] = []
    cached_fps = 25.0
    locked_profile = None
    best_horizon = None
    if not use_sim:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open sweep video: {video_path}")
        try:
            cached_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if cached_fps <= 1.0 or cached_fps > 240.0:
                cached_fps = 25.0
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            seek_to = start_frame if (0 < start_frame < max(1, total_f - sweep_frames)) else 0
            # Run MatColorScanner at seek_to to lock the CIE Lab profile
            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
            scanner = MatColorScanner()
            for _ in range(45):
                ok, frame = cap.read()
                if not ok:
                    break
                res = scanner.step(frame, want_mask=False)
                if res.locked_profile is not None:
                    locked_profile = res.locked_profile
                    best_horizon = scanner.best_horizon
                    break
            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
            while len(cached_prepared) < sweep_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                cached_prepared.append(prepare_frame(frame))
        finally:
            cap.release()

    sim_world = sim_env.PlayMatWorld(dark_dashes=False) if use_sim else None

    for g_scale in gain_scales:
        gain_val = round(STEER_GAIN * g_scale, 2)
        for s_shift in speed_shifts:
            for l_mode in line_modes:
                label = f"g={g_scale:.2f}x ({gain_val:.1f}) | shift={s_shift:+d} | line={l_mode}"
                if use_sim:
                    m = benchmark_sim_scenario(
                        sim_env,
                        name=label,
                        mode="white",
                        dark_dashes=False,
                        max_frames=sweep_frames,
                        gain=gain_val,
                        speed_shift=s_shift,
                        line_mode=l_mode,
                        world=sim_world,
                    )
                else:
                    if locked_profile is not None:
                        finder: Any = AdaptiveDashFinder()
                        finder.set_profile(locked_profile, allow_drift=True)
                        if best_horizon is not None:
                            finder.horizon = best_horizon
                    else:
                        finder = WhiteDashFinder()
                    finder.line_mode = l_mode
                    controller = LapController()
                    controller.gain = float(gain_val)
                    controller.speed_shift = int(s_shift)
                    controller.arm(0.0)
                    recs: list[dict[str, Any]] = []
                    for idx, prep in enumerate(cached_prepared):
                        now = idx / cached_fps
                        t0 = time.perf_counter()
                        finder.turn_hint = controller.turn_hint(now)
                        perc = finder.find(prep, want_mask=False)
                        cmd = controller.update(perc, now)
                        proc_ms = (time.perf_counter() - t0) * 1000.0
                        recs.append(
                            {
                                "frame": idx,
                                "state": cmd.state,
                                "n_chain": int(perc.n_chain),
                                "proc_ms": proc_ms,
                                "wheel": int(cmd.steering),
                                "speed": int(cmd.throttle),
                                "curvature": float(perc.curvature),
                            }
                        )
                    m = compute_metrics(recs, fps=cached_fps)
                score = compute_composite_score(m)
                trials.append(
                    {
                        "gain_scale": g_scale,
                        "steer_gain": gain_val,
                        "speed_shift": s_shift,
                        "line_mode": l_mode,
                        "composite_score": score,
                        "track_pct": m["track_pct"],
                        "losses": m["losses"],
                        "steer_smoothness": m["steer_smoothness"],
                        "full_lock_pct": m["full_lock_pct"],
                        "speed_mean": m["speed_mean"],
                        "proc_ms_mean": m["proc_ms_mean"],
                    }
                )

    trials.sort(key=lambda t: (-t["composite_score"], -t["track_pct"], t["steer_smoothness"]))
    return {
        "target": "simulation" if use_sim else "real_video",
        "source": (
            "my-car-control-master/tools/sim_mat_env.py"
            if use_sim
            else f"{os.path.relpath(video_path, REPO_ROOT).replace(chr(92), '/')} (frames {start_frame}..{start_frame + len(cached_prepared) - 1})"
        ),
        "frames_per_trial": len(cached_prepared) if not use_sim else sweep_frames,
        "scoring_formula": (
            "100 * (0.45*track_ratio + 0.25*clip(1 - steer_smoothness/25, 0, 1) "
            "+ 0.15*(1 - full_lock_ratio) + 0.15*clip((speed_mean - 128)/30, 0, 1))"
        ),
        "num_trials": len(trials),
        "best_config": trials[0] if trials else None,
        "worst_config": trials[-1] if trials else None,
        "trials": trials,
    }


# ---------------------------------------------------------------------------
# Pretty console summary
# ---------------------------------------------------------------------------
def print_summary_table(scenarios: list[dict[str, Any]]) -> None:
    """Print a compact benchmark table to stdout."""
    header = (
        f"{'Scenario':22s} {'Cat':10s} {'Frames':>6s} {'FPS':>5s} {'%TRK':>6s} "
        f"{'Loss':>4s} {'Chain':>5s} {'ms(m/p95/mx)':>17s} {'aFPS':>6s} "
        f"{'Smooth':>6s} {'Lock%':>6s} {'Whl(m)':>6s} {'Spd(m)':>6s}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for s in scenarios:
        if s.get("status") != "ok":
            print(f"{s['name']:22s} {s.get('category','?'):10s}  SKIPPED/ERR: {s.get('error','')}")
            continue
        ms_str = f"{s['proc_ms_mean']:5.2f}/{s['proc_ms_p95']:5.2f}/{s['proc_ms_max']:5.2f}"
        print(
            f"{s['name']:22s} {s['category']:10s} {s['frames']:6d} {s['fps']:5.1f} "
            f"{s['track_pct']:6.1f} {s['losses']:4d} {s['avg_chain_length']:5.2f} "
            f"{ms_str:>17s} {s['achievable_fps']:6.1f} {s['steer_smoothness']:6.2f} "
            f"{s['full_lock_pct']:6.1f} {s['wheel_mean']:6.1f} {s['speed_mean']:6.1f}"
        )
    print("=" * len(header))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark modular_driver across real videos & headless Play-Mat simulation."
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write benchmark_results.json",
    )
    parser.add_argument("--skip-real", action="store_true", help="Skip real video benchmarks")
    parser.add_argument("--skip-sim", action="store_true", help="Skip simulation benchmarks")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run offline STEER_GAIN / speed_shift / line_mode parameter sweep",
    )
    parser.add_argument(
        "--sweep-target",
        choices=("real", "sim", "both"),
        default="real",
        help="Run parameter sweep on real video, simulation, or both (default: real)",
    )
    parser.add_argument(
        "--sweep-frames",
        type=int,
        default=200,
        help="Frames per trial in --sweep (default: 200)",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Also benchmark YOLO11n ONNX CPU inference latency",
    )
    args = parser.parse_args()

    sim_env = None if args.skip_sim else _try_import_sim_env()
    sim_available = sim_env is not None

    results: dict[str, Any] = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "sim_available": sim_available,
        "scenarios": [],
    }

    if not args.skip_real:
        for sc in default_real_scenarios():
            print(f"Running real-video benchmark: {sc['name']} ({sc['mode']})...")
            m = benchmark_video(
                sc["path"],
                name=sc["name"],
                mode=sc["mode"],
                max_frames=sc["max_frames"],
                description=sc["description"],
            )
            results["scenarios"].append(m)

    if not args.skip_sim:
        if sim_env is None:
            print("Note: tools/sim_mat_env.py not found yet — skipping simulation scenarios.")
        else:
            for sc in default_sim_scenarios():
                print(f"Running simulation benchmark: {sc['name']} ({sc['mode']})...")
                m = benchmark_sim_scenario(
                    sim_env,
                    name=sc["name"],
                    mode=sc["mode"],
                    dark_dashes=sc["dark_dashes"],
                    max_frames=sc["max_frames"],
                    description=sc["description"],
                )
                results["scenarios"].append(m)

    print_summary_table(results["scenarios"])

    if args.onnx:
        print("\nRunning YOLO11n ONNX CPU latency benchmark...")
        onnx_res = benchmark_onnx_detector()
        results["onnx_detector"] = onnx_res
        if onnx_res.get("status") == "ok":
            print(
                f"  ONNX {onnx_res['model']} ({onnx_res['size_mb']} MB, {onnx_res['imgsz']}px): "
                f"mean={onnx_res['latency_ms_mean']} ms, p95={onnx_res['latency_ms_p95']} ms, "
                f"~{onnx_res['achievable_hz']} Hz"
            )

    if args.sweep:
        sweeps: dict[str, Any] = {}
        if args.sweep_target in ("real", "both"):
            print(f"\nRunning offline parameter sweep on real video ({args.sweep_frames} frames/trial)...")
            sweeps["real_video"] = run_parameter_sweep(
                target="real", sweep_frames=args.sweep_frames
            )
            best = sweeps["real_video"]["best_config"]
            print(
                f"  Best real-video config: score={best['composite_score']} | "
                f"gain={best['steer_gain']} ({best['gain_scale']}x), "
                f"shift={best['speed_shift']:+d}, line={best['line_mode']} | "
                f"TRACK={best['track_pct']}%, smooth={best['steer_smoothness']}, lock={best['full_lock_pct']}%"
            )
        if args.sweep_target in ("sim", "both") and sim_env is not None:
            print(f"\nRunning offline parameter sweep on simulation ({args.sweep_frames} frames/trial)...")
            sweeps["simulation"] = run_parameter_sweep(
                target="sim", sim_env=sim_env, sweep_frames=args.sweep_frames
            )
            best = sweeps["simulation"]["best_config"]
            print(
                f"  Best simulation config: score={best['composite_score']} | "
                f"gain={best['steer_gain']} ({best['gain_scale']}x), "
                f"shift={best['speed_shift']:+d}, line={best['line_mode']} | "
                f"TRACK={best['track_pct']}%, smooth={best['steer_smoothness']}, lock={best['full_lock_pct']}%"
            )
        results["sweep"] = sweeps

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"\nSaved benchmark results -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
