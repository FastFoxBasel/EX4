"""Unity simulation launcher for Assets/DrivepythoonCode/modular_driver.

Connects the unmodified physical RC car Python code to Unity's simScene by
redirecting:
  - RTSP_URL     -> Unity FPVCamera MJPEG stream (http://127.0.0.1:23459/stream.mjpg)
  - CAR_IP/PORT  -> Unity UDP drive packet receiver (127.0.0.1:23458)

By default, modes white/auto/auto_v2 render the full-resolution camera frame
behind the detection overlays while keeping perception on the original 424-px
working band. Pass --lowres-view to display the 424-px work band like the
original physical car UI.

Zero files inside modular_driver/ are modified, so physical car operation
remains completely unchanged.

Usage examples:
    python run_unity_sim.py --mode white
    python run_unity_sim.py --mode white --lowres-view
    python run_unity_sim.py --mode auto
    python run_unity_sim.py --mode auto_v2
    python run_unity_sim.py --mode smart
    python run_unity_sim.py --mode manual
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from urllib.parse import urlparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_driver_root() -> str:
    """Locate the canonical my-car-control-master root containing modular_driver/."""
    cur = SCRIPT_DIR
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "modular_driver")):
            return cur
        candidate = os.path.join(cur, "my-car-control-master")
        if os.path.isdir(os.path.join(candidate, "modular_driver")):
            return candidate
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return SCRIPT_DIR


DRIVER_ROOT = _resolve_driver_root()
if DRIVER_ROOT not in sys.path:
    sys.path.insert(0, DRIVER_ROOT)
if SCRIPT_DIR != DRIVER_ROOT and SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)


def wait_for_stream(url: str, timeout_s: float = 8.0) -> bool:
    """Wait until Unity's local MJPEG TCP port accepts connections."""
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    deadline = time.monotonic() + timeout_s
    announced = False
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            if not announced:
                print(f"[UNITY-SIM] Waiting for Unity FPVCamera stream at {url} ...")
                announced = True
            time.sleep(0.25)
    return False


def apply_unity_patches(host: str, udp_port: int, stream_url: str) -> None:
    """Redirect modular_driver network endpoints to the local Unity simulation."""
    from modular_driver import beginner_car_control, config, runner

    beginner_car_control.CAR_IP = host
    beginner_car_control.CONTROL_PORT = int(udp_port)
    beginner_car_control.RTSP_URL = stream_url
    config.RTSP_URL = stream_url
    runner.RTSP_URL = stream_url


def install_hires_view(enabled: bool) -> None:
    """Pre-downsample wide frames for perception and optionally show full-res video.

    Frames wider than 640 px are shrunk to 640 px wide with cv2.INTER_AREA before
    prepare_frame so distant dashes don't alias under 3x INTER_LINEAR shrinking.
    When ``enabled`` is True, the original full-resolution frame is passed as
    ``full_frame`` to draw_view so the OpenCV window stays crisp.
    """
    import threading
    from collections import deque
    import cv2
    from modular_driver import runner

    orig_prepare = runner.prepare_frame
    orig_draw = runner.draw_view
    lock = threading.Lock()
    recent: deque = deque(maxlen=8)  # (prepared.work, raw_frame)

    def prepare_and_remember(frame, *a, **kw):
        det_frame = frame
        if frame is not None and getattr(frame, "ndim", 0) >= 2 and frame.shape[1] > 640:
            new_h = max(1, int(round(frame.shape[0] * (640.0 / float(frame.shape[1])))))
            det_frame = cv2.resize(frame, (640, new_h), interpolation=cv2.INTER_AREA)
        prepared = orig_prepare(det_frame, *a, **kw)
        if enabled:
            with lock:
                recent.append((prepared.work, frame))
        return prepared

    def draw_with_full_frame(perc, *a, **kw):
        if kw.get("full_frame") is None and perc is not None and getattr(perc, "cam", None) is not None:
            raw = None
            with lock:
                for work, frm in reversed(recent):
                    if work is perc.work:
                        raw = frm
                        break
                if raw is None and recent:
                    raw = recent[-1][1]
            if raw is not None:
                kw["full_frame"] = raw
        return orig_draw(perc, *a, **kw)

    runner.prepare_frame = prepare_and_remember
    if enabled:
        runner.draw_view = draw_with_full_frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run modular_driver against the Unity simScene RC car."
    )
    parser.add_argument(
        "--mode",
        choices=("white", "black", "auto", "auto_v2", "smart", "manual"),
        default="white",
        help="Which driver entry point to run (default: white).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Unity host IP (default: 127.0.0.1).")
    parser.add_argument("--udp-port", type=int, default=23458, help="Unity UDP drive port (default: 23458).")
    parser.add_argument(
        "--stream-url",
        default="http://127.0.0.1:23459/stream.mjpg",
        help="Unity FPVCamera MJPEG stream URL (default: http://127.0.0.1:23459/stream.mjpg).",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=8.0,
        help="Seconds to wait for Unity MJPEG stream before starting (default: 8.0).",
    )
    parser.add_argument(
        "--lowres-view",
        action="store_true",
        help="Show the detector's 424-px work band like the original physical car UI.",
    )
    parser.add_argument(
        "--record-dir",
        default=None,
        help="Forward --record-dir <dir> to save synchronized original.mp4, overlay.mp4, commands.csv.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Forward --max-frames <N> to stop automatically after N frames.",
    )
    args, forwarded = parser.parse_known_args()

    if args.record_dir is not None:
        forwarded = [*forwarded, "--record-dir", args.record_dir]
    if args.max_frames is not None:
        forwarded = [*forwarded, "--max-frames", str(args.max_frames)]

    print(
        f"[UNITY-SIM] DriverRoot={DRIVER_ROOT} | Mode={args.mode} | "
        f"UDP -> {args.host}:{args.udp_port} | Eyes <- {args.stream_url}"
    )

    offline_video = "--video" in forwarded
    if not offline_video and not wait_for_stream(args.stream_url, timeout_s=args.wait_timeout):
        print(
            "[UNITY-SIM] Warning: Unity stream did not respond yet. "
            "Make sure simScene is in Play Mode inside Unity."
        )

    apply_unity_patches(args.host, args.udp_port, args.stream_url)
    if args.mode in ("white", "black", "auto", "auto_v2"):
        install_hires_view(not args.lowres_view)

    # Forward any remaining CLI arguments cleanly to the target driver
    sys.argv = [os.path.join(SCRIPT_DIR, "run_unity_sim.py"), *forwarded]

    if args.mode == "white":
        from modular_driver import drive_white
        print("[UNITY-SIM] Press 'A' in the OpenCV window to arm and drive! ('X' stop, 'Q' quit)")
        drive_white.main(drive_white.WHITE_VARIANT)
    elif args.mode == "black":
        from modular_driver import drive_black
        print("[UNITY-SIM] Press 'A' in the OpenCV window to arm and drive! ('X' stop, 'Q' quit)")
        drive_black.main(drive_black.BLACK_VARIANT)
    elif args.mode == "auto":
        from modular_driver import drive_auto
        print("[UNITY-SIM] Wait for color lock, then press 'A' in the OpenCV window to arm! ('X' stop, 'Q' quit)")
        drive_auto.main(drive_auto.AUTO_VARIANT)
    elif args.mode == "auto_v2":
        from modular_driver import drive_auto_v2
        print("[UNITY-SIM] Wait for color lock, then press 'A' in the OpenCV window to arm! ('X' stop, 'Q' quit)")
        drive_auto_v2.main()
    elif args.mode == "smart":
        try:
            from smart_driver import drive_smart
        except ImportError:
            from modular_driver import drive_smart
        drive_smart.RTSP_URL = args.stream_url
        print("[UNITY-SIM] Wait for color lock, then press 'A' in the OpenCV window to arm! ('X' stop, 'Q' quit)")
        drive_smart.run(drive_smart.parse_args())
    elif args.mode == "manual":
        from modular_driver import beginner_car_control
        print("[UNITY-SIM] Manual keyboard mode: W/S throttle, A/D steer, C center, SPACE/X stop, Q quit.")
        beginner_car_control.main()


if __name__ == "__main__":
    main()
