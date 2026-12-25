"""Day 1 physical calibration & safe braking-distance test for the RC car.

Examples::

    python training/measure_car.py
    python training/measure_car.py --interactive
    python training/measure_car.py --brake-test --speed-shift 2 --run-sec 0.8 --brake-ms 120 --brake-level 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

FIELDS = [
    ("car_width_cm", "Car width (cm)"),
    ("car_length_cm", "Car length (cm)"),
    ("camera_height_cm", "Camera height above ground (cm)"),
    ("road_width_cm", "Total road width curb-to-curb (cm)"),
    ("lane_width_cm", "Single lane width, center-dash to curb (cm)"),
    ("camera_latency_ms", "Measured camera latency from --latency-test (ms)"),
]


def load_calibration(path: str) -> dict:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    for key, _ in FIELDS:
        data.setdefault(key, None)
    data.setdefault("braking_trials", [])
    data.setdefault("notes", "")
    return data


def save_calibration(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def print_clearance_report(data: dict) -> None:
    cw = data.get("car_width_cm")
    rw = data.get("road_width_cm")
    lw = data.get("lane_width_cm")
    ch = data.get("camera_height_cm")

    print("\n--- Clearance & Lane Offset Check ---")
    if cw is None or rw is None:
        print("Need both car_width_cm and road_width_cm to compute side-by-side clearance.")
        return

    needed = 2.0 * cw
    margin = rw - needed
    lane_w = lw if (lw is not None and lw > 0) else (rw / 2.0)
    offset_cm = 0.5 * lane_w  # center of right/left lane relative to center dashes

    print(f"Car width       : {cw:.1f} cm  (two cars side-by-side = {needed:.1f} cm)")
    print(f"Road width      : {rw:.1f} cm  (lane width ~= {lane_w:.1f} cm)")
    print(f"Total margin    : {margin:+.1f} cm ({margin / 3.0:+.1f} cm per gap: left/middle/right)")
    if margin >= 3.0:
        print("Status          : PASS - comfortable side-by-side overtaking clearance.")
    elif margin >= 0.5:
        print("Status          : TIGHT - overtake only on the long straight with careful offset.")
    else:
        print("Status          : NO FIT - two cars cannot fit side-by-side inside the curbs!")

    print(f"Target lane ctr : +/-{offset_cm:.1f} cm from center dashes")
    if ch is not None and ch > 0:
        offset_ch = offset_cm / ch
        print(f"In camera hts   : right=+{offset_ch:.2f}, left=-{offset_ch:.2f} (units of camera_height)")
    else:
        print("Tip             : enter camera_height_cm to convert lane offset into GroundCamera units.")


def run_interactive(path: str) -> None:
    data = load_calibration(path)
    print("Enter each measurement in cm/ms (press Enter to keep the current value).\n")
    for key, label in FIELDS:
        cur = data.get(key)
        cur_str = f"{cur}" if cur is not None else "unset"
        while True:
            raw = input(f"  {label} [{cur_str}]: ").strip()
            if not raw:
                break
            try:
                data[key] = float(raw)
                break
            except ValueError:
                print("    Please enter a number (or press Enter to keep current value).")

    note = input(f"  Notes [{data.get('notes', '')}]: ").strip()
    if note:
        data["notes"] = note

    save_calibration(path, data)
    print(f"\nSaved calibration -> {path}")
    print_clearance_report(data)


def run_brake_test(args: argparse.Namespace) -> None:
    from modular_driver.beginner_car_control import (
        CENTER,
        THROTTLE_STOP,
        CarController,
        clamp,
    )
    from modular_driver.config import BACKUP_SPEED_STEP, THROTTLE_STRAIGHT
    from modular_driver.hardware import SafeSender

    data = load_calibration(args.calibration)
    fwd_thr = clamp(int(THROTTLE_STRAIGHT + args.speed_shift), THROTTLE_STOP, 255)
    rev_thr = clamp(int(THROTTLE_STOP - BACKUP_SPEED_STEP * args.brake_level), 0, THROTTLE_STOP)

    print("\n--- Safe Braking-Distance Test ---")
    print(f"Forward throttle: {fwd_thr} (speed_shift={args.speed_shift:+d}) for {args.run_sec:.2f} s")
    print(f"Reverse brake   : {rev_thr} (level={args.brake_level}) for {args.brake_ms} ms")
    print("Place the car on a clear straight with a tape mark at the front bumper.")
    print("Connecting to car...")

    car = CarController()
    car.stop_and_center()
    sender = SafeSender(car)
    try:
        while True:
            ans = input("\nType G + Enter to run one pulse (or Q + Enter to quit): ").strip().upper()
            if ans == "Q":
                break
            if ans != "G":
                continue

            print("Running forward...")
            t_end = time.monotonic() + max(0.1, args.run_sec)
            while time.monotonic() < t_end:
                sender.set(CENTER, fwd_thr)
                time.sleep(0.02)

            if args.brake_ms > 0:
                print(f"Braking reverse pulse ({args.brake_ms} ms)...")
                t_brk = time.monotonic() + (args.brake_ms / 1000.0)
                while time.monotonic() < t_brk:
                    sender.set(CENTER, rev_thr)
                    time.sleep(0.01)

            sender.set(CENTER, THROTTLE_STOP)
            print("STOPPED.")

            dist_raw = input("Measured stopping distance after pulse start (cm, Enter to skip): ").strip()
            if dist_raw:
                try:
                    dist_cm = float(dist_raw)
                except ValueError:
                    print("Invalid number; trial not saved.")
                    continue
                trial = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "speed_shift": args.speed_shift,
                    "fwd_throttle": fwd_thr,
                    "run_sec": args.run_sec,
                    "brake_ms": args.brake_ms,
                    "brake_level": args.brake_level,
                    "rev_throttle": rev_thr,
                    "stop_distance_cm": dist_cm,
                }
                data["braking_trials"].append(trial)
                save_calibration(args.calibration, data)
                print(f"Saved trial #{len(data['braking_trials'])} -> {args.calibration}")
    finally:
        sender.set(CENTER, THROTTLE_STOP)
        sender.close()
        print("Car stopped and connection closed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Physical calibration and braking test tool.")
    parser.add_argument("--calibration", default=DEFAULT_CAL_PATH, help="Path to calibration.json")
    parser.add_argument("--interactive", action="store_true", help="Prompt for physical measurements")
    parser.add_argument("--brake-test", action="store_true", help="Run safe forward + reverse-brake pulses")
    parser.add_argument("--speed-shift", type=int, default=2, help="Throttle shift above THROTTLE_STRAIGHT")
    parser.add_argument("--run-sec", type=float, default=0.8, help="Forward pulse duration in seconds")
    parser.add_argument("--brake-ms", type=int, default=120, help="Reverse brake pulse duration in ms (0=coast)")
    parser.add_argument("--brake-level", type=int, default=2, help="Reverse brake level (1-3)")
    args = parser.parse_args()

    if args.interactive or not args.brake_test:
        run_interactive(args.calibration)
    if args.brake_test:
        run_brake_test(args)


if __name__ == "__main__":
    main()
