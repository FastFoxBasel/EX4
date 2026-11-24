"""Find the car's real steering limits -- LIFT THE CAR OFF THE GROUND FIRST.

The throttle is ALWAYS "stop" (0x80) in this script; only steering-related
bytes change.  The command is re-sent 20 times a second (like the driver), so
the car keeps listening.

Two tests:

  python steer_sweep.py steer
      Steps the steering byte from straight-ahead out to the left end (0) and
      then the right end (255).  Watch the front wheels: note the value where
      they STOP turning further.  Values past that do nothing -- that is the
      car's real limit, and STEER_LOCK_TICKS should not reach past it.

  python steer_sweep.py byte11
      Holds full left (or right) steering and steps packet byte 11 (normally
      0x80) through its range.  Byte 11 is part of the checksum like steering
      and throttle, so it is a live control channel -- possibly a steering
      trim / rate.  If the wheels turn FURTHER at some byte-11 value, that
      value can widen the steering range.  This is an experiment: stop at once
      if the servo buzzes or strains.

Keys while running:  Enter = next step,  b = back one step,  q = quit
(the car is always centred and stopped on exit).
"""
from __future__ import annotations

import socket
import sys
import threading
import time

from beginner_car_control import (
    BASE_PACKET,
    CAR_IP,
    CENTER,
    CHECKSUM_BYTE_OFFSET,
    CHECKSUM_INPUT_OFFSETS,
    CONTROL_PORT,
    STEERING_BYTE_OFFSET,
    THROTTLE_BYTE_OFFSET,
    THROTTLE_STOP,
)

STRAIGHT = CENTER - 10        # straight-ahead with your trim (DEFAULT_TRIM = -10)
STEP = 8                      # steering ticks per step
BYTE11_OFFSET = 11
BYTE11_DEFAULT = BASE_PACKET[BYTE11_OFFSET]   # 0x80


def packet(steering: int, byte11: int = BYTE11_DEFAULT) -> bytes:
    p = bytearray(BASE_PACKET)
    p[STEERING_BYTE_OFFSET] = max(0, min(255, steering))
    p[THROTTLE_BYTE_OFFSET] = THROTTLE_STOP          # never drives
    p[BYTE11_OFFSET] = max(0, min(255, byte11))
    checksum = 0
    for off in CHECKSUM_INPUT_OFFSETS:
        checksum ^= p[off]
    p[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(p)


class Sender:
    """Re-sends the current packet 20x per second until stopped."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.current = packet(STRAIGHT)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            self.sock.sendto(self.current, (CAR_IP, CONTROL_PORT))
            time.sleep(0.05)

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=1.0)
        for _ in range(10):                            # centre + stop, repeated (UDP may drop one)
            self.sock.sendto(packet(STRAIGHT), (CAR_IP, CONTROL_PORT))
            time.sleep(0.05)
        self.sock.close()


def run_steps(sender: Sender, steps: list[tuple[str, bytes]]) -> None:
    i = 0
    while 0 <= i < len(steps):
        label, pkt = steps[i]
        sender.current = pkt
        key = input(f"[{i + 1}/{len(steps)}] {label}   (Enter = next, b = back, q = quit) ").strip().lower()
        if key == "q":
            return
        i = i - 1 if key == "b" and i > 0 else i + 1


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("steer", "byte11"):
        print(__doc__)
        return
    print("LIFT THE CAR so the wheels are off the ground.  Throttle stays stopped.")
    input("Press Enter when ready... ")
    sender = Sender()
    try:
        if mode == "steer":
            left = list(range(STRAIGHT, -1, -STEP)) + ([0] if STRAIGHT % STEP else [])
            right = list(range(STRAIGHT, 256, STEP)) + ([255] if (255 - STRAIGHT) % STEP else [])
            steps = [(f"LEFT   steering byte {v:3d} (0x{v:02X}), {STRAIGHT - v:3d} ticks left of straight",
                      packet(v)) for v in left]
            steps += [(f"RIGHT  steering byte {v:3d} (0x{v:02X}), {v - STRAIGHT:3d} ticks right of straight",
                       packet(v)) for v in right]
            run_steps(sender, steps)
        else:
            side = input("Hold which full lock while sweeping byte 11?  l / r: ").strip().lower()
            steer = 0 if side == "l" else 255
            values = sorted(set(list(range(0, 256, 16)) + [255, BYTE11_DEFAULT]))
            steps = [(f"steering {steer:3d}, byte11 = {v:3d} (0x{v:02X})"
                      f"{'  <- normal value' if v == BYTE11_DEFAULT else ''}", packet(steer, v)) for v in values]
            run_steps(sender, steps)
    finally:
        print("Centring and stopping the car.")
        sender.close()


if __name__ == "__main__":
    main()
