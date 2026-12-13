"""Threaded command sender with heartbeat failsafe around CarController."""
from __future__ import annotations

import threading
import time

from .config import CENTER, COMMAND_STALE_SECONDS, HEARTBEAT_SECONDS, THROTTLE_STOP
from .beginner_car_control import CarController


class SafeSender:
    """Sends steering/throttle on a fixed heartbeat and stops the car if updates stall."""

    def __init__(self, controller: CarController | None) -> None:
        self._car = controller
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._cmd = (CENTER, THROTTLE_STOP)
        self._stamp = 0.0
        self.last_sent = (CENTER, THROTTLE_STOP)
        self.link_error = False
        self._thread = threading.Thread(target=self._loop, name="car-heartbeat", daemon=True)
        if self._car is not None:
            self._thread.start()

    def set(self, steering: int, throttle: int) -> None:
        with self._lock:
            self._cmd = (steering, throttle)
            self._stamp = time.monotonic()

    def _loop(self) -> None:
        while not self._shutdown.is_set():
            with self._lock:
                fresh = time.monotonic() - self._stamp <= COMMAND_STALE_SECONDS
                steering, throttle = self._cmd if fresh else (CENTER, THROTTLE_STOP)
            try:
                self._car.send_drive(steering, throttle)
                self.last_sent = (steering, throttle)
            except OSError:
                self.link_error = True
            self._shutdown.wait(HEARTBEAT_SECONDS)

    def close(self) -> None:
        self._shutdown.set()
        if self._car is not None:
            self._thread.join(timeout=1.0)
            try:
                self._car.stop_and_center()
            finally:
                self._car.close()
