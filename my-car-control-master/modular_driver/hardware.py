"""Threaded command sender with heartbeat failsafe and single-instance car lock."""
from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time

from .config import CENTER, COMMAND_STALE_SECONDS, HEARTBEAT_SECONDS, THROTTLE_STOP
from .beginner_car_control import CarController

DEFAULT_LOCK_PORT = 23459
_LOCK_META_FILE = os.path.join(tempfile.gettempdir(), "my_car_control_driver.lockinfo")


class AlreadyRunningError(RuntimeError):
    """Raised when another live car driver instance already holds the car lock."""


class SingleInstanceLock:
    """Kernel-enforced single-instance lock for live car drivers.

    Binds an exclusive localhost TCP socket (``127.0.0.1:23459``). The OS kernel
    guarantees atomicity even if multiple terminals launch at the same instant,
    and automatically releases the lock if a process is killed or crashes.
    """

    def __init__(self, label: str = "car driver", port: int = DEFAULT_LOCK_PORT) -> None:
        self.label = label
        self.port = int(port)
        self._sock: socket.socket | None = None

    @staticmethod
    def _read_owner_hint() -> str:
        try:
            with open(_LOCK_META_FILE, "r", encoding="utf-8") as f:
                info = f.read().strip()
            return f" ({info})" if info else ""
        except OSError:
            return ""

    def _write_owner_hint(self) -> None:
        try:
            script = os.path.basename(sys.argv[0]) if sys.argv else self.label
            with open(_LOCK_META_FILE, "w", encoding="utf-8") as f:
                f.write(f"PID {os.getpid()}: {script} [{self.label}]")
        except OSError:
            pass

    def acquire(self) -> SingleInstanceLock:
        if self._sock is not None:
            return self
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", self.port))
            sock.listen(1)
        except OSError as exc:
            sock.close()
            owner = self._read_owner_hint()
            raise AlreadyRunningError(
                f"Another live car driver is already running{owner}. "
                f"Close the other terminal/window first so two drivers do not "
                f"send conflicting steering/throttle commands to the car."
            ) from exc
        self._sock = sock
        self._write_owner_hint()
        return self

    def release(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
            try:
                if os.path.exists(_LOCK_META_FILE):
                    os.remove(_LOCK_META_FILE)
            except OSError:
                pass

    def __enter__(self) -> SingleInstanceLock:
        return self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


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
