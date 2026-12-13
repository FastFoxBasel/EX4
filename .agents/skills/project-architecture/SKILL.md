---
name: project-architecture
description: >-
  Architectural map, module responsibilities, hardware protocol, safety invariants,
  and Graphify query guide for the EX4 WiFi FPV RC car project. Use whenever
  exploring, modifying, debugging, or extending code under my-car-control-master/.
---

# EX4 Project Architecture (WiFi FPV RC Car)

Python control and vision-based autonomous lap-driving codebase for a WiFi FPV RC car (`Tech FPV Car`), built around an RTSP camera stream, a 16-byte UDP drive protocol, and local computer-vision dash-following drivers (zero cloud inference in the lap loop).

> **Knowledge graph:** A Graphify AST graph of the 27 Python files (`915` nodes, `2223` edges, `41` communities) is stored in `graphify-out/` (`graph.json`, `GRAPH_REPORT.md`, `graph.html`). Query it before doing broad manual searches.

---

## 1. Repository Map

The codebase under `my-car-control-master/` has two layers: **shared root hardware/telemetry utilities + legacy monoliths**, and the **refactored `modular_driver/` package** (preferred for all new development).

### Root Utilities & Entry Monoliths (`my-car-control-master/`)

| File | Role & Status |
|---|---|
| `beginner_car_control.py` | **Core hardware driver (shared).** Defines `CAR_IP`, `CONTROL_PORT`, `RTSP_URL`, `BASE_PACKET`, `CENTER`, `clamp()`, `build_packet()`, `send_drive()`, `stop_and_center()`, and `CarController`. Imported by `modular_driver/`. |
| `minimap.py` | **Shared read-only telemetry UI.** `Minimap` class rendering a live opaque bird's-eye map, state diagnostics, and post-run summary report. Never modifies control state. Imported by `modular_driver/display.py`. |
| `cuda_image_ops.py` | Optional OpenCV CUDA preprocessing (`CudaImageOps.to_hsv()`) used by root `drive_white.py` and `drive_black.py` (separate from `modular_driver/accel.py`'s OpenCL path). |
| `drive_white.py`, `drive_black.py` | Standalone monolithic white-dash / black-dash drivers (pre-refactor; mirror `modular_driver` logic in single files). |
| `mat_lap_drive.py`, `mat_lap_drive_prev.py`, `mat_lap_drive_v2.py` | Earlier monolithic lap-driver iterations (`v1` -> `prev` -> `v2` with horizon tracking, paint rejection, racing line, and recovery). Keep untouched unless comparing legacy behavior. |

### Modular Package (`my-car-control-master/modular_driver/`)

Splits perception, control, camera projection, hardware failsafe, display, and CLI runner into single-responsibility modules (~95% shared code across mat variants):

| Module | Key Symbols | Responsibility |
|---|---|---|
| `__init__.py` | Package exports | Re-exports public classes/helpers across the package. |
| `config.py` | `THROTTLE_*`, `BACKUP_*`, `FOCAL_FRACTION`, `HORIZON_*`, `STEER_*`, `NOMINAL_PERIOD`, paint thresholds | Single source of truth for all tuning constants; imports `CENTER`, `RTSP_URL`, `STEERING_MIN/MAX`, `THROTTLE_STOP/FORWARD` from `beginner_car_control.py`. |
| `models.py` | `Dash`, `Perception`, `Command` | Pure dataclasses passed between perception, `LapController`, `SafeSender`, `draw_view`, and `Minimap`. |
| `geometry.py` | `signed_angle`, `offset_polyline`, `nearest_arclength`, `point_along`, `dist_to_polyline` | Pure ground-plane (`X` right, `Z` forward) polyline and angle math. |
| `accel.py` | `enable_gpu`, `disable_gpu`, `enabled`, `to_device`, `to_host` | Optional OpenCL (`cv2.UMat`) preprocessing toggle (CPU fallback automatic). |
| `camera.py` | `GroundCamera`, `PreparedFrame`, `LatestFrame`, `prepare_frame` | Flat-ground pinhole projection (`to_ground`, `to_image`, `inside`, `set_horizon`), frame cropping/resizing, and newest-frame RTSP reader thread. |
| `perception_base.py` | `BaseDashFinder` | Shared dash pipeline: road model update, candidate blob filtering, beam-search dash chaining, horizon estimation, racing-line hug offset, and pure-pursuit curvature/target calculation. |
| `perception_white.py` | `WhiteDashFinder` | Subclass for coloured mats with white dashes: builds HSV paint masks (`curb` red, `grass` green, `sand` mustard) and rejects paint-touching blobs. |
| `perception_black.py` | `BlackDashFinder` | Subclass for white mats with black dashes: inverts frame (`cv2.bitwise_not`) and applies dark-margin thresholds. |
| `perception_auto.py` | `AdaptiveDashFinder`, `MatColorScanner`, `ColorProfile`, `ScanResult` | CIE Lab auto-calibration: scans ahead before arming, learns road & bright/dark neutral dash colours, locks `ColorProfile`, and projects frames onto the learned Lab axis. |
| `controller.py` | `LapController` | Driving state machine (`DISARMED`, `TRACK`, `COAST`, `SEEK`, `RECOVER`, `SEARCH`, `BACKUP`, `LOST`), steering slew/trim/gain, turn commitment, and 3-point backup manoeuvre. |
| `hardware.py` | `SafeSender` | Daemon heartbeat thread around `CarController`; sends `(steering, throttle)` on `HEARTBEAT_SECONDS` and automatically stops/centers if `COMMAND_STALE_SECONDS` elapses or on `close()`. |
| `display.py` | `draw_view`, `draw_ground_grid`, `create_minimap` | Main OpenCV driving HUD, calibration grid overlay, and `Minimap` instantiation. |
| `runner.py` | `DriverVariant`, `run`, `latency_test`, `parse_args`, `main` | Shared CLI entry loop, keyboard bindings, CSV logging (`logs/`), MP4 recording, and camera latency test. |
| `drive_white.py`, `drive_black.py`, `drive_auto.py` | `WHITE_VARIANT`, `BLACK_VARIANT`, `AUTO_VARIANT` | Primary CLI entry points configuring `DriverVariant` and calling `runner.main()`. |
| `simple_drive.py`, `complex_drive.py` | Thin aliases / variant entry points | `simple_drive.py` = black-dash (white mat); `complex_drive.py` = white-dash (coloured mat). |

---

## 2. Graphify Structural Insights

- **Top God Nodes (degree):** `BaseDashFinder` (40 edges, `modular_driver/perception_base.py`), `clamp()` (37 edges, `beginner_car_control.py`), `LapController` (36 edges in `modular_driver/controller.py`, plus copies in legacy monoliths), `CarController` (31 edges, `beginner_car_control.py`), `GroundCamera` (28 edges).
- **Cross-Boundary Bridges (keep in mind when refactoring):**
  - `modular_driver/hardware.py` (`SafeSender`) and `modular_driver/runner.py` (`run`) depend directly on root `beginner_car_control.py` (`CarController`).
  - `modular_driver/config.py` inserts `my-car-control-master/` onto `sys.path` so `beginner_car_control.py` and `minimap.py` resolve whether launched as a script or `-m`.
  - `modular_driver/display.py` (`create_minimap`) wraps root `minimap.py` (`Minimap`).
  - Root `drive_black.py` / `drive_white.py` use `cuda_image_ops.py` (`CudaImageOps`), whereas `modular_driver` uses `accel.py` (OpenCL).
- **Known Import Cycles:** `modular_driver/__init__.py` re-exports symbols from `camera.py`, `display.py`, `perception_base.py`, `perception_white.py`, and `perception_black.py`, creating package-level import cycles in static analysis. Import specific submodules directly inside `modular_driver/` rather than importing from `.` (`__init__.py`).

---

## 3. Architecture & Data Flow

### Per-Frame Pipeline (`modular_driver`)

```mermaid
flowchart LR
    A["LatestFrame / Video<br/>(camera.py)"] --> B["prepare_frame<br/>(crop & resize)"]
    B --> C{"MatColorScanner<br/>(drive_auto only)"}
    C -->|locked / skipped| D["*DashFinder.find()<br/>(perception_*.py)"]
    D -->|Perception| E["LapController.update()<br/>(controller.py)"]
    E -->|Command| F["SafeSender.set()<br/>(hardware.py -> CarController)"]
    E -->|Command| G["draw_view & Minimap<br/>(display.py -> minimap.py)"]
    E -.->|turn_hint next frame| D
```

### Perception Class Hierarchy

```mermaid
classDiagram
    class BaseDashFinder {
        +find(frame, want_mask) Perception
        +estimate_horizon(chain)
        #_candidates(work, hsv, cam, want_mask)
        #_build_chain(dashes, cam)
        #_pursuit(chain, cam)
    }
    BaseDashFinder <|-- WhiteDashFinder : HSV paint masks (curb/grass/sand)
    BaseDashFinder <|-- BlackDashFinder : bitwise_not + dark margins
    BaseDashFinder <|-- AdaptiveDashFinder : CIE Lab road-to-dash projection
```

---

## 4. Hardware Protocol & Safety Invariants

Never break these invariants when editing control or hardware code:

1. **Network & Packet Layout (`beginner_car_control.py`):**
   - `CAR_IP = "172.16.11.1"`, `CONTROL_PORT = 23458` (UDP), `RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"`.
   - 16-byte packet (`BASE_PACKET`): byte `9` = steering (`0..255`), byte `10` = throttle (`0..255`), byte `14` = XOR checksum of bytes `(9, 10, 11)`. Always mutate a copy via `build_packet()`.
2. **Calibrated Alignment Trim:**
   - Nominal protocol center is `0x80`, **but this car's calibrated straight-ahead is `CENTER = 0x70`** (`NOMINAL_CENTER - 4 * STEERING_STEP`). Stop/center and shutdown commands must use `CENTER`, not `0x80`.
   - `THROTTLE_STOP = 0x80`. Clamp all steering/throttle bytes inside `[0, 255]`.
3. **Heartbeat & Stale-Command Failsafe (`SafeSender`):**
   - `SafeSender` continuously resends the latest command at `HEARTBEAT_SECONDS`. If `runner.py` stalls past `COMMAND_STALE_SECONDS`, `SafeSender` automatically reverts to `(CENTER, THROTTLE_STOP)`.
   - `SafeSender.close()` stops the thread and calls `CarController.stop_and_center()` (sends stop+center 10 times over ~0.5s) before closing the socket.
4. **Live Run Arming:**
   - Live runs always start `DISARMED` (`THROTTLE_STOP`). The user must press `A` to arm (or `X`/`SPACE` to disarm, `Q`/`ESC` to quit safely). Offline `--video` runs auto-arm (in `drive_auto.py`, after `MatColorScanner` locks).

---

## 5. Quick Navigation & Running

| Task | Edit / Run |
|---|---|
| Tune speed, gains, backup, camera focal/horizon, paint thresholds | `my-car-control-master/modular_driver/config.py` |
| Change `Dash`, `Perception`, or `Command` fields | `my-car-control-master/modular_driver/models.py` |
| Change dash chaining, racing line, or pure-pursuit math | `my-car-control-master/modular_driver/perception_base.py` & `geometry.py` |
| Change mat-specific colour/paint filtering | `perception_white.py`, `perception_black.py`, or `perception_auto.py` |
| Change `TRACK`/`SEEK`/`RECOVER`/`BACKUP` state machine | `my-car-control-master/modular_driver/controller.py` |
| Change CLI flags, keybindings, or CSV/video logging | `my-car-control-master/modular_driver/runner.py` |
| Change HUD or minimap display | `modular_driver/display.py` & `my-car-control-master/minimap.py` |
| Change UDP packet protocol or IP/RTSP defaults | `my-car-control-master/beginner_car_control.py` |

### Common Commands (from `my-car-control-master/`)

```powershell
# Auto-colour driver (scans road/dash colours first, then waits for 'A')
python modular_driver/drive_auto.py

# White-dash (coloured mat) or black-dash (white mat)
python modular_driver/drive_white.py
python modular_driver/drive_black.py

# Offline video test (never sends car commands; auto-arms)
python modular_driver/drive_auto.py --video video/20260629103348.mp4

# Useful flags: --gpu (OpenCL), --no-car, --no-backup, --line racing|inside|off, --latency-test, --flex-dashes
```

---

## 6. Querying the Knowledge Graph

`graphify` is not on the default Windows `PATH` here; invoke it via `python -m graphify` from the workspace root (`EX4`):

```powershell
# Ask architectural questions via BFS/DFS traversal
python -m graphify query "How does SafeSender interact with LapController?"

# Explain a specific class or function and its connections
python -m graphify explain "BaseDashFinder"
python -m graphify explain "modular_driver/controller.py::LapController"

# Find shortest structural path between two concepts
python -m graphify path "GroundCamera" "CarController"

# Incrementally update the graph after editing Python files
python -m graphify update my-car-control-master
```

- Visual interactive graph: `graphify-out/graph.html`
- Summary & community audit: `graphify-out/GRAPH_REPORT.md`
