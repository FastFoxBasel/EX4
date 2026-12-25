# Testing Strategy & Automated Verification Suite

This document defines the multi-layer testing strategy, automated verification scripts, pass/fail criteria, and regression workflow for the autonomous WiFi RC mini car project (EX4/EX5).

---

## 1. Testing Pyramid Overview

The autonomous driving stack spans low-level UDP binary protocols, monocular pinhole geometry, classical computer-vision dash chaining, YOLOv8 ONNX object detection, behavioral state machines, synchronized triplet race recording, closed-loop simulation, and live WiFi hardware-in-the-loop (HIL) safety. To catch regressions cheaply and deterministically before placing the physical car on the track, verification is structured into **five layers**:

```mermaid
flowchart TB
    L5["Layer 5: Hardware-in-the-Loop (HIL) & Track Safety<br/>Armed/disarmed gating, SingleInstanceLock, frame-stall stop, WiFi latency"]
    L4["Layer 4: Closed-Loop Simulation Tests<br/>sim_mat_env.py headless stability + Unity Hybrid MJPEG/UDP bridge"]
    L3["Layer 3: Video-Replay & Triplet Recording Integration Tests<br/>test_race_pipeline.py + race_recorder.py (original.mp4, overlay.mp4, commands.csv)"]
    L2["Layer 2: Perception & Behavior Component Tests<br/>test_smart_stack.py + test_onnx_backend.py (YOLO, lanes, vped, curbs, 3x backup)"]
    L1["Layer 1: Unit Tests<br/>16-byte UDP packet & XOR checksum, GroundCamera, geometry, LapController failsafes"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Detailed Layer Specifications

### Layer 1: Unit Tests (`test_race_pipeline.py`)

Fast, deterministic, zero-hardware tests validating mathematical primitives, binary protocol correctness, and safety-critical controller invariants:

| Test Function | Module Under Test | What Is Verified |
| :--- | :--- | :--- |
| `test_udp_packet_and_checksum` | `modular_driver/beginner_car_control.py` | 16-byte packet structure (`0xCA 0x47 0xD5 ... 0x99`), byte offsets `[9]` (wheel) and `[10]` (speed), XOR checksum `pkt[14] == pkt[9] ^ pkt[10] ^ pkt[11]`, `[0, 255]` clamping, `BASE_PACKET` immutability, `CarController` socket dispatch & post-close `RuntimeError`. |
| `test_ground_camera_round_trip` | `modular_driver/camera.py` | `GroundCamera.to_image(X, Z)` -> `to_ground(x, y)` round-trip error `< 1e-6` on both full `1280x720` and cropped `424x92` work bands; `inside()` rejects above-horizon and out-of-frame points; `prepare_frame()` outputs exact `WORK_WIDTH=424`. |
| `test_geometry_helpers` | `modular_driver/geometry.py` | Analytical verification of `signed_angle`, `offset_polyline` (right `+` / left `-` parallel shift), `nearest_arclength`, `point_along`, and `dist_to_polyline`. |
| `test_lap_controller_safety` | `modular_driver/controller.py` | `DISARMED` always outputs `(CENTER=112, THROTTLE_STOP=128)` regardless of valid perception; armed `perc=None` (camera stall) immediately transitions to `NO FRAME` with `(112, 128)`; armed straight tracking outputs `TRACK` with valid `0..255` bytes; `disarm()` immediately resets to safe neutral. |
| `test_hardware_failsafes` | `modular_driver/hardware.py` | `SingleInstanceLock` raises `AlreadyRunningError` on concurrent acquisition and releases cleanly on exit; `SafeSender` heartbeat transmits fresh commands and automatically reverts to `(CENTER, THROTTLE_STOP)` after `COMMAND_STALE_SECONDS` (0.35 s), calling `stop_and_center()` on `close()`. |

### Layer 2: Perception & Behavior Component Tests (`test_smart_stack.py` & `test_onnx_backend.py`)

Offline component verification using real recorded RC camera videos (`raw_car_20261221_153657.mp4`, `raw_red_light_20261221_153207.mp4`) and synthetic ground-projected scenes:

| Test Suite | Target Scope | Key Assertions |
| :--- | :--- | :--- |
| `test_onnx_backend.py` | OpenCV DNN ONNX engine | Pure-Python opset-12 `Relu` numerical parity (`atol=1e-5`) and CPU inference latency benchmark. |
| `test_perception_objects` | `smart_driver/perception_objects.py` | `letterbox_bgr` geometry, Ultralytics `(1, 4+C, N)` decode + NMS, Roboflow class canonicalization, pinhole/apparent-height distance estimation, off-mat pedestrian rejection (`200.0 cm`), `ObjectTracker` EMA smoothing & negative closing velocity, false-positive car filter. |
| `test_perception_smart` | `smart_driver/perception_smart.py` | `MatColorScanner` real-video auto-lock, right/left lane offset path shift, ignore-box dash masking, un-offset straightness check for overtaking, `centerline_lateral_cm` accuracy. |
| `test_behavior` | `smart_driver/behavior.py` | 15 scenarios: red-light braking & green confirmation, pedestrian stop & clear, lead-car follow/overtake (`FOLLOW -> CHANGE_LEFT -> PASSING -> CHANGE_RIGHT -> CRUISE`), curve overtake guard, mid-overtake red-light interrupt, deadlock breaker (`OVERTAKE_BACKOFF`), YOLO dropout resilience, adjacent-lane clearance regressions, curved-road lane disambiguation, no-dash fallback, and 9-D RL observation vector finiteness. |
| `test_virtual_pedestrian` | `smart_driver/virtual_pedestrian.py` | Full 2D sprite lifecycle (`WAITING -> CROSSING -> IDLE`), non-mutating compositing, braking/stopping integration, and `STOP=OFF` pass-through. |
| `test_adaptive_road_width` | `RoadWidthEstimator` & `SmartConfig` | Width scaling (narrow/standard/wide/asymmetric), real-video curb lock (`2.0..3.8 ch`), ignore-box ray censoring, warped narrow/wide monotonicity, borderless fallback. |
| `test_white_black_smart_dispatch` | `SmartWhiteDashFinder` / `SmartBlackDashFinder` | Auto polarity dispatch (`bright` -> white finder with paint masks, `dark` -> black finder on synthetic white mat), lane offsets, road-width measurement, and ignore-box paint masking. |
| `test_curb_rejection_corner_offset_and_3x_backup` | `SmartWhiteDashFinder` & `LapController` | Rejects continuous/alternating curbs while preserving center dashes, relaxes sharp right-turn offset & falls back off curb paint, enforces `BACKUP_MAX_REPEATS == 3` inside the `drive_smart` loop. |

### Layer 3: Video-Replay & Triplet Recording Integration Tests (`test_race_pipeline.py`)

Validates the end-to-end offline video-replay pipeline (`tools/race_recorder.py`, `modular_driver/runner.py`, `smart_driver/drive_smart.py`) and enforces the **Task 8 Triplet Contract** on every recorded race folder:

1. **Required artifacts**: `original.mp4`, `overlay.mp4`, and `commands.csv` all exist and are non-empty.
2. **Exact frame-count parity**: `decoded_frames(original.mp4) == decoded_frames(overlay.mp4) == row_count(commands.csv) > 0`.
3. **Exact FPS parity**: `|fps(original.mp4) - fps(overlay.mp4)| <= 0.15` and `fps > 1.0`.
4. **CSV schema & contiguity**:
   - Leading 4 columns are strictly `time,frame,wheel,speed`.
   - `frame` is strictly contiguous `0, 1, ..., N-1`.
   - `time` is finite, non-negative, and monotonically non-decreasing.
5. **Hardware byte bounds**: Every `wheel` and `speed` entry is an integer in `[0, 255]`.

The `--check-races <races_dir>` CLI flag runs this exact validator across every `race_*` directory under `races/`.

### Layer 4: Closed-Loop Simulation Tests

Verifies that perception, control, and kinematics close the loop cleanly without human intervention:

- **Headless Python FPV Play-Mat Simulator (`tools/sim_mat_env.py`)**:
  - `test_closed_loop_sim` executes a deterministic closed-loop headless run (`120` frames @ `25.0 fps`), asserts `% TRACK >= 80.0%`, and validates the generated `original.mp4` + `overlay.mp4` + `commands.csv` triplet.
- **Unity 6 Hybrid MJPEG/UDP Bridge (`Assets/RCCar/Scripts/`)**:
  - Static and protocol verification of `FpvCameraMjpegStreamer` (HTTP MJPEG on `127.0.0.1:23459`), `RCCarUdpReceiver` (16-byte UDP listener on `127.0.0.1:23458` with XOR checksum validation and `0.40 s` timeout failsafe), and `RCCarNativeDriver` (`PythonVideoBridge` vs `NativeCSharp` toggle via hotkey `M`).
  - Because Unity Editor is not installed in headless CI, C# scripts are verified by static API/namespace review and Python-side protocol compatibility tests (UDP packet format & XOR checksum in Layer 1).

### Layer 5: Hardware-in-the-Loop (HIL) & Track Safety Tests

Mandatory manual/semi-automated checklist executed whenever deploying to the physical WiFi RC car (`172.16.11.1`):

1. **Bench-Lift Safety Check (Wheels Off Ground)**:
   - Launch driver disarmed -> verify wheels remain stationary (`DISARMED`, `wheel=112`, `speed=128`).
   - Verify `SingleInstanceLock` (`127.0.0.1:23459`) blocks a second terminal from launching a conflicting driver.
   - Arm (`A`), hold track card in front of camera, verify smooth steering direction (`A`=left, `D`=right), then disarm (`A` or `SPACE`) and confirm immediate stop.
2. **Frame-Stall & Heartbeat Failsafe Test**:
   - Disconnect or block RTSP stream (`rtsp://172.16.11.1/live/ch00_1`) while armed -> verify `LapController` transitions to `NO FRAME` within `FRAME_STALL_SECONDS` (`0.50 s`) and `SafeSender` sends `(112, 128)`.
   - Kill process with `Ctrl+C` -> verify `stop_and_center()` sends 10 stop packets over `0.5 s`.
3. **End-to-End Latency & Throughput Budget**:
   - Verify mean per-frame processing time `proc_ms < 25 ms` (target `>= 40 Hz` budget on CPU) so the `25 fps` (`40 ms`) camera loop never accumulates backlog (`CAP_PROP_BUFFERSIZE=1`).

---

## 3. Pass/Fail Criteria

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **Syntax** | `py_compile` on all modified/new `.py` files | Exit code `0`, zero syntax errors |
| **Layer 1 (Unit)** | `test_race_pipeline.py` unit tests | 5/5 `[PASS]`, round-trip error `< 1e-6`, checksum 100% exact |
| **Layer 2 (Smart Stack)** | `test_smart_stack.py` + `test_onnx_backend.py` | 7/7 `[PASS]` + ONNX Relu numerical check OK, exit code `0` |
| **Layer 3 (Triplet)** | `test_triplet_recording` + `--check-races races` | 100% frame-count parity, `|dFPS| <= 0.15`, `0..255` bounds, exit code `0` |
| **Layer 4 (Closed-Loop Sim)** | `test_closed_loop_sim` | `% TRACK >= 80.0%` over 120 headless frames + valid triplet |
| **Layer 5 (HIL Track)** | Bench-lift + stall + latency check | Immediate stop on disarm/stall, `proc_ms < 40 ms` (real-time @ 25 fps) |

---

## 4. Regression Workflow

Run the full automated verification suite from the workspace root (Windows PowerShell 5.1):

```powershell
# 1. Layer 2: Smart Road perception, behavior & ONNX backend
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\smart_driver\training\test_smart_stack.py
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\smart_driver\training\test_onnx_backend.py

# 2. Layers 1, 3, 4 + Task 8 race triplet audit
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\smart_driver\training\test_race_pipeline.py --strict --check-races races
```

Every pull request or tuning change to `modular_driver/`, `smart_driver/`, or `tools/` must pass all three commands with exit code `0` before live track testing.

---

## 5. Recorded Verification Results

All automated test suites were executed on **Python 3.15.2 / OpenCV 5.0.0** (OpenCL available, CPU ONNX DNN backend) against the finalized codebase and all 6 Task 8 race triplet directories.

### 5.1 Layer 2: `test_smart_stack.py` & `test_onnx_backend.py`

- **`test_smart_stack.py`** — **PASS (7/7, exit code `0`)**:
  - `perception_objects` — **PASS**
  - `perception_smart` — **PASS** (`locked=WHITE on DARK GREY, c=-0.71 r=0.11 l=-1.88`)
  - `behavior` — **PASS** (all 15 behavioral & regression scenarios)
  - `virtual_pedestrian` — **PASS** (`states=['CRUISE', 'APPROACH_STOP', 'BRAKING', 'STOPPED_PED', 'CRUISE']`, `phases=['WAITING', 'CROSSING', 'IDLE']`)
  - `adaptive_road_width` — **PASS** (`narrow=1.75ch < base=3.17ch < wide=3.87ch`)
  - `white_black_smart_dispatch` — **PASS** (`white_w=3.55ch, black_w=(2.27,2.23)ch`)
  - `curb_rejection_corner_offset_and_3x_backup` — **PASS** (`backups=3`)
- **`test_onnx_backend.py`** — **PASS (exit code `0`)**:
  - `[OPENCV/CPU] OK (numerical check OK) | shape=(1, 3, 16, 16) | avg=0.01 ms | p95=0.01 ms | ~113,960 Hz`

### 5.2 Layers 1, 3 & 4: `test_race_pipeline.py --strict --check-races races`

**PASS (7/7 core tests + 6/6 race triplets, exit code `0`)**:

| Layer | Test Name | Status | Measured Output |
| :--- | :--- | :--- | :--- |
| Layer 1 | `udp_packet_and_checksum` | **PASS** | 16-byte layout, clamping, XOR checksum, `CarController` socket & post-close guard |
| Layer 1 | `ground_camera_round_trip` | **PASS** | `max_err = 1.78e-15` across `1280x720` and cropped `424x92` work bands |
| Layer 1 | `geometry_helpers` | **PASS** | Exact analytical parity on all 5 helpers |
| Layer 1 | `lap_controller_safety` | **PASS** | `DISARMED`, `TRACK`, `NO FRAME` stall stop, `disarm()` neutral reset |
| Layer 1 | `hardware_failsafes` | **PASS** | `SingleInstanceLock` exclusion + `SafeSender` stale-command stop (`0.35 s`) |
| Layer 3 | `triplet_recording` | **PASS** | `frames=30`, `fps=25.0`, exact parity (`mean_wheel=120.1`, `mean_speed=129.4`) |
| Layer 4 | `closed_loop_sim` | **PASS** | `frames=120`, `fps=25.0`, **`TRACK=100.0%`** (`mean_wheel=101.4`, `mean_speed=151.5`) |

### 5.3 Task 8 Race Triplet Audit (`--check-races races`)

Every recorded race folder under [`races/`](../races/) passed strict triplet verification (exact decoded frame-count parity across `original.mp4`, `overlay.mp4`, and `commands.csv`; FPS parity within `0.15 fps`; contiguous `0..N-1` frames; monotonic timestamps; and `0..255` integer wheel/speed bytes):

| Race Folder | Status | Frames | FPS | Original Res | Overlay Res | `% TRACK` | Mean Wheel | Mean Speed |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| [`race_01_sim_white_lap`](../races/race_01_sim_white_lap/) | **PASS** | 500 | 25.00 | `640x360` | `848x880` | 100.0% | 106.4 | 153.2 |
| [`race_02_sim_auto_lap`](../races/race_02_sim_auto_lap/) | **PASS** | 500 | 25.00 | `640x360` | `848x880` | 98.0% | 107.5 | 152.7 |
| [`race_03_sim_black_mat`](../races/race_03_sim_black_mat/) | **PASS** | 400 | 25.00 | `640x360` | `848x880` | 97.5% | 108.1 | 148.0 |
| [`race_04_real_mat_short`](../races/race_04_real_mat_short/) | **PASS** | 116 | 25.00 | `1920x1056` | `848x598` | 0.0%* | 125.7 | 122.9 |
| [`race_05_real_mat_track`](../races/race_05_real_mat_track/) | **PASS** | 500 | 25.02 | `1920x1080` | `848x602` | 0.0%* | 67.6 | 127.5 |
| [`race_06_real_smart_car`](../races/race_06_real_smart_car/) | **PASS** | 350 | 25.00 | `1280x720` | `848x880` | 97.1% | 52.2 | 151.6 |

*\*Note: `race_04_real_mat_short` and `race_05_real_mat_track` are open-loop real-camera clips that exercise recovery/scanning states (`SEEK`/`COAST`/`SEARCH`/`BACKUP`); their triplet parity, timestamps, and byte-range bounds are 100% valid.*

