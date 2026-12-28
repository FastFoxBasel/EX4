# Testing Strategy & Automated Verification Suite

This document defines the multi-layer testing strategy, automated verification scripts, pass/fail criteria, and regression workflow for the autonomous WiFi RC mini car project (EX4).

---

## 1. Testing Pyramid Overview

The autonomous driving stack spans low-level UDP binary protocols, monocular pinhole geometry, classical computer-vision dash chaining, `LapController` safety state machines, synchronized triplet race recording, closed-loop simulation, and live WiFi hardware-in-the-loop (HIL) safety. To catch regressions cheaply and deterministically before placing the physical car on the track, verification is structured into **four layers**:

```mermaid
flowchart TB
    L4["Layer 4: Hardware-in-the-Loop (HIL) & Track Safety<br/>Armed/disarmed gating, SingleInstanceLock, frame-stall stop, WiFi latency"]
    L3["Layer 3: Closed-Loop Simulation Tests<br/>sim_mat_env.py headless stability + Unity 6 Hybrid MJPEG/UDP bridge"]
    L2["Layer 2: Video-Replay & Triplet Recording Integration Tests<br/>test_race_pipeline.py + race_recorder.py (original.mp4, overlay.mp4, commands.csv)"]
    L1["Layer 1: Unit Tests<br/>16-byte UDP packet & XOR checksum, GroundCamera, geometry, LapController failsafes"]

    L1 --> L2 --> L3 --> L4
```

---

## 2. Detailed Layer Specifications

### Layer 1: Unit Tests ([`test_race_pipeline.py`](../my-car-control-master/tests/test_race_pipeline.py))

Fast, deterministic, zero-hardware tests validating mathematical primitives, binary protocol correctness, and safety-critical controller invariants:

| Test Function | Module Under Test | What Is Verified |
| :--- | :--- | :--- |
| `test_udp_packet_and_checksum` | `modular_driver/beginner_car_control.py` | 16-byte packet structure (`0xCA 0x47 0xD5 ... 0x99`), byte offsets `[9]` (wheel) and `[10]` (speed), XOR checksum `pkt[14] == pkt[9] ^ pkt[10] ^ pkt[11]`, `[0, 255]` clamping, `BASE_PACKET` immutability, `CarController` socket dispatch & post-close `RuntimeError`. |
| `test_ground_camera_round_trip` | `modular_driver/camera.py` | `GroundCamera.to_image(X, Z)` -> `to_ground(x, y)` round-trip error `< 1e-6` on both full `1280x720` and cropped `424x92` work bands; `inside()` rejects above-horizon and out-of-frame points; `prepare_frame()` outputs exact `WORK_WIDTH=424`. |
| `test_geometry_helpers` | `modular_driver/geometry.py` | Analytical verification of `signed_angle`, `offset_polyline` (right `+` / left `-` parallel shift), `nearest_arclength`, `point_along`, and `dist_to_polyline`. |
| `test_lap_controller_safety` | `modular_driver/controller.py` | `DISARMED` always outputs `(CENTER=112, THROTTLE_STOP=128)` regardless of valid perception; armed `perc=None` (camera stall) immediately transitions to `NO FRAME` with `(112, 128)`; armed straight tracking outputs `TRACK` with valid `0..255` bytes; `disarm()` immediately resets to safe neutral. |
| `test_controller_wobble_and_turn_in` | `modular_driver/controller.py`, `modular_driver/perception_black.py` | Verifies straight-line full-lock `TIGHT` suppression, dynamic corner lookahead turn-in, wrong-way curvature attenuation, and curvature-rate PD damping. |
| `test_border_rejection_and_seek_ahead` | `modular_driver/perception_black.py`, `modular_driver/controller.py` | Verifies continuous solid black lane border masking (`BORDER_SOFT_MARGIN`) and uncommitted `SEEK` steering behavior within `SEEK_AHEAD_BAND`. |
| `test_hardware_failsafes` | `modular_driver/hardware.py` | `SingleInstanceLock` raises `AlreadyRunningError` on concurrent acquisition and releases cleanly on exit; `SafeSender` heartbeat transmits fresh commands and automatically reverts to `(CENTER, THROTTLE_STOP)` after `COMMAND_STALE_SECONDS` (0.35 s), calling `stop_and_center()` on `close()`. |

### Layer 2: Video-Replay & Triplet Recording Integration Tests ([`test_race_pipeline.py`](../my-car-control-master/tests/test_race_pipeline.py))

Validates the end-to-end offline video-replay pipeline ([`tools/race_recorder.py`](../my-car-control-master/tools/race_recorder.py), [`modular_driver/runner.py`](../my-car-control-master/modular_driver/runner.py)) and enforces the **Task 8 Triplet Contract** on every recorded race folder:

1. **Required artifacts**: `original.mp4`, `overlay.mp4`, and `commands.csv` all exist and are non-empty.
2. **Exact frame-count parity**: `decoded_frames(original.mp4) == decoded_frames(overlay.mp4) == row_count(commands.csv) > 0`.
3. **Exact FPS parity**: `|fps(original.mp4) - fps(overlay.mp4)| <= 0.15` and `fps > 1.0`.
4. **CSV schema & contiguity**:
   - Leading 4 columns are strictly `time,frame,wheel,speed`.
   - `frame` is strictly contiguous `0, 1, ..., N-1`.
   - `time` is finite, non-negative, and monotonically non-decreasing.
5. **Hardware byte bounds**: Every `wheel` and `speed` entry is an integer in `[0, 255]`.

The `--check-races <dir>` CLI flag runs this exact validator across triplet race directories under `race-videos/` (e.g., `race_01_sim_white_lap`, `race_02_sim_auto_lap`, `race_03_sim_black_mat`).

### Layer 3: Closed-Loop Simulation Tests

Verifies that perception, control, and kinematics close the loop cleanly without human intervention:

- **Headless Python FPV Play-Mat Simulator ([`tools/sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py))**:
  - `test_closed_loop_sim` executes a deterministic closed-loop headless run (`120` frames @ `25.0 fps`), asserts `% TRACK >= 80.0%`, and validates the generated `original.mp4` + `overlay.mp4` + `commands.csv` triplet.
- **Unity 6 Hybrid MJPEG/UDP Bridge ([`Assets/RCCar/Scripts/`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/))**:
  - Protocol verification of `FpvCameraMjpegStreamer` (HTTP MJPEG on `127.0.0.1:23459`), `RCCarUdpReceiver` (16-byte UDP listener on `127.0.0.1:23458` with XOR checksum validation and `0.40 s` timeout failsafe), and `RCCarNativeDriver` (`PythonVideoBridge` vs `NativeCSharp` toggle via hotkey `M`), paired with the prebuilt Windows executable under `the simulation/the simulation build/`.

### Layer 4: Hardware-in-the-Loop (HIL) & Track Safety Tests

Mandatory manual/semi-automated checklist executed whenever deploying to the physical WiFi RC car (`172.16.11.1`):

1. **Bench-Lift Safety Check (Wheels Off Ground)**:
   - Launch driver disarmed -> verify wheels remain stationary (`DISARMED`, `wheel=112`, `speed=128`).
   - Verify `SingleInstanceLock` (`127.0.0.1:23459`) blocks a second terminal from launching a conflicting driver.
   - Arm (`A`), hold track card in front of camera, verify smooth steering direction, then disarm (`X` or `SPACE`) and confirm immediate stop.
2. **Frame-Stall & Heartbeat Failsafe Test**:
   - Disconnect or block RTSP stream (`rtsp://172.16.11.1/live/ch00_1`) while armed -> verify `LapController` transitions to `NO FRAME` within `FRAME_STALL_SECONDS` (`0.50 s`) and `SafeSender` sends `(112, 128)`.
   - Kill process with `Ctrl+C` -> verify `stop_and_center()` sends 10 stop packets over `0.5 s`.
3. **End-to-End Latency & Throughput Budget**:
   - Verify mean per-frame processing time `proc_ms < 40 ms` (real-time at `25 fps`) so the camera loop never accumulates backlog (`CAP_PROP_BUFFERSIZE=1`).

---

## 3. Pass/Fail Criteria

| Gate | Requirement | Pass Criterion |
| :--- | :--- | :--- |
| **Syntax** | `py_compile` on all `.py` files under `my-car-control-master/` | Exit code `0`, zero syntax errors |
| **Layer 1 (Unit)** | `test_race_pipeline.py` unit tests | 7/7 `[PASS]`, round-trip error `< 1e-6`, checksum 100% exact |
| **Layer 2 (Triplet)** | `test_triplet_recording` + `--check-races` | 100% frame-count parity, `|dFPS| <= 0.15`, `0..255` bounds, exit code `0` |
| **Layer 3 (Closed-Loop Sim)** | `test_closed_loop_sim` | `% TRACK >= 80.0%` over 120 headless frames + valid triplet |
| **Layer 4 (HIL Track)** | Bench-lift + stall + latency check | Immediate stop on disarm/stall, `proc_ms < 40 ms` (real-time @ 25 fps) |

---

## 4. Regression Workflow

Run the full automated verification suite from the `EX4` workspace root (Windows PowerShell 5.1):

```powershell
# Layers 1, 2, 3 (core unit, triplet integration & closed-loop sim tests)
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tests\test_race_pipeline.py --strict

# Audit a Task 8 race triplet folder under race-videos/
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tests\test_race_pipeline.py --strict --check-races race-videos\race_01_sim_white_lap
```

Every change to `modular_driver/` or `tools/` must pass this command with exit code `0` before live track testing.

---

## 5. Recorded Verification Results

All automated tests were executed on **Python 3.15.2 / OpenCV 5.0.0** against the finalized EX4 codebase and all **4** Task 8 race triplet directories.

### 5.1 Recorded Baseline: Layers 1–3 (`test_race_pipeline.py --strict`)

Recorded baseline on **Python 3.15.2 / OpenCV 5.0.0** (subsequently extended with `test_controller_wobble_and_turn_in` and `test_border_rejection_and_seek_ahead`, bringing Layer 1 to 7 unit tests):

| Layer | Test Name | Status | Measured Output |
| :--- | :--- | :--- | :--- |
| Layer 1 | `udp_packet_and_checksum` | **PASS** | 16-byte layout, clamping, XOR checksum, `CarController` socket & post-close guard |
| Layer 1 | `ground_camera_round_trip` | **PASS** | `max_err = 1.78e-15` across `1280x720` and cropped `424x92` work bands |
| Layer 1 | `geometry_helpers` | **PASS** | Exact analytical parity on all 5 helpers |
| Layer 1 | `lap_controller_safety` | **PASS** | `DISARMED`, `TRACK`, `NO FRAME` stall stop, `disarm()` neutral reset |
| Layer 1 | `hardware_failsafes` | **PASS** | `SingleInstanceLock` exclusion + `SafeSender` stale-command stop (`0.35 s`) |
| Layer 2 | `triplet_recording` | **PASS** | `frames=30`, `fps=25.0`, exact parity (`mean_wheel=119.2`, `mean_speed=129.4`) |
| Layer 3 | `closed_loop_sim` | **PASS** | `frames=120`, `fps=25.0`, **`TRACK=100.0%`** (`mean_wheel=101.4`, `mean_speed=151.5`) |

### 5.2 Task 8 Race Triplet Audit & Real-Car Verification Videos ([`race-videos/`](../race-videos/))

All 4 original Task 8 race triplet folders passed strict triplet verification (exact decoded frame-count parity across `original.mp4`, `overlay.mp4`, and `commands.csv`; FPS parity within `0.15 fps`; contiguous `0..N-1` frames; monotonic timestamps; and `0..255` integer wheel/speed bytes). Following verification, the `races/` directory was renamed to [`race-videos/`](../race-videos/), `race_04_real_mat_2laps` was consolidated into `original-with-overlay.mp4` + `commands.csv`, and [`Race_05_final`](../race-videos/Race_05_final/) was added as dual-angle real-car black-dash verification footage:

| Race Folder | Format | Status | Frames | FPS | Resolution | `% TRACK` | Mean Wheel | Mean Speed |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| [`race_01_sim_white_lap`](../race-videos/race_01_sim_white_lap/) | 3-file triplet | **PASS** | 500 | 25.00 | `640x360` / `848x880` | 100.0% | 106.4 | 153.2 |
| [`race_02_sim_auto_lap`](../race-videos/race_02_sim_auto_lap/) | 3-file triplet | **PASS** | 500 | 25.00 | `640x360` / `848x880` | 98.0% | 107.5 | 152.7 |
| [`race_03_sim_black_mat`](../race-videos/race_03_sim_black_mat/) | 3-file triplet | **PASS** | 400 | 25.00 | `640x360` / `848x880` | 97.5% | 108.1 | 148.0 |
| [`race_04_real_mat_2laps`](../race-videos/race_04_real_mat_2laps/) | Consolidated video + CSV | **PASS** | 1,761 | 30.00 | `1920x1080` | 17.4%* | 83.4 | 136.9 |
| [`Race_05_final`](../race-videos/Race_05_final/) | Dual-angle real-car MP4s | **Verified** | 1,794 / 1,723 | 30.00 | `1280x720` / `848x478` | 81% live HUD | Auto (`inside`) | AutoSpd `+8..+12` |

*\*Note: `race_04_real_mat_2laps` packages the 58.7 s (`1,761`-frame) real-car 2-lap white-dash milestone (`Lap 1: 27 s`, `Lap 2: 31 s`) as `original-with-overlay.mp4` + `commands.csv`. Because the source is a live cockpit/HUD screen capture (`Mat lap drive (auto-color)`), open-loop re-run perception hits pre-baked overlays and exercises scanning/recovery (`SCANNING`/`TRACK`/`SEEK`/`SEARCH`/`BACKUP`); its frame parity, timestamps, and byte-range bounds are 100% valid. `Race_05_final` adds synchronized `Overhead_View.mp4` (`57.42 s`) and compressed `Overlay_view.mp4` (`59.80 s`, `61.73 MB`) verifying continuous autonomous driving on the real black-dash white tabletop mat.*
