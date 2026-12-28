# Autonomous WiFi FPV RC Mini Car — Dash-Following & Hybrid Simulation (EX4)

An end-to-end autonomous driving, computer-vision perception, and multi-mode simulation platform for a low-cost WiFi FPV RC mini car. It automatically detects whether your track has **white dashes** or **black dashes**, runs on a standard laptop CPU with only Python + OpenCV + NumPy, and includes a zero-install 3D Windows simulator.

---

## Quick Start (Choose One)

### Option A — Try the 3D Simulator Right Away (Zero Install, Windows)
No Python or Unity Editor required:
1. Double-click [`run_simulation.bat`](run_simulation.bat) in the repository root.
2. Press **`M`** to switch to standalone autonomous C# driving (no Python needed).
3. Press **`Tab`** to switch between the roof FPV camera and overhead Sky view, **`R`** to reset the car, and **`H`** to toggle the HUD.

### Option B — Drive the Real RC Car (3 Steps)
1. **Install Python packages once** (Python 3.9+):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Connect to the car's WiFi** (`172.16.11.1`) and start the auto-color driver:
   ```powershell
   python main.py
   ```
   *(Or just double-click [`run_car.bat`](run_car.bat) on Windows.)*
3. **Drive safely:** Wait ~1 second for the header to lock onto your mat's colors, then click the window and press **`A`** to drive, **`X`** or **`Space`** to stop, and **`Q`** to quit.

### Option C — Test Without a Car (Offline Video Replay)
After running `pip install -r requirements.txt`:
```powershell
python main.py --video race-videos/race_01_sim_white_lap/original.mp4
```

*(Everything below documents the full engineering design, hardware protocol, simulation layers, and advanced CLI tools.)*

---

## 1. Problem Statement & Motivation

Low-cost consumer WiFi FPV RC cars (~7 cm × 3 cm) ship with **no onboard autonomy, wheel encoders, IMU, or LiDAR**. They expose only:

1. A compressed, monocular **RTSP FPV video stream** (`rtsp://172.16.11.1/live/ch00_1`) mounted ~4.0 cm above the ground.
2. A reverse-engineered, **fire-and-forget 16-byte UDP control interface** on port `23458` carrying raw steering and throttle bytes.

### Core Engineering Challenges
- **Monocular Geometry & Latency:** Turning a low-mounted, wide-FOV camera feed (~20 ms camera latency) into metrically meaningful ground-plane coordinates (`GroundCamera` pinhole projection in camera-height units) while keeping end-to-end frame processing fast enough for closed-loop control at 20–25 Hz.
- **Appearance Diversity on Printed Play-Mats:** Detecting and chaining centre dashes reliably across both **white-dash colored play-mats** (with distracting painted curbs, grass, and sand) and **black-dash white mats**, without manual mode selection (`MatColorScanner` in CIE Lab colour space).
- **Tight Corners & Lost-Line Recovery:** Maintaining track lock through sharp 90° bends, committing to turns when dashes leave the narrow FOV, rejecting faint border-line gaps, and executing automatic three-point `BACKUP` manoeuvres when off-track.
- **Safe, Reproducible Iteration:** Physical RC testing is bottlenecked by battery life, WiFi interference, and manual car resets. High-fidelity 3D simulation (Unity 6) and fast headless Python simulation enable repeatable regression testing, hyperparameter sweeps, and side-by-side benchmarking before deploying to hardware.

---

## 2. Project Scope

- **Final Real-Car Milestones:**
  - **White-Dash Colored Play-Mat ([`race-videos/race_04_real_mat_2laps/`](race-videos/race_04_real_mat_2laps/)):** Completed **2 consecutive autonomous laps** on the real large printed play-mat in **58 s total** (**Lap 1: 27 s**, **Lap 2: 31 s**) running `Mat lap drive (auto-color)` locked to `White On Purplish` (`Gain 126 [21%]`, `Boost 6`, `Speed +6`, `Backup 3x`, `Steady On`).
  - **Black-Dash White Play-Mat ([`race-videos/Race_05_final/`](race-videos/Race_05_final/)):** Dual-angle final verification (`Overhead_View.mp4` + compressed 61.7 MB `Overlay_view.mp4`) capturing ~60 s of continuous autonomous driving on the real white tabletop mat with black centre dashes and solid black borders (`Black On Light Grey`, `Track 81%`, `Boost 6`, `Speed +8..+12`, `AutoSpd On`, `Line inside`, `Backup off`).

### In-Scope
- **Real RC Car Autonomous Driving (`my-car-control-master/modular_driver/`):**
  - Root entry point ([`main.py`](main.py)) launching the CIE Lab auto-color driver ([`drive_auto.py`](my-car-control-master/modular_driver/drive_auto.py)), plus explicit white-dash ([`drive_white.py`](my-car-control-master/modular_driver/drive_white.py)), black-dash ([`drive_black.py`](my-car-control-master/modular_driver/drive_black.py)), and manual keyboard teleoperation ([`beginner_car_control.py`](my-car-control-master/modular_driver/beginner_car_control.py)).
  - Shared `LapController` state machine (`TRACK`, `RECOVER`, `SEEK`, `COAST`, `SEARCH`, `BACKUP`, `LOST`) with curvature-rate PD damping, straight-road full-lock suppression, vision-driven `AUTO_SPEED`, and `SafeSender` 20 Hz heartbeat with stall failsafe and `SingleInstanceLock`.
- **Hybrid Unity 6 3D Simulation (`the simulation/mini race car project sim/`):**
  - **Python Video Bridge Mode (Default):** Streams Unity's `FPVCamera` as HTTP MJPEG (`http://127.0.0.1:23459/stream.mjpg`) and consumes unmodified 16-byte UDP packets on `127.0.0.1:23458` via [`run_unity_sim.py`](my-car-control-master/tools/run_unity_sim.py), while allowing `Tab` switching between FPV and overhead Sky views.
  - **Native C# Mode (`M` key):** Self-contained Unity `6000.7.1f1` simulation with `Rigidbody` + 4 `WheelCollider` AWD physics (`RCCarPhysicsController`), `AsyncGPUReadback` native vision/control (`RCCarNativeDriver`), and an in-Unity HUD (`RCCarNativeHud`), plus a prebuilt Windows standalone executable under `the simulation/the simulation build/`.
- **Headless Python FPV Play-Mat Simulator ([`my-car-control-master/tools/sim_mat_env.py`](my-car-control-master/tools/sim_mat_env.py)):**
  - Deterministic, headless synthetic play-mat renderer (matching Unity's exact 60-marker spline) + Ackermann bicycle kinematic loop driving the exact `modular_driver` perception and `LapController` code for fast automated testing, sweeps, and Task 8 race triplets.
- **Open-Loop Video Replay & Task 8 Race Recording ([`my-car-control-master/tools/race_recorder.py`](my-car-control-master/tools/race_recorder.py), [`race-videos/`](race-videos/)):**
  - Replaying recorded footage (`--video`) and capturing strictly synchronized `original.mp4`, `overlay.mp4`, and `commands.csv` race triplets at exact source FPS.
- **Benchmarking, Testing & Engineering Documentation ([`docs/`](docs/)):**
  - Complete EX4 deliverables covering SRS, simulation review, optimal simulation design, control loop analysis, calibration/benchmarking, testing strategy, races catalog, and final conclusion.

### Out-of-Scope
- Full-scale road vehicles, outdoor public-road navigation, or regulatory vehicle compliance.
- Modifying the RC car's embedded firmware or adding onboard hardware sensors (LiDAR, IMU, wheel encoders, GPS).
- Multi-car V2V/V2I communication or coordinated swarm racing on physical hardware.
- Deep-learning urban object detection (traffic lights, pedestrians, multi-lane overtaking) and Reinforcement Learning policy deployment (reserved for future extension beyond EX4).

---

## 3. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Sources["Environment / Vehicle Sources"]
        RealCar["Real WiFi RC Car\n(RTSP 172.16.11.1 + UDP :23458)"]
        UnitySim["Unity 6 Hybrid Sim\n(MJPEG :23459 + UDP :23458\nOR Native C# WheelColliders)"]
        PySim["Headless Python FPV Sim\n(tools/sim_mat_env.py)"]
        Replay["Recorded Video\n(--video *.mp4)"]
    end

    subgraph Capture["Frame Acquisition & Geometry"]
        FrameIn["LatestFrame / VideoCapture /\nAsyncGPUReadback"]
        Prep["prepare_frame\n(Crop below horizon -> WORK_WIDTH=424)"]
        CamModel["GroundCamera\n(Flat-ground pinhole X, Z in ch)"]
    end

    subgraph Perception["Perception Stack"]
        Scanner["MatColorScanner\n(CIE Lab white/black polarity)"]
        DashFinder["Dash Finder\n(White / Black + Border Mask / Adaptive)"]
    end

    subgraph Control["Control & Safety Loop"]
        LapCtrl["LapController FSM\n(TRACK, RECOVER, SEEK, COAST,\nSEARCH, BACKUP, LOST)"]
        Sender["SafeSender (20 Hz Heartbeat)\n+ SingleInstanceLock (:23459)"]
    end

    subgraph Outputs["Actuation & Recording"]
        UdpOut["16-Byte UDP Drive Packet\n(0xCA 0x47 0xD5 ... XOR 0x99)"]
        PhysOut["Sim Physics Step\n(Unity AWD / Python Ackermann)"]
        HudRec["HUD / Minimap & Race Recorder\n(--record-dir -> race-videos/)"]
    end

    RealCar --> FrameIn
    UnitySim --> FrameIn
    PySim --> Prep
    Replay --> FrameIn

    FrameIn --> Prep --> CamModel
    CamModel --> Scanner --> DashFinder
    DashFinder --> LapCtrl
    LapCtrl --> Sender

    Sender --> UdpOut
    UdpOut --> RealCar
    UdpOut --> UnitySim
    Sender --> PhysOut
    PhysOut --> PySim
    PhysOut --> UnitySim

    DashFinder --> HudRec
    LapCtrl --> HudRec
```

---

## 4. Hardware & Network Protocol Summary

All physical hardware constants are defined in [`modular_driver/beginner_car_control.py`](my-car-control-master/modular_driver/beginner_car_control.py) and [`modular_driver/config.py`](my-car-control-master/modular_driver/config.py).

### Network & Safety Endpoints

| Parameter | Value | Notes |
| --- | --- | --- |
| `CAR_IP` | `172.16.11.1` | Car WiFi AP IP address |
| `CONTROL_PORT` | `23458` (UDP) | Fire-and-forget 16-byte drive commands |
| `RTSP_URL` | `rtsp://172.16.11.1/live/ch00_1` | Low-delay UDP RTSP (`fflags;nobuffer\|max_delay;0\|flags;low_delay`, 1 decode thread) |
| `HEARTBEAT_SECONDS` | `0.05` s (20 Hz) | `SafeSender` background transmit cadence |
| `COMMAND_STALE_SECONDS` | `0.35` s | Auto-reverts to `(CENTER, THROTTLE_STOP)` if vision loop stalls |
| `DEFAULT_LOCK_PORT` | `23459` (TCP `127.0.0.1`) | `SingleInstanceLock` prevents two live drivers from sending conflicting commands |

### 16-Byte UDP Drive Packet Layout

Base template (`BASE_PACKET`):
```text
ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99
```

| Byte Offset | Constant / Field | Value / Range | Description |
| --- | --- | --- | --- |
| `0..2` | Header | `0xCA 0x47 0xD5` | Fixed protocol header |
| `3..7` | Reserved | `0x00` | Zero padding |
| `8` | Frame tag | `0x66` | Fixed protocol byte |
| `9` | `STEERING_BYTE_OFFSET` | `0..255` (`0x40`–`0xC0`) | Steering command; `NOMINAL_CENTER = 128 (0x80)`, calibrated **`CENTER = 112 (0x70)`**, `STEER_LOCK_TICKS = 96` |
| `10` | `THROTTLE_BYTE_OFFSET` | `0..255` | Throttle command; **`THROTTLE_STOP = 128 (0x80)`**, `THROTTLE_FORWARD = 138 (0x8A)`, `THROTTLE_STRAIGHT = 144 (0x90)`, `THROTTLE_BACKWARD = 118 (0x76)` |
| `11` | Constant | `0x80` | Included in XOR checksum |
| `12..13` | Reserved | `0x00` | Zero padding |
| `14` | `CHECKSUM_BYTE_OFFSET` | `b[9] ^ b[10] ^ b[11]` | Bitwise XOR checksum over bytes `9`, `10`, and `11` |
| `15` | Trailer | `0x99` | Fixed end-of-packet marker |

### Camera & Track Geometry Constants (`modular_driver/config.py`)
- **Camera intrinsics:** `WORK_WIDTH = 424 px`, `FOCAL_FRACTION = 0.36`, `HORIZON_FRACTION = 0.57` (online pitch tracking within `[0.48, 0.68]` every `25` frames in steps of `0.025`).
- **Dimensionless play-mat scale (in camera-height units `ch`):** `NOMINAL_PERIOD = 1.8 ch`, `ROAD_HALF_WIDTH = 3.3 ch`, `LOOKAHEAD = 2.0 * P` (`LOOKAHEAD_CORNER = 2.75 * P`), `HUG_INSIDE = 0.85 * P`, `MAX_RANGE = 5.2 * P`.
- **Black-dash defaults (`BLACK_VARIANT` in [`drive_black.py`](my-car-control-master/modular_driver/drive_black.py)):** `gain=114.0 (19%)`, `turn_boost=6`, `speed_shift=8`, `auto_speed=True` (`8..12`), `steady_speed=True` (coupled ON whenever `auto_speed` is enabled), `line_mode="inside"`, `backup_enabled=False` (`backup_speed=3` if toggled on at runtime), solid black border masking.

---

## 5. Simulation Modes Overview

The project supports three complementary simulation and verification modes so algorithms can be tested at every fidelity level:

| Mode | Location | Physics & Rendering | Vision & Control Path | Best Used For |
| --- | --- | --- | --- | --- |
| **1a. Unity 6 Python Video Bridge (Default)** | `Assets/RCCar/Scripts/` + [`my-car-control-master/tools/run_unity_sim.py`](my-car-control-master/tools/run_unity_sim.py) | Unity `6000.7.1f1`, `Rigidbody` + 4 `WheelCollider` AWD Ackermann physics (`RCCarPhysicsController`), **`Tab`** FPV/Sky camera toggle | `FpvCameraMjpegStreamer` (`http://127.0.0.1:23459/stream.mjpg`) -> unmodified Python `modular_driver` -> 16-byte UDP (`127.0.0.1:23458`, `RCCarUdpReceiver`) | Hardware-in-the-loop style validation of exact Python code in 3D |
| **1b. Unity 6 Native C# Sim (`M` key)** | `the simulation/mini race car project sim/` (`Assets/Scenes/simScene.unity`) | Same Unity `6000.7.1f1` 4-WheelCollider AWD physics, anti-roll bars & speed-squared downforce | Zero-Python, zero-network `AsyncGPUReadback` -> `RCCarNativeDriver` (`MatColorScanner`, `AdaptiveDashFinder`, `NativeLapController`) + `RCCarNativeHud` | Smooth 3D visual demos, suspension/grip testing, standalone builds |
| **2. Headless Python Play-Mat FPV Sim** | [`my-car-control-master/tools/sim_mat_env.py`](my-car-control-master/tools/sim_mat_env.py) | Fast Ackermann bicycle model + vectorized `cv2.remap` pinhole play-mat FPV frames (standard & `--dark-dashes`) | Direct in-process `modular_driver` perception (`WhiteDashFinder` / `BlackDashFinder` / `AdaptiveDashFinder`) & `LapController` | Deterministic CI tests, parameter sweeps, fast lap benchmarking |
| **3. Open-Loop Video Replay & Race Recorder** | [`my-car-control-master/tools/race_recorder.py`](my-car-control-master/tools/race_recorder.py) & `--video` CLI flag | Recorded MP4 footage (`race-videos/*/original.mp4` or external `.mp4`) | Runs live perception, steering/throttle telemetry, and HUD overlays; exports synchronized MP4/CSV race triplets to [`race-videos/`](race-videos/) | Perception regression checks, Task 8 race catalog generation |

---

## 6. Repository Structure & Advanced CLI Commands

### Repository Layout

```text
EX4/
├── README.md                                  # Quick start, project overview, scope, protocol & reference (Task 1)
├── requirements.txt                           # Python dependencies (opencv-python, numpy)
├── main.py                                    # Main entry point (launches modular_driver/drive_auto.py)
├── run_car.bat                                # Windows double-click launcher for main.py (auto-uses .venv if present)
├── run_simulation.bat                         # Portable Windows double-click launcher for the 3D Unity simulator
├── docs/                                      # EX4 engineering documentation (Tasks 2–9)
│   ├── SRS.md
│   ├── SIMULATION_REVIEW.md
│   ├── OPTIMAL_SIMULATION.md
│   ├── CONTROL_LOOP.md
│   ├── TRAINING_AND_BENCHMARK.md
│   ├── TESTING_STRATEGY.md
│   ├── RACES_CATALOG.md
│   └── CONCLUSION.md
├── race-videos/                               # Task 8 verified race triplets, real-car runs, benchmark JSON & log audit
│   ├── race_01_sim_white_lap/                 # original.mp4 + overlay.mp4 + commands.csv
│   ├── race_02_sim_auto_lap/
│   ├── race_03_sim_black_mat/
│   ├── race_04_real_mat_2laps/                # Real-car 2-lap white-dash milestone (original-with-overlay.mp4 + commands.csv)
│   ├── Race_05_final/                         # Real-car black-dash final verification (Overhead_View.mp4 + Overlay_view.mp4)
│   ├── benchmark_results.json
│   └── historical_logs_audit.csv
├── logs/
│   └── archive/                               # Archived real-car driving CSV telemetry (124 mat_drive runs)
├── my-car-control-master/
│   ├── modular_driver/                        # Real-car & sim dash-following driver package
│   │   ├── beginner_car_control.py            # 16-byte UDP protocol, CarController & manual drive
│   │   ├── config.py                          # Shared tuning constants & thresholds
│   │   ├── camera.py                          # GroundCamera pinhole model, prepare_frame, LatestFrame
│   │   ├── hardware.py                        # SafeSender 20 Hz heartbeat & SingleInstanceLock
│   │   ├── perception_{base,white,black,auto}.py
│   │   ├── controller.py                      # LapController FSM + PD damping + auto-speed + backup manoeuvre
│   │   ├── runner.py                          # Main loop, CLI, hotkeys, logging, --record-dir & DriveTimer
│   │   ├── drive_{auto,white,black}.py
│   │   └── display.py / minimap.py / tuning_panel.py / accel.py
│   ├── tools/                                 # Headless simulator, Unity launcher, recorder, benchmark & audit
│   │   ├── sim_mat_env.py                     # Headless Python Play-Mat FPV simulator
│   │   ├── run_unity_sim.py                   # Unity 6 Hybrid Bridge Python launcher
│   │   ├── race_recorder.py                   # Open-loop replay & Task 8 race triplet recorder/verifier
│   │   ├── benchmark.py                       # Real-video & sim benchmark + --sweep harness
│   │   └── audit_logs.py                      # Non-destructive historical CSV log auditor
│   └── tests/
│       └── test_race_pipeline.py              # Unit, triplet integration, closed-loop sim & race audit suite
└── the simulation/
    ├── mini race car project sim/             # Unity 6 (6000.7.1f1) 3D simulation project
    │   └── Assets/
    │       ├── Scenes/simScene.unity          # Main play-mat & city simulation scene
    │       ├── RCCar/Scripts/                 # Hybrid Bridge (FpvCameraMjpegStreamer, RCCarUdpReceiver)
    │       ├── RCCar/Scripts/Native/          # Native C# Sim (RCCarNativeDriver, RCCarPhysicsController, RCCarNativeHud)
    │       └── Editor/                        # Auto-setup & track/prefab builders
    └── the simulation build/                  # Prebuilt Windows standalone Unity simulator (.exe)
```

### Advanced CLI Commands (Windows PowerShell)

First install dependencies once from the repository root (`EX4/`):
```powershell
# Optional: create and activate a virtual environment first
# python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### 1. Autonomous Dash-Following (Real Car over WiFi)
Connect your PC to the RC car's WiFi network (`172.16.11.1`), then run:
```powershell
# Recommended default: root entry point (forwards all flags to modular_driver/drive_auto.py)
python main.py

# Or invoke individual driver modules directly
python my-car-control-master/modular_driver/drive_auto.py
python my-car-control-master/modular_driver/drive_white.py
python my-car-control-master/modular_driver/drive_black.py
```

#### 2. Offline Video Replay (No Car Required)
```powershell
python main.py --video race-videos/race_01_sim_white_lap/original.mp4
```

#### 3. Manual RC Car Control (Baseline Protocol Check)
```powershell
python my-car-control-master/modular_driver/beginner_car_control.py
```

#### 4. Unity 6 Hybrid Simulation
- **Standalone Build or Unity Editor:** Double-click [`run_simulation.bat`](run_simulation.bat) (or run `the simulation\the simulation build\mini race car project sim.exe`, or open `the simulation/mini race car project sim/` in Unity `6000.7.1f1`, load `Assets/Scenes/simScene.unity`, and press **Play**). Press **`Tab`** to switch between FPV and Sky Overview cameras, **`M`** to toggle `PythonVideoBridge` / `NativeCSharp`, **`H`** for the HUD panel, and **`R`** to reset.
- **Python Video Bridge Mode:** With Unity running in `PythonVideoBridge` mode (default), connect the Python driver:
```powershell
python my-car-control-master/tools/run_unity_sim.py --mode auto
```

#### 5. Headless Python Play-Mat FPV Simulator, Race Recorder, Benchmark & Tests
```powershell
# Headless closed-loop play-mat race with Task 8 triplet output
python my-car-control-master/tools/sim_mat_env.py --mode auto --frames 500 --record-dir race-videos/race_custom_sim

# Open-loop video replay triplet recorder & verifier
python my-car-control-master/tools/race_recorder.py --video race-videos/race_01_sim_white_lap/original.mp4 --mode auto --record-dir race-videos/race_custom_video

# Run automated simulation benchmark and closed-loop parameter sweep
python my-car-control-master/tools/benchmark.py --sweep --sweep-target sim --output race-videos/benchmark_results.json

# Run full automated test suite + strict Task 8 race triplet audit (on a 3-file triplet folder)
python my-car-control-master/tests/test_race_pipeline.py --strict --check-races race-videos/race_01_sim_white_lap
```

---

## 7. Deliverable Index

| Task | Deliverable | Description |
| --- | --- | --- |
| Task 1 | [`README.md`](README.md) | Problem definition, project scope, architecture, UDP/RTSP protocol, simulation modes & quickstart |
| Task 2 | [`docs/SRS.md`](docs/SRS.md) | Software Requirements Specification (functional, non-functional, hardware & interface requirements) |
| Task 3 | [`docs/SIMULATION_REVIEW.md`](docs/SIMULATION_REVIEW.md) | Review and trade-off analysis of 8 simulation environments and approaches |
| Task 4 | [`docs/OPTIMAL_SIMULATION.md`](docs/OPTIMAL_SIMULATION.md) | Design and justification of the selected hybrid Unity 6 + Headless Python simulation architecture |
| Task 5 | [`docs/CONTROL_LOOP.md`](docs/CONTROL_LOOP.md) | Perception geometry, dash chaining, `LapController` FSM, PD damping, auto-speed & safety heartbeat |
| Task 6 | [`docs/TRAINING_AND_BENCHMARK.md`](docs/TRAINING_AND_BENCHMARK.md) | Classical calibration, CIE Lab auto-scan, offline parameter sweeps & quantitative driving benchmarks |
| Task 7 | [`docs/TESTING_STRATEGY.md`](docs/TESTING_STRATEGY.md) | Unit, triplet integration, simulation-in-the-loop, and physical hardware verification strategy |
| Task 8 | [`docs/RACES_CATALOG.md`](docs/RACES_CATALOG.md) & [`race-videos/`](race-videos/) | Catalog of verified autonomous race triplets, real-car runs, and historical real-car telemetry audit |
| Task 9 | [`docs/CONCLUSION.md`](docs/CONCLUSION.md) | Synthesis of results, lessons learned, limitations, and future work |
