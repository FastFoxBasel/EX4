# Optimal Simulation Architecture & Calibration

This document specifies the **two-layer video-driven simulation architecture** designed for the EX5 Autonomous WiFi RC Mini Car project. Both simulation layers faithfully reproduce the physical RC car's sensor-to-actuator contract: **monocular roof-mounted FPV video out $\rightarrow$ unmodified Python vision & control loop $\rightarrow$ 8-bit `<wheel, speed>` steering/throttle actuation in**.

---

## 1. Design Principle: Genuine Video-in-the-Loop Parity

The physical WiFi RC mini car operates over a strict split-brain link:
1. **Eyes (Video Out):** Roof-mounted monocular camera streaming compressed frames (RTSP over WiFi on the physical car).
2. **Brain (Perception & Control):** Python `modular_driver` / `smart_driver` processing raw frames in flat-ground camera coordinates (`GroundCamera`) and running `LapController` / `BehaviorController`.
3. **Muscles (Actuation In):** 16-byte UDP control packet on port `23458` carrying 8-bit steering (`byte[9]`, center `112`, lock `±96`) and 8-bit throttle (`byte[10]`, stop `128`), protected by an XOR checksum (`byte[14] = byte[9] ^ byte[10] ^ byte[11]`) and `0xCA 0x47 0xD5 ... 0x99` framing.

To eliminate sim-to-real cheating (such as reading ground-truth spline coordinates or bypassing image processing), our simulation architecture provides **two complementary layers** that share identical track geometry, camera intrinsics, and vehicle scaling:

```mermaid
flowchart LR
    subgraph L1["Layer 1: Unity 6000.7.1f1 Hybrid 3D Simulation"]
        U_FPV["FPVCamera\n(H=0.44m, FOV=76 deg, pitch=-5 deg)"]
        U_MJPEG["FpvCameraMjpegStreamer\nHTTP MJPEG 960x540 @ 30fps\n127.0.0.1:23459"]
        U_UDP["RCCarUdpReceiver\n16-byte UDP 127.0.0.1:23458\n0.40s failsafe"]
        U_DRV["RCCarNativeDriver\nMode M: PythonVideoBridge / NativeCSharp"]
        U_PHYS["RCCarPhysicsController\nRigidbody + 4 WheelColliders\nTab: FPV / Sky Camera"]
        U_FPV --> U_MJPEG
        U_UDP --> U_DRV --> U_PHYS
        U_FPV -. "NativeCSharp mode\n(AsyncGPUReadback)" .-> U_DRV
    end

    subgraph L2["Layer 2: Python Headless FPV Play-Mat Simulator"]
        P_MAT["PlayMatWorld\n20.0m x 29.232m, 60-pt Spline\n100 px/m Texture"]
        P_CAM["Vectorized cv2.remap Pinhole\n640x360 @ 25.0 fps"]
        P_KIN["BicycleState Ackermann\nL=0.58m, 28 deg, 260 deg/s"]
        P_MAT --> P_CAM
        P_KIN --> P_CAM
    end

    subgraph CTRL["Unmodified Python Control Loop (modular_driver / smart_driver)"]
        PREP["prepare_frame + GroundCamera"]
        PERC["DashFinder / MatColorScanner\n(white, black, auto, auto_v2, smart)"]
        LC["LapController -> <wheel, speed>"]
        REC["Triplet Recorder\noriginal.mp4 + overlay.mp4 + commands.csv"]
        PREP --> PERC --> LC
        LC --> REC
    end

    U_MJPEG -- "HTTP MJPEG" --> PREP
    LC -- "16-byte UDP :23458" --> U_UDP
    P_CAM -- "Raw 640x360 BGR" --> PREP
    LC -- "<wheel, speed> bytes" --> P_KIN
```

| Layer | Primary Use Case | Physics & Rendering | Control Loop | Speed / CI |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1: Unity 6 Hybrid Simulator** | Interactive 3D visualization, 4-wheel suspension/slip physics, live FPV + overhead Sky view (`Tab`), dual C#/Python comparison (`M`) | Unity 6000.7.1f1 URP + PhysX (`Rigidbody` + 4 `WheelCollider`s + Ackermann + anti-roll + downforce) | Default: **Python Video Bridge** (`FpvCameraMjpegStreamer` + `RCCarUdpReceiver`)<br>Optional: **Native C#** (`AsyncGPUReadback` + C# port) | Real-time interactive (30 fps MJPEG stream) |
| **Layer 2: Python Headless Play-Mat FPV Simulator** (`sim_mat_env.py`) | Deterministic closed-loop CI tests, automated parameter sweeps, reproducible Task 8 race triplet generation | Exact Unity 60-point spline play-mat (2000×2923 px) + exact pinhole `cv2.remap` + Ackermann bicycle kinematics | Direct in-process call to unmodified `modular_driver` (`white`, `black`, `auto`, `auto_v2`) | Deterministic, runs on any Windows/Linux CPU without Unity installed |

---

## 2. Layer 1: Hybrid Unity 6 C# Simulation

### 2.1 Component Wiring (`SetupRCCarSimulation.cs`)
[SetupRCCarSimulation.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/Editor/SetupRCCarSimulation.cs) (`Tools/RC Simulation/Setup Hybrid RC Car Simulation`) configures `BlackBroncoRC` in `Assets/Scenes/simScene.unity` while preserving all 3D play-mat and city scenery:
- Removes only the legacy kinematic `RCCarSimController`.
- Retains and configures `RCCarPhysicsController` (`Rigidbody` mass `16 kg`, 4 AWD `WheelCollider`s, Ackermann steering, anti-roll bars, speed-squared downforce, `R` reset, `Tab` FPV/Sky camera toggle).
- Attaches and configures **`FpvCameraMjpegStreamer`** ([FpvCameraMjpegStreamer.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs), global namespace):
  - `fpvCamera = FPVCamera`
  - `listenPort = 23459` (`http://127.0.0.1:23459/stream.mjpg`)
  - `streamWidth = 960`, `streamHeight = 540`, `targetFps = 30`, `jpegQuality = 88`, `useAsyncReadback = true`, `autoStart = true`
  - **Sky-view continuity:** Because `FpvCameraMjpegStreamer` explicitly renders `fpvCamera` to its offscreen `RenderTexture` in `LateUpdate()` and restores `targetTexture`, Python continues receiving live FPV video even when the user presses `Tab` to watch the car from the overhead Sky camera.
- Attaches and configures **`RCCarUdpReceiver`** ([RCCarUdpReceiver.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs), global namespace):
  - `listenPort = 23458`, `loopbackOnly = true`, `commandTimeoutSeconds = 0.40f`
  - Validates the exact 16-byte hardware packet (`0xCA 0x47 0xD5`, XOR checksum at `byte[14]`, trailer `0x99`).
- Wires `mjpegStreamer` and `udpReceiver` onto **`RCCarNativeDriver`** ([RCCarNativeDriver.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/Native/RCCarNativeDriver.cs), `namespace RCCar.Native`), defaulting to `DriverControlMode.PythonVideoBridge`.

### 2.2 Dual Control Modes (`RCCarNativeDriver.cs`)
`RCCarNativeDriver` exposes `public enum DriverControlMode { NativeCSharp, PythonVideoBridge }`, toggleable at runtime via the **`M`** hotkey or the HUD **`Mode (M)`** button (`ToggleControlMode()`):

- **`PythonVideoBridge` (Default):**
  - Skips native C# GPU readback in `LateUpdate()` so GPU bandwidth goes solely to `FpvCameraMjpegStreamer`.
  - Reads `udpReceiver.GetSnapshot(out int steerByte, out int thrByte, out bool active, out long pkts)` every `Update()`.
  - When `active` (packet received within `0.40 s`):
    $$\text{steerNorm} = \text{clamp}\!\left(\frac{\text{steerByte} - 112}{96.0},\ -1,\ 1\right)$$
    $$v_{\text{target}} = \text{clamp}\!\left((\text{thrByte} - 128) \cdot \text{speedPerTick},\ -v_{\text{rev,max}},\ v_{\text{fwd,max}}\right)$$
    and forwards `(steerNorm, targetSpeed)` to `physicsController.SetAutonomousCommand(...)`.
  - When `!active` (timeout or disconnected): calls `physicsController.ClearAutonomousCommand()` (immediate braking failsafe) and sets state to `BRIDGE_WAIT`.
- **`NativeCSharp`:**
  - Preserves the self-contained C# `AsyncGPUReadback` $\rightarrow$ `MatColorScanner` $\rightarrow$ `AdaptiveDashFinder` $\rightarrow$ `NativeLapController` pipeline with full-screen overlay and Vision PIP.

### 2.3 Hybrid Telemetry HUD (`RCCarNativeHud.cs`)
[RCCarNativeHud.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/Native/RCCarNativeHud.cs) displays:
- Active mode header: **`MODE: PYTHON VIDEO BRIDGE`** or **`MODE: NATIVE C#`**.
- Live MJPEG stream URL, connected client count, stream FPS, and active Game View camera (`FPV` vs `SKY`).
- Live UDP link status (`ACTIVE` / `WAITING`), cumulative valid packet count, and latest `<wheel, speed>` bytes.
- Interactive **`Mode (M)`**, **`Reset (R)`**, and **`Cam (Tab)`** buttons alongside the 4-wheel PhysX telemetry cards and lap timer.

### 2.4 Unity Python Bridge Launcher (`run_unity_sim.py`)
[run_unity_sim.py](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py) resolves the canonical `my-car-control-master` package automatically when present alongside the Unity project (falling back to the local `Assets/DrivepythoonCode/modular_driver`), patches `CAR_IP`, `CONTROL_PORT`, and `RTSP_URL` to loopback without modifying any driver files, supports `--mode white|black|auto|auto_v2|smart|manual`, and forwards `--record-dir` and `--max-frames` cleanly.

```powershell
# Launch Python control loop against Unity Play Mode (PythonVideoBridge)
& "my-car-control-master\.venv\Scripts\python.exe" `
  "the simulation\mini race car project sim\Assets\DrivepythoonCode\run_unity_sim.py" `
  --mode auto --record-dir races\unity_live_run --max-frames 500
```

---

## 3. Layer 2: Headless Python Play-Mat FPV Simulator (`sim_mat_env.py`)

[sim_mat_env.py](../my-car-control-master/tools/sim_mat_env.py) implements a self-contained, deterministic closed-loop FPV simulator that runs identically on headless machines and CI pipelines without Unity Editor.

### 3.1 Play-Mat Geometry Parity (`BuildPlayMatTrack.cs`)
Every geometric constant is copied verbatim from [BuildPlayMatTrack.cs](../the%20simulation/mini%20race%20car%20project%20sim/Assets/Editor/BuildPlayMatTrack.cs):

| Parameter | Unity `BuildPlayMatTrack.cs` | Python `sim_mat_env.py` | Camera-Height Units ($H=0.44\text{ m}$) | `config.py` Reference |
| :--- | :---: | :---: | :---: | :---: |
| Mat Dimensions ($W \times L$) | $20.0\text{ m} \times 29.232\text{ m}$ | $20.0\text{ m} \times 29.232\text{ m}$ | $45.5 \times 66.4$ | Aspect $1.4616$ |
| Centerline Spline | 60 `TrackMarkersUV` closed spline | 60 `TRACK_MARKERS_UV` Catmull-Rom spline (~81.3 m loop) | ~185 cam-heights | Closed CCW loop |
| Road Width / Half-Width | $2.80\text{ m}$ / $1.40\text{ m}$ | $2.80\text{ m}$ / $1.40\text{ m}$ | Half-width $3.18$ | `ROAD_HALF_WIDTH = 3.3` |
| Dash Period | $0.764\text{ m}$ ($3.055 / 4$) | $0.764\text{ m}$ | $1.74$ | `NOMINAL_PERIOD = 1.8` |
| Dash Length $\times$ Width | $\sim 0.34\text{ m} \times 0.14\text{ m}$ | $0.35\text{ m} \times 0.14\text{ m}$ | $0.80 \times 0.32$ ($0.44P \times 0.18P$) | `DASH_LEN` $[0.20P, 0.75P]$ |
| Spawn UV | `(0.856, 0.5565)` facing `+Z` | `(0.856, 0.5565)` tangent-aligned | Straightaway ahead | Clear multi-dash start |
| Top-Down Texture | 2048 px assets | $2000 \times 2923$ px (`100 px/m`) | `PlayMatBase.png` + painted road/curbs | Also supports `--dark-dashes` |

- **Standard Play-Mat Mode:** Loads Unity's `PlayMatBase.png` surround (with procedural grass/sand fallback), paints alternating red/white rumble curbs, slate-navy asphalt (`BGR (84, 60, 48)` matching `PlayMatRoad.png`), white edge lines, crisp neutral white dashes (`BGR (242, 242, 242)`), and the start/finish checkered strip.
- **Dark-Dash Mode (`--dark-dashes`):** Renders a bright light-grey track (`BGR (218, 220, 222)`) with high-contrast charcoal dashes (`BGR (24, 24, 26)`) to exercise `BlackDashFinder` and `MatColorScanner`'s dark-polarity auto-dispatch.

### 3.2 Exact Pinhole FPV Camera Projection
The virtual camera matches both Unity's `FPVCamera` (`FOV = 76°`, `pitch = -5°`, `H = 0.44 m`) and `modular_driver`'s [camera.py](../my-car-control-master/modular_driver/camera.py) (`GroundCamera`):

- Image resolution: $640 \times 360$ at $25.0\text{ fps}$ ($\Delta t = 0.04\text{ s}$).
- Focal length:
  $$f = \text{FOCAL\_FRACTION} \cdot W = 0.36 \times 640 = 230.4\text{ px} \approx \frac{H_{\text{img}}/2}{\tan(76^\circ/2)} = 230.39\text{ px}$$
- For pixel $(u, v)$ with upward pitch $\alpha = +5^\circ$, the camera-frame ray $\mathbf{r} = ((u-c_x)/f,\ (v-c_y)/f,\ 1)$ maps to horizontal/down components:
  $$d_{\text{right}} = r_x, \qquad d_{\text{fwd}} = r_z \cos\alpha + r_y \sin\alpha, \qquad d_{\text{down}} = r_y \cos\alpha - r_z \sin\alpha$$
- Horizon row $v_h = c_y + f \tan(5^\circ) = 200.16\text{ px}$ ($0.556 \cdot H_{\text{img}}$, matching `HORIZON_FRACTION = 0.57` within one `HORIZON_STEP = 0.025`).
- Ground-plane hit tables $(X_{\text{car}}[v, u], Z_{\text{car}}[v, u]) = (H \cdot d_{\text{right}}/d_{\text{down}},\ H \cdot d_{\text{fwd}}/d_{\text{down}})$ are precomputed once at startup. Every frame transforms $(X_{\text{car}}, Z_{\text{car}})$ by `(car.x, car.y, car.yaw)` into mat texture coordinates and samples via vectorized `cv2.remap(..., cv2.INTER_LINEAR)`, compositing a realistic sky/room gradient above the horizon.

### 3.3 Ackermann Bicycle Kinematics
Every frame's 8-bit command `(wheel, speed)` from `LapController` drives a 4-substep Ackermann bicycle model matching `RCCarPhysicsController`:
- Wheelbase $L = 0.58\text{ m}$ ($0.76\text{ m} \times 0.76$ scale), max front steer $\delta_{\max} = 28^\circ$, servo slew rate $260^\circ/\text{s}$.
- Speed scaling: $0.145\text{ m/s}$ per throttle tick above `128`, clamped to $[-2.2, +4.6]\text{ m/s}$, with longitudinal acceleration/braking limits ($7.5 / 12.0\text{ m/s}^2$).
- Kinematic integration:
  $$\dot{\psi} = \frac{v}{L} \tan(\delta), \qquad \dot{x} = v \sin(\psi), \qquad \dot{y} = v \cos(\psi)$$

### 3.4 Triplet Recording & Reusable Python API
Passing `--record-dir <dir>` (and optional `--sky-video`) produces the exact Task 8 race triplet:
- `original.mp4`: raw unannotated $640 \times 360$ FPV frames @ $25.0\text{ fps}$.
- `overlay.mp4`: `draw_view(..., full_frame=raw_frame)` annotated FPV + 2D minimap @ $25.0\text{ fps}$ (exact frame parity).
- `commands.csv`: 1 row per frame `0..N-1` with exact header:
  `time,frame,wheel,speed,state,n_dashes,n_candidates,target_x,target_z,curvature,turn_ahead_deg,contrast,road_v,proc_ms,hug_offset,sim_x,sim_y,sim_yaw_deg,sim_speed_mps`
- `sky_view.mp4` *(optional)*: overhead top-down play-mat camera showing the live car pose, trajectory trail, and telemetry bar.

The reusable Python API `run_sim_race(...)` in [sim_mat_env.py](../my-car-control-master/tools/sim_mat_env.py) is directly imported by `benchmark.py` and `test_race_pipeline.py`.

---

## 4. Verification Results

All five simulator configurations were verified end-to-end against unmodified `modular_driver` (`my-car-control-master/.venv/Scripts/python.exe`, CPU mode), and the recorded 200-frame smoke triplet was validated with `race_recorder.verify_race_triplet`:

| Mode | Mat Type | Frames (Duration) | Overall `% TRACK` | Armed `% TRACK` | Losses | Off-Track | Distance | Mean Speed | Mean `proc_ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `white` (smoke + triplet) | Coloured Play-Mat | 200 (8.0 s) | **100.0%** | **100.0%** | 0 | 0 | 28.1 m | 3.50 m/s | 29.7 ms |
| `white` | Coloured Play-Mat | 500 (20.0 s) | **100.0%** | **100.0%** | 0 | 0 | 73.2 m | 3.65 m/s | 33.7 ms |
| `auto` (10-frame scan) | Coloured Play-Mat | 500 (20.0 s) | **98.0%** | **100.0%** | 0 | 0 | 71.6 m | 3.57 m/s | 37.2 ms |
| `auto_v2` (10-frame scan) | Coloured Play-Mat | 300 (12.0 s) | **96.7%** | **100.0%** | 0 | 0 | 34.4 m | 2.86 m/s | 28.6 ms |
| `auto --dark-dashes` | Light Mat / Black Dashes | 400 (16.0 s) | **97.5%** | **100.0%** | 0 | 0 | 46.5 m | 2.90 m/s | 15.6 ms |
| `black --dark-dashes` | Light Mat / Black Dashes | 300 (12.0 s) | **100.0%** | **100.0%** | 0 | 0 | 35.4 m | 2.94 m/s | 15.0 ms |

- **Color Auto-Detection Parity:** `MatColorScanner` locked `WHITE on BLUISH` in 10 frames (`0.4 s`) on the standard play-mat and `BLACK on WHITE` in 10 frames (`0.4 s`) on the `--dark-dashes` mat, automatically dispatching `WHITE_VARIANT` and `BLACK_VARIANT` respectively.
- **Triplet Integrity (`verify_race_triplet`):** `original.mp4` (`200` frames @ `25.0 fps`, `640×360`), `overlay.mp4` (`200` frames @ `25.0 fps`, `848×880`), `sky_view.mp4` (`200` frames @ `25.0 fps`, `540×790`), and `commands.csv` (`200` rows, `time = frame / 25.0`, all `wheel`/`speed` bytes in `[0, 255]`) passed with `ok: True, errors: []`.

---

## 5. Quickstart Commands

```powershell
# 1. Headless closed-loop race (white dashes) + Task 8 triplet + overhead sky video
& "my-car-control-master\.venv\Scripts\python.exe" "my-car-control-master\tools\sim_mat_env.py" `
  --mode white --frames 500 --record-dir races\race_01_sim_white_lap --sky-video

# 2. Headless closed-loop auto-color scan + drive
& "my-car-control-master\.venv\Scripts\python.exe" "my-car-control-master\tools\sim_mat_env.py" `
  --mode auto --frames 500 --record-dir races\race_02_sim_auto_lap --sky-video

# 3. Headless closed-loop dark-dash mat test (black dashes on bright mat)
& "my-car-control-master\.venv\Scripts\python.exe" "my-car-control-master\tools\sim_mat_env.py" `
  --mode auto --dark-dashes --frames 400 --record-dir races\race_03_sim_black_mat --sky-video
```

See also [SIMULATION_REVIEW.md](SIMULATION_REVIEW.md) for platform comparisons and [CONTROL_LOOP.md](CONTROL_LOOP.md) for perception and control internals.
