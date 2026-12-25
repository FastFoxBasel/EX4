# Software Requirements Specification (SRS)
## Autonomous WiFi FPV RC Mini-Car Control & Simulation Framework

| Metadata | Value |
| :--- | :--- |
| **Standard** | IEEE Std 830-1998 (Adapted) |
| **Document ID** | `EX5-SRS-001` |
| **Version** | `1.0` |
| **System** | Autonomous WiFi FPV RC Mini-Car (`modular_driver`, `smart_driver`, Unity 6 & Python FPV Simulators) |
| **Status** | Grounded in repository implementation |

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional, external interface, and non-functional requirements for the **Autonomous WiFi FPV RC Mini-Car Control & Simulation Framework**. It establishes a single engineering baseline grounded directly in the repository's Python autonomous driving stack (`my-car-control-master/modular_driver/`, `my-car-control-master/smart_driver/`), offline tooling (`my-car-control-master/tools/`), and Unity 6 / Python FPV simulation environments (`the simulation/mini race car project sim/`).

The intended audience includes project developers, calibration and machine-learning engineers, QA/verification engineers, and course evaluators.

### 1.2 Scope
The software system transforms a low-cost, off-the-shelf WiFi-controlled RC mini-car (equipped with a roof-mounted monocular FPV camera streaming RTSP video and accepting 16-byte UDP drive packets) into an autonomous road-following and traffic-aware vehicle. The system encompasses:

1. **Classical Vision & Control Stack (`modular_driver/`)**: Real-time flat-ground pinhole projection, centre-dash segmentation and beam-search chaining, CIE Lab auto-color calibration, pure-pursuit steering with dynamic gain and racing-line offsets, vision-driven automatic speed control, local rolling 2D dash memory, and three-point backup recovery.
2. **Smart-Road Perception & Behavior Stack (`smart_driver/`)**: Asynchronous CPU-based YOLO ONNX object detection (`car`, `pedestrian`, `light_red`, `light_green`), greedy IoU tracking, calibrated pinhole/apparent-height distance estimation, adaptive road-width measurement, right/left lane keeping, traffic-light/pedestrian active braking, autonomous car overtaking, and an AR 2D virtual crossing pedestrian injector.
3. **Simulation Environments**:
   - A **Unity 6 URP 3D Hybrid Simulation** (`the simulation/mini race car project sim/`) exposing an HTTP MJPEG FPV stream (`127.0.0.1:23459`) and a 16-byte UDP receiver (`127.0.0.1:23458`) identical to the physical car's wire protocol, alongside an optional Native C# driver mode.
   - A **Headless Python FPV Play-Mat Simulator** (`my-car-control-master/tools/sim_mat_env.py`) rendering deterministic `640×360` @ `25.0 fps` perspective FPV frames with closed-loop Ackermann kinematics for automated testing, benchmarking, and standardized race recording.
4. **Standardized Race Recording & Verification (`tools/race_recorder.py`, `smart_driver/training/`)**: Synchronized triplet recording (`original.mp4`, `overlay.mp4`, `commands.csv` at exact original video FPS), offline parameter benchmarking, historical log auditing, and multi-layer automated test suites.

### 1.3 Definitions, Acronyms, and Abbreviations

| Term / Acronym | Definition |
| :--- | :--- |
| **ch** | **Camera height** — dimensionless ground-plane distance unit equal to the camera's physical elevation above the mat (`4.0 cm` in `calibration.json`, `0.44 m` in Unity/sim scale). |
| **CIE Lab** | Perceptually uniform colour space (`L*` lightness, `a*` green–red, `b*` blue–yellow; OpenCV 8-bit encoding `[0..255]`, neutral chroma at `a=128, b=128`). |
| **EMA** | Exponential Moving Average used for temporal smoothing of steering, road brightness, object tracks, and road width. |
| **FPV** | First-Person View — video feed from the car's roof-mounted monocular camera. |
| **FSM** | Finite State Machine (`LapController` low-level tracking/recovery FSM; `BehaviorController` high-level traffic/overtaking FSM). |
| **HIL** | Hardware-in-the-Loop testing with the physical WiFi RC car. |
| **IoU** | Intersection-over-Union bounding-box overlap metric. |
| **MJPEG** | Motion JPEG HTTP multipart stream (`multipart/x-mixed-replace; boundary=frame`). |
| **NMS** | Non-Maximum Suppression applied to YOLO bounding-box predictions. |
| **ONNX** | Open Neural Network Exchange format loaded locally via OpenCV DNN (`cv2.dnn.readNetFromONNX`). |
| **P** | `NOMINAL_PERIOD = 1.8` camera heights — nominal longitudinal centre-to-centre spacing between consecutive road dashes. |
| **PCA** | Principal Component Analysis (2×2 ground-plane covariance eigendecomposition) used to extract dash length, thickness, elongation, and orientation `(ux, uz)`. |
| **RTSP** | Real Time Streaming Protocol (`rtsp://172.16.11.1/live/ch00_1`). |
| **RTM** | Requirements Traceability Matrix. |
| **SSAA** | Supersample Anti-Aliasing (`supersample = 2` in Unity `FpvCameraMjpegStreamer`). |
| **UDP** | User Datagram Protocol — fire-and-forget transport for 16-byte RC actuation packets. |
| **YOLO** | You Only Look Once (YOLOv8 / YOLO11) single-stage object detector. |

### 1.4 References
- [CONTROL_LOOP.md](./CONTROL_LOOP.md) — Detailed control-loop architecture, math, and `--record-dir` triplet specification.
- [SIMULATION_REVIEW.md](./SIMULATION_REVIEW.md) — Comparative review of autonomous RC simulation platforms.
- [OPTIMAL_SIMULATION.md](./OPTIMAL_SIMULATION.md) — Hybrid Unity 6 + Headless Python FPV simulation architecture and calibration.
- [TRAINING_AND_BENCHMARK.md](./TRAINING_AND_BENCHMARK.md) — YOLO training pipeline, calibration workflow, and simulation vs. real benchmarks.
- [TESTING_STRATEGY.md](./TESTING_STRATEGY.md) — Multi-layer testing pyramid and verification results.
- [RACES_CATALOG.md](./RACES_CATALOG.md) — Standardized race triplets catalog and historical log audit.

### 1.5 Overview
Section 2 describes the system perspective, operating modes, user classes, constraints, and assumptions. Section 3 specifies all external interfaces (video input, UDP actuation, race recording, and operator UI/keybindings). Section 4 enumerates Functional Requirements (`FR-01`–`FR-20`). Section 5 defines Non-Functional Requirements (`NFR-01`–`NFR-10`). Section 6 provides the Requirements Traceability Matrix mapping every requirement to exact source files and verification tests.

---

## 2. Overall Description

### 2.1 Product Perspective
The system follows a **unified video-driven closed-loop architecture**: whether connected to the physical WiFi RC car, the Unity 6 3D simulator, the headless Python FPV simulator, or an offline `.mp4` recording, the exact same perception and control pipeline consumes raw FPV video frames and emits 8-bit `<wheel, speed>` actuation commands.

```mermaid
flowchart LR
    subgraph Sources ["Video Sources"]
        RC_CAM["Physical RC Car<br/>RTSP 172.16.11.1"]
        U_CAM["Unity 6 FPVCamera<br/>HTTP MJPEG :23459"]
        PY_SIM["Python FPV Sim<br/>sim_mat_env.py (640x360)"]
        MP4["Offline Video<br/>--video .mp4"]
    end

    subgraph Core ["Unified Python Control Loop"]
        PREP["prepare_frame + GroundCamera"]
        PERC["DashFinder (White/Black/Auto/Smart)<br/>+ Optional YOLO ONNX Thread"]
        CTRL["LapController FSM<br/>+ Optional BehaviorController FSM"]
        REC["Triplet Recorder (--record-dir)<br/>original.mp4 + overlay.mp4 + commands.csv"]
        UI["Unified Cockpit UI (display.py)<br/>Video + Minimap + Telemetry + Footer"]
    end

    subgraph Sinks ["Actuation & Logging"]
        UDP_RC["Physical Car UDP :23458<br/>16-byte @ 20 Hz (SafeSender)"]
        UDP_U["Unity RCCarUdpReceiver :23458<br/>4-Wheel PhysX / Ackermann"]
        SIM_KIN["Python Ackermann Kinematics"]
    end

    RC_CAM --> PREP
    U_CAM --> PREP
    PY_SIM --> PREP
    MP4 --> PREP
    PREP --> PERC --> CTRL
    CTRL --> UDP_RC
    CTRL --> UDP_U
    CTRL --> SIM_KIN
    CTRL --> UI
    CTRL --> REC
```

### 2.2 Operating Modes

| Mode | Entry Point | Description |
| :--- | :--- | :--- |
| **`white`** | [`modular_driver/drive_white.py`](../my-car-control-master/modular_driver/drive_white.py) | Coloured toy-mat driver (`WhiteDashFinder`, `WHITE_VARIANT`). Detects white centre dashes while masking red curbs, green grass, and mustard sand. Defaults: `gain = 0.21 * 600 = 126.0`, `turn_boost = 6.0`, `speed_shift = 8`, `steady_speed = True`, `line_mode = "off"`. |
| **`black`** | [`modular_driver/drive_black.py`](../my-car-control-master/modular_driver/drive_black.py) | White-mat driver (`BlackDashFinder`, `BLACK_VARIANT`). Inverts each frame (`cv2.bitwise_not`) and applies additive dark margins (`DARK_LO_MARGIN=70`, `DARK_HI_MARGIN=110`) to detect black centre dashes without hue filtering. |
| **`auto`** | [`modular_driver/drive_auto.py`](../my-car-control-master/modular_driver/drive_auto.py) | Pre-drive CIE Lab colour scanner (`MatColorScanner`, `AUTO_VARIANT`). Scans the path ahead to classify bright vs. dark neutral dashes, locks after 10/15 confirmation votes, and dispatches `WHITE_VARIANT` or `BLACK_VARIANT` logic automatically before waiting for operator arming (`A`). |
| **`auto_v2`** | [`modular_driver/drive_auto_v2.py`](../my-car-control-master/modular_driver/drive_auto_v2.py) | Enhanced standalone auto-color variant (`AdaptiveDashFinderV2` + `LapControllerV2`). Tightens straight-line lateral float (`0.15*P`), actively recenters when off-centre (`>0.35*P`), relaxes sharp-corner chaining for 90° bends, and improves `RECOVER -> SEEK` and `TIGHT` full-lock rescue while preserving identical speed/throttle logic. |
| **`smart`** | [`smart_driver/drive_smart.py`](../my-car-control-master/smart_driver/drive_smart.py) | Full Smart Road autonomous driver. Combines `MatColorScanner` white/black dispatch, `SmartDashMixin` right/left lane offsetting and car-box masking, adaptive road-width ray-casting, threaded YOLO ONNX object detection (`car`, `pedestrian`, `light_red`, `light_green`), `BehaviorController` traffic/overtaking FSM, and optional 2D virtual crossing pedestrian. |
| **`manual`** | [`modular_driver/beginner_car_control.py`](../my-car-control-master/modular_driver/beginner_car_control.py) | Direct keyboard teleoperation over WiFi RTSP + 20 Hz UDP heartbeat (`W/S/A/D/C/Space/X/P/Q`). Used for hardware bring-up, alignment verification, and manual data collection. |
| **`sim` (Unity Hybrid & Native)** | [`Assets/DrivepythoonCode/run_unity_sim.py`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py) & [`Assets/RCCar/Scripts/`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/) | Runs unmodified `modular_driver` (`white`, `auto`, `auto_v2`, `smart`, `manual`) against Unity 6 via loopback HTTP MJPEG (`:23459`) + UDP (`:23458`), or toggles (`M`) to Unity's built-in `NativeCSharp` GPU-readback autonomous driver. |
| **`sim` (Headless Python FPV)** | [`tools/sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py) | Deterministic headless closed-loop FPV simulator rendering `640×360` @ `25.0 fps` play-mat frames (white-dash or `--dark-dashes` mat) directly into `modular_driver` and stepping Ackermann bicycle kinematics with `--record-dir` triplet output. |

### 2.3 User Classes and Characteristics
1. **Track Operator / Driver**: Launches live or simulated runs, performs pre-drive alignment and color-scan confirmation, arms/disarms the vehicle (`A`/`X`/`Space`), tunes speed/gain/auto-speed live via hotkeys or the tuning drawer, and triggers standardized race recordings.
2. **Calibration & ML Engineer**: Uses `smart_driver/training/` tools (`record_raw.py`, `extract_frames.py`, `measure_car.py`, `train_yolo_colab.ipynb`) and `tools/benchmark.py` to calibrate `calibration.json`, train/export `best.onnx`, and sweep controller parameters.
3. **QA / Verification Engineer**: Executes `test_smart_stack.py`, `test_onnx_backend.py`, `test_race_pipeline.py`, and `tools/audit_logs.py` to validate protocol integrity, perception/behavior regressions, and race-triplet parity.

### 2.4 Operating Environment and Constraints
- **Host OS**: Windows 10/11 (primary; PowerShell 5.1 / Python 3.8+ virtual environment at `my-car-control-master/.venv`).
- **Compute**: Standard laptop CPU; YOLO ONNX runs strictly on CPU via `cv2.dnn.DNN_BACKEND_OPENCV` + `DNN_TARGET_CPU` (no PyTorch or `onnxruntime` dependency required at runtime). Optional `--gpu` flag offloads OpenCV image preprocessing (resize, invert, blur, `cvtColor`) to OpenCL (`cv2.UMat`) with automatic CPU fallback.
- **Network**: Physical RC car creates/joins a local WiFi subnet at `172.16.11.1` (RTSP + UDP port `23458`). Unity simulation binds loopback `127.0.0.1` (UDP `23458`, MJPEG TCP `23459`).
- **Port Contention Constraint**: `SingleInstanceLock` binds localhost TCP port `23459` (`SO_EXCLUSIVEADDRUSE`) for live physical car runs, whereas Unity's `FpvCameraMjpegStreamer` also defaults to `127.0.0.1:23459` (the Unity bridge runs against loopback MJPEG and must not conflict with a simultaneous live physical car driver).
- **Actuation Protocol Constraint**: UDP control is stateless and unacknowledged ("fire-and-forget"); reliable stopping requires repeated transmission (`stop_and_center()` sends 10 packets over `0.5 s`).

### 2.5 Assumptions and Dependencies
- The driving surface is locally planar (flat-ground pinhole model in `GroundCamera`) with a known camera elevation (`camera_height_cm = 4.0 cm` on the physical car).
- Road centre lines consist of neutral-chroma dashes (white on coloured/dark road, or black on white/light road) with nominal period `P = 1.8` camera heights (or variable spacing when `FLEX_DASHES` is enabled).
- OpenCV `cv2.waitKey` expects an English keyboard layout for ASCII hotkey dispatch.
- For Smart Road object detection, an exported Ultralytics YOLOv8/YOLO11 ONNX model (`smart_driver/models/best.onnx`) and `calibration.json` are present; if absent, the system degrades gracefully to `NO MODEL` lane-keeping mode.

---

## 3. External Interface Requirements

### 3.1 Video Input Interface
The system supports three mutually exclusive video input sources through OpenCV `cv2.VideoCapture`:

1. **Physical RC Car RTSP Stream**:
   - **Endpoint**: `rtsp://172.16.11.1/live/ch00_1` (`beginner_car_control.RTSP_URL`).
   - **Decoder Configuration** ([`modular_driver/camera.py`](../my-car-control-master/modular_driver/camera.py)): `cv2.CAP_FFMPEG` with `CAP_PROP_N_THREADS = 1` (`STREAM_DECODE_THREADS`), `CAP_PROP_BUFFERSIZE = 1`, and `OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;udp|fflags;nobuffer|max_delay;0|reorder_queue_size;0|flags;low_delay"`.
   - **Threading**: Background daemon thread `LatestFrame` continuously reads frames, invokes `prepare_frame(...)`, and atomically publishes `(frame, monotonic_stamp, seq)` so the control loop always processes the freshest frame without queue lag.

2. **Unity 6 Loopback HTTP MJPEG Stream**:
   - **Endpoint**: `http://127.0.0.1:23459/stream.mjpg` ([`FpvCameraMjpegStreamer.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs)).
   - **Format**: HTTP/1.1 `Content-Type: multipart/x-mixed-replace; boundary=frame`, `Cache-Control: no-cache, no-store, must-revalidate`; each part carries `Content-Type: image/jpeg` and `Content-Length`.
   - **Stream Parameters**: Default `960×540` @ `targetFps = 30.0`, `jpegQuality = 88`, configurable `supersample` (`1` or `2` for 4× SSAA), asynchronous GPU readback (`AsyncGPUReadback.Request`), and dedicated background JPEG encode thread (`FpvMjpegEncode`).
   - **Client Integration**: [`run_unity_sim.py`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py) polls TCP reachability (default `8.0 s` timeout), patches `RTSP_URL` to the MJPEG URL, and pre-downsamples frames wider than `640 px` with `cv2.INTER_AREA` while optionally passing full-resolution frames to `draw_view()`.

3. **Offline Recorded Video Files (`.mp4`)**:
   - **CLI Flag**: `--video <path>` (disables UDP transmission and `SingleInstanceLock`).
   - **Timing**: Reads frames synchronously one-by-one; simulation clock advances deterministically by `sim_t += 1.0 / fps_src` where `fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0`.

### 3.2 Actuation Output Interface (16-Byte UDP Protocol)
All live driving modes (physical car and Unity Hybrid Bridge) emit an identical fixed **16-byte UDP datagram** to port **`23458`** (`CAR_IP = 172.16.11.1` for real hardware; `127.0.0.1` for Unity).

#### 3.2.1 Packet Byte Layout
Template (`beginner_car_control.BASE_PACKET`):
`ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`

| Byte Offset(s) | Field | Value / Range | Notes |
| :---: | :--- | :--- | :--- |
| `0..2` | Header | `0xCA`, `0x47`, `0xD5` | Fixed protocol magic bytes validated by receiver. |
| `3..7` | Reserved | `0x00` × 5 | Fixed zero padding. |
| `8` | Command tag | `0x66` | Fixed drive-frame tag. |
| **`9`** | **`wheel` (Steering)** | `0..255` (`0x00..0xFF`) | Nominal centre `0x80` (128); calibrated hardware centre **`CENTER = 0x70` (112)** (`NOMINAL_CENTER - 4 * 4`). Manual bounds `0x40..0xC0` (64..192); autonomous lock `CENTER ± 96` (`16..208`); override clamped to `0..255`. |
| **`10`** | **`speed` (Throttle)** | `0..255` (`0x00..0xFF`) | Motor stop **`THROTTLE_STOP = 0x80` (128)**. Forward `> 128` (default straight `144` / `0x90`, curve `138`, gentle manual `0x8A` / 138); reverse `< 128` (manual `0x76` / 118, backup `128 - 12 * level`). |
| `11` | Auxiliary | `0x80` | Fixed neutral byte included in checksum. |
| `12..13` | Reserved | `0x00` × 2 | Fixed zero padding. |
| **`14`** | **XOR Checksum** | `byte[9] ^ byte[10] ^ byte[11]` | Recomputed on every packet in `build_packet()`; verified by `RCCarUdpReceiver.ReceiveLoop()`. |
| `15` | Trailer | `0x99` | Fixed end-of-frame marker validated by receiver. |

#### 3.2.2 Heartbeat and Timeout Failsafes
- **Transmit Heartbeat**: `SafeSender` ([`modular_driver/hardware.py`](../my-car-control-master/modular_driver/hardware.py)) runs a background daemon thread (`car-heartbeat`) transmitting the latest command every **`HEARTBEAT_SECONDS = 0.05 s` (20 Hz)**.
- **Sender Staleness Failsafe**: If `SafeSender.set()` has not been updated within **`COMMAND_STALE_SECONDS = 0.35 s`**, `SafeSender` automatically substitutes `(CENTER=112, THROTTLE_STOP=128)`.
- **Receiver Timeout Failsafe**: [`RCCarUdpReceiver.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs) enforces **`commandTimeoutSeconds = 0.40 s`**; if no valid checksummed packet arrives within `0.40 s`, `HasActiveLink` becomes `false` and the vehicle decelerates to a stop.
- **Shutdown Failsafe**: `CarController.stop_and_center()` sends `(112, 128)` 10 consecutive times at `50 ms` intervals (`0.50 s` total) in a `finally` block on normal exit, exception, or Ctrl+C.

### 3.3 Race Recording Interface
Standardized races recorded via `--record-dir <dir>` (in [`runner.py`](../my-car-control-master/modular_driver/runner.py), [`drive_smart.py`](../my-car-control-master/smart_driver/drive_smart.py), [`tools/race_recorder.py`](../my-car-control-master/tools/race_recorder.py), and [`tools/sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py)) MUST produce a synchronized three-file triplet inside `<dir>`:

| Artifact | Format | Exact Specification |
| :--- | :--- | :--- |
| **`original.mp4`** | MP4 (`mp4v`) | Raw, unannotated input camera/simulator frames encoded at the **exact original video FPS** (`fps_src` for `--video`, `25.0` for live/sim). |
| **`overlay.mp4`** | MP4 (`mp4v`) | Annotated control-loop cockpit view (`draw_view()` + minimap + optional smart overlay) encoded at the **exact same FPS and frame count** as `original.mp4` (`--ui-fps` skipping is disabled during recording). |
| **`commands.csv`** | UTF-8 CSV | 1 row per video frame (`0..N-1`) with **mandatory leading columns**: `time,frame,wheel,speed`, followed by telemetry columns (`state,n_dashes,n_candidates,target_x,target_z,curvature,turn_ahead_deg,contrast,road_v,proc_ms,hug_offset`, plus optional sim/smart columns). `time = frame / fps` in offline/sim mode (elapsed seconds from frame 0 in live mode); `wheel` and `speed` are integer bytes in `[0..255]`. |

**Triplet Integrity Invariants** (verified by `race_recorder.verify_race_triplet(record_dir)`):
1. `frame_count(original.mp4) == frame_count(overlay.mp4) == row_count(commands.csv) == N > 0`.
2. `abs(fps(original.mp4) - fps(overlay.mp4)) <= 0.05` and matches source video FPS.
3. `commands.csv` leading header is exactly `["time", "frame", "wheel", "speed"]`, `frame` is contiguous `0..N-1`, and `0 <= wheel <= 255`, `0 <= speed <= 255` for every row.

Legacy flags `--out <mp4>` (annotated video only), `--log <csv>` (default `logs/mat_drive_<timestamp>.csv` on live runs), and live `R` key recording remain supported for backward compatibility.

### 3.4 Operator UI and Keybindings

#### 3.4.1 Unified Cockpit UI ([`modular_driver/display.py`](../my-car-control-master/modular_driver/display.py))
The OpenCV window renders a dark-themed (`BG_VOID=(6,6,7)`) vertical stack:
1. **Header (`44 px`)**: Colour-coded state indicator dot & label (`Track`, `Coast`, `Seek`, `Memory`, `Recover`, `Search`, `Backup`, `Lost`, `No frame`, `Disarmed`, `Scanning`), detail text, lap stopwatch pill (`MM:SS.dd`), split mark pill (`#N MM:SS.dd`), auto-color Lab swatch badge or scan progress bar, and processing latency (`ms`) + FPS.
2. **Video Viewport**: Scaled camera frame with optional ground grid (`G`), binary mask (`M`), paint masks (red curb / green grass / sand), detected dash circles (green=chained, cyan=reachable, grey=unreachable), yellow pursuit polyline, red target crosshair, and (in `smart` mode) YOLO bounding boxes (`car[R]`/`car[L]`/`light_red`/`light_green`/`pedestrian`), road-edge dots, and behavior banner.
3. **Embedded 2D Bird's-Eye Minimap (`260 px` default)**: Real-time top-down ground-plane visualization of dashes, chain, pursuit arc, memory points, and post-run summary window.
4. **Telemetry & Steering Strip (`44 px`)**: Tabular readouts (`Throttle`, `Gain`, `Boost`, `Speed`, `AutoSpd`, `MapMem`, `Line`, `Backup`, `Steady`, `Center`, `Override`) and right-anchored steering deflection gauge (`Steer` byte, offset from `CENTER`, lock `%`).
5. **Keycap Footer (`56 px`)**: Two-row keycap legend plus optional right-side interactive tuning drawer (`E`, `tuning_panel.py`).

#### 3.4.2 Keybindings — Autonomous Modular Drivers (`runner.py`)

| Key(s) | Action | Key(s) | Action |
| :--- | :--- | :--- | :--- |
| **`A`** | Arm controller and start/resume lap stopwatch (requires colour lock in auto modes) | **`U`** | Toggle vision-driven Automatic Speed ON/OFF |
| **`X`** | Disarm & stop car; 1st press stops stopwatch, 2nd press resets stopwatch to `00:00.00` | **`1` / `2`** | Decrease / increase Auto Speed minimum shift (`step = 2`, floor `-10`) |
| **`Space`** | Emergency disarm & stop car; pauses stopwatch | **`3` / `4`** | Decrease / increase Auto Speed maximum shift (`step = 2`, ceiling `+30`) |
| **`C`** | Record lap split/mark timestamp next to stopwatch | **`L`** | Toggle Local Rolling 2D Dash Memory ON/OFF |
| **`D`** | Re-scan road & dash colours (auto modes only; requires disarmed) | **`T`** | Cycle Turn Boost levels (`0 -> 2 -> 4 -> 6`) |
| **`+` / `=` / `-`** | Adjust manual `speed_shift` by `±2` (clamped `[-4..+30]`) | **`O`** | Toggle Steering Override (`STEER_OVERRIDE_TICKS = 1000` vs. `96`) |
| **`[` / `]` / `N`** | Scale steering gain by `÷1.1` / `×1.1` (`[20..600]`); `N` resets to variant default | **`V` / `H`** | Cycle racing line mode (`off -> inside -> racing`) |
| **`9` / `0`** | Decrease / increase reverse backup speed level (`1x / 2x / 3x`) | **`E` / `Z`** | Toggle live tuning drawer (`E`); toggle fullscreen (`Z`) |
| **`B`** | Toggle three-point backup recovery ON/OFF | **`G` / `K` / `M`** | Toggle ground calibration grid (`G`); calibrate horizon from ≥4 dashes (`K`); toggle binary mask (`M`) |
| **`S`** | Toggle steady speed in turns ON/OFF | **`P` / `R` / `Q`/`Esc`** | Save PNG snapshot to `assets/` (`P`); toggle live MP4 recording (`R`); quit safely (`Q`/`Esc`) |

#### 3.4.3 Keybindings — Smart Road Extensions (`drive_smart.py`)
In addition to the shared keys above (with `L` remapped to lane mode), `drive_smart.py` provides:

| Key(s) | Action |
| :--- | :--- |
| **`L`** | Toggle nominal lane mode (`right <-> center`) |
| **`I`** | Toggle red-light and pedestrian active stopping ON/OFF |
| **`J`** | Toggle autonomous car overtaking ON/OFF |
| **`Y`** | Toggle adaptive road-width measurement (`AUTO <-> FIXED`) |
| **`5` / `6`** | Nudge fixed lane width narrower / wider (`±0.1 ch`) |
| **`W`** | Spawn / clear virtual 2D crossing pedestrian ahead of the car |

#### 3.4.4 Keybindings — Manual Mode (`beginner_car_control.py`) and Unity Simulator (`RCCarSimController.cs` / `RCCarNativeDriver.cs`)
- **Manual Mode**: `W` (forward `0x8A`), `S` (backward `0x76`), `A`/`D` (steer `±4` within `[64..192]`), `C` (calibrated centre `112`), `Space` (stop throttle), `X` (stop + centre), `P` (save screenshot to `assets/`), `Q`/`Esc` (stop & quit).
- **Unity Simulator**: `W/A/S/D` or Arrow keys (manual override), `Tab` (toggle FPV / Overview Sky camera), `R` (reset car to spawn pose), `M` (toggle `PythonVideoBridge` vs. `NativeCSharp` control mode).

---

## 4. Functional Requirements

### FR-01: Low-Latency Video Acquisition & Frame Preparation
The system SHALL acquire raw BGR frames from RTSP, HTTP MJPEG, or offline `.mp4` sources and prepare a cropped working band via `prepare_frame()` ([`camera.py`](../my-car-control-master/modular_driver/camera.py)):
- Crop rows above `crop_top_fraction(w0, h0, extra_top_fraction)` (computed from `HORIZON_FRACTION = 0.57`, `CROP_BELOW_HORIZON = 0.015`, `HORIZON_STEP = 0.025`, and `MAX_RANGE = 5.2 * P`).
- Resize the cropped band to `WORK_WIDTH = 424 px` using `cv2.INTER_AREA`, preserving aspect ratio and recording `full_height` and `crop_top` in work-pixel coordinates.
- When `--gpu` is enabled and OpenCL is available (`accel.py`), upload the cropped slice to `cv2.UMat` for resize, colour conversion, and blur before downloading to CPU numpy arrays.

### FR-02: Flat-Ground Pinhole Camera Projection & Dynamic Horizon Tracking
The system SHALL project pixel coordinates `(x, y)` to flat-ground coordinates `(X, Z)` in camera heights via `GroundCamera` ([`camera.py`](../my-car-control-master/modular_driver/camera.py)):
- Focal length `f = FOCAL_FRACTION * width` (`0.36 * width`), principal point `cx = width / 2`, horizon row `y_h = horizon * full_height - crop_top`, minimum valid row `y_min = y_h + f / MAX_RANGE`.
- Forward projection: `X = (x - cx) / max(y - y_h, 1.0)`, `Z = f / max(y - y_h, 1.0)`.
- Inverse projection: `dy = f / max(Z, 1e-3)`, `x = cx + X * dy`, `y = y_h + dy`.
- When `HORIZON_TRACKING = True` and `len(chain) < 3` or every 5th frame (`perception_base.py`), evaluate `horizon ± HORIZON_STEP` (`±0.025`) clamped to `[0.48, 0.68]` and adopt a shifted horizon if its `_chain_quality()` improves by `> 0.3`; drift back toward `HORIZON_FRACTION` by up to `0.01` when `len(chain) < 2`.
- On key `K`, `estimate_horizon(chain)` SHALL fit `1 / (y - y_h)` linearly across `>= 4` chained dashes to report calibrated horizon fraction and dash period.

### FR-03: Road Surface Modeling & Off-Road Paint Masking
- **White-Dash Variant** ([`perception_white.py`](../my-car-control-master/modular_driver/perception_white.py)): Learn road brightness `road_v` (35th percentile of lower-frame `V`, EMA `0.7/0.3`) and road hue `road_h` (median `H` of road-brightness pixels with `S > 50`, EMA `0.8/0.2`). Segment red curb (`H <= 10` or `H >= 168`, `S >= 100`, `V >= 70`), green grass (`35 <= H <= 85`, `S >= 80`, `V >= 50`), and mustard sand (`11 <= H <= 34`, `S >= 90`, `V >= 90`) patches with area `>= 30 px`, building tight blob-touch masks (`CURB_TOUCH_PX = 2`) and morphologically closed (`15×15` ellipse + `3×3` dilate) reachability block masks `_paint_block`.
- **Black-Dash Variant** ([`perception_black.py`](../my-car-control-master/modular_driver/perception_black.py)): Invert the detection image (`cv2.bitwise_not`) and compute candidate thresholds using additive dark margins `DARK_LO_MARGIN = 70` and `DARK_HI_MARGIN = 110`, with road-fraction checks using `ROAD_V_MARGIN = 60` without hue filtering.

### FR-04: Dash Blob Segmentation, Shape Verification, & Reachability Filtering
`BaseDashFinder._candidates()` ([`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py)) SHALL extract candidate centre-line dashes:
- Threshold pixels with `V > lo_thr` and `S < WHITE_SATURATION_MAX (95)`, requiring at least one seed pixel with `V > hi_thr` per 8-connected component.
- Reject blobs failing area bounds (`6 <= area <= 0.03 * width * height`), range (`by >= y_min`, `Z <= 5.2*P`), width (`bw <= 0.35*width`), image-border touch, ring contrast (`blob_v / ring_med >= 1.60` and `p85(ring_v) <= 0.88 * blob_v`), or off-road paint contact.
- Compute ground-plane PCA covariance (`area >= 12`) for `length`, `thick`, `elong`, and unit axis `(ux, uz)` with `uz >= 0`, verifying ground area (`>= 0.20 * expected`), length (`[0.20*P, 0.75*P]`, scaled in `FLEX_DASHES` mode), thickness (`<= 0.30*P + 2*col_width`), elongation (`>= 1.5`, or `1.15` if bottom-clipped), and `_sides_are_road()` (`>= 0.65` road fraction at `±0.45*P` laterally).
- Mark each accepted dash's `reachable` flag by checking a 3-ray car-width ground corridor (`-0.30*P, 0, +0.30*P`) against `_paint_block`, and mark unchained off-path dashes unreachable via `_filter_off_path_dashes()`.

### FR-05: Beam-Search Dash Chaining & Backwards-Chain Rejection
`BaseDashFinder._build_chain()` ([`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py)) SHALL link candidate dashes into an ordered path:
- Select up to 6 top-scoring oriented, reachable seeds within `SEED_RANGE = 2.6 * P` (gated by `PREV_PATH_GATE = 1.0 * P + 0.25*P*age` when a recent `prev_path` exists).
- Perform beam search (`MAX_CHAIN = 8`, `CHAIN_BEAM = 3`, `CHAIN_BRANCH = 3`) validating inter-dash spacing (`1–2` multiples of adaptive `period` within `LINK_TOL = 0.35` / `FIRST_LINK_TOL = 0.45`, or `[0.35*P, 2.80*P]` in `FLEX_DASHES` mode), turn angle (`<= LINK_MAX_DEG = 60°` per step, cumulative `<= 135°`, no zigzag `> 25°`), dash-axis alignment (`<= 50°`), and road gap verification (`_gap_is_road()`).
- Reject chains running backwards toward the car or opposing `prev_path` (`_chain_is_backwards()`).

### FR-06: Pre-Drive CIE Lab Auto-Color Scanning & Variant Dispatch
In `auto`, `auto_v2`, and `smart` modes, `MatColorScanner` and `AdaptiveDashFinder` ([`perception_auto.py`](../my-car-control-master/modular_driver/perception_auto.py)) SHALL automatically calibrate mat and dash colours before arming:
- Estimate road CIE Lab from the lower-centre corridor (`estimate_road_lab()`).
- Probe bright-neutral (`L=235`) and dark-neutral (`L=25`) hypotheses on each frame by projecting Lab pixels onto the `road_lab -> dash_lab` axis (`score` mapped to `[40..230]` minus orthogonal and chroma penalties) and running the full chaining pipeline.
- Cast a vote for a polarity when `n_chain >= 2`, measured dash chroma `<= 45.0`, `|ΔL| >= 25.0`, Lab separation `>= 35.0`, and top score leads runner-up by `> 0.5`.
- Lock `ColorProfile` once a polarity reaches `AUTO_SCAN_CONFIRM_FRAMES = 10` votes within a rolling window of `15` frames; in `drive_auto.py` and `drive_smart.py`, dispatch `WHITE_VARIANT` for `"bright"` or `BLACK_VARIANT` for `"dark"`.
- Maintain bounded road lightness drift (`±25.0` L units) during adaptive driving, and support operator re-scan via `D` while disarmed.

### FR-07: Pure-Pursuit Path Construction, Racing Line, & Curvature Computation
`BaseDashFinder._pursuit()` ([`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py)) SHALL compute the target point and signed curvature from the selected dash chain:
- Extrapolate single-dash chains by `1.0 * P` along `(ux, uz)` and back-project chains starting beyond `0.9 * P`.
- Apply optional racing-line lateral offset (`_update_hug()` supporting `LINE_MODES = ("off", "inside", "racing")` with `HUG_OUTSIDE = 0.8*P`, `HUG_INSIDE = 1.3*P`, `TURN_IN_DIST = 2.5*P`) and straight-line lateral float (`_free`, tightened in `drive_auto_v2.py` to `0.15*P` with active recentering beyond `0.35*P`) via `offset_polyline()`.
- Intersect the offset polyline with the lookahead circle `LOOKAHEAD = 2.0 * P` (or `nearest_arclength + JOIN_AHEAD` if the polyline starts beyond `LOOKAHEAD`) to obtain `(tx, tz)`.
- Compute signed pure-pursuit curvature: $\kappa = \frac{2 \cdot t_x}{\max(t_x^2 + t_z^2, (0.5 P)^2)}$, and verify whether the circular pursuit arc crosses `_paint_block` (`_arc_blocked()`).

### FR-08: Dynamic-Gain Steering, Smoothing, Slew Limiting, & Turn Boost
`LapController._track()` ([`controller.py`](../my-car-control-master/modular_driver/controller.py)) SHALL convert `(curvature, turn_ahead)` into steering and throttle bytes:
- Compute bend intensity `bend ∈ [0, 1]` from `|turn_ahead| / 60°` and `|curvature| / 0.30` with asymmetric filtering (`BEND_RISE = 0.50`, `BEND_FALL = 0.15`), interpolating `gain_factor` between `GAIN_STRAIGHT_FACTOR = 0.40` and `GAIN_TURN_FACTOR = 1.40`.
- Command full lock when `tight` (`bend >= 0.85`, `|curvature| >= 0.22`, and `turn_ahead` agrees with `curvature` or `< 10°`).
- Apply exponential smoothing (`STEER_SMOOTHING = 0.75`), per-frame slew limiting (`STEER_SLEW_PER_FRAME = 60` ticks), optional high-gain `TURN_TRIM_TICKS = 16`, and proportional `TURN_BOOST` (`0/2/4/6` extra throttle ticks at full lock).
- Clamp final steering byte to `[CENTER - left_range, CENTER + right_range]` within `[0..255]`.

### FR-09: Vision-Driven Automatic Speed Control
When `auto_speed` is enabled (`--auto-speed` or key `U`), `LapController._auto_speed_score()` ([`controller.py`](../my-car-control-master/modular_driver/controller.py)) SHALL continuously modulate throttle between user-bounded `[auto_speed_min, auto_speed_max]` shifts (defaults `-4..+10`, floor `-10`, ceiling `+30`):
- Compute `straight_score = min(curv_score, turn_score, steer_score)` and `runway_score = min(reach_score, chain_score)` from `far_z ∈ [2.0*P, 3.8*P]` and `n_chain`, capping at `0.5` if `contrast < 1.9` and forcing `0.0` if `path_blocked` or `tight`.
- Filter `auto_speed_level` with slow ramp-up (`AUTO_SPEED_RISE = 0.15`) and rapid slowdown (`AUTO_SPEED_FALL = 0.60`), mapping linearly between `min_thr` and `max_thr`.

### FR-10: Lost-Line Recovery FSM & Turn Commitment
`LapController._decide()` ([`controller.py`](../my-car-control-master/modular_driver/controller.py)) SHALL manage tracking loss through a deterministic state hierarchy:
- **States**: `DISARMED`, `NO FRAME` (camera stall `> 0.50 s`), `TRACK`, `RECOVER` (1–2 sideways dashes `>= 65°` within `RECOVER_RANGE = 1.6*P` -> full lock), `MEMORY` (fresh ghost pursuit when map memory enabled), `SEEK` (single reachable dash), `COAST` (`<= 0.35 s` line loss), `SEARCH` (full lock in last known turn direction), `BACKUP`, and `LOST`.
- **Turn Commitment**: After `COMMIT_AFTER_SECONDS = 0.20 s` of line loss with `|turn_memory| >= 0.35`, commit to the turn direction for up to `COMMIT_MAX_SECONDS = 8.0 s` to reject opposite-lane false chains, releasing after `3` confirming frames or immediately upon detecting a strong nearby road (`>= 4` dashes, `Z <= 2.2*P`, `|turn_ahead| < 35°`).

### FR-11: Local Rolling 2D Dash Memory
When enabled (`--map-memory` or key `L`), `LocalDashMemory` ([`map_memory.py`](../my-car-control-master/modular_driver/map_memory.py)) SHALL maintain a short-term body-frame map of up to `40` recently observed dashes without wheel encoders or an IMU:
- Propagate stored `(X, Z, ux, uz)` points each frame using commanded `(throttle, steer_norm, dt)` bicycle-model prediction (`MAP_MEMORY_SPEED_PER_TICK = 0.34`, `MAP_MEMORY_YAW_RATE = 2.0 rad/s`), expiring points older than `MAP_MEMORY_TTL = 2.5 s`.
- Fuse live `TRACK` chains by snapping/merging within `0.45*P` and online-calibrating `speed_per_tick` on straight segments (`|steer_norm| <= 0.25`, `n_chain >= 3`).
- Provide `build_ghost_pursuit()` (`MAP_MEMORY_ASSIST_TTL = 1.2 s`) to bridge brief blind turns (`MEMORY` state) and `filter_seek_candidates()` (`MAP_MEMORY_CORRIDOR = 1.4*P`) to reject cross-infield stray dashes.

### FR-12: Automated Three-Point Backup Recovery Manoeuvre
When `backup_enabled = True` ([`controller.py`](../my-car-control-master/modular_driver/controller.py)), `LapController` SHALL execute an automated three-point turn if the vehicle remains in `SEARCH` for `BACKUP_AFTER_SECONDS = 0.5 s`:
- Execute sequential phases: `stop` (`0.30 s`, counter-steer `-dir`, `THROTTLE_STOP`), optional `BACKUP_DOUBLE_TAP` brake/neutral pulse, `reverse` (`0.40 s`, counter-steer `-dir`, throttle `128 - 12 * backup_speed` for levels `1/2/3`), and `settle` (`0.20 s`, forward steer `+dir`, `THROTTLE_STOP`).
- Enforce `BACKUP_COOLDOWN_SECONDS = 1.5 s` (`0.55 s` for stationary retries) and cap consecutive attempts at `BACKUP_MAX_REPEATS = 3` (resetting counter upon returning to `TRACK`).

### FR-13: Asynchronous Full-Frame YOLO ONNX Detection & IoU Tracking
`ObjectDetectorThread` and `ObjectTracker` ([`smart_driver/perception_objects.py`](../my-car-control-master/smart_driver/perception_objects.py)) SHALL detect and track traffic objects on **full uncropped** camera frames:
- Letterbox input to `416×416` (`RGB`, `1/255`), run `cv2.dnn.readNetFromONNX` on CPU (asynchronously in live mode, synchronously via `infer_sync()` in offline `--video` mode), decode `(1, 4+C, N)` or `(1, N, 4+C)` tensors, apply NMS (`conf_thr = 0.40`, `iou_thr = 0.45`), and canonicalize class names to `{"car", "pedestrian", "light_red", "light_green"}`.
- Filter car false positives via `is_plausible_car_detection()` (`conf >= 0.58`, aspect `w/h >= 0.70`, close width `>= 0.045`).
- Estimate `(x_cm, z_cm)` via `estimate_distance_cm()` using flat-ground projection below the horizon (reporting `200.0 cm` for off-mat pedestrians above the horizon) and apparent-height fallback (`15.0 cm` housing height) for traffic lights.
- Track objects across frames with greedy IoU matching (`iou_thr = 0.25`, allowing `light_red <-> light_green` continuity), EMA smoothing (`alpha = 0.45`), closing speed `vz_cm_s`, and `max_missed = 3` frames.

### FR-14: Smart-Road Lane Offset, Car-Box Masking, & Continuous-Curb Rejection
`SmartDashMixin` and its concrete subclasses (`SmartWhiteDashFinder`, `SmartBlackDashFinder`, `SmartDashFinder` in [`perception_smart.py`](../my-car-control-master/smart_driver/perception_smart.py)) SHALL extend base dash perception without modifying `modular_driver/`:
- Slew-limit lateral lane offset at `0.12 ch/frame` (`+` right lane, `-` left/passing lane, `0` centre); delegate directly to `super()._pursuit()` when centred.
- Mask dash blobs falling inside padded detected object bounding boxes (`set_ignore_boxes()`) and allow one-sided road checks when a neighbouring car occludes one side of a centre dash.
- Reject broken solid/alternating curb segments via `_is_continuous_curb()` by verifying dark road gaps past longitudinal dash tips and suppressing outer-edge blobs beyond `max(0.82 * lane_width_ch, 1.65 ch)` from `prev_path`.
- Compute signed lateral distance of objects from the centre-dash polyline via `centerline_lateral_cm()`.

### FR-15: Adaptive Road Width Estimation
`measure_road_edges()` and `RoadWidthEstimator` ([`perception_smart.py`](../my-car-control-master/smart_driver/perception_smart.py)) SHALL continuously measure left and right single-lane widths (in `ch`):
- Cast vectorized lateral rays (`0.35..5.20 ch`, step `0.08 ch`) at `25%/50%/75%` stations along chains within `[0.8*P, 3.2*P]` on straight/mild segments (`|turn_ahead| <= 35°`), censoring rays that exit image bounds or hit object boxes.
- Track left/right widths with a rolling median window (`20`) and slew-limited EMA (`max_step = 0.03 ch/frame`, `0.35` during fast scan), clamping output asymmetry to `<= 1.45×`.
- Dynamically update `SmartConfig.apply_road_width()` to recompute safe lane offsets (`lane_pos_frac = 0.50`, clamped to `[0.40, 1.85] ch`), object lane corridors, `lane_change_sec`, and the `narrow_for_overtake` safety guard (`< 1.15 ch`). Support operator `AUTO <-> FIXED` toggle (`Y`) and manual nudging (`5`/`6`).

### FR-16: Smart-Road Traffic-Light & Pedestrian Stopping Behavior
`BehaviorController` ([`smart_driver/behavior.py`](../my-car-control-master/smart_driver/behavior.py)) SHALL load physical dimensions and braking trial averages from [`calibration.json`](../my-car-control-master/smart_driver/calibration.json) (`stop_distance_cm ≈ 7.4 cm`, `brake_ms = 120`, `brake_level = 2`) and enforce safety-highest stopping rules (interrupting even active overtaking):
- Enter `APPROACH_STOP` (capped throttle `THROTTLE_STOP + 8`) when `light_red <= 45.0 cm` or `pedestrian <= 40.0 cm`.
- Trigger an active reverse-throttle `BRAKING` pulse (`throttle = 128 - 12 * brake_level`, `steer = CENTER`) for `brake_ms` when `pedestrian <= 18.0 cm` or `light_red <= red_stop_trigger_cm` (`max(16.0, stop_distance_cm + 13.0)`), then hold `THROTTLE_STOP` in `STOPPED_RED` or `STOPPED_PED`.
- Resume `CRUISE` after `green_confirm_sec = 0.35 s` of green light or `clear_confirm_sec = 1.1 s` of obstacle absence, applying `stop_cooldown_sec = 1.8 s`.

### FR-17: Smart-Road Car Following & Autonomous Overtaking
`BehaviorController` ([`smart_driver/behavior.py`](../my-car-control-master/smart_driver/behavior.py)) SHALL manage same-lane car following and multi-stage overtaking:
- Enter `FOLLOW` for right/centre-lane cars at `z <= 40.0 cm` (throttle cap `+11`), slow at `<= 26.0 cm` (cap `+7`), and hold stopped at `<= 13.0 cm`.
- Initiate `CHANGE_LEFT -> PASSING -> CHANGE_RIGHT` when `overtake_enabled`, `lane_mode == "right"`, road is not narrow, left lane is clear (`> 50.0 cm`), `follow_time >= 0.35 s`, `z >= 13.0 cm`, and `is_straight_for_overtake()` confirms un-offset straight geometry.
- If held at `<= 13.0 cm` for `>= 0.70 s` on a clear straightaway, execute `OVERTAKE_BACKOFF` (`0.40 s` reverse + `0.15 s` settle) before `CHANGE_LEFT`.
- Abort (`ABORT_PASS`) if a confirmed left-lane car appears within `35.0 cm` or `|turn_ahead| > 32°`; require full body clearance (`pass_clear_sec = 1.25 s`, `pass_min_sec = 1.3 s`, `pass_max_sec = 6.5 s`) before merging right, with a `CHANGE_RIGHT` side-car guard (`<= 22.0 cm`).
- Expose a normalized 9-float `get_observation()` vector (`[in_left, curv, turn, lead_d, lead_vz, straight, red_flag, red_d, ped_d]`) for future RL policy integration.

### FR-18: Virtual 2D Crossing Pedestrian Injector
`VirtualPedestrian` ([`smart_driver/virtual_pedestrian.py`](../my-car-control-master/smart_driver/virtual_pedestrian.py)) SHALL enable deterministic pedestrian-stop testing on any live or recorded road:
- Trigger via hotkey `W` or `--ped-trigger-frame N`, spawning a supersampled 2D RGBA sprite (default generated asset or `--ped-image`) at `spawn_z_cm = 46.0 cm`, right roadside `x_start_cm`.
- Composite the perspective-projected sprite with contact shadow onto the full frame prior to YOLO inference and lane cropping, advancing approach kinematics from commanded throttle (`WAITING`).
- Inject a grounded `DetectedObject` (`track_id = 9901`) via `merge_into_perception()` if YOLO does not already overlap it (`IoU < 0.25`).
- Transition to animated `CROSSING` (`9.5 cm/s` right-to-left) after `0.35 s` stopped in `STOPPED_PED`, fading out past the left curb and returning to `IDLE` so the car automatically resumes driving.

### FR-19: Hybrid Unity 6 3D Simulation & Headless Python FPV Play-Mat Simulator
The system SHALL support closed-loop video-driven simulation in two complementary layers:
- **Unity 6 Hybrid Bridge** ([`FpvCameraMjpegStreamer.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs), [`RCCarUdpReceiver.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs), [`RCCarSimController.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarSimController.cs), [`run_unity_sim.py`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py)): Stream `FPVCamera` over HTTP MJPEG (`127.0.0.1:23459`) even when the user views the overhead Sky camera (`Tab`), receive 16-byte UDP packets (`127.0.0.1:23458`), validate header/trailer/XOR checksum, enforce `0.40 s` timeout, and drive vehicle physics (`Application.runInBackground = true`), with hotkey `M` toggling `PythonVideoBridge` vs. `NativeCSharp`.
- **Headless Python FPV Play-Mat Simulator** ([`tools/sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py)): Render deterministic `640×360` @ `25.0 fps` pinhole FPV frames (`FOCAL_FRACTION = 0.36`, camera height `0.44 m`, pitch `-5°` -> horizon `~0.57`) over the exact `20.0 m × 29.232 m` play-mat 60-marker closed spline (supporting white-dash and `--dark-dashes` modes), feed every frame into unmodified `modular_driver`, step Ackermann kinematics (`wheelbase = 0.58 m`, `max_steer = 28°`, `dt = 1/25 s`), and record standardized `--record-dir` triplets (plus optional `--sky-video`).

### FR-20: Synchronized Triplet Race Recording & Telemetry Reporting
The system SHALL record reproducible race triplets via `--record-dir <dir>` and [`tools/race_recorder.py`](../my-car-control-master/tools/race_recorder.py):
- Capture raw unannotated frames to `original.mp4`, full cockpit overlay frames to `overlay.mp4`, and per-frame control telemetry (`time,frame,wheel,speed,...`) to `commands.csv` at exact source FPS and identical frame counts.
- Provide `verify_race_triplet(record_dir)` to assert frame-count parity, FPS parity, required CSV schema, contiguous `0..N-1` frame indices, and `[0..255]` byte bounds.
- Maintain `DriveTimer` (`A` start/resume, `X` stop/reset, `C` split mark) and `Minimap.finish()` post-run summary rendering.

---

## 5. Non-Functional Requirements

| ID | Category | Requirement | Target / Mechanism |
| :--- | :--- | :--- | :--- |
| **NFR-01** | **Performance / Real-Time Latency** | Classical dash perception and control (`BaseDashFinder.find()` + `LapController.update()`) SHALL complete within real-time frame budgets on standard laptop CPUs without blocking camera capture. | Mean `proc_ms <= 25 ms` (sustaining `>= 25–30 FPS`); YOLO inference runs asynchronously on `yolo-detector` thread so lane control never stalls; `--ui-fps` caps UI redraws while keeping perception/control at full FPS. |
| **NFR-02** | **Streaming Latency & Freshness** | Live video ingestion SHALL minimize end-to-end glass-to-glass latency and never accumulate stale frame queues. | `CAP_PROP_BUFFERSIZE = 1`, FFmpeg `nobuffer` + `low_delay` + `rtsp_transport;udp`, `LatestFrame` drop-oldest overwrite semantics, Unity `AsyncGPUReadback` + background JPEG encode thread, and `--latency-test` verification mode. |
| **NFR-03** | **Safety Failsafes** | The vehicle SHALL fail safe to `(CENTER=112, THROTTLE_STOP=128)` on startup, camera stall, control stall, link loss, or process termination. | Disarmed by default (`A` required to arm); `SafeSender` 20 Hz heartbeat with `0.35 s` staleness cutoff; `RCCarUdpReceiver` `0.40 s` timeout; `FRAME_STALL_SECONDS = 0.50 s` `NO FRAME` stop; 10-packet `stop_and_center()` in `finally`. |
| **NFR-04** | **Hardware Exclusivity** | At most one live car-driver process SHALL transmit UDP actuation commands at a time. | Kernel-enforced `SingleInstanceLock` binding `127.0.0.1:23459` with `SO_EXCLUSIVEADDRUSE` and PID lockfile (`my_car_control_driver.lockinfo`), auto-released by the OS on crash/kill. |
| **NFR-05** | **Determinism & Reproducibility** | Offline video replay (`--video`) and headless simulation (`sim_mat_env.py`) SHALL produce deterministic, repeatable control outputs and exact triplet parity. | Synthetic clock `sim_t += 1.0 / fps_src`, synchronous YOLO `infer_sync()`, deterministic pinhole rendering, and `verify_race_triplet()` invariance checks. |
| **NFR-06** | **Sim-to-Real Protocol Parity** | The Unity Hybrid Bridge and Python FPV simulator SHALL interface with unmodified `modular_driver` perception and control code using identical camera geometry and 16-byte UDP semantics. | Zero edits inside `modular_driver/` required by `run_unity_sim.py`; exact `0xCA 0x47 0xD5 ... 0x99` XOR packet and `GroundCamera` focal/horizon parity. |
| **NFR-07** | **Portability & Dependencies** | The runtime stack SHALL execute on standard Windows 10/11 laptops using Python 3.8+, NumPy, and OpenCV without requiring GPU hardware, PyTorch, or `onnxruntime`. | CPU-only `cv2.dnn.readNetFromONNX` backend; optional OpenCL `--gpu` via `accel.py` with automatic CPU fallback. |
| **NFR-08** | **Maintainability & Modularity** | Shared tuning constants, perception variants, and behavior layers SHALL remain cleanly separated and extensible. | Single-source `config.py`; `BaseDashFinder` subclassing (`WhiteDashFinder`, `BlackDashFinder`, `AdaptiveDashFinder`) + `SmartDashMixin` composition; `DriverVariant` descriptor pattern. |
| **NFR-09** | **Observability & Auditability** | Every live run and standardized race SHALL produce machine-readable telemetry and human-readable visual diagnostics without deleting historical logs. | Auto-created `logs/mat_drive_*.csv` on live runs; `--record-dir` triplets; non-destructive `tools/audit_logs.py` classification into `races/historical_logs_audit.csv`. |
| **NFR-10** | **Graceful Degradation** | Missing optional components (YOLO model weights, OpenCL GPU, Unity bridge) SHALL degrade cleanly with explicit HUD/console status rather than crashing. | `ObjectDetectorThread` enters `NO MODEL` lane-only mode if `best.onnx` is absent; `accel.enable_gpu()` falls back to CPU; Unity supports `NativeCSharp` fallback (`M`). |

---

## 6. Requirements Traceability Matrix (RTM)

| Req ID | Requirement Summary | Implementing Source File(s) & Key Symbols | Verification Method & Test Reference |
| :--- | :--- | :--- | :--- |
| **FR-01** | Video acquisition & frame preparation | [`camera.py`](../my-car-control-master/modular_driver/camera.py) (`LatestFrame`, `prepare_frame`), [`accel.py`](../my-car-control-master/modular_driver/accel.py) | Automated: `test_smart_stack.py::test_perception_smart`; `test_race_pipeline.py` |
| **FR-02** | Pinhole ground projection & horizon tracking | [`camera.py`](../my-car-control-master/modular_driver/camera.py) (`GroundCamera`), [`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py) (`find`, `estimate_horizon`) | Automated: `test_race_pipeline.py` (`GroundCamera` round-trip); Manual: `K` & `G` grid |
| **FR-03** | Road model & off-road paint masking | [`perception_white.py`](../my-car-control-master/modular_driver/perception_white.py) (`WhiteDashFinder`), [`perception_black.py`](../my-car-control-master/modular_driver/perception_black.py) (`BlackDashFinder`) | Automated: `test_smart_stack.py::test_white_black_smart_dispatch`, `test_curb_rejection_corner_offset_and_3x_backup` |
| **FR-04** | Dash segmentation, PCA shape & reachability | [`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py) (`_candidates`, `_reachable`, `_sides_are_road`, `_filter_off_path_dashes`) | Automated: `test_smart_stack.py::test_perception_smart`; `tools/benchmark.py` |
| **FR-05** | Beam-search chaining & backwards rejection | [`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py) (`_build_chain`, `_grow`, `_links`, `_chain_is_backwards`), [`geometry.py`](../my-car-control-master/modular_driver/geometry.py) | Automated: `test_smart_stack.py::test_perception_smart`; `tools/sim_mat_env.py` closed-loop races |
| **FR-06** | CIE Lab auto-color scanning & dispatch | [`perception_auto.py`](../my-car-control-master/modular_driver/perception_auto.py) (`MatColorScanner`, `AdaptiveDashFinder`), [`runner.py`](../my-car-control-master/modular_driver/runner.py), [`drive_auto.py`](../my-car-control-master/modular_driver/drive_auto.py) | Automated: `test_smart_stack.py::test_perception_smart`, `test_white_black_smart_dispatch` |
| **FR-07** | Pure-pursuit path, racing line & curvature | [`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py) (`_pursuit`, `_update_hug`, `_arc_blocked`), [`drive_auto_v2.py`](../my-car-control-master/modular_driver/drive_auto_v2.py), [`geometry.py`](../my-car-control-master/modular_driver/geometry.py) | Automated: `test_smart_stack.py::test_perception_smart`; `tools/benchmark.py` |
| **FR-08** | Dynamic-gain steering, smoothing & turn boost | [`controller.py`](../my-car-control-master/modular_driver/controller.py) (`LapController._track`, `steer_byte`, `_turn_boost`), [`config.py`](../my-car-control-master/modular_driver/config.py) | Automated: `test_race_pipeline.py`; `tools/benchmark.py --sweep` |
| **FR-09** | Vision-driven automatic speed control | [`controller.py`](../my-car-control-master/modular_driver/controller.py) (`_auto_speed_score`, `set_auto_speed_bounds`), [`config.py`](../my-car-control-master/modular_driver/config.py) | Automated: `test_race_pipeline.py`; Offline video replay with `--auto-speed` |
| **FR-10** | Lost-line recovery FSM & turn commitment | [`controller.py`](../my-car-control-master/modular_driver/controller.py) (`_decide`, `_recover`, `_seek`, `_lost`, `_allowed`), [`drive_auto_v2.py`](../my-car-control-master/modular_driver/drive_auto_v2.py) (`LapControllerV2`) | Automated: `test_race_pipeline.py`; `test_smart_stack.py::test_curb_rejection_corner_offset_and_3x_backup` |
| **FR-11** | Local rolling 2D dash memory | [`map_memory.py`](../my-car-control-master/modular_driver/map_memory.py) (`LocalDashMemory`), [`controller.py`](../my-car-control-master/modular_driver/controller.py) (`_memory_follow`) | Automated: Offline `--map-memory` replay & `tools/sim_mat_env.py` |
| **FR-12** | Three-point backup recovery manoeuvre | [`controller.py`](../my-car-control-master/modular_driver/controller.py) (`_should_back_up`, `_start_backup`, `_backup_step`) | Automated: `test_smart_stack.py::test_curb_rejection_corner_offset_and_3x_backup` |
| **FR-13** | Async YOLO ONNX detection & IoU tracking | [`perception_objects.py`](../my-car-control-master/smart_driver/perception_objects.py) (`ObjectDetectorThread`, `ObjectTracker`, `decode_yolo_output`, `estimate_distance_cm`) | Automated: `test_smart_stack.py::test_perception_objects`; [`test_onnx_backend.py`](../my-car-control-master/smart_driver/training/test_onnx_backend.py) |
| **FR-14** | Smart lane offset, box masking & curb rejection | [`perception_smart.py`](../my-car-control-master/smart_driver/perception_smart.py) (`SmartDashMixin`, `SmartWhiteDashFinder`, `SmartBlackDashFinder`, `SmartDashFinder`, `centerline_lateral_cm`) | Automated: `test_smart_stack.py::test_perception_smart`, `test_white_black_smart_dispatch`, `test_curb_rejection_corner_offset_and_3x_backup` |
| **FR-15** | Adaptive road width estimation | [`perception_smart.py`](../my-car-control-master/smart_driver/perception_smart.py) (`measure_road_edges`, `RoadWidthEstimator`), [`behavior.py`](../my-car-control-master/smart_driver/behavior.py) (`apply_road_width`) | Automated: `test_smart_stack.py::test_adaptive_road_width` |
| **FR-16** | Traffic-light & pedestrian active braking | [`behavior.py`](../my-car-control-master/smart_driver/behavior.py) (`BehaviorController`, `load_smart_config`), [`calibration.json`](../my-car-control-master/smart_driver/calibration.json) | Automated: `test_smart_stack.py::test_behavior` |
| **FR-17** | Car following, overtaking & RL observation | [`behavior.py`](../my-car-control-master/smart_driver/behavior.py) (`BehaviorController`, `get_observation`), [`perception_smart.py`](../my-car-control-master/smart_driver/perception_smart.py) (`is_straight_for_overtake`) | Automated: `test_smart_stack.py::test_behavior`, `test_perception_smart` |
| **FR-18** | Virtual 2D crossing pedestrian injector | [`virtual_pedestrian.py`](../my-car-control-master/smart_driver/virtual_pedestrian.py) (`VirtualPedestrian`), [`drive_smart.py`](../my-car-control-master/smart_driver/drive_smart.py) | Automated: `test_smart_stack.py::test_virtual_pedestrian` |
| **FR-19** | Hybrid Unity 6 & Python FPV simulation | [`FpvCameraMjpegStreamer.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs), [`RCCarUdpReceiver.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs), [`RCCarSimController.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarSimController.cs), [`run_unity_sim.py`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py), [`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py) | Automated: `test_race_pipeline.py` (closed-loop Python FPV sim); Static C# inspection & Unity Play Mode HIL |
| **FR-20** | Triplet race recording & telemetry UI | [`runner.py`](../my-car-control-master/modular_driver/runner.py), [`drive_smart.py`](../my-car-control-master/smart_driver/drive_smart.py), [`display.py`](../my-car-control-master/modular_driver/display.py), [`race_recorder.py`](../my-car-control-master/tools/race_recorder.py) | Automated: `test_race_pipeline.py --check-races races`; `race_recorder.verify_race_triplet()` |
| **NFR-01** | Real-time CPU latency & FPS budgets | [`perception_base.py`](../my-car-control-master/modular_driver/perception_base.py), [`perception_objects.py`](../my-car-control-master/smart_driver/perception_objects.py), [`runner.py`](../my-car-control-master/modular_driver/runner.py) (`--ui-fps`) | Benchmark: [`tools/benchmark.py`](../my-car-control-master/tools/benchmark.py) (`proc_ms` mean/p95/max); [`test_onnx_backend.py`](../my-car-control-master/smart_driver/training/test_onnx_backend.py) |
| **NFR-02** | Low-latency streaming & frame freshness | [`camera.py`](../my-car-control-master/modular_driver/camera.py) (`LatestFrame`, `STREAM_OPTIONS`), [`FpvCameraMjpegStreamer.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs) | HIL / Manual: `runner.py --latency-test` on-screen clock measurement |
| **NFR-03** | Safety failsafes (heartbeat, stall, timeout) | [`hardware.py`](../my-car-control-master/modular_driver/hardware.py) (`SafeSender`), [`beginner_car_control.py`](../my-car-control-master/modular_driver/beginner_car_control.py) (`build_packet`, `stop_and_center`), [`RCCarUdpReceiver.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs) | Automated: `test_race_pipeline.py` (packet/checksum & disarmed/stall stop); HIL disconnect test |
| **NFR-04** | Single-instance hardware lock | [`hardware.py`](../my-car-control-master/modular_driver/hardware.py) (`SingleInstanceLock`, `AlreadyRunningError`) | Unit / HIL: Concurrent live launch verification |
| **NFR-05** | Determinism & offline reproducibility | [`runner.py`](../my-car-control-master/modular_driver/runner.py), [`drive_smart.py`](../my-car-control-master/smart_driver/drive_smart.py), [`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py) | Automated: `test_race_pipeline.py` & `race_recorder.verify_race_triplet()` |
| **NFR-06** | Sim-to-real protocol parity | [`beginner_car_control.py`](../my-car-control-master/modular_driver/beginner_car_control.py), [`RCCarUdpReceiver.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarUdpReceiver.cs), [`run_unity_sim.py`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/DrivepythoonCode/run_unity_sim.py) | Automated: `test_race_pipeline.py` (16-byte UDP packet & XOR checksum) |
| **NFR-07** | Portability & minimal dependencies | [`perception_objects.py`](../my-car-control-master/smart_driver/perception_objects.py), [`accel.py`](../my-car-control-master/modular_driver/accel.py) | Automated: [`test_onnx_backend.py`](../my-car-control-master/smart_driver/training/test_onnx_backend.py) |
| **NFR-08** | Modularity & maintainability | [`config.py`](../my-car-control-master/modular_driver/config.py), [`models.py`](../my-car-control-master/modular_driver/models.py), [`runner.py`](../my-car-control-master/modular_driver/runner.py) (`DriverVariant`) | Code review & `py_compile` across all modules |
| **NFR-09** | Observability & non-destructive auditing | [`runner.py`](../my-car-control-master/modular_driver/runner.py), [`display.py`](../my-car-control-master/modular_driver/display.py), [`tools/audit_logs.py`](../my-car-control-master/tools/audit_logs.py) | Automated: `tools/audit_logs.py` -> `races/historical_logs_audit.csv` |
| **NFR-10** | Graceful degradation | [`perception_objects.py`](../my-car-control-master/smart_driver/perception_objects.py) (`NO MODEL`), [`accel.py`](../my-car-control-master/modular_driver/accel.py), [`RCCarSimController.cs`](../the%20simulation/mini%20race%20car%20project%20sim/Assets/RCCar/Scripts/RCCarSimController.cs) | Automated: `test_smart_stack.py` (offline without GPU); `drive_smart.py --model nonexistent.onnx` |
