# Simulation Platform Review & Comparative Analysis

> **Task 3 Deliverable** — Technical evaluation of autonomous RC and mobile-robot simulation platforms for the EX4/EX5 low-cost WiFi FPV RC mini car project (roof-mounted monocular camera, printed play-mat dashed track, 16-byte UDP steering/throttle protocol, Windows PC).  
> **Related Docs:** [Project README](../README.md) · [SRS](./SRS.md) · [Optimal Simulation Architecture](./OPTIMAL_SIMULATION.md) · [Control Loop](./CONTROL_LOOP.md) · [Races Catalog](./RACES_CATALOG.md)

---

## 1. Real-Hardware Constraints & Evaluation Criteria

Any candidate simulator must minimize the **sim-to-real gap** for our specific physical vehicle (`calibration.json`, `modular_driver/config.py`, and `beginner_car_control.py`):

- **Physical Vehicle & Scale:** 7.0 cm × 3.0 cm mini RC car with a roof-mounted monocular FPV camera at height `h = 4.0 cm` driving on a printed play-mat (`16.0 cm` road width, `8.0 cm` lane width, dashed centerline). All perception geometry in `modular_driver` is expressed in **camera-height units** (`NOMINAL_PERIOD = 1.8 h`, `ROAD_HALF_WIDTH = 3.3 h`, `FOCAL_FRACTION = 0.36`, `HORIZON_FRACTION = 0.57`).
- **Sensor & Actuation Contract:** Live video arrives via OpenCV `VideoCapture` (`rtsp://172.16.11.1/live/ch00_1`, ~20 ms latency), and actuation leaves via **16-byte UDP packets** to port `23458` (`0xCA 0x47 0xD5 ... 0x99`, `byte[9] = wheel [0–255]` with trimmed center `112 / 0x70`, `byte[10] = speed [0–255]` with stop `128 / 0x80`, `byte[14] = byte[9] ^ byte[10] ^ byte[11]`), sent at a `20 Hz` heartbeat with a `0.35–0.40 s` stale-command failsafe.
- **Target Workstation:** Standard Windows 10/11 PC/laptop running Python 3 + OpenCV without requiring a dedicated Linux partition, ROS 2 middleware stack, or discrete RTX-class GPU for automated regression tests.

We evaluate each platform against **six project-specific engineering criteria**:

| # | Criterion | What Good Looks Like for This Project |
|---|---|---|
| **C1** | **FPV Camera Geometry & FOV Parity** | Configurable monocular pinhole intrinsics (`FOCAL_FRACTION ≈ 0.36`, `~76°` FOV), exact camera mount height & `-5°` pitch (horizon `~0.57`), 16:9 capture (`640×360` / `960×540`) matching `GroundCamera` without fisheye/distortion mismatch. |
| **C2** | **Video Stream & 16-Byte UDP Protocol Parity** | Can feed unmodified `modular_driver` via OpenCV-compatible HTTP MJPEG/RTSP video and receive the exact 16-byte UDP drive packet (or expose the exact 8-bit `wheel`/`speed` interface in closed loop) with zero driver rewrites. |
| **C3** | **4-Wheel / Ackermann Physics** | Front-wheel Ackermann steering (`±28°`, finite servo slew rate `220–260 deg/s`), realistic forward/reverse kinematics (3-point backup turns invert yaw rate), and optional 4-WheelCollider suspension/slip/downforce dynamics. |
| **C4** | **Custom Printed Play-Mat Asset Support** | Direct import or procedural construction of the exact 60-marker closed play-mat spline (`20.0 m × 29.232 m`, `1.4616` aspect), dashed centerline (`0.764 m` period), red/white curbs, grass/sand surrounds, and polarity swaps (white-on-dark vs. black-on-light dashes). |
| **C5** | **Compute & FPS on Standard Windows Laptops** | Native Windows execution at `≥ 25–30 FPS` real-time without WSL2/Docker GPU passthrough headaches or multi-gigabyte VRAM requirements. |
| **C6** | **Headless CI / Batch Automation** | Deterministic, lockstep, GPU-free execution callable from Python scripts/CI to generate exact frame-locked Task 8 race triplets (`original.mp4`, `overlay.mp4`, `commands.csv`) and repeatable benchmark metrics. |

---

## 2. Comparative Matrix Across 8 Simulation Platforms

Scoring legend: **High** (native/direct fit), **Med** (achievable with moderate custom glue/plugins), **Low** (heavy friction, architectural mismatch, or unsupported).

| Platform | Engine / Stack | C1: FPV Cam & FOV Parity | C2: MJPEG/RTSP + 16B UDP Parity | C3: 4-Wheel / Ackermann Physics | C4: Custom Play-Mat Support | C5: Windows Laptop Compute/FPS | C6: Headless CI / Batch | Overall Fit |
|---|---|---|---|---|---|---|---|---|
| **1. CARLA** | Unreal Engine 4/5 + C++/PythonRPC | **High** (full sensor API) | **Low** (custom RPC; needs bridge) | **High** (PhysX/Chaos full-scale car) | **Low** (OpenDRIVE / UE maps, overkill) | **Low** (heavy GPU/VRAM; poor on iGPU) | **Low** (requires headless Vulkan/GPU) | **Poor** |
| **2. AirSim / Colosseum** | Unreal Engine 4/5 (or Unity legacy) + MsgPack RPC | **High** (configurable RGB cam) | **Low** (RPC API; needs UDP/MJPEG shim) | **High** (PhysX car model) | **Low** (UE editor pipeline required) | **Low** (high GPU/RAM footprint) | **Low** (needs UE build + GPU) | **Poor** |
| **3. Gazebo + ROS 2** | Gazebo Harmonic / OGRE2 + DART/Bullet + DDS | **High** (SDF pinhole camera) | **Low** (ROS 2 topics; needs bridge) | **High** (Ackermann plugin / URDF) | **Med** (custom SDF mesh + texture) | **Low** (Linux-first; fragile on native Win) | **Med** (headless gzserver, heavy setup) | **Low–Med** |
| **4. DonkeyCar Sim (`gym-donkeycar`)** | Unity + TCP/JSON WebSocket | **Med** (fixed 160×120 default, tunable) | **Low** (JSON throttle/steer over TCP) | **Med** (arcade RC Unity physics) | **Med** (prebaked tracks; custom needs fork) | **High** (lightweight Unity build) | **Low** (needs graphical Unity instance) | **Med** |
| **5. AWS DeepRacer Sim** | ROS + Gazebo + SageMaker/Docker | **Med** (fixed 160×120 front cam) | **Low** (ROS/RL action space only) | **Med** (1/18th RC Gazebo model) | **Low** (fixed DeepRacer track templates) | **Low** (Docker/Linux/AWS heavy) | **Med** (cloud/container batch, slow) | **Poor** |
| **6. Gym-Duckietown** | Python + OpenGL / pyglet | **Med** (fisheye-calibrated Duckiebot cam) | **Low** (Gym `step([v, ω])` API) | **Low** (2-wheel differential drive, not Ackermann) | **Low** (rigid square tile grid only) | **High** (lightweight Python) | **Med** (OpenGL context / Xvfb quirks on Win) | **Low** |
| **7. CoppeliaSim / Webots** | Custom C++ + Bullet/ODE/Vortex | **High** (vision sensor intrinsics) | **Med** (ZeroMQ/Python API + custom shim) | **High** (4-wheel Ackermann / hinge joints) | **Med** (custom textured plane + mesh) | **Med–High** (runs natively on Windows) | **Med** (headless CLI mode supported) | **Med–High** |
| **8. Hybrid Unity 6 URP + Headless Python FPV Sim (Ours)** | Unity 6 (`6000.7.1f1`) URP/PhysX + Python/OpenCV (`sim_mat_env.py`) | **High** (exact `0.36` focal, `76°` FOV, `-5°` pitch, `0.44 m` height) | **High** (native HTTP MJPEG `:23459` + exact 16B UDP `:23458` + direct Python loop) | **High** (4-WheelCollider AWD + anti-roll + downforce in Unity; Ackermann bicycle in Python) | **High** (exact 60-marker spline, white & dark dash modes, `PlayMatBase.png`) | **High** (Unity URP on Windows; Python headless `>100 FPS` CPU-only) | **High** (deterministic lockstep, zero GPU, native Task 8 triplets) | **Optimal** |

---

## 3. Platform-by-Platform Technical Evaluation

### 1. CARLA (Unreal Engine)
- **Architecture:** Unreal Engine 4/5 server with C++ core and Python client-server RPC API designed for full-scale urban autonomous driving (multi-agent traffic, LiDAR, radar, semantic segmentation, OpenDRIVE `.xodr` road networks).
- **Pros:**
  - Industry-standard photorealistic lighting, weather, and multi-sensor simulation.
  - Mature Ackermann vehicle physics and rich traffic/pedestrian scenario runner.
- **Cons:**
  - **Massive hardware overhead:** Requires a dedicated GPU (6–8+ GB VRAM) and 20+ GB disk footprint; unusable on integrated-GPU Windows laptops and impractical for lightweight CI.
  - **Wrong scale & asset pipeline:** Built for full-scale city streets (OpenDRIVE); authoring a scaled tabletop printed play-mat with exact dash periodicity requires custom UE4/5 editor builds.
  - **Protocol mismatch:** Driven via proprietary Python RPC (`VehicleControl` floats), requiring custom translation layers for both RTSP/MJPEG video and our 16-byte UDP packet protocol.

### 2. Microsoft AirSim / Colosseum
- **Architecture:** Unreal Engine (and legacy Unity) plugin exposing MsgPack-RPC APIs for drones and cars. Microsoft officially archived AirSim in 2023; community maintenance continues via the **Colosseum** fork.
- **Pros:**
  - Clean camera intrinsics configuration and decent PhysX-based car dynamics.
  - Supports Windows natively when compiled with Visual Studio + Unreal Engine.
- **Cons:**
  - **Maintenance & build friction:** Requires building Unreal Engine plugins from source for newer engine versions; legacy Unity support is deprecated and lacks Unity 6 URP compatibility.
  - **Heavy runtime footprint:** Same GPU/VRAM bottleneck as CARLA for a simple flat play-mat scene.
  - **No native RC protocol parity:** Requires writing custom MJPEG streaming and 16-byte UDP listeners on top of MsgPack-RPC.

### 3. Gazebo + ROS 2
- **Architecture:** Open-source robotics simulator (Gazebo Harmonic / Ignition with OGRE2 rendering and DART/Bullet/ODE physics) tightly coupled to ROS 2 DDS middleware (`ros_gz_bridge`).
- **Pros:**
  - Excellent robotics ecosystem, SDF/URDF vehicle modeling, accurate pinhole camera plugins, and headless server (`gz sim -s`) capability.
  - Strong support for Ackermann steering plugins and deterministic simulation clocks (`/clock`).
- **Cons:**
  - **Linux-first ecosystem:** Native Windows support for Gazebo Harmonic + ROS 2 is fragile and officially secondary; developers typically fall back to WSL2 or Docker, adding network/GUI/OpenGL friction on Windows laptops.
  - **Unnecessary middleware complexity:** Our RC car stack is pure Python + OpenCV + raw UDP sockets (`modular_driver` / `smart_driver`). Introducing ROS 2 nodes, DDS discovery, and `cv_bridge` adds substantial engineering overhead with zero hardware benefit.

### 4. DonkeyCar Unity Simulator (`gym-donkeycar`)
- **Architecture:** Prebuilt Unity executable paired with a Python OpenAI Gym wrapper communicating over TCP/WebSocket JSON (`{"msg_type": "control", "steering": ..., "throttle": ...}` + base64 JPEG frames).
- **Pros:**
  - Closest domain match among off-the-shelf tools: explicitly designed for 1/16–1/10 scale monocular-camera RC cars following lane markings.
  - Lightweight enough to run on standard Windows laptops.
- **Cons:**
  - **Protocol & resolution mismatch:** Uses base64-encoded JSON over TCP (default `160×120` RGB) rather than standard HTTP MJPEG/RTSP + 16-byte UDP packets; requires replacing or wrapping `modular_driver`'s I/O layer.
  - **Rigid track customization:** Ships with fixed built-in tracks (Generated Track, Warehouse, Sparkfun AVC). Importing our exact 60-point printed play-mat geometry and testing white vs. black dash polarity requires forking and rebuilding the Unity source project anyway.
  - **No deterministic GPU-free headless mode:** Requires running the Unity graphical executable, limiting fast CPU-only CI batching.

### 5. AWS DeepRacer Simulator
- **Architecture:** Containerized stack combining ROS, Gazebo, Intel OpenVINO/SageMaker RL training, and RoboMaker, built for AWS's 1/18th-scale DeepRacer hardware.
- **Pros:**
  - Purpose-built for monocular lane-following RC cars with realistic scale and lighting randomization.
  - Mature cloud batch evaluation workflows.
- **Cons:**
  - **Tightly coupled to RL & cloud/Docker infrastructure:** Designed around discrete/continuous RL policy rollouts in Linux Docker containers, not classical OpenCV dash-chaining + pure-pursuit control loops over raw UDP.
  - **Poor Windows ergonomics & asset flexibility:** Running `deepracer-for-cloud` locally on Windows requires WSL2 + Docker + significant RAM/CPU, and track customization is constrained to DeepRacer's waypoint format rather than arbitrary printed play-mats.

### 6. Gym-Duckietown
- **Architecture:** Lightweight Python + OpenGL (`pyglet`) simulator for the Duckiebot educational robotics platform.
- **Pros:**
  - Pure Python installation, fast execution, and low hardware requirements.
  - Built specifically for low-cost monocular lane-following education.
- **Cons:**
  - **Wrong kinematics (fatal mismatch):** Models a **2-wheel differential-drive** robot (`[v, ω]`, capable of zero-radius point turns) rather than a **4-wheel Ackermann** RC car. Behaviors like 3-point backup recovery (`BACKUP_ENABLED`), steering servo slew limits, and minimum turning radius cannot be validated faithfully.
  - **Rigid tile-grid world:** Maps must be assembled from discrete square tiles (`straight`, `curve_left`, `3way_left`), which cannot represent our continuous 60-marker organic play-mat spline or smooth variable-radius chicanes.
  - **Headless OpenGL friction on Windows:** Relies on `pyglet`/OpenGL contexts that frequently conflict with headless Windows CI environments.

### 7. CoppeliaSim / Webots
- **Architecture:** General-purpose cross-platform robotics simulators with native Windows installers, ODE/Bullet/Vortex physics, vision sensors, and Python ZeroMQ/controller APIs.
- **Pros:**
  - Strong cross-platform support (runs cleanly on Windows 10/11), headless CLI flags, and accurate 4-wheel Ackermann kinematics.
  - Custom textured ground planes and 3D props (buildings, obstacles, traffic lights) are straightforward to author.
- **Cons:**
  - **Protocol & visual-pipeline gap:** Still requires building custom Python bridges to emulate our HTTP MJPEG/RTSP feed and 16-byte UDP protocol (`0xCA 0x47 0xD5 ... 0x99`).
  - **Licensing & visual fidelity:** CoppeliaSim's commercial/educational licensing tiers and Webots' older OpenGL PBR pipeline offer less flexibility and visual polish than Unity 6 URP for 3D scene rendering, shader control, and interactive HUD/camera switching (`Tab` FPV/Sky view).
  - **Not pure-Python deterministic:** Running fast 500-frame closed-loop regression suites in CI still requires installing and launching an external C++ simulator binary.

### 8. Custom Unity 6 URP + PhysX Hybrid Simulation + Headless Python FPV Play-Mat Simulator (Selected Solution)
- **Architecture:** A **two-layer complementary simulation architecture** tailored directly to our RC car's optics, track, and wire protocol:
  1. **Interactive 3D Layer — Unity 6 (`6000.7.1f1`) URP + PhysX (`the simulation/mini race car project sim/`):**
     - `RCCarPhysicsController.cs`: Real `Rigidbody` (`16 kg`) + 4 `WheelCollider`s (AWD, true inner/outer Ackermann steering `±28°`, `260 deg/s` servo speed, anti-roll bars `380 N/m`, speed-squared downforce `1.2 v²`, overdamped suspension `ζ ≈ 1.10` for bounce-free FPV).
     - `BuildPlayMatTrack.cs`: Exact 60-marker `TrackMarkersUV` closed spline (`20.0 m × 29.232 m`, `2.80 m` road width, `0.764 m` dash period, `PlayMatRoad.png` + `PlayMatBase.png`) surrounded by 3D city props.
     - `SetupRCCarSimulation.cs`: Roof-mounted `FPVCamera` (`0.44 m` world height at `0.76×` scale, `76°` FOV, `-5°` pitch) matching real-car camera-height units, plus `Tab` toggling between **FPV** and **Sky Overview** cameras while FPV streaming continues uninterrupted.
     - **Hybrid Control Modes (`M` key in `RCCarNativeDriver.cs`):**
       - `PythonVideoBridge` (default): `FpvCameraMjpegStreamer.cs` streams offscreen async-GPU-readback HTTP MJPEG (`960×540 @ 30 FPS` on `http://127.0.0.1:23459/stream.mjpg`), and `RCCarUdpReceiver.cs` ingests the **exact 16-byte UDP packet** on `127.0.0.1:23458` (`0xCA 0x47 0xD5`, XOR checksum, `0.40 s` failsafe) sent by unmodified `modular_driver` via `run_unity_sim.py`.
       - `NativeCSharp`: Zero-latency in-Unity C# port of the perception & lap controller (`NativeDashPerception.cs`, `NativeLapController.cs`) for standalone builds without Python.
  2. **Deterministic Headless Layer — Python FPV Play-Mat Simulator (`my-car-control-master/tools/sim_mat_env.py`):**
     - Uses the **exact same 60-point `TrackMarkersUV` spline** and play-mat geometry (`20.0 m × 29.232 m`, `2.80 m` road width, `0.764 m` dash period), plus `--dark-dashes` polarity switching for testing `black`/`auto` modes.
     - Vectorized `cv2.remap` pinhole perspective renderer (`640×360 @ 25.0 FPS`, `FOCAL_FRACTION = 0.36`, `h = 0.44 m`, pitch `-5°`, horizon `~0.57`) feeding unmodified `modular_driver` perception and `LapController` in lockstep.
     - Steps Ackermann bicycle kinematics (`wheelbase = 0.58 m`, `max_steer = 28°`, `260 deg/s` servo slew, `dt = 1/25 s`) directly from the 8-bit `wheel`/`speed` output bytes.
     - Exports standardized Task 8 triplets (`original.mp4`, `overlay.mp4`, `commands.csv`, optional `sky_view.mp4`) with exact frame count and FPS parity, running CPU-only at faster-than-real-time speed in CI and benchmarks.

- **Pros:**
  - **100% protocol & geometry parity:** Zero changes required inside `modular_driver/` to switch between real WiFi hardware and simulation.
  - **Best of both worlds:** Full 3D PBR lighting, shadows, 4-wheel suspension/slip physics, and interactive `Tab` FPV/Sky debugging in Unity 6 **plus** deterministic, zero-GPU, scriptable closed-loop video races and regression tests in Python.
  - **Native Windows ergonomic fit:** Runs directly on Windows 10/11 without Linux, Docker, ROS 2, or multi-GB Unreal Engine builds.
- **Cons:**
  - Requires maintaining two simulation layers (mitigated by sharing the exact 60-point track spline constants, camera intrinsics, and control scaling between `BuildPlayMatTrack.cs` and `sim_mat_env.py`).
  - The Python headless layer uses flat-ground pinhole projection + Ackermann bicycle kinematics (no 3D shadows, pitch/roll suspension bounce, or dynamic 3D traffic), which is why it complements rather than replaces Unity 6.

---

## 4. Engineering Justification: Why the Dual-Layer Hybrid Approach Is Optimal

No single off-the-shelf simulator satisfies all six constraints simultaneously:
- **Heavyweight AV engines** (CARLA, AirSim/Colosseum, AWS DeepRacer) optimize for full-scale urban sensors and cloud GPUs, imposing prohibitive Windows laptop and CI overhead while breaking our 16-byte UDP / RTSP-MJPEG contract.
- **Robotics middleware engines** (Gazebo + ROS 2, CoppeliaSim/Webots) add Linux/DDS or external-API integration complexity without providing native play-mat or 16-byte UDP parity.
- **Lightweight RC/education sims** (`gym-donkeycar`, Gym-Duckietown) either lack Ackermann physics (Duckietown's differential drive), lock users into rigid tile grids or fixed tracks, or require graphical windows that hinder deterministic batch CI.

By pairing our **Hybrid Unity 6 URP + PhysX Play-Mat Simulator** with the **Headless Python FPV Play-Mat Simulator (`sim_mat_env.py`)**, each layer solves the exact half of the verification problem it is best suited for:

```mermaid
flowchart LR
    subgraph L1["Layer 1: Unity 6 URP + PhysX (Interactive 3D Fidelity)"]
        U1["4-WheelCollider AWD + Anti-Roll + Downforce"]
        U2["3D Play-Mat + City Props + Tab FPV/Sky Views"]
        U3["HTTP MJPEG :23459 + 16-Byte UDP :23458"]
    end

    subgraph L2["Layer 2: Headless Python FPV Sim (CI & Benchmarks)"]
        P1["Exact 60-Marker Spline + White/Dark Dash Polarity"]
        P2["Vectorized cv2.remap Pinhole FPV (640x360 @ 25 FPS)"]
        P3["Deterministic Lockstep Ackermann + Task 8 Triplets"]
    end

    subgraph CTRL["Unmodified Autonomous Stack"]
        D["modular_driver / smart_driver\n(Perception + Pure Pursuit + Auto-Speed + Failsafes)"]
    end

    U3 <-->|"Real Wire Protocol"| D
    P2 -->|"Raw FPV Frames"| D
    D -->|"8-bit (wheel, speed)"| P3
```

| Verification Need | Handled By | Why It Matters |
|---|---|---|
| **3D Visuals, Lighting & Suspension Dynamics** | Unity 6 URP + PhysX (`simScene.unity`) | Validates perception robustness under 3D perspective, anisotropic road textures, tire slip, body roll, and live `Tab` FPV/Sky operator inspection. |
| **Wire-Protocol End-to-End Parity** | Unity 6 `PythonVideoBridge` (`FpvCameraMjpegStreamer` + `RCCarUdpReceiver`) | Exercises the exact HTTP/OpenCV stream reader, 16-byte UDP packet encoder, XOR checksum, and `0.40 s` timeout failsafe used on the real WiFi car. |
| **Fast Deterministic CI, Benchmarks & Race Triplets** | Headless Python FPV Sim (`sim_mat_env.py`) | Runs closed-loop 500-frame races in seconds on any Windows CPU with zero Unity Editor dependency, guaranteeing reproducible `% TRACK`, cross-track error, and frame-exact `original.mp4` / `overlay.mp4` / `commands.csv` outputs. |

This dual-layer architecture delivers maximum sim-to-real fidelity for interactive development while keeping automated testing, benchmarking, and Task 8 race recording fast, deterministic, and portable on standard Windows hardware.
