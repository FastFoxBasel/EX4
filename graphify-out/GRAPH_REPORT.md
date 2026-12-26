# Graph Report - EX4  (2026-12-26)

## Corpus Check
- 52 files · ~94,597 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1207 nodes · 2570 edges · 159 communities (28 shown, 131 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 156 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Lap Controller State Machine
- Unity Native & Bridge Driver
- Race Pipeline Test Suite (1)
- Base Dash Perception
- 16-Byte UDP Car Protocol (1)
- SRS & Architecture Docs
- Unity Native Driver Config (1)
- Unity C# Lap Controller
- Headless Python FPV Simulator
- Unity Play-Mat Track Builder
- 2D Minimap & Run Telemetry (1)
- Race Pipeline Test Suite (2)
- Control Loop & Results Docs
- Unity HTTP MJPEG Streamer (1)
- Unity C# Dash Perception (1)
- Unity 4-WheelCollider Physics
- Sim & Real Benchmark Harness (1)
- Unity Legacy Bridge Controller
- Auto-Color Scanner & Finder (1)
- Unity OnGUI Telemetry HUD
- Auto-Color Scanner & Finder (2)
- Shared Driver Loop & Recorder (1)
- Shared Driver Loop & Recorder (2)
- Live OpenCV Tuning Panel (1)
- Unity C# Dash Perception (2)
- Unity C# Ground Camera (1)
- 2D Minimap & Run Telemetry (2)
- Unity C# Ground Camera (2)
- Shared Driver Loop & Recorder (3)
- Unity HTTP MJPEG Streamer (2)
- Shared Driver Loop & Recorder (4)
- Unity Native Driver Config (2)
- Ground Camera & Frame Capture
- White Dash & Paint Perception
- 16-Byte UDP Car Protocol (2)
- Shared Driver Loop & Recorder (5)
- Unity C# Dash Perception (3)
- Unity Scene Auto-Setup
- OpenCL GPU Acceleration
- Sim & Real Benchmark Harness (2)
- Assembly-Csharp
- Packages-Lock (1)
- Manifest (1)
- Manifest (2)
- Packages-Lock (2)
- Manifest (3)
- Packages-Lock (3)
- Packages-Lock (4)
- Packages-Lock (5)
- Packages-Lock (6)
- Manifest (4)
- Manifest (5)
- Manifest (6)
- Packages-Lock (7)
- Manifest (7)
- Manifest (8)
- Manifest (9)
- Manifest (10)
- Packages-Lock (8)
- Manifest (11)
- Manifest (12)
- Manifest (13)
- Packages-Lock (9)
- Manifest (14)
- Manifest (15)
- Manifest (16)
- Manifest (17)
- Manifest (18)
- Manifest (19)
- Manifest (20)
- Manifest (21)
- Manifest (22)
- Manifest (23)
- Manifest (24)
- Manifest (25)
- Packages-Lock (10)
- Packages-Lock (11)
- Manifest (26)
- Manifest (27)
- Packages-Lock (12)
- Packages-Lock (13)
- Manifest (28)
- Packages-Lock (14)
- Packages-Lock (15)
- Packages-Lock (16)
- Packages-Lock (17)
- Packages-Lock (18)
- Manifest (29)
- Manifest (30)
- Manifest (31)
- Manifest (32)
- Manifest (33)
- Manifest (34)
- Manifest (35)
- Manifest (36)
- Manifest (37)
- Manifest (38)
- Manifest (39)
- Manifest (40)
- Manifest (41)
- Manifest (42)
- Manifest (43)
- Manifest (44)
- Manifest (45)
- Manifest (46)
- Manifest (47)
- Manifest (48)
- Manifest (49)
- Packages-Lock (19)
- Packages-Lock (20)
- Packages-Lock (21)
- Packages-Lock (22)
- Packages-Lock (23)
- Packages-Lock (24)
- Packages-Lock (25)
- Packages-Lock (26)
- Packages-Lock (27)
- Packages-Lock (28)
- Packages-Lock (29)
- Packages-Lock (30)
- Packages-Lock (31)
- Packages-Lock (32)
- Packages-Lock (33)
- Packages-Lock (34)
- Packages-Lock (35)
- Packages-Lock (36)
- Packages-Lock (37)
- Packages-Lock (38)

## God Nodes (most connected - your core abstractions)
1. `RCCarNativeDriver` - 66 edges
2. `LapController` - 46 edges
3. `AdaptiveDashFinder` - 46 edges
4. `run()` - 46 edges
5. `NativeLapController` - 43 edges
6. `RCCarPhysicsController` - 42 edges
7. `BaseDashFinder` - 42 edges
8. `FpvCameraMjpegStreamer` - 39 edges
9. `Perception` - 32 edges
10. `RCCarSimController` - 31 edges

## Surprising Connections (you probably didn't know these)
- `Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py)` --implements--> `Headless Python FPV Play-Mat Simulator (sim_mat_env.py)`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver)` --implements--> `Hybrid Unity 6 3D Simulation`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `16-Byte UDP Actuation & Failsafe Interface` --references--> `16-Byte UDP Drive Packet Protocol`  [INFERRED]
  docs/SRS.md → README.md
- `LapController` --uses--> `GhostPursuit`  [INFERRED]
  my-car-control-master/modular_driver/controller.py → my-car-control-master/modular_driver/map_memory.py
- `LapController` --uses--> `Dash`  [INFERRED]
  my-car-control-master/modular_driver/controller.py → my-car-control-master/modular_driver/models.py

## Import Cycles
- 2-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_black.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/display.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 4-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 4-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_black.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`

## Hyperedges (group relationships)
- **Smart Road Perception and Behavior Stack** — docs_srs_fr13_yolo_tracker, docs_srs_fr14_15_smart_lane_width, docs_srs_fr16_17_behavior_fsm, docs_srs_fr18_virtual_pedestrian [EXTRACTED 1.00]
- **Smart-Road YOLO11n Training, Calibration & Behavioral Verification Flow** — docs_training_and_benchmark_yolo_pipeline, docs_training_and_benchmark_physical_calibration, docs_control_loop_smart_behavior, docs_testing_strategy_layer2_smart_stack [EXTRACTED 1.00]
- **Standardized Race Triplet Verification Pipeline** — docs_srs_race_triplet_spec, docs_optimal_simulation_python_sim, docs_optimal_simulation_verification_results, readme_race_recorder [EXTRACTED 1.00]
- **Task 8 Synchronized Race Triplet Recording & Verification Protocol** — docs_control_loop_triplet_recorder, docs_races_catalog_triplet_spec, docs_races_catalog_sim_races, docs_races_catalog_real_races, docs_testing_strategy_layer3_triplet_integration [EXTRACTED 1.00]
- **Video-Driven Perception, Planning & Actuation Pipeline** — docs_control_loop_video_capture, docs_control_loop_ground_camera, docs_control_loop_dash_perception, docs_control_loop_pure_pursuit, docs_control_loop_lap_controller, docs_control_loop_hardware_failsafe [EXTRACTED 1.00]
- **Video-in-the-Loop Closed Control Flow** — docs_optimal_simulation_unity_bridge, docs_optimal_simulation_python_sim, docs_srs_fr01_02_video_ground_camera, docs_srs_fr07_09_pursuit_control, docs_srs_udp_actuation_interface [EXTRACTED 1.00]

## Communities (159 total, 131 thin omitted)

### Community 0 - "Lap Controller State Machine"
Cohesion: 0.06
Nodes (6): clamp(), LapController, LocalDashMemory, MemoryDash, Command, Perception

### Community 1 - "Unity Native & Bridge Driver"
Cohesion: 0.06
Nodes (23): RCCarNativeDriver, Controller, CropTopPx, Finder, IsArmed, IsLocked, IsPythonBridgeMode, LastCommand (+15 more)

### Community 2 - "Race Pipeline Test Suite (1)"
Cohesion: 0.06
Nodes (20): check_races_directory(), _FakeUdpSocket, main(), _make_straight_perception(), _probe_video(), test_closed_loop_sim(), test_geometry_helpers(), test_ground_camera_round_trip() (+12 more)

### Community 4 - "16-Byte UDP Car Protocol (1)"
Cohesion: 0.12
Nodes (3): crop_top_fraction(), prepare_frame(), PreparedFrame

### Community 5 - "SRS & Architecture Docs"
Cohesion: 0.07
Nodes (46): 4-Substep Ackermann Bicycle Kinematics (BicycleState), Optimal Simulation Architecture & Calibration, Vectorized cv2.remap Pinhole FPV Projection (640x360 @ 25 fps), 60-Marker Play-Mat Spline Geometry Parity (BuildPlayMatTrack.cs / sim_mat_env.py), Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py), Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver), RCCarNativeDriver Dual Mode (PythonVideoBridge / NativeCSharp) & RCCarNativeHud, Unity Python Bridge Launcher (run_unity_sim.py) (+38 more)

### Community 6 - "Unity Native Driver Config (1)"
Cohesion: 0.09
Nodes (7): RCCar.Native, PythonDriverBuildCopier, callbackOrder, DriverControlMode, NativeCSharp, PythonVideoBridge, WheelTelemetry

### Community 7 - "Unity C# Lap Controller"
Cohesion: 0.13
Nodes (13): DriverCommand, PerceptionResult, ChainCount, NativeLapController, AimBearing, Armed, AutoSpeedLevel, BackupPhase (+5 more)

### Community 8 - "Headless Python FPV Simulator"
Cohesion: 0.06
Nodes (14): create_minimap(), BicycleState, _build_driver_stack(), _catmull_rom_closed(), _find_unity_base_texture(), main(), parse_args(), PlayMatWorld (+6 more)

### Community 11 - "Race Pipeline Test Suite (2)"
Cohesion: 0.10
Nodes (11): dist_to_polyline(), nearest_arclength(), offset_polyline(), point_along(), signed_angle(), GhostPursuit, _build_parser(), _inspect_video() (+3 more)

### Community 12 - "Control Loop & Results Docs"
Cohesion: 0.12
Nodes (33): Assignment Conclusion & Framework Results, Recommended Future Work, Observed Limitations & Failure Modes, Sim-to-Real Camera & Track Calibration Parity, Four Unified Video-Driven Execution Targets, Vision-Driven Automatic Speed Control, LocalDashMemory Rolling Dead-Reckoning, Multi-Variant Dash Segmentation & Beam-Search Chaining (+25 more)

### Community 13 - "Unity HTTP MJPEG Streamer (1)"
Cohesion: 0.10
Nodes (6): FpvCameraMjpegStreamer, ActualStreamFps, ConnectedClients, IsStreaming, Resolution, StreamUrl

### Community 14 - "Unity C# Dash Perception (1)"
Cohesion: 0.11
Nodes (16): AdaptiveDashFinder, BufferHeight, BufferWidth, Cam, ChainState, Value, Horizon, LabA (+8 more)

### Community 15 - "Unity 4-WheelCollider Physics"
Cohesion: 0.12
Nodes (11): RCCarPhysicsController, CollisionCount, CurrentSteerDeg, ForwardSpeed, LastImpactSpeed, LateralAccel, ManualOverrideActive, ShowingOverview (+3 more)

### Community 16 - "Sim & Real Benchmark Harness (1)"
Cohesion: 0.11
Nodes (12): benchmark_onnx_detector(), benchmark_sim_scenario(), benchmark_video(), _build_finder_and_profile(), compute_composite_score(), compute_metrics(), default_real_scenarios(), default_sim_scenarios() (+4 more)

### Community 18 - "Auto-Color Scanner & Finder (1)"
Cohesion: 0.11
Nodes (7): describe_color_lab(), estimate_road_lab(), lab_to_bgr(), make_profile(), MatColorScanner, _measure_chain_dash_lab(), ScanResult

### Community 20 - "Auto-Color Scanner & Finder (2)"
Cohesion: 0.10
Nodes (3): GroundCamera, AdaptiveDashFinder, ColorProfile

### Community 21 - "Shared Driver Loop & Recorder (1)"
Cohesion: 0.13
Nodes (4): DriveTimer, format_timer(), run(), prep_frame()

### Community 22 - "Shared Driver Loop & Recorder (2)"
Cohesion: 0.17
Nodes (5): disable_gpu(), enable_gpu(), AlreadyRunningError, DriverVariant, main()

### Community 23 - "Live OpenCV Tuning Panel (1)"
Cohesion: 0.16
Nodes (3): build_auto_speed_tuning_panel(), TuningPanel, TuningParam

### Community 24 - "Unity C# Dash Perception (2)"
Cohesion: 0.23
Nodes (3): ColorLab, Vote, LabColor

### Community 25 - "Unity C# Ground Camera (1)"
Cohesion: 0.14
Nodes (10): GroundCameraModel, CropTop, Cx, F, FullHeight, Height, Horizon, Width (+2 more)

### Community 26 - "2D Minimap & Run Telemetry (2)"
Cohesion: 0.18
Nodes (7): compute_video_layout(), _draw_footer(), draw_ground_grid(), _draw_header(), _draw_keycap_row(), _draw_telemetry_strip(), draw_view()

### Community 28 - "Shared Driver Loop & Recorder (3)"
Cohesion: 0.17
Nodes (5): apply_unity_patches(), install_hires_view(), main(), _resolve_driver_root(), wait_for_stream()

### Community 29 - "Unity HTTP MJPEG Streamer (2)"
Cohesion: 0.18
Nodes (6): RCCarUdpReceiver, HasActiveLink, LatestSteeringByte, LatestThrottleByte, PacketCount, SecondsSinceLastPacket

### Community 31 - "Unity Native Driver Config (2)"
Cohesion: 0.18
Nodes (9): ColorProfile, ShortLabel, LineMode, Inside, Off, Racing, NativeDriverConfig, RejectInfo (+1 more)

### Community 32 - "Ground Camera & Frame Capture"
Cohesion: 0.24
Nodes (3): LatestFrame, latency_test(), parse_args()

### Community 34 - "16-Byte UDP Car Protocol (2)"
Cohesion: 0.33
Nodes (4): build_packet(), main(), send_drive(), stop_and_center()

### Community 36 - "Unity C# Dash Perception (3)"
Cohesion: 0.22
Nodes (4): MatColorScanner, BestHorizon, Locked, Profile

## Knowledge Gaps
- **185 isolated node(s):** `Controller`, `CropTopPx`, `Finder`, `IsArmed`, `IsLocked` (+180 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 497 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **131 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `RCCarNativeDriver` connect `Unity Native & Bridge Driver` to `Unity C# Dash Perception (3)`, `Unity Scene Auto-Setup`, `Unity Native Driver Config (1)`, `Unity C# Lap Controller`, `Unity HTTP MJPEG Streamer (1)`, `Unity C# Dash Perception (1)`, `Unity 4-WheelCollider Physics`, `Unity OnGUI Telemetry HUD`, `Unity HTTP MJPEG Streamer (2)`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `LapController` (e.g. with `GhostPursuit` and `LocalDashMemory`) actually correct?**
  _`LapController` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Controller`, `CropTopPx`, `Finder` to the rest of the system?**
  _185 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Lap Controller State Machine` be split into smaller, more focused modules?**
  _Cohesion score 0.06394027913015254 - nodes in this community are weakly interconnected._
- **Why does `run()` connect `Shared Driver Loop & Recorder (1)` to `Ground Camera & Frame Capture`, `Lap Controller State Machine`, `Race Pipeline Test Suite (1)`, `Shared Driver Loop & Recorder (5)`, `16-Byte UDP Car Protocol (1)`, `Headless Python FPV Simulator`, `Race Pipeline Test Suite (2)`, `Auto-Color Scanner & Finder (1)`, `Auto-Color Scanner & Finder (2)`, `Shared Driver Loop & Recorder (2)`, `Live OpenCV Tuning Panel (1)`, `2D Minimap & Run Telemetry (2)`, `Shared Driver Loop & Recorder (4)`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 21 inferred relationships involving `run()` (e.g. with `.arm()` and `.auto_speed_throttle_bounds()`) actually correct?**
  _`run()` has 21 INFERRED edges - model-reasoned connections that need verification._
- **Should `Unity Native & Bridge Driver` be split into smaller, more focused modules?**
  _Cohesion score 0.05807622504537205 - nodes in this community are weakly interconnected._