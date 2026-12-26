# Graph Report - EX4  (2026-12-26)

## Corpus Check
- 51 files · ~98,437 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 123 file(s) not represented in the graph (top: .meta 82, .mat 14, .asset 10)
- WARNING: 123 of 174 files seen (71%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1212 nodes · 2633 edges · 161 communities (26 shown, 135 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 173 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Lap Controller State Machine
- Shared Driver Loop & Recorder (1)
- 2D Minimap & Run Telemetry
- Unity Native Driver Config
- Race Pipeline Test Suite (1)
- Unity HTTP MJPEG Streamer
- SRS & Architecture Docs
- Sim & Real Benchmark Harness
- Headless Python FPV Simulator
- Unity C# Lap Controller (1)
- Unity Native & Bridge Driver (1)
- Control Loop & Results Docs
- Auto-Color Scanner & Finder (1)
- Unity 4-WheelCollider Physics
- Shared Driver Loop & Recorder (2)
- Unity Play-Mat Track Builder
- Unity OnGUI Telemetry HUD
- Historical CSV Log Auditor
- 16-Byte UDP Car Protocol
- Unity C# Ground Camera (1)
- Unity Python Bridge Launcher
- Unity Legacy Bridge Controller
- Live OpenCV Tuning Panel (1)
- Unity C# Dash Perception (1)
- Unity C# Ground Camera (2)
- OpenCL GPU Acceleration
- Unity C# Dash Perception (2)
- Unity C# Dash Perception (3)
- Unity RC Car Prefab Builder
- Ground Camera & Frame Capture (1)
- Base Dash Perception (1)
- Ground Camera & Frame Capture (2)
- Unity Scene Auto-Setup
- Base Dash Perception (4)
- Auto-Color Scanner & Finder (2)
- Unity C# Dash Perception (4)
- Auto-Color Scanner & Finder (3)
- Unity C# Lap Controller (2)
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
2. `LapController` - 51 edges
3. `run()` - 46 edges
4. `AdaptiveDashFinder` - 46 edges
5. `NativeLapController` - 43 edges
6. `BaseDashFinder` - 42 edges
7. `RCCarPhysicsController` - 42 edges
8. `FpvCameraMjpegStreamer` - 39 edges
9. `Perception` - 34 edges
10. `RCCarSimController` - 31 edges

## Surprising Connections (you probably didn't know these)
- `Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py)` --implements--> `Headless Python FPV Play-Mat Simulator (sim_mat_env.py)`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver)` --implements--> `Hybrid Unity 6 3D Simulation`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `16-Byte UDP Actuation & Failsafe Interface` --references--> `16-Byte UDP Drive Packet Protocol`  [INFERRED]
  docs/SRS.md → README.md
- `main()` --calls--> `disable_gpu()`  [EXTRACTED]
  my-car-control-master/modular_driver/runner.py → my-car-control-master/modular_driver/accel.py
- `draw_ground_grid()` --uses--> `GroundCamera`  [INFERRED]
  my-car-control-master/modular_driver/display.py → my-car-control-master/modular_driver/camera.py

## Import Cycles
- 2-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/display.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_black.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/__init__.py`
- 3-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/__init__.py`
- 4-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_black.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`
- 4-file cycle: `my-car-control-master/modular_driver/__init__.py -> my-car-control-master/modular_driver/perception_white.py -> my-car-control-master/modular_driver/perception_base.py -> my-car-control-master/modular_driver/camera.py -> my-car-control-master/modular_driver/__init__.py`

## Hyperedges (group relationships)
- **Smart Road Perception and Behavior Stack** — docs_srs_fr13_yolo_tracker, docs_srs_fr14_15_smart_lane_width, docs_srs_fr16_17_behavior_fsm, docs_srs_fr18_virtual_pedestrian [EXTRACTED 1.00]
- **Smart-Road YOLO11n Training, Calibration & Behavioral Verification Flow** — docs_training_and_benchmark_yolo_pipeline, docs_training_and_benchmark_physical_calibration, docs_control_loop_smart_behavior, docs_testing_strategy_layer2_smart_stack [EXTRACTED 1.00]
- **Standardized Race Triplet Verification Pipeline** — docs_srs_race_triplet_spec, docs_optimal_simulation_python_sim, docs_optimal_simulation_verification_results, readme_race_recorder [EXTRACTED 1.00]
- **Task 8 Synchronized Race Triplet Recording & Verification Protocol** — docs_control_loop_triplet_recorder, docs_races_catalog_triplet_spec, docs_races_catalog_sim_races, docs_races_catalog_real_races, docs_testing_strategy_layer3_triplet_integration [EXTRACTED 1.00]
- **Video-Driven Perception, Planning & Actuation Pipeline** — docs_control_loop_video_capture, docs_control_loop_ground_camera, docs_control_loop_dash_perception, docs_control_loop_pure_pursuit, docs_control_loop_lap_controller, docs_control_loop_hardware_failsafe [EXTRACTED 1.00]
- **Video-in-the-Loop Closed Control Flow** — docs_optimal_simulation_unity_bridge, docs_optimal_simulation_python_sim, docs_srs_fr01_02_video_ground_camera, docs_srs_fr07_09_pursuit_control, docs_srs_udp_actuation_interface [EXTRACTED 1.00]

## Communities (161 total, 135 thin omitted)

### Community 0 - "Lap Controller State Machine"
Cohesion: 0.06
Nodes (6): clamp(), LapController, LocalDashMemory, MemoryDash, Command, Perception

### Community 1 - "Shared Driver Loop & Recorder (1)"
Cohesion: 0.06
Nodes (10): CarController, SafeSender, SingleInstanceLock, DriveTimer, format_timer(), run(), prep_frame(), _FakeUdpSocket (+2 more)

### Community 2 - "2D Minimap & Run Telemetry"
Cohesion: 0.08
Nodes (8): compute_video_layout(), _draw_footer(), draw_ground_grid(), _draw_header(), _draw_keycap_row(), _draw_telemetry_strip(), draw_view(), Minimap

### Community 3 - "Unity Native Driver Config"
Cohesion: 0.07
Nodes (12): RCCar.Native, PythonDriverBuildCopier, callbackOrder, LineMode, Inside, Off, Racing, NativeDriverConfig (+4 more)

### Community 4 - "Race Pipeline Test Suite (1)"
Cohesion: 0.09
Nodes (16): dist_to_polyline(), nearest_arclength(), offset_polyline(), point_along(), signed_angle(), GhostPursuit, check_races_directory(), main() (+8 more)

### Community 5 - "Unity HTTP MJPEG Streamer"
Cohesion: 0.06
Nodes (12): FpvCameraMjpegStreamer, ActualStreamFps, ConnectedClients, IsStreaming, Resolution, StreamUrl, RCCarUdpReceiver, HasActiveLink (+4 more)

### Community 6 - "SRS & Architecture Docs"
Cohesion: 0.07
Nodes (46): 4-Substep Ackermann Bicycle Kinematics (BicycleState), Optimal Simulation Architecture & Calibration, Vectorized cv2.remap Pinhole FPV Projection (640x360 @ 25 fps), 60-Marker Play-Mat Spline Geometry Parity (BuildPlayMatTrack.cs / sim_mat_env.py), Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py), Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver), RCCarNativeDriver Dual Mode (PythonVideoBridge / NativeCSharp) & RCCarNativeHud, Unity Python Bridge Launcher (run_unity_sim.py) (+38 more)

### Community 7 - "Sim & Real Benchmark Harness"
Cohesion: 0.09
Nodes (14): BlackDashFinder, WhiteDashFinder, benchmark_onnx_detector(), benchmark_sim_scenario(), benchmark_video(), _build_finder_and_profile(), compute_composite_score(), compute_metrics() (+6 more)

### Community 8 - "Headless Python FPV Simulator"
Cohesion: 0.07
Nodes (11): BicycleState, _build_driver_stack(), _catmull_rom_closed(), _find_unity_base_texture(), PlayMatWorld, draw_ribbon(), world_pts_to_px(), _resample_closed_arclength() (+3 more)

### Community 9 - "Unity C# Lap Controller (1)"
Cohesion: 0.14
Nodes (11): PerceptionResult, ChainCount, NativeLapController, AimBearing, Armed, AutoSpeedLevel, GainFactor, LeftRange (+3 more)

### Community 10 - "Unity Native & Bridge Driver (1)"
Cohesion: 0.09
Nodes (23): RCCarNativeDriver, Controller, CropTopPx, Finder, IsArmed, IsLocked, IsPythonBridgeMode, LastCommand (+15 more)

### Community 11 - "Control Loop & Results Docs"
Cohesion: 0.12
Nodes (33): Assignment Conclusion & Framework Results, Recommended Future Work, Observed Limitations & Failure Modes, Sim-to-Real Camera & Track Calibration Parity, Four Unified Video-Driven Execution Targets, Vision-Driven Automatic Speed Control, LocalDashMemory Rolling Dead-Reckoning, Multi-Variant Dash Segmentation & Beam-Search Chaining (+25 more)

### Community 12 - "Auto-Color Scanner & Finder (1)"
Cohesion: 0.09
Nodes (8): PreparedFrame, describe_color_lab(), estimate_road_lab(), lab_to_bgr(), make_profile(), MatColorScanner, _measure_chain_dash_lab(), ScanResult

### Community 13 - "Unity 4-WheelCollider Physics"
Cohesion: 0.11
Nodes (11): RCCarPhysicsController, CollisionCount, CurrentSteerDeg, ForwardSpeed, LastImpactSpeed, LateralAccel, ManualOverrideActive, ShowingOverview (+3 more)

### Community 14 - "Shared Driver Loop & Recorder (2)"
Cohesion: 0.18
Nodes (6): create_minimap(), DriverVariant, main(), parse_args(), main(), parse_args()

### Community 17 - "Historical CSV Log Auditor"
Cohesion: 0.15
Nodes (12): audit_single_csv(), _classify_legacy_type(), LogAuditRow, main(), print_summary(), run_audit(), _safe_float(), _build_parser() (+4 more)

### Community 18 - "16-Byte UDP Car Protocol"
Cohesion: 0.15
Nodes (4): build_packet(), main(), send_drive(), stop_and_center()

### Community 19 - "Unity C# Ground Camera (1)"
Cohesion: 0.13
Nodes (10): GroundCameraModel, CropTop, Cx, F, FullHeight, Height, Horizon, Width (+2 more)

### Community 21 - "Unity Python Bridge Launcher"
Cohesion: 0.10
Nodes (5): apply_unity_patches(), install_hires_view(), main(), _resolve_driver_root(), wait_for_stream()

### Community 23 - "Live OpenCV Tuning Panel (1)"
Cohesion: 0.16
Nodes (3): build_auto_speed_tuning_panel(), TuningPanel, TuningParam

### Community 24 - "Unity C# Dash Perception (1)"
Cohesion: 0.22
Nodes (6): ColorLab, Vote, ColorProfile, ShortLabel, LabColor, ScanResult

### Community 26 - "OpenCL GPU Acceleration"
Cohesion: 0.13
Nodes (6): disable_gpu(), enable_gpu(), to_device(), to_host(), crop_top_fraction(), prepare_frame()

### Community 27 - "Unity C# Dash Perception (2)"
Cohesion: 0.14
Nodes (12): AdaptiveDashFinder, BufferHeight, BufferWidth, Cam, Horizon, LabA, LabB, LabL (+4 more)

### Community 28 - "Unity C# Dash Perception (3)"
Cohesion: 0.22
Nodes (4): ChainState, Value, LinkOption, Dash

### Community 30 - "Ground Camera & Frame Capture (1)"
Cohesion: 0.17
Nodes (3): LatestFrame, AlreadyRunningError, latency_test()

### Community 39 - "Unity C# Dash Perception (4)"
Cohesion: 0.29
Nodes (4): MatColorScanner, BestHorizon, Locked, Profile

## Knowledge Gaps
- **185 isolated node(s):** `callbackOrder`, `IsStreaming`, `ConnectedClients`, `ActualStreamFps`, `Resolution` (+180 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 503 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **135 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `RCCarNativeDriver` connect `Unity Native & Bridge Driver (1)` to `Unity Native Driver Config`, `Unity Scene Auto-Setup`, `Unity HTTP MJPEG Streamer`, `Unity C# Dash Perception (4)`, `Unity C# Lap Controller (2)`, `Unity C# Lap Controller (1)`, `Unity 4-WheelCollider Physics`, `Unity OnGUI Telemetry HUD`, `Unity C# Ground Camera (1)`, `Unity Native & Bridge Driver (2)`, `Unity C# Dash Perception (2)`?**
  _High betweenness centrality (0.042) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `LapController` (e.g. with `GhostPursuit` and `LocalDashMemory`) actually correct?**
  _`LapController` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `callbackOrder`, `IsStreaming`, `ConnectedClients` to the rest of the system?**
  _185 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Lap Controller State Machine` be split into smaller, more focused modules?**
  _Cohesion score 0.06493506493506493 - nodes in this community are weakly interconnected._
- **Why does `BaseDashFinder` connect `Base Dash Perception (4)` to `Lap Controller State Machine`, `Ground Camera & Frame Capture (2)`, `Base Dash Perception (2)`, `Base Dash Perception (3)`, `Race Pipeline Test Suite (1)`, `White Dash & Paint Perception`, `Auto-Color Scanner & Finder (2)`, `Sim & Real Benchmark Harness`, `Auto-Color Scanner & Finder (3)`, `Auto-Color Scanner & Finder (1)`, `Shared Driver Loop & Recorder (2)`, `16-Byte UDP Car Protocol`, `Ground Camera & Frame Capture (1)`, `Base Dash Perception (1)`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Are the 21 inferred relationships involving `run()` (e.g. with `.arm()` and `.auto_speed_throttle_bounds()`) actually correct?**
  _`run()` has 21 INFERRED edges - model-reasoned connections that need verification._
- **Should `Shared Driver Loop & Recorder (1)` be split into smaller, more focused modules?**
  _Cohesion score 0.058001397624039136 - nodes in this community are weakly interconnected._