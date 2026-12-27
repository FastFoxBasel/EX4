# Graph Report - EX4  (2026-12-27)

## Corpus Check
- 50 files · ~94,265 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1199 nodes · 2439 edges · 158 communities (26 shown, 132 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 117 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Lap Controller State Machine
- Race Pipeline Test Suite (1)
- Sim & Real Benchmark Harness (1)
- Base Dash Perception
- SRS & Architecture Docs
- Auto-Color Scanner & Finder (1)
- Unity Native Driver Config (1)
- Unity Play-Mat Track Builder
- Unity C# Lap Controller
- Unity Native & Bridge Driver
- Headless Python FPV Simulator
- 2D Minimap & Run Telemetry (1)
- Control Loop & Results Docs
- Shared Driver Loop & Recorder (3)
- Unity HTTP MJPEG Streamer (1)
- Unity 4-WheelCollider Physics
- Shared Driver Loop & Recorder (2)
- Unity OnGUI Telemetry HUD
- Unity Legacy Bridge Controller
- 16-Byte UDP Car Protocol (1)
- Race Pipeline Test Suite (2)
- Unity Native & Bridge Driver
- Unity C# Ground Camera (2)
- Unity C# Ground Camera (1)
- Unity C# Dash Perception (1)
- 2D Minimap & Run Telemetry (2)
- Live OpenCV Tuning Panel (1)
- 16-Byte UDP Car Protocol (1)
- Unity C# Dash Perception (2)
- Auto-Color Scanner & Finder (2)
- Unity HTTP MJPEG Streamer (2)
- White Dash & Paint Perception
- Shared Driver Loop & Recorder (5)
- Shared Driver Loop & Recorder (4)
- Unity Native Driver Config (2)
- Unity C# Dash Perception (1)
- Unity Scene Auto-Setup
- Unity C# Dash Perception (3)
- Ground Camera & Frame Capture
- Assembly-Csharp
- Unity Native Driver Config (1)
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
2. `AdaptiveDashFinder` - 46 edges
3. `LapController` - 46 edges
4. `NativeLapController` - 43 edges
5. `RCCarPhysicsController` - 42 edges
6. `BaseDashFinder` - 38 edges
7. `FpvCameraMjpegStreamer` - 37 edges
8. `run()` - 36 edges
9. `RCCarSimController` - 31 edges
10. `RCCarNativeHud` - 29 edges

## Surprising Connections (you probably didn't know these)
- `Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py)` --implements--> `Headless Python FPV Play-Mat Simulator (sim_mat_env.py)`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver)` --implements--> `Hybrid Unity 6 3D Simulation`  [INFERRED]
  docs/OPTIMAL_SIMULATION.md → README.md
- `16-Byte UDP Actuation & Failsafe Interface` --references--> `16-Byte UDP Drive Packet Protocol`  [INFERRED]
  docs/SRS.md → README.md
- `AdaptiveDashFinder` --uses--> `GroundCamera`  [INFERRED]
  my-car-control-master/modular_driver/perception_auto.py → my-car-control-master/modular_driver/camera.py
- `WhiteDashFinder` --uses--> `GroundCamera`  [INFERRED]
  my-car-control-master/modular_driver/perception_white.py → my-car-control-master/modular_driver/camera.py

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

## Communities (158 total, 132 thin omitted)

### Community 0 - "Lap Controller State Machine"
Cohesion: 0.07
Nodes (4): LapController, DriveTimer, format_timer(), run()

### Community 1 - "Race Pipeline Test Suite (1)"
Cohesion: 0.05
Nodes (16): BlackDashFinder, check_races_directory(), _FakeUdpSocket, main(), _make_straight_perception(), _probe_video(), test_border_rejection_and_seek_ahead(), test_closed_loop_sim() (+8 more)

### Community 2 - "Sim & Real Benchmark Harness (1)"
Cohesion: 0.07
Nodes (24): audit_single_csv(), _classify_legacy_type(), LogAuditRow, main(), print_summary(), run_audit(), _safe_float(), benchmark_onnx_detector() (+16 more)

### Community 4 - "SRS & Architecture Docs"
Cohesion: 0.07
Nodes (46): 4-Substep Ackermann Bicycle Kinematics (BicycleState), Optimal Simulation Architecture & Calibration, Vectorized cv2.remap Pinhole FPV Projection (640x360 @ 25 fps), 60-Marker Play-Mat Spline Geometry Parity (BuildPlayMatTrack.cs / sim_mat_env.py), Layer 2: Headless Python FPV Play-Mat Simulator (sim_mat_env.py), Layer 1: Unity 6 Hybrid Bridge (FpvCameraMjpegStreamer + RCCarUdpReceiver), RCCarNativeDriver Dual Mode (PythonVideoBridge / NativeCSharp) & RCCarNativeHud, Unity Python Bridge Launcher (run_unity_sim.py) (+38 more)

### Community 5 - "Auto-Color Scanner & Finder (1)"
Cohesion: 0.08
Nodes (11): GroundCamera, PreparedFrame, Dash, Perception, describe_color_lab(), estimate_road_lab(), lab_to_bgr(), make_profile() (+3 more)

### Community 6 - "Unity Native Driver Config (1)"
Cohesion: 0.10
Nodes (4): RCCar.Native, PythonDriverBuildCopier, callbackOrder, WheelTelemetry

### Community 8 - "Unity C# Lap Controller"
Cohesion: 0.12
Nodes (11): NativeDriverConfig, NativeLapController, AimBearing, Armed, AutoSpeedLevel, BackupPhase, GainFactor, LeftRange (+3 more)

### Community 9 - "Unity Native & Bridge Driver"
Cohesion: 0.08
Nodes (23): RCCarNativeDriver, Controller, CropTopPx, Finder, IsArmed, IsLocked, IsPythonBridgeMode, LastCommand (+15 more)

### Community 10 - "Headless Python FPV Simulator"
Cohesion: 0.07
Nodes (10): BicycleState, _build_driver_stack(), _find_unity_base_texture(), main(), parse_args(), PlayMatWorld, draw_ribbon(), world_pts_to_px() (+2 more)

### Community 12 - "Control Loop & Results Docs"
Cohesion: 0.12
Nodes (32): Assignment Conclusion & Framework Results, Recommended Future Work, Observed Limitations & Failure Modes, Sim-to-Real Camera & Track Calibration Parity, Four Unified Video-Driven Execution Targets, Vision-Driven Automatic Speed Control, Multi-Variant Dash Segmentation & Beam-Search Chaining, Video-Driven Control Loop & Race Recording Framework (+24 more)

### Community 13 - "Shared Driver Loop & Recorder (3)"
Cohesion: 0.10
Nodes (11): build_packet(), clamp(), main(), send_drive(), stop_and_center(), latency_test(), apply_unity_patches(), install_hires_view() (+3 more)

### Community 14 - "Unity HTTP MJPEG Streamer (1)"
Cohesion: 0.10
Nodes (6): FpvCameraMjpegStreamer, ActualStreamFps, ConnectedClients, IsStreaming, Resolution, StreamUrl

### Community 15 - "Unity 4-WheelCollider Physics"
Cohesion: 0.12
Nodes (11): RCCarPhysicsController, CollisionCount, CurrentSteerDeg, ForwardSpeed, LastImpactSpeed, LateralAccel, ManualOverrideActive, ShowingOverview (+3 more)

### Community 16 - "Shared Driver Loop & Recorder (2)"
Cohesion: 0.14
Nodes (7): create_minimap(), DriverVariant, main(), parse_args(), _catmull_rom_closed(), _resample_closed_arclength(), world_to_tex()

### Community 20 - "Race Pipeline Test Suite (2)"
Cohesion: 0.16
Nodes (5): dist_to_polyline(), nearest_arclength(), offset_polyline(), point_along(), signed_angle()

### Community 22 - "Unity C# Ground Camera (2)"
Cohesion: 0.23
Nodes (3): GroundGeometry, Dash, Vec2f

### Community 23 - "Unity C# Ground Camera (1)"
Cohesion: 0.14
Nodes (10): GroundCameraModel, CropTop, Cx, F, FullHeight, Height, Horizon, Width (+2 more)

### Community 24 - "Unity C# Dash Perception (1)"
Cohesion: 0.13
Nodes (12): AdaptiveDashFinder, BufferHeight, BufferWidth, Cam, Horizon, LabA, LabB, LabL (+4 more)

### Community 25 - "2D Minimap & Run Telemetry (2)"
Cohesion: 0.17
Nodes (7): compute_video_layout(), _draw_footer(), draw_ground_grid(), _draw_header(), _draw_keycap_row(), _draw_telemetry_strip(), draw_view()

### Community 27 - "16-Byte UDP Car Protocol (1)"
Cohesion: 0.13
Nodes (5): enable_gpu(), to_device(), to_host(), crop_top_fraction(), prepare_frame()

### Community 28 - "Unity C# Dash Perception (2)"
Cohesion: 0.26
Nodes (3): ColorLab, Vote, LabColor

### Community 30 - "Unity HTTP MJPEG Streamer (2)"
Cohesion: 0.16
Nodes (6): RCCarUdpReceiver, HasActiveLink, LatestSteeringByte, LatestThrottleByte, PacketCount, SecondsSinceLastPacket

### Community 34 - "Unity Native Driver Config (2)"
Cohesion: 0.21
Nodes (10): ColorProfile, ShortLabel, LineMode, Inside, Off, Racing, PerceptionResult, ChainCount (+2 more)

### Community 35 - "Unity C# Dash Perception (1)"
Cohesion: 0.33
Nodes (3): ChainState, Value, LinkOption

### Community 37 - "Unity C# Dash Perception (3)"
Cohesion: 0.29
Nodes (4): MatColorScanner, BestHorizon, Locked, Profile

### Community 40 - "Unity Native Driver Config (1)"
Cohesion: 0.67
Nodes (3): DriverControlMode, NativeCSharp, PythonVideoBridge

## Knowledge Gaps
- **185 isolated node(s):** `Controller`, `CropTopPx`, `Finder`, `IsArmed`, `IsLocked` (+180 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 499 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **132 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `RCCarNativeDriver` connect `Unity Native & Bridge Driver` to `Unity Native Driver Config (2)`, `Unity Scene Auto-Setup`, `Unity C# Dash Perception (3)`, `Unity Native Driver Config (1)`, `Unity C# Lap Controller`, `Unity Native Driver Config (1)`, `Unity HTTP MJPEG Streamer (1)`, `Unity 4-WheelCollider Physics`, `Unity OnGUI Telemetry HUD`, `Unity Native & Bridge Driver`, `Unity C# Dash Perception (1)`, `Unity HTTP MJPEG Streamer (2)`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **What connects `Controller`, `CropTopPx`, `Finder` to the rest of the system?**
  _185 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Lap Controller State Machine` be split into smaller, more focused modules?**
  _Cohesion score 0.06720321931589537 - nodes in this community are weakly interconnected._
- **Why does `BaseDashFinder` connect `White Dash & Paint Perception` to `Race Pipeline Test Suite (1)`, `Base Dash Perception`, `Auto-Color Scanner & Finder (1)`, `Shared Driver Loop & Recorder (2)`, `16-Byte UDP Car Protocol (1)`, `Race Pipeline Test Suite (2)`, `Auto-Color Scanner & Finder (2)`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Should `Race Pipeline Test Suite (1)` be split into smaller, more focused modules?**
  _Cohesion score 0.05201636469900643 - nodes in this community are weakly interconnected._
- **Why does `LapController` connect `Lap Controller State Machine` to `Race Pipeline Test Suite (1)`, `Auto-Color Scanner & Finder (1)`, `Headless Python FPV Simulator`, `Shared Driver Loop & Recorder (2)`, `Race Pipeline Test Suite (2)`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Should `Sim & Real Benchmark Harness (1)` be split into smaller, more focused modules?**
  _Cohesion score 0.06948051948051948 - nodes in this community are weakly interconnected._