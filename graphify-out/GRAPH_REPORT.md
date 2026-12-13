# Graph Report - my-car-control-master  (2026-12-13)

## Corpus Check
- 29 files · ~90,541 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 1 file(s) not represented in the graph (top: (none) 1)

## Summary
- 915 nodes · 2223 edges · 41 communities (22 shown, 19 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 61 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Monolithic White Dash Perception
- Modular Base Dash Perception
- Monolithic Black Lap Controller
- Monolithic White Lap Controller
- Mat Lap v2 Controller
- Mat Lap v1 Monolith
- Modular Lap Controller
- Mat Lap Prev Perception
- Mat Lap Prev Controller
- Minimap Telemetry Renderer
- Mat Lap Prev Camera Display
- Modular Config and Geometry
- Auto Mat Color Scanner
- Car Control Heartbeat Senders
- Modular Variant Entry Points
- Modular Runner and Display
- Mat Lap v2 Camera Runner
- White Driver Camera Runner
- Black Driver Camera Runner
- Mat Lap v2 Dash Candidates
- Modular Polyline Geometry Math
- White Mat Paint Perception
- Mat Lap Prev Ground Camera
- Mat Lap v2 Pursuit Display
- Mat Lap v2 Ground Camera
- Adaptive CIE Lab Perception
- Black Driver Pursuit Display
- Black Driver Dash Pipeline
- UDP Packet Car Protocol
- Black Driver Chain Cornering
- Mat Lap v2 Chain Cornering
- CUDA HSV Preprocessing Wrapper
- Black Driver Beam Search
- Mat Lap v2 Beam Search
- Black Driver Ground Camera
- Modular SafeSender Heartbeat
- OpenCL GPU Acceleration Toggle

## God Nodes (most connected - your core abstractions)
1. `BaseDashFinder` - 40 edges
2. `clamp()` - 37 edges
3. `LapController` - 36 edges
4. `CarController` - 31 edges
5. `LapController` - 30 edges
6. `LapController` - 30 edges
7. `LapController` - 30 edges
8. `GroundCamera` - 28 edges
9. `DashFinder` - 27 edges
10. `DashFinder` - 27 edges

## Surprising Connections (you probably didn't know these)
- `SafeSender` --uses--> `CarController`  [INFERRED]
  modular_driver/hardware.py → beginner_car_control.py
- `run()` --calls--> `CarController`  [EXTRACTED]
  modular_driver/runner.py → beginner_car_control.py
- `create_minimap()` --calls--> `Minimap`  [EXTRACTED]
  modular_driver/display.py → minimap.py
- `DashFinder` --uses--> `CudaImageOps`  [INFERRED]
  drive_black.py → cuda_image_ops.py
- `DashFinder` --uses--> `CudaImageOps`  [INFERRED]
  drive_white.py → cuda_image_ops.py

## Import Cycles
- 2-file cycle: `modular_driver/__init__.py -> modular_driver/camera.py -> modular_driver/__init__.py`
- 3-file cycle: `modular_driver/__init__.py -> modular_driver/display.py -> modular_driver/camera.py -> modular_driver/__init__.py`
- 3-file cycle: `modular_driver/__init__.py -> modular_driver/perception_black.py -> modular_driver/perception_base.py -> modular_driver/__init__.py`
- 3-file cycle: `modular_driver/__init__.py -> modular_driver/perception_white.py -> modular_driver/camera.py -> modular_driver/__init__.py`
- 3-file cycle: `modular_driver/__init__.py -> modular_driver/perception_white.py -> modular_driver/perception_base.py -> modular_driver/__init__.py`
- 4-file cycle: `modular_driver/__init__.py -> modular_driver/perception_black.py -> modular_driver/perception_base.py -> modular_driver/camera.py -> modular_driver/__init__.py`
- 4-file cycle: `modular_driver/__init__.py -> modular_driver/perception_white.py -> modular_driver/perception_base.py -> modular_driver/camera.py -> modular_driver/__init__.py`

## Communities (41 total, 19 thin omitted)

### Community 0 - "Monolithic White Dash Perception"
Cohesion: 0.05
Nodes (10): Dash, DashFinder, _dist_to_polyline(), draw_ground_grid(), draw_view(), GroundCamera, _nearest_arclength(), _offset_polyline() (+2 more)

### Community 1 - "Modular Base Dash Perception"
Cohesion: 0.06
Nodes (4): to_device(), to_host(), Dash, BaseDashFinder

### Community 2 - "Monolithic Black Lap Controller"
Cohesion: 0.10
Nodes (3): Command, LapController, Perception

### Community 3 - "Monolithic White Lap Controller"
Cohesion: 0.10
Nodes (3): Command, LapController, Perception

### Community 4 - "Mat Lap v2 Controller"
Cohesion: 0.10
Nodes (3): Command, LapController, Perception

### Community 5 - "Mat Lap v1 Monolith"
Cohesion: 0.09
Nodes (14): _angle_between(), Command, Dash, DashFinder, _dist_to_polyline(), draw_birdseye(), draw_ground_grid(), draw_view() (+6 more)

### Community 6 - "Modular Lap Controller"
Cohesion: 0.12
Nodes (3): LapController, Command, Perception

### Community 7 - "Mat Lap Prev Perception"
Cohesion: 0.09
Nodes (4): Dash, DashFinder, _dist_to_polyline(), _signed_angle()

### Community 8 - "Mat Lap Prev Controller"
Cohesion: 0.13
Nodes (4): clamp(), Command, LapController, Perception

### Community 10 - "Mat Lap Prev Camera Display"
Cohesion: 0.10
Nodes (13): crop_top_fraction(), draw_birdseye(), draw_ground_grid(), draw_view(), latency_test(), LatestFrame, _nearest_arclength(), _offset_polyline() (+5 more)

### Community 11 - "Modular Config and Geometry"
Cohesion: 0.15
Nodes (3): crop_top_fraction(), draw_ground_grid(), draw_view()

### Community 12 - "Auto Mat Color Scanner"
Cohesion: 0.10
Nodes (7): describe_color_lab(), estimate_road_lab(), lab_to_bgr(), make_profile(), MatColorScanner, _measure_chain_dash_lab(), ScanResult

### Community 13 - "Car Control Heartbeat Senders"
Cohesion: 0.11
Nodes (6): CarController, SafeSender, SafeSender, SafeSender, SafeSender, SafeSender

### Community 14 - "Modular Variant Entry Points"
Cohesion: 0.13
Nodes (3): BlackDashFinder, DriverVariant, main()

### Community 15 - "Modular Runner and Display"
Cohesion: 0.12
Nodes (7): LatestFrame, prepare_frame(), PreparedFrame, create_minimap(), latency_test(), parse_args(), run()

### Community 16 - "Mat Lap v2 Camera Runner"
Cohesion: 0.15
Nodes (7): crop_top_fraction(), latency_test(), LatestFrame, parse_args(), prepare_frame(), PreparedFrame, run()

### Community 17 - "White Driver Camera Runner"
Cohesion: 0.13
Nodes (6): crop_top_fraction(), latency_test(), LatestFrame, parse_args(), prepare_frame(), PreparedFrame

### Community 18 - "Black Driver Camera Runner"
Cohesion: 0.16
Nodes (7): crop_top_fraction(), latency_test(), LatestFrame, parse_args(), prepare_frame(), PreparedFrame, run()

### Community 20 - "Modular Polyline Geometry Math"
Cohesion: 0.22
Nodes (5): dist_to_polyline(), nearest_arclength(), offset_polyline(), point_along(), signed_angle()

### Community 23 - "Mat Lap v2 Pursuit Display"
Cohesion: 0.17
Nodes (6): draw_birdseye(), draw_ground_grid(), draw_view(), _nearest_arclength(), _offset_polyline(), _point_along()

### Community 26 - "Black Driver Pursuit Display"
Cohesion: 0.18
Nodes (5): draw_ground_grid(), draw_view(), _nearest_arclength(), _offset_polyline(), _point_along()

### Community 28 - "UDP Packet Car Protocol"
Cohesion: 0.33
Nodes (4): build_packet(), main(), send_drive(), stop_and_center()

## Knowledge Gaps
- **19 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `clamp()` connect `Mat Lap Prev Controller` to `Monolithic Black Lap Controller`, `Monolithic White Lap Controller`, `Mat Lap v2 Controller`, `Mat Lap v1 Monolith`, `Modular Lap Controller`, `Mat Lap Prev Camera Display`, `Modular Config and Geometry`, `Mat Lap v2 Camera Runner`, `White Driver Camera Runner`, `Black Driver Camera Runner`, `UDP Packet Car Protocol`?**
  _High betweenness centrality (0.192) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `BaseDashFinder` (e.g. with `GroundCamera` and `PreparedFrame`) actually correct?**
  _`BaseDashFinder` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `Monolithic White Dash Perception` be split into smaller, more focused modules?**
  _Cohesion score 0.054563492063492064 - nodes in this community are weakly interconnected._
- **Why does `CarController` connect `Car Control Heartbeat Senders` to `Modular SafeSender Heartbeat`, `Mat Lap v1 Monolith`, `Minimap Telemetry Renderer`, `Mat Lap Prev Camera Display`, `Modular Config and Geometry`, `Modular Runner and Display`, `Mat Lap v2 Camera Runner`, `White Driver Camera Runner`, `Black Driver Camera Runner`, `UDP Packet Car Protocol`, `Controller Shutdown Safety Helpers`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `LapController` (e.g. with `Command` and `Dash`) actually correct?**
  _`LapController` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `Modular Base Dash Perception` be split into smaller, more focused modules?**
  _Cohesion score 0.05593220338983051 - nodes in this community are weakly interconnected._
- **Why does `BaseDashFinder` connect `Modular Base Dash Perception` to `Modular Lap Controller`, `Modular Config and Geometry`, `Auto Mat Color Scanner`, `Modular Variant Entry Points`, `Modular Runner and Display`, `Modular Polyline Geometry Math`, `White Mat Paint Perception`, `Adaptive CIE Lab Perception`?**
  _High betweenness centrality (0.067) - this node is a cross-community bridge._