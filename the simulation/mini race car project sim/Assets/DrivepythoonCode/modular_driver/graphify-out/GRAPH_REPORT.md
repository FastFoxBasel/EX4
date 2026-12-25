# Graph Report - modular_driver  (2026-12-02)

## Corpus Check
- 14 files · ~11,087 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 215 nodes · 523 edges · 8 communities (4 shown, 4 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 35 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9bc2f88e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- __init__.py
- BaseDashFinder
- LapController
- run
- GroundCamera
- geometry.py
- BlackDashFinder

## God Nodes (most connected - your core abstractions)
1. `BaseDashFinder` - 38 edges
2. `LapController` - 36 edges
3. `run()` - 26 edges
4. `GroundCamera` - 22 edges
5. `Perception` - 22 edges
6. `Dash` - 20 edges
7. `Command` - 16 edges
8. `latency_test()` - 12 edges
9. `prepare_frame()` - 11 edges
10. `LatestFrame` - 11 edges

## Surprising Connections (you probably didn't know these)
- `draw_ground_grid()` --uses--> `GroundCamera`  [INFERRED]
  display.py → camera.py
- `Perception` --uses--> `GroundCamera`  [INFERRED]
  models.py → camera.py
- `BaseDashFinder` --uses--> `GroundCamera`  [INFERRED]
  perception_base.py → camera.py
- `BaseDashFinder` --uses--> `PreparedFrame`  [INFERRED]
  perception_base.py → camera.py
- `run()` --indirect_call--> `prepare_frame()`  [INFERRED]
  runner.py → camera.py

## Import Cycles
- None detected.

## Communities (8 total, 4 thin omitted)

### Community 0 - "__init__.py"
Cohesion: 0.09
Nodes (10): crop_top_fraction(), prepare_frame(), PreparedFrame, create_minimap(), draw_ground_grid(), draw_view(), offset_polyline(), DriverVariant (+2 more)

### Community 2 - "LapController"
Cohesion: 0.14
Nodes (3): LapController, Command, Perception

### Community 3 - "run"
Cohesion: 0.11
Nodes (4): LatestFrame, SafeSender, latency_test(), run()

### Community 5 - "geometry.py"
Cohesion: 0.23
Nodes (4): dist_to_polyline(), nearest_arclength(), point_along(), signed_angle()

## Knowledge Gaps
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BaseDashFinder` connect `BaseDashFinder` to `__init__.py`, `LapController`, `GroundCamera`, `BlackDashFinder`?**
  _High betweenness centrality (0.287) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `BaseDashFinder` (e.g. with `GroundCamera` and `PreparedFrame`) actually correct?**
  _`BaseDashFinder` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `__init__.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09276018099547512 - nodes in this community are weakly interconnected._
- **Why does `LapController` connect `LapController` to `__init__.py`, `BaseDashFinder`, `run`?**
  _High betweenness centrality (0.174) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `LapController` (e.g. with `Command` and `Dash`) actually correct?**
  _`LapController` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `BaseDashFinder` be split into smaller, more focused modules?**
  _Cohesion score 0.07102040816326531 - nodes in this community are weakly interconnected._
- **Why does `Perception` connect `LapController` to `__init__.py`, `BaseDashFinder`, `GroundCamera`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._