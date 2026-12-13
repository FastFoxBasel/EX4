# Modular Driver Architecture & Code Graph

This folder splits the monolithic `drive_white.py` and `drive_black.py` scripts into connected, single-responsibility modules with **~95% shared code** between both mat variants, while leaving the original root files untouched.

## Interactive Graphify Outputs

Generated in `modular_driver/graphify-out/`:
- **`graph.html`** — interactive knowledge graph of all modules, classes, functions, and edges
- **`GRAPH_TREE.html`** — D3 collapsible tree view of files and symbols
- **`callflow.html`** — Mermaid architecture and call-flow explorer
- **`GRAPH_REPORT.md`** — community analysis, hub ("god") nodes, and structural summary
- **`graph.json`** — queryable graph data (`graphify query "..."`, `graphify explain "..."`, `graphify path "A" "B"`)

---

## Module Dependency Graph

```mermaid
flowchart TD
    DW["drive_white.py<br/>(White CLI entry)"] --> PW["perception_white.py<br/>(WhiteDashFinder)"]
    DW --> RUN["runner.py<br/>(run, latency_test, CLI)"]

    DB["drive_black.py<br/>(Black CLI entry)"] --> PB["perception_black.py<br/>(BlackDashFinder)"]
    DB --> RUN

    DA["drive_auto.py<br/>(Auto-colour CLI entry)"] --> PA["perception_auto.py<br/>(AdaptiveDashFinder, MatColorScanner)"]
    DA --> RUN

    PW --> PBASE["perception_base.py<br/>(BaseDashFinder)"]
    PB --> PBASE
    PA --> PBASE

    RUN --> CAM["camera.py<br/>(GroundCamera, LatestFrame)"]
    RUN --> CTRL["controller.py<br/>(LapController)"]
    RUN --> HW["hardware.py<br/>(SafeSender)"]
    RUN --> DISP["display.py<br/>(draw_view, create_minimap)"]
    RUN --> PBASE

    PBASE --> CAM
    PBASE --> GEO["geometry.py<br/>(polyline & angle math)"]
    PBASE --> MOD["models.py<br/>(Dash, Perception, Command)"]
    PBASE --> CFG["config.py<br/>(shared & variant tuning)"]

    CTRL --> MOD
    CTRL --> CFG
    CTRL --> BCC["../beginner_car_control.py"]

    HW --> CFG
    HW --> BCC

    DISP --> CAM
    DISP --> MOD
    DISP --> CFG
    DISP --> MM["../minimap.py"]

    CAM --> CFG
    MOD --> CFG
```

---

## Shared vs. Variant Perception Hierarchy

```mermaid
classDiagram
    class BaseDashFinder {
        +find(frame, want_mask) Perception
        +estimate_horizon(chain)
        #_candidates(work, hsv, cam, want_mask)
        #_build_chain(dashes, cam)
        #_pursuit(chain, cam)
        #_update_hug(chain)
        #_prepare_detection_image(work)*
        #_update_paint_masks(hsv)*
        #_touching_paint(blob, x0, y0)*
        #_candidate_thresholds(road_v)*
        #_road_fraction(X, Z)*
    }

    class WhiteDashFinder {
        +gap_abs_margin = 6.0
        #_update_paint_masks(hsv)
        #_touching_paint(blob, x0, y0)
        #_update_road_model(hsv, cam)
        #_road_fraction(X, Z)
    }

    class BlackDashFinder {
        +gap_abs_margin = 14.0
        #_prepare_detection_image(work)
        #_candidate_thresholds(road_v)
        #_road_fraction(X, Z)
    }

    class AdaptiveDashFinder {
        +profile: ColorProfile
        +gap_abs_margin = 14.0
        +set_profile(profile)
        #_prepare_detection_image(work)
        #_candidate_thresholds(road_v)
        #_update_road_model(hsv, cam)
        #_road_fraction(X, Z)
    }

    BaseDashFinder <|-- WhiteDashFinder : coloured mat (white dashes + paint masks)
    BaseDashFinder <|-- BlackDashFinder : white mat (inverted frame + dark margins)
    BaseDashFinder <|-- AdaptiveDashFinder : any road colour + bright/dark neutral dashes (CIE Lab)
```

---

## Per-Frame Execution Pipeline

```mermaid
flowchart LR
    A["LatestFrame / Video<br/>(camera.py)"] --> B["prepare_frame<br/>(crop & resize)"]
    B --> C["WhiteDashFinder /<br/>BlackDashFinder<br/>(perception_*.py)"]
    C -->|Perception| D["LapController.update<br/>(controller.py)"]
    D -->|Command| E["SafeSender.set<br/>(hardware.py)"]
    D -->|Command| F["draw_view<br/>(display.py)"]
    D -->|Command| G["Minimap.update<br/>(../minimap.py)"]
    D -.->|turn_hint next frame| C
```

---

## Quick Navigation Guide

| Want to change or inspect... | Open file |
|---|---|
| Speed, gain, camera, backup, or threshold constants | `config.py` |
| `Dash`, `Perception`, or `Command` fields | `models.py` |
| Polyline offsetting or angle math | `geometry.py` |
| Camera pinhole model, cropping, or RTSP stream | `camera.py` |
| Dash chaining, racing line, or pure-pursuit aiming | `perception_base.py` |
| Red curb / green grass / sand masks & road hue (white mat) | `perception_white.py` |
| Frame inversion & dark-mark margins (black dashes) | `perception_black.py` |
| Auto-colour CIE Lab perception & pre-drive mat scanner | `perception_auto.py` |
| Steering, speed, recovery, turn commitment, 3-point backup | `controller.py` |
| Car UDP heartbeat failsafe | `hardware.py` |
| Main video HUD, calibration grid, or minimap wiring | `display.py` |
| Main loop, keyboard shortcuts, CSV logging, CLI flags | `runner.py` |
| Run white-dash driver | `drive_white.py` |
| Run black-dash driver | `drive_black.py` |
| Run auto-colour driver (detects road & dash colours before arming) | `drive_auto.py` |

## Running the Modular Drivers

```powershell
# Auto-colour mat (scans road & dash colours first, then waits for 'A')
python modular_driver/drive_auto.py
python modular_driver/drive_auto.py --video video/20260629103348.mp4

# White-dash mat
python modular_driver/drive_white.py --video video/20260629103348.mp4

# Black-dash mat
python modular_driver/drive_black.py --video video/20260629103348.mp4

# Or as Python modules
python -m modular_driver.drive_auto
python -m modular_driver.drive_white
python -m modular_driver.drive_black
```
