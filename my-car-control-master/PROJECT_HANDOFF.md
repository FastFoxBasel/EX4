# Project Handoff: Self-Driving RC Car (`my-car-control-master`)

> **Purpose:** Complete start-to-end context handoff from the previous conversation so a new chat opened in this folder starts with full knowledge of the codebase, design decisions, history, and the teacher's brief for turning this homework into a larger project.

---

## 1. Project Location & Rules

- **Current project root:**  
  `c:\Users\bisle\OneDrive\Desktop\AI learning\Python + obj oriented\matalot\EX4\my-car-control-master`  
  *(Moved earlier from `matala4\...`, which no longer exists on disk.)*
- **Important constraints:**
  - Do **NOT** edit the original root `drive_white.py` and `drive_black.py` unless explicitly asked.
  - Do **NOT** edit `modular_driver/drive_auto.py` or `modular_driver/perception_auto.py` unless explicitly asked (the user created a separate `drive_auto_far.py` / `perception_auto_far.py` copy specifically to keep them intact).
  - Do **NOT** break existing core driving/control logic (`LapController` or `BaseDashFinder` geometry/chaining/pursuit math when `flex_dashes=False`) unless explicitly asked.
  - **OpenCV font constraint:** Hershey fonts (`cv2.putText`) are ASCII-only (non-ASCII symbols like `°`, `—`, `×` render as `?`).

---

## 2. Full Module Map (`modular_driver/`)

`modular_driver/` is **100% self-contained** (all imports are relative, no parent-directory `sys.path` hacks).

### Runnable Entry Points
- `drive_auto_far.py` — **Newest launcher.** Far-range / early-corner-turn-in auto-color driver (`FarAdaptiveDashFinder`, `extra_top_view=0.07`, `default_gain=200.0`, `default_speed_shift=2`, `default_steady_speed=False`, `live_tuning=True` with `[E]` live settings drawer).
- `drive_auto.py` — Auto-color mat lap driver (`AdaptiveDashFinder`, scans path ahead before arming, `default_gain=224.0`, `default_turn_boost=4.0`, `default_speed_shift=4`, `default_trim=0`, `default_line_mode="off"`, `default_backup_enabled=True`, `default_backup_speed=3`, `default_steady_speed=True`, `default_flex_dashes=False`, `extra_top_view=0.05`).
- `drive_white.py` — Launcher for white dashes on colored mat (`WhiteDashFinder`).
- `drive_black.py` — Launcher for black dashes on white mat (`BlackDashFinder`).

### Core Package Modules
- `config.py` — All shared tuning constants: speed/throttle, three-point backup, camera model & mat geometry (`NOMINAL_PERIOD = P = 1.8`), steering & dynamic gain, racing line, lost-line recovery, stream settings, dash detection thresholds, white/black variant thresholds, `AUTO_*` CIE Lab scanner constants, and `FLEX_*` flexible-dash constants.
- `models.py` — Dataclasses (`Dash`, `Perception`, `Command`).
- `geometry.py` — Pure ground-plane angle and polyline helpers (`dist_to_polyline`, `nearest_arclength`, `offset_polyline`, `point_along`, `signed_angle`).
- `camera.py` — `GroundCamera` flat-ground pinhole model (`X` sideways right+, `Z` forward in camera heights), `PreparedFrame`, `crop_top_fraction(..., extra_top_fraction=0.0)`, `prepare_frame(..., extra_top_fraction=0.0)`, and `LatestFrame` low-latency RTSP reader thread.
- `accel.py` — Optional OpenCL GPU acceleration (`--gpu` flag, `to_device` / `to_host`, falls back to CPU cleanly).
- `beginner_car_control.py` — Low-level WiFi RC car UDP control & RTSP URL (`CarController`, `clamp`, `CENTER`, `THROTTLE_STOP`, `THROTTLE_FORWARD`, `STEERING_MIN`, `STEERING_MAX`, `RTSP_URL`).
- `hardware.py` — `SafeSender` safety/heartbeat thread around `CarController`.
- `controller.py` — `LapController` state machine (`DISARMED`, `SCANNING`, `TRACK`, `COAST`, `SEEK`, `RECOVER`, `SEARCH`, `BACKUP`, `LOST`, `NO FRAME`), dynamic gain scaling, turn boost, turn memory, turn commitment, and automatic three-point backup.

### Perception Variants
- `perception_base.py` — `BaseDashFinder`: shared blob candidate filtering, road-model learning, beam-search dash chaining (`_links`, `_grow`, `_build_chain`), horizon pitch tracking, racing-line offset (`_corner`, `_update_hug`), pure-pursuit target selection (`_pursuit`), and toggleable Flexible Dash Mode (`flex_dashes`, `F` key).
- `perception_white.py` — `WhiteDashFinder`: off-road paint masks (red curb, green grass, mustard sand) + road hue rules.
- `perception_black.py` — `BlackDashFinder`: inverted-frame detection + additive dark margins.
- `perception_auto.py` — `AdaptiveDashFinder` + `MatColorScanner`: CIE Lab projection onto the learned `road_lab -> dash_lab` axis (solves colored roads where `cv2.bitwise_not` fails, e.g., black dashes on reddish ground, white dashes on black ground, black dashes on grey/white ground), normalized `[0..255]` score image (`road ~= 40`, `dash ~= 230`), bounded lightness drift, and auto-lock confirmation (`10` frames in a `15`-frame rolling window, `D` to re-scan while disarmed).
- `perception_auto_far.py` — `FarAdaptiveDashFinder` + `_FarGroundCamera`: subclasses `AdaptiveDashFinder` to detect curving dashes earlier (`FAR_MAX_RANGE = 7.5 * P` vs `4.5 * P`), relaxes thresholds/contrast/area only beyond `FAR_START_RANGE = 3.0 * P`, keeps unoriented far dashes from being falsely rejected as `thick`/`round`, lifts the hardcoded `20 deg` unoriented bend cliff (`FAR_UNORIENTED_MAX_DEG = 50.0`), increases `FAR_MAX_CHAIN = 10`, extends pure-pursuit lookahead smoothly on corner approach (`CORNER_LOOKAHEAD_MAX = 2.95 * P`), releases straight-line `_free` offset faster (`CORNER_FREE_RELEASE = 0.25`), and exposes **all 14 Far/Curve + 10 Lab/Color settings as live instance attributes**.

### UI, Telemetry & Main Loop
- `minimap.py` — Bird's-eye 2D `Minimap` with embedded live map rendering (`draw_embedded_map`), live telemetry/metrics tracking, and post-run summary report (`finish`).
- `display.py` — Unified black-themed cockpit UI (`draw_view`, `draw_ground_grid`, `create_minimap`): 44px header, full-width video feed, embedded 2D map below it, 44px telemetry strip, 56px physical keycap footer (`A 1`..`B 12` + tool keys including `T` Boost, `D` Rescan, `F` Flex, `E` Tune, `Z` Fullscreen), and optional right-side `tuning_panel` slice.
- `tuning_panel.py` — Black-themed, mouse-interactive right-side live settings drawer (`TuningPanel`, `build_auto_far_tuning_panel`) with two tabs (`Far / Curve`: 15 settings including `Top view (%)`, `Lab / Color`: 10 `perception_auto` settings), drag sliders, `[-]`/`[+]` buttons, scroll-wheel hover stepping, `Reset Tab`, `Print` (prints modified values with `*` to console), and `[E]` toggle.
- `runner.py` — Shared CLI (`parse_args`), `DriverVariant` dataclass, live/offline loop (`run`), CSV logging (`logs/`), MP4 recording (`R`), snapshots (`P`), fullscreen toggle (`Z`), and latency test (`--latency-test`).

---

## 3. Architecture Summary

```text
Camera (RTSP / --video)
  -> camera.prepare_frame (crops top, resizes to WORK_WIDTH=424, optional OpenCL GPU)
  -> perception_* (dash candidates -> beam-search chain -> pure-pursuit target & curvature)
  -> controller.LapController (state machine -> steering & throttle bytes)
  -> hardware.SafeSender -> beginner_car_control.CarController (UDP packets to WiFi RC car)
  -> display.draw_view + minimap.draw_embedded_map (+ tuning_panel in drive_auto_far.py)
```

### Key Technical Details
- **Camera units:** `X` (sideways right+), `Z` (forward) are measured in **camera heights**. `P = NOMINAL_PERIOD = 1.8`.
- **Control:** Pure pursuit computes `curvature = 2*tx / (tx^2 + tz^2)`. Steering byte is centered at `CENTER + manual_trim` with dynamic gain (`GAIN_STRAIGHT_FACTOR = 0.40` to `GAIN_TURN_FACTOR = 1.40`), slew-rate limit, and optional turn boost (`0, 2, 4, 6`).
- **Speed:** `steady_speed=True` keeps speed constant in turns; `steady_speed=False` lets `LapController._speed()` slow down based on curvature, `turn_ahead`, short chain length, and low contrast.
- **Auto-color math:** In CIE Lab, projecting pixels onto `road_lab -> dash_lab` with orthogonal-color and chroma penalties works robustly across black, white, grey, reddish, and tan mats without hardcoded RGB/HSV masks.
- **Live CLI flags:** `--video PATH`, `--out PATH`, `--log PATH`, `--no-window`, `--no-car`, `--no-backup`, `--steer-override`, `--steady-speed`, `--turn-boost N`, `--line off|inside|racing`, `--latency-test`, `--gpu`, `--flex-dashes`, `--polarity auto|bright|dark`, `--scan-frames N`.

---

## 4. Chronological History of What Was Built in the Previous Chat

1. **Shared `Minimap` class:** Extracted bird's-eye minimap into a reusable class with live telemetry and post-run feedback report.
2. **Speed & curve explanations:** Documented how speed is influenced and how curves are planned in plain terms.
3. **Turn boost & numbered keycaps:** Added adjustable turn boost (`0/2/4/6`, `T` key) and numbered keycap badges (`1`–`12` for `A X V - = S [ ] K 9 0 B`).
4. **Modular refactor + `graphify`:** Split monolithic `drive_white.py` and `drive_black.py` into `modular_driver/` without editing the original root scripts, and ran `graphify` on `modular_driver/`.
5. **Auto-color mat driver (`drive_auto.py` + `perception_auto.py`):** Pre-drive CIE Lab scanner supporting bright or dark neutral dashes on any road color, auto-locking after 10/15 frames, waiting for `A` to arm (`D` to re-scan while disarmed).
6. **Flexible Dash Mode (`F` key, `--flex-dashes`):** Relaxes dash min/max length (`0.40x..2.50x`), min area (`0.50x`), and spacing (`0.35P..2.80P`) for uneven/variable dashes.
7. **Recreated missing launchers:** Restored `modular_driver/drive_white.py` and `modular_driver/drive_black.py`.
8. **Unified black-themed cockpit UI (`/unslop`):** Merged video feed and full-width 2D map below it into one resizable, fullscreen-stretching (`Z` key) black-themed window with physical keycap badges.
9. **Self-contained `modular_driver/`:** Moved `beginner_car_control.py` and `minimap.py` inside `modular_driver/` and updated all imports to relative imports.
10. **Screenshot defaults for `drive_auto.py`:** Set `Gain 224 (37%)`, `Boost 4`, `Speed +4`, `Trim +0`, `Line off`, `Backup 3x`, `Steady On`, `Flex Off`.
11. **Extra top view for `drive_auto.py`:** Added `extra_top_fraction` to `camera.py` and `extra_top_view=0.05` on `AUTO_VARIANT`.
12. **Explained `F` (Flex) mode.**
13. **Far-range / early-corner-turn-in copy (`drive_auto_far.py` + `perception_auto_far.py`):** Created without touching `drive_auto.py` to pick up distant curving dashes (like far left dashes in a turn), calm gain/speed (`200.0`, `shift=2`), enable corner slowdown (`steady_speed=False`), and add `+7%` top view.
14. **Live GUI settings drawer (`tuning_panel.py`):** Added a toggleable (`E` key) two-tab black-themed right-side drawer in `drive_auto_far.py` allowing live editing of all 15 `Far / Curve` settings (including `Top view (%)`) and all 10 `Lab / Color` (`perception_auto`) settings without modifying `drive_auto.py` or `perception_auto.py`.

---

## 5. Teacher's Brief for the Larger Project (Next Step!)

The user's teacher asked them to take this homework and **turn it into a larger project**:
- **Teacher's example:** Use a machine learning model (including reinforcement learning) to teach the car how to:
  - overtake other cars,
  - stop at red stoplights,
  - stop for pedestrians.
- **Open-ended:** The teacher explicitly said the user is free to explore **other options** for turning it into a larger project.

---

## 6. Previous Conversation Log (if ever needed)

- Compact transcript: `C:\Users\bisle\.gemini\antigravity\brain\0ec82705-30a3-4d6a-a49c-1b96c2eda514\.system_generated\logs\transcript.jsonl`
