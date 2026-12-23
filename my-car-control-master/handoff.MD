# Project Handoff — Self-Driving WiFi FPV RC Car (`my-car-control-master`)

> **Audience:** Repository contributors and AI coding agents.  
> Read this file first to get completely up to date on the architecture, hardware protocol, runnable scripts, controls, conventions, and clean extension seams for building larger features (e.g., ML/RL perception, traffic lights, pedestrians, overtaking).

---

## 1. Executive Summary & Tech Stack

This project drives a small WiFi FPV RC car autonomously around dashed-line track mats using a live RTSP camera feed and UDP steering/throttle commands.

**Current autonomy stack (zero ML / zero Deep Learning yet):**
- **OpenCV (`cv2`) + NumPy (`numpy`)** — classical real-time image processing, color-space conversion (HSV & CIE Lab), connected components, and optional OpenCL GPU acceleration (`--gpu`).
- **CIE Lab color segmentation + auto-calibration** — scans the road and dashes ahead of the car before arming, automatically learning road color and dash polarity (works on white-on-black, black-on-white, black-on-grey, black-on-reddish, white-on-colored mats, etc.).
- **3D flat-ground pinhole projection** — maps 2D camera pixels to flat-ground coordinates `(X, Z)` in camera-height units, with automatic horizon pitch tracking.
- **Beam-search dash chaining** — links individual detected dashes into an ordered centerline polyline.
- **Pure-Pursuit geometric steering + Finite State Machine (FSM)** — computes arc curvature to a lookahead target (`curvature = 2*tx / (tx^2 + tz^2)`), dynamically adjusts gain/speed, and runs multi-stage lost-line recovery + automatic three-point reverse backup.
- **Unified black-themed cockpit UI** — live annotated video feed, full-width 2D bird's-eye minimap below it, telemetry strip, numbered physical keycaps, and (in `drive_auto_far.py`) a two-tab mouse-interactive live settings drawer.

Everything runs deterministically at ~25 FPS (~10 ms/frame on CPU).

---

## 2. Quick Start & Commands

### Requirements
- Python **3.8+**
- Packages: `opencv-python`, `numpy` (installed in `.venv/`, excluded from git via `.gitignore`)

### Common Commands (run from repository root)

```powershell
# Syntax check the entire package
.\.venv\Scripts\python.exe -m compileall -q modular_driver

# Recommended newest driver: auto-color + far-range curve lookahead + live GUI settings drawer
.\.venv\Scripts\python.exe modular_driver\drive_auto_far.py
.\.venv\Scripts\python.exe modular_driver\drive_auto_far.py --gpu

# Standard auto-color driver (fixed 4.5P range, no settings drawer)
.\.venv\Scripts\python.exe modular_driver\drive_auto.py

# Fixed-color mat drivers
.\.venv\Scripts\python.exe modular_driver\drive_white.py     # white dashes on colored mat
.\.venv\Scripts\python.exe modular_driver\drive_black.py     # black dashes on white mat

# Offline test on a recorded video (never sends car commands)
.\.venv\Scripts\python.exe modular_driver\drive_auto_far.py --video video\20260629103348.mp4

# Live camera dry run without sending UDP drive commands
.\.venv\Scripts\python.exe modular_driver\drive_auto_far.py --no-car

# Measure camera glass-to-glass latency
.\.venv\Scripts\python.exe modular_driver\drive_auto_far.py --latency-test

# Manual keyboard driving only (hardware sanity check)
.\.venv\Scripts\python.exe modular_driver\beginner_car_control.py
```

All entry points also work as Python modules (e.g., `python -m modular_driver.drive_auto_far`).

---

## 3. Hardware & Network Protocol

Defined in `modular_driver/beginner_car_control.py` and wrapped safely by `modular_driver/hardware.py`:

| Setting | Value | Notes |
|---|---|---|
| `CAR_IP` | `172.16.11.1` | Car's local WiFi access point IP |
| `CONTROL_PORT` | `23458` (UDP) | Fire-and-forget drive packets |
| `RTSP_URL` | `rtsp://172.16.11.1/live/ch00_1` | Live camera feed (verify in VLC first) |
| Packet size | 16 bytes | `ca 47 d5 00 00 00 00 00 66 <steer> <throttle> 80 00 00 <xor> 99` |
| Steering byte | Offset `9` | `0x00..0xFF`; calibrated straight `CENTER = 0x70` (4 steps left of nominal `0x80` for wheel alignment); `STEERING_MIN = 0x40`, `STEERING_MAX = 0xC0` |
| Throttle byte | Offset `10` | `THROTTLE_STOP = 0x80`; `> 0x80` forward; `< 0x80` reverse |
| Checksum byte | Offset `14` | `packet[9] ^ packet[10] ^ packet[11]` |
| Heartbeat / Failsafe | `50 ms` / `350 ms` | `SafeSender` sends UDP at 20 Hz and automatically sends `(CENTER, THROTTLE_STOP)` if frames or updates stall `> 0.35 s`, or on shutdown |

---

## 4. Repository Layout & Complete File Reference

```text
my-car-control-master/
├── .gitignore                # Ignores __pycache__, *.pyc, .venv, .venv-da3, checkpoints, *.pth
├── README.md                 # Hardware setup & beginner manual-driving guide
├── handoff.MD                # This contributor / AI-agent onboarding guide
├── PROJECT_HANDOFF.md        # Earlier session handoff note
├── assets/                   # Car photos & saved screenshots ('P' key)
├── logs/                     # Per-frame CSV run logs & recorded .mp4 runs ('R' key)
├── video/                    # Sample offline test video (20260629103348.mp4)
└── modular_driver/           # 100% self-contained autonomous driver package
    ├── __init__.py           # Package exports & module map
    ├── ARCHITECTURE.md       # Mermaid diagrams & design overview of modular_driver
    ├── graphify-out/         # Knowledge graph generated by graphify
    │
    │  ── Runnable Entry Points ──
    ├── drive_auto_far.py     # Auto-color + far lookahead (7.5P) + early turn-in + live GUI drawer [E]
    ├── drive_auto.py         # Auto-color CIE Lab mat driver (standard 4.5P range)
    ├── drive_white.py        # White dashes on colored mat (with curb/grass/sand paint masks)
    ├── drive_black.py        # Black dashes on white mat (inverted-frame detection)
    ├── complex_drive.py      # Alternate launcher matching drive_white.py
    ├── simple_drive.py       # Alternate launcher matching drive_black.py
    ├── beginner_car_control.py # Low-level UDP/RTSP driver + standalone manual keyboard control
    │
    │  ── Core Infrastructure ──
    ├── config.py             # Shared tuning constants (speed, geometry, steering, AUTO_*, FLEX_*)
    ├── models.py             # Dataclasses: Dash, Perception, Command
    ├── geometry.py           # Ground-plane angle & polyline math helpers
    ├── camera.py             # GroundCamera pinhole model, prepare_frame(), LatestFrame RTSP thread
    ├── accel.py              # Optional OpenCL GPU acceleration (--gpu) via cv2.UMat
    ├── hardware.py           # SafeSender heartbeat + staleness failsafe around CarController
    ├── controller.py         # LapController FSM (TRACK/COAST/SEEK/RECOVER/SEARCH/BACKUP/LOST)
    ├── runner.py             # Shared CLI (parse_args), DriverVariant, main loop, logging, recording
    │
    │  ── Perception Pipeline ──
    ├── perception_base.py    # BaseDashFinder: candidates, beam chaining, horizon track, racing line, pursuit, Flex mode
    ├── perception_white.py   # WhiteDashFinder: HSV road hue + off-road red/green/sand paint masks
    ├── perception_black.py   # BlackDashFinder: inverted-frame detection + additive dark margins
    ├── perception_auto.py    # AdaptiveDashFinder + MatColorScanner (CIE Lab auto-calibration)
    ├── perception_auto_far.py # FarAdaptiveDashFinder + _FarGroundCamera (far range + adaptive corner LA + live attrs)
    │
    │  ── UI & Live Tuning ──
    ├── display.py            # Unified black-themed cockpit UI (video + 2D map + telemetry + keycaps + drawer slot)
    ├── minimap.py            # Bird's-eye 2D Minimap (embedded live view + post-run summary report)
    └── tuning_panel.py       # Mouse-interactive right-side live settings drawer (2 tabs, 25 sliders)
```

---

## 5. End-to-End Runtime Pipeline

```text
RTSP / --video frame
  │
  ▼
camera.prepare_frame(frame, extra_top_fraction)
  │  Crops unused upper sky/ceiling rows, resizes to WORK_WIDTH = 424 px
  │  (runs on OpenCL GPU when --gpu is passed via accel.py)
  ▼
[Auto-color variants only, while disarmed]
MatColorScanner.step(prepared)
  │  Tests bright-neutral and dark-neutral dash hypotheses in CIE Lab
  │  using AdaptiveDashFinder; auto-locks after 10/15 confirmed frames
  │  and hands ColorProfile(road_lab, dash_lab) to the active finder.
  ▼
Finder.find(prepared)   (White / Black / Adaptive / FarAdaptive)
  │  1. _prepare_detection_image(): variant preprocessing (in auto modes:
  │     projects CIE Lab pixels onto road_lab -> dash_lab with orthogonal
  │     and chroma penalties into a [0..255] score image, road ~= 40, dash ~= 230)
  │  2. _update_road_model(): tracks road brightness + bounded L drift
  │  3. _candidates(): connected components -> area, contrast ring,
  │     GroundCamera 3D projection (X, Z), shape checks, _sides_are_road()
  │  4. _build_chain(): beam search linking dashes by spacing (period P = 1.8
  │     or variable spacing in Flex mode), smooth turn limits, anti-zigzag,
  │     and _gap_is_road()
  │  5. HORIZON_TRACKING: tests +/- HORIZON_STEP pitch nudges to maximize chain quality
  │  6. _pursuit(): optional racing-line / straight offset -> pure-pursuit
  │     target (tx, tz) at lookahead -> curvature = 2*tx / (tx^2 + tz^2)
  ▼
LapController.update(perc, now)
  │  FSM states:
  │    DISARMED / SCANNING -> stopped, centered
  │    TRACK   -> dynamic gain (0.40x straight .. 1.40x turn), slew-limited steer,
  │               turn boost, optional corner slowdown (when steady_speed=False)
  │    RECOVER -> full lock when only 1-2 sideways near dashes remain
  │    SEEK    -> steer toward single visible reachable dash
  │    COAST   -> brief hold when line disappears
  │    SEARCH  -> full lock in remembered turn direction
  │    BACKUP  -> automatic 3-point reverse turn if SEARCH persists > 0.5s
  │    LOST / NO FRAME -> safe stop
  ▼
SafeSender.set(steering, throttle)  -->  20 Hz UDP packets to car
display.draw_view(...)              -->  Unified black cockpit UI + CSV log / MP4
```

### Difference Between `drive_auto.py` and `drive_auto_far.py`
`drive_auto.py` uses `MAX_RANGE = 4.5 * P`, fixed `LOOKAHEAD = 2.0 * P`, and strict `20 deg` unoriented bend limits, which can miss distant curving dashes (e.g., sharp left corners beyond `4P`) and turn in late.

`drive_auto_far.py` (`FarAdaptiveDashFinder`) keeps `drive_auto.py` untouched and adds:
1. **Extended range:** `_FarGroundCamera` raises `max_range` to **`7.5 * P`** (with `+7%` top view).
2. **Far-band sensitivity:** Only beyond `FAR_START_RANGE = 3.0 * P`, thresholds (`far_lo_scale=0.80`, `far_hi_scale=0.72`), min area (`4 px`), and contrast (`1.38`) gently relax for foreshortened thin dashes, with tighter ring dilation so nearby road edges don't bleed in.
3. **Far sideways-dash protection:** Beyond `SHAPE_RANGE (2.8 * P)`, blobs stay `oriented=False` so perspective-stretched sideways dashes aren't falsely dropped as `thick`/`round`.
4. **Far curve chaining:** Raises unoriented bend limit from `20 deg` to `50 deg` (capped at `65 deg` with step scale), widens far period tolerance (`far_coarse_slope=0.28`), and increases `far_max_chain` to `10`.
5. **Early corner turn-in & slowdown:** Smoothly extends lookahead up to `2.95 * P` while approaching a curve (`1.5P < dist < 4.6P`, returning to `2.0P` inside the apex), releases straight-line `_free` offset faster (`0.25`), sets `default_steady_speed=False` so `LapController._speed()` slows down automatically for curves, and starts with calmer `default_gain=200.0` and `default_speed_shift=2`.
6. **Live GUI tuning drawer (`E`):** Every far/curve and CIE Lab setting is editable in real time while running.

---

## 6. Controls, CLI Flags & Live Tuning Drawer

### Keyboard Controls (click the video window first, English layout)

| Key | Badge | Action |
|---|---|---|
| `A` | `A 1` | Arm car (in auto-color mode, enabled once colors lock) |
| `X` / `Space` | `X 2` | Emergency stop + disarm |
| `V` / `H` | `V 3` | Cycle racing line mode: `off` -> `inside` -> `racing` |
| `-` / `=` | `- 4` / `= 5` | Decrease / increase speed shift (`-4..+30`) |
| `S` | `S 6` | Toggle steady speed in turns (`On` ignores corner slowdown, `Off` slows in turns) |
| `[` / `]` | `[ 7` / `] 8` | Decrease / increase steering gain (`±10%`, `N` resets) |
| `K` | `K 9` | Calibrate horizon & period `P` (needs `>= 4` chained dashes on a straight) |
| `9` / `0` | `9 10` / `0 11` | Decrease / increase backup reverse speed (`1x/2x/3x`) |
| `B` | `B 12` | Toggle automatic 3-point backup maneuver |
| `T` | `T` | Cycle turn boost (`0 / 2 / 4 / 6`) |
| `D` | `D` | *(Auto-color only, while disarmed)* Re-scan road & dash colors |
| `F` | `F` | Toggle **Flex** mode (variable dash lengths `0.4x..2.5x` & spacing `0.35P..2.8P`) |
| `E` | `E` | *(`drive_auto_far.py` only)* Toggle right-side **Live Settings** drawer |
| `Z` | `Z` | Toggle fullscreen (stretches unified video + 2D map cleanly) |
| `,` / `.` / `C` | `< >` / `C` | Manual steering trim left/right / reset center |
| `G` / `O` / `M` | `G`/`O`/`M` | Toggle ground calibration grid / steering lock override / binary detection mask |
| `R` / `P` / `Q` | `R`/`P`/`Q` | Toggle MP4 recording (`logs/`) / save PNG snapshot (`assets/`) / quit safely |

### CLI Flags (`runner.py:parse_args`)
- `--video PATH` — offline video replay (never sends car commands)
- `--out PATH` — record annotated UI window to MP4
- `--log PATH` — write per-frame telemetry CSV (live runs auto-log to `logs/mat_drive_<timestamp>.csv`)
- `--no-window`, `--no-car`, `--no-backup`, `--steer-override`, `--steady-speed`
- `--turn-boost N`, `--line off|inside|racing`, `--flex-dashes`, `--gpu`, `--latency-test`
- `--polarity auto|bright|dark`, `--scan-frames N` *(auto-color modes)*

### Live Settings Drawer (`tuning_panel.py`, `drive_auto_far.py`)
Click/drag sliders, click `-`/`+`, or scroll mouse wheel while hovering. Modified values highlight in accent color; **Reset Tab** restores defaults; **Print** outputs all values to stdout.
- **Tab 1 — `Far / Curve` (15 params):** `Max range (P)`, `Far start (P)`, `Far lo scale`, `Far hi scale`, `Far min area`, `Far contrast`, `Far ring p85`, `Far max width`, `Max chain`, `Unorient deg`, `Trans axis deg`, `Coarse slope`, `Corner LA (P)`, `Free release`, `Top view (%)`.
- **Tab 2 — `Lab / Color` (10 params):** `Low thr`, `High thr`, `Ortho free`, `Ortho penalty`, `Dash chroma`, `Road L tol`, `Road ab tol`, `Road score max`, `Road drift max`, `Gap margin`.

---

## 7. Engineering Conventions & Gotchas for Contributors / AI Agents

1. **Self-contained package:** Keep all imports inside `modular_driver/` relative (e.g., `from .config import ...`). Entry scripts insert the parent directory into `sys.path` only when `__package__ in (None, "")`.
2. **Keep baseline drivers isolated:** Do **not** alter `drive_auto.py` or `perception_auto.py` when experimenting with new perception/ML modes — subclass `AdaptiveDashFinder` or `FarAdaptiveDashFinder` and create a new `DriverVariant` entry script instead (just like `drive_auto_far.py`).
3. **ASCII-only UI strings:** OpenCV's `cv2.putText` Hershey font only supports ASCII — never put Unicode characters (`°`, `—`, `×`, `•`) in HUD/drawer/minimap strings or they render as `?`.
4. **Ground coordinates are dimensionless camera heights:** `X` (right+) and `Z` (forward) are multiples of camera mounting height, with nominal dash period `P = 1.8`. Always scale new spatial thresholds in terms of `P`.
5. **GPU compatibility:** Any image preprocessing that should benefit from `--gpu` must wrap arrays with `accel.to_device()` / `accel.to_host()`. Connected components and NumPy math remain CPU-side.
6. **Hardware safety:** Never bypass `SafeSender` when driving the physical car; always disarm (`X`/`Space`) and keep `stop_and_center()` in `finally` blocks.
7. **Knowledge graph:** `modular_driver/graphify-out/` holds a Graphify index of the package (update with `graphify update .` inside `modular_driver/` after major structural changes).

---

## 8. Extension Seams for Expanding Into a Larger Project (ML / RL / Traffic)

This codebase is structured so higher-level intelligence (e.g., object detection, traffic light recognition, pedestrian stopping, overtaking, or RL policies) can plug in cleanly without rewriting lane-following or hardware I/O:

1. **Raw & prepared camera frame tap (`runner.py` + `camera.py`):**
   - `LatestFrame` delivers the full camera frame (before cropping!). If a new detector (e.g., YOLO/ONNX/PyTorch for traffic lights, pedestrians, or other cars) needs the **upper uncropped frame** (where elevated stoplights and tall pedestrians appear), tap the raw frame inside `LatestFrame` or pass an uncropped copy alongside `PreparedFrame`.
2. **Per-frame perception output (`models.py:Perception`):**
   - Extend `Perception` (or create a sibling `ScenePerception` dataclass) to carry detected obstacles, traffic light state (`RED`/`YELLOW`/`GREEN`), pedestrian bounding boxes + estimated ground `(X, Z)` from `GroundCamera.to_ground()`, and lane occupancy.
3. **Behavior / Policy Arbitration Layer (`controller.py:LapController`):**
   - `LapController.update(perc, now)` already separates **perception** from **actuation** (`Command(steering, throttle, state, detail)`).
   - You can wrap or subclass `LapController` with a **Behavior Planner / RL Agent** that decides high-level actions — e.g., `FOLLOW_LANE`, `STOP_FOR_RED`, `YIELD_PEDESTRIAN`, `OVERTAKE_LEFT`, `RETURN_RIGHT` — while reusing Pure Pursuit + `offset_polyline()` (lane-shift offset!) for smooth, safe steering execution.
   - *Tip:* `BaseDashFinder._pursuit()` already applies `offset_polyline(poly, offset)` for lateral lane shifts (`_hug + _free`), which maps naturally to a lateral **overtaking lane offset**!
4. **Data Collection & Offline Evaluation (`runner.py` + `logs/` + `--video`):**
   - Every live run logs per-frame state (`t, state, steering, throttle, n_dashes, target_x, target_z, curvature, turn_ahead_deg, ...`) to `logs/*.csv`, and `R` records video.
   - Use `--video <file> --no-window` for fast, deterministic offline benchmarking and imitation-learning / RL dataset replay before ever testing on the real RC car.
