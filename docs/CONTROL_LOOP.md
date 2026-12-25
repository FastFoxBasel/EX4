# Video-Driven Control Loop & Race Recording Framework

This document specifies the end-to-end video-driven perception, planning, actuation, and synchronized race-recording architecture implemented across `my-car-control-master/modular_driver/`, `my-car-control-master/smart_driver/`, and `my-car-control-master/tools/race_recorder.py`.

---

## 1. End-to-End Architecture

The autonomous stack is strictly **video-driven**: every live RC car run (RTSP), Unity Hybrid Bridge run (HTTP MJPEG), headless Python FPV simulation run, and offline replay (`.mp4`) feeds raw camera frames into the exact same perception and control pipeline, emitting 8-bit steering (`wheel`, `0..255`, center `112`) and throttle (`speed`, `0..255`, stop `128`) commands.

```mermaid
flowchart LR
    subgraph Sources ["Video Sources"]
        RTSP["Real Car RTSP<br/>rtsp://172.16.11.1/live/ch00_1"]
        UNITY["Unity Hybrid Bridge<br/>HTTP MJPEG :23459"]
        MP4["Offline Video / Headless Sim<br/>original .mp4 / cv2.remap FPV"]
    end

    subgraph Capture ["Frame Capture & Prep"]
        LF["LatestFrame / VideoCapture<br/>(raw BGR frame stashed)"]
        PREP["prepare_frame()<br/>crop band + resize to W=424"]
    end

    subgraph Perception ["Perception Layer"]
        SCAN["MatColorScanner<br/>(CIE Lab auto polarity)"]
        FIND["DashFinder<br/>(White / Black / Auto / V2 / Smart)"]
        YOLO["ObjectDetectorThread<br/>(YOLOv8 ONNX best.onnx)"]
        WIDTH["RoadWidthEstimator<br/>(vectorized edge rays)"]
    end

    subgraph Control ["Control & Behavior Layer"]
        MEM["LocalDashMemory<br/>(bicycle dead-reckoning)"]
        LAP["LapController FSM<br/>(Pure Pursuit + Auto-Speed + Backup)"]
        BEH["BehaviorController FSM<br/>(Lights / Ped / Follow / Overtake)"]
    end

    subgraph Output ["Actuation & Synchronized Recording"]
        UDP["SafeSender (20 Hz Heartbeat)<br/>16-byte UDP :23458 + XOR"]
        VIEW["draw_view() + Smart Overlay<br/>+ Minimap"]
        REC["--record-dir Triplet<br/>original.mp4 | overlay.mp4 | commands.csv"]
    end

    RTSP --> LF
    UNITY --> LF
    MP4 --> LF
    LF -->|"raw_frame"| REC
    LF --> PREP
    LF -->|"full frame (Smart)"| YOLO
    PREP --> SCAN
    SCAN --> FIND
    PREP --> FIND
    FIND -->|"Perception (chain, target, kappa)"| LAP
    FIND <--> MEM
    MEM <--> LAP
    FIND --> WIDTH
    WIDTH --> BEH
    YOLO -->|"ObjectPerception"| BEH
    LAP -->|"base Command"| BEH
    LAP -->|"modular_driver modes"| UDP
    BEH -->|"smart_driver mode"| UDP
    LAP --> VIEW
    BEH --> VIEW
    VIEW -->|"annotated view"| REC
    UDP -.->|"wheel, speed"| REC
```

---

## 2. Video Input & Frame Preparation

Implemented in `my-car-control-master/modular_driver/camera.py` and orchestrated by `modular_driver/runner.py` and `smart_driver/drive_smart.py`:

- **Low-Latency Capture (`LatestFrame`)**: Runs a dedicated background decoder thread (`CAP_PROP_BUFFERSIZE = 1`, `STREAM_DECODE_THREADS = 1`, low-delay FFmpeg UDP RTSP options) that always overwrites its internal buffer with the freshest decoded frame so perception never falls behind on stale frames.
- **Cropping & Downscaling (`prepare_frame`)**:
  - Discards the unusable sky region above `crop_top_fraction(width, height, extra_top_fraction)` (computed from `HORIZON_FRACTION = 0.57`, `HORIZON_STEP = 0.025`, `MAX_RANGE = 5.2 * P`, `CROP_MARGIN_PX = 2`, and `CROP_BELOW_HORIZON = 0.015`).
  - Resizes the usable ground band to `WORK_WIDTH = 424` pixels (`cv2.INTER_AREA`, with optional OpenCL acceleration via `--gpu`).
  - Returns a `PreparedFrame(work, full_height, crop_top)` preserving the full-frame coordinate scale so pinhole projection remains invariant to cropping.
- **Zero-Race Raw Frame Preservation (`--record-dir`)**:
  - In offline `--video` mode, `raw_frame` is captured directly from `cap.read()` prior to `prep_frame(raw_frame)`.
  - In live camera mode when `--record-dir` is enabled, `runner.py` wraps `prepare_frame` to attach `pf._raw_frame = raw_frame` directly onto each freshly created `PreparedFrame` inside the capture thread. Because `LatestFrame` publishes `(prepared, stamp, seq)` atomically under `self._lock`, the main loop receives the exact unannotated raw frame paired with its processed `PreparedFrame` without modifying `camera.py`.

---

## 3. `GroundCamera` Flat-Ground Pinhole Model

All geometric perception operates in **camera-height (`ch`) units** on the flat road plane, with $+X$ pointing right and $+Z$ pointing forward (`my-car-control-master/modular_driver/camera.py`).

### 3.1 Parameters

| Parameter | Formula / Default | Description |
|---|---|---|
| Image Principal Point | $c_x = W / 2$ | Horizontal optical center in work pixels (`W = 424`) |
| Focal Length | $f = \text{FOCAL\_FRACTION} \cdot W$ | Default `FOCAL_FRACTION = 0.36` ($\approx 152.6\text{ px}$) |
| Horizon Row (cropped) | $y_h = h_{\text{frac}} \cdot H_{\text{full}} - y_{\text{crop}}$ | Default `HORIZON_FRACTION = 0.57` |
| Far-Range Cutoff Row | $y_{\min} = y_h + f / Z_{\max}$ | `MAX_RANGE = 5.2 * P` (`P = 1.8 ch`) |

### 3.2 Forward & Inverse Projection

For any pixel $(x, y)$ below the horizon ($\Delta y = \max(y - y_h, 1.0)$):

$$\text{to\_ground}(x, y): \qquad X = \frac{x - c_x}{\Delta y}, \qquad Z = \frac{f}{\Delta y}$$

$$\text{to\_image}(X, Z): \qquad \Delta y = \frac{f}{\max(Z, 10^{-3})}, \qquad x = c_x + X \cdot \Delta y, \qquad y = y_h + \Delta y$$

### 3.3 Dynamic Horizon Tracking & Calibration

- **Online Pitch Tracking (`HORIZON_TRACKING = True`)**: Every 5 frames (or whenever `len(chain) < 3`), `BaseDashFinder.find()` evaluates $h \pm \text{HORIZON\_STEP}$ (`0.025`, clamped to `[0.48, 0.68]`) and adopts a candidate horizon if its `_chain_quality()` improves by more than `0.3`, compensating for camera pitch changes during acceleration or braking.
- **Interactive Calibration (`estimate_horizon`, hotkey `K`)**: On a straight with $\ge 4$ chained dashes, equal ground spacing $Z_i = Z_0 + i \cdot P$ implies $1 / (y_i - y_h)$ is linear in $i$. Grid-searching $y_h$ and solving linear least squares recovers both `HORIZON_FRACTION` and `NOMINAL_PERIOD`.

---

## 4. Dash Segmentation, Multi-Variant Perception & Chaining

Implemented in `perception_base.py`, `perception_white.py`, `perception_black.py`, `perception_auto.py`, and `drive_auto_v2.py`.

### 4.1 Perception Modes

| Mode | Entry Module | Detector | Mechanism |
|---|---|---|---|
| `white` | `modular_driver.drive_white` | `WhiteDashFinder` | HSV brightness (`WHITE_SATURATION_MAX = 95`), adaptive road brightness `road_v`, plus red-curb / green-grass / mustard-sand off-road paint masks (`_paint_block`) |
| `black` | `modular_driver.drive_black` | `BlackDashFinder` | Pixel-inverted frame (`255 - work`) with additive margins (`DARK_LO_MARGIN = 70`, `DARK_HI_MARGIN = 110`, `ROAD_V_MARGIN = 60`) for dark dashes on bright mats |
| `auto` | `modular_driver.drive_auto` | `MatColorScanner` $\to$ `WhiteDashFinder` / `BlackDashFinder` | Scans road and dash colours in **CIE Lab** space for `AUTO_SCAN_CONFIRM_FRAMES = 10` frames (`AUTO_MIN_COLOR_SEP = 35.0`), locks polarity (`bright` vs `dark`), and hot-dispatches to `WHITE_VARIANT` or `BLACK_VARIANT` |
| `auto_v2` | `modular_driver.drive_auto_v2` | `AdaptiveDashFinderV2` + `LapControllerV2` | CIE Lab road$\to$dash axis projection with tighter straight tolerance (`0.15 P`), relaxed 90-degree corner chaining (`V2_LINK_MAX_DEG = 60°`, fallback seed search), and bearing-based full-lock `SEEK` rescue |
| `smart` | `smart_driver.drive_smart` | `MatColorScanner` $\to$ `SmartWhiteDashFinder` / `SmartBlackDashFinder` | Combines auto-dispatched dash perception with YOLO object-box masking, adaptive road-edge width measurement, and smooth lane-offset pursuit |

### 4.2 Candidate Filtering & Beam-Search Chaining

1. **Adaptive Road Model**: Estimates road brightness `road_v` from the 35th percentile of lower-frame HSV `V` (EMA smoothed `0.7 / 0.3`).
2. **Hysteresis Blob Extraction**: Extracts candidate connected components between variant-specific `(lo_thr, hi_thr)`, rejecting off-road paint touches (`_touching_paint`), invalid ground-projected areas (`DASH_AREA`, `SIZE_MIN_FRACTION = 0.20`), lengths (`DASH_LEN_MIN = 0.20` to `DASH_LEN_MAX = 0.75`), thicknesses (`DASH_THICK_MAX = 0.30`), and low contrast (`MIN_CONTRAST = 1.60`).
3. **Inter-Dash Gap Validation (`_gap_is_road`)**: Samples pixels between candidate dashes $a$ and $b$ (and laterally offset by `GAP_SIDE_OFFSET = 0.35 P`) to verify the space between dashes is actually road surface (`ROAD_OK_FRACTION = 0.65`) and not a continuous solid stripe or off-road background.
4. **Beam-Search Chain Growth (`_build_chain`, `_grow`)**:
   - Seeds from reachable, oriented dashes within `SEED_RANGE = 2.6 * P`, gated to `PREV_PATH_GATE = 1.0 * P` around the previous frame's polyline when available.
   - Expands up to `MAX_CHAIN = 8` dashes with beam width `CHAIN_BEAM = 3` and branching factor `CHAIN_BRANCH = 3`.
   - Enforces period spacing (`n in {1, 2}` multiples of `P = 1.8` within `LINK_TOL = 0.35`), maximum turn angle (`LINK_MAX_DEG = 60°`, total `CHAIN_TURN_MAX_DEG = 135°`), zigzag rejection (`ZIGZAG_DEG = 25°`), dash-axis alignment (`DASH_AXIS_MAX_DEG = 50°`), and rejects backwards chains (`_chain_is_backwards`).
   - Scores chains by `len(chain) - 0.7 * cost + seed_score + TURN_HINT_WEIGHT * lead * turn_hint`.

---

## 5. Pure-Pursuit Target Selection & Curvature Math

In `BaseDashFinder._pursuit(chain, cam)`:

1. **Polyline Construction & Offset**:
   - Forms ground polyline `poly` from chained dash centroids `[(d.X, d.Z)]` (extending slightly backwards toward `0.8 * P` if the first dash is distant).
   - Computes lateral offset `offset = _hug + _free`:
     - **Racing Line (`_update_hug`)**: Controlled by `--line {off, inside, racing}`. Detects the first corner along the chain (`_corner`) and smoothly blends outside approach (`HUG_OUTSIDE = 0.8 P`) and inside apex (`HUG_INSIDE = 1.3 P`) with asymmetric attack/release rates (`0.25 / 0.08`).
     - **Straight-Line Float (`_free`)**: On straights (`|turn| < HUG_START_DEG = 8°`), gently relaxes small lateral offsets within `STRAIGHT_TOLERANCE = 0.9 P` (scaled by `center_adjust_pct`), preventing twitchy oscillation on straightaways.
     - In `SmartDashMixin`, shifts `poly` laterally by the slew-limited lane offset (`current_lane_offset`, e.g., right lane $+1.0\text{ ch}$ or passing left lane $-1.0\text{ ch}$).
2. **Lookahead Circle Intersection**:
   - Finds the intersection $(X, Z)$ of the offset polyline with the circle of radius $L_d = \text{LOOKAHEAD} = 2.0 \cdot P = 3.6\text{ ch}$ centered at the car $(0, 0)$ by solving the segment quadratic $(a + t d) \cdot (a + t d) = L_d^2$.
   - If the nearest point is already beyond `LOOKAHEAD`, targets `point_along(poly, nearest_arclength(poly) + JOIN_AHEAD)` (`JOIN_AHEAD = 1.0 P`).
3. **Pure-Pursuit Signed Curvature Formula**:
   $$\kappa = \frac{2 X}{\max\!\left(X^2 + Z^2,\; (0.5 P)^2\right)}$$
   Positive $\kappa$ steers right ($X > 0$); negative $\kappa$ steers left ($X < 0$). The $(0.5 P)^2$ denominator floor prevents singular curvature spikes when a target is very close to the front bumper.
4. **Arc Safety Check (`_arc_blocked`)**: Samples 30 points along the constant-curvature circular arc $(X(s), Z(s)) = \left(\frac{1-\cos(\kappa s)}{\kappa}, \frac{\sin(\kappa s)}{\kappa}\right)$ and projects them into `_paint_block` to flag `path_blocked` if the pursuit arc cuts across off-road paint.

---

## 6. `LapController` State Machine & Control Law

Implemented in `my-car-control-master/modular_driver/controller.py`, `LapController` converts each frame's `Perception` into a `Command(steering, throttle, state, detail)`.

### 6.1 State Machine

```mermaid
stateDiagram-v2
    [*] --> DISARMED
    DISARMED --> SCANNING : auto-color scanner active
    SCANNING --> DISARMED : ColorProfile locked (live)
    SCANNING --> TRACK : ColorProfile locked (offline video auto-arm)
    DISARMED --> TRACK : Press A (arm)

    TRACK --> RECOVER : <=2 sideways near dashes (Z <= 1.6P)
    TRACK --> MEMORY : chain lost & map_memory fresh (age <= 1.2s)
    TRACK --> SEEK : chain lost & reachable dash visible
    TRACK --> COAST : no dashes (t_lost <= 0.35s)

    RECOVER --> TRACK : valid chain >=2 recovered
    MEMORY --> TRACK : valid chain >=2 recovered
    SEEK --> TRACK : valid chain >=2 recovered

    COAST --> SEARCH : t_lost > 0.35s (or known turn side)
    SEARCH --> TRACK : valid chain >=2 recovered
    SEARCH --> BACKUP : SEARCH >= 0.5s & backup_enabled & count < 3
    BACKUP --> TRACK : 3-point turn complete & chain seen
    BACKUP --> SEARCH : 3-point turn complete & still blind
    SEARCH --> LOST : t_lost > SEARCH_SECONDS (if finite)

    TRACK --> NO_FRAME : camera stall > 0.50s
    NO_FRAME --> TRACK : fresh frame arrives
    TRACK --> DISARMED : X / Space
```

| State | Trigger Condition | Steering & Throttle Action |
|---|---|---|
| `DISARMED` | Initial live state or after `X`/`Space` | `CENTER (112)`, `THROTTLE_STOP (128)` |
| `SCANNING` | `MatColorScanner` collecting colour votes | `CENTER (112)`, `THROTTLE_STOP (128)` |
| `NO FRAME` | Live camera stalled $> 0.50\text{ s}$ | Halves steering, immediately stops (`128`) |
| `TRACK` | `n_chain >= 2`, valid target, passes commitment & switch guards | Dynamic-gain pure pursuit + optional `TIGHT` full lock + straight/curve or auto-speed throttle |
| `RECOVER` | 1–2 sideways dashes (`>= 65°`) within `1.6 P` and no straight continuation | Full lock (`RECOVER_LOCK_FRACTION = 1.0`) in turn direction at creep throttle |
| `MEMORY` | Vision lost, `map_memory_enabled`, remembered dashes fresher than `1.2 s` | Pure pursuit along motion-propagated `GhostPursuit` polyline at creep throttle |
| `SEEK` | Vision lost, at least one reachable dash visible (corridor-filtered if memory active) | Pure pursuit or full lock toward nearest valid dash at creep throttle |
| `COAST` | No dashes, `lost_for <= 0.35 s` and no active turn side | Holds filtered steering at creep throttle |
| `SEARCH` | Line lost beyond `COAST_SECONDS` or active `_last_target_side` | Full lock toward `_last_target_side` at creep throttle |
| `BACKUP` | In `SEARCH` for `>= 0.5 s` (cooldown `1.5 s`, max `3` repeats) | Timed 3-point turn: `stop (0.30s)` $\to$ `reverse (0.40s, opposite lock)` $\to$ `settle (0.20s, forward lock)` |
| `LOST` | Exceeds `SEARCH_SECONDS` | Zeroes steering and stops (`CENTER`, `THROTTLE_STOP`) |

### 6.2 Dynamic Steering & Turn Commitment

- **Bend-Adaptive Gain**: Computes normalized bend intensity $b = \text{clip}\!\left(\max\left(\frac{|\theta_{\text{ahead}}|}{60^\circ}, \frac{|\kappa|}{0.30}\right), 0, 1\right)$, filtered asymmetrically (`BEND_RISE = 0.50`, `BEND_FALL = 0.15`), interpolating gain factor between `GAIN_STRAIGHT_FACTOR = 0.40` and `GAIN_TURN_FACTOR = 1.40`:
  $$u_{\text{des}} = G \cdot f_{\text{gain}}(b) \cdot \kappa$$
  When $b \ge 0.85$ and $|\kappa| \ge 0.22$ in the same direction (`TIGHT`), steering snaps to full lock (`±STEER_LOCK_TICKS = ±96`, or `STEER_OVERRIDE_TICKS = 1000` clamped to `0..255`).
- **Smoothing & Slew Rate**: First-order filter (`STEER_SMOOTHING = 0.75`) followed by per-frame slew clamp (`STEER_SLEW_PER_FRAME = 60` ticks/frame), plus optional high-gain `TURN_TRIM_TICKS = 16` and manual alignment center `CENTER = 112`.
- **Turn Memory & Commitment**: Tracks an EMA `_turn_memory` (`TURN_MEMORY_RATE = 0.15`). If dashes vanish for `COMMIT_AFTER_SECONDS = 0.20 s` while $|\text{\_turn\_memory}| \ge 0.35$, `_commit_dir` locks the turn direction (preventing accidental U-turns onto an adjacent lane) until `COMMIT_RELEASE_FRAMES = 3` aligned frames or a strong nearby straight chain (`n_chain >= 4`, `Z <= 2.2 P`, `|turn_ahead| < 35°`) clears it.

---

## 7. Automatic Speed & Local Rolling Dash Memory

### 7.1 Vision-Driven Automatic Speed (`--auto-speed`, key `U`)

When enabled, `LapController._auto_speed_score(perc)` computes a dimensionless confidence score $s \in [0, 1]$:

$$s_{\text{straight}} = \min\!\left(s_{\kappa},\; s_{\text{turn}},\; s_{\text{steer}}\right), \qquad s_{\text{runway}} = \min\!\left(s_{\text{reach}},\; s_{\text{chain}}\right), \qquad s = s_{\text{straight}} \cdot s_{\text{runway}}$$

- **Straightness**: Linearly maps $|\kappa| \in [0.06, 0.26]$, $|\theta_{\text{ahead}}| \in [6^\circ, 30^\circ]$, and steering deflection fraction $\in [0.15, 0.80]$ to $[0, 1]$.
- **Sightline Runway**: Linearly maps farthest chained dash $Z_{\max} \in [2.0 P, 3.8 P]$ and chain length $n \in [2, 4.5]$ to $[0, 1]$ (capped at `0.5` if `contrast < 1.9`, and `0.0` if `path_blocked` or `tight`).
- **Asymmetric Filtering**: Ramps speed up slowly (`AUTO_SPEED_RISE = 0.15`) on open straights and brakes rapidly (`AUTO_SPEED_FALL = 0.60`) approaching corners or path ends, interpolating throttle between `[THROTTLE_STRAIGHT + auto_speed_min, THROTTLE_STRAIGHT + auto_speed_max]` (default shift bounds `-4..+10`, i.e., throttle `140..154`, plus `TURN_BOOST` clipped to `max_thr`).

### 7.2 Local Rolling Dash Memory (`--map-memory`, key `L`)

Implemented in `my-car-control-master/modular_driver/map_memory.py` (`LocalDashMemory`):

- **Open-Loop Body-Frame Propagation (`predict`)**: Every frame, transforms up to `MAP_MEMORY_MAX_POINTS = 40` stored dash points `(X, Z)` using bicycle-model motion from the previous `(throttle, steer_norm, dt)` (`MAP_MEMORY_SPEED_PER_TICK = 0.34 ch/s/tick`, `MAP_MEMORY_YAW_RATE = 2.0 rad/s`), expiring points older than `MAP_MEMORY_TTL = 2.5 s`.
- **Online Motion Self-Calibration (`_calibrate_motion`)**: On straight `TRACK` segments (`|steer_norm| <= 0.25`, `n_chain >= 3`), measures actual dash forward progression $\Delta Z / \Delta t$ and gently adapts `speed_per_tick` (EMA `0.92 / 0.08`).
- **Two Safety Benefits**:
  1. **Blind-Turn Bridging (`MEMORY` state)**: Builds a `GhostPursuit` polyline from remembered points fresher than `MAP_MEMORY_ASSIST_TTL = 1.2 s` when live dashes momentarily roll below the camera frame.
  2. **Stray-Dash Filtering**: Rejects `SEEK` candidates farther than `MAP_MEMORY_CORRIDOR = 1.4 P` from the remembered road corridor.

---

## 8. Smart-Road Perception & `BehaviorController` Layer

`my-car-control-master/smart_driver/drive_smart.py` layers object awareness and traffic rules cleanly on top of the same `WHITE_VARIANT` / `BLACK_VARIANT` dash tracker and `LapController` without modifying core `modular_driver` perception files.

### 8.1 Smart Perception Stack

- **YOLO Object Detection (`ObjectDetectorThread`, `smart_driver/perception_objects.py`)**: Runs exported YOLOv8 ONNX (`smart_driver/models/best.onnx`, `imgsz=416`, `conf=0.40`) asynchronously on live camera feeds or synchronously on offline videos, detecting `car`, `pedestrian`, `light_red`, and `light_green`, estimating ground-plane $(x_{\text{cm}}, z_{\text{cm}})$ via pinhole projection and apparent-height fallback, and smoothing tracks with `ObjectTracker`.
- **Smart Dash & Road Width (`smart_driver/perception_smart.py`)**:
  - Masks out detected `car` and `pedestrian` bounding boxes before dash extraction so vehicle reflections never hijack the dash chain.
  - Casts vectorized lateral rays (`measure_road_edges`) along the dash chain to continuously estimate left and right lane half-widths (`RoadWidthEstimator`), automatically scaling `SmartConfig` lane offsets, safety corridors, and lane-change durations (`apply_road_width`).
- **Virtual Crossing Pedestrian (`smart_driver/virtual_pedestrian.py`)**: Optional 2D animated pedestrian (`W` key or `--ped-trigger-frame N`) composited directly into the camera frame and merged into `ObjectPerception` for deterministic pedestrian-stop testing.

### 8.2 `BehaviorController` State Machine (`smart_driver/behavior.py`)

Configured from physical measurements and braking trials in `smart_driver/calibration.json` (`camera_height_cm`, `road_width_cm`, `stop_distance_cm`, `brake_ms`, `brake_level`), `BehaviorController.update(base_cmd, perc, obj_perc, now, armed)` intercepts `LapController`'s `base_cmd` and returns a `BehaviorDecision(state, command, target_lane_offset, reason)`:

| Priority | States | Trigger & Action |
|---|---|---|
| 1. Safety Stops | `APPROACH_STOP` $\to$ `BRAKING` $\to$ `STOPPED_RED` / `STOPPED_PED` | Active red traffic light (`<= red_stop_trigger_cm`) or crossing pedestrian (`<= ped_stop_trigger_cm`) applies calibrated reverse-pulse braking (`brake_ms`, `brake_level`), holds `THROTTLE_STOP`, and resumes after `green_confirm_sec` (`0.35 s`) or `clear_confirm_sec` (`1.1 s`). Interrupts even mid-overtake. |
| 2. Following | `FOLLOW` | Lead car detected in ego lane (`<= follow_trigger_cm = 40 cm`) slows below `follow_slow_cm` (`26 cm`) and emergency-stops below `follow_emergency_cm` (`13 cm`). |
| 3. Overtaking | `OVERTAKE_BACKOFF` $\to$ `CHANGE_LEFT` $\to$ `PASSING` $\to$ `CHANGE_RIGHT` (or `ABORT_PASS`) | In right-lane mode on a sufficiently wide straight (`!narrow_for_overtake`, left lane clear to `50 cm`), optionally backs off if too close, shifts `target_lane_offset` to `left_lane_offset_ch`, passes the lead car, and merges smoothly back to `right_lane_offset_ch`. |
| 4. Normal Driving | `CRUISE` | Passes through `LapController`'s `base_cmd` while holding the active lane offset (`right` or `center`). |

---

## 9. Actuation Failsafe & Synchronized `--record-dir` Triplet Recorder

### 9.1 Hardware Failsafe (`modular_driver/hardware.py`)

- **Single-Instance Lock (`SingleInstanceLock`)**: Binds exclusive localhost TCP port `127.0.0.1:23459` on live runs so two terminals can never transmit conflicting UDP commands simultaneously.
- **20 Hz Heartbeat & Watchdog (`SafeSender`)**: Transmits the 16-byte UDP drive packet (`0xCA 0x47 0xD5 ... byte[9]=wheel, byte[10]=speed, byte[14]=XOR(bytes 9..11), byte[15]=0x99`) to port `23458` every `HEARTBEAT_SECONDS = 0.05 s`. If the vision loop fails to refresh within `COMMAND_STALE_SECONDS = 0.35 s`, `SafeSender` automatically transmits `(CENTER=112, THROTTLE_STOP=128)`.

### 9.2 Standardized Task 8 Race Triplet (`--record-dir`)

Both `modular_driver/runner.py` (shared by `drive_white`, `drive_black`, `drive_auto`, `drive_auto_v2`) and `smart_driver/drive_smart.py` support `--record-dir <dir>` and `--max-frames <N>` while preserving backward compatibility with `--out` and `--log`.

Every recorded directory `<dir>` contains three strictly synchronized artifacts:

1. **`original.mp4`**: Exact raw unannotated camera frames captured *before* `prepare_frame()` / overlay drawing, written at exact source FPS (`fps_src` for `--video`, `25.0` for live camera).
2. **`overlay.mp4`**: Exact annotated `draw_view(...)` (+ smart overlay in `smart` mode) frames written at the exact same FPS and frame count (`skip_ui` is forcibly disabled whenever `--record-dir` is active).
3. **`commands.csv`**: Per-frame command and telemetry log with guaranteed leading columns:
   - **`runner.py` schema**:
     `time,frame,wheel,speed,state,n_dashes,n_candidates,target_x,target_z,curvature,turn_ahead_deg,contrast,road_v,proc_ms,hug_offset`
   - **`drive_smart.py` schema**: Same 15 leading columns followed by
     `behavior_state,lane_offset_ch,n_objects,lead_z_cm,light_state,light_z_cm,ped_z_cm,det_ms,left_lane_ch,right_lane_ch`
   - `frame`: Contiguous 0-based integer `0, 1, ..., N-1`.
   - `time`: `frame / fps` (seconds, 6 decimals) in offline video mode so timestamps lock to exact video frame rate; elapsed seconds since frame `0` in live mode.
   - `wheel` / `speed`: Actual 8-bit integer command bytes in `0..255`.

**Hard Synchronization Invariant** (enforced by writing all three outputs together at the end of every processed frame and verified by `verify_race_triplet()`):

$$\text{frames}(\texttt{original.mp4}) = \text{frames}(\texttt{overlay.mp4}) = \text{rows}(\texttt{commands.csv})$$

$$\text{fps}(\texttt{original.mp4}) = \text{fps}(\texttt{overlay.mp4}) = \text{fps}_{\text{source}}$$

### 9.3 Automated CLI & Python API (`my-car-control-master/tools/race_recorder.py`)

`race_recorder.py` wraps all five driver modes (`white`, `black`, `auto`, `auto_v2`, `smart`) and automatically verifies every recorded triplet:

```powershell
# Record a verified 60-frame race triplet in auto-color mode
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py `
    --video logs\mat_drive_20261225_195054.mp4 `
    --mode auto `
    --record-dir races\example_race `
    --max-frames 60

# Verify any existing race triplet folder (from race_recorder, sim_mat_env, or live --record-dir)
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py `
    --verify races\example_race --json
```

**Python API**:

- `record_video_race(video_path, mode, record_dir, max_frames=0, extra_args=None) -> dict`
- `verify_race_triplet(record_dir, *, expected_fps=None, fps_tol=0.25, strict=True) -> dict`

Both return a structured summary dictionary containing `ok`, `errors`, `frames`, `original_frames`, `overlay_frames`, `csv_rows`, `fps`, `original_fps`, `overlay_fps`, `duration_sec`, `track_pct`, `armed_track_pct`, `avg_proc_ms`, `avg_wheel`, `min_wheel`, `max_wheel`, `avg_speed`, `min_speed`, `max_speed`, and `state_counts`.
