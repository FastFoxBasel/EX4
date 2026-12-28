# Calibration, Tuning & Automated Benchmark (EX4)

This document defines the **calibration, offline parameter optimization, and automated benchmarking** workflow for the EX4 autonomous WiFi FPV RC mini-car framework across both **closed-loop simulation** and **real recorded RC car videos**. All parameters, workflows, and figures below are grounded in the repository code and measured directly by [`benchmark.py`](../my-car-control-master/tools/benchmark.py) into [`race-videos/benchmark_results.json`](../race-videos/benchmark_results.json).

---

## 1. Classical Perception & Control Calibration Workflow

The autonomous lane-following stack in [`my-car-control-master/modular_driver/`](../my-car-control-master/modular_driver/) does not require neural network training; instead, it relies on **three deterministic calibration and offline optimization stages**:

### 1.1 Pre-Drive CIE Lab Auto-Color Calibration (`MatColorScanner`)
Implemented in [`perception_auto.py`](../my-car-control-master/modular_driver/perception_auto.py) and configured in [`config.py`](../my-car-control-master/modular_driver/config.py):

1. **Road Surface Estimation**: Samples the lower-center road corridor (`y >= 0.70 * full_height`, `x in [0.20, 0.80] * width`) to compute the median road CIE Lab vector `(L, a, b)`.
2. **Dual-Polarity Hypothesis Probing**: Evaluates both `bright` (white dashes on dark/colored road) and `dark` (black dashes on white/light-grey road) probes through the full `AdaptiveDashFinder` beam-search dash chaining pipeline.
3. **Validation Gates**: A candidate frame vote is accepted only if:
   - At least `AUTO_SCAN_MIN_CHAIN = 2` dashes chain cleanly,
   - Measured dash chroma is neutral (`sqrt((a-128)^2 + (b-128)^2) <= AUTO_MAX_DASH_CHROMA = 45.0`),
   - Luminance contrast `|ΔL| >= 25.0` and total Lab separation `||dash_lab - road_lab|| >= AUTO_MIN_COLOR_SEP = 35.0`.
4. **Rolling Majority Lock**: Once one polarity accumulates `AUTO_SCAN_CONFIRM_FRAMES = 10` votes within an `AUTO_SCAN_WINDOW = 15` frame window, the scanner locks a `ColorProfile` (median road/dash Lab + median `best_horizon`) and enables bounded illumination drift tracking (`AUTO_ROAD_DRIFT_MAX = 25.0` Lab L units) while driving.
   - Measured lock times in EX4: **10 frames** (`0.40 s`) on `sim_auto_lap` (`WHITE on BLUISH`), **10 frames** (`0.40 s`) on `race_03_sim_black_mat` (`BLACK on WHITE`), and **13 frames** (`0.52 s`) on `real_mat_short` (`WHITE on BLACK`).

### 1.2 Camera Geometry & Horizon Calibration (`GroundCamera`)
Implemented in [`camera.py`](../my-car-control-master/modular_driver/camera.py) and [`config.py`](../my-car-control-master/modular_driver/config.py):

| Constant (`config.py`) | Default Value | Role in Pipeline |
| :--- | :---: | :--- |
| `WORK_WIDTH` | `424 px` | Horizontal resolution of cropped road working band |
| `FOCAL_FRACTION` | `0.36` | Pinhole focal length `f = 0.36 * width` (`~76°` horizontal FOV) |
| `HORIZON_FRACTION` | `0.57` | Nominal horizon row (online pitch tracking within `[0.48, 0.68]`, step `0.025`) |
| `NOMINAL_PERIOD` (`P`) | `1.8 ch` | Nominal centre-dash period in camera-height units |
| `ROAD_HALF_WIDTH` | `3.3 ch` | Play-mat half-width in camera-height units |
| `LOOKAHEAD` / `MAX_RANGE` | `2.0 * P` / `5.2 * P` | Pure-pursuit lookahead circle and far-range perception cutoff |
| `CENTER` / `STEER_LOCK_TICKS` | `112` / `96` | Calibrated steering center byte and autonomous lock range (`16..208`) |
| `THROTTLE_STOP` / `THROTTLE_STRAIGHT` | `128` / `144` | Neutral motor stop and base forward straight throttle |

On a straight road with $\ge 4$ chained dashes, pressing **`K`** invokes `estimate_horizon(chain)` to fit $1 / (y_i - y_h)$ linearly and recover the exact horizon fraction and dash period for any new camera mount angle.

### 1.3 Offline Parameter Optimization (`benchmark.py --sweep`)
Rather than tuning `STEER_GAIN`, `speed_shift`, and `line_mode` purely by trial-and-error on the physical car, [`benchmark.py`](../my-car-control-master/tools/benchmark.py) implements an automated 18-trial grid sweep (`--sweep`) over:
- `STEER_GAIN` scale: `0.75x` (`94.5`), `1.00x` (`126.0`, default), `1.25x` (`157.5`)
- `speed_shift`: `+0`, `+4`, `+8` ticks above `THROTTLE_STRAIGHT` (`144`)
- `line_mode`: `"off"` (centerline pursuit) vs. `"inside"` (corner apex hugging)

Each trial is ranked by a transparent **composite objective score** in `[0, 100]` balancing tracking reliability, steering smoothness, actuator headroom, and speed:

```text
CompositeScore = 100 * (
    0.45 * (track_pct / 100)
  + 0.25 * clip(1 - steer_smoothness / 25, 0, 1)
  + 0.15 * (1 - full_lock_pct / 100)
  + 0.15 * clip((speed_mean - 128) / 30, 0, 1)
)
```

---

## 2. Automated Benchmark Methodology & Measured Results

[`benchmark.py`](../my-car-control-master/tools/benchmark.py) runs the **unmodified** `modular_driver` perception and `LapController` state machine across both **real recorded videos** (archived inputs used at benchmark generation time) and **closed-loop headless Play-Mat FPV simulation** ([`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py)), using deterministic frame timestamps (`t = frame / fps`) so controller timers (`COMMIT_AFTER_SECONDS`, `COAST_SECONDS`, `BACKUP_AFTER_SECONDS`) are 100% reproducible.

### 2.1 Test Environment
- **OS / CPU**: Windows 11 (`Windows-11-10.0.26300-SP0`), 16 logical CPU cores
- **Runtime**: Python `3.15.2`, OpenCV `5.0.0`, NumPy `2.5.4` (CPU-only execution)
- **Full JSON Output**: [`race-videos/benchmark_results.json`](../race-videos/benchmark_results.json)

### 2.2 Simulation vs. Real Videos: Full Measured Results Table (5 EX4 Scenarios)

| Scenario | Category | Mode | Frames | FPS | `% TRACK` (Armed) | Losses | Avg Chain | `proc_ms` (mean / p95 / max) | Achievable FPS | Steer Smooth (`\|Δwheel\|`) | Full-Lock `%` | Wheel (mean / min..max) | Speed (mean / min..max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sim_white_lap`** | Simulation (closed-loop) | `white` | 500 | 25.0 | **100.0%** (100.0%) | 0 | 5.38 | 29.21 / 63.76 / 88.25 | 34.2 | 6.37 | 6.6% | 106.4 (16..208) | 153.2 (130..158) |
| **`sim_auto_lap`** | Simulation (closed-loop) | `auto` | 500 | 25.0 | **98.0%** (100.0%) | 0 | 5.37 | 30.39 / 66.18 / 91.36 | 32.9 | 5.98 | 6.2% | 107.5 (16..208) | 152.7 (128..158) |
| **`sim_black_mat`** | Simulation (closed-loop) | `black` | 400 | 25.0 | **100.0%** (100.0%) | 0 | 5.18 | 18.00 / 40.72 / 71.77 | 55.6 | 3.98 | 5.5% | 107.9 (16..208) | 148.5 (130..152) |
| **`real_mat_short`** | Real Video (`1920x1056`) | `auto` | 116 | 25.0 | **29.3%** | 14 | 0.88 | 23.32 / 31.26 / 36.46 | 42.9 | 23.62 | 37.1% | 124.4 (16..208) | 146.6 (128..152) |
| **`real_mat_track_300`** | Real Video (`1920x1080`) | `white` | 300 | 25.02 | **0.0%** | 1 | 0.00 | 14.68 / 20.76 / 35.78 | 68.1 | 0.32 | 10.3% | 102.0 (16..112) | 125.8 (104..130) |

### 2.3 Key Engineering Observations (Simulation vs. Real)
1. **Real-Time CPU Headroom Across All Scenarios**: Every scenario exceeds the 25 FPS camera cadence on CPU alone (**32.9 – 68.1 achievable FPS**), with `black` / inverted-frame detection (`18.00 ms/frame`, 55.6 FPS) significantly faster than `white` / `auto` paint-masked detection (`29.21 – 30.39 ms/frame`, 32.9–34.2 FPS).
2. **Closed-Loop Simulation Stability**: All three simulation modes (`sim_white_lap`, `sim_auto_lap`, `sim_black_mat`) sustain **100.0% armed TRACK**, **0 losses**, **0 off-track frames**, and strong multi-dash chains (**5.18 – 5.38 dashes/frame**) covering **47.62 – 73.23 m** of track at `2.97 – 3.65 m/s`. The 2% difference in `sim_auto_lap` (`98.0%` overall vs. `100.0%` armed) is purely the 10-frame (`0.40 s`) initial `MatColorScanner` color-lock phase.
3. **Why Real-Video Clips Diverge Under Open-Loop Replay**:
   - `real_mat_short` (archived `mat_drive_20261225_195054.mp4`, later removed from the repository to keep video storage lean): A `1920x1056` HUD cockpit recording (rather than raw FPV camera video), causing UI overlays and double-cropping to fragment dash chains (`0.88` avg chain, `29.3% TRACK`, 14 loss episodes) — confirming why raw uncropped video capture (`original.mp4` in Task 8) is essential.
   - `real_mat_track_300` (archived `20260629103348.mp4`, later removed from the repository): Non-mat wide-angle footage that exhibits `0.0% TRACK` under flat-ground FPV dash detection, cleanly exercising the controller's open-loop failsafe progression (`SEEK` -> `COAST` -> `SEARCH` -> `BACKUP`, 203 `SEARCH` / 69 `BACKUP` / 27 `COAST` frames).

---

## 3. Closed-Loop Simulation Parameter Sweep (`--sweep --sweep-target sim`)

An 18-trial closed-loop grid sweep (`3 gain scales x 3 speed shifts x 2 line modes`, 200 frames/trial) was executed on [`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py) and stored in [`race-videos/benchmark_results.json`](../race-videos/benchmark_results.json):

| Rank | `STEER_GAIN` (Scale) | `speed_shift` | `line_mode` | Composite Score | `% TRACK` | Losses | Smooth (`\|Δwheel\|`) | Full-Lock `%` | Mean Speed | Mean `proc_ms` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Best)** | **157.5 (1.25x)** | **+8** | **`off`** | **94.27** | **100.0%** | **0** | **2.70** | **1.0%** | **152.25** | 23.82 |
| 2 (Default gain) | 126.0 (1.00x) | +8 | `off` | 93.66 | 100.0% | 0 | 3.10 | 2.5% | 152.26 | 25.27 |
| 3 | 94.5 (0.75x) | +8 | `off` | 93.25 | 100.0% | 0 | 3.15 | 4.5% | 152.16 | 27.79 |
| 4 | 157.5 (1.25x) | +4 | `off` | 92.57 | 100.0% | 0 | 2.30 | 1.5% | 148.19 | 24.61 |
| 5 | 126.0 (1.00x) | +4 | `off` | 92.51 | 100.0% | 0 | 2.26 | 2.0% | 148.14 | 25.66 |
| 16 | 157.5 (1.25x) | +0 | `inside` | 59.05 | 58.0% | 2 | 5.69 | 36.0% | 136.07 | 17.67 |
| 17 | 157.5 (1.25x) | +4 | `inside` | 52.76 | 48.5% | 1 | 6.08 | 45.0% | 135.53 | 15.35 |
| **18 (Worst)** | **94.5 (0.75x)** | **+4** | **`inside`** | **52.62** | **49.0%** | **1** | **6.64** | **44.0%** | **135.62** | 17.68 |

### Engineering Insight: Why Closed-Loop Simulation Is Essential for Tuning
In closed-loop simulation on the white-dash mat, steering commands physically move the car: aggressive apex-cutting (`line_mode="inside"`) at `+4` speed shift and `0.75x`–`1.25x` gain pushes the vehicle too close to the inside curb, collapsing tracking to **`48.5% – 49.0% TRACK`**, saturating steering at **`44.0% – 45.0%` full-lock**, and triggering repeated three-point `BACKUP` recoveries. By contrast, centerline pursuit (`line_mode="off"`) at `1.00x – 1.25x` gain (`126.0 – 157.5`) achieves **`100.0% TRACK`** with **`0` losses**, only **`1.0% – 2.5%` full-lock**, and smooth **`2.70 – 3.10` ticks/frame** steering changes. Separately, live track tuning on the physical black-dash white tabletop mat ([`race-videos/Race_05_final/`](../race-videos/Race_05_final/)) established the updated `BLACK_VARIANT` defaults in [`drive_black.py`](../my-car-control-master/modular_driver/drive_black.py) (`gain=114.0 [19%]`, `turn_boost=6`, `speed_shift=8`, `auto_speed=True [8..12]`, `line_mode="inside"`, `backup_enabled=False`).

---

## 4. Reproducible Commands (Windows PowerShell)

```powershell
$py = "my-car-control-master\.venv\Scripts\python.exe"

# 1. Run full EX4 closed-loop simulation benchmark & 18-trial sim sweep
& $py my-car-control-master\tools\benchmark.py --sweep --sweep-target sim --sweep-frames 200 --output race-videos\benchmark_results.json

# 2. Run benchmark without parameter sweep (fast ~30s check)
& $py my-car-control-master\tools\benchmark.py --output race-videos\benchmark_results.json

# 3. Run standalone headless closed-loop simulation with overhead sky video
& $py my-car-control-master\tools\sim_mat_env.py --mode auto --frames 500 --record-dir race-videos\race_sim_check --sky-video
```
