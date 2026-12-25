# Assignment Conclusion & Framework Results

This document concludes the EX5 Autonomous WiFi RC Mini Car assignment with an evidence-backed summary of the completed framework, quantitative results across simulation, real recorded RC car videos, and historical live runs, key engineering strengths, observed limitations, and recommended future work. All figures below are grounded directly in [`benchmark_results.json`](../my-car-control-master/tools/benchmark_results.json), [`historical_logs_audit.csv`](../races/historical_logs_audit.csv), [`TRAINING_AND_BENCHMARK.md`](TRAINING_AND_BENCHMARK.md), [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md), [`RACES_CATALOG.md`](RACES_CATALOG.md), [`OPTIMAL_SIMULATION.md`](OPTIMAL_SIMULATION.md), and [`CONTROL_LOOP.md`](CONTROL_LOOP.md).

---

## 1. Executive Summary

The EX5 framework delivers a complete, reproducible, **video-driven autonomous driving stack** for a WiFi RC mini car (`rtsp://172.16.11.1/live/ch00_1` video in $\rightarrow$ 16-byte UDP port `23458` `<wheel, speed>` packets out), unified across **four execution targets** without altering core perception or control code:

1. **Physical WiFi RC Mini Car** (`modular_driver` & `smart_driver` over RTSP + 20 Hz UDP heartbeat).
2. **Unity 6000.7.1f1 Hybrid 3D Simulator** (default `PythonVideoBridge` via HTTP MJPEG `:23459` + 16-byte UDP `:23458`, plus runtime `M`-key toggle to `NativeCSharp` and `Tab` FPV/Sky view).
3. **Headless Python FPV Play-Mat Simulator** ([`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py)) reproducing Unity's exact 60-marker spline play-mat ($20.0\text{ m} \times 29.232\text{ m}$), pinhole `GroundCamera` geometry, and Ackermann kinematics for deterministic CPU-only CI, benchmarking, and parameter sweeps.
4. **Offline Video Replay & Standardized Triplet Recording** ([`race_recorder.py`](../my-car-control-master/tools/race_recorder.py) + `--record-dir`), guaranteeing exact frame-count and FPS parity across `original.mp4`, `overlay.mp4`, and `commands.csv`.

Across the entire verification suite, every automated gate passes with exit code `0`: **7/7** smart-stack component tests ([`test_smart_stack.py`](../my-car-control-master/smart_driver/training/test_smart_stack.py)), **1/1** ONNX numerical/CPU test ([`test_onnx_backend.py`](../my-car-control-master/smart_driver/training/test_onnx_backend.py)), **7/7** Layer 1/3/4 pipeline tests ([`test_race_pipeline.py`](../my-car-control-master/smart_driver/training/test_race_pipeline.py)), and **6/6** standardized Task 8 race triplets under [`races/`](../races/).

---

## 2. Quantitative Results Comparison

### 2.1 Simulation vs. Real RC Videos vs. Historical Live Car Runs

| Domain / Source | Representative Run | Mode | Duration / Frames | `% TRACK` (Armed) | Losses | Mean Latency / Throughput | Key Telemetry / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Closed-Loop Sim** (Benchmark) | `sim_white_lap` | `white` | 500 f (20.0 s @ 25 fps) | **100.0%** (100.0%) | 0 | `28.98 ms` (`34.5 aFPS`) | 73.23 m driven (`3.65 m/s`), 0 off-track, 5.38 avg chain |
| **Closed-Loop Sim** (Benchmark) | `sim_auto_lap` | `auto` | 500 f (20.0 s @ 25 fps) | **98.0%** (**100.0%**) | 0 | `28.02 ms` (`35.7 aFPS`) | Locked `WHITE on BLUISH` in 10 f (`0.40 s`), 71.64 m |
| **Closed-Loop Sim** (Benchmark) | `sim_black_mat` | `black` | 400 f (16.0 s @ 25 fps) | **100.0%** (100.0%) | 0 | **`15.94 ms`** (**`62.7 aFPS`**) | Dark dashes on bright mat, 47.62 m (`2.97 m/s`), 0 off-track |
| **Closed-Loop Sim** (Task 8 Triplet) | [`race_03_sim_black_mat`](../races/race_03_sim_black_mat/) | `auto --dark-dashes` | 400 f (16.0 s @ 25 fps) | **97.5%** (**100.0%**) | 0 | `18.48 ms` | Locked `BLACK on WHITE` in 10 f, 46.5 m, exact triplet parity |
| **Real Raw FPV Video** (Benchmark) | `real_smart_car_300` | `auto` | 300 f (12.0 s @ 25 fps) | **100.0%** (100.0%) | 0 | `30.93 ms` (`32.3 aFPS`) | 1280×720 raw FPV, locked `WHITE on DARK GREY` in 10 f, `0.04` smooth |
| **Real Raw FPV Video** (Task 8 Triplet) | [`race_06_real_smart_car`](../races/race_06_real_smart_car/) | `smart` | 350 f (14.0 s @ 25 fps) | **97.1%** (**100.0%**) | 0 | `42.97 ms` | Full YOLO11n ONNX + `BehaviorController` + triplet encoding |
| **Real HUD Video** (Benchmark / Triplet) | `real_mat_short` / [`race_04_real_mat_short`](../races/race_04_real_mat_short/) | `auto` | 116 f (4.64 s @ 25 fps) | 29.3% / 0.0%* | 14 / — | `22.97 ms` / `16.15 ms` | 1920×1056 HUD capture; exercises `SEEK/COAST/SEARCH/BACKUP` |
| **Real Non-Mat Stress** (Benchmark / Triplet) | `real_mat_track_300` / [`race_05_real_mat_track`](../races/race_05_real_mat_track/) | `white` | 500 f (19.98 s @ 25.02 fps) | 0.0%* | 1 | `13.99 ms` (`71.5 aFPS`) | Open-loop failsafe stress test; exact `25.023 fps` triplet parity |
| **Historical Live Car** (Best Modular) | `logs/mat_drive_20261225_015823.csv` | `modular` | 8,300 armed f (**339.9 s**) | **96.4%** | 41 | Live 25 fps | Mean throttle `147.67`, peak curvature `1.1655` |
| **Historical Live Car** (Runner-Up) | `logs/mat_drive_20261225_030957.csv` | `modular` | 6,003 armed f (**247.8 s**) | **94.5%** | 38 | Live 25 fps | Mean throttle `149.22`; `#3` run: `312.7 s` at **93.9% TRACK** |
| **Historical Live Car** (Best Smart) | `logs/smart_drive_20261224_233453.csv` | `smart` | 4,047 armed f (**252.1 s**) | **90.3%** | 38 | Live RTSP+YOLO | Mean throttle `136.28` (`smart_drive_20261224_234326.csv`: `140.9 s`, **93.7%**) |

*\*Open-loop clips whose geometry or pre-baked HUD overlays prevent dash chaining, validating the controller's recovery FSM rather than lane-keeping accuracy.*

### 2.2 Smart-Road YOLO11n ONNX, Calibration & Parameter Sweep Highlights

- **YOLO11n ONNX Detector** ([`best.onnx`](../my-car-control-master/smart_driver/models/best.onnx), `10.57 MB`, `imgsz=416`, `cv2.dnn` CPU-only on Python 3.15 / OpenCV 5.0.0):
  - **CPU Latency**: **25.42 ms mean**, **33.28 ms p95**, **34.53 ms max** (**39.3 Hz** achievable rate), decoupled from the steering loop via `ObjectDetectorThread`.
  - **Held-Out Test Accuracy** ([`metrics_summary.json`](../my-car-control-master/smart_driver/models/metrics_summary.json)): **0.9022 mAP50** / **0.7896 mAP50-95** overall — `red traffic light` (**1.0000** mAP50), `car` (**0.9977** mAP50), `green traffic light` (**0.9505** mAP50), and `pedestrian` (**0.6606** mAP50).
- **Physical Vehicle & Brake Calibration** ([`calibration.json`](../my-car-control-master/smart_driver/calibration.json)):
  - 8 hardware braking trials (`fwd_throttle=146`, reverse brake pulse `104` for `120 ms`) measured **7.38 cm mean** stopping distance (`6.5 – 8.5 cm`, `std = 0.60 cm`), with `+10.0 cm` side-by-side overtaking clearance (`16.0 cm` road vs. `2 × 3.0 cm` car width).
- **Automated 18-Trial Parameter Sweep** ([`benchmark.py`](../my-car-control-master/tools/benchmark.py) `--sweep --sweep-target both`):
  - **Closed-loop simulation**: Best config (`STEER_GAIN=157.5 [1.25×]`, `speed_shift=+8`, `line_mode=off`) scored **94.27/100** (**100.0% TRACK**, `1.0%` full-lock, `2.70` smoothness), whereas `line_mode=inside` at `0.75×` gain collapsed to **52.62/100** (`49.0% TRACK`, `44.0%` full-lock).
  - **Open-loop real video**: All 18 trials scored `78.00 – 82.40` (fixed `78.5% TRACK`), proving empirically why closed-loop simulation is indispensable for safe gain and racing-line optimization.
- **Historical Fleet Audit** ([`historical_logs_audit.csv`](../races/historical_logs_audit.csv)): Non-destructively cataloged all **212** pre-existing CSVs (`114` substantial runs $\ge 5\text{ s}$ armed, `6` short runs, `28` disarmed/legacy vision logs, `64` empty/aborted), documenting the progression from early November 2026 prototypes (`12.0% TRACK` on `mat_drive_20261116_011050.csv`) to mature December 2026 live runs (`90.1% – 96.4% TRACK`).

---

## 3. Key Engineering Strengths

1. **Unified Video-Driven Control Loop**: Live RTSP, Unity Hybrid MJPEG, headless Python FPV simulation, and offline `.mp4` replays execute the exact same `prepare_frame` $\rightarrow$ `GroundCamera` $\rightarrow$ `DashFinder` $\rightarrow$ `LapController` / `BehaviorController` pipeline. Zero ground-truth cheating exists in simulation, and the 16-byte UDP actuation protocol (`CENTER=112`, `THROTTLE_STOP=128`, XOR checksum at `byte[14]`) is bit-identical across real hardware and Unity's `RCCarUdpReceiver`.
2. **Sim-to-Real Camera & Track Calibration**: Both Unity (`FPVCamera`: `H=0.44 m`, `FOV=76°`, `pitch=-5°`) and Python's headless `cv2.remap` renderer (`f = 0.36 W = 230.4 px`, horizon `0.556 H_img`) match `GroundCamera` (`FOCAL_FRACTION=0.36`, `HORIZON_FRACTION=0.57`, verified round-trip error `1.78e-15`) and `BuildPlayMatTrack.cs` verbatim (`2.80 m` road, `0.764 m` dash period = `1.74` camera heights vs. `NOMINAL_PERIOD=1.8`). `MatColorScanner` auto-locks both standard (`WHITE on BLUISH` / `WHITE on DARK GREY`) and inverted (`BLACK on WHITE`) mats in **10 frames (`0.40 s`)** without manual threshold retuning.
3. **Real-Time CPU-Only Latency & Safety Failsafes**: Every classical scenario runs faster than the `25 fps` (`40 ms`) camera cadence on CPU alone (**32.3 – 71.5 achievable FPS**), backed by `CAP_PROP_BUFFERSIZE=1` latest-frame capture, `SingleInstanceLock`, `0.50 s` `NO FRAME` stall detection, `0.35 s` `SafeSender` 20 Hz watchdog revert, and bounded `3×` reverse-turn `BACKUP` recovery.
4. **Modular Smart-Road YOLO Integration**: `smart_driver` layers `best.onnx` (CPU `cv2.dnn`, `39.3 Hz`), pinhole + apparent-height distance estimation, ignore-box dash masking, vectorized `RoadWidthEstimator`, `VirtualPedestrian`, and the priority-ordered `BehaviorController` (`STOPPED_RED`/`STOPPED_PED` > `FOLLOW` > `CHANGE_LEFT`/`PASSING`/`CHANGE_RIGHT` > `CRUISE`) cleanly on top of `modular_driver` without modifying core lane-following modules.
5. **Standardized Task 8 Triplet Recording & 5-Layer Testing**: Native `--record-dir` support in `runner.py`, `drive_smart.py`, and `sim_mat_env.py` — validated by `race_recorder.verify_race_triplet(..., strict=True)` and `test_race_pipeline.py --strict --check-races races` — guarantees exact `original.mp4` / `overlay.mp4` / `commands.csv` synchronization for auditable post-race analysis.

---

## 4. Limitations & Observed Failure Modes

- **Open-Loop vs. Closed-Loop Divergence & Cropped/HUD Video Sensitivity**: As seen in `real_mat_short` (`1920×1056` HUD recording: `29.3% TRACK`, 14 losses) and `race_04_real_mat_short` / `race_05_real_mat_track` (`0.0% TRACK`), feeding HUD-annotated or non-flat-ground camera recordings breaks dash chaining, and open-loop replay cannot steer back onto the track after a transient lighting shift. Raw uncropped FPV capture (`record_raw.py` / `--record-dir` `original.mp4`) is mandatory.
- **Pedestrian Detection Generalization**: While `car` (`0.9977`), `red traffic light` (`1.0000`), and `green traffic light` (`0.9505`) exceed `0.95 mAP50`, `pedestrian` remains the weakest class at **`0.6606 mAP50`** (`0.5475 mAP50-95`) due to small-object scale and limited pose diversity in the training dataset.
- **Synchronous Smart-Mode Recording Overhead**: Running YOLO11n synchronously per frame alongside full dual-video encoding (`race_06_real_smart_car`) averages **`42.97 ms/frame`** (~23.3 FPS), slightly above the `40 ms` real-time budget at 25 fps (live driving avoids this by running YOLO asynchronously in `ObjectDetectorThread`).
- **Simulation Simplifications**: The headless Python simulator uses flat-ground bicycle kinematics without tire slip, camera motion blur, or 3D lighting/shadow variation, and currently tests classical lane-following (`white|black|auto|auto_v2`) without 3D dynamic traffic actors (cars, pedestrians, traffic lights). Meanwhile, Unity Editor C# scripts could only be verified statically in this headless workspace.
- **Aggressive Apex-Cutting Instability**: Closed-loop parameter sweeps showed that `line_mode=inside` combined with low steering gain (`0.75×`) degrades tracking to `49.0%` by cutting too close to the inside curb; `line_mode=off` remains the safest default.

---

## 5. Future Work & Assignment Conclusion

### Recommended Next Steps
1. **Expand Pedestrian Dataset & Retrain YOLO11n**: Collect additional raw uncropped footage of miniature pedestrians across varied lighting, distances, and angles via `record_raw.py` / `extract_frames.py` to lift `pedestrian` mAP50 above `0.85`, and optionally quantize `best.onnx` to INT8/FP16 or `imgsz=320` for sub-15 ms CPU inference.
2. **Add Dynamic Smart-Road Actors to Headless Simulation**: Extend `sim_mat_env.py` with synthetic traffic lights, lead cars, and crossing pedestrians so `BehaviorController` overtaking and red-light braking can be regression-tested closed-loop in CI alongside Unity 6.
3. **Live Unity 6 Hybrid Bridge End-to-End Capture**: Run `run_unity_sim.py --mode auto --record-dir races/race_unity_hybrid` inside Unity Editor Play Mode to archive a live 3D PhysX triplet directly alongside the 6 headless/real triplets in `races/`.
4. **Hardware Telemetry Alignment & Pruning**: Adopt `--record-dir` as the default for all future physical car sessions and archive the 64 zero-byte/header-only historical CSVs identified in `historical_logs_audit.csv`.

### Conclusion
The EX5 Autonomous WiFi RC Mini Car framework successfully bridges simulation and real-world deployment through a single, rigorously verified video-driven pipeline. By pairing deterministic flat-ground geometry and adaptive CIE Lab perception (`100.0%` armed tracking in closed-loop simulation and up to `96.4%` tracking over 5.6-minute live RC car runs) with CPU-real-time YOLO11n object awareness (`0.9022 mAP50` at `39.3 Hz`), two-layer simulation (Unity 6 Hybrid + Headless Python FPV), automated parameter benchmarking, a 5-layer test suite, and strictly synchronized Task 8 race triplets, the project provides a clean, reproducible foundation for both autonomous racing and smart-road urban driving research.
