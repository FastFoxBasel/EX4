# Assignment Conclusion & Framework Results (EX4)

This document concludes the EX4 Autonomous WiFi RC Mini Car assignment with an evidence-backed summary of the completed framework, quantitative results across simulation, real recorded RC car videos, and historical live runs, key engineering strengths, observed limitations, and recommended future work. All figures below are grounded directly in [`race-videos/benchmark_results.json`](../race-videos/benchmark_results.json), [`race-videos/historical_logs_audit.csv`](../race-videos/historical_logs_audit.csv), [`TRAINING_AND_BENCHMARK.md`](TRAINING_AND_BENCHMARK.md), [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md), [`RACES_CATALOG.md`](RACES_CATALOG.md), [`OPTIMAL_SIMULATION.md`](OPTIMAL_SIMULATION.md), and [`CONTROL_LOOP.md`](CONTROL_LOOP.md).

---

## 1. Executive Summary

The EX4 framework delivers a complete, reproducible, **video-driven autonomous driving stack** for a WiFi RC mini car (`rtsp://172.16.11.1/live/ch00_1` video in $\rightarrow$ 16-byte UDP port `23458` `<wheel, speed>` packets out), unified across **four execution targets** without altering core perception or control code:

1. **Physical WiFi RC Mini Car** (`modular_driver` over RTSP + 20 Hz UDP heartbeat with `SafeSender` watchdog & `SingleInstanceLock`).
2. **Unity 6000.7.1f1 Hybrid 3D Simulator** (default `PythonVideoBridge` via HTTP MJPEG `:23459` + 16-byte UDP `:23458`, plus runtime `M`-key toggle to `NativeCSharp`, `Tab` FPV/Sky camera toggle, and prebuilt Windows standalone executable).
3. **Headless Python FPV Play-Mat Simulator** ([`sim_mat_env.py`](../my-car-control-master/tools/sim_mat_env.py)) reproducing Unity's exact 60-marker spline play-mat ($20.0\text{ m} \times 29.232\text{ m}$), pinhole `GroundCamera` geometry, and Ackermann kinematics for deterministic CPU-only CI, benchmarking, and parameter sweeps.
4. **Offline Video Replay & Standardized Triplet Recording** ([`race_recorder.py`](../my-car-control-master/tools/race_recorder.py) + `--record-dir`), guaranteeing exact frame-count and FPS parity across `original.mp4`, `overlay.mp4`, and `commands.csv`.

Across the automated verification suite ([`test_race_pipeline.py`](../my-car-control-master/tests/test_race_pipeline.py)) and standardized recordings under [`race-videos/`](../race-videos/), every verification gate passes — culminating in two physical real-car milestones:
- **White-Dash Colored Play-Mat ([`race_04_real_mat_2laps`](../race-videos/race_04_real_mat_2laps/)):** **2 consecutive autonomous laps** on the real large play-mat in **58 s total (Lap 1: 27 s, Lap 2: 31 s)**.
- **Black-Dash White Play-Mat ([`Race_05_final`](../race-videos/Race_05_final/)):** **~60 s continuous autonomous driving** captured in dual angles (`Overhead_View.mp4` + compressed `61.73 MB` `Overlay_view.mp4`, `Black On Light Grey`, `Track 81%`, `Speed +8..+12`, `Line inside`, `Backup off`), directly validating the tuned `BLACK_VARIANT` defaults in [`drive_black.py`](../my-car-control-master/modular_driver/drive_black.py).

---

## 2. Quantitative Results Comparison

### 2.1 Simulation vs. Real RC Videos vs. Historical Live Car Runs

| Domain / Source | Representative Run | Mode | Duration / Frames | `% TRACK` (Armed) | Losses | Mean Latency / Throughput | Key Telemetry / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Closed-Loop Sim** (Benchmark) | `sim_white_lap` | `white` | 500 f (20.0 s @ 25 fps) | **100.0%** (100.0%) | 0 | `29.21 ms` (`34.2 aFPS`) | 73.23 m driven (`3.65 m/s`), 0 off-track, 5.38 avg chain |
| **Closed-Loop Sim** (Benchmark) | `sim_auto_lap` | `auto` | 500 f (20.0 s @ 25 fps) | **98.0%** (**100.0%**) | 0 | `30.39 ms` (`32.9 aFPS`) | Locked `WHITE on BLUISH` in 10 f (`0.40 s`), 71.64 m |
| **Closed-Loop Sim** (Benchmark) | `sim_black_mat` | `black` | 400 f (16.0 s @ 25 fps) | **100.0%** (100.0%) | 0 | **`18.00 ms`** (**`55.6 aFPS`**) | Dark dashes on bright mat, 47.62 m (`2.97 m/s`), 0 off-track |
| **Closed-Loop Sim** (Task 8 Triplet) | [`race_03_sim_black_mat`](../race-videos/race_03_sim_black_mat/) | `auto --dark-dashes` | 400 f (16.0 s @ 25 fps) | **97.5%** (**100.0%**) | 0 | `18.48 ms` | Locked `BLACK on WHITE` in 10 f, 46.5 m, exact triplet parity |
| **Real 2-Lap White-Dash** (Milestone) | [`race_04_real_mat_2laps`](../race-videos/race_04_real_mat_2laps/) | `auto` | 1,761 f (**58.70 s** @ 30 fps) | **2 live laps** (17.4% / 19.3%*) | — | `21.19 ms` | **Lap 1: 27 s, Lap 2: 31 s** (`White On Purplish`, `Gain 126`, `Boost 6`, `Speed +6`) |
| **Real Black-Dash Final** (Dual-View) | [`Race_05_final`](../race-videos/Race_05_final/) | `auto` | 1,794 f (**59.80 s** @ 30 fps) | **81% live HUD** | 37 | Live 25 fps | `Black On Light Grey`, `Boost 6`, `Speed +8..+12`, `Line inside`, `Backup off` + `Overhead_View.mp4` |
| **Real HUD Video** (Benchmark) | `real_mat_short` | `auto` | 116 f (4.64 s @ 25 fps) | 29.3% | 14 | `23.32 ms` | 1920×1056 HUD capture; exercises `SEEK/COAST/SEARCH/BACKUP` |
| **Real Non-Mat Stress** (Benchmark) | `real_mat_track_300` | `white` | 300 f (11.99 s @ 25.02 fps) | 0.0%* | 1 | `14.68 ms` (`68.1 aFPS`) | Open-loop failsafe stress test (`SEARCH/BACKUP/COAST`) |
| **Historical Live Car** (Best Sustained) | `logs/archive/mat_drive_20261225_015823.csv` | `modular` | 8,300 armed f (**339.9 s**) | **96.4%** | 41 | Live 25 fps | Mean throttle `147.67`, peak curvature `1.1655` |
| **Historical Live Car** (Runner-Up) | `logs/archive/mat_drive_20261225_030957.csv` | `modular` | 6,003 armed f (**247.8 s**) | **94.5%** | 38 | Live 25 fps | Mean throttle `149.22` |
| **Historical Live Car** (#3 Sustained) | `logs/archive/mat_drive_20261225_024820.csv` | `modular` | 7,658 armed f (**312.7 s**) | **93.9%** | 27 | Live 25 fps | Mean throttle `148.20`, peak curvature `0.9914` |

*\*Open-loop clips whose geometry or pre-baked HUD overlays prevent dash chaining, validating the controller's recovery FSM rather than lane-keeping accuracy.*

### 2.2 Parameter Sweep & Historical Fleet Audit Highlights

- **Automated 18-Trial Closed-Loop Parameter Sweep** ([`benchmark.py`](../my-car-control-master/tools/benchmark.py) `--sweep --sweep-target sim`):
  - **Best config** (`STEER_GAIN=157.5 [1.25×]`, `speed_shift=+8`, `line_mode=off`): scored **94.27 / 100** (**100.0% TRACK**, `0` losses, `1.0%` full-lock, `2.70` smoothness).
  - **Default gain config** (`STEER_GAIN=126.0 [1.00×]`, `speed_shift=+8`, `line_mode=off`): scored **93.66 / 100** (**100.0% TRACK**, `0` losses, `2.5%` full-lock, `3.10` smoothness).
  - **Worst config** (`STEER_GAIN=94.5 [0.75×]`, `speed_shift=+4`, `line_mode=inside`): collapsed to **52.62 / 100** (`49.0% TRACK`, `44.0%` full-lock), proving empirically why closed-loop simulation is indispensable for safe gain and racing-line optimization.
- **Historical Fleet Audit** ([`race-videos/historical_logs_audit.csv`](../race-videos/historical_logs_audit.csv)): Cataloged all **124** archived real-car `mat_drive_*.csv` runs in [`logs/archive/`](../logs/archive/) (`112` substantial driving runs $\ge 5\text{ s}$ armed, `7` short test runs, `5` disarmed scanning sessions), documenting the progression from early November 2026 prototypes (`12.0% TRACK` on `mat_drive_20261116_011050.csv`) to mature December 2026 live runs (**`86.3% – 96.4% TRACK`** over 3–5.6 minutes).

---

## 3. Key Engineering Strengths

1. **Unified Video-Driven Control Loop**: Live RTSP, Unity Hybrid MJPEG, headless Python FPV simulation, and offline `.mp4` replays execute the exact same `prepare_frame` $\rightarrow$ `GroundCamera` $\rightarrow$ `DashFinder` $\rightarrow$ `LapController` pipeline. Zero ground-truth cheating exists in simulation, and the 16-byte UDP actuation protocol (`CENTER=112`, `THROTTLE_STOP=128`, XOR checksum at `byte[14]`) is bit-identical across real hardware and Unity's `RCCarUdpReceiver`.
2. **Sim-to-Real Camera & Track Calibration**: Both Unity (`FPVCamera`: `H=0.44 m`, `FOV=76°`, `pitch=-5°`) and Python's headless `cv2.remap` renderer (`f = 0.36 W = 230.4 px`, horizon `0.556 H_img`) match `GroundCamera` (`FOCAL_FRACTION=0.36`, `HORIZON_FRACTION=0.57`, verified round-trip error `1.78e-15`) and `BuildPlayMatTrack.cs` verbatim (`2.80 m` road, `0.764 m` dash period = `1.74` camera heights vs. `NOMINAL_PERIOD=1.8`). `MatColorScanner` auto-locks both standard (`WHITE on BLUISH`) and inverted (`BLACK on WHITE`) mats in **10 frames (`0.40 s`)** without manual threshold retuning.
3. **Real-Time CPU-Only Latency & Safety Failsafes**: Every classical scenario runs faster than the `25 fps` (`40 ms`) camera cadence on CPU alone (**32.9 – 68.1 achievable FPS**), backed by `CAP_PROP_BUFFERSIZE=1` latest-frame capture, `SingleInstanceLock`, `0.50 s` `NO FRAME` stall detection, `0.35 s` `SafeSender` 20 Hz watchdog revert, and bounded `3×` reverse-turn `BACKUP` recovery.
4. **Standardized Task 8 Triplet Recording & 4-Layer Testing**: Native `--record-dir` support in `runner.py` and `sim_mat_env.py` — validated by `race_recorder.verify_race_triplet(..., strict=True)` and `test_race_pipeline.py --strict` — guarantees exact `original.mp4` / `overlay.mp4` / `commands.csv` synchronization for auditable post-race analysis.

---

## 4. Limitations & Observed Failure Modes

- **Open-Loop vs. Closed-Loop Divergence & Cropped/HUD Video Sensitivity**: As seen in `real_mat_short` (`1920×1056` HUD recording: `29.3% TRACK`, 14 losses), `race_04_real_mat_2laps` (`1920×1080` cockpit capture: `17.4%` open-loop re-run `TRACK`), and `real_mat_track_300` (`0.0% TRACK`), feeding HUD-annotated or non-flat-ground camera recordings breaks dash chaining during offline replay, and open-loop replay cannot steer back onto the track after a transient lighting shift. Raw uncropped FPV capture (`--record-dir` `original.mp4`) is mandatory.
- **Headless Simulation Simplifications**: The headless Python simulator uses flat-ground bicycle kinematics without tire slip, camera motion blur, or 3D lighting/shadow variation, which is why it complements — rather than replaces — the Unity 6 URP + 4-`WheelCollider` 3D simulator.
- **Mat-Specific Racing Line Tuning**: Closed-loop white-mat parameter sweeps showed that `line_mode="inside"` combined with low steering gain (`0.75×`) degrades tracking to `49.0%` by cutting too close to the painted inside curb, so `line_mode="off"` remains the safest default for `WHITE_VARIANT`. On the tighter black-dash white tabletop mat, however, live track practice (`Race_05_final`) demonstrated that `line_mode="inside"` paired with `19%` gain (`114.0`), `turn_boost=6`, `auto_speed [8..12]`, and `backup_enabled=False` delivers the best cornering and lap flow, and is now set as the `BLACK_VARIANT` default.

---

## 5. Future Work & Assignment Conclusion

### Recommended Next Steps
1. **Live Unity 6 Hybrid Bridge End-to-End Triplet Capture**: Run `run_unity_sim.py --mode auto --record-dir race-videos\race_unity_hybrid --max-frames 500` against the standalone Unity simulator (`run_simulation.bat` / `mini race car project sim.exe`) to archive a live 3D PhysX triplet directly alongside the existing recordings in [`race-videos/`](../race-videos/).
2. **Raw Uncropped Real-Car Race Capture**: Use `--record-dir` during live physical WiFi RC runs so future real-car sessions automatically archive raw uncropped `original.mp4` alongside `overlay.mp4` and `commands.csv`.
3. **Smart-Road Semantic Perception Extension**: Layer lightweight CPU object detection (traffic lights, pedestrians, lead vehicles) and multi-lane overtaking behavior on top of `modular_driver` to transition from closed-track racing to urban autonomous driving.

### Conclusion
The EX4 Autonomous WiFi RC Mini Car framework successfully bridges simulation and real-world deployment through a single, rigorously verified video-driven pipeline. By pairing deterministic flat-ground geometry and adaptive CIE Lab perception (`100.0%` armed tracking in closed-loop simulation, **2 consecutive autonomous laps in 58 s** on the real large white-dash play-mat — **Lap 1: 27 s, Lap 2: 31 s** — **~60 s continuous dual-angle verification** on the real black-dash mat in `Race_05_final`, and up to `96.4%` tracking over 5.6-minute live RC car runs) with two-layer simulation (Unity 6 Hybrid + Headless Python FPV), automated closed-loop parameter benchmarking, a 4-layer test suite, and strictly synchronized Task 8 race triplets, the project provides a clean, reproducible foundation for autonomous RC vehicle research.
