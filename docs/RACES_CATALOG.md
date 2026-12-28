# Races Catalog & Historical Logs Audit (Task 8)

This document catalogs (1) the audit of all **124 archived real-car `mat_drive_*.csv` logs** in [`logs/archive/`](../logs/archive/), (2) the **standardized Task 8 race triplet specification**, (3) the **5 verified races and real-car milestone recordings** stored in [`race-videos/`](../race-videos/), and (4) the exact CLI commands to record and verify new races across real RC hardware, offline videos, the Headless Python FPV simulator, and the Unity 6 Hybrid Bridge.

---

## 1. Historical Logs Audit ([`logs/archive/`](../logs/archive/))

All archived real-car telemetry CSVs in [`logs/archive/`](../logs/archive/) (124 `mat_drive_*.csv` runs retained after pruning zero-byte aborted files and legacy non-driver logs during repository cleanup) were audited non-destructively using [`my-car-control-master/tools/audit_logs.py`](../my-car-control-master/tools/audit_logs.py). The complete per-file table is saved in [`race-videos/historical_logs_audit.csv`](../race-videos/historical_logs_audit.csv).

### 1.1 Classification Summary (124 Archived `mat_drive_*.csv` Files)

| Category | Count | Schema Type | Description |
|---|---:|---|---|
| **`substantial_driving_run`** | **112** | `driver_telemetry` | Real-car modular driver runs with $\ge 5.0\text{ s}$ armed driving |
| **`short_test_run`** | **7** | `driver_telemetry` | Short real-car test runs with $0 < t_{\text{armed}} < 5.0\text{ s}$ |
| **`disarmed_scanning`** | **5** | `driver_telemetry` | Disarmed / scanning-only telemetry sessions |
| **Total (`logs/archive/`)** | **124** | `driver_telemetry` | **100% audited in [`race-videos/historical_logs_audit.csv`](../race-videos/historical_logs_audit.csv)** |

### 1.2 Best Historical Real-Car Driving Runs ($\ge 180\text{ s}$ Armed)

Ranked by `% TRACK` across sustained ($\ge 3\text{ min}$) real-car runs from [`race-videos/historical_logs_audit.csv`](../race-videos/historical_logs_audit.csv):

| Rank | Historical Log File | Armed (s) | Armed Frames | `% TRACK` | Mean Throttle | Peak Curvature | Loss Transitions |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `logs/archive/mat_drive_20261225_015823.csv` | 339.9 | 8,300 | **96.4%** | 147.67 | 1.16550 | 41 |
| 2 | `logs/archive/mat_drive_20261225_030957.csv` | 247.8 | 6,003 | **94.5%** | 149.22 | 1.02550 | 38 |
| 3 | `logs/archive/mat_drive_20261225_024820.csv` | 312.7 | 7,658 | **93.9%** | 148.20 | 0.99140 | 27 |
| 4 | `logs/archive/mat_drive_20261223_135943.csv` | 234.2 | 5,579 | **90.7%** | 148.37 | 2.07030 | 42 |
| 5 | `logs/archive/mat_drive_20261225_022220.csv` | 189.7 | 4,623 | **90.1%** | 147.97 | 1.23130 | 29 |
| 6 | `logs/archive/mat_drive_20261221_121406.csv` | 191.8 | 3,556 | **89.7%** | 149.61 | 0.76620 | 35 |
| 7 | `logs/archive/mat_drive_20261213_162749.csv` | 183.6 | 4,566 | **89.6%** | 148.34 | 0.77020 | 28 |
| 8 | `logs/archive/mat_drive_20261221_120038.csv` | 223.1 | 4,834 | **86.3%** | 149.28 | 1.65110 | 45 |
| 9 | `logs/archive/mat_drive_20261225_203750.csv` | 394.7 | 8,538 | **82.3%** | 150.55 | 1.82920 | 94 |
| 10 | `logs/archive/mat_drive_20261130_183137.csv` | 219.0 | 5,458 | **80.2%** | 147.81 | 0.72280 | 53 |

> **Note on progression:** Early November 2026 prototype logs (e.g., `logs/archive/mat_drive_20261116_011050.csv`, 468.4 s armed) achieved only 12.0% `TRACK`, whereas mature December 2026 runs in `logs/archive/` sustain **86.3%–96.4% `TRACK`** over 3–5.6 minutes of continuous live driving.

- **Re-run the audit anytime:**
  ```powershell
  my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\audit_logs.py
  ```

---

## 2. Standardized Race Triplet Format

Every standardized race directory under `race-videos/<race_name>/` contains three synchronized artifacts verified by [`race_recorder.verify_race_triplet()`](../my-car-control-master/tools/race_recorder.py):

| Artifact | Purpose | Synchronization & Integrity Contract |
|---|---|---|
| `original.mp4` | Exact raw unannotated camera frames | Exact source FPS and frame count $N$ |
| `overlay.mp4` | Exact control-loop annotated HUD/BEV overlay | Exact same FPS ($\Delta\text{FPS} \le 0.25$) and exact frame count $N$ as `original.mp4` |
| `commands.csv` | Per-frame control commands & telemetry | Leading columns `time,frame,wheel,speed,...`; exactly $N$ rows with contiguous `frame` $0 \dots N-1$; non-decreasing `time`; integer `wheel` and `speed` bytes in `[0, 255]` (`CENTER=112`, `THROTTLE_STOP=128`) |

Additional columns after `time,frame,wheel,speed` preserve full driver diagnostics (`state,n_dashes,n_candidates,target_x,target_z,curvature,turn_ahead_deg,contrast,road_v,proc_ms,hug_offset`), plus simulator ground-truth pose (`sim_x,sim_y,sim_yaw_deg,sim_speed_mps`) in simulation races.

---

## 3. Races & Real-Car Milestone Catalog

The three closed-loop simulation triplets (`race_01`–`race_03`) retain full 3-file triplet parity (`original.mp4` + `overlay.mp4` + `commands.csv`). Real-car milestones are archived as a consolidated cockpit capture (`race_04_real_mat_2laps`: `original-with-overlay.mp4` + `commands.csv`) and dual-angle final verification footage (`Race_05_final`: `Overhead_View.mp4` + `Overlay_view.mp4`).

### 3.1 Summary Metrics Table

| Race | Domain / Mode | Frames | FPS | Dur (s) | Res | `% TRACK` (Overall / Armed) | Mean `proc_ms` | Wheel Mean `[Min..Max]` | Speed Mean `[Min..Max]` | Artifact Links |
|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| **`race_01_sim_white_lap`** | Headless Sim (`white`) | 500 | 25.00 | 20.00 | 640×360 | **100.0% / 100.0%** | 33.74 | 106.4 `[16..208]` | 153.2 `[130..158]` | [orig](../race-videos/race_01_sim_white_lap/original.mp4) · [overlay](../race-videos/race_01_sim_white_lap/overlay.mp4) · [csv](../race-videos/race_01_sim_white_lap/commands.csv) |
| **`race_02_sim_auto_lap`** | Headless Sim (`auto`) | 500 | 25.00 | 20.00 | 640×360 | **98.0% / 100.0%** | 34.14 | 107.5 `[16..208]` | 152.7 `[128..158]` | [orig](../race-videos/race_02_sim_auto_lap/original.mp4) · [overlay](../race-videos/race_02_sim_auto_lap/overlay.mp4) · [csv](../race-videos/race_02_sim_auto_lap/commands.csv) |
| **`race_03_sim_black_mat`** | Headless Sim (`auto --dark-dashes`) | 400 | 25.00 | 16.00 | 640×360 | **97.5% / 100.0%** | 18.48 | 108.1 `[16..208]` | 148.0 `[128..152]` | [orig](../race-videos/race_03_sim_black_mat/original.mp4) · [overlay](../race-videos/race_03_sim_black_mat/overlay.mp4) · [csv](../race-videos/race_03_sim_black_mat/commands.csv) |
| **`race_04_real_mat_2laps`** | Real RC 2-Lap White-Dash Milestone (`auto` cockpit) | 1,761 | 30.00 | 58.70 | 1920×1080 | **2 live laps** (17.4% / 19.3%*) | 21.19 | 83.4 `[16..208]` | 136.9 `[92..156]` | [video](../race-videos/race_04_real_mat_2laps/original-with-overlay.mp4) · [csv](../race-videos/race_04_real_mat_2laps/commands.csv) |
| **`Race_05_final`** | Real RC Black-Dash Final Verification (`auto` dual-view) | 1,794 / 1,723 | 30.00 | 59.80 / 57.42 | 1280×720 / 848×478 | **81% live HUD** (`25 fps`) | ~6–29 | Auto (`inside`) | AutoSpd `+8..+12` | [overhead](../race-videos/Race_05_final/Overhead_View.mp4) · [overlay](../race-videos/Race_05_final/Overlay_view.mp4) |

### 3.2 Per-Race Notes & State Breakdowns

1. **`race_01_sim_white_lap`** (5.53 MB orig / 15.21 MB overlay / 53.0 KB CSV): Closed-loop headless Play-Mat FPV run (`white` mode). `TRACK: 500`, 0 losses, 0 off-track events, **73.2 m** driven at **3.65 m/s** mean speed.
2. **`race_02_sim_auto_lap`** (5.49 MB orig / 15.08 MB overlay / 53.0 KB CSV): Closed-loop headless Play-Mat FPV run (`auto` mode). Auto-color scan locked `WHITE on BLUISH` in 10 frames (`SCANNING: 9`, `DISARMED: 1`), then held `TRACK: 490` (100.0% of armed frames), 0 losses, 0 off-track events, **71.6 m** driven at **3.57 m/s**.
3. **`race_03_sim_black_mat`** (1.94 MB orig / 6.84 MB overlay / 42.1 KB CSV): Closed-loop inverted-contrast dark-dash mat (`auto --dark-dashes`). Auto-color scan locked `BLACK on WHITE` in 10 frames (`SCANNING: 9`, `DISARMED: 1`), then held `TRACK: 390` (100.0% of armed frames), 0 losses, 0 off-track events, **46.5 m** driven at **2.90 m/s**.
4. **`race_04_real_mat_2laps`** (63.10 MB consolidated `original-with-overlay.mp4` / 0.13 MB CSV): **Real-car white-dash milestone** — full 1,761-frame (`58.70 s` @ `30.00 fps`) recording capturing **2 consecutive autonomous laps on the real large play-mat** (**Lap 1: 27 s**, **Lap 2: 31 s**, **Total: 58 s**) running live `Mat lap drive (auto-color)` locked to `White On Purplish` (`Gain 126 [21%]`, `Boost 6`, `Speed +6`, `Backup 3x`, `Steady On`). Re-run state breakdown in `commands.csv` (`race_recorder.py --mode auto`): `SCANNING: 177`, `DISARMED: 1`, `TRACK: 306`, `SEEK: 275`, `SEARCH: 587`, `BACKUP: 415` (`17.4%` overall / `19.3%` armed `TRACK`, `21.19 ms/frame`). *Because the source is a cockpit/HUD screen capture rather than raw uncropped FPV frames, its redundant `overlay.mp4` was consolidated into `original-with-overlay.mp4`; the underlying live run itself completed both laps autonomously.*
5. **`Race_05_final`** (10.19 MB `Overhead_View.mp4` / 61.73 MB compressed `Overlay_view.mp4`): **Final real-car black-dash verification** on the physical white tabletop mat with black centre dashes and solid black lane borders. Captures ~60 s of continuous autonomous driving running `Mat lap drive (auto-color)` locked to `Black On Light Grey` (`Track 81%`, `Losses 37`, `25 fps`, `Gain 17%`, `Boost 6`, `Speed +8..+12`, `AutoSpd On`, `Line inside`, `Backup off`, `Steady Auto`) paired with a synchronized top-down overhead video (`Overhead_View.mp4`, `848×478`, `57.42 s` @ `30.01 fps`). These tuned settings directly informed the updated `BLACK_VARIANT` defaults in [`drive_black.py`](../my-car-control-master/modular_driver/drive_black.py).

---

## 4. Exact CLI Commands to Record & Verify New Races

Run all commands from the workspace root (`EX4`) in Windows PowerShell 5.1:

### 4.1 Offline Video Replay Race (`race_recorder.py`)
```powershell
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py `
  --video "race-videos\race_01_sim_white_lap\original.mp4" `
  --mode auto `
  --record-dir "race-videos\race_custom_video" `
  --max-frames 500
```
Supported modes: `white`, `black`, `auto`.

### 4.2 Closed-Loop Headless Play-Mat FPV Simulator (`sim_mat_env.py`)
```powershell
# Standard white-dash mat (auto mode)
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\sim_mat_env.py `
  --mode auto --frames 500 --fps 25.0 --record-dir "race-videos\race_custom_sim_auto"

# Inverted dark-dash mat
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\sim_mat_env.py `
  --mode auto --dark-dashes --frames 400 --fps 25.0 --record-dir "race-videos\race_custom_sim_dark"
```

### 4.3 Live Real RC Car Race (RTSP Camera + UDP Port 23458)
```powershell
# Modular Auto Driver (records live original.mp4, overlay.mp4, commands.csv)
Set-Location my-car-control-master
.\.venv\Scripts\python.exe -m modular_driver.drive_auto --record-dir "..\race-videos\race_live_car_auto"
```

### 4.4 Unity 6 Hybrid Bridge Live Race (`run_unity_sim.py`)
With the Unity 6 scene (or standalone `mini race car project sim.exe` via `run_simulation.bat`) running in `PythonVideoBridge` mode (default, toggle with `M`):
```powershell
my-car-control-master\.venv\Scripts\python.exe "my-car-control-master\tools\run_unity_sim.py" `
  --mode auto --record-dir "race-videos\race_unity_hybrid" --max-frames 500
```

### 4.5 Triplet Integrity Verification
```powershell
# Verify a single race directory
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py --verify "race-videos\race_01_sim_white_lap"

# Verify race triplet folders under race-videos/ via the automated test suite
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tests\test_race_pipeline.py --strict --check-races race-videos\race_01_sim_white_lap
```
