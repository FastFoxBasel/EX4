# Races Catalog & Historical Logs Audit (Task 8)

This document catalogs (1) the read-only audit of all **212 historical CSV logs** recorded prior to standardization, (2) the **standardized Task 8 race triplet specification**, (3) the **6 verified benchmark races** stored in [`races/`](../races/), and (4) the exact CLI commands to record and verify new races across real RC hardware, offline videos, the Headless Python FPV simulator, and the Unity 6 Hybrid Bridge.

---

## 1. Historical Logs Audit (`logs/` & `my-car-control-master/logs/`)

All 212 pre-existing CSV files across [`logs/`](../logs/) (67 CSVs + 1 MP4) and [`my-car-control-master/logs/`](../my-car-control-master/logs/) (145 CSVs) were audited non-destructively using [`my-car-control-master/tools/audit_logs.py`](../my-car-control-master/tools/audit_logs.py). No raw files were deleted or modified. The complete per-file table is saved in [`races/historical_logs_audit.csv`](../races/historical_logs_audit.csv).

### 1.1 Classification Summary (212 CSV Files)

| Category | Total | `logs/` | `my-car-control-master/logs/` | Description |
|---|---:|---:|---:|---|
| **`substantial_driving_run`** | **114** | 42 | 72 | Driver telemetry runs with $\ge 5.0\text{ s}$ armed driving |
| **`short_test_run`** | **6** | 2 | 4 | Driver telemetry runs with $0 < t_{\text{armed}} < 5.0\text{ s}$ |
| **`disarmed_scanning`** | **28** | 4 | 24 | Disarmed/scanning-only driver logs (4) + non-empty legacy vision logs (24) |
| **`empty_aborted`** | **64** | 19 | 45 | 0-byte aborted files (42) + header-only 0-row CSVs (22) |
| **Total** | **212** | **67** | **145** | **100% accounted for in `historical_logs_audit.csv`** |

### 1.2 Schema Breakdown

| Schema Type | Count | Notes |
|---|---:|---|
| `driver_telemetry` (`t,state,steering,throttle,...`) | 130 | Modular mat driver & smart driver (`behavior_state` on 19 files) |
| `empty_file` (0 bytes) | 42 | Aborted launches before first frame write |
| `legacy_path_advisory` (`timestamp,model,...`) | 31 | Early depth/advisory evaluation logs (18 header-only, 13 non-empty) |
| `legacy_depth_preview` (`timestamp,frame_sequence,...`) | 6 | Early depth preview risk logs (all 6 non-empty) |
| `legacy_visual_ttc` (`timestamp,frame_sequence,...`) | 3 | Early visual time-to-collision logs (all 3 non-empty) |

### 1.3 Best Historical Real-Car Driving Runs

Ranked by sustained armed duration and high `TRACK` stability from [`races/historical_logs_audit.csv`](../races/historical_logs_audit.csv):

| Rank | Historical Log File | Armed (s) | Armed Frames | `% TRACK` | Mean Throttle | Peak Curvature | Loss Transitions |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `logs/mat_drive_20261225_015823.csv` | 339.9 | 8,300 | **96.4%** | 147.67 | 1.16550 | 41 |
| 2 | `logs/mat_drive_20261225_030957.csv` | 247.8 | 6,003 | **94.5%** | 149.22 | 1.02550 | 38 |
| 3 | `logs/mat_drive_20261225_024820.csv` | 312.7 | 7,658 | **93.9%** | 148.20 | 0.99140 | 27 |
| 4 | `logs/mat_drive_20261223_135943.csv` | 234.2 | 5,579 | **90.7%** | 148.37 | 2.07030 | 42 |
| 5 | `logs/smart_drive_20261224_233453.csv` | 252.1 | 4,047 | **90.3%** | 136.28 | 1.04470 | 38 |
| 6 | `logs/mat_drive_20261225_022220.csv` | 189.7 | 4,623 | **90.1%** | 147.97 | 1.23130 | 29 |
| 7 | `my-car-control-master/logs/mat_drive_20261221_121406.csv` | 191.8 | 3,556 | **89.7%** | 149.61 | 0.76620 | 35 |
| 8 | `my-car-control-master/logs/mat_drive_20261221_120038.csv` | 223.1 | 4,834 | **86.3%** | 149.28 | 1.65110 | 45 |
| 9 | `my-car-control-master/logs/mat_drive_20261221_141051.csv` | 452.3 | 9,536 | **71.9%** | 145.62 | 1.41670 | 93 |
| 10 | `my-car-control-master/logs/mat_drive_20261117_180212.csv` | 355.0 | 8,271 | **68.3%** | 151.65 | 1.97460 | 73 |

> **Note on longest-duration low-track logs:** `my-car-control-master/logs/mat_drive_20261116_011050.csv` is the longest armed file (468.4 s, 11,649 frames), but achieved only 12.0% `TRACK` (early prototype tuning spent mostly in `SEARCH`/`SEEK`). The December 2026 runs in `logs/` (`90.1%–96.4% TRACK`) represent the mature controller performance.

### 1.4 Recommended Disposition for Historical Logs

- **Keep as reference archive:** Retain the top `substantial_driving_run` CSVs (especially the 2026-12-21 through 2026-12-25 runs with $>85\%$ `TRACK`) as historical real-car telemetry baselines.
- **Safe to archive/prune later (user choice):** The 64 `empty_aborted` CSVs (42 zero-byte + 22 header-only) and 28 `disarmed_scanning`/legacy vision CSVs contain no driving telemetry and can be archived or deleted once the user no longer needs them.
- **Re-run the audit anytime:**
  ```powershell
  my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\audit_logs.py
  ```

---

## 2. Standardized Race Triplet Format

Every standardized race directory under `races/<race_name>/` contains exactly three synchronized artifacts verified by [`race_recorder.verify_race_triplet()`](../my-car-control-master/tools/race_recorder.py):

| Artifact | Purpose | Synchronization & Integrity Contract |
|---|---|---|
| `original.mp4` | Exact raw unannotated camera frames | Exact source FPS and frame count $N$ |
| `overlay.mp4` | Exact control-loop annotated HUD/BEV/smart overlay | Exact same FPS ($\Delta\text{FPS} \le 0.25$) and exact frame count $N$ as `original.mp4` |
| `commands.csv` | Per-frame control commands & telemetry | Leading columns `time,frame,wheel,speed,...`; exactly $N$ rows with contiguous `frame` $0 \dots N-1$; non-decreasing `time`; integer `wheel` and `speed` bytes in `[0, 255]` (`CENTER=112`, `THROTTLE_STOP=128`) |

Additional columns after `time,frame,wheel,speed` preserve full driver diagnostics (`state,n_dashes,n_candidates,target_x,target_z,curvature,turn_ahead_deg,contrast,road_v,proc_ms,hug_offset`), plus simulator ground-truth pose (`sim_x,sim_y,sim_yaw_deg,sim_speed_mps`) in sim races and YOLO/behavior columns (`behavior_state,lane_offset_ch,n_objects,...`) in smart-driver races.

---

## 3. Standardized Races Catalog (All 6 Triplets Verified)

All 6 races below passed `race_recorder.verify_race_triplet(..., strict=True)` with **zero errors**, exact frame count parity (`original == overlay == csv`), and exact FPS parity.

### 3.1 Summary Metrics Table

| Race | Domain / Mode | Frames | FPS | Dur (s) | Orig Res | `% TRACK` (Overall / Armed) | Mean `proc_ms` | Wheel Mean `[Min..Max]` | Speed Mean `[Min..Max]` | Verified Triplet Links |
|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| **`race_01_sim_white_lap`** | Headless Sim (`white`) | 500 | 25.00 | 20.00 | 640×360 | **100.0% / 100.0%** | 33.74 | 106.4 `[16..208]` | 153.2 `[130..158]` | [orig](../races/race_01_sim_white_lap/original.mp4) · [overlay](../races/race_01_sim_white_lap/overlay.mp4) · [csv](../races/race_01_sim_white_lap/commands.csv) |
| **`race_02_sim_auto_lap`** | Headless Sim (`auto`) | 500 | 25.00 | 20.00 | 640×360 | **98.0% / 100.0%** | 34.14 | 107.5 `[16..208]` | 152.7 `[128..158]` | [orig](../races/race_02_sim_auto_lap/original.mp4) · [overlay](../races/race_02_sim_auto_lap/overlay.mp4) · [csv](../races/race_02_sim_auto_lap/commands.csv) |
| **`race_03_sim_black_mat`** | Headless Sim (`auto --dark-dashes`) | 400 | 25.00 | 16.00 | 640×360 | **97.5% / 100.0%** | 18.48 | 108.1 `[16..208]` | 148.0 `[128..152]` | [orig](../races/race_03_sim_black_mat/original.mp4) · [overlay](../races/race_03_sim_black_mat/overlay.mp4) · [csv](../races/race_03_sim_black_mat/commands.csv) |
| **`race_04_real_mat_short`** | Real RC Video (`auto`) | 116 | 25.00 | 4.64 | 1920×1056 | 0.0% / 0.0%* | 16.15 | 125.7 `[16..208]` | 122.9 `[92..132]` | [orig](../races/race_04_real_mat_short/original.mp4) · [overlay](../races/race_04_real_mat_short/overlay.mp4) · [csv](../races/race_04_real_mat_short/commands.csv) |
| **`race_05_real_mat_track`** | Real Track Video (`white`) | 500 | 25.02 | 19.98 | 1920×1080 | 0.0% / 0.0%* | 10.17 | 67.6 `[16..112]` | 127.5 `[104..130]` | [orig](../races/race_05_real_mat_track/original.mp4) · [overlay](../races/race_05_real_mat_track/overlay.mp4) · [csv](../races/race_05_real_mat_track/commands.csv) |
| **`race_06_real_smart_car`** | Real Smart-Road Video (`smart`) | 350 | 25.00 | 14.00 | 1280×720 | **97.1% / 100.0%** | 42.97 | 52.2 `[16..115]` | 151.6 `[128..158]` | [orig](../races/race_06_real_smart_car/original.mp4) · [overlay](../races/race_06_real_smart_car/overlay.mp4) · [csv](../races/race_06_real_smart_car/commands.csv) |

### 3.2 Per-Race Notes & State Breakdowns

1. **`race_01_sim_white_lap`** (5.53 MB orig / 15.21 MB overlay / 53.0 KB CSV): Closed-loop headless Play-Mat FPV run (`white` mode). `TRACK: 500`, 0 losses, 0 off-track events, **73.2 m** driven at **3.65 m/s** mean speed.
2. **`race_02_sim_auto_lap`** (5.49 MB orig / 15.08 MB overlay / 53.0 KB CSV): Closed-loop headless Play-Mat FPV run (`auto` mode). Auto-color scan locked `WHITE on BLUISH` in 10 frames (`SCANNING: 9`, `DISARMED: 1`), then held `TRACK: 490` (100.0% of armed frames), 0 losses, 0 off-track events, **71.6 m** driven at **3.57 m/s**.
3. **`race_03_sim_black_mat`** (1.94 MB orig / 6.84 MB overlay / 42.1 KB CSV): Closed-loop inverted-contrast dark-dash mat (`auto --dark-dashes`). Auto-color scan locked `BLACK on WHITE` in 10 frames (`SCANNING: 9`, `DISARMED: 1`), then held `TRACK: 390` (100.0% of armed frames), 0 losses, 0 off-track events, **46.5 m** driven at **2.90 m/s**.
4. **`race_04_real_mat_short`** (6.54 MB orig / 0.83 MB overlay / 8.3 KB CSV): Full 116-frame open-loop replay of `logs/mat_drive_20261225_195054.mp4` (`auto` mode). State breakdown: `SCANNING: 12`, `DISARMED: 1`, `SEEK: 4`, `COAST: 8`, `SEARCH: 45`, `BACKUP: 46`. *Because this is open-loop playback on a short clip whose lighting shifts right after the 12-frame scan lock, the car cannot physically steer back onto the dashes, so the recording cleanly exercises the `SEEK -> COAST -> SEARCH -> BACKUP` recovery FSM.*
5. **`race_05_real_mat_track`** (27.81 MB orig / 3.48 MB overlay / 35.7 KB CSV): First 500 frames (25.023 fps) of legacy wide-angle track video `my-car-control-master/video/20260629103348.mp4` (`white` mode). State breakdown: `SEARCH: 403`, `BACKUP: 69`, `COAST: 27`, `SEEK: 1`. *Open-loop stress test on non-mat camera geometry/lighting verifying exact non-integer FPS parity (`25.023 fps`) and real-time recovery behavior (`10.17 ms/frame`).*
6. **`race_06_real_smart_car`** (8.56 MB orig / 7.91 MB overlay / 41.0 KB CSV): First 350 frames of real smart-road footage `my-car-control-master/smart_driver/training/raw_videos/raw_car_20261221_153657.mp4` (`smart` mode with ONNX YOLO detection + `BehaviorController`). State breakdown: `SCANNING: 9`, `DISARMED: 1`, `TRACK: 340` (**100.0% armed `TRACK`** at `42.97 ms/frame` including object detection).

---

## 4. Exact CLI Commands to Record & Verify New Races

Run all commands from the workspace root (`EX5`) in Windows PowerShell 5.1:

### 4.1 Offline Video Replay Race (`race_recorder.py`)
```powershell
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py `
  --video "logs\mat_drive_20261225_195054.mp4" `
  --mode auto `
  --record-dir "races\race_custom_video" `
  --max-frames 500
```
Supported modes: `white`, `black`, `auto`, `auto_v2`, `smart`.

### 4.2 Closed-Loop Headless Play-Mat FPV Simulator (`sim_mat_env.py`)
```powershell
# Standard white-dash mat (auto mode)
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\sim_mat_env.py `
  --mode auto --frames 500 --fps 25.0 --record-dir "races\race_custom_sim_auto"

# Inverted dark-dash mat
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\sim_mat_env.py `
  --mode auto --dark-dashes --frames 400 --fps 25.0 --record-dir "races\race_custom_sim_dark"
```

### 4.3 Live Real RC Car Race (RTSP Camera + UDP Port 23458)
```powershell
# Modular Auto Driver (records live original.mp4, overlay.mp4, commands.csv)
Set-Location my-car-control-master
.\.venv\Scripts\python.exe -m modular_driver.drive_auto --record-dir "..\races\race_live_car_auto"

# Smart Driver (YOLO + BehaviorController)
.\.venv\Scripts\python.exe -m smart_driver.drive_smart --record-dir "..\races\race_live_car_smart"
```

### 4.4 Unity 6 Hybrid Bridge Live Race (`run_unity_sim.py`)
With the Unity 6 scene running in `PythonVideoBridge` mode (default, toggle with `M`):
```powershell
my-car-control-master\.venv\Scripts\python.exe "my-car-control-master\tools\run_unity_sim.py" `
  --mode auto --record-dir "races\race_unity_hybrid" --max-frames 500
```

### 4.5 Triplet Integrity Verification
```powershell
# Verify a single race directory
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tools\race_recorder.py --verify "races\race_01_sim_white_lap"

# Verify all races/ folders via the automated test suite
my-car-control-master\.venv\Scripts\python.exe my-car-control-master\tests\test_race_pipeline.py --check-races races
```
