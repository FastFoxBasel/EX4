RC Car Unity Simulation — Project Handoff Summary
1. Current State of the Unity Project
Project Path: C:\Users\admin\Documents\Assingments\EX4\the simulation\mini race car project sim
Unity Version / Pipeline: Unity 6000.7.1f1, URP 17.7.0, New Input System (com.unity.inputsystem 6.7.0, activeInputHandler: 1).
Active Scene: Assets/Scenes/simScene.unity
Race Track (EasyRoads3D v3 Free):
Built and saved in simScene.unity via Road Network (ERModularBase) → Road Objects/PlayMatTrack (ERModularRoad, 60 uniform arc-length ERMarkerExt markers, closedTrack = true, 472 verts, 470 tris).
Route matches the printed play mat reference photo at Assets/pic route/WhatsApp Image 2026-12-23 at 09.56.57.jpeg (CCW loop with top chicane, upper-left parking drop, 3 inner hairpins, diagonal return leg, and right main straightaway).
Dimensions: Mat 20.0 m × 29.232 m (H/W = 1.4616), Road Width 2.80 m, Lap Length ~100.13 m, faceDistance = 0.40 m, uvTiling = 0.611f (4 white dashes per tile → 0.764 m period, period/roadWidth = 0.273, matching config.py's 1.8 / 6.6 = 0.273), Road top at Y = 0.015 m.
Custom Track Textures & URP Materials:
Assets/Track/Textures/PlayMatRoad.png (1024×1024, dark slate-navy asphalt, white dashed centerline, white edge lines, red/white racing curbs) → Assets/Track/Materials/PlayMatRoad.mat (EasyRoads3D/ER Road URP shader).
Assets/Track/Textures/PlayMatBase.png (1400×2048) → Assets/Track/Materials/PlayMatBase.mat.
Assets/Track/Textures/PlayMatStartFinish.png (512×256) → Assets/Track/Materials/PlayMatStartFinish.mat.
Assets/Track/Materials/PlayMatFloor.mat.
RC Car 3D Model & Prefab (BlackBroncoRC):
Built from Assets/pic route/Pic Rc Car/RCCarPic.png (4-door Bronco 4x4), recolored from orange to glossy jet-black (with contrasting off-white hardtop roof RoofWhite.mat), and with the roof camera completely removed.
Models: Assets/RCCar/Models/BlackBroncoBody.obj (2,666 verts, 4,880 tris, real wheel-well cutouts) + Assets/RCCar/Models/BlackBroncoWheel.obj (1,314 verts, 2,360 tris, knobby off-road tire + 6-spoke silver rim, outer face on -X_obj so Unity's X-flip places rims outward).
URP Materials: Assets/RCCar/Materials/ (BodyBlack, RoofWhite, GlassDark, TrimMatteBlack, ChromeSilver, HeadlightGlow, TaillightRed, TireRubber, RimSilver).
Prefab: Assets/RCCar/Prefabs/BlackBroncoRC.prefab with Body, 4 axle-centered independent wheel pivots (Wheels/Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR), BodyCollider, and child FPVCamera (added and tagged MainCamera in simScene.unity).
2. Environment Objects Added

No 3D buildings were added. The environment is a flat printed play-mat setup (PlayMatTrackEnvironment) on a neutral room floor:

PlayMatSurface (20.0 m × 29.232 m quad at Y = 0) with painted 2D play-mat landmarks aligned to the road: top green bushes, upper-left concrete parking bay (P, 5 yellow stalls, zebra hatch), left blue pond with shoreline/trees, yellow-black barrier strips, 4-tire sand island, right sand infield with trees/boulders, lower green 4-tire wedge, bottom-left green peninsula, top-right North arrow/timer, and bottom-left RC emblem.
PlayMatCollider (BoxCollider beneath the mat).
StartFinishLine (non-colliding checkered quad at (7.16, 0.022, -2.777)).
RoomFloor (60 m × 60 m beige floor at Y = -0.02).
CarSpawnPoint (behind Start/Finish on the right straightaway, facing +Z).
3. Important Decisions & Technical Changes Made
EasyRoads3D Free API Limitation: ERRoadNetwork / ERRoad are no-op warning stubs in EasyRoads3D Free, so BuildPlayMatTrack.cs builds native, editable EasyRoads3D roads directly via ERModularBase + ERModularRoad + ERMarkerExt + OCQCCOOCOQ(false, false, true) and hides the white edit-mode surfaceMesh.
Live Python-in-the-Loop Architecture (zero edits to Assets/DrivepythoonCode/modular_driver/):
Unity streams FPVCamera (640×360 @ 30 fps) over loopback HTTP MJPEG (http://127.0.0.1:23459/stream.mjpg), which OpenCV 5.0.0 reads natively.
Unity listens on UDP 127.0.0.1:23458 for the exact 16-byte hardware protocol (0xCA 0x47 0xD5 ... 0x99, XOR checksum bytes[9^10^11] == byte[14], trimmed steering center 0x70 = 112, stop throttle 0x80 = 128, 0.40s heartbeat failsafe).
Camera & Physics Calibration:
BlackBroncoRC scaled to 0.76 so roof-mounted FPVCamera (localPos = (0, 0.58, 0.14), FOV = 76°, pitch = -5°, near = 0.05) sits at world height 0.44 m above the road—matching config.py (FOCAL_FRACTION = 0.36, HORIZON_FRACTION ≈ 0.57, ROAD_HALF_WIDTH = 3.3 ch, NOMINAL_PERIOD = 1.8 ch) within ~3%.
Ackermann bicycle physics calibrated to map_memory.py (speedPerTick = 0.15 m/s, maxSteerAngleDeg = 32°, wheelbase ≈ 0.58 m, reverse flips yaw for 3-point turns), New Input System (Keyboard.current), and runInBackground = true so Unity keeps running when the OpenCV window is focused.
Verified offline via Roslyn C# compile check (EXIT CODE: 0) and synthetic FPV perception test (WhiteDashFinder & MatColorScanner/AdaptiveDashFinder both chained 3 dashes and output TRACK).
4. What Still Needs to Be Done Next
Run the Setup Tool in Unity: Because Unity Editor was open (Temp\UnityLockfile locked), switch to Unity and click Tools → RC Simulation → Setup Python RC Car Simulation (if it didn't auto-run on focus) and save simScene.unity.
Test Live Closed-Loop Driving: Press Play in Unity, click Run White (or Run Auto / Run Smart) on the top-left HUD, click the OpenCV window, and press A to arm.
Tune & Polish Based on Live Lap Testing:
Verify dash detection, horizon tracking, and cornering on the tight hairpins (e.g., tune speedPerTick, maxSteerAngleDeg, FPVCamera pitch/height, or EasyRoads3D hairpin marker 30 if any inner-curb pinch or turn-radius mismatch appears).
Optionally add lap timing / checkpoint telemetry, obstacles/traffic lights/pedestrians for drive_smart.py, or swap/upgrade physics if needed.
5. Key File Paths & Settings
Unity Scene: Assets/Scenes/simScene.unity
Editor Tools (Assets/Editor/):
BuildPlayMatTrack.cs (Tools → RC Simulation → Build Play Mat Track)
BuildRCCarPrefab.cs (Tools → RC Simulation → Create Black RC Car Model)
SetupRCCarSimulation.cs (Tools → RC Simulation → Setup Python RC Car Simulation)
Runtime Scripts (Assets/RCCar/Scripts/):
FpvCameraMjpegStreamer.cs (HTTP MJPEG server, port 23459, 640×360 @ 30 fps)
RCCarUdpReceiver.cs (16-byte UDP receiver, port 23458, 0.40s timeout)
RCCarSimController.cs (Ackermann physics, 4-wheel steer/spin, WASD/Tab/R controls, OnGUI HUD + Python launcher)
Python Driver & Launcher:
Original unmodified driver: Assets/DrivepythoonCode/modular_driver/ (drive_white.py, drive_auto.py, drive_auto_v2.py, drive_smart.py, beginner_car_control.py, config.py, controller.py, runner.py)
Unity bridge launcher: Assets/DrivepythoonCode/run_unity_sim.py (--mode white|auto|auto_v2|smart|manual, --host 127.0.0.1, --udp-port 23458, --stream-url http://127.0.0.1:23459/stream.mjpg)
Python Environment: C:\Users\admin\AppData\Local\Python\pythoncore-3.15-64\python.exe (OpenCV 5.0.0, NumPy 2.5.4).
A holiday reset, on us
Your Gemini usage limits have been reset!


---

## Session 2 — Video Quality, Hidden Console & Standalone Build Support

### Changes Made (zero edits inside `modular_driver/`)
1. **Hi-Res Python View (`Assets/DrivepythoonCode/run_unity_sim.py`)**:
   - Added `install_hires_view(enabled)` wrapping `runner.prepare_frame` and `runner.draw_view` (for `white`, `auto`, and `auto_v2`) so the OpenCV window displays the full-resolution camera frame behind overlays while perception continues running on the original 424-px working band.
   - Added `--lowres-view` launcher flag to revert to the original cropped 424-px work band if desired.
   - Skips `wait_for_stream` when `--video` is passed for offline testing.
2. **Supersampled Async MJPEG Streamer (`Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs`)**:
   - Upgraded defaults to `1280×720`, `jpegQuality = 92`, `supersample = 2` (2× offscreen render downsampled via `Graphics.Blit` for 4× SSAA), `useAsyncReadback = true`, `forceAnisotropicFiltering = true`, and added a `flipVertical` safety toggle (default `false`).
   - Moved JPEG encoding off the main thread onto a background encoder thread using thread-safe `ImageConversion.EncodeArrayToJPG`.
   - Updated `Assets/Scenes/simScene.unity` (`FpvCameraMjpegStreamer` block: `1280×720`, `jpegQuality: 92`) and `Assets/Editor/SetupRCCarSimulation.cs`.
3. **Hidden Python Console & Build-Safe Launcher (`Assets/RCCar/Scripts/RCCarSimController.cs`)**:
   - Added `hidePythonConsole = true`: runs Python with `UseShellExecute = false`, `CreateNoWindow = true`, UTF-8 redirected stdout/stderr piped to Unity Console / `Player.log` prefixed with `[Python]`, and `-u` unbuffered output.
   - Resolves script root from `Application.dataPath` (Editor) or `Application.streamingAssetsPath` (standalone build), uses `Application.persistentDataPath/PythonDriver` as working directory in builds, and resolves Python in order: rooted `pythonExecutable` → bundled `DrivepythoonCode/python/python.exe` → `PATH` (`python.exe` / `py.exe`, skipping `WindowsApps` Store stubs) → fallback `pythonExecutable`.
   - HUD now displays stream resolution (`FPV Stream: 1280x720 ... fps`).
4. **Loopback UDP Bind (`Assets/RCCar/Scripts/RCCarUdpReceiver.cs`)**:
   - Added `loopbackOnly = true` to bind `127.0.0.1:23458` instead of `0.0.0.0`, preventing Windows Firewall prompts in standalone builds.
5. **Post-Build Copy (`Assets/Editor/PythonDriverBuildCopier.cs`)**:
   - `IPostprocessBuildWithReport` automatically copies `Assets/DrivepythoonCode` → `<Game>_Data/StreamingAssets/DrivepythoonCode` on Windows / Windows64 builds, skipping `*.meta`, `*.pyc`, `__pycache__`, `graphify-out`, `logs`, `.git`, and `.vscode`.

### Build Workflow
- Build for Windows (`File → Build Profiles / Build Settings`). `PythonDriverBuildCopier` copies the Python driver automatically.
- On the target PC, either install Python with `opencv-python` + `numpy` on `PATH`, or drop an embedded Python environment at `<Game>_Data/StreamingAssets/DrivepythoonCode/python/python.exe`.
- Python logs appear in the Unity Console (Editor) or `Player.log` (build) with `[Python]` prefixes.

### Key Toggles
- `FpvCameraMjpegStreamer.supersample` (`1` or `2`), `flipVertical` (`false` default), `useAsyncReadback` (`true` default), `streamWidth`/`streamHeight` (`1280×720` default).
- `RCCarSimController.hidePythonConsole` (`true` default).
- `RCCarUdpReceiver.loopbackOnly` (`true` default).
- `run_unity_sim.py --lowres-view` (optional flag to restore the cropped 424-px work band).

### Verification
- `python -m py_compile run_unity_sim.py`: passed.
- Offline synthetic 1280×720 test (`--mode white --video ... --no-window`): both hi-res (`848×880`, full sky + sharp dashes) and `--lowres-view` (`848×588`, cropped band) exited `0` with `100.0% TRACK`, `4.00/4.00` dashes chained, and aligned overlays.
- Roslyn C# compile check against Unity 6000.7.1f1 assemblies: runtime (`RT_EXIT=0`) and editor (`ED_EXIT=0`) compiled with 0 errors.


---

## Session 3 — Fix Car Not Moving (Spawn Position, Anti-Aliased Downsample, FPS & HUD Status)

### Root Cause
1. In the 5:12 PM recording (`logs/mat_drive_20261225_171244.mp4`), the car spawned directly behind the checkered `StartFinishLine` with only 1 unobstructed dash visible ahead. The `1280×720` frame passed through `prepare_frame`'s direct `3×` `INTER_LINEAR` shrink aliased the small dashes beyond the checkered line, leaving `Run Auto` stuck on `Scan 0/10` (`Dashes 0/1`) and refusing to arm on `A`. With the console hidden, the `"Still scanning..."` message wasn't visible.
2. `supersample = 2` (`2560×1440` offscreen render) dropped the stream to ~14 fps on the updated 3D scene.
3. While the OpenCV window has keyboard focus, `WASD`/Arrows go to Python rather than Unity.

### Changes Made (zero edits inside `modular_driver/`)
1. **Anti-aliased perception pre-downsample (`Assets/DrivepythoonCode/run_unity_sim.py`)**:
   - `install_hires_view` now always downsamples frames wider than 640 px to 640 px wide using `cv2.INTER_AREA` before `runner.prepare_frame`, preserving crisp distant dashes for detection while still passing the original full-resolution `1280×720` frame as `full_frame` to `draw_view` (unless `--lowres-view` is set).
2. **Spawn moved past `StartFinishLine` (`Assets/Scenes/simScene.unity`, `Assets/Editor/BuildPlayMatTrack.cs`)**:
   - Moved `CarSpawnPoint` to `(7.12, 0.035, -1.65)` and `BlackBroncoRC` to `(7.12, 0.015, -1.65)` (`UvToWorld(0.856f, 0.5565f, ...)`), giving 4–5 clean unobstructed white dashes ahead on frame 1.
3. **Smooth streaming FPS (`Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs`, `Assets/Editor/SetupRCCarSimulation.cs`, `Assets/Scenes/simScene.unity`)**:
   - Lowered default `supersample` from `2` to `1` (`1280×720` native) and `jpegQuality` from `92` to `90`.
4. **Clearer HUD & UDP diagnostics (`Assets/RCCar/Scripts/RCCarSimController.cs`, `Assets/RCCar/Scripts/RCCarUdpReceiver.cs`)**:
   - HUD now distinguishes `MANUAL DRIVE (WASD / Arrows)`, `PYTHON DRIVING`, `PYTHON IDLE - Press A in Python`, and `WAITING FOR PYTHON`, displays the latest `[Python]` stdout/stderr line (`Py: ...`), and notes which window needs focus.
   - `StopPythonDriver()` now always calls `Dispose()` even if the process already exited.
   - `RCCarUdpReceiver` logs the first valid drive packet once on connect.

### Verification
- `python -m py_compile run_unity_sim.py`: passed.
- Offline synthetic `1280×720` runs: `--mode white` (`100.0% TRACK`, 0 losses) and `--mode auto` (locked `WHITE on DARK GREY` at frame 10, transitioned `SCANNING → DISARMED → TRACK`, throttle ramped `130 → 148`, 0 losses) both exited `0`; `fix_auto.jpg` confirmed crisp full-res video and aligned overlays.
- Roslyn C# compile check against Unity 6000.7.1f1: `RT_EXIT=0`, `ED_EXIT=0` (including `BuildPlayMatTrack.cs`).


---

## Session 4 — Fix Circling & Left-Right Oscillation

### Root Causes (from `car goes in circ.mp4`)
1. **Self-chasing in circles**: The `ChromeSilver` right hood/fender rail was visible in the bottom-right corner of `FPVCamera` (`z = 0.14`) and got falsely detected as a white dash (`Dashes 1/1`), causing full-lock right circling whenever the road line was lost.
2. **Speed/yaw overshoot + stream latency**: At `speedPerTick = 0.15` and `maxSteerAngleDeg = 32°`, the car ran at `3.0–3.6 m/s` with ~`3.89 rad/s` yaw rate (nearly 2× `config.py`'s `MAP_MEMORY_YAW_RATE = 2.0 rad/s`), while `1280×720` streaming with `_nextCaptureTime` jitter pacing and 2 queued GPU readbacks ran at `11.5–14.9 fps`.

### Changes Made (zero edits inside `modular_driver/`)
1. **Camera cleared of car body (`Assets/Scenes/simScene.unity`, `Assets/Editor/SetupRCCarSimulation.cs`)**:
   - Moved `FPVCamera` forward from `localPos (0, 0.58, 0.14)` to `(0, 0.58, 0.28)` (world height `0.44 m`, pitch `-5°`, FOV `76°` unchanged). Verified against `BlackBroncoBody.obj` that `0` body/chrome/headlight vertices enter the frustum at `z >= 0.25`.
2. **Physics calibrated to `config.py` (`Assets/RCCar/Scripts/RCCarSimController.cs`, `Assets/Editor/SetupRCCarSimulation.cs`, `Assets/Scenes/simScene.unity`)**:
   - `speedPerTick: 0.15 → 0.09`, `maxForwardSpeed: 5.5 → 3.5`, `maxReverseSpeed: 2.8 → 2.0`, `maxSteerAngleDeg: 32 → 28`, `steerServoSpeedDegPerSec: 260 → 220`.
3. **Low-latency 960×540 streaming (`Assets/RCCar/Scripts/FpvCameraMjpegStreamer.cs`, `Assets/Editor/SetupRCCarSimulation.cs`, `Assets/Scenes/simScene.unity`)**:
   - Defaults set to `960×540`, `jpegQuality = 88`.
   - Capped in-flight async GPU readbacks to `1` (`>= 1`).
   - Replaced `_nextCaptureTime` with `_lastCaptureTime` and `interval * 0.85f` tolerance to prevent frame-rate halving on slight jitter.

### Verification
- Roslyn C# compile check against Unity 6000.7.1f1: `RT_EXIT=0`, `ED_EXIT=0`.
- Offline `960×540` test (`--mode auto --video synth_540.mp4 --no-window`): exited `0`, locked `WHITE on DARK GREY`, `100.0%` armed in `TRACK`, `0` losses, `avg chain 4.00 / avg dashes 4.00`, `proc avg 12.9 ms` (`848×880` output).
- Confirmed updated `simScene.unity` values at lines `29853`, `37921–37928`, `37949–37952`.


================================================================================

## Conversation Handoff — 2026-12-25 (End-of-Session Summary & Next Goal)

### Summary of This Conversation (Details in Sessions 2–4 Above)
- **Python FPV Display Quality:** Updated `Assets/DrivepythoonCode/run_unity_sim.py` to display the full-resolution camera frame behind overlays (with `--lowres-view` fallback) and pre-downsample frames wider than 640 px with `cv2.INTER_AREA` before `prepare_frame`. Zero edits were made inside `Assets/DrivepythoonCode/modular_driver/`.
- **Hidden Console & Standalone Build Support:** Updated `RCCarSimController.cs` to hide the Python command prompt (`hidePythonConsole = true`), pipe UTF-8 stdout/stderr to Unity Console / `Player.log` (`[Python] ...`) and show the latest line on the HUD (`Py: ...`), and resolve scripts from `StreamingAssets/DrivepythoonCode` in builds. Added `PythonDriverBuildCopier.cs` (post-build copy for Windows/Windows64) and `loopbackOnly = true` in `RCCarUdpReceiver.cs`.
- **Spawn & Camera Fixes:** Moved `CarSpawnPoint` and `BlackBroncoRC` just past the checkered `StartFinishLine` to `(7.12, y, -1.65)` so `Run Auto` (`drive_auto.py`) locks cleanly instead of stalling on `Scan 0/10`. Moved `FPVCamera` forward (`localPos z: 0.14 → 0.28`) to remove the car's `ChromeSilver` hood/fender rails from view (eliminating false dash detections and endless right-lock circling).
- **Physics & Streaming Calibration:** Calibrated `RCCarSimController` (`speedPerTick = 0.09`, `maxForwardSpeed = 3.5`, `maxReverseSpeed = 2.0`, `maxSteerAngleDeg = 28°`, `steerServoSpeed = 220°/s`) to match `config.py`'s `MAP_MEMORY_YAW_RATE = 2.0 rad/s`. Set `FpvCameraMjpegStreamer` to `960×540`, `jpegQuality = 88`, `supersample = 1`, 1-deep async GPU readback, and `_lastCaptureTime` pacing to eliminate latency and frame-rate halving.
- **Current Scene & Codebase Check:** Confirmed `Assets/Scenes/simScene.unity` now contains the user's 3D city buildings/streetlamps (`Demonstration`, `Global Volume`, etc. — preserve these when editing the scene). Confirmed `Assets/DrivepythoonCode/modular_driver/` is the newest copy (newer than `my-car-control-master/modular_driver/`) and that **Run Auto** runs `drive_auto.py` unmodified.

### What the User Wants to Do in the Next Conversation
- **Build a native Unity C# autonomous driving simulation** (matching the behavior of `drive_auto.py`) that accounts for **real Unity physics and logic** — no Python process, OpenCV window, or MJPEG/UDP latency required.
- **Open decision to confirm first:** Ask the user whether they want:
  - **Pure Unity C#** (100% self-contained inside Unity, cleanest standalone `.exe`), **or**
  - **Hybrid mode** (real Unity physics + toggle between **Unity Native AI** and the existing **Python Bridge** running `drive_auto.py`).
- **Planned scope once confirmed:**
  1. **Real Unity Physics:** Replace kinematic `transform.position` movement with a `Rigidbody` chassis and 4 `WheelCollider`s (suspension, tire grip/slip, inertia, and real collisions with curbs, buildings, and obstacles).
  2. **Native C# Driving Logic:** Port `drive_auto.py`'s core pipeline into C# running directly at Unity's frame/physics rate (`FPVCamera` dash/centerline detection → ground-plane projection → pure-pursuit steering, curvature-based speed control, recovery/3-point backup).
  3. **In-Unity UI:** Show the camera feed, dash overlays, 2D minimap, and controls (`Arm`, `Stop`, speed/gain tuning) natively inside Unity so Windows builds ship as a standalone `.exe`.


---

## Session 5 — Pure Native Unity C# Autonomous Driver & Real Physics

### Architecture Decision
- Switched to **100% pure Unity C#** at runtime (no Python process, OpenCV window, MJPEG HTTP stream, or UDP socket).
- Camera-based perception ported directly from `Assets/DrivepythoonCode/modular_driver/` (`drive_auto.py`, `perception_auto.py`, `perception_base.py`, `camera.py`, `geometry.py`, `controller.py`).
- Upgraded vehicle motion from kinematic `transform.position` movement to real Unity **`Rigidbody` + 4 `WheelCollider`s** (AWD).

### New Files Created (`Assets/RCCar/Scripts/Native/`)
1. **`NativeDriverConfig.cs`**: Exact constants from `config.py` and `drive_auto.py` defaults + pure-C# data models (`Dash`, `ColorProfile`, `PerceptionResult`, `ScanResult`, `DriverCommand`, `LineMode`).
2. **`GroundCameraModel.cs`**: Port of `GroundCamera`, `CropTopFraction`, and `GroundGeometry` (`SignedAngle`, `WrapPi`, `OffsetPolyline`, `NearestArcLength`, `PointAlong`, `DistToPolyline`).
3. **`NativeDashPerception.cs`**: Fast sRGB→CIE Lab conversion (OpenCV 8-bit scale), pre-allocated `AdaptiveDashFinder` (Lab axis projection, 3×3 box blur, 8-connected components, linear-time separable square ring-dilation contrast, exact 2×2 ground-plane covariance eigensolver, `SidesAreRoad` / `GapIsRoad`, beam-search chaining, horizon tracking, pure pursuit + racing-line hug), and `MatColorScanner` (10/15 rolling vote lock for bright/dark neutral dashes).
4. **`NativeLapController.cs`**: Full `LapController` state machine (`DISARMED`, `NO FRAME`, `TRACK`, `RECOVER`, `SEEK`, `COAST`, `SEARCH`, `BACKUP`), dynamic gain, tight-corner lock override, turn commitment, steering smoothing/slew/trim, curvature & optional auto-speed control, and 3-point backup (`stop 0.30s → reverse 0.40s → settle 0.20s`, up to 3 repeats).
5. **`RCCarPhysicsController.cs`**: `Rigidbody` (`mass = 12 kg`, `centerOfMass = (0, 0.12, 0.02)`, `ContinuousDynamic`) + 4 `WheelCollider`s (`radius = 0.145`, `suspensionDistance = 0.08`, `spring = 1100`, `damper = 130`, `fwd/side stiffness = 1.6 / 1.8`), closed-loop AWD speed/brake torque control, front/rear anti-roll bars, visual wheel pose sync with left-side 180° Y flip, collision counter, `WASD`/`Arrows`/`Space` manual override, `R` reset, and `Tab` camera switch.
6. **`RCCarNativeDriver.cs`**: Direct `FPVCamera` capture (`640×360` → `424×238` `RenderTexture` + 1-deep `AsyncGPUReadback` with `ReadPixels` fallback and vertical flip to top-down OpenCV layout), runs scanner → finder → controller in-process, feeds `RCCarPhysicsController`, handles `A` (arm/disarm), `D` (re-scan when disarmed), `U` (auto-speed), `F` (flex dashes), and renders a reusable `424×238` overlay `Texture2D`.
7. **`RCCarNativeHud.cs`**: Self-contained `OnGUI` dashboard (no Canvas prefabs required) with state badge, telemetry, lap timer (`StartFinishLine` crossing), live tuning sliders (`Steer Gain`, `Speed Shift`, `Max Speed`), buttons, top-right **Vision PIP**, and bottom-right **2D Track Minimap** (read-only silhouette from `PlayMatTrack` mesh + live trail/heading).

### Editor & Build Changes
- **`Assets/Editor/SetupRCCarSimulation.cs`**: Renamed menu to `Tools → RC Simulation → Setup Native C# RC Car Simulation`. Removes legacy bridge components (`RCCarSimController`, `FpvCameraMjpegStreamer`, `RCCarUdpReceiver`) from `BlackBroncoRC`, configures `Rigidbody` + 4 `WheelCollider`s + `RCCarPhysicsController` + `RCCarNativeDriver` + `RCCarNativeHud`, and preserves all 3D city buildings/streetlamps in `simScene.unity`.
- **`Assets/Editor/PythonDriverBuildCopier.cs`**: Guarded with `#if ENABLE_PYTHON_BRIDGE_COPY` so standalone Windows `.exe` builds no longer copy `Assets/DrivepythoonCode`.
- Note: `simScene.unity` was **not** edited on disk because `Temp/UnityLockfile` was active.

### Verification
- Roslyn compile check against Unity 6000.7.1f1 (`csc.dll`): `RT_EXIT=0`, `ED_EXIT=0` (0 errors).
- Offline pure-C# smoke test (`NativeDriverSmokeTest.exe`): `SMOKE_RUN_EXIT=0`
  - `[Scan] lockFrame=10, profile=WHITE on BLACK, status=LOCKED: WHITE on BLACK (10/10)`
  - `[Straight] dashes=4, chain=4, curv=+0.000, ms=40.1, disarmed=DISARMED, armed=TRACK, steer=112, thr=130`
  - `[CurveR]   dashes=5, chain=5, curv=+0.078, turn=+37.0deg, state=TRACK, steer=121, thr=132`
  - `[Recover]  dashes=1, chain=1, state=RECOVER, steer=208, detail=full right: sideways dashes on side (1)`
  - `[Lost/BK]  sawSearch=True, stop=True, reverse=True, settle=True`

### Next Steps in Unity
1. Switch to Unity Editor and let it recompile (auto-setup runs via `[InitializeOnLoad]`; or click **`Tools → RC Simulation → Setup Native C# RC Car Simulation`**).
2. Save `simScene.unity` and press **Play**.
3. Wait ~1 second for `Scanning (10/10)` to lock onto the road/dash colors, then press **`A`** (or click **`Arm (A)`** on the HUD).
4. Tune `Steer Gain`, `Speed Shift`, `Max Speed`, suspension stiffness/damping, or `flipVerticalInput` (if the Vision PIP ever appears upside down) based on live Play Mode laps.


---

## Session 6 — Full-Screen Game View Vision Overlay, Wheel/Speed Telemetry & High-Speed Physics Stability

### Changes Made
1. **High-Speed Physics & Stability (`Assets/RCCar/Scripts/Native/RCCarPhysicsController.cs`)**:
   - Increased speed/torque strictly within requested bounds:
     - `maxForwardSpeed`: `3.5 → 4.6 m/s` (`3.5 < x < 5.0`)
     - `maxMotorTorque`: `28 → 38 N·m` per wheel (`28 < x < 45`, AWD total `152 N·m`)
     - `maxBrakeTorque`: `42 → 58 N·m`, `speedGainKp`: `18 → 24`, `manualDriveSpeed`: `2.6 → 3.6 m/s`, `maxReverseSpeed`: `2.0 → 2.2 m/s`, `steerServoSpeedDegPerSec`: `220 → 260 °/s`.
   - Vehicle dynamics & PhysX stability calculations (for `CarScale = 0.76`, world wheelbase `0.578 m`, world track `0.403 m`, world wheel radius `0.110 m`):
     - `chassisMass = 16 kg` (4.0 kg sprung/corner, 39.24 N static load), `wc.mass = 1.0 kg` (4:1 sprung/unsprung ratio).
     - `centerOfMassOffset = (0, 0.08, 0.03)` (world CoM height `0.0608 m` → Static Stability Factor `SSF ≈ 3.31 g`).
     - `springStrength = 1650 N/m` (`fn ≈ 3.23 Hz`), `springDamper = 180 N·s/m` (`ζ ≈ 1.10`, overdamped to prevent FPV bounce).
     - `antiRollStiffness = 380 N/m`, `linearDamping = 0.06`, `angularDamping = 0.8`.
     - `forwardFrictionStiffness = 1.9` (`extremumSlip = 0.30`), `sidewaysFrictionStiffness = 2.3` (`extremumSlip = 0.22`).
     - Speed-squared downforce (`downforceCoeff = 1.2`, `+25.4 N` total grip at `4.6 m/s`).
     - True **Ackermann front-wheel steering** (eliminates tire scrub in hairpins) and `wc.ConfigureVehicleSubsteps(5f, 12, 15)`.
   - Added zero-alloc `WheelTelemetry` struct array (`WheelStates[0..3]` for `FL`, `FR`, `RL`, `RR`) + `TargetSpeed`, `TargetSteerDeg`, and `LateralAccel`.
2. **Driver Speed Calibration (`Assets/RCCar/Scripts/Native/RCCarNativeDriver.cs`)**:
   - Increased default `speedPerTick`: `0.09 → 0.145 m/s` (`0.09 < x < 0.2`).
   - Exposed `CropTopPx` for pixel-accurate full-screen overlay mapping.
3. **Full-Screen Game View Vision Overlay & Telemetry HUD (`Assets/RCCar/Scripts/Native/RCCarNativeHud.cs`)**:
   - Draws the crisp vision overlay directly across the full FPV Game View (aspect-independent scale using `Screen.height / WorkFullHeight`): cyan horizon line, crop divider, amber candidate dash boxes, bright green chain boxes + connecting polyline, yellow/red lookahead target circle, and full-width bottom status bar.
   - Moves the compact Vision PIP (`320×180`) to show only when switched to the Overview Camera (`Tab`).
   - Added bottom-left **Speedometer, Steering Gauge & 4-Wheel Physics Grid** (`FL`/`FR`/`RL`/`RR`: grounded indicator, front steer angles, RPM, downforce, motor/brake torque, color-coded forward/sideways slip, and suspension compression bars).
   - Made top-left control panel collapsible (`[-]` / `[+]` or **`H`**) and added a live `Speed / Tick` slider (`0.09–0.20`).
4. **Auto-Upgrade Scene Setup (`Assets/Editor/SetupRCCarSimulation.cs`)**:
   - Bumped `AutoSetupSessionKey` to `RCNativeSimSetup_Done_v2` and added `needsPhysicsUpgrade` check so switching to Unity Editor automatically applies the new serialized values to `BlackBroncoRC` and saves `simScene.unity` (not raw-edited on disk while `Temp/UnityLockfile` exists).

### Verification
- Roslyn compile check (`verify_native.ps1`): `RT_EXIT=0`, `ED_EXIT=0`, `SMOKE_BUILD_EXIT=0`, `SMOKE_RUN_EXIT=0` (0 errors; smoke test straight perception `17.8 ms`).
