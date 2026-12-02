 

# WiFi FPV Car — Beginner's Guide to Car Control

A small, beginner-friendly starting point for controlling a WiFi/FPV RC car
from Python: connecting over WiFi, reading the live camera feed, and driving
the car with the keyboard. No computer vision or autonomy yet — this repo
section is step one, the foundation everything else (depth estimation,
obstacle detection, mapping) is built on top of.

## The hardware

This was built and tested against a cheap "Tech FPV Car" — a small RC car
with a WiFi camera module mounted on the roof.

<table>
  <tr>
    <td align="center"><strong>Box</strong><br><img src="assets/fpv_car_box.jpg" alt="FPV Car packaging" width="300"></td>
    <td align="center"><strong>The car</strong><br><img src="assets/fpv_car_toy.jpg" alt="FPV Car with camera module" width="300"></td>
  </tr>
</table>

The car has its own WiFi module built into the camera unit on the roof. It
either broadcasts its own WiFi network (most common for this kind of toy) or
joins your home network, depending on the model/firmware. Once your computer
and the car are on the same WiFi network, your computer can reach the car
the same way it would reach any other device on a local network — by IP
address.

## Connecting to the car over WiFi

1. **Power on the car.** The camera module on the roof is what hosts the
   WiFi connection and the video stream — it needs to be powered for any of
   this to work.
2. **Join the car's WiFi network from your computer.** Open your computer's
   WiFi settings and look for a network name matching the car/box (often
   something like `FPV-XXXX` or similar — check the box or a QR code/manual
   that came with it). Connect to it like you would any WiFi network
   (it may or may not require a password printed on the box).
3. **Confirm you're on the same network as the car.** Once connected, your
   computer and the car can talk to each other directly, the same way two
   laptops on the same WiFi can ping each other.
4. **Find the car's IP address, control port, and video URL.** These are
   specific to the car's firmware:
   - Check the manufacturer's app or manual first — they sometimes list
     these directly (often under "advanced" or "developer" settings).
   - If not documented, you can find them by watching network traffic with
     a tool like [Wireshark](https://www.wireshark.org/) while driving the
     car from its official phone app — look for outgoing UDP packets (the
     drive commands) and an RTSP connection (the video stream).
   - This project's defaults (in `beginner_car_control.py`) are:
     - IP: `172.16.11.1`
     - Control port: `23458` (UDP)
     - Video URL: `rtsp://172.16.11.1/live/ch00_1`
   - If your car uses a different IP/port, update these three values at the
     top of `beginner_car_control.py`.
5. **Sanity-check the video stream independently.** Before running any
   Python, open the RTSP URL directly in [VLC Media Player](https://www.videolan.org/vlc/)
   (`Media > Open Network Stream`). If you see live video there, your
   network setup is correct and any later connection issues are in the
   Python code, not the WiFi/car itself.

## Running it

```bash
pip install opencv-python
python beginner_car_control.py
```

Click the video window so it has keyboard focus, make sure your keyboard is
set to an English layout, then drive:

The controller starts with a four-step-left steering trim (`0x70`) to
compensate for the wheel alignment. `C`, `X`, and shutdown use this same
calibrated straight-ahead value instead of nominal protocol center (`0x80`).
The startup command keeps throttle stopped.

| Key             | Action                                                       |
| --------------- | ------------------------------------------------------------ |
| `A` / `D`   | steer left / right                                           |
| `C`           | set the calibrated straight-ahead steering value             |
| `W`           | drive forward                                                |
| `S`           | drive backward                                               |
| `SPACE`       | stop the throttle (steering unchanged)                       |
| `X`           | full stop + calibrated steering                              |
| `P`           | save a screenshot of the current camera frame to `assets/` |
| `Q` / `ESC` | quit (also stops the car safely first)                       |

## How the connection actually works

- **Video** is streamed over RTSP (`cv2.VideoCapture` reads it just like a
  video file).
- **Drive commands** (steering/throttle) are sent as small UDP packets —
  fast, "fire and forget" messages with no delivery guarantee, which is
  fine here because the control loop just keeps re-sending the current
  state ~20 times per second (a "heartbeat"), so one dropped packet never
  matters.
- The exact byte layout of those UDP packets (which byte means "steering",
  which means "throttle", and the checksum byte) is specific to this car's
  firmware and is documented in detail inside `beginner_car_control.py`.

## White-line drive

There are four runnable white-line modes. Each displays the full camera
frame with its centered analysis box, now three times wider and 1.5 times
taller than the previous box. All require separate short
white dashes (with dark gaps) and favor a connected sequence whose dash
shape, apparent size, and color are consistent. The apparent-size tolerance
allows for perspective as dashes get larger closer to the camera. The modes
use the same car-control and safety logic, start disarmed, and stop if the
markings are lost. Press `A` to arm, `X` to disarm, and `Q`/`ESC` to quit.

| Detector                                  | Planning                                                   | Script                                |
| ----------------------------------------- | ---------------------------------------------------------- | ------------------------------------- |
| Connected components                      | Smooth fitted curve through multiple dashes                | `white_line_drive.py`               |
| Connected components                      | Steer toward the nearest dash                              | `white_line_drive_nearest.py`       |
| Hough-validated components                | Smooth fitted curve through multiple dashes                | `white_line_drive_hough.py`         |
| Hough-validated components                | Steer toward the nearest dash                              | `white_line_drive_hough_nearest.py` |
| Strict consistent-dash chain              | Smooth fitted curve through at least three matching dashes | `strict_white_line_drive.py`        |
| Lightweight grayscale/color dash tracking | Fast forward-camera tracking with newest-frame capture     | `fast_white_line_drive.py`          |

Run one mode at a time from PowerShell in the project folder:

```powershell
python white_line_drive.py
python white_line_drive_nearest.py
python white_line_drive_hough.py
python white_line_drive_hough_nearest.py
python strict_white_line_drive.py
python fast_white_line_drive.py
```

The fast mode uses a wider, shorter centered road crop, downsampled grayscale/color
thresholding, and connected components instead of the stricter multi-step
curve analysis. A capture thread continuously discards stale frames so
inference operates on the newest available camera image. It learns a
shape/size/brightness template from a connected chain of separate white
dashes, uses that template to track brief single-dash views, and excludes
pixels around detected red curb stripes. Steering responds more strongly to
the dashed path's curve, especially when red curbs are visible. Forward
throttle is limited to half its normal command range. This remains an image
heuristic, not a trained model; test carefully at low speed before relying on
it.

The strict mode is intended for the toy road's center dashed markings. It
requires at least three connected detections with similar apparent shape,
size, and brightness/color before steering; with fewer matching dashes it
stops rather than treating an isolated white marking as a lane. It still uses
image heuristics, so verify it with the car lifted or at very low speed first.

The Hough versions use OpenCV's probabilistic Hough line transform to validate
candidate dashes; they do not require a separate downloaded machine-learning
model. Speed scales down as curve severity increases. A line far to either
side triggers a brief hard turn followed by a countersteer. Losing the line
stops the throttle. Straightaway throttle is `0xA4`; throttle values are
specific to the car and speed is not necessarily proportional to the value.
Test on the toy track at low speed before running unattended.

### CUDA for the white- and black-dash drivers

`drive_white.py` and `drive_black.py` accept `--device auto|cpu|cuda`.
The default `auto` uses OpenCV CUDA for per-frame color conversion and blur
when the installed OpenCV build and an NVIDIA GPU support it; otherwise it
reports why and uses the existing CPU path. Use `--device cuda` to require CUDA
and fail clearly if it is unavailable, or `--device cpu` to force CPU processing.
For example:

```powershell
python drive_white.py --device cuda
python drive_black.py --device cuda
```

Only image preprocessing is moved to the GPU. Connected-component detection,
dash geometry, path tracking, and steering still run on the CPU, and transferring
these small frames between CPU and GPU may not improve overall speed. The
standard `opencv-python` package may not include CUDA support; use an OpenCV
build compiled with CUDA and check it with
`python -c "import cv2; print(hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount())"`.

### Roboflow segmentation

`roboflow.py` sends camera frames to the linked Roboflow hosted model, accepts
dash/broken-marking classes (such as `center_line_dash`), and fits a
continuous path only through a geometrically consistent sequence of separate
dash segments. This option needs an internet connection while running and a
Roboflow API key; keep the key out of source control. In PowerShell, set the
key for the current terminal and run:

```powershell
$env:ROBOFLOW_API_KEY = "YOUR_API_KEY"
python roboflow.py
```

The default model ID is `lane-detection-segmentation-edyqp/1`; set
`ROBOFLOW_MODEL_ID` if the published model uses another version. The model
page may require access or a valid version, and Roboflow inference usage may
be subject to the account's plan and limits.

## Where this goes next

This file intentionally stops at manual keyboard driving. The rest of this
repository builds semi-autonomous navigation on top of it:

1. Run a monocular depth-estimation model (Depth Anything V2) on the camera
   feed to estimate what's near vs. far.
2. Turn that into an obstacle/time-to-collision warning.
3. Use that warning to assist or override manual steering.
4. Build a map of where the car has been, so it can find its way home.

## First computer-vision step: depth preview

`depth_preview.py` runs the Depth Anything V2 Small model on the latest
available frame from the car's RTSP camera. It displays the live camera and a
relative-depth visualization side by side, along with inference time and the
age of the frame used for that depth result. If inference is slower than the
camera, old frames are skipped instead of building up a queue.
It also shows an experimental advisory based on relative depth in a marked
lower-middle image region, positioned above the ground-heavy bottom of the
frame. The warning is smoothed across several model
predictions. When triggered on a fresh result, the camera panel displays
`ADVISORY: CHECK PATH / CONSIDER STOP`; if the result is stale, it displays
that the advisory is unavailable. This is display-only and never sends car
commands.
The preview opens RTSP through FFmpeg with UDP transport and low-buffer
decoder options to reduce video latency. UDP can lose frames on a weak Wi-Fi
link; if the video becomes unstable, use the FFmpeg TCP override described
below.
The model image processor is set to 448×448 (instead of its usual 518×518
input) to test whether a modestly smaller input improves CPU inference speed.
This can reduce fine detail; compare the on-screen inference time and depth
visualization against your previous run.

To compare the larger Depth Anything V2 Base model using the same camera and
display pipeline, run `depth_preview_base.py` instead. Base generally needs
more compute and memory, so it may be slower on a CPU. For a useful comparison,
use the same camera, lighting, scene, and model input settings; compare
inference time as well as how stable and useful the visualization looks.

To try Depth Anything 3 Small with the same preview window and advisory, run
`depth_preview_da3.py`. It uses the official DA3 Python package and model
checkpoint `depth-anything/DA3-SMALL`; it does not change or replace the V2
preview. Install DA3 by following the [official installation instructions](https://github.com/ByteDance-Seed/Depth-Anything-3)
in a separate environment first. The official package currently declares
Python 3.9-3.13 support, so it is not supported by this project's Python 3.14
interpreter. DA3 may also have additional dependency constraints on Windows.
The first run needs internet access to download the checkpoint.

Install the extra dependencies and start the preview:

```powershell
py -m pip install -r requirements.txt
py depth_preview.py
```

For the Base model, run:

```powershell
py depth_preview_base.py
```

For Depth Anything 3 Small, run:

```powershell
py depth_preview_da3.py
```

The depth preview requires Python 3.10 or newer.
The first run of each model downloads its checkpoint and may take a few minutes.
The preview requires an OpenCV installation with GUI support. If `cv2.imshow`
reports that the function is not implemented, remove any installed
`opencv-python-headless` or `opencv-contrib-python-headless` package and
install `opencv-python`.

To try TCP instead of UDP if the stream becomes unstable, set this in the
shell before starting the script:

```bash
export OPENCV_FFMPEG_CAPTURE_OPTIONS='rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0'
```

In PowerShell, use:

```powershell
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"
py depth_preview.py
```

The preview automatically uses the first NVIDIA CUDA GPU when PyTorch detects
one, with FP16 mixed-precision inference; otherwise it runs on the CPU. To use
CUDA, install a CUDA-enabled PyTorch build compatible with your NVIDIA driver
using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/)
after installing the requirements above. Check whether PyTorch can see CUDA with:

```powershell
py -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA runtime:', torch.version.cuda)"
```

`CUDA available: False` means this Python environment does not currently have a
usable CUDA-enabled PyTorch build or compatible NVIDIA GPU/driver; the preview
will fall back to CPU.

This is an experimental **relative depth visualization**, not a calibrated
distance sensor or a collision detector. The path advisory is a rough image
heuristic, not obstacle detection, and can be wrong or stale. Neither preview
controls the car or sends drive commands. Test with the car stationary; do not
rely on these outputs for high-speed driving or safety decisions.
