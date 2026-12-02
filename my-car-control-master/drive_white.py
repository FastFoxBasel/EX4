"""Drive the toy-mat circuit by following its white centre dashes.

Why this exists
---------------
The earlier scripts either needed a cloud model (latency), looked for dashes
at one fixed image row (breaks in tight corners, where the dash line sweeps
sideways across the frame), required two dashes at all times (stops in the
middle of a corner when only one is visible), or steered at the middle of
"all dark pixels" (which mixes parallel lanes and the mat border).

This driver instead:

  1. Finds white dashes locally on every frame (no network, ~5 ms):
     bright blobs that are clearly brighter than the road around them,
     have a dash-like shape, and are surrounded by road (not floor, curb,
     checker squares or arrows).  Thresholds are *relative* to the road
     brightness, so camera auto-exposure / white-balance drift is harmless.
  2. Maps the dashes onto an approximate ground plane (a flat-road camera
     model), so "forward", "sideways" and "spacing" mean the same thing in
     a straight and in a hairpin.
  3. Chains the dashes into a path, even when the line runs sideways across
     the picture, and works with as little as ONE visible dash.
  4. Steers with pure pursuit: aim at the point on the path one lookahead
     ahead of the car.  Speed drops with the curvature it has to follow.
  5. If the line is lost it coasts, keeps turning toward the side where it
     was last seen, and only then stops -- it re-acquires on its own.

What changed in v2 (fixes for driving onto crossings, curbs and edge lines)
-------------------------------------------------------------------------
  * Camera model measured from the lap video: horizon 0.57 (was 0.17),
    focal 0.36 x width (was 0.70).  The old model packed everything far away
    into a few "camera heights", so dashes on other road segments, furniture
    above the horizon and the mat's far edge all looked like the next dash.
  * The horizon follows the car's pitch (accelerating / braking / mat folds).
  * Distances are in dash periods; anything beyond 4.5 periods is ignored.
  * A dash must be SHORT (<= 0.75 period), fully inside the frame, and have
    road on BOTH sides (an edge line has curb / sand / grass on one side).
  * Between two chained dashes there must be a dark road gap: a solid line
    broken into pieces has a light gap, a jump to another road crosses sand.
  * Chain steps follow the mat's smooth 90-degree arcs: <= 45 deg per dash,
    no zig-zag, no sideways jump away from last frame's path.
  * Racing line (HUG_*, TURN_IN_DIST): outside early when a corner shows up,
    then turn in early and hug the INSIDE curb through it ("line out/in").
  * Red curb, green grass and mustard sand are outlined; a white mark touching
    any of them is ignored (crossed out in that colour).
  * Lost line: RECOVER (magenta) = 1-2 sideways dashes at the bottom -> full
    lock the way it was turning; SEEK (cyan) = steer toward a visible dash
    until a path appears; SEARCH = nothing visible -> keep turning the way it
    was turning until a path is found.
  * Finish the turn (COMMIT_*): lose the line while clearly turning and the
    car only accepts paths / dashes it reaches by continuing that turn
    ("[finishing right turn]" on screen).  "Which way" = the real steering.
  * Never cross paint to reach a path: dashes only reachable across curb,
    grass or sand are drawn grey and ignored (REACH_SKIP).
  * Straights: up to STRAIGHT_TOLERANCE beside the dashes is fine -- the car
    only keeps parallel to them; steering is reserved for lining up turns.

Keys (click the video window first)
-----------------------------------
  A          arm (the car stays stopped until you press A)
  X / SPACE  disarm and stop
  + / -      faster / slower (shifts both throttle values)
  [ / ]      less / more steering gain (turn sharpness); the gain is also
             scaled automatically: x0.6 on straights up to x1.4 in tight turns
             (GAIN_STRAIGHT_FACTOR / GAIN_TURN_FACTOR)
  N          reset gain to the default (STEER_GAIN = 60% of max, 360)
  9 / 0      reverse (back-up) speed slower / faster: 1x, 2x, 3x
  < / >      manually trim/steer left / right (, and . keys)
  C          reset manual steering trim to DEFAULT_TRIM (-10)
  G          toggle ground-grid overlay (to check the camera model)
  V / H      line mode: off -> inside -> racing (see LINE_MODE; default off)
  S          steady speed on/off: same speed in turns as on straights
  T          cycle turn boost: 0 -> 2 -> 4 -> 6 (extra throttle in turns)
  O          steering override on/off: full lock = STEER_OVERRIDE_TICKS
  B          back-up (three-point turn) on/off, see BACKUP_*
  K          on a straight: measure the horizon from the visible dashes
  M          toggle white-mask view
  R          start / stop recording an annotated video
  P          save a screenshot
  Q / ESC    quit (the car is stopped and centred first)

Offline test (no car needed), e.g. on a recorded lap:
  python mat_lap_drive.py --video lap.mp4 --out annotated.mp4 --log run.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from cuda_image_ops import CudaImageOps
from beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
    CarController,
    clamp,
)
from minimap import Minimap

# =============================================================================
# TUNING -- everything you are likely to touch is in this block
# =============================================================================

# --- speed (throttle bytes; THROTTLE_STOP = 0x80 is stopped, larger = faster)
THROTTLE_STRAIGHT = THROTTLE_STOP + 16   # 0x90: line is straight and well seen
THROTTLE_CURVE = THROTTLE_STOP + int(round(16 * 0.6))  # 60% speed in turns (THROTTLE_STOP + 10 = 0x8A)
THROTTLE_CREEP = THROTTLE_CURVE          # 60% speed while turning to re-find the line
THROTTLE_RAMP_PER_FRAME = 2              # gentle speed-up (slowing is instant)
TURN_SPEED_FRACTION = 0.8 #default 0.6              # speed in turns / while re-finding the line, vs. straights
# STEADY_SPEED: True = never slow down for turns or while re-finding the
# line (TURN_SPEED_FRACTION ignored).  S toggles it live, --steady-speed
# turns it on at start.
STEADY_SPEED = True
# TURN_BOOST: extra throttle steps added while the wheels are turned, scaled by
# how far (0 straight .. full value at full lock).  The throttle byte sets motor
# POWER, not speed: turned wheels scrub and drag, so the same byte drives the
# car slower in a turn.  The boost makes up for that drag.  0 = off.
# --turn-boost N overrides it at start; T cycles TURN_BOOST_LEVELS live.
TURN_BOOST = 6
TURN_BOOST_LEVELS = (0, 2, 4, 6)

# --- BACK UP (three-point turn) when the car has COMPLETELY lost sight of the
# path it was turning on: SEARCH (no path, no reachable dash in view) for
# BACKUP_AFTER_SECONDS while it knows which way it was turning.  As long as
# any part of the path is visible (TRACK / SEEK / RECOVER) it never reverses.
# Then, on a timer (no camera):
#   1. stop, wheels to full lock the OTHER way       (BACKUP_STOP_SECONDS)
#   2. reverse briefly with that opposite lock        (BACKUP_REVERSE_SECONDS)
#      -> the nose swings further into the turn
#   3. stop, wheels back to full lock INTO the turn   (BACKUP_SETTLE_SECONDS)
#   4. drive on, still committed to finishing the same turn
# The camera faces forward, so reversing is blind: keep it short.  B toggles
# it live, --no-backup switches it off at start.
BACKUP_ENABLED = True
BACKUP_AFTER_SECONDS = 0.5    # path completely out of view this long before backing up
BACKUP_STOP_SECONDS = 0.30
BACKUP_REVERSE_SECONDS = 0.40 #default 0.50
BACKUP_SETTLE_SECONDS = 0.20
# Reverse speed in levels of the first version's speed (12 throttle steps):
#   1 = 1x (stop - 12),  2 = 2x (stop - 24),  3 = 3x (stop - 36)
# 9 = slower, 0 = faster while driving (B still switches backing up on/off).
BACKUP_SPEED_STEP = 12
BACKUP_SPEED_LEVEL = 3           # start-up level
BACKUP_SPEED_LEVELS = (1, 2, 3)
# Many toy-car speed controllers treat the first reverse pulse as a BRAKE and
# only reverse after going back to neutral.  If the car only brakes and never
# rolls back, set this True: it sends brake, neutral, then reverse.
BACKUP_DOUBLE_TAP = False #NOTICETHIS
BACKUP_COOLDOWN_SECONDS = 1.5 # no new back-up this soon after the last one
BACKUP_MAX_REPEATS = 4   #changed from 2    # at most this many in a row, until the car is back on a path
DEFAULT_SPEED_SHIFT = 10                 # "spd" at start-up (+10 default speed)

# --- camera model (fractions of the image).  MEASURED from the lap video:
# on a straight, consecutive centre dashes sit at image rows whose
# 1/(row - horizon) values are evenly spaced only for horizon ~= 0.57 of the
# frame height (the old value 0.17 squeezed everything far away into a few
# "camera heights", so dashes on OTHER road segments looked like the next dash).
# The road width vs. dash spacing on the mat (3.6 periods) gives a focal
# length of ~0.36 x width -- the car has a wide-angle (~110 deg) lens.
# Press K on a straight to re-measure, G to see the grid and road edges.
FOCAL_FRACTION = 0.36         # focal length / image width
HORIZON_FRACTION = 0.57       # image row of the ground horizon / image height
HORIZON_TRACKING = True       # follow pitch changes (accelerating / braking / mat folds)
HORIZON_STEP = 0.025          # tried above and below the current horizon
HORIZON_MIN, HORIZON_MAX = 0.48, 0.68

# --- mat geometry, in camera heights (measured; only the RATIOS matter)
NOMINAL_PERIOD = 1.8          # centre-dash spacing (dash + gap)
DASH_LEN_MAX = 0.75           # longest acceptable dash, in periods (real: 0.47)
DASH_LEN_MIN = 0.20           # shortest acceptable whole dash, in periods
DASH_THICK_MAX = 0.30         # widest acceptable dash, in periods (real: ~0.12)
ROAD_HALF_WIDTH = 3.3         # centre line -> solid edge line (1.8 periods)
P = NOMINAL_PERIOD            # short alias used below

# --- steering: command = CENTER + STEER_GAIN * curvature
# curvature is 1 / (camera heights) of the arc that reaches the target point;
# a mat corner is roughly 0.34.  [ and ] change this live.
GAIN_MAX = 600.0              # upper limit of the [ ] keys
STEER_GAIN = 0.60 * GAIN_MAX  # default: 60% gain = 360 ([ ] change it live, 0 resets to this)
DEFAULT_TRIM = 0       # steering trim at start-up and after C (negative = left)
# How far the wheels may turn, in steering-byte ticks, EACH WAY from the
# straight-ahead value (CENTER + trim).  The old limits 0x40..0xC0 were not
# centred on straight-ahead (0x70 - 8 = 0x68): only 40 ticks were left for a
# LEFT turn but 88 for a right turn, which is why 90-degree lefts ran wide.
# Lift the car and check the wheels still move at the extremes; if they stop
# (or the servo buzzes) before full lock, lower this.
STEER_LOCK_TICKS = 96
# STEER_OVERRIDE: True = full lock asks for STEER_OVERRIDE_TICKS each way
# instead of STEER_LOCK_TICKS (for the sharpest possible turns).  The steering
# value is ONE byte (0..255), so the car can only receive up to byte 0 (left)
# and 255 (right) -- with straight-ahead at CENTER + trim, that is what 1000
# ticks becomes.  O toggles it live, --steer-override turns it on at start.
STEER_OVERRIDE = False
STEER_OVERRIDE_TICKS = 1000

# --- extra trim INTO the turn, only while the gain is at 100% (GAIN_MAX).
# While the car is turning, this many more ticks are added in the direction it
# is steering: none below TURN_TRIM_MIN of lock, growing to the full amount at
# TURN_TRIM_FULL of lock.  Straights (small corrections) are not affected.
TURN_TRIM_TICKS = 16
TURN_TRIM_MIN = 0.15
TURN_TRIM_FULL = 0.50

# --- racing line through corners (same for left and right turns):
#   1. a corner is seen ahead      -> move to the OUTSIDE early (set up wide)
#   2. its entry is TURN_IN_DIST away -> turn in early toward the INSIDE curb
#      and stay there through the corner ("scrape" the inside curb), which
#      straightens the turn as much as the road allows
#   3. the road is straight again  -> drift back onto the dashes
# The centre line is ~1.8 periods from each edge line.  Lower HUG_INSIDE if the
# car runs over the inside curb, raise it to cut closer.
HUG_OUTSIDE = 0.8 * P         # how far toward the outside before the corner
HUG_INSIDE = 1.3 * P          # how far toward the inside curb in the corner
# ...but never so far that the path itself gets tighter than HUG_MIN_RADIUS:
# on a corner of radius 1.5 P, a 1.3 P cut would leave a 0.2 P circle no car
# can drive (the aiming point then ends up beside / behind the car).
HUG_MIN_RADIUS = 1.0 * P
TURN_IN_DIST = 2.5 * P        # switch from outside to inside when the corner is this close
CORNER_LOCAL_DEG = 15.0       # heading change between two dash links that marks a corner
HUG_START_DEG = 8.0           # total bend that starts the racing line (small = early)
HUG_FULL_DEG = 35.0           # total bend at which the offsets are full
HUG_ATTACK = 0.25             # per frame, moving out / switching sides
HUG_RELEASE = 0.08            # per frame, coming back to the dashes after the corner
# LINE_MODE (V or H cycles it live: off -> inside -> racing; --line sets it at start):
#   "racing"  outside early, then the inside curb through the corner
#   "inside"  no outside move: stay on the dashes, then cut close to the
#             inside curb through the corner (keeps the dashes in view)
#   "off"     always follow the dashes
# The finish-the-turn rule (COMMIT_*) works the same in every mode.
LINE_MODE = "off"
LINE_MODES = ("off", "inside", "racing")     # order V / H step through

# --- lost-line behaviour (state shown on screen):
#   RECOVER  1-2 dashes lying SIDEWAYS at the bottom of the picture -> full lock,
#            the same way the car was turning
#   SEEK     the line is lost but a dash is visible -> steer toward that dash
#            until more dashes (a path) appear
#   SEARCH   nothing visible -> keep turning the way the car was turning before
#            it lost the line, until a path is found
RECOVER_RANGE = 1.6 * P       # "bottom of the picture": closer than this
RECOVER_DEADBAND = 0.35 * P   # sideways dashes this close to the middle say nothing about the side
RECOVER_SIDEWAYS_DEG = 65.0   # dash (or pair) within 25 deg of horizontal = lying sideways
RECOVER_CORRIDOR = 1.5 * P    # a detected dash further on, this close sideways = path still visible
                              # (the other leg of a U-turn is ~3 P away, so it never counts)
RECOVER_LOCK_FRACTION = 1.0   # 1.0 = full lock
TURN_MEMORY_RATE = 0.15       # how quickly "which way were we turning" follows the path
TURN_MEMORY_MIN = 0.15        # weaker than this = "was not really turning"

# --- finish the turn: when the line is lost while the car is clearly turning
# (steering past COMMIT_MIN of lock for a while), it commits to that direction
# and only takes a path or dash it can reach by CONTINUING that turn.  A path
# that would need steering the other way (more than COMMIT_COUNTER_CURV) is
# ignored and the car keeps turning, until it has followed an allowed path
# for COMMIT_RELEASE_FRAMES frames (or COMMIT_MAX_SECONDS passed).
COMMIT_MIN = 0.35             # |steering| / lock that counts as "clearly turning"
COMMIT_AFTER_SECONDS = 0.20   # line lost this long before committing (not single-frame drops)
COMMIT_COUNTER_CURV = 0.08    # a PATH may ask for this much steering back (the straight after the turn)
COMMIT_COUNTER_CURV_DASH = 0.02  # a lone DASH barely any (~17 ticks at max gain)
# ...OR it is accepted anyway if the path itself LEADS the way the car is
# turning (or straight on) and reaching it crosses no paint.  When the car
# cuts inside a turn, the rest of the turn is on its OUTSIDE: joining it
# needs a little steering back, but the path still continues the turn.
# lead = sideways part of the path's direction (+1 = leads right, -1 = left);
# more than LEAD_TOLERANCE the OTHER way = a different path, refused.
LEAD_TOLERANCE = 0.25
LEAD_MIN_DASH = 0.20          # a LONE dash must clearly lean toward the turn (its slant is weak evidence)
COMMIT_RELEASE_FRAMES = 6
COMMIT_MAX_SECONDS = 8.0
# While clearly turning, a SHORT chain (<= SHORT_CHAIN dashes) that needs
# steering back the other way is not trusted (usually the dashes the car is
# passing beside it): it counts as a lost line, so the finish-the-turn rule
# takes over.  Longer chains are trusted as before.
SHORT_CHAIN = 2

# --- never cross off-road paint to reach a path: a dash is only usable if the
# straight line from the front of the car to it stays off red, green and
# mustard paint.  The camera's view starts ~0.8 periods ahead of the car, so
# any paint it sees is in front of the car; REACH_SKIP = 0 checks all of it.
# Raise it (e.g. 0.3 * P) only if the car keeps losing the line while
# scraping an inside curb.
REACH_SKIP = 0.0

# --- straights: being beside the dashes is fine.  Within STRAIGHT_TOLERANCE
# of them the car only keeps its heading parallel to the path (no steering
# back to the middle); further out it eases back to that distance.
STRAIGHT_TOLERANCE = 0.9 * P
STRAIGHT_FOLLOW = 0.30        # per frame, how fast the tolerated offset follows the car
STEER_SMOOTHING = 0.75        # 0 = frozen, 1 = no smoothing (original 0.60; x1.25 faster steering)
STEER_SLEW_PER_FRAME = 60     # biggest change of the steering byte per frame (original 48; x1.25)
LOOKAHEAD = 2.0 * P           # pure-pursuit distance: two dashes ahead (~9 cm)

# --- dynamic gain: the effective gain = STEER_GAIN x a factor that slides
# from GAIN_STRAIGHT_FACTOR (path straight) to GAIN_TURN_FACTOR (tight turn).
# "How bent" comes from two cues, whichever is larger:
#   * the heading change along the visible dashes (sees a corner coming), and
#   * the pure-pursuit curvature (works even when only 1-2 dashes are seen).
GAIN_STRAIGHT_FACTOR = 0.40   # calmer on straights: less weaving (was 0.60)
GAIN_TURN_FACTOR = 1.40       # sharper in tight turns
BEND_FULL_TURN_DEG = 60.0     # this much bend along the chain = "fully tight"
BEND_FULL_CURVATURE = 0.30    # ... or this much pursuit curvature
BEND_RISE = 0.50              # how fast the factor rises entering a turn (per frame)
BEND_FALL = 0.15              # ... and falls leaving it (slower: finish the corner)
# Tight turns always get FULL lock, whatever the gain: once the path is
# clearly bent (smoothed bend >= TIGHT_BEND) and the car is already being
# asked to turn that way (|curvature| >= TIGHT_MIN_CURV), the steering goes
# to full lock.  A corner still ahead (curvature small) does not trigger it,
# so the car does not turn in early on the straight before it.
TIGHT_BEND = 0.85
TIGHT_MIN_CURV = 0.22         # was 0.12: a mild leftover bend no longer forces full lock
SPEED_SLOW_CURVATURE = 0.30   # |curvature| at which speed has dropped to CURVE
SPEED_FAST_CURVATURE = 0.08   # |curvature| below which speed is STRAIGHT

# --- what to do when the line disappears
COAST_SECONDS = 0.35          # hold the last steering at creep speed
SEARCH_SECONDS = float("inf")  # keep turning until a path is found (X / SPACE stops the car)
SEARCH_TURN_FRACTION = 1.00   # of full lock, the way the car was turning
FRAME_STALL_SECONDS = 0.50    # no new camera frame for this long -> stop
COMMAND_STALE_SECONDS = 0.35  # heartbeat thread stops the car if updates stop
HEARTBEAT_SECONDS = 0.05

# --- camera stream latency (measure with:  python mat_lap_drive_v2.py --latency-test)
STREAM_DECODE_THREADS = 1     # 1 = no decoder frame-delay; raise to 2 if fps drops
STREAM_OPTIONS = (
    "rtsp_transport;udp"      # UDP: a lost packet is skipped, never waited for (TCP re-sends)
    "|fflags;nobuffer"        # do not buffer packets before handing them to the decoder
    "|max_delay;0"            # do not hold packets to put them back in order...
    "|reorder_queue_size;0"   # ...nor keep a queue for that
    "|flags;low_delay"
)

# --- dash detection
WORK_WIDTH = 424              # frames are shrunk to this width for vision
# Only the band the detector can use is kept: from the MAX_RANGE row at the
# lowest horizon the tracker allows (HORIZON_MIN) down to the bottom.  Rows
# above it are never used.  None = work that row out from the camera model
# (~0.55 of a 16:9 frame); a number forces a fixed fraction instead.
# The camera thread crops and shrinks every frame as soon as it is decoded,
# so the main loop never handles the full-size picture.
CROP_TOP_FRACTION = None
CROP_MARGIN_PX = 2            # work pixels kept above that row
WHITE_SATURATION_MAX = 95
MAX_RANGE = 4.5 * P           # ignore anything farther than this (~20 cm)
SEED_RANGE = 2.6 * P          # a chain must start closer than this
SHAPE_RANGE = 2.8 * P         # beyond this a dash is too few pixels to measure
MIN_CONTRAST = 1.60           # dash brightness / surrounding road brightness
MAX_CHAIN = 8
# Chains are built by a small search, not greedily: at every step the
# CHAIN_BEAM best partial chains are each extended by their CHAIN_BRANCH best
# next dashes, and the best complete chain wins.  So a cheap first step to a
# dead end (a stray white bit straight ahead) cannot hide a longer, real curve.
CHAIN_BEAM = 3
CHAIN_BRANCH = 3
# Size check: on flat ground a dash (0.47 x 0.12 periods) at distance Z covers
# about DASH_AREA * f^2 / Z^3 image pixels.  A white blob much smaller than
# that is too small to be a dash at that distance (glints, specks, fluff).
DASH_AREA = (0.47 * P) * (0.12 * P)   # camera heights^2
SIZE_MIN_FRACTION = 0.20         # real dashes measured >= ~0.3 (0.2 at worst); a speck is far below

# --- "is this road?" tests (gap between dashes, both sides of a dash)
ROAD_V_MAX = 1.60             # road pixel: brightness < this x road brightness
ROAD_HUE_TOL = 22             # ...and, if coloured, hue within this of the road
ROAD_SIDE_OFFSET = 0.45 * P   # how far beside a dash both sides must be road
GAP_SIDE_OFFSET = 0.35 * P    # road reference beside a gap (relative gap test)
GAP_REL_MAX = 1.20            # gap may be at most this much brighter than beside it
ROAD_OK_FRACTION = 0.65       # share of samples that must look like road

# --- off-road paint: red = CURB, green = GRASS, mustard/brown = SAND.  All
# three are marked on screen, and a white mark TOUCHING any of them is not a
# centre dash (curb stripes, edge lines along curbs, grass and sand borders).
RED_HUE_LOW = 10              # OpenCV hue (0..179): red is <= this ...
RED_HUE_HIGH = 168            # ... or >= this
RED_SAT_MIN = 100             # saturated (the pink/beige floor is not)
RED_VAL_MIN = 70              # not black
RED_MIN_AREA = 30             # smaller patches (work pixels, any colour) are noise: specks, compression, small objects
GREEN_HUE_LOW, GREEN_HUE_HIGH = 35, 85      # OpenCV hue of the grass / bushes
GREEN_SAT_MIN, GREEN_VAL_MIN = 80, 50
SAND_HUE_LOW, SAND_HUE_HIGH = 11, 34        # mustard / brown sand (and the yellow crossing blocks)
SAND_SAT_MIN, SAND_VAL_MIN = 90, 90
# A curb's red and white stripes are painted end to end, touching.  A white
# mark is ignored only if it TOUCHES the paint; any strip of road between them
# (however thin) means it is not part of it.  CURB_TOUCH_PX allows for the 1-2
# blurred pixels where two colours meet in the camera picture.
CURB_TOUCH_PX = 2

# --- chain geometry (the mat: short dashes, 90-degree arcs of radius ~1.5 P)
LINK_TOL = 0.35               # |link length - n periods| allowed, in periods
FIRST_LINK_TOL = 0.45         # looser for the first link: it sets the period for the rest
FIRST_LINK_MAX_DEG = 65.0     # first link vs. the car's heading
# While the car is clearly turning one way, the path ahead often runs
# SIDEWAYS across the picture toward that side (the rest of the corner).
# Then a chain may start up to FIRST_LINK_TURN_DEG toward the turning side,
# and chains heading the way the car turns win over ones heading back.
FIRST_LINK_TURN_DEG = 110.0
TURN_HINT_WEIGHT = 1.5       # chain score bonus (toward the turn) / penalty (against it)
JOIN_AHEAD = 1.0 * P         # path entirely beyond the lookahead: aim this far past its nearest point
LINK_MAX_DEG = 45.0           # heading change per period along the chain
DASH_AXIS_MAX_DEG = 35.0      # dash axis vs. link direction
ZIGZAG_DEG = 15.0             # left-then-right (or reverse) bigger than this = two lines
CHAIN_TURN_MAX_DEG = 135.0    # total bend visible at once (a U-turn is 180 over ~5 P)
PREV_PATH_GATE = 1.0 * P      # a new chain must start this close to last frame's path

WINDOW_NAME = "Mat Lap Drive - CLICK HERE"
MINIMAP_WINDOW_NAME = "Mat Lap Drive - Minimap (White Dashes)"


# =============================================================================
# Camera model
# =============================================================================
class GroundCamera:
    """Flat-ground pinhole model.  Units are 'camera heights'.

    X is sideways (right positive), Z is forward.  Only the *shape* of the
    path matters to the controller, so an approximate model is fine.
    """

    def __init__(self, width: int, height: int, horizon: float = HORIZON_FRACTION,
                 full_height: float | None = None, crop_top: float = 0.0) -> None:
        # width/height: the (cropped) image the detector works on.
        # full_height/crop_top: the uncropped frame and where the crop starts,
        # both in work pixels, so the horizon stays a fraction of the FULL frame.
        self.width = width
        self.height = height
        self.full_height = float(full_height if full_height is not None else height)
        self.crop_top = float(crop_top)
        self.cx = width / 2.0
        self.f = FOCAL_FRACTION * width
        self.set_horizon(horizon)

    def set_horizon(self, fraction: float) -> None:
        self.horizon = fraction
        self.y_h = fraction * self.full_height - self.crop_top   # crop coordinates
        # nothing above this row can be a dash we are allowed to use: it is
        # either beyond MAX_RANGE or above the horizon (furniture, walls)
        self.y_min = self.y_h + self.f / MAX_RANGE

    def inside(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        return (x >= 0) & (x <= self.width - 1) & (y >= self.y_min) & (y <= self.height - 1)

    def to_ground(self, x, y):
        dy = np.maximum(np.asarray(y, dtype=np.float64) - self.y_h, 1.0)
        return (np.asarray(x, dtype=np.float64) - self.cx) / dy, self.f / dy

    def to_image(self, X, Z):
        dy = self.f / np.maximum(np.asarray(Z, dtype=np.float64), 1e-3)
        return self.cx + np.asarray(X, dtype=np.float64) * dy, self.y_h + dy


# =============================================================================
# Perception data
# =============================================================================
@dataclass
class Dash:
    x: float                 # image position (work resolution)
    y: float
    w: int
    h: int
    area: int
    X: float                 # ground position
    Z: float
    ux: float                # unit vector along the dash, ground plane
    uz: float
    elong: float             # length / width in the ground plane (0 = unknown)
    contrast: float
    clipped: bool
    bottom: bool = False
    oriented: bool = False   # True when the dash axis (ux, uz) is trustworthy
    length: float = 0.0      # ground length (camera heights), 0 = unknown
    reachable: bool = True   # False = only reachable across curb / grass / sand


@dataclass
class Perception:
    work: np.ndarray                       # shrunken BGR frame (for drawing)
    dashes: list[Dash]                     # every accepted dash
    chain: list[Dash]                      # the dashes that form the path
    path: np.ndarray                       # (N,2) ground polyline X,Z (may include extrapolated points)
    target: tuple[float, float] | None     # pure-pursuit target, ground plane
    curvature: float                       # pure-pursuit curvature (+ = right)
    turn_ahead: float                      # heading change along the chain, rad (+ = right)
    contrast: float
    road_v: float
    white_mask: np.ndarray | None = None
    proc_ms: float = 0.0
    cam: GroundCamera | None = None
    paint_masks: dict | None = None        # {'curb'|'grass'|'sand': mask 0/255} (work resolution)
    rejects: list = field(default_factory=list)   # (x, y, reason) of dropped blobs
    hug_offset: float = 0.0                # path shift beside the dashes (+ = right of them)
    hug_phase: str = ""                    # racing line: 'out' before a corner, 'in' through it
    path_blocked: bool = False             # the curve the car would drive to the target crosses paint
    lead: float = 0.0                      # where the path leads: +1 right .. -1 left (sideways part of its direction)

    @property
    def n_chain(self) -> int:
        return len(self.chain)


# =============================================================================
# Perception
# =============================================================================
def _signed_angle(ax: float, az: float, bx: float, bz: float) -> float:
    """Angle from direction a to direction b in the ground plane (+ = to the right)."""
    dot = ax * bx + az * bz
    cross = bx * az - bz * ax
    return math.atan2(cross, dot)


def _offset_polyline(poly: np.ndarray, off: float) -> np.ndarray:
    """The curve running parallel to `poly`, `off` to its right (negative = left)."""
    seg = np.diff(poly, axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    tang = np.empty_like(poly)
    tang[0], tang[-1] = seg[0], seg[-1]
    if len(poly) > 2:
        tang[1:-1] = seg[:-1] + seg[1:]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    right = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    return poly + off * right


def _nearest_arclength(poly: np.ndarray) -> float:
    """Arc length along `poly` of its point nearest the car (the origin)."""
    best_d, best_s, s_acc = float("inf"), 0.0, 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        seg = float(np.hypot(*ab))
        t = float(np.clip(-(a @ ab) / max(seg * seg, 1e-9), 0.0, 1.0))
        d = float(np.hypot(*(a + ab * t)))
        if d < best_d:
            best_d, best_s = d, s_acc + t * seg
        s_acc += seg
    return best_s


def _point_along(poly: np.ndarray, s: float) -> tuple[float, float]:
    """Point at arc length `s` along `poly` (clamped to its ends)."""
    for a, b in zip(poly[:-1], poly[1:]):
        seg = float(np.hypot(*(b - a)))
        if s <= seg:
            p = a + (b - a) * (max(s, 0.0) / max(seg, 1e-9))
            return float(p[0]), float(p[1])
        s -= seg
    return float(poly[-1][0]), float(poly[-1][1])


def _dist_to_polyline(px: float, pz: float, poly: np.ndarray) -> float:
    if poly is None or len(poly) == 0:
        return 0.0
    if len(poly) == 1:
        return float(math.hypot(px - poly[0, 0], pz - poly[0, 1]))
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ap = np.array([px, pz]) - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-9)
    t = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return float(np.sqrt(((closest - np.array([px, pz])) ** 2).sum(axis=1)).min())


@dataclass
class PreparedFrame:
    work: np.ndarray            # the cropped, shrunk band the detector works on
    full_height: float          # height of the whole frame, in work pixels
    crop_top: float             # first kept row of the whole frame, in work pixels


def crop_top_fraction(width: int, height: int) -> float:
    """First image row (fraction of the height) the detector can ever use."""
    if CROP_TOP_FRACTION is not None:
        return float(CROP_TOP_FRACTION)
    work_h = height * WORK_WIDTH / float(width)
    # MAX_RANGE row at the highest possible horizon:  y = y_h + f / MAX_RANGE
    first = HORIZON_MIN * work_h + FOCAL_FRACTION * WORK_WIDTH / MAX_RANGE - CROP_MARGIN_PX
    return float(np.clip(first / work_h, 0.0, 0.95))


def prepare_frame(frame: np.ndarray) -> PreparedFrame:
    """Crop to the usable band and shrink to WORK_WIDTH (cropping first = less to shrink)."""
    h0, w0 = frame.shape[:2]
    scale = WORK_WIDTH / float(w0)
    top = int(round(h0 * crop_top_fraction(w0, h0)))
    work = cv2.resize(frame[top:], (WORK_WIDTH, int(round((h0 - top) * scale))), interpolation=cv2.INTER_AREA)
    return PreparedFrame(work, h0 * scale, top * scale)


class DashFinder:
    """Frame in, dash chain + pursuit target out."""

    def __init__(self, image_ops: CudaImageOps | None = None) -> None:
        self.image_ops = image_ops if image_ops is not None else CudaImageOps("cpu")
        self.cam: GroundCamera | None = None
        self.horizon = HORIZON_FRACTION
        self.road_v: float | None = None
        self.road_h: float | None = None        # learned hue of the road (OpenCV 0..179)
        self.prev_path: np.ndarray | None = None
        self._prev_path_age = 99
        self._hsv_s: np.ndarray | None = None    # slightly blurred HSV for the road tests
        self.rejects: list[tuple[float, float, str]] = []
        self._frame = 0
        self._paint_masks: dict = {}
        self._paint_block: np.ndarray | None = None
        self._lead = 0.0
        self._path_blocked = False
        self._paint_touch: dict = {}
        self._hug = 0.0                      # smoothed racing-line offset (+ = right of the dashes)
        self._hug_phase = ""
        self._free = 0.0                     # straight-road tolerance shift (+ = right of the dashes)
        self.line_mode = LINE_MODE
        self.turn_hint = 0.0                 # +1 / -1 = the car is clearly turning right / left (from the controller)

    @staticmethod
    def _chain_quality(chain: list[Dash]) -> float:
        """More dashes, evenly spaced, about one nominal period apart = better."""
        if len(chain) < 2:
            return float(len(chain))
        sp = []
        for a, b in zip(chain, chain[1:]):
            dist = math.hypot(b.X - a.X, b.Z - a.Z)
            sp.append(dist / max(1, int(round(dist / P))))
        sp = np.array(sp) / P
        return (len(chain) - 3.0 * float(np.std(sp) / max(float(np.mean(sp)), 1e-3))
                - 1.0 * abs(float(np.mean(sp)) - 1.0))

    # ------------------------------------------------------------------ api
    def set_horizon(self, fraction: float) -> None:
        self.horizon = float(fraction)
        if self.cam is not None:
            self.cam.set_horizon(self.horizon)
        self.prev_path = None

    def find(self, frame, want_mask: bool = False) -> Perception:
        """`frame`: a full camera frame, or a PreparedFrame from the camera thread."""
        t0 = time.perf_counter()
        prepared = frame if isinstance(frame, PreparedFrame) else prepare_frame(frame)
        work = prepared.work
        height, width = work.shape[:2]
        if self.cam is None or (self.cam.width, self.cam.height) != (width, height):
            self.cam = GroundCamera(width, height, self.horizon,
                                    full_height=prepared.full_height, crop_top=prepared.crop_top)
            self.prev_path = None
        cam = self.cam

        if self.image_ops.device == "cuda":
            hsv, self._hsv_s = self.image_ops.to_hsv(work)
        else:
            hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
            self._hsv_s = cv2.cvtColor(cv2.blur(work, (3, 3)), cv2.COLOR_BGR2HSV)
        self._update_road_model(hsv, cam)
        self._update_paint_masks(hsv)

        dashes, mask = self._candidates(work, hsv, cam, want_mask)
        chain = self._build_chain(dashes, cam)

        # Pitch tracking.  The car tips nose-up when it accelerates and nose-down
        # when it brakes or rides over a fold of the mat; the horizon then moves
        # by up to ~0.07 of the image height, which stretches or squeezes the
        # ground model.  Try a slightly higher and lower horizon and keep the one
        # whose dash chain is the most evenly spaced (the real dashes are).
        self._frame += 1
        if HORIZON_TRACKING and (len(chain) < 3 or self._frame % 5 == 0):
            base = cam.horizon
            best = (self._chain_quality(chain), base, dashes, mask, chain, self.rejects)
            for step in (-HORIZON_STEP, HORIZON_STEP):
                h = float(np.clip(base + step, HORIZON_MIN, HORIZON_MAX))
                if h == base:
                    continue
                cam.set_horizon(h)
                d2, m2 = self._candidates(work, hsv, cam, want_mask)
                c2 = self._build_chain(d2, cam)
                q2 = self._chain_quality(c2)
                if len(c2) >= 2 and q2 > best[0] + 0.3:
                    best = (q2, h, d2, m2, c2, self.rejects)
            _, h, dashes, mask, chain, self.rejects = best
            if len(chain) < 2:
                # nothing to measure against: drift back to the calibrated value
                h += float(np.clip(HORIZON_FRACTION - h, -0.01, 0.01))
            cam.set_horizon(h)
            self.horizon = h

        path, target, curvature, turn_ahead = self._pursuit(chain, cam)

        if len(chain) >= 2:
            self.prev_path = np.array([[d.X, d.Z] for d in chain])
            self._prev_path_age = 0
        else:
            self._prev_path_age += 1
            if self._prev_path_age > 8:
                self.prev_path = None

        contrast = float(np.mean([d.contrast for d in chain])) if chain else 0.0
        return Perception(
            work=work,
            dashes=dashes,
            chain=chain,
            path=path,
            target=target,
            curvature=curvature,
            turn_ahead=turn_ahead,
            contrast=contrast,
            road_v=float(self.road_v or 0.0),
            white_mask=mask,
            proc_ms=(time.perf_counter() - t0) * 1000.0,
            cam=cam,
            paint_masks=self._paint_masks,
            rejects=list(self.rejects),
            hug_offset=self._hug + self._free,
            hug_phase=self._hug_phase,
            path_blocked=self._path_blocked,
            lead=self._lead,
        )

    # ------------------------------------------------------------------ curbs
    def _update_paint_masks(self, hsv: np.ndarray) -> None:
        """Find red (curb), green (grass) and mustard (sand) paint once per frame.

        _paint_masks (for the display) keep only patches big enough to be real
        paint.  _paint_touch is each mask grown by CURB_TOUCH_PX, so a white
        blob overlapping it is touching that paint.
        """
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        raw = {
            "curb": ((h <= RED_HUE_LOW) | (h >= RED_HUE_HIGH)) & (s >= RED_SAT_MIN) & (v >= RED_VAL_MIN),
            "grass": (h >= GREEN_HUE_LOW) & (h <= GREEN_HUE_HIGH) & (s >= GREEN_SAT_MIN) & (v >= GREEN_VAL_MIN),
            "sand": (h >= SAND_HUE_LOW) & (h <= SAND_HUE_HIGH) & (s >= SAND_SAT_MIN) & (v >= SAND_VAL_MIN),
        }
        k = 2 * CURB_TOUCH_PX + 1
        self._paint_masks, self._paint_touch = {}, {}
        block = np.zeros(hsv.shape[:2], np.uint8)
        for name, m in raw.items():
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(count, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= RED_MIN_AREA
            mask = keep[labels].astype(np.uint8)
            self._paint_masks[name] = mask * 255
            self._paint_touch[name] = cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0
            block |= mask
        # what a route to a dash may not cross (grown 1 px so thin curbs are not missed)
        self._paint_block = cv2.dilate(block, np.ones((3, 3), np.uint8)) > 0

    def _touching_paint(self, blob: np.ndarray, x0: int, y0: int) -> str | None:
        """'curb' / 'grass' / 'sand' if this white blob touches that paint, else None."""
        h, w = blob.shape
        for name, touch in self._paint_touch.items():
            if np.any(touch[y0:y0 + h, x0:x0 + w] & blob):
                return name
        return None

    def _update_road_model(self, hsv: np.ndarray, cam: GroundCamera) -> None:
        """Brightness and hue of the road, learned from the bottom of the picture.

        Everything is relative to these, so auto-exposure / white-balance drift
        does not matter.
        """
        row = max(0, int(cam.full_height * 0.72 - cam.crop_top))   # 72% down the FULL frame
        lower = hsv[row::2, ::2].reshape(-1, 3)
        v = lower[:, 2].astype(np.float32)
        ref = float(np.percentile(v, 35))
        self.road_v = ref if self.road_v is None else 0.7 * self.road_v + 0.3 * ref
        sel = (v > 0.7 * self.road_v) & (v < 1.2 * self.road_v) & (lower[:, 1] > 50)
        if int(sel.sum()) > 50:
            hue = float(np.median(lower[sel, 0]))
            self.road_h = hue if self.road_h is None else 0.8 * self.road_h + 0.2 * hue

    def _sample(self, X, Z) -> np.ndarray:
        """HSV pixels (N, 3) at the visible ones of the ground points (X, Z)."""
        cam = self.cam
        xs, ys = cam.to_image(np.asarray(X, np.float64), np.asarray(Z, np.float64))
        xi = np.round(np.atleast_1d(xs)).astype(int)
        yi = np.round(np.atleast_1d(ys)).astype(int)
        valid = (xi >= 0) & (xi < cam.width) & (yi >= int(cam.y_h) + 2) & (yi < cam.height)
        return self._hsv_s[yi[valid], xi[valid]].astype(np.int32)

    def _road_fraction(self, X, Z) -> float | None:
        """Share of ground points (X, Z) that look like road; None if none is visible.

        Road = not bright (not a white line, curb, sand, yellow crossing, water)
        and, if it is coloured at all, the road's own hue (not red / yellow /
        green).  Black crossing squares pass this test, but their yellow
        neighbours do not, so a crossing never looks like plain road.
        The brightness limit is loose on purpose: the lighting across the mat
        easily varies by 1.2-1.4x, and the test only has to tell road from
        things that are MUCH brighter or a different colour.
        """
        px = self._sample(X, Z)
        if len(px) == 0:
            return None
        good = px[:, 2] < ROAD_V_MAX * max(float(self.road_v or 0.0), 20.0)
        if self.road_h is not None:
            dh = np.abs(px[:, 0] - self.road_h)
            dh = np.minimum(dh, 180 - dh)
            good &= ~((px[:, 1] > 70) & (dh > ROAD_HUE_TOL))
        return float(good.mean())

    def _sides_are_road(self, mx: float, mz: float, ux: float, uz: float) -> bool:
        """A centre dash has road on BOTH sides.  A solid edge line has curb,
        sand, grass or the mat border on one side, so it fails here."""
        nx, nz = uz, -ux
        along = np.array([-0.15, 0.0, 0.15]) * P
        for s in (-1.0, 1.0):
            frac = self._road_fraction(
                mx + ux * along + s * ROAD_SIDE_OFFSET * nx,
                mz + uz * along + s * ROAD_SIDE_OFFSET * nz,
            )
            if frac is not None and frac < ROAD_OK_FRACTION:
                return False
        return True

    def _gap_is_road(self, a: Dash, b: Dash, n: int) -> bool:
        """Between two consecutive centre dashes there is a dark road gap.

        * A solid line broken into pieces by the threshold has a whitish gap:
          darker than the white threshold, but clearly brighter than the road
          right beside it.  Hence the RELATIVE test (gap vs. its neighbours),
          which does not care about lighting gradients across the mat.
        * A link that jumps to another road segment crosses sand, curb, a
          crossing or grass: the ABSOLUTE road test fails.
        n = number of periods between a and b (2 = one dash missed; then each
        of the two gaps is checked, never the missed dash itself).
        """
        dx_img, dy_img = b.x - a.x, b.y - a.y
        if math.hypot(dx_img, dy_img) / n < 8.0:
            return True          # gap is 1-2 pixels in the image: cannot tell
        vx, vz = b.X - a.X, b.Z - a.Z
        length = math.hypot(vx, vz) or 1.0
        nx, nz = vz / length, -vx / length
        ts = (np.arange(n) + 0.5) / n
        lat = np.array([-0.05, 0.0, 0.05]) * P
        X = (a.X + vx * ts[:, None] + nx * lat[None, :]).ravel()
        Z = (a.Z + vz * ts[:, None] + nz * lat[None, :]).ravel()
        frac = self._road_fraction(X, Z)
        if frac is not None and frac < ROAD_OK_FRACTION:
            return False
        gap = self._sample(X, Z)
        side_lat = np.array([-GAP_SIDE_OFFSET, GAP_SIDE_OFFSET])
        side = self._sample(
            (a.X + vx * ts[:, None] + nx * side_lat[None, :]).ravel(),
            (a.Z + vz * ts[:, None] + nz * side_lat[None, :]).ravel(),
        )
        if len(gap) and len(side):
            if float(np.median(gap[:, 2])) > GAP_REL_MAX * float(np.median(side[:, 2])) + 6.0:
                return False     # the "gap" is lighter than the road beside it
        return True

    # ----------------------------------------------------------- candidates
    def _candidates(self, work, hsv, cam: GroundCamera, want_mask: bool):
        height, width = work.shape[:2]
        sat = hsv[..., 1]
        val = hsv[..., 2]
        road_v = self.road_v
        lo_thr = max(115.0, 1.40 * road_v)
        hi_thr = max(160.0, 1.80 * road_v)

        white_lo = ((val > lo_thr) & (sat < WHITE_SATURATION_MAX)).astype(np.uint8)
        white_hi = (val > hi_thr) & (sat < WHITE_SATURATION_MAX)
        count, labels, stats, cents = cv2.connectedComponentsWithStats(
            white_lo, connectivity=8
        )
        has_hi = np.bincount(labels[white_hi], minlength=count) > 0

        dashes: list[Dash] = []
        self.rejects = []     # (x, y, reason) of every dropped blob, for debugging

        def drop(reason: str) -> None:
            self.rejects.append((float(cents[k][0]), float(cents[k][1]), reason))
        max_area = 0.03 * width * height
        for k in range(1, count):
            bx, by, bw, bh, area = (int(v) for v in stats[k])
            cy = float(cents[k][1])
            # by < y_min: the blob reaches past MAX_RANGE or above the horizon
            # (furniture, walls, the far side of the mat).  Its true length
            # cannot be measured, so it is never a usable dash.
            if area < 6 or area > max_area or not has_hi[k]:
                continue
            if by < cam.y_min:
                drop("range")
                continue
            if bw > 0.35 * width:
                drop("wide")
                continue
            # touching the left/right edge: maybe a long line leaving the frame
            if bx <= 0 or bx + bw >= width:
                drop("edge")
                continue
            bottom = by + bh >= height - 1

            m = max(3, int(0.7 * min(bw, bh)))
            x0, y0 = max(0, bx - m), max(0, by - m)
            x1, y1 = min(width, bx + bw + m), min(height, by + bh + m)
            blob = labels[y0:y1, x0:x1] == k
            blob_u8 = blob.astype(np.uint8)
            outer = cv2.dilate(blob_u8, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
            inner = cv2.dilate(blob_u8, np.ones((3, 3), np.uint8))
            ring = (outer > 0) & (inner == 0)
            if ring.sum() < 8:
                drop("ring")
                continue
            sub_val = val[y0:y1, x0:x1]
            blob_v = float(np.median(sub_val[blob]))
            ring_v = sub_val[ring]
            ring_med = float(np.median(ring_v))
            contrast = blob_v / max(ring_med, 1.0)
            if contrast < MIN_CONTRAST or float(np.percentile(ring_v, 85)) > 0.88 * blob_v:
                drop("contrast")
                continue
            # white TOUCHING red / green / mustard paint: curb stripe, edge line
            # along a curb, grass or sand border.  Any road in between = keep it.
            paint = self._touching_paint(blob, x0, y0)
            if paint is not None:
                drop(paint)
                continue

            ys, xs = np.nonzero(blob)
            gx, gz = cam.to_ground(xs + x0 + 0.5, ys + y0 + 0.5)
            mx, mz = float(gx.mean()), float(gz.mean())
            if mz > MAX_RANGE:
                drop("range")
                continue
            ux, uz, elong, length, thick = 0.0, 1.0, 0.0, 0.0, 0.0
            if area >= 12:
                cov = np.cov(np.vstack([gx, gz]))
                evals, evecs = np.linalg.eigh(cov)
                lam_small, lam_big = max(evals[0], 1e-9), max(evals[1], 1e-9)
                length = math.sqrt(12.0 * lam_big)
                thick = math.sqrt(12.0 * lam_small)
                elong = length / thick
                ux, uz = float(evecs[0, 1]), float(evecs[1, 1])
                if uz < 0:
                    ux, uz = -ux, -uz

            # how deep / wide one pixel is on the ground at this distance
            # too small for a dash at this distance? (a bottom-cut dash is partial: skip)
            if not bottom:
                expected = DASH_AREA * cam.f * cam.f / max(mz, 0.3 * P) ** 3
                if area < SIZE_MIN_FRACTION * expected:
                    drop("small")
                    continue

            row_depth = mz * mz / cam.f
            col_width = mz / cam.f
            oriented = False
            if mz <= SHAPE_RANGE or area >= 25:
                # close enough to measure: it must be SHORT and dash-shaped
                if area < 12:
                    drop("tiny")
                    continue                     # a near dash is never this small
                if length > DASH_LEN_MAX * P + row_depth:
                    drop("long")
                    continue                     # a solid line, not a short dash
                if thick > DASH_THICK_MAX * P + 2.0 * col_width:
                    drop("thick")
                    continue
                if not bottom and length < DASH_LEN_MIN * P:
                    drop("short")
                    continue
                if elong < (1.15 if bottom else 1.5):
                    drop("round")
                    continue
                oriented = True
            elif length > DASH_LEN_MAX * P + 2.0 * row_depth:
                drop("long")
                continue                         # far and small, but still too long

            if not self._sides_are_road(mx, mz, ux if oriented else 0.0, uz if oriented else 1.0):
                drop("sides")
                continue

            dashes.append(
                Dash(
                    x=float(cents[k][0]), y=cy, w=bw, h=bh, area=area,
                    X=mx, Z=mz, ux=ux, uz=uz, elong=elong,
                    contrast=contrast, clipped=bottom,
                    bottom=bottom, oriented=oriented, length=length,
                )
            )
        for d in dashes:
            d.reachable = self._reachable(d)
        mask = (white_lo * 255) if want_mask else None
        return dashes, mask

    def _reachable(self, d: Dash) -> bool:
        """Can the car drive straight to this dash without crossing off-road paint?

        Straight lines on the ground stay straight in the picture, so the route
        is the image line from the bottom centre (just in front of the car) to
        the dash.  Paint closer than REACH_SKIP to the start is ignored (0 = none).
        """
        if self._paint_block is None:
            return True
        cam = self.cam
        x0, y0 = cam.cx, cam.height - 1.0
        n = int(max(abs(d.x - x0), abs(d.y - y0))) + 1
        if n < 3:
            return True
        xs = np.linspace(x0, d.x, n)
        ys = np.linspace(y0, d.y, n)
        gx, gz = cam.to_ground(xs, ys)
        far_enough = np.hypot(gx - gx[0], gz - gz[0]) >= REACH_SKIP
        xi = np.clip(np.round(xs).astype(int), 0, cam.width - 1)
        yi = np.clip(np.round(ys).astype(int), 0, cam.height - 1)
        return not bool(np.any(self._paint_block[yi, xi] & far_enough))

    # ---------------------------------------------------------------- chain
    def _seed_score(self, d: Dash) -> float:
        score = -0.35 * d.Z / P - 0.6 * abs(d.X) / P
        if self.prev_path is not None:
            score -= 1.2 * _dist_to_polyline(d.X, d.Z, self.prev_path) / P
        score += 0.4 * min(d.contrast, 3.0) / 3.0
        if d.bottom:
            score -= 0.1
        return score

    def _links(self, st: dict, dashes: list[Dash]) -> list[tuple]:
        """Every valid next dash for the partial chain `st`, cheapest first."""
        cur = st["chain"][-1]
        period, prev_dir = st["period"], st["prev_dir"]
        link_max = math.radians(LINK_MAX_DEG)
        out = []
        for cand in dashes:
            if id(cand) in st["used"]:
                continue
            vx, vz = cand.X - cur.X, cand.Z - cur.Z
            dist = math.hypot(vx, vz)
            if dist < 1e-6:
                continue
            # exactly one period (or two, if one dash was missed)
            n = max(1, int(round(dist / period)))
            if n > 2:
                continue
            coarse = 1.0 + 0.15 * max(cand.Z / P - 2.0, 0.0)   # far = fewer pixels
            tol = LINK_TOL if prev_dir is not None else FIRST_LINK_TOL
            if abs(dist - n * period) > tol * period * coarse:
                continue
            ux, uz = vx / dist, vz / dist
            if prev_dir is None:
                bend = _signed_angle(0.0, 1.0, ux, uz)
                first_max = FIRST_LINK_TURN_DEG if bend * self.turn_hint > 0 else FIRST_LINK_MAX_DEG
                if abs(bend) > math.radians(first_max):
                    continue
                turn = 0.0
                ang_cost = 0.35 * abs(bend)
            else:
                turn = _signed_angle(prev_dir[0], prev_dir[1], ux, uz)
                bend = turn
                # the mat only has smooth 90-degree arcs: no sudden side-steps
                if abs(turn) > link_max * n:
                    continue
                if abs(st["total_turn"] + turn) > math.radians(CHAIN_TURN_MAX_DEG):
                    continue
                # right-then-left: we are hopping between two different lines
                if st["prev_turn"] * turn < 0 and min(abs(st["prev_turn"]), abs(turn)) > math.radians(ZIGZAG_DEG):
                    continue
                ang_cost = abs(turn) / n
            mis = 0.0
            ok = True
            for dd in (cur, cand):
                if dd.oriented:
                    ang = math.acos(min(1.0, abs(ux * dd.ux + uz * dd.uz)))
                    if ang > math.radians(DASH_AXIS_MAX_DEG):
                        ok = False
                        break
                    mis += ang
                elif abs(bend) > math.radians(20):
                    ok = False       # unmeasured dash: only as a gentle continuation
                    break
            if not ok:
                continue
            key = (id(cur), id(cand), n)
            if key not in self._gap_cache:
                self._gap_cache[key] = self._gap_is_road(cur, cand, n)
            if not self._gap_cache[key]:
                continue
            cost = 0.8 * abs(dist - n * period) / period + ang_cost + 0.5 * mis + 0.4 * (n - 1)
            out.append((cost, cand, ux, uz, dist, n, turn))
        out.sort(key=lambda o: o[0])
        return out

    @staticmethod
    def _extend(st: dict, link: tuple) -> dict:
        cost, nxt, ux, uz, dist, n, turn = link
        period = float(np.clip(0.6 * st["period"] + 0.4 * dist / n, 0.7 * P, 1.4 * P))
        prev_dir, total_turn, prev_turn = st["prev_dir"], st["total_turn"], st["prev_turn"]
        if prev_dir is not None:
            total_turn += turn
            prev_turn = turn
        # the next link is judged against THIS link's direction.  (Blending in
        # older directions lagged behind on tight mat corners -- ~36 deg per
        # dash -- so the next link looked like 50 deg and the chain stopped
        # after 3 dashes.)
        prev_dir = (ux, uz)
        return {"chain": st["chain"] + [nxt], "used": st["used"] | {id(nxt)}, "period": period,
                "prev_dir": prev_dir, "prev_turn": prev_turn, "total_turn": total_turn,
                "cost": st["cost"] + cost}

    def _grow(self, seed: Dash, dashes: list[Dash]):
        """Best chain from `seed`: beam search over the next-dash choices."""
        def value(st: dict) -> float:
            return len(st["chain"]) - 0.7 * st["cost"]

        start = {"chain": [seed], "used": {id(seed)}, "period": P, "prev_dir": None,
                 "prev_turn": 0.0, "total_turn": 0.0, "cost": 0.0}
        best, beam = start, [start]
        while beam and len(beam[0]["chain"]) < MAX_CHAIN:
            grown = [self._extend(st, link)
                     for st in beam for link in self._links(st, dashes)[:CHAIN_BRANCH]]
            if not grown:
                break
            grown.sort(key=value, reverse=True)
            beam = grown[:CHAIN_BEAM]
            if value(beam[0]) > value(best):
                best = beam[0]
        return best["chain"], best["cost"]

    def _build_chain(self, dashes: list[Dash], cam: GroundCamera) -> list[Dash]:
        self._gap_cache: dict = {}            # road-gap test per (dash, dash, periods), this frame
        # only measured (oriented) dashes may start a chain
        # only measured (oriented) dashes the car can reach on the road may start a chain
        seeds = [d for d in dashes if d.Z <= SEED_RANGE and d.oriented and d.reachable]
        if self.prev_path is not None:
            # the path cannot jump sideways between two frames
            gate = PREV_PATH_GATE + 0.25 * P * self._prev_path_age
            near_prev = [d for d in seeds if _dist_to_polyline(d.X, d.Z, self.prev_path) <= gate]
            if near_prev or self._prev_path_age <= 2:
                seeds = near_prev
        seeds = sorted(seeds, key=self._seed_score, reverse=True)[:6]
        best_chain: list[Dash] = []
        best_value = -1e9
        for seed in seeds:
            chain, cost = self._grow(seed, dashes)
            value = 1.0 * len(chain) - 0.7 * cost + 1.0 * self._seed_score(seed)
            if self.turn_hint and len(chain) >= 2:
                # where does this chain lead: toward the side the car is turning, or back?
                dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
                lead = dx / (math.hypot(dx, dz) or 1.0)                 # +1 = leads right
                value += TURN_HINT_WEIGHT * lead * self.turn_hint
            if value > best_value:
                best_value, best_chain = value, chain
        if len(best_chain) == 1:
            # a lone dash is only trusted if it continues the last good path
            d = best_chain[0]
            if self.prev_path is None or _dist_to_polyline(d.X, d.Z, self.prev_path) > 0.6 * P:
                return []
        return best_chain

    # ----------------------------------------------------- calibration help
    def estimate_horizon(self, chain: list[Dash]):
        """Measure the horizon from >= 4 consecutive dashes on a STRAIGHT.

        Flat ground: Z = f / (y - y_h).  Evenly spaced dashes therefore have
        evenly spaced 1/(y - y_h); search the y_h for which that is most true.
        Returns (horizon_fraction, period_in_camera_heights, fit_error) or None.
        """
        if self.cam is None or len(chain) < 4:
            return None
        ys = np.array(sorted((d.y for d in chain), reverse=True))   # near -> far
        idx = np.arange(len(ys), dtype=np.float64)
        A = np.vstack([idx, np.ones_like(idx)]).T
        best = None
        cam = self.cam
        for yh in np.arange(0.35 * cam.full_height - cam.crop_top, ys.min() - 1.0, 0.25):
            inv = 1.0 / (ys - yh)
            coef, *_ = np.linalg.lstsq(A, inv, rcond=None)
            err = float(np.sum((inv - A @ coef) ** 2) / (np.sum((inv - inv.mean()) ** 2) + 1e-12))
            if best is None or err < best[0]:
                best = (err, yh, float(coef[0]))
        if best is None:
            return None
        err, yh, slope = best
        return (yh + cam.crop_top) / cam.full_height, cam.f * abs(slope), err

    # --------------------------------------------------------------- pursuit
    @staticmethod
    def _corner(chain: list[Dash]):
        """First corner along the dash chain: (direction +1 right / -1 left,
        distance from the car to where it starts, total bend in rad, its radius)
        or None."""
        if len(chain) < 3:
            return None
        pts = np.array([[d.X, d.Z] for d in chain])
        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        heads = np.arctan2(seg[:, 0], seg[:, 1])
        local = (np.diff(heads) + np.pi) % (2 * np.pi) - np.pi      # bend at pts[1..n-2], + = right
        total = float((heads[-1] - heads[0] + np.pi) % (2 * np.pi) - np.pi)
        if abs(total) < math.radians(HUG_START_DEG):
            return None
        sharp = np.nonzero((np.abs(local) >= math.radians(CORNER_LOCAL_DEG)) & (np.sign(local) == np.sign(total)))[0]
        k = int(sharp[0]) if len(sharp) else int(np.argmax(np.abs(local) * (np.sign(local) == np.sign(total))))
        dist = float(np.hypot(*pts[0]) + seg_len[:k + 1].sum())  # car -> corner start (pts[k+1])
        # radius of the corner = arc length / angle turned, over its bending part
        bending = (np.sign(local) == np.sign(total)) & (np.arange(len(local)) >= k)
        angle = float(np.abs(local[bending]).sum())
        arc = float(((seg_len[:-1] + seg_len[1:]) / 2.0)[bending].sum())
        radius = arc / angle if angle > 1e-6 else float("inf")
        return math.copysign(1.0, total), dist, abs(total), radius

    def _update_hug(self, chain: list[Dash]) -> None:
        """Racing line: outside before the corner, inside curb through it.

        A right corner far ahead puts the path LEFT of the dashes (set up wide);
        once its start is within TURN_IN_DIST the path jumps to the RIGHT of
        the dashes, against the inside curb, so the car turns in early and the
        corner becomes as straight as the road allows.  Left corners: mirrored.
        """
        corner = self._corner(chain)
        if corner is None:
            if len(chain) == 2:
                return              # two dashes say nothing about corners: hold the line
            want, self._hug_phase = 0.0, ""
        else:
            direction, dist, bend, radius = corner
            span = math.radians(HUG_FULL_DEG - HUG_START_DEG)
            mag = float(np.clip((bend - math.radians(HUG_START_DEG)) / span, 0.0, 1.0))
            if self.line_mode == "off":
                want, self._hug_phase = 0.0, ""
            elif dist > TURN_IN_DIST:
                if self.line_mode == "racing":
                    want, self._hug_phase = -direction * HUG_OUTSIDE * mag, "out"
                else:                           # "inside": no outside move, wait on the dashes
                    want, self._hug_phase = 0.0, "wait"
            else:
                inside = min(HUG_INSIDE, max(0.0, radius - HUG_MIN_RADIUS))   # keep the path drivable
                want, self._hug_phase = direction * inside * mag, "in"
        switching = want * self._hug < 0 or abs(want) > abs(self._hug)
        rate = HUG_ATTACK if switching else HUG_RELEASE
        self._hug += rate * (want - self._hug)

    def _arc_blocked(self, tx: float, tz: float, curvature: float) -> bool:
        """Does the curve the car would actually drive to the target (a circle
        arc leaving straight ahead) cross curb, grass or sand?  The straight
        line to the first dash can be clear while that curve cuts a corner."""
        cam = self.cam
        if cam is None or self._paint_block is None:
            return False
        chord = math.hypot(tx, tz)
        k = curvature
        if abs(k) < 1e-4:
            length = chord
        else:
            length = 2.0 * math.asin(float(np.clip(k * chord / 2.0, -1.0, 1.0))) / k
        s_arc = np.linspace(max(REACH_SKIP, 0.0), max(length, 0.0), 30)
        if abs(k) < 1e-4:
            X, Z = np.zeros_like(s_arc), s_arc
        else:
            X, Z = (1.0 - np.cos(k * s_arc)) / k, np.sin(k * s_arc) / k
        xs, ys = cam.to_image(X, np.maximum(Z, 1e-3))
        xi = np.round(np.atleast_1d(xs)).astype(int)
        yi = np.round(np.atleast_1d(ys)).astype(int)
        valid = (Z > 0.05) & (xi >= 0) & (xi < cam.width) & (yi >= int(cam.y_h) + 2) & (yi < cam.height)
        return bool(np.any(self._paint_block[yi[valid], xi[valid]]))

    def _pursuit(self, chain: list[Dash], cam: GroundCamera):
        empty = np.zeros((0, 2))
        self._path_blocked = False
        self._lead = 0.0
        if len(chain) >= 2:
            dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
            self._lead = dx / (math.hypot(dx, dz) or 1.0)
        elif chain and chain[0].oriented:
            self._lead = chain[0].ux
        # heading change along the real dashes (+ = the path bends right)
        turn = 0.0
        if len(chain) >= 3:
            v0 = (chain[1].X - chain[0].X, chain[1].Z - chain[0].Z)
            v1 = (chain[-1].X - chain[-2].X, chain[-1].Z - chain[-2].Z)
            turn = math.atan2(v1[0], v1[1]) - math.atan2(v0[0], v0[1])
            turn = (turn + math.pi) % (2 * math.pi) - math.pi
        self._update_hug(chain)
        if not chain:
            return empty, None, 0.0, 0.0
        pts = [(d.X, d.Z) for d in chain]
        if len(pts) == 1:
            d = chain[0]
            ux, uz = (d.ux, d.uz) if d.oriented else (0.0, 1.0)
            if uz < 0.15 and abs(ux) < 0.15:
                ux, uz = 0.0, 1.0
            pts.append((d.X + ux * P, d.Z + uz * P))
        poly = np.array(pts, dtype=np.float64)

        # extend backwards toward the car so a lateral offset is seen at once
        seg = poly[1] - poly[0]
        seg_len = float(np.hypot(*seg)) or 1.0
        direction = seg / seg_len
        if direction[1] > 0.2 and poly[0, 1] > 0.9 * P:
            back = (poly[0, 1] - 0.8 * P) / direction[1]
            back = min(back, 0.85 * P)
            poly = np.vstack([poly[0] - direction * back, poly])

        # straights: being up to STRAIGHT_TOLERANCE beside the dashes is fine.
        # Shift the path so it runs through the car (within that tolerance):
        # then steering only keeps the car PARALLEL to the path.
        if self._hug_phase == "" and len(chain) >= 2 and abs(turn) < math.radians(HUG_START_DEG):
            zs = np.array([d.Z for d in chain])
            xs = np.array([d.X for d in chain])
            slope, at_car = np.polyfit(zs, xs, 1)                    # path: X = at_car + slope * Z
            want = float(np.clip(-at_car, -STRAIGHT_TOLERANCE, STRAIGHT_TOLERANCE))
            self._free += STRAIGHT_FOLLOW * (want - self._free)
        else:
            self._free += HUG_RELEASE * (0.0 - self._free)           # corners: racing line only

        # the path the car follows: the dashes, shifted by the racing line
        offset = self._hug + self._free
        if abs(offset) > 1e-3:
            poly = _offset_polyline(poly, offset)

        # pure-pursuit target: first crossing of the lookahead circle
        radius = np.hypot(poly[:, 0], poly[:, 1])
        target = tuple(poly[-1])
        if radius[0] >= LOOKAHEAD:
            # the whole path is beyond the lookahead (e.g. a row of dashes running
            # sideways across the picture): aim where to JOIN it -- the point
            # nearest the car, plus JOIN_AHEAD further along the path -- not at
            # its first dash (for a row leading right that is its LEFT end)
            target = _point_along(poly, _nearest_arclength(poly) + JOIN_AHEAD)
        else:
            for i in range(len(poly) - 1):
                if radius[i] < LOOKAHEAD <= radius[i + 1]:
                    a, b = poly[i], poly[i + 1]
                    d = b - a
                    qa = float(d @ d)
                    qb = 2.0 * float(a @ d)
                    qc = float(a @ a) - LOOKAHEAD ** 2
                    disc = max(qb * qb - 4 * qa * qc, 0.0)
                    t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 1e-9 else 0.0
                    t = float(np.clip(t, 0.0, 1.0))
                    target = tuple(a + d * t)
                    break
        tx, tz = target
        curvature = 2.0 * tx / max(tx * tx + tz * tz, (0.5 * P) ** 2)
        self._path_blocked = self._arc_blocked(tx, tz, curvature)
        return poly, (float(tx), float(tz)), float(curvature), float(turn)


# =============================================================================
# Controller (vision result -> steering / throttle) with lost-line handling
# =============================================================================
@dataclass
class Command:
    steering: int = CENTER
    throttle: int = THROTTLE_STOP
    state: str = "DISARMED"
    detail: str = ""


class LapController:
    def __init__(self) -> None:
        self.armed = False
        self.gain = STEER_GAIN
        self.manual_trim = DEFAULT_TRIM  # manual steering trim / bias (offset in ticks from keys < and >)
        self.speed_shift = DEFAULT_SPEED_SHIFT
        self.steady_speed = STEADY_SPEED  # True: same speed in turns as on straights
        self.turn_boost = float(TURN_BOOST)  # extra throttle at full lock (drag of turned wheels)
        self._joining = False             # steering against the turn only to join its continuation
        self.backup_enabled = BACKUP_ENABLED  # three-point turn when full lock is not enough
        self.backup_speed = BACKUP_SPEED_LEVEL  # reverse speed level (1x / 2x / 3x)
        self._backup: dict | None = None  # the running back-up manoeuvre
        self._backup_count = 0            # back-ups in a row without getting back on a path
        self._backup_end = -1e9
        self._lock_since: float | None = None   # when the wheels reached full lock this way
        self._lock_dir = 0.0
        self._search_since: float | None = None   # when SEARCH (nothing visible) began
        self._aim_bearing = 0.0           # direction of the current aiming point (rad, + = right)
        self._steer = 0.0                 # filtered steering, units from CENTER
        self._bend = 0.0                  # 0 = straight path, 1 = tight turn (smoothed)
        self.gain_factor = GAIN_STRAIGHT_FACTOR
        self.tight = False                # in a tight turn: full lock
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._last_target_side = 0.0      # sign of the last target bearing
        self._turn_memory = 0.0           # -1 = was turning left ... +1 = right (smoothed steering)
        self._commit_dir = 0.0            # turn the car must finish after losing the line
        self._commit_since = 0.0
        self._commit_ok = 0               # frames following an allowed path while committed
        self._lost_since: float | None = None
        self._memory_at_loss = 0.0
        self._last_bearing = 0.0
        self._armed_at = 0.0
        self.steer_override = STEER_OVERRIDE   # full lock = STEER_OVERRIDE_TICKS (byte-limited)
        self.turn_trim = 0.0              # extra trim into the turn (gain at 100% only)

    # full-lock ticks each way, measured from straight-ahead (CENTER + trim).
    # Never more than the byte can carry, so the steering never "winds up"
    # past what the car receives (that would make it slow to straighten).
    def _lock(self) -> float:
        return float(STEER_OVERRIDE_TICKS if self.steer_override else STEER_LOCK_TICKS)

    @property
    def left_range(self) -> float:
        return min(self._lock(), float(CENTER + self.manual_trim))

    @property
    def right_range(self) -> float:
        return min(self._lock(), float(0xFF - (CENTER + self.manual_trim)))

    def steer_byte(self) -> int:
        """Steering byte for the current filtered steering, trim included."""
        straight = CENTER + self.manual_trim
        frac = abs(self._steer) / float(STEER_LOCK_TICKS)
        if self.gain >= GAIN_MAX - 1e-6 and frac >= TURN_TRIM_MIN:
            mag = min(1.0, (frac - TURN_TRIM_MIN) / max(TURN_TRIM_FULL - TURN_TRIM_MIN, 1e-6))
            self.turn_trim = math.copysign(TURN_TRIM_TICKS * mag, self._steer)
        else:
            self.turn_trim = 0.0
        self._steer = float(np.clip(self._steer, -self.left_range, self.right_range))
        value = int(round(straight + self._steer + self.turn_trim))
        value = clamp(value, int(straight - self.left_range), int(straight + self.right_range))
        return clamp(value, 0x00, 0xFF)

    # -------------------------------------------------------------- arming
    def arm(self, now: float) -> None:
        self.armed = True
        self._steer = 0.0
        self._bend = 0.0
        self._turn_memory = 0.0
        self._commit_dir = 0.0
        self._commit_ok = 0
        self._lost_since = None
        self._throttle = float(THROTTLE_STOP)
        self._last_seen = -1e9
        self._armed_at = now
        self._backup = None
        self._backup_count = 0
        self._backup_end = -1e9
        self._search_since = None

    def disarm(self) -> None:
        self.armed = False
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        self._backup = None

    # -------------------------------------------------------------- update
    def update(self, perc: Perception | None, now: float) -> Command:
        if not self.armed or perc is None:
            self._backup = None                    # disarmed / camera stalled: never keep reversing
            return self._decide(perc, now)
        if self._backup is not None:
            return self._backup_step(perc, now)
        cmd = self._decide(perc, now)
        if self.backup_enabled and self._should_back_up(cmd, now):
            return self._start_backup(perc, now)
        return cmd

    # ------------------------------------------------------------ back up
    def _should_back_up(self, cmd: Command, now: float) -> bool:
        """Back up only when the path it was turning on is COMPLETELY out of view."""
        if cmd.state != "SEARCH":                  # some of the path is still visible
            self._search_since = None
            if cmd.state == "TRACK":
                self._backup_count = 0             # back on a path
            return False
        if self._search_since is None:
            self._search_since = now
            return False
        direction = self._turn_direction()
        if (now - self._search_since < BACKUP_AFTER_SECONDS
                or now - self._backup_end < BACKUP_COOLDOWN_SECONDS
                or self._backup_count >= BACKUP_MAX_REPEATS
                or direction == 0.0):              # must know which turn to finish
            return False
        self._lock_dir = direction
        return True

    def reverse_throttle(self) -> int:
        """Reverse throttle byte for the current speed level."""
        return THROTTLE_STOP - BACKUP_SPEED_STEP * self.backup_speed

    def _start_backup(self, perc: Perception, now: float) -> Command:
        direction = self._lock_dir
        phases = [("stop", BACKUP_STOP_SECONDS, THROTTLE_STOP, -direction)]
        if BACKUP_DOUBLE_TAP:
            phases += [("brake", 0.12, self.reverse_throttle(), -direction), ("neutral", 0.12, THROTTLE_STOP, -direction)]
        phases += [("reverse", BACKUP_REVERSE_SECONDS, self.reverse_throttle(), -direction),
                   ("settle", BACKUP_SETTLE_SECONDS, THROTTLE_STOP, direction)]
        self._backup_count += 1
        self._backup = {"dir": direction, "start": now, "phases": phases}
        return self._backup_step(perc, now)

    def _backup_step(self, perc: Perception, now: float) -> Command:
        bk = self._backup
        t = now - bk["start"]
        for name, duration, throttle, side in bk["phases"]:
            if t < duration:
                want = self.right_range if side > 0 else -self.left_range
                self._steer += float(np.clip(want - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
                self._throttle = float(THROTTLE_STOP)
                turn = "right" if bk["dir"] > 0 else "left"
                return Command(self.steer_byte(), int(throttle), "BACKUP",
                               f"{name}: three-point turn to finish the {turn} turn (#{self._backup_count})")
            t -= duration
        # done: drive on, still finishing the same turn, starting from a stop
        direction = bk["dir"]
        self._backup = None
        self._backup_end = now
        self._search_since = None
        self._commit_dir, self._commit_since = direction, now
        self._turn_memory = direction
        self._last_target_side = direction
        self._last_seen = now
        self._throttle = float(THROTTLE_STOP)
        return self._decide(perc, now)

    def _decide(self, perc: Perception | None, now: float) -> Command:
        if not self.armed:
            return Command(CENTER, THROTTLE_STOP, "DISARMED", "press A to arm")
        if perc is None:
            self._steer *= 0.5
            self._throttle = float(THROTTLE_STOP)
            return Command(CENTER, THROTTLE_STOP, "NO FRAME", "camera stalled - stopped")

        if (perc.n_chain >= 2 and perc.target is not None
                and self._allowed(perc.curvature, now, lead=perc.lead, blocked=perc.path_blocked)
                and self._short_chain_ok(perc) and not self._switch_blocked(perc)):
            self._lost_since = None
            # steering AGAINST the turn only to join a path that continues it
            # (car cut inside): keep the turn memory and the commitment as they
            # are, so if the line drops again it still finishes THAT turn
            d = self._commit_dir if now - self._commit_since <= COMMIT_MAX_SECONDS else 0.0
            self._joining = (bool(d) and perc.curvature * d < -COMMIT_COUNTER_CURV
                             and perc.lead * d >= -LEAD_TOLERANCE)
            if self._commit_dir and not self._joining:
                self._commit_ok += 1
                if self._commit_ok >= COMMIT_RELEASE_FRAMES:
                    self._commit_dir = 0.0         # turn finished: back on a path
            return self._track(perc, now)          # a path: follow it

        # no usable path this frame
        self._commit_ok = 0
        if self._lost_since is None:
            self._lost_since = now
            self._memory_at_loss = self._turn_memory
        if (not self._commit_dir and now - self._lost_since >= COMMIT_AFTER_SECONDS
                and abs(self._memory_at_loss) >= COMMIT_MIN):
            self._commit_dir = math.copysign(1.0, self._memory_at_loss)
            self._commit_since = now
        recover = self._recover(perc, now)
        if recover is not None:
            return recover
        seek = self._seek(perc, now)
        if seek is not None:
            return seek                            # no path, but a reachable dash: go to it
        return self._lost(now)                     # nothing: coast, then keep turning

    def turn_hint(self, now: float) -> float:
        """+1 / -1 while the car is clearly turning right / left (or finishing a
        committed turn), else 0.  Given to the DashFinder each frame."""
        if self._commit_dir and now - self._commit_since <= COMMIT_MAX_SECONDS:
            return self._commit_dir
        if abs(self._turn_memory) >= COMMIT_MIN:
            return math.copysign(1.0, self._turn_memory)
        return 0.0

    def _switch_blocked(self, perc: Perception) -> bool:
        """A path that would make the car swing the OTHER way than it has been
        turning, along a curve that crosses curb / grass / sand, is refused.
        (Paths continuing the current turn are not checked: in a tight turn
        the curve to the aiming point legitimately clips the inside curb.)"""
        if not perc.path_blocked or abs(self._turn_memory) < TURN_MEMORY_MIN:
            return False
        # "the other way" = asks for more opposite steering than a straight
        # after the turn would (COMMIT_COUNTER_CURV)
        return perc.curvature * math.copysign(1.0, self._turn_memory) < -COMMIT_COUNTER_CURV

    def _short_chain_ok(self, perc: Perception) -> bool:
        """A 2-dash chain that needs steering back against a clear turn is not
        trusted -- unless it leads the way the car is turning (see LEAD_TOLERANCE)."""
        if perc.n_chain > SHORT_CHAIN or abs(self._turn_memory) < COMMIT_MIN:
            return True
        direction = math.copysign(1.0, self._turn_memory)
        if perc.lead * direction >= -LEAD_TOLERANCE and not perc.path_blocked:
            return True
        return perc.curvature * direction >= -COMMIT_COUNTER_CURV_DASH

    def _allowed(self, curvature: float, now: float, direction: float | None = None,
                 limit: float = COMMIT_COUNTER_CURV, lead: float | None = None,
                 blocked: bool = False) -> bool:
        """While finishing a turn, accept a path / dash if reaching it needs
        (almost) no steering back -- or if it LEADS the way the car is turning
        (or straight on) and the way to it crosses no paint."""
        if direction is None:
            if not self._commit_dir or now - self._commit_since > COMMIT_MAX_SECONDS:
                return True
            direction = self._commit_dir
        if not direction:
            return True
        if curvature * direction >= -limit:
            return True
        return lead is not None and lead * direction >= -LEAD_TOLERANCE and not blocked

    def _seek_direction(self, now: float) -> float:
        """The turn a lone dash must agree with: the committed turn, or -- right
        after losing the line, before committing -- the way the car was turning."""
        if self._commit_dir and now - self._commit_since <= COMMIT_MAX_SECONDS:
            return self._commit_dir
        if self._lost_since is not None and now - self._lost_since < COMMIT_AFTER_SECONDS                 and abs(self._memory_at_loss) >= COMMIT_MIN:
            return math.copysign(1.0, self._memory_at_loss)
        return 0.0

    def _commit_note(self) -> str:
        if not self._commit_dir:
            return ""
        return f"  [finishing {'right' if self._commit_dir > 0 else 'left'} turn]"

    def _seek(self, perc: Perception, now: float) -> Command | None:
        """The line is lost but a dash is visible: steer toward it until more appear."""
        def curv(q: Dash) -> float:
            return 2.0 * q.X / max(q.X * q.X + q.Z * q.Z, (0.5 * P) ** 2)

        # reachable on the road, and (when finishing a turn) on the turning side
        direction = self._seek_direction(now)
        options = [q for q in (perc.chain if perc.n_chain == 1 else perc.dashes)
                   if q.reachable and (self._allowed(curv(q), now, direction, COMMIT_COUNTER_CURV_DASH)
                                       or (q.oriented and direction and q.ux * direction >= LEAD_MIN_DASH))]
        if not options:
            return None
        d = min(options, key=lambda q: math.hypot(q.X, q.Z))       # the nearest one
        self._aim_bearing = math.atan2(d.X, max(d.Z, 0.1))
        curvature = curv(d)
        if direction != 0.0:
            # in a turn trying to re-find the path: turn as hard as possible
            lock = self.right_range if direction > 0 else -self.left_range
            self._steer = float(lock)
        else:
            desired = float(np.clip(self.gain * GAIN_TURN_FACTOR * curvature, -self.left_range, self.right_range))
            target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
            self._steer += float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        turn_creep = THROTTLE_STOP + ((THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift) * self._turn_fraction()
        creep = max(turn_creep, THROTTLE_STOP + 6) + self._turn_boost()
        if creep > self._throttle:
            self._throttle = min(creep, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = creep
        self._last_seen = now
        if abs(d.X) > 0.2 * P:
            self._last_target_side = math.copysign(1.0, d.X)
        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        self._turn_memory += TURN_MEMORY_RATE * (frac - self._turn_memory)
        side = "right" if d.X > 0.2 * P else "left" if d.X < -0.2 * P else "ahead"
        return Command(self.steer_byte(), clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF), "SEEK",
                       f"line lost - going to the dash {side} ({math.hypot(d.X, d.Z) / P:.1f}P away)"
                       + self._commit_note())

    # ------------------------------------------------------------- recovery
    def _turn_direction(self) -> float:
        """+1 / -1 if the car was clearly turning right / left, else 0."""
        if self._commit_dir:
            return self._commit_dir
        if abs(self._turn_memory) >= TURN_MEMORY_MIN:
            return math.copysign(1.0, self._turn_memory)
        return 0.0

    @staticmethod
    def _sideways(near: list[Dash]) -> bool:
        """Do these dashes lie across the car's path (the line runs sideways)?"""
        lim = math.sin(math.radians(RECOVER_SIDEWAYS_DEG))
        if len(near) == 2:
            vx, vz = near[1].X - near[0].X, near[1].Z - near[0].Z
            length = math.hypot(vx, vz)
            if length > 1e-6 and abs(vx) / length >= lim:
                return True
        return any(d.oriented and abs(d.ux) >= lim for d in near)

    def _recover(self, perc: Perception, now: float) -> Command | None:
        """Full lock when only 1-2 SIDEWAYS dashes are left at the bottom of the picture."""
        if perc.n_chain:
            if perc.n_chain > 2 or any(d.Z > RECOVER_RANGE for d in perc.chain):
                return None                  # the path ahead is visible: normal tracking
            near = list(perc.chain)
        else:
            near = [d for d in perc.dashes if d.Z <= RECOVER_RANGE]
            if not 1 <= len(near) <= 2:
                return None
        # Dashes detected further on, straight ahead of the near ones, mean the
        # path IS visible (just not chained this frame, e.g. at the finish
        # line): no full lock.  Dashes off to the side (the other leg of a
        # U-turn, a parallel road) do not count.
        near_x = float(np.mean([d.X for d in near]))
        near_z = max(d.Z for d in near)
        for d in perc.dashes:
            if d.Z > RECOVER_RANGE and abs(d.X - near_x) <= RECOVER_CORRIDOR and d.Z - near_z <= 3.0 * P:
                return None
        if self._sideways(near):
            # e.g. turning right, the path ran out and the dashes now cross in
            # front: they are the line we are standing on -- keep turning right
            direction = self._turn_direction()
            why = "sideways dashes, keep turning"
            if direction == 0.0:
                mean_x = float(np.mean([d.X for d in near]))
                if abs(mean_x) >= RECOVER_DEADBAND:
                    direction, why = math.copysign(1.0, mean_x), "sideways dashes on that side"
                else:
                    direction, why = self._last_target_side, "sideways dashes, last side seen"
        else:
            return None                      # not sideways: SEEK steers toward it
        if direction == 0.0:
            return None

        lock = self.right_range if direction > 0 else -self.left_range
        want = RECOVER_LOCK_FRACTION * lock
        self._steer = float(want)  # turn as hard as possible: full lock immediately
        turn_creep = THROTTLE_STOP + ((THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift) * self._turn_fraction()
        creep = max(turn_creep, THROTTLE_STOP + 6) + self._turn_boost()
        if creep > self._throttle:
            self._throttle = min(creep, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = creep
        self._last_seen = now
        self._last_target_side = direction   # if the dashes vanish too, SEARCH goes the same way
        self._turn_memory = direction
        n = len(near)
        return Command(
            self.steer_byte(), clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF), "RECOVER",
            f"full {'right' if direction > 0 else 'left'}: {why} ({n} near dash{'es' if n != 1 else ''})"
            + self._commit_note(),
        )

    def _turn_fraction(self) -> float:
        """Speed in turns as a fraction of straight-road speed."""
        return 1.0 if self.steady_speed else TURN_SPEED_FRACTION

    def _turn_boost(self) -> float:
        """Extra throttle steps for the drag of turned wheels (see TURN_BOOST)."""
        rng = self.right_range if self._steer > 0 else self.left_range
        return self.turn_boost * min(1.0, abs(self._steer) / float(rng or 1))

    def _speed(self, perc: Perception) -> float:
        """0 = curve speed, 1 = straight speed."""
        k = abs(perc.curvature)
        s = (SPEED_SLOW_CURVATURE - k) / max(SPEED_SLOW_CURVATURE - SPEED_FAST_CURVATURE, 1e-6)
        s = float(np.clip(s, 0.0, 1.0))
        if abs(perc.turn_ahead) > math.radians(35):          # hairpin coming
            s = min(s, 0.0)
        elif abs(perc.turn_ahead) > math.radians(20):
            s = min(s, 0.4)
        if perc.n_chain < 2:
            s = min(s, 0.0)
        elif perc.n_chain == 2:
            s = min(s, 0.5)
        if perc.contrast < 1.9:
            s = min(s, 0.5)
        return s

    def _track(self, perc: Perception, now: float) -> Command:
        tx, tz = perc.target
        self._last_seen = now
        self._last_bearing = math.atan2(tx, max(tz, 0.1))
        self._aim_bearing = self._last_bearing
        if abs(self._last_bearing) > math.radians(12):
            self._last_target_side = math.copysign(1.0, self._last_bearing)

        # dynamic gain: how bent is the path ahead? (0 = straight, 1 = tight)
        bend_turn = abs(perc.turn_ahead) / math.radians(BEND_FULL_TURN_DEG)
        bend_curv = abs(perc.curvature) / BEND_FULL_CURVATURE
        bend = float(np.clip(max(bend_turn, bend_curv), 0.0, 1.0))
        rate = BEND_RISE if bend > self._bend else BEND_FALL
        self._bend += rate * (bend - self._bend)
        self.gain_factor = GAIN_STRAIGHT_FACTOR + self._bend * (GAIN_TURN_FACTOR - GAIN_STRAIGHT_FACTOR)

        desired = self.gain * self.gain_factor * perc.curvature
        same_way = perc.turn_ahead == 0.0 or perc.turn_ahead * perc.curvature > 0
        self.tight = self._bend >= TIGHT_BEND and abs(perc.curvature) >= TIGHT_MIN_CURV and same_way
        if self.tight:                     # tight turn: maximum steering, any gain
            desired = self.right_range if perc.curvature > 0 else -self.left_range
        desired = float(np.clip(desired, -self.left_range, self.right_range))
        target_steer = self._steer + STEER_SMOOTHING * (desired - self._steer)
        step = float(np.clip(target_steer - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
        self._steer += step

        # remember which way the car is ACTUALLY turning (its steering), for
        # finishing the turn / RECOVER / SEARCH if the line is lost
        # Clearly turning (past COMMIT_MIN of lock): remember the steering.  Only a
        # moderate correction (e.g. steering a little right to JOIN a path that
        # still leads left, after cutting inside a left turn): remember where the
        # PATH leads instead, so a lost line is still searched the right way.
        frac = self._steer / float(self.right_range if self._steer > 0 else self.left_range)
        if abs(frac) >= COMMIT_MIN or abs(perc.lead) < 0.3:
            sample = frac
        else:
            sample = float(np.clip(perc.lead, -1.0, 1.0))
        if not self._joining:
            self._turn_memory += TURN_MEMORY_RATE * (sample - self._turn_memory)

        s = self._speed(perc)
        # turns: TURN_SPEED_FRACTION of straight drive (s=0) .. 100% (s=1); steady speed: always 100%
        straight_drive = (THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift
        frac = self._turn_fraction()
        turn_speed_factor = frac + (1.0 - frac) * s
        want = THROTTLE_STOP + straight_drive * turn_speed_factor
        want = max(want, THROTTLE_STOP + 6) + self._turn_boost()
        if want > self._throttle:
            self._throttle = min(want, self._throttle + THROTTLE_RAMP_PER_FRAME)
        else:
            self._throttle = want
        steering = self.steer_byte()
        throttle = clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF)
        return Command(
            steering, throttle, "TRACK",
            f"{perc.n_chain} dash{'es' if perc.n_chain != 1 else ''}  "
            f"curv {perc.curvature:+.2f}  gain x{self.gain_factor:.2f}{' TIGHT' if self.tight else ''}  "
            f"line {perc.hug_phase or '-'} {'L' if perc.hug_offset < 0 else 'R'}{abs(perc.hug_offset) / P:.1f}P  "
            f"speed {s:.2f}",
        )

    def _lost(self, now: float) -> Command:
        lost_for = now - self._last_seen
        turn_dir = self._turn_direction()
        if turn_dir != 0.0:
            self._last_target_side = turn_dir   # keep turning the same way

        # Speed during turns is 85% of straight drive
        turn_creep = THROTTLE_STOP + ((THROTTLE_STRAIGHT - THROTTLE_STOP) + self.speed_shift) * self._turn_fraction()
        creep = max(turn_creep, THROTTLE_STOP + 6) + self._turn_boost()

        # In a turn where it lost the path: turn as hard as possible (full lock immediately)
        if self._last_target_side != 0.0:
            lock = self.right_range if self._last_target_side > 0 else -self.left_range
            self._steer = float(lock)
            self._throttle = min(self._throttle, creep)
            side = "right" if self._last_target_side > 0 else "left"
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "SEARCH",
                f"full lock {side}: turning as hard as possible to re-find path ({lost_for:.1f}s)" + self._commit_note(),
            )

        if lost_for <= COAST_SECONDS:
            self._throttle = min(self._throttle, creep)
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "COAST", f"line lost {lost_for:.2f}s",
            )
        if lost_for <= SEARCH_SECONDS:
            want = self._steer
            self._steer += float(np.clip(want - self._steer, -STEER_SLEW_PER_FRAME, STEER_SLEW_PER_FRAME))
            self._throttle = min(self._throttle, creep)
            return Command(
                self.steer_byte(),
                clamp(int(round(self._throttle)), THROTTLE_STOP, 0xFF),
                "SEARCH",
                f"turning straight until a path is found ({lost_for:.1f}s)" + self._commit_note(),
            )
        self._steer = 0.0
        self._throttle = float(THROTTLE_STOP)
        return Command(CENTER, THROTTLE_STOP, "LOST", "line lost - stopped; will resume if it reappears")


# =============================================================================
# Safe command sender (separate thread, stops the car if updates stop)
# =============================================================================
class SafeSender:
    def __init__(self, controller: CarController | None) -> None:
        self._car = controller
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._cmd = (CENTER, THROTTLE_STOP)
        self._stamp = 0.0
        self.last_sent = (CENTER, THROTTLE_STOP)
        self.link_error = False
        self._thread = threading.Thread(target=self._loop, name="car-heartbeat", daemon=True)
        if self._car is not None:
            self._thread.start()

    def set(self, steering: int, throttle: int) -> None:
        with self._lock:
            self._cmd = (steering, throttle)
            self._stamp = time.monotonic()

    def _loop(self) -> None:
        while not self._shutdown.is_set():
            with self._lock:
                fresh = time.monotonic() - self._stamp <= COMMAND_STALE_SECONDS
                steering, throttle = self._cmd if fresh else (CENTER, THROTTLE_STOP)
            try:
                self._car.send_drive(steering, throttle)
                self.last_sent = (steering, throttle)
            except OSError:
                self.link_error = True
            self._shutdown.wait(HEARTBEAT_SECONDS)

    def close(self) -> None:
        self._shutdown.set()
        if self._car is not None:
            self._thread.join(timeout=1.0)
            try:
                self._car.stop_and_center()
            finally:
                self._car.close()


# =============================================================================
# Camera: always hand over the newest frame
# =============================================================================
class LatestFrame:
    def __init__(self, source, prepare=None) -> None:
        # prepare: applied in the camera thread to every decoded frame (the
        # driver passes prepare_frame, so only the usable band is ever kept)
        self.prepare = prepare
        if isinstance(source, str) and source.startswith("rtsp"):
            # Low-latency stream settings (see the STREAM block at the top).
            # If OPENCV_FFMPEG_CAPTURE_OPTIONS is already set in the terminal
            # (e.g. TCP from the README), that wins -- printed so you can see it.
            if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
                print("Stream options from the environment:", os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"])
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = STREAM_OPTIONS
            # Decoder threads: OpenCV uses one per CPU core (16 here).  FFmpeg's
            # multi-threaded H.264 decoding holds back about one frame per extra
            # thread -- 15 frames is ~0.6 s at 25 fps.  One thread still decodes
            # 1080p ~4x faster than the car sends it.
            self.cap = cv2.VideoCapture(
                source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, STREAM_DECODE_THREADS]
            )
            print(f"Stream: decoder threads {self.cap.get(cv2.CAP_PROP_N_THREADS):.0f}, "
                  f"options {os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']}")
        else:
            self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self._running = True
        self.ended = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)

    def start(self) -> bool:
        if not self.cap.isOpened():
            return False
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            stamp = time.monotonic()
            if self.prepare is not None:
                frame = self.prepare(frame)
            with self._lock:
                self._frame, self._stamp, self._seq = frame, stamp, self._seq + 1

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None
            return self._frame, self._stamp, self._seq

    def release(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


# =============================================================================
# Drawing
# =============================================================================
SHOW = 2  # display scale over the work resolution


def draw_ground_grid(view: np.ndarray, cam: GroundCamera) -> None:
    """Calibration overlay.  On a straight, with the car centred on the dashes:
    the magenta line should sit on the far edge of the mat, the cyan rows should
    land on consecutive dashes, and the two outer columns on the solid edge lines."""
    w = view.shape[1]
    yh = int(cam.y_h * SHOW)
    cv2.line(view, (0, yh), (w - 1, yh), (255, 0, 255), 1)
    cv2.putText(view, f"horizon {cam.horizon:.3f}", (8, yh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
    ym = int(cam.y_min * SHOW)
    cv2.line(view, (0, ym), (w - 1, ym), (128, 0, 128), 1)          # MAX_RANGE cut-off
    for k in (1, 2, 3, 4):
        z = k * P
        xs, ys = cam.to_image(np.array([-1.3 * ROAD_HALF_WIDTH, 1.3 * ROAD_HALF_WIDTH]), np.array([z, z]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 255, 0), 1)
    xs, ys = cam.to_image(np.array([-ROAD_HALF_WIDTH, ROAD_HALF_WIDTH]), np.array([RECOVER_RANGE, RECOVER_RANGE]))
    cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 0, 255), 1)
    cv2.putText(view, "recover band", (int(xs[1] * SHOW) - 110, int(ys[1] * SHOW) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    for x in (-ROAD_HALF_WIDTH, 0.0, ROAD_HALF_WIDTH):
        xs, ys = cam.to_image(np.array([x, x]), np.array([0.6 * P, MAX_RANGE]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 160, 0), 1)


def draw_view(perc: Perception, cmd: Command, info: dict, grid: bool, show_mask: bool) -> np.ndarray:
    work = perc.work
    if show_mask and perc.white_mask is not None:
        base = cv2.cvtColor(perc.white_mask, cv2.COLOR_GRAY2BGR)
        base = cv2.addWeighted(base, 0.8, work, 0.2, 0)
    else:
        base = work
    view = cv2.resize(base, (work.shape[1] * SHOW, work.shape[0] * SHOW), interpolation=cv2.INTER_LINEAR)
    cam = perc.cam
    if grid and cam is not None:
        draw_ground_grid(view, cam)

    # off-road paint tinted and outlined (red curb, green grass, mustard sand);
    # white marks ignored because they touch it are crossed out in its colour
    paint_colour = {"curb": (0, 0, 255), "grass": (0, 255, 0), "sand": (0, 200, 255)}
    if perc.paint_masks:
        cut_row = int(cam.y_min * SHOW) if cam is not None else 0   # beyond range: not used
        tint = view.copy()
        outlines = []
        for name, mask in perc.paint_masks.items():
            if not mask.any():
                continue
            big = cv2.resize(mask, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
            big[:cut_row] = 0
            tint[big > 0] = paint_colour[name]
            outlines.append((big, paint_colour[name]))
        view[:] = cv2.addWeighted(view, 0.65, tint, 0.35, 0)
        for big, colour in outlines:
            contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, contours, -1, colour, 2)
    for x, y, reason in perc.rejects:
        if reason in paint_colour:
            cv2.drawMarker(view, (int(x * SHOW), int(y * SHOW)), paint_colour[reason], cv2.MARKER_TILTED_CROSS, 14, 2)

    chain_ids = {id(d) for d in perc.chain}
    for d in perc.dashes:
        chained = id(d) in chain_ids
        colour = (0, 255, 0) if chained else (0, 200, 255) if d.reachable else (150, 150, 150)
        r = max(4, int(max(d.w, d.h) * SHOW / 2) + 2)
        cv2.circle(view, (int(d.x * SHOW), int(d.y * SHOW)), r, colour, 2 if chained else 1)
    if cam is not None and len(perc.path) >= 2:
        xs, ys = cam.to_image(perc.path[:, 0], perc.path[:, 1])
        pts = np.stack([xs * SHOW, ys * SHOW], axis=1).astype(np.int32)
        cv2.polylines(view, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
    if cam is not None and perc.target is not None:
        tx, ty = cam.to_image(perc.target[0], perc.target[1])
        cv2.drawMarker(view, (int(tx * SHOW), int(ty * SHOW)), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)
        cv2.line(view, (view.shape[1] // 2, view.shape[0] - 1), (int(tx * SHOW), int(ty * SHOW)), (0, 0, 255), 1)

    # status text above the picture, keys + steering bar below it (the cropped
    # picture is short, so nothing is drawn over the road any more)
    w = view.shape[1]
    head = np.full((58, w, 3), 20, np.uint8)
    foot = np.full((58, w, 3), 20, np.uint8)
    colour = {"TRACK": (0, 255, 0), "COAST": (0, 220, 255), "SEARCH": (0, 165, 255),
              "LOST": (0, 0, 255), "NO FRAME": (0, 0, 255), "DISARMED": (200, 200, 200),
              "RECOVER": (255, 0, 255), "SEEK": (255, 255, 0), "BACKUP": (0, 128, 255)}.get(cmd.state, (255, 255, 255))
    cv2.putText(head, f"{cmd.state}  {cmd.detail}"[:92], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    gain_val = info.get('gain', 0)
    mult_str = f"({gain_val / GAIN_MAX:.0%})" if gain_val else ""
    trim_val = info.get('trim', 0)
    boost_val = info.get('turn_boost', TURN_BOOST)
    bkup_str = f" bkup {info.get('backup_speed', 0)}x" if info.get('backup') else ""
    cv2.putText(
        head,
        f"steer {cmd.steering:3d} thr {cmd.throttle:3d} gain {gain_val:.0f}{mult_str} "
        f"mode {info.get('line_mode', '-')}{' steady' if info.get('steady') else ''}"
        f" boost {boost_val:.0f}{bkup_str}"
        f"{' OVR' if info.get('override') else ''} trim {trim_val:+d} t{info.get('turn_trim', 0):+.0f} "
        f"spd {info.get('shift', 0):+d} {perc.proc_ms:.1f}ms {info.get('fps', 0):.0f}fps",
        (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
    )
    bar_c = w // 2
    cv2.rectangle(foot, (bar_c - 100, 44), (bar_c + 100, 54), (60, 60, 60), -1)
    straight = CENTER + int(trim_val)
    off = int((cmd.steering - straight) / float(STEER_LOCK_TICKS) * 100)
    cv2.rectangle(foot, (bar_c, 44), (bar_c + off, 54), (0, 200, 255), -1)
    cv2.putText(
        foot,
        "A(1) arm | X(2) stop | V(3) line | -(4)/=(5) spd | S(6) steady | [(7) ](8) gain | K(9) calib | 9(10)/0(11) rev | B(12) bkup",
        (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 235, 235), 1, cv2.LINE_AA,
    )
    cv2.putText(
        foot,
        "T boost (0/2/4/6) | < > trim | C center | N rst gain | G grid | O override | M mask | R rec | P snap | Q quit",
        (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (195, 195, 195), 1, cv2.LINE_AA,
    )
    return np.vstack([head, view, foot])


# =============================================================================
# Main
# =============================================================================
def run(args: argparse.Namespace) -> None:
    image_ops = CudaImageOps(getattr(args, "device", "auto"))
    if image_ops.device == "cuda":
        print("Image preprocessing: CUDA GPU 0; dash detection and steering remain on CPU.")
    else:
        print(f"Image preprocessing: CPU ({image_ops.reason}).")
    offline = args.video is not None
    source = args.video if offline else RTSP_URL
    camera = LatestFrame(source, prepare=prepare_frame) if not offline else None
    cap = None
    if offline:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    elif not camera.start():
        camera.release()
        raise RuntimeError(f"Could not open the car camera: {RTSP_URL}")

    car = None
    if not offline and not args.no_car:
        car = CarController()
        car.stop_and_center()
    sender = SafeSender(car)

    finder = DashFinder(image_ops)
    finder.line_mode = args.line
    controller = LapController()
    controller.steady_speed = args.steady_speed or STEADY_SPEED
    if args.turn_boost is not None:
        controller.turn_boost = max(0.0, args.turn_boost)
    controller.backup_enabled = BACKUP_ENABLED and not args.no_backup
    controller.steer_override = STEER_OVERRIDE or args.steer_override
    if offline:
        controller.arm(0.0)
    grid = False
    show_mask = False
    minimap = Minimap(
        period=P,
        road_half_width=ROAD_HALF_WIDTH,
        lookahead=LOOKAHEAD,
        recover_range=RECOVER_RANGE,
        center_steer=CENTER,
        steer_lock_ticks=STEER_LOCK_TICKS,
        throttle_stop=THROTTLE_STOP,
        window_name=MINIMAP_WINDOW_NAME,
        mode_label="White Dashes",
        show_paint_feedback=True,
    )
    writer = None
    log_file = None
    log_writer = None
    log_path = args.log
    if log_path is None and not offline:
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join("logs", f"mat_drive_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    if log_path:
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "t", "state", "steering", "throttle", "n_dashes", "n_candidates",
            "target_x", "target_z", "curvature", "turn_ahead_deg", "contrast", "road_v", "proc_ms", "hug_offset",
        ])
    out_path = args.out

    print("Mat lap drive ready." + ("  OFFLINE VIDEO TEST" if offline else "  Car is DISARMED."))
    if not offline:
        print("Click the video window, then A = arm, X/Space = stop, Q/Esc = quit.")
        print(f"Throttle straight/curve = {THROTTLE_STRAIGHT}/{THROTTLE_CURVE}; use +/- to change.")

    last_seq = -1
    last_frame_time = time.monotonic()
    frames = 0
    fps_t0 = time.monotonic()
    fps = 0.0
    sim_t = 0.0
    pending_keys = []
    try:
        while True:
            if offline:
                ok, frame = cap.read()
                if not ok:
                    break
                sim_t += 1.0 / fps_src
                now = sim_t
                age_ms = 0.0
            else:
                got = camera.latest()
                now = time.monotonic()
                if got is None or got[2] == last_seq:
                    if now - last_frame_time > FRAME_STALL_SECONDS and controller.armed:
                        cmd = controller.update(None, now)
                        sender.set(cmd.steering, cmd.throttle)
                    key = cv2.waitKey(2) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("x"), ord("X"), ord(" ")):
                        controller.disarm()
                        sender.set(CENTER, THROTTLE_STOP)
                    elif key != 255:
                        # Preserve controls received during a camera-frame gap
                        # and apply them as soon as the next frame is available.
                        pending_keys.append(key)
                    continue
                frame, stamp, last_seq = got
                last_frame_time = now
                age_ms = (now - stamp) * 1000.0

            # Handle controls before image analysis. This does not add work to
            # capture or alter the frame processing cadence.
            key = -1
            if not args.no_window:
                polled_key = cv2.waitKey(1) & 0xFF
                if polled_key != 255:
                    pending_keys.append(polled_key)
            if pending_keys:
                key = pending_keys.pop(0)
            if key in (ord("q"), 27):
                break
            if key in (ord("a"), ord("A")) and not offline:
                controller.arm(now)
            elif key in (ord("x"), ord("X"), ord(" ")):
                controller.disarm()
                sender.set(CENTER, THROTTLE_STOP)
            elif key in (ord("+"), ord("=")):
                controller.speed_shift = min(controller.speed_shift + 2, 30)
            elif key in (ord("-"), ord("_")):
                controller.speed_shift = max(controller.speed_shift - 2, -4)
            elif key == ord("]"):
                controller.gain = min(controller.gain * 1.1, GAIN_MAX)
                print(f"Gain: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%} of max)")
            elif key == ord("["):
                controller.gain = max(controller.gain / 1.1, 20.0)
                print(f"Gain: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%} of max)")
            elif key in (ord("9"), ord("0")):
                levels = BACKUP_SPEED_LEVELS
                k = levels.index(controller.backup_speed) + (1 if key == ord("0") else -1)
                controller.backup_speed = levels[max(0, min(len(levels) - 1, k))]
                print(f"Reverse speed: {controller.backup_speed}x "
                      f"(throttle {controller.reverse_throttle()})")
            elif key in (ord("n"), ord("N")):
                controller.gain = STEER_GAIN
                print(f"Gain reset to default: {controller.gain:.1f} ({controller.gain / GAIN_MAX:.0%})")
            elif key in (ord(","), ord("<")):
                controller.manual_trim -= 2
                print(f"Manual turn trim: {controller.manual_trim:+d} (steer left)")
            elif key in (ord("."), ord(">")):
                controller.manual_trim += 2
                print(f"Manual turn trim: {controller.manual_trim:+d} (steer right)")
            elif key in (ord("c"), ord("C")):
                controller.manual_trim = DEFAULT_TRIM
                print(f"Manual turn trim reset to {DEFAULT_TRIM:+d}")
            elif key in (ord("b"), ord("B")):
                controller.backup_enabled = not controller.backup_enabled
                print("Back-up (three-point turn):", "ON" if controller.backup_enabled else "OFF")
            elif key in (ord("s"), ord("S")):
                controller.steady_speed = not controller.steady_speed
                print("Steady speed in turns:", "ON" if controller.steady_speed else "OFF")
            elif key in (ord("t"), ord("T")):
                next_levels = [v for v in TURN_BOOST_LEVELS if v > controller.turn_boost]
                controller.turn_boost = float(next_levels[0] if next_levels else TURN_BOOST_LEVELS[0])
                print(f"Turn boost: {controller.turn_boost:.0f} (levels: {'/'.join(map(str, TURN_BOOST_LEVELS))})")
            elif key in (ord("o"), ord("O")):
                controller.steer_override = not controller.steer_override
                print(f"Steering override ({STEER_OVERRIDE_TICKS} ticks):", "ON" if controller.steer_override else "OFF",
                      f"-> full lock = bytes {int(CENTER + controller.manual_trim - controller.left_range)}"
                      f"..{int(CENTER + controller.manual_trim + controller.right_range)}")
            elif key in (ord("v"), ord("V"), ord("h"), ord("H")):
                k = LINE_MODES.index(finder.line_mode)
                finder.line_mode = LINE_MODES[(k + 1) % len(LINE_MODES)]
                print("Line mode:", finder.line_mode)
            elif key in (ord("g"), ord("G")):
                grid = not grid
            elif key in (ord("k"), ord("K")):
                # calibration: car on a STRAIGHT, >= 4 dashes in the chain
                est = finder.estimate_horizon(perc.chain)
                if est is None:
                    print("K: need >= 4 chained dashes on a straight")
                else:
                    frac, period, err = est
                    print(f"K: horizon {frac:.3f} (was {finder.horizon:.3f}), "
                          f"dash period {period:.2f} camera heights, fit error {err:.3f}. "
                          f"Applied for this run; copy into HORIZON_FRACTION / NOMINAL_PERIOD.")
                    finder.set_horizon(frac)
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
            elif key in (ord("p"), ord("P")):
                os.makedirs("assets", exist_ok=True)
                name = os.path.join("assets", f"mat_drive_{int(time.time())}.png")
                cv2.imwrite(name, view)
                print("Saved", name)
            elif key in (ord("r"), ord("R")) and not offline:
                if writer is None:
                    os.makedirs("logs", exist_ok=True)
                    out_path = os.path.join("logs", f"mat_drive_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                    print("Recording to", out_path)
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                                             (view.shape[1], view.shape[0]))
                else:
                    writer.release()
                    writer, out_path = None, None
                    print("Recording stopped")

            finder.turn_hint = controller.turn_hint(now) if controller.armed else 0.0
            perc = finder.find(frame, want_mask=show_mask)
            cmd = controller.update(perc, now)
            sender.set(cmd.steering, cmd.throttle)

            frames += 1
            if now - fps_t0 >= 1.0 and not offline:
                fps = frames / (now - fps_t0)
                frames, fps_t0 = 0, now

            if log_writer is not None:
                tgt = perc.target or (float("nan"), float("nan"))
                log_writer.writerow([
                    f"{now:.3f}", cmd.state, cmd.steering, cmd.throttle, perc.n_chain, len(perc.dashes),
                    f"{tgt[0]:.3f}", f"{tgt[1]:.3f}", f"{perc.curvature:.4f}",
                    f"{math.degrees(perc.turn_ahead):.1f}", f"{perc.contrast:.2f}", f"{perc.road_v:.1f}",
                    f"{perc.proc_ms:.1f}", f"{perc.hug_offset:.3f}",
                ])

            info = {
                "gain": controller.gain,
                "trim": controller.manual_trim,
                "turn_trim": controller.turn_trim,
                "line_mode": finder.line_mode,
                "steady": controller.steady_speed,
                "turn_boost": controller.turn_boost,
                "backup": controller.backup_enabled,
                "backup_speed": controller.backup_speed,
                "override": controller.steer_override,
                "shift": controller.speed_shift,
                "age_ms": age_ms,
                "fps": fps,
            }
            view = draw_view(perc, cmd, info, grid, show_mask)
            minimap.update(perc, cmd, info, now, show_window=not args.no_window)
            if out_path and writer is None:
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src if offline else 25.0,
                                         (view.shape[1], view.shape[0]))
            if writer is not None:
                writer.write(view)
            if not args.no_window:
                cv2.imshow(WINDOW_NAME, view)
    finally:
        print("Stopping and centring the car.")
        try:
            sender.close()
        finally:
            if camera is not None:
                camera.release()
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if log_file is not None:
                log_file.close()
            minimap.finish(show_summary_window=not args.no_window)
            cv2.destroyAllWindows()


def latency_test(args: argparse.Namespace) -> None:
    """Measure the real camera delay -- no car commands are ever sent.

    The window shows a running clock above the live (uncropped) camera picture.
    Point the car's camera at this window: the camera picture then contains the
    clock as it was when that frame was filmed.  Press SPACE to freeze, and
    subtract:  delay = big clock at the top - clock inside the camera picture.
    """
    camera = LatestFrame(args.video or RTSP_URL)
    if not camera.start():
        camera.release()
        raise RuntimeError("Could not open the camera stream")
    print("Point the car camera at this window.  SPACE = freeze / unfreeze, Q = quit.")
    t_start = time.monotonic()
    frozen = None
    last_seq, frames, fps, fps_t0 = -1, 0, 0.0, time.monotonic()
    try:
        while True:
            got = camera.latest()
            now = time.monotonic()
            if got is not None and got[2] != last_seq:
                last_seq = got[2]
                frames += 1
            if now - fps_t0 >= 1.0:
                fps, frames, fps_t0 = frames / (now - fps_t0), 0, now
            if frozen is None:
                head = np.full((150, 960, 3), 255, np.uint8)
                cv2.putText(head, f"{(now - t_start) % 100:06.2f}", (20, 125),
                            cv2.FONT_HERSHEY_DUPLEX, 4.2, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(head, f"camera fps {fps:4.1f}   SPACE freeze   Q quit", (560, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
                if got is not None:
                    img = got[0]
                    img = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])))
                else:
                    img = np.zeros((540, 960, 3), np.uint8)
                view = np.vstack([head, img])
            else:
                view = frozen
            cv2.imshow("Latency test", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                frozen = None if frozen is not None else view.copy()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Follow the toy-mat centre dashes.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="image preprocessing device (default: use CUDA when available, otherwise CPU)")
    p.add_argument("--video", help="run on a recorded video instead of the car (never sends commands)")
    p.add_argument("--out", help="write the annotated view to this mp4")
    p.add_argument("--log", help="write a per-frame CSV log here (live runs log to ./logs by default)")
    p.add_argument("--no-window", action="store_true", help="do not open a window (offline testing)")
    p.add_argument("--no-car", action="store_true", help="live camera but never send drive commands")
    p.add_argument("--no-backup", action="store_true",
                   help="never reverse to finish a turn (B toggles it while driving)")
    p.add_argument("--steer-override", action="store_true",
                   help="full lock = STEER_OVERRIDE_TICKS each way (O toggles it while driving)")
    p.add_argument("--steady-speed", action="store_true",
                   help="never slow down for turns (S toggles it while driving)")
    p.add_argument("--turn-boost", type=float, default=None, metavar="N",
                   help=f"extra throttle steps at full lock (default {TURN_BOOST}; 0 = off)")
    p.add_argument("--line", choices=LINE_MODES, default=LINE_MODE,
                   help="racing line: racing (outside then inside curb), inside (inside curb only), off")
    p.add_argument("--latency-test", action="store_true",
                   help="measure the camera delay with an on-screen clock (never drives)")
    return p.parse_args()


if __name__ == "__main__":
    _args = parse_args()
    if _args.latency_test:
        latency_test(_args)
    else:
        run(_args)


