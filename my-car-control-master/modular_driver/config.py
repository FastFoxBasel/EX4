"""Shared tuning constants and variant settings for the modular mat lap driver.

Every tunable parameter lives here in one place so both the white-dash and
black-dash drivers stay consistent and easy to navigate.
"""
from __future__ import annotations

from .beginner_car_control import (
    CENTER,
    RTSP_URL,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_FORWARD,
    THROTTLE_STOP,
)

# =============================================================================
# Speed & throttle
# =============================================================================
THROTTLE_STRAIGHT = THROTTLE_STOP + 16                  # 0x90: straight road
THROTTLE_CURVE = THROTTLE_STOP + int(round(16 * 0.6))   # 60% speed in turns
THROTTLE_CREEP = THROTTLE_CURVE
THROTTLE_RAMP_PER_FRAME = 2                             # gentle speed-up (slowing is instant)
TURN_SPEED_FRACTION = 0.85                              # speed in turns vs. straights
STEADY_SPEED = True                                     # True: ignore TURN_SPEED_FRACTION
TURN_BOOST = 6                                          # extra throttle at full lock
TURN_BOOST_LEVELS = (0, 2, 4, 6)
DEFAULT_SPEED_SHIFT = 4                                 # start-up manual speed shift

# =============================================================================
# Three-point backup manoeuvre
# =============================================================================
BACKUP_ENABLED = True
BACKUP_AFTER_SECONDS = 0.5
BACKUP_STOP_SECONDS = 0.30
BACKUP_REVERSE_SECONDS = 0.40
BACKUP_SETTLE_SECONDS = 0.20
BACKUP_SPEED_STEP = 12
BACKUP_SPEED_LEVEL = 2
BACKUP_SPEED_LEVELS = (1, 2, 3)
BACKUP_DOUBLE_TAP = False
BACKUP_COOLDOWN_SECONDS = 1.5
BACKUP_MAX_REPEATS = 3

# =============================================================================
# Camera model & mat geometry
# =============================================================================
FOCAL_FRACTION = 0.36
HORIZON_FRACTION = 0.57
HORIZON_TRACKING = True
HORIZON_PROBE_INTERVAL = 25                             # probe pitch ~1 Hz on good chains (avoids 45 ms spikes)
HORIZON_STEP = 0.025
HORIZON_MIN, HORIZON_MAX = 0.48, 0.68

NOMINAL_PERIOD = 1.8
DASH_LEN_MAX = 0.75
DASH_LEN_MIN = 0.20
DASH_THICK_MAX = 0.30
ROAD_HALF_WIDTH = 3.3
P = NOMINAL_PERIOD

# =============================================================================
# Steering & dynamic gain
# =============================================================================
GAIN_MAX = 600.0
STEER_GAIN = 0.21 * GAIN_MAX
DEFAULT_TRIM = 0
STEER_LOCK_TICKS = 96
STEER_OVERRIDE = False
STEER_OVERRIDE_TICKS = 1000

TURN_TRIM_TICKS = 16
TURN_TRIM_MIN = 0.15
TURN_TRIM_FULL = 0.50

STRAIGHT_TOLERANCE = 0.9 * P
STRAIGHT_FOLLOW = 0.30
STEER_SMOOTHING = 0.75
STEER_SLEW_PER_FRAME = 60
STEER_DAMP_GAIN = 0.08                                  # phase-lead damping on filtered d(curvature)/dt
STEER_DAMP_ALPHA = 0.30                                 # EMA smoothing factor for d(curvature)/dt
STEER_DAMP_MAX_RATE = 2.5                               # clamp raw d(curvature)/dt against centroid jitter
LOOKAHEAD = 2.0 * P
LOOKAHEAD_CORNER = 2.75 * P                             # extended lookahead when approaching a sharp bend
CORNER_LOOKAHEAD_START_DEG = 22.0
CORNER_LOOKAHEAD_FULL_DEG = 60.0
CORNER_LOOKAHEAD_MAX_DIST = 3.2 * P                     # only extend lookahead within this corner distance

TURN_CONTRA_START_DEG = 45.0                            # attenuate wrong-way curvature above this angle
TURN_CONTRA_FULL_DEG = 85.0
TURN_CONTRA_DAMP = 0.85                                 # max attenuation of wrong-way entry curvature
TURN_CONTRA_MAX_Z = 2.4 * P                             # near-dash proximity gate for attenuation

GAIN_STRAIGHT_FACTOR = 0.55
GAIN_TURN_FACTOR = 1.40
BEND_FULL_TURN_DEG = 60.0
BEND_FULL_CURVATURE = 0.30
BEND_RISE = 0.50
BEND_FALL = 0.15
TIGHT_BEND = 0.85
TIGHT_MIN_CURV = 0.22
TIGHT_STRAIGHT_IGNORE_DEG = 10.0                        # treat |turn_ahead| < 10 deg as straight for TIGHT
TIGHT_STRAIGHT_SUPPRESS_DEG = 18.0                      # suppress straight-road full-lock snap when n_chain >= 3
TIGHT_STRAIGHT_EMERGENCY_CURV = 0.62                    # still snap full lock on straights above this curvature
SPEED_SLOW_CURVATURE = 0.30
SPEED_FAST_CURVATURE = 0.08

# =============================================================================
# Automatic speed (vision-driven throttle between user-set [min, max] bounds)
# =============================================================================
AUTO_SPEED = False                                      # toggle with 'U' or --auto-speed
AUTO_SPEED_MIN_SHIFT = 6                                # min shift (throttle 150) on curves / ending paths
AUTO_SPEED_MAX_SHIFT = 8                                # max shift (throttle 152) on long straight paths
AUTO_SPEED_SHIFT_STEP = 2                               # step size for 1/2 (min) and 3/4 (max) keys
AUTO_SPEED_SHIFT_FLOOR = -10                            # lowest allowed min shift (throttle 134)
AUTO_SPEED_SHIFT_CEIL = 30                              # highest allowed max shift (throttle 174)
AUTO_SPEED_END_Z = 2.0 * P                              # chain ending <= this distance -> min speed
AUTO_SPEED_OPEN_Z = 3.8 * P                             # chain extending >= this distance -> full speed
AUTO_SPEED_STRAIGHT_CURV = 0.06                         # |curvature| <= this -> straight (1.0)
AUTO_SPEED_CURVE_CURV = 0.26                            # |curvature| >= this -> curved (0.0)
AUTO_SPEED_TURN_LOW_DEG = 6.0                           # |turn_ahead| <= this -> straight (1.0)
AUTO_SPEED_TURN_HIGH_DEG = 30.0                         # |turn_ahead| >= this -> corner ahead (0.0)
AUTO_SPEED_RISE = 0.25                                  # crisp ramp-up rate per frame on straights
AUTO_SPEED_FALL = 0.60                                  # rapid slow-down rate per frame near turns/path end

# =============================================================================
# Racing line through corners
# =============================================================================
HUG_OUTSIDE = 0.8 * P
HUG_INSIDE = 0.85 * P
HUG_MIN_RADIUS = 1.0 * P
TURN_IN_DIST = 2.5 * P
CORNER_LOCAL_DEG = 15.0
HUG_START_DEG = 8.0
HUG_FULL_DEG = 35.0
HUG_ATTACK = 0.25
HUG_RELEASE = 0.08
LINE_MODE = "off"
LINE_MODES = ("off", "inside", "racing")

# =============================================================================
# Lost-line recovery & turn commitment
# =============================================================================
RECOVER_RANGE = 1.6 * P
RECOVER_DEADBAND = 0.35 * P
RECOVER_SIDEWAYS_DEG = 65.0
RECOVER_CORRIDOR = 1.5 * P
RECOVER_LOCK_FRACTION = 1.0
TURN_MEMORY_RATE = 0.15
TURN_MEMORY_STRAIGHT_RATE = 0.45                        # faster decay of stale turn memory on clean straights
STRAIGHT_CLEAR_SIDE_FRAMES = 3                          # clean straight frames before clearing _last_target_side
SEEK_AHEAD_BAND = 0.35 * P                              # lateral band treated as "ahead" (never full-lock slam)
TURN_MEMORY_MIN = 0.15

COMMIT_MIN = 0.35
COMMIT_AFTER_SECONDS = 0.20
COMMIT_COUNTER_CURV = 0.08
COMMIT_COUNTER_CURV_DASH = 0.02
LEAD_TOLERANCE = 0.25
LEAD_MIN_DASH = 0.20
COMMIT_RELEASE_FRAMES = 3
COMMIT_OVERRIDE_CHAIN = 4                               # strong nearby chain (>=4 dashes) overrides stale turn commit
COMMIT_MAX_SECONDS = 8.0
SHORT_CHAIN = 2
REACH_SKIP = 0.0

COAST_SECONDS = 0.35
SEARCH_SECONDS = float("inf")
SEARCH_TURN_FRACTION = 1.00
FRAME_STALL_SECONDS = 0.50
COMMAND_STALE_SECONDS = 0.35
HEARTBEAT_SECONDS = 0.05

# =============================================================================
# Local rolling dash memory (short-term body-frame map)
# =============================================================================
MAP_MEMORY = False                                      # toggle with 'L' or --map-memory
MAP_MEMORY_TTL = 2.5                                    # seconds before remembered dashes expire
MAP_MEMORY_ASSIST_TTL = 1.2                             # max age (s) for blind-turn ghost steering
MAP_MEMORY_MERGE_DIST = 0.45 * P                        # snap/merge live dash into nearby memory point
MAP_MEMORY_CORRIDOR = 1.4 * P                           # corridor width for filtering SEEK dashes
MAP_MEMORY_MAX_POINTS = 40                              # cap stored local dash points
MAP_MEMORY_SPEED_PER_TICK = 0.34                        # initial camera-heights/s per throttle tick above stop
MAP_MEMORY_YAW_RATE = 2.0                               # initial rad/s at full steering lock

# =============================================================================
# Camera stream & frame preparation
# =============================================================================
STREAM_DECODE_THREADS = 1
STREAM_OPTIONS = (
    "rtsp_transport;udp"
    "|fflags;nobuffer"
    "|max_delay;0"
    "|reorder_queue_size;0"
    "|flags;low_delay"
)

WORK_WIDTH = 424
CROP_TOP_FRACTION = None
CROP_BELOW_HORIZON = 0.015  # start camera view slightly below HORIZON_FRACTION
CROP_MARGIN_PX = 2
SHOW = 2  # display scale over the work resolution

# =============================================================================
# Shared dash detection & chaining thresholds
# =============================================================================
WHITE_SATURATION_MAX = 95
MAX_RANGE = 5.2 * P
SEED_RANGE = 2.6 * P
SEED_RANGE_FALLBACK = 3.8 * P                           # fallback seed range when near seeds form no chain
SHAPE_RANGE = 2.8 * P
MIN_CONTRAST = 1.60
MAX_CHAIN = 8
CHAIN_BEAM = 3
CHAIN_BRANCH = 3
DASH_AREA = (0.47 * P) * (0.12 * P)
SIZE_MIN_FRACTION = 0.20

ROAD_V_MAX = 1.60
ROAD_HUE_TOL = 22
ROAD_SIDE_OFFSET = 0.45 * P
GAP_SIDE_OFFSET = 0.35 * P
GAP_REL_MAX = 1.20
ROAD_OK_FRACTION = 0.65

LINK_TOL = 0.35
FIRST_LINK_TOL = 0.45
FIRST_LINK_MAX_DEG = 92.0
FIRST_LINK_TURN_DEG = 110.0
TURN_HINT_WEIGHT = 1.5
JOIN_AHEAD = 1.0 * P
LINK_MAX_DEG = 60.0
DASH_AXIS_MAX_DEG = 50.0
ZIGZAG_DEG = 25.0
CHAIN_TURN_MAX_DEG = 135.0
PREV_PATH_GATE = 1.0 * P

# =============================================================================
# White-dash variant: off-road paint masks (red curb, green grass, mustard sand)
# =============================================================================
RED_HUE_LOW = 10
RED_HUE_HIGH = 168
RED_SAT_MIN = 100
RED_VAL_MIN = 70
RED_MIN_AREA = 30
GREEN_HUE_LOW, GREEN_HUE_HIGH = 35, 85
GREEN_SAT_MIN, GREEN_VAL_MIN = 80, 50
SAND_HUE_LOW, SAND_HUE_HIGH = 11, 34
SAND_SAT_MIN, SAND_VAL_MIN = 90, 90
CURB_TOUCH_PX = 2
WHITE_GAP_ABS_MARGIN = 6.0

# =============================================================================
# Black-dash variant: additive margins on inverted frames
# =============================================================================
DARK_LO_MARGIN = 70
DARK_HI_MARGIN = 110
ROAD_V_MARGIN = 60
GAP_ABS_MARGIN = 14.0
BORDER_SOFT_MARGIN = 32.0                               # inverted-V margin above road_v for solid border detection
BORDER_MIN_W_FRAC = 0.20                                # min bbox width fraction for a solid border line
BORDER_MIN_H_FRAC = 0.35                                # min bbox height fraction for a solid border line
BORDER_MIN_AREA_FRAC = 0.012                            # min pixel area fraction for a solid border line

# =============================================================================
# Auto-color perception & pre-drive scanner (CIE Lab)
# =============================================================================
AUTO_SCAN_CONFIRM_FRAMES = 10   # confirmed frames needed to lock colors
AUTO_SCAN_WINDOW = 15           # rolling frame window for confirmation votes
AUTO_SCAN_MIN_CHAIN = 2         # minimum chained dashes required to count as valid
AUTO_MIN_COLOR_SEP = 35.0       # minimum Lab distance between road and dash
AUTO_MAX_DASH_CHROMA = 45.0     # max Lab chroma sqrt((a-128)^2+(b-128)^2) for neutral dashes
AUTO_ROAD_SCORE_BASE = 40.0     # synthetic V value assigned to road pixels
AUTO_DASH_SCORE_PEAK = 230.0    # synthetic V value assigned to dash pixels
AUTO_ORTHO_FREE = 20.0          # orthogonal Lab tolerance before score penalty
AUTO_ORTHO_PENALTY = 1.2        # score penalty per Lab unit beyond AUTO_ORTHO_FREE
AUTO_LO_THR = 118.0             # candidate low threshold on normalized score
AUTO_HI_THR = 162.0             # candidate high threshold on normalized score
AUTO_GAP_ABS_MARGIN = 14.0      # gap brightness margin on normalized score
AUTO_ROAD_L_TOL = 45.0          # minimum Lab L tolerance for adaptive _road_fraction
AUTO_ROAD_AB_TOL = 28.0         # Lab (a, b) chroma tolerance for adaptive _road_fraction
AUTO_ROAD_SCORE_MAX = 105.0     # max dash-score for a pixel to still count as road
AUTO_ROAD_DRIFT_MAX = 25.0      # max bounded L drift allowed during driving

# =============================================================================
# Flexible dash mode (toggleable with 'F' for variable dash lengths/spacing)
# =============================================================================
FLEX_DASHES = False             # default OFF (strict fixed-length/period mode)
FLEX_LEN_MIN_SCALE = 0.40       # scale applied to DASH_LEN_MIN in flex mode
FLEX_LEN_MAX_SCALE = 2.50       # scale applied to DASH_LEN_MAX in flex mode
FLEX_SIZE_MIN_SCALE = 0.50      # scale applied to SIZE_MIN_FRACTION in flex mode
FLEX_DIST_MIN = 0.35            # min link distance in units of P
FLEX_DIST_MAX = 2.80            # max link distance in units of P

__all__ = [
    "CENTER",
    "RTSP_URL",
    "STEERING_MAX",
    "STEERING_MIN",
    "THROTTLE_FORWARD",
    "THROTTLE_STOP",
    "THROTTLE_STRAIGHT",
    "THROTTLE_CURVE",
    "THROTTLE_CREEP",
    "THROTTLE_RAMP_PER_FRAME",
    "TURN_SPEED_FRACTION",
    "STEADY_SPEED",
    "TURN_BOOST",
    "TURN_BOOST_LEVELS",
    "DEFAULT_SPEED_SHIFT",
    "AUTO_SPEED",
    "AUTO_SPEED_MIN_SHIFT",
    "AUTO_SPEED_MAX_SHIFT",
    "AUTO_SPEED_SHIFT_STEP",
    "AUTO_SPEED_SHIFT_FLOOR",
    "AUTO_SPEED_SHIFT_CEIL",
    "AUTO_SPEED_END_Z",
    "AUTO_SPEED_OPEN_Z",
    "AUTO_SPEED_STRAIGHT_CURV",
    "AUTO_SPEED_CURVE_CURV",
    "AUTO_SPEED_TURN_LOW_DEG",
    "AUTO_SPEED_TURN_HIGH_DEG",
    "AUTO_SPEED_RISE",
    "AUTO_SPEED_FALL",
    "BACKUP_ENABLED",
    "BACKUP_AFTER_SECONDS",
    "BACKUP_STOP_SECONDS",
    "BACKUP_REVERSE_SECONDS",
    "BACKUP_SETTLE_SECONDS",
    "BACKUP_SPEED_STEP",
    "BACKUP_SPEED_LEVEL",
    "BACKUP_SPEED_LEVELS",
    "BACKUP_DOUBLE_TAP",
    "BACKUP_COOLDOWN_SECONDS",
    "BACKUP_MAX_REPEATS",
    "FOCAL_FRACTION",
    "HORIZON_FRACTION",
    "HORIZON_TRACKING",
    "HORIZON_PROBE_INTERVAL",
    "HORIZON_STEP",
    "HORIZON_MIN",
    "HORIZON_MAX",
    "NOMINAL_PERIOD",
    "DASH_LEN_MAX",
    "DASH_LEN_MIN",
    "DASH_THICK_MAX",
    "ROAD_HALF_WIDTH",
    "P",
    "GAIN_MAX",
    "STEER_GAIN",
    "DEFAULT_TRIM",
    "STEER_LOCK_TICKS",
    "STEER_OVERRIDE",
    "STEER_OVERRIDE_TICKS",
    "TURN_TRIM_TICKS",
    "TURN_TRIM_MIN",
    "TURN_TRIM_FULL",
    "STRAIGHT_TOLERANCE",
    "STRAIGHT_FOLLOW",
    "STEER_SMOOTHING",
    "STEER_SLEW_PER_FRAME",
    "STEER_DAMP_GAIN",
    "STEER_DAMP_ALPHA",
    "STEER_DAMP_MAX_RATE",
    "LOOKAHEAD",
    "LOOKAHEAD_CORNER",
    "CORNER_LOOKAHEAD_START_DEG",
    "CORNER_LOOKAHEAD_FULL_DEG",
    "CORNER_LOOKAHEAD_MAX_DIST",
    "TURN_CONTRA_START_DEG",
    "TURN_CONTRA_FULL_DEG",
    "TURN_CONTRA_DAMP",
    "TURN_CONTRA_MAX_Z",
    "GAIN_STRAIGHT_FACTOR",
    "GAIN_TURN_FACTOR",
    "BEND_FULL_TURN_DEG",
    "BEND_FULL_CURVATURE",
    "BEND_RISE",
    "BEND_FALL",
    "TIGHT_BEND",
    "TIGHT_MIN_CURV",
    "TIGHT_STRAIGHT_IGNORE_DEG",
    "TIGHT_STRAIGHT_SUPPRESS_DEG",
    "TIGHT_STRAIGHT_EMERGENCY_CURV",
    "SPEED_SLOW_CURVATURE",
    "SPEED_FAST_CURVATURE",
    "HUG_OUTSIDE",
    "HUG_INSIDE",
    "HUG_MIN_RADIUS",
    "TURN_IN_DIST",
    "CORNER_LOCAL_DEG",
    "HUG_START_DEG",
    "HUG_FULL_DEG",
    "HUG_ATTACK",
    "HUG_RELEASE",
    "LINE_MODE",
    "LINE_MODES",
    "RECOVER_RANGE",
    "RECOVER_DEADBAND",
    "RECOVER_SIDEWAYS_DEG",
    "RECOVER_CORRIDOR",
    "RECOVER_LOCK_FRACTION",
    "TURN_MEMORY_RATE",
    "TURN_MEMORY_STRAIGHT_RATE",
    "STRAIGHT_CLEAR_SIDE_FRAMES",
    "SEEK_AHEAD_BAND",
    "TURN_MEMORY_MIN",
    "COMMIT_MIN",
    "COMMIT_AFTER_SECONDS",
    "COMMIT_COUNTER_CURV",
    "COMMIT_COUNTER_CURV_DASH",
    "LEAD_TOLERANCE",
    "LEAD_MIN_DASH",
    "COMMIT_RELEASE_FRAMES",
    "COMMIT_OVERRIDE_CHAIN",
    "COMMIT_MAX_SECONDS",
    "SHORT_CHAIN",
    "REACH_SKIP",
    "COAST_SECONDS",
    "SEARCH_SECONDS",
    "SEARCH_TURN_FRACTION",
    "FRAME_STALL_SECONDS",
    "COMMAND_STALE_SECONDS",
    "HEARTBEAT_SECONDS",
    "MAP_MEMORY",
    "MAP_MEMORY_TTL",
    "MAP_MEMORY_ASSIST_TTL",
    "MAP_MEMORY_MERGE_DIST",
    "MAP_MEMORY_CORRIDOR",
    "MAP_MEMORY_MAX_POINTS",
    "MAP_MEMORY_SPEED_PER_TICK",
    "MAP_MEMORY_YAW_RATE",
    "STREAM_DECODE_THREADS",
    "STREAM_OPTIONS",
    "WORK_WIDTH",
    "CROP_TOP_FRACTION",
    "CROP_BELOW_HORIZON",
    "CROP_MARGIN_PX",
    "SHOW",
    "WHITE_SATURATION_MAX",
    "MAX_RANGE",
    "SEED_RANGE",
    "SEED_RANGE_FALLBACK",
    "SHAPE_RANGE",
    "MIN_CONTRAST",
    "MAX_CHAIN",
    "CHAIN_BEAM",
    "CHAIN_BRANCH",
    "DASH_AREA",
    "SIZE_MIN_FRACTION",
    "ROAD_V_MAX",
    "ROAD_HUE_TOL",
    "ROAD_SIDE_OFFSET",
    "GAP_SIDE_OFFSET",
    "GAP_REL_MAX",
    "ROAD_OK_FRACTION",
    "LINK_TOL",
    "FIRST_LINK_TOL",
    "FIRST_LINK_MAX_DEG",
    "FIRST_LINK_TURN_DEG",
    "TURN_HINT_WEIGHT",
    "JOIN_AHEAD",
    "LINK_MAX_DEG",
    "DASH_AXIS_MAX_DEG",
    "ZIGZAG_DEG",
    "CHAIN_TURN_MAX_DEG",
    "PREV_PATH_GATE",
    "RED_HUE_LOW",
    "RED_HUE_HIGH",
    "RED_SAT_MIN",
    "RED_VAL_MIN",
    "RED_MIN_AREA",
    "GREEN_HUE_LOW",
    "GREEN_HUE_HIGH",
    "GREEN_SAT_MIN",
    "GREEN_VAL_MIN",
    "SAND_HUE_LOW",
    "SAND_HUE_HIGH",
    "SAND_SAT_MIN",
    "SAND_VAL_MIN",
    "CURB_TOUCH_PX",
    "WHITE_GAP_ABS_MARGIN",
    "DARK_LO_MARGIN",
    "DARK_HI_MARGIN",
    "ROAD_V_MARGIN",
    "GAP_ABS_MARGIN",
    "BORDER_SOFT_MARGIN",
    "BORDER_MIN_W_FRAC",
    "BORDER_MIN_H_FRAC",
    "BORDER_MIN_AREA_FRAC",
    "AUTO_SCAN_CONFIRM_FRAMES",
    "AUTO_SCAN_WINDOW",
    "AUTO_SCAN_MIN_CHAIN",
    "AUTO_MIN_COLOR_SEP",
    "AUTO_MAX_DASH_CHROMA",
    "AUTO_ROAD_SCORE_BASE",
    "AUTO_DASH_SCORE_PEAK",
    "AUTO_ORTHO_FREE",
    "AUTO_ORTHO_PENALTY",
    "AUTO_LO_THR",
    "AUTO_HI_THR",
    "AUTO_GAP_ABS_MARGIN",
    "AUTO_ROAD_L_TOL",
    "AUTO_ROAD_AB_TOL",
    "AUTO_ROAD_SCORE_MAX",
    "AUTO_ROAD_DRIFT_MAX",
    "FLEX_DASHES",
    "FLEX_LEN_MIN_SCALE",
    "FLEX_LEN_MAX_SCALE",
    "FLEX_SIZE_MIN_SCALE",
    "FLEX_DIST_MIN",
    "FLEX_DIST_MAX",
]
