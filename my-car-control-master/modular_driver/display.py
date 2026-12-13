"""Shared visualization helpers: camera HUD, ground calibration grid, and minimap factory."""
from __future__ import annotations

import cv2
import numpy as np

from .camera import GroundCamera
from .config import (
    CENTER,
    GAIN_MAX,
    LOOKAHEAD,
    MAX_RANGE,
    P,
    RECOVER_RANGE,
    ROAD_HALF_WIDTH,
    SHOW,
    STEER_LOCK_TICKS,
    THROTTLE_STOP,
    TURN_BOOST,
)
from .models import Command, Perception
from .minimap import Minimap


def create_minimap(
    *,
    window_name: str,
    mode_label: str,
    show_paint_feedback: bool,
) -> Minimap:
    """Instantiate the shared standalone Minimap configured with driver constants."""
    return Minimap(
        period=P,
        road_half_width=ROAD_HALF_WIDTH,
        lookahead=LOOKAHEAD,
        recover_range=RECOVER_RANGE,
        center_steer=CENTER,
        steer_lock_ticks=STEER_LOCK_TICKS,
        throttle_stop=THROTTLE_STOP,
        window_name=window_name,
        mode_label=mode_label,
        show_paint_feedback=show_paint_feedback,
    )


def draw_ground_grid(view: np.ndarray, cam: GroundCamera) -> None:
    """Draw horizon, period rows, recover band, and road-edge calibration overlay."""
    w = view.shape[1]
    yh = int(cam.y_h * SHOW)
    cv2.line(view, (0, yh), (w - 1, yh), (255, 0, 255), 1)
    cv2.putText(view, f"horizon {cam.horizon:.3f}", (8, yh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
    ym = int(cam.y_min * SHOW)
    cv2.line(view, (0, ym), (w - 1, ym), (128, 0, 128), 1)
    for k in (1, 2, 3, 4):
        z = k * P
        xs, ys = cam.to_image(np.array([-1.3 * ROAD_HALF_WIDTH, 1.3 * ROAD_HALF_WIDTH]), np.array([z, z]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 255, 0), 1)
    xs, ys = cam.to_image(np.array([-ROAD_HALF_WIDTH, ROAD_HALF_WIDTH]), np.array([RECOVER_RANGE, RECOVER_RANGE]))
    cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 0, 255), 1)
    cv2.putText(
        view,
        "recover band",
        (int(xs[1] * SHOW) - 110, int(ys[1] * SHOW) - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 0, 255),
        1,
    )
    for x in (-ROAD_HALF_WIDTH, 0.0, ROAD_HALF_WIDTH):
        xs, ys = cam.to_image(np.array([x, x]), np.array([0.6 * P, MAX_RANGE]))
        cv2.line(view, (int(xs[0] * SHOW), int(ys[0] * SHOW)), (int(xs[1] * SHOW), int(ys[1] * SHOW)), (255, 160, 0), 1)


def draw_view(perc: Perception, cmd: Command, info: dict, grid: bool, show_mask: bool) -> np.ndarray:
    """Render the main driving window with perception overlays, status header, and key footer."""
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

    paint_colour = {"curb": (0, 0, 255), "grass": (0, 255, 0), "sand": (0, 200, 255)}
    if perc.paint_masks:
        cut_row = int(cam.y_min * SHOW) if cam is not None else 0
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

    w = view.shape[1]
    head = np.full((58, w, 3), 20, np.uint8)
    foot = np.full((58, w, 3), 20, np.uint8)
    colour = {
        "TRACK": (0, 255, 0),
        "COAST": (0, 220, 255),
        "SEARCH": (0, 165, 255),
        "LOST": (0, 0, 255),
        "NO FRAME": (0, 0, 255),
        "DISARMED": (200, 200, 200),
        "SCANNING": (0, 215, 255),
        "RECOVER": (255, 0, 255),
        "SEEK": (255, 255, 0),
        "BACKUP": (0, 128, 255),
    }.get(cmd.state, (255, 255, 255))
    auto_color = bool(info.get("auto_color"))
    header_limit = 54 if auto_color else 92
    cv2.putText(head, f"{cmd.state}  {cmd.detail}"[:header_limit], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    if auto_color:
        profile = info.get("color_profile")
        if profile is not None:
            label = profile.short_label
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            badge_w = tw + 56
            bx0 = max(w - badge_w - 8, w // 2 + 80)
            cv2.rectangle(head, (bx0, 4), (w - 8, 26), (38, 38, 42), -1)
            cv2.rectangle(head, (bx0, 4), (w - 8, 26), (95, 95, 105), 1)
            # Road swatch + Dash swatch
            cv2.rectangle(head, (bx0 + 6, 8), (bx0 + 22, 22), profile.road_bgr, -1)
            cv2.rectangle(head, (bx0 + 6, 8), (bx0 + 22, 22), (210, 210, 210), 1)
            cv2.rectangle(head, (bx0 + 26, 8), (bx0 + 42, 22), profile.dash_bgr, -1)
            cv2.rectangle(head, (bx0 + 26, 8), (bx0 + 42, 22), (210, 210, 210), 1)
            cv2.putText(head, label, (bx0 + 48, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
        elif info.get("scan_progress") is not None:
            prog, total = info["scan_progress"]
            bx0, bx1 = w - 186, w - 8
            cv2.rectangle(head, (bx0, 4), (bx1, 26), (38, 38, 42), -1)
            cv2.rectangle(head, (bx0, 4), (bx1, 26), (0, 215, 255), 1)
            frac = float(np.clip(prog / max(1, total), 0.0, 1.0))
            bar_x0, bar_x1 = bx0 + 82, bx1 - 6
            cv2.rectangle(head, (bar_x0, 10), (bar_x1, 20), (60, 60, 66), -1)
            fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
            if fill_x > bar_x0:
                cv2.rectangle(head, (bar_x0, 10), (fill_x, 20), (0, 215, 255), -1)
            cv2.putText(head, f"SCAN {prog}/{total}", (bx0 + 6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1, cv2.LINE_AA)
    gain_val = info.get("gain", 0)
    mult_str = f"({gain_val / GAIN_MAX:.0%})" if gain_val else ""
    trim_val = info.get("trim", 0)
    boost_val = info.get("turn_boost", TURN_BOOST)
    bkup_str = f" bkup {info.get('backup_speed', 0)}x" if info.get("backup") else ""
    cv2.putText(
        head,
        f"steer {cmd.steering:3d} thr {cmd.throttle:3d} gain {gain_val:.0f}{mult_str} "
        f"mode {info.get('line_mode', '-')}{' steady' if info.get('steady') else ''}"
        f"{' FLEX' if info.get('flex_dashes') else ''}"
        f" boost {boost_val:.0f}{bkup_str}"
        f"{' OVR' if info.get('override') else ''} trim {trim_val:+d} t{info.get('turn_trim', 0):+.0f} "
        f"spd {info.get('shift', 0):+d} {perc.proc_ms:.1f}ms {info.get('fps', 0):.0f}fps",
        (8, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    bar_c = w // 2
    cv2.rectangle(foot, (bar_c - 100, 44), (bar_c + 100, 54), (60, 60, 60), -1)
    straight = CENTER + int(trim_val)
    off = int((cmd.steering - straight) / float(STEER_LOCK_TICKS) * 100)
    cv2.rectangle(foot, (bar_c, 44), (bar_c + off, 54), (0, 200, 255), -1)
    cv2.putText(
        foot,
        "A(1) arm | X(2) stop | V(3) line | -(4)/=(5) spd | S(6) steady | [(7) ](8) gain | K(9) calib | 9(10)/0(11) rev | B(12) bkup",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    foot_row2 = (
        "T boost | D rescan | F flex | < > trim | C center | N rst gain | G grid | O ovr | M mask | R rec | P snap | Q quit"
        if auto_color
        else "T boost | F flex | < > trim | C center | N rst gain | G grid | O ovr | M mask | R rec | P snap | Q quit"
    )
    cv2.putText(
        foot,
        foot_row2,
        (8, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (195, 195, 195),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([head, view, foot])
