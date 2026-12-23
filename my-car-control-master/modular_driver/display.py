"""Unified black-themed cockpit UI: video feed, embedded 2D map, telemetry, and keycaps."""
from __future__ import annotations

from typing import Any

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

# =============================================================================
# Black / graphite neutral ramp (BGR) — quiet chrome, content carries color
# =============================================================================
BG_VOID = (6, 6, 7)
BG_SURFACE = (11, 11, 13)
BG_KEYCAP = (22, 22, 26)
BORDER_HAIRLINE = (34, 34, 40)
BORDER_KEYCAP = (54, 54, 62)

TEXT_PRIMARY = (240, 240, 244)
TEXT_SECONDARY = (168, 168, 176)
TEXT_MUTED = (104, 104, 114)

ACCENT = (235, 180, 70)  # calm telemetry cyan-amber accent (BGR)

STATE_COLOURS: dict[str, tuple[int, int, int]] = {
    "TRACK": (115, 220, 125),
    "COAST": (70, 195, 235),
    "SEEK": (210, 195, 85),
    "RECOVER": (210, 130, 215),
    "SEARCH": (70, 150, 235),
    "BACKUP": (65, 120, 235),
    "LOST": (85, 85, 230),
    "NO FRAME": (85, 85, 230),
    "DISARMED": (140, 140, 150),
    "SCANNING": (70, 195, 235),
}

STATE_LABELS: dict[str, str] = {
    "TRACK": "Track",
    "COAST": "Coast",
    "SEEK": "Seek",
    "RECOVER": "Recover",
    "SEARCH": "Search",
    "BACKUP": "Backup",
    "LOST": "Lost",
    "NO FRAME": "No frame",
    "DISARMED": "Disarmed",
    "SCANNING": "Scanning",
}

HEADER_H = 44
TELEMETRY_H = 44
FOOTER_H = 56
DEFAULT_MAP_H = 260


def create_minimap(
    *,
    window_name: str,
    mode_label: str,
    show_paint_feedback: bool,
) -> Minimap:
    """Instantiate the shared Minimap configured with driver constants."""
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


def draw_ground_grid(
    view: np.ndarray,
    cam: GroundCamera,
    sx: float = float(SHOW),
    sy: float = float(SHOW),
) -> None:
    """Draw horizon, period rows, recover band, and road-edge calibration overlay."""
    w = view.shape[1]
    yh = int(round(cam.y_h * sy))
    cv2.line(view, (0, yh), (w - 1, yh), (195, 85, 195), 1)
    cv2.putText(
        view,
        f"Horizon {cam.horizon:.3f}",
        (12, max(14, yh - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (215, 120, 215),
        1,
        cv2.LINE_AA,
    )
    ym = int(round(cam.y_min * sy))
    cv2.line(view, (0, ym), (w - 1, ym), (110, 55, 110), 1)
    for k in (1, 2, 3, 4):
        z = k * P
        xs, ys = cam.to_image(
            np.array([-1.3 * ROAD_HALF_WIDTH, 1.3 * ROAD_HALF_WIDTH]),
            np.array([z, z]),
        )
        cv2.line(
            view,
            (int(round(xs[0] * sx)), int(round(ys[0] * sy))),
            (int(round(xs[1] * sx)), int(round(ys[1] * sy))),
            (185, 185, 70),
            1,
        )
    xs, ys = cam.to_image(
        np.array([-ROAD_HALF_WIDTH, ROAD_HALF_WIDTH]),
        np.array([RECOVER_RANGE, RECOVER_RANGE]),
    )
    cv2.line(
        view,
        (int(round(xs[0] * sx)), int(round(ys[0] * sy))),
        (int(round(xs[1] * sx)), int(round(ys[1] * sy))),
        (195, 85, 195),
        1,
    )
    cv2.putText(
        view,
        "Recover band",
        (int(round(xs[1] * sx)) - 104, int(round(ys[1] * sy)) - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (215, 120, 215),
        1,
        cv2.LINE_AA,
    )
    for x in (-ROAD_HALF_WIDTH, 0.0, ROAD_HALF_WIDTH):
        xs, ys = cam.to_image(np.array([x, x]), np.array([0.6 * P, MAX_RANGE]))
        cv2.line(
            view,
            (int(round(xs[0] * sx)), int(round(ys[0] * sy))),
            (int(round(xs[1] * sx)), int(round(ys[1] * sy))),
            (215, 150, 60),
            1,
        )


def _draw_keycap_row(
    canvas: np.ndarray,
    y_mid: int,
    items: list[tuple[str, str]],
    x_start: int,
    x_max: int,
) -> None:
    """Draw a horizontal row of physical keycap badges + quiet sentence-case labels."""
    x = x_start
    font = cv2.FONT_HERSHEY_SIMPLEX
    cap_scale = 0.34
    lbl_scale = 0.34
    cap_h = 18
    cap_y0 = y_mid - cap_h // 2
    cap_y1 = cap_y0 + cap_h

    for key_txt, label_txt in items:
        (kw, kh), _ = cv2.getTextSize(key_txt, font, cap_scale, 1)
        cap_w = kw + 10
        (lw, _), _ = cv2.getTextSize(label_txt, font, lbl_scale, 1) if label_txt else ((0, 0), 0)
        item_w = cap_w + (4 + lw if label_txt else 0) + 10
        if x + item_w > x_max:
            break

        cv2.rectangle(canvas, (x, cap_y0), (x + cap_w, cap_y1), BG_KEYCAP, -1)
        cv2.rectangle(canvas, (x, cap_y0), (x + cap_w, cap_y1), BORDER_KEYCAP, 1)
        cv2.putText(
            canvas,
            key_txt,
            (x + 5, cap_y0 + (cap_h + kh) // 2 - 1),
            font,
            cap_scale,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )
        if label_txt:
            cv2.putText(
                canvas,
                label_txt,
                (x + cap_w + 4, cap_y0 + (cap_h + kh) // 2 - 1),
                font,
                lbl_scale,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
        x += item_w


def _draw_header(
    head: np.ndarray,
    perc: Perception,
    cmd: Command,
    info: dict[str, Any],
) -> None:
    """Render quiet 44px obsidian top bar with live status dot, detail, color badge, and meta."""
    h, w = head.shape[:2]
    head[:] = BG_VOID
    cv2.line(head, (0, h - 1), (w - 1, h - 1), BORDER_HAIRLINE, 1)

    state = cmd.state
    scol = STATE_COLOURS.get(state, TEXT_PRIMARY)
    label = STATE_LABELS.get(state, state.title())

    # Live status dot + state label
    cy = h // 2
    cv2.circle(head, (16, cy), 5, scol, -1, cv2.LINE_AA)
    cv2.putText(head, label, (28, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_PRIMARY, 1, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)

    # Right side: tabular FPS + proc ms
    fps = float(info.get("fps", 0.0) or 0.0)
    fps_str = f"{fps:2.0f} fps" if fps > 0 else "offline"
    meta_str = f"{perc.proc_ms:4.1f} ms   {fps_str}"
    (mw, _), _ = cv2.getTextSize(meta_str, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    right_edge = w - 16 - mw
    cv2.putText(head, meta_str, (right_edge, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

    # Optional auto-color profile swatch badge or scan progress bar
    if info.get("auto_color"):
        profile = info.get("color_profile")
        if profile is not None:
            plabel = profile.short_label.title()
            (tw, _), _ = cv2.getTextSize(plabel, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
            badge_w = tw + 52
            bx1 = right_edge - 16
            bx0 = bx1 - badge_w
            if bx0 > 28 + sw + 24:
                cv2.rectangle(head, (bx0, 10), (bx1, h - 10), BG_KEYCAP, -1)
                cv2.rectangle(head, (bx0, 10), (bx1, h - 10), BORDER_KEYCAP, 1)
                cv2.rectangle(head, (bx0 + 6, 15), (bx0 + 20, h - 15), profile.road_bgr, -1)
                cv2.rectangle(head, (bx0 + 6, 15), (bx0 + 20, h - 15), BORDER_KEYCAP, 1)
                cv2.rectangle(head, (bx0 + 24, 15), (bx0 + 38, h - 15), profile.dash_bgr, -1)
                cv2.rectangle(head, (bx0 + 24, 15), (bx0 + 38, h - 15), BORDER_KEYCAP, 1)
                cv2.putText(head, plabel, (bx0 + 44, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_SECONDARY, 1, cv2.LINE_AA)
                right_edge = bx0
        elif info.get("scan_progress") is not None:
            prog, total = info["scan_progress"]
            bx1 = right_edge - 16
            bx0 = bx1 - 164
            if bx0 > 28 + sw + 24:
                cv2.rectangle(head, (bx0, 10), (bx1, h - 10), BG_KEYCAP, -1)
                cv2.rectangle(head, (bx0, 10), (bx1, h - 10), BORDER_KEYCAP, 1)
                frac = float(np.clip(prog / max(1, total), 0.0, 1.0))
                bar_x0, bar_x1 = bx0 + 76, bx1 - 8
                cv2.rectangle(head, (bar_x0, cy - 3), (bar_x1, cy + 3), (38, 38, 44), -1)
                fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
                if fill_x > bar_x0:
                    cv2.rectangle(head, (bar_x0, cy - 3), (fill_x, cy + 3), ACCENT, -1)
                cv2.putText(head, f"Scan {prog}/{total}", (bx0 + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_SECONDARY, 1, cv2.LINE_AA)
                right_edge = bx0

    # Quiet detail string between state label and right controls
    detail_x = 28 + sw + 16
    avail_w = right_edge - detail_x - 16
    detail = str(cmd.detail or "").strip()
    if detail and avail_w > 60:
        max_chars = max(8, avail_w // 7)
        if len(detail) > max_chars:
            detail = detail[: max_chars - 3] + "..."
        cv2.putText(head, detail, (detail_x, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_SECONDARY, 1, cv2.LINE_AA)


def _draw_telemetry_strip(
    strip: np.ndarray,
    cmd: Command,
    info: dict[str, Any],
) -> None:
    """Render 44px dark telemetry strip with aligned tabular figures + steering bar."""
    h, w = strip.shape[:2]
    strip[:] = BG_SURFACE
    cv2.line(strip, (0, 0), (w - 1, 0), BORDER_HAIRLINE, 1)
    cv2.line(strip, (0, h - 1), (w - 1, h - 1), BORDER_HAIRLINE, 1)

    gain_val = float(info.get("gain", 0) or 0)
    gain_pct = int(round(100.0 * gain_val / GAIN_MAX)) if gain_val else 0
    trim_val = int(info.get("trim", 0) or 0)
    boost_val = float(info.get("turn_boost", TURN_BOOST))
    shift_val = int(info.get("shift", 0) or 0)
    line_mode = str(info.get("line_mode", "off"))
    bkup_val = f"{info.get('backup_speed', 0)}x" if info.get("backup") else "off"

    # Right-anchored steering deflection gauge
    bar_w = min(200, max(112, w // 5))
    bar_x1 = w - 16
    bar_x0 = bar_x1 - bar_w
    bar_mid = (bar_x0 + bar_x1) // 2
    bar_y0, bar_y1 = 24, 32

    straight = CENTER + trim_val
    steer_delta = int(cmd.steering) - straight
    steer_norm = float(np.clip(steer_delta / float(STEER_LOCK_TICKS), -1.0, 1.0))
    fill_x = bar_mid + int(round(steer_norm * (bar_w // 2)))

    cv2.putText(
        strip,
        f"Steer {int(cmd.steering):3d} ({steer_delta:+d})",
        (bar_x0, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )
    lock_pct = int(round(abs(steer_norm) * 100))
    lock_txt = f"{lock_pct:3d}%"
    (lw, _), _ = cv2.getTextSize(lock_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
    cv2.putText(
        strip,
        lock_txt,
        (bar_x1 - lw, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        ACCENT if lock_pct >= 90 else TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(strip, (bar_x0, bar_y0), (bar_x1, bar_y1), (26, 26, 30), -1)
    if fill_x != bar_mid:
        cv2.rectangle(strip, (min(bar_mid, fill_x), bar_y0), (max(bar_mid, fill_x), bar_y1), ACCENT, -1)
    cv2.line(strip, (bar_mid, bar_y0 - 2), (bar_mid, bar_y1 + 2), TEXT_SECONDARY, 1)
    cv2.rectangle(strip, (bar_x0, bar_y0), (bar_x1, bar_y1), BORDER_KEYCAP, 1)

    # Left: aligned tabular metric columns (label above, figure below)
    metrics: list[tuple[str, str, tuple[int, int, int]]] = [
        ("Throttle", f"{int(cmd.throttle):3d}", TEXT_PRIMARY),
        ("Gain", f"{gain_val:.0f} ({gain_pct}%)", TEXT_PRIMARY),
        ("Boost", f"{boost_val:.0f}", ACCENT if boost_val > 0 else TEXT_SECONDARY),
        ("Speed", f"{shift_val:+d}", TEXT_PRIMARY),
        ("Trim", f"{trim_val:+d}", TEXT_PRIMARY),
        ("Line", line_mode, TEXT_PRIMARY),
        ("Backup", bkup_val, TEXT_PRIMARY if info.get("backup") else TEXT_MUTED),
        ("Steady", "On" if info.get("steady") else "Off", TEXT_PRIMARY if info.get("steady") else TEXT_MUTED),
        ("Flex", "On" if info.get("flex_dashes") else "Off", ACCENT if info.get("flex_dashes") else TEXT_MUTED),
    ]
    if info.get("override"):
        metrics.append(("Override", "On", ACCENT))

    x = 16
    x_limit = bar_x0 - 20
    for lbl, val, vcol in metrics:
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        (vw, _), _ = cv2.getTextSize(val, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        col_w = max(lw, vw) + 20
        if x + col_w > x_limit:
            break
        cv2.putText(strip, lbl, (x, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(strip, val, (x, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, vcol, 1, cv2.LINE_AA)
        x += col_w


def _draw_footer(foot: np.ndarray, info: dict[str, Any]) -> None:
    """Render 56px pitch-black footer with physical keycap badges (row 1: keys 1-12, row 2: tools)."""
    h, w = foot.shape[:2]
    foot[:] = BG_VOID

    row1 = [
        ("A 1", "Arm"),
        ("X 2", "Stop"),
        ("V 3", "Line"),
        ("- 4", ""),
        ("= 5", "Spd"),
        ("S 6", "Steady"),
        ("[ 7", ""),
        ("] 8", "Gain"),
        ("K 9", "Calib"),
        ("9 10", ""),
        ("0 11", "Rev"),
        ("B 12", "Bkup"),
    ]
    row2 = [("T", "Boost")]
    if info.get("auto_color"):
        row2.append(("D", "Rescan"))
    row2.extend([
        ("F", "Flex"),
    ])
    if info.get("has_tuning"):
        row2.append(("E", "Tune"))
    row2.extend([
        ("Z", "Fullscreen"),
        ("< >", "Trim"),
        ("C", "Center"),
        ("N", "Rst"),
        ("G", "Grid"),
        ("O", "Ovr"),
        ("M", "Mask"),
        ("R", "Rec"),
        ("P", "Snap"),
        ("Q", "Quit"),
    ])

    _draw_keycap_row(foot, 16, row1, 12, w - 12)
    _draw_keycap_row(foot, 40, row2, 12, w - 12)


def draw_view(
    perc: Perception,
    cmd: Command,
    info: dict,
    grid: bool,
    show_mask: bool,
    *,
    minimap: Minimap | None = None,
    now: float = 0.0,
    canvas_size: tuple[int, int] | None = None,
    tuning_panel: Any | None = None,
) -> np.ndarray:
    """Render the unified black-themed driving window (video feed + 2D map below it)."""
    work = perc.work
    if show_mask and perc.white_mask is not None:
        base = cv2.cvtColor(perc.white_mask, cv2.COLOR_GRAY2BGR)
        base = cv2.addWeighted(base, 0.8, work, 0.2, 0)
    else:
        base = work

    work_h, work_w = work.shape[:2]
    chrome_h = HEADER_H + TELEMETRY_H + FOOTER_H

    panel_w = 0
    if canvas_size is not None and canvas_size[0] >= 480 and canvas_size[1] >= chrome_h + 220:
        total_w, total_h = int(canvas_size[0]), int(canvas_size[1])
        if tuning_panel is not None:
            panel_w = tuning_panel.desired_width(total_w)
        w = max(480, total_w - panel_w)
        if total_w - w < panel_w:
            panel_w = 0
        body_h = total_h - chrome_h
        if minimap is not None:
            video_h = max(120, int(round(body_h * 0.62)))
            map_h = max(100, body_h - video_h)
        else:
            video_h = body_h
            map_h = 0
    else:
        w = work_w * SHOW
        video_h = work_h * SHOW
        map_h = DEFAULT_MAP_H if minimap is not None else 0
        total_h = chrome_h + video_h + map_h
        if tuning_panel is not None:
            panel_w = tuning_panel.desired_width(w + 310)
        total_w = w + panel_w

    sx = w / float(work_w)
    sy = video_h / float(work_h)

    # Allocate full unified obsidian canvas
    canvas = np.full((total_h, total_w, 3), BG_VOID, np.uint8)
    main = canvas[:, :w]

    # 1. Header
    y_cursor = 0
    _draw_header(main[y_cursor : y_cursor + HEADER_H], perc, cmd, info)
    y_cursor += HEADER_H

    # 2. Full-width video feed with accurately scaled overlays
    view = cv2.resize(base, (w, video_h), interpolation=cv2.INTER_LINEAR)
    cam = perc.cam
    if grid and cam is not None:
        draw_ground_grid(view, cam, sx=sx, sy=sy)

    paint_colour = {"curb": (0, 0, 230), "grass": (60, 210, 80), "sand": (40, 185, 235)}
    if perc.paint_masks:
        cut_row = int(round(cam.y_min * sy)) if cam is not None else 0
        tint = view.copy()
        outlines = []
        for name, mask in perc.paint_masks.items():
            if not mask.any():
                continue
            big = cv2.resize(mask, (w, video_h), interpolation=cv2.INTER_NEAREST)
            big[:cut_row] = 0
            tint[big > 0] = paint_colour[name]
            outlines.append((big, paint_colour[name]))
        view[:] = cv2.addWeighted(view, 0.68, tint, 0.32, 0)
        for big, colour in outlines:
            contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(view, contours, -1, colour, 2)
    for rx, ry, reason in perc.rejects:
        if reason in paint_colour:
            cv2.drawMarker(
                view,
                (int(round(rx * sx)), int(round(ry * sy))),
                paint_colour[reason],
                cv2.MARKER_TILTED_CROSS,
                14,
                2,
            )

    chain_ids = {id(d) for d in perc.chain}
    scale_avg = 0.5 * (sx + sy)
    for d in perc.dashes:
        chained = id(d) in chain_ids
        colour = (115, 220, 125) if chained else (70, 195, 235) if d.reachable else (130, 130, 138)
        r = max(4, int(round(max(d.w, d.h) * scale_avg / 2.0)) + 2)
        cv2.circle(view, (int(round(d.x * sx)), int(round(d.y * sy))), r, colour, 2 if chained else 1, cv2.LINE_AA)
    if cam is not None and len(perc.path) >= 2:
        xs, ys = cam.to_image(perc.path[:, 0], perc.path[:, 1])
        pts = np.stack([xs * sx, ys * sy], axis=1).astype(np.int32)
        cv2.polylines(view, [pts], False, (70, 225, 235), 2, cv2.LINE_AA)
    if cam is not None and perc.target is not None:
        tx, ty = cam.to_image(perc.target[0], perc.target[1])
        pt_t = (int(round(tx * sx)), int(round(ty * sy)))
        cv2.drawMarker(view, pt_t, (85, 85, 235), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.line(view, (w // 2, video_h - 1), pt_t, (85, 85, 235), 1, cv2.LINE_AA)

    main[y_cursor : y_cursor + video_h] = view
    y_cursor += video_h

    # 3. Full-width 2D Bird's-Eye Map directly below the video feed
    if minimap is not None and map_h > 0:
        cv2.line(main, (0, y_cursor), (w - 1, y_cursor), BORDER_HAIRLINE, 1)
        minimap.draw_embedded_map(
            main[y_cursor : y_cursor + map_h],
            perc,
            cmd,
            info,
            now,
        )
        y_cursor += map_h

    # 4. Telemetry & Steering Strip
    _draw_telemetry_strip(main[y_cursor : y_cursor + TELEMETRY_H], cmd, info)
    y_cursor += TELEMETRY_H

    # 5. Keycap Footer
    _draw_footer(main[y_cursor : y_cursor + FOOTER_H], info)

    # 6. Optional live settings drawer (right side)
    if tuning_panel is not None and panel_w > 0:
        tuning_panel.draw(canvas[:, w : w + panel_w], x_offset=w)
    return canvas
