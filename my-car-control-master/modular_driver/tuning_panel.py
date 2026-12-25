"""Black-themed live settings drawer rendered inside the unified OpenCV window.

Allows adjusting perception parameters (far-range/curve lookahead and CIE Lab
color/road tolerances) in real time using mouse drag, [-] / [+] buttons, or
scroll wheel, without stealing keyboard focus or opening a second window.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .config import (
    AUTO_GAP_ABS_MARGIN,
    AUTO_HI_THR,
    AUTO_LO_THR,
    AUTO_MAX_DASH_CHROMA,
    AUTO_ORTHO_FREE,
    AUTO_ORTHO_PENALTY,
    AUTO_ROAD_AB_TOL,
    AUTO_ROAD_DRIFT_MAX,
    AUTO_ROAD_L_TOL,
    AUTO_ROAD_SCORE_MAX,
    AUTO_SPEED,
    AUTO_SPEED_MAX_SHIFT,
    AUTO_SPEED_MIN_SHIFT,
    AUTO_SPEED_SHIFT_CEIL,
    AUTO_SPEED_SHIFT_FLOOR,
    AUTO_SPEED_SHIFT_STEP,
    MAP_MEMORY,
    P,
    TURN_BOOST,
)
from .perception_auto_far import (
    CORNER_FREE_RELEASE,
    CORNER_LOOKAHEAD_MAX,
    FAR_COARSE_SLOPE,
    FAR_HI_SCALE,
    FAR_LO_SCALE,
    FAR_MAX_CHAIN,
    FAR_MAX_RANGE,
    FAR_MAX_WIDTH_FRAC,
    FAR_MIN_AREA,
    FAR_MIN_CONTRAST,
    FAR_RING_P85_MAX,
    FAR_START_RANGE,
    FAR_TRANSITION_AXIS_MAX_DEG,
    FAR_UNORIENTED_MAX_DEG,
    FarAdaptiveDashFinder,
)

# Palette matches display.py (BGR)
BG_VOID = (6, 6, 7)
BG_SURFACE = (11, 11, 13)
BG_KEYCAP = (22, 22, 26)
BG_KEYCAP_HOVER = (34, 34, 40)
BORDER_HAIRLINE = (34, 34, 40)
BORDER_KEYCAP = (54, 54, 62)

TEXT_PRIMARY = (240, 240, 244)
TEXT_SECONDARY = (168, 168, 176)
TEXT_MUTED = (104, 104, 114)
ACCENT = (235, 180, 70)


@dataclass
class TuningParam:
    """Single editable numeric parameter displayed as a slider row."""

    key: str
    label: str
    tab: int
    min_val: float
    max_val: float
    step: float
    default: float
    fmt: str
    getter: Callable[[], float]
    setter: Callable[[float], None]
    unit: str = ""

    def clamp_quantize(self, val: float) -> float:
        snapped = round((val - self.min_val) / self.step) * self.step + self.min_val
        return float(np.clip(snapped, self.min_val, self.max_val))

    def set_value(self, val: float) -> None:
        self.setter(self.clamp_quantize(val))

    def is_modified(self) -> bool:
        return abs(self.getter() - self.default) > 0.25 * self.step

    def format_value(self) -> str:
        txt = self.fmt.format(self.getter())
        return f"{txt}{self.unit}" if self.unit else txt


class TuningPanel:
    """Toggleable, mouse-interactive right-side drawer for live OpenCV tuning."""

    def __init__(self, tabs: list[str], params: list[TuningParam]) -> None:
        self.tabs = list(tabs)
        self.params = list(params)
        self.visible = True
        self.active_tab = 0

        self._dragging_param: TuningParam | None = None
        self._x_offset = 0
        self._width = 0
        self._height = 0

        # Hit-test rects in full-canvas coordinates: (x0, y0, x1, y1)
        self._tab_rects: list[tuple[int, int, int, int]] = []
        self._row_rects: list[
            tuple[
                TuningParam,
                tuple[int, int, int, int],  # full row rect (wheel hover)
                tuple[int, int, int, int],  # minus button
                tuple[int, int, int, int],  # slider track
                tuple[int, int, int, int],  # plus button
            ]
        ] = []
        self._btn_rects: dict[str, tuple[int, int, int, int]] = {}

        self._flash_text = ""
        self._flash_until = 0.0

    def desired_width(self, total_w: int) -> int:
        if not self.visible or total_w < 640:
            return 0
        return 310 if total_w >= 940 else 260

    def _tab_params(self) -> list[TuningParam]:
        return [p for p in self.params if p.tab == self.active_tab]

    def _flash(self, text: str, duration: float = 2.0) -> None:
        self._flash_text = text
        self._flash_until = time.monotonic() + duration

    @staticmethod
    def _hit(rect: tuple[int, int, int, int], x: int, y: int) -> bool:
        x0, y0, x1, y1 = rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def print_settings(self) -> None:
        print("\n=== Live Auto-Far Settings ===")
        for tab_idx, tab_name in enumerate(self.tabs):
            print(f"[{tab_name}]")
            for p in self.params:
                if p.tab == tab_idx:
                    mark = " *" if p.is_modified() else ""
                    print(f"  {p.key:24s} = {p.format_value()}{mark}")
        print("==============================\n")
        self._flash("Printed to console")

    def reset_active_tab(self) -> None:
        # Two passes ensure coupled min/max sliders always converge to exact defaults.
        for _ in range(2):
            for p in self._tab_params():
                p.set_value(p.default)
        self._flash(f"Reset {self.tabs[self.active_tab]}")

    # -------------------------------------------------------------- drawing
    def draw(self, roi: np.ndarray, *, x_offset: int) -> None:
        h, w = roi.shape[:2]
        roi[:] = BG_VOID
        self._x_offset = int(x_offset)
        self._width = int(w)
        self._height = int(h)
        self._tab_rects = []
        self._row_rects = []
        self._btn_rects = {}

        font = cv2.FONT_HERSHEY_SIMPLEX
        pad = 12

        # 1px left divider border
        cv2.line(roi, (0, 0), (0, h - 1), BORDER_HAIRLINE, 1)

        # Header (44px)
        head_h = 44
        cv2.line(roi, (0, head_h - 1), (w - 1, head_h - 1), BORDER_HAIRLINE, 1)
        cv2.putText(roi, "Live Settings", (pad, 27), font, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        hint = "[E] Hide"
        (hw, _), _ = cv2.getTextSize(hint, font, 0.34, 1)
        cv2.putText(roi, hint, (w - pad - hw, 26), font, 0.34, TEXT_MUTED, 1, cv2.LINE_AA)

        # Tab switcher (34px)
        tab_y0 = head_h + 6
        tab_h = 28
        tab_gap = 6
        n_tabs = max(1, len(self.tabs))
        tab_w = (w - 2 * pad - tab_gap * (n_tabs - 1)) // n_tabs
        for idx, tname in enumerate(self.tabs):
            tx0 = pad + idx * (tab_w + tab_gap)
            tx1 = tx0 + tab_w
            active = idx == self.active_tab
            cv2.rectangle(roi, (tx0, tab_y0), (tx1, tab_y0 + tab_h), BG_KEYCAP if active else BG_SURFACE, -1)
            cv2.rectangle(roi, (tx0, tab_y0), (tx1, tab_y0 + tab_h), ACCENT if active else BORDER_HAIRLINE, 1)
            (tw, th), _ = cv2.getTextSize(tname, font, 0.35, 1)
            cv2.putText(
                roi,
                tname,
                (tx0 + max(4, (tab_w - tw) // 2), tab_y0 + (tab_h + th) // 2 - 1),
                font,
                0.35,
                TEXT_PRIMARY if active else TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
            self._tab_rects.append((x_offset + tx0, tab_y0, x_offset + tx1, tab_y0 + tab_h))

        # Bottom action bar (44px)
        foot_h = 44
        foot_y0 = h - foot_h
        cv2.line(roi, (0, foot_y0), (w - 1, foot_y0), BORDER_HAIRLINE, 1)

        btn_h = 26
        btn_y0 = foot_y0 + (foot_h - btn_h) // 2
        btn_gap = 8
        btn_w = (w - 2 * pad - btn_gap) // 2
        for idx, (bkey, blbl) in enumerate([("reset", "Reset Tab"), ("print", "Print")]):
            bx0 = pad + idx * (btn_w + btn_gap)
            bx1 = bx0 + btn_w
            cv2.rectangle(roi, (bx0, btn_y0), (bx1, btn_y0 + btn_h), BG_KEYCAP, -1)
            cv2.rectangle(roi, (bx0, btn_y0), (bx1, btn_y0 + btn_h), BORDER_KEYCAP, 1)
            (bw_txt, bh_txt), _ = cv2.getTextSize(blbl, font, 0.35, 1)
            cv2.putText(
                roi,
                blbl,
                (bx0 + max(4, (btn_w - bw_txt) // 2), btn_y0 + (btn_h + bh_txt) // 2 - 1),
                font,
                0.35,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
            self._btn_rects[bkey] = (x_offset + bx0, btn_y0, x_offset + bx1, btn_y0 + btn_h)

        # Optional 2s toast above footer
        list_y0 = tab_y0 + tab_h + 10
        list_y1 = foot_y0 - 6
        if self._flash_text and time.monotonic() < self._flash_until:
            list_y1 -= 18
            (fw, _), _ = cv2.getTextSize(self._flash_text, font, 0.34, 1)
            cv2.putText(
                roi,
                self._flash_text,
                (max(pad, (w - fw) // 2), foot_y0 - 8),
                font,
                0.34,
                ACCENT,
                1,
                cv2.LINE_AA,
            )

        # Slider rows evenly spaced inside [list_y0, list_y1]
        items = self._tab_params()
        if not items:
            return
        avail_h = max(120, list_y1 - list_y0)
        row_h = min(46, max(28, avail_h // len(items)))
        compact = row_h < 35

        btn_sq = 18 if compact else 20
        for idx, p in enumerate(items):
            ry0 = list_y0 + idx * row_h
            ry1 = ry0 + row_h
            if ry1 > list_y1 + 2:
                break

            val = p.getter()
            mod = p.is_modified()
            frac = float(np.clip((val - p.min_val) / max(p.max_val - p.min_val, 1e-9), 0.0, 1.0))

            # Top row: label (left) + value (right)
            lbl_y = ry0 + (11 if compact else 14)
            cv2.putText(roi, p.label, (pad, lbl_y), font, 0.33 if compact else 0.35, TEXT_SECONDARY, 1, cv2.LINE_AA)
            vtxt = p.format_value()
            (vw, _), _ = cv2.getTextSize(vtxt, font, 0.34 if compact else 0.36, 1)
            cv2.putText(
                roi,
                vtxt,
                (w - pad - vw, lbl_y),
                font,
                0.34 if compact else 0.36,
                ACCENT if mod else TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

            # Bottom row: [-]  [====o---]  [+]
            ctrl_cy = ry0 + (22 if compact else 29)
            by0 = ctrl_cy - btn_sq // 2
            by1 = by0 + btn_sq

            minus_x0, minus_x1 = pad, pad + btn_sq
            plus_x1 = w - pad
            plus_x0 = plus_x1 - btn_sq

            for bx0, bx1, sym in ((minus_x0, minus_x1, "-"), (plus_x0, plus_x1, "+")):
                cv2.rectangle(roi, (bx0, by0), (bx1, by1), BG_KEYCAP, -1)
                cv2.rectangle(roi, (bx0, by0), (bx1, by1), BORDER_KEYCAP, 1)
                (sw, sh), _ = cv2.getTextSize(sym, font, 0.38, 1)
                cv2.putText(
                    roi,
                    sym,
                    (bx0 + (btn_sq - sw) // 2, by0 + (btn_sq + sh) // 2 - 1),
                    font,
                    0.38,
                    TEXT_PRIMARY,
                    1,
                    cv2.LINE_AA,
                )

            tr_x0 = minus_x1 + 8
            tr_x1 = plus_x0 - 8
            tr_y0 = ctrl_cy - 2
            tr_y1 = ctrl_cy + 2
            cv2.rectangle(roi, (tr_x0, tr_y0), (tr_x1, tr_y1), (32, 32, 38), -1)
            knob_x = tr_x0 + int(round((tr_x1 - tr_x0) * frac))
            if knob_x > tr_x0:
                cv2.rectangle(roi, (tr_x0, tr_y0), (knob_x, tr_y1), ACCENT if mod else TEXT_SECONDARY, -1)
            cv2.circle(
                roi,
                (knob_x, ctrl_cy),
                5 if compact else 6,
                ACCENT if mod else TEXT_PRIMARY,
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(roi, (knob_x, ctrl_cy), 5 if compact else 6, BG_VOID, 1, cv2.LINE_AA)

            # Subtle row separator
            if idx < len(items) - 1:
                cv2.line(roi, (pad, ry1 - 1), (w - pad, ry1 - 1), (20, 20, 24), 1)

            self._row_rects.append(
                (
                    p,
                    (x_offset, ry0, x_offset + w, ry1),
                    (x_offset + minus_x0, by0, x_offset + minus_x1, by1),
                    (x_offset + tr_x0 - 4, by0 - 2, x_offset + tr_x1 + 4, by1 + 2),
                    (x_offset + plus_x0, by0, x_offset + plus_x1, by1),
                )
            )

    # -------------------------------------------------------- mouse handling
    def _set_from_track(self, p: TuningParam, track: tuple[int, int, int, int], x: int) -> None:
        tx0, _, tx1, _ = track
        # Remove the +/-4px horizontal hit padding
        inner0, inner1 = tx0 + 4, tx1 - 4
        span = max(1, inner1 - inner0)
        frac = float(np.clip((x - inner0) / float(span), 0.0, 1.0))
        p.set_value(p.min_val + frac * (p.max_val - p.min_val))

    def on_mouse(self, event: int, x: int, y: int, flags: int, userdata=None) -> None:
        if not self.visible:
            self._dragging_param = None
            return

        if event == cv2.EVENT_LBUTTONUP:
            self._dragging_param = None
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if self._dragging_param is not None:
                for p, _, _, track, _ in self._row_rects:
                    if p is self._dragging_param:
                        self._set_from_track(p, track, x)
                        break
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            delta = 1 if flags > 0 else -1
            for p, row_rect, _, _, _ in self._row_rects:
                if self._hit(row_rect, x, y):
                    p.set_value(p.getter() + delta * p.step)
                    break
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            for idx, trect in enumerate(self._tab_rects):
                if self._hit(trect, x, y):
                    self.active_tab = idx
                    self._dragging_param = None
                    return

            reset_rect = self._btn_rects.get("reset")
            if reset_rect is not None and self._hit(reset_rect, x, y):
                self.reset_active_tab()
                return

            print_rect = self._btn_rects.get("print")
            if print_rect is not None and self._hit(print_rect, x, y):
                self.print_settings()
                return

            for p, _, minus_rect, track_rect, plus_rect in self._row_rects:
                if self._hit(minus_rect, x, y):
                    p.set_value(p.getter() - p.step)
                    return
                if self._hit(plus_rect, x, y):
                    p.set_value(p.getter() + p.step)
                    return
                if self._hit(track_rect, x, y):
                    self._dragging_param = p
                    self._set_from_track(p, track_rect, x)
                    return


def build_auto_speed_tuning_panel(controller, finder=None) -> TuningPanel:
    """Build a compact toggleable live drive settings drawer (starts hidden; press E to show)."""
    params = [
        TuningParam(
            "AUTO_SPEED", "Auto speed (0/1)", 0, 0, 1, 1,
            1.0 if AUTO_SPEED else 0.0, "{:.0f}",
            lambda: 1.0 if controller.auto_speed else 0.0,
            lambda v: setattr(controller, "auto_speed", bool(round(v))),
        ),
        TuningParam(
            "AUTO_SPEED_MIN_SHIFT", "Min speed shift", 0,
            float(AUTO_SPEED_SHIFT_FLOOR), float(AUTO_SPEED_SHIFT_CEIL),
            float(AUTO_SPEED_SHIFT_STEP), float(AUTO_SPEED_MIN_SHIFT), "{:+.0f}",
            lambda: float(controller.auto_speed_min),
            lambda v: controller.set_auto_speed_bounds(min_shift=int(round(v))),
        ),
        TuningParam(
            "AUTO_SPEED_MAX_SHIFT", "Max speed shift", 0,
            float(AUTO_SPEED_SHIFT_FLOOR), float(AUTO_SPEED_SHIFT_CEIL),
            float(AUTO_SPEED_SHIFT_STEP), float(AUTO_SPEED_MAX_SHIFT), "{:+.0f}",
            lambda: float(controller.auto_speed_max),
            lambda v: controller.set_auto_speed_bounds(max_shift=int(round(v))),
        ),
        TuningParam(
            "MAP_MEMORY", "Map memory (0/1)", 0, 0, 1, 1,
            1.0 if MAP_MEMORY else 0.0, "{:.0f}",
            lambda: 1.0 if controller.map_memory_enabled else 0.0,
            lambda v: (
                setattr(controller, "map_memory_enabled", bool(round(v))),
                None if bool(round(v)) else controller.map_memory.reset(),
            ),
        ),
        TuningParam(
            "TURN_BOOST", "Turn boost", 0, 0, 6, 1,
            float(TURN_BOOST), "{:.0f}",
            lambda: float(controller.turn_boost),
            lambda v: setattr(controller, "turn_boost", float(v)),
        ),
    ]
    if finder is not None:
        get_finder = finder if callable(finder) else (lambda: finder)
        params.append(
            TuningParam(
                "CENTER_ADJUST_PCT", "Lane center", 0, 0.0, 100.0, 2.0,
                0.0, "{:.0f}",
                lambda: float(get_finder().center_adjust_pct),
                lambda v: setattr(get_finder(), "center_adjust_pct", float(v)),
                "%",
            )
        )
    panel = TuningPanel(tabs=["Drive"], params=params)
    panel.visible = False
    return panel


def build_auto_far_tuning_panel(
    finder: FarAdaptiveDashFinder,
    extra_top_ref: list[float] | None = None,
    controller=None,
) -> TuningPanel:
    """Build the live tuning panel for ``drive_auto_far.py`` (including Auto Speed when wired)."""
    params: list[TuningParam] = [
        # ---------------- Tab 0: Far / Curve ----------------
        TuningParam(
            "FAR_MAX_RANGE", "Max range (P)", 0, 4.5, 11.0, 0.25,
            round(FAR_MAX_RANGE / P, 2), "{:.2f}",
            lambda: finder.max_range / P,
            lambda v: setattr(finder, "max_range", float(v) * P),
            "P",
        ),
        TuningParam(
            "FAR_START_RANGE", "Far start (P)", 0, 1.5, 5.0, 0.25,
            round(FAR_START_RANGE / P, 2), "{:.2f}",
            lambda: finder.far_start_range / P,
            lambda v: setattr(finder, "far_start_range", float(v) * P),
            "P",
        ),
        TuningParam(
            "FAR_LO_SCALE", "Far lo scale", 0, 0.40, 1.00, 0.02,
            FAR_LO_SCALE, "{:.2f}",
            lambda: finder.far_lo_scale,
            lambda v: setattr(finder, "far_lo_scale", float(v)),
        ),
        TuningParam(
            "FAR_HI_SCALE", "Far hi scale", 0, 0.40, 1.00, 0.02,
            FAR_HI_SCALE, "{:.2f}",
            lambda: finder.far_hi_scale,
            lambda v: setattr(finder, "far_hi_scale", float(v)),
        ),
        TuningParam(
            "FAR_MIN_AREA", "Far min area", 0, 2, 15, 1,
            float(FAR_MIN_AREA), "{:.0f}",
            lambda: float(finder.far_min_area),
            lambda v: setattr(finder, "far_min_area", int(round(v))),
            "px",
        ),
        TuningParam(
            "FAR_MIN_CONTRAST", "Far contrast", 0, 1.05, 2.00, 0.02,
            FAR_MIN_CONTRAST, "{:.2f}",
            lambda: finder.far_min_contrast,
            lambda v: setattr(finder, "far_min_contrast", float(v)),
        ),
        TuningParam(
            "FAR_RING_P85_MAX", "Far ring p85", 0, 0.75, 0.98, 0.01,
            FAR_RING_P85_MAX, "{:.2f}",
            lambda: finder.far_ring_p85_max,
            lambda v: setattr(finder, "far_ring_p85_max", float(v)),
        ),
        TuningParam(
            "FAR_MAX_WIDTH_FRAC", "Far max width", 0, 0.06, 0.35, 0.01,
            FAR_MAX_WIDTH_FRAC, "{:.2f}",
            lambda: finder.far_max_width_frac,
            lambda v: setattr(finder, "far_max_width_frac", float(v)),
        ),
        TuningParam(
            "FAR_MAX_CHAIN", "Max chain", 0, 4, 16, 1,
            float(FAR_MAX_CHAIN), "{:.0f}",
            lambda: float(finder.far_max_chain),
            lambda v: setattr(finder, "far_max_chain", int(round(v))),
        ),
        TuningParam(
            "FAR_UNORIENTED_MAX_DEG", "Unorient deg", 0, 15, 80, 1,
            FAR_UNORIENTED_MAX_DEG, "{:.0f}",
            lambda: finder.far_unoriented_max_deg,
            lambda v: setattr(finder, "far_unoriented_max_deg", float(v)),
            " deg",
        ),
        TuningParam(
            "FAR_TRANSITION_AXIS_MAX_DEG", "Trans axis deg", 0, 20, 75, 1,
            FAR_TRANSITION_AXIS_MAX_DEG, "{:.0f}",
            lambda: finder.far_transition_axis_max_deg,
            lambda v: setattr(finder, "far_transition_axis_max_deg", float(v)),
            " deg",
        ),
        TuningParam(
            "FAR_COARSE_SLOPE", "Coarse slope", 0, 0.05, 0.60, 0.01,
            FAR_COARSE_SLOPE, "{:.2f}",
            lambda: finder.far_coarse_slope,
            lambda v: setattr(finder, "far_coarse_slope", float(v)),
        ),
        TuningParam(
            "CORNER_LOOKAHEAD_MAX", "Corner LA (P)", 0, 2.00, 4.50, 0.05,
            round(CORNER_LOOKAHEAD_MAX / P, 2), "{:.2f}",
            lambda: finder.corner_lookahead_max / P,
            lambda v: setattr(finder, "corner_lookahead_max", float(v) * P),
            "P",
        ),
        TuningParam(
            "CORNER_FREE_RELEASE", "Free release", 0, 0.05, 0.60, 0.02,
            CORNER_FREE_RELEASE, "{:.2f}",
            lambda: finder.corner_free_release,
            lambda v: setattr(finder, "corner_free_release", float(v)),
        ),
    ]

    if extra_top_ref is not None:
        default_top_pct = float(round(extra_top_ref[0] * 100.0))
        params.append(
            TuningParam(
                "EXTRA_TOP_VIEW", "Top view (%)", 0, 0, 25, 1,
                default_top_pct, "{:.0f}",
                lambda: extra_top_ref[0] * 100.0,
                lambda v: extra_top_ref.__setitem__(0, float(v) / 100.0),
                "%",
            )
        )

    # ---------------- Tab 1: Lab / Color (perception_auto) ----------------
    params.extend([
        TuningParam(
            "AUTO_LO_THR", "Low thr", 1, 60, 180, 2,
            float(AUTO_LO_THR), "{:.0f}",
            lambda: finder.auto_lo_thr,
            lambda v: setattr(finder, "auto_lo_thr", float(v)),
        ),
        TuningParam(
            "AUTO_HI_THR", "High thr", 1, 90, 220, 2,
            float(AUTO_HI_THR), "{:.0f}",
            lambda: finder.auto_hi_thr,
            lambda v: setattr(finder, "auto_hi_thr", float(v)),
        ),
        TuningParam(
            "AUTO_ORTHO_FREE", "Ortho free", 1, 5, 60, 1,
            float(AUTO_ORTHO_FREE), "{:.0f}",
            lambda: finder.auto_ortho_free,
            lambda v: setattr(finder, "auto_ortho_free", float(v)),
        ),
        TuningParam(
            "AUTO_ORTHO_PENALTY", "Ortho penalty", 1, 0.0, 3.0, 0.1,
            float(AUTO_ORTHO_PENALTY), "{:.1f}",
            lambda: finder.auto_ortho_penalty,
            lambda v: setattr(finder, "auto_ortho_penalty", float(v)),
        ),
        TuningParam(
            "AUTO_MAX_DASH_CHROMA", "Dash chroma", 1, 15, 90, 1,
            float(AUTO_MAX_DASH_CHROMA), "{:.0f}",
            lambda: finder.auto_max_dash_chroma,
            lambda v: setattr(finder, "auto_max_dash_chroma", float(v)),
        ),
        TuningParam(
            "AUTO_ROAD_L_TOL", "Road L tol", 1, 15, 90, 1,
            float(AUTO_ROAD_L_TOL), "{:.0f}",
            lambda: finder.auto_road_l_tol,
            lambda v: setattr(finder, "auto_road_l_tol", float(v)),
        ),
        TuningParam(
            "AUTO_ROAD_AB_TOL", "Road ab tol", 1, 10, 70, 1,
            float(AUTO_ROAD_AB_TOL), "{:.0f}",
            lambda: finder.auto_road_ab_tol,
            lambda v: setattr(finder, "auto_road_ab_tol", float(v)),
        ),
        TuningParam(
            "AUTO_ROAD_SCORE_MAX", "Road score max", 1, 60, 160, 2,
            float(AUTO_ROAD_SCORE_MAX), "{:.0f}",
            lambda: finder.auto_road_score_max,
            lambda v: setattr(finder, "auto_road_score_max", float(v)),
        ),
        TuningParam(
            "AUTO_ROAD_DRIFT_MAX", "Road drift max", 1, 0, 60, 1,
            float(AUTO_ROAD_DRIFT_MAX), "{:.0f}",
            lambda: finder.auto_road_drift_max,
            lambda v: setattr(finder, "auto_road_drift_max", float(v)),
        ),
        TuningParam(
            "AUTO_GAP_ABS_MARGIN", "Gap margin", 1, 4, 40, 1,
            float(AUTO_GAP_ABS_MARGIN), "{:.0f}",
            lambda: finder.gap_abs_margin,
            lambda v: setattr(finder, "gap_abs_margin", float(v)),
        ),
    ])

    tabs = ["Far/Curve", "Lab/Color"]
    if controller is not None:
        tabs.append("Auto Spd")
        params.extend([
            TuningParam(
                "AUTO_SPEED", "Auto speed (0/1)", 2, 0, 1, 1,
                1.0 if AUTO_SPEED else 0.0, "{:.0f}",
                lambda: 1.0 if controller.auto_speed else 0.0,
                lambda v: setattr(controller, "auto_speed", bool(round(v))),
            ),
            TuningParam(
                "AUTO_SPEED_MIN_SHIFT", "Min shift", 2,
                float(AUTO_SPEED_SHIFT_FLOOR), float(AUTO_SPEED_SHIFT_CEIL),
                float(AUTO_SPEED_SHIFT_STEP), float(AUTO_SPEED_MIN_SHIFT), "{:+.0f}",
                lambda: float(controller.auto_speed_min),
                lambda v: controller.set_auto_speed_bounds(min_shift=int(round(v))),
            ),
            TuningParam(
                "AUTO_SPEED_MAX_SHIFT", "Max shift", 2,
                float(AUTO_SPEED_SHIFT_FLOOR), float(AUTO_SPEED_SHIFT_CEIL),
                float(AUTO_SPEED_SHIFT_STEP), float(AUTO_SPEED_MAX_SHIFT), "{:+.0f}",
                lambda: float(controller.auto_speed_max),
                lambda v: controller.set_auto_speed_bounds(max_shift=int(round(v))),
            ),
            TuningParam(
                "MAP_MEMORY", "Map memory (0/1)", 2, 0, 1, 1,
                1.0 if MAP_MEMORY else 0.0, "{:.0f}",
                lambda: 1.0 if controller.map_memory_enabled else 0.0,
                lambda v: (
                    setattr(controller, "map_memory_enabled", bool(round(v))),
                    None if bool(round(v)) else controller.map_memory.reset(),
                ),
            ),
            TuningParam(
                "CENTER_ADJUST_PCT", "Lane center", 2, 0.0, 100.0, 2.0,
                0.0, "{:.0f}",
                lambda: float(finder.center_adjust_pct),
                lambda v: setattr(finder, "center_adjust_pct", float(v)),
                "%",
            ),
        ])
    else:
        params.append(
            TuningParam(
                "CENTER_ADJUST_PCT", "Lane center", 0, 0.0, 100.0, 2.0,
                0.0, "{:.0f}",
                lambda: float(finder.center_adjust_pct),
                lambda v: setattr(finder, "center_adjust_pct", float(v)),
                "%",
            )
        )

    return TuningPanel(tabs=tabs, params=params)
