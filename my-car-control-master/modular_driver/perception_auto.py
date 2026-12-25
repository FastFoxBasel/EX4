"""Auto-calibrating CIE Lab dash perception and pre-drive mat colour scanner.

Learns the road colour and neutral dash polarity/colour (bright white or dark
black dashes on any road colour — black, white, grey, reddish, tan, etc.) from
the path in front of the car before driving, then projects each frame onto the
learned road -> dash CIE Lab axis so ``BaseDashFinder``'s existing geometry,
beam-search chaining, horizon tracking, and pure-pursuit pipeline run unchanged.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import accel
from .camera import GroundCamera, PreparedFrame, prepare_frame
from .config import (
    AUTO_DASH_SCORE_PEAK,
    AUTO_GAP_ABS_MARGIN,
    AUTO_HI_THR,
    AUTO_LO_THR,
    AUTO_MAX_DASH_CHROMA,
    AUTO_MIN_COLOR_SEP,
    AUTO_ORTHO_FREE,
    AUTO_ORTHO_PENALTY,
    AUTO_ROAD_AB_TOL,
    AUTO_ROAD_DRIFT_MAX,
    AUTO_ROAD_L_TOL,
    AUTO_ROAD_SCORE_BASE,
    AUTO_ROAD_SCORE_MAX,
    AUTO_SCAN_CONFIRM_FRAMES,
    AUTO_SCAN_MIN_CHAIN,
    AUTO_SCAN_WINDOW,
    HORIZON_FRACTION,
)
from .models import Dash, Perception
from .perception_base import BaseDashFinder


@dataclass(frozen=True)
class ColorProfile:
    """Locked road + dash colour description learned from the starting path."""

    polarity: str                          # "bright" or "dark"
    road_lab: tuple[float, float, float]   # OpenCV 8-bit Lab (L, a, b)
    dash_lab: tuple[float, float, float]   # OpenCV 8-bit Lab (L, a, b)
    road_bgr: tuple[int, int, int]         # representative BGR swatch for HUD
    dash_bgr: tuple[int, int, int]         # representative BGR swatch for HUD
    road_name: str
    dash_name: str
    color_sep: float                       # ||dash_lab - road_lab|| in Lab units

    @property
    def short_label(self) -> str:
        return f"{self.dash_name} on {self.road_name}"


@dataclass
class ScanResult:
    """Output of a single pre-drive colour-scan frame."""

    locked_profile: ColorProfile | None
    preview_perc: Perception
    status_text: str
    progress: int
    total: int
    leading_polarity: str | None = None
    best_horizon: float = HORIZON_FRACTION


def lab_to_bgr(lab: tuple[float, float, float] | np.ndarray) -> tuple[int, int, int]:
    """Convert a single OpenCV 8-bit Lab triple to a (B, G, R) integer tuple."""
    arr = np.clip(np.round(np.asarray(lab, dtype=np.float32)), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def describe_color_lab(lab: tuple[float, float, float] | np.ndarray) -> str:
    """Return a concise human-readable name for an OpenCV 8-bit CIE Lab colour."""
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    da, db = a - 128.0, b - 128.0
    chroma = math.hypot(da, db)
    if chroma < 16.0:
        if L < 55.0:
            return "BLACK"
        if L < 105.0:
            return "DARK GREY"
        if L < 165.0:
            return "GREY"
        if L < 210.0:
            return "LIGHT GREY"
        return "WHITE"
    ang = math.degrees(math.atan2(db, da)) % 360.0
    if ang >= 330.0 or ang < 42.0:
        return "REDDISH"
    if ang < 70.0:
        return "TAN" if (L > 135.0 and chroma < 40.0) else "ORANGE"
    if ang < 115.0:
        return "YELLOWISH"
    if ang < 175.0:
        return "GREENISH"
    if ang < 225.0:
        return "CYAN"
    if ang < 285.0:
        return "BLUISH"
    return "PURPLISH"


def estimate_road_lab(work_bgr: np.ndarray, cam: GroundCamera | None = None) -> np.ndarray:
    """Estimate road surface CIE Lab colour from the lower-centre corridor."""
    h, w = work_bgr.shape[:2]
    if cam is not None:
        row = max(0, int(cam.full_height * 0.70 - cam.crop_top))
    else:
        row = int(h * 0.55)
    row = min(row, max(0, h - 8))
    x0 = int(w * 0.20)
    x1 = max(x0 + 4, int(w * 0.80))
    patch = work_bgr[row::2, x0:x1:2]
    lab_pts = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    med = np.median(lab_pts, axis=0)
    inliers = np.linalg.norm(lab_pts - med, axis=1) < 35.0
    if int(inliers.sum()) >= 30:
        return np.median(lab_pts[inliers], axis=0).astype(np.float32)
    return med.astype(np.float32)


def make_profile(
    polarity: str,
    road_lab: np.ndarray | tuple[float, float, float],
    dash_lab: np.ndarray | tuple[float, float, float],
) -> ColorProfile:
    """Construct a complete `ColorProfile` from Lab vectors."""
    r = tuple(float(v) for v in road_lab)
    d = tuple(float(v) for v in dash_lab)
    sep = float(np.linalg.norm(np.asarray(d) - np.asarray(r)))
    dash_name = "WHITE" if polarity == "bright" else "BLACK"
    return ColorProfile(
        polarity=polarity,
        road_lab=r,
        dash_lab=d,
        road_bgr=lab_to_bgr(r),
        dash_bgr=lab_to_bgr(d),
        road_name=describe_color_lab(r),
        dash_name=dash_name,
        color_sep=sep,
    )


class AdaptiveDashFinder(BaseDashFinder):
    """Dash detector driven by a learned CIE Lab `(road_lab, dash_lab)` profile."""

    gap_abs_margin: float = AUTO_GAP_ABS_MARGIN

    def __init__(self, profile: ColorProfile | None = None) -> None:
        super().__init__()
        self.profile: ColorProfile | None = None
        self._active_road_lab: np.ndarray | None = None
        self._allow_drift: bool = True
        self._lab_f: np.ndarray | None = None
        self._lab_s: np.ndarray | None = None
        self._score_s: np.ndarray | None = None
        if profile is not None:
            self.set_profile(profile)

    def set_profile(self, profile: ColorProfile, *, allow_drift: bool = True) -> None:
        """Lock a road/dash colour profile for perception."""
        self.profile = profile
        self._active_road_lab = np.array(profile.road_lab, dtype=np.float32)
        self._allow_drift = allow_drift
        self.road_v = None
        self.prev_path = None
        self._prev_path_age = 99

    def clear_profile(self) -> None:
        """Reset profile prior to re-scanning."""
        self.profile = None
        self._active_road_lab = None
        self.road_v = None
        self.prev_path = None
        self._prev_path_age = 99

    def _prepare_detection_image(self, work):
        """Project BGR frame onto the road -> dash Lab axis as a [0..255] score image."""
        lab_u8 = accel.to_host(cv2.cvtColor(work, cv2.COLOR_BGR2LAB))
        self._lab_f = lab_u8.astype(np.float32)
        self._lab_s = cv2.blur(lab_u8, (3, 3)).astype(np.float32)

        if self.profile is None or self._active_road_lab is None:
            self._score_s = None
            return work

        road_lab = self._active_road_lab
        dash_lab = np.array(self.profile.dash_lab, dtype=np.float32)
        d_vec = dash_lab - road_lab
        denom = max(float(np.dot(d_vec, d_vec)), AUTO_MIN_COLOR_SEP ** 2)

        diff = self._lab_f - road_lab
        t = np.tensordot(diff, d_vec, axes=([-1], [0])) / denom
        perp = diff - t[..., None] * d_vec
        r_perp = np.linalg.norm(perp, axis=-1)

        # Penalize pixels far from the road->dash axis or too chromatic for a neutral dash
        dash_ab_err = np.hypot(self._lab_f[..., 1] - dash_lab[1], self._lab_f[..., 2] - dash_lab[2])
        ortho_pen = np.maximum(0.0, r_perp - AUTO_ORTHO_FREE) * AUTO_ORTHO_PENALTY
        chroma_pen = np.maximum(0.0, dash_ab_err - AUTO_MAX_DASH_CHROMA) * AUTO_ORTHO_PENALTY

        score = (
            AUTO_ROAD_SCORE_BASE
            + (AUTO_DASH_SCORE_PEAK - AUTO_ROAD_SCORE_BASE) * t
            - ortho_pen
            - chroma_pen
        )
        score_u8 = np.clip(score, 0.0, 255.0).astype(np.uint8)
        self._score_s = cv2.blur(score_u8, (3, 3)).astype(np.float32)
        return accel.to_device(cv2.cvtColor(score_u8, cv2.COLOR_GRAY2BGR))

    def _candidate_thresholds(self, road_v: float) -> tuple[float, float]:
        """Thresholds tuned to the normalized [road≈40, dash≈230] score scale."""
        return (
            max(AUTO_LO_THR, 1.40 * road_v),
            max(AUTO_HI_THR, 1.80 * road_v),
        )

    def _update_road_model(self, hsv: np.ndarray, cam: GroundCamera) -> None:
        """Track normalized road_v and gently adapt road lightness within safe bounds."""
        super()._update_road_model(hsv, cam)
        if not self._allow_drift or self.profile is None or self._lab_f is None or self._score_s is None:
            return
        row = max(0, int(cam.full_height * 0.72 - cam.crop_top))
        if row >= self._lab_f.shape[0] - 2:
            return
        sub_lab = self._lab_f[row::2, ::2].reshape(-1, 3)
        sub_score = self._score_s[row::2, ::2].ravel()
        base_road = np.array(self.profile.road_lab, dtype=np.float32)
        ab_dist = np.hypot(sub_lab[:, 1] - base_road[1], sub_lab[:, 2] - base_road[2])
        sel = (ab_dist <= AUTO_ROAD_AB_TOL) & (sub_score <= AUTO_ROAD_SCORE_MAX)
        if int(sel.sum()) >= 50:
            med_L = float(np.median(sub_lab[sel, 0]))
            cur_L = float(self._active_road_lab[0])
            new_L = 0.85 * cur_L + 0.15 * med_L
            lo_L = float(base_road[0]) - AUTO_ROAD_DRIFT_MAX
            hi_L = float(base_road[0]) + AUTO_ROAD_DRIFT_MAX
            self._active_road_lab[0] = float(np.clip(new_L, lo_L, hi_L))

    def _road_fraction(self, X, Z) -> float | None:
        """Share of ground points (X, Z) whose CIE Lab colour matches the learned road."""
        cam = self.cam
        if (
            cam is None
            or self.profile is None
            or self._active_road_lab is None
            or self._lab_s is None
            or self._score_s is None
        ):
            return None
        xs, ys = cam.to_image(np.asarray(X, np.float64), np.asarray(Z, np.float64))
        xi = np.round(np.atleast_1d(xs)).astype(int)
        yi = np.round(np.atleast_1d(ys)).astype(int)
        valid = (xi >= 0) & (xi < cam.width) & (yi >= max(0, int(cam.y_h) + 2)) & (yi < cam.height)
        if not np.any(valid):
            return None
        lab_px = self._lab_s[yi[valid], xi[valid]]
        score_px = self._score_s[yi[valid], xi[valid]]
        road_lab = self._active_road_lab
        dash_L = float(self.profile.dash_lab[0])
        tol_L = max(AUTO_ROAD_L_TOL, 0.45 * abs(dash_L - float(road_lab[0])))
        ok_L = np.abs(lab_px[:, 0] - road_lab[0]) <= tol_L
        ok_ab = np.hypot(lab_px[:, 1] - road_lab[1], lab_px[:, 2] - road_lab[2]) <= AUTO_ROAD_AB_TOL
        ok_score = score_px <= AUTO_ROAD_SCORE_MAX
        return float((ok_L & ok_ab & ok_score).mean())


def _measure_chain_dash_lab(finder: AdaptiveDashFinder, chain: list[Dash]) -> np.ndarray | None:
    """Sample median CIE Lab of the core dash pixels inside `chain`."""
    if finder._lab_f is None or finder._score_s is None or not chain:
        return None
    h, w = finder._lab_f.shape[:2]
    samples = []
    for d in chain:
        rx = max(2, d.w // 2 + 1)
        ry = max(2, d.h // 2 + 1)
        x0, x1 = max(0, int(round(d.x)) - rx), min(w, int(round(d.x)) + rx + 1)
        y0, y1 = max(0, int(round(d.y)) - ry), min(h, int(round(d.y)) + ry + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        roi_lab = finder._lab_f[y0:y1, x0:x1].reshape(-1, 3)
        roi_score = finder._score_s[y0:y1, x0:x1].ravel()
        hi = roi_score >= max(AUTO_LO_THR, float(np.percentile(roi_score, 60)))
        if int(hi.sum()) >= 3:
            samples.append(roi_lab[hi])
    if not samples:
        return None
    return np.median(np.vstack(samples), axis=0).astype(np.float32)


class MatColorScanner:
    """Pre-drive scanner that identifies road colour + neutral dash polarity/colour.

    Tests bright-neutral and dark-neutral dash hypotheses on each incoming frame
    using the full ``AdaptiveDashFinder`` chaining pipeline, and locks once one
    polarity achieves ``confirm_frames`` confirmed detections within the rolling
    window.
    """

    def __init__(
        self,
        *,
        confirm_frames: int = AUTO_SCAN_CONFIRM_FRAMES,
        window: int = AUTO_SCAN_WINDOW,
        forced_polarity: str = "auto",
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.window = max(self.confirm_frames, int(window))
        self.forced_polarity = forced_polarity
        self._probes = {
            "bright": AdaptiveDashFinder(),
            "dark": AdaptiveDashFinder(),
        }
        self._votes: deque[tuple[str, np.ndarray, np.ndarray, float]] = deque(maxlen=self.window)
        self.profile: ColorProfile | None = None
        self.best_horizon: float = HORIZON_FRACTION

    @property
    def locked(self) -> bool:
        return self.profile is not None

    def set_flex_dashes(self, enabled: bool) -> None:
        """Toggle flexible dash length/spacing mode on the scanner's probes."""
        for p in self._probes.values():
            p.flex_dashes = enabled

    def reset(self) -> None:
        """Unlock the learned profile and restart scanning."""
        self._votes.clear()
        self.profile = None
        self.best_horizon = HORIZON_FRACTION
        for p in self._probes.values():
            p.clear_profile()

    def _candidate_polarities(self, road_L: float) -> list[str]:
        if self.forced_polarity in ("bright", "dark"):
            return [self.forced_polarity]
        cands: list[str] = []
        if road_L < 210.0:
            cands.append("bright")
        if road_L > 45.0:
            cands.append("dark")
        return cands or ["bright", "dark"]

    def step(self, frame, want_mask: bool = False) -> ScanResult:
        """Evaluate one frame during the pre-drive scan phase."""
        prepared = frame if isinstance(frame, PreparedFrame) else prepare_frame(frame)
        work = prepared.work
        h, w = work.shape[:2]
        cam = GroundCamera(
            w,
            h,
            self.best_horizon,
            full_height=prepared.full_height,
            crop_top=prepared.crop_top,
        )
        road_lab = estimate_road_lab(work, cam)
        road_L = float(road_lab[0])
        polarities = self._candidate_polarities(road_L)

        results: dict[str, tuple[float, Perception, np.ndarray, float]] = {}
        fallback_perc: Perception | None = None

        for pol in polarities:
            init_dash = np.array([235.0, 128.0, 128.0] if pol == "bright" else [25.0, 128.0, 128.0], dtype=np.float32)
            probe = self._probes[pol]
            probe.set_profile(make_profile(pol, road_lab, init_dash), allow_drift=False)
            perc = probe.find(prepared, want_mask=want_mask)
            if fallback_perc is None or perc.n_chain > fallback_perc.n_chain:
                fallback_perc = perc
            if perc.n_chain < AUTO_SCAN_MIN_CHAIN:
                continue

            measured_dash = _measure_chain_dash_lab(probe, perc.chain)
            if measured_dash is None:
                continue
            dash_chroma = math.hypot(float(measured_dash[1]) - 128.0, float(measured_dash[2]) - 128.0)
            if dash_chroma > AUTO_MAX_DASH_CHROMA:
                continue
            dL = float(measured_dash[0]) - road_L
            if pol == "bright" and dL < 25.0:
                continue
            if pol == "dark" and dL > -25.0:
                continue
            sep = float(np.linalg.norm(measured_dash - road_lab))
            if sep < AUTO_MIN_COLOR_SEP:
                continue

            score = probe._chain_quality(perc.chain) + 0.25 * min(perc.contrast, 4.0)
            results[pol] = (score, perc, measured_dash, probe.horizon)

        winner_pol: str | None = None
        best_perc = fallback_perc
        if results:
            ranked = sorted(results.items(), key=lambda kv: kv[1][0], reverse=True)
            top_pol, (top_score, top_perc, top_dash, top_h) = ranked[0]
            runner_score = ranked[1][1][0] if len(ranked) > 1 else -1e9
            best_perc = top_perc
            if top_score > runner_score + 0.5:
                winner_pol = top_pol
                self._votes.append((top_pol, road_lab.copy(), top_dash.copy(), top_h))

        # Tally votes by polarity
        counts = {"bright": 0, "dark": 0}
        for pol, _, _, _ in self._votes:
            counts[pol] += 1
        lead_pol = max(counts, key=counts.get)
        lead_count = counts[lead_pol]

        if best_perc is None:
            best_perc = Perception(
                work=work, dashes=[], chain=[], path=np.zeros((0, 2)),
                target=None, curvature=0.0, turn_ahead=0.0, contrast=0.0, road_v=0.0, cam=cam,
            )

        if lead_count >= self.confirm_frames:
            win_votes = [v for v in self._votes if v[0] == lead_pol]
            med_road = np.median(np.stack([v[1] for v in win_votes]), axis=0)
            med_dash = np.median(np.stack([v[2] for v in win_votes]), axis=0)
            self.best_horizon = float(np.median([v[3] for v in win_votes]))
            self.profile = make_profile(lead_pol, med_road, med_dash)
            status = f"LOCKED: {self.profile.short_label} ({lead_count}/{self.confirm_frames})"
            return ScanResult(
                locked_profile=self.profile,
                preview_perc=best_perc,
                status_text=status,
                progress=self.confirm_frames,
                total=self.confirm_frames,
                leading_polarity=lead_pol,
                best_horizon=self.best_horizon,
            )

        road_name = describe_color_lab(road_lab)
        if winner_pol is not None:
            dash_lbl = "WHITE" if lead_pol == "bright" else "BLACK"
            status = f"Scanning: {dash_lbl} on {road_name} ({lead_count}/{self.confirm_frames})"
        else:
            status = f"Scanning {road_name} road - align car with dashes ({lead_count}/{self.confirm_frames})"
        return ScanResult(
            locked_profile=None,
            preview_perc=best_perc,
            status_text=status,
            progress=lead_count,
            total=self.confirm_frames,
            leading_polarity=lead_pol if lead_count > 0 else None,
            best_horizon=self.best_horizon,
        )
