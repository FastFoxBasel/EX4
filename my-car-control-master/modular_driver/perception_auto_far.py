"""Far-range auto-color perception for earlier corner detection and turn-in.

Subclasses ``AdaptiveDashFinder`` without modifying ``drive_auto.py`` or any
shared module. Extends the usable detection range from ``MAX_RANGE`` (4.5P) to
``FAR_MAX_RANGE`` (7.5P), gently relaxes thresholds/contrast only in the far
band (``Z > FAR_START_RANGE``), avoids false near-range shape rejections on
foreshortened far sideways dashes, lifts the 20-degree unoriented bend cliff
during chaining, and smoothly extends pure-pursuit lookahead when entering an
upcoming corner.
"""
from __future__ import annotations

import math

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
    CHAIN_BEAM,
    CHAIN_BRANCH,
    CHAIN_TURN_MAX_DEG,
    DASH_AREA,
    DASH_AXIS_MAX_DEG,
    DASH_LEN_MAX,
    DASH_LEN_MIN,
    DASH_THICK_MAX,
    FIRST_LINK_MAX_DEG,
    FIRST_LINK_TOL,
    FIRST_LINK_TURN_DEG,
    FLEX_DIST_MAX,
    FLEX_DIST_MIN,
    FLEX_LEN_MAX_SCALE,
    FLEX_LEN_MIN_SCALE,
    FLEX_SIZE_MIN_SCALE,
    HORIZON_FRACTION,
    HUG_RELEASE,
    HUG_START_DEG,
    JOIN_AHEAD,
    LINK_MAX_DEG,
    LINK_TOL,
    LOOKAHEAD,
    MIN_CONTRAST,
    P,
    SHAPE_RANGE,
    SIZE_MIN_FRACTION,
    STRAIGHT_FOLLOW,
    STRAIGHT_TOLERANCE,
    WHITE_SATURATION_MAX,
    ZIGZAG_DEG,
)
from .geometry import nearest_arclength, offset_polyline, point_along, signed_angle
from .models import Dash, Perception
from .perception_auto import AdaptiveDashFinder, ColorProfile

# =============================================================================
# Far-range detection & early corner turn-in tuning constants
# =============================================================================
FAR_MAX_RANGE = 7.5 * P           # extended detection horizon (vs default 4.5P)
FAR_START_RANGE = 3.0 * P         # distance where far-band relaxation begins
FAR_LO_SCALE = 0.80               # far-row low threshold scale
FAR_HI_SCALE = 0.72               # far-row high threshold scale
FAR_MIN_AREA = 4                  # minimum connected-component area in far rows
FAR_MIN_CONTRAST = 1.38           # minimum blob/ring contrast in far rows
FAR_RING_P85_MAX = 0.90           # max 85th-percentile ring score ratio in far rows
FAR_MAX_WIDTH_FRAC = 0.16         # reject wide horizontal strips in far rows
FAR_MAX_CHAIN = 10                # max chained dashes (allows seeing further into curves)
FAR_UNORIENTED_MAX_DEG = 50.0     # max bend angle for unoriented far dashes
FAR_TRANSITION_AXIS_MAX_DEG = 45.0  # relaxed axis alignment across SHAPE_RANGE transition
FAR_COARSE_SLOPE = 0.28           # extra period tolerance slope beyond 2P
CORNER_LOOKAHEAD_MAX = 2.95 * P   # max lookahead while approaching an upcoming corner
CORNER_FREE_RELEASE = 0.25        # faster straight-offset release when a corner appears


class _FarGroundCamera(GroundCamera):
    """GroundCamera subclass with a configurable extended ``max_range``."""

    def __init__(
        self,
        width: int,
        height: int,
        horizon: float = HORIZON_FRACTION,
        full_height: float | None = None,
        crop_top: float = 0.0,
        max_range: float = FAR_MAX_RANGE,
    ) -> None:
        # Must be set before super().__init__ because it calls self.set_horizon().
        self.max_range = float(max_range)
        super().__init__(
            width,
            height,
            horizon=horizon,
            full_height=full_height,
            crop_top=crop_top,
        )

    def set_horizon(self, fraction: float) -> None:
        super().set_horizon(fraction)
        self.y_min = self.y_h + self.f / self.max_range


class FarAdaptiveDashFinder(AdaptiveDashFinder):
    """Long-range, early-corner-turn-in variant of ``AdaptiveDashFinder``."""

    def __init__(
        self,
        profile: ColorProfile | None = None,
        *,
        max_range: float = FAR_MAX_RANGE,
    ) -> None:
        super().__init__(profile)
        # Far / curve instance attributes (editable live from the tuning drawer)
        self.max_range = float(max_range)
        self.far_start_range = float(FAR_START_RANGE)
        self.far_lo_scale = float(FAR_LO_SCALE)
        self.far_hi_scale = float(FAR_HI_SCALE)
        self.far_min_area = int(FAR_MIN_AREA)
        self.far_min_contrast = float(FAR_MIN_CONTRAST)
        self.far_ring_p85_max = float(FAR_RING_P85_MAX)
        self.far_max_width_frac = float(FAR_MAX_WIDTH_FRAC)
        self.far_max_chain = int(FAR_MAX_CHAIN)
        self.far_unoriented_max_deg = float(FAR_UNORIENTED_MAX_DEG)
        self.far_transition_axis_max_deg = float(FAR_TRANSITION_AXIS_MAX_DEG)
        self.far_coarse_slope = float(FAR_COARSE_SLOPE)
        self.corner_lookahead_max = float(CORNER_LOOKAHEAD_MAX)
        self.corner_free_release = float(CORNER_FREE_RELEASE)

        # Lab / color (perception_auto) instance attributes
        self.auto_lo_thr = float(AUTO_LO_THR)
        self.auto_hi_thr = float(AUTO_HI_THR)
        self.auto_ortho_free = float(AUTO_ORTHO_FREE)
        self.auto_ortho_penalty = float(AUTO_ORTHO_PENALTY)
        self.auto_max_dash_chroma = float(AUTO_MAX_DASH_CHROMA)
        self.auto_road_l_tol = float(AUTO_ROAD_L_TOL)
        self.auto_road_ab_tol = float(AUTO_ROAD_AB_TOL)
        self.auto_road_score_max = float(AUTO_ROAD_SCORE_MAX)
        self.auto_road_drift_max = float(AUTO_ROAD_DRIFT_MAX)
        self.gap_abs_margin = float(AUTO_GAP_ABS_MARGIN)

    def find(self, frame, want_mask: bool = False) -> Perception:
        prepared = frame if isinstance(frame, PreparedFrame) else prepare_frame(frame)
        height, width = prepared.work.shape[:2]
        if (
            self.cam is None
            or not isinstance(self.cam, _FarGroundCamera)
            or (self.cam.width, self.cam.height) != (width, height)
        ):
            self.cam = _FarGroundCamera(
                width,
                height,
                self.horizon,
                full_height=prepared.full_height,
                crop_top=prepared.crop_top,
                max_range=self.max_range,
            )
            self.prev_path = None
        elif abs(self.cam.max_range - self.max_range) > 1e-6:
            self.cam.max_range = float(self.max_range)
            self.cam.set_horizon(self.cam.horizon)
        return super().find(prepared, want_mask=want_mask)

    # ---------------------------------------------- Lab / color hooks (live)
    def _prepare_detection_image(self, work):
        """Project BGR frame onto the road -> dash Lab axis using live instance settings."""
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

        dash_ab_err = np.hypot(self._lab_f[..., 1] - dash_lab[1], self._lab_f[..., 2] - dash_lab[2])
        ortho_pen = np.maximum(0.0, r_perp - self.auto_ortho_free) * self.auto_ortho_penalty
        chroma_pen = np.maximum(0.0, dash_ab_err - self.auto_max_dash_chroma) * self.auto_ortho_penalty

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
        """Thresholds tuned to the normalized [road~40, dash~230] score scale."""
        lo = max(self.auto_lo_thr, 1.40 * road_v)
        hi = max(self.auto_hi_thr, 1.80 * road_v, lo + 5.0)
        return lo, hi

    def _update_road_model(self, hsv: np.ndarray, cam: GroundCamera) -> None:
        """Track normalized road_v and adapt road lightness using live instance settings."""
        super(AdaptiveDashFinder, self)._update_road_model(hsv, cam)
        if not self._allow_drift or self.profile is None or self._lab_f is None or self._score_s is None:
            return
        row = max(0, int(cam.full_height * 0.72 - cam.crop_top))
        if row >= self._lab_f.shape[0] - 2:
            return
        sub_lab = self._lab_f[row::2, ::2].reshape(-1, 3)
        sub_score = self._score_s[row::2, ::2].ravel()
        base_road = np.array(self.profile.road_lab, dtype=np.float32)
        ab_dist = np.hypot(sub_lab[:, 1] - base_road[1], sub_lab[:, 2] - base_road[2])
        sel = (ab_dist <= self.auto_road_ab_tol) & (sub_score <= self.auto_road_score_max)
        if int(sel.sum()) >= 50:
            med_L = float(np.median(sub_lab[sel, 0]))
            cur_L = float(self._active_road_lab[0])
            new_L = 0.85 * cur_L + 0.15 * med_L
            lo_L = float(base_road[0]) - self.auto_road_drift_max
            hi_L = float(base_road[0]) + self.auto_road_drift_max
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
        tol_L = max(self.auto_road_l_tol, 0.45 * abs(dash_L - float(road_lab[0])))
        ok_L = np.abs(lab_px[:, 0] - road_lab[0]) <= tol_L
        ok_ab = np.hypot(lab_px[:, 1] - road_lab[1], lab_px[:, 2] - road_lab[2]) <= self.auto_road_ab_tol
        ok_score = score_px <= self.auto_road_score_max
        return float((ok_L & ok_ab & ok_score).mean())

    # ----------------------------------------------------------- candidates
    def _candidates(self, work, hsv, cam: GroundCamera, want_mask: bool):
        height, width = work.shape[:2]
        sat = hsv[..., 1]
        val = hsv[..., 2]
        lo_thr, hi_thr = self._candidate_thresholds(self.road_v)

        far_start = min(self.far_start_range, max(1.0 * P, self.max_range - 0.5 * P))
        y_far = cam.y_h + cam.f / far_start
        ys_grid = np.arange(height, dtype=np.float32)
        far_t = np.clip((y_far - ys_grid) / max(y_far - cam.y_min, 1.0), 0.0, 1.0)
        lo_far = max(float(self.road_v) * 1.25, lo_thr * self.far_lo_scale)
        hi_far = max(float(self.road_v) * 1.50, hi_thr * self.far_hi_scale)
        lo_row = (lo_thr + (lo_far - lo_thr) * far_t)[:, None]
        hi_row = (hi_thr + (hi_far - hi_thr) * far_t)[:, None]

        white_lo = ((val > lo_row) & (sat < WHITE_SATURATION_MAX)).astype(np.uint8)
        white_hi = (val > hi_row) & (sat < WHITE_SATURATION_MAX)
        count, labels, stats, cents = cv2.connectedComponentsWithStats(
            white_lo, connectivity=8
        )
        has_hi = np.bincount(labels[white_hi], minlength=count) > 0

        dashes: list[Dash] = []
        self.rejects = []

        def drop(reason: str) -> None:
            self.rejects.append((float(cents[k][0]), float(cents[k][1]), reason))

        max_area = 0.03 * width * height
        for k in range(1, count):
            bx, by, bw, bh, area = (int(v) for v in stats[k])
            cy = float(cents[k][1])
            is_far_row = by < y_far
            min_area = int(self.far_min_area) if is_far_row else 6
            if area < min_area or area > max_area or not has_hi[k]:
                continue
            if by < cam.y_min:
                drop("range")
                continue
            if bw > 0.35 * width:
                drop("wide")
                continue
            if bx <= 0 or bx + bw >= width:
                drop("edge")
                continue
            bottom = by + bh >= height - 1

            m = max(2, int(0.7 * min(bw, bh))) if (is_far_row and bh <= 3) else max(3, int(0.7 * min(bw, bh)))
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
            min_c = self.far_min_contrast if is_far_row else MIN_CONTRAST
            p85_lim = self.far_ring_p85_max if is_far_row else 0.88
            if contrast < min_c or float(np.percentile(ring_v, 85)) > p85_lim * blob_v:
                drop("contrast")
                continue
            paint = self._touching_paint(blob, x0, y0)
            if paint is not None:
                drop(paint)
                continue

            ys, xs = np.nonzero(blob)
            gx, gz = cam.to_ground(xs + x0 + 0.5, ys + y0 + 0.5)
            mx, mz = float(gx.mean()), float(gz.mean())
            if mz > self.max_range:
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

            if not bottom:
                expected = DASH_AREA * cam.f * cam.f / max(mz, 0.3 * P) ** 3
                min_frac = SIZE_MIN_FRACTION * (FLEX_SIZE_MIN_SCALE if self.flex_dashes else 1.0)
                if area < min_frac * expected:
                    drop("small")
                    continue

            row_depth = mz * mz / cam.f
            col_width = mz / cam.f
            len_min = DASH_LEN_MIN * (FLEX_LEN_MIN_SCALE if self.flex_dashes else 1.0)
            len_max = DASH_LEN_MAX * (FLEX_LEN_MAX_SCALE if self.flex_dashes else 1.0)
            oriented = False
            if mz <= SHAPE_RANGE:
                if area < 12:
                    drop("tiny")
                    continue
                if length > len_max * P + row_depth:
                    drop("long")
                    continue
                if thick > DASH_THICK_MAX * P + 2.0 * col_width:
                    drop("thick")
                    continue
                if not bottom and length < len_min * P:
                    drop("short")
                    continue
                if elong < (1.15 if bottom else 1.5):
                    drop("round")
                    continue
                oriented = True
            else:
                if bw > self.far_max_width_frac * width:
                    drop("wide")
                    continue
                if length > len_max * P + 2.0 * row_depth:
                    drop("long")
                    continue
                if (bw * col_width) > len_max * P + 2.0 * col_width:
                    drop("wide")
                    continue
                if (bh * row_depth) > len_max * P + 2.5 * row_depth:
                    drop("long")
                    continue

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

    # ---------------------------------------------------------------- chain
    def _links(self, st: dict, dashes: list[Dash]) -> list[tuple]:
        """Every valid next dash for partial chain `st`, with relaxed far-range bends."""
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
            if self.flex_dashes:
                if dist < FLEX_DIST_MIN * P or dist > FLEX_DIST_MAX * P:
                    continue
                n = max(1, min(4, int(round(dist / P))))
                step_scale = max(1.0, dist / P)
            else:
                n = max(1, int(round(dist / period)))
                if n > 2:
                    continue
                coarse = 1.0 + self.far_coarse_slope * max(cand.Z / P - 2.0, 0.0)
                tol = LINK_TOL if prev_dir is not None else FIRST_LINK_TOL
                if abs(dist - n * period) > tol * period * coarse:
                    continue
                step_scale = float(n)
            ux, uz = vx / dist, vz / dist
            if prev_dir is None:
                bend = signed_angle(0.0, 1.0, ux, uz)
                first_max = FIRST_LINK_TURN_DEG if bend * self.turn_hint > 0 else FIRST_LINK_MAX_DEG
                if abs(bend) > math.radians(first_max):
                    continue
                turn = 0.0
                ang_cost = 0.35 * abs(bend)
            else:
                turn = signed_angle(prev_dir[0], prev_dir[1], ux, uz)
                bend = turn
                if abs(turn) > link_max * step_scale:
                    continue
                if abs(st["total_turn"] + turn) > math.radians(CHAIN_TURN_MAX_DEG):
                    continue
                if st["prev_turn"] * turn < 0 and min(abs(st["prev_turn"]), abs(turn)) > math.radians(ZIGZAG_DEG):
                    continue
                ang_cost = abs(turn) / step_scale
            mis = 0.0
            ok = True
            for dd in (cur, cand):
                if dd.oriented:
                    axis_max = (
                        self.far_transition_axis_max_deg
                        if (cur.Z > SHAPE_RANGE or cand.Z > SHAPE_RANGE)
                        else DASH_AXIS_MAX_DEG
                    )
                    ang = math.acos(min(1.0, abs(ux * dd.ux + uz * dd.uz)))
                    if ang > math.radians(axis_max):
                        ok = False
                        break
                    mis += ang
                else:
                    unoriented_max = (
                        min(65.0, self.far_unoriented_max_deg * step_scale)
                        if prev_dir is not None
                        else 20.0
                    )
                    if abs(bend) > math.radians(unoriented_max):
                        ok = False
                        break
            if not ok:
                continue
            key = (id(cur), id(cand), n)
            if key not in self._gap_cache:
                self._gap_cache[key] = self._gap_is_road(cur, cand, n)
            if not self._gap_cache[key]:
                continue
            if self.flex_dashes:
                dist_cost = 0.15 * (dist / P)
            else:
                dist_cost = 0.8 * abs(dist - n * period) / period + 0.4 * (n - 1)
            cost = dist_cost + ang_cost + 0.5 * mis
            out.append((cost, cand, ux, uz, dist, n, turn))
        out.sort(key=lambda o: o[0])
        return out

    def _grow(self, seed: Dash, dashes: list[Dash]):
        """Best chain from `seed`, extended to ``FAR_MAX_CHAIN`` dashes."""
        def value(st: dict) -> float:
            return len(st["chain"]) - 0.7 * st["cost"]

        start = {
            "chain": [seed], "used": {id(seed)}, "period": P, "prev_dir": None,
            "prev_turn": 0.0, "total_turn": 0.0, "cost": 0.0,
        }
        best, beam = start, [start]
        while beam and len(beam[0]["chain"]) < int(self.far_max_chain):
            grown = [
                self._extend(st, link)
                for st in beam
                for link in self._links(st, dashes)[:CHAIN_BRANCH]
            ]
            if not grown:
                break
            grown.sort(key=value, reverse=True)
            beam = grown[:CHAIN_BEAM]
            if value(beam[0]) > value(best):
                best = beam[0]
        return best["chain"], best["cost"]

    # --------------------------------------------------------------- pursuit
    def _pursuit(self, chain: list[Dash], cam: GroundCamera):
        empty = np.zeros((0, 2))
        self._path_blocked = False
        self._lead = 0.0
        if len(chain) >= 2:
            dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
            self._lead = dx / (math.hypot(dx, dz) or 1.0)
        elif chain and chain[0].oriented:
            self._lead = chain[0].ux
        turn = 0.0
        if len(chain) >= 3:
            v0 = (chain[1].X - chain[0].X, chain[1].Z - chain[0].Z)
            if len(chain) >= 4 and chain[-1].Z > 4.5 * P:
                v1 = (chain[-1].X - chain[-3].X, chain[-1].Z - chain[-3].Z)
            else:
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

        seg = poly[1] - poly[0]
        seg_len = float(np.hypot(*seg)) or 1.0
        direction = seg / seg_len
        if direction[1] > 0.2 and poly[0, 1] > 0.9 * P:
            back = (poly[0, 1] - 0.8 * P) / direction[1]
            back = min(back, 0.85 * P)
            poly = np.vstack([poly[0] - direction * back, poly])

        if self._hug_phase == "" and len(chain) >= 2 and abs(turn) < math.radians(HUG_START_DEG):
            zs = np.array([d.Z for d in chain])
            xs = np.array([d.X for d in chain])
            _, at_car = np.polyfit(zs, xs, 1)
            base_free = float(np.clip(-at_car, -STRAIGHT_TOLERANCE, STRAIGHT_TOLERANCE))
            pull_frac = float(np.clip(self.center_adjust_pct, 0.0, 100.0)) / 100.0
            want = base_free * (1.0 - pull_frac)
            self._free += STRAIGHT_FOLLOW * (want - self._free)
        elif abs(turn) >= math.radians(18.0):
            self._free += self.corner_free_release * (0.0 - self._free)
        else:
            self._free += HUG_RELEASE * (0.0 - self._free)

        offset = self._hug + self._free
        if abs(offset) > 1e-3:
            poly = offset_polyline(poly, offset)

        # Extend lookahead smoothly while approaching a corner so turn-in starts earlier.
        la = LOOKAHEAD
        corner = self._corner(chain)
        if corner is not None and abs(turn) >= math.radians(18.0):
            _, dist, _, _ = corner
            u = float(np.clip((abs(turn) - math.radians(18.0)) / math.radians(45.0), 0.0, 1.0))
            enter = float(np.clip((dist - 1.5 * P) / (0.8 * P), 0.0, 1.0))
            approach = float(np.clip((4.6 * P - dist) / (1.4 * P), 0.0, 1.0))
            la = LOOKAHEAD + (self.corner_lookahead_max - LOOKAHEAD) * u * enter * approach

        radius = np.hypot(poly[:, 0], poly[:, 1])
        target = tuple(poly[-1])
        if radius[0] >= la:
            target = point_along(poly, nearest_arclength(poly) + JOIN_AHEAD)
        else:
            for i in range(len(poly) - 1):
                if radius[i] < la <= radius[i + 1]:
                    a, b = poly[i], poly[i + 1]
                    d = b - a
                    qa = float(d @ d)
                    qb = 2.0 * float(a @ d)
                    qc = float(a @ a) - la ** 2
                    disc = max(qb * qb - 4 * qa * qc, 0.0)
                    t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 1e-9 else 0.0
                    t = float(np.clip(t, 0.0, 1.0))
                    target = tuple(a + d * t)
                    break
        tx, tz = target
        curvature = 2.0 * tx / max(tx * tx + tz * tz, (0.5 * P) ** 2)
        self._path_blocked = self._arc_blocked(tx, tz, curvature)
        return poly, (float(tx), float(tz)), float(curvature), float(turn)
