"""Shared dash perception, beam-search chaining, horizon tracking, and pure pursuit.

Variant-specific image preprocessing, paint masking, road-colour rules, and
threshold margins are implemented in ``WhiteDashFinder`` (``perception_white.py``)
and ``BlackDashFinder`` (``perception_black.py``).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from . import accel
from .camera import GroundCamera, PreparedFrame, prepare_frame
from .config import (
    CHAIN_BEAM,
    CHAIN_BRANCH,
    CHAIN_TURN_MAX_DEG,
    CORNER_LOCAL_DEG,
    CORNER_LOOKAHEAD_FULL_DEG,
    CORNER_LOOKAHEAD_MAX_DIST,
    CORNER_LOOKAHEAD_START_DEG,
    DASH_AREA,
    DASH_AXIS_MAX_DEG,
    DASH_LEN_MAX,
    DASH_LEN_MIN,
    DASH_THICK_MAX,
    FIRST_LINK_MAX_DEG,
    FIRST_LINK_TOL,
    FIRST_LINK_TURN_DEG,
    FLEX_DASHES,
    FLEX_DIST_MAX,
    FLEX_DIST_MIN,
    FLEX_LEN_MAX_SCALE,
    FLEX_LEN_MIN_SCALE,
    FLEX_SIZE_MIN_SCALE,
    GAP_REL_MAX,
    GAP_SIDE_OFFSET,
    HORIZON_FRACTION,
    HORIZON_MAX,
    HORIZON_MIN,
    HORIZON_PROBE_INTERVAL,
    HORIZON_STEP,
    HORIZON_TRACKING,
    HUG_ATTACK,
    HUG_FULL_DEG,
    HUG_INSIDE,
    HUG_MIN_RADIUS,
    HUG_OUTSIDE,
    HUG_RELEASE,
    HUG_START_DEG,
    JOIN_AHEAD,
    LINE_MODE,
    LINK_MAX_DEG,
    LINK_TOL,
    LOOKAHEAD,
    LOOKAHEAD_CORNER,
    MAX_CHAIN,
    MAX_RANGE,
    MIN_CONTRAST,
    P,
    PREV_PATH_GATE,
    REACH_SKIP,
    ROAD_HALF_WIDTH,
    ROAD_OK_FRACTION,
    ROAD_SIDE_OFFSET,
    SEED_RANGE,
    SEED_RANGE_FALLBACK,
    SHAPE_RANGE,
    SIZE_MIN_FRACTION,
    STRAIGHT_FOLLOW,
    STRAIGHT_TOLERANCE,
    TURN_HINT_WEIGHT,
    TURN_IN_DIST,
    WHITE_SATURATION_MAX,
    ZIGZAG_DEG,
)
from .geometry import (
    dist_to_polyline,
    nearest_arclength,
    offset_polyline,
    point_along,
    signed_angle,
)
from .models import Dash, Perception


class BaseDashFinder:
    """Frame in -> dash chain + pure-pursuit target out."""

    gap_abs_margin: float = 6.0

    def __init__(self) -> None:
        self.cam: GroundCamera | None = None
        self.horizon = HORIZON_FRACTION
        self.road_v: float | None = None
        self.road_h: float | None = None
        self.prev_path: np.ndarray | None = None
        self._prev_path_age = 99
        self._hsv_s: np.ndarray | None = None
        self.rejects: list[tuple[float, float, str]] = []
        self._frame = 0
        self._paint_masks: dict = {}
        self._paint_block: np.ndarray | None = None
        self._lead = 0.0
        self._path_blocked = False
        self._paint_touch: dict = {}
        self._hug = 0.0
        self._hug_phase = ""
        self._free = 0.0
        self.line_mode = LINE_MODE
        self.turn_hint = 0.0
        self.flex_dashes = FLEX_DASHES
        self.center_adjust_pct: float = 0.0

    # -------------------------------------------------------- variant hooks
    def _prepare_detection_image(self, work: np.ndarray) -> np.ndarray:
        """Return the BGR image used for HSV conversion and blob detection."""
        return work

    def _update_paint_masks(self, hsv: np.ndarray) -> None:
        """Populate off-road paint masks (override in variants that track curbs/grass/sand)."""
        self._paint_masks, self._paint_touch = {}, {}
        self._paint_block = None

    def _touching_paint(self, blob: np.ndarray, x0: int, y0: int) -> str | None:
        """Return paint name if `blob` touches off-road paint, else None."""
        return None

    def _candidate_thresholds(self, road_v: float) -> tuple[float, float]:
        """Return (lo_thr, hi_thr) value thresholds for candidate blobs."""
        return max(115.0, 1.40 * road_v), max(160.0, 1.80 * road_v)

    def _road_fraction(self, X, Z) -> float | None:
        """Share of ground points (X, Z) that look like road; overridden by variants."""
        raise NotImplementedError

    # --------------------------------------------------------- quality & API
    def _chain_quality(self, chain: list[Dash]) -> float:
        """More dashes, evenly spaced (or smoothly aligned in flex mode) = better."""
        if len(chain) < 2:
            return float(len(chain))
        if self.flex_dashes:
            return float(len(chain))
        sp = []
        for a, b in zip(chain, chain[1:]):
            dist = math.hypot(b.X - a.X, b.Z - a.Z)
            sp.append(dist / max(1, int(round(dist / P))))
        sp = np.array(sp) / P
        return (
            len(chain)
            - 3.0 * float(np.std(sp) / max(float(np.mean(sp)), 1e-3))
            - 1.0 * abs(float(np.mean(sp)) - 1.0)
        )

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
            self.cam = GroundCamera(
                width,
                height,
                self.horizon,
                full_height=prepared.full_height,
                crop_top=prepared.crop_top,
            )
            self.prev_path = None
        cam = self.cam

        # Preprocessing runs on the GPU in --gpu mode (cv2.UMat), else on the CPU.
        # Results come back as numpy arrays: the blob code below is CPU-only.
        det = self._prepare_detection_image(accel.to_device(work))
        hsv = accel.to_host(cv2.cvtColor(det, cv2.COLOR_BGR2HSV))
        self._hsv_s = accel.to_host(cv2.cvtColor(cv2.blur(det, (3, 3)), cv2.COLOR_BGR2HSV))
        self._update_road_model(hsv, cam)
        self._update_paint_masks(hsv)

        dashes, mask = self._candidates(work, hsv, cam, want_mask)
        chain = self._build_chain(dashes, cam)

        # Pitch tracking: probe less frequently to avoid 3x CPU latency spikes in corners.
        self._frame += 1
        should_probe = (
            (len(chain) >= 3 and self._frame % HORIZON_PROBE_INTERVAL == 0)
            or (len(chain) < 2 and self._frame % 6 == 0)
        )
        if HORIZON_TRACKING and should_probe:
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
                h += float(np.clip(HORIZON_FRACTION - h, -0.01, 0.01))
            cam.set_horizon(h)
            self.horizon = h

        path, target, curvature, turn_ahead = self._pursuit(chain, cam)
        self._filter_off_path_dashes(dashes, chain)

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

    # ----------------------------------------------------------- road model
    def _update_road_model(self, hsv: np.ndarray, cam: GroundCamera) -> None:
        """Learn road brightness from the lower part of the frame."""
        row = max(0, int(cam.full_height * 0.72 - cam.crop_top))
        lower = hsv[row::2, ::2].reshape(-1, 3)
        v = lower[:, 2].astype(np.float32)
        ref = float(np.percentile(v, 35))
        self.road_v = ref if self.road_v is None else 0.7 * self.road_v + 0.3 * ref

    def _sample(self, X, Z) -> np.ndarray:
        """HSV pixels (N, 3) at the visible ones of ground points (X, Z)."""
        cam = self.cam
        xs, ys = cam.to_image(np.asarray(X, np.float64), np.asarray(Z, np.float64))
        xi = np.round(np.atleast_1d(xs)).astype(int)
        yi = np.round(np.atleast_1d(ys)).astype(int)
        valid = (xi >= 0) & (xi < cam.width) & (yi >= max(0, int(cam.y_h) + 2)) & (yi < cam.height)
        return self._hsv_s[yi[valid], xi[valid]].astype(np.int32)

    def _sides_are_road(self, mx: float, mz: float, ux: float, uz: float) -> bool:
        """A centre dash must have road on BOTH sides."""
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
        """Between two chained dashes there must be a road gap."""
        dx_img, dy_img = b.x - a.x, b.y - a.y
        if math.hypot(dx_img, dy_img) / n < 8.0:
            return True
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
            if float(np.median(gap[:, 2])) > GAP_REL_MAX * float(np.median(side[:, 2])) + self.gap_abs_margin:
                return False
        return True

    # ----------------------------------------------------------- candidates
    def _candidates(self, work, hsv, cam: GroundCamera, want_mask: bool):
        height, width = work.shape[:2]
        sat = hsv[..., 1]
        val = hsv[..., 2]
        lo_thr, hi_thr = self._candidate_thresholds(self.road_v)

        white_lo = ((val > lo_thr) & (sat < WHITE_SATURATION_MAX)).astype(np.uint8)
        white_hi = (val > hi_thr) & (sat < WHITE_SATURATION_MAX)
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
            if area < 6 or area > max_area or not has_hi[k]:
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
            if mz <= SHAPE_RANGE or area >= 25:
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
                oriented = (not bottom) or (length >= len_min * P and bh >= 6)
            elif length > len_max * P + 2.0 * row_depth:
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

    def _reachable(self, d: Dash) -> bool:
        """Can the car drive straight to `d` without crossing off-road paint?"""
        if self._paint_block is None:
            return True
        cam = self.cam
        x0, y0 = cam.cx, cam.height - 1.0
        n = int(max(abs(d.x - x0), abs(d.y - y0))) + 1
        if n < 3:
            return True
        # Check a car-width ground corridor (not just a 1-px ray) so dashes behind
        # gapped rumble blocks or curbs cannot slip through narrow pixel gaps.
        gx0, gz0 = cam.to_ground(x0, y0)
        gx0, gz0 = float(gx0), float(gz0)
        vx, vz = d.X - gx0, d.Z - gz0
        dist = math.hypot(vx, vz)
        if dist < 1e-3:
            return True
        nx, nz = vz / dist, -vx / dist
        ts = np.linspace(0.05, 0.90, max(16, min(n, 48)))
        for off in (-0.30 * P, 0.0, 0.30 * P):
            X = gx0 + vx * ts + nx * off
            Z = gz0 + vz * ts + nz * off
            far = np.hypot(X - gx0, Z - gz0) >= REACH_SKIP
            good = far & (Z > 0.1)
            if not np.any(good):
                continue
            ix, iy = cam.to_image(X[good], Z[good])
            xi = np.round(ix).astype(int)
            yi = np.round(iy).astype(int)
            inb = (xi >= 0) & (xi < cam.width) & (yi >= 0) & (yi < cam.height)
            if np.any(self._paint_block[yi[inb], xi[inb]]):
                return False
        return True

    def _filter_off_path_dashes(self, dashes: list[Dash], chain: list[Dash]) -> None:
        """Mark unchained dashes on separate lanes or unrelated headings as unreachable."""
        if len(chain) >= 2:
            ref = np.array([[c.X, c.Z] for c in chain], dtype=np.float64)
        elif self.prev_path is not None and len(self.prev_path) >= 2 and self._prev_path_age <= 2:
            ref = self.prev_path
        else:
            return

        chain_ids = {id(c) for c in chain}
        segs = np.diff(ref, axis=0)
        seg_lens = np.hypot(segs[:, 0], segs[:, 1])
        valid_segs = seg_lens > 1e-6
        if not np.any(valid_segs):
            return
        seg_dirs = segs[valid_segs] / seg_lens[valid_segs, None]
        seg_mids = 0.5 * (ref[:-1][valid_segs] + ref[1:][valid_segs])
        p_end = ref[-1]
        t_end = seg_dirs[-1]
        misalign_cos = math.cos(math.radians(45.0))

        for d in dashes:
            if not d.reachable or id(d) in chain_ids:
                continue
            # Keep dashes ahead of the chain tip within the forward road corridor.
            vx, vz = d.X - p_end[0], d.Z - p_end[1]
            fwd = float(vx * t_end[0] + vz * t_end[1])
            lat = float(abs(vx * t_end[1] - vz * t_end[0]))
            if fwd > 0.0 and lat <= min(ROAD_HALF_WIDTH, 2.0 * P):
                continue
            dist = dist_to_polyline(d.X, d.Z, ref)
            if dist > 1.5 * P:
                d.reachable = False
                continue
            if dist > 1.15 * P and d.oriented:
                j = int(np.argmin(np.hypot(seg_mids[:, 0] - d.X, seg_mids[:, 1] - d.Z)))
                align = abs(d.ux * float(seg_dirs[j, 0]) + d.uz * float(seg_dirs[j, 1]))
                if align < misalign_cos:
                    d.reachable = False

    # ---------------------------------------------------------------- chain
    def _seed_score(self, d: Dash) -> float:
        score = -0.55 * d.Z / P - 0.45 * abs(d.X) / P
        if self.prev_path is not None:
            score -= 1.2 * dist_to_polyline(d.X, d.Z, self.prev_path) / P
        score += 0.4 * min(d.contrast, 3.0) / 3.0
        if d.bottom:
            score -= 0.1
        return score

    def _links(self, st: dict, dashes: list[Dash]) -> list[tuple]:
        """Every valid next dash for partial chain `st`, cheapest first."""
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
                coarse = 1.0 + 0.15 * max(cand.Z / P - 2.0, 0.0)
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
            both_unoriented = (not cur.oriented) and (not cand.oriented)
            continuing_turn = prev_dir is not None and st["prev_turn"] * turn > 0
            if both_unoriented and not continuing_turn:
                unoriented_lim = math.radians(25.0)
            elif continuing_turn:
                unoriented_lim = link_max
            else:
                unoriented_lim = math.radians(DASH_AXIS_MAX_DEG)
            for dd in (cur, cand):
                if dd.oriented:
                    ang = math.acos(min(1.0, abs(ux * dd.ux + uz * dd.uz)))
                    if ang > math.radians(DASH_AXIS_MAX_DEG):
                        ok = False
                        break
                    mis += ang
                elif abs(bend) > unoriented_lim:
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

    @staticmethod
    def _extend(st: dict, link: tuple) -> dict:
        cost, nxt, ux, uz, dist, n, turn = link
        period = float(np.clip(0.6 * st["period"] + 0.4 * dist / n, 0.7 * P, 1.4 * P))
        prev_dir, total_turn, prev_turn = st["prev_dir"], st["total_turn"], st["prev_turn"]
        if prev_dir is not None:
            total_turn += turn
            prev_turn = turn
        prev_dir = (ux, uz)
        return {
            "chain": st["chain"] + [nxt],
            "used": st["used"] | {id(nxt)},
            "period": period,
            "prev_dir": prev_dir,
            "prev_turn": prev_turn,
            "total_turn": total_turn,
            "cost": st["cost"] + cost,
        }

    def _grow(self, seed: Dash, dashes: list[Dash]):
        """Best chain from `seed`: beam search over the next-dash choices."""
        def value(st: dict) -> float:
            return len(st["chain"]) - 0.7 * st["cost"]

        start = {
            "chain": [seed], "used": {id(seed)}, "period": P, "prev_dir": None,
            "prev_turn": 0.0, "total_turn": 0.0, "cost": 0.0,
        }
        best, beam = start, [start]
        while beam and len(beam[0]["chain"]) < MAX_CHAIN:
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

    def _chain_is_backwards(self, chain: list[Dash]) -> bool:
        """True if `chain` runs backwards toward the car or opposes `prev_path`."""
        if len(chain) < 2:
            return False
        start, end = chain[0], chain[-1]
        r_start = math.hypot(start.X, start.Z)
        r_end = math.hypot(end.X, end.Z)
        if end.Z < start.Z - 0.25 * P and r_end < r_start + 0.15 * P:
            return True
        if (
            r_end < r_start - 0.5 * P
            and end.Z < max(start.Z, 1.2 * P)
            and chain[-1].Z < chain[-2].Z - 0.2 * P
        ):
            return True
        if self.prev_path is not None and len(self.prev_path) >= 2 and self._prev_path_age <= 3:
            pseg = np.diff(self.prev_path, axis=0)
            plen = np.hypot(pseg[:, 0], pseg[:, 1])
            good = plen > 1e-6
            if np.any(good):
                pdir = pseg[good] / plen[good, None]
                pmid = 0.5 * (self.prev_path[:-1][good] + self.prev_path[1:][good])
                dots = []
                for a, b in zip(chain, chain[1:]):
                    vx, vz = b.X - a.X, b.Z - a.Z
                    vlen = math.hypot(vx, vz)
                    if vlen < 1e-6:
                        continue
                    mx, mz = 0.5 * (a.X + b.X), 0.5 * (a.Z + b.Z)
                    dists = np.hypot(pmid[:, 0] - mx, pmid[:, 1] - mz)
                    j = int(np.argmin(dists))
                    if dists[j] <= PREV_PATH_GATE:
                        dots.append((vx * pdir[j, 0] + vz * pdir[j, 1]) / vlen)
                if dots and float(np.mean(dots)) < -0.25:
                    return True
        return False

    def _build_chain(self, dashes: list[Dash], cam: GroundCamera) -> list[Dash]:
        self._gap_cache: dict = {}

        def run_seeds(seed_pool: list[Dash]) -> tuple[list[Dash], float]:
            seeds = seed_pool
            if self.prev_path is not None:
                gate = PREV_PATH_GATE + 0.25 * P * self._prev_path_age
                near_prev = [d for d in seeds if dist_to_polyline(d.X, d.Z, self.prev_path) <= gate]
                if near_prev or self._prev_path_age <= 2:
                    seeds = near_prev
            seeds = sorted(seeds, key=self._seed_score, reverse=True)[:6]
            best_c: list[Dash] = []
            best_v = -1e9
            for seed in seeds:
                chain, cost = self._grow(seed, dashes)
                if self._chain_is_backwards(chain):
                    continue
                value = 1.0 * len(chain) - 0.7 * cost + 1.0 * self._seed_score(seed)
                if self.turn_hint and len(chain) >= 2:
                    dx, dz = chain[-1].X - chain[0].X, chain[-1].Z - chain[0].Z
                    lead = dx / (math.hypot(dx, dz) or 1.0)
                    value += TURN_HINT_WEIGHT * lead * self.turn_hint
                if value > best_v:
                    best_v, best_c = value, chain
            return best_c, best_v

        near_seeds = [d for d in dashes if d.Z <= SEED_RANGE and d.oriented and d.reachable]
        best_chain, best_value = run_seeds(near_seeds)
        if len(best_chain) < 2:
            far_seeds = [d for d in dashes if d.Z <= SEED_RANGE_FALLBACK and d.oriented and d.reachable]
            far_chain, far_value = run_seeds(far_seeds)
            if len(far_chain) >= 2:
                best_chain, best_value = far_chain, far_value
        if len(best_chain) == 1:
            d = best_chain[0]
            if self.prev_path is None or dist_to_polyline(d.X, d.Z, self.prev_path) > 0.6 * P:
                return []
        return best_chain

    # ----------------------------------------------------- calibration help
    def estimate_horizon(self, chain: list[Dash]):
        """Measure horizon fraction & dash period from >= 4 chained dashes on a straight."""
        if self.cam is None or len(chain) < 4:
            return None
        ys = np.array(sorted((d.y for d in chain), reverse=True))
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
        """First corner along the dash chain: (direction, dist, total_bend, radius) or None."""
        if len(chain) < 3:
            return None
        pts = np.array([[d.X, d.Z] for d in chain])
        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        heads = np.arctan2(seg[:, 0], seg[:, 1])
        local = (np.diff(heads) + np.pi) % (2 * np.pi) - np.pi
        total = float((heads[-1] - heads[0] + np.pi) % (2 * np.pi) - np.pi)
        if abs(total) < math.radians(HUG_START_DEG):
            return None
        sharp = np.nonzero((np.abs(local) >= math.radians(CORNER_LOCAL_DEG)) & (np.sign(local) == np.sign(total)))[0]
        k = int(sharp[0]) if len(sharp) else int(np.argmax(np.abs(local) * (np.sign(local) == np.sign(total))))
        dist = float(np.hypot(*pts[0]) + seg_len[:k + 1].sum())
        bending = (np.sign(local) == np.sign(total)) & (np.arange(len(local)) >= k)
        angle = float(np.abs(local[bending]).sum())
        arc = float(((seg_len[:-1] + seg_len[1:]) / 2.0)[bending].sum())
        radius = arc / angle if angle > 1e-6 else float("inf")
        return math.copysign(1.0, total), dist, abs(total), radius

    def _update_hug(self, chain: list[Dash]) -> None:
        """Racing line: outside before the corner, inside curb through it."""
        corner = self._corner(chain)
        if corner is None:
            if len(chain) == 2:
                return
            want, self._hug_phase = 0.0, ""
        else:
            direction, dist, bend, radius = corner
            span = math.radians(HUG_FULL_DEG - HUG_START_DEG)
            mag = float(np.clip((bend - math.radians(HUG_START_DEG)) / span, 0.0, 1.0))
            inside = min(HUG_INSIDE, max(0.0, radius - HUG_MIN_RADIUS))
            if self.line_mode == "off":
                want, self._hug_phase = 0.0, ""
            elif self.line_mode == "inside":
                # Preserve any existing straight-line offset already on the inside of
                # the upcoming corner so approaching a turn never pulls the car outside.
                if self._free * direction > 0.0:
                    self._hug = float(np.clip(self._hug + self._free, -HUG_INSIDE, HUG_INSIDE))
                    self._free = 0.0
                if dist <= TURN_IN_DIST:
                    want, self._hug_phase = direction * inside * mag, "in"
                    hold_cap = min(STRAIGHT_TOLERANCE, inside)
                else:
                    approach_span = 1.5 * P
                    approach = float(np.clip((TURN_IN_DIST + approach_span - dist) / approach_span, 0.0, 1.0))
                    want = direction * inside * mag * approach
                    self._hug_phase = "in" if approach >= 0.35 else "wait"
                    hold_cap = min(STRAIGHT_TOLERANCE, max(inside, 0.5 * P))
                if self._hug * direction > 0.0:
                    hold = min(abs(self._hug), hold_cap)
                    if abs(want) < hold:
                        want = direction * hold
            elif dist > TURN_IN_DIST:
                want, self._hug_phase = -direction * HUG_OUTSIDE * mag, "out"
            else:
                want, self._hug_phase = direction * inside * mag, "in"
        switching = want * self._hug < 0 or abs(want) > abs(self._hug)
        rate = HUG_ATTACK if switching else HUG_RELEASE
        self._hug += rate * (want - self._hug)

    def _arc_blocked(self, tx: float, tz: float, curvature: float) -> bool:
        """Does the pursuit arc to (tx, tz) cross off-road paint?"""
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
        valid = (Z > 0.05) & (xi >= 0) & (xi < cam.width) & (yi >= max(0, int(cam.y_h) + 2)) & (yi < cam.height)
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
        else:
            self._free += HUG_RELEASE * (0.0 - self._free)

        offset = self._hug + self._free
        if abs(offset) > 1e-3:
            poly = offset_polyline(poly, offset)

        la = LOOKAHEAD
        corner = self._corner(chain)
        if corner is not None:
            _, c_dist, c_bend, _ = corner
            start_rad = math.radians(CORNER_LOOKAHEAD_START_DEG)
            if c_bend >= start_rad and c_dist <= CORNER_LOOKAHEAD_MAX_DIST:
                span_rad = max(math.radians(CORNER_LOOKAHEAD_FULL_DEG - CORNER_LOOKAHEAD_START_DEG), 1e-6)
                bend_frac = float(np.clip((c_bend - start_rad) / span_rad, 0.0, 1.0))
                prox_frac = float(np.clip((CORNER_LOOKAHEAD_MAX_DIST - c_dist) / (1.2 * P), 0.0, 1.0))
                la = LOOKAHEAD + (LOOKAHEAD_CORNER - LOOKAHEAD) * bend_frac * prox_frac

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
