"""Threaded YOLO11/YOLOv8 ONNX object detector, IoU tracker, and distance estimator.

Runs locally on CPU via ``cv2.dnn.readNetFromONNX`` (no ``onnxruntime`` or
PyTorch required), operating on the **full uncropped** camera frame so traffic
lights above the lane-crop horizon remain visible.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import FOCAL_FRACTION, HORIZON_FRACTION

DEFAULT_CLASS_NAMES = ["car", "pedestrian", "light_red", "light_green"]

_LABEL_ALIASES: dict[str, str] = {
    "car": "car",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "light_red": "light_red",
    "red_light": "light_red",
    "red light": "light_red",
    "red traffic light": "light_red",
    "light_green": "light_green",
    "green_light": "light_green",
    "green light": "light_green",
    "green traffic light": "light_green",
}


def canonicalize_label(label: str) -> str:
    """Normalize Roboflow/YOLO class names to canonical Smart Road labels."""
    clean = label.strip().lower()
    return _LABEL_ALIASES.get(clean, label.strip())

# Approximate real-world heights (cm) used for apparent-height distance fallback
# (especially for tall traffic-light housings that extend above the horizon).
NOMINAL_HEIGHT_CM: dict[str, float] = {
    "light_red": 15.0,
    "light_green": 15.0,
    "car": 3.2,
    "pedestrian": 5.0,
}

# Plausibility filters for "car" detections to reject road-dash false positives
# (e.g. tall narrow black dash strips scoring ~0.45-0.49 vs real cars at >=0.76).
CAR_MIN_CONF: float = 0.58
CAR_MIN_ASPECT: float = 0.70
CAR_CLOSE_MIN_WIDTH_NORM: float = 0.045


def is_plausible_car_detection(
    conf: float,
    box_norm: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    z_cm: float,
    *,
    min_conf: float = CAR_MIN_CONF,
) -> bool:
    """Return True when a YOLO 'car' box is consistent with a real car on the mat."""
    if conf < float(min_conf):
        return False
    x1, y1, x2, y2 = box_norm
    bw_norm = max(0.0, float(x2 - x1))
    bh_norm = max(0.0, float(y2 - y1))
    bw_px = bw_norm * max(1.0, float(frame_w))
    bh_px = bh_norm * max(1.0, float(frame_h))
    if bh_px < 2.0 or (bw_px / bh_px) < CAR_MIN_ASPECT:
        return False
    if z_cm < 30.0 and bw_norm < CAR_CLOSE_MIN_WIDTH_NORM:
        return False
    return True


@dataclass
class DetectedObject:
    """Single tracked object with smoothed ground-plane coordinates."""

    track_id: int
    class_id: int
    label: str
    conf: float
    box_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0..1] full frame
    x_cm: float                                  # sideways ground position (right+), cm
    z_cm: float                                  # forward ground distance, cm
    vz_cm_s: float = 0.0                         # closing speed, cm/s (negative = approaching)
    age_frames: int = 1
    missed_frames: int = 0


@dataclass
class ObjectPerception:
    """Snapshot exposed by the detector thread to the main driving loop."""

    objects: list[DetectedObject] = field(default_factory=list)
    det_ms: float = 0.0
    det_fps: float = 0.0
    frame_seq: int = -1
    model_loaded: bool = False
    status: str = "NO MODEL"


def letterbox_bgr(
    img: np.ndarray, imgsz: int = 416
) -> tuple[np.ndarray, float, int, int]:
    """Resize BGR image preserving aspect ratio onto a gray ``imgsz x imgsz`` canvas."""
    h, w = img.shape[:2]
    scale = min(imgsz / float(max(1, w)), imgsz / float(max(1, h)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def decode_yolo_output(
    raw_out: np.ndarray,
    class_names: list[str],
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thr: float = 0.40,
    iou_thr: float = 0.45,
) -> list[tuple[int, str, float, tuple[float, float, float, float]]]:
    """Decode Ultralytics YOLOv8/YOLO11 ONNX output into normalized full-frame boxes.

    Accepts ``(1, 4+C, N)`` or ``(1, N, 4+C)`` tensors (with or without batch dim).
    Returns ``[(class_id, label, conf, (x1, y1, x2, y2)), ...]`` after NMS.
    """
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return []

    num_classes = len(class_names)
    expected_ch = 4 + num_classes
    # Standard Ultralytics ONNX layout is (4+C, N); transpose if (N, 4+C).
    if arr.shape[0] == expected_ch:
        preds = arr.T
    elif arr.shape[1] == expected_ch:
        preds = arr
    elif arr.shape[0] < arr.shape[1]:
        preds = arr.T
    else:
        preds = arr

    if preds.shape[1] < 5:
        return []

    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]
    keep = confs >= float(conf_thr)
    if not np.any(keep):
        return []

    preds = preds[keep]
    cls_ids = cls_ids[keep]
    confs = confs[keep]

    inv_scale = 1.0 / max(float(scale), 1e-6)
    cx = (preds[:, 0] - pad_x) * inv_scale
    cy = (preds[:, 1] - pad_y) * inv_scale
    bw = preds[:, 2] * inv_scale
    bh = preds[:, 3] * inv_scale

    x1 = np.clip(cx - 0.5 * bw, 0.0, float(orig_w))
    y1 = np.clip(cy - 0.5 * bh, 0.0, float(orig_h))
    x2 = np.clip(cx + 0.5 * bw, 0.0, float(orig_w))
    y2 = np.clip(cy + 0.5 * bh, 0.0, float(orig_h))

    boxes_xywh: list[list[int]] = []
    scores_list: list[float] = []
    valid_idx: list[int] = []
    for i in range(len(preds)):
        w_i = float(x2[i] - x1[i])
        h_i = float(y2[i] - y1[i])
        if w_i < 2.0 or h_i < 2.0:
            continue
        boxes_xywh.append([int(round(x1[i])), int(round(y1[i])), int(round(w_i)), int(round(h_i))])
        scores_list.append(float(confs[i]))
        valid_idx.append(i)

    if not boxes_xywh:
        return []

    nms = cv2.dnn.NMSBoxes(boxes_xywh, scores_list, float(conf_thr), float(iou_thr))
    if nms is None or len(nms) == 0:
        return []

    results: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
    ow = max(1.0, float(orig_w))
    oh = max(1.0, float(orig_h))
    for k in np.asarray(nms).reshape(-1):
        i = valid_idx[int(k)]
        cid = int(cls_ids[i])
        raw_label = class_names[cid] if 0 <= cid < len(class_names) else f"cls_{cid}"
        label = canonicalize_label(raw_label)
        box_norm = (
            float(np.clip(x1[i] / ow, 0.0, 1.0)),
            float(np.clip(y1[i] / oh, 0.0, 1.0)),
            float(np.clip(x2[i] / ow, 0.0, 1.0)),
            float(np.clip(y2[i] / oh, 0.0, 1.0)),
        )
        results.append((cid, label, float(confs[i]), box_norm))
    return results


def estimate_distance_cm(
    label: str,
    box_norm: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    horizon_frac: float = HORIZON_FRACTION,
    focal_frac: float = FOCAL_FRACTION,
    camera_height_cm: float = 4.0,
) -> tuple[float, float]:
    """Estimate ``(x_cm, z_cm)`` on the flat ground plane from a normalized box."""
    x1, y1, x2, y2 = box_norm
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))
    f_px = focal_frac * fw
    y_h = horizon_frac * fh
    cx = 0.5 * (x1 + x2) * fw
    y2_px = y2 * fh
    box_h_px = max((y2 - y1) * fh, 4.0)
    dy = y2_px - y_h

    nominal_h = NOMINAL_HEIGHT_CM.get(label, 5.0)
    z_height = (f_px * nominal_h) / box_h_px

    is_light = label in ("light_red", "light_green")
    if is_light:
        if dy < 25.0:
            z_cm = z_height
        else:
            z_ground = (f_px / dy) * camera_height_cm
            z_cm = 0.5 * z_ground + 0.5 * z_height
    else:
        if dy > max(10.0, 0.015 * fh):
            z_cm = (f_px / dy) * camera_height_cm
        else:
            # Box bottom is at/above the horizon (off the mat, e.g. background people)
            # -> report max range so it never falsely triggers a close-range stop.
            z_cm = 200.0

    z_cm = float(np.clip(z_cm, 4.0, 200.0))
    x_cm = float(((cx - 0.5 * fw) / max(f_px, 1e-3)) * z_cm)
    return x_cm, z_cm


def _box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _labels_compatible(a: str, b: str) -> bool:
    if a == b:
        return True
    # Allow red <-> green handoff on the same traffic-light housing without ghosting.
    lights = ("light_red", "light_green")
    return a in lights and b in lights


class ObjectTracker:
    """Lightweight greedy IoU tracker with EMA smoothing and closing speed."""

    def __init__(
        self,
        iou_thr: float = 0.25,
        alpha: float = 0.45,
        max_missed: int = 3,
    ) -> None:
        self.iou_thr = float(iou_thr)
        self.alpha = float(alpha)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: dict[int, tuple[DetectedObject, float]] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        detections: list[tuple[int, str, float, tuple[float, float, float, float], float, float]],
        now: float,
    ) -> list[DetectedObject]:
        """Update tracks with ``[(cls_id, label, conf, box_norm, x_cm, z_cm), ...]``."""
        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = set(range(len(detections)))

        candidates: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            tr_obj, _ = self._tracks[tid]
            for di in unmatched_dets:
                _, d_label, _, d_box, _, _ = detections[di]
                if not _labels_compatible(tr_obj.label, d_label):
                    continue
                iou = _box_iou(tr_obj.box_norm, d_box)
                if iou >= self.iou_thr:
                    candidates.append((iou, tid, di))

        candidates.sort(key=lambda item: item[0], reverse=True)
        a = self.alpha
        for _, tid, di in candidates:
            if tid not in unmatched_tracks or di not in unmatched_dets:
                continue
            unmatched_tracks.remove(tid)
            unmatched_dets.remove(di)
            prev, prev_t = self._tracks[tid]
            d_cid, d_label, d_conf, d_box, d_x, d_z = detections[di]
            dt = max(now - prev_t, 1e-3)
            new_box = tuple(a * d_box[k] + (1.0 - a) * prev.box_norm[k] for k in range(4))
            new_x = a * d_x + (1.0 - a) * prev.x_cm
            new_z = a * d_z + (1.0 - a) * prev.z_cm
            inst_vz = (new_z - prev.z_cm) / dt
            inst_vz = float(np.clip(inst_vz, -150.0, 150.0))
            new_vz = 0.35 * inst_vz + 0.65 * prev.vz_cm_s
            self._tracks[tid] = (
                DetectedObject(
                    track_id=tid,
                    class_id=d_cid,
                    label=d_label,
                    conf=d_conf,
                    box_norm=new_box,  # type: ignore[arg-type]
                    x_cm=float(new_x),
                    z_cm=float(new_z),
                    vz_cm_s=float(new_vz),
                    age_frames=prev.age_frames + 1,
                    missed_frames=0,
                ),
                now,
            )

        # Age unmatched tracks and drop stale ones.
        for tid in list(unmatched_tracks):
            prev, prev_t = self._tracks[tid]
            missed = prev.missed_frames + 1
            if missed > self.max_missed:
                del self._tracks[tid]
            else:
                self._tracks[tid] = (
                    DetectedObject(
                        track_id=prev.track_id,
                        class_id=prev.class_id,
                        label=prev.label,
                        conf=prev.conf,
                        box_norm=prev.box_norm,
                        x_cm=prev.x_cm,
                        z_cm=prev.z_cm,
                        vz_cm_s=prev.vz_cm_s,
                        age_frames=prev.age_frames,
                        missed_frames=missed,
                    ),
                    prev_t,
                )

        # Spawn new tracks for unmatched detections.
        for di in unmatched_dets:
            d_cid, d_label, d_conf, d_box, d_x, d_z = detections[di]
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = (
                DetectedObject(
                    track_id=tid,
                    class_id=d_cid,
                    label=d_label,
                    conf=d_conf,
                    box_norm=d_box,
                    x_cm=float(d_x),
                    z_cm=float(d_z),
                    vz_cm_s=0.0,
                    age_frames=1,
                    missed_frames=0,
                ),
                now,
            )

        return [obj for obj, _ in sorted(self._tracks.values(), key=lambda it: it[0].z_cm)]


class ObjectDetectorThread:
    """Background OpenCV-DNN YOLO ONNX detector running on full uncropped frames."""

    def __init__(
        self,
        model_path: str | None = None,
        classes_path: str | None = None,
        *,
        imgsz: int = 416,
        conf_thr: float = 0.40,
        car_conf_thr: float = CAR_MIN_CONF,
        iou_thr: float = 0.45,
        camera_height_cm: float = 4.0,
        focal_frac: float = FOCAL_FRACTION,
    ) -> None:
        self.model_path = model_path
        self.classes_path = classes_path
        self.imgsz = int(imgsz)
        self.conf_thr = float(conf_thr)
        self.car_conf_thr = max(float(conf_thr), float(car_conf_thr))
        self.iou_thr = float(iou_thr)
        self.camera_height_cm = float(camera_height_cm)
        self.focal_frac = float(focal_frac)

        self.class_names = self._load_class_names(classes_path)
        self.net: cv2.dnn.Net | None = None
        self.model_loaded = False
        self._load_error = ""
        if model_path and os.path.isfile(model_path):
            try:
                net = cv2.dnn.readNetFromONNX(model_path)
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.net = net
                self.model_loaded = True
            except cv2.error as exc:
                self._load_error = str(exc)
                print(f"[DETECTOR] Failed to load ONNX model {model_path}: {exc}")
        elif model_path:
            print(f"[DETECTOR] Model not found at {model_path} -- running in NO MODEL mode.")

        self.tracker = ObjectTracker()
        self._in_lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._new_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending: tuple[np.ndarray, int, float] | None = None
        self._latest = ObjectPerception(
            model_loaded=self.model_loaded,
            status="READY" if self.model_loaded else ("LOAD ERR" if self._load_error else "NO MODEL"),
        )
        self._fps_count = 0
        self._fps_t0 = time.monotonic()
        self._fps = 0.0
        self._thread = threading.Thread(target=self._loop, name="yolo-detector", daemon=True)

    @staticmethod
    def _load_class_names(classes_path: str | None) -> list[str]:
        if classes_path and os.path.isfile(classes_path):
            try:
                with open(classes_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and all(isinstance(x, str) for x in data):
                    return list(data)
            except (OSError, json.JSONDecodeError):
                pass
        return list(DEFAULT_CLASS_NAMES)

    def start(self) -> None:
        if self.model_loaded and not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._new_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def submit(
        self, frame_bgr: np.ndarray, seq: int, horizon_frac: float = HORIZON_FRACTION
    ) -> None:
        """Queue the newest full uncropped BGR frame for asynchronous inference."""
        if not self.model_loaded:
            return
        with self._in_lock:
            self._pending = (frame_bgr, int(seq), float(horizon_frac))
        self._new_event.set()

    def latest(self) -> ObjectPerception:
        """Return the latest completed detection snapshot."""
        with self._out_lock:
            return self._latest

    def infer_sync(
        self,
        frame_bgr: np.ndarray,
        seq: int,
        now: float,
        horizon_frac: float = HORIZON_FRACTION,
    ) -> ObjectPerception:
        """Run detection synchronously (used for deterministic offline ``--video`` tests)."""
        if not self.model_loaded or self.net is None:
            return self._latest

        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, scale, pad_x, pad_y = letterbox_bgr(frame_bgr, self.imgsz)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(self.imgsz, self.imgsz),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        raw_out = self.net.forward()
        decoded = decode_yolo_output(
            raw_out,
            self.class_names,
            orig_w,
            orig_h,
            scale,
            pad_x,
            pad_y,
            conf_thr=self.conf_thr,
            iou_thr=self.iou_thr,
        )

        dets_with_dist: list[tuple[int, str, float, tuple[float, float, float, float], float, float]] = []
        for cid, label, conf, box_norm in decoded:
            x_cm, z_cm = estimate_distance_cm(
                label,
                box_norm,
                orig_w,
                orig_h,
                horizon_frac=horizon_frac,
                focal_frac=self.focal_frac,
                camera_height_cm=self.camera_height_cm,
            )
            if label == "car" and not is_plausible_car_detection(
                conf, box_norm, orig_w, orig_h, z_cm, min_conf=self.car_conf_thr
            ):
                continue
            dets_with_dist.append((cid, label, conf, box_norm, x_cm, z_cm))

        tracked = self.tracker.update(dets_with_dist, now)
        det_ms = (time.perf_counter() - t0) * 1000.0
        wall = time.monotonic()
        self._fps_count += 1
        if wall - self._fps_t0 >= 1.0:
            self._fps = self._fps_count / (wall - self._fps_t0)
            self._fps_count = 0
            self._fps_t0 = wall

        snap = ObjectPerception(
            objects=tracked,
            det_ms=det_ms,
            det_fps=self._fps if self._fps > 0 else (1000.0 / max(det_ms, 1.0)),
            frame_seq=int(seq),
            model_loaded=True,
            status="OK",
        )
        with self._out_lock:
            self._latest = snap
        return snap

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._new_event.wait(timeout=0.1):
                continue
            self._new_event.clear()
            with self._in_lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue
            frame_bgr, seq, horizon_frac = item
            try:
                self.infer_sync(frame_bgr, seq, time.monotonic(), horizon_frac=horizon_frac)
            except cv2.error as exc:
                with self._out_lock:
                    self._latest = ObjectPerception(
                        model_loaded=self.model_loaded,
                        status=f"ERR: {exc}",
                    )
