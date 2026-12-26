"""Audit historical CSV logs across logs/ and my-car-control-master/logs/.

Read-only scanner that classifies all historical CSVs without deleting or
modifying any raw log files, writes a structured summary table to
``races/historical_logs_audit.csv``, and prints a human-readable report
highlighting the best real-car driving runs.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional


DISARMED_STATES = {"DISARMED", "SCANNING", ""}
LOSS_STATES = {"LOST", "SEARCH", "RECOVER", "BACKUP", "SEEK"}


@dataclass
class LogAuditRow:
    source_dir: str
    filename: str
    rel_path: str
    size_bytes: int
    log_type: str
    category: str
    total_rows: int
    duration_s: float
    armed_frames: int
    armed_duration_s: float
    track_frames: int
    pct_track: float
    mean_throttle: float
    peak_curvature: float
    loss_count: int
    lost_frames: int
    has_behavior_cols: bool


def _safe_float(val: Optional[str], default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _classify_legacy_type(filename: str, fieldnames: List[str]) -> str:
    lower = filename.lower()
    if lower.startswith("depth_drive_preview"):
        return "legacy_depth_preview"
    if lower.startswith("path_advisory"):
        return "legacy_path_advisory"
    if lower.startswith("visual_ttc"):
        return "legacy_visual_ttc"
    if fieldnames and fieldnames[0] == "timestamp":
        return "legacy_vision"
    return "unknown"


def audit_single_csv(path: Path, workspace_root: Path, source_dir: str) -> LogAuditRow:
    rel_path = str(path.relative_to(workspace_root)).replace("\\", "/")
    size_bytes = path.stat().st_size

    if size_bytes == 0:
        return LogAuditRow(
            source_dir=source_dir,
            filename=path.name,
            rel_path=rel_path,
            size_bytes=0,
            log_type="empty_file",
            category="empty_aborted",
            total_rows=0,
            duration_s=0.0,
            armed_frames=0,
            armed_duration_s=0.0,
            track_frames=0,
            pct_track=0.0,
            mean_throttle=0.0,
            peak_curvature=0.0,
            loss_count=0,
            lost_frames=0,
            has_behavior_cols=False,
        )

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []

        if not fieldnames:
            return LogAuditRow(
                source_dir=source_dir,
                filename=path.name,
                rel_path=rel_path,
                size_bytes=size_bytes,
                log_type="empty_file",
                category="empty_aborted",
                total_rows=0,
                duration_s=0.0,
                armed_frames=0,
                armed_duration_s=0.0,
                track_frames=0,
                pct_track=0.0,
                mean_throttle=0.0,
                peak_curvature=0.0,
                loss_count=0,
                lost_frames=0,
                has_behavior_cols=False,
            )

        is_driver_log = "t" in fieldnames and "state" in fieldnames and "throttle" in fieldnames
        if not is_driver_log:
            legacy_type = _classify_legacy_type(path.name, fieldnames)
            row_count = sum(1 for _ in reader)
            category = "empty_aborted" if row_count == 0 else "disarmed_scanning"
            return LogAuditRow(
                source_dir=source_dir,
                filename=path.name,
                rel_path=rel_path,
                size_bytes=size_bytes,
                log_type=legacy_type,
                category=category,
                total_rows=row_count,
                duration_s=0.0,
                armed_frames=0,
                armed_duration_s=0.0,
                track_frames=0,
                pct_track=0.0,
                mean_throttle=0.0,
                peak_curvature=0.0,
                loss_count=0,
                lost_frames=0,
                has_behavior_cols=False,
            )

        has_behavior_cols = "behavior_state" in fieldnames
        total_rows = 0
        t_first: Optional[float] = None
        t_last: Optional[float] = None
        prev_t: Optional[float] = None

        armed_frames = 0
        armed_duration_s = 0.0
        track_frames = 0
        throttle_sum = 0.0
        peak_curvature = 0.0
        loss_count = 0
        lost_frames = 0
        prev_state: Optional[str] = None

        for row in reader:
            total_rows += 1
            t = _safe_float(row.get("t"), -1.0)
            if t >= 0.0:
                if t_first is None:
                    t_first = t
                t_last = t

            dt = 0.0
            if prev_t is not None and t >= prev_t:
                dt = min(t - prev_t, 0.5)
            if t >= 0.0:
                prev_t = t

            state = (row.get("state") or "").strip().upper()
            if state not in DISARMED_STATES:
                armed_frames += 1
                armed_duration_s += dt
                throttle_sum += _safe_float(row.get("throttle"), 0.0)
                curv = abs(_safe_float(row.get("curvature"), 0.0))
                if curv > peak_curvature:
                    peak_curvature = curv
                if state == "TRACK":
                    track_frames += 1
                if state == "LOST":
                    lost_frames += 1
                if prev_state == "TRACK" and state in LOSS_STATES:
                    loss_count += 1

            prev_state = state

    duration_s = max(0.0, (t_last - t_first)) if (t_first is not None and t_last is not None) else 0.0
    if armed_frames > 0 and armed_duration_s == 0.0 and total_rows > 1 and duration_s > 0.0:
        armed_duration_s = duration_s * (armed_frames / total_rows)

    pct_track = (100.0 * track_frames / armed_frames) if armed_frames > 0 else 0.0
    mean_throttle = (throttle_sum / armed_frames) if armed_frames > 0 else 0.0

    if total_rows == 0:
        category = "empty_aborted"
    elif armed_frames == 0:
        category = "disarmed_scanning"
    elif armed_duration_s < 5.0:
        category = "short_test_run"
    else:
        category = "substantial_driving_run"

    return LogAuditRow(
        source_dir=source_dir,
        filename=path.name,
        rel_path=rel_path,
        size_bytes=size_bytes,
        log_type="driver_telemetry",
        category=category,
        total_rows=total_rows,
        duration_s=round(duration_s, 2),
        armed_frames=armed_frames,
        armed_duration_s=round(armed_duration_s, 2),
        track_frames=track_frames,
        pct_track=round(pct_track, 1),
        mean_throttle=round(mean_throttle, 3),
        peak_curvature=round(peak_curvature, 5),
        loss_count=loss_count,
        lost_frames=lost_frames,
        has_behavior_cols=has_behavior_cols,
    )


def run_audit(workspace_root: Path, dirs: List[str], out_csv: Path) -> List[LogAuditRow]:
    rows: List[LogAuditRow] = []
    for rel_dir in dirs:
        dpath = workspace_root / rel_dir
        if not dpath.exists():
            continue
        for csv_path in sorted(dpath.glob("*.csv")):
            rows.append(audit_single_csv(csv_path, workspace_root, rel_dir))

    cat_order = {
        "substantial_driving_run": 0,
        "short_test_run": 1,
        "disarmed_scanning": 2,
        "empty_aborted": 3,
    }
    rows.sort(key=lambda r: (cat_order.get(r.category, 9), -r.armed_duration_s, -r.total_rows, r.rel_path))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(LogAuditRow.__dataclass_fields__.keys())
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    return rows


def print_summary(rows: List[LogAuditRow], out_csv: Path) -> None:
    print(f"Audited {len(rows)} CSV files -> {out_csv}")
    print("\n=== Breakdown by Directory & Category ===")
    by_dir_cat = Counter((r.source_dir, r.category) for r in rows)
    by_cat = Counter(r.category for r in rows)
    by_type = Counter(r.log_type for r in rows)

    for cat in ("substantial_driving_run", "short_test_run", "disarmed_scanning", "empty_aborted"):
        c_logs = by_dir_cat.get(("logs", cat), 0)
        c_sub = by_dir_cat.get(("my-car-control-master/logs", cat), 0)
        print(f"  {cat:24s}: total={by_cat[cat]:3d}  (logs={c_logs:3d}, my-car-control-master/logs={c_sub:3d})")

    print("\n=== Breakdown by Log Schema Type ===")
    for lt, cnt in by_type.most_common():
        print(f"  {lt:24s}: {cnt:3d}")

    substantial = [r for r in rows if r.category == "substantial_driving_run"]
    print(f"\n=== Substantial Real-Car Driving Runs (>= 5s armed): {len(substantial)} runs ===")
    print(
        f"{'Rank':>4}  {'Rel Path':52s}  {'Arm(s)':>6}  {'ArmFrm':>6}  "
        f"{'%TRK':>5}  {'Thr':>5}  {'PeakCurv':>8}  {'Loss':>4}"
    )
    for idx, r in enumerate(substantial[:20], 1):
        print(
            f"{idx:4d}  {r.rel_path:52s}  {r.armed_duration_s:6.1f}  {r.armed_frames:6d}  "
            f"{r.pct_track:5.1f}  {r.mean_throttle:5.2f}  {r.peak_curvature:8.5f}  {r.loss_count:4d}"
        )


def main() -> None:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Audit historical RC car CSV logs (read-only).")
    parser.add_argument("--root", type=Path, default=default_root, help="Workspace root directory.")
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=["logs/archive", "logs", "my-car-control-master/logs"],
        help="Relative directories to scan for CSV logs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: <root>/races/historical_logs_audit.csv).",
    )
    args = parser.parse_args()
    out_csv = args.out if args.out is not None else (args.root / "races" / "historical_logs_audit.csv")
    rows = run_audit(args.root, args.dirs, out_csv)
    print_summary(rows, out_csv)


if __name__ == "__main__":
    main()
