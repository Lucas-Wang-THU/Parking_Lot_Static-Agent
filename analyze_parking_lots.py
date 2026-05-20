"""
Treat each DJI clip as an independent parking lot and compute per-lot and cross-lot statistics.

Input: dataset/DJI_xxxx/timeseries_5s.csv
Output: result/<timestamp>/parking_lot_summary.json

Also exposes compute_parking_lot_summary() for the agent GUI (temp/parking_lot_summary_latest.json).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _read_col(rows: List[Dict[str, str]], col: str) -> np.ndarray:
    vals: List[float] = []
    for row in rows:
        raw = row.get(col)
        if raw is None or raw == "":
            continue
        vals.append(float(raw))
    return np.asarray(vals, dtype=np.float64)


def _stats(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max())}


def _read_timeseries_csv(csv_path: Path, target_col: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fieldnames = set(r.fieldnames or [])
        rows = list(r)
    y = _read_col(rows, target_col)
    dyn = _read_col(rows, "dynamic_vehicle_count") if "dynamic_vehicle_count" in fieldnames else np.array([])
    sta = _read_col(rows, "static_vehicle_obstacle_count") if "static_vehicle_obstacle_count" in fieldnames else np.array([])
    dyn_o: Optional[np.ndarray] = dyn if dyn.size else None
    sta_o: Optional[np.ndarray] = sta if sta.size else None
    return y, dyn_o, sta_o


def compute_parking_lot_summary(
    dataset_root: Path,
    target_col: str = "vehicle_count",
) -> Dict[str, Any]:
    """
    Build the parking_lot_summary document (no I/O except reading CSVs).
    """
    dataset_root = dataset_root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    stems = sorted([p.name for p in dataset_root.glob("DJI_*") if (p / "timeseries_5s.csv").is_file()])
    if not stems:
        raise FileNotFoundError(f"No DJI lots found under {dataset_root}")

    per_lot: Dict[str, Dict[str, Any]] = {}
    all_target: List[np.ndarray] = []
    all_dynamic: List[np.ndarray] = []
    all_static: List[np.ndarray] = []

    for stem in stems:
        csv_path = dataset_root / stem / "timeseries_5s.csv"
        y, dyn, sta = _read_timeseries_csv(csv_path, target_col)
        per_lot[stem] = {
            "n_samples_5s": int(y.size),
            "target": _stats(y),
            "dynamic": _stats(dyn) if dyn is not None and dyn.size else None,
            "static": _stats(sta) if sta is not None and sta.size else None,
        }
        all_target.append(y)
        if dyn is not None and dyn.size:
            all_dynamic.append(dyn)
        if sta is not None and sta.size:
            all_static.append(sta)

    y_all = np.concatenate(all_target) if all_target else np.array([])
    dyn_all = np.concatenate(all_dynamic) if all_dynamic else np.array([])
    sta_all = np.concatenate(all_static) if all_static else np.array([])

    return {
        "assumption": "Each DJI_xxxx clip is treated as one independent parking lot.",
        "dataset_root": str(dataset_root),
        "target_col": target_col,
        "n_lots": len(stems),
        "lots": per_lot,
        "overall": {
            "target": _stats(y_all),
            "dynamic": _stats(dyn_all) if dyn_all.size else None,
            "static": _stats(sta_all) if sta_all.size else None,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    ap.add_argument("--result-root", type=Path, default=Path("result"))
    ap.add_argument("--target-col", type=str, default="vehicle_count")
    args = ap.parse_args()

    dataset_root = args.dataset_root.resolve()
    out = compute_parking_lot_summary(dataset_root, args.target_col)

    run_dir = args.result_root.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "parking_lot_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[analyze] saved {out_path}")


if __name__ == "__main__":
    main()
