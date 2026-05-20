"""
Build 5 s-sampled time series (time + in-lot vehicle counts), plots, and train/val/test CSVs per DJI clip.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_utils.dlp_preprocess import (
    chronological_split,
    discover_dji_stems,
    frame_rows,
    load_dji_bundle,
    ordered_frames_from_scene,
    plot_vehicle_timeseries,
    resample_nearest_interval,
    rows_to_csv,
)

CSV_FIELDS = (
    "sample_grid_s",
    "relative_time_s",
    "wall_datetime",
    "vehicle_count",
    "dynamic_vehicle_count",
    "instance_count_all",
    "static_vehicle_obstacle_count",
    "sample_time_delta_s",
    "frame_token",
    "scene_token",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="DLP JSON -> 5s dataset + plots + splits")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with DJI_* JSON files")
    ap.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Output root")
    ap.add_argument("--interval-s", type=float, default=5.0, help="Resampling interval in seconds")
    ap.add_argument("--train-ratio", type=float, default=0.7, help="Chronological train fraction")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="Chronological validation fraction (test = remainder)")
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    stems = discover_dji_stems(data_dir)
    if not stems:
        raise SystemExit(f"No DJI_*_frames.json under {data_dir}")

    summary: list[dict] = []
    for stem in stems:
        frames, agents, instances, obstacles, scene = load_dji_bundle(data_dir, stem)
        ordered = ordered_frames_from_scene(frames, scene)
        dense = frame_rows(ordered, agents, instances, obstacles, scene)
        sampled = resample_nearest_interval(dense, args.interval_s)
        train, val, test = chronological_split(sampled, args.train_ratio, args.val_ratio)

        clip_dir = out_dir / stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        rows_to_csv(sampled, clip_dir / "timeseries_5s.csv", CSV_FIELDS)
        rows_to_csv(train, clip_dir / "train.csv", CSV_FIELDS)
        rows_to_csv(val, clip_dir / "val.csv", CSV_FIELDS)
        rows_to_csv(test, clip_dir / "test.csv", CSV_FIELDS)

        plot_dir = out_dir / "plots"
        plot_vehicle_timeseries(
            sampled,
            plot_dir / f"{stem}_vehicles.png",
            title=f"{stem}: vehicles vs time (5 s samples)",
        )
        summary.append(
            {
                "stem": stem,
                "n_frames": len(ordered),
                "n_samples_5s": len(sampled),
                "n_train": len(train),
                "n_val": len(val),
                "n_test": len(test),
            }
        )

    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump({"clips": summary, "interval_s": args.interval_s}, f, indent=2)


if __name__ == "__main__":
    main()
