"""
Read DLP JSON bundles under data/, resample each clip to a fixed interval (default 5 s),
and write one JSON file per DJI clip under LLM_data/ for LLM consumption.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from data_utils.dlp_preprocess import (
    discover_dji_stems,
    frame_rows,
    load_dji_bundle,
    ordered_frames_from_scene,
    resample_nearest_interval,
)
from data_utils.spatial_context import build_spatial_summary


def _occupancy_rate(vehicle_count: int, total_slots: Optional[int]) -> Optional[float]:
    if total_slots is None or total_slots <= 0:
        return None
    return float(vehicle_count) / float(total_slots)


def _build_timeline_entry(
    row: Dict[str, Any],
    stem: str,
    total_slots: Optional[int],
) -> Dict[str, Any]:
    vc = int(row["vehicle_count"])
    return {
        "wall_datetime": row["wall_datetime"],
        "source_clip": stem,
        "sample_grid_s": float(row["sample_grid_s"]),
        "relative_time_in_clip_s": float(row["relative_time_s"]),
        "sample_time_delta_s": float(row["sample_time_delta_s"]),
        "vehicle_count": vc,
        "occupied_slots": vc,
        "occupancy_rate": _occupancy_rate(vc, total_slots),
        "dynamic_vehicle_count": int(row["dynamic_vehicle_count"]),
        "instance_count_all": int(row["instance_count_all"]),
        "static_vehicle_obstacle_count": int(row["static_vehicle_obstacle_count"]),
        "frame_token": row["frame_token"],
        "scene_token": row.get("scene_token", ""),
    }


def build_clip_document(
    stem: str,
    sampled: List[Dict[str, Any]],
    data_dir: Path,
    interval_s: float,
    total_slots: Optional[int],
    scene: Dict[str, Any],
    obstacles: Dict[str, Any],
) -> Dict[str, Any]:
    timeline = [_build_timeline_entry(dict(r), stem, total_slots) for r in sampled]
    spatial_summary = build_spatial_summary(scene, obstacles)
    return {
        "schema_version": "1.0",
        "meta": {
            "clip": stem,
            "sampling_interval_s": float(interval_s),
            "time_axis": "wall_clock_within_clip",
            "source_data_dir": str(data_dir),
            "n_samples": len(timeline),
            "per_slot_state_included": False,
            "note": "One file per DJI clip; timeline is chronological within this clip only.",
        },
        "lot": {
            "lot_id": stem,
            "total_slots": total_slots,
        },
        "spatial": spatial_summary,
        "timeline": timeline,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export each data/DJI_* clip to its own 5 s LLM JSON under LLM_data/."
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with DJI_*_frames.json")
    ap.add_argument("--out-dir", type=Path, default=Path("LLM_data"), help="Output directory for JSON files")
    ap.add_argument(
        "--filename-pattern",
        type=str,
        default="{stem}_parking_lot_llm_5s.json",
        help="Per-clip output filename; must contain {stem} (e.g. {stem}_parking_lot_llm_5s.json)",
    )
    ap.add_argument(
        "--manifest-name",
        type=str,
        default="llm_clips_manifest.json",
        help="Written under out-dir: lists all clips and relative JSON paths",
    )
    ap.add_argument(
        "--no-manifest",
        action="store_true",
        help="Do not write the manifest JSON",
    )
    ap.add_argument("--interval-s", type=float, default=5.0, help="Resampling grid in seconds (per clip)")
    ap.add_argument(
        "--total-slots",
        type=int,
        default=None,
        help="If set, occupancy_rate = vehicle_count / total_slots; otherwise occupancy_rate is null",
    )
    args = ap.parse_args()

    if "{stem}" not in args.filename_pattern:
        raise SystemExit("--filename-pattern must contain the placeholder {stem}")

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    stems = discover_dji_stems(data_dir)
    if not stems:
        raise SystemExit(f"No DJI_*_frames.json under {data_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_clips: List[Dict[str, Any]] = []

    for stem in stems:
        frames, agents, instances, obstacles, scene = load_dji_bundle(data_dir, stem)
        ordered = ordered_frames_from_scene(frames, scene)
        dense = frame_rows(ordered, agents, instances, obstacles, scene)
        sampled = resample_nearest_interval(dense, args.interval_s)
        doc = build_clip_document(
            stem, sampled, data_dir, args.interval_s, args.total_slots, scene, obstacles
        )
        out_name = args.filename_pattern.format(stem=stem)
        out_path = out_dir / out_name
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        rel = out_name
        manifest_clips.append(
            {
                "clip": stem,
                "file": rel,
                "n_raw_frames": len(ordered),
                "n_samples": len(sampled),
            }
        )
        print(f"Wrote {out_path}  ({len(sampled)} samples)", flush=True)

    if not args.no_manifest:
        manifest = {
            "schema_version": "1.0",
            "kind": "llm_data_clip_index",
            "out_dir": str(out_dir),
            "sampling_interval_s": float(args.interval_s),
            "total_slots": args.total_slots,
            "clips": manifest_clips,
        }
        man_path = out_dir / args.manifest_name
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"Wrote {man_path}  ({len(manifest_clips)} clips)", flush=True)


if __name__ == "__main__":
    main()
