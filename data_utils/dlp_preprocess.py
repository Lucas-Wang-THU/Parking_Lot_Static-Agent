from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableSequence, Sequence, Tuple

import numpy as np

VEHICLE_AGENT_TYPES = frozenset({"Car", "Medium Vehicle", "Bicycle"})
VEHICLE_OBSTACLE_TYPES = frozenset({"Car", "Medium Vehicle", "Bicycle"})


def discover_dji_stems(data_dir: Path) -> List[str]:
    stems: List[str] = []
    for p in sorted(data_dir.glob("DJI_*_frames.json")):
        if p.is_file():
            stems.append(p.name.replace("_frames.json", ""))
    return stems


def load_dji_bundle(data_dir: Path, stem: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    base = data_dir / stem
    with open(base.with_name(stem + "_frames.json"), encoding="utf-8") as f:
        frames = json.load(f)
    with open(base.with_name(stem + "_agents.json"), encoding="utf-8") as f:
        agents = json.load(f)
    with open(base.with_name(stem + "_instances.json"), encoding="utf-8") as f:
        instances = json.load(f)
    with open(base.with_name(stem + "_obstacles.json"), encoding="utf-8") as f:
        obstacles = json.load(f)
    with open(base.with_name(stem + "_scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    return frames, agents, instances, obstacles, scene


def ordered_frames_from_scene(frames: Mapping[str, Any], scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    tok = scene["first_frame"]
    seen: set[str] = set()
    while tok:
        if tok in seen:
            break
        seen.add(tok)
        fr = frames[tok]
        out.append(fr)
        tok = fr.get("next") or ""
    return out


def vehicle_instance_count(
    frame: Mapping[str, Any],
    agents: Mapping[str, Any],
    instances: Mapping[str, Any],
) -> Tuple[int, int]:
    inst_tokens = frame.get("instances") or []
    n_vehicle = 0
    for it in inst_tokens:
        inst = instances[it]
        agent = agents[inst["agent_token"]]
        if agent.get("type") in VEHICLE_AGENT_TYPES:
            n_vehicle += 1
    return n_vehicle, len(inst_tokens)


def static_vehicle_obstacle_count(obstacles: Mapping[str, Any]) -> int:
    return sum(1 for o in obstacles.values() if o.get("type") in VEHICLE_OBSTACLE_TYPES)


def parse_scene_datetime(scene: Mapping[str, Any]) -> datetime:
    raw = scene.get("timestamp") or ""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized scene timestamp: {raw!r}")


def frame_rows(
    ordered: Sequence[Mapping[str, Any]],
    agents: Mapping[str, Any],
    instances: Mapping[str, Any],
    obstacles: Mapping[str, Any],
    scene: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    base_dt = parse_scene_datetime(scene)
    n_static = static_vehicle_obstacle_count(obstacles)
    rows: List[Dict[str, Any]] = []
    for fr in ordered:
        rel = float(fr["timestamp"])
        n_dynamic, n_all = vehicle_instance_count(fr, agents, instances)
        # For the DLP visualizer, blue blocks come from static obstacles and yellow/orange from instances.
        # We define vehicle_count as the total visible vehicles = static + dynamic.
        n_total = int(n_static) + int(n_dynamic)
        wall = base_dt + timedelta(seconds=rel)
        rows.append(
            {
                "relative_time_s": rel,
                "wall_datetime": wall.isoformat(sep=" "),
                "vehicle_count": n_total,
                "dynamic_vehicle_count": int(n_dynamic),
                "instance_count_all": n_all,
                "static_vehicle_obstacle_count": n_static,
                "frame_token": fr["frame_token"],
                "scene_token": fr.get("scene_token", ""),
            }
        )
    return rows


def resample_nearest_interval(
    rows: Sequence[Mapping[str, Any]],
    interval_s: float,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    times = np.array([float(r["relative_time_s"]) for r in rows], dtype=np.float64)
    max_t = float(times[-1])
    grid = np.arange(0.0, max_t + 1e-9, interval_s, dtype=np.float64)
    sampled: List[Dict[str, Any]] = []
    for g in grid:
        idx = int(np.argmin(np.abs(times - g)))
        r = dict(rows[idx])
        r["sample_grid_s"] = float(g)
        r["sample_time_delta_s"] = float(times[idx] - g)
        sampled.append(r)
    return sampled


def chronological_split(
    rows: Sequence[Mapping[str, Any]],
    train_ratio: float,
    val_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0")
    rlist = [dict(x) for x in rows]
    n = len(rlist)
    if n == 0:
        return [], [], []
    if n == 1:
        return rlist, [], []
    if n == 2:
        return rlist[:1], [], rlist[1:]
    i_train = int(n * train_ratio)
    i_val_end = int(n * (train_ratio + val_ratio))
    i_train = min(max(i_train, 1), n - 2)
    i_val_end = min(max(i_val_end, i_train + 1), n - 1)
    train = rlist[:i_train]
    val = rlist[i_train:i_val_end]
    test = rlist[i_val_end:]
    return train, val, test


def rows_to_csv(rows: Sequence[Mapping[str, Any]], path: Path, fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def plot_vehicle_timeseries(
    rows: Sequence[Mapping[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        return
    xs = [float(r["relative_time_s"]) for r in rows]
    ys = [int(r["vehicle_count"]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1)
    ax.set_xlabel("Time from scene start (s)")
    ax.set_ylabel("Vehicle instance count")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
