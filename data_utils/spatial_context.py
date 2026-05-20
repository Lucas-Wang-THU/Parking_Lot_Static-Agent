"""
Spatial context from DLP scene + obstacles (map XY, meters).
Used by export_llm_data (minimal summary) and skill get_clip_spatial_context (full).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


def _aabb_from_obstacles(obstacles: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    """Axis-aligned bounds from obstacle centers ± max(length,width)/2."""
    xs: List[float] = []
    ys: List[float] = []
    for o in obstacles.values():
        if not isinstance(o, dict):
            continue
        c = o.get("coords")
        if not c or len(c) < 2:
            continue
        cx, cy = float(c[0]), float(c[1])
        sz = o.get("size") or [0.0, 0.0]
        half = max(float(sz[0]), float(sz[1])) / 2.0 if sz else 0.0
        xs.extend([cx - half, cx + half])
        ys.extend([cy - half, cy + half])
    if not xs:
        return None
    return {"x_min": min(xs), "x_max": max(xs), "y_min": min(ys), "y_max": max(ys)}


def build_spatial_summary(
    scene: Mapping[str, Any],
    obstacles: Mapping[str, Any],
) -> Dict[str, Any]:
    """Minimal block for LLM_data JSON (scheme C)."""
    bounds = _aabb_from_obstacles(obstacles)
    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "coordinate_frame": "dlp_map_xy",
        "units": "m",
        "scene_token": scene.get("scene_token", ""),
        "n_obstacles": len(obstacles),
        "detail": "Use get_clip_spatial_context skill for obstacle-type breakdown and sample coords.",
    }
    if bounds:
        out["bounds"] = {k: round(v, 6) for k, v in bounds.items()}
    else:
        out["bounds"] = None
    return out


def build_spatial_full_context(data_dir: Path, stem: str) -> Dict[str, Any]:
    """Full spatial payload for agent skill (reads data/DJI_* bundle)."""
    base = data_dir / stem
    scene_path = base.with_name(stem + "_scene.json")
    obs_path = base.with_name(stem + "_obstacles.json")
    if not scene_path.is_file() or not obs_path.is_file():
        return {
            "ok": False,
            "error": f"Missing scene or obstacles for {stem}: {scene_path.name}, {obs_path.name}",
        }
    with open(scene_path, encoding="utf-8") as f:
        scene = json.load(f)
    with open(obs_path, encoding="utf-8") as f:
        obstacles = json.load(f)

    bounds = _aabb_from_obstacles(obstacles)
    types = Counter(str(o.get("type", "?")) for o in obstacles.values() if isinstance(o, dict))
    samples: List[Dict[str, Any]] = []
    for i, o in enumerate(obstacles.values()):
        if not isinstance(o, dict):
            continue
        if i >= 12:
            break
        c = o.get("coords") or [0, 0]
        samples.append(
            {
                "type": o.get("type"),
                "coords_xy": [float(c[0]), float(c[1])] if len(c) >= 2 else None,
                "size_lw_m": o.get("size"),
            }
        )

    summary = build_spatial_summary(scene, obstacles)
    return {
        "ok": True,
        "clip": stem,
        "scene": {
            "scene_token": scene.get("scene_token"),
            "filename": scene.get("filename"),
            "timestamp": scene.get("timestamp"),
        },
        "spatial_summary": summary,
        "obstacle_type_counts": dict(types),
        "obstacle_sample": samples,
        "provenance": {
            "scene_file": scene_path.name,
            "obstacles_file": obs_path.name,
            "data_dir": str(data_dir.resolve()),
        },
    }
