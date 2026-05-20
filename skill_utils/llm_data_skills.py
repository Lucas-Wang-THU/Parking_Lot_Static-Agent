from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from agent_utils.session import AgentSession

_MANIFEST_NAMES = ("llm_clips_manifest.json",)


def _parse_wall(s: str) -> Optional[datetime]:
    s = (s or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s.replace(" ", "T", 1))
    except ValueError:
        return None


def _clip_json_path(llm_data_dir: Path, clip: str) -> Path:
    return llm_data_dir / f"{clip}_parking_lot_llm_5s.json"


def _discover_clips_from_glob(llm_data_dir: Path) -> List[Dict[str, Any]]:
    clips: List[Dict[str, Any]] = []
    for p in sorted(llm_data_dir.glob("*_parking_lot_llm_5s.json")):
        m = re.match(r"^(DJI_\d+)_parking_lot_llm_5s\.json$", p.name)
        if not m:
            continue
        clips.append({"clip": m.group(1), "file": p.name})
    return clips


def list_parking_lots(session: AgentSession, _arguments: Dict[str, Any]) -> Dict[str, Any]:
    root = session.llm_data_dir
    if not root.is_dir():
        return {"ok": False, "error": f"llm_data_dir is not a directory: {root}"}

    manifest_path = None
    for name in _MANIFEST_NAMES:
        cand = root / name
        if cand.is_file():
            manifest_path = cand
            break

    if manifest_path is not None:
        with open(manifest_path, encoding="utf-8") as f:
            man = json.load(f)
        clips = man.get("clips") or []
        return {
            "ok": True,
            "source": str(manifest_path),
            "sampling_interval_s": man.get("sampling_interval_s"),
            "clips": [{"clip": c.get("clip"), "file": c.get("file"), "n_samples": c.get("n_samples")} for c in clips],
        }

    clips = _discover_clips_from_glob(root)
    return {
        "ok": True,
        "source": "glob",
        "clips": clips,
        "note": "No llm_clips_manifest.json found; clips inferred from filenames.",
    }


def select_parking_lot(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    clip = str(arguments.get("clip", "")).strip()
    if not clip:
        return {"ok": False, "error": "clip is required"}
    path = _clip_json_path(session.llm_data_dir, clip)
    if not path.is_file():
        return {"ok": False, "error": f"No JSON for clip {clip!r}: expected {path.name}"}
    session.selected_clip = clip
    return {"ok": True, "selected_clip": clip, "file": path.name}


def load_clip_summary(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "No clip selected; pass clip or call select_parking_lot first."}
    clip = str(clip).strip()
    path = _clip_json_path(session.llm_data_dir, clip)
    if not path.is_file():
        return {"ok": False, "error": f"Missing file: {path}"}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    tl: List[Dict[str, Any]] = doc.get("timeline") or []
    meta = doc.get("meta") or {}
    lot = doc.get("lot") or {}
    hint = {
        "per_slot_timeline_in_llm_json": bool(meta.get("per_slot_state_included")),
        "total_slots_in_lot": lot.get("total_slots"),
        "for_berth_level_compliance": (
            "Call analyze_static_parking_compliance (parking_map.yml + clip obstacles). "
            "Timeline JSON alone does not carry per-slot geometry flags."
        ),
        "for_spatial_bounds_and_types": "Call get_clip_spatial_context.",
    }

    if not tl:
        return {"ok": True, "clip": clip, "n_samples": 0, "meta": meta, "summary": {}, "analysis_hint": hint}

    counts = [int(x.get("vehicle_count", 0)) for x in tl]
    walls = [str(x.get("wall_datetime", "")) for x in tl]
    return {
        "ok": True,
        "clip": clip,
        "file": path.name,
        "meta": meta,
        "lot": lot,
        "n_samples": len(tl),
        "summary": {
            "vehicle_count_min": min(counts),
            "vehicle_count_max": max(counts),
            "vehicle_count_mean": round(sum(counts) / len(counts), 4),
            "wall_datetime_first": walls[0],
            "wall_datetime_last": walls[-1],
            "sample_grid_s_first": float(tl[0].get("sample_grid_s", 0.0)),
            "sample_grid_s_last": float(tl[-1].get("sample_grid_s", 0.0)),
        },
        "analysis_hint": hint,
    }


def _subs_uniform(items: List[Any], max_n: int) -> List[Any]:
    if len(items) <= max_n:
        return items
    if max_n <= 1:
        return [items[0]]
    idxs = [int(round(i * (len(items) - 1) / (max_n - 1))) for i in range(max_n)]
    return [items[i] for i in idxs]


def query_clip_timeseries(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "No clip selected; pass clip or call select_parking_lot first."}
    clip = str(clip).strip()
    path = _clip_json_path(session.llm_data_dir, clip)
    if not path.is_file():
        return {"ok": False, "error": f"Missing file: {path}"}

    max_points = int(arguments.get("max_points", 40))
    max_points = max(1, min(max_points, 500))

    w_from = arguments.get("wall_datetime_from")
    w_to = arguments.get("wall_datetime_to")
    sg_min = arguments.get("sample_grid_s_min")
    sg_max = arguments.get("sample_grid_s_max")

    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    tl: List[Dict[str, Any]] = list(doc.get("timeline") or [])

    dt_from = _parse_wall(str(w_from)) if w_from else None
    dt_to = _parse_wall(str(w_to)) if w_to else None

    filtered: List[Dict[str, Any]] = []
    for row in tl:
        if sg_min is not None and float(row.get("sample_grid_s", 0)) < float(sg_min):
            continue
        if sg_max is not None and float(row.get("sample_grid_s", 0)) > float(sg_max):
            continue
        wd = _parse_wall(str(row.get("wall_datetime", "")))
        if dt_from is not None and wd is not None and wd < dt_from:
            continue
        if dt_to is not None and wd is not None and wd > dt_to:
            continue
        filtered.append(row)

    n_all = len(filtered)
    if len(filtered) > max_points:
        filtered = _subs_uniform(filtered, max_points)
        subsampled = True
    else:
        subsampled = False

    slim = [
        {
            "wall_datetime": r.get("wall_datetime"),
            "sample_grid_s": r.get("sample_grid_s"),
            "vehicle_count": r.get("vehicle_count"),
            "occupancy_rate": r.get("occupancy_rate"),
        }
        for r in filtered
    ]
    return {
        "ok": True,
        "clip": clip,
        "n_matched": n_all,
        "n_returned": len(slim),
        "subsampled_uniform": subsampled,
        "max_points": max_points,
        "points": slim,
    }
