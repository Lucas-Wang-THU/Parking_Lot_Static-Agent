"""
Static parking compliance: vehicle obstacles vs berth polygons from parking_map.yml.
Uses the same geometry rules as data_utils.parking_occupancy (overlap + exceeding).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from agent_utils.session import AgentSession

from data_utils.parking_occupancy import (
    load_parking_spaces_from_map,
    relate_vehicles_to_spaces,
)


def analyze_static_parking_compliance(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    One snapshot: static obstacles JSON for the clip + shared parking map.
    Answers in-slot / overlapping / exceeding-berth for each vehicle obstacle in the file.
    """
    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "Pass clip or select_parking_lot first."}
    clip = str(clip).strip()

    raw_map = arguments.get("map_yml")
    if raw_map:
        map_path = Path(str(raw_map).strip())
        if not map_path.is_absolute():
            map_path = (session.repo_root / map_path).resolve()
    else:
        map_path = (session.repo_root / "dlp" / "parking_map.yml").resolve()

    if not map_path.is_file():
        return {"ok": False, "error": f"parking map not found: {map_path}"}

    obs_path = (session.data_dir / f"{clip}_obstacles.json").resolve()
    if not obs_path.is_file():
        return {"ok": False, "error": f"obstacles file not found: {obs_path}"}

    with open(obs_path, encoding="utf-8") as f:
        obstacles: Dict[str, Any] = json.load(f)

    try:
        spaces = load_parking_spaces_from_map(map_path)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"failed to load map: {e}", "map_yml": str(map_path)}

    rel = relate_vehicles_to_spaces(obstacles=obstacles, spaces=spaces)

    exceeding: List[Dict[str, Any]] = []
    in_slot_ok: List[Dict[str, Any]] = []
    no_slot: List[Dict[str, Any]] = []
    for r in rel:
        row = {
            "obstacle_token": r.obstacle_token,
            "obstacle_type": r.obstacle_type,
            "space_id": r.space_id,
            "is_exceeding_space": r.is_exceeding_space,
        }
        if r.space_id is None:
            no_slot.append(row)
        elif r.is_exceeding_space:
            exceeding.append(row)
        else:
            in_slot_ok.append(row)

    def _cap(lst: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        return lst[:n]

    return {
        "ok": True,
        "clip": clip,
        "scope": "static_baseline_obstacles_json",
        "note": (
            "Geometry-only: uses the clip's obstacles file (static vehicles on map) and berth polygons. "
            "This is not the per-timestep LLM timeline; for counts over time use query_clip_timeseries."
        ),
        "map_yml": str(map_path),
        "obstacles_file": obs_path.name,
        "n_parking_spaces_in_map": len(spaces),
        "n_vehicle_obstacles_analyzed": len(rel),
        "n_assigned_to_a_space": sum(1 for r in rel if r.space_id is not None),
        "n_fully_inside_assigned_space": len(in_slot_ok),
        "n_exceeding_assigned_space": len(exceeding),
        "n_no_overlapping_space": len(no_slot),
        "examples_exceeding": _cap(exceeding, 25),
        "examples_no_space_overlap": _cap(no_slot, 15),
        "examples_in_space": _cap(in_slot_ok, 10),
    }
