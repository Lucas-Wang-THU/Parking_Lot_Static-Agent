from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from agent_utils.session import AgentSession

_SUMMARY_FILENAME = "parking_lot_summary_latest.json"


def latest_summary_path(session: AgentSession) -> Path:
    return (session.repo_root / "temp" / _SUMMARY_FILENAME).resolve()


def _resolve_dataset_root(session: AgentSession, raw: Optional[str]) -> Path:
    repo = session.repo_root.resolve()
    if raw and str(raw).strip():
        p = Path(str(raw).strip())
        if not p.is_absolute():
            p = (repo / p).resolve()
        else:
            p = p.resolve()
        try:
            p.relative_to(repo)
        except ValueError as e:
            raise ValueError("dataset_root must be under repo_root") from e
        return p
    return (repo / "dataset").resolve()


def run_analyze_parking_lots(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run analyze_parking_lots logic in-process and write temp/parking_lot_summary_latest.json for GUI.
    """
    from analyze_parking_lots import compute_parking_lot_summary

    target_col = str(arguments.get("target_col") or "vehicle_count")
    dataset_root = _resolve_dataset_root(session, arguments.get("dataset_root"))
    doc = compute_parking_lot_summary(dataset_root, target_col=target_col)
    out_path = latest_summary_path(session)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    ov = doc.get("overall") or {}
    tgt = ov.get("target") or {}
    return {
        "ok": True,
        "output_path": str(out_path),
        "n_lots": doc.get("n_lots"),
        "dataset_root": doc.get("dataset_root"),
        "target_col": doc.get("target_col"),
        "overall_target_mean": tgt.get("mean"),
        "overall_target_min": tgt.get("min"),
        "overall_target_max": tgt.get("max"),
        "note": "Per-lot stats are in output_path; the GUI card reloads this file on refresh.",
    }
