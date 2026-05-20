"""Persist GUI management-suggestion excerpts for the dashboard timeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

_HISTORY_NAME = "management_suggestions_history.json"
_SCHEMA_VERSION = 1


def history_path(repo_root: Path) -> Path:
    return (repo_root / "temp" / _HISTORY_NAME).resolve()


def load_history(repo_root: Path) -> Dict[str, Any]:
    p = history_path(repo_root)
    if not p.is_file():
        return {"schema_version": _SCHEMA_VERSION, "entries": []}
    try:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"schema_version": _SCHEMA_VERSION, "entries": []}
    if not isinstance(doc, dict):
        return {"schema_version": _SCHEMA_VERSION, "entries": []}
    entries = doc.get("entries")
    if not isinstance(entries, list):
        entries = []
    return {"schema_version": _SCHEMA_VERSION, "entries": entries}


def save_history(repo_root: Path, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    p = history_path(repo_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema_version": _SCHEMA_VERSION, "entries": entries}
    with open(p, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return {"ok": True, "path": str(p), "n_entries": len(entries)}
