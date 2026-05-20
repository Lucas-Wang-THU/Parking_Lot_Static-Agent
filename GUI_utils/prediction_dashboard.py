"""Read-only helpers for GUI: prediction run, config model name, recent training folders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_PRED_FILE = "test_predictions_llm.json"


def read_training_config_model_name(repo_root: Path) -> Optional[str]:
    try:
        from utils.config_loader import load_config

        cfg = load_config(repo_root / "config.yaml")
        name = (cfg.get("model") or {}).get("name")
        if name is None:
            return None
        s = str(name).strip()
        return s or None
    except Exception:
        return None


def list_model_pt_files(model_pt_dir: Optional[Path], limit: int = 12) -> List[str]:
    if model_pt_dir is None or not model_pt_dir.is_dir():
        return []
    pts = sorted(model_pt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in pts[:limit]]


def list_recent_result_runs(repo_root: Path, limit: int = 10) -> List[Dict[str, Any]]:
    res = (repo_root / "result").resolve()
    if not res.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for child in res.iterdir():
        if not child.is_dir():
            continue
        ck = child / "best_model.pt"
        if not ck.is_file():
            continue
        try:
            st = float(ck.stat().st_mtime)
        except OSError:
            continue
        rel = child.resolve().relative_to(repo_root.resolve())
        items.append({"run_dir": rel.as_posix(), "mtime": st})
    items.sort(key=lambda x: -float(x["mtime"]))
    return items[:limit]


def attached_predictions_meta(pred_run_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if pred_run_dir is None:
        return None
    p = (pred_run_dir / _PRED_FILE).resolve()
    if not p.is_file():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    m = doc.get("meta") or {}
    return {
        "model_name": m.get("model_name"),
        "window": m.get("window"),
        "horizon": m.get("horizon"),
        "metrics": m.get("metrics"),
    }


def build_prediction_model_context(repo_root: Path, session: Any) -> Dict[str, Any]:
    rr = repo_root.resolve()
    cfg_model = read_training_config_model_name(rr)
    pt_files = list_model_pt_files(getattr(session, "model_pt_dir", None), 12)
    recent = list_recent_result_runs(rr, 10)
    run_dir = getattr(session, "prediction_run_dir", None)
    attached = str(run_dir.resolve()) if run_dir is not None else None
    meta = attached_predictions_meta(run_dir)
    return {
        "ok": True,
        "config_yaml_model_name": cfg_model,
        "model_pt_files": pt_files,
        "prediction_run_dir": attached,
        "attached_predictions_meta": meta,
        "recent_result_runs": recent,
    }
