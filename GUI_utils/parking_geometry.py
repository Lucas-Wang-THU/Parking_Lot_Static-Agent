"""
Parking-lot geometry PNG + suggestion JSON for the GUI (obstacles vs berth map).

Uses data_utils.parking_occupancy.plot_parking_lot_occupancy — same style as
result/*_t*_actual*_pred*_like.png (dashed berths, blue/orange vehicles).
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CLIP_RE = re.compile(r"^DJI_[A-Za-z0-9_]+$")

# In-process PNG cache (GUI may request the same frame repeatedly).
_GEOM_PNG_CACHE: "OrderedDict[tuple[Any, ...], bytes]" = OrderedDict()
_GEOM_CACHE_MAX = 12


def validate_clip_stem(clip: str) -> Optional[str]:
    s = (clip or "").strip()
    if not s or not _CLIP_RE.match(s):
        return None
    return s


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def try_load_test_predictions(pred_run_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if pred_run_dir is None:
        return None
    p = (pred_run_dir / "test_predictions_llm.json").resolve()
    if not p.is_file():
        return None
    return _load_json(p)


def lookup_actual_pred(
    pred_doc: Optional[Dict[str, Any]], clip: str, relative_time_s: float
) -> Tuple[Optional[float], Optional[float]]:
    if not pred_doc:
        return None, None
    for s in pred_doc.get("samples") or []:
        if s.get("clip") != clip:
            continue
        for step in s.get("forecast_horizon") or []:
            rs = step.get("relative_time_s")
            if rs is None:
                continue
            if abs(float(rs) - float(relative_time_s)) > 1e-4:
                continue
            return float(step["vehicle_count_actual"]), float(step["vehicle_count_pred"])
    return None, None


def max_test_relative_time_for_clip(pred_doc: Optional[Dict[str, Any]], clip: str) -> Optional[float]:
    """Largest `relative_time_s` appearing in test_predictions_llm for this clip."""
    if not pred_doc:
        return None
    mx: Optional[float] = None
    for s in pred_doc.get("samples") or []:
        if s.get("clip") != clip:
            continue
        for step in s.get("forecast_horizon") or []:
            rs = step.get("relative_time_s")
            if rs is None:
                continue
            v = float(rs)
            if mx is None or v > mx:
                mx = v
    return mx


def max_llm_timeline_sample_grid_s(llm_data_dir: Optional[Path], clip: str) -> Optional[float]:
    """Last timeline point's sample_grid_s in `{clip}_parking_lot_llm_5s.json`, if present."""
    if llm_data_dir is None:
        return None
    p = (llm_data_dir / f"{clip}_parking_lot_llm_5s.json").resolve()
    if not p.is_file():
        return None
    try:
        doc = _load_json(p)
    except OSError:
        return None
    tl = doc.get("timeline") or []
    if not tl:
        return None
    return float(tl[-1].get("sample_grid_s", 0.0))


def suggestions_for_clip(
    pred_doc: Optional[Dict[str, Any]], clip: str, limit: int = 10
) -> List[Dict[str, Any]]:
    if not pred_doc:
        return []
    rows: List[Dict[str, Any]] = []
    for s in pred_doc.get("samples") or []:
        if s.get("clip") != clip:
            continue
        for step in s.get("forecast_horizon") or []:
            rs = step.get("relative_time_s")
            if rs is None:
                continue
            rows.append(
                {
                    "relative_time_s": float(rs),
                    "vehicle_count_actual": float(step.get("vehicle_count_actual", 0)),
                    "vehicle_count_pred": float(step.get("vehicle_count_pred", 0)),
                    "abs_error": float(step.get("abs_error", 0)),
                }
            )
    rows.sort(key=lambda r: -r["abs_error"])
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        t = r["relative_time_s"]
        if t in seen:
            continue
        seen.add(t)
        out.append(r)
        if len(out) >= limit:
            break
    return out


def build_geometry_png(
    *,
    repo_root: Path,
    data_dir: Path,
    clip: str,
    relative_time_s: Optional[float],
    pred_run_dir: Optional[Path],
) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Returns (png_bytes, error_message). On success error_message is None.
    """
    stem = validate_clip_stem(clip)
    if not stem:
        return None, "Invalid or missing clip (expected DJI_xxxx)."

    obs_path = (data_dir / f"{stem}_obstacles.json").resolve()
    if not obs_path.is_file():
        return None, f"Obstacles file not found: {obs_path.name}"

    map_yml = (repo_root / "dlp" / "parking_map.yml").resolve()
    if not map_yml.is_file():
        return None, f"parking map not found: {map_yml}"

    pred_doc = try_load_test_predictions(pred_run_dir)
    actual: Optional[float] = None
    pred: Optional[float] = None
    if relative_time_s is not None:
        actual, pred = lookup_actual_pred(pred_doc, stem, float(relative_time_s))

    try:
        obs_mtime = float(obs_path.stat().st_mtime)
    except OSError:
        obs_mtime = 0.0
    pred_path = (pred_run_dir / "test_predictions_llm.json").resolve() if pred_run_dir else None
    pred_mtime = float(pred_path.stat().st_mtime) if pred_path and pred_path.is_file() else 0.0
    ts_key: Optional[float] = None if relative_time_s is None else round(float(relative_time_s), 4)
    cache_key = (
        stem,
        ts_key,
        round(obs_mtime, 4),
        round(pred_mtime, 4),
        None if actual is None else round(float(actual), 6),
        None if pred is None else round(float(pred), 6),
    )
    if cache_key in _GEOM_PNG_CACHE:
        _GEOM_PNG_CACHE.move_to_end(cache_key)
        return _GEOM_PNG_CACHE[cache_key], None

    try:
        obstacles = _load_json(obs_path)
    except OSError as e:
        return None, f"Failed to read obstacles: {e}"

    from data_utils.parking_occupancy import plot_parking_lot_occupancy

    out_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            out_path = Path(tmp.name)
        plot_parking_lot_occupancy(
            stem=stem,
            tsec=relative_time_s,
            map_yml_path=map_yml,
            obstacles=obstacles,
            out_path=out_path,
            actual_count=actual,
            predicted_count=pred,
            render_dpi=100,
            render_figsize=(6.2, 3.6),
        )
        png_bytes = out_path.read_bytes()
        _GEOM_PNG_CACHE[cache_key] = png_bytes
        while len(_GEOM_PNG_CACHE) > _GEOM_CACHE_MAX:
            _GEOM_PNG_CACHE.popitem(last=False)
        return png_bytes, None
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    finally:
        if out_path is not None:
            out_path.unlink(missing_ok=True)
