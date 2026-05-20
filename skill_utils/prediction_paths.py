"""
Convention: agent-driven prediction outputs live under <repo>/temp/ (not under result/ by default).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


# Stable folder for CLI default / repeatable local runs (may be overwritten).
TEMP_PREDICTION_AGENT = Path("temp") / "prediction_agent"

# Fresh folder per auto attach when run_dir is omitted or "auto" / "temp".
TEMP_PREDICTION_RUNS = Path("temp") / "predictions"


def default_prediction_run_dir(repo_root: Path) -> Path:
    """temp/prediction_agent — single default directory."""
    p = (repo_root / TEMP_PREDICTION_AGENT).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_timestamped_prediction_run_dir(repo_root: Path) -> Path:
    """temp/predictions/run_YYYYMMDD_HHMMSS — new directory each call."""
    name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    p = (repo_root / TEMP_PREDICTION_RUNS / name).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_attach_run_dir(session_repo_root: Path, run_dir_arg: str) -> Path:
    """
    - empty, 'auto', 'temp' -> new timestamped dir under temp/predictions/
    - 'default' -> stable temp/prediction_agent/
    - else -> path; if relative, resolved against repo_root
    """
    raw = str(run_dir_arg or "").strip()
    key = raw.lower()
    if key in ("", "auto", "temp"):
        return new_timestamped_prediction_run_dir(session_repo_root)
    if key == "default":
        return default_prediction_run_dir(session_repo_root)
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (session_repo_root / p).resolve()
    else:
        p = p.resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p
