from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _default_repo_root() -> Path:
    # agent_utils/session.py -> parking_lot_static repo root
    return Path(__file__).resolve().parent.parent


@dataclass
class AgentSession:
    """Mutable per-conversation state for parking-lot agent tools."""

    llm_data_dir: Path
    repo_root: Path = field(default_factory=_default_repo_root)
    data_dir: Optional[Path] = None
    model_pt_dir: Optional[Path] = None
    selected_clip: Optional[str] = None
    prediction_run_dir: Optional[Path] = None
    pricing_zone_key: str = "class_1"
    pricing_vehicle_class: str = "small"

    def __post_init__(self) -> None:
        if self.data_dir is None:
            self.data_dir = (self.repo_root / "data").resolve()
        if self.model_pt_dir is None:
            self.model_pt_dir = (self.repo_root / "model_pt").resolve()

    def describe(self) -> dict:
        return {
            "llm_data_dir": str(self.llm_data_dir),
            "repo_root": str(self.repo_root),
            "data_dir": str(self.data_dir) if self.data_dir else None,
            "model_pt_dir": str(self.model_pt_dir) if self.model_pt_dir else None,
            "selected_clip": self.selected_clip,
            "prediction_run_dir": str(self.prediction_run_dir) if self.prediction_run_dir else None,
            "pricing_zone_key": self.pricing_zone_key,
            "pricing_vehicle_class": self.pricing_vehicle_class,
        }
