from __future__ import annotations

from typing import Any, Dict

from agent_utils.session import AgentSession

from data_utils.spatial_context import build_spatial_full_context


def get_clip_spatial_context(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Full spatial context from data/DJI_* (scheme C detail)."""
    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "Pass clip or select_parking_lot first."}
    clip = str(clip).strip()
    return build_spatial_full_context(session.data_dir, clip)
