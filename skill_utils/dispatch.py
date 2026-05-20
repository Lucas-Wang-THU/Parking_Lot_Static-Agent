from __future__ import annotations

import json
from typing import Any, Callable, Dict

from agent_utils.session import AgentSession

from skill_utils.llm_data_skills import (
    list_parking_lots,
    load_clip_summary,
    query_clip_timeseries,
    select_parking_lot,
)
from skill_utils.prediction_skills import (
    attach_prediction_run,
    get_parking_operation_forecast,
    get_test_predictions_for_clip,
    suggest_follow_up_actions,
    summarize_prediction_errors_for_clip,
)
from skill_utils.compliance_skills import analyze_static_parking_compliance
from skill_utils.spatial_skills import get_clip_spatial_context
from skill_utils.parking_lot_analysis_skill import run_analyze_parking_lots
from skill_utils.agent_suggestions_skill import get_agent_suggestions
from skill_utils.revenue_skills import (
    estimate_clip_revenue,
    estimate_prediction_revenue,
    get_parking_tariff,
    set_pricing_zone,
    suggest_tariff_improvements,
)

ToolFn = Callable[[AgentSession, Dict[str, Any]], Dict[str, Any]]


def get_session_state(session: AgentSession, _arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "session": session.describe()}


_TOOL_REGISTRY: Dict[str, ToolFn] = {
    "list_parking_lots": list_parking_lots,
    "select_parking_lot": select_parking_lot,
    "get_session_state": get_session_state,
    "load_clip_summary": load_clip_summary,
    "query_clip_timeseries": query_clip_timeseries,
    "get_clip_spatial_context": get_clip_spatial_context,
    "analyze_static_parking_compliance": analyze_static_parking_compliance,
    "attach_prediction_run": attach_prediction_run,
    "get_test_predictions_for_clip": get_test_predictions_for_clip,
    "get_parking_operation_forecast": get_parking_operation_forecast,
    "summarize_prediction_errors_for_clip": summarize_prediction_errors_for_clip,
    "suggest_follow_up_actions": suggest_follow_up_actions,
    "run_analyze_parking_lots": run_analyze_parking_lots,
    "get_agent_suggestions": get_agent_suggestions,
    "get_parking_tariff": get_parking_tariff,
    "set_pricing_zone": set_pricing_zone,
    "estimate_clip_revenue": estimate_clip_revenue,
    "estimate_prediction_revenue": estimate_prediction_revenue,
    "suggest_tariff_improvements": suggest_tariff_improvements,
}


def run_tool(name: str, session: AgentSession, arguments_json: str) -> str:
    fn = _TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps({"ok": False, "error": f"Unknown tool: {name}"}, ensure_ascii=False)
    try:
        args = json.loads(arguments_json or "{}")
        if not isinstance(args, dict):
            args = {}
    except json.JSONDecodeError as e:
        return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {e}"}, ensure_ascii=False)
    try:
        out = fn(session, args)
    except Exception as e:  # noqa: BLE001 — surface to model
        return json.dumps({"ok": False, "error": str(e), "tool": name}, ensure_ascii=False)
    return json.dumps(out, ensure_ascii=False)
