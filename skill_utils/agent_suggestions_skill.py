"""
Bundled, rule-based suggestions for operators / GUI (no LLM).

Combines: prediction follow-ups, optional berth-compliance counts, and
per-lot rows from temp/parking_lot_summary_latest.json (timeseries_5s.csv).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_utils.session import AgentSession

from skill_utils.compliance_skills import analyze_static_parking_compliance
from skill_utils.prediction_skills import suggest_follow_up_actions
from skill_utils.revenue_skills import estimate_clip_revenue, suggest_tariff_improvements


def _csv_lot_rows(repo_root: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], int, Optional[str]]:
    p = (repo_root / "temp" / "parking_lot_summary_latest.json").resolve()
    if not p.is_file():
        return [], None, 0, f"No file yet: {p.name}"
    try:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        return [], None, 0, str(e)

    lots = doc.get("lots") or {}
    rows: List[Dict[str, Any]] = []
    for k, lo in sorted(
        lots.items(),
        key=lambda kv: -float((kv[1].get("target") or {}).get("mean") or 0.0),
    ):
        t = lo.get("target") or {}
        try:
            mean_v = float(t.get("mean", 0.0))
        except (TypeError, ValueError):
            mean_v = 0.0
        rows.append(
            {
                "clip": k,
                "mean_vehicle_count": round(mean_v, 2),
                "n_samples_5s": int(lo.get("n_samples_5s", 0) or 0),
            }
        )
    n_lots = int(doc.get("n_lots") or len(rows))
    return rows, doc.get("overall"), n_lots, None


def _compliance_bullets(doc: Dict[str, Any]) -> List[str]:
    if not doc.get("ok"):
        err = doc.get("error")
        return [f"泊位合规：不可用（{err}）"] if err else []
    n_v = int(doc.get("n_vehicle_obstacles_analyzed", 0) or 0)
    if n_v == 0:
        return ["泊位合规：无静态车辆障碍物可分析。"]
    inside = int(doc.get("n_fully_inside_assigned_space", 0) or 0)
    ex = int(doc.get("n_exceeding_assigned_space", 0) or 0)
    none_ = int(doc.get("n_no_overlapping_space", 0) or 0)
    return [
        f"泊位合规（静态 obstacles）：共 {n_v} 辆 → 完全在格 {inside} · 越线 {ex} · 未压到泊位 {none_}。"
    ]


def _pricing_bullets(session: AgentSession, clip: Optional[str], compare_all: bool) -> Tuple[Dict[str, Any], List[str]]:
    rev_args: Dict[str, Any] = {"include_prediction": True, "max_series_points": 0, "compare_all_zones": compare_all}
    if clip:
        rev_args["clip"] = clip
    rev_doc = estimate_clip_revenue(session, rev_args)
    notes: List[str] = []
    summary: Dict[str, Any] = {"ok": False}
    if not rev_doc.get("ok"):
        return {"ok": False, "error": rev_doc.get("error")}, notes

    hist = rev_doc.get("historical") or {}
    summary = {
        "ok": True,
        "zone_key": rev_doc.get("zone_key"),
        "zone_name_zh": rev_doc.get("zone_name_zh"),
        "daily_avg_revenue_cny": hist.get("daily_avg_revenue_cny"),
        "day_revenue_share_pct": hist.get("day_revenue_share_pct"),
        "billing_mode": rev_doc.get("billing_mode"),
        "source_url": rev_doc.get("source_url"),
        "by_zone": rev_doc.get("by_zone"),
    }
    zname = rev_doc.get("zone_name_zh") or rev_doc.get("zone_key")
    daily = hist.get("daily_avg_revenue_cny")
    notes.append(f"收入估算（{zname}·路侧占用代理）：历史日均约 {daily} 元，白天收入占比 {hist.get('day_revenue_share_pct')}%。")

    pred = rev_doc.get("prediction") or {}
    if pred.get("ok"):
        pdaily = (pred.get("predicted") or {}).get("daily_avg_revenue_cny")
        adaily = (pred.get("actual") or {}).get("daily_avg_revenue_cny")
        delta = pred.get("daily_avg_delta_cny")
        notes.append(f"测试集预测日均 {pdaily} 元 vs 实测 {adaily} 元（差 {delta} 元）。")
    elif pred.get("error"):
        notes.append(f"预测收入：{pred.get('error')}")

    if compare_all and rev_doc.get("by_zone"):
        parts = []
        for zk in ("class_1", "class_2", "class_3"):
            row = rev_doc["by_zone"].get(zk) or {}
            parts.append(f"{row.get('zone_name_zh', zk)} {row.get('daily_avg_revenue_cny')}元/日")
        notes.append("三区对比（同占用）：" + " · ".join(parts))

    tariff_doc = suggest_tariff_improvements(session, rev_args)
    if tariff_doc.get("ok") and isinstance(tariff_doc.get("suggestions"), list):
        for s in tariff_doc["suggestions"][:3]:
            notes.append(str(s))

    return summary, notes


def get_agent_suggestions(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    One call for dashboard-style bundles: prediction tips, compliance one-liner, CSV lot table.

    Parameters
    ----------
    clip : optional; defaults to selected_clip for prediction + compliance branches.
    include_compliance : bool, default True.
    max_csv_lots : int, default 24 (cap list size for UI; max 120).
    """
    clip_arg = arguments.get("clip")
    include_compliance = bool(arguments.get("include_compliance", True))
    include_pricing = bool(arguments.get("include_pricing", True))
    compare_all_zones = bool(arguments.get("compare_all_zones", False))
    try:
        max_csv = int(arguments.get("max_csv_lots", 24))
    except (TypeError, ValueError):
        max_csv = 24
    max_csv = max(4, min(max_csv, 120))

    pred_doc = suggest_follow_up_actions(session, {"clip": clip_arg} if clip_arg else {})
    prediction_followups: List[str] = []
    prediction_note: Optional[str] = None
    if pred_doc.get("ok") and isinstance(pred_doc.get("suggestions"), list):
        prediction_followups = [str(x) for x in pred_doc["suggestions"]]
    elif pred_doc.get("ok"):
        prediction_followups = []
    else:
        prediction_note = str(pred_doc.get("error", "prediction suggestions unavailable"))

    compliance_notes: List[str] = []
    if include_compliance:
        cargs: Dict[str, Any] = {}
        if clip_arg:
            cargs["clip"] = clip_arg
        compliance_notes = _compliance_bullets(analyze_static_parking_compliance(session, cargs))

    revenue_summary: Optional[Dict[str, Any]] = None
    pricing_notes: List[str] = []
    if include_pricing:
        clip_for_rev = str(clip_arg).strip() if clip_arg else session.selected_clip
        revenue_summary, pricing_notes = _pricing_bullets(session, clip_for_rev, compare_all_zones)

    rows, overall, n_lots, csv_err = _csv_lot_rows(session.repo_root)
    csv_slice = rows[:max_csv]

    overall_mean: Optional[float] = None
    if overall and isinstance(overall, dict):
        tg = overall.get("target") or {}
        try:
            overall_mean = round(float(tg.get("mean", 0.0)), 4)
        except (TypeError, ValueError):
            overall_mean = None

    all_followups = list(prediction_followups) + list(pricing_notes)

    return {
        "ok": True,
        "prediction_followups": all_followups,
        "prediction_note": prediction_note,
        "compliance_notes": compliance_notes,
        "revenue_summary": revenue_summary,
        "pricing_notes": pricing_notes,
        "pricing_zone_key": session.pricing_zone_key,
        "csv_lots": csv_slice,
        "csv_n_lots_total": n_lots,
        "csv_n_lots_shown": len(csv_slice),
        "csv_overall_mean_vehicle_count": overall_mean,
        "csv_note": csv_err,
    }
