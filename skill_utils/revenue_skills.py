"""
Agent tools: Beijing road parking tariffs (class 1/2/3) and occupancy-proxy revenue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_utils.session import AgentSession

from skill_utils.llm_data_skills import _clip_json_path
from skill_utils.pricing_engine import (
    VALID_ZONE_KEYS,
    integrate_revenue,
    load_tariff_doc,
    normalize_vehicle_class,
    normalize_zone_key,
    parse_wall_datetime,
    subsample_series,
    tariff_path,
)
from skill_utils.prediction_skills import _ensure_predictions_and_load

_ALL_ZONES = list(VALID_ZONE_KEYS)


def _zone_label(doc: Dict[str, Any], zone_key: str) -> str:
    cat = (doc.get("zone_catalog") or {}).get(zone_key) or {}
    name = cat.get("name_zh") or zone_key
    return str(name)


def get_parking_tariff(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    try:
        doc = load_tariff_doc(session.repo_root)
    except OSError as e:
        return {"ok": False, "error": str(e)}

    zone_arg = arguments.get("zone_key")
    try:
        zone_key = normalize_zone_key(zone_arg or session.pricing_zone_key)
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    vehicle_class = session.pricing_vehicle_class
    if arguments.get("vehicle_class"):
        try:
            vehicle_class = normalize_vehicle_class(str(arguments.get("vehicle_class")))
        except ValueError as e:
            return {"ok": False, "error": str(e)}

    src = doc.get("source") or {}
    derived = doc.get("derived_for_algorithm") or {}
    day_rates = derived.get("small_blended_yuan_per_hour_day") or {}
    night_rates = derived.get("small_yuan_per_hour_night") or {}

    zones_out = []
    for zk in _ALL_ZONES:
        zones_out.append(
            {
                "zone_key": zk,
                "name_zh": _zone_label(doc, zk),
                "small_day_yuan_per_hour": day_rates.get(zk),
                "small_night_yuan_per_hour": night_rates.get(zk),
            }
        )

    rates = doc.get("rates_cny") or {}
    zone_rates = rates.get(zone_key) or {}

    return {
        "ok": True,
        "billing_mode": doc.get("billing_mode"),
        "source": src,
        "site_assumption": doc.get("site_assumption"),
        "disclaimers": doc.get("disclaimers"),
        "session_zone_key": session.pricing_zone_key,
        "zone_key": zone_key,
        "zone_name_zh": _zone_label(doc, zone_key),
        "vehicle_class": vehicle_class,
        "all_zones_summary": zones_out,
        "selected_zone_rates_cny": zone_rates.get(vehicle_class),
        "policy_hooks_for_ai": doc.get("policy_hooks_for_ai"),
        "tariff_file": str(tariff_path(session.repo_root)),
    }


def set_pricing_zone(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    try:
        zk = normalize_zone_key(arguments.get("zone_key") or session.pricing_zone_key)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    session.pricing_zone_key = zk
    if arguments.get("vehicle_class") is not None:
        try:
            session.pricing_vehicle_class = normalize_vehicle_class(str(arguments.get("vehicle_class")))
        except ValueError as e:
            return {"ok": False, "error": str(e)}
    try:
        doc = load_tariff_doc(session.repo_root)
    except OSError as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "pricing_zone_key": session.pricing_zone_key,
        "pricing_zone_name_zh": _zone_label(doc, session.pricing_zone_key),
        "pricing_vehicle_class": session.pricing_vehicle_class,
    }


def _load_timeline_for_clip(session: AgentSession, clip: str) -> Tuple[Optional[List[Dict[str, Any]]], float, Optional[str]]:
    path = _clip_json_path(session.llm_data_dir, clip)
    if not path.is_file():
        return None, 5.0, f"Missing LLM_data file: {path.name}"
    import json

    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    meta = doc.get("meta") or {}
    interval = float(meta.get("sampling_interval_s") or 5.0)
    return list(doc.get("timeline") or []), interval, None


def _revenue_from_timeline_rows(
    rows: List[Dict[str, Any]],
    *,
    zone_key: str,
    vehicle_class: str,
    interval_s: float,
    tariff_doc: Dict[str, Any],
    count_key: str = "vehicle_count",
    max_series_points: int = 0,
) -> Dict[str, Any]:
    counts: List[float] = []
    dts: List[Any] = []
    for row in rows:
        wd = row.get("wall_datetime")
        dt = parse_wall_datetime(str(wd)) if wd else None
        if dt is None:
            continue
        try:
            counts.append(float(row.get(count_key, 0)))
        except (TypeError, ValueError):
            counts.append(0.0)
        dts.append(dt)

    out = integrate_revenue(
        counts=counts,
        datetimes=dts,
        zone_key=zone_key,
        vehicle_class=vehicle_class,
        interval_s=interval_s,
        tariff_doc=tariff_doc,
    )
    if max_series_points > 0:
        out["series"] = subsample_series(out.get("series") or [], max_series_points)
    return out


def estimate_clip_revenue(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "No clip; pass clip or select_parking_lot first."}
    clip = str(clip).strip()

    try:
        zone_key = normalize_zone_key(arguments.get("zone_key") or session.pricing_zone_key)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    try:
        vehicle_class = normalize_vehicle_class(
            arguments.get("vehicle_class") or session.pricing_vehicle_class
        )
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    compare_all = bool(arguments.get("compare_all_zones", False))
    include_prediction = bool(arguments.get("include_prediction", True))
    try:
        max_series = int(arguments.get("max_series_points", 400))
    except (TypeError, ValueError):
        max_series = 400
    max_series = max(0, min(max_series, 2000))

    try:
        tariff_doc = load_tariff_doc(session.repo_root)
    except OSError as e:
        return {"ok": False, "error": str(e)}

    timeline, interval_s, err = _load_timeline_for_clip(session, clip)
    if err:
        return {"ok": False, "error": err, "clip": clip}

    historical = _revenue_from_timeline_rows(
        timeline or [],
        zone_key=zone_key,
        vehicle_class=vehicle_class,
        interval_s=interval_s,
        tariff_doc=tariff_doc,
        max_series_points=max_series,
    )

    by_zone: Optional[Dict[str, Any]] = None
    if compare_all:
        by_zone = {}
        for zk in _ALL_ZONES:
            r = _revenue_from_timeline_rows(
                timeline or [],
                zone_key=zk,
                vehicle_class=vehicle_class,
                interval_s=interval_s,
                tariff_doc=tariff_doc,
                max_series_points=0,
            )
            by_zone[zk] = {
                "zone_name_zh": _zone_label(tariff_doc, zk),
                "daily_avg_revenue_cny": r["daily_avg_revenue_cny"],
                "day_revenue_share_pct": r["day_revenue_share_pct"],
            }

    prediction_block: Optional[Dict[str, Any]] = None
    if include_prediction:
        prediction_block = _prediction_revenue_for_clip(
            session, clip, zone_key, vehicle_class, interval_s, tariff_doc, compare_all, max_series
        )

    return {
        "ok": True,
        "clip": clip,
        "zone_key": zone_key,
        "zone_name_zh": _zone_label(tariff_doc, zone_key),
        "vehicle_class": vehicle_class,
        "billing_mode": tariff_doc.get("billing_mode"),
        "sampling_interval_s": interval_s,
        "historical": historical,
        "by_zone": by_zone,
        "prediction": prediction_block,
        "source_url": (tariff_doc.get("source") or {}).get("url"),
    }


def _prediction_revenue_for_clip(
    session: AgentSession,
    clip: str,
    zone_key: str,
    vehicle_class: str,
    interval_s: float,
    tariff_doc: Dict[str, Any],
    compare_all: bool,
    max_series: int,
) -> Dict[str, Any]:
    doc, err = _ensure_predictions_and_load(session)
    if err:
        return {"ok": False, **{k: v for k, v in err.items() if k != "ok"}}

    actual_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []
    for sample in doc.get("samples") or []:
        if sample.get("clip") != clip:
            continue
        for step in sample.get("forecast_horizon") or []:
            wd = step.get("wall_datetime")
            if not wd:
                continue
            actual_rows.append(
                {
                    "wall_datetime": wd,
                    "vehicle_count": step.get("vehicle_count_actual", step.get("vehicle_count")),
                }
            )
            pred_rows.append(
                {
                    "wall_datetime": wd,
                    "vehicle_count": step.get("vehicle_count_pred", step.get("vehicle_count_pred_raw")),
                }
            )

    if not actual_rows:
        return {
            "ok": False,
            "error": f"No test prediction steps for clip {clip} in attached run.",
        }

    actual_rev = _revenue_from_timeline_rows(
        actual_rows,
        zone_key=zone_key,
        vehicle_class=vehicle_class,
        interval_s=interval_s,
        tariff_doc=tariff_doc,
        max_series_points=max_series,
    )
    pred_rev = _revenue_from_timeline_rows(
        pred_rows,
        zone_key=zone_key,
        vehicle_class=vehicle_class,
        interval_s=interval_s,
        tariff_doc=tariff_doc,
        max_series_points=0,
    )

    pred_daily = float(pred_rev["daily_avg_revenue_cny"])
    act_daily = float(actual_rev["daily_avg_revenue_cny"])
    delta = pred_daily - act_daily

    out: Dict[str, Any] = {
        "ok": True,
        "prediction_run_dir": str(session.prediction_run_dir),
        "actual": actual_rev,
        "predicted": pred_rev,
        "daily_avg_delta_cny": round(delta, 2),
    }

    if compare_all:
        by_zone_pred: Dict[str, Any] = {}
        for zk in _ALL_ZONES:
            pr = _revenue_from_timeline_rows(
                pred_rows,
                zone_key=zk,
                vehicle_class=vehicle_class,
                interval_s=interval_s,
                tariff_doc=tariff_doc,
                max_series_points=0,
            )
            by_zone_pred[zk] = {"daily_avg_revenue_cny": pr["daily_avg_revenue_cny"]}
        out["by_zone_predicted"] = by_zone_pred

    return out


def estimate_prediction_revenue(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    args = dict(arguments)
    args["include_prediction"] = True
    full = estimate_clip_revenue(session, args)
    if not full.get("ok"):
        return full
    pred = full.get("prediction")
    if not pred or not pred.get("ok"):
        return {
            "ok": False,
            "error": (pred or {}).get("error", "No prediction revenue available."),
            "clip": full.get("clip"),
        }
    return {
        "ok": True,
        "clip": full.get("clip"),
        "zone_key": full.get("zone_key"),
        "zone_name_zh": full.get("zone_name_zh"),
        "vehicle_class": full.get("vehicle_class"),
        "prediction": pred,
        "by_zone": full.get("by_zone"),
    }


def suggest_tariff_improvements(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    rev = estimate_clip_revenue(session, {**arguments, "include_prediction": True, "max_series_points": 0})
    if not rev.get("ok"):
        return rev

    try:
        tariff_doc = load_tariff_doc(session.repo_root)
    except OSError as e:
        return {"ok": False, "error": str(e)}

    zone_key = str(rev.get("zone_key"))
    hist = rev.get("historical") or {}
    day_share = float(hist.get("day_revenue_share_pct") or 0)
    daily = float(hist.get("daily_avg_revenue_cny") or 0)
    pred_blk = rev.get("prediction") or {}
    delta = pred_blk.get("daily_avg_delta_cny") if pred_blk.get("ok") else None

    bullets: List[str] = []
    name = _zone_label(tariff_doc, zone_key)
    src = (tariff_doc.get("source") or {}).get("url", "")

    bullets.append(
        f"当前按【{name}】({zone_key}) 路侧占道标准估算，日均收入约 {daily:.2f} 元（占用代理，非真实进出场计费）。"
    )

    if day_share >= 85:
        bullets.append(
            "白天收入占比很高：可评估高峰周转与首小时后单价（3.75/2.25/0.75 元/15分钟档）对收入的边际影响；"
            "政策上特定路段调整须区政府批准并公示（见 tariff policy_hooks）。"
        )
    elif day_share <= 40:
        bullets.append(
            "夜间收入占比较高：关注各区「夜间道路停车占道费」动态调整规则，原则上不高于同类白天标准。"
        )

    by_zone = rev.get("by_zone")
    if by_zone:
        d1 = float((by_zone.get("class_1") or {}).get("daily_avg_revenue_cny") or 0)
        d3 = float((by_zone.get("class_3") or {}).get("daily_avg_revenue_cny") or 0)
        if d3 > 0:
            ratio = d1 / d3
            bullets.append(
                f"同占用下，一类日均约为三类的 {ratio:.2f} 倍（{d1:.0f} vs {d3:.0f} 元/日），区位认定直接影响收入量级。"
            )

    if delta is not None:
        if abs(delta) < daily * 0.02:
            bullets.append("预测日均收入与实测接近：调价讨论前建议先稳定占用预测精度。")
        elif delta > 0:
            bullets.append(
                f"模型预测日均收入高于实测约 {delta:.2f} 元：避免仅凭预测高估制定涨价；可先校准 vehicle_count 基线。"
            )
        else:
            bullets.append(
                f"模型预测日均收入低于实测约 {abs(delta):.2f} 元：若计划增收，需结合真实周转而非仅提高标价。"
            )

    if zone_key == "class_3":
        bullets.append("三类区日费率较低：若场地实际位于五环内，应核实是否可适用二类/一类认定。")
    elif zone_key == "class_1":
        bullets.append("一类区日费率最高：可对比居住停车认证价（不高于现行夜间标准）以平衡居民与商业需求。")

    hooks = tariff_doc.get("policy_hooks_for_ai") or {}
    return {
        "ok": True,
        "zone_key": zone_key,
        "zone_name_zh": name,
        "suggestions": bullets,
        "policy_hooks": hooks,
        "source_url": src,
        "based_on": {
            "daily_avg_revenue_cny": daily,
            "day_revenue_share_pct": day_share,
            "prediction_daily_delta_cny": delta,
        },
    }
