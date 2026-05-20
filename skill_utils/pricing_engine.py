"""
Beijing road-side parking revenue proxy from vehicle_count time series and tariff JSON.
"""

from __future__ import annotations

import json
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_ZONE_KEYS = ("class_1", "class_2", "class_3")
VALID_VEHICLE_CLASSES = ("small", "large")

_TARIFF_REL = Path("data") / "tariffs" / "beijing_road_parking.json"

_DAY_START = time(7, 0)
_DAY_END = time(19, 0)


def tariff_path(repo_root: Path) -> Path:
    return (repo_root / _TARIFF_REL).resolve()


def load_tariff_doc(repo_root: Path) -> Dict[str, Any]:
    p = tariff_path(repo_root)
    if not p.is_file():
        raise FileNotFoundError(f"Tariff file missing: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def normalize_zone_key(raw: Optional[str], default: str = "class_1") -> str:
    z = (raw or default).strip()
    if z in VALID_ZONE_KEYS:
        return z
    aliases = {
        "1": "class_1",
        "2": "class_2",
        "3": "class_3",
        "一类": "class_1",
        "二类": "class_2",
        "三类": "class_3",
        "zone_1": "class_1",
        "zone_2": "class_2",
        "zone_3": "class_3",
    }
    if z in aliases:
        return aliases[z]
    raise ValueError(f"zone_key must be one of {VALID_ZONE_KEYS}, got {raw!r}")


def normalize_vehicle_class(raw: Optional[str], default: str = "small") -> str:
    v = (raw or default).strip().lower()
    if v in VALID_VEHICLE_CLASSES:
        return v
    if v in ("sv", "car"):
        return "small"
    if v in ("lv", "truck"):
        return "large"
    raise ValueError(f"vehicle_class must be one of {VALID_VEHICLE_CLASSES}, got {raw!r}")


def is_day_period(dt: datetime) -> bool:
    t = dt.time()
    return _DAY_START <= t < _DAY_END


def blended_hourly_rates(
    doc: Dict[str, Any],
    zone_key: str,
    vehicle_class: str,
) -> Tuple[float, float]:
    derived = doc.get("derived_for_algorithm") or {}
    if vehicle_class == "small":
        day_map = derived.get("small_blended_yuan_per_hour_day") or {}
        night_map = derived.get("small_yuan_per_hour_night") or {}
        r_day = float(day_map.get(zone_key, 0.0))
        r_night = float(night_map.get(zone_key, 0.0))
        return r_day, r_night

    day_map = derived.get("small_blended_yuan_per_hour_day") or {}
    r_day_small = float(day_map.get(zone_key, 0.0))
    mult = float(derived.get("large_day_multiplier", 2.0))
    r_night = float(derived.get("large_night_yuan_per_hour", 1.0))
    return r_day_small * mult, r_night


def parse_wall_datetime(s: str) -> Optional[datetime]:
    s = (s or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s.replace(" ", "T", 1))
    except ValueError:
        return None


def observed_calendar_days(first: Optional[datetime], last: Optional[datetime]) -> float:
    if first is None or last is None:
        return 1.0
    if last < first:
        first, last = last, first
    days = (last.date() - first.date()).days + 1
    return float(max(1, days))


def integrate_revenue(
    *,
    counts: List[float],
    datetimes: List[Optional[datetime]],
    zone_key: str,
    vehicle_class: str,
    interval_s: float,
    tariff_doc: Dict[str, Any],
) -> Dict[str, Any]:
    if len(counts) != len(datetimes):
        raise ValueError("counts and datetimes length mismatch")
    r_day, r_night = blended_hourly_rates(tariff_doc, zone_key, vehicle_class)
    dt_h = max(interval_s, 0.0) / 3600.0

    total = 0.0
    day_part = 0.0
    night_part = 0.0
    n = 0
    first_dt: Optional[datetime] = None
    last_dt: Optional[datetime] = None
    series: List[Dict[str, Any]] = []

    for cnt, dt in zip(counts, datetimes):
        v = max(0.0, float(cnt))
        if dt is None:
            continue
        if first_dt is None:
            first_dt = dt
        last_dt = dt
        day = is_day_period(dt)
        rate = r_day if day else r_night
        inc = v * rate * dt_h
        total += inc
        if day:
            day_part += inc
        else:
            night_part += inc
        n += 1
        series.append(
            {
                "wall_datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "vehicle_count": round(v, 4),
                "increment_cny": round(inc, 4),
                "period": "day" if day else "night",
            }
        )

    cal_days = observed_calendar_days(first_dt, last_dt)
    daily_avg = total / cal_days if cal_days > 0 else 0.0
    day_share = (day_part / total * 100.0) if total > 0 else 0.0

    return {
        "total_revenue_cny": round(total, 2),
        "daily_avg_revenue_cny": round(daily_avg, 2),
        "day_revenue_cny": round(day_part, 2),
        "night_revenue_cny": round(night_part, 2),
        "day_revenue_share_pct": round(day_share, 2),
        "n_points": n,
        "observed_calendar_days": cal_days,
        "rates_used": {
            "day_yuan_per_vehicle_hour": r_day,
            "night_yuan_per_vehicle_hour": r_night,
        },
        "series": series,
    }


def subsample_series(series: List[Dict[str, Any]], max_points: int) -> List[Dict[str, Any]]:
    if max_points <= 0 or len(series) <= max_points:
        return series
    step = max(1, len(series) // max_points)
    out = [series[i] for i in range(0, len(series), step)]
    if out[-1] is not series[-1]:
        out.append(series[-1])
    return out[:max_points]
