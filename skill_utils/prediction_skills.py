from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_utils.session import AgentSession

from skill_utils.prediction_paths import resolve_attach_run_dir
from skill_utils.predict_runner import ensure_parking_operation_forecast_llm, ensure_test_predictions_llm
from utils.forecasting import subsample_points_uniform

_PRED_FILE = "test_predictions_llm.json"
_FORECAST_FILE = "parking_operation_forecast_llm.json"


def attach_prediction_run(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    raw = str(arguments.get("run_dir", "")).strip()
    run_dir = resolve_attach_run_dir(session.repo_root, raw)
    session.prediction_run_dir = run_dir
    pred_path = run_dir / _PRED_FILE
    if not pred_path.is_file():
        ens = ensure_test_predictions_llm(session)
        if not ens.get("ok"):
            return {**ens, "prediction_run_dir": str(run_dir)}
    if not pred_path.is_file():
        return {
            "ok": False,
            "error": f"No {_PRED_FILE} under {run_dir} after predict",
            "prediction_run_dir": str(run_dir),
        }
    with open(pred_path, encoding="utf-8") as f:
        doc = json.load(f)
    meta = doc.get("meta") or {}
    fc = ensure_parking_operation_forecast_llm(session)
    out: Dict[str, Any] = {
        "ok": True,
        "prediction_run_dir": str(run_dir),
        "model_name": meta.get("model_name"),
        "window": meta.get("window"),
        "horizon": meta.get("horizon"),
        "metrics": meta.get("metrics"),
        "n_samples_total": len(doc.get("samples") or []),
        "operational_forecast": fc,
    }
    if not fc.get("ok"):
        out["forecast_warning"] = fc.get("error")
    return out


def _load_predictions_doc(session: AgentSession) -> Optional[Dict[str, Any]]:
    if session.prediction_run_dir is None:
        return None
    p = session.prediction_run_dir / _PRED_FILE
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _ensure_predictions_and_load(session: AgentSession) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Returns (doc, error_dict). error_dict set if failed."""
    doc = _load_predictions_doc(session)
    if doc is not None:
        return doc, None
    if session.prediction_run_dir is None:
        return None, {"ok": False, "error": "No prediction run attached; call attach_prediction_run first."}
    ens = ensure_test_predictions_llm(session)
    if not ens.get("ok"):
        return None, {**ens, "ok": False}
    doc = _load_predictions_doc(session)
    if doc is None:
        return None, {"ok": False, "error": f"Still missing {_PRED_FILE} after ensure step."}
    return doc, None


def get_test_predictions_for_clip(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    doc, err = _ensure_predictions_and_load(session)
    if err:
        return err

    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "No clip; pass clip or select_parking_lot first."}
    clip = str(clip).strip()

    max_samples = int(arguments.get("max_samples", 20))
    max_samples = max(1, min(max_samples, 200))

    samples: List[Dict[str, Any]] = [s for s in (doc.get("samples") or []) if s.get("clip") == clip]
    meta = doc.get("meta") or {}
    out_samples = samples[:max_samples]

    return {
        "ok": True,
        "clip": clip,
        "prediction_source": str(session.prediction_run_dir / _PRED_FILE),
        "meta": {
            "model_name": meta.get("model_name"),
            "window": meta.get("window"),
            "horizon": meta.get("horizon"),
            "metrics": meta.get("metrics"),
        },
        "n_matched_windows": len(samples),
        "n_returned": len(out_samples),
        "samples": out_samples,
    }


def summarize_prediction_errors_for_clip(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    doc, err = _ensure_predictions_and_load(session)
    if err:
        return err

    clip = arguments.get("clip") or session.selected_clip
    if not clip:
        return {"ok": False, "error": "No clip; pass clip or select_parking_lot first."}
    clip = str(clip).strip()

    abs_errs: List[float] = []
    errs: List[float] = []
    for s in doc.get("samples") or []:
        if s.get("clip") != clip:
            continue
        for step in s.get("forecast_horizon") or []:
            abs_errs.append(float(step.get("abs_error", 0.0)))
            errs.append(float(step.get("error", 0.0)))

    if not abs_errs:
        return {
            "ok": True,
            "clip": clip,
            "note": "No prediction windows for this clip in the attached run.",
            "n_forecast_steps": 0,
        }

    abs_errs.sort()
    errs.sort()

    def _pct(p: float) -> float:
        i = int(round((len(abs_errs) - 1) * p))
        return abs_errs[max(0, min(i, len(abs_errs) - 1))]

    mean_ae = sum(abs_errs) / len(abs_errs)
    bias = sum(errs) / len(errs)
    return {
        "ok": True,
        "clip": clip,
        "n_forecast_steps": len(abs_errs),
        "mean_abs_error": round(mean_ae, 6),
        "median_abs_error": round(_pct(0.5), 6),
        "p90_abs_error": round(_pct(0.9), 6),
        "max_abs_error": round(max(abs_errs), 6),
        "mean_signed_error_pred_minus_actual": round(bias, 6),
    }


def get_parking_operation_forecast(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load parking_operation_forecast_llm.json from the attached prediction run (7d + 3m autoregressive series).
    """
    doc, err = _ensure_predictions_and_load(session)
    if err:
        return err

    fc = ensure_parking_operation_forecast_llm(session)
    fpath = session.prediction_run_dir / _FORECAST_FILE  # type: ignore[union-attr]
    if not fc.get("ok") or not fpath.is_file():
        return {
            "ok": True,
            "forecast_ok": False,
            "error": fc.get("error")
            or (
                f"No {_FORECAST_FILE} in this run; attach_prediction_run or predict.py (horizon=1) "
                "is required to build 7d/3m operational forecast."
            ),
            "prediction_run_dir": str(session.prediction_run_dir),
            "operational_forecast": fc,
        }
    with open(fpath, encoding="utf-8") as f:
        full = json.load(f)

    section = str(arguments.get("section", "summary")).strip().lower()
    max_points = int(arguments.get("max_points", 120))
    max_points = max(8, min(max_points, 2000))

    if not full.get("ok"):
        return {"ok": True, "forecast_ok": False, "error": full.get("error"), "meta": full.get("meta"), "source": str(fpath)}

    def _pack_block(key: str) -> Dict[str, Any]:
        blk = full.get(key) or {}
        pts = list(blk.get("points") or [])
        sub = subsample_points_uniform(pts, max_points)
        return {
            "duration_seconds": blk.get("duration_seconds"),
            "stride_seconds": blk.get("stride_seconds"),
            "n_points_total": blk.get("n_points"),
            "n_points_returned": len(sub),
            "points": sub,
        }

    meta = full.get("meta") or {}
    base = {"ok": True, "forecast_ok": True, "source": str(fpath), "meta": meta}

    if section in ("summary", "meta", ""):
        return {
            **base,
            "section": "summary",
            "near_term_7d": {k: v for k, v in (full.get("near_term_7d") or {}).items() if k != "points"},
            "long_term_3m": {k: v for k, v in (full.get("long_term_3m") or {}).items() if k != "points"},
        }
    if section in ("near", "near_term", "near_term_7d", "7d"):
        return {**base, "section": "near_term_7d", "near_term_7d": _pack_block("near_term_7d")}
    if section in ("far", "long", "long_term", "long_term_3m", "3m", "90d"):
        return {**base, "section": "long_term_3m", "long_term_3m": _pack_block("long_term_3m")}
    if section in ("both", "all", "full"):
        return {
            **base,
            "section": "both",
            "near_term_7d": _pack_block("near_term_7d"),
            "long_term_3m": _pack_block("long_term_3m"),
        }
    return {
        "ok": False,
        "error": f"Unknown section={section!r}; use summary | near_term_7d | long_term_3m | both",
    }


def suggest_follow_up_actions(session: AgentSession, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based suggestions; only uses tool-computed stats (no extra LLM)."""
    summary = summarize_prediction_errors_for_clip(session, arguments)
    if not summary.get("ok"):
        return summary
    if summary.get("n_forecast_steps") == 0:
        return {
            "ok": True,
            "suggestions": [
                "Attach a prediction run that includes this clip, or pick another clip listed in get_test_predictions_for_clip.",
            ],
            "based_on": summary,
        }

    mean_ae = float(summary["mean_abs_error"])
    bias = float(summary["mean_signed_error_pred_minus_actual"])
    p90 = float(summary["p90_abs_error"])
    bullets: List[str] = []

    if mean_ae <= 1.0:
        bullets.append(f"Mean absolute error is low ({mean_ae}); counts are well aligned for sanity checks.")
    elif mean_ae <= 5.0:
        bullets.append(f"Mean absolute error is moderate ({mean_ae}); inspect a few high-error windows in get_test_predictions_for_clip.")
    else:
        bullets.append(f"Mean absolute error is high ({mean_ae}); verify static obstacle vehicle_count baseline and clip alignment.")

    if abs(bias) > 2.0:
        if bias > 0:
            bullets.append(f"Positive bias ({bias}): model tends to over-predict; check rounding postprocess and scaler fit on train split.")
        else:
            bullets.append(f"Negative bias ({bias}): model tends to under-predict; consider capacity/label drift across clips.")

    if p90 > mean_ae * 2 and mean_ae > 0:
        bullets.append(f"Heavy tail (p90={p90} vs mean={mean_ae}); a subset of timestamps drives error — query_clip_timeseries around those wall_datetimes.")

    bullets.append("Re-run predict.py after config or window changes; compare metrics.meta across runs.")

    return {"ok": True, "suggestions": bullets, "based_on": summary}
