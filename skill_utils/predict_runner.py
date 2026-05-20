"""
Ensure test_predictions_llm.json exists by running predict.py.
Weights: prefer model_pt/*.pt via --checkpoint; else use run_dir/best_model.pt.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from agent_utils.session import AgentSession
from utils.engine import build_model, select_device
from utils.forecasting import build_parking_operation_forecast_llm_document, save_forecast_json
from utils.ts_dataset import fit_scalers_on_train

_PRED = "test_predictions_llm.json"
_FORECAST = "parking_operation_forecast_llm.json"
_CKPT_NAME = "best_model.pt"


def _resolve_checkpoint(session: AgentSession, run_dir: Path) -> Optional[Path]:
    src_mp = _pick_checkpoint(session.model_pt_dir)
    if src_mp is not None:
        return src_mp
    run_ckpt = run_dir / _CKPT_NAME
    return run_ckpt if run_ckpt.is_file() else None


def _forecast_doc_usable(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if not doc.get("ok"):
        return False
    near = doc.get("near_term_7d") or {}
    return len(near.get("points") or []) > 0


def ensure_parking_operation_forecast_llm(session: AgentSession) -> Dict[str, Any]:
    """
    Ensure parking_operation_forecast_llm.json exists with ok=true and 7d/3m points.
    Builds in-process from checkpoint (no full predict.py) when missing or stale.
    """
    run_dir = session.prediction_run_dir
    if run_dir is None:
        return {"ok": False, "error": "prediction_run_dir not set"}
    run_dir = run_dir.resolve()
    fpath = run_dir / _FORECAST
    if _forecast_doc_usable(fpath):
        return {"ok": True, "skipped": True, "path": str(fpath)}

    ckpt = _resolve_checkpoint(session, run_dir)
    if ckpt is None:
        return {
            "ok": False,
            "error": (
                f"No checkpoint for operational forecast: add .pt under {session.model_pt_dir} "
                f"or {_CKPT_NAME} in {run_dir}"
            ),
        }

    try:
        try:
            blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(ckpt, map_location="cpu")
        cfg = blob.get("config")
        if not isinstance(cfg, dict):
            return {"ok": False, "error": "checkpoint missing config dict"}
        state = blob.get("model")
        if not isinstance(state, dict):
            return {"ok": False, "error": "checkpoint missing model state_dict"}

        data_cfg = cfg["data"]
        feat_cfg = cfg["features"]
        win_cfg = cfg["window"]
        horizon = int(win_cfg["horizon"])
        if horizon != 1:
            return {
                "ok": False,
                "error": f"operational forecast requires horizon=1 in config; got {horizon}",
            }

        dataset_root = Path(data_cfg["dataset_root"]).resolve()
        time_scaler, count_scaler = fit_scalers_on_train(
            dataset_root,
            str(data_cfg["time_column"]),
            str(data_cfg["target_column"]),
        )
        n_features = int(bool(feat_cfg["use_time"])) + int(bool(feat_cfg["use_count_in_window"]))
        model = build_model(cfg, n_features, horizon)
        model.load_state_dict(state)
        device = select_device(False)
        model = model.to(device)
        model.eval()

        test_metrics: Optional[Dict[str, Any]] = None
        tm_path = run_dir / "test_metrics.json"
        if tm_path.is_file():
            with open(tm_path, encoding="utf-8") as f:
                test_metrics = json.load(f)

        op_doc = build_parking_operation_forecast_llm_document(
            run_dir=run_dir,
            dataset_root=dataset_root,
            cfg=cfg,
            model=model,
            device=device,
            time_scaler=time_scaler,
            count_scaler=count_scaler,
            test_metrics=test_metrics,
            seed_clip=None,
        )
        save_forecast_json(op_doc, fpath)
        if not op_doc.get("ok"):
            return {
                "ok": False,
                "error": str(op_doc.get("error") or "forecast document ok=false"),
                "path": str(fpath),
            }
        if not _forecast_doc_usable(fpath):
            return {"ok": False, "error": "forecast file written but has no near_term points", "path": str(fpath)}
        return {"ok": True, "skipped": False, "path": str(fpath), "checkpoint": str(ckpt)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"operational forecast build failed: {e}"}


def _pick_checkpoint(model_pt_dir: Path) -> Optional[Path]:
    if not model_pt_dir.is_dir():
        return None
    preferred = model_pt_dir / _CKPT_NAME
    if preferred.is_file():
        return preferred
    pts: List[Path] = sorted(model_pt_dir.glob("*.pt"))
    return pts[0] if pts else None


def ensure_test_predictions_llm(session: AgentSession) -> Dict[str, Any]:
    """
    If session.prediction_run_dir set but test_predictions_llm.json missing:
    run predict.py --no-render-dlp, loading weights from model_pt/ when available.
    """
    run_dir = session.prediction_run_dir
    if run_dir is None:
        return {"ok": False, "error": "prediction_run_dir not set"}
    run_dir = run_dir.resolve()
    pred = run_dir / _PRED
    if pred.is_file():
        return {"ok": True, "skipped": True, "path": str(pred)}

    repo = session.repo_root.resolve()
    predict_py = repo / "predict.py"
    if not predict_py.is_file():
        return {"ok": False, "error": f"predict.py not found at {predict_py}"}

    ckpt = _resolve_checkpoint(session, run_dir)
    extra: List[str] = []
    if ckpt is not None and ckpt != (run_dir / _CKPT_NAME):
        extra = ["--checkpoint", str(ckpt.resolve())]
    elif ckpt is None:
        return {
            "ok": False,
            "error": (
                f"No checkpoint: add {_CKPT_NAME} or any .pt under {session.model_pt_dir}, "
                f"or place {_CKPT_NAME} in {run_dir}"
            ),
        }

    run_dir.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("PARKING_AGENT_PYTHON") or sys.executable
    cmd = [py, str(predict_py), "--run-dir", str(run_dir), "--no-render-dlp", *extra]
    proc = subprocess.run(
        cmd,
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": "predict.py failed",
            "returncode": proc.returncode,
            "stderr_tail": (proc.stderr or "")[-4000:],
            "stdout_tail": (proc.stdout or "")[-2000:],
        }
    if not pred.is_file():
        return {
            "ok": False,
            "error": f"predict.py exited 0 but {_PRED} still missing under {run_dir}",
            "stdout_tail": (proc.stdout or "")[-2000:],
        }
    fc = ensure_parking_operation_forecast_llm(session)
    out: Dict[str, Any] = {
        "ok": True,
        "skipped": False,
        "ran_command": cmd,
        "path": str(pred),
    }
    if not fc.get("ok"):
        out["forecast_warning"] = fc.get("error")
    else:
        out["forecast_path"] = fc.get("path")
    return out
