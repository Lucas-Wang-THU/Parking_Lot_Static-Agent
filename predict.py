"""
Load a trained checkpoint and evaluate on the test split; save metrics and figures under the run folder.
Also writes test_predictions_llm.json for LLM-facing consumption (aligned windows + forecasts).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.engine import build_model, evaluate, select_device
from utils.ts_dataset import ClipSlidingWindowDataset, discover_clip_stems, fit_scalers_on_train
from utils.viz import plot_predictions
from utils.dlp_render import render_test_dlp_frames
from utils.postprocess import integerize_predictions
from utils.forecasting import build_parking_operation_forecast_llm_document, save_forecast_json


def _safe_float(row: Dict[str, str], key: str) -> Optional[float]:
    v = row.get(key)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def collect_test_window_manifest(
    dataset_root: Path,
    split: str,
    time_col: str,
    target_col: str,
    window: int,
    horizon: int,
) -> List[Dict[str, Any]]:
    """
    Walk clips in the same order as ClipSlidingWindowDataset and emit one record per test window.
    Must match dataset row order so it aligns with evaluate() outputs.
    """
    out: List[Dict[str, Any]] = []
    for stem in discover_clip_stems(dataset_root):
        path = dataset_root / stem / f"{split}.csv"
        if not path.is_file():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) < window + horizon:
            continue
        n = len(rows) - window - horizon + 1
        for i in range(n):
            end_ctx = rows[i + window - 1]
            tgt_rows = [rows[i + window + h] for h in range(horizon)]
            out.append(
                {
                    "clip": stem,
                    "window_index_in_clip": i,
                    "context_end": {
                        "relative_time_s": float(end_ctx[time_col]),
                        "wall_datetime": end_ctx.get("wall_datetime") or "",
                        "sample_grid_s": _safe_float(end_ctx, "sample_grid_s"),
                    },
                    "forecast_steps": [
                        {
                            "horizon_step": h,
                            "relative_time_s": float(tr[time_col]),
                            "wall_datetime": tr.get("wall_datetime") or "",
                            "sample_grid_s": _safe_float(tr, "sample_grid_s"),
                            "vehicle_count_actual": float(tr[target_col]),
                        }
                        for h, tr in enumerate(tgt_rows)
                    ],
                }
            )
    return out


def build_test_predictions_llm_document(
    *,
    run_dir: Path,
    dataset_root: Path,
    cfg: Dict[str, Any],
    data_cfg: Dict[str, Any],
    win_cfg: Dict[str, Any],
    feat_cfg: Dict[str, Any],
    r_cfg: Dict[str, Any],
    test_metrics: Dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_pp: np.ndarray,
) -> Dict[str, Any]:
    time_col = str(data_cfg["time_column"])
    target_col = str(data_cfg["target_column"])
    window = int(win_cfg["size"])
    horizon = int(win_cfg["horizon"])
    manifest = collect_test_window_manifest(
        dataset_root, "test", time_col, target_col, window, horizon
    )
    if len(manifest) != int(y_true.shape[0]):
        raise RuntimeError(
            f"LLM manifest length {len(manifest)} != predictions {y_true.shape[0]} "
            "(dataset/test CSVs changed since dataloader was built?)"
        )
    if y_true.shape[1] != horizon or y_pred.shape[1] != horizon:
        raise RuntimeError("y_true/y_pred horizon mismatch vs config window.horizon")

    total_slots_raw = r_cfg.get("llm_total_slots")
    total_slots_i: Optional[int] = None
    if total_slots_raw is not None:
        try:
            ts = int(float(total_slots_raw))
            if ts > 0:
                total_slots_i = ts
        except (TypeError, ValueError):
            total_slots_i = None

    samples: List[Dict[str, Any]] = []
    for idx, base in enumerate(manifest):
        steps_out: List[Dict[str, Any]] = []
        for step in base["forecast_steps"]:
            h = int(step["horizon_step"])
            act = float(step["vehicle_count_actual"])
            pr = float(y_pred[idx, h])
            ppi = float(y_pred_pp[idx, h])
            row: Dict[str, Any] = {
                "horizon_step": h,
                "relative_time_s": step["relative_time_s"],
                "wall_datetime": step["wall_datetime"],
                "sample_grid_s": step["sample_grid_s"],
                "vehicle_count_actual": act,
                "vehicle_count_pred_raw": pr,
                "vehicle_count_pred": ppi,
                "error": float(ppi - act),
                "abs_error": float(abs(ppi - act)),
            }
            if total_slots_i is not None and total_slots_i > 0:
                row["occupancy_rate_actual"] = act / float(total_slots_i)
                row["occupancy_rate_pred"] = ppi / float(total_slots_i)
            steps_out.append(row)
        samples.append(
            {
                "sample_index": idx,
                "clip": base["clip"],
                "window_index_in_clip": base["window_index_in_clip"],
                "context_end": base["context_end"],
                "forecast_horizon": steps_out,
            }
        )

    return {
        "schema_version": "1.0",
        "kind": "forecast_test_windows",
        "meta": {
            "run_dir": str(run_dir),
            "dataset_root": str(dataset_root),
            "model_name": str(cfg["model"]["name"]),
            "window": window,
            "horizon": horizon,
            "time_column": time_col,
            "target_column": target_col,
            "features": {
                "use_time": bool(feat_cfg["use_time"]),
                "use_count_in_window": bool(feat_cfg["use_count_in_window"]),
            },
            "postprocess": {
                "round_predictions": bool(r_cfg.get("round_predictions", True)),
                "round_mode": str(r_cfg.get("round_mode", "round")),
                "clip_min": float(r_cfg.get("clip_min", 0)),
            },
            "metrics": test_metrics,
            "llm_total_slots": total_slots_i,
            "note": "Each sample is one sliding window on test.csv; forecast_horizon steps align with y at indices i+window .. i+window+horizon-1.",
        },
        "samples": samples,
    }


def write_test_predictions_llm_json(path: Path, doc: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True, help="e.g. result/20260419_153012")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional: load weights from this .pt file instead of run_dir/best_model.pt",
    )
    ap.add_argument("--config", type=Path, default=None, help="Override config (default: load from checkpoint)")
    ap.add_argument("--no-render-dlp", action="store_true", help="Skip DLP parking-lot frame rendering")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    print(f"[predict] run_dir={run_dir}", flush=True)
    ckpt_path = args.checkpoint.resolve() if args.checkpoint is not None else (run_dir / "best_model.pt")
    if not ckpt_path.is_file():
        raise SystemExit(f"Missing checkpoint: {ckpt_path}")
    if args.checkpoint is not None:
        print(f"[predict] loading weights from --checkpoint={ckpt_path}", flush=True)

    try:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(ckpt_path, map_location="cpu")
    cfg = blob.get("config")
    if args.config is not None:
        from utils.config_loader import load_config

        cfg = load_config(args.config)
    if not isinstance(cfg, dict):
        raise SystemExit("Checkpoint has no config dict")

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    win_cfg = cfg["window"]
    dataset_root = Path(data_cfg["dataset_root"]).resolve()
    print(
        f"[predict] model={cfg['model']['name']}  window={int(win_cfg['size'])}  horizon={int(win_cfg['horizon'])}",
        flush=True,
    )
    print(f"[predict] dataset_root={dataset_root}", flush=True)

    time_scaler, count_scaler = fit_scalers_on_train(
        dataset_root,
        str(data_cfg["time_column"]),
        str(data_cfg["target_column"]),
    )

    test_ds = ClipSlidingWindowDataset(
        dataset_root,
        "test",
        str(data_cfg["time_column"]),
        str(data_cfg["target_column"]),
        int(win_cfg["size"]),
        int(win_cfg["horizon"]),
        bool(feat_cfg["use_time"]),
        bool(feat_cfg["use_count_in_window"]),
        time_scaler,
        count_scaler,
    )
    if len(test_ds) == 0:
        raise SystemExit("Test dataset is empty.")
    print(f"[predict] n_test_windows={len(test_ds)}  n_features={test_ds.n_features}", flush=True)

    nw = int(cfg["train"]["num_workers"])
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=nw,
    )

    n_features = test_ds.n_features
    horizon = int(win_cfg["horizon"])
    model = build_model(cfg, n_features, horizon)
    state = blob.get("model")
    if state is None:
        raise SystemExit("Checkpoint missing 'model' state_dict")
    model.load_state_dict(state)

    device = select_device(False)
    model = model.to(device)
    print(f"[predict] device={device}", flush=True)
    criterion = torch.nn.SmoothL1Loss(beta=1.0)
    test_loss, y_pred, y_true = evaluate(model, test_loader, criterion, device)

    # Post-process: integer vehicle counts
    r_cfg = cfg.get("result", {})
    if bool(r_cfg.get("round_predictions", True)):
        y_pred_pp = integerize_predictions(
            y_pred,
            mode=str(r_cfg.get("round_mode", "round")),
            clip_min=float(r_cfg.get("clip_min", 0)),
        )
        print(
            f"[predict] postprocess=integerize(mode={r_cfg.get('round_mode','round')}, clip_min={r_cfg.get('clip_min',0)})",
            flush=True,
        )
    else:
        y_pred_pp = y_pred

    y_p = y_pred_pp.ravel()
    y_t = y_true.ravel()
    mae = float(np.mean(np.abs(y_p - y_t)))
    rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))

    test_metrics = {"test_smooth_l1": test_loss, "test_mae": mae, "test_rmse": rmse, "n_test": int(y_t.size)}
    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    llm_doc = build_test_predictions_llm_document(
        run_dir=run_dir,
        dataset_root=dataset_root,
        cfg=cfg,
        data_cfg=data_cfg,
        win_cfg=win_cfg,
        feat_cfg=feat_cfg,
        r_cfg=r_cfg,
        test_metrics=test_metrics,
        y_true=y_true,
        y_pred=y_pred,
        y_pred_pp=y_pred_pp,
    )
    llm_path = run_dir / "test_predictions_llm.json"
    write_test_predictions_llm_json(llm_path, llm_doc)
    print(f"[predict] saved {llm_path}", flush=True)

    try:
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
        op_path = run_dir / "parking_operation_forecast_llm.json"
        save_forecast_json(op_doc, op_path)
        if op_doc.get("ok"):
            print(f"[predict] saved {op_path}", flush=True)
        else:
            print(f"[predict] wrote {op_path} (ok=false: {op_doc.get('error')})", flush=True)
    except Exception as e:  # noqa: BLE001 — do not fail predict on optional export
        print(f"[predict] parking_operation_forecast_llm skipped: {e}", flush=True)

    np.savez_compressed(run_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred, y_pred_int=y_pred_pp)
    print(
        f"[predict] test  loss={test_loss:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f}  n_test={int(y_t.size)}",
        flush=True,
    )

    plot_predictions(
        y_true,
        y_pred_pp,
        run_dir / "test_predictions.png",
        title=f"{cfg['model']['name']} on test (MAE={mae:.3f}, RMSE={rmse:.3f})",
    )
    print(f"[predict] saved {run_dir / 'test_predictions.png'}", flush=True)

    # Optional: render per-frame parking lot visualizations using dlp/visualizer.py logic
    render_cfg = cfg.get("result", {})
    # Backward-compatible default: if config doesn't contain render_dlp_frames, enable it by default.
    should_render = bool(render_cfg.get("render_dlp_frames", True))
    if should_render and not args.no_render_dlp:
        raw_root = Path(cfg["data"].get("raw_data_root", "data")).resolve()
        print(f"[predict] rendering DLP frames... raw_data_root={raw_root}", flush=True)
        out_root = render_test_dlp_frames(
            model=model,
            device=device,
            dataset_root=dataset_root,
            raw_data_root=raw_root,
            run_dir=run_dir,
            time_col=str(data_cfg["time_column"]),
            target_col=str(data_cfg["target_column"]),
            window=int(win_cfg["size"]),
            horizon=int(win_cfg["horizon"]),
            use_time=bool(feat_cfg["use_time"]),
            use_count=bool(feat_cfg["use_count_in_window"]),
            time_scaler=time_scaler,
            count_scaler=count_scaler,
            stride=int(render_cfg.get("render_stride", 1)),
            max_per_clip=render_cfg.get("render_max_per_clip", None),
        )
        print(f"[predict] rendered DLP frames under {out_root}", flush=True)


if __name__ == "__main__":
    main()
