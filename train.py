"""
Train LSTM or Transformer on sliding-window samples (per-DJI clips only).
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.config_loader import load_config, save_config
from utils.engine import build_model, evaluate, select_device, set_seed, train_loop
from utils.ts_dataset import (
    ClipSlidingWindowDataset,
    diagnose_window_build,
    fit_scalers_on_train,
)
from utils.viz import plot_loss_curves, plot_predictions
from utils.dlp_render import render_random_test_dlp_frames
from utils.postprocess import integerize_predictions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--epochs", type=int, default=None, help="Override train.epochs")
    ap.add_argument("--quiet", action="store_true", help="Less console output during epochs")
    ap.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Override data.dataset_root (use when dataset/ is not under cwd)",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)

    root = Path(cfg["result"]["root"])
    run_dir = root / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    shutil.copy(args.config, run_dir / "config_used.yaml")
    save_config(cfg, run_dir / "config_resolved.yaml")
    print(f"[train] run_dir={run_dir}", flush=True)
    print(f"[train] config={args.config.resolve()}", flush=True)

    set_seed(int(cfg["train"]["seed"]))
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    win_cfg = cfg["window"]
    dataset_root = (
        args.dataset_root.resolve()
        if args.dataset_root is not None
        else Path(data_cfg["dataset_root"]).resolve()
    )
    print(f"[train] cwd={Path.cwd().resolve()}", flush=True)

    time_scaler, count_scaler = fit_scalers_on_train(
        dataset_root,
        str(data_cfg["time_column"]),
        str(data_cfg["target_column"]),
    )

    train_ds = ClipSlidingWindowDataset(
        dataset_root,
        "train",
        str(data_cfg["time_column"]),
        str(data_cfg["target_column"]),
        int(win_cfg["size"]),
        int(win_cfg["horizon"]),
        bool(feat_cfg["use_time"]),
        bool(feat_cfg["use_count_in_window"]),
        time_scaler,
        count_scaler,
    )
    val_ds = ClipSlidingWindowDataset(
        dataset_root,
        "val",
        str(data_cfg["time_column"]),
        str(data_cfg["target_column"]),
        int(win_cfg["size"]),
        int(win_cfg["horizon"]),
        bool(feat_cfg["use_time"]),
        bool(feat_cfg["use_count_in_window"]),
        time_scaler,
        count_scaler,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        w, h = int(win_cfg["size"]), int(win_cfg["horizon"])
        msg = ["Train or val sliding-window dataset is empty."]
        if len(train_ds) == 0:
            msg.append("--- train split diagnosis ---")
            msg.append(
                diagnose_window_build(
                    dataset_root,
                    "train",
                    str(data_cfg["time_column"]),
                    str(data_cfg["target_column"]),
                    w,
                    h,
                )
            )
        if len(val_ds) == 0:
            msg.append("--- val split diagnosis ---")
            msg.append(
                diagnose_window_build(
                    dataset_root,
                    "val",
                    str(data_cfg["time_column"]),
                    str(data_cfg["target_column"]),
                    w,
                    h,
                )
            )
        raise SystemExit("\n".join(msg))

    print(
        f"[train] dataset_root={dataset_root}  "
        f"n_train_windows={len(train_ds)}  n_val_windows={len(val_ds)}",
        flush=True,
    )

    nw = int(cfg["train"]["num_workers"])
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
    )

    n_features = train_ds.n_features
    horizon = int(win_cfg["horizon"])
    model = build_model(cfg, n_features, horizon)
    print(
        f"[train] model={cfg['model']['name']}  n_features={n_features}  "
        f"window={int(win_cfg['size'])}  horizon={horizon}",
        flush=True,
    )

    out = train_loop(
        cfg,
        model,
        train_loader,
        val_loader,
        run_dir,
        verbose=not args.quiet,
    )
    print(
        f"[train] best_val_loss={out['metrics']['best_val_loss']:.6f}  "
        f"epochs_ran={out['metrics']['epochs_ran']}  "
        f"early_stopped={out['metrics']['early_stopped']}",
        flush=True,
    )

    plot_loss_curves(
        out["history_train"],
        out["history_val"],
        run_dir / "training_loss.png",
        title=f"{cfg['model']['name']}: training / validation loss",
    )
    print(f"[train] saved {run_dir / 'training_loss.png'}", flush=True)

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
        print("[train] test split empty; skip test_predictions.png", flush=True)
    else:
        test_loader = DataLoader(
            test_ds,
            batch_size=int(cfg["train"]["batch_size"]),
            shuffle=False,
            num_workers=nw,
            pin_memory=torch.cuda.is_available(),
        )
        device = select_device(False)
        model = model.to(device)
        criterion = nn.SmoothL1Loss(beta=1.0)
        test_loss, y_pred, y_true = evaluate(model, test_loader, criterion, device)
        r_cfg = cfg.get("result", {})
        if bool(r_cfg.get("round_predictions", True)):
            y_pred_pp = integerize_predictions(
                y_pred,
                mode=str(r_cfg.get("round_mode", "round")),
                clip_min=float(r_cfg.get("clip_min", 0)),
            )
        else:
            y_pred_pp = y_pred
        y_p = y_pred_pp.ravel()
        y_t = y_true.ravel()
        mae = float(np.mean(np.abs(y_p - y_t)))
        rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))
        test_metrics = {
            "test_smooth_l1": test_loss,
            "test_mae": mae,
            "test_rmse": rmse,
            "n_test": int(y_t.size),
        }
        with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)
        np.savez_compressed(run_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred, y_pred_int=y_pred_pp)
        pred_path = run_dir / "test_predictions.png"
        plot_predictions(
            y_true,
            y_pred_pp,
            pred_path,
            title=f"{cfg['model']['name']} on test (MAE={mae:.3f}, RMSE={rmse:.3f})",
        )
        print(
            f"[train] test  loss={test_loss:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f}  "
            f"n_test={len(test_ds)}",
            flush=True,
        )
        print(f"[train] saved {pred_path}", flush=True)

        # Random 20 frames (test) rendered with dlp/visualizer.py logic
        raw_root = Path(cfg["data"].get("raw_data_root", "data")).resolve()
        seed = int(cfg["train"].get("seed", 42))
        out_root = render_random_test_dlp_frames(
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
            n_samples=20,
            seed=seed,
        )
        print(f"[train] rendered random 20 DLP frames under {out_root}", flush=True)

    with open(run_dir / "run_info.txt", "w", encoding="utf-8") as f:
        f.write(f"run_dir={run_dir}\n")
        f.write(f"n_train_windows={len(train_ds)}\n")
        f.write(f"n_val_windows={len(val_ds)}\n")
        f.write(f"n_features={n_features}\n")
        f.write(
            "Note: windows are built inside each DJI clip only; "
            f"clips are separated by ~{data_cfg.get('gap_between_clips_minutes', 10)} min in real data.\n"
        )


if __name__ == "__main__":
    main()
