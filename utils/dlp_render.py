from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dlp.dataset import Dataset
from dlp.visualizer import Visualizer
from utils.scaler import StandardScaler1D
from utils.postprocess import integerize_predictions


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_windows_with_metadata(
    rows: List[Dict[str, str]],
    time_col: str,
    target_col: str,
    window: int,
    horizon: int,
    use_time: bool,
    use_count: bool,
    time_scaler: StandardScaler1D,
    count_scaler: StandardScaler1D,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[float]]:
    """
    Return:
      X: (N, window, F) normalized features
      y_true: (N,) ground truth vehicle_count for target step (original scale)
      frame_tokens: length N, token at the target step
      target_times: length N, time at the target step (seconds)
    """
    if len(rows) < window + horizon:
        return np.zeros((0, window, 1), dtype=np.float32), np.zeros((0,), dtype=np.float32), [], []

    times = np.array([float(r[time_col]) for r in rows], dtype=np.float64)
    counts = np.array([float(r[target_col]) for r in rows], dtype=np.float64)
    frame_tokens_all = [r.get("frame_token", "") for r in rows]

    n_feat = int(use_time) + int(use_count)
    if n_feat == 0:
        raise ValueError("At least one of features.use_time / features.use_count_in_window must be true")

    n = len(rows) - window - horizon + 1
    X = np.zeros((n, window, n_feat), dtype=np.float32)
    y_true = np.zeros((n,), dtype=np.float32)
    frame_tokens: List[str] = []
    target_times: List[float] = []

    t_n = time_scaler.transform(times)
    c_n = count_scaler.transform(counts)

    for i in range(n):
        sl = slice(i, i + window)
        f = 0
        if use_time:
            X[i, :, f] = t_n[sl].astype(np.float32)
            f += 1
        if use_count:
            X[i, :, f] = c_n[sl].astype(np.float32)
            f += 1

        tgt_idx = i + window + horizon - 1
        y_true[i] = float(counts[tgt_idx])
        frame_tokens.append(frame_tokens_all[tgt_idx])
        target_times.append(float(times[tgt_idx]))

    return X, y_true, frame_tokens, target_times


def render_frame_with_counts(
    ds: Dataset,
    vis: Visualizer,
    frame_token: str,
    actual_count: float,
    predicted_count: float,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=140)
    vis.plot_frame(frame_token, ax=ax)

    # Text-only legend (no lines/markers)
    legend_text = f"Actual: {actual_count:.0f}\nPred: {predicted_count:.0f}"
    ax.text(
        0.985,
        0.965,
        legend_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.9),
    )
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


@torch.no_grad()
def render_test_dlp_frames(
    *,
    model: torch.nn.Module,
    device: torch.device,
    dataset_root: Path,
    raw_data_root: Path,
    run_dir: Path,
    time_col: str,
    target_col: str,
    window: int,
    horizon: int,
    use_time: bool,
    use_count: bool,
    time_scaler: StandardScaler1D,
    count_scaler: StandardScaler1D,
    stride: int = 1,
    max_per_clip: Optional[int] = None,
) -> Path:
    """
    For each DJI clip, render parking-lot frames for all (or strided/capped) test windows.
    Output: run_dir/dlp_frames/<stem>/<idx>_t<sec>_actualX_predY.png
    """
    out_root = run_dir / "dlp_frames"
    out_root.mkdir(parents=True, exist_ok=True)
    model.eval()

    stems = sorted([p.name for p in dataset_root.glob("DJI_*") if (p / "test.csv").is_file()])
    for stem in stems:
        test_csv = dataset_root / stem / "test.csv"
        rows = _read_csv_rows(test_csv)
        X, y_true, frame_tokens, target_times = _build_windows_with_metadata(
            rows,
            time_col,
            target_col,
            window,
            horizon,
            use_time,
            use_count,
            time_scaler,
            count_scaler,
        )
        if X.shape[0] == 0:
            continue

        # Predict in batches (fast)
        xb = torch.from_numpy(X).to(device)
        preds: List[np.ndarray] = []
        bs = 512
        for i in range(0, xb.size(0), bs):
            pred = model(xb[i : i + bs]).detach().cpu().numpy()
            preds.append(pred)
        y_pred_raw = np.concatenate(preds, axis=0).reshape(-1)
        y_pred = integerize_predictions(y_pred_raw, mode="round", clip_min=0.0).reshape(-1)

        # Load raw JSON for this clip once
        prefix = (raw_data_root / stem).as_posix().replace("\\", "/")
        ds = Dataset()
        ds.load(prefix)
        vis = Visualizer(ds)

        clip_out = out_root / stem
        clip_out.mkdir(parents=True, exist_ok=True)

        n = X.shape[0]
        stride_eff = max(int(stride), 1)
        to_render = list(range(0, n, stride_eff))
        if max_per_clip is not None:
            to_render = to_render[: int(max_per_clip)]

        for k, idx in enumerate(to_render):
            ft = frame_tokens[idx]
            if not ft:
                continue
            tsec = target_times[idx]
            a = float(y_true[idx])
            p = float(y_pred[idx])
            out_path = clip_out / f"{idx:05d}_t{tsec:.0f}_actual{a:.0f}_pred{p:.0f}.png"
            render_frame_with_counts(
                ds,
                vis,
                ft,
                actual_count=a,
                predicted_count=p,
                title=f"{stem}  t={tsec:.0f}s (test)  actual={a:.0f}  pred={p:.2f}",
                out_path=out_path,
            )

    return out_root


@torch.no_grad()
def render_random_test_dlp_frames(
    *,
    model: torch.nn.Module,
    device: torch.device,
    dataset_root: Path,
    raw_data_root: Path,
    run_dir: Path,
    time_col: str,
    target_col: str,
    window: int,
    horizon: int,
    use_time: bool,
    use_count: bool,
    time_scaler: StandardScaler1D,
    count_scaler: StandardScaler1D,
    n_samples: int = 20,
    seed: int = 42,
) -> Path:
    """
    Randomly sample N test windows across all DJI clips and render their target frames.
    Output: run_dir/dlp_random20/<stem>/<idx>_t<sec>_actualX_predY.png
    """
    rng = np.random.default_rng(int(seed))
    out_root = run_dir / f"dlp_random{int(n_samples)}"
    out_root.mkdir(parents=True, exist_ok=True)
    model.eval()

    # Collect candidates: (stem, local_idx, frame_token, tsec, actual)
    candidates: List[Tuple[str, int, str, float, float, np.ndarray]] = []
    stems = sorted([p.name for p in dataset_root.glob("DJI_*") if (p / "test.csv").is_file()])
    for stem in stems:
        rows = _read_csv_rows(dataset_root / stem / "test.csv")
        X, y_true, frame_tokens, target_times = _build_windows_with_metadata(
            rows,
            time_col,
            target_col,
            window,
            horizon,
            use_time,
            use_count,
            time_scaler,
            count_scaler,
        )
        if X.shape[0] == 0:
            continue
        for i in range(X.shape[0]):
            ft = frame_tokens[i]
            if not ft:
                continue
            candidates.append((stem, i, ft, float(target_times[i]), float(y_true[i]), X[i]))

    if not candidates:
        return out_root

    k = min(int(n_samples), len(candidates))
    picked_idx = rng.choice(len(candidates), size=k, replace=False)
    picked = [candidates[int(i)] for i in picked_idx]

    # Group by stem for JSON loading reuse
    by_stem: Dict[str, List[Tuple[str, int, str, float, float, np.ndarray]]] = {}
    for item in picked:
        by_stem.setdefault(item[0], []).append(item)

    for stem, items in by_stem.items():
        # Predict this stem's picked windows in one batch
        Xb = np.stack([it[5] for it in items], axis=0).astype(np.float32)
        xb = torch.from_numpy(Xb).to(device)
        y_pred_raw = model(xb).detach().cpu().numpy().reshape(-1)
        y_pred = integerize_predictions(y_pred_raw, mode="round", clip_min=0.0).reshape(-1)

        prefix = (raw_data_root / stem).as_posix().replace("\\", "/")
        ds = Dataset()
        ds.load(prefix)
        vis = Visualizer(ds)

        clip_out = out_root / stem
        clip_out.mkdir(parents=True, exist_ok=True)

        for j, (stem2, local_i, ft, tsec, actual, _) in enumerate(items):
            pred = float(y_pred[j])
            out_path = clip_out / f"{local_i:05d}_t{tsec:.0f}_actual{actual:.0f}_pred{pred:.0f}.png"
            render_frame_with_counts(
                ds,
                vis,
                ft,
                actual_count=float(actual),
                predicted_count=pred,
                title=f"{stem2}  t={tsec:.0f}s (test)  actual={actual:.0f}  pred={pred:.2f}",
                out_path=out_path,
            )

    return out_root

