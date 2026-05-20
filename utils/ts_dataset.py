from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .scaler import StandardScaler1D


def count_csv_data_rows(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def diagnose_window_build(
    dataset_root: Path,
    split: str,
    time_col: str,
    target_col: str,
    window: int,
    horizon: int,
) -> str:
    """Human-readable hint when no sliding windows can be built."""
    lines: List[str] = []
    lines.append(f"  cwd: {Path.cwd()}")
    lines.append(f"  dataset_root (resolved): {dataset_root.resolve()}")
    if not dataset_root.is_dir():
        lines.append("  dataset_root is not a directory — create it or fix data.dataset_root in config.")
        return "\n".join(lines)
    stems = discover_clip_stems(dataset_root)
    if not stems:
        lines.append(
            f"  No clips found (expected {dataset_root}/DJI_xxxx/train.csv). "
            "Run prework.py from repo root to generate dataset/, or point --dataset-root to that folder."
        )
        return "\n".join(lines)
    req = window + horizon
    rows_per_clip: List[Tuple[str, int]] = []
    for stem in stems[:8]:
        p = dataset_root / stem / f"{split}.csv"
        n = count_csv_data_rows(p)
        rows_per_clip.append((stem, n))
    for stem, n in rows_per_clip:
        lines.append(f"  {stem}/{split}.csv: {n} rows (need >= {req} for at least one window)")
    if len(stems) > 8:
        lines.append(f"  ... and {len(stems) - 8} more clips")
    mn = min(n for _, n in rows_per_clip) if rows_per_clip else 0
    if mn < req:
        lines.append(
            f"  => window.size({window}) + horizon({horizon}) = {req} > min rows ({mn}) in sampled clips. "
            "Lower window.size in config.yaml or regenerate longer splits."
        )
    return "\n".join(lines)


def discover_clip_stems(dataset_root: Path) -> List[str]:
    stems: List[str] = []
    for p in sorted(dataset_root.glob("DJI_*")):
        if p.is_dir() and (p / "train.csv").is_file():
            stems.append(p.name)
    return stems


def _read_series(csv_path: Path, time_col: str, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    times: List[float] = []
    counts: List[float] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            times.append(float(row[time_col]))
            counts.append(float(row[target_col]))
    return np.asarray(times, dtype=np.float64), np.asarray(counts, dtype=np.float64)


def build_windows_for_clip(
    times: np.ndarray,
    counts: np.ndarray,
    window: int,
    horizon: int,
    use_time: bool,
    use_count: bool,
    time_scaler: StandardScaler1D,
    count_scaler: StandardScaler1D,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns X (N, window, F), y (N, horizon) — windows never leave this clip."""
    if times.size < window + horizon:
        return np.zeros((0, window, 0)), np.zeros((0, horizon))
    n_feat = int(use_time) + int(use_count)
    if n_feat == 0:
        raise ValueError("At least one of use_time / use_count_in_window must be true")
    n = times.size - window - horizon + 1
    X = np.zeros((n, window, n_feat), dtype=np.float32)
    y = np.zeros((n, horizon), dtype=np.float32)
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
        y[i, :] = counts[i + window : i + window + horizon].astype(np.float32)
    return X, y


class ClipSlidingWindowDataset(Dataset):
    """
    Loads one split (train/val/test) across all DJI clips.
    Windows are strictly inside each clip — gaps between DJI clips are not crossed.
    """

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        time_col: str,
        target_col: str,
        window: int,
        horizon: int,
        use_time: bool,
        use_count: bool,
        time_scaler: StandardScaler1D,
        count_scaler: StandardScaler1D,
    ):
        self.window = window
        self.horizon = horizon
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for stem in discover_clip_stems(dataset_root):
            path = dataset_root / stem / f"{split}.csv"
            if not path.is_file():
                continue
            t, c = _read_series(path, time_col, target_col)
            X, y = build_windows_for_clip(
                t, c, window, horizon, use_time, use_count, time_scaler, count_scaler
            )
            if X.shape[0]:
                xs.append(X)
                ys.append(y)
        if not xs:
            self._empty = True
            n_feat = int(use_time) + int(use_count)
            self.X = torch.zeros(0, window, max(n_feat, 1))
            self.y = torch.zeros(0, horizon)
        else:
            self._empty = False
            Xa = np.concatenate(xs, axis=0)
            ya = np.concatenate(ys, axis=0)
            self.X = torch.from_numpy(Xa)
            self.y = torch.from_numpy(ya)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    @property
    def n_features(self) -> int:
        if self.X.ndim != 3:
            return 0
        return int(self.X.shape[2])


def fit_scalers_on_train(
    dataset_root: Path,
    time_col: str,
    target_col: str,
) -> Tuple[StandardScaler1D, StandardScaler1D]:
    all_t: List[float] = []
    all_c: List[float] = []
    for stem in discover_clip_stems(dataset_root):
        p = dataset_root / stem / "train.csv"
        if not p.is_file():
            continue
        t, c = _read_series(p, time_col, target_col)
        all_t.append(t)
        all_c.append(c)
    if not all_t:
        return StandardScaler1D().fit(np.array([0.0])), StandardScaler1D().fit(np.array([0.0]))
    t_cat = np.concatenate(all_t)
    c_cat = np.concatenate(all_c)
    return StandardScaler1D().fit(t_cat), StandardScaler1D().fit(c_cat)
