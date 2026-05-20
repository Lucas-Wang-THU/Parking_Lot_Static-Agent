from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(
    train_loss: Sequence[float],
    val_loss: Sequence[float],
    out_path: Path,
    title: str = "Training / validation loss",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.plot(train_loss, label="train")
    ax.plot(val_loss, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SmoothL1 loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    title: str = "Test: prediction vs ground truth",
    max_points: int = 2000,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    n = min(y_t.size, max_points)
    idx = np.linspace(0, y_t.size - 1, n, dtype=int) if y_t.size else np.array([], dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    axes[0].plot(idx, y_t[idx], label="true", alpha=0.85)
    axes[0].plot(idx, y_p[idx], label="pred", alpha=0.75)
    axes[0].set_xlabel("Sample (subsampled)")
    axes[0].set_ylabel("vehicle_count")
    axes[0].legend()
    axes[0].set_title("Time-ordered (subsampled)")
    axes[0].grid(True, alpha=0.3)
    lim = [min(y_t.min(), y_p.min()) - 0.5, max(y_t.max(), y_p.max()) + 0.5]
    axes[1].scatter(y_t, y_p, s=8, alpha=0.35)
    axes[1].plot(lim, lim, "r--", linewidth=1, label="ideal")
    axes[1].set_xlabel("True")
    axes[1].set_ylabel("Predicted")
    axes[1].set_title("Scatter")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
