from __future__ import annotations

from typing import Literal, Optional

import numpy as np


RoundMode = Literal["round", "floor", "ceil"]


def integerize_predictions(
    y_pred: np.ndarray,
    mode: RoundMode = "round",
    clip_min: Optional[float] = 0.0,
) -> np.ndarray:
    """
    Post-process neural network outputs into integer-like predictions.

    - mode='round': nearest integer (0.5 away from zero per numpy)
    - mode='floor': floor
    - mode='ceil' : ceil
    - clip_min: if not None, clip lower bound (e.g. 0 for counts)
    """
    y = np.asarray(y_pred, dtype=np.float64)
    if mode == "round":
        out = np.rint(y)
    elif mode == "floor":
        out = np.floor(y)
    elif mode == "ceil":
        out = np.ceil(y)
    else:
        raise ValueError(f"Unknown round mode: {mode}")

    if clip_min is not None:
        out = np.maximum(out, float(clip_min))
    return out

