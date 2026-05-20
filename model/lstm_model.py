from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """Many-to-one regression: (B, T, F) -> (B, horizon)."""

    def __init__(self, n_features: int, horizon: int, cfg: Dict[str, Any]):
        super().__init__()
        h = int(cfg["hidden_size"])
        layers = int(cfg["num_layers"])
        drop = float(cfg["dropout"])
        bidir = bool(cfg.get("bidirectional", False))
        self.horizon = int(horizon)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=h,
            num_layers=layers,
            batch_first=True,
            dropout=drop if layers > 1 else 0.0,
            bidirectional=bidir,
        )
        out_h = h * (2 if bidir else 1)
        mid = max(out_h // 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(out_h, mid),
            nn.ReLU(),
            nn.Linear(mid, self.horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)
