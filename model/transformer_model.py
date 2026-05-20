from __future__ import annotations

from typing import Any, Dict

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        return x + self.pe[:, :n, :]


class TransformerRegressor(nn.Module):
    """Encoder Transformer: (B, T, F) -> (B, horizon)."""

    def __init__(self, n_features: int, horizon: int, cfg: Dict[str, Any]):
        super().__init__()
        d_model = int(cfg["d_model"])
        nhead = int(cfg["nhead"])
        nlayers = int(cfg["num_layers"])
        ff = int(cfg["dim_feedforward"])
        dropout = float(cfg["dropout"])
        self.pool = str(cfg.get("pool", "mean"))
        self.horizon = int(horizon)

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, self.horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = self.norm(h)
        if self.pool == "last":
            z = h[:, -1, :]
        else:
            z = h.mean(dim=1)
        return self.head(z)
