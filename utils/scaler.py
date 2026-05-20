from __future__ import annotations

import numpy as np


class StandardScaler1D:
    def __init__(self):
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(self, x: np.ndarray) -> "StandardScaler1D":
        x = np.asarray(x, dtype=np.float64).ravel()
        self.mean_ = float(x.mean()) if x.size else 0.0
        s = float(x.std()) if x.size else 1.0
        self.std_ = s if s > 1e-12 else 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) * self.std_ + self.mean_
