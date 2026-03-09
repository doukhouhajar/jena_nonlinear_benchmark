from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.models.baseline import BaseForecaster


class SVRForecaster(BaseForecaster):
    """
    RBF-SVR with standardized inputs.

    Quantiles use empirical residual quantiles from train.
    """

    def __init__(
        self,
        C: float = 10.0,
        epsilon: float = 0.1,
        gamma: str = "scale",
    ) -> None:
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma

        self.scaler_ = StandardScaler()
        self.model_ = SVR(
            kernel="rbf",
            C=C,
            epsilon=epsilon,
            gamma=gamma,
        )
        self.residual_quantiles_: Dict[float, float] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "SVRForecaster":
        X_scaled = self.scaler_.fit_transform(np.asarray(X_train, dtype=float))
        self.model_.fit(X_scaled, y_train)

        fitted = self.model_.predict(X_scaled)
        resid = np.asarray(y_train, dtype=float) - fitted

        self.residual_quantiles_ = {
            0.1: float(np.quantile(resid, 0.1)),
            0.5: float(np.quantile(resid, 0.5)),
            0.9: float(np.quantile(resid, 0.9)),
        }

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler_.transform(np.asarray(X, dtype=float))
        return self.model_.predict(X_scaled)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        base_pred = self.predict(X)

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            if q not in self.residual_quantiles_:
                raise ValueError("Supported quantiles: 0.1, 0.5, 0.9")
            out[q] = base_pred + self.residual_quantiles_[q]

        return out