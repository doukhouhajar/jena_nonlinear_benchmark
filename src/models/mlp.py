from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.models.baseline import BaseForecaster


class MLPForecaster(BaseForecaster):
    """
    Feedforward neural network regressor.

    Quantiles use empirical residual quantiles from training residuals.
    """

    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (128, 64),
        activation: str = "relu",
        alpha: float = 1e-4,
        learning_rate_init: float = 1e-3,
        max_iter: int = 300,
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state

        self.scaler_ = StandardScaler()
        self.model_ = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
        )
        self.residual_quantiles_: Dict[float, float] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "MLPForecaster":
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