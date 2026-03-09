from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

from src.models.baseline import BaseForecaster


class STARForecaster(BaseForecaster):
    """
    Logistic STAR (LSTAR) forecaster.

    Mean model:
        y_hat = (1 - G(z_t)) * f_low(X_t) + G(z_t) * f_high(X_t)

    where
        G(z_t) = 1 / (1 + exp(-gamma * (z_t - c)))

    z_t is usually a lagged target value.
    """

    def __init__(
        self,
        threshold_lag: int = 1,
        target_prefix: str = "temp_c",
        gamma_init: float = 1.0,
        c_init: Optional[float] = None,
    ) -> None:
        self.threshold_lag = threshold_lag
        self.target_prefix = target_prefix
        self.gamma_init = gamma_init
        self.c_init = c_init

        self.threshold_col_: Optional[str] = None
        self.low_model_: Optional[LinearRegression] = None
        self.high_model_: Optional[LinearRegression] = None
        self.gamma_: Optional[float] = None
        self.c_: Optional[float] = None
        self.resid_std_: Optional[float] = None

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "STARForecaster":
        self.threshold_col_ = f"{self.target_prefix}_lag_{self.threshold_lag}"

        if self.threshold_col_ not in X_train.columns:
            raise ValueError(f"Missing threshold column: {self.threshold_col_}")

        # First fit low/high linear components with a median split
        c0 = float(np.median(X_train[self.threshold_col_])) if self.c_init is None else float(self.c_init)
        self.c_ = c0

        mask_low = X_train[self.threshold_col_] <= c0
        mask_high = ~mask_low

        self.low_model_ = LinearRegression().fit(X_train.loc[mask_low], y_train.loc[mask_low])
        self.high_model_ = LinearRegression().fit(X_train.loc[mask_high], y_train.loc[mask_high])

        z = X_train[self.threshold_col_].to_numpy(dtype=float)
        low_pred = self.low_model_.predict(X_train)
        high_pred = self.high_model_.predict(X_train)
        y = y_train.to_numpy(dtype=float)

        def objective(params: np.ndarray) -> float:
            gamma, c = params
            gamma = max(gamma, 1e-4)
            g = self._sigmoid(gamma * (z - c))
            y_hat = (1.0 - g) * low_pred + g * high_pred
            return float(np.mean((y - y_hat) ** 2))

        res = minimize(
            objective,
            x0=np.array([self.gamma_init, c0], dtype=float),
            bounds=[(1e-4, 100.0), (float(np.min(z)), float(np.max(z)))],
            method="L-BFGS-B",
        )

        self.gamma_, self.c_ = float(res.x[0]), float(res.x[1])

        g = self._sigmoid(self.gamma_ * (z - self.c_))
        fitted = (1.0 - g) * low_pred + g * high_pred
        self.resid_std_ = float(np.std(y - fitted, ddof=1))

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if (
            self.low_model_ is None
            or self.high_model_ is None
            or self.threshold_col_ is None
            or self.gamma_ is None
            or self.c_ is None
        ):
            raise RuntimeError("Model must be fitted before predict().")

        z = X[self.threshold_col_].to_numpy(dtype=float)
        g = self._sigmoid(self.gamma_ * (z - self.c_))

        low_pred = self.low_model_.predict(X)
        high_pred = self.high_model_.predict(X)

        return (1.0 - g) * low_pred + g * high_pred

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        y_pred = self.predict(X)

        z_map = {
            0.1: -1.2815515655446004,
            0.5: 0.0,
            0.9: 1.2815515655446004,
        }

        out = {}
        for q in quantiles:
            if q not in z_map:
                raise ValueError("Supported quantiles: 0.1, 0.5, 0.9")
            out[q] = y_pred + z_map[q] * self.resid_std_

        return out