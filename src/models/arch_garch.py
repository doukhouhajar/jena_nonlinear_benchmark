from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LinearRegression

from src.models.baseline import BaseForecaster


class ARGARCHForecaster(BaseForecaster):
    """
    AR mean via linear regression + GARCH volatility on training residuals.

    Point forecast:
        linear regression prediction

    Quantiles:
        point forecast +/- z_q * sigma_forecast

    This is a pragmatic benchmark model for uncertainty, not a full dynamic
    recursive mean-volatility engine.
    """

    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        dist: str = "normal",
    ) -> None:
        self.p = p
        self.q = q
        self.dist = dist

        self.mean_model_ = LinearRegression()
        self.garch_res_ = None
        self.last_sigma_: Optional[float] = None
        self.feature_names_: Optional[list[str]] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ARGARCHForecaster":
        self.feature_names_ = list(X_train.columns)

        self.mean_model_.fit(X_train, y_train)
        fitted = self.mean_model_.predict(X_train)
        resid = y_train.to_numpy(dtype=float) - fitted

        am = arch_model(resid, mean="Zero", vol="GARCH", p=self.p, q=self.q, dist=self.dist)
        self.garch_res_ = am.fit(disp="off")

        cond_vol = np.asarray(self.garch_res_.conditional_volatility, dtype=float)
        self.last_sigma_ = float(cond_vol[-1])

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.garch_res_ is None:
            raise RuntimeError("Model must be fitted before predict().")
        return self.mean_model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if self.garch_res_ is None:
            raise RuntimeError("Model must be fitted before predict_quantiles().")

        base_pred = self.predict(X)

        # Forecast variance from last state
        forecasts = self.garch_res_.forecast(horizon=1, reindex=False)
        var_1 = float(forecasts.variance.values[-1, 0])
        sigma = float(np.sqrt(max(var_1, 1e-12)))

        z_map = {
            0.1: -1.2815515655446004,
            0.5: 0.0,
            0.9: 1.2815515655446004,
        }

        out = {}
        for q in quantiles:
            if q not in z_map:
                raise ValueError("Supported quantiles: 0.1, 0.5, 0.9")
            out[q] = base_pred + z_map[q] * sigma

        return out