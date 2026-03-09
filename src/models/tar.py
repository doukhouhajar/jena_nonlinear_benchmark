from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.baseline import BaseForecaster


class TARForecaster(BaseForecaster):
    """
    Two-regime Threshold Autoregressive forecaster.

    Regime rule:
        if threshold variable <= threshold -> low regime
        else -> high regime

    Default threshold variable is temp_c_lag_1.
    """

    def __init__(
        self,
        threshold_lag: int = 1,
        target_prefix: str = "temp_c",
        threshold_value: Optional[float] = None,
        search_quantiles: Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
        min_regime_fraction: float = 0.1,
    ) -> None:
        self.threshold_lag = threshold_lag
        self.target_prefix = target_prefix
        self.threshold_value = threshold_value
        self.search_quantiles = list(search_quantiles)
        self.min_regime_fraction = min_regime_fraction

        self.threshold_col_: Optional[str] = None
        self.low_model_: Optional[LinearRegression] = None
        self.high_model_: Optional[LinearRegression] = None
        self.feature_names_: Optional[list[str]] = None
        self.low_resid_std_: Optional[float] = None
        self.high_resid_std_: Optional[float] = None

    def _threshold_column(self) -> str:
        return f"{self.target_prefix}_lag_{self.threshold_lag}"

    def _fit_for_threshold(
        self, X_train: pd.DataFrame, y_train: pd.Series, threshold: float
    ) -> Tuple[float, LinearRegression, LinearRegression, float, float]:
        col = self._threshold_column()
        mask_low = X_train[col] <= threshold
        mask_high = ~mask_low

        if mask_low.mean() < self.min_regime_fraction or mask_high.mean() < self.min_regime_fraction:
            return np.inf, None, None, np.nan, np.nan

        low_model = LinearRegression()
        high_model = LinearRegression()

        low_model.fit(X_train.loc[mask_low], y_train.loc[mask_low])
        high_model.fit(X_train.loc[mask_high], y_train.loc[mask_high])

        pred_low = low_model.predict(X_train.loc[mask_low])
        pred_high = high_model.predict(X_train.loc[mask_high])

        sse_low = np.sum((y_train.loc[mask_low].to_numpy() - pred_low) ** 2)
        sse_high = np.sum((y_train.loc[mask_high].to_numpy() - pred_high) ** 2)
        total_sse = float(sse_low + sse_high)

        low_std = float(np.std(y_train.loc[mask_low].to_numpy() - pred_low, ddof=1))
        high_std = float(np.std(y_train.loc[mask_high].to_numpy() - pred_high, ddof=1))

        return total_sse, low_model, high_model, low_std, high_std

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "TARForecaster":
        self.feature_names_ = list(X_train.columns)
        self.threshold_col_ = self._threshold_column()

        if self.threshold_col_ not in X_train.columns:
            raise ValueError(f"Missing threshold column: {self.threshold_col_}")

        if self.threshold_value is None:
            candidates = np.quantile(
                X_train[self.threshold_col_].to_numpy(),
                self.search_quantiles,
            )

            best = None
            best_sse = np.inf

            for thr in candidates:
                sse, low_model, high_model, low_std, high_std = self._fit_for_threshold(
                    X_train, y_train, thr
                )
                if sse < best_sse:
                    best_sse = sse
                    best = (thr, low_model, high_model, low_std, high_std)

            if best is None:
                raise RuntimeError("Could not fit TAR model on any threshold candidate.")

            self.threshold_value, self.low_model_, self.high_model_, self.low_resid_std_, self.high_resid_std_ = best
        else:
            _, self.low_model_, self.high_model_, self.low_resid_std_, self.high_resid_std_ = self._fit_for_threshold(
                X_train, y_train, self.threshold_value
            )

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.low_model_ is None or self.high_model_ is None or self.threshold_col_ is None:
            raise RuntimeError("Model must be fitted before predict().")

        mask_low = X[self.threshold_col_] <= self.threshold_value
        preds = np.empty(len(X), dtype=float)

        if mask_low.any():
            preds[mask_low.to_numpy()] = self.low_model_.predict(X.loc[mask_low])
        if (~mask_low).any():
            preds[(~mask_low).to_numpy()] = self.high_model_.predict(X.loc[~mask_low])

        return preds

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        y_pred = self.predict(X)
        mask_low = X[self.threshold_col_] <= self.threshold_value

        z_map = {
            0.1: -1.2815515655446004,
            0.5: 0.0,
            0.9: 1.2815515655446004,
        }

        out = {}
        for q in quantiles:
            if q not in z_map:
                raise ValueError("Supported quantiles: 0.1, 0.5, 0.9")
            q_pred = y_pred.copy()
            q_pred[mask_low.to_numpy()] += z_map[q] * self.low_resid_std_
            q_pred[(~mask_low).to_numpy()] += z_map[q] * self.high_resid_std_
            out[q] = q_pred

        return out