from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.baseline import BaseForecaster


class SETARForecaster(BaseForecaster):
    """
    Self-Exciting TAR:
    threshold variable is always a lag of the target.

    This is very close to TAR here, but we keep a separate class because
    in the benchmark it is conceptually a separate model family.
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
        self.low_resid_std_: Optional[float] = None
        self.high_resid_std_: Optional[float] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "SETARForecaster":
        self.threshold_col_ = f"{self.target_prefix}_lag_{self.threshold_lag}"

        if self.threshold_col_ not in X_train.columns:
            raise ValueError(f"Missing threshold column: {self.threshold_col_}")

        candidates = (
            [self.threshold_value]
            if self.threshold_value is not None
            else np.quantile(X_train[self.threshold_col_].to_numpy(), self.search_quantiles)
        )

        best_sse = np.inf
        best = None

        for thr in candidates:
            mask_low = X_train[self.threshold_col_] <= thr
            mask_high = ~mask_low

            if mask_low.mean() < self.min_regime_fraction or mask_high.mean() < self.min_regime_fraction:
                continue

            low_model = LinearRegression()
            high_model = LinearRegression()

            low_model.fit(X_train.loc[mask_low], y_train.loc[mask_low])
            high_model.fit(X_train.loc[mask_high], y_train.loc[mask_high])

            pred_low = low_model.predict(X_train.loc[mask_low])
            pred_high = high_model.predict(X_train.loc[mask_high])

            resid_low = y_train.loc[mask_low].to_numpy() - pred_low
            resid_high = y_train.loc[mask_high].to_numpy() - pred_high

            sse = float(np.sum(resid_low**2) + np.sum(resid_high**2))

            if sse < best_sse:
                best_sse = sse
                best = (
                    float(thr),
                    low_model,
                    high_model,
                    float(np.std(resid_low, ddof=1)),
                    float(np.std(resid_high, ddof=1)),
                )

        if best is None:
            raise RuntimeError("SETAR fitting failed for all threshold candidates.")

        (
            self.threshold_value,
            self.low_model_,
            self.high_model_,
            self.low_resid_std_,
            self.high_resid_std_,
        ) = best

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