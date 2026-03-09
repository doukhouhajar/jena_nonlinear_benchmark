from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from src.models.baseline import BaseForecaster


@dataclass
class MarkovSwitchingForecastOutput:
    y_pred: np.ndarray
    quantiles: Optional[Dict[float, np.ndarray]] = None


class MarkovSwitchingARForecaster(BaseForecaster):
    """
    Markov-switching autoregressive model wrapper.

    Notes
    -----
    This implementation fits the model on the training target only.
    Prediction on validation/test is done using the supervised feature matrix,
    taking the point forecast from the fitted regime-switching process and
    aligning to the requested number of observations.

    This is a practical benchmark wrapper, not a full rolling refit engine.
    """

    def __init__(
        self,
        k_regimes: int = 2,
        order: int = 1,
        trend: str = "c",
        switching_ar: bool = True,
        switching_variance: bool = True,
    ) -> None:
        self.k_regimes = k_regimes
        self.order = order
        self.trend = trend
        self.switching_ar = switching_ar
        self.switching_variance = switching_variance

        self.model_ = None
        self.results_ = None
        self.y_train_: Optional[pd.Series] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "MarkovSwitchingARForecaster":
        self.y_train_ = pd.Series(y_train).copy()

        self.model_ = MarkovAutoregression(
            endog=self.y_train_,
            k_regimes=self.k_regimes,
            order=self.order,
            trend=self.trend,
            switching_ar=self.switching_ar,
            switching_variance=self.switching_variance,
        )

        self.results_ = self.model_.fit(disp=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.results_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before predict().")

        n_forecasts = len(X)

        # Use out-of-sample prediction from the fitted model.
        # We forecast n_forecasts steps after the training sample.
        start = len(self.y_train_)
        end = len(self.y_train_) + n_forecasts - 1

        preds = self.results_.predict(start=start, end=end)
        preds = np.asarray(preds, dtype=float).reshape(-1)

        if len(preds) != n_forecasts:
            raise RuntimeError(
                f"Expected {n_forecasts} predictions, got {len(preds)}."
            )

        return preds

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        # Simple Gaussian approximation using in-sample residual std.
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before predict_quantiles().")

        y_pred = self.predict(X)
        resid = np.asarray(self.results_.resid, dtype=float)
        sigma = float(np.nanstd(resid, ddof=1))

        z_map = {
            0.1: -1.2815515655446004,
            0.5: 0.0,
            0.9: 1.2815515655446004,
        }

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            if q not in z_map:
                raise ValueError(
                    f"Quantile {q} not supported in this simple approximation. "
                    "Use one of {0.1, 0.5, 0.9}."
                )
            out[q] = y_pred + z_map[q] * sigma

        return out