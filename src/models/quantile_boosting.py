from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.models.baseline import BaseForecaster


class QuantileGradientBoostingForecaster(BaseForecaster):
    """
    Direct quantile boosting with one model per quantile.
    """

    def __init__(
        self,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        random_state: int = 42,
    ) -> None:
        self.quantiles = list(quantiles)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

        self.models_: Dict[float, GradientBoostingRegressor] = {}

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "QuantileGradientBoostingForecaster":
        self.models_ = {}

        for q in self.quantiles:
            loss = "quantile"
            alpha = q

            model = GradientBoostingRegressor(
                loss=loss,
                alpha=alpha,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
            model.fit(X_train, y_train)
            self.models_[q] = model

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Model must be fitted before predict().")

        if 0.5 in self.models_:
            return self.models_[0.5].predict(X)

        preds = np.column_stack([m.predict(X) for m in self.models_.values()])
        return preds.mean(axis=1)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if not self.models_:
            raise RuntimeError("Model must be fitted before predict_quantiles().")

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            if q not in self.models_:
                raise ValueError(
                    f"Quantile {q} was not fitted. Available: {sorted(self.models_.keys())}"
                )
            out[q] = self.models_[q].predict(X)

        return out