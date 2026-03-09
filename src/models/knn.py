from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from src.models.baseline import BaseForecaster


class KNNForecaster(BaseForecaster):
    """
    KNN regression forecaster.

    Point forecast:
        mean of k nearest neighbors

    Quantiles:
        empirical quantiles of neighbor targets
    """

    def __init__(
        self,
        n_neighbors: int = 20,
        weights: str = "distance",
        metric: str = "minkowski",
        p: int = 2,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p

        self.model_ = KNeighborsRegressor(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
        )
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "KNNForecaster":
        self.model_.fit(X_train, y_train)
        self.X_train_ = np.asarray(X_train, dtype=float)
        self.y_train_ = np.asarray(y_train, dtype=float).reshape(-1)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before predict_quantiles().")

        distances, indices = self.model_.kneighbors(X)
        neighbor_targets = self.y_train_[indices]  # shape (n_samples, k)

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            out[q] = np.quantile(neighbor_targets, q, axis=1)

        return out