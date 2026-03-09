from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from src.models.baseline import BaseForecaster


class KernelRegressionForecaster(BaseForecaster):
    """
    Nadaraya-Watson kernel regression with Gaussian kernel.

    Point forecast:
        weighted average of training targets

    Quantiles:
        weighted empirical quantiles using kernel weights
    """

    def __init__(
        self,
        bandwidth: float = 1.0,
        scale_features: bool = True,
        max_train_size: Optional[int] = 10000,
    ) -> None:
        self.bandwidth = bandwidth
        self.scale_features = scale_features
        self.max_train_size = max_train_size

        self.scaler_: Optional[StandardScaler] = None
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    def _transform_X(self, X: pd.DataFrame) -> np.ndarray:
        X_np = np.asarray(X, dtype=float)
        if self.scale_features:
            if self.scaler_ is None:
                raise RuntimeError("Scaler not fitted.")
            X_np = self.scaler_.transform(X_np)
        return X_np

    @staticmethod
    def _gaussian_kernel(distances: np.ndarray, bandwidth: float) -> np.ndarray:
        return np.exp(-0.5 * (distances / bandwidth) ** 2)

    @staticmethod
    def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
        sorter = np.argsort(values)
        values = values[sorter]
        weights = weights[sorter]

        cum_weights = np.cumsum(weights)
        if cum_weights[-1] <= 0:
            return float(np.nan)

        normalized = cum_weights / cum_weights[-1]
        return float(np.interp(q, normalized, values))

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "KernelRegressionForecaster":
        X_np = np.asarray(X_train, dtype=float)

        if self.max_train_size is not None and len(X_np) > self.max_train_size:
            X_np = X_np[-self.max_train_size :]
            y_train = y_train.iloc[-self.max_train_size :]

        if self.scale_features:
            self.scaler_ = StandardScaler()
            X_np = self.scaler_.fit_transform(X_np)

        self.X_train_ = X_np
        self.y_train_ = np.asarray(y_train, dtype=float).reshape(-1)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before predict().")

        X_np = self._transform_X(X)
        dists = pairwise_distances(X_np, self.X_train_, metric="euclidean")
        weights = self._gaussian_kernel(dists, self.bandwidth)

        weight_sums = weights.sum(axis=1, keepdims=True)
        weight_sums = np.clip(weight_sums, 1e-12, None)

        preds = (weights @ self.y_train_) / weight_sums.ravel()
        return preds

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model must be fitted before predict_quantiles().")

        X_np = self._transform_X(X)
        dists = pairwise_distances(X_np, self.X_train_, metric="euclidean")
        weights = self._gaussian_kernel(dists, self.bandwidth)

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            q_preds = np.array([
                self._weighted_quantile(self.y_train_, weights[i], q)
                for i in range(len(X_np))
            ])
            out[q] = q_preds

        return out