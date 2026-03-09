from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from src.models.baseline import BaseForecaster


class DecisionTreeForecaster(BaseForecaster):
    def __init__(
        self,
        max_depth: Optional[int] = 8,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ) -> None:
        self.model_ = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "DecisionTreeForecaster":
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError("DecisionTreeForecaster does not provide quantiles by default.")


class RandomForestForecaster(BaseForecaster):
    """
    Point forecast: forest mean
    Quantiles: empirical quantiles across tree predictions
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 5,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.model_ = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=random_state,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestForecaster":
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        tree_preds = np.column_stack([tree.predict(X) for tree in self.model_.estimators_])

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            out[q] = np.quantile(tree_preds, q, axis=1)
        return out


class ExtraTreesForecaster(BaseForecaster):
    """
    Point forecast: ensemble mean
    Quantiles: empirical quantiles across tree predictions
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 5,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.model_ = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=random_state,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ExtraTreesForecaster":
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        tree_preds = np.column_stack([tree.predict(X) for tree in self.model_.estimators_])

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            out[q] = np.quantile(tree_preds, q, axis=1)
        return out


class GradientBoostingForecaster(BaseForecaster):
    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        random_state: int = 42,
    ) -> None:
        self.model_ = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "GradientBoostingForecaster":
        self.model_.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError("GradientBoostingForecaster does not provide quantiles by default.")