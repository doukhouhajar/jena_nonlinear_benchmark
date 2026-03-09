from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, QuantileRegressor


# Common output container

@dataclass
class ForecastOutput:
    y_pred: np.ndarray
    quantiles: Optional[Dict[float, np.ndarray]] = None


# Base class

class BaseForecaster:
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseForecaster":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError

    def forecast(self, X: pd.DataFrame, quantiles: Optional[Sequence[float]] = None) -> ForecastOutput:
        y_pred = self.predict(X)
        q_preds = None

        if quantiles is not None:
            try:
                q_preds = self.predict_quantiles(X, quantiles)
            except NotImplementedError:
                q_preds = None

        return ForecastOutput(y_pred=y_pred, quantiles=q_preds)

    @property
    def name(self) -> str:
        return self.__class__.__name__


# Helpers

def _find_lag_column(columns: Sequence[str], lag: int, target_prefix: str = "temp_c") -> str:
    candidate = f"{target_prefix}_lag_{lag}"
    if candidate not in columns:
        raise ValueError(
            f"Expected lag column '{candidate}' not found in features. "
            f"Available columns example: {list(columns)[:10]}"
        )
    return candidate


def _find_smallest_lag(columns: Sequence[str], target_prefix: str = "temp_c") -> int:
    lags = []
    prefix = f"{target_prefix}_lag_"

    for col in columns:
        if col.startswith(prefix):
            lag_str = col.replace(prefix, "")
            if lag_str.isdigit():
                lags.append(int(lag_str))

    if not lags:
        raise ValueError(f"No lag columns found with prefix '{prefix}'.")

    return min(lags)


# 1. Naive persistence baseline

class NaiveForecaster(BaseForecaster):
    def __init__(self, target_prefix: str = "temp_c") -> None:
        self.target_prefix = target_prefix
        self.selected_lag_col_: Optional[str] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "NaiveForecaster":
        if f"{self.target_prefix}_lag_1" in X_train.columns:
            self.selected_lag_col_ = f"{self.target_prefix}_lag_1"
        else:
            lag = _find_smallest_lag(X_train.columns, target_prefix=self.target_prefix)
            self.selected_lag_col_ = f"{self.target_prefix}_lag_{lag}"
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.selected_lag_col_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return X[self.selected_lag_col_].to_numpy(dtype=float)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError("NaiveForecaster does not provide quantile forecasts by default.")


# 2. Seasonal naive baseline

class SeasonalNaiveForecaster(BaseForecaster):
    def __init__(self, seasonal_lag: int = 144, target_prefix: str = "temp_c") -> None:
        self.seasonal_lag = seasonal_lag
        self.target_prefix = target_prefix
        self.selected_lag_col_: Optional[str] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "SeasonalNaiveForecaster":
        candidate = f"{self.target_prefix}_lag_{self.seasonal_lag}"
        if candidate in X_train.columns:
            self.selected_lag_col_ = candidate
        else:
            raise ValueError(
                f"Seasonal lag column '{candidate}' not found. "
                f"Make sure preprocessing includes lag {self.seasonal_lag}."
            )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.selected_lag_col_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return X[self.selected_lag_col_].to_numpy(dtype=float)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError("SeasonalNaiveForecaster does not provide quantile forecasts by default.")


# 3. Linear autoregression / linear regression baseline

class LinearRegressionForecaster(BaseForecaster):
    def __init__(self) -> None:
        self.model = LinearRegression()
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LinearRegressionForecaster":
        self.feature_names_ = list(X_train.columns)
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self.model.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        raise NotImplementedError("LinearRegressionForecaster does not provide quantile forecasts by default.")


# 4. Quantile linear regression baseline

class QuantileLinearForecaster(BaseForecaster):
    def __init__(
        self,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        alpha: float = 0.0,
        solver: str = "highs",
    ) -> None:
        self.quantiles = list(quantiles)
        self.alpha = alpha
        self.solver = solver
        self.models_: Dict[float, QuantileRegressor] = {}
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "QuantileLinearForecaster":
        self.feature_names_ = list(X_train.columns)
        self.models_ = {}

        for q in self.quantiles:
            model = QuantileRegressor(quantile=q, alpha=self.alpha, solver=self.solver)
            model.fit(X_train, y_train)
            self.models_[q] = model

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Model must be fitted before calling predict().")

        if 0.5 in self.models_:
            return self.models_[0.5].predict(X)

        # fallback: average available quantiles if median was not trained
        preds = np.column_stack([model.predict(X) for model in self.models_.values()])
        return preds.mean(axis=1)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if not self.models_:
            raise RuntimeError("Model must be fitted before calling predict_quantiles().")

        out: Dict[float, np.ndarray] = {}
        for q in quantiles:
            if q not in self.models_:
                raise ValueError(
                    f"Quantile {q} was not fitted. "
                    f"Available quantiles: {sorted(self.models_.keys())}"
                )
            out[q] = self.models_[q].predict(X)

        return out


# 5. Empirical residual quantile baseline

class ResidualIntervalLinearForecaster(BaseForecaster):
    """
    Linear regression point model + empirical residual quantile intervals.

    Fit a linear regression model on training data, then estimate residual
    quantiles from training residuals.

    At prediction time:
    - point forecast = linear regression prediction
    - q-forecast = point forecast + empirical residual quantile(q)

    This is a simple probabilistic baseline.
    """

    def __init__(self, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> None:
        self.quantiles = list(quantiles)
        self.model = LinearRegression()
        self.residual_quantiles_: Dict[float, float] = {}
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ResidualIntervalLinearForecaster":
        self.feature_names_ = list(X_train.columns)
        self.model.fit(X_train, y_train)

        fitted = self.model.predict(X_train)
        residuals = y_train.to_numpy(dtype=float) - fitted

        self.residual_quantiles_ = {
            q: float(np.quantile(residuals, q)) for q in self.quantiles
        }

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self.model.predict(X)

    def predict_quantiles(self, X: pd.DataFrame, quantiles: Sequence[float]) -> Dict[float, np.ndarray]:
        if self.feature_names_ is None:
            raise RuntimeError("Model must be fitted before calling predict_quantiles().")

        base_pred = self.model.predict(X)
        out: Dict[float, np.ndarray] = {}

        for q in quantiles:
            if q not in self.residual_quantiles_:
                raise ValueError(
                    f"Quantile {q} was not estimated during fit. "
                    f"Available quantiles: {sorted(self.residual_quantiles_.keys())}"
                )
            out[q] = base_pred + self.residual_quantiles_[q]

        return out


# Registry

def get_baseline_models() -> Dict[str, BaseForecaster]:
    """
    Convenient registry of baseline models.
    """
    return {
        "naive": NaiveForecaster(),
        "seasonal_naive_daily": SeasonalNaiveForecaster(seasonal_lag=144),
        "linear_regression": LinearRegressionForecaster(),
        "quantile_linear": QuantileLinearForecaster(quantiles=(0.1, 0.5, 0.9)),
        "residual_linear": ResidualIntervalLinearForecaster(quantiles=(0.1, 0.5, 0.9)),
    }


# Minimal self-test

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 500

    X = pd.DataFrame({
        "temp_c_lag_1": rng.normal(size=n),
        "temp_c_lag_6": rng.normal(size=n),
        "temp_c_lag_144": rng.normal(size=n),
        "pressure_mbar": rng.normal(size=n),
        "hour_sin": rng.normal(size=n),
        "hour_cos": rng.normal(size=n),
    })

    y = (
        0.7 * X["temp_c_lag_1"].to_numpy()
        + 0.2 * X["temp_c_lag_6"].to_numpy()
        + 0.1 * X["pressure_mbar"].to_numpy()
        + rng.normal(scale=0.2, size=n)
    )

    models = get_baseline_models()

    for name, model in models.items():
        print(f"\n=== {name} ===")
        model.fit(X, pd.Series(y))
        preds = model.predict(X[:5])
        print("Point preds:", preds)

        try:
            q_preds = model.predict_quantiles(X[:5], [0.1, 0.5, 0.9])
            print("Quantile keys:", q_preds.keys())
        except NotImplementedError:
            print("No quantile support.")