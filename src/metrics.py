from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# Helpers
def _to_numpy_1d(x) -> np.ndarray:
    if isinstance(x, (pd.Series, pd.Index)):
        arr = x.to_numpy()
    elif isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise ValueError("Expected a 1-column DataFrame or a 1D structure.")
        arr = x.iloc[:, 0].to_numpy()
    else:
        arr = np.asarray(x)

    arr = np.asarray(arr, dtype=float).reshape(-1)
    return arr


def _validate_same_length(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    y_true = _to_numpy_1d(y_true)
    y_pred = _to_numpy_1d(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has length {len(y_true)}, "
            f"but y_pred has length {len(y_pred)}."
        )

    return y_true, y_pred


def _drop_nan_pairs(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = _validate_same_length(y_true, y_pred)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return y_true[mask], y_pred[mask]


def _validate_quantile(q: float) -> None:
    if not (0.0 < q < 1.0):
        raise ValueError(f"Quantile q must be in (0, 1). Got {q}.")


# Point forecast metrics

def mae(y_true, y_pred) -> float:
    y_true, y_pred = _drop_nan_pairs(y_true, y_pred)
    if len(y_true) == 0:
        return np.nan
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true, y_pred) -> float:
    y_true, y_pred = _drop_nan_pairs(y_true, y_pred)
    if len(y_true) == 0:
        return np.nan
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred) -> float:
    val = mse(y_true, y_pred)
    return float(np.sqrt(val)) if not np.isnan(val) else np.nan


# Quantile / probabilistic metrics

def pinball_loss(y_true, y_pred_q, q: float) -> float:
    _validate_quantile(q)
    y_true, y_pred_q = _drop_nan_pairs(y_true, y_pred_q)

    if len(y_true) == 0:
        return np.nan

    error = y_true - y_pred_q
    loss = np.maximum(q * error, (q - 1.0) * error)
    return float(np.mean(loss))


def mean_pinball_loss(
    y_true,
    quantile_predictions: Mapping[float, np.ndarray],
    quantiles: Optional[Sequence[float]] = None,
) -> float:
    if quantiles is None:
        quantiles = sorted(quantile_predictions.keys())

    losses = []
    for q in quantiles:
        if q not in quantile_predictions:
            raise KeyError(f"Quantile {q} missing from quantile_predictions.")
        losses.append(pinball_loss(y_true, quantile_predictions[q], q))

    if len(losses) == 0:
        return np.nan

    return float(np.mean(losses))


def empirical_coverage(y_true, lower, upper) -> float:
    y_true = _to_numpy_1d(y_true)
    lower = _to_numpy_1d(lower)
    upper = _to_numpy_1d(upper)

    if not (len(y_true) == len(lower) == len(upper)):
        raise ValueError("y_true, lower, and upper must have the same length.")

    mask = ~(np.isnan(y_true) | np.isnan(lower) | np.isnan(upper))
    y_true = y_true[mask]
    lower = lower[mask]
    upper = upper[mask]

    if len(y_true) == 0:
        return np.nan

    covered = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(covered))


def interval_width(lower, upper) -> float:
    lower = _to_numpy_1d(lower)
    upper = _to_numpy_1d(upper)

    if len(lower) != len(upper):
        raise ValueError("lower and upper must have the same length.")

    mask = ~(np.isnan(lower) | np.isnan(upper))
    lower = lower[mask]
    upper = upper[mask]

    if len(lower) == 0:
        return np.nan

    return float(np.mean(upper - lower))

# Miscoverage = 1 - empirical coverage
def interval_miscoverage(y_true, lower, upper) -> float:
    cov = empirical_coverage(y_true, lower, upper)
    return float(1.0 - cov) if not np.isnan(cov) else np.nan


def interval_score(y_true, lower, upper, alpha: float) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1). Got {alpha}.")

    y_true = _to_numpy_1d(y_true)
    lower = _to_numpy_1d(lower)
    upper = _to_numpy_1d(upper)

    if not (len(y_true) == len(lower) == len(upper)):
        raise ValueError("y_true, lower, and upper must have the same length.")

    mask = ~(np.isnan(y_true) | np.isnan(lower) | np.isnan(upper))
    y_true = y_true[mask]
    lower = lower[mask]
    upper = upper[mask]

    if len(y_true) == 0:
        return np.nan

    width = upper - lower
    below_penalty = (2.0 / alpha) * (lower - y_true) * (y_true < lower)
    above_penalty = (2.0 / alpha) * (y_true - upper) * (y_true > upper)

    score = width + below_penalty + above_penalty
    return float(np.mean(score))


# Quantile collections / interval helpers

def quantile_losses_dict(
    y_true,
    quantile_predictions: Mapping[float, np.ndarray],
    quantiles: Optional[Sequence[float]] = None,
    prefix: str = "pinball_q",
) -> Dict[str, float]:
    if quantiles is None:
        quantiles = sorted(quantile_predictions.keys())

    out = {}
    for q in quantiles:
        if q not in quantile_predictions:
            raise KeyError(f"Quantile {q} missing from quantile_predictions.")
        out[f"{prefix}{q}"] = pinball_loss(y_true, quantile_predictions[q], q)
    return out


def prediction_interval_from_quantiles(
    quantile_predictions: Mapping[float, np.ndarray],
    lower_q: float,
    upper_q: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if lower_q not in quantile_predictions:
        raise KeyError(f"Missing lower quantile {lower_q}.")
    if upper_q not in quantile_predictions:
        raise KeyError(f"Missing upper quantile {upper_q}.")
    if lower_q >= upper_q:
        raise ValueError("lower_q must be strictly less than upper_q.")

    lower = _to_numpy_1d(quantile_predictions[lower_q])
    upper = _to_numpy_1d(quantile_predictions[upper_q])

    if len(lower) != len(upper):
        raise ValueError("Lower and upper quantile prediction arrays must have same length.")

    return lower, upper


def evaluate_prediction_interval(
    y_true,
    lower,
    upper,
    nominal_coverage: Optional[float] = None,
    prefix: str = "",
) -> Dict[str, float]:
    out = {
        f"{prefix}coverage": empirical_coverage(y_true, lower, upper),
        f"{prefix}interval_width": interval_width(lower, upper),
        f"{prefix}miscoverage": interval_miscoverage(y_true, lower, upper),
    }

    if nominal_coverage is not None:
        observed = out[f"{prefix}coverage"]
        out[f"{prefix}calibration_error"] = (
            float(abs(observed - nominal_coverage)) if not np.isnan(observed) else np.nan
        )

    return out


# Full benchmark helpers

def evaluate_point_forecast(
    y_true,
    y_pred,
    prefix: str = "",
) -> Dict[str, float]:
    return {
        f"{prefix}mae": mae(y_true, y_pred),
        f"{prefix}mse": mse(y_true, y_pred),
        f"{prefix}rmse": rmse(y_true, y_pred),
    }


def evaluate_quantile_forecasts(
    y_true,
    quantile_predictions: Mapping[float, np.ndarray],
    quantiles: Optional[Sequence[float]] = None,
    point_quantile: Optional[float] = 0.5,
    interval_pairs: Optional[Sequence[Tuple[float, float]]] = ((0.1, 0.9),),
    prefix: str = "",
) -> Dict[str, float]:
    if quantiles is None:
        quantiles = sorted(quantile_predictions.keys())

    out: Dict[str, float] = {}

    # Pinball losses
    for q in quantiles:
        out[f"{prefix}pinball_q{q}"] = pinball_loss(y_true, quantile_predictions[q], q)

    out[f"{prefix}mean_pinball"] = mean_pinball_loss(
        y_true=y_true,
        quantile_predictions=quantile_predictions,
        quantiles=quantiles,
    )

    # Point metrics from median / central quantile if available
    if point_quantile is not None and point_quantile in quantile_predictions:
        point_pred = quantile_predictions[point_quantile]
        out.update(evaluate_point_forecast(y_true, point_pred, prefix=prefix))

    # Interval metrics
    if interval_pairs is not None:
        for lower_q, upper_q in interval_pairs:
            lower, upper = prediction_interval_from_quantiles(
                quantile_predictions=quantile_predictions,
                lower_q=lower_q,
                upper_q=upper_q,
            )

            nominal = upper_q - lower_q
            interval_prefix = f"{prefix}interval_{lower_q}_{upper_q}_"

            out.update(
                evaluate_prediction_interval(
                    y_true=y_true,
                    lower=lower,
                    upper=upper,
                    nominal_coverage=nominal,
                    prefix=interval_prefix,
                )
            )

            alpha = 1.0 - nominal
            out[f"{interval_prefix}score"] = interval_score(
                y_true=y_true,
                lower=lower,
                upper=upper,
                alpha=alpha,
            )

    return out


def benchmark_row(
    model_name: str,
    horizon: int,
    split_name: str,
    y_true,
    y_pred_point=None,
    quantile_predictions: Optional[Mapping[float, np.ndarray]] = None,
    extra_info: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "model": model_name,
        "horizon": horizon,
        "split": split_name,
        "n_obs": len(_to_numpy_1d(y_true)),
    }

    if extra_info is not None:
        row.update(extra_info)

    if y_pred_point is not None:
        row.update(evaluate_point_forecast(y_true, y_pred_point))

    if quantile_predictions is not None:
        row.update(
            evaluate_quantile_forecasts(
                y_true=y_true,
                quantile_predictions=quantile_predictions,
                quantiles=sorted(quantile_predictions.keys()),
                point_quantile=0.5 if 0.5 in quantile_predictions else None,
                interval_pairs=((0.1, 0.9),),
            )
        )

    return row


def rows_to_dataframe(rows: Sequence[Dict[str, object]]) -> pd.DataFrame:
    if len(rows) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    preferred_order = [
        "model",
        "horizon",
        "split",
        "n_obs",
        "mae",
        "mse",
        "rmse",
        "pinball_q0.1",
        "pinball_q0.5",
        "pinball_q0.9",
        "mean_pinball",
        "interval_0.1_0.9_coverage",
        "interval_0.1_0.9_interval_width",
        "interval_0.1_0.9_miscoverage",
        "interval_0.1_0.9_calibration_error",
        "interval_0.1_0.9_score",
    ]

    cols_existing = [c for c in preferred_order if c in df.columns]
    cols_remaining = [c for c in df.columns if c not in cols_existing]

    return df[cols_existing + cols_remaining]



# test
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    y_true = rng.normal(loc=10.0, scale=2.0, size=1000)
    y_pred = y_true + rng.normal(loc=0.0, scale=0.5, size=1000)

    q_preds = {
        0.1: y_pred - 1.2,
        0.5: y_pred,
        0.9: y_pred + 1.2,
    }

    print("Point metrics:")
    print(evaluate_point_forecast(y_true, y_pred))

    print("\nQuantile metrics:")
    result = evaluate_quantile_forecasts(y_true, q_preds, interval_pairs=((0.1, 0.9),))
    for k, v in result.items():
        print(f"{k}: {v}")

    print("\nBenchmark row:")
    row = benchmark_row(
        model_name="dummy_model",
        horizon=1,
        split_name="test",
        y_true=y_true,
        y_pred_point=y_pred,
        quantile_predictions=q_preds,
    )
    for k, v in row.items():
        print(f"{k}: {v}")