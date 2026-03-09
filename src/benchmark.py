from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import time

from src.metrics import benchmark_row, rows_to_dataframe
from src.models.baseline import BaseForecaster, ForecastOutput, get_baseline_models
from src.models.multivariate_ml import get_multivariate_ml_models
from src.models.univariate_nonlinear import get_univariate_nonlinear_models
from src.preprocessing import (
    SupervisedSplit,
    get_multivariate_split,
    get_univariate_split,
    load_and_prepare_base_dataframe,
)


# Config containers

@dataclass
class BenchmarkConfig:
    data_path: str
    target_col: str = "temp_c"
    horizons: Sequence[int] = (1, 6, 24)
    quantiles: Sequence[float] = (0.1, 0.5, 0.9)
    tracks: Sequence[str] = ("univariate", "multivariate")
    save_predictions: bool = True
    output_dir: str = "outputs"

    # Optional filtering
    model_names: Optional[Sequence[str]] = None

    # Save one forecast file per run combination as well
    save_per_run_predictions: bool = False

    # Optional run name for saving run-specific files
    run_name: Optional[str] = None


# Model registries and compatibility

BASELINE_MODEL_NAMES = {
    "naive",
    "seasonal_naive_daily",
    "linear_regression",
    "quantile_linear",
    "residual_linear",
}

UNIVARIATE_MODEL_NAMES = {
    "markov_switching_ar_2regime",
    "tar_lag1",
    "setar_lag1",
    "star_lag1",
    "ar_garch_11",
}

MULTIVARIATE_MODEL_NAMES = {
    "knn_20",
    "kernel_regression_bw1",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "quantile_gb",
    "svr_rbf",
    "mlp",
}


def get_all_models() -> Dict[str, BaseForecaster]:
    """
    Merge all model registries into one dictionary.
    """
    models: Dict[str, BaseForecaster] = {}
    models.update(get_baseline_models())
    models.update(get_univariate_nonlinear_models())
    models.update(get_multivariate_ml_models())
    return models


def is_model_compatible_with_track(model_name: str, track: str) -> bool:
    """
    Track compatibility rules.

    - baselines: both tracks
    - univariate nonlinear models: univariate only
    - multivariate ML models: multivariate only
    """
    if model_name in BASELINE_MODEL_NAMES:
        return True

    if track == "univariate" and model_name in UNIVARIATE_MODEL_NAMES:
        return True

    if track == "multivariate" and model_name in MULTIVARIATE_MODEL_NAMES:
        return True

    return False


# Dataset preparation

def prepare_split_for_track(
    df: pd.DataFrame,
    track: str,
    horizon: int,
    target_col: str = "temp_c",
) -> SupervisedSplit:
    """
    Build the supervised split for a given track and horizon.
    """
    if track == "univariate":
        return get_univariate_split(
            df=df,
            target_col=target_col,
            horizon=horizon,
        )

    if track == "multivariate":
        return get_multivariate_split(
            df=df,
            target_col=target_col,
            horizon=horizon,
        )

    raise ValueError(f"Unknown track '{track}'. Expected 'univariate' or 'multivariate'.")


# Prediction helpers

def _safe_predict_with_quantiles(
    model: BaseForecaster,
    X: pd.DataFrame,
    quantiles: Sequence[float],
) -> ForecastOutput:
    """
    Predict point forecasts and, if supported, quantile forecasts.
    """
    y_pred = model.predict(X)

    quantile_preds = None
    try:
        quantile_preds = model.predict_quantiles(X, quantiles)
    except NotImplementedError:
        quantile_preds = None
    except ValueError:
        quantile_preds = None
    except AttributeError:
        quantile_preds = None

    return ForecastOutput(y_pred=y_pred, quantiles=quantile_preds)


def make_prediction_frame(
    index: pd.Index,
    y_true,
    output: ForecastOutput,
    model_name: str,
    track: str,
    split_name: str,
    horizon: int,
) -> pd.DataFrame:
    """
    Convert predictions into a tidy DataFrame.
    """
    df_pred = pd.DataFrame(
        {
            "date_time": index,
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(output.y_pred, dtype=float),
            "model": model_name,
            "track": track,
            "split": split_name,
            "horizon": horizon,
        }
    )

    if output.quantiles is not None:
        for q, pred in output.quantiles.items():
            df_pred[f"q_{q}"] = np.asarray(pred, dtype=float)

    return df_pred


# Core evaluation

def evaluate_model_on_split(
    model_name: str,
    model: BaseForecaster,
    split: SupervisedSplit,
    split_name: str,
    horizon: int,
    track: str,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """
    Evaluate one fitted model on one split (validation or test).
    """
    if split_name == "val":
        X = split.X_val
        y = split.y_val
    elif split_name == "test":
        X = split.X_test
        y = split.y_test
    else:
        raise ValueError("split_name must be either 'val' or 'test'.")

    output = _safe_predict_with_quantiles(model, X, quantiles)

    row = benchmark_row(
        model_name=model_name,
        horizon=horizon,
        split_name=split_name,
        y_true=y,
        y_pred_point=output.y_pred,
        quantile_predictions=output.quantiles,
        extra_info={"track": track},
    )

    pred_df = make_prediction_frame(
        index=X.index,
        y_true=y,
        output=output,
        model_name=model_name,
        track=track,
        split_name=split_name,
        horizon=horizon,
    )

    return row, pred_df


def run_single_model_benchmark(
    model_name: str,
    model: BaseForecaster,
    split: SupervisedSplit,
    horizon: int,
    track: str,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> Tuple[List[Dict[str, object]], List[pd.DataFrame]]:
    """
    Fit the model on training data, then evaluate on val and test.
    """
    model.fit(split.X_train, split.y_train)

    rows: List[Dict[str, object]] = []
    pred_frames: List[pd.DataFrame] = []

    for split_name in ("val", "test"):
        row, pred_df = evaluate_model_on_split(
            model_name=model_name,
            model=model,
            split=split,
            split_name=split_name,
            horizon=horizon,
            track=track,
            quantiles=quantiles,
        )
        rows.append(row)
        pred_frames.append(pred_df)

    return rows, pred_frames


# Saving helpers

def save_benchmark_outputs(
    results_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    output_dir: str = "outputs",
    save_predictions: bool = True,
    run_name: Optional[str] = None,
) -> None:
    """
    Save benchmark outputs to disk.

    Always saves generic latest files:
    - benchmark_results.csv
    - benchmark_predictions.csv

    If run_name is provided, also saves:
    - benchmark_results_<run_name>.csv
    - benchmark_predictions_<run_name>.csv
    """
    output_path = Path(output_dir)
    metrics_dir = output_path / "metrics"
    forecasts_dir = output_path / "forecasts"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    # Latest generic results file
    latest_results_file = metrics_dir / "benchmark_results.csv"
    results_df.to_csv(latest_results_file, index=False)
    print(f"\nSaved benchmark results to: {latest_results_file}")

    # Named results file
    if run_name is not None:
        named_results_file = metrics_dir / f"benchmark_results_{run_name}.csv"
        results_df.to_csv(named_results_file, index=False)
        print(f"Saved named benchmark results to: {named_results_file}")

    if save_predictions and not predictions_df.empty:
        # Latest generic predictions file
        latest_preds_file = forecasts_dir / "benchmark_predictions.csv"
        predictions_df.to_csv(latest_preds_file, index=False)
        print(f"Saved benchmark predictions to: {latest_preds_file}")

        # Named predictions file
        if run_name is not None:
            named_preds_file = forecasts_dir / f"benchmark_predictions_{run_name}.csv"
            predictions_df.to_csv(named_preds_file, index=False)
            print(f"Saved named benchmark predictions to: {named_preds_file}")


def save_per_run_prediction_file(
    pred_frames: List[pd.DataFrame],
    output_dir: str,
    model_name: str,
    track: str,
    horizon: int,
    run_name: Optional[str] = None,
) -> None:
    """
    Save predictions for one (model, track, horizon) run.
    """
    if not pred_frames:
        return

    output_path = Path(output_dir)
    forecasts_dir = output_path / "forecasts" / "by_run"
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    df_run = pd.concat(pred_frames, ignore_index=True)

    if run_name is not None:
        file_path = forecasts_dir / f"{run_name}_{track}_h{horizon}_{model_name}.csv"
    else:
        file_path = forecasts_dir / f"{track}_h{horizon}_{model_name}.csv"

    df_run.to_csv(file_path, index=False)


# Main benchmark runner

def run_benchmark(
    config: BenchmarkConfig,
    models: Optional[Mapping[str, BaseForecaster]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the benchmark across:
    - tracks
    - horizons
    - models

    Returns
    -------
    results_df : pd.DataFrame
        Aggregate metrics table.
    predictions_df : pd.DataFrame
        Tidy predictions table.
    """
    df = load_and_prepare_base_dataframe(config.data_path)

    if models is None:
        models = get_all_models()

    # Optional model filtering
    if config.model_names is not None:
        requested = set(config.model_names)
        available = set(models.keys())
        missing = requested - available
        if missing:
            raise ValueError(f"Requested models not found: {sorted(missing)}")
        models = {name: model for name, model in models.items() if name in requested}

    all_rows: List[Dict[str, object]] = []
    all_predictions: List[pd.DataFrame] = []

    for track in config.tracks:
        for horizon in config.horizons:
            split = prepare_split_for_track(
                df=df,
                track=track,
                horizon=horizon,
                target_col=config.target_col,
            )

            print(f"\n=== Track: {track} | Horizon: {horizon} ===")
            print(
                f"Train={split.X_train.shape}, Val={split.X_val.shape}, Test={split.X_test.shape}"
            )

            for model_name, model in models.items():
                if not is_model_compatible_with_track(model_name, track):
                    print(f"Skipping incompatible model: {model_name} for track={track}")
                    continue

                print(f"Running model: {model_name}")
                start_time = time.time()

                try:
                    rows, pred_frames = run_single_model_benchmark(
                        model_name=model_name,
                        model=model,
                        split=split,
                        horizon=horizon,
                        track=track,
                        quantiles=config.quantiles,
                    )

                    elapsed = time.time() - start_time
                    print(f"Finished model: {model_name} in {elapsed:.2f} seconds")

                    all_rows.extend(rows)
                    all_predictions.extend(pred_frames)

                    if config.save_per_run_predictions:
                        save_per_run_prediction_file(
                            pred_frames=pred_frames,
                            output_dir=config.output_dir,
                            model_name=model_name,
                            track=track,
                            horizon=horizon,
                            run_name=config.run_name,
                        )

                except Exception as e:
                    print(f"[ERROR] model={model_name}, track={track}, horizon={horizon}: {e}")

                    error_row = {
                        "model": model_name,
                        "track": track,
                        "horizon": horizon,
                        "split": "error",
                        "n_obs": np.nan,
                        "error": str(e),
                    }
                    all_rows.append(error_row)

    results_df = rows_to_dataframe(all_rows)
    predictions_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()

    save_benchmark_outputs(
        results_df=results_df,
        predictions_df=predictions_df,
        output_dir=config.output_dir,
        save_predictions=config.save_predictions,
        run_name=config.run_name,
    )

    return results_df, predictions_df


# Filtering / summaries

def summarize_best_models(
    results_df: pd.DataFrame,
    metric: str = "rmse",
    split: str = "val",
) -> pd.DataFrame:
    """
    Return the best model per (track, horizon) according to a chosen metric.
    Lower is assumed to be better.
    """
    if results_df.empty:
        return pd.DataFrame()

    df = results_df.copy()
    df = df[df["split"] == split].copy()

    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in results columns.")

    df = df.dropna(subset=[metric])

    best_rows = []
    for (track, horizon), group in df.groupby(["track", "horizon"]):
        best_idx = group[metric].idxmin()
        best_rows.append(df.loc[best_idx])

    return pd.DataFrame(best_rows).reset_index(drop=True)


def leaderboard(
    results_df: pd.DataFrame,
    metric: str = "rmse",
    split: str = "val",
    track: Optional[str] = None,
    horizon: Optional[int] = None,
) -> pd.DataFrame:
    """
    Return a sorted leaderboard view.
    """
    if results_df.empty:
        return pd.DataFrame()

    df = results_df.copy()
    df = df[df["split"] == split].copy()

    if track is not None:
        df = df[df["track"] == track]

    if horizon is not None:
        df = df[df["horizon"] == horizon]

    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in results columns.")

    return df.sort_values(metric, ascending=True).reset_index(drop=True)


# Example main

if __name__ == "__main__":
    config = BenchmarkConfig(
        data_path="/Users/hajar/Documents/S5/jena_nonlinear_benchmark/jena_climate_2009_2016.csv",
        target_col="temp_c",
        horizons=(1, 6, 24),
        quantiles=(0.1, 0.5, 0.9),
        tracks=("univariate", "multivariate"),
        save_predictions=True,
        output_dir="outputs",
        model_names=None,  # or e.g. ("naive", "random_forest", "tar_lag1")
        save_per_run_predictions=False,
        run_name=None,
    )

    results_df, predictions_df = run_benchmark(config)

    print("\n=== Benchmark results head ===")
    print(results_df.head())

    print("\n=== Best models by validation RMSE ===")
    print(summarize_best_models(results_df, metric="rmse", split="val"))

    print("\n=== Validation leaderboard for horizon 1, multivariate ===")
    print(
        leaderboard(
            results_df,
            metric="rmse",
            split="val",
            track="multivariate",
            horizon=1,
        ).head(10)
    )