from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Loading

def load_results(metrics_path: str | Path) -> pd.DataFrame:
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    df = pd.read_csv(metrics_path)
    return df


def load_predictions(predictions_path: str | Path) -> pd.DataFrame:
    predictions_path = Path(predictions_path)
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    df = pd.read_csv(predictions_path)
    if "date_time" in df.columns:
        df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    return df


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# Helpers

def _filter_results(
    df: pd.DataFrame,
    split: str = "val",
    track: Optional[str] = None,
    horizon: Optional[int] = None,
    models: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = df.copy()

    if "split" in out.columns:
        out = out[out["split"] == split]

    if track is not None and "track" in out.columns:
        out = out[out["track"] == track]

    if horizon is not None and "horizon" in out.columns:
        out = out[out["horizon"] == horizon]

    if models is not None:
        out = out[out["model"].isin(models)]

    return out


def _filter_predictions(
    df: pd.DataFrame,
    split: str = "test",
    track: Optional[str] = None,
    horizon: Optional[int] = None,
    models: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = df.copy()

    if "split" in out.columns:
        out = out[out["split"] == split]

    if track is not None and "track" in out.columns:
        out = out[out["track"] == track]

    if horizon is not None and "horizon" in out.columns:
        out = out[out["horizon"] == horizon]

    if models is not None:
        out = out[out["model"].isin(models)]

    return out


def _sort_for_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in dataframe columns.")
    out = df.dropna(subset=[metric]).sort_values(metric, ascending=True).reset_index(drop=True)
    return out


def _save_fig(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _nominal_coverage_from_interval_col(col_name: str) -> Optional[float]:
    """
    Example:
        interval_0.1_0.9_coverage -> 0.8
    """
    if not col_name.startswith("interval_") or not col_name.endswith("_coverage"):
        return None

    middle = col_name[len("interval_") : -len("_coverage")]
    parts = middle.split("_")
    if len(parts) != 2:
        return None

    try:
        lower_q = float(parts[0])
        upper_q = float(parts[1])
    except ValueError:
        return None

    return upper_q - lower_q


# Metric bar plots

def plot_metric_bar(
    results_df: pd.DataFrame,
    metric: str,
    output_dir: Path,
    split: str = "val",
    track: Optional[str] = None,
    horizon: Optional[int] = None,
    models: Optional[Sequence[str]] = None,
    top_n: Optional[int] = None,
) -> None:
    df = _filter_results(
        results_df,
        split=split,
        track=track,
        horizon=horizon,
        models=models,
    )

    if df.empty or metric not in df.columns:
        return

    df = _sort_for_metric(df, metric)

    if top_n is not None:
        df = df.head(top_n)

    title_parts = [metric, f"split={split}"]
    if track is not None:
        title_parts.append(f"track={track}")
    if horizon is not None:
        title_parts.append(f"h={horizon}")

    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(df))))
    ax.barh(df["model"], df[metric])
    ax.set_title(" | ".join(title_parts))
    ax.set_xlabel(metric)
    ax.invert_yaxis()

    filename = f"{metric}_{split}"
    if track is not None:
        filename += f"_{track}"
    if horizon is not None:
        filename += f"_h{horizon}"
    filename += ".png"

    _save_fig(fig, output_dir, filename)


def plot_all_main_metrics(
    results_df: pd.DataFrame,
    output_dir: Path,
    split: str = "val",
    tracks: Sequence[str] = ("univariate", "multivariate"),
    horizons: Sequence[int] = (1, 6, 24),
    models: Optional[Sequence[str]] = None,
    top_n: Optional[int] = None,
) -> None:
    candidate_metrics = [
        "rmse",
        "mae",
        "mean_pinball",
        "interval_0.1_0.9_coverage",
        "interval_0.1_0.9_interval_width",
        "interval_0.1_0.9_score",
    ]

    existing_metrics = [m for m in candidate_metrics if m in results_df.columns]

    for track in tracks:
        for horizon in horizons:
            for metric in existing_metrics:
                plot_metric_bar(
                    results_df=results_df,
                    metric=metric,
                    output_dir=output_dir,
                    split=split,
                    track=track,
                    horizon=horizon,
                    models=models,
                    top_n=top_n,
                )


# Coverage calibration plot

def plot_coverage_calibration(
    results_df: pd.DataFrame,
    output_dir: Path,
    split: str = "val",
    tracks: Sequence[str] = ("univariate", "multivariate"),
    horizons: Sequence[int] = (1, 6, 24),
    models: Optional[Sequence[str]] = None,
) -> None:
    coverage_cols = [c for c in results_df.columns if c.startswith("interval_") and c.endswith("_coverage")]
    if not coverage_cols:
        return

    for track in tracks:
        for horizon in horizons:
            df = _filter_results(
                results_df,
                split=split,
                track=track,
                horizon=horizon,
                models=models,
            )
            if df.empty:
                continue

            for col in coverage_cols:
                nominal = _nominal_coverage_from_interval_col(col)
                if nominal is None or col not in df.columns:
                    continue

                tmp = df.dropna(subset=[col]).copy()
                if tmp.empty:
                    continue

                fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(tmp))))
                ax.barh(tmp["model"], tmp[col])
                ax.axvline(nominal, linestyle="--")
                ax.set_xlim(0, 1)
                ax.set_xlabel("Empirical coverage")
                ax.set_title(f"Coverage calibration | {col} | split={split} | track={track} | h={horizon}")
                ax.invert_yaxis()

                filename = f"coverage_calibration_{track}_h{horizon}_{col}.png"
                _save_fig(fig, output_dir, filename)


# Global comparison across horizons

def plot_metric_vs_horizon(
    results_df: pd.DataFrame,
    metric: str,
    output_dir: Path,
    split: str = "val",
    track: str = "multivariate",
    models: Optional[Sequence[str]] = None,
    max_models: int = 8,
) -> None:
    df = _filter_results(results_df, split=split, track=track, models=models)

    if df.empty or metric not in df.columns:
        return

    df = df.dropna(subset=[metric]).copy()
    if df.empty:
        return

    model_order = (
        df.groupby("model")[metric]
        .mean()
        .sort_values()
        .head(max_models)
        .index
        .tolist()
    )

    df = df[df["model"].isin(model_order)].copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name in model_order:
        sub = df[df["model"] == model_name].sort_values("horizon")
        ax.plot(sub["horizon"], sub[metric], marker="o", label=model_name)

    ax.set_title(f"{metric} vs horizon | split={split} | track={track}")
    ax.set_xlabel("Horizon")
    ax.set_ylabel(metric)
    ax.legend()
    filename = f"{metric}_vs_horizon_{split}_{track}.png"
    _save_fig(fig, output_dir, filename)


# Forecast plots

def plot_forecast_window(
    predictions_df: pd.DataFrame,
    output_dir: Path,
    split: str = "test",
    track: str = "multivariate",
    horizon: int = 1,
    models: Optional[Sequence[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    max_points: int = 1500,
    filename_suffix: str = "",
) -> None:
    df = _filter_predictions(
        predictions_df,
        split=split,
        track=track,
        horizon=horizon,
        models=models,
    )

    if df.empty:
        return

    if start is not None:
        df = df[df["date_time"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["date_time"] <= pd.to_datetime(end)]

    if df.empty:
        return

    df = df.sort_values("date_time")

    # keep manageable number of points
    if len(df["date_time"].unique()) > max_points:
        unique_times = np.sort(df["date_time"].dropna().unique())[:max_points]
        df = df[df["date_time"].isin(unique_times)]

    y_true_df = (
        df[["date_time", "y_true"]]
        .drop_duplicates(subset=["date_time"])
        .sort_values("date_time")
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(y_true_df["date_time"], y_true_df["y_true"], label="y_true")

    model_names = df["model"].dropna().unique().tolist()
    for model_name in model_names:
        sub = (
            df[df["model"] == model_name][["date_time", "y_pred"]]
            .drop_duplicates(subset=["date_time"])
            .sort_values("date_time")
        )
        ax.plot(sub["date_time"], sub["y_pred"], label=model_name)

    ax.set_title(f"Forecast window | split={split} | track={track} | h={horizon}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature")
    ax.legend()

    filename = f"forecast_window_{split}_{track}_h{horizon}"
    if filename_suffix:
        filename += f"_{filename_suffix}"
    filename += ".png"

    _save_fig(fig, output_dir, filename)


def plot_forecast_with_intervals(
    predictions_df: pd.DataFrame,
    output_dir: Path,
    model_name: str,
    split: str = "test",
    track: str = "multivariate",
    horizon: int = 1,
    start: Optional[str] = None,
    end: Optional[str] = None,
    max_points: int = 1000,
) -> None:
    df = _filter_predictions(
        predictions_df,
        split=split,
        track=track,
        horizon=horizon,
        models=[model_name],
    )

    if df.empty:
        return

    if start is not None:
        df = df[df["date_time"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["date_time"] <= pd.to_datetime(end)]

    if df.empty:
        return

    df = df.sort_values("date_time").drop_duplicates(subset=["date_time"])

    if len(df) > max_points:
        df = df.iloc[:max_points].copy()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["date_time"], df["y_true"], label="y_true")
    ax.plot(df["date_time"], df["y_pred"], label=f"{model_name}_pred")

    q_low = "q_0.1" if "q_0.1" in df.columns else None
    q_high = "q_0.9" if "q_0.9" in df.columns else None

    if q_low is not None and q_high is not None:
        ax.fill_between(
            df["date_time"],
            df[q_low],
            df[q_high],
            alpha=0.25,
            label="80% interval",
        )

    ax.set_title(f"Forecast + intervals | {model_name} | split={split} | track={track} | h={horizon}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature")
    ax.legend()

    filename = f"forecast_intervals_{model_name}_{split}_{track}_h{horizon}.png"
    _save_fig(fig, output_dir, filename)


# Argument parsing

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create plots from benchmark outputs.")

    parser.add_argument(
        "--metrics-path",
        type=str,
        default="outputs/metrics/benchmark_results.csv",
        help="Path to benchmark_results.csv",
    )

    parser.add_argument(
        "--predictions-path",
        type=str,
        default="outputs/forecasts/benchmark_predictions.csv",
        help="Path to benchmark_predictions.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/figures",
        help="Directory for generated figures.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Which split to use for metric plots.",
    )

    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["univariate", "multivariate"],
        choices=["univariate", "multivariate"],
        help="Tracks to plot.",
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 6, 24],
        help="Horizons to plot.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of models to plot.",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Maximum number of models shown in metric bar plots.",
    )

    parser.add_argument(
        "--forecast-track",
        type=str,
        default="multivariate",
        choices=["univariate", "multivariate"],
        help="Track for forecast window plots.",
    )

    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=1,
        help="Horizon for forecast window plots.",
    )

    parser.add_argument(
        "--forecast-models",
        nargs="+",
        default=None,
        help="Models to show in forecast window plots.",
    )

    parser.add_argument(
        "--forecast-start",
        type=str,
        default="2016-01-01",
        help="Forecast window start date.",
    )

    parser.add_argument(
        "--forecast-end",
        type=str,
        default="2016-01-07",
        help="Forecast window end date.",
    )

    parser.add_argument(
        "--interval-model",
        type=str,
        default=None,
        help="One model name for interval visualization.",
    )

    return parser.parse_args()


# Main

def main() -> None:
    args = parse_args()

    output_dir = ensure_dir(args.output_dir)

    results_df = load_results(args.metrics_path)

    print("Loaded results:", results_df.shape)

    plot_all_main_metrics(
        results_df=results_df,
        output_dir=output_dir,
        split=args.split,
        tracks=args.tracks,
        horizons=args.horizons,
        models=args.models,
        top_n=args.top_n,
    )

    plot_coverage_calibration(
        results_df=results_df,
        output_dir=output_dir,
        split=args.split,
        tracks=args.tracks,
        horizons=args.horizons,
        models=args.models,
    )

    for track in args.tracks:
        for metric in ["rmse", "mean_pinball"]:
            if metric in results_df.columns:
                plot_metric_vs_horizon(
                    results_df=results_df,
                    metric=metric,
                    output_dir=output_dir,
                    split=args.split,
                    track=track,
                    models=args.models,
                    max_models=min(args.top_n, 8),
                )

    predictions_path = Path(args.predictions_path)
    if predictions_path.exists():
        predictions_df = load_predictions(predictions_path)
        print("Loaded predictions:", predictions_df.shape)

        plot_forecast_window(
            predictions_df=predictions_df,
            output_dir=output_dir,
            split="test",
            track=args.forecast_track,
            horizon=args.forecast_horizon,
            models=args.forecast_models,
            start=args.forecast_start,
            end=args.forecast_end,
            max_points=1500,
            filename_suffix="main_window",
        )

        if args.interval_model is not None:
            plot_forecast_with_intervals(
                predictions_df=predictions_df,
                output_dir=output_dir,
                model_name=args.interval_model,
                split="test",
                track=args.forecast_track,
                horizon=args.forecast_horizon,
                start=args.forecast_start,
                end=args.forecast_end,
                max_points=1000,
            )

    print(f"\nPlots saved to: {output_dir}")


if __name__ == "__main__":
    main()