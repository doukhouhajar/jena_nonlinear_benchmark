from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from src.benchmark import BenchmarkConfig, leaderboard, run_benchmark, summarize_best_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Jena nonlinear benchmark experiments.")

    parser.add_argument(
        "--data-path",
        type=str,
        default="/Users/hajar/Documents/S5/jena_nonlinear_benchmark/jena_climate_2009_2016.csv",
        help="Path to the original Jena CSV file.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where metrics and forecasts will be saved.",
    )

    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["univariate", "multivariate"],
        choices=["univariate", "multivariate"],
        help="Tracks to run.",
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 6, 24],
        help="Forecast horizons to run.",
    )

    parser.add_argument(
        "--quantiles",
        nargs="+",
        type=float,
        default=[0.1, 0.5, 0.9],
        help="Quantiles to evaluate.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of model names to run.",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional name used to save run-specific output files.",
    )

    parser.add_argument(
        "--no-save-predictions",
        action="store_true",
        help="Do not save aggregate prediction files.",
    )

    parser.add_argument(
        "--save-per-run-predictions",
        action="store_true",
        help="Save one prediction file per (track, horizon, model).",
    )

    parser.add_argument(
        "--summary-metric",
        type=str,
        default="rmse",
        help="Metric to use in summary tables.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = BenchmarkConfig(
        data_path=args.data_path,
        target_col="temp_c",
        horizons=tuple(args.horizons),
        quantiles=tuple(args.quantiles),
        tracks=tuple(args.tracks),
        save_predictions=not args.no_save_predictions,
        output_dir=args.output_dir,
        model_names=tuple(args.models) if args.models is not None else None,
        save_per_run_predictions=args.save_per_run_predictions,
        run_name=args.run_name,
    )

    print("\n=== Benchmark configuration ===")
    print(f"Data path: {config.data_path}")
    print(f"Output dir: {config.output_dir}")
    print(f"Tracks: {config.tracks}")
    print(f"Horizons: {config.horizons}")
    print(f"Quantiles: {config.quantiles}")
    print(f"Models: {config.model_names if config.model_names is not None else 'ALL'}")
    print(f"Run name: {config.run_name}")
    print(f"Save predictions: {config.save_predictions}")
    print(f"Save per-run predictions: {config.save_per_run_predictions}")

    results_df, predictions_df = run_benchmark(config)

    print("\n=== Results preview ===")
    print(results_df.head())

    if not results_df.empty:
        try:
            best_df = summarize_best_models(
                results_df=results_df,
                metric=args.summary_metric,
                split="val",
            )
            print(f"\n=== Best models by validation {args.summary_metric} ===")
            print(best_df)
        except Exception as e:
            print(f"\nCould not compute best-model summary: {e}")

        try:
            for track in config.tracks:
                for horizon in config.horizons:
                    board = leaderboard(
                        results_df=results_df,
                        metric=args.summary_metric,
                        split="val",
                        track=track,
                        horizon=horizon,
                    )
                    if not board.empty:
                        print(
                            f"\n=== Leaderboard | track={track} | horizon={horizon} | metric={args.summary_metric} ==="
                        )
                        print(board.head(10))
        except Exception as e:
            print(f"\nCould not compute leaderboard: {e}")

    metrics_dir = Path(config.output_dir) / "metrics"
    forecasts_dir = Path(config.output_dir) / "forecasts"

    generic_metrics_path = metrics_dir / "benchmark_results.csv"
    generic_forecasts_path = forecasts_dir / "benchmark_predictions.csv"

    print("\n=== Saved files ===")
    print(f"Latest metrics: {generic_metrics_path}")
    if config.save_predictions:
        print(f"Latest predictions: {generic_forecasts_path}")

    if config.run_name is not None:
        named_metrics_path = metrics_dir / f"benchmark_results_{config.run_name}.csv"
        print(f"Named metrics: {named_metrics_path}")

        if config.save_predictions:
            named_forecasts_path = forecasts_dir / f"benchmark_predictions_{config.run_name}.csv"
            print(f"Named predictions: {named_forecasts_path}")


if __name__ == "__main__":
    main()