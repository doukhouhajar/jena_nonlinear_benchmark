# Jena nonlinear benchmark

This project benchmarks nonlinear time series and machine learning models for temperature forecasting on the Jena Climate dataset.

## Objective

The goal is to compare several forecasting approaches for short-term regression on climate time series, using air temperature as the target variable and evaluating both point and probabilistic predictions.

## Dataset

The experiments are based on the Jena Climate dataset, which contains weather observations recorded every 10 minutes between 2009 and 2016.

## Models used

The benchmark includes three families of models:

### Baselines
- Naive persistence
- Seasonal naive
- Linear regression
- Quantile linear regression
- Linear regression with residual-based intervals

### Univariate nonlinear models
- TAR
- SETAR
- STAR
- Markov-switching autoregression
- AR-GARCH

### Multivariate machine learning models
- Decision tree
- Random forest
- Extra trees
- Gradient boosting
- Quantile gradient boosting
- KNN regression
- Kernel regression

## Evaluation

Models are evaluated at different forecasting horizons using:
- MAE
- RMSE
- Pinball loss
- Prediction interval coverage
- Interval score

## Project structure

- `src/`: preprocessing, models, metrics, benchmarking utilities
- `scripts/`: experiment running and plotting scripts
- `outputs/`: saved metrics, predictions, and figures

## Usage

Run experiments with:

```bash
python -m scripts.run_benchmark