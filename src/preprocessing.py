from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# Configuration
DEFAULT_TARGET_ORIGINAL = "T (degC)"
DEFAULT_DATETIME_COL = "Date Time"
DEFAULT_HORIZONS = [1, 6, 24]
RENAME_MAP = {
    "Date Time": "date_time",
    "p (mbar)": "pressure_mbar",
    "T (degC)": "temp_c",
    "Tpot (K)": "temp_k",
    "Tdew (degC)": "dewpoint_c",
    "rh (%)": "rel_humidity",
    "VPmax (mbar)": "vpmax_mbar",
    "VPact (mbar)": "vpact_mbar",
    "VPdef (mbar)": "vpdef_mbar",
    "sh (g/kg)": "spec_humidity",
    "H2OC (mmol/mol)": "h2oc_mmol_mol",
    "rho (g/m**3)": "air_density",
    "wv (m/s)": "wind_speed",
    "max. wv (m/s)": "max_wind_speed",
    "wd (deg)": "wind_dir_deg",
}


# Data containers
@dataclass
class DataSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

@dataclass
class SupervisedSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


# Core loading and cleaning
def load_jena_data(
    csv_path: str | Path,
    rename_columns: bool = True,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    if rename_columns:
        df = df.rename(columns=RENAME_MAP)

    dt_col = "date_time" if rename_columns else DEFAULT_DATETIME_COL

    df[dt_col] = pd.to_datetime(
        df[dt_col],
        format="%d.%m.%Y %H:%M:%S",
        errors="coerce",
    )

    df = df.dropna(subset=[dt_col])

    if drop_duplicates:
        df = df.drop_duplicates()

    df = df.sort_values(dt_col).reset_index(drop=True)
    df = df.set_index(dt_col)

    return df


def basic_quality_report(df: pd.DataFrame) -> Dict[str, object]:
    time_diffs = df.index.to_series().diff().dropna()
    most_common_step = time_diffs.mode().iloc[0] if not time_diffs.empty else None

    return {
        "shape": df.shape,
        "n_missing_total": int(df.isna().sum().sum()),
        "missing_by_column": df.isna().sum().to_dict(),
        "duplicated_index": int(df.index.duplicated().sum()),
        "start": df.index.min(),
        "end": df.index.max(),
        "most_common_step": most_common_step,
    }


# Feature engineering
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["year"] = out.index.year
    out["month"] = out.index.month
    out["day"] = out.index.day
    out["hour"] = out.index.hour
    out["minute"] = out.index.minute
    out["dayofweek"] = out.index.dayofweek
    out["dayofyear"] = out.index.dayofyear
    out["weekofyear"] = out.index.isocalendar().week.astype(int)

    # Cyclic encodings
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)

    out["dayofweek_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dayofweek_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)

    out["dayofyear_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["dayofyear_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)

    return out


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: Sequence[int],
    prefix: Optional[str] = None,
) -> pd.DataFrame:
    out = df.copy()
    prefix = prefix or target_col

    for lag in lags:
        out[f"{prefix}_lag_{lag}"] = out[target_col].shift(lag)

    return out


def add_exogenous_lags(
    df: pd.DataFrame,
    exog_cols: Sequence[str],
    lags: Sequence[int],
) -> pd.DataFrame:
    out = df.copy()

    for col in exog_cols:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    return out


def add_future_target(
    df: pd.DataFrame,
    target_col: str,
    horizon: int,
    target_name: str = "y",
) -> pd.DataFrame:
    out = df.copy()
    out[target_name] = out[target_col].shift(-horizon)
    return out


# Splitting
def chronological_split(
    df: pd.DataFrame,
    train_end: str = "2014-12-31 23:59:59",
    val_end: str = "2015-12-31 23:59:59",
) -> DataSplit:
    train = df.loc[df.index <= train_end].copy()
    val = df.loc[(df.index > train_end) & (df.index <= val_end)].copy()
    test = df.loc[df.index > val_end].copy()

    return DataSplit(train=train, val=val, test=test)


# Track 1: univariate datasets

def make_univariate_supervised(
    df: pd.DataFrame,
    target_col: str = "temp_c",
    horizon: int = 1,
    lags: Sequence[int] = (1, 2, 3, 6, 12, 18, 24, 36, 72, 144),
) -> pd.DataFrame:
    out = df[[target_col]].copy()
    out = add_lag_features(out, target_col=target_col, lags=lags, prefix=target_col)
    out = add_future_target(out, target_col=target_col, horizon=horizon, target_name="y")
    out = out.dropna()

    return out


def get_univariate_split(
    df: pd.DataFrame,
    target_col: str = "temp_c",
    horizon: int = 1,
    lags: Sequence[int] = (1, 2, 3, 6, 12, 18, 24, 36, 72, 144),
    train_end: str = "2014-12-31 23:59:59",
    val_end: str = "2015-12-31 23:59:59",
) -> SupervisedSplit:
    supervised = make_univariate_supervised(
        df=df,
        target_col=target_col,
        horizon=horizon,
        lags=lags,
    )

    split = chronological_split(supervised, train_end=train_end, val_end=val_end)

    feature_cols = [c for c in supervised.columns if c != "y"]

    return SupervisedSplit(
        X_train=split.train[feature_cols],
        y_train=split.train["y"],
        X_val=split.val[feature_cols],
        y_val=split.val["y"],
        X_test=split.test[feature_cols],
        y_test=split.test["y"],
    )


# Track 2: multivariate 

def get_default_exogenous_columns(df: pd.DataFrame, target_col: str = "temp_c") -> List[str]:
    candidate_cols = [
        "pressure_mbar",
        "dewpoint_c",
        "rel_humidity",
        "vpmax_mbar",
        "vpact_mbar",
        "vpdef_mbar",
        "spec_humidity",
        "h2oc_mmol_mol",
        "air_density",
        "wind_speed",
        "max_wind_speed",
        "wind_dir_deg",
    ]

    return [c for c in candidate_cols if c in df.columns and c != target_col]


def make_multivariate_supervised(
    df: pd.DataFrame,
    target_col: str = "temp_c",
    horizon: int = 1,
    target_lags: Sequence[int] = (1, 2, 3, 6, 12, 18, 24, 36, 72, 144),
    exog_lags: Sequence[int] = (1, 6, 12, 36, 144),
    exog_cols: Optional[Sequence[str]] = None,
    use_calendar: bool = True,
    use_current_exog: bool = True,
) -> pd.DataFrame:
    out = df.copy()

    if use_calendar:
        out = add_calendar_features(out)

    if exog_cols is None:
        exog_cols = get_default_exogenous_columns(out, target_col=target_col)

    # target lags
    out = add_lag_features(out, target_col=target_col, lags=target_lags, prefix=target_col)

    # exogenous lags
    if exog_cols and len(exog_lags) > 0:
        out = add_exogenous_lags(out, exog_cols=exog_cols, lags=exog_lags)

    # future target
    out = add_future_target(out, target_col=target_col, horizon=horizon, target_name="y")

    feature_cols = []

    # current exogenous variables
    if use_current_exog:
        feature_cols.extend(list(exog_cols))

    # raw calendar features
    if use_calendar:
        feature_cols.extend([
            "month", "hour", "dayofweek", "dayofyear",
            "hour_sin", "hour_cos",
            "month_sin", "month_cos",
            "dayofweek_sin", "dayofweek_cos",
            "dayofyear_sin", "dayofyear_cos",
        ])

    # target lags
    feature_cols.extend([f"{target_col}_lag_{lag}" for lag in target_lags])

    # exogenous lags
    for col in exog_cols:
        for lag in exog_lags:
            feature_cols.append(f"{col}_lag_{lag}")

    keep_cols = [c for c in feature_cols if c in out.columns]
    keep_cols = list(dict.fromkeys(keep_cols))  # preserve order, remove duplicates

    supervised = out[keep_cols + ["y"]].dropna().copy()

    return supervised


def get_multivariate_split(
    df: pd.DataFrame,
    target_col: str = "temp_c",
    horizon: int = 1,
    target_lags: Sequence[int] = (1, 2, 3, 6, 12, 18, 24, 36, 72, 144),
    exog_lags: Sequence[int] = (1, 6, 12, 36, 144),
    exog_cols: Optional[Sequence[str]] = None,
    use_calendar: bool = True,
    use_current_exog: bool = True,
    train_end: str = "2014-12-31 23:59:59",
    val_end: str = "2015-12-31 23:59:59",
) -> SupervisedSplit:
    supervised = make_multivariate_supervised(
        df=df,
        target_col=target_col,
        horizon=horizon,
        target_lags=target_lags,
        exog_lags=exog_lags,
        exog_cols=exog_cols,
        use_calendar=use_calendar,
        use_current_exog=use_current_exog,
    )

    split = chronological_split(supervised, train_end=train_end, val_end=val_end)

    feature_cols = [c for c in supervised.columns if c != "y"]

    return SupervisedSplit(
        X_train=split.train[feature_cols],
        y_train=split.train["y"],
        X_val=split.val[feature_cols],
        y_val=split.val["y"],
        X_test=split.test[feature_cols],
        y_test=split.test["y"],
    )


# Convenience utilities
def load_and_prepare_base_dataframe(
    csv_path: str | Path,
) -> pd.DataFrame:
    return load_jena_data(csv_path=csv_path, rename_columns=True, drop_duplicates=True)


def build_all_horizon_datasets(
    df: pd.DataFrame,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    target_col: str = "temp_c",
) -> Dict[str, Dict[int, SupervisedSplit]]:
    datasets = {
        "univariate": {},
        "multivariate": {},
    }

    for h in horizons:
        datasets["univariate"][h] = get_univariate_split(
            df=df,
            target_col=target_col,
            horizon=h,
        )

        datasets["multivariate"][h] = get_multivariate_split(
            df=df,
            target_col=target_col,
            horizon=h,
        )

    return datasets


if __name__ == "__main__":
    DATA_PATH = "/Users/hajar/Documents/S5/jena_nonlinear_benchmark/jena_climate_2009_2016.csv"

    df = load_and_prepare_base_dataframe(DATA_PATH)

    print("Base dataframe shape:", df.shape)
    print("Columns:", df.columns.tolist())

    report = basic_quality_report(df)
    print("\nQuality report:")
    for k, v in report.items():
        print(f"{k}: {v}")

    all_sets = build_all_horizon_datasets(df, horizons=[1, 6, 24], target_col="temp_c")

    print("\nSanity check on generated datasets:")
    for track_name, track_sets in all_sets.items():
        print(f"\nTrack: {track_name}")
        for h, split in track_sets.items():
            print(
                f"  Horizon {h}: "
                f"X_train={split.X_train.shape}, y_train={split.y_train.shape}, "
                f"X_val={split.X_val.shape}, y_val={split.y_val.shape}, "
                f"X_test={split.X_test.shape}, y_test={split.y_test.shape}"
            )