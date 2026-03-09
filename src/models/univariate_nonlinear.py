from __future__ import annotations

from typing import Dict

from src.models.arch_garch import ARGARCHForecaster
from src.models.markov_switching import MarkovSwitchingARForecaster
from src.models.setar import SETARForecaster
from src.models.star import STARForecaster
from src.models.tar import TARForecaster


def get_univariate_nonlinear_models() -> Dict[str, object]:
    return {
        "markov_switching_ar_2regime": MarkovSwitchingARForecaster(
            k_regimes=2,
            order=1,
            trend="c",
            switching_ar=True,
            switching_variance=True,
        ),
        "tar_lag1": TARForecaster(
            threshold_lag=1,
            target_prefix="temp_c",
        ),
        "setar_lag1": SETARForecaster(
            threshold_lag=1,
            target_prefix="temp_c",
        ),
        "star_lag1": STARForecaster(
            threshold_lag=1,
            target_prefix="temp_c",
            gamma_init=1.0,
        ),
        "ar_garch_11": ARGARCHForecaster(
            p=1,
            q=1,
            dist="normal",
        ),
    }