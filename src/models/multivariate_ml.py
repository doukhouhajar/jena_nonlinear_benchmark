from __future__ import annotations

from typing import Dict

from src.models.knn import KNNForecaster
from src.models.kernel_regression import KernelRegressionForecaster
from src.models.mlp import MLPForecaster
from src.models.quantile_boosting import QuantileGradientBoostingForecaster
from src.models.svr import SVRForecaster
from src.models.tree_based import (
    DecisionTreeForecaster,
    ExtraTreesForecaster,
    GradientBoostingForecaster,
    RandomForestForecaster,
)


def get_multivariate_ml_models() -> Dict[str, object]:
    return {
        "knn_20": KNNForecaster(
            n_neighbors=20,
            weights="distance",
        ),
        "kernel_regression_bw1": KernelRegressionForecaster(
            bandwidth=1.0,
            scale_features=True,
            max_train_size=8000,
        ),
        "decision_tree": DecisionTreeForecaster(
            max_depth=8,
            min_samples_leaf=20,
        ),
        "random_forest": RandomForestForecaster(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=42,
        ),
        "extra_trees": ExtraTreesForecaster(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingForecaster(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
        "quantile_gb": QuantileGradientBoostingForecaster(
            quantiles=(0.1, 0.5, 0.9),
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
        "svr_rbf": SVRForecaster(
            C=10.0,
            epsilon=0.1,
            gamma="scale",
        ),
        "mlp": MLPForecaster(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=300,
            random_state=42,
        ),
    } 