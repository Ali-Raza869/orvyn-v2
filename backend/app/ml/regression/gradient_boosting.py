
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class GradientBoostingRegressionError(Exception):
    """Raised when Gradient Boosting regression training fails."""


@dataclass
class GradientBoostingRegressionResult:
    model: GradientBoostingRegressor
    predictions: np.ndarray
    actual_values: np.ndarray
    feature_importances: dict[str, float]
    metrics: dict[str, float]
    feature_names: list[str]
    n_estimators: int
    learning_rate: float
    max_depth: int
    subsample: float


def train_gradient_boosting_regression(
    training_data: RegressionTrainingData,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    subsample: float = 1.0,
    loss: str = "squared_error",
    random_state: int = 42,
) -> GradientBoostingRegressionResult:

    if not isinstance(training_data, RegressionTrainingData):
        raise GradientBoostingRegressionError(
            "training_data must be a RegressionTrainingData object."
        )

    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, int)
        or n_estimators <= 0
    ):
        raise GradientBoostingRegressionError(
            "n_estimators must be a positive integer."
        )

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise GradientBoostingRegressionError(
            "learning_rate must be a finite positive number."
        )

    if (
        isinstance(max_depth, bool)
        or not isinstance(max_depth, int)
        or max_depth <= 0
    ):
        raise GradientBoostingRegressionError(
            "max_depth must be a positive integer."
        )

    if (
        isinstance(min_samples_split, bool)
        or not isinstance(min_samples_split, int)
        or min_samples_split < 2
    ):
        raise GradientBoostingRegressionError(
            "min_samples_split must be an integer of at least 2."
        )

    if (
        isinstance(min_samples_leaf, bool)
        or not isinstance(min_samples_leaf, int)
        or min_samples_leaf < 1
    ):
        raise GradientBoostingRegressionError(
            "min_samples_leaf must be a positive integer."
        )

    if not np.isfinite(subsample) or not 0 < subsample <= 1:
        raise GradientBoostingRegressionError(
            "subsample must be greater than 0 and at most 1."
        )

    if loss not in {"squared_error", "absolute_error", "huber", "quantile"}:
        raise GradientBoostingRegressionError(
            "Unsupported Gradient Boosting loss function."
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise GradientBoostingRegressionError(
            "random_state must be an integer."
        )

    X_train = np.asarray(training_data.X_train, dtype=float)
    X_test = np.asarray(training_data.X_test, dtype=float)
    y_train = np.asarray(training_data.y_train, dtype=float).ravel()
    y_test = np.asarray(training_data.y_test, dtype=float).ravel()

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise GradientBoostingRegressionError(
            "Training and testing features must be two-dimensional."
        )

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise GradientBoostingRegressionError(
            "Training data must contain observations and features."
        )

    if X_test.shape[0] == 0:
        raise GradientBoostingRegressionError(
            "Testing data must contain observations."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise GradientBoostingRegressionError(
            "Training and testing feature counts do not match."
        )

    if len(y_train) != X_train.shape[0]:
        raise GradientBoostingRegressionError(
            "Training feature and target counts do not match."
        )

    if len(y_test) != X_test.shape[0]:
        raise GradientBoostingRegressionError(
            "Testing feature and target counts do not match."
        )

    if not all(
        np.isfinite(array).all()
        for array in (X_train, X_test, y_train, y_test)
    ):
        raise GradientBoostingRegressionError(
            "Training and testing data must contain only finite values."
        )

    feature_names = list(training_data.feature_names)

    if len(feature_names) != X_train.shape[1]:
        raise GradientBoostingRegressionError(
            "Feature names do not match the number of input features."
        )

    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        loss=loss,
        random_state=random_state,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    feature_importances = {
        feature: float(importance)
        for feature, importance in zip(
            feature_names,
            model.feature_importances_,
        )
    }

    mse = mean_squared_error(y_test, predictions)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, predictions)),
    }

    return GradientBoostingRegressionResult(
        model=model,
        predictions=predictions,
        actual_values=y_test,
        feature_importances=feature_importances,
        metrics=metrics,
        feature_names=feature_names,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
    )
