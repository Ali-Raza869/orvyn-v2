
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class DecisionTreeRegressionError(Exception):
    """Raised when Decision Tree regression training fails."""


@dataclass
class DecisionTreeRegressionResult:
    model: DecisionTreeRegressor
    predictions: np.ndarray
    actual_values: np.ndarray
    feature_importances: dict[str, float]
    metrics: dict[str, float]
    feature_names: list[str]
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int


def train_decision_tree_regression(
    training_data: RegressionTrainingData,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    criterion: str = "squared_error",
    random_state: int = 42,
) -> DecisionTreeRegressionResult:

    if not isinstance(training_data, RegressionTrainingData):
        raise DecisionTreeRegressionError(
            "training_data must be a RegressionTrainingData object."
        )

    if max_depth is not None:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth <= 0
        ):
            raise DecisionTreeRegressionError(
                "max_depth must be a positive integer or None."
            )

    if (
        isinstance(min_samples_split, bool)
        or not isinstance(min_samples_split, int)
        or min_samples_split < 2
    ):
        raise DecisionTreeRegressionError(
            "min_samples_split must be an integer of at least 2."
        )

    if (
        isinstance(min_samples_leaf, bool)
        or not isinstance(min_samples_leaf, int)
        or min_samples_leaf < 1
    ):
        raise DecisionTreeRegressionError(
            "min_samples_leaf must be a positive integer."
        )

    if criterion not in {"squared_error", "friedman_mse", "absolute_error", "poisson"}:
        raise DecisionTreeRegressionError(
            "Unsupported decision tree regression criterion."
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise DecisionTreeRegressionError(
            "random_state must be an integer."
        )

    X_train = np.asarray(training_data.X_train, dtype=float)
    X_test = np.asarray(training_data.X_test, dtype=float)
    y_train = np.asarray(training_data.y_train, dtype=float).ravel()
    y_test = np.asarray(training_data.y_test, dtype=float).ravel()

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise DecisionTreeRegressionError(
            "Training and testing features must be two-dimensional."
        )

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise DecisionTreeRegressionError(
            "Training data must contain observations and features."
        )

    if X_test.shape[0] == 0:
        raise DecisionTreeRegressionError(
            "Testing data must contain observations."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise DecisionTreeRegressionError(
            "Training and testing feature counts do not match."
        )

    if len(y_train) != X_train.shape[0]:
        raise DecisionTreeRegressionError(
            "Training feature and target counts do not match."
        )

    if len(y_test) != X_test.shape[0]:
        raise DecisionTreeRegressionError(
            "Testing feature and target counts do not match."
        )

    if not all(
        np.isfinite(array).all()
        for array in (X_train, X_test, y_train, y_test)
    ):
        raise DecisionTreeRegressionError(
            "Training and testing data must contain only finite values."
        )

    if criterion == "poisson" and np.any(y_train < 0):
        raise DecisionTreeRegressionError(
            "Poisson criterion requires non-negative target values."
        )

    feature_names = list(training_data.feature_names)

    if len(feature_names) != X_train.shape[1]:
        raise DecisionTreeRegressionError(
            "Feature names do not match the number of input features."
        )

    model = DecisionTreeRegressor(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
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

    return DecisionTreeRegressionResult(
        model=model,
        predictions=predictions,
        actual_values=y_test,
        feature_importances=feature_importances,
        metrics=metrics,
        feature_names=feature_names,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
