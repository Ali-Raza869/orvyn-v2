
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class RandomForestRegressionError(Exception):
    """Raised when Random Forest regression training fails."""


@dataclass
class RandomForestRegressionResult:
    model: RandomForestRegressor
    predictions: np.ndarray
    actual_values: np.ndarray
    feature_importances: dict[str, float]
    metrics: dict[str, float]
    feature_names: list[str]
    n_estimators: int
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int


def train_random_forest_regression(
    training_data: RegressionTrainingData,
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: float | int | str | None = 1.0,
    bootstrap: bool = True,
    random_state: int = 42,
    n_jobs: int | None = -1,
) -> RandomForestRegressionResult:

    if not isinstance(training_data, RegressionTrainingData):
        raise RandomForestRegressionError(
            "training_data must be a RegressionTrainingData object."
        )

    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, int)
        or n_estimators <= 0
    ):
        raise RandomForestRegressionError(
            "n_estimators must be a positive integer."
        )

    if max_depth is not None:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth <= 0
        ):
            raise RandomForestRegressionError(
                "max_depth must be a positive integer or None."
            )

    if (
        isinstance(min_samples_split, bool)
        or not isinstance(min_samples_split, int)
        or min_samples_split < 2
    ):
        raise RandomForestRegressionError(
            "min_samples_split must be an integer of at least 2."
        )

    if (
        isinstance(min_samples_leaf, bool)
        or not isinstance(min_samples_leaf, int)
        or min_samples_leaf < 1
    ):
        raise RandomForestRegressionError(
            "min_samples_leaf must be a positive integer."
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise RandomForestRegressionError(
            "random_state must be an integer."
        )

    if n_jobs is not None and (
        isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0
    ):
        raise RandomForestRegressionError(
            "n_jobs must be a non-zero integer or None."
        )

    if not isinstance(bootstrap, bool):
        raise RandomForestRegressionError(
            "bootstrap must be a boolean."
        )

    if isinstance(max_features, str):
        if max_features not in {"sqrt", "log2"}:
            raise RandomForestRegressionError(
                "max_features must be 'sqrt', 'log2', a positive number, "
                "a positive integer, or None."
            )
    elif max_features is not None:
        if isinstance(max_features, bool):
            raise RandomForestRegressionError(
                "max_features cannot be a boolean."
            )

        if isinstance(max_features, int):
            if max_features < 1:
                raise RandomForestRegressionError(
                    "Integer max_features must be positive."
                )
        elif isinstance(max_features, float):
            if not np.isfinite(max_features) or not 0 < max_features <= 1:
                raise RandomForestRegressionError(
                    "Float max_features must be greater than 0 and at most 1."
                )
        else:
            raise RandomForestRegressionError(
                "Unsupported max_features value."
            )

    X_train = np.asarray(training_data.X_train, dtype=float)
    X_test = np.asarray(training_data.X_test, dtype=float)
    y_train = np.asarray(training_data.y_train, dtype=float).ravel()
    y_test = np.asarray(training_data.y_test, dtype=float).ravel()

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise RandomForestRegressionError(
            "Training and testing features must be two-dimensional."
        )

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise RandomForestRegressionError(
            "Training data must contain observations and features."
        )

    if X_test.shape[0] == 0:
        raise RandomForestRegressionError(
            "Testing data must contain observations."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise RandomForestRegressionError(
            "Training and testing feature counts do not match."
        )

    if len(y_train) != X_train.shape[0]:
        raise RandomForestRegressionError(
            "Training feature and target counts do not match."
        )

    if len(y_test) != X_test.shape[0]:
        raise RandomForestRegressionError(
            "Testing feature and target counts do not match."
        )

    if not all(
        np.isfinite(array).all()
        for array in (X_train, X_test, y_train, y_test)
    ):
        raise RandomForestRegressionError(
            "Training and testing data must contain only finite values."
        )

    feature_names = list(training_data.feature_names)

    if len(feature_names) != X_train.shape[1]:
        raise RandomForestRegressionError(
            "Feature names do not match the number of input features."
        )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=bootstrap,
        random_state=random_state,
        n_jobs=n_jobs,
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

    return RandomForestRegressionResult(
        model=model,
        predictions=predictions,
        actual_values=y_test,
        feature_importances=feature_importances,
        metrics=metrics,
        feature_names=feature_names,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
