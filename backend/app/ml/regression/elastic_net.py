
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class ElasticNetRegressionError(Exception):
    """Raised when Elastic Net regression training fails."""


@dataclass
class ElasticNetRegressionResult:
    model: ElasticNet
    predictions: np.ndarray
    actual_values: np.ndarray
    coefficients: dict[str, float]
    intercept: float
    metrics: dict[str, float]
    feature_names: list[str]
    alpha: float
    l1_ratio: float
    selected_features: list[str]
    eliminated_features: list[str]


def train_elastic_net_regression(
    training_data: RegressionTrainingData,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    fit_intercept: bool = True,
    max_iter: int = 10000,
    tol: float = 0.0001,
) -> ElasticNetRegressionResult:

    if not isinstance(training_data, RegressionTrainingData):
        raise ElasticNetRegressionError(
            "training_data must be a RegressionTrainingData object."
        )

    if not np.isfinite(alpha) or alpha < 0:
        raise ElasticNetRegressionError(
            "alpha must be a finite non-negative number."
        )

    if not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
        raise ElasticNetRegressionError(
            "l1_ratio must be between 0 and 1."
        )

    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ElasticNetRegressionError(
            "max_iter must be a positive integer."
        )

    if not np.isfinite(tol) or tol <= 0:
        raise ElasticNetRegressionError(
            "tol must be a finite positive number."
        )

    X_train = np.asarray(training_data.X_train, dtype=float)
    X_test = np.asarray(training_data.X_test, dtype=float)
    y_train = np.asarray(training_data.y_train, dtype=float).ravel()
    y_test = np.asarray(training_data.y_test, dtype=float).ravel()

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ElasticNetRegressionError(
            "Training and testing features must be two-dimensional."
        )

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise ElasticNetRegressionError(
            "Training data must contain observations and features."
        )

    if X_test.shape[0] == 0:
        raise ElasticNetRegressionError(
            "Testing data must contain observations."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise ElasticNetRegressionError(
            "Training and testing feature counts do not match."
        )

    if len(y_train) != X_train.shape[0]:
        raise ElasticNetRegressionError(
            "Training feature and target counts do not match."
        )

    if len(y_test) != X_test.shape[0]:
        raise ElasticNetRegressionError(
            "Testing feature and target counts do not match."
        )

    if not all(
        np.isfinite(array).all()
        for array in (X_train, X_test, y_train, y_test)
    ):
        raise ElasticNetRegressionError(
            "Training and testing data must contain only finite values."
        )

    feature_names = list(training_data.feature_names)

    if len(feature_names) != X_train.shape[1]:
        raise ElasticNetRegressionError(
            "Feature names do not match the number of input features."
        )

    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=fit_intercept,
        max_iter=max_iter,
        tol=tol,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    coefficients = {
        feature: float(coefficient)
        for feature, coefficient in zip(feature_names, model.coef_)
    }

    selected_features = [
        feature
        for feature, coefficient in coefficients.items()
        if not np.isclose(coefficient, 0.0, atol=1e-10)
    ]

    eliminated_features = [
        feature
        for feature, coefficient in coefficients.items()
        if np.isclose(coefficient, 0.0, atol=1e-10)
    ]

    mse = mean_squared_error(y_test, predictions)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, predictions)),
    }

    return ElasticNetRegressionResult(
        model=model,
        predictions=predictions,
        actual_values=y_test,
        coefficients=coefficients,
        intercept=float(model.intercept_),
        metrics=metrics,
        feature_names=feature_names,
        alpha=float(alpha),
        l1_ratio=float(l1_ratio),
        selected_features=selected_features,
        eliminated_features=eliminated_features,
    )
