
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from app.ml.regression.trainer import RegressionTrainingData


class PolynomialRegressionError(Exception):
    """Raised when polynomial regression training fails."""


@dataclass
class PolynomialRegressionResult:
    model: Pipeline
    predictions: np.ndarray
    actual_values: np.ndarray
    coefficients: dict[str, float]
    intercept: float
    metrics: dict[str, float]
    feature_names: list[str]
    degree: int


def train_polynomial_regression(
    training_data: RegressionTrainingData,
    degree: int = 2,
    fit_intercept: bool = True,
) -> PolynomialRegressionResult:
    """
    Train and evaluate a polynomial regression model.

    PolynomialFeatures expands the input features into polynomial
    combinations before LinearRegression estimates their coefficients.
    """

    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
        raise PolynomialRegressionError(
            "Polynomial degree must be a positive integer."
        )

    if not isinstance(training_data, RegressionTrainingData):
        raise PolynomialRegressionError(
            "training_data must be a RegressionTrainingData instance."
        )

    X_train = training_data.X_train
    X_test = training_data.X_test
    y_train = training_data.y_train
    y_test = training_data.y_test

    if X_train.empty or X_test.empty:
        raise PolynomialRegressionError(
            "Training and testing features cannot be empty."
        )

    if len(y_train) == 0 or len(y_test) == 0:
        raise PolynomialRegressionError(
            "Training and testing targets cannot be empty."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise PolynomialRegressionError(
            "Training and testing feature counts do not match."
        )

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise PolynomialRegressionError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise PolynomialRegressionError(
            "Testing features contain non-finite values."
        )

    y_train_array = np.asarray(y_train, dtype=float).ravel()
    y_test_array = np.asarray(y_test, dtype=float).ravel()

    if not np.isfinite(y_train_array).all():
        raise PolynomialRegressionError(
            "Training target contains non-finite values."
        )

    if not np.isfinite(y_test_array).all():
        raise PolynomialRegressionError(
            "Testing target contains non-finite values."
        )

    try:
        model = Pipeline(
            steps=[
                (
                    "polynomial_features",
                    PolynomialFeatures(
                        degree=degree,
                        include_bias=False,
                    ),
                ),
                (
                    "regression",
                    LinearRegression(
                        fit_intercept=fit_intercept
                    ),
                ),
            ]
        )

        model.fit(X_train, y_train_array)

        predictions = model.predict(X_test)

        polynomial_transformer = model.named_steps[
            "polynomial_features"
        ]

        regression_model = model.named_steps["regression"]

        polynomial_feature_names = (
            polynomial_transformer.get_feature_names_out(
                training_data.feature_names
            ).tolist()
        )

        coefficients = {
            name: float(coefficient)
            for name, coefficient in zip(
                polynomial_feature_names,
                regression_model.coef_,
            )
        }

        mse = float(
            mean_squared_error(y_test_array, predictions)
        )

        metrics = {
            "mae": float(
                mean_absolute_error(y_test_array, predictions)
            ),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(
                r2_score(y_test_array, predictions)
            ),
        }

        return PolynomialRegressionResult(
            model=model,
            predictions=predictions,
            actual_values=y_test_array,
            coefficients=coefficients,
            intercept=float(regression_model.intercept_),
            metrics=metrics,
            feature_names=polynomial_feature_names,
            degree=degree,
        )

    except PolynomialRegressionError:
        raise

    except Exception as error:
        raise PolynomialRegressionError(
            f"Polynomial regression training failed: {error}"
        ) from error
