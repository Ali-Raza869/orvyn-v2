
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from app.ml.regression.trainer import (
    RegressionTrainingData,
)


class LinearRegressionError(Exception):
    """Raised when Linear Regression training or prediction fails."""


@dataclass
class LinearRegressionResult:
    model: LinearRegression
    predictions: np.ndarray
    actual_values: np.ndarray
    coefficients: dict[str, float]
    intercept: float
    metrics: dict[str, float]
    feature_names: list[str]


def train_linear_regression(
    training_data: RegressionTrainingData,
    fit_intercept: bool = True,
) -> LinearRegressionResult:
    """
    Train and evaluate a Linear Regression model.

    Uses the prepared training and testing datasets produced
    by the regression training infrastructure.
    """

    if not isinstance(training_data, RegressionTrainingData):
        raise LinearRegressionError(
            "Invalid regression training data."
        )

    if training_data.X_train.empty or training_data.X_test.empty:
        raise LinearRegressionError(
            "Training and testing features cannot be empty."
        )

    if training_data.y_train.empty or training_data.y_test.empty:
        raise LinearRegressionError(
            "Training and testing targets cannot be empty."
        )

    if training_data.X_train.shape[1] != len(
        training_data.feature_names
    ):
        raise LinearRegressionError(
            "Feature names do not match the training feature matrix."
        )

    if training_data.X_test.shape[1] != len(
        training_data.feature_names
    ):
        raise LinearRegressionError(
            "Feature names do not match the testing feature matrix."
        )

    if not np.isfinite(training_data.X_train.to_numpy()).all():
        raise LinearRegressionError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(training_data.X_test.to_numpy()).all():
        raise LinearRegressionError(
            "Testing features contain non-finite values."
        )

    if not np.isfinite(training_data.y_train.to_numpy()).all():
        raise LinearRegressionError(
            "Training target contains non-finite values."
        )

    if not np.isfinite(training_data.y_test.to_numpy()).all():
        raise LinearRegressionError(
            "Testing target contains non-finite values."
        )

    # 1. Initialise model.
    model = LinearRegression(
        fit_intercept=fit_intercept,
    )

    # 2. Train model.
    try:
        model.fit(
            training_data.X_train,
            training_data.y_train,
        )

    except Exception as exc:
        raise LinearRegressionError(
            f"Linear Regression training failed: {exc}"
        ) from exc

    # 3. Generate predictions on unseen test observations.
    try:
        predictions = model.predict(
            training_data.X_test
        )

    except Exception as exc:
        raise LinearRegressionError(
            f"Linear Regression prediction failed: {exc}"
        ) from exc

    actual_values = training_data.y_test.to_numpy()

    # 4. Calculate evaluation metrics.
    try:
        mae = mean_absolute_error(
            actual_values,
            predictions,
        )

        mse = mean_squared_error(
            actual_values,
            predictions,
        )

        rmse = np.sqrt(mse)

        r2 = r2_score(
            actual_values,
            predictions,
        )

    except Exception as exc:
        raise LinearRegressionError(
            f"Model evaluation failed: {exc}"
        ) from exc

    # 5. Extract model parameters.
    coefficients = {
        feature: float(coefficient)
        for feature, coefficient in zip(
            training_data.feature_names,
            model.coef_,
        )
    }

    intercept = float(model.intercept_)

    metrics = {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2),
    }

    return LinearRegressionResult(
        model=model,
        predictions=np.asarray(predictions),
        actual_values=np.asarray(actual_values),
        coefficients=coefficients,
        intercept=intercept,
        metrics=metrics,
        feature_names=training_data.feature_names,
    )
