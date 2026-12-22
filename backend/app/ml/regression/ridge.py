
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class RidgeRegressionError(Exception):
    """Raised when Ridge regression training fails."""


@dataclass
class RidgeRegressionResult:
    model: Ridge
    predictions: np.ndarray
    actual_values: np.ndarray
    coefficients: dict[str, float]
    intercept: float
    metrics: dict[str, float]
    feature_names: list[str]
    alpha: float


def train_ridge_regression(
    training_data: RegressionTrainingData,
    alpha: float = 1.0,
    fit_intercept: bool = True,
) -> RidgeRegressionResult:
    """
    Train and evaluate a Ridge regression model.

    Ridge applies L2 regularisation, penalising large coefficients
    to reduce overfitting and coefficient instability.
    """

    if not isinstance(training_data, RegressionTrainingData):
        raise RidgeRegressionError(
            "training_data must be a RegressionTrainingData instance."
        )

    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not np.isfinite(alpha)
        or alpha < 0
    ):
        raise RidgeRegressionError(
            "Alpha must be a finite, non-negative number."
        )

    X_train = training_data.X_train
    X_test = training_data.X_test

    y_train = np.asarray(
        training_data.y_train,
        dtype=float,
    ).ravel()

    y_test = np.asarray(
        training_data.y_test,
        dtype=float,
    ).ravel()

    if X_train.empty or X_test.empty:
        raise RidgeRegressionError(
            "Training and testing features cannot be empty."
        )

    if len(y_train) == 0 or len(y_test) == 0:
        raise RidgeRegressionError(
            "Training and testing targets cannot be empty."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise RidgeRegressionError(
            "Training and testing feature counts do not match."
        )

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise RidgeRegressionError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise RidgeRegressionError(
            "Testing features contain non-finite values."
        )

    if not np.isfinite(y_train).all():
        raise RidgeRegressionError(
            "Training target contains non-finite values."
        )

    if not np.isfinite(y_test).all():
        raise RidgeRegressionError(
            "Testing target contains non-finite values."
        )

    try:
        model = Ridge(
            alpha=float(alpha),
            fit_intercept=fit_intercept,
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        coefficients = {
            name: float(coefficient)
            for name, coefficient in zip(
                training_data.feature_names,
                model.coef_,
            )
        }

        mse = float(
            mean_squared_error(y_test, predictions)
        )

        metrics = {
            "mae": float(
                mean_absolute_error(y_test, predictions)
            ),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(
                r2_score(y_test, predictions)
            ),
        }

        return RidgeRegressionResult(
            model=model,
            predictions=predictions,
            actual_values=y_test,
            coefficients=coefficients,
            intercept=float(model.intercept_),
            metrics=metrics,
            feature_names=list(training_data.feature_names),
            alpha=float(alpha),
        )

    except RidgeRegressionError:
        raise

    except Exception as error:
        raise RidgeRegressionError(
            f"Ridge regression training failed: {error}"
        ) from error
