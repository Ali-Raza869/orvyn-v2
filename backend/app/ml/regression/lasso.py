
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.regression.trainer import RegressionTrainingData


class LassoRegressionError(Exception):
    """Raised when Lasso regression training fails."""


@dataclass
class LassoRegressionResult:
    model: Lasso
    predictions: np.ndarray
    actual_values: np.ndarray
    coefficients: dict[str, float]
    intercept: float
    metrics: dict[str, float]
    feature_names: list[str]
    alpha: float
    selected_features: list[str]
    eliminated_features: list[str]


def train_lasso_regression(
    training_data: RegressionTrainingData,
    alpha: float = 1.0,
    fit_intercept: bool = True,
    max_iter: int = 10000,
) -> LassoRegressionResult:
    """
    Train and evaluate a Lasso regression model.

    Lasso applies L1 regularisation, which can shrink coefficients
    to zero and perform automatic feature selection.
    """

    if not isinstance(training_data, RegressionTrainingData):
        raise LassoRegressionError(
            "training_data must be a RegressionTrainingData instance."
        )

    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not np.isfinite(alpha)
        or alpha < 0
    ):
        raise LassoRegressionError(
            "Alpha must be a finite, non-negative number."
        )

    if (
        not isinstance(max_iter, int)
        or isinstance(max_iter, bool)
        or max_iter < 1
    ):
        raise LassoRegressionError(
            "max_iter must be a positive integer."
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
        raise LassoRegressionError(
            "Training and testing features cannot be empty."
        )

    if len(y_train) == 0 or len(y_test) == 0:
        raise LassoRegressionError(
            "Training and testing targets cannot be empty."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise LassoRegressionError(
            "Training and testing feature counts do not match."
        )

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise LassoRegressionError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise LassoRegressionError(
            "Testing features contain non-finite values."
        )

    if not np.isfinite(y_train).all():
        raise LassoRegressionError(
            "Training target contains non-finite values."
        )

    if not np.isfinite(y_test).all():
        raise LassoRegressionError(
            "Testing target contains non-finite values."
        )

    try:
        model = Lasso(
            alpha=float(alpha),
            fit_intercept=fit_intercept,
            max_iter=max_iter,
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

        selected_features = [
            name
            for name, coefficient in coefficients.items()
            if not np.isclose(coefficient, 0.0, atol=1e-8)
        ]

        eliminated_features = [
            name
            for name, coefficient in coefficients.items()
            if np.isclose(coefficient, 0.0, atol=1e-8)
        ]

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

        return LassoRegressionResult(
            model=model,
            predictions=predictions,
            actual_values=y_test,
            coefficients=coefficients,
            intercept=float(model.intercept_),
            metrics=metrics,
            feature_names=list(training_data.feature_names),
            alpha=float(alpha),
            selected_features=selected_features,
            eliminated_features=eliminated_features,
        )

    except LassoRegressionError:
        raise

    except Exception as error:
        raise LassoRegressionError(
            f"Lasso regression training failed: {error}"
        ) from error
