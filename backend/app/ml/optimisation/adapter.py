
from dataclasses import dataclass
from itertools import product
from typing import Any
import inspect

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, ParameterGrid, ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.registry import get_model
from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
    preprocess_features,
)


class AdapterOptimisationError(Exception):
    """Raised when registered-model optimisation fails."""


@dataclass
class RegisteredOptimisationResult:
    algorithm: str
    method: str
    best_parameters: dict[str, Any]
    best_score: float
    scoring: str
    best_estimator: Any
    preprocessing_pipeline: Any
    feature_names: list[str]
    results: list[dict[str, Any]]
    total_candidates: int


def _create_training_data(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
    preprocessing_config: PreprocessingConfig,
):
    """
    Fit preprocessing exclusively on the training fold and transform
    both training and validation observations.
    """

    from app.ml.regression.trainer import RegressionTrainingData

    preprocessing_result = preprocess_features(
        X_train,
        features=X_train.columns.tolist(),
        config=preprocessing_config,
    )

    X_validation_processed = preprocessing_result.pipeline.transform(
        X_validation
    )

    X_validation_processed = pd.DataFrame(
        X_validation_processed,
        columns=preprocessing_result.feature_names,
        index=X_validation.index,
    )

    return (
        RegressionTrainingData(
            X_train=preprocessing_result.X,
            X_test=X_validation_processed,
            y_train=y_train,
            y_test=y_validation,
            preprocessing_pipeline=preprocessing_result.pipeline,
            feature_names=preprocessing_result.feature_names,
            target_column=y_train.name or "target",
        ),
        preprocessing_result.pipeline,
        preprocessing_result.feature_names,
    )


def _score_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    scoring: str,
) -> float:

    if scoring == "neg_mean_absolute_error":
        return -float(mean_absolute_error(actual, predicted))

    if scoring == "neg_mean_squared_error":
        return -float(mean_squared_error(actual, predicted))

    if scoring == "neg_root_mean_squared_error":
        return -float(
            np.sqrt(mean_squared_error(actual, predicted))
        )

    if scoring == "r2":
        if len(actual) < 2:
            raise AdapterOptimisationError(
                "R² requires at least two validation observations."
            )

        return float(r2_score(actual, predicted))

    raise AdapterOptimisationError(
        f"Unsupported regression scoring metric: {scoring}"
    )


def optimise_registered_regression(
    algorithm: str,
    dataframe: pd.DataFrame,
    target: str,
    parameter_space: dict[str, list[Any]],
    features: list[str] | None = None,
    method: str = "grid",
    scoring: str = "neg_root_mean_squared_error",
    cv: int = 5,
    n_iter: int = 10,
    random_state: int = 42,
    preprocessing_config: PreprocessingConfig | None = None,
) -> RegisteredOptimisationResult:
    """
    Optimise a registered Orvyn regression algorithm.

    Each cross-validation fold independently fits its preprocessing
    pipeline to prevent data leakage.

    After selecting the best parameters, the winning model is refitted
    using all available observations.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise AdapterOptimisationError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise AdapterOptimisationError(
            "Cannot optimise using an empty dataset."
        )

    if target not in dataframe.columns:
        raise AdapterOptimisationError(
            f"Target column '{target}' does not exist."
        )

    if method not in {"grid", "random"}:
        raise AdapterOptimisationError(
            "method must be either 'grid' or 'random'."
        )

    if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
        raise AdapterOptimisationError(
            "cv must be an integer of at least 2."
        )

    if (
        isinstance(n_iter, bool)
        or not isinstance(n_iter, int)
        or n_iter < 1
    ):
        raise AdapterOptimisationError(
            "n_iter must be a positive integer."
        )

    if not isinstance(random_state, int) or isinstance(
        random_state, bool
    ):
        raise AdapterOptimisationError(
            "random_state must be an integer."
        )

    model_definition = get_model(algorithm)

    if model_definition.family != "regression":
        raise AdapterOptimisationError(
            f"'{algorithm}' is not a regression model."
        )

    if not isinstance(parameter_space, dict) or not parameter_space:
        raise AdapterOptimisationError(
            "parameter_space must be a non-empty dictionary."
        )

    unsupported_parameters = [
        parameter
        for parameter in parameter_space
        if parameter not in model_definition.optimisable_parameters
    ]

    if unsupported_parameters:
        raise AdapterOptimisationError(
            f"Unsupported optimisation parameters: "
            f"{unsupported_parameters}"
        )

    for parameter, values in parameter_space.items():
        if not isinstance(values, list) or not values:
            raise AdapterOptimisationError(
                f"Parameter '{parameter}' must contain a non-empty list."
            )

    selected_features = (
        features
        if features is not None
        else [
            column
            for column in dataframe.columns
            if column != target
        ]
    )

    if not selected_features:
        raise AdapterOptimisationError(
            "At least one feature must be selected."
        )

    if target in selected_features:
        raise AdapterOptimisationError(
            "The target column cannot also be a feature."
        )

    missing_features = [
        feature
        for feature in selected_features
        if feature not in dataframe.columns
    ]

    if missing_features:
        raise AdapterOptimisationError(
            f"Unknown feature columns: {missing_features}"
        )

    working_data = dataframe[
        selected_features + [target]
    ].copy()

    working_data = working_data.dropna(subset=[target])

    if len(working_data) < cv:
        raise AdapterOptimisationError(
            "The number of observations must be at least equal to cv."
        )

    if not pd.api.types.is_numeric_dtype(working_data[target]):
        raise AdapterOptimisationError(
            "Regression target must be numeric."
        )

    X = working_data[selected_features]
    y = working_data[target]

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise AdapterOptimisationError(
            "Target contains non-finite values."
        )

    if preprocessing_config is None:
        preprocessing_config = PreprocessingConfig()

    if method == "grid":
        candidates = list(ParameterGrid(parameter_space))
    else:
        candidates = list(
            ParameterSampler(
                parameter_space,
                n_iter=n_iter,
                random_state=random_state,
            )
        )

    if not candidates:
        raise AdapterOptimisationError(
            "No parameter combinations were generated."
        )

    splitter = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )

    results = []

    best_score = -np.inf
    best_parameters = None

    for candidate_number, parameters in enumerate(
        candidates,
        start=1,
    ):
        fold_scores = []

        for train_indices, validation_indices in splitter.split(X):

            X_train = X.iloc[train_indices]
            X_validation = X.iloc[validation_indices]

            y_train = y.iloc[train_indices]
            y_validation = y.iloc[validation_indices]

            training_data, _, _ = _create_training_data(
                X_train=X_train,
                X_validation=X_validation,
                y_train=y_train,
                y_validation=y_validation,
                preprocessing_config=preprocessing_config,
            )

            model_result = model_definition.trainer(
                training_data,
                **parameters,
            )

            score = _score_predictions(
                actual=np.asarray(
                    model_result.actual_values,
                    dtype=float,
                ),
                predicted=np.asarray(
                    model_result.predictions,
                    dtype=float,
                ),
                scoring=scoring,
            )

            fold_scores.append(score)

        mean_score = float(np.mean(fold_scores))

        results.append({
            "candidate": candidate_number,
            "parameters": parameters,
            "mean_score": mean_score,
            "fold_scores": fold_scores,
        })

        if mean_score > best_score:
            best_score = mean_score
            best_parameters = parameters.copy()

    # Refit the winning model using all observations.
    final_preprocessing = preprocess_features(
        X,
        features=selected_features,
        config=preprocessing_config,
    )

    from app.ml.regression.trainer import RegressionTrainingData

    final_training_data = RegressionTrainingData(
        X_train=final_preprocessing.X,
        X_test=final_preprocessing.X,
        y_train=y,
        y_test=y,
        preprocessing_pipeline=final_preprocessing.pipeline,
        feature_names=final_preprocessing.feature_names,
        target_column=target,
    )

    final_result = model_definition.trainer(
        final_training_data,
        **best_parameters,
    )

    return RegisteredOptimisationResult(
        algorithm=model_definition.algorithm,
        method=method,
        best_parameters=best_parameters,
        best_score=float(best_score),
        scoring=scoring,
        best_estimator=final_result.model,
        preprocessing_pipeline=final_preprocessing.pipeline,
        feature_names=final_preprocessing.feature_names,
        results=results,
        total_candidates=len(candidates),
    )
