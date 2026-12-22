
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.ml.registry import (
    get_model,
    ModelRegistryError,
)

from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
    preprocess_features,
)

from app.ml.regression.trainer import (
    prepare_regression_data,
)

from app.ml.optimisation.adapter import (
    optimise_registered_regression,
    AdapterOptimisationError,
)

from app.ml.optimisation.clustering_adapter import (
    optimise_registered_clustering,
    RegisteredClusteringOptimisationError,
)

from app.ml.evaluation.evaluator import (
    evaluate_model,
    EvaluationError,
    EvaluationResult,
)

from app.ml.persistence.model_store import (
    ModelStore,
    ModelPersistenceError,
)


class OrchestrationError(Exception):
    """Raised when an ML orchestration operation fails."""


@dataclass
class OrchestrationResult:
    """Unified result returned by the ML orchestration layer."""

    algorithm: str
    task: str
    model: Any
    training_result: Any
    feature_names: list[str]
    preprocessing_pipeline: Any
    target_column: Optional[str]
    metrics: dict
    model_id: Optional[str] = None
    optimisation_result: Optional[Any] = None
    evaluation_result: Optional[EvaluationResult] = None
    parameters: Optional[dict] = None


def _validate_model_parameters(
    definition: Any,
    model_parameters: Optional[dict],
) -> dict:
    """Validate model parameters and apply registered defaults."""

    if model_parameters is None:
        model_parameters = {}

    if not isinstance(model_parameters, dict):
        raise OrchestrationError(
            "Model parameters must be supplied as a dictionary."
        )

    if not all(
        isinstance(key, str) and key
        for key in model_parameters
    ):
        raise OrchestrationError(
            "Model parameter names must be non-empty strings."
        )

    try:
        trainer_signature = signature(definition.trainer)

    except (TypeError, ValueError) as exc:
        raise OrchestrationError(
            "Could not inspect the selected model trainer."
        ) from exc

    supported_parameters = {
        name
        for name, parameter in trainer_signature.parameters.items()
        if name not in {"training_data", "X", "feature_names"}
        and parameter.kind not in {
            Parameter.VAR_POSITIONAL,
            Parameter.VAR_KEYWORD,
        }
    }

    invalid_parameters = [
        name
        for name in model_parameters
        if name not in supported_parameters
    ]

    if invalid_parameters:
        raise OrchestrationError(
            f"Unsupported parameters for '{definition.algorithm}': "
            f"{invalid_parameters}. "
            f"Supported parameters: "
            f"{sorted(supported_parameters)}."
        )

    parameters = dict(definition.default_parameters)
    parameters.update(model_parameters)

    return parameters


def _validate_optimisation(
    definition: Any,
    optimise: bool,
    parameter_space: Optional[dict],
    model_parameters: Optional[dict],
) -> None:
    """Validate optimisation configuration before execution."""

    if not isinstance(optimise, bool):
        raise OrchestrationError(
            "optimise must be a boolean."
        )

    if not optimise:
        if parameter_space is not None:
            raise OrchestrationError(
                "parameter_space requires optimise=True."
            )
        return

    if model_parameters:
        raise OrchestrationError(
            "Do not combine model_parameters with optimisation. "
            "Specify the parameters to search in parameter_space."
        )

    if not isinstance(parameter_space, dict) or not parameter_space:
        raise OrchestrationError(
            "Optimisation requires a non-empty parameter_space."
        )

    if not all(
        isinstance(key, str) and key
        for key in parameter_space
    ):
        raise OrchestrationError(
            "Optimisation parameter names must be non-empty strings."
        )

    unsupported = [
        parameter
        for parameter in parameter_space
        if parameter not in definition.optimisable_parameters
    ]

    if unsupported:
        raise OrchestrationError(
            f"Parameters are not optimisable for "
            f"'{definition.algorithm}': {unsupported}."
        )

    for parameter, values in parameter_space.items():
        if not isinstance(values, list) or not values:
            raise OrchestrationError(
                f"Parameter '{parameter}' must contain "
                "a non-empty list of candidate values."
            )


def train_model(
    dataframe: pd.DataFrame,
    algorithm: str,
    task: str,
    target: Optional[str] = None,
    features: Optional[list[str]] = None,
    preprocessing_config: Optional[PreprocessingConfig] = None,
    model_parameters: Optional[dict] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    optimise: bool = False,
    parameter_space: Optional[dict] = None,
    optimisation_method: str = "grid",
    optimisation_scoring: str = "neg_root_mean_squared_error",
    optimisation_metric: str = "silhouette_score",
    cv: int = 5,
    n_iter: int = 10,
) -> OrchestrationResult:
    """
    Coordinate training, optional optimisation and evaluation.

    Regression:
        - Split data into training and testing sets.
        - Optionally optimise using only the training observations.
        - Evaluate the final model on the untouched test observations.

    Clustering:
        - Preprocess the selected features.
        - Optionally optimise registered clustering parameters.
        - Evaluate the resulting cluster assignments.

    Registered model defaults are applied during normal training.
    """

    # 1. Validate dataset.
    if not isinstance(dataframe, pd.DataFrame):
        raise OrchestrationError(
            "Input data must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise OrchestrationError(
            "Input dataset cannot be empty."
        )

    if dataframe.columns.duplicated().any():
        raise OrchestrationError(
            "Input dataset contains duplicate column names."
        )

    if not all(
        isinstance(column, str)
        for column in dataframe.columns
    ):
        raise OrchestrationError(
            "All dataset column names must be strings."
        )

    # 2. Validate task.
    if not isinstance(task, str):
        raise OrchestrationError(
            "Task must be a string."
        )

    task = task.strip().lower()

    if task not in {"regression", "clustering"}:
        raise OrchestrationError(
            f"Unsupported ML task: {task}"
        )

    if task == "regression":
        if not isinstance(target, str) or not target:
            raise OrchestrationError(
                "Regression training requires a valid target column."
            )

        if target not in dataframe.columns:
            raise OrchestrationError(
                f"Target column '{target}' does not exist."
            )

    elif target is not None:
        raise OrchestrationError(
            "Clustering does not use a target column."
        )

    # 3. Validate selected features.
    if features is not None:
        if not isinstance(features, list) or not features:
            raise OrchestrationError(
                "Features must be a non-empty list when supplied."
            )

        if not all(
            isinstance(feature, str) and feature
            for feature in features
        ):
            raise OrchestrationError(
                "Feature names must be non-empty strings."
            )

        if len(features) != len(set(features)):
            raise OrchestrationError(
                "Selected features must not contain duplicates."
            )

        missing_features = [
            feature
            for feature in features
            if feature not in dataframe.columns
        ]

        if missing_features:
            raise OrchestrationError(
                f"Unknown feature columns: {missing_features}"
            )

        if task == "regression" and target in features:
            raise OrchestrationError(
                "The target column cannot also be a feature."
            )

    # 4. Retrieve registered model.
    try:
        definition = get_model(algorithm)

    except ModelRegistryError as exc:
        raise OrchestrationError(
            f"Could not retrieve model '{algorithm}': {exc}"
        ) from exc

    if definition.family != task:
        raise OrchestrationError(
            f"Model '{algorithm}' belongs to the "
            f"'{definition.family}' family, not '{task}'."
        )

    # 5. Validate parameters and optimisation configuration.
    parameters = _validate_model_parameters(
        definition=definition,
        model_parameters=model_parameters,
    )

    _validate_optimisation(
        definition=definition,
        optimise=optimise,
        parameter_space=parameter_space,
        model_parameters=model_parameters,
    )

    optimisation_result = None

    # ==========================================================
    # 6. REGRESSION WORKFLOW
    # ==========================================================

    if task == "regression":

        try:
            # Establish the held-out test split first.
            training_data = prepare_regression_data(
                dataframe=dataframe,
                target=target,
                features=features,
                test_size=test_size,
                random_state=random_state,
                preprocessing_config=preprocessing_config,
            )

            if optimise:
                selected_features = (
                    features
                    if features is not None
                    else [
                        column
                        for column in dataframe.columns
                        if column != target
                    ]
                )

                # Optimisation receives training observations only.
                optimisation_dataframe = dataframe.loc[
                    training_data.y_train.index,
                    selected_features + [target],
                ].copy()

                optimisation_result = (
                    optimise_registered_regression(
                        algorithm=definition.algorithm,
                        dataframe=optimisation_dataframe,
                        target=target,
                        features=selected_features,
                        parameter_space=parameter_space,
                        method=optimisation_method,
                        scoring=optimisation_scoring,
                        cv=cv,
                        n_iter=n_iter,
                        random_state=random_state,
                        preprocessing_config=preprocessing_config,
                    )
                )

                # Use the optimised estimator and its fitted pipeline.
                training_result = (
                    optimisation_result.best_estimator
                )

                model = training_result.model

                preprocessing_pipeline = (
                    optimisation_result.preprocessing_pipeline
                )

                feature_names = list(
                    optimisation_result.feature_names
                )

                # Transform the original held-out observations
                # using the optimisation pipeline.
                raw_test_features = dataframe.loc[
                    training_data.y_test.index,
                    selected_features,
                ]

                transformed_test = (
                    preprocessing_pipeline.transform(
                        raw_test_features
                    )
                )

                transformed_test = pd.DataFrame(
                    transformed_test,
                    columns=feature_names,
                    index=training_data.y_test.index,
                )

                predictions = model.predict(transformed_test)

                effective_parameters = dict(
                    optimisation_result.best_parameters
                )

            else:
                training_result = definition.trainer(
                    training_data,
                    **parameters,
                )

                model = training_result.model

                preprocessing_pipeline = (
                    training_data.preprocessing_pipeline
                )

                feature_names = list(
                    training_data.feature_names
                )

                predictions = training_result.predictions

                effective_parameters = dict(parameters)

            # Evaluate exclusively on the held-out test set.
            evaluation_result = evaluate_model(
                task="regression",
                y_true=training_data.y_test.to_numpy(),
                y_pred=np.asarray(predictions).reshape(-1),
            )

        except (
            AdapterOptimisationError,
            EvaluationError,
        ) as exc:
            raise OrchestrationError(
                f"Regression orchestration failed: {exc}"
            ) from exc

        except Exception as exc:
            raise OrchestrationError(
                f"Regression orchestration failed: {exc}"
            ) from exc

    # ==========================================================
    # 7. CLUSTERING WORKFLOW
    # ==========================================================

    else:

        selected_features = (
            features
            if features is not None
            else list(dataframe.columns)
        )

        try:
            if optimise:
                optimisation_result = (
                    optimise_registered_clustering(
                        algorithm=definition.algorithm,
                        dataframe=dataframe,
                        features=selected_features,
                        parameter_space=parameter_space,
                        method=optimisation_method,
                        metric=optimisation_metric,
                        n_iter=n_iter,
                        random_state=random_state,
                        preprocessing_config=preprocessing_config,
                    )
                )

                training_result = (
                    optimisation_result.best_estimator
                )

                model = training_result.model

                preprocessing_pipeline = (
                    optimisation_result.preprocessing_pipeline
                )

                feature_names = list(
                    optimisation_result.feature_names
                )

                labels = optimisation_result.best_labels

                effective_parameters = dict(
                    optimisation_result.best_parameters
                )

            else:
                preprocessing_result = preprocess_features(
                    dataframe=dataframe,
                    features=selected_features,
                    config=preprocessing_config,
                )

                training_result = definition.trainer(
                    X=preprocessing_result.X.to_numpy(),
                    feature_names=preprocessing_result.feature_names,
                    **parameters,
                )

                model = training_result.model

                preprocessing_pipeline = (
                    preprocessing_result.pipeline
                )

                feature_names = list(
                    preprocessing_result.feature_names
                )

                labels = training_result.labels

                effective_parameters = dict(parameters)

            # Use the exact processed features used for clustering.
            if optimise:
                processed_features = preprocess_features(
                    dataframe=dataframe,
                    features=selected_features,
                    config=preprocessing_config,
                ).X.to_numpy(dtype=float)
            else:
                processed_features = preprocessing_result.X.to_numpy(
                    dtype=float
                )

            inertia = getattr(model, "inertia_", None)

            evaluation_result = evaluate_model(
                task="clustering",
                X=processed_features,
                labels=labels,
                inertia=inertia,
            )

        except (
            RegisteredClusteringOptimisationError,
            EvaluationError,
        ) as exc:
            raise OrchestrationError(
                f"Clustering orchestration failed: {exc}"
            ) from exc

        except Exception as exc:
            raise OrchestrationError(
                f"Clustering orchestration failed: {exc}"
            ) from exc

    # 8. Return unified result.
    return OrchestrationResult(
        algorithm=definition.algorithm,
        task=task,
        model=model,
        training_result=training_result,
        feature_names=feature_names,
        preprocessing_pipeline=preprocessing_pipeline,
        target_column=target,
        metrics=dict(evaluation_result.metrics),
        optimisation_result=optimisation_result,
        evaluation_result=evaluation_result,
        parameters=effective_parameters,
    )


def save_training_result(
    result: OrchestrationResult,
    model_store: ModelStore,
    parameters: Optional[dict] = None,
) -> OrchestrationResult:
    """
    Persist the final trained model and preprocessing pipeline.

    When parameters are not explicitly supplied, the effective
    parameters recorded in the orchestration result are saved.
    """

    if not isinstance(result, OrchestrationResult):
        raise OrchestrationError(
            "Expected an OrchestrationResult."
        )

    if not isinstance(model_store, ModelStore):
        raise OrchestrationError(
            "A valid ModelStore instance is required."
        )

    if parameters is not None and not isinstance(parameters, dict):
        raise OrchestrationError(
            "Persistence parameters must be supplied as a dictionary."
        )

    effective_parameters = (
        parameters
        if parameters is not None
        else result.parameters or {}
    )

    try:
        stored = model_store.save_model(
            model=result.model,
            algorithm=result.algorithm,
            task=result.task,
            parameters=effective_parameters,
            feature_names=result.feature_names,
            preprocessing_pipeline=result.preprocessing_pipeline,
            target_column=result.target_column,
        )

    except ModelPersistenceError as exc:
        raise OrchestrationError(
            f"Could not persist trained model: {exc}"
        ) from exc

    result.model_id = stored.model_id

    return result
