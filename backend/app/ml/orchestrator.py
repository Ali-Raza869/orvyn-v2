
from dataclasses import dataclass
from typing import Any, Optional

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
) -> OrchestrationResult:
    """
    Coordinate model training using the registered ML trainers.

    Regression:
        Prepares training and testing data, fits preprocessing
        on training data, and invokes the registered trainer.

    Clustering:
        Preprocesses selected features and invokes the
        registered clustering trainer.

    Returns a unified orchestration result.
    """

    # 1. Validate input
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

    if task not in {"regression", "clustering"}:
        raise OrchestrationError(
            f"Unsupported ML task: {task}"
        )

    if task == "regression" and not target:
        raise OrchestrationError(
            "Regression training requires a target column."
        )

    if task == "clustering" and target is not None:
        raise OrchestrationError(
            "Clustering does not use a target column."
        )

    parameters = model_parameters or {}

    if not isinstance(parameters, dict):
        raise OrchestrationError(
            "Model parameters must be supplied as a dictionary."
        )

    # 2. Retrieve registered model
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

    # 3. Regression workflow
    if task == "regression":

        try:
            training_data = prepare_regression_data(
                dataframe=dataframe,
                target=target,
                features=features,
                test_size=test_size,
                random_state=random_state,
                preprocessing_config=preprocessing_config,
            )

            training_result = definition.trainer(
                training_data,
                **parameters,
            )

        except Exception as exc:
            raise OrchestrationError(
                f"Regression training failed: {exc}"
            ) from exc

        feature_names = list(training_data.feature_names)

        preprocessing_pipeline = (
            training_data.preprocessing_pipeline
        )

        model = training_result.model

        metrics = dict(
            getattr(training_result, "metrics", {})
        )

    # 4. Clustering workflow
    else:

        selected_features = (
            features
            if features is not None
            else list(dataframe.columns)
        )

        try:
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

        except Exception as exc:
            raise OrchestrationError(
                f"Clustering training failed: {exc}"
            ) from exc

        feature_names = list(selected_features)

        preprocessing_pipeline = (
            preprocessing_result.pipeline
        )

        model = training_result.model

        metrics = dict(
            getattr(training_result, "metrics", {})
        )

    # 5. Return unified result
    return OrchestrationResult(
        algorithm=definition.algorithm,
        task=task,
        model=model,
        training_result=training_result,
        feature_names=feature_names,
        preprocessing_pipeline=preprocessing_pipeline,
        target_column=target,
        metrics=metrics,
    )


def save_training_result(
    result: OrchestrationResult,
    model_store: ModelStore,
    parameters: Optional[dict] = None,
) -> OrchestrationResult:
    """
    Persist a successfully trained model and its preprocessing pipeline.
    """

    if not isinstance(result, OrchestrationResult):
        raise OrchestrationError(
            "Expected an OrchestrationResult."
        )

    if not isinstance(model_store, ModelStore):
        raise OrchestrationError(
            "A valid ModelStore instance is required."
        )

    try:
        stored = model_store.save_model(
            model=result.model,
            algorithm=result.algorithm,
            task=result.task,
            parameters=parameters or {},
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
