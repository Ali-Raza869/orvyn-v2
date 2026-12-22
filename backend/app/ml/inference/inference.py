
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml.persistence.model_store import (
    ModelStore,
    ModelPersistenceError,
)


class InferenceError(Exception):
    """Raised when model inference fails."""


@dataclass
class InferenceResult:
    model_id: str
    algorithm: str
    task: str
    predictions: list[Any]
    feature_names: list[str]
    sample_count: int


def run_inference(
    model_store: ModelStore,
    model_id: str,
    dataframe: pd.DataFrame,
) -> InferenceResult:
    """
    Load a stored model and generate predictions or cluster assignments.

    Workflow:
    1. Validate the incoming dataset.
    2. Load the stored model and metadata.
    3. Validate the stored model configuration.
    4. Select features in their original training order.
    5. Apply the saved preprocessing pipeline.
    6. Generate predictions or cluster assignments.
    7. Validate and return the inference results.

    Models must expose predict() to support inference.
    """

    # 1. Validate input dataset
    if not isinstance(dataframe, pd.DataFrame):
        raise InferenceError(
            "Inference input must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise InferenceError(
            "Inference dataset cannot be empty."
        )

    if dataframe.columns.duplicated().any():
        raise InferenceError(
            "Inference dataset contains duplicate column names."
        )

    if not all(
        isinstance(column, str)
        for column in dataframe.columns
    ):
        raise InferenceError(
            "All inference column names must be strings."
        )

    # 2. Load stored model
    try:
        stored = model_store.load_model(model_id)

    except ModelPersistenceError as exc:
        raise InferenceError(
            f"Could not load stored model: {exc}"
        ) from exc

    if not isinstance(stored, dict):
        raise InferenceError(
            "Stored model data has an invalid structure."
        )

    metadata = stored.get("metadata")
    model = stored.get("model")
    preprocessing_pipeline = stored.get(
        "preprocessing_pipeline"
    )

    if not isinstance(metadata, dict):
        raise InferenceError(
            "Stored model metadata is invalid."
        )

    if model is None:
        raise InferenceError(
            "Stored model artifact is missing."
        )

    # 3. Validate model metadata
    algorithm = metadata.get("algorithm")
    task = metadata.get("task")
    feature_names = metadata.get("feature_names")

    if not isinstance(algorithm, str) or not algorithm:
        raise InferenceError(
            "Stored model metadata contains an invalid algorithm."
        )

    if task not in {"regression", "clustering"}:
        raise InferenceError(
            f"Unsupported model task: {task}"
        )

    if (
        not isinstance(feature_names, list)
        or not feature_names
        or not all(
            isinstance(feature, str) and feature
            for feature in feature_names
        )
    ):
        raise InferenceError(
            "Stored model metadata does not contain valid feature names."
        )

    if len(feature_names) != len(set(feature_names)):
        raise InferenceError(
            "Stored model metadata contains duplicate feature names."
        )

    # 4. Validate and select required features
    missing_features = [
        feature
        for feature in feature_names
        if feature not in dataframe.columns
    ]

    if missing_features:
        raise InferenceError(
            f"Missing required features: {missing_features}"
        )

    X = dataframe.loc[:, feature_names].copy()

    # 5. Apply saved preprocessing pipeline
    try:
        if preprocessing_pipeline is not None:
            X_processed = preprocessing_pipeline.transform(X)
        else:
            X_processed = X.to_numpy()

    except Exception as exc:
        raise InferenceError(
            f"Feature preprocessing failed: {exc}"
        ) from exc

    # Convert transformed features to a consistent estimator input.
    if isinstance(X_processed, pd.DataFrame):
        X_processed = X_processed.to_numpy()

    elif hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    try:
        X_processed = np.asarray(X_processed)

    except Exception as exc:
        raise InferenceError(
            f"Could not convert processed features into an array: {exc}"
        ) from exc

    if X_processed.ndim != 2:
        raise InferenceError(
            "Processed inference features must be two-dimensional."
        )

    if X_processed.shape[0] != len(dataframe):
        raise InferenceError(
            "Preprocessing returned an unexpected number of observations."
        )

    if X_processed.shape[1] == 0:
        raise InferenceError(
            "Preprocessing produced no usable features."
        )

    if not np.issubdtype(X_processed.dtype, np.number):
        raise InferenceError(
            "Processed inference features must be numeric."
        )

    if not np.isfinite(X_processed).all():
        raise InferenceError(
            "Processed inference features contain non-finite values."
        )

    # 6. Check inference capability
    if not callable(getattr(model, "predict", None)):
        raise InferenceError(
            f"The stored {algorithm} model does not support "
            "predict-based inference."
        )

    # 7. Generate predictions or cluster assignments
    try:
        predictions = model.predict(X_processed)

    except Exception as exc:
        raise InferenceError(
            f"Model inference failed: {exc}"
        ) from exc

    predictions = np.asarray(predictions)

    if predictions.ndim != 1:
        raise InferenceError(
            "Model returned predictions with an unexpected shape."
        )

    if len(predictions) != len(dataframe):
        raise InferenceError(
            "Model returned an unexpected number of predictions."
        )

    # 8. Validate prediction values
    if predictions.dtype.kind in {"f", "c"}:
        if not np.isfinite(predictions).all():
            raise InferenceError(
                "Model returned non-finite predictions."
            )

    # 9. Return structured inference results
    return InferenceResult(
        model_id=model_id,
        algorithm=algorithm,
        task=task,
        predictions=predictions.tolist(),
        feature_names=feature_names.copy(),
        sample_count=len(dataframe),
    )
