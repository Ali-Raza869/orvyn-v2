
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

    if not isinstance(model_store, ModelStore):
        raise InferenceError(
            "A valid ModelStore instance is required."
        )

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

    try:
        if preprocessing_pipeline is not None:
            X_processed = preprocessing_pipeline.transform(X)

        else:
            X_processed = X.copy()

    except Exception as exc:
        raise InferenceError(
            f"Feature preprocessing failed: {exc}"
        ) from exc

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    if isinstance(X_processed, pd.DataFrame):
        X_processed = X_processed.copy()

    else:
        X_processed = np.asarray(X_processed)

    if isinstance(X_processed, pd.DataFrame):
        values = X_processed.to_numpy()
    else:
        values = X_processed

    if values.ndim != 2:
        raise InferenceError(
            "Processed inference features must be two-dimensional."
        )

    if values.shape[0] != len(dataframe):
        raise InferenceError(
            "Preprocessing returned an unexpected number of observations."
        )

    if values.shape[1] == 0:
        raise InferenceError(
            "Preprocessing produced no usable features."
        )

    if not np.issubdtype(values.dtype, np.number):
        raise InferenceError(
            "Processed inference features must be numeric."
        )

    if not np.isfinite(values).all():
        raise InferenceError(
            "Processed inference features contain non-finite values."
        )

    if not callable(getattr(model, "predict", None)):
        raise InferenceError(
            f"The stored {algorithm} model does not support "
            "predict-based inference."
        )

    try:
        # Preserve feature names for estimators fitted on DataFrames.
        # Use NumPy arrays for estimators fitted on arrays.
        if hasattr(model, "feature_names_in_"):
            estimator_input = pd.DataFrame(
                values,
                columns=model.feature_names_in_,
                index=X.index,
            )
        else:
            estimator_input = values

        predictions = model.predict(estimator_input)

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

    if predictions.dtype.kind in {"f", "c"}:
        if not np.isfinite(predictions).all():
            raise InferenceError(
                "Model returned non-finite predictions."
            )

    return InferenceResult(
        model_id=model_id,
        algorithm=algorithm,
        task=task,
        predictions=predictions.tolist(),
        feature_names=feature_names.copy(),
        sample_count=len(dataframe),
    )
