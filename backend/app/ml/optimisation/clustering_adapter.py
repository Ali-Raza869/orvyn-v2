
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from app.ml.registry import get_model
from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
    preprocess_features,
)


class RegisteredClusteringOptimisationError(Exception):
    """Raised when registered clustering optimisation fails."""


@dataclass
class RegisteredClusteringOptimisationResult:
    """Results from optimising a registered Orvyn clustering model."""

    algorithm: str
    method: str
    metric: str
    best_parameters: dict[str, Any]
    best_score: float
    best_estimator: Any
    best_labels: np.ndarray
    preprocessing_pipeline: Any
    feature_names: list[str]
    results: list[dict[str, Any]]
    total_candidates: int
    valid_candidates: int


def _calculate_clustering_score(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str,
) -> tuple[float, int, int]:
    """
    Calculate a clustering metric while excluding DBSCAN/HDBSCAN noise.
    """

    labels = np.asarray(labels)

    if len(labels) != len(X):
        raise ValueError(
            "Cluster labels do not match the observation count."
        )

    noise_count = int(np.sum(labels == -1))

    non_noise_mask = labels != -1

    evaluated_X = X[non_noise_mask]
    evaluated_labels = labels[non_noise_mask]

    unique_clusters = np.unique(evaluated_labels)
    cluster_count = len(unique_clusters)

    if cluster_count < 2:
        raise ValueError(
            "At least two non-noise clusters are required."
        )

    if cluster_count >= len(evaluated_labels):
        raise ValueError(
            "Each evaluated observation cannot form its own cluster."
        )

    if len(evaluated_X) <= cluster_count:
        raise ValueError(
            "Insufficient non-noise observations for evaluation."
        )

    if metric == "silhouette_score":
        score = silhouette_score(
            evaluated_X,
            evaluated_labels,
        )

    elif metric == "davies_bouldin_score":
        score = davies_bouldin_score(
            evaluated_X,
            evaluated_labels,
        )

    elif metric == "calinski_harabasz_score":
        score = calinski_harabasz_score(
            evaluated_X,
            evaluated_labels,
        )

    else:
        raise ValueError(
            f"Unsupported clustering metric: {metric}"
        )

    return float(score), cluster_count, noise_count


def optimise_registered_clustering(
    algorithm: str,
    dataframe: pd.DataFrame,
    parameter_space: dict[str, list[Any]],
    features: list[str] | None = None,
    method: str = "grid",
    metric: str = "silhouette_score",
    n_iter: int = 10,
    random_state: int = 42,
    preprocessing_config: PreprocessingConfig | None = None,
) -> RegisteredClusteringOptimisationResult:
    """
    Optimise a registered Orvyn clustering model.

    Supports:
        - Grid Search
        - Random Search
        - All registered clustering trainers
        - Silhouette Score
        - Davies-Bouldin Score
        - Calinski-Harabasz Score

    Noise observations labelled -1 are excluded from internal
    clustering metric calculations.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise RegisteredClusteringOptimisationError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise RegisteredClusteringOptimisationError(
            "Cannot optimise using an empty dataset."
        )

    if not isinstance(algorithm, str) or not algorithm.strip():
        raise RegisteredClusteringOptimisationError(
            "Algorithm must be a non-empty string."
        )

    try:
        model_definition = get_model(algorithm.strip().lower())

    except Exception as exc:
        raise RegisteredClusteringOptimisationError(
            f"Could not retrieve registered model: {exc}"
        ) from exc

    if model_definition.family != "clustering":
        raise RegisteredClusteringOptimisationError(
            f"Model '{algorithm}' is not a clustering model."
        )

    if not isinstance(parameter_space, dict) or not parameter_space:
        raise RegisteredClusteringOptimisationError(
            "Parameter space must be a non-empty dictionary."
        )

    if any(
        not isinstance(values, list) or not values
        for values in parameter_space.values()
    ):
        raise RegisteredClusteringOptimisationError(
            "Every parameter must contain a non-empty list of values."
        )

    unsupported_parameters = [
        parameter
        for parameter in parameter_space
        if parameter not in model_definition.optimisable_parameters
    ]

    if unsupported_parameters:
        raise RegisteredClusteringOptimisationError(
            f"Parameters are not optimisable for {algorithm}: "
            f"{unsupported_parameters}"
        )

    method = method.strip().lower()

    if method not in {"grid", "random"}:
        raise RegisteredClusteringOptimisationError(
            "Method must be 'grid' or 'random'."
        )

    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
        raise RegisteredClusteringOptimisationError(
            "n_iter must be a positive integer."
        )

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise RegisteredClusteringOptimisationError(
            "random_state must be an integer."
        )

    supported_metrics = {
        "silhouette_score",
        "davies_bouldin_score",
        "calinski_harabasz_score",
    }

    if metric not in supported_metrics:
        raise RegisteredClusteringOptimisationError(
            f"Unsupported metric '{metric}'. "
            f"Supported metrics: {sorted(supported_metrics)}"
        )

    if features is None:
        features = dataframe.columns.tolist()

    if not features:
        raise RegisteredClusteringOptimisationError(
            "At least one feature must be selected."
        )

    if len(features) != len(set(features)):
        raise RegisteredClusteringOptimisationError(
            "Selected features cannot contain duplicates."
        )

    try:
        preprocessing_result = preprocess_features(
            dataframe=dataframe,
            features=features,
            config=preprocessing_config,
        )

        X = preprocessing_result.X.to_numpy(dtype=float)

    except Exception as exc:
        raise RegisteredClusteringOptimisationError(
            f"Clustering preprocessing failed: {exc}"
        ) from exc

    if X.ndim != 2 or X.shape[0] < 3:
        raise RegisteredClusteringOptimisationError(
            "At least three observations are required."
        )

    if not np.isfinite(X).all():
        raise RegisteredClusteringOptimisationError(
            "Processed features contain non-finite values."
        )

    if method == "grid":
        candidates = list(
            ParameterGrid(parameter_space)
        )

    else:
        candidates = list(
            ParameterSampler(
                parameter_space,
                n_iter=n_iter,
                random_state=random_state,
            )
        )

    if not candidates:
        raise RegisteredClusteringOptimisationError(
            "No parameter combinations were generated."
        )

    results = []

    # Evaluate every candidate using the registered trainer.
    for parameters in candidates:
        try:
            native_result = model_definition.trainer(
                X,
                feature_names=preprocessing_result.feature_names,
                **parameters,
            )

            labels = np.asarray(native_result.labels)

            score, cluster_count, noise_count = (
                _calculate_clustering_score(
                    X=X,
                    labels=labels,
                    metric=metric,
                )
            )

            # Lower Davies-Bouldin is better.
            # Higher Silhouette and Calinski-Harabasz are better.
            optimisation_score = (
                -score
                if metric == "davies_bouldin_score"
                else score
            )

            results.append({
                "parameters": parameters,
                "score": score,
                "optimisation_score": float(optimisation_score),
                "n_clusters": cluster_count,
                "n_noise": noise_count,
            })

        except Exception:
            # Invalid configurations do not stop the remaining search.
            continue

    if not results:
        raise RegisteredClusteringOptimisationError(
            "No valid clustering configurations were found. "
            "Check the parameter ranges and dataset."
        )

    best_result = max(
        results,
        key=lambda result: result["optimisation_score"],
    )

    # Refit the best registered model on the complete processed dataset.
    try:
        best_estimator = model_definition.trainer(
            X,
            feature_names=preprocessing_result.feature_names,
            **best_result["parameters"],
        )

    except Exception as exc:
        raise RegisteredClusteringOptimisationError(
            f"Final model refitting failed: {exc}"
        ) from exc

    return RegisteredClusteringOptimisationResult(
        algorithm=model_definition.algorithm,
        method=method,
        metric=metric,
        best_parameters=best_result["parameters"],
        best_score=best_result["score"],
        best_estimator=best_estimator,
        best_labels=np.asarray(best_estimator.labels),
        preprocessing_pipeline=preprocessing_result.pipeline,
        feature_names=preprocessing_result.feature_names,
        results=results,
        total_candidates=len(candidates),
        valid_candidates=len(results),
    )
