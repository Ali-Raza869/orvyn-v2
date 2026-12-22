
from dataclasses import dataclass
from typing import Any

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
)


class EvaluationError(Exception):
    """Raised when model evaluation fails."""


@dataclass
class EvaluationResult:
    """Standardised evaluation output."""

    task: str
    metrics: dict[str, Any]
    sample_count: int


def evaluate_regression(
    y_true: Any,
    y_pred: Any,
) -> EvaluationResult:
    """Calculate standard regression evaluation metrics."""

    try:
        actual = np.asarray(y_true, dtype=float).reshape(-1)
        predicted = np.asarray(y_pred, dtype=float).reshape(-1)

        if actual.size == 0:
            raise EvaluationError("Regression data cannot be empty.")

        if actual.shape != predicted.shape:
            raise EvaluationError(
                "Actual and predicted values must have matching shapes."
            )

        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise EvaluationError(
                "Regression values cannot contain NaN or infinity."
            )

        metrics = {
            "mae": float(mean_absolute_error(actual, predicted)),
            "mse": float(mean_squared_error(actual, predicted)),
            "rmse": float(
                np.sqrt(mean_squared_error(actual, predicted))
            ),
            "r2": (
                float(r2_score(actual, predicted))
                if len(actual) >= 2
                else None
            ),
        }

        return EvaluationResult(
            task="regression",
            metrics=metrics,
            sample_count=len(actual),
        )

    except EvaluationError:
        raise

    except Exception as error:
        raise EvaluationError(
            f"Regression evaluation failed: {error}"
        ) from error


def evaluate_clustering(
    X: Any,
    labels: Any,
    ground_truth: Any = None,
    inertia: float | None = None,
) -> EvaluationResult:
    """Calculate internal and optional external clustering metrics."""

    try:
        features = np.asarray(X, dtype=float)
        cluster_labels = np.asarray(labels).reshape(-1)

        if features.ndim != 2:
            raise EvaluationError(
                "Clustering features must be a two-dimensional array."
            )

        if features.shape[0] == 0 or features.shape[1] == 0:
            raise EvaluationError(
                "Clustering features cannot be empty."
            )

        if not np.isfinite(features).all():
            raise EvaluationError(
                "Clustering features cannot contain NaN or infinity."
            )

        if len(cluster_labels) != features.shape[0]:
            raise EvaluationError(
                "The number of labels must match the number of observations."
            )

        if pd_is_missing(cluster_labels):
            raise EvaluationError(
                "Cluster labels cannot contain missing values."
            )

        metrics = {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
        }

        # Exclude DBSCAN/HDBSCAN noise from internal metrics.
        non_noise_mask = cluster_labels != -1

        evaluation_features = features[non_noise_mask]
        evaluation_labels = cluster_labels[non_noise_mask]

        unique_clusters = np.unique(evaluation_labels)

        if (
            len(unique_clusters) >= 2
            and len(unique_clusters) < len(evaluation_labels)
        ):
            metrics["silhouette_score"] = float(
                silhouette_score(
                    evaluation_features,
                    evaluation_labels,
                )
            )

            metrics["davies_bouldin_score"] = float(
                davies_bouldin_score(
                    evaluation_features,
                    evaluation_labels,
                )
            )

            metrics["calinski_harabasz_score"] = float(
                calinski_harabasz_score(
                    evaluation_features,
                    evaluation_labels,
                )
            )

        if inertia is not None:
            inertia_value = float(inertia)

            if not np.isfinite(inertia_value) or inertia_value < 0:
                raise EvaluationError(
                    "Inertia must be a finite, non-negative number."
                )

            metrics["inertia"] = inertia_value

        if ground_truth is not None:
            actual_labels = np.asarray(ground_truth).reshape(-1)

            if len(actual_labels) != len(cluster_labels):
                raise EvaluationError(
                    "Ground-truth labels must match the number of observations."
                )

            if pd_is_missing(actual_labels):
                raise EvaluationError(
                    "Ground-truth labels cannot contain missing values."
                )

            metrics["adjusted_rand_index"] = float(
                adjusted_rand_score(actual_labels, cluster_labels)
            )

            metrics["normalized_mutual_info"] = float(
                normalized_mutual_info_score(
                    actual_labels,
                    cluster_labels,
                )
            )

            metrics["adjusted_mutual_info"] = float(
                adjusted_mutual_info_score(
                    actual_labels,
                    cluster_labels,
                )
            )

        return EvaluationResult(
            task="clustering",
            metrics=metrics,
            sample_count=len(cluster_labels),
        )

    except EvaluationError:
        raise

    except Exception as error:
        raise EvaluationError(
            f"Clustering evaluation failed: {error}"
        ) from error


def pd_is_missing(values: np.ndarray) -> bool:
    """Check for missing values without requiring pandas."""

    try:
        return bool(np.asarray(values != values).any())
    except (TypeError, ValueError):
        return False


def evaluate_model(
    task: str,
    **evaluation_data: Any,
) -> EvaluationResult:
    """Unified entry point for regression and clustering evaluation."""

    if not isinstance(task, str) or not task.strip():
        raise EvaluationError(
            "Task must be a non-empty string."
        )

    normalised_task = task.strip().lower()

    try:
        if normalised_task == "regression":
            return evaluate_regression(
                y_true=evaluation_data["y_true"],
                y_pred=evaluation_data["y_pred"],
            )

        if normalised_task == "clustering":
            return evaluate_clustering(
                X=evaluation_data["X"],
                labels=evaluation_data["labels"],
                ground_truth=evaluation_data.get("ground_truth"),
                inertia=evaluation_data.get("inertia"),
            )

        raise EvaluationError(
            f"Unsupported evaluation task '{task}'. "
            "Supported tasks: regression, clustering."
        )

    except KeyError as error:
        raise EvaluationError(
            f"Missing required evaluation argument: {error.args[0]}"
        ) from error
