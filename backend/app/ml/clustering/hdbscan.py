
from dataclasses import dataclass
from typing import Optional

import numpy as np
import hdbscan

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class HDBSCANClusteringError(Exception):
    """Raised when HDBSCAN clustering fails or receives invalid input."""


@dataclass
class HDBSCANClusteringResult:
    model: hdbscan.HDBSCAN
    labels: np.ndarray
    probabilities: np.ndarray
    cluster_persistence: np.ndarray
    outlier_scores: np.ndarray
    n_clusters: int
    n_noise: int
    noise_ratio: float
    cluster_sizes: dict
    metrics: dict
    feature_names: list[str]
    min_cluster_size: int
    min_samples: Optional[int]
    metric: str
    cluster_selection_method: str


def train_hdbscan(
    X,
    feature_names=None,
    min_cluster_size=5,
    min_samples=None,
    metric="euclidean",
    cluster_selection_method="eom",
    cluster_selection_epsilon=0.0,
    allow_single_cluster=False,
    prediction_data=False,
):
    """
    Train an HDBSCAN clustering model.

    Parameters
    ----------
    X : array-like
        Numeric feature matrix.

    feature_names : list[str], optional
        Names of the input features.

    min_cluster_size : int
        Minimum number of observations required to form a cluster.

    min_samples : int, optional
        Controls how conservative clustering is.
        Defaults to min_cluster_size when None.

    metric : str
        Distance metric used to calculate point distances.

    cluster_selection_method : str
        Either 'eom' or 'leaf'.

    cluster_selection_epsilon : float
        Distance threshold for merging clusters.

    allow_single_cluster : bool
        Whether to permit a single cluster.

    prediction_data : bool
        Whether to generate additional data for approximate prediction.

    Returns
    -------
    HDBSCANClusteringResult
        Model, assignments, probabilities, outlier scores and metrics.
    """

    try:
        X = np.asarray(X, dtype=float)

        # Validate dataset dimensions.
        if X.ndim != 2:
            raise HDBSCANClusteringError(
                "Input data must be a two-dimensional feature matrix."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise HDBSCANClusteringError(
                "At least two observations are required."
            )

        if n_features < 1:
            raise HDBSCANClusteringError(
                "At least one feature is required."
            )

        if not np.isfinite(X).all():
            raise HDBSCANClusteringError(
                "Input data contains missing or infinite values. "
                "Preprocess the dataset before clustering."
            )

        # Validate feature names.
        if feature_names is None:
            feature_names = [
                f"Feature_{i + 1}" for i in range(n_features)
            ]
        else:
            feature_names = list(feature_names)

            if len(feature_names) != n_features:
                raise HDBSCANClusteringError(
                    "Number of feature names must match the number "
                    "of input features."
                )

        # Validate parameters.
        if not isinstance(min_cluster_size, int) or min_cluster_size < 2:
            raise HDBSCANClusteringError(
                "min_cluster_size must be an integer of at least 2."
            )

        if min_cluster_size > n_samples:
            raise HDBSCANClusteringError(
                "min_cluster_size cannot exceed the number of observations."
            )

        if min_samples is not None:
            if not isinstance(min_samples, int) or min_samples < 1:
                raise HDBSCANClusteringError(
                    "min_samples must be a positive integer or None."
                )

        if cluster_selection_method not in {"eom", "leaf"}:
            raise HDBSCANClusteringError(
                "cluster_selection_method must be 'eom' or 'leaf'."
            )

        if cluster_selection_epsilon < 0:
            raise HDBSCANClusteringError(
                "cluster_selection_epsilon cannot be negative."
            )

        # Initialise and train HDBSCAN.
        model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            cluster_selection_method=cluster_selection_method,
            cluster_selection_epsilon=cluster_selection_epsilon,
            allow_single_cluster=allow_single_cluster,
            prediction_data=prediction_data,
        )

        model.fit(X)

        # Extract clustering results.
        labels = model.labels_
        probabilities = model.probabilities_
        cluster_persistence = model.cluster_persistence_
        outlier_scores = model.outlier_scores_

        unique_labels = sorted(
            label for label in np.unique(labels) if label != -1
        )

        n_clusters = len(unique_labels)

        n_noise = int(np.sum(labels == -1))

        noise_ratio = n_noise / n_samples

        # Calculate cluster sizes.
        cluster_sizes = {
            int(label): int(np.sum(labels == label))
            for label in unique_labels
        }

        # Evaluate clustering quality using non-noise observations.
        non_noise_mask = labels != -1

        X_clustered = X[non_noise_mask]
        labels_clustered = labels[non_noise_mask]

        metrics = {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
        }

        if (
            n_clusters >= 2
            and len(X_clustered) > n_clusters
        ):
            metrics["silhouette_score"] = float(
                silhouette_score(
                    X_clustered,
                    labels_clustered,
                    metric=metric,
                )
            )

            metrics["davies_bouldin_score"] = float(
                davies_bouldin_score(
                    X_clustered,
                    labels_clustered,
                )
            )

            metrics["calinski_harabasz_score"] = float(
                calinski_harabasz_score(
                    X_clustered,
                    labels_clustered,
                )
            )

        return HDBSCANClusteringResult(
            model=model,
            labels=labels,
            probabilities=probabilities,
            cluster_persistence=cluster_persistence,
            outlier_scores=outlier_scores,
            n_clusters=n_clusters,
            n_noise=n_noise,
            noise_ratio=float(noise_ratio),
            cluster_sizes=cluster_sizes,
            metrics=metrics,
            feature_names=feature_names,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            cluster_selection_method=cluster_selection_method,
        )

    except HDBSCANClusteringError:
        raise

    except Exception as error:
        raise HDBSCANClusteringError(
            f"HDBSCAN clustering failed: {error}"
        ) from error
