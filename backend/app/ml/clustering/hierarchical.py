from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class HierarchicalClusteringError(Exception):
    """Raised when hierarchical clustering fails."""


@dataclass
class HierarchicalClusteringResult:
    labels: np.ndarray
    linkage_matrix: np.ndarray
    distance_matrix: np.ndarray
    metrics: dict
    feature_names: list[str]
    n_clusters: int
    linkage_method: str
    distance_metric: str


def train_hierarchical_clustering(
    X,
    feature_names=None,
    n_clusters=3,
    linkage_method="ward",
    distance_metric="euclidean",
):
    if not isinstance(X, np.ndarray):
        raise HierarchicalClusteringError(
            "Input data must be a NumPy array."
        )

    if X.ndim != 2:
        raise HierarchicalClusteringError(
            "Input data must be two-dimensional."
        )

    if X.shape[0] < 3:
        raise HierarchicalClusteringError(
            "At least three observations are required."
        )

    if X.shape[1] < 1:
        raise HierarchicalClusteringError(
            "At least one feature is required."
        )

    if not np.isfinite(X).all():
        raise HierarchicalClusteringError(
            "Input data contains missing or infinite values."
        )

    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, int)
        or n_clusters < 2
        or n_clusters >= X.shape[0]
    ):
        raise HierarchicalClusteringError(
            "n_clusters must be at least 2 and less than the number of observations."
        )

    valid_linkage_methods = (
        "single",
        "complete",
        "average",
        "weighted",
        "centroid",
        "median",
        "ward",
    )

    if linkage_method not in valid_linkage_methods:
        raise HierarchicalClusteringError(
            f"linkage_method must be one of {valid_linkage_methods}."
        )

    if distance_metric not in (
        "euclidean",
        "cityblock",
        "cosine",
        "chebyshev",
        "minkowski",
    ):
        raise HierarchicalClusteringError(
            "Unsupported distance metric."
        )

    if linkage_method == "ward" and distance_metric != "euclidean":
        raise HierarchicalClusteringError(
            "Ward linkage requires the Euclidean distance metric."
        )

    if feature_names is None:
        feature_names = [
            f"Feature_{i + 1}"
            for i in range(X.shape[1])
        ]

    if len(feature_names) != X.shape[1]:
        raise HierarchicalClusteringError(
            "Feature name count must match the number of input features."
        )

    try:
        condensed_distances = pdist(
            X,
            metric=distance_metric,
        )

        distance_matrix = squareform(
            condensed_distances
        )

        linkage_matrix = linkage(
            condensed_distances,
            method=linkage_method,
        )

        labels = fcluster(
            linkage_matrix,
            t=n_clusters,
            criterion="maxclust",
        )

        labels = labels - 1

        unique_labels = np.unique(labels)

        if len(unique_labels) < 2 or len(unique_labels) >= X.shape[0]:
            raise HierarchicalClusteringError(
                "The resulting clustering does not contain a valid number of clusters."
            )

        metrics = {
            "silhouette_score": float(
                silhouette_score(
                    X,
                    labels,
                    metric=distance_metric,
                )
            ),
            "davies_bouldin_score": float(
                davies_bouldin_score(
                    X,
                    labels,
                )
            ),
            "calinski_harabasz_score": float(
                calinski_harabasz_score(
                    X,
                    labels,
                )
            ),
        }

        return HierarchicalClusteringResult(
            labels=labels,
            linkage_matrix=linkage_matrix,
            distance_matrix=distance_matrix,
            metrics=metrics,
            feature_names=list(feature_names),
            n_clusters=len(unique_labels),
            linkage_method=linkage_method,
            distance_metric=distance_metric,
        )

    except HierarchicalClusteringError:
        raise

    except Exception as error:
        raise HierarchicalClusteringError(
            f"Hierarchical clustering failed: {error}"
        ) from error