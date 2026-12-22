from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class KMeansClusteringError(Exception):
    """Raised when K-Means clustering fails."""


@dataclass
class KMeansClusteringResult:
    model: KMeans
    labels: np.ndarray
    cluster_centers: np.ndarray
    inertia: float
    metrics: dict
    feature_names: list[str]
    n_clusters: int
    n_iterations: int


def train_kmeans(
    X,
    feature_names=None,
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    tol=0.0001,
    random_state=42,
):
    if not isinstance(X, (np.ndarray,)):
        raise KMeansClusteringError(
            "Input data must be a NumPy array."
        )

    if X.ndim != 2:
        raise KMeansClusteringError(
            "Input data must be two-dimensional."
        )

    if X.shape[0] < 2:
        raise KMeansClusteringError(
            "At least two observations are required."
        )

    if X.shape[1] < 1:
        raise KMeansClusteringError(
            "At least one feature is required."
        )

    if not np.isfinite(X).all():
        raise KMeansClusteringError(
            "Input data contains missing or infinite values."
        )

    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int):
        raise KMeansClusteringError(
            "n_clusters must be a positive integer."
        )

    if n_clusters < 2 or n_clusters >= X.shape[0]:
        raise KMeansClusteringError(
            "n_clusters must be at least 2 and less than the number of observations."
        )

    if isinstance(n_init, bool) or not isinstance(n_init, int) or n_init < 1:
        raise KMeansClusteringError(
            "n_init must be a positive integer."
        )

    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise KMeansClusteringError(
            "max_iter must be a positive integer."
        )

    if not np.isfinite(tol) or tol < 0:
        raise KMeansClusteringError(
            "tol must be a finite non-negative number."
        )

    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
    ):
        raise KMeansClusteringError(
            "random_state must be an integer or None."
        )

    if init not in ("k-means++", "random"):
        raise KMeansClusteringError(
            "init must be 'k-means++' or 'random'."
        )

    if feature_names is None:
        feature_names = [
            f"Feature_{i + 1}"
            for i in range(X.shape[1])
        ]

    if len(feature_names) != X.shape[1]:
        raise KMeansClusteringError(
            "Feature name count must match the number of input features."
        )

    try:
        model = KMeans(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )

        labels = model.fit_predict(X)

        unique_labels = np.unique(labels)

        if len(unique_labels) < 2 or len(unique_labels) >= X.shape[0]:
            raise KMeansClusteringError(
                "The resulting clustering does not contain a valid number of clusters."
            )

        metrics = {
            "silhouette_score": float(
                silhouette_score(X, labels)
            ),
            "davies_bouldin_score": float(
                davies_bouldin_score(X, labels)
            ),
            "calinski_harabasz_score": float(
                calinski_harabasz_score(X, labels)
            ),
            "inertia": float(model.inertia_),
        }

        return KMeansClusteringResult(
            model=model,
            labels=labels,
            cluster_centers=model.cluster_centers_,
            inertia=float(model.inertia_),
            metrics=metrics,
            feature_names=list(feature_names),
            n_clusters=n_clusters,
            n_iterations=int(model.n_iter_),
        )

    except KMeansClusteringError:
        raise

    except Exception as error:
        raise KMeansClusteringError(
            f"K-Means clustering failed: {error}"
        ) from error