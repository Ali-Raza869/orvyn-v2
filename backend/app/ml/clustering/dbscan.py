from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class DBSCANClusteringError(Exception):
    """Raised when DBSCAN clustering fails."""


@dataclass
class DBSCANClusteringResult:
    model: DBSCAN
    labels: np.ndarray
    core_sample_indices: np.ndarray
    core_samples: np.ndarray
    n_clusters: int
    n_noise: int
    noise_ratio: float
    metrics: dict
    feature_names: list[str]
    eps: float
    min_samples: int
    metric: str


def train_dbscan(
    X,
    feature_names=None,
    eps=0.5,
    min_samples=5,
    metric="euclidean",
    algorithm="auto",
    leaf_size=30,
    p=2,
):
    if not isinstance(X, np.ndarray):
        raise DBSCANClusteringError(
            "Input data must be a NumPy array."
        )

    if X.ndim != 2:
        raise DBSCANClusteringError(
            "Input data must be two-dimensional."
        )

    if X.shape[0] < 2:
        raise DBSCANClusteringError(
            "At least two observations are required."
        )

    if X.shape[1] < 1:
        raise DBSCANClusteringError(
            "At least one feature is required."
        )

    if not np.isfinite(X).all():
        raise DBSCANClusteringError(
            "Input data contains missing or infinite values."
        )

    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not np.isfinite(eps)
        or eps <= 0
    ):
        raise DBSCANClusteringError(
            "eps must be a positive finite number."
        )

    if (
        isinstance(min_samples, bool)
        or not isinstance(min_samples, int)
        or min_samples < 1
    ):
        raise DBSCANClusteringError(
            "min_samples must be a positive integer."
        )

    if algorithm not in ("auto", "ball_tree", "kd_tree", "brute"):
        raise DBSCANClusteringError(
            "Unsupported neighbour search algorithm."
        )

    if (
        isinstance(leaf_size, bool)
        or not isinstance(leaf_size, int)
        or leaf_size < 1
    ):
        raise DBSCANClusteringError(
            "leaf_size must be a positive integer."
        )

    if (
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not np.isfinite(p)
        or p <= 0
    ):
        raise DBSCANClusteringError(
            "p must be a positive finite number."
        )

    if feature_names is None:
        feature_names = [
            f"Feature_{i + 1}"
            for i in range(X.shape[1])
        ]

    if len(feature_names) != X.shape[1]:
        raise DBSCANClusteringError(
            "Feature name count must match the number of input features."
        )

    try:
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            algorithm=algorithm,
            leaf_size=leaf_size,
            p=p,
        )

        labels = model.fit_predict(X)

        unique_labels = set(labels)
        unique_labels.discard(-1)

        n_clusters = len(unique_labels)
        n_noise = int(np.sum(labels == -1))
        noise_ratio = float(n_noise / len(X))

        metrics = {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
        }

        non_noise_mask = labels != -1
        non_noise_labels = labels[non_noise_mask]
        non_noise_data = X[non_noise_mask]

        if (
            n_clusters >= 2
            and len(non_noise_data) > n_clusters
        ):
            metrics = {
                "silhouette_score": float(
                    silhouette_score(
                        non_noise_data,
                        non_noise_labels,
                        metric=metric,
                    )
                ),
                "davies_bouldin_score": float(
                    davies_bouldin_score(
                        non_noise_data,
                        non_noise_labels,
                    )
                ),
                "calinski_harabasz_score": float(
                    calinski_harabasz_score(
                        non_noise_data,
                        non_noise_labels,
                    )
                ),
            }

        return DBSCANClusteringResult(
            model=model,
            labels=labels,
            core_sample_indices=model.core_sample_indices_,
            core_samples=X[model.core_sample_indices_].copy(),
            n_clusters=n_clusters,
            n_noise=n_noise,
            noise_ratio=noise_ratio,
            metrics=metrics,
            feature_names=list(feature_names),
            eps=float(eps),
            min_samples=min_samples,
            metric=metric,
        )

    except DBSCANClusteringError:
        raise

    except Exception as error:
        raise DBSCANClusteringError(
            f"DBSCAN clustering failed: {error}"
        ) from error