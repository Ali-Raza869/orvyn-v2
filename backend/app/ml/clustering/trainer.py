
from dataclasses import dataclass
from typing import Any

import numpy as np

from .kmeans import train_kmeans
from .kmedoids import train_kmedoids
from .hierarchical import train_hierarchical_clustering
from .dbscan import train_dbscan
from .hdbscan import train_hdbscan
from .gaussian_mixture import train_gaussian_mixture
from .spectral import train_spectral_clustering


class ClusteringTrainingError(Exception):
    """Raised when unified clustering training fails."""


@dataclass
class ClusteringTrainingResult:
    """Standardised output containing common and algorithm-specific results."""

    algorithm: str
    labels: np.ndarray
    n_clusters: int
    cluster_sizes: dict[int, int]
    n_noise: int
    metrics: dict[str, Any]
    feature_names: list[str] | None
    model: Any
    native_result: Any


CLUSTERING_TRAINERS = {
    "kmeans": train_kmeans,
    "kmedoids": train_kmedoids,
    "hierarchical": train_hierarchical_clustering,
    "dbscan": train_dbscan,
    "hdbscan": train_hdbscan,
    "gaussian_mixture": train_gaussian_mixture,
    "spectral": train_spectral_clustering,
}

ALGORITHM_ALIASES = {
    "k_means": "kmeans",
    "k_medoids": "kmedoids",
    "hierarchical_clustering": "hierarchical",
    "gaussian_mixture_model": "gaussian_mixture",
    "gmm": "gaussian_mixture",
    "spectral_clustering": "spectral",
}


def get_supported_clustering_algorithms() -> list[str]:
    """Return the canonical identifiers of supported clustering algorithms."""

    return list(CLUSTERING_TRAINERS.keys())


def train_clustering(
    algorithm: str,
    X: Any,
    feature_names: list[str] | None = None,
    **parameters: Any,
) -> ClusteringTrainingResult:
    """
    Train a clustering model through a unified entry point.

    Algorithm-specific parameters are forwarded to the selected trainer.
    The original algorithm result is retained in native_result.
    """

    if not isinstance(algorithm, str) or not algorithm.strip():
        raise ClusteringTrainingError(
            "Algorithm must be a non-empty string."
        )

    normalised_algorithm = algorithm.strip().lower()
    normalised_algorithm = normalised_algorithm.replace("-", "_")
    normalised_algorithm = normalised_algorithm.replace(" ", "_")

    canonical_algorithm = ALGORITHM_ALIASES.get(
        normalised_algorithm,
        normalised_algorithm,
    )

    trainer = CLUSTERING_TRAINERS.get(canonical_algorithm)

    if trainer is None:
        supported = ", ".join(get_supported_clustering_algorithms())

        raise ClusteringTrainingError(
            f"Unsupported clustering algorithm '{algorithm}'. "
            f"Supported algorithms: {supported}."
        )

    try:
        native_result = trainer(
            X,
            feature_names=feature_names,
            **parameters,
        )

        labels = np.asarray(native_result.labels)

        cluster_sizes = {
            int(label): int(np.sum(labels == label))
            for label in np.unique(labels)
            if int(label) != -1
        }

        n_clusters = len(cluster_sizes)
        n_noise = int(np.sum(labels == -1))

        return ClusteringTrainingResult(
            algorithm=canonical_algorithm,
            labels=labels,
            n_clusters=n_clusters,
            cluster_sizes=cluster_sizes,
            n_noise=n_noise,
            metrics=native_result.metrics,
            feature_names=native_result.feature_names,
            model=getattr(native_result, "model", None),
            native_result=native_result,
        )

    except ClusteringTrainingError:
        raise

    except Exception as error:
        raise ClusteringTrainingError(
            f"Failed to train {canonical_algorithm} clustering: {error}"
        ) from error
