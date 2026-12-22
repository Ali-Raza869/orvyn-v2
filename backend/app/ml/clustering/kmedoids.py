from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    pairwise_distances,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class KMedoidsClusteringError(Exception):
    """Raised when K-Medoids clustering fails."""


@dataclass
class KMedoidsClusteringResult:
    medoid_indices: np.ndarray
    medoid_points: np.ndarray
    labels: np.ndarray
    inertia: float
    metrics: dict
    feature_names: list[str]
    n_clusters: int
    n_iterations: int
    metric: str


def _initialise_medoids(
    distance_matrix,
    n_clusters,
    init,
    rng,
):
    n_samples = distance_matrix.shape[0]

    if init == "random":
        return rng.choice(
            n_samples,
            size=n_clusters,
            replace=False,
        )

    medoids = [
        int(rng.integers(n_samples))
    ]

    while len(medoids) < n_clusters:
        nearest_distances = np.min(
            distance_matrix[:, medoids],
            axis=1,
        )

        probabilities = nearest_distances ** 2

        probabilities[medoids] = 0

        total = probabilities.sum()

        if total == 0:
            remaining = np.setdiff1d(
                np.arange(n_samples),
                medoids,
            )

            next_medoid = int(rng.choice(remaining))
        else:
            probabilities /= total

            next_medoid = int(
                rng.choice(
                    n_samples,
                    p=probabilities,
                )
            )

        medoids.append(next_medoid)

    return np.array(medoids, dtype=int)


def _assign_clusters(distance_matrix, medoids):
    distances_to_medoids = distance_matrix[:, medoids]

    labels = np.argmin(
        distances_to_medoids,
        axis=1,
    )

    minimum_distances = np.min(
        distances_to_medoids,
        axis=1,
    )

    cost = float(np.sum(minimum_distances))

    return labels, cost


def _pam_optimisation(
    distance_matrix,
    initial_medoids,
    max_iter,
):
    medoids = initial_medoids.copy()

    labels, current_cost = _assign_clusters(
        distance_matrix,
        medoids,
    )

    iterations = 0

    for iteration in range(max_iter):
        best_cost = current_cost
        best_medoids = medoids.copy()

        non_medoids = np.setdiff1d(
            np.arange(distance_matrix.shape[0]),
            medoids,
        )

        for medoid_position in range(len(medoids)):
            for candidate in non_medoids:
                candidate_medoids = medoids.copy()

                candidate_medoids[medoid_position] = candidate

                _, candidate_cost = _assign_clusters(
                    distance_matrix,
                    candidate_medoids,
                )

                if candidate_cost < best_cost - 1e-10:
                    best_cost = candidate_cost
                    best_medoids = candidate_medoids.copy()

        iterations = iteration + 1

        if np.array_equal(best_medoids, medoids):
            break

        medoids = best_medoids
        current_cost = best_cost

    labels, current_cost = _assign_clusters(
        distance_matrix,
        medoids,
    )

    return medoids, labels, current_cost, iterations


def train_kmedoids(
    X,
    feature_names=None,
    n_clusters=3,
    metric="euclidean",
    init="k-medoids++",
    n_init=10,
    max_iter=300,
    random_state=42,
):
    if not isinstance(X, np.ndarray):
        raise KMedoidsClusteringError(
            "Input data must be a NumPy array."
        )

    if X.ndim != 2:
        raise KMedoidsClusteringError(
            "Input data must be two-dimensional."
        )

    if X.shape[0] < 3:
        raise KMedoidsClusteringError(
            "At least three observations are required."
        )

    if X.shape[1] < 1:
        raise KMedoidsClusteringError(
            "At least one feature is required."
        )

    if not np.isfinite(X).all():
        raise KMedoidsClusteringError(
            "Input data contains missing or infinite values."
        )

    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, int)
        or n_clusters < 2
        or n_clusters >= X.shape[0]
    ):
        raise KMedoidsClusteringError(
            "n_clusters must be at least 2 and less than the number of observations."
        )

    if metric not in ("euclidean", "manhattan"):
        raise KMedoidsClusteringError(
            "metric must be 'euclidean' or 'manhattan'."
        )

    if init not in ("random", "k-medoids++"):
        raise KMedoidsClusteringError(
            "init must be 'random' or 'k-medoids++'."
        )

    if (
        isinstance(n_init, bool)
        or not isinstance(n_init, int)
        or n_init < 1
    ):
        raise KMedoidsClusteringError(
            "n_init must be a positive integer."
        )

    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, int)
        or max_iter < 1
    ):
        raise KMedoidsClusteringError(
            "max_iter must be a positive integer."
        )

    if feature_names is None:
        feature_names = [
            f"Feature_{i + 1}"
            for i in range(X.shape[1])
        ]

    if len(feature_names) != X.shape[1]:
        raise KMedoidsClusteringError(
            "Feature name count must match the number of input features."
        )

    try:
        distance_matrix = pairwise_distances(
            X,
            metric=metric,
        )

        rng = np.random.default_rng(random_state)

        best_medoids = None
        best_labels = None
        best_cost = float("inf")
        best_iterations = 0

        for _ in range(n_init):
            initial_medoids = _initialise_medoids(
                distance_matrix,
                n_clusters,
                init,
                rng,
            )

            medoids, labels, cost, iterations = _pam_optimisation(
                distance_matrix,
                initial_medoids,
                max_iter,
            )

            if cost < best_cost:
                best_medoids = medoids.copy()
                best_labels = labels.copy()
                best_cost = cost
                best_iterations = iterations

        unique_labels = np.unique(best_labels)

        if len(unique_labels) < 2 or len(unique_labels) >= X.shape[0]:
            raise KMedoidsClusteringError(
                "The resulting clustering does not contain a valid number of clusters."
            )

        metrics = {
            "silhouette_score": float(
                silhouette_score(
                    X,
                    best_labels,
                    metric=metric,
                )
            ),
            "davies_bouldin_score": float(
                davies_bouldin_score(
                    X,
                    best_labels,
                )
            ),
            "calinski_harabasz_score": float(
                calinski_harabasz_score(
                    X,
                    best_labels,
                )
            ),
            "inertia": best_cost,
        }

        return KMedoidsClusteringResult(
            medoid_indices=best_medoids,
            medoid_points=X[best_medoids].copy(),
            labels=best_labels,
            inertia=best_cost,
            metrics=metrics,
            feature_names=list(feature_names),
            n_clusters=n_clusters,
            n_iterations=best_iterations,
            metric=metric,
        )

    except KMedoidsClusteringError:
        raise

    except Exception as error:
        raise KMedoidsClusteringError(
            f"K-Medoids clustering failed: {error}"
        ) from error