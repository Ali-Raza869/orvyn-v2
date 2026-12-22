
from dataclasses import dataclass

import numpy as np

from sklearn.cluster import SpectralClustering
from sklearn.manifold import spectral_embedding
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics.pairwise import rbf_kernel


class SpectralClusteringError(Exception):
    """Raised when spectral clustering fails or receives invalid input."""


@dataclass
class SpectralClusteringResult:
    model: SpectralClustering
    labels: np.ndarray
    embedding: np.ndarray
    eigenvalues: np.ndarray
    affinity_matrix: np.ndarray
    cluster_sizes: dict
    n_clusters: int
    metrics: dict
    feature_names: list[str]
    affinity: str
    assign_labels: str


def train_spectral_clustering(
    X,
    feature_names=None,
    n_clusters=3,
    affinity="rbf",
    gamma=1.0,
    n_neighbors=10,
    assign_labels="kmeans",
    n_init=10,
    eigen_solver=None,
    random_state=42,
):
    """
    Train a Spectral Clustering model.

    Parameters
    ----------
    X : array-like
        Numeric feature matrix.

    feature_names : list[str], optional
        Names of input features.

    n_clusters : int
        Number of clusters to identify.

    affinity : str
        Affinity construction method:
        'rbf', 'nearest_neighbors', or 'precomputed'.

    gamma : float
        RBF kernel coefficient.

    n_neighbors : int
        Number of neighbours for nearest-neighbour affinity.

    assign_labels : str
        Label assignment strategy: 'kmeans' or 'discretize'.

    n_init : int
        Number of K-Means initialisations.

    eigen_solver : str, optional
        Eigenvalue solver: 'arpack', 'lobpcg', or 'amg'.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    SpectralClusteringResult
        Cluster assignments, spectral embedding,
        eigenvalues, affinity matrix and evaluation metrics.
    """

    try:
        X = np.asarray(X, dtype=float)

        # Validate input dimensions.
        if X.ndim != 2:
            raise SpectralClusteringError(
                "Input data must be a two-dimensional feature matrix."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise SpectralClusteringError(
                "At least two observations are required."
            )

        if n_features < 1:
            raise SpectralClusteringError(
                "At least one feature is required."
            )

        if not np.isfinite(X).all():
            raise SpectralClusteringError(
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
                raise SpectralClusteringError(
                    "Number of feature names must match "
                    "the number of input features."
                )

        # Validate clustering parameters.
        if (
            not isinstance(n_clusters, int)
            or not 2 <= n_clusters <= n_samples
        ):
            raise SpectralClusteringError(
                "n_clusters must be an integer between 2 "
                "and the number of observations."
            )

        if affinity not in {
            "rbf",
            "nearest_neighbors",
            "precomputed",
        }:
            raise SpectralClusteringError(
                "Invalid affinity. Use rbf, nearest_neighbors, "
                "or precomputed."
            )

        if gamma <= 0:
            raise SpectralClusteringError(
                "gamma must be positive."
            )

        if (
            not isinstance(n_neighbors, int)
            or not 1 <= n_neighbors < n_samples
        ):
            raise SpectralClusteringError(
                "n_neighbors must be between 1 and "
                "the number of observations minus 1."
            )

        if assign_labels not in {"kmeans", "discretize"}:
            raise SpectralClusteringError(
                "assign_labels must be 'kmeans' or 'discretize'."
            )

        if not isinstance(n_init, int) or n_init < 1:
            raise SpectralClusteringError(
                "n_init must be a positive integer."
            )

        if eigen_solver not in {None, "arpack", "lobpcg", "amg"}:
            raise SpectralClusteringError(
                "Invalid eigen_solver."
            )

        # Construct affinity matrix.
        if affinity == "rbf":
            affinity_matrix = rbf_kernel(
                X,
                gamma=gamma,
            )

        elif affinity == "nearest_neighbors":
            graph = kneighbors_graph(
                X,
                n_neighbors=n_neighbors,
                mode="connectivity",
                include_self=True,
            )

            affinity_matrix = graph.maximum(graph.T).toarray()

        else:
            if X.shape[0] != X.shape[1]:
                raise SpectralClusteringError(
                    "For precomputed affinity, X must be "
                    "a square affinity matrix."
                )

            affinity_matrix = X.copy()

            if not np.allclose(
                affinity_matrix,
                affinity_matrix.T,
                atol=1e-8,
            ):
                raise SpectralClusteringError(
                    "Precomputed affinity matrix must be symmetric."
                )

            if np.any(affinity_matrix < 0):
                raise SpectralClusteringError(
                    "Affinity values cannot be negative."
                )

            if not np.allclose(
                np.diag(affinity_matrix),
                0,
                atol=1e-8,
            ):
                raise SpectralClusteringError(
                    "Precomputed affinity matrix must have "
                    "a zero diagonal."
                )

        if not np.isfinite(affinity_matrix).all():
            raise SpectralClusteringError(
                "Affinity matrix contains non-finite values."
            )

        # Train Spectral Clustering.
        model = SpectralClustering(
            n_clusters=n_clusters,
            eigen_solver=eigen_solver,
            n_components=n_clusters,
            random_state=random_state,
            n_init=n_init,
            gamma=gamma,
            affinity=affinity,
            n_neighbors=n_neighbors,
            assign_labels=assign_labels,
        )

        labels = model.fit_predict(
            affinity_matrix if affinity == "precomputed" else X
        )

        # Generate spectral embedding.
        # Use the normalised graph Laplacian eigenvectors.
        embedding = spectral_embedding(
            affinity_matrix,
            n_components=n_clusters,
            eigen_solver=eigen_solver,
            random_state=random_state,
            drop_first=False,
        )

        # Calculate eigenvalues from the normalised graph Laplacian.
        degree_matrix = np.diag(
            np.sum(affinity_matrix, axis=1)
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            inverse_sqrt_degree = np.diag(
                1.0 / np.sqrt(np.diag(degree_matrix))
            )

        inverse_sqrt_degree[
            ~np.isfinite(inverse_sqrt_degree)
        ] = 0.0

        identity = np.eye(n_samples)

        normalised_laplacian = (
            identity
            - inverse_sqrt_degree
            @ affinity_matrix
            @ inverse_sqrt_degree
        )

        eigenvalues = np.linalg.eigvalsh(
            normalised_laplacian
        )

        eigenvalues = np.sort(eigenvalues)[:n_clusters]

        # Calculate cluster sizes.
        unique_labels = np.unique(labels)

        cluster_sizes = {
            int(label): int(np.sum(labels == label))
            for label in unique_labels
        }

        # Calculate evaluation metrics.
        metrics = {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
        }

        if len(unique_labels) >= 2 and n_samples > len(unique_labels):
            evaluation_X = (
                affinity_matrix if affinity == "precomputed" else X
            )

            metrics["silhouette_score"] = float(
                silhouette_score(
                    evaluation_X,
                    labels,
                )
            )

            metrics["davies_bouldin_score"] = float(
                davies_bouldin_score(
                    evaluation_X,
                    labels,
                )
            )

            metrics["calinski_harabasz_score"] = float(
                calinski_harabasz_score(
                    evaluation_X,
                    labels,
                )
            )

        return SpectralClusteringResult(
            model=model,
            labels=labels,
            embedding=embedding,
            eigenvalues=eigenvalues,
            affinity_matrix=affinity_matrix,
            cluster_sizes=cluster_sizes,
            n_clusters=len(unique_labels),
            metrics=metrics,
            feature_names=feature_names,
            affinity=affinity,
            assign_labels=assign_labels,
        )

    except SpectralClusteringError:
        raise

    except Exception as error:
        raise SpectralClusteringError(
            f"Spectral clustering failed: {error}"
        ) from error
