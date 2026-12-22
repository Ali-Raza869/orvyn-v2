
from dataclasses import dataclass

import numpy as np

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class GaussianMixtureClusteringError(Exception):
    """Raised when Gaussian Mixture clustering fails."""


@dataclass
class GaussianMixtureClusteringResult:
    model: GaussianMixture
    labels: np.ndarray
    probabilities: np.ndarray
    cluster_centers: np.ndarray
    covariance_matrices: np.ndarray
    weights: np.ndarray
    means: np.ndarray
    aic: float
    bic: float
    lower_bound: float
    n_components: int
    n_iterations: int
    converged: bool
    cluster_sizes: dict
    metrics: dict
    feature_names: list[str]
    covariance_type: str


def train_gaussian_mixture(
    X,
    feature_names=None,
    n_components=3,
    covariance_type="full",
    tol=0.001,
    reg_covar=1e-6,
    max_iter=100,
    n_init=1,
    init_params="kmeans",
    random_state=42,
):
    """
    Train a Gaussian Mixture Model for clustering.

    Parameters
    ----------
    X : array-like
        Numeric feature matrix.

    feature_names : list[str], optional
        Names of input features.

    n_components : int
        Number of Gaussian distributions.

    covariance_type : str
        Covariance structure: full, tied, diag or spherical.

    tol : float
        Convergence threshold.

    reg_covar : float
        Non-negative covariance regularisation.

    max_iter : int
        Maximum number of EM iterations.

    n_init : int
        Number of initialisations.

    init_params : str
        Initialisation method.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    GaussianMixtureClusteringResult
        Trained model, assignments, probabilities and metrics.
    """

    try:
        X = np.asarray(X, dtype=float)

        # Validate input dimensions.
        if X.ndim != 2:
            raise GaussianMixtureClusteringError(
                "Input data must be a two-dimensional feature matrix."
            )

        n_samples, n_features = X.shape

        if n_samples < 2:
            raise GaussianMixtureClusteringError(
                "At least two observations are required."
            )

        if n_features < 1:
            raise GaussianMixtureClusteringError(
                "At least one feature is required."
            )

        if not np.isfinite(X).all():
            raise GaussianMixtureClusteringError(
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
                raise GaussianMixtureClusteringError(
                    "Number of feature names must match "
                    "the number of input features."
                )

        # Validate model parameters.
        if not isinstance(n_components, int) or not 1 <= n_components <= n_samples:
            raise GaussianMixtureClusteringError(
                "n_components must be an integer between 1 "
                "and the number of observations."
            )

        if covariance_type not in {
            "full",
            "tied",
            "diag",
            "spherical",
        }:
            raise GaussianMixtureClusteringError(
                "Invalid covariance_type. Use full, tied, diag or spherical."
            )

        if tol < 0:
            raise GaussianMixtureClusteringError(
                "tol cannot be negative."
            )

        if reg_covar < 0:
            raise GaussianMixtureClusteringError(
                "reg_covar cannot be negative."
            )

        if not isinstance(max_iter, int) or max_iter < 1:
            raise GaussianMixtureClusteringError(
                "max_iter must be a positive integer."
            )

        if not isinstance(n_init, int) or n_init < 1:
            raise GaussianMixtureClusteringError(
                "n_init must be a positive integer."
            )

        # Initialise and train the Gaussian Mixture Model.
        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            tol=tol,
            reg_covar=reg_covar,
            max_iter=max_iter,
            n_init=n_init,
            init_params=init_params,
            random_state=random_state,
        )

        model.fit(X)

        # Generate cluster assignments and probabilities.
        labels = model.predict(X)
        probabilities = model.predict_proba(X)

        # Extract model parameters.
        cluster_centers = model.means_
        covariance_matrices = model.covariances_
        weights = model.weights_
        means = model.means_

        aic = float(model.aic(X))
        bic = float(model.bic(X))

        lower_bound = float(model.lower_bound_)

        n_iterations = int(model.n_iter_)
        converged = bool(model.converged_)

        # Calculate cluster sizes.
        cluster_sizes = {
            int(label): int(np.sum(labels == label))
            for label in np.unique(labels)
        }

        # Calculate clustering evaluation metrics.
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)

        metrics = {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
        }

        if n_clusters >= 2 and n_samples > n_clusters:
            metrics["silhouette_score"] = float(
                silhouette_score(X, labels)
            )

            metrics["davies_bouldin_score"] = float(
                davies_bouldin_score(X, labels)
            )

            metrics["calinski_harabasz_score"] = float(
                calinski_harabasz_score(X, labels)
            )

        return GaussianMixtureClusteringResult(
            model=model,
            labels=labels,
            probabilities=probabilities,
            cluster_centers=cluster_centers,
            covariance_matrices=covariance_matrices,
            weights=weights,
            means=means,
            aic=aic,
            bic=bic,
            lower_bound=lower_bound,
            n_components=n_components,
            n_iterations=n_iterations,
            converged=converged,
            cluster_sizes=cluster_sizes,
            metrics=metrics,
            feature_names=feature_names,
            covariance_type=covariance_type,
        )

    except GaussianMixtureClusteringError:
        raise

    except Exception as error:
        raise GaussianMixtureClusteringError(
            f"Gaussian Mixture clustering failed: {error}"
        ) from error
