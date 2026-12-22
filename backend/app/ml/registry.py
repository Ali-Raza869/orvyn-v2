
from dataclasses import dataclass
from typing import Any, Callable


class ModelRegistryError(Exception):
    """Raised when model registry operations fail."""


@dataclass(frozen=True)
class ModelDefinition:
    """Metadata describing an available Orvyn ML model."""

    name: str
    algorithm: str
    family: str
    trainer: Callable[..., Any]
    description: str
    default_parameters: dict[str, Any]
    optimisable_parameters: tuple[str, ...]


MODEL_REGISTRY: dict[str, ModelDefinition] = {}


def register_model(model: ModelDefinition) -> None:
    """Register a model definition."""

    if not isinstance(model, ModelDefinition):
        raise ModelRegistryError(
            "Registration requires a ModelDefinition instance."
        )

    key = model.algorithm.lower().strip()

    if not key:
        raise ModelRegistryError(
            "Model algorithm identifier cannot be empty."
        )

    if key in MODEL_REGISTRY:
        raise ModelRegistryError(
            f"Model '{key}' is already registered."
        )

    if model.family not in {"regression", "clustering"}:
        raise ModelRegistryError(
            "Model family must be regression or clustering."
        )

    MODEL_REGISTRY[key] = model


def get_model(algorithm: str) -> ModelDefinition:
    """Retrieve a registered model."""

    if not isinstance(algorithm, str) or not algorithm.strip():
        raise ModelRegistryError(
            "Algorithm must be a non-empty string."
        )

    key = algorithm.lower().strip()

    if key not in MODEL_REGISTRY:
        raise ModelRegistryError(
            f"Model '{key}' is not registered."
        )

    return MODEL_REGISTRY[key]


def get_models(
    family: str | None = None,
) -> list[ModelDefinition]:
    """Return registered models, optionally filtered by family."""

    if family is None:
        return list(MODEL_REGISTRY.values())

    normalised_family = family.lower().strip()

    if normalised_family not in {"regression", "clustering"}:
        raise ModelRegistryError(
            "Family must be regression or clustering."
        )

    return [
        model
        for model in MODEL_REGISTRY.values()
        if model.family == normalised_family
    ]


def get_model_count() -> dict[str, int]:
    """Return the number of registered models by family."""

    regression_count = len(get_models("regression"))
    clustering_count = len(get_models("clustering"))

    return {
        "regression": regression_count,
        "clustering": clustering_count,
        "total": regression_count + clustering_count,
    }


def get_optimisable_parameters(
    algorithm: str,
) -> tuple[str, ...]:
    """Return the parameters available for optimisation."""

    return get_model(algorithm).optimisable_parameters


# --------------------------------------------------
# REGRESSION MODELS
# --------------------------------------------------

from .regression.linear import train_linear_regression
from .regression.polynomial import train_polynomial_regression
from .regression.ridge import train_ridge_regression
from .regression.lasso import train_lasso_regression
from .regression.elastic_net import train_elastic_net_regression
from .regression.decision_tree import train_decision_tree_regression
from .regression.random_forest import train_random_forest_regression
from .regression.gradient_boosting import train_gradient_boosting_regression


register_model(ModelDefinition(
    name="Linear Regression",
    algorithm="linear_regression",
    family="regression",
    trainer=train_linear_regression,
    description="Ordinary least-squares linear regression.",
    default_parameters={
        "fit_intercept": True,
    },
    optimisable_parameters=(
        "fit_intercept",
    ),
))

register_model(ModelDefinition(
    name="Polynomial Regression",
    algorithm="polynomial_regression",
    family="regression",
    trainer=train_polynomial_regression,
    description="Regression using polynomial feature transformations.",
    default_parameters={
        "degree": 2,
        "fit_intercept": True,
    },
    optimisable_parameters=(
        "degree",
        "fit_intercept",
    ),
))

register_model(ModelDefinition(
    name="Ridge Regression",
    algorithm="ridge_regression",
    family="regression",
    trainer=train_ridge_regression,
    description="Linear regression with L2 regularisation.",
    default_parameters={
        "alpha": 1.0,
        "fit_intercept": True,
    },
    optimisable_parameters=(
        "alpha",
        "fit_intercept",
    ),
))

register_model(ModelDefinition(
    name="Lasso Regression",
    algorithm="lasso_regression",
    family="regression",
    trainer=train_lasso_regression,
    description="Linear regression with L1 regularisation.",
    default_parameters={
        "alpha": 1.0,
        "fit_intercept": True,
        "max_iter": 10000,
    },
    optimisable_parameters=(
        "alpha",
        "fit_intercept",
        "max_iter",
    ),
))

register_model(ModelDefinition(
    name="Elastic Net Regression",
    algorithm="elastic_net_regression",
    family="regression",
    trainer=train_elastic_net_regression,
    description="Regression combining L1 and L2 regularisation.",
    default_parameters={
        "alpha": 1.0,
        "l1_ratio": 0.5,
        "fit_intercept": True,
        "max_iter": 10000,
    },
    optimisable_parameters=(
        "alpha",
        "l1_ratio",
        "fit_intercept",
        "max_iter",
    ),
))

register_model(ModelDefinition(
    name="Decision Tree Regression",
    algorithm="decision_tree_regression",
    family="regression",
    trainer=train_decision_tree_regression,
    description="Regression using decision tree splits.",
    default_parameters={
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    },
    optimisable_parameters=(
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "criterion",
    ),
))

register_model(ModelDefinition(
    name="Random Forest Regression",
    algorithm="random_forest_regression",
    family="regression",
    trainer=train_random_forest_regression,
    description="Ensemble regression using multiple decision trees.",
    default_parameters={
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    },
    optimisable_parameters=(
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
    ),
))

register_model(ModelDefinition(
    name="Gradient Boosting Regression",
    algorithm="gradient_boosting_regression",
    family="regression",
    trainer=train_gradient_boosting_regression,
    description="Sequential ensemble regression using gradient boosting.",
    default_parameters={
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "subsample": 1.0,
    },
    optimisable_parameters=(
        "n_estimators",
        "learning_rate",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "subsample",
    ),
))


# --------------------------------------------------
# CLUSTERING MODELS
# --------------------------------------------------

from .clustering.kmeans import train_kmeans
from .clustering.kmedoids import train_kmedoids
from .clustering.hierarchical import train_hierarchical_clustering
from .clustering.dbscan import train_dbscan
from .clustering.hdbscan import train_hdbscan
from .clustering.gaussian_mixture import train_gaussian_mixture
from .clustering.spectral import train_spectral_clustering


register_model(ModelDefinition(
    name="K-Means",
    algorithm="kmeans",
    family="clustering",
    trainer=train_kmeans,
    description="Centroid-based partition clustering.",
    default_parameters={
        "n_clusters": 3,
        "n_init": 10,
        "max_iter": 300,
    },
    optimisable_parameters=(
        "n_clusters",
        "init",
        "n_init",
        "max_iter",
        "tol",
    ),
))

register_model(ModelDefinition(
    name="K-Medoids",
    algorithm="kmedoids",
    family="clustering",
    trainer=train_kmedoids,
    description="Medoid-based partition clustering.",
    default_parameters={
        "n_clusters": 3,
        "metric": "euclidean",
        "n_init": 10,
    },
    optimisable_parameters=(
        "n_clusters",
        "metric",
        "init",
        "n_init",
        "max_iter",
    ),
))

register_model(ModelDefinition(
    name="Hierarchical Clustering",
    algorithm="hierarchical",
    family="clustering",
    trainer=train_hierarchical_clustering,
    description="Agglomerative hierarchical clustering.",
    default_parameters={
        "n_clusters": 3,
        "linkage_method": "ward",
        "distance_metric": "euclidean",
    },
    optimisable_parameters=(
        "n_clusters",
        "linkage_method",
        "distance_metric",
    ),
))

register_model(ModelDefinition(
    name="DBSCAN",
    algorithm="dbscan",
    family="clustering",
    trainer=train_dbscan,
    description="Density-based spatial clustering with noise detection.",
    default_parameters={
        "eps": 0.5,
        "min_samples": 5,
        "metric": "euclidean",
    },
    optimisable_parameters=(
        "eps",
        "min_samples",
        "metric",
        "algorithm",
        "leaf_size",
    ),
))

register_model(ModelDefinition(
    name="HDBSCAN",
    algorithm="hdbscan",
    family="clustering",
    trainer=train_hdbscan,
    description="Hierarchical density-based clustering.",
    default_parameters={
        "min_cluster_size": 5,
        "min_samples": None,
        "metric": "euclidean",
    },
    optimisable_parameters=(
        "min_cluster_size",
        "min_samples",
        "metric",
        "cluster_selection_method",
        "cluster_selection_epsilon",
    ),
))

register_model(ModelDefinition(
    name="Gaussian Mixture Models",
    algorithm="gaussian_mixture",
    family="clustering",
    trainer=train_gaussian_mixture,
    description="Probabilistic clustering using Gaussian mixtures.",
    default_parameters={
        "n_components": 3,
        "covariance_type": "full",
        "n_init": 1,
    },
    optimisable_parameters=(
        "n_components",
        "covariance_type",
        "tol",
        "reg_covar",
        "max_iter",
        "n_init",
    ),
))

register_model(ModelDefinition(
    name="Spectral Clustering",
    algorithm="spectral",
    family="clustering",
    trainer=train_spectral_clustering,
    description="Clustering using spectral graph decomposition.",
    default_parameters={
        "n_clusters": 3,
        "affinity": "rbf",
        "gamma": 1.0,
    },
    optimisable_parameters=(
        "n_clusters",
        "affinity",
        "gamma",
        "n_neighbors",
        "assign_labels",
        "n_init",
    ),
))
