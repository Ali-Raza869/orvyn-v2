import numpy as np
import pandas as pd

from app.ml.registry import get_models
from app.ml.optimisation.adapter import optimise_registered_regression
from app.ml.optimisation.clustering_adapter import (
    optimise_registered_clustering,
)


def create_dataset():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[0, 0], scale=0.5, size=(50, 2))
    cluster_2 = rng.normal(loc=[5, 5], scale=0.5, size=(50, 2))
    cluster_3 = rng.normal(loc=[10, 0], scale=0.5, size=(50, 2))

    X = np.vstack([cluster_1, cluster_2, cluster_3])

    y = (
        10
        + 2 * X[:, 0]
        - 3 * X[:, 1]
        + rng.normal(0, 0.2, size=150)
    )

    regression_data = pd.DataFrame(
        {
            "Feature_1": X[:, 0],
            "Feature_2": X[:, 1],
            "Target": y,
        }
    )

    clustering_data = pd.DataFrame(
        X,
        columns=["Feature_1", "Feature_2"],
    )

    return regression_data, clustering_data


def test_registry_integration():
    regression_models = get_models(family="regression")
    clustering_models = get_models(family="clustering")

    print("\nMODEL REGISTRY INTEGRATION")
    print("=" * 45)
    print("Regression models:", len(regression_models))
    print("Clustering models:", len(clustering_models))
    print("Total models:", len(regression_models) + len(clustering_models))

    assert len(regression_models) == 8
    assert len(clustering_models) == 7

    for model in regression_models + clustering_models:
        assert callable(model.trainer)

    print("All 15 registered trainers are callable.")


def test_regression_optimisation_integration():
    regression_data, _ = create_dataset()

    result = optimise_registered_regression(
        dataframe=regression_data,
        algorithm="ridge_regression",
        target="Target",
        features=["Feature_1", "Feature_2"],
        parameter_space={
            "alpha": [0.1, 1.0, 10.0],
        },
        method="grid",
        scoring="neg_root_mean_squared_error",
        cv=3,
    )

    print("\nREGRESSION OPTIMISATION INTEGRATION")
    print("=" * 45)
    print("Algorithm:", result.algorithm)
    print("Best parameters:", result.best_parameters)
    print("Best score:", round(result.best_score, 6))
    print("Candidates evaluated:", result.total_candidates)

    assert result.best_estimator is not None
    assert result.total_candidates == 3


def test_clustering_optimisation_integration():
    _, clustering_data = create_dataset()

    result = optimise_registered_clustering(
        dataframe=clustering_data,
        algorithm="kmeans",
        parameter_space={
            "n_clusters": [2, 3, 4],
        },
        method="grid",
        metric="silhouette_score",
    )

    print("\nCLUSTERING OPTIMISATION INTEGRATION")
    print("=" * 45)
    print("Algorithm:", result.algorithm)
    print("Best parameters:", result.best_parameters)
    print("Best score:", round(result.best_score, 6))
    print("Candidates evaluated:", result.total_candidates)

    assert result.best_estimator is not None
    assert len(result.best_labels) == len(clustering_data)


if __name__ == "__main__":
    test_registry_integration()
    test_regression_optimisation_integration()
    test_clustering_optimisation_integration()

    print("\nALL OPTIMISATION INTEGRATION TESTS PASSED")