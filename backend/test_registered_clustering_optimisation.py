import numpy as np
import pandas as pd

from app.ml.optimisation.clustering_adapter import (
    optimise_registered_clustering,
)


def create_dataset():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[0, 0], scale=0.5, size=(50, 2))
    cluster_2 = rng.normal(loc=[5, 5], scale=0.5, size=(50, 2))
    cluster_3 = rng.normal(loc=[10, 0], scale=0.5, size=(50, 2))

    data = np.vstack([cluster_1, cluster_2, cluster_3])

    return pd.DataFrame(data, columns=["Feature_1", "Feature_2"])


def test_grid_search():
    dataframe = create_dataset()

    result = optimise_registered_clustering(
        dataframe=dataframe,
        algorithm="kmeans",
        parameter_space={
            "n_clusters": [2, 3, 4],
            "n_init": [10],
        },
        method="grid",
        metric="silhouette_score",
    )

    print("\nREGISTERED CLUSTERING GRID SEARCH")
    print("=" * 45)
    print("Algorithm:", result.algorithm)
    print("Method:", result.method)
    print("Best parameters:", result.best_parameters)
    print("Best score:", round(result.best_score, 6))
    print("Candidates evaluated:", result.total_candidates)
    print("Valid candidates:", result.valid_candidates)
    print("Cluster count:", len(np.unique(result.best_labels)))
    print("Label count:", len(result.best_labels))
    print("Feature names:", result.feature_names)

    assert result.best_estimator is not None
    assert len(result.best_labels) == len(dataframe)
    assert result.valid_candidates > 0


def test_random_search():
    dataframe = create_dataset()

    result = optimise_registered_clustering(
        dataframe=dataframe,
        algorithm="gaussian_mixture",
        parameter_space={
            "n_components": [2, 3, 4, 5],
            "covariance_type": ["full", "diag"],
        },
        method="random",
        metric="silhouette_score",
        n_iter=3,
        random_state=42,
    )

    print("\nREGISTERED CLUSTERING RANDOM SEARCH")
    print("=" * 45)
    print("Algorithm:", result.algorithm)
    print("Method:", result.method)
    print("Best parameters:", result.best_parameters)
    print("Best score:", round(result.best_score, 6))
    print("Candidates evaluated:", result.total_candidates)
    print("Valid candidates:", result.valid_candidates)
    print("Cluster count:", len(np.unique(result.best_labels)))
    print("Label count:", len(result.best_labels))
    print("Feature names:", result.feature_names)

    assert result.best_estimator is not None
    assert len(result.best_labels) == len(dataframe)
    assert result.valid_candidates > 0


if __name__ == "__main__":
    test_grid_search()
    test_random_search()

    print("\nALL REGISTERED CLUSTERING OPTIMISATION TESTS PASSED")