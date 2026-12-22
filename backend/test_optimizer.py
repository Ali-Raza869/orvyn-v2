
import numpy as np

from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans

from app.ml.optimisation.optimizer import (
    optimise_regression,
    optimise_clustering,
)


def create_regression_data():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(150, 3))

    y = (
        5 * X[:, 0]
        - 3 * X[:, 1]
        + 2 * X[:, 2]
        + rng.normal(0, 0.5, 150)
    )

    return X, y


def create_clustering_data():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal([2, 2], 0.35, (50, 2))
    cluster_2 = rng.normal([8, 3], 0.35, (50, 2))
    cluster_3 = rng.normal([5, 9], 0.35, (50, 2))

    return np.vstack([cluster_1, cluster_2, cluster_3])


def print_optimisation_result(result):
    print(f"Task: {result.task}")
    print(f"Method: {result.method}")
    print(f"Best parameters: {result.best_parameters}")
    print(f"Best score: {result.best_score:.6f}")
    print(f"Total candidates evaluated: {result.total_candidates}")

    print("\nTOP CANDIDATES:")

    sorted_results = sorted(
        result.results,
        key=lambda item: (
            item.get("rank", item.get("optimisation_score", 0))
            if "rank" in item
            else -item["optimisation_score"]
        ),
    )

    for candidate in sorted_results[:3]:
        print(candidate)


def test_regression_grid_search():
    X, y = create_regression_data()

    result = optimise_regression(
        estimator=DecisionTreeRegressor(random_state=42),
        X=X,
        y=y,
        parameter_space={
            "max_depth": [2, 3, 5, None],
            "min_samples_split": [2, 5],
        },
        method="grid",
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=1,
    )

    print("\nREGRESSION GRID SEARCH")
    print("=" * 50)
    print_optimisation_result(result)


def test_regression_random_search():
    X, y = create_regression_data()

    result = optimise_regression(
        estimator=DecisionTreeRegressor(random_state=42),
        X=X,
        y=y,
        parameter_space={
            "max_depth": [2, 3, 4, 5, 6, None],
            "min_samples_split": [2, 3, 5, 8, 10],
            "min_samples_leaf": [1, 2, 3, 4],
        },
        method="random",
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_iter=8,
        random_state=42,
        n_jobs=1,
    )

    print("\nREGRESSION RANDOM SEARCH")
    print("=" * 50)
    print_optimisation_result(result)


def test_clustering_grid_search():
    X = create_clustering_data()

    result = optimise_clustering(
        estimator=KMeans(random_state=42),
        X=X,
        parameter_space={
            "n_clusters": [2, 3, 4],
            "n_init": [5, 10],
        },
        method="grid",
        metric="silhouette_score",
    )

    print("\nCLUSTERING GRID SEARCH")
    print("=" * 50)
    print_optimisation_result(result)


def test_clustering_random_search():
    X = create_clustering_data()

    result = optimise_clustering(
        estimator=KMeans(random_state=42),
        X=X,
        parameter_space={
            "n_clusters": [2, 3, 4, 5],
            "n_init": [5, 10, 15],
            "max_iter": [100, 200, 300],
        },
        method="random",
        metric="silhouette_score",
        n_iter=8,
        random_state=42,
    )

    print("\nCLUSTERING RANDOM SEARCH")
    print("=" * 50)
    print_optimisation_result(result)


if __name__ == "__main__":
    test_regression_grid_search()
    test_regression_random_search()
    test_clustering_grid_search()
    test_clustering_random_search()

    print("\n" + "=" * 50)
    print("ALL OPTIMISATION TESTS COMPLETED")
