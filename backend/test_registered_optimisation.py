
import numpy as np
import pandas as pd

from app.ml.optimisation.adapter import (
    optimise_registered_regression,
)


def create_test_dataset():
    np.random.seed(42)

    observations = 50

    advertising = np.random.uniform(10, 100, observations)
    price = np.random.uniform(5, 50, observations)

    sales = (
        200
        + 3.5 * advertising
        - 1.8 * price
        + np.random.normal(0, 10, observations)
    )

    return pd.DataFrame({
        "Advertising": advertising,
        "Price": price,
        "Sales": sales,
    })


def test_grid_search():
    print("\nREGISTERED REGRESSION GRID SEARCH")
    print("=" * 50)

    dataframe = create_test_dataset()

    result = optimise_registered_regression(
        algorithm="linear_regression",
        dataframe=dataframe,
        target="Sales",
        parameter_space={
            "fit_intercept": [True, False],
        },
        method="grid",
        scoring="neg_root_mean_squared_error",
        cv=5,
    )

    print(f"Algorithm: {result.algorithm}")
    print(f"Method: {result.method}")
    print(f"Best parameters: {result.best_parameters}")
    print(f"Best score: {result.best_score:.6f}")
    print(f"Candidates evaluated: {result.total_candidates}")
    print(f"Feature names: {result.feature_names}")

    assert result.algorithm == "linear_regression"
    assert result.total_candidates == 2
    assert result.best_estimator is not None
    assert result.preprocessing_pipeline is not None
    assert len(result.results) == 2


def test_random_search():
    print("\nREGISTERED REGRESSION RANDOM SEARCH")
    print("=" * 50)

    dataframe = create_test_dataset()

    result = optimise_registered_regression(
        algorithm="ridge_regression",
        dataframe=dataframe,
        target="Sales",
        parameter_space={
            "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
            "fit_intercept": [True, False],
        },
        method="random",
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_iter=5,
        random_state=42,
    )

    print(f"Algorithm: {result.algorithm}")
    print(f"Method: {result.method}")
    print(f"Best parameters: {result.best_parameters}")
    print(f"Best score: {result.best_score:.6f}")
    print(f"Candidates evaluated: {result.total_candidates}")

    assert result.algorithm == "ridge_regression"
    assert result.total_candidates == 5
    assert result.best_estimator is not None
    assert result.preprocessing_pipeline is not None


if __name__ == "__main__":
    test_grid_search()
    test_random_search()

    print("\n" + "=" * 50)
    print("ALL REGISTERED OPTIMISATION TESTS PASSED")
