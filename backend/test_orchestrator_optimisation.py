
import numpy as np
import pandas as pd

from app.ml.orchestrator import train_model


print("\nORVYN ORCHESTRATION OPTIMISATION TEST")
print("=" * 50)


# ==========================================================
# REGRESSION OPTIMISATION
# ==========================================================

print("\nREGRESSION OPTIMISATION")
print("=" * 50)

rng = np.random.default_rng(42)

advertising = rng.uniform(10, 100, 120)
price = rng.uniform(5, 50, 120)

sales = (
    100
    + 3.5 * advertising
    - 2.2 * price
    + rng.normal(0, 5, 120)
)

regression_data = pd.DataFrame({
    "Advertising": advertising,
    "Price": price,
    "Sales": sales,
})

regression_result = train_model(
    dataframe=regression_data,
    algorithm="ridge_regression",
    task="regression",
    target="Sales",
    features=["Advertising", "Price"],
    optimise=True,
    parameter_space={
        "alpha": [0.01, 0.1, 1.0, 10.0],
    },
    optimisation_method="grid",
    optimisation_scoring="neg_root_mean_squared_error",
    cv=3,
    random_state=42,
)

assert regression_result.optimisation_result is not None
assert regression_result.evaluation_result is not None
assert regression_result.model is not None
assert regression_result.metrics
assert regression_result.parameters == (
    regression_result.optimisation_result.best_parameters
)

print("Algorithm:", regression_result.algorithm)
print("Best parameters:", regression_result.parameters)
print(
    "Cross-validation best score:",
    regression_result.optimisation_result.best_score,
)
print("Held-out evaluation:", regression_result.metrics)
print(
    "Candidates evaluated:",
    regression_result.optimisation_result.total_candidates,
)

print("Regression orchestration optimisation passed.")


# ==========================================================
# CLUSTERING OPTIMISATION
# ==========================================================

print("\nCLUSTERING OPTIMISATION")
print("=" * 50)

cluster_1 = rng.normal(
    loc=[0, 0],
    scale=0.5,
    size=(50, 2),
)

cluster_2 = rng.normal(
    loc=[5, 5],
    scale=0.5,
    size=(50, 2),
)

cluster_3 = rng.normal(
    loc=[0, 8],
    scale=0.5,
    size=(50, 2),
)

cluster_data = np.vstack([
    cluster_1,
    cluster_2,
    cluster_3,
])

clustering_dataframe = pd.DataFrame(
    cluster_data,
    columns=["Feature_1", "Feature_2"],
)

clustering_result = train_model(
    dataframe=clustering_dataframe,
    algorithm="kmeans",
    task="clustering",
    features=["Feature_1", "Feature_2"],
    optimise=True,
    parameter_space={
        "n_clusters": [2, 3, 4],
        "n_init": [5, 10],
    },
    optimisation_method="grid",
    optimisation_metric="silhouette_score",
    random_state=42,
)

assert clustering_result.optimisation_result is not None
assert clustering_result.evaluation_result is not None
assert clustering_result.model is not None
assert clustering_result.metrics
assert clustering_result.parameters == (
    clustering_result.optimisation_result.best_parameters
)

print("Algorithm:", clustering_result.algorithm)
print("Best parameters:", clustering_result.parameters)
print("Best optimisation score:", clustering_result.optimisation_result.best_score)
print("Evaluation metrics:", clustering_result.metrics)
print(
    "Candidates evaluated:",
    clustering_result.optimisation_result.total_candidates,
)
print(
    "Valid candidates:",
    clustering_result.optimisation_result.valid_candidates,
)

print("Clustering orchestration optimisation passed.")


print("\n" + "=" * 50)
print("ALL ORCHESTRATION OPTIMISATION TESTS PASSED")
