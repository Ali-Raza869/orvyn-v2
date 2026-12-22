
import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.random_forest import train_random_forest_regression


rng = np.random.default_rng(42)

advertising = np.linspace(1, 50, 50)
price = rng.uniform(10, 100, 50)

sales = (
    100
    + 8 * advertising
    - 0.12 * advertising**2
    + 2.5 * price
    + rng.normal(0, 5, 50)
)

dataframe = pd.DataFrame({
    "Advertising": advertising,
    "Price": price,
    "Sales": sales,
})

training_data = prepare_regression_data(
    dataframe=dataframe,
    target="Sales",
    features=["Advertising", "Price"],
    test_size=0.2,
    random_state=42,
)

result = train_random_forest_regression(
    training_data=training_data,
    n_estimators=100,
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=1.0,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

print("\nRANDOM FOREST REGRESSION RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Number of trees: {result.n_estimators}")
print(f"Maximum depth: {result.max_depth}")
print(f"Minimum samples split: {result.min_samples_split}")
print(f"Minimum samples leaf: {result.min_samples_leaf}")

print("\nACTUAL VS PREDICTED")
for actual, predicted in zip(
    result.actual_values,
    result.predictions,
):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\nFEATURE IMPORTANCES")
for feature, importance in result.feature_importances.items():
    print(f"{feature}: {importance:.6f}")

print("\nFOREST STRUCTURE")
print(f"Number of trees: {len(result.model.estimators_)}")
print(
    f"Average tree depth: "
    f"{np.mean([tree.get_depth() for tree in result.model.estimators_]):.2f}"
)
print(
    f"Average leaf nodes: "
    f"{np.mean([tree.get_n_leaves() for tree in result.model.estimators_]):.2f}"
)

print("\nEVALUATION METRICS")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")
