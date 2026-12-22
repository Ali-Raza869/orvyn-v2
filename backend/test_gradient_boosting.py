import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.gradient_boosting import (
    train_gradient_boosting_regression,
)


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

result = train_gradient_boosting_regression(
    training_data=training_data,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=1.0,
    loss="squared_error",
    random_state=42,
)

print("\nGRADIENT BOOSTING REGRESSION RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Number of estimators: {result.n_estimators}")
print(f"Learning rate: {result.learning_rate}")
print(f"Maximum depth: {result.max_depth}")
print(f"Subsample: {result.subsample}")

print("\nFEATURE IMPORTANCES")
for feature, importance in result.feature_importances.items():
    print(f"{feature}: {importance:.6f}")

print("\nENSEMBLE STRUCTURE")
print(f"Number of trees: {len(result.model.estimators_)}")

print("\nACTUAL VS PREDICTED")
for actual, predicted in zip(
    result.actual_values,
    result.predictions,
):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\nEVALUATION METRICS")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")