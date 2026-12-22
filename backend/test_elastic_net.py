
import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.elastic_net import train_elastic_net_regression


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

result = train_elastic_net_regression(
    training_data=training_data,
    alpha=1.0,
    l1_ratio=0.5,
)

print("\nELASTIC NET REGRESSION RESULTS")
print("=" * 45)

print("\nREGULARISATION STRENGTH (ALPHA)")
print(result.alpha)

print("\nL1 RATIO")
print(result.l1_ratio)

print("\nMODEL INTERCEPT")
print(round(result.intercept, 6))

print("\nMODEL COEFFICIENTS")
for feature, coefficient in result.coefficients.items():
    print(f"{feature}: {coefficient:.6f}")

print("\nSELECTED FEATURES")
for feature in result.selected_features:
    print(feature)

print("\nELIMINATED FEATURES")
if result.eliminated_features:
    for feature in result.eliminated_features:
        print(feature)
else:
    print("None")

print("\nACTUAL VS PREDICTED")
for actual, predicted in zip(
    result.actual_values,
    result.predictions,
):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\nEVALUATION METRICS")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")
