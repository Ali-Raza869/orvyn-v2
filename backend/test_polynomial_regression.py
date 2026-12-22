
import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.polynomial import train_polynomial_regression


def main():
    # Generate independent input variables.
    rng = np.random.default_rng(42)

    advertising = np.linspace(1, 50, 50)
    price = rng.uniform(10, 100, 50)

    # Generate sales using a nonlinear relationship.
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

    # Prepare regression training data.
    training_data = prepare_regression_data(
        dataframe=dataframe,
        target="Sales",
        features=["Advertising", "Price"],
        test_size=0.2,
        random_state=42,
    )

    print("\nPROCESSED TRAINING FEATURES")
    print(training_data.X_train.head())

    print("\nFEATURE CORRELATIONS")
    print(training_data.X_train.corr())

    # Train polynomial regression.
    result = train_polynomial_regression(
        training_data=training_data,
        degree=2,
    )

    print("\nPOLYNOMIAL REGRESSION RESULTS")
    print("=" * 45)

    print("\nPOLYNOMIAL DEGREE")
    print(result.degree)

    print("\nMODEL INTERCEPT")
    print(f"{result.intercept:.6f}")

    print("\nPOLYNOMIAL COEFFICIENTS")

    for feature, coefficient in result.coefficients.items():
        print(f"{feature}: {coefficient:.6f}")

    print("\nACTUAL VS PREDICTED")

    for actual, predicted in zip(
        result.actual_values,
        result.predictions,
    ):
        print(
            f"Actual: {actual:.2f} | "
            f"Predicted: {predicted:.2f}"
        )

    print("\nEVALUATION METRICS")

    for metric, value in result.metrics.items():
        print(f"{metric.upper()}: {value:.6f}")


if __name__ == "__main__":
    main()
