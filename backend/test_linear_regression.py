
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.linear import train_linear_regression


def main():
    dataframe = pd.DataFrame({
        "Advertising": [
            100, 150, 200, 250, 300,
            350, 400, 450, 500, 550,
        ],
        "Price": [
            50, 48, 45, 43, 40,
            38, 35, 33, 30, 28,
        ],
        "Region": [
            "North", "South", "North", "East", "West",
            "South", "East", "West", "North", "South",
        ],
        "Revenue": [
            1000, 1200, 1500, 1700, 2000,
            2200, 2500, 2700, 3000, 3300,
        ],
    })

    # Prepare regression data.
    training_data = prepare_regression_data(
        dataframe=dataframe,
        target="Revenue",
        features=["Advertising", "Price", "Region"],
        test_size=0.2,
        random_state=42,
    )

    # Train and evaluate Linear Regression.
    result = train_linear_regression(
        training_data=training_data,
        fit_intercept=True,
    )

    print("\nLINEAR REGRESSION RESULTS")
    print("=" * 45)

    print("\nMODEL INTERCEPT")
    print(result.intercept)

    print("\nMODEL COEFFICIENTS")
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
