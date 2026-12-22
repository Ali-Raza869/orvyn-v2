
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data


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

    result = prepare_regression_data(
        dataframe=dataframe,
        target="Revenue",
        features=["Advertising", "Price", "Region"],
        test_size=0.2,
        random_state=42,
    )

    print("\nTRAINING FEATURES")
    print(result.X_train)

    print("\nTEST FEATURES")
    print(result.X_test)

    print("\nTRAINING TARGET")
    print(result.y_train)

    print("\nTEST TARGET")
    print(result.y_test)

    print("\nFEATURE NAMES")
    print(result.feature_names)

    print("\nTARGET COLUMN")
    print(result.target_column)

    print("\nTRAINING SHAPE:", result.X_train.shape)
    print("TEST SHAPE:", result.X_test.shape)


if __name__ == "__main__":
    main()
