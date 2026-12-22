
import pandas as pd

from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
    preprocess_features,
)


def main():
    dataframe = pd.DataFrame({
        "Age": [21, 25, None, 35, 40],
        "Income": [30000, 40000, 50000, None, 70000],
        "City": ["Karachi", "Lahore", "Karachi", "Islamabad", None],
        "Spending": [20000, 25000, 28000, 35000, 42000],
    })

    config = PreprocessingConfig(
        numeric_imputation="median",
        categorical_imputation="most_frequent",
        scaling="standard",
        categorical_encoding=True,
    )

    result = preprocess_features(
        dataframe=dataframe,
        features=["Age", "Income", "City"],
        config=config,
    )

    print("\nORIGINAL DATASET")
    print(dataframe)

    print("\nPROCESSED FEATURE MATRIX")
    print(result.X)

    print("\nGENERATED FEATURES")
    print(result.feature_names)

    print("\nNUMERICAL FEATURES")
    print(result.numeric_columns)

    print("\nCATEGORICAL FEATURES")
    print(result.categorical_columns)

    print("\nPROCESSED SHAPE")
    print(result.X.shape)


if __name__ == "__main__":
    main()
