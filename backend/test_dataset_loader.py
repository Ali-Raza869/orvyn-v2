
import pandas as pd

from app.ml.data.loader import load_dataset, DatasetLoadError


def main():
    dataframe = pd.DataFrame({
        "Age": [21, 25, 30, 35, 40],
        "Income": [30000, 40000, 50000, 60000, 70000],
        "Spending": [20000, 25000, 28000, 35000, 42000],
    })

    test_path = "backend/test_dataset.csv"

    dataframe.to_csv(test_path, index=False)

    loaded = load_dataset(test_path)

    print("\nDataset loaded successfully.")
    print("\nDataset contents:")
    print(loaded)

    print("\nShape:", loaded.shape)
    print("Columns:", loaded.columns.tolist())

    try:
        load_dataset("backend/nonexistent.csv")

    except DatasetLoadError as error:
        print("\nMissing-file validation passed:")
        print(error)


if __name__ == "__main__":
    main()
