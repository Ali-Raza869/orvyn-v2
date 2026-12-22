
from pprint import pprint

from app.ml.data.loader import load_dataset
from app.ml.data.validator import validate_dataset


def main():
    dataframe = load_dataset("backend/test_dataset.csv")

    report = validate_dataset(dataframe)

    print("\nDATASET VALIDATION REPORT")
    print("=" * 40)

    pprint(report, sort_dicts=False)


if __name__ == "__main__":
    main()
