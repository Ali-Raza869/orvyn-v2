
import pandas as pd

from app.ml.data.combiner import (
    append_datasets,
    join_datasets,
    process_independently,
)


def main():
    customers = pd.DataFrame({
        "CustomerID": [1, 2, 3],
        "Name": ["Ali", "Sara", "Ahmed"],
    })

    spending = pd.DataFrame({
        "CustomerID": [1, 2, 4],
        "Spending": [5000, 7000, 3000],
    })

    datasets = {
        "customers": customers,
        "spending": spending,
    }

    # 1. Independent processing
    independent = process_independently(datasets)

    print("\nINDEPENDENT DATASETS")
    for name, dataframe in independent.items():
        print(f"\n{name}")
        print(dataframe)

    # 2. Row-wise append
    append_result = append_datasets(datasets)

    print("\nROW-WISE APPEND")
    print(append_result)

    # 3. Column-wise inner join
    inner_result = join_datasets(
        datasets,
        keys="CustomerID",
        how="inner",
    )

    print("\nINNER JOIN")
    print(inner_result)

    # 4. Column-wise left join
    left_result = join_datasets(
        datasets,
        keys="CustomerID",
        how="left",
    )

    print("\nLEFT JOIN")
    print(left_result)

    # 5. Column-wise outer join
    outer_result = join_datasets(
        datasets,
        keys="CustomerID",
        how="outer",
    )

    print("\nOUTER JOIN")
    print(outer_result)


if __name__ == "__main__":
    main()
