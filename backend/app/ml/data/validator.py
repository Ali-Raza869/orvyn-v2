
import pandas as pd


def validate_dataset(dataframe: pd.DataFrame) -> dict:
    """
    Inspect a dataset and return a structured validation report.

    The original DataFrame is never modified.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Cannot validate an empty dataset.")

    if len(dataframe.columns) == 0:
        raise ValueError("Dataset contains no columns.")

    # Dataset dimensions
    row_count = int(dataframe.shape[0])
    column_count = int(dataframe.shape[1])

    # Column-level analysis
    column_reports = {}

    for column in dataframe.columns:
        series = dataframe[column]

        missing_count = int(series.isna().sum())
        missing_percentage = round(
            (missing_count / row_count) * 100, 2
        )

        unique_count = int(series.nunique(dropna=True))

        column_report = {
            "data_type": str(series.dtype),
            "inferred_type": _infer_column_type(series),
            "missing_values": missing_count,
            "missing_percentage": missing_percentage,
            "unique_values": unique_count,
            "duplicate_values": int(series.duplicated().sum()),
        }

        # Numerical statistics
        if pd.api.types.is_numeric_dtype(series):
            numeric_series = series.dropna()

            if not numeric_series.empty:
                column_report["statistics"] = {
                    "mean": _safe_number(numeric_series.mean()),
                    "median": _safe_number(numeric_series.median()),
                    "standard_deviation": _safe_number(
                        numeric_series.std()
                    ),
                    "minimum": _safe_number(numeric_series.min()),
                    "maximum": _safe_number(numeric_series.max()),
                }

        # Categorical statistics
        elif (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(series)
        ):
            frequencies = series.value_counts(dropna=True)

            column_report["statistics"] = {
                "unique_values": unique_count,
                "most_frequent_value": (
                    _safe_value(frequencies.index[0])
                    if not frequencies.empty
                    else None
                ),
                "most_frequent_count": (
                    int(frequencies.iloc[0])
                    if not frequencies.empty
                    else 0
                ),
            }

        column_reports[str(column)] = column_report

    # Duplicate row analysis
    duplicate_rows = int(dataframe.duplicated().sum())

    # Overall missing values
    total_cells = row_count * column_count
    total_missing = int(dataframe.isna().sum().sum())

    missing_percentage = round(
        (total_missing / total_cells) * 100, 2
    )

    # Identify completely empty columns
    empty_columns = [
        str(column)
        for column in dataframe.columns
        if dataframe[column].isna().all()
    ]

    # Identify columns containing only one distinct value
    constant_columns = [
        str(column)
        for column in dataframe.columns
        if dataframe[column].nunique(dropna=True) <= 1
    ]

    # Generate warnings
    warnings = []

    if duplicate_rows > 0:
        warnings.append(
            f"{duplicate_rows} duplicate rows detected."
        )

    if total_missing > 0:
        warnings.append(
            f"{total_missing} missing cells detected "
            f"({missing_percentage}% of the dataset)."
        )

    if empty_columns:
        warnings.append(
            f"Completely empty columns detected: {empty_columns}"
        )

    if constant_columns:
        warnings.append(
            f"Columns with one or fewer distinct values: "
            f"{constant_columns}"
        )

    return {
        "dataset": {
            "rows": row_count,
            "columns": column_count,
            "total_cells": total_cells,
        },
        "quality": {
            "missing_values": total_missing,
            "missing_percentage": missing_percentage,
            "duplicate_rows": duplicate_rows,
            "empty_columns": empty_columns,
            "constant_columns": constant_columns,
        },
        "column_analysis": column_reports,
        "warnings": warnings,
    }


def _infer_column_type(series: pd.Series) -> str:
    """Classify a column for dataset inspection."""

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        return "numerical"

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return "categorical"

    return "other"


def _safe_number(value):
    """Convert NumPy/Pandas numeric values into JSON-safe values."""

    if pd.isna(value):
        return None

    return float(value)


def _safe_value(value):
    """Convert Pandas/NumPy scalar values into ordinary Python values."""

    if hasattr(value, "item"):
        return value.item()

    return value
