
from collections.abc import Sequence

import pandas as pd


class DatasetCombinationError(Exception):
    """Raised when datasets cannot be combined safely."""


def process_independently(
    datasets: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    Return separate copies of all supplied datasets.

    Each dataset remains independent and can be processed
    by its own model run.
    """

    _validate_datasets(datasets)

    return {
        name: dataframe.copy()
        for name, dataframe in datasets.items()
    }


def append_datasets(
    datasets: dict[str, pd.DataFrame],
    ignore_index: bool = True,
    preserve_source: bool = True,
    source_column: str = "_orvyn_source",
) -> pd.DataFrame:
    """
    Append datasets vertically.

    Columns are aligned by name. Missing columns in individual
    datasets are filled with NaN.

    Source provenance can optionally be retained.
    """

    _validate_datasets(datasets)

    if preserve_source:
        _validate_source_column(datasets, source_column)

    frames = []

    for name, dataframe in datasets.items():
        frame = dataframe.copy()

        if preserve_source:
            frame[source_column] = name

        frames.append(frame)

    try:
        combined = pd.concat(
            frames,
            axis=0,
            ignore_index=ignore_index,
            sort=False,
        )

    except Exception as exc:
        raise DatasetCombinationError(
            f"Failed to append datasets: {exc}"
        ) from exc

    return combined


def join_datasets(
    datasets: dict[str, pd.DataFrame],
    keys: str | Sequence[str],
    how: str = "inner",
    preserve_source: bool = True,
    validate: str | None = None,
) -> pd.DataFrame:
    """
    Join multiple datasets horizontally using common keys.

    Supported join types:
        inner
        left
        right
        outer

    The first dataset acts as the left-hand starting point.

    validate can be:
        None
        one_to_one
        one_to_many
        many_to_one
        many_to_many

    Note:
        Source provenance is retained through a separate
        indicator column for each input dataset.
    """

    _validate_datasets(datasets)

    if how not in {"inner", "left", "right", "outer"}:
        raise DatasetCombinationError(
            f"Unsupported join type: {how}"
        )

    if validate not in {
        None,
        "one_to_one",
        "one_to_many",
        "many_to_one",
        "many_to_many",
    }:
        raise DatasetCombinationError(
            f"Unsupported join validation: {validate}"
        )

    if isinstance(keys, str):
        join_keys = [keys]
    else:
        join_keys = list(keys)

    if not join_keys:
        raise DatasetCombinationError(
            "At least one join key must be provided."
        )

    if len(join_keys) != len(set(join_keys)):
        raise DatasetCombinationError(
            "Join keys must not contain duplicates."
        )

    dataset_items = list(datasets.items())

    for name, dataframe in dataset_items:
        missing_keys = [
            key for key in join_keys
            if key not in dataframe.columns
        ]

        if missing_keys:
            raise DatasetCombinationError(
                f"Dataset '{name}' is missing join keys: "
                f"{missing_keys}"
            )

        if dataframe[join_keys].isna().any().any():
            raise DatasetCombinationError(
                f"Dataset '{name}' contains missing values "
                f"in its join keys."
            )

    prepared_frames = []

    for name, dataframe in dataset_items:
        frame = dataframe.copy()

        if preserve_source:
            provenance_column = f"_orvyn_source_{name}"

            if provenance_column in frame.columns:
                raise DatasetCombinationError(
                    f"Reserved provenance column already exists: "
                    f"{provenance_column}"
                )

            frame[provenance_column] = True

        prepared_frames.append((name, frame))

    result = prepared_frames[0][1]

    for name, frame in prepared_frames[1:]:
        try:
            result = pd.merge(
                result,
                frame,
                on=join_keys,
                how=how,
                validate=validate,
                suffixes=("", f"_{name}"),
            )

        except Exception as exc:
            raise DatasetCombinationError(
                f"Failed to join dataset '{name}': {exc}"
            ) from exc

    if preserve_source:
        for name, _ in prepared_frames:
            provenance_column = f"_orvyn_source_{name}"

            if provenance_column in result.columns:
                result[provenance_column] = (
                    result[provenance_column]
                    .fillna(False)
                    .astype(bool)
                )

    return result


def _validate_datasets(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """Validate the supplied collection of datasets."""

    if not isinstance(datasets, dict) or not datasets:
        raise DatasetCombinationError(
            "At least one named dataset must be supplied."
        )

    if len(datasets) < 1:
        raise DatasetCombinationError(
            "No datasets were supplied."
        )

    for name, dataframe in datasets.items():
        if not isinstance(name, str) or not name.strip():
            raise DatasetCombinationError(
                "Every dataset must have a non-empty string name."
            )

        if not isinstance(dataframe, pd.DataFrame):
            raise DatasetCombinationError(
                f"Dataset '{name}' must be a Pandas DataFrame."
            )

        if dataframe.empty:
            raise DatasetCombinationError(
                f"Dataset '{name}' is empty."
            )

        if dataframe.columns.duplicated().any():
            raise DatasetCombinationError(
                f"Dataset '{name}' contains duplicate column names."
            )


def _validate_source_column(
    datasets: dict[str, pd.DataFrame],
    source_column: str,
) -> None:
    """Ensure the reserved provenance column is available."""

    if not isinstance(source_column, str) or not source_column.strip():
        raise DatasetCombinationError(
            "Source column must be a non-empty string."
        )

    for name, dataframe in datasets.items():
        if source_column in dataframe.columns:
            raise DatasetCombinationError(
                f"Dataset '{name}' already contains the reserved "
                f"source column '{source_column}'."
            )
