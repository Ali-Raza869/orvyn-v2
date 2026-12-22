
from pathlib import Path

import pandas as pd


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


SUPPORTED_FORMATS = {
    ".csv",
    ".xlsx",
    ".xls",
    ".json",
}


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """
    Load a supported dataset into a Pandas DataFrame.

    Supported formats:
        - CSV
        - XLSX
        - XLS
        - JSON

    Returns:
        A Pandas DataFrame containing the dataset.

    Raises:
        DatasetLoadError: If the file is missing, unsupported,
                          empty, or cannot be read.
    """

    path = Path(file_path)

    # 1. Validate file existence.
    if not path.exists():
        raise DatasetLoadError(
            f"Dataset file does not exist: {path}"
        )

    if not path.is_file():
        raise DatasetLoadError(
            f"The supplied path is not a file: {path}"
        )

    # 2. Validate file format.
    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))

        raise DatasetLoadError(
            f"Unsupported dataset format: {extension}. "
            f"Supported formats: {supported}"
        )

    # 3. Load according to file format.
    try:
        if extension == ".csv":
            dataframe = pd.read_csv(path)

        elif extension in {".xlsx", ".xls"}:
            dataframe = pd.read_excel(path)

        elif extension == ".json":
            dataframe = pd.read_json(path)

        else:
            raise DatasetLoadError(
                f"No loader is configured for {extension}"
            )

    except DatasetLoadError:
        raise

    except Exception as exc:
        raise DatasetLoadError(
            f"Failed to read dataset '{path.name}': {exc}"
        ) from exc

    # 4. Validate loaded dataset.
    if dataframe.empty:
        raise DatasetLoadError(
            f"The dataset '{path.name}' contains no rows."
        )

    if len(dataframe.columns) == 0:
        raise DatasetLoadError(
            f"The dataset '{path.name}' contains no columns."
        )

    # 5. Normalise column names.
    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    if any(not column for column in dataframe.columns):
        raise DatasetLoadError(
            "The dataset contains one or more empty column names."
        )

    if dataframe.columns.duplicated().any():
        duplicates = dataframe.columns[
            dataframe.columns.duplicated()
        ].tolist()

        raise DatasetLoadError(
            f"The dataset contains duplicate column names: {duplicates}"
        )

    return dataframe
