
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler,
)


ScalingMethod = Literal["standard", "minmax", "none"]

NumericImputation = Literal[
    "mean",
    "median",
    "most_frequent",
    "constant",
]

CategoricalImputation = Literal[
    "most_frequent",
    "constant",
]


class PreprocessingError(Exception):
    """Raised when dataset preprocessing fails."""


@dataclass
class PreprocessingConfig:
    numeric_imputation: NumericImputation = "median"
    categorical_imputation: CategoricalImputation = "most_frequent"
    scaling: ScalingMethod = "standard"
    categorical_encoding: bool = True
    drop_first_category: bool = False


@dataclass
class PreprocessingResult:
    X: pd.DataFrame
    pipeline: ColumnTransformer
    feature_names: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]


def preprocess_features(
    dataframe: pd.DataFrame,
    features: list[str],
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """
    Prepare selected dataset features for machine learning.

    Operations:
        1. Feature selection
        2. Numerical imputation
        3. Categorical imputation
        4. Categorical encoding
        5. Optional feature scaling

    Returns:
        Transformed feature DataFrame and fitted preprocessing pipeline.
    """

    if config is None:
        config = PreprocessingConfig()

    if not isinstance(dataframe, pd.DataFrame):
        raise PreprocessingError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise PreprocessingError(
            "Cannot preprocess an empty dataset."
        )

    if not features:
        raise PreprocessingError(
            "At least one feature must be selected."
        )

    if len(features) != len(set(features)):
        raise PreprocessingError(
            "Selected features must not contain duplicates."
        )

    missing_features = [
        feature
        for feature in features
        if feature not in dataframe.columns
    ]

    if missing_features:
        raise PreprocessingError(
            f"Selected features do not exist: {missing_features}"
        )

    if config.numeric_imputation not in {
        "mean",
        "median",
        "most_frequent",
        "constant",
    }:
        raise PreprocessingError(
            "Invalid numerical imputation strategy."
        )

    if config.categorical_imputation not in {
        "most_frequent",
        "constant",
    }:
        raise PreprocessingError(
            "Invalid categorical imputation strategy."
        )

    if config.scaling not in {"standard", "minmax", "none"}:
        raise PreprocessingError(
            "Invalid scaling method."
        )

    if not isinstance(config.categorical_encoding, bool):
        raise PreprocessingError(
            "categorical_encoding must be a boolean."
        )

    if not isinstance(config.drop_first_category, bool):
        raise PreprocessingError(
            "drop_first_category must be a boolean."
        )

    # Select features without modifying the original dataset.
    X = dataframe[features].copy()

    # Reject unsupported and entirely empty columns.
    unsupported_columns = [
        column
        for column in X.columns
        if not (
            pd.api.types.is_numeric_dtype(X[column])
            or pd.api.types.is_object_dtype(X[column])
            or pd.api.types.is_string_dtype(X[column])
            or isinstance(X[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(X[column])
        )
    ]

    if unsupported_columns:
        raise PreprocessingError(
            f"Unsupported feature types: {unsupported_columns}"
        )

    empty_columns = [
        column
        for column in X.columns
        if X[column].isna().all()
    ]

    if empty_columns:
        raise PreprocessingError(
            f"Selected features contain entirely empty columns: "
            f"{empty_columns}"
        )

    # Identify numerical and categorical features.
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    transformers = []

    # Numerical preprocessing.
    if numeric_columns:
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=config.numeric_imputation,
                    keep_empty_features=True,
                ),
            )
        ]

        if config.scaling == "standard":
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        elif config.scaling == "minmax":
            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    # Categorical preprocessing.
    if categorical_columns:
        if not config.categorical_encoding:
            raise PreprocessingError(
                "Categorical features require encoding. "
                "Enable categorical_encoding."
            )

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy=config.categorical_imputation,
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop=(
                        "first"
                        if config.drop_first_category
                        else None
                    ),
                    sparse_output=False,
                ),
            ),
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    if not transformers:
        raise PreprocessingError(
            "No supported features were found."
        )

    # Construct and fit the complete preprocessing pipeline.
    pipeline = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    try:
        transformed = pipeline.fit_transform(X)

    except Exception as exc:
        raise PreprocessingError(
            f"Feature preprocessing failed: {exc}"
        ) from exc

    # Retrieve generated feature names.
    feature_names = pipeline.get_feature_names_out().tolist()

    processed_dataframe = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=dataframe.index,
    )

    return PreprocessingResult(
        X=processed_dataframe,
        pipeline=pipeline,
        feature_names=feature_names,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
