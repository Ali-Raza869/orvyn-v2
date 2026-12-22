
from dataclasses import dataclass

import pandas as pd

from sklearn.model_selection import train_test_split

from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
    PreprocessingResult,
    preprocess_features,
)


class RegressionTrainingError(Exception):
    """Raised when regression training preparation fails."""


@dataclass
class RegressionTrainingData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessing_pipeline: object
    feature_names: list[str]
    target_column: str


def prepare_regression_data(
    dataframe: pd.DataFrame,
    target: str,
    features: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    preprocessing_config: PreprocessingConfig | None = None,
) -> RegressionTrainingData:
    """
    Prepare regression data using a leakage-safe workflow.

    Workflow:
        1. Validate target and feature selection.
        2. Separate X and y.
        3. Split training and testing observations.
        4. Fit preprocessing on training observations only.
        5. Transform both training and testing observations.

    Returns:
        RegressionTrainingData containing processed training
        and testing sets.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise RegressionTrainingError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise RegressionTrainingError(
            "Cannot train on an empty dataset."
        )

    if not isinstance(target, str) or target not in dataframe.columns:
        raise RegressionTrainingError(
            f"Target column '{target}' does not exist."
        )

    if features is None:
        features = [
            column
            for column in dataframe.columns
            if column != target
        ]

    if not features:
        raise RegressionTrainingError(
            "At least one feature must be selected."
        )

    if target in features:
        raise RegressionTrainingError(
            "The target column cannot also be a feature."
        )

    if len(features) != len(set(features)):
        raise RegressionTrainingError(
            "Selected features must not contain duplicates."
        )

    missing_features = [
        feature
        for feature in features
        if feature not in dataframe.columns
    ]

    if missing_features:
        raise RegressionTrainingError(
            f"Unknown feature columns: {missing_features}"
        )

    if not 0 < test_size < 1:
        raise RegressionTrainingError(
            "test_size must be greater than 0 and less than 1."
        )

    # Extract features and target.
    X = dataframe[features].copy()
    y = dataframe[target].copy()

    # Regression requires a numerical target.
    if not pd.api.types.is_numeric_dtype(y):
        raise RegressionTrainingError(
            "Regression target must be numerical."
        )

    # Missing target values cannot be imputed using feature
    # preprocessing. Remove these observations before splitting.
    valid_target_rows = y.notna()

    X = X.loc[valid_target_rows]
    y = y.loc[valid_target_rows]

    if len(X) < 2:
        raise RegressionTrainingError(
            "At least two observations with valid target values "
            "are required."
        )

    if not pd.api.types.is_numeric_dtype(y):
        raise RegressionTrainingError(
            "Regression target must be numerical."
        )

    if y.nunique() < 2:
        raise RegressionTrainingError(
            "Regression target must contain at least two "
            "distinct values."
        )

    # Split before fitting preprocessing to prevent data leakage.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )

    except Exception as exc:
        raise RegressionTrainingError(
            f"Train/test splitting failed: {exc}"
        ) from exc

    if X_train.empty or X_test.empty:
        raise RegressionTrainingError(
            "Training and testing sets must both contain observations."
        )

    # Fit preprocessing on training observations only.
    if preprocessing_config is None:
        preprocessing_config = PreprocessingConfig()

    try:
        preprocessing_result = preprocess_features(
            dataframe=X_train,
            features=features,
            config=preprocessing_config,
        )

        # Reuse the fitted pipeline on the test observations.
        X_test_transformed = (
            preprocessing_result.pipeline.transform(X_test)
        )

        X_test_processed = pd.DataFrame(
            X_test_transformed,
            columns=preprocessing_result.feature_names,
            index=X_test.index,
        )

    except Exception as exc:
        raise RegressionTrainingError(
            f"Regression preprocessing failed: {exc}"
        ) from exc

    return RegressionTrainingData(
        X_train=preprocessing_result.X,
        X_test=X_test_processed,
        y_train=y_train,
        y_test=y_test,
        preprocessing_pipeline=preprocessing_result.pipeline,
        feature_names=preprocessing_result.feature_names,
        target_column=target,
    )
