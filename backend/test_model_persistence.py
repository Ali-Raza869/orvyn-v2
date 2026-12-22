
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.linear import train_linear_regression
from app.ml.preprocessing.preprocessor import PreprocessingConfig
from app.ml.persistence.model_store import (
    ModelStore,
    ModelPersistenceError,
)


def create_training_data():
    dataframe = pd.DataFrame(
        {
            "Advertising": [
                100, 150, 200, 250, 300,
                350, 400, 450, 500, 550,
            ],
            "Price": [
                20, 22, 18, 25, 21,
                19, 24, 23, 20, 22,
            ],
            "Sales": [
                200, 250, 310, 350, 390,
                430, 480, 520, 570, 610,
            ],
        }
    )

    training_data = prepare_regression_data(
        dataframe=dataframe,
        target="Sales",
        features=["Advertising", "Price"],
        test_size=0.2,
        random_state=42,
        preprocessing_config=PreprocessingConfig(
            scaling="standard",
        ),
    )

    return training_data


def test_model_persistence():
    with tempfile.TemporaryDirectory() as temp_directory:

        store = ModelStore(storage_directory=temp_directory)

        training_data = create_training_data()

        training_result = train_linear_regression(
            training_data=training_data,
        )

        print("\nMODEL PERSISTENCE TEST")
        print("=" * 45)

        # 1. Save model
        stored_model = store.save_model(
            model=training_result.model,
            algorithm="linear_regression",
            task="regression",
            parameters={"fit_intercept": True},
            feature_names=training_data.feature_names,
            preprocessing_pipeline=training_data.preprocessing_pipeline,
            target_column="Sales",
        )

        print("\nMODEL SAVED")
        print("Model ID:", stored_model.model_id)
        print("Algorithm:", stored_model.algorithm)
        print("Task:", stored_model.task)

        assert Path(stored_model.model_path).exists()
        assert Path(stored_model.metadata_path).exists()

        # 2. Load model
        loaded = store.load_model(stored_model.model_id)

        print("\nMODEL LOADED")
        print("Model type:", type(loaded["model"]).__name__)
        print(
            "Preprocessing pipeline:",
            type(loaded["preprocessing_pipeline"]).__name__,
        )

        assert loaded["model"] is not None
        assert loaded["preprocessing_pipeline"] is not None

        # 3. Verify metadata
        metadata = loaded["metadata"]

        assert metadata["algorithm"] == "linear_regression"
        assert metadata["task"] == "regression"
        assert metadata["target_column"] == "Sales"
        assert metadata["parameters"]["fit_intercept"] is True

        print("\nMETADATA VERIFIED")
        print("Features:", metadata["feature_names"])
        print("Target:", metadata["target_column"])

        # 4. Verify predictions after loading
        # X_test is already preprocessed by prepare_regression_data.
        # Do not apply the preprocessing pipeline a second time.
        original_predictions = training_result.predictions

        reloaded_predictions = loaded["model"].predict(
            training_data.X_test
        )

        np.testing.assert_allclose(
            original_predictions,
            reloaded_predictions,
            rtol=1e-7,
            atol=1e-7,
        )

        print("\nPREDICTION CONSISTENCY VERIFIED")

        # 5. List models
        models = store.list_models()

        assert len(models) == 1
        assert models[0]["model_id"] == stored_model.model_id

        print("\nMODEL LISTING VERIFIED")
        print("Stored models:", len(models))

        # 6. Delete model
        deleted = store.delete_model(stored_model.model_id)

        assert deleted is True
        assert store.list_models() == []

        print("\nMODEL DELETION VERIFIED")

        # 7. Confirm deleted model cannot be loaded
        try:
            store.load_model(stored_model.model_id)

            raise AssertionError(
                "Deleted model should not be loadable."
            )

        except ModelPersistenceError:
            print("Deleted model correctly rejected.")

        print("\nALL MODEL PERSISTENCE TESTS PASSED")


if __name__ == "__main__":
    test_model_persistence()
