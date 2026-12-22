
import tempfile

import numpy as np
import pandas as pd

from app.ml.regression.trainer import prepare_regression_data
from app.ml.regression.linear import train_linear_regression
from app.ml.preprocessing.preprocessor import PreprocessingConfig
from app.ml.persistence.model_store import ModelStore
from app.ml.inference.inference import (
    run_inference,
    InferenceError,
)


def create_training_data():
    return pd.DataFrame(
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


def create_new_observations():
    return pd.DataFrame(
        {
            "Price": [21, 23, 19],
            "Advertising": [600, 650, 700],
        }
    )


def test_model_inference():
    with tempfile.TemporaryDirectory() as temp_directory:

        store = ModelStore(storage_directory=temp_directory)

        # 1. Prepare and train regression model
        training_data = prepare_regression_data(
            dataframe=create_training_data(),
            target="Sales",
            features=["Advertising", "Price"],
            test_size=0.2,
            random_state=42,
            preprocessing_config=PreprocessingConfig(
                scaling="standard",
            ),
        )

        training_result = train_linear_regression(
            training_data=training_data,
        )

        # 2. Save trained model and preprocessing pipeline
        stored_model = store.save_model(
            model=training_result.model,
            algorithm="linear_regression",
            task="regression",
            parameters={"fit_intercept": True},
            feature_names=training_data.feature_names,
            preprocessing_pipeline=training_data.preprocessing_pipeline,
            target_column="Sales",
        )

        print("\nMODEL INFERENCE TEST")
        print("=" * 45)

        print("\nMODEL SAVED")
        print("Model ID:", stored_model.model_id)

        # 3. Create previously unseen observations
        new_data = create_new_observations()

        print("\nNEW OBSERVATIONS")
        print(new_data)

        # 4. Run inference
        result = run_inference(
            model_store=store,
            model_id=stored_model.model_id,
            dataframe=new_data,
        )

        print("\nINFERENCE RESULTS")
        print("Algorithm:", result.algorithm)
        print("Task:", result.task)
        print("Feature names:", result.feature_names)
        print("Sample count:", result.sample_count)
        print("Predictions:", result.predictions)

        assert result.algorithm == "linear_regression"
        assert result.task == "regression"
        assert result.sample_count == 3
        assert len(result.predictions) == 3

        # 5. Verify feature ordering
        assert result.feature_names == [
            "Advertising",
            "Price",
        ]

        print("\nFEATURE ORDERING VERIFIED")

                # 6. Independently calculate expected predictions
        ordered_features = new_data.loc[
            :,
            training_data.feature_names,
        ]

        processed_features = (
            training_data.preprocessing_pipeline.transform(
                ordered_features
            )
        )

        if hasattr(processed_features, "toarray"):
            processed_features = processed_features.toarray()

        expected_input = pd.DataFrame(
            np.asarray(processed_features),
            columns=training_result.model.feature_names_in_,
            index=ordered_features.index,
        )

        expected_predictions = training_result.model.predict(
            expected_input
        )

        # 7. Verify missing feature handling
        invalid_data = pd.DataFrame(
            {
                "Advertising": [600, 650],
            }
        )

        try:
            run_inference(
                model_store=store,
                model_id=stored_model.model_id,
                dataframe=invalid_data,
            )

            raise AssertionError(
                "Missing features should trigger InferenceError."
            )

        except InferenceError as exc:
            assert "Missing required features" in str(exc)
            print("\nMISSING FEATURE VALIDATION VERIFIED")

        print("\nALL MODEL INFERENCE TESTS PASSED")


if __name__ == "__main__":
    test_model_inference()
