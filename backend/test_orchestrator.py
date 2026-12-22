
import tempfile

import numpy as np
import pandas as pd

from app.ml.orchestrator import (
    train_model,
    save_training_result,
    OrchestrationError,
)

from app.ml.preprocessing.preprocessor import (
    PreprocessingConfig,
)

from app.ml.persistence.model_store import ModelStore

from app.ml.inference.inference import run_inference


def create_regression_dataset():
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


def create_clustering_dataset():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(
        loc=[0, 0],
        scale=0.5,
        size=(50, 2),
    )

    cluster_2 = rng.normal(
        loc=[5, 5],
        scale=0.5,
        size=(50, 2),
    )

    cluster_3 = rng.normal(
        loc=[10, 0],
        scale=0.5,
        size=(50, 2),
    )

    data = np.vstack([
        cluster_1,
        cluster_2,
        cluster_3,
    ])

    return pd.DataFrame(
        data,
        columns=["Feature_1", "Feature_2"],
    )


def test_regression_orchestration(store):
    print("\nREGRESSION ORCHESTRATION")
    print("=" * 45)

    dataframe = create_regression_dataset()

    result = train_model(
        dataframe=dataframe,
        algorithm="linear_regression",
        task="regression",
        target="Sales",
        features=["Advertising", "Price"],
        preprocessing_config=PreprocessingConfig(
            scaling="standard",
        ),
        model_parameters={
            "fit_intercept": True,
        },
        test_size=0.2,
        random_state=42,
    )

    print("Algorithm:", result.algorithm)
    print("Task:", result.task)
    print("Features:", result.feature_names)
    print("Metrics:", result.metrics)

    assert result.algorithm == "linear_regression"
    assert result.task == "regression"
    assert result.model is not None
    assert result.preprocessing_pipeline is not None

    result = save_training_result(
        result=result,
        model_store=store,
        parameters={"fit_intercept": True},
    )

    assert result.model_id is not None

    print("Model saved:", result.model_id)

    new_data = pd.DataFrame(
        {
            "Price": [21, 23, 19],
            "Advertising": [600, 650, 700],
        }
    )

    inference_result = run_inference(
        model_store=store,
        model_id=result.model_id,
        dataframe=new_data,
    )

    assert inference_result.sample_count == 3
    assert len(inference_result.predictions) == 3

    print("Inference predictions:", inference_result.predictions)
    print("Regression orchestration passed.")


def test_clustering_orchestration(store):
    print("\nCLUSTERING ORCHESTRATION")
    print("=" * 45)

    dataframe = create_clustering_dataset()

    result = train_model(
        dataframe=dataframe,
        algorithm="kmeans",
        task="clustering",
        features=["Feature_1", "Feature_2"],
        preprocessing_config=PreprocessingConfig(
            scaling="standard",
        ),
        model_parameters={
            "n_clusters": 3,
            "random_state": 42,
            "n_init": 10,
        },
    )

    print("Algorithm:", result.algorithm)
    print("Task:", result.task)
    print("Features:", result.feature_names)
    print("Metrics:", result.metrics)

    assert result.algorithm == "kmeans"
    assert result.task == "clustering"
    assert result.model is not None
    assert result.preprocessing_pipeline is not None

    result = save_training_result(
        result=result,
        model_store=store,
        parameters={
            "n_clusters": 3,
            "random_state": 42,
            "n_init": 10,
        },
    )

    assert result.model_id is not None

    print("Model saved:", result.model_id)

    new_data = pd.DataFrame(
        {
            "Feature_2": [0.1, 5.2, -0.2],
            "Feature_1": [0.2, 4.8, 9.8],
        }
    )

    inference_result = run_inference(
        model_store=store,
        model_id=result.model_id,
        dataframe=new_data,
    )

    assert inference_result.sample_count == 3
    assert len(inference_result.predictions) == 3

    print("Cluster assignments:", inference_result.predictions)
    print("Clustering orchestration passed.")


def test_invalid_model_selection():
    print("\nMODEL SELECTION VALIDATION")
    print("=" * 45)

    dataframe = create_regression_dataset()

    try:
        train_model(
            dataframe=dataframe,
            algorithm="kmeans",
            task="regression",
            target="Sales",
        )

        raise AssertionError(
            "Model-family mismatch should be rejected."
        )

    except OrchestrationError:
        print("Model-family mismatch correctly rejected.")


def main():
    print("\nORVYN ML ORCHESTRATION TEST")
    print("=" * 45)

    with tempfile.TemporaryDirectory() as temp_directory:

        store = ModelStore(
            storage_directory=temp_directory,
        )

        test_regression_orchestration(store)

        test_clustering_orchestration(store)

        test_invalid_model_selection()

    print("\nALL ORCHESTRATION TESTS PASSED")


if __name__ == "__main__":
    main()
