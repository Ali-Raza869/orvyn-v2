
import tempfile

import numpy as np
import pandas as pd

from app.ml.clustering.kmeans import train_kmeans
from app.ml.clustering.gaussian_mixture import train_gaussian_mixture
from app.ml.persistence.model_store import ModelStore
from app.ml.inference.inference import (
    run_inference,
    InferenceError,
)


class UnsupportedModel:
    """Test model that deliberately lacks predict()."""

    def fit_predict(self, X):
        return np.zeros(len(X))


def create_dataset():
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


def create_new_observations():
    return pd.DataFrame(
        {
            "Feature_2": [0.1, 5.2, -0.2],
            "Feature_1": [0.2, 4.8, 9.8],
        }
    )


def test_kmeans_inference(store, dataframe, new_data):
    print("\nK-MEANS INFERENCE")
    print("=" * 45)

    training_result = train_kmeans(
        X=dataframe.to_numpy(),
        feature_names=["Feature_1", "Feature_2"],
        n_clusters=3,
        random_state=42,
        n_init=10,
    )

    stored = store.save_model(
        model=training_result.model,
        algorithm="kmeans",
        task="clustering",
        parameters={
            "n_clusters": 3,
            "n_init": 10,
        },
        feature_names=["Feature_1", "Feature_2"],
    )

    result = run_inference(
        model_store=store,
        model_id=stored.model_id,
        dataframe=new_data,
    )

    print("Algorithm:", result.algorithm)
    print("Predicted clusters:", result.predictions)
    print("Sample count:", result.sample_count)

    assert result.task == "clustering"
    assert len(result.predictions) == 3

    loaded = store.load_model(stored.model_id)

    ordered_data = new_data[
        ["Feature_1", "Feature_2"]
    ].to_numpy()

    expected = loaded["model"].predict(ordered_data)

    np.testing.assert_array_equal(
        result.predictions,
        expected.tolist(),
    )

    print("K-Means inference consistency verified.")


def test_gaussian_mixture_inference(store, dataframe, new_data):
    print("\nGAUSSIAN MIXTURE INFERENCE")
    print("=" * 45)

    training_result = train_gaussian_mixture(
        X=dataframe.to_numpy(),
        feature_names=["Feature_1", "Feature_2"],
        n_components=3,
        covariance_type="full",
        random_state=42,
    )

    stored = store.save_model(
        model=training_result.model,
        algorithm="gaussian_mixture",
        task="clustering",
        parameters={
            "n_components": 3,
            "covariance_type": "full",
        },
        feature_names=["Feature_1", "Feature_2"],
    )

    result = run_inference(
        model_store=store,
        model_id=stored.model_id,
        dataframe=new_data,
    )

    print("Algorithm:", result.algorithm)
    print("Predicted clusters:", result.predictions)
    print("Sample count:", result.sample_count)

    assert result.task == "clustering"
    assert len(result.predictions) == 3

    loaded = store.load_model(stored.model_id)

    ordered_data = new_data[
        ["Feature_1", "Feature_2"]
    ].to_numpy()

    expected = loaded["model"].predict(ordered_data)

    np.testing.assert_array_equal(
        result.predictions,
        expected.tolist(),
    )

    print("Gaussian Mixture inference consistency verified.")


def test_unsupported_clustering_inference(store, new_data):
    print("\nUNSUPPORTED CLUSTERING INFERENCE")
    print("=" * 45)

    stored = store.save_model(
        model=UnsupportedModel(),
        algorithm="dbscan",
        task="clustering",
        parameters={},
        feature_names=["Feature_1", "Feature_2"],
    )

    try:
        run_inference(
            model_store=store,
            model_id=stored.model_id,
            dataframe=new_data,
        )

        raise AssertionError(
            "Model without predict() should be rejected."
        )

    except InferenceError as exc:
        assert "does not support predict-based inference" in str(exc)

        print("Unsupported inference correctly rejected.")


def main():
    dataframe = create_dataset()
    new_data = create_new_observations()

    with tempfile.TemporaryDirectory() as temp_directory:

        store = ModelStore(
            storage_directory=temp_directory,
        )

        print("\nCLUSTERING INFERENCE TEST")
        print("=" * 45)

        print("\nNEW OBSERVATIONS")
        print(new_data)

        test_kmeans_inference(
            store,
            dataframe,
            new_data,
        )

        test_gaussian_mixture_inference(
            store,
            dataframe,
            new_data,
        )

        test_unsupported_clustering_inference(
            store,
            new_data,
        )

    print("\nALL CLUSTERING INFERENCE TESTS PASSED")


if __name__ == "__main__":
    main()
