
from app.ml.registry import (
    MODEL_REGISTRY,
    get_model,
    get_models,
    get_model_count,
    get_optimisable_parameters,
)


def test_model_counts():
    print("\nMODEL REGISTRY COUNTS")
    print("=" * 45)

    counts = get_model_count()

    for family, count in counts.items():
        print(f"{family.capitalize()}: {count}")

    assert counts["regression"] == 8
    assert counts["clustering"] == 7
    assert counts["total"] == 15


def test_registered_models():
    print("\nREGISTERED MODELS")
    print("=" * 45)

    for model in get_models():
        print(f"\nName: {model.name}")
        print(f"Algorithm: {model.algorithm}")
        print(f"Family: {model.family}")
        print(f"Description: {model.description}")
        print(f"Default parameters: {model.default_parameters}")
        print(
            f"Optimisable parameters: "
            f"{model.optimisable_parameters}"
        )

        assert callable(model.trainer)
        assert model.default_parameters is not None
        assert model.optimisable_parameters is not None


def test_family_filtering():
    print("\nMODEL FAMILY FILTERING")
    print("=" * 45)

    regression_models = get_models("regression")
    clustering_models = get_models("clustering")

    print(f"Regression models: {len(regression_models)}")
    print(f"Clustering models: {len(clustering_models)}")

    assert len(regression_models) == 8
    assert len(clustering_models) == 7


def test_model_lookup():
    print("\nMODEL LOOKUP")
    print("=" * 45)

    model = get_model("random_forest_regression")

    print(f"Retrieved: {model.name}")
    print(f"Family: {model.family}")

    assert model.name == "Random Forest Regression"

    parameters = get_optimisable_parameters("kmeans")

    print(f"K-Means optimisable parameters: {parameters}")

    assert "n_clusters" in parameters


def test_registry_integrity():
    print("\nREGISTRY INTEGRITY")
    print("=" * 45)

    for algorithm, model in MODEL_REGISTRY.items():
        assert algorithm == model.algorithm
        assert model.family in {"regression", "clustering"}
        assert callable(model.trainer)

    print("All registry entries are valid.")


if __name__ == "__main__":
    test_model_counts()
    test_registered_models()
    test_family_filtering()
    test_model_lookup()
    test_registry_integrity()

    print("\n" + "=" * 45)
    print("ALL REGISTRY TESTS PASSED")
