
import numpy as np

from app.ml.evaluation.evaluator import (
    evaluate_regression,
    evaluate_clustering,
    evaluate_model,
)


def test_regression_evaluation():
    y_true = np.array([100, 200, 300, 400, 500])
    y_pred = np.array([110, 190, 310, 390, 480])

    result = evaluate_regression(
        y_true=y_true,
        y_pred=y_pred,
    )

    print("\nREGRESSION EVALUATION")
    print("=" * 40)
    print(f"Task: {result.task}")
    print(f"Samples: {result.sample_count}")

    for metric, value in result.metrics.items():
        print(f"{metric}: {value}")


def test_clustering_evaluation():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[2, 2], scale=0.35, size=(50, 2))
    cluster_2 = rng.normal(loc=[8, 3], scale=0.35, size=(50, 2))
    cluster_3 = rng.normal(loc=[5, 9], scale=0.35, size=(50, 2))

    X = np.vstack([cluster_1, cluster_2, cluster_3])

    labels = np.array(
        [0] * 50 +
        [1] * 50 +
        [2] * 50
    )

    ground_truth = labels.copy()

    result = evaluate_clustering(
        X=X,
        labels=labels,
        ground_truth=ground_truth,
        inertia=31.658122,
    )

    print("\nCLUSTERING EVALUATION")
    print("=" * 40)
    print(f"Task: {result.task}")
    print(f"Samples: {result.sample_count}")

    for metric, value in result.metrics.items():
        print(f"{metric}: {value}")


def test_unified_regression_evaluation():
    result = evaluate_model(
        task="regression",
        y_true=[100, 200, 300, 400],
        y_pred=[110, 190, 310, 390],
    )

    print("\nUNIFIED REGRESSION EVALUATION")
    print("=" * 40)

    for metric, value in result.metrics.items():
        print(f"{metric}: {value}")


def test_unified_clustering_evaluation():
    rng = np.random.default_rng(42)

    X = np.vstack([
        rng.normal([2, 2], 0.35, (50, 2)),
        rng.normal([8, 3], 0.35, (50, 2)),
        rng.normal([5, 9], 0.35, (50, 2)),
    ])

    labels = np.array([0] * 50 + [1] * 50 + [2] * 50)

    result = evaluate_model(
        task="clustering",
        X=X,
        labels=labels,
        ground_truth=labels,
        inertia=31.658122,
    )

    print("\nUNIFIED CLUSTERING EVALUATION")
    print("=" * 40)

    for metric, value in result.metrics.items():
        print(f"{metric}: {value}")


if __name__ == "__main__":
    test_regression_evaluation()
    test_clustering_evaluation()
    test_unified_regression_evaluation()
    test_unified_clustering_evaluation()

    print("\n" + "=" * 40)
    print("ALL EVALUATION TESTS COMPLETED")
