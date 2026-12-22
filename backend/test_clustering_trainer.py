
import numpy as np

from app.ml.clustering.trainer import (
    train_clustering,
    get_supported_clustering_algorithms,
)


def main():
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[2, 2], scale=0.35, size=(50, 2))
    cluster_2 = rng.normal(loc=[8, 3], scale=0.35, size=(50, 2))
    cluster_3 = rng.normal(loc=[5, 9], scale=0.35, size=(50, 2))

    X = np.vstack([cluster_1, cluster_2, cluster_3])

    feature_names = ["Feature_1", "Feature_2"]

    test_cases = {
        "kmeans": {},
        "kmedoids": {},
        "hierarchical": {},
        "dbscan": {
            "eps": 0.8,
            "min_samples": 5,
        },
        "hdbscan": {
            "min_cluster_size": 10,
            "min_samples": 5,
        },
        "gaussian_mixture": {
            "n_components": 3,
        },
        "spectral": {},
    }

    print("\nUNIFIED CLUSTERING TRAINER TEST")
    print("=" * 45)

    supported = get_supported_clustering_algorithms()

    print("\nSUPPORTED ALGORITHMS")
    for algorithm in supported:
        print(f"- {algorithm}")

    print("\nTRAINING RESULTS")
    print("=" * 45)

    for algorithm, parameters in test_cases.items():

        print(f"\nALGORITHM: {algorithm.upper()}")
        print("-" * 35)

        result = train_clustering(
            algorithm=algorithm,
            X=X,
            feature_names=feature_names,
            **parameters,
        )

        print(f"Canonical algorithm: {result.algorithm}")
        print(f"Number of clusters: {result.n_clusters}")
        print(f"Cluster sizes: {result.cluster_sizes}")
        print(f"Noise observations: {result.n_noise}")
        print(f"Labels shape: {result.labels.shape}")

        print("\nEvaluation metrics:")
        for metric, value in result.metrics.items():
            print(f"{metric}: {value}")

        print(
            f"\nNative result preserved: "
            f"{result.native_result is not None}"
        )

    print("\n" + "=" * 45)
    print("UNIFIED CLUSTERING TEST COMPLETED")


if __name__ == "__main__":
    main()
