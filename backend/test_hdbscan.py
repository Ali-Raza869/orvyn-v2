
import numpy as np

from app.ml.clustering.hdbscan import train_hdbscan


def main():
    # Generate synthetic data with three clusters and some noise.
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[2, 2], scale=0.35, size=(50, 2))
    cluster_2 = rng.normal(loc=[8, 3], scale=0.35, size=(50, 2))
    cluster_3 = rng.normal(loc=[5, 9], scale=0.35, size=(50, 2))

    noise = rng.uniform(low=0, high=12, size=(15, 2))

    X = np.vstack([
        cluster_1,
        cluster_2,
        cluster_3,
        noise,
    ])

    feature_names = ["Feature_X", "Feature_Y"]

    result = train_hdbscan(
        X,
        feature_names=feature_names,
        min_cluster_size=10,
        min_samples=5,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    print("\nHDBSCAN CLUSTERING RESULTS")
    print("=" * 45)

    print("\nMODEL CONFIGURATION")
    print("Minimum cluster size:", result.min_cluster_size)
    print("Minimum samples:", result.min_samples)
    print("Distance metric:", result.metric)
    print("Cluster selection method:", result.cluster_selection_method)

    print("\nCLUSTER SUMMARY")
    print("Number of clusters:", result.n_clusters)
    print("Noise observations:", result.n_noise)
    print(f"Noise ratio: {result.noise_ratio:.2%}")

    print("\nCLUSTER SIZES")
    for cluster_id, size in result.cluster_sizes.items():
        print(f"Cluster {cluster_id}: {size} observations")

    print("\nCLUSTER PERSISTENCE")
    for cluster_id, persistence in enumerate(
        result.cluster_persistence
    ):
        print(f"Cluster {cluster_id}: {persistence:.6f}")

    print("\nMEMBERSHIP PROBABILITIES")
    print(
        "Average probability:",
        f"{np.mean(result.probabilities):.6f}"
    )
    print(
        "Minimum probability:",
        f"{np.min(result.probabilities):.6f}"
    )
    print(
        "Maximum probability:",
        f"{np.max(result.probabilities):.6f}"
    )

    print("\nOUTLIER SCORES")
    print(
        "Average outlier score:",
        f"{np.mean(result.outlier_scores):.6f}"
    )
    print(
        "Maximum outlier score:",
        f"{np.max(result.outlier_scores):.6f}"
    )

    print("\nCLUSTERING EVALUATION")
    for metric_name, metric_value in result.metrics.items():
        if metric_value is None:
            print(f"{metric_name}: Not available")
        else:
            print(f"{metric_name}: {metric_value:.6f}")

    print("\nFIRST 20 CLUSTER ASSIGNMENTS")
    print(result.labels[:20])

    print("\nHDBSCAN TEST COMPLETED")


if __name__ == "__main__":
    main()
