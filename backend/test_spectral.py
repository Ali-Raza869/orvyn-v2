
import numpy as np

from app.ml.clustering.spectral import train_spectral_clustering


def main():
    # Generate synthetic data containing three clusters.
    rng = np.random.default_rng(42)

    cluster_1 = rng.normal(loc=[2, 2], scale=0.35, size=(50, 2))
    cluster_2 = rng.normal(loc=[8, 3], scale=0.35, size=(50, 2))
    cluster_3 = rng.normal(loc=[5, 9], scale=0.35, size=(50, 2))

    X = np.vstack([
        cluster_1,
        cluster_2,
        cluster_3,
    ])

    feature_names = ["Feature_X", "Feature_Y"]

    result = train_spectral_clustering(
        X,
        feature_names=feature_names,
        n_clusters=3,
        affinity="rbf",
        gamma=1.0,
        assign_labels="kmeans",
        n_init=10,
        random_state=42,
    )

    print("\nSPECTRAL CLUSTERING RESULTS")
    print("=" * 45)

    print("\nMODEL CONFIGURATION")
    print("Number of requested clusters: 3")
    print("Affinity:", result.affinity)
    print("Label assignment:", result.assign_labels)

    print("\nCLUSTER SUMMARY")
    print("Number of identified clusters:", result.n_clusters)

    for cluster_id, size in result.cluster_sizes.items():
        print(f"Cluster {cluster_id}: {size} observations")

    print("\nAFFINITY MATRIX")
    print("Shape:", result.affinity_matrix.shape)
    print(
        "Minimum affinity:",
        f"{np.min(result.affinity_matrix):.6f}"
    )
    print(
        "Maximum affinity:",
        f"{np.max(result.affinity_matrix):.6f}"
    )

    print("\nSPECTRAL EMBEDDING")
    print("Shape:", result.embedding.shape)
    print("First five observations:")
    print(np.round(result.embedding[:5], 4))

    print("\nEIGENVALUES")
    for index, eigenvalue in enumerate(result.eigenvalues):
        print(f"Eigenvalue {index + 1}: {eigenvalue:.6f}")

    print("\nCLUSTERING EVALUATION")
    for metric_name, metric_value in result.metrics.items():
        if metric_value is None:
            print(f"{metric_name}: Not available")
        else:
            print(f"{metric_name}: {metric_value:.6f}")

    print("\nFIRST 20 CLUSTER ASSIGNMENTS")
    print(result.labels[:20])

    print("\nSPECTRAL CLUSTERING TEST COMPLETED")


if __name__ == "__main__":
    main()
