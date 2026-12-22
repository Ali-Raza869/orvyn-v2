import numpy as np

from app.ml.clustering.hierarchical import (
    train_hierarchical_clustering,
)


rng = np.random.default_rng(42)

cluster_1 = rng.normal(
    loc=[2, 2],
    scale=0.5,
    size=(50, 2),
)

cluster_2 = rng.normal(
    loc=[8, 3],
    scale=0.5,
    size=(50, 2),
)

cluster_3 = rng.normal(
    loc=[5, 9],
    scale=0.5,
    size=(50, 2),
)

X = np.vstack([
    cluster_1,
    cluster_2,
    cluster_3,
])

result = train_hierarchical_clustering(
    X=X,
    feature_names=["Feature_X", "Feature_Y"],
    n_clusters=3,
    linkage_method="ward",
    distance_metric="euclidean",
)

print("\nHIERARCHICAL CLUSTERING RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Number of clusters: {result.n_clusters}")
print(f"Linkage method: {result.linkage_method}")
print(f"Distance metric: {result.distance_metric}")

print("\nCLUSTER ASSIGNMENTS")
for cluster_id in np.unique(result.labels):
    count = np.sum(result.labels == cluster_id)
    print(f"Cluster {cluster_id}: {count} observations")

print("\nLINKAGE MATRIX")
print(f"Shape: {result.linkage_matrix.shape}")
print("Last five merging operations:")
print(result.linkage_matrix[-5:])

print("\nDISTANCE MATRIX")
print(f"Shape: {result.distance_matrix.shape}")
print(f"Minimum distance: {result.distance_matrix.min():.6f}")
print(f"Maximum distance: {result.distance_matrix.max():.6f}")

print("\nCLUSTERING EVALUATION")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")