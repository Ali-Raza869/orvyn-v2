import numpy as np

from app.ml.clustering.kmeans import train_kmeans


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

result = train_kmeans(
    X=X,
    feature_names=["Feature_X", "Feature_Y"],
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=42,
)

print("\nK-MEANS CLUSTERING RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Number of clusters: {result.n_clusters}")
print(f"Initialisation: {result.model.init}")
print(f"Number of initialisations: {result.model.n_init}")
print(f"Maximum iterations: {result.model.max_iter}")

print("\nCLUSTER CENTROIDS")
for index, centroid in enumerate(result.cluster_centers):
    print(
        f"Cluster {index}: "
        f"{centroid}"
    )

print("\nCLUSTER ASSIGNMENTS")
for cluster_id in np.unique(result.labels):
    count = np.sum(result.labels == cluster_id)
    print(f"Cluster {cluster_id}: {count} observations")

print("\nMODEL CONVERGENCE")
print(f"Iterations performed: {result.n_iterations}")
print(f"Inertia: {result.inertia:.6f}")

print("\nCLUSTERING EVALUATION")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")