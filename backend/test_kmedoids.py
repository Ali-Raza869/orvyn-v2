import numpy as np

from app.ml.clustering.kmedoids import train_kmedoids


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

result = train_kmedoids(
    X=X,
    feature_names=["Feature_X", "Feature_Y"],
    n_clusters=3,
    metric="euclidean",
    init="k-medoids++",
    n_init=10,
    max_iter=300,
    random_state=42,
)

print("\nK-MEDOIDS CLUSTERING RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Number of clusters: {result.n_clusters}")
print(f"Distance metric: {result.metric}")
print(f"Initialisation: k-medoids++")
print(f"Number of initialisations: 10")
print(f"Maximum iterations: 300")

print("\nMEDOID INDICES")
for index, medoid_index in enumerate(result.medoid_indices):
    print(f"Cluster {index}: Observation {medoid_index}")

print("\nMEDOID POINTS")
for index, medoid in enumerate(result.medoid_points):
    print(f"Cluster {index}: {medoid}")

print("\nCLUSTER ASSIGNMENTS")
for cluster_id in np.unique(result.labels):
    count = np.sum(result.labels == cluster_id)
    print(f"Cluster {cluster_id}: {count} observations")

print("\nMODEL CONVERGENCE")
print(f"Iterations performed: {result.n_iterations}")
print(f"Total distance cost: {result.inertia:.6f}")

print("\nCLUSTERING EVALUATION")
for metric, value in result.metrics.items():
    print(f"{metric.upper()}: {value:.6f}")