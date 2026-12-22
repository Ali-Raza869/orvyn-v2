import numpy as np

from app.ml.clustering.dbscan import train_dbscan


rng = np.random.default_rng(42)

cluster_1 = rng.normal(
    loc=[2, 2],
    scale=0.35,
    size=(50, 2),
)

cluster_2 = rng.normal(
    loc=[8, 3],
    scale=0.35,
    size=(50, 2),
)

cluster_3 = rng.normal(
    loc=[5, 9],
    scale=0.35,
    size=(50, 2),
)

noise = rng.uniform(
    low=[-2, -2],
    high=[12, 12],
    size=(15, 2),
)

X = np.vstack([
    cluster_1,
    cluster_2,
    cluster_3,
    noise,
])

result = train_dbscan(
    X=X,
    feature_names=["Feature_X", "Feature_Y"],
    eps=0.8,
    min_samples=5,
    metric="euclidean",
    algorithm="auto",
)

print("\nDBSCAN CLUSTERING RESULTS")
print("=" * 45)

print("\nMODEL CONFIGURATION")
print(f"Epsilon: {result.eps}")
print(f"Minimum samples: {result.min_samples}")
print(f"Distance metric: {result.metric}")
print(f"Search algorithm: {result.model.algorithm}")

print("\nCLUSTER SUMMARY")
print(f"Number of clusters: {result.n_clusters}")
print(f"Noise observations: {result.n_noise}")
print(f"Noise ratio: {result.noise_ratio:.2%}")

print("\nCLUSTER ASSIGNMENTS")
for cluster_id in sorted(set(result.labels)):
    count = np.sum(result.labels == cluster_id)

    if cluster_id == -1:
        print(f"Noise: {count} observations")
    else:
        print(f"Cluster {cluster_id}: {count} observations")

print("\nCORE SAMPLES")
print(f"Number of core samples: {len(result.core_sample_indices)}")
print(f"Core sample array shape: {result.core_samples.shape}")

print("\nCLUSTERING EVALUATION")
for metric, value in result.metrics.items():
    if value is None:
        print(f"{metric.upper()}: Not available")
    else:
        print(f"{metric.upper()}: {value:.6f}")