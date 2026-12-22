
import numpy as np

from app.ml.clustering.gaussian_mixture import (
    train_gaussian_mixture,
)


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

    result = train_gaussian_mixture(
        X,
        feature_names=feature_names,
        n_components=3,
        covariance_type="full",
        tol=0.001,
        reg_covar=1e-6,
        max_iter=100,
        n_init=5,
        random_state=42,
    )

    print("\nGAUSSIAN MIXTURE MODEL RESULTS")
    print("=" * 45)

    print("\nMODEL CONFIGURATION")
    print("Number of components:", result.n_components)
    print("Covariance type:", result.covariance_type)

    print("\nCONVERGENCE")
    print("Converged:", result.converged)
    print("Iterations:", result.n_iterations)
    print(f"Lower bound: {result.lower_bound:.6f}")

    print("\nCLUSTER SUMMARY")
    print("Number of clusters:", len(result.cluster_sizes))

    for cluster_id, size in result.cluster_sizes.items():
        print(f"Cluster {cluster_id}: {size} observations")

    print("\nCOMPONENT WEIGHTS")
    for component, weight in enumerate(result.weights):
        print(f"Component {component}: {weight:.6f}")

    print("\nGAUSSIAN MEANS")
    for component, mean in enumerate(result.means):
        print(
            f"Component {component}: "
            f"{np.round(mean, 4)}"
        )

    print("\nCOVARIANCE MATRICES")
    for component, covariance in enumerate(
        result.covariance_matrices
    ):
        print(f"Component {component}:")
        print(np.round(covariance, 4))

    print("\nMODEL SELECTION")
    print(f"AIC: {result.aic:.6f}")
    print(f"BIC: {result.bic:.6f}")

    print("\nMEMBERSHIP PROBABILITIES")
    print(
        "Average maximum probability:",
        f"{np.mean(np.max(result.probabilities, axis=1)):.6f}"
    )

    print(
        "Minimum maximum probability:",
        f"{np.min(np.max(result.probabilities, axis=1)):.6f}"
    )

    print("\nCLUSTERING EVALUATION")
    for metric_name, metric_value in result.metrics.items():
        if metric_value is None:
            print(f"{metric_name}: Not available")
        else:
            print(f"{metric_name}: {metric_value:.6f}")

    print("\nFIRST 20 CLUSTER ASSIGNMENTS")
    print(result.labels[:20])

    print("\nGAUSSIAN MIXTURE TEST COMPLETED")


if __name__ == "__main__":
    main()
