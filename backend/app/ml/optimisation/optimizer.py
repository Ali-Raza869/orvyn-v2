
from dataclasses import dataclass
from typing import Any

import numpy as np

from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid,
    ParameterSampler,
)

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


class OptimisationError(Exception):
    """Raised when model optimisation fails."""


@dataclass
class OptimisationResult:
    """Standardised optimisation results."""

    task: str
    method: str
    best_parameters: dict[str, Any]
    best_score: float
    best_estimator: Any
    results: list[dict[str, Any]]
    total_candidates: int


def optimise_regression(
    estimator: Any,
    X: Any,
    y: Any,
    parameter_space: dict[str, Any],
    method: str = "grid",
    scoring: str = "neg_root_mean_squared_error",
    cv: int = 5,
    n_iter: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> OptimisationResult:
    """Optimise a regression estimator using cross-validation."""

    try:
        if not parameter_space:
            raise OptimisationError(
                "Parameter space cannot be empty."
            )

        if cv < 2:
            raise OptimisationError(
                "Cross-validation must have at least 2 folds."
            )

        if n_iter < 1:
            raise OptimisationError(
                "n_iter must be at least 1."
            )

        method = method.strip().lower()

        if method == "grid":
            search = GridSearchCV(
                estimator=estimator,
                param_grid=parameter_space,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                refit=True,
                error_score="raise",
            )

        elif method == "random":
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=parameter_space,
                n_iter=n_iter,
                scoring=scoring,
                cv=cv,
                random_state=random_state,
                n_jobs=n_jobs,
                refit=True,
                error_score="raise",
            )

        else:
            raise OptimisationError(
                "Unsupported method. Use 'grid' or 'random'."
            )

        search.fit(X, y)

        results = []

        for index, parameters in enumerate(search.cv_results_["params"]):
            results.append({
                "parameters": parameters,
                "mean_test_score": float(
                    search.cv_results_["mean_test_score"][index]
                ),
                "std_test_score": float(
                    search.cv_results_["std_test_score"][index]
                ),
                "rank": int(
                    search.cv_results_["rank_test_score"][index]
                ),
            })

        return OptimisationResult(
            task="regression",
            method=method,
            best_parameters=search.best_params_,
            best_score=float(search.best_score_),
            best_estimator=search.best_estimator_,
            results=results,
            total_candidates=len(results),
        )

    except OptimisationError:
        raise

    except Exception as error:
        raise OptimisationError(
            f"Regression optimisation failed: {error}"
        ) from error


def optimise_clustering(
    estimator: Any,
    X: Any,
    parameter_space: dict[str, Any],
    method: str = "grid",
    metric: str = "silhouette_score",
    n_iter: int = 10,
    random_state: int = 42,
) -> OptimisationResult:
    """Optimise a clustering estimator using internal evaluation metrics."""

    try:
        features = np.asarray(X, dtype=float)

        if features.ndim != 2 or features.shape[0] == 0:
            raise OptimisationError(
                "X must be a non-empty two-dimensional array."
            )

        if not np.isfinite(features).all():
            raise OptimisationError(
                "X cannot contain NaN or infinity."
            )

        if not parameter_space:
            raise OptimisationError(
                "Parameter space cannot be empty."
            )

        if metric not in {
            "silhouette_score",
            "davies_bouldin_score",
            "calinski_harabasz_score",
        }:
            raise OptimisationError(
                f"Unsupported clustering metric: {metric}"
            )

        method = method.strip().lower()

        if method == "grid":
            candidates = list(ParameterGrid(parameter_space))

        elif method == "random":
            if n_iter < 1:
                raise OptimisationError(
                    "n_iter must be at least 1."
                )

            candidates = list(
                ParameterSampler(
                    parameter_space,
                    n_iter=n_iter,
                    random_state=random_state,
                )
            )

        else:
            raise OptimisationError(
                "Unsupported method. Use 'grid' or 'random'."
            )

        if not candidates:
            raise OptimisationError(
                "No parameter combinations were generated."
            )

        results = []

        for parameters in candidates:
            try:
                model = clone(estimator)
                model.set_params(**parameters)

                model.fit(features)

                if hasattr(model, "labels_"):
                    labels = np.asarray(model.labels_)
                elif hasattr(model, "predict"):
                    labels = np.asarray(model.predict(features))
                else:
                    raise ValueError(
                        "Estimator must expose labels_ or predict()."
                    )

                if len(labels) != len(features):
                    raise ValueError(
                        "Predicted labels do not match observation count."
                    )

                # Exclude density-based noise observations.
                non_noise = labels != -1
                evaluated_labels = labels[non_noise]
                evaluated_features = features[non_noise]

                unique_clusters = np.unique(evaluated_labels)

                if (
                    len(unique_clusters) < 2
                    or len(unique_clusters) >= len(evaluated_labels)
                ):
                    continue

                if metric == "silhouette_score":
                    score = silhouette_score(
                        evaluated_features,
                        evaluated_labels,
                    )
                    optimisation_score = score

                elif metric == "davies_bouldin_score":
                    score = davies_bouldin_score(
                        evaluated_features,
                        evaluated_labels,
                    )
                    optimisation_score = -score

                else:
                    score = calinski_harabasz_score(
                        evaluated_features,
                        evaluated_labels,
                    )
                    optimisation_score = score

                results.append({
                    "parameters": parameters,
                    "score": float(score),
                    "optimisation_score": float(optimisation_score),
                    "n_clusters": int(len(unique_clusters)),
                    "n_noise": int(np.sum(labels == -1)),
                })

            except Exception:
                # An invalid candidate should not prevent other
                # parameter combinations from being evaluated.
                continue

        if not results:
            raise OptimisationError(
                "No valid clustering configurations were found."
            )

        best_result = max(
            results,
            key=lambda result: result["optimisation_score"],
        )

        best_estimator = clone(estimator)
        best_estimator.set_params(**best_result["parameters"])
        best_estimator.fit(features)

        return OptimisationResult(
            task="clustering",
            method=method,
            best_parameters=best_result["parameters"],
            best_score=best_result["score"],
            best_estimator=best_estimator,
            results=results,
            total_candidates=len(candidates),
        )

    except OptimisationError:
        raise

    except Exception as error:
        raise OptimisationError(
            f"Clustering optimisation failed: {error}"
        ) from error
