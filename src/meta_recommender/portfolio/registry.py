"""Registry of portfolio algorithms (sklearn pipelines)."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from meta_recommender.errors import PortfolioError

KNN_NEIGHBORS = 5
LOGISTIC_MAX_ITER = 2000
FOREST_TREES = 100


def build_algorithm(name: str, seed: int) -> BaseEstimator:
    """Instantiate one portfolio algorithm by registry name.

    Scale-sensitive models (kNN, logistic regression, SVM) are wrapped in a
    pipeline with standardisation; tree ensembles and naive Bayes are not.
    """
    if name == "knn":
        return Pipeline(
            [("scale", StandardScaler()), ("model", KNeighborsClassifier(KNN_NEIGHBORS))]
        )
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=seed)),
            ]
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=FOREST_TREES, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed)
    if name == "gaussian_nb":
        return GaussianNB()
    if name == "svm_rbf":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", SVC(kernel="rbf", probability=False, random_state=seed)),
            ]
        )
    raise PortfolioError(f"Unknown algorithm {name!r}")


def portfolio_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """Validate registry names early (fail fast on config typos)."""
    for name in names:
        build_algorithm(name, seed=0)
    return names
