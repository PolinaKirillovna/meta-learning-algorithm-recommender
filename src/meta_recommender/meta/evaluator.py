"""Meta-level evaluation: accuracy and regret (loss vs the oracle).

Regret of a recommendation on one dataset is
``score(best algorithm) - score(recommended algorithm)`` — 0 when the
recommender picks the true winner. Mean regret is more meaningful than
meta-accuracy: confusing two near-identical algorithms is harmless, picking a
much worse one is not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meta_recommender.config import MetaConfig
from meta_recommender.errors import PortfolioError
from meta_recommender.meta.builder import MetaDataset

logger = logging.getLogger(__name__)

META_KNN_NEIGHBORS = 5
META_FOREST_TREES = 200
META_LOGISTIC_MAX_ITER = 5000
SINGLE_BEST = "single_best"


@dataclass(frozen=True)
class MetaEvaluationRow:
    """Cross-validated performance of one meta-learner."""

    learner: str
    accuracy_mean: float
    accuracy_std: float
    regret_mean: float
    regret_std: float


def build_meta_learner(name: str, seed: int) -> BaseEstimator | None:
    """Instantiate a meta-learner; None marks the analytic single-best baseline."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == SINGLE_BEST:
        return None
    if name == "knn":
        return Pipeline(
            [("scale", StandardScaler()), ("model", KNeighborsClassifier(META_KNN_NEIGHBORS))]
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=META_FOREST_TREES, random_state=seed)
    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=META_LOGISTIC_MAX_ITER, random_state=seed)),
            ]
        )
    raise PortfolioError(f"Unknown meta-learner {name!r}")


class MetaEvaluator:
    """Repeated stratified CV over the meta-dataset for every meta-learner."""

    def __init__(self, config: MetaConfig) -> None:
        """Keep the CV protocol settings."""
        self.config = config

    def evaluate(self, meta_dataset: MetaDataset) -> pd.DataFrame:
        """Return one row per meta-learner with accuracy and regret (mean±std)."""
        rows = [self.evaluate_learner(name, meta_dataset) for name in self.config.learners]
        frame = pd.DataFrame([row.__dict__ for row in rows])
        return frame.sort_values("regret_mean").reset_index(drop=True)

    def evaluate_learner(self, name: str, meta_dataset: MetaDataset) -> MetaEvaluationRow:
        """Cross-validate one meta-learner on the meta-dataset."""
        X = meta_dataset.X.to_numpy(dtype=np.float64)
        y = meta_dataset.y.to_numpy()
        scores = meta_dataset.scores
        oracle = scores.max(axis=1).to_numpy()

        cv = RepeatedStratifiedKFold(
            n_splits=self.config.cv_folds,
            n_repeats=self.config.cv_repeats,
            random_state=self.config.seed,
        )
        accuracies: list[float] = []
        regrets: list[float] = []
        for train_idx, test_idx in cv.split(X, y):
            predictions = self.fit_predict(name, X, y, train_idx, test_idx, scores)
            accuracies.append(float(np.mean(predictions == y[test_idx])))
            picked = np.array(
                [
                    scores.iloc[row_index][algorithm]
                    for row_index, algorithm in zip(test_idx, predictions, strict=True)
                ]
            )
            regrets.append(float(np.mean(oracle[test_idx] - picked)))
        return MetaEvaluationRow(
            learner=name,
            accuracy_mean=float(np.mean(accuracies)),
            accuracy_std=float(np.std(accuracies)),
            regret_mean=float(np.mean(regrets)),
            regret_std=float(np.std(regrets)),
        )

    def fit_predict(
        self,
        name: str,
        X: np.ndarray,  # type: ignore[type-arg]
        y: np.ndarray,  # type: ignore[type-arg]
        train_idx: np.ndarray,  # type: ignore[type-arg]
        test_idx: np.ndarray,  # type: ignore[type-arg]
        scores: pd.DataFrame,
    ) -> np.ndarray:  # type: ignore[type-arg]
        """Predict recommendations for the test fold."""
        if name == SINGLE_BEST:
            # "Always pick the single best algorithm": the one with the best
            # mean score over the TRAINING datasets (no test leakage).
            best = scores.iloc[train_idx].mean(axis=0).idxmax()
            return np.full(len(test_idx), best, dtype=object)
        model = build_meta_learner(name, self.config.seed)
        if model is None:
            raise PortfolioError(f"Meta-learner {name!r} has no trainable model")
        model.fit(X[train_idx], y[train_idx])
        return np.asarray(model.predict(X[test_idx]))
