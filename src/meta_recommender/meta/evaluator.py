"""Meta-level evaluation: accuracy and regret (loss vs the oracle).

Regret of a recommendation on one dataset is
``score(best algorithm) - score(recommended algorithm)`` — 0 when the
recommender picks the true winner. Mean regret is more meaningful than
meta-accuracy: confusing two near-identical algorithms is harmless, picking a
much worse one is not.

Two protocols are reported:

- **Grouped (headline)**: ``StratifiedGroupKFold`` with dataset *families* as
  groups, so near-duplicate datasets (Friedman variants, same-name versions)
  never straddle the train/test boundary. This removes near-duplicate leakage.
- **Ungrouped (secondary)**: plain stratified K-fold — an optimistic upper
  bound kept for comparison with the leaky protocol.

All learners are evaluated on the *same* folds, which enables a paired
Wilcoxon signed-rank test over per-fold regrets against both baselines.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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
BASELINES = ("majority", SINGLE_BEST)


@dataclass(frozen=True)
class MetaEvaluationRow:
    """Cross-validated performance of one meta-learner."""

    learner: str
    accuracy_mean: float
    accuracy_std: float
    regret_mean: float
    regret_std: float


@dataclass(frozen=True)
class MetaEvaluationResult:
    """Everything one protocol run produces."""

    table: pd.DataFrame
    fold_regrets: dict[str, list[float]] = field(default_factory=dict)

    def wilcoxon_vs_baselines(self) -> pd.DataFrame:
        """Paired Wilcoxon over per-fold regrets: each learner vs each baseline.

        The alternative is one-sided ("less"): the learner's per-fold regret is
        smaller than the baseline's on the same folds.
        """
        rows = []
        for learner, regrets in self.fold_regrets.items():
            if learner in BASELINES:
                continue
            for baseline in BASELINES:
                baseline_regrets = self.fold_regrets[baseline]
                differences = np.asarray(regrets) - np.asarray(baseline_regrets)
                if np.allclose(differences, 0.0):
                    statistic, p_value = float("nan"), 1.0
                else:
                    statistic, p_value = stats.wilcoxon(differences, alternative="less")
                rows.append(
                    {
                        "learner": learner,
                        "baseline": baseline,
                        "mean_regret_difference": float(np.mean(differences)),
                        "statistic": float(statistic),
                        "p_value": float(p_value),
                    }
                )
        return pd.DataFrame(rows)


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
    """Repeated (optionally group-aware) stratified CV over the meta-dataset."""

    def __init__(self, config: MetaConfig) -> None:
        """Keep the CV protocol settings."""
        self.config = config

    def evaluate(self, meta_dataset: MetaDataset, grouped: bool) -> MetaEvaluationResult:
        """Evaluate every configured learner on shared folds.

        Args:
            meta_dataset: The meta-level problem (features, classes, scores).
            grouped: Use ``StratifiedGroupKFold`` over dataset families
                (requires ``meta_dataset.families``); plain stratified K-fold
                otherwise.
        """
        X = meta_dataset.X.to_numpy(dtype=np.float64)
        y = meta_dataset.y.to_numpy()
        scores = meta_dataset.scores
        oracle = scores.max(axis=1).to_numpy()
        groups = self.resolve_groups(meta_dataset) if grouped else None

        accuracies: dict[str, list[float]] = {name: [] for name in self.config.learners}
        regrets: dict[str, list[float]] = {name: [] for name in self.config.learners}
        for train_idx, test_idx in self.iter_folds(X, y, groups):
            for name in self.config.learners:
                predictions = self.fit_predict(name, X, y, train_idx, test_idx, scores)
                accuracies[name].append(float(np.mean(predictions == y[test_idx])))
                picked = np.array(
                    [
                        scores.iloc[row_index][algorithm]
                        for row_index, algorithm in zip(test_idx, predictions, strict=True)
                    ]
                )
                regrets[name].append(float(np.mean(oracle[test_idx] - picked)))

        rows = [
            MetaEvaluationRow(
                learner=name,
                accuracy_mean=float(np.mean(accuracies[name])),
                accuracy_std=float(np.std(accuracies[name])),
                regret_mean=float(np.mean(regrets[name])),
                regret_std=float(np.std(regrets[name])),
            )
            for name in self.config.learners
        ]
        table = (
            pd.DataFrame([row.__dict__ for row in rows])
            .sort_values("regret_mean")
            .reset_index(drop=True)
        )
        return MetaEvaluationResult(table=table, fold_regrets=regrets)

    def resolve_groups(self, meta_dataset: MetaDataset) -> np.ndarray:  # type: ignore[type-arg]
        """Family labels aligned with the meta-dataset rows."""
        if meta_dataset.families is None:
            raise PortfolioError("Grouped evaluation requires families in the meta-dataset")
        return np.asarray(meta_dataset.families.to_numpy())

    def iter_folds(
        self,
        X: np.ndarray,  # type: ignore[type-arg]
        y: np.ndarray,  # type: ignore[type-arg]
        groups: np.ndarray | None,  # type: ignore[type-arg]
    ) -> list[tuple[np.ndarray, np.ndarray]]:  # type: ignore[type-arg]
        """Repeated stratified folds, group-aware when groups are given."""
        folds: list[tuple[np.ndarray, np.ndarray]] = []  # type: ignore[type-arg]
        for repeat in range(self.config.cv_repeats):
            seed = self.config.seed + repeat
            if groups is None:
                plain = StratifiedKFold(
                    n_splits=self.config.cv_folds, shuffle=True, random_state=seed
                )
                folds.extend(plain.split(X, y))
            else:
                group_aware = StratifiedGroupKFold(
                    n_splits=self.config.cv_folds, shuffle=True, random_state=seed
                )
                folds.extend(group_aware.split(X, y, groups=groups))
        return folds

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
