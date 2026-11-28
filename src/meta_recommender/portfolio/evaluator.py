"""Evaluate every portfolio algorithm on every dataset with caching.

Protocol: 5-fold stratified cross-validation, balanced accuracy. Balanced
accuracy is chosen because class balance varies wildly across 300+ datasets;
it equalises per-class recall, so scores are comparable between datasets —
plain accuracy would reward majority-class predictors on imbalanced data.

Budget control: the first fold of every (dataset, algorithm) pair is timed;
when it exceeds the configured limit the remaining folds are skipped and the
pair is recorded as NaN (documented soft-timeout mechanism).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from meta_recommender.config import PortfolioConfig
from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.encoding import canonicalize
from meta_recommender.portfolio.registry import build_algorithm

logger = logging.getLogger(__name__)


class PortfolioEvaluator:
    """CV-evaluate (dataset x algorithm) pairs, caching results incrementally."""

    def __init__(self, config: PortfolioConfig, cache_path: Path) -> None:
        """Remember protocol settings and the parquet cache location."""
        self.config = config
        self.cache_path = cache_path

    def evaluate_all(self, datasets: list[Dataset]) -> pd.DataFrame:
        """Return a tidy frame (dataset_id, algorithm, score, seconds).

        Pairs already present in the cache are not recomputed.
        """
        cached = self.load_cache()
        done = set(zip(cached["dataset_id"], cached["algorithm"], strict=True))
        pending = [
            (dataset, algorithm)
            for dataset in datasets
            for algorithm in self.config.algorithms
            if (dataset.dataset_id, algorithm) not in done
        ]
        logger.info("Evaluating %d pending pairs (%d cached)", len(pending), len(done))
        if pending:
            results = Parallel(n_jobs=self.config.n_jobs)(
                delayed(self.evaluate_pair)(dataset, algorithm) for dataset, algorithm in pending
            )
            new_rows = pd.DataFrame(results)
            cached = pd.concat([cached, new_rows], ignore_index=True)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            cached.to_parquet(self.cache_path, index=False)
        return cached

    def evaluate_pair(self, dataset: Dataset, algorithm: str) -> dict[str, object]:
        """CV-score one (dataset, algorithm) pair with the soft timeout."""
        canonical = canonicalize(dataset)
        model = build_algorithm(algorithm, seed=self.config.seed)
        cv = StratifiedKFold(
            n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.seed
        )
        start = time.perf_counter()
        fold_scores: list[float] = []
        try:
            for fold_index, (train_idx, test_idx) in enumerate(
                cv.split(canonical.matrix, canonical.y)
            ):
                fold_model = clone(model)
                fold_model.fit(canonical.matrix[train_idx], canonical.y[train_idx])
                predictions = fold_model.predict(canonical.matrix[test_idx])
                fold_scores.append(
                    float(balanced_accuracy_score(canonical.y[test_idx], predictions))
                )
                first_fold_seconds = time.perf_counter() - start
                if fold_index == 0 and first_fold_seconds > self.config.first_fold_timeout_s:
                    logger.warning(
                        "Soft timeout: %s on %s (%.0fs first fold) — skipping remaining folds",
                        algorithm,
                        dataset.name,
                        first_fold_seconds,
                    )
                    fold_scores = []
                    break
        except Exception as error:  # keep the grid running over 300+ datasets
            logger.warning("%s failed on %s: %s", algorithm, dataset.name, error)
            fold_scores = []
        seconds = time.perf_counter() - start
        score = float(np.mean(fold_scores)) if fold_scores else float("nan")
        return {
            "dataset_id": dataset.dataset_id,
            "algorithm": algorithm,
            "score": score,
            "seconds": seconds,
        }

    def load_cache(self) -> pd.DataFrame:
        """Read the incremental cache, or an empty frame on first run."""
        if self.cache_path.exists():
            return pd.read_parquet(self.cache_path)
        return pd.DataFrame(columns=["dataset_id", "algorithm", "score", "seconds"])
