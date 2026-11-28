"""Build the meta-dataset: meta-features -> best algorithm per dataset."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from meta_recommender.errors import PortfolioError
from meta_recommender.meta.cleaner import CleaningReport, MetaDatasetCleaner

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetaDataset:
    """The meta-level learning problem.

    Attributes:
        X: Cleaned meta-feature matrix, one row per dataset.
        y: Best algorithm name per dataset (meta-class).
        scores: Full (dataset x algorithm) balanced-accuracy matrix.
        cleaning_report: What the cleaner changed.
    """

    X: pd.DataFrame
    y: pd.Series
    scores: pd.DataFrame
    cleaning_report: CleaningReport

    @property
    def class_distribution(self) -> pd.Series:
        """Meta-class counts (how often each algorithm wins)."""
        return self.y.value_counts()


class MetaDatasetBuilder:
    """Join meta-features with portfolio scores into a meta-dataset."""

    def __init__(self, cleaner: MetaDatasetCleaner) -> None:
        """Inject the shared inf/NaN/outlier cleaner."""
        self.cleaner = cleaner

    def build(self, meta_features: pd.DataFrame, tidy_scores: pd.DataFrame) -> MetaDataset:
        """Build the meta-dataset from raw extractor output and tidy scores.

        Args:
            meta_features: (datasets x meta-features), index = dataset_id.
            tidy_scores: columns (dataset_id, algorithm, score).
        """
        scores = tidy_scores.pivot(index="dataset_id", columns="algorithm", values="score")
        # A dataset is usable at the meta level when every algorithm has a score
        # (NaN = failure/timeout) and its meta-features extracted successfully.
        usable = scores.dropna().index.intersection(meta_features.index)
        if len(usable) == 0:
            raise PortfolioError("No datasets have complete scores and meta-features")
        scores = scores.loc[usable]
        X_raw = meta_features.loc[usable]
        X, report = self.cleaner.clean(X_raw)
        y = scores.idxmax(axis=1)
        y.name = "best_algorithm"
        logger.info(
            "Meta-dataset: %d datasets, %d meta-features, class distribution: %s",
            len(X),
            X.shape[1],
            y.value_counts().to_dict(),
        )
        return MetaDataset(X=X, y=y, scores=scores, cleaning_report=report)
