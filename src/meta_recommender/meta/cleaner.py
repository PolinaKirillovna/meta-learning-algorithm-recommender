"""Cleaning of meta-feature matrices (inf/NaN/outliers).

PyMFE (and occasionally the hand-made extractor on degenerate datasets)
produces inf, NaN and extreme outliers. The instructor explicitly checks this
handling, so it is a single documented, reusable component applied to BOTH
meta-feature variants:

1. replace ±inf with NaN;
2. drop meta-features with more than ``nan_feature_threshold`` NaN share;
3. impute remaining NaN with the column median;
4. clip every column to its [q, 1-q] quantiles (default q=1%) to tame outliers;
5. drop near-constant columns (std < 1e-9) that carry no signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NEAR_CONSTANT_STD = 1e-9


@dataclass(frozen=True)
class CleaningReport:
    """What the cleaner did — shown in the lab report."""

    n_inf_cells: int
    n_nan_cells_before: int
    dropped_nan_features: tuple[str, ...]
    dropped_constant_features: tuple[str, ...]
    n_clipped_cells: int


class MetaDatasetCleaner:
    """Deterministic inf/NaN/outlier handling for meta-feature matrices."""

    def __init__(self, nan_feature_threshold: float = 0.3, clip_quantile: float = 0.01) -> None:
        """Set the NaN-share drop threshold and the clipping quantile."""
        self.nan_feature_threshold = nan_feature_threshold
        self.clip_quantile = clip_quantile

    def clean(self, matrix: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        """Clean a (datasets x meta-features) matrix; returns (clean, report)."""
        working = matrix.copy()
        n_inf = int(np.isinf(working.to_numpy(dtype=np.float64, na_value=np.nan)).sum())
        working = working.replace([np.inf, -np.inf], np.nan)
        n_nan_before = int(working.isna().to_numpy().sum())

        nan_share = working.isna().mean()
        dropped_nan = tuple(nan_share.index[nan_share > self.nan_feature_threshold])
        working = working.drop(columns=list(dropped_nan))

        working = working.fillna(working.median())

        lower = working.quantile(self.clip_quantile)
        upper = working.quantile(1.0 - self.clip_quantile)
        before_clip = working.to_numpy(dtype=np.float64)
        working = working.clip(lower=lower, upper=upper, axis=1)
        n_clipped = int((before_clip != working.to_numpy(dtype=np.float64)).sum())

        stds = working.std()
        dropped_constant = tuple(stds.index[stds < NEAR_CONSTANT_STD])
        working = working.drop(columns=list(dropped_constant))

        report = CleaningReport(
            n_inf_cells=n_inf,
            n_nan_cells_before=n_nan_before,
            dropped_nan_features=dropped_nan,
            dropped_constant_features=dropped_constant,
            n_clipped_cells=n_clipped,
        )
        logger.info(
            "Meta-matrix cleaned: %d inf, %d NaN, dropped %d NaN-features, "
            "%d constant features, clipped %d cells",
            n_inf,
            n_nan_before,
            len(dropped_nan),
            len(dropped_constant),
            n_clipped,
        )
        return working, report
