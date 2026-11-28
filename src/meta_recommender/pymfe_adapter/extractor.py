"""Adapter around PyMFE exposing the project extractor interface.

Known issue (explicitly handled, see REPORT): PyMFE emits NaN/inf and extreme
outliers for some meta-features on degenerate datasets, plus runtime warnings.
Raw output is passed through the same :class:`MetaDatasetCleaner` as the
hand-made extractor, and per-dataset failures are logged and skipped rather
than crashing the 300-dataset sweep.
"""

from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd
from pymfe.mfe import MFE

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.encoding import canonicalize

logger = logging.getLogger(__name__)

PYMFE_GROUPS = ("general", "statistical", "info-theory", "model-based", "landmarking")
PYMFE_SEED = 42


class PyMFEExtractor:
    """Extract PyMFE meta-features; same call signature as the own extractor."""

    def __init__(self, groups: tuple[str, ...] = PYMFE_GROUPS) -> None:
        """Choose PyMFE groups (defaults to the assignment's five)."""
        self.groups = groups

    def extract(self, dataset: Dataset) -> pd.Series:
        """Run PyMFE on the canonical numeric encoding of one dataset."""
        canonical = canonicalize(dataset)
        extractor = MFE(groups=list(self.groups), random_state=PYMFE_SEED, suppress_warnings=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            extractor.fit(canonical.matrix, canonical.y)
            names, values = extractor.extract(suppress_warnings=True)
        series = pd.Series(
            [float(value) if value is not None else np.nan for value in values],
            index=names,
            dtype=float,
        )
        return series.add_prefix("pymfe_")

    def extract_many(self, datasets: list[Dataset]) -> tuple[pd.DataFrame, pd.Series]:
        """Extract for many datasets, skipping failures; returns (matrix, timings)."""
        rows: dict[int, pd.Series] = {}
        timings: dict[int, float] = {}
        for dataset in datasets:
            start = time.perf_counter()
            try:
                rows[dataset.dataset_id] = self.extract(dataset)
            except Exception as error:  # PyMFE raises arbitrary errors on edge cases
                logger.warning("PyMFE failed for %s: %s", dataset.name, error)
                continue
            timings[dataset.dataset_id] = time.perf_counter() - start
        matrix = pd.DataFrame(rows).T
        matrix.index.name = "dataset_id"
        return matrix, pd.Series(timings, name="extraction_seconds")
