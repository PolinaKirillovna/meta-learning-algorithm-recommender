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
    """Extract PyMFE meta-features; same call signature as the own extractor.

    With ``stabilized=True`` (default) PyMFE runs on the canonical encoding
    (dataset stabilization), which makes its output permutation-invariant the
    same way the own extractor is. ``stabilized=False`` feeds PyMFE the raw
    row/column order with first-appearance category codes — the naive usage
    audited in the invariance study.
    """

    def __init__(self, groups: tuple[str, ...] = PYMFE_GROUPS, stabilized: bool = True) -> None:
        """Choose PyMFE groups (defaults to the assignment's five)."""
        self.groups = groups
        self.stabilized = stabilized

    def encode_raw(self, dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
        """Order-preserving numeric encoding (what a naive pipeline would do)."""
        columns = []
        for column_name, is_categorical in zip(
            dataset.X.columns, dataset.categorical_mask, strict=True
        ):
            column = dataset.X[column_name]
            if is_categorical:
                codes, unused_uniques = pd.factorize(column.astype(str), sort=False)
                columns.append(codes.astype(np.float64))
            else:
                columns.append(column.to_numpy(dtype=np.float64))
        matrix = (
            np.column_stack(columns) if columns else np.zeros((len(dataset.X), 0), dtype=np.float64)
        )
        return matrix, dataset.y

    def extract(self, dataset: Dataset) -> pd.Series:
        """Run PyMFE on the (stabilized or raw) numeric encoding of one dataset."""
        if self.stabilized:
            canonical = canonicalize(dataset)
            matrix, y = canonical.matrix, canonical.y
        else:
            matrix, y = self.encode_raw(dataset)
        extractor = MFE(groups=list(self.groups), random_state=PYMFE_SEED, suppress_warnings=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            extractor.fit(matrix, y)
            names, values = extractor.extract(suppress_warnings=True)
        series = pd.Series(
            [float(value) if value is not None else np.nan for value in values],
            index=names,
            dtype=float,
        )
        return series.add_prefix("pymfe_")

    def feature_groups(self) -> dict[str, str]:
        """Map extracted feature base names to their PyMFE group."""
        mapping: dict[str, str] = {}
        for group in self.groups:
            for name in MFE.valid_metafeatures(groups=[group]):
                mapping[name] = group
        return mapping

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
