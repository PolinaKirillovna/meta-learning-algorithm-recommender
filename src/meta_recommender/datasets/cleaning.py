"""Cleaning pipeline: raw frame -> usable classification dataset.

Rules (also used as the usability filter, documented in DECISIONS.md):
- rows with a missing target are dropped;
- numeric features are median-imputed, categorical features mode-imputed;
- the target is label-encoded; the pre-imputation missing ratio is preserved
  as dataset metadata because it is itself a meta-feature;
- a dataset is usable when, after cleaning: min_rows <= n_rows <= max_rows,
  1 <= n_features <= max_features, 2 <= n_classes <= max_classes, the missing
  ratio is at most max_missing_ratio and every kept class has at least
  min_class_count instances (tiny classes break stratified CV).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meta_recommender.arrays import BoolArray, LabelArray
from meta_recommender.config import DataConfig
from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.errors import DatasetUnusableError


class CleaningPipeline:
    """Impute, encode and filter a raw frame into a :class:`Dataset`."""

    def __init__(self, config: DataConfig) -> None:
        """Keep the usability thresholds."""
        self.config = config

    def clean(
        self,
        dataset_id: int,
        name: str,
        frame: pd.DataFrame,
        target_column: str,
        source: SourceKind,
    ) -> Dataset:
        """Clean one raw frame; raise :class:`DatasetUnusableError` if it fails the filter.

        Args:
            dataset_id: OpenML id (used in manifests and caches).
            name: Dataset name.
            frame: Raw frame including the target column.
            target_column: Name of the target column.
            source: Provenance marker.
        """
        if target_column not in frame.columns:
            raise DatasetUnusableError(f"{name}: target column {target_column!r} missing")
        frame = frame.dropna(subset=[target_column])
        target_raw = frame[target_column]
        X = frame.drop(columns=[target_column])

        missing_ratio = float(X.isna().to_numpy().mean()) if X.size else 0.0

        categorical_mask = np.array(
            [not pd.api.types.is_numeric_dtype(X[column]) for column in X.columns],
            dtype=np.bool_,
        )
        X = self.impute(X, categorical_mask)
        y = self.encode_target(target_raw)
        X, y = self.drop_rare_classes(X, y)

        dataset = Dataset(
            dataset_id=dataset_id,
            name=name,
            X=X,
            y=y,
            categorical_mask=categorical_mask,
            source=source,
            missing_ratio=missing_ratio,
        )
        self.validate(dataset)
        return dataset

    def impute(self, X: pd.DataFrame, categorical_mask: BoolArray) -> pd.DataFrame:
        """Median-impute numeric columns, mode-impute categorical ones."""
        X = X.copy()
        for column, is_categorical in zip(X.columns, categorical_mask, strict=True):
            if not X[column].isna().any():
                continue
            if is_categorical:
                mode = X[column].mode(dropna=True)
                fill = mode.iloc[0] if not mode.empty else "missing"
            else:
                fill = float(X[column].median())
            X[column] = X[column].fillna(fill)
        return X

    def encode_target(self, target_raw: pd.Series) -> LabelArray:
        """Label-encode the target into 0..K-1 (order-free: by frequency then name)."""
        codes, unused_uniques = pd.factorize(target_raw, sort=True)
        encoded: LabelArray = codes.astype(np.int_)
        return encoded

    def drop_rare_classes(self, X: pd.DataFrame, y: LabelArray) -> tuple[pd.DataFrame, LabelArray]:
        """Drop classes with fewer than ``min_class_count`` instances."""
        values, counts = np.unique(y, return_counts=True)
        keep_classes = values[counts >= self.config.min_class_count]
        keep_rows = np.isin(y, keep_classes)
        X = X.loc[keep_rows].reset_index(drop=True)
        y = y[keep_rows]
        # Re-encode to a dense 0..K-1 range after dropping.
        codes, unused_uniques = pd.factorize(y, sort=True)
        return X, codes.astype(np.int_)

    def validate(self, dataset: Dataset) -> None:
        """Apply the usability filter; raise with the reason when it fails."""
        config = self.config
        reasons = []
        if not config.min_rows <= dataset.n_rows <= config.max_rows:
            reasons.append(f"rows={dataset.n_rows}")
        if not 1 <= dataset.n_features <= config.max_features:
            reasons.append(f"features={dataset.n_features}")
        if not 2 <= dataset.n_classes <= config.max_classes:  # noqa: PLR2004 - binary minimum
            reasons.append(f"classes={dataset.n_classes}")
        if dataset.missing_ratio > config.max_missing_ratio:
            reasons.append(f"missing={dataset.missing_ratio:.2f}")
        if reasons:
            raise DatasetUnusableError(f"{dataset.name}: " + ", ".join(reasons))
