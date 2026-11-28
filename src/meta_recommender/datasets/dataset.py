"""The cleaned-dataset value object."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from meta_recommender.arrays import BoolArray, LabelArray


class SourceKind(StrEnum):
    """Where a dataset came from."""

    ARCHIVE = "archive"
    OPENML_API = "openml_api"


@dataclass(frozen=True)
class Dataset:
    """A cleaned tabular classification dataset.

    Attributes:
        dataset_id: OpenML dataset id.
        name: Human-readable dataset name.
        X: Feature frame after cleaning (imputed, no missing values).
        y: Integer-encoded class labels (y is the standard target symbol).
        categorical_mask: True per column that is categorical.
        source: Which source produced the dataset.
        missing_ratio: Share of missing cells BEFORE imputation (meta-feature).
    """

    dataset_id: int
    name: str
    X: pd.DataFrame
    y: LabelArray
    categorical_mask: BoolArray
    source: SourceKind
    missing_ratio: float

    @property
    def n_rows(self) -> int:
        """Number of objects."""
        return len(self.X)

    @property
    def n_features(self) -> int:
        """Number of feature columns."""
        return int(self.X.shape[1])

    @property
    def n_classes(self) -> int:
        """Number of distinct classes."""
        return len(np.unique(self.y))
