"""Canonical numeric encoding of a dataset for model-based meta-features.

Model-based meta-features (decision tree, mutual information) are only
permutation-invariant if the matrix fed to the model does not depend on the
incoming row order, column order or category labels. This module guarantees it:

- categorical columns are *frequency-encoded* (category -> relative frequency),
  which is invariant to relabeling by construction;
- columns are re-ordered by a content-derived key (their value statistics), so
  any incoming column permutation maps to the same canonical order;
- rows are re-ordered lexicographically by (encoded features, target), so any
  incoming row permutation maps to the same canonical order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meta_recommender.arrays import BoolArray, FloatArray, LabelArray
from meta_recommender.datasets.dataset import Dataset

ROUNDING_DECIMALS = 12


@dataclass(frozen=True)
class CanonicalData:
    """Dataset encoded as a canonical numeric matrix."""

    matrix: FloatArray
    y: LabelArray
    discrete_mask: BoolArray


def frequency_encode(column: pd.Series) -> FloatArray:
    """Map every category to its relative frequency (relabel-invariant)."""
    frequencies = column.value_counts(normalize=True)
    encoded: FloatArray = column.map(frequencies).to_numpy(dtype=np.float64)
    return encoded


def canonicalize(dataset: Dataset) -> CanonicalData:
    """Encode and re-order a dataset so the result ignores input permutations."""
    encoded_columns: list[FloatArray] = []
    discrete_flags: list[bool] = []
    for column_name, is_categorical in zip(
        dataset.X.columns, dataset.categorical_mask, strict=True
    ):
        column = dataset.X[column_name]
        if is_categorical:
            encoded_columns.append(frequency_encode(column))
            discrete_flags.append(True)
        else:
            encoded_columns.append(column.to_numpy(dtype=np.float64))
            discrete_flags.append(False)

    matrix = (
        np.column_stack(encoded_columns)
        if encoded_columns
        else np.zeros((len(dataset.X), 0), dtype=np.float64)
    )
    matrix = np.round(matrix, ROUNDING_DECIMALS)
    discrete = np.asarray(discrete_flags, dtype=np.bool_)

    column_order = canonical_column_order(matrix, discrete)
    matrix = matrix[:, column_order]
    discrete = discrete[column_order]

    row_order = canonical_row_order(matrix, dataset.y)
    return CanonicalData(matrix=matrix[row_order], y=dataset.y[row_order], discrete_mask=discrete)


def canonical_column_order(matrix: FloatArray, discrete_mask: BoolArray) -> list[int]:
    """Order columns by content statistics, not by their incoming position."""
    keys = []
    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        keys.append(
            (
                bool(discrete_mask[column_index]),
                float(np.mean(column)),
                float(np.std(column)),
                float(np.min(column)) if len(column) else 0.0,
                float(np.max(column)) if len(column) else 0.0,
                float(np.median(column)) if len(column) else 0.0,
            )
        )
    return sorted(range(matrix.shape[1]), key=lambda index: keys[index])


def canonical_row_order(matrix: FloatArray, y: LabelArray) -> FloatArray:
    """Lexicographic row order over (features, target)."""
    sort_keys = [y.astype(np.float64)] + [matrix[:, i] for i in range(matrix.shape[1])]
    # np.lexsort sorts by the LAST key first, so keys are passed reversed.
    order: FloatArray = np.lexsort(tuple(reversed(sort_keys)))
    return order
