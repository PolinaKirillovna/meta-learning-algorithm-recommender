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
    """Order columns by content-derived keys, not by their incoming position.

    Summary statistics alone are not a safe sort key: computing a mean over a
    permuted row order perturbs the last float bits, and columns whose true
    statistics are tied (e.g. standardized synthetic features) would be ordered
    by that noise. The keys are therefore rounded, and ties fall through to the
    sorted value tuple, which is exact and row-order-independent. Columns with
    identical value multisets remain interchangeable; the empirical
    `invariance-audit` CLI checks that this residual symmetry does not move any
    meta-feature on real datasets.
    """
    keys = []
    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        if len(column):
            stats = (
                round(float(np.mean(column)), ROUNDING_DECIMALS),
                round(float(np.std(column)), ROUNDING_DECIMALS),
                float(np.min(column)),
                float(np.max(column)),
                round(float(np.median(column)), ROUNDING_DECIMALS),
            )
        else:
            stats = (0.0, 0.0, 0.0, 0.0, 0.0)
        sorted_values = tuple(np.sort(column).tolist())
        keys.append((bool(discrete_mask[column_index]), stats, sorted_values))
    return sorted(range(matrix.shape[1]), key=lambda index: keys[index])


def canonical_row_order(matrix: FloatArray, y: LabelArray) -> FloatArray:
    """Lexicographic row order over (features, target)."""
    sort_keys = [y.astype(np.float64)] + [matrix[:, i] for i in range(matrix.shape[1])]
    # np.lexsort sorts by the LAST key first, so keys are passed reversed.
    order: FloatArray = np.lexsort(tuple(reversed(sort_keys)))
    return order
