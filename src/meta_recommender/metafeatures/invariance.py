"""Permutation-invariance checking shared by the tests and the audit CLI.

A meta-feature extractor is permutation-invariant when shuffling rows,
shuffling columns or relabeling categories leaves the whole meta-feature
vector unchanged (up to floating-point tolerance). The own extractor achieves
this by dataset stabilization (canonical encoding); the audit quantifies how a
non-stabilized extractor behaves on the same transformations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from meta_recommender.datasets.dataset import Dataset

logger = logging.getLogger(__name__)

RTOL = 1e-7
ATOL = 1e-9
RELABEL_SUFFIX = "_relabeled"


def permute_dataset(dataset: Dataset, seed: int, relabel: bool) -> Dataset:
    """Random row and column permutation, optional category relabeling.

    Relabeling renames every category value (bijectively, by appending a
    suffix), which must not change any meta-feature that treats categories as
    unordered symbols.
    """
    rng = np.random.default_rng(seed)
    row_order = rng.permutation(len(dataset.X))
    column_order = rng.permutation(dataset.X.shape[1])
    X = dataset.X.iloc[row_order, column_order].reset_index(drop=True)
    if relabel:
        for column in dataset.X.columns[dataset.categorical_mask]:
            if column in X.columns:
                X[column] = X[column].astype(str) + RELABEL_SUFFIX
    return Dataset(
        dataset_id=dataset.dataset_id,
        name=dataset.name,
        X=X,
        y=dataset.y[row_order],
        categorical_mask=dataset.categorical_mask[column_order],
        source=dataset.source,
        missing_ratio=dataset.missing_ratio,
    )


@dataclass(frozen=True)
class InvarianceReport:
    """Per-feature verdicts of a permutation audit."""

    table: pd.DataFrame

    @property
    def n_invariant(self) -> int:
        """Number of features unchanged under every permutation."""
        return int(self.table["invariant"].sum())

    @property
    def n_total(self) -> int:
        """Total number of audited features."""
        return len(self.table)


def audit_invariance(
    extract: Callable[[Dataset], pd.Series],
    dataset: Dataset,
    n_permutations: int = 20,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> InvarianceReport:
    """Check every feature of ``extract`` under random permutations.

    A feature is invariant when, for every permutation, its value matches the
    baseline within tolerance (NaN in both counts as a match — a feature that
    consistently fails to compute is still deterministic).
    """
    baseline = extract(dataset)
    max_delta = pd.Series(0.0, index=baseline.index)
    for seed in range(n_permutations):
        permuted = permute_dataset(dataset, seed=seed, relabel=seed % 2 == 0)
        candidate = extract(permuted).reindex(baseline.index)
        both_nan = baseline.isna() & candidate.isna()
        delta = (candidate - baseline).abs()
        delta[both_nan] = 0.0
        delta[baseline.isna() ^ candidate.isna()] = np.inf
        max_delta = pd.concat([max_delta, delta], axis=1).max(axis=1)
    tolerance = atol + rtol * baseline.abs().fillna(0.0)
    table = pd.DataFrame(
        {
            "feature": baseline.index,
            "max_abs_delta": max_delta.to_numpy(),
            "invariant": (max_delta <= tolerance).to_numpy(),
        }
    )
    return InvarianceReport(table=table.reset_index(drop=True))
