"""Assignment step 3: meta-features are invariant to permutations.

Rows, columns and category labels are permuted at random; the full meta-feature
vector must not change (up to float tolerance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.extractor import default_extractor
from tests.conftest import make_dataset

EXTRACTOR = default_extractor(include_landmarkers=True)
RTOL = 1e-7
ATOL = 1e-9

CATEGORY_RELABEL = {"red": "crimson", "green": "emerald", "blue": "azure"}


def permute(dataset: Dataset, seed: int, relabel: bool) -> Dataset:
    """Random row and column permutation, optional category relabeling."""
    rng = np.random.default_rng(seed)
    row_order = rng.permutation(len(dataset.X))
    column_order = rng.permutation(dataset.X.shape[1])
    X = dataset.X.iloc[row_order, column_order].reset_index(drop=True)
    if relabel:
        categorical_columns = dataset.X.columns[dataset.categorical_mask]
        for column in categorical_columns:
            if column in X.columns:
                X[column] = X[column].map(CATEGORY_RELABEL).fillna(X[column])
    return Dataset(
        dataset_id=dataset.dataset_id,
        name=dataset.name,
        X=X,
        y=dataset.y[row_order],
        categorical_mask=dataset.categorical_mask[column_order],
        source=dataset.source,
        missing_ratio=dataset.missing_ratio,
    )


def assert_vectors_match(left: pd.Series, right: pd.Series) -> None:
    assert list(left.index) == list(right.index)
    np.testing.assert_allclose(left.to_numpy(), right.to_numpy(), rtol=RTOL, atol=ATOL)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000), relabel=st.booleans())
def test_metafeatures_invariant_under_permutations(seed: int, relabel: bool) -> None:
    dataset = make_dataset(n_rows=120, seed=1)
    baseline = EXTRACTOR.extract(dataset)
    permuted = permute(dataset, seed=seed, relabel=relabel)
    assert_vectors_match(baseline, EXTRACTOR.extract(permuted))


def test_metafeatures_invariant_twenty_fixed_permutations() -> None:
    dataset = make_dataset(n_rows=150, seed=2)
    baseline = EXTRACTOR.extract(dataset)
    for seed in range(20):
        permuted = permute(dataset, seed=seed, relabel=seed % 2 == 0)
        assert_vectors_match(baseline, EXTRACTOR.extract(permuted))
