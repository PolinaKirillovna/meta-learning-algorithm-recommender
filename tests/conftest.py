"""Shared fixtures: small synthetic datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meta_recommender.datasets.dataset import Dataset, SourceKind


def make_dataset(n_rows: int = 150, seed: int = 0, name: str = "toy") -> Dataset:
    """A small mixed-type classification dataset with a learnable signal."""
    rng = np.random.default_rng(seed)
    numeric_a = rng.normal(0.0, 1.0, n_rows)
    numeric_b = rng.normal(5.0, 2.0, n_rows)
    categories = rng.choice(["red", "green", "blue"], n_rows, p=[0.5, 0.3, 0.2])
    logits = 1.2 * numeric_a + 0.8 * (categories == "red") + rng.normal(0, 0.5, n_rows)
    y = (logits > 0.5).astype(np.int_)
    X = pd.DataFrame({"a": numeric_a, "b": numeric_b, "color": categories})
    return Dataset(
        dataset_id=seed,
        name=name,
        X=X,
        y=y,
        categorical_mask=np.array([False, False, True]),
        source=SourceKind.ARCHIVE,
        missing_ratio=0.05,
    )


@pytest.fixture()
def toy_dataset() -> Dataset:
    return make_dataset()


@pytest.fixture()
def toy_datasets() -> list[Dataset]:
    return [make_dataset(seed=seed, name=f"toy{seed}") for seed in range(3)]
