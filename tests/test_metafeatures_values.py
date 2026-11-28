"""Hand-checked meta-feature values on tiny constructed datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.metafeatures.base import entropy_bits
from meta_recommender.metafeatures.basic import BasicMetaFeatures
from meta_recommender.metafeatures.statistical import (
    CorrelationMetaFeatures,
    TargetMetaFeatures,
)


def tiny(X: pd.DataFrame, y: np.ndarray, categorical: list[bool]) -> Dataset:
    return Dataset(
        dataset_id=1,
        name="tiny",
        X=X,
        y=y.astype(np.int_),
        categorical_mask=np.array(categorical, dtype=np.bool_),
        source=SourceKind.ARCHIVE,
        missing_ratio=0.25,
    )


def test_entropy_of_balanced_binary_is_one_bit() -> None:
    assert entropy_bits(np.array([50.0, 50.0])) == pytest.approx(1.0)


def test_entropy_of_single_class_is_zero() -> None:
    assert entropy_bits(np.array([100.0])) == pytest.approx(0.0)


def test_basic_counts() -> None:
    X = pd.DataFrame({"n1": [1.0, 2.0, 3.0, 4.0], "c1": ["a", "a", "b", "b"]})
    dataset = tiny(X, np.array([0, 0, 1, 1]), [False, True])
    values = BasicMetaFeatures().compute(dataset)
    assert values["n_objects"] == 4.0
    assert values["n_features"] == 2.0
    assert values["n_classes"] == 2.0
    assert values["categorical_share"] == pytest.approx(0.5)
    assert values["dimensionality_ratio"] == pytest.approx(0.5)
    assert values["missing_ratio"] == pytest.approx(0.25)


def test_class_entropy_balanced_binary() -> None:
    X = pd.DataFrame({"n1": [1.0, 2.0, 3.0, 4.0]})
    dataset = tiny(X, np.array([0, 1, 0, 1]), [False])
    values = TargetMetaFeatures().compute(dataset)
    assert values["class_entropy"] == pytest.approx(1.0)
    assert values["class_entropy_normalized"] == pytest.approx(1.0)
    assert values["minority_class_share"] == pytest.approx(0.5)


def test_duplicated_column_correlates_perfectly() -> None:
    base = np.linspace(0.0, 1.0, 50)
    X = pd.DataFrame({"n1": base, "n2": base.copy()})
    dataset = tiny(X, (base > 0.5).astype(np.int_), [False, False])
    values = CorrelationMetaFeatures().compute(dataset)
    assert values["mean_abs_correlation"] == pytest.approx(1.0)
