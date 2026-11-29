"""Meta-dataset cleaner, builder and regret math."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meta_recommender.config import MetaConfig
from meta_recommender.meta.builder import MetaDatasetBuilder
from meta_recommender.meta.cleaner import MetaDatasetCleaner
from meta_recommender.meta.evaluator import MetaEvaluator


def test_cleaner_handles_inf_nan_constants_and_outliers() -> None:
    matrix = pd.DataFrame(
        {
            "with_inf": [1.0, np.inf, 2.0, 3.0, -np.inf, 2.0, 1.0, 2.0, 3.0, 2.0],
            "mostly_nan": [np.nan] * 8 + [1.0, 2.0],
            "constant": [7.0] * 10,
            "outlier": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.1, 0.9, 1000.0],
            "healthy": list(range(10)),
        },
        index=pd.RangeIndex(10, name="dataset_id"),
    )
    cleaned, report = MetaDatasetCleaner(nan_feature_threshold=0.3, clip_quantile=0.05).clean(
        matrix
    )
    assert report.n_inf_cells == 2
    assert "mostly_nan" in report.dropped_nan_features
    assert "constant" in report.dropped_constant_features
    assert np.isfinite(cleaned.to_numpy()).all()
    assert cleaned["outlier"].max() < 1000.0


def test_builder_picks_argmax_algorithm() -> None:
    meta_features = pd.DataFrame(
        {"f1": [0.1, 0.2, 0.3, 0.4], "f2": [1.0, 2.0, 3.0, 4.0]},
        index=pd.Index([10, 20, 30, 40], name="dataset_id"),
    )
    tidy = pd.DataFrame(
        {
            "dataset_id": [10, 10, 20, 20, 30, 30, 40, 40],
            "algorithm": ["knn", "rf"] * 4,
            "score": [0.9, 0.5, 0.4, 0.8, 0.7, 0.6, 0.2, 0.9],
        }
    )
    meta_dataset = MetaDatasetBuilder(MetaDatasetCleaner()).build(meta_features, tidy)
    assert list(meta_dataset.y) == ["knn", "rf", "knn", "rf"]
    assert meta_dataset.scores.shape == (4, 2)


def test_single_best_and_regret_math() -> None:
    rng = np.random.default_rng(0)
    n = 40
    meta_features = pd.DataFrame(
        {"f1": rng.normal(size=n), "f2": rng.normal(size=n)},
        index=pd.RangeIndex(n, name="dataset_id"),
    )
    # Algorithm "a" always scores 0.8, "b" always 0.6 -> single_best picks "a",
    # oracle = 0.8 everywhere, so single_best regret must be ~0.
    tidy = pd.DataFrame(
        {
            "dataset_id": np.repeat(np.arange(n), 2),
            "algorithm": ["a", "b"] * n,
            "score": [0.8, 0.6] * n,
        }
    )
    meta_dataset = MetaDatasetBuilder(MetaDatasetCleaner()).build(meta_features, tidy)
    config = MetaConfig(learners=("majority", "single_best"), cv_folds=4, cv_repeats=1)
    results = MetaEvaluator(config).evaluate(meta_dataset, grouped=False)
    single_best = results.table.set_index("learner").loc["single_best"]
    assert single_best["regret_mean"] < 1e-12
    assert single_best["accuracy_mean"] == 1.0
