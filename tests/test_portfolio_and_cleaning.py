"""Portfolio evaluation and the dataset cleaning pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta_recommender.config import DataConfig, PortfolioConfig
from meta_recommender.datasets.cleaning import CleaningPipeline
from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.errors import DatasetUnusableError
from meta_recommender.portfolio.evaluator import PortfolioEvaluator


def test_cleaning_imputes_and_encodes() -> None:
    frame = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 4.0] * 30,
            "cat": ["x", "y", None, "x"] * 30,
            "label": ["yes", "no"] * 60,
        }
    )
    config = DataConfig(min_rows=10, min_class_count=5)
    dataset = CleaningPipeline(config).clean(1, "toy", frame, "label", SourceKind.ARCHIVE)
    assert not dataset.X.isna().to_numpy().any()
    assert dataset.n_classes == 2
    assert dataset.missing_ratio == pytest.approx(60 / 240)
    assert dataset.categorical_mask.tolist() == [False, True]


def test_cleaning_rejects_single_class() -> None:
    frame = pd.DataFrame({"num": list(range(200)), "label": ["same"] * 200})
    with pytest.raises(DatasetUnusableError):
        CleaningPipeline(DataConfig()).clean(1, "bad", frame, "label", SourceKind.ARCHIVE)


def test_portfolio_evaluator_scores_and_caches(toy_datasets: list[Dataset], tmp_path: Path) -> None:
    config = PortfolioConfig(algorithms=("knn", "gaussian_nb"), cv_folds=3, n_jobs=1)
    evaluator = PortfolioEvaluator(config, tmp_path / "scores.parquet")
    first = evaluator.evaluate_all(toy_datasets)
    assert len(first) == len(toy_datasets) * 2
    assert first["score"].between(0.3, 1.0).all()
    # Second call must come purely from cache (same rows, no duplicates).
    second = evaluator.evaluate_all(toy_datasets)
    assert len(second) == len(first)
