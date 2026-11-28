"""Experiment configuration loaded from YAML files."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset sources and usability filter."""

    archive_dir: Path = Path("data/raw/OpenML_extracted")
    interim_dir: Path = Path("data/interim")
    manifest_path: Path = Path("data/manifest.csv")
    min_rows: int = 100
    max_rows: int = 5000
    max_features: int = 100
    max_classes: int = 10
    max_missing_ratio: float = 0.5
    min_class_count: int = 10
    min_datasets: int = 300
    max_datasets: int | None = None


@dataclass(frozen=True)
class PortfolioConfig:
    """Algorithm portfolio and validation protocol."""

    algorithms: tuple[str, ...] = (
        "knn",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "gaussian_nb",
        "svm_rbf",
    )
    cv_folds: int = 5
    n_jobs: int = 3
    first_fold_timeout_s: float = 30.0
    seed: int = 42


@dataclass(frozen=True)
class MetaConfig:
    """Meta-level learning protocol."""

    learners: tuple[str, ...] = ("majority", "single_best", "knn", "random_forest", "logistic")
    cv_folds: int = 5
    cv_repeats: int = 5
    nan_feature_threshold: float = 0.3
    clip_quantile: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    meta: MetaConfig = field(default_factory=MetaConfig)
    results_dir: Path = Path("results")
    figures_dir: Path = Path("reports/figures")
    seed: int = 42

    @staticmethod
    def from_yaml(path: Path | str) -> ExperimentConfig:
        """Load a configuration from YAML, applying defaults for absent keys."""
        with Path(path).open(encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        data_section = dict(raw.get("data", {}))
        for key in ("archive_dir", "interim_dir", "manifest_path"):
            if key in data_section:
                data_section[key] = Path(data_section[key])
        portfolio_section = dict(raw.get("portfolio", {}))
        if "algorithms" in portfolio_section:
            portfolio_section["algorithms"] = tuple(portfolio_section["algorithms"])
        meta_section = dict(raw.get("meta", {}))
        if "learners" in meta_section:
            meta_section["learners"] = tuple(meta_section["learners"])
        return ExperimentConfig(
            data=DataConfig(**data_section),
            portfolio=PortfolioConfig(**portfolio_section),
            meta=MetaConfig(**meta_section),
            results_dir=Path(raw.get("results_dir", "results")),
            figures_dir=Path(raw.get("figures_dir", "reports/figures")),
            seed=int(raw.get("seed", 42)),
        )


def set_global_seed(seed: int) -> None:
    """Seed python and numpy for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
