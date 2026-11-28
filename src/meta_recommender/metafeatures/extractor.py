"""Composite extractor returning one named meta-feature vector per dataset."""

from __future__ import annotations

import logging
import time

import pandas as pd

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.errors import ExtractionError
from meta_recommender.metafeatures.base import MetaFeature
from meta_recommender.metafeatures.basic import BasicMetaFeatures
from meta_recommender.metafeatures.landmarkers import LandmarkerMetaFeatures
from meta_recommender.metafeatures.statistical import (
    CorrelationMetaFeatures,
    DistributionMetaFeatures,
    TargetMetaFeatures,
)
from meta_recommender.metafeatures.structural import StructuralMetaFeatures

logger = logging.getLogger(__name__)


class MetaFeatureExtractor:
    """Compose meta-feature families into one deterministic named vector."""

    def __init__(self, features: tuple[MetaFeature, ...]) -> None:
        """Inject the feature families (strategy pattern, order-stable output)."""
        self.features = features

    def extract(self, dataset: Dataset) -> pd.Series:
        """Compute every family; returns a named vector (index = feature names)."""
        values: dict[str, float] = {}
        for feature in self.features:
            family_values = feature.compute(dataset)
            overlap = set(family_values) & set(values)
            if overlap:
                raise ExtractionError(f"Duplicate meta-feature names: {sorted(overlap)}")
            values.update(family_values)
        return pd.Series(values, dtype=float)

    def extract_many(self, datasets: list[Dataset]) -> tuple[pd.DataFrame, pd.Series]:
        """Extract for many datasets; returns (matrix, seconds-per-dataset)."""
        rows: dict[int, pd.Series] = {}
        timings: dict[int, float] = {}
        for dataset in datasets:
            start = time.perf_counter()
            try:
                rows[dataset.dataset_id] = self.extract(dataset)
            except Exception as error:
                logger.warning("Extraction failed for %s: %s", dataset.name, error)
                continue
            timings[dataset.dataset_id] = time.perf_counter() - start
        matrix = pd.DataFrame(rows).T
        matrix.index.name = "dataset_id"
        return matrix, pd.Series(timings, name="extraction_seconds")


def default_extractor(include_landmarkers: bool = True) -> MetaFeatureExtractor:
    """The full hand-implemented extractor used across the lab."""
    features: tuple[MetaFeature, ...] = (
        BasicMetaFeatures(),
        DistributionMetaFeatures(),
        TargetMetaFeatures(),
        CorrelationMetaFeatures(),
        StructuralMetaFeatures(),
    )
    if include_landmarkers:
        features = (*features, LandmarkerMetaFeatures())
    return MetaFeatureExtractor(features)
