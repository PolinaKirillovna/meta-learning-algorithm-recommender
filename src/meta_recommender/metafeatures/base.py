"""Meta-feature interface and shared helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum

import numpy as np

from meta_recommender.arrays import FloatArray
from meta_recommender.datasets.dataset import Dataset


class MetaFeatureGroup(StrEnum):
    """Assignment groups of meta-features."""

    BASIC = "basic"
    STATISTICAL = "statistical"
    STRUCTURAL = "structural"
    LANDMARKER = "landmarker"


class MetaFeature(ABC):
    """One meta-feature family producing named scalar values for a dataset."""

    group: MetaFeatureGroup

    @abstractmethod
    def compute(self, dataset: Dataset) -> dict[str, float]:
        """Return named scalar meta-feature values for the dataset."""


def aggregate(values: FloatArray, prefix: str) -> dict[str, float]:
    """Order-free aggregation of a per-column vector: min/max/mean/std.

    Empty input yields NaN for all aggregates (cleaned later by the
    meta-dataset cleaner) so extractors stay total functions.
    """
    if len(values) == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("min", "max", "mean", "std")}
    return {
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
    }


def entropy_bits(counts: FloatArray) -> float:
    """Shannon entropy in bits of a count vector (0 for a single category).

    H = -sum(p_i * log2(p_i)) where p_i are normalised counts; math-standard
    symbols p and H as in the lecture formula.
    """
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    probabilities = np.asarray(counts, dtype=np.float64) / total
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))
