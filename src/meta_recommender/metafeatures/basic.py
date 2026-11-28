"""Basic (simple) meta-features."""

from __future__ import annotations

import numpy as np

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.base import MetaFeature, MetaFeatureGroup


class BasicMetaFeatures(MetaFeature):
    """Dataset dimensions and composition."""

    group = MetaFeatureGroup.BASIC

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """Sizes, class count, categorical share, dimensionality and missing ratio."""
        n_objects = dataset.n_rows
        n_features = dataset.n_features
        return {
            "n_objects": float(n_objects),
            "n_features": float(n_features),
            "n_classes": float(dataset.n_classes),
            "log_n_objects": float(np.log(max(n_objects, 1))),
            "log_n_features": float(np.log(max(n_features, 1))),
            "categorical_share": (float(np.mean(dataset.categorical_mask)) if n_features else 0.0),
            "dimensionality_ratio": float(n_features / n_objects) if n_objects else 0.0,
            "missing_ratio": dataset.missing_ratio,
        }
