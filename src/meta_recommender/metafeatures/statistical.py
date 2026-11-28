"""Statistical meta-features (distribution, correlation, information)."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.base import (
    MetaFeature,
    MetaFeatureGroup,
    aggregate,
    entropy_bits,
)
from meta_recommender.metafeatures.encoding import canonicalize

MUTUAL_INFO_SEED = 42
MIN_COLUMNS_FOR_CORRELATION = 2


class DistributionMetaFeatures(MetaFeature):
    """Per-numeric-column moments, re-aggregated over columns (order-free)."""

    group = MetaFeatureGroup.STATISTICAL

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """min/max/mean/std over columns of mean, std, skewness and kurtosis."""
        numeric = dataset.X.loc[:, ~dataset.categorical_mask]
        values: dict[str, float] = {}
        matrix = numeric.to_numpy(dtype=np.float64)
        if matrix.shape[1] == 0:
            matrix = np.zeros((dataset.n_rows, 0))
        per_column = {
            "col_mean": matrix.mean(axis=0) if matrix.size else np.array([]),
            "col_std": matrix.std(axis=0) if matrix.size else np.array([]),
            "col_skewness": stats.skew(matrix, axis=0) if matrix.size else np.array([]),
            "col_kurtosis": stats.kurtosis(matrix, axis=0) if matrix.size else np.array([]),
        }
        for prefix, vector in per_column.items():
            values.update(aggregate(np.asarray(vector, dtype=np.float64), prefix))
        return values


class TargetMetaFeatures(MetaFeature):
    """Class entropy and class balance."""

    group = MetaFeatureGroup.STATISTICAL

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """Entropy (bits), normalised entropy and minority/majority shares."""
        unused_values, counts = np.unique(dataset.y, return_counts=True)
        class_entropy = entropy_bits(counts.astype(np.float64))
        max_entropy = float(np.log2(len(counts))) if len(counts) > 1 else 1.0
        shares = counts / counts.sum()
        return {
            "class_entropy": class_entropy,
            "class_entropy_normalized": class_entropy / max_entropy,
            "minority_class_share": float(shares.min()),
            "majority_class_share": float(shares.max()),
        }


class CorrelationMetaFeatures(MetaFeature):
    """Dependencies between features and with the target."""

    group = MetaFeatureGroup.STATISTICAL

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """Mean |Pearson| between numeric features; MI with target; category entropy."""
        values: dict[str, float] = {}
        numeric = dataset.X.loc[:, ~dataset.categorical_mask].to_numpy(dtype=np.float64)
        if numeric.shape[1] >= MIN_COLUMNS_FOR_CORRELATION:
            with np.errstate(invalid="ignore"):
                correlation = np.corrcoef(numeric, rowvar=False)
            upper = correlation[np.triu_indices_from(correlation, k=1)]
            upper = upper[~np.isnan(upper)]
            values["mean_abs_correlation"] = float(np.mean(np.abs(upper))) if len(upper) else 0.0
        else:
            values["mean_abs_correlation"] = 0.0

        canonical = canonicalize(dataset)
        if canonical.matrix.shape[1] > 0:
            mutual_information = mutual_info_classif(
                canonical.matrix,
                canonical.y,
                discrete_features=canonical.discrete_mask,
                random_state=MUTUAL_INFO_SEED,
            )
            values.update(aggregate(np.sort(mutual_information), "feature_target_mi"))
        else:
            values.update(aggregate(np.array([]), "feature_target_mi"))

        categorical = dataset.X.loc[:, dataset.categorical_mask]
        category_entropies = np.array(
            [
                entropy_bits(categorical[column].value_counts().to_numpy(dtype=np.float64))
                for column in categorical.columns
            ]
        )
        values.update(aggregate(np.sort(category_entropies), "category_entropy"))
        return values
