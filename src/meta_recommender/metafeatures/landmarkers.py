"""Landmarker meta-features (OPTIONAL extra, clearly marked in the report).

Cheap models' cross-validated accuracy on the dataset itself. They are strong
predictors for algorithm selection but cost actual model fits, so they are a
separate group that can be switched off in config.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.base import MetaFeature, MetaFeatureGroup
from meta_recommender.metafeatures.encoding import canonicalize

LANDMARK_SEED = 42
LANDMARK_FOLDS = 3


class LandmarkerMetaFeatures(MetaFeature):
    """3-fold CV accuracy of 1-NN, Gaussian naive Bayes and a decision stump."""

    group = MetaFeatureGroup.LANDMARKER

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """CV accuracy of three cheap reference models on the canonical encoding."""
        canonical = canonicalize(dataset)
        cv = StratifiedKFold(n_splits=LANDMARK_FOLDS, shuffle=True, random_state=LANDMARK_SEED)
        models = {
            "landmark_1nn": KNeighborsClassifier(n_neighbors=1),
            "landmark_naive_bayes": GaussianNB(),
            "landmark_stump": DecisionTreeClassifier(max_depth=1, random_state=LANDMARK_SEED),
        }
        values: dict[str, float] = {}
        for name, model in models.items():
            scores = cross_val_score(
                model, canonical.matrix, canonical.y, cv=cv, scoring="accuracy"
            )
            values[name] = float(np.mean(scores))
        return values
