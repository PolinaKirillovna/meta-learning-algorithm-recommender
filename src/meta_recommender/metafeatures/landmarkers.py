"""Landmarker meta-features (OPTIONAL extra, clearly marked in the report).

Cheap models' cross-validated accuracy on the dataset itself. They are strong
predictors for algorithm selection but cost actual model fits, so they are a
separate group that can be switched off in config.
"""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.base import MetaFeature, MetaFeatureGroup
from meta_recommender.metafeatures.encoding import canonicalize

LANDMARK_SEED = 42
LANDMARK_FOLDS = 3
STUMP_DEPTH = 1
TREE_DEPTH = 3


class LandmarkerMetaFeatures(MetaFeature):
    """3-fold CV accuracy of five cheap reference learners (lecture 2 landmarkers).

    1-NN, Gaussian naive Bayes, a decision stump, a depth-3 decision tree and
    LDA — each a different inductive bias, so their relative accuracies describe
    the dataset (e.g. LDA ≫ stump means a near-linear boundary). Computed on the
    canonical (row/column/category-sorted) encoding, so the scores are invariant
    to permutations exactly like the formula-based meta-features.
    """

    group = MetaFeatureGroup.LANDMARKER

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """CV accuracy of the five cheap reference models on the canonical encoding."""
        canonical = canonicalize(dataset)
        cv = StratifiedKFold(n_splits=LANDMARK_FOLDS, shuffle=True, random_state=LANDMARK_SEED)
        models = {
            "landmark_1nn": KNeighborsClassifier(n_neighbors=1),
            "landmark_naive_bayes": GaussianNB(),
            "landmark_stump": DecisionTreeClassifier(
                max_depth=STUMP_DEPTH, random_state=LANDMARK_SEED
            ),
            "landmark_tree_depth3": DecisionTreeClassifier(
                max_depth=TREE_DEPTH, random_state=LANDMARK_SEED
            ),
            "landmark_lda": LinearDiscriminantAnalysis(),
        }
        values: dict[str, float] = {}
        for name, model in models.items():
            scores = cross_val_score(
                model, canonical.matrix, canonical.y, cv=cv, scoring="accuracy"
            )
            values[name] = float(np.mean(scores))
        return values
