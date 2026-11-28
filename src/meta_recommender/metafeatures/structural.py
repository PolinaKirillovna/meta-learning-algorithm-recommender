"""Structural meta-features derived from a fitted decision tree."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from meta_recommender.datasets.dataset import Dataset
from meta_recommender.metafeatures.base import (
    MetaFeature,
    MetaFeatureGroup,
    aggregate,
    entropy_bits,
)
from meta_recommender.metafeatures.encoding import canonicalize

TREE_SEED = 42
LEAF_MARKER = -1


class StructuralMetaFeatures(MetaFeature):
    """Shape statistics of a default decision tree fitted on the dataset.

    The tree is fitted on the canonical encoding (see ``encoding.py``), which
    makes the resulting structure invariant to row/column permutations and
    category relabeling.
    """

    group = MetaFeatureGroup.STRUCTURAL

    def compute(self, dataset: Dataset) -> dict[str, float]:
        """Depth, node/leaf counts, per-level and per-leaf statistics."""
        canonical = canonicalize(dataset)
        tree_model = DecisionTreeClassifier(random_state=TREE_SEED)
        tree_model.fit(canonical.matrix, canonical.y)
        tree = tree_model.tree_

        node_depths, is_leaf = self.node_depths(
            tree.children_left, tree.children_right, tree.node_count
        )
        leaf_depths = node_depths[is_leaf]
        n_nodes = int(tree.node_count)
        n_leaves = int(is_leaf.sum())
        depth = int(node_depths.max())

        unused_levels, nodes_per_level = np.unique(node_depths, return_counts=True)

        leaf_classes = np.argmax(tree.value[is_leaf][:, 0, :], axis=1)
        unused_classes, leaves_per_class = np.unique(leaf_classes, return_counts=True)
        objects_per_leaf = tree.n_node_samples[is_leaf].astype(np.float64)

        used_features = tree.feature[tree.feature >= 0]
        n_features = max(dataset.n_features, 1)
        unused_ids, usage_counts = np.unique(used_features, return_counts=True)

        values: dict[str, float] = {
            "tree_depth": float(depth),
            "tree_n_nodes": float(n_nodes),
            "tree_n_leaves": float(n_leaves),
            "tree_leaves_per_class_entropy": entropy_bits(leaves_per_class.astype(np.float64)),
            "tree_feature_usage_share": float(len(usage_counts) / n_features),
        }
        values.update(aggregate(leaf_depths.astype(np.float64), "tree_leaf_depth"))
        values.update(aggregate(nodes_per_level.astype(np.float64), "tree_nodes_per_level"))
        values.update(aggregate(np.sort(usage_counts.astype(np.float64)), "tree_feature_usage"))
        values.update(aggregate(np.sort(objects_per_leaf), "tree_objects_per_leaf"))
        return values

    def node_depths(
        self,
        children_left: np.ndarray,  # type: ignore[type-arg]
        children_right: np.ndarray,  # type: ignore[type-arg]
        node_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
        """Breadth-first depth of every node plus a leaf mask."""
        depths = np.zeros(node_count, dtype=np.int64)
        is_leaf = np.zeros(node_count, dtype=np.bool_)
        stack: list[tuple[int, int]] = [(0, 0)]
        while stack:
            node, depth = stack.pop()
            depths[node] = depth
            left, right = children_left[node], children_right[node]
            if left == LEAF_MARKER:
                is_leaf[node] = True
            else:
                stack.append((int(left), depth + 1))
                stack.append((int(right), depth + 1))
        return depths, is_leaf
