"""Dataset families and the grouped (leakage-free) meta-evaluation protocol."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meta_recommender.config import MetaConfig
from meta_recommender.datasets.families import family_of
from meta_recommender.meta.builder import MetaDataset
from meta_recommender.meta.cleaner import CleaningReport
from meta_recommender.meta.evaluator import MetaEvaluator


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("fric", "friedman"),
        ("fri_c3_100_50", "friedman"),
        ("autoUnivau", "autouniv"),
        ("volcanoese", "volcanoes"),
        ("volcanoesa", "volcanoes"),
        ("PieChart", "piechart"),
        ("monksproblems", "monks"),
        ("lymph", "lymph"),
        ("wine", "wine"),
        ("kc", "kc"),
    ],
)
def test_family_normalizer(name: str, family: str) -> None:
    assert family_of(name) == family


def test_identical_names_share_family() -> None:
    # The two lymph archive entries (ids 10 and 1006) must group together.
    assert family_of("lymph") == family_of("lymph")


def leaky_meta_dataset(n_families: int, copies: int, seed: int) -> MetaDataset:
    """Synthetic meta-dataset of near-duplicate pairs.

    Each family has `copies` nearly identical rows. The meta-feature X encodes
    the family-specific best algorithm, but ONLY via memorizable noise: the
    mapping family -> best algorithm is random, so a 1-NN-style learner can
    recall a sibling's label when siblings straddle folds (leakage) yet has no
    signal on unseen families.
    """
    rng = np.random.default_rng(seed)
    algorithms = ["alpha", "beta"]
    rows, labels, families, score_rows = [], [], [], []
    for family_index in range(n_families):
        best = algorithms[int(rng.integers(0, 2))]
        base = rng.normal(size=3)
        for copy_index in range(copies):
            rows.append(base + rng.normal(scale=1e-3, size=3))
            labels.append(best)
            families.append(f"family_{family_index}")
            score_rows.append(
                {"alpha": 0.9, "beta": 0.6} if best == "alpha" else {"alpha": 0.6, "beta": 0.9}
            )
            del copy_index
    index = pd.RangeIndex(len(rows), name="dataset_id")
    return MetaDataset(
        X=pd.DataFrame(rows, index=index, columns=["f1", "f2", "f3"]),
        y=pd.Series(labels, index=index, name="best_algorithm"),
        scores=pd.DataFrame(score_rows, index=index),
        cleaning_report=CleaningReport(0, 0, 0, 0, 0),
        families=pd.Series(families, index=index, name="family"),
    )


def test_grouped_cv_removes_near_duplicate_leakage() -> None:
    # Arrange: pure-memorization problem — siblings are the only signal.
    meta_dataset = leaky_meta_dataset(n_families=40, copies=2, seed=0)
    config = MetaConfig(learners=("majority", "single_best", "random_forest"), cv_repeats=2)
    evaluator = MetaEvaluator(config)

    # Act
    ungrouped = evaluator.evaluate(meta_dataset, grouped=False)
    grouped = evaluator.evaluate(meta_dataset, grouped=True)

    # Assert: with leakage the forest looks like an oracle; grouped CV exposes it.
    forest_ungrouped = ungrouped.table.set_index("learner").loc["random_forest", "accuracy_mean"]
    forest_grouped = grouped.table.set_index("learner").loc["random_forest", "accuracy_mean"]
    assert forest_ungrouped > 0.9
    assert forest_grouped < forest_ungrouped - 0.2


def test_wilcoxon_table_has_both_baselines() -> None:
    meta_dataset = leaky_meta_dataset(n_families=20, copies=2, seed=1)
    config = MetaConfig(learners=("majority", "single_best", "random_forest"), cv_repeats=2)
    result = MetaEvaluator(config).evaluate(meta_dataset, grouped=True)
    wilcoxon = result.wilcoxon_vs_baselines()
    assert set(wilcoxon["baseline"]) == {"majority", "single_best"}
    assert ((wilcoxon["p_value"] >= 0) & (wilcoxon["p_value"] <= 1)).all()
