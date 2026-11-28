"""Matplotlib figures: 2D projections, class balance, regret comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the Agg backend must be set before this import
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

FIGURE_DPI = 150
PROJECTION_SEED = 42
TSNE_MAX_PERPLEXITY = 30.0


def plot_projections(X: pd.DataFrame, y: pd.Series, out_path: Path, title_prefix: str) -> None:
    """PCA and t-SNE projections of the meta-dataset, colored by meta-class."""
    scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    perplexity = min(TSNE_MAX_PERPLEXITY, max(2.0, (len(scaled) - 1) / 3.0))
    projections = {
        "PCA": PCA(n_components=2, random_state=PROJECTION_SEED).fit_transform(scaled),
        "t-SNE": TSNE(
            n_components=2, random_state=PROJECTION_SEED, perplexity=perplexity
        ).fit_transform(scaled),
    }
    classes = sorted(y.unique())
    figure, axes_pair = plt.subplots(1, 2, figsize=(13, 6))
    for axes, (name, coordinates) in zip(axes_pair, projections.items(), strict=True):
        for class_index, class_name in enumerate(classes):
            mask = (y == class_name).to_numpy()
            axes.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=18,
                alpha=0.75,
                label=class_name,
                color=plt.get_cmap("tab10")(class_index),
            )
        axes.set_title(f"{title_prefix}: {name}")
        axes.grid(alpha=0.3)
    axes_pair[0].legend(loc="best", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)


def plot_class_distribution(y: pd.Series, out_path: Path) -> None:
    """How often each portfolio algorithm wins (meta-class balance)."""
    counts = y.value_counts()
    figure, axes = plt.subplots(figsize=(8, 4.5))
    axes.bar(counts.index.astype(str), counts.to_numpy(), color="tab:blue", alpha=0.85)
    axes.set_ylabel("Datasets where the algorithm is best")
    axes.set_title("Meta-class distribution")
    axes.tick_params(axis="x", rotation=20)
    axes.grid(axis="y", alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)


def plot_regret_comparison(results: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Mean regret per meta-learner, one group of bars per extractor variant."""
    figure, axes = plt.subplots(figsize=(9, 5))
    variants = list(results)
    learners = list(results[variants[0]]["learner"])
    bar_width = 0.8 / len(variants)
    positions = np.arange(len(learners))
    for variant_index, variant in enumerate(variants):
        frame = results[variant].set_index("learner").loc[learners]
        axes.bar(
            positions + variant_index * bar_width,
            frame["regret_mean"],
            yerr=frame["regret_std"],
            width=bar_width,
            capsize=3,
            label=variant,
            alpha=0.85,
        )
    axes.set_xticks(positions + bar_width * (len(variants) - 1) / 2)
    axes.set_xticklabels(learners, rotation=15)
    axes.set_ylabel("Mean regret (balanced accuracy lost vs oracle)")
    axes.set_title("Meta-learners vs baselines")
    axes.legend()
    axes.grid(axis="y", alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)
