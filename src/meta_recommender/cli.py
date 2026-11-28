"""Command-line entry points for every stage of the lab."""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import typer

from meta_recommender.config import ExperimentConfig, set_global_seed
from meta_recommender.datasets.cleaning import CleaningPipeline
from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.datasets.repository import DatasetRepository
from meta_recommender.errors import RecommendationError
from meta_recommender.meta.builder import MetaDataset, MetaDatasetBuilder
from meta_recommender.meta.cleaner import MetaDatasetCleaner
from meta_recommender.meta.evaluator import MetaEvaluator, build_meta_learner
from meta_recommender.metafeatures.extractor import default_extractor
from meta_recommender.portfolio.evaluator import PortfolioEvaluator
from meta_recommender.pymfe_adapter.extractor import PyMFEExtractor
from meta_recommender.visualization.plots import (
    plot_class_distribution,
    plot_projections,
    plot_regret_comparison,
)

app = typer.Typer(add_completion=False, help="Meta-learning algorithm recommender")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_OPTION = typer.Option("configs/experiment.yaml", "--config", "-c")
MIN_CLASS_MEMBERS_FOR_META_META = 2


class ExtractorKind(StrEnum):
    """Which meta-feature extractor to run."""

    OWN = "own"
    PYMFE = "pymfe"


def load_config(config: str) -> ExperimentConfig:
    """Load the YAML config and seed the process."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    return experiment_config


def features_path(experiment_config: ExperimentConfig, kind: ExtractorKind) -> Path:
    """Where the raw meta-feature matrix of one extractor variant is stored."""
    return experiment_config.results_dir / f"metafeatures_{kind.value}.csv"


def build_meta_dataset(experiment_config: ExperimentConfig, kind: ExtractorKind) -> MetaDataset:
    """Assemble the meta-dataset for one extractor variant from saved artifacts."""
    meta_features = pd.read_csv(features_path(experiment_config, kind), index_col="dataset_id")
    scores = pd.read_parquet(experiment_config.results_dir / "scores.parquet")
    cleaner = MetaDatasetCleaner(
        nan_feature_threshold=experiment_config.meta.nan_feature_threshold,
        clip_quantile=experiment_config.meta.clip_quantile,
    )
    return MetaDatasetBuilder(cleaner).build(meta_features, scores)


@app.command()
def download_data(config: str = CONFIG_OPTION) -> None:
    """Collect usable datasets (archive + API top-up) and write the manifest."""
    experiment_config = load_config(config)
    manifest = DatasetRepository(experiment_config.data).build()
    typer.echo(
        f"usable={len(manifest)} "
        f"archive={(manifest['source'] == 'archive').sum()} "
        f"api={(manifest['source'] == 'openml_api').sum()}"
    )


@app.command()
def extract(kind: ExtractorKind, config: str = CONFIG_OPTION) -> None:
    """Extract meta-features (own or PyMFE) for every manifest dataset."""
    experiment_config = load_config(config)
    datasets = DatasetRepository(experiment_config.data).load_all()
    extractor = default_extractor() if kind is ExtractorKind.OWN else PyMFEExtractor()
    matrix, timings = extractor.extract_many(datasets)
    experiment_config.results_dir.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(features_path(experiment_config, kind))
    timings.to_csv(experiment_config.results_dir / f"extraction_time_{kind.value}.csv")
    typer.echo(
        f"{kind.value}: {matrix.shape[0]} datasets x {matrix.shape[1]} meta-features, "
        f"median {timings.median():.2f}s per dataset"
    )


@app.command()
def evaluate_portfolio(config: str = CONFIG_OPTION) -> None:
    """CV-evaluate every portfolio algorithm on every dataset (cached)."""
    experiment_config = load_config(config)
    datasets = DatasetRepository(experiment_config.data).load_all()
    evaluator = PortfolioEvaluator(
        experiment_config.portfolio, experiment_config.results_dir / "scores.parquet"
    )
    scores = evaluator.evaluate_all(datasets)
    complete = scores.pivot(index="dataset_id", columns="algorithm", values="score").dropna()
    typer.echo(f"scored pairs={len(scores)}, datasets with full rows={len(complete)}")


@app.command()
def train_meta(kind: ExtractorKind = ExtractorKind.OWN, config: str = CONFIG_OPTION) -> None:
    """Meta-level CV evaluation of all meta-learners vs baselines."""
    experiment_config = load_config(config)
    meta_dataset = build_meta_dataset(experiment_config, kind)
    results = MetaEvaluator(experiment_config.meta).evaluate(meta_dataset)
    out_path = experiment_config.results_dir / f"meta_results_{kind.value}.csv"
    results.to_csv(out_path, index=False)

    # Fit the final recommender on ALL data (deployment model for `recommend`).
    model = build_meta_learner("random_forest", experiment_config.meta.seed)
    if model is None:
        raise RecommendationError("random_forest meta-learner must be instantiable")
    model.fit(meta_dataset.X.to_numpy(dtype=np.float64), meta_dataset.y.to_numpy())
    joblib.dump(
        {"model": model, "columns": list(meta_dataset.X.columns)},
        experiment_config.results_dir / f"meta_model_{kind.value}.joblib",
    )
    typer.echo(results.to_string(index=False))


@app.command()
def visualize(kind: ExtractorKind = ExtractorKind.OWN, config: str = CONFIG_OPTION) -> None:
    """Projections, class distribution and regret comparison figures."""
    experiment_config = load_config(config)
    meta_dataset = build_meta_dataset(experiment_config, kind)
    figures = experiment_config.figures_dir
    plot_projections(
        meta_dataset.X, meta_dataset.y, figures / f"projection_{kind.value}.png", kind.value
    )
    plot_class_distribution(meta_dataset.y, figures / "meta_class_distribution.png")
    comparison: dict[str, pd.DataFrame] = {}
    for variant in ExtractorKind:
        path = experiment_config.results_dir / f"meta_results_{variant.value}.csv"
        if path.exists():
            comparison[variant.value] = pd.read_csv(path)
    if comparison:
        plot_regret_comparison(comparison, figures / "regret_comparison.png")
    typer.echo(f"figures written to {figures}")


@app.command()
def meta_meta(config: str = CONFIG_OPTION) -> None:
    """Assignment step 8: extract meta-features FROM the meta-dataset itself."""
    experiment_config = load_config(config)
    meta_dataset = build_meta_dataset(experiment_config, ExtractorKind.OWN)
    classes, counts = np.unique(meta_dataset.y.to_numpy(), return_counts=True)
    keep = {
        str(class_name)
        for class_name, count in zip(classes, counts, strict=True)
        if count >= MIN_CLASS_MEMBERS_FOR_META_META
    }
    mask = meta_dataset.y.astype(str).isin(keep).to_numpy()
    as_dataset = Dataset(
        dataset_id=0,
        name="meta-dataset",
        X=meta_dataset.X.loc[mask].reset_index(drop=True),
        y=pd.factorize(meta_dataset.y.loc[mask], sort=True)[0].astype(np.int_),
        categorical_mask=np.zeros(meta_dataset.X.shape[1], dtype=np.bool_),
        source=SourceKind.ARCHIVE,
        missing_ratio=0.0,
    )
    vector = default_extractor(include_landmarkers=False).extract(as_dataset)
    out_path = experiment_config.results_dir / "meta_meta_features.csv"
    vector.to_csv(out_path, header=["value"])
    typer.echo(vector.to_string())


@app.command()
def recommend(
    data_path: str,
    target: str = typer.Option(..., "--target"),
    kind: ExtractorKind = ExtractorKind.OWN,
    config: str = CONFIG_OPTION,
) -> None:
    """Rank portfolio algorithms for a new CSV dataset."""
    experiment_config = load_config(config)
    frame = pd.read_csv(data_path)
    dataset = CleaningPipeline(experiment_config.data).clean(
        dataset_id=0,
        name=Path(data_path).stem,
        frame=frame,
        target_column=target,
        source=SourceKind.ARCHIVE,
    )
    vector = default_extractor().extract(dataset)
    model_path = experiment_config.results_dir / f"meta_model_{kind.value}.joblib"
    if not model_path.exists():
        raise RecommendationError(f"No trained meta-model at {model_path}; run train-meta first")
    payload = joblib.load(model_path)
    model, columns = payload["model"], payload["columns"]
    features = vector.reindex(columns).fillna(vector.median()).to_numpy(dtype=np.float64)
    probabilities = model.predict_proba(features.reshape(1, -1))[0]
    ranking = sorted(zip(model.classes_, probabilities, strict=True), key=lambda pair: -pair[1])
    typer.echo(f"Recommended order for {Path(data_path).name}:")
    for rank, (algorithm, probability) in enumerate(ranking, start=1):
        typer.echo(f"  {rank}. {algorithm}  (suitability {probability:.2f})")


@app.command()
def run_all(config: str = CONFIG_OPTION) -> None:
    """Full pipeline: data -> extract both -> portfolio -> meta -> figures."""
    download_data(config)
    extract(ExtractorKind.OWN, config)
    evaluate_portfolio(config)
    train_meta(ExtractorKind.OWN, config)
    extract(ExtractorKind.PYMFE, config)
    train_meta(ExtractorKind.PYMFE, config)
    visualize(ExtractorKind.OWN, config)
    meta_meta(config)
    typer.echo("run-all finished")


def export_summary(experiment_config: ExperimentConfig) -> dict[str, object]:
    """Comparison numbers for the report (own vs PyMFE)."""
    summary: dict[str, object] = {}
    for kind in ExtractorKind:
        results_path = experiment_config.results_dir / f"meta_results_{kind.value}.csv"
        timing_path = experiment_config.results_dir / f"extraction_time_{kind.value}.csv"
        if results_path.exists():
            summary[kind.value] = {
                "meta_results": pd.read_csv(results_path).to_dict("records"),
                "median_extraction_s": (
                    float(pd.read_csv(timing_path, index_col=0).iloc[:, 0].median())
                    if timing_path.exists()
                    else None
                ),
            }
    return summary


@app.command()
def summary(config: str = CONFIG_OPTION) -> None:
    """Print the own-vs-PyMFE comparison as JSON (used to fill the reports)."""
    experiment_config = load_config(config)
    typer.echo(json.dumps(export_summary(experiment_config), indent=2))


if __name__ == "__main__":
    app()
