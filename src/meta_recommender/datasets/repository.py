"""Collect usable datasets, cache them to parquet and keep the manifest."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from meta_recommender.arrays import LabelArray
from meta_recommender.config import DataConfig
from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.datasets.families import family_of, read_relation_name
from meta_recommender.datasets.sources import ArchiveSource, OpenMLAPISource

logger = logging.getLogger(__name__)

TARGET_COLUMN = "__target__"
META_SUFFIX = ".meta.json"


class DatasetRepository:
    """Build and serve the collection of cleaned datasets.

    The first build iterates the archive (and tops up from the OpenML API when
    short of ``min_datasets``), writing one parquet + metadata JSON per dataset
    into ``data/interim`` and a committed manifest CSV.
    """

    def __init__(self, config: DataConfig) -> None:
        """Remember paths and limits."""
        self.config = config

    def build(self) -> pd.DataFrame:
        """Collect datasets from all sources; returns the manifest frame."""
        self.config.interim_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        seen_ids: set[int] = set()
        for dataset in ArchiveSource(self.config).iter_datasets():
            self.store(dataset)
            seen_ids.add(dataset.dataset_id)
            rows.append(self.manifest_row(dataset))
            if self.config.max_datasets and len(rows) >= self.config.max_datasets:
                break
        shortfall = self.config.min_datasets - len(rows)
        if shortfall > 0 and not self.config.max_datasets:
            logger.info(
                "Archive gave %d usable datasets; topping up %d via API", len(rows), shortfall
            )
            api_source = OpenMLAPISource(self.config, exclude_ids=seen_ids, limit=shortfall)
            for dataset in api_source.iter_datasets():
                self.store(dataset)
                rows.append(self.manifest_row(dataset))
        manifest = pd.DataFrame(rows)
        self.config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(self.config.manifest_path, index=False)
        logger.info("Manifest written: %d datasets", len(manifest))
        return manifest

    def manifest_row(self, dataset: Dataset) -> dict[str, object]:
        """One manifest line for a dataset.

        ``openml_name`` is the original OpenML name read from the ARFF
        ``@relation`` header (the archive's own manifest strips punctuation);
        ``family`` groups near-duplicate datasets for leakage-free evaluation.
        """
        openml_name = dataset.name
        if dataset.source is SourceKind.ARCHIVE:
            arff_path = self.config.archive_dir / "data" / f"{dataset.dataset_id}.arff"
            openml_name = read_relation_name(arff_path) or dataset.name
        return {
            "id": dataset.dataset_id,
            "name": dataset.name,
            "openml_name": openml_name,
            "family": family_of(dataset.name),
            "n_rows": dataset.n_rows,
            "n_features": dataset.n_features,
            "n_classes": dataset.n_classes,
            "source": dataset.source.value,
        }

    def cache_path(self, dataset_id: int) -> Path:
        """Parquet cache location for one dataset."""
        return self.config.interim_dir / f"{dataset_id}.parquet"

    def store(self, dataset: Dataset) -> None:
        """Write the cleaned dataset and its metadata to the interim cache."""
        frame = dataset.X.copy()
        for column in frame.columns[dataset.categorical_mask]:
            frame[column] = frame[column].astype(str)
        frame[TARGET_COLUMN] = dataset.y
        frame.to_parquet(self.cache_path(dataset.dataset_id))
        metadata = {
            "dataset_id": dataset.dataset_id,
            "name": dataset.name,
            "source": dataset.source.value,
            "missing_ratio": dataset.missing_ratio,
            "categorical_mask": dataset.categorical_mask.tolist(),
        }
        meta_path = self.cache_path(dataset.dataset_id).with_suffix(META_SUFFIX)
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    def load(self, dataset_id: int) -> Dataset:
        """Load one cleaned dataset from the interim cache."""
        frame = pd.read_parquet(self.cache_path(dataset_id))
        metadata = json.loads(
            self.cache_path(dataset_id).with_suffix(META_SUFFIX).read_text(encoding="utf-8")
        )
        y: LabelArray = frame[TARGET_COLUMN].to_numpy(dtype=np.int_)
        X = frame.drop(columns=[TARGET_COLUMN])
        return Dataset(
            dataset_id=metadata["dataset_id"],
            name=metadata["name"],
            X=X,
            y=y,
            categorical_mask=np.asarray(metadata["categorical_mask"], dtype=np.bool_),
            source=SourceKind(metadata["source"]),
            missing_ratio=float(metadata["missing_ratio"]),
        )

    def load_all(self) -> list[Dataset]:
        """Load every dataset listed in the manifest."""
        manifest = pd.read_csv(self.config.manifest_path)
        return [self.load(int(dataset_id)) for dataset_id in manifest["id"]]
