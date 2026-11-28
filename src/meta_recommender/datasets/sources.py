"""Dataset sources: the course ARFF archive and the OpenML API."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import arff
import numpy as np
import openml
import pandas as pd

from meta_recommender.config import DataConfig
from meta_recommender.datasets.cleaning import CleaningPipeline
from meta_recommender.datasets.dataset import Dataset, SourceKind
from meta_recommender.errors import DatasetLoadError, DatasetUnusableError

logger = logging.getLogger(__name__)


class DatasetSource(Protocol):
    """Anything that can yield cleaned datasets."""

    def iter_datasets(self) -> Iterator[Dataset]:
        """Yield cleaned, usable datasets one by one."""
        ...


def parse_arff_file(path: Path) -> tuple[pd.DataFrame, str]:
    """Parse an ARFF file into a frame; returns (frame, target_column).

    The course archive stores the target as the attribute named in data.csv;
    in practice it is always the last attribute, which we verify against the
    manifest where possible.
    """
    try:
        with path.open(encoding="utf-8") as handle:
            raw = arff.load(handle)
    except (arff.ArffException, UnicodeDecodeError, OSError) as error:
        raise DatasetLoadError(f"{path.name}: {error}") from error
    columns = [attribute[0] for attribute in raw["attributes"]]
    frame = pd.DataFrame(raw["data"], columns=columns)
    # liac-arff gives None for missing values; make them proper NaN.
    frame = frame.where(frame.notna(), np.nan)
    for column, attribute_type in zip(columns, (a[1] for a in raw["attributes"]), strict=True):
        if isinstance(attribute_type, list):
            frame[column] = frame[column].astype("object")
        else:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame, columns[-1]


class ArchiveSource:
    """The course OpenML.zip archive: data.csv manifest + data/<id>.arff files."""

    def __init__(self, config: DataConfig) -> None:
        """Remember the archive location and the cleaning pipeline."""
        self.config = config
        self.pipeline = CleaningPipeline(config)

    def iter_datasets(self) -> Iterator[Dataset]:
        """Yield usable datasets from the archive, skipping broken/oversized ones."""
        manifest = pd.read_csv(self.config.archive_dir / "data.csv")
        for row in manifest.itertuples(index=False):
            dataset_id = int(row.id)
            arff_path = self.config.archive_dir / "data" / f"{dataset_id}.arff"
            if not arff_path.exists():
                continue
            try:
                frame, last_column = parse_arff_file(arff_path)
                target = str(row.target) if str(row.target) in frame.columns else last_column
                yield self.pipeline.clean(
                    dataset_id, str(row.name), frame, target, SourceKind.ARCHIVE
                )
            except (DatasetLoadError, DatasetUnusableError) as error:
                logger.debug("Skipping %s: %s", dataset_id, error)


class OpenMLAPISource:
    """Top-up source: small classification datasets from the OpenML API."""

    def __init__(self, config: DataConfig, exclude_ids: set[int], limit: int) -> None:
        """Remember the filter, ids already covered and how many more we need."""
        self.config = config
        self.exclude_ids = exclude_ids
        self.limit = limit
        self.pipeline = CleaningPipeline(config)

    def iter_datasets(self) -> Iterator[Dataset]:
        """Yield usable datasets from OpenML until the limit is reached."""
        listing = openml.datasets.list_datasets(output_format="dataframe")
        candidates = listing[
            (listing["NumberOfInstances"].between(self.config.min_rows, self.config.max_rows))
            & (listing["NumberOfFeatures"] <= self.config.max_features)
            & (listing["NumberOfClasses"].between(2, self.config.max_classes))
        ]
        produced = 0
        for dataset_id in candidates["did"].astype(int):
            if produced >= self.limit:
                return
            if dataset_id in self.exclude_ids:
                continue
            try:
                dataset = openml.datasets.get_dataset(
                    dataset_id, download_data=True, download_qualities=False
                )
                target = dataset.default_target_attribute
                if target is None or "," in target:
                    continue
                frame, unused_y, unused_mask, unused_names = dataset.get_data(
                    dataset_format="dataframe"
                )
                if not isinstance(frame, pd.DataFrame) or target not in frame.columns:
                    continue
                cleaned = self.pipeline.clean(
                    dataset_id, dataset.name, frame, target, SourceKind.OPENML_API
                )
            except (DatasetLoadError, DatasetUnusableError) as error:
                logger.debug("Skipping OpenML %s: %s", dataset_id, error)
            except Exception as error:
                logger.debug("OpenML %s failed: %s", dataset_id, error)
            else:
                produced += 1
                yield cleaned
