"""Project-specific exception hierarchy."""

from __future__ import annotations


class MetaRecommenderError(Exception):
    """Base class for all errors raised by this package."""


class DatasetLoadError(MetaRecommenderError):
    """An ARFF/CSV file could not be parsed into a usable dataset."""


class DatasetUnusableError(MetaRecommenderError):
    """A dataset fails the usability filter (size, classes, missing ratio)."""


class ExtractionError(MetaRecommenderError):
    """A meta-feature extractor failed on a dataset."""


class PortfolioError(MetaRecommenderError):
    """Portfolio evaluation produced no usable scores."""


class RecommendationError(MetaRecommenderError):
    """The recommend CLI could not produce a ranking."""
