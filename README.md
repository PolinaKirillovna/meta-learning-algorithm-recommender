# Meta-learning algorithm recommender

[![CI](https://github.com/PolinaKirillovna/meta-learning-algorithm-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/PolinaKirillovna/meta-learning-algorithm-recommender/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Which model should you try first on a new tabular dataset? This project evaluates six
classifiers on **362 OpenML datasets**, describes every dataset with hand-implemented
**meta-features** (basic, statistical, decision-tree structural — plus a PyMFE
comparison), and trains a **meta-learner** that recommends the best algorithm for an
unseen dataset in one second instead of a full model bake-off.

Подробный отчёт на русском: [docs/REPORT_RU.md](docs/REPORT_RU.md)

## Results

<!-- RESULTS_TABLE: own vs PyMFE (meta-accuracy, regret, extraction time) -->
*(filled by the pipeline)*

<!-- FIGURES: projection_own.png, meta_class_distribution.png, regret_comparison.png -->

## Try it

```bash
python -m meta_recommender.cli recommend my_data.csv --target label
# 1. hist_gradient_boosting  (suitability 0.47)
# 2. random_forest           (suitability 0.31)
# ...
```

## How to reproduce

```bash
conda env create -f environment.yml && conda activate meta-lab
make setup     # editable install + hooks
make data      # archive download + manifest of usable datasets
make run-all   # extract -> portfolio CV -> meta-learning -> figures (~2-3 h CPU)
make smoke     # tiny end-to-end variant in minutes
```

## Business takeaway

<!-- BUSINESS_TAKEAWAY -->

## Repository map

| Path | What lives here |
|---|---|
| `src/meta_recommender/datasets/` | ARFF/OpenML loading, cleaning, usability filter, parquet cache |
| `src/meta_recommender/metafeatures/` | hand-made meta-features + canonical encoding (permutation invariance) |
| `src/meta_recommender/portfolio/` | 6-algorithm portfolio, cached 5-fold CV evaluation |
| `src/meta_recommender/meta/` | meta-dataset builder, inf/NaN/outlier cleaner, meta-learners, regret |
| `src/meta_recommender/pymfe_adapter/` | PyMFE with the same interface and cleaning |
| `tests/test_invariance.py` | property-based permutation-invariance proof |
