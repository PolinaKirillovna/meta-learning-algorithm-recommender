# Lab 2 — Meta-features and algorithm selection

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Course archive + OpenML API, ≥300 datasets, manifest | `scripts/download_data.py`, `src/meta_recommender/datasets/`, `data/manifest.csv` | Done — 362 usable datasets, all from the archive |
| 2 | Own meta-features: basic, statistical, structural (+optional landmarkers) | `src/meta_recommender/metafeatures/` | Done |
| 3 | Permutation-invariance check (rows, columns, category labels) | `tests/test_invariance.py` (hypothesis + 20 fixed permutations), §3 | Done |
| 4 | ≥3 algorithms + validation protocol | `src/meta_recommender/portfolio/` (6 algorithms, 5-fold stratified CV, balanced accuracy) | Done |
| 5 | Meta-dataset: meta-features → best algorithm, full score matrix kept | `src/meta_recommender/meta/builder.py` | Pending run |
| 6 | 2D projections (PCA, t-SNE) colored by meta-class | `src/meta_recommender/visualization/` | Pending run |
| 7 | Meta-learners incl. naive + single-best baselines, accuracy and loss-vs-oracle | `src/meta_recommender/meta/evaluator.py` | Pending run |
| 8 | Meta-features of the meta-dataset itself | `cli.py meta-meta` | Pending run |
| 9 | Repeat with PyMFE, explicit inf/NaN/outlier handling | `src/meta_recommender/pymfe_adapter/`, `meta/cleaner.py` | Pending run |
| — | Russian report | `docs/REPORT_RU.md` | Pending results |

## 1. Data

Sources: the course `OpenML.zip` archive (744 ARFF files + manifest) and, if needed,
an OpenML API top-up with the same size filter. Usability filter: 100–5,000 rows,
≤100 features, 2–10 classes, pre-imputation missing ratio ≤0.5, classes with <10
instances dropped (stratified 5-fold CV needs them). Cleaning: median/mode imputation,
label-encoded target; the pre-imputation missing ratio is preserved as a meta-feature.
Manifest: `data/manifest.csv` (id, name, n_rows, n_features, n_classes, source).

**Result: 362 usable datasets, all from the archive — no API top-up was needed.**

## 2. Own meta-features

- **Basic**: n_objects, n_features, n_classes (+logs), categorical share,
  dimensionality ratio, missing ratio.
- **Statistical**: per-numeric-column mean/std/skewness/kurtosis re-aggregated over
  columns (min/max/mean/std); class entropy (bits) and normalised class entropy;
  mean |Pearson| correlation between numeric features; mutual information between
  every feature and the target aggregated order-free; category entropy aggregates.
- **Structural** (from a seeded default decision tree on the canonical encoding):
  depth, node/leaf counts, leaf-depth stats, nodes-per-level stats, entropy of
  leaves-per-class, feature-usage share and stats, objects-per-leaf stats.
- **Landmarkers** (optional extra, clearly marked): 3-fold CV accuracy of 1-NN,
  Gaussian naive Bayes and a decision stump.

## 3. Invariance check (assignment step 3)

Model-based meta-features are computed on a *canonical encoding*: categoricals are
frequency-encoded (relabel-invariant), columns re-ordered by content statistics and
rows re-ordered lexicographically — so the tree and mutual information see exactly the
same matrix no matter how the input was permuted. The property test
(`tests/test_invariance.py`) draws random row/column permutations and category
relabelings with `hypothesis` (25 examples) plus 20 fixed-seed permutations and asserts
the full meta-vector is unchanged (rtol 1e-7). **Both tests pass.**

*(Sections 4–9 are filled with real numbers after the full run.)*
