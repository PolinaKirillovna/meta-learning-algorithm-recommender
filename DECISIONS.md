# Autonomous decisions log

Decisions taken without user input (user away), with alternatives and reasons.

## 2026-11-28 — Environment pins mirror the other labs
- **Decision**: conda env `meta-lab`, Python 3.11, `numpy==1.26.4`, `pandas==2.2.3`,
  `pyarrow==16.1.0`, `llvm-openmp` from conda-forge.
- **Why**: identical pins to Lab 3/Lab 1 avoid ABI surprises discovered there
  (pyarrow≥21 requires numpy 2; lightgbm needs libomp).

## 2026-11-28 — ARFF parsing with liac-arff
- **Decision**: `liac-arff` (pure Python) instead of `scipy.io.arff`.
- **Alternatives**: scipy.io.arff (fails on sparse/relational ARFF and some nominal
  attributes), custom parser (needless work).
- **Why**: handles the archive's nominal attributes and missing values cleanly;
  speed is irrelevant (one-off parse, cached to parquet).

## 2026-11-28 — Usability filter
- **Decision**: keep datasets with 100–5,000 rows, 1–100 features, 2–10 classes,
  pre-imputation missing ratio ≤ 0.5, and drop classes with < 10 instances
  (re-encoding labels afterwards).
- **Why**: assignment limits plus two practical rules: tiny classes break stratified
  5-fold CV (need ≥ folds instances); >50% missing makes imputation dominate the data.
  Dropped-class datasets stay usable — the meta-task is "which algorithm", not
  "reproduce the original task exactly".

## 2026-11-28 — Canonical encoding for model-based meta-features
- **Decision**: before fitting the decision tree / mutual information, (a) frequency-encode
  categoricals, (b) re-order columns by content statistics, (c) re-order rows
  lexicographically by (features, target).
- **Alternatives**: one-hot encoding (column count depends on category labels — breaks
  relabel invariance of tree stats), label encoding (depends on label alphabet).
- **Why**: the assignment requires meta-features invariant to row/column permutation and
  category relabeling. sklearn trees break ties by column position and mutual_info_classif
  is noise-seeded, so invariance must be engineered at the input: frequency encoding is
  relabel-invariant, canonical ordering removes permutation dependence. Verified by a
  hypothesis property test (25 random permutations) plus a 20-permutation fixed test.

## 2026-11-28 — Balanced accuracy as the portfolio metric
- **Decision**: 5-fold stratified CV, balanced accuracy.
- **Alternatives**: accuracy (rewards majority class on imbalanced sets), macro-F1
  (similar but less interpretable per class).
- **Why**: class balance varies across 300+ datasets; balanced accuracy equalises
  per-class recall and is comparable between datasets.

## 2026-11-28 — Soft timeout instead of hard process kill
- **Decision**: time the first CV fold; if it exceeds `first_fold_timeout_s` (30 s),
  skip the remaining folds and record NaN for the pair.
- **Alternatives**: func_timeout / signal-based kill (unreliable inside joblib workers),
  multiprocessing with terminate (heavy).
- **Why**: with ≤5,000-row datasets a single slow fold reliably predicts a slow pair;
  the mechanism is simple, portable and logged. NaN pairs exclude the dataset from the
  meta-dataset (a recommendation needs the full score row).

## 2026-11-28 — Meta-evaluation protocol
- **Decision**: repeated stratified 5-fold CV (5 repeats) at the meta level; metrics:
  meta-accuracy and regret (oracle score − recommended score); `single_best` baseline
  picks the algorithm with the best mean score over the TRAINING folds only.
- **Why**: ~300 meta-examples are few, repetition stabilises estimates;
  computing single-best on the training part avoids test leakage in the baseline itself.

## 2026-11-28 — PyMFE output cleaning
- **Decision**: one reusable `MetaDatasetCleaner` (inf→NaN, drop >30%-NaN features,
  median imputation, 1%/99% clipping, drop near-constant) applied to BOTH extractors.
- **Why**: PyMFE is known to emit inf/NaN/outliers (instructor checks this); using the
  same cleaner for the own extractor keeps the comparison fair.

## 2026-11-28 — Dataset families and the grouped (leakage-free) headline protocol
- **Decision**: every dataset gets a `family` id (normalized base name: all `fri_c*` →
  `friedman`, versions of one dataset → one family; 204 families over 362 datasets,
  largest = friedman with 62). The headline meta-level protocol is repeated
  `StratifiedGroupKFold` with families as groups; the plain stratified protocol is
  kept as a secondary, knowingly optimistic reference. A paired one-sided Wilcoxon
  over shared folds tests every meta-learner against both baselines.
- **Alternatives**: deduplicate the archive (loses data), or keep ungrouped CV only.
- **Why**: near-duplicate datasets in train and test folds leak: the meta-learner
  recognises siblings instead of generalising. Grouping reports the honest number
  without discarding datasets.

## 2026-11-28 — Original OpenML names in the manifest
- **Decision**: `openml_name` is read from each ARFF `@relation` header (the archive's
  file names strip punctuation); the sanitized archive name stays as `name`.
- **Why**: the review requires the original names when the archive provides them.

## 2026-11-28 — PyMFE invariance audited empirically, non-invariance reported
- **Decision**: `invariance-audit` CLI runs own, stabilized-PyMFE and raw-order PyMFE
  extractors over 20 random row/column permutations and category relabelings of two
  archive datasets, and writes per-feature verdicts (`results/invariance_audit.csv`).
- **Why**: the assignment's invariance check must cover PyMFE too, and the honest
  result (raw PyMFE landmarking/model-based features are order-sensitive; stabilization
  fixes most groups) belongs in the report, not hidden.

## 2026-11-29 — Canonical column order made robust to float summation noise
- **Decision**: the audit caught 17 own tree/MI features drifting on the `fri_c*`
  family: standardized columns have means tied up to ~1e-17, and float summation noise
  (which depends on the incoming row order) decided their canonical order. Column sort
  keys are now rounded to the shared 1e-12 precision and ties fall through to the exact,
  row-order-independent sorted-value tuple; all pipeline artifacts were regenerated.
- **Alternatives**: leave the drift documented as a limitation (rejected — the
  stabilization claim is central to step 3), or hash column contents (opaque).
- **Why**: makes "stabilization guarantees invariance" actually true on real data;
  the audit now passes for the own extractor on both audited datasets.
