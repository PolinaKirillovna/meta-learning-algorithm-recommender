# Lab 2 — Meta-features and algorithm selection

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Course archive + OpenML API, ≥300 datasets, manifest | `scripts/download_data.py`, `src/meta_recommender/datasets/`, `data/manifest.csv` | Done — 362 usable datasets, all from the archive |
| 2 | Own meta-features: basic, statistical, structural (+optional landmarkers) | `src/meta_recommender/metafeatures/` | Done |
| 3 | Permutation-invariance check (rows, columns, category labels) | `tests/test_invariance.py` (hypothesis + 20 fixed permutations), §3 | Done |
| 4 | ≥3 algorithms + validation protocol | `src/meta_recommender/portfolio/` (6 algorithms, 5-fold stratified CV, balanced accuracy) | Done |
| 5 | Meta-dataset: meta-features → best algorithm, full score matrix kept | `src/meta_recommender/meta/builder.py` | Done — §4 |
| 6 | 2D projections (PCA, t-SNE) colored by meta-class | `src/meta_recommender/visualization/` | Done — §5 |
| 7 | Meta-learners incl. naive + single-best baselines, accuracy and loss-vs-oracle | `src/meta_recommender/meta/evaluator.py` | Done — §6 |
| 8 | Meta-features of the meta-dataset itself | `cli.py meta-meta` | Done — §7 |
| 9 | Repeat with PyMFE, explicit inf/NaN/outlier handling | `src/meta_recommender/pymfe_adapter/`, `meta/cleaner.py` | Done — §8 |
| — | Russian report | `docs/REPORT_RU.md` | Done |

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

## 4. Portfolio evaluation and the meta-dataset

Six algorithms (kNN, logistic regression, random forest, HistGradientBoosting,
Gaussian naive Bayes, SVM-RBF; scaled pipelines where the algorithm needs it) were
evaluated with stratified 5-fold CV **balanced accuracy** on all 362 datasets —
2,172 (dataset, algorithm) pairs, zero failures/timeouts. Balanced accuracy is used
because class balance varies wildly across the 362 datasets; it equalises per-class
recall and stays comparable across datasets. Mean score per algorithm:
HistGradientBoosting 0.703, RandomForest 0.702, SVM-RBF 0.661, kNN 0.651,
GaussianNB 0.651, LogisticRegression 0.649.

The meta-class is the argmax algorithm per dataset (ties — identical CV scores —
break alphabetically, deterministically). Distribution: hist_gradient_boosting 122,
random_forest 72, gaussian_nb 66, logistic_regression 42, svm_rbf 32, knn 28.
The largest class holds 34% of datasets — not heavily imbalanced, so the assignment's
contingency (globally changing the portfolio) was not needed; every algorithm wins
somewhere, which is exactly what makes the recommendation problem non-trivial.

## 5. Projections

PCA and t-SNE of the cleaned meta-feature matrix, coloured by meta-class
(`reports/figures/projection_own.png`, `projection_pymfe.png`): no crisp class
clusters — winners interleave across the meta-feature space, with mild local
structure (t-SNE pockets where gradient boosting or naive Bayes dominate). This
foreshadows the meta-accuracy ceiling (~0.43): similar-looking datasets genuinely
have different winners, partly because several algorithms often tie within CV noise.

## 6. Meta-level evaluation

Repeated stratified 5-fold CV at the meta level (so every dataset is a held-out
recommendation target several times). Metrics: meta-accuracy (did we name the exact
winner?) and **regret / loss-vs-oracle** (how much balanced accuracy the recommended
algorithm loses to the per-dataset best — the business metric: naming the second-best
algorithm that is 0.001 behind the winner is fine, and plain accuracy cannot see that).

| Meta-learner | Meta-accuracy (mean ± std) | Regret vs oracle (mean ± std) |
|---|---|---|
| Random forest (meta) | 0.425 ± 0.041 | 0.0215 ± 0.0039 |
| Logistic regression (meta) | 0.373 ± 0.054 | 0.0247 ± 0.0044 |
| Majority baseline | 0.337 ± 0.008 | 0.0270 ± 0.0038 |
| Single-best baseline | 0.326 ± 0.038 | 0.0278 ± 0.0038 |
| kNN (meta) | 0.339 ± 0.048 | 0.0300 ± 0.0041 |

**Quality bar met**: the random-forest meta-learner beats the naive majority baseline
*and* the always-single-best baseline on both metrics (regret 0.0215 vs 0.0270/0.0278
— about 20% of the baseline-to-oracle gap recovered). Negative/surprising results kept:
the kNN meta-learner is *worse* than the majority baseline on regret (0.0300) — raw
distances in a 56-dimensional heterogeneous meta-space are a poor similarity measure —
and the single-best baseline scores *below* majority on meta-accuracy because the
globally best algorithm (highest mean score) is decided on the training folds and is
not always the most frequent winner.

## 7. Meta-features of the meta-dataset (step 8)

Applying the own extractor to the meta-dataset itself (X = 362×56 cleaned
meta-features, y = meta-class) yields `results/meta_meta_features.csv`:
n_objects = 362, n_features = 56, n_classes = 6, class entropy 2.40 bits (normalised
0.93 — the six meta-classes are fairly balanced in entropy terms), dimensionality
ratio 0.15, decision-tree depth 16 with mean 3.1 objects per leaf — the meta-problem
looks like a small, noisy, hard tabular dataset, consistent with §5.

## 8. PyMFE repetition and explicit dirty-value handling

`PyMFEExtractor` (groups: general, statistical, info-theory, model-based, landmarking)
produced 111 features for the same 362 datasets. PyMFE output *does* contain dirty
values, handled explicitly by the shared `MetaDatasetCleaner` (inf→NaN, drop features
>30% NaN, median-impute the rest, drop constants, clip to the 1st/99th percentile):
**own matrix — 0 inf, 1,344 NaN cells, 4 features dropped for NaN share, 1 constant
dropped, 265 cells clipped; PyMFE matrix — 9 inf, 1,693 NaN cells, 3 features dropped,
2 constants dropped, 551 cells clipped.** The same cleaner is applied to both feature
sets, so the comparison is fair.

| Feature set | # features | Best meta-accuracy | Best regret | Median s/dataset | Total s |
|---|---|---|---|---|---|
| Own (hand-implemented) | 61 | 0.425 | 0.0215 | 0.16 | 77 |
| PyMFE | 111 | 0.417 | 0.0215 | 1.36 | 551 |

61 hand-implemented features tie 111 PyMFE features on regret (0.0215) at ~8× lower
extraction cost — the extra PyMFE features add no recommendation signal that the
random forest can use here.

## 9. Limitations and conclusions

- Meta-accuracy ~0.43 looks low, but 6-way winner prediction with frequent near-ties
  makes exact-winner accuracy a harsh metric; regret is the appropriate lens and it
  shows a clear, consistent gain over both baselines.
- All datasets are ≤5,000 rows; conclusions may not transfer to large-data regimes
  where algorithm rankings change.
- The portfolio uses fixed hyperparameters (the assignment's design); tuned algorithms
  would shift the winner map.
- The recommender ships as `python -m meta_recommender.cli recommend data.csv
  --target col` and returns a ranked list in well under a second, which is its
  practical point.
