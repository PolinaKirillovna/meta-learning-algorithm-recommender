# Lab 2 — Meta-features and algorithm selection

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Course archive + OpenML API, ≥300 datasets, manifest | `scripts/download_data.py`, `src/meta_recommender/datasets/`, `data/manifest.csv` | Done — 362 usable datasets, all from the archive |
| 2 | Own meta-features: basic, statistical, structural (+optional landmarkers) | `src/meta_recommender/metafeatures/` | Done |
| 3 | Permutation-invariance check (rows, columns, category labels) | `tests/test_invariance.py` (hypothesis + 20 fixed permutations) + empirical `invariance-audit` CLI on real datasets, §3 | Done |
| 4 | ≥3 algorithms + validation protocol | `src/meta_recommender/portfolio/` (6 algorithms, 5-fold stratified CV, balanced accuracy) | Done |
| 5 | Meta-dataset: meta-features → best algorithm, full score matrix kept | `src/meta_recommender/meta/builder.py` | Done — §4 |
| 6 | 2D projections (PCA, t-SNE) colored by meta-class | `src/meta_recommender/visualization/` | Done — §5 |
| 7 | Meta-learners incl. naive + single-best baselines, accuracy and loss-vs-oracle | `meta/evaluator.py`: grouped-by-family headline protocol + ungrouped reference, paired Wilcoxon vs both baselines | Done — §6 |
| 8 | Meta-features of the meta-dataset itself | `cli.py meta-meta`, for both own and PyMFE variants | Done — §7 |
| 9 | Repeat with PyMFE, explicit inf/NaN/outlier handling + its own invariance audit | `src/meta_recommender/pymfe_adapter/`, `meta/cleaner.py`, `cli.py invariance-audit` | Done — §8 |
| — | Russian report | `docs/REPORT_RU.md` | Done |

## 1. Data

Sources: the course `OpenML.zip` archive (744 ARFF files + manifest) and, if needed,
an OpenML API top-up with the same size filter. Usability filter: 100–5,000 rows,
≤100 features, 2–10 classes, pre-imputation missing ratio ≤0.5, classes with <10
instances dropped (stratified 5-fold CV needs them). Cleaning: median/mode imputation,
label-encoded target; the pre-imputation missing ratio is preserved as a meta-feature.
Manifest: `data/manifest.csv` (id, name, openml_name, family, n_rows, n_features,
n_classes, source). `openml_name` is the original OpenML name read from each ARFF
`@relation` header (the archive's file names strip punctuation: `lymph` →
`lymphography`); `family` is a normalized base name grouping near-duplicates — all
`fri_c*` Friedman variants are one family, versions of one dataset share a family.
204 families cover the 362 datasets; the largest, `friedman`, holds 62.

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

## 3. Invariance via dataset stabilization (assignment step 3)

Model-based meta-features are computed on a *stabilized* (canonical) form of the
dataset — the dataset-stabilization idea from lecture 8: map every member of the
equivalence class "same data up to row order, column order and category labels" to one
canonical representative. Categoricals are frequency-encoded (a relabel-invariant
value), columns are re-ordered by content-derived keys and rows lexicographically by
(encoded features, target). Any permutation of the input maps to the *same* canonical
matrix, therefore every feature computed from it — the decision tree, mutual
information — is invariant by construction, not by luck.

The guarantee holds only while the canonical representative is *unique*. The empirical
audit (§8) initially caught a real violation: on the `fri_c*` family, standardized
columns have means tied up to ~1e-17, and float summation noise — which depends on the
incoming row order — decided their canonical order, letting 17 of 61 tree/MI features
drift. Fixed by rounding the column sort keys to the shared 1e-12 precision with the
exact sorted-value tuple as tiebreaker (DECISIONS.md). After the fix the property test
(`hypothesis`, 25 random permutation examples + 20 fixed seeds, rtol 1e-7) **and** the
real-data audit (61/61 features invariant on both audited datasets) pass.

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
foreshadows the low meta-accuracy ceiling (0.43 even with leakage, 0.33 without):
similar-looking datasets genuinely
have different winners, partly because several algorithms often tie within CV noise.

## 6. Meta-level evaluation: grouped headline, ungrouped reference

The archive is full of near-duplicates (62 Friedman variants alone). With plain
stratified CV, siblings of a training dataset sit in the test fold and the
meta-learner partly *recognises* rather than *generalises*. Two protocols are
therefore reported, both repeated 5-fold with shared folds across learners:

- **Grouped (headline)**: `StratifiedGroupKFold` with the 204 dataset families as
  groups — no family straddles the train/test boundary;
- **Ungrouped (secondary)**: plain stratified folds — a knowingly optimistic
  reference quantifying how much the leakage was worth.

Metrics: meta-accuracy (did we name the exact winner?) and **regret / loss-vs-oracle**
(how much balanced accuracy the recommended algorithm loses to the per-dataset best —
the business metric: naming the second-best algorithm that is 0.001 behind the winner
is fine, and plain accuracy cannot see that). Significance: paired one-sided Wilcoxon
over per-fold regrets, every meta-learner vs both baselines on the same folds.

Grouped (headline):

| Meta-learner | Meta-accuracy (mean ± std) | Regret vs oracle (mean ± std) |
|---|---|---|
| Random forest (meta) | 0.330 ± 0.067 | 0.0260 ± 0.0054 |
| Majority baseline | 0.331 ± 0.050 | 0.0272 ± 0.0048 |
| Single-best baseline | 0.331 ± 0.050 | 0.0272 ± 0.0048 |
| Logistic regression (meta) | 0.311 ± 0.054 | 0.0278 ± 0.0060 |
| kNN (meta) | 0.253 ± 0.054 | 0.0381 ± 0.0090 |

Ungrouped (secondary, leaky):

| Meta-learner | Meta-accuracy (mean ± std) | Regret vs oracle (mean ± std) |
|---|---|---|
| Random forest (meta) | 0.433 ± 0.045 | 0.0201 ± 0.0036 |
| Logistic regression (meta) | 0.374 ± 0.041 | 0.0252 ± 0.0048 |
| Single-best baseline | 0.337 ± 0.008 | 0.0270 ± 0.0045 |
| Majority baseline | 0.337 ± 0.008 | 0.0270 ± 0.0045 |
| kNN (meta) | 0.335 ± 0.048 | 0.0303 ± 0.0046 |

Wilcoxon (grouped, one-sided "learner's regret is smaller"):

| Learner | Baseline | Mean regret difference | p-value |
|---|---|---|---|
| Random forest (meta) | majority / single-best | −0.0012 | 0.1001 |
| Logistic regression (meta) | majority / single-best | +0.0006 | 0.6925 |
| kNN (meta) | majority / single-best | +0.0109 | 1.0000 |

**Honest reading.** Under the leakage-free protocol the random-forest meta-learner
keeps the best regret (0.0260 vs 0.0272) but the edge is **not significant**
(p = 0.10), and its meta-accuracy is at baseline parity. The gap between the two
protocols (accuracy 0.433 → 0.330, regret 0.0201 → 0.0260) measures exactly how much
of the apparent skill was near-duplicate recognition. Negative results kept: the kNN
meta-learner is far *worse* than the majority baseline (raw distances in a
56-dimensional heterogeneous meta-space are a poor similarity measure); under grouping
the two baselines coincide because the globally best algorithm is also the most
frequent winner on every training fold.

## 7. Meta-features of the meta-dataset (step 8)

Applying the own extractor to the meta-dataset itself (y = meta-class), for **both**
feature variants (`results/meta_meta_features_own.csv`, `_pymfe.csv`): the own variant
is 362×56 cleaned features with class entropy 2.40 bits (normalised 0.93 — the six
meta-classes are fairly balanced in entropy terms), dimensionality ratio 0.15,
decision-tree depth 16 with mean 3.1 objects per leaf; the PyMFE variant is 362×106
with the same class entropy, ratio 0.29, tree depth 13 and 3.4 objects per leaf. By
either description the meta-problem looks like a small, noisy, hard tabular dataset,
consistent with §5.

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
| Own (hand-implemented) | 61 | 0.330 | 0.0260 | 0.12 | 57 |
| PyMFE | 111 | 0.309 | 0.0269 | 0.87 | 355 |

(Grouped protocol, random-forest meta-learner.) 61 hand-implemented features extract
~7× faster than 111 PyMFE features and recommend at least as well — the extra PyMFE
features add no recommendation signal that the random forest can use here.

**PyMFE invariance audit (step 9 applied to step 3's check).** The `invariance-audit`
CLI runs own, stabilized-PyMFE and raw-order PyMFE extraction over 20 random
row/column permutations and category relabelings of two archive datasets
(`results/invariance_audit.csv`). Raw-order PyMFE — the naive usage — is *not*
permutation-invariant and this is reported, not hidden: per (feature, dataset) trials,
landmarking 0/28 invariant, model-based 4/48, info-theory 14/26, statistical 72/96
(only the `general` group is fully safe). Feeding PyMFE the stabilized dataset instead
makes every group invariant (111/111 features on both audited datasets), which is the
configuration the pipeline uses.

## 9. Limitations and conclusions

- Six-way winner prediction with frequent near-ties makes exact-winner accuracy a
  harsh metric; regret is the appropriate lens. Under the leakage-free grouped
  protocol the regret gain over both baselines is small (0.0260 vs 0.0272) and not
  statistically significant (p = 0.10) — the honest headline of this lab. The
  ungrouped protocol's apparent gain (0.0201) was mostly near-duplicate recognition.
- All datasets are ≤5,000 rows; conclusions may not transfer to large-data regimes
  where algorithm rankings change.
- The portfolio uses fixed hyperparameters (the assignment's design); tuned algorithms
  would shift the winner map.
- The recommender ships as `python -m meta_recommender.cli recommend data.csv
  --target col` and returns a ranked list in well under a second — on truly novel
  datasets that buys a sensible prioritisation order and a one-second answer, not a
  significant accuracy win over a strong static default.
