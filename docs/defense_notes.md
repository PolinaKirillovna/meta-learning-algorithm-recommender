# Defense notes — plain-language walkthrough

## The idea in one paragraph

Given 362 small classification datasets, we evaluate six standard algorithms on each
(5-fold stratified CV, balanced accuracy) and describe every dataset by a vector of
*meta-features* (sizes, statistics, decision-tree structure). A *meta-learner* then
learns the mapping "meta-features → best algorithm". For a new dataset we compute its
meta-features and recommend which algorithm to try first — without running them all.

## Why balanced accuracy

Class balance varies wildly across 362 datasets; plain accuracy would reward
majority-class predictors on the imbalanced ones and make scores incomparable between
datasets. Balanced accuracy = mean per-class recall fixes both problems.

## Why regret (loss vs oracle) matters more than meta-accuracy

Meta-accuracy punishes confusing two algorithms that score 0.801 and 0.800 — harmless
in practice. Regret = score(best) − score(recommended) measures exactly the quality the
user loses by following the recommendation. The naive baseline (always the most frequent
winner) and the single-best baseline (always the algorithm with the best mean score)
anchor the comparison; the meta-learner must beat both on regret to be useful.

## How invariance is engineered (likely defense question)

Statistical aggregates (min/max/mean/std over columns) are order-free by construction;
entropy and counts ignore category labels. The tricky part is model-based features:
sklearn's tree breaks ties by column position and mutual information adds seeded noise.
Solution — canonical encoding before any model: frequency-encode categoricals
(relabeling cannot change frequencies), then sort columns by content statistics and rows
lexicographically. Any permutation of the input maps to the same canonical matrix, so
the tree is literally fitted on identical data. Verified by property-based tests.

## Key formulas

- Class entropy: H = −Σ p_i log2 p_i, normalised by log2 K.
- Balanced accuracy: (1/K) Σ recall_k.
- Regret on dataset d: r_d = max_a s(d,a) − s(d, â(d)); report mean over datasets.

## The real numbers (full run, 362 datasets)

- Portfolio means (balanced accuracy): HistGradientBoosting 0.703, RandomForest 0.702,
  SVM-RBF 0.661, kNN 0.651, GaussianNB 0.651, LogisticRegression 0.649.
- Meta-classes: hgb 122, rf 72, gnb 66, logreg 42, svm 32, knn 28 (largest = 34%).
- Meta-learner (RF, own features): accuracy 0.425 ± 0.041, regret 0.0215 ± 0.0039;
  majority baseline 0.337 / 0.0270; single-best 0.326 / 0.0278. Both baselines beaten.
- Own 61 features ≈ PyMFE 111 features on regret (0.0215) at ~8× faster extraction
  (0.16 s vs 1.36 s median per dataset).
- Cleaner stats — own: 0 inf, 1,344 NaN, 4+1 features dropped, 265 cells clipped;
  PyMFE: 9 inf, 1,693 NaN, 3+2 features dropped, 551 cells clipped.

## Likely questions

**Q: Why can one algorithm dominate the meta-classes?** Tree ensembles win on most
tabular data — and gradient boosting does lead here with 122/362 wins (34%). That is
far from degenerate (the majority baseline only reaches regret 0.0270), so the
assignment's contingency (changing the portfolio globally) was not needed.

**Q: Why is meta-accuracy only ~0.43?** Six-way winner prediction with frequent CV
near-ties is intrinsically noisy — the projections show winners interleaved in
meta-feature space. Regret is the operative metric, and there the meta-learner
recovers ~20% of the baseline-to-oracle gap.

**Q: Why is the kNN meta-learner worse than the majority baseline?** Euclidean
distance over 56 heterogeneous, differently-scaled meta-features is a poor task
similarity; the forest's split-based geometry handles it, raw distances do not.

**Q: How are ties in the meta-class broken?** Exact score ties take the
alphabetically first algorithm — deterministic and documented; any other fixed rule
would change class counts slightly but not the regret comparison.

**Q: Why frequency encoding and not one-hot?** One-hot changes the column count under
relabeling and explodes dimensionality; frequency encoding is a single relabel-invariant
column per feature — enough for tree splits and MI estimates.

**Q: What does PyMFE add?** ~100+ curated meta-features across five groups; but it
produces inf/NaN/outliers on degenerate datasets, which we clean with the same
documented cleaner as our own features, keeping the comparison fair.
