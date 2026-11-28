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

## Likely questions

**Q: Why can one algorithm dominate the meta-classes?** Tree ensembles win on most
tabular data. If the distribution is too skewed the assignment allows changing the
portfolio globally; we document the class distribution and act if needed.

**Q: Why frequency encoding and not one-hot?** One-hot changes the column count under
relabeling and explodes dimensionality; frequency encoding is a single relabel-invariant
column per feature — enough for tree splits and MI estimates.

**Q: What does PyMFE add?** ~100+ curated meta-features across five groups; but it
produces inf/NaN/outliers on degenerate datasets, which we clean with the same
documented cleaner as our own features, keeping the comparison fair.
