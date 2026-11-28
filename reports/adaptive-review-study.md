# Adaptive review study

The live application uses confirmed groups to choose which pair to score and review next. No model score automatically merges listings. Positive human decisions join components; negative decisions propagate cannot-link constraints across components. This study replays the same pure JavaScript queue functions used by the app.

## Protocol

The original WDC-trained INT8 v2 model, feature classifier, thresholds and ALASKA candidate sets are frozen. At reviews 1, 26, …, 501, progressive policies reveal up to 25 previously unscored pairs, with a maximum of 512 neural calls. Exact-content results are cached. The targeted policy chooses eligible queries by `fast score × size(component A) × size(component B)`. Coverage review order uses neural-positive / unknown / neural-negative tiers, then 0.05-wide confidence buckets, then component-size product. Every policy has the same human review budget and receives perfect human labels only after selecting a pair.

This is an exploratory follow-up on previously inspected camera and notebook catalogs. The targeted formula was committed before its replay, but this is not an independent blind test. Native INT8 probabilities were precomputed and revealed on demand: neural-call counts measure algorithmic cost, not fresh browser latency. Full-neural references spend all their calls before reviews; fast-only baselines spend none.

## Results at 512 human reviews

| Catalog | Policy | Correct reviews | True relationships | Neural calls | Groups | Macro entity recall |
|---|---|---:|---:|---:|---:|---:|
| Camera | Fast / score | 504 | 2,060 | 0 | 150 | 4.27% |
| Camera | Fast / coverage | 506 | 3,013 | 0 | 88 | 3.37% |
| Camera | Full neural / score | 508 | 4,564 | 16,972 | 124 | 3.08% |
| Camera | Full neural / coverage | 503 | 23,742 | 16,972 | 10 | 6.15% |
| Camera | Progressive / score | 505 | 2,007 | 492 | 153 | 4.17% |
| Camera | Progressive / coverage | 506 | 2,777 | 503 | 96 | 3.18% |
| Camera | Targeted / coverage | 490 | 12,947 | 506 | 37 | 4.72% |
| Notebook | Fast / score | 415 | 1,727 | 0 | 149 | 24.12% |
| Notebook | Fast / coverage | 404 | 2,024 | 0 | 119 | 22.98% |
| Notebook | Full neural / score | 446 | 1,228 | 4,418 | 191 | 26.96% |
| Notebook | Full neural / coverage | 312 | 5,668 | 4,418 | 32 | 11.45% |
| Notebook | Progressive / score | 434 | 1,915 | 481 | 149 | 25.78% |
| Notebook | Progressive / coverage | 425 | 2,020 | 469 | 138 | 23.03% |
| Notebook | Targeted / coverage | 404 | 5,406 | 475 | 101 | 21.81% |

A group of n confirmed listings implies n(n−1)/2 same-product relationships. This is useful transitive coverage, but large groups can dominate. Macro entity recall instead averages the recovered fraction within each ground-truth entity with at least two listings, weighting entities equally. “Groups” counts nontrivial confirmed components, which may include several fragments of one true product.

## Concentration sensitivity

For each catalog, remove the entity contributing the most relationships to the targeted policy **from every policy’s final coverage metric**. This is a post-hoc sensitivity analysis of the observed decisions, not a new replay without that entity and not a confidence interval.

| Catalog | Targeted largest-entity share | Targeted remaining pairs | Progressive-score remaining pairs | Fast-coverage remaining pairs |
|---|---:|---:|---:|---:|
| Camera | 68.8% | 4,036 | 1,862 | 2,717 |
| Notebook | 69.2% | 1,665 | 1,228 | 1,306 |

The targeted policy trades review breadth for larger connected groups. Its pair-coverage gain must not be described as the same gain in matching accuracy, correct individual reviews, distinct products reviewed, or merchant productivity. Perfect feedback is a strong assumption: a mistaken positive decision can contaminate a group. The live app exposes members, prevents known contradictions, supports undo, and invalidates affected decisions after edits; it cannot guarantee a reviewer is correct.

## Reproduce

Download the numerical evidence release and source datasets, prepare the frozen transfer scores, then run from `web/`:

```sh
node bench/progressive-review.mjs
node bench/impact-refinement.mjs
cd ..
python scripts/report_adaptive_review.py
```

See [all progressive policies](progressive-review.json), [targeted refinement](impact-refinement.json), [concentration audit](review-concentration.json), and the earlier [full-score policy comparison](review-policy-ablation.json). The earlier monitor experiment and its unfavorable comparison with model-code matching remain in [the graph study](graph-study.md).

## Fixed exploration follow-up

After the concentration audit, one additional policy reserved five of each 25 neural queries and every fifth review for pairs between singleton components. The formula and promotion rule were committed in `5142dd1` before execution. Promotion required, on both catalogs: macro entity recall at least the progressive-coverage baseline, at least 90% of targeted pair coverage, and at least 95% of targeted correct reviews. No parameter sweep was run.

| Catalog | Correct reviews | Relationships | Neural calls | Groups | Macro entity recall |
|---|---:|---:|---:|---:|---:|
| Camera | 496 | 11,486 | 503 | 127 | 3.82% |
| Notebook | 415 | 5,149 | 470 | 128 | 20.86% |

The fixed promotion rule failed: camera relationship retention was below 90%, and notebook macro recall remained below the progressive-coverage baseline. The application retains the targeted policy. The exploration variant improved breadth and individual review yield, but did not meet the declared combined objective.
All outputs and promotion checks are retained in [the balanced-policy report](balanced-review.json). Reproduce with `node bench/balanced-review.mjs` from `web/`.
