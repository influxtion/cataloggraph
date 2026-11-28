# Expanded search with adaptive review

This exploratory combination uses the previously evaluated code-bridge candidate pool and the same frozen WDC-trained native INT8 v2 matcher. The three policies and recommendation rule were committed in `ee0ec8f` before replay. Model weights, gate threshold, confidence buckets and query formula were not tuned. Human feedback is perfect; neural scores are revealed from the frozen cache only when requested. This is not fresh inference timing or an independent test.

Every method receives 512 human reviews. Neural methods receive at most 512 neural calls; the fast-only baseline receives none. Targeted refinement orders queries by fast score times the product of confirmed component sizes. The application already exposes expanded search as an explicit, reversible option.

| Catalog | Candidate search / review policy | Correct reviews | Relationships | Neural calls | Groups | Macro entity recall |
|---|---|---:|---:|---:|---:|---:|
| Camera | Original / targeted coverage | 490 | 12,947 | 506 | 37 | 4.72% |
| Camera | Expanded / fast coverage | 506 | 6,420 | 0 | 37 | 3.58% |
| Camera | Expanded / progressive coverage | 505 | 5,324 | 502 | 46 | 2.78% |
| Camera | Expanded / targeted coverage | 505 | 16,400 | 493 | 26 | 3.19% |
| Notebook | Original / targeted coverage | 404 | 5,406 | 475 | 101 | 21.81% |
| Notebook | Expanded / fast coverage | 319 | 3,162 | 0 | 88 | 16.06% |
| Notebook | Expanded / progressive coverage | 339 | 3,836 | 483 | 111 | 18.55% |
| Notebook | Expanded / targeted coverage | 309 | 5,115 | 457 | 62 | 14.96% |

## Fixed recommendation rule

Expanded targeted mode is recommended only if **both catalogs** recover at least as many relationships as original targeted mode, retain at least 95% of its correct reviews and macro entity recall, and remain within 512 neural calls. The rule was declared before this replay.

The combined rule failed. Standard candidate search remains the default recommendation; expanded search remains an explicit option for inspecting missed candidates. All gains and regressions are retained below.

| Catalog | Pair coverage | Correct-review retention | Macro-recall retention | Neural budget |
|---|---|---|---|---|
| Camera | Pass | Pass | Fail | Pass |
| Notebook | Fail | Fail | Fail | Pass |

A confirmed n-listing group contributes n(n−1)/2 relationships. This pair-weighted metric favors large products; macro entity recall gives equal weight to true entities with at least two listings. Neither is a merchant productivity measurement. The reports retain per-entity recovered counts so concentration can be inspected.

## Reproduce

Download the numerical evidence and prepare the source catalog records as described in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md), then run:

```sh
cd web
node bench/expanded-adaptive.mjs
cd ..
python scripts/report_expanded_adaptive.py
```

[All budgets and per-entity results](expanded-adaptive.json) · [Original adaptive study](adaptive-review-study.md) · [Candidate coverage ablation](blocking-ablation.json)
