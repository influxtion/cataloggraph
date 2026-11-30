# Demonstrate CatalogGraph in three minutes

Open the [live workspace](https://influxtion.github.io/cataloggraph/review.html). The first neural refinement downloads about 120 MiB of weights; load it before presenting if the connection is slow. There is no backend account or API key.

1. **Import and rank.** Choose “Try a real catalog sample,” then “Quick rank.” Explain that sparse retrieval avoids comparing every possible pair and a portable feature model produces the initial ordering. The sample contains real ALASKA monitor listings, not hand-written mock products.
2. **Run the actual transformer.** Choose “Connect larger groups,” then “Refine 25 candidates.” A Web Worker executes the quantized 125M-parameter RoBERTa locally. Scores appear while the page remains usable. Model chunks are checked against their published hashes and cached for later visits.
3. **Review evidence.** Inspect a pair’s titles, model-like tokens and specifications. A score is a suggestion; only the reviewer confirms a match. Confirm a pair only when the visible details support it. The group and history update immediately. A different-product decision blocks contradictory transitive merges.
4. **Audit and repair a group.** Confirm two justified merges, choose “Audit groups,” then “Inspect merge.” Show the exact split size, all group members and candidate counterevidence. Demonstrate a split and “Undo last group repair.” Reload to verify persistence. You can also undo an ordinary decision or edit a listing’s title. Groups rebuild, affected reviews become invalid, and unrelated decisions survive. Refresh to demonstrate persistence. Export reviewed assignments; the app does not modify a Shopify store.
5. **Show the evidence.** Open [measured results](https://influxtion.github.io/cataloggraph/evidence.html). Switch camera/notebook and review budgets. Point out the neural-call and human-review limits, the fast-only baseline, and the difference between correct individual reviews and relationships inferred within confirmed groups.

## Explain the strongest technical decisions

- **Separate retrieval, matching and review.** The 200,000-offer learned retrieval study measures candidate recall. The browser app uses sparse local retrieval and a different serving constraint. A cross-encoder can examine both listings jointly, but cannot afford to score every possible pair.
- **Spend computation using feedback.** The adaptive policy uses inexpensive match evidence and confirmed component sizes to choose its next neural queries. Positive and negative reviewer feedback changes the remaining queue. The replay imports the same queue implementation as the application.
- **Measure the deployed runtime.** Native quantized kernels and WebAssembly kernels can disagree. All 4,500 unseen-product test pairs were executed in the browser; the published browser metric is not copied from Python. The rejected v3 release candidate remains documented.
- **Compare strong alternatives.** Show the portable feature baseline, Ditto adaptation across three seeds, fast-only graph policy, and every attempted review strategy. The monitor code baseline won its original graph comparison; the project reports that unfavorable result.

## Keep claims precise

The project uses public product-identity benchmarks, not Shopify merchant data. Its browser import preserves variants, but benchmark identity labels do not fully capture Shopify’s product/variant semantics. The original review-policy results assume perfect human feedback. The separate repair experiment uses independent synthetic errors and three independent secondary votes; it does not establish real reviewer behavior. Native CPU speedups are not browser page-load times. Research ensembles are not the deployed single-model browser release. There is no merchant productivity, revenue-lift, or state-of-the-art claim.

The [README](README.md) includes resume wording. The [adaptive study](reports/adaptive-review-study.md), [controlled comparison](reports/controlled-study.md), and [runtime study](reports/runtime-study.md) provide the details needed to defend each result in an interview.
