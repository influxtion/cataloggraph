# CatalogGraph experimental protocol

This protocol is written before model selection and final evaluation. The project is an independent research implementation of product entity resolution inspired by Shopify's catalog engineering. It is not an evaluation of Shopify's internal systems or a claim about revenue or conversion.

## Evidence and scope

The feasibility probe on an RTX 4060 Laptop GPU encoded and indexed 200,000 WDC Block reference offers in 129.35 seconds at a 96-token truncation limit. The serialized index was 361,628,130 bytes. Compact bi-encoder and joint cross-encoder optimizer steps succeeded on real training pairs. These establish execution and memory feasibility only. Search recall, sustained training throughput, and final service latency must be evaluated separately.

## Separate evaluation questions

1. **Candidate retrieval:** WDC Block Medium, large development set, official splits. Compare lexical, frozen dense, learned dense, and combined retrieval at equal unique candidate budgets. Report recall@5/20/50/100, actual candidate counts, build time, memory, and query runtime.
2. **Pair matching:** Official labeled pairs, with model and threshold selection on validation only. Report positive-class precision, recall, F1, and precision/recall curves. If WDC Products 80%-hard/100%-unseen is evaluated, use a separate training protocol, its additional unseen validation set, and an overlap audit before any checkpoint reuse.
3. **Cluster decisions:** ALASKA Monitor's labeled cohort. Collapse identical label assignments, exclude all nine listings assigned conflicting identities, and retain all other labeled listings, including deferred/singleton outputs. Deduplication leaves 2,264 listings and 231 identities. Unlabeled listings are not presumed negative.

WDC Block derives from WDC Products: these are not independent datasets. Corpus metadata may be indexed for retrieval, but held-out pair labels or entity identity information must never train a scorer, mine supervised negatives, select thresholds, or rank verification requests. Identifiers, ground-truth cluster IDs, pair IDs, hardness flags and split labels are forbidden model features. Explicit training labels may group known positives; an unjudged pair is not automatically a negative.

## ALASKA development and final catalogs

Sort entity IDs by SHA-256 of `alaska-audit-v1/` plus the entity ID. The first floor(231/4)=57 identities form calibration (540 records); the remaining 174 form final evaluation (1,724 records). Build independent candidate graphs for each. The final catalog contains 6,950 cross-source positive pairs. Source-domain labels are used to define cross-source metrics and impact counts, not to disclose gold identity.

Only calibration results guide policy, threshold, model, and candidate-generator changes. Inspecting final examples or final aggregate quality to choose a configuration invalidates the untouched-test claim. Corrections after final evaluation must be documented; any further model selection needs new held-out data or must be labeled exploratory.

## Budgeted verification

The central comparison changes the priority of review requests: uncertainty versus uncertainty weighted by the number of cross-source pair relationships implicated in a proposed join. The candidate graph, cheap scorer, initial clusters, possible evidence pairs, verifier, merge rules, and deterministic tie-breaking are otherwise identical. Both policies begin from the same inexpensive initial evidence. They must not access unrequested verifier scores.

Primary final review budget: 256 unique neural pair evaluations. Secondary budgets: 0, 64, 128 and 512, plus the fully scored candidate-universe reference where practical. Calibration budgets are scaled by 540/1724 and rounded in the frozen run configuration. All policy-independent neural work is separately disclosed. A repeated request may reuse a charged score; a new unordered pair always consumes budget. The eligible pair universe and any verification outside the retrieval edges must be specified before final evaluation.

Record actual evaluations consumed. A policy that runs out of requests must not be reported as consuming the full budget. Deferred joins and singleton outputs remain in all metrics: declining every merge cannot score as a successful high-quality system.

## Baselines and outcomes

Compare against lexical/model-number evidence, a trained inexpensive pair scorer, connected components, conservative clustering, uncertainty-only verification, and fully scored candidates. Preserve absolute error and match counts.

Primary research target (not an achieved result): at the same 256-pair review budget, reduce false implied cross-source matches by at least 25% versus uncertainty-only review, with cross-source recall no more than one absolute percentage point lower. If the reference has zero or very few errors, do not headline unstable percentage reductions. Report raw counts and sensitivity to large failed clusters.

Report pairwise closure precision/recall/F1, their cross-source subset, B-cubed precision/recall/F1, singleton fraction, cluster-size distribution, and inspectable errors. Report performance across independent training seeds for selected recipes when practical; never select the best seed using the test set. Uncertainty calculations must account for product groups and graph dependencies rather than treating all pairs as independent observations.

Candidate recall of 95%, 2x end-to-end speedup, and the primary graph target are experimental ambitions. Engineering completion requires a reproducible implementation and an accurate report regardless of whether a particular hypothesis wins. A meaningful quality/cost improvement must be measured against the strongest applicable baseline before being used as a resume claim.

## Runtime and reproducibility

Offline score caches support controlled quality experiments, not inference-speed claims. Time real model execution, batching, scheduling, retrieval, graph processing and cache operations separately and end to end. Distinguish index-only query latency from query encoding and full request latency; distinguish cold and warm runs. Record hardware, CPU threads, sequence lengths, precision, batch sizes, model revisions, seeds, and artifact hashes.

Cache keys include canonical product content and model revision; edits invalidate stale evidence. Publish catalog snapshots atomically. Repeated upserts must not duplicate listings. Updates must permit previous merges to be undone through a rebuild.

Raw benchmark text and model artifacts are downloaded or generated locally and excluded from the source repository. Ship provenance, preprocessing, hashes, aggregate results, and the minimum illustrative records needed for a demo. No paid API or cloud job is necessary for the baseline implementation.

## Sources

- [Shopify cross-store clustering](https://shopify.engineering/catalog-clustering-part-ii)
- [WDC Block](https://webdatacommons.org/largescaleproductcorpus/wdc-block/)
- [WDC Products](https://webdatacommons.org/largescaleproductcorpus/wdc-products/)
- [ALASKA benchmark](https://github.com/merialdo/research.alaska)
- [SC-Block](https://arxiv.org/abs/2303.03132)
- [Ditto](https://arxiv.org/abs/2004.00584)

