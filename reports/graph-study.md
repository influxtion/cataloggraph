# Cross-source graph study

CatalogGraph groups ALASKA monitor listings by product identity. Product groups can include multiple listings from one source. A correct cross-source match requires both listings to share a curated entity and originate from different source domains. Shopify describes how conflicting pair scores motivate cluster-level merge decisions. This study tests one such decision rule on a public monitor catalog. [Shopify engineering](https://shopify.engineering/catalog-clustering-part-ii) · [ALASKA benchmark](https://github.com/merialdo/research.alaska)

## What the verifier changed

| Method | Unique verifier calls | True cross-source pairs | False cross-source pairs | Cross-source F1 | All-pair F1 | B³ F1 |
|---|---:|---:|---:|---:|---:|---:|
| Exact dominant model code | 0 | 6,441 | 14 | .9610 | .9149 | .9454 |
| Tuned connected components | 0 | 6,357 | 193 | .9418 | .9380 | .9385 |
| Conservative seed graph | 0 | 6,172 | 435 | .9105 | .8975 | .9263 |
| Uncertainty | 256 | 6,124 | 85 | .9308 | .9176 | .9357 |
| Impact-weighted uncertainty | 256 | 6,127 | 87 | .9309 | .9171 | .9367 |
| All candidates verified | 36,627 | 6,131 | 62 | .9330 | .9247 | .9366 |

The primary target required 25% fewer false cross-source pairs and recall within one percentage point of uncertainty-only verification. Impact weighting bought 63 different queries at the 256-pair budget. It yielded two additional false pairs and three additional true pairs. One of 150 joint dependency groups accounted for the false-pair difference. The paired 95% bootstrap interval spans zero to six additional false pairs. The interval describes variation between groups in this one catalog with fitted models held fixed.

Verification repaired errors in the initial graph. With 64 impact-weighted calls it removed 348 false cross-source pairs and lost 16 true pairs relative to the same zero-call seeds. The exact-code control still achieved higher cross-source precision and recall. It incurred 986 false pairs within individual sources, which helps explain why tuned connected components leads on all-pair F1. A claim about verification depends on which baseline and which pairs are counted.

## Why a single link can mislead

An eBay Asus VS228H listing and a PC-Canada Asus VE228H listing triggered a proposed join between groups of 19 and 16. The edge scored .566 against an anchor threshold of .50. The available crossing edges averaged .089, below the .20 merge gate, and the groups stayed separate. The differing model numbers also correspond to distinct curated identities.

The Elo 1515L example shows the cost of caution. Two listings for the same labeled monitor triggered a proposed join between groups of 16 and 31. Their joint score was .676. Another purchased pair in that cut gave veto evidence. The crossing evidence also failed both the mean-score and coverage gates. The two true matches ended in separate clusters. A trace can contain a neural veto even when a cheaper criterion would independently have rejected the join. The JSON traces expose the trigger, membership and gates so each decision can be checked. [Example decisions](graph-examples.json)

## Calibration, retrieval and closure

The calibration catalog contained 540 listings from 57 entities. The final catalog contained 1,724 listings from 174 disjoint entities. Both use only labeled records with unambiguous assignments. Independent catalogs each generate an undirected union of the top 20 positive title TF-IDF neighbors and top 20 positive frozen MiniLM neighbors per listing. The final candidate set covered 5,007 of 6,950 true cross-source links directly. Group closure also predicts relations between pairs that retrieval missed.

A title-only control takes the most frequent eligible alphanumeric model token in each listing, using catalog-wide token frequency and excluding common specifications. Strong calibration performance motivated adding dominant-code agreement and conflict to both the cheap and verified logistic score mappings. In calibration, 72 missed direct cross-source matches with conflicting dominant codes shared a secondary model token. Adding that binary feature lifted cheap-only true cross-source matches from 2,003 to 2,058 with zero cross-source false pairs. The reports retain raw-scorer pair metrics, a no-code control, and a dominant-only control. The full feature set and all graph thresholds were frozen before evaluating the final catalog. [Calibration search](graph-calibration.json) · [Frozen graph protocol](graph-protocol.json)

The dominant-only ablation reached .9546 cross-source F1 with every final candidate verified. That ablation result came after model selection. Reporting it alongside the .9330 selected configuration shows the sensitivity of graph closure to the score mapping and merge thresholds. The catalogs hold out identities within one product category and can share source domains.

The two budget policies start from the same conservative seed clusters. Seed merge cuts and deferred cluster pairs partition the candidate universe. The static uncertainty priority measures distance to the anchor and mean-score thresholds. Its impact-weighted version multiplies by the logarithm of two plus the count of potential new cross-source links. The verifier inspects the same ordering of evidence within each cut under both policies. The final rebuild can reverse a seed merge when purchased evidence changes its support. No gold entity labels enter retrieval, ranking or clustering.

## Measured inference time

On one RTX 4060 Laptop GPU, the median rebuild took **5.14 seconds** at 256 impact-weighted calls and **90.05 seconds** at all 36,627 calls. The 17.5× elapsed-time ratio includes fresh encoding, both retrieval channels, all cheap pair scores, graph scheduling, batched neural inference and the final rebuild. Cross-source F1 was .9309 and .9330 respectively. The exact-code baseline rebuilt in 2.13 seconds with .9610 cross-source F1. All measurements start with listings in memory. Disk reads, model loading and publication are separate operations.

Each configuration received a warmup and three measured runs. The 256-call impact configuration ranged from 5.00 to 5.76 seconds. Full verification ranged from 86.53 to 96.68 seconds. A fresh worker loaded its three local models in 3.29 seconds and then took 6.10 seconds for its first 256-call request. Every timed policy and budget reproduced the partition from offline quality replay. A separate check on 512 calibration candidates reproduced the stored cheap and neural probabilities exactly in both input orientations. [Timing stages, versions and hashes](graph-runtime.json) · [Measured rebuild times](figures/graph_runtime.png) · [Score-cache audit](graph-score-audit.json)

## Reproducing the study

Generate both record files, embeddings, and WDC model checkpoints with the project data and model commands. Use the project Python environment with the package installed. Candidate construction on the reference machine used 20 OpenBLAS threads. Thread counts and floating-point library differences can change the last neighbor in a near tie. Compare SHA-256 digests against the run manifest.

```powershell
python -c "from cataloggraph.transfer import graph_vectors; graph_vectors()"
python -m cataloggraph.graph_candidates --split calibration
python -m cataloggraph.graph_candidates --split test
```

Transfer the trained WDC scores to those candidates, then run calibration and the held-out evaluation in order.

```powershell
python -m cataloggraph.transfer
python -m cataloggraph.graph_benchmark calibrate
python -m cataloggraph.graph_benchmark test
python scripts/plot_graph_results.py
python -m cataloggraph.graph_score_audit
python -m pytest tests/test_graph.py
```

The quality benchmark charges only requested verifier scores during replay. The full scorer cache supports independent policy comparisons. The runtime benchmark performs fresh model inference on each selected batch and rebuilds the graph from in-memory listings. Run it separately on the reference GPU with local checkpoints.

```powershell
python -m cataloggraph.graph_runtime
```

[Held-out counts, closure metrics, ablations and uncertainty](graph-test.json) · [Quality versus cost](figures/graph_quality_cost.png) · [Paired intervals](figures/graph_paired_uncertainty.png)
