# Product matching experiments

On WDC Products’ entity-disjoint test, validation selected RoBERTa alone. It scored **73.5% F1** against **57.9%** for gradient-boosted trees across 4,500 pairs.

WDC Block’s official test repeats 92 training pairs and 41 validation pairs. A retrospective audit removed all 133 repeats, leaving 4,367 pairs and 446 labeled positives. With all original checkpoints, ranks and thresholds fixed, hybrid recall@20 was **92.6%** against **85.4%** for BM25 (+7.2 points, paired 95% interval +4.0 to +10.3). Product entities can still recur across these pair-disjoint files.

| Exact-pair-disjoint WDC subset | Recall@5 | Recall@20 | Recall@100 |
|---|---:|---:|---:|
| BM25 | 56.1% | 85.4% | 98.4% |
| Rank fusion | 65.2% | 92.6% | 98.9% |
| GBDT rerank | 69.5% | 91.9% | 98.9% |

On those same novel pairs, the WDC Block cross-encoder scored 62.1% F1 and the tree baseline scored 57.6%. [Overlap audit with counts, hashes and intervals](wdc-overlap-audit.json)

## Official WDC Block retrieval over 200,000 reference listings

Every blocker searched all 200,000 listings in table B for all 5,000 listings in table A. Recall measures the fraction of the 500 official test positive pairs found at each cutoff. The positive pairs cover 500 queries. Other returned candidates can be unjudged.

| Blocker | Recall@5 | Recall@20 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|
| BM25 | 54.8% | 84.4% | 94.6% | 98.4% |
| Frozen MiniLM | 44.2% | 77.0% | 92.6% | 95.8% |
| Tuned MiniLM | 60.0% | 86.6% | 90.2% | 91.4% |
| Rank fusion | 63.4% | 92.8% | 97.4% | 98.8% |
| GBDT rerank | 67.8% | 91.6% | 97.4% | 98.8% |

![Retrieval recall by candidate budget](figures/retrieval-recall.png)

### Candidate budgets selected on validation

For each blocker, validation selected the smallest cutoff reaching 95% recall. The official test recall below uses that frozen cutoff.

| Blocker | Selected K | Validation recall | Official test recall | Candidate pairs across all queries |
|---|---:|---:|---:|---:|
| BM25 | 58 | 95.0% | 95.6% | 290,000 |
| Frozen MiniLM | 85 | 95.0% | 95.0% | 425,000 |
| Tuned MiniLM | 34 | 95.0% | 89.0% | 170,000 |
| Rank fusion | 24 | 95.3% | 93.8% | 120,000 |
| GBDT rerank | 27 | 95.1% | 94.6% | 135,000 |

At 20 output candidates, the reranked pipeline differed from BM25 by **+7.2 percentage points** of recall (paired 95% bootstrap interval +4.2 to +10.2, 500 left-product-entity groups, 1,000 draws). All methods share the same output ceiling. Fusion inspects 100 lexical and 100 vector neighbors. The reranker scores up to 100 fused candidates per query.

The lexical baseline uses BM25 over title and brand with k1 = 1.2 and b = 0.75. The embedding baselines use mean-pooled, L2-normalized MiniLM representations of title, brand and description, truncated to 96 tokens. The learned bi-encoder combines binary cross-entropy on scaled cosine with a soft margin between each positive and the hardest explicitly labeled negative for the same training query. It chooses its checkpoint using validation recall@5 against the unique right-side validation listings.

Validation recall@20 selected fine-tuned MiniLM and a dense weight of 0.50 in reciprocal-rank fusion with offset 30. Validation recall@5 selected a GBDT weight of 0.25 when interpolating pair probability and reciprocal log rank. [Training objective and epoch history](encoder-development.json) · [Freeze and validation grid](wdc-lock.json)

## Pair verification

Each pair scorer sees title, brand and description. IDs, cluster assignments, sources, prices and labels stay outside its features. Logistic regression and gradient-boosted trees use token, fuzzy-string, brand, model-code and numeric agreement features. Cross-encoders jointly tokenize the two listings, randomize their orientation during training and use deterministic text-based ordering for inference.

| Test protocol | Method | Precision | Recall | F1 | Average precision |
|---|---|---:|---:|---:|---:|
| WDC Block | Logistic | 38.2% | 90.0% | 53.7% | 55.2% |
| WDC Block | GBDT | 44.3% | 90.4% | 59.4% | 66.4% |
| WDC Block | Cross-encoder | 50.0% | 90.0% | 64.3% | 71.0% |
| WDC Block | Selected blend | 50.0% | 90.0% | 64.3% | 71.0% |
| WDC Products unseen | Logistic | 48.3% | 67.6% | 56.3% | 55.4% |
| WDC Products unseen | GBDT | 54.7% | 61.4% | 57.9% | 58.6% |
| WDC Products unseen | Cross-encoder | 73.3% | 73.6% | 73.5% | 80.5% |
| WDC Products unseen | Selected blend | 73.3% | 73.6% | 73.5% | 80.5% |

![Pair verification metrics on official test labels](figures/pair-quality.png)

Validation selected a neural weight of 1.0 for both protocols. The selected-blend and cross-encoder rows therefore coincide.

**WDC Block.** The selected blend produced 450 true positives, 450 false positives and 50 false negatives among 4,500 labeled pairs. Its F1 differed from the selected cheap scorer by +4.9 points (paired 95% interval +2.3 to +7.2).

**WDC Products.** The selected blend produced 368 true positives, 134 false positives and 132 false negatives among 4,500 labeled pairs. Its F1 differed from the selected cheap scorer by +15.6 points (paired 95% interval +12.1 to +19.4).

The primary WDC Block seed was fixed at 17. Repeating training for seeds 41 and 73 gave mean official-test F1 of 63.9% with sample SD 0.41 points. Intervals resample left product entities and keep their listings together. Shared right-side entities may induce additional dependence across groups.

### Development and leakage audit

WDC Block uses the official Medium catalog with the large development split. Training used every labeled pair and repeated the top quartile of observed training negatives by title token-set similarity in the five-epoch cross-encoder recipe. The application's graph verifier uses the initial 256-token three-epoch MiniLM transfer checkpoint. Exploratory validation for that initial transfer checkpoint used the original left/right order. Its graph scores and all later five-epoch WDC Block validation scores use canonical text order. The application’s 200,000-listing search defaults to the frozen MiniLM index. CATALOGGRAPH_SEARCH_ENCODER=trained selects the separately checked supervised encoder and matching index.

In WDC Block, 92 test pairs occurred verbatim in training and 41 in validation. Of 854 test product entities, 475 also appear in training. The official test report includes separate pair and retrieval metrics for two previously unseen entities and two previously seen entities.

MiniLM pair training used AdamW at 3e-5 with 48 pairs per optimizer step. The RoBERTa challenger used 2e-5 and 24 pairs. Both schedules used 8% linear warmup followed by linear decay, gradient clipping at 1.0 and weight decay of 0.01. On the measured GPU, training used BF16 autocast and scoring used FP32 weights.

WDC Products uses separate weights fit from pretrained checkpoints on 19,835 pairs from the 80%-corner-case large training file. The official additional 100un validation file contains 250 entities shared with training. Selection used the 1,569 pairs (including 250 positives) whose two entities were absent from training. The official test contains 500 entities, with 0 appearing in training and 0 appearing in validation. The final test retains the entire official file.

Each trial selects its epoch and blend weight on validation average precision and fixes its threshold on validation F1. The WDC Products comparison selects the backbone using validation blend average precision. Both protocols hash the selected checkpoints, archives and configuration before official test scoring.

| Trial | Best epoch / total | Tokens | Validation blend AP | Epoch and validation minutes | Checkpoint MiB |
|---|---:|---:|---:|---:|---:|
| models | 3 / 3 | 256 | 92.7% | 2.5 | 86.7 |
| models/wdc17 | 5 / 5 | 192 | 96.5% | 4.2 | 86.7 |
| models/wdc41 | 5 / 5 | 192 | 96.6% | 4.1 | 86.7 |
| models/wdc73 | 5 / 5 | 192 | 96.6% | 3.8 | 86.7 |
| models/unseen | 3 / 5 | 192 | 69.2% | 3.1 | 86.7 |
| models/unseen-roberta | 4 / 4 | 160 | 82.8% | 11.5 | 475.5 |

The trial times sum optimization and validation. They exclude downloads, feature-baseline fitting, checkpoint writes and full-catalog indexing. Exact model SHA-256 values and software versions appear in the [WDC Block freeze](wdc-lock.json) and [WDC Products freeze](unseen-lock.json).

## Search and scoring costs

| CPU HNSW index | Model setup and reference encoding | Index insertion | Query encoding (5,000) | Batched search (5,000) | Single search p50 / p95 | Exact top-100 overlap |
|---|---:|---:|---:|---:|---:|---:|
| Frozen MiniLM | 145.9 s | 15.6 s | 3.50 s | 0.40 s | 0.335 / 0.509 ms | 98.5% |
| Fine-tuned MiniLM | 158.5 s | 14.5 s | 3.83 s | 0.67 s | 0.419 / 0.554 ms | 94.0% |

Each CPU Faiss HNSW index uses six threads, M = 32, efConstruction = 64 and efSearch = 128. Each occupies 344.9 MiB. Single-query search times use precomputed vectors and an in-memory index. The exact-neighbor audit samples 128 seeded queries and compares against exhaustive inner-product search. Measured encoder times use one RTX 4060 Laptop GPU. The 500,000 cheap probability scores took 30.6 seconds in the separate rerank pass.

The corpus contains a billion possible A–B pairs. Returning 100 candidates for each query emits at most 500,000 pairs, or 0.05% of the Cartesian product. That fraction describes candidate volume. Indexing, approximate search and reranking have their own measured costs.

Machine-readable reports include decisions, confusion matrices, sampled PR curves, per-query retrieval intervals and judged-pair cascade results. [WDC Block official test report](wdc-test.json) · [WDC Products held-out report](unseen-test.json) · [WDC Block release](https://webdatacommons.org/largescaleproductcorpus/wdc-block/) · [WDC Products release](https://webdatacommons.org/largescaleproductcorpus/wdc-products/)

### Labeled-pair inference

| Protocol | Pairs | Logistic | GBDT | Cross-encoder |
|---|---:|---:|---:|---:|
| wdc | 4,500 | 0.23 s | 1.48 s | 5.33 s |
| unseen | 4,500 | 0.21 s | 1.91 s | 25.60 s |

These single passes time feature extraction or tokenization and batched scoring on the judged test pairs, with models already loaded. The two cross-encoder protocols can select different backbones. The local probability archives reproduce each published pair metric through the audit command.

### Complete top-five verification

For all 5,000 queries, the frozen blend scored every one of the 25,000 top-five reranked candidate pairs in 37.7 seconds (663 pairs/s). It accepted 21,822. Of those accepted edges, 21,302 have no label in the official test file. Among the official test pairs, with unretrieved pairs assigned a negative decision, precision was 62.1% and recall was 64.6%. Precision across all accepted catalog edges is unknown.

This timing includes pair assembly, string features, tokenizer work and model inference. The index, top-100 hybrid candidate cache and cheap reranking were prepared earlier. Their measured costs appear above.
