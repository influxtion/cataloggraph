# CatalogGraph

**Find the same product across messy merchant catalogs, then decide which matches can safely become a cluster.**

CatalogGraph combines learned retrieval over 200,000 real offers with a trained RoBERTa matcher and a working catalog review application. Import a Shopify CSV, run the model locally in your browser, confirm product groups, edit listings, undo decisions, and export reviewed assignments. Catalog contents stay on your device.

[Open the live workspace](https://influxtion.github.io/cataloggraph/review.html) · [Inspect measured results](https://influxtion.github.io/cataloggraph/evidence.html) · [Explore the graph study](https://influxtion.github.io/cataloggraph/) · [Download trained browser weights](https://github.com/influxtion/cataloggraph/releases/tag/browser-v0.2)

The browser app executes the actual 125M-parameter matcher in a Web Worker through ONNX Runtime Web. Per-channel int8 weights occupy 126 MB. A portable gradient-boosted gate skips **59.8% of neural calls**, retaining **73.03 F1 versus 73.31** for full int8 inference across all 4,500 unseen-product pairs in the actual browser. The combined native CPU pipeline measured **8.30× faster** than the original FP32 pipeline on 512 fixed pairs, with fresh tokenization and feature extraction. That speedup is a native CPU measurement, separate from browser latency. [Full WebAssembly audit](reports/browser-wasm-v2.json) · [Native accuracy](reports/browser-cascade.json) · [Four-arm timing protocol](reports/runtime-study.md)

The live workspace's sparse candidate generation processed 5,000 real WDC listings into 40,368 candidate pairs in a median 1.55 seconds in Node, including content cache keys. Its fast classifier ranks those pairs in **0.87 seconds**, a **4.55× speedup** over repeated feature extraction in a controlled comparison with identical scores. These separate timings exclude rendering and neural scoring. A real browser import and quick-ranking pass was also verified at 5,000 listings. Confirmed groups remove redundant questions, explicit different-product decisions block conflicting merges, and edits invalidate only affected evidence. [Candidate generation](reports/browser-catalog-scale.json) · [Ranking comparison](reports/quick-ranking-optimization.json)

On the standard candidate pool, the adaptive review policy recovers **4.66× more camera relationships and 2.68× more notebook relationships** than progressive neural refinement with the same coverage review order under the same **512-review / 512-neural-call caps**. It chooses neural queries using both the fast score and confirmed group sizes, then propagates positive and negative human decisions. A strong fast-only coverage baseline is included. These are exploratory offline replays with perfect human feedback; larger-group coverage improves while review breadth and individual merge yield can decrease. One large product contributes about 69% of targeted coverage; removing that same product from both methods’ final metrics leaves gains of **1.63× / 1.28×**. [Complete policy comparison and concentration audit](reports/adaptive-review-study.md)

Expanded code-bridge search raises camera targeted coverage to 16,400 relationships, but notebook correct reviews fall from 404 to 309 and macro entity recall declines in both catalogs. It failed the predeclared promotion rule, so standard search remains recommended. The expanded fast-only baseline is also stronger than the standard fast baseline: 6,420 camera relationships versus 3,013. [All expanded comparisons](reports/expanded-adaptive-study.md)

With no target-label tuning, the frozen WDC pipeline found **508 correct camera matches in 512 reviews**, versus 489 for model-code ranking; on notebooks it found **402 versus 254**. The fast classifier was competitive at 504 and 391. These are offline simulations with perfect reviewer decisions, not merchant outcomes. [All methods, budgets and limitations](reports/transfer-study.md)

The browser release remains on v2. A reduced-range v3 candidate improved validation but reached only 71.24 browser-test F1 with more neural calls; its frozen policy and unfavorable result are retained in the [release comparison](reports/browser-release-decision.json).

The motivation comes from [Shopify's cross-store catalog engineering](https://shopify.engineering/catalog-clustering-part-ii): candidate retrieval, tiered pair scoring, and cluster decisions address different parts of the identity problem. This project implements those ideas at a laptop-sized scale using public benchmarks. Its exact-product labels differ from Shopify's product-and-variant grouping semantics. It is neither a Shopify integration nor a reproduction of their internal models.

[Three-minute demonstration guide](DEMO.md)

[Recompute the metrics or download exact inference artifacts](REPRODUCIBILITY.md)

## What is implemented

- **Retrieval:** BM25, frozen MiniLM embeddings, a supervised MiniLM encoder, FAISS HNSW, validation-selected reciprocal-rank fusion, and inexpensive candidate reranking. Each method is evaluated at the same output budget.
- **Matching:** symmetric hand-built product features with logistic/gradient-boosted classifiers, a jointly encoded transformer trained on observed product pairs, validation-only checkpoint/threshold selection, and a separate unseen-product protocol.
- **Graph inference:** conservative merges, code-conflict evidence, neural vetoes, deterministic verification queues, and complete rebuilds that can undo a mistaken merge. Impact-weighted and uncertainty-only policies share their candidate universe and decision rules.
- **Serving:** FastAPI, SQLite catalog revisions, content-and-model-keyed inference caches, optimistic concurrency, immutable cluster versions, and idempotent updates.
- **Evaluation:** official WDC splits; entity-disjoint ALASKA calibration/test catalogs; artifact and source hashes; matched-budget baselines; ablations; paired uncertainty estimates; actual inference timings separate from cached score replay.

```mermaid
flowchart LR
    A[Shopify CSV] --> B[Sparse candidate search]
    B --> C[Portable feature model]
    C --> D[Adaptive review queue]
    D --> E[Local RoBERTa refinement]
    E --> D
    D --> F[Human decisions]
    F --> G[Constraint graph and groups]
    G --> D
    G --> H[Saved workspace and CSV export]
```

This diagram describes the browser workflow. The 200,000-offer learned retriever and the earlier automatic graph builder are separate research experiments, available through the local Python service and evidence explorer.

## Results and interpretation

Models and thresholds were selected on validation only. Both WDC protocols were committed before their test evaluations (`9a4b414` and `246320e`); the committed source bytes match the frozen manifests. A subsequent integrity audit found exact development-pair repeats in the official WDC Block test file. The retrieval headline below excludes those pairs without retraining or changing rankings. The separate unseen-product test has no training/validation entity overlap.

| Experiment | Result | Baseline and scope |
|---|---:|---|
| Full-corpus hybrid retrieval | **92.60% recall@20** | **85.43%** for BM25: **+7.17 points**, 413 versus 381 of 446 positive pairs absent from both development files, searched against 200,000 offers |
| Top-five candidate reranking | **69.51% recall@5** | **56.05%** for BM25 on the same duplicate-free positive pairs |
| Unseen-product matching | **73.45% F1** | **57.87%** for the original GBDT baseline: **+15.58 percentage points**, 4,500 official test pairs, 500 test identities absent from training and validation |

The full official WDC Block test contains 133 development-pair repeats, including 54 positives. Its unfiltered hybrid recall@20 is 92.8% versus 84.4% for BM25. The frozen-model audit removes those pairs and retains 4,367 labeled pairs, including 446 positives; it does not claim that all remaining product entities are unseen. Its paired 95% interval for the recall@20 gain is **+4.04 to +10.31 points**. [Reproducible overlap audit](reports/wdc-overlap-audit.json)

The unseen-product result uses a fine-tuned 125M-parameter RoBERTa cross-encoder. Its average precision was **80.53% versus 58.55%** for the original GBDT baseline. A paired bootstrap over left-side product identities gave a 95% interval of **+12.11 to +19.40 F1 points**; shared right-side dependencies can remain. The later portable fast classifier is stronger at **60.24 F1 / 62.04 AP**. The released browser cascade still exceeds it by **12.79 F1 points**. [Original unseen test report](reports/unseen-test.json) · [Stronger portable baseline](reports/portable-classifier.json) · [Direct browser comparison](reports/browser-wasm-v2.json)

See [the ML study](reports/ml-study.md), [the graph study](reports/graph-study.md), and [the experimental protocol](PROTOCOL.md) for the complete comparisons.

On the held-out ALASKA monitor catalog, 64 neural verifications reduced false cross-source pairs from **435 to 87** relative to the identical unverified learned graph, while losing 16 true pairs. That is a useful intervention within that model, but it is not the strongest overall result: a model-number baseline produced only **14 false cross-source pairs** and **96.10% cross-source pair F1**. The proposed impact-priority policy did **not** outperform uncertainty-only verification at the primary 256-call budget. Both facts remain visible in the explorer.

Fresh inference at 256 verifications took **5.14 seconds**, versus **90.05 seconds** for all 36,627 candidate pairs: **17.52× faster**, with cross-source F1 of **93.09% versus 93.30%**. These are medians of three warmed graph rebuilds, including encoding, candidate generation, scoring and graph construction; they exclude model loading, HTTP and persistence. The exact-code baseline remained both faster (**2.13 seconds**) and stronger on this catalog. [Complete runtime breakdown](reports/graph-runtime.json)

The three WDC Block matching seeds achieved mean official-test F1 of **63.86%**, with **0.41-point** sample standard deviation; the stronger unseen-product matching result above uses the separately trained RoBERTa checkpoint. Index-only search latency excludes query encoding and should not be quoted as end-to-end API latency. Quality on officially judged pairs does not measure precision over every unjudged retrieval result.

## Controlled neural comparison

Nine runs compare plain RoBERTa, a Ditto deletion-MixDA adaptation, and an identifier-evidence prefix with the same examples, six epochs, optimizer and three paired seeds. Ditto uses an extra encoder pass, so this is not a compute-matched comparison or a reproduction of the full paper.

| Method | Mean test F1 | Sample SD |
|---|---:|---:|
| Plain RoBERTa | 72.55% | 0.87 points |
| Ditto MixDA adaptation | 73.85% | 1.32 points |
| Identifier evidence | 71.92% | 1.46 points |

Validation selected `roberta-41` at **73.56 test F1**. The predeclared validation-selected nine-model ensemble reached **74.20 F1 / 83.29 AP**, at nine forward passes. The identifier-prefix hypothesis did not improve F1. These results do not justify replacing the extensively audited single-model browser release. All seeds, thresholds, uncertainty intervals and unfavorable results are retained in [the controlled study](reports/controlled-study.md). The test was previously observed; this is a paired replication, not a blind discovery set.

## Comparison with an established tool

Dedupe 3.0.3 was trained on the same 19,835 pairs, with three title representations and thresholds selected on the same 1,569 strict unseen validation pairs. A separate job then evaluated the frozen settings on the same 4,500 test pairs. Validation selected the text configuration at **33.02 test F1** (string: 31.98; combined: 34.22). The released browser cascade reaches **73.03**, with a paired left-product-identity interval of **+36.34 to +43.64 F1 points** over the selected Dedupe model.

The portable feature baseline remains stronger than Dedupe here at **60.24 F1**, so the more demanding comparison for the browser model is still **+12.79 points**. This is fixed-pair scoring on difficult product text, not a benchmark of Dedupe's learned blocking, active learning, complete clustering workflow, or commercial service. The test had previously been observed, and three configurations are not exhaustive tuning. [All configurations, predictions and trained settings](reports/dedupe-study.md)

## Repairing noisy reviews

The largest uncovered weakness was error amplification: a mistaken human merge can connect many unrelated listings. The live app now audits confirmed merge bridges, previews the exact split, shows all affected members and candidate counterevidence, and repairs one decision while preserving unrelated reviews. Repairs persist across reload and can be undone. Audit computation runs in a worker.

A development-selected support heuristic, frozen before 20 evaluation noise seeds per catalog, removed **74.8% of false notebook relationships while retaining 99.6% of true relationships**. This uses **96 additional audit judgments after 512 initial reviews**, at 3% independent synthetic reviewer error. It beats random and score-only audits on paired intervals, but does **not** establish a win over impact-only auditing. Camera gains are not reliable, and the cross-category promotion rule failed. Impact remains the live default; support ranking is explicitly experimental. Sensitivity tests at 1% and 5% error preserve the mixed result.

[Complete repair study and uncertainty](reports/repair-study.md) · [Raw-trace audit](scripts/audit_repair.py) · [Comparison with established tools and research](reports/tool-comparison.md)

Queue computation is **1.78–4.52x faster** across 18 fixed snapshot/mode comparisons with identical complete orders. Exact graph-audit aggregation is **10.20x faster on a synthetic 1,000-node chain** and 1.62x on a synthetic 5,000-node balanced tree; shallow real cases have small setup overhead instead of a speedup. These are Node computation timings, not neural or page-load speedups. The full 5,000-node / 50,000-candidate synthetic chain also completed in the actual browser worker in **3.24 seconds roundtrip**, with the interface responding during computation. [Every case and the rejected optimization](reports/review-performance.md)

## Cross-domain repair with correlated mistakes

The repair workflow now asks alternative listing questions across a confirmed merge, using paths that share only that merge. It can seek an extra confirmation when answers disagree. The browser shows the same alternative questions and preserves explicit manual control over every split.

The candidate and strongest development baseline were frozen in `b701d8a` before 180 evaluation scenarios: three domains, three error mechanisms, and 20 new seeds. The comparison includes 40 direct-audit baselines, including sequential and conservative confirmation at the same judgment cap. Monitors were reserved for repair-policy transfer. A separate identity-wide misconception diagnostic tests the boundary where changing aliases supplies no new evidence.

Under persistent pair-content misconceptions, the frozen candidate leaves **2,572 false relationships versus 7,858** for the development-selected strongest baseline: **67.3% fewer**, retaining **99.991%** of initially correct relationships. The stratified paired 95% interval is **2,309 to 8,711 fewer false relationships**, with Holm-adjusted p = **0.0003**. Even the post-hoc best direct baseline in each domain leaves 7,671 false relationships; the candidate leaves **66.5% fewer**. This post-hoc comparison is descriptive, not deployment selection.

The improvement is strongest on notebooks and monitors; the camera-only interval does not establish superiority. The source-pair error scenario shows 31.0% fewer false pairs overall, but its interval includes zero. Under independent errors, monitors regress from 17 to 47 false pairs, and one notebook seed retains only 93.36% of its initially correct relationships. Identity-wide misconceptions produce no improvement. The strict promotion rule therefore fails, and the candidate remains experimental. A subsequent external-anchor hypothesis also failed its development gate and was not deployed.

[Final comparison and all uncertainty](reports/repair-correlated-study.md) · [Disjoint-path mechanism and failed iterations](reports/disjoint-repair-design.md) · [Frozen protocol](reports/repair-correlated-protocol-v4.json) · [Raw-trace audit](scripts/audit_correlated_repair.py)


The **fresh-seed follow-up** independently repeats the previous pair-shared comparison: **46.8% fewer false relationships** (10,324 to 5,490), **100% initial true-pair retention**, paired 95% interval **1,530 to 8,325 fewer**, secondary Holm-adjusted **p = 0.0093**. This is a replication on new simulated error seeds in the same three catalogs, not new merchants. The result is smaller than the original 67.3% gain and supports the same narrow error mechanism; source-shared superiority still fails.

The same follow-up tested 12 conservative confirmation variants against 50 prior configurations. Its selected candidate failed to improve on the previous best in fresh evaluation, so it is not presented as an accuracy advance. The live guided cross-check now stops on a matching answer instead of letting mixed answers support a cut; split actions remain explicit and reversible. [All fresh results and rejected candidates](reports/repair-veto-study.md) · [Reproducible follow-up](https://github.com/influxtion/cataloggraph/releases/tag/evidence-v4)

## Resume wording

- Built CatalogGraph, a product identity ML service over **200,000 offers**; trained a supervised bi-encoder and hybrid retrieval pipeline that improved **recall@20 from 85.43% to 92.60%** on a development-pair-disjoint WDC audit.
- Fine-tuned and deployed a **125M-parameter RoBERTa** matcher locally in the browser; achieved **73.03 F1 versus 60.24** for the portable feature baseline on 4,500 unseen-product pairs while skipping **59.8% of neural calls**; added Shopify CSV review, editable groups, undo, and export.

- Designed a constraint-aware adaptive review policy that recovered **4.66× / 2.68× more same-product relationships** on camera / notebook catalogs within the standard candidate pool at fixed review and neural-call budgets in offline perfect-feedback replay; shipped the same queue logic in the live app.

Use the linked reports to explain the datasets and metric definitions. These claims describe this project and these public benchmarks.

## Design decisions worth examining

**Retrieval and matching need different models.** Independent embeddings can be indexed once and searched cheaply. A cross-encoder attends jointly to two titles and can notice an identity-changing suffix, but applying it to all one billion possible WDC query/reference pairs would be impractical. Candidate recall is an upper bound on what the later pair scorer can recover directly.

**Training negatives must be known negatives.** The retrieval loss compares a positive with the hardest explicitly judged negative for the same query. It never assumes that a different listing in the batch is a different product. The loss combines binary supervision on cosine scores with a differentiable ranking margin.

**Pair decisions are not transitive.** One bad edge can join two large product groups under connected components. The graph builder examines crossing evidence and can veto a merge; a later rebuild can undo an earlier join. The earlier automatic-graph study uses a static verification queue. The browser review workflow now adapts its query and review priorities after every human decision, with separately reported bounded-budget comparisons.

**A strong baseline can change the conclusion.** Reliable model codes work exceptionally well on monitors. Their strong cross-source result coexists with more within-source errors, so the report includes both cross-source and all-pair metrics. The proposed impact priority did not beat uncertainty alone; that finding limits the research claim without changing the measured retrieval and serving results.

## Run the explorer

The public browser workspace needs no account or local API. First use downloads approximately 120 MiB of weights. Its CSV workflow accepts up to 5,000 listings; it does not modify a Shopify store.

To run the same live app locally, install Node.js 22 and Python, then:

```powershell
gh release download browser-v0.2 --repo influxtion/cataloggraph --pattern browser-models-v0.2.zip
python -m zipfile -e browser-models-v0.2.zip web/dist
cd web
npm ci
npm test
npm run build
cd ..
python -m http.server 4173 --bind 127.0.0.1 --directory web/dist
```

Open `http://127.0.0.1:4173/review.html`. The release asset can also be downloaded manually. Its SHA-256 is recorded in [the release manifest](reports/browser-release.json); the worker checks every weight chunk before inference. The runtime comparison at `/parity.html` shows numerical differences against native ONNX on eight validation fixtures. Full tokenizer parity checks and the browser workflow tests run in CI. Native and WebAssembly quantized kernels need not produce identical scores.

On the prepared Windows checkout, run `./run_local.ps1` to start the existing Python environment, then open `http://127.0.0.1:8000/explorer/`. This starts live inference and full-corpus search with the local artifacts.

The recorded explorer requires only Python and contains the small illustrated examples and aggregate reports:

```powershell
python -m http.server 4173 --bind 127.0.0.1 --directory web/dist
```

Open `http://127.0.0.1:4173/` for the research explorer. Its recorded results are explicitly labeled. The explorer's full-corpus search and automatic graph rebuilds use the local API; the separate browser review workspace runs its own model locally.

## Install the ML service

Tested on Python 3.12, Windows, an RTX 4060 Laptop GPU with 8 GiB VRAM, and 16 GiB system RAM. GPU training ran locally; no paid API or cloud training was used. CPU inference is supported, but the training measurements are GPU measurements.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-tested.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

For CPU-only installation replace `cu124` with `cpu`. Linux uses `source .venv/bin/activate`; the remaining Python commands are the same. The pinned wheel commands come from [PyTorch's versioned installation instructions](https://pytorch.org/get-started/previous-versions/). `requirements-tested.txt` pins direct dependencies; it is not a transitive dependency lock for every platform.

After reproducing or restoring the model artifacts:

```powershell
python -m uvicorn cataloggraph.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/explorer/` for the same-origin live explorer and `/docs` for the OpenAPI interface. Start the server from the repository root, or set `CATALOGGRAPH_ROOT`. The database location is configurable through `CATALOGGRAPH_DB`.

To see an edit undo a merge with real model inference, run `python scripts/demo_workflow.py`. The example starts from a temporary empty catalog and records the cluster versions, cache hits, hardware and model hashes in `reports/service-smoke.json`.

## Reproduce the experiments

Raw data and model weights are deliberately excluded from Git. Downloads are pinned by SHA-256. Start from the project root with the package installed, then create a new run directory before training. Reproducing a stochastic fit can change the selected checkpoint and resulting metrics; the committed report describes the specific hashed artifacts used for this run.

```powershell
# Keep the published weights and reports intact. Choose a new name for each run.
$catalogGraphSource = (Get-Location).Path
New-Item -ItemType Directory experiments/reproduction | Out-Null
Set-Location experiments/reproduction

# Download WDC Block and ALASKA; audit and partition ALASKA.
cataloggraph prepare

# Original WDC checkpoint used for the frozen ALASKA transfer study.
cataloggraph train --protocol transfer --seed 17
cataloggraph export graph-vectors
python -m cataloggraph.graph_candidates --split calibration
python -m cataloggraph.graph_candidates --split test
cataloggraph export graph-scores
python -m cataloggraph.graph_benchmark calibrate
python -m cataloggraph.graph_benchmark test
python -m cataloggraph.graph_runtime --repeats 3
python -m cataloggraph.graph_score_audit
python "$catalogGraphSource/scripts/plot_graph_results.py"

# Full-corpus retrieval and WDC matching.
cataloggraph train --protocol encoder --seed 17
cataloggraph index lexical
cataloggraph index dense
cataloggraph index trained
cataloggraph index rerank
cataloggraph train --protocol wdc --seed 17
cataloggraph train --protocol wdc --seed 41
cataloggraph train --protocol wdc --seed 73
cataloggraph freeze wdc
cataloggraph evaluate wdc
cataloggraph audit wdc
python "$catalogGraphSource/scripts/audit_wdc_overlap.py"

# Entity-unseen protocol uses separate data and weights.
cataloggraph train --protocol unseen --seed 17
cataloggraph train --protocol unseen-roberta --seed 17
cataloggraph freeze unseen
cataloggraph evaluate unseen
cataloggraph audit unseen

python -m cataloggraph.study
python "$catalogGraphSource/scripts/export_demo.py" --root . --output explorer-data.json
Set-Location $catalogGraphSource
```

Retain development/test separation and compare each run's frozen manifest. `cataloggraph --run-dir PATH ...` is an alternative to changing directories for individual CLI commands. The graph calibration command produces its own frozen protocol; the graph runtime checks that live model execution recreates the offline partitions. The graph uses character TF-IDF plus dense candidates; WDC retrieval uses BM25 plus dense candidates. The service defaults to the repository-root artifacts; set `CATALOGGRAPH_ROOT` to serve a different run.

To package the generated weights, indexes, data and probability caches for a local handoff, run `python scripts/bundle_artifacts.py` from the repository root. It creates `artifacts/cataloggraph-runtime.zip` and a manifest with file hashes. Restore that trusted archive at a source checkout's root using `python -m zipfile -e <archive-path> .`. Keep these large upstream artifacts separate from the source repository.

## Serving semantics

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness and available artifacts |
| `GET /search?q=…&k=5` | Retrieve up to 100 WDC reference offers with frozen or fine-tuned MiniLM and HNSW. Returns cosine similarity and separate encoder, index search and service timings. |
| `POST /match` | Score two listings with `fast` or `cross` |
| `PUT /catalog` | Idempotent batch upsert with optional expected revision |
| `GET /catalog` | Paginated listing inspection |
| `POST /catalog/rebuild` | Build and atomically publish a cluster snapshot |
| `GET /catalog/clusters` | Read the active or a historical cluster version |

Updating a listing makes the previous active snapshot stale. A rebuild may split an old cluster; historical versions remain inspectable. A concurrent catalog edit prevents publishing a stale rebuild. Pair-cache keys include canonical text content and model identity, so reversing a pair reuses evidence while changing its content invalidates it. Logical verification requests and actual uncached neural evaluations are reported separately.

Live pair scoring and graph rebuilds use `models/fast.joblib` and `models/cross`, the original WDC-trained transfer checkpoints paired with the frozen ALASKA calibration. The later `models/wdc17`/`wdc41`/`wdc73` and entity-unseen checkpoints belong to the separately reported pair experiments. Their headline metrics should not be attributed to the live graph matcher.

Full-corpus search loads the pinned WDC archive, the reference row map, and the frozen dense index on its first request. Prepare these with `cataloggraph prepare` and `cataloggraph index dense`. Select `Local API` in the explorer to search by title. Set `CATALOGGRAPH_DEVICE=cpu` to run neural inference on CPU. The default search family is `frozen`. To serve the trained bi-encoder, run `cataloggraph train --protocol encoder` and `cataloggraph index trained`, then set `$env:CATALOGGRAPH_SEARCH_ENCODER = "trained"` before starting the API. The service verifies that the encoder weights match the learned index manifest and includes both identities in responses. An optional `CATALOGGRAPH_EXPLORER_ORIGIN` permits a specific hosted explorer to call local search and pair scoring.

The trained encoder learned from full listing pairs containing titles, brands and descriptions. For the short free-text search `Canon EOS Rebel camera`, its top result was a Fresh ’n Rebel selfie stick. The default frozen encoder returned a Canon EOS Rebel SL3 kit on the same search. Held-out retrieval recall describes the listing-to-listing task.

The demonstration catalog rebuild is intentionally capped at 2,000 listings because it constructs exact local neighbor graphs. The 200,000-item HNSW retrieval benchmark is a separate scaling result, not a claim that graph rebuilding scales to 200,000 or billions of listings. The service is intended for local research use, not exposed multi-tenant production hosting.

## Repository map

| Location | Contents |
|---|---|
| `src/cataloggraph/data.py`, `unseen.py` | Checksum-pinned data and split audits |
| `models.py`, `train.py`, `encoder_train.py` | Features, scorer interfaces, supervised fitting |
| `retrieval.py`, `rerank.py`, `benchmark.py` | Full-corpus ranking, freezing, held-out evaluation |
| `graph*.py` | Candidate graphs, merge decisions, metrics, experiments and timing |
| `api.py`, `servingsearch.py`, `servingstore.py` | Local API, full-corpus vector search, versioned SQLite snapshots and pair cache |
| `tests/` | Inference, graph-budget, metric, cache and catalog invariants |
| `reports/` | Protocols, results, audits and figures |
| `web/src/`, `web/dist/` | Browser inference worker, catalog review workflow, and research explorer |

## Data and research credits

- [WDC Block](https://webdatacommons.org/largescaleproductcorpus/wdc-block/) supplies the 5,000-query / 200,000-reference corpus and official pair splits.
- [WDC Products](https://webdatacommons.org/largescaleproductcorpus/wdc-products/) supplies the unseen-product evaluation. WDC Block derives from this family; they are not independent datasets.
- [ALASKA](https://github.com/merialdo/research.alaska) supplies independently collected monitor listings and identity annotations. The data audit removes exact duplicate annotations and ambiguous identities before partitioning.
- [SC-Block](https://arxiv.org/abs/2303.03132) motivates learned blocking. CatalogGraph uses observed-pair losses and is not an exact SC-Block reproduction.
- [Ditto](https://arxiv.org/abs/2004.00584) motivates joint transformer matching. The original graph transfer model uses MiniLM; the stronger unseen-product model uses RoBERTa. The controlled comparison reimplements Ditto's deletion MixDA with a shared RoBERTa backbone and training budget; it is an adaptation, not an exact reproduction of the paper's training schedule.

All metrics are public-benchmark measurements. No Shopify merchant data, revenue lift, production traffic, or industry-leading performance is claimed. Downloaded datasets and pretrained models retain their upstream terms; the project does not relicense them.
