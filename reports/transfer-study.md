# Cross-category review ranking

The frozen WDC-trained pipeline transfers usefully to ALASKA cameras and notebooks. At 512 nonredundant reviews, it finds 508 correct camera merges and 402 notebook merges. Model-code ranking finds 489 and 254; the fast classifier finds 504 and 391. The learned classifier provides most of the gain over model codes, while neural refinement adds a smaller improvement at this budget. At 64 notebook reviews, the fast classifier actually wins, 55 versus 52.

| Category / method | Correct / 64 reviews | Correct / 128 | Correct / 256 | Correct / 512 | Candidate AP |
|---|---:|---:|---:|---:|---:|
| Camera / BM25 | 18 | 18 | 21 | 87 | 53.06% |
| Camera / model code | 62 | 125 | 245 | 489 | 80.79% |
| Camera / fast classifier | 63 | 125 | 252 | 504 | 95.51% |
| Camera / neural cascade | 63 | 127 | 253 | 508 | 95.62% |
| Notebook / BM25 | 51 | 81 | 122 | 189 | 41.22% |
| Notebook / model code | 54 | 99 | 174 | 254 | 48.89% |
| Notebook / fast classifier | 55 | 110 | 217 | 391 | 73.56% |
| Notebook / neural cascade | 52 | 114 | 223 | 402 | 73.36% |

![All ranking methods and budgets](figures/transfer-review.png)

## Fixed protocol

Data comes from ALASKA revision `fb452aef32cd648eae4bcbdc984789b7f6f07960`. The preparation script verifies archive SHA-256 values, audits ambiguous and missing labels, and retains all labeled records: 3,865 camera listings / 103 identities and 1,143 notebook listings / 208 identities. Both audits found no ambiguous identities, missing records, or duplicate assignments.

The unmodified browser candidate generator produces 32,133 camera pairs and 9,254 notebook pairs using top-12 sparse BM25 retrieval. Every method ranks the same pool. The four methods and budgets were declared before scoring. Model weights and the gate threshold were selected on WDC, with no calibration or training on ALASKA camera/notebook labels. The neural arm is the native ONNX INT8 v2 model, SHA-256 `7d8b261950da45271acbd4708850ca856d3740f96754cb31b25b1b322a18aace`, with gate threshold `0.12490004106331867`.

The simulation asks a perfect reviewer whether a pair matches. A confirmed match joins two components; later questions within that component are skipped. Methods sort by their own score, then BM25 score, then deterministic edge key. This is an offline review-budget simulation, not a user study or autonomous cluster accuracy. BM25 scores from different queries are not calibrated; model-code and learned baselines are included to avoid depending only on that weak global ordering.

## Coverage is still limited

The candidate pool contains only 12.45% of all camera positive pairs directly, and confirmed groups at 512 neural-ranked reviews recover 2.90% of all camera positive pairs through transitivity. For notebooks, the latter figure is 11.21%. High review yield does not mean that the entire catalog has been deduplicated.

An oracle that reviews every candidate perfectly could recover at most 87.76% of camera positive pairs and 95.76% of notebook positive pairs through transitivity. Only 25/103 camera identities and 184/208 notebook identities are fully connected in the candidate graph. These are upper bounds, not achieved model results. Improving blocking on fragmented camera identities is an identifiable remaining problem.

## Reproduce

Run from the repository root with the project's Python environment and browser dependencies installed:

```powershell
python scripts/prepare_transfer_catalogs.py
cd web
node bench/transfer-candidates.mjs
cd ..
python scripts/evaluate_transfer_review.py
python scripts/audit_transfer_connectivity.py
python scripts/plot_transfer_results.py
```

The evaluation requires the published v2 browser model assembled as `artifacts/onnx/accurate-v2/model-int8-channel.onnx`, the original tokenizer, and the portable gate from the training workflow. Native inference uses two CPU threads and can resume cached scores. See [complete ranking results](transfer-review.json), [connectivity ceilings](transfer-connectivity.json), [camera provenance](transfer-camera-data.json), and [notebook provenance](transfer-notebook-data.json).

## Subsequent adaptive workflow

The original rankings above are retained. The later [adaptive review study](adaptive-review-study.md) propagates negative decisions, selects neural queries using confirmed group sizes, and compares policies under explicit neural-call caps. Its relationship-coverage metrics and perfect-feedback assumptions are reported separately.
