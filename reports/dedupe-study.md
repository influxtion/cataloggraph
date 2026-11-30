# Matched-data Dedupe comparison

Dedupe 3.0.3 was trained through its public API on the identical 19,835 training pairs. Three title representations were selected by average precision on 1,569 strict unseen validation pairs; each decision threshold maximized validation F1. A separate job evaluated the frozen settings on all 4,500 test pairs, including 500 positives. The test had been observed in earlier project work.

| Model | Test F1 | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|
| Dedupe string | 31.98% | 20.21% | 76.60% | 23.56% |
| Dedupe text (validation-selected) | 33.02% | 24.10% | 52.40% | 25.71% |
| Dedupe combined | 34.22% | 21.80% | 79.60% | 25.52% |
| Portable feature classifier | 60.24% | 55.69% | 65.60% | 62.04% |
| Released browser cascade | 73.03% | 71.16% | 75.00% | 78.21% |

Browser minus validation-selected Dedupe: **+40.01 F1 points**, paired 95% interval **[+36.34, +43.64]** from 10,000 left-product-identity resamples. Right-side dependencies can remain.

This is a fixed-pair scoring comparison. It does not compare learned blocking, active label acquisition, complete catalog clustering, infrastructure cost or the commercial Dedupe.io product. Dedupe targets structured record linkage; these difficult product titles favor different representations. Three configurations are not exhaustive tuning. No claim of superiority across workloads follows.

Dedupe scores were produced on a GitHub-hosted Linux CPU runner. Browser scores were produced locally in WebAssembly; their timings are not hardware-matched and are not compared. All configurations, settings hashes, validation selections and predictions are retained.

[Protocol](dedupe-protocol.json) · [Raw report](dedupe-comparison.json) · [Dedupe API](https://docs.dedupe.io/en/latest/API-documentation.html)

An earlier sequential 30-minute run completed string/text validation but timed out during combined training. All three unchanged configurations were rerun as separate jobs, selected on validation, then tested in a separate dependent job.

[Completed workflow and frozen source](https://github.com/influxtion/cataloggraph/actions/runs/46342198213)
