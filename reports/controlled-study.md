# Controlled neural comparison

The checkpoint selected by validation average precision was **roberta-41**, with **73.56% test F1** and **79.76% test AP**. The validation-selected **all_nine** ensemble achieved **74.20% F1**, requiring 9 model passes. These research models are separate from the deployed INT8 browser model.

All nine runs used the same pretrained RoBERTa backbone, 19,835 training pairs, six epochs, optimizer, paired seeds 17/41/73, canonical pair orientation, and a 192-token limit. Checkpoints maximize AP on 1,569 validation pairs whose product identities are absent from training. Thresholds maximize F1 on that validation set. The test has 4,500 pairs and 500 positives with identities absent from both training and validation. It was previously observed in the project: this is a controlled replication, not a new blind test.

The identifier arm prepends shared and per-listing alphanumeric title tokens; it uses no target labels, external product lookup, or additional training examples. The Ditto arm interpolates CLS representations of original and deletion-augmented inputs with Beta(0.8, 0.8) weights, following the [authors’ implementation](https://github.com/megagonlabs/ditto/blob/master/ditto_light/ditto.py). It uses two encoder passes, so equal examples and epochs do not mean equal compute. This adaptation omits the full paper’s training schedule and other enhancements. It is not a claim to reproduce or beat published Ditto results.

## All seeds

| Method | Seed | Validation AP | Test F1 | Test AP | Training minutes |
|---|---:|---:|---:|---:|---:|
| Plain RoBERTa | 17 | 81.84% | 72.04% | 78.55% | 20.5 |
| Plain RoBERTa | 41 | 83.33% | 73.56% | 79.76% | 20.1 |
| Plain RoBERTa | 73 | 82.99% | 72.04% | 80.36% | 20.0 |
| Ditto deletion-MixDA adaptation | 17 | 82.62% | 73.46% | 79.21% | 33.2 |
| Ditto deletion-MixDA adaptation | 41 | 80.41% | 72.78% | 80.38% | 33.9 |
| Ditto deletion-MixDA adaptation | 73 | 82.13% | 75.33% | 78.44% | 33.4 |
| Identifier evidence prefix | 17 | 81.73% | 71.20% | 79.04% | 20.1 |
| Identifier evidence prefix | 41 | 82.36% | 70.95% | 80.55% | 19.4 |
| Identifier evidence prefix | 73 | 81.38% | 73.59% | 80.37% | 19.4 |

| Method | Mean F1 | Sample SD | Mean AP |
|---|---:|---:|---:|
| Plain RoBERTa | 72.55% | 0.87 points | 79.56% |
| Ditto deletion-MixDA adaptation | 73.85% | 1.32 points | 79.34% |
| Identifier evidence prefix | 71.92% | 1.46 points | 79.99% |

Three seeds give a limited estimate of training variability. They do not establish population-level significance. The fixed seed-17 comparisons below use 2,000 paired bootstrap resamples over left-side product identities; shared right-side identities can retain dependence.

| Identifier arm compared with | F1 delta | Paired 95% interval |
|---|---:|---:|
| Plain RoBERTa | -0.84 points | [-2.96, +1.31] |
| Ditto deletion-MixDA adaptation | -2.26 points | [-4.54, +0.07] |

## Predeclared probability ensembles

These arithmetic probability means and the validation-AP selection rule were fixed before the new test predictions were computed. Every ensemble is shown, including those that were not selected. More model passes incur additional inference cost.

| Ensemble | Validation AP | Test F1 | Test AP | Model passes |
|---|---:|---:|---:|---:|
| roberta | 84.17% | 75.09% | 80.84% | 3 |
| ditto | 83.19% | 73.79% | 82.26% | 3 |
| identifier | 82.73% | 73.74% | 81.70% | 3 |
| all_nine | 84.49% | 74.20% | 83.29% | 9 |

All nine runs consumed 3.66 measured training hours on the local RTX 4060 Laptop GPU. Cloud training spend was $0. This excludes the earlier retrieval and deployed-browser training runs, evaluation, and artifact transfer.

## Reproduce

```sh
python -m cataloggraph.controlled train
python scripts/train_identifier.py
python scripts/evaluate_controlled.py
python scripts/report_controlled.py
```

Use a separate checkout/run directory to avoid overwriting the published experiment. [All trained checkpoints](https://github.com/influxtion/cataloggraph/releases/tag/controlled-checkpoints-v1) are published with [SHA-256 manifests](controlled-artifacts.json). The numerical evidence release includes predictions, selection records and training histories. [Machine-readable results](controlled-neural.json) retain confusion counts and every threshold.
