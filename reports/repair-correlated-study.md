# Repair under correlated reviewer mistakes

Frozen candidate: **identifier-impact/diverse**. Development-selected strongest baseline: **identifier-impact/confirmed**. Promotion rule passed: **False**.

Each method receives the same initial graph, at most 512 revealed neural calls, and 96 additional judgments. Three noise mechanisms have 3% marginal error: independent errors, 2% persistent pair-content misconceptions plus residual independent noise, and 2% persistent source-pair misconceptions plus residual noise.

| Domain / error model | Baseline false pairs | Candidate false pairs | Fewer (%) | Candidate true-pair retention | Paired 95% interval, fewer false pairs |
|---|---:|---:|---:|---:|---|
| camera/independent | 128 | 128 | 0.0% | 100.00% | 0.0 to 0.0 |
| camera/pair-shared | 693 | 598 | 13.7% | 100.00% | 0.0 to 245.0 |
| camera/source-shared | 864 | 807 | 6.6% | 100.00% | 0.0 to 171.0 |
| notebook/independent | 1,338 | 882 | 34.1% | 99.69% | -259.0 to 1459.0 |
| notebook/pair-shared | 5,119 | 1,209 | 76.4% | 99.97% | 1089.0 to 7150.1 |
| notebook/source-shared | 721 | 456 | 36.8% | 100.00% | -255.0 to 1050.0 |
| monitor/independent | 17 | 47 | -176.5% | 100.00% | -86.0 to 0.0 |
| monitor/pair-shared | 2,046 | 765 | 62.6% | 100.00% | 465.0 to 2280.0 |
| monitor/source-shared | 345 | 68 | 80.3% | 100.00% | 0.0 to 735.0 |

## Identity-wide misconception negative control

Additional descriptive negative control, five seeds per domain, frozen separately at 85da855 before its outcomes. Errors follow gold-identity pairs across aliases and sources; labels are used only by the simulator. No superiority claim from this small diagnostic.

| Domain | Baseline false pairs | Candidate false pairs | Candidate true-pair retention |
|---|---:|---:|---:|
| camera | 47 | 47 | 100.00% |
| notebook | 1,286 | 1,286 | 100.00% |
| monitor | 272 | 272 | 100.00% |

This condition tests the limit of evidence diversification: changing listing aliases does not create independent evidence when the misconception follows the underlying product identities. All diagnostic outcomes remain visible.

## Stronger comparisons and limitations

The JSON report includes every baseline and a deliberately demanding post-hoc best baseline for each domain/error cell. This latter comparator is selected using evaluation outcomes and is descriptive, not deployable selection. Negative results are retained.

Camera and notebook were used for development; monitor was reserved for repair transfer evaluation, although earlier project graph studies used that dataset. No model or threshold was fitted on repair evaluation labels. Simulation seeds are independent replicates, not additional real datasets. Shared source mistakes are a stress model, not an empirically measured human error distribution.

10,000 paired bootstrap replicates, stratified by category, over simulation seeds; paired sign-flip one-sided tests with Holm correction across three noise modes. These intervals do not represent unseen merchants or humans.

Question selection with noisy crowds is established research: [PERC](https://arxiv.org/abs/1701.08288) and [fault-tolerant ER](https://arxiv.org/abs/1512.00537). This experiment does not establish a head-to-head advantage over those algorithms.
