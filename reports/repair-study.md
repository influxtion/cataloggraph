# Auditing noisy catalog reviews

The initial workflow makes 512 judgements with at most 512 neural calls. Each selected pair receives a persistent synthetic label error with probability 3%. The audit then spends up to **96 additional judgements**: three independent secondary reviewers per selected merge bridge, majority vote, at the same 3% individual error rate. Every audit method starts from the exact same reviewed graph and uses the same deterministic per-pair secondary votes. No new neural inference is allowed.

This assumes independent secondary reviewers. Asking the same mistaken person three times does not provide this protection. Synthetic reviewer noise, already observed ALASKA categories, and public exact-product labels do not establish merchant performance.

## Development and frozen selection

The original confidence/impact and counterevidence heuristics did not reliably find development errors. A second development-only revision added alternate-content support. The selected policy is **support-risk**, frozen in commit `006a895` before any evaluation seed ran. Twenty different noise seeds per category evaluate that fixed choice; these are independent noise realizations, not independent datasets. No method is selected using these evaluation scores.

## Primary comparison: 3% reviewer error

Pooled counts across 20 runs per catalog, at 96 additional judgements per run. True-pair retention compares each method with its own initial graph. A false relationship is an unordered pair of different gold entities placed in the same predicted group.

| Catalog | Audit policy | False relationships | True-pair retention | Pair precision | Macro entity recall |
|---|---|---:|---:|---:|---:|
| Camera | random | 3,596 | 99.96% | 98.56% | 4.30% |
| Camera | score | 3,199 | 99.94% | 98.72% | 4.30% |
| Camera | impact | 1,867 | 99.70% | 99.25% | 4.30% |
| Camera | risk | 1,497 | 99.65% | 99.39% | 4.30% |
| Camera | witness-risk | 1,867 | 99.70% | 99.25% | 4.30% |
| Camera | support-risk (selected) | 1,867 | 99.95% | 99.25% | 4.30% |
| Camera | witness-support | 1,867 | 99.95% | 99.25% | 4.30% |
| Notebook | random | 9,459 | 99.99% | 91.29% | 20.93% |
| Notebook | score | 6,483 | 99.60% | 93.84% | 20.91% |
| Notebook | impact | 2,826 | 99.26% | 97.21% | 20.92% |
| Notebook | risk | 3,545 | 99.17% | 96.52% | 20.91% |
| Notebook | witness-risk | 3,313 | 99.26% | 96.74% | 20.92% |
| Notebook | support-risk (selected) | 2,485 | 99.60% | 97.55% | 20.93% |
| Notebook | witness-support | 2,750 | 99.60% | 97.29% | 20.93% |

## Promotion rule and uncertainty

**The fixed promotion rule failed.** The experimental policy is not promoted as a universally better default.

The rule requires at least 95% true-pair retention and positive lower bounds for fewer false relationships versus both random and score-only audits in both categories. Impact-only is also reported. Intervals below bootstrap the 20 paired noise seeds 10,000 times; they quantify noise-realization variation, not uncertainty across unseen catalogs.

| Catalog | Comparison | Mean fewer false relationships per run | Paired 95% interval |
|---|---|---:|---|
| Camera | selected vs random | 86.45 | [-2.70, 262.20] |
| Camera | selected vs score | 66.60 | [-43.50, 257.60] |
| Camera | selected vs impact | 0.00 | [0.00, 0.00] |
| Notebook | selected vs random | 348.70 | [169.80, 547.55] |
| Notebook | selected vs score | 199.90 | [77.05, 340.60] |
| Notebook | selected vs impact | 17.05 | [-26.30, 58.90] |

## Live repair workflow

The application exposes auditable merge bridges, exact split sizes, candidate counterevidence, and every member on each side. A person can replace one mistaken merge with a cannot-link constraint while preserving unrelated reviews, then undo the repair. Model scores never split groups automatically. The live UI is a manual review tool; it does not supply the three independent reviewers assumed by this experiment.

## Reproduce

Run `node bench/repair-review.mjs camera evaluation` and the notebook equivalent from `web/` after restoring the data and native score caches. `scripts/report_repair.py` verifies the run counts and computes the fixed comparisons. The selection file and all raw per-run results remain in `reports/`; traces and initial states are included in the repair evidence release.

[Initial protocol](repair-protocol.json) · [Development revision](repair-protocol-v2.json) · [Frozen selection](repair-selection.json) · [Machine-readable summary](repair-study.json)


## Sensitivity at 1% and 5% error

Five new paired noise seeds per rate and catalog. These are sensitivity checks, not a replacement primary test. The selected policy remains fixed.

| Catalog | Noise | Initial false pairs | Selected false pairs | Random | Score | Impact | Selected true-pair retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| Camera | 1% | 0 | 0 | 0 | 0 | 0 | 100.00% |
| Camera | 5% | 172 | 172 | 172 | 135 | 172 | 100.00% |
| Notebook | 1% | 104 | 104 | 77 | 104 | 104 | 100.00% |
| Notebook | 5% | 2,409 | 479 | 1,920 | 1,985 | 893 | 96.12% |

At 1% noise, the selected policy does not improve the notebook graph; random audits do better on these five seeds. At 5%, it removes 80.1% of notebook false pairs, but leaves camera contamination unchanged. This reinforces the domain-dependent result and the failed promotion decision.
