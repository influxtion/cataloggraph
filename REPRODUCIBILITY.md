# Reproduce the evidence

## Inspect the application

The [live workspace](https://influxtion.github.io/cataloggraph/review.html) runs the actual model on your device. It needs no account, GPU, API key, or Python environment. The browser weights and tokenizer are available in the [versioned browser release](https://github.com/influxtion/cataloggraph/releases/tag/browser-v0.2).

## Recompute the published metrics without training

Clone this repository and work from its root. Download `cataloggraph-evidence-v1.zip` from the [numerical evidence release](https://github.com/influxtion/cataloggraph/releases/tag/evidence-v1). Its expected hash is in [reports/evidence-release.json](reports/evidence-release.json). The archive contains predictions, benchmark label vectors, frozen selections, training histories, replay outputs and a per-file SHA-256 manifest. It contains no model weights or Python environment.

```sh
gh release download evidence-v1 --repo influxtion/cataloggraph --pattern cataloggraph-evidence-v1.zip
python -m zipfile -e cataloggraph-evidence-v1.zip .
python -m pip install numpy==2.4.6 scikit-learn==1.9.0
python -m pip install -e . --no-deps
python scripts/audit_evidence.py --raw
```

Use a fresh checkout: extracting the evidence restores the published report files and experiment selections. The audit recomputes confusion counts, F1 and AP from saved scores; verifies all nine research runs and four ensembles; checks validation-based selection, three-seed means and standard deviations; and checks review-call caps, per-entity relationship totals, concentration shares and runtime ratios. It does not rerun neural inference or establish that a new training run will produce identical weights.

The lighter `python scripts/audit_evidence.py` checks the committed report arithmetic and replay invariants using only Python’s standard library. This also runs in CI.

## Rerun algorithms or inference

Install the full tested environment in the [README](README.md). Source archives are pinned by SHA-256 and must be downloaded from their upstream datasets. Keep experiments in a separate checkout to preserve the recorded run.

- [Adaptive review](reports/adaptive-review-study.md): prepare the camera and notebook catalog records, extract the numerical evidence, then replay the shared JavaScript queue with the saved native score vectors. This requires Node and the browser dependencies, but no GPU. The fixed exploration follow-up and [expanded-search combination](reports/expanded-adaptive-study.md) are also retained.
- [Controlled models](reports/controlled-study.md): rerun three methods across seeds 17, 41 and 73, or use the [published checkpoints](https://github.com/influxtion/cataloggraph/releases/tag/controlled-checkpoints-v1). Each checkpoint has a [SHA-256 and size record](reports/controlled-artifacts.json). Checkpoints are PyTorch state dictionaries for `cataloggraph.controlled.Matcher`, not generic Hugging Face sequence-classification archives.
- [Runtime ablation](reports/runtime-study.md): extract [the exact native inference artifacts](https://github.com/influxtion/cataloggraph/releases/tag/inference-v1) and numerical evidence at the checkout root, then perform fresh native CPU inference with the four measured pipelines. This restores the original FP32 model, both ONNX graphs, gate and reference scores without retraining. Verify the [release hash](reports/inference-release.json) and use the pinned environment for the trusted gate artifact. Dataset text is downloaded separately from its checksum-pinned upstream archive. Saved-score replay cannot reproduce this timing measurement.
- [Retrieval and the original graph study](README.md#reproduce-the-experiments): rebuild the indexes and repeat their separate frozen protocols.

Stochastic training, hardware and runtime versions can change results. The published claims refer to the specific hashed models and data in these reports. Public benchmark labels, pretrained models and source datasets retain their upstream terms.

## Noisy-review repair and established-tool comparison

After restoring v1 in a separate checkout, extract `cataloggraph-evidence-v2.zip` from [evidence-v2](https://github.com/influxtion/cataloggraph/releases/tag/evidence-v2). Verify [its SHA-256](reports/evidence-release-v2.json) and the included per-file manifest. This follow-up preserves all original v1 assets.

```sh
gh release download evidence-v2 --repo influxtion/cataloggraph --pattern cataloggraph-evidence-v2.zip
python -m zipfile -e cataloggraph-evidence-v2.zip .
python scripts/audit_repair.py --raw
python scripts/audit_dedupe.py --raw
```

The repair audit independently rebuilds groups from every primary and sensitivity trace, checks negative constraints, reconstructs all secondary-reviewer votes from their frozen hashes, and verifies exact true/false relationship totals. Its calculations use benchmark IDs and identity labels. Archived review states also contain normalized public listing text in their content cache keys; complete source catalogs are downloaded separately. The ordinary `audit_repair.py` checks committed aggregates and budgets in CI.

For algorithm replay, prepare the ALASKA camera/notebook records using the existing transfer protocol, restore the native score caches and initial states, and run `node bench/repair-review.mjs camera evaluation` (and `notebook`) from `web/`. Sensitivity uses `sensitivity` as the second argument. The selected policy is fixed in commit `006a895`; do not reselect it using evaluation scores.

The Dedupe comparator uses the public library's training and pair-scoring APIs on the same 19,835 training, 1,569 strict unseen validation, and 4,500 test pairs. Install the separately pinned Dedupe workflow environment on Linux, then run `python scripts/benchmark_dedupe.py fit` followed by `test`. BTrees 6.4 is pinned because 6.5 removed an API used by Dedupe 3.0.3. This is a pair-scoring comparison, not a comparison of learned blocking, active learning, complete clustering workflows or the commercial service. The trained settings and raw validation/test probabilities are archived.

`node bench/queue-optimization.mjs`, `node bench/group-optimization.mjs` and `node bench/audit-optimization.mjs` rerun the distinct computation benchmarks after restoring their development snapshots. Synthetic stress cases are labeled separately from real catalogs. Timings depend on hardware and runtime.

## Correlated reviewer errors and third-domain transfer

The v4 correlated-review protocol and selection were frozen at `b701d8a262b98bd3348ebc4fd4cd8238fa11d862`. The candidate is `identifier-impact/diverse`; the development-selected baseline is `identifier-impact/confirmed`. Earlier development iterations are retained. Monitor was excluded from repair selection, although it appeared in earlier project graph experiments.

Restore `cataloggraph-evidence-v3.zip` from [evidence-v3](https://github.com/influxtion/cataloggraph/releases/tag/evidence-v3) in a separate checkout. Verify its release checksum and `EVIDENCE-V3-MANIFEST.json`, then run:

```sh
python scripts/audit_correlated_repair.py --raw --phase development
python scripts/audit_correlated_repair.py --raw
python scripts/audit_correlated_repair.py --raw --stress
python scripts/report_correlated_repair.py evaluation
python scripts/plot_correlated_repair.py
```

The raw audit uses only Python's standard library. It reconstructs the initial and secondary reviewer errors, confirms source-pair keys, verifies that alternative paths cross the audited bridge without sharing other edges, checks every judgment budget and stopping rule, and rebuilds the final true/false pair totals independently. The archive contains benchmark identity/source maps and normalized public listing text in content keys; upstream dataset terms apply. Reporting additionally uses NumPy; figures use Matplotlib.

For algorithm replay, restore the source catalogs and native scores described above. Prepare the monitor partition with `python scripts/prepare_repair_monitor.py`, generate standard candidates with the browser `candidates()` function, and use the archived native monitor scores or rerun `python scripts/score_repair_monitor.py`. Then run `node bench/repair-correlated-v4.mjs camera evaluation`, and likewise `notebook` and `monitor`, from `web/`. Replays read an existing trace when present; use a separate checkout without trace files to execute the policies afresh. Fresh inference and cached graph replay are different operations.

The standalone `python scripts/audit_correlated_repair.py` checks report completeness and aggregate invariants in CI. Simulation uncertainty represents noise seeds, not samples of new merchants or real reviewers. The 40 direct baselines include efficient sequential and conservative confirmation strategies, as well as the original three-vote approach. The post-hoc best baseline in each test cell is reported explicitly and is not used for deployment selection.

An additional identity-wide misconception control uses five separately registered seeds per domain and the already frozen baseline/candidate. Run `node bench/repair-identity-stress.mjs camera evaluation` (and the other domains) to replay it. This diagnostic does not change the primary promotion rule or establish statistical superiority.

The subsequent anchor-comparison hypothesis failed its development gate and was not evaluated on its reserved fresh seeds or deployed. Its corrected development traces can be verified with `python scripts/audit_anchor_repair.py --raw`; its initial fallback-mismatch iteration is also retained.

## Conservative confirmation follow-up

The veto protocol is registered at `cd3d6b0`; development selection is frozen at `75848dc`. It compares 12 new stopping rules/rankings with 50 previous configurations, with a >=99% true-pair retention requirement in every development trial. Fresh evaluation uses 20 previously unused seeds for each of three catalogs and three noise mechanisms. The previous best diverse policy and direct-confirmation reference remain visible.

Restore `cataloggraph-evidence-v4.zip` from [evidence-v4](https://github.com/influxtion/cataloggraph/releases/tag/evidence-v4), verify [the checksum](reports/evidence-release-v4.json) and `EVIDENCE-V4-MANIFEST.json`, then run:

```sh
python scripts/audit_veto_repair.py --raw --phase development
python scripts/audit_veto_repair.py --raw
python scripts/report_veto_repair.py evaluation
```

This archive is self-contained for these raw audits, including the earlier baseline development traces and identity/source maps. It contains normalized public listing content in cache keys; upstream terms apply. No model weights or credentials are included.

For algorithm replay, restore source catalogs and native score caches using the earlier instructions. Run `node bench/repair-veto.mjs camera evaluation` from `web/`, and likewise `notebook` and `monitor`. Existing trace caches are reused; use a separate checkout without veto trace files to execute the algorithm afresh. Optional disjoint sharding accepts a zero-based shard number and total count as the third/fourth arguments. The published run used 4 camera, 2 notebook and 2 monitor shards; `python scripts/merge_veto_shards.py` checks coverage and merges them.
