"""Fit/calibrate only on ALASKA calibration, then apply frozen graph protocol."""

import argparse
from dataclasses import asdict
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .graph import GraphConfig, GraphPlan, connected_components, logit, pair
from .graph_candidates import digest, read_rows
from .graph_lexical import lexical_scores, model_codes, code_evidence
from .graph_metrics import candidate_coverage, examples, metrics, paired_uncertainty
from .data import write_json


BUDGETS = [0, 64, 128, 256, 512]
CAL_BUDGETS = [0, 20, 40, 80, 160]
save = write_json


def publish_frozen(outputs):
    """Publish new run artifacts, or verify an identical reproduction in place."""
    missing = []

    def verify(path, value):
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(
            json.dumps(value, allow_nan=False)
        ):
            raise ValueError(
                f"Existing frozen artifact differs: {path}. Use a separate --reports directory for a new run."
            )

    for path, value in outputs:
        if not path.exists():
            missing.append((path, value))
        else:
            verify(path, value)
    for path, value in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = (
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temp = Path(file.name)
            file.write(serialized)
        try:
            try:
                os.link(temp, path)
            except FileExistsError:
                verify(path, value)
        finally:
            temp.unlink(missing_ok=True)


def score_manifest(folder, split):
    manifest = json.loads(
        (folder / f"{split}-score-manifest.json").read_text(encoding="utf-8")
    )
    for name, key in (("candidates", "candidates_sha256"), ("scores", "scores_sha256")):
        if digest(folder / f"{split}-{name}.jsonl") != manifest[key]:
            raise ValueError(f"{split} {name} file does not match its score manifest")
    return manifest


def load(folder, split):
    manifest = score_manifest(folder, split)
    records = read_rows(folder / f"{split}.jsonl")
    candidate_path = folder / f"{split}-candidates.jsonl"
    score_path = folder / f"{split}-scores.jsonl"
    edges = [pair(row["left"], row["right"]) for row in read_rows(candidate_path)]
    raw = {}
    neural = {}
    for row in read_rows(score_path):
        k = pair(row["left"], row["right"])
        if k in raw:
            raise ValueError("Duplicate candidate score")
        raw[k], neural[k] = float(row["cheap"]), float(row["neural"])
    if (
        set(edges) != raw.keys()
        or len(edges) != len(raw)
        or len(edges) != manifest["pairs"]
    ):
        raise ValueError("Score cache must contain the exact candidate universe")
    if not all(0 <= v <= 1 for v in [*raw.values(), *neural.values()]):
        raise ValueError("Invalid score in cache")
    return (
        records,
        raw,
        neural,
        dict(
            records=digest(folder / f"{split}.jsonl"),
            candidates=digest(candidate_path),
            score_cache=digest(score_path),
            embeddings=digest(folder / f"{split}-vectors.npy"),
        ),
    )


def labels(records, keys):
    gold = {r["id"]: r["entity_id"] for r in records}
    return np.asarray([int(gold[a] == gold[b]) for a, b in keys])


def fit(records, raw, neural, with_codes=True, with_alternatives=True):
    keys = sorted(raw)
    y = labels(records, keys)
    codes = model_codes(records)
    x = np.asarray(
        [[logit(raw[k]), logit(neural[k]), *code_evidence(codes, k)] for k in keys]
    )

    def weights(features):
        model = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(
            features, y
        )
        return tuple([float(model.intercept_[0]), *map(float, model.coef_[0])])

    if not with_codes:
        return dict(
            cheap_coef=(*weights(x[:, :1]), 0.0, 0.0, 0.0),
            joint_coef=(*weights(x[:, :2]), 0.0, 0.0, 0.0),
        )
    if not with_alternatives:
        return dict(
            cheap_coef=(*weights(x[:, [0, 2, 3]]), 0.0),
            joint_coef=(*weights(x[:, :4]), 0.0),
        )
    return dict(cheap_coef=weights(x[:, [0, 2, 3, 4]]), joint_coef=weights(x))


def objective(m):
    c = m["cross_source"]
    # Precision-weighted F measure, followed by listing and all-pair scores.
    den = 1.25 * c["tp"] + c["fp"] + 0.25 * c["fn"]
    return (1.25 * c["tp"] / den if den else 1.0, m["b3"]["f1"], m["all_pairs"]["f1"])


def summarize_pair_scores(records, raw, neural, config):
    keys = sorted(raw)
    y = labels(records, keys)
    codes = model_codes(records)
    scores = {
        "raw_cheap": [raw[k] for k in keys],
        "raw_neural": [neural[k] for k in keys],
        "calibrated_cheap": [
            config.cheap_probability(raw[k], code_evidence(codes, k)) for k in keys
        ],
        "verified_joint": [
            config.verified_probability(raw[k], neural[k], code_evidence(codes, k))
            for k in keys
        ],
    }
    return {
        name: dict(
            average_precision=float(average_precision_score(y, values)),
            roc_auc=float(roc_auc_score(y, values)),
            brier=float(brier_score_loss(y, values)),
        )
        for name, values in scores.items()
    }


def missed_link_breakdown(records, clusters, keys):
    """Evaluation-only attribution of false negatives by candidate and code availability."""
    owner = {i: j for j, c in enumerate(clusters) for i in c}
    by_id = {r["id"]: r for r in records}
    entities = defaultdict(list)
    for row in records:
        entities[row["entity_id"]].append(row["id"])
    codes = model_codes(records)
    counts = Counter()
    for group in entities.values():
        for a, b in combinations(group, 2):
            if by_id[a]["source"] == by_id[b]["source"] or owner[a] == owner[b]:
                continue
            k = pair(a, b)
            agree, conflict, alternative = code_evidence(codes, k)
            counts[
                (
                    "retrieved" if k in keys else "absent",
                    "agree"
                    if agree
                    else "alternate_agreement"
                    if alternative
                    else "conflict"
                    if conflict
                    else "missing",
                )
            ] += 1
    return [
        dict(candidate=c, code_evidence=e, missed_cross_source_pairs=n)
        for (c, e), n in sorted(counts.items())
    ]


def evaluate(records, raw, neural, config, budgets, cc_threshold, lex_threshold, split):
    plan = GraphPlan(records, raw, config)
    cc = connected_components(plan.ids, plan.scores, cc_threshold)
    runs = [
        dict(
            policy="connected_components",
            budget=0,
            calls=0,
            metrics=metrics(records, cc),
        )
    ]
    lex = lexical_scores(records, raw)
    lexical_clusters = connected_components(plan.ids, lex, lex_threshold)
    runs.append(
        dict(
            policy="lexical_components",
            budget=0,
            calls=0,
            metrics=metrics(records, lexical_clusters),
        )
    )
    primary = 256 if split == "test" else 80
    comparison = {}
    primary_examples = None
    for policy in ("uncertainty", "impact"):
        for b in budgets:
            detailed = b == primary
            result = plan.run(neural.__getitem__, b, policy, capture=detailed)
            runs.append(
                dict(
                    policy=policy,
                    budget=b,
                    calls=result.calls,
                    metrics=metrics(records, result.clusters),
                )
            )
            if detailed:
                comparison[policy] = result
            if detailed and policy == "impact":
                primary_examples = examples(records, result, plan.seed_clusters)
    # Every edge receives both scores. At full budget both orders yield the same graph.
    full = plan.run(neural.__getitem__, len(raw), "uncertainty", capture=False)
    runs.append(
        dict(
            policy="all_candidates",
            budget=len(raw),
            calls=full.calls,
            metrics=metrics(records, full.clusters),
        )
    )
    impact = comparison["impact"]
    unc = comparison["uncertainty"]
    m_i = metrics(records, impact.clusters, per_entity=True)
    m_u = metrics(records, unc.clusters)
    i, u = m_i["cross_source"], m_u["cross_source"]
    reduction = 1 - i["fp"] / u["fp"] if u["fp"] else None
    delta_recall = i["recall"] - u["recall"]
    target = dict(
        budget=primary,
        impact_fp=i["fp"],
        uncertainty_fp=u["fp"],
        fp_reduction_fraction=reduction,
        cross_source_recall_difference=delta_recall,
        target_fp_reduction=0.25,
        recall_margin=0.01,
        met=bool(reduction is not None and reduction >= 0.25 and delta_recall >= -0.01),
        paired_uncertainty=paired_uncertainty(records, impact.clusters, unc.clusters),
    )
    purchased = [{tuple(t["pair"]) for t in res.traces} for res in (impact, unc)]
    overlap = len(purchased[0] & purchased[1])
    target["query_overlap"] = dict(
        shared=overlap,
        impact_only=len(purchased[0]) - overlap,
        uncertainty_only=len(purchased[1]) - overlap,
    )
    target["query_composition"] = {
        name: dict(
            internal_seed_audits=sum(t["kind"] == "audit_seed" for t in res.traces),
            deferred_merge_evidence=sum(
                t["kind"] == "deferred_merge" for t in res.traces
            ),
            median_cross_source_exposure=float(
                np.median([t["cross_source_exposure"] for t in res.traces])
            ),
            verified_veto_pairs=sum(t["verified"] < config.veto for t in res.traces),
        )
        for name, res in comparison.items()
    }
    return dict(
        split=split,
        records=len(records),
        candidate_coverage=candidate_coverage(records, raw),
        pair_scorers=summarize_pair_scores(records, raw, neural, config),
        runs=runs,
        primary=target,
        seed_clusters=len(plan.seed_clusters),
        seed_missed_links=missed_link_breakdown(records, plan.seed_clusters, raw),
        primary_missed_links=missed_link_breakdown(records, impact.clusters, raw),
        entity_support_at_primary=m_i["entity_support"],
    ), primary_examples


def select_config(records, raw, coefs):
    trials = []
    best = None
    # Select on cheap-only partitions, symmetrically with respect to both policies.
    for anchor, mean, coverage in product(
        (0.50, 0.65, 0.80, 0.90, 0.97), (0.20, 0.40, 0.60, 0.80), (0.10, 0.35, 0.60)
    ):
        if mean > anchor:
            continue
        cfg = GraphConfig(anchor=anchor, mean=mean, coverage=coverage, **coefs)
        plan = GraphPlan(records, raw, cfg)
        m = metrics(records, plan.seed_clusters)
        score = objective(m)
        trials.append(
            dict(
                anchor=anchor,
                mean=mean,
                coverage=coverage,
                objective=score[0],
                cross_source=m["cross_source"],
            )
        )
        if best is None or score > best[0]:
            best = (score, cfg)
    return best[1], trials


def ablations(records, raw, neural, config, primary):
    plan = GraphPlan(records, raw, config)
    result = []
    for budget in (0, primary, len(raw)):
        out = plan.run(neural.__getitem__, budget, "impact", capture=False)
        result.append(
            dict(budget=budget, calls=out.calls, metrics=metrics(records, out.clusters))
        )
    return result


def calibrate(folder, reports):
    records, raw, neural, hashes = load(folder, "calibration")
    config, trials = select_config(records, raw, fit(records, raw, neural))
    dominant, dominant_trials = select_config(
        records, raw, fit(records, raw, neural, with_alternatives=False)
    )
    if max(row["objective"] for row in dominant_trials) > max(
        row["objective"] for row in trials
    ):
        config = dominant
    no_codes, control_trials = select_config(
        records, raw, fit(records, raw, neural, with_codes=False)
    )
    plan = GraphPlan(records, raw, config)
    # Quantile + fixed probabilities cover both compressed and extreme scorer ranges.
    thresholds = sorted(
        set(
            [
                0.01,
                0.05,
                0.1,
                0.25,
                0.4,
                0.5,
                0.65,
                0.8,
                0.9,
                0.95,
                0.98,
                0.99,
                0.995,
                0.999,
                *map(
                    float,
                    np.quantile(
                        list(plan.scores.values()), np.linspace(0.05, 0.999, 80)
                    ),
                ),
            ]
        )
    )
    cc_trials = []
    for t in thresholds:
        m = metrics(records, connected_components(plan.ids, plan.scores, t))
        cc_trials.append((objective(m), float(t), m["cross_source"]))
    cc_best = max(cc_trials, key=lambda row: row[0])
    lex_best = 1.0
    protocol = dict(
        no_codes_config=asdict(no_codes),
        dominant_only_config=asdict(dominant),
        lexical_threshold=lex_best,
        version=1,
        config=asdict(config),
        cc_threshold=cc_best[1],
        budgets=BUDGETS,
        primary_budget=256,
        calibration_hashes=hashes,
        lexical_baseline="Pick the most frequent eligible model-like title token in each catalog; earliest title occurrence breaks ties. Exclude unit/resolution specifications. Form connected components only on retrieved edges with identical nonempty keys. This recipe was selected on calibration.",
        retrieval="Independent title char_wb TF-IDF 3..5 + frozen normalized MiniLM embeddings. Union of directed top 20 positive cosine neighbors per listing per channel; ties by record ID.",
        universe="All unordered candidates, whether within or between initial seeds. One unique candidate evaluation costs one call.",
        scoring="Two calibration-only L2 logistic models predict gold on candidate pairs from log odds of WDC cheap or WDC cheap+cross-encoder probabilities, plus binary flags for agreement/conflict of dominant title model codes, and optional presence of a shared alternate when dominant codes conflict. No reweighting.",
        selection="Maximize cheap-only cross-source F0.5 on calibration, break ties using B3 F1 then all-pair F1. Independent threshold search for connected components. Identical seeds and parameters for both policies.",
        policies="Each seed dendrogram cut or inter-seed pair defines a fixed group. Rank by uncertainty around tightest anchor/mean gate divided by evidence rank. Impact multiplies by log2(2 + number of cross-source pairs in that cut). Evidence rank, candidates, and all other rules are shared. Rebuild with purchased scores; low verified joint scores hard-veto any containing merge.",
        uncertainty="Paired bootstrap resamples connected blocks of the two partitions and gold together; conditions on these fitted models and this catalog.",
        target="At 256 unique calls, at least 25% fewer false cross-source implied pairs than uncertainty and cross-source recall no more than one percentage point lower. Undefined relative gain if uncertainty has zero errors.",
        timing="Offline score replay measures quality and charged requests. Neural forward-pass measurements are recorded separately.",
    )
    report, ex = evaluate(
        records, raw, neural, config, CAL_BUDGETS, cc_best[1], lex_best, "calibration"
    )
    report.update(
        dominant_only_ablation=ablations(records, raw, neural, dominant, 80),
        no_code_ablation=ablations(records, raw, neural, no_codes, 80),
        no_code_config_trials=control_trials,
        config_trials=trials,
        cc_trials=[
            dict(threshold=t, objective=s[0], cross_source=m) for s, t, m in cc_trials
        ],
    )
    publish_frozen(
        [
            (reports / "graph-calibration.json", report),
            (reports / "graph-protocol.json", protocol),
        ]
    )
    print(
        json.dumps(
            dict(
                selected=asdict(config),
                cc_threshold=cc_best[1],
                primary=report["primary"],
            ),
            indent=2,
        )
    )


def test_run(folder, reports):
    protocol_path = reports / "graph-protocol.json"
    proto = json.loads(protocol_path.read_text(encoding="utf-8"))
    calibration_manifest = score_manifest(folder, "calibration")
    final_manifest = score_manifest(folder, "test")
    if (
        calibration_manifest["scores_sha256"]
        != proto["calibration_hashes"]["score_cache"]
    ):
        raise ValueError("Calibration evidence differs from the frozen protocol")
    for key in ("fast_sha256", "neural_sha256"):
        if calibration_manifest[key] != final_manifest[key]:
            raise ValueError(f"Calibration and test model identities differ: {key}")
    records, raw, neural, hashes = load(folder, "test")
    report, ex = evaluate(
        records,
        raw,
        neural,
        GraphConfig(**proto["config"]),
        proto["budgets"],
        proto["cc_threshold"],
        proto["lexical_threshold"],
        "test",
    )
    report.update(
        dominant_only_ablation=ablations(
            records, raw, neural, GraphConfig(**proto["dominant_only_config"]), 256
        ),
        no_code_ablation=ablations(
            records, raw, neural, GraphConfig(**proto["no_codes_config"]), 256
        ),
        protocol_sha256=digest(protocol_path),
        hashes=hashes,
    )
    publish_frozen(
        [
            (reports / "graph-test.json", report),
            (
                reports / "graph-examples.json",
                dict(policy="impact", budget=256, split="test", examples=ex),
            ),
        ]
    )
    print(json.dumps(report["primary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "test"))
    parser.add_argument("--folder", type=Path, default=Path("data/alaska"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    (calibrate if args.stage == "calibrate" else test_run)(args.folder, args.reports)
