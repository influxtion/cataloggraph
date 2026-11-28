import itertools

import numpy as np
import pytest

from cataloggraph.graph import GraphConfig, GraphPlan, cluster, connected_components
from cataloggraph.graph_candidates import candidate_pairs
from cataloggraph.graph_metrics import metrics, paired_uncertainty


def records():
    return [
        dict(id=i, source=i, title=i, entity_id="X" if i in "ab" else "Y")
        for i in "abcd"
    ]


def test_bridge_is_checked_against_other_evidence():
    scores = {("a", "b"): 0.99, ("c", "d"): 0.99, ("b", "c"): 0.95, ("a", "d"): 0.01}
    assert connected_components("abcd", scores, 0.8) == [list("abcd")]
    cfg = GraphConfig(anchor=0.8, mean=0.6)
    result = cluster(records(), scores, None, 0, config=cfg)
    assert result.clusters == [list("ab"), list("cd")]
    assert any(d["reason"] == "low_mean" for d in result.decisions)


def test_audited_seed_reopens_and_negative_veto_survives_transitivity():
    scores = {("a", "b"): 0.99, ("b", "c"): 0.91, ("a", "c"): 0.83}
    plan = GraphPlan(records(), scores, GraphConfig(anchor=0.8, mean=0.2))
    result = plan.run(lambda key: 0.001 if key == ("a", "c") else 0.94, 3, "impact")
    assert plan.seed_clusters == [list("abc"), ["d"]]
    assert result.clusters == [list("ab"), ["c"], ["d"]]
    assert any(
        d["reason"] == "verified_veto" and d["conflict"] == ("a", "c")
        for d in result.decisions
    )


def test_deferred_record_is_still_in_recall_and_b3():
    result = metrics(records(), [list("ab"), ["c"], ["d"]], per_entity=True)
    assert result["cross_source"]["recall"] == 0.5
    assert result["cross_source"]["fn"] == 1
    assert result["b3"]["recall"] == 0.75
    assert result["singleton_fraction"] == 0.5
    assert result["entity_support"]["Y"]["recovered_pairs"] == 0


@pytest.mark.parametrize("budget,expected", [(0, 0), (2, 2), (6, 6), (12, 6)])
def test_budget_is_unique_and_only_queries_gain_access(budget, expected):
    scores = {p: 0.5 for p in itertools.combinations("abcd", 2)}
    purchases = []

    def predict(k):
        assert k not in purchases
        purchases.append(k)
        return 0.93

    result = cluster(records(), scores, predict, budget)
    assert result.calls == len(purchases) == len(result.traces) == expected
    assert set(purchases) == {tuple(q["pair"]) for q in result.traces}
    if budget == 0:
        assert result.clusters == [[i] for i in "abcd"]


def test_unqueried_prices_are_unobservable_and_outputs_order_independent():
    scores = {p: 0.6 for p in itertools.combinations("abcd", 2)}
    a = cluster(records(), scores, lambda k: 0.95, 2)
    seen = {q["pair"] for q in a.traces}
    b = cluster(
        records()[::-1],
        {k[::-1]: v for k, v in reversed(scores.items())},
        lambda k: 0.95 if k in seen else 0.03,
        2,
    )
    assert a == b


def test_policy_only_changes_priority_and_full_budget_converges():
    scores = {
        p: 0.99 if p in [("a", "b"), ("c", "d")] else 0.65
        for p in itertools.combinations("abcd", 2)
    }
    plan = GraphPlan(records(), scores)
    a = plan.run(lambda _: 0.85, 6, "impact")
    b = plan.run(lambda _: 0.85, 6, "uncertainty")
    assert a.clusters == b.clusters
    fields = ("kind", "cross_source_exposure", "uncertainty", "evidence_rank")

    def state(result):
        return {t["pair"]: tuple(t[k] for k in fields) for t in result.traces}

    assert state(a) == state(b)
    assert max(t["cross_source_exposure"] for t in a.traces) > 1


def test_bootstrap_keeps_connected_gold_and_predicted_entities_together():
    result = paired_uncertainty(records(), [list("ab"), list("cd")], [list("abcd")])
    assert result["unit_count"] == 1
    assert result["fp_difference_interval"] is None


def test_candidates_symmetric_and_stable_with_tied_neighbors():
    rows = records()
    v = np.ones((4, 3))
    expected = [("a", "b"), ("a", "c"), ("a", "d")]
    assert candidate_pairs(rows, v, k=1) == expected
    assert candidate_pairs(rows[::-1], v[::-1], k=1) == expected


def test_batch_query_partition_handles_audits_and_deferred_edges_exactly_once():
    scores = {
        p: 0.99 if p in [("a", "b"), ("b", "c")] else 0.7
        for p in itertools.combinations("abcd", 2)
    }
    plan = GraphPlan(records(), scores)
    for policy in ("impact", "uncertainty"):
        queue = plan.purchase_queue(100, policy)
        assert len(queue) == len(scores) and set(queue) == set(scores)
        seen = []

        def predict_many(keys):
            seen.extend(keys)
            return [0.05] * len(keys)

        result = plan.run_batch(predict_many, 4, policy)
        assert seen == queue[:4] and result.calls == 4
        assert result == plan.run(lambda k: 0.05, 4, policy)
        with pytest.raises(ValueError):
            plan.run_batch(lambda keys: [], 1, policy)


def test_closure_metrics_match_brute_force_random_partitions():
    rng = np.random.default_rng(20261127)
    for n in range(1, 16):
        for _ in range(8):
            rows = [
                dict(
                    id=str(i),
                    source=int(rng.integers(0, 4)),
                    entity_id=int(rng.integers(0, 1 + n // 3)),
                )
                for i in range(n)
            ]
            predicted = rng.integers(0, 1 + n // 2, size=n)
            clusters = [
                [str(i) for i in range(n) if predicted[i] == key]
                for key in sorted(set(predicted))
            ]
            m = metrics(rows, clusters)
            for name in ["all_pairs", "cross_source"]:
                tp = fp = fn = 0
                for i, j in itertools.combinations(range(n), 2):
                    if (
                        name == "cross_source"
                        and rows[i]["source"] == rows[j]["source"]
                    ):
                        continue
                    same = rows[i]["entity_id"] == rows[j]["entity_id"]
                    joined = bool(predicted[i] == predicted[j])
                    tp += same and joined
                    fp += joined and not same
                    fn += same and not joined
                assert (tp, fp, fn) == tuple(m[name][k] for k in ("tp", "fp", "fn"))
            precisions = []
            recalls = []
            for i in range(n):
                g = {
                    j for j in range(n) if rows[j]["entity_id"] == rows[i]["entity_id"]
                }
                p = {j for j in range(n) if predicted[i] == predicted[j]}
                precisions.append(len(g & p) / len(p))
                recalls.append(len(g & p) / len(g))
            assert m["b3"]["precision"] == pytest.approx(np.mean(precisions))
            assert m["b3"]["recall"] == pytest.approx(np.mean(recalls))


def test_changed_artifact_cannot_replace_frozen_study(tmp_path):
    from cataloggraph.graph_benchmark import publish_frozen

    destination = tmp_path / "frozen.json"
    publish_frozen([(destination, {"stages": [0, 64]})])
    old = destination.read_bytes()
    publish_frozen([(destination, {"stages": [0, 64]})])
    with pytest.raises(ValueError, match="Existing frozen artifact differs"):
        publish_frozen(
            [(tmp_path / "new.json", {}), (destination, {"stages": [0, 256]})]
        )
    assert destination.read_bytes() == old and not (tmp_path / "new.json").exists()


def test_score_manifest_detects_changed_candidate_or_score_file(tmp_path):
    import json
    from cataloggraph.graph_candidates import digest
    from cataloggraph.graph_benchmark import score_manifest

    candidate = tmp_path / "test-candidates.jsonl"
    score = tmp_path / "test-scores.jsonl"
    candidate.write_text('{"left":"a","right":"b"}\n')
    score.write_text('{"left":"a","right":"b","cheap":0.8,"neural":0.4}\n')
    hashes = {
        "candidates_sha256": digest(candidate),
        "scores_sha256": digest(score),
        "pairs": 1,
    }
    (tmp_path / "test-score-manifest.json").write_text(json.dumps(hashes))
    assert score_manifest(tmp_path, "test") == hashes
    score.write_text("")
    with pytest.raises(ValueError, match="does not match"):
        score_manifest(tmp_path, "test")


def test_prediction_is_independent_of_gold_labels():
    rows = records()
    scores = {k: 0.6 for k in itertools.combinations("abcd", 2)}
    without_labels = [{k: v for k, v in r.items() if k != "entity_id"} for r in rows]
    shuffled_labels = [dict(r, entity_id=str(idx + 100)) for idx, r in enumerate(rows)]
    results = [
        cluster(r, scores, lambda _: 0.95, 3)
        for r in (rows, without_labels, shuffled_labels)
    ]
    assert results[0] == results[1] == results[2]


def test_cross_split_model_mismatch_stops_before_reading_test_labels(tmp_path):
    import json
    from cataloggraph.graph_benchmark import test_run
    from cataloggraph.graph_candidates import digest

    for split in ("calibration", "test"):
        edges = tmp_path / f"{split}-candidates.jsonl"
        scores = tmp_path / f"{split}-scores.jsonl"
        edges.write_text("[]")
        scores.write_text("[]")
        manifest = dict(
            candidates_sha256=digest(edges),
            scores_sha256=digest(scores),
            fast_sha256="same",
            neural_sha256=split,
        )
        (tmp_path / f"{split}-score-manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "graph-protocol.json").write_text(
        json.dumps(
            dict(
                calibration_hashes=dict(
                    score_cache=digest(tmp_path / "calibration-scores.jsonl")
                )
            )
        )
    )
    with pytest.raises(ValueError, match="model identities differ"):
        test_run(tmp_path, tmp_path)
