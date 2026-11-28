import numpy as np
import pytest

from cataloggraph.benchmark import bootstrap_delta, check_files, gold, ranking_scores
from cataloggraph.data import sha256
from cataloggraph.metrics import classification, operating_threshold, retrieval_metrics
from cataloggraph.models import canonical_pair, features, text
from cataloggraph.retrieval import BM25, fusion
from cataloggraph.rerank import reorder


def record(title, id="1", brand="Acme", description=""):
    return dict(
        id=id,
        title=title,
        brand=brand,
        description=description,
        source="merchant",
        entity_id="hidden",
    )


def test_identity_labels_and_file_ids_never_reach_scorers():
    a, b = record("Display 24 G50"), record("27 G60 Screen")
    dirty = dict(a, id="LOOKUP-123", entity_id="CATALOG-123", source="a-domain")
    assert text(a) == text(dirty)
    assert features((a, b)) == features((dirty, b)) == features((b, a))
    assert [text(x) for x in canonical_pair((a, b))] == [
        text(x) for x in canonical_pair((b, dirty))
    ]
    assert canonical_pair((a, b)) == canonical_pair((b, a))


def test_decision_includes_threshold_and_handles_ties():
    y = [1, 1, 0, 0]
    s = [0.9, 0.5, 0.5, 0.1]
    t = operating_threshold(y, s)
    assert t == 0.5
    result = classification(y, s, t)
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (2, 1, 1, 0)
    assert result["f1"] == 0.8


def test_micro_recall_counts_pairs_not_just_hit_queries():
    positive = gold(
        [("a", "x", 1), ("a", "y", 1), ("a", "y", 1), ("b", "z", 1), ("b", "w", 0)]
    )
    result = retrieval_metrics({"a": ["y", "y"], "b": ["z"]}, positive, ks=[2])["2"]
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["macro_recall"] == 0.75
    assert result["hit_rate"] == 1


def test_rankings_use_explicit_table_index_maps_and_skip_padding():
    report = ranking_scores(
        np.array([[0, -1], [2, 1]]),
        {"left": ["a", "b"], "right": ["y", "z", "x"]},
        {"a": {"x"}, "b": {"z"}},
    )
    assert report["5"]["hits"] == 1


def test_bm25_rare_tokens_and_full_references():
    model = BM25(["red camera 100", "red camera 200", "other camera"])
    ranks = model.search(["camera 200", "neverappears"], 3)
    assert ranks[0, 0] == 1
    assert list(ranks[1]) == [-1, -1, -1]


def test_fusion_and_rerank_preserve_candidate_budget():
    a = np.array([[2, 3, 1]])
    b = np.array([[3, 2, 1]])
    ranked = fusion(a, b, 0.5)
    assert list(ranked[0]) == [2, 3, 1]
    learned = reorder(ranked, np.array([[0.1, 0.9, 0.2]]), 1.0)
    assert list(learned[0]) == [3, 1, 2]


def test_digest_guard_detects_modified_artifacts(tmp_path):
    f = tmp_path / "cache"
    f.write_bytes(b"original")
    pinned = {f: sha256(f)}
    check_files(pinned)
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="drift"):
        check_files(pinned)


def test_paired_bootstrap_identical_predictions_have_zero_delta():
    y = np.array([1, 0, 1], dtype=bool)
    ci = bootstrap_delta(y, y, y, ["a", "a", "b"], reps=20)
    assert ci["percentile_95"] == [0.0, 0.0]


def test_contrastive_loss_uses_only_within_query_observed_negatives():
    import torch
    from cataloggraph.encoder_train import ranking_loss

    s = torch.tensor([0.7, 0.8, 0.9], requires_grad=True)
    y = torch.tensor([1.0, 0.0, 1.0])
    q = torch.tensor([0, 0, 1])
    loss = ranking_loss(s, y, q)
    binary = torch.nn.functional.binary_cross_entropy_with_logits(12 * (s - 0.55), y)
    expected = binary + torch.nn.functional.softplus(16 * (s[1] + 0.08 - s[0]))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(s.grad).all()


def test_no_negative_query_remains_binary_only():
    import torch
    from cataloggraph.encoder_train import ranking_loss

    s = torch.tensor([0.7, 0.8], requires_grad=True)
    y = torch.ones(2)
    q = torch.tensor([0, 1])
    loss = ranking_loss(s, y, q)
    torch.testing.assert_close(
        loss, torch.nn.functional.binary_cross_entropy_with_logits(12 * (s - 0.55), y)
    )


def test_alaska_split_has_no_shared_entity_or_listing(tmp_path, monkeypatch):
    """Exercise the actual preparation logic on local fixture archive bytes."""
    import gzip
    import io
    import json
    import tarfile
    import cataloggraph.data as data

    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w") as archive:

        def add(name, body):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))

        labels = "entity_id,spec_id\n1,a//1\n1,a//1\n2,a//2\n3,b//3\n4,b//4\n99,b//4\n5,a//5\n6,a//missing\n"
        add(
            "monitor/monitor_ground_truths/monitor_entity_resolution_gt.csv",
            labels.encode(),
        )
        for key in ("a/1", "a/2", "b/3", "b/4", "a/5"):
            add("monitor/" + key + ".json", b'{"<page title>":"fixture title"}')
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "monitor.tar.gz"
    path.write_bytes(gzip.compress(source.getvalue()))
    monkeypatch.setattr(data, "ALASKA", path)
    monkeypatch.setattr(data, "fetch", lambda *a: None)
    data.prepare()

    def load(split):
        with (tmp_path / "data/alaska" / (split + ".jsonl")).open(encoding="utf8") as f:
            return list(map(json.loads, f))

    cal, test = load("calibration"), load("test")
    assert len(cal) == 1 and len(test) == 3
    assert not ({r["entity_id"] for r in cal} & {r["entity_id"] for r in test})
    manifest = json.loads((tmp_path / "reports/data.json").read_text())["alaska"]
    assert manifest["ambiguous_excluded"] == ["b//4"]
    assert manifest["duplicate_assignments"] == 1
    assert manifest["missing_excluded"] == ["a//missing"]


def test_freeze_is_idempotent_and_rejects_replacement(tmp_path):
    from cataloggraph.benchmark import publish_freeze

    path = tmp_path / "lock.json"
    publish_freeze(path, {"threshold": 0.5})
    before = sha256(path)
    publish_freeze(path, {"threshold": 0.5})
    with pytest.raises(ValueError, match="Different configuration"):
        publish_freeze(path, {"threshold": 0.9})
    assert sha256(path) == before


def test_precision_constrained_point_requires_support_and_uses_dev_labels():
    from cataloggraph.benchmark import precision_operating_point

    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    y = np.array([1, 1, 0, 0, 0])
    assert precision_operating_point(y, scores, min_predictions=3) is None
    point = precision_operating_point(y, scores, min_predictions=2)
    assert point["threshold"] == 0.8 and point["recall"] == 1


def test_minimum_output_budget_selected_on_development_truth():
    from cataloggraph.benchmark import operating_budget

    ids = {"left": ["a", "b"], "right": ["x", "y", "z"]}
    ranks = np.array([[0, 1, 2], [0, 1, 2]])
    truth = {"a": {"x", "y"}, "b": {"z"}}
    assert operating_budget(ranks, ids, truth, target=0.6)["k"] == 2
    assert operating_budget(ranks[:, :1], ids, truth, target=0.95)["k"] is None


def test_additional_unseen_validation_filters_both_endpoints(monkeypatch, tmp_path):
    from cataloggraph import unseen

    def rec(name):
        return {"id": name, "entity_id": name}

    train = [(rec("seen"), rec("seen"))]
    valid = [
        (rec("seen"), rec("new")),
        (rec("new"), rec("new")),
        (rec("other"), rec("new")),
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        unseen,
        "read",
        lambda split: (
            (train, np.array([1])) if split == "train" else (valid, np.array([0, 1, 0]))
        ),
    )
    _, strict, _, labels = unseen.training()
    assert strict == valid[1:]
    np.testing.assert_equal(labels, [1, 0])
