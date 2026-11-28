"""Run the publication path against a three-listing synthetic catalog."""

from pathlib import Path

import numpy as np

from cataloggraph import benchmark as bench
from cataloggraph.data import write_json


def test_frozen_report_and_full_catalog_verification(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = Path("data/cache/retrieval")
    cache.mkdir(parents=True)
    selection = dict(
        blends={"1.0": {"threshold": 0.5}},
        threshold=0.5,
        neural_weight=0.75,
        fast={
            "selected": "gbdt",
            "methods": {k: {"threshold": 0.5} for k in ("logistic", "gbdt")},
        },
    )
    lock = dict(
        artifact_sha256={},
        source_sha256={},
        folder="models/wdc17",
        pair=selection,
        retrieval={"dense_family": "trained", "dense_weight": 0.5},
        precision_operating_point={"validation": None},
    )
    write_json("reports/wdc-lock.json", lock)
    for seed in (41, 73):
        write_json(f"models/wdc{seed}/selection.json", selection)
    for name in ("lexical", "dense", "trained"):
        write_json(cache / (name + ".json"), {})
    ids = {"left": ["a", "b", "c"], "right": ["p", "q", "r"]}
    ranks = np.asarray([[0, 2, 1], [1, 0, 2], [2, 1, 0]], dtype=np.int32)
    for name in ("trained", "reranked"):
        np.save(cache / (name + ".npy"), ranks)
    rows = [("a", "p", 1), ("b", "q", 1), ("c", "p", 0), ("a", "r", 0)]

    def table(side):
        return {
            id: dict(id=id, entity_id=str(i), title=str(i))
            for i, id in enumerate(ids["left" if side == "A" else "right"])
        }

    class Scorer:
        def predict_proba(self, items):
            return np.asarray(
                [0.95 if a["title"] == b["title"] else 0.05 for a, b in items]
            )

    monkeypatch.setattr(bench, "table", table)
    monkeypatch.setattr(
        bench, "pairs", lambda split: rows if split == "test" else [rows[0]]
    )
    monkeypatch.setattr(bench, "retrieve_arrays", lambda: (ids, ranks, ranks))
    monkeypatch.setattr(bench.FastScorer, "load", lambda path: Scorer())
    monkeypatch.setattr(bench.CrossScorer, "load", lambda path: Scorer())
    result = bench.evaluate("wdc")
    assert result["pair"]["methods"]["blend"]["f1"] == 1
    assert result["full_top_five_verification"]["scored"] == 9
    assert (
        result["full_top_five_verification"]["accepted_without_official_test_judgment"]
        == 1
    )
    assert result["pair"]["paired_f1_uncertainty"]["groups"] == 3
    assert result["replicates"]["f1_sample_sd"] == 0
    assert set(result["judged_pair_cascades"]) == {"hybrid", "reranked"}
    assert bench.audit_predictions(result)
    assert bench.evaluate("wdc") == result


def test_unseen_freeze_pins_validation_selected_backbone(tmp_path, monkeypatch):
    from cataloggraph.models import MODEL, ROBERTA, ROBERTA_REVISION

    monkeypatch.chdir(tmp_path)
    for dirname, name, ap in (("unseen", MODEL, 0.6), ("unseen-roberta", ROBERTA, 0.7)):
        folder = Path("models") / dirname
        cross = folder / "cross"
        cross.mkdir(parents=True)
        for required in (
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (cross / required).write_bytes(b"fixture")
        for filename in ("fast.joblib", "logistic.joblib", "gbdt.joblib"):
            (folder / filename).write_bytes(b"fixture")
        np.save(folder / "fast-valid.npy", np.array([0.9, 0.1]))
        np.save(folder / "cross-valid.npy", np.array([0.9, 0.1]))
        write_json(
            folder / "selection.json",
            dict(
                seed=17,
                backbone=name,
                max_length=192,
                epochs=[
                    dict(average_precision=ap, epoch=1, epoch_and_validation_seconds=2)
                ],
                blends={"1.0": dict(average_precision=ap, f1=0.7)},
                neural_weight=1.0,
                threshold=0.5,
            ),
        )
    Path("data/raw").mkdir(parents=True)
    for file in ("80pair.zip", "val_pair.zip"):
        (Path("data/raw") / file).write_bytes(b"fixture")
    write_json("reports/unseen-development.json", {})

    def read(split):
        r = {"id": split, "entity_id": split}
        return [(r, r), (r, r)], np.array([1, 0])

    monkeypatch.setattr(bench.unseen, "read", read)
    frozen = bench.freeze("unseen", "models/unseen")
    assert frozen["model"] == ROBERTA and frozen["revision"] == ROBERTA_REVISION
    assert frozen["folder"] == "models/unseen-roberta"
    assert "models/unseen-roberta/cross/model.safetensors" in frozen["artifact_sha256"]
    assert frozen["precision_operating_point"]["validation"] is None
