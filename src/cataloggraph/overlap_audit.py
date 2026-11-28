"""Post-freeze exact-pair overlap sensitivity. Reuses recorded ranks, scores and thresholds."""

from pathlib import Path

import numpy as np

from cataloggraph.benchmark import (
    bootstrap_delta,
    check_files,
    gold,
    load_json,
    ranking_scores,
    recall_delta,
    retrieve_arrays,
)
from cataloggraph.data import WDC, pairs, sha256, table, write_json
from cataloggraph.metrics import classification
from cataloggraph.retrieval import CACHE, fusion


def audit():
    lock_path = Path("reports/wdc-lock.json")
    lock = load_json(lock_path)
    test = load_json("reports/wdc-test.json")
    if sha256(lock_path) != test["lock_sha256"]:
        raise ValueError("Test report and lock do not agree")
    ranks_path = [
        CACHE / (n + ".npy") for n in ("lexical", "dense", "trained", "reranked")
    ]
    check_files(
        {
            p: lock["artifact_sha256"][p.as_posix()]
            for p in [WDC, CACHE / "ids.json", *ranks_path]
        }
    )
    pred = test["predictions"]
    check_files({pred["path"]: pred["sha256"]})
    train, valid = [{(a, b) for a, b, _ in pairs(s)} for s in ("train", "valid")]
    rows = pairs("test")
    keep = np.asarray([(a, b) not in train and (a, b) not in valid for a, b, _ in rows])
    subset = [r for r, k in zip(rows, keep) if k]
    positive = gold(subset)
    ids, lex, dense = retrieve_arrays()
    tuned = np.load(CACHE / "trained.npy")
    family = lock["retrieval"]["dense_family"]
    hybrid = fusion(
        lex, tuned if family == "trained" else dense, lock["retrieval"]["dense_weight"]
    )
    matrices = {
        "bm25": lex,
        "dense": dense,
        "trained": tuned,
        "hybrid": hybrid,
        "reranked": np.load(CACHE / "reranked.npy"),
    }
    left = table("A")
    with np.load(pred["path"], allow_pickle=False) as bundle:
        if list(zip(bundle["left"], bundle["right"])) != [(a, b) for a, b, _ in rows]:
            raise ValueError(
                "Prediction archive row order differs from the official test file"
            )
        y = bundle["labels"][keep]
        pair_methods = {}
        decisions = {}
        for name, full in test["pair"]["methods"].items():
            frozen_threshold = full["threshold"]
            scores = bundle[name][keep]
            pair_methods[name] = classification(y, scores, frozen_threshold)
            decisions[name] = scores >= frozen_threshold
        baseline = test["pair"]["selected_fast"]
        ci = bootstrap_delta(
            y.astype(bool),
            decisions["blend"],
            decisions[baseline],
            [left[a]["entity_id"] for a, _, _ in subset],
        )
    if pair_methods["blend"] != test["pairs_absent_from_both_development_files"]:
        raise ValueError(
            "Novel-pair replay differs from the originally frozen evaluation"
        )
    result = dict(
        protocol="WDC Block Medium",
        analysis="Post hoc sensitivity audit; all thresholds, checkpoints and rankings are the original frozen artifacts.",
        exclusion="Remove test (ltable_id, rtable_id) pairs appearing in either development pair file. This is pair-disjoint, and products can still recur.",
        lock_sha256=sha256(lock_path),
        original_report_sha256=sha256("reports/wdc-test.json"),
        predictions_sha256=pred["sha256"],
        original_pairs=len(rows),
        original_positives=sum(v for _, _, v in rows),
        overlap_train=sum((a, b) in train for a, b, _ in rows),
        overlap_valid=sum((a, b) in valid for a, b, _ in rows),
        excluded_pairs=int((~keep).sum()),
        excluded_positives=sum(v for (_, _, v), k in zip(rows, keep) if not k),
        remaining_pairs=len(subset),
        remaining_positives=sum(v for _, _, v in subset),
        working_corpus={"queries": len(ids["left"]), "references": len(ids["right"])},
        retrieval={
            name: ranking_scores(mat, ids, positive) for name, mat in matrices.items()
        },
        retrieval_delta_vs_bm25={
            name: {
                str(k): recall_delta(matrices[name], lex, ids, positive, k, left)
                for k in (5, 20, 100)
            }
            for name in ("hybrid", "reranked")
        },
        pair_methods=pair_methods,
        paired_f1_delta_vs_selected_cheap=ci,
    )
    write_json("reports/wdc-overlap-audit.json", result)
