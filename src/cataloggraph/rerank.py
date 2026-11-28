"""Score the frozen 100-candidate hybrid pool with the training-only cheap matcher."""

import time

import numpy as np

from .benchmark import gold, ranking_scores, retrieve_arrays, select_retrieval
from .data import pairs, sha256, table, write_json, staging_file
from .models import FastScorer
from .retrieval import CACHE, K, fusion


def reorder(candidates, probabilities, weight):
    positions = np.arange(candidates.shape[1])
    prior = 1 / np.log2(positions + 2)
    scores = weight * probabilities + (1 - weight) * prior
    ordering = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(candidates, ordering, axis=1)


def prepare():
    cfg = select_retrieval()
    ids, lex, dense = retrieve_arrays()
    dense = (
        np.load(CACHE / "trained.npy") if cfg["dense_family"] == "trained" else dense
    )
    pool = fusion(lex, dense, cfg["dense_weight"])
    a, b = table("A"), table("B")
    left = [a[k] for k in ids["left"]]
    right = [b[k] for k in ids["right"]]
    model = FastScorer.load("models/fast.joblib")
    chunks = []
    start = time.perf_counter()
    for i in range(0, len(left), 16):
        batch = [
            (left[j], right[pos])
            for j in range(i, min(i + 16, len(left)))
            for pos in pool[j]
        ]
        chunks.append(model.predict_proba(batch).reshape(-1, K))
    scores = np.concatenate(chunks)
    elapsed = time.perf_counter() - start
    truth = gold(pairs("valid"))
    trials = {
        str(w): ranking_scores(reorder(pool, scores, w), ids, truth)
        for w in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    best = max(trials, key=lambda w: trials[w]["5"]["recall"])
    ranks = reorder(pool, scores, float(best))
    with staging_file(CACHE / "reranked.npy") as tmp, tmp.open("wb") as stream:
        np.save(stream, ranks)
    write_json(
        CACHE / "rerank.json",
        dict(
            model="models/fast.joblib",
            model_sha256=sha256("models/fast.joblib"),
            fused_dense_weight=cfg["dense_weight"],
            dense_family=cfg["dense_family"],
            ids_sha256=sha256(CACHE / "ids.json"),
            input_ranks_sha256={
                kind: sha256(CACHE / (kind + ".npy"))
                for kind in ("lexical", cfg["dense_family"])
            },
            learned_weight=float(best),
            validation=trials,
            selection="maximize validation recall at 5",
            cheap_pairs=int(scores.size),
            score_seconds=elapsed,
            ranks_sha256=sha256(CACHE / "reranked.npy"),
        ),
    )


if __name__ == "__main__":
    prepare()
