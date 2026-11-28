"""Build the fixed ALASKA retrieval universe independently within each catalog."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .graph import pair


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def top_edges(ids, similarity, k):
    # Stable tie-break by ID because caller sorts both similarity axes by ID.
    np.fill_diagonal(similarity, -np.inf)
    best = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    return {
        pair(ids[i], ids[j])
        for i, row in enumerate(best)
        for j in row
        if similarity[i, j] > 0
    }


def candidate_pairs(rows, vectors, k=20):
    if len(rows) < 2:
        return []
    if len(rows) != len(vectors):
        raise ValueError("Embedding rows must match the listing file")
    order = sorted(range(len(rows)), key=lambda i: rows[i]["id"])
    ids = [rows[i]["id"] for i in order]
    titles = [rows[i]["title"] for i in order]
    vectors = np.asarray(vectors)[order]
    if len(rows) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Embedding rows must match the listing file")
    vectors = vectors / np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )
    dense = top_edges(ids, vectors @ vectors.T, k)
    lexical = set()
    if any(title.strip() for title in titles):
        matrix = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32
        ).fit_transform(titles)
        lexical = top_edges(ids, (matrix @ matrix.T).toarray(), k)
    return sorted(dense | lexical)


def build(folder, split, k=20):
    path = folder / f"{split}.jsonl"
    rows = read_rows(path)
    vectors_path = folder / f"{split}-vectors.npy"
    union = candidate_pairs(rows, np.load(vectors_path), k)
    out = folder / f"{split}-candidates.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for left, right in union:
            f.write(json.dumps(dict(left=left, right=right)) + "\n")
    return dict(
        records=len(rows),
        union=len(union),
        candidates_sha256=digest(out),
        vectors_sha256=digest(vectors_path),
        records_sha256=digest(path),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data/alaska"))
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--split", choices=("calibration", "test"), required=True)
    args = p.parse_args()
    print(json.dumps(build(args.folder, args.split, args.k)))
