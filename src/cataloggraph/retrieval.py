"""Label-blind search over full WDC table B, with a common output budget per query."""

import json
import time
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from .data import WDC, WDC_HASH, sha256, table, write_json, staging_file
from .models import DenseEncoder, REVISION

CACHE = Path("data/cache/retrieval")
K = 100


def lexical_text(record):
    return " ".join(str(record.get(k) or "") for k in ("title", "brand"))


class BM25:
    """Sparse BM25 with b=.75, k1=1.2 and binary query term weights."""

    def __init__(self, docs):
        self.vectorizer = CountVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        tf = self.vectorizer.fit_transform(docs).tocsr()
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        n = tf.shape[0]
        dfs = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((n - dfs + 0.5) / (dfs + 0.5))
        factor = 1.2 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))
        tf.data = (
            idf[tf.indices]
            * 2.2
            * tf.data
            / (tf.data + np.repeat(factor, np.diff(tf.indptr)))
        ).astype(np.float32)
        self.postings = tf.T.tocsr()

    def search(self, texts, k):
        q = self.vectorizer.transform(texts)
        q.data[:] = 1
        hits = (q @ self.postings).tocsr()
        ranks = np.full((len(texts), k), -1, dtype=np.int32)
        for i in range(len(texts)):
            start, end = hits.indptr[i : i + 2]
            ids, vals = hits.indices[start:end], hits.data[start:end]
            rank = np.lexsort((ids, -vals))[:k]
            ranks[i, : len(rank)] = ids[rank]
        return ranks


def fusion(lex, dense, weight, offset=30):
    result = []
    for a, b in zip(lex, dense):
        votes = {}
        for ranking, w in ((a, 1 - weight), (b, weight)):
            for i, r in enumerate(ranking):
                if r >= 0:
                    votes[int(r)] = votes.get(int(r), 0) + w / (offset + i + 1)
        result.append(sorted(votes, key=lambda r: (-votes[r], r))[:K])
    return np.array(result)


def build(mode):
    if sha256(WDC) != WDC_HASH:
        raise ValueError("WDC archive digest mismatch")
    CACHE.mkdir(parents=True, exist_ok=True)
    left, right = table("A"), table("B")
    write_json(CACHE / "ids.json", dict(left=list(left), right=list(right)))
    start = time.perf_counter()
    if mode == "lexical":
        index = BM25([lexical_text(r) for r in right.values()])
        indexed = time.perf_counter() - start
        texts = [lexical_text(r) for r in left.values()]
        ranks = np.concatenate(
            [index.search(texts[i : i + 32], K) for i in range(0, len(texts), 32)]
        )
        info = dict(
            index_seconds=indexed,
            query_seconds=time.perf_counter() - start - indexed,
            indexed=len(right),
            queries=len(left),
            k=K,
        )
    elif mode in ("dense", "trained"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        faiss.omp_set_num_threads(6)
        encoder = (
            DenseEncoder("models/encoder") if mode == "trained" else DenseEncoder()
        )
        loaded = time.perf_counter()
        vectors = encoder.encode(list(right.values()))
        encoded = time.perf_counter()
        index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 64
        index.hnsw.efSearch = 128
        index.add(vectors)
        built = time.perf_counter()
        q = encoder.encode(list(left.values()))
        ready = time.perf_counter()
        _, ranks = index.search(q, K)
        searched = time.perf_counter()
        path = CACHE / (mode + ".faiss")
        with staging_file(path) as tmp:
            faiss.write_index(index, str(tmp))
        # Label-independent exact-neighbor audit on a seeded sample of table A.
        choice = np.random.default_rng(17).choice(
            len(q), size=min(128, len(q)), replace=False
        )
        flat = faiss.IndexFlatIP(vectors.shape[1])
        flat.add(vectors)
        _, reference = flat.search(q[choice], K)
        exact_overlap = np.mean(
            [len(set(a) & set(b)) / K for a, b in zip(ranks[choice], reference)]
        )
        latency = []
        for i in choice:
            t = time.perf_counter()
            index.search(q[i : i + 1], K)
            latency.append((time.perf_counter() - t) * 1000)
        info = dict(
            indexed=len(right),
            queries=len(left),
            k=K,
            revision=REVISION,
            weights_sha256=sha256(Path("models/encoder/model.safetensors"))
            if mode == "trained"
            else None,
            faiss_cpu_threads=6,
            m=32,
            ef_search=128,
            ef_construction=64,
            encode_reference_seconds=encoded - start,
            reference_timing_scope="model setup, loading and reference encoding",
            setup_and_load_seconds=loaded - start,
            reference_encoding_only_seconds=encoded - loaded,
            build_seconds=built - encoded,
            query_encode_seconds=ready - built,
            batch_search_seconds=searched - ready,
            index_bytes=path.stat().st_size,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
            if encoder.device == "cuda"
            else None,
            index_sha256=sha256(path),
            single_search_p50_ms=float(np.median(latency)),
            single_search_p95_ms=float(np.percentile(latency, 95)),
            exact_top100_overlap=float(exact_overlap),
            audit_queries=len(choice),
        )
    else:
        raise ValueError(mode)
    with staging_file(CACHE / (mode + ".npy")) as tmp, tmp.open("wb") as stream:
        np.save(stream, ranks)
    info.update(
        total_seconds=time.perf_counter() - start,
        ranks_sha256=sha256(CACHE / (mode + ".npy")),
        archive_sha256=WDC_HASH,
        ids_sha256=sha256(CACHE / "ids.json"),
    )
    write_json(CACHE / (mode + ".json"), info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
