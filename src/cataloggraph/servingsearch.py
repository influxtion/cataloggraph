"""Serve product-title queries against the measured, frozen WDC reference index."""

import csv
import io
import json
import logging
import os
import time
import zipfile
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit

from fastapi import HTTPException

from .data import WDC_HASH, sha256
from .models import DenseEncoder, REVISION

LOG = logging.getLogger(__name__)


class ReferenceSearch:
    def __init__(self, root, models, family=None):
        self.root = Path(root)
        self.family = (
            family
            if family is not None
            else os.getenv("CATALOGGRAPH_SEARCH_ENCODER", "frozen")
        )
        self.weights = None
        self.trained_encoder = None
        self.models = models
        self.lock = RLock()
        self.index = None
        self.catalog = []
        self.identity = None
        self.threads = 1

    def load(self):
        import faiss

        base = self.root / "data/cache/retrieval"
        if self.family not in {"frozen", "trained"}:
            raise ValueError("Unknown reference encoder family")
        stem = "dense" if self.family == "frozen" else "trained"
        path = base / (stem + ".faiss")
        manifest = json.loads((base / (stem + ".json")).read_text(encoding="utf-8-sig"))
        weights = manifest.get("weights_sha256")
        if self.family == "trained":
            if (
                not weights
                or not manifest.get("index_sha256")
                or not manifest.get("ids_sha256")
            ):
                raise ValueError("Incomplete learned index identity")
        elif weights:
            raise ValueError("Frozen reference index declares fine-tuned weights")
        ids_path = base / "ids.json"
        ids = json.loads(ids_path.read_text(encoding="utf-8-sig"))["right"]
        archive = self.root / "data/raw/wdc-block.zip"
        if (
            manifest["revision"] != REVISION
            or manifest["archive_sha256"] != WDC_HASH
            or sha256(archive) != WDC_HASH
        ):
            raise ValueError(
                "Dense index manifest disagrees with pinned corpus or encoder"
            )
        if (
            path.stat().st_size != manifest["index_bytes"]
            or len(ids) != manifest["indexed"]
        ):
            raise ValueError("Dense index dimensions disagree with manifest")
        # Earlier offline benchmark manifests contain sizes and the ranking digest.
        index_sha = sha256(path)
        if manifest.get("index_sha256", index_sha) != index_sha:
            raise ValueError("Dense index digest disagrees with manifest")
        ids_sha = sha256(ids_path)
        if manifest.get("ids_sha256", ids_sha) != ids_sha:
            raise ValueError("Dense row map digest disagrees with manifest")
        index = faiss.read_index(str(path))
        if index.ntotal != len(ids) or index.d != 384:
            raise ValueError("Unexpected dense index dimensions")
        rows = []
        with zipfile.ZipFile(archive) as source:
            (member,) = [n for n in source.namelist() if n.endswith("/tableB.csv")]
            with source.open(member) as contents:
                for position, row in enumerate(
                    csv.DictReader(
                        io.TextIOWrapper(contents, encoding="utf-8-sig", newline="")
                    )
                ):
                    if position >= len(ids) or row["id"] != ids[position]:
                        raise ValueError(
                            "Dense row map differs from reference archive order"
                        )
                    try:
                        domain = urlsplit(row["page_url"]).hostname or ""
                    except ValueError:
                        domain = ""
                    rows.append((row["id"], row["title"], row["brand"], domain))
        if len(rows) != len(ids):
            raise ValueError("Incomplete reference metadata")
        # Publish the complete immutable index and matching row map together.
        self.index, self.catalog, self.identity = index, rows, index_sha
        self.threads = manifest.get("faiss_cpu_threads", 1)
        self.weights = weights

    def encode(self, query):
        rows = [{"title": query}]
        if self.family == "frozen":
            return self.models.vectors(rows)
        with self.lock:
            try:
                if self.trained_encoder is None:
                    checkpoint = self.root / "models/encoder"
                    if sha256(checkpoint / "model.safetensors") != self.weights:
                        raise ValueError(
                            "Learned encoder weights differ from the index manifest"
                        )
                    self.trained_encoder = DenseEncoder(
                        checkpoint, device=os.getenv("CATALOGGRAPH_DEVICE")
                    )
                return REVISION, self.trained_encoder.encode(rows)
            except Exception as exc:
                LOG.exception(
                    "Could not encode a query using the learned index checkpoint"
                )
                raise HTTPException(
                    503,
                    "Learned query encoder unavailable or incompatible with the index",
                ) from exc

    def search(self, query, k):
        import faiss

        start = time.perf_counter()
        with self.lock:
            cold = self.index is None
            if cold:
                try:
                    self.load()
                except Exception as exc:
                    LOG.exception("Could not initialize WDC reference search")
                    raise HTTPException(
                        503, "WDC index or reference metadata unavailable"
                    ) from exc
        ready = time.perf_counter()
        revision, vector = self.encode(query)
        if revision != REVISION:
            raise HTTPException(503, "Query encoder revision differs from the index")
        encoded = time.perf_counter()
        faiss.omp_set_num_threads(self.threads)
        distances, indices = self.index.search(vector, min(k, len(self.catalog)))
        searched = time.perf_counter()
        results = []
        for score, position in zip(distances[0], indices[0], strict=True):
            if position < 0:
                continue
            id_, title, brand, source = self.catalog[position]
            results.append(
                {
                    "id": id_,
                    "title": title,
                    "brand": brand,
                    "source": source,
                    "rank": len(results) + 1,
                    "cosine_similarity": float(score),
                }
            )
        return {
            "query": query,
            "method": (
                "Fine-tuned MiniLM" if self.family == "trained" else "Frozen MiniLM"
            )
            + " + Faiss HNSW",
            "encoder_family": self.family,
            "encoder_weights_sha256": self.weights,
            "encoder_revision": revision,
            "index_sha256": self.identity,
            "catalog_size": len(self.catalog),
            "cold_index": cold,
            "results": results,
            "timing_ms": {
                "index_ready": (ready - start) * 1000,
                "encode": (encoded - ready) * 1000,
                "faiss_search": (searched - encoded) * 1000,
                "service_total": (time.perf_counter() - start) * 1000,
            },
        }
