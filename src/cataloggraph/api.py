"""Local inference service. Launch with uvicorn cataloggraph.api:app from the checkout."""

import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
from threading import RLock
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .servingstore import CatalogStore, Conflict, digest, pair_key

LOG = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent


class ExplorerCORS(CORSMiddleware):
    async def __call__(self, scope, receive, send):
        if scope.get("path") in {"/match", "/search"}:
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Listing(Strict):
    id: str = Field(min_length=1, max_length=512)
    title: str = Field(min_length=1, max_length=1000)
    source: str = Field(min_length=1, max_length=256)
    brand: str = Field(default="", max_length=256)
    description: str = Field(default="", max_length=16000)


class MatchRequest(Strict):
    left: Listing
    right: Listing
    model: Literal["fast", "cross"] = "fast"


class Upsert(Strict):
    records: list[Listing] = Field(min_length=1, max_length=500)
    expected_revision: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({row.id for row in self.records}) != len(self.records):
            raise ValueError("Duplicate listing IDs in one batch")
        return self


class Rebuild(Strict):
    budget: int = Field(default=0, ge=0, le=2048)
    policy: Literal["impact", "uncertainty"] = "impact"
    expected_revision: int | None = Field(default=None, ge=0)


def fingerprint(files):
    hasher = hashlib.sha256()
    for file in files:
        hasher.update(file.name.encode())
        with file.open("rb") as stream:
            hasher.update(hashlib.file_digest(stream, "sha256").digest())
    return hasher.hexdigest()


class Models:
    """Pin loaded weights and code identities for the lifetime of a service process."""

    def __init__(self, root):
        self.root = root
        self.lock = RLock()
        self.loaded = {}
        self.encoder = None

    def get(self, name):
        with self.lock:
            if name not in self.loaded:
                path = (
                    self.root
                    / "models"
                    / ("fast.joblib" if name == "fast" else "cross")
                )
                if not path.exists():
                    raise HTTPException(503, f"Missing {name} model artifact")
                try:
                    from .models import CrossScorer, FastScorer

                    files = (
                        [path]
                        if path.is_file()
                        else sorted(p for p in path.rglob("*") if p.is_file())
                    )
                    version = fingerprint([HERE / "models.py", HERE / "api.py", *files])
                    scorer = (
                        FastScorer.load(path)
                        if name == "fast"
                        else CrossScorer.load(
                            path, device=os.getenv("CATALOGGRAPH_DEVICE")
                        )
                    )
                    self.loaded[name] = version, scorer
                except Exception as exc:
                    LOG.exception("Could not initialize %s scorer", name)
                    raise HTTPException(503, f"Could not load {name} model") from exc
            return self.loaded[name]

    def vectors(self, rows):
        with self.lock:
            try:
                from .models import DenseEncoder, REVISION

                if self.encoder is None:
                    self.encoder = DenseEncoder(device=os.getenv("CATALOGGRAPH_DEVICE"))
                return REVISION, self.encoder.encode(rows)
            except Exception as exc:
                LOG.exception("Could not encode local catalog")
                raise HTTPException(503, "Dense encoder unavailable") from exc


def features(row):
    return {key: row.get(key, "") for key in ("title", "brand", "description")}


def score_many(store, models, name, pairs):
    version, scorer = models.get(name)
    keys, pending = [], {}
    for left, right in pairs:
        a, b = sorted((features(left), features(right)), key=digest)
        key = pair_key(a, b, version)
        keys.append(key)
        pending[key] = (a, b)
    known = store.scores(list(pending))
    missing = [k for k in pending if k not in known]
    if missing:
        try:
            with models.lock:
                scores = scorer.predict_proba([pending[k] for k in missing])
            fresh = {k: float(p) for k, p in zip(missing, scores, strict=True)}
            if any(not math.isfinite(p) or not 0 <= p <= 1 for p in fresh.values()):
                raise ValueError("Invalid model probability")
        except Exception as exc:
            LOG.exception("Pair scoring failed")
            raise HTTPException(503, "Model inference unavailable") from exc
        store.save_scores(fresh)
    else:
        fresh = {}
    return (
        version,
        [known[k] if k in known else fresh[k] for k in keys],
        len(keys) - len(missing),
    )


def create_app(root=None, db_path=None, models=None, search=None):
    from .servingsearch import ReferenceSearch

    root = Path(root or os.getenv("CATALOGGRAPH_ROOT", ".")).resolve()
    store = CatalogStore(
        db_path or os.getenv("CATALOGGRAPH_DB") or root / "artifacts/catalog.sqlite"
    )
    models = models or Models(root)
    search = search or ReferenceSearch(root, models)
    app = FastAPI(title="CatalogGraph", version="0.1.0")
    # An operator may trust a particular hosted explorer for pair scoring.
    origins = ["http://127.0.0.1:4173", "http://localhost:4173"]
    cors_options = {}
    if origin := os.getenv("CATALOGGRAPH_EXPLORER_ORIGIN"):
        origins.append(origin.rstrip("/"))
        if "allow_private_network" in inspect.signature(CORSMiddleware).parameters:
            cors_options["allow_private_network"] = True
    app.add_middleware(
        ExplorerCORS,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        **cors_options,
    )

    @app.exception_handler(Conflict)
    def conflict(_, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    def health():
        revision, count, _ = store.read(limit=0)
        return {
            "status": "ok",
            "catalog_revision": revision,
            "listings": count,
            "model_files": {
                "fast": (root / "models/fast.joblib").is_file(),
                "cross": (root / "models/cross/config.json").is_file(),
            },
        }

    @app.get("/search")
    def search_reference(
        q: str = Query(min_length=1, max_length=1000), k: int = Query(10, ge=1, le=100)
    ):
        query = q.strip()
        if not query:
            raise HTTPException(422, "A product query is required")
        return search.search(query, k)

    @app.get("/catalog")
    def catalog(
        q: str = Query("", max_length=250),
        limit: int = Query(25, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ):
        revision, total, rows = store.read(q, limit, offset)
        return {"catalog_revision": revision, "total": total, "records": rows}

    @app.put("/catalog")
    def upsert(body: Upsert):
        return store.upsert(
            [r.model_dump() for r in body.records], body.expected_revision
        )

    @app.post("/match")
    def match(body: MatchRequest):
        version, probabilities, hits = score_many(
            store,
            models,
            body.model,
            [(body.left.model_dump(), body.right.model_dump())],
        )
        return {
            "model": body.model,
            "model_version": version,
            "probability": probabilities[0],
            "cached": bool(hits),
        }

    @app.post("/catalog/rebuild")
    def rebuild(body: Rebuild):
        from .graph import GraphConfig, GraphPlan
        from .graph_candidates import candidate_pairs

        revision, count, rows = store.read(limit=2001)
        if body.expected_revision is not None and body.expected_revision != revision:
            raise Conflict("Catalog revision changed")
        if count > 2000:
            raise HTTPException(
                422, "Local exact-graph rebuild supports at most 2000 listings"
            )
        protocol = root / "reports/graph-protocol.json"
        if not protocol.is_file():
            raise HTTPException(503, "Calibrated graph protocol unavailable")
        try:
            config_data = json.loads(protocol.read_text(encoding="utf-8-sig"))["config"]
            config = GraphConfig(**config_data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOG.exception("Could not load graph protocol")
            raise HTTPException(503, "Invalid graph protocol artifact") from exc
        indexed = {r["id"]: r for r in rows}
        pairs = []
        versions = {}
        if count >= 2:
            versions["dense"], vectors = models.vectors(rows)
            pairs = candidate_pairs(rows, vectors)
        cheap = {}
        if pairs:
            versions["fast"], probs, _ = score_many(
                store, models, "fast", [(indexed[a], indexed[b]) for a, b in pairs]
            )
            cheap = dict(zip(pairs, probs))

        neural_cache_hits = 0

        def verify(keys):
            nonlocal neural_cache_hits
            versions["cross"], probs, neural_cache_hits = score_many(
                store, models, "cross", [(indexed[a], indexed[b]) for a, b in keys]
            )
            return probs

        graph = GraphPlan(rows, cheap, config).run_batch(
            verify, body.budget, body.policy
        )
        settings = {
            "policy": body.policy,
            "budget": body.budget,
            "config": config_data,
            "models": versions,
            "graph_code": fingerprint(
                [
                    HERE / f
                    for f in (
                        "api.py",
                        "graph.py",
                        "graph_candidates.py",
                        "graph_lexical.py",
                        "models.py",
                    )
                ]
            ),
        }
        result = {
            "settings": settings,
            "calls": graph.calls,
            "records": rows,
            "clusters": graph.clusters,
            "traces": graph.traces,
            "decisions": graph.decisions,
            "candidate_count": len(pairs),
        }
        version = store.publish(revision, settings, result)
        return {
            "version": version,
            "catalog_revision": revision,
            "clusters": len(graph.clusters),
            "calls": graph.calls,
            "verification_requests": graph.calls,
            "neural_evaluations": graph.calls - neural_cache_hits,
            "neural_cache_hits": neural_cache_hits,
        }

    @app.get("/catalog/clusters")
    def clusters(version: str | None = Query(None, pattern="^[0-9a-f]{64}$")):
        build = store.build(version)
        if build is None:
            raise HTTPException(404, "Catalog snapshot unavailable")
        if build["stale"] and version is None:
            raise Conflict("Catalog has changed; rebuild to publish current clusters")
        return build

    if (root / "web/dist/index.html").is_file():
        app.mount(
            "/explorer",
            StaticFiles(directory=root / "web/dist", html=True),
            name="explorer",
        )

        @app.get("/", include_in_schema=False)
        def home():
            return RedirectResponse("/explorer/")

    return app


app = create_app()
