import csv
import io
import json
import zipfile

import faiss
import numpy as np
from fastapi.testclient import TestClient

from cataloggraph import servingsearch
from cataloggraph.api import create_app
from cataloggraph.data import sha256
from cataloggraph.models import REVISION


def prepare_index(root, monkeypatch):
    ids = ["r0", "r1", "r2"]
    base = root / "data/cache/retrieval"
    base.mkdir(parents=True)
    (base / "ids.json").write_text(json.dumps({"right": ids}))
    vectors = np.eye(3, 384, dtype=np.float32)
    index = faiss.IndexFlatIP(384)
    index.add(vectors)
    path = base / "dense.faiss"
    faiss.write_index(index, str(path))
    raw = root / "data/raw/wdc-block.zip"
    raw.parent.mkdir()
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerow(["id", "title", "brand", "page_url", "cluster_id"])
    for r in ids:
        writer.writerow(
            [r, "Title " + r, "Example", "https://products.example/a", "never-expose"]
        )
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("benchmark/tableB.csv", rows.getvalue())
    monkeypatch.setattr(servingsearch, "WDC_HASH", sha256(raw))
    (base / "dense.json").write_text(
        json.dumps(
            {
                "revision": REVISION,
                "archive_sha256": sha256(raw),
                "index_sha256": sha256(path),
                "indexed": 3,
                "index_bytes": path.stat().st_size,
            }
        )
    )
    return base


class QueryEncoder:
    def vectors(self, rows):
        assert rows == [{"title": "camera"}]
        vector = np.zeros((1, 384), dtype=np.float32)
        vector[0, 1] = 1
        return REVISION, vector


def test_search_actual_index_order_and_provenance(tmp_path, monkeypatch):
    base = prepare_index(tmp_path, monkeypatch)
    client = TestClient(create_app(root=tmp_path, models=QueryEncoder()))
    reply = client.get("/search", params={"q": " camera ", "k": 2})
    assert reply.status_code == 200
    data = reply.json()
    assert data["catalog_size"] == 3 and data["cold_index"]
    assert len(data["results"]) == 2
    assert data["results"][0] == {
        "id": "r1",
        "title": "Title r1",
        "source": "products.example",
        "brand": "Example",
        "rank": 1,
        "cosine_similarity": 1.0,
    }
    assert data["timing_ms"]["service_total"] >= data["timing_ms"]["faiss_search"]
    assert data["encoder_revision"] == REVISION
    assert not client.get("/search", params={"q": "camera", "k": 1}).json()[
        "cold_index"
    ]
    (base / "ids.json").write_text(json.dumps({"right": ["r0", "r2", "r1"]}))
    restart = TestClient(create_app(root=tmp_path, models=QueryEncoder()))
    assert restart.get("/search", params={"q": "camera"}).status_code == 503


def test_search_missing_or_invalid_query(tmp_path):
    client = TestClient(create_app(root=tmp_path))
    assert client.get("/search", params={"q": "  "}).status_code == 422
    assert client.get("/search", params={"q": "camera", "k": 101}).status_code == 422
    assert client.get("/search", params={"q": "camera"}).status_code == 503


def test_hosted_explorer_preflight_is_scoped_to_inference(tmp_path, monkeypatch):
    origin = "https://catalog.example"
    monkeypatch.setenv("CATALOGGRAPH_EXPLORER_ORIGIN", origin)
    client = TestClient(create_app(root=tmp_path))
    headers = {
        "Origin": origin,
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Private-Network": "true",
    }
    response = client.options("/search", headers=headers)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert (
        "access-control-allow-origin"
        not in client.options("/catalog/rebuild", headers=headers).headers
    )
    assert (
        "access-control-allow-origin"
        not in client.options(
            "/search", headers={**headers, "Origin": "https://other.example"}
        ).headers
    )


def test_trained_search_pairs_encoder_with_its_own_index(tmp_path, monkeypatch):
    import shutil

    base = prepare_index(tmp_path, monkeypatch)
    monkeypatch.setenv("CATALOGGRAPH_SEARCH_ENCODER", "trained")
    weights = tmp_path / "models/encoder/model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"test checkpoint")
    manifest = json.loads((base / "dense.json").read_text())
    manifest.update(
        weights_sha256=sha256(weights), ids_sha256=sha256(base / "ids.json")
    )
    shutil.copyfile(base / "dense.faiss", base / "trained.faiss")
    (base / "trained.json").write_text(json.dumps(manifest))

    class LearnedEncoder:
        def __init__(self, path, device=None):
            assert path == weights.parent

        def encode(self, rows):
            vector = np.zeros((1, 384), dtype=np.float32)
            vector[0, 2] = 1
            return vector

    monkeypatch.setattr(servingsearch, "DenseEncoder", LearnedEncoder)
    client = TestClient(create_app(root=tmp_path, models=QueryEncoder()))
    result = client.get("/search", params={"q": "camera", "k": 1}).json()
    assert result["results"][0]["id"] == "r2"
    assert result["encoder_family"] == "trained" and result[
        "encoder_weights_sha256"
    ] == sha256(weights)
    weights.write_bytes(b"different checkpoint")
    restart = TestClient(create_app(root=tmp_path, models=QueryEncoder()))
    assert restart.get("/search", params={"q": "camera"}).status_code == 503
