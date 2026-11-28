import json
from threading import RLock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cataloggraph.api import create_app
from cataloggraph.servingstore import CatalogStore, Conflict


def item(id_, title):
    return {"id": id_, "source": "shop-" + id_, "title": title}


class RecordingModels:
    def __init__(self):
        self.version = "weights-v1"
        self.lock = RLock()
        self.pairs = []

    def get(self, name):
        return self.version + name, self

    def predict_proba(self, pairs):
        self.pairs.extend(pairs)
        return np.array(
            [
                0.95 if a["title"].split()[0] == b["title"].split()[0] else 0.02
                for a, b in pairs
            ]
        )

    def vectors(self, rows):
        return "encoder-v1", np.ones((len(rows), 3))


def test_match_key_content_order_and_model_version(tmp_path):
    models = RecordingModels()
    client = TestClient(create_app(root=tmp_path, models=models))
    left, right = item("a", "Monitor X12"), item("b", "24 inch X12 monitor")

    def score(a, b):
        r = client.post("/match", json={"left": a, "right": b})
        assert r.status_code == 200
        return r.json()

    assert not score(left, right)["cached"]
    assert score(right, left)["cached"]
    assert score(dict(left, id="new-id", source="another store"), right)["cached"]
    assert len(models.pairs) == 1
    first_order = models.pairs[0]
    assert set(first_order[0]) == {"title", "description", "brand"}
    models.version = "weights-v2"
    assert not score(right, left)["cached"]
    assert models.pairs[-1] == first_order
    assert not score(dict(left, brand="Dell"), right)["cached"]


def test_publish_edit_rebuild_and_reopen(tmp_path):
    models = RecordingModels()
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/graph-protocol.json").write_text(json.dumps({"config": {}}))
    client = TestClient(create_app(root=tmp_path, models=models))
    rows = [item("a", "Dell X12"), item("b", "Dell X12 24-inch")]
    assert client.put("/catalog", json={"records": rows}).json() == {
        "changed": 2,
        "catalog_revision": 1,
    }
    assert client.put("/catalog", json={"records": rows}).json() == {
        "changed": 0,
        "catalog_revision": 1,
    }
    assert client.put(
        "/catalog", json={"records": rows, "expected_revision": 0}
    ).json() == {"changed": 0, "catalog_revision": 1}
    assert client.get("/catalog", params={"q": "24-inCH"}).json()["total"] == 1
    assert client.get("/catalog", params={"q": "%"}).json()["total"] == 0
    first = client.post("/catalog/rebuild", json={"budget": 1}).json()
    version = first["version"]
    assert (
        first["verification_requests"],
        first["neural_evaluations"],
        first["neural_cache_hits"],
    ) == (1, 1, 0)
    replay = client.post("/catalog/rebuild", json={"budget": 1}).json()
    assert replay["version"] == version
    assert (
        replay["verification_requests"],
        replay["neural_evaluations"],
        replay["neural_cache_hits"],
    ) == (1, 0, 1)
    graph = client.get("/catalog/clusters").json()
    assert graph["clusters"] == [["a", "b"]]
    assert graph["calls"] == len(graph["traces"]) == 1
    assert len(graph["decisions"]) == 1
    assert (
        client.put(
            "/catalog",
            json={"records": [dict(rows[0], title="Acer V4")], "expected_revision": 1},
        ).json()["changed"]
        == 1
    )
    assert client.get("/catalog/clusters").status_code == 409
    assert (
        client.post("/catalog/rebuild", json={"expected_revision": 1}).status_code
        == 409
    )
    assert (
        client.put(
            "/catalog", json={"records": rows, "expected_revision": 1}
        ).status_code
        == 409
    )
    assert (
        client.get("/catalog/clusters", params={"version": version}).json()["records"][
            0
        ]["title"]
        == "Dell X12"
    )
    new = client.post("/catalog/rebuild", json={}).json()
    assert new["verification_requests"] == new["neural_evaluations"] == 0
    assert client.get("/catalog/clusters").json()["clusters"] == [["a"], ["b"]]
    assert new["version"] != version
    reopened = TestClient(create_app(root=tmp_path, models=models))
    assert reopened.get("/catalog/clusters").json()["records"][0]["title"] == "Acer V4"
    store = CatalogStore(tmp_path / "artifacts/catalog.sqlite")
    with pytest.raises(Conflict):
        store.publish(1, {}, {})
    assert store.build()["version"] == new["version"]


def test_missing_artifacts_and_validation(tmp_path):
    client = TestClient(create_app(root=tmp_path))
    a, b = item("a", "Dell X1"), item("b", "Dell X2")
    assert client.get("/health").json()["model_files"] == {
        "fast": False,
        "cross": False,
    }
    for model in ["fast", "cross"]:
        assert (
            client.post(
                "/match", json={"left": a, "right": b, "model": model}
            ).status_code
            == 503
        )
    assert (
        client.post(
            "/match", json={"left": dict(a, entity_id="secret"), "right": b}
        ).status_code
        == 422
    )
    assert client.put("/catalog", json={"records": [a, a]}).status_code == 422
    assert (
        client.put("/catalog", json={"records": [dict(a, title="   ")]}).status_code
        == 422
    )
    assert client.post("/catalog/rebuild", json={"budget": -1}).status_code == 422
    assert client.post("/catalog/rebuild", json={}).status_code == 503
    assert client.get("/catalog/clusters").status_code == 404
