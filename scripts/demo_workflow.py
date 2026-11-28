"""Demonstrate a real catalog correction using trained models and a fresh temporary DB."""

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def demonstrate(root, device):
    from unittest.mock import patch

    from fastapi.testclient import TestClient
    import torch

    from cataloggraph.data import sha256

    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(prefix="cataloggraph-demo-") as temporary:
        database = Path(temporary) / "demo.sqlite"
        # Importing the ASGI entry point also creates its default app. Keep both
        # app instances inside the isolated directory, including on first import.
        with patch.dict(
            os.environ,
            {
                "CATALOGGRAPH_DB": str(database),
                "CATALOGGRAPH_DEVICE": device,
                "CATALOGGRAPH_ROOT": str(root),
            },
        ):
            from cataloggraph.api import create_app

            with TestClient(create_app(root=root, db_path=database)) as client:
                first = {
                    "id": "north-297",
                    "source": "north.example",
                    "brand": "ASUS",
                    "title": "ASUS VS228H-P 21.5 inch Full HD LED monitor",
                }
                duplicate = {**first, "id": "display-107", "source": "display.example"}
                correction = {
                    **duplicate,
                    "brand": "Dell",
                    "title": "Dell UltraSharp U2723QE 27 inch 4K USB-C monitor",
                }

                def request(method, path, status=200, **kwargs):
                    response = client.request(method, path, **kwargs)
                    if response.status_code != status:
                        raise RuntimeError(
                            f"{method} {path}: expected {status}, got {response.status_code} {response.text}"
                        )
                    return response.json()

                initial = request(
                    "PUT",
                    "/catalog",
                    json={"records": [first, duplicate], "expected_revision": 0},
                )
                retried = request(
                    "PUT",
                    "/catalog",
                    json={"records": [first, duplicate], "expected_revision": 0},
                )
                before = request("POST", "/catalog/rebuild", json={"budget": 1})
                replay = request("POST", "/catalog/rebuild", json={"budget": 1})
                merged = request("GET", "/catalog/clusters")
                update = request(
                    "PUT",
                    "/catalog",
                    json={
                        "records": [correction],
                        "expected_revision": initial["catalog_revision"],
                    },
                )
                request("GET", "/catalog/clusters", status=409)
                match = request(
                    "POST",
                    "/match",
                    json={"left": first, "right": correction, "model": "cross"},
                )
                after = request("POST", "/catalog/rebuild", json={"budget": 1})
                split = request("GET", "/catalog/clusters")
                historical = request(
                    "GET", "/catalog/clusters", params={"version": before["version"]}
                )
                reversed_match = request(
                    "POST",
                    "/match",
                    json={"left": correction, "right": first, "model": "cross"},
                )
                expected_merged = [sorted([first["id"], duplicate["id"]])]
                expected_split = sorted([[first["id"]], [duplicate["id"]]])
                if (
                    merged["clusters"] != expected_merged
                    or split["clusters"] != expected_split
                ):
                    raise AssertionError(
                        "Expected an initial merge and a split after correcting the model"
                    )
                if (
                    historical["clusters"] != expected_merged
                    or historical["records"] != merged["records"]
                    or not historical["stale"]
                ):
                    raise AssertionError(
                        "Historical snapshot did not preserve the original product evidence"
                    )
                if not (
                    retried["changed"] == 0
                    and replay["version"] == before["version"]
                    and before["neural_evaluations"] == 1
                    and replay["neural_cache_hits"] == 1
                    and after["neural_cache_hits"] == 1
                    and not match["cached"]
                    and reversed_match["cached"]
                    and match["probability"] == reversed_match["probability"]
                ):
                    raise AssertionError(
                        "Expected an idempotent retry and versioned score-cache reuse"
                    )

                return {
                    "purpose": "Functional demonstration with two illustrative merchant listings, real trained models, and a temporary SQLite catalog.",
                    "execution": {
                        "device": device,
                        "cpu": platform.processor(),
                        "cpu_threads": torch.get_num_threads(),
                        "gpu": torch.cuda.get_device_name(0)
                        if device == "cuda"
                        else None,
                        "python": platform.python_version(),
                        "torch": str(torch.__version__),
                    },
                    "inputs": {"initial": [first, duplicate], "corrected": correction},
                    "artifacts": {
                        "fast_weights_sha256": sha256(root / "models/fast.joblib"),
                        "cross_weights_sha256": sha256(
                            root / "models/cross/model.safetensors"
                        ),
                        "graph_protocol_sha256": sha256(
                            root / "reports/graph-protocol.json"
                        ),
                    },
                    "initial_upsert": initial,
                    "idempotent_retry": retried,
                    "initial_rebuild": before,
                    "warm_rebuild": replay,
                    "merged_clusters": merged["clusters"],
                    "correction": update,
                    "active_read_after_update_status": 409,
                    "rebuild_after_correction": after,
                    "split_clusters": split["clusters"],
                    "historical_read": {
                        "version": historical["version"],
                        "stale": historical["stale"],
                        "clusters": historical["clusters"],
                        "original_title": next(
                            r["title"]
                            for r in historical["records"]
                            if r["id"] == duplicate["id"]
                        ),
                    },
                    "edited_pair_match": match,
                    "reversed_pair_match": reversed_match,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/service-smoke.json"
    )
    args = parser.parse_args()
    result = demonstrate(args.root.resolve(), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
