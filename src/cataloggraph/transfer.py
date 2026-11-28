"""Materialize transfer scores without consuming evaluation identities or labels."""

import json
from pathlib import Path

from .models import CrossScorer, FastScorer
from .data import sha256, write_json


def cache_graph(folder="models"):
    fast = FastScorer.load(Path(folder) / "fast.joblib")
    neural = CrossScorer.load(Path(folder) / "cross")
    for split in ("calibration", "test"):
        dest = Path("data/alaska")
        records = {
            r["id"]: r
            for r in map(json.loads, (dest / (split + ".jsonl")).open(encoding="utf8"))
        }
        candidates = list(
            map(
                json.loads, (dest / (split + "-candidates.jsonl")).open(encoding="utf8")
            )
        )
        out = dest / (split + "-scores.jsonl")
        tmp = out.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as f:
            for i in range(0, len(candidates), 512):
                edges = candidates[i : i + 512]
                pairs = [(records[e["left"]], records[e["right"]]) for e in edges]
                for edge, c, n in zip(
                    edges, fast.predict_proba(pairs), neural.predict_proba(pairs)
                ):
                    f.write(
                        json.dumps(
                            dict(
                                left=edge["left"],
                                right=edge["right"],
                                cheap=float(c),
                                neural=float(n),
                            )
                        )
                        + "\n"
                    )
        tmp.replace(out)
        write_json(
            dest / (split + "-score-manifest.json"),
            dict(
                pairs=len(candidates),
                scores_sha256=sha256(out),
                fast_sha256=sha256(Path(folder) / "fast.joblib"),
                neural_sha256=sha256(Path(folder) / "cross/model.safetensors"),
                candidates_sha256=sha256(dest / (split + "-candidates.jsonl")),
            ),
        )
        print(out, len(candidates), flush=True)


def graph_vectors():
    import numpy as np
    from .models import DenseEncoder

    encoder = DenseEncoder()
    for split in ("calibration", "test"):
        base = Path("data/alaska")
        with (base / (split + ".jsonl")).open(encoding="utf8") as f:
            records = list(map(json.loads, f))
        np.save(base / (split + "-vectors.npy"), encoder.encode(records))


if __name__ == "__main__":
    cache_graph()
