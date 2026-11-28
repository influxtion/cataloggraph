"""Audit the stored graph score manifests against a fresh calibration-only model run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .graph_benchmark import save, score_manifest
from .graph_candidates import digest, read_rows
from .models import FastScorer, CrossScorer


def audit(folder, models, reports, sample_size=512):
    frozen = json.loads((reports / "graph-protocol.json").read_text(encoding="utf-8"))
    manifests = {s: score_manifest(folder, s) for s in ("calibration", "test")}
    expected = {
        "fast_sha256": digest(models / "fast.joblib"),
        "neural_sha256": digest(models / "cross" / "model.safetensors"),
    }
    if any(m[k] != v for m in manifests.values() for k, v in expected.items()):
        raise ValueError("Model file fingerprint differs from the score-cache manifest")
    if (
        manifests["calibration"]["scores_sha256"]
        != frozen["calibration_hashes"]["score_cache"]
    ):
        raise ValueError("Calibration score digest differs from protocol freeze")
    rows = read_rows(folder / "calibration.jsonl")
    by = {r["id"]: {k: r[k] for k in ("title", "brand", "description")} for r in rows}
    cached = read_rows(folder / "calibration-scores.jsonl")

    def order(row):
        return hashlib.sha256(
            json.dumps([row["left"], row["right"]], separators=(",", ":")).encode()
        ).digest()

    sample = sorted(cached, key=order)[:sample_size]
    pairs = [(by[r["left"]], by[r["right"]]) for r in sample]
    reverse = [(b, a) for a, b in pairs]
    fast = FastScorer.load(models / "fast.joblib")
    neural = CrossScorer.load(models / "cross")
    checks = {}
    for name, scorer in (("cheap", fast), ("neural", neural)):
        stored = np.asarray([r[name] for r in sample])
        actual = scorer.predict_proba(pairs)
        opposite = scorer.predict_proba(reverse)
        errors = np.abs(actual - stored)
        checks[name] = dict(
            max_abs_cached_difference=float(errors.max()),
            mean_abs_cached_difference=float(errors.mean()),
            mismatched_above_1e_5=int((errors > 1e-5).sum()),
            max_abs_reverse_orientation_difference=float(
                np.abs(actual - opposite).max()
            ),
        )
    save(
        reports / "graph-score-audit.json",
        dict(
            selection="First 512 calibration candidate pairs ordered by SHA-256 of the JSON pair ID. Fresh model probabilities in both input orientations.",
            sample_size=len(sample),
            tolerance=1e-5,
            checks=checks,
            protocol_sha256=digest(reports / "graph-protocol.json"),
            models=expected,
            split_manifests=manifests,
        ),
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/alaska"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    audit(args.folder, args.models, args.reports)
