"""Export a compact replay of the recorded experiments for the static explorer."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else None


def listings(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def public(row):
    return {
        key: str(row.get(key, ""))[:360] for key in ("id", "source", "title", "brand")
    }


def calibration_example(root):
    path = root / "data/alaska/calibration.jsonl"
    if not path.exists():
        return []
    groups = defaultdict(list)
    for row in listings(path):
        groups[row["entity_id"]].append(row)
    selected = [
        group for group in groups.values() if len({r["source"] for r in group}) >= 3
    ][:2]
    if len(selected) < 2:
        return []
    return [
        dict(
            label="Annotated products",
            origin="Calibration annotations",
            groups=[[public(row) for row in group[:4]] for group in selected],
            edge=None,
            details={"Evidence": "ALASKA product identity annotations"},
        )
    ]


def examples(root, raw, config):
    if not raw or not raw.get("examples"):
        return calibration_example(root)
    path = root / "data/alaska/test.jsonl"
    rows = {r["id"]: r for r in listings(path)} if path.is_file() else {}

    # Use the same catalog-wide token frequencies as the evaluated lexical baseline.
    sys.path.insert(0, str(ROOT / "src"))
    from cataloggraph.graph_lexical import model_codes

    codes = model_codes(rows.values())

    def sample(group, anchor):
        seen = set()
        result = []
        for row in [anchor, *group]:
            if row["id"] not in seen:
                result.append(
                    dict(
                        public(rows.get(row["id"], row)),
                        model_code=codes[row["id"]].dominant
                        if row["id"] in codes
                        else None,
                    )
                )
                seen.add(row["id"])
            if len(result) >= 5:
                break
        return result

    result = []
    for item in raw["examples"]:
        left, right = item["listings"]
        query = item.get("query") or {}
        decision = item.get("decision") or {}
        details = {
            "Gold relation": "Same product"
            if item["same_gold"]
            else "Different products",
            "Final relation": "Same cluster"
            if item["same_final"]
            else "Separate clusters",
        }
        for label, field in [
            ("Cheap probability", "cheap"),
            ("Neural probability", "raw_neural"),
            ("Calibrated probability", "verified"),
        ]:
            if field in query:
                details[label] = f"{query[field]:.3f}"
        if decision:
            details["Merge decision"] = decision["reason"].replace("_", " ")
            for label, metric, gate in (
                ("Trigger score", "anchor", "anchor"),
                ("Mean evidence", "mean", "mean"),
                ("Evidence coverage", "coverage", "coverage"),
            ):
                observed = f"{decision[metric]:.3f}"
                minimum = config.get(gate)
                details[label] = (
                    observed
                    if minimum is None
                    else f"{observed} (minimum {minimum:.3f})"
                )
            if decision.get("conflict"):
                details["Verified veto"] = (
                    "A verified pair across these groups scored below the veto threshold."
                )
        left_code, right_code = [
            codes[row["id"]].dominant if row["id"] in codes else None
            for row in (left, right)
        ]
        if left_code and right_code:
            details["Compared title tokens"] = left_code + " / " + right_code
        brands = [
            rows.get(row["id"], row).get("brand", "").strip() for row in (left, right)
        ]
        if all(brands):
            details["Listed brands"] = " / ".join(brands)
        details["Final cluster sizes"] = (
            str(len(item["left_cluster"]))
            if item["same_final"]
            else f"{len(item['left_cluster'])} and {len(item['right_cluster'])}"
        )
        if decision:
            details["Cross-cluster evidence"] = (
                f"{decision['evidence_count']} candidate pairs"
            )
        groups = [
            sample(item["left_cluster"], left),
            sample(item["right_cluster"], right),
        ]
        if item["same_final"]:
            groups = [sample([right, *item["left_cluster"]], left)]
        result.append(
            dict(
                label=item["kind"].replace("_", " ").capitalize(),
                origin=f"Test replay · {raw['policy']} · {raw['budget']} verifier calls",
                groups=groups,
                edge=[left["id"], right["id"]],
                details=details,
            )
        )
    return sorted(result, key=lambda e: (e["label"] != "Low mean", -len(e["groups"])))


def wdc_reports(reports):
    output = {}
    for label, filename in (("block", "wdc-test.json"), ("unseen", "unseen-test.json")):
        report = load(reports / filename)
        if report:
            output[label] = {
                "source": "reports/" + filename,
                "lock_sha256": report.get("lock_sha256"),
                "split_audit": report.get("split_audit", {}),
                "backbone": (
                    load(
                        reports
                        / (("wdc" if label == "block" else "unseen") + "-lock.json")
                    )
                    or {}
                ).get("model"),
                "references": report.get("retrieval", {}).get("references"),
                "selected_fast": report.get("pair", {}).get("selected_fast"),
                "neural_weight": report.get("pair", {}).get("neural_weight"),
                "pair": report.get("pair", {}).get("methods", {}),
                "retrieval": report.get("retrieval", {}).get("methods", {}),
                "frozen_dense_resources": report.get("retrieval", {}).get(
                    "dense_resources"
                ),
            }
    audit = load(reports / "wdc-overlap-audit.json")
    if audit and "block" in output:
        if audit["lock_sha256"] != output["block"]["lock_sha256"]:
            raise ValueError("Overlap audit belongs to another model freeze")
        output["block"]["overlap_audit"] = audit
    return output


def record_search(root):
    """Run a few human-readable example queries with the exact serving code."""
    sys.path.insert(0, str(ROOT / "src"))
    from cataloggraph.api import Models
    from cataloggraph.data import write_json
    from cataloggraph.servingsearch import ReferenceSearch

    search = ReferenceSearch(root, Models(root), family="frozen")
    queries = [
        "Logitech M185 wireless mouse",
        "Canon EOS Rebel camera",
        "Samsung Galaxy Tab 3",
    ]
    write_json(
        root / "reports/search-examples.json",
        {
            "method": "Recorded requests to the frozen WDC dense reference index",
            "queries": [search.search(q, 5) for q in queries],
        },
    )


def export(root, output):
    reports = root / "reports"
    graph = load(reports / "graph-test.json") or {}
    scale = load(reports / "feasibility/scale.json") or load(
        root / ".feasibility/scale-results.json"
    )
    data = (load(reports / "data.json") or {}).get("alaska", {})
    protocol = load(reports / "graph-protocol.json") or {}
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_source = reports / "wdc-overlap-audit.json"
    if audit_source.exists():
        shutil.copyfile(audit_source, output.parent / audit_source.name)
    payload = dict(
        schema=1,
        sources={
            "quality": "reports/graph-test.json",
            "examples": "reports/graph-examples.json",
            "scale": "reports/feasibility/scale.json",
            "cohort": "reports/data.json",
        },
        cohort=data.get("partitions", {}),
        scale=scale,
        graph={
            k: graph[k]
            for k in (
                "runs",
                "primary",
                "candidate_coverage",
                "protocol_sha256",
                "hashes",
            )
            if k in graph
        },
        wdc=wdc_reports(reports),
        search=load(reports / "search-examples.json") or {},
        protocol=protocol,
        examples=examples(
            root, load(reports / "graph-examples.json"), protocol.get("config", {})
        ),
    )
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "web/dist/demo.json")
    parser.add_argument(
        "--record-search",
        action="store_true",
        help="Refresh recorded examples from the local full-corpus index",
    )
    args = parser.parse_args()
    if args.record_search:
        record_search(args.root)
    export(args.root, args.output)
