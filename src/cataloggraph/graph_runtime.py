"""Time real batched inference and graph rebuilding for the frozen ALASKA catalog."""

import argparse
from dataclasses import dataclass
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import torch
from threadpoolctl import threadpool_limits

from .graph import GraphConfig, GraphPlan, connected_components
from .graph_lexical import lexical_scores, model_codes, code_evidence
from .graph_benchmark import save
from .graph_candidates import candidate_pairs, digest, read_rows
from .models import CrossScorer, DenseEncoder, FastScorer, MODEL, REVISION, profile


@dataclass
class Models:
    dense: DenseEncoder
    fast: FastScorer
    cross: CrossScorer


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def partition_hash(clusters):
    return hashlib.sha256(
        json.dumps(clusters, separators=(",", ":")).encode()
    ).hexdigest()


def run_one(records, expected_edges, config, models, budget, policy):
    # All records have been parsed from disk before the timed section. Each
    # timed iteration rebuilds the catalog from these in-memory records.
    profile.cache_clear()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    vectors = models.dense.encode(records, batch_size=96)
    encoded = clock()
    keys = candidate_pairs(records, vectors, k=20)
    retrieved = clock()
    by = {r["id"]: r for r in records}
    pairs = [(by[a], by[b]) for a, b in keys]
    raw = dict(zip(keys, models.fast.predict_proba(pairs), strict=True))
    cheap = clock()
    plan = GraphPlan(records, raw, config)
    seeded = clock()
    timings = {}
    charged = []

    def verify(selected):
        entered = clock()
        charged.extend(selected)
        scored = models.cross.predict_proba(
            [(by[a], by[b]) for a, b in selected], batch_size=64
        )
        ended = clock()
        timings.update(
            priority_and_batch_setup_s=entered - seeded,
            real_neural_s=ended - entered,
            callback_finished=ended,
        )
        return scored

    result = plan.run_batch(verify, budget, policy, capture=False)
    finished = clock()
    graph_tail = finished - timings.pop("callback_finished", seeded)
    timings.setdefault("priority_and_batch_setup_s", 0.0)
    timings.setdefault("real_neural_s", 0.0)
    if (
        keys != expected_edges
        or result.calls != len(set(charged))
        or len(charged) != min(budget, len(keys))
    ):
        raise RuntimeError(
            "Actual retrieval universe or billed evaluation count differs from the frozen benchmark"
        )
    membership = partition_hash(result.clusters)
    return dict(
        policy=policy,
        budget=budget,
        unique_neural_pairs=result.calls,
        neural_forward_batches=(result.calls + 63) // 64,
        candidate_pairs=len(keys),
        dense_encode_s=encoded - start,
        candidate_build_s=retrieved - encoded,
        cheap_all_pairs_s=cheap - retrieved,
        seed_graph_s=seeded - cheap,
        **timings,
        graph_after_selection_s=graph_tail,
        end_to_end_s=finished - start,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        cluster_partition_sha256=membership,
    )


def run_baseline(records, expected, models, cfg, threshold, policy):
    profile.cache_clear()
    start = clock()
    vectors = models.dense.encode(records, batch_size=96)
    keys = candidate_pairs(records, vectors, k=20)
    retrieved = clock()
    by = {r["id"]: r for r in records}
    if policy == "lexical_components":
        scores = lexical_scores(records, keys)
    else:
        raw = models.fast.predict_proba([(by[a], by[b]) for a, b in keys])
        codes = model_codes(records)
        scores = {
            k: cfg.cheap_probability(float(value), code_evidence(codes, k))
            for k, value in zip(keys, raw, strict=True)
        }
    scored = clock()
    clusters = connected_components(by, scores, threshold)
    end = clock()
    if keys != expected:
        raise RuntimeError("Baseline candidate universe changed")
    return dict(
        policy=policy,
        calls=0,
        retrieval_with_encoding_s=retrieved - start,
        pair_scoring_s=scored - retrieved,
        connected_components_s=end - scored,
        end_to_end_s=end - start,
        cluster_partition_sha256=partition_hash(clusters),
    )


def benchmark(folder, models_path, reports, repeats):
    if repeats < 3:
        raise ValueError("Report at least three timed repeats")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce this hardware benchmark")
    records = read_rows(folder / "test.jsonl")
    # Strip all gold answers before either candidate generation or scoring.
    records = [
        {k: r[k] for k in ("id", "source", "title", "brand", "description")}
        for r in records
    ]
    expected = [
        (e["left"], e["right"]) for e in read_rows(folder / "test-candidates.jsonl")
    ]
    frozen = reports / "graph-protocol.json"
    protocol = json.loads(frozen.read_text(encoding="utf8"))
    cfg = GraphConfig(**protocol["config"])
    torch.set_num_threads(4)
    start = time.perf_counter()
    fast = FastScorer.load(models_path / "fast.joblib")
    fast_loaded = time.perf_counter()
    dense = DenseEncoder()
    dense_loaded = clock()
    cross = CrossScorer.load(models_path / "cross")
    loaded = clock()
    models = Models(dense, fast, cross)
    spec = dict(
        device=torch.cuda.get_device_name(0),
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
        gpu_driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        platform=platform.platform(),
        processor=platform.processor(),
        cpu_logical_count=os.cpu_count(),
        torch_threads=torch.get_num_threads(),
        blas_thread_limit=20,
        fast_scorer_thread_limit=2,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        packages={
            name: importlib.metadata.version(name)
            for name in ("transformers", "numpy", "scikit-learn")
        },
        dense_dtype=str(next(dense.model.parameters()).dtype),
        cross_dtype=str(next(cross.model.parameters()).dtype),
        dense_model=MODEL,
        dense_revision=REVISION,
        dense_batch=96,
        dense_max_tokens=96,
        neural_batch=64,
        neural_max_tokens=cross.max_length,
    )
    manifest_paths = [
        folder / "test.jsonl",
        folder / "test-candidates.jsonl",
        models_path / "fast.joblib",
        models_path / "cross" / "model.safetensors",
        frozen,
        Path(__file__),
        Path(__file__).with_name("graph.py"),
        Path(__file__).with_name("graph_lexical.py"),
        Path(__file__).with_name("graph_candidates.py"),
        Path(__file__).with_name("models.py"),
    ]
    report = dict(
        hardware=spec,
        sha256={p.name: digest(p) for p in manifest_paths},
        measurements="Single-process warmed FP32 CUDA inference with CUDA synchronization at stage boundaries. Inputs are in-memory listings. Each run encodes listings, retrieves candidates, scores all cheap pairs, builds seed graph, purchases actual neural batches, and rebuilds clusters. Text profiles are cleared every run. No pair-score, embedding, snapshot, or retrieval-cache reuse. Excludes interpreter startup, disk catalog read, network transport, persistence, metric evaluation, and model loading; first-call model loading from local artifacts is measured separately. OS file caching is uncontrolled.",
        model_load_s=dict(
            fast=fast_loaded - start,
            dense=dense_loaded - fast_loaded,
            cross=loaded - dense_loaded,
            total=loaded - start,
        ),
        cold_first_request=None,
        warmups=[],
        runs=[],
        summary=[],
    )

    def progress():
        # This file is useful if the machine is interrupted mid-benchmark.
        save(reports / "graph-runtime.partial.json", report)

    full = len(expected)
    with threadpool_limits(limits=20, user_api="blas"):
        report["cold_first_request"] = run_one(
            records, expected, cfg, models, 256, "impact"
        )
        progress()
        for policy, budget in [
            ("impact", 0),
            ("impact", 64),
            ("uncertainty", 256),
            ("impact", 256),
            ("impact", full),
        ]:
            warmup = run_one(records, expected, cfg, models, budget, policy)
            report["warmups"].append(warmup)
            progress()
            runs = []
            for repeat in range(repeats):
                run = run_one(records, expected, cfg, models, budget, policy)
                run["repeat"] = repeat + 1
                if (
                    run["cluster_partition_sha256"]
                    != warmup["cluster_partition_sha256"]
                ):
                    raise RuntimeError(
                        "Repeated inference produced inconsistent cluster partitions"
                    )
                runs.append(run)
                report["runs"].append(run)
                progress()
            summary = dict(policy=policy, budget=budget, repeats=repeats)
            for k in runs[0]:
                if k.endswith("_s"):
                    samples = [r[k] for r in runs]
                    summary[k] = dict(
                        median=statistics.median(samples),
                        min=min(samples),
                        max=max(samples),
                    )
            report["summary"].append(summary)
            print(
                policy,
                budget,
                round(summary["end_to_end_s"]["median"], 3),
                "seconds",
                flush=True,
            )
        report["baseline_runs"] = []
        for policy, threshold in (
            ("lexical_components", protocol["lexical_threshold"]),
            ("connected_components", protocol["cc_threshold"]),
        ):
            for j in range(repeats + 1):
                out = run_baseline(records, expected, models, cfg, threshold, policy)
                out["phase"] = "warmup" if j == 0 else "timed"
                report["baseline_runs"].append(out)
                progress()
    # Validate live predictions against the quality experiment outside all timing windows.
    cached = read_rows(folder / "test-scores.jsonl")
    raw = {(r["left"], r["right"]): r["cheap"] for r in cached}
    offline = {(r["left"], r["right"]): r["neural"] for r in cached}
    plan = GraphPlan(records, raw, cfg)
    for summary in report["summary"]:
        policy, budget = summary["policy"], summary["budget"]
        reference = plan.run(offline.__getitem__, budget, policy, capture=False)
        matching = [
            r for r in report["runs"] if r["policy"] == policy and r["budget"] == budget
        ]
        summary["matches_offline_quality_partition"] = all(
            partition_hash(reference.clusters) == r["cluster_partition_sha256"]
            for r in matching
        )
    save(reports / "graph-runtime.json", report)
    (reports / "graph-runtime.partial.json").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data/alaska"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    benchmark(a.folder, a.models, a.reports, a.repeats)
