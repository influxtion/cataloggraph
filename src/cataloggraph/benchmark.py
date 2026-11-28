"""Freeze validation choices, verify artifact digests, then evaluate official held-out pairs."""

import json
import platform
import os
from tempfile import NamedTemporaryFile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import unseen
from .data import (
    WDC,
    WDC_HASH,
    read_rows,
    join,
    pairs,
    sha256,
    table,
    write_json,
    staging_file,
)
from .metrics import classification, retrieval_metrics, pr_points
from .models import CrossScorer, FastScorer, MODEL, hf_args
from .retrieval import CACHE, fusion


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_files(digests):
    for path, expected in digests.items():
        if sha256(path) != expected:
            raise ValueError(f"Artifact drift since freeze: {path}")


def gold(rows):
    out = defaultdict(set)
    for a, b, y in rows:
        if y:
            out[a].add(b)
    return out


def ranking_scores(matrix, ids, positive):
    qpos = {value: i for i, value in enumerate(ids["left"])}
    found = {
        q: [ids["right"][int(i)] for i in matrix[qpos[q]] if i >= 0] for q in positive
    }
    return retrieval_metrics(found, positive)


def recall_delta(first, second, ids, positive, k, left):
    qpos = {key: i for i, key in enumerate(ids["left"])}
    right = ids["right"]
    diffs = []
    totals = []
    for query, truth in positive.items():
        i = qpos[query]
        hits = [
            len({right[int(r)] for r in mat[i, :k] if r >= 0} & truth)
            for mat in (first, second)
        ]
        diffs.append(hits[0] - hits[1])
        totals.append(len(truth))
    groups = [left[q]["entity_id"] for q in positive]
    entities, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx, weights=diffs, minlength=len(entities))
    denom = np.bincount(idx, weights=totals, minlength=len(entities))
    draw = np.random.default_rng(171).integers(len(counts), size=(1000, len(counts)))
    samples = counts[draw].sum(1) / denom[draw].sum(1)
    return dict(
        delta=float(counts.sum() / denom.sum()),
        percentile_95=np.percentile(samples, [2.5, 97.5]).tolist(),
        unit="left product entity with a judged positive",
        groups=len(counts),
        draws=1000,
        seed=171,
    )


def operating_budget(ranks, ids, truth, target=0.95):
    positions = {q: i for i, q in enumerate(ids["left"])}
    hist = np.zeros(ranks.shape[1], dtype=int)
    for query, positive in truth.items():
        for rank, r in enumerate(ranks[positions[query]]):
            if r >= 0 and ids["right"][int(r)] in positive:
                hist[rank] += 1
    cumulative = hist.cumsum() / sum(map(len, truth.values()))
    feasible = np.flatnonzero(cumulative >= target)
    if not len(feasible):
        return dict(
            k=None, target=target, validation_recall_at_cap=float(cumulative[-1])
        )
    pos = int(feasible[0])
    return dict(k=pos + 1, target=target, validation_recall=float(cumulative[pos]))


def retrieve_arrays():
    ids = load_json(CACHE / "ids.json")
    return ids, np.load(CACHE / "lexical.npy"), np.load(CACHE / "dense.npy")


def select_retrieval():
    ids, lex, dense = retrieve_arrays()
    positive = gold(pairs("valid"))
    trials = {}
    for name, vectors in (
        ("dense", dense),
        ("trained", np.load(CACHE / "trained.npy")),
    ):
        for weight in (0.25, 0.5, 0.75):
            ranked = fusion(lex, vectors, weight)
            trials[f"{name}/{weight}"] = ranking_scores(ranked, ids, positive)
    best = max(trials, key=lambda key: trials[key]["20"]["recall"])
    family, weight = best.split("/")
    return dict(
        dense_family=family,
        dense_weight=float(weight),
        rrf_offset=30,
        depth_per_input=100,
        output_cap=100,
        selection="maximize validation micro recall at 20",
        validation=trials,
    )


def publish_freeze(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(
            (
                json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode("utf8")
        )
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if load_json(path) != config:
                raise ValueError(
                    f"Different configuration already frozen in {path}; use a new experiment directory"
                )
    finally:
        tmp.unlink(missing_ok=True)


def precision_operating_point(y, scores, min_precision=0.9, min_predictions=20):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, scores)
    support = len(scores) - np.searchsorted(np.sort(scores), thresholds)
    eligible = np.flatnonzero(
        (precision[:-1] >= min_precision) & (support >= min_predictions)
    )
    if not len(eligible):
        return None
    i = eligible[np.argmax(recall[eligible])]
    return classification(y, scores, thresholds[i])


def checkpoint_files(folder):
    required = {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    actual = {p.name for p in folder.glob("*") if p.is_file()}
    if missing := required - actual:
        raise FileNotFoundError(f"Incomplete checkpoint {folder}: {sorted(missing)}")
    return [folder / name for name in sorted(actual)]


def summarize_trial(folder):
    selection = load_json(folder / "selection.json")
    best = max(selection["epochs"], key=lambda row: row["average_precision"])
    blend = selection["blends"][str(selection["neural_weight"])]
    weights = folder / "cross/model.safetensors"
    return dict(
        seed=selection["seed"],
        backbone=selection.get("backbone", MODEL),
        max_tokens=selection["max_length"],
        epochs=len(selection["epochs"]),
        best_epoch=best["epoch"],
        fit_and_select_seconds=selection.get("fit_and_select_seconds"),
        cross_validation_ap=best["average_precision"],
        blend_validation_ap=blend["average_precision"],
        blend_validation_f1=blend["f1"],
        neural_weight=selection["neural_weight"],
        peak_cuda_allocated_mib=max(
            (
                r["peak_cuda_allocated_mib"]
                for r in selection["epochs"]
                if r.get("peak_cuda_allocated_mib")
            ),
            default=None,
        ),
        epochs_and_validation_seconds=sum(
            e["epoch_and_validation_seconds"] for e in selection["epochs"]
        ),
        checkpoint_bytes=weights.stat().st_size,
        checkpoint_sha256=sha256(weights),
    )


def validate_retrieval_cache():
    ids = load_json(CACHE / "ids.json")
    for side, table_name in (("left", "tableA"), ("right", "tableB")):
        if ids[side] != [r["id"] for r in read_rows(table_name)]:
            raise ValueError(f"{side} rank IDs do not match the source archive")
    for kind in ("lexical", "dense", "trained"):
        m = load_json(CACHE / (kind + ".json"))
        if (
            m["archive_sha256"] != WDC_HASH
            or m["queries"] != len(ids["left"])
            or m["indexed"] != len(ids["right"])
        ):
            raise ValueError(f"{kind} ranks belong to another corpus")
        check_files(
            {
                CACHE / "ids.json": m["ids_sha256"],
                CACHE / (kind + ".npy"): m["ranks_sha256"],
            }
        )
        ranked = np.load(CACHE / (kind + ".npy"), mmap_mode="r")
        if (
            ranked.shape != (len(ids["left"]), 100)
            or ranked.dtype.kind not in ("i", "u")
            or ranked.min() < (-1 if kind == "lexical" else 0)
            or ranked.max() >= len(ids["right"])
        ):
            raise ValueError(f"Invalid saved rank matrix for {kind}")
        if kind != "lexical":
            check_files({CACHE / (kind + ".faiss"): m["index_sha256"]})
        if kind == "trained":
            check_files({Path("models/encoder/model.safetensors"): m["weights_sha256"]})
    m = load_json(CACHE / "rerank.json")
    if set(m["input_ranks_sha256"]) != {"lexical", m["dense_family"]}:
        raise ValueError("Rerank provenance lacks its two input rankings")
    dependencies = {
        CACHE / (kind + ".npy"): digest
        for kind, digest in m["input_ranks_sha256"].items()
    }
    check_files(
        {
            **dependencies,
            CACHE / "reranked.npy": m["ranks_sha256"],
            CACHE / "ids.json": m["ids_sha256"],
            Path(m["model"]): m["model_sha256"],
        }
    )


def freeze(protocol, folder):
    """Refuse to overwrite an existing freeze when its configuration changes."""
    folder = Path(folder)
    path = Path(f"reports/{protocol}-lock.json")
    variants = {}
    if protocol == "unseen":
        for variant in (folder, Path("models/unseen-roberta")):
            selection = load_json(variant / "selection.json")
            best = max(row["average_precision"] for row in selection["blends"].values())
            variants[variant.as_posix()] = best
        folder = Path(max(variants, key=variants.get))
    selected = load_json(folder / "selection.json")
    assets = [
        folder / name
        for name in [
            "selection.json",
            "fast-valid.npy",
            "cross-valid.npy",
            "fast.joblib",
            "logistic.joblib",
            "gbdt.joblib",
        ]
    ]
    assets.extend(checkpoint_files(folder / "cross"))
    source_names = [
        "models",
        "metrics",
        "benchmark",
        "data",
        "train",
        "unseen",
        "retrieval",
        "rerank",
        "encoder_train",
    ]
    source_hashes = {
        name: sha256(Path(__file__).with_name(name + ".py")) for name in source_names
    }
    if protocol == "wdc":
        validate_retrieval_cache()
        assets.extend(
            [
                WDC,
                CACHE / "ids.json",
                CACHE / "dense.npy",
                CACHE / "dense.faiss",
                CACHE / "trained.faiss",
                CACHE / "lexical.npy",
                CACHE / "dense.json",
                CACHE / "trained.npy",
                CACHE / "trained.json",
                Path("reports/encoder-development.json"),
                Path("models/encoder/model.safetensors"),
                CACHE / "lexical.json",
                CACHE / "rerank.json",
                CACHE / "reranked.npy",
                Path("models/fast.joblib"),
            ]
        )
        assets.extend(checkpoint_files(Path("models/encoder")))
        for second_seed in (41, 73):
            other = Path(f"models/wdc{second_seed}")
            assets.extend(
                [
                    other / "selection.json",
                    other / "fast.joblib",
                    other / "logistic.joblib",
                    other / "gbdt.joblib",
                ]
            )
            assets.extend(checkpoint_files(other / "cross"))
        retrieval = select_retrieval()
        retrieval["rerank"] = load_json(CACHE / "rerank.json")
        ids, lex, dense = retrieve_arrays()
        tuned = np.load(CACHE / "trained.npy")
        pooled = fusion(
            lex,
            tuned if retrieval["dense_family"] == "trained" else dense,
            retrieval["dense_weight"],
        )
        val_gold = gold(pairs("valid"))
        retrieval["validation_budgets"] = {
            n: operating_budget(mat, ids, val_gold)
            for n, mat in (
                ("bm25", lex),
                ("dense", dense),
                ("trained", tuned),
                ("hybrid", pooled),
                ("reranked", np.load(CACHE / "reranked.npy")),
            )
        }
        if (
            retrieval["rerank"]["fused_dense_weight"] != retrieval["dense_weight"]
            or retrieval["rerank"]["dense_family"] != retrieval["dense_family"]
        ):
            raise ValueError("Rerank cache belongs to a different candidate pool")
    elif protocol == "unseen":
        assets.extend(
            [
                Path("data/raw/80pair.zip"),
                Path("data/raw/val_pair.zip"),
                Path("reports/unseen-development.json"),
            ]
        )
        retrieval = None
    else:
        raise ValueError(protocol)
    import sklearn
    import torch
    import transformers
    import faiss

    trial_folders = (
        [Path("models"), *[Path(f"models/wdc{seed}") for seed in (17, 41, 73)]]
        if protocol == "wdc"
        else [Path("models/unseen"), Path("models/unseen-roberta")]
    )
    result = dict(
        development_trials={p.as_posix(): summarize_trial(p) for p in trial_folders},
        protocol=protocol,
        folder=folder.as_posix(),
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            faiss=faiss.__version__,
        ),
        model=selected.get("backbone", MODEL),
        revision=hf_args(selected.get("backbone", MODEL))["revision"],
        validation_variant_ap=variants,
        integrated_verification_cap=5 if protocol == "wdc" else None,
        pair=selected,
        source_sha256=source_hashes,
        retrieval=retrieval,
        artifact_sha256={
            p.resolve().relative_to(Path.cwd()).as_posix(): sha256(p) for p in assets
        },
        pair_decision="score >= threshold; canonical feature-text orientation; fast/cross blend chosen on validation AP",
    )
    if protocol == "wdc":
        target = np.array([v for _, _, v in pairs("valid")])
    else:
        training_items, _ = unseen.read("train")
        validation_items, target = unseen.read("valid")
        seen_entities = unseen.entities(training_items)
        target = target[
            [
                all(r["entity_id"] not in seen_entities for r in pair)
                for pair in validation_items
            ]
        ]
    w = selected["neural_weight"]
    development_scores = (1 - w) * np.load(folder / "fast-valid.npy") + w * np.load(
        folder / "cross-valid.npy"
    )
    result["precision_operating_point"] = dict(
        rule="maximize validation recall subject to precision >= 0.90 and at least 20 predicted positives",
        validation=precision_operating_point(target, development_scores),
    )
    publish_freeze(path, result)
    return result


def bootstrap_delta(y, p1, p2, groups, reps=1000):
    """Resample the provided groups, keeping all rows of each selected group together."""
    uq, idx = np.unique(groups, return_inverse=True)
    counts = []
    for prediction in (p1, p2):
        counts.append(
            np.stack(
                [
                    np.bincount(idx, weights=mask, minlength=len(uq))
                    for mask in (y & prediction, ~y & prediction, y & ~prediction)
                ],
                axis=1,
            )
        )
    rng = np.random.default_rng(171)
    diffs = []
    for _ in range(reps):
        indices = rng.integers(len(uq), size=len(uq))
        values = []
        for c in counts:
            tp, fp, fn = c[indices].sum(0)
            values.append(2 * tp / max(1, 2 * tp + fp + fn))
        diffs.append(values[0] - values[1])
    return dict(
        metric="blend F1 minus selected cheap F1",
        unit="left product entity",
        dependence="Conditions on right-side entities; dependencies crossing left-entity groups may remain.",
        groups=len(uq),
        draws=reps,
        seed=171,
        percentile_95=np.percentile(diffs, [2.5, 97.5]).tolist(),
    )


def pair_report(selected, folder, items, y):
    scores, timings, thresholds = {}, {}, {}
    for name in ("logistic", "gbdt", "cross"):
        scorer = (
            CrossScorer.load(folder / "cross")
            if name == "cross"
            else FastScorer.load(folder / (name + ".joblib"))
        )
        start = time.perf_counter()
        scores[name] = scorer.predict_proba(items)
        timings[name] = time.perf_counter() - start
        thresholds[name] = (
            selected["blends"]["1.0"]["threshold"]
            if name == "cross"
            else selected["fast"]["methods"][name]["threshold"]
        )
    fast_name = selected["fast"]["selected"]
    w = selected["neural_weight"]
    scores["blend"] = (1 - w) * scores[fast_name] + w * scores["cross"]
    thresholds["blend"] = selected["threshold"]
    methods = {n: classification(y, p, thresholds[n]) for n, p in scores.items()}
    ci = bootstrap_delta(
        np.asarray(y, dtype=bool),
        scores["blend"] >= thresholds["blend"],
        scores[fast_name] >= thresholds[fast_name],
        [a["entity_id"] for a, _ in items],
    )
    return dict(
        methods=methods,
        inference_seconds=timings,
        selected_fast=fast_name,
        precision_recall_curve={n: pr_points(y, p) for n, p in scores.items()},
        neural_weight=w,
        paired_f1_uncertainty=ci,
    ), scores


def verify_top_five(ranks, ids, left, right, folder, selection, rows):
    """Run trained scorers on *every* returned edge, including edges absent from the test file."""
    cap = 5
    fast = FastScorer.load(folder / "fast.joblib")
    cross = CrossScorer.load(folder / "cross")
    weight = selection["neural_weight"]
    threshold = selection["threshold"]
    accepted = set()
    scored_edges = {}
    chunk = []
    keys = []
    start = time.perf_counter()

    def flush():
        if not chunk:
            return
        p = (1 - weight) * fast.predict_proba(chunk) + weight * cross.predict_proba(
            chunk
        )
        for key, value in zip(keys, p):
            scored_edges[key] = float(value)
            if value >= threshold:
                accepted.add(key)
        keys.clear()
        chunk.clear()

    for i, aid in enumerate(ids["left"]):
        for pos in ranks[i, :cap]:
            if pos < 0:
                continue
            bid = ids["right"][int(pos)]
            keys.append((aid, bid))
            chunk.append((left[aid], right[bid]))
        if len(chunk) >= 512:
            flush()
    flush()
    seconds = time.perf_counter() - start
    judged = {(a, b): y for a, b, y in rows}
    judged_scores = [scored_edges.get((a, b), -1.0) for a, b, _ in rows]
    return dict(
        blocker="reranked",
        candidates_per_query=cap,
        queries=len(ids["left"]),
        references=len(ids["right"]),
        scored=len(scored_edges),
        accepted=len(accepted),
        scoring_seconds=seconds,
        scored_pairs_per_second=len(scored_edges) / seconds,
        judged_retrieved=sum(key in judged for key in scored_edges),
        judged_accepted=sum(key in judged for key in accepted),
        accepted_without_official_test_judgment=sum(
            key not in judged for key in accepted
        ),
        judged_pair_metrics=classification(
            [y for _, _, y in rows], judged_scores, threshold
        ),
        scope="All top-5 reranked edges receive cheap and cross probabilities. Time includes pair assembly and batched scoring; model loading and upstream retrieval/reranking are separate.",
    )


def evaluate(protocol):
    manifest = Path(f"reports/{protocol}-lock.json")
    final = Path(f"reports/{protocol}-test.json")
    cfg = load_json(manifest)
    check_files(cfg["artifact_sha256"])
    check_files(
        {
            Path(__file__).with_name(name + ".py"): digest
            for name, digest in cfg["source_sha256"].items()
        }
    )
    if final.exists():
        prior = load_json(final)
        if prior["lock_sha256"] != sha256(manifest):
            raise ValueError("Existing test report belongs to a different freeze")
        return prior
    folder = Path(cfg["folder"])
    result = dict(protocol=protocol, lock_sha256=sha256(manifest))
    if protocol == "wdc":
        rows = pairs("test")
        a, b = table("A"), table("B")
        items = join(rows, a, b)
        y = np.asarray([v for _, _, v in rows], dtype=int)
        ids, lex, dense = retrieve_arrays()
        trained = np.load(CACHE / "trained.npy")
        selected_vectors = (
            trained if cfg["retrieval"]["dense_family"] == "trained" else dense
        )
        ranked = fusion(lex, selected_vectors, cfg["retrieval"]["dense_weight"])
        positive = gold(rows)
        result["retrieval"] = dict(
            methods={
                n: ranking_scores(mat, ids, positive)
                for n, mat in [
                    ("bm25", lex),
                    ("dense", dense),
                    ("trained", trained),
                    ("hybrid", ranked),
                    ("reranked", np.load(CACHE / "reranked.npy")),
                ]
            },
            all_queries=len(ids["left"]),
            references=len(ids["right"]),
            criterion="official test-positive pair recall",
            output_counts={
                "bm25": int((lex >= 0).sum()),
                "dense": int((dense >= 0).sum()),
                "hybrid": int((ranked >= 0).sum()),
            },
            paired_recall_delta_vs_bm25={
                name: {
                    str(k): recall_delta(mat, lex, ids, positive, k, a)
                    for k in (5, 20, 50, 100)
                }
                for name, mat in [
                    ("trained", trained),
                    ("hybrid", ranked),
                    ("reranked", np.load(CACHE / "reranked.npy")),
                ]
            },
            lexical_resources=load_json(CACHE / "lexical.json"),
            dense_resources=load_json(CACHE / "dense.json"),
            trained_resources=load_json(CACHE / "trained.json"),
        )
        if "validation_budgets" in cfg["retrieval"]:
            budgets = {}
            for name, mat in (
                ("bm25", lex),
                ("dense", dense),
                ("trained", trained),
                ("hybrid", ranked),
                ("reranked", np.load(CACHE / "reranked.npy")),
            ):
                operating = cfg["retrieval"]["validation_budgets"][name]
                k = operating["k"]
                if k is not None:
                    report = ranking_scores(mat[:, :k], ids, positive)["100"]
                    budgets[name] = dict(
                        **operating,
                        test_recall=report["recall"],
                        test_hits=report["hits"],
                        candidate_count=int((mat[:, :k] >= 0).sum()),
                    )
                else:
                    budgets[name] = operating
            result["retrieval"]["validation_selected_budgets"] = budgets
        split_rows = {s: pairs(s) for s in ("train", "valid")}
        seen = {s: {(x, z) for x, z, _ in r} for s, r in split_rows.items()}
        test_pairs = {(x, z) for x, z, _ in rows}
        train_left = {x for x, _, _ in split_rows["train"]}
        train_right = {z for _, z, _ in split_rows["train"]}
        train_entities = {a[x]["entity_id"] for x in train_left} | {
            b[z]["entity_id"] for z in train_right
        }
        test_entities = {a[x]["entity_id"] for x, _, _ in rows} | {
            b[z]["entity_id"] for _, z, _ in rows
        }
        result["split_audit"] = dict(
            train_entities=len(train_entities),
            test_entities=len(test_entities),
            train_test_common_entities=len(train_entities & test_entities),
            test_pairs_with_both_listings_in_train=sum(
                x in train_left and z in train_right for x, z, _ in rows
            ),
            train_positives=sum(v for _, _, v in split_rows["train"]),
            validation_positives=sum(v for _, _, v in split_rows["valid"]),
            train_pairs=len(split_rows["train"]),
            valid_pairs=len(split_rows["valid"]),
            test_pairs=len(rows),
            test_pair_overlap={s: len(p & test_pairs) for s, p in seen.items()},
            note="Official pair split permits recurring products and listings.",
        )
    else:
        items, y = unseen.read("test")
        t, _ = unseen.read("train")
        v, _ = unseen.read("valid")
        test_entities = unseen.entities(items)
        result["split_audit"] = dict(
            train_entities=len(unseen.entities(t)),
            validation_entities=len(unseen.entities(v)),
            test_entities=len(test_entities),
            train_test_common_entities=len(unseen.entities(t) & test_entities),
            validation_test_common_entities=len(unseen.entities(v) & test_entities),
            development=load_json("reports/unseen-development.json"),
        )
        if (
            result["split_audit"]["train_test_common_entities"]
            or result["split_audit"]["validation_test_common_entities"]
        ):
            raise ValueError("Official unseen test is not entity-disjoint")
    result["pair"], all_scores = pair_report(cfg["pair"], folder, items, y)
    scores = all_scores["blend"]
    export = Path("data/cache/predictions") / (protocol + ".npz")
    with staging_file(export) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            left=np.asarray([a["id"] for a, _ in items]),
            right=np.asarray([b["id"] for _, b in items]),
            labels=np.asarray(y, dtype=np.int8),
            **all_scores,
        )
    result["predictions"] = dict(
        path=export.as_posix(), sha256=sha256(export), rows=len(y)
    )
    conservative = cfg["precision_operating_point"]["validation"]
    result["pair"]["precision_constrained_point"] = (
        classification(y, scores, conservative["threshold"]) if conservative else None
    )
    if protocol == "wdc":
        novel = np.array(
            [
                (x, z) not in seen["train"] and (x, z) not in seen["valid"]
                for x, z, _ in rows
            ]
        )
        if novel.any():
            result["pairs_absent_from_both_development_files"] = classification(
                y[novel], scores[novel], cfg["pair"]["threshold"]
            )
        membership = np.array(
            [
                int(a[x]["entity_id"] in train_entities)
                + int(b[z]["entity_id"] in train_entities)
                for x, z, _ in rows
            ]
        )
        slices = {}
        for count, cohort in [
            (0, "both_entities_absent_from_training"),
            (1, "one_entity_seen"),
            (2, "both_entities_seen"),
        ]:
            mask = membership == count
            subgroup = y[mask]
            accepted = scores[mask] >= cfg["pair"]["threshold"]
            metrics = dict(
                pairs=int(mask.sum()),
                positives=int(subgroup.sum()),
                accepted=int(accepted.sum()),
            )
            if subgroup.any():
                metrics["pair_blend"] = classification(
                    subgroup, scores[mask], cfg["pair"]["threshold"]
                )
                positives = gold([r for r, keep in zip(rows, mask) if keep])
                metrics["hybrid_retrieval"] = ranking_scores(ranked, ids, positives)
            slices[cohort] = metrics
        result["training_entity_slices"] = slices
        seed_results = {"17": result["pair"]["methods"]["blend"]}
        for other_seed in (41, 73):
            other = Path(f"models/wdc{other_seed}")
            other_report, _ = pair_report(
                load_json(other / "selection.json"), other, items, y
            )
            seed_results[str(other_seed)] = other_report["methods"]["blend"]
        f1 = [m["f1"] for m in seed_results.values()]
        result["replicates"] = dict(
            primary_seed=17,
            per_seed_blend=seed_results,
            f1_mean=float(np.mean(f1)),
            f1_sample_sd=float(np.std(f1, ddof=1)),
        )
        qidx = {key: i for i, key in enumerate(ids["left"])}
        ridx = {key: i for i, key in enumerate(ids["right"])}
        cascades = {}
        for family, candidates in (
            ("hybrid", ranked),
            ("reranked", np.load(CACHE / "reranked.npy")),
        ):
            cascade = {}
            for k in (5, 20, 50, 100):
                mask = np.array(
                    [ridx[bb] in candidates[qidx[aa], :k] for aa, bb, _ in rows]
                )
                pred = np.where(mask, scores, -1.0)
                cascade[str(k)] = classification(y, pred, cfg["pair"]["threshold"])
                cascade[str(k)]["judged_pairs_retrieved"] = int(mask.sum())
            cascades[family] = cascade
        result["judged_pair_cascades"] = cascades
        result["full_top_five_verification"] = verify_top_five(
            np.load(CACHE / "reranked.npy"), ids, a, b, folder, cfg["pair"], rows
        )
    audit_predictions(result)
    write_json(final, result)
    return result


def audit_predictions(report):
    export = report["predictions"]
    check_files({export["path"]: export["sha256"]})
    with np.load(export["path"], allow_pickle=False) as saved:
        for name, metrics in report["pair"]["methods"].items():
            replay = classification(saved["labels"], saved[name], metrics["threshold"])
            if replay != metrics:
                raise ValueError(
                    f"Published {name} metrics differ from cached probabilities"
                )
    return True
