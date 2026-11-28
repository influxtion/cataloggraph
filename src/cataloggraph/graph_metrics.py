"""Cluster metrics on all implied listing pairs, including unretrieved links."""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb

import numpy as np

from .graph import Partition


def prf(tp, predicted, gold):
    precision = tp / predicted if predicted else 1.0
    recall = tp / gold if gold else 1.0
    return dict(
        tp=tp,
        fp=predicted - tp,
        fn=gold - tp,
        predicted=predicted,
        gold=gold,
        precision=precision,
        recall=recall,
        f1=2 * tp / (predicted + gold) if predicted + gold else 1.0,
    )


def pair_counts(groups, source):
    total = cross = 0
    for group in groups:
        n = comb(len(group), 2)
        total += n
        cross += n - sum(comb(c, 2) for c in Counter(source[i] for i in group).values())
    return total, cross


def metrics(records, clusters, per_entity=False):
    source = {r["id"]: r["source"] for r in records}
    true = {r["id"]: r["entity_id"] for r in records}
    flat = [i for c in clusters for i in c]
    if (
        len(flat) != len(source)
        or set(flat) != set(source)
        or any(not c for c in clusters)
    ):
        raise ValueError("Predicted clusters must partition every listing exactly once")
    entities = defaultdict(list)
    for i, g in true.items():
        entities[g].append(i)
    intersections = defaultdict(list)
    quality = []
    largest_wrong = 0
    for idx, group in enumerate(clusters):
        counts = Counter(true[i] for i in group)
        if len(counts) > 1:
            largest_wrong = max(largest_wrong, len(group))
        for i in group:
            intersections[(true[i], idx)].append(i)
        for g, n in counts.items():
            quality.append((n * n / len(group), n * n / len(entities[g])))
    pred, pred_x = pair_counts(clusters, source)
    gold, gold_x = pair_counts(entities.values(), source)
    tp, tp_x = pair_counts(intersections.values(), source)
    p, r = (sum(col) / len(true) for col in zip(*quality))
    out = dict(
        all_pairs=prf(tp, pred, gold),
        cross_source=prf(tp_x, pred_x, gold_x),
        b3=dict(precision=p, recall=r, f1=2 * p * r / (p + r)),
        clusters=len(clusters),
        singleton_fraction=sum(len(c) == 1 for c in clusters) / len(flat),
        largest_wrong_cluster=largest_wrong,
        cluster_size_histogram=dict(sorted(Counter(map(len, clusters)).items())),
    )
    if per_entity:
        support = {}
        for g, members in sorted(entities.items()):
            total, cross = pair_counts([members], source)
            recovered, recovered_cross = pair_counts(
                [c for (h, _), c in intersections.items() if h == g], source
            )
            support[g] = dict(
                listings=len(members),
                sources=len({source[i] for i in members}),
                positive_pairs=total,
                cross_source_positive_pairs=cross,
                recovered_pairs=recovered,
                recovered_cross_source_pairs=recovered_cross,
            )
        out["entity_support"] = support
    return out


def paired_uncertainty(records, first, second, draws=2000):
    """Resample joint connected blocks so no scored or gold pair crosses a block."""
    groups = Partition(r["id"] for r in records)
    entities = defaultdict(list)
    for r in records:
        entities[r["entity_id"]].append(r["id"])
    for c in [*entities.values(), *first, *second]:
        for i in c[1:]:
            a, b = groups.owner[c[0]], groups.owner[i]
            if a != b:
                groups.join(a, b)
    by_id = {r["id"]: r for r in records}
    local = defaultdict(lambda: [[], []])
    for j, partition in enumerate((first, second)):
        for c in partition:
            local[groups.owner[c[0]]][j].append(c)
    observations = []
    for g, members in sorted(groups.members.items()):
        sub = [by_id[i] for i in members]
        a, b = [metrics(sub, part)["cross_source"] for part in local[g]]
        observations.append([a["fp"] - b["fp"], a["tp"] - b["tp"], a["gold"]])
    rng = np.random.default_rng(1327)
    arr = np.asarray(observations)
    n = len(arr)
    sums = arr[rng.integers(0, n, size=(draws, n))].sum(axis=1)
    usable = sums[:, 2] > 0
    leave_one_out = arr.sum(axis=0) - arr
    return dict(
        method="Paired percentile bootstrap over connected components of both predictions and gold. Conditional on this catalog, retrieval, and fitted models.",
        unit_count=n,
        units_with_different_fp=int(np.count_nonzero(arr[:, 0])),
        units_with_different_tp=int(np.count_nonzero(arr[:, 1])),
        leave_one_unit_out_fp_difference_range=[
            int(leave_one_out[:, 0].min()),
            int(leave_one_out[:, 0].max()),
        ]
        if n > 1
        else None,
        largest_unit_listings=max(map(len, groups.members.values())),
        draws=draws,
        seed=1327,
        delta="impact minus uncertainty",
        interval_level=0.95,
        fp_difference_interval=np.percentile(sums[:, 0], [2.5, 97.5]).tolist()
        if n >= 5
        else None,
        recall_difference_interval=np.percentile(
            sums[usable, 1] / sums[usable, 2], [2.5, 97.5]
        ).tolist()
        if n >= 5 and usable.any()
        else None,
    )


def candidate_coverage(records, keys):
    ids = {r["id"]: r["entity_id"] for r in records}
    sources = {r["id"]: r["source"] for r in records}
    entities = defaultdict(list)
    for i, g in ids.items():
        entities[g].append(i)
    gold, gold_x = pair_counts(entities.values(), sources)
    good = [(a, b) for a, b in keys if ids[a] == ids[b]]
    cross = sum(sources[a] != sources[b] for a, b in good)
    return dict(
        candidates=len(keys),
        all_possible=comb(len(records), 2),
        gold=gold,
        retained=len(good),
        recall=len(good) / gold,
        cross_source_gold=gold_x,
        cross_source_retained=cross,
        cross_source_recall=cross / gold_x,
    )


def examples(records, result, seed):
    by_id = {r["id"]: r for r in records}
    owners = {i: idx for idx, c in enumerate(result.clusters) for i in c}
    seeds = {i: idx for idx, c in enumerate(seed) for i in c}
    queries = {tuple(row["pair"]): row for row in result.traces}

    def group(i):
        return by_id[i]["entity_id"]

    def listing(i):
        return {
            field: by_id[i][field] for field in ("id", "title", "source", "entity_id")
        }

    def example(kind, a, b, details=None):
        key = tuple(sorted([a, b]))
        return dict(
            kind=kind,
            listings=[listing(a), listing(b)],
            same_gold=group(a) == group(b),
            same_seed=seeds[a] == seeds[b],
            same_final=owners[a] == owners[b],
            left_cluster=[listing(i) for i in result.clusters[owners[a]]],
            right_cluster=[listing(i) for i in result.clusters[owners[b]]],
            query=queries.get(key),
            decision=details,
        )

    examples_list = []
    for reason in ("verified_veto", "low_mean", "sparse_evidence", "accepted"):
        rows = [
            d
            for d in result.decisions
            if d["reason"] == reason and len(d["left"]) * len(d["right"]) > 1
        ]
        if rows:
            d = min(
                rows,
                key=lambda d: (-len(d["left"]) * len(d["right"]), tuple(d["trigger"])),
            )
            a, b = d["trigger"]
            examples_list.append(example(reason, a, b, d))
    kinds = set()
    for c in result.clusters:
        for a, b in combinations(c, 2):
            if by_id[a]["source"] == by_id[b]["source"]:
                continue
            kind = (
                "false_merge"
                if group(a) != group(b)
                else "recovered_match"
                if seeds[a] != seeds[b]
                else None
            )
            if kind and kind not in kinds:
                examples_list.append(example(kind, a, b))
                kinds.add(kind)
    entities = defaultdict(list)
    for i in sorted(by_id):
        entities[group(i)].append(i)
    for members in entities.values():
        for a, b in combinations(members, 2):
            if by_id[a]["source"] != by_id[b]["source"] and owners[a] != owners[b]:
                examples_list.append(example("missed_match", a, b))
                return examples_list
    return examples_list
