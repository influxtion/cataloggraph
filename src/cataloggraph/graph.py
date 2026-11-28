"""Deterministic, budgeted catalog clustering. Policies see only purchased scores."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Callable, Mapping

from .graph_lexical import code_evidence, model_codes

Pair = tuple[str, str]


def pair(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


def logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-40, min(40, x))))


@dataclass(frozen=True)
class GraphConfig:
    anchor: float = 0.75
    mean: float = 0.45
    coverage: float = 0.20
    veto: float = 0.08
    cheap_coef: tuple[float, ...] | None = (
        None  # intercept, cheap log odds, code agreement, conflict
    )
    joint_coef: tuple[float, ...] | None = (
        None  # intercept, cheap + neural log odds, code agreement, conflict
    )

    def cheap_probability(self, raw: float, code=(0, 0, 0)) -> float:
        if self.cheap_coef is None:
            return raw
        bias, weight, agree, conflict, alternative = self.cheap_coef
        return sigmoid(
            bias
            + weight * logit(raw)
            + agree * code[0]
            + conflict * code[1]
            + alternative * code[2]
        )

    def verified_probability(
        self, cheap: float, neural: float, code=(0, 0, 0)
    ) -> float:
        if self.joint_coef is None:
            return neural
        intercept, cheap_weight, neural_weight, agree, conflict, alternative = (
            self.joint_coef
        )
        return sigmoid(
            intercept
            + cheap_weight * logit(cheap)
            + neural_weight * logit(neural)
            + agree * code[0]
            + conflict * code[1]
            + alternative * code[2]
        )


@dataclass
class GraphResult:
    clusters: list[list[str]]
    calls: int = 0
    traces: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)


class Partition:
    def __init__(self, ids):
        self.owner = {i: i for i in ids}
        self.members = {i: {i} for i in self.owner}

    def join(self, a, b):
        if len(self.members[a]) < len(self.members[b]):
            a, b = b, a
        absorbed = self.members.pop(b)
        self.members[a].update(absorbed)
        for i in absorbed:
            self.owner[i] = a

    def clusters(self):
        return sorted(sorted(group) for group in self.members.values())


def connected_components(ids, scores, threshold):
    partition = Partition(ids)
    for (a, b), score in sorted(scores.items()):
        left, right = partition.owner[a], partition.owner[b]
        if score >= threshold and left != right:
            partition.join(left, right)
    return partition.clusters()


def _cross_edges(left, right, adjacency):
    if len(left) > len(right):
        left, right = right, left
    return sorted(pair(a, b) for a in left for b in adjacency[a].intersection(right))


def _agglomerate(ids, scores, adjacency, config, verified, capture):
    partition = Partition(ids)
    cuts = []
    decisions = []
    vetoed = {k for k in verified if scores[k] < config.veto}
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        if scores[key] < config.anchor:
            break
        a, b = (partition.owner[i] for i in key)
        if a == b:
            continue
        left, right = partition.members[a], partition.members[b]
        cross = _cross_edges(left, right, adjacency)
        mean = sum(scores[k] for k in cross) / len(cross)
        density = len(cross) / (len(left) * len(right))
        conflict = next((k for k in cross if k in vetoed), None)
        reason = (
            "verified_veto"
            if conflict
            else "low_mean"
            if mean < config.mean
            else "sparse_evidence"
            if density < config.coverage
            else "accepted"
        )
        if capture == "decisions":
            decisions.append(
                dict(
                    trigger=key,
                    anchor=scores[key],
                    mean=mean,
                    coverage=density,
                    left=sorted(left),
                    right=sorted(right),
                    evidence_count=len(cross),
                    conflict=conflict,
                    reason=reason,
                )
            )
        if reason == "accepted":
            if capture == "cuts":
                cuts.append((sorted(left), sorted(right), cross))
            partition.join(a, b)
    return partition, cuts, decisions


def _priorities(groups, scores, sources, config, policy):
    queue = []
    for kind, left, right, edges in groups:
        counts = Counter(sources[i] for i in right)
        impact = len(left) * len(right) - sum(counts[sources[i]] for i in left)
        peak = max(scores[k] for k in edges)
        mean = sum(scores[k] for k in edges) / len(edges)
        # Distance to the tightest continuous merge gate, in log odds.
        margin = min(
            logit(peak) - logit(config.anchor), logit(mean) - logit(config.mean)
        )
        uncertainty = 1 / (1 + abs(margin)) ** 2
        multiplier = math.log2(2 + impact) if policy == "impact" else 1.0
        # A cheap merge is audited at its weakest available link. For a deferred
        # group, inspect its strongest link first. This choice is policy-invariant.
        ordered = sorted(
            edges, key=lambda k: (scores[k] if margin >= 0 else -scores[k], k)
        )
        for rank, key in enumerate(ordered, 1):
            priority = uncertainty * multiplier / rank
            queue.append((priority, key, kind, impact, uncertainty, rank))
    return sorted(queue, key=lambda item: (-item[0], item[1]))


class GraphPlan:
    """The frozen cheap-only seed forest and its candidate evidence universe."""

    def __init__(
        self, records, cheap_scores: Mapping[Pair, float], config=GraphConfig()
    ):
        self.config = config
        sources = {r["id"]: r["source"] for r in records}
        if len(sources) != len(records):
            raise ValueError("Duplicate record ID")
        self.ids = sorted(sources)
        self.raw = {}
        self.adjacency = {i: set() for i in sources}
        for (a, b), value in cheap_scores.items():
            k = pair(a, b)
            if a == b or a not in sources or b not in sources or k in self.raw:
                raise ValueError(f"Invalid or duplicate candidate {k}")
            if not 0 <= value <= 1:
                raise ValueError("Invalid cheap probability")
            self.raw[k] = float(value)
            self.adjacency[a].add(b)
            self.adjacency[b].add(a)
        self.codes = model_codes(records)
        self.scores = {
            k: config.cheap_probability(v, code_evidence(self.codes, k))
            for k, v in self.raw.items()
        }
        partition, cuts, _ = _agglomerate(
            self.ids, self.scores, self.adjacency, config, (), "cuts"
        )
        groups = [("audit_seed", *cut) for cut in cuts]
        outside = defaultdict(list)
        for k in self.scores:
            a, b = (partition.owner[i] for i in k)
            if a != b:
                outside[pair(a, b)].append(k)
        for (a, b), keys in outside.items():
            groups.append(
                (
                    "deferred_merge",
                    sorted(partition.members[a]),
                    sorted(partition.members[b]),
                    sorted(keys),
                )
            )
        self.seed_clusters = partition.clusters()
        scheduled = [edge for _, _, _, edges in groups for edge in edges]
        if len(scheduled) != len(self.raw) or set(scheduled) != self.raw.keys():
            raise RuntimeError(
                "Seed cuts and deferred merges must partition every candidate exactly once"
            )
        self.groups = groups
        self.sources = sources

    def _requests(self, budget, policy):
        if (
            policy not in {"impact", "uncertainty"}
            or not isinstance(budget, int)
            or budget < 0
        ):
            raise ValueError(
                "Expected impact/uncertainty and a nonnegative integer budget"
            )
        queue = (
            _priorities(self.groups, self.scores, self.sources, self.config, policy)
            if budget
            else []
        )
        return queue[:budget]

    def purchase_queue(self, budget, policy):
        return [item[1] for item in self._requests(budget, policy)]

    def run(
        self, predict: Callable[[Pair], float], budget: int, policy: str, capture=True
    ):
        return self.run_batch(
            lambda keys: [predict(k) for k in keys], budget, policy, capture
        )

    def run_batch(self, predict_many, budget: int, policy: str, capture=True):
        requests = self._requests(budget, policy)
        keys = [item[1] for item in requests]
        values = predict_many(keys) if keys else []
        scores = self.scores.copy()
        verified = set()
        traces = []
        for (priority, key, kind, impact, uncertainty, rank), value in zip(
            requests, values, strict=True
        ):
            neural = float(value)
            if not 0 <= neural <= 1:
                raise ValueError("Invalid neural probability")
            scores[key] = self.config.verified_probability(
                self.raw[key], neural, code_evidence(self.codes, key)
            )
            verified.add(key)
            if capture:
                traces.append(
                    dict(
                        pair=key,
                        kind=kind,
                        cross_source_exposure=impact,
                        uncertainty=uncertainty,
                        priority=priority,
                        evidence_rank=rank,
                        cheap=self.scores[key],
                        raw_neural=neural,
                        verified=scores[key],
                    )
                )
        partition, _, decisions = _agglomerate(
            self.ids,
            scores,
            self.adjacency,
            self.config,
            verified,
            "decisions" if capture else None,
        )
        return GraphResult(partition.clusters(), len(verified), traces, decisions)


def cluster(
    records, cheap_scores, predict, budget=0, policy="impact", config=GraphConfig()
):
    return GraphPlan(records, cheap_scores, config).run(predict, budget, policy)
