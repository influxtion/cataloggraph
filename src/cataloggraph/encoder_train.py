"""Fine-tune the bi-encoder using only judgments attached to the current training query."""

import json
import time
from collections import defaultdict

import faiss
import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from .data import pairs, table, write_json
from .models import DenseEncoder, MODEL, REVISION


def group_judgments(rows):
    groups = defaultdict(list)
    for a, b, y in rows:
        groups[a].append((b, y))
    return groups


def validation_recall(encoder, valid, left, right):
    positive = defaultdict(set)
    ids = list(dict.fromkeys(b for _, b, _ in valid))
    for a, b, y in valid:
        if y:
            positive[a].add(b)
    reference = encoder.encode([right[b] for b in ids])
    q = encoder.encode([left[a] for a in positive])
    index = faiss.IndexFlatIP(reference.shape[1])
    index.add(reference)
    _, rank = index.search(q, 20)
    total = sum(map(len, positive.values()))
    return {
        str(k): sum(
            len({ids[int(i)] for i in row[:k]} & truth)
            for row, truth in zip(rank, positive.values())
        )
        / total
        for k in (5, 20)
    }


def ranking_loss(sims, labels, queries):
    # Hardest explicitly judged negative within each query. Other queries never act as negatives.
    neg = torch.where(labels == 0, sims.detach(), -torch.inf)
    max_neg = torch.full((int(queries.max()) + 1,), -torch.inf, device=sims.device)
    max_neg.scatter_reduce_(0, queries, neg, reduce="amax")
    # Select a single hardest score per query but retain gradients on both sides.
    chosen = (labels == 0) & (sims.detach() == max_neg[queries])
    hard = torch.full_like(max_neg, -torch.inf).scatter_reduce(
        0, queries[chosen], sims[chosen], reduce="amax"
    )
    matched = (labels == 1) & torch.isfinite(hard[queries])
    calibrated = torch.nn.functional.binary_cross_entropy_with_logits(
        12 * (sims - 0.55), labels
    )
    if not matched.any():
        return calibrated
    margin = hard[queries[matched]] + 0.08 - sims[matched]
    return calibrated + torch.nn.functional.softplus(16 * margin).mean()


def train(seed=17, epochs=5):
    faiss.omp_set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    a, b = table("A"), table("B")
    rows, valid = pairs("train"), pairs("valid")
    groups = group_judgments(rows)
    keys = list(groups)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    encoder = DenseEncoder()
    size = 24
    steps = epochs * int(np.ceil(len(keys) / size))
    optim = torch.optim.AdamW(encoder.model.parameters(), lr=2e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.08 * steps), steps)
    history = []
    best = -1.0
    baseline = validation_recall(encoder, valid, a, b)
    for e in range(epochs):
        start = time.perf_counter()
        encoder.model.train()
        loss_sum = 0.0
        for chunk in np.array_split(
            rng.permutation(keys), int(np.ceil(len(keys) / size))
        ):
            local_b = list(
                dict.fromkeys(bid for aid in chunk for bid, _ in groups[aid])
            )
            b_pos = {bid: i for i, bid in enumerate(local_b)}
            labels, qi, bi = zip(
                *[
                    (y, i, b_pos[bid])
                    for i, aid in enumerate(chunk)
                    for bid, y in groups[aid]
                ]
            )
            labels = torch.tensor(labels, device=encoder.device, dtype=torch.float32)
            qi = torch.tensor(qi, device=encoder.device)
            bi = torch.tensor(bi, device=encoder.device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=encoder.device == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                vec = encoder.embed(
                    [a[aid] for aid in chunk] + [b[bid] for bid in local_b]
                )
                sim = (vec[qi] * vec[len(chunk) + bi]).sum(1)
                loss = ranking_loss(sim, labels, qi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0)
            optim.step()
            sched.step()
            loss_sum += loss.item() * len(qi)
        recall = validation_recall(encoder, valid, a, b)
        row = dict(
            epoch=e + 1,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
            if encoder.device == "cuda"
            else None,
            seconds=time.perf_counter() - start,
            train_loss=loss_sum / len(rows),
            validation=recall,
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        if recall["5"] > best:
            best = recall["5"]
            encoder.model.save_pretrained("models/encoder")
            encoder.tokenizer.save_pretrained("models/encoder")
        write_json(
            "reports/encoder-development.json",
            dict(
                model=MODEL,
                revision=REVISION,
                seed=seed,
                train_pairs=len(rows),
                train_queries=len(keys),
                train_positive=sum(y for _, _, y in rows),
                objective="BCE 12*(cosine-.55) + softplus(16*(hardest observed negative+.08-positive))",
                checkpoint_rule="highest recall@5 against unique official validation right-side listings",
                validation_references=len({bid for _, bid, _ in valid}),
                frozen_proxy_recall=baseline,
                epochs=history,
            ),
        )


if __name__ == "__main__":
    train()
