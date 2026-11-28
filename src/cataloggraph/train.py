"""Select feature and cross-encoder classifiers exclusively on validation labels."""

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from transformers import get_linear_schedule_with_warmup

from .data import join, pairs, table, write_json
from .metrics import operating_threshold, classification
from .models import MODEL, ROBERTA, CrossScorer, features


def score(y, p):
    return classification(y, p, operating_threshold(y, p))


def fit_fast(train, valid, labels, targets, folder):
    folder.mkdir(parents=True, exist_ok=True)
    x, v = [
        np.asarray([features(pair) for pair in chunk], dtype=np.float32)
        for chunk in (train, valid)
    ]
    report = {}
    with threadpool_limits(limits=3):
        for name, estimator in [
            ("logistic", LogisticRegression(max_iter=400)),
            (
                "gbdt",
                HistGradientBoostingClassifier(
                    max_iter=220,
                    learning_rate=0.075,
                    max_leaf_nodes=15,
                    l2_regularization=2,
                    early_stopping=False,
                    random_state=17,
                ),
            ),
        ]:
            estimator.fit(x, labels)
            p = estimator.predict_proba(v)[:, 1]
            report[name] = score(targets, p)
            joblib.dump(estimator, folder / (name + ".joblib"))
        best = max(report, key=lambda name: report[name]["average_precision"])
        selected = joblib.load(folder / (best + ".joblib"))
        joblib.dump(selected, folder / "fast.joblib")
        np.save(folder / "fast-valid.npy", selected.predict_proba(v)[:, 1])
    return dict(methods=report, selected=best)


def fit_cross(
    train,
    valid,
    labels,
    targets,
    folder,
    seed,
    epochs=3,
    max_length=192,
    hard_negative_repeats=False,
    backbone=MODEL,
):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scorer = CrossScorer.load(backbone)
    scorer.max_length = max_length
    scorer.model.config.cataloggraph_max_length = max_length
    learning_rate = 2e-5 if backbone == ROBERTA else 3e-5
    optim = torch.optim.AdamW(
        scorer.model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    size = 24 if backbone == ROBERTA else 48

    indices = np.arange(len(labels))
    if hard_negative_repeats:
        # Repeat only observed negative training pairs that overlap strongly on title.
        from rapidfuzz.fuzz import token_set_ratio

        neg = np.flatnonzero(labels == 0)
        ranked = sorted(
            neg,
            key=lambda i: (
                -token_set_ratio(
                    train[i][0]["title"].casefold(), train[i][1]["title"].casefold()
                ),
                int(i),
            ),
        )
        indices = np.concatenate((indices, ranked[: len(neg) // 4]))
    steps = epochs * int(np.ceil(len(indices) / size))
    sched = get_linear_schedule_with_warmup(optim, int(0.08 * steps), steps)
    metrics, best = [], -1
    for epoch in range(epochs):
        scorer.model.train()
        start = time.perf_counter()
        loss_sum = 0.0
        for batch in np.array_split(
            rng.permutation(indices), int(np.ceil(len(indices) / size))
        ):
            # Vary orientation, preserving the pair's observed training label.
            batch_pairs = [
                train[i] if rng.random() < 0.5 else train[i][::-1] for i in batch
            ]
            tokens = scorer.tokens(batch_pairs)
            y = torch.as_tensor(labels[batch], device=scorer.device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=scorer.device == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                loss = scorer.model(**tokens, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.model.parameters(), 1.0)
            optim.step()
            sched.step()
            loss_sum += loss.item() * len(batch)
        probs = scorer.predict_proba(valid)
        row = dict(
            epoch=epoch + 1,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
            if scorer.device == "cuda"
            else None,
            device=torch.cuda.get_device_name() if scorer.device == "cuda" else "CPU",
            training_pairs=len(train),
            presentations=len(indices),
            train_loss=loss_sum / len(indices),
            epoch_and_validation_seconds=time.perf_counter() - start,
            **score(targets, probs),
        )
        metrics.append(row)
        print(json.dumps(row), flush=True)
        if row["average_precision"] > best:
            best = row["average_precision"]
            scorer.model.save_pretrained(folder / "cross")
            scorer.tokenizer.save_pretrained(folder / "cross")
            np.save(folder / "cross-valid.npy", probs)
        write_json(folder / "cross-history.json", metrics)
    return metrics


def run(
    seed=17,
    folder="models",
    epochs=3,
    max_length=192,
    dataset=None,
    hard_negative_repeats=False,
    backbone=MODEL,
):
    pipeline_start = time.perf_counter()
    folder = Path(folder)
    if dataset is None:
        a, b = table("A"), table("B")
        train_rows, valid_rows = pairs("train"), pairs("valid")
        train, valid = join(train_rows, a, b), join(valid_rows, a, b)
        labels, targets = [
            np.array([y for _, _, y in rows], dtype=np.int64)
            for rows in (train_rows, valid_rows)
        ]
        del a, b
    else:
        train, valid, labels, targets = dataset
    fast = fit_fast(train, valid, labels, targets, folder)
    write_json(folder / "fast-validation.json", fast)
    print(json.dumps(fast), flush=True)
    history = fit_cross(
        train,
        valid,
        labels,
        targets,
        folder,
        seed,
        epochs,
        max_length,
        hard_negative_repeats,
        backbone,
    )
    select(
        folder,
        targets,
        seed,
        max_length,
        history,
        fast,
        backbone,
        time.perf_counter() - pipeline_start,
    )


def select(folder, targets, seed, max_length, history, fast, backbone, elapsed):
    cheap, neural = [np.load(folder / (n + "-valid.npy")) for n in ("fast", "cross")]
    grid = {
        str(w): score(targets, (1 - w) * cheap + w * neural)
        for w in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    best = max(grid, key=lambda w: grid[w]["average_precision"])
    write_json(
        folder / "selection.json",
        dict(
            seed=seed,
            backbone=backbone,
            fit_and_select_seconds=elapsed,
            max_length=max_length,
            epochs=history,
            fast=fast,
            selection_metric="validation average precision; probability threshold maximizes validation F1",
            blends=grid,
            neural_weight=float(best),
            threshold=grid[best]["threshold"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--folder", default="models")
    p.add_argument("--hard-negative-repeats", action="store_true")
    run(**vars(p.parse_args()))
