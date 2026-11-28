"""Reproduce preparation, validation selection, freezing and held-out evaluation."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="cataloggraph")
    parser.add_argument(
        "--run-dir", type=Path, help="working directory for data, models, and reports"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "prepare", help="Download and checksum WDC Block and ALASKA, then clean ALASKA"
    )
    fit = sub.add_parser(
        "train", help="Fit pair models on training data and select using validation"
    )
    fit.add_argument(
        "--protocol",
        choices=["wdc", "unseen", "transfer", "encoder", "unseen-roberta"],
        default="wdc",
    )
    fit.add_argument("--seed", type=int, default=17)
    search = sub.add_parser(
        "index", help="Build all label-blind query rankings for WDC"
    )
    search.add_argument("method", choices=["lexical", "dense", "trained", "rerank"])
    for name in ("freeze", "evaluate", "audit"):
        cmd = sub.add_parser(name)
        cmd.add_argument("protocol", choices=["wdc", "unseen"])
    cache = sub.add_parser(
        "export", help="Materialize graph embeddings or cache pair scores"
    )
    cache.add_argument("kind", choices=["graph-vectors", "graph-scores"])
    args = parser.parse_args()
    if args.run_dir:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(args.run_dir)
    if args.command == "prepare":
        from .data import prepare

        prepare()
    elif args.command == "train":
        from .train import run

        if args.protocol == "encoder":
            from .encoder_train import train

            train(seed=args.seed)
        elif args.protocol == "unseen-roberta":
            from .unseen import training
            from .models import ROBERTA

            run(
                seed=args.seed,
                folder="models/unseen-roberta",
                epochs=4,
                max_length=160,
                dataset=training(),
                backbone=ROBERTA,
            )
        elif args.protocol == "unseen":
            from .unseen import training

            run(
                seed=args.seed,
                folder="models/unseen",
                epochs=5,
                max_length=192,
                dataset=training(),
            )
        elif args.protocol == "wdc":
            run(
                seed=args.seed,
                folder=f"models/wdc{args.seed}",
                epochs=5,
                max_length=192,
                hard_negative_repeats=True,
            )
        else:
            run(seed=args.seed, folder="models", epochs=3, max_length=256)
    elif args.command == "index":
        if args.method == "rerank":
            from .rerank import prepare

            prepare()
        else:
            from .retrieval import build

            build(args.method)
    elif args.command == "freeze":
        from .benchmark import freeze

        freeze(
            args.protocol, "models/wdc17" if args.protocol == "wdc" else "models/unseen"
        )
    elif args.command == "evaluate":
        from .benchmark import evaluate

        evaluate(args.protocol)
    elif args.command == "audit":
        from .benchmark import load_json, audit_predictions

        audit_predictions(load_json(f"reports/{args.protocol}-test.json"))
    elif args.kind == "graph-vectors":
        from .transfer import graph_vectors

        graph_vectors()
    else:
        from .transfer import cache_graph

        cache_graph()


if __name__ == "__main__":
    main()
