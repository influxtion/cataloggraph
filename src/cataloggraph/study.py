"""Render the measured held-out benchmarks and compact validation record."""

from pathlib import Path

import numpy as np

from .benchmark import load_json
from .data import sha256


LABELS = {
    "bm25": "BM25",
    "dense": "Frozen MiniLM",
    "trained": "Tuned MiniLM",
    "hybrid": "Rank fusion",
    "reranked": "GBDT rerank",
}
PAIR_LABELS = {
    "logistic": "Logistic",
    "gbdt": "GBDT",
    "cross": "Cross-encoder",
    "blend": "Selected blend",
}


def percent(value):
    return f"{100 * value:.1f}%"


def figures(wdc, unseen, dest, overlap):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
        }
    )
    colors = ["#536575", "#985f1e", "#008581", "#1354a4", "#842f68"]
    fig, ax = plt.subplots(figsize=(8.2, 4.35), layout="constrained")
    for (key, label), color, marker in zip(
        LABELS.items(), colors, ["o", "^", "s", "D", "P"]
    ):
        series = wdc["retrieval"]["methods"][key]
        ax.plot(
            range(4),
            [series[str(k)]["recall"] for k in (5, 20, 50, 100)],
            marker=marker,
            lw=2.1,
            label=label,
            color=color,
        )
    ax.set(
        xticks=range(4),
        xticklabels=[5, 20, 50, 100],
        ylim=(0, 1.04),
        xlabel="Maximum output candidates per query",
        ylabel="Recall of official positive pairs",
        title=f"WDC Block Medium  ·  {wdc['retrieval']['references']:,} reference listings",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#deE4e7")
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=9)
    foot = f"Official WDC Block test includes {overlap['excluded_pairs']} repeated development pairs. See the duplicate-free sensitivity analysis."
    fig.text(0.5, -0.025, foot, ha="center", fontsize=8, color="#45545e")
    fig.savefig(
        dest / "retrieval-recall.png", dpi=170, bbox_inches="tight", pad_inches=0.12
    )
    plt.close(fig)
    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 4.25), sharey=True, layout="constrained"
    )
    methods = list(PAIR_LABELS)
    if all(r["pair"]["neural_weight"] == 1.0 for r in (wdc, unseen)):
        methods.remove("blend")
    x = np.arange(len(methods))
    width = 0.34
    for ax, report, name in zip(
        axes, (wdc, unseen), ("WDC Block Medium", "WDC Products · unseen")
    ):
        scores = report["pair"]["methods"]
        for offset, metric, label, color in (
            (-0.5, "f1", "F1", "#155984"),
            (0.5, "average_precision", "Average precision", "#00a181"),
        ):
            vals = [scores[k][metric] for k in methods]
            bars = ax.bar(
                x + offset * width, vals, width=width, label=label, color=color
            )
            ax.bar_label(
                bars,
                labels=[f"{v * 100:.0f}" for v in vals],
                padding=2,
                fontsize=8,
                color="#23333f",
            )
        ax.set(
            xticks=x,
            xticklabels=[PAIR_LABELS[k] for k in methods],
            ylim=(0, 1.05),
            title=name,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dee4e7")
    axes[0].set_ylabel("Official test score")
    axes[0].legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    caption = f"WDC Block includes {overlap['excluded_pairs']} repeated development pairs. WDC Products test shares zero entities with development."
    fig.text(0.5, -0.025, caption, ha="center", fontsize=8, color="#45545e")
    fig.savefig(
        dest / "pair-quality.png", dpi=170, bbox_inches="tight", pad_inches=0.12
    )
    plt.close(fig)


def generate():
    reports = Path("reports")
    dest = reports / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    wdc, unseen = [load_json(reports / (p + "-test.json")) for p in ("wdc", "unseen")]
    wlock, ulock = [load_json(reports / (p + "-lock.json")) for p in ("wdc", "unseen")]
    audit_path = reports / "wdc-overlap-audit.json"
    if not audit_path.exists() or load_json(audit_path)[
        "original_report_sha256"
    ] != sha256(reports / "wdc-test.json"):
        from .overlap_audit import audit

        audit()
    overlap = load_json(audit_path)
    figures(wdc, unseen, dest, overlap)
    novel = overlap["retrieval"]
    unseen_methods = unseen["pair"]["methods"]
    delta = overlap["retrieval_delta_vs_bm25"]["hybrid"]["20"]
    lo, hi = delta["percentile_95"]
    out = [
        "# Product matching experiments",
        "",
        f"On WDC Products’ entity-disjoint test, validation selected RoBERTa alone. It scored **{percent(unseen_methods['cross']['f1'])} F1** against **{percent(unseen_methods['gbdt']['f1'])}** for gradient-boosted trees across {unseen_methods['cross']['n']:,} pairs.",
        "",
        f"WDC Block’s official test repeats {overlap['overlap_train']} training pairs and {overlap['overlap_valid']} validation pairs. A retrospective audit removed all {overlap['excluded_pairs']} repeats, leaving {overlap['remaining_pairs']:,} pairs and {overlap['remaining_positives']} labeled positives. With all original checkpoints, ranks and thresholds fixed, hybrid recall@20 was **{percent(novel['hybrid']['20']['recall'])}** against **{percent(novel['bm25']['20']['recall'])}** for BM25 ({delta['delta'] * 100:+.1f} points, paired 95% interval {lo * 100:+.1f} to {hi * 100:+.1f}). Product entities can still recur across these pair-disjoint files.",
        "",
        "| Exact-pair-disjoint WDC subset | Recall@5 | Recall@20 | Recall@100 |",
        "|---|---:|---:|---:|",
        *[
            "| "
            + LABELS[m]
            + " | "
            + " | ".join(percent(novel[m][str(k)]["recall"]) for k in (5, 20, 100))
            + " |"
            for m in ("bm25", "hybrid", "reranked")
        ],
        "",
        f"On those same novel pairs, the WDC Block cross-encoder scored {percent(overlap['pair_methods']['cross']['f1'])} F1 and the tree baseline scored {percent(overlap['pair_methods']['gbdt']['f1'])}. [Overlap audit with counts, hashes and intervals](wdc-overlap-audit.json)",
        "",
        "## Official WDC Block retrieval over 200,000 reference listings",
        "",
    ]
    r = wdc["retrieval"]
    ids = r["methods"]["bm25"]["5"]
    out += [
        f"Every blocker searched all {r['references']:,} listings in table B for all {r['all_queries']:,} listings in table A. Recall measures the fraction of the {ids['positives']:,} official test positive pairs found at each cutoff. The positive pairs cover {ids['queries']:,} queries. Other returned candidates can be unjudged.",
        "",
        "| Blocker | Recall@5 | Recall@20 | Recall@50 | Recall@100 |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, name in LABELS.items():
        out.append(
            "| "
            + name
            + " | "
            + " | ".join(
                percent(r["methods"][n][str(k)]["recall"]) for k in (5, 20, 50, 100)
            )
            + " |"
        )
    out += [
        "",
        "![Retrieval recall by candidate budget](figures/retrieval-recall.png)",
        "",
    ]
    out.extend(
        [
            "### Candidate budgets selected on validation",
            "",
            "For each blocker, validation selected the smallest cutoff reaching 95% recall. The official test recall below uses that frozen cutoff.",
            "",
            "| Blocker | Selected K | Validation recall | Official test recall | Candidate pairs across all queries |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method, budget in r["validation_selected_budgets"].items():
        if budget["k"] is not None:
            out.append(
                f"| {LABELS[method]} | {budget['k']} | {percent(budget['validation_recall'])} | {percent(budget['test_recall'])} | {budget['candidate_count']:,} |"
            )
    out.append("")
    delta = r["paired_recall_delta_vs_bm25"]["reranked"]["20"]
    lo, hi = delta["percentile_95"]
    out += [
        f"At 20 output candidates, the reranked pipeline differed from BM25 by **{delta['delta'] * 100:+.1f} percentage points** of recall (paired 95% bootstrap interval {lo * 100:+.1f} to {hi * 100:+.1f}, {delta['groups']} left-product-entity groups, 1,000 draws). All methods share the same output ceiling. Fusion inspects 100 lexical and 100 vector neighbors. The reranker scores up to 100 fused candidates per query.",
        "",
        "The lexical baseline uses BM25 over title and brand with k1 = 1.2 and b = 0.75. The embedding baselines use mean-pooled, L2-normalized MiniLM representations of title, brand and description, truncated to 96 tokens. The learned bi-encoder combines binary cross-entropy on scaled cosine with a soft margin between each positive and the hardest explicitly labeled negative for the same training query. It chooses its checkpoint using validation recall@5 against the unique right-side validation listings.",
        "",
    ]
    cfg = wlock["retrieval"]
    family = (
        "fine-tuned MiniLM" if cfg["dense_family"] == "trained" else "frozen MiniLM"
    )
    out += [
        f"Validation recall@20 selected {family} and a dense weight of {cfg['dense_weight']:.2f} in reciprocal-rank fusion with offset 30. Validation recall@5 selected a GBDT weight of {cfg['rerank']['learned_weight']:.2f} when interpolating pair probability and reciprocal log rank. [Training objective and epoch history](encoder-development.json) · [Freeze and validation grid](wdc-lock.json)",
        "",
        "## Pair verification",
        "",
        "Each pair scorer sees title, brand and description. IDs, cluster assignments, sources, prices and labels stay outside its features. Logistic regression and gradient-boosted trees use token, fuzzy-string, brand, model-code and numeric agreement features. Cross-encoders jointly tokenize the two listings, randomize their orientation during training and use deterministic text-based ordering for inference.",
        "",
        "| Test protocol | Method | Precision | Recall | F1 | Average precision |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for report, title in [(wdc, "WDC Block"), (unseen, "WDC Products unseen")]:
        for key, name in PAIR_LABELS.items():
            m = report["pair"]["methods"][key]
            out.append(
                "| "
                + title
                + " | "
                + name
                + " | "
                + " | ".join(
                    percent(m[k])
                    for k in ("precision", "recall", "f1", "average_precision")
                )
                + " |"
            )
    out += [
        "",
        "![Pair verification metrics on official test labels](figures/pair-quality.png)",
        "",
    ]
    if wdc["pair"]["neural_weight"] == unseen["pair"]["neural_weight"] == 1.0:
        out.extend(
            [
                "Validation selected a neural weight of 1.0 for both protocols. The selected-blend and cross-encoder rows therefore coincide.",
                "",
            ]
        )
    for report, title in [(wdc, "WDC Block"), (unseen, "WDC Products")]:
        pair = report["pair"]
        m = pair["methods"]["blend"]
        cheap = pair["methods"][pair["selected_fast"]]
        ci = pair["paired_f1_uncertainty"]["percentile_95"]
        out.append(
            f"**{title}.** The selected blend produced {m['tp']:,} true positives, {m['fp']:,} false positives and {m['fn']:,} false negatives among {m['n']:,} labeled pairs. Its F1 differed from the selected cheap scorer by {(m['f1'] - cheap['f1']) * 100:+.1f} points (paired 95% interval {ci[0] * 100:+.1f} to {ci[1] * 100:+.1f})."
        )
        out.append("")
    seeds = wdc["replicates"]
    out += [
        f"The primary WDC Block seed was fixed at 17. Repeating training for seeds 41 and 73 gave mean official-test F1 of {percent(seeds['f1_mean'])} with sample SD {seeds['f1_sample_sd'] * 100:.2f} points. Intervals resample left product entities and keep their listings together. Shared right-side entities may induce additional dependence across groups.",
        "",
        "### Development and leakage audit",
        "",
        "WDC Block uses the official Medium catalog with the large development split. Training used every labeled pair and repeated the top quartile of observed training negatives by title token-set similarity in the five-epoch cross-encoder recipe. The application's graph verifier uses the initial 256-token three-epoch MiniLM transfer checkpoint. Exploratory validation for that initial transfer checkpoint used the original left/right order. Its graph scores and all later five-epoch WDC Block validation scores use canonical text order. The application’s 200,000-listing search defaults to the frozen MiniLM index. CATALOGGRAPH_SEARCH_ENCODER=trained selects the separately checked supervised encoder and matching index.",
        "",
    ]
    wsa = wdc["split_audit"]
    out.extend(
        [
            f"In WDC Block, {wsa['test_pair_overlap']['train']} test pairs occurred verbatim in training and {wsa['test_pair_overlap']['valid']} in validation. Of {wsa['test_entities']} test product entities, {wsa['train_test_common_entities']} also appear in training. The official test report includes separate pair and retrieval metrics for two previously unseen entities and two previously seen entities.",
            "",
            "MiniLM pair training used AdamW at 3e-5 with 48 pairs per optimizer step. The RoBERTa challenger used 2e-5 and 24 pairs. Both schedules used 8% linear warmup followed by linear decay, gradient clipping at 1.0 and weight decay of 0.01. On the measured GPU, training used BF16 autocast and scoring used FP32 weights.",
            "",
        ]
    )
    audit = unseen["split_audit"]
    dev = audit["development"]
    out += [
        f"WDC Products uses separate weights fit from pretrained checkpoints on {dev['training_pairs']:,} pairs from the 80%-corner-case large training file. The official additional 100un validation file contains {dev['train_validation_entity_overlap']} entities shared with training. Selection used the {dev['selection_pairs']:,} pairs (including {dev['selection_positives']} positives) whose two entities were absent from training. The official test contains {audit['test_entities']:,} entities, with {audit['train_test_common_entities']} appearing in training and {audit['validation_test_common_entities']} appearing in validation. The final test retains the entire official file.",
        "",
        "Each trial selects its epoch and blend weight on validation average precision and fixes its threshold on validation F1. The WDC Products comparison selects the backbone using validation blend average precision. Both protocols hash the selected checkpoints, archives and configuration before official test scoring.",
        "",
        "| Trial | Best epoch / total | Tokens | Validation blend AP | Epoch and validation minutes | Checkpoint MiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lock in (wlock, ulock):
        for trial, t in lock["development_trials"].items():
            out.append(
                f"| {trial} | {t['best_epoch']} / {t['epochs']} | {t['max_tokens']} | {percent(t['blend_validation_ap'])} | {t['epochs_and_validation_seconds'] / 60:.1f} | {t['checkpoint_bytes'] / 2**20:.1f} |"
            )
    out += [
        "",
        "The trial times sum optimization and validation. They exclude downloads, feature-baseline fitting, checkpoint writes and full-catalog indexing. Exact model SHA-256 values and software versions appear in the [WDC Block freeze](wdc-lock.json) and [WDC Products freeze](unseen-lock.json).",
        "",
        "## Search and scoring costs",
        "",
        "| CPU HNSW index | Model setup and reference encoding | Index insertion | Query encoding (5,000) | Batched search (5,000) | Single search p50 / p95 | Exact top-100 overlap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, key in (
        ("Frozen MiniLM", "dense_resources"),
        ("Fine-tuned MiniLM", "trained_resources"),
    ):
        d = r[key]
        out.append(
            f"| {title} | {d['encode_reference_seconds']:.1f} s | {d['build_seconds']:.1f} s | {d['query_encode_seconds']:.2f} s | {d['batch_search_seconds']:.2f} s | {d['single_search_p50_ms']:.3f} / {d['single_search_p95_ms']:.3f} ms | {percent(d['exact_top100_overlap'])} |"
        )
    out += [
        "",
        f"Each CPU Faiss HNSW index uses six threads, M = 32, efConstruction = 64 and efSearch = 128. Each occupies {r['dense_resources']['index_bytes'] / 2**20:.1f} MiB. Single-query search times use precomputed vectors and an in-memory index. The exact-neighbor audit samples 128 seeded queries and compares against exhaustive inner-product search. Measured encoder times use one RTX 4060 Laptop GPU. The {cfg['rerank']['cheap_pairs']:,} cheap probability scores took {cfg['rerank']['score_seconds']:.1f} seconds in the separate rerank pass.",
        "",
        "The corpus contains a billion possible A–B pairs. Returning 100 candidates for each query emits at most 500,000 pairs, or 0.05% of the Cartesian product. That fraction describes candidate volume. Indexing, approximate search and reranking have their own measured costs.",
        "",
        "Machine-readable reports include decisions, confusion matrices, sampled PR curves, per-query retrieval intervals and judged-pair cascade results. [WDC Block official test report](wdc-test.json) · [WDC Products held-out report](unseen-test.json) · [WDC Block release](https://webdatacommons.org/largescaleproductcorpus/wdc-block/) · [WDC Products release](https://webdatacommons.org/largescaleproductcorpus/wdc-products/)",
        "",
    ]
    out.extend(
        [
            "### Labeled-pair inference",
            "",
            "| Protocol | Pairs | Logistic | GBDT | Cross-encoder |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for rep in (wdc, unseen):
        cost = rep["pair"]["inference_seconds"]
        n = rep["pair"]["methods"]["blend"]["n"]
        out.append(
            f"| {rep['protocol']} | {n:,} | {cost['logistic']:.2f} s | {cost['gbdt']:.2f} s | {cost['cross']:.2f} s |"
        )
    out.extend(
        [
            "",
            "These single passes time feature extraction or tokenization and batched scoring on the judged test pairs, with models already loaded. The two cross-encoder protocols can select different backbones. The local probability archives reproduce each published pair metric through the audit command.",
            "",
        ]
    )
    live = wdc["full_top_five_verification"]
    out.extend(
        [
            "### Complete top-five verification",
            "",
            f"For all {live['queries']:,} queries, the frozen blend scored every one of the {live['scored']:,} top-five reranked candidate pairs in {live['scoring_seconds']:.1f} seconds ({live['scored_pairs_per_second']:.0f} pairs/s). It accepted {live['accepted']:,}. Of those accepted edges, {live['accepted_without_official_test_judgment']:,} have no label in the official test file. Among the official test pairs, with unretrieved pairs assigned a negative decision, precision was {percent(live['judged_pair_metrics']['precision'])} and recall was {percent(live['judged_pair_metrics']['recall'])}. Precision across all accepted catalog edges is unknown.",
            "",
            "This timing includes pair assembly, string features, tokenizer work and model inference. The index, top-100 hybrid candidate cache and cheap reranking were prepared earlier. Their measured costs appear above.",
            "",
        ]
    )
    (reports / "ml-study.md").write_text("\n".join(out), encoding="utf8")


if __name__ == "__main__":
    generate()
