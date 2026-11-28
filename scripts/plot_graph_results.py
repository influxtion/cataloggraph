"""Create public figures from the frozen graph report, without running a model."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PALETTE = {
    "impact": "#087F79",
    "uncertainty": "#C65624",
    "connected_components": "#525F7C",
    "lexical_components": "#7E5789",
    "all_candidates": "#1C293A",
}
NAMES = {
    "impact": "Impact-weighted",
    "uncertainty": "Uncertainty",
    "connected_components": "Tuned connected components",
    "lexical_components": "Exact model code",
    "all_candidates": "Every candidate verified",
}


def prepare(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#ADB5BF")
    ax.grid(axis="y", color="#DDE2E7", lw=0.7)
    ax.set_axisbelow(True)


def plot(report, folder):
    folder.mkdir(parents=True, exist_ok=True)
    runs = report["runs"]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.30, wspace=0.12)
    fig.suptitle(
        "Catalog clustering quality across verification budgets",
        x=0.07,
        ha="left",
        fontsize=19,
        weight="bold",
        y=0.97,
    )
    fig.text(
        0.07,
        0.87,
        f"ALASKA Monitor held-out catalog  •  {report['records']:,} listings  •  {report['candidate_coverage']['candidates']:,} candidate pairs",
        color="#3D4A56",
    )
    for ax, (key, title) in zip(
        axes,
        [("cross_source", "Cross-source pairs"), ("all_pairs", "All listing pairs")],
    ):
        prepare(ax)
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set_xlim(-22, 646)
        ax.axvspan(553, 646, color="#F1F3F5", zorder=-1)
        for policy, marker in [("uncertainty", "s"), ("impact", "o")]:
            selected = sorted(
                (r for r in runs if r["policy"] == policy), key=lambda r: r["calls"]
            )
            ax.plot(
                [r["calls"] for r in selected],
                [r["metrics"][key]["f1"] for r in selected],
                marker=marker,
                color=PALETTE[policy],
                lw=1.75,
                ms=5,
                label=NAMES[policy],
            )
        for policy, linestyle in [
            ("lexical_components", "--"),
            ("connected_components", ":"),
        ]:
            row = next(r for r in runs if r["policy"] == policy)
            ax.axhline(
                row["metrics"][key]["f1"],
                label=NAMES[policy] + " (0 calls)",
                color=PALETTE[policy],
                lw=1.7,
                ls=linestyle,
            )
        full = next(r for r in runs if r["policy"] == "all_candidates")
        ax.scatter(
            600,
            full["metrics"][key]["f1"],
            marker="D",
            color=PALETTE["all_candidates"],
            s=45,
            label=NAMES["all_candidates"],
            zorder=3,
        )
        ax.set_xticks(
            [0, 64, 128, 256, 512, 600],
            ["0", "64", "128", "256", "512", f"{full['calls']:,}"],
        )
        ax.set_xlabel("Unique verifier calls")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Pairwise F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.065, 0.09),
        fontsize=9,
        frameon=False,
        ncol=3,
    )
    fig.text(
        0.07,
        0.045,
        "Shaded region shows the separate full-verification reference. The last horizontal interval is compressed.",
        fontsize=9,
        color="#505D68",
    )
    fig.savefig(folder / "graph_quality_cost.png", dpi=180)
    plt.close(fig)

    pri = report["primary"]
    ci = pri["paired_uncertainty"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.71, bottom=0.32, wspace=0.28)
    fig.suptitle(
        "Effect of impact weighting at 256 verifier calls",
        x=0.08,
        ha="left",
        fontsize=18,
        weight="bold",
        y=0.97,
    )
    fig.text(
        0.08,
        0.84,
        "Differences are impact-weighted minus uncertainty-only. Whiskers show paired 95% bootstrap intervals.",
        fontsize=10,
    )
    for ax, (name, point, interval, unit) in zip(
        axes,
        [
            (
                "False cross-source matches",
                pri["impact_fp"] - pri["uncertainty_fp"],
                ci["fp_difference_interval"],
                "Difference in pair count",
            ),
            (
                "Cross-source recall",
                100 * pri["cross_source_recall_difference"],
                [100 * x for x in ci["recall_difference_interval"]],
                "Difference in percentage points",
            ),
        ],
    ):
        ax.set_title(name, loc="left", fontsize=11, weight="bold")
        lo, hi = interval
        ax.errorbar(
            point,
            0,
            xerr=[[point - lo], [hi - point]],
            fmt="o",
            markersize=7,
            color=PALETTE["impact"],
            capsize=7,
            lw=2,
        )
        ax.axvline(0, color="#566678", ls="--", lw=1)
        ax.annotate(
            f"{point:+.3f} pp" if "recall" in name else f"{point:+d} pairs",
            (point, 0),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_ylim(-0.7, 0.7)
        span = max(hi - lo, abs(point) * 0.2, 1e-4)
        ax.set_xlim(min(0, lo) - span * 0.12, max(0, hi) + span * 0.12)
        ax.set_xlabel(unit)
    fig.text(
        0.08,
        0.09,
        f"{ci['draws']:,} draws over {ci['unit_count']} joint graph components. The largest component contains {ci['largest_unit_listings']} listings.",
        fontsize=9,
        color="#505D68",
    )
    fig.savefig(folder / "graph_paired_uncertainty.png", dpi=180)
    plt.close(fig)


def plot_runtime(report, folder):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in report["baseline_runs"]:
        if row["phase"] == "timed":
            groups[NAMES[row["policy"]] + " (0 calls)"].append(row)
    for row in report["runs"]:
        name = (
            "Seed graph (0 calls)"
            if row["budget"] == 0
            else f"{NAMES[row['policy']]} ({row['budget']:,} calls)"
        )
        groups[name].append(row)
    medians = [
        (k, sorted(v, key=lambda r: r["end_to_end_s"])[len(v) // 2])
        for k, v in groups.items()
    ]
    fig, (ax, full_ax) = plt.subplots(
        2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [4, 1]}
    )
    fig.subplots_adjust(left=0.24, right=0.95, top=0.78, bottom=0.21, hspace=0.53)
    fig.suptitle(
        "Time to rebuild the held-out catalog",
        x=0.05,
        y=0.97,
        ha="left",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.05,
        0.89,
        "Real batched inference on 1,724 in-memory listings. Each bar shows the run with median end-to-end time.",
        fontsize=10,
    )
    stage_names = [
        "Encoding and retrieval",
        "Cheap pair scoring",
        "Graph and scheduling",
        "Neural verification",
    ]
    palette = ["#78A0B0", "#D39D62", "#667588", "#0D7B73"]
    for axis, rows in ((ax, medians[:-1]), (full_ax, medians[-1:])):
        for i, (name, r) in enumerate(rows):
            if "retrieval_with_encoding_s" in r:
                durations = [
                    r["retrieval_with_encoding_s"],
                    r["pair_scoring_s"],
                    r["connected_components_s"],
                    0.0,
                ]
            else:
                durations = [
                    r["dense_encode_s"] + r["candidate_build_s"],
                    r["cheap_all_pairs_s"],
                    r["seed_graph_s"]
                    + r["priority_and_batch_setup_s"]
                    + r["graph_after_selection_s"],
                    r["real_neural_s"],
                ]
            left = 0.0
            for label, color, value in zip(stage_names, palette, durations):
                axis.barh(
                    i,
                    value,
                    left=left,
                    color=color,
                    height=0.55,
                    label=label if i == 0 else None,
                )
                left += value
            axis.annotate(
                f"{r['end_to_end_s']:.2f} s",
                (left, i),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        axis.set_yticks(range(len(rows)), [name for name, _ in rows])
        axis.invert_yaxis()
        axis.set_xlim(0, max(r["end_to_end_s"] for _, r in rows) * 1.15)
        axis.spines[["left", "right", "top"]].set_visible(False)
        axis.grid(axis="x", color="#DDE2E7", lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
    full_ax.set_xlabel(
        "Elapsed seconds. The full-verification row uses a separate time scale."
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.045, 0.055),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.05,
        0.034,
        "Three warmed measurements per configuration. Each rebuild recomputes embeddings and scores. Model loading is measured separately.",
        fontsize=9,
        color="#505D68",
    )
    fig.savefig(folder / "graph_runtime.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/graph-test.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--runtime", type=Path, default=Path("reports/graph-runtime.json")
    )
    args = parser.parse_args()
    plot(json.loads(args.report.read_text(encoding="utf-8")), args.output)
    if args.runtime.exists():
        plot_runtime(json.loads(args.runtime.read_text(encoding="utf-8")), args.output)
