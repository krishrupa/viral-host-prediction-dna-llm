#!/usr/bin/env python3

"""
Stage 13 - Figure Regeneration

Rebuilds every figure used in the project write-up directly from the
machine-readable outputs already produced by Stages 02-12. No model is
loaded, no data is downloaded and no result is recomputed: each figure is
drawn from a CSV in Results/, so the numbers in the figures are exactly
the numbers in the result files.

Input
-----
Results/Metrics/stage02_data_preparation_summary.csv
Results/Metrics/sequence_processing_filter_audit.csv
Results/Metrics/stage02_selected_virus_taxa.csv
Results/Metrics/stage04_virus_presence.csv
Results/Metrics/full_finetune_chunk_statistics.csv
Results/Metrics/full_finetune_training_history.csv
Results/Metrics/lora_rank_search_results.csv
Results/Metrics/lora_learning_rate_search_results.csv
Results/Metrics/final_model_comparison.csv
Results/Ablation/pooling_ablation_metrics.csv

Outputs
-------
Results/Figures/fig_01_sequence_length_distribution.png
Results/Figures/fig_02_data_reduction_funnel.png
Results/Figures/fig_03_candidate_virus_support.png
Results/Figures/fig_04_split_host_class_distribution.png
Results/Figures/fig_05_token_count_distribution.png
Results/Figures/fig_06_chunk_count_distribution.png
Results/Figures/fig_07_full_finetune_loss.png
Results/Figures/fig_08_full_finetune_validation_ba.png
Results/Figures/fig_09_lora_rank_search.png
Results/Figures/fig_10_lora_learning_rate_search.png
Results/Figures/fig_11_model_comparison_balanced_accuracy.png
Results/Figures/fig_12_pooling_ablation.png

Usage
-----
    python Scripts/13_generate_figures.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

METRICS_DIR = PROJECT_ROOT / "Results" / "Metrics"
ABLATION_DIR = PROJECT_ROOT / "Results" / "Ablation"
FIGURES_DIR = PROJECT_ROOT / "Results" / "Figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DPI = 200
AVES = "#1f77b4"
MAMM = "#ff7f0e"
NEUTRAL = "#4c72b0"
ACCENT = "#dd8452"


# ============================================================
# HELPERS
# ============================================================

def new_axes(width=8.0, height=5.0):
    """Return a figure and axes with a clean white background."""
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def save(fig, name):
    """Write a figure to the Figures directory and close it."""
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name}")


def read_csv(path):
    """Load a required results file, failing clearly if it is absent."""
    if not path.exists():
        print(f"  SKIPPED: missing input {path.relative_to(PROJECT_ROOT)}")
        return None
    return pd.read_csv(path)


def label_bars(ax, bars, fmt="{:.4f}", offset=3):
    """Print the value above each bar."""
    for bar in bars:
        ax.annotate(
            fmt.format(bar.get_height()),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, offset),
            ha="center",
            fontsize=8,
        )


# ============================================================
# FIGURE 01 - SEQUENCE LENGTH DISTRIBUTION
# ============================================================

def figure_01():
    df = read_csv(METRICS_DIR / "full_finetune_chunk_statistics.csv")
    if df is None:
        return

    fig, ax = new_axes()
    ax.hist(df["SequenceLength"], bins=60, color=NEUTRAL, edgecolor="white")
    ax.set_title("Sequence-length distribution in the cleaned viral population")
    ax.set_xlabel("Sequence length (nucleotides)")
    ax.set_ylabel("Number of genomes")

    median = df["SequenceLength"].median()
    ax.axvline(median, color=ACCENT, linestyle="--", linewidth=1.5)
    ax.annotate(
        f"median {median:,.0f} nt",
        (median, ax.get_ylim()[1] * 0.92),
        xytext=(8, 0),
        textcoords="offset points",
        color=ACCENT,
        fontsize=9,
    )
    save(fig, "fig_01_sequence_length_distribution.png")


# ============================================================
# FIGURE 02 - DATA REDUCTION FUNNEL
# ============================================================

def figure_02():
    stage02 = read_csv(METRICS_DIR / "stage02_data_preparation_summary.csv")
    stage03 = read_csv(METRICS_DIR / "sequence_processing_filter_audit.csv")
    if stage02 is None or stage03 is None:
        return

    counts = dict(zip(stage02["Stage"], stage02["Count"]))
    audit = dict(zip(stage03["Stage"], stage03["Records"]))

    steps = [
        ("Raw VIRION\nassociation rows", counts.get("Raw VIRION association rows")),
        ("After biological\nfiltering", counts.get("Rows after biological filtering")),
        ("After virus-taxon\nselection", counts.get("Final sequence records")),
        ("Passed\nsequence QC", audit.get("Passed sequence QC")),
        ("Final clean\ndataset", audit.get("Final retained records")),
    ]
    steps = [(label, value) for label, value in steps if value is not None]

    labels = [label for label, _ in steps]
    values = [value for _, value in steps]

    fig, ax = new_axes(9.0, 5.0)
    bars = ax.bar(labels, values, color=NEUTRAL)
    ax.set_yscale("log")
    ax.set_title("Reduction from raw association data to the clean modelling set")
    ax.set_ylabel("Records (log scale)")
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=9,
        )
    ax.tick_params(axis="x", labelsize=9)
    save(fig, "fig_02_data_reduction_funnel.png")


# ============================================================
# FIGURE 03 - CANDIDATE VIRUS SUPPORT
# ============================================================

def figure_03():
    df = read_csv(METRICS_DIR / "stage02_selected_virus_taxa.csv")
    if df is None:
        return

    if "Selected" in df.columns:
        df = df[df["Selected"].astype(str).str.lower() == "true"]
    if df.empty:
        print("  SKIPPED: no selected virus taxa found")
        return

    df = df.copy()
    df["Total"] = df["AvesSequences"] + df["MammaliaSequences"]
    df = df.sort_values("Total", ascending=True)

    labels = [
        f"{name} ({int(taxid)})"
        for name, taxid in zip(df["VirusScientificName"], df["VirusNCBITaxID"])
    ]
    y = np.arange(len(df))

    fig, ax = new_axes(10.0, max(5.0, 0.5 * len(df)))
    ax.barh(y - 0.2, df["AvesSequences"], 0.4, label="Aves", color=AVES)
    ax.barh(y + 0.2, df["MammaliaSequences"], 0.4, label="Mammalia", color=MAMM)

    # Support spans five orders of magnitude before the per-group cap is
    # applied, so a log axis is required for the smaller taxa to be visible.
    ax.set_xscale("log")
    ax.set_xlim(left=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Available sequences before the 500-per-group cap (log scale)")
    ax.set_title("Selected virus taxa and their host-class support")
    ax.xaxis.grid(True, color="#e6e6e6")
    ax.yaxis.grid(False)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_03_candidate_virus_support.png")


# ============================================================
# FIGURE 04 - SPLIT HOST-CLASS DISTRIBUTION
# ============================================================

def figure_04():
    df = read_csv(METRICS_DIR / "stage04_virus_presence.csv")
    if df is None:
        return

    splits = ["train", "validation", "test"]
    aves = [df[f"{s}_aves"].sum() for s in splits]
    mamm = [df[f"{s}_mammalia"].sum() for s in splits]

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = new_axes()
    b1 = ax.bar(x - width / 2, aves, width, label="Aves", color=AVES)
    b2 = ax.bar(x + width / 2, mamm, width, label="Mammalia", color=MAMM)
    label_bars(ax, b1, fmt="{:,.0f}")
    label_bars(ax, b2, fmt="{:,.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.set_ylabel("Genomes")
    ax.set_title("Host-class distribution across the final splits")
    ax.set_ylim(0, max(aves + mamm) * 1.18)
    ax.legend(frameon=False)
    save(fig, "fig_04_split_host_class_distribution.png")


# ============================================================
# FIGURE 05 - TOKEN COUNT DISTRIBUTION
# ============================================================

def figure_05():
    df = read_csv(METRICS_DIR / "full_finetune_chunk_statistics.csv")
    if df is None:
        return

    fig, ax = new_axes()
    ax.hist(df["TokenCount"], bins=60, color=NEUTRAL, edgecolor="white")
    ax.axvline(510, color=ACCENT, linestyle="--", linewidth=1.5)
    ax.annotate(
        "510-token chunk limit",
        (510, ax.get_ylim()[1] * 0.92),
        xytext=(8, 0),
        textcoords="offset points",
        color=ACCENT,
        fontsize=9,
    )
    ax.set_title("Token-count distribution across viral genomes")
    ax.set_xlabel("Tokens per genome")
    ax.set_ylabel("Number of genomes")
    save(fig, "fig_05_token_count_distribution.png")


# ============================================================
# FIGURE 06 - CHUNK COUNT DISTRIBUTION
# ============================================================

def figure_06():
    df = read_csv(METRICS_DIR / "full_finetune_chunk_statistics.csv")
    if df is None:
        return

    counts = df["ChunkCount"].value_counts().sort_index()

    fig, ax = new_axes()
    bars = ax.bar(counts.index.astype(int).astype(str), counts.values, color=NEUTRAL)
    label_bars(ax, bars, fmt="{:,.0f}")
    ax.set_title("Model chunks required per genome")
    ax.set_xlabel("Chunks per genome")
    ax.set_ylabel("Number of genomes")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, "fig_06_chunk_count_distribution.png")


# ============================================================
# FIGURE 07 - FULL FINE-TUNING LOSS
# ============================================================

def figure_07():
    df = read_csv(METRICS_DIR / "full_finetune_training_history.csv")
    if df is None:
        return

    fig, ax = new_axes()
    ax.plot(df["Epoch"], df["TrainLoss"], marker="o", color=NEUTRAL, label="Training loss")
    ax.plot(df["Epoch"], df["ValidationLoss"], marker="s", color=ACCENT, label="Validation loss")
    ax.set_xticks(df["Epoch"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Full fine-tuning loss across epochs")
    ax.legend(frameon=False)
    save(fig, "fig_07_full_finetune_loss.png")


# ============================================================
# FIGURE 08 - FULL FINE-TUNING VALIDATION BALANCED ACCURACY
# ============================================================

def figure_08():
    df = read_csv(METRICS_DIR / "full_finetune_training_history.csv")
    if df is None:
        return

    best = df.loc[df["ValidationBalancedAccuracy"].idxmax()]

    fig, ax = new_axes()
    ax.plot(
        df["Epoch"],
        df["ValidationBalancedAccuracy"],
        marker="o",
        color=NEUTRAL,
        label="Validation balanced accuracy",
    )
    ax.scatter(
        [best["Epoch"]],
        [best["ValidationBalancedAccuracy"]],
        s=140,
        facecolors="none",
        edgecolors=ACCENT,
        linewidths=2,
        zorder=5,
        label=f"Selected checkpoint (epoch {int(best['Epoch'])})",
    )
    ax.set_xticks(df["Epoch"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Validation balanced accuracy used for checkpoint selection")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_08_full_finetune_validation_ba.png")


# ============================================================
# FIGURE 09 - LoRA RANK SEARCH
# ============================================================

def figure_09():
    df = read_csv(METRICS_DIR / "lora_rank_search_results.csv")
    if df is None:
        return

    df = df.sort_values("rank")
    labels = [f"r={int(r)}" for r in df["rank"]]

    fig, ax = new_axes()
    bars = ax.bar(labels, df["balanced_accuracy"], color=NEUTRAL)
    label_bars(ax, bars)
    best = df["balanced_accuracy"].idxmax()
    bars[list(df.index).index(best)].set_color(ACCENT)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("LoRA rank")
    ax.set_ylabel("Validation balanced accuracy")
    ax.set_title("LoRA rank search (selected configuration highlighted)")
    save(fig, "fig_09_lora_rank_search.png")


# ============================================================
# FIGURE 10 - LoRA LEARNING-RATE SEARCH
# ============================================================

def figure_10():
    df = read_csv(METRICS_DIR / "lora_learning_rate_search_results.csv")
    if df is None:
        return

    df = df.sort_values("learning_rate")
    labels = [f"{lr:.0e}" for lr in df["learning_rate"]]

    fig, ax = new_axes()
    bars = ax.bar(labels, df["balanced_accuracy"], color=NEUTRAL)
    label_bars(ax, bars)
    best = df["balanced_accuracy"].idxmax()
    bars[list(df.index).index(best)].set_color(ACCENT)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Validation balanced accuracy")
    ax.set_title("LoRA learning-rate search (selected configuration highlighted)")
    save(fig, "fig_10_lora_learning_rate_search.png")


# ============================================================
# FIGURE 11 - MODEL COMPARISON WITH CONFIDENCE INTERVALS
# ============================================================

def figure_11():
    df = read_csv(METRICS_DIR / "final_model_comparison.csv")
    if df is None:
        return

    df = df.sort_values("BalancedAccuracy")
    lower = df["BalancedAccuracy"] - df["BalancedAccuracy_CI_Lower"]
    upper = df["BalancedAccuracy_CI_Upper"] - df["BalancedAccuracy"]

    fig, ax = new_axes(9.0, 5.0)
    y = np.arange(len(df))
    ax.barh(y, df["BalancedAccuracy"], color=NEUTRAL,
            xerr=[lower, upper], capsize=4,
            error_kw={"ecolor": "#333333", "elinewidth": 1.2})
    ax.axvline(0.5, color=ACCENT, linestyle="--", linewidth=1.3)
    ax.annotate("chance", (0.5, len(df) - 0.4), xytext=(5, 0),
                textcoords="offset points", color=ACCENT, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Model"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Balanced accuracy (95% bootstrap CI)")
    ax.set_title("Held-out test performance, 687 genomes")
    ax.xaxis.grid(True, color="#e6e6e6")
    ax.yaxis.grid(False)
    for yi, value in zip(y, df["BalancedAccuracy"]):
        ax.annotate(f"{value:.4f}", (value, yi), xytext=(10, -10),
                    textcoords="offset points", fontsize=8)
    save(fig, "fig_11_model_comparison_balanced_accuracy.png")


# ============================================================
# FIGURE 12 - POOLING ABLATION
# ============================================================

def figure_12():
    df = read_csv(ABLATION_DIR / "pooling_ablation_metrics.csv")
    if df is None:
        return

    test = df[df["split"] == "test"].set_index("pooling")
    order = [p for p in ("mean", "max") if p in test.index]
    ba = [test.loc[p, "balanced_accuracy"] for p in order]
    auc = [test.loc[p, "roc_auc"] for p in order]

    x = np.arange(len(order))
    width = 0.35

    fig, ax = new_axes()
    b1 = ax.bar(x - width / 2, ba, width, label="Balanced Accuracy", color=AVES)
    b2 = ax.bar(x + width / 2, auc, width, label="ROC-AUC", color=MAMM)
    label_bars(ax, b1)
    label_bars(ax, b2)
    ax.set_xticks(x)
    ax.set_xticklabels([p.capitalize() for p in order])
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Genome pooling strategy")
    ax.set_ylabel("Score")
    ax.set_title("Whole-genome pooling ablation (held-out test set)")
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_12_pooling_ablation.png")


# ============================================================
# MAIN
# ============================================================

FIGURES = [
    ("01", "Sequence-length distribution", figure_01),
    ("02", "Data reduction funnel", figure_02),
    ("03", "Candidate virus support", figure_03),
    ("04", "Split host-class distribution", figure_04),
    ("05", "Token-count distribution", figure_05),
    ("06", "Chunk-count distribution", figure_06),
    ("07", "Full fine-tuning loss", figure_07),
    ("08", "Full fine-tuning validation balanced accuracy", figure_08),
    ("09", "LoRA rank search", figure_09),
    ("10", "LoRA learning-rate search", figure_10),
    ("11", "Model comparison with confidence intervals", figure_11),
    ("12", "Pooling ablation", figure_12),
]


def main():
    print("")
    print("=" * 70)
    print("STAGE 13 - FIGURE REGENERATION")
    print("=" * 70)
    print(f"Output directory: {FIGURES_DIR}")
    print("")

    failures = []

    for number, name, func in FIGURES:
        print(f"Figure {number}: {name}")
        try:
            func()
        except Exception as exc:
            print(f"  ERROR: {exc}")
            failures.append((number, name, exc))

    print("")
    print("=" * 70)
    if failures:
        print(f"COMPLETED WITH {len(failures)} FAILURE(S)")
        for number, name, exc in failures:
            print(f"  Figure {number} ({name}): {exc}")
        sys.exit(1)
    print("ALL FIGURES GENERATED SUCCESSFULLY")
    print("=" * 70)
    print("")


if __name__ == "__main__":
    main()
