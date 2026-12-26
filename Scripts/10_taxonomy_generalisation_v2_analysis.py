#!/usr/bin/env python3

"""
COMP702 Stage 10 - Enhanced Analysis of Leave-One-Virus-Out Generalisation

This script DOES NOT retrain any models.

It reads the existing Stage 10 leave-one-virus-out predictions and produces:
    1. Pooled sequence-level metrics
    2. Per-virus metrics
    3. Virus-level mean +/- SD
    4. Virus-level bootstrap 95% CIs
    5. Host-class recall
    6. Pooled confusion matrices
    7. Balanced-accuracy plots
    8. A detailed text report

IMPORTANT:
    - Uses only the existing Stage 10 development predictions.
    - The official Stage 09 test set is NOT used.
    - No model is selected or removed based on test performance.
"""

from pathlib import Path
import logging
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

RESULTS_DIR = PROJECT_ROOT / "Results" / "Generalisation"
LOG_DIR = PROJECT_ROOT / "Logs"

FOLD_METRICS_FILE = RESULTS_DIR / "leave_one_virus_out_fold_metrics.csv"
PREDICTIONS_FILE = RESULTS_DIR / "leave_one_virus_out_predictions.csv"

OUTPUT_POOLED = RESULTS_DIR / "stage10_v2_pooled_metrics.csv"
OUTPUT_VIRUS_SUMMARY = RESULTS_DIR / "stage10_v2_virus_level_summary.csv"
OUTPUT_BOOTSTRAP = RESULTS_DIR / "stage10_v2_bootstrap_ci.csv"
OUTPUT_HOST_RECALL = RESULTS_DIR / "stage10_v2_host_recall.csv"
OUTPUT_DETAIL = RESULTS_DIR / "stage10_v2_per_virus_detail.csv"

OUTPUT_BA_PLOT = RESULTS_DIR / "stage10_v2_per_virus_balanced_accuracy.png"
OUTPUT_CI_PLOT = RESULTS_DIR / "stage10_v2_balanced_accuracy_ci.png"
OUTPUT_CM_PLOT = RESULTS_DIR / "stage10_v2_pooled_confusion_matrices.png"

OUTPUT_REPORT = RESULTS_DIR / "stage10_v2_report.txt"

RANDOM_STATE = 42
N_BOOTSTRAP = 2000

HOST_LABELS = {
    0: "aves",
    1: "mammalia",
}


# ============================================================
# LOGGING
# ============================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "10_taxonomy_generalisation_v2_analysis.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ============================================================
# HELPERS
# ============================================================

def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan


def get_model_column(df):
    candidates = [
        "Model",
        "model",
        "ModelName",
        "model_name",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not identify model column. "
        f"Available columns: {list(df.columns)}"
    )


def get_virus_column(df):
    candidates = [
        "HeldOutVirus",
        "held_out_virus",
        "VirusNCBITaxID",
        "VirusTaxID",
        "virus",
        "Virus",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not identify held-out virus column. "
        f"Available columns: {list(df.columns)}"
    )


def get_true_column(df):
    candidates = [
        "TrueLabel",
        "true_label",
        "y_true",
        "Actual",
        "actual",
        "True",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not identify true-label column. "
        f"Available columns: {list(df.columns)}"
    )


def get_pred_column(df):
    candidates = [
        "PredictedLabel",
        "predicted_label",
        "y_pred",
        "Prediction",
        "prediction",
        "Predicted",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not identify prediction column. "
        f"Available columns: {list(df.columns)}"
    )


def get_accession_column(df):
    candidates = [
        "NCBIAccession",
        "Accession",
        "accession",
        "SequenceID",
        "sequence_id",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        "Could not identify accession column. "
        f"Available columns: {list(df.columns)}"
    )


def get_probability_column(df):
    candidates = [
        "Probability",
        "probability",
        "PredictedProbability",
        "predicted_probability",
        "Score",
        "score",
        "DecisionScore",
        "PositiveScore",
        "decision_score",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def calculate_metrics(y_true, y_pred, y_score=None):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    result = {
        "N": len(y_true),
        "AvesN": int(np.sum(y_true == 0)),
        "MammaliaN": int(np.sum(y_true == 1)),
        "Accuracy": accuracy_score(y_true, y_pred),
        "BalancedAccuracy": balanced_accuracy_score(y_true, y_pred),
        "MacroPrecision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "MacroRecall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "MacroF1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "AvesRecall": recall_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0,
        ),
        "MammaliaRecall": recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
    }

    if y_score is not None:
        try:
            if len(np.unique(y_true)) == 2:
                result["ROC_AUC"] = roc_auc_score(
                    y_true,
                    y_score,
                )
            else:
                result["ROC_AUC"] = np.nan
        except Exception:
            result["ROC_AUC"] = np.nan
    else:
        result["ROC_AUC"] = np.nan

    return result


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    logger.info("=" * 80)
    logger.info("COMP702 STAGE 10 V2 ANALYSIS")
    logger.info("=" * 80)

    logger.info("Loading existing Stage 10 results.")

    if not FOLD_METRICS_FILE.exists():
        raise FileNotFoundError(
            f"Missing Stage 10 fold metrics file:\n{FOLD_METRICS_FILE}"
        )

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Missing Stage 10 predictions file:\n{PREDICTIONS_FILE}"
        )

    fold_df = pd.read_csv(FOLD_METRICS_FILE)
    pred_df = pd.read_csv(PREDICTIONS_FILE)

    logger.info(
        "Fold metrics shape: %s",
        fold_df.shape,
    )

    logger.info(
        "Prediction table shape: %s",
        pred_df.shape,
    )

    return fold_df, pred_df


# ============================================================
# STANDARDISE PREDICTIONS
# ============================================================

def standardise_predictions(pred_df):
    model_col = get_model_column(pred_df)
    virus_col = get_virus_column(pred_df)
    true_col = get_true_column(pred_df)
    pred_col = get_pred_column(pred_df)
    accession_col = get_accession_column(pred_df)
    probability_col = get_probability_column(pred_df)

    df = pred_df.copy()

    df = df.rename(
        columns={
            model_col: "Model",
            virus_col: "HeldOutVirus",
            true_col: "TrueLabel",
            pred_col: "PredictedLabel",
            accession_col: "Accession",
        }
    )

    if probability_col is not None:
        df = df.rename(
            columns={
                probability_col: "Score"
            }
        )
    else:
        df["Score"] = np.nan

    df["Model"] = df["Model"].astype(str)
    df["HeldOutVirus"] = df["HeldOutVirus"].astype(str)
    df["TrueLabel"] = pd.to_numeric(
        df["TrueLabel"],
        errors="coerce",
    )
    df["PredictedLabel"] = pd.to_numeric(
        df["PredictedLabel"],
        errors="coerce",
    )

    df["Score"] = pd.to_numeric(
        df["Score"],
        errors="coerce",
    )

    df["Accession"] = df["Accession"].astype(str)

    if df["TrueLabel"].isna().any():
        raise ValueError("Missing true labels found.")

    if df["PredictedLabel"].isna().any():
        raise ValueError("Missing predicted labels found.")

    df["TrueLabel"] = df["TrueLabel"].astype(int)
    df["PredictedLabel"] = df["PredictedLabel"].astype(int)

    return df


# ============================================================
# INTEGRITY CHECKS
# ============================================================

def integrity_checks(df):
    logger.info("")
    logger.info("=" * 80)
    logger.info("INTEGRITY CHECKS")
    logger.info("=" * 80)

    expected_models = {
        "MajorityBaseline",
        "LogisticRegression",
        "LinearSVM",
        "RandomForest",
    }

    models = set(df["Model"].unique())

    logger.info(
        "Models found: %s",
        sorted(models),
    )

    missing_models = expected_models - models

    if missing_models:
        raise ValueError(
            f"Missing expected Stage 10 models: {missing_models}"
        )

    viruses = sorted(df["HeldOutVirus"].unique())

    logger.info(
        "Held-out virus taxa: %d",
        len(viruses),
    )

    logger.info(
        "Virus taxa: %s",
        viruses,
    )

    if len(viruses) < 2:
        warnings.warn(
            f"Expected 9 development virus taxa, found {len(viruses)}."
        )

    duplicate_count = df.duplicated(
        subset=[
            "Model",
            "HeldOutVirus",
            "Accession",
        ]
    ).sum()

    logger.info(
        "Duplicate model-virus-accession rows: %d",
        duplicate_count,
    )

    if duplicate_count > 0:
        raise ValueError(
            "Duplicate prediction rows detected."
        )

    # Every accession should belong to exactly one held-out virus.
    accession_virus_counts = (
        df.groupby("Accession")["HeldOutVirus"]
        .nunique()
    )

    bad_accessions = (
        accession_virus_counts[
            accession_virus_counts > 1
        ]
    )

    if len(bad_accessions) > 0:
        raise ValueError(
            "Some accessions appear in multiple held-out virus folds."
        )

    logger.info(
        "Accession-to-held-out-virus integrity: PASS"
    )

    # True labels must be identical across models.
    true_check = (
        df.groupby("Accession")["TrueLabel"]
        .nunique()
    )

    if (true_check > 1).any():
        raise ValueError(
            "True labels disagree across model predictions."
        )

    logger.info(
        "True-label agreement across models: PASS"
    )

    # Each held-out virus should contain both classes where possible.
    for virus in viruses:
        subset = df[df["HeldOutVirus"] == virus]

        labels = set(subset["TrueLabel"].unique())

        logger.info(
            "Virus %s: labels=%s, N=%d",
            virus,
            sorted(labels),
            len(subset),
        )

    logger.info("Integrity checks completed.")


# ============================================================
# POOLED METRICS
# ============================================================

def pooled_metrics(df):
    logger.info("")
    logger.info("=" * 80)
    logger.info("POOLED SEQUENCE-LEVEL METRICS")
    logger.info("=" * 80)

    rows = []

    for model in sorted(df["Model"].unique()):
        subset = df[df["Model"] == model].copy()

        score = subset["Score"].to_numpy()

        if np.all(np.isnan(score)):
            score = None

        metrics = calculate_metrics(
            subset["TrueLabel"].to_numpy(),
            subset["PredictedLabel"].to_numpy(),
            score,
        )

        metrics["Model"] = model

        rows.append(metrics)

        logger.info(
            "%s | N=%d | BA=%.4f | F1=%.4f | AUC=%s",
            model,
            metrics["N"],
            metrics["BalancedAccuracy"],
            metrics["MacroF1"],
            (
                f"{metrics['ROC_AUC']:.4f}"
                if not np.isnan(metrics["ROC_AUC"])
                else "NA"
            ),
        )

    result = pd.DataFrame(rows)

    columns = [
        "Model",
        "N",
        "AvesN",
        "MammaliaN",
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AvesRecall",
        "MammaliaRecall",
        "ROC_AUC",
    ]

    return result[columns]


# ============================================================
# PER-VIRUS METRICS
# ============================================================

def per_virus_metrics(df):
    logger.info("")
    logger.info("=" * 80)
    logger.info("PER-VIRUS METRICS")
    logger.info("=" * 80)

    rows = []

    for model in sorted(df["Model"].unique()):

        model_df = df[df["Model"] == model]

        for virus in sorted(model_df["HeldOutVirus"].unique()):

            subset = model_df[
                model_df["HeldOutVirus"] == virus
            ]

            score = subset["Score"].to_numpy()

            if np.all(np.isnan(score)):
                score = None

            metrics = calculate_metrics(
                subset["TrueLabel"].to_numpy(),
                subset["PredictedLabel"].to_numpy(),
                score,
            )

            metrics["Model"] = model
            metrics["HeldOutVirus"] = virus

            rows.append(metrics)

    result = pd.DataFrame(rows)

    return result


# ============================================================
# VIRUS-LEVEL SUMMARY
# ============================================================

def virus_level_summary(detail_df):
    logger.info("")
    logger.info("=" * 80)
    logger.info("VIRUS-LEVEL SUMMARY")
    logger.info("=" * 80)

    metric_columns = [
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AvesRecall",
        "MammaliaRecall",
        "ROC_AUC",
    ]

    rows = []

    for model in sorted(detail_df["Model"].unique()):

        subset = detail_df[
            detail_df["Model"] == model
        ]

        row = {
            "Model": model,
            "NumberOfVirusFolds": len(subset),
        }

        for metric in metric_columns:
            values = pd.to_numeric(
                subset[metric],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                row[f"{metric}_Mean"] = np.nan
                row[f"{metric}_SD"] = np.nan
            else:
                row[f"{metric}_Mean"] = values.mean()
                row[f"{metric}_SD"] = (
                    values.std(ddof=1)
                    if len(values) > 1
                    else 0.0
                )

        rows.append(row)

        logger.info(
            "%s | BA mean=%.4f | BA SD=%.4f",
            model,
            row["BalancedAccuracy_Mean"],
            row["BalancedAccuracy_SD"],
        )

    return pd.DataFrame(rows)


# ============================================================
# VIRUS-LEVEL BOOTSTRAP
# ============================================================

def bootstrap_virus_level(detail_df):
    logger.info("")
    logger.info("=" * 80)
    logger.info(
        "VIRUS-LEVEL BOOTSTRAP CONFIDENCE INTERVALS"
    )
    logger.info("=" * 80)

    rng = np.random.default_rng(RANDOM_STATE)

    metrics = [
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "AvesRecall",
        "MammaliaRecall",
        "ROC_AUC",
    ]

    rows = []

    for model in sorted(detail_df["Model"].unique()):

        model_df = detail_df[
            detail_df["Model"] == model
        ].copy()

        for metric in metrics:

            values = pd.to_numeric(
                model_df[metric],
                errors="coerce",
            ).dropna().to_numpy()

            if len(values) == 0:
                continue

            observed = float(np.mean(values))

            bootstrap_means = []

            for _ in range(N_BOOTSTRAP):

                sample = rng.choice(
                    values,
                    size=len(values),
                    replace=True,
                )

                bootstrap_means.append(
                    np.mean(sample)
                )

            bootstrap_means = np.asarray(
                bootstrap_means
            )

            lower = np.percentile(
                bootstrap_means,
                2.5,
            )

            upper = np.percentile(
                bootstrap_means,
                97.5,
            )

            rows.append(
                {
                    "Model": model,
                    "Metric": metric,
                    "VirusFolds": len(values),
                    "Mean": observed,
                    "CI95_Lower": lower,
                    "CI95_Upper": upper,
                    "BootstrapReplicates": N_BOOTSTRAP,
                }
            )

    result = pd.DataFrame(rows)

    return result


# ============================================================
# HOST-CLASS RECALL
# ============================================================

def host_class_recall(df):
    logger.info("")
    logger.info("=" * 80)
    logger.info("HOST-CLASS RECALL")
    logger.info("=" * 80)

    rows = []

    for model in sorted(df["Model"].unique()):

        subset = df[df["Model"] == model]

        y_true = subset["TrueLabel"].to_numpy()
        y_pred = subset["PredictedLabel"].to_numpy()

        recalls = recall_score(
            y_true,
            y_pred,
            labels=[0, 1],
            average=None,
            zero_division=0,
        )

        rows.append(
            {
                "Model": model,
                "AvesRecall": recalls[0],
                "MammaliaRecall": recalls[1],
            }
        )

        logger.info(
            "%s | Aves recall=%.4f | Mammalia recall=%.4f",
            model,
            recalls[0],
            recalls[1],
        )

    return pd.DataFrame(rows)


# ============================================================
# PLOTS
# ============================================================

def make_per_virus_ba_plot(detail_df):

    plot_df = detail_df.copy()

    models = sorted(plot_df["Model"].unique())
    viruses = sorted(plot_df["HeldOutVirus"].unique())

    fig_width = max(12, len(viruses) * 1.4)

    plt.figure(figsize=(fig_width, 7))

    x = np.arange(len(viruses))

    width = 0.8 / len(models)

    for i, model in enumerate(models):

        values = []

        for virus in viruses:

            subset = plot_df[
                (plot_df["Model"] == model)
                & (plot_df["HeldOutVirus"] == virus)
            ]

            if len(subset) == 0:
                values.append(np.nan)
            else:
                values.append(
                    subset["BalancedAccuracy"].iloc[0]
                )

        offset = (
            i - (len(models) - 1) / 2
        ) * width

        plt.bar(
            x + offset,
            values,
            width,
            label=model,
        )

    plt.axhline(
        0.5,
        linestyle="--",
        linewidth=1,
    )

    plt.xticks(
        x,
        viruses,
        rotation=45,
        ha="right",
    )

    plt.ylabel("Balanced Accuracy")
    plt.xlabel("Held-out virus taxon")
    plt.title(
        "Stage 10 Leave-One-Virus-Out Generalisation"
    )

    plt.ylim(0, 1.05)

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_BA_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Saved: %s",
        OUTPUT_BA_PLOT,
    )


def make_ci_plot(bootstrap_df):

    subset = bootstrap_df[
        bootstrap_df["Metric"] == "BalancedAccuracy"
    ].copy()

    if subset.empty:
        logger.warning(
            "No BalancedAccuracy bootstrap results available."
        )
        return

    models = subset["Model"].tolist()
    means = subset["Mean"].to_numpy()
    lower = subset["CI95_Lower"].to_numpy()
    upper = subset["CI95_Upper"].to_numpy()

    errors = np.vstack(
        [
            means - lower,
            upper - means,
        ]
    )

    plt.figure(
        figsize=(11, 6)
    )

    x = np.arange(len(models))

    plt.errorbar(
        x,
        means,
        yerr=errors,
        fmt="o",
        capsize=5,
    )

    plt.axhline(
        0.5,
        linestyle="--",
        linewidth=1,
    )

    plt.xticks(
        x,
        models,
        rotation=35,
        ha="right",
    )

    plt.ylabel(
        "Mean Balanced Accuracy"
    )

    plt.xlabel("Model")

    plt.title(
        "Stage 10 Virus-Level Balanced Accuracy with 95% Bootstrap CI"
    )

    plt.ylim(0, 1.05)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_CI_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Saved: %s",
        OUTPUT_CI_PLOT,
    )


def make_confusion_matrices(df):

    models = sorted(df["Model"].unique())

    n_models = len(models)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 9),
    )

    axes = np.asarray(axes).ravel()

    for ax, model in zip(
        axes,
        models,
    ):

        subset = df[
            df["Model"] == model
        ]

        cm = confusion_matrix(
            subset["TrueLabel"],
            subset["PredictedLabel"],
            labels=[0, 1],
        )

        ax.imshow(cm)

        ax.set_title(model)

        ax.set_xlabel(
            "Predicted"
        )

        ax.set_ylabel(
            "True"
        )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["Aves", "Mammalia"]
        )

        ax.set_yticklabels(
            ["Aves", "Mammalia"]
        )

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                )

    for i in range(n_models, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        "Stage 10 Pooled Confusion Matrices",
        fontsize=14,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_CM_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Saved: %s",
        OUTPUT_CM_PLOT,
    )


# ============================================================
# REPORT
# ============================================================

def generate_report(
    pooled_df,
    summary_df,
    bootstrap_df,
    host_df,
    detail_df,
):

    logger.info("")
    logger.info("=" * 80)
    logger.info("GENERATING REPORT")
    logger.info("=" * 80)

    lines = []

    lines.append(
        "COMP702 STAGE 10 - LEAVE-ONE-VIRUS-OUT GENERALISATION"
    )

    lines.append("=" * 80)

    lines.append("")

    lines.append(
        "Purpose:"
    )

    lines.append(
        "Assess whether frozen genomic representations "
        "generalise to virus taxa that were completely "
        "unseen during classifier training."
    )

    lines.append("")

    lines.append(
        "Evaluation boundary:"
    )

    lines.append(
        "Only the Stage 10 development data were used "
        "(Stage 09 training + validation data)."
    )

    lines.append(
        "The official Stage 09 test set was completely excluded."
    )

    lines.append("")

    lines.append(
        f"Number of held-out virus folds: "
        f"{detail_df['HeldOutVirus'].nunique()}"
    )

    lines.append("")

    lines.append(
        "Pooled sequence-level results:"
    )

    lines.append("")

    for _, row in pooled_df.iterrows():

        auc_text = (
            f"{row['ROC_AUC']:.4f}"
            if not pd.isna(row["ROC_AUC"])
            else "NA"
        )

        lines.append(
            f"{row['Model']}: "
            f"N={int(row['N'])}, "
            f"Accuracy={row['Accuracy']:.4f}, "
            f"Balanced Accuracy={row['BalancedAccuracy']:.4f}, "
            f"Macro F1={row['MacroF1']:.4f}, "
            f"AUC={auc_text}"
        )

    lines.append("")

    lines.append(
        "Primary virus-level mean +/- SD:"
    )

    lines.append("")

    for _, row in summary_df.iterrows():

        lines.append(
            f"{row['Model']}: "
            f"BA={row['BalancedAccuracy_Mean']:.4f} "
            f"+/- {row['BalancedAccuracy_SD']:.4f}"
        )

    lines.append("")

    lines.append(
        "Virus-level bootstrap 95% confidence intervals:"
    )

    lines.append("")

    ba_ci = bootstrap_df[
        bootstrap_df["Metric"] == "BalancedAccuracy"
    ]

    for _, row in ba_ci.iterrows():

        lines.append(
            f"{row['Model']}: "
            f"{row['Mean']:.4f} "
            f"({row['CI95_Lower']:.4f}, "
            f"{row['CI95_Upper']:.4f})"
        )

    lines.append("")

    lines.append(
        "Pooled host-class recall:"
    )

    lines.append("")

    for _, row in host_df.iterrows():

        lines.append(
            f"{row['Model']}: "
            f"Aves={row['AvesRecall']:.4f}, "
            f"Mammalia={row['MammaliaRecall']:.4f}"
        )

    lines.append("")

    lines.append(
        "Interpretation notes:"
    )

    lines.append(
        "- The evaluation measures transfer to completely "
        "unseen virus taxa."
    )

    lines.append(
        "- Virus-level uncertainty is reported because the "
        "held-out virus taxon is the generalisation unit."
    )

    lines.append(
        "- Only descriptive comparisons are made; no model "
        "is removed based on Stage 10 performance."
    )

    lines.append(
        "- With only a small number of virus folds, bootstrap "
        "intervals should be interpreted cautiously."
    )

    lines.append("")

    lines.append(
        "Per-virus balanced accuracy:"
    )

    lines.append("")

    pivot = detail_df.pivot(
        index="HeldOutVirus",
        columns="Model",
        values="BalancedAccuracy",
    )

    lines.append(
        pivot.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    lines.append("")

    lines.append(
        "Generated by Scripts/10_taxonomy_generalisation_v2_analysis.py"
    )

    OUTPUT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    logger.info(
        "Saved: %s",
        OUTPUT_REPORT,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    fold_df, pred_df = load_data()

    pred_df = standardise_predictions(
        pred_df
    )

    integrity_checks(
        pred_df
    )

    pooled_df = pooled_metrics(
        pred_df
    )

    detail_df = per_virus_metrics(
        pred_df
    )

    summary_df = virus_level_summary(
        detail_df
    )

    bootstrap_df = bootstrap_virus_level(
        detail_df
    )

    host_df = host_class_recall(
        pred_df
    )

    pooled_df.to_csv(
        OUTPUT_POOLED,
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_VIRUS_SUMMARY,
        index=False,
    )

    bootstrap_df.to_csv(
        OUTPUT_BOOTSTRAP,
        index=False,
    )

    host_df.to_csv(
        OUTPUT_HOST_RECALL,
        index=False,
    )

    detail_df.to_csv(
        OUTPUT_DETAIL,
        index=False,
    )

    logger.info(
        "Saved pooled metrics: %s",
        OUTPUT_POOLED,
    )

    logger.info(
        "Saved virus summary: %s",
        OUTPUT_VIRUS_SUMMARY,
    )

    logger.info(
        "Saved bootstrap CI: %s",
        OUTPUT_BOOTSTRAP,
    )

    logger.info(
        "Saved host recall: %s",
        OUTPUT_HOST_RECALL,
    )

    logger.info(
        "Saved per-virus detail: %s",
        OUTPUT_DETAIL,
    )

    make_per_virus_ba_plot(
        detail_df
    )

    make_ci_plot(
        bootstrap_df
    )

    make_confusion_matrices(
        pred_df
    )

    generate_report(
        pooled_df,
        summary_df,
        bootstrap_df,
        host_df,
        detail_df,
    )

    logger.info("")
    logger.info("=" * 80)
    logger.info("STAGE 10 V2 ANALYSIS COMPLETE")
    logger.info("=" * 80)

    logger.info(
        "No models were retrained."
    )

    logger.info(
        "Official Stage 09 test set was not used."
    )


if __name__ == "__main__":
    main()
