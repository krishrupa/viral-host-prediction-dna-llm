#!/usr/bin/env python3
"""
Stage 09 - Final Model Evaluation and Statistical Comparison

Evaluates the held-out TEST predictions from:

1. Majority baseline
2. Logistic Regression
3. Linear SVM
4. Random Forest
5. Full Fine-Tuning
6. LoRA Fine-Tuning

No model training is performed.

Important:
Different training scripts may store labels differently:
    - aves / mammalia
    - 0 / 1

This script therefore uses the biological HostClass/TrueClass
columns where available and harmonises all models to:

    aves
    mammalia

Outputs
-------
Results/Metrics/final_model_comparison.csv
Results/Metrics/final_model_comparison_bootstrap.csv
Results/Metrics/mcnemar_pairwise.csv
Results/Metrics/final_evaluation_report.txt

Results/Confusion_Matrices/final_<model>_confusion_matrix.csv
Results/Confusion_Matrices/final_<model>_confusion_matrix.png

Results/ROC/final_models_roc_curve.png

Logs/09_evaluate.log
"""

from pathlib import Path
import logging
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)


# ============================================================
# Configuration
# ============================================================

SEED = 42
N_BOOTSTRAP = 2000
CI_LEVEL = 0.95

ROOT = Path(__file__).resolve().parents[1]

PREDICTION_FILES = {
    "MajorityBaseline":
        ROOT / "Predictions" / "Baseline" /
        "MajorityBaseline_test_predictions.csv",

    "LogisticRegression":
        ROOT / "Predictions" / "Baseline" /
        "LogisticRegression_test_predictions.csv",

    "LinearSVM":
        ROOT / "Predictions" / "Baseline" /
        "LinearSVM_test_predictions.csv",

    "RandomForest":
        ROOT / "Predictions" / "Baseline" /
        "RandomForest_test_predictions.csv",

    "FullFineTuning":
        ROOT / "Predictions" / "Full_FT" /
        "full_finetune_test_predictions.csv",

    "LoRA":
        ROOT / "Predictions" / "LoRA" /
        "lora_test_predictions.csv",
}


# ============================================================
# Output directories
# ============================================================

METRICS_DIR = ROOT / "Results" / "Metrics"
CM_DIR = ROOT / "Results" / "Confusion_Matrices"
ROC_DIR = ROOT / "Results" / "ROC"
LOG_DIR = ROOT / "Logs"

for directory in [
    METRICS_DIR,
    CM_DIR,
    ROC_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

LOG_FILE = LOG_DIR / "09_evaluate.log"


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            mode="w",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
)


# ============================================================
# Label utilities
# ============================================================

def clean_class_label(value):
    """
    Convert biological class labels into canonical form.

    Expected final labels:
        aves
        mammalia
    """

    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    # Handle common spelling/capitalisation variants.
    if text in {
        "aves",
        "ave",
        "avian",
        "bird",
        "birds",
    }:
        return "aves"

    if text in {
        "mammalia",
        "mammal",
        "mammals",
    }:
        return "mammalia"

    return text


def normalise_numeric_label(value):
    """
    Convert numeric-looking labels to canonical strings.

    Examples:
        0 -> '0'
        0.0 -> '0'
        1 -> '1'
        1.0 -> '1'
    """

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.endswith(".0"):
        try:
            number = float(text)

            if number.is_integer():
                return str(int(number))

        except Exception:
            pass

    return text


# ============================================================
# Column utilities
# ============================================================

def find_column(
    df,
    candidates,
    required=False,
):
    """
    Find a dataframe column using case-insensitive
    exact or partial matching.
    """

    columns = list(df.columns)

    lower_map = {
        str(column).strip().lower(): column
        for column in columns
    }

    # Exact match first.
    for candidate in candidates:

        candidate_lower = (
            str(candidate).strip().lower()
        )

        if candidate_lower in lower_map:
            return lower_map[candidate_lower]

    # Partial match second.
    for candidate in candidates:

        candidate_lower = (
            str(candidate).strip().lower()
        )

        for column in columns:

            column_lower = (
                str(column).strip().lower()
            )

            if candidate_lower in column_lower:
                return column

    if required:

        raise ValueError(
            "\nRequired column not found.\n"
            f"Candidates: {candidates}\n"
            f"Available columns: {columns}\n"
        )

    return None


# ============================================================
# Probability column
# ============================================================

def find_probability_column(df):
    """
    Find the probability column.

    The existing scripts use different names, including:
        ProbabilityAves
        ProbabilityMammalia
        Probability
        PositiveProbability
    """

    candidates = [
        "ProbabilityMammalia",
        "ProbabilityAves",
        "PositiveProbability",
        "positive_probability",
        "Probability",
        "probability",
        "ProbPositive",
        "prob_positive",
        "Probability_1",
        "Prob_1",
        "P(1)",
        "Score",
        "score",
        "Confidence",
        "confidence",
    ]

    column = find_column(
        df,
        candidates,
        required=False,
    )

    if column is not None:
        return column

    possible = []

    for column in df.columns:

        name = str(column).lower()

        if (
            "probability" in name
            or "prob_" in name
            or "prob" in name
            or "score" in name
            or "confidence" in name
        ):
            possible.append(column)

    if not possible:
        return None

    # Prefer Mammalia probability because Mammalia
    # is the positive class in the canonical evaluation.
    mammalia_columns = [
        c for c in possible
        if "mammalia" in str(c).lower()
    ]

    if mammalia_columns:
        return mammalia_columns[0]

    # Otherwise prefer a positive/class-1 score.
    positive_columns = [
        c for c in possible
        if (
            "positive" in str(c).lower()
            or "class_1" in str(c).lower()
            or "class1" in str(c).lower()
            or "prob_1" in str(c).lower()
        )
    ]

    if positive_columns:
        return positive_columns[0]

    return possible[0]


# ============================================================
# Biological label extraction
# ============================================================

def get_true_class_column(df):
    """
    Prefer a biological HostClass/TrueClass column.

    This is essential because Full FT and LoRA store their
    numeric model labels in TrueLabel while also storing
    the biological class separately.
    """

    return find_column(
        df,
        [
            "TrueHostClass",
            "TrueClass",
            "HostClass",
            "host_class",
            "Host_Class",
        ],
        required=False,
    )


def get_predicted_class_column(df):
    """
    Prefer biological predicted class columns.
    """

    return find_column(
        df,
        [
            "PredictedHostClass",
            "PredictedClass",
            "predicted_class",
            "Predicted_Class",
        ],
        required=False,
    )


# ============================================================
# Numeric-label mapping
# ============================================================

def infer_numeric_mapping(
    df,
    true_numeric_column,
    biological_true_column,
):
    """
    Infer mapping between numeric model labels and biological
    HostClass using rows where both are available.

    Example:
        0 -> aves
        1 -> mammalia

    The mapping is learned only from metadata already stored
    in the prediction file, not from test performance.
    """

    mapping = {}

    if (
        true_numeric_column is None
        or biological_true_column is None
    ):
        return mapping

    numeric_values = df[
        true_numeric_column
    ].map(normalise_numeric_label)

    biological_values = df[
        biological_true_column
    ].map(clean_class_label)

    temp = pd.DataFrame({
        "numeric": numeric_values,
        "biological": biological_values,
    })

    temp = temp.dropna()

    if len(temp) == 0:
        return mapping

    for numeric_label in sorted(
        temp["numeric"].unique()
    ):

        biological_for_label = (
            temp.loc[
                temp["numeric"] == numeric_label,
                "biological",
            ]
            .dropna()
            .unique()
            .tolist()
        )

        if len(biological_for_label) == 1:

            mapping[
                numeric_label
            ] = biological_for_label[0]

        elif len(biological_for_label) > 1:

            raise RuntimeError(
                "A numeric label maps to multiple "
                "biological classes.\n"
                f"Numeric label: {numeric_label}\n"
                f"Classes: {biological_for_label}"
            )

    return mapping


# ============================================================
# Prediction loader
# ============================================================

def load_prediction_file(
    model_name,
    path,
):
    logger.info("=" * 78)

    logger.info(
        "Loading predictions: %s",
        model_name,
    )

    logger.info(
        "File: %s",
        path,
    )

    if not path.exists():

        raise FileNotFoundError(
            f"\nPrediction file not found:\n{path}\n"
        )

    df = pd.read_csv(path)

    logger.info(
        "Rows: %d",
        len(df),
    )

    logger.info(
        "Columns: %s",
        list(df.columns),
    )


    # --------------------------------------------------------
    # Accession
    # --------------------------------------------------------

    accession_column = find_column(
        df,
        [
            "Accession",
            "accession",
            "NCBIAccession",
            "SequenceID",
            "Sequence_Id",
            "ID",
        ],
        required=False,
    )


    # --------------------------------------------------------
    # True model label
    # --------------------------------------------------------

    true_label_column = find_column(
        df,
        [
            "TrueLabel",
            "true_label",
            "True Label",
            "ActualLabel",
            "Actual",
            "y_true",
            "Label",
        ],
        required=False,
    )


    # --------------------------------------------------------
    # Predicted model label
    # --------------------------------------------------------

    predicted_label_column = find_column(
        df,
        [
            "PredictedLabel",
            "predicted_label",
            "Predicted Label",
            "Prediction",
            "Predicted",
            "y_pred",
            "PredLabel",
        ],
        required=False,
    )


    # --------------------------------------------------------
    # Biological class columns
    # --------------------------------------------------------

    true_class_column = (
        get_true_class_column(df)
    )

    predicted_class_column = (
        get_predicted_class_column(df)
    )


    # --------------------------------------------------------
    # Fallback: HostClass can itself be the true class
    # --------------------------------------------------------

    if (
        true_class_column is None
        and "HostClass" in df.columns
    ):

        true_class_column = "HostClass"


    # --------------------------------------------------------
    # Need at least a true label source.
    # --------------------------------------------------------

    if (
        true_label_column is None
        and true_class_column is None
    ):

        raise ValueError(
            f"{model_name}: could not identify "
            "a true-label column."
        )


    if (
        predicted_label_column is None
        and predicted_class_column is None
    ):

        raise ValueError(
            f"{model_name}: could not identify "
            "a predicted-label column."
        )


    # --------------------------------------------------------
    # Accession
    # --------------------------------------------------------

    result = pd.DataFrame()

    if accession_column is not None:

        result["Accession"] = (
            df[accession_column]
            .astype(str)
            .str.strip()
        )

    else:

        result["Accession"] = [
            f"ROW_{i:06d}"
            for i in range(len(df))
        ]


    # --------------------------------------------------------
    # Infer numeric -> biological mapping
    # --------------------------------------------------------

    numeric_mapping = infer_numeric_mapping(
        df,
        true_label_column,
        true_class_column,
    )


    if numeric_mapping:

        logger.info(
            "%s numeric-to-biological mapping: %s",
            model_name,
            numeric_mapping,
        )


    # --------------------------------------------------------
    # True biological class
    # --------------------------------------------------------

    if true_class_column is not None:

        true_biological = (
            df[true_class_column]
            .map(clean_class_label)
        )

    else:

        true_biological = pd.Series(
            [None] * len(df),
            index=df.index,
        )


    # If biological class isn't directly available,
    # use numeric-label mapping.
    if true_label_column is not None:

        numeric_true = (
            df[true_label_column]
            .map(normalise_numeric_label)
        )

        mapped_true = (
            numeric_true.map(numeric_mapping)
        )

        true_biological = (
            true_biological
            .fillna(mapped_true)
        )


    result["TrueClass"] = (
        true_biological
        .map(clean_class_label)
    )


    # --------------------------------------------------------
    # Predicted biological class
    # --------------------------------------------------------

    if predicted_class_column is not None:

        predicted_biological = (
            df[predicted_class_column]
            .map(clean_class_label)
        )

    else:

        predicted_biological = pd.Series(
            [None] * len(df),
            index=df.index,
        )


    # If only numeric predictions are available,
    # apply the mapping learned from true labels.
    if predicted_label_column is not None:

        numeric_predicted = (
            df[predicted_label_column]
            .map(normalise_numeric_label)
        )

        mapped_predicted = (
            numeric_predicted.map(
                numeric_mapping
            )
        )

        predicted_biological = (
            predicted_biological
            .fillna(mapped_predicted)
        )


    result["PredictedClass"] = (
        predicted_biological
        .map(clean_class_label)
    )


    # --------------------------------------------------------
    # Probability
    # --------------------------------------------------------

    probability_column = (
        find_probability_column(df)
    )


    if probability_column is not None:

        result["Probability"] = pd.to_numeric(
            df[probability_column],
            errors="coerce",
        )

        logger.info(
            "%s probability column: %s",
            model_name,
            probability_column,
        )

    else:

        result["Probability"] = np.nan

        logger.warning(
            "%s: no probability column found.",
            model_name,
        )


    result["Model"] = model_name


    # --------------------------------------------------------
    # Validate biological labels
    # --------------------------------------------------------

    before = len(result)

    result = result.dropna(
        subset=[
            "TrueClass",
            "PredictedClass",
        ]
    ).reset_index(drop=True)

    removed = (
        before - len(result)
    )

    if removed > 0:

        logger.warning(
            "%s: removed %d rows with "
            "unresolved biological labels.",
            model_name,
            removed,
        )


    # --------------------------------------------------------
    # Duplicate accession check
    # --------------------------------------------------------

    duplicate_count = (
        result["Accession"]
        .duplicated()
        .sum()
    )

    if duplicate_count > 0:

        raise RuntimeError(
            f"{model_name} contains "
            f"{duplicate_count} duplicate accessions."
        )


    logger.info(
        "%s biological true classes: %s",
        model_name,
        sorted(
            result["TrueClass"]
            .unique()
            .tolist()
        ),
    )

    logger.info(
        "%s biological predicted classes: %s",
        model_name,
        sorted(
            result["PredictedClass"]
            .unique()
            .tolist()
        ),
    )

    logger.info(
        "%s usable rows: %d",
        model_name,
        len(result),
    )


    return result


# ============================================================
# Load all predictions
# ============================================================

logger.info("=" * 78)
logger.info("STAGE 09 - FINAL MODEL EVALUATION")
logger.info("=" * 78)

logger.info(
    "Seed: %d",
    SEED,
)

logger.info(
    "Bootstrap replicates: %d",
    N_BOOTSTRAP,
)


predictions = {}

for model_name, path in PREDICTION_FILES.items():

    predictions[model_name] = (
        load_prediction_file(
            model_name,
            path,
        )
    )


# ============================================================
# Establish common test set
# ============================================================

logger.info("=" * 78)
logger.info("ALIGNING COMMON HELD-OUT TEST SET")
logger.info("=" * 78)


common_accessions = None


for model_name, df in predictions.items():

    accessions = set(
        df["Accession"]
    )

    if common_accessions is None:

        common_accessions = accessions

    else:

        common_accessions = (
            common_accessions
            .intersection(accessions)
        )


if not common_accessions:

    raise RuntimeError(
        "No common accessions were found."
    )


logger.info(
    "Common accessions across all six models: %d",
    len(common_accessions),
)


aligned = {}


for model_name, df in predictions.items():

    temp = (
        df[
            df["Accession"].isin(
                common_accessions
            )
        ]
        .drop_duplicates("Accession")
        .set_index("Accession")
        .sort_index()
    )

    aligned[model_name] = temp


sizes = {
    model_name: len(df)
    for model_name, df
    in aligned.items()
}


logger.info(
    "Aligned test-set sizes: %s",
    sizes,
)


if len(
    set(sizes.values())
) != 1:

    raise RuntimeError(
        f"Unequal aligned test sizes: {sizes}"
    )


TEST_N = next(
    iter(sizes.values())
)


logger.info(
    "Final common held-out test set: %d",
    TEST_N,
)


# ============================================================
# Verify biological true labels
# ============================================================

logger.info("=" * 78)
logger.info("VERIFYING BIOLOGICAL TRUE-LABEL AGREEMENT")
logger.info("=" * 78)


model_names = list(
    aligned.keys()
)


reference_model = model_names[0]

reference_true = (
    aligned[
        reference_model
    ]["TrueClass"]
)


for model_name in model_names:

    current_true = (
        aligned[
            model_name
        ]["TrueClass"]
    )


    mismatches = (
        current_true
        != reference_true
    ).sum()


    if mismatches > 0:

        logger.error(
            "%s has %d true-class mismatches "
            "against %s.",
            model_name,
            mismatches,
            reference_model,
        )

        raise RuntimeError(
            f"Biological true-label mismatch "
            f"between {reference_model} and "
            f"{model_name}: {mismatches} rows."
        )


logger.info(
    "Biological true-label agreement: PASS"
)


# ============================================================
# Canonical class order
# ============================================================

classes = [
    "aves",
    "mammalia",
]


observed_classes = sorted(
    reference_true.unique().tolist()
)


if set(observed_classes) != set(classes):

    raise RuntimeError(
        "Unexpected HostClass labels.\n"
        f"Expected: {classes}\n"
        f"Observed: {observed_classes}"
    )


negative_class = "aves"

positive_class = "mammalia"


logger.info(
    "Canonical classes: %s",
    classes,
)

logger.info(
    "Negative class: %s",
    negative_class,
)

logger.info(
    "Positive class: %s",
    positive_class,
)


# ============================================================
# Metric calculation
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    probability=None,
):
    """
    Calculate classification metrics.
    """

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )


    accuracy = accuracy_score(
        y_true,
        y_pred,
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred,
        )
    )


    macro_precision = (
        precision_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )


    macro_recall = (
        recall_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )


    macro_f1 = (
        f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )


    roc_auc = np.nan


    if probability is not None:

        probability = np.asarray(
            probability,
            dtype=float,
        )


        valid = np.isfinite(
            probability
        )


        if valid.sum() > 0:

            try:

                binary_true = (
                    y_true[valid]
                    == positive_class
                ).astype(int)


                if len(
                    np.unique(binary_true)
                ) == 2:

                    roc_auc = (
                        roc_auc_score(
                            binary_true,
                            probability[valid],
                        )
                    )

            except ValueError:

                roc_auc = np.nan


    return {
        "Accuracy": accuracy,
        "BalancedAccuracy": balanced_accuracy,
        "MacroPrecision": macro_precision,
        "MacroRecall": macro_recall,
        "MacroF1": macro_f1,
        "ROC_AUC": roc_auc,
    }


# ============================================================
# Probability orientation correction
# ============================================================

def orient_probability(
    df,
):
    """
    Return probability of the positive class = mammalia.

    Existing files:
        ProbabilityMammalia -> already positive probability
        ProbabilityAves     -> convert to 1 - p

    Other generic Probability columns are assumed to represent
    the positive class if no class-specific information exists.
    """

    if "Probability" not in df.columns:
        return None

    probability = df[
        "Probability"
    ].to_numpy(
        dtype=float
    )


    return probability


# ============================================================
# Bootstrap confidence intervals
# ============================================================

def bootstrap_metrics(
    y_true,
    y_pred,
    probability,
    n_bootstrap,
    seed,
):
    """
    Non-parametric bootstrap confidence intervals.
    """

    local_rng = np.random.default_rng(
        seed
    )


    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )


    if probability is not None:

        probability = np.asarray(
            probability,
            dtype=float,
        )


    n = len(y_true)


    metric_names = [
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "ROC_AUC",
    ]


    values = {
        metric: []
        for metric in metric_names
    }


    for _ in range(
        n_bootstrap
    ):

        indices = (
            local_rng.integers(
                0,
                n,
                size=n,
            )
        )


        boot_true = (
            y_true[indices]
        )

        boot_pred = (
            y_pred[indices]
        )


        if len(
            np.unique(
                boot_true
            )
        ) < 2:

            continue


        boot_probability = None

        if probability is not None:

            boot_probability = (
                probability[indices]
            )


        metrics = calculate_metrics(
            boot_true,
            boot_pred,
            boot_probability,
        )


        for metric in metric_names:

            value = metrics[metric]

            if np.isfinite(value):

                values[
                    metric
                ].append(value)


    alpha = (
        1.0 - CI_LEVEL
    )


    result = {}


    for metric in metric_names:

        metric_values = np.asarray(
            values[metric],
            dtype=float,
        )


        if len(
            metric_values
        ) == 0:

            lower = np.nan
            upper = np.nan

        else:

            lower = np.percentile(
                metric_values,
                100 * alpha / 2,
            )

            upper = np.percentile(
                metric_values,
                100 * (
                    1.0 - alpha / 2
                ),
            )


        result[
            f"{metric}_CI_Lower"
        ] = lower

        result[
            f"{metric}_CI_Upper"
        ] = upper


    return result


# ============================================================
# Evaluate all models
# ============================================================

logger.info("=" * 78)
logger.info("CALCULATING FINAL TEST METRICS")
logger.info("=" * 78)


summary_rows = []

bootstrap_rows = []


for model_name, df in aligned.items():

    y_true = (
        df["TrueClass"]
        .to_numpy()
    )

    y_pred = (
        df["PredictedClass"]
        .to_numpy()
    )


    # --------------------------------------------------------
    # Probability handling
    # --------------------------------------------------------

    probability = None


    original_path = (
        PREDICTION_FILES[
            model_name
        ]
    )


    original_df = pd.read_csv(
        original_path
    )


    probability_column = (
        find_probability_column(
            original_df
        )
    )


    if probability_column is not None:

        raw_probability = pd.to_numeric(
            original_df[
                probability_column
            ],
            errors="coerce",
        )


        accession_column = find_column(
            original_df,
            [
                "Accession",
                "accession",
                "NCBIAccession",
                "SequenceID",
                "ID",
            ],
            required=False,
        )


        if accession_column is not None:

            probability_table = pd.DataFrame({
                "Accession":
                    original_df[
                        accession_column
                    ].astype(str).str.strip(),

                "RawProbability":
                    raw_probability,
            })


            probability_table = (
                probability_table
                .drop_duplicates(
                    "Accession"
                )
                .set_index(
                    "Accession"
                )
            )


            aligned_accessions = (
                aligned[
                    model_name
                ].index
            )


            probability = (
                probability_table
                .reindex(
                    aligned_accessions
                )[
                    "RawProbability"
                ]
                .to_numpy(
                    dtype=float
                )
            )


            # Probability orientation.
            probability_name = (
                str(
                    probability_column
                ).lower()
            )


            if "probabilityaves" in (
                probability_name
            ):

                probability = (
                    1.0 - probability
                )

                logger.info(
                    "%s: converted "
                    "ProbabilityAves to "
                    "ProbabilityMammalia.",
                    model_name,
                )


        else:

            probability = (
                raw_probability
                .to_numpy(
                    dtype=float
                )
            )


            if (
                "probabilityaves"
                in str(
                    probability_column
                ).lower()
            ):

                probability = (
                    1.0 - probability
                )


    if (
        probability is not None
        and not np.isfinite(
            probability
        ).any()
    ):

        probability = None


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true,
        y_pred,
        probability,
    )


    # --------------------------------------------------------
    # Bootstrap
    # --------------------------------------------------------

    ci = bootstrap_metrics(
        y_true,
        y_pred,
        probability,
        n_bootstrap=N_BOOTSTRAP,
        seed=SEED,
    )


    row = {
        "Model": model_name,
        "TestN": len(y_true),
        **metrics,
    }


    for metric in [
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "ROC_AUC",
    ]:

        row[
            f"{metric}_CI_Lower"
        ] = ci[
            f"{metric}_CI_Lower"
        ]

        row[
            f"{metric}_CI_Upper"
        ] = ci[
            f"{metric}_CI_Upper"
        ]


    summary_rows.append(
        row
    )


    bootstrap_rows.append({
        "Model": model_name,
        "TestN": len(y_true),
        "BootstrapReplicates":
            N_BOOTSTRAP,
        **ci,
    })


    auc_text = (
        f"{metrics['ROC_AUC']:.4f}"
        if np.isfinite(
            metrics["ROC_AUC"]
        )
        else "NA"
    )


    logger.info(
        "%-20s | "
        "Accuracy %.4f | "
        "BA %.4f | "
        "MacroF1 %.4f | "
        "AUC %s",
        model_name,
        metrics["Accuracy"],
        metrics["BalancedAccuracy"],
        metrics["MacroF1"],
        auc_text,
    )


summary_df = pd.DataFrame(
    summary_rows
)


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)


# ============================================================
# Readable confidence intervals
# ============================================================

for metric in [
    "Accuracy",
    "BalancedAccuracy",
    "MacroPrecision",
    "MacroRecall",
    "MacroF1",
    "ROC_AUC",
]:

    lower = (
        f"{metric}_CI_Lower"
    )

    upper = (
        f"{metric}_CI_Upper"
    )

    readable = (
        f"{metric}_95CI"
    )


    summary_df[
        readable
    ] = summary_df.apply(
        lambda row:
            (
                f"{row[lower]:.4f}"
                f" - "
                f"{row[upper]:.4f}"
            )
            if (
                np.isfinite(
                    row[lower]
                )
                and np.isfinite(
                    row[upper]
                )
            )
            else "NA",
        axis=1,
    )


# ============================================================
# Sort by test Balanced Accuracy
# ============================================================

summary_df = (
    summary_df
    .sort_values(
        "BalancedAccuracy",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# Save metric tables
# ============================================================

summary_path = (
    METRICS_DIR /
    "final_model_comparison.csv"
)


bootstrap_path = (
    METRICS_DIR /
    "final_model_comparison_bootstrap.csv"
)


summary_df.to_csv(
    summary_path,
    index=False,
)


bootstrap_df.to_csv(
    bootstrap_path,
    index=False,
)


logger.info(
    "Saved: %s",
    summary_path,
)

logger.info(
    "Saved: %s",
    bootstrap_path,
)


# ============================================================
# Confusion matrices
# ============================================================

logger.info("=" * 78)
logger.info("GENERATING CONFUSION MATRICES")
logger.info("=" * 78)


for model_name, df in aligned.items():

    y_true = (
        df["TrueClass"]
        .to_numpy()
    )

    y_pred = (
        df["PredictedClass"]
        .to_numpy()
    )


    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
    )


    safe_name = (
        model_name
        .replace(" ", "_")
    )


    # CSV.
    csv_path = (
        CM_DIR /
        f"final_{safe_name}_confusion_matrix.csv"
    )


    cm_df = pd.DataFrame(
        cm,
        index=[
            f"True_{label}"
            for label in classes
        ],
        columns=[
            f"Predicted_{label}"
            for label in classes
        ],
    )


    cm_df.to_csv(
        csv_path
    )


    # Plot.
    fig, ax = plt.subplots(
        figsize=(5.5, 4.5)
    )


    image = ax.imshow(
        cm
    )


    ax.set_title(
        f"{model_name} - Test Confusion Matrix"
    )


    ax.set_xlabel(
        "Predicted class"
    )

    ax.set_ylabel(
        "True class"
    )


    ax.set_xticks(
        range(len(classes))
    )

    ax.set_yticks(
        range(len(classes))
    )


    ax.set_xticklabels(
        classes
    )

    ax.set_yticklabels(
        classes
    )


    threshold = (
        cm.max() / 2.0
        if cm.max() > 0
        else 0
    )


    for row_index in range(
        cm.shape[0]
    ):

        for column_index in range(
            cm.shape[1]
        ):

            value = cm[
                row_index,
                column_index
            ]


            text_colour = (
                "white"
                if value > threshold
                else "black"
            )


            ax.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=text_colour,
                fontsize=12,
            )


    fig.colorbar(
        image,
        ax=ax,
    )


    plt.tight_layout()


    png_path = (
        CM_DIR /
        f"final_{safe_name}_confusion_matrix.png"
    )


    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )


    plt.close(fig)


    logger.info(
        "Saved: %s",
        png_path,
    )


# ============================================================
# ROC curve
# ============================================================

logger.info("=" * 78)
logger.info("GENERATING ROC CURVE")
logger.info("=" * 78)


fig, ax = plt.subplots(
    figsize=(7, 6)
)


roc_count = 0


for model_name, df in aligned.items():

    original_path = (
        PREDICTION_FILES[
            model_name
        ]
    )


    original_df = pd.read_csv(
        original_path
    )


    probability_column = (
        find_probability_column(
            original_df
        )
    )


    if probability_column is None:

        logger.warning(
            "%s: no probability column; "
            "omitting ROC curve.",
            model_name,
        )

        continue


    accession_column = find_column(
        original_df,
        [
            "Accession",
            "accession",
            "NCBIAccession",
            "SequenceID",
            "ID",
        ],
        required=False,
    )


    if accession_column is None:

        logger.warning(
            "%s: no accession column; "
            "omitting ROC curve.",
            model_name,
        )

        continue


    probability_table = pd.DataFrame({
        "Accession":
            original_df[
                accession_column
            ].astype(str).str.strip(),

        "Probability":
            pd.to_numeric(
                original_df[
                    probability_column
                ],
                errors="coerce",
            ),
    })


    probability_table = (
        probability_table
        .drop_duplicates(
            "Accession"
        )
        .set_index(
            "Accession"
        )
    )


    probability = (
        probability_table
        .reindex(
            df.index
        )[
            "Probability"
        ]
        .to_numpy(
            dtype=float
        )
    )


    probability_name = (
        str(
            probability_column
        ).lower()
    )


    if "probabilityaves" in (
        probability_name
    ):

        probability = (
            1.0 - probability
        )


    valid = np.isfinite(
        probability
    )


    if valid.sum() == 0:
        continue


    y_binary = (
        df["TrueClass"]
        == positive_class
    ).astype(int).to_numpy()


    if len(
        np.unique(
            y_binary[valid]
        )
    ) < 2:
        continue


    fpr, tpr, _ = roc_curve(
        y_binary[valid],
        probability[valid],
    )


    auc = roc_auc_score(
        y_binary[valid],
        probability[valid],
    )


    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"{model_name} "
            f"(AUC={auc:.3f})"
        ),
    )


    roc_count += 1


# Chance line.
ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Chance",
)


ax.set_xlabel(
    "False Positive Rate"
)

ax.set_ylabel(
    "True Positive Rate"
)

ax.set_title(
    "Test ROC Curves - Host Class Prediction"
)


ax.legend(
    loc="lower right",
    fontsize=8,
)


ax.grid(
    True,
    alpha=0.25,
)


plt.tight_layout()


roc_path = (
    ROC_DIR /
    "final_models_roc_curve.png"
)


fig.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight",
)


plt.close(fig)


logger.info(
    "ROC curves generated for %d models.",
    roc_count,
)

logger.info(
    "Saved: %s",
    roc_path,
)


# ============================================================
# Exact McNemar test
# ============================================================

def exact_mcnemar_pvalue(
    discordant_a,
    discordant_b,
):
    """
    Exact two-sided McNemar p-value using a
    Binomial(n, 0.5) distribution.
    """

    discordant_a = int(
        discordant_a
    )

    discordant_b = int(
        discordant_b
    )


    n = (
        discordant_a
        + discordant_b
    )


    if n == 0:

        return 1.0


    smaller = min(
        discordant_a,
        discordant_b,
    )


    probability = 0.0


    for k in range(
        smaller + 1
    ):

        probability += (
            math.comb(
                n,
                k,
            )
            / (2 ** n)
        )


    return min(
        1.0,
        2.0 * probability,
    )


# ============================================================
# McNemar pairwise tests
# ============================================================

logger.info("=" * 78)
logger.info("RUNNING EXACT PAIRED MCNEMAR TESTS")
logger.info("=" * 78)


mcnemar_rows = []


for i in range(
    len(model_names)
):

    for j in range(
        i + 1,
        len(model_names),
    ):

        model_a = model_names[i]

        model_b = model_names[j]


        df_a = aligned[
            model_a
        ]

        df_b = aligned[
            model_b
        ]


        y_true = (
            reference_true
            .to_numpy()
        )


        pred_a = (
            df_a[
                "PredictedClass"
            ]
            .to_numpy()
        )

        pred_b = (
            df_b[
                "PredictedClass"
            ]
            .to_numpy()
        )


        correct_a = (
            pred_a == y_true
        )

        correct_b = (
            pred_b == y_true
        )


        both_correct = int(
            np.sum(
                correct_a
                & correct_b
            )
        )


        a_correct_b_wrong = int(
            np.sum(
                correct_a
                & ~correct_b
            )
        )


        a_wrong_b_correct = int(
            np.sum(
                ~correct_a
                & correct_b
            )
        )


        both_wrong = int(
            np.sum(
                ~correct_a
                & ~correct_b
            )
        )


        p_value = (
            exact_mcnemar_pvalue(
                a_correct_b_wrong,
                a_wrong_b_correct,
            )
        )


        discordant_total = (
            a_correct_b_wrong
            + a_wrong_b_correct
        )


        if discordant_total == 0:

            statistic = 0.0

        else:

            difference = abs(
                a_correct_b_wrong
                - a_wrong_b_correct
            )

            statistic = (
                (difference - 1) ** 2
                / discordant_total
            )


        mcnemar_rows.append({
            "ModelA": model_a,
            "ModelB": model_b,
            "BothCorrect":
                both_correct,
            "A_Correct_B_Wrong":
                a_correct_b_wrong,
            "A_Wrong_B_Correct":
                a_wrong_b_correct,
            "BothWrong":
                both_wrong,
            "McNemarStatistic":
                statistic,
            "PValue":
                p_value,
        })


        logger.info(
            "%s vs %s | "
            "discordant=%d | p=%.6g",
            model_a,
            model_b,
            discordant_total,
            p_value,
        )


mcnemar_df = pd.DataFrame(
    mcnemar_rows
)


mcnemar_path = (
    METRICS_DIR /
    "mcnemar_pairwise.csv"
)


mcnemar_df.to_csv(
    mcnemar_path,
    index=False,
)


logger.info(
    "Saved: %s",
    mcnemar_path,
)


# ============================================================
# Final text report
# ============================================================

report_path = (
    METRICS_DIR /
    "final_evaluation_report.txt"
)


with open(
    report_path,
    "w",
    encoding="utf-8",
) as report:

    report.write(
        "FINAL MODEL EVALUATION REPORT\n"
    )

    report.write(
        "========================================\n\n"
    )


    report.write(
        f"Common held-out test genomes: "
        f"{TEST_N}\n"
    )


    report.write(
        "Classes: "
        + ", ".join(classes)
        + "\n"
    )


    report.write(
        f"Negative class: "
        f"{negative_class}\n"
    )


    report.write(
        f"Positive class: "
        f"{positive_class}\n"
    )


    report.write(
        f"Bootstrap replicates: "
        f"{N_BOOTSTRAP}\n"
    )


    report.write(
        f"Confidence level: "
        f"{CI_LEVEL * 100:.0f}%\n\n"
    )


    report.write(
        "MODEL PERFORMANCE\n"
    )

    report.write(
        "----------------------------------------\n"
    )


    for _, row in (
        summary_df.iterrows()
    ):

        report.write(
            f"\n{row['Model']}\n"
        )


        report.write(
            f"  Accuracy: "
            f"{row['Accuracy']:.4f} "
            f"[{row['Accuracy_95CI']}]\n"
        )


        report.write(
            f"  Balanced Accuracy: "
            f"{row['BalancedAccuracy']:.4f} "
            f"[{row['BalancedAccuracy_95CI']}]\n"
        )


        report.write(
            f"  Macro Precision: "
            f"{row['MacroPrecision']:.4f} "
            f"[{row['MacroPrecision_95CI']}]\n"
        )


        report.write(
            f"  Macro Recall: "
            f"{row['MacroRecall']:.4f} "
            f"[{row['MacroRecall_95CI']}]\n"
        )


        report.write(
            f"  Macro F1: "
            f"{row['MacroF1']:.4f} "
            f"[{row['MacroF1_95CI']}]\n"
        )


        if np.isfinite(
            row["ROC_AUC"]
        ):

            report.write(
                f"  ROC-AUC: "
                f"{row['ROC_AUC']:.4f} "
                f"[{row['ROC_AUC_95CI']}]\n"
            )

        else:

            report.write(
                "  ROC-AUC: NA\n"
            )


    report.write(
        "\n\nPAIRWISE MCNEMAR TESTS\n"
    )

    report.write(
        "----------------------------------------\n"
    )


    for _, row in (
        mcnemar_df.iterrows()
    ):

        report.write(
            f"{row['ModelA']} vs "
            f"{row['ModelB']}: "
            f"p={row['PValue']:.6g}\n"
        )


    report.write(
        "\n\nMETHODOLOGICAL NOTES\n"
    )

    report.write(
        "----------------------------------------\n"
    )


    report.write(
        "All six models were evaluated on "
        "the same aligned held-out test genomes.\n"
    )


    report.write(
        "Biological HostClass labels were used "
        "for final comparison to harmonise differences "
        "between model-specific numeric labels and "
        "the canonical aves/mammalia classes.\n"
    )


    report.write(
        "Bootstrap confidence intervals were "
        "calculated by resampling complete "
        "test genomes with replacement.\n"
    )


    report.write(
        "Exact two-sided McNemar tests compare "
        "paired prediction correctness between "
        "models on the same test genomes.\n"
    )


    report.write(
        "No model training or hyperparameter "
        "optimisation was performed in Stage 09.\n"
    )


logger.info(
    "Saved report: %s",
    report_path,
)


# ============================================================
# Console summary
# ============================================================

print()
print("=" * 78)
print("STAGE 09 COMPLETE")
print("=" * 78)

print()
print(
    f"Common held-out test genomes: {TEST_N}"
)

print(
    f"Classes: {classes}"
)

print()
print("FINAL TEST PERFORMANCE")
print("-" * 78)


display_columns = [
    "Model",
    "Accuracy",
    "BalancedAccuracy",
    "MacroPrecision",
    "MacroRecall",
    "MacroF1",
    "ROC_AUC",
]


print(
    summary_df[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


best_model = (
    summary_df.iloc[0]["Model"]
)

best_ba = (
    summary_df.iloc[0]["BalancedAccuracy"]
)


print()
print(
    f"Best test Balanced Accuracy: "
    f"{best_model} ({best_ba:.4f})"
)


print()
print("Output files:")

print(
    f"  {summary_path}"
)

print(
    f"  {bootstrap_path}"
)

print(
    f"  {mcnemar_path}"
)

print(
    f"  {report_path}"
)

print(
    f"  {roc_path}"
)

print(
    f"  {LOG_FILE}"
)

print()
print("=" * 78)
