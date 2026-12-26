#!/usr/bin/env python3

"""
COMP702 Stage 10
Leave-One-Virus-Out Generalisation

Purpose
-------
Evaluate whether frozen genomic embeddings generalise to virus taxa
that were completely unseen during classifier training.

Evaluation boundary
-------------------
ONLY TRAIN + VALIDATION are used.

The official Stage 09 TEST set is completely excluded from fitting
and from the leave-one-virus-out evaluation.

For each virus taxon present in the development data:

    training = all other virus taxa
    test     = the held-out virus taxon

Models
------
1. MajorityBaseline
2. LogisticRegression
3. LinearSVM
4. RandomForest

Metrics
-------
Accuracy
Balanced Accuracy
Macro Precision
Macro Recall
Macro F1
ROC-AUC

ROC-AUC
-------
For LogisticRegression and RandomForest, predict_proba() is used.

For LinearSVM, decision_function() is used.

Mammalia is the positive class (label 1).

Outputs
-------
Results/Generalisation/
    leave_one_virus_out_fold_metrics.csv
    leave_one_virus_out_per_virus_metrics.csv
    leave_one_virus_out_predictions.csv
    leave_one_virus_out_model_comparison.csv
    leave_one_virus_out_confusion_matrices.png
    leave_one_virus_out_report.txt

Logs/
    10_taxonomy_generalisation.log
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_DIR = (
    ROOT
    / "Data"
    / "Final"
    / "Embeddings"
)

RESULTS_DIR = (
    ROOT
    / "Results"
    / "Generalisation"
)

LOG_DIR = (
    ROOT
    / "Logs"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# INPUT FILES
# ============================================================

TRAIN_EMBEDDINGS = (
    EMBEDDING_DIR
    / "train_embeddings.npy"
)

VAL_EMBEDDINGS = (
    EMBEDDING_DIR
    / "validation_embeddings.npy"
)

TEST_EMBEDDINGS = (
    EMBEDDING_DIR
    / "test_embeddings.npy"
)

TRAIN_METADATA = (
    EMBEDDING_DIR
    / "train_embedding_metadata.csv"
)

VAL_METADATA = (
    EMBEDDING_DIR
    / "validation_embedding_metadata.csv"
)

TEST_METADATA = (
    EMBEDDING_DIR
    / "test_embedding_metadata.csv"
)


# ============================================================
# OUTPUT FILES
# ============================================================

FOLD_METRICS_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_fold_metrics.csv"
)

PER_VIRUS_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_per_virus_metrics.csv"
)

PREDICTIONS_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_predictions.csv"
)

MODEL_COMPARISON_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_model_comparison.csv"
)

CONFUSION_MATRIX_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_confusion_matrices.png"
)

REPORT_FILE = (
    RESULTS_DIR
    / "leave_one_virus_out_report.txt"
)

LOG_FILE = (
    LOG_DIR
    / "10_taxonomy_generalisation.log"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

HOST_CLASSES = [
    "aves",
    "mammalia",
]

# Biological positive class for ROC-AUC.
# Encoding:
#
# aves     = 0
# mammalia = 1
#
POSITIVE_LABEL = 1

RF_ESTIMATORS = 500

SVM_MAX_ITER = 50000


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    ),
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            mode="w",
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ============================================================
# LOAD ONE SPLIT
# ============================================================

def load_split(
    embedding_file: Path,
    metadata_file: Path,
    split_name: str,
):
    """
    Load an embedding matrix and its matching metadata.
    """

    if not embedding_file.exists():

        raise FileNotFoundError(
            f"{split_name} embeddings not found: "
            f"{embedding_file}"
        )

    if not metadata_file.exists():

        raise FileNotFoundError(
            f"{split_name} metadata not found: "
            f"{metadata_file}"
        )

    x = np.load(
        embedding_file
    )

    metadata = pd.read_csv(
        metadata_file
    )

    if len(x) != len(metadata):

        raise ValueError(
            f"{split_name}: embedding rows "
            f"({len(x)}) do not match metadata "
            f"rows ({len(metadata)})."
        )

    metadata = metadata.copy()

    # --------------------------------------------------------
    # Normalise column names
    # --------------------------------------------------------

    metadata[
        "Accession"
    ] = (
        metadata[
            "Accession"
        ]
        .astype(str)
        .str.strip()
    )

    metadata[
        "HostClass"
    ] = (
        metadata[
            "HostClass"
        ]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    metadata[
        "VirusNCBITaxID"
    ] = (
        metadata[
            "VirusNCBITaxID"
        ]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if metadata[
        "Accession"
    ].duplicated().any():

        duplicate_count = int(
            metadata[
                "Accession"
            ].duplicated().sum()
        )

        raise AssertionError(
            f"{split_name}: {duplicate_count} "
            "duplicate accessions detected."
        )

    invalid_classes = sorted(
        set(
            metadata[
                "HostClass"
            ]
        )
        - set(HOST_CLASSES)
    )

    if invalid_classes:

        raise ValueError(
            f"{split_name}: unexpected host "
            f"classes: {invalid_classes}"
        )

    return (
        x,
        metadata,
    )


# ============================================================
# LOAD DEVELOPMENT + TEST BOUNDARY
# ============================================================

def load_all_data():

    logger.info(
        "Evaluation boundary: TRAIN + VALIDATION only"
    )

    logger.info(
        "Official Stage 09 TEST set is completely excluded."
    )

    # --------------------------------------------------------
    # Load Train
    # --------------------------------------------------------

    train_x, train_meta = load_split(
        TRAIN_EMBEDDINGS,
        TRAIN_METADATA,
        "TRAIN",
    )

    # --------------------------------------------------------
    # Load Validation
    # --------------------------------------------------------

    val_x, val_meta = load_split(
        VAL_EMBEDDINGS,
        VAL_METADATA,
        "VALIDATION",
    )

    # --------------------------------------------------------
    # Load TEST only for boundary verification
    # --------------------------------------------------------

    test_x, test_meta = load_split(
        TEST_EMBEDDINGS,
        TEST_METADATA,
        "TEST",
    )

    logger.info(
        "TRAIN embeddings: %s",
        train_x.shape,
    )

    logger.info(
        "VALIDATION embeddings: %s",
        val_x.shape,
    )

    logger.info(
        "TEST embeddings: %s",
        test_x.shape,
    )

    logger.info(
        "TRAIN accession uniqueness: PASS"
    )

    logger.info(
        "VALIDATION accession uniqueness: PASS"
    )

    logger.info(
        "TEST accession uniqueness: PASS"
    )

    # --------------------------------------------------------
    # Global accession leakage
    # --------------------------------------------------------

    train_accessions = set(
        train_meta[
            "Accession"
        ]
    )

    val_accessions = set(
        val_meta[
            "Accession"
        ]
    )

    test_accessions = set(
        test_meta[
            "Accession"
        ]
    )

    train_val_overlap = (
        train_accessions
        & val_accessions
    )

    train_test_overlap = (
        train_accessions
        & test_accessions
    )

    val_test_overlap = (
        val_accessions
        & test_accessions
    )

    if train_val_overlap:

        raise AssertionError(
            "Train/validation accession leakage."
        )

    if train_test_overlap:

        raise AssertionError(
            "Train/test accession leakage."
        )

    if val_test_overlap:

        raise AssertionError(
            "Validation/test accession leakage."
        )

    logger.info(
        "Global accession leakage check: PASS"
    )

    # --------------------------------------------------------
    # TEST boundary
    # --------------------------------------------------------

    development_accessions = (
        train_accessions
        | val_accessions
    )

    if (
        development_accessions
        & test_accessions
    ):

        raise AssertionError(
            "Official TEST accession appears "
            "in development data."
        )

    logger.info(
        "Final test-set boundary: PASS"
    )

    # --------------------------------------------------------
    # Combine Train + Validation
    # --------------------------------------------------------

    development_x = np.vstack(
        [
            train_x,
            val_x,
        ]
    )

    development_meta = pd.concat(
        [
            train_meta,
            val_meta,
        ],
        ignore_index=True,
    )

    logger.info(
        "Development dataset: %d records, "
        "%d virus taxa",
        len(development_meta),
        development_meta[
            "VirusNCBITaxID"
        ].nunique(),
    )

    logger.info(
        "Development host classes:\n%s",
        development_meta[
            "HostClass"
        ].value_counts().to_string(),
    )

    virus_taxa = sorted(
        development_meta[
            "VirusNCBITaxID"
        ].unique()
    )

    logger.info(
        "Development virus taxa: %s",
        virus_taxa,
    )

    logger.info(
        "Number of development virus taxa: %d",
        len(virus_taxa),
    )

    return (
        development_x,
        development_meta,
        test_x,
        test_meta,
    )


# ============================================================
# LABEL ENCODING
# ============================================================

def encode_labels(
    metadata: pd.DataFrame,
) -> np.ndarray:

    mapping = {
        "aves": 0,
        "mammalia": 1,
    }

    y = (
        metadata[
            "HostClass"
        ]
        .map(mapping)
    )

    if y.isna().any():

        raise ValueError(
            "Unable to encode one or more "
            "host classes."
        )

    return (
        y.astype(int)
        .to_numpy()
    )


# ============================================================
# BUILD MODELS
# ============================================================

def build_models():

    models = {}

    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    models[
        "LogisticRegression"
    ] = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # --------------------------------------------------------
    # Linear SVM
    # --------------------------------------------------------

    models[
        "LinearSVM"
    ] = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    max_iter=SVM_MAX_ITER,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    models[
        "RandomForest"
    ] = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        class_weight="balanced",
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return models


# ============================================================
# MAJORITY BASELINE
# ============================================================

def majority_predictions(
    y_train: np.ndarray,
    y_test: np.ndarray,
):

    values, counts = np.unique(
        y_train,
        return_counts=True,
    )

    majority_class = int(
        values[
            np.argmax(counts)
        ]
    )

    predictions = np.full(
        shape=len(y_test),
        fill_value=majority_class,
        dtype=int,
    )

    return predictions


# ============================================================
# POSITIVE-CLASS SCORE
# ============================================================

def get_positive_scores(
    model,
    x_test: np.ndarray,
):

    # --------------------------------------------------------
    # Probability-producing models
    # --------------------------------------------------------

    if hasattr(
        model,
        "predict_proba",
    ):

        probabilities = (
            model.predict_proba(
                x_test
            )
        )

        # For sklearn Pipeline, classes_ is generally
        # available. If not, inspect the final estimator.

        if hasattr(
            model,
            "classes_",
        ):

            classes = (
                model.classes_
            )

        elif hasattr(
            model[-1],
            "classes_",
        ):

            classes = (
                model[-1].classes_
            )

        else:

            classes = np.arange(
                probabilities.shape[1]
            )

        classes = np.asarray(
            classes
        )

        positive_positions = np.where(
            classes
            == POSITIVE_LABEL
        )[0]

        if len(
            positive_positions
        ) == 1:

            positive_index = int(
                positive_positions[0]
            )

            return probabilities[
                :,
                positive_index
            ]

        raise ValueError(
            "Could not identify the "
            "positive class in predict_proba()."
        )

    # --------------------------------------------------------
    # Linear SVM
    # --------------------------------------------------------

    if hasattr(
        model,
        "decision_function",
    ):

        scores = (
            model.decision_function(
                x_test
            )
        )

        scores = np.asarray(
            scores
        )

        if scores.ndim == 1:

            return scores

        if scores.shape[1] == 2:

            return scores[
                :,
                POSITIVE_LABEL
            ]

    return None


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_scores=None,
):

    metrics = {
        "Accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "BalancedAccuracy": (
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "MacroPrecision": (
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "MacroRecall": (
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "MacroF1": (
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "ROC_AUC": np.nan,
    }

    if positive_scores is not None:

        unique_classes = np.unique(
            y_true
        )

        if len(
            unique_classes
        ) == 2:

            try:

                metrics[
                    "ROC_AUC"
                ] = roc_auc_score(
                    y_true,
                    positive_scores,
                )

            except ValueError:

                metrics[
                    "ROC_AUC"
                ] = np.nan

    return metrics


# ============================================================
# SAFE FLOAT
# ============================================================

def safe_float(
    value,
):

    if value is None:

        return np.nan

    try:

        return float(value)

    except (
        TypeError,
        ValueError,
    ):

        return np.nan


# ============================================================
# MAIN EVALUATION
# ============================================================

def run_evaluation():

    (
        development_x,
        development_meta,
        test_x,
        test_meta,
    ) = load_all_data()

    # --------------------------------------------------------
    # Test boundary assertion
    # --------------------------------------------------------

    test_accessions = set(
        test_meta[
            "Accession"
        ]
    )

    development_accessions = set(
        development_meta[
            "Accession"
        ]
    )

    if (
        test_accessions
        & development_accessions
    ):

        raise AssertionError(
            "TEST accession contamination detected."
        )

    # --------------------------------------------------------
    # Encode development labels
    # --------------------------------------------------------

    y_development = encode_labels(
        development_meta
    )

    # --------------------------------------------------------
    # Virus taxa
    # --------------------------------------------------------

    virus_taxa = sorted(
        development_meta[
            "VirusNCBITaxID"
        ].unique()
    )

    if len(virus_taxa) < 2:

        raise ValueError(
            "At least two virus taxa are "
            "required for leave-one-virus-out "
            "evaluation."
        )

    # --------------------------------------------------------
    # Containers
    # --------------------------------------------------------

    fold_rows = []

    prediction_rows = []

    per_virus_rows = []

    # ========================================================
    # LEAVE-ONE-VIRUS-OUT
    # ========================================================

    for fold_number, held_out_virus in enumerate(
        virus_taxa,
        start=1,
    ):

        logger.info(
            "-" * 72
        )

        logger.info(
            "Fold %d/%d | Held-out virus: %s",
            fold_number,
            len(virus_taxa),
            held_out_virus,
        )

        train_mask = (
            development_meta[
                "VirusNCBITaxID"
            ].to_numpy()
            != held_out_virus
        )

        test_mask = (
            development_meta[
                "VirusNCBITaxID"
            ].to_numpy()
            == held_out_virus
        )

        x_train = (
            development_x[
                train_mask
            ]
        )

        x_test = (
            development_x[
                test_mask
            ]
        )

        meta_train = (
            development_meta.loc[
                train_mask
            ]
            .reset_index(
                drop=True
            )
        )

        meta_test = (
            development_meta.loc[
                test_mask
            ]
            .reset_index(
                drop=True
            )
        )

        y_train = (
            y_development[
                train_mask
            ]
        )

        y_test = (
            y_development[
                test_mask
            ]
        )

        logger.info(
            "Train: %d | Held-out: %d",
            len(x_train),
            len(x_test),
        )

        logger.info(
            "Train host distribution: %s",
            dict(
                zip(
                    *np.unique(
                        y_train,
                        return_counts=True,
                    )
                )
            ),
        )

        logger.info(
            "Held-out host distribution: %s",
            dict(
                zip(
                    *np.unique(
                        y_test,
                        return_counts=True,
                    )
                )
            ),
        )

        # ----------------------------------------------------
        # Strict fold validity
        # ----------------------------------------------------
        if len(x_train) == 0 or len(x_test) == 0:
            raise AssertionError(
                f"Invalid fold {fold_number}: empty train or held-out set."
            )

        if len(np.unique(y_train)) < 2:
            raise AssertionError(
                f"Invalid fold {fold_number}: training set contains only "
                "one host class."
            )

        if len(np.unique(y_test)) < 2:
            logger.warning(
                "Fold %d | held-out virus %s contains only one host class; "
                "balanced accuracy is still reported, but ROC-AUC is undefined.",
                fold_number,
                held_out_virus,
            )

        # ----------------------------------------------------
        # Confirm held-out virus is absent from training
        # ----------------------------------------------------

        training_viruses = set(
            meta_train[
                "VirusNCBITaxID"
            ]
        )

        if held_out_virus in (
            training_viruses
        ):

            raise AssertionError(
                "Held-out virus appears "
                "in training data."
            )

        # ----------------------------------------------------
        # Majority baseline
        # ----------------------------------------------------

        logger.info(
            "Evaluating MajorityBaseline..."
        )

        majority_pred = (
            majority_predictions(
                y_train,
                y_test,
            )
        )

        majority_metrics = (
            calculate_metrics(
                y_test,
                majority_pred,
                positive_scores=None,
            )
        )

        logger.info(
            "MajorityBaseline | "
            "BA=%.4f | F1=%.4f | AUC=NaN",
            majority_metrics[
                "BalancedAccuracy"
            ],
            majority_metrics[
                "MacroF1"
            ],
        )

        fold_rows.append(
            {
                "Fold": fold_number,
                "HeldOutVirus": held_out_virus,
                "Model": "MajorityBaseline",
                **majority_metrics,
            }
        )

        for i in range(
            len(y_test)
        ):

            prediction_rows.append(
                {
                    "Fold": fold_number,
                    "HeldOutVirus": held_out_virus,
                    "Accession": meta_test.loc[
                        i,
                        "Accession",
                    ],
                    "TrueLabel": int(
                        y_test[i]
                    ),
                    "PredictedLabel": int(
                        majority_pred[i]
                    ),
                    "TrueHostClass": (
                        meta_test.loc[
                            i,
                            "HostClass",
                        ]
                    ),
                    "PredictedHostClass": (
                        HOST_CLASSES[
                            int(
                                majority_pred[i]
                            )
                        ]
                    ),
                    "Model": "MajorityBaseline",
                    "PositiveScore": np.nan,
                }
            )

        # ----------------------------------------------------
        # Train other models
        # ----------------------------------------------------

        models = build_models()

        for model_name, model in models.items():

            logger.info(
                "Evaluating %s...",
                model_name,
            )

            # Suppress only convergence warnings so that a
            # single difficult fold does not flood the log.
            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    ConvergenceWarning,
                )

                try:

                    model.fit(
                        x_train,
                        y_train,
                    )

                except ConvergenceWarning as exc:

                    raise RuntimeError(
                        f"{model_name} failed to "
                        f"converge on fold "
                        f"{fold_number}. "
                        f"Increase max_iter or "
                        f"review preprocessing."
                    ) from exc

            predictions = (
                model.predict(
                    x_test
                )
            )

            predictions = np.asarray(
                predictions
            ).astype(int)

            positive_scores = (
                get_positive_scores(
                    model,
                    x_test,
                )
            )

            metrics = (
                calculate_metrics(
                    y_test,
                    predictions,
                    positive_scores,
                )
            )

            logger.info(
                "%s | BA=%.4f | "
                "F1=%.4f | AUC=%s",
                model_name,
                metrics[
                    "BalancedAccuracy"
                ],
                metrics[
                    "MacroF1"
                ],
                (
                    f"{metrics['ROC_AUC']:.4f}"
                    if not np.isnan(
                        metrics["ROC_AUC"]
                    )
                    else "NaN"
                ),
            )

            fold_rows.append(
                {
                    "Fold": fold_number,
                    "HeldOutVirus": held_out_virus,
                    "Model": model_name,
                    **metrics,
                }
            )

            # ------------------------------------------------
            # Save predictions
            # ------------------------------------------------

            for i in range(
                len(y_test)
            ):

                prediction_rows.append(
                    {
                        "Fold": fold_number,
                        "HeldOutVirus": (
                            held_out_virus
                        ),
                        "Accession": (
                            meta_test.loc[
                                i,
                                "Accession",
                            ]
                        ),
                        "TrueLabel": int(
                            y_test[i]
                        ),
                        "PredictedLabel": int(
                            predictions[i]
                        ),
                        "TrueHostClass": (
                            meta_test.loc[
                                i,
                                "HostClass",
                            ]
                        ),
                        "PredictedHostClass": (
                            HOST_CLASSES[
                                int(
                                    predictions[i]
                                )
                            ]
                        ),
                        "Model": model_name,
                        "PositiveScore": (
                            float(
                                positive_scores[i]
                            )
                            if positive_scores
                            is not None
                            else np.nan
                        ),
                    }
                )

        # ----------------------------------------------------
        # Per-virus summary
        # ----------------------------------------------------

        for model_name in [
            "MajorityBaseline",
            "LogisticRegression",
            "LinearSVM",
            "RandomForest",
        ]:

            fold_match = [
                row
                for row in fold_rows
                if (
                    row["Fold"]
                    == fold_number
                    and row["Model"]
                    == model_name
                )
            ]

            if not fold_match:
                continue

            row = fold_match[0]

            per_virus_rows.append(
                {
                    "Fold": fold_number,
                    "VirusNCBITaxID": (
                        held_out_virus
                    ),
                    "Model": model_name,
                    "Accuracy": row[
                        "Accuracy"
                    ],
                    "BalancedAccuracy": row[
                        "BalancedAccuracy"
                    ],
                    "MacroPrecision": row[
                        "MacroPrecision"
                    ],
                    "MacroRecall": row[
                        "MacroRecall"
                    ],
                    "MacroF1": row[
                        "MacroF1"
                    ],
                    "ROC_AUC": row[
                        "ROC_AUC"
                    ],
                }
            )

    # ========================================================
    # SAVE FOLD METRICS
    # ========================================================

    fold_df = pd.DataFrame(
        fold_rows
    )

    fold_df.to_csv(
        FOLD_METRICS_FILE,
        index=False,
    )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    predictions_df = pd.DataFrame(
        prediction_rows
    )

    predictions_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    # ========================================================
    # SAVE PER-VIRUS METRICS
    # ========================================================

    per_virus_df = pd.DataFrame(
        per_virus_rows
    )

    per_virus_df.to_csv(
        PER_VIRUS_FILE,
        index=False,
    )

    # ========================================================
    # MODEL SUMMARY
    # ========================================================

    summary_rows = []

    for model_name in [
        "RandomForest",
        "LogisticRegression",
        "LinearSVM",
        "MajorityBaseline",
    ]:

        subset = fold_df[
            fold_df[
                "Model"
            ]
            == model_name
        ]

        if subset.empty:
            continue

        summary_rows.append(
            {
                "Model": model_name,

                "Accuracy_mean": (
                    subset[
                        "Accuracy"
                    ].mean()
                ),

                "Accuracy_std": (
                    subset[
                        "Accuracy"
                    ].std(
                        ddof=1
                    )
                ),

                "BalancedAccuracy_mean": (
                    subset[
                        "BalancedAccuracy"
                    ].mean()
                ),

                "BalancedAccuracy_std": (
                    subset[
                        "BalancedAccuracy"
                    ].std(
                        ddof=1
                    )
                ),

                "MacroPrecision_mean": (
                    subset[
                        "MacroPrecision"
                    ].mean()
                ),

                "MacroPrecision_std": (
                    subset[
                        "MacroPrecision"
                    ].std(
                        ddof=1
                    )
                ),

                "MacroRecall_mean": (
                    subset[
                        "MacroRecall"
                    ].mean()
                ),

                "MacroRecall_std": (
                    subset[
                        "MacroRecall"
                    ].std(
                        ddof=1
                    )
                ),

                "MacroF1_mean": (
                    subset[
                        "MacroF1"
                    ].mean()
                ),

                "MacroF1_std": (
                    subset[
                        "MacroF1"
                    ].std(
                        ddof=1
                    )
                ),

                "ROC_AUC_mean": (
                    subset[
                        "ROC_AUC"
                    ].mean()
                ),

                "ROC_AUC_std": (
                    subset[
                        "ROC_AUC"
                    ].std(
                        ddof=1
                    )
                ),
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    # Keep a fixed model order for reproducible reporting.
    model_order = [
        "MajorityBaseline",
        "LogisticRegression",
        "LinearSVM",
        "RandomForest",
    ]

    summary_df["Model"] = pd.Categorical(
        summary_df["Model"],
        categories=model_order,
        ordered=True,
    )

    summary_df = (
        summary_df
        .sort_values("Model")
        .reset_index(drop=True)
    )

    summary_df["Model"] = summary_df["Model"].astype(str)

    summary_df.to_csv(
        MODEL_COMPARISON_FILE,
        index=False,
    )

    # ========================================================
    # CONFUSION MATRICES
    # ========================================================

    model_names = [
        "MajorityBaseline",
        "LogisticRegression",
        "LinearSVM",
        "RandomForest",
    ]

    # One figure per model, rather than subplots.
    # This avoids overcrowding and produces clean
    # dissertation-ready figures.

    for model_name in model_names:

        subset = predictions_df[
            predictions_df[
                "Model"
            ]
            == model_name
        ]

        if subset.empty:
            continue

        y_true = (
            subset[
                "TrueLabel"
            ].to_numpy()
        )

        y_pred = (
            subset[
                "PredictedLabel"
            ].to_numpy()
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[
                0,
                1,
            ],
        )

        fig, ax = plt.subplots(
            figsize=(
                5,
                4,
            )
        )

        image = ax.imshow(
            cm
        )

        ax.set_xticks(
            [
                0,
                1,
            ]
        )

        ax.set_yticks(
            [
                0,
                1,
            ]
        )

        ax.set_xticklabels(
            HOST_CLASSES
        )

        ax.set_yticklabels(
            HOST_CLASSES
        )

        ax.set_xlabel(
            "Predicted Host Class"
        )

        ax.set_ylabel(
            "True Host Class"
        )

        ax.set_title(
            "Leave-One-Virus-Out: "
            f"{model_name}"
        )

        for i in range(
            cm.shape[0]
        ):

            for j in range(
                cm.shape[1]
            ):

                ax.text(
                    j,
                    i,
                    int(
                        cm[i, j]
                    ),
                    ha="center",
                    va="center",
                )

        fig.colorbar(
            image,
            ax=ax,
        )

        output_path = (
            RESULTS_DIR
            / (
                "leave_one_virus_out_"
                f"{model_name}_confusion_matrix.png"
            )
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(
            fig
        )

    # --------------------------------------------------------
    # Combined legacy-compatible figure
    # --------------------------------------------------------

    # Create a compact single figure showing all four
    # matrices using the same underlying data.
    # This is supplementary; individual files above are
    # the preferred dissertation figures.

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(
            10,
            8,
        ),
    )

    for ax, model_name in zip(
        axes.ravel(),
        model_names,
    ):

        subset = predictions_df[
            predictions_df[
                "Model"
            ]
            == model_name
        ]

        y_true = (
            subset[
                "TrueLabel"
            ].to_numpy()
        )

        y_pred = (
            subset[
                "PredictedLabel"
            ].to_numpy()
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[
                0,
                1,
            ],
        )

        image = ax.imshow(
            cm
        )

        ax.set_xticks(
            [
                0,
                1,
            ]
        )

        ax.set_yticks(
            [
                0,
                1,
            ]
        )

        ax.set_xticklabels(
            HOST_CLASSES
        )

        ax.set_yticklabels(
            HOST_CLASSES
        )

        ax.set_xlabel(
            "Predicted"
        )

        ax.set_ylabel(
            "True"
        )

        ax.set_title(
            model_name
        )

        for i in range(
            2
        ):

            for j in range(
                2
            ):

                ax.text(
                    j,
                    i,
                    int(
                        cm[i, j]
                    ),
                    ha="center",
                    va="center",
                )

    fig.suptitle(
        "Leave-One-Virus-Out Generalisation"
    )

    fig.tight_layout()

    fig.savefig(
        CONFUSION_MATRIX_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    # ========================================================
    # REPORT
    # ========================================================

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as handle:

        handle.write(
            "COMP702 Stage 10 - "
            "Leave-One-Virus-Out Generalisation\n"
        )

        handle.write(
            "=" * 72
            + "\n\n"
        )

        handle.write(
            "Evaluation boundary\n"
        )

        handle.write(
            "-------------------\n"
        )

        handle.write(
            "Only Train + Validation embeddings "
            "were used for this analysis.\n"
        )

        handle.write(
            "The official Stage 09 TEST set was "
            "completely excluded.\n\n"
        )

        handle.write(
            f"Development records: "
            f"{len(development_meta)}\n"
        )

        handle.write(
            f"Virus taxa evaluated: "
            f"{len(virus_taxa)}\n\n"
        )

        handle.write(
            "Host classes:\n"
        )

        for host_class in HOST_CLASSES:

            count = int(
                (
                    development_meta[
                        "HostClass"
                    ]
                    == host_class
                ).sum()
            )

            handle.write(
                f"  {host_class}: "
                f"{count}\n"
            )

        handle.write(
            "\n"
        )

        handle.write(
            "Encoding:\n"
        )

        handle.write(
            "  aves = 0\n"
        )

        handle.write(
            "  mammalia = 1 "
            "(positive class for ROC-AUC)\n\n"
        )

        handle.write(
            "Models:\n"
        )

        handle.write(
            "  MajorityBaseline\n"
        )

        handle.write(
            "  LogisticRegression\n"
        )

        handle.write(
            "  LinearSVM\n"
        )

        handle.write(
            "  RandomForest\n\n"
        )

        handle.write(
            "Mean leave-one-virus-out performance:\n"
        )

        handle.write(
            "-" * 72
            + "\n"
        )

        handle.write(
            summary_df.to_string(
                index=False
            )
        )

        handle.write(
            "\n\n"
        )

        handle.write(
            "Interpretation note:\n"
        )

        handle.write(
            "Leave-one-virus-out evaluation tests "
            "generalisation of the frozen genomic representations "
            "to a virus taxon that is absent from classifier training. "
            "Performance can therefore be lower "
            "than ordinary accession-level "
            "random-split evaluation.\n"
        )

        handle.write(
            "This analysis is intentionally "
            "reported separately from the official "
            "Stage 09 test evaluation.\n"
        )

    # ========================================================
    # FINAL LOG
    # ========================================================

    logger.info(
        "=" * 72
    )

    logger.info(
        "LEAVE-ONE-VIRUS-OUT GENERALISATION COMPLETE"
    )

    logger.info(
        "=" * 72
    )

    logger.info(
        "Development records: %d",
        len(development_meta),
    )

    logger.info(
        "Virus taxa evaluated: %d",
        len(virus_taxa),
    )

    logger.info(
        "Official Stage 09 test set: NOT USED"
    )

    logger.info(
        "Final model comparison:"
    )

    logger.info(
        "\n%s",
        summary_df.to_string(
            index=False
        ),
    )

    logger.info(
        "Saved: %s",
        FOLD_METRICS_FILE,
    )

    logger.info(
        "Saved: %s",
        PER_VIRUS_FILE,
    )

    logger.info(
        "Saved: %s",
        PREDICTIONS_FILE,
    )

    logger.info(
        "Saved: %s",
        MODEL_COMPARISON_FILE,
    )

    logger.info(
        "Saved: %s",
        CONFUSION_MATRIX_FILE,
    )

    logger.info(
        "Saved: %s",
        REPORT_FILE,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_evaluation()
