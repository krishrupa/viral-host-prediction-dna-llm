#!/usr/bin/env python3

"""
STAGE 06 - FROZEN EMBEDDING BASELINE MODELS

Frozen genomic-language-model representations are evaluated using
classical machine-learning classifiers.

Models:
    1. Majority-class baseline
    2. Logistic Regression
    3. Linear SVM
    4. Random Forest

The embeddings generated in Stage 05 remain completely frozen.

Experimental protocol:
    - Train split: model fitting
    - Validation split: model selection
    - Test split: final evaluation only
    - Balanced Accuracy is the primary model-selection metric
    - Macro F1 and ROC-AUC are reported as complementary metrics

Target:
    HostClass

Classes:
    aves
    mammalia

Outputs:
    Results/Metrics/baseline_validation_metrics.csv
    Results/Metrics/baseline_test_metrics.csv
    Results/Metrics/baseline_model_comparison.csv

    Predictions/Baseline/
    Results/Confusion_Matrices/
    Results/ROC/

    Logs/06_baseline_models.log
"""

import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

warnings.filterwarnings("ignore")


# ======================================================================
# PROJECT PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMBEDDING_DIR = (
    PROJECT_ROOT
    / "Data"
    / "Final"
    / "Embeddings"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "Results"
    / "Metrics"
)

CONFUSION_DIR = (
    PROJECT_ROOT
    / "Results"
    / "Confusion_Matrices"
)

ROC_DIR = (
    PROJECT_ROOT
    / "Results"
    / "ROC"
)

PREDICTION_DIR = (
    PROJECT_ROOT
    / "Predictions"
    / "Baseline"
)

LOG_DIR = (
    PROJECT_ROOT
    / "Logs"
)

for directory in [
    METRICS_DIR,
    CONFUSION_DIR,
    ROC_DIR,
    PREDICTION_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


LOG_FILE = (
    LOG_DIR
    / "06_baseline_models.log"
)


# ======================================================================
# EXPERIMENT CONFIGURATION
# ======================================================================

RANDOM_STATE = 42

CLASS_NAMES = [
    "aves",
    "mammalia",
]

CLASS_TO_ID = {
    "aves": 0,
    "mammalia": 1,
}


# ======================================================================
# LOGGING
# ======================================================================

def log(message=""):

    print(message)

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            message
            + "\n"
        )


# ======================================================================
# LOAD EMBEDDINGS AND METADATA
# ======================================================================

def load_split(split_name):

    embedding_path = (
        EMBEDDING_DIR
        / f"{split_name}_embeddings.npy"
    )

    metadata_path = (
        EMBEDDING_DIR
        / f"{split_name}_embedding_metadata.csv"
    )

    if not embedding_path.exists():

        raise FileNotFoundError(
            f"Embedding file not found:\n"
            f"{embedding_path}"
        )

    if not metadata_path.exists():

        raise FileNotFoundError(
            f"Metadata file not found:\n"
            f"{metadata_path}"
        )

    X = np.load(
        embedding_path
    )

    metadata = pd.read_csv(
        metadata_path
    )

    # Stage 05 uses the generic accession field name "Accession".
    # Stage 06 uses NCBIAccession internally. Normalise the schema here
    # so the baseline consumes the Stage 05 output without changing the
    # experimental data or methodology.
    if "NCBIAccession" not in metadata.columns and "Accession" in metadata.columns:
        metadata = metadata.rename(columns={"Accession": "NCBIAccession"})

    if len(X) != len(metadata):

        raise ValueError(
            f"{split_name}: "
            f"embedding/metadata row mismatch."
        )

    required_columns = [
        "NCBIAccession",
        "HostClass",
        "VirusNCBITaxID",
        "VirusScientificName",
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:

        raise ValueError(
            f"{split_name}: missing columns "
            f"{missing}"
        )

    host_classes = (
        metadata["HostClass"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    invalid_classes = sorted(
        set(host_classes)
        - set(CLASS_TO_ID)
    )

    if invalid_classes:

        raise ValueError(
            f"{split_name}: unexpected host classes "
            f"{invalid_classes}"
        )

    y = (
        host_classes
        .map(CLASS_TO_ID)
        .to_numpy(
            dtype=np.int64
        )
    )

    return (
        X.astype(np.float32),
        y,
        metadata,
    )


# ======================================================================
# VALIDATE INPUT DATA
# ======================================================================

def validate_split(
    split_name,
    X,
    y,
    metadata,
):

    log("")
    log(
        f"VALIDATING {split_name.upper()} DATA"
    )

    log(
        f"Records:            {len(X):,}"
    )

    log(
        f"Embedding dimension: {X.shape[1]:,}"
    )

    log(
        f"Aves:               {(y == 0).sum():,}"
    )

    log(
        f"Mammalia:           {(y == 1).sum():,}"
    )

    if not np.isfinite(X).all():

        raise ValueError(
            f"{split_name}: NaN or Inf detected."
        )

    if len(np.unique(y)) != 2:

        raise ValueError(
            f"{split_name}: both host classes "
            f"are required."
        )

    if metadata[
        "NCBIAccession"
    ].duplicated().any():

        raise ValueError(
            f"{split_name}: duplicate accessions."
        )

    log(
        f"{split_name}: PASS"
    )


# ======================================================================
# METRICS
# ======================================================================

def calculate_metrics(
    y_true,
    y_pred,
    probabilities=None,
):

    result = {
        "Accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "BalancedAccuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),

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
    }

    if probabilities is not None:

        try:

            result["ROC_AUC"] = roc_auc_score(
                y_true,
                probabilities,
            )

        except ValueError:

            result["ROC_AUC"] = np.nan

    else:

        result["ROC_AUC"] = np.nan

    return result


# ======================================================================
# MODEL DEFINITIONS
# ======================================================================

def create_models():

    models = {}

    # ------------------------------------------------------------------
    # LOGISTIC REGRESSION
    # ------------------------------------------------------------------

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
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # LINEAR SVM
    # ------------------------------------------------------------------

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
                SVC(
                    kernel="linear",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # RANDOM FOREST
    # ------------------------------------------------------------------

    models[
        "RandomForest"
    ] = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return models


# ======================================================================
# MAJORITY BASELINE
# ======================================================================

def majority_baseline(
    y_train,
    y_validation,
    y_test,
):

    majority_class = int(
        np.bincount(
            y_train
        ).argmax()
    )

    validation_pred = np.full(
        len(y_validation),
        majority_class,
        dtype=np.int64,
    )

    test_pred = np.full(
        len(y_test),
        majority_class,
        dtype=np.int64,
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_pred,
    )

    test_metrics = calculate_metrics(
        y_test,
        test_pred,
    )

    validation_metrics[
        "Model"
    ] = "MajorityBaseline"

    test_metrics[
        "Model"
    ] = "MajorityBaseline"

    return (
        validation_metrics,
        test_metrics,
        validation_pred,
        test_pred,
        majority_class,
    )


# ======================================================================
# TRAIN AND EVALUATE MODEL
# ======================================================================

def train_and_evaluate(
    model_name,
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
):

    log("")
    log("=" * 70)
    log(
        f"TRAINING: {model_name}"
    )
    log("=" * 70)

    start_time = datetime.now()

    model.fit(
        X_train,
        y_train,
    )

    training_time = (
        datetime.now()
        - start_time
    )

    log(
        f"Training time: {training_time}"
    )

    # ------------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------------

    validation_pred = model.predict(
        X_validation
    )

    validation_probability = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_pred,
        validation_probability,
    )

    validation_metrics[
        "Model"
    ] = model_name

    # ------------------------------------------------------------------
    # TEST
    # ------------------------------------------------------------------

    test_pred = model.predict(
        X_test
    )

    test_probability = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    test_metrics = calculate_metrics(
        y_test,
        test_pred,
        test_probability,
    )

    test_metrics[
        "Model"
    ] = model_name

    # ------------------------------------------------------------------
    # REPORT
    # ------------------------------------------------------------------

    log("")
    log("Validation:")

    for metric, value in validation_metrics.items():

        if metric != "Model":

            log(
                f"  {metric}: "
                f"{value:.4f}"
            )

    log("")
    log("Test:")

    for metric, value in test_metrics.items():

        if metric != "Model":

            log(
                f"  {metric}: "
                f"{value:.4f}"
            )

    return (
        validation_metrics,
        test_metrics,
        validation_pred,
        test_pred,
        validation_probability,
        test_probability,
        training_time.total_seconds(),
    )


# ======================================================================
# SAVE PREDICTIONS
# ======================================================================

def save_predictions(
    model_name,
    split_name,
    metadata,
    y_true,
    y_pred,
    probabilities=None,
):

    output = metadata.copy()

    output[
        "TrueClassID"
    ] = y_true

    output[
        "TrueHostClass"
    ] = [
        CLASS_NAMES[value]
        for value in y_true
    ]

    output[
        "PredictedClassID"
    ] = y_pred

    output[
        "PredictedHostClass"
    ] = [
        CLASS_NAMES[value]
        for value in y_pred
    ]

    if probabilities is not None:

        output[
            "Probability_Mammalia"
        ] = probabilities

        output[
            "Probability_Aves"
        ] = (
            1.0
            - probabilities
        )

    output_path = (
        PREDICTION_DIR
        / f"{model_name}_{split_name}_predictions.csv"
    )

    output.to_csv(
        output_path,
        index=False,
    )

    return output_path


# ======================================================================
# SAVE CONFUSION MATRIX
# ======================================================================

def save_confusion_matrix(
    model_name,
    y_true,
    y_pred,
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    result = pd.DataFrame(
        matrix,
        index=[
            "True_aves",
            "True_mammalia",
        ],
        columns=[
            "Predicted_aves",
            "Predicted_mammalia",
        ],
    )

    output_path = (
        CONFUSION_DIR
        / f"{model_name}_test_confusion_matrix.csv"
    )

    result.to_csv(
        output_path
    )

    return output_path


# ======================================================================
# SAVE ROC DATA
# ======================================================================

def save_roc_data(
    model_name,
    y_true,
    probabilities,
):

    if probabilities is None:

        return None

    false_positive_rate, true_positive_rate, thresholds = (
        roc_curve(
            y_true,
            probabilities,
        )
    )

    result = pd.DataFrame(
        {
            "FalsePositiveRate":
                false_positive_rate,

            "TruePositiveRate":
                true_positive_rate,

            "Threshold":
                thresholds,
        }
    )

    output_path = (
        ROC_DIR
        / f"{model_name}_test_roc.csv"
    )

    result.to_csv(
        output_path,
        index=False,
    )

    return output_path


# ======================================================================
# SAVE CLASSIFICATION REPORT
# ======================================================================

def save_classification_report(
    model_name,
    y_true,
    y_pred,
):

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    output_path = (
        METRICS_DIR
        / f"{model_name}_test_classification_report.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(report)

    return output_path


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = datetime.now()

    log("")
    log("#" * 70)
    log("STAGE 06 - FROZEN EMBEDDING BASELINE MODELS")
    log("#" * 70)

    log(
        f"Project root: {PROJECT_ROOT}"
    )

    log(
        f"Started: {start_time}"
    )

    log("")
    log(
        "Target: HostClass"
    )

    log(
        "Classes: aves, mammalia"
    )

    log(
        "Primary metric: Balanced Accuracy"
    )

    # ------------------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING STAGE 05 EMBEDDINGS")
    log("=" * 70)

    (
        X_train,
        y_train,
        metadata_train,
    ) = load_split("train")

    (
        X_validation,
        y_validation,
        metadata_validation,
    ) = load_split("validation")

    (
        X_test,
        y_test,
        metadata_test,
    ) = load_split("test")

    # ------------------------------------------------------------------
    # VALIDATE DATA
    # ------------------------------------------------------------------

    validate_split(
        "train",
        X_train,
        y_train,
        metadata_train,
    )

    validate_split(
        "validation",
        X_validation,
        y_validation,
        metadata_validation,
    )

    validate_split(
        "test",
        X_test,
        y_test,
        metadata_test,
    )

    # ------------------------------------------------------------------
    # VERIFY EMBEDDING DIMENSIONS
    # ------------------------------------------------------------------

    dimensions = {
        X_train.shape[1],
        X_validation.shape[1],
        X_test.shape[1],
    }

    if len(dimensions) != 1:

        raise ValueError(
            "Embedding dimensions differ between splits."
        )

    embedding_dimension = (
        X_train.shape[1]
    )

    log("")
    log(
        f"Embedding dimension: "
        f"{embedding_dimension}"
    )

    # ------------------------------------------------------------------
    # MODELS
    # ------------------------------------------------------------------

    models = create_models()

    log("")
    log("=" * 70)
    log("CLASSICAL BASELINE MODELS")
    log("=" * 70)

    log(
        "1. MajorityBaseline"
    )

    log(
        "2. LogisticRegression"
    )

    log(
        "3. LinearSVM"
    )

    log(
        "4. RandomForest"
    )

    # ------------------------------------------------------------------
    # RESULT STORAGE
    # ------------------------------------------------------------------

    validation_results = []

    test_results = []

    # ------------------------------------------------------------------
    # MAJORITY BASELINE
    # ------------------------------------------------------------------

    (
        majority_validation_metrics,
        majority_test_metrics,
        majority_validation_pred,
        majority_test_pred,
        majority_class,
    ) = majority_baseline(
        y_train,
        y_validation,
        y_test,
    )

    validation_results.append(
        majority_validation_metrics
    )

    test_results.append(
        majority_test_metrics
    )

    log("")
    log("=" * 70)
    log("MAJORITY-CLASS BASELINE")
    log("=" * 70)

    log(
        f"Majority class: "
        f"{CLASS_NAMES[majority_class]}"
    )

    log(
        f"Validation Balanced Accuracy: "
        f"{majority_validation_metrics['BalancedAccuracy']:.4f}"
    )

    log(
        f"Test Balanced Accuracy: "
        f"{majority_test_metrics['BalancedAccuracy']:.4f}"
    )

    save_predictions(
        "MajorityBaseline",
        "validation",
        metadata_validation,
        y_validation,
        majority_validation_pred,
    )

    save_predictions(
        "MajorityBaseline",
        "test",
        metadata_test,
        y_test,
        majority_test_pred,
    )

    save_confusion_matrix(
        "MajorityBaseline",
        y_test,
        majority_test_pred,
    )

    save_classification_report(
        "MajorityBaseline",
        y_test,
        majority_test_pred,
    )

    # ------------------------------------------------------------------
    # CLASSICAL MODELS
    # ------------------------------------------------------------------

    for model_name, model in models.items():

        (
            validation_metrics,
            test_metrics,
            validation_pred,
            test_pred,
            validation_probability,
            test_probability,
            training_seconds,
        ) = train_and_evaluate(
            model_name,
            model,
            X_train,
            y_train,
            X_validation,
            y_validation,
            X_test,
            y_test,
        )

        validation_metrics[
            "TrainingTimeSeconds"
        ] = training_seconds

        test_metrics[
            "TrainingTimeSeconds"
        ] = training_seconds

        validation_results.append(
            validation_metrics
        )

        test_results.append(
            test_metrics
        )

        save_predictions(
            model_name,
            "validation",
            metadata_validation,
            y_validation,
            validation_pred,
            validation_probability,
        )

        save_predictions(
            model_name,
            "test",
            metadata_test,
            y_test,
            test_pred,
            test_probability,
        )

        save_confusion_matrix(
            model_name,
            y_test,
            test_pred,
        )

        save_roc_data(
            model_name,
            y_test,
            test_probability,
        )

        save_classification_report(
            model_name,
            y_test,
            test_pred,
        )

    # ------------------------------------------------------------------
    # DATAFRAME RESULTS
    # ------------------------------------------------------------------

    validation_df = pd.DataFrame(
        validation_results
    )

    test_df = pd.DataFrame(
        test_results
    )

    columns = [
        "Model",
        "Accuracy",
        "BalancedAccuracy",
        "MacroPrecision",
        "MacroRecall",
        "MacroF1",
        "ROC_AUC",
        "TrainingTimeSeconds",
    ]

    validation_df = validation_df[
        columns
    ]

    test_df = test_df[
        columns
    ]

    # ------------------------------------------------------------------
    # SAVE VALIDATION AND TEST METRICS
    # ------------------------------------------------------------------

    validation_path = (
        METRICS_DIR
        / "baseline_validation_metrics.csv"
    )

    test_path = (
        METRICS_DIR
        / "baseline_test_metrics.csv"
    )

    validation_df.to_csv(
        validation_path,
        index=False,
    )

    test_df.to_csv(
        test_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # MODEL SELECTION
    # ------------------------------------------------------------------

    ranked_validation = (
        validation_df
        .sort_values(
            [
                "BalancedAccuracy",
                "MacroF1",
                "ROC_AUC",
            ],
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    ranked_validation[
        "ValidationRank"
    ] = np.arange(
        1,
        len(ranked_validation) + 1,
    )

    best_model = (
        ranked_validation.iloc[0]["Model"]
    )

    best_validation_score = (
        ranked_validation.iloc[0][
            "BalancedAccuracy"
        ]
    )

    # ------------------------------------------------------------------
    # COMPARISON TABLE
    # ------------------------------------------------------------------

    comparison = ranked_validation.merge(
        test_df,
        on="Model",
        suffixes=(
            "_Validation",
            "_Test",
        ),
    )

    comparison[
        "SelectedBestFrozenModel"
    ] = (
        comparison["Model"]
        == best_model
    )

    comparison_path = (
        METRICS_DIR
        / "baseline_model_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------------

    log("")
    log("=" * 70)
    log("VALIDATION RESULTS")
    log("=" * 70)

    print(
        ranked_validation.to_string(
            index=False
        )
    )

    log("")
    log("=" * 70)
    log("TEST RESULTS")
    log("=" * 70)

    print(
        test_df
        .sort_values(
            "BalancedAccuracy",
            ascending=False,
        )
        .to_string(
            index=False
        )
    )

    log("")
    log("=" * 70)
    log("MODEL SELECTION")
    log("=" * 70)

    log(
        f"Best frozen model: {best_model}"
    )

    log(
        f"Validation Balanced Accuracy: "
        f"{best_validation_score:.4f}"
    )

    log(
        "Selection hierarchy:"
    )

    log(
        "  1. Balanced Accuracy"
    )

    log(
        "  2. Macro F1"
    )

    log(
        "  3. ROC-AUC"
    )

    log("")
    log(
        f"Validation metrics saved: "
        f"{validation_path}"
    )

    log(
        f"Test metrics saved: "
        f"{test_path}"
    )

    log(
        f"Model comparison saved: "
        f"{comparison_path}"
    )

    elapsed = (
        datetime.now()
        - start_time
    )

    log("")
    log("#" * 70)
    log("STAGE 06 COMPLETED SUCCESSFULLY")
    log("#" * 70)

    log(
        f"Total time: {elapsed}"
    )

    log("")


if __name__ == "__main__":

    main()
