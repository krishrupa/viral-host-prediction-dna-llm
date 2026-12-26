#!/usr/bin/env python3
"""
Stage 12 — Strict Whole-Genome Pooling Ablation

Purpose
-------
Controlled comparison of two deterministic genome-level pooling strategies:

1. MEAN: arithmetic mean of chunk embeddings.
2. MAX: element-wise maximum of chunk embeddings.

Everything else is held fixed:
- same Stage 04 train/validation/test splits
- same Stage 03 clean FASTA
- same frozen Mistral-DNA backbone
- same tokenizer and 510-token chunking
- same masked-mean representation within each chunk
- same Random Forest classifier and hyperparameters
- same random seed

The validation set is used only to select the pooling strategy.
The official test set is evaluated only after selection.

This is a strict ablation: there is NO supervised attention layer and
there are NO trainable pooling parameters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModel, AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

SPLITS_DIR = PROJECT_ROOT / "Data" / "Splits"
FASTA_FILE = PROJECT_ROOT / "Data" / "Intermediate" / "clean_sequences.fasta"

RESULTS_DIR = PROJECT_ROOT / "Results" / "Ablation"
EMBEDDINGS_DIR = PROJECT_ROOT / "Data" / "Final" / "Pooling_Ablation"

MODEL_NAME = "RaphaelMourad/Mistral-DNA-v1-422M-hg38"

EXPECTED_MAX_POSITION = 512
CHUNK_LENGTH = 510
EMBEDDING_DIM = 768

RANDOM_SEED = 42
RF_TREES = 500
RF_MAX_FEATURES = "sqrt"
RF_CLASS_WEIGHT = "balanced"

BOOTSTRAP_ITERATIONS = 2000

LABEL_MAP = {
    "aves": 0,
    "mammalia": 1,
}

POOLING_STRATEGIES = ("mean", "max")


# ============================================================
# LOGGING / REPRODUCIBILITY
# ============================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = RESULTS_DIR / "pooling_ablation.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# GENERAL HELPERS
# ============================================================

def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate
    raise KeyError(
        f"Could not find {description}. "
        f"Expected one of {candidates}. "
        f"Available columns: {list(dataframe.columns)}"
    )


def normalise_accession(value: object) -> str:
    value = str(value).strip()
    if "." in value:
        base, suffix = value.rsplit(".", 1)
        if suffix.isdigit():
            return base
    return value


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(
        sequence.encode("ascii")
    ).hexdigest()


def read_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}

    current_id: str | None = None
    chunks: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(chunks).upper()

                header = line[1:].strip()
                current_id = normalise_accession(header.split()[0])
                chunks = []
            else:
                chunks.append(line)

    if current_id is not None:
        sequences[current_id] = "".join(chunks).upper()

    return sequences


# ============================================================
# SPLITS
# ============================================================

def load_split(split_name: str) -> pd.DataFrame:
    path = SPLITS_DIR / f"{split_name}.csv"

    dataframe = pd.read_csv(path)

    accession_column = find_column(
        dataframe,
        [
            "Accession",
            "NCBIAccession",
            "AccessionOriginal",
            "accession",
        ],
        "accession column",
    )

    host_column = find_column(
        dataframe,
        [
            "HostClass",
            "host_class",
            "HostClassName",
        ],
        "host class column",
    )

    dataframe = dataframe.copy()

    dataframe["_accession"] = (
        dataframe[accession_column]
        .map(normalise_accession)
    )

    dataframe["_host_class"] = (
        dataframe[host_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    invalid_classes = sorted(
        set(dataframe["_host_class"]) - set(LABEL_MAP)
    )

    if invalid_classes:
        raise ValueError(
            f"{split_name} contains unexpected host classes: "
            f"{invalid_classes}"
        )

    dataframe["_label"] = (
        dataframe["_host_class"]
        .map(LABEL_MAP)
        .astype(int)
    )

    if dataframe["_accession"].duplicated().any():
        count = int(dataframe["_accession"].duplicated().sum())
        raise RuntimeError(
            f"{split_name} contains {count} duplicated accessions."
        )

    return dataframe


def validate_split_leakage(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    train_ids = set(train["_accession"])
    validation_ids = set(validation["_accession"])
    test_ids = set(test["_accession"])

    overlaps = {
        "train/validation": train_ids & validation_ids,
        "train/test": train_ids & test_ids,
        "validation/test": validation_ids & test_ids,
    }

    for name, overlap in overlaps.items():
        if overlap:
            raise RuntimeError(
                f"ACCESSION LEAKAGE in {name}: "
                f"{len(overlap)} overlapping accessions."
            )

    for name, dataframe in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        classes = set(dataframe["_host_class"])
        if classes != set(LABEL_MAP):
            raise RuntimeError(
                f"{name} does not contain both host classes: "
                f"{sorted(classes)}"
            )

    logger.info("Accession leakage check: PASS")


def validate_fasta_integrity(
    frames: dict[str, pd.DataFrame],
    sequences: dict[str, str],
) -> None:
    missing: list[tuple[str, str]] = []

    for split_name, dataframe in frames.items():
        for accession in dataframe["_accession"]:
            if accession not in sequences:
                missing.append((split_name, accession))

    if missing:
        raise RuntimeError(
            f"{len(missing)} split accessions are missing from "
            f"clean_sequences.fasta. Examples: {missing[:10]}"
        )

    for split_name, dataframe in frames.items():
        if "SequenceHash" not in dataframe.columns:
            continue

        mismatches = 0

        for _, row in dataframe.iterrows():
            accession = row["_accession"]
            expected = str(row["SequenceHash"]).strip()

            if expected:
                observed = sequence_hash(sequences[accession])
                if expected.lower() != observed.lower():
                    mismatches += 1

        if mismatches:
            raise RuntimeError(
                f"{split_name}: {mismatches} SequenceHash values "
                f"do not match FASTA."
            )

    logger.info("FASTA/metadata integrity check: PASS")


# ============================================================
# MODEL
# ============================================================

def load_frozen_backbone():
    logger.info("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
    )

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise RuntimeError(
                "Tokenizer has neither pad_token nor eos_token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    ):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    logger.info("Loading frozen Mistral-DNA model...")

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    )

    model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    model_max_position = int(
        getattr(
            model.config,
            "max_position_embeddings",
            EXPECTED_MAX_POSITION,
        )
    )

    hidden_size = int(
        getattr(model.config, "hidden_size", 0)
    )

    if model_max_position != EXPECTED_MAX_POSITION:
        raise RuntimeError(
            f"Unexpected model maximum position length: "
            f"{model_max_position}. Expected {EXPECTED_MAX_POSITION}."
        )

    if hidden_size != EMBEDDING_DIM:
        raise RuntimeError(
            f"Unexpected hidden size: {hidden_size}. "
            f"Expected {EMBEDDING_DIM}."
        )

    logger.info("Model: %s", MODEL_NAME)
    logger.info("Device: %s", device)
    logger.info("Maximum model positions: %d", model_max_position)
    logger.info("Chunk length: %d", CHUNK_LENGTH)
    logger.info("Embedding dimension: %d", hidden_size)
    logger.info("Frozen backbone: TRUE")

    if torch.cuda.is_available():
        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(
                torch.cuda.current_device()
            ),
        )

    return tokenizer, model, device


# ============================================================
# CHUNK REPRESENTATIONS
# ============================================================

def chunk_sequence(
    sequence: str,
    tokenizer,
) -> list[list[int]]:
    token_ids = tokenizer(
        sequence,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )["input_ids"]

    return [
        token_ids[start:start + CHUNK_LENGTH]
        for start in range(0, len(token_ids), CHUNK_LENGTH)
        if token_ids[start:start + CHUNK_LENGTH]
    ]


@torch.no_grad()
def encode_chunk(
    token_ids: list[int],
    tokenizer,
    model,
    device,
) -> np.ndarray:
    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones_like(
        input_ids,
        dtype=torch.long,
    )

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    hidden = outputs.last_hidden_state

    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)

    pooled = (
        (hidden * mask).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1.0)
    )

    return (
        pooled.squeeze(0)
        .float()
        .cpu()
        .numpy()
    )


def generate_chunk_representations(
    sequences: dict[str, str],
    tokenizer,
    model,
    device,
):
    chunk_embeddings: dict[str, list[np.ndarray]] = {}
    chunk_counts: dict[str, int] = {}
    token_counts: dict[str, int] = {}

    total = len(sequences)

    for index, (accession, sequence) in enumerate(
        sequences.items(),
        start=1,
    ):
        chunks = chunk_sequence(sequence, tokenizer)

        if not chunks:
            raise RuntimeError(
                f"No tokens produced for accession {accession}."
            )

        embeddings = [
            encode_chunk(
                chunk,
                tokenizer,
                model,
                device,
            )
            for chunk in chunks
        ]

        chunk_embeddings[accession] = embeddings
        chunk_counts[accession] = len(embeddings)
        token_counts[accession] = sum(
            len(chunk) for chunk in chunks
        )

        if index % 100 == 0 or index == total:
            logger.info(
                "Processed %d/%d genomes",
                index,
                total,
            )

    return (
        chunk_embeddings,
        chunk_counts,
        token_counts,
    )


# ============================================================
# GENOME-LEVEL POOLING
# ============================================================

def pool_mean(embeddings: list[np.ndarray]) -> np.ndarray:
    return np.mean(
        np.stack(embeddings, axis=0),
        axis=0,
    ).astype(np.float32)


def pool_max(embeddings: list[np.ndarray]) -> np.ndarray:
    return np.max(
        np.stack(embeddings, axis=0),
        axis=0,
    ).astype(np.float32)


def build_pooled_matrix(
    dataframe: pd.DataFrame,
    chunk_embeddings: dict[str, list[np.ndarray]],
    strategy: str,
) -> np.ndarray:
    if strategy not in POOLING_STRATEGIES:
        raise ValueError(
            f"Unknown pooling strategy: {strategy}"
        )

    vectors = []

    for accession in dataframe["_accession"]:
        embeddings = chunk_embeddings[accession]

        if strategy == "mean":
            vector = pool_mean(embeddings)
        else:
            vector = pool_max(embeddings)

        vectors.append(vector)

    matrix = np.stack(vectors, axis=0).astype(np.float32)

    if matrix.shape[1] != EMBEDDING_DIM:
        raise RuntimeError(
            f"Unexpected pooled dimension: {matrix.shape}"
        )

    return matrix


# ============================================================
# RANDOM FOREST
# ============================================================

def make_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=RF_TREES,
        max_features=RF_MAX_FEATURES,
        class_weight=RF_CLASS_WEIGHT,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def evaluate_classifier(
    classifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, object]:
    classifier.fit(x_train, y_train)

    predictions = classifier.predict(x_eval)
    probabilities = classifier.predict_proba(x_eval)[:, 1]

    return {
        "accuracy": float(
            accuracy_score(y_eval, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_eval, predictions)
        ),
        "macro_precision": float(
            precision_score(
                y_eval,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_eval,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_eval,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_eval, probabilities)
        ),
        "predictions": predictions,
        "probabilities": probabilities,
    }


# ============================================================
# BOOTSTRAP
# ============================================================

def bootstrap_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(RANDOM_SEED)

    values = {
        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "roc_auc": [],
    }

    n = len(y_true)

    for _ in range(iterations):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        y = y_true[indices]
        p = predictions[indices]
        proba = probabilities[indices]

        values["accuracy"].append(
            accuracy_score(y, p)
        )
        values["balanced_accuracy"].append(
            balanced_accuracy_score(y, p)
        )
        values["macro_f1"].append(
            f1_score(
                y,
                p,
                average="macro",
                zero_division=0,
            )
        )

        if len(np.unique(y)) == 2:
            values["roc_auc"].append(
                roc_auc_score(y, proba)
            )

    output = {}

    for metric, samples in values.items():
        if not samples:
            output[metric] = (float("nan"), float("nan"))
            continue

        output[metric] = (
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        )

    return output


# ============================================================
# VALIDATION-ONLY SELECTION
# ============================================================

def select_pooling(
    validation_results: dict[str, dict[str, object]],
) -> str:
    ranking = []

    for strategy, metrics in validation_results.items():
        ranking.append(
            (
                strategy,
                float(metrics["balanced_accuracy"]),
                float(metrics["macro_f1"]),
                float(metrics["roc_auc"]),
            )
        )

    ranking.sort(
        key=lambda item: (
            item[1],
            item[2],
            item[3],
        ),
        reverse=True,
    )

    selection = pd.DataFrame(
        ranking,
        columns=[
            "pooling",
            "validation_balanced_accuracy",
            "validation_macro_f1",
            "validation_roc_auc",
        ],
    )

    selection["selected"] = False
    selection.loc[0, "selected"] = True

    selection.to_csv(
        RESULTS_DIR / "pooling_selection.csv",
        index=False,
    )

    selected = str(ranking[0][0])

    logger.info(
        "Selected pooling from validation only: %s",
        selected.upper(),
    )
    logger.info(
        "Test set was NOT used for pooling selection."
    )

    return selected


# ============================================================
# OUTPUTS
# ============================================================

def save_metrics(
    validation_results: dict[str, dict[str, object]],
    test_results: dict[str, dict[str, object]],
) -> None:
    rows = []

    for strategy in POOLING_STRATEGIES:
        for split_name, result in [
            ("validation", validation_results[strategy]),
            ("test", test_results[strategy]),
        ]:
            rows.append(
                {
                    "pooling": strategy,
                    "split": split_name,
                    "accuracy": result["accuracy"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "macro_precision": result["macro_precision"],
                    "macro_recall": result["macro_recall"],
                    "macro_f1": result["macro_f1"],
                    "roc_auc": result["roc_auc"],
                }
            )

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "pooling_ablation_metrics.csv",
        index=False,
    )


def save_predictions(
    frames: dict[str, pd.DataFrame],
    test_results: dict[str, dict[str, object]],
) -> None:
    test = frames["test"]

    rows = []

    for index, row in test.reset_index(drop=True).iterrows():
        base = {
            "NCBIAccession": row["_accession"],
            "HostClass": row["_host_class"],
            "TrueLabel": int(row["_label"]),
        }

        for strategy in POOLING_STRATEGIES:
            result = test_results[strategy]

            rows.append(
                {
                    **base,
                    "Pooling": strategy,
                    "PredictedLabel": int(
                        result["predictions"][index]
                    ),
                    "PredictedHost": (
                        "Aves"
                        if int(result["predictions"][index]) == 0
                        else "Mammalia"
                    ),
                    "ClassProbabilityMammalia": float(
                        result["probabilities"][index]
                    ),
                }
            )

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "pooling_ablation_test_predictions.csv",
        index=False,
    )


def save_bootstrap(
    y_test: np.ndarray,
    test_results: dict[str, dict[str, object]],
) -> None:
    rows = []

    for strategy in POOLING_STRATEGIES:
        intervals = bootstrap_metrics(
            y_test,
            test_results[strategy]["predictions"],
            test_results[strategy]["probabilities"],
        )

        for metric, (lower, upper) in intervals.items():
            rows.append(
                {
                    "pooling": strategy,
                    "metric": metric,
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                }
            )

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "pooling_ablation_bootstrap_ci.csv",
        index=False,
    )


def save_mcnemar(
    y_test: np.ndarray,
    test_results: dict[str, dict[str, object]],
) -> None:
    """Exact two-sided McNemar test without external statsmodels dependency."""
    mean_predictions = np.asarray(
        test_results["mean"]["predictions"]
    )
    max_predictions = np.asarray(
        test_results["max"]["predictions"]
    )

    if len(mean_predictions) != len(max_predictions):
        raise RuntimeError(
            "Mean and max prediction lengths differ."
        )

    # Discordant pairs:
    # b = mean correct, max incorrect
    # c = mean incorrect, max correct
    mean_correct = mean_predictions == y_test
    max_correct = max_predictions == y_test

    b = int(np.sum(mean_correct & ~max_correct))
    c = int(np.sum(~mean_correct & max_correct))
    discordant = b + c

    if discordant == 0:
        p_value = 1.0
        statistic = 0.0
    else:
        # Exact two-sided McNemar p-value is the binomial probability
        # of observing a result at least as extreme as the smaller
        # discordant count under Binomial(n=discordant, p=0.5).
        import math

        lower = min(b, c)
        probability = sum(
            math.comb(discordant, k)
            for k in range(lower + 1)
        ) / (2 ** discordant)

        p_value = min(1.0, 2.0 * probability)
        statistic = float(
            (b - c) ** 2 / discordant
        )

    output = pd.DataFrame(
        [
            {
                "model_a": "mean",
                "model_b": "max",
                "b_mean_correct_max_incorrect": b,
                "c_mean_incorrect_max_correct": c,
                "discordant_pairs": discordant,
                "mcnemar_statistic": statistic,
                "p_value": p_value,
                "test": "Exact two-sided McNemar",
                "note": (
                    "Single pre-specified mean-vs-max comparison; "
                    "no multiple-comparison correction required."
                ),
            }
        ]
    )

    output.to_csv(
        RESULTS_DIR / "pooling_ablation_mcnemar.csv",
        index=False,
    )


def save_chunk_statistics(
    frames: dict[str, pd.DataFrame],
    chunk_counts: dict[str, int],
    token_counts: dict[str, int],
) -> None:
    rows = []

    for split_name, dataframe in frames.items():
        for accession in dataframe["_accession"]:
            rows.append(
                {
                    "split": split_name,
                    "NCBIAccession": accession,
                    "token_count": token_counts[accession],
                    "number_of_chunks": chunk_counts[accession],
                }
            )

    stats = pd.DataFrame(rows)

    summary = (
        stats.groupby("split")
        .agg(
            genomes=("NCBIAccession", "count"),
            median_tokens=("token_count", "median"),
            max_tokens=("token_count", "max"),
            median_chunks=("number_of_chunks", "median"),
            max_chunks=("number_of_chunks", "max"),
        )
        .reset_index()
    )

    stats.to_csv(
        RESULTS_DIR / "pooling_ablation_chunk_statistics.csv",
        index=False,
    )

    summary.to_csv(
        RESULTS_DIR / "pooling_ablation_chunk_summary.csv",
        index=False,
    )


def save_metadata(
    frames: dict[str, pd.DataFrame],
    selected_pooling: str,
    chunk_counts: dict[str, int],
) -> None:
    metadata = {
        "stage": 12,
        "experiment": "strict_mean_vs_max_pooling_ablation",
        "model": MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIM,
        "max_position_embeddings": EXPECTED_MAX_POSITION,
        "chunk_length": CHUNK_LENGTH,
        "within_chunk_pooling": "masked_mean",
        "genome_level_pooling": [
            "mean",
            "max",
        ],
        "backbone_frozen": True,
        "classifier": "RandomForest",
        "random_seed": RANDOM_SEED,
        "rf_trees": RF_TREES,
        "rf_max_features": RF_MAX_FEATURES,
        "rf_class_weight": RF_CLASS_WEIGHT,
        "validation_used_for_selection": True,
        "test_used_for_selection": False,
        "supervised_attention_used": False,
        "trainable_pooling_parameters": 0,
        "selected_pooling": selected_pooling,
        "split_sizes": {
            name: len(dataframe)
            for name, dataframe in frames.items()
        },
        "chunk_count_max": int(max(chunk_counts.values())),
    }

    with (
        RESULTS_DIR / "pooling_ablation_metadata.json"
    ).open("w", encoding="utf-8") as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )


def save_report(
    frames: dict[str, pd.DataFrame],
    validation_results: dict[str, dict[str, object]],
    test_results: dict[str, dict[str, object]],
    selected_pooling: str,
) -> None:
    lines = [
        "STAGE 12 — STRICT WHOLE-GENOME POOLING ABLATION",
        "=" * 70,
        "",
        "Purpose:",
        "Controlled comparison of deterministic mean and max pooling.",
        "",
        "Experimental controls:",
        f"Backbone: {MODEL_NAME}",
        "Backbone frozen: TRUE",
        f"Maximum model positions: {EXPECTED_MAX_POSITION}",
        f"Chunk length: {CHUNK_LENGTH}",
        "Within-chunk pooling: masked mean",
        "Genome-level strategies: mean, max",
        "Classifier: Random Forest",
        f"Random seed: {RANDOM_SEED}",
        f"RF trees: {RF_TREES}",
        f"RF max_features: {RF_MAX_FEATURES}",
        f"RF class_weight: {RF_CLASS_WEIGHT}",
        "Trainable pooling parameters: 0",
        "Supervised attention: NOT USED",
        "",
        "Split sizes:",
    ]

    for name, dataframe in frames.items():
        lines.append(f"  {name}: {len(dataframe)}")

    lines.extend(
        [
            "",
            "Validation results:",
        ]
    )

    for strategy in POOLING_STRATEGIES:
        result = validation_results[strategy]
        lines.extend(
            [
                f"  {strategy.upper()}:",
                f"    Balanced accuracy: {result['balanced_accuracy']:.4f}",
                f"    Macro F1:          {result['macro_f1']:.4f}",
                f"    ROC-AUC:            {result['roc_auc']:.4f}",
            ]
        )

    lines.extend(
        [
            "",
            f"Selected pooling: {selected_pooling.upper()}",
            "Selection boundary: validation only",
            "Official test set used for selection: NO",
            "",
            "Test results:",
        ]
    )

    for strategy in POOLING_STRATEGIES:
        result = test_results[strategy]
        lines.extend(
            [
                f"  {strategy.upper()}:",
                f"    Accuracy:           {result['accuracy']:.4f}",
                f"    Balanced accuracy:  {result['balanced_accuracy']:.4f}",
                f"    Macro precision:    {result['macro_precision']:.4f}",
                f"    Macro recall:       {result['macro_recall']:.4f}",
                f"    Macro F1:            {result['macro_f1']:.4f}",
                f"    ROC-AUC:             {result['roc_auc']:.4f}",
            ]
        )

    lines.extend(
        [
            "",
            "Interpretation boundary:",
            "Mean and max differ only in deterministic genome-level pooling.",
            "No supervised pooling parameters are introduced.",
            "The official test set remains held out until after validation-based selection.",
        ]
    )

    (RESULTS_DIR / "pooling_ablation_report.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    start_time = time.time()

    set_seed()

    logger.info("=" * 70)
    logger.info("STAGE 12 — STRICT WHOLE-GENOME POOLING ABLATION")
    logger.info("=" * 70)
    logger.info("Project root: %s", PROJECT_ROOT)

    frames = {
        "train": load_split("train"),
        "validation": load_split("validation"),
        "test": load_split("test"),
    }

    for name, dataframe in frames.items():
        logger.info("%s: %d", name.capitalize(), len(dataframe))

    validate_split_leakage(
        frames["train"],
        frames["validation"],
        frames["test"],
    )

    logger.info("Loading FASTA...")
    sequences = read_fasta(FASTA_FILE)
    logger.info("FASTA sequences: %d", len(sequences))

    validate_fasta_integrity(
        frames,
        sequences,
    )

    tokenizer, model, device = load_frozen_backbone()

    # The sequence dictionary is deliberately restricted to the experiment
    # accessions; stale FASTA/cache records cannot enter the experiment.
    required_accessions = set().union(
        *[
            set(dataframe["_accession"])
            for dataframe in frames.values()
        ]
    )

    authorised_sequences = {
        accession: sequences[accession]
        for accession in required_accessions
    }

    logger.info(
        "Generating chunk representations..."
    )

    (
        chunk_embeddings,
        chunk_counts,
        token_counts,
    ) = generate_chunk_representations(
        authorised_sequences,
        tokenizer,
        model,
        device,
    )

    save_chunk_statistics(
        frames,
        chunk_counts,
        token_counts,
    )

    # Explicitly materialise the two identical-control representations.
    pooled = {}

    for strategy in POOLING_STRATEGIES:
        logger.info(
            "Building %s genome-level embeddings...",
            strategy.upper(),
        )

        pooled[strategy] = {
            split_name: build_pooled_matrix(
                dataframe,
                chunk_embeddings,
                strategy,
            )
            for split_name, dataframe in frames.items()
        }

        for split_name, matrix in pooled[strategy].items():
            np.save(
                EMBEDDINGS_DIR
                / f"{strategy}_{split_name}_embeddings.npy",
                matrix,
            )

    y_train = frames["train"]["_label"].to_numpy()
    y_validation = frames["validation"]["_label"].to_numpy()
    y_test = frames["test"]["_label"].to_numpy()

    validation_results = {}
    test_results = {}

    # Validation is used for comparing pooling strategies.
    for strategy in POOLING_STRATEGIES:
        logger.info(
            "Evaluating %s pooling on validation...",
            strategy,
        )

        classifier = make_classifier()

        validation_results[strategy] = evaluate_classifier(
            classifier,
            pooled[strategy]["train"],
            y_train,
            pooled[strategy]["validation"],
            y_validation,
        )

    selected_pooling = select_pooling(
        validation_results
    )

    # The test set is now evaluated exactly once per strategy, after selection.
    for strategy in POOLING_STRATEGIES:
        logger.info(
            "Evaluating %s pooling on test...",
            strategy,
        )

        classifier = make_classifier()

        test_results[strategy] = evaluate_classifier(
            classifier,
            pooled[strategy]["train"],
            y_train,
            pooled[strategy]["test"],
            y_test,
        )

    save_metrics(
        validation_results,
        test_results,
    )

    save_predictions(
        frames,
        test_results,
    )

    save_bootstrap(
        y_test,
        test_results,
    )

    save_mcnemar(
        y_test,
        test_results,
    )

    save_metadata(
        frames,
        selected_pooling,
        chunk_counts,
    )

    save_report(
        frames,
        validation_results,
        test_results,
        selected_pooling,
    )

    runtime_minutes = (
        time.time() - start_time
    ) / 60.0

    logger.info("=" * 70)
    logger.info("STRICT POOLING ABLATION COMPLETE")
    logger.info("=" * 70)
    logger.info(
        "Selected pooling from validation: %s",
        selected_pooling.upper(),
    )
    logger.info(
        "Test set remained untouched for selection: TRUE"
    )
    logger.info(
        "Results directory: %s",
        RESULTS_DIR,
    )
    logger.info(
        "Main experiment results were NOT overwritten."
    )
    logger.info(
        "Runtime: %.2f minutes",
        runtime_minutes,
    )


if __name__ == "__main__":
    main()
