#!/usr/bin/env python3

"""
COMP702 Stage 11 - New Viral Sequence Host Prediction

Inference pipeline:

    FASTA
      ↓
    Stage 03-compatible normalisation
      ↓
    Stage 03-compatible sequence QC
      ↓
    510-token chunking
      ↓
    masked mean within each chunk
      ↓
    MAX pooling across genome chunks
      ↓
    768-dimensional genome embedding
      ↓
    Random Forest classifier reconstructed from Stage 06 training embeddings
      ↓
    Aves / Mammalia prediction

This script performs inference only.
The new sequence is NEVER used for classifier training.

The classifier is reconstructed using the Stage 06
training embeddings only.
"""

from pathlib import Path
import argparse
import hashlib
import json
import logging
import re

import numpy as np
import pandas as pd
import torch

from Bio import SeqIO
from transformers import AutoTokenizer, AutoModel

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

MODEL_NAME = (
    "RaphaelMourad/Mistral-DNA-v1-422M-hg38"
)

CHUNK_SIZE = 510
EMBEDDING_DIM = 768

MIN_LENGTH = 100
MAX_LENGTH = 1_000_000
MAX_AMBIGUOUS_FRACTION = 0.02

VALID_BASES = set("ACGTN")

IUPAC_AMBIGUOUS = set(
    "RYSWKMBDHV"
)

RANDOM_STATE = 42

HOST_LABELS = {
    0: "Aves",
    1: "Mammalia",
}

DEFAULT_CLASSIFIER = "RandomForest"


# ============================================================
# DIRECTORIES
# ============================================================

# Stage 05 final outputs used by Stage 06.
# Keep these paths aligned with the actual final implementation.
EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "Data"
    / "Final"
    / "Embeddings"
)

TRAIN_EMBEDDINGS = (
    EMBEDDINGS_DIR
    / "train_embeddings.npy"
)

TRAIN_METADATA = (
    EMBEDDINGS_DIR
    / "train_embedding_metadata.csv"
)

PREDICTION_DIR = (
    PROJECT_ROOT
    / "Predictions"
    / "NewSequence"
)

LOG_DIR = (
    PROJECT_ROOT
    / "Logs"
)

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOGGING
# ============================================================

LOG_FILE = (
    LOG_DIR
    / "11_new_sequence_prediction.log"
)

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    ),
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# STAGE 03 NORMALISATION
# ============================================================

def normalise_sequence(sequence):
    """
    Match Stage 03 sequence normalisation exactly.

    Operations:
        - convert to uppercase
        - remove whitespace
        - remove '-'
        - remove '.'
    """

    sequence = str(
        sequence
    ).upper()

    sequence = re.sub(
        r"\s+",
        "",
        sequence,
    )

    sequence = sequence.replace(
        "-",
        "",
    )

    sequence = sequence.replace(
        ".",
        "",
    )

    return sequence


# ============================================================
# SEQUENCE HASH
# ============================================================

def sequence_hash(sequence):
    """
    SHA-256 hash of the normalised sequence.

    This is useful for reproducibility and auditability.
    """

    return hashlib.sha256(
        sequence.encode("ascii")
    ).hexdigest()


# ============================================================
# STAGE 03-COMPATIBLE QC
# ============================================================

def sequence_qc(sequence):
    """
    Reproduce the Stage 03 QC rules exactly.

    Invalid:
        Characters outside ACGTN and IUPAC ambiguity codes.

    Ambiguous:
        N plus IUPAC ambiguity codes.

    Pass criteria:
        100 <= length <= 1,000,000
        no invalid characters
        ambiguous fraction <= 0.02
    """

    if not sequence:

        return {
            "passed": False,
            "reason": "empty_sequence",
            "length": 0,
            "ambiguous_count": 0,
            "invalid_count": 0,
            "ambiguous_fraction": 1.0,
            "invalid_fraction": 0.0,
        }

    length = len(
        sequence
    )

    invalid = sum(
        1
        for base in sequence
        if (
            base not in VALID_BASES
            and base not in IUPAC_AMBIGUOUS
        )
    )

    ambiguous = sum(
        1
        for base in sequence
        if (
            base == "N"
            or base in IUPAC_AMBIGUOUS
        )
    )

    invalid_fraction = (
        invalid / length
    )

    ambiguous_fraction = (
        ambiguous / length
    )

    if length < MIN_LENGTH:

        return {
            "passed": False,
            "reason": "too_short",
            "length": length,
            "ambiguous_count": ambiguous,
            "invalid_count": invalid,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_fraction": invalid_fraction,
        }

    if length > MAX_LENGTH:

        return {
            "passed": False,
            "reason": "too_long",
            "length": length,
            "ambiguous_count": ambiguous,
            "invalid_count": invalid,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_fraction": invalid_fraction,
        }

    if invalid > 0:

        return {
            "passed": False,
            "reason": "invalid_nucleotide",
            "length": length,
            "ambiguous_count": ambiguous,
            "invalid_count": invalid,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_fraction": invalid_fraction,
        }

    if (
        ambiguous_fraction
        > MAX_AMBIGUOUS_FRACTION
    ):

        return {
            "passed": False,
            "reason": "too_many_ambiguous_bases",
            "length": length,
            "ambiguous_count": ambiguous,
            "invalid_count": invalid,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_fraction": invalid_fraction,
        }

    return {
        "passed": True,
        "reason": "passed",
        "length": length,
        "ambiguous_count": ambiguous,
        "invalid_count": invalid,
        "ambiguous_fraction": ambiguous_fraction,
        "invalid_fraction": invalid_fraction,
    }


# ============================================================
# FASTA LOADING
# ============================================================

def load_fasta(fasta_path):

    fasta_path = Path(
        fasta_path
    )

    if not fasta_path.exists():

        raise FileNotFoundError(
            f"FASTA file not found: "
            f"{fasta_path}"
        )

    records = list(
        SeqIO.parse(
            str(fasta_path),
            "fasta",
        )
    )

    if len(records) == 0:

        raise ValueError(
            "No FASTA records were found."
        )

    if len(records) > 1:

        raise ValueError(
            "The inference pipeline expects "
            "one viral genome per FASTA file. "
            f"Found {len(records)} records."
        )

    record = records[0]

    sequence = normalise_sequence(
        record.seq
    )

    qc = sequence_qc(
        sequence
    )

    qc["sequence_id"] = (
        record.id
    )

    qc["sequence_hash"] = (
        sequence_hash(sequence)
    )

    if not qc["passed"]:

        raise ValueError(
            "Sequence failed Stage 03-compatible QC: "
            f"{qc['reason']}; "
            f"length={qc['length']}; "
            f"ambiguous_fraction="
            f"{qc['ambiguous_fraction']:.6f}; "
            f"invalid_fraction="
            f"{qc['invalid_fraction']:.6f}"
        )

    return (
        record.id,
        sequence,
        qc,
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_backbone():

    logger.info(
        "Loading tokenizer: %s",
        MODEL_NAME,
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
        )
    )

    logger.info(
        "Loading genomic backbone."
    )

    model = (
        AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
        )
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    logger.info(
        "Backbone loaded on %s.",
        DEVICE,
    )

    return (
        tokenizer,
        model,
    )


# ============================================================
# TOKENISATION AND CHUNKING
# ============================================================

def tokenize_chunks(
    sequence,
    tokenizer,
):

    encoded = tokenizer(
        sequence,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=True,
    )

    input_ids = encoded[
        "input_ids"
    ]

    attention_mask = encoded[
        "attention_mask"
    ]

    if len(input_ids) == 0:

        raise ValueError(
            "Tokenizer produced zero tokens."
        )

    chunks = []

    for start in range(
        0,
        len(input_ids),
        CHUNK_SIZE,
    ):

        end = min(
            start + CHUNK_SIZE,
            len(input_ids),
        )

        chunks.append(
            (
                input_ids[start:end],
                attention_mask[start:end],
            )
        )

    return chunks


# ============================================================
# MASKED MEAN POOLING
# ============================================================

def masked_mean_pool(
    hidden_states,
    attention_mask,
):

    mask = (
        attention_mask
        .unsqueeze(-1)
        .expand_as(hidden_states)
        .float()
    )

    summed = (
        hidden_states * mask
    ).sum(
        dim=1
    )

    counts = (
        mask.sum(
            dim=1
        )
        .clamp(min=1e-9)
    )

    return (
        summed / counts
    )


# ============================================================
# GENOME EMBEDDING
# ============================================================

@torch.no_grad()
def generate_genome_embedding(
    sequence,
    tokenizer,
    model,
):

    chunks = tokenize_chunks(
        sequence,
        tokenizer,
    )

    logger.info(
        "Number of 510-token chunks: %d",
        len(chunks),
    )

    chunk_embeddings = []

    for index, (
        input_ids,
        attention_mask,
    ) in enumerate(chunks):

        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=DEVICE,
        )

        mask_tensor = torch.tensor(
            [attention_mask],
            dtype=torch.long,
            device=DEVICE,
        )

        outputs = model(
            input_ids=input_tensor,
            attention_mask=mask_tensor,
        )

        hidden_states = (
            outputs.last_hidden_state
        )

        pooled = masked_mean_pool(
            hidden_states,
            mask_tensor,
        )

        embedding = (
            pooled[0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        chunk_embeddings.append(
            embedding
        )

        logger.info(
            "Chunk %d/%d processed.",
            index + 1,
            len(chunks),
        )

    chunk_embeddings = np.asarray(
        chunk_embeddings,
        dtype=np.float32,
    )

    if chunk_embeddings.shape[1] != EMBEDDING_DIM:

        raise ValueError(
            "Unexpected embedding dimension: "
            f"{chunk_embeddings.shape[1]} "
            f"(expected {EMBEDDING_DIM})"
        )

    # IMPORTANT:
    # This matches the current Stage 05 MAX-pooling
    # frozen embedding pipeline.
    genome_embedding = np.max(
        chunk_embeddings,
        axis=0,
    )

    genome_embedding = (
        genome_embedding
        .astype(np.float32)
    )

    return (
        genome_embedding,
        chunk_embeddings,
    )


# ============================================================
# TRAINING DATA
# ============================================================

def load_training_data():

    if not TRAIN_EMBEDDINGS.exists():

        raise FileNotFoundError(
            f"Missing training embeddings:\n"
            f"{TRAIN_EMBEDDINGS}"
        )

    if not TRAIN_METADATA.exists():

        raise FileNotFoundError(
            f"Missing training metadata:\n"
            f"{TRAIN_METADATA}"
        )

    X_train = np.load(
        TRAIN_EMBEDDINGS
    )

    metadata = pd.read_csv(
        TRAIN_METADATA
    )

    if "HostClass" not in metadata.columns:

        raise ValueError(
            "HostClass column is missing "
            "from training metadata."
        )

    y_train = (
        metadata["HostClass"]
        .astype(str)
        .str.lower()
        .map(
            {
                "aves": 0,
                "mammalia": 1,
            }
        )
    )

    if y_train.isna().any():

        raise ValueError(
            "Unexpected host class in "
            "training metadata."
        )

    y_train = y_train.to_numpy(
        dtype=int
    )

    if len(X_train) != len(y_train):

        raise ValueError(
            "Training embedding and label "
            "counts do not match."
        )

    if X_train.ndim != 2:
        raise ValueError(
            f"Training embeddings must be 2-D; got shape {X_train.shape}"
        )

    if X_train.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            "Unexpected training embedding "
            f"dimension: {X_train.shape[1]}"
        )

    if len(metadata) != len(X_train):
        raise ValueError(
            "Training metadata and embedding row counts do not match."
        )

    if not np.isfinite(X_train).all():
        raise ValueError(
            "Training embeddings contain NaN or infinite values."
        )

    logger.info(
        "Training embeddings: %s",
        X_train.shape,
    )

    logger.info(
        "Training host distribution: %s",
        dict(
            zip(
                *np.unique(
                    y_train,
                    return_counts=True,
                )
            )
        ),
    )

    return (
        X_train,
        y_train,
    )


# ============================================================
# CLASSIFIER
# ============================================================

def build_classifier(
    classifier_name,
):

    if classifier_name == "RandomForest":

        return RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if classifier_name == "LogisticRegression":

        return Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    if classifier_name == "LinearSVM":

        return Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LinearSVC(
                        class_weight="balanced",
                        max_iter=50000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    raise ValueError(
        f"Unknown classifier: "
        f"{classifier_name}"
    )


def fit_classifier(
    classifier_name,
):

    X_train, y_train = (
        load_training_data()
    )

    classifier = build_classifier(
        classifier_name
    )

    logger.info(
        "Fitting %s using Stage 06 "
        "training embeddings only.",
        classifier_name,
    )

    classifier.fit(
        X_train,
        y_train,
    )

    return classifier


# ============================================================
# PREDICTION
# ============================================================

def predict_host(
    classifier,
    embedding,
):

    X = embedding.reshape(
        1,
        -1,
    )

    prediction = int(
        classifier.predict(X)[0]
    )

    probability = None
    class_probabilities = None

    if hasattr(
        classifier,
        "predict_proba",
    ):

        probabilities = (
            classifier.predict_proba(X)[0]
        )

        probability = float(
            probabilities[prediction]
        )

        class_probabilities = {
            HOST_LABELS[int(class_id)]: float(prob)
            for class_id, prob in zip(
                classifier.classes_,
                probabilities,
            )
        }

    elif hasattr(
        classifier,
        "decision_function",
    ):

        decision = float(
            classifier.decision_function(X)[0]
        )

        sigmoid = (
            1.0
            / (
                1.0
                + np.exp(-decision)
            )
        )

        if prediction == 1:
            probability = float(
                sigmoid
            )
        else:
            probability = float(
                1.0 - sigmoid
            )

    return (
        prediction,
        probability,
        class_probabilities,
    )


# ============================================================
# SAVE OUTPUT
# ============================================================

def save_outputs(
    sequence_id,
    fasta_path,
    qc,
    embedding,
    chunk_embeddings,
    classifier_name,
    prediction,
    probability,
    class_probabilities,
):

    result = {
        "sequence_id": sequence_id,
        "input_fasta": str(
            Path(
                fasta_path
            ).resolve()
        ),
        "predicted_host_label": prediction,
        "predicted_host": HOST_LABELS[
            prediction
        ],
        "predicted_class_probability": probability,
        "class_probabilities": class_probabilities,
        "classifier": classifier_name,
        "model_checkpoint": MODEL_NAME,
        "sequence_length": qc[
            "length"
        ],
        "ambiguous_count": qc[
            "ambiguous_count"
        ],
        "ambiguous_fraction": qc[
            "ambiguous_fraction"
        ],
        "invalid_count": qc[
            "invalid_count"
        ],
        "invalid_fraction": qc[
            "invalid_fraction"
        ],
        "sequence_hash": qc[
            "sequence_hash"
        ],
        "number_of_chunks": len(
            chunk_embeddings
        ),
        "chunk_size": CHUNK_SIZE,
        "embedding_dimension": int(
            embedding.shape[0]
        ),
        "pooling": (
            "masked_mean_within_chunk_"
            "then_max_across_chunks"
        ),
    }

    json_path = (
        PREDICTION_DIR
        / f"{sequence_id}_prediction.json"
    )

    embedding_path = (
        PREDICTION_DIR
        / f"{sequence_id}_embedding.npy"
    )

    chunks_path = (
        PREDICTION_DIR
        / f"{sequence_id}_chunk_embeddings.npy"
    )

    csv_path = (
        PREDICTION_DIR
        / f"{sequence_id}_prediction.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            result,
            handle,
            indent=2,
        )

    np.save(
        embedding_path,
        embedding,
    )

    np.save(
        chunks_path,
        chunk_embeddings,
    )

    pd.DataFrame([result]).to_csv(
        csv_path,
        index=False,
    )

    logger.info(
        "Prediction CSV: %s",
        csv_path,
    )

    logger.info(
        "Prediction JSON: %s",
        json_path,
    )

    logger.info(
        "Genome embedding: %s",
        embedding_path,
    )

    logger.info(
        "Chunk embeddings: %s",
        chunks_path,
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Predict viral host class from "
            "a new viral FASTA sequence."
        )
    )

    parser.add_argument(
        "--fasta",
        required=True,
        help=(
            "FASTA file containing exactly "
            "one viral genome."
        ),
    )

    parser.add_argument(
        "--classifier",
        default=DEFAULT_CLASSIFIER,
        choices=[
            "RandomForest",
            "LogisticRegression",
            "LinearSVM",
        ],
        help=(
            "Frozen-embedding classifier. "
            "Default: RandomForest."
        ),
    )

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info(
        "COMP702 STAGE 11 - NEW SEQUENCE PREDICTION"
    )
    logger.info("=" * 80)

    logger.info(
        "Input FASTA: %s",
        args.fasta,
    )

    logger.info(
        "Classifier: %s",
        args.classifier,
    )

    logger.info(
        "Device: %s",
        DEVICE,
    )

    # --------------------------------------------------------
    # LOAD + QC
    # --------------------------------------------------------

    (
        sequence_id,
        sequence,
        qc,
    ) = load_fasta(
        args.fasta
    )

    logger.info(
        "Sequence ID: %s",
        sequence_id,
    )

    logger.info(
        "Sequence length: %d bp",
        qc["length"],
    )

    logger.info(
        "Ambiguous bases: %d",
        qc["ambiguous_count"],
    )

    logger.info(
        "Ambiguous fraction: %.6f",
        qc["ambiguous_fraction"],
    )

    logger.info(
        "Invalid bases: %d",
        qc["invalid_count"],
    )

    logger.info(
        "Sequence QC: PASS",
    )

    logger.info(
        "Sequence SHA-256: %s",
        qc["sequence_hash"],
    )

    # --------------------------------------------------------
    # BACKBONE
    # --------------------------------------------------------

    tokenizer, model = (
        load_backbone()
    )

    # --------------------------------------------------------
    # EMBEDDING
    # --------------------------------------------------------

    (
        embedding,
        chunk_embeddings,
    ) = generate_genome_embedding(
        sequence,
        tokenizer,
        model,
    )

    # --------------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------------

    classifier = fit_classifier(
        args.classifier
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    (
        prediction,
        probability,
        class_probabilities,
    ) = predict_host(
        classifier,
        embedding,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    result = save_outputs(
        sequence_id,
        args.fasta,
        qc,
        embedding,
        chunk_embeddings,
        args.classifier,
        prediction,
        probability,
        class_probabilities,
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    logger.info("")
    logger.info("=" * 80)
    logger.info(
        "PREDICTION RESULT"
    )
    logger.info("=" * 80)

    logger.info(
        "Predicted host: %s",
        result["predicted_host"],
    )

    if probability is not None:

        logger.info(
            "Predicted-class probability: %.4f",
            probability,
        )

    if class_probabilities is not None:
        for label, prob in class_probabilities.items():
            logger.info(
                "%s probability: %.4f",
                label,
                prob,
            )

    logger.info(
        "Genome length: %d bp",
        result["sequence_length"],
    )

    logger.info(
        "Genome chunks: %d",
        result["number_of_chunks"],
    )

    logger.info(
        "Embedding dimension: %d",
        result["embedding_dimension"],
    )

    logger.info(
        "Pooling: %s",
        result["pooling"],
    )

    logger.info("=" * 80)

    logger.info(
        "STAGE 11 PREDICTION COMPLETE"
    )


if __name__ == "__main__":
    main()
