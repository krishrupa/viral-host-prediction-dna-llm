"""
07_full_finetune.py

FULL MISTRAL-DNA FINE-TUNING WITH WHOLE-GENOME CHUNKING

Each complete viral genome is:
    1. Tokenised without truncation.
    2. Divided into chunks that fit the model's 512-position limit.
    3. Passed through Mistral-DNA.
    4. Mean-pooled within each chunk.
    5. Element-wise MAX-pooled across all chunks of the genome.
    6. Classified at genome level.

The Mistral-DNA backbone is fully fine-tuned.

Target:
    HostClass
    aves = 0
    mammalia = 1

Model selection:
    Best validation Balanced Accuracy.

Important:
    The Mistral-DNA checkpoint has a hard maximum sequence length
    of 512 positions. Whole-genome chunking therefore replaces the
    previous first-512-token truncation approach.
"""

from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

DATA_DIR = PROJECT_ROOT / "Data"
INTERMEDIATE_DIR = DATA_DIR / "Intermediate"
SPLITS_DIR = DATA_DIR / "Splits"

RESULTS_DIR = PROJECT_ROOT / "Results"
METRICS_DIR = RESULTS_DIR / "Metrics"

PREDICTIONS_DIR = (
    RESULTS_DIR.parent
    / "Predictions"
    / "Full_FT"
)

CONFUSION_DIR = (
    RESULTS_DIR
    / "Confusion_Matrices"
    / "Full_FT"
)

MODELS_DIR = (
    RESULTS_DIR.parent
    / "Models"
    / "Full_FT"
)

BEST_MODEL_DIR = (
    MODELS_DIR
    / "best_model"
)

FINAL_MODEL_DIR = (
    MODELS_DIR
    / "final_model"
)

LOG_DIR = PROJECT_ROOT / "Logs"

LOG_FILE = (
    LOG_DIR
    / "07_full_finetune.log"
)

FASTA_FILE = (
    INTERMEDIATE_DIR
    / "clean_sequences.fasta"
)

TRAIN_FILE = (
    SPLITS_DIR
    / "train.csv"
)

VAL_FILE = (
    SPLITS_DIR
    / "validation.csv"
)

TEST_FILE = (
    SPLITS_DIR
    / "test.csv"
)


# ======================================================================
# MODEL SETTINGS
# ======================================================================

MODEL_NAME = (
    "RaphaelMourad/"
    "Mistral-DNA-v1-422M-hg38"
)

MODEL_MAX_POSITIONS = 512

# Leave two positions available for possible special tokens.
CHUNK_TOKEN_LENGTH = 510

NUM_LABELS = 2

LABEL_MAP = {
    "aves": 0,
    "mammalia": 1,
}

ID2LABEL = {
    0: "aves",
    1: "mammalia",
}


# ======================================================================
# TRAINING SETTINGS
# ======================================================================

EPOCHS = 3

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.10

GRADIENT_ACCUMULATION_GENOMES = 4

MAX_GRAD_NORM = 1.0

DROPOUT = 0.10

RANDOM_STATE = 42

PRINT_EVERY = 25

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ======================================================================
# DIRECTORIES
# ======================================================================

for directory in [
    METRICS_DIR,
    PREDICTIONS_DIR,
    CONFUSION_DIR,
    MODELS_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# LOGGING
# ======================================================================

def log(message=""):
    print(message)

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8",
    ) as f:
        f.write(
            str(message)
            + "\n"
        )


# ======================================================================
# RANDOM SEED
# ======================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================================================================
# FASTA LOADER
# ======================================================================

def load_fasta_sequences():
    """
    Load clean FASTA.

    Returns:
        dict:
            accession -> nucleotide sequence
    """

    sequences = {}

    current_id = None
    current_sequence = []

    with open(
        FASTA_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_id is not None:

                    sequences[
                        current_id
                    ] = "".join(
                        current_sequence
                    )

                current_id = (
                    line[1:]
                    .split()[0]
                )

                current_sequence = []

            else:

                current_sequence.append(
                    line
                )

    if current_id is not None:

        sequences[
            current_id
        ] = "".join(
            current_sequence
        )

    return sequences


# ======================================================================
# SPLIT LOADER
# ======================================================================

def load_split(
    split_file,
    split_name,
    fasta,
):
    """
    Load a Stage-04 split and attach
    sequences from the clean FASTA.
    """

    df = pd.read_csv(
        split_file
    )

    # Stage 04 uses NCBIAccession as the authoritative accession field.
    # Internally this script uses the shorter name Accession, so map the
    # Stage-04 schema here rather than modifying the split files.
    if "Accession" not in df.columns and "NCBIAccession" in df.columns:
        df = df.rename(columns={"NCBIAccession": "Accession"})

    required_columns = [
        "Accession",
        "VirusNCBITaxID",
        "HostNCBITaxID",
        "HostClass",
        "SequenceHash",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{split_name}: missing columns: "
            f"{missing}"
        )

    if df["HostClass"].isna().any():

        raise ValueError(
            f"{split_name}: missing HostClass values."
        )

    invalid_classes = (
        set(df["HostClass"])
        - set(LABEL_MAP)
    )

    if invalid_classes:

        raise ValueError(
            f"{split_name}: unexpected HostClass values: "
            f"{invalid_classes}"
        )

    sequences = []

    missing_accessions = []

    hash_mismatches = []

    for _, row in df.iterrows():

        accession = str(
            row["Accession"]
        )

        if accession not in fasta:

            missing_accessions.append(
                accession
            )

            continue

        sequence = fasta[
            accession
        ]

        calculated_hash = (
            hashlib.sha256(
                sequence.encode(
                    "utf-8"
                )
            ).hexdigest()
        )

        stored_hash = str(
            row["SequenceHash"]
        )

        if (
            calculated_hash
            != stored_hash
        ):

            hash_mismatches.append(
                accession
            )

        sequences.append(
            sequence
        )

    if missing_accessions:

        raise ValueError(
            f"{split_name}: "
            f"{len(missing_accessions):,} "
            f"accessions missing from FASTA."
        )

    if hash_mismatches:

        raise ValueError(
            f"{split_name}: "
            f"{len(hash_mismatches):,} "
            f"sequence hash mismatches."
        )

    df = df.copy()

    df["Sequence"] = sequences

    df["Label"] = (
        df["HostClass"]
        .map(LABEL_MAP)
        .astype(int)
    )

    log(
        f"{split_name}: "
        f"{len(df):,} sequences loaded"
    )

    counts = (
        df["HostClass"]
        .value_counts()
    )

    log(
        f"  aves: "
        f"{int(counts.get('aves', 0)):,}"
    )

    log(
        f"  mammalia: "
        f"{int(counts.get('mammalia', 0)):,}"
    )

    return df


# ======================================================================
# LEAKAGE CHECKS
# ======================================================================

def check_leakage(
    train_df,
    val_df,
    test_df,
):

    log("")
    log("=" * 70)
    log("ACCESSION LEAKAGE CHECK")
    log("=" * 70)

    train_ids = set(
        train_df["Accession"]
    )

    val_ids = set(
        val_df["Accession"]
    )

    test_ids = set(
        test_df["Accession"]
    )

    train_val = (
        train_ids & val_ids
    )

    train_test = (
        train_ids & test_ids
    )

    val_test = (
        val_ids & test_ids
    )

    log(
        f"Train/validation: "
        f"{len(train_val)}"
    )

    log(
        f"Train/test: "
        f"{len(train_test)}"
    )

    log(
        f"Validation/test: "
        f"{len(val_test)}"
    )

    if (
        train_val
        or train_test
        or val_test
    ):

        raise RuntimeError(
            "ACCESSION LEAKAGE DETECTED."
        )

    log(
        "PASS | ZERO ACCESSION OVERLAP"
    )

    log("")
    log("=" * 70)
    log("SEQUENCE HASH LEAKAGE CHECK")
    log("=" * 70)

    train_hashes = set(
        train_df["SequenceHash"]
    )

    val_hashes = set(
        val_df["SequenceHash"]
    )

    test_hashes = set(
        test_df["SequenceHash"]
    )

    train_val_hash = (
        train_hashes
        & val_hashes
    )

    train_test_hash = (
        train_hashes
        & test_hashes
    )

    val_test_hash = (
        val_hashes
        & test_hashes
    )

    log(
        f"Train/validation: "
        f"{len(train_val_hash)}"
    )

    log(
        f"Train/test: "
        f"{len(train_test_hash)}"
    )

    log(
        f"Validation/test: "
        f"{len(val_test_hash)}"
    )

    if (
        train_val_hash
        or train_test_hash
        or val_test_hash
    ):

        raise RuntimeError(
            "SEQUENCE HASH LEAKAGE DETECTED."
        )

    log(
        "PASS | ZERO SEQUENCE OVERLAP"
    )


# ======================================================================
# TOKENISATION
# ======================================================================

def tokenise_into_chunks(
    sequence,
    tokenizer,
):
    """
    Tokenise the complete genome without
    truncation and divide into chunks.

    No genomic bases are discarded because
    of the 512-position model limit.
    """

    token_ids = tokenizer(
        sequence,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]

    if not token_ids:

        raise ValueError(
            "Tokenizer produced zero tokens."
        )

    chunks = []

    for start in range(
        0,
        len(token_ids),
        CHUNK_TOKEN_LENGTH,
    ):

        chunk = token_ids[
            start:
            start + CHUNK_TOKEN_LENGTH
        ]

        chunks.append(
            chunk
        )

    return chunks


# ======================================================================
# CHUNK STATISTICS
# ======================================================================

def prepare_chunk_statistics(
    dataframes,
    tokenizer,
):

    rows = []

    for split_name, df in (
        dataframes.items()
    ):

        for _, row in df.iterrows():

            sequence = row[
                "Sequence"
            ]

            token_ids = tokenizer(
                sequence,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]

            token_count = len(
                token_ids
            )

            chunk_count = math.ceil(
                token_count
                / CHUNK_TOKEN_LENGTH
            )

            rows.append(
                {
                    "Split":
                        split_name,

                    "Accession":
                        row["Accession"],

                    "SequenceLength":
                        len(sequence),

                    "TokenCount":
                        token_count,

                    "ChunkCount":
                        chunk_count,

                    "HostClass":
                        row["HostClass"],

                    "VirusNCBITaxID":
                        row[
                            "VirusNCBITaxID"
                        ],
                }
            )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# MODEL
# ======================================================================

class WholeGenomeClassifier(
    nn.Module
):
    """
    Genome-level Mistral-DNA classifier.

    Chunk:
        hidden states
        -> masked mean pooling
        -> chunk embedding

    Genome:
        chunk embeddings
        -> mean pooling
        -> genome embedding

    Genome embedding:
        -> dropout
        -> linear classifier
    """

    def __init__(
        self,
        backbone,
        hidden_size,
        num_labels=2,
        dropout=0.10,
    ):

        super().__init__()

        self.backbone = backbone

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_size,
            num_labels,
        )

    @staticmethod
    def mean_pool(
        hidden_states,
        attention_mask,
    ):
        """
        Masked mean pooling across
        sequence positions.
        """

        mask = (
            attention_mask
            .unsqueeze(-1)
            .to(
                hidden_states.dtype
            )
        )

        summed = (
            hidden_states
            * mask
        ).sum(dim=1)

        counts = (
            mask.sum(dim=1)
            .clamp(min=1e-6)
        )

        return (
            summed
            / counts
        )

    def encode_chunks(
        self,
        input_ids,
        attention_mask,
    ):

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if hasattr(
            outputs,
            "last_hidden_state",
        ):

            hidden_states = (
                outputs.last_hidden_state
            )

        elif isinstance(
            outputs,
            tuple,
        ):

            hidden_states = (
                outputs[0]
            )

        else:

            raise RuntimeError(
                "Unable to locate "
                "last_hidden_state."
            )

        chunk_embeddings = (
            self.mean_pool(
                hidden_states,
                attention_mask,
            )
        )

        return chunk_embeddings

    def forward_genome(
        self,
        chunk_input_ids,
        chunk_attention_mask,
    ):

        chunk_embeddings = (
            self.encode_chunks(
                chunk_input_ids,
                chunk_attention_mask,
            )
        )

        # Keep genome-level aggregation identical to the frozen embedding
        # and LoRA pipelines: element-wise MAX across chunk embeddings.
        # This ensures the comparison differs by training strategy rather
        # than by an inconsistent pooling operation.
        genome_embedding = (
            torch.max(
                chunk_embeddings,
                dim=0,
                keepdim=True,
            ).values
        )

        logits = self.classifier(
            self.dropout(
                genome_embedding
            )
        )

        return logits


# ======================================================================
# GENOME ENCODING
# ======================================================================

def encode_genome_chunks(
    sequence,
    tokenizer,
    device,
):

    chunks = (
        tokenise_into_chunks(
            sequence,
            tokenizer,
        )
    )

    encoded = tokenizer.pad(
        {
            "input_ids": chunks
        },
        padding=True,
        return_tensors="pt",
    )

    input_ids = (
        encoded["input_ids"]
        .to(device)
    )

    attention_mask = (
        encoded["attention_mask"]
        .to(device)
    )

    return (
        input_ids,
        attention_mask,
        len(chunks),
    )


# ======================================================================
# MIXED PRECISION
# ======================================================================

def get_precision_dtype():

    if (
        DEVICE.type == "cuda"
        and torch.cuda.is_bf16_supported()
    ):

        return torch.bfloat16

    if DEVICE.type == "cuda":

        return torch.float16

    return torch.float32


# ======================================================================
# PROCESS ONE GENOME
# ======================================================================

def process_genome(
    model,
    tokenizer,
    sequence,
    label,
):

    (
        input_ids,
        attention_mask,
        number_of_chunks,
    ) = encode_genome_chunks(
        sequence,
        tokenizer,
        DEVICE,
    )

    logits = model.forward_genome(
        input_ids,
        attention_mask,
    )

    target = torch.tensor(
        [label],
        dtype=torch.long,
        device=DEVICE,
    )

    loss = (
        nn.functional.cross_entropy(
            logits,
            target,
        )
    )

    return (
        loss,
        logits,
        number_of_chunks,
    )


# ======================================================================
# EVALUATION
# ======================================================================

@torch.no_grad()
def evaluate_model(
    model,
    df,
    tokenizer,
    split_name,
):

    model.eval()

    losses = []

    true_labels = []

    predicted_labels = []

    probabilities = []

    accessions = []

    virus_ids = []

    host_classes = []

    chunk_counts = []

    for _, row in df.iterrows():

        loss, logits, n_chunks = (
            process_genome(
                model=model,
                tokenizer=tokenizer,
                sequence=row[
                    "Sequence"
                ],
                label=int(
                    row["Label"]
                ),
            )
        )

        probs = torch.softmax(
            logits.float(),
            dim=1,
        )[0]

        prediction = int(
            torch.argmax(
                probs
            ).item()
        )

        losses.append(
            float(
                loss.float().item()
            )
        )

        true_labels.append(
            int(row["Label"])
        )

        predicted_labels.append(
            prediction
        )

        probabilities.append(
            float(
                probs[1]
                .cpu()
                .item()
            )
        )

        accessions.append(
            row["Accession"]
        )

        virus_ids.append(
            row["VirusNCBITaxID"]
        )

        host_classes.append(
            row["HostClass"]
        )

        chunk_counts.append(
            n_chunks
        )

    y_true = np.array(
        true_labels,
        dtype=int,
    )

    y_pred = np.array(
        predicted_labels,
        dtype=int,
    )

    y_prob = np.array(
        probabilities,
        dtype=float,
    )

    accuracy = (
        accuracy_score(
            y_true,
            y_pred,
        )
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
            average="macro",
            zero_division=0,
        )
    )

    macro_recall = (
        recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    macro_f1 = (
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    try:

        roc_auc = (
            roc_auc_score(
                y_true,
                y_prob,
            )
        )

    except ValueError:

        roc_auc = float("nan")

    mean_loss = float(
        np.mean(losses)
    )

    predictions = pd.DataFrame(
        {
            "Accession":
                accessions,

            "VirusNCBITaxID":
                virus_ids,

            "HostClass":
                host_classes,

            "TrueLabel":
                y_true,

            "PredictedLabel":
                y_pred,

            "TrueHostClass": [
                ID2LABEL[x]
                for x in y_true
            ],

            "PredictedHostClass": [
                ID2LABEL[x]
                for x in y_pred
            ],

            "ProbabilityAves":
                1.0 - y_prob,

            "ProbabilityMammalia":
                y_prob,

            "NumChunks":
                chunk_counts,
        }
    )

    return {
        "split":
            split_name,

        "loss":
            mean_loss,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "roc_auc":
            roc_auc,

        "y_true":
            y_true,

        "y_pred":
            y_pred,

        "y_prob":
            y_prob,

        "predictions":
            predictions,
    }


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

def save_confusion_matrix(
    y_true,
    y_pred,
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "aves",
            "mammalia",
        ],
        columns=[
            "aves",
            "mammalia",
        ],
    )

    output_file = (
        CONFUSION_DIR
        / "full_finetune_test_confusion_matrix.csv"
    )

    matrix_df.to_csv(
        output_file
    )

    log("")
    log(
        "TEST CONFUSION MATRIX"
    )

    log(
        matrix_df.to_string()
    )


# ======================================================================
# SAVE MODEL
# ======================================================================

def save_model(
    model,
    tokenizer,
    output_dir,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    backbone_dir = (
        output_dir
        / "backbone"
    )

    classifier_file = (
        output_dir
        / "classifier.pt"
    )

    metadata_file = (
        output_dir
        / "model_metadata.json"
    )

    backbone_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.backbone.save_pretrained(
        backbone_dir
    )

    tokenizer.save_pretrained(
        output_dir
    )

    torch.save(
        {
            "classifier_state_dict":
                model.classifier.state_dict(),

            "dropout_p":
                model.dropout.p,
        },
        classifier_file,
    )

    metadata = {
        "model_name":
            MODEL_NAME,

        "architecture":
            "WholeGenomeClassifier",

        "model_max_positions":
            MODEL_MAX_POSITIONS,

        "chunk_token_length":
            CHUNK_TOKEN_LENGTH,

        "aggregation":
            "mean_chunk_embedding_then_mean_genome",

        "hidden_size":
            model.classifier.in_features,

        "num_labels":
            NUM_LABELS,

        "label_map":
            LABEL_MAP,

        "full_fine_tuning":
            True,
    }

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = time.time()

    set_seed(
        RANDOM_STATE
    )

    # --------------------------------------------------------------
    # RESET LOG
    # --------------------------------------------------------------

    with open(
        LOG_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        f.write("")

    log("#" * 70)

    log(
        "STAGE 07 - FULL MISTRAL-DNA "
        "FINE-TUNING"
    )

    log(
        "WHOLE-GENOME CHUNKING"
    )

    log("#" * 70)

    log(
        f"Started: {datetime.now()}"
    )

    log(
        f"Model: {MODEL_NAME}"
    )

    log(
        "Target: HostClass"
    )

    log(
        "Classes: aves, mammalia"
    )

    log(
        f"Model max positions: "
        f"{MODEL_MAX_POSITIONS}"
    )

    log(
        f"Chunk token length: "
        f"{CHUNK_TOKEN_LENGTH}"
    )

    log(
        "Genome aggregation: "
        "element-wise MAX across chunk embeddings"
    )

    log(
        f"Epochs: {EPOCHS}"
    )

    log(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    log(
        f"Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    log(
        f"Gradient accumulation: "
        f"{GRADIENT_ACCUMULATION_GENOMES} genomes"
    )

    log(
        f"Device: {DEVICE}"
    )

    if DEVICE.type == "cuda":

        log(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    precision_dtype = (
        get_precision_dtype()
    )

    use_amp = (
        DEVICE.type == "cuda"
        and precision_dtype
        in [
            torch.bfloat16,
            torch.float16,
        ]
    )

    log(
        f"Mixed precision: "
        f"{precision_dtype}"
    )

    # --------------------------------------------------------------
    # FASTA
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING CLEAN FASTA")
    log("=" * 70)

    fasta = (
        load_fasta_sequences()
    )

    log(
        f"FASTA sequences loaded: "
        f"{len(fasta):,}"
    )

    # --------------------------------------------------------------
    # SPLITS
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING STAGE 04 SPLITS")
    log("=" * 70)

    train_df = load_split(
        TRAIN_FILE,
        "train",
        fasta,
    )

    val_df = load_split(
        VAL_FILE,
        "validation",
        fasta,
    )

    test_df = load_split(
        TEST_FILE,
        "test",
        fasta,
    )

    # --------------------------------------------------------------
    # LEAKAGE
    # --------------------------------------------------------------

    check_leakage(
        train_df,
        val_df,
        test_df,
    )

    # --------------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING TOKENIZER")
    log("=" * 70)

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
        )
    )

    if tokenizer.pad_token is None:

        if tokenizer.eos_token is not None:

            tokenizer.pad_token = (
                tokenizer.eos_token
            )

        else:

            tokenizer.add_special_tokens(
                {
                    "pad_token":
                        "[PAD]"
                }
            )

    log(
        f"Tokenizer vocabulary: "
        f"{len(tokenizer):,}"
    )

    # --------------------------------------------------------------
    # CHUNK STATISTICS
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("WHOLE-GENOME CHUNKING AUDIT")
    log("=" * 70)

    chunk_stats = (
        prepare_chunk_statistics(
            {
                "train":
                    train_df,

                "validation":
                    val_df,

                "test":
                    test_df,
            },
            tokenizer,
        )
    )

    chunk_stats_file = (
        METRICS_DIR
        / "full_finetune_chunk_statistics.csv"
    )

    chunk_stats.to_csv(
        chunk_stats_file,
        index=False,
    )

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        subset = (
            chunk_stats[
                chunk_stats["Split"]
                == split_name
            ]
        )

        log("")
        log(
            f"{split_name}:"
        )

        log(
            f"  Genomes: "
            f"{len(subset):,}"
        )

        log(
            f"  Median tokens/genome: "
            f"{subset['TokenCount'].median():.1f}"
        )

        log(
            f"  Maximum tokens/genome: "
            f"{subset['TokenCount'].max():,}"
        )

        log(
            f"  Median chunks/genome: "
            f"{subset['ChunkCount'].median():.1f}"
        )

        log(
            f"  Maximum chunks/genome: "
            f"{subset['ChunkCount'].max():,}"
        )

    log("")
    log(
        "PASS | WHOLE GENOMES ARE "
        "REPRESENTED USING CHUNKS"
    )

    # --------------------------------------------------------------
    # BACKBONE
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING MISTRAL-DNA BACKBONE")
    log("=" * 70)

    backbone_dtype = (
        precision_dtype
        if DEVICE.type == "cuda"
        else torch.float32
    )

    backbone = (
        AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=backbone_dtype,
        )
    )

    expected_vocab_size = (
        backbone
        .get_input_embeddings()
        .num_embeddings
    )

    if (
        len(tokenizer)
        != expected_vocab_size
    ):

        log(
            "Resizing token embeddings:"
        )

        log(
            f"  Model vocabulary: "
            f"{expected_vocab_size:,}"
        )

        log(
            f"  Tokenizer vocabulary: "
            f"{len(tokenizer):,}"
        )

        backbone.resize_token_embeddings(
            len(tokenizer)
        )

    hidden_size = (
        backbone.config.hidden_size
    )

    model = WholeGenomeClassifier(
        backbone=backbone,
        hidden_size=hidden_size,
        num_labels=NUM_LABELS,
        dropout=DROPOUT,
    )

    model.to(DEVICE)

    # --------------------------------------------------------------
    # CRITICAL DTYPE FIX
    # --------------------------------------------------------------

    # The Mistral-DNA backbone is BF16 on the L4.
    # The new linear classifier is initially FP32.
    # Put the classifier into the same dtype as
    # the backbone so BF16 x BF16 matrix multiplication
    # is used.

    if DEVICE.type == "cuda":

        model.classifier.to(
            dtype=precision_dtype
        )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    log(
        f"Hidden size: "
        f"{hidden_size}"
    )

    log(
        f"Total parameters: "
        f"{total_parameters:,}"
    )

    log(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    log(
        "Training mode: "
        "FULL FINE-TUNING"
    )

    log(
        f"Classifier dtype: "
        f"{model.classifier.weight.dtype}"
    )

    # --------------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = math.ceil(
        len(train_df)
        / GRADIENT_ACCUMULATION_GENOMES
    )

    total_training_steps = (
        steps_per_epoch
        * EPOCHS
    )

    warmup_steps = int(
        total_training_steps
        * WARMUP_RATIO
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_training_steps,
        )
    )

    log(
        f"Optimizer steps: "
        f"{total_training_steps}"
    )

    log(
        f"Warmup steps: "
        f"{warmup_steps}"
    )

    # --------------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------------

    history = []

    best_validation_ba = (
        -np.inf
    )

    best_epoch = None

    log("")
    log("=" * 70)
    log("STARTING FULL FINE-TUNING")
    log("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        epoch_start = (
            time.time()
        )

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        running_loss = 0.0

        accumulated_genomes = 0

        shuffled_indices = (
            np.random.permutation(
                len(train_df)
            )
        )

        for batch_number, idx in enumerate(
            shuffled_indices,
            start=1,
        ):

            row = train_df.iloc[
                idx
            ]

            # --------------------------------------------------
            # FORWARD PASS
            # --------------------------------------------------

            if use_amp:

                with torch.autocast(
                    device_type="cuda",
                    dtype=precision_dtype,
                ):

                    loss, logits, n_chunks = (
                        process_genome(
                            model=model,
                            tokenizer=tokenizer,
                            sequence=row[
                                "Sequence"
                            ],
                            label=int(
                                row["Label"]
                            ),
                        )
                    )

            else:

                loss, logits, n_chunks = (
                    process_genome(
                        model=model,
                        tokenizer=tokenizer,
                        sequence=row[
                            "Sequence"
                        ],
                        label=int(
                            row["Label"]
                        ),
                    )
                )

            scaled_loss = (
                loss
                / GRADIENT_ACCUMULATION_GENOMES
            )

            scaled_loss.backward()

            running_loss += float(
                loss.detach()
                .float()
                .item()
            )

            accumulated_genomes += 1

            # --------------------------------------------------
            # OPTIMIZER UPDATE
            # --------------------------------------------------

            if (
                accumulated_genomes
                >= GRADIENT_ACCUMULATION_GENOMES
                or batch_number
                == len(train_df)
            ):

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                )

                optimizer.step()

                scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

                accumulated_genomes = 0

            if (
                batch_number == 1
                or batch_number
                % PRINT_EVERY == 0
                or batch_number
                == len(train_df)
            ):

                average_loss = (
                    running_loss
                    / batch_number
                )

                log(
                    f"  Genome "
                    f"{batch_number:,}/"
                    f"{len(train_df):,} | "
                    f"Loss: "
                    f"{average_loss:.4f} | "
                    f"Chunks: "
                    f"{n_chunks}"
                )

        train_loss = (
            running_loss
            / len(train_df)
        )

        # ----------------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------------

        validation = (
            evaluate_model(
                model,
                val_df,
                tokenizer,
                "validation",
            )
        )

        epoch_time = (
            time.time()
            - epoch_start
        )

        log("")
        log(
            f"Epoch {epoch} results:"
        )

        log(
            f"  Train loss: "
            f"{train_loss:.4f}"
        )

        log(
            f"  Validation loss: "
            f"{validation['loss']:.4f}"
        )

        log(
            f"  Validation BA: "
            f"{validation['balanced_accuracy']:.4f}"
        )

        log(
            f"  Validation Macro-F1: "
            f"{validation['macro_f1']:.4f}"
        )

        log(
            f"  Validation ROC-AUC: "
            f"{validation['roc_auc']:.4f}"
        )

        log(
            f"  Epoch time: "
            f"{epoch_time / 60:.2f} minutes"
        )

        history.append(
            {
                "Epoch":
                    epoch,

                "TrainLoss":
                    train_loss,

                "ValidationLoss":
                    validation[
                        "loss"
                    ],

                "ValidationBalancedAccuracy":
                    validation[
                        "balanced_accuracy"
                    ],

                "ValidationMacroF1":
                    validation[
                        "macro_f1"
                    ],

                "ValidationROCAUC":
                    validation[
                        "roc_auc"
                    ],

                "EpochTimeSeconds":
                    epoch_time,
            }
        )

        # ----------------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------------

        if (
            validation[
                "balanced_accuracy"
            ]
            > best_validation_ba
        ):

            best_validation_ba = (
                validation[
                    "balanced_accuracy"
                ]
            )

            best_epoch = epoch

            save_model(
                model,
                tokenizer,
                BEST_MODEL_DIR,
            )

            log("")
            log(
                "*** NEW BEST CHECKPOINT ***"
            )

            log(
                f"Validation BA: "
                f"{best_validation_ba:.4f}"
            )

    # --------------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    history_file = (
        METRICS_DIR
        / "full_finetune_training_history.csv"
    )

    history_df.to_csv(
        history_file,
        index=False,
    )

    # --------------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("SAVING FINAL MODEL")
    log("=" * 70)

    save_model(
        model,
        tokenizer,
        FINAL_MODEL_DIR,
    )

    # --------------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("LOADING BEST VALIDATION CHECKPOINT")
    log("=" * 70)

    best_backbone = (
        AutoModel.from_pretrained(
            BEST_MODEL_DIR
            / "backbone",
            trust_remote_code=True,
            torch_dtype=backbone_dtype,
        )
    )

    classifier_checkpoint = (
        torch.load(
            BEST_MODEL_DIR
            / "classifier.pt",
            map_location="cpu",
        )
    )

    best_model = (
        WholeGenomeClassifier(
            backbone=best_backbone,
            hidden_size=hidden_size,
            num_labels=NUM_LABELS,
            dropout=classifier_checkpoint[
                "dropout_p"
            ],
        )
    )

    best_model.to(
        DEVICE
    )

    # --------------------------------------------------------------
    # CRITICAL DTYPE FIX FOR BEST MODEL
    # --------------------------------------------------------------

    if DEVICE.type == "cuda":

        best_model.classifier.to(
            dtype=precision_dtype
        )

    best_model.classifier.load_state_dict(
        classifier_checkpoint[
            "classifier_state_dict"
        ]
    )

    log(
        f"Best classifier dtype: "
        f"{best_model.classifier.weight.dtype}"
    )

    # --------------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("FINAL TEST EVALUATION")
    log("=" * 70)

    test_results = (
        evaluate_model(
            best_model,
            test_df,
            tokenizer,
            "test",
        )
    )

    # --------------------------------------------------------------
    # TEST PREDICTIONS
    # --------------------------------------------------------------

    predictions_file = (
        PREDICTIONS_DIR
        / "full_finetune_test_predictions.csv"
    )

    test_results[
        "predictions"
    ].to_csv(
        predictions_file,
        index=False,
    )

    # --------------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------------

    save_confusion_matrix(
        test_results[
            "y_true"
        ],
        test_results[
            "y_pred"
        ],
    )

    # --------------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------------

    report = (
        classification_report(
            test_results[
                "y_true"
            ],
            test_results[
                "y_pred"
            ],
            target_names=[
                "aves",
                "mammalia",
            ],
            digits=4,
            zero_division=0,
        )
    )

    report_file = (
        METRICS_DIR
        / "full_finetune_test_classification_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "FULL MISTRAL-DNA "
            "FINE-TUNING\n"
        )

        f.write(
            "TEST CLASSIFICATION REPORT\n"
        )

        f.write(
            "=" * 60
            + "\n\n"
        )

        f.write(
            report
        )

    log("")
    log(
        "CLASSIFICATION REPORT"
    )

    log(report)

    # --------------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------------

    total_time = (
        time.time()
        - start_time
    )

    summary = pd.DataFrame(
        [
            {
                "Model":
                    "Full Mistral-DNA Fine-Tuning",

                "Architecture":
                    "Whole-genome chunking",

                "ModelCheckpoint":
                    MODEL_NAME,

                "Target":
                    "HostClass",

                "Classes":
                    "aves,mammalia",

                "ModelMaxPositions":
                    MODEL_MAX_POSITIONS,

                "ChunkTokenLength":
                    CHUNK_TOKEN_LENGTH,

                "Aggregation":
                    "Mean chunk embeddings",

                "Epochs":
                    EPOCHS,

                "LearningRate":
                    LEARNING_RATE,

                "WeightDecay":
                    WEIGHT_DECAY,

                "GradientAccumulationGenomes":
                    GRADIENT_ACCUMULATION_GENOMES,

                "TotalParameters":
                    total_parameters,

                "TrainableParameters":
                    trainable_parameters,

                "BestEpoch":
                    best_epoch,

                "ValidationBalancedAccuracy":
                    best_validation_ba,

                "TestAccuracy":
                    test_results[
                        "accuracy"
                    ],

                "TestBalancedAccuracy":
                    test_results[
                        "balanced_accuracy"
                    ],

                "TestMacroPrecision":
                    test_results[
                        "macro_precision"
                    ],

                "TestMacroRecall":
                    test_results[
                        "macro_recall"
                    ],

                "TestMacroF1":
                    test_results[
                        "macro_f1"
                    ],

                "TestROCAUC":
                    test_results[
                        "roc_auc"
                    ],

                "TestLoss":
                    test_results[
                        "loss"
                    ],

                "TrainingTimeSeconds":
                    total_time,

                "TrainingTimeMinutes":
                    total_time / 60,
            }
        ]
    )

    summary_file = (
        METRICS_DIR
        / "full_finetune_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    # --------------------------------------------------------------
    # FINAL LOG
    # --------------------------------------------------------------

    log("")
    log("#" * 70)

    log(
        "STAGE 07 COMPLETED SUCCESSFULLY"
    )

    log("#" * 70)

    log(
        f"Best epoch: "
        f"{best_epoch}"
    )

    log(
        f"Best validation BA: "
        f"{best_validation_ba:.4f}"
    )

    log("")

    log(
        "FINAL TEST RESULTS"
    )

    log(
        f"  Accuracy: "
        f"{test_results['accuracy']:.4f}"
    )

    log(
        f"  Balanced Accuracy: "
        f"{test_results['balanced_accuracy']:.4f}"
    )

    log(
        f"  Macro Precision: "
        f"{test_results['macro_precision']:.4f}"
    )

    log(
        f"  Macro Recall: "
        f"{test_results['macro_recall']:.4f}"
    )

    log(
        f"  Macro F1: "
        f"{test_results['macro_f1']:.4f}"
    )

    log(
        f"  ROC-AUC: "
        f"{test_results['roc_auc']:.4f}"
    )

    log(
        f"  Test loss: "
        f"{test_results['loss']:.4f}"
    )

    log("")

    log(
        f"Training history: "
        f"{history_file}"
    )

    log(
        f"Best model: "
        f"{BEST_MODEL_DIR}"
    )

    log(
        f"Final model: "
        f"{FINAL_MODEL_DIR}"
    )

    log(
        f"Test predictions: "
        f"{predictions_file}"
    )

    log(
        f"Summary: "
        f"{summary_file}"
    )

    log(
        f"Chunk statistics: "
        f"{chunk_stats_file}"
    )

    log(
        f"Total time: "
        f"{total_time / 60:.2f} minutes"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()
