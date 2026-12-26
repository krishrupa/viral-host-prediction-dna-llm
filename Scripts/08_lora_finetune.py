#!/usr/bin/env python3
"""
STAGE 08 — WHOLE-GENOME LoRA FINE-TUNING

Host-species prediction at host taxonomic class level.

Experimental design
-------------------
- Target: HostClass
- Classes: aves, mammalia
- Whole-genome sequence processing
- Model maximum position: 512
- Chunk length: 510
- Within-chunk pooling: masked mean
- Genome pooling: MAX
- LoRA target modules: q_proj, k_proj, v_proj, o_proj
- LoRA rank search: 4, 8, 16, 32
- Learning-rate search: 1e-5, 2e-5, 5e-5
- Class-weighted cross entropy
- Early stopping
- Validation-based model selection
- Test set evaluated only after final configuration selection
- BF16 backbone + FP32 classifier/loss
- Accession and sequence-hash leakage checks
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
)


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = (
    "RaphaelMourad/Mistral-DNA-v1-422M-hg38"
)

DATA_DIR = PROJECT_ROOT / "Data"
SPLITS_DIR = DATA_DIR / "Splits"
INTERMEDIATE_DIR = DATA_DIR / "Intermediate"

RESULTS_DIR = PROJECT_ROOT / "Results"
METRICS_DIR = RESULTS_DIR / "Metrics"

PREDICTIONS_DIR = (
    PROJECT_ROOT / "Predictions" / "LoRA"
)

MODELS_DIR = (
    PROJECT_ROOT / "Models" / "LoRA"
)

BEST_MODEL_DIR = (
    MODELS_DIR / "best_model"
)

LOG_DIR = PROJECT_ROOT / "Logs"


TRAIN_PATH = (
    SPLITS_DIR / "train.csv"
)

VAL_PATH = (
    SPLITS_DIR / "validation.csv"
)

TEST_PATH = (
    SPLITS_DIR / "test.csv"
)

FASTA_PATH = (
    INTERMEDIATE_DIR / "clean_sequences.fasta"
)


# ---------------------------------------------------------------------------
# Sequence processing
# ---------------------------------------------------------------------------

CHUNK_LENGTH = 510

WITHIN_CHUNK_POOLING = "masked_mean"

GENOME_POOLING = "max"


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

LORA_RANKS = [
    4,
    8,
    16,
    32,
]

LORA_ALPHA_MULTIPLIER = 2

LORA_DROPOUT = 0.05


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

RANK_SEARCH_LR = 5e-5

LEARNING_RATE_VALUES = [
    1e-5,
    2e-5,
    5e-5,
]

MAX_EPOCHS = 6

EARLY_STOPPING_PATIENCE = 2

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.10

GRADIENT_ACCUMULATION_STEPS = 4

MAX_GRAD_NORM = 1.0

CLASSIFIER_DROPOUT = 0.10

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Device / precision
# ---------------------------------------------------------------------------

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

USE_BF16 = (
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
)


# ============================================================================
# DIRECTORIES
# ============================================================================

for directory in [
    METRICS_DIR,
    PREDICTIONS_DIR,
    MODELS_DIR,
    LOG_DIR,
]:

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================================
# LOGGING
# ============================================================================

LOG_PATH = (
    LOG_DIR / "08_lora_finetune.log"
)

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    ),
    handlers=[
        logging.FileHandler(
            LOG_PATH
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_seed(
    seed: int = RANDOM_SEED,
) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    os.environ[
        "PYTHONHASHSEED"
    ] = str(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================================
# FASTA
# ============================================================================

def load_fasta(
    fasta_path: Path,
) -> Dict[str, str]:
    """
    Load FASTA sequences.

    The first whitespace-delimited field of each
    FASTA header is used as the accession.
    """

    if not fasta_path.exists():

        raise FileNotFoundError(
            f"FASTA file not found: {fasta_path}"
        )

    sequences = {}

    current_id = None
    current_sequence = []

    with open(
        fasta_path,
        "r",
    ) as handle:

        for raw_line in handle:

            line = raw_line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_id is not None:

                    sequences[
                        current_id
                    ] = "".join(
                        current_sequence
                    ).upper()

                header = line[1:].strip()

                current_id = (
                    header.split()[0]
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
            ).upper()

    logger.info(
        "FASTA sequences loaded: %d",
        len(sequences),
    )

    return sequences


# ============================================================================
# DATASET
# ============================================================================

def load_split(
    path: Path,
    split_name: str,
) -> pd.DataFrame:

    if not path.exists():

        raise FileNotFoundError(
            f"{split_name} split not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "NCBIAccession",
        "HostClass",
        "SequenceHash",
        "VirusNCBITaxID",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{split_name} is missing columns: "
            f"{missing}"
        )

    logger.info(
        "%s split: %d records | class distribution: %s",
        split_name,
        len(df),
        df["HostClass"]
        .value_counts()
        .to_dict(),
    )

    return df


def calculate_sequence_hash(
    sequence: str,
) -> str:

    return hashlib.sha256(
        sequence.encode("utf-8")
    ).hexdigest()


def attach_sequences(
    df: pd.DataFrame,
    fasta_sequences: Dict[str, str],
    split_name: str,
) -> pd.DataFrame:
    """
    Attach FASTA sequences and verify
    SequenceHash integrity.
    """

    result = df.copy()

    sequences = []

    for accession in result[
        "NCBIAccession"
    ]:

        accession = str(
            accession
        )

        if accession not in fasta_sequences:

            raise ValueError(
                f"{split_name}: accession "
                f"{accession} missing from FASTA"
            )

        sequences.append(
            fasta_sequences[
                accession
            ]
        )

    result[
        "Sequence"
    ] = sequences

    calculated_hashes = (
        result["Sequence"]
        .map(calculate_sequence_hash)
        .astype(str)
        .str.lower()
    )

    expected_hashes = (
        result["SequenceHash"]
        .astype(str)
        .str.lower()
    )

    mismatch = (
        calculated_hashes
        != expected_hashes
    )

    if mismatch.any():

        examples = (
            result.loc[
                mismatch,
                "NCBIAccession",
            ]
            .astype(str)
            .tolist()[:10]
        )

        raise ValueError(
            f"{split_name}: "
            f"{mismatch.sum()} SequenceHash "
            f"mismatches. Examples: {examples}"
        )

    logger.info(
        "%s: sequence attachment and hash validation PASS",
        split_name,
    )

    return result


# ============================================================================
# LEAKAGE
# ============================================================================

def check_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, int]:
    """
    Check both accession leakage and exact sequence
    leakage between all dataset partitions.
    """

    train_accessions = set(
        train_df[
            "NCBIAccession"
        ]
        .astype(str)
    )

    val_accessions = set(
        val_df[
            "NCBIAccession"
        ]
        .astype(str)
    )

    test_accessions = set(
        test_df[
            "NCBIAccession"
        ]
        .astype(str)
    )

    train_hashes = set(
        train_df[
            "SequenceHash"
        ]
        .astype(str)
    )

    val_hashes = set(
        val_df[
            "SequenceHash"
        ]
        .astype(str)
    )

    test_hashes = set(
        test_df[
            "SequenceHash"
        ]
        .astype(str)
    )

    leakage = {

        "accession_train_validation":
            len(
                train_accessions
                & val_accessions
            ),

        "accession_train_test":
            len(
                train_accessions
                & test_accessions
            ),

        "accession_validation_test":
            len(
                val_accessions
                & test_accessions
            ),

        "hash_train_validation":
            len(
                train_hashes
                & val_hashes
            ),

        "hash_train_test":
            len(
                train_hashes
                & test_hashes
            ),

        "hash_validation_test":
            len(
                val_hashes
                & test_hashes
            ),
    }

    for name, value in leakage.items():

        logger.info(
            "%s: %d",
            name,
            value,
        )

        if value != 0:

            raise RuntimeError(
                f"Leakage detected: "
                f"{name}={value}"
            )

    logger.info(
        "Cross-split leakage validation: PASS"
    )

    return leakage


# ============================================================================
# TOKENISATION
# ============================================================================

def tokenize_genome(
    sequence: str,
    tokenizer,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
]:
    """
    Tokenise an entire genome without truncation.

    The model accepts at most 512 positions, so
    genomes are divided into 510-token chunks.
    """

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
            "Genome produced zero tokens."
        )

    chunks = []

    masks = []

    for start in range(
        0,
        len(input_ids),
        CHUNK_LENGTH,
    ):

        end = min(
            start + CHUNK_LENGTH,
            len(input_ids),
        )

        chunks.append(
            torch.tensor(
                input_ids[start:end],
                dtype=torch.long,
            )
        )

        masks.append(
            torch.tensor(
                attention_mask[start:end],
                dtype=torch.long,
            )
        )

    max_length = max(
        len(chunk)
        for chunk in chunks
    )

    padded_ids = torch.full(
        (
            len(chunks),
            max_length,
        ),
        tokenizer.pad_token_id,
        dtype=torch.long,
    )

    padded_masks = torch.zeros(
        (
            len(chunks),
            max_length,
        ),
        dtype=torch.long,
    )

    for index, (
        chunk_ids,
        chunk_mask,
    ) in enumerate(
        zip(chunks, masks)
    ):

        length = len(chunk_ids)

        padded_ids[
            index,
            :length,
        ] = chunk_ids

        padded_masks[
            index,
            :length,
        ] = chunk_mask

    return (
        padded_ids,
        padded_masks,
    )


# ============================================================================
# CHUNK STATISTICS
# ============================================================================

def calculate_chunk_statistics(
    df: pd.DataFrame,
    tokenizer,
    split_name: str,
) -> pd.DataFrame:

    token_counts = []

    chunk_counts = []

    logger.info(
        "Calculating chunk statistics: %s",
        split_name,
    )

    for sequence in df[
        "Sequence"
    ]:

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
            / CHUNK_LENGTH
        )

        token_counts.append(
            token_count
        )

        chunk_counts.append(
            chunk_count
        )

    result = pd.DataFrame({

        "split": split_name,

        "token_count":
            token_counts,

        "chunk_count":
            chunk_counts,
    })

    logger.info(
        "%s: median tokens %.1f | "
        "max tokens %d | "
        "median chunks %.1f | "
        "max chunks %d",
        split_name,
        result[
            "token_count"
        ].median(),
        result[
            "token_count"
        ].max(),
        result[
            "chunk_count"
        ].median(),
        result[
            "chunk_count"
        ].max(),
    )

    return result


# ============================================================================
# MODEL
# ============================================================================

class WholeGenomeLoRAClassifier(
    nn.Module
):
    """
    Whole-genome LoRA classifier.

    Genome
       |
       +-- chunk 1 -> backbone -> masked mean --+
       +-- chunk 2 -> backbone -> masked mean --+
       +-- ...                                  |
       +-- chunk n -> backbone -> masked mean --+
                                                  |
                                             MAX pooling
                                                  |
                                             FP32 classifier
                                                  |
                                               logits
    """

    def __init__(
        self,
        backbone,
        hidden_size: int,
        num_classes: int,
        pooling: str = "max",
        classifier_dropout: float = 0.10,
    ):

        super().__init__()

        self.backbone = backbone

        self.pooling = pooling

        self.dropout = nn.Dropout(
            classifier_dropout
        )

        self.classifier = nn.Linear(
            hidden_size,
            num_classes,
        )

        # Classifier is deliberately kept in FP32.
        self.classifier.float()

    @staticmethod
    def masked_mean(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Masked mean over tokens.
        """

        mask = (
            attention_mask
            .unsqueeze(-1)
            .to(hidden_states.dtype)
        )

        summed = (
            hidden_states * mask
        ).sum(dim=1)

        counts = (
            mask.sum(dim=1)
            .clamp(min=1.0)
        )

        return (
            summed / counts
        )

    def encode_chunks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden_states = (
            outputs.last_hidden_state
        )

        chunk_embeddings = (
            self.masked_mean(
                hidden_states,
                attention_mask,
            )
        )

        return chunk_embeddings

    def aggregate_genome(
        self,
        chunk_embeddings: torch.Tensor,
    ) -> torch.Tensor:

        if self.pooling == "max":

            return torch.max(
                chunk_embeddings,
                dim=0,
            ).values

        if self.pooling == "mean":

            return torch.mean(
                chunk_embeddings,
                dim=0,
            )

        raise ValueError(
            f"Unsupported genome pooling: "
            f"{self.pooling}"
        )

    def forward_genome(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        chunk_embeddings = (
            self.encode_chunks(
                input_ids,
                attention_mask,
            )
        )

        genome_embedding = (
            self.aggregate_genome(
                chunk_embeddings
            )
        )

        # ------------------------------------------------------------------
        # IMPORTANT DTYPE FIX
        #
        # Backbone + LoRA run in BF16.
        # Classifier is FP32.
        # Convert only the final genome representation to FP32.
        # ------------------------------------------------------------------

        genome_embedding = (
            genome_embedding.to(
                self.classifier.weight.dtype
            )
        )

        logits = self.classifier(
            self.dropout(
                genome_embedding
            )
        )

        return logits


# ============================================================================
# LORA VALIDATION
# ============================================================================

def validate_lora_parameters(
    model: WholeGenomeLoRAClassifier,
) -> None:

    total_parameters = 0

    trainable_parameters = 0

    invalid_trainable = []

    for name, parameter in (
        model.named_parameters()
    ):

        total_parameters += (
            parameter.numel()
        )

        if parameter.requires_grad:

            trainable_parameters += (
                parameter.numel()
            )

            if (
                "lora_" not in name
                and "classifier" not in name
            ):

                invalid_trainable.append(
                    name
                )

    if invalid_trainable:

        raise RuntimeError(
            "Unexpected trainable parameters:\n"
            + "\n".join(
                invalid_trainable[:20]
            )
        )

    percentage = (
        100.0
        * trainable_parameters
        / total_parameters
    )

    logger.info(
        "Total model parameters: %d",
        total_parameters,
    )

    logger.info(
        "Trainable parameters: %d",
        trainable_parameters,
    )

    logger.info(
        "Trainable percentage: %.4f%%",
        percentage,
    )

    logger.info(
        "LoRA target modules: %s",
        ", ".join(
            LORA_TARGET_MODULES
        ),
    )

    logger.info(
        "LoRA parameter count validation: PASS"
    )


# ============================================================================
# METRICS
# ============================================================================

def calculate_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_probability: Optional[
        List[float]
    ] = None,
) -> Dict[str, float]:

    metrics = {}

    metrics[
        "accuracy"
    ] = accuracy_score(
        y_true,
        y_pred,
    )

    metrics[
        "balanced_accuracy"
    ] = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    metrics[
        "macro_precision"
    ] = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    metrics[
        "macro_recall"
    ] = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    metrics[
        "macro_f1"
    ] = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    if y_probability is not None:

        try:

            metrics[
                "auc_roc"
            ] = roc_auc_score(
                y_true,
                y_probability,
            )

        except ValueError:

            metrics[
                "auc_roc"
            ] = float("nan")

    else:

        metrics[
            "auc_roc"
        ] = float("nan")

    return metrics


# ============================================================================
# EVALUATION
# ============================================================================

@torch.no_grad()
def evaluate(
    model: WholeGenomeLoRAClassifier,
    df: pd.DataFrame,
    tokenizer,
    label_to_id: Dict[str, int],
    criterion: nn.Module,
) -> Tuple[
    Dict[str, float],
    pd.DataFrame,
]:

    model.eval()

    losses = []

    y_true = []

    y_pred = []

    y_probability = []

    prediction_rows = []

    for _, row in df.iterrows():

        input_ids, attention_mask = (
            tokenize_genome(
                row["Sequence"],
                tokenizer,
            )
        )

        input_ids = input_ids.to(
            DEVICE
        )

        attention_mask = (
            attention_mask.to(
                DEVICE
            )
        )

        if USE_BF16:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):

                logits = (
                    model.forward_genome(
                        input_ids,
                        attention_mask,
                    )
                )

        else:

            logits = (
                model.forward_genome(
                    input_ids,
                    attention_mask,
                )
            )

        label = label_to_id[
            row["HostClass"]
        ]

        target = torch.tensor(
            [label],
            dtype=torch.long,
            device=DEVICE,
        )

        # ------------------------------------------------------------------
        # IMPORTANT DTYPE FIX
        #
        # CrossEntropyLoss uses FP32 class weights.
        # Ensure logits are FP32 before calculating the loss.
        # ------------------------------------------------------------------

        loss = criterion(
            logits.float().unsqueeze(0),
            target,
        )

        probabilities = torch.softmax(
            logits.float(),
            dim=-1,
        )

        prediction = int(
            torch.argmax(
                probabilities
            ).item()
        )

        probability_aves = float(
            probabilities[0].item()
        )

        probability_mammalia = float(
            probabilities[1].item()
        )

        losses.append(
            float(loss.item())
        )

        y_true.append(
            label
        )

        y_pred.append(
            prediction
        )

        y_probability.append(
            probability_mammalia
        )

        prediction_rows.append({

            "NCBIAccession":
                row["NCBIAccession"],

            "VirusNCBITaxID":
                row["VirusNCBITaxID"],

            "HostClass":
                row["HostClass"],

            "TrueLabel":
                label,

            "PredictedLabel":
                prediction,

            "ProbabilityAves":
                probability_aves,

            "ProbabilityMammalia":
                probability_mammalia,
        })

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_probability,
    )

    metrics[
        "loss"
    ] = float(
        np.mean(losses)
    )

    predictions = pd.DataFrame(
        prediction_rows
    )

    return (
        metrics,
        predictions,
    )


# ============================================================================
# TRAINING
# ============================================================================

def train_single_experiment(
    model: WholeGenomeLoRAClassifier,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tokenizer,
    label_to_id: Dict[str, int],
    class_weights: torch.Tensor,
    learning_rate: float,
    experiment_name: str,
) -> Tuple[
    Dict[str, float],
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, torch.Tensor],
]:

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    updates_per_epoch = math.ceil(
        len(train_df)
        / GRADIENT_ACCUMULATION_STEPS
    )

    max_updates = (
        updates_per_epoch
        * MAX_EPOCHS
    )

    warmup_steps = int(
        max_updates
        * WARMUP_RATIO
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max_updates,
        )
    )

    logger.info(
        "Optimizer updates per epoch: %d",
        updates_per_epoch,
    )

    logger.info(
        "Maximum optimizer updates: %d",
        max_updates,
    )

    logger.info(
        "Warmup steps: %d",
        warmup_steps,
    )

    history = []

    best_val_ba = -float("inf")

    best_epoch = 0

    patience_counter = 0

    best_val_metrics = None

    best_val_predictions = None

    best_state = None

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        logger.info("")

        logger.info(
            "-" * 70
        )

        logger.info(
            "EXPERIMENT %s — EPOCH %d/%d",
            experiment_name,
            epoch,
            MAX_EPOCHS,
        )

        logger.info(
            "-" * 70
        )

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        epoch_losses = []

        indices = list(
            range(len(train_df))
        )

        random.shuffle(indices)

        for step, index in enumerate(
            indices,
            start=1,
        ):

            row = train_df.iloc[
                index
            ]

            input_ids, attention_mask = (
                tokenize_genome(
                    row["Sequence"],
                    tokenizer,
                )
            )

            input_ids = input_ids.to(
                DEVICE
            )

            attention_mask = (
                attention_mask.to(
                    DEVICE
                )
            )

            label = label_to_id[
                row["HostClass"]
            ]

            target = torch.tensor(
                [label],
                dtype=torch.long,
                device=DEVICE,
            )

            if USE_BF16:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                ):

                    logits = (
                        model.forward_genome(
                            input_ids,
                            attention_mask,
                        )
                    )

                    # ------------------------------------------------------
                    # IMPORTANT DTYPE FIX
                    # ------------------------------------------------------

                    loss = criterion(
                        logits.float().unsqueeze(0),
                        target,
                    )

            else:

                logits = (
                    model.forward_genome(
                        input_ids,
                        attention_mask,
                    )
                )

                loss = criterion(
                    logits.float().unsqueeze(0),
                    target,
                )

            scaled_loss = (
                loss
                / GRADIENT_ACCUMULATION_STEPS
            )

            scaled_loss.backward()

            epoch_losses.append(
                float(loss.item())
            )

            update_step = (
                step
                % GRADIENT_ACCUMULATION_STEPS
                == 0
                or step == len(indices)
            )

            if update_step:

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                )

                optimizer.step()

                scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

        train_loss = float(
            np.mean(epoch_losses)
        )

        val_metrics, val_predictions = (
            evaluate(
                model=model,
                df=val_df,
                tokenizer=tokenizer,
                label_to_id=label_to_id,
                criterion=criterion,
            )
        )

        logger.info(
            "Epoch %d | train loss %.4f | "
            "val loss %.4f | val BA %.4f | "
            "val MacroF1 %.4f | val AUC %.4f",
            epoch,
            train_loss,
            val_metrics["loss"],
            val_metrics[
                "balanced_accuracy"
            ],
            val_metrics[
                "macro_f1"
            ],
            val_metrics[
                "auc_roc"
            ],
        )

        history.append({

            "experiment":
                experiment_name,

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "validation_loss":
                val_metrics["loss"],

            "validation_accuracy":
                val_metrics["accuracy"],

            "validation_balanced_accuracy":
                val_metrics[
                    "balanced_accuracy"
                ],

            "validation_macro_precision":
                val_metrics[
                    "macro_precision"
                ],

            "validation_macro_recall":
                val_metrics[
                    "macro_recall"
                ],

            "validation_macro_f1":
                val_metrics[
                    "macro_f1"
                ],

            "validation_auc_roc":
                val_metrics[
                    "auc_roc"
                ],

            "learning_rate":
                scheduler.get_last_lr()[0],
        })

        current_ba = val_metrics[
            "balanced_accuracy"
        ]

        if current_ba > best_val_ba:

            best_val_ba = current_ba

            best_epoch = epoch

            patience_counter = 0

            best_val_metrics = (
                val_metrics.copy()
            )

            best_val_predictions = (
                val_predictions.copy()
            )

            best_state = {

                key:
                    value.detach()
                    .cpu()
                    .clone()

                for key, value
                in model.state_dict().items()
            }

            logger.info(
                "New best validation BA: %.4f",
                best_val_ba,
            )

        else:

            patience_counter += 1

            logger.info(
                "No validation improvement. "
                "Patience %d/%d",
                patience_counter,
                EARLY_STOPPING_PATIENCE,
            )

            if (
                patience_counter
                >= EARLY_STOPPING_PATIENCE
            ):

                logger.info(
                    "Early stopping at epoch %d",
                    epoch,
                )

                break

    if best_state is None:

        raise RuntimeError(
            "No best model state was recorded."
        )

    model.load_state_dict(
        best_state
    )

    logger.info(
        "Best epoch: %d | "
        "best validation BA: %.4f",
        best_epoch,
        best_val_ba,
    )

    history_df = pd.DataFrame(
        history
    )

    return (
        best_val_metrics,
        history_df,
        best_val_predictions,
        best_state,
    )


# ============================================================================
# MODEL CONSTRUCTION
# ============================================================================

def build_lora_model(
    rank: int,
    num_classes: int,
) -> WholeGenomeLoRAClassifier:

    logger.info(
        "Loading Mistral-DNA backbone "
        "for LoRA rank %d...",
        rank,
    )

    if USE_BF16:

        backbone = AutoModel.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
        )

    else:

        backbone = AutoModel.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
        )

    hidden_size = (
        backbone.config.hidden_size
    )

    logger.info(
        "Backbone hidden size: %d",
        hidden_size,
    )

    max_positions = getattr(
        backbone.config,
        "max_position_embeddings",
        None,
    )

    logger.info(
        "Backbone maximum positions: %s",
        max_positions,
    )

    lora_config = LoraConfig(

        r=rank,

        lora_alpha=(
            rank
            * LORA_ALPHA_MULTIPLIER
        ),

        target_modules=
            LORA_TARGET_MODULES,

        lora_dropout=
            LORA_DROPOUT,

        bias="none",

        task_type=
            TaskType.FEATURE_EXTRACTION,
    )

    backbone = get_peft_model(
        backbone,
        lora_config,
    )

    model = (
        WholeGenomeLoRAClassifier(
            backbone=backbone,
            hidden_size=hidden_size,
            num_classes=num_classes,
            pooling=GENOME_POOLING,
            classifier_dropout=
                CLASSIFIER_DROPOUT,
        )
    )

    model.to(
        DEVICE
    )

    # Explicitly keep classifier in FP32.
    model.classifier.float()

    logger.info(
        "Backbone/model converted to "
        "bfloat16 where appropriate."
        if USE_BF16
        else
        "Model using float32."
    )

    validate_lora_parameters(
        model
    )

    return model


# ============================================================================
# SINGLE EXPERIMENT
# ============================================================================

def run_single_experiment(
    rank: int,
    learning_rate: float,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tokenizer,
    label_to_id: Dict[str, int],
    class_weights: torch.Tensor,
    experiment_name: str,
) -> Tuple[
    Dict[str, float],
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, torch.Tensor],
]:

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "LoRA EXPERIMENT: %s",
        experiment_name,
    )

    logger.info(
        "=" * 70
    )

    logger.info(
        "Rank: %d",
        rank,
    )

    logger.info(
        "Learning rate: %.2e",
        learning_rate,
    )

    logger.info(
        "Alpha: %d",
        rank * LORA_ALPHA_MULTIPLIER,
    )

    logger.info(
        "Pooling: %s",
        GENOME_POOLING,
    )

    logger.info(
        "Max epochs: %d",
        MAX_EPOCHS,
    )

    logger.info(
        "Early stopping patience: %d",
        EARLY_STOPPING_PATIENCE,
    )

    start_time = time.time()

    model = build_lora_model(
        rank=rank,
        num_classes=len(label_to_id),
    )

    (
        metrics,
        history,
        val_predictions,
        best_state,
    ) = train_single_experiment(

        model=model,

        train_df=train_df,

        val_df=val_df,

        tokenizer=tokenizer,

        label_to_id=label_to_id,

        class_weights=class_weights,

        learning_rate=learning_rate,

        experiment_name=experiment_name,
    )

    runtime_minutes = (
        time.time()
        - start_time
    ) / 60.0

    metrics["rank"] = rank

    metrics[
        "learning_rate"
    ] = learning_rate

    metrics[
        "runtime_minutes"
    ] = runtime_minutes

    metrics[
        "experiment"
    ] = experiment_name

    logger.info(
        "Experiment %s completed in %.2f minutes.",
        experiment_name,
        runtime_minutes,
    )

    return (
        metrics,
        history,
        val_predictions,
        best_state,
    )


# ============================================================================
# SAVE SELECTED MODEL
# ============================================================================

def save_selected_model(
    model: WholeGenomeLoRAClassifier,
    rank: int,
    learning_rate: float,
    validation_metrics: Dict[str, float],
) -> None:

    if BEST_MODEL_DIR.exists():

        shutil.rmtree(
            BEST_MODEL_DIR
        )

    BEST_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.backbone.save_pretrained(
        BEST_MODEL_DIR
    )

    torch.save(
        model.classifier.state_dict(),
        BEST_MODEL_DIR
        / "classifier.pt",
    )

    metadata = {

        "model_name":
            MODEL_NAME,

        "target":
            "HostClass",

        "classes":
            [
                "aves",
                "mammalia",
            ],

        "rank":
            rank,

        "alpha":
            rank
            * LORA_ALPHA_MULTIPLIER,

        "learning_rate":
            learning_rate,

        "lora_dropout":
            LORA_DROPOUT,

        "target_modules":
            LORA_TARGET_MODULES,

        "chunk_length":
            CHUNK_LENGTH,

        "within_chunk_pooling":
            WITHIN_CHUNK_POOLING,

        "genome_pooling":
            GENOME_POOLING,

        "classifier_dropout":
            CLASSIFIER_DROPOUT,

        "random_seed":
            RANDOM_SEED,

        "validation_metrics":
            validation_metrics,
    }

    with open(
        BEST_MODEL_DIR
        / "metadata.json",
        "w",
    ) as handle:

        json.dump(
            metadata,
            handle,
            indent=2,
        )

    logger.info(
        "Selected model saved to: %s",
        BEST_MODEL_DIR,
    )


# ============================================================================
# CLEANUP
# ============================================================================

def cleanup_memory() -> None:

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================================
# MAIN
# ============================================================================

def main():

    set_seed()

    logger.info(
        "=" * 70
    )

    logger.info(
        "STAGE 08 — WHOLE-GENOME LoRA FINE-TUNING"
    )

    logger.info(
        "=" * 70
    )

    logger.info(
        "Project root: %s",
        PROJECT_ROOT,
    )

    logger.info(
        "Model: %s",
        MODEL_NAME,
    )

    logger.info(
        "Target: HostClass"
    )

    logger.info(
        "Classes: aves, mammalia"
    )

    logger.info(
        "Maximum model positions: 512"
    )

    logger.info(
        "Chunk token length: %d",
        CHUNK_LENGTH,
    )

    logger.info(
        "Within-chunk pooling: %s",
        WITHIN_CHUNK_POOLING,
    )

    logger.info(
        "Genome aggregation: %s",
        GENOME_POOLING,
    )

    logger.info(
        "LoRA ranks: %s",
        LORA_RANKS,
    )

    logger.info(
        "Rank-search learning rate: %.2e",
        RANK_SEARCH_LR,
    )

    logger.info(
        "Learning-rate search values: %s",
        LEARNING_RATE_VALUES,
    )

    logger.info(
        "Maximum epochs: %d",
        MAX_EPOCHS,
    )

    logger.info(
        "Early stopping patience: %d",
        EARLY_STOPPING_PATIENCE,
    )

    logger.info(
        "Gradient accumulation: %d",
        GRADIENT_ACCUMULATION_STEPS,
    )

    logger.info(
        "Device: %s",
        DEVICE,
    )

    if torch.cuda.is_available():

        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(0),
        )

        logger.info(
            "CUDA version: %s",
            torch.version.cuda,
        )

    logger.info(
        "Mixed precision: %s",
        "bfloat16"
        if USE_BF16
        else "disabled",
    )

    logger.info(
        "Random seed: %d",
        RANDOM_SEED,
    )

    # ======================================================================
    # LOAD DATA
    # ======================================================================

    logger.info(
        "Loading dataset splits..."
    )

    train_df = load_split(
        TRAIN_PATH,
        "train",
    )

    val_df = load_split(
        VAL_PATH,
        "validation",
    )

    test_df = load_split(
        TEST_PATH,
        "test",
    )

    fasta_sequences = load_fasta(
        FASTA_PATH
    )

    train_df = attach_sequences(
        train_df,
        fasta_sequences,
        "train",
    )

    val_df = attach_sequences(
        val_df,
        fasta_sequences,
        "validation",
    )

    test_df = attach_sequences(
        test_df,
        fasta_sequences,
        "test",
    )

    check_leakage(
        train_df,
        val_df,
        test_df,
    )

    # ======================================================================
    # TOKENIZER
    # ======================================================================

    logger.info(
        "Loading tokenizer: %s",
        MODEL_NAME,
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    logger.info(
        "Tokenizer vocabulary size: %d",
        len(tokenizer),
    )

    logger.info(
        "Tokenizer pad token: %s",
        tokenizer.pad_token,
    )

    # ======================================================================
    # CHUNK STATISTICS
    # ======================================================================

    statistics = []

    statistics.append(
        calculate_chunk_statistics(
            train_df,
            tokenizer,
            "train",
        )
    )

    statistics.append(
        calculate_chunk_statistics(
            val_df,
            tokenizer,
            "validation",
        )
    )

    statistics.append(
        calculate_chunk_statistics(
            test_df,
            tokenizer,
            "test",
        )
    )

    statistics_df = pd.concat(
        statistics,
        ignore_index=True,
    )

    statistics_df.to_csv(
        METRICS_DIR
        / "lora_chunk_statistics.csv",
        index=False,
    )

    # ======================================================================
    # LABELS
    # ======================================================================

    classes = sorted(
        train_df[
            "HostClass"
        ]
        .unique()
        .tolist()
    )

    expected_classes = [
        "aves",
        "mammalia",
    ]

    if classes != expected_classes:

        raise ValueError(
            f"Unexpected HostClass values: "
            f"{classes}. Expected: "
            f"{expected_classes}"
        )

    label_to_id = {
        label: index
        for index, label
        in enumerate(classes)
    }

    id_to_label = {
        index: label
        for label, index
        in label_to_id.items()
    }

    train_counts = (
        train_df[
            "HostClass"
        ]
        .value_counts()
        .to_dict()
    )

    logger.info(
        "Training class counts: %s",
        train_counts,
    )

    total_train = len(
        train_df
    )

    class_weight_values = []

    for class_name in classes:

        count = train_counts[
            class_name
        ]

        weight = (
            total_train
            / (
                len(classes)
                * count
            )
        )

        class_weight_values.append(
            weight
        )

    class_weights = torch.tensor(
        class_weight_values,
        dtype=torch.float32,
        device=DEVICE,
    )

    logger.info(
        "Class weights: %s",
        {
            classes[index]:
                round(
                    class_weight_values[
                        index
                    ],
                    6,
                )

            for index in range(
                len(classes)
            )
        },
    )

    # ======================================================================
    # PHASE 1 — RANK SEARCH
    # ======================================================================

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "PHASE 1 — LoRA RANK SEARCH"
    )

    logger.info(
        "=" * 70
    )

    rank_results = []

    all_histories = []

    for rank in LORA_RANKS:

        experiment_name = (
            f"rank_{rank}_lr_"
            f"{RANK_SEARCH_LR:g}"
        )

        (
            metrics,
            history,
            _,
            _,
        ) = run_single_experiment(

            rank=rank,

            learning_rate=
                RANK_SEARCH_LR,

            train_df=train_df,

            val_df=val_df,

            tokenizer=tokenizer,

            label_to_id=label_to_id,

            class_weights=class_weights,

            experiment_name=
                experiment_name,
        )

        rank_results.append(
            metrics
        )

        all_histories.append(
            history
        )

        cleanup_memory()

    rank_results_df = pd.DataFrame(
        rank_results
    )

    rank_results_df = (
        rank_results_df
        .sort_values(
            "balanced_accuracy",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    rank_results_df.to_csv(
        METRICS_DIR
        / "lora_rank_search_results.csv",
        index=False,
    )

    best_rank = int(
        rank_results_df.iloc[0][
            "rank"
        ]
    )

    logger.info(
        "Best LoRA rank: %d",
        best_rank,
    )

    logger.info(
        "Best rank validation BA: %.4f",
        rank_results_df.iloc[0][
            "balanced_accuracy"
        ],
    )

    # ======================================================================
    # PHASE 2 — LEARNING RATE SEARCH
    # ======================================================================

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "PHASE 2 — LEARNING-RATE SEARCH"
    )

    logger.info(
        "=" * 70
    )

    learning_rate_results = []

    for learning_rate in (
        LEARNING_RATE_VALUES
    ):

        experiment_name = (
            f"rank_{best_rank}_lr_"
            f"{learning_rate:g}"
        )

        (
            metrics,
            history,
            _,
            _,
        ) = run_single_experiment(

            rank=best_rank,

            learning_rate=
                learning_rate,

            train_df=train_df,

            val_df=val_df,

            tokenizer=tokenizer,

            label_to_id=label_to_id,

            class_weights=class_weights,

            experiment_name=
                experiment_name,
        )

        learning_rate_results.append(
            metrics
        )

        all_histories.append(
            history
        )

        cleanup_memory()

    learning_rate_results_df = (
        pd.DataFrame(
            learning_rate_results
        )
    )

    learning_rate_results_df = (
        learning_rate_results_df
        .sort_values(
            "balanced_accuracy",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    learning_rate_results_df.to_csv(
        METRICS_DIR
        / "lora_learning_rate_search_results.csv",
        index=False,
    )

    best_learning_rate = float(
        learning_rate_results_df.iloc[0][
            "learning_rate"
        ]
    )

    logger.info(
        "Best learning rate: %.2e",
        best_learning_rate,
    )

    logger.info(
        "Best LR validation BA: %.4f",
        learning_rate_results_df.iloc[0][
            "balanced_accuracy"
        ],
    )

    # ======================================================================
    # COMBINED HYPERPARAMETER RESULTS
    # ======================================================================

    hyperparameter_results = pd.concat(
        [
            rank_results_df.assign(
                search_phase=
                    "rank_search"
            ),
            learning_rate_results_df.assign(
                search_phase=
                    "learning_rate_search"
            ),
        ],
        ignore_index=True,
    )

    hyperparameter_results.to_csv(
        METRICS_DIR
        / "lora_hyperparameter_search_results.csv",
        index=False,
    )

    history_df = pd.concat(
        all_histories,
        ignore_index=True,
    )

    history_df.to_csv(
        METRICS_DIR
        / "lora_training_history.csv",
        index=False,
    )

    # ======================================================================
    # PHASE 3 — FINAL SELECTED CONFIGURATION
    # ======================================================================

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "PHASE 3 — FINAL SELECTED LoRA MODEL"
    )

    logger.info(
        "=" * 70
    )

    final_experiment_name = (
        f"final_rank_{best_rank}_"
        f"lr_{best_learning_rate:g}"
    )

    (
        final_metrics,
        final_history,
        final_val_predictions,
        final_best_state,
    ) = run_single_experiment(

        rank=best_rank,

        learning_rate=
            best_learning_rate,

        train_df=train_df,

        val_df=val_df,

        tokenizer=tokenizer,

        label_to_id=label_to_id,

        class_weights=class_weights,

        experiment_name=
            final_experiment_name,
    )

    # ======================================================================
    # RECONSTRUCT SELECTED MODEL
    # ======================================================================

    logger.info(
        "Reconstructing selected model "
        "for final evaluation..."
    )

    final_model = build_lora_model(
        rank=best_rank,
        num_classes=len(classes),
    )

    final_model.load_state_dict(
        final_best_state
    )

    # Save selected model.
    save_selected_model(
        model=final_model,
        rank=best_rank,
        learning_rate=
            best_learning_rate,
        validation_metrics=
            final_metrics,
    )

    # ======================================================================
    # FINAL TEST
    # ======================================================================

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "PHASE 4 — FINAL TEST EVALUATION"
    )

    logger.info(
        "=" * 70
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    test_metrics, test_predictions = (
        evaluate(

            model=final_model,

            df=test_df,

            tokenizer=tokenizer,

            label_to_id=label_to_id,

            criterion=criterion,
        )
    )

    logger.info(
        "FINAL TEST RESULTS"
    )

    logger.info(
        "Accuracy: %.4f",
        test_metrics[
            "accuracy"
        ],
    )

    logger.info(
        "Balanced accuracy: %.4f",
        test_metrics[
            "balanced_accuracy"
        ],
    )

    logger.info(
        "Macro precision: %.4f",
        test_metrics[
            "macro_precision"
        ],
    )

    logger.info(
        "Macro recall: %.4f",
        test_metrics[
            "macro_recall"
        ],
    )

    logger.info(
        "Macro F1: %.4f",
        test_metrics[
            "macro_f1"
        ],
    )

    logger.info(
        "ROC-AUC: %.4f",
        test_metrics[
            "auc_roc"
        ],
    )

    logger.info(
        "Test loss: %.4f",
        test_metrics[
            "loss"
        ],
    )

    # ======================================================================
    # TEST PREDICTIONS
    # ======================================================================

    test_predictions[
        "TrueClass"
    ] = (
        test_predictions[
            "TrueLabel"
        ]
        .map(id_to_label)
    )

    test_predictions[
        "PredictedClass"
    ] = (
        test_predictions[
            "PredictedLabel"
        ]
        .map(id_to_label)
    )

    test_predictions.to_csv(
        PREDICTIONS_DIR
        / "lora_test_predictions.csv",
        index=False,
    )

    # ======================================================================
    # CONFUSION MATRIX
    # ======================================================================

    y_true = (
        test_predictions[
            "TrueLabel"
        ]
        .astype(int)
        .tolist()
    )

    y_pred = (
        test_predictions[
            "PredictedLabel"
        ]
        .astype(int)
        .tolist()
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[
            0,
            1,
        ],
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "true_aves",
            "true_mammalia",
        ],
        columns=[
            "pred_aves",
            "pred_mammalia",
        ],
    )

    cm_df.to_csv(
        METRICS_DIR
        / "lora_test_confusion_matrix.csv"
    )

    # ======================================================================
    # CLASSIFICATION REPORT
    # ======================================================================

    report = classification_report(
        y_true,
        y_pred,
        labels=[
            0,
            1,
        ],
        target_names=[
            "aves",
            "mammalia",
        ],
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(
            report
        ).transpose()
    )

    report_df.to_csv(
        METRICS_DIR
        / "lora_test_classification_report.csv"
    )

    # ======================================================================
    # FINAL SUMMARY
    # ======================================================================

    total_parameters = sum(
        parameter.numel()
        for parameter
        in final_model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in final_model.parameters()
        if parameter.requires_grad
    )

    summary = {

        "model":
            MODEL_NAME,

        "target":
            "HostClass",

        "classes":
            "aves,mammalia",

        "train_records":
            len(train_df),

        "validation_records":
            len(val_df),

        "test_records":
            len(test_df),

        "pooling":
            GENOME_POOLING,

        "within_chunk_pooling":
            WITHIN_CHUNK_POOLING,

        "chunk_length":
            CHUNK_LENGTH,

        "lora_rank":
            best_rank,

        "lora_alpha":
            (
                best_rank
                * LORA_ALPHA_MULTIPLIER
            ),

        "lora_dropout":
            LORA_DROPOUT,

        "learning_rate":
            best_learning_rate,

        "weight_decay":
            WEIGHT_DECAY,

        "max_epochs":
            MAX_EPOCHS,

        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,

        "gradient_accumulation":
            GRADIENT_ACCUMULATION_STEPS,

        "total_parameters":
            total_parameters,

        "trainable_parameters":
            trainable_parameters,

        "trainable_percentage":
            (
                100.0
                * trainable_parameters
                / total_parameters
            ),

        "test_accuracy":
            test_metrics[
                "accuracy"
            ],

        "test_balanced_accuracy":
            test_metrics[
                "balanced_accuracy"
            ],

        "test_macro_precision":
            test_metrics[
                "macro_precision"
            ],

        "test_macro_recall":
            test_metrics[
                "macro_recall"
            ],

        "test_macro_f1":
            test_metrics[
                "macro_f1"
            ],

        "test_auc_roc":
            test_metrics[
                "auc_roc"
            ],

        "test_loss":
            test_metrics[
                "loss"
            ],
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_df.to_csv(
        METRICS_DIR
        / "lora_summary.csv",
        index=False,
    )

    # ======================================================================
    # SAVE FINAL TRAINING HISTORY
    # ======================================================================

    final_history.to_csv(
        METRICS_DIR
        / "lora_final_training_history.csv",
        index=False,
    )

    final_val_predictions.to_csv(
        METRICS_DIR
        / "lora_best_validation_predictions.csv",
        index=False,
    )

    # ======================================================================
    # FINISH
    # ======================================================================

    del final_model

    cleanup_memory()

    logger.info("")

    logger.info(
        "=" * 70
    )

    logger.info(
        "STAGE 08 COMPLETED SUCCESSFULLY"
    )

    logger.info(
        "=" * 70
    )

    logger.info(
        "Selected LoRA rank: %d",
        best_rank,
    )

    logger.info(
        "Selected learning rate: %.2e",
        best_learning_rate,
    )

    logger.info(
        "Final test balanced accuracy: %.4f",
        test_metrics[
            "balanced_accuracy"
        ],
    )

    logger.info(
        "Final test Macro F1: %.4f",
        test_metrics[
            "macro_f1"
        ],
    )

    logger.info(
        "Final test ROC-AUC: %.4f",
        test_metrics[
            "auc_roc"
        ],
    )

    logger.info(
        "Results directory: %s",
        METRICS_DIR,
    )

    logger.info(
        "Model directory: %s",
        BEST_MODEL_DIR,
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    main()
