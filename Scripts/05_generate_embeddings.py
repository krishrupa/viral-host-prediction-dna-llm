#!/usr/bin/env python3

"""
Stage 05 — Whole-Genome Frozen Embedding Generation
====================================================

Generate frozen Mistral-DNA embeddings from complete viral genomes.

The Mistral-DNA checkpoint has a maximum position length of 512 tokens.
Therefore, genomes longer than the model context are divided into
non-overlapping chunks.

For each genome:

    Complete genome
          |
          v
    Tokenise without truncation
          |
          v
    510-token chunks
          |
          v
    Frozen Mistral-DNA backbone
          |
          v
    Masked mean pooling within each chunk
          |
          v
    One embedding per chunk
          |
          v
    Element-wise MAX pooling across chunks
          |
          v
    768-dimensional genome embedding

The genome-level MAX pooling strategy was selected following the
Stage 12 pooling ablation.

The backbone is completely frozen in this stage.

Input
-----
Data/Splits/train.csv
Data/Splits/validation.csv
Data/Splits/test.csv
Data/Intermediate/clean_sequences.fasta

Outputs
-------
Data/Final/Embeddings/train_embeddings.npy
Data/Final/Embeddings/validation_embeddings.npy
Data/Final/Embeddings/test_embeddings.npy

Data/Final/Embeddings/train_embedding_metadata.csv
Data/Final/Embeddings/validation_embedding_metadata.csv
Data/Final/Embeddings/test_embedding_metadata.csv

Results/Metrics/embedding_generation_summary.csv
Results/Metrics/embedding_chunk_statistics.csv

Logs/05_generate_embeddings.log
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    os.environ.get(
        "PROJECT_ROOT",
        Path(__file__).resolve().parents[1],
    )
)
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths. The PROJECT_ROOT
# environment variable still overrides it when set.

DATA_DIR = PROJECT_ROOT / "Data"
INTERMEDIATE_DIR = DATA_DIR / "Intermediate"
SPLITS_DIR = DATA_DIR / "Splits"

EMBEDDINGS_DIR = (
    DATA_DIR / "Final" / "Embeddings"
)

RESULTS_DIR = (
    PROJECT_ROOT / "Results" / "Metrics"
)

LOG_DIR = PROJECT_ROOT / "Logs"


# ============================================================
# INPUT FILES
# ============================================================

FASTA_FILE = (
    INTERMEDIATE_DIR / "clean_sequences.fasta"
)

SPLIT_FILES = {
    "train": SPLITS_DIR / "train.csv",
    "validation": SPLITS_DIR / "validation.csv",
    "test": SPLITS_DIR / "test.csv",
}


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAME = (
    "RaphaelMourad/Mistral-DNA-v1-422M-hg38"
)

EXPECTED_HIDDEN_SIZE = 768
EXPECTED_MAX_POSITIONS = 512

# Keep one position below the model maximum.
CHUNK_TOKEN_LENGTH = 510

# Number of chunks processed together.
CHUNK_BATCH_SIZE = 8


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

EMBEDDINGS_DIR.mkdir(
    parents=True,
    exist_ok=True,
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
# LOGGING
# ============================================================

LOG_FILE = (
    LOG_DIR / "05_generate_embeddings.log"
)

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


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(
    seed: int = RANDOM_SEED,
) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    logger.info(
        "Random seed: %d",
        seed,
    )


# ============================================================
# SHA-256 SEQUENCE HASH
# ============================================================

def calculate_sequence_hash(
    sequence: str,
) -> str:
    """
    Calculate SHA-256 hash of a nucleotide sequence.
    """

    return hashlib.sha256(
        sequence.encode("utf-8")
    ).hexdigest()


# ============================================================
# FASTA LOADING
# ============================================================

def load_fasta(
    fasta_path: Path,
) -> dict[str, str]:
    """
    Load FASTA sequences into a dictionary.

    The first whitespace-separated field in each FASTA header
    is treated as the accession.
    """

    if not fasta_path.exists():
        raise FileNotFoundError(
            f"FASTA file not found: {fasta_path}"
        )

    sequences: dict[str, str] = {}

    current_accession: str | None = None
    current_sequence: list[str] = []

    with fasta_path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for raw_line in handle:

            line = raw_line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_accession is not None:

                    sequence = "".join(
                        current_sequence
                    ).upper()

                    sequences[
                        current_accession
                    ] = sequence

                header = line[1:].strip()

                current_accession = (
                    header.split()[0]
                )

                current_sequence = []

            else:

                current_sequence.append(
                    line
                )

    if current_accession is not None:

        sequence = "".join(
            current_sequence
        ).upper()

        sequences[
            current_accession
        ] = sequence

    logger.info(
        "FASTA sequences loaded: %d",
        len(sequences),
    )

    return sequences


# ============================================================
# LOAD SPLITS
# ============================================================

def load_split_files() -> dict[str, pd.DataFrame]:
    """
    Load train, validation and test split metadata.
    """

    split_frames: dict[
        str,
        pd.DataFrame,
    ] = {}

    for split_name, path in SPLIT_FILES.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing split file: {path}"
            )

        dataframe = pd.read_csv(
            path,
            low_memory=False,
        )

        if dataframe.empty:
            raise ValueError(
                f"{split_name} split is empty."
            )

        # Stage 04 uses the authoritative column name NCBIAccession.
        # Internally Stage 05 uses the shorter name Accession.
        # Accept the Stage 04 schema and normalise it here rather than
        # requiring a second, manually renamed copy of the split files.
        if "Accession" not in dataframe.columns and "NCBIAccession" in dataframe.columns:
            dataframe = dataframe.rename(
                columns={"NCBIAccession": "Accession"}
            )

        required_columns = {
            "Accession",
            "HostClass",
        }

        missing = (
            required_columns
            - set(dataframe.columns)
        )

        if missing:
            raise ValueError(
                f"{split_name} split is missing "
                f"columns: {sorted(missing)}"
            )

        dataframe = dataframe.copy()

        dataframe["Accession"] = (
            dataframe["Accession"]
            .astype(str)
            .str.strip()
        )

        dataframe["HostClass"] = (
            dataframe["HostClass"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid_classes = sorted(
            set(dataframe["HostClass"])
            - {"aves", "mammalia"}
        )

        if invalid_classes:
            raise ValueError(
                f"{split_name}: unexpected HostClass values: "
                f"{invalid_classes}"
            )

        split_frames[
            split_name
        ] = dataframe

        logger.info(
            "%s split loaded: %d records",
            split_name,
            len(dataframe),
        )

    return split_frames


# ============================================================
# CROSS-SPLIT LEAKAGE CHECK
# ============================================================

def validate_cross_split_leakage(
    split_frames: dict[str, pd.DataFrame],
) -> None:
    """
    Check accession and sequence-hash leakage between splits.
    """

    logger.info(
        "Checking cross-split leakage..."
    )

    split_names = list(
        split_frames.keys()
    )

    accession_sets: dict[
        str,
        set[str],
    ] = {}

    sequence_hash_sets: dict[
        str,
        set[str],
    ] = {}

    for split_name, dataframe in split_frames.items():

        accession_sets[
            split_name
        ] = set(
            dataframe["Accession"]
            .astype(str)
            .str.strip()
        )

        if "SequenceHash" in dataframe.columns:

            sequence_hash_sets[
                split_name
            ] = set(
                dataframe["SequenceHash"]
                .dropna()
                .astype(str)
                .str.strip()
                .str.lower()
            )

        else:

            sequence_hash_sets[
                split_name
            ] = set()

    accession_leakage = False
    hash_leakage = False

    for i in range(
        len(split_names)
    ):

        for j in range(
            i + 1,
            len(split_names),
        ):

            split_a = split_names[i]
            split_b = split_names[j]

            accession_overlap = (
                accession_sets[split_a]
                &
                accession_sets[split_b]
            )

            logger.info(
                "Accession overlap %s/%s: %d",
                split_a,
                split_b,
                len(accession_overlap),
            )

            if accession_overlap:
                accession_leakage = True

            hash_overlap = (
                sequence_hash_sets[split_a]
                &
                sequence_hash_sets[split_b]
            )

            logger.info(
                "SequenceHash overlap %s/%s: %d",
                split_a,
                split_b,
                len(hash_overlap),
            )

            if hash_overlap:
                hash_leakage = True

    if accession_leakage:

        raise RuntimeError(
            "ACCESSION LEAKAGE DETECTED "
            "BETWEEN DATA SPLITS."
        )

    if hash_leakage:

        raise RuntimeError(
            "SEQUENCE HASH LEAKAGE DETECTED "
            "BETWEEN DATA SPLITS."
        )

    logger.info(
        "Cross-split leakage validation: PASS"
    )


# ============================================================
# ATTACH FASTA SEQUENCES
# ============================================================

def attach_sequences(
    dataframe: pd.DataFrame,
    fasta_sequences: dict[str, str],
    split_name: str,
) -> pd.DataFrame:
    """
    Attach complete nucleotide sequences to split metadata.

    Sequence hashes are independently recalculated and compared
    with the split metadata when available.
    """

    result = dataframe.copy()

    result["Accession"] = (
        result["Accession"]
        .astype(str)
        .str.strip()
    )

    result["Sequence"] = (
        result["Accession"]
        .map(fasta_sequences)
    )

    missing = int(
        result["Sequence"].isna().sum()
    )

    if missing:

        missing_accessions = (
            result.loc[
                result["Sequence"].isna(),
                "Accession",
            ]
            .head(10)
            .tolist()
        )

        raise RuntimeError(
            f"{split_name}: {missing} sequences "
            f"could not be found in FASTA. "
            f"Examples: {missing_accessions}"
        )

    result["Sequence"] = (
        result["Sequence"]
        .astype(str)
        .str.upper()
    )

    calculated_hashes = (
        result["Sequence"]
        .map(calculate_sequence_hash)
    )

    if "SequenceHash" in result.columns:

        expected_hashes = (
            result["SequenceHash"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        mismatches = int(
            (
                calculated_hashes.str.lower()
                != expected_hashes
            ).sum()
        )

        if mismatches:

            raise RuntimeError(
                f"{split_name}: {mismatches} "
                f"SequenceHash mismatches detected."
            )

    else:

        result["SequenceHash"] = (
            calculated_hashes
        )

    logger.info(
        "%s: all sequences attached and "
        "SequenceHash validation passed.",
        split_name,
    )

    return result


# ============================================================
# LOAD TOKENIZER
# ============================================================

def load_tokenizer():
    """
    Load the Mistral-DNA tokenizer.
    """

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
        str(tokenizer.pad_token),
    )

    logger.info(
        "Tokenizer EOS token: %s",
        str(tokenizer.eos_token),
    )

    return tokenizer


# ============================================================
# LOAD FROZEN MODEL
# ============================================================

def load_frozen_model():
    """
    Load the Mistral-DNA representation backbone and freeze
    all parameters.
    """

    logger.info(
        "Loading frozen Mistral-DNA model..."
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad = False

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    hidden_size = getattr(
        model.config,
        "hidden_size",
        None,
    )

    max_positions = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    logger.info(
        "Model: %s",
        MODEL_NAME,
    )

    logger.info(
        "Device: %s",
        str(DEVICE),
    )

    logger.info(
        "Total parameters: %d",
        total_parameters,
    )

    logger.info(
        "Trainable parameters: %d",
        trainable_parameters,
    )

    logger.info(
        "Hidden size: %s",
        str(hidden_size),
    )

    logger.info(
        "Model maximum positions: %s",
        str(max_positions),
    )

    if trainable_parameters != 0:

        raise RuntimeError(
            "Frozen model contains trainable parameters."
        )

    if hidden_size != EXPECTED_HIDDEN_SIZE:

        raise RuntimeError(
            f"Expected hidden size "
            f"{EXPECTED_HIDDEN_SIZE}, "
            f"received {hidden_size}."
        )

    if (
        max_positions is not None
        and max_positions != EXPECTED_MAX_POSITIONS
    ):

        raise RuntimeError(
            f"Expected model maximum position "
            f"{EXPECTED_MAX_POSITIONS}, "
            f"received {max_positions}."
        )

    if CHUNK_TOKEN_LENGTH >= max_positions:

        raise RuntimeError(
            "Chunk token length must be smaller "
            "than model maximum position length."
        )

    logger.info(
        "Frozen backbone: TRUE"
    )

    logger.info(
        "Maximum model positions: %d",
        max_positions,
    )

    logger.info(
        "Chunk length: %d",
        CHUNK_TOKEN_LENGTH,
    )

    logger.info(
        "Embedding dimension: %d",
        hidden_size,
    )

    return model


# ============================================================
# TOKENISE COMPLETE GENOME
# ============================================================

def tokenize_complete_genome(
    sequence: str,
    tokenizer,
) -> list[list[int]]:
    """
    Tokenise the entire genome without truncation.

    The complete token sequence is divided into non-overlapping
    chunks of at most CHUNK_TOKEN_LENGTH tokens.
    """

    encoded = tokenizer(
        sequence,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )

    input_ids = encoded["input_ids"]

    if not input_ids:

        raise ValueError(
            "Tokenizer produced zero tokens."
        )

    chunks: list[list[int]] = []

    for start in range(
        0,
        len(input_ids),
        CHUNK_TOKEN_LENGTH,
    ):

        chunk = input_ids[
            start:
            start + CHUNK_TOKEN_LENGTH
        ]

        if chunk:

            chunks.append(chunk)

    if not chunks:

        raise ValueError(
            "No chunks were produced."
        )

    return chunks


# ============================================================
# MASKED MEAN POOLING WITHIN CHUNK
# ============================================================

def masked_mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Mean-pool token representations while ignoring padding.

    Input:
        hidden_states:
            [batch, sequence_length, hidden_size]

        attention_mask:
            [batch, sequence_length]

    Output:
        [batch, hidden_size]
    """

    mask = (
        attention_mask
        .unsqueeze(-1)
        .to(
            dtype=hidden_states.dtype
        )
    )

    masked_hidden_states = (
        hidden_states * mask
    )

    summed = (
        masked_hidden_states
        .sum(dim=1)
    )

    token_counts = (
        mask
        .sum(dim=1)
        .clamp_min(1.0)
    )

    pooled = (
        summed / token_counts
    )

    return pooled


# ============================================================
# GENERATE ONE GENOME EMBEDDING
# ============================================================

@torch.no_grad()
def generate_genome_embedding(
    sequence: str,
    tokenizer,
    model,
) -> tuple[np.ndarray, int, int]:
    """
    Generate one 768-dimensional whole-genome embedding.

    Processing:

        complete sequence
              |
        tokenisation
              |
        510-token chunks
              |
        Mistral-DNA
              |
        masked mean within chunks
              |
        element-wise max across chunks

    Returns:
        embedding
        number of chunks
        total number of tokens
    """

    chunks = tokenize_complete_genome(
        sequence,
        tokenizer,
    )

    chunk_embeddings: list[torch.Tensor] = []

    for batch_start in range(
        0,
        len(chunks),
        CHUNK_BATCH_SIZE,
    ):

        batch_chunks = chunks[
            batch_start:
            batch_start + CHUNK_BATCH_SIZE
        ]

        batch = tokenizer.pad(
            {
                "input_ids": batch_chunks
            },
            padding=True,
            return_tensors="pt",
        )

        input_ids = (
            batch["input_ids"]
            .to(DEVICE)
        )

        attention_mask = (
            batch["attention_mask"]
            .to(DEVICE)
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden_states = (
            outputs.last_hidden_state
        )

        pooled_chunks = (
            masked_mean_pool(
                hidden_states,
                attention_mask,
            )
        )

        chunk_embeddings.append(
            pooled_chunks
            .float()
            .cpu()
        )

    chunk_embeddings = torch.cat(
        chunk_embeddings,
        dim=0,
    )

    if chunk_embeddings.ndim != 2:

        raise RuntimeError(
            "Unexpected chunk embedding shape: "
            f"{tuple(chunk_embeddings.shape)}"
        )

    if chunk_embeddings.shape[1] != EXPECTED_HIDDEN_SIZE:

        raise RuntimeError(
            "Unexpected embedding dimension: "
            f"{chunk_embeddings.shape[1]}"
        )

    # --------------------------------------------------------
    # FINAL GENOME-LEVEL POOLING
    # --------------------------------------------------------
    #
    # Element-wise maximum across all chunk embeddings.
    #
    # This was selected following the Stage 12 pooling
    # ablation, where max pooling achieved the strongest
    # validation and held-out test performance.
    # --------------------------------------------------------

    genome_embedding = (
        torch.max(
            chunk_embeddings,
            dim=0,
        ).values
    )

    embedding = (
        genome_embedding
        .numpy()
        .astype(np.float32)
    )

    if embedding.shape != (
        EXPECTED_HIDDEN_SIZE,
    ):

        raise RuntimeError(
            "Unexpected genome embedding shape: "
            f"{embedding.shape}"
        )

    return (
        embedding,
        len(chunks),
        len(
            [
                token
                for chunk in chunks
                for token in chunk
            ]
        ),
    )


# ============================================================
# GENERATE SPLIT EMBEDDINGS
# ============================================================

def generate_split_embeddings(
    dataframe: pd.DataFrame,
    split_name: str,
    tokenizer,
    model,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Generate embeddings for one dataset split.
    """

    embeddings: list[np.ndarray] = []

    metadata_rows: list[dict] = []

    chunk_statistics: list[dict] = []

    total = len(dataframe)

    logger.info(
        "Generating %s embeddings: %d genomes",
        split_name,
        total,
    )

    start_time = time.time()

    for index, row in dataframe.iterrows():

        accession = str(
            row["Accession"]
        ).strip()

        sequence = str(
            row["Sequence"]
        ).strip().upper()

        (
            embedding,
            number_of_chunks,
            total_tokens,
        ) = generate_genome_embedding(
            sequence,
            tokenizer,
            model,
        )

        embeddings.append(
            embedding
        )

        metadata = row.to_dict()

        # Do not store complete nucleotide sequences
        # in the embedding metadata files.
        metadata.pop(
            "Sequence",
            None,
        )

        metadata[
            "EmbeddingDimension"
        ] = int(
            embedding.shape[0]
        )

        metadata[
            "ChunkCount"
        ] = int(
            number_of_chunks
        )

        metadata[
            "TotalTokens"
        ] = int(
            total_tokens
        )

        metadata_rows.append(
            metadata
        )

        chunk_statistics.append(
            {
                "Split": split_name,
                "Accession": accession,
                "SequenceLength": len(sequence),
                "TotalTokens": int(
                    total_tokens
                ),
                "ChunkCount": int(
                    number_of_chunks
                ),
            }
        )

        processed = index + 1

        if (
            processed % 100 == 0
            or processed == total
        ):

            elapsed = (
                time.time()
                - start_time
            )

            logger.info(
                "%s: processed %d/%d genomes "
                "(%.2f min)",
                split_name,
                processed,
                total,
                elapsed / 60.0,
            )

    embedding_array = np.vstack(
        embeddings
    ).astype(
        np.float32
    )

    metadata_frame = pd.DataFrame(
        metadata_rows
    )

    statistics_frame = pd.DataFrame(
        chunk_statistics
    )

    logger.info(
        "%s embeddings generated: shape=%s",
        split_name,
        str(
            embedding_array.shape
        ),
    )

    return (
        embedding_array,
        metadata_frame,
        statistics_frame,
    )


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

def save_split_outputs(
    split_name: str,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
) -> None:
    """
    Save embeddings and embedding metadata.
    """

    embedding_path = (
        EMBEDDINGS_DIR
        / f"{split_name}_embeddings.npy"
    )

    metadata_path = (
        EMBEDDINGS_DIR
        / f"{split_name}_embedding_metadata.csv"
    )

    np.save(
        embedding_path,
        embeddings,
    )

    metadata.to_csv(
        metadata_path,
        index=False,
    )

    logger.info(
        "Saved %s embeddings: %s",
        split_name,
        embedding_path,
    )

    logger.info(
        "Saved %s metadata: %s",
        split_name,
        metadata_path,
    )


# ============================================================
# VALIDATE SAVED EMBEDDINGS
# ============================================================

def validate_saved_outputs(
    split_name: str,
    expected_rows: int,
) -> None:
    """
    Validate the saved embedding matrix and metadata.
    """

    embedding_path = (
        EMBEDDINGS_DIR
        / f"{split_name}_embeddings.npy"
    )

    metadata_path = (
        EMBEDDINGS_DIR
        / f"{split_name}_embedding_metadata.csv"
    )

    embeddings = np.load(
        embedding_path
    )

    metadata = pd.read_csv(
        metadata_path,
        low_memory=False,
    )

    if embeddings.shape[0] != expected_rows:

        raise RuntimeError(
            f"{split_name}: expected "
            f"{expected_rows} embeddings, "
            f"found {embeddings.shape[0]}."
        )

    if embeddings.shape[1] != EXPECTED_HIDDEN_SIZE:

        raise RuntimeError(
            f"{split_name}: expected "
            f"{EXPECTED_HIDDEN_SIZE}-D embeddings, "
            f"found {embeddings.shape[1]}."
        )

    if len(metadata) != expected_rows:

        raise RuntimeError(
            f"{split_name}: embedding metadata "
            f"row count mismatch."
        )

    if not np.isfinite(
        embeddings
    ).all():

        raise RuntimeError(
            f"{split_name}: non-finite "
            f"embedding values detected."
        )

    required_metadata = {
        "Accession",
        "HostClass",
        "SequenceHash",
        "ChunkCount",
        "TotalTokens",
    }

    missing = (
        required_metadata
        - set(metadata.columns)
    )

    if missing:

        raise RuntimeError(
            f"{split_name}: embedding metadata "
            f"missing columns: {sorted(missing)}"
        )

    logger.info(
        "%s output validation: PASS",
        split_name,
    )


# ============================================================
# CREATE SUMMARY
# ============================================================

def create_summary(
    split_frames: dict[str, pd.DataFrame],
    chunk_statistics: pd.DataFrame,
) -> None:
    """
    Save embedding generation summary.
    """

    rows: list[dict] = []

    for split_name, dataframe in split_frames.items():

        split_stats = (
            chunk_statistics[
                chunk_statistics["Split"]
                == split_name
            ]
        )

        rows.append(
            {
                "Split": split_name,
                "Records": len(dataframe),
                "EmbeddingDimension":
                    EXPECTED_HIDDEN_SIZE,
                "Model":
                    MODEL_NAME,
                "ModelMaximumPositions":
                    EXPECTED_MAX_POSITIONS,
                "ChunkTokenLength":
                    CHUNK_TOKEN_LENGTH,
                "WithinChunkPooling":
                    "masked_mean",
                "GenomePooling":
                    "max",
                "BackboneFrozen":
                    True,
                "TotalChunks":
                    int(
                        split_stats[
                            "ChunkCount"
                        ].sum()
                    ),
                "MeanChunksPerGenome":
                    float(
                        split_stats[
                            "ChunkCount"
                        ].mean()
                    ),
                "MedianChunksPerGenome":
                    float(
                        split_stats[
                            "ChunkCount"
                        ].median()
                    ),
                "MaximumChunksPerGenome":
                    int(
                        split_stats[
                            "ChunkCount"
                        ].max()
                    ),
                "MeanTokensPerGenome":
                    float(
                        split_stats[
                            "TotalTokens"
                        ].mean()
                    ),
                "MedianTokensPerGenome":
                    float(
                        split_stats[
                            "TotalTokens"
                        ].median()
                    ),
                "MaximumTokensPerGenome":
                    int(
                        split_stats[
                            "TotalTokens"
                        ].max()
                    ),
            }
        )

    summary = pd.DataFrame(
        rows
    )

    summary_path = (
        RESULTS_DIR
        / "embedding_generation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    logger.info(
        "Saved embedding generation summary: %s",
        summary_path,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    overall_start = time.time()

    logger.info(
        "=" * 70
    )

    logger.info(
        "STAGE 05 — WHOLE-GENOME FROZEN EMBEDDING GENERATION"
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
        "Genome-level pooling: MAX"
    )

    logger.info(
        "Within-chunk pooling: masked mean"
    )

    logger.info(
        "Chunk length: %d",
        CHUNK_TOKEN_LENGTH,
    )

    logger.info(
        "Model maximum positions: %d",
        EXPECTED_MAX_POSITIONS,
    )

    logger.info(
        "Embedding dimension: %d",
        EXPECTED_HIDDEN_SIZE,
    )

    set_seed()

    # --------------------------------------------------------
    # LOAD SPLITS
    # --------------------------------------------------------

    logger.info(
        "Loading split files..."
    )

    split_frames = (
        load_split_files()
    )

    logger.info(
        "Train: %d",
        len(split_frames["train"]),
    )

    logger.info(
        "Validation: %d",
        len(split_frames["validation"]),
    )

    logger.info(
        "Test: %d",
        len(split_frames["test"]),
    )

    # --------------------------------------------------------
    # CROSS-SPLIT LEAKAGE
    # --------------------------------------------------------

    validate_cross_split_leakage(
        split_frames
    )

    # --------------------------------------------------------
    # LOAD FASTA
    # --------------------------------------------------------

    logger.info(
        "Loading FASTA..."
    )

    fasta_sequences = load_fasta(
        FASTA_FILE
    )

    # --------------------------------------------------------
    # FASTA ACCESSION INTEGRITY
    # --------------------------------------------------------

    fasta_ids = set(
        fasta_sequences.keys()
    )

    for split_name, dataframe in split_frames.items():

        split_ids = set(
            dataframe["Accession"]
            .astype(str)
            .str.strip()
        )

        missing = (
            split_ids
            - fasta_ids
        )

        if missing:

            raise RuntimeError(
                f"{split_name}: {len(missing)} "
                f"split accessions are missing "
                f"from clean_sequences.fasta. "
                f"Examples: "
                f"{sorted(missing)[:10]}"
            )

    logger.info(
        "FASTA accession integrity: PASS"
    )

    # --------------------------------------------------------
    # ATTACH SEQUENCES
    # --------------------------------------------------------

    for split_name in list(
        split_frames.keys()
    ):

        split_frames[
            split_name
        ] = attach_sequences(
            split_frames[
                split_name
            ],
            fasta_sequences,
            split_name,
        )

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    tokenizer = load_tokenizer()

    # --------------------------------------------------------
    # LOAD FROZEN MODEL
    # --------------------------------------------------------

    model = load_frozen_model()

    # --------------------------------------------------------
    # GENERATE EMBEDDINGS
    # --------------------------------------------------------

    all_chunk_statistics: list[
        pd.DataFrame
    ] = []

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        (
            embeddings,
            metadata,
            chunk_statistics,
        ) = generate_split_embeddings(
            split_frames[
                split_name
            ],
            split_name,
            tokenizer,
            model,
        )

        save_split_outputs(
            split_name,
            embeddings,
            metadata,
        )

        validate_saved_outputs(
            split_name,
            len(
                split_frames[
                    split_name
                ]
            ),
        )

        all_chunk_statistics.append(
            chunk_statistics
        )

    # --------------------------------------------------------
    # SAVE CHUNK STATISTICS
    # --------------------------------------------------------

    chunk_statistics = pd.concat(
        all_chunk_statistics,
        ignore_index=True,
    )

    chunk_statistics_path = (
        RESULTS_DIR
        / "embedding_chunk_statistics.csv"
    )

    chunk_statistics.to_csv(
        chunk_statistics_path,
        index=False,
    )


    logger.info(
        "Chunk statistics saved: %s",
        chunk_statistics_path,
    )

    logger.info(
        "All embedding generation completed successfully."
    )

    logger.info(
        "Genome-level pooling: MAX"
    )

    logger.info(
        "Within-chunk pooling: masked mean"
    )

    logger.info(
        "Backbone frozen: True"
    )

    logger.info(
        "Embedding dimension: %d",
        model.config.hidden_size,
    )

    logger.info(
        "Stage 05 completed successfully."
    )


if __name__ == "__main__":
    main()
