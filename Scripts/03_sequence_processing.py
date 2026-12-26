#!/usr/bin/env python3

"""
STAGE 03 - SEQUENCE RETRIEVAL AND PREPROCESSING

Loads the Stage 02 prepared dataset, retrieves nucleotide sequences from
NCBI, performs sequence quality control, removes exact duplicate sequences,
checks accession/taxonomy integrity, and creates the model-ready FASTA
and sequence manifest.

Input:
    Data/Intermediate/prepared_dataset.csv

Outputs:
    Data/Intermediate/ncbi_retrieved_sequences.fasta
    Data/Intermediate/clean_sequences.fasta
    Data/Intermediate/sequence_manifest.csv
    Results/Metrics/sequence_processing_filter_audit.csv
    Results/Metrics/sequence_processing_summary.txt
    Results/Metrics/ncbi_retrieval_summary.csv
    Results/Metrics/ncbi_retrieval_failed_accessions.csv
    Logs/03_sequence_processing.log

Important retrieval design:
    - Uses conservative NCBI batch sizes.
    - Retries failed requests.
    - Uses exponential backoff.
    - Recursively splits failed batches.
    - Falls back to individual accessions.
    - Saves successful sequences immediately.
    - Distinguishes retrieval failures from sequence QC failures.
"""


from pathlib import Path
from datetime import datetime
import hashlib
import os
import re
import sys
import time

import pandas as pd

try:
    from Bio import Entrez, SeqIO
except ImportError:
    print("ERROR: Biopython is not installed.")
    print("Install it with: pip install biopython")
    sys.exit(1)


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "Data"
    / "Intermediate"
    / "prepared_dataset.csv"
)

INTERMEDIATE_DIR = (
    PROJECT_ROOT
    / "Data"
    / "Intermediate"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "Results"
    / "Metrics"
)

LOG_DIR = (
    PROJECT_ROOT
    / "Logs"
)

CACHED_FASTA = (
    INTERMEDIATE_DIR
    / "ncbi_retrieved_sequences.fasta"
)

FINAL_FASTA = (
    INTERMEDIATE_DIR
    / "clean_sequences.fasta"
)

MANIFEST_FILE = (
    INTERMEDIATE_DIR
    / "sequence_manifest.csv"
)

AUDIT_FILE = (
    RESULTS_DIR
    / "sequence_processing_filter_audit.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "sequence_processing_summary.txt"
)

RETRIEVAL_SUMMARY_FILE = (
    RESULTS_DIR
    / "ncbi_retrieval_summary.csv"
)

RETRIEVAL_FAILED_FILE = (
    RESULTS_DIR
    / "ncbi_retrieval_failed_accessions.csv"
)

RETRIEVAL_AUDIT_FILE = (
    RESULTS_DIR
    / "ncbi_retrieval_audit.csv"
)

DUPLICATE_AUDIT_FILE = (
    RESULTS_DIR
    / "sequence_duplicate_audit.csv"
)

LOG_FILE = (
    LOG_DIR
    / "03_sequence_processing.log"
)


# ======================================================================
# SETTINGS
# ======================================================================

# Conservative batch size to avoid NCBI HTTP 414 errors.
BATCH_SIZE = 20

# Delay between successful requests.
REQUEST_DELAY = 0.40

# Retry settings.
MAX_RETRIES = 5
RETRY_BASE_SECONDS = 2.0

# Minimum batch size before individual-accession fallback.
MIN_BATCH_SIZE = 1

# Sequence QC.
MIN_LENGTH = 100
MAX_LENGTH = 1_000_000

MAX_AMBIGUOUS_FRACTION = 0.02

VALID_BASES = set(
    "ACGTN"
)

IUPAC_AMBIGUOUS = set(
    "RYSWKMBDHV"
)


# ======================================================================
# DIRECTORIES
# ======================================================================

INTERMEDIATE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# LOGGING
# ======================================================================

def reset_log():

    with open(
        LOG_FILE,
        "w",
        encoding="utf-8"
    ) as handle:

        handle.write("")


def log(message=""):

    print(
        message,
        flush=True
    )

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as handle:

        handle.write(
            str(message)
            + "\n"
        )


# ======================================================================
# NCBI CONFIGURATION
# ======================================================================

def configure_ncbi():

    email = (
        os.environ
        .get(
            "NCBI_EMAIL",
            ""
        )
        .strip()
    )

    api_key = (
        os.environ
        .get(
            "NCBI_API_KEY",
            ""
        )
        .strip()
    )

    if not email:

        log(
            "WARNING: NCBI_EMAIL is not set."
        )

        log(
            'Recommended: export NCBI_EMAIL="your_email@example.com"'
        )

        Entrez.email = (
            "anonymous@example.com"
        )

    else:

        Entrez.email = email

    Entrez.tool = (
        "viral-host-prediction-dna-llm"
    )

    if api_key:

        Entrez.api_key = api_key

        log(
            "NCBI API key detected."
        )

    else:

        log(
            "No NCBI API key detected."
        )


# ======================================================================
# ACCESSION NORMALISATION
# ======================================================================

def normalise_accession(value):

    if pd.isna(value):

        return None

    value = (
        str(value)
        .strip()
    )

    if not value:

        return None

    # Remove version suffixes such as .1 or .2.
    value = re.sub(
        r"\.\d+$",
        "",
        value
    )

    return value


# ======================================================================
# SEQUENCE NORMALISATION
# ======================================================================

def normalise_sequence(sequence):

    sequence = (
        str(sequence)
        .upper()
    )

    # Remove whitespace and common formatting characters.
    sequence = re.sub(
        r"\s+",
        "",
        sequence
    )

    sequence = sequence.replace(
        "-",
        ""
    )

    sequence = sequence.replace(
        ".",
        ""
    )

    return sequence


# ======================================================================
# SEQUENCE HASH
# ======================================================================

def sequence_hash(sequence):

    return hashlib.sha256(
        sequence.encode(
            "utf-8"
        )
    ).hexdigest()


# ======================================================================
# LOAD PREPARED DATASET
# ======================================================================

def load_prepared_dataset():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Prepared dataset not found:\n"
            f"{INPUT_FILE}\n"
            f"Run Stage 02 first."
        )

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    log(
        f"Loaded Stage 02 dataset: "
        f"{len(df):,} records"
    )

    return df


# ======================================================================
# PREPARE ACCESSIONS
# ======================================================================

def prepare_accessions(df):

    if "NCBIAccession" not in df.columns:

        raise ValueError(
            "Expected NCBIAccession column "
            "in prepared dataset."
        )

    df = df.copy()

    df[
        "NCBIAccession"
    ] = (
        df[
            "NCBIAccession"
        ]
        .apply(
            normalise_accession
        )
    )

    before = len(df)

    df = df[
        df[
            "NCBIAccession"
        ].notna()
    ].copy()

    removed = (
        before
        - len(df)
    )

    log(
        f"Missing/invalid accessions removed: "
        f"{removed:,}"
    )

    log(
        f"Valid accession records: "
        f"{len(df):,}"
    )

    repeated = (
        df[
            "NCBIAccession"
        ]
        .duplicated()
        .sum()
    )

    log(
        f"Repeated accession rows: "
        f"{repeated:,}"
    )

    return df


# ======================================================================
# LOAD NCBI CACHE
# ======================================================================

def load_sequence_cache():

    sequences = {}

    if not CACHED_FASTA.exists():

        log(
            "No existing NCBI sequence cache found."
        )

        return sequences

    log("")
    log(
        "=" * 70
    )
    log(
        "LOADING EXISTING NCBI CACHE"
    )
    log(
        "=" * 70
    )

    try:

        for record in SeqIO.parse(
            str(CACHED_FASTA),
            "fasta"
        ):

            accession = normalise_accession(
                record.id
            )

            if accession is None:
                continue

            sequence = normalise_sequence(
                str(record.seq)
            )

            if not sequence:
                continue

            sequences[
                accession
            ] = sequence

    except Exception as exc:

        log(
            f"ERROR while loading cache: {exc}"
        )

        raise

    log(
        f"Cached sequences loaded: "
        f"{len(sequences):,}"
    )

    return sequences


# ======================================================================
# SAVE NCBI CACHE
# ======================================================================

def save_sequence_cache(sequences):

    temporary_file = (
        INTERMEDIATE_DIR
        / "ncbi_retrieved_sequences.tmp.fasta"
    )

    # Write a deterministic cache.
    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as handle:

        for accession in sorted(
            sequences.keys()
        ):

            sequence = sequences[
                accession
            ]

            handle.write(
                f">{accession}\n"
            )

            for start in range(
                0,
                len(sequence),
                80
            ):

                handle.write(
                    sequence[
                        start:start + 80
                    ]
                    + "\n"
                )

    temporary_file.replace(
        CACHED_FASTA
    )


# ======================================================================
# RETRIEVE ONE NCBI BATCH
# ======================================================================

def fetch_ncbi_batch(batch):

    """
    Perform one NCBI efetch request.

    Returns:
        list of SeqRecord objects

    Raises:
        Exception if NCBI request fails.
    """

    if not batch:

        return []

    handle = None

    try:

        handle = Entrez.efetch(
            db="nuccore",
            id=",".join(batch),
            rettype="fasta",
            retmode="text"
        )

        records = list(
            SeqIO.parse(
                handle,
                "fasta"
            )
        )

        return records

    finally:

        if handle is not None:

            try:
                handle.close()
            except Exception:
                pass


# ======================================================================
# ROBUST RECURSIVE RETRIEVAL
# ======================================================================

def retrieve_batch_recursive(
    batch,
    sequences,
    stats,
    depth=0
):

    """
    Retrieve a batch robustly.

    Strategy:

        20 accessions
              |
              v
        retry up to 5 times
              |
          if failure
              |
              v
        split into 10 + 10
              |
              v
        continue recursively
              |
              v
        individual accession

    This ensures one failed HTTP request cannot discard an
    entire group of accessions.
    """

    if not batch:

        return

    # Remove accessions that may already have been retrieved
    # by another recursive branch.
    pending = [
        accession
        for accession in batch
        if accession not in sequences
    ]

    if not pending:

        return

    batch_size = len(
        pending
    )

    stats[
        "requests_attempted"
    ] += 1

    log(
        f"    Retrieval request: "
        f"{batch_size:,} accessions "
        f"(depth={depth})"
    )

    last_error = None

    # --------------------------------------------------------------
    # RETRIES
    # --------------------------------------------------------------

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            time.sleep(
                REQUEST_DELAY
            )

            records = fetch_ncbi_batch(
                pending
            )

            returned_accessions = set()

            retrieved_here = 0

            for record in records:

                accession = normalise_accession(
                    record.id
                )

                if accession is None:
                    continue

                sequence = normalise_sequence(
                    str(record.seq)
                )

                if not sequence:
                    continue

                sequences[
                    accession
                ] = sequence

                returned_accessions.add(
                    accession
                )

                retrieved_here += 1

            log(
                f"      Attempt "
                f"{attempt}/{MAX_RETRIES}: "
                f"{retrieved_here:,} sequences returned"
            )

            # Immediately save successful results.
            save_sequence_cache(
                sequences
            )

            # Identify accessions not returned by NCBI.
            still_missing = [
                accession
                for accession in pending
                if accession not in sequences
            ]

            # ------------------------------------------------------
            # Everything returned.
            # ------------------------------------------------------

            if not still_missing:

                stats[
                    "retrieved"
                ] += retrieved_here

                return

            # ------------------------------------------------------
            # Partial response.
            #
            # Retry unresolved accessions separately rather than
            # discarding them.
            # ------------------------------------------------------

            if retrieved_here > 0:

                stats[
                    "partial_batches"
                ] += 1

                # --------------------------------------------------
                # NCBI may return a FASTA record whose identifier is
                # not textually identical to the requested accession.
                # For a single-accession request, one returned record
                # unambiguously corresponds to that requested record.
                # Store it using the requested accession.
                # --------------------------------------------------

                if len(pending) == 1 and len(records) == 1:

                    requested_accession = pending[0]

                    returned_sequence = normalise_sequence(
                        str(records[0].seq)
                    )

                    if returned_sequence:

                        sequences[
                            requested_accession
                        ] = returned_sequence

                        save_sequence_cache(
                            sequences
                        )

                        log(
                            f"      NCBI identifier differed from "
                            f"requested accession; mapped returned "
                            f"record to {requested_accession}."
                        )

                        return

                log(
                    f"      Partial response: "
                    f"{len(still_missing):,} "
                    f"accessions unresolved."
                )

                # --------------------------------------------------
                # CRITICAL TERMINATION CONDITION:
                # never recursively retry the same single accession.
                # --------------------------------------------------

                if len(still_missing) == 1:

                    accession = still_missing[0]

                    stats[
                        "unresolved"
                    ].append(
                        accession
                    )

                    stats[
                        "unresolved_errors"
                    ][accession] = (
                        "NCBI returned a record but accession "
                        "identifier could not be matched."
                    )

                    log(
                        f"      UNRESOLVED accession after "
                        f"single-record matching: {accession}"
                    )

                    return

                stats[
                    "split_batches"
                ] += 1

                midpoint = (
                    len(still_missing)
                    // 2
                )

                retrieve_batch_recursive(
                    still_missing[
                        :midpoint
                    ],
                    sequences,
                    stats,
                    depth + 1
                )

                retrieve_batch_recursive(
                    still_missing[
                        midpoint:
                    ],
                    sequences,
                    stats,
                    depth + 1
                )

                return

            # ------------------------------------------------------
            # Zero records returned.
            # Retry this request.
            # ------------------------------------------------------

            last_error = RuntimeError(
                "NCBI returned zero FASTA records."
            )

            wait_seconds = (
                RETRY_BASE_SECONDS
                * (
                    2
                    ** (
                        attempt - 1
                    )
                )
            )

            if attempt < MAX_RETRIES:

                log(
                    f"      Zero records returned. "
                    f"Retrying after "
                    f"{wait_seconds:.1f} seconds."
                )

                time.sleep(
                    wait_seconds
                )

        except Exception as exc:

            last_error = exc

            log(
                f"      Attempt "
                f"{attempt}/{MAX_RETRIES} failed: "
                f"{exc}"
            )

            wait_seconds = (
                RETRY_BASE_SECONDS
                * (
                    2
                    ** (
                        attempt - 1
                    )
                )
            )

            if attempt < MAX_RETRIES:

                log(
                    f"      Waiting "
                    f"{wait_seconds:.1f} seconds "
                    f"before retry."
                )

                time.sleep(
                    wait_seconds
                )

    # --------------------------------------------------------------
    # Batch failed after all retries.
    #
    # DO NOT discard it.
    #
    # Split into smaller batches.
    # --------------------------------------------------------------

    stats[
        "failed_requests"
    ] += 1

    if batch_size > MIN_BATCH_SIZE:

        stats[
            "split_batches"
        ] += 1

        midpoint = (
            batch_size
            // 2
        )

        left = pending[
            :midpoint
        ]

        right = pending[
            midpoint:
        ]

        log(
            f"      Batch failed after "
            f"{MAX_RETRIES} retries."
        )

        log(
            f"      Splitting "
            f"{batch_size:,} into "
            f"{len(left):,} + "
            f"{len(right):,}"
        )

        retrieve_batch_recursive(
            left,
            sequences,
            stats,
            depth + 1
        )

        retrieve_batch_recursive(
            right,
            sequences,
            stats,
            depth + 1
        )

    else:

        # ----------------------------------------------------------
        # Individual accession could not be retrieved.
        # ----------------------------------------------------------

        accession = pending[0]

        stats[
            "unresolved"
        ].append(
            accession
        )

        log(
            f"      UNRESOLVED accession: "
            f"{accession}"
        )

        if last_error is not None:

            stats[
                "unresolved_errors"
            ][
                accession
            ] = str(
                last_error
            )


# ======================================================================
# RETRIEVE ALL MISSING SEQUENCES
# ======================================================================

def retrieve_missing_sequences(
    accessions,
    sequences
):

    missing = [
        accession
        for accession in accessions
        if accession not in sequences
    ]

    log("")
    log(
        "=" * 70
    )
    log(
        "NCBI SEQUENCE RETRIEVAL"
    )
    log(
        "=" * 70
    )

    log(
        f"Unique accessions required: "
        f"{len(accessions):,}"
    )

    log(
        f"Already cached: "
        f"{len(accessions) - len(missing):,}"
    )

    log(
        f"Missing from cache: "
        f"{len(missing):,}"
    )

    if not missing:

        log(
            "All sequences are already cached."
        )

        return sequences

    total_batches = (
        (
            len(missing)
            + BATCH_SIZE
            - 1
        )
        // BATCH_SIZE
    )

    log("")
    log(
        f"Retrieving {len(missing):,} sequences "
        f"in {total_batches:,} initial batches."
    )

    log(
        f"Initial batch size: "
        f"{BATCH_SIZE}"
    )

    log(
        f"Maximum retries per request: "
        f"{MAX_RETRIES}"
    )

    log(
        "Recursive batch splitting: ENABLED"
    )

    log(
        "Individual-accession fallback: ENABLED"
    )

    stats = {
        "requests_attempted": 0,
        "failed_requests": 0,
        "split_batches": 0,
        "partial_batches": 0,
        "retrieved": 0,
        "unresolved": [],
        "unresolved_errors": {},
    }

    # --------------------------------------------------------------
    # Initial batches
    # --------------------------------------------------------------

    for batch_number, start in enumerate(
        range(
            0,
            len(missing),
            BATCH_SIZE
        ),
        start=1
    ):

        batch = missing[
            start:start + BATCH_SIZE
        ]

        log("")
        log(
            f"Initial batch "
            f"{batch_number}/"
            f"{total_batches} "
            f"({len(batch):,} accessions)"
        )

        before_count = len(
            sequences
        )

        retrieve_batch_recursive(
            batch,
            sequences,
            stats
        )

        after_count = len(
            sequences
        )

        retrieved_this_batch = (
            after_count
            - before_count
        )

        log(
            f"  Initial batch result: "
            f"{retrieved_this_batch:,} "
            f"new sequences"
        )

        log(
            f"  Cumulative cache: "
            f"{after_count:,}/"
            f"{len(accessions):,}"
        )

    # --------------------------------------------------------------
    # Final status
    # --------------------------------------------------------------

    unresolved = [
        accession
        for accession in accessions
        if accession not in sequences
    ]

    unresolved = list(
        dict.fromkeys(
            unresolved
        )
    )

    retrieved_count = (
        len(accessions)
        - len(unresolved)
    )

    retrieval_rate = (
        retrieved_count
        / len(accessions)
        * 100
        if accessions
        else 0
    )

    log("")
    log(
        "=" * 70
    )
    log(
        "NCBI RETRIEVAL COMPLETE"
    )
    log(
        "=" * 70
    )

    log(
        f"Requested accessions: "
        f"{len(accessions):,}"
    )

    log(
        f"Sequences available: "
        f"{retrieved_count:,}"
    )

    log(
        f"Unresolved accessions: "
        f"{len(unresolved):,}"
    )

    log(
        f"Retrieval rate: "
        f"{retrieval_rate:.2f}%"
    )

    log(
        f"NCBI requests attempted: "
        f"{stats['requests_attempted']:,}"
    )

    log(
        f"Failed requests requiring splitting: "
        f"{stats['failed_requests']:,}"
    )

    log(
        f"Recursive batch splits: "
        f"{stats['split_batches']:,}"
    )

    log(
        f"Partial responses: "
        f"{stats['partial_batches']:,}"
    )

    # Final cache save.
    save_sequence_cache(
        sequences
    )

    # --------------------------------------------------------------
    # Retrieval audit
    # --------------------------------------------------------------

    audit_rows = []

    unresolved_set = set(
        unresolved
    )

    for accession in accessions:

        if accession in sequences:

            status = "retrieved"

        elif accession in unresolved_set:

            status = "unresolved"

        else:

            status = "unknown"

        audit_rows.append(
            {
                "NCBIAccession": accession,
                "Status": status,
            }
        )

    audit_df = pd.DataFrame(
        audit_rows
    )

    audit_df.to_csv(
        RETRIEVAL_AUDIT_FILE,
        index=False
    )

    # --------------------------------------------------------------
    # Failed accession file
    # --------------------------------------------------------------

    failed_rows = []

    for accession in unresolved:

        failed_rows.append(
            {
                "NCBIAccession": accession,
                "Error": stats[
                    "unresolved_errors"
                ].get(
                    accession,
                    "No sequence returned after retries"
                ),
            }
        )

    pd.DataFrame(
        failed_rows
    ).to_csv(
        RETRIEVAL_FAILED_FILE,
        index=False
    )

    # --------------------------------------------------------------
    # Retrieval summary
    # --------------------------------------------------------------

    summary_df = pd.DataFrame(
        [
            {
                "requested_accessions":
                    len(accessions),

                "already_cached":
                    len(accessions)
                    - len(missing),

                "new_accessions_processed":
                    len(missing),

                "retrieved_accessions":
                    retrieved_count,

                "unresolved_accessions":
                    len(unresolved),

                "retrieval_rate_percent":
                    retrieval_rate,

                "initial_batch_size":
                    BATCH_SIZE,

                "max_retries":
                    MAX_RETRIES,

                "recursive_splitting":
                    True,

                "individual_fallback":
                    True,

                "requests_attempted":
                    stats[
                        "requests_attempted"
                    ],

                "failed_requests":
                    stats[
                        "failed_requests"
                    ],

                "split_batches":
                    stats[
                        "split_batches"
                    ],

                "partial_batches":
                    stats[
                        "partial_batches"
                    ],
            }
        ]
    )

    summary_df.to_csv(
        RETRIEVAL_SUMMARY_FILE,
        index=False
    )

    log("")
    log(
        f"Retrieval audit saved: "
        f"{RETRIEVAL_AUDIT_FILE}"
    )

    log(
        f"Retrieval summary saved: "
        f"{RETRIEVAL_SUMMARY_FILE}"
    )

    log(
        f"Unresolved accession file saved: "
        f"{RETRIEVAL_FAILED_FILE}"
    )

    if unresolved:

        log("")
        log(
            "Some accessions remain unresolved "
            "after all retrieval attempts."
        )

    else:

        log("")
        log(
            "SUCCESS: all requested accessions "
            "have retrievable cached sequences."
        )

    return sequences


# ======================================================================
# SEQUENCE QUALITY CONTROL
# ======================================================================

def sequence_qc(sequence):

    sequence = normalise_sequence(
        sequence
    )

    if not sequence:

        return {
            "passed": False,
            "reason": "empty_sequence",
            "length": 0,
            "ambiguous_count": 0,
            "ambiguous_fraction": 0.0,
            "invalid_count": 0,
        }

    length = len(
        sequence
    )

    if length < MIN_LENGTH:

        return {
            "passed": False,
            "reason": "too_short",
            "length": length,
            "ambiguous_count": 0,
            "ambiguous_fraction": 0.0,
            "invalid_count": 0,
        }

    if length > MAX_LENGTH:

        return {
            "passed": False,
            "reason": "too_long",
            "length": length,
            "ambiguous_count": 0,
            "ambiguous_fraction": 0.0,
            "invalid_count": 0,
        }

    allowed = (
        VALID_BASES
        | IUPAC_AMBIGUOUS
    )

    invalid_count = sum(
        base not in allowed
        for base in sequence
    )

    ambiguous_count = sum(
        base in IUPAC_AMBIGUOUS
        or base == "N"
        for base in sequence
    )

    ambiguous_fraction = (
        ambiguous_count
        / length
    )

    if invalid_count > 0:

        return {
            "passed": False,
            "reason": "invalid_characters",
            "length": length,
            "ambiguous_count": ambiguous_count,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_count": invalid_count,
        }

    if (
        ambiguous_fraction
        > MAX_AMBIGUOUS_FRACTION
    ):

        return {
            "passed": False,
            "reason": "too_many_ambiguous_bases",
            "length": length,
            "ambiguous_count": ambiguous_count,
            "ambiguous_fraction": ambiguous_fraction,
            "invalid_count": 0,
        }

    return {
        "passed": True,
        "reason": "passed",
        "length": length,
        "ambiguous_count": ambiguous_count,
        "ambiguous_fraction": ambiguous_fraction,
        "invalid_count": 0,
    }


# ======================================================================
# BUILD MODEL-READY DATASET
# ======================================================================

def build_clean_dataset(
    df,
    sequences
):
    """
    Build the final sequence dataset strictly from Stage 02 provenance.

    Stage 02 is the authoritative biological table.
    `sequences` is only a sequence lookup dictionary.

    No accession present only in the NCBI cache can enter this dataset.
    """

    log("")
    log("=" * 70)
    log("SEQUENCE QUALITY CONTROL")
    log("=" * 70)

    # --------------------------------------------------------------
    # Authoritative Stage-02 accession set
    # --------------------------------------------------------------

    stage02_accessions = set(
        df["NCBIAccession"]
        .apply(normalise_accession)
        .dropna()
    )

    if len(stage02_accessions) != len(df):
        raise RuntimeError(
            "Stage 02 contains duplicate or invalid accessions. "
            "Stage 03 requires one authoritative row per accession."
        )

    records = []
    qc_failures = []

    # --------------------------------------------------------------
    # IMPORTANT:
    # Iterate over Stage 02 ONLY.
    # Never iterate over the cumulative NCBI cache.
    # --------------------------------------------------------------

    for _, row in df.iterrows():

        accession = normalise_accession(
            row["NCBIAccession"]
        )

        if accession not in stage02_accessions:
            raise RuntimeError(
                f"Internal provenance error: {accession} "
                "is not present in the Stage 02 accession set."
            )

        if accession not in sequences:

            qc_failures.append(
                {
                    "NCBIAccession": accession,
                    "Reason": "sequence_not_retrieved",
                }
            )

            continue

        sequence = normalise_sequence(
            sequences[accession]
        )

        qc = sequence_qc(sequence)

        if not qc["passed"]:

            qc_failures.append(
                {
                    "NCBIAccession": accession,
                    "Reason": qc["reason"],
                }
            )

            continue

        record = row.to_dict()

        record["NCBIAccession"] = accession
        record["Sequence"] = sequence
        record["SequenceLength"] = qc["length"]
        record["AmbiguousCount"] = qc["ambiguous_count"]
        record["AmbiguousFraction"] = qc["ambiguous_fraction"]
        record["SequenceHash"] = sequence_hash(sequence)

        records.append(record)

    clean_df = pd.DataFrame(records)

    log(
        f"Records with retrieved sequence: "
        f"{len(clean_df):,}"
    )

    log(
        f"QC failures: "
        f"{len(qc_failures):,}"
    )

    if clean_df.empty:
        raise RuntimeError(
            "No sequences passed sequence processing."
        )

    # --------------------------------------------------------------
    # Exact duplicate analysis
    # --------------------------------------------------------------

    log("")
    log("=" * 70)
    log("EXACT SEQUENCE DUPLICATE ANALYSIS")
    log("=" * 70)

    duplicate_groups = (
        clean_df
        .groupby("SequenceHash")
        .agg(
            records=("NCBIAccession", "size"),
            accessions=("NCBIAccession", "nunique"),
            host_classes=("HostClass", "nunique"),
            virus_taxa=("VirusNCBITaxID", "nunique"),
        )
        .reset_index()
    )

    duplicate_groups = duplicate_groups[
        duplicate_groups["records"] > 1
    ].copy()

    conflicting_hashes = duplicate_groups[
        (duplicate_groups["host_classes"] > 1)
        | (duplicate_groups["virus_taxa"] > 1)
    ].copy()

    log(
        f"Duplicate sequence groups: "
        f"{len(duplicate_groups):,}"
    )

    log(
        f"Records belonging to duplicate groups: "
        f"{int(duplicate_groups['records'].sum()):,}"
    )

    log(
        f"Duplicate groups with conflicting biological labels: "
        f"{len(conflicting_hashes):,}"
    )

    duplicate_groups.to_csv(
        DUPLICATE_AUDIT_FILE,
        index=False
    )

    # --------------------------------------------------------------
    # Remove conflicting exact sequences first.
    # --------------------------------------------------------------

    if len(conflicting_hashes):

        conflicting_hash_set = set(
            conflicting_hashes["SequenceHash"]
        )

        clean_df = clean_df[
            ~clean_df["SequenceHash"].isin(
                conflicting_hash_set
            )
        ].copy()

        log(
            "Conflicting exact-sequence records excluded."
        )

    # --------------------------------------------------------------
    # Remove remaining exact sequence duplicates.
    # --------------------------------------------------------------

    before_dedup = len(clean_df)

    clean_df = (
        clean_df
        .drop_duplicates(
            subset=["SequenceHash"],
            keep="first"
        )
        .copy()
    )

    exact_duplicates_removed = (
        before_dedup - len(clean_df)
    )

    log(
        f"Exact duplicate sequences removed: "
        f"{exact_duplicates_removed:,}"
    )

    # --------------------------------------------------------------
    # FINAL PROVENANCE CHECK
    # --------------------------------------------------------------

    final_accessions = set(
        clean_df["NCBIAccession"]
    )

    unexpected = (
        final_accessions - stage02_accessions
    )

    if unexpected:

        sample = sorted(unexpected)[:20]

        raise RuntimeError(
            "PROVENANCE FAILURE: final dataset contains "
            "accessions not present in Stage 02. "
            f"Examples: {sample}"
        )

    # Every retained accession must have originated from Stage 02.
    if len(final_accessions) != clean_df["NCBIAccession"].nunique():

        raise RuntimeError(
            "Duplicate accession detected in final dataset."
        )

    # --------------------------------------------------------------
    # Deterministic ordering
    # --------------------------------------------------------------

    clean_df = (
        clean_df
        .sort_values(
            by=["NCBIAccession"]
        )
        .reset_index(
            drop=True
        )
    )

    return (
        clean_df,
        qc_failures,
        exact_duplicates_removed
    )


# ======================================================================
# ACCESSION / TAXONOMY INTEGRITY
# ======================================================================

def validate_integrity(
    df
):

    log("")
    log(
        "=" * 70
    )
    log(
        "ACCESSION / TAXONOMY INTEGRITY"
    )
    log(
        "=" * 70
    )

    duplicate_accessions = (
        df[
            "NCBIAccession"
        ]
        .duplicated()
        .sum()
    )

    log(
        f"Duplicate accessions remaining: "
        f"{duplicate_accessions:,}"
    )

    if duplicate_accessions > 0:

        log(
            "Resolving duplicate accessions "
            "deterministically."
        )

        df = (
            df.sort_values(
                by=[
                    "NCBIAccession",
                    "SequenceHash"
                ]
            )
            .drop_duplicates(
                subset=[
                    "NCBIAccession"
                ],
                keep="first"
            )
            .copy()
        )

    if "VirusNCBITaxID" in df.columns:

        missing_virus_taxid = (
            df[
                "VirusNCBITaxID"
            ]
            .isna()
            .sum()
        )

        log(
            f"Missing VirusNCBITaxID: "
            f"{missing_virus_taxid:,}"
        )

    unique_accessions = (
        df[
            "NCBIAccession"
        ]
        .nunique()
    )

    unique_sequences = (
        df[
            "SequenceHash"
        ]
        .nunique()
    )

    unique_virus_taxa = (
        df[
            "VirusNCBITaxID"
        ]
        .nunique()
        if "VirusNCBITaxID" in df.columns
        else 0
    )

    unique_host_taxa = (
        df[
            "HostNCBITaxID"
        ]
        .nunique()
        if "HostNCBITaxID" in df.columns
        else 0
    )

    log(
        f"Unique accessions: "
        f"{unique_accessions:,}"
    )

    log(
        f"Unique sequences: "
        f"{unique_sequences:,}"
    )

    log(
        f"Unique virus taxa: "
        f"{unique_virus_taxa:,}"
    )

    log(
        f"Unique host taxa: "
        f"{unique_host_taxa:,}"
    )

    return df


# ======================================================================
# SAVE FASTA
# ======================================================================

def save_clean_fasta(
    df
):

    temporary_file = (
        INTERMEDIATE_DIR
        / "clean_sequences.tmp.fasta"
    )

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as handle:

        for _, row in df.iterrows():

            accession = row[
                "NCBIAccession"
            ]

            sequence = row[
                "Sequence"
            ]

            handle.write(
                f">{accession}\n"
            )

            for start in range(
                0,
                len(sequence),
                80
            ):

                handle.write(
                    sequence[
                        start:start + 80
                    ]
                    + "\n"
                )

    temporary_file.replace(
        FINAL_FASTA
    )

    log(
        f"Clean FASTA saved: "
        f"{FINAL_FASTA}"
    )


# ======================================================================
# SAVE MANIFEST
# ======================================================================

def save_manifest(
    df
):

    manifest_columns = [
        "SequenceRecordID",
        "AssocID",
        "NCBIAccession",
        "VirusTaxHashID",
        "VirusNCBITaxID",
        "VirusScientificName",
        "HostTaxHashID",
        "HostNCBITaxID",
        "HostClass",
        "Host",
        "HostGenus",
        "HostFamily",
        "HostOrder",
        "SequenceLength",
        "AmbiguousCount",
        "AmbiguousFraction",
        "SequenceHash",
    ]

    available_columns = [
        column
        for column in manifest_columns
        if column in df.columns
    ]

    manifest = (
        df[
            available_columns
        ]
        .copy()
    )

    # Independent final provenance check at the exact point of writing.
    # This prevents any accidental contamination of the saved manifest.
    stage02 = pd.read_csv(
        INPUT_FILE,
        usecols=["NCBIAccession"],
        low_memory=False
    )

    stage02_accessions = set(
        stage02["NCBIAccession"]
        .apply(normalise_accession)
        .dropna()
    )

    manifest_accessions = set(
        manifest["NCBIAccession"]
        .apply(normalise_accession)
        .dropna()
    )

    unexpected = manifest_accessions - stage02_accessions

    if unexpected:
        raise RuntimeError(
            "FINAL MANIFEST PROVENANCE FAILURE: "
            f"{len(unexpected):,} accessions are not present in Stage 02. "
            "Manifest was NOT written."
        )

    duplicate_accessions = (
        manifest["NCBIAccession"].duplicated().sum()
    )

    if duplicate_accessions:
        raise RuntimeError(
            "FINAL MANIFEST INTEGRITY FAILURE: "
            f"{duplicate_accessions:,} duplicate accessions detected. "
            "Manifest was NOT written."
        )

    duplicate_hashes = (
        manifest["SequenceHash"].duplicated().sum()
    )

    if duplicate_hashes:
        raise RuntimeError(
            "FINAL MANIFEST INTEGRITY FAILURE: "
            f"{duplicate_hashes:,} duplicate sequence hashes detected. "
            "Manifest was NOT written."
        )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False
    )

    log(
        f"Sequence manifest saved: "
        f"{MANIFEST_FILE}"
    )


# ======================================================================
# FILTER AUDIT
# ======================================================================

def save_filter_audit(
    original_count,
    accession_valid_count,
    retrieved_count,
    qc_passed_count,
    exact_duplicates_removed,
    final_count
):

    audit = pd.DataFrame(
        [
            {
                "Stage":
                    "Stage 02 prepared dataset",

                "Records":
                    original_count,

                "RemovedFromPreviousStage":
                    0,
            },
            {
                "Stage":
                    "Valid accession",

                "Records":
                    accession_valid_count,

                "RemovedFromPreviousStage":
                    original_count
                    - accession_valid_count,
            },
            {
                "Stage":
                    "Sequence successfully retrieved",

                "Records":
                    retrieved_count,

                "RemovedFromPreviousStage":
                    accession_valid_count
                    - retrieved_count,
            },
            {
                "Stage":
                    "Passed sequence QC",

                "Records":
                    qc_passed_count,

                "RemovedFromPreviousStage":
                    retrieved_count
                    - qc_passed_count,
            },
            {
                "Stage":
                    "Unique exact sequences",

                "Records":
                    final_count,

                "RemovedFromPreviousStage":
                    exact_duplicates_removed,
            },
            {
                "Stage":
                    "Final retained records",

                "Records":
                    final_count,

                "RemovedFromPreviousStage":
                    0,
            },
        ]
    )

    audit.to_csv(
        AUDIT_FILE,
        index=False
    )

    log(
        f"Filter audit saved: "
        f"{AUDIT_FILE}"
    )


# ======================================================================
# SUMMARY
# ======================================================================

def save_summary(
    original_count,
    accession_valid_count,
    retrieved_count,
    qc_passed_count,
    exact_duplicates_removed,
    final_count,
    clean_df
):

    unique_accessions = (
        clean_df[
            "NCBIAccession"
        ]
        .nunique()
    )

    unique_sequences = (
        clean_df[
            "SequenceHash"
        ]
        .nunique()
    )

    unique_virus_taxa = (
        clean_df[
            "VirusNCBITaxID"
        ]
        .nunique()
        if "VirusNCBITaxID"
        in clean_df.columns
        else 0
    )

    unique_host_taxa = (
        clean_df[
            "HostNCBITaxID"
        ]
        .nunique()
        if "HostNCBITaxID"
        in clean_df.columns
        else 0
    )

    if "HostClass" in clean_df.columns:

        host_class_counts = (
            clean_df[
                "HostClass"
            ]
            .value_counts()
            .to_dict()
        )

    else:

        host_class_counts = {}

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as handle:

        handle.write(
            "STAGE 03 - SEQUENCE PROCESSING SUMMARY\n"
        )

        handle.write(
            "=" * 70
            + "\n"
        )

        handle.write(
            f"Run time: "
            f"{datetime.now().isoformat()}\n"
        )

        handle.write(
            "\n"
        )

        handle.write(
            "FILTER COUNTS\n"
        )

        handle.write(
            f"Stage 02 prepared records: "
            f"{original_count:,}\n"
        )

        handle.write(
            f"Valid accession records: "
            f"{accession_valid_count:,}\n"
        )

        handle.write(
            f"Records with retrieved sequence: "
            f"{retrieved_count:,}\n"
        )

        handle.write(
            f"Passed sequence QC: "
            f"{qc_passed_count:,}\n"
        )

        handle.write(
            f"Exact duplicate sequences removed: "
            f"{exact_duplicates_removed:,}\n"
        )

        handle.write(
            f"Final retained records: "
            f"{final_count:,}\n"
        )

        handle.write(
            "\n"
        )

        handle.write(
            "FINAL DATASET\n"
        )

        handle.write(
            f"Unique accessions: "
            f"{unique_accessions:,}\n"
        )

        handle.write(
            f"Unique sequences: "
            f"{unique_sequences:,}\n"
        )

        handle.write(
            f"Unique virus taxa: "
            f"{unique_virus_taxa:,}\n"
        )

        handle.write(
            f"Unique host taxa: "
            f"{unique_host_taxa:,}\n"
        )

        handle.write(
            "\n"
        )

        handle.write(
            "HOST CLASS COUNTS\n"
        )

        for host_class, count in sorted(
            host_class_counts.items()
        ):

            handle.write(
                f"{host_class}: "
                f"{count:,}\n"
            )

        handle.write(
            "\n"
        )

        handle.write(
            "SEQUENCE QC RULES\n"
        )

        handle.write(
            f"Minimum length: "
            f"{MIN_LENGTH}\n"
        )

        handle.write(
            f"Maximum length: "
            f"{MAX_LENGTH}\n"
        )

        handle.write(
            f"Maximum ambiguous fraction: "
            f"{MAX_AMBIGUOUS_FRACTION}\n"
        )

        handle.write(
            "Allowed bases: A,C,G,T,N + IUPAC ambiguity codes\n"
        )

        handle.write(
            "\n"
        )

        handle.write(
            "NCBI RETRIEVAL\n"
        )

        handle.write(
            f"Batch size: "
            f"{BATCH_SIZE}\n"
        )

        handle.write(
            f"Maximum retries: "
            f"{MAX_RETRIES}\n"
        )

        handle.write(
            "Recursive batch splitting: enabled\n"
        )

        handle.write(
            "Individual accession fallback: enabled\n"
        )

    log(
        f"Summary saved: "
        f"{SUMMARY_FILE}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    reset_log()

    log(
        "=" * 70
    )

    log(
        "VIR2VEC HOST PREDICTION"
    )

    log(
        "STAGE 03 - NCBI SEQUENCE RETRIEVAL AND PREPROCESSING"
    )

    log(
        "=" * 70
    )

    log(
        f"Project root: "
        f"{PROJECT_ROOT}"
    )

    log(
        f"Input: "
        f"{INPUT_FILE}"
    )

    log(
        f"NCBI batch size: "
        f"{BATCH_SIZE}"
    )

    log(
        f"NCBI max retries: "
        f"{MAX_RETRIES}"
    )

    # --------------------------------------------------------------
    # Configure NCBI
    # --------------------------------------------------------------

    configure_ncbi()

    # --------------------------------------------------------------
    # Load Stage 02 dataset
    # --------------------------------------------------------------

    df = load_prepared_dataset()

    original_count = len(
        df
    )

    # --------------------------------------------------------------
    # Prepare accessions
    # --------------------------------------------------------------

    df = prepare_accessions(
        df
    )

    accession_valid_count = len(
        df
    )

    accessions = sorted(
        df[
            "NCBIAccession"
        ]
        .drop_duplicates()
        .tolist()
    )

    # --------------------------------------------------------------
    # Load cache
    # --------------------------------------------------------------

    sequences = load_sequence_cache()

    # --------------------------------------------------------------
    # Retrieve missing sequences
    # --------------------------------------------------------------

    sequences = retrieve_missing_sequences(
        accessions,
        sequences
    )

    # --------------------------------------------------------------
    # Build Stage-02-authorised sequence dictionary
    # --------------------------------------------------------------
    #
    # The cumulative NCBI cache may contain sequences from previous
    # runs.  It is a sequence store only; it must never define dataset
    # membership.  Stage 02 is the sole authority for which accessions
    # are allowed into the final dataset.
    # --------------------------------------------------------------

    requested_accessions = set(
        accessions
    )

    authorised_sequences = {
        accession: sequences[accession]
        for accession in requested_accessions
        if accession in sequences
    }

    unexpected_cached = (
        set(sequences)
        - requested_accessions
    )

    log("")
    log("=" * 70)
    log("STAGE-02 PROVENANCE ENFORCEMENT")
    log("=" * 70)

    log(
        f"Sequences in cumulative cache: "
        f"{len(sequences):,}"
    )

    log(
        f"Stage-02-authorised accessions: "
        f"{len(requested_accessions):,}"
    )

    log(
        f"Authorised sequences available: "
        f"{len(authorised_sequences):,}"
    )

    log(
        f"Stale/unrequested cache sequences ignored: "
        f"{len(unexpected_cached):,}"
    )

    missing_authorised = (
        requested_accessions
        - set(authorised_sequences)
    )

    if missing_authorised:
        missing_file = (
            RESULTS_DIR
            / "stage03_missing_requested_accessions.csv"
        )

        pd.DataFrame(
            {
                "NCBIAccession":
                    sorted(missing_authorised)
            }
        ).to_csv(
            missing_file,
            index=False
        )

        raise RuntimeError(
            f"{len(missing_authorised):,} Stage-02 accessions "
            f"still have no sequence. Final dataset will not be "
            f"created. See: {missing_file}"
        )

    # --------------------------------------------------------------
    # Build clean model-ready dataset ONLY from Stage 02 accessions
    # --------------------------------------------------------------

    clean_df, qc_failures, exact_duplicates_removed = (
        build_clean_dataset(
            df,
            authorised_sequences
        )
    )

    retrieved_count = sum(
        accession in sequences
        for accession in accessions
    )

    qc_passed_count = (
        retrieved_count
        - len(qc_failures)
    )

    # --------------------------------------------------------------
    # Validate accession/taxonomy integrity
    # --------------------------------------------------------------

    clean_df = validate_integrity(
        clean_df
    )

    final_count = len(
        clean_df
    )

    # --------------------------------------------------------------
    # Save final FASTA
    # --------------------------------------------------------------

    save_clean_fasta(
        clean_df
    )

    # --------------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------------

    save_manifest(
        clean_df
    )

    # --------------------------------------------------------------
    # Save audit
    # --------------------------------------------------------------

    save_filter_audit(
        original_count,
        accession_valid_count,
        retrieved_count,
        qc_passed_count,
        exact_duplicates_removed,
        final_count
    )

    # --------------------------------------------------------------
    # Save summary
    # --------------------------------------------------------------

    save_summary(
        original_count,
        accession_valid_count,
        retrieved_count,
        qc_passed_count,
        exact_duplicates_removed,
        final_count,
        clean_df
    )

    # --------------------------------------------------------------
    # Final report
    # --------------------------------------------------------------

    log("")
    log(
        "=" * 70
    )

    log(
        "STAGE 03 COMPLETE"
    )

    log(
        "=" * 70
    )

    log(
        f"Prepared records: "
        f"{original_count:,}"
    )

    log(
        f"Valid accessions: "
        f"{accession_valid_count:,}"
    )

    log(
        f"Sequences retrieved: "
        f"{retrieved_count:,}"
    )

    log(
        f"Passed QC: "
        f"{qc_passed_count:,}"
    )

    log(
        f"Exact duplicates removed: "
        f"{exact_duplicates_removed:,}"
    )

    log(
        f"Final retained records: "
        f"{final_count:,}"
    )

    log(
        f"Final FASTA: "
        f"{FINAL_FASTA}"
    )

    log(
        f"Manifest: "
        f"{MANIFEST_FILE}"
    )

    log(
        "=" * 70
    )


if __name__ == "__main__":

    main()
