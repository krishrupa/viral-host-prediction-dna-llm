#!/usr/bin/env python3

"""
Stage 02 - Sequence-level dataset preparation

VIRION -> taxonomy integration -> biological filtering
       -> candidate virus-taxon selection
       -> accession expansion
       -> sequence-level deduplication
       -> sequence-level cap
       -> prepared dataset

Target:
    Aves vs Mammalia

Important:
    VIRION association rows may contain multiple NCBI identifiers
    separated by commas. These are expanded so that the modelling
    dataset operates at sequence level rather than association-row level.
"""

from pathlib import Path
import logging
import re
import sys

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Repository root, resolved from this file's location so the pipeline
# runs from any checkout without editing paths.

RAW_DIR = PROJECT_ROOT / "Data" / "Raw"
INTERMEDIATE_DIR = PROJECT_ROOT / "Data" / "Intermediate"
RESULTS_DIR = PROJECT_ROOT / "Results" / "Metrics"
LOG_DIR = PROJECT_ROOT / "Logs"

VIRION_FILE = RAW_DIR / "virion.csv.gz"
ACCESSION_FILE = RAW_DIR / "ncbi_accession.csv.gz"
TAX_TABLE_FILE = RAW_DIR / "tax_table.csv.gz"
HOST_TAXONOMY_FILE = RAW_DIR / "taxonomy_host.csv"

OUTPUT_FILE = (
    INTERMEDIATE_DIR / "prepared_dataset.csv"
)

SELECTION_FILE = (
    RESULTS_DIR / "stage02_selected_virus_taxa.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR / "stage02_data_preparation_summary.csv"
)

CAP_FILE = (
    RESULTS_DIR / "stage02_sequence_cap_summary.csv"
)

HOST_CONFLICT_FILE = (
    RESULTS_DIR / "stage02_host_taxonomy_conflicts.csv"
)

LOG_FILE = (
    LOG_DIR / "02_data_preparation.log"
)

RANDOM_STATE = 42

STUDY_HOST_CLASSES = [
    "aves",
    "mammalia",
]

MIN_SEQUENCES_PER_HOST_CLASS = 20  # minimum unique accessions for candidate eligibility

MIN_HOST_TAXA_PER_CLASS = 3

MIN_BALANCE = 0.30

MAX_SEQUENCES_PER_VIRUS_HOST_CLASS = 500


# ============================================================
# DIRECTORIES
# ============================================================

for directory in [
    INTERMEDIATE_DIR,
    RESULTS_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("stage02")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(LOG_FILE)
file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)


# ============================================================
# HELPERS
# ============================================================

def require_columns(
    dataframe,
    columns,
    dataset_name,
):
    missing = [
        c for c in columns
        if c not in dataframe.columns
    ]

    if missing:
        raise RuntimeError(
            f"{dataset_name} is missing columns: {missing}"
        )


def split_accession_field(value):
    """
    Split a VIRION accession field into individual identifiers.

    Examples:
        ABC123.1
        ABC123.1,ABC124.1
        12345678
        12345678,12345679
    """

    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    parts = re.split(
        r"\s*,\s*",
        value,
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


def normalise_host_class(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if not value:
        return np.nan

    return value


def calculate_balance(
    aves,
    mammalia,
):
    maximum = max(
        aves,
        mammalia,
    )

    if maximum == 0:
        return 0.0

    return (
        min(
            aves,
            mammalia,
        )
        / maximum
    )


# ============================================================
# START
# ============================================================

logger.info("=" * 70)
logger.info(
    "STAGE 02 - SEQUENCE-LEVEL DATA PREPARATION"
)
logger.info("=" * 70)

logger.info(
    "Project root: %s",
    PROJECT_ROOT,
)

logger.info(
    "Random state: %d",
    RANDOM_STATE,
)

logger.info(
    "Study host classes: %s",
    ", ".join(STUDY_HOST_CLASSES),
)

logger.info(
    "Sequence cap per virus x host class: %d",
    MAX_SEQUENCES_PER_VIRUS_HOST_CLASS,
)


# ============================================================
# INPUT CHECK
# ============================================================

for path in [
    VIRION_FILE,
    ACCESSION_FILE,
    TAX_TABLE_FILE,
    HOST_TAXONOMY_FILE,
]:

    if not path.exists():
        raise FileNotFoundError(
            f"Missing input file: {path}"
        )

    logger.info(
        "Input found: %s",
        path,
    )


# ============================================================
# LOAD DATA
# ============================================================

logger.info("=" * 70)
logger.info("LOADING RAW DATA")
logger.info("=" * 70)

logger.info(
    "Loading VIRION association data..."
)

virion = pd.read_csv(
    VIRION_FILE,
    compression="gzip",
    encoding="latin1",
    low_memory=False,
)

logger.info(
    "VIRION rows: %d",
    len(virion),
)

logger.info(
    "Loading NCBI accession mapping..."
)

accession = pd.read_csv(
    ACCESSION_FILE,
    compression="gzip",
    encoding="latin1",
    low_memory=False,
)

logger.info(
    "NCBI accession rows: %d",
    len(accession),
)

logger.info(
    "Loading taxonomic table..."
)

tax_table = pd.read_csv(
    TAX_TABLE_FILE,
    compression="gzip",
    encoding="latin1",
    low_memory=False,
)

logger.info(
    "Taxonomy rows: %d",
    len(tax_table),
)

logger.info(
    "Loading host taxonomy..."
)

host_taxonomy = pd.read_csv(
    HOST_TAXONOMY_FILE,
    encoding="latin1",
    low_memory=False,
)

logger.info(
    "Host taxonomy rows: %d",
    len(host_taxonomy),
)


# ============================================================
# COLUMN CHECKS
# ============================================================

require_columns(
    virion,
    [
        "AssocID",
        "HostTaxHashID",
        "VirusTaxHashID",
    ],
    "virion.csv.gz",
)

require_columns(
    accession,
    [
        "AssocID",
        "NCBIAccession",
    ],
    "ncbi_accession.csv.gz",
)

require_columns(
    tax_table,
    [
        "TaxHashID",
        "ScientificName",
        "NCBITaxID",
    ],
    "tax_table.csv.gz",
)

require_columns(
    host_taxonomy,
    [
        "HostTaxID",
        "HostClass",
    ],
    "taxonomy_host.csv",
)


# ============================================================
# NORMALISE IDENTIFIERS
# ============================================================

for column in [
    "AssocID",
    "HostTaxHashID",
    "VirusTaxHashID",
]:

    virion[column] = (
        virion[column]
        .astype(str)
        .str.strip()
    )


accession["AssocID"] = (
    accession["AssocID"]
    .astype(str)
    .str.strip()
)

tax_table["TaxHashID"] = (
    tax_table["TaxHashID"]
    .astype(str)
    .str.strip()
)

host_taxonomy["HostTaxID"] = (
    host_taxonomy["HostTaxID"]
    .astype(str)
    .str.strip()
)

tax_table["NCBITaxID"] = pd.to_numeric(
    tax_table["NCBITaxID"],
    errors="coerce",
)

host_taxonomy["HostTaxID_numeric"] = pd.to_numeric(
    host_taxonomy["HostTaxID"],
    errors="coerce",
)


# ============================================================
# ACCESSION TABLE VALIDATION
# ============================================================

if accession["AssocID"].duplicated().any():

    duplicate_count = int(
        accession["AssocID"].duplicated().sum()
    )

    raise RuntimeError(
        "Duplicate AssocID values found in "
        f"accession mapping: {duplicate_count}"
    )


# ============================================================
# MERGE ACCESSIONS
# ============================================================

logger.info("=" * 70)
logger.info("ACCESSION MAPPING")
logger.info("=" * 70)

association_rows = len(virion)

data = virion.merge(
    accession[
        [
            "AssocID",
            "NCBIAccession",
        ]
    ],
    on="AssocID",
    how="left",
    validate="one_to_one",
)

if len(data) != association_rows:

    raise RuntimeError(
        "Association row count changed after "
        "accession merge."
    )

logger.info(
    "Rows after accession merge: %d",
    len(data),
)

logger.info(
    "Missing NCBI accession fields: %d",
    int(
        data["NCBIAccession"].isna().sum()
    ),
)


# ============================================================
# VIRUS TAXONOMY
# ============================================================

logger.info(
    "Mapping virus taxonomy..."
)

virus_tax = tax_table[
    [
        "TaxHashID",
        "ScientificName",
        "NCBITaxID",
    ]
].copy()

virus_tax = virus_tax.rename(
    columns={
        "TaxHashID": "VirusTaxHashID",
        "ScientificName": "VirusScientificName",
        "NCBITaxID": "VirusNCBITaxID",
    }
)

virus_tax["VirusTaxHashID"] = (
    virus_tax["VirusTaxHashID"]
    .astype(str)
    .str.strip()
)

data = data.merge(
    virus_tax,
    on="VirusTaxHashID",
    how="left",
    validate="many_to_one",
)

logger.info(
    "Missing virus scientific names: %d",
    int(
        data["VirusScientificName"].isna().sum()
    ),
)

logger.info(
    "Missing virus NCBI tax IDs: %d",
    int(
        data["VirusNCBITaxID"].isna().sum()
    ),
)


# ============================================================
# HOST TAXONOMY BRIDGE
# ============================================================

logger.info(
    "Mapping host taxonomy through taxonomic bridge..."
)

host_bridge = tax_table[
    [
        "TaxHashID",
        "NCBITaxID",
    ]
].copy()

host_bridge = host_bridge.rename(
    columns={
        "TaxHashID": "HostTaxHashID",
        "NCBITaxID": "HostNCBITaxID",
    }
)

host_bridge["HostTaxHashID"] = (
    host_bridge["HostTaxHashID"]
    .astype(str)
    .str.strip()
)

data = data.merge(
    host_bridge,
    on="HostTaxHashID",
    how="left",
    validate="many_to_one",
)


# ============================================================
# HOST TAXONOMY RESOLUTION
# ============================================================

logger.info(
    "Resolving host taxonomy..."
)

host_lookup_raw = host_taxonomy[
    [
        "HostTaxID_numeric",
        "Host",
        "HostGenus",
        "HostFamily",
        "HostOrder",
        "HostClass",
        "HostNCBIResolved",
    ]
].copy()

host_lookup_raw = host_lookup_raw.rename(
    columns={
        "HostTaxID_numeric": "HostNCBITaxID",
    }
)

host_lookup_raw["HostClass"] = (
    host_lookup_raw["HostClass"]
    .apply(normalise_host_class)
)

host_lookup_raw = host_lookup_raw[
    host_lookup_raw["HostNCBITaxID"].notna()
].copy()


# ------------------------------------------------------------
# Detect conflicting taxonomy
# ------------------------------------------------------------

host_class_counts = (
    host_lookup_raw
    .dropna(subset=["HostClass"])
    .groupby(
        "HostNCBITaxID"
    )["HostClass"]
    .nunique()
)

conflicting_ids = set(
    host_class_counts[
        host_class_counts > 1
    ].index
)

logger.info(
    "Host NCBI IDs with conflicting HostClass rows: %d",
    len(conflicting_ids),
)


# ------------------------------------------------------------
# Resolve conflicts transparently
# ------------------------------------------------------------

conflict_records = []

for host_id in sorted(
    conflicting_ids
):

    subset = host_lookup_raw[
        host_lookup_raw[
            "HostNCBITaxID"
        ]
        == host_id
    ].copy()

    class_counts = (
        subset["HostClass"]
        .value_counts()
    )

    selected_class = (
        class_counts
        .sort_values(
            ascending=False
        )
        .index[0]
    )

    conflict_records.append(
        {
            "HostNCBITaxID": host_id,
            "ObservedHostClasses": ";".join(
                sorted(
                    class_counts.index.tolist()
                )
            ),
            "SelectedHostClass": selected_class,
            "RowsForHost": len(subset),
            "SelectionBasis": (
                "Most frequent non-null HostClass"
            ),
        }
    )


conflict_table = pd.DataFrame(
    conflict_records
)

conflict_table.to_csv(
    HOST_CONFLICT_FILE,
    index=False,
)

logger.info(
    "Host taxonomy conflict report saved: %s",
    HOST_CONFLICT_FILE,
)


# ------------------------------------------------------------
# Build one deterministic host lookup row
# ------------------------------------------------------------

host_rows = []

for host_id, group in (
    host_lookup_raw
    .groupby(
        "HostNCBITaxID",
        sort=False,
    )
):

    valid_classes = (
        group["HostClass"]
        .dropna()
        .value_counts()
    )

    if len(valid_classes) > 0:

        selected_class = (
            valid_classes
            .sort_values(
                ascending=False
            )
            .index[0]
        )

    else:

        selected_class = np.nan

    # Choose the first row as representative metadata,
    # but replace HostClass with the resolved class.
    representative = group.iloc[0].copy()

    representative[
        "HostClass"
    ] = selected_class

    host_rows.append(
        representative
    )


host_lookup = pd.DataFrame(
    host_rows
)

data = data.merge(
    host_lookup,
    on="HostNCBITaxID",
    how="left",
    validate="many_to_one",
)

logger.info(
    "Rows after host taxonomy mapping: %d",
    len(data),
)


# ============================================================
# INITIAL BIOLOGICAL FILTER
# ============================================================

logger.info("=" * 70)
logger.info(
    "INITIAL BIOLOGICAL FILTERING"
)
logger.info("=" * 70)

data["HostClass"] = (
    data["HostClass"]
    .apply(normalise_host_class)
)

data["VirusScientificName"] = (
    data["VirusScientificName"]
    .astype("string")
    .str.strip()
)

before_filter = len(data)

data = data[
    data["NCBIAccession"].notna()
    & data["VirusScientificName"].notna()
    & data["VirusNCBITaxID"].notna()
    & data["HostNCBITaxID"].notna()
    & data["HostClass"].isin(
        STUDY_HOST_CLASSES
    )
].copy()

logger.info(
    "Rows before filtering: %d",
    before_filter,
)

logger.info(
    "Rows after biological filtering: %d",
    len(data),
)

logger.info(
    "Rows removed: %d",
    before_filter - len(data),
)


# ============================================================
# ACCESSION STRUCTURE AUDIT
# ============================================================

logger.info("=" * 70)
logger.info(
    "ACCESSION STRUCTURE"
)
logger.info("=" * 70)

data["_AccessionList"] = (
    data["NCBIAccession"]
    .apply(split_accession_field)
)

data["_AccessionCount"] = (
    data["_AccessionList"]
    .str.len()
)

total_references = int(
    data["_AccessionCount"].sum()
)

multi_rows = int(
    (
        data["_AccessionCount"] > 1
    ).sum()
)

logger.info(
    "Association rows: %d",
    len(data),
)

logger.info(
    "Individual accession references: %d",
    total_references,
)

logger.info(
    "Rows with multiple accessions: %d",
    multi_rows,
)

logger.info(
    "Maximum accessions in one row: %d",
    int(
        data["_AccessionCount"].max()
    ),
)


# ============================================================
# VIRUS-TAXON CANDIDATE SELECTION
# ============================================================

logger.info("=" * 70)
logger.info(
    "VIRUS CANDIDATE SELECTION"
)
logger.info("=" * 70)

logger.info(
    "Minimum UNIQUE NCBI accessions per host class: %d",
    MIN_SEQUENCES_PER_HOST_CLASS,
)

logger.info(
    "Minimum host taxa per class: %d",
    MIN_HOST_TAXA_PER_CLASS,
)

logger.info(
    "Minimum balance: %.2f",
    MIN_BALANCE,
)

logger.info(
    "Selection unit: NCBI virus taxon ID (not necessarily species rank)."
)
logger.info(
    "VirusScientificName is retained as source taxonomy metadata; "
    "higher-rank 'sp.' taxa are not relabelled as species."
)


candidate_records = []

for virus_id, group in data.groupby(
    "VirusNCBITaxID",
    dropna=False,
):

    names = (
        group["VirusScientificName"]
        .dropna()
        .astype(str)
    )

    virus_name = (
        names.iloc[0]
        if len(names) > 0
        else "unknown"
    )

    class_counts = {}
    host_taxa_counts = {}

    for host_class in STUDY_HOST_CLASSES:

        subset = group[
            group["HostClass"]
            == host_class
        ]

        # Candidate eligibility is based on UNIQUE accession identifiers,
        # not the number of VIRION association references. A single NCBI
        # accession can occur in multiple association rows; counting those
        # rows would artificially inflate sequence support.
        accession_values = (
            subset["_AccessionList"]
            .explode()
            .dropna()
            .astype(str)
            .str.strip()
            .str.replace(r"\.\d+$", "", regex=True)
        )
        accession_values = accession_values[
            accession_values.ne("")
        ]

        class_counts[
            host_class
        ] = int(
            accession_values.nunique()
        )

        host_taxa_counts[
            host_class
        ] = int(
            subset["HostNCBITaxID"]
            .nunique()
        )

    aves = class_counts["aves"]
    mammalia = class_counts["mammalia"]

    balance = calculate_balance(
        aves,
        mammalia,
    )

    pass_sequences = all(
        class_counts[c]
        >= MIN_SEQUENCES_PER_HOST_CLASS
        for c in STUDY_HOST_CLASSES
    )

    pass_host_taxa = all(
        host_taxa_counts[c]
        >= MIN_HOST_TAXA_PER_CLASS
        for c in STUDY_HOST_CLASSES
    )

    pass_balance = (
        balance >= MIN_BALANCE
    )

    selected = (
        pass_sequences
        and pass_host_taxa
        and pass_balance
    )

    candidate_records.append(
        {
            "VirusNCBITaxID": virus_id,
            "VirusScientificName": virus_name,
            "AvesSequences": aves,
            "MammaliaSequences": mammalia,
            "AvesHostTaxa": host_taxa_counts[
                "aves"
            ],
            "MammaliaHostTaxa": host_taxa_counts[
                "mammalia"
            ],
            "Balance": balance,
            "PassSequenceSupport": pass_sequences,
            "PassHostTaxa": pass_host_taxa,
            "PassBalance": pass_balance,
            "Selected": selected,
        }
    )


candidate_table = pd.DataFrame(
    candidate_records
)

candidate_table = candidate_table.sort_values(
    [
        "Selected",
        "Balance",
        "VirusScientificName",
    ],
    ascending=[
        False,
        False,
        True,
    ],
)

candidate_table.to_csv(
    SELECTION_FILE,
    index=False,
)

selected_virus_ids = set(
    candidate_table.loc[
        candidate_table["Selected"],
        "VirusNCBITaxID",
    ]
)

logger.info(
    "Virus taxa evaluated: %d",
    len(candidate_table),
)

logger.info(
    "Virus taxa selected: %d",
    len(selected_virus_ids),
)

if not selected_virus_ids:

    raise RuntimeError(
        "No virus taxa passed the candidate selection criteria."
    )


# ============================================================
# KEEP SELECTED VIRUSES
# ============================================================

data = data[
    data["VirusNCBITaxID"].isin(
        selected_virus_ids
    )
].copy()

logger.info(
    "Association rows after candidate selection: %d",
    len(data),
)


# ============================================================
# EXPAND ACCESSIONS
# ============================================================

logger.info("=" * 70)
logger.info(
    "EXPANDING ACCESSIONS TO SEQUENCE LEVEL"
)
logger.info("=" * 70)

sequence_columns = [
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
    "HostNCBIResolved",
]

expanded = data[
    sequence_columns
].copy()

expanded["NCBIAccession"] = (
    expanded["NCBIAccession"]
    .apply(split_accession_field)
)

expanded = expanded.explode(
    "NCBIAccession",
    ignore_index=True,
)

expanded["NCBIAccession"] = (
    expanded["NCBIAccession"]
    .astype(str)
    .str.strip()
)

expanded = expanded[
    expanded["NCBIAccession"].ne("")
].copy()

logger.info(
    "Sequence records after expansion: %d",
    len(expanded),
)

logger.info(
    "Unique NCBI identifiers after expansion: %d",
    expanded["NCBIAccession"].nunique(),
)


# ============================================================
# IDENTIFIER DEDUPLICATION
# ============================================================

logger.info("=" * 70)
logger.info(
    "NCBI IDENTIFIER DEDUPLICATION"
)
logger.info("=" * 70)

before_dedup = len(expanded)

duplicate_mask = expanded.duplicated(
    subset=["NCBIAccession"],
    keep="first",
)

duplicate_count = int(
    duplicate_mask.sum()
)

expanded = expanded[
    ~duplicate_mask
].copy()

logger.info(
    "Duplicate NCBI identifiers removed: %d",
    duplicate_count,
)

logger.info(
    "Records after deduplication: %d",
    len(expanded),
)


# ============================================================
# SEQUENCE-LEVEL CAP
# ============================================================

logger.info("=" * 70)
logger.info(
    "SEQUENCE-LEVEL CAP"
)
logger.info("=" * 70)

rng = np.random.RandomState(
    RANDOM_STATE
)

kept_groups = []
cap_records = []

for (
    virus_id,
    host_class,
), group in expanded.groupby(
    [
        "VirusNCBITaxID",
        "HostClass",
    ],
    sort=False,
):

    group = group.copy()

    before_cap = len(group)

    if (
        before_cap
        > MAX_SEQUENCES_PER_VIRUS_HOST_CLASS
    ):

        selected_indices = rng.choice(
            group.index.to_numpy(),
            size=MAX_SEQUENCES_PER_VIRUS_HOST_CLASS,
            replace=False,
        )

        group = group.loc[
            selected_indices
        ].copy()

    after_cap = len(group)

    kept_groups.append(group)

    cap_records.append(
        {
            "VirusNCBITaxID": virus_id,
            "HostClass": host_class,
            "BeforeCap": before_cap,
            "AfterCap": after_cap,
            "RemovedByCap": (
                before_cap - after_cap
            ),
        }
    )


expanded = pd.concat(
    kept_groups,
    ignore_index=True,
)

cap_table = pd.DataFrame(
    cap_records
)

cap_table.to_csv(
    CAP_FILE,
    index=False,
)

logger.info(
    "Records after sequence-level cap: %d",
    len(expanded),
)

logger.info(
    "Maximum final group size: %d",
    int(
        cap_table["AfterCap"].max()
    ),
)


# ============================================================
# FINAL SORT
# ============================================================

expanded = expanded.sort_values(
    [
        "VirusNCBITaxID",
        "HostClass",
        "NCBIAccession",
    ],
    kind="mergesort",
).reset_index(
    drop=True
)


# ============================================================
# FINAL INTEGRITY CHECKS
# ============================================================

logger.info("=" * 70)
logger.info(
    "FINAL INTEGRITY CHECKS"
)
logger.info("=" * 70)

if expanded[
    "NCBIAccession"
].isna().any():

    raise RuntimeError(
        "Missing NCBI identifiers remain."
    )

if expanded[
    "NCBIAccession"
].duplicated().any():

    raise RuntimeError(
        "Duplicate NCBI identifiers remain."
    )

observed_classes = set(
    expanded[
        "HostClass"
    ].dropna().unique()
)

if observed_classes != set(
    STUDY_HOST_CLASSES
):

    raise RuntimeError(
        "Unexpected host classes remain: "
        f"{observed_classes}"
    )

virus_class_counts = (
    expanded
    .groupby(
        "VirusNCBITaxID"
    )["HostClass"]
    .nunique()
)

single_class_viruses = (
    virus_class_counts[
        virus_class_counts < 2
    ]
)

if len(single_class_viruses) > 0:

    raise RuntimeError(
        "Virus taxa with only one host class "
        "remain after sequence-level processing."
    )

final_group_sizes = (
    expanded
    .groupby(
        [
            "VirusNCBITaxID",
            "HostClass",
        ]
    )
    .size()
)

if (
    final_group_sizes
    > MAX_SEQUENCES_PER_VIRUS_HOST_CLASS
).any():

    raise RuntimeError(
        "Sequence-level cap violated."
    )

logger.info(
    "NCBI identifier uniqueness: PASS"
)

logger.info(
    "Host-class restriction: PASS"
)

logger.info(
    "Both host classes present: PASS"
)

logger.info(
    "All selected virus taxa have both classes: PASS"
)

logger.info(
    "Sequence-level cap: PASS"
)

# Report, rather than silently remove, source taxa whose scientific names
# indicate an unresolved/broad "sp." taxonomic entity. These remain valid
# virus-taxon identifiers for the computational task, but must not be called
# species in downstream reporting.
broad_sp_taxa = expanded[
    expanded["VirusScientificName"]
    .astype(str)
    .str.lower()
    .str.contains(r"\\bsp\\.?\\s*$", regex=True, na=False)
]["VirusScientificName"].drop_duplicates().tolist()

logger.info(
    "Selected source taxa with broad 'sp.' naming: %d",
    len(broad_sp_taxa)
)

if broad_sp_taxa:
    logger.info(
        "Broad 'sp.' taxa retained as source virus-taxon labels: %s",
        "; ".join(sorted(broad_sp_taxa))
    )


# ============================================================
# FINAL STATISTICS
# ============================================================

final_records = len(expanded)

final_accessions = (
    expanded["NCBIAccession"]
    .nunique()
)

final_viruses = (
    expanded["VirusNCBITaxID"]
    .nunique()
)

final_hosts = (
    expanded["HostNCBITaxID"]
    .nunique()
)

final_aves = int(
    (
        expanded["HostClass"]
        == "aves"
    ).sum()
)

final_mammalia = int(
    (
        expanded["HostClass"]
        == "mammalia"
    ).sum()
)

logger.info("=" * 70)
logger.info(
    "FINAL DATASET SUMMARY"
)
logger.info("=" * 70)

logger.info(
    "Final sequence records: %d",
    final_records,
)

logger.info(
    "Unique NCBI identifiers: %d",
    final_accessions,
)

logger.info(
    "Unique virus taxa: %d",
    final_viruses,
)

logger.info(
    "Unique host taxa: %d",
    final_hosts,
)

logger.info(
    "Aves sequences: %d",
    final_aves,
)

logger.info(
    "Mammalia sequences: %d",
    final_mammalia,
)


# ============================================================
# VIRUS x HOST SUMMARY
# ============================================================

logger.info("")
logger.info(
    "Virus x host-class sequence counts:"
)

virus_host_summary = (
    expanded
    .groupby(
        [
            "VirusNCBITaxID",
            "VirusScientificName",
            "HostClass",
        ]
    )
    .size()
    .unstack(
        fill_value=0
    )
    .reset_index()
)

for host_class in STUDY_HOST_CLASSES:

    if host_class not in (
        virus_host_summary.columns
    ):

        virus_host_summary[
            host_class
        ] = 0

virus_host_summary["Balance"] = (
    virus_host_summary.apply(
        lambda row: calculate_balance(
            int(row["aves"]),
            int(row["mammalia"]),
        ),
        axis=1,
    )
)

for _, row in (
    virus_host_summary
    .sort_values(
        "VirusScientificName"
    )
    .iterrows()
):

    logger.info(
        "  %s (%s): aves=%d | mammalia=%d | balance=%.3f",
        row["VirusScientificName"],
        row["VirusNCBITaxID"],
        int(row["aves"]),
        int(row["mammalia"]),
        float(row["Balance"]),
    )


# ============================================================
# ADD SEQUENCE RECORD ID
# ============================================================

expanded.insert(
    0,
    "SequenceRecordID",
    np.arange(
        1,
        len(expanded) + 1,
    ),
)


# ============================================================
# SAVE FINAL DATASET
# ============================================================

expanded.to_csv(
    OUTPUT_FILE,
    index=False,
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = pd.DataFrame(
    [
        {
            "Stage": "Raw VIRION association rows",
            "Count": len(virion),
        },
        {
            "Stage": "Raw accession mapping rows",
            "Count": len(accession),
        },
        {
            "Stage": "Rows after accession integration",
            "Count": association_rows,
        },
        {
            "Stage": "Rows after biological filtering",
            "Count": len(
                data[
                    data["VirusNCBITaxID"]
                    .isin(selected_virus_ids)
                ]
            ),
        },
        {
            "Stage": "Virus taxa evaluated",
            "Count": len(candidate_table),
        },
        {
            "Stage": "Virus taxa selected",
            "Count": len(selected_virus_ids),
        },
        {
            "Stage": "Accession references after expansion",
            "Count": total_references,
        },
        {
            "Stage": "Sequence records after expansion",
            "Count": before_dedup,
        },
        {
            "Stage": "Duplicate NCBI identifiers removed",
            "Count": duplicate_count,
        },
        {
            "Stage": "Final sequence records",
            "Count": final_records,
        },
        {
            "Stage": "Final unique NCBI identifiers",
            "Count": final_accessions,
        },
        {
            "Stage": "Final virus taxa",
            "Count": final_viruses,
        },
        {
            "Stage": "Final host taxa",
            "Count": final_hosts,
        },
        {
            "Stage": "Final Aves sequences",
            "Count": final_aves,
        },
        {
            "Stage": "Final Mammalia sequences",
            "Count": final_mammalia,
        },
        {
            "Stage": "Host taxonomy conflict IDs",
            "Count": len(conflicting_ids),
        },
    ]
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
)


# ============================================================
# FINISH
# ============================================================

logger.info("=" * 70)
logger.info(
    "STAGE 02 COMPLETE"
)
logger.info("=" * 70)

logger.info(
    "Prepared dataset: %s",
    OUTPUT_FILE,
)

logger.info(
    "Virus selection: %s",
    SELECTION_FILE,
)

logger.info(
    "Sequence cap summary: %s",
    CAP_FILE,
)

logger.info(
    "Host conflict report: %s",
    HOST_CONFLICT_FILE,
)

logger.info(
    "Summary: %s",
    SUMMARY_FILE,
)

logger.info(
    "Log: %s",
    LOG_FILE,
)
