import pandas as pd
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "Data" / "Raw"
RESULTS_DIR = PROJECT_ROOT / "Results" / "Metrics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

VIRION_FILE = RAW_DIR / "virion.csv.gz"
ACCESSION_FILE = RAW_DIR / "ncbi_accession.csv.gz"
TAX_TABLE_FILE = RAW_DIR / "tax_table.csv.gz"
HOST_TAXONOMY_FILE = RAW_DIR / "taxonomy_host.csv"


# ============================================================
# SETTINGS
# ============================================================

MAJOR_HOST_CLASSES = [
    "mammalia",
    "aves",
]

MIN_SEQUENCES_PER_CLASS = 20


# ============================================================
# HELPER
# ============================================================

def load_csv(path, **kwargs):
    """
    Load CSV/CSV.GZ robustly.

    latin1 is used because the Virion data contains
    non-UTF-8 characters in some text fields.
    """
    return pd.read_csv(
        path,
        encoding="latin1",
        **kwargs
    )


# ============================================================
# START
# ============================================================

print("=" * 100)
print("VIRION DATASET AUDIT")
print("=" * 100)


# ============================================================
# 1. LOAD VIRION
# ============================================================

print("\n[1] Loading Virion associations...")

virion = load_csv(VIRION_FILE)

print(f"Rows: {len(virion):,}")
print(f"Columns: {len(virion.columns)}")

print("\nColumns:")
print(virion.columns.tolist())


# ============================================================
# 2. LOAD ACCESSION MAPPING
# ============================================================

print("\n[2] Loading accession mapping...")

accessions = load_csv(ACCESSION_FILE)

print(f"Rows: {len(accessions):,}")
print(
    f"Unique accessions: "
    f"{accessions['NCBIAccession'].nunique():,}"
)


# ============================================================
# 3. LOAD TAXONOMY
# ============================================================

print("\n[3] Loading taxonomy tables...")

tax_table = load_csv(TAX_TABLE_FILE)
host_taxonomy = load_csv(HOST_TAXONOMY_FILE)

print(f"Virus taxonomy rows: {len(tax_table):,}")
print(f"Host taxonomy rows: {len(host_taxonomy):,}")


# ============================================================
# 4. BASIC VIRION STATISTICS
# ============================================================

print("\n" + "=" * 100)
print("BASIC VIRION STATISTICS")
print("=" * 100)

print(
    f"Association rows:       "
    f"{len(virion):,}"
)

print(
    f"Unique AssocID:         "
    f"{virion['AssocID'].nunique():,}"
)

print(
    f"Unique HostTaxHashID:   "
    f"{virion['HostTaxHashID'].nunique():,}"
)

print(
    f"Unique VirusTaxHashID:  "
    f"{virion['VirusTaxHashID'].nunique():,}"
)


# ============================================================
# 5. MERGE ACCESSIONS
# ============================================================

print(
    "\n[4] Mapping Virion associations "
    "to NCBI accessions..."
)

df = virion.merge(
    accessions,
    on="AssocID",
    how="left"
)

print(
    f"Rows after accession merge: "
    f"{len(df):,}"
)

print(
    f"Associations with accession: "
    f"{df['NCBIAccession'].notna().sum():,}"
)

print(
    f"Associations without accession: "
    f"{df['NCBIAccession'].isna().sum():,}"
)

print(
    f"Unique accessions: "
    f"{df['NCBIAccession'].nunique():,}"
)


# ============================================================
# 6. VIRUS TAXONOMY
# ============================================================

print(
    "\n[5] Mapping virus taxonomy..."
)

tax_table_small = tax_table[
    [
        "TaxHashID",
        "ScientificName",
        "Genus",
        "Family",
        "Order",
        "Class",
        "NCBITaxID",
        "NCBIResolved",
    ]
].drop_duplicates(
    subset=["TaxHashID"]
)

df = df.merge(
    tax_table_small.add_prefix("Virus_"),
    left_on="VirusTaxHashID",
    right_on="Virus_TaxHashID",
    how="left"
)

print(
    f"Virus taxonomy matched: "
    f"{df['Virus_NCBITaxID'].notna().sum():,}"
)

print(
    f"Virus taxonomy missing: "
    f"{df['Virus_NCBITaxID'].isna().sum():,}"
)


# ============================================================
# 7. CORRECT HOST TAXONOMY MAPPING
# ============================================================

print(
    "\n[6] Mapping host taxonomy..."
)

# Normalise host class names
host_taxonomy = host_taxonomy.copy()

host_taxonomy["HostClass"] = (
    host_taxonomy["HostClass"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Remove duplicate HostTaxID rows
host_taxonomy = host_taxonomy.drop_duplicates(
    subset=["HostTaxID"]
)

# ------------------------------------------------------------
# IMPORTANT:
#
# Virion HostTaxHashID is NOT the same thing as
# taxonomy_host HostTaxID.
#
# Correct route:
#
# HostTaxHashID
#       ↓
# tax_table TaxHashID
#       ↓
# tax_table NCBITaxID
#       ↓
# taxonomy_host HostTaxID
#       ↓
# HostClass
# ------------------------------------------------------------

host_hash_map = tax_table[
    [
        "TaxHashID",
        "NCBITaxID"
    ]
].drop_duplicates(
    subset=["TaxHashID"]
)

host_hash_map = host_hash_map.rename(
    columns={
        "TaxHashID": "HostTaxHashID",
        "NCBITaxID": "HostNCBITaxID",
    }
)

df = df.merge(
    host_hash_map,
    on="HostTaxHashID",
    how="left"
)

host_taxonomy_correct = host_taxonomy[
    [
        "HostTaxID",
        "Host",
        "HostGenus",
        "HostFamily",
        "HostOrder",
        "HostClass",
    ]
].drop_duplicates(
    subset=["HostTaxID"]
)

host_taxonomy_correct = (
    host_taxonomy_correct.rename(
        columns={
            "HostTaxID": "HostNCBITaxID",
            "Host": "HostScientificName",
        }
    )
)

df = df.merge(
    host_taxonomy_correct,
    on="HostNCBITaxID",
    how="left"
)

print(
    f"Host NCBI IDs matched: "
    f"{df['HostNCBITaxID'].notna().sum():,}"
)

print(
    f"Host class available: "
    f"{df['HostClass'].notna().sum():,}"
)

print(
    f"Host class missing: "
    f"{df['HostClass'].isna().sum():,}"
)


# ============================================================
# 8. HOST CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 100)
print("HOST CLASS DISTRIBUTION")
print("=" * 100)

host_class_counts = (
    df["HostClass"]
    .value_counts(dropna=False)
)

print(
    host_class_counts.to_string()
)


# ============================================================
# 9. UNIQUE ACCESSIONS BY HOST CLASS
# ============================================================

print("\n" + "=" * 100)
print("UNIQUE ACCESSIONS BY HOST CLASS")
print("=" * 100)

accession_by_class = (
    df.dropna(
        subset=[
            "NCBIAccession",
            "HostClass"
        ]
    )
    .groupby("HostClass")["NCBIAccession"]
    .nunique()
    .sort_values(
        ascending=False
    )
)

print(
    accession_by_class.to_string()
)


# ============================================================
# 10. UNIQUE HOST TAXA BY HOST CLASS
# ============================================================

print("\n" + "=" * 100)
print("UNIQUE HOST TAXA BY HOST CLASS")
print("=" * 100)

host_taxa_by_class = (
    df.dropna(
        subset=[
            "HostNCBITaxID",
            "HostClass"
        ]
    )
    .groupby("HostClass")["HostNCBITaxID"]
    .nunique()
    .sort_values(
        ascending=False
    )
)

print(
    host_taxa_by_class.to_string()
)


# ============================================================
# 11. UNIQUE VIRUS TAXA BY HOST CLASS
# ============================================================

print("\n" + "=" * 100)
print("UNIQUE VIRUS TAXA BY HOST CLASS")
print("=" * 100)

virus_by_class = (
    df.dropna(
        subset=[
            "Virus_ScientificName",
            "HostClass"
        ]
    )
    .groupby("HostClass")["Virus_ScientificName"]
    .nunique()
    .sort_values(
        ascending=False
    )
)

print(
    virus_by_class.to_string()
)


# ============================================================
# 12. MAMMALIA + AVES DATASET
# ============================================================

print("\n" + "=" * 100)
print("MAMMALIA + AVES ANALYSIS")
print("=" * 100)

major = df[
    df["HostClass"].isin(
        MAJOR_HOST_CLASSES
    )
].copy()

print(
    f"Rows: "
    f"{len(major):,}"
)

print(
    f"Unique accessions: "
    f"{major['NCBIAccession'].nunique():,}"
)

print(
    f"Unique virus taxa: "
    f"{major['Virus_ScientificName'].nunique():,}"
)

for host_class in MAJOR_HOST_CLASSES:

    subset = major[
        major["HostClass"] == host_class
    ]

    print(
        f"\n{host_class}:"
    )

    print(
        f"  Associations: "
        f"{len(subset):,}"
    )

    print(
        f"  Unique accessions: "
        f"{subset['NCBIAccession'].nunique():,}"
    )

    print(
        f"  Unique virus taxa: "
        f"{subset['Virus_ScientificName'].nunique():,}"
    )

    print(
        f"  Unique host taxa: "
        f"{subset['HostNCBITaxID'].nunique():,}"
    )


# ============================================================
# 13. VIRUS × HOST-CLASS MATRIX
# ============================================================

print(
    "\n[7] Building virus × host-class matrix..."
)

matrix = (
    major.dropna(
        subset=[
            "Virus_ScientificName",
            "NCBIAccession"
        ]
    )
    .groupby(
        [
            "Virus_ScientificName",
            "HostClass"
        ]
    )["NCBIAccession"]
    .nunique()
    .unstack(
        fill_value=0
    )
)

for host_class in MAJOR_HOST_CLASSES:

    if host_class not in matrix.columns:
        matrix[host_class] = 0

matrix = matrix[
    MAJOR_HOST_CLASSES
]

matrix["total"] = (
    matrix[
        MAJOR_HOST_CLASSES
    ].sum(axis=1)
)

matrix["min_support"] = (
    matrix[
        MAJOR_HOST_CLASSES
    ].min(axis=1)
)

matrix["max_support"] = (
    matrix[
        MAJOR_HOST_CLASSES
    ].max(axis=1)
)

matrix["balance_ratio"] = (
    matrix["min_support"] /
    matrix["max_support"]
)


# ============================================================
# 14. VIRUSES SUPPORTED IN BOTH CLASSES
# ============================================================

print("\n" + "=" * 100)
print("VIRUS TAXA PRESENT IN BOTH MAMMALIA AND AVES")
print("=" * 100)

both_classes = matrix[
    (matrix["mammalia"] > 0) &
    (matrix["aves"] > 0)
].copy()

print(
    f"Virus taxa in both classes: "
    f"{len(both_classes):,}"
)


# ============================================================
# 15. >=20 SEQUENCES PER CLASS
# ============================================================

print("\n" + "=" * 100)
print(
    f"VIRUS CANDIDATES — "
    f">={MIN_SEQUENCES_PER_CLASS} SEQUENCES "
    f"PER HOST CLASS"
)
print("=" * 100)

candidates = matrix[
    (matrix["mammalia"] >= MIN_SEQUENCES_PER_CLASS) &
    (matrix["aves"] >= MIN_SEQUENCES_PER_CLASS)
].copy()

candidates = candidates.sort_values(
    [
        "balance_ratio",
        "total"
    ],
    ascending=[
        False,
        False
    ]
)

print(
    f"Candidate virus taxa: "
    f"{len(candidates):,}"
)

print()

if len(candidates) > 0:

    print(
        candidates[
            [
                "mammalia",
                "aves",
                "total",
                "min_support",
                "max_support",
                "balance_ratio"
            ]
        ].to_string()
    )

else:

    print(
        "No virus taxa satisfy the threshold."
    )


# ============================================================
# 16. BALANCE THRESHOLDS
# ============================================================

print("\n" + "=" * 100)
print("BALANCE THRESHOLD ANALYSIS")
print("=" * 100)

for cutoff in [
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
]:

    selected = candidates[
        candidates["balance_ratio"] >= cutoff
    ]

    print(
        f"Balance >= {cutoff:.1f}: "
        f"{len(selected):,} viruses"
    )


# ============================================================
# 17. SAVE OUTPUTS
# ============================================================

matrix_file = (
    RESULTS_DIR /
    "mammalia_aves_virus_support.csv"
)

candidates_file = (
    RESULTS_DIR /
    "mammalia_aves_candidates_20seq.csv"
)

matrix.to_csv(
    matrix_file
)

candidates.to_csv(
    candidates_file
)

print("\n" + "=" * 100)
print("AUDIT COMPLETE")
print("=" * 100)

print("\nSaved files:")

print(
    f"  {matrix_file}"
)

print(
    f"  {candidates_file}"
)

print("\nNo final dataset has been created yet.")

print("=" * 100)
