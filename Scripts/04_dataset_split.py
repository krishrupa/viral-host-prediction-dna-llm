from pathlib import Path
from datetime import datetime
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE03_FILE = PROJECT_ROOT / "Data" / "Intermediate" / "sequence_manifest.csv"
STAGE02_FILE = PROJECT_ROOT / "Data" / "Intermediate" / "prepared_dataset.csv"

SPLIT_DIR = PROJECT_ROOT / "Data" / "Splits"
RESULTS_DIR = PROJECT_ROOT / "Results" / "Metrics"

TRAIN_FILE = SPLIT_DIR / "train.csv"
VAL_FILE = SPLIT_DIR / "validation.csv"
TEST_FILE = SPLIT_DIR / "test.csv"

SUMMARY_FILE = RESULTS_DIR / "stage04_split_summary.txt"
VIRUS_FILE = RESULTS_DIR / "stage04_virus_presence.csv"


RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

ALLOWED_HOST_CLASSES = {"aves", "mammalia"}


# ============================================================
# HELPERS
# ============================================================

def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def clean_string(series):
    return (
        series.astype(str)
        .str.strip()
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
    )


def normalise_accession(value):
    """Normalise NCBI accession identifiers consistently across stages."""
    if pd.isna(value):
        return None
    value = str(value).strip()
    if not value:
        return None
    return re.sub(r"\.\d+$", "", value)


def check_no_overlap(a, b, column):
    return len(set(a[column]) & set(b[column]))


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 04 - DATASET SPLITTING")
    print("=" * 70)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Started: {datetime.now()}")
    print("=" * 70)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD STAGE 03
    # --------------------------------------------------------

    print("LOADING STAGE 03 DATA")
    print("=" * 70)

    if not STAGE03_FILE.exists():
        fail(f"Stage 03 manifest not found: {STAGE03_FILE}")

    stage03 = pd.read_csv(STAGE03_FILE, low_memory=False)

    print(f"Stage 03 records: {len(stage03):,}")
    print("Stage 03 columns:")
    print("  " + ", ".join(stage03.columns))

    required_stage03 = {
        "NCBIAccession",
        "VirusNCBITaxID",
        "HostNCBITaxID",
        "HostClass",
        "SequenceLength",
        "SequenceHash",
    }

    missing = required_stage03 - set(stage03.columns)

    if missing:
        fail(
            "Stage 03 manifest is missing required columns:\n  - "
            + "\n  - ".join(sorted(missing))
        )

    # --------------------------------------------------------
    # LOAD STAGE 02 PROVENANCE
    # --------------------------------------------------------

    print("\nLOADING STAGE 02 PROVENANCE")
    print("=" * 70)

    if not STAGE02_FILE.exists():
        fail(f"Stage 02 prepared dataset not found: {STAGE02_FILE}")

    stage02 = pd.read_csv(STAGE02_FILE, low_memory=False)

    print(f"Stage 02 records: {len(stage02):,}")

    required_stage02 = {
        "NCBIAccession",
        "AssocID",
        "VirusNCBITaxID",
        "VirusScientificName",
        "HostNCBITaxID",
        "HostClass",
        "Host",
        "HostGenus",
        "HostFamily",
        "HostOrder",
        "HostNCBIResolved",
    }

    missing = required_stage02 - set(stage02.columns)

    if missing:
        fail(
            "Stage 02 prepared dataset is missing required columns:\n  - "
            + "\n  - ".join(sorted(missing))
        )

    # --------------------------------------------------------
    # NORMALISE JOIN KEYS
    # --------------------------------------------------------

    stage03["NCBIAccession"] = (
        stage03["NCBIAccession"].apply(normalise_accession)
    )
    stage02["NCBIAccession"] = (
        stage02["NCBIAccession"].apply(normalise_accession)
    )

    stage03["HostClass"] = (
        clean_string(stage03["HostClass"])
        .str.lower()
    )

    stage02["HostClass"] = (
        clean_string(stage02["HostClass"])
        .str.lower()
    )

    # --------------------------------------------------------
    # DEDUPLICATE STAGE 02 PROVENANCE
    # --------------------------------------------------------

    print("\nPREPARING PROVENANCE JOIN")
    print("=" * 70)

    # Stage 03 has already removed exact duplicate sequences.
    # We need one biological/provenance record per retained accession.
    #
    # If the same accession appears multiple times in Stage 02,
    # retain the first consistent record. Any genuine conflicts
    # are reported rather than silently changing the data.

    conflict_check = (
        stage02.groupby("NCBIAccession")
        .agg(
            virus_taxa=("VirusNCBITaxID", "nunique"),
            virus_names=("VirusScientificName", "nunique"),
            host_taxa=("HostNCBITaxID", "nunique"),
            host_classes=("HostClass", "nunique"),
        )
        .reset_index()
    )

    accession_conflicts = conflict_check[
        (conflict_check["virus_taxa"] > 1)
        | (conflict_check["virus_names"] > 1)
        | (conflict_check["host_taxa"] > 1)
        | (conflict_check["host_classes"] > 1)
    ]

    print(
        f"Stage 02 accessions with provenance conflicts: "
        f"{len(accession_conflicts):,}"
    )

    if len(accession_conflicts) > 0:
        print(
            "WARNING: multiple biological annotations were found for "
            "some accessions. The first record will be retained."
        )

    provenance_columns = [
        "NCBIAccession",
        "AssocID",
        "VirusNCBITaxID",
        "VirusScientificName",
        "HostNCBITaxID",
        "HostClass",
        "Host",
        "HostGenus",
        "HostFamily",
        "HostOrder",
        "HostNCBIResolved",
    ]

    stage02_provenance = (
        stage02[provenance_columns]
        .drop_duplicates(subset=["NCBIAccession"])
        .copy()
    )

    # --------------------------------------------------------
    # MERGE
    # --------------------------------------------------------

    print("\nMERGING STAGE 03 WITH STAGE 02 PROVENANCE")
    print("=" * 70)

    # Stage 03 is authoritative for retained sequence/QC information.
    # Stage 02 is authoritative for biological provenance.
    # Remove duplicated provenance columns from Stage 03 before joining
    # so that the final dataset contains one unambiguous copy.

    stage03_sequence = stage03.drop(
        columns=[
            "SequenceRecordID",
            "AssocID",
            "VirusNCBITaxID",
            "VirusScientificName",
            "HostNCBITaxID",
            "HostClass",
            "Host",
            "HostGenus",
            "HostFamily",
            "HostOrder",
            "HostNCBIResolved",
        ],
        errors="ignore",
    ).copy()

    df = stage03_sequence.merge(
        stage02_provenance,
        on="NCBIAccession",
        how="left",
        validate="one_to_one",
    )

    print(f"Merged records: {len(df):,}")

    # --------------------------------------------------------
    # VERIFY PROVENANCE
    # --------------------------------------------------------

    required_final = {
        "NCBIAccession",
        "AssocID",
        "VirusNCBITaxID",
        "VirusScientificName",
        "HostNCBITaxID",
        "HostClass",
        "SequenceLength",
        "SequenceHash",
    }

    missing = required_final - set(df.columns)

    if missing:
        fail(
            "Merged dataset is still missing required columns:\n  - "
            + "\n  - ".join(sorted(missing))
        )

    missing_names = df["VirusScientificName"].isna().sum()
    missing_virus_ids = df["VirusNCBITaxID"].isna().sum()
    missing_host_ids = df["HostNCBITaxID"].isna().sum()

    print(f"Merged records: {len(df):,}")
    print(f"Missing virus scientific names: {missing_names:,}")
    print(f"Missing virus taxonomy IDs: {missing_virus_ids:,}")
    print(f"Missing host taxonomy IDs: {missing_host_ids:,}")

    if missing_names > 0 or missing_virus_ids > 0 or missing_host_ids > 0:
        fail("Some Stage 03 sequences could not be matched back to Stage 02 provenance.")

    # Independent accession-membership check after normalisation.
    stage02_accessions = set(stage02["NCBIAccession"].dropna())
    stage03_accessions = set(df["NCBIAccession"].dropna())
    unexpected_accessions = stage03_accessions - stage02_accessions

    if unexpected_accessions:
        fail(
            "PROVENANCE FAILURE: Stage 04 contains accessions outside "
            f"Stage 02 after normalisation ({len(unexpected_accessions):,})."
        )

    # --------------------------------------------------------
    # HOST CLASS FILTER
    # --------------------------------------------------------

    df["HostClass"] = clean_string(df["HostClass"]).str.lower()
    df["VirusScientificName"] = clean_string(df["VirusScientificName"])

    before_host_filter = len(df)

    df = df[df["HostClass"].isin(ALLOWED_HOST_CLASSES)].copy()

    print(
        f"Records after Aves/Mammalia filter: "
        f"{len(df):,} "
        f"(removed {before_host_filter - len(df):,})"
    )

    if df.empty:
        fail("No records remain after host-class filtering.")

    # --------------------------------------------------------
    # REMOVE EXACT DUPLICATE ACCESSIONS
    # --------------------------------------------------------

    duplicate_accessions = df["NCBIAccession"].duplicated().sum()

    if duplicate_accessions > 0:
        print(
            f"WARNING: {duplicate_accessions:,} duplicate accessions "
            "remain after merging. Keeping first occurrence."
        )

        df = df.drop_duplicates(
            subset=["NCBIAccession"],
            keep="first",
        ).copy()

    # --------------------------------------------------------
    # RETAIN VIRUSES REPRESENTED IN BOTH HOST CLASSES
    # --------------------------------------------------------

    print("\nCHECKING VIRUS × HOST-CLASS REPRESENTATION")
    print("=" * 70)

    virus_host_counts = (
        df.groupby(["VirusNCBITaxID", "VirusScientificName"])["HostClass"]
        .nunique()
        .reset_index(name="n_host_classes")
    )

    eligible_viruses = virus_host_counts.loc[
        virus_host_counts["n_host_classes"] == 2,
        "VirusNCBITaxID",
    ]

    print(f"Virus taxa before two-class filter: {len(virus_host_counts):,}")
    print(f"Virus taxa represented in both classes: {len(eligible_viruses):,}")

    if len(eligible_viruses) < 2:
        fail("Fewer than two virus taxa are represented in both host classes.")

    df = df[df["VirusNCBITaxID"].isin(eligible_viruses)].copy()

    # --------------------------------------------------------
    # BASIC DATASET SUMMARY
    # --------------------------------------------------------

    print("\nDATASET SUMMARY")
    print("=" * 70)

    print(f"Final candidate records: {len(df):,}")
    print(f"Unique accessions: {df['NCBIAccession'].nunique():,}")
    print(f"Unique virus taxa: {df['VirusNCBITaxID'].nunique():,}")
    print(f"Unique host taxa: {df['HostNCBITaxID'].nunique():,}")

    print("\nHost classes:")
    print(df["HostClass"].value_counts().to_string())

    # --------------------------------------------------------
    # SPLITTING STRATEGY
    # --------------------------------------------------------

    print("\nSPLITTING DATA")
    print("=" * 70)

    # Primary task:
    # host-class prediction for viral sequences.
    #
    # Stratification is performed jointly by virus taxon and host
    # class whenever every group contains at least 3 sequences.
    # This preserves representation of both host classes across
    # the virus taxa while keeping the official test set unseen.

    strat_key = (
        df["VirusNCBITaxID"].astype(str)
        + "__"
        + df["HostClass"].astype(str)
    )

    group_counts = strat_key.value_counts()

    use_joint_stratification = bool((group_counts >= 3).all())

    if use_joint_stratification:
        df["_stratify"] = strat_key
        split_description = "VirusNCBITaxID × HostClass stratified 70/15/15"
    else:
        df["_stratify"] = df["HostClass"]
        split_description = "HostClass stratified 70/15/15"

        print(
            "Some virus × host-class groups contain fewer than 3 sequences; "
            "using HostClass stratification."
        )

    print(f"Strategy: {split_description}")

    # First: 70% train, 30% temporary.
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=df["_stratify"],
    )

    # Then split temporary set equally into validation and test.
    relative_test_size = TEST_SIZE / (VAL_SIZE + TEST_SIZE)

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=temp_df["_stratify"],
    )

    train_df = train_df.drop(columns=["_stratify"])
    val_df = val_df.drop(columns=["_stratify"])
    test_df = test_df.drop(columns=["_stratify"])

    # --------------------------------------------------------
    # RESET INDEX
    # --------------------------------------------------------

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # --------------------------------------------------------
    # LEAKAGE CHECKS
    # --------------------------------------------------------

    print("\nLEAKAGE CHECKS")
    print("=" * 70)

    split_pairs = [
        ("train", train_df, "validation", val_df),
        ("train", train_df, "test", test_df),
        ("validation", val_df, "test", test_df),
    ]

    leakage_fail = False

    for name_a, frame_a, name_b, frame_b in split_pairs:

        accession_overlap = check_no_overlap(
            frame_a,
            frame_b,
            "NCBIAccession",
        )

        hash_overlap = check_no_overlap(
            frame_a,
            frame_b,
            "SequenceHash",
        )

        print(
            f"{name_a} ↔ {name_b}: "
            f"accession overlap={accession_overlap}, "
            f"sequence-hash overlap={hash_overlap}"
        )

        if accession_overlap > 0 or hash_overlap > 0:
            leakage_fail = True

    if leakage_fail:
        fail("Data leakage detected between splits.")

    # --------------------------------------------------------
    # SAVE SPLITS
    # --------------------------------------------------------

    print("\nSAVING SPLITS")
    print("=" * 70)

    train_df.to_csv(TRAIN_FILE, index=False)
    val_df.to_csv(VAL_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print(f"Train:      {len(train_df):,} → {TRAIN_FILE}")
    print(f"Validation: {len(val_df):,} → {VAL_FILE}")
    print(f"Test:       {len(test_df):,} → {TEST_FILE}")

    # --------------------------------------------------------
    # VIRUS PRESENCE TABLE
    # --------------------------------------------------------

    all_virus_ids = sorted(
        set(df["VirusNCBITaxID"].astype(str))
    )

    presence_rows = []

    for virus_id in all_virus_ids:

        virus_name_series = df.loc[
            df["VirusNCBITaxID"].astype(str) == virus_id,
            "VirusScientificName",
        ]

        virus_name = virus_name_series.iloc[0]

        row = {
            "VirusNCBITaxID": virus_id,
            "VirusScientificName": virus_name,
        }

        for split_name, split_df in [
            ("train", train_df),
            ("validation", val_df),
            ("test", test_df),
        ]:
            mask = split_df["VirusNCBITaxID"].astype(str) == virus_id

            row[f"{split_name}_records"] = int(mask.sum())
            row[f"{split_name}_aves"] = int(
                (split_df.loc[mask, "HostClass"] == "aves").sum()
            )
            row[f"{split_name}_mammalia"] = int(
                (split_df.loc[mask, "HostClass"] == "mammalia").sum()
            )

        presence_rows.append(row)

    virus_presence = pd.DataFrame(presence_rows)

    virus_presence.to_csv(
        VIRUS_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # HOST CLASS SUMMARY
    # --------------------------------------------------------

    host_summary = {}

    for split_name, split_df in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        counts = split_df["HostClass"].value_counts()

        host_summary[split_name] = {
            "total": int(len(split_df)),
            "aves": int(counts.get("aves", 0)),
            "mammalia": int(counts.get("mammalia", 0)),
        }

    # --------------------------------------------------------
    # SUMMARY FILE
    # --------------------------------------------------------

    summary_lines = [
        "STAGE 04 - DATASET SPLITTING SUMMARY",
        "=" * 60,
        f"Timestamp: {datetime.now()}",
        "",
        f"Stage 03 input records: {len(stage03):,}",
        f"Final candidate records: {len(df):,}",
        f"Unique accessions: {df['NCBIAccession'].nunique():,}",
        f"Unique virus taxa: {df['VirusNCBITaxID'].nunique():,}",
        f"Unique host taxa: {df['HostNCBITaxID'].nunique():,}",
        "",
        f"Splitting strategy: {split_description}",
        f"Random state: {RANDOM_STATE}",
        "",
        "SPLIT SIZES",
        "-" * 40,
        f"Train: {len(train_df):,}",
        f"Validation: {len(val_df):,}",
        f"Test: {len(test_df):,}",
        "",
        "HOST CLASS COUNTS",
        "-" * 40,
    ]

    for split_name, values in host_summary.items():
        summary_lines.append(
            f"{split_name}: total={values['total']:,}, "
            f"aves={values['aves']:,}, "
            f"mammalia={values['mammalia']:,}"
        )

    summary_lines.extend([
        "",
        "LEAKAGE",
        "-" * 40,
        "NCBI accession overlap: 0",
        "Sequence hash overlap: 0",
        "",
        "FILES",
        "-" * 40,
        str(TRAIN_FILE),
        str(VAL_FILE),
        str(TEST_FILE),
        str(VIRUS_FILE),
    ])

    SUMMARY_FILE.write_text(
        "\n".join(summary_lines) + "\n"
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print("\nFINAL VALIDATION")
    print("=" * 70)

    for split_name, split_df in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:

        print(
            f"{split_name:12s}: "
            f"{len(split_df):,} records | "
            f"viruses={split_df['VirusNCBITaxID'].nunique():,} | "
            f"aves={(split_df['HostClass'] == 'aves').sum():,} | "
            f"mammalia={(split_df['HostClass'] == 'mammalia').sum():,}"
        )

    print("\n" + "=" * 70)
    print("STAGE 04 COMPLETE")
    print("=" * 70)
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Virus presence: {VIRUS_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
