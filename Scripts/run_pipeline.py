#!/usr/bin/env python3

"""
Main pipeline runner for viral host-species prediction.

This script executes the project stages in the correct order and stops
immediately if any stage fails.

Project:
    Fine-tuning a viral genomic language model for host prediction

Usage:
    python Scripts/run_pipeline.py
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "Scripts"
LOG_DIR = PROJECT_ROOT / "Logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------

PIPELINE = [
    ("01", "Virion data audit", "01_audit_virion.py"),
    ("02", "Data preparation", "02_data_preparation.py"),
    ("03", "Sequence preprocessing", "03_sequence_processing.py"),
    ("04", "Dataset splitting", "04_dataset_split.py"),
    ("05", "Embedding generation", "05_generate_embeddings.py"),
    ("06", "Frozen baseline models", "06_baseline_models.py"),
    ("07", "Full fine-tuning", "07_full_finetune.py"),
    ("08", "LoRA fine-tuning", "08_lora_finetune.py"),
    ("09", "Model evaluation", "09_evaluate.py"),
    ("10", "Taxonomy generalisation", "10_taxonomy_generalisation.py"),
]


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = LOG_DIR / f"pipeline_{timestamp}.log"


def log(message):
    """Print a message and write it to the pipeline log."""
    print(message)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# ---------------------------------------------------------------------
# Run one stage
# ---------------------------------------------------------------------

def run_stage(number, name, script_name):
    """Run a single pipeline stage."""

    script_path = SCRIPTS_DIR / script_name

    log("")
    log("=" * 70)
    log(f"STAGE {number}: {name}")
    log(f"Script: {script_name}")
    log("=" * 70)

    if not script_path.exists():
        log(f"ERROR: Script not found: {script_path}")
        return False

    start_time = datetime.now()

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            check=False
        )

        elapsed = datetime.now() - start_time

        if result.returncode != 0:
            log("")
            log(f"FAILED: Stage {number} - {name}")
            log(f"Return code: {result.returncode}")
            log(f"Time: {elapsed}")
            return False

        log("")
        log(f"COMPLETED: Stage {number} - {name}")
        log(f"Time: {elapsed}")

        return True

    except Exception as e:
        log("")
        log(f"ERROR while running stage {number}: {e}")
        return False


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    start_time = datetime.now()

    log("")
    log("#" * 70)
    log("VIRAL HOST PREDICTION PIPELINE")
    log("#" * 70)
    log(f"Project root: {PROJECT_ROOT}")
    log(f"Started: {start_time}")
    log(f"Log file: {log_file}")
    log("")

    for number, name, script_name in PIPELINE:

        success = run_stage(
            number,
            name,
            script_name
        )

        if not success:

            log("")
            log("#" * 70)
            log("PIPELINE STOPPED")
            log(f"Failed stage: {number} - {name}")
            log("#" * 70)

            sys.exit(1)

    elapsed = datetime.now() - start_time

    log("")
    log("#" * 70)
    log("PIPELINE COMPLETED SUCCESSFULLY")
    log("#" * 70)
    log(f"Total time: {elapsed}")
    log("")


if __name__ == "__main__":
    main()
