# Data

**No data files are committed to this repository.** All inputs are publicly available and the
instructions below reproduce the exact set used.

The pipeline expects this layout, created automatically by the scripts as they run:

```
Data/
├── Raw/                     Downloaded inputs (see below)
│   ├── virion.csv.gz
│   ├── ncbi_accession.csv.gz
│   ├── tax_table.csv.gz
│   └── taxonomy_host.csv
├── Intermediate/            Written by Stages 02-03
│   ├── prepared_dataset.csv
│   ├── ncbi_retrieved_sequences.fasta
│   ├── clean_sequences.fasta
│   └── sequence_manifest.csv
├── Splits/                  Written by Stage 04
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── Final/
    ├── Embeddings/          Written by Stage 05
    └── Pooling_Ablation/    Written by Stage 12
```

## 1. VIRION

VIRION is an open atlas of vertebrate-virus associations (Carlson et al., 2022), maintained by the
viralemergence project: https://github.com/viralemergence/virion

Four tables are required, placed in `Data/Raw/`:

| File | Contents |
|---|---|
| `virion.csv.gz` | Association records (883,890 rows in the version used) |
| `ncbi_accession.csv.gz` | Association-to-accession mapping |
| `tax_table.csv.gz` | General taxonomy table, used as the host-identifier bridge |
| `taxonomy_host.csv` | Host taxonomy with class labels |

As of mid-2025 VIRION's distribution moved to Zenodo, accessed through the `virionData` package
rather than a flat file in the repository. Check the project README for the current retrieval
method; the file names above are what the scripts expect once you have them.

**A note on the taxonomy bridge.** `HostTaxHashID` in the association table and `HostTaxID` in
`taxonomy_host.csv` belong to different identifier systems and must not be joined directly. Stage 02
routes through `tax_table` as an intermediary: `HostTaxHashID` to `TaxHashID`, then `NCBITaxID` to
`HostTaxID`. A direct join looks plausible and is biologically wrong.

## 2. NCBI / GenBank sequences

Stage 03 retrieves nucleotide sequences by accession through Entrez. Nothing needs downloading in
advance. Set your contact details first, as NCBI requires them:

```bash
export NCBI_EMAIL="your_email@example.com"
export NCBI_API_KEY="your_ncbi_api_key"    # optional; raises the rate limit
```

An API key is free from your NCBI account page and roughly triples the permitted request rate.
Without one the stage still works, just more slowly.

The final run requested 5,237 accessions and retrieved all of them, using conservative batching
with retries, exponential backoff, recursive batch splitting and per-accession fallback. Retrieved
sequences are cached so re-runs do not re-download.

## 3. Model weights

The backbone is downloaded automatically from Hugging Face on first use:
`RaphaelMourad/Mistral-DNA-v1-422M-hg38`. No manual step and no account is needed.

## What the final dataset looks like

If everything runs correctly you should arrive at the figures reported throughout this repository:

| Property | Value |
|---|---|
| Clean sequence records | 4,578 |
| Unique accessions | 4,578 |
| Unique sequence hashes | 4,578 |
| Virus taxon identifiers | 14 |
| Host taxa | 406 |
| Aves records | 2,219 |
| Mammalia records | 2,359 |
| Train / validation / test | 3,204 / 687 / 687 |

VIRION is a living database. If the version you download differs from the one used here, the
selection criteria in Stage 02 may admit a different set of taxa, and your numbers will not match
exactly. `Results/Metrics/stage02_selected_virus_taxa.csv` records every taxon evaluated and the
criteria it passed or failed, so differences can be traced rather than guessed at.
