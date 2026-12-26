# Methodology

Stage-by-stage detail of the pipeline. Each stage is a separate script writing machine-readable
outputs consumed by the next, so intermediate artefacts can be inspected independently and a
failure can be isolated to one stage.

---

## Stage 01 — VIRION audit

`Scripts/01_audit_virion.py`

Audits the raw VIRION tables for host-class coverage before any selection is made. Establishes that
Mammalia and Aves are the only two classes with enough support for a controlled comparison:

| Host class | Association rows | Unique accessions | Unique host taxa |
|---|---|---|---|
| Mammalia | 803,384 | 770,528 | 2,035 |
| Aves | 69,486 | 65,462 | 1,389 |
| Actinopteri | 8,190 | 7,560 | 803 |
| Lepidosauria | 853 | 760 | 238 |
| Amphibia | 615 | 514 | 164 |
| Chondrichthyes | 86 | 83 | 26 |
| Hyperoartia | 12 | 11 | 4 |
| Myxini | 8 | 8 | 2 |

The smaller classes are excluded from the modelling task rather than forced into it, which would
have produced an unstable comparison dominated by tiny samples.

---

## Stage 02 — Data preparation

`Scripts/02_data_preparation.py`

**Taxonomy resolution.** `HostTaxHashID` in the VIRION association table and `HostTaxID` in
`taxonomy_host.csv` belong to different identifier systems. A direct join is superficially plausible
and biologically wrong. The bridge routes `HostTaxHashID` to `tax_table.TaxHashID`, then the
corresponding `NCBITaxID` to `taxonomy_host.HostTaxID`, and takes the host class from the resolved
record. After normalisation the host taxonomy contained 4,746 unique `HostTaxID` values with no
remaining conflicts.

**Accession expansion.** A single association row may reference many accessions. Expansion produced
13,753,947 accession references from 468,919 multi-accession rows, with one row referencing 11,172
accessions. Treating association rows as genomes would badly misrepresent the sequence population.

**Virus-taxon selection.** The unit is the NCBI virus taxon identifier, not the species, because
some source labels are broad or rank-inconsistent (entries containing `sp.`, or higher-rank names).
Source labels are preserved rather than silently promoted to a more specific rank.

| Criterion | Rule |
|---|---|
| Host classes | Aves and Mammalia |
| Minimum unique accessions per class | 20 |
| Minimum host taxa per class | 3 |
| Minimum class balance ratio | 0.30 |
| Maximum sequences per virus taxon x host class | 500 |

14 taxa selected from 8,229 evaluated. The per-group cap reduced 1,520,183 sequence references to
5,237 unique NCBI identifiers.

---

## Stage 03 — Sequence retrieval and quality control

`Scripts/03_sequence_processing.py`

Retrieves nucleotide sequences from NCBI through Entrez with conservative batch sizes, retries,
exponential backoff, recursive splitting of failed batches and per-accession fallback. Successful
sequences are written immediately, and a cumulative FASTA cache prevents re-downloading. All 5,237
requested accessions were retrieved, with zero unresolved.

Accession versions are normalised by stripping a terminal suffix such as `.1`, because the
association tables and the cache can represent the same biological accession differently. The
normalised identifier is used for integrity checking only; the nucleotide sequence is never altered.

**Quality control rules**

| Rule | Value |
|---|---|
| Minimum length | 100 nt |
| Maximum length | 1,000,000 nt |
| Maximum ambiguous fraction | 0.02 |
| Allowed bases | A, C, G, T, N and IUPAC ambiguity codes |

5,157 of 5,237 records passed. Exact duplicate detection by sequence hash found 217 duplicate groups
covering 664 records, of which 132 groups carried **conflicting** host labels; those were excluded
rather than assigned a label. A further 143 exact duplicates were then removed, leaving 4,578
records with unique accessions and unique sequence hashes.

---

## Stage 04 — Splitting and leakage prevention

`Scripts/04_dataset_split.py`

70/15/15 split stratified by `VirusNCBITaxID` x `HostClass`, seed 42.

| Split | Total | Aves | Mammalia |
|---|---|---|---|
| Train | 3,204 | 1,554 | 1,650 |
| Validation | 687 | 332 | 355 |
| Test | 687 | 333 | 354 |

Plain class stratification would preserve the overall Aves/Mammalia ratio but could concentrate a
virus taxon in one partition. Stratifying on the taxon-class combination avoids that.

**Leakage checks.** Zero accession overlap and zero sequence-hash overlap across all three
partitions. The hash check is stronger than accession uniqueness alone, because two different
accessions can hold identical nucleotide sequences. Stage 08 repeats both checks independently and
Stage 09 verifies that all models were evaluated on the same test population.

This split deliberately keeps each taxon represented across all three partitions. That makes it the
right design for estimating performance on new genomes from known viruses, and the wrong design for
claiming generalisation to novel viruses — which is why Stage 10 exists.

---

## Stage 05 — Frozen embedding generation

`Scripts/05_generate_embeddings.py`

Backbone: `RaphaelMourad/Mistral-DNA-v1-422M-hg38`, hidden size 768, maximum position length 512.
The backbone is completely frozen at this stage.

```
Complete genome
    -> tokenise without truncation
    -> split into 510-token chunks
    -> frozen backbone
    -> masked mean pooling within each chunk (padding excluded via attention mask)
    -> element-wise MAX pooling across chunks
    -> 768-dimensional genome embedding
```

Truncating to the first 512 tokens would make the representation depend only on the start of the
genome. Chunking lets the whole genome contribute. MAX pooling was selected by the Stage 12
ablation, on validation data only.

Chunking statistics: training genomes have a median of 405 tokens and a maximum of 2,949, with a
median of one chunk and a maximum of six.

---

## Stage 06 — Frozen baselines

`Scripts/06_baseline_models.py`

Four classifiers on the frozen embeddings: a majority-class baseline, logistic regression, a linear
SVM and a Random Forest (500 trees, `max_features="sqrt"`, balanced class weights). Train fits,
validation selects, test is touched only at Stage 09. Primary selection metric is validation
balanced accuracy, with macro F1 and ROC-AUC as tie-breakers.

Classical classifiers test the information content of the representation directly. A strong score
from a frozen backbone and a conventional classifier shows the pretrained feature space already
carries discriminative signal, rather than the classifier having learned a representation itself.

---

## Stage 07 — Full fine-tuning

`Scripts/07_full_finetune.py`

A binary classification head on the backbone, with every parameter updated: 418,445,570 trainable.
Three epochs, learning rate 2e-5, weight decay 0.01, gradient accumulation over four genomes,
bfloat16 on an NVIDIA L4.

The best validation balanced accuracy occurred at epoch 2 (0.7012); checkpoint selection uses that
rather than defaulting to the last epoch. Validation balanced accuracy fell at epoch 3 even as
validation loss dropped slightly.

418 million trainable parameters against 3,204 labelled genomes is a severe ratio, and the result
reflects it.

---

## Stage 08 — LoRA fine-tuning

`Scripts/08_lora_finetune.py`

LoRA adapters on the query, key, value and output projections. The backbone stays frozen; only the
low-rank updates train.

| Setting | Value |
|---|---|
| Ranks searched | 4, 8, 16, 32 |
| Learning rates searched | 1e-5, 2e-5, 5e-5 |
| Selected | rank 32, learning rate 5e-5 |
| LoRA alpha | 64 |
| LoRA dropout | 0.05 |
| Trainable parameters | 1,574,402 of 420,018,434 (0.375%) |
| Loss | class-weighted cross-entropy |
| Precision | bfloat16 backbone, FP32 classifier and loss |

Early stopping is governed by validation performance, and the test set is evaluated only after the
configuration is fixed. The stage repeats the accession and sequence-hash leakage checks.

---

## Stage 09 — Evaluation

`Scripts/09_evaluate.py`

No training. Reads stored test predictions from all six models, harmonises label encodings to the
biological `aves`/`mammalia` classes, and compares them on the same 687 genomes.

- **Bootstrap confidence intervals**: 2,000 resamples of complete test genomes, 95% percentile
  intervals
- **McNemar tests**: exact two-sided, on paired prediction correctness, appropriate because every
  model predicts the same observations

---

## Stage 10 — Leave-one-virus-taxon-out generalisation

`Scripts/10_taxonomy_generalisation.py` and `10_taxonomy_generalisation_v2_analysis.py`

Combines training and validation into a development set of 3,891 genomes and holds out each of the
14 virus taxa in turn. The Stage 09 test set is excluded entirely. The `_v2_analysis` script
retrains nothing; it reads the stored fold predictions and produces pooled metrics, per-virus
metrics, virus-level means with bootstrap intervals, host-class recall and figures.

The primary summary is the **virus-level mean**, not the pooled sequence-weighted score, because the
scientific question concerns consistency across distinct unseen taxa rather than performance
dominated by the largest fold.

---

## Stage 11 — New-sequence inference

`Scripts/11_new_sequence_prediction.py`

Accepts a FASTA sequence and applies the Stage 03 normalisation and quality control, the same
tokenisation and 510-token chunking, the same masked-mean and MAX pooling, then a classifier
reconstructed from the Stage 06 training embeddings only. The input sequence is never used for
training.

The smoke test used a sequence already in the project cache and returned roughly equal class
probabilities. That demonstrates the pipeline executes; it is not evidence of accuracy on novel
input.

---

## Stage 12 — Pooling ablation

`Scripts/12_pooling_ablation.py`

A strict controlled comparison of deterministic mean against element-wise MAX genome pooling.
Everything else is held fixed: the same splits, the same clean FASTA, the same frozen backbone, the
same tokeniser and chunking, the same masked-mean within chunks, the same Random Forest and
hyperparameters, the same seed. No supervised attention, no trainable pooling parameters.

Validation selects the strategy; the test set is evaluated only afterwards.

---

## Stage 13 — Figure regeneration

`Scripts/13_generate_figures.py`

Rebuilds all twelve figures from the CSVs in `Results/`. Loads no model, downloads nothing and
recomputes no result, so the numbers in the figures are by construction the numbers in the result
files. Runs in seconds on a CPU.
