# Viral Host-Class Prediction with a DNA Language Model

**Can a genomic language model pretrained on the human genome predict which host class a virus infects?**
A controlled comparison of frozen embeddings, full fine-tuning and LoRA, with leave-one-virus-out
generalisation testing.

MSc dissertation project, COMP702, University of Liverpool (2025/26).
Supervisor: Dr Maya Wardeh, School of Computer Science and Informatics.

---

## Headline result

| Evaluation | Best model | Balanced accuracy |
|---|---|---|
| Standard held-out test set (687 genomes) | Random Forest on frozen embeddings | **0.8049** (95% CI 0.7743–0.8335) |
| Leave-one-virus-taxon-out (14 held-out taxa) | Random Forest on frozen embeddings | **0.5812** ± 0.1269 (95% CI 0.5074–0.6427) |

The same model, the same features, two evaluation boundaries, and a 0.22 gap between them.

That gap is the point of this project. A conventional random split reports 0.80 because the same
virus taxa appear in training and testing, so the classifier can exploit taxon-specific sequence
patterns that correlate with host class. When an entire virus taxon is withheld from training, the
signal largely disappears. Both numbers are reported here; neither is presented alone.

---

## Key findings

- **Frozen representations beat fine-tuning.** A Random Forest on frozen 768-dimensional embeddings
  (0.8049 BA, 0.8873 ROC-AUC) outperformed both LoRA (0.7681) and full fine-tuning (0.6768).
- **Full fine-tuning was actively harmful here.** Updating all 418 million backbone parameters on
  3,204 training genomes produced the *worst* non-trivial result, 0.14 BA below the frozen baseline.
- **LoRA recovered most of that loss with 0.37% of the parameters.** Rank 32 with 1,574,402 trainable
  parameters reached 0.7681, significantly ahead of full fine-tuning (McNemar p = 1.7e-6).
- **Generalisation to unseen virus taxa is weak.** 0.5812 ± 0.1269 across 14 folds, with per-taxon
  balanced accuracy ranging from 0.27 to 0.78.
- **Pooling choice barely matters.** Mean and max genome-level pooling were statistically
  indistinguishable on the test set (McNemar p = 1.0), despite max winning on validation.

---

## Results

All six models evaluated on the same 687 held-out genomes. Confidence intervals are 95% bootstrap
over 2,000 resamples.

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC | BA 95% CI |
|---|---|---|---|---|---|
| Random Forest (frozen) | 0.8049 | **0.8049** | 0.8048 | **0.8873** | 0.7743–0.8335 |
| LoRA (rank 32) | 0.7671 | 0.7681 | 0.7671 | 0.8357 | 0.7361–0.7993 |
| Logistic Regression (frozen) | 0.7176 | 0.7184 | 0.7176 | 0.7776 | 0.6837–0.7507 |
| Linear SVM (frozen) | 0.7147 | 0.7151 | 0.7147 | 0.7684 | 0.6805–0.7493 |
| Full fine-tuning | 0.6783 | 0.6768 | 0.6767 | 0.7535 | 0.6399–0.7106 |
| Majority baseline | 0.5153 | 0.5000 | 0.3401 | — | — |

Leave-one-virus-taxon-out, using training and validation data only (the test set above is excluded):

| Model | Mean BA | SD | Mean ROC-AUC |
|---|---|---|---|
| Random Forest | 0.5812 | 0.1269 | 0.6258 |
| Linear SVM | 0.5345 | 0.1353 | 0.5374 |
| Logistic Regression | 0.5290 | 0.1362 | 0.5411 |
| Majority baseline | 0.5000 | 0.0000 | — |

Full tables, per-taxon breakdowns and statistical tests are in [`docs/results.md`](docs/results.md).

---

## Why the generalisation gap exists

In the raw VIRION data, roughly 97.5% of virus taxa with usable host information appear with only
one host class. A classifier can therefore score well by recognising the virus rather than learning
anything transferable about host association.

The standard split stratifies by `VirusNCBITaxID` x `HostClass`, which deliberately keeps every taxon
represented across train, validation and test. That is the right design for the question *"how well
does this work on new genomes from viruses we already know?"* — but it cannot answer *"how well does
this work on a virus we have never seen?"*

Stage 10 answers the second question by holding out each of the 14 virus taxa in turn. Performance
drops to near chance for several taxa. This is reported as a finding, not hidden as a limitation.

---

## Method

```
VIRION associations (883,890 rows)
        |
        v  taxonomy resolution, biological filtering, accession expansion
Candidate virus taxa (14 selected from 8,229 evaluated)
        |
        v  NCBI/GenBank retrieval, quality control, exact-duplicate removal
Clean dataset (4,578 genomes, 2,219 Aves / 2,359 Mammalia, 406 host taxa)
        |
        v  70/15/15 stratified split + accession and sequence-hash leakage checks
Train 3,204  |  Validation 687  |  Test 687
        |
        v  tokenise without truncation -> 510-token chunks
        v  masked mean within chunk -> element-wise MAX across chunks
768-dimensional genome embedding
        |
        +--> frozen + classical classifiers (Stage 06)
        +--> full backbone fine-tuning (Stage 07)
        +--> LoRA adaptation (Stage 08)
        |
        v
Common held-out evaluation, bootstrap CIs, McNemar tests (Stage 09)
Leave-one-virus-out generalisation (Stage 10)
Pooling ablation (Stage 12)
```

**Backbone:** [`RaphaelMourad/Mistral-DNA-v1-422M-hg38`](https://huggingface.co/RaphaelMourad/Mistral-DNA-v1-422M-hg38)
— a 422M-parameter model derived from Mixtral-8x7B-v0.1, pretrained on 10kb sequences from the hg38
human genome assembly. Hidden size 768, maximum position length 512.

**Leakage control:** zero accession overlap and zero sequence-hash overlap across partitions, checked
independently at Stage 04 and again at Stage 08. Sequences with identical hashes but conflicting host
labels were removed rather than assigned a label.

**Hardware:** NVIDIA L4 GPU, bfloat16, on the University of Liverpool Barkla HPC cluster.

---

## Repository structure

```
.
├── Scripts/                 Pipeline stages 01-13, numbered in execution order
│   ├── run_pipeline.py      Runs stages 01-10 in sequence, stops on first failure
│   ├── 01_audit_virion.py
│   ├── 02_data_preparation.py
│   ├── 03_sequence_processing.py
│   ├── 04_dataset_split.py
│   ├── 05_generate_embeddings.py
│   ├── 06_baseline_models.py
│   ├── 07_full_finetune.py
│   ├── 08_lora_finetune.py
│   ├── 09_evaluate.py
│   ├── 10_taxonomy_generalisation.py
│   ├── 10_taxonomy_generalisation_v2_analysis.py
│   ├── 11_new_sequence_prediction.py
│   ├── 12_pooling_ablation.py
│   └── 13_generate_figures.py
│
├── Data/                    Empty. See Data/README.md for how to obtain the inputs.
│
├── Results/
│   ├── Metrics/             Summaries, model comparisons, bootstrap CIs, McNemar tests
│   ├── Confusion_Matrices/  Per-model confusion matrices (CSV and PNG)
│   ├── ROC/                 ROC curve data and figure
│   ├── Generalisation/      Leave-one-virus-out outputs
│   ├── Ablation/            Pooling ablation outputs
│   ├── Figures/             Regenerated by Scripts/13_generate_figures.py
│   └── Superseded/          Outputs from an earlier dataset version, kept for transparency
│
└── docs/
    ├── methodology.md       Stage-by-stage detail
    ├── results.md           Full results tables
    └── limitations.md       What this work does and does not show
```

---

## Installation

```bash
git clone https://github.com/krishrupa/viral-host-prediction-dna-llm.git
cd viral-host-prediction-dna-llm
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.12 was used for the original runs.

---

## Reproducing the work

Be realistic about what is reproducible. The stages differ considerably in what they need.

| Stage | Runs without a GPU? | Needs network? | Notes |
|---|---|---|---|
| 13 — figures | Yes, seconds | No | Reads only CSVs already in `Results/` |
| 09, 10, 10_v2 — evaluation | Yes, seconds | No | Read stored predictions; no training |
| 01-04 — data preparation | Yes | Yes (NCBI) | Requires VIRION download; Stage 03 fetches 5,237 accessions |
| 05, 06, 12 — embeddings, baselines, ablation | Slow on CPU | Yes (HuggingFace) | Downloads the 422M backbone |
| 07, 08 — fine-tuning | No | Yes | Needs a GPU; roughly 12 minutes on an L4 for Stage 07 |

**To reproduce the figures with no setup beyond `pip install`:**

```bash
python Scripts/13_generate_figures.py
```

**To re-run the statistical evaluation from stored predictions:**

```bash
python Scripts/09_evaluate.py
python Scripts/10_taxonomy_generalisation_v2_analysis.py
```

**To run the full pipeline from raw data**, obtain the inputs as described in
[`Data/README.md`](Data/README.md), then:

```bash
export NCBI_EMAIL="your_email@example.com"
export NCBI_API_KEY="your_ncbi_api_key"    # optional, raises the NCBI rate limit
python Scripts/run_pipeline.py
```

---

## Data sources

No data is committed to this repository. All inputs are publicly available:

- **VIRION** — vertebrate-virus association atlas, from the
  [viralemergence](https://github.com/viralemergence/virion) project (Carlson et al., 2022)
- **NCBI / GenBank** — nucleotide sequences retrieved by accession via Entrez
- **NCBI Taxonomy** — host and virus taxonomy resolution

See [`Data/README.md`](Data/README.md) for file names, expected locations and retrieval instructions.

---

## Limitations

The short version; the full version is in [`docs/limitations.md`](docs/limitations.md).

- The task is binary host **class** prediction (Aves vs Mammalia), not host species.
- 14 virus taxa is a small population. Results apply to that selection, not to viruses generally.
- Generalisation to unseen virus taxa is weak and varies enormously between taxa.
- One dataset, one split, one seed for the official comparison.
- The fine-tuning configurations were not searched exhaustively.
- Stage 11 inference was smoke-tested on a sequence from the project's own cache, so it demonstrates
  that the pipeline runs, not that it predicts well on genuinely novel input.
- McNemar p-values are reported raw, without multiple-comparison correction across the 15 pairs.

---

## Background: the Vir2vec substitution

This project was originally designed around **Vir2vec** (Rancati et al., 2025), a viral genomic
language model built by continual pretraining of Mistral-DNA on a pan-viral corpus. The Vir2vec
weights were not available for use during implementation.

Rather than substitute a different checkpoint while continuing to describe the work as Vir2vec
fine-tuning, the implementation explicitly uses the publicly available Mistral-DNA checkpoint, and
the claims are limited accordingly. **No result here measures the performance of Vir2vec.**

This changed the question in an interesting way. Mistral-DNA is pretrained on the *human* genome, so
this became a cross-domain transfer study: whether genomic representation learned on one organism
transfers to viral sequences. The weak leave-one-virus-out result is consistent with a backbone that
never saw viral sequence during pretraining, and is an empirical data point for the
domain-adaptive-pretraining argument of Gururangan et al. (2020).

---

## References

- Carlson, C.J. et al. (2022) The Global Virome in One Network (VIRION). *mBio* 13(2).
- Hu, E.J. et al. (2021) LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
- Rancati, S. et al. (2025) Vir2vec: a genome-wide viral embedding. *bioRxiv*.
- Mourad, R. (2026) Mistral-DNA-v1-422M-hg38. Hugging Face model repository.
- Breiman, L. (2001) Random forests. *Machine Learning* 45(1), 5–32.
- Brodersen, K.H. et al. (2010) The balanced accuracy and its posterior distribution. *ICPR 2010*.
- McNemar, Q. (1947) Note on the sampling error of the difference between correlated proportions.
  *Psychometrika* 12(2), 153–157.

---

## Acknowledgements

Supervised by Dr Maya Wardeh, University of Liverpool. Computation on the Barkla HPC cluster,
provided by the University of Liverpool.

## Licence

Code released under the MIT Licence — see [LICENSE](LICENSE). The underlying data is subject to the
terms of VIRION and NCBI respectively; this repository redistributes neither.
