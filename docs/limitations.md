# Limitations

What this work does and does not show. The short version is in the main README; this is the
complete account.

---

## What the headline number does not mean

The 0.8049 balanced accuracy on the held-out test set answers one question: *given a new genome
from a virus taxon the classifier has already seen, how well can it predict host class?*

It does not answer: *given a genome from a virus the classifier has never seen, how well can it
predict host class?* The leave-one-virus-taxon-out experiment answers that, and the answer is
0.5812 ± 0.1269 — much closer to chance.

Both numbers are correct. They measure different things, and the difference between them is the
most informative result in the project. Neither should be quoted without the other.

---

## Dataset limitations

**Binary host class, not species.** The task is Aves against Mammalia. It is not host-species
prediction, and nothing here supports a claim that a host species can be identified from sequence.
The raw data contains 1,554+ unique host species against far too few viruses to support that.

**Fourteen virus taxa.** The final dataset covers 14 taxon identifiers out of 8,229 evaluated.
Results apply to that selected population, not to viruses in general. The reduction is a
consequence of applying support criteria, sequence availability, quality control, duplicate
handling and group-size caps — not an implementation failure — but it does bound the claims.

**Taxon labels are uneven in rank.** Several selected labels are broad or rank-inconsistent
(`riboviria sp.`, `picornavirales sp.`, `astroviridae sp.`). The project consistently says "virus
taxon" rather than "virus species" for this reason. Two separate taxon identifiers, 11082 and
3048448, both carry the name `orthoflavivirus nilense`.

**Host labels are database-derived.** Virus-host associations in VIRION reflect what has been
observed and recorded, not what is biologically possible. Absence of an association is not evidence
of absence of infection, and sampling effort varies enormously between host taxa.

**Severe taxonomic structure.** Around 97.5% of virus taxa with usable class information appear
with only one host class. This is the root cause of the generalisation gap.

---

## Methodological limitations

**One dataset, one split, one seed.** The official comparison uses a single 70/15/15 split at seed
42. No repeated splits or cross-validation at the top level, so the reported intervals capture
test-set resampling uncertainty but not split-to-split variability.

**Fine-tuning was not exhaustively searched.** Full fine-tuning used one configuration: 3 epochs,
learning rate 2e-5, weight decay 0.01. No learning-rate schedule comparison, no layer freezing, no
regularisation sweep. The finding that full fine-tuning underperforms the frozen baseline is
specific to that configuration, and should not be read as evidence that fine-tuning cannot work
here. LoRA was searched over 4 ranks and 3 learning rates, which is better but still modest.

**Relatedness below the exact-sequence level.** Accession and sequence-hash leakage checks catch
identical sequences. They do not catch near-identical ones. Closely related viral genomes can share
substantial sequence while having different accessions and different hashes, so some information
leakage across partitions is likely to remain in the standard split.

**Leave-one-virus-out uses frozen embeddings only.** Stage 10 evaluates the classical classifiers
on stored frozen embeddings. It does not retrain a fine-tuned or LoRA-adapted model for each of the
14 folds, which would have been the stricter comparison. The generalisation finding therefore
describes the frozen representation, and the fine-tuned variants are untested under that boundary.

**Fourteen folds is few.** The bootstrap intervals on the virus-level means resample 14 values.
They should be read as indicative rather than precise.

**Raw p-values.** Fifteen pairwise McNemar comparisons are reported without multiple-comparison
correction. The Random Forest versus LoRA comparison (p = 0.0157) would not survive a Bonferroni
correction; the others would.

---

## Backbone limitations

**The backbone is not a viral model.** `Mistral-DNA-v1-422M-hg38` was pretrained on the human
genome. The project originally planned to use Vir2vec, a model continually pretrained on viral
genomes, but those weights were not available. No result here measures Vir2vec's performance, and
the comparison between a viral-pretrained and a human-pretrained backbone — the obvious follow-up —
has not been made.

**Context length forces chunking.** The model's 512-position limit means genomes are processed as
multiple 510-token chunks and aggregated. The aggregation discards cross-chunk structure: max
pooling keeps the strongest activation per dimension and loses any information about where in the
genome it occurred, or about relationships between regions.

**No calibration assessment.** Predicted probabilities are used for ROC-AUC but their calibration
was never evaluated. The probabilities should not be interpreted as reliable confidence estimates.

---

## Inference limitations

Stage 11 was smoke-tested on a sequence drawn from the project's own cache, which returned
approximately equal class probabilities. That shows the pipeline executes end to end. It is not an
accuracy result on novel input, and no external validation set was used.

There is a real distinction between a *valid computational prediction* — the pipeline ran and
produced a number — and a *validated biological prediction*, which would require evaluation on an
independently curated dataset from a different source or time period.

---

## What would strengthen this work

- External validation on a dataset curated independently, ideally from a different time period
- Stricter taxonomic holdouts at genus or family level, to quantify how performance decays with
  evolutionary distance
- Repeating the leave-one-virus-out analysis for the fine-tuned and LoRA models, not only frozen
  embeddings
- A systematic fine-tuning study with schedules, layer freezing and regularisation, with the test
  boundary held fixed
- Calibration and out-of-distribution detection for the inference pathway
- Repeated splits and seeds, to separate split variability from model differences
- Where permitted, the same experiment with Vir2vec weights, to compare a viral-pretrained backbone
  against the human-pretrained one used here

---

## Responsible use

This system predicts one thing: whether a viral genome is associated with Aves or Mammalia. It does
not predict pathogenicity, transmissibility, virulence, zoonotic potential or the capacity to infect
any particular individual. It does not generate, modify or optimise viral sequences.

Predictions are statistical model outputs, not biological confirmation, and the leave-one-virus-out
result shows directly that they should not be trusted for virus taxa unlike those in the training
data. Any application would require laboratory confirmation and expert biological assessment.
