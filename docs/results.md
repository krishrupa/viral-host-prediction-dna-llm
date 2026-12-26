# Results

All figures below come from the files in `Results/`. Source files are named for each table.

---

## Dataset

Source: `Results/Metrics/sequence_processing_summary.txt`, `Results/Metrics/stage04_split_summary.txt`

| Property | Value |
|---|---|
| Clean sequence records | 4,578 |
| Unique accessions | 4,578 |
| Unique sequence hashes | 4,578 |
| Virus taxon identifiers | 14 |
| Host taxa | 406 |
| Aves records | 2,219 |
| Mammalia records | 2,359 |

| Split | Total | Aves | Mammalia |
|---|---|---|---|
| Train | 3,204 | 1,554 | 1,650 |
| Validation | 687 | 332 | 355 |
| Test | 687 | 333 | 354 |

Leakage checks: zero accession overlap, zero sequence-hash overlap
(`Results/Metrics/dataset_split_validation.txt`, all checks PASS).

---

## Held-out test performance

Source: `Results/Metrics/final_model_comparison.csv`, `Results/Metrics/final_evaluation_report.txt`

All six models on the same 687 genomes. Intervals are 95% bootstrap over 2,000 resamples of complete
test genomes.

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.8049 | **0.8049** | 0.8048 | 0.8049 | 0.8048 | **0.8873** |
| LoRA | 0.7671 | 0.7681 | 0.7686 | 0.7681 | 0.7671 | 0.8357 |
| Logistic Regression | 0.7176 | 0.7184 | 0.7186 | 0.7184 | 0.7176 | 0.7776 |
| Linear SVM | 0.7147 | 0.7151 | 0.7149 | 0.7151 | 0.7147 | 0.7684 |
| Full fine-tuning | 0.6783 | 0.6768 | 0.6788 | 0.6768 | 0.6767 | 0.7535 |
| Majority baseline | 0.5153 | 0.5000 | 0.2576 | 0.5000 | 0.3401 | — |

### Confidence intervals

| Model | Balanced accuracy 95% CI | ROC-AUC 95% CI |
|---|---|---|
| Random Forest | 0.7743–0.8335 | 0.8619–0.9108 |
| LoRA | 0.7361–0.7993 | 0.8054–0.8646 |
| Logistic Regression | 0.6837–0.7507 | 0.7412–0.8111 |
| Linear SVM | 0.6805–0.7493 | 0.7327–0.8023 |
| Full fine-tuning | 0.6399–0.7106 | 0.7160–0.7895 |

Note that the Random Forest and LoRA intervals overlap (0.7743–0.8335 against 0.7361–0.7993), so
the ranking between those two is less firmly established than the point estimates suggest.

### Validation performance

Source: `Results/Metrics/baseline_validation_metrics.csv`

| Model | Validation BA | Test BA |
|---|---|---|
| Random Forest | 0.8333 | 0.8049 |
| Logistic Regression | 0.7436 | 0.7184 |
| Linear SVM | 0.7248 | 0.7151 |
| Majority | 0.5000 | 0.5000 |

Every model scores lower on test than on validation, by 0.01 to 0.03. That is the normal cost of
having used validation for selection.

---

## Statistical comparison

Source: `Results/Metrics/mcnemar_pairwise.csv`

Exact two-sided McNemar tests on paired prediction correctness over the same 687 genomes.

| Comparison | p-value |
|---|---|
| Random Forest vs Full fine-tuning | 9.45e-12 |
| Random Forest vs Logistic Regression | 2.77e-06 |
| Random Forest vs Linear SVM | 1.05e-06 |
| Random Forest vs LoRA | **0.0157** |
| LoRA vs Full fine-tuning | 1.72e-06 |
| LoRA vs Logistic Regression | 0.00931 |
| LoRA vs Linear SVM | 0.00642 |
| Logistic Regression vs Linear SVM | 0.902 |
| Logistic Regression vs Full fine-tuning | 0.0691 |
| Linear SVM vs Full fine-tuning | 0.0854 |

Fifteen pairwise comparisons were performed and these are raw p-values with no multiple-comparison
correction. The Random Forest versus LoRA result at p = 0.0157 is the one sensitive to that choice:
under a Bonferroni correction across 15 tests the threshold would be 0.0033 and it would not clear
it. The comparisons against the clearly weaker models are unaffected.

Logistic regression and the linear SVM are statistically indistinguishable (p = 0.902), which is
unsurprising given they are both linear models on the same features.

---

## Fine-tuning detail

Source: `Results/Metrics/full_finetune_summary.csv`, `Results/Metrics/full_finetune_training_history.csv`

| Epoch | Train loss | Validation loss | Validation BA | Validation ROC-AUC |
|---|---|---|---|---|
| 1 | 0.6707 | 0.6213 | 0.6534 | 0.7439 |
| 2 | 0.6017 | 0.5903 | **0.7012** | 0.7843 |
| 3 | 0.5766 | 0.5872 | 0.6915 | 0.7893 |

Epoch 2 selected. Training loss kept falling while validation balanced accuracy turned over, the
expected signature of a 418M-parameter model starting to overfit 3,204 examples.

### LoRA configuration search

Source: `Results/Metrics/lora_rank_search_results.csv`, `Results/Metrics/lora_learning_rate_search_results.csv`

| Rank (at lr 5e-5) | Validation BA |
|---|---|
| 4 | 0.7784 |
| 8 | 0.7940 |
| 16 | 0.7916 |
| 32 | **0.8011** |

| Learning rate (at rank 32) | Validation BA |
|---|---|
| 1e-5 | 0.7183 |
| 2e-5 | 0.7623 |
| 5e-5 | **0.7954** |

Selected: rank 32, learning rate 5e-5. Rank has a modest effect (0.778 to 0.801 across an 8x range
of ranks); learning rate matters considerably more (0.718 to 0.795).

---

## Generalisation to unseen virus taxa

Source: `Results/Generalisation/stage10_v2_report.txt`

14 folds, each holding out one virus taxon entirely. Development data only; the Stage 09 test set is
excluded.

| Model | Virus-level mean BA | SD | 95% CI | Mean ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.5812 | 0.1269 | 0.5074–0.6427 | 0.6258 |
| Linear SVM | 0.5345 | 0.1353 | 0.4665–0.6011 | 0.5374 |
| Logistic Regression | 0.5290 | 0.1362 | 0.4595–0.5983 | 0.5411 |
| Majority baseline | 0.5000 | 0.0000 | 0.5000–0.5000 | — |

Only the Random Forest has a lower confidence bound above chance, and only barely (0.5074).

### Per-taxon breakdown, Random Forest

| Held-out taxon | Scientific name | Balanced accuracy |
|---|---|---|
| 1940570 | parvoviridae sp. | 0.7784 |
| 1987106 | protoparvovirus sp. | 0.7273 |
| 2955925 | galvornvirus isengard | 0.6667 |
| 3052468 | orthoflavivirus louisense | 0.6443 |
| 1955153 | picornavirales sp. | 0.6421 |
| 2585114 | astroviridae sp. | 0.6408 |
| 3048448 | orthoflavivirus nilense | 0.6041 |
| 2585031 | riboviria sp. | 0.5411 |
| 11082 | orthoflavivirus nilense | 0.5275 |
| 2955291 | alphainfluenzavirus influenzae | 0.5095 |
| 2844800 | gyrovirus galga1 | 0.5033 |
| 3426299 | alphavirus eastern | 0.4601 |
| 1916234 | caliciviridae sp. | 0.6239 |
| 12455 | borna disease virus | **0.2681** |

Borna disease virus at 0.2681 is well *below* chance, meaning the classifier is systematically
wrong on that taxon rather than merely uninformed — it has learned an association that inverts when
that taxon is held out.

### Host-class recall under the unseen-virus setting

Source: `Results/Generalisation/stage10_v2_host_recall.csv`

| Model | Aves recall | Mammalia recall |
|---|---|---|
| Random Forest | 0.3393 | 0.7312 |
| Linear SVM | 0.5058 | 0.5057 |
| Logistic Regression | 0.4841 | 0.5187 |
| Majority baseline | 0.0509 | 0.8823 |

The Random Forest's pooled behaviour drifts strongly toward predicting Mammalia. Pooled accuracy
alone would conceal this, which is why balanced accuracy and per-class recall are both reported.

---

## Pooling ablation

Source: `Results/Ablation/pooling_ablation_metrics.csv`, `Results/Ablation/pooling_ablation_mcnemar.csv`

| Pooling | Validation BA | Test BA | Test ROC-AUC |
|---|---|---|---|
| Mean | 0.8230 | 0.8089 | 0.8836 |
| MAX | **0.8277** | 0.8074 | 0.8883 |

MAX was selected on validation, as the protocol requires. On the test set the two are effectively
identical: MAX is 0.0015 lower on balanced accuracy and 0.0047 higher on ROC-AUC, and the exact
McNemar test gives **p = 1.0** over 47 discordant pairs (24 against 23).

The honest conclusion is that the choice between these two deterministic strategies does not matter
for this dataset. The pipeline uses MAX because validation selected it, not because it is better.
