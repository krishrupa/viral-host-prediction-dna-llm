# Superseded results

These files are outputs from **earlier runs** of the pipeline. They are kept so the development
history is visible rather than quietly deleted, but **none of them describe the final experiment**
and none should be cited.

If a number here disagrees with a number in the parent `Results/` tree, the parent is correct.

## Group 1 — earlier dataset version (11 virus taxa, 1,440 sequences)

The final pipeline uses 14 virus taxa and 4,578 sequences, split 3,204 / 687 / 687. An earlier
version selected 11 taxa and produced 1,440 sequences, split 1,008 / 216 / 216. These files are from
that version:

- `data_preparation_summary.txt` — 11 taxa, 3,634 records
- `data_preparation_filter_audit.csv`
- `dataset_split_summary.csv` — 1,008 / 216 / 216
- `embedding_generation_summary.csv`
- `selected_virus_taxa.csv` — the 11-taxon selection
- `mammalia_aves_candidates_20seq.csv`
- `full_finetune_test_confusion_matrix.csv` — 216 records
- `full_finetune_validation_confusion_matrix.csv` — 216 records
- `lora_classification_report.txt` — 216 records, accuracy 0.5602

That last file is the one most likely to mislead. It reports LoRA at 0.5602 accuracy with Mammalia
recall of 0.157. The final LoRA result is **0.7671 accuracy and 0.7681 balanced accuracy** on 687
genomes, in `Metrics/lora_summary.csv` and `Metrics/final_model_comparison.csv`.

- `lora_confusion_matrix.csv` — 216 records, from the same earlier run

## Group 2 — earlier pooling ablation, with attention

An earlier version of Stage 12 included a supervised attention-pooling arm. The final Stage 12 is a
strict deterministic ablation comparing mean against MAX only, with no trainable pooling parameters,
as recorded in `Ablation/pooling_ablation_metadata.json`
(`"supervised_attention_used": false`).

- `attention_training_history.csv`
- `attention_test_confusion_matrix.csv`
- `attention_validation_confusion_matrix.csv`
- `mean_test_confusion_matrix.csv`
- `max_test_confusion_matrix.csv`
- `mean_validation_confusion_matrix.csv`
- `max_validation_confusion_matrix.csv`
- `pooling_chunk_statistics.csv`

All six confusion matrices here cover 687 genomes but **do not** match the balanced accuracies in
`Ablation/pooling_ablation_metrics.csv`, confirming they come from the earlier run. The current
figures are mean 0.8089 and MAX 0.8074 on the test set.
