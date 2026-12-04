# BERT fine-tuning on transcript context: final results

Full corpus, 3,085,832 words, ten folds that hold out whole conversations. `bert-base-uncased` with a
64-unit head is fine-tuned for two epochs per fold. The input is the two fluent words on each side of
a position; **the word being classified is hidden** and the position is known. All twenty fits (ten folds,
two tasks) are complete. Percentages are fold means; ± is the sample standard deviation across folds.
The baseline is the hashed-word logistic regression on the same folds.

## Binary task: disfluent or fluent

| Model | Balanced-test accuracy | Disfluent precision | Disfluent recall | Disfluent F1 |
|---|---:|---:|---:|---:|
| Hashed logistic | 76.27 ± 0.18 | 39.34 | 71.59 | 50.78 ± 0.30 |
| Fine-tuned BERT | 79.31 ± 0.23 | 42.37 | 76.65 | 54.56 ± 0.51 |

## Ten-class task

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Hashed logistic | 82.64 ± 0.16 | 24.86 ± 0.15 |
| Fine-tuned BERT | 53.10 ± 4.78 | 21.73 ± 0.69 |

| Class | Words | BERT precision | BERT recall | BERT F1 | Hashed F1 |
|---|---:|---:|---:|---:|---:|
| Fluent | 2,631,755 | 97.58 | 54.72 | 69.95 | 91.86 |
| Hesitation filler | 94,533 | 11.70 | 23.28 | 15.20 | 14.26 |
| Backchannel filler | 68,152 | 54.89 | 92.47 | 68.87 | 73.02 |
| Discourse-marker filler | 133,671 | 20.15 | 49.82 | 28.37 | 33.70 |
| Repetition | 86,403 | 12.45 | 38.21 | 18.66 | 18.33 |
| Repair | 17,310 | 2.73 | 16.23 | 4.62 | 4.86 |
| False start | 9,119 | 1.82 | 14.30 | 3.18 | 4.15 |
| Partial word | 28,564 | 3.48 | 18.22 | 5.72 | 6.80 |
| Prolongation | 16,017 | 1.43 | 30.15 | 2.71 | 1.52 |
| Mispronunciation | 308 | 0.00 | 0.00 | 0.00 | 0.09 |

## What the results show

Fine-tuning raises binary balanced-test accuracy from 76.27 to 79.31 and disfluent F1 from 50.78 to 54.56.
It does not improve the ten-class task: macro F1 is 21.73 against 24.86, mainly because the class-weighted
model labels many fluent words as disfluent. These numbers are not comparable with the tagging results in
[two_tasks_results.md](two_tasks_results.md), where the whole verbatim transcript is visible.

## Saved models

The training run kept the encoder and head of the last fold (fold 9) for each task. On that fold's
held-out conversations the binary model scores 79.28 balanced-test accuracy and the ten-class model
21.48 macro F1. Each model is about 438 MB, above GitHub's 100 MB file limit, so
weights are not stored in this repository.

Fold reports, confusion matrices and tables: `results/classification/bert_colab/`.
