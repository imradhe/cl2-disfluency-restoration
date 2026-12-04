# Restoration with a classifier on frozen BERT embeddings

Fixed split, test conversations, percentages, one training run each. The insertion setting of
every row has the best typed word F1 on the development set among the values tried.

| Model | Gap P | Gap R | Gap F1 | Exact gap F1 | Typed P | Typed R | Typed F1 | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frequency table (no BERT) | 55.89 | 43.46 | 48.89 | 6.00 | 15.15 | 6.62 | 9.21 | 16.63 |
| Fine-tuned BERT, text only (earlier run) | 43.93 | 55.74 | 49.14 | 9.81 | 17.68 | 15.28 | 16.39 | 19.53 |
| BERT embeddings + classifier | 30.68 | 70.12 | 42.69 | 6.49 | 11.58 | 20.78 | 14.87 | 29.93 |
| BERT embeddings + word durations | 36.69 | 71.62 | 48.52 | 11.09 | 15.50 | 21.22 | 17.92 | 24.13 |
| BERT embeddings + durations and pauses | 65.50 | 84.35 | 73.74 | 20.02 | 30.92 | 29.68 | 30.29 | 15.44 |

Word error rate with nothing inserted: 14.89.

## Unadjusted output (nothing tuned towards inserting)

| Model | Gap P | Gap R | Gap F1 | Exact gap F1 | Typed P | Typed R | Typed F1 | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuned BERT, text only (earlier run) | 76.27 | 6.85 | 12.57 | 2.05 | 33.79 | 1.73 | 3.29 | 14.78 |
| BERT embeddings + classifier | 77.82 | 1.93 | 3.76 | 0.74 | 42.34 | 0.58 | 1.15 | 14.84 |
| BERT embeddings + word durations | 66.15 | 3.58 | 6.80 | 1.98 | 38.87 | 1.17 | 2.28 | 14.85 |
| BERT embeddings + durations and pauses | 81.30 | 44.68 | 57.67 | 16.69 | 45.18 | 15.46 | 23.04 | 13.31 |

## Typed word F1 by class (tuned)

| Class | Frequency table (no BERT) | Fine-tuned BERT, text only (earlier run) | BERT embeddings + classifier | BERT embeddings + word durations | BERT embeddings + durations and pauses |
|---|---:|---:|---:|---:|---:|
| FILLER_HESITATION | 17.36 | 22.56 | 18.50 | 25.90 | 34.67 |
| FILLER_BACKCHANNEL | 6.30 | 16.12 | 15.82 | 16.50 | 28.21 |
| FILLER_DM | 7.27 | 16.17 | 14.05 | 14.75 | 21.80 |
| REPETITION | 4.12 | 13.67 | 12.28 | 17.16 | 41.90 |
| REPAIR | 0.00 | 0.00 | 0.00 | 1.66 | 8.78 |
| FALSE_START | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| PARTIAL_WORD | 0.00 | 0.74 | 2.01 | 1.43 | 1.58 |

Word durations describe only words that remain in the cleaned transcript. The pause inputs
include the time between those words, taken from the alignment of the full transcript, so a
removed word leaves a footprint in them and those scores are optimistic.
