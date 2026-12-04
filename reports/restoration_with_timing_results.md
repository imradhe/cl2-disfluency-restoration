# Restoration with timing inputs: results

4 December 2026. A small classifier is trained on frozen `bert-base-uncased` embeddings of the cleaned
transcript. BERT is not fine-tuned. For every gap the classifier sees the word before, the word after,
whether a new utterance starts there and, depending on the version, numbers taken from the word times.
The split and the scoring are those of [two_tasks_results.md](two_tasks_results.md). No audio is used.

## Test set

Percentages. Each row uses the insertion setting with the best typed word F1 on the development set.

| Inputs | Gap F1 | Exact gap F1 | Typed word F1 | WER |
|---|---:|---:|---:|---:|
| Frozen embeddings only | 42.69 | 6.49 | 14.87 | 29.93 |
| + durations of the neighbouring words | 48.52 | 11.09 | 17.92 | 24.13 |
| + durations and the time between the words | 73.74 | 20.02 | 30.29 | 15.44 |
| Fine-tuned BERT, text only (earlier run) | 49.14 | 9.81 | 16.39 | 19.53 |

Leaving the cleaned transcript as it is gives a word error rate of 14.89. With nothing tuned towards
inserting, the version with the time between words reaches 13.31.

## Checks without naming words

| Rule | Gap precision | Gap recall | Gap F1 |
|---|---:|---:|---:|
| Something was removed at every utterance start | 57.51 | 43.27 | 49.38 |
| Time between kept words above a threshold (0.2 s inside, 1 s at utterance starts) | 59.77 | 89.10 | 71.54 |

## Chance of a removal against the exact words

Test gaps where the classifier puts the chance that something was removed above one half.

| Inputs | Gaps | Mean chance | Something was removed | The named words are exactly right |
|---|---:|---:|---:|---:|
| Frozen embeddings only | 5,401 | 65.9 | 67.0 | 9.2 |
| + word durations | 5,421 | 65.6 | 66.9 | 9.8 |
| + durations and time between words | 10,330 | 74.3 | 74.7 | 19.4 |

## Habits within one speaker side

There are no speaker identities, so a "side" is one speaker in one conversation. The rank correlation
between the first and second half of a side is 0.71 for the share of *um* among *uh* and *um*, 0.65 for
hesitation fillers per word, 0.55 for repetitions, 0.51 for discourse-marker fillers and 0.11 for repairs
and false starts. After a side removed something in front of a word at an utterance start, in its other
utterances that begin with that word something is removed in 49.0% of cases (45.7% for other sides), and
exactly the same words in 6.1% (3.4%).

## Limits

* The word times come from the alignment of the **full** transcript. A removed word leaves its time
  behind between its neighbours, so the scores with the time between words are optimistic.
* Word durations are taken only from words that remain.
* One training run per version, one split, no significance test.
* Many labels are derived by rules, some of which read pauses or durations.

## Reproduce

```bash
.venv/bin/python scripts/run_frozen.py
.venv/bin/python scripts/run_analysis.py
```

Full tables are in `results/two_tasks_frozen/` and `results/analysis/`.

## The interrupted ten-fold run

`results/two_tasks_cv/` holds the folds that finished before the ten-fold fine-tuning was stopped: three
folds of tagging and two of restoration. They agree closely with the fixed split (BERT tagging binary F1
94.22, restoration typed word F1 16.00) and are not a complete cross-validation.
