# Disfluency tagging and restoration: results

1 December 2026. Text only: no audio, phones or timings are given to any model. Restoration with timing
inputs was run later and is reported in [restoration_with_timing_results.md](restoration_with_timing_results.md).

## Setup

The data are the project's labelled Switchboard MS98 transcripts. Conversations 4010-4153 are the
test set (286 speaker sides), 4519-4936 the development set (346 sides) and the rest the training set
(4,244 sides). All numbers below come from the test set. Inputs are windows of at most 50 words that
keep whole utterances together where possible. Noise markers are removed, and cut-off words keep their
hyphen, as in a verbatim transcript. This is a single fixed split, not ten-fold cross-validation.

* **Tagging:** the full verbatim transcript is given and every word receives one of ten classes.
* **Restoration:** the three filler types, repetitions, repairs, false starts and partial words are
  deleted. The model predicts, in front of every remaining word, which words were removed and their
  types (at most three per gap). Utterances that consisted only of removed words leave no trace.

## Tagging

| Model | Accuracy | Binary precision | Binary recall | Binary F1 | Macro F1 | Exact span F1 |
|---|---:|---:|---:|---:|---:|---:|
| Hand-written lexical rules | 93.08 | 91.92 | 62.46 | 74.38 | 48.78 | 73.07 |
| Linear model, word and repetition features | 97.34 | 95.99 | 86.87 | 91.21 | 58.19 | 89.94 |
| BERT (`bert-base-uncased`, 2 epochs) | 98.17 | 95.72 | 93.21 | 94.45 | 72.56 | 92.76 |

| Class (F1) | Rules | Linear | BERT | Test tokens |
|---|---:|---:|---:|---:|
| Fluent | 96.17 | 98.48 | 99.00 | 113,295 |
| Hesitation filler | 99.96 | 99.93 | 99.95 | 4,683 |
| Backchannel filler | 67.49 | 99.29 | 98.96 | 2,714 |
| Discourse-marker filler | 60.00 | 93.57 | 98.29 | 5,901 |
| Repetition | 64.19 | 87.88 | 92.24 | 4,271 |
| Repair | 0.00 | 1.69 | 52.78 | 702 |
| False start | 0.00 | 1.09 | 62.77 | 353 |
| Partial word | 100.00 | 100.00 | 99.74 | 1,331 |
| Prolongation | 0.00 | 0.00 | 3.71 | 770 |
| Mispronunciation | 0.00 | 0.00 | 18.18 | 17 |

BERT's main gain over the linear model is on repairs and false starts, which depend on how a later
stretch of words relates to an earlier one.

## Restoration

| Model | Gap precision | Gap recall | Gap F1 | Exact gap F1 | Typed word P | Typed word R | Typed word F1 | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Insert nothing | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 14.89 |
| Frequency table | 55.89 | 43.46 | 48.89 | 6.00 | 15.15 | 6.62 | 9.21 | 16.63 |
| Linear model | 67.77 | 28.99 | 40.61 | 3.52 | 16.51 | 3.80 | 6.18 | 15.30 |
| BERT, tuned to insert more (3 epochs) | 43.93 | 55.74 | 49.14 | 9.81 | 17.68 | 15.28 | 16.39 | 19.53 |
| BERT, conservative (same model) | 76.27 | 6.85 | 12.57 | 2.05 | 33.79 | 1.73 | 3.29 | 14.78 |

* *Gap F1* asks only whether something was removed at a position. *Typed word F1* requires the right
  word with the right type. *Word error rate* compares the output with the verbatim transcript, so
  lower is better and 14.89 is the score of leaving the cleaned transcript as it is.
* The frequency and linear models have their threshold chosen for typed word F1 on the development
  set, as does the first BERT row. The conservative row is BERT's unadjusted output.

| Typed word F1 by class | Frequency | Linear | BERT (insert more) | Test tokens |
|---|---:|---:|---:|---:|
| Hesitation filler | 17.36 | 11.52 | 22.56 | 4,683 |
| Backchannel filler | 6.30 | 11.10 | 16.12 | 2,714 |
| Discourse-marker filler | 7.27 | 4.56 | 16.17 | 5,901 |
| Repetition | 4.12 | 0.78 | 13.67 | 4,271 |
| Repair | 0.00 | 0.00 | 0.00 | 702 |
| False start | 0.00 | 0.00 | 0.00 | 353 |
| Partial word | 0.00 | 0.00 | 0.74 | 1,331 |

BERT raises typed word F1 from 9.21 to 16.39 and exact gap F1 from 6.00 to 9.81. It is no better
than the frequency table at finding *where* something was removed (49.14 against 48.89); the gain is in
choosing *what* goes there. Its conservative setting is the only result that has a lower word error
rate than leaving the transcript alone, and only by 0.11 points. On the development set no setting of
the frequency or linear model did so. Repairs and false starts are never restored.

## What these results do and do not show

* Comparisons are valid **within each table**: same data, split and scoring.
* The tagging scores are **not comparable** with the contextual-classification results in the
  mid-submission report, where the word being classified was hidden.
* Repetition, repair, false-start, discourse-marker and prolongation labels are **derived by rules**
  that read the words, pauses or durations, and backchannel labels partly so. A high tagging score on
  these classes partly means the model has reproduced the rules. It is not evidence of agreement with
  human annotators.
* Partial words are marked by their hyphen in the input, so that class is easy by construction.
  Prolongation is defined by duration, which text does not contain.
* Restoration from text alone is limited, because a fluent transcript says little about where a
  speaker hesitated. Most restored words are still wrong.
* One training run per model and one split. No significance test has been run.

## Reproduce

```bash
.venv/bin/python scripts/run_tasks.py baselines
.venv/bin/python scripts/run_tasks.py tag-bert
.venv/bin/python scripts/run_tasks.py restore-bert
.venv/bin/python scripts/run_tasks.py table
```

Metrics for every model are in `results/two_tasks/`. The trained BERT models are in the Hugging Face
repository [`imradhe/cl2-disfluency-restoration-models`](https://huggingface.co/imradhe/cl2-disfluency-restoration-models),
where access is approved by hand.
