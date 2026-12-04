# Cross-validation summary

Percentages, mean ± sample standard deviation over the completed folds.

### Tagging

| Model | Folds | binary F1 | macro F1 | exact span F1 | accuracy |
|---|---:|---:|---:|---:|---:|
| rules | 3 | 73.53 ± 0.54 | 48.43 ± 0.25 | 71.16 ± 0.17 | 93.24 ± 0.14 |
| linear | 3 | 91.10 ± 0.17 | 58.14 ± 0.09 | 90.13 ± 0.21 | 97.46 ± 0.06 |
| bert | 3 | 94.22 ± 0.28 | 72.32 ± 0.69 | 92.73 ± 0.19 | 98.20 ± 0.09 |

| Class (F1) | rules | linear | bert |
|---|---:|---:|---:|
| O | 96.33 | 98.56 | 99.03 |
| FILLER_HESITATION | 99.94 | 99.92 | 99.94 |
| FILLER_BACKCHANNEL | 64.56 | 99.48 | 99.02 |
| FILLER_DM | 59.49 | 94.05 | 98.50 |
| REPETITION | 63.98 | 87.80 | 91.05 |
| REPAIR | 0.00 | 1.03 | 50.65 |
| FALSE_START | 0.00 | 0.41 | 63.98 |
| PARTIAL_WORD | 99.99 | 99.99 | 99.67 |
| PROLONGATION | 0.00 | 0.12 | 1.98 |
| MISPRONUNCIATION | 0.00 | 0.00 | 19.39 |

### Restoration

| Model | Folds | gap F1 | exact gap F1 | typed word F1 | word error rate |
|---|---:|---:|---:|---:|---:|
| nothing | 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 14.12 ± 0.13 |
| frequency | 3 | 48.23 ± 0.26 | 5.26 ± 0.07 | 7.99 ± 0.18 | 16.13 ± 0.10 |
| linear | 3 | 40.88 ± 0.54 | 3.39 ± 0.04 | 5.92 ± 0.10 | 14.59 ± 0.11 |
| bert | 2 | 49.23 ± 0.51 | 9.45 ± 0.20 | 16.00 ± 0.23 | 18.49 ± 0.17 |
| bert, conservative | 2 | 13.14 ± 0.84 | 2.60 ± 0.33 | 3.55 ± 0.17 | 13.99 ± 0.17 |

| Class (typed word F1) | frequency | linear | bert |
|---|---:|---:|---:|
| FILLER_HESITATION | 14.14 | 10.73 | 21.18 |
| FILLER_BACKCHANNEL | 6.31 | 10.68 | 16.59 |
| FILLER_DM | 6.37 | 4.30 | 16.72 |
| REPETITION | 4.97 | 0.69 | 13.06 |
| REPAIR | 0.26 | 0.04 | 0.00 |
| FALSE_START | 0.00 | 0.00 | 0.00 |
| PARTIAL_WORD | 0.02 | 0.00 | 0.28 |
