# Psycholinguistic Feature Results

## Psycholinguistic feature results

**Completed full-corpus comparison:** all 3,085,832 lexical candidates; the same ten conversation-held-out folds. The additional run contains **400 fitted fold configurations** across three estimators, feature ablations, and four prediction tasks. There is no sample cap. All performance scores below are percentages; `±` is the sample standard deviation across ten folds.

### 1 Features and relation to the paper

- **Lexical surprisal:** negative natural log of add-0.1 trigram probability, with vocabulary and counts fitted only on fluent transcripts from the training conversations. The preceding/following fluent words supply the two predictors; the candidate is omitted from their histories. The left predictor can use one earlier word beyond the four identity positions.
- **Dependency integration/storage costs:** computed from spaCy parses of the complete fluent utterance after removing the candidate. These use **full-sentence estimated dependency parses**, rather than gold-treebank syntax. The candidate is never included in the parse, even for fluent targets; removing it can change the remaining dependencies. DLT can access context beyond the four identity positions.
- **Duration control:** existing transcript start/end times supply preceding/following duration, log-duration and availability. This is reported separately because timed transcripts contain information unavailable in plain text. No audio or phone features are used.
- **PCFG syntactic surprisal:** **not computed**. A trained grammar is absent; lexical surprisal and parser scores are not passed off as syntactic surprisal.

All numeric predictors are standardized using training-fold statistics. Missing context uses zero-valued features and explicit availability indicators. Source annotations still define fluent context and candidate positions, so these remain contextual classification experiments.

Hashed and numeric logistic regression use averaged OvR SGD with five full passes, alpha 10^-6, and inverse-frequency training class weights. The GLMM uses numeric fixed effects and preceding-word Gaussian random intercepts with the existing variational estimator: 12-point quadrature, training-only rare-word pooling below 30 occurrences, and population predictions for unseen words. It trains for five passes with batches of 8,192 and learning rate 0.01. These fixed-budget fits do not establish convergence, optimal hyperparameters or statistical significance. The GLMM differs from both lme4 and the GloVe-fixed-effect experiment.

### 2 Binary results: strict text conditions

| Estimator | Features | Balanced-test accuracy | Positive precision | Positive recall | Positive F1 |
| --- | --- | --- | --- | --- | --- |
| Hashed logistic | Context words only | 76.27 ± 0.18 | 39.34 | 71.59 | 50.78 ± 0.30 |
| Hashed logistic | + lexical surprisal | 74.36 ± 0.16 | 38.80 | 66.89 | 49.11 ± 0.31 |
| Hashed logistic | + surprisal + DLT | 74.30 ± 0.16 | 38.59 | 66.92 | 48.95 ± 0.29 |
| Numeric logistic | Lexical surprisal | 70.65 ± 0.15 | 30.49 | 68.10 | 42.12 ± 0.30 |
| Numeric logistic | Surprisal + DLT | 70.71 ± 0.16 | 30.68 | 67.85 | 42.26 ± 0.28 |
| Variational GLMM | Word random effects only | 69.51 ± 0.19 | 33.74 | 58.99 | 42.93 ± 0.35 |
| Variational GLMM | Lexical surprisal | 71.74 ± 0.18 | 33.77 | 65.75 | 44.62 ± 0.39 |
| Variational GLMM | Surprisal + DLT | 71.82 ± 0.15 | 33.89 | 65.80 | 44.74 ± 0.35 |

### 3 Ten-class results: strict text conditions

| Estimator | Features | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Hashed logistic | Context words only | 82.64 ± 0.16 | 24.86 ± 0.15 |
| Hashed logistic | + lexical surprisal | 81.68 ± 0.18 | 24.49 ± 0.20 |
| Hashed logistic | + surprisal + DLT | 81.80 ± 0.15 | 24.40 ± 0.21 |
| Numeric logistic | Lexical surprisal | 73.88 ± 0.76 | 20.20 ± 0.13 |
| Numeric logistic | Surprisal + DLT | 76.74 ± 0.44 | 20.24 ± 0.18 |
| Variational GLMM | Word random effects only | 16.18 ± 2.23 | 8.16 ± 0.38 |
| Variational GLMM | Lexical surprisal | 58.89 ± 1.42 | 20.78 ± 0.20 |
| Variational GLMM | Surprisal + DLT | 58.66 ± 1.00 | 20.80 ± 0.15 |

### 4 Filler and reparandum family results

| Estimator | Features | Filler balanced-test accuracy | Filler positive F1 | Reparandum balanced-test accuracy | Reparandum positive F1 |
| --- | --- | --- | --- | --- | --- |
| Hashed logistic | Context words only | 78.91 ± 0.28 | 46.61 ± 0.36 | 75.51 ± 0.24 | 25.45 ± 0.63 |
| Hashed logistic | + lexical surprisal | 77.08 ± 0.19 | 44.38 ± 0.36 | 72.54 ± 0.39 | 24.35 ± 0.65 |
| Hashed logistic | + surprisal + DLT | 77.03 ± 0.19 | 44.26 ± 0.31 | 72.54 ± 0.42 | 24.21 ± 0.68 |
| Numeric logistic | Lexical surprisal | 72.83 ± 0.19 | 35.81 ± 0.29 | 68.91 ± 0.44 | 18.97 ± 0.59 |
| Numeric logistic | Surprisal + DLT | 72.82 ± 0.17 | 35.88 ± 0.29 | 69.22 ± 0.41 | 19.39 ± 0.61 |
| Variational GLMM | Word random effects only | 73.82 ± 0.33 | 41.04 ± 0.38 | 64.10 ± 0.36 | 16.10 ± 0.50 |
| Variational GLMM | Lexical surprisal | 74.51 ± 0.22 | 39.90 ± 0.38 | 69.92 ± 0.43 | 21.27 ± 0.62 |
| Variational GLMM | Surprisal + DLT | 74.55 ± 0.25 | 39.99 ± 0.39 | 70.11 ± 0.40 | 21.41 ± 0.62 |

Family tasks retain their original project-label groupings and exclusions; they are not equivalent to the NXT categories.

### 5 Ten-class F1 for the main text conditions

| Class | Lexical baseline | + surprisal | + surprisal + DLT | Numeric logistic + DLT | GLMM word effects | GLMM + DLT |
| --- | --- | --- | --- | --- | --- | --- |
| O | 91.86 | 91.30 | 91.35 | 88.31 | 25.58 | 75.24 |
| FILLER_HESITATION | 14.26 | 11.95 | 11.60 | 0.11 | 10.70 | 11.36 |
| FILLER_BACKCHANNEL | 73.02 | 73.34 | 73.32 | 69.72 | 27.71 | 71.95 |
| FILLER_DM | 33.70 | 33.35 | 33.55 | 30.84 | 5.70 | 27.74 |
| REPETITION | 18.33 | 17.63 | 17.16 | 10.34 | 7.25 | 13.24 |
| REPAIR | 4.86 | 5.52 | 5.34 | 0.85 | 1.31 | 3.58 |
| FALSE_START | 4.15 | 3.98 | 4.06 | 1.80 | 0.79 | 1.84 |
| PARTIAL_WORD | 6.80 | 6.73 | 6.64 | 0.39 | 0.86 | 1.42 |
| PROLONGATION | 1.52 | 0.99 | 0.91 | 0.00 | 1.63 | 1.53 |
| MISPRONUNCIATION | 0.09 | 0.07 | 0.07 | 0.01 | 0.04 | 0.05 |

### 6 Separate timed-transcript control

Each cell shows **without duration → with duration**. The first row adds duration to the original lexical baseline; the remaining rows add it to surprisal + DLT. This table uses existing transcript timing and is outside the strict plain-text comparison.

| Estimator | Binary balanced-test accuracy | Binary positive F1 | Ten-class macro F1 | Filler balanced-test accuracy | Reparandum balanced-test accuracy |
| --- | --- | --- | --- | --- | --- |
| Hashed lexical baseline | 76.27 → 78.43 | 50.78 → 52.35 | 24.86 → 26.32 | 78.91 → 82.05 | 75.51 → 76.78 |
| Hashed logistic | 74.30 → 75.66 | 48.95 → 50.69 | 24.40 → 25.32 | 77.03 → 79.29 | 72.54 → 73.01 |
| Numeric logistic | 70.71 → 72.26 | 42.26 → 44.47 | 20.24 → 21.59 | 72.82 → 75.22 | 69.22 → 69.90 |
| Variational GLMM | 71.82 → 73.58 | 44.74 → 46.98 | 20.80 → 21.80 | 74.55 → 77.36 | 70.11 → 70.49 |

Full duration-control precision/recall/F1, fold spreads and per-class results are retained in the linked CSV/JSON files.

### 7 Descriptive GLMM fixed effects

The following are means ± sample SD of the **positive-class fixed-effect coefficients** across folds for the text-only surprisal + DLT GLMM. Inputs are standardized within each training fold. These are weighted predictive-model coefficients, not significance tests, causal effects, or lme4 inferential estimates.

| Predictor | Any disfluency | Filler family | Reparandum family |
| --- | --- | --- | --- |
| Left lexical surprisal | +0.321 ± 0.007 | +0.251 ± 0.011 | +0.495 ± 0.016 |
| Right lexical surprisal | -2.194 ± 0.009 | -1.950 ± 0.012 | -2.735 ± 0.015 |
| Left integration cost | -0.025 ± 0.019 | -0.030 ± 0.014 | -0.016 ± 0.011 |
| Right integration cost | +0.010 ± 0.012 | +0.011 ± 0.010 | +0.037 ± 0.009 |
| Left storage cost | +0.035 ± 0.008 | +0.133 ± 0.010 | -0.150 ± 0.009 |
| Right storage cost | +0.142 ± 0.007 | +0.078 ± 0.012 | +0.279 ± 0.016 |

### 8 Interpretation and remaining gaps

**Under this fixed training recipe, adding lexical surprisal and DLT does not improve the hashed lexical baseline.** Both binary balanced-test accuracy and ten-class macro F1 decline. Duration improves the feature-augmented models, but the original hashed lexical model with duration still has higher binary F1 and ten-class macro F1.

For the matched hashed lexical model, binary balanced-test accuracy changes from **76.27 ± 0.18** to **74.36 ± 0.16** with lexical surprisal and **74.30 ± 0.16** with surprisal plus DLT. Binary positive F1 changes from **50.78** to **49.11** and **48.95**, respectively.

Ten-class macro F1 follows **24.86 ± 0.15 → 24.49 ± 0.20 → 24.40 ± 0.21**. These are descriptive outcomes of the stated training recipe; improvements or declines must be read alongside the class-wise table. The DLT condition adds full-utterance syntactic information while retaining the same candidate exclusion, folds and training budget; it is not restricted to the four-word identity window.

The GLMM coefficients are positive for left lexical surprisal and negative for right lexical surprisal across all three binary tasks. Their directions differ from the paper's reported lexical-surprisal pattern. [Dammalapati et al., Table 1](https://aclanthology.org/2021.scil-1.9.pdf). These runs therefore do not reproduce that association; the language model, labels and candidate-deletion construction differ.

This completes a full-corpus test of the available lexical-surprisal, full-utterance dependency-cost and timed-transcript predictors. **PCFG syntactic surprisal and linguistic-feature augmentation of frozen BERT remain unbenchmarked.** The present results cannot establish those missing comparisons or an exact reproduction of the paper.

Candidate deletion also changes the grammatical structure of fluent examples. Full-sentence DLT can therefore reflect disruption introduced by this benchmark construction. Interpret the coefficients as predictive associations in this task; naturally occurring psycholinguistic effects require a different analysis.

Evidence: [full summary](../results/classification/psycholinguistic_full_sentence/summary.json), [comparison CSV](../results/classification/psycholinguistic_full_sentence/comparison.csv), [per-class CSV](../results/classification/psycholinguistic_full_sentence/per_class.csv), [parser provenance](../results/classification/psycholinguistic_full_sentence/parser_provenance.json), [methodology and reproduction](../docs/psycholinguistic-classification.md).
