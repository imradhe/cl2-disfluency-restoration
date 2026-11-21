# Full-sentence psycholinguistic feature results

Completed 400 fold fits on all 3,085,832 lexical candidates, using the
same ten conversation folds as the original baseline. Models are hashed
lexical logistic, numeric logistic, and variational word-intercept GLMM.
Features add train-fold lexical surprisal, full target-deleted utterance
dependency costs, and a separate existing-timestamp duration control.
PCFG syntactic surprisal is unavailable. No audio or phone features are used.

- [Results report](../../../reports/psycholinguistic_results.md)
- [Methodology](../../../docs/psycholinguistic-classification.md)
- [Full JSON summary](summary.json)
- [Comparison CSV](comparison.csv)
- [Per-class CSV](per_class.csv)
- [Report verification](report_verification.json)
