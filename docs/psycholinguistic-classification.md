# Full-corpus psycholinguistic feature comparison

This extension answers the linguistic-feature question in the CL2 project using
the existing MS98 corpus and the already published conversation-fold mapping.
It uses all 3,085,832 eligible lexical candidates. It does not change their
project-rule labels or run an audio/phone pipeline.

## Available features and scope

| Feature | Implementation | Limitation |
|---|---|---|
| Lexical surprisal | Negative natural log of add-0.1 trigram probability; fluent training-fold transcripts fit counts and vocabulary | A local corpus-trained model, not the paper's external OANC/SRILM resource |
| Integration cost | Minimum one plus intervening-word lengths of dependencies completed at a word | Estimated dependency parse of a complete target-deleted fluent utterance, rather than gold syntax |
| Storage cost | Minimum one plus already-seen dependents whose heads remain to come | Same estimated-parse limitation |
| Duration | Previous/following fluent word duration, log(1+duration), and availability flags | A separate timed-transcript control; unavailable from plain untimed text |
| PCFG syntactic surprisal | Not computed | The required grammar/resource is absent; lexical surprisal and parser confidence are not substituted |

The left/right predictors describe the nearest preceding/following fluent words.
The left word's lexical surprisal conditions on its two preceding fluent words;
the right word conditions on the two fluent words preceding the candidate, with
the candidate omitted. Consequently the left lexical-LM history can reach one
word farther back than the four-word identity baseline. Utterance starts use BOS
history. Missing left/right words have zero-valued predictors and availability
flags. EOS is included when fitting the LM. Words absent from a training fold map
to its UNK category; held-out words do not enlarge the fitted vocabulary.

For locality, spaCy `en_core_web_sm` parses the entire fluent utterance after
deleting the candidate. The candidate's own word is never parsed, including
when the candidate is fluent. Parsing a complete fluent sentence once and then
extracting features would expose the fluent candidate's identity to the parser;
this implementation avoids that shortcut. Integration/storage costs come from
the nearest left/right fluent words in the remaining dependency tree. Removing
a fluent word can change the tree, which is part of this target-hidden task.
The full-sentence predictors can use syntactic context beyond the four lexical
identity positions, and the parser supplies estimates rather than gold syntax.

An optional `--locality-scope local` control parses only the nearest two fluent
words on each side, after omitting BOS/EOS markers. It cannot recover
dependencies outside those four words and is reported separately. The main
results use `--locality-scope full`, which is the default. Both caches are
resumable; full-sentence parsing checkpoints at completed utterance boundaries.

Source annotations determine fluent context and candidate positions, as in the
existing full-corpus benchmark. These are contextual classification scores at
known candidate positions, not blind restoration scores. Duration reads only
existing transcript start/end fields, never audio; it is kept out of the strict
text-only feature conditions. No pronunciation or phone values are read.

## Ablations and estimators

Each of the following is evaluated for any-disfluency binary, ten-class,
filler-family binary and reparandum-family binary tasks on the same ten folds:

1. `surprisal`: left/right lexical surprisal and context-availability flags.
2. `psych`: surprisal plus left/right full-sentence integration and storage costs.
3. `psych_timing`: the preceding features plus the separate duration control.

The estimators are:

- `hash`: the existing 2^18-dimensional hashed positional-word/bigram logistic
  model, with the additional numeric predictors. Its context-only baseline is
  the existing full-corpus run.
- `logistic`: averaged SGD one-versus-rest logistic regression over the numeric
  predictors only.
- `glmm`: the numeric predictors as fixed effects, with Gaussian random
  intercepts by preceding fluent word. An additional `intercept` condition uses
  only an intercept and word random effects.

Logistic fits use the original five complete passes, inverse-frequency training
class weights, alpha 1e-6, averaging, and seed 42 plus fold index. The GLMM uses
five passes, 8,192-row batches, AdamW learning rate 0.01, 0.01 fixed-effect weight
decay, and the same class weights. Its mean-field Gaussian variational posterior
uses 12-point Gauss–Hermite expected-log-likelihood integration, Gaussian KL
shrinkage, and a half-normal population-standard-deviation prior. As with the
existing full-corpus GloVe GLMM, multiclass is one-versus-rest. Predictions
integrate sigmoid probabilities under the variational distributions and choose
the largest class probability. This is not lme4 maximum-likelihood estimation.

Words with fewer than 30 occurrences in the task's training rows share a rare
random-effect group. Previously unseen test words use the population Gaussian,
not an untrained group intercept. Training-only scalers standardize numeric
predictors. No outer test fold selects a training epoch or hyperparameter, and
the fixed budgets do not establish convergence or optimal performance.

## Evaluation and evidence

Binary balanced-test accuracy uses exactly the existing seeded equal-class
held-out subsets. Binary positive precision/recall/F1 and ten-class accuracy,
macro F1 and per-class metrics use full natural-prevalence held-out predictions.
Means and sample standard deviations across folds are reported. Family label
mappings and exclusions match the existing classification benchmark.

The output includes the unchanged source fingerprint, conversation assignments,
feature/scaler provenance per fold, LM training/held-out n-gram counts, parser
version, model diagnostics, fold confusion matrices, per-class supports, and
CSV/JSON summary tables. GLMM coefficient values are descriptive fitted
parameters; no inferential p-values or coefficient-significance claims are made.

```bash
.venv/bin/python -m pytest tests/test_psycholinguistic.py -q
.venv/bin/python scripts/classify_psycholinguistic.py --resume
.venv/bin/python scripts/report_psycholinguistic.py
```

Main outputs are in `results/classification/psycholinguistic_full_sentence/`;
the separately labelled local-window control is in
`results/classification/psycholinguistic/`. Feature caches are ignored under
`data/classification/psycholinguistic/`.
Completed folds are saved immediately; `--resume` requires unchanged settings.
By default three independent fold workers run with two numerical threads each;
this changes execution scheduling, not the folds, seeds or training budget.
Parsing progress is also resumable. The result endpoint remains the existing
report through frozen BERT; this extension does not incorporate ongoing
fine-tuned-BERT scores or claim a completed frozen-BERT feature comparison.

References: [CL2 project document](https://docs.google.com/document/d/1Hq2tNdsbh3rG28jTLDcmvMvbgPwo6QkifkVIXaErbFE/edit),
[Dammalapati et al. (2021)](https://aclanthology.org/2021.scil-1.9/).
