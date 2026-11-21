#!/usr/bin/env python3
"""Render verified full-corpus psycholinguistic results into Markdown reports."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/classification/psycholinguistic_full_sentence'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
                       '| '+' | '.join(['---']*len(headers))+' |']+
                      ['| '+' | '.join(map(str,row))+' |' for row in rows])


def metric(row, evaluation, field):
    value = row[evaluation][field]
    return f'{100*value["mean"]:.2f} ± {100*value["std"]:.2f}'


def positive(row, field='f1', spread=False):
    key = next(k for k in row['natural_prevalence']['per_class'] if k!='fluent')
    value = row['natural_prevalence']['per_class'][key]
    return f'{100*value[field+"_mean"]:.2f}'+(f' ± {100*value[field+"_std"]:.2f}' if spread else '')


def main():
    import numpy as np
    report = json.loads((OUT/'summary.json').read_text())
    baseline = json.loads((ROOT/'results/classification/full/summary.json').read_text())
    assert report['complete'], 'Wait until every requested fold has completed'
    assert report['settings']['groups']==baseline['settings']['groups']
    assert report['data']['source_sha256']==baseline['data']['source_sha256']
    assert report['data']['examples']==3085832
    assert report['settings']['sample_limit'] is None
    rows = {(r['view'],r['task']):r for r in report['summary']}
    lexical = {r['task']:r for r in baseline['summary'] if r['view']=='context'}
    lexical_timing = {r['task']:r for r in baseline['summary'] if r['view']=='context_timing'}
    for r in rows.values():
        assert r['folds']==10
        assert r['test_examples_total']==lexical[r['task']]['test_examples_total']
        assert {k:v['support'] for k,v in r['natural_prevalence']['per_class'].items()}=={
            k:v['support'] for k,v in lexical[r['task']]['natural_prevalence']['per_class'].items()}
    configurations = [('Hashed logistic','Context words only',None)]
    for model,title in [('hash','Hashed logistic'),('logistic','Numeric logistic'),('glmm','Variational GLMM')]:
        if model=='glmm':
            configurations.append((title,'Word random effects only','glmm_intercept'))
        configurations += [(title,label,f'{model}_{view}') for view,label in
                           [('surprisal','+ lexical surprisal' if model=='hash' else 'Lexical surprisal'),
                            ('psych','+ surprisal + DLT' if model=='hash' else 'Surprisal + DLT')]]
    def get(view,task):
        return lexical[task] if view is None else rows[(view,task)]
    parts = ['## 6. Psycholinguistic feature results\n',
        '**Completed full-corpus comparison:** all 3,085,832 lexical candidates; the same ten conversation-held-out folds. '
        'The additional run contains **400 fitted fold configurations** across three estimators, feature ablations, and four prediction tasks. '
        'There is no sample cap. All performance scores below are percentages; `±` is the sample standard deviation across ten folds.\n',
        '### 6.1 Features and relation to the paper\n',
        '- **Lexical surprisal:** negative natural log of add-0.1 trigram probability, with vocabulary and counts fitted only on fluent transcripts from the training conversations. '
        'The preceding/following fluent words supply the two predictors; the candidate is omitted from their histories. The left predictor can use one earlier word beyond the four identity positions.\n'
        '- **Dependency integration/storage costs:** computed from spaCy parses of the complete fluent utterance after removing the candidate. '
        'These use **full-sentence estimated dependency parses**, rather than gold-treebank syntax. The candidate is never included in the parse, even for fluent targets; removing it can change the remaining dependencies. DLT can access context beyond the four identity positions.\n'
        '- **Duration control:** existing transcript start/end times supply preceding/following duration, log-duration and availability. '
        'This is reported separately because timed transcripts contain information unavailable in plain text. No audio or phone features are used.\n'
        '- **PCFG syntactic surprisal:** **not computed**. A trained grammar is absent; lexical surprisal and parser scores are not passed off as syntactic surprisal.\n',
        'All numeric predictors are standardized using training-fold statistics. Missing context uses zero-valued features and explicit availability indicators. '
        'Source annotations still define fluent context and candidate positions, so these remain contextual classification experiments.\n',
        'Hashed and numeric logistic regression use averaged OvR SGD with five full passes, alpha 10^-6, and inverse-frequency training class weights. '
        'The GLMM uses numeric fixed effects and preceding-word Gaussian random intercepts with the existing variational estimator: 12-point quadrature, '
        'training-only rare-word pooling below 30 occurrences, and population predictions for unseen words. It trains for five passes with batches of 8,192 and learning rate 0.01. '
        'These fixed-budget fits do not establish convergence, optimal hyperparameters or statistical significance. The GLMM differs from both lme4 and the GloVe-fixed-effect experiment.\n',
        '### 6.2 Binary results: strict text conditions\n']
    parts.append(table(['Estimator','Features','Balanced-test accuracy','Positive precision','Positive recall','Positive F1'],[
        [model,label,metric(get(view,'binary'),'balanced_test','accuracy'),positive(get(view,'binary'),'precision'),
         positive(get(view,'binary'),'recall'),positive(get(view,'binary'),spread=True)] for model,label,view in configurations]))
    parts += ['\n### 6.3 Ten-class results: strict text conditions\n',table(
        ['Estimator','Features','Accuracy','Macro F1'],[[model,label,metric(get(view,'multiclass'),'natural_prevalence','accuracy'),
        metric(get(view,'multiclass'),'natural_prevalence','macro_f1')] for model,label,view in configurations]),
        '\n### 6.4 Filler and reparandum family results\n',table(
        ['Estimator','Features','Filler balanced-test accuracy','Filler positive F1','Reparandum balanced-test accuracy','Reparandum positive F1'],[
            [model,label,metric(get(view,'filler'),'balanced_test','accuracy'),positive(get(view,'filler'),spread=True),
             metric(get(view,'reparandum'),'balanced_test','accuracy'),positive(get(view,'reparandum'),spread=True)]
            for model,label,view in configurations]),
        '\nFamily tasks retain their original project-label groupings and exclusions; they are not equivalent to the NXT categories.\n',
        '### 6.5 Ten-class F1 for the main text conditions\n']
    class_views = [('Lexical baseline',None),('+ surprisal','hash_surprisal'),('+ surprisal + DLT','hash_psych'),
                   ('Numeric logistic + DLT','logistic_psych'),('GLMM word effects','glmm_intercept'),('GLMM + DLT','glmm_psych')]
    parts.append(table(['Class']+[label for label,_ in class_views],[[name]+[
        f'{100*get(view,"multiclass")["natural_prevalence"]["per_class"][name]["f1_mean"]:.2f}'
        for _,view in class_views] for name in report['data']['classes']]))
    parts += ['\n### 6.6 Separate timed-transcript control\n',
        'Each cell shows **without duration → with duration**. The first row adds duration to the original lexical baseline; the remaining rows add it to surprisal + DLT. This table uses existing transcript timing and is outside the strict plain-text comparison.\n',
        table(['Estimator','Binary balanced-test accuracy','Binary positive F1','Ten-class macro F1','Filler balanced-test accuracy','Reparandum balanced-test accuracy'],[
            ['Hashed lexical baseline',
             f'{100*lexical["binary"]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*lexical_timing["binary"]["balanced_test"]["accuracy"]["mean"]:.2f}',
             positive(lexical['binary'])+' → '+positive(lexical_timing['binary']),
             f'{100*lexical["multiclass"]["natural_prevalence"]["macro_f1"]["mean"]:.2f} → {100*lexical_timing["multiclass"]["natural_prevalence"]["macro_f1"]["mean"]:.2f}',
             f'{100*lexical["filler"]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*lexical_timing["filler"]["balanced_test"]["accuracy"]["mean"]:.2f}',
             f'{100*lexical["reparandum"]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*lexical_timing["reparandum"]["balanced_test"]["accuracy"]["mean"]:.2f}']]+[
            [label,
             f'{100*rows[(model+"_psych","binary")]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*rows[(model+"_psych_timing","binary")]["balanced_test"]["accuracy"]["mean"]:.2f}',
             positive(rows[(model+'_psych','binary')])+' → '+positive(rows[(model+'_psych_timing','binary')]),
             f'{100*rows[(model+"_psych","multiclass")]["natural_prevalence"]["macro_f1"]["mean"]:.2f} → {100*rows[(model+"_psych_timing","multiclass")]["natural_prevalence"]["macro_f1"]["mean"]:.2f}',
             f'{100*rows[(model+"_psych","filler")]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*rows[(model+"_psych_timing","filler")]["balanced_test"]["accuracy"]["mean"]:.2f}',
             f'{100*rows[(model+"_psych","reparandum")]["balanced_test"]["accuracy"]["mean"]:.2f} → {100*rows[(model+"_psych_timing","reparandum")]["balanced_test"]["accuracy"]["mean"]:.2f}']
            for model,label in [('hash','Hashed logistic'),('logistic','Numeric logistic'),('glmm','Variational GLMM')]]),
        '\nFull duration-control precision/recall/F1, fold spreads and per-class results are retained in the linked CSV/JSON files.\n',
        '### 6.7 Descriptive GLMM fixed effects\n',
        'The following are means ± sample SD of the **positive-class fixed-effect coefficients** across folds for the text-only surprisal + DLT GLMM. '
        'Inputs are standardized within each training fold. These are weighted predictive-model coefficients, not significance tests, causal effects, or lme4 inferential estimates.\n']
    coefficient_rows = []
    feature_names = ['Left lexical surprisal','Right lexical surprisal','Left integration cost','Right integration cost','Left storage cost','Right storage cost']
    for index,label in enumerate(feature_names):
        values=[]
        for task in ['binary','filler','reparandum']:
            coefficients = [json.loads((OUT/f'glmm_psych_{task}_fold{fold:02d}.json').read_text())['diagnostics']['fixed_effect_coefficients'][1][index] for fold in range(10)]
            values.append(f'{np.mean(coefficients):+.3f} ± {np.std(coefficients,ddof=1):.3f}')
        coefficient_rows.append([label]+values)
    parts.append(table(['Predictor','Any disfluency','Filler family','Reparandum family'],coefficient_rows))
    bin_base,bin_surp,bin_psych = lexical['binary'], rows[('hash_surprisal','binary')],rows[('hash_psych','binary')]
    mc_base,mc_surp,mc_psych = lexical['multiclass'], rows[('hash_surprisal','multiclass')],rows[('hash_psych','multiclass')]
    parts += ['\n### 6.8 Interpretation and remaining gaps\n',
        '**Under this fixed training recipe, adding lexical surprisal and DLT does not improve the hashed lexical baseline.** '
        'Both binary balanced-test accuracy and ten-class macro F1 decline. Duration improves the feature-augmented models, '
        'but the original hashed lexical model with duration still has higher binary F1 and ten-class macro F1.\n',
        f'For the matched hashed lexical model, binary balanced-test accuracy changes from **{metric(bin_base,"balanced_test","accuracy")}** '
        f'to **{metric(bin_surp,"balanced_test","accuracy")}** with lexical surprisal and '
        f'**{metric(bin_psych,"balanced_test","accuracy")}** with surprisal plus DLT. '
        f'Binary positive F1 changes from **{positive(bin_base)}** to **{positive(bin_surp)}** and **{positive(bin_psych)}**, respectively.\n',
        f'Ten-class macro F1 follows **{metric(mc_base,"natural_prevalence","macro_f1")} → '
        f'{metric(mc_surp,"natural_prevalence","macro_f1")} → {metric(mc_psych,"natural_prevalence","macro_f1")}**. '
        'These are descriptive outcomes of the stated training recipe; improvements or declines must be read alongside the class-wise table. '
        'The DLT condition adds full-utterance syntactic information while retaining the same candidate exclusion, folds and training budget; it is not restricted to the four-word identity window.\n',
        'The GLMM coefficients are positive for left lexical surprisal and negative for right lexical surprisal across all three binary tasks. '
        'Their directions differ from the paper\'s reported lexical-surprisal pattern. '
        '[Dammalapati et al., Table 1](https://aclanthology.org/2021.scil-1.9.pdf). '
        'These runs therefore do not reproduce that association; the language model, labels and candidate-deletion construction differ.\n',
        'This completes a full-corpus test of the available lexical-surprisal, full-utterance dependency-cost and timed-transcript predictors. '
        '**PCFG syntactic surprisal and linguistic-feature augmentation of frozen BERT remain unbenchmarked.** '
        'The present results cannot establish those missing comparisons or an exact reproduction of the paper.\n',
        'Candidate deletion also changes the grammatical structure of fluent examples. Full-sentence DLT can therefore reflect disruption introduced by this benchmark construction. '
        'Interpret the coefficients as predictive associations in this task; naturally occurring psycholinguistic effects require a different analysis.\n',
        'Evidence: [full summary](../results/classification/psycholinguistic_full_sentence/summary.json), '
        '[comparison CSV](../results/classification/psycholinguistic_full_sentence/comparison.csv), '
        '[per-class CSV](../results/classification/psycholinguistic_full_sentence/per_class.csv), '
        '[parser provenance](../results/classification/psycholinguistic_full_sentence/parser_provenance.json), '
        '[methodology and reproduction](../docs/psycholinguistic-classification.md).\n']
    section = '\n'.join(parts).rstrip()+'\n\n'
    standalone = ROOT/'reports/psycholinguistic_results.md'
    standalone.write_text(('# Psycholinguistic Feature Results\n\n'+section.replace('## 6. ','## ').replace('### 6.','### ')).rstrip()+'\n')
    main_path = ROOT/'reports/results_through_frozen_bert.md'
    main_text = main_path.read_text()
    marker='## 6. Psycholinguistic feature results'
    if marker in main_text:
        start=main_text.index(marker)
        end=main_text.index('## 7. Frozen BERT:',start)
        main_text=main_text[:start]+section+main_text[end:]
    else:
        main_text=main_text.replace('## 6. Frozen BERT:','## 7. Frozen BERT:').replace("## 7. Relation to Raja's paper","## 8. Relation to Raja's paper").replace('## 8. Conclusions at this cutoff','## 9. Conclusions at this cutoff')
        main_text=main_text.replace('## 7. Frozen BERT:',section+'## 7. Frozen BERT:')
    main_text=main_text.replace('static-embedding experiments, GLMM, and frozen-BERT validation status.',
        'static-embedding experiments, GLMM, psycholinguistic feature comparisons, and frozen-BERT validation status.')
    synopsis=(f'**Psycholinguistic comparison:** adding lexical surprisal and full-sentence DLT to the hashed lexical model gives '
        f'**{metric(bin_psych,"balanced_test","accuracy")}%** binary balanced-test accuracy and '
        f'**{metric(mc_psych,"natural_prevalence","macro_f1")}%** ten-class macro F1, compared with '
        f'**{metric(bin_base,"balanced_test","accuracy")}%** and '
        f'**{metric(mc_base,"natural_prevalence","macro_f1")}%** for the original context-only model. '
        'Section 6 includes logistic/GLMM comparisons and a separate timed-transcript duration control.\n\n')
    if '**Psycholinguistic comparison:**' in main_text:
        main_text=re.sub(r'\*\*Psycholinguistic comparison:\*\*.*?\n\n',lambda _:synopsis,main_text,count=1,flags=re.S)
    else:
        main_text=main_text.replace('**Frozen BERT does not yet have',synopsis+'**Frozen BERT does not yet have',1)
    main_text=main_text.replace('The primary results use no audio, phones, timing or duration features. Historical timing-enriched controls remain in the source files but are excluded from the transcript-only tables here.',
        'The strict text conditions use no audio, phones, timing or duration features. The psycholinguistic section reports a separate timed-transcript control using existing word timestamps.')
    main_text=main_text.replace('The hashed lexical model is the strongest completed primary baseline by binary disfluency F1 and ten-class macro F1 in this report.',
        'The original hashed lexical model exceeds the completed GloVe baselines in binary disfluency F1 and ten-class macro F1; Section 6 separately measures the effect of psycholinguistic feature additions.')
    main_text=main_text.replace('4. Frozen BERT has an implemented and checked inference path, but no completed quantitative full-corpus result. Its performance remains an open comparison.\n5.',
        '4. Full-corpus lexical-surprisal and DLT feature ablations, with a separate duration control, are now included. PCFG syntactic surprisal is still unavailable.\n5. Frozen BERT has an implemented and checked inference path, but no completed quantitative full-corpus result. Its performance remains an open comparison.\n6.')
    main_path.write_text(main_text)
    verification={'complete':True,'completed_fits':len(rows)*10,'examples':report['data']['examples'],
                  'same_source_and_fold_map_as_lexical_baseline':True,'all_task_supports_match':True,
                  'no_sample_cap':True,'pcfg_syntactic_surprisal_computed':False,'full_sentence_dlt_computed':True}
    (OUT/'report_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (OUT/'README.md').write_text(
        '# Full-sentence psycholinguistic feature results\n\n'
        'Completed 400 fold fits on all 3,085,832 lexical candidates, using the\n'
        'same ten conversation folds as the original baseline. Models are hashed\n'
        'lexical logistic, numeric logistic, and variational word-intercept GLMM.\n'
        'Features add train-fold lexical surprisal, full target-deleted utterance\n'
        'dependency costs, and a separate existing-timestamp duration control.\n'
        'PCFG syntactic surprisal is unavailable. No audio or phone features are used.\n\n'
        '- [Results report](../../../reports/psycholinguistic_results.md)\n'
        '- [Methodology](../../../docs/psycholinguistic-classification.md)\n'
        '- [Full JSON summary](summary.json)\n'
        '- [Comparison CSV](comparison.csv)\n'
        '- [Per-class CSV](per_class.csv)\n'
        '- [Report verification](report_verification.json)\n')
    print(f'Updated {main_path}\nCreated {standalone}\nVerified {len(rows)*10} fits and all task supports.')


if __name__=='__main__':
    main()
