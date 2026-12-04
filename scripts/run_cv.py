"""Ten-fold cross-validation of both tasks, then final models trained on all conversations.

    .venv/bin/python scripts/run_cv.py all        # resumable: finished parts are skipped
    .venv/bin/python scripts/run_cv.py table

Each fold holds out whole conversations (the same folds as the earlier classification runs), so every
conversation is tested exactly once by a model that never saw it. The final models use all the data and
therefore have no test score of their own; the cross-validation scores are their estimate.
"""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from disfluency import tasks  # noqa: E402

DATA = ROOT / 'data' / 'processed' / 'swb_tokens.jsonl.gz'
FOLDS = ROOT / 'results' / 'classification' / 'full' / 'settings.json'
OUT = ROOT / 'results' / 'two_tasks_cv'
CKPT = ROOT / 'ckpt' / 'two_tasks_full'
PARTS = ('baselines', 'tagging', 'restoration')


def log(message):
    print(f'[{time.strftime("%d %b %H:%M:%S")}] {message}', flush=True)


def groups():
    return {str(c): k for c, k in json.loads(FOLDS.read_text())['groups'].items()}


def run_fold(fold, part, args):
    assignment = tasks.fold_splits(groups(), fold, args.dev_conversations)
    if args.limit_conversations:                       # quick check only
        kept = {}
        for c, split in sorted(assignment.items()):
            if sum(v == split for v in kept.values()) < args.limit_conversations:
                kept[c] = split
        assignment = {c: kept.get(c, 'skip') for c in assignment}

    def load(builder):
        data = {'train': [], 'dev': [], 'test': []}
        for side in tasks.read_jsonl(DATA):
            split = assignment[str(side['conv'])]
            if split in data:
                data[split].extend(builder(tasks.side_words(side), args.max_words))
        return data

    result = {'fold': fold, 'conversations': {s: sum(v == s for v in assignment.values()) for s in ('train', 'dev', 'test')}}
    if part == 'baselines':
        data = load(tasks.tagging_examples)
        gold = [x['tags'] for x in data['test']]
        result['tagging_rules'] = tasks.tagging_metrics(gold, [tasks.rule_tags(x) for x in data['test']])
        result['tagging_linear'] = tasks.run_linear_tagger(data)['test']
        data = load(tasks.restoration_examples)
        result['restoration_nothing'] = tasks.restoration_metrics(data['test'], tasks.nothing(data['test']))
        model = tasks.FrequencyRestorer().fit(data['train'])
        threshold, _ = tasks.tune(data['dev'], lambda t: model.predict(data['dev'], t),
                                  [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6])
        result['restoration_frequency'] = tasks.restoration_metrics(data['test'], model.predict(data['test'], threshold))
        decode = tasks.run_linear_restorer(data)
        weight, _ = tasks.tune(data['dev'], lambda b: decode('dev', b), [0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5])
        result['restoration_linear'] = tasks.restoration_metrics(data['test'], decode('test', weight))
    else:
        from disfluency import tasks_bert
        if part == 'tagging':
            run = tasks_bert.run_tagger(load(tasks.tagging_examples), None, log, device=args.device,
                                        epochs=args.tag_epochs, save=False)
            result['tagging_bert'] = run['test']
        else:
            run = tasks_bert.run_restorer(load(tasks.restoration_examples), None, log, device=args.device,
                                          epochs=args.restore_epochs, save=False)
            result['restoration_bert'] = run['test']
            result['restoration_bert_conservative'] = run['test_untuned']
            result['tuned_bias'] = run['tuned_bias']
        result['history'] = run['history']
    tasks.save_json(Path(args.out) / f'fold{fold:02d}_{part}.json', result)


def run_final(part, args):
    """Train on every conversation. A few training conversations are re-read only so the code has
    something to print; those scores are not a test result and are not saved as one."""
    from disfluency import tasks_bert

    builder = tasks.tagging_examples if part == 'tagging' else tasks.restoration_examples
    everything = []
    for side in tasks.read_jsonl(DATA):
        everything.extend(builder(tasks.side_words(side), args.max_words))
        if args.limit_conversations and len(everything) > 200:
            break
    data = {'train': everything, 'dev': everything[:200], 'test': everything[:200]}
    target = Path(args.checkpoints) / part
    if part == 'tagging':
        run = tasks_bert.run_tagger(data, target, log, device=args.device, epochs=args.tag_epochs)
        bias = 0.0
    else:
        run = tasks_bert.run_restorer(data, target, log, device=args.device, epochs=args.restore_epochs)
        biases = [json.loads(p.read_text())['tuned_bias'] for p in Path(args.out).glob('fold*_restoration.json')]
        bias = statistics.median(biases) if biases else 2.0     # chosen on held-out data inside the folds
    folder = tasks_bert.export(target / 'model.pt', target / 'export', bias=bias, cache=str(ROOT / '.cache/hf/hub'))
    (target / 'model.pt').unlink()                              # the export holds the same weights
    tasks.save_json(Path(args.out) / f'final_{part}.json',
                    {'trained_on': 'all conversations', 'windows': len(everything), 'bias': bias,
                     'history': [{k: h[k] for k in ('epoch', 'loss', 'seconds')} for h in run['history']],
                     'export': str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder)})


def run_all(args):
    out = Path(args.out)
    jobs = [('fold', f, p, out / f'fold{f:02d}_{p}.json') for f in range(args.folds) for p in PARTS]
    jobs += [('final', None, p, out / f'final_{p}.json') for p in ('tagging', 'restoration')]
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    for number, (kind, fold, part, done) in enumerate(jobs, 1):
        if done.exists():
            continue
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < 3:
            log(f'stopping: only {free:.1f} GB of disk free')
            return 1
        name = done.stem
        log(f'job {number}/{len(jobs)} {name} (disk free {free:.1f} GB)')
        # a fresh process per job hands all GPU memory back to the system
        command = [sys.executable, '-u', __file__, kind, '--part', part, '--out', str(out),
                   '--checkpoints', args.checkpoints, '--device', args.device,
                   '--tag-epochs', str(args.tag_epochs), '--restore-epochs', str(args.restore_epochs)]
        if fold is not None:
            command += ['--fold', str(fold)]
        if args.limit_conversations:
            command += ['--limit-conversations', str(args.limit_conversations)]
        started = time.time()
        with (out / 'logs' / f'{name}.log').open('w') as stream:
            code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            log(f'{name} failed with exit code {code}; see {out}/logs/{name}.log')
            return code
        log(f'{name} done in {(time.time() - started) / 60:.1f} min')
        table(args, quiet=True)
    log('all jobs done')
    return 0


KEYS = {
    'tagging': [('binary F1', ('binary', 'f1')), ('macro F1', ('macro_f1',)), ('exact span F1', ('exact_span', 'f1')),
                ('accuracy', ('accuracy',))],
    'restoration': [('gap F1', ('gap_detection', 'f1')), ('exact gap F1', ('exact_gap', 'f1')),
                    ('typed word F1', ('restored_typed', 'f1')), ('word error rate', ('wer_restored',))],
}
MODELS = {'tagging': ['tagging_rules', 'tagging_linear', 'tagging_bert'],
          'restoration': ['restoration_nothing', 'restoration_frequency', 'restoration_linear', 'restoration_bert',
                          'restoration_bert_conservative']}


def get(metrics, path):
    for key in path:
        metrics = metrics[key]
    return 100 * metrics


def table(args, quiet=False):
    out = Path(args.out)
    folds = {}
    for path in sorted(out.glob('fold*_*.json')):
        record = json.loads(path.read_text())
        folds.setdefault(record['fold'], {}).update(record)
    summary = {}
    lines = []
    for task, models in MODELS.items():
        lines += ['', f'### {task.title()}', '',
                  '| Model | Folds | ' + ' | '.join(name for name, _ in KEYS[task]) + ' |',
                  '|---|---:|' + '---:|' * len(KEYS[task])]
        for model in models:
            present = [folds[k][model] for k in sorted(folds) if model in folds[k]]
            if not present:
                continue
            cells = []
            for name, path in KEYS[task]:
                values = [get(m, path) for m in present]
                mean, spread = statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0
                summary.setdefault(model, {'folds': len(values)})[name] = {'mean': mean, 'std': spread}
                cells.append(f'{mean:.2f} ± {spread:.2f}')
            lines.append(f"| {model.split('_', 1)[1].replace('_', ', ')} | {len(present)} | " + ' | '.join(cells) + ' |')
        classes = tasks.CLASSES if task == 'tagging' else sorted(tasks.REMOVABLE, key=tasks.CLASSES.index)
        score = 'F1' if task == 'tagging' else 'typed word F1'
        names = [m for m in models if m not in ('restoration_nothing', 'restoration_bert_conservative')
                 and any(m in folds[k] for k in folds)]
        if names:
            lines += ['', f'| Class ({score}) | ' + ' | '.join(m.split('_', 1)[1] for m in names) + ' |',
                      '|---|' + '---:|' * len(names)]
            for c in classes:
                cells = []
                for m in names:
                    values = [100 * folds[k][m]['per_class'][c]['f1'] for k in sorted(folds) if m in folds[k]]
                    mean = statistics.mean(values)
                    summary[m].setdefault('per_class', {})[c] = mean
                    cells.append(f'{mean:.2f}')
                lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    if summary:
        tasks.save_json(out / 'summary.json', summary)
        (out / 'summary.md').write_text('# Cross-validation summary\n\nPercentages, mean ± sample standard '
                                        'deviation over the completed folds.\n' + '\n'.join(lines) + '\n')
    if not quiet:
        print('\n'.join(lines) if summary else 'no completed folds yet')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['all', 'fold', 'final', 'table'])
    parser.add_argument('--fold', type=int)
    parser.add_argument('--part', choices=PARTS)
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--checkpoints', default=str(CKPT))
    parser.add_argument('--device', default='mps')
    parser.add_argument('--max-words', type=int, default=50)
    parser.add_argument('--dev-conversations', type=int, default=100)
    parser.add_argument('--tag-epochs', type=int, default=2)
    parser.add_argument('--restore-epochs', type=int, default=3)
    parser.add_argument('--limit-conversations', type=int, help='per split, for a quick check')
    args = parser.parse_args()
    if args.command == 'all':
        sys.exit(run_all(args))
    if args.command == 'fold':
        run_fold(args.fold, args.part, args)
    elif args.command == 'final':
        run_final(args.part, args)
    else:
        table(args)


if __name__ == '__main__':
    main()
