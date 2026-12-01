"""Run the two project tasks.

    .venv/bin/python scripts/run_tasks.py baselines
    .venv/bin/python scripts/run_tasks.py tag-bert
    .venv/bin/python scripts/run_tasks.py restore-bert
    .venv/bin/python scripts/run_tasks.py table
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from disfluency import tasks  # noqa: E402

DATA = ROOT / 'data' / 'processed' / 'swb_tokens.jsonl.gz'


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def sizes(data):
    return {split: {'windows': len(v), 'words': sum(len(x['words']) for x in v)} for split, v in data.items()}


def baselines(args, out):
    data = tasks.load_split(DATA, tasks.tagging_examples, args.max_words, args.limit_sides)
    log(f'tagging data {sizes(data)}')
    result = {split: tasks.tagging_metrics([x['tags'] for x in data[split]],
                                           [tasks.rule_tags(x) for x in data[split]]) for split in ('dev', 'test')}
    tasks.save_json(out / 'tagging_rules.json', result)
    log(f"tagging rules: macro F1 {result['test']['macro_f1']:.4f}")
    result = tasks.run_linear_tagger(data)
    tasks.save_json(out / 'tagging_linear.json', result)
    log(f"tagging linear: macro F1 {result['test']['macro_f1']:.4f}")
    del data

    data = tasks.load_split(DATA, tasks.restoration_examples, args.max_words, args.limit_sides)
    log(f'restoration data {sizes(data)}')
    result = {split: tasks.restoration_metrics(data[split], tasks.nothing(data[split])) for split in ('dev', 'test')}
    tasks.save_json(out / 'restoration_nothing.json', result)
    log(f"restoration nothing: WER {result['test']['wer_restored']:.4f}")

    model = tasks.FrequencyRestorer().fit(data['train'])
    threshold, trials = tasks.tune(data['dev'], lambda t: model.predict(data['dev'], t),
                                   [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6])
    result = {'tuned_threshold': threshold, 'dev_trials': trials,
              'dev': tasks.restoration_metrics(data['dev'], model.predict(data['dev'], threshold)),
              'test': tasks.restoration_metrics(data['test'], model.predict(data['test'], threshold))}
    tasks.save_json(out / 'restoration_frequency.json', result)
    log(f"restoration frequency: typed F1 {result['test']['restored_typed']['f1']:.4f}")

    decode = tasks.run_linear_restorer(data)
    bias, trials = tasks.tune(data['dev'], lambda b: decode('dev', b), [0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5])
    result = {'tuned_none_weight': bias, 'dev_trials': trials,
              'dev': tasks.restoration_metrics(data['dev'], decode('dev', bias)),
              'test': tasks.restoration_metrics(data['test'], decode('test', bias))}
    tasks.save_json(out / 'restoration_linear.json', result)
    log(f"restoration linear: typed F1 {result['test']['restored_typed']['f1']:.4f}")


def bert(args, out, task):
    from disfluency import tasks_bert

    builder = tasks.tagging_examples if task == 'tagging' else tasks.restoration_examples
    data = tasks.load_split(DATA, builder, args.max_words, args.limit_sides)
    log(f'{task} data {sizes(data)}')
    runner = tasks_bert.run_tagger if task == 'tagging' else tasks_bert.run_restorer
    checkpoint = ROOT / 'ckpt' / 'two_tasks' / (task + ('_smoke' if args.limit_sides else ''))
    result = runner(data, checkpoint, log, device=args.device, epochs=args.epochs, batch_size=args.batch_size)
    result['config'] = {'epochs': args.epochs, 'batch_size': args.batch_size, 'max_words': args.max_words,
                        'limit_sides': args.limit_sides, 'encoder': 'bert-base-uncased', 'data': sizes(data)}
    tasks.save_json(out / f'{task}_bert.json', result)
    log(f'{task} bert saved')


def table(out):
    def read(name):
        path = out / f'{name}.json'
        return json.loads(path.read_text()) if path.exists() else None

    print('\nTagging (test split; verbatim transcript in, one tag per word)')
    print(f"{'model':10s} {'acc':>7s} {'binP':>7s} {'binR':>7s} {'binF1':>7s} {'macroF1':>8s} {'spanF1':>7s}")
    for name in ('rules', 'linear', 'bert'):
        r = read(f'tagging_{name}')
        if r:
            m = r['test']
            b = m['binary']
            print(f"{name:10s} {100*m['accuracy']:7.2f} {100*b['precision']:7.2f} {100*b['recall']:7.2f} "
                  f"{100*b['f1']:7.2f} {100*m['macro_f1']:8.2f} {100*m['exact_span']['f1']:7.2f}")
    rows = {n: read(f'tagging_{n}') for n in ('rules', 'linear', 'bert')}
    print(f"\n{'class F1':20s}" + ''.join(f'{n:>9s}' for n, r in rows.items() if r) + f"{'support':>10s}")
    for c in tasks.CLASSES:
        present = [r for r in rows.values() if r]
        if present:
            print(f'{c:20s}' + ''.join(f"{100*r['test']['per_class'][c]['f1']:9.2f}" for r in present)
                  + f"{present[0]['test']['per_class'][c]['support']:10d}")

    print('\nRestoration (test split; cleaned transcript in)')
    print(f"{'model':10s} {'gapP':>7s} {'gapR':>7s} {'gapF1':>7s} {'exactF1':>8s} {'typedP':>7s} {'typedR':>7s} "
          f"{'typedF1':>8s} {'WER':>7s}")
    names = ('nothing', 'frequency', 'linear', 'bert')
    for name in names:
        r = read(f'restoration_{name}')
        if r:
            m = r['test']
            g, t = m['gap_detection'], m['restored_typed']
            print(f"{name:10s} {100*g['precision']:7.2f} {100*g['recall']:7.2f} {100*g['f1']:7.2f} "
                  f"{100*m['exact_gap']['f1']:8.2f} {100*t['precision']:7.2f} {100*t['recall']:7.2f} "
                  f"{100*t['f1']:8.2f} {100*m['wer_restored']:7.2f}")
    rows = {n: read(f'restoration_{n}') for n in names[1:]}
    present = {n: r for n, r in rows.items() if r}
    if present:
        print(f"\n{'typed F1 by class':20s}" + ''.join(f'{n:>10s}' for n in present) + f"{'support':>10s}")
        for c in sorted(tasks.REMOVABLE, key=tasks.CLASSES.index):
            first = next(iter(present.values()))
            print(f'{c:20s}' + ''.join(f"{100*r['test']['per_class'][c]['f1']:10.2f}" for r in present.values())
                  + f"{first['test']['per_class'][c]['support']:10d}")
        first = read('restoration_nothing')
        if first:
            print(f"\nWER of the cleaned transcript (insert nothing): {100*first['test']['wer_cleaned']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['baselines', 'tag-bert', 'restore-bert', 'table'])
    parser.add_argument('--out', default=str(ROOT / 'results' / 'two_tasks'))
    parser.add_argument('--max-words', type=int, default=50)
    parser.add_argument('--limit-sides', type=int, help='speaker sides per split, for a quick check')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    out = Path(args.out)
    if args.command == 'baselines':
        baselines(args, out)
    elif args.command == 'tag-bert':
        args.epochs = args.epochs or 2
        bert(args, out, 'tagging')
    elif args.command == 'restore-bert':
        args.epochs = args.epochs or 3
        bert(args, out, 'restoration')
    else:
        table(out)


if __name__ == '__main__':
    main()
