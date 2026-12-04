"""Restore disfluencies with a classifier on frozen BERT embeddings, with and without duration inputs.

    .venv/bin/python scripts/run_frozen.py            # embed once, train every variant, print the table
    .venv/bin/python scripts/run_frozen.py --table    # only rebuild the table

Same fixed split and scoring as scripts/run_tasks.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from disfluency import durations, tasks  # noqa: E402

DATA = ROOT / 'data' / 'processed' / 'swb_tokens.jsonl.gz'
EARLIER = ROOT / 'results' / 'two_tasks'
NAMES = {'frequency': 'Frequency table (no BERT)', 'finetuned': 'Fine-tuned BERT, text only (earlier run)',
         'text': 'BERT embeddings + classifier', 'duration': 'BERT embeddings + word durations',
         'pause': 'BERT embeddings + durations and pauses'}


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def table(out):
    files = {'frequency': EARLIER / 'restoration_frequency.json', 'finetuned': EARLIER / 'restoration_bert.json'}
    files.update({v: out / f'restoration_frozen_{v}.json' for v in ('text', 'duration', 'pause')})
    found = {k: json.loads(p.read_text()) for k, p in files.items() if p.exists()}
    lines = ['# Restoration with a classifier on frozen BERT embeddings', '',
             'Fixed split, test conversations, percentages, one training run each. The insertion setting of',
             'every row has the best typed word F1 on the development set among the values tried.', '',
             '| Model | Gap P | Gap R | Gap F1 | Exact gap F1 | Typed P | Typed R | Typed F1 | WER |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']

    def row(name, m):
        g, t = m['gap_detection'], m['restored_typed']
        values = [g['precision'], g['recall'], g['f1'], m['exact_gap']['f1'], t['precision'], t['recall'],
                  t['f1'], m['wer_restored']]
        return f'| {name} | ' + ' | '.join(f'{100 * v:.2f}' for v in values) + ' |'

    lines += [row(NAMES[k], r['test']) for k, r in found.items()]
    if found:
        first = next(iter(found.values()))
        lines += ['', f"Word error rate with nothing inserted: {100 * first['test']['wer_cleaned']:.2f}."]
        lines += ['', '## Unadjusted output (nothing tuned towards inserting)', '',
                  '| Model | Gap P | Gap R | Gap F1 | Exact gap F1 | Typed P | Typed R | Typed F1 | WER |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        lines += [row(NAMES[k], r['test_untuned']) for k, r in found.items() if 'test_untuned' in r]
        lines += ['', '## Typed word F1 by class (tuned)', '',
                  '| Class | ' + ' | '.join(NAMES[k] for k in found) + ' |', '|---|' + '---:|' * len(found)]
        for c in sorted(tasks.REMOVABLE, key=tasks.CLASSES.index):
            lines.append(f'| {c} | ' + ' | '.join(f"{100 * r['test']['per_class'][c]['f1']:.2f}"
                                                  for r in found.values()) + ' |')
    lines += ['', 'Word durations describe only words that remain in the cleaned transcript. The pause inputs',
              'include the time between those words, taken from the alignment of the full transcript, so a',
              'removed word leaves a footprint in them and those scores are optimistic.']
    text = '\n'.join(lines) + '\n'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--variants', nargs='+', default=['text', 'duration', 'pause'])
    parser.add_argument('--out', default=str(ROOT / 'results' / 'two_tasks_frozen'))
    parser.add_argument('--checkpoints', default=str(ROOT / 'ckpt' / 'two_tasks_frozen'))
    parser.add_argument('--max-words', type=int, default=50)
    parser.add_argument('--limit-sides', type=int, help='speaker sides per split, for a quick check')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    out, checkpoints = Path(args.out), Path(args.checkpoints)
    if args.table:
        table(out)
        return
    from disfluency import frozen

    data = durations.load_split(DATA, args.max_words, args.limit_sides)
    timing = durations.Timing().fit(data['train'])
    sizes = {split: {'windows': len(v), 'words': sum(len(x['words']) for x in v)} for split, v in data.items()}
    log(f'data {sizes}')
    vectors = {split: frozen.embed(data[split], checkpoints / 'embeddings' / f'{split}.npy', log, args.device)
               for split in data}
    for variant in args.variants:
        result = frozen.run(data, vectors, timing, variant, checkpoints, log, args.device, args.epochs)
        result['config'] = {'encoder': 'bert-base-uncased, frozen', 'max_words': args.max_words,
                            'limit_sides': args.limit_sides, 'data': sizes}
        tasks.save_json(out / f'restoration_frozen_{variant}.json', result)
        log(f"{variant}: test gap F1 {100 * result['test']['gap_detection']['f1']:.2f}, "
            f"typed F1 {100 * result['test']['restored_typed']['f1']:.2f}, "
            f"WER {100 * result['test']['wer_restored']:.2f}")
    table(out)


if __name__ == '__main__':
    main()
