"""Tag with a classifier on frozen BERT vectors: one word vector in, one of ten classes out.

    .venv/bin/python scripts/run_frozen_tagging.py    # embed the verbatim transcript once, train, score

Same fixed split, classes and tagging scores as scripts/run_tasks.py.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from disfluency import tasks  # noqa: E402

DATA = ROOT / 'data' / 'processed' / 'swb_tokens.jsonl.gz'


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'results' / 'two_tasks_frozen'))
    parser.add_argument('--checkpoints', default=str(ROOT / 'ckpt' / 'two_tasks_frozen'))
    parser.add_argument('--max-words', type=int, default=50)
    parser.add_argument('--limit-sides', type=int, help='speaker sides per split, for a quick check')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    from disfluency import frozen_tagging

    out, checkpoints = Path(args.out), Path(args.checkpoints)
    data = tasks.load_split(DATA, tasks.tagging_examples, args.max_words, args.limit_sides)
    sizes = {split: {'windows': len(v), 'words': sum(len(x['words']) for x in v)} for split, v in data.items()}
    log(f'data {sizes}')
    vectors = {split: frozen_tagging.embed(data[split], checkpoints / 'tagging_embeddings' / f'{split}.npy',
                                           log, args.device)
               for split in data}
    result = frozen_tagging.run(data, vectors, log, args.device, args.epochs)
    result['config'] = {'encoder': 'bert-base-uncased, frozen', 'max_words': args.max_words,
                        'limit_sides': args.limit_sides, 'data': sizes}
    tasks.save_json(out / 'tagging_frozen.json', result)
    test = result['test']
    log(f"frozen tagging: test binary F1 {100 * test['binary']['f1']:.2f}, "
        f"macro F1 {100 * test['macro_f1']:.2f}, accuracy {100 * test['accuracy']:.2f}")


if __name__ == '__main__':
    main()
