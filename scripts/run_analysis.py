"""Run the checks in disfluency.analysis and write results/analysis/.

    .venv/bin/python scripts/run_analysis.py

The last check reads the classifiers and saved embeddings of scripts/run_frozen.py; it is skipped
when they are not present.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from disfluency import analysis, tasks  # noqa: E402

DATA = ROOT / 'data' / 'processed' / 'swb_tokens.jsonl.gz'


def classifier_chances(checkpoints, sides, variants):
    import torch
    from disfluency import durations, frozen

    examples = [x for s in sides if tasks.split_of(s['conv']) == 'test' for x in durations.timed_examples(s)]
    path = checkpoints / 'embeddings' / 'test.npy'
    if not path.exists():
        return None
    vectors = np.load(path, mmap_mode='r')
    if vectors.shape[0] != frozen.offsets(examples)[-1]:
        raise ValueError('Saved embeddings do not match the test windows')
    out = {}
    for variant in variants:
        saved = torch.load(checkpoints / f'{variant}.pt', map_location='cpu', weights_only=False)
        timing = durations.Timing()
        for key, value in saved['timing'].items():
            setattr(timing, key, value)
        vocab = saved['vocab']
        gaps = frozen.Gaps(examples, {u: i for i, u in enumerate(vocab)}, timing, variant)
        net = frozen.Classifier(vectors.shape[1], gaps.extra.shape[1], len(vocab) * tasks.SLOTS)
        net.load_state_dict(saved['state'])
        scores = frozen.scores(net, gaps, vectors, len(vocab), 'cpu')
        out[variant] = analysis.chance_and_words(examples, scores, vocab)
        print(variant, out[variant]['above_half'], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'results' / 'analysis'))
    parser.add_argument('--checkpoints', default=str(ROOT / 'ckpt' / 'two_tasks_frozen'))
    args = parser.parse_args()
    out = Path(args.out)

    sides = analysis.load_sides(DATA)
    by_split = {name: [s for s in sides if tasks.split_of(s['conv']) == name] for name in ('train', 'dev', 'test')}
    dev = [row for s in by_split['dev'] for row in analysis.side_gaps(s)]
    test = [row for s in by_split['test'] for row in analysis.side_gaps(s)]
    result = {'gaps': analysis.gap_baselines(dev, test),
              'test_time_between_words': analysis.pause_spread(test),
              'side_differences_all_sides': analysis.side_spread(sides),
              'test_long_gaps': analysis.long_gaps(by_split['test']),
              'test_utterance_starts': analysis.utterance_starts(by_split['test']),
              'habit_stability_all_sides': analysis.habit_stability(sides),
              'next_time_all_sides': analysis.next_time(sides),
              'likely_but_which': analysis.likely_but_which(by_split['train'], by_split['test'], sides)}
    tasks.save_json(out / 'analysis.json', result)
    chances = classifier_chances(Path(args.checkpoints), sides, ('text', 'duration', 'pause'))
    if chances:
        tasks.save_json(out / 'classifier_chances.json', chances)
    print((out / 'analysis.json').read_text())


if __name__ == '__main__':
    main()
