"""Duration inputs for the BERT restorer.

The cleaned transcript keeps the alignment times of the words that remain. Two feature sets:

duration  how long the words on either side of a gap lasted, as a log duration and relative to
          that word's usual length in the training data
pause     the above plus the time between the two words

A removed word leaves its time behind between its neighbours, and the times come from the alignment
of the full transcript, so the pause set is an optimistic cue. The duration set describes only words
that are still in the cleaned transcript.
"""
import math
from collections import Counter, defaultdict

import numpy as np

from . import tasks
from .data import read_jsonl

WIDTH = {'duration': 6, 'pause': 9}


def timed_examples(side, max_words=50):
    """Restoration windows of one side with the times of every kept word and of the word before each window."""
    words = tasks.side_words(side)
    times = [(t['start'], t['end']) for t in side['tokens']
             if t['kind'] != 'NOISE' and t['label'] not in tasks.REMOVABLE]
    kept = [word for word, label, _ in words if label not in tasks.REMOVABLE]
    out, offset = tasks.restoration_examples(words, max_words), 0
    for example in out:
        n = len(example['words'])
        if example['words'] != kept[offset:offset + n]:
            raise ValueError('Times are not aligned with the cleaned words')
        example['times'] = times[offset:offset + n]
        example['before'] = (kept[offset - 1], times[offset - 1]) if offset else None
        offset += n
    return out


def load_split(path, max_words=50, limit_sides=None):
    data = {'train': [], 'dev': [], 'test': []}
    counts = Counter()
    for side in read_jsonl(path):
        split = tasks.split_of(side['conv'])
        if limit_sides and counts[split] >= limit_sides:
            continue
        counts[split] += 1
        data[split].extend(timed_examples(side, max_words))
    return data


def _log_duration(time):
    return math.log(max(time[1] - time[0], 0.01))


def _log_pause(previous, time):
    return math.log(max(time[0] - previous[1], 0.0) + 0.01)


class Timing:
    """Scaling and per-word usual durations, fitted on training windows only."""

    def fit(self, examples):
        by_word, pauses = defaultdict(list), []
        for example in examples:
            previous = example['before']
            for word, time in zip(example['words'], example['times']):
                by_word[word].append(_log_duration(time))
                if previous:
                    pauses.append(_log_pause(previous[1], time))
                previous = (word, time)
        durations = np.array([v for values in by_word.values() for v in values])
        pauses = np.array(pauses or [0.0])
        self.mean, self.std = float(durations.mean()), float(durations.std()) or 1.0
        self.pause_mean, self.pause_std = float(pauses.mean()), float(pauses.std()) or 1.0
        # Rare words are pulled towards the overall mean.
        self.usual = {w: (sum(v) + 5 * self.mean) / (len(v) + 5) for w, v in by_word.items()}
        return self

    def _word(self, word, time):
        value = _log_duration(time)
        return [1.0, (value - self.mean) / self.std, value - self.usual.get(word, self.mean)]

    def __call__(self, example, variant):
        """One row per gap: the word after it, the word before it and, for 'pause', the time between."""
        words, times = example['words'], example['times']
        rows = np.zeros((len(words) + 1, WIDTH[variant]), dtype=np.float32)
        previous = example['before']
        for i in range(len(words) + 1):
            current = (words[i], times[i]) if i < len(words) else None
            if current:
                rows[i, 0:3] = self._word(*current)
            if previous:
                rows[i, 3:6] = self._word(*previous)
            if variant == 'pause':
                if current and previous:
                    value = _log_pause(previous[1], current[1])
                    rows[i, 6] = (value - self.pause_mean) / self.pause_std
                    rows[i, 7] = float(current[1][0] - previous[1][1] > 0.02)
                else:
                    rows[i, 8] = 1.0                              # no interval to measure
            previous = current or previous
        return rows

    def attach(self, data, variant):
        for examples in data.values():
            for example in examples:
                example['features'] = self(example, variant)
        return data

    def state(self):
        return {k: getattr(self, k) for k in ('mean', 'std', 'pause_mean', 'pause_std', 'usual')}
