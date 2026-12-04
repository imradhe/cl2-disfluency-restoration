"""Checks behind the restoration results: how removals are spread, how steady a speaker side is,
how often a likely removal is a particular one, and how far word times alone go.

Everything uses the same fixed split and gaps as the restoration task. There are no speaker
identities in the data, so "the same speaker" always means the same side of one conversation.
"""
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from . import tasks
from .data import read_jsonl


def prf(said, gold):
    said, gold = np.asarray(said, bool), np.asarray(gold, bool)
    hit = int(np.sum(said & gold))
    p, r = hit / max(1, int(said.sum())), hit / max(1, int(gold.sum()))
    return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r) if p + r else 0.0}


def ranks(values):
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def utterances_of(side):
    grouped = defaultdict(list)
    for word, label, utt in tasks.side_words(side):
        grouped[utt].append((word, label))
    return list(grouped.values())


def removed_before_first_kept(utterance):
    """(first kept word, removed words in front of it), or None if the whole utterance is removable."""
    before = []
    for word, label in utterance:
        if label in tasks.REMOVABLE:
            before.append(word)
        else:
            return word, tuple(before)
    return None


# ---------------------------------------------------------------- gaps and word times

def side_gaps(side, max_words=50):
    """(seconds between the neighbouring kept words, utterance start, something removed) per scored gap."""
    times = [(t['start'], t['end']) for t in side['tokens']
             if t['kind'] != 'NOISE' and t['label'] not in tasks.REMOVABLE]
    out, offset = [], 0
    for example in tasks.restoration_examples(tasks.side_words(side), max_words):
        n = len(example['words'])
        for i, gold in enumerate(example['gold']):
            if i == n and not example['score_end']:
                continue
            j = offset + i
            wait = times[j][0] - (times[j - 1][1] if j else 0.0) if j < len(times) else -1.0
            out.append((wait, i < n and example['starts'][i], bool(gold)))
        offset += n
    if offset != len(times):
        raise ValueError('Times are not aligned with the cleaned words')
    return out


def gap_baselines(dev, test):
    """Two checks that name no words: a removal at every utterance start, and a threshold on time."""
    grid = [0.0005, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 1e9]
    arrays = {name: [np.array(c) for c in zip(*rows)] for name, rows in (('dev', dev), ('test', test))}

    def timing(split, inside, initial):
        wait, start, _ = arrays[split]
        return wait > np.where(start, initial, inside)

    inside, initial = max(product(grid, grid), key=lambda t: prf(timing('dev', *t), arrays['dev'][2])['f1'])
    wait, start, gold = arrays['test']
    said = timing('test', inside, initial)
    parts = {name: {'gaps': int(mask.sum()), 'share_removed': float(gold[mask].mean()),
                    'timing_only': prf(said[mask], gold[mask])}
             for name, mask in (('inside_utterances', ~start), ('at_utterance_starts', start)) if mask.any()}
    return {'test_gaps': len(gold), 'test_gaps_with_removal': int(gold.sum()),
            'share_with_removal': float(gold.mean()),
            'removal_at_every_utterance_start': {'dev': prf(arrays['dev'][1], arrays['dev'][2]),
                                                 'test': prf(start, gold)},
            'timing_only': {'thresholds_seconds': {'inside': inside, 'utterance_start': initial},
                            'test': prf(said, gold), **parts}}


def utterance_starts(sides):
    """How utterances begin in the verbatim transcript."""
    kept = own = carried = either = 0
    for side in sides:
        waiting = False                       # a wholly removed utterance precedes the next kept one
        for utterance in utterances_of(side):
            labels = [label for _, label in utterance]
            if all(label in tasks.REMOVABLE for label in labels):
                waiting = True
                continue
            first = labels[0] in tasks.REMOVABLE
            kept, own, carried, either = kept + 1, own + first, carried + waiting, either + (first or waiting)
            waiting = False
    return {'utterances': kept, 'begin_with_removed_word': own / kept,
            'follow_removed_utterance': carried / kept, 'either': either / kept}


PAUSE_EDGES = [0.02, 0.1, 0.2, 0.5, 1.0, 2.0]          # seconds; a value on an edge falls in the lower bin


def pause_spread(rows):
    """How much time lies between the kept words, in gaps with and without a removal."""
    wait, start, gold = [np.array(c) for c in zip(*rows)]
    out = {'edges_seconds': PAUSE_EDGES}
    for name, mask in (('inside_nothing_removed', ~start & ~gold), ('inside_something_removed', ~start & gold),
                       ('start_nothing_removed', start & ~gold), ('start_something_removed', start & gold)):
        values = wait[mask & (wait > -0.5)]                     # -1 marks the end of a side
        if len(values):
            counts = np.bincount(np.digitize(values, PAUSE_EDGES, right=True), minlength=len(PAUSE_EDGES) + 1)
            out[name] = {'gaps': len(values), 'median_seconds': float(np.median(values)),
                         'shares': (counts / len(values)).tolist()}
    return out


# ---------------------------------------------------------------- differences between sides

def side_spread(sides):
    """How much sides differ in how much is removed and in their choice of filler."""
    rates, um = [], []
    for side in sides:
        words = tasks.side_words(side)
        if len(words) >= 100:
            rates.append(100 * sum(label in tasks.REMOVABLE for _, label, _ in words) / len(words))
        uh, mm = sum(w == 'uh' for w, _, _ in words), sum(w == 'um' for w, _, _ in words)
        if uh + mm >= 10:
            um.append(mm / (uh + mm))
    rates, um = np.array(rates), np.array(um)
    out = {}
    if len(rates):
        out['removed_per_100_words'] = {'sides': len(rates), 'p10': float(np.percentile(rates, 10)),
                                        'median': float(np.median(rates)), 'p90': float(np.percentile(rates, 90))}
    if len(um):
        out['um_share_of_uh_and_um'] = {'sides': len(um), 'never_um': float(np.mean(um == 0)),
                                        'more_um_than_uh': float(np.mean(um > 0.5))}
    return out


def long_gaps(sides):
    """Share of gaps with a removal that hold more words than the restorer can predict."""
    lengths = [len(g) for s in sides for x in tasks.restoration_examples(tasks.side_words(s)) for g in x['gold'] if g]
    return {'gaps_with_removal': len(lengths), 'more_than_slots': float(np.mean(np.array(lengths) > tasks.SLOTS))}


# ---------------------------------------------------------------- habits

HABITS = {'um share of uh and um': None, 'hesitation fillers': ['FILLER_HESITATION'],
          'discourse-marker fillers': ['FILLER_DM'], 'repetitions': ['REPETITION'],
          'repairs and false starts': ['REPAIR', 'FALSE_START']}


def habit_stability(sides):
    """Rank correlation between the first and second half of the same side."""
    halves = []
    for side in sides:
        utterances = utterances_of(side)
        pair = [Counter(), Counter()]
        for k, utterance in enumerate(utterances):
            count = pair[k >= len(utterances) // 2]
            for word, label in utterance:
                count['words'] += 1
                count[label] += 1
                if word in ('uh', 'um'):
                    count[word] += 1
        halves.append(pair)
    out = {}
    for name, labels in HABITS.items():
        if labels is None:
            value = lambda c: c['um'] / (c['uh'] + c['um'])
            usable = lambda c: c['uh'] + c['um'] >= 5
        else:
            value = lambda c, labels=labels: sum(c[x] for x in labels) / c['words']
            usable = lambda c: c['words'] >= 100
        pairs = np.array([[value(a), value(b)] for a, b in halves if usable(a) and usable(b)])
        if len(pairs) > 2:
            out[name] = {'rank_correlation': float(np.corrcoef(ranks(pairs[:, 0]), ranks(pairs[:, 1]))[0, 1]),
                         'sides': len(pairs)}
    return out


def next_time(sides):
    """A side removed something before word w at an utterance start. What happens the next time?"""
    table = defaultdict(lambda: defaultdict(Counter))       # word -> side -> removed words before it
    for side in sides:
        for utterance in utterances_of(side):
            found = removed_before_first_kept(utterance)
            if found:
                table[found[0]][side['sid']][found[1]] += 1
    sums, cases = np.zeros(4), 0
    for by_side in table.values():
        total = Counter()
        for count in by_side.values():
            total.update(count)
        everyone, filled = sum(total.values()), sum(total.values()) - total[()]
        for count in by_side.values():
            n = sum(count.values())
            if n < 2 or everyone == n:
                continue
            mine = n - count[()]
            for content, times in count.items():
                if content:
                    sums += times * np.array([(mine - 1) / (n - 1), (filled - mine) / (everyone - n),
                                              (times - 1) / (n - 1), (total[content] - times) / (everyone - n)])
                    cases += times
    values = sums / max(1, cases)
    return {'cases': cases, 'something_removed': {'same_side': values[0], 'other_sides': values[1]},
            'same_words_removed': {'same_side': values[2], 'other_sides': values[3]}}


def likely_but_which(train_sides, test_sides, all_sides):
    """Where a removal is unusually likely, how often is it the likeliest particular one?"""
    table = defaultdict(Counter)
    for side in train_sides:
        for utterance in utterances_of(side):
            found = removed_before_first_kept(utterance)
            if found:
                table[found[0]][found[1]] += 1

    def favourite(count):
        filled = {k: v for k, v in count.items() if k}
        return max(filled, key=filled.get) if filled else None

    test = [f for s in test_sides for u in utterances_of(s) if (f := removed_before_first_kept(u))]
    by_word = {}
    for low in (0.0, 0.5, 0.7):
        chosen = [(before, favourite(table[w])) for w, before in test
                  if w in table and sum(table[w].values()) >= 20 and 1 - table[w][()] / sum(table[w].values()) > low]
        if chosen:
            by_word[str(low)] = {'starts': len(chosen),
                                 'something_removed': sum(bool(b) for b, _ in chosen) / len(chosen),
                                 'likeliest_words_removed': sum(b == g for b, g in chosen) / len(chosen)}
    rows = []
    for side in all_sides:
        starts = [f for u in utterances_of(side) if (f := removed_before_first_kept(u))]
        if len(starts) >= 20:
            half = len(starts) // 2
            first = Counter(b for _, b in starts[:half])
            rows.append((1 - first[()] / half, favourite(first), [b for _, b in starts[half:]]))
    rows.sort(key=lambda r: -r[0])
    by_habit = {}
    for name, group in (('all_sides', rows), ('heaviest_tenth', rows[:len(rows) // 10])):
        n = sum(len(later) for _, _, later in group)
        if n:
            by_habit[name] = {'sides': len(group),
                              'something_removed': sum(bool(b) for _, _, later in group for b in later) / n,
                              'own_favourite_removed': sum(b == f for _, f, later in group for b in later) / n}
    return {'by_next_word': by_word, 'by_side_habit': by_habit}


# ---------------------------------------------------------------- the classifier's own probabilities

def chance_and_words(examples, scores, vocab, edges=10):
    """For every scored gap: the model's chance that something was removed, whether anything was,
    and whether the words it would name if forced to name some are exactly the removed ones."""
    nameable = np.array([i > 0 and not unit.endswith('|<unk>') for i, unit in enumerate(vocab)])
    chance, removed, exact = [], [], []
    for example, window in zip(examples, scores):
        shifted = window - window.max(axis=2, keepdims=True)
        probability = np.exp(shifted)
        probability /= probability.sum(axis=2, keepdims=True)
        n = len(example['words'])
        for i, gold in enumerate(example['gold']):
            if i == n and not example['score_end']:
                continue
            picks = [int(np.where(nameable, window[i, 0], -np.inf).argmax())]
            for row in window[i, 1:]:
                k = int(row.argmax())
                if k == 0:
                    break
                picks.append(k)
            words = [tasks.decode_unit(vocab[k], example['words'][i:i + 3]) for k in picks
                     if not vocab[k].endswith('|<unk>')]
            chance.append(1 - float(probability[i, 0, 0]))
            removed.append(bool(gold))
            exact.append(bool(gold) and [tuple(x) for x in gold] == [w for w in words if w])
    chance, removed, exact = np.array(chance), np.array(removed), np.array(exact)

    def summary(mask):
        return {'gaps': int(mask.sum()), 'mean_chance': float(chance[mask].mean()),
                'something_removed': float(removed[mask].mean()), 'exact_words': float(exact[mask].mean())}

    which = np.minimum((chance * edges).astype(int), edges - 1)
    return {'bins': [{'from': b / edges, 'to': (b + 1) / edges, **summary(which == b)}
                     for b in range(edges) if (which == b).any()],
            'above_half': summary(chance > 0.5) if (chance > 0.5).any() else None}


def load_sides(path):
    return list(read_jsonl(path))
