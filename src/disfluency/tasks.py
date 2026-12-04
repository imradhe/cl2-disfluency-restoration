"""The two project tasks on the labelled MS98 transcripts, text only.

Tagging      the verbatim transcript is given; predict the disfluency class of every word.
Restoration  the removable disfluencies are deleted; predict what was removed in front of
             every remaining word (type and word).

Labels are the project's own and are partly rule-derived (see README). Splits are by
conversation: test 4010-4153, dev 4519-4936, everything else train.
"""
import json
import random
from collections import Counter, defaultdict
from itertools import groupby

from .data import read_jsonl

CLASSES = ['O', 'FILLER_HESITATION', 'FILLER_BACKCHANNEL', 'FILLER_DM', 'REPETITION', 'REPAIR',
           'FALSE_START', 'PARTIAL_WORD', 'PROLONGATION', 'MISPRONUNCIATION']
REMOVABLE = set(CLASSES[1:8])
COPY_LABELS = {'REPETITION', 'REPAIR', 'FALSE_START'}
SLOTS = 3
NONE = '<none>'


# ---------------------------------------------------------------- data

def split_of(conv):
    c = int(conv)
    return 'test' if 4010 <= c <= 4153 else 'dev' if 4519 <= c <= 4936 else 'train'


def verbatim_word(token):
    """The word as a verbatim transcript writes it (cut-off words keep their hyphen)."""
    word = (token.get('spoken') or token['raw']).lower()
    cut = token.get('cut') or ''
    if cut in ('end', 'both') and not word.endswith('-'):
        word += '-'
    if cut in ('start', 'both') and not word.startswith('-'):
        word = '-' + word
    return word


def side_words(side):
    """(word, label, utterance id) for every spoken token of one speaker side."""
    return [(verbatim_word(t), t['label'], t['utt']) for t in side['tokens'] if t['kind'] != 'NOISE']


def pack(items, max_words):
    """Pack whole utterances into windows of at most max_words (long utterances are cut)."""
    out, current = [], []
    for _, group in groupby(items, key=lambda x: x[2]):
        utterance = list(group)
        for i in range(0, len(utterance), max_words):
            piece = utterance[i:i + max_words]
            if current and len(current) + len(piece) > max_words:
                out.append(current)
                current = []
            current.extend(piece)
    if current:
        out.append(current)
    return out


def _starts(window):
    return [i == 0 or window[i][2] != window[i - 1][2] for i in range(len(window))]


def tagging_examples(words, max_words=50):
    return [{'words': [w for w, _, _ in window], 'tags': [t for _, t, _ in window], 'starts': _starts(window)}
            for window in pack(words, max_words)]


def clean(words):
    """Delete removable tokens. gaps[i] holds what stood in front of kept word i; gaps[-1] trails."""
    kept, gaps, pending = [], [], []
    for word, label, utt in words:
        if label in REMOVABLE:
            pending.append((label, word))
        else:
            gaps.append(pending)
            pending = []
            kept.append((word, label, utt))
    gaps.append(pending)
    return kept, gaps


def encode_unit(label, word, following):
    """One removed token as a class. Copies and word prefixes generalise to unseen words."""
    if label in COPY_LABELS:
        for k, other in enumerate(following[:3]):
            if other == word:
                return f'{label}|=COPY{k}'
    if label == 'PARTIAL_WORD' and following and word.endswith('-'):
        stem = word[:-1]
        if 0 < len(stem) <= 4 and following[0].startswith(stem):
            return f'{label}|=PREFIX{len(stem)}'
    return f'{label}|{word}'


def decode_unit(unit, following):
    label, value = unit.split('|', 1)
    if value.startswith('=COPY'):
        k = int(value[5:])
        return (label, following[k]) if k < len(following) else None
    if value.startswith('=PREFIX'):
        return (label, following[0][:int(value[7:])] + '-') if following else None
    return label, value


def restoration_examples(words, max_words=50):
    """Windows over the *cleaned* side, so window edges reveal nothing about removed material.

    Position i < n is the gap in front of word i; position n is the gap after the window's last
    word and is only scored in the last window of a side (elsewhere it belongs to the next one).
    Utterances that consist only of removed words leave no boundary behind.
    """
    kept, gaps = clean(words)
    windows = pack(kept, max_words) or [[]]
    out, offset = [], 0
    for number, window in enumerate(windows):
        n = len(window)
        last = number == len(windows) - 1
        local = [w for w, _, _ in window]
        gold = [gaps[offset + i] for i in range(n)] + [gaps[offset + n] if last else []]
        units = [[encode_unit(label, word, local[i:i + 3]) for label, word in gap] for i, gap in enumerate(gold)]
        out.append({'words': local, 'starts': _starts(window), 'gold': gold, 'units': units, 'score_end': last})
        offset += n
    return out


def load_split(path, builder, max_words=50, limit_sides=None):
    data = {'train': [], 'dev': [], 'test': []}
    counts = Counter()
    for side in read_jsonl(path):
        split = split_of(side['conv'])
        if limit_sides and counts[split] >= limit_sides:
            continue
        counts[split] += 1
        data[split].extend(builder(side_words(side), max_words))
    return data


def fold_splits(groups, fold, dev_conversations=100, seed=42):
    """conversation -> split for one cross-validation fold.

    groups maps every conversation to its fold. The held-out fold is the test set; a seeded sample of
    the remaining conversations is kept out of training for tuning; all others are trained on.
    """
    others = sorted(c for c, k in groups.items() if k != fold)
    if len(others) == len(groups):
        raise ValueError(f'No conversations in fold {fold}')
    dev = set(random.Random(seed + fold).sample(others, min(dev_conversations, len(others) // 2)))
    return {c: 'test' if k == fold else 'dev' if c in dev else 'train' for c, k in groups.items()}


def load_assigned(path, builder, assignment, max_words=50):
    """Like load_split, but with an explicit conversation -> split map."""
    data = {'train': [], 'dev': [], 'test': []}
    for side in read_jsonl(path):
        data[assignment[str(side['conv'])]].extend(builder(side_words(side), max_words))
    return data


# ---------------------------------------------------------------- metrics

def prf(tp, predicted, gold):
    p = tp / predicted if predicted else 0.0
    r = tp / gold if gold else 0.0
    return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r) if p + r else 0.0,
            'support': gold, 'predicted': predicted}


def _runs(tags):
    found, i = set(), 0
    for tag, group in groupby(tags):
        n = len(list(group))
        if tag != 'O':
            found.add((i, i + n, tag))
        i += n
    return found


def tagging_metrics(gold, predicted):
    tp, np_, ng = Counter(), Counter(), Counter()
    binary = [0, 0, 0]
    span = [0, 0, 0]
    correct = total = 0
    for g, p in zip(gold, predicted):
        if len(g) != len(p):
            raise ValueError('Tag sequences differ in length')
        for a, b in zip(g, p):
            ng[a] += 1
            np_[b] += 1
            tp[a] += a == b
            correct += a == b
            total += 1
            binary[0] += a != 'O' and b != 'O'
            binary[1] += b != 'O'
            binary[2] += a != 'O'
        gs, ps = _runs(g), _runs(p)
        span[0] += len(gs & ps)
        span[1] += len(ps)
        span[2] += len(gs)
    per_class = {c: prf(tp[c], np_[c], ng[c]) for c in CLASSES}
    present = [c for c in CLASSES if ng[c]]
    return {'tokens': total, 'accuracy': correct / max(1, total),
            'macro_f1': sum(per_class[c]['f1'] for c in present) / max(1, len(present)),
            'disfluency_macro_f1': sum(per_class[c]['f1'] for c in present if c != 'O') / max(1, len(present) - 1),
            'binary': prf(*binary), 'exact_span': prf(*span), 'per_class': per_class}


def interleave(words, gaps):
    out = []
    for i, gap in enumerate(gaps):
        out.extend(word for _, word in gap)
        if i < len(words):
            out.append(words[i])
    return out


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def restoration_metrics(examples, predictions):
    slot, exact, word, typed = [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]
    by_label = defaultdict(lambda: [0, 0, 0])
    errors_clean = errors_restored = verbatim = 0
    for example, guess in zip(examples, predictions):
        n = len(example['words'])
        guess = [list(map(tuple, gap)) for gap in guess]
        if not example['score_end']:
            guess[n] = []
        for gold_gap, pred_gap in zip(example['gold'], guess):
            gold_gap = list(map(tuple, gold_gap))
            slot[0] += bool(gold_gap) and bool(pred_gap)
            slot[1] += bool(pred_gap)
            slot[2] += bool(gold_gap)
            same = bool(gold_gap) and gold_gap == pred_gap
            exact[0] += same
            exact[1] += bool(pred_gap)
            exact[2] += bool(gold_gap)
            g_words, p_words = Counter(w for _, w in gold_gap), Counter(w for _, w in pred_gap)
            word[0] += sum((g_words & p_words).values())
            word[1] += len(pred_gap)
            word[2] += len(gold_gap)
            g_typed, p_typed = Counter(gold_gap), Counter(pred_gap)
            hit = g_typed & p_typed
            typed[0] += sum(hit.values())
            typed[1] += len(pred_gap)
            typed[2] += len(gold_gap)
            for key, count in hit.items():
                by_label[key[0]][0] += count
            for label, _ in pred_gap:
                by_label[label][1] += 1
            for label, _ in gold_gap:
                by_label[label][2] += 1
        reference = interleave(example['words'], example['gold'])
        restored = interleave(example['words'], guess)
        verbatim += len(reference)
        errors_clean += len(reference) - n
        errors_restored += edit_distance(reference, restored) if restored != reference else 0
    return {'gap_detection': prf(*slot), 'exact_gap': prf(*exact), 'restored_word': prf(*word),
            'restored_typed': prf(*typed),
            'per_class': {c: prf(*by_label[c]) for c in CLASSES if c in REMOVABLE},
            'wer_cleaned': errors_clean / max(1, verbatim), 'wer_restored': errors_restored / max(1, verbatim)}


# ---------------------------------------------------------------- tagging baselines

HESITATIONS = {'uh', 'um', 'ah', 'hm', 'huh', 'eh', 'er', 'hmm', 'mm', 'umm', 'uhh', 'ugh', 'ooh', 'ohh', 'uh-oh'}
BACKCHANNELS = {'uh-huh', 'um-hum', 'huh-uh', 'hum-um'}


def rule_tags(example):
    """Text-only lexical rules: no pauses, durations or training."""
    words = example['words']
    tags = ['O'] * len(words)
    for i, w in enumerate(words):
        if w in BACKCHANNELS:
            tags[i] = 'FILLER_BACKCHANNEL'
        elif w in HESITATIONS:
            tags[i] = 'FILLER_HESITATION'
        elif w.endswith('-') or w.startswith('-'):
            tags[i] = 'PARTIAL_WORD'
    for i in range(len(words) - 1):
        if tags[i] == 'O' and words[i] == words[i + 1]:
            tags[i] = 'REPETITION'
        if (words[i], words[i + 1]) in {('you', 'know'), ('i', 'mean')}:
            tags[i] = tags[i + 1] = 'FILLER_DM'
    return tags


def tag_features(example):
    words, starts = example['words'], example['starts']
    n = len(words)
    boundaries = [i for i in range(n) if starts[i]] + [n]
    length = {}
    for a, b in zip(boundaries, boundaries[1:]):
        for i in range(a, b):
            length[i] = (b - a, i == a, i == b - 1)

    def at(i):
        return words[i] if 0 <= i < n else '<pad>'

    rows = []
    for i in range(n):
        w, p1, p2, n1, n2 = at(i), at(i - 1), at(i - 2), at(i + 1), at(i + 2)
        size, first, final = length[i]
        feats = [f'w={w}', f'p1={p1}', f'p2={p2}', f'n1={n1}', f'n2={n2}', f'p1w={p1}_{w}', f'wn1={w}_{n1}',
                 f'len={min(size, 6)}', f'wlen={w}_{min(size, 4)}']
        if first:
            feats += ['first', f'first={w}']
        if final:
            feats += ['final', f'final={w}']
        for name, same in (('eq_n1', w == n1), ('eq_n2', w == n2), ('eq_n3', w == at(i + 3)), ('eq_p1', w == p1),
                           ('eq_p2', w == p2), ('bi_rep', (w, n1) == (n2, at(i + 3))),
                           ('bi_rep2', (p1, w) == (n1, n2)), ('tri_rep', (w, n1, n2) == (at(i + 3), at(i + 4), at(i + 5)))):
            if same:
                feats += [name, f'{name}={w}']
        if w.endswith('-') or w.startswith('-'):
            feats.append('cut')
        if n1.endswith('-'):
            feats.append('next_cut')
        rows.append(feats)
    return rows


def gap_features(example):
    words, starts = example['words'], example['starts']
    n = len(words)

    def at(i):
        return words[i] if 0 <= i < n else '<pad>'

    rows = []
    for i in range(n + 1):
        first = i < n and starts[i]
        a, b, c, d, e = at(i - 2), at(i - 1), at(i), at(i + 1), at(i + 2)
        rows.append([f'p2={a}', f'p1={b}', f'n0={c}', f'n1={d}', f'n2={e}', f'p1n0={b}_{c}', f'n0n1={c}_{d}',
                     f'start={first}', f'startn0={first}_{c}', f'startp1={first}_{b}', f'end={i == n}'])
    return rows


def _linear(train_rows, train_labels, epochs, seed=42):
    import numpy as np
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import SGDClassifier

    hasher = FeatureHasher(n_features=2 ** 20, input_type='string', alternate_sign=False)
    classes = np.array(sorted(set(train_labels)))
    labels = np.asarray(train_labels)
    matrix = hasher.transform(train_rows)          # accepts a generator
    model = SGDClassifier(loss='log_loss', alpha=1e-6, average=True, random_state=seed, learning_rate='optimal')
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(matrix.shape[0])
        for a in range(0, len(order), 100_000):
            chunk = order[a:a + 100_000]
            model.partial_fit(matrix[chunk], labels[chunk], classes=classes)
    return hasher, model


def run_linear_tagger(data, epochs=3):
    labels = [t for ex in data['train'] for t in ex['tags']]
    hasher, model = _linear((r for ex in data['train'] for r in tag_features(ex)), labels, epochs)
    out = {}
    for split in ('dev', 'test'):
        flat = model.predict(hasher.transform(r for ex in data[split] for r in tag_features(ex)))
        predicted, offset = [], 0
        for ex in data[split]:
            n = len(ex['words'])
            predicted.append(list(flat[offset:offset + n]))
            offset += n
        out[split] = tagging_metrics([ex['tags'] for ex in data[split]], predicted)
    return out


# ---------------------------------------------------------------- restoration baselines

def nothing(examples):
    return [[[] for _ in range(len(ex['words']) + 1)] for ex in examples]


class FrequencyRestorer:
    """P(something missing | next word, utterance start) and the most frequent filling."""

    def fit(self, examples):
        total, filled, content = Counter(), Counter(), defaultdict(Counter)
        for ex in examples:
            for i, units in enumerate(ex['units']):
                if i == len(ex['words']) and not ex['score_end']:
                    continue
                key = self._key(ex, i)
                total[key] += 1
                if units:
                    filled[key] += 1
                    content[key][tuple(units[:SLOTS])] += 1
        self.table = {k: (filled[k] / total[k], content[k].most_common(1)[0][0]) for k in total if filled[k]}
        return self

    @staticmethod
    def _key(ex, i):
        n = len(ex['words'])
        return (ex['words'][i] if i < n else '<end>'), (i < n and ex['starts'][i])

    def predict(self, examples, threshold):
        out = []
        for ex in examples:
            gaps = []
            for i in range(len(ex['words']) + 1):
                probability, units = self.table.get(self._key(ex, i), (0.0, ()))
                decoded = [decode_unit(u, ex['words'][i:i + 3]) for u in units] if probability > threshold else []
                gaps.append([d for d in decoded if d])
            out.append(gaps)
        return out


def run_linear_restorer(data, epochs=2):
    """Linear model picks whether and which type; the word is the commonest one for (type, next word)."""
    import numpy as np

    def positions(ex):
        return len(ex['words']) + (1 if ex['score_end'] else 0)

    labels = []
    by_pair, by_label = defaultdict(Counter), defaultdict(Counter)
    for ex in data['train']:
        for i in range(positions(ex)):
            units = ex['units'][i]
            labels.append(units[0].split('|')[0] if units else NONE)
            if units:
                label = labels[-1]
                following = ex['words'][i] if i < len(ex['words']) else '<end>'
                by_pair[label, following][units[0]] += 1
                by_label[label][units[0]] += 1
    rows = (r for ex in data['train'] for r in gap_features(ex)[:positions(ex)])
    hasher, model = _linear(rows, labels, epochs)
    classes = list(model.classes_)
    none = classes.index(NONE)
    scores = {}
    for split in ('dev', 'test'):
        scores[split] = model.predict_proba(hasher.transform(r for ex in data[split] for r in gap_features(ex)))

    def decode(split, bias):
        out, offset = [], 0
        probabilities = scores[split]
        for ex in data[split]:
            gaps = []
            for i in range(len(ex['words']) + 1):
                p = probabilities[offset + i].copy()
                p[none] *= bias
                k = int(np.argmax(p))
                gap = []
                if k != none:
                    label = classes[k]
                    following = ex['words'][i] if i < len(ex['words']) else '<end>'
                    unit = (by_pair.get((label, following)) or by_label[label]).most_common(1)[0][0]
                    decoded = decode_unit(unit, ex['words'][i:i + 3])
                    gap = [decoded] if decoded else []
                gaps.append(gap)
            offset += len(ex['words']) + 1
            out.append(gaps)
        return out

    return decode


def tune(examples, decode, values):
    """Pick the decoding setting with the best typed restored-token F1 (development split only)."""
    trials = []
    for value in values:
        metrics = restoration_metrics(examples, decode(value))
        trials.append((metrics['restored_typed']['f1'], value, metrics))
    best = max(trials, key=lambda t: t[0])
    return best[1], [{'setting': v, 'typed_f1': f, 'gap_f1': m['gap_detection']['f1'],
                      'wer_restored': m['wer_restored']} for f, v, m in trials]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
