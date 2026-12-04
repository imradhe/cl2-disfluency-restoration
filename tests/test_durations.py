import numpy as np

from disfluency import durations


def token(word, label, start, end, utt='u1', kind='WORD'):
    return {'spoken': word, 'raw': word, 'label': label, 'utt': utt, 'cut': '', 'kind': kind,
            'start': start, 'end': end}


SIDE = {'conv': '2001', 'tokens': [
    token('i', 'O', 0.0, 0.2),
    token('um', 'FILLER_HESITATION', 0.2, 0.8),
    token('[noise]', 'NOISE', 0.8, 0.9, kind='NOISE'),
    token('think', 'O', 0.9, 1.2),
    token('so', 'O', 1.2, 1.4, utt='u2'),
]}


def test_times_follow_the_cleaned_words_across_windows():
    examples = durations.timed_examples(SIDE, max_words=2)
    assert [e['words'] for e in examples] == [['i', 'think'], ['so']]
    assert examples[0]['times'] == [(0.0, 0.2), (0.9, 1.2)]
    assert examples[0]['before'] is None
    assert examples[1]['before'] == ('think', (0.9, 1.2))


def test_duration_inputs_do_not_see_the_time_left_by_a_removed_word():
    moved = {'conv': '2001', 'tokens': [dict(t) for t in SIDE['tokens']]}
    for t in moved['tokens'][3:]:                       # shift everything after the removed word
        t['start'] += 5.0
        t['end'] += 5.0
    before, after = durations.timed_examples(SIDE)[0], durations.timed_examples(moved)[0]
    timing = durations.Timing().fit([before])
    assert np.allclose(timing(before, 'duration'), timing(after, 'duration'), atol=1e-5)
    assert not np.allclose(timing(before, 'pause'), timing(after, 'pause'))


def test_feature_rows_cover_every_gap():
    example, = durations.timed_examples(SIDE)
    timing = durations.Timing().fit([example])
    rows = timing(example, 'pause')
    assert rows.shape == (len(example['words']) + 1, durations.WIDTH['pause'])
    assert rows[0, 3] == 0 and rows[0, 8] == 1          # nothing before the first word
    assert rows[1, 0] == 1 and rows[1, 3] == 1 and rows[1, 7] == 1
    assert rows[-1, 0] == 0 and rows[-1, 3] == 1 and rows[-1, 8] == 1


def test_scaling_is_learned_from_the_given_examples_only():
    example, = durations.timed_examples(SIDE)
    timing = durations.Timing().fit([example])
    usual = dict(timing.usual)
    longer = dict(example, times=[(0.0, 99.0)] * len(example['words']))
    timing(longer, 'duration')
    assert timing.usual == usual
