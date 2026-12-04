from disfluency import tasks


def token(word, label, utt, cut='', kind='WORD'):
    return {'spoken': word, 'raw': word, 'label': label, 'utt': utt, 'cut': cut, 'kind': kind}


SIDE = {'conv': '4519', 'tokens': [
    token('uh-huh', 'FILLER_BACKCHANNEL', 'u1'),
    token('[noise]', 'NOISE', 'u2', kind='NOISE'),
    token('i', 'REPETITION', 'u2'), token('i', 'O', 'u2'),
    token('th', 'PARTIAL_WORD', 'u2', cut='end', kind='PARTIAL'), token('think', 'O', 'u2'),
    token('so', 'O', 'u2'), token('um', 'FILLER_HESITATION', 'u2'),
]}


def test_verbatim_keeps_cut_off_words_and_drops_noise():
    words = [w for w, _, _ in tasks.side_words(SIDE)]
    assert words == ['uh-huh', 'i', 'i', 'th-', 'think', 'so', 'um']


def test_cleaned_window_reveals_no_removed_utterance():
    example, = tasks.restoration_examples(tasks.side_words(SIDE))
    assert example['words'] == ['i', 'think', 'so']
    assert example['starts'] == [True, False, False]
    assert example['score_end']


def test_gold_units_rebuild_the_verbatim_transcript():
    words = tasks.side_words(SIDE)
    example, = tasks.restoration_examples(words)
    assert example['units'][0] == ['FILLER_BACKCHANNEL|uh-huh', 'REPETITION|=COPY0']
    assert example['units'][1] == ['PARTIAL_WORD|=PREFIX2']
    gaps = [[tasks.decode_unit(u, example['words'][i:i + 3]) for u in units]
            for i, units in enumerate(example['units'])]
    assert tasks.interleave(example['words'], gaps) == [w for w, _, _ in words]


def test_restoration_metrics_for_perfect_and_empty_predictions():
    examples = tasks.restoration_examples(tasks.side_words(SIDE))
    perfect = tasks.restoration_metrics(examples, [examples[0]['gold']])
    assert perfect['restored_typed']['f1'] == 1 and perfect['wer_restored'] == 0
    empty = tasks.restoration_metrics(examples, tasks.nothing(examples))
    assert empty['restored_typed']['f1'] == 0
    assert empty['wer_restored'] == empty['wer_cleaned'] == 4 / 7


def test_long_sides_are_windowed_without_losing_gaps():
    words = tasks.side_words(SIDE) * 20
    words = [(w, t, f'{u}-{i // 7}') for i, (w, t, u) in enumerate(words)]
    examples = tasks.restoration_examples(words, max_words=8)
    rebuilt = [w for ex in examples for w in tasks.interleave(ex['words'], ex['gold'])]
    assert rebuilt == [w for w, _, _ in words]
    assert all(len(ex['words']) <= 8 for ex in examples)
    assert [ex['score_end'] for ex in examples].count(True) == 1


def test_tagging_metrics_and_split():
    gold = [['O', 'REPETITION', 'REPETITION', 'O']]
    exact = tasks.tagging_metrics(gold, gold)
    assert exact['binary']['f1'] == 1 and exact['exact_span']['f1'] == 1
    half = tasks.tagging_metrics(gold, [['O', 'REPETITION', 'O', 'O']])
    assert half['binary']['recall'] == 0.5 and half['exact_span']['f1'] == 0
    assert [tasks.split_of(c) for c in ('2005', '4010', '4519', '4200')] == ['train', 'test', 'dev', 'train']


def test_fold_splits_keep_the_held_out_fold_out_of_training():
    groups = {str(c): c % 10 for c in range(2000, 2200)}
    seen = []
    for fold in range(10):
        split = tasks.fold_splits(groups, fold, dev_conversations=20)
        test = {c for c, v in split.items() if v == 'test'}
        assert test == {c for c, k in groups.items() if k == fold}
        assert sum(v == 'dev' for v in split.values()) == 20
        assert sum(v == 'train' for v in split.values()) == 200 - 20 - len(test)
        seen += sorted(test)
    assert sorted(seen) == sorted(groups)
