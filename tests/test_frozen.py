import numpy as np

from disfluency import durations, frozen, tasks_bert
from tests.test_durations import SIDE


def test_gap_rows_point_at_neighbouring_vectors():
    examples = durations.timed_examples(SIDE, max_words=2)
    vocab = tasks_bert.build_unit_vocab(examples, minimum=1)
    index = {u: i for i, u in enumerate(vocab)}
    timing = durations.Timing().fit(examples)
    gaps = frozen.Gaps(examples, index, timing, 'pause')
    assert list(frozen.offsets(examples)) == [0, 4, 7]       # [CLS] words [SEP] per window
    assert gaps.previous.tolist() == [0, 1, 2, 4, 5]
    assert gaps.sizes == [3, 2]
    assert gaps.extra.shape == (5, 1 + durations.WIDTH['pause'])
    assert frozen.Gaps(examples, index, timing, 'text').extra.shape == (5, 1)
    assert gaps.targets[2].tolist() == [-100] * 3            # trailing gap of a window that is not last
    assert vocab[gaps.targets[1, 0]] == 'FILLER_HESITATION|um'


def test_scores_come_back_one_array_per_window():
    examples = durations.timed_examples(SIDE, max_words=2)
    gaps = frozen.Gaps(examples, {'<none>': 0, 'FILLER_HESITATION|um': 1, 'FILLER_HESITATION|<unk>': 2},
                       durations.Timing().fit(examples), 'duration')
    vectors = np.random.default_rng(0).standard_normal((int(frozen.offsets(examples)[-1]), 8)).astype(np.float16)
    net = frozen.Classifier(8, gaps.extra.shape[1], 3 * 3, hidden=4)
    out = frozen.scores(net, gaps, vectors, 3, 'cpu')
    assert [x.shape for x in out] == [(3, 3, 3), (2, 3, 3)]
