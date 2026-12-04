import numpy as np
import torch

from disfluency import frozen_tagging
from disfluency.tasks import CLASSES


def test_offsets_and_split_return_one_piece_per_window():
    examples = [{'words': ['a', 'b'], 'tags': ['O', 'O']}, {'words': ['c'], 'tags': ['O']}]
    assert frozen_tagging.word_offsets(examples).tolist() == [0, 2, 3]
    parts = frozen_tagging.split_windows(np.array([0, 1, 2]), examples)
    assert [p.tolist() for p in parts] == [[0, 1], [2]]


def test_tagger_gives_one_score_per_class_for_each_word():
    net = frozen_tagging.Tagger(8, hidden=4)
    out = net(torch.randn(5, 8))
    assert out.shape == (5, len(CLASSES))
    assert frozen_tagging.targets_of([{'tags': [CLASSES[0], CLASSES[1]]}],
                                     {c: i for i, c in enumerate(CLASSES)}).tolist() == [0, 1]
