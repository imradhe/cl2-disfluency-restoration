import numpy as np

from disfluency import analysis, tasks
from tests.test_durations import SIDE


def test_side_gaps_follow_the_restoration_gaps():
    rows = analysis.side_gaps(SIDE, max_words=2)
    examples = tasks.restoration_examples(tasks.side_words(SIDE), 2)
    scored = [bool(g) for x in examples for i, g in enumerate(x['gold']) if i < len(x['words']) or x['score_end']]
    assert [removed for _, _, removed in rows] == scored


def test_chance_is_separate_from_naming_the_words():
    example = {'words': ['i', 'know'], 'score_end': True,
               'gold': [[('FILLER_HESITATION', 'um')], [], [('FILLER_HESITATION', 'uh')]]}
    vocab = ['<none>', 'FILLER_HESITATION|um', 'FILLER_HESITATION|<unk>']
    scores = np.full((3, tasks.SLOTS, 3), -9.0)
    scores[:, 1:, 0] = 9.0                       # one removed word at most
    scores[0, 0] = [0.0, 2.0, -9.0]              # likely removed, and "um" is right
    scores[1, 0] = [9.0, -9.0, -9.0]             # nothing removed
    scores[2, 0] = [0.0, 2.0, 3.0]               # likely removed, but the removed word was "uh"
    found = analysis.chance_and_words([example], [scores], vocab)
    assert found['above_half']['gaps'] == 2
    assert found['above_half']['something_removed'] == 1.0
    assert found['above_half']['exact_words'] == 0.5
