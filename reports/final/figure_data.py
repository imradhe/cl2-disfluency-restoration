"""Write the data files behind the two figures from results/analysis/."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results' / 'analysis'

chances = json.loads((RESULTS / 'classifier_chances.json').read_text())
for name in ('text', 'pause'):
    lines = ['chance removed exact']
    lines += [f"{100 * b['mean_chance']:.1f} {100 * b['something_removed']:.1f} {100 * b['exact_words']:.1f}"
              for b in chances[name]['bins'] if b['gaps'] >= 100]
    (HERE / f'chance_{name}.dat').write_text('\n'.join(lines) + '\n')

spread = json.loads((RESULTS / 'analysis.json').read_text())['test_time_between_words']
lines = ['bin kept removed']
lines += [f'{i} {100 * a:.1f} {100 * b:.1f}' for i, (a, b) in enumerate(zip(
    spread['inside_nothing_removed']['shares'], spread['inside_something_removed']['shares']))]
(HERE / 'pauses.dat').write_text('\n'.join(lines) + '\n')
