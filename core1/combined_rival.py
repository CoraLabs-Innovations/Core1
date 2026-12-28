"""A tougher rival, added after experiment 026 and before any score of 027 was seen: three rivals decide together.

Gemma 12B with everything in its prompt, the same with its own guess of the rule, and the practised scorer. The saved
answers show at which bias each one lets go of the old answer; that is its evidence for the new answer. The three are
added up with weights 0 to 2, and weights and bias are chosen on held-back kinds like every other setting.
Use: python -m core1.combined_rival <026|027> <held|final> ...
"""

import itertools
import json
import sys

import numpy as np

PARTS, LABEL = ('untrained-12b', 'untrained-12b-guess', 'practised-scorer'), 'three-together'
WEIGHTS = [weights for weights in itertools.product((0, 1, 2), repeat=len(PARTS)) if 1 in weights]


def evidence(line, old, grid, teams=4):
    """One method's scores against the old answer (0), read back from its answers at every bias."""
    table, old = np.array([line[str(bias)] for bias in grid]), np.array(old)
    other = table[0]
    kept = table == old
    turn = np.where(kept.any(0), np.array(grid)[kept.argmax(0)] - 0.25, grid[-1] + 0.25)
    scores = np.repeat(np.minimum(turn, 0)[:, None] - 0.25, teams, 1).astype(float)  # Teams it did not name score below the one it did name.
    rows = np.arange(len(old))
    scores[rows, other] = turn
    scores[rows, old] = 0
    return scores


def together(lines, old, change):
    parts, found = [evidence(line, old, change.BIAS) for line in lines], {}
    for weights in WEIGHTS:
        scores = sum(weight * part for weight, part in zip(weights, parts))
        found.update({'/'.join(map(str, weights)) + '/' + bias: answers for bias, answers in change.biased(scores, old, change.BIAS).items()})
    return found


def main():
    from . import experiment_026 as change
    if sys.argv[1] == '027':
        from . import experiment_027  # noqa: F401  Switches the datasets and the folder.
    for area in sys.argv[2:]:
        for review in ('random', 'chosen'):
            saved = [json.loads((change.OUT / 'answers' / f'{area}-{review}-{part}.json').read_text())['answers'] for part in PARTS]
            change.write(LABEL, area, review, {name: [together([part[name][at] for part in saved], item['asked_old'], change) for at, item in enumerate(items)]
                                               for name, (_, items) in change.exam(area, review).items()})
            print(LABEL, area, review, flush=True)


if __name__ == '__main__':
    main()
