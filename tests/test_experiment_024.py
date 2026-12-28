import unittest
from unittest import mock

from core1 import experiment_024 as memory


class Fake:
    """Stands in for the model: its one weight counts the examples it has seen."""

    def __init__(self):
        self.value, self.seen, self.targets = 0.0, [], []

    def snapshot(self):
        return self.value

    def restore(self, stored, part=1.0):
        self.value += (stored - self.value) * part

    def learn(self, steps, targets):
        self.value += len(steps)
        self.seen.append(steps)
        self.targets.append(dict(targets))

    def score(self, name, rows):
        return [{'scores': [-self.value - 1.0] + [-2.0] * (len(row['choices']) - 1), 'gold': 0} for row in rows]


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.data = {name: {part: [{'id': f'{name}-{part}-{index}', 'text': 'x', 'answer': memory.DECISIONS[name]['choices'][0], 'choices': memory.DECISIONS[name]['choices']} for index in range(size)]
                            for part, size in (('train', 40), ('calibration', 5), ('test', 5))} for name in memory.ORDER}

    def go(self, method):
        core = Fake()
        with mock.patch('builtins.print'):
            return core, memory.run(core, self.data, 1, memory.METHODS[method], None)

    def test_share_of_old_examples(self):
        for method, share in (('replay', 0.25), ('distill', 0.5), ('separate', 0.0)):
            core, _ = self.go(method)
            self.assertFalse(any(old for _, _, old in core.seen[0]))
            self.assertAlmostEqual(sum(old for _, _, old in core.seen[3]) / len(core.seen[3]), share, delta=0.02)

    def test_own_answers_are_only_kept_for_earlier_decisions(self):
        core, _ = self.go('distill')
        self.assertEqual([{name for name, _ in targets} for targets in core.targets], [set(memory.ORDER[:index]) for index in range(5)])
        old = {(name, row['id']) for steps in core.seen for name, row, flag in steps if flag}
        self.assertTrue(old <= set(core.targets[-1]))

    def test_average_and_separate_use_stored_adapters(self):
        core, _ = self.go('average')
        self.assertLess(core.value, sum(map(len, core.seen)))
        core, result = self.go('separate')
        self.assertEqual(core.value, 40)
        self.assertEqual(set(result['log'][-1]['records']), set(memory.ORDER))

    def test_no_training_uses_held_out_rows(self):
        for method in memory.METHODS:
            core, _ = self.go(method)
            self.assertTrue(all('-train-' in row['id'] for steps in core.seen for _, row, _ in steps))


if __name__ == '__main__':
    unittest.main()
