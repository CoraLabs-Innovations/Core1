import unittest

from core1.experiment_022 import DECISIONS, ORDER, REPLAY_POOL, UPDATES, build, macro_f1, schedule, summarize


def rows(prefix, count):
    products = ('checking or savings account', 'credit card', 'money transfer')
    issues = (('managing an account', 'closing an account', 'unwanted charge', 'opening an account'),
              ('disputed purchase', 'card features or terms', 'closing an account', 'other'), ('fraud or scam', 'other'))
    return [{'complaint': f'{prefix} complaint {index}', 'complaint_id': f'{prefix}{index}', 'product': products[index % 3],
             'issue': issues[index % 3][index // 3 % len(issues[index % 3])], 'outcome': ('money back', 'explanation only')[index % 2]} for index in range(count)]


class Experiment022Tests(unittest.TestCase):
    def setUp(self):
        self.data = build(1, rows('train', 900) + [{**rows('train', 1)[0], 'complaint': 'TEST  complaint 0'}], rows('test', 300))

    def test_splits_are_disjoint_and_test_is_fixed(self):
        held_out = {row['text'].lower() for parts in self.data.values() for row in parts['test']}
        for name, parts in self.data.items():
            train, calibration = ({row['text'].lower() for row in parts[part]} for part in ('train', 'calibration'))
            self.assertFalse(train & calibration)
            self.assertFalse((train | calibration) & held_out)
            self.assertTrue(all(row['answer'] in DECISIONS[name]['choices'] for part in parts.values() for row in part))
        other = build(2, rows('train', 900), rows('test', 300))
        for name in ORDER:
            self.assertEqual(self.data[name]['test'], other[name]['test'])
            self.assertNotEqual(self.data[name]['train'], other[name]['train'])

    def test_schedule_replays_only_earlier_training_rows(self):
        self.assertEqual({name for name, _ in schedule(self.data, 'desk', 1, True)}, {'desk'})
        self.assertEqual({name for name, _ in schedule(self.data, 'refund', 1, False)}, {'refund'})
        steps = schedule(self.data, 'refund', 1, True)
        self.assertEqual(len(steps), UPDATES)
        old = [(name, row) for name, row in steps if name != 'refund']
        self.assertAlmostEqual(len(old) / UPDATES, 0.25, delta=0.06)
        self.assertTrue(all(row in self.data[name]['train'][:REPLAY_POOL] for name, row in old))
        self.assertEqual(steps, schedule(self.data, 'refund', 1, True))

    def test_summary_measures_forgetting(self):
        def records(correct):
            return [{'scores': [4.0, 0.0] if index < correct else [0.0, 4.0], 'gold': 0} for index in range(10)]
        log = [{'stage': 'desk', 'records': {'desk': {'calibration': records(9), 'test': records(9)}}},
               {'stage': 'refund', 'records': {'desk': {'calibration': records(6), 'test': records(6)}, 'refund': {'calibration': records(8), 'test': records(8)}}}]
        summary = summarize(log)
        self.assertAlmostEqual(summary['forgetting'], 0.3)
        self.assertAlmostEqual(summary['accuracy'], 0.7)

    def test_macro_f1(self):
        self.assertEqual(macro_f1([{'scores': [1, 0], 'gold': 0}, {'scores': [0, 1], 'gold': 1}]), 1)


if __name__ == '__main__':
    unittest.main()
