import unittest

from core1 import experiment_026 as change
from core1 import experiment_028 as row
from tests.test_experiment_026 import fake


class ChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = fake('clinc')
        cls.plan = row.chain(cls.cases, 1)

    def test_each_change_moves_one_kind_and_cases_are_never_shared(self):
        plan = self.plan
        self.assertEqual(len(plan['rules']), row.STEPS + 1)
        for before, after in zip(plan['rules'], plan['rules'][1:]):
            self.assertEqual(sum(before[kind] != after[kind] for kind in before), 1)
        parts = [plan['stored'], plan['scored'], *plan['reviewed']]
        self.assertEqual(len({case for part in parts for case in part}), sum(map(len, parts)))

    def test_a_perfect_method_stays_perfect_and_doing_nothing_decays(self):
        truth = iter(self.plan['rules'][1:])

        def perfect(item):
            rule = next(truth)
            return [rule[int(self.cases.kind[case])] for case in item['asked']]

        self.assertEqual([line['all'] for line in row.follow(self.cases, self.plan, perfect, True)][1:], [100] * row.STEPS)
        still = row.follow(self.cases, self.plan, lambda item: item['asked_old'], False)
        self.assertLess(still[-1]['all'], still[0]['all'])

    def test_a_simple_method_runs(self):
        found = row.follow(self.cases, self.plan, lambda item: change.nearest_correction(self.cases, item)['0/0.5'], True)
        self.assertEqual(len(found), row.STEPS + 1)


if __name__ == '__main__':
    unittest.main()
