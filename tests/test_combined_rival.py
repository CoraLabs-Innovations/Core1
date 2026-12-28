import unittest

import numpy as np

from core1 import combined_rival as rival
from core1 import experiment_026 as change


class CombinedRivalTest(unittest.TestCase):
    def test_evidence_is_read_back_from_the_saved_answers(self):
        rng = np.random.default_rng(0)
        scores, old = rng.normal(0, 2, (200, 4)), rng.integers(0, 4, 200)
        line = change.biased(scores, old, change.BIAS)
        self.assertEqual(change.biased(rival.evidence(line, old, change.BIAS), old, change.BIAS), line)
        found = rival.together([line, line, line], old, change)
        self.assertEqual(found['1/0/0/0.0'], line['0.0'])
        self.assertEqual(found['0/2/1/0.0'], line['0.0'])


if __name__ == '__main__':
    unittest.main()
