import subprocess
import sys
import unittest

from core1.runtime import ROOT

CODE = """
import numpy as np
from core1 import experiment_026 as change
from tests.test_experiment_026 import fake
from core1 import experiment_027 as again
change.load = lambda name: fake(name, 60)
found = again.practice_rounds(32, 1)
assert change.practice_rounds is again.practice_rounds and change.OUT.name == '027'
assert not set(change.PRACTICE) & set(change.FINAL)
assert len(found) == 32 and {cases.name for cases, _ in found} == {'clinc', 'banking', 'abcd', 'ledgar'}
for cases, item in found:
    used = {int(cases.kind[row]) for row in item['stored'] + item['reviewed'] + item['asked']}
    assert not used & set(change.held_back(cases))
"""


SAME = """
from unittest import mock
from core1 import experiment_026 as change
old = change.Reader
from core1 import experiment_027 as again
from tests import test_experiment_026 as base
def train(kind, room):
    base.ReaderTest.setUpClass()
    reader, again.ROOM = base.ReaderTest.reader, room
    with mock.patch('builtins.print'):
        return kind.learn(reader, [(base.ReaderTest.cases, item) for item in base.ReaderTest.items] * 3)
first, second = train(old, 0), train(again.Reader, 1)
assert max(abs(a - b) for a, b in zip(first, second)) < 2e-3, (first, second)
"""


class MorePracticeTest(unittest.TestCase):
    def test_practice_uses_four_datasets_and_never_their_held_back_kinds(self):  # Its own process, because it changes 026's settings.
        done = subprocess.run([sys.executable, '-W', 'ignore', '-c', CODE], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])

    def test_smaller_groups_train_the_same(self):
        done = subprocess.run([sys.executable, '-W', 'ignore', '-c', SAME], cwd=ROOT, capture_output=True, text=True)
        if 'SkipTest' in done.stderr:
            self.skipTest('No local model tools')
        self.assertEqual(done.returncode, 0, done.stderr[-800:])


if __name__ == '__main__':
    unittest.main()
