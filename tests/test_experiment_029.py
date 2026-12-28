import asyncio
import json
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from core1 import changing_world as world
from core1 import experiment_029 as study
from tests.test_changing_world import PACK


class Fake:
    """Stands in for a served model: right most of the time, in either way of answering."""
    share = 0.9

    def __init__(self, *a, **k):
        self.used = [0, 0, 0]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        pass


class DoubleCheckTest(unittest.TestCase):
    def run_with(self, then, share, readers=None, extra=()):
        told = [dict(world.history(PACK, 80, s, extra=.2), index=s) for s in range(4)]
        for h in told:
            for i, e in enumerate(h['events']):
                e['message'] = f"{i}. {e['plain']}"
        rng = random.Random(0)

        async def update(c, a, h, w, message, seed=0, how=None, practised=None, heat=None):
            e = next(e for e in h['events'] if e['message'] == message)
            new = world.State.read(w.text(), h['slots'])
            if rng.random() < share:
                new.run(e['ops'])
            else:
                s = rng.choice(list(h['slots'])); new.now[s] = world.World(PACK, rng).fresh(h['slots'][s], new.now[s])
            return new, '', []

        with tempfile.TemporaryDirectory() as d, mock.patch.object(study, 'Client', Fake), mock.patch.object(study, 'update', update), mock.patch.object(study, 'OUT', Path(d)), mock.patch('builtins.print'):
            (Path(d) / 'told.json').write_text(json.dumps(told))
            asyncio.run((study.panel if readers else study.double)(Namespace(data='told.json', out='o.json', first=0, count=4, steps=80, width=4, think='off', tokens=10, family='qwen', ports=[1, 2], then=then, readers=readers, extra_readers=extra)))
            return json.loads((Path(d) / 'o.json').read_text())

    def test_perfect_answers_keep_a_perfect_record(self):
        rows = self.run_with('first', 1.0)
        self.assertTrue(all(r['accuracy']['80'] == 1 and r['unsure'] == 0 and r['slips'] == 0 for r in rows))

    def test_asking_when_two_ways_differ_keeps_the_record_right(self):
        rows = self.run_with('person', 0.9); plain = self.run_with('first', 0.9)
        self.assertGreater(sum(r['unsure'] for r in rows), 20)
        mean = lambda rs: sum(r['accuracy']['80'] for r in rs) / len(rs)  # noqa: E731
        self.assertGreater(mean(rows), 0.97); self.assertGreater(mean(rows), mean(plain))

    def test_readers_who_check_each_other_beat_one_reader(self):
        cast = ['core,edit,1', 'core,operations,2', 'big,operations,3']; mean = lambda rs: sum(r['accuracy']['80'] for r in rs) / len(rs)  # noqa: E731
        self.assertTrue(all(r['accuracy']['80'] == 1 and r['unsure'] == 0 for r in self.run_with('person', 1.0, cast)))
        self.assertGreater(mean(self.run_with('person', 0.9, cast)), 0.98)
        self.assertGreater(mean(self.run_with('more', 0.9, cast, ['big,edit,3', 'big,operations,3'])), mean(self.run_with('first', 0.9)))


if __name__ == "__main__":
    unittest.main()
