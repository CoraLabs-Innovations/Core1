import argparse
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core1 import experiment_030 as x3, experiment_032 as x5
from core1.changing_world import same
from tests.test_experiment_031 import history


class FakeBook:
    """Reads the same expression every time and knows the cases it is given."""
    def __init__(self, read, cases=0, chosen=None):
        self.read, self.cases, self.waved, self.n = read, {"gravy": [1] * cases} if cases else {}, [], cases; self.way = argparse.Namespace(choose=lambda d: "k"); self.chosen = chosen

    async def names(self, w, message):
        return self.read

    async def look(self, expression, w, args):
        return dict(cases=self.n), {"k": self.chosen}


class Repairs(unittest.TestCase):
    def setUp(self):
        self.h = history(); self.w = x3.place(self.h, self.h["start"]); self.lamp = next(p for p in self.w.people.values() if p != self.w.now["brass lamp"]); self.message = "hello"

    def record(self, line):
        new = x3.place(self.h, self.w.text()); self.assertFalse(new.run(line)); return new

    def go(self, book, sure, own=None, pair=None, first=.75):
        own = own or self.record(f"set brass lamp = {self.lamp}"); key = x3.e29.key(own); before = self.w.now["brass lamp"]

        async def vote(*_):
            return {key: [sure, own, "", []]}, []
        x5.PAIR.clear(); x5.PAIR[x5.name_of(self.h["setting"], self.w, self.message)] = pair or ["ask", "ask"]
        with mock.patch.object(x3, "vote", vote):
            return asyncio.run(x5.one_message(None, book, ("vote", "operations", "1", "45"), self.h, self.w, self.message, [], first))[:2] + (own, before)

    def test_the_pair_settles_a_doubt_only_when_it_agrees(self):
        same_ = [f"brass lamp: {self.lamp} | before: {self.w.now['brass lamp']}", f"set brass lamp = {self.lamp}"]
        new, see, own, _ = self.go(FakeBook(None), .2, pair=same_); self.assertTrue(new is not None and same(new, own)); self.assertTrue(see["pair"])
        self.assertIsNone(self.go(FakeBook(None), .2, pair=[same_[0], "ask"])[0])               # one of the two is unsure
        self.assertIsNone(self.go(FakeBook(None), .2, pair=[same_[0], "set wicks = 3"])[0])     # they differ
        self.assertIsNone(self.go(FakeBook(None), -.1, pair=same_)[0])                           # the direct versions have more weight behind other records
        self.assertIsNotNone(self.go(FakeBook(None), .6)[0])                                     # the direct versions are sure on their own

    def test_a_waved_through_expression_is_asked_about_the_second_time(self):
        book = FakeBook(("argued gravy", {"x": "rope"})); new, see, _, _ = self.go(book, .99); self.assertIsNotNone(new); self.assertEqual(see["how"], "first"); self.assertEqual(book.waved, ["argued gravy"])
        book.read = ("gravy", {"x": "flag"}); new, see, _, _ = self.go(book, .99); self.assertIsNone(new); self.assertTrue(see["heard"])
        other = FakeBook(("penguin", {"x": "rope"})); other.waved = ["gravy"]; self.assertIsNotNone(self.go(other, .99)[0]); self.assertIsNone(self.go(FakeBook(("gravy", {})), .5)[0])

    def test_one_answer_is_never_enough(self):
        done = self.record(f"set brass lamp = {self.lamp}"); self.assertIsNone(self.go(FakeBook(("gravy", {}), 1, done), .99)[0]); self.assertIs(self.go(FakeBook(("gravy", {}), 2, done), 0)[0], done)

    def test_expressions_that_are_alike(self):
        self.assertTrue(x5.alike("argued gravy", "gravy")); self.assertTrue(x5.alike("brass parrots", "brass parrot")); self.assertFalse(x5.alike("wooden comet", "brass parrot"))


class Ordinary(unittest.TestCase):
    def test_words_heard_twice_in_a_workplace_lead_to_a_question(self):
        rows = [dict(history=h, at=t, said=said, see=dict(how=how, read=read and [read, {}])) for h, t, said, how, read in ((0, 9, "right", "first", "dock"), (0, 3, "wrong", "first", "the dock"), (0, 5, "right", "direct", None), (1, 1, "right", "first", "dock"), (1, 4, "ask", "first", "float"), (1, 7, "right", "first", "float"))]

        async def before(a):
            x3.save(a.out, rows)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(x3, "OUT", Path(t)), mock.patch.object(x5.x4, "ordinary", before), mock.patch.object(x5, "begin", lambda a: None):
            asyncio.run(x5.ordinary(argparse.Namespace(out="o", blind=True))); self.assertEqual([(r["history"], r["at"], r["said"]) for r in x3.load("o")], [(0, 3, "wrong"), (0, 5, "right"), (0, 9, "ask"), (1, 1, "right"), (1, 4, "ask"), (1, 7, "right")])


if __name__ == "__main__":
    unittest.main()
