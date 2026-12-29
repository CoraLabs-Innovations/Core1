import argparse
import asyncio
import unittest
from unittest import mock

from core1 import experiment_030 as x3, experiment_032 as x5, experiment_033 as x6, experiment_033_count as c33
from core1.changing_world import same
from tests.test_experiment_031 import history


class TwoMemories(unittest.TestCase):
    def setUp(self):
        self.h = history(); self.w = x3.place(self.h, self.h["start"]); self.lamp, self.other = [p for p in self.w.people.values() if p != self.w.now["brass lamp"]][:2]

    def record(self, line):
        new = x3.place(self.h, self.w.text()); self.assertFalse(new.run(line)); return new

    def go(self, sure, readings, cases=3, weight=.9, how="saying", way="20/93/95/99/3/80"):
        """Core 1 has the record `own` (and writes it alone when `sure`); the big model's readings are given."""
        own = self.record(f"set brass lamp = {self.lamp}"); left = list(readings)

        async def core(*_):
            d = dict(cases=cases, rules={"k": weight}, sums={"k": weight}, behind=100); return (own if sure else None), dict(how=how, d=d) if how == "saying" else dict(how=how), {"k": own} if how == "saying" else own

        async def read(*_):
            return left.pop(0)
        x6.BIG = [("big", "operations", "1"), ("big", "edit", "1")]; book = argparse.Namespace(way=x6.Way(way), waved=["old", "gravy"]); self.book = book
        with mock.patch.object(x5, "one_message", core), mock.patch.object(x3, "read", read):
            new, see, _ = asyncio.run(x6.one_message(None, book, None, self.h, self.w, "hello", [], .75)); return new, see, own, len(readings) - len(left)

    def test_an_objection_needs_two_equal_readings_of_another_change(self):
        a, b = self.record(f"set brass lamp = {self.lamp}"), self.record(f"set brass lamp = {self.other}")
        new, see, own, read = self.go(True, [b, b]); self.assertIsNone(new); self.assertEqual((see["second"][0], read), ("objects", 2))
        for readings, n in (([a, b], 1), ([None, b], 1), ([b, a], 2), ([b, None], 2)):   # it agrees, is unsure, or its readings differ: Core 1's change stands
            new, see, own, read = self.go(True, readings); self.assertIs(new, own); self.assertEqual((see["second"][0], read), ("silent", n))
        new, _, own, read = self.go(True, [b, b], cases=2); self.assertIs(new, own); self.assertEqual(read, 0)   # too few answers for an objection
        self.assertIsNone(self.go(True, [b, b], cases=0, how="direct")[0]); self.assertEqual(self.book.waved, ["old", "gravy"])
        self.assertIsNone(self.go(True, [b, b], cases=0, how="first")[0]); self.assertEqual(self.book.waved, ["old"]); self.go(True, [a], cases=0, how="first"); self.assertEqual(self.book.waved, ["old", "gravy"])   # what the big model stopped was not waved through

    def test_a_doubt_is_settled_only_by_the_same_change(self):
        a, b = self.record(f"set brass lamp = {self.lamp}"), self.record(f"set brass lamp = {self.other}")
        new, see, own, _ = self.go(False, [a, a]); self.assertTrue(same(new, own)); self.assertEqual(see["second"][0], "agrees")
        for readings in ([a, b], [b, b], [None, a], [a, None]):
            self.assertIsNone(self.go(False, readings)[0])
        self.assertEqual(self.go(False, [a, a], weight=.7)[3], 0); self.assertEqual(self.go(False, [a, a], cases=2)[3], 0); self.assertEqual(self.go(False, [a, a], cases=1, way="20/93/95/99/0/80")[3], 0); self.assertEqual(self.go(False, [a, a], way="20/93/95/99/3/101")[3], 0)   # nothing to settle: the big model does not read

    def test_the_big_model_checks_itself_with_the_same_rule(self):
        a, b = self.record(f"set brass lamp = {self.lamp}"), self.record(f"set brass lamp = {self.other}")
        for readings, right, n in (([a, a, a], a, 3), ([a, a, None], a, 3), ([a, a, b, b], None, 4), ([a, a, b, a], a, 4), ([a, a, b, None], a, 4), ([a, b], None, 2), ([None, None], None, 2)):
            left, log = list(readings), []

            async def read(room, reader, setting, w, message, cases, seed, own):
                z = left.pop(0); await asyncio.sleep(.01 if seed == 0 else 0); own.append([str(seed)]); return z
            with mock.patch.object(x3, "read", read):
                got = asyncio.run(x6.together(None, [("big", "operations", "8000"), ("big", "edit", "8000")] * 2, self.h["setting"], self.w, "hello", [], log))
            self.assertEqual(got, [right] * 4); self.assertEqual(len(readings) - len(left), n); self.assertEqual(log[:-1], [["0"], ["1"], ["5000"], ["5001"]][:n]); self.assertEqual(log[-1]["readings"], [x6.marks_of(z) for z in readings])
        for readings in ([a, a], [a, b], [None, a]):   # alone: exactly as in 030
            for f in (x6.together, x6.together_before):
                left = list(readings)
                with mock.patch.object(x3, "read", read):
                    got = asyncio.run(f(None, [("big", "operations", "8000"), ("big", "edit", "8000")], self.h["setting"], self.w, "hello", [], []))
                self.assertEqual(got, readings)

    def test_marks_with_and_without_the_old_value(self):
        a, c = self.record(f"set brass lamp = {self.lamp}"), self.record(f"set brass lamp = {self.lamp}"); c.before["brass lamp"] = self.other; one, two = x6.marks_of(a), x6.marks_of(c)
        self.assertNotEqual(one[0], two[0]); self.assertEqual(one[1], two[1]); self.assertNotEqual(one[1], x6.marks_of(self.w)[1])

    def test_what_is_kept(self):
        a, b = self.record(f"set brass lamp = {self.lamp}"), self.record(f"set brass lamp = {self.other}")
        with mock.patch.object(x6, "told_before", lambda see, right, got: dict(see)):
            self.assertEqual(x6.told(dict(how="saying", second=["objects", [b, None], a, True]), b, {})["second"], ["objects", ["right", "ask"], False, True])

    def test_the_favourite_uses_the_same_mixture_as_the_choice(self):
        way = x6.Way("20/93/95/99/3/80"); self.assertEqual(way.best(dict(rules={}, sums={}, behind=0)), (None, 0.0)); self.assertEqual(way.best(dict(rules={"a": 1.0}, sums={}, behind=9)), ("a", 1.0))
        k, v = way.best(dict(rules={"a": 1.0}, sums={"a": .5, "b": .5}, behind=8)); self.assertEqual(k, "a"); self.assertAlmostEqual(v, .6 * .5 + .4)
        d = dict(cases=3, rules={"a": 1.0}, sums={"a": .95}, behind=8); self.assertEqual(way.choose(d), "a"); self.assertAlmostEqual(way.best(d)[1], .97)

    def test_the_rivals_are_helped_as_described(self):
        right, near, other = ["r", "R"], ["n", "R"], ["o", "O"]; row = lambda readings, empty=None: dict(replies=["x", dict(readings=readings, empty=empty or [False] * len(readings))])  # noqa: E731
        for readings, empty, room, old, want in (([right, right], None, 0, 0, "ok"), ([right, near], None, 0, 0, "ask"), ([right, near], None, 0, 1, "ok"), ([near, right], None, 0, 1, "ask"), ([right, None], [False, True], 0, 0, "ask"), ([right, None], [False, True], 1, 0, "ok"),
                                                 ([right, None], None, 1, 1, "ask"), ([other, other], None, 1, 1, "wrong"), ([right, right, other, other], None, 0, 0, "ask"), ([right, right, other, near], None, 0, 1, "ok"), ([other, other, right], None, 0, 0, "wrong"), ([other, other, right, right], None, 0, 0, "ask")):
            self.assertEqual(c33.helped(row(readings, empty), right, room, old), want, (readings, empty, room, old))
        self.assertEqual(c33.calculation(dict(see=dict(how="saying", sums=[[.6, False, 0]]))), "wrong"); self.assertIsNone(c33.calculation(dict(see=dict(how="saying", sums=[[.4, True, 0]])))); self.assertIsNone(c33.calculation(dict(see=dict(how="direct"))))


if __name__ == "__main__":
    unittest.main()
