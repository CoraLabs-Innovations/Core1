import argparse
import asyncio
import json
import time
import random
import tempfile
import unittest
from pathlib import Path

from core1 import experiment_030 as x
from core1 import house_sayings as hs
from core1 import rule_memory as rm
from tests.test_experiment_030 import made


class Rules(unittest.TestCase):
    def test_a_rule_says_the_same_as_the_routine(self):
        for i in range(4):
            h = made(i)
            for k, s in enumerate(h["sayings"]):
                body = rm.rule_text(hs.thaw(s["routine"]), s["sign"])
                for e in h["events"]:
                    if e.get("saying") == k:
                        self.assertEqual(set(rm.carry_out(body, x.place(h, e["before"]), e["args"])), set(e["ops"].split("\n")), (s["routine"], body))

    def test_what_core_1_writes_can_only_look_at_the_record(self):
        h = made(0); w = x.place(h, h["start"])
        for bad in ("import os\nreturn []", "return [open('a').read()]", "return [r._w]", "while True:\n    pass", "return ['a' * 10 ** 9]", "return [str(9999999 * 9)]", "return [f'{x:>999999}']", "return [().__class__]", "x = (lambda: 1)()\nreturn [x]", "not code at all"):
            self.assertIsNone(rm.carry_out(bad, w, dict(x="pump")), bad)
        self.assertIsNotNone(rm.ready("return [f'set {x} = {r.before(x)}']"))

    def test_fixed_names_are_filled_in_and_guards_left_out(self):
        self.assertEqual(rm.tidy("    Q = 'Ada'\n    S = 'bells'\n    if x in [S]:\n        return []\n    if r.count(S) < 2:\n        return []\n    return [f'set {x} = {Q}', f'set {S} = {S} - {2}']"), "return [f'set {x} = Ada', 'set bells = bells - 2']")

    def test_reading_names(self):
        h = made(1); e = next(e for e in h["events"] if "saying" in e); w = x.place(h, e["before"])
        self.assertEqual(rm.read_names(rm.names_reply(e), w), (" ".join(e["key"]), {k: v for k, v in e["args"].items() if v is not None})); self.assertIsNone(rm.read_names("none", w)); self.assertIsNone(rm.read_names("expression: blue lap\nx = spaceship", w))

    def run_with(self, propose):
        with tempfile.TemporaryDirectory() as d:
            old = x.OUT, x.Room, rm.say; x.OUT = Path(d); hist = [made(i) for i in range(2)]; (x.OUT / "h.json").write_text(json.dumps(hist)); (x.OUT / "common.json").write_text(json.dumps({"*": 100})); by = {}
            for h in hist:
                for e in h["events"]:
                    by[rm.names_prompt(h["setting"], x.place(h, e["before"]), e["message"])] = e, h
            class Nobody:
                def __init__(self, *a): pass
                async def __aenter__(self): return {("rules", "1"): argparse.Namespace(used=[0, 0, 0])}
                async def __aexit__(self, *a): pass
            async def say(c, text, n=1, warm=0.0, seed=0, tokens=0):
                return [rm.names_reply(by[text][0])] if text in by else propose(hist, text, n, seed)
            async def together(room, cast, setting, w, *z): return [w]
            keep = x.together; x.Room, rm.say, x.together = Nobody, say, together
            try:
                asyncio.run(rm.track(argparse.Namespace(data="h.json", out="o.json", first=0, count=9, readers=["rules,32,1,90", "vote,operations,2,45"], shots=None, ordinary_shots=None, blind=False)))
                return hist, json.loads((x.OUT / "o.json").read_text())["rows"]
            finally:
                x.OUT, x.Room, rm.say = old; x.together = keep

    def true_rule(self, hist, text):
        for h in hist:
            for k, s in enumerate(h["sayings"]):
                body = rm.rule_text(hs.thaw(s["routine"]), s["sign"])
                if any(e.get("saying") == k and x.use_entry(h, e)["text"].split("\nRecord then:\n", 1)[1] in text for e in h["events"]):
                    return body

    def test_the_true_rule_asks_once_and_is_never_wrong(self):
        hist, rows = self.run_with(lambda hist, text, n, seed: [self.true_rule(hist, text)] * n); say = [r for r in rows if r["saying"] >= 0]
        self.assertEqual(sum(r["asked"] for r in say), len({(r["history"], r["saying"]) for r in say})); self.assertFalse(any(r["wrong"] for r in rows)); self.assertEqual(sum(r["saying"] < 0 for r in rows), sum("hush" in e for h in hist for e in h["events"]))

    def test_rules_that_fail_a_case_are_never_used(self):
        rng = random.Random(1); _, rows = self.run_with(lambda hist, text, n, seed: [rng.choice(["return ['set nothing = 1']", "garbage", "return [f'set pump = Ada']"]) for _ in range(n)]); say = [r for r in rows if r["saying"] >= 0]
        self.assertTrue(all(r["asked"] for r in say if r["top"] is None or not r["top"]))

    def test_a_rule_that_loops_or_fills_the_memory_is_stopped(self):
        h = made(0); w = x.place(h, h["start"]); t = time.time()
        for body in ("k = 0\nfor a in range(900):\n    for b in range(900):\n        for c in range(900):\n            k = k + 1\nreturn [f'set {x} = {k}']", "return ['{:>9999999}'.format(x)]", "return ['%9999999s' % x]", "return [x.rjust(999)]"):
            self.assertIsNone(rm.carry_out(body, w, dict(x="pump")))
        self.assertLess(time.time() - t, 3); self.assertEqual(rm.carry_out("if n % 2 == 0:\n    return [f'set {x} = {x} - {n}']\nreturn [f'set {x} = {x} + 1']", w, dict(x="pump", n=4)), ["set pump = pump - 4"])

    def test_one_rule_is_enough_after_five_cases(self):
        h = made(0); w = x.place(h, h["start"]); w.now["pump"] = "Chen"; book = rm.Book({("rules", "1"): None}, ("rules", "10", "1", "90"), "a shop"); book.rules["a"] = {"return [f'set {x} = Ada']": 1}
        for cases, want in ((2, None), (4, None), (5, "Ada")):
            book.cases["a"] = [1] * cases; got = asyncio.run(book.judge("a", w, dict(x="pump")))[0]; self.assertEqual(got and got.now["pump"], want)

    def test_a_single_message_with_a_given_notebook(self):
        h = made(0); w = x.place(h, h["start"]); w.now["pump"] = "Chen"; old = rm.say, x.together; case = dict(w=w, message="The apron went on the blue lap.", ops={"set apron = Ada"}, text="Message: m\nRecord then:\napron: Chen\nRight change:\nset apron = Ada")
        async def say(c, text, n=1, warm=0.0, seed=0, tokens=0):
            thing = "apron" if "The apron went" in text else "pump"; return ["return [f'set {x} = Ada']"] * n if text.endswith("Rule:") else ["none" if "plain words" in text else f"expression: {'red door' if 'red door' in text else 'blue lap'}\nx = {thing}"] * n
        async def direct(room, cast, setting, w, *z): return ["direct"]
        try:
            rm.say, x.together = say, direct; go = lambda m, cases: asyncio.run(rm.single({("rules", "1"): None}, [("rules", "32", "1", "90/50"), ("vote",)], "a shop", w, m, cases, []))  # noqa: E731
            self.assertEqual(go("The pump went on the blue lap.", [case]).now["pump"], "Ada"); self.assertIsNone(go("The pump went on the blue lap.", [])); self.assertIsNone(go("The pump went on the red door.", [case])); self.assertEqual(go("plain words", [case]), "direct")
        finally:
            rm.say, x.together = old

    def test_a_missed_expression_is_read_again(self):
        h = made(0); w = x.place(h, h["start"]); old = rm.say; blue, red = "expression: blue lap\nx = pump", "expression: red door\nx = pump"
        def go(first, more, cases, answered=False):
            async def say(c, text, n=1, warm=0.0, seed=0, tokens=0): return [first] if n == 1 else (more * n)[:n]
            rm.say = say; book = rm.Book({("rules", "1"): None}, ("rules", "10", "1", "90"), "a shop"); book.cases.update(cases); return asyncio.run(book.names(w, "The pump went on the blue lap.", answered))
        try:
            self.assertEqual(go(blue, [], {}), ("blue lap", {"x": "pump"})); self.assertEqual(go("none", [blue, "none"], {"blue laps": [1]}), ("blue laps", {"x": "pump"})); self.assertIsNone(go("none", [red, "none"], {"blue lap": [1]})); self.assertIsNone(go("none", ["none"] * 7 + [blue], {"blue lap": [1]}))
            self.assertIsNone(go("none", [blue], {})); self.assertEqual(go("none", ["none"] * 5 + [blue], {}, True), ("blue lap", {"x": "pump"}))
        finally:
            rm.say = old

    def test_rules_that_disagree_mean_a_question(self):
        h = made(0); w = x.place(h, h["start"]); w.now["pump"] = "Chen"; book = rm.Book({("rules", "1"): None}, ("rules", "10", "1", "90"), "a shop"); book.cases["a"] = [1]; a, b = "return [f'set {x} = Ada']", "return [f'set {x} = Bruno']"
        for rules, want in (({a: 19, b: 1}, "Ada"), ({a: 8, b: 2}, None), ({a: 7}, None), ({}, None)):
            book.rules["a"] = rules; got = asyncio.run(book.judge("a", w, dict(x="pump")))[0]; self.assertEqual(got and got.now["pump"], want)
        book = rm.Book({("rules", "1"): None}, ("rules", "10", "1", "90/50"), "a shop"); book.cases["a"] = [1]; book.rules["a"] = {a: 20}
        for fit, want in ((.6, "Ada"), (.4, None)):
            book.fit["a"] = fit; got = asyncio.run(book.judge("a", w, dict(x="pump")))[0]; self.assertEqual(got and got.now["pump"], want)
        book = rm.Book({("rules", "1"): None}, ("rules", "10", "1", "90/50/99"), "a shop"); book.rules["a"] = {a: 19, b: 1}; book.fit["a"] = 1.0
        for cases, want in (([1], None), ([1, 2], "Ada")):
            book.cases["a"] = cases; got = asyncio.run(book.judge("a", w, dict(x="pump")))[0]; self.assertEqual(got and got.now["pump"], want)


if __name__ == "__main__":
    unittest.main()
