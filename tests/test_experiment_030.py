"""The notebook memory of experiment 030, with stand-in readers in place of models."""
import argparse
import asyncio
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

from core1 import changing_world as cw
from core1 import experiment_030 as x
from core1 import house_sayings as hs
from core1.experiment_029 import key as e29key
from core1.changing_world import edited

PACK = dict(setting="a bike workshop", other_team="the shop in town", people=["Ada", "Bruno", "Chen", "Dalia", "Emeka", "Fumi"], items=["torque wrench", "pump", "truing stand", "apron", "van key"],
            meetings=["parts briefing", "ride planning", "till check"], stocks=["inner tubes", "chains", "bells"], duties=["sweeping", "phone answering", "opening the shutters"])


def made(i, steps=120):
    pk = cw.with_groups(PACK, random.Random(i), "practice"); h = cw.history(pk, steps, 50 + i, house=lambda w, s, seed: hs.House(w, s, seed, sayings=4, times=6), extra=.2)
    for e in h["events"]:
        e.update(message=e["plain"], manner="exact")
    return h


class Notebook(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.old = x.OUT, x.read, x.Room; x.OUT = Path(self.dir.name); (x.OUT / "common.json").write_text(json.dumps({"*": 100}))
        class Nobody:
            def __init__(self, *a): pass
            async def __aenter__(self): return {("big", "1"): argparse.Namespace(used=[0, 0, 0])}
            async def __aexit__(self, *a): pass
        x.Room = Nobody; self.hist = [made(i) for i in range(2)]; (x.OUT / "h.json").write_text(json.dumps(self.hist))

    def tearDown(self):
        x.OUT, x.read, x.Room = self.old; self.dir.cleanup()

    def go(self, reader, readers=("big,operations,1",), **more):
        x.read = reader; a = argparse.Namespace(**dict(dict(data="h.json", out="o.json", first=0, count=9, readers=list(readers), shots=None, ordinary_shots=None, width=1, think="off", tokens=9, steps=999, no_notebook=False, at_least=0, blind=False, price=10), **more))
        asyncio.run(x.track(a)); got = json.loads((x.OUT / "o.json").read_text()); self.assertTrue(got["done"]); return got["rows"]

    def find(self, w, message):
        return next((h, j, e) for h in self.hist for j, e in enumerate(h["events"]) if e["message"] == message and e["before"] == w.text())

    def test_perfect_reader_costs_what_the_program_says(self):
        need = {id(h): {r["at"] for r in hs.replay(h, None) if r["asked"]} for h in self.hist}
        async def perfect(room, r, setting, w, message, cases, seed, log=None):
            h, j, e = self.find(w, message); return None if j in need[id(h)] else edited(w, e["edit"])[0]
        rows = self.go(perfect); say = [r for r in rows if r["saying"] >= 0]
        self.assertEqual(sum(r["asked"] for r in say), sum(map(len, need.values()))); self.assertFalse(any(r["wrong"] for r in rows)); self.assertEqual(len(say), sum("saying" in e for h in self.hist for e in h["events"]))

    def test_asking_guessing_and_differing(self):
        async def asks(*a): return None
        self.assertTrue(all(r["asked"] and not r["wrong"] for r in self.go(asks)))
        async def lazy(room, r, setting, w, *a): return copy.deepcopy(w)
        rows = self.go(lazy); self.assertTrue(all(r["wrong"] and not r["asked"] for r in rows if r["saying"] >= 0)); self.assertFalse(any(r["wrong"] for r in rows if r["saying"] < 0))
        async def differ(room, r, setting, w, message, *a):
            return copy.deepcopy(w) if r[0] == "core" else edited(w, self.find(w, message)[2]["edit"])[0]
        self.assertTrue(all(r["asked"] for r in self.go(differ, ("core,edit,1", "big,operations,2")) if r["saying"] >= 0))

    def test_only_answers_enter_the_notebook_and_practice_can_be_learned_from_what_is_shown(self):
        seen = []
        async def reader(room, r, setting, w, message, cases, seed, log=None):
            seen.append(len(cases)); return edited(w, self.find(w, message)[2]["edit"])[0]
        rows = self.go(reader); self.assertEqual({r["cases"] for r in rows if r["saying"] >= 0}, {0}); self.assertGreater(max(seen), 0)   # nothing was asked, so only other sayings show
        common = {"*": 100}; rng = random.Random(1)
        for how in ("operations", "edit"):
            for text, out, kind in x.saying_pairs(self.hist[0], rng, how, common, True, 1):
                self.assertIn("or: ask", text); self.assertLessEqual(text.count("\nRight change:\n"), x.LIMIT)
                if kind == "known":
                    self.assertTrue(out.startswith("Because: ") and "Notebook" in text and not out.endswith("ask"))
                if "Notebook" not in text and kind != "hush":
                    self.assertEqual(out, "ask")

    def test_a_question_with_more_words_is_a_question_and_useless_lines_are_never_written(self):
        w = x.place(self.hist[0], self.hist[0]["start"])
        for said in ("ask", "Operations: ask", "Answer: ask", "ask (no case of this expression)", "**ask**", "ask: what does it mean?", "I would ask.", "Because: a OR b\nask"):
            for how in ("operations", "edit"):
                self.assertEqual(x.take(w, said, how), (None, []), said)
        class Says:
            n = 0
            async def ask(self, text, seed=0): Says.n += 1; return "set pump = Ada\nset foo = 3"
        for who in ("core", "big"):
            Says.n = 0; self.assertIsNone(asyncio.run(self.old[1]({(who, "1"): Says()}, (who, "operations", "1"), "a bike workshop", w, "The pump got inked.", [], 0))); self.assertEqual(Says.n, 2)

    def test_practice_shows_only_what_came_before(self):
        h = copy.deepcopy(self.hist[0]); late = {}
        for j, e in enumerate(h["events"]):
            e["message"] = f"{e['message']} #{j}"
        for text, out, kind in x.saying_pairs(h, random.Random(2), "operations", {"*": 100}, True, 2):
            seen = [int(n) for n in __import__("re").findall(r"#(\d+)", text)]; self.assertTrue(all(n < seen[-1] for n in seen[:-1]))

    def test_a_routine_written_as_code(self):
        src = "def routine(r, x=None, p=None, n=None):\n    q = r.who('sweeping') if r.count('bells') > 40 else r.who('phone answering')\n    return [f'set {x} = {q}'] if q != r.who(x) else []"
        s = dict(sign="item", words="blue anchor", key=["blue", "anchor"], form="{x} went on the blue anchor", routine=["code", src, "why"]); pk = cw.with_groups(PACK, random.Random(1), "practice")
        h = cw.history(pk, 100, 3, house=lambda w, st, seed: hs.House(w, st, seed, sayings=1, times=6, given=[s]))
        for e in h["events"]:
            e["message"] = e["plain"]
        uses = [e for e in h["events"] if "saying" in e]; self.assertEqual(len(uses), 6)
        for e in uses:
            w = x.place(h, e["before"]); z = copy.deepcopy(w); z.run(e["ops"]); self.assertEqual(z.text(), edited(w, e["edit"])[0].text()); self.assertIn("\nbells: ", x.use_entry(h, e)["text"])
        w = x.place(h, h["start"]); self.assertIsNone(hs.coded("def routine(r, x=None, p=None, n=None):\n    return ['set bells = bells + 1', 'set bells = bells + 2']", w, {"x": "pump"}))

    def test_always_asking_the_first_times(self):
        async def sure(room, reader, setting, w, message, cases, seed, log=None): return None if "saying" in message else w
        self.assertTrue(all(r["asked"] == (r["nth"] <= 3) for r in self.go(sure, at_least=3) if r["saying"] >= 0))

    def test_how_clear_a_case_is(self):
        lp = __import__("math").log; b = [("Because", 0), (":", 0), (" it goes to Ada", lp(.5))]
        self.assertAlmostEqual(x.clear_cut(b + [("\n", lp(.9)), ("set", 0)]), .9); self.assertAlmostEqual(x.clear_cut(b + [(" OR", lp(.8)), (" x", 0), ("\n", 0), ("ask", 0)]), .2)
        self.assertAlmostEqual(x.clear_cut([("ask", lp(.7))]), .3); self.assertEqual(x.clear_cut([("none", 0)]), 1.0)

    def test_a_voting_reader(self):
        w = x.place(self.hist[0], self.hist[0]["start"]); old = x.surely, x.read; right, other = copy.deepcopy(w), copy.deepcopy(w); right.run("set pump = Ada"); other.run("set pump = Bruno")
        said = {1: ("set pump = Ada", .9, 1), 2: ("set pump = Ada", .8, 1), 3: ("set pump = Bruno", .4, .7), 4: ("Because: a OR b\nask", .9, .1)}; room = {(v, str(k)): k for k in said for v in ("vote", "gate")}
        async def many(k, text, seed): return said[k]
        def says(z):
            async def one(*r): return z
            return one
        try:
            x.surely = many
            for cast, other_says, want in (([("gate", "operations", "1+2+3+4", "70")], None, right), ([("gate", "operations", "1+2+3+4", "71")], None, None), ([("gate", "operations", "1+2+3+4", "70"), ("big", "edit", "2")], other, other), ([("gate", "operations", "1+2+3+4", "10"), ("big", "edit", "2")], None, None),
                                           ([("vote", "operations", "1+2+3+4", "32")], None, right), ([("vote", "operations", "1+2+3+4", "33")], None, None), ([("vote", "operations", "1+2+3+4", "32"), ("big", "edit", "2")], right, right),
                                           ([("vote", "operations", "1+2+3+4", "10"), ("big", "edit", "2")], other, None), ([("vote", "operations", "1+2+3+4", "32"), ("big", "edit", "2")], other, None), ([("vote", "operations", "1+2+3+4", "10"), ("big", "edit", "2")], None, None)):
                x.read = says(other_says); got = asyncio.run(x.together(room, cast, "a bike workshop", w, "The pump got inked.", [], [])); self.assertEqual(e29key(got[0]) if got[0] else None, e29key(want) if want else None)
        finally:
            x.surely, x.read = old

    def test_trust_is_earned_per_saying(self):
        r = ("vote", "operations", "1+2", "30/70/60")
        self.assertEqual([x.level(r, z) for z in (None, "right", "untried", "wrong")], [.3, .3, .7, .6]); self.assertEqual(x.level(("vote", "operations", "1", "45"), "wrong"), .45)
        old = x.together; seen = []; test = self
        async def fake(room, cast, setting, w, message, cases, log, trust=None):   # its own first choice is right from the third use on; sure enough only once it has earned trust
            h, j, e = test.find(w, message); seen.append((id(h), e.get("saying"), e.get("nth"), trust)); ops = e["ops"] if e.get("nth", 9) >= 3 else "set pump = Ada"
            log.append(dict(votes=[[.5, ops, ["1"]]])); return [edited(w, e["edit"])[0] if trust == "right" else None]
        try:
            x.together = fake; rows = [r for r in self.go(None, ("vote,operations,1+2,30/70/60",)) if r["saying"] >= 0]
        finally:
            x.together = old
        for k in {(r["history"], r["saying"]) for r in rows}:
            mine = sorted((r for r in rows if (r["history"], r["saying"]) == k), key=lambda r: r["at"]); self.assertEqual([r["trust"] for r in mine][:2], [None, "untried"]); self.assertEqual([r["trust"] for r in mine][3:], ["right"] * (len(mine) - 3))
            self.assertEqual([r["asked"] for r in mine], [True] * 3 + [False] * (len(mine) - 3))

    def test_large_readers_only_when_the_small_ones_are_unsure(self):
        w = x.place(self.hist[0], self.hist[0]["start"]); old = x.surely, x.read; right, other = copy.deepcopy(w), copy.deepcopy(w); right.run("set pump = Ada"); other.run("set pump = Bruno"); calls = []
        said = {1: ("set pump = Ada", .9, 1), 2: ("set pump = Ada", .8, 1), 3: ("set pump = Bruno", .4, .7), 4: ("ask", .9, .1), 5: ("ask", .9, .1), 6: ("ask", .9, .1)}; room = {("vote", str(k)): k for k in said}
        async def many(k, text, seed): return said[k]
        try:
            x.surely = many
            for ports, t, least, big, want, reads in (("1+2+3+4", 32, 0, [other, other], right, 0), ("1+2+3+4", 33, 0, [other, other], other, 2), ("1+2+3+4", 33, 0, [other, right], None, 2), ("1+2+3+4", 33, 0, [None, right], None, 2),
                                                      ("1+2+3+4", 33, 11, [other, other], None, 2), ("1+2+3+4", 33, 11, [right, right], right, 2), ("5+6", 10, 0, [right, right], None, 0)):
                calls.clear()
                async def one(room, r, *rest): calls.append(r); return big[int(r[2]) - 7]
                x.read = one; got = asyncio.run(x.together(room, [("vote", "operations", ports, str(t)), ("aid", "operations", "7", str(least)), ("aid", "edit", "8", str(least))], "a bike workshop", w, "The pump got inked.", [], []))
                self.assertEqual([e29key(z) if z else None for z in got], [e29key(want) if want else None] * 3); self.assertEqual(len(calls), reads)
        finally:
            x.surely, x.read = old

    def test_replies(self):
        h = self.hist[0]; w = x.place(h, h["start"]); self.assertIsNone(x.take(w, "Because: a OR b\nask", "operations")[0]); self.assertIsNone(x.take(w, "", "edit")[0])
        self.assertEqual(x.take(w, "Because: always\nset pump = Ada", "operations")[0].now["pump"], "Ada"); self.assertEqual(x.take(w, "none", "operations")[0].text(), w.text())

    def test_a_stopped_run_goes_on_and_judge_refuses_mixed_runs(self):
        calls = []
        async def lazy(room, r, setting, w, message, cases, seed, log=None):
            calls.append(message); return copy.deepcopy(w)
        async def asks(room, r, setting, w, message, cases, seed, log=None):
            return None
        full = self.go(lazy); done = json.loads((x.OUT / "o.json").read_text()); n = len(calls); some = dict(done, done=False, rows=full[:20]); (x.OUT / "o.json.running").write_text(json.dumps(some)); calls.clear(); again = self.go(lazy)
        self.assertEqual((n, len(calls), len(again)), (len(full), len(full) - 20, len(full))); self.assertFalse((x.OUT / "o.json.running").exists())
        (x.OUT / "o.json.running").write_text(json.dumps(dict(some, at_least=2))); calls.clear(); self.go(lazy); self.assertEqual(len(calls), n)   # saved rows of another rule are not used
        (x.OUT / "o.json").rename(x.OUT / "lazy.json"); self.go(asks); (x.OUT / "o.json").rename(x.OUT / "asks.json")
        (x.OUT / "known.json").write_text(json.dumps({"0 0": True, "0 1": False}))
        a = argparse.Namespace(teams=["asks=asks.json", "lazy=lazy.json"], house=["h.json"], count=100, price=10, out="j.json", known="known.json", known_for=""); x.judge(a, 200); j = json.loads((x.OUT / "j.json").read_text())
        self.assertEqual((j["asks"]["all"]["silent_mistakes"], j["lazy"]["all"]["questions"]), (0, 0)); self.assertAlmostEqual(j["asks / lazy"]["cost, all"][0], .1); self.assertAlmostEqual(j["asks / lazy"]["cost if a silent mistake counts 5"][0], .2)
        for field, bad in (("sum", "another"), ("at_least", 3), ("done", False)):
            d = json.loads((x.OUT / "lazy.json").read_text()); d[field] = bad; (x.OUT / "bad.json").write_text(json.dumps(d))
            with self.assertRaises(AssertionError):
                x.judge(argparse.Namespace(**dict(vars(a), teams=["asks=asks.json", "bad=bad.json,lazy.json" if field == "at_least" else "bad=bad.json"])), 10)

    def test_the_fall_on_ordinary_messages_is_paired(self):
        with tempfile.TemporaryDirectory() as d:
            old = x.OUT; x.OUT = Path(d); rows = lambda bad: [dict(history=h, at=a, said="ask" if (h, a) in bad else "right", notebook=a > 1, kind="") for h in range(4) for a in range(5)]  # noqa: E731
            try:
                x.save("n.json", rows({(0, 0), (1, 3)})); x.save("o.json", rows({(0, 0)})); x.fall(argparse.Namespace(teams=["new=n.json", "old=o.json"], out="f.json"), 200); f = x.load("f.json")
                self.assertEqual(f["all"]["right"]["difference"][0], -5.0); self.assertEqual(f["empty notebook"]["right"]["difference"], [0, 0, 0]); self.assertEqual(f["all"]["ask"]["new"], 10.0)
            finally:
                x.OUT = old

    def test_whole_history_judges_every_saying_on_the_memorys_own_record(self):
        h = self.hist[0]; first = next(j for j, e in enumerate(h["events"]) if "saying" in e); at = [-1]
        async def reader(room, r, setting, w, message, cases, seed, log=None):
            at[0] += 1; e = h["events"][at[0]]; new = copy.deepcopy(w)
            if at[0] != first:   # one saying is missed; every later message is carried out correctly on the record as it is
                new.run(hs.right_ops(h, e, w))
            return new
        x.read = reader; args = dict(data="h.json", out="p.json", first=0, count=1, readers=["big,operations,1"], shots=None, ordinary_shots=None, width=1, think="off", tokens=9, steps=999, no_notebook=False, at_least=0, blind=False, price=10)
        asyncio.run(x.panel(argparse.Namespace(**args))); row = json.loads((x.OUT / "p.json").read_text())[0]
        self.assertEqual(sum(u[3] for u in row["uses"]), 1); self.assertEqual(len(row["uses"]), sum("saying" in e for e in h["events"])); self.assertEqual(row["unsure"], 0); self.assertIsNotNone(row["first_wrong"])


if __name__ == "__main__":
    unittest.main()
