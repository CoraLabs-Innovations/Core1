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
        x.read = reader; a = argparse.Namespace(**dict(dict(data="h.json", out="o.json", first=0, count=9, readers=list(readers), shots=None, ordinary_shots=None, first_k=0, width=1, think="off", tokens=9, steps=999, no_notebook=False), **more))
        asyncio.run(x.track(a)); return json.loads((x.OUT / "o.json").read_text())

    def find(self, w, message):
        return next((h, j, e) for h in self.hist for j, e in enumerate(h["events"]) if e["message"] == message and e["before"] == w.text())

    def test_perfect_reader_costs_what_the_program_says(self):
        need = {id(h): {r["at"] for r in hs.replay(h, None) if r["asked"]} for h in self.hist}
        async def perfect(room, r, setting, w, message, cases, seed, may_ask=True):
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
        self.assertTrue(all(r["asked"] == (r["nth"] <= 2) for r in self.go(lazy, first_k=2) if r["saying"] >= 0))

    def test_only_answers_enter_the_notebook_and_practice_can_be_learned_from_what_is_shown(self):
        seen = []
        async def reader(room, r, setting, w, message, cases, seed, may_ask=True):
            seen.append(len(cases)); return edited(w, self.find(w, message)[2]["edit"])[0]
        self.go(reader); self.assertEqual(set(seen), {0})
        common = {"*": 100}; rng = random.Random(1)
        for how in ("operations", "edit"):
            for text, out, kind in x.saying_pairs(self.hist[0], rng, how, common, True, 1):
                self.assertIn("or: ask", text); self.assertLessEqual(text.count("\nRight change:\n"), x.LIMIT)
                if kind == "known":
                    self.assertTrue(out.startswith("Because: ") and "Notebook" in text and not out.endswith("ask"))
                if "Notebook" not in text and kind != "hush":
                    self.assertEqual(out, "ask")

    def test_replies(self):
        h = self.hist[0]; w = x.place(h, h["start"]); self.assertIsNone(x.take(w, "Because: a OR b\nask", "operations")[0]); self.assertIsNone(x.take(w, "", "edit")[0])
        self.assertEqual(x.take(w, "Because: always\nset pump = Ada", "operations")[0].now["pump"], "Ada"); self.assertEqual(x.take(w, "none", "operations")[0].text(), w.text())

    def test_whole_history_judges_every_saying_on_the_memorys_own_record(self):
        h = self.hist[0]; first = next(j for j, e in enumerate(h["events"]) if "saying" in e); at = [-1]
        async def reader(room, r, setting, w, message, cases, seed, may_ask=True):
            at[0] += 1; e = h["events"][at[0]]; new = copy.deepcopy(w)
            if at[0] != first:   # one saying is missed; every later message is carried out correctly on the record as it is
                new.run(hs.right_ops(h, e, w))
            return new
        x.read = reader; args = dict(data="h.json", out="p.json", first=0, count=1, readers=["big,operations,1"], shots=None, ordinary_shots=None, width=1, think="off", tokens=9, steps=999, no_notebook=False)
        asyncio.run(x.panel(argparse.Namespace(**args))); row = json.loads((x.OUT / "p.json").read_text())[0]
        self.assertEqual(sum(u[3] for u in row["uses"]), 1); self.assertEqual(len(row["uses"]), sum("saying" in e for e in h["events"])); self.assertEqual(row["unsure"], 0); self.assertIsNotNone(row["first_wrong"])


if __name__ == "__main__":
    unittest.main()
