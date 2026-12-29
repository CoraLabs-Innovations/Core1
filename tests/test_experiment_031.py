import argparse
import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core1 import changing_world as cw, experiment_030 as x3, experiment_031 as x4, house_sayings as hs, other_rules as o, rule_memory as rm
from core1.changing_world import edited, same

PACK = dict(setting="a small lighthouse", people=["Ada", "Bo", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana"], items=["brass lamp", "rope", "oil can", "spyglass", "ladder", "flag", "logbook", "whistle"], meetings=["morning talk", "boat drill", "film night", "roof check", "tax hour"],
            stocks=["wicks", "matches", "biscuits", "candles", "nails"], duties=["night watch", "cooking", "sweeping", "radio"], groups=["owl table", "crow society"], other_team="the harbour office")


def history(seed=3):
    h = cw.history(PACK, 160, seed, house=lambda w, s, sd: hs.House(w, s, sd, sayings=4, times=9), wide=.1, extra=.2)
    for e in h["events"]:
        e["message"] = e["plain"]
    return h


class OtherRules(unittest.TestCase):
    def uses(self, h, k):
        for e in h["events"]:
            if e.get("saying") == k:
                w = x3.place(h, e["before"]); yield w, e["args"], e["ops"].split("\n"), edited(w, e["edit"])[0]

    def test_a_person_and_the_holder_of_a_thing_are_two_rules_until_they_differ(self):
        h = history(); w = x3.place(h, h["start"]); d = o.Doubt(); lamp = w.now["brass lamp"]
        for x in ("rope", "flag"):
            d.add(w, {"x": x}, [f"set {x} = {lamp}"])
        ls, sure = d.best(w, {"x": "whistle"}); self.assertEqual(ls, [f"set whistle = {lamp}"]); self.assertGreater(sure, .5)
        v = x3.place(h, h["start"]); v.now["brass lamp"] = next(p for p in v.people.values() if p != lamp); _, now = d.best(v, {"x": "whistle"}); self.assertLess(now, sure - .1)

    def test_it_learns_and_is_hardly_ever_wrong(self):
        asked = wrong = uses = 0
        for seed in range(4):
            h = history(seed + 3)
            for k in range(4):
                d = o.Doubt()
                for w, args, ops, right in self.uses(h, k):
                    uses += 1; ls, sure = d.best(w, args); ls = o.lines_for(w, ls); new = x3.place(h, w.text())
                    if ls is None or sure < .95 or new.run("\n".join(ls)):
                        asked += 1; d.add(w, args, ops)
                    else:
                        wrong += not same(new, right)
        self.assertLess(asked, .65 * uses); self.assertLessEqual(wrong, .03 * uses)

    def test_misread_names_never_stop_it(self):
        h = history(); n = 0
        for k in range(4):
            uses = [(w, {q: v for q, v in args.items() if v is not None}, ops) for w, args, ops, _ in self.uses(h, k)]
            for change in (lambda w, a: a.pop("x", None), lambda w, a: a.update(x=w.every_of("meeting")[0]), lambda w, a: a.update(x=w.every_of("item")[0]), lambda w, a: a.update(x=w.every_of("group")[0]), lambda w, a: a.pop("p", None)):
                for at in range(4):   # one filed answer is misread, or the present message
                    d = o.Doubt()
                    for i, (w, args, ops) in enumerate(uses[:4]):
                        args = dict(args); i == at and change(w, args); n += 1
                        if i < 3:
                            d.add(w, args, ops)
                    self.assertLessEqual(sum(d.chances(w, args).values()), 1.0001)
        self.assertGreater(n, 200)

    def test_chances_are_chances(self):
        h = history(); d = o.Doubt()
        for w, args, ops, _ in self.uses(h, 0):
            if d.nows:
                s = sum(d.chances(w, args).values()); self.assertTrue(s == 0 or .999 < s < 1.001 or s < 1, s)
            d.add(w, args, ops)


class Deciding(unittest.TestCase):
    def test_a_second_rule_leads_to_a_question(self):
        way = x4.Way("50/93/95/99"); d = dict(cases=2, behind=128, rules={"a": 1.0}, sums={"a": .5, "b": .5}); self.assertIsNone(way.choose(d)); d["sums"] = {"a": .95}; self.assertEqual(way.choose(d), "a")

    def test_without_an_answer_from_one_side(self):
        way = x4.Way("50/93/95/99"); self.assertEqual(way.choose(dict(cases=1, behind=0, rules={}, sums={"a": .96})), "a"); self.assertIsNone(way.choose(dict(cases=2, behind=99, rules={"a": 1.0}, sums={}))); self.assertEqual(way.choose(dict(cases=3, behind=99, rules={"a": 1.0}, sums={})), "a"); self.assertIsNone(way.choose(dict(cases=0)))

    def test_a_whole_run_with_true_rules(self):
        h = history(5); h["sayings_from"] = "generator"; true = {rm.names_prompt(h["setting"], x3.place(h, e["before"]), e["message"]): rm.names_reply(e) for e in h["events"]}; by = {}
        for e in h["events"]:
            if "saying" in e:
                s = h["sayings"][e["saying"]]; by[e["message"]] = rm.rule_text(hs.thaw(s["routine"]), s["sign"])

        class Nobody:
            def __init__(self, *a): pass
            async def __aenter__(self): return {("rules", "1"): argparse.Namespace(used=[0, 0], url="u"), ("vote", "2"): None}
            async def __aexit__(self, *a): pass

        async def said(c, text, n, warm, seed, tokens):
            return [true[text]] * n if text in true else [b for b in set(by.values())][:n]
        async def vote(*a): return {}, []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)), mock.patch.object(x3, "Room", Nobody), mock.patch.object(x3, "vote", vote), mock.patch.dict(x4.KEPT, clear=True), mock.patch.dict(x4.NEW, clear=True), mock.patch.dict(rm.SAID, clear=True), mock.patch.object(rm, "said_now", said), mock.patch.object(x4.said_kept, "__defaults__", (said,)):
            (Path(d) / "h.json").write_text(json.dumps([h], default=list)); (Path(d) / "common.json").write_text(json.dumps({"*": 100}))
            asyncio.run(x4.track(argparse.Namespace(readers=["rules,8,1,50/93/95/99", "vote,operations,2,45"], shots=None, ordinary_shots=None, data="h.json", first=0, count=1, width=4, think="off", tokens=100, out="o.json", keep="k.gz", overrule=101, blind=True)))
            got = json.loads((Path(d) / "o.json").read_text()); rows = [r for r in got["rows"] if r["saying"] >= 0]
            self.assertTrue(got["done"]); self.assertGreater(sum(not r["asked"] for r in rows), len(rows) * .3); self.assertLessEqual(sum(r["wrong"] for r in rows), 1); self.assertTrue((Path(d) / "k.gz").exists())


class FreshMessages(unittest.TestCase):
    def test_wording_keeps_only_messages_that_pass_the_check(self):
        h = history(); h["sayings_from"] = "helpers"; replies = iter(["Nobody knows."] * 10000)

        class Fake:
            used = [0, 0, 0]
            def __init__(self, *a, **k): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return None
            async def ask(self, text, *a, **k): return next(replies)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)), mock.patch.object(x4.e29, "Client", Fake):
            x3.save("h.json", [h]); a = argparse.Namespace(data="h.json", out="w.json", steps=12, seed=1, width=4, think="low")
            asyncio.run(x4.word(a)); self.assertEqual(sum(bool(e.get("ordinary")) for e in x3.load("w.json")[0]["events"] if any(p in e["plain"] for p in h["people"])), 0)
            with mock.patch.object(x4.e29, "problems", return_value=False):
                asyncio.run(x4.word(a)); done = [e for e in x3.load("w.json")[0]["events"] if e.get("ordinary")]
            self.assertEqual(len(done), 12); self.assertTrue(all("saying" not in e and e["message"].endswith("Nobody knows.") for e in done))

    def test_everyday_messages_carry_only_earlier_answers(self):
        h = history(); es = h["events"]; late = [e for e in es if "key" not in e and "hush" not in e][-1]; late["ordinary"] = True
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)):
            x3.save("w.json", [h]); (i, _, e, w, filed, cases), = x4.everyday(argparse.Namespace(data="w.json", first=0, count=1, known=False), {"*": 100})
        self.assertEqual(e["plain"], late["plain"]); self.assertLessEqual(len(filed), 12); self.assertGreaterEqual(len(filed), len(cases)); self.assertTrue(same(w, x3.place(h, late["before"])))


class Judging(unittest.TestCase):
    def rows(self, wrong):
        return [dict(kind=k, history=i, saying=s, at=n + 20 * max(s, 0), asked=n < 3 and s >= 0, wrong=s == 0 and n in wrong) for k in ("helpers", "generator") for i in range(6) for s in (-1, 0, 1) for n in range(8)]

    def test_cost_and_refusals(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)):
            for name, wrong in (("a", ()), ("b", (5, 6))):
                x3.save(name, dict(done=True, readers=["r"], due=len(self.rows(wrong)), data="z", sum="z", rows=self.rows(wrong)))
            x4.judge(argparse.Namespace(teams=["core=a", "big=b"], novel=None, places=None, out="j"), 200); got = x3.load("j")["all"]
            self.assertEqual((got["teams"]["core"]["cost"], got["teams"]["big"]["cost"], got["teams"]["big"]["silent_mistakes"]), (3.0, 13.0, 24)); self.assertEqual(got["shares"]["big"]["silent mistakes"][0], 0.0)
            x3.save("d", dict(done=True, readers=["another"], due=len(self.rows(())), data="z", sum="z", rows=[dict(r, history=r["history"] + 10) for r in self.rows(())]))
            for bad in (["core=a", "big=d"], ["core=a+d"]):
                with self.assertRaises(AssertionError):
                    x4.judge(argparse.Namespace(teams=bad, novel=None, places=None, out="j"), 10)
            x3.save("n", {"helpers 0 0": True})
            with self.assertRaises(AssertionError):
                x4.judge(argparse.Namespace(teams=["core=a", "big=b"], novel="n", places=None, out="j"), 10)
            x3.save("c", dict(done=False, readers=["r"], due=9, data="z", sum="z", rows=[]))
            with self.assertRaises(AssertionError):
                x4.judge(argparse.Namespace(teams=["core=a", "big=c"], novel=None, places=None, out="j"), 10)


if __name__ == "__main__":
    unittest.main()
