import argparse
import asyncio
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core1 import experiment_030 as x3, experiment_031 as x4, experiment_032 as x5, experiment_034 as x7, rule_memory as rm
from core1.changing_world import edited, same
from tests.test_experiment_031 import history


class Empty:
    """The served models, none of which is asked."""
    def __init__(self, a, cast): self.all = {(r[0], p): argparse.Namespace(ask=None, used=[0, 0, 0], n=9, think="high") for r in cast for p in r[2].split("+")}

    async def __aenter__(self): return self.all

    async def __aexit__(self, *x): pass


def world():
    h = history(); h["sayings_from"] = "helpers"
    for e in h["events"]:
        if "saying" not in e and "hush" not in e:
            e["ordinary"] = True
    return h


class Stream(unittest.TestCase):
    def test_an_expression_is_found_in_the_message_only_with_all_its_words(self):
        known = ["glass camel", "greased", "the"]
        self.assertEqual(x7.spoken("Milo walked the glass camels with the lens", known), "glass camel")
        self.assertIsNone(x7.spoken("Milo broke the glass", known)); self.assertEqual(x7.spoken("They greased the glass camel", known), "glass camel"); self.assertIsNone(x7.spoken("the lens went to Milo", known))

    def run_stream(self, team, h, **more):
        a = argparse.Namespace(**{**dict(team=team, data="d.json", first=0, count=1, readers=["rules,8,1", "vote,operations,1,45"] if team == "core" else ["big,operations,1", "big,edit,1"], at_least=3, names=2, ahead=0, width=4, think="high" if team == "big" else "off", tokens=9, keep=None, pairs=[], blind=True, out="o.json", shots=None, ordinary_shots=None), **more})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)):
            for f, x in (("d.json", [h]), ("common.json", {"*": 5})):
                (Path(d) / f).write_text(json.dumps(x))
            if team == "big":
                a.shots = a.ordinary_shots = str(Path(d) / "common.json")
            with mock.patch.object(x3, "Room", Empty), mock.patch.object(x3, "prepare", lambda a: setattr(a, "cast", [tuple(r.split(",")) for r in a.readers])):
                asyncio.run(x7.stream(a))
            return json.loads((Path(d) / "o.json").read_text())

    def test_the_big_model_counts_its_own_answers_and_asks_until_it_has_enough(self):
        h = world(); by = {(e["message"], x3.place(h, e["before"]).text(True)): e for e in h["events"]}; seen = []

        async def name(self, w, message, after=False):
            e = by[message, w.text(True)]; return ([None, " ".join(h["sayings"][e["saying"]]["key"])] if "saying" in e else [None, None]), [False, False]

        async def read(room, reader, setting, w, message, cases, seed, log=None):
            log.append(["x"]); seen.append((message, len(cases))); return edited(w, by[message, w.text(True)]["edit"])[0]
        with mock.patch.object(x7.Big, "name", name), mock.patch.object(x3, "read", read):
            d = self.run_stream("big", h)
        self.assertTrue(d["done"]); self.assertEqual(len(d["rows"]), d["due"]); self.assertEqual([r["at"] for r in d["rows"]], sorted(r["at"] for r in d["rows"]))
        for r in d["rows"]:
            self.assertFalse(r["wrong"]); self.assertEqual(r["asked"], r["sort"] == "saying" and r["nth"] <= 3, r)
        self.assertEqual(seen[0][1], 0); notes = [n for _, n in seen]; self.assertGreater(max(notes), 3)   # the notebook starts empty and fills with the answers only

    def test_a_name_is_read_however_it_is_formatted(self):
        for out in ("expression: jittery walnut", " **expression:** Jittery Walnut\n**x** = counter\n\nThe odd phrase", "**expression: jittery walnut**", "Expression: `jittery walnut`", "expression: \"jittery walnut\".\nx = something that is not on the lists"):
            self.assertEqual(x7.named(out), "jittery walnut", out)
        for out in ("none", " **none**\n\nThe message only pictures an expression of joy", "", "expression: none", "expression:"):
            self.assertIsNone(x7.named(out), out)

    def big(self, h, names, readings, answers=(), at_least=3):
        a = argparse.Namespace(cast=[("big", "operations", "1"), ("big", "operations", "1")], at_least=at_least, names=len(names)); big = x7.Big(a, {("big", "1"): None}, h, 0); big.names = list(answers); left = list(readings)

        async def name(*_, **__):
            return names, [False] * len(names)

        async def read(room, reader, setting, w, message, cases, seed, log):
            z = left[seed]; log.append(["" if z == "cut" else "x"]); return None if z == "cut" else z
        return big, mock.patch.object(x7.Big, "name", name), mock.patch.object(x3, "read", read)

    def test_two_different_readings_or_an_ask_are_a_question(self):
        h = world(); e = next(e for e in h["events"] if e["kind"] == "give"); w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; other = x3.place(h, e["before"]); old = copy.deepcopy(right); k = next(s for s in w.kind if right.now[s] != w.now[s]); old.before[k] = None
        for got, asks, marks in (([right, right], False, ["right"] * 2), ([right, other], True, ["right", "wrong"]), ([right, None], True, ["right", "ask"]), (["cut", right], True, ["cut", "right"]), ([right, old], False, ["right", "old"])):
            big, *patches = self.big(h, [None, None], got)
            with patches[0], patches[1]:
                new, see, _ = asyncio.run(big.read(w, e["message"], []))
            self.assertEqual(new is None, asks); self.assertIn(new, (None, right)); self.assertEqual([m[0] for m in big.what(see, right, None)["got"]], marks)

    def test_one_reading_that_names_a_young_saying_is_enough_to_ask(self):
        h = world(); e = next(e for e in h["events"] if e["kind"] == "give"); w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; same_as = x3.place(h, e["before"])
        for names, answers, message, record, how in ((["glass camel", None], ["glass camel"] * 2, "m", right, "first"), (["glass camel", None], ["glass camel"] * 3, "m", right, None), (["camel lens", "glass camels"], ["glass camel"] * 3, "m", right, None), (["walked glass camel"], ["glass camel"] * 2 + ["walks a glass camel"], "m", right, None),
                                                          ([None], ["glass camel"], "The lens got the glass camel", right, "stands"), ([None], ["glass camel"], "Did the lens get the glass camel?", same_as, None), ([None], ["glass camel"] * 3, "The lens got the glass camel", right, None), ([None], ["glass camel"], "The lens got the camel", right, None)):
            big, *patches = self.big(h, names, [record, record], answers)
            with patches[0], patches[1]:
                new, see, _ = asyncio.run(big.read(w, message, []))
            self.assertEqual((new is None, see["how"] if new is None else None), (how is not None, how), (names, answers, message))

    def test_an_answer_that_changes_nothing_is_not_an_answer_about_a_saying(self):
        h = world(); e = next(e for e in h["events"] if "saying" in e); w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]
        for record, see, filed in ((right, dict(read="glass camel", how="first"), "glass camel"), (w, dict(read="glass camel", how="first"), None), (right, dict(read=None, how="stands", stands="owl"), "owl"), (right, dict(read=None, how="direct"), "named later")):
            big, *patches = self.big(h, ["named later", None], [])
            with patches[0]:
                asyncio.run(big.told(w, "m", see, dict(ops={"x"}), record))
            self.assertEqual(big.names, [filed]); self.assertEqual(len(big.note), 1)

    def test_help_for_the_big_model_in_the_count(self):
        row = lambda *z, **more: dict(asked=None, wrong=None, see=dict(dict(got=[list(q) for q in z], how="saying"), **more))  # noqa: E731
        for z, asked, wrong in (((("right", "a"), ("old", "b")), False, False), ((("cut", None), ("right", "a")), False, False), ((("wrong", "a"), ("wrong", "a")), False, True), ((("wrong", "a"), ("wrong", "b")), True, False), ((("ask", None), ("right", "a")), True, False), ((("wrong", "a"), ("old", "b")), True, False), ((("cut", None), ("cut", None)), False, False)):
            got = x7.helped(row(*z)); self.assertEqual((got["asked"], got["wrong"]), (asked, wrong), z)
        self.assertTrue(x7.helped(dict(asked=True, wrong=False, see=dict(got=None, how="first")))["asked"]); self.assertFalse(x7.helped(row(("wrong", "a"), ("wrong", "a"), unnamed=True))["wrong"])

    def core(self, h, names, votes, pair):
        a = argparse.Namespace(cast=[("rules", "8", "1", "20/93/95/99"), ("vote", "operations", "1", "45")]); c = x7.Core(a, {("rules", "1"): None}, h, 0)

        async def named(self, w, message, answered=False):
            return names

        async def vote(*_, **__):
            return votes, []
        return c, mock.patch.multiple(rm.Book, names=named), mock.patch.object(x3, "vote", vote), mock.patch.object(x5, "settled", lambda *_: pair)

    def test_plain_words_need_the_pair_or_very_sure_readers(self):
        h = world(); e = next(e for e in h["events"] if e["kind"] == "give"); w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; k = x7.e29.key(right)
        for sure, pair, writes in ((.95, False, True), (.8, False, False), (.8, True, True), (.1, True, True), (.1, False, False)):
            c, *patches = self.core(h, None, {k: [sure, right, "", []]}, pair)
            with patches[0], patches[1], patches[2]:
                new, see, _ = asyncio.run(c.read(w, e["message"], []))
            self.assertEqual(new is not None, writes, (sure, pair)); self.assertEqual(see["how"], "direct")

    def test_an_answer_is_filed_as_a_saying_only_when_the_words_were_not_plain(self):
        h = world(); e = next(e for e in h["events"] if "saying" in e); w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; case = dict(x3.use_entry(h, e), order=1); name = x5.name_of(h["setting"], w, e["message"])
        for pair, how, ops, files in ((["no change", "none"], "first", None, True), ([e["edit"], "none"], "direct", None, False), ([e["edit"], "none"], "first", None, True), (["no change", "none"], "direct", "nothing", False)):
            c, *patches = self.core(h, ("glass camel", {"x": "rope"}), {}, False); see = dict(how=how, read=["glass camel", {"x": "rope"}])
            with patches[0], mock.patch.dict(x5.PAIR, {name: pair}):
                asyncio.run(c.told(w, e["message"], see, case, w if ops else right))
            self.assertEqual("glass camel" in c.book.cases, files, (pair, how)); self.assertEqual(len(c.note), 1)

    def test_a_known_saying_is_found_although_the_reader_cut_it_differently(self):
        h = world(); e = next(e for e in h["events"] if "saying" in e); w = x3.place(h, e["before"]); c, *patches = self.core(h, ("camel walking along nicely", {"x": "rope"}), {}, False); c.book.file("glass camel", dict(x3.use_entry(h, e), args=e["args"]))
        with patches[0], patches[1], mock.patch.object(x4.Weigher, "look", lambda *_: asyncio.sleep(0, (dict(cases=1, rules={}, sums={}, behind=0), {}))):
            new, see, _ = asyncio.run(c.read(w, "The rope got the glass camel, walking along nicely", [])); self.assertEqual((new, see["how"], see["read"][0], see["found"]), (None, "saying", "glass camel", True))
            new, see, _ = asyncio.run(c.read(w, "The rope got the wooden camel, walking along nicely", [])); self.assertEqual((see["how"], see["found"]), ("first", False))

    def test_the_count(self):
        rows = [dict(history=i, at=j, sort=s, saying=0 if s == "saying" else -1, nth=j + 1, given=0, kind="", bare=j == 0, asked=q, wrong=m, see=dict(how="first")) for i in range(3) for j, (s, q, m) in enumerate((("saying", True, False), ("saying", False, True), ("ordinary", False, False)))]
        about = dict(team="core", data="d", sum="s", readers=["r"], at_least=None, set=None, asked=None, pairs=None); worse = [dict(r, wrong=not r["asked"], see=dict(how="direct", got=[["wrong", "a"]] * 2) if not r["asked"] else r["see"]) for r in rows]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(x3, "OUT", Path(d)):
            x3.save("a.json", dict(about, done=True, due=9, rows=rows)); x3.save("n.json", {f"helpers {i} 0": i == 0 for i in range(3)}); x3.save("p.json", [dict(history=i, at=2, said="right" if i else "ask") for i in range(3)])
            for f, more in dict(b={}, c=dict(done=False), e=dict(sum="t"), g=dict(at_least=[1, 1])).items():
                x3.save(f + ".json", {**about, "team": "big", "done": True, "due": 9, "rows": worse, **more})
            plan = Path(d) / "plan.json"; plan.write_text(json.dumps(dict(teams=dict(core=dict(readers=["r"]), big=dict(readers=["r"])), checksums=dict(data=dict(d="ssss")))))
            go = lambda *teams, places=3, novel="n.json": x7.judge(argparse.Namespace(teams=list(teams), places=places, novel=novel, wide="n.json", pair="p.json", plan=str(plan), out="j.json"), draws=50)  # noqa: E731
            with contextlib.redirect_stdout(io.StringIO()):
                go("core=a.json", "big=b.json")
            j = x3.load("j.json"); z = j["parts"]
            self.assertEqual(z["all messages"]["teams"]["core"], dict(questions=3, silent_mistakes=3, cost=33, cost_per_100=round(3300 / 9, 2), right_without_a_question=33.33)); self.assertEqual(z["all messages"]["shares"]["big"]["cost"], [round(33 / 63, 3)] * 3); self.assertEqual(z["all messages"]["shares"]["big, helped"]["cost"], [round(33 / 63, 3)] * 3)
            self.assertIsNone(z["ordinary"]["shares"]["big"]["questions"]); self.assertEqual(z["sayings"]["teams"]["core"]["cost_per_saying"], 11.0); self.assertEqual([z[k]["messages"] for k in ("sayings of new kinds", "sayings of practised kinds", "sayings in bare sentences", "sayings worded by a model")], [4, 2, 3, 3])
            self.assertEqual(j["if sayings were rarer"]["10 of 100 messages"]["big"], [round(.1 * 5.5 / (.1 * 5.5 + .9 * 10), 3)] * 3); self.assertEqual({k: v for k, v in j["ordinary messages, right without a question"].items() if k != "difference"}, dict(core=100.0, pair=66.67)); self.assertEqual(j["ordinary messages, right without a question"]["difference"][0], 33.33)
            for bad in (("core=a.json", "big=c.json"), ("core=a.json", "big=e.json"), ("core=a.json", "big=b.json+b.json"), ("core=b.json", "big=a.json"), ("core=a.json", "big=g.json")):
                with self.assertRaises(AssertionError, msg=bad):
                    go(*bad)
            for more in (dict(places=4), dict(places=None), dict(novel=None)):
                with self.assertRaises(AssertionError, msg=more):
                    go("core=a.json", "big=b.json", **more)


if __name__ == "__main__":
    unittest.main()
