import random
import unittest

from core1 import changing_world as cw
from core1 import experiment_030_wide as wide
from core1 import house_sayings as hs

PACK = dict(setting="a bike workshop", people=["Ada", "Bruno", "Chidi", "Dana", "Emil", "Fay"], items=["pump", "apron", "lamp", "wrench"], meetings=["huddle", "class", "auction"], stocks=["tubes", "bells", "chains"], duties=["open shop", "sweep floor", "count till"], groups=["night riders", "paint crew"], other_team="the river crew")
GIVE = dict(sign="item", needs=dict(Q="person", S="stock", K=[2, 3]), reason="it goes to {Q}; if {Q} has it already, there are {K} fewer of the {S}",
            code="def routine(r, x=None, p=None, n=None):\n    if r.who(x) == Q:\n        return [f'set {S} = {S} - {K}'] if r.count(S) >= K else []\n    return [f'set {x} = {Q}']")
BACK = dict(sign="item", needs=dict(), reason="it goes back to whoever had it just before", code="def routine(r, x=None, p=None, n=None):\n    return [f'set {x} = {r.before(x)}'] if r.before(x) else []")


class Wide(unittest.TestCase):
    def setUp(self):
        wide.ROUTINES.clear(); wide.ROUTINES["item"] = [GIVE, BACK]; self.w = cw.World(PACK, random.Random(3))

    def history(self, q, names):
        given = [dict(sign="item", routine=wide.written_out(q, names), words="paper drawer", key=["paper", "drawer"], form="{x} went on the paper drawer", gaps=[])]
        h = cw.history(PACK, 60, 11, house=lambda w, s, seed: hs.House(w, s, seed, sayings=1, times=10, given=given)); return h, [e for e in h["events"] if "saying" in e]

    def test_open_names_are_filled_and_never_the_thing_named(self):
        self.assertEqual(len(wide.ways(GIVE["needs"], self.w)), 6 * 3 * 2); r = wide.written_out(dict(GIVE, needs=dict(Q="person", S="item"), code="def routine(r, x=None, p=None, n=None):\n    return [f'set {x} = {Q}', f'set {S} = {Q}']", reason="{Q} {S}"), dict(Q="Ada", S="lamp"))
        self.assertIsNone(hs.coded(r[1], self.w, dict(x="lamp"))); self.w.now["pump"] = "Bruno"; self.assertEqual(hs.coded(r[1], self.w, dict(x="pump")), ["set pump = Ada", "set lamp = Ada"])

    def test_the_true_routine_always_explains_its_cases_and_the_label_waits(self):
        h, uses = self.history(GIVE, dict(Q="Dana", S="bells", K=2)); table = wide.answers_of_all(h, 0, uses); want = table[1]
        self.assertTrue(any(got == want and f == dict(Q="Dana", S="bells", K=2) for _, got, _, f in table[2])); text, fine = wide.label(h, 0, uses, table, [0], 1); self.assertTrue(text is None or text.endswith("ask"))
        for j in range(4, len(uses)):
            text, fine = wide.label(h, 0, uses, table, list(range(j)), j)
            if fine and text and not text.endswith("ask"):
                self.assertTrue(text.startswith("Because: it goes to Dana"), text); break
        else:
            self.fail("never settled")


if __name__ == "__main__":
    unittest.main()
