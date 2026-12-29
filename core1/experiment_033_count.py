"""Experiment 033, counted once more: what the marks look like when the rivals are helped, and against two rivals that need no run of their own.

`corrected`: the big model's known handicaps are taken away. Room: a reading that ran out of room counts as right. Old value: a changed line that is right except for the old value it has to copy counts as right.
`big and calculation`: the big model alone, which asks when Core 1's calculation gives another change at least half of the chance (from the run of Core 1 alone; two wrong changes count as the same).
All shares are the cost of the first team divided by the cost of the other; the interval is drawn over the workplaces as in 031."""
from __future__ import annotations

import argparse
import collections
import json
import random

from . import experiment_030 as x3
from .changing_world import edited
from .experiment_033 import marks_of

COST = dict(ok=0, ask=1, wrong=10)


def rows_of(files):
    out = {}
    for f in files.split("+"):
        d = x3.load(f); assert d["done"] and len(d["rows"]) == d["due"], f
        for r in d["rows"]:
            k = r["kind"], r["history"], r["saying"], r["at"]; assert k not in out; out[k] = r
    return {k: r for k, r in out.items() if k[2] >= 0}


def said(r):
    return "ask" if r["asked"] else "wrong" if r["wrong"] else "ok"


def helped(r, right, room, old):
    """The result of a rival's row when its handicaps are taken away."""
    if not r["replies"]:
        return said(r)   # one of the first three: always a question
    z = r["replies"][-1]; got = []
    for n, (mark, empty) in enumerate(zip(z["readings"], z["empty"])):
        edit = n % 2 == 1; got.append(right[0] if room and empty or old and edit and mark and mark[1] == right[1] else mark and mark[0])
    one, two, *more = got
    if one is None or one != two or len(more) == 2 and more[0] is not None and more[0] == more[1] != one:
        return "ask"
    return "ok" if one == right[0] else "wrong"


def veto(a, b):
    return "ask" if {a, b} == {"ok", "wrong"} else a


def calculation(r, least=.5):
    s = r["see"]; best = s["sums"][0] if s["how"] == "saying" and s["sums"] else [0, False]; return ("ok" if best[1] else "wrong") if best[0] >= least else None


def count(a, draws=10000):
    teams = {z.split("=", 1)[0]: rows_of(z.split("=", 1)[1]) for z in a.teams}; both, core, big, checked = (teams[n] for n in ("both", "core", "big", "big_checked")); keys = sorted(both); assert all(set(t) == set(keys) for t in teams.values()); novel = x3.load(a.novel); right = {}
    for f in a.data.split("+"):
        for i, h in enumerate(x3.load(f)):
            for j, e in enumerate(h["events"]):
                if "saying" in e:
                    right[h["sayings_from"], i, e["saying"], j] = marks_of(edited(x3.place(h, e["before"]), e["edit"])[0])
    for t in (big, checked):   # nothing may change when nothing is corrected
        bad = [k for k in keys if helped(t[k], right[k], False, False) != said(t[k])]; assert not bad, (len(bad), bad[:3])
    F = {"both": lambda k: said(both[k]), "core": lambda k: said(core[k]), "big": lambda k: said(big[k]), "big_checked": lambda k: said(checked[k]), "big and calculation": lambda k: veto(said(big[k]), calculation(core[k]))}
    for name, t in (("big", big), ("big_checked", checked)):
        for how, (room, old) in {"room": (True, False), "old value": (False, True), "room and old value": (True, True)}.items():
            F[f"{name}, corrected: {how}"] = lambda k, t=t, room=room, old=old: helped(t[k], right[k], room, old)
    parts = {"all": keys, "helpers": [k for k in keys if k[0] == "helpers"], "helpers, new kinds": [k for k in keys if k[0] == "helpers" and not novel[f"{k[0]} {k[1]} {k[2]}"]], "generator": [k for k in keys if k[0] == "generator"]}; out = {}
    for part, ks in parts.items():
        by = {n: collections.Counter() for n in F}; z = {n: collections.Counter() for n in F}
        for k in ks:
            for n, f in F.items():
                v = f(k); by[n][k[1]] += COST[v]; z[n][v] += 1
        places = sorted({k[1] for k in keys}); rng = random.Random(31); picks = [collections.Counter(rng.choices(places, k=len(places))) for _ in range(draws)]; row = {}
        for first, others in (("both", [n for n in F if n != "both"]), ("core", ["big"]), ("big_checked", ["big"]), ("big and calculation", ["big"])):
            for n in others:
                f = lambda p: sum(c * by[first][h] for h, c in p.items()) / max(1e-9, sum(c * by[n][h] for h, c in p.items())); q = sorted(map(f, picks)); row[f"{first} / {n}"] = [round(f(collections.Counter(places)), 3), round(q[int(.025 * draws)], 3), round(q[int(.975 * draws)], 3)]  # noqa: E731, B023
        out[part] = dict(uses=len(ks), sayings=len({k[:3] for k in ks}), questions_and_silent_mistakes={n: [z[n]["ask"], z[n]["wrong"]] for n in F}, cost_shares=row)
    first = lambda t: sum(len(r["replies"][-1]["readings"]) for r in t.values() if r["replies"])  # noqa: E731
    out["readings of the big model, without repeated ones"] = dict(both=sum(len(r["see"]["second"][1]) for r in both.values() if r["see"].get("second")), big=first(big), big_checked=first(checked))
    out["what the big model said to Core 1"] = {" ".join(k): v for k, v in sorted(collections.Counter(("Core 1 sure," if z[3] else "Core 1 unsure,", "right:" if z[2] else "wrong:", z[0]) for r in both.values() for z in [r["see"].get("second")] if z).items())}
    x3.save(a.out, out); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--teams", nargs="+", required=True); p.add_argument("--data", required=True); p.add_argument("--novel", required=True); p.add_argument("--out", required=True); count(p.parse_args())
