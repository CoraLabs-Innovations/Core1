"""Experiment 032: the memory of experiment 031 with three decisions repaired. Everything else is the program of 031.

The final test of 031 showed two faults, and both sit where the memory does not know a saying.
1. The direct versions of Core 1 could wave a message through although it seemed to use a saying nobody had explained. One real saying was waved through ten times. Now the memory notes the
   words it waved through. When they come up again in the same workplace, it asks.
2. Messages without a saying led to many questions, because four direct versions had to be sure together. Now the pair of experiment 029 may settle a doubt: if both of its readers write
   the same record that the direct versions like best, it is written. The pair never decides alone, because it knows nothing of sayings.
3. A change is never written after a single answer. (One rule out of one answer is a guess.)

`pairs`: the pair of 029 reads every message of the files once and its replies are kept, because its reading does not depend on the notebook. `track`, `ordinary`, `judge`: as in 031."""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import random
import re

from . import experiment_029 as e29, experiment_030 as x3, experiment_031 as x4

PAIR, SET = {}, argparse.Namespace(sure=.5, least=.05, answers=2)


def name_of(setting, w, message):
    return hashlib.sha256(json.dumps([setting, w.text(True), message]).encode()).hexdigest()[:20]


def alike(a, b):
    """Do two expressions share at least half of their word beginnings? (The same test as for the expressions of the notebook.)"""
    a, b = ({x3.stem(q)[:4] for q in re.findall(r"[a-z]+", z)} for z in (a, b)); return len(a & b) >= .5 * max(1, len(a | b))


def settled(h, w, message, own):
    """Do both readers of 029 write the record that the direct versions like best?"""
    got = [x3.take(w, out, how) for out, how in zip(PAIR[name_of(h["setting"], w, message)], ("edit", "operations"))]
    return all(new is not None and not bad and e29.key(new) == e29.key(own) for new, bad in got)


class Careful(x4.Weigher):
    def __init__(self, *z, **zz):
        super().__init__(*z, **zz); self.waved = []


async def one_message(room, book, direct, h, w, message, cases, first):
    """As in 031, with the three repairs."""
    read = await book.names(w, message); see = dict(read=read and [read[0], read[1]], how=None, sure=None)
    if read is None or not book.cases.get(read[0]):
        log = []; votes, _ = await x3.vote(room, direct, h["setting"], w, message, cases, 0, log); own = votes[max(votes, key=lambda q: votes[q][0])] if votes else None; sure = x3.margin(votes, own[1]) if own else 0.0
        if read is None:
            see["pair"] = bool(own) and settled(h, w, message, own[1]); go = own and (sure >= SET.sure or sure >= SET.least and see["pair"])
        else:
            see["heard"] = any(alike(read[0], z) for z in book.waved); go = own and sure >= first and not see["heard"]
            if go:
                book.waved.append(read[0])
        see.update(how="direct" if read is None else "first", sure=round(sure, 3), log=log); return own[1] if go else None, see, own and own[1]
    d, records = await book.look(*[read[0], w, read[1]]); k = book.way.choose(d) if d["cases"] >= SET.answers else None; see.update(how="saying", d=d); return records.get(k), see, records


def begin(a):
    x4.Weigher, x4.one_message = Careful, one_message
    for f in a.pairs:
        PAIR.update(json.loads(gzip.decompress((x3.OUT / f).read_bytes())))


async def pairs(a):
    """The replies of the two readers of 029 for every message of the files in `--data one+two`: sayings, messages that change nothing and worded ordinary ones."""
    x3.prepare(a); out, gate = {}, asyncio.Semaphore(a.width); wanted = lambda es: [e for e in es if e.get("ordinary")] or [e for e in es if "saying" in e or "hush" in e]  # noqa: E731 - a file with worded ordinary messages is there for those only
    async with x3.Room(a, a.cast) as room:
        async def one(h, e):
            async with gate:
                w = x3.place(h, e["before"]); out[name_of(h["setting"], w, e["message"])] = await asyncio.gather(*[room[who, port].ask(e29.short_prompt(h["setting"], w.text(True), e["message"], how)) for who, how, port in a.cast])
        await asyncio.gather(*[one(h, e) for f in a.data.split("+") for h in x3.load(f) for e in wanted(h["events"])])
    (x3.OUT / a.out).write_bytes(gzip.compress(json.dumps(out).encode(), 3)); print(len(out))


async def track(a):
    begin(a); await x4.track(a)


async def ordinary(a):
    """As in 031. Each message is read on its own; afterwards the messages of a workplace are gone through in their order, and words that were waved through before lead to a question."""
    begin(a); await x4.ordinary(a); rows = sorted(x3.load(a.out), key=lambda r: (r["history"], r["at"])); waved = collections.defaultdict(list)
    for r in rows:
        if r["see"]["how"] == "first" and r["said"] != "ask":
            if any(alike(r["see"]["read"][0], z) for z in waved[r["history"]]):
                r["see"]["heard"] = True; r["said"] = "ask"
            else:
                waved[r["history"]].append(r["see"]["read"][0])
    x3.save(a.out, rows); print(len(rows), a.blind or collections.Counter(r["said"] for r in rows))


def judge(a, draws=10000):
    """The count of 031, and the same shares once more with the messages that mention a saying but change nothing. A share of nothing is written as null."""
    x4.judge(a); out = x3.load(a.out); teams = {}
    for z in a.teams:
        name, files = z.split("=", 1); by = teams[name] = collections.defaultdict(lambda: [0, 0])
        for f in files.split("+"):
            for r in x3.load(f)["rows"]:
                by[r["history"]][0] += r["asked"]; by[r["history"]][1] += r["wrong"]
    names = list(teams); places = sorted(teams[names[0]]); rng = random.Random(31); picks = [rng.choices(places, k=len(places)) for _ in range(draws)]; out["all, with the messages that change nothing"] = {}
    for t in names[1:]:
        for what, (q, m) in (("cost", (1, 10)), ("silent mistakes", (0, 1))):
            f = lambda p: sum(q * teams[names[0]][h][0] + m * teams[names[0]][h][1] for h in p) / max(1e-9, sum(q * teams[t][h][0] + m * teams[t][h][1] for h in p))  # noqa: E731, B023
            z = sorted(map(f, picks)); out["all, with the messages that change nothing"].setdefault(t, {})[what] = [round(f(places), 3), round(z[int(.025 * draws)], 3), round(z[int(.975 * draws)], 3)]
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [None if isinstance(v, float) and v > 1e6 else v for v in o] if isinstance(o, list) else o  # noqa: E731
    x3.save(a.out, clean(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("pairs", "track", "ordinary", "judge")); p.add_argument("--data"); p.add_argument("--pairs", nargs="*", default=[]); p.add_argument("--teams", nargs="*", default=[]); p.add_argument("--novel"); p.add_argument("--places", type=int); p.add_argument("--out", required=True); p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--known", action="store_true"); p.add_argument("--keep"); p.add_argument("--blind", action="store_true"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--think", default="off")
    for n, v in dict(first=0, count=48, steps=63, seed=5, width=64, tokens=700, overrule=75).items():
        p.add_argument("--" + n, type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
