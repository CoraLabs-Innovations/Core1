"""Experiment 033: two memories that check each other.

Core 1 (the memory of experiment 032, unchanged) and a big thinking model share one notebook. They make almost never the same mistake, so each can catch what the other does not see.
1. Core 1 wants to write. The big model reads the same message. If both of its readings come to one and the same other change, nothing is written and the person is asked. A question or two
   different readings of the big model count for nothing.
2. Core 1 has a favourite but is not sure enough. If both readings of the big model come to exactly that change, it is written.
3. Otherwise the person is asked. The answer goes into the one notebook, from which both learn.
So the big model never decides anything alone, and it does not read at all where Core 1 has nothing to offer.

`rivals`: the big model alone, and the big model that checks itself in the same way: it writes when both of its readings agree, unless two more readings agree on another change.
`track`, `ordinary`: as in 032. A way has two more numbers, `20/93/95/99/3/80`: from how many answers about a saying on the big model has a say (messages without a known saying: always), and the
weight in per cent that is enough for Core 1 when the big model agrees (101 = never). Several ways, separated by `:`, share every reply they have in common."""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path

from . import experiment_029 as e29, experiment_030 as x3, experiment_031 as x4, experiment_032 as x5
from .changing_world import loosely, same

SAID, told_before, together_before, Room = {}, x4.told, x3.together, x3.Room


class Way(x4.Way):
    def __init__(self, text):
        *four, after, low = text.split("/"); super().__init__("/".join(four)); self.text, self.after, self.low = text, int(after), float(low) / 100

    def best(self, d):
        """(key, weight) of the change that Core 1 likes best, sure or not: the same mixture as in `choose`."""
        s, c = d["rules"], d["sums"]; part = 0.0 if not c else 1.0 if not s else 1 - (1 - self.part) * d["behind"] / (d["behind"] + self.few)
        both = {k: part * c.get(k, 0.0) + (1 - part) * s.get(k, 0.0) for k in {*s, *c}}; k = max(both, key=both.get, default=None); return k, both.get(k, 0.0)


class Both(Room):
    """Core 1's servers as before, and those of the second memory with its own way of thinking. Its replies are kept by question."""

    def __init__(self, a, cast):
        super().__init__(argparse.Namespace(**{**vars(a), "think": "off", "tokens": 700}), [r for r in cast if r[0] != "big"])
        big = Room(a, [r for r in cast if r[0] == "big"]).all; self.all.update(big)
        for c in big.values():
            c.ask = self.kept(c, c.ask)

    @staticmethod
    def kept(c, ask):
        async def once(text, seed=0):
            k = hashlib.sha256(json.dumps([text, seed, c.n]).encode()).hexdigest()[:24]
            if k not in SAID:
                SAID[k] = asyncio.ensure_future(ask(text, seed=seed))
            return await SAID[k] if asyncio.isfuture(SAID[k]) else SAID[k]
        return once


async def second(room, big, h, w, message, cases, mine, sure):
    """What the big model says to a change of Core 1: `objects`, `agrees` or `silent`, and the records it came to. The second reading is only needed when the first could matter."""
    key = lambda z: None if z is None else e29.key(z); one = await x3.read(room, big[0], h["setting"], w, message, cases, 0)  # noqa: E731
    if one is None or (key(one) == key(mine)) == sure:
        return "silent", [one]
    two = await x3.read(room, big[1], h["setting"], w, message, cases, 1); return ("silent" if key(two) != key(one) else "objects" if sure else "agrees"), [one, two]


async def one_message(room, book, direct, h, w, message, cases, first):
    """As in 032, then the second memory. Returns (record or None, what was seen, candidates)."""
    new, see, got = await x5.one_message(room, book, direct, h, w, message, cases, first); way, guess = book.way, None
    if see["how"] == "saying":
        k, weight = way.best(see["d"]); see["weight"] = round(weight, 4); guess = got.get(k) if new is None and see["d"]["cases"] >= max(x5.SET.answers, way.after) and weight >= way.low else None
        if new is not None and see["d"]["cases"] < way.after:
            return new, see, got
    elif see["how"] == "direct" and new is None and way.low <= 1:
        guess = got
    mine = new if new is not None else guess
    if mine is None:
        return None, see, got
    says, records = await second(room, BIG, h, w, message, cases, mine, new is not None); see["second"] = [says, records, mine, new is not None]
    if says == "objects" and see["how"] == "first":
        book.waved.pop()   # it was not waved through
    return None if says == "objects" or new is None and says != "agrees" else mine, see, got


def told(see, right, got):
    """As before, and of the second memory: what it said, whether its records were right, whether Core 1's was, and whether Core 1 was sure."""
    z = see.pop("second", None); out = told_before(see, right, got)
    if z:
        out["second"] = [z[0], ["ask" if q is None else "right" if same(q, right) else "wrong" for q in z[1]], same(z[2], right), z[3]]
    return out


def begin(a):
    global BIG; assert a.shots, "the big model needs its solved examples"
    x5.begin(a); x4.one_message, x4.told, x4.Way, x3.Room = one_message, told, Way, Both; BIG = [tuple(r.split(",")) for r in a.readers if r.startswith("big,")]; assert [r[1] for r in BIG] == ["operations", "edit"], BIG
    for f in a.said:
        SAID.update(json.loads(gzip.decompress((x3.OUT / f).read_bytes())))


def end(a):
    """Keeps every reply of the big model that arrived, also when the run was stopped by an error."""
    if a.said_out:
        got = {k: v.result() if asyncio.isfuture(v) else v for k, v in SAID.items() if not asyncio.isfuture(v) or v.done() and not v.cancelled() and not v.exception()}; (x3.OUT / a.said_out).write_bytes(gzip.compress(json.dumps(got).encode(), 3))


def note(a, files):
    """Writes into the results how the big model was asked."""
    about = dict(think=a.think, tokens=a.tokens, examples=hashlib.sha256(Path(a.shots).read_bytes()).hexdigest()[:16])
    for f in files:
        x3.save(f, dict(x3.load(f), big_was_asked=about))


async def track(a):
    begin(a); ways = a.readers[0].split(",")[3].split(":")
    try:
        await x4.track(a)
    finally:
        end(a)
    note(a, [a.out] if len(ways) == 1 else [a.out.replace(".json", f"-{w.replace('/', '_')}.json") for w in ways])


async def ordinary(a):
    begin(a); x5.begin = lambda a: None   # everything is set already
    try:
        await x5.ordinary(a)
    finally:
        end(a)


def marks_of(z):
    """A reading as it is kept for the count afterwards: the mark of its record, and that of the record without its old values. None = a question."""
    short = lambda x: hashlib.sha256(x.encode()).hexdigest()[:12]; return None if z is None else [short(e29.key(z)), short(json.dumps([loosely(z, z.now), z.loan, sorted(sorted(x) for x in z.links)], sort_keys=True, default=str))]  # noqa: E731


async def together(room, cast, setting, w, message, cases, log, trust=None):
    """Two readers = the big model alone, as in 030: both readings have to agree. Four = the big model with a second opinion of its own; the third and fourth reading are only made when they could matter."""
    if any(r[0] != "big" for r in cast):
        return await together_before(room, cast, setting, w, message, cases, log, trust)
    logs = [[] for _ in cast]; got = [None] * len(cast); key = lambda z: None if z is None else e29.key(z)  # noqa: E731

    async def read(s, seed):
        got[s] = await x3.read(room, cast[s], setting, w, message, cases, seed, logs[s]); return got[s]
    one, two = await asyncio.gather(read(0, 0), read(1, 1)); out = [one, two]
    if len(cast) == 4:
        agree = one is not None and key(one) == key(two); three = await read(2, 5000) if agree else None
        stop = agree and three is not None and key(three) != key(one) and key(await read(3, 5001)) == key(three); out = [one if agree and not stop else None] * 4
    log.extend(x for part in logs for x in part); log.append(dict(readings=[marks_of(z) for z, part in zip(got, logs) if part], empty=[part[0][-1] == "" for part in logs if part])); return out


async def rivals(a):
    """Both rivals in one run, so that they share the readings they have in common. `--out r.json` gives r-alone.json and r-checked.json."""
    assert a.shots, "the big model needs its solved examples"; x3.Room, x3.together = Both, together; big = ["big,operations,8000", "big,edit,8000"]
    for f in a.said:
        SAID.update(json.loads(gzip.decompress((x3.OUT / f).read_bytes())))
    try:
        await asyncio.gather(*[x3.track(argparse.Namespace(**{**vars(a), "readers": big * n, "out": a.out.replace(".json", f"-{name}.json")})) for name, n in (("alone", 1), ("checked", 2))])
    finally:
        end(a)
    note(a, [a.out.replace(".json", f"-{name}.json") for name in ("alone", "checked")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("track", "ordinary", "rivals")); p.add_argument("--data"); p.add_argument("--pairs", nargs="*", default=[]); p.add_argument("--said", nargs="*", default=[]); p.add_argument("--said-out"); p.add_argument("--out", required=True); p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--known", action="store_true"); p.add_argument("--keep"); p.add_argument("--blind", action="store_true"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--think", default="high")
    for n, v in dict(first=0, count=48, steps=63, seed=5, width=64, tokens=8000, overrule=75, at_least=3).items():
        p.add_argument("--" + n.replace("_", "-"), type=int, default=v)
    a = p.parse_args(); asyncio.run(globals()[a.what](a))
