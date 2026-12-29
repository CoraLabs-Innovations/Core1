"""After the final test of experiment 030, whose fourth mark was missed: what if messages without a known saying went to the pair of experiment 029 and not to the four direct versions?
Exploratory: it uses messages whose results are known, and it is in no pass mark.

`said`: the same 3,024 ordinary messages, read only by the memory that tests its rules. Does it (wrongly) find a saying, and what does it then do?
`none`: every message of a finished run in which the memory found no saying, read by the pair with the wording it was practised on.
`join`: both put together, message by message, with the finished check of the pair (`ord-old.json`)."""
import argparse
import asyncio
import collections
import json
import random
from pathlib import Path

from . import experiment_029 as e29, experiment_030 as x3, rule_memory as rm


def ordinary(data, steps, seed, common):
    """The messages and notebooks of `experiment_030.plain`, drawn in the same order."""
    rng = random.Random(seed)
    for i, h in enumerate(json.loads(Path(data).read_text())[:48]):
        es = h["events"]
        for e in rng.sample(es, min(steps, len(es))):
            extra = random.Random(f"{i} {e['message']}"); cases = x3.choose([x3.use_entry(h, u) for u in extra.sample(es, 2) if u is not e] + x3.strange_cases(h, extra, 3), e["message"], e29.board(h, e["before"]), common) if extra.random() < .5 else []
            yield i, h, e, cases


async def said(a):
    x3.prepare(a); out = []; gate = asyncio.Semaphore(a.width)
    async with x3.Room(a, a.cast) as room:
        async def one(i, h, e, cases):
            async with gate:
                w = e29.board(h, e["before"]); right = x3.edited(w, e["edit"])[0]; book = rm.Book(room, a.cast[0], h["setting"])
                for c in cases:
                    if "w" in c:
                        r = await book.names(c["w"], c["message"], True); r and book.file(book.known(r[0]), dict(c, args=r[1]))
                read = await book.names(w, e["message"]); new = (await book.judge(read[0], w, read[1]))[0] if read else None
                out.append(dict(history=i, at=h["events"].index(e), notebook=bool(cases), kind=e["kind"], read=read and read[0], said=None if not read else "ask" if new is None else "right" if x3.same(new, right) else "wrong"))
        await asyncio.gather(*[one(*z) for z in ordinary(a.data, a.steps, a.seed, x3.load("common.json"))])
    x3.save(a.out, out); print(len(out), collections.Counter(r["said"] for r in out))


async def none(a):
    x3.prepare(a); out = []
    async with x3.Room(a, a.cast) as room:
        async def one(f, hist, r):
            h = hist[r["history"]]; e = h["events"][r["at"]]; w = x3.place(h, e["before"]); right = x3.edited(w, e["edit"])[0]; got = []
            for who, how, port in a.cast:
                new, bad = x3.take(w, await room[who, port].ask(e29.short_prompt(h["setting"], w.text(True), e["message"], how)), how); got.append(None if bad else new)
            asked, wrong = x3.verdict(got, right); out.append(dict(file=f, history=r["history"], at=r["at"], saying=r["saying"], nth=r["nth"], old=[r["asked"], r["wrong"]], new=[asked, wrong]))
        await asyncio.gather(*[one(f, x3.load(x3.load(f)["data"]), r) for f in a.rows for r in x3.load(f)["rows"] if r["read"] is None])
    x3.save(a.out, out)
    for part in ("saying", "changes nothing"):
        v = [r for r in out if (r["saying"] >= 0) == (part == "saying")]; print(part, len(v), {k: dict(asked=sum(r[k][0] for r in v), wrong=sum(r[k][1] for r in v)) for k in ("old", "new")})


def join(a):
    pair = {(r["history"], r["at"]): r["said"] for r in x3.load(a.pair)}; out = [dict(r, said=r["said"] or pair[r["history"], r["at"]]) for r in x3.load(a.said)]
    x3.save(a.out, out); print(len(out), {k: round(100 * sum(r["said"] == k for r in out) / len(out), 2) for k in ("right", "ask", "wrong")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("do", choices=("said", "none", "join")); p.add_argument("--readers", nargs="+", default=[]); p.add_argument("--data", default="runs/029/fin.json"); p.add_argument("--rows", nargs="+", default=[]); p.add_argument("--said"); p.add_argument("--pair", default="ord-old.json")
    p.add_argument("--steps", type=int, default=63); p.add_argument("--seed", type=int, default=5); p.add_argument("--width", type=int, default=64); p.add_argument("--think", default="off"); p.add_argument("--tokens", type=int, default=700); p.add_argument("--out", required=True)
    a = p.parse_args(); a.shots = a.ordinary_shots = None
    join(a) if a.do == "join" else asyncio.run(dict(said=said, none=none)[a.do](a))
