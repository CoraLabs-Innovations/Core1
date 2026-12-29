"""Experiment 031: a memory that knows when its rule might be wrong.

Core 1 reads which saying a message uses and proposes rules (as in experiment 030, `rule_memory`). Two things are new.
1. `other_rules` weighs all simple rules at once and says how likely each possible change is, given the remembered answers. A change is written only when Core 1's surviving rules and this
   calculation together make it likely enough. A second rule that explains the answers just as well, or a side of a condition that was never shown, now leads to a question.
2. A message that seems to use a saying nobody has explained yet is also read directly. If the direct versions of Core 1 are sure what changes, it was an ordinary message.

`track`: every saying on its own, as in experiment 030, so that the results can be compared. `ordinary`: messages without any saying, with the check of experiment 030."""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import gzip
import hashlib
import json
import random
import time

from . import experiment_029 as e29, experiment_030 as x3, experiment_030_after as after, other_rules, rule_memory as rm
from .changing_world import edited, same

KEPT, NEW = {}, {}   # replies of the rule writers by question, so that another way of deciding needs no second run


def name_of(c, text, n, warm, seed, tokens):
    return hashlib.sha256(json.dumps([c.url, text, n, warm, seed, tokens]).encode()).hexdigest()[:24]


async def said_kept(c, text, n, warm, seed, tokens, ask=rm.said_now):
    k = name_of(c, text, n, warm, seed, tokens)
    if k not in KEPT:
        KEPT[k] = NEW[k] = await ask(c, text, n, warm, seed, tokens)
    return KEPT[k]


def open_kept(path):
    if path and (x3.OUT / path).exists():
        KEPT.update(json.loads(gzip.decompress((x3.OUT / path).read_bytes())))
    rm.said_now = said_kept


def close_kept(path):
    if path and NEW:
        (x3.OUT / path).write_bytes(gzip.compress(json.dumps(KEPT).encode(), 3))


class Way:
    """`50/93/95/99`: weight of the calculation in the chance of a change; the chance that is needed; the chance that is needed when only the calculation has an answer;
    the share of Core 1's rules that is needed when the calculation cannot explain the answers (then also three answers). Where only a few of Core 1's 128 proposals survived, they count for less."""
    few = 8

    def __init__(self, text):
        self.text = text; self.part, self.need, self.alone, self.unexplained = (float(z) / 100 for z in text.split("/"))

    def choose(self, d):
        """The key of the record to write, or None = ask."""
        if not d["cases"]:
            return None
        s, c = d["rules"], d["sums"]
        if not c:
            k = max(s, key=s.get, default=None); return k if k is not None and d["cases"] >= 3 and s[k] >= self.unexplained and d["behind"] >= rm.Book.least[min(d["cases"], 5) - 1] else None
        if not s:
            k = max(c, key=c.get); return k if c[k] >= self.alone else None
        part = 1 - (1 - self.part) * d["behind"] / (d["behind"] + self.few); both = {k: part * c.get(k, 0.0) + (1 - part) * s.get(k, 0.0) for k in {*s, *c}}; k = max(both, key=both.get); return k if both[k] >= self.need else None


class Weigher(rm.Book):
    def __init__(self, room, reader, setting, seed=0):
        super().__init__(room, (*reader[:3], "99/0/101"), setting, seed); self.way, self.doubts = Way(reader[3]), collections.defaultdict(other_rules.Doubt)

    def file(self, expression, case):
        super().file(expression, case); self.doubts[expression].add(case["w"], case["args"], case["ops"])

    async def look(self, expression, w, args):
        """What both sides think of the change: {record: share of Core 1's rules}, {record: chance by calculation}, and the records themselves."""
        cases = len(self.cases.get(expression, ())); d = dict(cases=cases, rules={}, sums={}, behind=0, fit=None, open=0.0); records = {}
        if not cases:
            return d, records
        if expression in self.old:
            await self.learn(expression)
        votes = collections.Counter()
        for body, n in self.rules[expression].items():
            ls = rm.carry_out(body, w, args); self.put(ls, w, n, votes, records)
        d["behind"] = sum(votes.values()); d["rules"] = {k: v / d["behind"] for k, v in votes.items()}; d["fit"] = self.fit.get(expression)
        sums = collections.Counter()
        try:
            chances = self.doubts[expression].chances(w, args)
        except (KeyError, TypeError, AttributeError, ValueError, IndexError):   # the names do not fit the answers: the calculation has no answer
            chances = {}; d["failed"] = True
        for change, p in chances.items():
            if change is None:
                d["open"] = p
            elif p > 1e-4:
                self.put(other_rules.lines_for(w, other_rules.written(change, args)), w, p, sums, records)
        d["sums"] = dict(sums); return d, records

    @staticmethod
    def put(ls, w, n, votes, records):
        new = copy.deepcopy(w)
        if ls and not new.run("\n".join(ls)):
            k = x3.e29.key(new); votes[k] += n; records.setdefault(k, new)


async def one_message(room, book, direct, h, w, message, cases, first):
    """(record or None, what was seen). `cases` are for the direct versions; `first` = the weight they need to overrule a saying that nobody has explained."""
    read = await book.names(w, message); see = dict(read=read and [read[0], read[1]], how=None, sure=None)
    if read is None or not book.cases.get(read[0]):
        log = []; votes, _ = await x3.vote(room, direct, h["setting"], w, message, cases, 0, log); own = votes[max(votes, key=lambda q: votes[q][0])] if votes else None; sure = x3.margin(votes, own[1]) if own else 0.0
        see.update(how="direct" if read is None else "first", sure=round(sure, 3), log=log); need = x3.level(direct, None) if read is None else first; return own[1] if own and sure >= need else None, see, own and own[1]
    d, records = await book.look(*[read[0], w, read[1]]); k = book.way.choose(d); see.update(how="saying", d=d); return records.get(k), see, records


def told(see, right, got):
    """What is kept of one message: no records, only whether each candidate was right."""
    out = {k: v for k, v in see.items() if k not in ("d", "log")}
    if "d" in see:
        good = lambda k: same(got[k], right); d = see["d"]; out.update(failed=d.get("failed", False), cases=d["cases"], behind=d["behind"], fit=d["fit"], open=round(d["open"], 4), rules=sorted([[round(v, 4), good(k), round(d["sums"].get(k, 0.0), 4)] for k, v in d["rules"].items()], reverse=True)[:4], sums=sorted([[round(v, 4), good(k), round(d["rules"].get(k, 0.0), 4)] for k, v in d["sums"].items()], reverse=True)[:4])  # noqa: E731
    else:
        out["right"] = got is not None and same(got, right)
    return out


async def track(a):
    """As `rule_memory.track`: each use with the right record before it; the notebook holds the answers this memory was given, and the first three uses of the other sayings."""
    x3.prepare(a); open_kept(a.keep); ways = a.cast[0][3].split(":")
    async with x3.Room(a, a.cast) as room:
        await asyncio.gather(*[track_one(a, room, w, a.out if len(ways) == 1 else a.out.replace(".json", f"-{w.replace('/', '_')}.json")) for w in ways])
    close_kept(a.keep)


async def track_one(a, room, way, out):
    hist = x3.load(a.data)[a.first:a.first + a.count]; common = x3.load("common.json"); rows, seen = [], {}; reader, direct = (*a.cast[0][:3], way), a.cast[1]
    about = dict(data=a.data, sum=hashlib.sha256((x3.OUT / a.data).read_bytes()).hexdigest()[:16], readers=[",".join(reader), *a.readers[1:]], overrule=a.overrule, first=a.first, count=a.count); due = sum("saying" in e or "hush" in e for h in hist for e in h["events"])

    async def answered(i, h, j):
        if (i, j) not in seen:
            e = h["events"][j]; seen[i, j] = asyncio.ensure_future(rm.Book(room, (*reader[:3], "99/0/101"), h["setting"], seed=j).names(x3.place(h, e["before"]), e["message"], True))
        return await seen[i, j]

    async def one_saying(i, h, k):
        book = Weigher(room, reader, h["setting"], seed=1000 * i + k + 7); ev = h["events"]; note, done = [], set()
        for j, e in enumerate(ev):
            if (e.get("saying") if "saying" in e else -1 - e["hush"] if "hush" in e else None) != k:
                continue
            before = [(q, u) for q, u in enumerate(ev[:j]) if "saying" in u and u["saying"] != k and u["nth"] <= 3]
            for q, u in before:
                if q not in done:
                    done.add(q); r = await answered(i, h, q); r and book.file(book.known(r[0]), dict(x3.use_entry(h, u), args=r[1]))
            w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; cases = x3.choose(sorted([x3.use_entry(h, u) for _, u in before] + note, key=lambda c: c["order"]), e["message"], w, common)
            new, see, got = await one_message(room, book, direct, h, w, e["message"], cases, a.overrule / 100); asked, wrong = x3.verdict([new], right); true_args = {q: v for q, v in e["args"].items() if v is not None}
            rows.append(dict(history=a.first + i, at=j, saying=e.get("saying", -1), nth=e.get("nth", 0), given=len(note), asked=asked, wrong=wrong, named=see["read"] and see["read"][1] == true_args, kind=h.get("sayings_from", ""), see=told(see, right, got)))
            if asked and "saying" in e:
                c = x3.use_entry(h, e); note.append(c); r = await answered(i, h, j) or see["read"]; r and book.file(book.known(r[0]), dict(c, args=r[1]))
            if len(rows) % 20 == 0:
                x3.save(out + ".running", dict(about, done=False, due=due, rows=rows))
    t = time.time(); await asyncio.gather(*[one_saying(i, h, k) for i, h in enumerate(hist) for k in range(-len(h["sayings"]), len(h["sayings"]))]); assert len(rows) == due, (len(rows), due)
    x3.save(out, dict(about, done=True, due=due, rows=rows)); (x3.OUT / (out + ".running")).unlink(missing_ok=True); print(json.dumps(dict(way=way, seconds=round(time.time() - t), uses=len(rows)))); a.blind or x3.report(rows)


def everyday(a, common):
    """Messages without a saying: (history, workplace, event, record before it, cases for the notebook, cases for the direct versions).
    With `--known` those of experiment 030's fourth mark; otherwise the ones worded by `word`, in the workplaces of the test, with the notebook this memory would have by then: up to three answers for each saying used so far."""
    if a.known:
        for i, h, e, cases in after.ordinary(a.data, a.steps, a.seed, common):
            if a.first <= i < a.first + a.count:
                yield i, h, e, e29.board(h, e["before"]), [c for c in cases if "w" in c], cases
        return
    for i, h in enumerate(x3.load(a.data)[a.first:a.first + a.count]):
        for j, e in enumerate(h["events"]):
            if e.get("ordinary"):
                w = x3.place(h, e["before"]); cases = [x3.use_entry(h, u) for u in h["events"][:j] if "saying" in u and u["nth"] <= 3]; yield a.first + i, h, e, w, cases, x3.choose(cases, e["message"], w, common)


async def ordinary(a):
    """Do ordinary messages suffer? Each is read by the whole memory, with the right record before it."""
    x3.prepare(a); open_kept(a.keep); out, seen = [], {}; gate = asyncio.Semaphore(a.width); direct = a.cast[1]
    async with x3.Room(a, a.cast) as room:
        async def answered(i, h, c):   # an answer of the notebook is read once for each workplace
            k = i, c["message"], c["w"].text(True)
            if k not in seen:
                seen[k] = asyncio.ensure_future(rm.Book(room, (*a.cast[0][:3], "99/0/101"), h["setting"]).names(c["w"], c["message"], True))
            return await seen[k]

        async def one(i, h, e, w, filed, cases):
            async with gate:
                right = edited(w, e["edit"])[0]; book = Weigher(room, a.cast[0], h["setting"])
                for c in filed:
                    r = await answered(i, h, c); r and book.file(book.known(r[0]), dict(c, args=r[1]))
                new, see, got = await one_message(room, book, direct, h, w, e["message"], cases, a.overrule / 100); asked, wrong = x3.verdict([new], right)
                out.append(dict(history=i, at=h["events"].index(e), notebook=bool(cases), kind=e["kind"], said="ask" if asked else "wrong" if wrong else "right", see=told(see, right, got)))
        await asyncio.gather(*[one(*z) for z in everyday(a, x3.load("common.json"))])
    close_kept(a.keep); x3.save(a.out, out); print(len(out), a.blind or collections.Counter(r["said"] for r in out), a.blind or collections.Counter((r["see"]["how"], r["said"]) for r in out))


async def pair(a):
    """The same messages for the two readers of experiment 029, with the wording they were practised on: both have to agree, otherwise it is a question."""
    x3.prepare(a); out = []
    async with x3.Room(a, a.cast) as room:
        async def one(i, h, e, w, _, cases):
            right, got = edited(w, e["edit"])[0], []
            for who, how, port in a.cast:
                new, bad = x3.take(w, await room[who, port].ask(e29.short_prompt(h["setting"], w.text(True), e["message"], how)), how); got.append(None if bad else new)
            asked, wrong = x3.verdict(got, right); out.append(dict(history=i, at=h["events"].index(e), notebook=bool(cases), kind=e["kind"], said="ask" if asked else "wrong" if wrong else "right"))
        await asyncio.gather(*[one(*z) for z in everyday(a, x3.load("common.json"))])
    x3.save(a.out, out); print(len(out), a.blind or collections.Counter(r["said"] for r in out))


async def word(a):
    """A served model words `--steps` ordinary messages of every history, as in experiment 029: no message is kept that fails the check by program."""
    hist = x3.load(a.data); rng, n = random.Random(a.seed), collections.Counter()
    async with e29.Client(a.width, a.think, tokens=1500, port=8000, family="oss") as c:
        async def one(h, e, k):
            ways = [m for m in e29.SHARE if m != "slip" or e["kind"] in e29.SLIP]; ways = [m for m in ways if m != "self" or e["kind"] in e29.SELF and e29.writer(h, e)]; draw = random.Random(k); manner = draw.choices(ways, [e29.SHARE[m] for m in ways])[0]; style = draw.choice(e29.STYLES)
            for t in range(6):
                m = (await c.ask(e29.write_prompt(h, e, style, manner), 1500, .9 if t else .7, seed=k * 7 + t + a.seed)).strip().strip('"').strip()
                if m and not e29.problems(h, e, m, manner):
                    e.update(message=f"{e29.writer(h, e)} wrote: {m}" if manner == "self" else m, style=style, manner=manner, tries=t + 1, ordinary=True); n["worded"] += 1; return
            n["left out"] += 1
        work = []
        for i, h in enumerate(hist):
            es = [e for e in h["events"] if "key" not in e and "hush" not in e]; work += [one(h, e, i * 1000 + h["events"].index(e)) for e in rng.sample(es, min(a.steps, len(es)))]
        await asyncio.gather(*work)
    x3.save(a.out, hist); print(json.dumps(dict(n, tokens=c.used)))


def judge(a, draws=10000):
    """The memory against its rivals: `--teams core=file+file big=file+...`. Cost of a saying = questions + 10 x silent mistakes. Intervals are drawn over the workplaces; one gives a history to each half.
    `--novel` = a file {"half workplace saying": true or false}: does the helpers' saying behave like a routine Core 1 practised; is the generator's saying free of the blocks `has` and `after`? Refuses unfinished or unequal runs."""
    teams, about, how = {}, {}, {}
    for z in a.teams:
        name, files = z.split("=", 1); rows = {}
        for f in files.split("+"):
            d = x3.load(f); assert d["done"] and len(d["rows"]) == d["due"], ("not finished", f); about.setdefault(name, set()).add((d["data"], d["sum"])); how.setdefault(name, set()).add(json.dumps([d["readers"], d.get("overrule"), d.get("at_least")]))
            for r in d["rows"]:
                k = r["kind"], r["history"], r["saying"], r["at"]; assert k not in rows, ("twice", f, k); rows[k] = r
        teams[name] = rows
    names = list(teams); first = teams[names[0]]; assert all(set(v) == set(first) for v in teams.values()) and all(about[n] == about[names[0]] for n in names), ("not the same messages", {n: len(v) for n, v in teams.items()})
    assert all(len(v) == 1 for v in how.values()), ("one team, several ways of deciding", how)
    novel = x3.load(a.novel) if a.novel else {}; use = [k for k in first if k[2] >= 0]; places = sorted({k[1] for k in use}); assert not a.novel or all(f"{k[0]} {k[1]} {k[2]}" in novel for k in use), "a saying without a label"; assert not a.places or len(places) == a.places, ("workplaces", len(places)); out = dict(workplaces=len(places), sayings=len({k[:3] for k in use}), uses=len(use), always_asking=round(len(use) / len({k[:3] for k in use}), 2))
    rng = random.Random(31); picks = [collections.Counter(rng.choices(places, k=len(places))) for _ in range(draws)]; known = lambda k: novel.get(f"{k[0]} {k[1]} {k[2]}")  # noqa: E731
    parts = {"all": lambda k: True, "helpers": lambda k: k[0] == "helpers", "generator": lambda k: k[0] == "generator"} | ({"helpers, practised kinds": lambda k: k[0] == "helpers" and known(k), "helpers, new kinds": lambda k: k[0] == "helpers" and not known(k), "generator, without has and after": lambda k: k[0] == "generator" and known(k),
                                                                                 "generator, with has or after": lambda k: k[0] == "generator" and not known(k)} if novel else {})
    for part, ok in parts.items():
        ks = [k for k in use if ok(k)]; n = len({k[:3] for k in ks})
        if not n:
            continue
        by = {t: collections.defaultdict(lambda: [0, 0]) for t in names}
        for t in names:
            for k in ks:
                by[t][k[1]][0] += teams[t][k]["asked"]; by[t][k[1]][1] += teams[t][k]["wrong"]
        q, m = ({t: sum(v[i] for v in by[t].values()) for t in names} for i in (0, 1)); out[part] = dict(sayings=n, teams={t: dict(questions=q[t], silent_mistakes=m[t], cost=round((q[t] + 10 * m[t]) / n, 2)) for t in names}, shares={})
        for t in names[1:]:
            row = {}
            for what, w in (("cost", (1, 10)), ("cost at price 5", (1, 5)), ("cost at price 20", (1, 20)), ("questions", (1, 0)), ("silent mistakes", (0, 1))):
                f = lambda p, t_: sum(c * (w[0] * by[t_][h][0] + w[1] * by[t_][h][1]) for h, c in p.items())  # noqa: E731, B023
                z = sorted(f(p, names[0]) / max(1e-9, f(p, t)) for p in picks); one = collections.Counter(places); row[what] = [round(f(one, names[0]) / max(1e-9, f(one, t)), 3), round(z[int(.025 * draws)], 3), round(z[int(.975 * draws)], 3)]
            out[part]["shares"][t] = row
    quiet = [k for k in first if k[2] < 0]; out["messages that change nothing"] = {t: dict(n=len(quiet), asked=sum(teams[t][k]["asked"] for k in quiet), wrong=sum(teams[t][k]["wrong"] for k in quiet), cost_of_a_saying_with_them=round(sum(v["asked"] + 10 * v["wrong"] for v in teams[t].values()) / out["sayings"], 2)) for t in names}
    x3.save(a.out, out); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("track", "ordinary", "pair", "word", "judge")); p.add_argument("--data"); p.add_argument("--teams", nargs="*", default=[]); p.add_argument("--novel"); p.add_argument("--places", type=int); p.add_argument("--out", required=True); p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--known", action="store_true"); p.add_argument("--keep"); p.add_argument("--blind", action="store_true"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--think", default="off")
    for n, v in dict(first=0, count=48, steps=63, seed=5, width=64, tokens=700, overrule=101).items():
        p.add_argument("--" + n, type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
