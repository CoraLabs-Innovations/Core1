"""Experiment 034: one stream of messages, and nobody gets help.

In 030 to 032 every saying was tested on its own, and the big model was told for free which messages use a saying and how many answers it already had about it. A real memory is told nothing.
Here every workplace is one stream: messages with private sayings, messages that only mention one (somebody asks, remembers or tells news of others) and ordinary messages, in the order in which they
happened. Each memory reads all of them, one after the other. It has to notice by itself that a message needs an answer. Whenever it asks, a person gives the right change, and only then something
goes into its notebook. It is never told about a silent mistake. The record before each message is right for everybody, so that one mistake is counted once.

`stream --team core`: Core 1 alone, the memory of 032 with three repairs (see `Core`). `stream --team big`: the big model, which names the saying, counts its own answers about it, asks until it
has `--at-least` of them, and then writes only what two readings agree on (see `Big`). `judge`: questions + 10 x silent mistakes over all messages; shares and intervals over the workplaces."""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import random
import re
import time
from pathlib import Path

from . import experiment_029 as e29, experiment_030 as x3, experiment_031 as x4, experiment_032 as x5, rule_memory as rm
from .changing_world import edited, loosely, same

SAID = {}   # replies of the big model by question
SET = argparse.Namespace(sure=.9, first=.75)   # what the direct versions of Core 1 need when the pair of 029 does not agree; and to overrule a saying that nobody has explained


def sort_of(e):
    return "saying" if "saying" in e else "mention" if "hush" in e else "ordinary" if e.get("ordinary") else None


def begins(text):
    return {x3.stem(q)[:4] for q in re.findall(r"[a-z]+", text.lower()) if q not in x3.LITTLE}


def spoken(message, expressions):
    """The expression of the notebook whose words all occur in this message, the longest first. None = there is none."""
    words = begins(message); found = [(len(begins(z)), z) for z in expressions if begins(z) and begins(z) <= words]; return max(found)[1] if found else None


# ---------------------------------------------------------------- Core 1
class Core:
    """The memory of 032. New: (1) an expression that nobody has explained is looked up in the message itself, because the reader does not always cut an expression in the same way; (2) without a
    saying, the direct versions alone decide only when they are very sure, otherwise the pair of 029 has to write the same; (3) an answer about plain words is not filed as a saying: when no expression was
    found and a reader of 029, which knows nothing of sayings, had written the right change, the words were plain; and when nothing changes there is no rule to learn."""
    def __init__(self, a, room, h, i):
        self.a, self.room, self.h, self.book, self.note, self.direct = a, room, h, x5.Careful(room, a.cast[0], h["setting"], seed=1000 * i + 7), [], a.cast[1]

    def ahead(self, *_):
        pass

    async def read(self, w, message, cases):
        room, book, h = self.room, self.book, self.h; read = await book.names(w, message); see = dict(read=read and [read[0], read[1]], how=None, sure=None)
        if read and not book.cases.get(read[0]):
            k = spoken(message, [z for z in book.cases if book.cases[z]]); read = (k, read[1]) if k else read; see["found"] = bool(k); see["read"] = [read[0], read[1]]
        if read is None or not book.cases.get(read[0]):
            log = []; votes, _ = await x3.vote(room, self.direct, h["setting"], w, message, cases, 0, log); own = votes[max(votes, key=lambda q: votes[q][0])] if votes else None; sure = x3.margin(votes, own[1]) if own else 0.0
            if read is None:
                see["pair"] = bool(own) and x5.settled(h, w, message, own[1]); go = own and (sure >= SET.sure or see["pair"])
            else:
                see["heard"] = any(x5.alike(read[0], z) for z in book.waved); go = own and sure >= SET.first and not see["heard"]
                if go:
                    book.waved.append(read[0])
            see.update(how="direct" if read is None else "first", sure=round(sure, 3)); return own[1] if go else None, see, own and own[1]
        d, records = await book.look(*[read[0], w, read[1]]); k = book.way.choose(d) if d["cases"] >= x5.SET.answers else None; see.update(how="saying", d=d); return records.get(k), see, records

    async def told(self, w, message, see, case, right):
        """A person has given the right change."""
        self.note.append(case); plain = any(new is not None and not bad and same(new, right) for new, bad in (x3.take(w, out, how) for out, how in zip(x5.PAIR[x5.name_of(self.h["setting"], w, message)], ("edit", "operations"))))
        if same(right, w) or see["how"] == "direct" and plain:
            see["filed"] = "nothing changed" if same(right, w) else "plain words"; return
        r = await rm.Book(self.room, (*self.a.cast[0][:3], "99/0/101"), self.h["setting"], seed=case["order"]).names(w, message, True) or see["read"]
        if not r:
            see["filed"] = "no name found"; return
        k = self.book.known(r[0]); k = k if self.book.cases.get(k) else spoken(message, [z for z in self.book.cases if self.book.cases[z]]) or k; self.book.file(k, dict(case, args=r[1])); see["filed"] = k

    def what(self, see, right, got):
        return x4.told(see, right, got)


# ---------------------------------------------------------------- the big model
NAME = """You help to keep a shared record for a group of people. Most of their messages say in plain words what changed. But every group also has a few private expressions: odd or picture-like phrases, each of which stands for a fixed change of the record that an outsider cannot guess.
Does the new message report that something was done here in such a private expression? Reply with one line only, without any formatting:
expression: the main words of the expression, without the names of people, items, duties, meetings and stocks, without numbers and little words, always written in the same way
or:
none

How to decide
- An odd phrase that is said of somebody or something on the lists is a private expression, also when it looks like a joke or like a harmless little event, and also when it is wrapped in other talk. You cannot know what it changes: that is the point. When in doubt, name it.
- Reply `none` when the message itself says in plain words what changed, even if there is small talk around it.
- Reply `none` when it was not done here and now: a question whether it happened, a memory of last year, news about another group.

Solved examples from other places (their lists are left out)
Message: The rope got greased.
expression: greased

Message: Hey just wanted to put it on record that 8 coins went on the striped bell this morning, nothing to act on, just logging it
expression: striped bell

Message: A: Milo walked the glass camel with the lens today. B: Noted.
expression: glass camel

Message: Sofia fed the sleepy lighthouse again.
expression: sleepy lighthouse

Message: As of today the harvest meeting has stepped over the velvet puddle.
expression: velvet puddle

Message: Lamp cleaning just met the polite goose. Nothing else to report.
expression: polite goose

Message: Tom carved a whistle during the break.
expression: carved whistle

Message: The audit starts 3 hours earlier than it did until now.
none

Message: Long day, and the kettle broke twice. Anyway, Sana has the rope now.
none

Message: Sana has taken over all of Mara's duties.
none

Message: Did the lens ever go on the outer bell?
none

Message: I still laugh about the day last year when Milo walked the glass camel.
none

Message: At the harbour office the audit has stepped over the velvet puddle. Not our business.
none

The group: {setting}
{names}

Message: {message}"""
AFTER = """

A person had to explain what this message changes. If it used a private expression, name it. Reply `none` only if the message says in plain words what changed."""


def named(out):
    """The expression in a reply, however it is formatted. None = `none`, or nothing that can be used."""
    m = re.search(r"(?im)^\W*expression\W+(\w.*)$", out.replace("*", "").replace("`", "")); z = m and re.sub(r"[^a-z' -]+", " ", m[1].lower().replace("’", "'")).strip(" '-"); return z if z and z != "none" and begins(z) else None


class Big:
    """The big model with a notebook of its own.
    1. It says whether the message uses a private expression, and which, `--names` times. The program counts its answers about this expression; with fewer than `--at-least` it asks.
    2. Otherwise it reads the message with the notebook, once for each reader. The first two have to come to the same values (old values are written by the program). Every reading may also answer `ask`. Further readers are only written down.
    3. If no reading named an expression, but one of its notebook with too few answers stands in the message and the readings want to change something, it asks as well."""
    def __init__(self, a, room, h, i):
        self.a, self.room, self.h, self.note, self.names, self.cast = a, room, h, [], [], a.cast; self.c = room[a.cast[0][0], a.cast[0][2]]

    async def name(self, w, message, after=False):
        lists = "\n".join([f"People: {', '.join(w.people.values())}"] + [f"{k}: {', '.join(rm.bare(s) for s in w.every_of(v))}" for k, v in rm.KINDS if w.every_of(v)]); text = NAME.replace("{setting}", self.h["setting"]).replace("{names}", lists).replace("{message}", message) + (AFTER if after else "")
        outs = await asyncio.gather(*[self.c.ask(text, seed=10 + k) for k in range(self.a.names)]); return [named(z) for z in outs], [not z.strip() for z in outs]

    def answers(self, name):
        """How many answers about this expression are in the notebook: those filed under it, or under words that all occur in it."""
        words = begins(name); return sum(z is not None and (x5.alike(z, name) or begins(z) <= words) for z in self.names)

    def best(self, found):
        """The reading that the notebook knows best, or None."""
        found = [z for z in found if z]; return max(found, key=self.answers) if found else None

    def ahead(self, w, message, cases):
        """Asks now what will probably be needed soon; the replies are kept by question. If the notebook changes in between, the message is read again with the new one."""
        async def look():
            try:
                await self.read(w, message, cases)
            except Exception:  # noqa: BLE001 - the same question is asked again when its turn comes
                pass
        t = asyncio.ensure_future(look()); EARLY.add(t); t.add_done_callback(EARLY.discard)

    async def read(self, w, message, cases):
        found, cut = await self.name(w, message); name = self.best(found); n = self.answers(name) if name else 0; see = dict(read=name, tries=found, unnamed=all(cut), answers=n, how="saying" if name else "direct")
        if name and n < self.a.at_least:
            return None, dict(see, how="first"), None
        logs = [[] for _ in self.cast]; got = await asyncio.gather(*[x3.read(self.room, r, self.h["setting"], w, message, cases, s, logs[s]) for s, r in enumerate(self.cast)]); see.update(got=got, cut=[z is None and not (q and q[-1][-1].strip()) for z, q in zip(got, logs)])
        new = got[0] if None not in got[:2] and values(got[0]) == values(got[1]) else None
        if new is not None and not name and values(new) != values(w):
            k = spoken(message, [z for z in self.names if z]); see["stands"] = k
            if k and self.answers(k) < self.a.at_least:
                return None, dict(see, how="stands"), got
        return new, see, got

    async def told(self, w, message, see, case, right):
        """A person has given the right change."""
        k = None if same(right, w) else see["read"] or see.get("how") == "stands" and see["stands"] or self.best((await self.name(w, message, True))[0]); self.note.append(case); self.names.append(k); see["filed"] = k

    def what(self, see, right, got):
        """Each reading: `right`, `old` (right but for an old value), `wrong`, `ask`, or `cut` when the reply ran out of room twice; and the mark of its values, to see which readings agree."""
        z, cut = see.pop("got", None), see.pop("cut", ())
        return dict(see, got=z and [["cut" if c else "ask" if q is None else "right" if same(q, right) else "old" if values(q) == values(right) else "wrong", q and hashlib.sha256(values(q).encode()).hexdigest()[:12]] for q, c in zip(z, cut)])


EARLY = set()


def values(q):
    """Everything in a record but the old values."""
    return json.dumps([loosely(q, q.now), q.loan, sorted(sorted(x) for x in q.links)], sort_keys=True, default=str)


def kept(c, ask):
    async def once(text, seed=0):
        k = hashlib.sha256(json.dumps([text, seed, c.n, c.think]).encode()).hexdigest()[:24]
        if k not in SAID:
            SAID[k] = asyncio.ensure_future(ask(text, seed=seed))
        try:
            return await asyncio.shield(SAID[k]) if asyncio.isfuture(SAID[k]) else SAID[k]
        except Exception:
            SAID.pop(k, None); raise
    return once


def keep(a):
    """Every reply that has arrived goes into a file, so that a stopped run goes on where it was."""
    if a.team == "big" and a.keep:
        got = {k: v.result() if asyncio.isfuture(v) else v for k, v in SAID.items() if not asyncio.isfuture(v) or v.done() and not v.cancelled() and not v.exception()}; p = x3.OUT / a.keep; t = p.with_suffix(".part"); t.write_bytes(gzip.compress(json.dumps(got).encode(), 3)); t.replace(p)
    elif a.team == "core":
        x4.close_kept(a.keep)


async def stream(a):
    """Every workplace on its own, its messages one after the other."""
    x3.prepare(a); assert a.team == "core" or a.shots and a.ordinary_shots, "the big model needs its solved examples"; hist = x3.load(a.data)[a.first:a.first + a.count]; common = x3.load("common.json"); rows, t0 = [], time.time()
    if a.team == "core":
        x4.open_kept(a.keep)
        for f in a.pairs:
            x5.PAIR.update(json.loads(gzip.decompress((x3.OUT / f).read_bytes())))
    elif a.keep and (x3.OUT / a.keep).exists():
        SAID.update(json.loads(gzip.decompress((x3.OUT / a.keep).read_bytes())))
    work = [[e for e in h["events"] if sort_of(e)] for h in hist]; due = sum(map(len, work)); about = dict(team=a.team, data=a.data, sum=hashlib.sha256((x3.OUT / a.data).read_bytes()).hexdigest()[:16], readers=a.readers, at_least=[a.at_least, a.names] if a.team == "big" else None, set=dict(vars(SET)) if a.team == "core" else None, first=a.first, count=a.count,
                 pairs=[hashlib.sha256((x3.OUT / f).read_bytes()).hexdigest()[:16] for f in a.pairs] if a.team == "core" else None, asked=dict(think=a.think, tokens=a.tokens, examples=[hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in (a.shots, a.ordinary_shots)]) if a.team == "big" else None)

    lost = sum(x5.name_of(h["setting"], x3.place(h, e["before"]), e["message"]) not in x5.PAIR for h, es in zip(hist, work) for e in es) if a.team == "core" else 0; assert not lost, ("messages the pair has not read", lost)

    async def one(i, h, es, room):
        team = (Core if a.team == "core" else Big)(a, room, h, a.first + i); order = {id(e): j for j, e in enumerate(h["events"])}
        for j, e in enumerate(es):
            w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]
            for u in es[j + 1:j + 1 + a.ahead]:
                v = x3.place(h, u["before"]); team.ahead(v, u["message"], x3.choose(team.note, u["message"], v, common))
            cases = x3.choose(team.note, e["message"], w, common); new, see, got = await team.read(w, e["message"], cases); asked, wrong = x3.verdict([new], right); had = sum(c.get("saying") == e.get("saying") for c in team.note) if "saying" in e else None
            if asked:
                await team.told(w, e["message"], see, dict(x3.use_entry(h, e), order=order[id(e)]), right)
            rows.append(dict(history=a.first + i, at=order[id(e)], sort=sort_of(e), saying=e.get("saying", -1), nth=e.get("nth", 0), given=had, kind=e["kind"], bare=e["message"] == e["plain"], asked=asked, wrong=wrong, see=team.what(see, right, got)))
            if len(rows) % 50 == 0:
                x3.save(a.out + ".running", dict(about, done=False, due=due, rows=rows))

    async def save_now_and_then():
        while True:
            await asyncio.sleep(240); keep(a)
    async with x3.Room(a, a.cast) as room:
        if a.team == "big":
            for c in room.values():
                c.ask = kept(c, c.ask)
        saver = asyncio.ensure_future(save_now_and_then())
        try:
            await asyncio.gather(*[one(i, h, es, room) for i, (h, es) in enumerate(zip(hist, work))])
        finally:
            saver.cancel(); keep(a)
        used = {f"{w} {p}": c.used for (w, p), c in room.items()}
    assert len(rows) == due, (len(rows), due); rows.sort(key=lambda r: (r["history"], r["at"])); x3.save(a.out, dict(about, done=True, due=due, seconds=round(time.time() - t0), tokens=used, rows=rows)); (x3.OUT / (a.out + ".running")).unlink(missing_ok=True); print(json.dumps(dict(seconds=round(time.time() - t0), messages=len(rows), tokens=used))); a.blind or report(rows)


# ---------------------------------------------------------------- the count
def report(rows):
    for s in ("saying", "mention", "ordinary", None):
        v = [r for r in rows if s in (None, r["sort"])]
        if v:
            q, m = sum(r["asked"] for r in v), sum(r["wrong"] for r in v); print(f"{s or 'all':9s} messages {len(v)}  questions {q}  silent mistakes {m}  cost per 100 messages {100 * (q + 10 * m) / len(v):.1f}")


def helped(r):
    """A message of the big model once more, with its known handicaps taken away: replies that ran out of room count as right, and so does a reading that is right but for an old value it had to copy."""
    s = r["see"]
    if r["asked"] and s["how"] in ("first", "stands"):
        return r
    if s.get("unnamed"):
        return dict(r, asked=False, wrong=False)
    z = [("right", "") if q in ("right", "old", "cut") else (q, k) for q, k in s["got"][:2]]; asked = any(q == "ask" for q, _ in z) or len(set(z)) > 1; return dict(r, asked=asked, wrong=not asked and z[0][0] == "wrong")


def share_of(of, to, picks, places):
    """Cost of `of` divided by cost of `to`, both {workplace: cost}, with a 95% interval over the workplaces. An end that is infinite is written as null."""
    f = lambda pick: sum(c * of[h] for h, c in pick.items()) / max(1e-9, sum(c * to[h] for h, c in pick.items())); z = sorted(map(f, picks)); n = len(z); out = [f(collections.Counter(places)), z[int(.025 * n)], z[int(.975 * n)]]; return [None if x > 1e6 else round(x, 3) for x in out]  # noqa: E731


def judge(a, draws=10000):
    """`--teams core=file+file big=file+...`: the first team against the others. Refuses unfinished, unequal or mixed runs, and runs that are not those of the plan. `--novel` = {saying: does it behave like a routine of the
    helpers that Core 1 practised?}, `--wide` = the same with the program's own routines, `--pair` = the pair of 029 on the ordinary messages."""
    teams, about = {}, {}; assert a.places and a.novel, "how many workplaces, and which sayings are new?"
    for z in a.teams:
        name, files = z.split("=", 1); rows, seen = {}, set()
        for f in files.split("+"):
            d = x3.load(f); assert d["done"] and len(d["rows"]) == d["due"], ("not finished", f); seen.add(json.dumps({k: d[k] for k in ("team", "data", "sum", "readers", "at_least", "set", "asked", "pairs")}))
            for r in d["rows"]:
                k = r["history"], r["at"]; assert k not in rows, ("twice", f, k); rows[k] = r
        assert len(seen) == 1, ("one team, several ways", seen); teams[name], about[name] = rows, json.loads(seen.pop()); assert about[name]["team"] == ("core" if name == "core" else "big"), ("the wrong team", name)
    if a.plan:
        p = json.loads(Path(a.plan).read_text())
        for n in teams:
            q = p["teams"][n]; assert about[n]["readers"] == q["readers"] and about[n]["at_least"] == q.get("at_least") and about[n]["set"] == q.get("set") and p["checksums"]["data"][about[n]["data"]].startswith(about[n]["sum"]), ("not as planned", n)
    names = ["core"] + [n for n in teams if n != "core"]; first = teams["core"]; assert all(set(v) == set(first) for v in teams.values()) and all(about[n]["sum"] == about["core"]["sum"] for n in names), "not the same messages"
    for n in names[1:]:
        teams[n + ", helped"] = {k: helped(r) for k, r in teams[n].items()}
    names = list(teams); places = sorted({k[0] for k in first}); assert len(places) == a.places, ("workplaces", len(places)); rng = random.Random(34); picks = [collections.Counter(rng.choices(places, k=len(places))) for _ in range(draws)]
    novel, wide = x3.load(a.novel), x3.load(a.wide) if a.wide else None; known = lambda r, table: table[f"helpers {r['history']} {r['saying']}"]; saying = lambda r: r["sort"] == "saying"  # noqa: E731
    parts = {"all messages": lambda r: True, "sayings": saying, "ordinary": lambda r: r["sort"] == "ordinary", "mentions": lambda r: r["sort"] == "mention", "sayings of new kinds": lambda r: saying(r) and not known(r, novel), "sayings of practised kinds": lambda r: saying(r) and known(r, novel),
             "sayings worded by a model": lambda r: saying(r) and not r["bare"], "sayings in bare sentences": lambda r: saying(r) and r["bare"]} | ({"sayings that are new also to the program's routines": lambda r: saying(r) and not known(r, novel) and not known(r, wide)} if wide else {})
    out = dict(workplaces=len(places), messages=len(first), sayings=len({(r["history"], r["saying"]) for r in first.values() if saying(r)}), teams=about, parts={}); by = {}
    for part, ok in parts.items():
        ks = [k for k in first if ok(first[k])]; n = len({(first[k]["history"], first[k]["saying"]) for k in ks}) if part.startswith("saying") else None; p = out["parts"][part] = dict(messages=len(ks), sayings=n, teams={}, shares={})
        for t in names:
            asked, wrong = by[part, t] = collections.Counter(), collections.Counter()
            for k in ks:
                asked[k[0]] += teams[t][k]["asked"]; wrong[k[0]] += teams[t][k]["wrong"]
            q, m = sum(asked.values()), sum(wrong.values()); p["teams"][t] = dict(questions=q, silent_mistakes=m, cost=q + 10 * m, cost_per_100=round(100 * (q + 10 * m) / max(1, len(ks)), 2), right_without_a_question=round(100 * (len(ks) - q - m) / max(1, len(ks)), 2), **(dict(cost_per_saying=round((q + 10 * m) / n, 2)) if n else {}))
        for t in names[1:]:
            p["shares"][t] = {}
            for what, (u, v) in (("cost", (1, 10)), ("cost at price 5", (1, 5)), ("cost at price 20", (1, 20)), ("questions", (1, 0)), ("silent mistakes", (0, 1))):
                x, y = ({h: u * by[part, z][0][h] + v * by[part, z][1][h] for h in places} for z in ("core", t)); p["shares"][t][what] = share_of(x, y, picks, places) if any(y.values()) else None
    out["if sayings were rarer"] = {}   # the same costs for each sort of message, in another mixture; mentions are left out
    for m in (.05, .1, .25):
        per = {}
        for t in names:
            x, n = {}, {}
            for s, u in (("sayings", m), ("ordinary", 1 - m)):
                asked, wrong = by[s, t]; n = out["parts"][s]["messages"]
                for h in places:
                    x[h] = x.get(h, 0) + u * (asked[h] + 10 * wrong[h]) / max(1, n)
            per[t] = x
        out["if sayings were rarer"][f"{round(100 * m)} of 100 messages"] = {t: share_of(per["core"], per[t], picks, places) for t in names[1:]}
    if a.pair:
        pair = {(r["history"], r["at"]): r["said"] == "right" for r in x3.load(a.pair)}; ks = [k for k in first if first[k]["sort"] == "ordinary"]; assert set(pair) == set(ks), "the pair read other messages"
        own, his, n = ({h: 0 for h in places} for _ in range(3))
        for k in ks:
            own[k[0]] += not first[k]["asked"] and not first[k]["wrong"]; his[k[0]] += pair[k]; n[k[0]] += 1
        f = lambda c: 100 * sum(q * (own[h] - his[h]) for h, q in c.items()) / max(1, sum(q * n[h] for h, q in c.items())); z = sorted(map(f, picks)); out["ordinary messages, right without a question"] = dict(core=round(100 * sum(own.values()) / len(ks), 2), pair=round(100 * sum(his.values()) / len(ks), 2), difference=[round(x, 2) for x in (f(collections.Counter(places)), z[int(.025 * draws)], z[int(.975 * draws)])])  # noqa: E731
    x3.save(a.out, out); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("stream", "judge")); p.add_argument("--team", choices=("core", "big")); p.add_argument("--data"); p.add_argument("--pairs", nargs="*", default=[]); p.add_argument("--teams", nargs="*", default=[]); p.add_argument("--novel"); p.add_argument("--wide"); p.add_argument("--pair"); p.add_argument("--plan"); p.add_argument("--places", type=int); p.add_argument("--out", required=True); p.add_argument("--readers", nargs="*", default=[])
    p.add_argument("--keep"); p.add_argument("--blind", action="store_true"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--think", default="off")
    for n, v in {"first": 0, "count": 48, "width": 64, "tokens": 700, "at-least": 3, "names": 2, "ahead": 0}.items():
        p.add_argument("--" + n, type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
