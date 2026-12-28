"""Experiment 030: how many answers until it knows?

Every workplace has a few sayings of its own whose meaning nobody can guess from the words (house_sayings.py). Besides the record a memory keeps a small
notebook of the answers a person gave it. Every reader may answer `ask`. One `ask`, or readers that differ, sends the message to the person.
  gaps   invent practice histories and let the served model word their sayings, as sentences with gaps that a program fills
  pairs  turn them, and ordinary messages of experiment 029, into (instruction, answer) pairs for the small reader
  quiz   one message with 0 to 5 right cases and a right record; every reader alone and together
  track  only the sayings of each history, each with the right record before it; only the notebook differs between methods
  panel  whole histories: the memory lives with its own record and its own notebook
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import json
import math
import random
import re
import time
from pathlib import Path

from . import changing_world as cw
from . import experiment_029 as e29
from . import house_sayings as hs
from .changing_world import RULES, State, bare, changes, edited, same

OUT = Path("runs/030")
HOUSE = """Expressions of this place
- These people also use expressions of their own. Each stands for a routine that is always the same, however the message is worded. The words do not tell what it does.
- The notebook shows earlier messages that a person explained, the lines of the record that mattered then, and the right change. A line that is not shown had none of the people concerned. A case may be about another expression or about none.
- A routine does one main thing to what the message names (about 1 in 7 do only that), and mostly one or two more things to lines that are always the same ones. Numbers in a routine are fixed, or a fixed multiple of the number named. A meeting shifts by a fixed time, goes to a fixed day and time, or follows another meeting.
- Someone who gets something, joins or leaves can be: always the same person; the person named; whoever has or does the named thing at that moment, or did just before; whoever does a certain duty (as common as always the same person); whoever has a certain item (half as common). Something can also be lent until somebody is back, and somebody can pass on all their items or all their duties.
- About 1 in 6 routines has a part that depends on a condition: how many items that person has, whether they are in a certain group, how large the number is, how many there are, the time of day, the day of the week.
- Work out which readings explain ALL cases, and what each of them would do to the record as it is NOW. If they all give the same change, write it. If there is no case of the expression, or readings that are both plausible give different changes now, reply with the one word: ask
- A wrong change costs as much as ten questions. A question that was not needed costs one. So ask unless you are about 95% sure, but do not ask when the cases settle it.
- A question, a story about the past or news about another team changes nothing, also when it uses such an expression."""
HEAD = "Notebook (earlier messages that a person explained, with what was right):\n\n"
LIMIT, ROOM = 8, 3200   # cases and characters that any reader sees


def load(p):
    return json.loads((OUT / p).read_text())


def save(p, x):
    (OUT / p).parent.mkdir(parents=True, exist_ok=True); t = OUT / (p + ".part"); t.write_text(json.dumps(x)); t.replace(OUT / p)


def settings(packs):
    """Settings in which no item, stock, meeting and duty differ only by the plural."""
    one = lambda x: re.sub(r"e?s$", "", bare(x)); kinds = ("items", "stocks", "meetings", "duties")  # noqa: E731
    return [p for p in packs if cw.good_pack(p) and len({one(x) for k in kinds for x in p[k]}) == sum(len(p[k]) for k in kinds)]


# ---------------------------------------------------------------- the notebook
ODD = {"did": "do", "done": "do", "does": "do", "doing": "do", "went": "go", "gone": "go", "goes": "go", "gave": "give", "given": "give", "took": "take", "taken": "take", "ran": "run", "sent": "send",
       "made": "make", "got": "get", "gotten": "get", "brought": "bring", "kept": "keep", "left": "leave", "told": "tell", "wrote": "write", "written": "write", "rang": "ring", "rung": "ring", "sung": "sing", "sang": "sing",
       "drew": "draw", "drawn": "draw", "threw": "throw", "thrown": "throw", "laid": "lay", "paid": "pay", "shut": "shut", "wound": "wind", "swept": "sweep", "hung": "hang", "blew": "blow", "blown": "blow", "broke": "break", "broken": "break"}
LITTLE = set("a an the and or but of to for from in on at by with it its is was are were be been has have had that this these those there here now just so then we i you he she they them us our my me your his her their not no as if up out off all one s t re ve ll d m".split())


def stem(w):
    w = ODD.get(w, w); x = re.sub(r"(?:ing|ed|es|s|d|e|y|ie|ied|ies)$", "", w)
    return re.sub(r"(.)\1$", r"\1", x) if len(x) > 2 else w


def signs(message, w):
    """What a message has in common with other uses of the same saying: word stems and neighbouring pairs, without the names of people and lines."""
    names = {x for s in w.kind for x in re.findall(r"\w+", bare(s))} | {x for p in w.people for x in re.findall(r"\w+", p.lower())}; names |= {stem(x) for x in names}
    words = re.findall(r"[a-z]+", re.sub(r"^\w+ wrote: ", "", message).lower().replace("’", "'")); words = [stem(x) if x not in LITTLE else x for x in words if x not in names and stem(x) not in names]
    return {x for x in words if x not in LITTLE} | {f"{a} {b}" for a, b in zip(words, words[1:]) if not (a in LITTLE and b in LITTLE)}


def entry(old, message, named, right, people, **more):
    return dict(message=message, text=hs.case_text(old, message, named, right, people), **more)


def choose(note, message, w, common, limit=LIMIT, room=ROOM):
    """The cases shown to every reader: ranked by rare words they share with the message, newest first among equals, best case last in the text."""
    top = common["*"]; rare = lambda x: math.log((1 + top) / (1 + common.get(x, 0))) / math.log(1 + top); weight = lambda xs: sum(rare(x) ** 2 for x in xs); mine = signs(message, w)  # noqa: E731
    rank = [(weight(mine & (s := signs(c["message"], w))) / (1 + weight(s)) ** .5, i) for i, c in enumerate(note)]; out, size = [], 0
    for _, i in sorted(rank, reverse=True)[:limit]:
        size += len(note[i]["text"])
        if out and size > room:
            break
        out.append(note[i])
    return out[::-1]


def shown(cases):
    return HEAD + "\n\n".join(c["text"] for c in cases) if cases else ""


# ---------------------------------------------------------------- what the readers are asked
def core_prompt(setting, record, message, how, cases, rules=""):
    text = e29.short_prompt(setting, record, message, how, rules).replace(", or: no", ", or: ask, or: no", 1); at = text.index("\n\n") + 2
    return text[:at] + (shown(cases) + "\n\nThe record now:\n" if cases else "") + text[at:]


SOLVED = {}


def solved(shots, how):
    """Solved uses from other places, with the reason, for the large readers only."""
    def answer(s):
        why = s["taught"].split("\n")[0] + "\n" if s["taught"].startswith("Because") else ""
        return why + ("ask" if s["taught"].endswith("ask") else s["edit"] if how == "edit" else s["ops"])
    return "Solved examples with expressions, from other places where they mean other things:\n\n" + "\n\n".join(
        f"{HEAD}{s['book'].split(chr(10) + chr(10), 1)[1].strip()}\n\nRecord:\n{State.read(s['before'], s['slots'], s['people']).text(True)}\n\nNew message: {s['message']}\n\nAnswer (with the reason, which you leave out):\n{answer(s)}" for s in shots) + "\n\nNow the real one.\n\n"


def big_prompt(setting, record, message, how, cases, may_ask=True):
    house = HOUSE if may_ask else "\n".join(x for x in HOUSE.split("\n") if "ask" not in x) + "\n- Never ask. When several readings are left, write the change that is most likely."
    return (f"You keep a record for a group of people. One new message has arrived. Update the record.\n\n{RULES}\n\n{house}\n\n{e29.EDIT_FORM if how == 'edit' else e29.OPS_FORM}\n\n{e29.SHOTS.get(how, '')}{SOLVED.get(how, '')}"
            f"The group: {setting}\n\n{shown(cases) or HEAD + 'empty'}\n\nRecord:\n{record}\n\nNew message: {message}\n\n" + ("Changed lines:" if how == "edit" else "Operations:"))


def take(w, out, how):
    """What a reply leads to: the new record (None = ask) and the lines that could not be used."""
    out = re.sub(r"(?im)^\W*because\b.*$", "", out).strip()
    if not out or re.search(r"(?im)^\W*ask\W*$", out):
        return None, []
    if how == "edit":
        return edited(w, out)
    new = copy.deepcopy(w); return new, new.run(out)


async def read(room, reader, setting, w, message, cases, seed, may_ask=True):
    """One reading of one message."""
    who, how, port = reader; c = room[who, port]; record = w.text(True)
    ask = core_prompt(setting, record, message, how, cases) if who == "core" else big_prompt(setting, record, message, how, cases, may_ask)
    out = await c.ask(ask, seed=seed); new, bad = take(w, out, how)
    if bad and who != "core":
        out = await c.ask(f"{ask}\n{out.strip()}\n\nThis could not be used:\n" + "\n".join(bad) + "\n\nGive the complete corrected lines only:", seed=seed + 1); new, bad = take(w, out, how)
    return new


class Room:
    """The served models that a cast of readers needs."""

    def __init__(self, a, cast):
        self.all = {(w, p): e29.Client(a.width, "off" if w == "core" else a.think, tokens=700 if w == "core" else a.tokens, port=int(p), family="oss" if w == "oss" else "qwen") for w, _, p in cast}

    async def __aenter__(self):
        for c in self.all.values():
            await c.__aenter__()
        return self.all

    async def __aexit__(self, *x):
        for c in self.all.values():
            await c.__aexit__()


def prepare(a):
    a.cast = [tuple(r.split(",")) for r in a.readers]
    if a.shots:
        for how in ("edit", "operations"):
            SOLVED[how] = solved(json.loads(Path(a.shots).read_text())["shots"], how)
    if a.ordinary_shots:
        for how in ("edit", "operations"):
            e29.SHOTS[how] = e29.solved(argparse.Namespace(shots=a.ordinary_shots, per=1), how).replace("Now the real one.\n\n", "")


# ---------------------------------------------------------------- practice
HUSH = """At {setting} people have an expression of their own: "{words}". Outsiders do not know what it stands for.
It is used like this: {form}
Write 6 different short messages. In 1 and 2 someone asks whether this has happened; they do not know it. In 3 and 4 someone tells that this happened at TEAM, a different group that has nothing to do with them. In 5 and 6 someone remembers that this happened last year.
Write THING, PERSON, NUMBER and TEAM exactly like that; THING, PERSON and NUMBER where they stand above, each once, with no "the" in front of THING; TEAM only in 3 and 4. Use the expression in every message, in any grammatical form.
Never explain the expression and never say or hint what happens to anything; mention no other person or thing by name.
Reply with a JSON list of 6 strings."""


def listed(text):
    m = re.search(r"\[.*\]", text, re.S)
    try:
        return [x.strip() for x in json.loads(m[0]) if isinstance(x, str)]
    except Exception:  # noqa: BLE001
        return []


async def gaps(a):
    packs = settings(json.loads(Path(a.packs).read_text()))[a.skip:]; hist = []
    for i in range(a.first, a.first + a.count):
        pk = cw.with_groups(packs[i % len(packs)], random.Random(i), "practice")
        hist.append(cw.history(pk, a.steps, 300000 + i, house=lambda w, s, seed: hs.House(w, s, seed, sayings=6, times=8, held=False), wide=.1, extra=.2))
    n = collections.Counter()
    async with e29.Client(a.width, "off", tokens=1200, port=a.port) as c:
        async def one(h, i, s, seed):
            rng = random.Random(seed); form = s["form"].format(x="THING", p="PERSON", n="NUMBER"); good, quiet = [], []
            for t in range(3):
                good += [x for x in listed(await c.ask(hs.gaps(h, s), temperature=.9, seed=seed + t)) if hs.usable(s, x)]
                if len(good) >= 6:
                    break
            for t in range(2):
                got = listed(await c.ask(HUSH.format(setting=h["setting"], words=s["words"], form=form), temperature=.9, seed=seed + 50 + t))
                want = {g for g in ("THING", "PERSON", "NUMBER") if g in form}
                quiet = [x if all(x.count(g) == (g in want) for g in ("THING", "PERSON", "NUMBER")) and x.count("TEAM") == (k in (2, 3)) and hs.keyed(s["key"], x) else "" for k, x in enumerate(got)] if len(got) == 6 else quiet
                if quiet and any(quiet):
                    break
            rng.shuffle(good); k = 0
            for e in h["events"]:
                if e.get("saying") == i:
                    n["uses"] += 1
                    if good:
                        e["message"] = hs.fill(h, e, good[k % len(good)], rng); k += 1; n["worded"] += 1
                    else:
                        e["message"] = e["plain"]
                elif e.get("hush") == i:
                    at = 0 if e["plain"].startswith("Someone asks") else 2 if e["plain"].startswith("News") else 4; got = [x for x in quiet[at:at + 2] if x]; n["quiet"] += 1; n["quiet worded"] += bool(got)
                    team = re.search(r"different group, (.+?): at their", e["plain"])
                    e["message"] = hs.fill(h, dict(e, kind="say_" + s["sign"]), rng.choice(got).replace("TEAM", team[1] if team else ""), rng) if got else e["plain"]
            s["gaps"] = good
        await asyncio.gather(*[one(h, i, s, 1000 * j + 10 * i) for j, h in enumerate(hist) for i, s in enumerate(h["sayings"])])
        print(json.dumps(dict(n, histories=len(hist), tokens=c.used)))
    for h in hist:   # ordinary messages of these histories stay unworded; only their effect on the record is needed
        for e in h["events"]:
            e.setdefault("message", e["plain"])
    save(a.out, hist)


def place(h, text):
    return State.read(text, h["slots"], h["people"])


def use_entry(h, e, **more):
    w = place(h, e["before"]); return entry(w, e["message"], e["named"] + [e.get("args", {}).get("p")], e["ops"], h["people"], w=w, args=e.get("args"), ops=set(e["ops"].split("\n")), saying=e.get("saying"), **more)


def answer(e, how, taught, line):
    """`taught` comes with operations; the changed-lines reader gets its own form, and the working line can be left out."""
    if taught != "ask" and "\n" in taught:
        why, rest = taught.split("\n", 1); rest = rest if rest == "ask" else e["ops"] if how == "operations" else e["edit"]; return f"{why}\n{rest}" if line else rest
    return taught


def saying_pairs(h, rng, how, common, line, per):
    uses = [e for e in h["events"] if "saying" in e]; plain = [e for e in h["events"] if "saying" not in e and e["kind"] != "hush"]; w0 = {}
    get = lambda e: w0.setdefault(id(e), use_entry(h, e))  # noqa: E731
    for e in [x for x in h["events"] if "saying" in x or x["kind"] == "hush"]:
        i = e.get("saying", e.get("hush")); mine = [u for u in uses if u["saying"] == i and u is not e]
        for n in rng.choices(range(6), (2, 3, 3, 3, 2, 1), k=per):
            same_ = rng.sample(mine, min(n, len(mine))); others = [u for u in uses if u["saying"] != i]
            more = rng.sample(others, min(len(others), rng.choice((1, 2, 3, 4)))) if rng.random() < .45 else []
            more += rng.sample(plain, min(len(plain), rng.choice((1, 2, 3)))) if rng.random() < .3 else []
            pool = [get(u) for u in same_ + more]; rng.shuffle(pool); w = place(h, e["before"]); cases = choose(pool, e["message"], w, common)
            if "saying" in e:
                known = [(c["w"], c["args"], c["ops"]) for c in cases if c["saying"] == i]; out = answer(e, how, hs.lesson(w, h["sayings"][i], known, (w, e["args"]), e["ops"]), line)
            else:
                out = "none" if how == "operations" else "no change"
            yield core_prompt(h["setting"], w.text(True), e["message"], how, cases), out, "ask" if out.endswith("ask") else "hush" if "hush" in e else "known"


def strange_cases(h, rng, n):
    """Cases of sayings that have nothing to do with the message, for a history that has none of its own."""
    out = []
    for _ in range(20 * n):
        if len(out) >= n:
            break
        e = rng.choice(h["events"]); w = place(h, e["before"]); w.pack = dict(setting=h["setting"], other_team=""); sign = rng.choice(list(hs.SIGNS)); r = hs.draw(w, rng, sign, held=False); s = dict(sign=sign, **hs.wording(w, rng, sign, set())); left = rng.choice((1, 1, 2, 3))
        for _ in range(12):
            a = hs.arguments(w, sign, rng)
            if left and hs.possible(r, w, a):
                x = a.get("x"); text = s["form"].format(x=x if sign == "stock" or not x or x.lower().startswith("the ") else "the " + x, p=a.get("p"), n=a.get("n")) + "."
                out.append(entry(w, text[0].upper() + text[1:], [v for v in (x, a.get("p")) if v], "\n".join(hs.lines(r, w, a)), h["people"])); left -= 1
    return out[:n]


def ordinary_pairs(h, rng, how, common):
    """Messages of experiment 029, half of them with a notebook that does not fit."""
    es = [e for e in h["events"] if e.get("ok") is not False and not (e["manner"] == "plain" and rng.random() < .5)]
    for e in es:
        for x in [e] + ([e["hurt"]] if "hurt" in e and rng.random() < .5 else []):
            w = e29.board(h, x["before"]); cases = []
            if rng.random() < .5:
                old = [use_entry(h, u) for u in rng.sample(es, min(len(es), rng.choice((0, 1, 2, 3)))) if u is not e]; cases = choose(old + strange_cases(h, rng, rng.choice((0, 1, 2, 4))), e["message"], w, common)
            yield core_prompt(h["setting"], w.text(True), e["message"], how, cases, RULES if rng.random() < .1 else ""), x["edit"] if how == "edit" else x["ops"], "ordinary"


def one_file(job):
    path, kind, how, line, per, seed, share, common = job; rng = random.Random(f"{seed} {path}"); out = []
    for h in json.loads(Path(path).read_text()):
        if rng.random() < share:
            out += saying_pairs(h, rng, how, common, line, per) if kind == "house" else ordinary_pairs(h, rng, how, common)
    return out


def pairs(a):
    from concurrent.futures import ProcessPoolExecutor
    common = json.loads((OUT / "common.json").read_text()); how = a.how; jobs = [(p, "house", how, not a.no_line, a.per, a.seed, 1, common) for p in a.house] + [(p, "plain", how, True, 1, a.seed, a.share, common) for p in a.plain]
    with ProcessPoolExecutor(a.workers) as pool:
        got = list(pool.map(one_file, jobs))
    say, plain = ([x for g, j in zip(got, jobs) if j[1] == k for x in g] for k in ("house", "plain")); rng = random.Random(a.seed); rng.shuffle(say); rng.shuffle(plain)
    say, plain = say[:a.many[0]], plain[:a.many[1]]; both = say + plain; rng.shuffle(both); save(a.out, [x[:2] for x in both])
    print(json.dumps(dict(pairs=len(both), kinds=collections.Counter(x[2] for x in both), letters=sum(len(x[0]) + len(x[1]) for x in both), working_line=sum(x[1].startswith("Because") for x in both))))
    for k in ("known", "ask", "hush", "ordinary"):
        x = next((x for x in both if x[2] == k and "Notebook" in x[0]), None); a.show and x and print(f"\n######## {k}\n{x[0]}\n-----\n{x[1]}")


# ---------------------------------------------------------------- the short track
async def quiz(a):
    """The items of the first probe (probe.json): every reader alone. Compares a small reader with the large ones on the same questions."""
    prepare(a); xs = json.loads(Path(a.data).read_text())["items"]; common = load("common.json"); out = []
    async with Room(a, a.cast) as room:
        async def one(x):
            w = State.read(x["before"], x["slots"], x["people"]); body = x["book"].split("\n\n", 1)[1].strip(); note = [dict(message=re.match(r"Message: (.*)", t)[1], text=t) for t in body.split("\n\n")] if body != "empty" else []
            got = await asyncio.gather(*[read(room, r, x["setting"], w, x["message"], choose(note, x["message"], w, common), seed=k) for k, r in enumerate(a.cast)]); right = edited(w, x["edit"])[0]
            out.append(dict(cases=x["cases"], settled=x["share"] >= .95, got=[("ask", "ask") if z is None else ("right" if same(z, right) else "wrong", e29.key(z)) for z in got], history=x["history"], saying=x["saying"], nth=x["nth"]))
        t = time.time(); await asyncio.gather(*[one(x) for x in xs])
    save(a.out, out); print(json.dumps(dict(seconds=round(time.time() - t))))
    for k, r in enumerate(a.cast):
        for part in (True, False):
            v = [x["got"][k][0] for x in out if x["settled"] == part and x["cases"]]; print(r, "SETTLED" if part else "OPEN   ", {z: round(100 * v.count(z) / len(v), 1) for z in ("ask", "right", "wrong")}, len(v))
        v = [x["got"][k][0] for x in out if not x["cases"]]; print(r, "NO CASE", {z: round(100 * v.count(z) / len(v), 1) for z in ("ask", "right", "wrong")}, len(v))


def verdict(got, right):
    """Do all readers agree on one record, and is it right? None = ask."""
    if any(z is None for z in got) or len({e29.key(z) for z in got}) > 1:
        return True, False
    return False, not same(got[0], right)


async def track(a):
    prepare(a); hist = load(a.data)[a.first:a.first + a.count]; common = load("common.json"); rows = []
    async with Room(a, a.cast) as room:
        async def one(i, h):
            note = []
            for j, e in enumerate(h["events"]):
                if "saying" not in e and e["kind"] != "hush":
                    continue
                w = place(h, e["before"]); right = edited(w, e["edit"])[0]; cases = choose(note, e["message"], w, common); k = e.get("nth", 0); first = a.first_k and "saying" in e
                if first and k <= a.first_k:
                    asked, wrong, said = True, False, []
                else:
                    got = await asyncio.gather(*[read(room, r, h["setting"], w, e["message"], cases, s, not a.first_k) for s, r in enumerate(a.cast)])
                    asked, wrong = verdict(got, right); said = ["ask" if z is None else "right" if same(z, right) else "wrong" for z in got]
                    if a.first_k and asked:   # this rival may not ask
                        asked, wrong = False, True
                if asked:
                    note.append(entry(w, e["message"], e["named"] + [e.get("args", {}).get("p")], e["ops"], h["people"]) | dict(saying=e.get("saying")))
                rows.append(dict(history=a.first + i, at=j, saying=e.get("saying", -1), nth=k, cases=sum(c.get("saying") == e.get("saying", -2) for c in cases), asked=asked, wrong=wrong, said=said))
            save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h) for i, h in enumerate(hist)])
    save(a.out, rows); print(json.dumps(dict(seconds=round(time.time() - t), tokens={f"{w} {p}": c.used for (w, p), c in room.items()}))); report(rows)


def report(rows, price=10):
    say = [r for r in rows if r["saying"] >= 0]; n = len({(r["history"], r["saying"]) for r in say}); q, m = sum(r["asked"] for r in say), sum(r["wrong"] for r in say); quiet = [r for r in rows if r["saying"] < 0]
    by = {k: [r for r in say if r["nth"] == k] for k in sorted({r["nth"] for r in say})}
    print(json.dumps(dict(sayings=n, questions_per_saying=round(q / n, 2), silent_mistakes_per_saying=round(m / n, 3), cost=round((q + price * m) / n, 2), asked_at_use={k: round(100 * sum(r["asked"] for r in v) / len(v)) for k, v in by.items()},
                          wrong_at_use={k: round(100 * sum(r["wrong"] for r in v) / len(v), 1) for k, v in by.items()}, quiet=dict(n=len(quiet), asked=sum(r["asked"] for r in quiet), wrong=sum(r["wrong"] for r in quiet)))))


# ---------------------------------------------------------------- whole histories
async def panel(a):
    prepare(a); hist = load(a.data)[a.first:a.first + a.count]; common = load("common.json"); rows = []
    async with Room(a, a.cast) as room:
        async def one(i, h):
            w = place(h, h["start"]); ok = dict.fromkeys(h["slots"], True); row = e29.blank(a.first + i, unsure=0, uses=[]); rows.append(row); note = []
            for j, e in enumerate(h["events"][:a.steps]):
                old = w; ops = hs.right_ops(h, e, old)
                if "saying" in e:
                    z = copy.deepcopy(old); z.run(ops); e = dict(e, ops=ops, edit=changes(old, z))
                cases = choose(note, e["message"], old, common) if not a.no_notebook else []
                got = await asyncio.gather(*[read(room, r, h["setting"], old, e["message"], cases, s) for s, r in enumerate(a.cast)]); asked = any(z is None for z in got) or len({e29.key(z) for z in got}) > 1
                if asked:
                    w = edited(old, e["edit"])[0]; w.now.update({s: w.value(s, e["answers"][s]) for s in e["named"]} if e["kind"] in ("confirm", "recap") else {})
                    note.append(entry(old, e["message"], e["named"] + [e.get("args", {}).get("p")], ops, h["people"])); row["unsure"] += 1
                else:
                    w = got[0]
                ok, wrong = e29.tally(row, h, e, old, w, ok); row["said"].append([not asked, wrong])
                if "saying" in e:
                    row["uses"].append([e["saying"], e["nth"], asked, wrong])
                if j + 1 in e29.MARKS or j + 1 == len(h["events"]):
                    row["accuracy"][j + 1] = sum(ok.values()) / len(ok); row["final"] = w.text(); save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h) for i, h in enumerate(hist)])
    e29.curve(rows, next(iter(room.values())), t); print(json.dumps(dict(asked_per_100=round(100 * sum(r["unsure"] for r in rows) / sum(r["steps"] for r in rows), 2), tokens={f"{w} {p}": c.used for (w, p), c in room.items()})))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("gaps", "pairs", "quiz", "track", "panel")); p.add_argument("--out", required=True); p.add_argument("--data"); p.add_argument("--packs", default="runs/029/packs-train.json")
    p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--think", default="high"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--house", nargs="*", default=[]); p.add_argument("--plain", nargs="*", default=[])
    p.add_argument("--how", default="operations"); p.add_argument("--no-line", action="store_true"); p.add_argument("--no-notebook", action="store_true"); p.add_argument("--show", action="store_true"); p.add_argument("--share", type=float, default=1.0); p.add_argument("--many", type=int, nargs=2, default=[40000, 27000])
    for n, v in dict(first=0, count=100, steps=120, width=160, port=8000, skip=24, seed=1, per=1, workers=8, tokens=8000, first_k=0).items():
        p.add_argument("--" + n.replace("_", "-"), type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
