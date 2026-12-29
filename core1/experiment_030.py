"""Experiment 030: how many answers until it knows?

Every workplace has a few sayings of its own whose meaning nobody can guess from the words (house_sayings.py). Besides the record a memory keeps a small
notebook of the answers a person gave it. Every reader may answer `ask`. One `ask`, or readers that differ, sends the message to the person.
  gaps   invent practice histories and let the served model word their sayings, as sentences with gaps that a program fills
  pairs  turn them, and ordinary messages of experiment 029, into (instruction, answer) pairs for the small reader
  quiz   one message with 0 to 5 right cases and a right record; every reader alone and together
  build  histories for a test, worded one message at a time by a model that does not know what the sayings mean
  track  only the sayings of each history, each with the right record before it; only the notebook differs between methods
  panel  whole histories: the memory lives with its own record and its own notebook
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import hashlib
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


def examples(a):
    """Ten solved uses for the large readers, each from another practice workplace: every kind of thing, half of them settled, some of them with a condition, some still open, and one message that changes nothing."""
    common, rng, hist, out, seen = load("common.json"), random.Random(a.seed), [h for p in a.house for h in json.loads(Path(p).read_text())], [], set(); rng.shuffle(hist)
    want = [("item", "if"), ("person", "settled"), ("stock", "settled"), ("meeting", "settled"), ("duty", "if"), ("item", "open"), ("stock", "open"), ("person", "open"), ("duty", "first"), (None, "hush")]; want = [(s if s in hs.SIGNS or s is None else rng.choice(sorted(hs.SIGNS)), k) for s, k in want]; rng.shuffle(want)
    for sign, kind in want:
        for h in hist:
            if h["setting"] in seen:
                continue
            ev = h["events"]; hit = None
            for j, e in enumerate(ev):
                i = e.get("saying", e.get("hush")); before = [u for u in ev[:j] if "saying" in u]; mine = [u for u in before if u["saying"] == i]
                if ("hush" in e) != (kind == "hush") or i is None or (sign and h["sayings"][i]["sign"] != sign) or e["message"] == e["plain"] or len({u["saying"] for u in before} - {i}) < 2:
                    continue
                rest = sorted({u["saying"] for u in before} - {i})[:3]; k = 0 if kind == "first" else rng.choice((1, 2)) if kind == "open" else rng.choice((2, 3, 4)); w = place(h, e["before"])
                if len(mine) < k:
                    continue
                cases = choose(sorted((use_entry(h, u) for u in mine[:k] + [u for u in before if u["saying"] in rest and u["nth"] <= 3]), key=lambda c: c["order"]), e["message"], w, common); known = [(c["w"], c["args"], c["ops"]) for c in cases if c["saying"] == i]
                if kind == "hush":
                    hit = "none" if known else None
                elif len(known) == k:
                    text = hs.lesson(w, h["sayings"][i], known, (w, e["args"]), e["ops"]); open_ = text.endswith("ask"); good = not known or hs.settled(w, h["sayings"][i]["sign"], known, (w, e["args"]))[2] == hs.useful(w, e["ops"].split("\n"))
                    hit = text if (kind == "first") or (kind == "open" and open_ and " OR " in text) or (kind in ("if", "settled") and not open_ and good and (" if " in text or ": if " in text) == (kind == "if")) else None
                if hit:
                    out.append(dict(setting=h["setting"], slots=h["slots"], people=h["people"], before=e["before"], book=shown(cases), message=e["message"], taught=hit, edit="no change" if kind == "hush" else e["edit"], ops="none" if kind == "hush" else e["ops"], kind=kind, sign=sign)); seen.add(h["setting"]); break
            if hit:
                break
        assert hit, (sign, kind)
    save(a.out, dict(shots=out)); print([(x["kind"], x["sign"], x["message"], x["taught"]) for x in out], len(solved(out, "operations")))


def big_prompt(setting, record, message, how, cases):
    return (f"You keep a record for a group of people. One new message has arrived. Update the record.\n\n{RULES}\n\n{HOUSE}\n\n{e29.EDIT_FORM if how == 'edit' else e29.OPS_FORM}\n\n{e29.SHOTS.get(how, '')}{SOLVED.get(how, '')}"
            f"The group: {setting}\n\n{shown(cases) or HEAD + 'empty'}\n\nRecord:\n{record}\n\nNew message: {message}\n\n" + ("Changed lines:" if how == "edit" else "Operations:"))


ASKS = re.compile(r"(?i)^\W*(?:operations?|changed lines?|answer|reply)?\W*(?:i(?:'d| would| will|'ll)?\W+)?ask\b")


def take(w, out, how):
    """What a reply leads to: the new record (None = ask) and the lines that could not be used. A reply that says `ask`, also with more words around it, is a question."""
    out = re.sub(r"(?im)^\W*because\b.*$", "", out).strip()
    if not out or any(ASKS.match(x) for x in out.split("\n")):
        return None, []
    if how == "edit":
        return edited(w, out)
    new = copy.deepcopy(w); return new, new.run(out)


async def read(room, reader, setting, w, message, cases, seed, log=None):
    """One reading of one message. A reply with lines that cannot be used goes back once, whoever wrote it; if that does not help it counts as a question."""
    who, how, port = reader; c = room[who, port]; record = w.text(True)
    ask = core_prompt(setting, record, message, how, cases) if who == "core" else big_prompt(setting, record, message, how, cases)
    out = await c.ask(ask, seed=seed); new, bad = take(w, out, how); first = out
    if bad:
        out = await c.ask(f"{ask}\n{out.strip()}\n\nThis could not be used:\n" + "\n".join(bad) + "\n\nGive the complete corrected lines only, or reply: ask", seed=seed + 1); new, bad = take(w, out, how)
    if log is not None:
        log.append([first[-400:]] + ([out[-400:]] if out != first else []))
    return None if bad else new


def clear_cut(tokens):
    """How sure the small reader is that the cases leave one reading: the probability, after its first reading, of ending the line and not going on with OR. Without a line of reason: of not saying ask."""
    text = ""
    for word, p in tokens:
        if text.strip().startswith("Because") and (word.startswith(" OR") or "\n" in word):
            return 1 - math.exp(p) if word.startswith(" OR") else math.exp(p)
        if not text.strip() and word.strip().lower().startswith("ask"):
            return 1 - math.exp(p)
        text += word
    return 1.0


async def surely(c, text, seed=0):
    """The small reader's reply, the probability it gives to its own words, and how clear it finds the case."""
    body = dict(model="m", messages=[dict(role="user", content=text)], max_tokens=c.n, seed=seed, temperature=0.0, logprobs=True, chat_template_kwargs=dict(enable_thinking=False))
    async with c.gate:
        for k in range(8):
            try:
                async with c.s.post(c.url, json=body) as r:
                    d = await r.json()
                x = d["choices"][0]; c.used[0] += d["usage"]["prompt_tokens"]; c.used[1] += d["usage"]["completion_tokens"]
                return ("", 0.0, 0.0) if x["finish_reason"] == "length" else ((x["message"].get("content") or "").split("</think>")[-1], math.exp(sum(z["logprob"] for z in x["logprobs"]["content"])), clear_cut([(z["token"], z["logprob"]) for z in x["logprobs"]["content"]]))
            except Exception as e:  # noqa: BLE001 - keep the run alive, report after eight tries
                err = repr(e); await asyncio.sleep(2 * k + 1)
        raise RuntimeError(err)


async def vote(room, reader, setting, w, message, cases, seed, log=None):
    """Several versions of the small reader answer (ports joined by +, an e behind a port = changed lines), each with the weight of its own sureness.
    Gives {record: [mean weight, the record, the reply]}; `ask` and useless replies count for no record."""
    _, how, ports, _ = reader; got, ask, clear_ = {}, 0.0, []; jobs = [(p.rstrip("e"), "edit" if p.endswith("e") else how) for p in ports.split("+")]
    for (p, form), (out, sure, one) in zip(jobs, await asyncio.gather(*[surely(room[reader[0], p], core_prompt(setting, w.text(True), message, form, cases), seed) for p, form in jobs])):
        new, bad = take(w, out, form); clear_.append(round(one, 3))
        if new is None or bad:
            ask += sure * (new is None); continue
        g = got.setdefault(e29.key(new), [0.0, new, out, []]); g[0] += sure / len(jobs); g[3].append(p)
    if log is not None:
        log.append(dict(ask=round(ask / len(jobs), 3), clear=clear_, votes=sorted([[round(v, 3), out[-300:], by] for v, _, out, by in got.values()], key=lambda x: -x[0])))
    return got, clear_


class Room:
    """The served models that a cast of readers needs."""

    def __init__(self, a, cast):
        need = {(r[0], p.rstrip("e")) for r in cast for p in r[2].split("+")}
        self.all = {(w, p): e29.Client(a.width, "off" if w in ("core", "vote", "gate") else a.think, tokens=700 if w in ("core", "vote", "gate") else a.tokens, port=int(p), family="oss" if w == "oss" else "qwen") for w, p in need}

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
    """The case a person's answer leaves in the notebook. For a routine written as code it also shows the single lines the routine looked at."""
    w = place(h, e["before"]); r = h["sayings"][e["saying"]]["routine"] if "saying" in e else ["none"]; seen = hs.looked_at(r[1], w, e["args"]) if r[0] == "code" else []
    return entry(w, e["message"], e["named"] + [e.get("args", {}).get("p")] + seen, e["ops"], h["people"], w=w, order=e.get("at", h["events"].index(e)), args=e.get("args"), ops=set(e["ops"].split("\n")), saying=e.get("saying"), **more)


def answer(e, how, taught, line):
    """`taught` comes with operations; the changed-lines reader gets its own form, and the working line can be left out."""
    if taught != "ask" and "\n" in taught:
        why, rest = taught.split("\n", 1); rest = rest if rest == "ask" else e["ops"] if how == "operations" else e["edit"]; return f"{why}\n{rest}" if line else rest
    return taught


WORDS = "zero one two three four five six seven eight nine ten".split()


def vary(h, rng):
    """Say it as people do: some numbers as words, some duties, meetings and stocks by a shorter name. Quiet messages that are bare templates are mostly left out, and so are
    memories of last year that do not say so."""
    every = [x for s in h["slots"] for x in bare(s).lower().split()]; keep = []
    for e in h["events"]:
        a = e.get("args", {}); x = a.get("x", "")
        if e["kind"] == "say_stock" and rng.random() < .4:
            e["message"] = re.sub(rf"(?<![\w:.]){a['n']}(?![\w:.])", WORDS[a["n"]], e["message"], count=1); e["message"] = e["message"][0].upper() + e["message"][1:]
        if x and h["slots"][x] in ("duty", "meeting", "stock") and rng.random() < .35 and len(bare(x).split()) > 1 and every.count(bare(x).lower().split()[-1]) == 1:
            e["message"] = re.sub(r"(?i)(?<!\w)" + re.escape(bare(x)) + r"(?!\w)", bare(x).split()[-1], e["message"], count=1)
        if e["kind"] == "hush" and ((e["message"] == e["plain"] and rng.random() < .8) or (e["plain"].startswith("A memory") and "year" not in e["message"])):
            continue
        keep.append(e)
    h["events"] = keep; return h


def saying_pairs(h, rng, how, common, line, per):
    """The notebook is filled as in the test: only with cases from before the message, and mostly with the first uses of three other sayings as well."""
    vary(h, rng); ev = h["events"]; made = {}
    get = lambda e: made.setdefault(id(e), use_entry(h, e))  # noqa: E731
    for j, e in enumerate(ev):
        if "saying" not in e and e["kind"] != "hush":
            continue
        i = e.get("saying", e.get("hush")); before = [u for u in ev[:j] if "saying" in u]; mine = [u for u in before if u["saying"] == i]; plain = [u for u in ev[:j] if "saying" not in u and u["kind"] != "hush"]
        for n in rng.choices(range(8), (2, 3, 3, 3, 2, 1, 1, 1), k=per):
            if rng.random() < .65:
                rest = sorted({u["saying"] for u in before} - {i}); some = set(rng.sample(rest, min(3, len(rest)))); more = [u for u in before if u["saying"] in some and u["nth"] <= 3]
            else:
                others = [u for u in before if u["saying"] != i]; more = rng.sample(others, min(len(others), rng.choice((0, 0, 1, 2, 3, 4))))
                more += rng.sample(plain, min(len(plain), rng.choice((1, 2, 3)))) if rng.random() < .4 else []
            pool = sorted((get(u) for u in rng.sample(mine, min(n, len(mine))) + more), key=lambda c: c["order"]); w = place(h, e["before"]); cases = choose(pool, e["message"], w, common)
            if "saying" in e:
                known = [(c["w"], c["args"], c["ops"]) for c in cases if c["saying"] == i]; s = h["sayings"][i]
                if not known and rng.random() < .6:   # the easy ones: nothing is known yet
                    continue
                out = hs.lesson(w, s, known, (w, e["args"]), e["ops"])
                if known and not out.endswith("ask") and hs.settled(w, s["sign"], known, (w, e["args"]))[2] != hs.useful(w, e["ops"].split("\n")):
                    continue   # the cases point to another change than the true one
                out = answer(e, how, out, line)
            else:
                out = "none" if how == "operations" else "no change"
            yield core_prompt(h["setting"], w.text(True), e["message"], how, cases), out, "ask" if out.endswith("ask") else "hush" if "hush" in e else "known"


HELD_BACK = hs.HELD
SAID = {}   # sign -> [(saying, sentences with gaps)] of the practice sayings, to word cases beside ordinary messages


def strange_cases(h, rng, n):
    """Cases of sayings that have nothing to do with the message, for a history that has none of its own."""
    out = []
    for _ in range(20 * n):
        if len(out) >= n:
            break
        e = rng.choice(h["events"]); w = place(h, e["before"]); w.pack = dict(setting=h["setting"], other_team=""); sign = rng.choice(list(hs.SIGNS)); r = hs.draw(w, rng, sign, held=False); left = rng.choice((1, 1, 2, 3))
        s, said = rng.choice(SAID[sign]) if SAID.get(sign) and rng.random() < .8 else (dict(sign=sign, **hs.wording(w, rng, sign, set())), [])
        for _ in range(12):
            a = hs.arguments(w, sign, rng)
            if left and hs.possible(r, w, a):
                x = a.get("x"); text = s["form"].format(x=x if sign == "stock" or not x or x.lower().startswith("the ") else "the " + x, p=a.get("p"), n=a.get("n")) + "."
                text = hs.fill(h, dict(args=a, kind="say_" + sign), rng.choice(said), rng) if said else text
                out.append(entry(w, text[0].upper() + text[1:], [v for v in (x, a.get("p")) if v], "\n".join(hs.lines(r, w, a)), h["people"], w=w, args=a, ops=set(hs.lines(r, w, a)))); left -= 1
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
    path, kind, how, line, per, seed, share, common, said = job; rng = random.Random(f"{seed} {path}"); out = []
    if kind == "plain" and not SAID:
        for h in json.loads(Path(said).read_text()):
            for s in h["sayings"]:
                if s.get("gaps"):
                    SAID.setdefault(s["sign"], []).append((s, s["gaps"]))
    for h in json.loads(Path(path).read_text()):
        if rng.random() < share:
            out += saying_pairs(h, rng, how, common, line, per) if kind == "house" else ordinary_pairs(h, rng, how, common)
    return out


def pairs(a):
    from concurrent.futures import ProcessPoolExecutor
    common = json.loads((OUT / "common.json").read_text()); how = a.how; jobs = [(p, "house", how, not a.no_line, a.per, a.seed, 1, common, "") for p in a.house] + [(p, "plain", how, True, 1, a.seed, a.share, common, a.house[0]) for p in a.plain]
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


async def plain(a):
    """Ordinary messages of experiment 029's finished test, one at a time with the right record before each, read by the whole team: did practice with sayings make the small readers worse at them?
    `--old` = the readers of 029 with the wording they were practised on, both have to agree. Half of the messages carry a notebook that does not fit, for the new team only. The messages are the same for both."""
    prepare(a); hist, common, rng, out = json.loads(Path(a.data).read_text())[a.first:a.first + a.count], load("common.json"), random.Random(a.seed), []
    async with Room(a, a.cast) as room:
        async def one(i, h, e, cases):
            w = e29.board(h, e["before"]); right = edited(w, e["edit"])[0]; got = []
            if a.old:
                for who, how, port in a.cast:
                    new, bad = take(w, await room[who, port].ask(e29.short_prompt(h["setting"], w.text(True), e["message"], how)), how); got.append(None if bad else new)
            else:
                got = await together(room, a.cast, h["setting"], w, e["message"], cases, [])
            asked, wrong = verdict(got, right); out.append(dict(history=i, at=h["events"].index(e), said="ask" if asked else "wrong" if wrong else "right", notebook=bool(cases), kind=e["kind"]))
        work = []
        for i, h in enumerate(hist):
            es = h["events"]
            for e in rng.sample(es, min(a.steps, len(es))):
                extra = random.Random(f"{i} {e['message']}"); cases = choose([use_entry(h, u) for u in extra.sample(es, 2) if u is not e] + strange_cases(h, extra, 3), e["message"], e29.board(h, e["before"]), common) if extra.random() < .5 else []; work.append(one(i, h, e, cases))
        await asyncio.gather(*work)
    for part, v in (("all", out), ("empty notebook", [x for x in out if not x["notebook"]]), ("notebook that does not fit", [x for x in out if x["notebook"]])):
        if v:
            print(part, len(v), {k: round(100 * sum(x["said"] == k for x in v) / len(v), 2) for k in ("right", "ask", "wrong")})
    save(a.out, out)


def verdict(got, right):
    """Do all readers agree on one record, and is it right? None = ask."""
    if any(z is None for z in got) or len({e29.key(z) for z in got}) > 1:
        return True, False
    return False, not same(got[0], right)


def margin(votes, new):
    """How sure the small versions are of a record: its mean weight, less the weight of every other record they came to."""
    k = e29.key(new); return votes.get(k, [0.0])[0] - sum(v[0] for q, v in votes.items() if q != k)


def level(r, trust):
    """The sureness a small reader needs, as a share. `45` = always the same. `30/70/60` = trust earned per saying: 30 where the reader's own first choice was right the last time the person was
    asked about this saying (and for messages that use no known saying), 70 where it had no such trial yet, 60 where that choice was wrong or it had none to offer."""
    parts = [float(z) / 100 for z in r[3].split("/")]; return parts[0] if len(parts) == 1 or trust is None or trust == "right" else parts[1] if trust == "untried" else parts[2]


def own_choice(log, w, r):
    """The record that the small versions like best, from the log of their votes."""
    v = log[0]["votes"] if log and "votes" in log[0] else []
    return take(w, v[0][1], "edit" if v[0][2][0] + "e" in r[2].split("+") else r[1])[0] if v else None


async def with_aid(room, cast, setting, w, message, cases, log, trust=None):
    """The small versions first. When they are sure the record is written and no large model reads at all. When none of them has a record to offer it is a question. In between the
    large readers (aid) read the message; what they write is taken if all of them come to one record and the small versions gave that record at least the weight that stands behind the port."""
    vote_, aids = cast[0], cast[1:]; votes, _ = await vote(room, vote_, setting, w, message, cases, 0, log); own = votes[max(votes, key=lambda q: votes[q][0])][1] if votes else None
    if own is None or margin(votes, own) >= level(vote_, trust):
        return [own] * len(cast)
    logs = [[] for _ in aids]; got = await asyncio.gather(*[read(room, r, setting, w, message, cases, s + 1, logs[s]) for s, r in enumerate(aids)]); log.extend(x for part in logs for x in part)
    ok = all(z is not None for z in got) and len({e29.key(z) for z in got}) == 1 and votes.get(e29.key(got[0]), [0.0])[0] >= float(aids[0][3]) / 100
    return [got[0] if ok else None] * len(cast)


async def together(room, cast, setting, w, message, cases, log, trust=None):
    """What a team arrives at, one record or None (ask) per reader. The small reader can take part in three ways:
    core = one reading like the others; vote = it accepts the record of the others (or its own first choice when it works alone) with enough sureness of its own words behind that record: its mean weight, less the weight of every other record the versions came to;
    gate = it only says whether the cases leave one reading, and what is written is the record of the others (or its own first choice when it works alone)."""
    if cast[0][0] == "rules":   # the memory that tests its rules (rule_memory), for a single message with a given notebook
        from . import rule_memory
        return [await rule_memory.single(room, cast, setting, w, message, cases, log)]
    if any(r[0] == "aid" for r in cast):
        return await with_aid(room, cast, setting, w, message, cases, log, trust)
    small = ("vote", "gate"); logs = [[] for _ in cast]; got = await asyncio.gather(*[(vote if r[0] in small else read)(room, r, setting, w, message, cases, s, logs[s]) for s, r in enumerate(cast)]); log.extend(x for part in logs for x in part); rest = [z for z, r in zip(got, cast) if r[0] not in small]; out = []
    for z, r in zip(got, cast):
        if r[0] in small:
            votes, clear = z; own = votes[max(votes, key=lambda q: votes[q][0])] if votes else None; new = rest[0] if rest else own and own[1]
            sure = 0.0 if new is None else sum(clear) / len(clear) if r[0] == "gate" else margin(votes, new); z = new if sure >= level(r, trust) else None
        out.append(z)
    return out


async def track(a):
    """Every saying of every history on its own: its uses in order, each with the right record before it. The notebook holds the answers this method was
    given about it, and the first three uses of the other sayings that came earlier, which are the same for every method. A run that was stopped goes on from its saved rows.
    `--blind` prints only how many uses are done."""
    prepare(a); hist = load(a.data)[a.first:a.first + a.count]; common = load("common.json"); rows = []; same_run = dict(data=a.data, sum=hashlib.sha256((OUT / a.data).read_bytes()).hexdigest()[:16], readers=a.readers, at_least=a.at_least, first=a.first, count=a.count); old = {}
    if (OUT / (a.out + ".running")).exists():
        d = load(a.out + ".running")
        if all(d.get(k) == v for k, v in same_run.items()):
            old = {(r["history"], r["at"]): r for r in d["rows"]}; print("going on after", len(old))
    due = sum("saying" in e or "hush" in e for h in hist for e in h["events"])
    async with Room(a, a.cast) as room:
        async def one(i, h, k):
            note = []; ev = h["events"]; trust = None; small = next((r for r in a.cast if r[0] == "vote"), None)
            for j, e in enumerate(ev):
                if (e.get("saying") if "saying" in e else -1 - e["hush"] if "hush" in e else None) != k:
                    continue
                if (a.first + i, j) in old:
                    rows.append(old[a.first + i, j]); rows[-1]["asked"] and "saying" in e and note.append(use_entry(h, e)); trust = rows[-1].get("trust_after"); continue
                w = place(h, e["before"]); right = edited(w, e["edit"])[0]; log = []
                others = [use_entry(h, u) for u in ev[:j] if "saying" in u and u["saying"] != k and u["nth"] <= 3]; cases = choose(sorted(others + note, key=lambda c: c["order"]), e["message"], w, common)
                # a simple rule for the large readers: always ask until there are so many answers about this saying. Which messages use it, and how many answers there are, is told to them for free
                got = [None] * len(a.cast) if "saying" in e and len(note) < a.at_least else await together(room, a.cast, h["setting"], w, e["message"], cases, log, trust); asked, wrong = verdict(got, right)
                before = trust
                if asked and "saying" in e:
                    note.append(use_entry(h, e)); best = own_choice(log, w, small) if small and len(note) > 1 else None; trust = None if not small else "untried" if len(note) == 1 else "right" if best is not None and same(best, right) else "wrong"
                rows.append(dict(trust=before, trust_after=trust, history=a.first + i, at=j, saying=e.get("saying", -1), nth=e.get("nth", 0), cases=sum(c.get("saying") == k for c in cases), shown=len(cases), asked=asked, wrong=wrong,
                                 said=["ask" if z is None else "right" if same(z, right) else "wrong" for z in got], replies=log, kind=h.get("sayings_from", "")))
                if len(rows) % 20 == 0:
                    save(a.out + ".running", dict(same_run, done=False, due=due, rows=rows))
        t = time.time(); await asyncio.gather(*[one(i, h, k) for i, h in enumerate(hist) for k in range(-len(h["sayings"]), len(h["sayings"]))])
    assert len(rows) == due, (len(rows), due)
    save(a.out, dict(same_run, done=True, due=due, rows=rows)); (OUT / (a.out + ".running")).unlink(missing_ok=True); print(json.dumps(dict(seconds=round(time.time() - t), uses=len(rows), tokens={f"{w} {p}": c.used for (w, p), c in room.items()}))); a.blind or report(rows)


async def cross(a):
    """Development only: the small reader's votes on the very notebooks another method had, to choose the threshold. `--teams` = finished runs of `track` on the same data."""
    prepare(a); hist = load(a.data); common = load("common.json"); out = []
    async with Room(a, a.cast) as room:
        async def one(f, g, asked):
            h = hist[g["history"]]; ev = h["events"]; e = ev[g["at"]]; k = g["saying"]; w = place(h, e["before"]); right = edited(w, e["edit"])[0]
            note = [use_entry(h, u) for j, u in enumerate(ev[:g["at"]]) if "saying" in u and (u["saying"] == k and j in asked[g["history"]] or u["saying"] != k and u["nth"] <= 3)]
            cases = choose(sorted(note, key=lambda c: c["order"]), e["message"], w, common); log = []; got, _ = await vote(room, a.cast[0], h["setting"], w, e["message"], cases, 0, log); mine = [c for c in cases if c.get("saying") == k]
            sure = hs.settled(w, h["sayings"][k]["sign"], [(c["w"], c["args"], c["ops"]) for c in mine], (w, e["args"]))[1] if mine else 0.0; other = []
            for (_, how, _), said, r in zip([x.split(",") for x in a.cast_of[f]], g["said"], g["replies"]):
                z = take(w, r[-1], how)[0] if said != "ask" else None; other.append(dict(said=said, share=round(got.get(e29.key(z), [0.0])[0], 4) if z is not None else None, by=got.get(e29.key(z), [0, 0, 0, []])[3] if z is not None else []))
            out.append(dict(file=f, history=g["history"], at=g["at"], saying=k, nth=g["nth"], cases=len(mine), program=round(sure, 3), other=other, ask=log[0]["ask"], clear=log[0]["clear"], votes=[[v, by, same(take(w, o, "edit" if by[0] + "e" in a.cast[0][2].split("+") else a.cast[0][1])[0], right)] for v, o, by in log[0]["votes"]]))
        a.cast_of = {}; work = []
        for f in a.teams:
            d = load(f); a.cast_of[f] = d.get("readers") or a.shots_of.split(";"); asked = collections.defaultdict(set)
            for g in d["rows"]:
                if g["asked"]:
                    asked[g["history"]].add(g["at"])
            work += [one(f, g, asked) for g in d["rows"] if g["saying"] >= 0]
        await asyncio.gather(*work)
    save(a.out, out); print(len(out), {f"{w} {p}": c.used for (w, p), c in room.all.items()} if hasattr(room, "all") else "")


HINT = re.compile(r"\b(?:swap|replac|mov|hand|giv|gave|return|transfer|pass|reassign|reschedul|postpon|delay|shift|add|remov|discard|took|take|taking|borrow|lend|lent|cover|deduct|restock|refill|used up|gone|missing|earlier|later|instead|restock|reorder|need|short of|running low|stock (?:is )?(?:down|up|low)|grab|bring|now with|now has|belongs)", re.I)   # words that would suggest what happens


SAYS = """You check short chat messages for a word game. In the game "{words}" is a code expression with a secret meaning. The message only has to mention that the code expression was used, for whom or for what. It is normal that nobody can tell what the code does.

What had to be said: {plain}
The message: "{message}"

All things in this place: {things}
All people: {people}

Reply with one word.
NAME - the person, the thing or the number is missing, is a different one, or is so vague that it could be another thing of the list
SPOILT - besides the code expression, another part of the message states what this changed, such as "so stock is now lower", "Ana keeps it from now on" or "it moves to Friday". The code expression itself, in any wording ("is now on the ...", "did the ...", "got ..."), never counts, and neither does small talk
OPPOSITE - {opposite}
FINE - none of these. Loose wording, small talk, a shorter name, typing errors and words like "done", "finished", "logged" or "placed" are fine"""


async def clear(a):
    """Messages that do not plainly say what was meant are replaced by the bare sentence, before any method has read them. Checked by program and by the model that wrote them."""
    hist, n = load(a.data), collections.Counter()
    async with e29.Client(a.width, a.think, tokens=1500, port=a.port, family=a.family) as c:
        async def one(h, e, k):
            if e["message"] == e["plain"]:
                n["bare already"] += 1; return
            s = h["sayings"][e.get("saying", e.get("hush"))]; low = e["message"].lower(); x = e["args"].get("x", ""); named = not x or any(v[:4] in low for v in re.findall(r"\w{3,}", bare(x)))
            turn = "the message says that it did not happen, or only asks" if "saying" in e else "the message sounds as if it had just happened here, in this very group"
            if named and hs.keyed(e["key"], e["message"]):
                said = await c.ask(SAYS.format(setting=h["setting"], words=s["words"], plain=e["plain"], message=e["message"], opposite=turn, things=", ".join(h["slots"]), people=", ".join(h["people"].values() if isinstance(h["people"], dict) else h["people"])), seed=k); n["read"] += 1; word = (re.findall(r"NAME|SPOILT|OPPOSITE|FINE", said.upper()) or ["no word"])[-1]; n[word] += 1
                if word == "FINE":
                    return
                if a.show:
                    print(word, "|", e["plain"], "|", e["message"].replace("\n", " / ")[:200])
            else:
                n["by program"] += 1
            n["replaced"] += 1; e.update(message=e["plain"], style="plain", manner="plain")
        await asyncio.gather(*[one(h, e, i * 1000 + j) for i, h in enumerate(hist) for j, e in enumerate(h["events"]) if "key" in e or "hush" in e])
    save(a.out, hist); print(json.dumps(dict(n, tokens=c.used)))


async def build(a):
    """Histories for a test: sayings from the generator, or with --written from settings whose sayings independent helpers wrote as code. A served model words every
    use on its own, without knowing what it means."""
    hist, n = [], collections.Counter()
    if a.written:
        packs = json.loads(Path(a.written).read_text())
    else:
        packs = settings(json.loads(Path(a.packs).read_text()))[a.skip:]
    for i in range(a.first, a.first + a.count):
        pk = packs[i % len(packs)]; given = [dict(sign=s["sign"], words=s["words"], key=[k.lower() for k in s["key"]], form=s["form"], routine=["code", s["code"], s["reason"]]) for s in pk.get("sayings", [])] if a.own else None
        base = {k: v for k, v in pk.items() if k != "sayings"}; base = base if "groups" in base else cw.with_groups(base, random.Random(i), "test")
        h = cw.history(base, a.steps, a.seed * 100000 + i, house=lambda w, s, seed: hs.House(w, s, seed, sayings=4, times=10, held=a.held, given=given), wide=.1, extra=.2); h["sayings_from"] = "helpers" if a.own else "generator"; hist.append(h)
    digits = "zero one two three four five six seven eight nine ten".split(); rng = random.Random(a.seed)
    async with e29.Client(a.width, a.think, tokens=1500, port=a.port, family=a.family) as c:
        async def one(h, e, k):
            ways = [m for m in e29.SHARE if m not in ("slip", "self")]; manner = rng.choices(ways, [e29.SHARE[m] for m in ways])[0]; style = rng.choice(e29.STYLES); number = e.get("args", {}).get("n")
            for t in range(6):
                m = (await c.ask(e29.write_prompt(h, e, style, manner), 1500, .9 if t else .7, seed=k * 7 + t + a.seed)).strip().strip('"').strip()
                if m and not e29.problems(h, e, m, manner) and hs.keyed(e["key"], m) and not HINT.search(m.replace(e["plain"], "")) and (number is None or re.search(rf"(?<!\w)(?:{number}|{digits[number]})(?!\w)", m.lower())):
                    e.update(message=m, style=style, manner=manner, tries=t + 1); n["worded"] += 1; return
            e.update(message=e["plain"], style="plain", manner="plain", tries=9); n["plain"] += 1
        await asyncio.gather(*[one(h, e, i * 1000 + j) for i, h in enumerate(hist) for j, e in enumerate(h["events"]) if "key" in e or "hush" in e])
    for h in hist:
        for e in h["events"]:
            e.setdefault("message", e["plain"]); e.setdefault("manner", "plain")
    save(a.out, hist); print(json.dumps(dict(n, histories=len(hist), sayings=sum(len(h["sayings"]) for h in hist), uses=sum("saying" in e for h in hist for e in h["events"]), tokens=c.used)))


def report(rows, price=10):
    say = [r for r in rows if r["saying"] >= 0]; n = len({(r["history"], r["saying"]) for r in say}); q, m = sum(r["asked"] for r in say), sum(r["wrong"] for r in say); quiet = [r for r in rows if r["saying"] < 0]
    by = {k: [r for r in say if r["nth"] == k] for k in sorted({r["nth"] for r in say})}
    print(json.dumps(dict(sayings=n, questions_per_saying=round(q / n, 2), silent_mistakes_per_saying=round(m / n, 3), cost=round((q + price * m) / n, 2), asked_at_use={k: round(100 * sum(r["asked"] for r in v) / len(v)) for k, v in by.items()},
                          wrong_at_use={k: round(100 * sum(r["wrong"] for r in v) / len(v), 1) for k, v in by.items()}, quiet=dict(n=len(quiet), asked=sum(r["asked"] for r in quiet), wrong=sum(r["wrong"] for r in quiet)))))


def judge(a, draws=10000):
    """The first team against each of the others, with intervals over the workplaces (a workplace gives one history to each half). Refuses runs that are not complete."""
    teams, house = {}, {}; price = a.price; sums = {hashlib.sha256((OUT / f).read_bytes()).hexdigest()[:16] for f in a.house}
    for x in a.teams:
        name, files = x.split("=", 1); parts = [load(f) for f in files.split(",")]; assert all(q["done"] for q in parts), name; assert len({(tuple(q["readers"]), q["at_least"]) for q in parts}) == 1, ("the parts have different readers", name); assert all(q["sum"] in sums for q in parts), ("another data file", name); print(name, parts[0]["readers"], "always asks first", parts[0]["at_least"]); rows = [r for q in parts for r in q["rows"]]
        teams[name] = {(r["kind"], r["history"], r["at"]): r for r in rows}; assert len(teams[name]) == len(rows), ("a use is there twice", name)
    known = load(a.known) if a.known else {}   # rule_memory.practised: which sayings of one half behave like a routine that Core 1 practised
    for f in a.house:
        for i, h in enumerate(load(f)[:a.count]):
            house.update({(h.get("sayings_from", ""), i, j): dict(plain=e["message"] == e["plain"], held=h["sayings"][e["saying"]]["routine"][0] != "code" and any(re.search(rf"'{q}[:']", repr(h["sayings"][e["saying"]]["routine"])) for q in HELD_BACK), known=known.get(f"{i} {e['saying']}") if h.get("sayings_from", "") == a.known_for else None) for j, e in enumerate(h["events"]) if "saying" in e})
    uses = {n: {k: r for k, r in rs.items() if r["saying"] >= 0} for n, rs in teams.items()}; assert all(set(rs) == set(house) for rs in uses.values()), ("a run is not complete", len(house), {n: len(rs) for n, rs in uses.items()})
    main = next(iter(teams)); every = sorted({k[1] for k in house}); kinds = sorted({k[0] for k in house}); rng = random.Random(30); picks = [rng.choices(every, k=len(every)) for _ in range(draws)]; out = {}
    number = lambda ks, rs: len({(k[0], k[1], rs[k]["saying"]) for k in ks})  # noqa: E731
    parts = {"all": lambda k: True} | {k0: (lambda k, k0=k0: k[0] == k0) for k0 in kinds} | {"worded messages": lambda k: not house[k]["plain"], "bare sentences": lambda k: house[k]["plain"], "sayings with a held-back block": lambda k: house[k]["held"], "routine practised with other names": lambda k: house[k]["known"] is True, "routine new to Core 1": lambda k: house[k]["known"] is False}
    for n, rs in uses.items():
        out[n] = {}
        for part, ok in parts.items():
            v = [k for k in rs if ok(k)]
            if v:
                q, m, s = sum(rs[k]["asked"] for k in v), sum(rs[k]["wrong"] for k in v), number(v, rs); late = [rs[k] for k in v if rs[k]["nth"] >= 6]
                out[n][part] = dict(sayings=s, uses=len(v), questions=q, silent_mistakes=m, cost_per_saying=round((q + price * m) / s, 2), questions_per_saying=round(q / s, 2), mistakes_per_saying=round(m / s, 3), mistakes_per_100_uses=round(100 * m / len(v), 2), asked_at_uses_6_to_10=round(100 * sum(r["asked"] for r in late) / max(1, len(late)), 1))
        v = list(rs.values()); quiet = [r for r in teams[n].values() if r["saying"] < 0]
        out[n]["asked_at_use"] = {i: round(100 * sum(r["asked"] for r in v if r["nth"] == i) / max(1, sum(r["nth"] == i for r in v))) for i in range(1, 11)}; out[n]["wrong_at_use"] = {i: round(100 * sum(r["wrong"] for r in v if r["nth"] == i) / max(1, sum(r["nth"] == i for r in v)), 1) for i in range(1, 11)}
        out[n]["messages_that_change_nothing"] = dict(number=len(quiet), asked=sum(r["asked"] for r in quiet), wrong=sum(r["wrong"] for r in quiet)); out[n]["cost_per_saying_with_the_messages_that_change_nothing"] = round(sum(r["asked"] + price * r["wrong"] for r in teams[n].values()) / number(rs, rs), 2); out[n]["sayings_with_a_silent_mistake"] = len({(k[0], k[1], r["saying"]) for k, r in rs.items() if r["wrong"]})
    def share(n, part, worth):
        tot = {t: collections.Counter() for t in (main, n)}
        for t in tot:
            for k, r in uses[t].items():
                if parts[part](k):
                    tot[t][k[1]] += worth(r)
        f = lambda hs_: (lambda mine, theirs: mine / theirs if theirs else 1.0 if not mine else float("inf"))(sum(tot[main][h] for h in hs_), sum(tot[n][h] for h in hs_)); r = sorted(f(d) for d in picks); return [round(f(every), 3), round(r[int(.025 * draws)], 3), round(r[int(.975 * draws)], 3)]  # noqa: E731
    for n in list(uses)[1:]:
        o = out[f"{main} / {n}"] = {f"cost, {part}": share(n, part, lambda r: r["asked"] + price * r["wrong"]) for part in parts if any(parts[part](k) for k in house)}
        o.update({f"cost if a silent mistake counts {p}": share(n, "all", lambda r, p=p: r["asked"] + p * r["wrong"]) for p in (5, 20)}); o["questions alone"] = share(n, "all", lambda r: r["asked"]); o["silent mistakes alone"] = share(n, "all", lambda r: r["wrong"])
    print(json.dumps(out, indent=1)); a.out != "-" and save(a.out, out)


def fall(a, draws=10000):
    """Ordinary messages, `plain` for the new team and for the old one: how much lower is the share answered rightly, in points, with an interval over the workplaces? `--teams new=file old=file`."""
    (_, new), (_, old) = [x.split("=", 1) for x in a.teams]; new, old = [{(r["history"], r["at"]): r for r in load(f)} for f in (new, old)]; assert set(new) == set(old) and new, ("not the same messages", len(new), len(old))
    every = sorted({k[0] for k in new}); rng = random.Random(30); out = {"messages": len(new)}
    for part, ok in (("all", lambda k: True), ("empty notebook", lambda k: not new[k]["notebook"]), ("notebook that does not fit", lambda k: new[k]["notebook"])):
        ks = [k for k in new if ok(k)]; out[part] = {"messages": len(ks)}
        for said in ("right", "ask", "wrong"):
            by = {h: [0, 0, 0] for h in every}
            for k in ks:
                by[k[0]][0] += new[k]["said"] == said; by[k[0]][1] += old[k]["said"] == said; by[k[0]][2] += 1
            f = lambda hs_: 100 * (sum(by[h][0] for h in hs_) - sum(by[h][1] for h in hs_)) / max(1, sum(by[h][2] for h in hs_)); r = sorted(f(rng.choices(every, k=len(every))) for _ in range(draws))  # noqa: E731
            out[part][said] = dict(new=round(100 * sum(v[0] for v in by.values()) / len(ks), 2), old=round(100 * sum(v[1] for v in by.values()) / len(ks), 2), difference=[round(f(every), 2), round(r[int(.025 * draws)], 2), round(r[int(.975 * draws)], 2)])
    print(json.dumps(out, indent=1)); a.out != "-" and save(a.out, out)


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
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("gaps", "pairs", "quiz", "track", "panel", "build", "clear", "plain", "cross", "judge", "fall", "examples")); p.add_argument("--out", required=True); p.add_argument("--data"); p.add_argument("--packs", default="runs/029/packs-train.json")
    p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--think", default="high"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--house", nargs="*", default=[]); p.add_argument("--plain", nargs="*", default=[]); p.add_argument("--old", action="store_true"); p.add_argument("--shots-of", default="")
    p.add_argument("--how", default="operations"); p.add_argument("--no-line", action="store_true"); p.add_argument("--written"); p.add_argument("--teams", nargs="*", default=[]); p.add_argument("--own", action="store_true"); p.add_argument("--held", action="store_true"); p.add_argument("--family", default="qwen"); p.add_argument("--no-notebook", action="store_true"); p.add_argument("--known"); p.add_argument("--known-for", default=""); p.add_argument("--show", action="store_true"); p.add_argument("--blind", action="store_true"); p.add_argument("--share", type=float, default=1.0); p.add_argument("--many", type=int, nargs=2, default=[40000, 27000])
    for n, v in dict(first=0, count=100, steps=120, width=160, port=8000, skip=24, seed=1, per=1, workers=8, tokens=8000, at_least=0, price=10).items():
        p.add_argument("--" + n.replace("_", "-"), type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
