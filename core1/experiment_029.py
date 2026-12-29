"""Experiment 029: how many changes can a memory survive?

Runs against a model served on this machine (OpenAI-style address).
  write  invent histories and let the served model word every message
  check  let the served model judge whether each message says what it should; bad ones are worded again by `write --again`
  step   one message from a correct record: slips per 100 messages that change something, and per 100 that do not
  notes  a whole history: read one message at a time, keep only the record, never see the message again
  whole  read the complete history, then give every current value
Ways of answering (--how): `edit` writes the changed lines, `operations` writes operations that a program carries out.
`--practised` uses the short instruction the practised model was taught with. All others get the full rules and solved examples.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import json
import random
import re
import time
from pathlib import Path

from . import changing_world as cw
from .changing_world import LANGUAGE, NOTHING, RULES, State, edited, history, same

OUT = Path("runs/029")
STYLES = ("a short text message", "a line in a team chat, casual", "one or two sentences from an email", "a note in a logbook",
          "a spoken remark written down word for word", "a slightly rambling message", "a polite message from an older person",
          "a hurried message with a typo or two", "a dry, formal notice", "a voice message with some hesitation")
MANNERS = {
    "exact": "Use the names of the people and things as they are given.",
    "loose": "Refer to the things by a shorter or looser name, as people do who see them every day (such as 'the scanner' for 'portable scanner', or 'the Rome meeting' for 'rome planning'), but never so loose that it could be another thing on the lists. People keep their names.",
    "slip": "The writer first says a wrong name, number, day or time and puts it right at once in the same message, so that the correct one is clear (such as 'Omar, no wait, Mei').",
    "passing": "The message is mainly about something else, made up and not on the lists; this fact is only mentioned in passing, but clearly.",
    "talk": "Write it as two or three short chat lines between A and B (call them A: and B:). Only together do the lines give the whole fact.",
    "self": "The message is written by WRITER, who says I, me or my for themselves. Do not write WRITER's own name."}
SHARE = dict(exact=25, loose=33, slip=9, passing=14, talk=9, self=10)
SELF = {"give", "assign", "loan", "join", "leave", "replace", "move", "everything", "several"}
SLIP = {"join", "leave", "give", "assign", "loan", "time", "count", "add", "several", "passed", "transfer"}


class Client:
    def __init__(self, width, think="off", temperature=0.0, tokens=600, family="qwen", port=8000):
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"; self.gate, self.think, self.t, self.n, self.used, self.family = asyncio.Semaphore(width), think, temperature, tokens, [0, 0, 0], family

    async def ask(self, text, tokens=None, temperature=None, seed=0):
        """The reply without its reasoning. A thinking model whose reply is empty or ran out of room is asked once more, with twice the room."""
        out = await self.once(text, tokens, temperature, seed)
        return out if out.strip() or self.think == "off" else await self.once(text, 2 * (tokens or self.n), temperature, seed + 977)

    async def once(self, text, tokens, temperature, seed):
        body = dict(model="m", messages=[dict(role="user", content=text)], max_tokens=tokens or self.n, seed=seed, temperature=self.t if temperature is None else temperature)
        if self.family == "oss":
            body["reasoning_effort"] = "low" if self.think == "off" else self.think
        else:
            body["chat_template_kwargs"] = dict(enable_thinking=self.think != "off", **({"reasoning_effort": self.think} if self.think != "off" else {}))
        if self.think != "off" and temperature is None:
            body.update(temperature=1.0, top_p=.95, **({} if self.family == "oss" else {"top_k": 20}))
        async with self.gate:
            for k in range(8):
                try:
                    async with self.s.post(self.url, json=body) as r:
                        d = await r.json()
                    c = d["choices"][0]; u = d["usage"]
                    self.used[0] += u["prompt_tokens"]; self.used[1] += u["completion_tokens"]
                    if c["finish_reason"] == "length":
                        self.used[2] += 1
                        return ""
                    return (c["message"].get("content") or "").split("</think>")[-1]
                except Exception as e:  # noqa: BLE001 - keep the run alive, report after eight tries
                    err = repr(e) + str(locals().get("d"))[:300]; await asyncio.sleep(2 * k + 1)
            raise RuntimeError(err)

    async def __aenter__(self):
        import aiohttp
        self.s = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=aiohttp.TCPConnector(limit=0)); return self

    async def __aexit__(self, *a):
        await self.s.close()


# ---------------------------------------------------------------- writing the messages
def lists(h):
    by = {k: ", ".join(s for s, x in h["slots"].items() if x == k) for k in cw.KINDS}
    return f"People: {', '.join(h['people'])}\nItems: {by['item']}\nMeetings: {by['meeting']}\nStocks: {by['stock']}\nDuties: {by['duty']}" + (f"\nGroups: {by['group']}" if by["group"] else "")


def writer(h, e):
    """The person a message is about first; in the manner `self` they write it."""
    at = {p: m.start() for p in h["people"] for m in [re.search(r"(?<!\w)" + p + r"(?!\w)", e["plain"])] if m}
    return min(at, key=at.get) if at else None


HINTS = {  # what the wording must make plain, learnt from development messages that were not clear enough
    "samehands": "Make plain that the PERSON who does the first duty now does the second one too (say who, such as 'whoever does ...'); do not say that the duties are merged, joined or paired.",
    "everything": "Do not list the things or duties.", "except": "Do not list the things that move.", "replace": "Name both people: who comes in and who goes out.",
    "join": "Do not suggest that they left another group.", "rotate": "Make plain which former holder has which thing now.",
    "longer": "Make plain that only the person being waited for has changed.", "undo": "Do not say in which direction it changes.", "halve": "Make plain that half of them are gone."}


def write_prompt(h, e, style, manner):
    return (f"Write one message as it might appear among people at {h['setting']}.\nIt must mean exactly this: {e['plain']}\n"
            + (f"Also: {e['note']}\n" if e["note"] else "") + (f"Also: {HINTS[e['kind']]}\n" if e["kind"] in HINTS else "") + f"Form: {style}, at most {70 if e['kind'] in ('two', 'rotate') or manner in ('talk', 'passing') else 45} words.\nManner: {MANNERS[manner].replace('WRITER', writer(h, e) or '')}\n\n"
            f"Everything these people keep track of:\n{lists(h)}\n\n"
            "Put it in your own words, the way people really talk or write, and vary how you build the sentence; do not copy the wording above. Mention no other person or thing from the lists. "
            + ("If something moves in time, use the word earlier or later (never 'pushed back', 'forward', 'moved up' or 'original'), and speak of when things start, not when they end. "
               if e["kind"] in ("shift", "allshift", "copytime", "two", "daymove", "noon", "swap") else "")
            + "Keep every number right. A change has happened or holds from now on; do not word it as a request or a plan unless the meaning above says so. "
            "Do not say what follows from the change, do not explain, and do not sign it. " + ("" if manner == "self" else "Never use I, me or my for someone who gets or does something. ") + "Reply with the message only.")


BANNED = re.compile(r"pushed back|forward|moved up|bumped|\boriginal|thinking process|as an ai|the lists?\b", re.I)


def unclear(h, e, text):
    """Faults that an independent reader found in the first messages, for the kinds where they happened."""
    k, low = e["kind"], text.lower(); person = r"\bwho(?:ever)?\b|person|holder|individual|\bhands\b|the one (?:with|who|doing|that)|\bhad\b"
    if k in ("everything", "tradeall", "except", "gone", "onlyone"):  # the list of things was often wrong, and `we` is not one person
        hit = sum(any(w[:5] in low for w in re.findall(r"\w{4,}", cw.bare(s))) for s, x in h["slots"].items() if x in ("item", "duty"))
        return hit >= (4 if k == "except" else 3) or bool(re.search(r"\bwe(?:'ve| have)\b|\bour\b", low))
    if k == "rotate":
        return len(re.findall(person, low)) < 2
    if k in ("samehands", "whoever", "holderjoins", "doerhas"):
        return not re.search(person, low) or bool(re.search(r"merge|combin|paired|\bjoint|\btogether\b", low))
    if k == "longer":
        return not re.search(r"after|\bthen\b|\bnext\b|follow|subsequent|unchanged|\bsame\b|\bstill\b|as before", low)
    return False


def problems(h, e, text, manner):
    """People who should be there and are missing, or the other way round; missing numbers; words known to mislead."""
    has = lambda p, t: bool(re.search(r"(?<!\w)" + re.escape(p.lower()) + r"(?:'s|s'|s)?(?!\w)", t.lower()))  # noqa: E731
    want, got = ({p for p in h["people"] if has(p, t)} for t in (e["plain"], text))
    if manner == "self":
        want = want - {writer(h, e)}
        if not re.search(r"\b(?:I|me|my|mine|myself|I'm|I've|I'll)\b", text):
            return True
    if got != want and not (manner == "slip" and want < got and len(got - want) == 1):
        return True
    if unclear(h, e, text):
        return True
    if manner == "exact" and any(not has(cw.bare(s), text) for s in e["named"]):
        return True
    if any(has(cw.bare(s), text) for s in h["slots"] if s not in e["named"]):
        return True
    return bool(BANNED.search(text)) or len(text) < 8 or len(text) > 600


async def write(a):
    if a.data:
        hs = load(a.data)
    else:
        packs = [p for p in load(a.packs) if cw.good_pack(p)]
        pick = lambda i: cw.with_groups(packs[i % len(packs)], random.Random(a.seed + i), a.groups) if a.groups else packs[i % len(packs)]  # noqa: E731
        hs = [history(pick(i), a.steps, a.seed + i, a.nothing, a.unseen, a.extra, a.lasting, a.hurt, a.wide, a.final) for i in range(a.first, a.first + a.count)]
    rng = random.Random(a.seed)
    async with Client(a.width, a.think, family=a.family) as c:
        async def one(h, e, k):
            ways = [m for m in SHARE if e["kind"] in dict(slip=SLIP, self=SELF).get(m, (e["kind"],))]; manner = rng.choices(ways, [SHARE[m] for m in ways])[0]; style = rng.choice(STYLES)
            for t in range(6):
                m = (await c.ask(write_prompt(h, e, style, manner), a.tokens, .9 if t else .7, seed=k * 7 + t + a.seed)).strip().strip('"').strip()
                if m and not problems(h, e, m, manner):
                    e.update(message=f"{writer(h, e)} wrote: {m}" if manner == "self" else m, style=style, manner=manner, tries=t + 1); return
            e.update(message=e["plain"], style="plain", manner="plain", tries=9)
        await asyncio.gather(*[one(h, e, i * 100000 + j) for i, h in enumerate(hs) for j, e in enumerate(h["events"]) if "message" not in e or (a.again and e.get("ok") is False and e["manner"] != "plain")])
    save(a.out, hs); es = [e for h in hs for e in h["events"]]
    print(json.dumps(dict(events=len(es), manner=collections.Counter(e["manner"] for e in es), tokens=c.used)))


CHECK = """People at {s} keep a record of who has each item, when each meeting starts, how many of each stock there are, who does each duty, and who is in each group.

{l}

A program chose this fact: {p}
Someone then put it in their own words: "{m}"

Judge the person's message. Unrelated small talk, a loose tone, shortened names, a slip that is corrected at once, and obvious things left out are all fine.
Answer BAD if a careful reader who knows these lists would record something different from the fact: another person or thing, a wrong number, direction or time, a decided change that sounds undecided or like a request, or the other way round, a name so loose that it fits two things on the lists, or something needed that is missing. Otherwise answer GOOD.
Answer with one word."""


async def mend(a):
    """Bring stored messages up to date with the program and the wording rules: right answers for damaged records, and messages now known to be unclear."""
    hs = load(a.data); n = collections.Counter()
    for h in hs:
        for e in h["events"]:
            if "hurt" in e:
                x = board(h, e["hurt"]["before"]); y = copy.deepcopy(x); assert not y.run(e["hurt"]["ops"]); new = cw.changes(x, y); n["answers changed"] += new != e["hurt"]["edit"]; e["hurt"]["edit"] = new
            if e["manner"] != "plain" and (unclear(h, e, e["message"]) or (e["manner"] == "slip" and e["kind"] not in SLIP)):
                e["ok"] = False; n["unclear"] += 1; n[e["kind"]] += 1
    save(a.out, hs); print(json.dumps(n))


async def blind(a):
    """Does a reader who sees only the record and the message, not the fact, write down what was meant? Messages already known to be clear are skipped."""
    hs = load(a.data)[a.first:a.first + a.count]; name = f"{a.family}-{a.think}-{a.how}"
    async with Client(a.width, a.think, tokens=a.tokens, family=a.family) as c:
        async def one(h, e):
            w = board(h, e["before"]); new, out, _ = await update(c, a, h, w, e["message"], practised=False); true = edited(w, e["edit"])[0]
            e.setdefault("read", {})[name] = [same(new, true), new.now == true.now, out[-300:]]
        await asyncio.gather(*[one(h, e) for h in hs for e in h["events"] if e["manner"] != "plain" and not e.get("clear")])
    save(a.out, hs); by = collections.defaultdict(list); [by[e["kind"]].append(e["read"][name][0]) for h in hs for e in h["events"] if name in e.get("read", {})]
    print(json.dumps(dict(read=sum(map(len, by.values())), right=percent([x for v in by.values() for x in v]), kinds={k: percent(v) for k, v in sorted(by.items())}, tokens=c.used)))


async def settle(a):
    """Join what the blind readers did. A message is clear when at least one of them, who are the rivals, wrote down exactly what was meant. So a message
    that every rival fails never reaches the test, which favours the rivals. The others are written again, or with --again replaced by the bare fact."""
    hs = load(a.data); n = collections.Counter(); more = [load(p) for p in a.readers]
    for i, h in enumerate(hs):
        for j, e in enumerate(h["events"]):
            if e["manner"] == "plain" or e.get("clear"):
                n["plain" if e["manner"] == "plain" else "clear before"] += 1; continue
            read = {}
            for x in more:
                assert x[i]["events"][j]["message"] == e["message"]; read.update(x[i]["events"][j].get("read", {}))
            good = any(v[0] for v in read.values()); n["clear" if good else "unclear"] += 1; n[e["kind"]] += not good; e.pop("ok", None)
            if good:
                e["clear"] = True; e["readers"] = {k: v[0] for k, v in read.items()}
            elif a.again:
                e.update(message=e["plain"], style="plain", manner="plain", tries=9)
            else:
                e["ok"] = False
    save(a.out, hs); print(json.dumps(n))


async def check(a):
    hs = load(a.data)
    async with Client(a.width, a.think, family=a.family) as c:
        async def one(h, e):
            e.setdefault("votes", []).append((await c.ask(CHECK.format(s=h["setting"], l=lists(h), m=e["message"], p=e["plain"]), a.tokens)).strip().upper().startswith("GOOD"))
            e["ok"] = all(e["votes"])
        await asyncio.gather(*[one(h, e) for h in hs for e in h["events"] if e["manner"] != "plain"])
    save(a.out, hs); es = [e for h in hs for e in h["events"]]; bad = [e for e in es if e.get("ok") is False]
    print(json.dumps(dict(events=len(es), bad=len(bad), kinds=collections.Counter(e["kind"] for e in bad).most_common(12), manner=collections.Counter(e["manner"] for e in bad), tokens=c.used)))


# ---------------------------------------------------------------- the methods
EDIT_FORM = """Reply with the complete new version of each line that changes, in exactly the same form, and nothing else. Forms:
name: value | before: previous value
name: value | before: previous value | until PERSON is back, then PERSON
kept together: first item + second item
separate: first item + second item
If nothing changes, reply: no change"""
OPS_FORM = f"""Reply with operation lines only. A program carries them out; values are always read from the record as it stood before the message. Operations:
{LANGUAGE}
The program itself writes the old value into `before`, ends loans and covers, and moves both items of a pair.
A line written by hand changes that line only, so write its partner too. Some messages describe a kind of change that no example shows: combine several lines."""
SHOTS = {}


def short_prompt(setting, record, message, how, rules=""):
    """What the practised model is taught with. It sees the rules in a few practice examples only, so it can follow other rules when given."""
    return (f"Keep the record for {setting}. " + (f"\n\n{rules}\n\n" if rules else "") + "Reply with " + ("the changed lines, or: no change" if how == "edit" else "operations, or: none")
            + f"\n\n{record}\n\nNew message: {message}\n\n" + ("Changed lines:" if how == "edit" else "Operations:"))


def full_prompt(h, record, message, how, shots=""):
    return (f"You keep a record for a group of people. One new message has arrived. Update the record.\n\n{h.get('rules', RULES)}\n\n{EDIT_FORM if how == 'edit' else OPS_FORM}\n\n{shots}"
            f"The group: {h['setting']}\n\nRecord:\n{record}\n\nNew message: {message}\n\n" + ("Changed lines:" if how == "edit" else "Operations:"))


def solved(a, how):
    """Solved messages of every kind from practice settings, some with a mistake in the record, so that rivals know exactly how each rule is meant."""
    rng, by = random.Random(3), collections.defaultdict(list)
    for h in load(a.shots):
        for e in h["events"]:
            if e["manner"] != "plain" and e.get("ok") is not False:
                by[e["kind"]].append((h, e))
                if "hurt" in e and e["kind"] in ("confirm", "recap") and e["hurt"]["edit"] != "no change":
                    by["repair"].append((h, {**e, **e["hurt"]}))
    picks = [x for k in sorted(by) for x in rng.sample(by[k], min(a.per, len(by[k])))]; rng.shuffle(picks)
    end = "Changed lines" if how == "edit" else "Operations"
    return "Solved examples from other groups:\n\n" + "\n\n".join(
        f"Record:\n{State.read(e['before'], h['slots']).text(True)}\n\nNew message: {e['message']}\n\n{end}:\n{e['edit'] if how == 'edit' else e['ops']}" for h, e in picks) + "\n\nNow the real one.\n\n"


async def update(c, a, h, w, message, seed=0, how=None, practised=None, heat=None):
    """The record after one message, what the model said, and lines that could not be used."""
    how, practised = how or a.how, a.practised if practised is None else practised; record = w.text(True)
    ask = short_prompt(h["setting"], record, message, how, h.get("rules", "")) if practised else full_prompt(h, record, message, how, SHOTS.get(how, ""))
    out = await c.ask(ask, seed=seed, temperature=heat)
    if how == "edit":
        new, bad = edited(w, out)
        if bad and not practised:
            out = await c.ask(f"{ask}\n{out.strip()}\n\nThese lines could not be used:\n" + "\n".join(bad) + "\n\nGive the complete corrected lines only:", seed=seed + 1); new, bad = edited(w, out)
        return new, out, bad
    new = copy.deepcopy(w); bad = new.run(out)
    if bad and not practised:
        out = await c.ask(f"{ask}\n{out.strip()}\n\nThe program could not use this:\n" + "\n".join(bad) + "\n\nGive the complete corrected operation lines only:", seed=seed + 1)
        new = copy.deepcopy(w); bad = new.run(out)
    return new, out, bad


def board(h, text):
    """A record of this history. The people are known, except in real data, where new names turn up."""
    return State.read(text, h["slots"], () if "rules" in h else h["people"])


def percent(rows):
    return round(100 * sum(rows) / len(rows), 2) if rows else None


async def step(a):
    hs = load(a.data); rng = random.Random(1); es = [(h, e) for h in hs for e in h["events"] if e["manner"] != "plain"]
    if a.damaged:
        es = [(h, {**e, **e["hurt"]}) for h, e in es if "hurt" in e]
    es = rng.sample(es, min(a.count, len(es))); rows = []
    async with Client(a.width, a.think, tokens=a.tokens, family=a.family, port=a.ports[0]) as c:
        async def one(h, e):
            w = board(h, e["before"]); new, out, bad = await update(c, a, h, w, e["message"])
            true, _ = edited(w, e["edit"])
            rows.append(dict(kind=e["kind"], manner=e["manner"], quiet=e["edit"] == "no change", right=bool(out.strip()) and same(new, true), values=bool(out.strip()) and all(agree(new, true.answers()).values()),
                             unread=len(bad) + (not out.strip()), message=e["message"], plain=e["plain"], want=e["edit"], got=out[-600:]))
        t = time.time(); await asyncio.gather(*[one(*x) for x in es])
    save(a.out, rows); busy, quiet = [r for r in rows if not r["quiet"]], [r for r in rows if r["quiet"]]
    by = lambda f, rs: {k: percent([r["right"] for r in rs if r[f] == k]) for k in sorted({r[f] for r in rs})}  # noqa: E731
    new = [r["right"] for r in busy if r["kind"] in cw.UNSEEN or r["kind"].startswith("new")]
    print(json.dumps(dict(n=len(rows), changes_right=percent([r["right"] for r in busy]), values_right=percent([r["values"] for r in busy]), quiet_right=percent([r["right"] for r in quiet]),
                          unseen_right=percent(new), seen_right=percent([r["right"] for r in busy if not (r["kind"] in cw.UNSEEN or r["kind"].startswith("new"))]), unread=sum(r["unread"] > 0 for r in rows),
                          seconds=round(time.time() - t), tokens=c.used, manner=by("manner", busy), kinds=by("kind", rows))))


def agree(w, want):
    """Which lines are right now. The order of people inside a group does not count."""
    got = w.answers(); plain = lambda v: sorted(x.strip().lower() for x in str(v).split(","))  # noqa: E731
    return {k: plain(got.get(k, "")) == plain(v) for k, v in want.items()}


DEPENDS = {"topup", "merge", "if", "most", "earliest", "noon", "allmore", "daymove", "except", "forgood", "longer", "halve", *cw.WIDE}  # what is right depends on lines the message does not name


def tally(row, h, e, old, new, ok):
    """Count what one message did to the record. A misreading is a message after which the record differs from what the message itself asks for,
    given the record as it stood, right or wrong. `slips` are lines that turn wrong, which can also happen later through an old mistake."""
    now = agree(new, e["answers"]); mention = e["kind"] in ("confirm", "recap"); row["steps"] += 1; row["cuts"] = row.get("cuts", 0)
    row["slips"] += sum(ok[s] and not now[s] for s in now); row["overwritten"] += sum(now[s] and not ok[s] for s in now if not (mention and s in e["named"]))
    if mention:
        row["wrong_mentioned"] += sum(not ok[s] for s in e["named"]); row["mended"] += sum(now[s] and not ok[s] for s in e["named"])
    a = edited(old, e["edit"])[0]; b = copy.deepcopy(old); b.run(e.get("ops", "none")); fair = "ops" not in e or not ((e["kind"] in DEPENDS or e["kind"].startswith("new")) and not all(ok.values()))
    row["judged"] += fair; wrong = fair and not (same(new, a) or ("ops" in e and same(new, b))); row["misread"] += wrong
    if row["first_wrong"] is None and not all(now.values()):
        row["first_wrong"] = row["steps"]
    return now, wrong


def blank(i, **more):
    return dict(history=i, accuracy={}, first_wrong=None, **dict.fromkeys(("slips", "overwritten", "mended", "wrong_mentioned", "misread", "judged", "steps"), 0), said=[], **more)


MARKS = {1, 3, 10, 30, 50, 100, 150, 200, 250, 300, 500, 700, 1000, 1500, 2000, 2500, 3000}


async def notes(a):
    hs = load(a.data)[a.first:a.first + a.count]; rows = []
    async with Client(a.width, a.think, tokens=a.tokens, family=a.family, port=a.ports[0]) as c:
        async def one(i, h):
            w = board(h, h["start"]); ok = dict.fromkeys(h["slots"], True); row = blank(a.first + i); rows.append(row)
            for j, e in enumerate(h["events"][:a.steps]):
                old = w; w, out, bad = await update(c, a, h, w, e["message"]); ok, wrong = tally(row, h, e, old, w, ok); row["said"].append([out[-400:], len(bad), wrong])
                if j + 1 in MARKS or j + 1 == len(h["events"]):
                    row["accuracy"][j + 1] = sum(ok.values()) / len(ok); row["final"] = w.text(); save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h) for i, h in enumerate(hs)])
    curve(rows, c, t)


def key(w):
    return json.dumps([cw.loosely(w, w.now), cw.loosely(w, w.before), w.loan, sorted(sorted(x) for x in w.links)], sort_keys=True, default=str)


async def double(a):
    """The memory that checks itself: every message is worked out in two ways, as changed lines and as operations that a program carries out.
    Only when both give the same record is it written down at once. Otherwise `--then` says what happens:
    first = take the first answer; vote = ask both a few times more and take the commonest result; strong = let a bigger model think, also in two ways;
    person = ask the person, who gives the right change (and count how often)."""
    hs = load(a.data)[a.first:a.first + a.count]; rows = []; p = a.ports
    async with Client(a.width, a.think, tokens=a.tokens, family=a.family, port=p[0]) as c, Client(a.width, a.think, tokens=a.tokens, family=a.family, port=p[1]) as d, Client(a.width, "high", tokens=8000, port=p[-1]) as big:
        async def one(i, h):
            w = board(h, h["start"]); ok = dict.fromkeys(h["slots"], True)
            row = blank(a.first + i, unsure=0, needless=0, unnoticed=0, settled=0); rows.append(row)
            for j, e in enumerate(h["events"][:a.steps]):
                (x, _, _), (y, _, _) = await asyncio.gather(update(c, a, h, w, e["message"], how="edit"), update(d, a, h, w, e["message"], how="operations"))
                old = w; right = lambda z: not tally(blank(0), h, e, old, z, ok)[1]  # noqa: E731, B023
                sure = key(x) == key(y); w = x
                if not sure:
                    row["unsure"] += 1; row["needless"] += right(x)
                    if a.then == "vote":
                        more = await asyncio.gather(*[update(m, a, h, old, e["message"], seed=k + 1, how=how, heat=.7) for k in range(4) for m, how in ((c, "edit"), (d, "operations"))])
                        good = [z for z, _, bad in more if not bad]; votes = collections.Counter([key(x), key(y)] + [key(z) for z in good]); w = max([x, y] + good, key=lambda z: votes[key(z)])
                    elif a.then == "strong":
                        more = [z for z, _, _ in await asyncio.gather(*[update(big, a, h, old, e["message"], how=how, practised=False) for how in ("operations", "edit")])]
                        votes = collections.Counter([key(z) for z in more + [x, y]]); w = max(more + [x, y], key=lambda z: votes[key(z)])
                    elif a.then == "person":
                        w = edited(old, e["edit"])[0]; w.now.update({s: w.value(s, e["answers"][s]) for s in e["named"]} if e["kind"] in ("confirm", "recap") else {})
                ok, wrong = tally(row, h, e, old, w, ok); row["unnoticed"] += sure and wrong; row["settled"] += not sure and not wrong; row["said"].append([sure, wrong])
                if j + 1 in MARKS or j + 1 == len(h["events"]):
                    row["accuracy"][j + 1] = sum(ok.values()) / len(ok); row["final"] = w.text(); save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h) for i, h in enumerate(hs)]); c.used = [x + y + z for x, y, z in zip(c.used, d.used, big.used)]
    curve(rows, c, t); n = sum(r["steps"] for r in rows); print(json.dumps({k: round(100 * sum(r[k] for r in rows) / n, 2) for k in ("unsure", "needless", "unnoticed", "settled")} | dict(each="per 100 messages", big=big.used)))


async def panel(a):
    """Several readers work out every message, each from the shared record. `--readers` lists them as who,form,port, where `core` is a practised Core 1,
    `big` a large model that thinks (setting `--think`) and `oss` the same for gpt-oss. When all agree the result is written down. Otherwise:
    person = the person is asked and gives the right change; more = the readers in `--extra-readers` work it out too, and the commonest record wins,
    a tie going to the record that most of the large readers chose; pair = the same, but two agreeing `core` readers are believed at once."""
    hs = load(a.data)[a.first:a.first + a.count]; rows = []; cast = [r.split(",") for r in a.readers]; extra = [r.split(",") for r in a.extra_readers]
    room = {}
    for who, _, port in cast + extra:
        room.setdefault((who, port), Client(a.width, "off" if who == "core" else a.think, tokens=700 if who == "core" else a.tokens, port=int(port), family="oss" if who == "oss" else "qwen"))
    for c in room.values():
        await c.__aenter__()
    try:
        async def one(i, h):
            w = board(h, h["start"]); ok = dict.fromkeys(h["slots"], True); row = blank(a.first + i, unsure=0, needless=0, unnoticed=0, settled=0); rows.append(row)
            for j, e in enumerate(h["events"][:a.steps]):
                old = w
                read = lambda crew, seed: asyncio.gather(*[update(room[who, port], a, h, old, e["message"], seed=seed + k, how=how, practised=who == "core") for k, (who, how, port) in enumerate(crew)])  # noqa: E731, B023
                got = [z for z, _, _ in await read(cast, 0)]; votes = collections.Counter(map(key, got)); core = {key(z) for z, r in zip(got, cast) if r[0] == "core"}
                sure = len(votes) == 1 or (a.then == "pair" and len(core) == 1 and sum(r[0] == "core" for r in cast) > 1); w = got[0]
                if not sure:
                    row["unsure"] += 1; row["needless"] += not tally(blank(0), h, e, old, got[-1], ok)[1]
                    if a.then == "person":
                        w = edited(old, e["edit"])[0]; w.now.update({s: w.value(s, e["answers"][s]) for s in e["named"]} if e["kind"] in ("confirm", "recap") else {})
                    else:
                        got += [z for z, _, _ in await read(extra, 50)]; votes = collections.Counter(map(key, got)); large = collections.Counter(key(z) for z, r in zip(got, cast + extra) if r[0] != "core")
                        w = max(got, key=lambda z: (votes[key(z)], large[key(z)]))
                ok, wrong = tally(row, h, e, old, w, ok); row["unnoticed"] += sure and wrong; row["settled"] += not sure and not wrong; row["said"].append([sure, wrong])
                if j + 1 in MARKS or j + 1 == len(h["events"]):
                    row["accuracy"][j + 1] = sum(ok.values()) / len(ok); row["final"] = w.text(); save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h) for i, h in enumerate(hs)])
    finally:
        for c in room.values():
            await c.__aexit__()
    first = next(iter(room.values())); curve(rows, first, t); n = sum(r["steps"] for r in rows)
    print(json.dumps({k: round(100 * sum(r[k] for r in rows) / n, 2) for k in ("unsure", "needless", "unnoticed", "settled")} | dict(each="per 100 messages", tokens={f"{w} {p}": c.used for (w, p), c in room.items()})))


def whole_prompt(h, upto):
    log = "\n".join(f"{i + 1}. {e['message']}" for i, e in enumerate(h["events"][:upto]))
    return (f"Below is the record for {h['setting']} at the start, then every message since, in order.\n\n{h.get('rules', RULES)}\n\nRecord at the start:\n{State.read(h['start'], h['slots']).text(True)}\n\n"
            f"Messages:\n{log}\n\nWork out the value of every line after the last message. Finish with one line per item, meeting, stock, duty and group, "
            "in the form `name: value`, with meeting times like `Tue 14:00`. Put these lines after the word ANSWER on its own line.")


async def whole(a):
    hs = load(a.data)[a.first:a.first + a.count]; rows = [dict(history=a.first + i, accuracy={}, said={}) for i in range(len(hs))]
    async with Client(a.width, a.think, tokens=a.tokens, family=a.family) as c:
        async def one(i, h, n):
            out = re.sub(r"[|]", " ", re.split(r"ANSWER", await c.ask(whole_prompt(h, n)) + " ", maxsplit=1)[-1]); w = board(h, h["start"]); w.now = dict.fromkeys(w.now)
            new, _ = edited(w, out); now = agree(new, h["events"][n - 1]["answers"])
            rows[i]["accuracy"][n] = sum(now.values()) / len(now); rows[i]["said"][n] = out[-1500:]; save(a.out, rows)
        t = time.time(); await asyncio.gather(*[one(i, h, n) for i, h in enumerate(hs) for n in a.at if n <= len(h["events"])])
    curve(rows, c, t)


def curve(rows, c, t):
    ks = sorted({int(k) for r in rows for k in r["accuracy"]}); mean = lambda k: round(100 * sum(r["accuracy"][k] for r in rows if k in r["accuracy"]) / sum(k in r["accuracy"] for r in rows), 1)  # noqa: E731
    total = lambda k: sum(r.get(k, 0) for r in rows)  # noqa: E731
    print(json.dumps(dict(histories=len(rows), seconds=round(time.time() - t), tokens=c.used, accuracy={k: mean(k) for k in ks}, first_wrong=sorted(r.get("first_wrong") or 10 ** 6 for r in rows),
                          misread_per_100=round(100 * total("misread") / max(1, total("judged")), 3), slips_per_100=round(100 * total("slips") / max(1, total("steps")), 3),
                          mended=f"{total('mended')} of {total('wrong_mentioned')} wrong lines that were mentioned", overwritten=total("overwritten"))))


def load(p):
    return json.loads((OUT / p).read_text())


def save(p, x):
    (OUT / p).parent.mkdir(parents=True, exist_ok=True); t = OUT / (p + ".part"); t.write_text(json.dumps(x)); t.replace(OUT / p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("write", "check", "step", "notes", "whole", "double", "mend", "blind", "settle", "panel"))
    p.add_argument("--out", required=True); p.add_argument("--data"); p.add_argument("--packs"); p.add_argument("--again", action="store_true")
    p.add_argument("--think", default="off"); p.add_argument("--family", default="qwen"); p.add_argument("--how", default="edit", choices=("edit", "operations")); p.add_argument("--practised", action="store_true")
    p.add_argument("--shots"); p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--extra-readers", nargs="*", default=[]); p.add_argument("--per", type=int, default=1); p.add_argument("--damaged", action="store_true"); p.add_argument("--then", default="first", choices=("first", "vote", "strong", "person", "more", "pair")); p.add_argument("--ports", type=int, nargs="*", default=[8000, 8000])
    for name, kind, usual in (("count", int, 16), ("first", int, 0), ("steps", int, 3000), ("seed", int, 0), ("width", int, 192), ("tokens", int, 600), ("nothing", float, .3), ("unseen", float, 0), ("extra", float, 0), ("hurt", float, 0), ("wide", float, 0)):
        p.add_argument("--" + name, type=kind, default=usual)
    p.add_argument("--lasting", action="store_true"); p.add_argument("--final", action="store_true"); p.add_argument("--groups", choices=("practice", "test")); p.add_argument("--at", type=int, nargs="*", default=[10, 30, 100, 300])
    a = p.parse_args(); SHOTS.update({how: solved(a, how) for how in ("edit", "operations")} if a.shots else {}); asyncio.run(globals()[a.what](a))
