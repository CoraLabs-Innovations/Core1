"""Experiment 030, third round of practice: sayings that stand for house routines invented by helpers, not drawn from a program's space.

A routine is a small function with open names (a person, a stock, a number ...), so it can live in any practice setting. The label is again worked out by weighing:
every invented routine of the same sign, with every way to fill its open names, and every routine of the program's space, against the cases shown. Half of the
weight belongs to each family. If what is left agrees on the change with at least 95% the answer is the change, otherwise `ask` with the two likeliest readings.
The wording comes from the practice sayings of the first rounds: words, form and sentences never had anything to do with the routine.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import re
from pathlib import Path

from . import changing_world as cw
from . import experiment_030 as x3
from . import house_sayings as hs
from .changing_world import bare

ROUTINES, SAID, PACKS, COMMON = {}, {}, [], {}
NAMED = ("item", "duty", "meeting", "stock", "group")


def ways(needs, w):
    """Every way to fill the open names of a routine in this setting."""
    pools = [k if isinstance(k, list) else list(w.people.values()) if k == "person" else w.every_of(k) for k in needs.values()]
    return [dict(zip(needs, v)) for v in itertools.product(*pools) if len({q for q in v if isinstance(q, str)}) == sum(isinstance(q, str) for q in v)]


def written_out(q, names):
    """The routine as plain code for one setting, with the names filled in."""
    head, body = q["code"].split("\n", 1); pad = re.match(r"\s*", body)[0]; own = [c for c, k in q["needs"].items() if k in NAMED]
    guard = f"{pad}if x in [{', '.join(own)}]:\n{pad}    return []\n" if own and q["sign"] != "person" else ""
    return ["code", head + "\n" + "".join(f"{pad}{c} = {v!r}\n" for c, v in names.items()) + guard + body, q["reason"].format(**names)]


def invent(w, seed, sayings):
    """Sayings for one workplace: routines of the helpers, words and sentences of other practice sayings."""
    rng = random.Random(seed); out, used = [], set(); taken = {q[:4] for s in list(w.kind) + list(w.people) + [w.pack["setting"], w.pack["other_team"]] for q in bare(s).split()}
    for _ in range(400):
        if len(out) == sayings:
            break
        sign = rng.choices(list(hs.SIGNS), list(hs.SIGNS.values()))[0]; i = rng.randrange(len(ROUTINES[sign])); q = ROUTINES[sign][i]; s = rng.choice(SAID[sign]); stems = {k[:4] for k in s["key"]}
        if sum(z["sign"] == sign for z in out) >= 2 or stems & (taken | used) or any(z["from"] == [sign, i] for z in out):
            continue
        fills = ways(q["needs"], w)
        if not fills:
            continue
        r = written_out(q, rng.choice(fills))
        if hs.often(w, sign, r, rng, 60) > .2:
            used |= stems; out.append({"sign": sign, "routine": r, "from": [sign, i], **{k: s[k] for k in ("words", "key", "form", "gaps")}})
    return out


def answers_of_all(h, i, uses):
    """What every invented routine with every filling would have done at each use of this saying: only those that are right at one use at least can ever explain a case."""
    sign = h["sayings"][i]["sign"]; worlds = [x3.place(h, e["before"]) for e in uses]; views = [hs.View(w) for w in worlds]; want = [frozenset(e["ops"].split("\n")) for e in uses]; kept = []
    for q in ROUTINES[sign]:
        fn = hs.compiled(q["code"]); room = fn.__globals__; own = [c for c, k in q["needs"].items() if k in NAMED]; fills = ways(q["needs"], worlds[0])
        for f in fills:
            room.update(f); got = []; bad = {f[c] for c in own}
            for v, e in zip(views, uses):
                if e["args"].get("x") in bad:
                    got.append(None); continue
                try:
                    got.append(frozenset(fn(v, **e["args"]) or ()) or None)
                except Exception:  # noqa: BLE001 - it cannot be carried out at that moment
                    got.append(None)
            if any(g == t for g, t in zip(got, want)):
                kept.append((1 / len(ROUTINES[sign]) / len(fills), got, q["reason"], f))
    return worlds, want, kept


def label(h, i, uses, table, known, j, sure=.95, fewest=2):
    """(reply without the change, does the likeliest change agree with the true one) for use j, when the uses `known` are in the notebook."""
    worlds, want, kept = table; sign = h["sayings"][i]["sign"]; w, e = worlds[j], uses[j]; total, why = collections.Counter(), {}
    gen, _ = hs.weigh(w, sign, [(worlds[k], uses[k]["args"], set(want[k])) for k in known], (w, e["args"])); told = {a: hs.means(r, sign) for a, r in hs.WHY.items()}
    for a, v in gen.items():
        total[a] += v / 2; why[a] = (v / 2, told.get(a)) if a in told else (0, None)
    for v, got, reason, f in kept:
        if got[j] is not None and all(got[k] == want[k] for k in known):
            a = hs.useful(w, sorted(got[j])); total[a] += v / 2; best = why.get(a, (0, None)); why[a] = (v / 2, reason.format(**f)) if v / 2 > best[0] or best[1] is None else best
    if not total:
        return None, False
    first = total.most_common(2); share = first[0][1] / sum(total.values()); true = hs.useful(w, e["ops"].split("\n")); names = [why[a][1] for a, _ in first if why[a][1]]
    if share >= sure and len(known) >= fewest:
        return ("Because: " + names[0] if names else None), first[0][0] == true
    if len(first) == 1:   # too few cases to be sure, although only one reading is at hand
        names = [names[0], "something else"] if names else []
    return ("Because: " + " OR ".join(names) + "\nask" if names else None), True


def one(job):
    number, steps, seed, how, per = job; rng = random.Random(f"{seed} {number}"); pk = cw.with_groups(PACKS[number % len(PACKS)], random.Random(number), "practice"); line = True
    try:
        h = cw.history(pk, steps, 7000000 + 1000 * seed + number, house=lambda w, s, sd: hs.House(w, s, sd, sayings=6, times=8, given=invent(w, sd, 6)), wide=.1, extra=.2)
    except Exception as e:  # noqa: BLE001
        return [], repr(e)[:200]
    for i, s in enumerate(h["sayings"]):
        good = [t for t in s["gaps"] if hs.usable(s, t)]; rng.shuffle(good)
        for k, e in enumerate([e for e in h["events"] if e.get("saying") == i]):
            e["message"] = hs.fill(h, e, good[k % len(good)], rng) if good and rng.random() < .8 else e["plain"]
    for e in h["events"]:
        e.setdefault("message", e["plain"])
    x3.vary(h, rng); ev = h["events"]; made, out = {}, []; get = lambda e: made.setdefault(id(e), x3.use_entry(h, e))  # noqa: E731
    uses = {i: [e for e in ev if e.get("saying") == i] for i in range(len(h["sayings"]))}; table = {i: answers_of_all(h, i, u) for i, u in uses.items() if u}
    for j, e in enumerate(ev):
        if "saying" not in e:
            continue
        i = e["saying"]; before = [u for u in ev[:j] if "saying" in u]; mine = [u for u in before if u["saying"] == i]
        for n in rng.choices(range(8), (1, 3, 4, 4, 3, 2, 1, 1), k=per):
            rest = sorted({u["saying"] for u in before} - {i}); some = set(rng.sample(rest, min(3, len(rest)))); more = [u for u in before if u["saying"] in some and u["nth"] <= 3] if rng.random() < .8 else []
            entries = sorted((get(u) for u in rng.sample(mine, min(n, len(mine))) + more), key=lambda c: c["order"]); w = x3.place(h, e["before"]); cases = x3.choose(entries, e["message"], w, COMMON); own = {id(get(u)): k for k, u in enumerate(uses[i])}
            known = [own[id(c)] for c in cases if id(c) in own]
            if not known:
                if rng.random() < .6:
                    continue
                reply = "ask"
            else:
                reply, fine = label(h, i, uses[i], table[i], known, uses[i].index(e))
                if reply is None or not fine:
                    continue
                reply = reply if reply.endswith("ask") else reply + "\n" + (e["ops"] if how == "operations" else e["edit"])
            out.append((x3.core_prompt(h["setting"], w.text(True), e["message"], how, cases), reply, "ask" if reply.endswith("ask") else "known", len(known)))
    return out, None


def main():
    global COMMON
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(); p.add_argument("--routines", nargs="+", required=True); p.add_argument("--said", required=True); p.add_argument("--packs", default="runs/029/packs-train.json"); p.add_argument("--rest"); p.add_argument("--rest-from", type=int, default=50000); p.add_argument("--rest-many", type=int, default=8000)
    p.add_argument("--first", type=int, default=0); p.add_argument("--count", type=int, default=8); p.add_argument("--steps", type=int, default=120); p.add_argument("--seed", type=int, default=1); p.add_argument("--per", type=int, default=1); p.add_argument("--how", default="operations"); p.add_argument("--workers", type=int, default=8); p.add_argument("--out", required=True); p.add_argument("--show", action="store_true"); a = p.parse_args()
    for f in a.routines:
        for q in json.loads(Path(f).read_text()):
            ROUTINES.setdefault(q["sign"], []).append(q)
    seen = set()
    for h in json.loads(Path(a.said).read_text()):
        for s in h["sayings"]:
            if len(s.get("gaps", ())) >= 4 and (s["words"], s["form"]) not in seen:
                seen.add((s["words"], s["form"])); SAID.setdefault(s["sign"], []).append({k: s[k] for k in ("words", "key", "form", "gaps")})
    PACKS.extend(x3.settings(json.loads(Path(a.packs).read_text()))[24:]); COMMON = json.loads((x3.OUT / "common.json").read_text())
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        got = list(pool.map(one, [(i, a.steps, a.seed, a.how, a.per) for i in range(a.first, a.first + a.count)], chunksize=2))
    pairs = [x for g, _ in got for x in g]; faults = collections.Counter(f for _, f in got if f); print(json.dumps(dict(histories=a.count, faults=len([1 for _, f in got if f]), pairs=len(pairs), kinds=collections.Counter(x[2] for x in pairs), settled_by_cases={k: f"{sum(x[2] == 'known' for x in pairs if x[3] == k)}/{sum(x[3] == k for x in pairs)}" for k in range(6)}))); print(faults.most_common(3))
    if a.show:
        for k in ("known", "ask"):
            x = random.Random(3).choice([x for x in pairs if x[2] == k and x[3] >= 2]); print(f"\n######## {k}\n{x[0]}\n-----\n{x[1]}")
    out = [list(x[:2]) for x in pairs]
    if a.rest:
        out += json.loads(Path(a.rest).read_text())[a.rest_from:a.rest_from + a.rest_many]
    random.Random(a.seed).shuffle(out); Path(a.out).write_text(json.dumps(out)); print("PAIRS", len(out))


if __name__ == "__main__":
    main()
