"""A memory that writes down rules and tests them before it acts (experiment 030, second design).

After every answer a person gives about a saying, Core 1 writes many possible rules for it, each a few lines of plain code. A program carries every rule out on every remembered case.
Rules that do not reproduce all right answers are thrown away. When the saying comes up again the surviving rules are carried out on the record as it is now: if nearly all of them agree on
the change it is written, otherwise the person is asked. So a wrong idea has to pass every remembered case before it can do damage, and doubt shows as rules that disagree.
Core 1 does two small things only: it reads what a message names (`names`), and it proposes rules (`rules`). It is practised on rules whose code is known; no label has to be weighed."""
from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import contextlib
import copy
import functools
import hashlib
import itertools
import json
import random
import re
import signal
import threading
import time
from pathlib import Path

from . import changing_world as cw
from . import experiment_030 as x3
from . import experiment_030_wide as wide
from . import house_sayings as hs
from .changing_world import bare, clock, edited, same

HEAD = "def routine(r, x=None, p=None, n=None):\n"
KINDS = (("Items", "item"), ("Meetings", "meeting"), ("Stocks", "stock"), ("Duties", "duty"), ("Groups", "group"))


# ---------------------------------------------------------------- rules as text
def someone(q):
    head, _, name = q.partition(":"); return {"p": "p", "holder": "r.who(x)", "prev": "r.before(x)", "fix": repr(name)}.get(head) or f"r.who({name!r})"


def put(code):
    """An expression inside a line: names and numbers that are fixed are written out."""
    return ast.literal_eval(code) if code[0] in "'\"" else "{" + code + "}"


def step_code(step):
    k, *v = step; sign = lambda d: "+" if d > 0 else "-"  # noqa: E731
    if k in ("shift", "move"):
        s, d = ("{x}", v[0]) if k == "shift" else v; return f"set {s} = {s} {sign(d)} {abs(d) // 24}d" if d % 24 == 0 else f"set {s} = {s} {sign(d)} {abs(d)}h"
    if k == "count":
        return f"set {{x}} = {{x}} {sign(v[0])} " + ("{n}" if abs(v[0]) == 1 else f"{{{abs(v[0])} * n}}")
    if k == "each":
        return f"set {v[0]} = {v[0]} {sign(v[1])} " + ("{n}" if abs(v[1]) == 1 else f"{{{abs(v[1])} * n}}")
    if k == "stock":
        return f"set {v[0]} = {v[0]} {sign(v[1])} {abs(v[1])}"
    if k == "slot":
        return f"set {{x}} = {clock(v[0])}"
    if k == "after":
        return f"set {{x}} = {{r.time(r.day({v[0]!r}), r.hour({v[0]!r}) + {v[1]})}}"
    if k == "lend":
        return f"set {{x}} = {put(someone(v[0]))} until {put(someone(v[1]))} is back"
    q = put(someone(v[-1])); return f"all {k[3:]} {{p}} -> {q}" if k in ("allitems", "allduties") else f"set {{x}} = {q}" if k == "give" else f"add {q} to {v[0]}" if k == "in" else f"remove {q} from {v[0]}" if k == "out" else f"set {v[0]} = {q}"


def condition_code(c, sign):
    k, *v = c; who = "p" if "person" in sign else "r.who(x)"
    return {"many": lambda: f"len(r.items_of({who})) > {v[0]}", "member": lambda: f"{who} in r.members({v[0]!r})", "n>": lambda: f"n > {v[0]}", "under": lambda: f"r.count(x) < {v[0]}", "pm": lambda: "r.hour(x) >= 12", "lateweek": lambda: "r.day(x) >= 2"}[k]()


def text_line(t):
    return "f" + repr(t) if "{" in t else repr(t)


def rule_text(r, sign, free=True):
    """The rule for a routine of the generator, or a routine written by a helper with its names filled in."""
    if r[0] == "code":
        return tidy(r[1].split("\n", 1)[1], free)
    form, c, steps = r; ls = [text_line(step_code(tuple(s))) for s in steps]; join = lambda z: "return [" + ", ".join(z) + "]"  # noqa: E731
    if form in ("one", "two", "three"):
        return tidy(join(ls))
    t = condition_code(tuple(c), sign); return tidy(f"if {t}:\n    {join(ls)}\n{join(ls[:1])}" if form == "extra" else f"if {t}:\n    {join(ls[:1])}\n{join(ls[1:])}")


class Fill(ast.NodeTransformer):
    """Puts the values of `A = 'bells'` lines where the names stand and writes fixed parts of a text out."""

    def __init__(self): self.known = {}

    def visit_Name(self, q): return copy.deepcopy(self.known[q.id]) if isinstance(q.ctx, ast.Load) and q.id in self.known else q

    def visit_JoinedStr(self, q):
        self.generic_visit(q); out = []
        for v in q.values:
            if isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Constant) and v.conversion == -1 and v.format_spec is None:
                v = ast.Constant(str(v.value.value))
            if out and isinstance(v, ast.Constant) and isinstance(out[-1], ast.Constant):
                out[-1] = ast.Constant(out[-1].value + v.value)
            else:
                out.append(v)
        return out[0] if len(out) == 1 and isinstance(out[0], ast.Constant) else ast.JoinedStr(out)


def nothing(z):
    return isinstance(z, ast.List) and not z.elts


def loose(q):
    """Without the parts that only say when a rule cannot be carried out: no case can ever show them."""
    if isinstance(q, ast.If) and not q.orelse and len(q.body) == 1 and isinstance(q.body[0], ast.Return) and nothing(q.body[0].value):
        return None
    if isinstance(q, ast.If):
        for part in ("body", "orelse"):
            setattr(q, part, [z for z in map(loose, getattr(q, part)) if z is not None] or getattr(q, part))
    if isinstance(q, ast.Return) and isinstance(q.value, ast.IfExp) and (nothing(q.value.body) or nothing(q.value.orelse)):
        q.value = q.value.orelse if nothing(q.value.body) else q.value.body
    return q


def tidy(body, free=True):
    """One way of writing the same rule: fixed names filled in, the guard against naming the same thing twice left out, layout by program."""
    tree = ast.parse(HEAD + "\n".join("    " + z for z in dedent(body))); f = Fill(); out = []
    for q in tree.body[0].body:
        if isinstance(q, ast.Assign) and isinstance(q.targets[0], ast.Name) and re.fullmatch("[A-Z]", q.targets[0].id) and isinstance(q.value, ast.Constant):
            f.known[q.targets[0].id] = q.value; continue
        if isinstance(q, ast.If) and isinstance(q.test, ast.Compare) and isinstance(q.test.ops[0], ast.In) and isinstance(q.test.left, ast.Name) and q.test.left.id == "x" and isinstance(q.test.comparators[0], ast.List):
            continue
        q = loose(q) if free else q; q is not None and out.append(ast.fix_missing_locations(f.visit(q)))
    return "\n".join(ast.unparse(q) for q in out)


def dedent(body):
    ls = [z for z in body.split("\n") if z.strip()]; pad = min(len(z) - len(z.lstrip()) for z in ls); return [z[pad:] for z in ls]


@functools.lru_cache(200000)
def ready(body):
    """The rule as a function, or None when it is no plain calculation. Core 1 wrote it, so nothing but the record can be reached and nothing can run for long."""
    try:
        src = HEAD + "\n".join("    " + z for z in dedent(body)); tree = ast.parse(src)
        for q in ast.walk(tree):
            if isinstance(q, ast.Attribute) and q.attr in ("format", "format_map", "ljust", "rjust", "center", "zfill", "expandtabs") or isinstance(q, ast.BinOp) and isinstance(q.op, ast.Mod) and isinstance(q.left, (ast.Constant, ast.JoinedStr)) and not isinstance(getattr(q.left, "value", ""), int):
                return None   # nothing that makes a text long
            if isinstance(q, ast.Constant) and isinstance(q.value, int) and abs(q.value) > 1000 or isinstance(q, (ast.Pow, ast.LShift, ast.Lambda, ast.FormattedValue)) and (not isinstance(q, ast.FormattedValue) or q.format_spec is not None) or isinstance(q, (ast.FunctionDef,)) and q is not tree.body[0]:
                return None
        return len(tree.body) == 1 and len(body) < 900 and body.count("for ") <= 4 and hs.compiled(src) or None
    except Exception:  # noqa: BLE001 - a reply that is no rule
        return None


@contextlib.contextmanager
def at_most(seconds):
    """A rule takes some millionths of a second. One that loops is stopped, so that it cannot hold up the run."""
    def stop(*_):
        raise TimeoutError
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = signal.signal(signal.SIGALRM, stop); signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)


def carry_out(body, w, args):
    """The lines the rule writes for these names in this record, or None."""
    fn = ready(body)
    if fn is None:
        return None
    try:
        with at_most(1.0):
            out = [str(z) for z in fn(hs.View(w), **args) or []]
    except Exception:  # noqa: BLE001 - it cannot be carried out here, or it takes too long
        return None
    return out if out and len(out) <= 12 and len(set(out)) == len(out) and not any("None" in z for z in out) else None


# ---------------------------------------------------------------- what Core 1 is asked
def told(args):
    return ", ".join(f"{k} = {args[k]}" for k in ("x", "p", "n") if args.get(k) is not None)


def rule_prompt(setting, w, cases):
    """The cases of one saying; the names of this place; no message to act on, because a rule is learned from answers and not from the new message."""
    names = "\n".join([f"People: {', '.join(w.people.values())}"] + [f"{k}: {', '.join(bare(s) for s in w.every_of(v))}" for k, v in KINDS if w.every_of(v)])
    return f"One expression of {setting} always stands for the same rule. Write the rule as code that gives the right change in every case.\n\n{names}\n\n" + "\n\n".join(f"Named: {told(c['args'])}\nRecord then:\n" + c["text"].split("\nRecord then:\n", 1)[1] for c in cases) + "\n\nRule:"


def names_prompt(setting, w, message):
    names = "\n".join([f"People: {', '.join(w.people.values())}"] + [f"{k}: {', '.join(bare(s) for s in w.every_of(v))}" for k, v in KINDS if w.every_of(v)])
    return f"Does this message from {setting} say that something was done here, in an expression only they understand? Reply with the expression and what it names, or: none\n\n{names}\n\nMessage: {message}\n\nReply:"


def names_reply(e):
    return "none" if "saying" not in e else f"expression: {' '.join(e['key'])}\n" + "\n".join(f"{k} = {e['args'][k]}" for k in ("x", "p", "n") if e["args"].get(k) is not None)


def read_names(out, w):
    """(expression, arguments) or None. Only names that are on the lists count."""
    m = re.match(r"expression: (.+)", out.strip())
    if not m:
        return None
    a = {k: v.strip() for k, v in re.findall(r"^([xpn]) = (.+)$", out, re.M)}; low = {bare(s): s for s in w.kind}
    if "x" in a:
        a["x"] = low.get(bare(a["x"]))
    if "p" in a:
        a["p"] = w.people.get(a["p"].lower())
    if "n" in a:
        a["n"] = int(a["n"]) if a["n"].isdigit() else None
    return None if None in a.values() or not a else (m[1].strip().lower(), a)


# ---------------------------------------------------------------- practice
TESTS, RETURNS = {}, {}


def pieces():
    """Conditions and plain results of the helpers' routines, to build new routines from."""
    for sign, qs in wide.ROUTINES.items():
        for q in qs:
            tree = ast.parse(q["code"]); plain = {"r", "x", "p", "n"} | set(q["needs"]); names = lambda z: {n.id for n in ast.walk(z) if isinstance(n, ast.Name)}  # noqa: E731
            for z in ast.walk(tree):
                if isinstance(z, (ast.If, ast.IfExp)) and names(z.test) <= plain | {"len", "min", "max", "sum", "any", "all"} and 8 < len(ast.unparse(z.test)) < 90 and not (isinstance(z, ast.If) and isinstance(z.body[0], ast.Return) and isinstance(z.body[0].value, ast.List) and not z.body[0].value.elts):
                    TESTS.setdefault(sign, []).append((ast.unparse(z.test), {c: k for c, k in q["needs"].items() if c in names(z.test)}))
                if isinstance(z, ast.List) and 1 <= len(z.elts) <= 2 and all(isinstance(e, (ast.JoinedStr, ast.Constant)) for e in z.elts) and names(z) <= plain:
                    RETURNS.setdefault(sign, []).append(([ast.unparse(e) for e in z.elts], {c: k for c, k in q["needs"].items() if c in names(z)}))

def mixed(sign, rng):
    """A new routine out of pieces: two results together, or a condition with a result for each side or for one side only."""
    parts, needs, spare = [], {}, iter("ABCDEFGHIJKL")
    def take(text, own):
        for c, k in own.items():
            new = next(spare); needs[new] = k; text = re.sub(rf"(?<![A-Za-z'\"]){c}(?![A-Za-z'\"])", "@" + new, text)
        return text.replace("@", "")
    a, na = rng.choice(RETURNS[sign]); b, nb = rng.choice(RETURNS[sign]); a, b = [take("\n".join(a), na).split("\n"), take("\n".join(b), nb).split("\n")]; form = rng.choices(("both", "either", "more", "only"), (3, 4, 3, 1))[0]
    if form == "both":
        body = f"    return [{', '.join(a + b)}]"
    else:
        t, nt = rng.choice(TESTS[sign]); t = take(t, nt); parts = {"either": (a, b), "more": (a, a + b), "only": (a, [])}[form]
        body = f"    if {t}:\n        return [{', '.join(parts[0])}]\n    return [{', '.join(parts[1])}]" if rng.random() < .5 else f"    if {t}:\n        return [{', '.join(parts[1])}]\n    return [{', '.join(parts[0])}]"
    return dict(sign=sign, needs=needs, code=HEAD + body, reason="mixed")


def given(w, seed, sayings, share):
    """Sayings for one practice workplace: helpers' routines as they are, and new ones out of their pieces."""
    rng = random.Random(seed); out, used = [], set(); taken = {q[:4] for s in list(w.kind) + list(w.people) + [w.pack["setting"], w.pack["other_team"]] for q in bare(s).split()}
    for _ in range(600):
        if len(out) == sayings:
            break
        sign = rng.choices(list(hs.SIGNS), list(hs.SIGNS.values()))[0]; q = mixed(sign, rng) if rng.random() < share else rng.choice(wide.ROUTINES[sign]); s = rng.choice(wide.SAID[sign]); stems = {k[:4] for k in s["key"]}
        if sum(z["sign"] == sign for z in out) >= 2 or stems & (taken | used):
            continue
        names = {}
        for c, k in q["needs"].items():
            pool = [z for z in (k if isinstance(k, list) else list(w.people.values()) if k == "person" else w.every_of(k)) if isinstance(k, list) or z not in names.values()]
            if not pool:
                break
            names[c] = rng.choice(pool)
        if len(names) < len(q["needs"]):
            continue
        try:
            head, body = q["code"].split("\n", 1); own = [c for c, k in q["needs"].items() if k in wide.NAMED]; guard = f"    if x in [{', '.join(own)}]:\n        return []\n" if own and sign != "person" else ""
            r = ["code", head + "\n" + "".join(f"    {c} = {v!r}\n" for c, v in names.items()) + guard + "\n".join("    " + z for z in dedent(body)), q["reason"]]; good = hs.often(w, sign, r, rng, 60) > .2
        except Exception:  # noqa: BLE001 - pieces that do not go together
            continue
        if good:
            used |= stems; out.append({"sign": sign, "routine": r, **{k: s[k] for k in ("words", "key", "form", "gaps")}})
    return out


def one(job):
    number, steps, seed, per, share, new = job; rng = random.Random(f"rule {seed} {number}"); pk = cw.with_groups(wide.PACKS[number % len(wide.PACKS)], random.Random(number), "practice"); own = rng.random() < share
    try:
        h = cw.history(pk, steps, 9000000 + 100000 * seed + number, house=lambda w, s, sd: hs.House(w, s, sd, sayings=6, times=9, given=given(w, sd, 6, new) if own else None), wide=.1, extra=.2)
    except Exception as e:  # noqa: BLE001
        return [], repr(e)[:200]
    out = []; ev = h["events"]
    for s in h["sayings"]:
        s.setdefault("gaps", [])
    for i, s in enumerate(h["sayings"]):
        uses = [e for e in ev if e.get("saying") == i]; said = s["gaps"] and [t for t in s["gaps"] if hs.usable(s, t)]
        for e in uses:
            e["message"] = hs.fill(h, e, rng.choice(said), rng) if said and rng.random() < .75 else e["plain"]
        entries = [x3.use_entry(h, e) for e in uses]; right = lambda body: all(set(carry_out(body, c["w"], e["args"]) or ()) == c["ops"] for c, e in zip(entries, uses))  # noqa: E731
        body = next((b for b in (rule_text(s["routine"], s["sign"]), rule_text(s["routine"], s["sign"], False)) if right(b)), None)
        if body is None:   # the rule must give the right change wherever it was used
            return [], f"rule and routine differ: {s['routine']}"
        for _ in range(per):
            some = sorted(rng.sample(entries, min(len(entries), rng.choices(range(1, 8), (3, 5, 5, 4, 3, 2, 1))[0])), key=lambda c: c["order"])
            if some:
                out.append((rule_prompt(h["setting"], some[-1]["w"], some), body, "rule"))
    for e in rng.sample(ev, min(len(ev), 9)):
        if "message" not in e:
            e["message"] = e["plain"]
        out.append((names_prompt(h["setting"], x3.place(h, e["before"]), e["message"]), names_reply(e), "names"))
    return out, None


def pairs(a):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    for f in a.routines:
        for q in json.loads(Path(f).read_text()):
            wide.ROUTINES.setdefault(q["sign"], []).append(q)
    pieces(); seen = set()
    for f in a.said:
        for h in json.loads(Path(f).read_text()):
            for s in h["sayings"]:
                if len(s.get("gaps", ())) >= 4 and (s["words"], s["form"]) not in seen:
                    seen.add((s["words"], s["form"])); wide.SAID.setdefault(s["sign"], []).append({k: s[k] for k in ("words", "key", "form", "gaps")})
    wide.PACKS.extend(x3.settings(json.loads(Path(a.packs).read_text()))[24:])
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        got = list(pool.map(one, [(i, a.steps, a.seed, a.per, a.own, a.new) for i in range(a.first, a.first + a.count)], chunksize=4))
    out = [x for g, _ in got for x in g]; bad = collections.Counter(f for _, f in got if f); print(json.dumps(dict(histories=a.count, faults=sum(bad.values()), pairs=len(out), kinds=collections.Counter(x[2] for x in out), letters=round(sum(len(x[0]) for x in out) / max(1, len(out))), rules=len({x[1] for x in out if x[2] == "rule"})))); print(bad.most_common(3))
    if a.show:
        for k in ("rule", "rule", "names"):
            x = random.choice([x for x in out if x[2] == k]); print(f"\n######## {k}\n{x[0]}\n-----\n{x[1]}")
    out = [list(x[:2]) for x in out]; random.Random(a.seed).shuffle(out); Path(a.out).write_text(json.dumps(out)); print("PAIRS", len(out))


# ---------------------------------------------------------------- the memory
SAID = {}   # replies by the exact question: several ways of deciding can then be compared in one run without asking the model twice


async def say(c, text, n=1, warm=0.0, seed=0, tokens=260):
    """n replies of the small model to one text, asked once."""
    k = id(c), text, n, warm, seed, tokens
    if k not in SAID:
        SAID[k] = asyncio.ensure_future(said_now(c, text, n, warm, seed, tokens))
    return await SAID[k]


async def said_now(c, text, n, warm, seed, tokens):
    body = dict(model="m", messages=[dict(role="user", content=text)], max_tokens=tokens, seed=seed, temperature=warm, n=n, chat_template_kwargs=dict(enable_thinking=False))
    async with c.gate:
        for k in range(8):
            try:
                async with c.s.post(c.url, json=body) as r:
                    d = await r.json()
                c.used[0] += d["usage"]["prompt_tokens"]; c.used[1] += d["usage"]["completion_tokens"]
                return [(x["message"].get("content") or "").split("</think>")[-1].strip() if x["finish_reason"] != "length" else "" for x in d["choices"]]
            except Exception as e:  # noqa: BLE001 - keep the run alive, report after eight tries
                err = repr(e); await asyncio.sleep(2 * k + 1)
        raise RuntimeError(err)


def explains(body, cases):
    return all(set(carry_out(body, c["w"], c["args"]) or ()) == c["ops"] for c in cases)


def decide(rules, w, args):
    """What the surviving rules do with the record as it is now: (the likeliest record, its share of the rules that can be carried out, how many proposals stand behind them)."""
    answers, best = collections.Counter(), {}
    for body, n in rules.items():
        ls = carry_out(body, w, args); new = copy.deepcopy(w)
        if ls is None or new.run("\n".join(ls)):
            continue
        k = x3.e29.key(new); answers[k] += n; best.setdefault(k, new)
    if not answers:
        return None, 0.0, 0
    k, n = answers.most_common(1)[0]; return best[k], n / sum(answers.values()), sum(answers.values())


class Book:
    """The notebook of one workplace: the answers for each expression, and the rules that still explain all of them."""

    def __init__(self, room, reader, setting, seed=0):
        _, self.many, ports, sure = reader; self.many, self.setting, self.seed, self.fit, self.old = int(self.many), setting, seed, {}, set(); p = [float(z) / 100 for z in sure.split("/")]; self.sure, self.fits, self.early = p[0], p[1] if len(p) > 1 else 0.0, p[2:]   # `90/30/101/98`: 90% of the surviving rules agree and 30% of the first proposals survived; after one answer 101% have to agree (= always ask again), after two answers 98%
        self.writers = [room[reader[0], p] for p in ports.split("+")]; self.cases, self.rules = collections.defaultdict(list), collections.defaultdict(collections.Counter)

    def known(self, expression):
        """The expression of the notebook that shares at least half of its word beginnings with this one, or the expression itself."""
        stems = lambda z: {x3.stem(q)[:4] for q in re.findall(r"[a-z]+", z)}; mine = stems(expression); near = lambda k: len(stems(k) & mine) / max(1, len(stems(k) | mine)); best = max(self.cases, key=near, default=None)  # noqa: E731
        return best if best is not None and near(best) >= .5 else expression

    async def names(self, w, message, answered=False):
        """What the message names. The first reading counts. When it finds nothing the message is read eight more times with some freedom: two readings that agree on an expression of the notebook
        are believed. After a question (`answered`) we know that the words had to be explained, so the likeliest reading that names something is taken."""
        text = names_prompt(self.setting, w, message); got = read_names((await say(self.writers[0], text, tokens=60))[0], w)
        if got is None and (answered or self.cases):
            count = collections.Counter()
            for r in await say(self.writers[0], text, 24 if answered else 8, 1.0, self.seed, 60):
                r = read_names(r, w)
                if r and (answered or self.known(r[0]) in self.cases):
                    count[self.known(r[0]), tuple(sorted(r[1].items()))] += 1
            best = count.most_common(1); got = (best[0][0][0], dict(best[0][0][1])) if best and best[0][1] >= (1 if answered else 2) else None
        return got and (self.known(got[0]), got[1])

    def file(self, expression, case):
        """A new answer goes into the notebook. The rules are looked at again when the expression comes up the next time."""
        self.cases[expression].append(case); self.old.add(expression)

    async def learn(self, expression, least=16, tries=3):
        """After new answers: rules that do not give them are thrown away, new ones are proposed from all cases, and more when hardly any fits."""
        case = self.cases[expression][-1]; cs = self.cases[expression]; keep = collections.Counter({b: n for b, n in self.rules[expression].items() if explains(b, cs)}); text = rule_prompt(self.setting, case["w"], cs[-8:])
        for t in range(tries):
            got = await asyncio.gather(*[say(c, text, self.many // len(self.writers), 1.0 if t == 0 else 1.25, self.seed + 97 * t + j) for j, c in enumerate(self.writers)]); fresh = collections.Counter(b for part in got for b in part if b)
            good = {b: n for b, n in fresh.items() if explains(b, cs)}; keep.update(good); self.fit[expression] = sum(good.values()) / max(1, sum(map(len, got))) if t == 0 else self.fit[expression]
            if sum(keep.values()) >= least:
                break
        self.rules[expression] = keep; self.old.discard(expression); return keep

    least = 8, 8, 5, 3, 1   # so many proposals must stand behind the answer after 1, 2, 3, 4 and more cases: one rule that explains five cases is hardly ever wrong

    async def judge(self, expression, w, args, least=None):
        """The record to write, or None = ask."""
        if not self.cases.get(expression):
            return None, 0.0, 0
        n_cases = len(self.cases[expression]); sure = self.early[n_cases - 1] if n_cases <= len(self.early) else self.sure
        if sure > 1:
            return None, None, 0
        if expression in self.old:
            await self.learn(expression)
        new, share, n = decide(self.rules[expression], w, args); return (new if n >= (least or self.least[min(n_cases, 5) - 1]) and share >= sure and self.fit.get(expression, 1.0) >= self.fits else None), share, n


BIG = """A group of people has private expressions. Each expression always stands for the same small rule that is carried out on a shared record. Below are cases of ONE expression: what the message named, some lines of the record at that moment, and the right change that a person gave.
Find out which rules could explain ALL cases, and write each as the body of a Python function `routine(r, x, p, n)`: x = the item, duty, meeting or stock that was named, p = the person that was named, n = the number that was named (only what stands under "Named" exists).
{house}

The function returns a list of change lines, exactly in the form of the cases, with names and numbers filled in, for example
return [f'set {{x}} = Ada', 'set bells = bells - 2']
or
if r.who('sweeping') == p:
    return [f'set {{x}} = {{r.before(x)}}']
return [f'set {{x}} = {{p}}', f'add {{p}} to night riders']
What it may use, always as it was BEFORE the message: r.who(item or duty), r.before(name) = the value before the latest change, r.count(stock), r.day(meeting) with 0 = Monday, r.hour(meeting), r.members(group), r.items_of(person), r.duties_of(person), r.time(day, hour) = the text of a time, and len, min, max, sorted, sum, any, all, range. Lines about the same name refer to themselves only as in `set bells = bells - 2` or `set huddle = huddle + 1h`.
Test every rule on every case before you write it down. Then reply with the likeliest rules that explain all cases and differ in what they would do in other situations: at most five, the likeliest first, only one if nothing else is likely. Put each into its own block between ``` and ```, only the body.

"""
BIG_NAMES = """{text}

The reply has this form (only the lines that apply; x = the item, duty, meeting or stock that is named, p = the person, n = the number written as a figure):
expression: the main words of the expression, without names and little words, always written the same way
x = pump
p = Ada
n = 4
Reply `none` when nothing was done here in such an expression: an ordinary message in plain words that says itself what changed, a question whether it happened, a story about last year, or news about another group.
An expression can be any odd or picture-like phrase whose effect on the record is not said. If something was done and the words do not say what changes, it is such an expression.

Solved examples from other places (their lists are left out):
Message: The rope got greased.
expression: greased
x = rope

Message: Hey just wanted to put it on record that 8 coins went on the striped bell this morning, nothing to act on, just logging it
expression: striped bell
x = coins
n = 8

Message: A: Milo walked the glass camel with the lens today. B: Noted.
expression: glass camel
x = lens
p = Milo

Message: Sofia fed the sleepy lighthouse again.
expression: sleepy lighthouse
p = Sofia

Message: The audit starts 3 hours earlier than it did until now.
none

Message: Sana has taken over all of Mara's duties.
none

Message: Did the lens ever go on the outer bell?
none"""


class BigBook(Book):
    """The same memory with the large model as reader and writer of rules, to see what the design does without Core 1. It is asked several times; a rule counts once for each reply it is in."""
    least = 2, 2, 2, 1, 1

    async def names(self, w, message, answered=False):
        c = self.writers[0]; text = names_prompt(self.setting, w, message).replace("\n\nReply:", ""); got = read_names((await c.ask(BIG_NAMES.format(text=text))).strip().strip("`"), w)
        return got and (self.known(got[0]), got[1])

    async def learn(self, expression, least=2, tries=2):
        cs = self.cases[expression]; case = cs[-1]; keep = collections.Counter({b: n for b, n in self.rules[expression].items() if explains(b, cs)}); text = BIG.format(house=x3.HOUSE) + rule_prompt(self.setting, case["w"], cs[-8:]).split("\n\n", 1)[1].rsplit("\n\nRule:", 1)[0]
        for t in range(tries):
            got = await asyncio.gather(*[c.ask(text, seed=self.seed + 97 * t + j) for j in range(self.many) for c in self.writers])
            for out in got:
                for b in dict.fromkeys(re.findall(r"```(?:python)?\n(.*?)```", out, re.S)):
                    b = b.split("\n", 1)[1] if b.lstrip().startswith("def ") else b
                    try:
                        b = tidy(b)
                    except Exception:  # noqa: BLE001 - no rule
                        continue
                    if explains(b, cs):
                        keep[b] += 1
            if sum(keep.values()) >= least:
                break
        self.rules[expression] = keep; self.old.discard(expression); return keep


def practised(a):
    """Which sayings of a file behave on all of their uses exactly like a routine that Core 1 practised, with other names filled in? Writes {"history saying": true or false} and prints only the numbers."""
    known = collections.defaultdict(list); out = {}
    for f in a.routines:
        for q in json.loads(Path(f).read_text()):
            known[q["sign"]].append((list(q["needs"]), q["code"].split("\n", 1)))
    for i, h in enumerate(x3.load(a.data)[a.first:a.first + a.count]):
        for k, s in enumerate(h["sayings"]):
            cs = [x3.use_entry(h, e) for e in h["events"] if e.get("saying") == k]; own = rule_text(hs.thaw(s["routine"]), s["sign"]); w = cs[0]["w"]
            texts = {c.value for c in ast.walk(ast.parse("def f():\n" + "\n".join("    " + z for z in own.split("\n")))) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
            names = sorted({z for z in list(w.kind) + list(w.people) if z in own} | {z for z in texts if 2 < len(z) < 40 and "set" not in z and "=" not in z}); out[f"{a.first + i} {k}"] = any(same_everywhere(q, names, cs, s["sign"]) for q in known[s["sign"]])
    x3.save(a.out, out); print(json.dumps(dict(sayings=len(out), behave_like_a_practised_routine=sum(out.values()))))


def same_everywhere(q, names, cases, sign):
    needs, (head, rest) = q
    for given_names in itertools.permutations(names, len(needs)):
        try:
            body = rule_text(("code", head + "\n" + "".join(f"    {k} = {v!r}\n" for k, v in zip(needs, given_names)) + rest), sign)
        except Exception:  # noqa: BLE001 - these names do not fit
            continue
        if explains(body, cases):
            return True
    return False


async def single(room, cast, setting, w, message, cases, log):
    """One message with a given notebook: the cases are filed under the expressions found in them, and rules are made only if the message uses one of these. Without an expression the direct versions decide."""
    book = Book(room, cast[0], setting); filed = [(await book.names(c["w"], c["message"], True), c) for c in cases if "w" in c]
    for read, c in filed:
        read and book.file(book.known(read[0]), dict(c, args=read[1]))
    read = await book.names(w, message)
    if read is None:
        return (await x3.together(room, list(cast[1:]), setting, w, message, cases, log))[0]
    return (await book.judge(read[0], w, read[1]))[0]


async def plain(a):
    await x3.plain(a)


async def track(a):
    """The same test as `experiment_030.track`, every saying on its own, for the memory that tests its rules. Messages in which it finds no expression go to the four direct versions (second reader)."""
    x3.prepare(a); ways = a.cast[0][3].split(":")   # `90/30/101:95/30/101` = two ways of deciding, compared in one run
    async with x3.Room(a, a.cast) as room:
        await asyncio.gather(*[track_one(a, room, w, a.out if len(ways) == 1 else a.out.replace(".json", f"-{w.replace('/', '_')}.json")) for w in ways])
    print(json.dumps(dict(tokens={f"{w} {p}": c.used for (w, p), c in room.items()})))


async def track_one(a, room, way, out):
    hist = x3.load(a.data)[a.first:a.first + a.count]; common = x3.load("common.json"); rows = []; reader, direct = (*a.cast[0][:3], way), list(a.cast[1:])
    same_run = dict(data=a.data, sum=hashlib.sha256((x3.OUT / a.data).read_bytes()).hexdigest()[:16], readers=[",".join(reader)] + a.readers[1:], at_least=0, first=a.first, count=a.count); due = sum("saying" in e or "hush" in e for h in hist for e in h["events"])
    seen = {}; Book_ = BigBook if reader[0] == "bigrules" else Book

    async def answered(i, h, j):
        """How the memory files the case of message j, read once for all sayings of this workplace."""
        if (i, j) not in seen:
            e = h["events"][j]; w = x3.place(h, e["before"]); seen[i, j] = asyncio.ensure_future(Book_(room, reader, h["setting"], seed=j).names(w, e["message"], True))
        return await seen[i, j]

    async def one_saying(i, h, k):
        book = Book_(room, reader, h["setting"], seed=1000 * i + k + 7); ev = h["events"]; note = []; done = set()
        for j, e in enumerate(ev):
            if (e.get("saying") if "saying" in e else -1 - e["hush"] if "hush" in e else None) != k:
                continue
            before = [(q, u) for q, u in enumerate(ev[:j]) if "saying" in u and u["saying"] != k and u["nth"] <= 3]   # the same cases of other sayings that every method has
            for q, u in before:
                if q not in done:
                    done.add(q); r = await answered(i, h, q); r and book.file(book.known(r[0]), dict(x3.use_entry(h, u), args=r[1]))
            w = x3.place(h, e["before"]); right = edited(w, e["edit"])[0]; log = []; read = await book.names(w, e["message"]); share = n = None
            if read:
                new, share, n = await book.judge(read[0], w, read[1])
            else:
                cases = x3.choose(sorted([x3.use_entry(h, u) for _, u in before] + note, key=lambda c: c["order"]), e["message"], w, common); new = (await x3.together(room, direct, h["setting"], w, e["message"], cases, log))[0]
            asked, wrong = x3.verdict([new], right); true_args = {k0: v for k0, v in e["args"].items() if v is not None}; best = decide(book.rules[read[0]], w, read[1])[0] if read and book.cases.get(read[0]) else None
            rows.append(dict(history=a.first + i, at=j, saying=e.get("saying", -1), nth=e.get("nth", 0), cases=len(note), filed=len(book.cases.get(read[0], ())) if read else None, shown=0, asked=asked, wrong=wrong, said=["ask" if new is None else "right" if same(new, right) else "wrong"], share=share, behind=n, fit=read and book.fit.get(read[0]),
                             read=read and [read[0], read[1] == true_args], replies=log, top=best is not None and same(best, right), kind=h.get("sayings_from", "")))
            if asked and "saying" in e:
                c = x3.use_entry(h, e); note.append(c); read = await answered(i, h, j) or read
                if read:
                    book.file(book.known(read[0]), dict(c, args=read[1]))
            if len(rows) % 20 == 0:
                x3.save(out + ".running", dict(same_run, done=False, due=due, rows=rows))
    t = time.time(); await asyncio.gather(*[one_saying(i, h, k) for i, h in enumerate(hist) for k in range(-len(h["sayings"]), len(h["sayings"]))])
    assert len(rows) == due, (len(rows), due)
    x3.save(out, dict(same_run, done=True, due=due, rows=rows)); (x3.OUT / (out + ".running")).unlink(missing_ok=True); print(json.dumps(dict(way=way, seconds=round(time.time() - t), uses=len(rows)))); a.blind or x3.report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("pairs", "track", "plain", "practised")); p.add_argument("--routines", nargs="*", default=[]); p.add_argument("--said", nargs="*", default=[]); p.add_argument("--packs", default="runs/029/packs-train.json"); p.add_argument("--out", required=True); p.add_argument("--show", action="store_true")
    p.add_argument("--own", type=float, default=.6); p.add_argument("--new", type=float, default=.4); p.add_argument("--data"); p.add_argument("--readers", nargs="*", default=[]); p.add_argument("--blind", action="store_true"); p.add_argument("--old", action="store_true"); p.add_argument("--shots"); p.add_argument("--ordinary-shots"); p.add_argument("--think", default="off")
    for n, v in dict(first=0, count=100, steps=120, seed=1, per=3, workers=8, width=200, tokens=700).items():
        p.add_argument("--" + n, type=int, default=v)
    a = p.parse_args(); r = globals()[a.what](a); asyncio.run(r) if asyncio.iscoroutine(r) else None
