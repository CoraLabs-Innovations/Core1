"""Sayings of an invented workplace: words that nobody can guess, each standing for one small routine over the record.

A routine is a main step on what the message names, up to two side steps on lines that are fixed for the workplace, and sometimes a condition.
`tables` lists all steps with their weights; `draw` picks a routine from them and `weigh` goes through the same ones, so we know by program whether the cases seen so far
decide a new message."""
from __future__ import annotations

import ast
import collections
import copy
import functools
import itertools
import random
import re

from .changing_world import State, bare, clock

SIGNS = {"item": .30, "item_person": .10, "person": .24, "stock": .14, "meeting": .12, "duty": .10}   # what the message names
FORMS = {"one": .15, "two": .47, "three": .22, "extra": .10, "either": .06}                           # how the steps combine
HELD = {"has", "after"}                                                                               # blocks that practice never draws; the final test does


def spread(rows):
    """[(weight of a family, its members)] as one list of (member, weight)."""
    return [(x, w / len(xs)) for w, xs in rows if xs for x in xs]


def people_for(w, sign, side):
    """Ways to say who. holder = who has or does the named thing now, prev = who had it just before, p = the person named."""
    one = lambda name, kind: [f"{name}:{s}" for s in w.every_of(kind)]  # noqa: E731
    fixed = [(.30 if not side else .12, [f"fix:{q}" for q in w.people.values()]), (.25 if not side else .12, one("doer", "duty")), (.10 if not side else .06, one("has", "item"))]
    if sign in ("item", "duty", "item_person"):
        fixed += [(.20, ["prev"])] + ([(.40, ["holder"])] if side else [])
    return spread(fixed + ([(.45 if side else .20, ["p"])] if sign in ("person", "item_person") else []))


def mains(w, sign):
    who = people_for(w, sign, False); out = []
    if sign in ("item", "duty", "item_person"):
        out += [(("give", q), .75 * v) for q, v in who]
        out += [(("lend", q, u), .25 * v / 2) for q, v in who for u in ("holder", "p" if sign == "item_person" else "prev") if u != q]
    if sign == "person":
        away = [(q, v) for q, v in who if q != "p"]
        out += [(("allitems", q), .22 * v) for q, v in away] + [(("allduties", q), .14 * v) for q, v in away]
        out += spread([(.22, [("duty", s, "p") for s in w.every_of("duty")]), (.22, [("item", s, "p") for s in w.every_of("item")]),
                       (.12, [("in", s, "p") for s in w.every_of("group")]), (.08, [("out", s, "p") for s in w.every_of("group")])])
    if sign == "stock":
        out += spread([(.30, [("count", -1), ("count", 1)]), (.70, [("count", c * k) for c in (2, 3, 4, 5, 6) for k in (1, -1)])])
    if sign == "meeting":
        out += spread([(.45, [("shift", d) for d in (-3, -2, -1, 1, 2, 3, 24, 48, -24)]), (.35, [("slot", d * 24 + t) for d in range(5) for t in (9, 11, 14, 16)]),
                       (.20, [("after", s, d) for s in w.every_of("meeting") for d in (0, 1, 2)])])
    return out


def sides(w, sign):
    who = people_for(w, sign, True)
    out = spread([(.34, [("stock", s, k) for s in w.every_of("stock") for k in (-4, -3, -2, -1, 1, 2, 3, 5)]), (.08, [("move", s, d) for s in w.every_of("meeting") for d in (-1, 1, 2, 24)])])
    for share, step, kind in ((.18, "duty", "duty"), (.18, "item", "item"), (.12, "in", "group"), (.10, "out", "group")):
        out += [((step, s, q), share * v / len(w.every_of(kind))) for s in w.every_of(kind) for q, v in who if q.split(":")[-1] != s]
    if sign == "stock":
        out += spread([(.30, [("each", s, c) for s in w.every_of("stock") for c in (-2, -1, 1, 2)])])
    return out


def conditions(w, sign):
    """Only conditions that hold about a quarter to three quarters of the time, so that both sides turn up."""
    return spread({"stock": [(.6, [("n>", k) for k in (4, 5, 6, 7)]), (.4, [("under", k) for k in (40, 60)])], "meeting": [(.5, [("pm",)]), (.5, [("lateweek",)])]}.get(
        sign, [(.5, [("many", 1)]), (.5, [("member", s) for s in w.every_of("group")])]))


# ---- carrying a routine out ----
def who(q, w, a):
    """The person meant, or None when there is none (nobody had it before)."""
    head, _, name = q.partition(":")
    return a["p"] if head == "p" else w.now[a["x"]] if head == "holder" else w.before[a["x"]] if head == "prev" else name if head == "fix" else w.now[name]


def true(c, w, a):
    k, *v = c; p = a.get("p") if "p" in a else w.now[a["x"]] if "x" in a and w.kind[a["x"]] in ("item", "duty") else None
    if k == "many":
        return sum(w.kind[s] == "item" and w.now[s] == p for s in w.kind) > v[0]
    if k == "member":
        return p in w.now[v[0]].split(", ")
    return {"n>": lambda: a["n"] > v[0], "under": lambda: w.now[a["x"]] < v[0], "pm": lambda: w.now[a["x"]] % 24 >= 12, "lateweek": lambda: w.now[a["x"]] // 24 >= 2}[k]()


def plus(s, n, unit=""):
    return f"set {s} = {s} {'+' if n > 0 else '-'} {abs(n)}{unit}"


def line(step, w, a):
    """One step as an operation line with every person, number and time from elsewhere written out, so that the line does not tell where it came from. None = cannot be done."""
    k, *v = step; x = a.get("x")
    if k in ("shift", "move"):
        s, d = (x, v[0]) if k == "shift" else v; t = w.now[s] + d
        return plus(s, d // 24 if d % 24 == 0 else d, "d" if d % 24 == 0 else "h") if 0 <= t < 120 and 7 <= t % 24 <= 20 else None
    if k in ("count", "each", "stock"):
        s, d = (x, v[0] * a["n"]) if k == "count" else (v[0], v[1] * a["n"]) if k == "each" else v
        return plus(s, d) if w.now[s] + d >= 0 else None
    if k in ("slot", "after"):
        t = v[0] if k == "slot" else w.now[v[0]] + v[1]
        return f"set {x} = {clock(t)}" if t % 24 <= 20 and (k == "slot" or v[0] != x) else None
    p = who(v[-1] if k != "lend" else v[0], w, a)
    if p is None:
        return None
    if k in ("allitems", "allduties"):
        return f"all {k[3:]} {a['p']} -> {p}"
    if k == "lend":
        u = who(v[1], w, a)
        return f"set {x} = {p} until {u} is back" if u not in (None, p) else None
    return f"set {x} = {p}" if k == "give" else f"add {p} to {v[0]}" if k == "in" else f"remove {p} from {v[0]}" if k == "out" else f"set {v[0]} = {p}"


def target(step, a):
    return a.get("x") if step[0] in ("give", "lend", "count", "shift", "slot", "after") else step[0] if step[0] in ("allitems", "allduties") else step[1]


def parts(r):
    """(condition must hold | must not hold | None, step) for every step of a routine."""
    form, c, steps = r
    return [(None, s) for s in steps] if form in ("one", "two", "three") else [(None, steps[0]), (True, steps[1])] if form == "extra" else [(True, steps[0]), (False, steps[1])]


class View:
    """What a routine written as code may look at: the record as it is before the message."""

    def __init__(self, w):
        self._w = w; self._seen = []; self.people = list(w.people.values()); self.items, self.meetings, self.stocks, self.duties, self.groups = (list(w.every_of(k)) for k in ("item", "meeting", "stock", "duty", "group"))

    def _see(self, name): self._seen.append(name); return self._w.now[name]
    def who(self, name): return self._see(name)
    def before(self, name): self._see(name); return self._w.before[name]
    def count(self, stock): return self._see(stock)
    def day(self, meeting): return self._see(meeting) // 24
    def hour(self, meeting): return self._see(meeting) % 24
    def members(self, group): return [x for x in self._see(group).split(", ") if x != "nobody"]
    def items_of(self, person): return [s for s in self.items if self._w.now[s] == person]
    def duties_of(self, person): return [s for s in self.duties if self._w.now[s] == person]
    def time(self, day, hour): return clock(day * 24 + hour)


SAFE = dict(len=len, min=min, max=max, sorted=sorted, sum=sum, any=any, all=all, abs=abs, range=range, list=list, set=set, str=str, int=int, enumerate=enumerate, zip=zip, next=next, reversed=reversed, bool=bool)


@functools.lru_cache(maxsize=None)
def compiled(source):
    """A routine written as `def routine(r, x=None, p=None, n=None)` by somebody who never saw the building blocks. Only plain calculation is allowed."""
    tree = ast.parse(source)
    for q in ast.walk(tree):
        if isinstance(q, (ast.Import, ast.ImportFrom, ast.Global, ast.While, ast.With, ast.Try, ast.ClassDef)) or (isinstance(q, ast.Attribute) and q.attr.startswith("_")) or (isinstance(q, ast.Name) and q.id.startswith("__")):
            raise ValueError(f"not allowed in a routine: {ast.dump(q)[:80]}")
    room = {"__builtins__": SAFE}; exec(compile(tree, "routine", "exec"), room); return room["routine"]  # noqa: S102 - checked above


def looked_at(source, w, a, most=4):
    """The lines a routine written as code looked at one by one for this message, unless they are so many that it went through a whole list."""
    v = View(w)
    try:
        compiled(source)(v, **a)
    except Exception:  # noqa: BLE001
        return []
    out = list(dict.fromkeys(v._seen)); return out if len(out) <= most else []


def coded(source, w, a):
    """The operation lines of a routine written as code, or None when it cannot be carried out now or writes something that gives its reason away."""
    try:
        out = [str(x) for x in compiled(source)(View(w), **a) or []]
    except Exception:  # noqa: BLE001 - such a moment is simply not chosen
        return None
    v = copy.deepcopy(w)
    if not out or v.run("\n".join(out)):
        return None
    aim = [re.sub(r"^(?:set (.+?) =.*|(?:add|remove) (.+)|(all \w+ \w+).*)$", lambda m: m[1] or m[2] or m[3] or "", x) for x in out]
    if len(set(aim)) < len(aim):   # two steps on one line: only the last would count
        return None
    for x in out:   # persons, numbers and times from elsewhere are written out; a line may refer only to itself
        m = re.fullmatch(r"set (.+?) = (.+?)(?: [-+*/] \d+ ?[hd]?)?(?: until .+)?", x)
        if (m and bare(m[2]) in w.names and bare(m[2]) != bare(m[1])) or not re.match(r"(?:set|add|remove|all|undo|join|split|back) ", x) or any(w.kind[s] == "meeting" and v.now[s] != w.now[s] and not (0 <= v.now[s] < 168 and 6 <= v.now[s] % 24 <= 22) for s in w.kind):
            return None
    return out


def lines(r, w, a):
    """What the routine writes for this message, as a list of operation lines, or None when it cannot be done now."""
    if r[0] == "code":
        return coded(r[1], w, a)
    hold = r[1] is not None and true(r[1], w, a); todo = [s for g, s in parts(r) if g is None or g == hold]
    at = [target(s, a) for s in todo]; out = [line(s, w, a) for s in todo]
    if None in out or len(set(at)) < len(at) or any(w.partner(s) in at for s in at if s in w.kind):
        return None
    return out


def sensible(form, c, steps, sign):
    """Rules of taste, the same for drawing and for counting."""
    text = repr(steps) + repr(c); fixed = [s[1] for s in steps if s[0] in ("duty", "item", "stock", "in", "out", "move", "each")]
    return len(set(fixed)) == len(fixed) and (sign != "item_person" or "'p'" in text) and not (form == "either" and steps[0] == steps[1])


def draw(w, rng, sign, held=True):
    m, s, c = tables(w, sign); pick = lambda t: rng.choices([x for x, _ in t], [v for _, v in t])[0]  # noqa: E731
    while True:
        form = rng.choices(list(FORMS), list(FORMS.values()))[0]
        steps = (pick(m),) + {"one": lambda: (), "two": lambda: (pick(s),), "three": lambda: tuple(sorted((pick(s), pick(s)), key=repr)), "extra": lambda: (pick(s),), "either": lambda: (pick(m),)}[form]()
        r = (form, pick(c) if form in ("extra", "either") else None, steps)
        if sensible(form, r[1], steps, sign) and (held or not any(re.search(rf"'{h}[:']", repr(steps)) for h in HELD)):
            return r


def tables(w, sign):
    return listed(tuple(w.kind.items()), tuple(w.people.values()), sign)


@functools.lru_cache(4096)
def listed(kind, people, sign):
    w = State(dict(kind)); w.people = {p.lower(): p for p in people}
    return tuple([(x, v / sum(u for _, u in t)) for x, v in t] for t in (mains(w, sign), sides(w, sign), conditions(w, sign)))


def thaw(r):
    """A routine read from a JSON file."""
    if r[0] == "code":
        return tuple(r)
    return r[0], r[1] and tuple(r[1]), tuple(tuple(s) for s in r[2])


def size(w, sign):
    """How many different routines there are, form by form."""
    m, s, c = (len(t) for t in tables(w, sign))
    return dict(one=m, two=m * s, three=m * s * (s - 1) // 2, extra=m * s * c, either=m * (m - 1) * c)


# ---- what the cases seen so far decide ----
WHY = {}   # after `weigh`: for the two likeliest answers the simplest (heaviest) routine that gives each, likeliest first


def useful(w, ls):
    """The lines that change something, as a key for comparing answers."""
    out = []
    for t in ls:
        m = re.fullmatch(r"set (.+) = (.+)", t); g = re.fullmatch(r"(add|remove) (\S+) (?:to|from) (.+)", t)
        if g and (g[2] in w.now[g[3]].split(", ")) == (g[1] == "add"):
            continue
        if t.startswith("all ") and not any(w.kind[s] == {"items": "item", "duties": "duty"}[t.split()[1]] and w.now[s] == t.split()[2] for s in w.kind):
            continue
        if m and m[1] in w.kind and m[1] not in w.loan and w.show(m[1], w.now[m[1]]) == m[2]:
            continue
        out.append(t)
    return frozenset(out)


def weigh(w, sign, cases, new):
    """Every routine that explains all cases, gathered by what it would do with the new message: {answer: weight}, and how many routines.
    `cases` = [(record before, arguments, set of operation lines)], at least one; `new` = (record, arguments)."""
    m, s, c = tables(w, sign); seen = list(cases); worlds = seen + [(*new, None)]; last = len(worlds) - 1
    g = functools.cache(lambda step, i: line(step, worlds[i][0], worlds[i][1]))
    fits = lambda step, on: all(g(step, i) in worlds[i][2] for i in on)  # noqa: E731
    answers, count = collections.Counter(), 0; everywhere = range(last); top = {}

    def keep(r, weight):
        nonlocal count
        ls = lines(r, *new)
        if ls is not None:
            k = useful(new[0], ls); answers[k] += weight; count += 1; top[k] = (weight, r) if weight > top.get(k, (0,))[0] else top[k]

    def explains(r):
        for w0, a, want in seen:
            ls = lines(r, w0, a)
            if ls is None or set(ls) != want:
                return False
        return True
    M = [(x, v) for x, v in m if fits(x, everywhere)]; S = [(x, v) for x, v in s if fits(x, everywhere)]
    def consider(form, cond, steps, weight):
        if sensible(form, cond, steps, sign) and explains((form, cond, steps)):
            keep((form, cond, steps), weight)
    for x, v in M:
        consider("one", None, (x,), FORMS["one"] * v)
        for y, u in S:
            consider("two", None, (x, y), FORMS["two"] * v * u)
        for (y, u), (z, t) in itertools.combinations(S, 2):
            consider("three", None, (x, *sorted((y, z), key=repr)), FORMS["three"] * v * u * t * 2)
    for q, k in c:
        t = [true(q, x[0], x[1]) for x in worlds]; yes = [i for i in everywhere if t[i]]; no = [i for i in everywhere if not t[i]]
        lone = [len(worlds[i][2]) for i in everywhere]
        if all(lone[i] == 1 for i in no) and all(lone[i] <= 2 for i in yes):
            for x, v in M:
                if yes or t[last]:
                    for y, u in s:
                        if fits(y, yes):
                            consider("extra", q, (x, y), FORMS["extra"] * v * u * k)
                else:   # the condition has never held and does not hold now: every such routine does the same
                    if all(lone[i] == 1 for i in everywhere) and (ls := lines(("one", None, (x,)), *new)) is not None:
                        ok = [u for y, u in s if sensible("extra", q, (x, y), sign)]; z = useful(new[0], ls); answers[z] += FORMS["extra"] * v * k * sum(ok); count += len(ok); top[z] = (FORMS["one"] * v, ("one", None, (x,))) if FORMS["one"] * v > top.get(z, (0,))[0] else top[z]
        if all(n == 1 for n in lone):
            A = [(x, v) for x, v in m if fits(x, yes)]; B = [(x, v) for x, v in m if fits(x, no)]
            for (x, v), (y, u) in itertools.product(A, B):   # only one side can be open, because there is at least one case
                consider("either", q, (x, y), FORMS["either"] * v * u * k)
    WHY.clear(); WHY.update({a: top[a][1] for a, _ in answers.most_common(2)})
    return answers, count


def settled(w, sign, cases, new):
    """(decided for certain, share of the likeliest answer, that answer, routines left)."""
    if not cases:
        return False, 0.0, None, None
    answers, count = weigh(w, sign, cases, new); total = sum(answers.values())
    if not total:
        return False, 0.0, None, 0
    best, v = answers.most_common(1)[0]
    return len(answers) == 1, v / total, best, count


# ---- the words ----
FIRST = "blue green long short old north second amber silver quiet round tall narrow speckled plain copper paper odd rear outer wide striped crooked little".split()
THEN = "list shelf loop lap page board hook corner drawer ticket stamp ladder bench sheet door badge line file bell route".split()
DONE = {"closed out": "clos", "squared away": "squar", "buttoned": "button", "chalked": "chalk", "inked": "ink", "greased": "greas", "toasted": "toast", "aired": "air", "benched": "bench", "looped": "loop",
        "dusted": "dust", "hooked": "hook", "pinned": "pin", "combed": "comb", "folded": "fold", "iced": "ice", "polished off": "polish", "ironed": "iron", "salted": "salt",
        "ribboned": "ribbon", "stitched": "stitch", "whistled": "whistl", "peeled": "peel", "rinsed": "rins"}
WAYS = {"item": ("{x} went on the {k}", "{x} got the {k}", "the {k} was done for {x}"), "duty": ("{x} went on the {k}", "the {k} was done for {x}"), "meeting": ("{x} went on the {k}", "{x} got the {k}"),
        "item_person": ("{p} did the {k} with {x}", "{x} went on the {k} for {p}"), "person": ("{p} went on the {k}", "{p} did the {k}", "{p} started the {k}"), "stock": ("{n} {x} went on the {k}", "the {k} was done for {n} {x}")}


def wording(w, rng, sign, used):
    """Words for a routine, drawn without looking at the routine. `key` are the word beginnings that every message with this saying must contain."""
    taken = {x[:4] for s in list(w.kind) + list(w.people) + [w.pack["setting"], w.pack["other_team"]] for x in bare(s).split()} | used
    while True:
        if sign in ("item", "duty", "meeting", "stock") and rng.random() < .4:
            say, stem = rng.choice(sorted(DONE.items())); key, form = [stem], "{n} {x} got " + say if sign == "stock" else "{x} got " + say
        else:
            a, b = rng.choice(FIRST), rng.choice(THEN); say, key = f"{a} {b}", [a, b]; form = rng.choice(WAYS[sign]).replace("{k}", say)
        if not {k[:4] for k in key} & taken:
            used |= {k[:4] for k in key}
            return dict(words=say, key=key, form=form)


def keyed(key, text):
    """Is the saying in this message?"""
    return all(re.search(r"(?<!\w)" + re.escape(k), text.lower()) for k in key)


# ---- English for the routine: for reports, for the check of messages and for the condition in which the person explains ----
def tell_who(q, sign):
    head, _, name = q.partition(":")
    return {"p": "the person named", "holder": "whoever " + ("does it" if sign == "duty" else "has it") + " at that moment", "prev": "whoever " + ("did it" if sign == "duty" else "had it") + " just before",
            "fix": name, "doer": f"whoever does {name}", "has": f"whoever has the {name}"}[head]


def tell(step, sign):
    k, *v = step; q = tell_who(v[-1] if k != "lend" else v[0], sign) if k in ("give", "lend", "duty", "item", "in", "out", "allitems", "allduties") else ""; n = lambda d: "one" if abs(d) == 1 else str(abs(d))  # noqa: E731
    span = lambda d: f"{abs(d) // 24} day{'s' * (abs(d) > 24)}" if d % 24 == 0 else f"{abs(d)} hour{'s' * (abs(d) > 1)}"  # noqa: E731
    return {"give": lambda: f"it goes to {q}", "lend": lambda: f"it goes to {q} until {tell_who(v[1], sign)} is back", "allitems": lambda: f"all items of the person named go to {q}", "allduties": lambda: f"all duties of the person named go to {q}",
            "duty": lambda: f"{v[0]} goes to {q}", "item": lambda: f"the {v[0]} goes to {q}", "in": lambda: f"{q} joins the {v[0]}", "out": lambda: f"{q} leaves the {v[0]}",
            "stock": lambda: f"there {'is' if abs(v[1]) == 1 else 'are'} {n(v[1])} {'more' if v[1] > 0 else 'fewer'} of the {v[0]}", "count": lambda: "their number goes " + ("up" if v[0] > 0 else "down") + " by " + ("the number named" if abs(v[0]) == 1 else f"{abs(v[0])} times the number named"),
            "each": lambda: f"the {v[0]} go {'up' if v[1] > 0 else 'down'} by " + ("the number named" if abs(v[1]) == 1 else "twice the number named"),
            "shift": lambda: f"it starts {span(v[0])} {'later' if v[0] > 0 else 'earlier'}", "move": lambda: f"the {v[0]} starts {span(v[1])} {'later' if v[1] > 0 else 'earlier'}",
            "slot": lambda: f"it is on {clock(v[0])} from then on", "after": lambda: f"it is on the day of the {v[0]}, " + (f"{span(v[1])} after its start" if v[1] else "at the same time")}[k]()


def tell_if(c, sign):
    k, *v = c; p = "the person named" if "person" in sign else "whoever does it" if sign == "duty" else "whoever has it"
    return {"many": lambda: f"{p} has more than {v[0]} item{'s' * (v[0] > 1)}", "member": lambda: f"{p} is in the {v[0]}", "n>": lambda: f"the number named is more than {v[0]}",
            "under": lambda: f"there were fewer than {v[0]} of them", "pm": lambda: "it was at 12 or later", "lateweek": lambda: "it was on Wednesday or later in the week"}[k]()


def means(r, sign):
    if r[0] == "code":
        return r[2]
    form, c, steps = r; t = [tell(s, sign) for s in steps]
    return "; ".join(t) if c is None else f"{t[0]}; if {tell_if(c, sign)}, also {t[1]}" if form == "extra" else f"if {tell_if(c, sign)}, {t[0]}; otherwise {t[1]}"


# ---- what the notebook shows of a case ----
def case_lines(old, named, ops, people):
    """The record lines a reader needs to work a routine out: everything named or changed, every line where a person who is named, written or standing on a named line stands now, and all meetings when one is concerned.
    So a line that is missing did not have any of these people."""
    text = "\n".join(ops); has = lambda x: re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", text)  # noqa: E731
    lead = [s for s in old.kind if s in named or has(s)]; crowd = {p for p in old.people.values() if p in named or has(p)} | {q for s in named if s in old.kind and old.kind[s] in ("item", "duty") for q in [old.now[s]]}
    more = [s for s in old.kind if (old.kind[s] in ("item", "duty", "group") and crowd & set(str(old.now[s]).split(", "))) or (old.kind[s] == "meeting" and any(old.kind[x] == "meeting" for x in lead))]
    return [old.line(s) if s in lead else f"{s}: {old.show(s, old.now[s])}" for s in old.kind if s in lead or s in more]


def arguments(w, sign, rng):
    """What a message with this saying names: x = the thing, p = the person, n = the number."""
    a = {} if sign == "person" else {"x": rng.choice(w.every_of(sign.split("_")[0]))}
    return a | ({"n": rng.randrange(2, 11)} if sign == "stock" else {}) | ({"p": rng.choice([p for p in w.people.values() if p != w.now.get(a.get("x"))])} if "person" in sign else {})


def possible(r, w, a):
    """The routine can be carried out now and its main step changes something, as it would in real life."""
    if not lines(r, w, a):
        return False
    if r[0] == "code":
        return bool(useful(w, lines(r, w, a)))
    hold = r[1] is not None and true(r[1], w, a)
    return bool(useful(w, [line(next(s for g, s in parts(r) if g is None or g == hold), w, a)]))


def often(w, sign, r, rng, tries=200):
    """How often the routine is possible. At the start no line has a value before, so each borrows one from another line of its kind."""
    v = State(w.kind); v.people, v.now, v.loan, v.links = w.people, w.now, w.loan, w.links; v.before = {s: w.now[rng.choice(w.every_of(k))] for s, k in w.kind.items()}
    return sum(possible(r, v, arguments(v, sign, rng)) for _ in range(tries)) / tries


class House:
    """The sayings of one workplace and the plan when each comes up."""

    def __init__(self, w, steps, seed, sayings=4, times=10, held=False, given=None):
        self.rng = random.Random(seed); self.list, used = given or [], set()
        while len(self.list) < sayings:
            sign = self.rng.choices(list(SIGNS), list(SIGNS.values()))[0]
            routine = draw(w, self.rng, sign, held)
            if sum(x["sign"] == sign for x in self.list) < 2 and often(w, sign, routine, self.rng) > .15:
                self.list.append(dict(sign=sign, routine=routine, **wording(w, self.rng, sign, used)))
        n = len(self.list) * times; self.due = sorted(self.rng.sample(range(min(5, steps - n), steps), n)); self.turns = [i for i in range(len(self.list)) for _ in range(times)]; self.rng.shuffle(self.turns); self.quiet = sorted(self.rng.sample(range(steps), n // 10)); self.count = collections.Counter()

    def hush(self, w):
        """The saying in a message that changes nothing: a question, another team, last year. The rules decide these without any case."""
        i = self.rng.randrange(len(self.list)); s = self.list[i]; a = arguments(w, s["sign"], self.rng); said = self.say(w, s, a); o = w.pack["other_team"]
        plain, note = self.rng.choice(((f"Someone asks whether {said}. They do not know; it is only a question.", "Write a real question, not a statement."),
            (f"News from a different group, {o}: at their place {said}. It has nothing to do with our own.", f"Make clear this is about {o}, not us."), (f"A memory from last year: back then {said}. It is only a story about the past.", "Make clear it was last year.")))
        return "hush", (plain, f"{note} \"{s['words']}\" is an expression of these people: use it and do not explain it.", "none"), dict(hush=i, args=a, key=s["key"])

    def say(self, w, s, a):
        return s["form"].format(x=w.the(a["x"]) if "x" in a and s["sign"] != "stock" else a.get("x"), p=a.get("p"), n=a.get("n"))

    def turn(self, w, at):
        """The next saying, when one is due and can be carried out now: (kind, (plain, note, ops), further fields)."""
        if self.quiet and at >= self.quiet[0]:
            self.quiet.pop(0); return self.hush(w)
        if not self.due or at < self.due[0]:
            return None
        for i in dict.fromkeys(self.turns):
            s = self.list[i]
            for _ in range(40):
                a = arguments(w, s["sign"], self.rng)
                if not possible(s["routine"], w, a):
                    continue
                self.turns.remove(i); self.due.pop(0); self.count[i] += 1
                plain = self.say(w, s, a) + "."
                note = f"Here \"{s['words']}\" is an expression of these people for a routine of theirs. Use it, in any grammatical form. Do not explain it and do not say or hint what happens to anything."
                return "say_" + s["sign"], (plain, note, lambda v, r=s["routine"], a=a: "\n".join(lines(r, v, a) or ["impossible"])), dict(saying=i, nth=self.count[i], args=a, key=s["key"], means=means(s["routine"], s["sign"]))
        return None


def right_ops(h, e, old):
    """The right operations for the record as it stands in a memory, also when that record holds a mistake."""
    if "saying" not in e:
        return e["ops"]
    return "\n".join(lines(thaw(h["sayings"][e["saying"]]["routine"]), old, e["args"]) or ["none"])


# ---- judging: was a question needed? ----
def replay(h, asked, sure=.95):
    """For one memory: walk through its messages with the notebook it had (the sayings it asked about) and say for each saying whether the cases decided it.
    `asked` = positions of the messages the person was asked about. Gives rows (position, saying, use, cases, decided for certain, share of the likeliest answer, asked)."""
    book, rows = collections.defaultdict(list), []
    for j, e in enumerate(h["events"]):
        if "saying" not in e:
            continue
        w = State.read(e["before"], h["slots"], h["people"]); s = h["sayings"][e["saying"]]; cases = book[e["saying"]]
        certain, share, _, _ = settled(w, s["sign"], cases, (w, e["args"])); ask = j in asked if asked is not None else share < sure
        rows.append(dict(at=j, saying=e["saying"], use=e["nth"], cases=len(cases), certain=certain, share=share, asked=ask))
        if ask:
            cases.append((w, e["args"], set(e["ops"].split("\n"))))
    return rows


def faults(w, s, rng):
    """What is wrong with a saying that somebody wrote by hand (dict with words, key, form, sign, routine). Empty = usable."""
    out, r = [], thaw(s["routine"]); m, e, c = ({x for x, _ in t} for t in tables(w, s["sign"])); low = s["words"].lower()
    ok = r[0] in FORMS and len(r[2]) == dict(one=1, two=2, three=3, extra=2, either=2)[r[0]] and r[2][0] in m and all(x in (m if r[0] == "either" else e) for x in r[2][1:]) and (r[1] in c if r[0] in ("extra", "either") else r[1] is None)
    if not ok or not sensible(*r, s["sign"]):
        out.append("not a routine of the space")
    if re.search(r"\b(back|return|give|gave|hand|move|add|take|took|swap|lend|lent|join|leave|left|until|more|less|up|down|later|earlier|count|undo|again|keep|both|all|half|double|monday|tuesday|wednesday|thursday|friday)\b", low):
        out.append("the words hint at a change")
    if {k[:4] for k in s["key"]} & {x[:4] for n in list(w.kind) + list(w.people) for x in bare(n).split()}:
        out.append("the words clash with a name on the lists")
    if not keyed(s["key"], s["form"]) or ("{x}" in s["form"]) != (s["sign"] != "person") or ("{p}" in s["form"]) != ("person" in s["sign"]) or ("{n}" in s["form"]) != (s["sign"] == "stock"):
        out.append("the form does not fit")
    if ok and often(w, s["sign"], r, rng) < .15:
        out.append("hardly ever possible")
    return out


# ---- the notebook and the practice made from it ----
def case_text(old, message, named, ops, people):
    """One entry: the message, the lines of the record at that moment that matter, the right change."""
    ls = ops.split("\n") if ops != "none" else []
    return f"Message: {message}\nRecord then:\n" + "\n".join(case_lines(old, named, ls, people)) + f"\nRight change:\n{ops}"


def notebook(entries):
    return "Notebook (earlier messages with expressions of this place, and what was right):\n\n" + ("\n\n".join(entries) or "empty") + "\n\n"


def practice(h, rng, per=2, most=5, sure=.95):
    """(event, notebook text, whether the cases decide it) for every use of a saying, with other uses as cases, taken from before or after, and now and then a case of another saying."""
    uses = collections.defaultdict(list)
    for e in h["events"]:
        if "saying" in e and e.get("ok") is not False:
            uses[e["saying"]].append((State.read(e["before"], h["slots"], h["people"]), e["args"], set(e["ops"].split("\n")), e))
    entry = lambda u: case_text(u[0], u[3]["message"], u[3]["named"] + [u[1].get("p")], u[3]["ops"], h["people"])  # noqa: E731
    for i, us in uses.items():
        for u in us:
            for n in rng.choices(range(most + 1), (2, 3, 3, 3, 2, 1), k=per):
                got = rng.sample([x for x in us if x is not u], min(n, len(us) - 1)); share = settled(u[0], h["sayings"][i]["sign"], [x[:3] for x in got], u[:2])[1] if got else 0
                more = rng.sample([x for j in uses if j != i for x in uses[j]], rng.choice((0, 0, 1, 2))) if len(uses) > 1 else []; shown = got + more; rng.shuffle(shown)
                yield u[3], notebook(map(entry, shown)), share >= sure


# ---- wording for practice: a model writes ten sentences with gaps per saying, a program fills the gaps ----
GAPS = """At {setting} people have an expression of their own: "{words}". Outsiders do not know what it stands for.
Write 10 different short messages in which someone there says that this has just happened: {form}
Write THING, PERSON and NUMBER exactly like that where they stand above, each once and with no "the" in front of THING. Use the expression in every message, in any grammatical form.
Vary the form: a text message, a line in a team chat, a sentence from an email, a note in a logbook, a remark written down word for word, a rambling voice message, a dry notice, one with a typo.
It has happened; it is no request, plan or question. Never explain the expression, never say or hint what happens to anything, and mention no other person or thing by name.
Reply with a JSON list of 10 strings."""


def gaps(h, s):
    return GAPS.format(setting=h["setting"], words=s["words"], form=s["form"].format(x="THING", p="PERSON", n="NUMBER"))


def usable(s, t):
    """A sentence with gaps that can be filled."""
    want = {g for g, k in (("THING", "{x}"), ("PERSON", "{p}"), ("NUMBER", "{n}")) if k in s["form"]}
    return all(t.count(g) == (g in want) for g in ("THING", "PERSON", "NUMBER")) and keyed(s["key"], t) and "?" not in t and len(t) < 400 and not re.search(r"\b(?:which means|meaning|in other words|that is,|i\.e\.|so that)\b", t, re.I)


def fill(h, e, t, rng):
    """One message from a sentence with gaps; now and then the thing gets the shorter name people would use."""
    x = e["args"].get("x", ""); short = bare(x).split()[-1:]; words = [w for s in h["slots"] for w in bare(s).split()]
    if x and h["slots"][x] == "item" and rng.random() < .3 and words.count(short[0]) == 1:
        x = short[0]
    x = x if e["kind"] == "say_stock" or x.lower().startswith("the ") else "the " + x
    out = t.replace("THING", x).replace("PERSON", e["args"].get("p", "")).replace("NUMBER", str(e["args"].get("n", "")))
    return out[0].upper() + out[1:]


def lesson(w, s, cases, new, ops, sure=.95):
    """What a reader is taught to reply: a working line that depends only on the cases shown, then the change; or the two readings still open and `ask`."""
    if not cases:
        return "ask"
    share = settled(w, s["sign"], cases, new)[1]; why = [means(r, s["sign"]) for r in WHY.values()]
    return f"Because: {why[0]}\n{ops}" if share >= sure else f"Because: {' OR '.join(why) or 'no reading fits'}\nask"
