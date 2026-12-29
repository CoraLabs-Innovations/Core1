"""What could explain these answers? A memory of rules by calculation (experiment 031).

In experiment 030 Core 1 proposed rules and a program threw away those that did not give every remembered answer. Most silent mistakes came from sayings where one surviving rule was nearly
unanimous although another, equally simple one gave the same answers: "it goes to Oskar" and "it goes to whoever has the ticket punch" are the same until the punch changes hands.
This module weighs all simple rules at once. A rule is a set of changed lines; every changed line has a value that comes from somewhere: written out, from the message, or from another line of the
record. A rule may also have one condition, with other lines on each side. The remembered answers rule most of them out; what the rest would do now gives a chance for each possible change, and a
chance that something was never shown. The memory asks unless one change is likely enough. Nothing here was practised: the weights below are plain guesses about how common a kind of expression is."""
from __future__ import annotations

import collections
import functools
import math
import re

from .changing_world import DAYS, bare

PEOPLE = {"fix": .28, "p": .30, "holder": .15, "prev": .12, "who": .35, "before": .02, "odd": .05, "else": .08}
CONDITION = .3     # share of rules with a condition; the families of `facts` share it
SHARED = .5       # with a condition: chance that a line which is there on both sides has the same source on both


def parse(line, w):
    """((what is changed), its new values) for one line of an answer. Numbers and times are compared by the value they end at."""
    if m := re.fullmatch(r"set (.+?) = (.+?) until (.+) is back", line):
        return ("lend", bare(m[1])), (m[2], m[3])
    if m := re.fullmatch(r"(add|remove) (.+) (?:to|from) (.+)", line):
        return (m[1], bare(m[3])), (m[2],)
    if m := re.fullmatch(r"all (items|duties) (.+) -> (.+)", line):
        return ("all " + m[1], ""), (m[2], m[3])
    m = re.fullmatch(r"set (.+?) = (.+)", line); s = m and slot(w, m[1])
    if not s:
        return None
    if w.kind[s] in ("item", "duty"):
        return ("give", s), (m[2],)
    if q := re.fullmatch(r"(.+) ([+-]) (\d+) ?([hd]?)", m[2]):
        return (("at", s), (w.now[s] + int(q[3]) * (24 if q[4] == "d" else 1) * (1 if q[2] == "+" else -1),)) if slot(w, q[1]) == s else None
    if q := re.fullmatch(r"(\w{3}) (\d+):00", m[2]):
        return ("at", s), (DAYS.index(q[1]) * 24 + int(q[2]),)
    return (("at", s), (int(m[2]),)) if m[2].isdigit() else None


@functools.lru_cache(100000)
def low(name):
    return bare(name)


def slot(w, name):
    return next((s for s in w.kind if low(s) == low(name)), None)


class Now:
    """One record and the things a message names: every value a rule could take from it, and every property a rule could depend on."""

    def __init__(self, w, args):
        self.w, self.args = w, args; self.x = x = args.get("x"); p, self.n = args.get("p"), args.get("n"); n = self.n; things = [s for s in w.kind if w.kind[s] in ("item", "duty")]; order = list(w.people.values())
        holder = w.now[x] if x is not None and w.kind[x] in ("item", "duty") else None; prev = w.before[x] if holder else None
        held, done = ({q: sum(w.kind[s] == k and w.now[s] == q for s in things) for q in order} for k in ("item", "duty")); groups = {s: [q for q in w.now[s].split(", ") if q != "nobody"] for s in w.every_of("group")}
        who = {("who", s): w.now[s] for s in things}; self.holder = holder
        def top(c, sign): v = sorted(order, key=lambda q: sign * c.get(q, 0)); return v[0] if len(v) > 1 and c.get(v[0], 0) != c.get(v[1], 0) else None  # noqa: E704
        both = {q: held[q] + done[q] for q in order}; odd = {("odd", k, s): top(c, g) for k, c in (("items", held), ("duties", done), ("both", both)) for s, g in (("most", -1), ("fewest", 1))}
        odd |= {("odd", "last", g): v[-1] if v else None for g, v in groups.items()} | {("odd", "first", g): v[0] if v else None for g, v in groups.items()}
        self.people = {("p",): p, ("holder",): holder, ("prev",): prev} | who | {("before", s): w.before[s] for s in things if s != x} | odd
        taken = {holder} - {None} or {p} - {None}; self.people |= {("else", a, b): (b if b in order else w.now[b]) if v in taken else v for (_, a), v in who.items() if a != x for b in [*things, *order] if b != a and b != x}
        counts = {("items", i): c for i, c in (("p", held.get(p)), ("holder", held.get(holder))) if c is not None} | {("duties", i): c for i, c in (("p", done.get(p)), ("holder", done.get(holder))) if c is not None} | {("size", g): len(v) for g, v in groups.items()}
        # steps from the old value: written out, a multiple of the number named, or of something that is counted
        self.steps = ({("n", k): k * n for k in (1, 2, 3, 4, 5, 6)} | {("n+", k): n + k for k in (-2, -1, 1, 2, 3)} | {("n x size", g): n * len(v) for g, v in groups.items()} if n else {}) | {("each", k, *c): k * v for c, v in counts.items() for k in (1, 2, 3)}
        f = {}
        for tag, q in (("p", p), ("holder", holder)):
            if q is not None:
                f |= {("items", k, tag): held.get(q, 0) > k for k in (0, 1, 2)} | {("duties", k, tag): done.get(q, 0) > k for k in (0, 1)} | {("member", g, tag): q in v for g, v in groups.items()}
        if p is not None and holder:
            f |= {("same", "own"): p == holder, ("same", "back"): p == prev}
        if n:
            f |= {("n", k): n > k for k in range(1, 10)}
        if x is not None and w.kind[x] == "stock":
            f |= {("stock", k): w.now[x] < k for k in (10, 20, 30, 40, 50, 60, 80, 100)} | {("left", k): w.now[x] - (n or 0) < k for k in (10, 20, 30, 40, 50)}
        if x is not None and w.kind[x] == "meeting":
            f |= {("noon", h): w.now[x] % 24 >= h for h in (11, 12, 13, 14)} | {("day", d): w.now[x] // 24 >= d for d in (1, 2, 3, 4)}
        self.facts = f

    def shape(self):
        return Doubt.shape(self.w, self.args)


CHANGE = {"n": .45, "n+": .10, "n x size": .03, "each": .06}


def spread(keys, weights):
    size = collections.Counter(k[0] for k in keys); return {k: weights[k[0]] / size[k[0]] for k in keys}


def persons(seq, nows, now):
    out = collections.Counter(); first = seq[0]
    if all(s == first for s in seq):
        out[first] += PEOPLE["fix"] / max(1, len(now.w.people))
    for e, v in spread(now.people, PEOPLE).items():
        if all(c.people.get(e) == s for c, s in zip(nows, seq)):
            out[now.people[e]] += v
    return out


def amounts(seq, nows, now, target):
    """New values of a stock."""
    out = collections.Counter(); old = [c.w.now[target] for c in nows]; here = now.w.now[target]; gaps = {s - o for s, o in zip(seq, old)}
    if len(gaps) == 1:
        g = min(gaps); out[here + g] += .5 * (.12 if abs(g) <= 5 else .02)
    for e, v in spread(now.steps, CHANGE).items():
        for sign in (-1, 1):
            if all(e in c.steps and o + sign * c.steps[e] == s for c, s, o in zip(nows, seq, old)):
                out[here + sign * now.steps[e]] += v / 2
            for low_, high in ((0, None), (10, None)):   # stops at a floor
                if any(e in c.steps and o + sign * c.steps[e] < low_ for c, o in zip(nows, old)) and all(e in c.steps and max(low_, o + sign * c.steps[e]) == s for c, s, o in zip(nows, seq, old)):
                    out[max(low_, here + sign * now.steps[e])] += v / 10
    if len(set(seq)) == 1:
        out[seq[0]] += .01
    if now.n and all(c.n for c in nows):
        rest = {s - o + c.n for c, s, o in zip(nows, seq, old)}, {s - o - c.n for c, s, o in zip(nows, seq, old)}
        for r, sign in zip(rest, (-1, 1)):
            if len(rest[0 if sign < 0 else 1]) == 1 and min(r) != 0 and abs(min(r)) > 3:
                out[here + sign * now.n + min(r)] += .002
        if all(s == c.n for c, s in zip(nows, seq)):
            out[now.n] += .06
    for f in (lambda v: v // 2, lambda v: (v + 1) // 2, lambda v: 2 * v):
        if all(f(o) == s for o, s in zip(old, seq)):
            out[f(here)] += .02
    for m in now.w.every_of("stock"):   # another stock takes part
        if m != target:
            for f in (lambda c, a, b: b, lambda c, a, b: a + b, lambda c, a, b: a + (c.n or 0) if a <= b else a - (c.n or 0)):
                if all(f(c, o, c.w.now[m]) == s for c, s, o in zip(nows, seq, old)):
                    out[f(now, here, now.w.now[m])] += .004
    return out


def times(seq, nows, now, target):
    """New times of a meeting: a day from somewhere and an hour from somewhere."""
    out = collections.Counter(); bases = [m for m in now.w.every_of("meeting")]; x = now.x if now.x is not None and now.w.kind[now.x] == "meeting" else target
    def base(c, m): return c.w.now[c.x if m == "x" else m]  # noqa: E704
    own = "x" if x == now.x else target; others = [m for m in bases if m != x]
    days, hours = [(None, 0, .30 / 5)], [(None, 0, .35 / 10)]
    for m, share in [(own, .45)] + [(m, .22 / max(1, len(others))) for m in others]:
        days += [(m, j, share * z) for j, z in ((0, .6), (1, .2), (-1, .1), (2, .05), (-2, .05))]; hours += [(m, i, share * z) for i, z in ((0, .5), (1, .1), (2, .1), (-1, .1), (-2, .08), (3, .04), (-3, .04), (4, .01), (5, .01), (-4, .01), (-5, .01))]
    good_d = []
    for m, j, v in days:
        z = {s // 24 - (base(c, m) // 24 if m else 0) for c, s in zip(nows, seq)}
        if len(z) == 1 and (m is None or min(z) == j):
            good_d.append((m, (base(now, m) // 24 if m else 0) + min(z), v))
    good_h = []
    for m, i, v in hours:
        z = {s % 24 - (base(c, m) % 24 if m else 0) for c, s in zip(nows, seq)}
        if len(z) == 1 and (m is None or min(z) == i):
            good_h.append((m, (base(now, m) % 24 if m else 0) + min(z), v))
    for m, d, v in good_d:
        for q, h, u in good_h:
            out[d * 24 + h] += v * u * (4 if m == q else 1)   # both from one place is the usual thing
    return out


def values(op, target, seq, nows, now):
    """[Counter of values now] with their weights, one for each value of this line."""
    if op == "at":
        t = now.x if target == "x" else target; kind = now.w.kind.get(t)
        if kind == "stock":
            if target == "x" and any(c.x != now.x for c in nows):   # the named stock differs from case to case
                return [amounts_named([s[0] for s in seq], nows, now)]
            return [amounts([s[0] for s in seq], nows, now, t)]
        return [times([s[0] for s in seq], nows, now, t)]
    return [persons([s[i] for s in seq], nows, now) for i in range(len(seq[0]))]


def amounts_named(seq, nows, now):
    """As `amounts` for the stock that was named, which may be another one in every case."""
    out = collections.Counter(); old = [c.w.now[c.x] for c in nows]; here = now.w.now[now.x]
    class Same:  # noqa: E306 - the same record with the named stock under one name
        def __init__(self, c): self.w, self.steps, self.n = self, c.steps, c.n; self.now = {"x": c.w.now[c.x]} | {m: c.w.now[m] for m in c.w.every_of("stock")}
        def every_of(self, _): return [m for m in self.now if m != "x"]
    del out, old, here; return amounts(seq, [Same(c) for c in nows], Same(now), "x")


class Doubt:
    """The answers for one expression and what they leave open."""

    def __init__(self):
        self.nows, self.lines = [], []

    def add(self, w, args, ops):
        try:
            now, lines = Now(w, args), self.read(w, args, ops)
        except (KeyError, TypeError, AttributeError, ValueError):   # Core 1 misread what the message names
            now, lines = None, None
        if now is not None:
            self.nows.append(now); self.lines.append(lines)

    @staticmethod
    def shape(w, args):
        """What kind of thing is named, and whether a person and a number are. An answer explains a message only if both name the same kinds; otherwise one of them was misread."""
        x = args.get("x"); return w.kind.get(x) if x is not None else None, args.get("p") is not None, args.get("n") is not None

    @staticmethod
    def read(w, args, ops):
        out = {}
        for z in sorted(ops):
            q = parse(z, w)
            if q is None:
                return None
            (op, t), v = q; k = op, "x" if args.get("x") is not None and t and low(t) == low(args["x"]) else t
            if k in out:
                return None
            out[k] = v
        return macro(out, w, args)

    def side(self, at, now):
        """(evidence, {line: distributions of its values now}) for the cases `at`, taken as one side of a rule: they must all change the same lines."""
        keys = set(self.lines[at[0]])
        if any(set(self.lines[i]) != keys for i in at):
            return None
        out = {}
        for k in keys:
            out[k] = self.line(k, at, now)
            if out[k] is None:
                return None
        return out

    def line(self, k, at, now):
        key = k, tuple(at)
        if key not in self.memo:
            got = values(*k, [self.lines[i][k] for i in at], [self.nows[i] for i in at], now); self.memo[key] = got if all(got) else None
        return self.memo[key]

    def chances(self, w, args):
        """{change now: chance}; the change is a sorted tuple of (line, values), None = something the answers never showed."""
        fit = [i for i, z in enumerate(self.nows) if z.shape() == self.shape(w, args)]
        if 2 * len(fit) <= len(self.nows) or any(self.lines[i] is None for i in fit):
            return {}
        if len(fit) < len(self.nows):   # a misread answer is left out
            d = Doubt(); d.nows, d.lines = [self.nows[i] for i in fit], [self.lines[i] for i in fit]; return d.chances(w, args)
        now = Now(w, args); self.memo = {}; every = list(range(len(self.nows))); total = collections.Counter(); mass = lambda ds: math.prod(sum(d.values()) for d in ds)  # noqa: E731
        fam = collections.Counter(k[0] for k in now.facts); groups = collections.defaultdict(float); plain = self.side(every, now)
        if plain is not None:
            self.put(total, 1 - CONDITION, {k: (mass(v), v) for k, v in plain.items()})
        for c, here in now.facts.items():
            told = [z.facts.get(c) for z in self.nows]
            if None not in told:
                groups[tuple(told), here] += CONDITION / len(fam) / fam[c[0]]
        for (told, here), weight in groups.items():
            mine, rest = [i for i in every if told[i] == here], [i for i in every if told[i] != here]; a = self.side(mine, now) if mine else None; b = self.side(rest, now) if rest else None
            if mine and a is None or rest and b is None:
                continue
            if not mine:   # this side of the condition was never shown
                total[None] += weight * math.prod(mass(v) for v in b.values()); continue
            if not rest:
                self.put(total, weight, {k: (mass(v), v) for k, v in a.items()}); continue
            parts = {}
            for k, v in a.items():
                if k in b:
                    one = self.line(k, every, now); s = SHARED * mass(one) if one else 0.0; t = (1 - SHARED) * mass(v) * mass(b[k]); mix = [collections.Counter() for _ in v]
                    for i in range(len(v)):   # the distribution of each value: from the shared source or from this side's own
                        for ds, z in ((one, s), (v, t)):
                            if z:
                                for q, u in ds[i].items():
                                    mix[i][q] += z * u / sum(ds[i].values())
                    parts[k] = s + t, mix
                else:
                    parts[k] = mass(v), v
            self.put(total, weight * math.prod(mass(v) for k, v in b.items() if k not in a), parts)
        s = sum(total.values()); return {k: v / s for k, v in total.items()} if s else {}

    @staticmethod
    def put(total, weight, parts):
        """All combinations of the likeliest values of each line."""
        weight *= math.prod(m for m, _ in parts.values()); rows = [((), weight)]
        for k in sorted(parts):
            for i, d in enumerate(parts[k][1]):
                s = sum(d.values()); rows = [(r + ((k, i, v),), z * u / s) for r, z in rows for v, u in d.most_common(6)]; rows = sorted(rows, key=lambda q: -q[1])[:40]
        for r, z in rows:
            total[r] += z

    def best(self, w, args):
        """The likeliest change as operation lines, and its chance."""
        got = self.chances(w, args); known = {k: v for k, v in got.items() if k is not None}
        if not known:
            return None, 0.0
        k = max(known, key=known.get); return written(k, args), known[k]


def macro(out, w, args):
    """Several things of one person that go the same way are one line: `all items of ...`."""
    for kind, word in (("item", "all items"), ("duty", "all duties")):
        ts = [k for k in out if k[0] == "give" and k[1] != "x" and w.kind[k[1]] == kind]
        if len(ts) >= 2 and len({out[k] for k in ts}) == 1 and len({w.now[t] for _, t in ts}) == 1 and (word, "") not in out:
            q = w.now[ts[0][1]]
            if {t for _, t in ts} | ({args["x"]} if args.get("x") is not None else set()) >= {s for s in w.every_of(kind) if w.now[s] == q}:
                v = out[ts[0]][0]; out = {k: z for k, z in out.items() if k not in ts}; out[word, ""] = (q, v)
    return out


def written(change, args):
    """Operation lines for a change of `chances`."""
    lines = collections.defaultdict(dict)
    for k, i, v in change:
        lines[k][i] = v
    out = []
    for (op, t), v in lines.items():
        s = args["x"] if t == "x" else t
        if None in v.values():
            return None
        out.append(f"set {s} = {v[0]} until {v[1]} is back" if op == "lend" else f"set {s} = {v[0]}" if op == "give" else f"add {v[0]} to {s}" if op == "add" else f"remove {v[0]} from {s}" if op == "remove" else f"{op} {v[0]} -> {v[1]}" if op.startswith("all") else (s, v[0]))
    return out


def lines_for(w, change):
    """Times are written as the record writes them."""
    if change is None:
        return None
    out = []
    for z in change:
        if isinstance(z, tuple):
            s, v = z
            if v < 0 or w.kind[s] == "meeting" and not (v < 168):
                return None
            z = f"set {s} = {DAYS[v // 24]} {v % 24:02d}:00" if w.kind[s] == "meeting" else f"set {s} = {v}"
        out.append(z)
    return out
