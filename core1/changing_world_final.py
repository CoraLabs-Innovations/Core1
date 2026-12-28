"""Twelve kinds of change that no practice message contains. SEALED: do not read this while the model is still being tuned.

They were written after all practice messages, by somebody who does not tune the model. Each function takes a `World` and follows
the contract of its `wx_` methods: something falsy when the kind does not apply, otherwise (plain sentence, note for the person
wording it, operations or a function world -> operations). When the operations are worked out for a damaged record in which the
sentence no longer has one right answer, or says that something happened which cannot have happened there, `UNCLEAR` is returned:
it is no operation, so `history` leaves that damaged copy out.

Two readers looked for faults. After that two kinds were replaced and the others were worded or limited more strictly.
"""
from __future__ import annotations

from .changing_world import DAYS, LONG, clock

UNCLEAR = "unclear"


def inside(w, g):
    return [] if w.now[g] == "nobody" else w.now[g].split(", ")


def holding(w, p, kind="item"):
    return [s for s in w.every_of(kind) if w.now[s] == p]


def lines(xs):
    return "\n".join(xs) or UNCLEAR


def awaited(w):
    return {p for p, _ in w.loan.values()}


class Trail(set):
    """Takes the place of `w.locked` and also knows the lines whose latest change only took back the change before it. What stands under
    `before` there may have been called a mistake, so no sentence should lean on it. `history` calls `discard` for each line a message changed."""

    def watch(self, w):
        self.w, self.last = w, {s: (w.now[s], w.before[s]) for s in w.kind}; self.doubtful = {s for s in w.kind if w.before[s] is not None}
        return self

    def discard(self, s):
        super().discard(s); new = self.w.now[s], self.w.before[s]
        if new != self.last[s]:
            (self.doubtful.add if new == self.last[s][::-1] else self.doubtful.discard)(s); self.last[s] = new


def doubtful(w):
    if not isinstance(w.locked, Trail):
        w.locked = Trail(w.locked).watch(w)
    return w.locked.doubtful


# ---- items ----
def handin(w):
    """Everybody in a group gives up all their items to one person outside it."""
    got = w.of("group")
    if not got:
        return None
    g, = got; busy = [m for m in inside(w, g) if holding(w, m)]; out = [p for p in w.pack["people"] if p not in inside(w, g)]
    if len(busy) < 2 or not out:
        return None
    p = w.rng.choice(out)
    return (f"Everyone in {w.the(g)} has handed all the items they had over to {p}.",
            f"Name nobody except {p} and do not name the items. Make clear that it is all the items of every single person in {w.the(g)}. Leave duties out. Who is in {w.the(g)} does not change.",
            lambda x: lines(f"all items {m} -> {p}" for m in inside(x, g) if m != p and holding(x, m)))


def gotback(w):
    """Somebody gets back every item that went straight from them to the person who has it now."""
    went = lambda x, p: [s for s in x.every_of("item") if x.before[s] == p and x.now[s] != p]  # noqa: E731
    odd = lambda x, p: p in awaited(x) or any(s in x.loan or x.partner(s) for s in went(x, p))  # noqa: E731
    unsure = doubtful(w); ps = [p for p in w.pack["people"] if len(went(w, p)) >= 2 and not odd(w, p) and not unsure & set(went(w, p))]
    if not ps:
        return None
    p = w.rng.choice(ps)
    return (f"Every item that went straight from {p} to the person who has it now has gone back to {p}.",
            f"Do not name the items and do not say who had them. Make clear that it is only the items that went directly from {p} to the person who had them until now, and all of those, whoever had them. Leave duties out.",
            lambda x: UNCLEAR if odd(x, p) else lines(f"set {s} = {p}" for s in went(x, p)))


# ---- meetings ----
def oldslot(w):
    """A meeting takes the day and time another one had before that one was last changed."""
    a, b = w.of("meeting", 2); v = w.before[b]
    if v is None or v in (w.now[a], w.now[b]) or b in doubtful(w):
        return None
    A, B = w.the(a), w.the(b)
    return (f"{A} now has the day and time that {B} had before {B} was last moved; {B} stays where it is now.",
            f"Give no day and no time. Make clear that it is the previous slot of {B}, the one it gave up, and not the slot it has now.",
            lambda x: UNCLEAR if x.before[b] in (None, x.now[a], x.now[b]) else f"set {a} = {x.show(b, x.before[b])}")


def restlater(w):
    """All meetings that come after a named one in the week start later; that one and those before it stay."""
    a, = w.of("meeting"); ms = w.every("meeting"); late = [s for s in ms if w.now[s] > w.now[a]]
    fits = [d for d in (1, 2, 24) if all(w.now[s] + d < 120 and (d == 24 or w.now[s] % 24 + d <= 18) for s in late)]
    if not late or not fits or any(s != a and w.now[s] == w.now[a] for s in ms):
        return None
    d = w.rng.choice(fits); by = {1: "1 hour", 2: "2 hours", 24: "1 day"}[d]; A = w.the(a)

    def ops(x):
        after = [s for s in x.every_of("meeting") if x.now[s] > x.now[a]]
        if any(s != a and x.now[s] == x.now[a] for s in x.every_of("meeting")) or (d < 24 and any(x.now[s] % 24 + d > 23 for s in after)):
            return UNCLEAR
        return lines(f"set {s} = {s} + {'1d' if d == 24 else f'{d}h'}" for s in after)
    return (f"Every meeting that comes after {A} in the week now starts {by} later than it did until now; {A} itself and everything before it stay as they are.",
            f"Name no meeting except {A} and give no day or time. Make clear that it is every meeting after {A}, that {A} itself does not move, and that each of the others starts {by} later than it did before; it must not sound like {by} after {A}. Speak of when things start, not when they end.", ops)


def inarow(w):
    """The meetings of one day follow each other in steps of one hour, counted from the first."""
    ms = w.every("meeting"); days = [d for d in range(5) if sum(w.now[s] // 24 == d for s in ms) >= 3]
    if not days:
        return None
    d = w.rng.choice(days); day = LONG[DAYS[d]]

    def ops(x):
        ss = sorted((s for s in x.every_of("meeting") if x.now[s] // 24 == d), key=x.now.get); ts = [x.now[s] for s in ss]; new = [ts[0] + i for i in range(len(ts))] if ts else []
        if len(ss) < 2 or len(set(ts)) < len(ts) or new[-1] > d * 24 + 18:
            return UNCLEAR
        return lines(f"set {s} = {clock(b)}" for s, a, b in zip(ss, ts, new) if a != b)
    return ops(w) != UNCLEAR and (
        f"On {day} every meeting now starts exactly one hour after the start of the one before it, in the same order as until now; the first meeting of that day keeps its time.",
        f"Name no meeting and give no time of day; the only day you name is {day}. Make clear that the first meeting of that day does not move, that the order stays the same, and that it is one hour from each start to the next start. Speak of when things start, not when they end.", ops)


# ---- stocks ----
def witheach(w):
    """Some of one stock go, and each of them takes a fixed number of another stock along."""
    n, k = w.rng.randrange(2, 7), w.rng.randrange(2, 5); many = w.of("stock", ok=lambda s: w.now[s] > n * k); some = many and w.of("stock", ok=lambda s: s != many[0] and w.now[s] > n)
    if not some:
        return None
    (a,), (b,) = some, many
    return (f"{n} of the {a} are gone, and with each one of them went {k} of the {b}.",
            f"Give both numbers, {n} and {k}. Make clear that it is {k} {b} for each single one of the {n}, not {k} in all. Do not work out the product and give no totals.",
            f"set {a} = {a} - {n}\nset {b} = {b} - {n * k}")


def fullsets(w):
    """A stock leaves in full sets of a given size; only the remainder stays."""
    s, = w.of("stock"); fits = [n for n in range(3, 13) if w.now[s] >= 2 * n and w.now[s] % n]
    if not fits:
        return None
    n = w.rng.choice(fits)
    return (f"The {s} have been sent off in full sets of {n}, as many sets as could be made; only the few left over, not enough for another {n}, are still here.",
            f"Give the number {n}. Do not say how many sets there were or how many are left. Make clear that everything that made up a full set of {n} is gone.",
            lambda x: f"set {s} = {x.now[s] % n}" if x.now[s] >= n and x.now[s] % n else UNCLEAR)


def apiece(w):
    """Every person in a group takes the same number out of a stock."""
    got = w.of("group")
    if not got:
        return None
    g, = got; k = w.rng.randrange(1, 6); enough = w.of("stock", ok=lambda s: w.now[s] > k * len(inside(w, g)))
    if len(inside(w, g)) < 2 or not enough:
        return None
    s, = enough
    return (f"Each person in {w.the(g)} has taken {k} of the {s} away, so there are fewer {s} now.",
            f"Make clear that it is {k} for every single person in {w.the(g)}, not {k} in all, and that they came out of our {s}. Do not say how many people that is, name nobody, and give no total.",
            lambda x: f"set {s} = {s} - {k * len(inside(x, g))}" if inside(x, g) else UNCLEAR)


# ---- duties ----
def groupaway(w):
    """Everybody in a group goes away; one person covers all their duties, each until the one who had it is back."""
    got = w.of("group")
    if not got:
        return None
    g, = got

    def theirs(x):
        """(duty, who has it) for the whole group; nothing when it could be asked whose duty one of them is."""
        due = {t for s, (_, t) in x.loan.items() if x.kind[s] == "duty"}; own = [(d, m) for m in inside(x, g) for d in holding(x, m, "duty")]
        return [] if set(inside(x, g)) & (awaited(x) | due) or any(d in x.loan for d, _ in own) else own
    out = [p for p in w.pack["people"] if p not in inside(w, g) and p not in awaited(w)]
    if len({m for _, m in theirs(w)}) < 2 or not out:
        return None
    q = w.rng.choice(out)
    return (f"Everyone in {w.the(g)} is away from now on, and {q} covers all their duties, but each duty only until the person who had it is back; then that person does it again.",
            f"Name nobody except {q} and do not list the duties. Make clear that everyone in {w.the(g)} is away, that it is all their duties, and that each duty goes back as soon as the one person who had it is back, not when all of them are. Leave items out.",
            lambda x: UNCLEAR if q in inside(x, g) else lines(f"set {d} = {q} until {m} is back" for d, m in theirs(x)))


def mostloaded(w):
    """A duty goes to the person who has the largest number of items."""
    def top(x):
        n = {p: len(holding(x, p)) for p in x.people.values()}; best = [p for p in n if n[p] == max(n.values())]
        return best[0] if len(best) == 1 else None
    d, = w.of("duty"); p = top(w)
    if not p or p == w.now[d]:
        return None
    return (f"Whoever has the largest number of items at this moment, counting items only, is now the one doing {d}, for good.",
            "Do not name the person and name no item. Make clear that things are counted: it is the person who has the most items right now, not the one with the most duties or the most work. The items stay where they are.",
            lambda x: f"set {d} = {top(x)}" if top(x) not in (None, x.now[d]) else UNCLEAR)


# ---- groups ----
def notboth(w):
    """Those who are in two groups at once stay in one of them and leave the other."""
    got = w.of("group", 2)
    if not got or not set(inside(w, got[0])) & set(inside(w, got[1])):
        return None
    a, b = got; A, B = w.the(a), w.the(b)
    return (f"Everyone who was in both {A} and {B} has left {B} and stays in {A}.",
            f"Name nobody. Make clear that they leave {B} and stay in {A}, and that people who were in only one of the two stay where they are. Do not say that being in both is forbidden from now on.",
            lambda x: lines(f"remove {p} from {b}" for p in inside(x, b) if p in inside(x, a)))


def samegroups(w):
    """One person's groups become exactly those of another person."""
    gs = w.every("group"); of = lambda x, p: {g for g in gs if p in inside(x, g)}  # noqa: E731
    qs = [q for q in w.pack["people"] if of(w, q)]
    if not qs:
        return None
    q = w.rng.choice(qs); ps = [p for n in (2, 1) for p in w.pack["people"] if len(of(w, p) ^ of(w, q)) >= n]; ps = [p for p in ps if ps.count(p) > 1] or ps
    if not ps:
        return None
    p = w.rng.choice(ps)
    return (f"{p} is now in exactly the same groups as {q} and in no other group; nothing changes for {q}.",
            f"Name no group. Make clear that {p} is the one whose groups change, that {p} is now in every group {q} is in, and that {p} has left any group {q} is not in.",
            lambda x: UNCLEAR if not of(x, q) else lines(f"add {p} to {g}" if g in of(x, q) else f"remove {p} from {g}" for g in gs if (g in of(x, q)) != (g in of(x, p))))


KINDS = {f.__name__: f for f in (handin, gotback, oldslot, restlater, inarow, witheach, fullsets, apiece, groupaway, mostloaded, notboth, samegroups)}
FINAL = dict(handin=5, gotback=5, oldslot=1, restlater=2, inarow=5, witheach=1, fullsets=2, apiece=3, groupaway=10, mostloaded=1, notboth=4, samegroups=1)  # those that rarely apply are tried more often
HINTS = {}
