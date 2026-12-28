"""Small invented worlds whose facts keep changing, with the true state worked out by program.

A world has items (who holds them), meetings (when), stocks (how many) and duties (who does them).
An event changes one or more facts, or only sounds as if it does. `plain` says exactly what an event
means; a language model later rewrites it as an everyday message. Nothing here calls a model.
"""
from __future__ import annotations

import copy
import random
import re

DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
LONG = dict(zip(DAYS, ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")))
KINDS = ("item", "meeting", "stock", "duty")

RULES = """How the record works
- Items: who holds each one. Meetings: day and start time this week. Stocks: how many there are. Duties: who does each one.
- Each line shows the value now and the value just before the latest change.
- Loan or cover: when an item or duty goes to someone only until something happens, note the condition and who gets it afterwards. When the condition is reported as met, every loan or cover waiting for it goes back. Any other change to that item or duty ends the loan or cover.
- Undo: when a message says the latest change to something was a mistake, it goes back to the value before that change, and any loan or cover on it ends.
- Kept together: when two items are said to be kept together, the second one named joins the holder of the first, and from then on whatever happens to one happens to both, until someone says they are separate again.
- "Everything someone holds" means all items they hold now, including items on loan to them, but not duties. "All of someone's duties" means duties only. Loans and covers on those end.
- Swaps, copies, and "two hours later" use the values at the moment of the message.
- Plans that are not decided, questions, guesses, stories about the past, and news about another team change nothing."""


def clock(t):
    return f"{DAYS[t // 24]} {t % 24:02d}:00"


def say_time(t):
    if not isinstance(t, int):
        return str(t)
    h = t % 24
    return f"{LONG[DAYS[t // 24]]} at {(h - 1) % 12 + 1} {'am' if h < 12 else 'pm'}"


def show(kind, v):
    return clock(v) if kind == "meeting" else str(v)


class World:
    """pack: {"setting", "people", "items", "meetings", "stocks", "duties", "other_team"}"""

    def __init__(self, pack, rng):
        self.pack, self.rng, self.links = pack, rng, []
        self.kind = {**{x: "item" for x in pack["items"]}, **{x: "meeting" for x in pack["meetings"]},
                     **{x: "stock" for x in pack["stocks"]}, **{x: "duty" for x in pack["duties"]}}
        self.now = {s: self.fresh(k) for s, k in self.kind.items()}
        self.before = {s: None for s in self.kind}
        self.loan = {}  # slot -> (condition, value afterwards)

    def fresh(self, kind, avoid=None):
        r = self.rng
        while True:
            v = (r.choice(self.pack["people"]) if kind in ("item", "duty") else
                 r.randrange(5) * 24 + r.randrange(8, 18) if kind == "meeting" else r.randrange(5, 90))
            if v != avoid:
                return v

    def partner(self, s):
        return next((b if a == s else a for a, b in self.links if s in (a, b)), None)

    def put(self, s, v, loan=None):
        """Set a slot, and its companion if two items are kept together."""
        for x in [s] + ([self.partner(s)] if self.partner(s) else []):
            self.before[x], self.now[x] = self.now[x], v
            self.loan.pop(x, None)
            if loan:
                self.loan[x] = loan

    def lines(self):
        out = {}
        for s, k in self.kind.items():
            t = f"{s}: {show(k, self.now[s])} | before: {'-' if self.before[s] is None else show(k, self.before[s])}"
            if s in self.loan:
                t += f" | until {self.loan[s][0]}, then {self.loan[s][1]}"
            out[s] = t
        return out

    def link_lines(self):
        return [f"kept together: {a} + {b}" for a, b in self.links]

    def record(self):
        return "\n".join(list(self.lines().values()) + self.link_lines())

    def answers(self):
        return {s: show(k, self.now[s]) for s, k in self.kind.items()}

    def snapshot(self):
        return copy.deepcopy((self.now, self.before, self.loan, self.links))

    # ---- events: each returns (plain meaning, note for the writer) or None if it does not fit now ----
    def of(self, kind, n=1, ok=lambda s: True):
        xs = [s for s, k in self.kind.items() if k == kind and ok(s)]
        return self.rng.sample(xs, n) if len(xs) >= n else None

    def other(self, *avoid):
        return self.rng.choice([p for p in self.pack["people"] if p not in avoid])

    def ev_give(self):
        s, = self.of("item"); p = self.other(self.now[s]); self.put(s, p)
        return f"The {s} is now with {p}.", ""

    def ev_assign(self):
        s, = self.of("duty"); p = self.other(self.now[s]); self.put(s, p)
        return f"{p} is now the one doing {s}.", ""

    def ev_loan(self):
        kind = self.rng.choice(("item", "duty"))
        got = self.of(kind, ok=lambda s: s not in self.loan)
        if not got:
            return None
        s, = got; old = self.now[s]; p = self.other(old)
        away = self.other(p) if old == p or self.rng.random() < .4 else old
        cond = f"{away} is back"
        self.put(s, p, (cond, old))
        what = f"has the {s}" if kind == "item" else f"covers {s}"
        return (f"{p} {what} only until {cond}; after that it goes back to whoever had it before this message.",
                "Do not name who had it before unless that is the person who is away.")

    def ev_back(self):
        conds = sorted({c for c, _ in self.loan.values()})
        if not conds:
            return None
        c = self.rng.choice(conds)
        for s in [s for s, (x, _) in self.loan.items() if x == c]:
            if s in self.loan:
                v = self.loan[s][1]
                self.before[s], self.now[s] = self.now[s], v
                del self.loan[s]
        return f"{c[:-8]} is back now.", "Say only that this person has returned. Do not mention any item, duty or loan."

    def ev_swap(self):
        kind = self.rng.choice(KINDS)
        got = self.of(kind, 2)
        if not got:
            return None
        a, b = got
        if self.now[a] == self.now[b] or self.partner(a) == b or kind == "stock":
            return None
        va, vb = self.now[a], self.now[b]
        self.put(a, vb); self.put(b, va)
        w = {"item": f"The {a} and the {b} have changed hands with each other: whoever had one now has the other.",
             "meeting": f"The {a} and the {b} have swapped times with each other.",
             "duty": f"The people doing {a} and {b} have swapped those two duties."}[kind]
        return w, "Do not say who holds what now, and do not give the times."

    def ev_everything(self):
        kind = self.rng.choice(("item", "item", "duty"))
        held = [s for s, k in self.kind.items() if k == kind and self.now[s] is not None]
        ps = sorted({self.now[s] for s in held if sum(self.now[t] == self.now[s] for t in held) >= 2})
        if not ps:
            return None
        p = self.rng.choice(ps); q = self.other(p)
        done = set()
        for s in [s for s in held if self.now[s] == p]:
            if s not in done:
                done |= {s, self.partner(s)}
                self.put(s, q)
        return (f"{p} has handed everything they hold over to {q}." if kind == "item" else
                f"{q} has taken over all of {p}'s duties."), \
            "Do not list the things. " + ("Make clear it is all the items, not the duties." if kind == "item" else
                                         "Make clear it is all the duties, not the items.")

    def ev_undo(self):
        got = self.of(self.rng.choice(KINDS), ok=lambda s: self.before[s] is not None and self.before[s] != self.now[s]
                      and (not self.partner(s) or self.before[self.partner(s)] == self.before[s]))
        if not got:
            return None
        s, = got; self.put(s, self.before[s])
        return f"The latest change to the {s} was a mistake; it goes back to what it was just before that change.", \
            "Do not say what the value was or is."

    def ev_together(self):
        got = self.of("item", 2, ok=lambda s: not self.partner(s) and s not in self.loan)
        if not got or len(self.links) >= 2:
            return None
        a, b = got
        if self.now[a] != self.now[b]:
            self.before[b], self.now[b] = self.now[b], self.now[a]
        self.links.append((a, b))
        return (f"From now on the {b} is kept together with the {a}: it joins the {a} now, and whoever gets one gets the other.",
                "Do not say who has them.")

    def ev_apart(self):
        if not self.links:
            return None
        a, b = self.links.pop(self.rng.randrange(len(self.links)))
        return f"The {a} and the {b} are no longer kept together; they are separate things again.", "Nobody's hands change now."

    def ev_time(self):
        s, = self.of("meeting"); v = self.fresh("meeting", self.now[s]); self.put(s, v)
        return f"The {s} is now on {say_time(v)}.", ""

    def ev_shift(self):
        s, = self.of("meeting"); t = self.now[s]
        d = self.rng.choice((-48, -24, 24, 48, -3, -2, -1, 1, 2, 3)); v = t + d
        if not (0 <= v < 120 and 8 <= v % 24 <= 18 and (abs(d) >= 24 or v // 24 == t // 24)):
            return None
        self.put(s, v); n = abs(d) // 24 if abs(d) >= 24 else abs(d)
        unit = ("day" if abs(d) >= 24 else "hour") + "s" * (n > 1)
        return f"The {s} moves {n} {unit} {'later' if d > 0 else 'earlier'} than it was.", "Do not give the new day or time. The move is counted from the time it has now, so do not say 'original', 'originally', 'planned' or 'scheduled'."

    def ev_copytime(self):
        a, b = self.of("meeting", 2); d = self.rng.choice((0, 0, 1, 2, -1)); v = self.now[b] + d
        if v == self.now[a] or not 8 <= v % 24 <= 18:
            return None
        self.put(a, v)
        w = "at the same day and time as" if not d else f"on the same day as and {abs(d)} hour{'s' * (abs(d) > 1)} {'after' if d > 0 else 'before'}"
        return f"The {a} is now {w} the {b} currently is.", f"Do not give the day or time. The {b} itself does not move."

    def ev_count(self):
        s, = self.of("stock"); v = self.fresh("stock", self.now[s]); self.put(s, v)
        return f"A recount shows there are {v} {s}.", ""

    def ev_add(self):
        s, = self.of("stock"); n = self.rng.randrange(2, 13)
        up = self.now[s] < n + 2 or self.rng.random() < .5; self.put(s, self.now[s] + (n if up else -n))
        return (f"{n} more {s} have come in." if up else f"{n} of the {s} have been used up or taken away."), "Do not give the total."

    def ev_transfer(self):
        """Two stocks of the same thing do not exist, so model an exchange: some of one traded for some of another."""
        a, b = self.of("stock", 2); n, m = self.rng.randrange(2, 9), self.rng.randrange(2, 9)
        if self.now[a] <= n:
            return None
        self.put(a, self.now[a] - n); self.put(b, self.now[b] + m)
        return f"{n} of the {a} were traded away for {m} more {b}.", "Do not give totals."

    def ev_match(self):
        a, b = self.of("stock", 2)
        if self.now[a] == self.now[b]:
            return None
        self.put(a, self.now[b])
        return f"There are now exactly as many {a} as there are {b}; the number of {a} was changed to match.", "Do not give the number."

    # ---- events that change nothing ----
    def no_plan(self):
        k = self.rng.choice(KINDS); s, = self.of(k); v = self.fresh(k, self.now[s])
        t = {"item": f"giving the {s} to {v}", "duty": f"asking {v} to do {s}", "meeting": f"moving the {s} to {say_time(v)}",
             "stock": f"changing the number of {s} to {v}"}[k]
        return f"Someone is thinking about {t}, but nothing has been decided.", "It must be clear that nothing is decided yet."

    def no_question(self):
        k = self.rng.choice(KINDS); s, = self.of(k); v = self.fresh(k, self.now[s])
        t = {"item": f"whether {v} has the {s}", "duty": f"whether {v} does {s}", "meeting": f"whether the {s} is on {say_time(v)}",
             "stock": f"whether there are {v} {s}"}[k]
        return f"Someone asks {t}. They do not know; it is only a question.", "Write a real question, not a statement."

    def no_otherteam(self):
        k = self.rng.choice(KINDS); s, = self.of(k); v = self.fresh(k, self.now[s]); o = self.pack["other_team"]
        t = {"item": f"the {s} there is now with their own {v}", "duty": f"{s} there is now done by their own {v}",
             "meeting": f"their {s} is now on {say_time(v)}", "stock": f"they now have {v} {s}"}[k]
        return f"News about a different group, {o}: {t}. It has nothing to do with our own.", f"Make clear this is about {o}, not us."

    def no_past(self):
        k = self.rng.choice(KINDS); s, = self.of(k); v = self.fresh(k, self.now[s])
        t = {"item": f"{v} had the {s}", "duty": f"{v} did {s}", "meeting": f"the {s} was on {say_time(v)}", "stock": f"there were {v} {s}"}[k]
        return f"A memory from last year: back then {t}. It is only a story about the past.", "Make clear it was last year."

    def no_chat(self):
        p = self.other()
        return f"Small talk about {p} and {self.rng.choice(('the weather', 'lunch', 'a film', 'their weekend', 'a cold', 'the traffic', 'a birthday'))}.", \
            "Mention no item, meeting, stock or duty."

    def no_return(self):
        busy = {c[:-8] for c, _ in self.loan.values()}
        free = [p for p in self.pack["people"] if p not in busy]
        return (f"{self.rng.choice(free)} is back now.", "Say only that this person has returned. Do not mention any item, duty or loan.") if free else None

    def no_confirm(self):
        k = self.rng.choice(KINDS); s, = self.of(k, ok=lambda s: s not in self.loan) or (None,)
        if s is None:
            return None
        v = self.now[s]
        t = {"item": f"{v} still has the {s}", "duty": f"{v} still does {s}", "meeting": f"the {s} is still on {say_time(v) if k == 'meeting' else ''}",
             "stock": f"there are still {v} {s}"}[k]
        return f"Someone confirms that {t}, as before.", "It must be clear that nothing has changed."

    # ---- kinds of change that practice never contains ----
    def nv_rotate(self):
        got = self.of("item", 3, ok=lambda s: not self.partner(s))
        if not got or len({self.now[s] for s in got}) < 3:
            return None
        a, b, c = got; va, vb, vc = (self.now[s] for s in got)
        self.put(a, vc); self.put(b, va); self.put(c, vb)
        return (f"Three things went round in a circle: the one who had the {a} now has the {b}, the one who had the {b} now has the {c}, "
                f"and the one who had the {c} now has the {a}."), "Do not name any person."

    def nv_tradeall(self):
        held = [s for s, k in self.kind.items() if k == "item"]; ps = sorted({self.now[s] for s in held})
        if len(ps) < 2:
            return None
        p, q = self.rng.sample(ps, 2); old = {s: self.now[s] for s in held}; done = set()
        for s in held:
            if s not in done and old[s] in (p, q):
                done |= {s, self.partner(s)}; self.put(s, q if old[s] == p else p)
        return f"{p} and {q} have swapped everything they hold: all of {p}'s items are now with {q}, and all of {q}'s are now with {p}.", \
            "Do not list the things. Make clear it is all the items, not the duties."

    def nv_daymove(self):
        ms = [s for s, k in self.kind.items() if k == "meeting"]; d = self.rng.choice(sorted({self.now[s] // 24 for s in ms}))
        n = self.rng.choice([x for x in range(5) if x != d])
        for s in ms:
            if self.now[s] // 24 == d:
                self.put(s, n * 24 + self.now[s] % 24)
        return f"Everything that was planned for {LONG[DAYS[d]]} now happens on {LONG[DAYS[n]]} instead, at the same times of day.", "Do not list the meetings."

    def nv_whoever(self):
        a, = self.of("item"); b, = self.of("duty")
        if self.now[a] == self.now[b]:
            return None
        self.put(b, self.now[a])
        return f"Whoever has the {a} at the moment is now the one doing {b}.", f"Do not name the person. The {a} stays where it is."

    def nv_samehands(self):
        a, b = self.of("duty", 2)
        if self.now[a] == self.now[b]:
            return None
        self.put(b, self.now[a])
        return f"The person who does {a} has now taken on {b} as well.", "Do not name the person."

    def nv_halve(self):
        got = self.of("stock", ok=lambda s: self.now[s] % 2 == 0 and self.now[s] >= 6)
        if not got:
            return None
        s, = got; self.put(s, self.now[s] // 2)
        return f"Exactly half of the {s} have been given away.", "Do not give any number."

    def nv_forgood(self):
        got = sorted(self.loan)
        if not got:
            return None
        s = self.rng.choice(got); p = self.now[s]
        for x in [s] + ([self.partner(s)] if self.partner(s) else []):
            self.loan.pop(x, None)
        what = f"keeps the {s}" if self.kind[s] == "item" else f"keeps doing {s}"
        return f"It is no longer temporary: {p} {what} for good, whoever comes back.", ""

    def nv_longer(self):
        got = sorted(self.loan)
        if not got:
            return None
        s = self.rng.choice(got); c, after = self.loan[s]; q = self.other(self.now[s], c[:-8])
        for x in [s] + ([self.partner(s)] if self.partner(s) else []):
            self.loan[x] = (f"{q} is back", after)
        what = f"has the {s}" if self.kind[s] == "item" else f"covers {s}"
        return f"{self.now[s]} {what} until {q} is back, instead of until {c}. Who gets it afterwards stays the same.", "Do not name who gets it afterwards."

    # ---- further kinds used only in practice, so that it is not limited to a short list of changes ----
    def join(self, xs):
        return ", ".join(xs[:-1]) + " and " + xs[-1]

    def mx_two(self):
        """Two unrelated changes in one message."""
        old, first = self.snapshot(), self.lines(); names = ("give", "assign", "time", "shift", "count", "add", "loan", "match", "swap")
        a = getattr(self, "ev_" + self.rng.choice(names))(); mid = self.lines()
        b = a and getattr(self, "ev_" + self.rng.choice(names))(); last = self.lines()
        touched = {s for s in mid if mid[s] != first[s]}
        if not b or touched & {s for s in mid if mid[s] != last[s]} or any(s.lower() in b[0].lower() for s in touched):
            self.now, self.before, self.loan, self.links = old
            return None
        return a[0] + " Also, separately: " + b[0], (a[1] + " " + b[1]).strip() + " Both changes must be in the one message."

    def mx_several(self):
        got = self.of("item", self.rng.choice((2, 2, 3)))
        if not got or any(self.partner(s) in got for s in got):
            return None
        p = self.other(*[self.now[s] for s in got])
        for s in got:
            self.put(s, p)
        return f"The {self.join(['the ' * (i > 0) + s for i, s in enumerate(got)])} are all with {p} now.", "Name every thing."

    def mx_except(self):
        held = [s for s, k in self.kind.items() if k == "item"]
        ps = sorted({self.now[s] for s in held if sum(self.now[t] == self.now[s] for t in held) >= 2})
        if not ps:
            return None
        p = self.rng.choice(ps); q = self.other(p); mine = [s for s in held if self.now[s] == p]; keep = self.rng.choice(mine)
        if self.partner(keep):
            return None
        done = set()
        for s in mine:
            if s != keep and s not in done:
                done |= {s, self.partner(s)}; self.put(s, q)
        return f"{p} has handed everything they hold over to {q}, except the {keep}, which stays with {p}.", "Do not list the things that move. Make clear it is items, not duties."

    def mx_topup(self):
        ss = [s for s, k in self.kind.items() if k == "stock"]; n = self.rng.randrange(10, 60)
        low = [s for s in ss if self.now[s] < n]
        if not low or len(low) == len(ss):
            return None
        for s in low:
            self.put(s, n)
        return f"Every stock that was below {n} has been filled up to exactly {n}; the others were left alone.", "Do not name the stocks."

    def mx_merge(self):
        a, b = self.of("stock", 2)
        if self.now[a] < 2 or self.now[b] < 1:
            return None
        self.put(b, self.now[b] + self.now[a]); self.put(a, 0)
        return f"All the {a} have been exchanged one for one for {b}: there are no {a} left now, and the {b} went up by as many as there were.", "Do not give any number except zero."

    def mx_giveback(self):
        got = self.of("item", ok=lambda s: not self.partner(s) and self.before[s] not in (None, self.now[s]))
        if not got:
            return None
        s, = got; p = self.now[s]; self.put(s, self.before[s])
        return f"{p} has given the {s} back to the person they got it from.", f"Do not name that person. {p} did have it."

    def mx_if(self):
        s, = self.of("item"); p = self.now[s] if self.rng.random() < .5 else self.other(self.now[s]); q = self.other(p, self.now[s])
        if self.now[s] == p:
            self.put(s, q)
        return f"If {p} has the {s} at the moment, it now goes to {q}; if someone else has it, it stays with them.", "This is decided, it is not a plan. Do not say who has it."

    def mx_most(self):
        ss = sorted((s for s, k in self.kind.items() if k == "stock"), key=lambda s: -self.now[s]); n = self.rng.randrange(2, 9)
        if len(ss) < 2 or self.now[ss[0]] == self.now[ss[1]] or self.now[ss[0]] <= n:
            return None
        self.put(ss[0], self.now[ss[0]] - n)
        return f"{n} were taken from whichever stock we have the most of.", "Do not name the stock."

    def mx_earliest(self):
        ms = sorted((s for s, k in self.kind.items() if k == "meeting"), key=lambda s: self.now[s])
        if len(ms) < 2 or self.now[ms[0]] == self.now[ms[1]]:
            return None
        v = self.fresh("meeting", self.now[ms[0]]); self.put(ms[0], v)
        return f"The first meeting of the week, whichever that is right now, has been put on {say_time(v)} instead.", "Do not name the meeting."

    def mx_noon(self):
        ms = [s for s, k in self.kind.items() if k == "meeting" and self.now[s] % 24 < 12]
        if not ms:
            return None
        for s in ms:
            self.put(s, self.now[s] // 24 * 24 + 12)
        return "Nothing starts in the morning any more: every meeting that started before 12 noon now starts at 12 noon on the same day.", "Do not name the meetings."

    def mx_allmore(self):
        n = self.rng.randrange(2, 11)
        for s in [s for s, k in self.kind.items() if k == "stock"]:
            self.put(s, self.now[s] + n)
        return f"A delivery brought {n} more of every single stock.", "Do not name the stocks."

    def mx_passed(self):
        got = self.of("item", ok=lambda s: s not in self.loan); s = got and got[0]
        if not s:
            return None
        p = self.other(self.now[s]); q = self.other(p, self.now[s]); self.put(s, p); self.put(s, q)
        return f"The {s} went to {p}, who has already passed it on to {q}.", ""


CHANGES = {"give": 3, "assign": 2, "loan": 3, "back": 4, "swap": 3, "everything": 2, "undo": 3, "together": 2, "apart": 1,
           "time": 2, "shift": 3, "copytime": 2, "count": 1, "add": 3, "transfer": 1, "match": 1}
NOTHING = {"plan": 2, "question": 1, "otherteam": 2, "past": 1, "chat": 1, "confirm": 1, "return": 1}


EXTRA = {"two": 6, "several": 2, "except": 1, "topup": 1, "merge": 1, "giveback": 1, "if": 2, "most": 1, "earliest": 1, "noon": 1, "allmore": 1, "passed": 2}
UNSEEN = {"rotate": 1, "tradeall": 1, "daymove": 1, "whoever": 1, "samehands": 1, "halve": 1, "forgood": 1, "longer": 1}


def history(pack, steps, seed, nothing=.3, unseen=0.0, extra=0.0):
    """One world and a list of events. Every event carries the record before and after it."""
    rng = random.Random(seed); w = World(pack, rng); start = w.record(); out = []
    while len(out) < steps:
        quiet = rng.random() < nothing
        table, mark = (NOTHING, "no_") if quiet else (UNSEEN, "nv_") if unseen and rng.random() < unseen else (EXTRA, "mx_") if extra and rng.random() < extra else (CHANGES, "ev_")
        name = rng.choices(list(table), list(table.values()))[0]
        old_lines, old_links, old = w.lines(), w.link_lines(), w.snapshot()
        got = getattr(w, mark + name)()
        if not got:
            assert w.snapshot() == old, name
            continue
        new_lines, new_links = w.lines(), w.link_lines()
        edit = [new_lines[s] for s in new_lines if new_lines[s] != old_lines[s]]
        edit += [x for x in new_links if x not in old_links]
        edit += [x.replace("kept together:", "separate:") for x in old_links if x not in new_links]
        assert not (quiet and edit), name
        out.append(dict(kind=name, plain=got[0], note=got[1], before="\n".join(list(old_lines.values()) + old_links),
                        edit="\n".join(edit) or "no change", answers=w.answers()))
    return dict(setting=pack["setting"], people=pack["people"], start=start, slots=w.kind, events=out, seed=seed)


def apply_edit(record, edit):
    """Apply a model's edit lines to a record. Lines about unknown things are ignored and counted."""
    rows = [r for r in record.split("\n") if r.strip()]; names = {r.split(": ")[0]: i for i, r in enumerate(rows) if not r.startswith("kept together: ")}
    bad = 0
    for line in (x.strip().lstrip("-• ").strip() for x in edit.strip().split("\n")):
        low = line.lower()
        if not line or low.startswith("no change"):
            continue
        head, _, tail = line.partition(": ")
        if low.startswith(("kept together:", "separate:")):
            pair = {p.strip() for p in tail.split(" + ")}
            if len(pair) != 2 or not pair <= names.keys():
                bad += 1; continue
            rows = [r for r in rows if not (r.startswith("kept together: ") and set(r[15:].split(" + ")) == pair)]
            if low.startswith("kept"):
                rows.append(f"kept together: {tail.strip()}")
        elif head in names and tail.strip():
            rows[names[head]] = f"{head}: {tail.strip()}"
        else:
            bad += 1
    return "\n".join(rows), bad


def read_values(record):
    return {r.split(": ")[0]: r.split(": ", 1)[1].split(" | ")[0].strip() for r in record.split("\n")
            if ": " in r and not r.startswith("kept together: ")}


def same_record(a, b):
    def key(r):
        rows = [x.strip() for x in r.split("\n") if x.strip()]
        return sorted("kept together: " + " + ".join(sorted(x[15:].split(" + "))) if x.startswith("kept together: ") else x for x in rows)
    return key(a) == key(b)


# ---------------------------------------------------------------- a program that carries out named operations, for the strongest rivals
def parse_record(record):
    now, before, loan, links, kind = {}, {}, {}, [], {}
    for r in record.split("\n"):
        if r.startswith("kept together: "):
            links.append(tuple(r[15:].split(" + "))); continue
        s, rest = r.split(": ", 1); f = [x.strip() for x in rest.split(" | ")]; now[s] = f[0]
        before[s] = next((x[8:] for x in f[1:] if x.startswith("before: ")), "-")
        m = next((re.fullmatch(r"until (.+) is back, then (.+)", x) for x in f[1:] if x.startswith("until ")), None)
        if m:
            loan[s] = (m[1], m[2])
        kind[s] = "stock" if f[0].isdigit() else "meeting" if re.fullmatch(r"[A-Z][a-z]{2} \d\d:00", f[0]) else "holder"
    return now, before, loan, links, kind


def run_operation(record, op, duties=()):
    """Carry out one operation written as a dictionary. Raises if it names something unknown."""
    now, before, loan, links, kind = parse_record(record)
    names = {re.sub(r"^the ", "", s.lower()): s for s in now}
    def slot(x): return names[re.sub(r"^the ", "", str(x).strip().lower())]
    def mate(s): return next((b if a == s else a for a, b in links if s in (a, b)), None)
    def put(s, v, back=None):
        for x in [s] + ([mate(s)] if mate(s) else []):
            before[x], now[x] = now[x], str(v); loan.pop(x, None)
            if back:
                loan[x] = back
    def hours(t): return DAYS.index(t[:3]) * 24 + int(t[4:6])
    k = op["op"]
    if k == "give": put(slot(op["thing"]), op["to"])
    elif k == "loan": s = slot(op["thing"]); put(s, op["to"], (op["until_back"], now[s]))
    elif k == "back":
        for s in [s for s, (p, _) in loan.items() if p == op["person"]]:
            before[s], now[s] = now[s], loan.pop(s)[1]
    elif k == "swap": a, b = slot(op["a"]), slot(op["b"]); va, vb = now[a], now[b]; put(a, vb); put(b, va)
    elif k == "everything":
        duty = op.get("what") == "duties"; done = set()
        for s in [s for s in now if kind[s] == "holder" and (s in duties) == duty and now[s] == op["from"]]:
            if s not in done:
                done |= {s, mate(s)}; put(s, op["to"])
    elif k == "undo": s = slot(op["thing"]); put(s, before[s])
    elif k == "together":
        a, b = slot(op["stays"]), slot(op["moves"])
        if now[a] != now[b]:
            before[b], now[b] = now[b], now[a]
        links.append((a, b))
    elif k == "apart": pair = {slot(op["a"]), slot(op["b"])}; links = [x for x in links if set(x) != pair]
    elif k == "time": put(slot(op["thing"]), op["time"])
    elif k == "shift": s = slot(op["thing"]); put(s, clock(hours(now[s]) + 24 * int(op.get("days") or 0) + int(op.get("hours") or 0)))
    elif k == "copytime": put(slot(op["thing"]), clock(hours(now[slot(op["like"])]) + int(op.get("offset_hours") or 0)))
    elif k == "count": put(slot(op["thing"]), int(op["number"]))
    elif k == "add": s = slot(op["thing"]); put(s, int(now[s]) + int(op["number"]))
    elif k == "trade": a, b = slot(op["given"]), slot(op["received"]); put(a, int(now[a]) - int(op["given_number"])); put(b, int(now[b]) + int(op["received_number"]))
    elif k == "match": put(slot(op["thing"]), now[slot(op["like"])])
    elif k == "edit": return apply_edit(record, op["lines"] if isinstance(op["lines"], str) else "\n".join(op["lines"]))[0]
    elif k != "none": raise ValueError(k)
    rows = [f"{s}: {now[s]} | before: {before[s]}" + (f" | until {loan[s][0]} is back, then {loan[s][1]}" if s in loan else "") for s in now]
    return "\n".join(rows + [f"kept together: {a} + {b}" for a, b in links])


def operation_of(event):
    """The operation an event stands for, read off the plain sentence the program wrote. None for kinds that need a free edit."""
    p, k = event["plain"], event["kind"]
    if k in NOTHING:
        return {"op": "none"}
    forms = {
        "give": r"The (?P<thing>.+) is now with (?P<to>.+)\.$", "assign": r"(?P<to>.+) is now the one doing (?P<thing>.+)\.$",
        "loan": r"(?P<to>.+?) (?:has the|covers) (?P<thing>.+) only until (?P<until_back>.+) is back;", "back": r"(?P<person>.+) is back now",
        "undo": r"The latest change to the (?P<thing>.+) was a mistake", "apart": r"The (?P<a>.+) and the (?P<b>.+) are no longer kept",
        "together": r"From now on the (?P<moves>.+) is kept together with the (?P<stays>.+): it", "match": r"There are now exactly as many (?P<thing>.+) as there are (?P<like>.+);",
        "count": r"there are (?P<number>\d+) (?P<thing>.+)\.$", "transfer": r"(?P<given_number>\d+) of the (?P<given>.+) were traded away for (?P<received_number>\d+) more (?P<received>.+)\.$"}
    if k in forms:
        d = re.search(forms[k], p).groupdict()
        return {"op": {"assign": "give", "transfer": "trade"}.get(k, k), **{x: int(v) if x.endswith("number") else v for x, v in d.items()}}
    if k == "swap":
        m = re.search(r"(?:The people doing|The) (.+?) and (?:the )?(.+?) have (?:changed|swapped)", p)
        return {"op": "swap", "a": m[1], "b": m[2]}
    if k == "everything":
        m = re.match(r"(.+) has handed everything they hold over to (.+)\.$", p)
        if m:
            return {"op": k, "from": m[1], "to": m[2], "what": "items"}
        m = re.match(r"(.+) has taken over all of (.+)'s", p)
        return {"op": k, "from": m[2], "to": m[1], "what": "duties"}
    if k == "add":
        m = re.match(r"(\d+) more (.+) have", p)
        if m:
            return {"op": k, "thing": m[2], "number": int(m[1])}
        m = re.match(r"(\d+) of the (.+) have", p)
        return {"op": k, "thing": m[2], "number": -int(m[1])}
    if k == "shift":
        m = re.match(r"The (.+) moves (\d+) (day|hour)s? (later|earlier)", p); n = int(m[2]) * (1 if m[4] == "later" else -1)
        return {"op": k, "thing": m[1], "days": n if m[3] == "day" else 0, "hours": n if m[3] == "hour" else 0}
    if k == "time":
        return {"op": k, "thing": event["edit"].split(": ")[0], "time": event["edit"].split(": ")[1].split(" | ")[0]}
    if k == "copytime":
        line = event["edit"].split(" | ")[0]; m = re.match(r"The (.+) is now (.+) the (.+) currently is", p)
        n = re.search(r"(\d+) hours? (after|before)", m[2])
        return {"op": k, "thing": line.split(": ")[0], "like": m[3], "offset_hours": int(n[1]) * (1 if n[2] == "after" else -1) if n else 0}
    return {"op": "edit", "lines": event["edit"].split("\n")}


OPERATIONS = """{"op":"give","thing":T,"to":PERSON} - an item goes to someone, or someone takes on a duty, for good
{"op":"loan","thing":T,"to":PERSON,"until_back":PERSON2} - only until PERSON2 is back, then it returns to whoever has it now
{"op":"back","person":PERSON} - someone has returned
{"op":"swap","a":T,"b":T} - two items, two duties or two meeting times change places
{"op":"everything","from":PERSON,"to":PERSON2,"what":"items" or "duties"}
{"op":"undo","thing":T} - the latest change to it was a mistake
{"op":"together","moves":T,"stays":T2} - T is put with T2 (T goes to whoever has T2) and they are kept together from now on. Example: "the kite now lives with the lamp" gives moves kite, stays lamp
{"op":"apart","a":T,"b":T2}
{"op":"time","thing":T,"time":"Tue 14:00"}
{"op":"shift","thing":T,"days":N,"hours":N} - later is positive, earlier is negative
{"op":"copytime","thing":T,"like":T2,"offset_hours":N} - T takes the time T2 has now, plus an offset
{"op":"count","thing":T,"number":N} - there are now exactly N
{"op":"add","thing":T,"number":N} - N came in, or -N went out
{"op":"trade","given":T,"given_number":N,"received":T2,"received_number":M}
{"op":"match","thing":T,"like":T2} - T now has as many as T2
{"op":"none"} - nothing changes
{"op":"edit","lines":[...]} - only for a change none of the above can express: the complete new version of every line that changes"""


PACKS = [
    dict(setting="a community theatre", people=["Dana", "Tom", "Ada", "Ravi", "Lena", "Marcus", "Ines", "Joel"],
         items=["stage key", "fog machine", "prop trunk", "master script", "lighting tablet", "van", "spare microphone", "cash tin"],
         meetings=["read-through", "costume fitting", "board meeting", "tech rehearsal", "set build"],
         stocks=["folding chairs", "programmes", "wigs", "paint tins", "lamp bulbs"],
         duties=["front of house", "prompting", "the bar", "ticket sales"], other_team="the Millbrook players"),
    dict(setting="a small animal clinic", people=["Priya", "Owen", "Hana", "Luis", "Beth", "Karim", "Nadia", "Sam"],
         items=["pharmacy key", "portable scanner", "on-call phone", "clipper set", "travel crate", "microchip reader", "company card", "logbook"],
         meetings=["staff briefing", "dental day", "supplier call", "training session", "puppy class"],
         stocks=["vaccine doses", "bandage rolls", "cat carriers", "syringe boxes", "food samples"],
         duties=["reception", "night checks", "stock ordering", "kennel cleaning"], other_team="the Harbour Street clinic"),
    dict(setting="a volunteer mountain rescue team", people=["Greta", "Idris", "Paula", "Finn", "Sofia", "Malik", "June", "Viktor"],
         items=["radio base", "quad bike", "drone", "avalanche kit", "satellite phone", "trailer", "first-aid pack", "fuel card"],
         meetings=["equipment check", "night exercise", "fundraiser", "first-aid refresher", "map session"],
         stocks=["ropes", "flares", "helmets", "ration packs", "batteries"],
         duties=["dispatch", "vehicle care", "the newsletter", "dog handling"], other_team="the North Ridge team"),
    dict(setting="a neighbourhood bakery", people=["Clara", "Yusuf", "Mina", "Pedro", "Elsa", "Noah", "Tariq", "Wendy"],
         items=["shop key", "delivery bike", "order book", "cake stand", "thermometer", "safe key", "tablet", "apron box"],
         meetings=["tasting", "cleaning day", "flour delivery", "wedding consultation", "team lunch"],
         stocks=["baguette trays", "cake boxes", "yeast blocks", "jam jars", "egg cartons"],
         duties=["the early shift", "the till", "deliveries", "window display"], other_team="the sister shop in Elmtown"),
]
