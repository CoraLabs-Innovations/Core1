"""Second version of the invented worlds, after a review found the first one too easy to read and one rule worded backwards.

Every message stands for a few plain operations written in a small language (`LANGUAGE`). One program carries them out, both to
work out the truth and to run the strongest rivals. Because the operations are worked out again for any record, the right answer
is also known when the record already contains mistakes, so a model can be taught to put its own record right.
"""
from __future__ import annotations

import copy
import random
import re

DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
LONG = dict(zip(DAYS, ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")))
KINDS = ("item", "meeting", "stock", "duty", "group")
HEADS = dict(item="ITEMS (who has each)", meeting="MEETINGS (day and start time)", stock="STOCKS (how many)", duty="DUTIES (who does each)", group="GROUPS (who is in each)", other="VALUES")

RULES = """How the record works
- Each line shows the value now and the value just before the latest change. Only write what changes.
- Loan or cover: when an item or duty goes to someone only until a person is back, note who that person is and who gets it afterwards (whoever has it in the record now, unless the message names someone). When that person is reported back, everything waiting for them goes back. Any other change to that item or duty ends the loan or cover.
- Undo: when a message says the latest change to something was a mistake, it goes back to the value before that change, and any loan or cover on it ends.
- Kept together: when a message says that X now goes with, lives with or is stored with Y, X moves to whoever has Y and Y stays where it is. From then on whatever happens to one happens to both, until someone says they are separate again.
- "Everything someone holds" means all items they have now, including items on loan to them, but not duties. "All of someone's duties" means duties only. Loans and covers on those end.
- Groups: who is in each one, separated by commas, or nobody. Someone who joins goes at the end; someone who takes another's place joins as the other leaves.
- Swaps, copies, "later" and "earlier" count from the values in the record at the moment of the message.
- When a message starts with the name of the person who wrote it, "I", "me" and "my" mean that person.
- Plans that are not decided, questions, guesses, stories about the past, and news about another team change nothing.
- If a message mentions how something is at present and the record says otherwise, the record is wrong: correct the value on that line and leave the rest of the line as it is. If the record already agrees, nothing changes."""

LANGUAGE = """set NAME = VALUE            a person, a number, or a time such as Tue 14:00
set NAME = OTHER NAME       copy the present value of another line (two such lines make a swap)
set NAME = NAME + 2h        also - 1h, + 1d, + 5, - 3; the name on the right can be any line
set NAME = PERSON until PERSON is back      add `, then PERSON` when somebody else than the present holder gets it afterwards
all items PERSON -> PERSON      or: all duties PERSON -> PERSON
back PERSON                 everything waiting for this person's return goes back
undo NAME                   the latest change to it was a mistake
join ITEM + ITEM            the second item goes to whoever has the first and stays with it; only for two items kept together, never for duties
split ITEM + ITEM
add PERSON to NAME          joins a group; also: remove PERSON from NAME, or: remove PERSON from every group
is NAME = VALUE             the message only mentions that this is so at present
line NAME: value | before: previous value | until PERSON is back, then PERSON      write a line by hand when nothing above fits
none                        nothing changes"""


def clock(t):
    return f"{DAYS[t // 24]} {t % 24:02d}:00"


def hours(text):
    m = re.fullmatch(r"(mon|tue|wed|thu|fri|sat|sun)[a-z]*,? (?:at )?(\d{1,2})(?::00)? ?(am|pm)?", text.strip().lower())
    h = int(m[2]) % 12 + 12 * (m[3] == "pm") if m[3] else int(m[2])
    return [d.lower() for d in DAYS].index(m[1]) * 24 + h


def say_time(t):
    h = t % 24
    return f"{LONG[DAYS[t // 24]]} at {(h - 1) % 12 + 1} {'am' if h < 12 else 'pm'}"


def members(text, join=None, out=None):
    """A group's list with one person added at the end or taken out."""
    xs = [x for x in text.split(", ") if x != "nobody" and x.lower() not in {str(join).lower(), str(out).lower()}]
    was = [x for x in text.split(", ") if x.lower() == str(join).lower()]
    return text if was else ", ".join(xs + ([join] if join else [])) or "nobody"


def tidy(raw):
    """One line of a reply without decoration: bullets, bold, quotation marks, brackets, a note at the end, a full stop."""
    t = re.sub(r"[*`\"“”\[\]]", "", raw).strip(); t = re.sub(r"^(?:[-•]|\d+[.)])\s*", "", t); t = re.sub(r"^(?:changed lines|operations):\s*", "", t, flags=re.I)
    t = re.sub(r"\b([ap])\.m\b\.?", r"\1m", t, flags=re.I); t = re.sub(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.", r"\1", t); t = re.sub(r"\s+#.*$|\s*\([^()]*\)\s*\.?$", "", t)
    return t.rstrip(". ").strip()


def bare(name):
    return re.sub(r"^the (?=.)", "", re.sub(r"\s+", " ", str(name)).strip().lower())


class State:
    """What is written in a record: value now, value before, loans, and items kept together."""

    def __init__(self, kind):
        self.kind, self.now, self.before, self.loan, self.links = kind, {}, {}, {}, []
        self.names = {bare(s): s for s in kind}; self.people = {}

    @classmethod
    def read(cls, text, kind, people=()):
        """`people` are all names that may stand in the record; without them any name is taken as it comes."""
        w = cls(kind); w.people = {p.lower(): p for p in people}
        for row in text.split("\n"):
            if row.startswith("kept together: "):
                w.links.append(tuple(row[15:].split(" + ")))
            elif ": " in row:
                s, rest = row.split(": ", 1)
                if s in kind:
                    w.write(s, rest)
        return w

    def person(self, text):
        """A name as the record writes it. Text that is no known person is refused."""
        text = str(text).strip()
        if self.people and text.lower() not in self.people:
            raise ValueError(f"{text!r} is not one of the people")
        return self.people.get(text.lower(), text)

    def value(self, s, text):
        text = str(text).strip()
        if text in ("-", "", "None"):
            return None
        if self.kind[s] == "group":
            xs = [x.strip() for x in re.split(r",| and ", text) if x.strip()]
            if not xs:
                raise ValueError("an empty group is written as nobody")
            return "nobody" if [x.lower() for x in xs] == ["nobody"] else ", ".join(self.person(x) for x in xs)
        return hours(text) if self.kind[s] == "meeting" else int(re.fullmatch(r"\d+", text)[0]) if self.kind[s] == "stock" else self.person(text) if self.kind[s] in ("item", "duty") else text

    def write(self, s, rest):
        parts = [x.strip() for x in rest.split("|")]
        now, before, loan = self.value(s, parts[0]), None, None
        for x in parts[1:]:
            m = re.fullmatch(r"until (.+?) (?:is back|returns|comes back),? then (.+)", x, re.I)
            if x.lower().startswith("before"):
                before = self.value(s, re.sub(r"^before:? *", "", x, flags=re.I))
            elif m:
                loan = (self.person(m[1]), self.person(m[2]))
        if now is None:
            raise ValueError("no value")
        self.now[s], self.before[s] = now, before
        self.loan.pop(s, None)
        if loan:
            self.loan[s] = loan

    def show(self, s, v):
        return "-" if v is None else clock(v) if self.kind[s] == "meeting" else str(v)

    def line(self, s):
        return f"{s}: {self.show(s, self.now[s])} | before: {self.show(s, self.before[s])}" + \
            (f" | until {self.loan[s][0]} is back, then {self.loan[s][1]}" if s in self.loan else "")

    def text(self, heads=False):
        out, last = [], None
        for s, k in self.kind.items():
            if heads and k != last:
                out.append(HEADS[k]); last = k
            out.append(self.line(s))
        return "\n".join(out + [f"kept together: {a} + {b}" for a, b in self.links])

    def answers(self):
        return {s: self.show(s, self.now[s]) for s in self.kind}

    def partner(self, s):
        return next((b if a == s else a for a, b in self.links if s in (a, b)), None)

    def pair(self, s):
        return [s] + ([self.partner(s)] if self.partner(s) else [])

    def put(self, s, v, loan=None):
        for x in self.pair(s):
            if self.now[x] != v:
                self.before[x], self.now[x] = self.now[x], v
            self.loan.pop(x, None)
            if loan:
                self.loan[x] = loan

    def slot(self, text):
        return self.names[bare(text)]

    def right_side(self, old, s, text):
        """VALUE | NAME | NAME + AMOUNT, read from the record as it was before the message."""
        if bare(text) in self.names:
            return old.now[self.slot(text)]
        m = re.fullmatch(r"(.+?) ([-+*/]) (\d+) ?(h|d|hours?|days?)?", text.strip())
        if m and bare(m[1]) in self.names:
            a, n = old.now[self.slot(m[1])], int(m[3]) * (24 if (m[4] or "")[:1] == "d" else 1)
            return {"+": a + n, "-": a - n, "*": a * n, "/": a // max(n, 1)}[m[2]]
        return self.value(s, text)

    def run(self, ops):
        """Carry out operation lines. Returns the lines that could not be used."""
        old, bad, todo = copy.deepcopy(self), [], []
        by_hand, said = set(), set()
        for raw in ops.strip().split("\n"):
            t = tidy(raw)
            if not t or t.lower().rstrip(".") == "none":
                continue
            try:
                word, rest = t.split(" ", 1); word = word.lower()
                if word == "set":
                    left, right = rest.split(" = ", 1); s = self.slot(left)
                    m = re.fullmatch(r"(.+?),? until (.+?) (?:is back|returns|comes back)(?:,? (?:and )?then (.+))?", right, re.I)
                    v = self.right_side(old, s, m[1] if m else right)
                    if v is None or (isinstance(v, int) and not 0 <= v < (168 if self.kind[s] == "meeting" else 10 ** 6)):
                        raise ValueError("no such value")
                    if not isinstance(v, int if self.kind[s] in ("meeting", "stock") else str):
                        raise ValueError("a value of another kind")
                    v = self.person(v) if self.kind[s] in ("item", "duty") else v
                    if m and self.kind[s] not in ("item", "duty"):
                        raise ValueError("only items and duties can be lent or covered")
                    after = self.person(m[3]) if m and m[3] else old.loan[s][1] if s in old.loan and old.now[s] == v else old.now[s]
                    todo.append(lambda s=s, v=v, loan=(self.person(m[2]), after) if m else None: self.put(s, v, loan))
                elif word == "all":
                    k, a, b = re.fullmatch(r"(items|duties) (?:of |from )?(.+?) (?:->|→|to) (.+)", rest).groups(); k = {"items": "item", "duties": "duty"}[k]; a, b = self.person(a), self.person(b)
                    for s in [s for s in self.kind if self.kind[s] == k and old.now[s] == a]:
                        todo.append(lambda s=s, b=b: self.put(s, b))
                elif word == "back":
                    for s in [s for s, (p, _) in old.loan.items() if p == self.person(rest)]:
                        todo.append(lambda s=s: (self.before.update({s: self.now[s]}), self.now.update({s: old.loan[s][1]}), self.loan.pop(s, None)))
                elif word == "undo":
                    s = self.slot(rest); v = old.before[s]
                    todo.append(lambda s=s, v=v: self.put(s, old.now[s] if v is None else v))
                elif word == "join":
                    a, b = (self.slot(x) for x in rest.split(" + "))
                    if not self.kind[a] == self.kind[b] == "item":
                        raise ValueError("only two items can be kept together")
                    todo.append(lambda a=a, b=b: (self.put(b, self.now[a]), self.links.append((a, b))))
                elif word == "split":
                    two = {self.slot(x) for x in rest.split(" + ")}
                    todo.append(lambda two=two: setattr(self, "links", [x for x in self.links if set(x) != two]))
                elif word == "add":
                    who, left = re.fullmatch(r"(.+?) to (.+)", rest).groups(); s = self.slot(left); assert self.kind[s] == "group"
                    for one in self.value(s, who).split(", "):
                        todo.append(lambda s=s, one=one: self.put(s, members(self.now[s], one)))
                elif word == "remove":
                    who, left = re.fullmatch(r"(.+?) from (.+)", rest).groups()
                    for s in self.every_of("group") if left == "every group" else [self.slot(left)]:
                        assert self.kind[s] == "group"
                        for one in self.value(s, who).split(", "):
                            todo.append(lambda s=s, one=one: self.put(s, members(self.now[s], out=one)))
                elif word == "is":
                    left, right = rest.split(" = ", 1); s = self.slot(left); v = self.value(s, right); said.update(self.pair(s))
                    todo.append(lambda s=s, v=v: [self.now.update({x: v}) for x in self.pair(s)])
                elif word == "line":
                    left, right = rest.split(": ", 1); s = self.slot(left); by_hand.add(s); copy.deepcopy(self).write(s, right)
                    todo.append(lambda s=s, right=right: self.write(s, right))
                else:
                    raise ValueError("unknown operation")
            except Exception as e:  # noqa: BLE001 - one bad line must not lose the others
                bad.append(f"{raw!r}: {e!r}")
        for f in todo:
            f()
        for s in set(self.kind) - by_hand - said:  # `before` is the value before the message, however many operations it took
            self.before[s] = old.now[s] if self.now[s] != old.now[s] else old.before[s]
        return bad


def changes(old, new):
    """The lines that differ, as a free edit."""
    out = [new.line(s) for s in new.kind if new.line(s) != old.line(s)]
    has = lambda w: {frozenset(x) for x in w.links}  # noqa: E731
    out += [f"kept together: {a} + {b}" for a, b in new.links if frozenset((a, b)) not in has(old)]
    out += [f"separate: {a} + {b}" for a, b in old.links if frozenset((a, b)) not in has(new)]
    return "\n".join(out) or "no change"


def edited(state, reply):
    """A copy of the record with a model's free edit applied, read generously. Also returns the lines that could not be used."""
    w, bad = copy.deepcopy(state), []
    for raw in reply.strip().split("\n"):
        t = tidy(raw)
        if not t or t.lower().startswith(("no change", "none")) or t in HEADS.values():
            continue
        head, _, tail = t.partition(":"); low = head.strip().lower()
        try:
            if low in ("kept together", "separate"):
                a, b = (w.slot(x) for x in tail.split("+")); w.links = [x for x in w.links if set(x) != {a, b}]
                if low == "kept together":
                    w.links.append((a, b))
            else:
                w.write(w.slot(head), tail)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{raw!r}: {e!r}")
    return w, bad


def loosely(w, values):
    """Values with the order inside groups left out of account."""
    return {s: tuple(sorted(str(v).lower().split(", "))) if w.kind[s] == "group" else v for s, v in values.items()}


def same(a, b):
    return loosely(a, a.now) == loosely(b, b.now) and loosely(a, a.before) == loosely(b, b.before) and a.loan == b.loan and {frozenset(x) for x in a.links} == {frozenset(x) for x in b.links}


class World(State):
    """A state that also invents its next change. Each `ev_`, `mx_`, `nv_` or `no_` gives (plain meaning, note for the writer, operations)."""

    def __init__(self, pack, rng):
        super().__init__({**{x: "item" for x in pack["items"]}, **{x: "meeting" for x in pack["meetings"]},
                          **{x: "stock" for x in pack["stocks"]}, **{x: "duty" for x in pack["duties"]}, **{x: "group" for x in pack.get("groups", ())}})
        self.kinds = [k for k in KINDS if k in self.kind.values()]
        self.pack, self.rng = pack, rng; self.people = {p.lower(): p for p in pack["people"]}; self.now = {s: self.fresh(k) for s, k in self.kind.items()}; self.before = dict.fromkeys(self.kind); self.locked = set()

    def fresh(self, kind, avoid=None):
        while True:
            if kind == "group":
                v = ", ".join(self.rng.sample(self.pack["people"], self.rng.choice((1, 2, 2, 3, 3, 4))))
                if v != avoid:
                    return v
                continue
            v = self.rng.choice(self.pack["people"]) if kind in ("item", "duty") else self.rng.randrange(5) * 24 + self.rng.randrange(8, 18) if kind == "meeting" else self.rng.randrange(5, 90)
            if v != avoid:
                return v

    def of(self, kind, n=1, ok=lambda s: True):
        xs = [s for s, k in self.kind.items() if k == kind and ok(s)]
        return self.rng.sample(xs, n) if len(xs) >= n else None

    def every(self, kind):
        return [s for s, k in self.kind.items() if k == kind]

    def other(self, *avoid):
        return self.rng.choice([p for p in self.pack["people"] if p not in avoid])

    def the(self, s):
        return s if s.lower().startswith("the ") else f"the {s}"

    # ---- changes ----
    def ev_give(self):
        s, = self.of("item"); p = self.other(self.now[s])
        return f"{self.the(s)} is now with {p}.", "", f"set {s} = {p}"

    def ev_assign(self):
        s, = self.of("duty"); p = self.other(self.now[s])
        return f"{p} is now the one doing {s}, for good.", "", f"set {s} = {p}"

    def ev_loan(self):
        kind = self.rng.choice(("item", "duty")); got = self.of(kind, ok=lambda s: s not in self.loan)
        if not got:
            return None
        s, = got; old = self.now[s]; p = self.other(old); away = self.other(p) if self.rng.random() < .4 else old
        return (f"{p} {'has ' + self.the(s) if kind == 'item' else 'covers ' + s}, but only until {away} is back; then it goes back to where it came from.",
                f"Say clearly that it is until {away} is back." + ("" if away == old else " Do not name who had it before."), f"set {s} = {p} until {away} is back")

    def ev_back(self):
        who = sorted({p for p, _ in self.loan.values()})
        if not who:
            return None
        p = self.rng.choice(who)
        return f"{p} is back.", "Say only that this person has returned. Mention no item and no duty.", f"back {p}"

    def ev_swap(self):
        kind = self.rng.choice(("item", "meeting", "duty")); got = self.of(kind, 2)
        if not got or self.now[got[0]] == self.now[got[1]] or self.partner(got[0]) == got[1]:
            return None
        a, b = got
        return ({"item": f"{self.the(a)} and {self.the(b)} have changed hands with each other: whoever had one now has the other.",
                 "meeting": f"{self.the(a)} and {self.the(b)} have swapped times with each other.",
                 "duty": f"The people doing {a} and {b} have swapped those two duties."}[kind],
                "Do not say who has or does what, and give no times.", f"set {a} = {b}\nset {b} = {a}")

    def busy(self, kind, least=2):
        held = [self.now[s] for s in self.every(kind)]
        return sorted({p for p in held if held.count(p) >= least})

    def ev_everything(self):
        kind = self.rng.choice(("item", "item", "duty")); ps = self.busy(kind)
        if not ps:
            return None
        p = self.rng.choice(ps); q = self.other(p)
        return (f"{p} has handed all the items they have over to {q}." if kind == "item" else f"{q} has taken over all of {p}'s duties.",
                "Do not list them. " + ("Make clear it is all the items, and leave duties out." if kind == "item" else "Make clear it is all the duties, and leave items out."),
                f"all {'items' if kind == 'item' else 'duties'} {p} -> {q}")

    def ev_undo(self):
        got = self.of(self.rng.choice(self.kinds), ok=lambda s: s not in self.locked and self.before[s] not in (None, self.now[s])
                      and (not self.partner(s) or self.before[self.partner(s)] == self.before[s]))
        if not got:
            return None
        s, = got; what = {"item": f"who has {self.the(s)}", "duty": f"who does {s}", "meeting": f"when {self.the(s)} is", "stock": f"how many {s} there are", "group": f"who is in {self.the(s)}"}[self.kind[s]]
        return f"The latest change to {what} was a mistake; it goes back to what it was just before that change.", \
            f"It must be clear that this is about {what}. Do not say what it was or is.", f"undo {s}"

    def ev_together(self):
        got = self.of("item", 2, ok=lambda s: not self.partner(s) and s not in self.loan)
        if not got or len(self.links) >= 2:
            return None
        a, b = got
        return (f"From now on {self.the(b)} goes with {self.the(a)}: it moves to whoever has {self.the(a)}, and whoever gets one later gets both.",
                f"Make clear that {self.the(b)} is the one that moves, and that they stay together from now on. Do not say who has them.", f"join {a} + {b}")

    def ev_apart(self):
        if not self.links:
            return None
        a, b = self.rng.choice(self.links)
        return f"{self.the(a)} and {self.the(b)} no longer have to stay together; they are two separate things again.", "", f"split {a} + {b}"

    def ev_time(self):
        s, = self.of("meeting"); v = self.fresh("meeting", self.now[s])
        return f"{self.the(s)} is now on {say_time(v)}.", "", f"set {s} = {clock(v)}"

    def ev_shift(self):
        s, = self.of("meeting"); t = self.now[s]; d = self.rng.choice((-48, -24, 24, 48, -3, -2, -1, 1, 2, 3)); v = t + d
        if not (0 <= v < 120 and 8 <= v % 24 <= 18 and (abs(d) >= 24 or v // 24 == t // 24)):
            return None
        n = abs(d) // 24 if abs(d) >= 24 else abs(d); unit = "day" if abs(d) >= 24 else "hour"
        return f"{self.the(s)} starts {n} {unit}{'s' * (n > 1)} {'later' if d > 0 else 'earlier'} than it did until now.", \
            "Do not give the new day or time.", f"set {s} = {s} {'+' if d > 0 else '-'} {n}{unit[0]}"

    def ev_copytime(self):
        a, b = self.of("meeting", 2); d = self.rng.choice((0, 0, 1, 2, -1)); v = self.now[b] + d
        if v == self.now[a] or not 8 <= v % 24 <= 18:
            return None
        w = "at the same day and time as" if not d else f"on the same day as {self.the(b)} and {abs(d)} hour{'s' * (abs(d) > 1)} {'after' if d > 0 else 'before'} the start of"
        return f"{self.the(a)} is now {w} {self.the(b)}.", f"Do not give the day or time. {self.the(b)} does not move.", \
            f"set {a} = {b}" + (f" {'+' if d > 0 else '-'} {abs(d)}h" if d else "")

    def ev_count(self):
        s, = self.of("stock"); v = self.fresh("stock", self.now[s])
        return f"There are {v} {s} now, by a fresh count.", "", f"set {s} = {v}"

    def ev_add(self):
        s, = self.of("stock"); n = self.rng.randrange(2, 13); up = self.now[s] < n + 2 or self.rng.random() < .5
        return (f"{n} more {s} have come in." if up else f"{n} of the {s} are gone (used, broken or taken)."), "Do not give the total.", f"set {s} = {s} {'+' if up else '-'} {n}"

    def ev_transfer(self):
        a, b = self.of("stock", 2); n, m = self.rng.randrange(2, 9), self.rng.randrange(2, 9)
        if self.now[a] <= n:
            return None
        return f"{n} of the {a} were given away and {m} more {b} came in return.", "Do not give totals.", f"set {a} = {a} - {n}\nset {b} = {b} + {m}"

    def ev_match(self):
        a, b = self.of("stock", 2)
        if self.now[a] == self.now[b]:
            return None
        return f"The number of {a} was changed so that there are now exactly as many {a} as {b}.", f"Do not give the number. The number of {b} did not change.", f"set {a} = {b}"

    # ---- groups: lists of people ----
    def inside(self, s):
        return [] if self.now[s] == "nobody" else self.now[s].split(", ")

    def gr_join(self):
        s, = self.of("group"); n = self.rng.choice((1, 1, 2)); out = [p for p in self.pack["people"] if p not in self.inside(s)]
        if len(out) < n:
            return None
        ps = self.rng.sample(out, n)
        return f"{' and '.join(ps)} {'have both' if n > 1 else 'has'} joined {self.the(s)}.", "Do not say who else is in it.", "\n".join(f"add {p} to {s}" for p in ps)

    def gr_leave(self):
        s, = self.of("group")
        if not self.inside(s):
            return None
        p = self.rng.choice(self.inside(s))
        return f"{p} is no longer in {self.the(s)}.", "Do not say who is still in it.", f"remove {p} from {s}"

    def gr_replace(self):
        s, = self.of("group"); out = [p for p in self.pack["people"] if p not in self.inside(s)]
        if not self.inside(s) or not out:
            return None
        p, q = self.rng.choice(self.inside(s)), self.rng.choice(out)
        return f"{q} has taken {p}'s place in {self.the(s)}.", "", f"remove {p} from {s}\nadd {q} to {s}"

    def gr_move(self):
        got = self.of("group", 2); ps = got and [p for p in self.inside(got[0]) if p not in self.inside(got[1])]
        if not ps:
            return None
        p = self.rng.choice(ps)
        return f"{p} has moved from {self.the(got[0])} to {self.the(got[1])}.", "", f"remove {p} from {got[0]}\nadd {p} to {got[1]}"

    def gr_leaveall(self):
        ps = sorted({p for s in self.every("group") for p in self.inside(s)})
        if not ps:
            return None
        p = self.rng.choice(ps)
        return f"{p} has left every group.", "Name no group. Do not mention items or duties.", f"remove {p} from every group"

    def gr_reset(self):
        s, = self.of("group"); v = self.fresh("group", self.now[s])
        return f"{self.the(s)} has been put together again and now consists of only {v}.", "", f"set {s} = {v}"

    # ---- further kinds for practice ----
    def join_names(self, xs):
        return ", ".join(xs[:-1]) + " and " + xs[-1]

    def mx_two(self):
        names = ("give", "assign", "time", "shift", "count", "add", "loan", "match", "swap", "undo") if self.fresh_values else ("give", "assign", "shift", "add", "loan", "swap", "undo")
        a, b = (getattr(self, "ev_" + self.rng.choice(names))() for _ in "ab")
        if not a or not b:
            return None
        touched = [{x for s in self.kind for x in self.pair(s) if re.search(r"(?<!\w)" + re.escape(bare(s)) + r"(?!\w)", part[2].lower())} for part in (a, b)]
        if touched[0] & touched[1]:
            return None
        return a[0] + " Also, as a separate matter: " + b[0], (a[1] + " " + b[1]).strip() + " Both changes must be in the one message.", a[2] + "\n" + b[2]

    def mx_several(self):
        got = self.of("item", self.rng.choice((2, 2, 3)))
        if not got or any(self.partner(s) in got for s in got):
            return None
        p = self.other(*[self.now[s] for s in got])
        return f"{self.join_names([self.the(s) for s in got])} are all with {p} now.", "Name every thing.", "\n".join(f"set {s} = {p}" for s in got)

    def mx_except(self):
        ps = self.busy("item")
        if not ps:
            return None
        p = self.rng.choice(ps); q = self.other(p); keep = self.rng.choice([s for s in self.every("item") if self.now[s] == p])
        if self.partner(keep):
            return None
        return (f"{p} has handed all the items they have over to {q}, except {self.the(keep)}, which stays with {p}.", "Do not list the things that move. Leave duties out.",
                lambda w: "\n".join([f"set {s} = {q}" for s in w.every_of("item") if w.now[s] == p and s != keep and w.partner(s) != keep] + [f"is {keep} = {p}"]))

    def mx_topup(self):
        n = self.rng.randrange(10, 60); low = [s for s in self.every("stock") if self.now[s] < n]
        if not low or len(low) == len(self.every("stock")):
            return None
        return f"Every stock that was below {n} has been filled up to exactly {n}; the others were left alone.", "Do not name the stocks.", \
            lambda w: "\n".join(f"set {s} = {n}" for s in w.every_of("stock") if w.now[s] < n) or "none"

    def mx_merge(self):
        a, b = self.of("stock", 2)
        if self.now[a] < 2:
            return None
        return f"All the {a} have been exchanged one for one for {b}: there are no {a} left, and the {b} went up by as many as there were.", "Give no number except zero.", \
            lambda w: f"set {b} = {b} + {w.now[a]}\nset {a} = 0"

    def mx_giveback(self):
        got = self.of("item", ok=lambda s: s not in self.locked and not self.partner(s) and self.before[s] not in (None, self.now[s]))
        if not got:
            return None
        s, = got
        return f"{self.the(s)} has been given back to the person who had it before.", "Do not name that person.", f"undo {s}"

    def mx_if(self):
        s, = self.of("item"); p = self.now[s] if self.rng.random() < .5 else self.other(self.now[s]); q = self.other(p, self.now[s])
        return f"If {p} has {self.the(s)} right now, it goes to {q} from this moment; if someone else has it, it stays with them.", \
            "This is decided, it is not a plan. Do not say who has it.", lambda w: f"set {s} = {q}" if w.now[s] == p else "none"

    def mx_most(self):
        ss = sorted(self.every("stock"), key=lambda s: -self.now[s]); n = self.rng.randrange(2, 9)
        if len(ss) < 2 or self.now[ss[0]] == self.now[ss[1]] or self.now[ss[0]] <= n:
            return None
        return f"{n} were taken from whichever stock there is the most of.", "Do not name the stock.", \
            lambda w: "set {0} = {0} - {1}".format(max(w.every_of("stock"), key=lambda s: w.now[s]), n)

    def mx_earliest(self):
        ms = sorted(self.every("meeting"), key=lambda s: self.now[s])
        if len(ms) < 2 or self.now[ms[0]] == self.now[ms[1]]:
            return None
        v = self.fresh("meeting", self.now[ms[0]])
        return f"The first meeting of the week, whichever that is right now, is on {say_time(v)} instead from now on.", "Do not name the meeting.", \
            lambda w: f"set {min(w.every_of('meeting'), key=lambda s: w.now[s])} = {clock(v)}"

    def mx_noon(self):
        if not any(self.now[s] % 24 < 12 for s in self.every("meeting")):
            return None
        return "Every meeting that started before 12 noon now starts at 12 noon on the same day.", "Do not name the meetings.", \
            lambda w: "\n".join(f"set {s} = {clock(w.now[s] // 24 * 24 + 12)}" for s in w.every_of("meeting") if w.now[s] % 24 < 12) or "none"

    def mx_allmore(self):
        n = self.rng.randrange(2, 11)
        return f"{n} more of every single stock have come in.", "Do not name the stocks.", lambda w: "\n".join(f"set {s} = {s} + {n}" for s in w.every_of("stock"))

    def mx_passed(self):
        s, = self.of("item"); p = self.other(self.now[s]); q = self.other(p, self.now[s])
        return f"{self.the(s)} went to {p}, who has already passed it on to {q}.", "", lambda w: "\n".join(f"line {x}: {q} | before: {p}" for x in w.pair(s))

    # ---- many more kinds, practised so that a kind nobody practised is less of a surprise ----
    def wx_double(self):
        s, = self.of("stock")
        return 1 < self.now[s] < 100 and (f"There are now exactly twice as many {s} as there were.", "Do not give any number.", lambda w: f"set {s} = {2 * w.now[s]}")

    def wx_ranout(self):
        s, = self.of("stock")
        return self.now[s] > 0 and (f"All the {s} have been used up; there are none left.", "", f"set {s} = 0")

    def wx_allshift(self):
        n = self.rng.choice((-2, -1, 1, 2)); ms = self.every("meeting")
        return all(0 <= self.now[s] % 24 + n < 24 for s in ms) and (f"Every meeting starts {abs(n)} hour{'s' * (abs(n) > 1)} {'later' if n > 0 else 'earlier'} than it did until now, on the same day.", "Do not name the meetings.",
            lambda w: "\n".join(f"set {s} = {s} {'+' if n > 0 else '-'} {abs(n)}h" for s in w.every_of("meeting")))

    def wx_dayonly(self):
        s, = self.of("meeting"); d = self.rng.choice([x for x in range(5) if x != self.now[s] // 24])
        return f"{self.the(s)} is on {LONG[DAYS[d]]} now instead; the time of day stays as it was.", "Do not give the time of day.", lambda w: f"set {s} = {clock(d * 24 + w.now[s] % 24)}"

    def wx_houronly(self):
        s, = self.of("meeting"); h = self.rng.choice([x for x in range(8, 18) if x != self.now[s] % 24])
        return f"{self.the(s)} now starts at {say_time(h).split(' at ')[1]}; the day stays as it was.", "Do not name the day.", lambda w: f"set {s} = {clock(w.now[s] // 24 * 24 + h)}"

    def wx_samehour(self):
        a, b = self.of("meeting", 2)
        return self.now[a] % 24 != self.now[b] % 24 and (f"{self.the(a)} now starts at the same time of day as {self.the(b)}, but stays on its own day.", "Give no day and no time.",
            lambda w: f"set {a} = {clock(w.now[a] // 24 * 24 + w.now[b] % 24)}")

    def wx_latest(self):
        ms = sorted(self.every("meeting"), key=lambda s: -self.now[s]); v = self.fresh("meeting", self.now[ms[0]])
        return self.now[ms[0]] > self.now[ms[1]] and (f"The last meeting of the week, whichever that is right now, is on {say_time(v)} instead from now on.", "Do not name the meeting.",
            lambda w: f"set {max(w.every_of('meeting'), key=lambda s: w.now[s])} = {clock(v)}")

    def wx_bytime(self):
        s, = self.of("meeting"); t = self.now[s]; v = self.fresh("meeting", t); hit = lambda w: [x for x in w.every_of("meeting") if w.now[x] == t]  # noqa: E731
        return len(hit(self)) == 1 and (f"The meeting that was on {say_time(t)} is on {say_time(v)} from now on.", "Do not name the meeting.", lambda w: f"set {hit(w)[0]} = {clock(v)}" if len(hit(w)) == 1 else "none")

    def wx_bynumber(self):
        s, = self.of("stock"); t = self.now[s]; n = self.rng.randrange(2, 10); hit = lambda w: [x for x in w.every_of("stock") if w.now[x] == t]  # noqa: E731
        return len(hit(self)) == 1 and (f"{n} more have come in of the stock that stood at exactly {t}.", "Do not name the stock.", lambda w: f"set {hit(w)[0]} = {hit(w)[0]} + {n}" if len(hit(w)) == 1 else "none")

    def wx_fewest(self):
        ss = sorted(self.every("stock"), key=lambda s: self.now[s]); n = self.rng.randrange(3, 20)
        return self.now[ss[0]] < self.now[ss[1]] and (f"{n} more were bought of whichever stock there was the least of.", "Do not name the stock.", lambda w: "set {0} = {0} + {1}".format(min(w.every_of("stock"), key=lambda s: w.now[s]), n))

    def wx_cap(self):
        n = self.rng.randrange(20, 70); high = [s for s in self.every("stock") if self.now[s] > n]
        return 0 < len(high) < len(self.every("stock")) and (f"Every stock of which there were more than {n} has been cut down to exactly {n}; the others were left alone.", "Do not name the stocks.",
            lambda w: "\n".join(f"set {s} = {n}" for s in w.every_of("stock") if w.now[s] > n) or "none")

    def wx_sum(self):
        got = self.of("stock", 3)
        if not got or self.now[got[1]] + self.now[got[2]] == self.now[got[0]]:
            return None
        a, b, c = got
        return f"The number of {a} was changed so that there are now exactly as many as {b} and {c} put together.", "Give no number.", lambda w: f"set {a} = {w.now[b] + w.now[c]}"

    def wx_turned(self):
        a, b = self.of("stock", 2); n = self.rng.randrange(2, 10)
        return self.now[a] > n and (f"{n} of the {a} have been turned into {b}, one for one.", "", f"set {a} = {a} - {n}\nset {b} = {b} + {n}")

    def wx_nextto(self):
        a, b = self.of("item", 2)
        return self.now[a] != self.now[b] and not self.partner(a) and (f"{self.the(a)} is now with the same person who has {self.the(b)}, but the two are not tied together.", "Do not name the person.", f"set {a} = {b}")

    def wx_doerhas(self):
        a, = self.of("duty"); b, = self.of("item")
        return self.now[a] != self.now[b] and (f"{self.the(b)} is now with whoever does {a}.", "Do not name the person.", f"set {b} = {a}")

    def wx_notthat(self):
        a, b = self.of("item", 2); p = self.other(self.now[a], self.now[b])
        return self.partner(a) != b and (f"It is {self.the(a)}, not {self.the(b)}, that is with {p} now.", "Name both things.", f"set {a} = {p}")

    def wx_onlyone(self):
        ps = self.busy("item")
        if not ps:
            return None
        p = self.rng.choice(ps); s = self.rng.choice([x for x in self.every("item") if self.now[x] == p]); q = self.other(p)
        return not self.partner(s) and (f"Of all the things {p} has, only {self.the(s)} went to {q}; {p} keeps the rest.", "Do not list the rest.", f"set {s} = {q}")

    def wx_gone(self):
        ps = sorted(set(self.busy("item", 1)) & set(self.busy("duty", 1)))
        if not ps:
            return None
        p = self.rng.choice(ps); q = self.other(p)
        return f"{q} has taken over everything from {p}: all the items and all the duties.", "Do not list the items or duties.", f"all items {p} -> {q}\nall duties {p} -> {q}"

    def wx_allback(self):
        who = lambda w: sorted({p for p, _ in w.loan.values()})  # noqa: E731
        return len(who(self)) > 1 and ("Everyone we were waiting for is back.", "Name nobody. Mention no item and no duty.", lambda w: "\n".join(f"back {p}" for p in who(w)) or "none")

    def wx_holderjoins(self):
        a, = self.of("item"); g, = self.of("group"); p = self.now[a]
        return p not in self.now[g].split(", ") and (f"Whoever has {self.the(a)} at this moment has joined {self.the(g)}.", f"Do not name the person. {self.the(a)} stays where it is.", lambda w: f"add {w.now[a]} to {g}")

    def wx_samegroup(self):
        a, b = self.of("group", 2)
        return set(self.now[a].split(", ")) != set(self.now[b].split(", ")) and (f"{self.the(a)} now consists of exactly the same people as {self.the(b)}.", "Name nobody.", f"set {a} = {b}")

    def wx_alsojoin(self):
        a, b = self.of("group", 2); new = lambda w: [p for p in w.now[a].split(", ") if p != "nobody" and p not in w.now[b].split(", ")]  # noqa: E731
        return new(self) and (f"Everyone in {self.the(a)} has joined {self.the(b)} as well; {self.the(a)} itself stays as it is.", "Name nobody.", lambda w: "\n".join(f"add {p} to {b}" for p in new(w)) or "none")

    def wx_emptied(self):
        g, = self.of("group")
        return self.now[g] != "nobody" and (f"{self.the(g)} has been emptied: nobody is in it any more, though it still exists.", "Name nobody.", f"set {g} = nobody")

    # ---- kinds that practice never contains ----
    def nv_rotate(self):
        got = self.of("item", 3, ok=lambda s: not self.partner(s))
        if not got or len({self.now[s] for s in got}) < 3:
            return None
        a, b, c = got; A, B, C = map(self.the, got)
        return (f"Three things went round in a circle: the person who had {A} now has {B}, the person who had {B} now has {C}, and the person who had {C} now has {A}.",
                "Do not name any person.", f"set {b} = {a}\nset {c} = {b}\nset {a} = {c}")

    def nv_tradeall(self):
        ps = self.busy("item", 1)
        if len(ps) < 2:
            return None
        p, q = self.rng.sample(ps, 2)
        return f"{p} and {q} have swapped everything: all the items {p} had are now with {q}, and all the items {q} had are now with {p}.", "Do not list the things. Leave duties out.", \
            f"all items {p} -> {q}\nall items {q} -> {p}"

    def nv_daymove(self):
        ms = self.every("meeting"); d = self.rng.choice(sorted({self.now[s] // 24 for s in ms})); n = self.rng.choice([x for x in range(5) if x != d])
        return f"All meetings that were on {LONG[DAYS[d]]} are on {LONG[DAYS[n]]} instead from now on, at the same times of day.", "Do not list the meetings.", \
            lambda w: "\n".join(f"set {s} = {clock(n * 24 + w.now[s] % 24)}" for s in w.every_of("meeting") if w.now[s] // 24 == d) or "none"

    def nv_whoever(self):
        a, = self.of("item"); b, = self.of("duty")
        if self.now[a] == self.now[b]:
            return None
        return f"Whoever has {self.the(a)} at this moment is now the one doing {b}, for good.", f"Do not name the person. {self.the(a)} stays where it is.", f"set {b} = {a}"

    def nv_samehands(self):
        a, b = self.of("duty", 2)
        if self.now[a] == self.now[b]:
            return None
        return f"The person who does {a} now does {b} as well, for good.", "Do not name the person.", f"set {b} = {a}"

    def nv_halve(self):
        got = self.of("stock", ok=lambda s: self.now[s] % 2 == 0 and self.now[s] >= 6)
        return got and (f"Exactly half of the {got[0]} are gone.", "Do not give any number.", f"set {got[0]} = {got[0]} / 2")

    def nv_forgood(self):
        if not self.loan:
            return None
        s = self.rng.choice(sorted(self.loan)); p = self.now[s]
        return f"It is no longer temporary: {p} {'keeps ' + self.the(s) if self.kind[s] == 'item' else 'keeps doing ' + s} for good, whoever comes back.", "", \
            lambda w: "\n".join(f"line {x}: {p} | before: {w.show(x, w.before[x])}" for x in w.pair(s))

    def nv_longer(self):
        if not self.loan:
            return None
        s = self.rng.choice(sorted(self.loan)); c, after = self.loan[s]; q = self.other(self.now[s], c); p = self.now[s]
        return f"{p} {'has ' + self.the(s) if self.kind[s] == 'item' else 'covers ' + s} until {q} is back, no longer until {c} is back. Who gets it afterwards stays the same.", \
            "Do not name who gets it afterwards.", \
            lambda w: "\n".join(f"line {x}: {p} | before: {w.show(x, w.before[x])} | until {q} is back, then {w.loan[x][1] if x in w.loan else after}" for x in w.pair(s))

    # ---- messages that change nothing when the record is right ----
    def fact(self, s, v, still=""):
        return {"item": f"{v} {still}has {self.the(s)}", "duty": f"{v} {still}does {s}", "meeting": f"{self.the(s)} is {still}on {say_time(v) if self.kind[s] == 'meeting' else v}",
                "stock": f"there are {still}{v} {s}", "group": f"{self.the(s)} {still}consists of {v}"}[self.kind[s]]

    def no_plan(self):
        k = self.rng.choice(self.kinds); s, = self.of(k); v = self.fresh(k, self.now[s])
        t = {"item": f"giving {self.the(s)} to {v}", "duty": f"asking {v} to do {s}", "meeting": f"moving {self.the(s)} to {say_time(v) if k == 'meeting' else v}", "stock": f"changing the number of {s} to {v}", "group": f"making {self.the(s)} consist of {v}"}[k]
        return f"Someone is thinking about {t}, but nothing has been decided.", "It must be clear that nothing is decided yet.", "none"

    def no_question(self):
        k = self.rng.choice(self.kinds); s, = self.of(k)
        return f"Someone asks whether {self.fact(s, self.fresh(k, self.now[s]))}. They do not know; it is only a question.", "Write a real question, not a statement.", "none"

    def no_otherteam(self):
        k = self.rng.choice(self.kinds); s, = self.of(k); v = self.fresh(k, self.now[s]); o = self.pack["other_team"]
        return f"News from a different group, {o}: at their place {self.fact(s, v)} now. It has nothing to do with our own.", f"Make clear this is about {o}, not us.", "none"

    def no_past(self):
        k = self.rng.choice(self.kinds); s, = self.of(k); v = self.fresh(k, self.now[s])
        t = {"item": f"{v} had {self.the(s)}", "duty": f"{v} did {s}", "meeting": f"{self.the(s)} was on {say_time(v) if k == 'meeting' else v}", "stock": f"there were {v} {s}", "group": f"{self.the(s)} consisted of {v}"}[k]
        return f"A memory from last year: back then {t}. It is only a story about the past.", "Make clear it was last year.", "none"

    def no_chat(self):
        return f"Small talk about {self.other()} and {self.rng.choice(('the weather', 'lunch', 'a film', 'their weekend', 'a cold', 'the traffic', 'a birthday', 'a football match', 'a new phone'))}.", \
            "Mention no item, meeting, stock or duty.", "none"

    def no_return(self):
        free = [p for p in self.pack["people"] if p not in {x for x, _ in self.loan.values()}]
        if not free:
            return None
        p = self.rng.choice(free)
        return f"{p} is back.", "Say only that this person has returned. Mention no item and no duty.", f"back {p}"

    def no_confirm(self):
        s = self.rng.choice(list(self.kind))
        return f"Someone mentions in passing that {self.fact(s, self.now[s], 'still ')}.", "It must sound like something that has been so for a while, not like a change.", f"is {s} = {self.show(s, self.now[s])}"

    def no_recap(self):
        ss = self.rng.sample(list(self.kind), self.rng.choice((2, 3)))
        return "A short summary of how things stand right now, nothing new: " + "; ".join(self.fact(s, self.now[s]) for s in ss) + ".", \
            "It must be clear that this is how things stand already.", "\n".join(f"is {s} = {self.show(s, self.now[s])}" for s in ss)


State.every_of = lambda self, kind: [s for s, k in self.kind.items() if k == kind]

CHANGES = {"give": 3, "assign": 2, "loan": 3, "back": 4, "swap": 3, "everything": 2, "undo": 3, "together": 2, "apart": 1,
           "time": 2, "shift": 3, "copytime": 2, "count": 1, "add": 3, "transfer": 1, "match": 1}
FRESH = ("time", "copytime", "count", "match")  # changes that state a new value outright and so wash old mistakes away
GROUPS = {"join": 3, "leave": 3, "replace": 2, "move": 2, "leaveall": 1, "reset": 1}
EXTRA = {"two": 6, "several": 2, "except": 1, "topup": 1, "merge": 1, "giveback": 1, "if": 2, "most": 1, "earliest": 1, "noon": 1, "allmore": 1, "passed": 2}
WIDE = {**dict.fromkeys(("double", "ranout", "allshift", "dayonly", "houronly", "samehour", "latest", "bytime", "bynumber", "fewest", "cap", "sum", "turned", "nextto", "doerhas", "notthat", "onlyone", "gone", "allback"), 1),
        **dict.fromkeys(("holderjoins", "samegroup", "alsojoin", "emptied"), 1)}
UNSEEN = {"rotate": 1, "tradeall": 1, "daymove": 1, "whoever": 1, "samehands": 1, "halve": 1, "forgood": 1, "longer": 1}
NOTHING = {"plan": 2, "question": 1, "otherteam": 2, "past": 1, "chat": 1, "confirm": 3, "recap": 1, "return": 1}
MARK = {**dict.fromkeys(GROUPS, "gr_"), **dict.fromkeys(CHANGES, "ev_"), **dict.fromkeys(EXTRA, "mx_"), **dict.fromkeys(WIDE, "wx_"), **dict.fromkeys(UNSEEN, "nv_"), **dict.fromkeys(NOTHING, "no_")}


GROUP_NAMES = dict(
    practice=("planning group", "safety committee", "welcome crew", "night watch", "training circle", "choir", "first aid team", "cooking crew", "carpool", "book club", "cleanup squad",
              "reading group", "budget committee", "chess club", "early crew", "late crew", "hiring panel", "party committee", "garden team", "sports team", "steering group", "core team",
              "advisory board", "repair crew", "fire wardens", "newsletter team", "language class", "running club", "design group", "support rota"),
    test=("ethics council", "weekend shift", "theatre troupe", "field unit", "press office", "band", "admissions panel", "lunch club", "rescue squad", "archive team", "quiz team", "mentors", "south wing staff", "review board"))


def with_groups(pack, rng, names):
    """Three out of five settings also keep two or three lists of people."""
    used = {w for k in ("items", "meetings", "stocks", "duties") for x in pack[k] for w in bare(x).split()}; free = [g for g in GROUP_NAMES[names] if not used & set(g.split())]
    return {**pack, "groups": rng.sample(free, rng.choice((2, 3)))} if rng.random() < .6 else pack


def damaged(w, rng, named):
    """A copy of a record with one to three believable mistakes, often on a line that the next message is about."""
    d = State(w.kind); d.people = w.people; d.now, d.before, d.loan, d.links = dict(w.now), dict(w.before), dict(w.loan), list(w.links)
    for _ in range(rng.choice((1, 1, 2, 3))):
        s = rng.choice(named) if named and rng.random() < .6 else rng.choice(list(w.kind)); r = rng.random()
        if r < .7:      # a change that was missed, or a wrong value
            d.now[s] = w.before[s] if w.before[s] is not None and rng.random() < .5 else w.fresh(w.kind[s], w.now[s])
        elif r < .8:
            d.before[s] = w.fresh(w.kind[s])
        elif r < .9 and d.loan:
            d.loan.pop(rng.choice(sorted(d.loan)))
        elif d.links:
            d.links.pop()
    return d


def history(pack, steps, seed, nothing=.3, unseen=0.0, extra=0.0, lasting=False, hurt=0.0, wide=0.0, final=False, house=None):
    """One world and its messages. `lasting` leaves out changes that state a fresh value for meetings and stocks, so mistakes there stay.
    `hurt` is the share of events that also carry a damaged record and the right edit for it.
    `final` takes the new kinds from `changing_world_final` in place of UNSEEN: they were invented by somebody else after all practice messages were written."""
    rng = random.Random(seed); w = World(pack, rng); w.fresh_values = not lasting; start = w.text(); out = []; aside = random.Random(seed + 7)
    usual = {k: v for k, v in CHANGES.items() if not (lasting and k in FRESH)}
    new, made = UNSEEN, {}
    if final:
        from .changing_world_final import FINAL as new, KINDS as made
    house = house and house(w, steps, seed + 13)
    while len(out) < steps:
        turn = house and house.turn(w, len(out))
        table = (NOTHING if turn[0] == "hush" else None) if turn else NOTHING if rng.random() < nothing else WIDE if wide and rng.random() < wide else new if rng.random() < unseen else EXTRA if rng.random() < extra else GROUPS if pack.get("groups") and rng.random() < .3 else usual
        name = turn[0] if turn else rng.choices(list(table), list(table.values()))[0]
        if name in ("holderjoins", "samegroup", "alsojoin", "emptied") and not pack.get("groups"):
            continue
        got = turn[1] if turn else made[name](w) if table is new and final else getattr(w, MARK[name] + name)()
        if not got:
            continue
        plain, note, ops = got; make = ops if callable(ops) else lambda _, ops=ops: ops
        old = copy.copy(w); old.now, old.before, old.loan, old.links = dict(w.now), dict(w.before), dict(w.loan), list(w.links)
        text = make(w); assert not w.run(text), (name, text)
        edit = changes(old, w); assert (table is NOTHING) <= (edit == "no change"), (name, plain, edit)
        if edit == "no change" and table is not NOTHING and name != "if":
            continue
        named = [s for s in w.kind if re.search(r"(?<!\w)" + re.escape(bare(s)) + r"(?!\w)", plain.lower())]
        event = dict(kind=name if new is UNSEEN or table is not new else f"new{list(new).index(name) + 1}", plain=plain[0].upper() + plain[1:], note=note, before=old.text(), edit=edit, ops=text, answers=w.answers(), named=named, **(turn[2] if turn else {}))
        if aside.random() < hurt:
            d = damaged(old, aside, named); before = copy.deepcopy(State.read(d.text(), w.kind, pack["people"])); after = copy.deepcopy(before); fix = make(after)
            if not after.run(fix):
                event["hurt"] = dict(before=before.text(), edit=changes(before, after), ops=fix)
        for s in [s for s in w.kind if w.line(s) != old.line(s)]:
            w.locked.discard(s)
            if name in ("forgood", "longer", "together", "passed"):
                w.locked.add(s)
        out.append(event)
    return dict(setting=pack["setting"], people=pack["people"], start=start, slots=w.kind, events=out, seed=seed, **(dict(sayings=house.list) if house else {}))


def good_pack(pack):
    """Settings whose names cannot confuse a reader."""
    days = "|".join(LONG.values()).lower() + "|morning|midnight|noon|evening|night|afternoon|daily|weekly"
    names = [bare(x) for k in ("items", "meetings", "stocks", "duties") for x in pack[k]]
    return (not any(re.search(days, m.lower()) for m in pack["meetings"]) and not any(re.match(r"\w+[^s]s ", d.lower() + " ") for d in pack["duties"])
            and len(set(names)) == len(names) and not any(a != b and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", b) for a in names for b in names)
            and not {p.lower() for p in pack["people"]} & {"sam", "tom", "will", "mark", "may", "june", "art", "grace", "hope", "joy", "rose", "bill", "sue"}
            and len(pack["people"]) >= 6 and min(len(pack[k]) for k in ("items", "meetings", "stocks", "duties")) >= 3)
