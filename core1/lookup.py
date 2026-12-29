"""Looking things up in a memory that keeps every version (version_store.py). A model never sees the history. It writes short programs, sees what they print, and answers."""
from __future__ import annotations

import ast
import collections
import datetime
import difflib
import io
import multiprocessing
import re
import signal
import string

from .version_store import GAP, Store

SHOWN = 5000
HELP = """N: number of versions. Versions are numbered 0 (oldest) to N-1 (latest).
back(n): number of the version n edits (or commits) before the latest version.
date(i), year(i): when version i was saved. days(i, j), months(i, j): time between two versions as this test counts it (days: difference of the calendar dates; months: days / 30, rounded).
text(i, path=None): full text of version i{of_file}.
grep(pattern, i, path=None, around=0): matching lines of version i, with `around` lines before and after.
find(pattern, path=None): list of (first, last): the runs of versions in which the pattern stands. [] if never.
first(pattern, path=None): number of the first version in which the pattern stands, or None.
values(pattern, path=None): every distinct text the pattern has ever matched (its first group if it has one), in order of first appearance, as (value, first version, last version).
timeline(pattern, path=None): the same as a history: (version, [values standing then]) whenever they change.
changes(i, path=None): lines taken out (-) and put in (+) by version i.
{more}
Patterns are Python regular expressions; upper and lower case are treated alike, ^ and $ match at line ends. Use re.escape(...) for text with signs in it. re, datetime, collections and difflib are there. Print what you want to see."""
MORE = {True: "files(i): paths in version i. added(path), deleted(path): numbers of the versions that first added or last deleted a file, or None. touched(i): what version i did to which files.\nA path may be shortened to its end. Without a path, all files are searched.",
        False: "sections(i): the headings of version i. Texts are wiki source: headings look like == History ==, links like [[Page|shown text]], infobox fields like | budget = $5 million."}
ASK = """You answer questions about the past of {what}. A memory holds every version it has had, {n} of them, from {a} to {b}. You cannot see the versions. You look things up by writing short Python programs that use these:

{help}

How to work: write one program in a ```python block and stop. It is run and you get what it prints (at most 5,000 characters). Then write the next one, or answer. You have at most {rounds} programs. Look at the text itself before you trust a pattern, and check that a first, last or changed version is really the one the question means.
When you know the answer, write as your last line: ANSWER: <answer>
{form}

Answered questions from other histories, to show the form:
{examples}

{over}

Question: {question}"""


class Look:
    def __init__(self, store: Store):
        self.s, self.N, self.memo = store, len(store.versions), {}

    def back(self, n):
        return self.N - 1 - n

    def date(self, i):
        return self.s.dates[i].strftime("%Y-%m-%d %H:%M")

    def year(self, i):
        return self.s.dates[i].year

    def days(self, i, j):
        return abs((self.s.dates[j].date() - self.s.dates[i].date()).days)

    def months(self, i, j):
        return round(self.days(i, j) / 30)

    def paths(self, i, path=None):
        v = self.s.versions[i]
        if path is None or not self.s.project:
            return list(v)
        path = path.strip("/")
        return [path] if path in v else [p for p in v if p.endswith("/" + path)]

    def files(self, i):
        return sorted(self.s.versions[i])

    def text(self, i, path=None):
        ps = self.paths(i, path)
        if not ps:
            return ""
        return "\n".join(self.s.versions[i][ps[0]]) if len(ps) == 1 else "\n".join(f"==== {p}\n" + "\n".join(self.s.versions[i][p]) for p in ps)

    def hits(self, pattern, lines):
        """Distinct matches of the pattern in one state of one file; every state is looked at once."""
        key = (pattern, id(lines))
        if key not in self.memo:
            rx = re.compile(pattern, re.I | re.M); self.memo[key] = list(dict.fromkeys((m[1] or "") if rx.groups else m[0] for m in rx.finditer("\n".join(lines))))
        return self.memo[key]

    def at(self, pattern, i, path=None):
        return list(dict.fromkeys(x for p in self.paths(i, path) for x in self.hits(pattern, self.s.versions[i][p])))

    def grep(self, pattern, i, path=None, around=0):
        rx, out = re.compile(pattern, re.I), []
        for p in self.paths(i, path):
            v = self.s.versions[i][p]; keep = sorted({k for j, x in enumerate(v) if rx.search(x) for k in range(max(0, j - around), min(len(v), j + around + 1))})
            out += [(f"{p}:{j + 1}: " if self.s.project else f"{j + 1}: ") + v[j] for j in keep]
        return "\n".join(out)

    def find(self, pattern, path=None):
        runs = []
        for i in range(self.N):
            if self.at(pattern, i, path):
                if runs and runs[-1][1] == i - 1:
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
        return [tuple(r) for r in runs]

    def first(self, pattern, path=None):
        return next((i for i in range(self.N) if self.at(pattern, i, path)), None)

    def values(self, pattern, path=None):
        seen = {}
        for i in range(self.N):
            for x in self.at(pattern, i, path):
                seen.setdefault(x.strip(), [i, i])[1] = i
        return [(x, a, b) for x, (a, b) in seen.items()]

    def timeline(self, pattern, path=None):
        out = []
        for i in range(self.N):
            v = [x.strip() for x in self.at(pattern, i, path)]
            if not out or out[-1][1] != v:
                out.append((i, v))
        return out

    def changes(self, i, path=None):
        if i <= 0:
            return "version 0 is the oldest"
        a, b, out = self.s.versions[i - 1], self.s.versions[i], []
        for p in sorted(set(self.paths(i, path)) | set(self.paths(i - 1, path))):
            if a.get(p) != b.get(p):
                out += [f"==== {p}"] * self.s.project + [x for x in difflib.unified_diff(a.get(p, ()), b.get(p, ()), n=0, lineterm="") if x[:3] not in ("---", "+++") and x[:2] != "@@"]
        return "\n".join(out)

    def touched(self, i):
        return self.s.touched[i]

    def moves(self, path, word):
        path = path.strip("/"); return [i for i, t in enumerate(self.s.touched) for p, x in t.items() if (p == path or p.endswith("/" + path)) and x.startswith(word)]

    def added(self, path):
        return next(iter(self.moves(path, "added") + self.moves(path, "renamed from")), next((i for i in range(self.N) if self.paths(i, path)), None))

    def deleted(self, path):
        return next(iter((self.moves(path, "deleted") + self.moves(path, "renamed to"))[::-1]), None)

    def sections(self, i):
        return [m[1].strip() for m in re.finditer(r"(?m)^=+\s*(.+?)\s*=+\s*$", self.text(i))]

    def names(self):
        two = ("files", "added", "deleted", "touched") if self.s.project else ("sections",)
        return {"N": self.N, **{k: getattr(self, k) for k in ("back", "date", "year", "days", "months", "text", "grep", "find", "first", "values", "timeline", "changes", *two)}}

    def over(self):
        if self.s.project:
            f = self.files(self.N - 1); return f"Files in the latest version ({len(f)}): " + ", ".join(f[:80]) + (" ..." if len(f) > 80 else "")
        return "Headings in the latest version: " + ", ".join(self.sections(self.N - 1)[:60])


FORM = """The answer is compared word by word with the right one. Give only the value asked for, as short as possible and exactly as it is written in the text, without explanation. Years as 2015, a year with a month as 2015-03, counts as a number, orders as a list with commas. Times as "20 days" (difference of the calendar dates) or "5 months" (days / 30, rounded)."""


def ask(store, question, examples, rounds):
    look = Look(store); p = store.project
    return ASK.format(form=FORM, what="a software project" if p else "a Wikipedia article", n=look.N, a=look.date(0), b=look.date(look.N - 1), help=HELP.format(of_file=" (or of one file in it)" if p else "", more=MORE[p]), rounds=rounds, examples=examples, over=look.over(), question=question)


# ---------------------------------------------------------------- running a program that a model wrote
SAFE = {k: getattr(__import__("builtins"), k) for k in "abs all any bool dict divmod enumerate filter float format frozenset int isinstance len list map max min next iter pow range repr reversed round set slice sorted str sum tuple zip chr ord Exception ValueError TypeError IndexError KeyError AttributeError StopIteration True False None".split() if k not in ("True", "False", "None")}
KNOWN = {"re": re, "datetime": datetime, "collections": collections, "difflib": difflib}


def allowed(code):
    """Only calculation on what the memory holds: no files, no network, no hidden attributes. Imports of the four known modules are dropped."""
    tree, extra = ast.parse(code), {}

    class Known(ast.NodeTransformer):
        def visit_Import(self, node):
            if all(a.name in KNOWN for a in node.names):
                extra.update({a.asname or a.name: KNOWN[a.name] for a in node.names}); return ast.copy_location(ast.Pass(), node)
            return node

        def visit_ImportFrom(self, node):
            if node.module in KNOWN and all(not a.name.startswith("_") and a.name != "sys" and hasattr(KNOWN[node.module], a.name) for a in node.names):
                extra.update({a.asname or a.name: getattr(KNOWN[node.module], a.name) for a in node.names}); return ast.copy_location(ast.Pass(), node)
            return node
    tree = Known().visit(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise ValueError(f"{type(node).__name__} is not allowed here")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in ("sys", "modules", "format_map")) or isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("hidden names are not allowed here")
    return tree, extra


def step(space, code, seconds=20, tools=None):
    """`tools` are laid out again before each program: one that names its own variable `text` or `year` must not lose the function for good."""
    out = io.StringIO(); space.update({**KNOWN, **(tools or {})})

    def late(*_):
        raise TimeoutError(f"stopped after {seconds} seconds")
    space["print"] = lambda *a, sep=" ", end="\n", **_: out.write(sep.join(str(x) for x in a) + end) if out.tell() < 40 * SHOWN else None
    old = signal.signal(signal.SIGALRM, late); signal.alarm(seconds)
    try:
        tree, extra = allowed(code); space.update(extra)
        if tree.body and isinstance(tree.body[-1], ast.Expr) and not (isinstance(tree.body[-1].value, ast.Call) and getattr(tree.body[-1].value.func, "id", "") == "print"):
            last = tree.body.pop(); tree.body.append(ast.Assign(targets=[ast.Name("last_", ast.Store())], value=last.value)); tree.body.append(ast.Expr(ast.Call(ast.Name("print", ast.Load()), [ast.Name("last_", ast.Load())], [])))
        exec(compile(ast.fix_missing_locations(tree), "program", "exec"), space)  # noqa: S102 - checked above, in a process of its own
    except (Exception, RecursionError, MemoryError) as e:  # noqa: BLE001
        out.write(f"{type(e).__name__}: {str(e)[:300]}\n")
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
    s = out.getvalue().strip() or "(nothing printed)"
    return s if len(s) <= SHOWN else s[:SHOWN - 700] + f"\n[... {len(s) - SHOWN + 200} characters left out ...]\n" + s[-500:]


def serve(pipe, store):
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (200, 210)); tools = Look(store).names(); space = {"__builtins__": SAFE}
    while True:
        try:
            code = pipe.recv()
        except (EOFError, OSError):
            return
        pipe.send(step(space, code, tools=tools))


class Desk:
    """One process per question: what a program defines stays for the next one. It has no files and no network functions, and is ended when the question is done or a program hangs."""

    def __init__(self, store):
        c = multiprocessing.get_context("fork"); self.pipe, other = c.Pipe(); self.p = c.Process(target=serve, args=(other, store), daemon=True); self.p.start(); other.close()

    def run(self, code, seconds=40):
        try:
            self.pipe.send(code)
            if self.pipe.poll(seconds):
                return self.pipe.recv()
        except (EOFError, OSError):
            pass
        self.close(); return "TimeoutError: the program did not end"

    def close(self):
        if self.p.is_alive():
            self.p.kill()
        self.p.join(5)


# ---------------------------------------------------------------- answers
def program(reply):
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", reply, re.S); return m[0].strip() if m else None


def answer(reply):
    m = re.findall(r"(?im)^[\s*>#-]*\**\s*(?:final )?answer\s*\**\s*:\s*\**\s*(.+?)\s*$", reply); return m[-1].strip().strip("*").strip().strip("`").strip() if m else None


def plain(s):
    """As exact match is usually counted: small letters, no signs, no articles, single spaces."""
    s = "".join(c for c in str(s).lower() if c not in string.punctuation); return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
